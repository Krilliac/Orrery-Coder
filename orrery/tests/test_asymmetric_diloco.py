"""CPU-only unit and loopback integration tests for Asymmetric DiLoCo / SparseLoCo v2 (R1-impl).

Covers:
  1. 2D DCT-64 top-k packed uint16 (12-bit idx + symmetric INT4) push codec + error-feedback convergence.
  2. Coupled Dense INT4 (g=64) delta-pull codec + outer error feedback + strict malformed-input rejection.
  3. In-process AsymmetricDiLoCoCoordinator memory budget (bf16-SR outer momentum, streaming apply),
     fp32 master-weight preservation (no bf16 truncation), exact token-weighted boundary limits (r=0, r=0.25, r=1),
     Muon/NorMuon first-moment dampening, and checkpoint state_dict/load_state_dict resume.
  4. Full 8-stream pp_transport loopback sync, SYNC_SOON time pacing, chunked fp32 snapshot cold-join,
     and fault-tolerant worker drop + rejoin.
  5. Variable-ratio shard partitioning in PinnedShardLoader (disjointness, exact resume, default invariance).
  6. train_lm.py --diloco-role coordinator/worker integration, --data-families + --resume-state gating,
     global WSD schedule + pre-decay milestone, and byte-identical single-GPU defaults.
  7. orrery-zero/ladder/rungs_r1_diloco.json 2-seed 150M equal-wall-clock ladder spec validation.
"""
from __future__ import annotations

import contextlib
import json
import secrets
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from transformers import PreTrainedTokenizerFast

from orrery import data_pipeline as dp, pp_transport, sparseloco as sl, train_lm
from orrery.checkpointing import load_state_file
from orrery.data_pipeline import PinnedShardLoader, compute_file_sha256
from orrery.modeling_orrery import OrreryConfig
from orrery.muon import HybridMuonAdamW


REPO_ROOT = Path(sl.__file__).resolve().parents[1]
LADDER_SPEC_PATH = REPO_ROOT / "orrery-zero" / "ladder" / "rungs_r1_diloco.json"


class _TinyTiedModel(torch.nn.Module):
    """Small model with 2D matrices (including 64x64+ tiles), 1D norm, scalar value_lam, and tied lm_head."""

    def __init__(self, d: int = 64, vocab: int = 128, seed: int = 0) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.embed = torch.nn.Embedding(vocab, d)
        self.proj = torch.nn.Linear(d, d, bias=False)
        self.mlp = torch.nn.Linear(d, d * 2, bias=False)
        self.norm = torch.nn.Parameter(torch.ones(d, dtype=torch.float32))
        self.value_lam = torch.nn.Parameter(torch.tensor([0.5], dtype=torch.float32))
        self.lm_head = torch.nn.Linear(d, vocab, bias=False)
        self.lm_head.weight = self.embed.weight  # tied storage
        with torch.no_grad():
            for p in (self.embed.weight, self.proj.weight, self.mlp.weight):
                p.copy_(torch.randn(p.shape, generator=g, dtype=torch.float32) * 0.05)


# ----------------------------------------------------------------------------------------------------------------
# 1. DCT-64 top-k (u12 + int4) push codec
# ----------------------------------------------------------------------------------------------------------------


def test_dct_matrix_is_orthonormal_and_1b_150m_shapes_need_zero_padding():
    c64 = sl._dct_matrix(64, "cpu")
    eye = torch.eye(64, dtype=torch.float32)
    assert torch.allclose(c64 @ c64.T, eye, atol=1e-5)
    assert torch.allclose(c64.T @ c64, eye, atol=1e-5)
    # Every 2D matrix of zero-core-1b-gqa and zero-core-150m-gqa tiles cleanly at 64x64.
    for shape in ((2048, 2048), (512, 2048), (5632, 2048), (32768, 2048), (768, 2688), (256, 768), (32768, 768)):
        tile = sl.dct_tile_size_for_shape(shape, block_size=64)
        assert tile == 64
        assert shape[0] % tile == 0 and shape[1] % tile == 0
    # 1D norms and tiny scalars stay exact fp32 (tile is None).
    assert sl.dct_tile_size_for_shape((2048,)) is None
    assert sl.dct_tile_size_for_shape((1,)) is None
    assert sl.dct_tile_size_for_shape((16, 16), small_threshold=2048) is None


def test_dct_pack_exact_wire_bytes_and_streaming_unpack_roundtrip():
    g = torch.Generator().manual_seed(7)
    # 128x128 = 4 exact 64x64 tiles; 3% of 4096 = 123 coeffs/tile -> 4 * 123 * 2B + 4 * 2B = 992B.
    w_big = torch.randn((128, 128), generator=g, dtype=torch.float32)
    w_odd = torch.randn((70, 66), generator=g, dtype=torch.float32)  # tests padded non-multiple-of-64 path
    w_small = torch.randn((64,), generator=g, dtype=torch.float32)
    template = {"big": torch.zeros_like(w_big), "odd": torch.zeros_like(w_odd), "small": torch.zeros_like(w_small)}

    ef: dict[str, torch.Tensor] = {}
    tensors, meta = sl.pack_dct_delta({"big": w_big, "odd": w_odd, "small": w_small}, ef, density=0.03, ef_dtype="fp32")
    assert meta["codec"] == "dct64_int4"
    assert tensors["dct_packed"].dtype == torch.uint16
    assert tensors["dct_scales"].dtype == torch.bfloat16
    assert tensors["small_fp32"].dtype == torch.float32

    big_entry = next(e for e in meta["layout"] if e["name"] == "big")
    assert big_entry["tile"] == 64 and big_entry["nr"] == 2 and big_entry["nc"] == 2 and big_entry["k"] == 123
    assert big_entry["p_len"] == 4 * 123 and big_entry["s_len"] == 4

    stream = sl.iter_unpack_dct_delta(tensors, meta, template)
    assert iter(stream) is stream  # true streaming generator
    unpacked = dict(stream)
    assert torch.equal(unpacked["small"], w_small)  # norms/1D exact fp32
    assert unpacked["big"].shape == w_big.shape and unpacked["odd"].shape == w_odd.shape
    # Reconstruction + residual == exact original tensor (zero lost signal).
    assert torch.allclose(unpacked["big"] + ef["big"], w_big, atol=1e-5)
    assert torch.allclose(unpacked["odd"] + ef["odd"], w_odd, atol=1e-5)


@pytest.mark.parametrize("ef_dtype", ["fp32", "bf16"])
def test_dct_error_feedback_converges_to_exact_delta(ef_dtype: str):
    g = torch.Generator().manual_seed(19)
    target = torch.randn((64, 64), generator=g, dtype=torch.float32)
    template = {"w": torch.zeros_like(target)}
    ef: dict[str, torch.Tensor] = {}
    sr_gen = torch.Generator(device="cpu").manual_seed(42)
    accum = torch.zeros_like(target)
    for step in range(25):
        inp = {"w": target if step == 0 else torch.zeros_like(target)}
        tensors, meta = sl.pack_dct_delta(inp, ef, density=0.10, ef_dtype=ef_dtype, sr_generator=sr_gen)
        recon = dict(sl.iter_unpack_dct_delta(tensors, meta, template))["w"]
        accum.add_(recon)
    rel_err = float((target - accum).norm() / target.norm())
    assert rel_err < (0.015 if ef_dtype == "fp32" else 0.04), f"EF failed to converge: rel_err={rel_err:.4f}"


def test_dct_codec_rejects_nonfinite_and_corrupted_payloads_preserving_ef():
    template = {"w": torch.zeros((64, 64), dtype=torch.float32), "b": torch.zeros((16,), dtype=torch.float32)}
    ef = {"w": torch.ones((64, 64), dtype=torch.float32)}
    next_ef: dict[str, torch.Tensor] = {}
    bad = torch.zeros((64, 64), dtype=torch.float32)
    bad[0, 0] = float("nan")
    with pytest.raises(ValueError, match="Non-finite"):
        sl.pack_dct_delta({"w": bad, "b": torch.zeros(16)}, ef, new_error_feedback=next_ef)
    assert torch.equal(ef["w"], torch.ones((64, 64), dtype=torch.float32))  # untouched on error

    # Valid bundle mutated in multiple ways must be refused before decode.
    tensors, meta = sl.pack_dct_delta({"w": torch.randn(64, 64), "b": torch.randn(16)}, {}, density=0.05)
    # 1. Corrupted INT4 nibble 15 (> 14)
    bad_p = dict(tensors)
    bad_p["dct_packed"] = tensors["dct_packed"].clone()
    bad_p["dct_packed"][0] = torch.tensor(0x000F, dtype=torch.uint16)
    with pytest.raises(ValueError, match="nibble"):
        list(sl.iter_unpack_dct_delta(bad_p, meta, template))
    # 2. Non-finite scale
    bad_s = dict(tensors)
    bad_s["dct_scales"] = tensors["dct_scales"].clone()
    bad_s["dct_scales"][0] = float("inf")
    with pytest.raises(ValueError, match="Non-finite scale"):
        list(sl.iter_unpack_dct_delta(bad_s, meta, template))
    # 3. Missing template key
    bad_meta = {**meta, "layout": [e for e in meta["layout"] if e["name"] != "b"]}
    with pytest.raises(ValueError, match="missing"):
        list(sl.iter_unpack_dct_delta(tensors, bad_meta, template))


# ----------------------------------------------------------------------------------------------------------------
# 2. Coupled Dense INT4 (g=64) delta-pull codec
# ----------------------------------------------------------------------------------------------------------------


def test_int4_g64_exact_wire_bytes_and_outer_ef_zero_bias():
    g = torch.Generator().manual_seed(11)
    u = torch.randn((128, 128), generator=g, dtype=torch.float32) * 0.01
    small = torch.randn((32,), generator=g, dtype=torch.float32) * 0.01
    template = {"w": torch.zeros_like(u), "s": torch.zeros_like(small)}

    # Single-shot byte math: 16384 * 0.5B + (16384/64) * 2B = 8192 + 512 = 8704B + 32*4B small = 8832B.
    ef: dict[str, torch.Tensor] = {}
    tensors, meta = sl.pack_int4_delta({"w": u, "s": small}, ef, group_size=64, ef_dtype="fp32")
    assert tensors["int4_packed"].numel() == 8192 and tensors["int4_packed"].dtype == torch.uint8
    assert tensors["int4_scales"].numel() == 256 and tensors["int4_scales"].dtype == torch.bfloat16
    assert meta["wire_bytes"] == 8192 + 512 + 128
    unpacked = dict(sl.iter_unpack_int4_delta(tensors, meta, template))
    assert torch.equal(unpacked["s"], small)
    cos = float(torch.nn.functional.cosine_similarity(u.reshape(-1), unpacked["w"].reshape(-1), dim=0))
    assert cos > 0.99

    # Over 10 rounds of small updates, outer error feedback satisfies exact conservation
    # (sum(hat_u) + e_T == sum(u)) and reduces cumulative drift >2x vs no-EF quantization.
    ef2: dict[str, torch.Tensor] = {}
    exact_sum = torch.zeros_like(u)
    hat_sum = torch.zeros_like(u)
    no_ef_sum = torch.zeros_like(u)
    for _ in range(10):
        step_u = torch.randn((128, 128), generator=g, dtype=torch.float32) * 1e-3
        exact_sum.add_(step_u)
        t_b, m_b = sl.pack_int4_delta({"w": step_u, "s": small}, ef2, group_size=64, ef_dtype="fp32")
        hat_sum.add_(dict(sl.iter_unpack_int4_delta(t_b, m_b, template))["w"])
        t_no, m_no = sl.pack_int4_delta({"w": step_u, "s": small}, {}, group_size=64, ef_dtype="fp32")
        no_ef_sum.add_(dict(sl.iter_unpack_int4_delta(t_no, m_no, template))["w"])
    # Exact telescoping conservation: transmitted sum + held residual == exact sum.
    conservation_err = float((hat_sum + ef2["w"] - exact_sum).norm() / exact_sum.norm())
    assert conservation_err < 1e-5, f"Outer EF conservation violated: {conservation_err:.2e}"
    rel_drift = float((exact_sum - hat_sum).norm() / exact_sum.norm())
    no_ef_drift = float((exact_sum - no_ef_sum).norm() / exact_sum.norm())
    assert rel_drift < 0.05, f"Outer EF cumulative drift too large: {rel_drift:.4f}"
    assert rel_drift < 0.45 * no_ef_drift, f"Outer EF did not beat no-EF: {rel_drift:.4f} vs {no_ef_drift:.4f}"


# ----------------------------------------------------------------------------------------------------------------
# 3. In-process coordinator math, memory budget, fp32 precision, dampening, and checkpointing
# ----------------------------------------------------------------------------------------------------------------


def test_coordinator_memory_budget_bf16_momentum_and_no_bf16_master_truncation():
    model = _TinyTiedModel(d=64, vocab=128, seed=3)
    # Plant sub-bf16 precision bits (bf16 ULP at 1.0 is 1/128 ~= 7.8e-3; 1e-5 is wiped by bf16 cast!).
    with torch.no_grad():
        model.proj.weight.fill_(1.0 + 1e-5)

    coord = sl.AsymmetricDiLoCoCoordinator(
        model, outer_lr=1.0, outer_momentum=0.0, momentum_dtype="bf16", pull_codec="fp32_exact"
    )
    mem = coord.memory_bytes()
    # Tied lm_head stored once; bf16 momentum is exactly half of fp32 weights.
    assert mem["momentum_bytes"] == mem["weights_bytes"] // 2
    assert mem["outer_ef_bytes"] == 0

    # No-op local step (zero delta) must preserve exact 1.0 + 1e-5 in fp32 (legacy HTTP pull truncated to 1.0).
    coord.step_round(model, main_tokens=1024, main_steps=1)
    assert abs(float(model.proj.weight[0, 0].item()) - (1.0 + 1e-5)) < 1e-7

    # Coupled INT4 pull also applies additively in fp32 -> preserves existing sub-bf16 master-weight bits!
    coord_i4 = sl.AsymmetricDiLoCoCoordinator(
        model, outer_lr=0.7, outer_momentum=0.7, momentum_dtype="bf16", pull_codec="int4_g64"
    )
    with torch.no_grad():
        model.proj.weight.sub_(1e-4)
    # Zero remote delta forces coupled INT4 path with non-zero local delta.
    zero_push = sl.pack_dct_delta({k: torch.zeros_like(v) for k, v in coord_i4.weights.items()}, {}, density=0.05)
    coord_i4.step_round(model, main_tokens=100, main_steps=1, remote_push=zero_push, remote_tokens=20, remote_steps=1)
    # Verify value is NOT rounded to a bf16 representable float.
    val = float(model.proj.weight[0, 0].item())
    as_bf16 = float(torch.tensor(val, dtype=torch.bfloat16).float().item())
    assert abs(val - as_bf16) > 1e-7


@pytest.mark.parametrize(
    ("main_tok", "main_steps", "rem_tok", "rem_steps", "expected_w"),
    [
        (1000, 100, 0, 0, 1.0),         # r = 0 -> exact single-GPU recovery
        (1000, 100, 250, 25, 0.8),      # r = 0.25, matched B=10 -> 1000 / 1250
        (1000, 100, 1000, 100, 0.5),    # r = 1.0, matched B=10 -> exact symmetric DiLoCo
    ],
)
def test_token_weighted_outer_aggregation_boundary_cases(
    main_tok: int, main_steps: int, rem_tok: int, rem_steps: int, expected_w: float
):
    base = _TinyTiedModel(d=64, vocab=128, seed=5)
    w0_init = {k: v.clone() for k, v in sl.canonical_state_dict(base).items() if k not in sl.tied_state_aliases(base)}

    # delta_norm_gate=0: these synthetic per-step norms differ by 12x, which the default delta-norm gate would skip.
    coord = sl.AsymmetricDiLoCoCoordinator(
        base, outer_lr=1.0, outer_momentum=0.0, momentum_dtype="fp32", pull_codec="fp32_exact", delta_norm_gate=0
    )
    # Construct known local displacements d0 (Main) and d1 (Remote).
    d0_map = {k: torch.full_like(v, 0.02) for k, v in w0_init.items()}
    d1_map = {k: torch.full_like(v, 0.06) for k, v in w0_init.items()}
    with torch.no_grad():
        for k, p in sl.canonical_state_dict(base).items():
            if k in d0_map:
                p.copy_(w0_init[k] - d0_map[k])
    if rem_tok > 0:
        remote_push = (d1_map, {"codec": "fp32_exact", "wire_bytes": 1})
        rec = coord.step_round(
            base,
            main_tokens=main_tok,
            main_steps=main_steps,
            remote_push=remote_push,
            remote_tokens=rem_tok,
            remote_steps=rem_steps,
        )
        # Convex merge: weights are the token shares and sum to 1 (the old FedNova weights summed to > 1).
        expected_delta = {k: expected_w * d0_map[k] + (1.0 - expected_w) * d1_map[k] for k in w0_init}
    else:
        rec = coord.step_round(base, main_tokens=main_tok, main_steps=main_steps)
        expected_delta = d0_map

    assert rec["weight_main"] == pytest.approx(expected_w, abs=1e-6)
    assert rec["global_tokens_seen"] == main_tok + rem_tok
    cur = sl.canonical_state_dict(base)
    for k in w0_init:
        assert torch.allclose(cur[k], w0_init[k] - expected_delta[k], atol=1e-6)
    # Tied lm_head stays identical to embed.
    assert torch.equal(base.lm_head.weight, base.embed.weight)


def test_damp_optimizer_first_moments_preserves_normuon_and_adamw_second_moments():
    model = _TinyTiedModel(d=64, vocab=128, seed=9)
    opt = HybridMuonAdamW.from_model(model, adam_lr=1e-3, muon_lr=1e-3, normuon=True, batched_ns=False)
    # Run one dummy step so momentum_buffer, normuon_v, exp_avg, exp_avg_sq are all populated.
    x = torch.randint(0, 128, (2, 8))
    h = model.proj(model.embed(x)) + model.norm + model.value_lam
    loss = (model.lm_head(h) ** 2).mean() + (model.mlp(h) ** 2).mean()
    loss.backward()
    opt.step()

    before_v = {id(p): st["normuon_v"].clone() for p, st in opt.state.items() if "normuon_v" in st}
    before_sq = {id(p): st["exp_avg_sq"].clone() for p, st in opt.state.items() if "exp_avg_sq" in st}
    before_m = {id(p): st["momentum_buffer"].clone() for p, st in opt.state.items() if "momentum_buffer" in st}
    before_ea = {id(p): st["exp_avg"].clone() for p, st in opt.state.items() if "exp_avg" in st}
    assert before_v and before_sq and before_m and before_ea

    n_damped = sl.damp_optimizer_first_moments(opt, 0.5)
    assert n_damped == len(before_m) + len(before_ea)
    for p, st in opt.state.items():
        if id(p) in before_v:
            assert torch.equal(st["normuon_v"], before_v[id(p)])
        if id(p) in before_sq:
            assert torch.equal(st["exp_avg_sq"], before_sq[id(p)])
        if id(p) in before_m:
            assert torch.allclose(st["momentum_buffer"], before_m[id(p)] * 0.5)
        if id(p) in before_ea:
            assert torch.allclose(st["exp_avg"], before_ea[id(p)] * 0.5)


def test_coordinator_state_dict_resume_is_exact_and_omits_duplicate_weights():
    m1 = _TinyTiedModel(d=64, vocab=128, seed=13)
    m2 = _TinyTiedModel(d=64, vocab=128, seed=13)
    sched = train_lm.make_lr_schedule("wsd", steps=1000, warmup=100, decay_frac=0.2, unit=100)
    c1 = sl.AsymmetricDiLoCoCoordinator(
        m1, outer_lr=0.7, outer_momentum=0.7, momentum_dtype="bf16", schedule=sched, min_remote_steps=1, min_remote_steps_frac=0.0
    )

    for r_idx in range(2):
        with torch.no_grad():
            for p in m1.parameters():
                p.add_(0.005 * (r_idx + 1))
        push = sl.pack_dct_delta({k: torch.full_like(v, 0.003) for k, v in c1.weights.items()}, {}, density=0.05)
        c1.step_round(m1, main_tokens=200, main_steps=2, remote_push=push, remote_tokens=50, remote_steps=1)

    saved = c1.state_dict()
    assert "weights" not in saved  # weights live in model_state_dict, never duplicated
    assert saved["version"] == 2 and saved["global_tokens_seen"] == 500

    # Restore into fresh model + coordinator and run round 3 identically on both.
    m2.load_state_dict(m1.state_dict())
    c2 = sl.AsymmetricDiLoCoCoordinator(
        m2, outer_lr=0.7, outer_momentum=0.7, momentum_dtype="bf16", schedule=sched, min_remote_steps=1, min_remote_steps_frac=0.0
    )
    c2.load_state_dict(saved, model=m2)

    with torch.no_grad():
        for p in m1.parameters():
            p.sub_(0.004)
        for p in m2.parameters():
            p.sub_(0.004)
    push3 = sl.pack_dct_delta({k: torch.full_like(v, -0.002) for k, v in c1.weights.items()}, {}, density=0.05)
    rec1 = c1.step_round(m1, main_tokens=200, main_steps=2, remote_push=push3, remote_tokens=50, remote_steps=1)
    rec2 = c2.step_round(m2, main_tokens=200, main_steps=2, remote_push=push3, remote_tokens=50, remote_steps=1)
    assert rec1["version"] == rec2["version"] == 3
    assert rec1["global_tokens_seen"] == rec2["global_tokens_seen"] == 750
    for k in c1.weights:
        assert torch.equal(c1.weights[k], c2.weights[k])
        assert torch.equal(c1.momentum[k], c2.momentum[k])


# ----------------------------------------------------------------------------------------------------------------
# 4. End-to-end pp_transport loopback sync, SYNC_SOON, chunked fp32 snapshot, and fault-drop/rejoin
# ----------------------------------------------------------------------------------------------------------------


def test_pp_transport_loopback_sync_coupled_exact_replica_and_fault_rejoin():
    key = pp_transport.PreSharedKey(secrets.token_bytes(32))
    cfg = pp_transport.ChannelConfig(
        run_id="test-diloco-v2",
        n_streams=2,
        recv_timeout=15.0,
        send_timeout=15.0,
        progress_timeout=10.0,
        heartbeat_interval=0.5,
        missed_heartbeats=3,
    )
    main_model = _TinyTiedModel(d=64, vocab=128, seed=21)
    node1_model = _TinyTiedModel(d=64, vocab=128, seed=99)  # different init; snapshot must overwrite exactly
    with torch.no_grad():
        main_model.proj.weight[0, 0] = 1.0 + 1e-5  # sub-bf16 precision check across wire snapshot

    sched = train_lm.make_lr_schedule("wsd", steps=1000, warmup=100, decay_frac=0.2, unit=100)
    coord = sl.AsymmetricDiLoCoCoordinator(
        main_model,
        outer_lr=0.7,
        outer_momentum=0.7,
        momentum_dtype="bf16",
        pull_codec="int4_g64",
        schedule=sched,
        snapshot_chunk_bytes=8192,  # force multi-chunk fp32 snapshot!
        min_remote_steps=1,  # the 1-step Node1 rounds below exercise the transport, not the gate
        min_remote_steps_frac=0.0,
    )
    host, port = coord.start_transport("127.0.0.1", 0, key, allowed_peer="127.0.0.1", config=cfg)
    worker = sl.AsymmetricDiLoCoWorker(host, port, "node1-9060xt", key, density=0.05, config=cfg)
    try:
        join = worker.connect_and_pull(node1_model, timeout=10.0)
        assert join["version"] == 0 and join["global_tokens_seen"] == 0
        # Multi-chunk fp32 snapshot must be bit-identical (including sub-bf16 bits!).
        assert torch.equal(node1_model.proj.weight, main_model.proj.weight)
        assert torch.equal(node1_model.lm_head.weight, main_model.lm_head.weight)

        # Before notify_sync_soon(), worker.should_sync() is False; after, True.
        assert worker.should_sync() is False
        assert coord.notify_sync_soon() is True
        deadline = time.monotonic() + 5.0
        while not worker.should_sync():
            assert time.monotonic() < deadline, "SYNC_SOON did not reach worker"
            time.sleep(0.01)

        # Round 1: Main does 5 steps (500 tok), Node1 does 1 step (100 tok) -> r=0.20, w_main=5/6.
        with torch.no_grad():
            for p in main_model.parameters():
                p.sub_(0.01)
            for p in node1_model.parameters():
                p.sub_(0.003)

        worker_result: dict[str, Any] = {}

        def _run_worker_sync() -> None:
            worker_result["rec"] = worker.push_and_pull(node1_model, local_steps=1, local_tokens=100, timeout=10.0)

        t = threading.Thread(target=_run_worker_sync)
        t.start()
        coord_rec = coord.step_round(main_model, main_tokens=500, main_steps=5, remote_wait_s=10.0)
        t.join(timeout=10.0)
        assert not t.is_alive()

        assert coord_rec["remote_participated"] is True
        assert coord_rec["version"] == 1
        assert coord_rec["global_tokens_seen"] == 600
        assert coord_rec["weight_main"] == pytest.approx(5.0 / 6.0, abs=1e-5)
        assert worker_result["rec"]["pulled_version"] == 1
        assert worker_result["rec"]["global_tokens_seen"] == 600
        assert worker_result["rec"]["lr_mult"] == pytest.approx(sched(600))
        # Coupled INT4 delta-pull leaves Main and Node1 BIT-IDENTICAL in fp32!
        for k in coord.weights:
            assert torch.equal(sl.canonical_state_dict(main_model)[k], sl.canonical_state_dict(node1_model)[k])

        # Fault-drop test: kill worker abruptly -> Coordinator must continue solo without crashing!
        worker.close()
        with torch.no_grad():
            for p in main_model.parameters():
                p.sub_(0.008)
        solo_rec = coord.step_round(main_model, main_tokens=500, main_steps=5, remote_wait_s=1.0)
        assert solo_rec["remote_participated"] is False
        assert solo_rec["version"] == 2
        assert solo_rec["weight_main"] == 1.0
        assert solo_rec["global_tokens_seen"] == 1100

        # Rejoin test: fresh worker reconnects, pulls exact fp32 snapshot at v=2, participates in v=3!
        worker2 = sl.AsymmetricDiLoCoWorker(host, port, "node1-9060xt", key, density=0.05, config=cfg)
        try:
            rejoin = worker2.connect_and_pull(node1_model, timeout=10.0)
            assert rejoin["version"] == 2 and rejoin["global_tokens_seen"] == 1100
            assert torch.equal(node1_model.proj.weight, main_model.proj.weight)

            with torch.no_grad():
                for p in main_model.parameters():
                    p.sub_(0.005)
                for p in node1_model.parameters():
                    p.sub_(0.002)

            res2: dict[str, Any] = {}
            t2 = threading.Thread(
                target=lambda: res2.setdefault(
                    "rec", worker2.push_and_pull(node1_model, local_steps=2, local_tokens=200, timeout=10.0)
                )
            )
            t2.start()
            rec3 = coord.step_round(main_model, main_tokens=500, main_steps=5, remote_wait_s=10.0)
            t2.join(timeout=10.0)
            assert not t2.is_alive()
            assert rec3["remote_participated"] is True and rec3["version"] == 3
            assert rec3["global_tokens_seen"] == 1800
            for k in coord.weights:
                assert torch.equal(sl.canonical_state_dict(main_model)[k], sl.canonical_state_dict(node1_model)[k])
        finally:
            worker2.close()
    finally:
        worker.close()
        coord.stop_transport()


# ----------------------------------------------------------------------------------------------------------------
# 5. Variable-ratio shard partitioning in PinnedShardLoader
# ----------------------------------------------------------------------------------------------------------------


def test_variable_ratio_shard_partitioning_disjoint_and_resumable(tmp_path: Path):
    shard = tmp_path / "train.bin"
    total = 2000
    arr = np.arange(total, dtype=np.dtype("<u2"))
    arr.tofile(shard)

    # Disjoint contiguous coverage across heterogeneous weights (1.0 : 0.25 -> 80% / 20%).
    b0 = dp.compute_worker_shard_bounds(total, 0, 2, [1.0, 0.25])
    b1 = dp.compute_worker_shard_bounds(total, 1, 2, [1.0, 0.25])
    assert b0 == (0, 1600) and b1 == (1600, 2000)

    with (
        PinnedShardLoader(shard, seq_len=10, batch_size=2, worker_rank=0, world_size=2, pin_memory=False, worker_weights=[1.0, 0.25]) as l0,
        PinnedShardLoader(shard, seq_len=10, batch_size=2, worker_rank=1, world_size=2, pin_memory=False, worker_weights=[1.0, 0.25]) as l1,
    ):
        assert l0.shard_len == 1600 and l1.shard_len == 400
        seen0, seen1 = [], []
        for _ in range(80):
            x, _ = l0.next_batch(torch.device("cpu"))
            seen0.extend(x.reshape(-1).tolist())
        for _ in range(20):
            x, _ = l1.next_batch(torch.device("cpu"))
            seen1.extend(x.reshape(-1).tolist())
        assert seen0 == list(range(0, 1600))
        assert seen1 == list(range(1600, 2000))
        assert set(seen0).isdisjoint(seen1)

        # State dict records normalized weights; equivalent scaled ratio [4.0, 1.0] resumes, mismatch [0.5, 0.5] refuses.
        st0 = l0.state_dict()
        assert st0["worker_weights"] == [pytest.approx(0.8), pytest.approx(0.2)]

    with PinnedShardLoader(shard, seq_len=10, batch_size=2, worker_rank=0, world_size=2, pin_memory=False, worker_weights=[4.0, 1.0]) as ok:
        ok.load_state_dict(st0)
        assert ok.cursor == 1600

    with PinnedShardLoader(shard, seq_len=10, batch_size=2, worker_rank=0, world_size=2, pin_memory=False, worker_weights=[0.5, 0.5]) as bad:
        with pytest.raises(ValueError, match="Worker weight split mismatch"):
            bad.load_state_dict(st0)

    # Default worker_weights=None emits exact legacy state_dict keys (no worker_weights key).
    with PinnedShardLoader(shard, seq_len=10, batch_size=2, worker_rank=0, world_size=2, pin_memory=False) as legacy:
        assert "worker_weights" not in legacy.state_dict()
        assert legacy.shard_start == 0 and legacy.shard_end == 1000

    with pytest.raises(ValueError, match="entries for world_size"):
        dp.normalize_worker_weights([1.0], 2)
    with pytest.raises(ValueError, match="finite positive"):
        dp.normalize_worker_weights([1.0, 0.0], 2)


# ----------------------------------------------------------------------------------------------------------------
# 6. train_lm.py integration: single-GPU invariance, --data-families + --resume-state, global WSD, loopback e2e
# ----------------------------------------------------------------------------------------------------------------


def _make_mini_env(tmp_path: Path, name: str = "fam0", n_tokens: int = 4096) -> tuple[Path, Path]:
    tok_dir = tmp_path / "tok"
    if not tok_dir.exists():
        from tokenizers import Tokenizer, models, pre_tokenizers

        tok_dir.mkdir(parents=True, exist_ok=True)
        vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2}
        for i in range(3, 64):
            vocab[f"t{i}"] = i
        raw = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<pad>"))
        raw.pre_tokenizer = pre_tokenizers.Whitespace()
        fast = PreTrainedTokenizerFast(tokenizer_object=raw, bos_token="<bos>", eos_token="<eos>", pad_token="<pad>")
        fast.save_pretrained(str(tok_dir))

    data_dir = tmp_path / name
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(100 + len(name))
    train_arr = rng.integers(3, 64, size=n_tokens, dtype=np.dtype("<u2"))
    train_arr[::64] = 1  # <bos>
    val_arr = rng.integers(3, 64, size=512, dtype=np.dtype("<u2"))
    val_arr[::64] = 1
    train_path = data_dir / "train.bin"
    val_path = data_dir / "val.bin"
    train_arr.tofile(train_path)
    val_arr.tofile(val_path)
    manifest = {
        "format_version": 1,
        "dataset": f"unit-{name}",
        "tokenizer_json_sha256": compute_file_sha256(tok_dir / "tokenizer.json"),
        "doc_ranges": {"tokenizer_skip": [0, 1], "val": [1, 10], "train": [10, 100]},
        "token_counts": {"val": int(val_arr.size), "train": int(train_arr.size)},
        "shards": {
            "val": {"filename": "val.bin", "num_tokens": int(val_arr.size), "num_bytes": int(val_arr.nbytes), "sha256": compute_file_sha256(val_path)},
            "train": {"filename": "train.bin", "num_tokens": int(train_arr.size), "num_bytes": int(train_arr.nbytes), "sha256": compute_file_sha256(train_path)},
        },
    }
    (data_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return data_dir, tok_dir


_MICRO_PRESET = dict(
    hidden_size=64,
    intermediate_size=128,
    num_prelude_layers=0,
    num_trunk_layers=2,
    num_coda_layers=0,
    num_recursions=1,
    max_recursions=1,
    num_attention_heads=4,
    num_key_value_heads=2,
    deltanet_heads=4,
    deltanet_head_dim=16,
    deltanet_chunk_size=8,
    deltanet_decay_mode="mamba2",
    prelude_layer_types=[],
    trunk_layer_types=["gqa", "gqa"],
    coda_layer_types=[],
    loop_lora_rank=0,
    use_loop_cond=False,
    use_prelude_injection=False,
    use_mor_gating=False,
    use_engram=False,
    num_experts=1,
    logit_softcap=30.0,
    use_chunked_ce=True,
    use_value_residual=False,
    max_position_embeddings=64,
)


def _tiny_train_argv(data_dir: Path, tok_dir: Path, out_dir: Path, *extra: str) -> list[str]:
    return [
        "--device", "cpu",
        "--preset", "tiny",
        "--data-dir", str(data_dir), "--tokenizer-dir", str(tok_dir),
        "--allow-legacy-tokenizer",
        "--seq-len", "16", "--batch-size", "2", "--grad-accum", "1",
        "--val-batches", "2", "--eval-every", "0", "--skip-init-eval", "--skip-samples",
        "--optimizer", "muon", "--no-batched-ns", "--normuon",
        "--seed", "1337", "--out", str(out_dir),
        *extra,
    ]


def test_train_lm_diloco_v2_allows_data_families_and_resume_with_worker_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setitem(train_lm.PRESETS, "tiny", dict(_MICRO_PRESET))
    fam0, tok_dir = _make_mini_env(tmp_path, "fam0", n_tokens=4096)
    fam1, _ = _make_mini_env(tmp_path, "fam1", n_tokens=4096)
    key_file = tmp_path / "pp.key"
    key_file.write_bytes(secrets.token_bytes(32))
    out_dir = tmp_path / "run_coord"

    fam_spec = json.dumps([
        {"name": "alpha", "manifest": str(fam0), "weight": 0.7},
        {"name": "beta", "manifest": str(fam1), "weight": 0.3},
    ])
    base_argv = [
        "--device", "cpu",
        "--preset", "tiny",
        "--data-families", fam_spec, "--tokenizer-dir", str(tok_dir),
        "--allow-legacy-tokenizer",
        "--seq-len", "16", "--batch-size", "2", "--grad-accum", "1",
        "--val-batches", "2", "--eval-every", "0", "--skip-init-eval", "--skip-samples",
        "--optimizer", "muon", "--no-batched-ns", "--normuon",
        "--world-size", "2", "--worker-rank", "0", "--worker-weights", "1.0,0.25",
        "--diloco-role", "coordinator", "--diloco-host", "127.0.0.1", "--diloco-port", "0",
        "--diloco-allowed-peer", "127.0.0.1", "--diloco-secret-file", str(key_file),
        "--diloco-streams", "2", "--diloco-sync-timeout", "0.2",
        "--sync-every", "2", "--save-state-every", "2",
        "--seed", "1337", "--out", str(out_dir),
    ]

    m1 = train_lm.main(base_argv + ["--steps", "4"])
    assert m1["sparseloco"] is True
    assert m1["diloco_v2"]["role"] == "coordinator"
    assert m1["diloco_v2"]["version"] == 2
    assert m1["diloco_v2"]["sync_rounds"] == 2

    step2_files = list((out_dir / "runs").glob("*/state.step000000002.pt"))
    assert len(step2_files) == 1
    saved_step2 = load_state_file(step2_files[0])
    assert "diloco_coordinator_state" in saved_step2["extra"]
    assert saved_step2["extra"]["diloco_coordinator_state"]["version"] == 1
    assert saved_step2["extra"]["run_config"]["data_order"]["worker_weights"] == [pytest.approx(0.8), pytest.approx(0.2)]

    final_uninterrupted = load_state_file(out_dir / "training_state.pt")

    # Resume from step 2 with identical --steps 4 at world_size=2 + --data-families must succeed without mismatch
    # and reproduce exact bit-identical final weights to the uninterrupted 4-step run!
    m2 = train_lm.main(base_argv + ["--steps", "4", "--resume-state", str(step2_files[0])])
    assert m2["steps_completed"] == 4
    assert m2["diloco_v2"]["version"] == 2
    assert m2["diloco_v2"]["sync_rounds"] == 2
    final_resumed = load_state_file(out_dir / "training_state.pt")
    for k in final_uninterrupted["model_state_dict"]:
        assert torch.equal(final_uninterrupted["model_state_dict"][k], final_resumed["model_state_dict"][k])


def test_train_lm_single_gpu_default_trajectory_is_byte_identical_and_ddp_still_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setitem(train_lm.PRESETS, "tiny", dict(_MICRO_PRESET))
    data_dir, tok_dir = _make_mini_env(tmp_path, "single", n_tokens=2048)
    out_a = tmp_path / "single_a"
    out_b = tmp_path / "single_b"
    ma = train_lm.main(_tiny_train_argv(data_dir, tok_dir, out_a, "--steps", "3", "--save-state-every", "3"))
    mb = train_lm.main(_tiny_train_argv(data_dir, tok_dir, out_b, "--steps", "3", "--save-state-every", "3"))
    assert ma["sparseloco"] is False
    assert "diloco_v2" not in ma
    st_a = load_state_file(out_a / "training_state.pt")
    st_b = load_state_file(out_b / "training_state.pt")
    assert "diloco_coordinator_state" not in st_a["extra"]
    assert "diloco_worker_state" not in st_a["extra"]
    assert "worker_weights" not in st_a["extra"]["run_config"]["data_order"]
    for k in st_a["model_state_dict"]:
        assert torch.equal(st_a["model_state_dict"][k], st_b["model_state_dict"][k])

    # --ddp + --diloco-role must be refused cleanly.
    with pytest.raises(ValueError, match="cannot be combined with --ddp"):
        train_lm.main(_tiny_train_argv(data_dir, tok_dir, tmp_path / "bad_ddp", "--ddp", "--diloco-role", "coordinator", "--steps", "1"))


def test_train_lm_diloco_v2_global_wsd_pre_decay_milestone_and_e2e_worker_loopback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setitem(train_lm.PRESETS, "tiny", dict(_MICRO_PRESET))
    # Separate data dirs (identical shard contents) so coordinator and worker threads never race on .verified_sha256.json.
    data_coord, tok_dir = _make_mini_env(tmp_path, "e2e_coord", n_tokens=8192)
    data_worker, _ = _make_mini_env(tmp_path, "e2e_worker", n_tokens=8192)
    key_file = tmp_path / "pp.key"
    key_file.write_bytes(secrets.token_bytes(32))

    # Pick a free ephemeral port cleanly.
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])

    out_coord = tmp_path / "out_coord"
    out_worker = tmp_path / "out_worker"
    worker_errors: list[BaseException] = []
    worker_metrics: dict[str, Any] = {}

    # 32 tok/step; total_tokens = 256 (8 solo steps), decay_frac = 0.25 -> stable_end = 192.
    # Coordinator waits for worker join (--diloco-wait-for-worker), syncs at step 2 with worker's 64 tokens,
    # jumping global_tokens_seen from 0 -> 128 in 2 Main steps, triggering pre-decay & hitting 256 in < 8 Main steps!
    coord_argv = _tiny_train_argv(
        data_coord, tok_dir, out_coord,
        "--total-tokens", "256", "--schedule", "wsd", "--warmup", "1", "--decay-frac", "0.25",
        "--world-size", "2", "--worker-rank", "0", "--worker-weights", "1.0,0.5",
        "--diloco-role", "coordinator", "--diloco-host", "127.0.0.1", "--diloco-port", str(port),
        "--diloco-allowed-peer", "127.0.0.1", "--diloco-secret-file", str(key_file),
        "--diloco-streams", "2", "--diloco-sync-timeout", "15.0", "--diloco-wait-for-worker", "15.0",
        "--diloco-min-remote-steps", "1", "--diloco-min-remote-steps-frac", "0",
        "--sync-every", "2", "--save-state-every", "2",
    )
    worker_argv = _tiny_train_argv(
        data_worker, tok_dir, out_worker,
        "--steps", "2", "--schedule", "wsd", "--warmup", "1", "--decay-frac", "0.25",
        "--world-size", "2", "--worker-rank", "1", "--worker-weights", "1.0,0.5",
        "--diloco-role", "worker", "--worker-id", "node1-test",
        "--diloco-host", "127.0.0.1", "--diloco-port", str(port),
        "--diloco-secret-file", str(key_file), "--diloco-streams", "2",
        "--diloco-sync-timeout", "15.0", "--sync-every", "2",
        "--save-state-every", "0",
    )

    def _run_worker() -> None:
        try:
            # connect() retries refused sockets until handshake_timeout, so starting concurrently is race-free.
            worker_metrics["out"] = train_lm.main(worker_argv)
        except BaseException as exc:  # pragma: no cover - surfaced below
            worker_errors.append(exc)

    wt = threading.Thread(target=_run_worker)
    wt.start()
    cm = train_lm.main(coord_argv)
    wt.join(timeout=30.0)
    assert not wt.is_alive()
    assert not worker_errors, f"worker failed: {worker_errors[0]!r}"

    assert cm["sparseloco"] is True
    assert cm["diloco_v2"]["remote_sync_rounds"] >= 1
    assert cm["diloco_v2"]["global_tokens_seen"] >= 256
    # Worker's 64 contributed tokens must shorten Main's step count below the 8 solo steps needed for 256 tokens.
    assert cm["steps_completed"] < 8
    assert worker_metrics["out"]["sparseloco"] is True
    assert worker_metrics["out"]["diloco_v2"]["sync_rounds"] >= 1
    # Confirm pre-decay milestone was saved on Coordinator despite multi-worker token jumps.
    milestones = list((out_coord / "runs").glob("*/milestone-pre-decay.pt"))
    assert milestones, "Expected write-once pre-decay milestone to be saved under DiLoCo v2 global WSD schedule"


# ----------------------------------------------------------------------------------------------------------------
# 7. 2-seed 150M equal-wall-clock ladder config validation (orrery-zero/ladder/rungs_r1_diloco.json)
# ----------------------------------------------------------------------------------------------------------------


def test_rungs_r1_diloco_json_is_valid_and_cli_flags_parse():
    assert LADDER_SPEC_PATH.is_file(), f"Missing ladder spec: {LADDER_SPEC_PATH}"
    doc = json.loads(LADDER_SPEC_PATH.read_text(encoding="utf-8"))
    assert doc["schema"] == "orrery-diloco-ladder-v1"
    assert doc["seeds"] == [1337, 2027]
    assert doc["confirmation_seed"] == 3407
    assert doc["decision_gates"]["costly_keep_floor_bpb"] == pytest.approx(0.006)
    assert doc["decision_gates"]["spread_mult_by_n"]["2"] == pytest.approx(3.16)
    assert doc["decision_gates"]["spread_mult_by_n"]["3"] == pytest.approx(1.5)
    assert doc["decision_gates"]["min_eta_150m"] >= 0.9

    # Baseline preset builds cleanly with C1 config overrides.
    defaults = doc["defaults"]
    assert defaults["preset"] == "zero-core-150m-gqa"
    preset_cfg = dict(train_lm.PRESETS[defaults["preset"]])
    preset_cfg.update(defaults["config_overrides"])
    cfg = OrreryConfig(**preset_cfg)
    assert cfg.attn_value_residual is True and cfg.intra_doc_mask is True

    # Every DiLoCo arm's coordinator and worker CLI flags parse cleanly via train_lm.build_arg_parser().
    parser = train_lm.build_arg_parser()
    rung_ids = [r["id"] for r in doc["rungs"]]
    assert {
        "R1_A0_150m_c1_base",
        "R1_A1_150m_diloco_eqtok",
        "R1_B1_150m_diloco_h30_rda",
        "R1_B2_150m_diloco_warmup_decay",
        "R1_A2_150m_diloco_eqwall",
    } <= set(rung_ids)
    assert doc["decision_gates"]["min_eta_150m"] >= 0.96
    for rung in doc["rungs"]:
        diloco = rung.get("diloco")
        if not diloco:
            continue
        c_args = parser.parse_args(diloco["coordinator_cli_flags"])
        w_args = parser.parse_args(diloco["worker_cli_flags"])
        assert c_args.diloco_role == "coordinator" and w_args.diloco_role == "worker"
        assert c_args.world_size == w_args.world_size == 2
        assert {c_args.worker_rank, w_args.worker_rank} == {0, 1}
        assert c_args.diloco_pull_codec == "int4_g64"
        assert w_args.diloco_push_codec == "dense_int4"
        assert w_args.diloco_push_ef is False
        assert w_args.diloco_fp16_patch_h2d is True


# ----------------------------------------------------------------------------------------------------------------
# 8. Round-2 regressions: eager validation + atomic pack, mid-round resume, --total-tokens worker exit, v2.1 upgrades
# ----------------------------------------------------------------------------------------------------------------


def test_malformed_remote_push_eager_reject_zero_partial_mutation_and_atomic_pack():
    # 1. Eager validation: calling iter_unpack_*_delta must raise ValueError BEFORE next() is called.
    m0 = _TinyTiedModel(d=64, vocab=128, seed=41)
    template = {k: v.detach().float().cpu().clone() for k, v in sl.canonical_state_dict(m0).items() if k not in sl.tied_state_aliases(m0)}
    dct_t, dct_m = sl.pack_dct_delta({k: torch.full_like(v, 0.01) for k, v in template.items()}, {}, density=0.05)
    bad_dct_t = dict(dct_t)
    bad_dct_t["dct_packed"] = dct_t["dct_packed"].clone()
    bad_dct_t["dct_packed"][0] = torch.tensor(0x000F, dtype=torch.uint16)  # illegal nibble 15
    with pytest.raises(ValueError, match="Corrupted INT4 nibble"):
        sl.iter_unpack_dct_delta(bad_dct_t, dct_m, template)
    with pytest.raises(ValueError, match="Corrupted INT4 nibble"):
        sl.iter_unpack_v2_delta(bad_dct_t, dct_m, template)

    int4_t, int4_m = sl.pack_int4_delta({k: torch.full_like(v, 0.01) for k, v in template.items()})
    bad_int4_t = dict(int4_t)
    bad_int4_t["int4_packed"] = int4_t["int4_packed"].clone()
    bad_int4_t["int4_packed"][0] = torch.tensor(0xFF, dtype=torch.uint8)
    with pytest.raises(ValueError, match="Corrupted INT4 nibble"):
        sl.iter_unpack_int4_delta(bad_int4_t, int4_m, template)

    keys = list(template.keys())
    bad_fp32 = {k: torch.full_like(template[k], 0.05) for k in keys}
    bad_fp32[keys[1]] = bad_fp32[keys[1]].clone()
    bad_fp32[keys[1]].view(-1)[0] = float("nan")
    with pytest.raises(ValueError, match="Invalid fp32_exact"):
        sl.iter_unpack_v2_delta(bad_fp32, {"codec": "fp32_exact"}, template)

    # 2. Atomic EF commit: pack_dct_delta / pack_int4_delta with in-place error_feedback must not partially mutate on error.
    ef_dct = {k: torch.full_like(template[k], 0.123) for k in keys}
    ef_dct_snap = {k: v.clone() for k, v in ef_dct.items()}
    with pytest.raises(ValueError, match="Non-finite"):
        sl.pack_dct_delta(bad_fp32, ef_dct, density=0.05, ef_dtype="fp32")
    for k in keys:
        assert torch.equal(ef_dct[k], ef_dct_snap[k])

    ef_int4 = {k: torch.full_like(template[k], 0.456) for k in keys}
    ef_int4_snap = {k: v.clone() for k, v in ef_int4.items()}
    with pytest.raises(ValueError, match="Non-finite"):
        sl.pack_int4_delta(bad_fp32, ef_int4, ef_dtype="fp32")
    for k in keys:
        assert torch.equal(ef_int4[k], ef_int4_snap[k])

    # 3. Live pp_transport peer sending bad DCT nibble & tensor-#1 NaN fp32_exact: step_round rejects & runs exact Main solo!
    key = pp_transport.PreSharedKey(secrets.token_bytes(32))
    cfg = pp_transport.ChannelConfig(
        run_id="test-bad-peer", n_streams=2, recv_timeout=5.0, send_timeout=5.0,
        progress_timeout=5.0, heartbeat_interval=0.5, missed_heartbeats=3,
    )
    peer_model = _TinyTiedModel(d=64, vocab=128, seed=41)
    for label, send_tensors, send_meta_base in (
        ("dct", bad_dct_t, dct_m),
        ("fp32", bad_fp32, {"codec": "fp32_exact", "wire_bytes": 100}),
    ):
        main_m = _TinyTiedModel(d=64, vocab=128, seed=41)
        coord = sl.AsymmetricDiLoCoCoordinator(main_m, outer_lr=1.0, outer_momentum=0.0, momentum_dtype="fp32")
        w_before = {k: v.clone() for k, v in coord.weights.items()}
        host, port = coord.start_transport("127.0.0.1", 0, key, allowed_peer="127.0.0.1", config=cfg)
        ch = pp_transport.connect(host, port, key, config=cfg, timeout=5.0)
        try:
            sl.recv_fp32_snapshot(ch, peer_model, step=0, timeout=5.0)
            ch.send(
                "diloco.push",
                send_tensors,
                {**send_meta_base, "step": 0, "microbatch": 0, "worker_id": f"bad-{label}", "base_version": 0, "local_steps": 1, "local_tokens": 100},
                timeout=5.0,
            )
            ch.flush(timeout=5.0)
            with torch.no_grad():
                for p in main_m.parameters():
                    p.sub_(0.02)
            rec = coord.step_round(main_m, main_tokens=500, main_steps=5, remote_wait_s=5.0)
            assert rec["remote_participated"] is False
            assert rec.get("remote_rejected")
            for k in w_before:
                assert torch.allclose(coord.weights[k], w_before[k] - 0.02, atol=1e-6), f"{label} polluted {k}"
        finally:
            ch.close(timeout=1.0)
            coord.stop_transport()


def test_mid_round_checkpoint_resume_preserves_tokens_and_weights_bitwise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setitem(train_lm.PRESETS, "tiny", dict(_MICRO_PRESET))
    data_dir, tok_dir = _make_mini_env(tmp_path, "midround", n_tokens=4096)
    key_file = tmp_path / "pp.key"
    key_file.write_bytes(secrets.token_bytes(32))

    def _argv(out_dir: Path, *extra: str) -> list[str]:
        return _tiny_train_argv(
            data_dir, tok_dir, out_dir,
            "--world-size", "2", "--worker-rank", "0", "--worker-weights", "1.0,0.25",
            "--diloco-role", "coordinator", "--diloco-host", "127.0.0.1", "--diloco-port", "0",
            "--diloco-allowed-peer", "127.0.0.1", "--diloco-secret-file", str(key_file),
            "--diloco-streams", "2", "--diloco-sync-timeout", "0.2",
            "--sync-every", "2", "--save-state-every", "1", "--keep-last", "5",
            *extra,
        )

    # A real trainer run must serialize the borrowed state before its context exits.
    checkpoint = sl.AsymmetricDiLoCoCoordinator.checkpoint_state
    serialize = torch.save
    active = []
    serialized = []

    @contextlib.contextmanager
    def observe_checkpoint(self, **kwargs):
        with checkpoint(self, **kwargs) as state:
            active.append(state)
            try:
                yield state
            finally:
                active.pop()

    def observe_save(obj, *args, **kwargs):
        if isinstance(obj, dict) and "diloco_coordinator_state" in (obj.get("extra") or {}):
            assert len(active) == 1
            assert obj["extra"]["diloco_coordinator_state"] is active[0]
            serialized.append(obj["step"])
        return serialize(obj, *args, **kwargs)

    out_full = tmp_path / "full4"
    with monkeypatch.context() as scoped:
        scoped.setattr(sl.AsymmetricDiLoCoCoordinator, "checkpoint_state", observe_checkpoint)
        scoped.setattr(torch, "save", observe_save)
        m_full = train_lm.main(_argv(out_full, "--steps", "4"))
    assert serialized == [1, 2, 3, 4]
    assert not active
    events = [json.loads(line) for line in (out_full / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    timings = [event["duration_s"] for event in events if event["event"] == "save"]
    assert len(timings) == len(serialized) and all(seconds >= 0 for seconds in timings)
    st_full = load_state_file(out_full / "training_state.pt")

    step1 = list((out_full / "runs").glob("*/state.step000000001.pt"))
    step2 = list((out_full / "runs").glob("*/state.step000000002.pt"))
    assert len(step1) == 1 and len(step2) == 1
    sd1 = load_state_file(step1[0])
    sd2 = load_state_file(step2[0])
    # Mid-round save persists round_anchor + round counters; sync-boundary save omits round_anchor (0 dup bytes).
    assert "round_anchor" in sd1["extra"]["diloco_coordinator_state"]
    assert sd1["extra"]["diloco_round_steps"] == 1 and sd1["extra"]["diloco_round_tokens"] == 32
    assert "round_anchor" not in sd2["extra"]["diloco_coordinator_state"]
    assert sd2["extra"]["diloco_round_steps"] == 0 and sd2["extra"]["diloco_round_tokens"] == 0

    out_res = tmp_path / "res4"
    m_res = train_lm.main(_argv(out_res, "--steps", "4", "--resume-state", str(step1[0])))
    st_res = load_state_file(out_res / "training_state.pt")
    assert m_res["diloco_v2"]["global_tokens_seen"] == m_full["diloco_v2"]["global_tokens_seen"] == 128
    for k in st_full["model_state_dict"]:
        assert torch.equal(st_full["model_state_dict"][k], st_res["model_state_dict"][k])


def test_total_tokens_diloco_shortfall_scaling_clean_worker_shutdown_and_final_milestone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setitem(train_lm.PRESETS, "tiny", dict(_MICRO_PRESET))
    key_file = tmp_path / "pp.key"
    key_file.write_bytes(secrets.token_bytes(32))

    # 1. Tight shard startup shortfall scaling: 300-tok shard -> rank 0 slice = 240 tok >= ceil(256 * 0.8) = 205 -> must NOT refuse at startup!
    d300, tok_dir = _make_mini_env(tmp_path, "tight300", n_tokens=300)
    with pytest.raises(dp.EpochWrapError):
        # Starts cleanly (passes startup shortfall check!), trains 7 steps (224 tok), only hits EpochWrapError solo at step 8.
        train_lm.main(_tiny_train_argv(
            d300, tok_dir, tmp_path / "tight_c",
            "--total-tokens", "256",
            "--world-size", "2", "--worker-rank", "0", "--worker-weights", "1.0,0.25",
            "--diloco-role", "coordinator", "--diloco-host", "127.0.0.1", "--diloco-port", "0",
            "--diloco-allowed-peer", "127.0.0.1", "--diloco-secret-file", str(key_file),
            "--diloco-streams", "2", "--diloco-sync-timeout", "0.1",
            "--sync-every", "2", "--save-state-every", "0",
        ))

    # 2. Both Coordinator and Worker pass --total-tokens 256 --schedule wsd --sync-every 2 -> BOTH exit cleanly at step 4!
    d_c, _ = _make_mini_env(tmp_path, "both_c", n_tokens=4096)
    d_w, _ = _make_mini_env(tmp_path, "both_w", n_tokens=4096)
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])

    out_c = tmp_path / "out_both_c"
    out_w = tmp_path / "out_both_w"
    w_err: list[BaseException] = []
    w_out: dict[str, Any] = {}

    def _run_w() -> None:
        try:
            w_out["m"] = train_lm.main(_tiny_train_argv(
                d_w, tok_dir, out_w,
                "--total-tokens", "256", "--schedule", "wsd", "--warmup", "1", "--decay-frac", "0.25",
                "--world-size", "2", "--worker-rank", "1", "--worker-weights", "1.0,1.0",
                "--diloco-role", "worker", "--worker-id", "w-both",
                "--diloco-host", "127.0.0.1", "--diloco-port", str(port),
                "--diloco-secret-file", str(key_file), "--diloco-streams", "2",
                "--diloco-sync-timeout", "10.0", "--sync-every", "2", "--save-state-every", "0",
            ))
        except BaseException as exc:  # pragma: no cover
            w_err.append(exc)

    wt = threading.Thread(target=_run_w)
    wt.start()
    c_out = train_lm.main(_tiny_train_argv(
        d_c, tok_dir, out_c,
        "--total-tokens", "256", "--schedule", "wsd", "--warmup", "1", "--decay-frac", "0.25",
        "--world-size", "2", "--worker-rank", "0", "--worker-weights", "1.0,1.0",
        "--diloco-role", "coordinator", "--diloco-host", "127.0.0.1", "--diloco-port", str(port),
        "--diloco-allowed-peer", "127.0.0.1", "--diloco-secret-file", str(key_file),
        "--diloco-streams", "2", "--diloco-sync-timeout", "10.0", "--diloco-wait-for-worker", "10.0",
        "--diloco-min-remote-steps", "1", "--diloco-min-remote-steps-frac", "0",
        "--sync-every", "2", "--save-state-every", "2",
    ))
    wt.join(timeout=20.0)
    assert not wt.is_alive()
    assert not w_err, f"Worker failed at --total-tokens completion: {w_err[0]!r}"
    assert 1 <= c_out["steps_completed"] < 8
    assert c_out["diloco_v2"]["global_tokens_seen"] >= 256
    assert 1 <= w_out["m"]["steps_completed"] < 8
    assert w_out["m"]["diloco_v2"]["global_tokens_seen"] == c_out["diloco_v2"]["global_tokens_seen"]
    # Coordinator must write milestone-final.pt (NOT clock-cap!) AND milestone-pre-decay.pt.
    final_ms = list((out_c / "runs").glob("*/milestone-final.pt"))
    pre_decay_ms = list((out_c / "runs").glob("*/milestone-pre-decay.pt"))
    assert len(final_ms) == 1, "Expected milestone-final.pt when stopping on hit_diloco_target"
    assert len(pre_decay_ms) == 1, "Expected milestone-pre-decay.pt even when final sync jumps into decay"
    final_state = load_state_file(final_ms[0])
    # When the pre-decay save lands on the final step, _save_state("final") does not save again: it marks the
    # already-saved state of that step as milestone "final" (rotator.mark_milestone links the same step file),
    # so the file keeps save_reason "pre-decay". Same step, same weights; anything else is a real bug.
    if final_state["extra"]["save_reason"] != "final":
        assert final_state["extra"]["save_reason"] == "pre-decay"
        assert final_state["step"] == load_state_file(pre_decay_ms[0])["step"]


def test_v21_upgrades_dense_int4_default_fednova_rda_lead_time_async_pull_and_fp16_patch():
    # Upgrade #1 & #2 defaults: dense_int4 + push_ef=False on Worker; outer_lr=0.85, outer_momentum=0.65 on Coordinator.
    m_def = _TinyTiedModel(d=64, vocab=128, seed=50)
    coord_def = sl.AsymmetricDiLoCoCoordinator(m_def)
    assert coord_def.outer_lr == pytest.approx(0.85)
    assert coord_def.outer_momentum == pytest.approx(0.65)
    key = pp_transport.PreSharedKey(secrets.token_bytes(32))
    w_def = sl.AsymmetricDiLoCoWorker("127.0.0.1", 29610, "n1", key)
    assert w_def.push_codec == "dense_int4" and w_def.push_ef is False
    w_dct = sl.AsymmetricDiLoCoWorker("127.0.0.1", 29610, "n1", key, push_codec="dct64_int4")
    assert w_dct.push_codec == "dct64_int4" and w_dct.push_ef is True

    # Upgrade #4: Exact FedNova weighting under mismatched batch sizes (B_0=100, H_0=10 vs B_1=50, H_1=20 -> T_0=T_1=1000).
    # Equal per-step drift g=0.01 -> d0 = H_0*g = 0.10, d1 = H_1*g = 0.20 -> unbiased FedNova must yield d_comb == 0.10 (NOT 0.15!).
    m_fn = _TinyTiedModel(d=64, vocab=128, seed=51)
    coord_fn = sl.AsymmetricDiLoCoCoordinator(
        m_fn, outer_lr=1.0, outer_momentum=0.0, momentum_dtype="fp32", pull_codec="fp32_exact", merge_weights="fednova"
    )
    w0 = {k: v.clone() for k, v in coord_fn.weights.items()}
    with torch.no_grad():
        for p in m_fn.parameters():
            p.sub_(0.10)
    r_push = ({k: torch.full_like(v, 0.20) for k, v in w0.items()}, {"codec": "fp32_exact"})
    rec_fn = coord_fn.step_round(
        m_fn, main_tokens=1000, main_steps=10, remote_push=r_push, remote_tokens=1000, remote_steps=20, remote_worker_id="n1"
    )
    assert rec_fn["weight_main"] == pytest.approx(0.5)
    assert rec_fn["weight_remote"] == pytest.approx(0.25)
    for k in w0:
        assert torch.allclose(coord_fn.weights[k], w0[k] - 0.10, atol=1e-6)

    # Upgrade #2: auto_outer_lr + outer_warmup_rounds + Weighted RDA on 2D non-embedding weights only.
    m_rda = _TinyTiedModel(d=64, vocab=128, seed=52)
    coord_rda = sl.AsymmetricDiLoCoCoordinator(
        m_rda, outer_lr=0.85, outer_momentum=0.65, momentum_dtype="fp32", pull_codec="fp32_exact",
        auto_outer_lr=True, outer_warmup_rounds=2, use_rda=True,
    )
    w_rda0 = {k: v.clone() for k, v in coord_rda.weights.items()}
    # Orthogonal displacements of equal norm 1.0 on proj.weight (2D non-embed) and embed.weight (embedding).
    d0_proj = torch.zeros_like(w_rda0["proj.weight"])
    d0_proj[0, 0] = 1.0
    d1_proj = torch.zeros_like(w_rda0["proj.weight"])
    d1_proj[0, 1] = 1.0
    d0_emb = torch.zeros_like(w_rda0["embed.weight"])
    d0_emb[0, 0] = 1.0
    d1_emb = torch.zeros_like(w_rda0["embed.weight"])
    d1_emb[0, 1] = 1.0
    with torch.no_grad():
        m_rda.proj.weight.sub_(d0_proj)
        m_rda.embed.weight.sub_(d0_emb)
    r_rda = (
        {k: (d1_proj if k == "proj.weight" else (d1_emb if k == "embed.weight" else torch.zeros_like(v))) for k, v in w_rda0.items()},
        {"codec": "fp32_exact"},
    )
    rec_rda = coord_rda.step_round(
        m_rda, main_tokens=100, main_steps=10, remote_push=r_rda, remote_tokens=100, remote_steps=10, remote_worker_id="n1"
    )
    # Round 0 warmup -> eff_outer_mom == 0.0; auto_outer_lr at r=1.0 -> 0.9.
    assert rec_rda["outer_mom_used"] == pytest.approx(0.0)
    assert rec_rda["outer_lr_used"] == pytest.approx(0.9)
    # RDA preserves full norm 1.0 on proj.weight (step norm = 0.9 * 1.0 = 0.9), while embed.weight stays plain avg (norm = 0.9 * sqrt(0.5)).
    step_proj_norm = float((w_rda0["proj.weight"] - coord_rda.weights["proj.weight"]).norm().item())
    step_emb_norm = float((w_rda0["embed.weight"] - coord_rda.weights["embed.weight"]).norm().item())
    assert step_proj_norm == pytest.approx(0.9, abs=1e-5)
    assert step_emb_norm == pytest.approx(0.9 * (0.5 ** 0.5), abs=1e-5)

    # Upgrade #3: lead-time SYNC_SOON formula, 1-slot async Pull TX, r_ema broadcast, zero push EF, and FP16-patch H2D.
    coord_fn.t_n1_ema = 18.0
    coord_fn.t_prep_ema = 6.0
    assert coord_fn.compute_lead_steps(50, t_main_ema=6.0, lead_mult=0.5) == 3  # ceil((9 + 6) / 6) = 3
    assert coord_fn.compute_lead_steps(50, t_main_ema=6.0, lead_mult=1.0) == 4  # ceil((18 + 6) / 6) = 4

    cfg = pp_transport.ChannelConfig(
        run_id="test-v21-async", n_streams=2, recv_timeout=10.0, send_timeout=10.0,
        progress_timeout=10.0, heartbeat_interval=0.5, missed_heartbeats=3,
    )
    m_main = _TinyTiedModel(d=64, vocab=128, seed=53)
    m_node = _TinyTiedModel(d=64, vocab=128, seed=54)
    coord_async = sl.AsymmetricDiLoCoCoordinator(
        m_main, async_pull_tx=True, min_remote_steps=1, min_remote_steps_frac=0.0
    )
    host, port = coord_async.start_transport("127.0.0.1", 0, key, allowed_peer="127.0.0.1", config=cfg)
    worker_async = sl.AsymmetricDiLoCoWorker(host, port, "n1-v21", key, fp16_patch_h2d=True, config=cfg)
    try:
        worker_async.connect_and_pull(m_node, timeout=10.0)
        for rd in range(2):
            with torch.no_grad():
                for p in m_main.parameters():
                    p.sub_(0.01)
                for p in m_node.parameters():
                    p.sub_(0.005)
            w_res: dict[str, Any] = {}
            wt = threading.Thread(
                target=lambda: w_res.setdefault(
                    "r", worker_async.push_and_pull(m_node, local_steps=2, local_tokens=200, step_time_s=12.0, timeout=10.0)
                )
            )
            wt.start()
            c_rec = coord_async.step_round(m_main, main_tokens=400, main_steps=4, remote_wait_s=10.0, is_final=(rd == 1))
            wt.join(timeout=10.0)
            assert not wt.is_alive()
            assert worker_async.error_feedback == {}  # push_ef=False frees Node1 EF RAM
            assert worker_async.r_ema == pytest.approx(0.5, abs=1e-4)
            assert coord_async.t_n1_ema > 0.0
            # FP16-patch H2D keeps anchor strictly synchronized with model and within < 1e-4 of Main.
            for k in worker_async.anchor:
                assert torch.equal(worker_async.anchor[k], sl.canonical_state_dict(m_node)[k].cpu())
                assert torch.allclose(sl.canonical_state_dict(m_node)[k], sl.canonical_state_dict(m_main)[k], atol=1e-4)
            if rd == 1:
                assert c_rec["training_complete"] is True
                assert w_res["r"]["training_complete"] is True
    finally:
        worker_async.close()
        coord_async.stop_transport()


def test_accept_loop_does_not_guillotine_boundary_offset_or_slow_handshakes(monkeypatch: pytest.MonkeyPatch):
    """Verify _accept_loop polls select() and gives active 17-socket handshakes full cfg.handshake_timeout."""
    key = pp_transport.PreSharedKey(secrets.token_bytes(32))
    cfg = pp_transport.ChannelConfig(
        run_id="test-accept-hs",
        n_streams=8,  # 17 sockets per handshake (ctrl + 8 c2s + 8 s2c)
        handshake_timeout=10.0,
        recv_timeout=10.0,
        send_timeout=10.0,
        progress_timeout=10.0,
        heartbeat_interval=0.5,
        missed_heartbeats=3,
    )
    main_m = _TinyTiedModel(d=64, vocab=128, seed=60)
    peer_m = _TinyTiedModel(d=64, vocab=128, seed=61)
    coord = sl.AsymmetricDiLoCoCoordinator(main_m)
    host, port = coord.start_transport("127.0.0.1", 0, key, allowed_peer="127.0.0.1", config=cfg)
    try:
        # 1. 5 consecutive boundary-offset joins (475-498ms) that used to hit the 0.5s accept() guillotine.
        for offset_s in (0.475, 0.482, 0.488, 0.493, 0.498):
            time.sleep(offset_s)
            w = sl.AsymmetricDiLoCoWorker(host, port, "n1-boundary", key, config=cfg)
            try:
                info = w.connect_and_pull(peer_m, timeout=10.0)
                assert info["version"] == 0
            finally:
                w.close()

        # 2. Deterministic >0.5s handshake (0.65s pause before first data socket) must succeed under full handshake_timeout.
        orig_open = pp_transport._open
        delayed = {"done": False}

        def _slow_first_data_open(*a: Any, **kw: Any) -> Any:
            if not kw.get("retry_refused", False) and not delayed["done"]:
                delayed["done"] = True
                time.sleep(0.65)
            return orig_open(*a, **kw)

        monkeypatch.setattr(pp_transport, "_open", _slow_first_data_open)
        w_slow = sl.AsymmetricDiLoCoWorker(host, port, "n1-slow-hs", key, config=cfg)
        try:
            info = w_slow.connect_and_pull(peer_m, timeout=10.0)
            assert info["version"] == 0
            assert delayed["done"] is True
        finally:
            w_slow.close()
    finally:
        t_stop0 = time.monotonic()
        coord.stop_transport()
        # Idle stop_transport() must wake cleanly via 0.2s select() poll without hanging.
        assert (time.monotonic() - t_stop0) < 2.0


# ----------------------------------------------------------------------------------------------------------------
# 5. Accept-loop robustness and bounded snapshot staging
# ----------------------------------------------------------------------------------------------------------------


def _loopback_cfg() -> pp_transport.ChannelConfig:
    return pp_transport.ChannelConfig(
        run_id="test-diloco-v2", n_streams=2, recv_timeout=15.0, send_timeout=15.0,
        progress_timeout=10.0, heartbeat_interval=0.5, missed_heartbeats=3,
    )


@pytest.mark.parametrize("exc_factory", [lambda: MemoryError("injected"), lambda: RuntimeError("injected")])
def test_accept_loop_survives_snapshot_send_failure_then_second_worker_joins(monkeypatch, exc_factory):
    monkeypatch.setattr(sl, "_ACCEPT_ERROR_BACKOFF_S", 0.05)
    key = pp_transport.PreSharedKey(secrets.token_bytes(32))
    cfg = _loopback_cfg()
    main_model = _TinyTiedModel(d=16, vocab=32, seed=3)
    coord = sl.AsymmetricDiLoCoCoordinator(
        main_model, outer_lr=0.7, outer_momentum=0.7, momentum_dtype="bf16", pull_codec="int4_g64",
        snapshot_chunk_bytes=2048,
    )
    real_send = sl.send_fp32_snapshot
    calls = {"n": 0}

    def flaky_send(*args: Any, **kwargs: Any) -> int:
        calls["n"] += 1
        if calls["n"] == 1:
            raise exc_factory()
        return real_send(*args, **kwargs)

    monkeypatch.setattr(sl, "send_fp32_snapshot", flaky_send)
    host, port = coord.start_transport("127.0.0.1", 0, key, allowed_peer="127.0.0.1", config=cfg)
    bad = sl.AsymmetricDiLoCoWorker(host, port, "bad", key, density=0.05, config=cfg)
    good = sl.AsymmetricDiLoCoWorker(host, port, "good", key, density=0.05, config=cfg)
    try:
        with pytest.raises(Exception):
            bad.connect_and_pull(_TinyTiedModel(d=16, vocab=32, seed=5), timeout=3.0)
        assert coord._accept_thread is not None and coord._accept_thread.is_alive()
        assert coord._peer is None and coord._pending_peer is None
        assert not coord._peer_joined.is_set()

        node1 = _TinyTiedModel(d=16, vocab=32, seed=77)
        join = good.connect_and_pull(node1, timeout=10.0)
        assert join["version"] == 0
        assert calls["n"] == 2
        for k, v in sl.canonical_state_dict(main_model).items():
            assert torch.equal(sl.canonical_state_dict(node1)[k], v)
        assert coord._accept_thread.is_alive()
    finally:
        bad.close()
        good.close()
        coord.stop_transport()


def test_async_pull_staging_memory_error_drops_peer_promptly_and_sync_continues_solo():
    key = pp_transport.PreSharedKey(secrets.token_bytes(32))
    cfg = _loopback_cfg()
    m_main = _TinyTiedModel(d=16, vocab=32, seed=3)
    m_node = _TinyTiedModel(d=16, vocab=32, seed=5)
    coord = sl.AsymmetricDiLoCoCoordinator(m_main, async_pull_tx=True)
    host, port = coord.start_transport("127.0.0.1", 0, key, allowed_peer="127.0.0.1", config=cfg)
    worker = sl.AsymmetricDiLoCoWorker(host, port, "n1-mem", key, config=cfg)
    try:
        worker.connect_and_pull(m_node, timeout=10.0)
        peer = coord._peer
        assert peer is not None
        real_send = peer.channel.send

        def failing_send(tag: str, *args: Any, **kwargs: Any) -> Any:
            if tag == sl._TAG_PULL:
                raise MemoryError("injected while staging the pull")
            return real_send(tag, *args, **kwargs)

        peer.channel.send = failing_send  # type: ignore[method-assign]
        w_err: list[BaseException] = []

        def _worker_round() -> None:
            try:
                worker.push_and_pull(m_node, local_steps=2, local_tokens=200, step_time_s=1.0, timeout=10.0)
            except BaseException as exc:  # noqa: BLE001 - the dropped peer makes the worker's pull fail
                w_err.append(exc)

        wt = threading.Thread(target=_worker_round, daemon=True)
        wt.start()
        coord.step_round(m_main, main_tokens=400, main_steps=4, remote_wait_s=10.0)
        t0 = time.monotonic()
        coord._join_pull_tx()
        assert time.monotonic() - t0 < 5.0
        assert coord._peer is None  # dropped, not left waiting out recv_timeout
        wt.join(timeout=15.0)
        assert not wt.is_alive()
        solo = coord.step_round(m_main, main_tokens=400, main_steps=4, remote_wait_s=0.1)
        assert solo["version"] == coord.version
    finally:
        worker.close()
        coord.stop_transport()


def test_start_transport_rejects_bad_peer_config_before_binding():
    key = pp_transport.PreSharedKey(secrets.token_bytes(32))
    coord = sl.AsymmetricDiLoCoCoordinator(_TinyTiedModel(d=16, vocab=32, seed=3))
    with pytest.raises(ValueError):
        coord.start_transport("127.0.0.1", 0, key, config=_loopback_cfg())
    with pytest.raises(ValueError):
        coord.start_transport("127.0.0.1", 0, key, allowed_peer="127.0.0.1", allow_any_peer=True,
                              config=_loopback_cfg())
    assert coord._listener is None


def test_snapshot_staging_never_requests_more_than_chunk_cap(monkeypatch):
    key = pp_transport.PreSharedKey(secrets.token_bytes(32))
    cfg = _loopback_cfg()
    requested: list[int] = []
    real_acquire = pp_transport._HostPool.acquire

    def spy(self, nbytes: int):
        requested.append(int(nbytes))
        return real_acquire(self, nbytes)

    monkeypatch.setattr(pp_transport._HostPool, "acquire", spy)
    cap = 4096
    weights = {f"w{i}": torch.full((256,), float(i), dtype=torch.float32) for i in range(40)}  # 40 KiB total, 1 KiB each
    listener = pp_transport.Listener("127.0.0.1", 0)
    out: dict[str, Any] = {}

    def _server() -> None:
        ch = listener.accept(key, config=cfg, allowed_peer="127.0.0.1", timeout=10.0)
        try:
            out["sent"] = sl.send_fp32_snapshot(ch, weights, step=0, meta={}, max_chunk_bytes=cap, timeout=10.0)
        finally:
            ch.close(timeout=2.0)

    t = threading.Thread(target=_server)
    t.start()
    cli = pp_transport.connect("127.0.0.1", listener.port, key, config=cfg, timeout=10.0)
    try:
        got = 0
        idx = 0
        total_chunks = None
        while total_chunks is None or idx < total_chunks:
            tensors, meta = cli.recv(sl._TAG_SNAP, step=0, microbatch=idx, timeout=10.0)
            total_chunks = int(meta["total_chunks"])
            got += len(tensors)
            idx += 1
        assert got == len(weights) and total_chunks > 1
    finally:
        t.join(timeout=10.0)
        cli.close(timeout=2.0)
        listener.close()
    assert out["sent"] == 40 * 1024
    assert requested and max(requested) <= cap


def test_time_checkpoint_defers_to_merge_and_reloads_exactly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """--diloco-periodic-time-save-at-sync: a wall-time save that comes due mid-round waits for the next merge.

    With a time interval that is always due and --sync-every 2, the control run saves after every step, while the
    deferring run saves only at round boundaries (step 2), and that state has no pending round anchor. Resuming it
    reproduces the control run's final weights bitwise, so the deferral changes when states are written, not training."""
    monkeypatch.setitem(train_lm.PRESETS, "tiny", dict(_MICRO_PRESET))
    data_dir, tok_dir = _make_mini_env(tmp_path, "boundary-only", n_tokens=4096)
    key_file = tmp_path / "pp.key"
    key_file.write_bytes(secrets.token_bytes(32))

    def argv(out: Path, *extra: str) -> list[str]:
        return _tiny_train_argv(
            data_dir, tok_dir, out,
            "--world-size", "2", "--worker-rank", "0", "--worker-weights", "1.0,0.25",
            "--diloco-role", "coordinator", "--diloco-host", "127.0.0.1", "--diloco-port", "0",
            "--diloco-allowed-peer", "127.0.0.1", "--diloco-secret-file", str(key_file),
            "--diloco-streams", "2", "--diloco-sync-timeout", "0.2", "--sync-every", "2",
            "--keep-last", "5", "--steps", "4", "--save-state-every", "0", "--save-every-minutes", "0.000001",
            *extra,
        )

    control = tmp_path / "control"
    changed = tmp_path / "changed"
    train_lm.main(argv(control))
    train_lm.main(argv(changed, "--diloco-periodic-time-save-at-sync"))

    assert len(list((control / "runs").glob("*/state.step000000001.pt"))) == 1
    assert not list((changed / "runs").glob("*/state.step000000001.pt"))
    assert not list((changed / "runs").glob("*/state.step000000003.pt"))
    (boundary,) = list((changed / "runs").glob("*/state.step000000002.pt"))
    saved = load_state_file(boundary)
    assert saved["extra"]["diloco_round_steps"] == 0
    assert "round_anchor" not in saved["extra"]["diloco_coordinator_state"]

    resumed = tmp_path / "resumed"
    train_lm.main(argv(resumed, "--diloco-periodic-time-save-at-sync", "--resume-state", str(boundary)))
    finals = [load_state_file(x / "training_state.pt") for x in (control, changed, resumed)]
    assert all(x["extra"]["diloco_coordinator_state"]["global_tokens_seen"] == 128 for x in finals)
    for k, v in finals[0]["model_state_dict"].items():
        assert torch.equal(v, finals[1]["model_state_dict"][k])
        assert torch.equal(v, finals[2]["model_state_dict"][k])
