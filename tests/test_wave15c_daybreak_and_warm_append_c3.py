"""Wave-15C regression tests: Daybreak lane01 (Ranks 1, 4, 7) + Wave-17 lane02 (A1/A2 warm append & C3 retrofit).

All tests run strictly on CPU with zero GPU VRAM and zero Python mmap attempts.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import safetensors
import torch
import torch.nn.functional as F

from orrery.configuration_orrery import OrreryConfig
from orrery.lowprec_training import verify_fp32_guards
from orrery.modeling_orrery import (
    OrreryForCausalLM,
    _save_pretrained_with_unloaded_experts,
    unfuse_projection_state_dict,
)
from orrery.posttrain_code import _verify_exported_weights_match_model
from orrery.retrofit_solo_safe_c3 import capture_features, convert
from orrery.sparse_adapters import configure_solo_safe_c3
from orrery.stream_grow_coder import stream_append_experts
from orrery.train_lm import (
    build_arg_parser as build_train_parser,
    compute_warm_append_progress,
    resolve_warm_append_origin,
    validate_warm_append_ramp,
)


@pytest.fixture(autouse=True)
def _cpu_no_mmap(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "")
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "")
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    assert not torch.cuda.is_available()

    orig_safe_open = safetensors.safe_open

    def _pread_safe_open(filename, *args, **kwargs):
        kwargs["backend"] = "pread"
        return orig_safe_open(filename, *args, **kwargs)

    monkeypatch.setattr(safetensors, "safe_open", _pread_safe_open)

    orig_torch_load = torch.load

    def _nommap_torch_load(*args, **kwargs):
        kwargs["mmap"] = False
        return orig_torch_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", _nommap_torch_load)


class _MetaTensor:
    is_meta = True
    shape = (1,)


class _DummyConfig:
    tie_word_embeddings = False

    def __init__(self, *, fail_after_write: bool = False, payload: str = '{"new": true}'):
        self.fail_after_write = fail_after_write
        self.payload = payload

    def save_pretrained(self, out_dir: Path) -> None:
        (Path(out_dir) / "config.json").write_text(self.payload, encoding="utf-8")
        if self.fail_after_write:
            raise OSError("injected config writer failure")


class _DummyGenConfig:
    def __init__(self, *, fail_after_write: bool = False, payload: str = '{"gen": true}'):
        self.fail_after_write = fail_after_write
        self.payload = payload

    def save_pretrained(self, out_dir: Path) -> None:
        (Path(out_dir) / "generation_config.json").write_text(self.payload, encoding="utf-8")
        if self.fail_after_write:
            raise OSError("injected generation_config writer failure")


def _make_unloaded_donor_model(
    donor_dir: Path,
    *,
    fail_config: bool = False,
    fail_gen_config: bool = False,
    gen_config: _DummyGenConfig | None = None,
) -> SimpleNamespace:
    donor_dir.mkdir(parents=True, exist_ok=True)
    raw = struct.pack("<f", 1.25)
    (donor_dir / "donor.safetensors").write_bytes(raw)
    manifest = {
        "a": {
            "shard": "donor.safetensors",
            "dtype": "F32",
            "shape": [1],
            "data_start": 0,
            "data_offsets": [0, 4],
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
    }
    return SimpleNamespace(
        _unloaded_inactive_experts_source_dir=str(donor_dir),
        _unloaded_inactive_experts_manifest=manifest,
        config=_DummyConfig(fail_after_write=fail_config),
        generation_config=gen_config if gen_config is not None else (_DummyGenConfig(fail_after_write=fail_gen_config) if fail_gen_config else None),
        state_dict=lambda: {"a": _MetaTensor()},
        modules=lambda: [],
    )


def _write_safetensors_bytes(path: Path, tensors: dict[str, torch.Tensor]) -> None:
    dtype_map = {torch.float32: "F32", torch.float16: "F16", torch.bfloat16: "BF16"}
    header: dict[str, object] = {"__metadata__": {"format": "pt"}}
    blobs: list[bytes] = []
    offset = 0
    for key, tensor in tensors.items():
        t = tensor.detach().cpu().contiguous()
        raw = bytes(memoryview(t.reshape(-1).view(torch.uint8).numpy()).cast("B"))
        header[key] = {"dtype": dtype_map[t.dtype], "shape": list(t.shape), "data_offsets": [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)
    hdr = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hdr += b" " * (-len(hdr) % 8)
    path.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"".join(blobs))


def _make_tiny_moe_config(
    *,
    num_experts: int = 3,
    top_k: int = 1,
    num_trunk_layers: int = 2,
    hidden_size: int = 8,
    intermediate_size: int = 16,
    shared_intermediate_size: int = 24,
    vocab_size: int = 64,
    use_aux_loss_free_router: bool = True,
    use_hero_router: bool = True,
) -> OrreryConfig:
    return OrreryConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        shared_expert_intermediate_size=shared_intermediate_size,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=hidden_size // 2,
        num_prelude_layers=0,
        num_trunk_layers=num_trunk_layers,
        num_coda_layers=0,
        num_recursions=1,
        prelude_layer_types=[],
        trunk_layer_types=["gqa"] * num_trunk_layers,
        coda_layer_types=[],
        num_experts=num_experts,
        num_experts_per_tok=top_k,
        use_aux_loss_free_router=use_aux_loss_free_router,
        use_hero_router=use_hero_router,
        router_aux_loss_coef=0.0,
        tie_word_embeddings=True,
        use_chunked_ce=False,
    )


def _save_tiny_model(model: OrreryForCausalLM, out_dir: Path, *, max_shard_size: str = "10GB") -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True, max_shard_size=max_shard_size)


# ---------------------------------------------------------------------------
# Deliverable A — Wave-17 lane01 Daybreak findings (Ranks 1, 4, 7)
# ---------------------------------------------------------------------------


def test_daybreak_rank1_stale_index_preserves_non_shards_and_removes_obsolete_shard(tmp_path: Path) -> None:
    donor = tmp_path / "donor"
    out = tmp_path / "out"
    out.mkdir()

    preserved = {
        "tokenizer.json": b'{"tokenizer": "keep-me"}',
        "config.json": b'{"config": "keep-or-replace-by-writer"}',
        "generation_config.json": b'{"gen": "keep-me"}',
        "model.cplm.safetensors": b"CPLM-SIDECAR-KEEP",
        "model-00000-of-00002.safetensors": b"INVALID-ZERO-IDX",
        "model-00003-of-00002.safetensors": b"INVALID-IDX-GT-TOTAL",
        "model-00001-of-00002.bin": b"INVALID-STEM-EXT-MIX",
        "custom_weights.safetensors": b"NON-CANONICAL-SHARD",
    }
    for name, data in preserved.items():
        (out / name).write_bytes(data)

    # 3 -> 1 shrink: all 3 genuine obsolete shards (including mixed Windows case) must be removed.
    valid_obsoletes = [
        out / "model-00001-of-00003.safetensors",
        out / "MODEL-00002-OF-00003.SAFETENSORS",
        out / "model-00003-of-00003.safetensors",
    ]
    for obs in valid_obsoletes:
        obs.write_bytes(b"OLD-SHARD-REMOVE")

    stale_wm = {f"t_{i}": name for i, name in enumerate([*preserved.keys(), *(p.name for p in valid_obsoletes)])}
    stale_wm["escape"] = "../outside.safetensors"
    (out / "model.safetensors.index.json").write_text(json.dumps({"weight_map": stale_wm}), encoding="utf-8")

    # Verify stale weight_map listing config.json does not unlink it prior to writer,
    # and all non-owned files remain byte-for-byte identical while genuine obsolete shards are removed.
    donor_model = _make_unloaded_donor_model(donor)
    saw_config_before_write: list[bool] = []
    saw_bak_before_write: list[bool] = []

    def _check_and_write_cfg(out_d: Path) -> None:
        saw_config_before_write.append((Path(out_d) / "config.json").exists())
        saw_bak_before_write.append(any(p.name.startswith("config.json.") and p.name.endswith(".bak") for p in Path(out_d).iterdir()))
        (Path(out_d) / "config.json").write_bytes(b'{"config": "written-by-config-saver"}')

    donor_model.config = SimpleNamespace(tie_word_embeddings=False, save_pretrained=_check_and_write_cfg)
    _save_pretrained_with_unloaded_experts(donor_model, out, max_shard_size=4096)

    assert saw_config_before_write == [False] and saw_bak_before_write == [True]
    assert (out / "config.json").read_bytes() == b'{"config": "written-by-config-saver"}'
    for name, expected in preserved.items():
        if name == "config.json":
            continue
        assert (out / name).read_bytes() == expected, f"non-owned file {name!r} was modified or deleted!"
    for obs in valid_obsoletes:
        assert not obs.exists(), f"genuine obsolete checkpoint shard {obs.name!r} should have been cleaned up"
    assert (out / "model.safetensors").exists()


def test_daybreak_rank4_fused_live_model_adopts_unfused_export_and_fails_on_perturbation(tmp_path: Path) -> None:
    cfg = SimpleNamespace(
        hidden_size=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=2,
        prelude_layer_types=(),
        trunk_layer_types=("gqa",),
        coda_layer_types=(),
        tie_word_embeddings=False,
    )
    torch.manual_seed(17)
    fused_qkv = torch.randn(4 + 2 + 2, 4, dtype=torch.float32)
    fused_gu = torch.randn(12, 4, dtype=torch.float32)
    fused_state = {
        "model.trunk.0.mixer.qkv_proj.weight": fused_qkv,
        "model.trunk.0.ffn.gate_up_proj.weight": fused_gu,
    }
    unfused_state = unfuse_projection_state_dict(fused_state, cfg)
    assert set(unfused_state) == {
        "model.trunk.0.mixer.q_proj.weight",
        "model.trunk.0.mixer.k_proj.weight",
        "model.trunk.0.mixer.v_proj.weight",
        "model.trunk.0.ffn.gate_proj.weight",
        "model.trunk.0.ffn.up_proj.weight",
    }

    export_dir = tmp_path / "export"
    export_dir.mkdir()
    _write_safetensors_bytes(export_dir / "model.safetensors", unfused_state)

    fused_model = SimpleNamespace(config=cfg, _modules={}, state_dict=lambda: fused_state)
    receipt_files = {"model.safetensors": "0" * 64}
    _verify_exported_weights_match_model(export_dir, fused_model, receipt_files)
    # Live model state_dict must stay fused (unmutated).
    assert set(fused_model.state_dict()) == {
        "model.trunk.0.mixer.qkv_proj.weight",
        "model.trunk.0.ffn.gate_up_proj.weight",
    }

    # Missing exported tensor -> must fail closed.
    missing = dict(unfused_state)
    missing.pop("model.trunk.0.ffn.up_proj.weight")
    missing_dir = tmp_path / "export_missing"
    missing_dir.mkdir()
    _write_safetensors_bytes(missing_dir / "model.safetensors", missing)
    with pytest.raises(ValueError, match="mismatch"):
        _verify_exported_weights_match_model(missing_dir, fused_model, receipt_files)

    # Extra exported tensor -> must fail closed.
    extra = dict(unfused_state)
    extra["model.trunk.0.ffn.extra.weight"] = torch.zeros(1, dtype=torch.float32)
    extra_dir = tmp_path / "export_extra"
    extra_dir.mkdir()
    _write_safetensors_bytes(extra_dir / "model.safetensors", extra)
    with pytest.raises(ValueError, match="unexpected tensor"):
        _verify_exported_weights_match_model(extra_dir, fused_model, receipt_files)

    # Perturb one byte -> must fail closed.
    perturbed = dict(unfused_state)
    perturbed["model.trunk.0.ffn.up_proj.weight"] = perturbed["model.trunk.0.ffn.up_proj.weight"].clone()
    perturbed["model.trunk.0.ffn.up_proj.weight"][0, 0] += 0.5
    bad_dir = tmp_path / "export_bad"
    bad_dir.mkdir()
    _write_safetensors_bytes(bad_dir / "model.safetensors", perturbed)
    with pytest.raises(ValueError, match="content does not match"):
        _verify_exported_weights_match_model(bad_dir, fused_model, receipt_files)


def test_daybreak_rank7_rollback_cleans_absent_configs_and_restores_existing(tmp_path: Path) -> None:
    donor = tmp_path / "donor"

    # Case 1: absent config.json created before writer raises -> removed by rollback.
    out_cfg = tmp_path / "out_absent_cfg"
    out_cfg.mkdir()
    with pytest.raises(OSError, match="injected config writer failure"):
        _save_pretrained_with_unloaded_experts(
            _make_unloaded_donor_model(donor, fail_config=True), out_cfg, max_shard_size=4096
        )
    assert not (out_cfg / "config.json").exists()
    assert not (out_cfg / "model.safetensors").exists()

    # Case 2: absent generation_config.json created before writer raises -> both new configs removed.
    out_gen = tmp_path / "out_absent_gen"
    out_gen.mkdir()
    with pytest.raises(OSError, match="injected generation_config writer failure"):
        _save_pretrained_with_unloaded_experts(
            _make_unloaded_donor_model(donor, fail_gen_config=True), out_gen, max_shard_size=4096
        )
    assert not (out_gen / "config.json").exists()
    assert not (out_gen / "generation_config.json").exists()
    assert not (out_gen / "model.safetensors").exists()

    # Case 3: pre-existing config.json & generation_config.json -> restored byte-for-byte.
    out_pre = tmp_path / "out_preexisting"
    out_pre.mkdir()
    orig_cfg = b'{"original": "config"}'
    orig_gen = b'{"original": "gen"}'
    (out_pre / "config.json").write_bytes(orig_cfg)
    (out_pre / "generation_config.json").write_bytes(orig_gen)
    with pytest.raises(OSError, match="injected generation_config writer failure"):
        _save_pretrained_with_unloaded_experts(
            _make_unloaded_donor_model(donor, fail_gen_config=True), out_pre, max_shard_size=4096
        )
    assert (out_pre / "config.json").read_bytes() == orig_cfg
    assert (out_pre / "generation_config.json").read_bytes() == orig_gen
    assert not (out_pre / "model.safetensors").exists()


# ---------------------------------------------------------------------------
# Deliverable B.1 — Wave-17 lane02 Warm Expert Append (A1 & A2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["A1", "A2"])
@pytest.mark.parametrize("top_k", [1, 2])
def test_wave17_warm_append_exact_step0_parity_and_a2_gradient(tmp_path: Path, mode: str, top_k: int) -> None:
    torch.manual_seed(17 + top_k)
    donor_cfg = _make_tiny_moe_config(num_experts=3, top_k=top_k)
    donor = OrreryForCausalLM(donor_cfg).float()
    with torch.no_grad():
        for mod in donor.modules():
            if hasattr(mod, "exp_probs_b") and mod.exp_probs_b is not None:
                mod.exp_probs_b.copy_(torch.tensor([0.2, -0.1, 0.3], dtype=torch.float32))
            if hasattr(mod, "hero_alpha") and mod.hero_alpha is not None:
                mod.hero_alpha.copy_(torch.tensor([0.15, -0.05, 0.25], dtype=torch.float32))

    donor_dir = tmp_path / f"donor_{mode}_k{top_k}"
    appended_dir = tmp_path / f"appended_{mode}_k{top_k}"
    _save_tiny_model(donor, donor_dir)

    stream_append_experts(donor_dir, appended_dir, num_experts=8, warm_append=mode)
    reloaded = OrreryForCausalLM.from_pretrained(appended_dir, local_files_only=True, disable_mmap=True).float()
    assert reloaded.config.warm_append_mode == mode
    assert reloaded.config.warm_append_base == 3
    assert reloaded.config.warm_append_progress == 0.0
    assert verify_fp32_guards(reloaded)["fp32_guards_ok"] is True

    ids = torch.randint(0, donor_cfg.vocab_size, (2, 8))
    donor.eval()
    reloaded.eval()
    with torch.no_grad():
        ref_logits = donor(input_ids=ids, use_cache=False).logits
        eval_logits = reloaded(input_ids=ids, use_cache=False).logits
    assert (eval_logits - ref_logits).abs().max().item() == 0.0

    # Train mode parity + step-0 router gradient check before any forced pass.
    donor.train()
    reloaded.train()
    reloaded.zero_grad(set_to_none=True)
    out = reloaded(input_ids=ids, use_cache=False)
    assert (out.logits - ref_logits).abs().max().item() == 0.0
    loss = F.cross_entropy(out.logits[:, :-1, :].reshape(-1, donor_cfg.vocab_size), ids[:, 1:].reshape(-1))
    loss.backward()

    router_new_grad_norms = []
    for mod in reloaded.modules():
        if getattr(mod, "append_mode", None) == mode:
            assert mod.router.weight.grad is not None
            router_new_grad_norms.append(mod.router.weight.grad[3:].float().norm().item())
    assert router_new_grad_norms
    if mode == "A2":
        assert all(n > 0.0 for n in router_new_grad_norms), f"A2 must give nonzero new-row grad: {router_new_grad_norms}"
    else:
        assert all(n == 0.0 for n in router_new_grad_norms), f"A1 guarded endpoint has zero new-row grad: {router_new_grad_norms}"

    # Forced-expert branch must bypass warm append.
    reloaded.freeze_for_expert(3, train_router=False, offload_inactive_experts=True, force_active=True)
    with torch.no_grad():
        forced_logits = reloaded(input_ids=ids, use_cache=False).logits
    assert torch.isfinite(forced_logits).all()

    # Refusing second append before warm append finishes.
    with pytest.raises(ValueError, match="Finish the previous append"):
        stream_append_experts(appended_dir, tmp_path / f"appended_again_{mode}_k{top_k}", num_experts=10, warm_append=mode)


def test_train_lm_append_ramp_steps_flag_parses() -> None:
    parser = build_train_parser()
    args = parser.parse_args(["--append-ramp-steps", "20"])
    assert args.append_ramp_steps == 20


def test_train_lm_warm_append_schedule_and_resume_continuity() -> None:
    # Fresh run: 0 -> 10 -> 20 with ramp_steps=20 gives 0.0 -> 0.5 -> 1.0.
    o_step, o_prog, denom = resolve_warm_append_origin(
        start_step=0, ramp_steps=20, saved_progress=0.0, resumed_extra=None
    )
    assert (o_step, o_prog, denom) == (0, 0.0, 20)
    assert compute_warm_append_progress(0, ramp_steps=denom, origin_step=o_step, origin_progress=o_prog) == 0.0
    assert compute_warm_append_progress(10, ramp_steps=denom, origin_step=o_step, origin_progress=o_prog) == 0.5
    assert compute_warm_append_progress(20, ramp_steps=denom, origin_step=o_step, origin_progress=o_prog) == 1.0
    assert compute_warm_append_progress(25, ramp_steps=denom, origin_step=o_step, origin_progress=o_prog) == 1.0

    # Mid-ramp --resume-state WITH origin metadata (no double-counting jump 0.5 -> 0.75!).
    o_step, o_prog, denom = resolve_warm_append_origin(
        start_step=10,
        ramp_steps=20,
        saved_progress=0.5,
        resumed_extra={"warm_append_origin_step": 0, "warm_append_origin_progress": 0.0},
    )
    assert compute_warm_append_progress(10, ramp_steps=denom, origin_step=o_step, origin_progress=o_prog) == 0.5
    assert compute_warm_append_progress(15, ramp_steps=denom, origin_step=o_step, origin_progress=o_prog) == 0.75
    assert compute_warm_append_progress(20, ramp_steps=denom, origin_step=o_step, origin_progress=o_prog) == 1.0

    # Mid-ramp --resume-state FALLBACK without origin metadata (legacy .pt state).
    o_step, o_prog, denom = resolve_warm_append_origin(
        start_step=10, ramp_steps=20, saved_progress=0.5, resumed_extra={}
    )
    assert (o_step, o_prog, denom) == (10, 0.5, 10)
    assert compute_warm_append_progress(10, ramp_steps=denom, origin_step=o_step, origin_progress=o_prog) == 0.5
    assert compute_warm_append_progress(15, ramp_steps=denom, origin_step=o_step, origin_progress=o_prog) == 0.75
    assert compute_warm_append_progress(20, ramp_steps=denom, origin_step=o_step, origin_progress=o_prog) == 1.0

    # Weight-only --resume (start_step=0, saved_progress=0.5, ramp_steps=10).
    o_step, o_prog, denom = resolve_warm_append_origin(
        start_step=0, ramp_steps=10, saved_progress=0.5, resumed_extra=None
    )
    assert compute_warm_append_progress(0, ramp_steps=denom, origin_step=o_step, origin_progress=o_prog) == 0.5
    assert compute_warm_append_progress(5, ramp_steps=denom, origin_step=o_step, origin_progress=o_prog) == 0.75
    assert compute_warm_append_progress(10, ramp_steps=denom, origin_step=o_step, origin_progress=o_prog) == 1.0

    # Invalid flag/config combinations.
    with pytest.raises(ValueError, match="warm append"):
        validate_warm_append_ramp(-1, warm_append_mode="A2", warm_append_progress=0.0, train_expert=None)
    with pytest.raises(ValueError, match="warm append"):
        validate_warm_append_ramp(10, warm_append_mode=None, warm_append_progress=0.0, train_expert=None)
    with pytest.raises(ValueError, match="warm append"):
        validate_warm_append_ramp(10, warm_append_mode="A2", warm_append_progress=0.0, train_expert=3)
    with pytest.raises(ValueError, match="Set --append-ramp-steps"):
        validate_warm_append_ramp(0, warm_append_mode="A2", warm_append_progress=0.5, train_expert=None)
    # Completed warm append (progress == 1.0) allows ramp_steps == 0.
    validate_warm_append_ramp(0, warm_append_mode="A2", warm_append_progress=1.0, train_expert=None)


# ---------------------------------------------------------------------------
# Deliverable B.2 — Wave-17 lane02 zero-mmap solo-safe C3 retrofit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sharded,rank", [(False, 0), (True, 4)])
def test_wave17_retrofit_solo_safe_c3_roundtrip_and_guards(tmp_path: Path, sharded: bool, rank: int) -> None:
    torch.manual_seed(43 + rank)
    cfg = _make_tiny_moe_config(num_experts=3, top_k=1, num_trunk_layers=2, hidden_size=8, intermediate_size=16, shared_intermediate_size=24)
    model = OrreryForCausalLM(cfg).float()
    with torch.no_grad():
        for mod in model.modules():
            if hasattr(mod, "exp_probs_b") and mod.exp_probs_b is not None:
                mod.exp_probs_b.copy_(torch.tensor([0.1, -0.2, 0.15], dtype=torch.float32))
            if hasattr(mod, "hero_alpha") and mod.hero_alpha is not None:
                mod.hero_alpha.copy_(torch.tensor([0.05, 0.1, -0.05], dtype=torch.float32))

    src_dir = tmp_path / f"src_s{int(sharded)}_r{rank}"
    _save_tiny_model(model, src_dir, max_shard_size="1KB" if sharded else "10GB")
    if sharded:
        assert (src_dir / "model.safetensors.index.json").is_file()
    else:
        assert (src_dir / "model.safetensors").is_file()

    # Capture ordinary CPU features for all 3 domains.
    feat_dir = tmp_path / f"feats_s{int(sharded)}_r{rank}"
    model.eval()
    batches = [(d, torch.randint(0, cfg.vocab_size, (2, 6))) for d in (0, 1, 2)]
    counts = capture_features(model, batches, feat_dir)
    assert set(counts) == {"model.trunk.0.ffn", "model.trunk.1.ffn"}
    assert all(c == 36 for c in counts.values())

    dst_dir = tmp_path / f"dst_s{int(sharded)}_r{rank}"
    receipt = convert(src_dir, dst_dir, feat_dir, rank=rank, ridge=0.01)
    assert receipt["rank"] == rank
    assert receipt["c3_tensors"] == (14 if rank else 10)
    assert (dst_dir / "model.safetensors.index.json").is_file()

    # Reload with unmodified HF loader + configure_solo_safe_c3.
    loaded = OrreryForCausalLM.from_pretrained(dst_dir, local_files_only=True, disable_mmap=True).float()
    sparse_counts = configure_solo_safe_c3(loaded)
    assert sparse_counts["trainable"] > 0

    probe = torch.randint(0, cfg.vocab_size, (3, 6))
    model.eval()
    loaded.eval()
    with torch.no_grad():
        ord_ref = model(input_ids=probe, use_cache=False).logits
        ord_new = loaded(input_ids=probe, use_cache=False).logits
    assert (ord_new - ord_ref).abs().max().item() == 0.0

    forced_refs = {}
    for e_idx in (0, 1, 2):
        model.freeze_for_expert(e_idx, train_router=False, offload_inactive_experts=True, force_active=True)
        loaded.freeze_for_expert(e_idx, train_router=False, offload_inactive_experts=True, force_active=True)
        with torch.no_grad():
            f_ref = model(input_ids=probe, use_cache=False).logits
            f_new = loaded(input_ids=probe, use_cache=False).logits
        assert (f_new - f_ref).abs().max().item() == 0.0
        forced_refs[e_idx] = f_ref

    # Reset back to ordinary dispatch, take 1 SGD step, confirm ordinary changes & forced stays 0.0!
    for mod in loaded.modules():
        if hasattr(mod, "_active_branch_expert"):
            mod._active_branch_expert = None
            mod._force_active_branch_weight = None
    configure_solo_safe_c3(loaded)
    loaded.train()
    opt = torch.optim.SGD([p for p in loaded.parameters() if p.requires_grad], lr=0.1)
    train_ids = torch.randint(0, cfg.vocab_size, (2, 8))
    out = loaded(input_ids=train_ids, use_cache=False)
    loss = F.cross_entropy(out.logits[:, :-1, :].reshape(-1, cfg.vocab_size), train_ids[:, 1:].reshape(-1))
    loss.backward()
    opt.step()

    loaded.eval()
    with torch.no_grad():
        ord_after = loaded(input_ids=probe, use_cache=False).logits
    assert (ord_after - ord_ref).abs().max().item() > 0.0
    for e_idx in (0, 1, 2):
        loaded.freeze_for_expert(e_idx, train_router=False, offload_inactive_experts=True, force_active=True)
        with torch.no_grad():
            f_after = loaded(input_ids=probe, use_cache=False).logits
        assert (f_after - forced_refs[e_idx]).abs().max().item() == 0.0

    # Negative guards: existing dst, repeat conversion, invalid rank.
    with pytest.raises(ValueError, match="fresh"):
        convert(src_dir, dst_dir, feat_dir, rank=rank)
    with pytest.raises(ValueError, match="pre-C3"):
        convert(dst_dir, tmp_path / f"repeat_s{int(sharded)}_r{rank}", feat_dir, rank=rank)
    for bad_rank in (-1, 257, True):
        with pytest.raises(ValueError, match="rank"):
            convert(src_dir, tmp_path / f"badrank_{bad_rank}_{int(sharded)}_{rank}", feat_dir, rank=bad_rank)  # type: ignore[arg-type]


def test_wave17_retrofit_rejects_path_traversal_and_missing_domain(tmp_path: Path) -> None:
    cfg = _make_tiny_moe_config(num_experts=3, top_k=1, num_trunk_layers=1)
    model = OrreryForCausalLM(cfg).float()
    src_dir = tmp_path / "src_trav"
    _save_tiny_model(model, src_dir, max_shard_size="10GB")

    # Malicious index pointing outside src_dir.
    bad_src = tmp_path / "bad_src_trav"
    bad_src.mkdir()
    (bad_src / "config.json").write_bytes((src_dir / "config.json").read_bytes())
    (bad_src / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"model.trunk.0.ffn.router.weight": "../src_trav/model.safetensors"}}),
        encoding="utf-8",
    )
    feat_dir = tmp_path / "feats_trav"
    model.eval()
    capture_features(model, [(0, torch.randint(0, cfg.vocab_size, (1, 4))), (1, torch.randint(0, cfg.vocab_size, (1, 4)))], feat_dir)

    with pytest.raises(ValueError, match="direct file name"):
        convert(bad_src, tmp_path / "dst_trav", feat_dir, rank=0)

    # Missing domain 2 in calibration features must be rejected.
    with pytest.raises(ValueError, match="all three training domains"):
        convert(src_dir, tmp_path / "dst_missing_dom", feat_dir, rank=0)

    # Malformed safetensors tensor entry (null / non-list data_offsets) must raise ValueError (not TypeError).
    bad_hdr_dir = tmp_path / "bad_hdr_dir"
    bad_hdr_dir.mkdir()
    (bad_hdr_dir / "config.json").write_bytes((src_dir / "config.json").read_bytes())
    raw_hdr = json.dumps({"__metadata__": {"format": "pt"}, "bad_tensor": None}, separators=(",", ":")).encode("utf-8")
    (bad_hdr_dir / "model.safetensors").write_bytes(struct.pack("<Q", len(raw_hdr)) + raw_hdr)
    with pytest.raises(ValueError, match="invalid tensor entry"):
        convert(bad_hdr_dir, tmp_path / "dst_bad_hdr", feat_dir, rank=0)

    # Malformed index metadata ("metadata": null) must raise ValueError (not AttributeError).
    bad_meta_dir = tmp_path / "bad_meta_dir"
    bad_meta_dir.mkdir()
    (bad_meta_dir / "config.json").write_bytes((src_dir / "config.json").read_bytes())
    (bad_meta_dir / "model-00001-of-00001.safetensors").write_bytes((src_dir / "model.safetensors").read_bytes())
    hdr_len = struct.unpack("<Q", (src_dir / "model.safetensors").read_bytes()[:8])[0]
    hdr_obj = json.loads((src_dir / "model.safetensors").read_bytes()[8 : 8 + hdr_len].decode("utf-8"))
    wm = {k: "model-00001-of-00001.safetensors" for k in hdr_obj if k != "__metadata__"}
    (bad_meta_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": "not-a-dict", "weight_map": wm}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="invalid index metadata"):
        convert(bad_meta_dir, tmp_path / "dst_bad_meta", feat_dir, rank=0)

    # Colon in destination basename must be rejected.
    with pytest.raises(ValueError, match="invalid destination name"):
        convert(src_dir, tmp_path / "bad:dst", feat_dir, rank=0)
