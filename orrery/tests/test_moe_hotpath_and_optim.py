"""CPU unit tests for MoE force-route fast-path, FP8 cache tie-break, Small-Block FP32 NS, MuonGS, ZClip, Delayed WD, and HERO-MoE."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from orrery import muon as M
from orrery import train_lm
from orrery.checkpointing import ResumeMismatchError
from orrery.configuration_orrery import OrreryConfig
from orrery.low_precision import is_fast_engine_eligible
from orrery.lowprec_training import (
    apply_sr_bf16_weights,
    convert_to_ocp_fp8_linear,
    verify_fp32_guards,
)
from orrery.modeling_orrery import FlexOlmoMoEFFN, OrreryForCausalLM
from orrery.muon import (
    HybridMuonAdamW,
    get_ns_small_block_fp32_dim,
    set_ns_small_block_fp32_dim,
    set_ns_turbo4_legacy,
)
from orrery.tests.tokenizer_fixture import TINY_VOCAB_SIZE, tiny_tokenizer_dir

TOK_DIR = tiny_tokenizer_dir()


@pytest.fixture(autouse=True)
def _reset_global_ns_switches():
    set_ns_turbo4_legacy(False)
    set_ns_small_block_fp32_dim(0)
    yield
    set_ns_turbo4_legacy(False)
    set_ns_small_block_fp32_dim(0)


def _moe_cfg(
    *,
    num_trunk_layers: int = 3,
    num_experts: int = 4,
    num_experts_per_tok: int = 2,
    use_hero_router: bool = False,
    use_aux_loss_free_router: bool = False,
    attn_value_residual: bool = False,
    router_aux_loss_coef: float = 0.02,
    hidden_size: int = 64,
    intermediate_size: int = 128,
) -> OrreryConfig:
    return OrreryConfig(
        vocab_size=TINY_VOCAB_SIZE,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        shared_expert_intermediate_size=intermediate_size,
        num_prelude_layers=0,
        num_trunk_layers=num_trunk_layers,
        num_coda_layers=0,
        num_recursions=1,
        max_recursions=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=hidden_size // 4,
        trunk_layer_types=["gqa"] * num_trunk_layers,
        use_loop_cond=False,
        use_engram=False,
        num_experts=num_experts,
        num_experts_per_tok=num_experts_per_tok,
        router_aux_loss_coef=router_aux_loss_coef,
        use_aux_loss_free_router=use_aux_loss_free_router,
        use_hero_router=use_hero_router,
        attn_value_residual=attn_value_residual,
        logit_softcap=0.0,
        use_chunked_ce=False,
        max_position_embeddings=64,
    )


def _build_tiny_shards(root: Path, *, seed: int = 13, n_train: int = 2048, n_val: int = 256) -> Path:
    data_dir = root / "shards"
    data_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        src_p = TOK_DIR / fname
        if src_p.is_file():
            shutil.copy2(src_p, data_dir / fname)
    tok_bytes = (data_dir / "tokenizer.json").read_bytes()
    tok_sha = hashlib.sha256(tok_bytes).hexdigest()
    vocab = len(json.loads(tok_bytes.decode("utf-8"))["model"]["vocab"])
    rng = np.random.default_rng(seed)
    tr = rng.integers(4, vocab, size=n_train, dtype=np.uint16)
    va = rng.integers(4, vocab, size=n_val, dtype=np.uint16)
    tr_path = data_dir / "train_0000.bin"
    va_path = data_dir / "val.bin"
    tr.tofile(tr_path)
    va.tofile(va_path)
    manifest = {
        "complete": True,
        "format_version": 2,
        "dtype": "uint16",
        "vocab_size": vocab,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "tokenizer_dir": ".",
        "tokenizer_json_sha256": tok_sha,
        "doc_ranges": {"tokenizer_skip": [0, 0], "val": [0, 16], "train": [16, 144]},
        "doc_counts": {"val": 16, "train": 128},
        "target_train_tokens": int(n_train),
        "token_counts": {"train": int(n_train), "val": int(n_val)},
        "shards": {
            "train_shards": [
                {
                    "filename": tr_path.name,
                    "doc_range": [16, 144],
                    "num_tokens": int(n_train),
                    "num_bytes": int(tr_path.stat().st_size),
                    "sha256": hashlib.sha256(tr_path.read_bytes()).hexdigest(),
                }
            ],
            "val": {
                "filename": va_path.name,
                "num_tokens": int(n_val),
                "num_bytes": int(va_path.stat().st_size),
                "sha256": hashlib.sha256(va_path.read_bytes()).hexdigest(),
            },
        },
    }
    (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return data_dir


# --------------------------------------------------------------------------------------------------------------
# 1. FlexOlmoMoEFFN.forward Force-Route Fast-Path
# --------------------------------------------------------------------------------------------------------------
def test_flexolmo_force_route_short_circuits_router_with_zero_loss_and_grad_diff(monkeypatch) -> None:
    torch.manual_seed(17)
    cfg = _moe_cfg(num_trunk_layers=3, num_experts=4, num_experts_per_tok=2, router_aux_loss_coef=0.05)
    fast_model = OrreryForCausalLM(cfg).float().train()
    ref_model = copy.deepcopy(fast_model).float().train()

    fast_model.freeze_for_expert(2, train_router=False, offload_inactive_experts=True, force_active=True)
    ref_model.freeze_for_expert(2, train_router=False, offload_inactive_experts=True, force_active=True)

    # Un-short-circuited reference forward on ref_model: run full router/softmax/topk/one_hot/aux_loss math.
    def _unshort_circuited_ffn_forward(
        self: FlexOlmoMoEFFN,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        record_expert_load: bool = True,
        return_expert_load: bool = False,
        prev_router_logits: torch.Tensor | None = None,
        return_router_logits: bool = False,
    ):
        _bsz, _seq_len, dim = x.shape
        flat = x.reshape(-1, dim)
        logits = self.router(flat)
        logits_f32 = logits.float()
        probs = torch.nn.functional.softmax(logits_f32, dim=-1)
        topk_vals, topk_idx = torch.topk(probs, self.top_k, dim=-1)
        topk_vals = (topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp(min=1e-9)).to(x.dtype)
        e_idx = int(self._active_branch_expert)
        routed_3d = self.experts[e_idx](x) * float(self._force_active_branch_weight)
        one_hot = torch.nn.functional.one_hot(topk_idx, num_classes=self.num_experts).float().sum(dim=1) / self.top_k
        f_i = one_hot.mean(dim=0)
        p_i = probs.mean(dim=0)
        aux_loss = self.router_aux_loss_coef * self.num_experts * (f_i * p_i).sum()
        out = self.shared_expert(x) + routed_3d
        if return_expert_load and return_router_logits:
            return out, aux_loss, None, logits_f32
        if return_expert_load:
            return out, aux_loss, None
        if return_router_logits:
            return out, aux_loss, logits_f32
        return out, aux_loss

    for blk in ref_model.model.trunk:
        monkeypatch.setattr(blk.ffn, "forward", _unshort_circuited_ffn_forward.__get__(blk.ffn, FlexOlmoMoEFFN))

    router_calls = {"fast": 0, "ref": 0}
    for blk in fast_model.model.trunk:
        orig_r = blk.ffn.router.forward

        def _spy_fast(inp, _orig=orig_r):
            router_calls["fast"] += 1
            return _orig(inp)

        monkeypatch.setattr(blk.ffn.router, "forward", _spy_fast)

    for blk in ref_model.model.trunk:
        orig_r = blk.ffn.router.forward

        def _spy_ref(inp, _orig=orig_r):
            router_calls["ref"] += 1
            return _orig(inp)

        monkeypatch.setattr(blk.ffn.router, "forward", _spy_ref)

    ids = torch.randint(0, TINY_VOCAB_SIZE, (2, 16), generator=torch.Generator().manual_seed(99))
    out_fast = fast_model(input_ids=ids, labels=ids)
    out_ref = ref_model(input_ids=ids, labels=ids)

    assert router_calls["fast"] == 0, "force-route short-circuit must skip self.router(flat) completely"
    assert router_calls["ref"] == 3

    assert (out_fast.logits - out_ref.logits).abs().max().item() == 0.0
    assert (out_fast.ce_loss - out_ref.ce_loss).abs().max().item() == 0.0
    assert (out_fast.loss - out_ref.loss).abs().max().item() == 0.0

    out_fast.ce_loss.backward()
    out_ref.ce_loss.backward()

    checked_grads = 0
    for (n_f, p_f), (n_r, p_r) in zip(fast_model.named_parameters(), ref_model.named_parameters()):
        assert n_f == n_r
        assert p_f.requires_grad == p_r.requires_grad
        if p_f.requires_grad:
            assert p_f.grad is not None and p_r.grad is not None
            assert (p_f.grad - p_r.grad).abs().max().item() == 0.0, f"grad mismatch on {n_f}"
            checked_grads += 1
        else:
            assert p_f.grad is None and p_r.grad is None
    assert checked_grads == 9  # 3 layers * 3 SwiGLU projections on expert 2

    # Return tuple arity contract for return_expert_load / return_router_logits combinations
    ffn = fast_model.model.trunk[0].ffn
    x_in = torch.randn(2, 5, cfg.hidden_size)
    r00 = ffn(x_in, return_expert_load=False, return_router_logits=False)
    r10 = ffn(x_in, return_expert_load=True, return_router_logits=False)
    r01 = ffn(x_in, return_expert_load=False, return_router_logits=True)
    r11 = ffn(x_in, return_expert_load=True, return_router_logits=True)
    assert len(r00) == 2 and r00[1].dtype == torch.float32 and r00[1].item() == 0.0
    assert len(r10) == 3 and r10[2] is None
    assert len(r01) == 3 and r01[2] is None
    assert len(r11) == 4 and r11[2] is None and r11[3] is None


# --------------------------------------------------------------------------------------------------------------
# 2. OCP-FP8 Weight-Cache Frozen-First Tie-Break
# --------------------------------------------------------------------------------------------------------------
def test_ocp_fp8_weight_cache_prioritizes_frozen_weights_on_size_ties() -> None:
    class _ToyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # Registered BEFORE frozen equal-sized layers so naive stable sort by size alone would pick trainable!
            self.train_eq_a = nn.Linear(256, 256, bias=False)
            self.train_eq_b = nn.Linear(256, 256, bias=False)
            self.frozen_eq_a = nn.Linear(256, 256, bias=False)
            self.frozen_eq_b = nn.Linear(256, 256, bias=False)
            self.train_big = nn.Linear(512, 256, bias=False)
            self.frozen_eq_a.weight.requires_grad = False
            self.frozen_eq_b.weight.requires_grad = False

    m = _ToyModel()
    # recipe="tensorwise", cache_weights_mode="fwd" -> bytes_per_elem = 1.0:
    # train_big = 131,072 B; each eq = 65,536 B. Cap = 131,072 + 2 * 65,536 = 262,144 B (fits big + exactly 2 eqs).
    cap_bytes = 512 * 256 + 2 * (256 * 256)
    converted = convert_to_ocp_fp8_linear(
        m,
        recipe="tensorwise",
        cache_weight_scales=True,
        cache_fp8_weights=True,
        cache_weights_mode="fwd",
        cache_fp8_weights_max_bytes=cap_bytes,
        strict=True,
    )
    assert converted == 5
    assert m.train_big.cache_fp8_weights is True
    assert m.frozen_eq_a.cache_fp8_weights is True
    assert m.frozen_eq_b.cache_fp8_weights is True
    assert m.train_eq_a.cache_fp8_weights is False
    assert m.train_eq_b.cache_fp8_weights is False


# --------------------------------------------------------------------------------------------------------------
# 3. Small-Block FP32 Newton-Schulz Guard (arXiv:2612.08388)
# --------------------------------------------------------------------------------------------------------------
def test_small_block_fp32_ns_guard_forces_fp32_and_bypasses_bf16_xspace(monkeypatch) -> None:
    # Pretend device is CUDA so turbo4 BF16 X-space would normally fire unless bypassed by small_block_fp32_dim.
    monkeypatch.setattr(M, "_turbo4_bf16_xspace", lambda fg, dt: not fg and not M._NS_TURBO4_LEGACY)

    seen_dtypes: list[torch.dtype] = []
    full_symmul_calls = {"single": 0, "batched": 0}
    orig_sym, orig_symb = M.symmul, M.symmul_batched
    orig_mm, orig_bmm = torch.mm, torch.bmm

    def _spy_sym(x: torch.Tensor) -> torch.Tensor:
        seen_dtypes.append(x.dtype)
        if x.ndim == 2 and max(x.shape) == 256 and min(x.shape) == 64:
            full_symmul_calls["single"] += 1
        return orig_sym(x)

    def _spy_symb(x: torch.Tensor) -> torch.Tensor:
        seen_dtypes.append(x.dtype)
        if x.ndim == 3 and max(x.shape[1:]) == 256 and min(x.shape[1:]) == 64:
            full_symmul_calls["batched"] += 1
        return orig_symb(x)

    def _spy_mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        seen_dtypes.extend((a.dtype, b.dtype))
        return orig_mm(a, b)

    def _spy_bmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        seen_dtypes.extend((a.dtype, b.dtype))
        return orig_bmm(a, b)

    monkeypatch.setattr(M, "symmul", _spy_sym)
    monkeypatch.setattr(M, "symmul_batched", _spy_symb)
    monkeypatch.setattr(torch, "mm", _spy_mm)
    monkeypatch.setattr(torch, "bmm", _spy_bmm)

    g_small_bf16 = torch.randn(64, 256, generator=torch.Generator().manual_seed(31)).to(torch.bfloat16)
    gb_small_bf16 = g_small_bf16.unsqueeze(0).repeat(2, 1, 1)

    # RED baseline (dim=0): takes gpu_bf16_xspace (4 full-shape symmuls)
    assert get_ns_small_block_fp32_dim() == 0
    M._ns_turbo4_single_core(g_small_bf16, steps=4)
    M._ns_turbo4_batched_core(gb_small_bf16, steps=4)
    assert full_symmul_calls["single"] == 4
    assert full_symmul_calls["batched"] == 4

    # GREEN (dim=128 >= min(64, 256)=64): bypasses gpu_bf16_xspace -> 1 full-shape symmul in FP32, returns G.dtype (bf16)
    set_ns_small_block_fp32_dim(128)
    assert get_ns_small_block_fp32_dim() == 128
    seen_dtypes.clear()
    full_symmul_calls["single"] = full_symmul_calls["batched"] = 0

    out_t4 = M._ns_turbo4_single_core(g_small_bf16, steps=4)
    out_t4_b = M._ns_turbo4_batched_core(gb_small_bf16, steps=4)
    out_ns5 = M._ns5_single_core(g_small_bf16, steps=5)
    out_ns5_b = M._ns5_batched_core(gb_small_bf16, steps=5)

    assert full_symmul_calls["single"] == 1
    assert full_symmul_calls["batched"] == 1
    assert seen_dtypes and all(dt == torch.float32 for dt in seen_dtypes)
    for out in (out_t4, out_t4_b, out_ns5, out_ns5_b):
        assert out.dtype == torch.bfloat16

    # Matrices with min(rows, cols) > dim (e.g. 192 > 128) still take the fast X-space branch
    g_large = torch.randn(192, 384, generator=torch.Generator().manual_seed(32)).to(torch.bfloat16)
    large_calls = {"n": 0}

    def _spy_large(x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2 and tuple(x.shape) == (192, 384):
            large_calls["n"] += 1
        return orig_sym(x)

    monkeypatch.setattr(M, "symmul", _spy_large)
    M._ns_turbo4_single_core(g_large, steps=4)
    assert large_calls["n"] == 4

    with pytest.raises(ValueError, match="small_block_fp32_dim"):
        set_ns_small_block_fp32_dim(-1)


def test_small_block_fp32_cli_and_resume_free_policy(tmp_path: Path) -> None:
    parser = train_lm.build_arg_parser()
    base = parser.parse_args([])
    assert "muon_small_block_fp32_dim" not in train_lm.precision_path_opts_from_args(base)

    args = parser.parse_args(["--muon-small-block-fp32-dim", "512"])
    train_lm._validate_run_args(args)
    pp = train_lm.apply_precision_path_opts(args)
    assert pp["muon_small_block_fp32_dim"] == 512
    assert get_ns_small_block_fp32_dim() == 512

    with pytest.raises(ValueError, match="--muon-small-block-fp32-dim"):
        train_lm._validate_run_args(parser.parse_args(["--muon-small-block-fp32-dim", "-4"]))
    with pytest.raises(ValueError, match="--muon-small-block-fp32-dim"):
        train_lm._validate_run_args(parser.parse_args(["--optimizer", "adamw", "--muon-small-block-fp32-dim", "512"]))

    # Resume-free proof: interrupt after step 1 of a 2-step run, then resume with --muon-small-block-fp32-dim 512
    from orrery.tests.test_run_survivability import _interrupt_at

    data_dir = _build_tiny_shards(tmp_path)
    out_dir = tmp_path / "run_sb"
    common = [
        "--device", "cpu",
        "--allow-legacy-tokenizer",
        "--data-dir", str(data_dir),
        "--out", str(out_dir),
        "--preset", "tiny",
        "--hidden-size", "64",
        "--intermediate-size", "128",
        "--num-attention-heads", "4",
        "--num-key-value-heads", "2",
        "--trunk-layers", "2",
        "--seq-len", "32",
        "--batch-size", "2",
        "--grad-accum", "1",
        "--steps", "2",
        "--val-tokens", "64",
        "--skip-init-eval",
        "--skip-samples",
        "--save-state-every", "1",
        "--allow-epochs",
    ]
    with pytest.MonkeyPatch.context() as mp:
        _interrupt_at(mp, 2)
        with pytest.raises(KeyboardInterrupt):
            train_lm.main(common)
    m2 = train_lm.main([*common, "--resume-state", "latest", "--muon-small-block-fp32-dim", "512"])
    assert m2["resumed_from_step"] == 1
    assert m2["steps_completed"] == 2


# --------------------------------------------------------------------------------------------------------------
# 4. MuonGS Radial Gram-Schmidt Projection (arXiv:2610.37647)
# --------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("normuon", [False, True])
def test_muon_gs_radial_orthogonality_unbatched_and_batched(normuon: bool) -> None:
    class _SplitAndPlainModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.plain_a = nn.Linear(64, 48, bias=False)
            self.plain_b = nn.Linear(64, 48, bias=False)
            # Equal-split fused gate_up_proj [96, 64] -> (48, 48)
            self.gate_up_proj = nn.Linear(64, 96, bias=False)
            self.gate_up_proj.weight._muon_split_sizes = (48, 48)
            # Unequal-split fused GQA qkv_proj [128, 64] -> (64, 32, 32)
            self.qkv_proj = nn.Linear(64, 128, bias=False)
            self.qkv_proj.weight._muon_split_sizes = (64, 32, 32)

    torch.manual_seed(42)
    base_m = _SplitAndPlainModel().float()

    # Align gradient strictly with current weight W so unprojected Muon has maximal radial component along W!
    def _set_radial_grads(mod: nn.Module) -> None:
        for p in mod.parameters():
            p.grad = p.detach().clone()

    # RED check: without muon_gs, update direction has strong positive inner product with W
    m_no_gs = copy.deepcopy(base_m)
    w0_plain = m_no_gs.plain_a.weight.detach().clone()
    opt_no = HybridMuonAdamW.from_model(
        m_no_gs, muon_lr=1e-2, weight_decay=0.0, batched_ns=True, normuon=normuon, muon_gs=False
    )
    _set_radial_grads(m_no_gs)
    opt_no.step()
    delta_no = w0_plain - m_no_gs.plain_a.weight.detach()
    cos_no = abs(float((delta_no * w0_plain).sum() / (delta_no.norm() * w0_plain.norm())))
    assert cos_no > 0.25

    # GREEN check: with muon_gs=True, every 2D logical slice update is orthogonal to W_slice in both paths
    results: dict[bool, dict[str, torch.Tensor]] = {}
    for batched in (False, True):
        m_gs = copy.deepcopy(base_m)
        before = {k: v.detach().clone() for k, v in m_gs.named_parameters()}
        opt_gs = HybridMuonAdamW.from_model(
            m_gs, muon_lr=1e-2, weight_decay=0.0, batched_ns=batched, normuon=normuon, muon_gs=True
        )
        _set_radial_grads(m_gs)
        opt_gs.step()
        after = {k: v.detach().clone() for k, v in m_gs.named_parameters()}
        results[batched] = after

        for name, p in m_gs.named_parameters():
            w_old = before[name]
            delta = w_old - after[name]
            splits = getattr(p, "_muon_split_sizes", None) or (w_old.shape[0],)
            off = 0
            for sz in splits:
                w_s = w_old.narrow(0, off, sz).float()
                d_s = delta.narrow(0, off, sz).float()
                off += sz
                assert d_s.norm().item() > 0.0
                cos_radial = abs(float((d_s * w_s).sum() / (d_s.norm() * w_s.norm())))
                assert cos_radial < 1e-6, f"batched={batched} {name}: radial cosine {cos_radial} != 0"

    for name in results[False]:
        torch.testing.assert_close(results[False][name], results[True][name], rtol=1e-5, atol=1e-6)


# --------------------------------------------------------------------------------------------------------------
# 5. ZClip Adaptive Spike Clipping (arXiv:2504.02507) & Delayed Weight Decay (arXiv:2611.17876)
# --------------------------------------------------------------------------------------------------------------
def test_zclip_attenuates_outlier_spike_without_poisoning_ema() -> None:
    p1 = nn.Parameter(torch.ones(16, dtype=torch.float32))
    p2 = nn.Parameter(torch.ones(16, dtype=torch.float32))
    tracker = train_lm.ZClipTracker(thres=2.5, alpha=0.97, warmup_steps=20)

    def _set_norm(target_g: float) -> None:
        # Total L2 norm across (p1.grad, p2.grad) = sqrt(32 * v^2) = target_g
        val = target_g / math.sqrt(32.0)
        p1.grad = torch.full_like(p1, val)
        p2.grad = torch.full_like(p2, val)

    # First 22 finite baseline steps around g ~ 0.40 +/- 0.02
    for step_i in range(22):
        g_in = 0.40 + (0.02 if step_i % 2 == 0 else -0.02)
        _set_norm(g_in)
        raw_g, eff_clip, fired = train_lm.zclip_clip_grads_(
            [p1, p2], grad_clip=1.0, zclip_tracker=tracker
        )
        assert abs(raw_g - g_in) < 1e-5
        assert fired is False
        assert eff_clip == 1.0

    mu_before_spike = tracker.mu
    std_before_spike = math.sqrt(tracker.var)
    expected_target = min(1.0, mu_before_spike + 2.5 * std_before_spike)
    assert expected_target < 0.55

    # Inject a massive 12.0 gradient spike on step 23
    _set_norm(12.0)
    raw_g, eff_clip, fired = train_lm.zclip_clip_grads_(
        [p1, p2], grad_clip=1.0, zclip_tracker=tracker
    )
    assert fired is True
    assert abs(raw_g - 12.0) < 1e-4
    assert abs(eff_clip - expected_target) < 1e-6

    post_norm = float(torch.nn.utils.get_total_norm([p1.grad, p2.grad]).item())
    assert abs(post_norm - expected_target) < 1e-5

    # EMA must have updated with min(g, target_norm) == expected_target, NOT 12.0!
    expected_mu_after = 0.97 * mu_before_spike + 0.03 * expected_target
    assert abs(tracker.mu - expected_mu_after) < 1e-6
    assert tracker.mu < 0.45


def test_delayed_weight_decay_curve_and_end_to_end_train_loop(tmp_path: Path, monkeypatch) -> None:
    # 0.30 delay -> 0.0 on [0, 0.30), linear ramp 0 -> 1 over [0.30, 0.40], 1.0 on [0.40, 1.0]
    assert train_lm.delayed_wd_multiplier(0.0, 0.30) == 0.0
    assert train_lm.delayed_wd_multiplier(0.299, 0.30) == 0.0
    assert abs(train_lm.delayed_wd_multiplier(0.30, 0.30) - 0.0) < 1e-9
    assert abs(train_lm.delayed_wd_multiplier(0.35, 0.30) - 0.5) < 1e-9
    assert abs(train_lm.delayed_wd_multiplier(0.40, 0.30) - 1.0) < 1e-9
    assert train_lm.delayed_wd_multiplier(0.85, 0.30) == 1.0

    # Tail-clamped ramp when 1 - wd_delay_frac < 0.10 (e.g. 0.96 -> ramp span 0.04)
    assert train_lm.delayed_wd_multiplier(0.95, 0.96) == 0.0
    assert abs(train_lm.delayed_wd_multiplier(0.98, 0.96) - 0.5) < 1e-9
    assert train_lm.delayed_wd_multiplier(1.0, 0.96) == 1.0

    parser = train_lm.build_arg_parser()
    assert "wd_delay_frac" not in train_lm.optim_opts_from_args(parser.parse_args([]))
    assert "muon_gs" not in train_lm.optim_opts_from_args(parser.parse_args([]))
    oo = train_lm.optim_opts_from_args(parser.parse_args(["--muon-gs", "--wd-delay-frac", "0.4"]))
    assert oo["muon_gs"] is True and oo["wd_delay_frac"] == 0.4

    for bad_argv, match in (
        (["--wd-delay-frac", "-0.1"], "--wd-delay-frac"),
        (["--wd-delay-frac", "1.0"], "--wd-delay-frac"),
        (["--zclip-thres", "-1.0"], "--zclip-thres"),
        (["--zclip-alpha", "1.0"], "--zclip-alpha"),
        (["--zclip-alpha", "0.0"], "--zclip-alpha"),
        (["--optimizer", "adamw", "--muon-gs"], "--muon-gs"),
    ):
        with pytest.raises(ValueError, match=match):
            train_lm._validate_run_args(parser.parse_args(bad_argv))

    # End-to-end 10-step CPU run with --wd-delay-frac 0.5 (steps 0..4 => 0.0; step 5 => 0.0; step 6..9 => 1.0)
    data_dir = _build_tiny_shards(tmp_path)
    observed_muon_wds: list[float] = []
    observed_adam_decay_wds: list[float] = []
    observed_nodecay_wds: list[float] = []
    orig_step = HybridMuonAdamW.step

    def _spy_step(self: HybridMuonAdamW, closure=None):
        for g in self.param_groups:
            if g.get("use_muon", False):
                observed_muon_wds.append(float(g["weight_decay"]))
            elif any(p.ndim >= 2 and p.shape[0] < 32 for p in g["params"]):
                observed_adam_decay_wds.append(float(g["weight_decay"]))
            else:
                observed_nodecay_wds.append(float(g["weight_decay"]))
        return orig_step(self, closure=closure)

    monkeypatch.setattr(HybridMuonAdamW, "step", _spy_step)
    train_lm.main([
        "--device", "cpu",
        "--allow-legacy-tokenizer",
        "--data-dir", str(data_dir),
        "--out", str(tmp_path / "run_wd"),
        "--preset", "tiny",
        "--hidden-size", "64",
        "--intermediate-size", "128",
        "--num-attention-heads", "4",
        "--num-key-value-heads", "2",
        "--trunk-layers", "2",
        "--seq-len", "32",
        "--batch-size", "2",
        "--grad-accum", "1",
        "--steps", "10",
        "--warmup", "1",
        "--weight-decay", "0.10",
        "--wd-delay-frac", "0.50",
        "--zclip-thres", "2.5",
        "--zclip-alpha", "0.95",
        "--muon-gs",
        "--val-tokens", "64",
        "--skip-init-eval",
        "--skip-samples",
        "--save-every-minutes", "0",
        "--allow-epochs",
    ])
    assert len(observed_muon_wds) == 10
    # sched_frac = step / 10: steps 0..4 (<0.5) => 0.0; step 5 (0.50) => 0.0; steps 6..9 (>=0.60) => 0.10
    for seq_wds in (observed_muon_wds, observed_adam_decay_wds):
        assert len(seq_wds) == 10
        assert seq_wds[:6] == [0.0] * 6
        for wd_val in seq_wds[6:]:
            assert abs(wd_val - 0.10) < 1e-9
    assert observed_nodecay_wds and all(v == 0.0 for v in observed_nodecay_wds)


# --------------------------------------------------------------------------------------------------------------
# 6. HERO-MoE Zero-Init Cross-Layer Router Fusion (arXiv:2609.32581)
# --------------------------------------------------------------------------------------------------------------
def test_hero_moe_config_validation_zero_init_parity_and_learning() -> None:
    with pytest.raises(ValueError, match="use_hero_router=True requires num_experts > 1"):
        OrreryConfig(num_experts=1, use_hero_router=True)

    torch.manual_seed(77)
    base_cfg = _moe_cfg(num_trunk_layers=3, num_experts=4, num_experts_per_tok=2, use_hero_router=False)
    hero_cfg = _moe_cfg(num_trunk_layers=3, num_experts=4, num_experts_per_tok=2, use_hero_router=True)

    m_base = OrreryForCausalLM(base_cfg).float().train()
    m_hero = OrreryForCausalLM(hero_cfg).float().train()

    # Copy shared state_dict weights from m_base into m_hero while keeping zero-init hero_alpha
    base_sd = m_base.state_dict()
    hero_sd = m_hero.state_dict()
    for k, v in base_sd.items():
        hero_sd[k] = v.clone()
    m_hero.load_state_dict(hero_sd, strict=True)

    for blk in m_hero.model.trunk:
        assert blk.ffn.hero_alpha is not None
        assert blk.ffn.hero_alpha.dtype == torch.float32
        assert getattr(blk.ffn.hero_alpha, "_no_weight_decay", False) is True
        assert torch.count_nonzero(blk.ffn.hero_alpha).item() == 0

    assert is_fast_engine_eligible(m_hero) is False

    ids = torch.randint(0, TINY_VOCAB_SIZE, (2, 12), generator=torch.Generator().manual_seed(123))
    out_base = m_base(input_ids=ids, labels=ids)
    out_hero = m_hero(input_ids=ids, labels=ids)

    # Exact 0.0 step-0 forward diff
    assert (out_base.logits - out_hero.logits).abs().max().item() == 0.0
    assert (out_base.ce_loss - out_hero.ce_loss).abs().max().item() == 0.0
    assert (out_base.aux_loss - out_hero.aux_loss).abs().max().item() == 0.0
    assert (out_base.loss - out_hero.loss).abs().max().item() == 0.0

    out_base.loss.backward()
    out_hero.loss.backward()

    # Layer 0 has no prev_router_logits => hero_alpha.grad == 0; Layers 1 & 2 receive nonzero grad at step 0!
    g0 = m_hero.model.trunk[0].ffn.hero_alpha.grad
    g1 = m_hero.model.trunk[1].ffn.hero_alpha.grad
    g2 = m_hero.model.trunk[2].ffn.hero_alpha.grad
    assert g0 is None or torch.count_nonzero(g0).item() == 0
    assert g1 is not None and g1.abs().max().item() > 0.0
    assert g2 is not None and g2.abs().max().item() > 0.0

    # Optimizer places hero_alpha in weight_decay=0.0 AdamW group and updates layers 1 & 2 away from 0
    opt = HybridMuonAdamW.from_model(m_hero, adam_lr=1e-2, muon_lr=1e-2, weight_decay=0.1)
    hero_ids = {id(blk.ffn.hero_alpha) for blk in m_hero.model.trunk}
    found_hero = 0
    for grp in opt.param_groups:
        for p in grp["params"]:
            if id(p) in hero_ids:
                assert grp["use_muon"] is False
                assert grp["weight_decay"] == 0.0
                found_hero += 1
    assert found_hero == 3
    opt.step()
    assert m_hero.model.trunk[1].ffn.hero_alpha.abs().max().item() > 0.0
    assert m_hero.model.trunk[2].ffn.hero_alpha.abs().max().item() > 0.0


@pytest.mark.parametrize("ckpt_mode", ["full", "sac"])
def test_hero_moe_gradient_checkpointing_matches_eager(ckpt_mode: str) -> None:
    torch.manual_seed(88)
    cfg = _moe_cfg(
        num_trunk_layers=3,
        num_experts=4,
        num_experts_per_tok=2,
        use_hero_router=True,
        use_aux_loss_free_router=True,
        attn_value_residual=True,
    )
    eager = OrreryForCausalLM(cfg).float().train()
    with torch.no_grad():
        for i, blk in enumerate(eager.model.trunk):
            blk.ffn.hero_alpha.copy_(torch.linspace(-0.25, 0.35, cfg.num_experts) * (i + 1))

    ckpt_m = copy.deepcopy(eager).float().train()
    if hasattr(ckpt_m, "activation_checkpointing_enable"):
        ckpt_m.activation_checkpointing_enable()
    else:
        ckpt_m.gradient_checkpointing_enable()
    ckpt_m.model.set_checkpoint_mode(ckpt_mode)

    ids = torch.randint(0, TINY_VOCAB_SIZE, (2, 12), generator=torch.Generator().manual_seed(321))
    out_e = eager(input_ids=ids, labels=ids)
    out_c = ckpt_m(input_ids=ids, labels=ids)
    torch.testing.assert_close(out_c.logits, out_e.logits, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(out_c.loss, out_e.loss, rtol=1e-6, atol=1e-6)

    out_e.loss.backward()
    out_c.loss.backward()
    for (n1, p1), (n2, p2) in zip(eager.named_parameters(), ckpt_m.named_parameters()):
        assert n1 == n2
        torch.testing.assert_close(p2.grad, p1.grad, rtol=1e-5, atol=1e-6)


def test_hero_moe_freeze_for_expert_sr_bf16_guards_and_resume_upgrade(tmp_path: Path) -> None:
    torch.manual_seed(91)
    hero_cfg = _moe_cfg(num_trunk_layers=2, num_experts=3, num_experts_per_tok=1, use_hero_router=True)
    m = OrreryForCausalLM(hero_cfg).float()

    # freeze_for_expert(..., train_router=True) unfreezes hero_alpha
    m.freeze_for_expert(1, train_router=True, offload_inactive_experts=False)
    for blk in m.model.trunk:
        assert blk.ffn.router.weight.requires_grad is True
        assert blk.ffn.hero_alpha.requires_grad is True

    # freeze_for_expert(..., train_router=False, force_active=True) freezes hero_alpha
    m.freeze_for_expert(1, train_router=False, offload_inactive_experts=True, force_active=True)
    for blk in m.model.trunk:
        assert blk.ffn.router.weight.requires_grad is False
        assert blk.ffn.hero_alpha.requires_grad is False

    # apply_sr_bf16_weights keeps 1D hero_alpha in FP32 and verify_fp32_guards enforces it
    m_full = OrreryForCausalLM(hero_cfg).float()
    report = apply_sr_bf16_weights(m_full, include_embeddings=False)
    assert report["fp32_guards_ok"] is True
    for blk in m_full.model.trunk:
        assert blk.ffn.hero_alpha.dtype == torch.float32
        assert blk.ffn.experts[0].gate_proj.weight.dtype == torch.bfloat16

    m_full.model.trunk[0].ffn.hero_alpha.data = m_full.model.trunk[0].ffn.hero_alpha.data.to(torch.bfloat16)
    with pytest.raises(RuntimeError, match="hero_alpha"):
        verify_fp32_guards(m_full, include_embeddings=False)

    # Save a non-HERO MoE checkpoint, then in-place upgrade via train_lm --resume ... --use-hero-router
    non_hero_cfg = _moe_cfg(num_trunk_layers=2, num_experts=3, num_experts_per_tok=1, use_hero_router=False)
    non_hero = OrreryForCausalLM(non_hero_cfg).float().eval()
    ckpt_dir = tmp_path / "base_moe_ckpt"
    shutil.copytree(TOK_DIR, ckpt_dir)
    non_hero.save_pretrained(ckpt_dir, safe_serialization=True)

    data_dir = _build_tiny_shards(tmp_path)
    out_dir = tmp_path / "upgraded_hero_out"
    metrics = train_lm.main([
        "--device", "cpu",
        "--resume", str(ckpt_dir),
        "--use-hero-router",
        "--data-dir", str(data_dir),
        "--out", str(out_dir),
        "--release-name", "hero_rel",
        "--seq-len", "32",
        "--batch-size", "2",
        "--grad-accum", "1",
        "--steps", "2",
        "--warmup", "1",
        "--val-tokens", "64",
        "--skip-init-eval",
        "--skip-samples",
        "--save-every-minutes", "0",
        "--allow-epochs",
    ])
    assert metrics["steps_completed"] == 2
    rel_dir = out_dir / "hero_rel"
    saved_cfg = json.loads((rel_dir / "config.json").read_text(encoding="utf-8"))
    assert saved_cfg["use_hero_router"] is True
    reloaded = OrreryForCausalLM.from_pretrained(rel_dir, dtype=torch.float32)
    assert reloaded.model.trunk[0].ffn.hero_alpha is not None
    assert reloaded.model.trunk[1].ffn.hero_alpha is not None
    assert reloaded.model.trunk[1].ffn.hero_alpha.dtype == torch.float32
    assert reloaded.model.trunk[1].ffn.hero_alpha.abs().max().item() > 0.0

    # Regression check: train_lm --use-hero-router --tune sparse-expert-outputs must report
    # exact trainable/frozen counts without double-counting hero_alpha.
    import contextlib
    import io
    import re

    sparse_out_dir = tmp_path / "upgraded_hero_sparse_out"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        train_lm.main([
            "--device", "cpu",
            "--resume", str(ckpt_dir),
            "--use-hero-router",
            "--tune", "sparse-expert-outputs",
            "--data-dir", str(data_dir),
            "--out", str(sparse_out_dir),
            "--seq-len", "32",
            "--batch-size", "2",
            "--grad-accum", "1",
            "--steps", "1",
            "--warmup", "1",
            "--val-tokens", "64",
            "--skip-init-eval",
            "--skip-samples",
            "--save-every-minutes", "0",
            "--allow-epochs",
        ])
    banner = buf.getvalue()
    m_counts = re.search(r"trainable=([0-9,]+)\s+\(routers=([0-9,]+),\s*hero_alpha=([0-9,]+),\s*expert_outputs=([0-9,]+)\),\s*frozen=([0-9,]+)", banner)
    assert m_counts is not None, f"Missing sparse calibration banner: {banner}"
    rep_trainable = int(m_counts.group(1).replace(",", ""))
    rep_routers = int(m_counts.group(2).replace(",", ""))
    rep_hero = int(m_counts.group(3).replace(",", ""))
    rep_outputs = int(m_counts.group(4).replace(",", ""))
    rep_frozen = int(m_counts.group(5).replace(",", ""))
    assert rep_hero == 2 * 3  # 2 trunk blocks * 3 experts
    assert rep_trainable == rep_routers + rep_hero + rep_outputs
    assert rep_trainable + rep_frozen == sum(p.numel() for p in reloaded.parameters())

    # Resume mismatch protection for --muon-gs when toggled without --allow-resume-mismatch
    from orrery.tests.test_run_survivability import _interrupt_at

    state_run = tmp_path / "run_gs_mismatch"
    common_gs = [
        "--device", "cpu",
        "--allow-legacy-tokenizer",
        "--data-dir", str(data_dir),
        "--out", str(state_run),
        "--preset", "tiny",
        "--hidden-size", "64",
        "--intermediate-size", "128",
        "--num-attention-heads", "4",
        "--num-key-value-heads", "2",
        "--trunk-layers", "2",
        "--seq-len", "32",
        "--batch-size", "2",
        "--grad-accum", "1",
        "--steps", "2",
        "--val-tokens", "64",
        "--skip-init-eval",
        "--skip-samples",
        "--save-state-every", "1",
        "--allow-epochs",
    ]
    with pytest.MonkeyPatch.context() as mp:
        _interrupt_at(mp, 2)
        with pytest.raises(KeyboardInterrupt):
            train_lm.main(common_gs)
    with pytest.raises(ResumeMismatchError, match="optim_opts.muon_gs"):
        train_lm.main([*common_gs, "--resume-state", "latest", "--muon-gs"])
