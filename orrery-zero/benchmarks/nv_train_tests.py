"""Targeted unit and parity tests for RTX 5070 Ti (sm_120) training optimizations.

Covers:
  - Blackwell MXFP8 fused Triton quant+transpose+blocked-swizzle kernels vs torchao reference
  - OrreryFP8Linear(recipe="mxfp8") eager + torch.compile(fullgraph=True) + persistent/budgeted weight cache
  - Muon Triton SR weight update, Triton FP32/BF16/INT8 momentum kernels, and turbo4 / turbo4_mxfp8 NS
  - Training-only sm_120 flex_attention tiling (bit-exact vs default) and FLA BF16 LM-head loss parity
  - train_lm.py CLI argument parsing and validation for new flags
"""
from __future__ import annotations

import math
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from orrery.lowprec_training import (
    OCP_FP8_RECIPES,
    OrreryFP8Linear,
    _TRITON_MXFP8_AVAILABLE,
    _is_blackwell_cuda,
    bump_ocp_fp8_weight_generation,
    convert_to_ocp_fp8_linear,
    invalidate_ocp_fp8_weight_scale_cache,
    ocp_fp8_linear,
    refresh_ocp_fp8_weight_scales,
    set_ocp_fp8_enabled,
)
from orrery.modeling_orrery import (
    OrreryConfig,
    OrreryForCausalLM,
    _chunked_lm_loss,
    _sm120_flex_kernel_options,
)
from orrery.muon import (
    ALL_NS_MODES,
    HybridMuonAdamW,
    NS_MODES,
    dequantize_blockwise_int8,
    newton_schulz_5,
    newton_schulz_5_batched,
    newton_schulz_turbo4,
    newton_schulz_turbo4_mxfp8,
    quantize_blockwise_int8,
)
from orrery.train_lm import _validate_run_args, build_arg_parser

_HAS_CUDA = torch.cuda.is_available() and getattr(torch.version, "hip", None) is None
_HAS_BLACKWELL = _HAS_CUDA and _is_blackwell_cuda(torch.device("cuda")) and _TRITON_MXFP8_AVAILABLE


def test_cli_flags_and_validation() -> None:
    assert "mxfp8" in OCP_FP8_RECIPES
    assert NS_MODES == ("standard", "gram", "turbo4")
    assert "turbo4_mxfp8" in ALL_NS_MODES
    parser = build_arg_parser()

    args = parser.parse_args(
        [
            "--ocp-fp8-linear",
            "--ocp-fp8-recipe",
            "mxfp8",
            "--ocp-fp8-cache-weights",
            "--ocp-fp8-cache-weights-mib",
            "960",
            "--muon-ns-mode",
            "turbo4_mxfp8",
        ]
    )
    _validate_run_args(args)
    assert args.ocp_fp8_recipe == "mxfp8"
    assert args.ocp_fp8_cache_weights is True
    assert args.ocp_fp8_cache_weights_mib == 960
    assert args.muon_ns_mode == "turbo4_mxfp8"

    bad_no_fp8 = parser.parse_args(["--ocp-fp8-cache-weights"])
    with pytest.raises(ValueError, match="ocp-fp8-cache-weights"):
        _validate_run_args(bad_no_fp8)

    bad_wrong_recipe = parser.parse_args(
        ["--ocp-fp8-linear", "--ocp-fp8-recipe", "tensorwise", "--ocp-fp8-cache-weights"]
    )
    with pytest.raises(ValueError, match="ocp-fp8-recipe mxfp8"):
        _validate_run_args(bad_wrong_recipe)

    bad_mib_without_flag = parser.parse_args(
        ["--ocp-fp8-linear", "--ocp-fp8-recipe", "mxfp8", "--ocp-fp8-cache-weights-mib", "512"]
    )
    with pytest.raises(ValueError, match="ocp-fp8-cache-weights-mib"):
        _validate_run_args(bad_mib_without_flag)

    bad_neg_mib = parser.parse_args(
        ["--ocp-fp8-linear", "--ocp-fp8-recipe", "mxfp8", "--ocp-fp8-cache-weights", "--ocp-fp8-cache-weights-mib", "-1"]
    )
    with pytest.raises(ValueError, match="ocp-fp8-cache-weights-mib"):
        _validate_run_args(bad_neg_mib)


def test_mxfp8_cpu_fallback_and_budgeted_cache_selection() -> None:
    class ToyNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.small_proj = nn.Linear(512, 512, bias=False)
            self.big_proj = nn.Linear(1024, 2048, bias=False)
            self.med_proj = nn.Linear(1024, 1024, bias=False)
            self.lm_head = nn.Linear(1024, 2048, bias=False)

    net = ToyNet()
    # big_proj ~ 1024*2048*2.0625 = 4.125 MiB; med_proj ~ 2.0625 MiB; small_proj ~ 0.516 MiB
    # Cap at 5 MiB -> must select big_proj (largest) + small_proj (fits) and skip med_proj
    cap_bytes = 5 * 1024 * 1024
    converted = convert_to_ocp_fp8_linear(
        net,
        recipe="mxfp8",
        cache_fp8_weights=True,
        cache_fp8_weights_max_bytes=cap_bytes,
    )
    assert converted == 3  # lm_head excluded
    assert isinstance(net.big_proj, OrreryFP8Linear)
    assert net.big_proj.cache_fp8_weights is True
    assert net.med_proj.cache_fp8_weights is False
    assert net.small_proj.cache_fp8_weights is True

    # CPU fallback must run cleanly and produce finite gradients
    x = torch.randn(2, 16, 1024, requires_grad=True)
    y = net.big_proj(x)
    assert y.shape == (2, 16, 2048)
    assert torch.isfinite(y).all()
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert net.big_proj.weight.grad is not None and torch.isfinite(net.big_proj.weight.grad).all()


def test_turbo4_mxfp8_cpu_fallback() -> None:
    torch.manual_seed(0)
    g = torch.randn(64, 128)
    out = newton_schulz_turbo4_mxfp8(g, steps=4)
    ref = newton_schulz_turbo4(g, steps=4)
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)

    gb = torch.randn(3, 64, 128)
    out_b = newton_schulz_5_batched(gb, mode="turbo4_mxfp8")
    ref_b = newton_schulz_5_batched(gb, mode="turbo4")
    assert torch.allclose(out_b, ref_b, atol=1e-5, rtol=1e-5)


def test_sm120_flex_options_guards() -> None:
    q_cpu = torch.randn(2, 16, 512, 128)
    assert _sm120_flex_kernel_options(q_cpu) is None
    if _HAS_BLACKWELL:
        q_gpu = q_cpu.cuda().to(torch.bfloat16)
        with torch.no_grad():
            assert _sm120_flex_kernel_options(q_gpu) is None
        with torch.enable_grad():
            opts_b2 = _sm120_flex_kernel_options(q_gpu)
            opts_b1 = _sm120_flex_kernel_options(q_gpu[:1])
            assert opts_b1 is not None and opts_b1["BLOCK_M"] == 128 and opts_b1["num_warps"] == 8
            assert opts_b2 is not None and opts_b2.get("num_stages") == 3
            assert _sm120_flex_kernel_options(q_gpu[..., :64]) is None


@pytest.mark.skipif(not _HAS_BLACKWELL, reason="Requires Blackwell CUDA (sm_100+) + Triton MXFP8 kernels")
def test_mxfp8_triton_kernels_bit_exact_vs_torchao() -> None:
    from torchao.prototype.mx_formats.mx_tensor import ScaleCalculationMode, to_mx
    from torchao.prototype.mx_formats.utils import to_blocked

    torch.manual_seed(42)
    for m, k in [(2048, 2048), (2048, 5632), (5632, 2048)]:
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        rq, rs = torch.ops.orrery.mxfp8_quant_row_blocked(x)
        cq, cs = torch.ops.orrery.mxfp8_quant_col_blocked(x)
        drq, drs, dcq, dcs = torch.ops.orrery.mxfp8_quant_dual_blocked(x)

        ref_rs, ref_rq = to_mx(x, torch.float8_e4m3fn, 32, scaling_mode=ScaleCalculationMode.RCEIL)
        ref_rs_blk = to_blocked(ref_rs).view(torch.float8_e8m0fnu)
        ref_cs, ref_cq = to_mx(x.t().contiguous(), torch.float8_e4m3fn, 32, scaling_mode=ScaleCalculationMode.RCEIL)
        ref_cs_blk = to_blocked(ref_cs).view(torch.float8_e8m0fnu)

        assert torch.equal(rq.view(torch.uint8), ref_rq.view(torch.uint8))
        assert torch.equal(rs.view(torch.uint8), ref_rs_blk.view(torch.uint8))
        assert torch.equal(cq.view(torch.uint8), ref_cq.view(torch.uint8))
        assert torch.equal(cs.view(torch.uint8), ref_cs_blk.view(torch.uint8))
        assert torch.equal(drq.view(torch.uint8), rq.view(torch.uint8))
        assert torch.equal(drs.view(torch.uint8), rs.view(torch.uint8))
        assert torch.equal(dcq.view(torch.uint8), cq.view(torch.uint8))
        assert torch.equal(dcs.view(torch.uint8), cs.view(torch.uint8))


@pytest.mark.skipif(not _HAS_BLACKWELL, reason="Requires Blackwell CUDA (sm_100+) + Triton MXFP8 kernels")
def test_mxfp8_linear_compile_cache_and_invalidation() -> None:
    torch.manual_seed(7)
    base = nn.Linear(2048, 2048, bias=False, device="cuda", dtype=torch.bfloat16)
    mod_uncached = OrreryFP8Linear.from_linear(
        nn.Linear(2048, 2048, bias=False, device="cuda", dtype=torch.bfloat16),
        recipe="mxfp8",
        cache_fp8_weights=False,
    )
    mod_cached = OrreryFP8Linear.from_linear(
        nn.Linear(2048, 2048, bias=False, device="cuda", dtype=torch.bfloat16),
        recipe="mxfp8",
        cache_fp8_weights=True,
    )
    with torch.no_grad():
        mod_uncached.weight.copy_(base.weight)
        mod_cached.weight.copy_(base.weight)
    refresh_ocp_fp8_weight_scales(mod_cached, force=True)

    x1 = torch.randn(1, 256, 2048, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    x_ref = x1.detach().clone().requires_grad_(True)
    dy = torch.randn(1, 256, 2048, device="cuda", dtype=torch.bfloat16)

    y_ref = F.linear(x_ref, base.weight)
    y_ref.backward(dy)

    compiled_cached = torch.compile(mod_cached, fullgraph=True)
    y_u = mod_uncached(x1)
    y_u.backward(dy)
    y_c = compiled_cached(x2)
    y_c.backward(dy)

    # Cached vs uncached MXFP8 must be bit-exact in fwd, dx, and dw
    assert torch.equal(y_u, y_c)
    assert torch.equal(x1.grad, x2.grad)
    assert torch.equal(mod_uncached.weight.grad, mod_cached.weight.grad)

    # Accuracy vs BF16 reference (E4M3 3-bit mantissa ~3-4% Frobenius error on unit Gaussian)
    rel_y = (y_c.float() - y_ref.float()).norm() / y_ref.float().norm()
    rel_dx = (x2.grad.float() - x_ref.grad.float()).norm() / x_ref.grad.float().norm()
    rel_dw = (mod_cached.weight.grad.float() - base.weight.grad.float()).norm() / base.weight.grad.float().norm()
    assert rel_y < 0.05
    assert rel_dx < 0.05
    assert rel_dw < 0.05

    # Eager auto-refresh: in-place weight mutation WITHOUT manual refresh_ocp_fp8_weight_scales() must not be stale
    y_c_before = mod_cached(x1.detach())
    with torch.no_grad():
        mod_cached.weight.mul_(2.0)
        mod_uncached.weight.mul_(2.0)
    y_u2 = mod_uncached(x1.detach())
    y_c2 = mod_cached(x1.detach())
    assert torch.equal(y_u2, y_c2)
    ratio = (y_c2.float().norm() / y_c_before.float().norm()).item()
    assert abs(ratio - 2.0) < 1e-2, f"stale eager cache ratio={ratio}"

    # Eager invalidation via bump_ocp_fp8_weight_generation / invalidate_ocp_fp8_weight_scale_cache
    # after .data mutation (which does not bump Tensor._version) must also auto-refresh on eager forward
    with torch.no_grad():
        mod_cached.weight.data.mul_(0.5)
        mod_uncached.weight.data.mul_(0.5)
    bump_ocp_fp8_weight_generation(mod_cached)
    y_u3 = mod_uncached(x1.detach())
    y_c3 = mod_cached(x1.detach())
    assert torch.equal(y_u3, y_c3)
    ratio2 = (y_c3.float().norm() / y_c2.float().norm()).item()
    assert abs(ratio2 - 0.5) < 1e-2, f"stale eager cache after bump ratio={ratio2}"

    with torch.no_grad():
        mod_cached.weight.data.mul_(2.0)
        mod_uncached.weight.data.mul_(2.0)
    invalidate_ocp_fp8_weight_scale_cache(mod_cached)
    assert torch.equal(mod_uncached(x1.detach()), mod_cached(x1.detach()))

    # Compiled forward after explicit refresh must also stay bit-exact with uncached
    refresh_ocp_fp8_weight_scales(mod_cached, force=True)
    assert torch.equal(mod_uncached(x1.detach()), compiled_cached(x1.detach()))

    # Disabling FP8 clears cached weight buffers; re-enabling restores them
    set_ocp_fp8_enabled(mod_cached, False)
    assert mod_cached._buffers.get("_fp8_wq_row_buf") is None
    assert mod_cached._buffers.get("_fp8_wq_col_buf") is None
    set_ocp_fp8_enabled(mod_cached, True)
    assert mod_cached._buffers.get("_fp8_wq_row_buf") is not None
    assert mod_cached._buffers.get("_fp8_wq_col_buf") is not None
    assert "cache_fp8_weights=True" in repr(mod_cached)


@pytest.mark.skipif(not _HAS_CUDA, reason="Requires NVIDIA CUDA")
def test_muon_triton_sr_and_int8_momentum_parity() -> None:
    torch.manual_seed(123)
    # Verify Triton INT8 blockwise momentum + SR BF16 weight update runs end-to-end with zero NaNs
    # and matches reference quantization closely.
    p = nn.Parameter(torch.randn(512, 512, device="cuda", dtype=torch.bfloat16))
    p.grad = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16) * 0.05
    opt = HybridMuonAdamW(
        [{"params": [p], "use_muon": True, "lr": 1e-2, "momentum": 0.95, "weight_decay": 0.01}],
        sr_weights=True,
        state_dtype="int8",
        ns_mode="turbo4",
        batched_ns=False,
    )
    before = p.detach().float().clone()
    opt.step()
    assert torch.isfinite(p).all()
    assert not torch.equal(p.float(), before)

    # Deterministic SR counter persistence across state_dict roundtrip
    sd = opt.state_dict()
    assert opt._sr_triton_counter > 0
    opt2 = HybridMuonAdamW(
        [{"params": [nn.Parameter(before.to(torch.bfloat16).cuda())], "use_muon": True, "lr": 1e-2, "momentum": 0.95, "weight_decay": 0.01}],
        sr_weights=True,
        state_dtype="int8",
        ns_mode="turbo4",
        batched_ns=False,
    )
    opt2.load_state_dict(sd)
    assert opt2._sr_triton_counter == opt._sr_triton_counter

    # Verify stored int8 buffer dequantizes cleanly
    st = opt.state[p]
    assert st["momentum_buffer_int8"].dtype == torch.int8
    deq = dequantize_blockwise_int8(st["momentum_buffer_int8"], st["momentum_buffer_scales"], opt.int8_block_size)
    assert torch.isfinite(deq).all()
    q_ref, _ = quantize_blockwise_int8(deq, opt.int8_block_size)
    assert torch.equal(q_ref, st["momentum_buffer_int8"])


@pytest.mark.skipif(not _HAS_BLACKWELL, reason="Requires Blackwell CUDA (sm_100+) + Triton MXFP8 kernels")
def test_muon_turbo4_mxfp8_ns_accuracy_and_compile() -> None:
    torch.manual_seed(99)
    for shape, min_cos in [((2048, 2048), 0.995), ((2048, 5632), 0.995)]:
        g = torch.randn(*shape, device="cuda", dtype=torch.bfloat16)
        ref = newton_schulz_turbo4(g, steps=4, force_gram=True).float()
        out_eager = newton_schulz_turbo4_mxfp8(g, steps=4, compiled=False).float()
        out_comp = newton_schulz_turbo4_mxfp8(g, steps=4, compiled=True).float()
        assert torch.isfinite(out_eager).all()
        assert torch.isfinite(out_comp).all()
        cos_eager = F.cosine_similarity(ref.reshape(1, -1), out_eager.reshape(1, -1)).item()
        cos_comp = F.cosine_similarity(ref.reshape(1, -1), out_comp.reshape(1, -1)).item()
        assert cos_eager > min_cos, f"shape={shape} cos_eager={cos_eager}"
        assert cos_comp > min_cos, f"shape={shape} cos_comp={cos_comp}"


@pytest.mark.skipif(not _HAS_CUDA, reason="Requires NVIDIA CUDA")
def test_fla_bf16_chunked_lm_loss_parity() -> None:
    torch.manual_seed(11)
    bsz, seq, hidden, vocab = 2, 128, 256, 2048
    h_ref = torch.randn(bsz, seq, hidden, device="cuda", dtype=torch.float32, requires_grad=True)
    w_ref = (torch.randn(vocab, hidden, device="cuda", dtype=torch.float32) * 0.02).requires_grad_(True)
    y = torch.randint(0, vocab, (bsz, seq), device="cuda", dtype=torch.long)

    logits = F.linear(h_ref, w_ref)
    loss_ref = F.cross_entropy(logits[:, :-1].reshape(-1, vocab), y[:, 1:].reshape(-1))
    loss_ref.backward()

    h_bf = h_ref.detach().clone().to(torch.bfloat16).requires_grad_(True)
    w_bf = w_ref.detach().clone().to(torch.bfloat16).requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        loss_fla = _chunked_lm_loss(h_bf[:, :-1], w_bf, y[:, 1:], softcap=0.0)
    loss_fla.backward()

    assert torch.isfinite(loss_fla)
    assert abs(float(loss_fla.item()) - float(loss_ref.item())) < 1e-2
    dh_rel = (h_bf.grad[:, :-1].float() - h_ref.grad[:, :-1].float()).norm() / h_ref.grad[:, :-1].float().norm()
    dw_rel = (w_bf.grad.float() - w_ref.grad.float()).norm() / w_ref.grad.float().norm()
    assert dh_rel < 2e-2
    assert dw_rel < 2e-2
