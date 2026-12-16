"""CPU unit tests for ROCm RDNA 4 (gfx12*) OCP FP8 recipe guard and flex operand stride normalization."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import orrery.lowprec_training as lp
import orrery.modeling_orrery as modeling


def _patch_rocm_arch(monkeypatch, hip_version: str | None, arch_name: str | None) -> None:
    monkeypatch.setattr(torch.version, "hip", hip_version, raising=False)
    if arch_name is None:
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda _dev: (_ for _ in ()).throw(RuntimeError("no cuda")),
        )
    else:
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda _dev: SimpleNamespace(gcnArchName=arch_name),
        )


def test_is_rocm_rdna4_device_detection(monkeypatch):
    _patch_rocm_arch(monkeypatch, "7.16.26385", "gfx1200:xnack-")
    assert lp.is_rocm_rdna4_device(torch.device("cuda:0")) is True
    assert lp.is_rocm_rdna4_device("cuda") is True
    assert lp.is_rocm_rdna4_device(torch.device("cpu")) is False
    assert lp.is_rocm_rdna4_device(None) is False

    _patch_rocm_arch(monkeypatch, "7.16.26385", "gfx1201")
    assert lp.is_rocm_rdna4_device("cuda") is True

    _patch_rocm_arch(monkeypatch, "7.16.26385", "gfx1100")
    assert lp.is_rocm_rdna4_device("cuda") is False

    _patch_rocm_arch(monkeypatch, None, "gfx1200")
    assert lp.is_rocm_rdna4_device("cuda") is False


def test_resolve_ocp_fp8_recipe_switches_rowwise_to_tensorwise_on_rdna4(monkeypatch):
    monkeypatch.delenv("ORRERY_ALLOW_ROCM_ROWWISE_FP8", raising=False)
    _patch_rocm_arch(monkeypatch, "7.16.26385", "gfx1200")

    recipe, note = lp.resolve_ocp_fp8_recipe("rowwise", torch.device("cuda:0"))
    assert recipe == "tensorwise"
    assert note is not None and "hipBLASLt" in note

    # Already tensorwise -> unchanged with no warning.
    recipe2, note2 = lp.resolve_ocp_fp8_recipe("tensorwise", torch.device("cuda:0"))
    assert recipe2 == "tensorwise"
    assert note2 is None

    # Explicit opt-out via kwarg or env var keeps rowwise.
    recipe3, note3 = lp.resolve_ocp_fp8_recipe("rowwise", torch.device("cuda:0"), allow_rocm_rowwise=True)
    assert recipe3 == "rowwise" and note3 is None

    monkeypatch.setenv("ORRERY_ALLOW_ROCM_ROWWISE_FP8", "1")
    recipe4, note4 = lp.resolve_ocp_fp8_recipe("rowwise", torch.device("cuda:0"))
    assert recipe4 == "rowwise" and note4 is None


def test_resolve_ocp_fp8_recipe_untouched_off_rdna4(monkeypatch):
    monkeypatch.delenv("ORRERY_ALLOW_ROCM_ROWWISE_FP8", raising=False)
    _patch_rocm_arch(monkeypatch, None, None)
    assert lp.resolve_ocp_fp8_recipe("rowwise", torch.device("cuda:0")) == ("rowwise", None)
    assert lp.resolve_ocp_fp8_recipe("rowwise", torch.device("cpu")) == ("rowwise", None)

    with pytest.raises(ValueError, match="ocp_fp8_recipe"):
        lp.resolve_ocp_fp8_recipe("invalid", torch.device("cpu"))


def test_flex_operands_normalizes_strided_v_on_hip_only(monkeypatch):
    qkv = torch.randn(1, 16, 6 * 8, dtype=torch.bfloat16)
    q_raw, k_raw, v_raw = qkv.split([32, 8, 8], dim=-1)
    q = q_raw.view(1, 16, 4, 8).transpose(1, 2).float()
    k = k_raw.view(1, 16, 1, 8).transpose(1, 2).float()
    v_strided = v_raw.view(1, 16, 1, 8).transpose(1, 2)
    assert not v_strided.is_contiguous()

    # Non-HIP path returns exact original tensor objects.
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    fq, fk, fv = modeling._flex_operands(q, k, v_strided)
    assert fq is q and fk is k and fv is v_strided

    # HIP path casts q/k to v.dtype and normalizes strides to contiguous (B, H, T, D).
    monkeypatch.setattr(torch.version, "hip", "7.16.26385", raising=False)
    hq, hk, hv = modeling._flex_operands(q, k, v_strided)
    assert hq.dtype == torch.bfloat16 and hk.dtype == torch.bfloat16 and hv.dtype == torch.bfloat16
    assert hq.is_contiguous() and hk.is_contiguous() and hv.is_contiguous()
    assert hv.stride() == v_strided.contiguous().stride()
    assert torch.equal(hv, v_strided)


def test_build_varlen_cu_seqlens_respects_batch_and_doc_boundaries():
    doc_ids = torch.tensor([[0, 0, 1, 1, 1, 2], [2, 2, 2, 3, 3, 4]], dtype=torch.long)
    cu, max_len = modeling._build_varlen_cu_seqlens(doc_ids)
    # Row 0: [0,0], [1,1,1], [2] -> lengths 2, 3, 1
    # Row 1: starts new doc even though id 2 matches end of row 0 -> [2,2,2], [3,3], [4] -> lengths 3, 2, 1
    assert cu.dtype == torch.int32
    assert cu.tolist() == [0, 2, 5, 6, 9, 11, 12]
    assert max_len == 3


def test_rocm_varlen_attn_available_respects_env_disable(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    assert modeling._rocm_varlen_attn_available() is False

    monkeypatch.setattr(torch.version, "hip", "7.16.26385", raising=False)
    monkeypatch.setattr(modeling, "_ROCM_VARLEN_ATTN_IMPORTABLE", True)
    monkeypatch.delenv("ORRERY_DISABLE_ROCM_VARLEN_ATTN", raising=False)
    assert modeling._rocm_varlen_attn_available() is True

    monkeypatch.setenv("ORRERY_DISABLE_ROCM_VARLEN_ATTN", "1")
    assert modeling._rocm_varlen_attn_available() is False


def test_ocp_fp8_cache_weights_parity_invalidation_and_bf16_decay_release(monkeypatch):
    import copy
    import torch.nn as nn

    def _fake_scaled_mm(a, b, scale_a, scale_b, out_dtype):
        assert a.ndim == 2 and b.ndim == 2
        assert a.is_contiguous()
        assert b.stride(0) == 1 and b.stride(1) == b.shape[0]
        return ((a.float() * scale_a) @ (b.float() * scale_b)).to(out_dtype)

    monkeypatch.setattr(lp, "_can_use_hardware_fp8", lambda x, w: True)
    monkeypatch.setattr(lp, "_call_scaled_mm", _fake_scaled_mm)

    torch.manual_seed(42)
    base = nn.Linear(32, 48, bias=True, dtype=torch.bfloat16)
    uncached = lp.OrreryFP8Linear.from_linear(
        copy.deepcopy(base), recipe="tensorwise", cache_weight_scales=False, cache_weights=False
    )
    cached = lp.OrreryFP8Linear.from_linear(
        copy.deepcopy(base), recipe="tensorwise", cache_weights=True
    )

    assert cached.cache_weight_scales is True
    assert cached.cache_weights is True
    assert set(cached.state_dict().keys()) == {"weight", "bias"}
    assert cached._fp8_wq_buf is not None and cached._fp8_wq_buf.dtype == lp.OCP_FP8_FWD_DTYPE
    assert cached._fp8_wtq_buf is not None and cached._fp8_wtq_buf.dtype == lp.OCP_FP8_FWD_DTYPE

    # Casting module dtype preserves FP8 buffer dtypes.
    cached.to(torch.float32)
    cached.to(torch.bfloat16)
    assert cached._fp8_wq_buf.dtype == lp.OCP_FP8_FWD_DTYPE
    assert cached._fp8_wtq_buf.dtype == lp.OCP_FP8_FWD_DTYPE

    # Bit-exact forward, dx, dw, db parity across multiple microbatches.
    for _ in range(4):
        x = torch.randn(1, 16, 32, dtype=torch.bfloat16)
        g = torch.randn(1, 16, 48, dtype=torch.bfloat16)
        xc, xu = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
        yc, yu = cached(xc), uncached(xu)
        assert torch.equal(yc, yu)
        yc.backward(g)
        yu.backward(g)
        assert torch.equal(xc.grad, xu.grad)
    assert torch.equal(cached.weight.grad, uncached.weight.grad)
    assert torch.equal(cached.bias.grad, uncached.bias.grad)

    # Optimizer step + bump + refresh updates cached FP8 weight buffers cleanly.
    wq_before = cached._fp8_wq_buf.view(torch.uint8).clone()
    with torch.no_grad():
        cached.weight.mul_(2.5)
        uncached.weight.mul_(2.5)
    lp.bump_ocp_fp8_weight_generation(cached)
    lp.refresh_ocp_fp8_weight_scales(cached)
    assert not torch.equal(cached._fp8_wq_buf.view(torch.uint8), wq_before)
    x_post = torch.randn(1, 16, 32, dtype=torch.bfloat16)
    assert torch.equal(cached(x_post), uncached(x_post))

    # Toggling BF16 decay releases FP8 weight buffers; re-enabling restores them.
    lp.set_ocp_fp8_enabled(cached, False)
    assert cached._buffers["_fp8_wq_buf"] is None and cached._buffers["_fp8_wtq_buf"] is None
    lp.set_ocp_fp8_enabled(cached, True)
    assert cached._buffers["_fp8_wq_buf"] is not None and cached._buffers["_fp8_wtq_buf"] is not None

    # bwd-only mode caches only transposed wtq (~1 B/param) and matches uncached bit-for-bit.
    bwd_cached = lp.OrreryFP8Linear.from_linear(
        copy.deepcopy(base), recipe="tensorwise", cache_weights=True, cache_weights_mode="bwd"
    )
    assert bwd_cached._buffers["_fp8_wq_buf"] is None
    assert bwd_cached._buffers["_fp8_wtq_buf"] is not None
    xb = torch.randn(1, 16, 32, dtype=torch.bfloat16)
    gb = torch.randn(1, 16, 48, dtype=torch.bfloat16)
    ref_bwd = lp.OrreryFP8Linear.from_linear(copy.deepcopy(base), recipe="tensorwise")
    xb1, xb2 = xb.clone().requires_grad_(True), xb.clone().requires_grad_(True)
    yb1, yb2 = bwd_cached(xb1), ref_bwd(xb2)
    assert torch.equal(yb1, yb2)
    yb1.backward(gb)
    yb2.backward(gb)
    assert torch.equal(xb1.grad, xb2.grad)
    assert torch.equal(bwd_cached.weight.grad, ref_bwd.weight.grad)


def test_rocm_rdna4_bwd_fast_accum_flag(monkeypatch):
    captured: list[bool] = []

    def _spy_scaled_mm(a, b, *, scale_a, scale_b, out_dtype, use_fast_accum=False):
        captured.append(bool(use_fast_accum))
        return torch.zeros((a.shape[0], b.shape[1]), dtype=out_dtype)

    monkeypatch.setattr(torch, "_scaled_mm", _spy_scaled_mm)
    monkeypatch.delenv("ORRERY_DISABLE_ROCM_FP8_BWD_FAST_ACCUM", raising=False)

    a_bwd = torch.zeros((16, 16), dtype=lp.OCP_FP8_BWD_DTYPE)
    b_fwd = torch.zeros((16, 16), dtype=lp.OCP_FP8_FWD_DTYPE).t()
    s0 = torch.tensor(1.0, dtype=torch.float32)

    # Off RDNA4 / on CPU: backward e5m2 x e4m3fn keeps use_fast_accum=False.
    monkeypatch.setattr(lp, "_use_rocm_rdna4_bwd_fast_accum", lambda _dev: False)
    lp._call_scaled_mm(a_bwd, b_fwd, s0, s0, torch.bfloat16)
    assert captured[-1] is False

    # On RDNA4 tensorwise: backward e5m2 x e4m3fn enables use_fast_accum=True.
    monkeypatch.setattr(lp, "_use_rocm_rdna4_bwd_fast_accum", lambda _dev: True)
    lp._call_scaled_mm(a_bwd, b_fwd, s0, s0, torch.bfloat16)
    assert captured[-1] is True

    # Rowwise scales never enable fast_accum even when RDNA4 flag is True.
    s_row = torch.ones((16, 1), dtype=torch.float32)
    lp._call_scaled_mm(a_bwd, b_fwd, s_row, s_row.t(), torch.bfloat16)
    assert captured[-1] is False

    # Env disable switches configure_rocm_rdna4_bwd_fast_accum off.
    _patch_rocm_arch(monkeypatch, "7.16.26385", "gfx1200")
    assert lp.configure_rocm_rdna4_bwd_fast_accum(torch.device("cuda:0")) is True
    monkeypatch.setenv("ORRERY_DISABLE_ROCM_FP8_BWD_FAST_ACCUM", "1")
    assert lp.configure_rocm_rdna4_bwd_fast_accum(torch.device("cuda:0")) is False


def test_rocm_varlen_pack_single_copy_and_ctx_flag():
    qkv = torch.randn(2, 16, 6 * 8, dtype=torch.bfloat16)
    q_raw, k_raw, v_raw = qkv.split([32, 8, 8], dim=-1)
    q = q_raw.view(2, 16, 4, 8).transpose(1, 2).float()
    v = v_raw.view(2, 16, 1, 8).transpose(1, 2)
    assert not v.is_contiguous()

    pq = modeling._pack_rocm_varlen_tensor(q, v.dtype)
    pv = modeling._pack_rocm_varlen_tensor(v, v.dtype)
    assert pq.shape == (32, 4, 8) and pq.dtype == torch.bfloat16 and pq.is_contiguous()
    assert pv.shape == (32, 1, 8) and pv.dtype == torch.bfloat16 and pv.is_contiguous()
    assert torch.equal(pq, q.to(v.dtype).transpose(1, 2).reshape(32, 4, 8))
    assert torch.equal(pv, v.transpose(1, 2).reshape(32, 1, 8))

    doc_ids = torch.tensor([[0, 0, 1, 1], [0, 1, 1, 2]], dtype=torch.long)
    ctx = modeling._AttnForwardCtx(doc_ids=doc_ids)
    assert ctx._use_rocm_varlen is False
    cu, max_len = ctx.varlen_meta()
    assert ctx._use_rocm_varlen is True
    assert cu.tolist() == [0, 2, 4, 5, 7, 8] and max_len == 2


def test_chunked_linear_ce_deferred_gw_and_tail_padding_parity():
    import orrery.fused_rocm_ops as rocm_ops

    torch.manual_seed(7)
    n, d, v = 31, 16, 48  # unaligned tail (31 = 16 + 15)
    h = torch.randn(n, d, dtype=torch.bfloat16)
    w = torch.randn(v, d, dtype=torch.float32)
    y = torch.randint(0, v, (n,))
    y[5] = -100

    # Exercise deferred BF16 gw scaling + FP32 weight gradient with retain_graph=True.
    h1, w1 = h.clone().requires_grad_(True), w.clone().requires_grad_(True)
    loss_got = rocm_ops.chunked_linear_cross_entropy(h1, w1, y, chunk_size=16, force_reference=True)
    loss_got.backward(retain_graph=True)
    gw_first = w1.grad.clone()
    w1.grad.zero_()
    h1.grad.zero_()
    (loss_got * 0.25).backward()
    assert torch.allclose(w1.grad, gw_first * 0.25, rtol=1e-4, atol=1e-5)

    h2, w2 = h.clone().requires_grad_(True), w.clone().requires_grad_(True)
    logits_ref = torch.nn.functional.linear(h2, w2.to(torch.bfloat16)).float()
    loss_ref = torch.nn.functional.cross_entropy(logits_ref, y, ignore_index=-100)
    loss_ref.backward()

    assert torch.allclose(loss_got, loss_ref, rtol=1e-2, atol=1e-2)
    assert torch.allclose(h1.grad.float(), h2.grad.float() * 0.25, rtol=3e-2, atol=3e-2)
    assert torch.allclose(gw_first.float(), w2.grad.float(), rtol=3e-2, atol=3e-2)


