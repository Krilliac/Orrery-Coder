"""CPU + HIP parity tests for RDNA4 frozen-layer FP8 backward/activation optimizations.

Covers:
  1. ``rocm_fp8_quantize_e5m2`` row-only op vs ``rocm_fp8_quantize_e5m2_dual`` (exact uint8 & scale parity).
  2. ``rocm_swiglu_bwd_fp8_e5m2`` row-only op vs ``rocm_swiglu_bwd_fp8_e5m2_dual`` (exact uint8 & scale parity).
  3. ``_OcpFP8LinearFn`` skipping ``dytq`` + ``xq`` save when ``weight.requires_grad=False`` (eager + compile).
  4. ``_OcpFP8FusedSwiGLUFFNFn`` skipping ``dytq``, ``dgu_tq``, and ``xq_in`` save on frozen/mixed weights (eager + compile).
  5. ``chunked_linear_cross_entropy`` skipping ``lm_head`` dW accumulation when ``lm_head.weight.requires_grad=False``.
  6. Real RDNA4 HIP kernel parity tests (auto-executed on Node1 ROCm GPU, cleanly skipped on CPU-only hosts).
"""
from __future__ import annotations

import contextlib
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import orrery.fused_rocm_ops as rocm_ops  # noqa: E402
import orrery.lowprec_training as lp  # noqa: E402


def _fake_scaled_mm_bf16(a: torch.Tensor, b: torch.Tensor, scale_a: torch.Tensor, scale_b: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    out = (a.float() * scale_a.float()) @ (b.float() * scale_b.float())
    return out.to(out_dtype)


def _quant_e4m3_ref(x_2d: torch.Tensor):
    amax = x_2d.detach().abs().amax().to(torch.float32).clamp(min=1e-12)
    scale = (amax / lp.OCP_E4M3_MAX).reshape(())
    inv = (lp.OCP_E4M3_MAX / amax).reshape(())
    q = (x_2d.float() * inv).clamp(-lp.OCP_E4M3_MAX, lp.OCP_E4M3_MAX).to(lp.OCP_FP8_FWD_DTYPE)
    return q, scale


def _quant_e5m2_ref(x_2d: torch.Tensor):
    amax = x_2d.detach().abs().amax().to(torch.float32).clamp(min=1e-12)
    scale = (amax / lp.OCP_E5M2_MAX).reshape(())
    inv = (lp.OCP_E5M2_MAX / amax).reshape(())
    q = (x_2d.float() * inv).clamp(-lp.OCP_E5M2_MAX, lp.OCP_E5M2_MAX).to(lp.OCP_FP8_BWD_DTYPE)
    return q, scale


@contextlib.contextmanager
def _capture_saved_tensors():
    saved: list[tuple[torch.Size, torch.dtype]] = []

    def _pack(t: torch.Tensor) -> torch.Tensor:
        saved.append((tuple(t.shape), t.dtype))
        return t

    def _unpack(t: torch.Tensor) -> torch.Tensor:
        return t

    with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
        yield saved


# -----------------------------------------------------------------------------
# 1. Row-only e5m2 ops parity (CPU reference + custom_op fake tensors)
# -----------------------------------------------------------------------------
@pytest.mark.parametrize("shape", [(0, 16), (7, 13), (64, 128)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_rocm_fp8_quantize_e5m2_matches_dual_row_output_and_scale(shape, dtype):
    torch.manual_seed(11)
    x = torch.randn(shape, dtype=dtype)
    q_row, s_row = rocm_ops.rocm_fp8_quantize_e5m2(x)
    q_dual, qt_dual, s_dual = rocm_ops.rocm_fp8_quantize_e5m2_dual(x)
    assert q_row.dtype == torch.float8_e5m2
    assert q_row.shape == x.shape
    assert qt_dual.shape == (shape[1], shape[0])
    assert torch.equal(q_row.view(torch.uint8), q_dual.view(torch.uint8))
    assert torch.equal(s_row, s_dual)

    if x.numel() > 0:
        q_ind, s_ind = _quant_e5m2_ref(x)
        assert torch.equal(q_row.view(torch.uint8), q_ind.view(torch.uint8))
        assert torch.equal(s_row, s_ind)

    if rocm_ops._HAS_CUSTOM_OP:
        q_op, s_op = torch.ops.orrery.rocm_fp8_quantize_e5m2(x)
        assert torch.equal(q_op.view(torch.uint8), q_dual.view(torch.uint8))
        assert torch.equal(s_op, s_dual)


@pytest.mark.parametrize("shape", [(0, 32), (17, 46), (64, 128)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_rocm_swiglu_bwd_fp8_e5m2_matches_dual_row_output_and_scale(shape, dtype):
    torch.manual_seed(23)
    m, two_i = shape
    i = two_i // 2
    d_swiglu = torch.randn((m, i), dtype=dtype)
    gate_up = torch.randn((m, two_i), dtype=dtype)
    q_row, s_row = rocm_ops.rocm_swiglu_bwd_fp8_e5m2(d_swiglu, gate_up)
    q_dual, qt_dual, s_dual = rocm_ops.rocm_swiglu_bwd_fp8_e5m2_dual(d_swiglu, gate_up)
    assert q_row.dtype == torch.float8_e5m2
    assert q_row.shape == (m, two_i)
    assert qt_dual.shape == (two_i, m)
    assert torch.equal(q_row.view(torch.uint8), q_dual.view(torch.uint8))
    assert torch.equal(s_row, s_dual)

    if m > 0:
        g_in, u_in = gate_up.float().chunk(2, dim=-1)
        g_in = g_in.detach().requires_grad_(True)
        u_in = u_in.detach().requires_grad_(True)
        (F.silu(g_in) * u_in).backward(d_swiglu.float())
        q_ind, s_ind = _quant_e5m2_ref(torch.cat((g_in.grad, u_in.grad), dim=-1))
        assert torch.allclose(s_row, s_ind, rtol=1e-6, atol=1e-7)
        assert torch.allclose(q_row.float() * s_row, q_ind.float() * s_ind, rtol=1e-5, atol=1e-5)

    if rocm_ops._HAS_CUSTOM_OP:
        q_op, s_op = torch.ops.orrery.rocm_swiglu_bwd_fp8_e5m2(d_swiglu, gate_up)
        assert torch.equal(q_op.view(torch.uint8), q_dual.view(torch.uint8))
        assert torch.equal(s_op, s_dual)


# -----------------------------------------------------------------------------
# 2. _OcpFP8LinearFn frozen-weight fast-path (eager + torch.compile)
# -----------------------------------------------------------------------------
@pytest.mark.parametrize("cache_mode", ["uncached", "wq", "wtq"])
@pytest.mark.parametrize("compile_fn", [False, True])
def test_ocp_fp8_linear_frozen_weight_uses_row_only_and_skips_saved_xq(monkeypatch, cache_mode, compile_fn):
    monkeypatch.setattr(lp, "_use_rocm_rdna4_fp8_hip_kernels", lambda dev: True)
    monkeypatch.setattr(lp, "_can_use_hardware_fp8", lambda x, w: True)
    monkeypatch.setattr(lp, "_call_scaled_mm", _fake_scaled_mm_bf16)

    counts = {"row_e5m2": 0, "dual_e5m2": 0}
    if not compile_fn:
        orig_row_e5m2 = torch.ops.orrery.rocm_fp8_quantize_e5m2
        orig_dual_e5m2 = torch.ops.orrery.rocm_fp8_quantize_e5m2_dual

        def spy_row(x):
            counts["row_e5m2"] += 1
            return orig_row_e5m2(x)

        def spy_dual(x):
            counts["dual_e5m2"] += 1
            return orig_dual_e5m2(x)

        monkeypatch.setattr(torch.ops.orrery, "rocm_fp8_quantize_e5m2", spy_row)
        monkeypatch.setattr(torch.ops.orrery, "rocm_fp8_quantize_e5m2_dual", spy_dual)

    torch.manual_seed(31)
    m, k, n = 16, 32, 48
    w = torch.randn((n, k), dtype=torch.bfloat16)
    wq_ref, sw_ref = _quant_e4m3_ref(w)
    wtq_ref = wq_ref.view(torch.uint8).t().contiguous().view(lp.OCP_FP8_FWD_DTYPE)
    cached_wq = wq_ref if cache_mode == "wq" else None
    cached_wtq = wtq_ref if cache_mode == "wtq" else None
    cached_sw = sw_ref if cache_mode in ("wq", "wtq") else None
    cached_inv = (1.0 / sw_ref) if cached_sw is not None else None

    def _run_linear(x_in: torch.Tensor, w_in: torch.Tensor) -> torch.Tensor:
        return lp._OcpFP8LinearFn.apply(
            x_in, w_in, None, "tensorwise", cached_sw, cached_inv, cached_wq, cached_wtq
        )

    fn = torch.compile(_run_linear, backend="eager", fullgraph=True) if compile_fn else _run_linear

    # Control: trainable weight (requires_grad=True) uses dual, saves xq, and produces reference dX
    x_ctrl = torch.randn((2, m // 2, k), dtype=torch.bfloat16, requires_grad=True)
    w_ctrl = w.clone().requires_grad_(True)
    dy = torch.randn((2, m // 2, n), dtype=torch.bfloat16)
    with _capture_saved_tensors() as saved_ctrl:
        y_ctrl = _run_linear(x_ctrl, w_ctrl)
    y_ctrl.backward(dy)
    if not compile_fn:
        assert counts["dual_e5m2"] == 1 and counts["row_e5m2"] == 0
        assert any(shape == (m, k) and dt == lp.OCP_FP8_FWD_DTYPE for shape, dt in saved_ctrl), (
            f"Control trainable linear should save xq, saw {saved_ctrl}"
        )

    # Target: frozen weight (requires_grad=False) uses row-only, skips dual, skips saving xq
    counts["row_e5m2"] = 0
    counts["dual_e5m2"] = 0
    x_frz = x_ctrl.detach().clone().requires_grad_(True)
    w_frz = w.clone().requires_grad_(False)
    with _capture_saved_tensors() as saved:
        y_frz = fn(x_frz, w_frz)
    y_frz.backward(dy)

    if not compile_fn:
        assert counts["row_e5m2"] == 1, counts
        assert counts["dual_e5m2"] == 0, counts
        assert not any(shape == (m, k) and dt == lp.OCP_FP8_FWD_DTYPE for shape, dt in saved), (
            f"Frozen linear must not save forward xq activation, saw {saved}"
        )
    assert w_frz.grad is None
    assert torch.equal(y_frz, y_ctrl)
    assert torch.equal(x_frz.grad, x_ctrl.grad)


def test_ocp_fp8_linear_x_frozen_w_trainable_still_computes_dw(monkeypatch):
    monkeypatch.setattr(lp, "_use_rocm_rdna4_fp8_hip_kernels", lambda dev: True)
    monkeypatch.setattr(lp, "_can_use_hardware_fp8", lambda x, w: True)
    monkeypatch.setattr(lp, "_call_scaled_mm", _fake_scaled_mm_bf16)

    torch.manual_seed(37)
    x = torch.randn((8, 32), dtype=torch.bfloat16, requires_grad=False)
    w_dual = torch.randn((48, 32), dtype=torch.bfloat16, requires_grad=True)
    y = lp._OcpFP8LinearFn.apply(x, w_dual, None, "tensorwise", None, None, None, None)
    dy = torch.randn_like(y)
    y.backward(dy)
    assert x.grad is None
    assert w_dual.grad is not None and torch.isfinite(w_dual.grad).all()

    # Bias-only grad (x frozen, weight frozen, bias trainable) skips all e5m2 quantize ops
    b = torch.zeros((48,), dtype=torch.bfloat16, requires_grad=True)
    y_b = lp._OcpFP8LinearFn.apply(
        x, w_dual.detach().requires_grad_(False), b, "tensorwise", None, None, None, None
    )
    y_b.backward(dy)
    assert b.grad is not None and torch.allclose(b.grad.float(), dy.float().sum(dim=0), atol=1e-2, rtol=1e-2)


# -----------------------------------------------------------------------------
# 3. _OcpFP8FusedSwiGLUFFNFn frozen & mixed grad combinations (eager + compile)
# -----------------------------------------------------------------------------
@pytest.mark.parametrize(
    "grad_flags",
    [
        (True, False, False),
        (True, True, False),
        (True, False, True),
        (True, True, True),
        (False, False, True),
        (False, True, False),
        (False, True, True),
    ],
)
@pytest.mark.parametrize("compile_fn", [False, True])
def test_ocp_fp8_fused_swiglu_grad_paths_and_activation_skip(monkeypatch, grad_flags, compile_fn):
    need_x, need_gu, need_down = grad_flags
    if compile_fn and grad_flags not in ((True, False, False), (True, True, True)):
        pytest.skip("Compile check covers frozen and full-trainable paths cleanly")

    monkeypatch.setattr(lp, "_use_rocm_rdna4_fp8_hip_kernels", lambda dev: True)
    monkeypatch.setattr(lp, "_can_use_hardware_fp8", lambda x, w: True)
    monkeypatch.setattr(lp, "_call_scaled_mm", _fake_scaled_mm_bf16)

    counts = {"row_e5m2": 0, "dual_e5m2": 0, "swiglu_row": 0, "swiglu_dual": 0, "swiglu_xtq": 0}
    if not compile_fn:
        orig_row_e5m2 = torch.ops.orrery.rocm_fp8_quantize_e5m2
        orig_dual_e5m2 = torch.ops.orrery.rocm_fp8_quantize_e5m2_dual
        orig_swiglu_row = torch.ops.orrery.rocm_swiglu_bwd_fp8_e5m2
        orig_swiglu_dual = torch.ops.orrery.rocm_swiglu_bwd_fp8_e5m2_dual
        orig_swiglu_xtq = torch.ops.orrery.rocm_swiglu_bwd_xtq_and_e5m2_dual

        def spy_row_e5m2(x):
            counts["row_e5m2"] += 1
            return orig_row_e5m2(x)

        def spy_dual_e5m2(x):
            counts["dual_e5m2"] += 1
            return orig_dual_e5m2(x)

        def spy_swiglu_row(ds, gu):
            counts["swiglu_row"] += 1
            return orig_swiglu_row(ds, gu)

        def spy_swiglu_dual(ds, gu):
            counts["swiglu_dual"] += 1
            return orig_swiglu_dual(ds, gu)

        def spy_swiglu_xtq(ds, gu, s_fwd):
            counts["swiglu_xtq"] += 1
            return orig_swiglu_xtq(ds, gu, s_fwd)

        monkeypatch.setattr(torch.ops.orrery, "rocm_fp8_quantize_e5m2", spy_row_e5m2)
        monkeypatch.setattr(torch.ops.orrery, "rocm_fp8_quantize_e5m2_dual", spy_dual_e5m2)
        monkeypatch.setattr(torch.ops.orrery, "rocm_swiglu_bwd_fp8_e5m2", spy_swiglu_row)
        monkeypatch.setattr(torch.ops.orrery, "rocm_swiglu_bwd_fp8_e5m2_dual", spy_swiglu_dual)
        monkeypatch.setattr(torch.ops.orrery, "rocm_swiglu_bwd_xtq_and_e5m2_dual", spy_swiglu_xtq)

    torch.manual_seed(41)
    m, d, inter = 16, 32, 48
    x0 = torch.randn((2, m // 2, d), dtype=torch.bfloat16)
    gu_w0 = torch.randn((2 * inter, d), dtype=torch.bfloat16)
    dn_w0 = torch.randn((d, inter), dtype=torch.bfloat16)
    dy = torch.randn((2, m // 2, d), dtype=torch.bfloat16)

    # Full-trainable reference (produces all reference grads)
    x_ref = x0.clone().requires_grad_(True)
    gu_ref = gu_w0.clone().requires_grad_(True)
    dn_ref = dn_w0.clone().requires_grad_(True)
    y_ref = lp._OcpFP8FusedSwiGLUFFNFn.apply(
        x_ref, gu_ref, dn_ref, None, None, None, None, None, None, None, None
    )
    y_ref.backward(dy)

    # Target test with requested requires_grad flags
    for k in counts:
        counts[k] = 0
    x = x0.clone().requires_grad_(need_x)
    gu = gu_w0.clone().requires_grad_(need_gu)
    dn = dn_w0.clone().requires_grad_(need_down)

    def _run_swiglu(x_in, gu_in, dn_in):
        return lp._OcpFP8FusedSwiGLUFFNFn.apply(
            x_in, gu_in, dn_in, None, None, None, None, None, None, None, None
        )

    fn = torch.compile(_run_swiglu, backend="eager", fullgraph=True) if compile_fn else _run_swiglu

    with _capture_saved_tensors() as saved:
        y = fn(x, gu, dn)
    y.backward(dy)

    assert torch.equal(y, y_ref)
    if need_x:
        assert torch.equal(x.grad, x_ref.grad)
    else:
        assert x.grad is None
    if need_gu:
        assert torch.equal(gu.grad, gu_ref.grad)
    else:
        assert gu.grad is None
    if need_down:
        assert torch.equal(dn.grad, dn_ref.grad)
    else:
        assert dn.grad is None

    if not compile_fn:
        if not need_gu:
            assert not any(shape == (m, d) and dt == lp.OCP_FP8_FWD_DTYPE for shape, dt in saved), (
                f"Frozen gate_up must not save xq_in, saw {saved}"
            )

        if (need_x or need_gu) and not need_down:
            assert counts["row_e5m2"] == 1 and counts["dual_e5m2"] == 0, counts
        else:
            assert counts["dual_e5m2"] == 1 and counts["row_e5m2"] == 0, counts

        if not need_down and not need_gu:
            assert counts["swiglu_row"] == 1 and counts["swiglu_dual"] == 0 and counts["swiglu_xtq"] == 0, counts
        elif not need_down and need_gu:
            assert counts["swiglu_dual"] == 1 and counts["swiglu_row"] == 0 and counts["swiglu_xtq"] == 0, counts
        elif need_x or need_gu:
            assert counts["swiglu_xtq"] == 1 and counts["swiglu_row"] == 0 and counts["swiglu_dual"] == 0, counts
        else:
            assert counts["swiglu_row"] == 0 and counts["swiglu_dual"] == 0 and counts["swiglu_xtq"] == 0, counts


# -----------------------------------------------------------------------------
# 4. Chunked ROCm CE skips dW when lm_head.weight.requires_grad=False
# -----------------------------------------------------------------------------
def test_chunked_rocm_ce_skips_dw_when_lm_head_frozen(monkeypatch):
    def _forbid_alloc(*args, **kwargs):
        raise AssertionError("_alloc_dw_accum must not be called when lm_head.weight is frozen")

    monkeypatch.setattr(rocm_ops, "_alloc_dw_accum", _forbid_alloc)
    torch.manual_seed(53)
    h = torch.randn((32, 16), dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn((64, 16), dtype=torch.bfloat16, requires_grad=False)
    y = torch.randint(0, 64, (32,))

    loss = rocm_ops.chunked_linear_cross_entropy(h, w, y, chunk_size=16)
    loss.backward()
    assert w.grad is None
    assert h.grad is not None and torch.isfinite(h.grad).all()

    h2 = h.detach().clone().requires_grad_(True)
    ce2, z2 = rocm_ops.chunked_linear_cross_entropy(h2, w, y, chunk_size=16, z_loss=True)
    (ce2 + 0.1 * z2).backward()
    assert w.grad is None
    assert h2.grad is not None and torch.isfinite(h2.grad).all()


# -----------------------------------------------------------------------------
# 5. Live RDNA4 HIP kernel parity tests (auto-run on Node1 RX 9060 XT)
# -----------------------------------------------------------------------------
def _require_rocm_hip():
    if not (torch.cuda.is_available() and rocm_ops.rocm_fused_ops_available()):
        pytest.skip("ROCm HIP fused kernels not available on this host")


@pytest.mark.parametrize("shape", [(1, 5), (1, 64), (64, 64), (67, 130), (512, 2048)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_hip_rocm_fp8_quantize_e5m2_parity_with_dual(shape, dtype):
    _require_rocm_hip()
    torch.manual_seed(61)
    x = torch.randn(shape, device="cuda", dtype=dtype)
    q_row, s_row = rocm_ops.rocm_fp8_quantize_e5m2(x)
    q_dual, qt_dual, s_dual = rocm_ops.rocm_fp8_quantize_e5m2_dual(x)
    assert q_row.shape == x.shape and qt_dual.shape == (shape[1], shape[0])
    assert torch.equal(q_row.view(torch.uint8), q_dual.view(torch.uint8))
    assert torch.equal(s_row, s_dual)

    # Also verify templated e4m3 row path and unaligned base slice
    qe4_row, se4_row = rocm_ops.rocm_fp8_quantize_e4m3(x)
    qe4_dual, _, se4_dual = torch.ops.orrery.rocm_fp8_quantize_e4m3_dual(x)
    assert torch.equal(qe4_row.view(torch.uint8), qe4_dual.view(torch.uint8))
    assert torch.equal(se4_row, se4_dual)
    if shape[1] > 3:
        xu = x[:, 1:].contiguous()
        qu, su = rocm_ops.rocm_fp8_quantize_e5m2(xu)
        qu_d, _, su_d = rocm_ops.rocm_fp8_quantize_e5m2_dual(xu)
        assert torch.equal(qu.view(torch.uint8), qu_d.view(torch.uint8))
        assert torch.equal(su, su_d)


@pytest.mark.parametrize("shape", [(1, 5), (1, 64), (64, 64), (67, 130), (512, 5632)])
def test_hip_rocm_swiglu_bwd_fp8_e5m2_parity_with_dual(shape):
    _require_rocm_hip()
    torch.manual_seed(67)
    m, i = shape
    d_swiglu = torch.randn((m, i), device="cuda", dtype=torch.bfloat16)
    gate_up = torch.randn((m, 2 * i), device="cuda", dtype=torch.bfloat16)
    q_row, s_row = rocm_ops.rocm_swiglu_bwd_fp8_e5m2(d_swiglu, gate_up)
    q_dual, qt_dual, s_dual = rocm_ops.rocm_swiglu_bwd_fp8_e5m2_dual(d_swiglu, gate_up)
    assert q_row.shape == (m, 2 * i) and qt_dual.shape == (2 * i, m)
    assert torch.equal(q_row.view(torch.uint8), q_dual.view(torch.uint8))
    assert torch.equal(s_row, s_dual)


@pytest.mark.parametrize("compile_fn", [False, True])
def test_hip_frozen_fp8_linear_and_swiglu_end_to_end_eager_and_compile(compile_fn):
    _require_rocm_hip()
    if not lp._use_rocm_rdna4_fp8_hip_kernels(torch.device("cuda")):
        pytest.skip("Not running on an RDNA4 HIP FP8 device")

    torch.manual_seed(71)
    m, d, inter = 128, 256, 512
    x0 = torch.randn((1, m, d), device="cuda", dtype=torch.bfloat16)
    dy = torch.randn((1, m, d), device="cuda", dtype=torch.bfloat16)

    lin_ref = lp.OrreryFP8Linear(d, d, bias=False, recipe="tensorwise", cache_fp8_weights=True, cache_weights_mode="bwd").to("cuda", dtype=torch.bfloat16)
    lin_frz = lp.OrreryFP8Linear(d, d, bias=False, recipe="tensorwise", cache_fp8_weights=True, cache_weights_mode="bwd").to("cuda", dtype=torch.bfloat16)
    lin_frz.load_state_dict(lin_ref.state_dict())
    lin_frz.weight.requires_grad_(False)
    lin_ref.refresh_weight_scale()
    lin_frz.refresh_weight_scale()

    x_ref = x0.clone().requires_grad_(True)
    x_frz = x0.clone().requires_grad_(True)
    fn_lin = torch.compile(lin_frz, fullgraph=True) if compile_fn else lin_frz
    y_ref = lin_ref(x_ref)
    y_ref.backward(dy)
    y_frz = fn_lin(x_frz)
    y_frz.backward(dy)
    assert torch.equal(y_frz, y_ref)
    assert torch.equal(x_frz.grad, x_ref.grad)
    assert lin_frz.weight.grad is None

    gu_ref = lp.OrreryFP8Linear(d, 2 * inter, bias=False, recipe="tensorwise", cache_fp8_weights=True, cache_weights_mode="bwd").to("cuda", dtype=torch.bfloat16)
    dn_ref = lp.OrreryFP8Linear(inter, d, bias=False, recipe="tensorwise", cache_fp8_weights=True, cache_weights_mode="bwd").to("cuda", dtype=torch.bfloat16)
    gu_frz = lp.OrreryFP8Linear(d, 2 * inter, bias=False, recipe="tensorwise", cache_fp8_weights=True, cache_weights_mode="bwd").to("cuda", dtype=torch.bfloat16)
    dn_frz = lp.OrreryFP8Linear(inter, d, bias=False, recipe="tensorwise", cache_fp8_weights=True, cache_weights_mode="bwd").to("cuda", dtype=torch.bfloat16)
    gu_frz.load_state_dict(gu_ref.state_dict())
    dn_frz.load_state_dict(dn_ref.state_dict())
    gu_frz.weight.requires_grad_(False)
    dn_frz.weight.requires_grad_(False)
    for mod in (gu_ref, dn_ref, gu_frz, dn_frz):
        mod.refresh_weight_scale()

    xs_ref = x0.clone().requires_grad_(True)
    xs_frz = x0.clone().requires_grad_(True)

    def _run_ffn(inp):
        return lp.ocp_fp8_fused_swiglu_ffn(inp, gu_frz, dn_frz)

    fn_ffn = torch.compile(_run_ffn, fullgraph=True) if compile_fn else _run_ffn
    ys_ref = lp.ocp_fp8_fused_swiglu_ffn(xs_ref, gu_ref, dn_ref)
    ys_ref.backward(dy)
    ys_frz = fn_ffn(xs_frz)
    ys_frz.backward(dy)
    assert torch.equal(ys_frz, ys_ref)
    assert torch.equal(xs_frz.grad, xs_ref.grad)
    assert gu_frz.weight.grad is None and dn_frz.weight.grad is None
