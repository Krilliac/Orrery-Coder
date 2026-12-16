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


def test_ocp_fp8_cache_weights_fwd_mode_and_bwd_u8_transpose_parity(monkeypatch):
    import copy
    import torch.nn as nn

    def _fake_scaled_mm(a, b, scale_a, scale_b, out_dtype):
        assert a.ndim == 2 and b.ndim == 2
        assert a.is_contiguous()
        assert b.stride(0) == 1 and b.stride(1) == b.shape[0]
        return ((a.float() * scale_a) @ (b.float() * scale_b)).to(out_dtype)

    monkeypatch.setattr(lp, "_can_use_hardware_fp8", lambda x, w: True)
    monkeypatch.setattr(lp, "_call_scaled_mm", _fake_scaled_mm)
    monkeypatch.setattr(lp, "_use_rocm_rdna4_fp8_hip_kernels", lambda _dev: False)

    torch.manual_seed(123)
    base = nn.Linear(32, 48, bias=True, dtype=torch.bfloat16)
    ref = lp.OrreryFP8Linear.from_linear(copy.deepcopy(base), recipe="tensorwise")
    fwd_mod = lp.OrreryFP8Linear.from_linear(
        copy.deepcopy(base), recipe="tensorwise", cache_weights=True, cache_weights_mode="fwd"
    )
    bwd_mod = lp.OrreryFP8Linear.from_linear(
        copy.deepcopy(base), recipe="tensorwise", cache_weights=True, cache_weights_mode="bwd"
    )

    assert fwd_mod._buffers["_fp8_wq_buf"] is not None
    assert fwd_mod._buffers["_fp8_wtq_buf"] is None
    assert bwd_mod._buffers["_fp8_wq_buf"] is None
    assert bwd_mod._buffers["_fp8_wtq_buf"] is not None

    x = torch.randn(1, 16, 32, dtype=torch.bfloat16)
    g = torch.randn(1, 16, 48, dtype=torch.bfloat16)
    for mod in (fwd_mod, bwd_mod):
        xm, xr = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
        ref.zero_grad(set_to_none=True)
        ym, yr = mod(xm), ref(xr)
        assert torch.equal(ym, yr)
        ym.backward(g)
        yr.backward(g)
        assert torch.equal(xm.grad, xr.grad)
        assert torch.equal(mod.weight.grad, ref.weight.grad)
        assert torch.equal(mod.bias.grad, ref.bias.grad)

    # Refresh after in-place weight update keeps fwd_mod bit-exact with ref.
    with torch.no_grad():
        fwd_mod.weight.mul_(1.75)
        ref.weight.mul_(1.75)
    lp.bump_ocp_fp8_weight_generation(fwd_mod)
    lp.refresh_ocp_fp8_weight_scales(fwd_mod)
    assert torch.equal(fwd_mod(x), ref(x))


@pytest.mark.parametrize("cache_mode", ["both", "bwd", "fwd"])
def test_ocp_fp8_fused_swiglu_ffn_fwd_bwd_and_compile_fullgraph_parity(monkeypatch, cache_mode):
    import copy
    import orrery.fused_rocm_ops as rocm_ops  # noqa: F401 - registers custom ops

    def _fake_scaled_mm(a, b, scale_a, scale_b, out_dtype):
        assert a.ndim == 2 and b.ndim == 2
        assert a.is_contiguous()
        assert b.stride(0) == 1 and b.stride(1) == b.shape[0]
        return ((a.float() * scale_a) @ (b.float() * scale_b)).to(out_dtype)

    monkeypatch.setattr(lp, "_can_use_hardware_fp8", lambda x, w: True)
    monkeypatch.setattr(lp, "_call_scaled_mm", _fake_scaled_mm)
    monkeypatch.setattr(lp, "_use_rocm_rdna4_fp8_hip_kernels", lambda _dev: True)
    monkeypatch.delenv("ORRERY_DISABLE_ROCM_FP8_SWIGLU", raising=False)

    torch.manual_seed(77)
    ref_ffn = modeling.SwiGLUFFN(32, 48).to(torch.bfloat16)
    ref_ffn.fuse_projections()
    fused_ffn = copy.deepcopy(ref_ffn)

    lp.convert_to_ocp_fp8_linear(ref_ffn, recipe="tensorwise", min_dim=16, cache_weights=True, cache_weights_mode=cache_mode)
    lp.convert_to_ocp_fp8_linear(fused_ffn, recipe="tensorwise", min_dim=16, cache_weights=True, cache_weights_mode=cache_mode)

    x0 = torch.randn(1, 16, 32, dtype=torch.bfloat16)
    g0 = torch.randn(1, 16, 32, dtype=torch.bfloat16)

    # Reference disables fused SwiGLU dispatch to run unfused OrreryFP8Linear + F.silu
    monkeypatch.setenv("ORRERY_DISABLE_ROCM_FP8_SWIGLU", "1")
    xr = x0.clone().requires_grad_(True)
    yr = ref_ffn(xr)
    yr.backward(g0)

    monkeypatch.delenv("ORRERY_DISABLE_ROCM_FP8_SWIGLU", raising=False)
    xf = x0.clone().requires_grad_(True)
    yf = fused_ffn(xf)
    yf.backward(g0)

    def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
        af, bf = a.detach().float(), b.detach().float()
        return float((af - bf).norm() / bf.norm().clamp(min=1e-6))

    assert _rel_l2(yf, yr) < 2e-2
    assert _rel_l2(xf.grad, xr.grad) < 3e-2
    assert _rel_l2(fused_ffn.gate_up_proj.weight.grad, ref_ffn.gate_up_proj.weight.grad) < 3e-2
    assert _rel_l2(fused_ffn.down_proj.weight.grad, ref_ffn.down_proj.weight.grad) < 3e-2

    # Verify fullgraph=True torch.compile has 0 graph breaks!
    try:
        torch._dynamo.reset()
        compiled_ffn = torch.compile(fused_ffn, fullgraph=True, dynamic=False, backend="aot_eager")
        xc = x0.clone().requires_grad_(True)
        fused_ffn.zero_grad(set_to_none=True)
        yc = compiled_ffn(xc)
        yc.backward(g0)
        assert torch.allclose(yc.float(), yf.detach().float(), rtol=1e-4, atol=1e-4)
        assert torch.allclose(xc.grad.float(), xf.grad.float(), rtol=1e-4, atol=1e-4)
    finally:
        torch._dynamo.reset()


def test_rocm_varlen_attn_packed_custom_op_zero_graph_breaks_and_zero_recompiles(monkeypatch):
    from orrery.configuration_orrery import OrreryConfig

    # Mock the underlying AOTriton _varlen_attn fwd/bwd on CPU so we can verify 0 graph breaks + 0 recompiles.
    seen_meta: list[tuple[list[int], int]] = []

    def _fake_varlen_fwd(q, k, v, cu, max_len, enable_gqa):
        seen_meta.append((cu.tolist(), int(max_len)))
        out = q * 0.5
        lse = torch.zeros((q.size(1), q.size(0)), dtype=torch.float32, device=q.device)
        rng = torch.zeros((2,), dtype=torch.uint64, device=q.device)
        return out, lse, rng

    def _fake_varlen_bwd(grad_out, q, k, v, out, lse, rng_state, cu, max_len):
        return grad_out * 0.5, torch.zeros_like(k), torch.zeros_like(v)

    monkeypatch.setattr(modeling, "_call_rocm_varlen_fwd", _fake_varlen_fwd)
    monkeypatch.setattr(modeling, "_call_rocm_varlen_bwd", _fake_varlen_bwd)
    monkeypatch.setattr(modeling, "_intra_doc_uses_flex", lambda backend, dev_type: True)
    monkeypatch.delenv("ORRERY_DISABLE_ROCM_VARLEN_CUSTOM_OP", raising=False)

    cfg = OrreryConfig.minimal_pretrain_core(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_trunk_layers=1,
        trunk_layer_types=["gqa"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=32,
        bos_token_id=1,
        intra_doc_mask=True,
        attn_value_residual=False,
    )
    torch.manual_seed(19)
    block = modeling.OrreryBlock(cfg, "gqa")
    block.mixer.intra_doc_backend = "flex"
    cos = torch.ones(2, 16, 8, dtype=torch.float32)
    sin = torch.zeros(2, 16, 8, dtype=torch.float32)

    doc1 = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2], [0] * 16], dtype=torch.long)
    doc2 = torch.tensor([[0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7], [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3]], dtype=torch.long)
    ctx1 = modeling._AttnForwardCtx(doc_ids=doc1)
    ctx2 = modeling._AttnForwardCtx(doc_ids=doc2)

    compile_count = 0

    def _counting_backend(gm, example_inputs):
        nonlocal compile_count
        compile_count += 1
        return torch._dynamo.backends.debugging.aot_eager(gm, example_inputs)

    try:
        torch._dynamo.reset()
        compiled_blk = torch.compile(block, fullgraph=True, dynamic=False, backend=_counting_backend)
        for ctx_cur in (ctx1, ctx2):
            ctx_cur.varlen_meta()
            x = torch.randn(2, 16, 32, dtype=torch.bfloat16, requires_grad=True)
            y, _ = compiled_blk(x, cos=cos, sin=sin, attn_ctx=ctx_cur)
            y.float().sum().backward()
            assert x.grad is not None and torch.isfinite(x.grad).all()
        # Exactly 1 graph compilation across 2 batches with totally different cu_seqlens & max_len!
        assert compile_count == 1, f"Expected 1 compile with 0 recompiles, got {compile_count}"
        assert len(seen_meta) == 2 and seen_meta[0] != seen_meta[1]
    finally:
        torch._dynamo.reset()


def test_rocm_fp8_and_swiglu_custom_ops_cpu_fallback_and_manifest():
    import orrery.fused_rocm_ops as rocm_ops

    torch.manual_seed(91)
    # Exercise odd non-64-aligned shapes + bf16/f32 dtypes on CPU reference paths
    for dtype in (torch.bfloat16, torch.float32):
        x = torch.randn(19, 37, dtype=dtype)
        xq, sx = rocm_ops.rocm_fp8_quantize_e4m3(x)
        assert xq.dtype == torch.float8_e4m3fn and sx.shape == ()
        xq2 = rocm_ops.rocm_fp8_quantize_e4m3_with_scale(x, 1.0 / sx)
        assert torch.equal(xq.view(torch.uint8), xq2.view(torch.uint8))
        wq, wtq = rocm_ops.rocm_fp8_quantize_e4m3_with_scale_dual(x, 1.0 / sx)
        assert torch.equal(wq.view(torch.uint8), xq.view(torch.uint8))
        assert torch.equal(wtq.view(torch.uint8), rocm_ops.rocm_fp8_transpose_u8(wq).view(torch.uint8))
        dyq, dytq, sdy = rocm_ops.rocm_fp8_quantize_e5m2_dual(x)
        assert dyq.dtype == torch.float8_e5m2 and dytq.shape == (37, 19)
        assert torch.equal(dytq.view(torch.uint8), dyq.view(torch.uint8).t().contiguous())

    gu = torch.randn(19, 64, dtype=torch.bfloat16)
    ds = torch.randn(19, 32, dtype=torch.bfloat16)
    aq, sa = rocm_ops.rocm_swiglu_fwd_fp8_e4m3(gu)
    atq = rocm_ops.rocm_swiglu_fwd_fp8_e4m3_t(gu, sa)
    assert aq.shape == (19, 32) and atq.shape == (32, 19)
    assert torch.equal(atq.view(torch.uint8), aq.view(torch.uint8).t().contiguous())
    dgu_q, dgu_tq, s_dgu = rocm_ops.rocm_swiglu_bwd_fp8_e5m2_dual(ds, gu)
    assert dgu_q.shape == (19, 64) and dgu_tq.shape == (64, 19) and s_dgu.shape == ()
    assert torch.equal(dgu_tq.view(torch.uint8), dgu_q.view(torch.uint8).t().contiguous())
    atq_f, dgu_qf, dgu_tqf, s_dguf = rocm_ops.rocm_swiglu_bwd_xtq_and_e5m2_dual(ds, gu, sa)
    assert torch.equal(atq_f.view(torch.uint8), atq.view(torch.uint8))
    assert torch.equal(dgu_qf.view(torch.uint8), dgu_q.view(torch.uint8))
    assert torch.equal(dgu_tqf.view(torch.uint8), dgu_tq.view(torch.uint8))
    assert torch.equal(s_dguf, s_dgu)


def test_train_lm_cli_accepts_rdna4_fp8_and_batched_ns_flags():
    from orrery.train_lm import build_arg_parser

    parser = build_arg_parser()
    for mode in ("both", "bwd", "fwd"):
        args = parser.parse_args(
            [
                "--preset", "zero-core-1b-gqa", "--device", "cuda",
                "--seq-len", "2048", "--batch-size", "2",
                "--optimizer", "muon", "--normuon", "--normuon-beta2", "0.95",
                "--muon-lr", "1e-3", "--adam-lr", "6e-4", "--weight-decay", "0.05", "--mu-centering",
                "--attn-value-residual", "--intra-doc-mask", "--intra-doc-backend", "flex", "--doc-shuffle",
                "--compile", "--compile-mode", "blocks", "--compile-ns", "--batched-ns",
                "--fused-projections", "--muon-ns-mode", "standard", "--combine-step-stats",
                "--sr-bf16-weights", "--optim-state-dtype", "fp32",
                "--ocp-fp8-linear", "--ocp-fp8-recipe", "tensorwise", "--ocp-fp8-cache-weight-scales",
                "--ocp-fp8-cache-weights", "--ocp-fp8-cache-weights-mode", mode,
                "--tunableop-file", "/tmp/dummy.csv",
                "--eval-every", "0", "--skip-init-eval", "--skip-samples",
                "--out", "/tmp/out", "--steps", "3", "--grad-accum", "32", "--max-seconds", "240",
                "--val-tokens", "4096", "--eval-batch-size", "1", "--log-every", "1",
                "--save-every-minutes", "0", "--keep-last", "1", "--no-final-save",
            ]
        )
        assert args.no_batched_ns is False
        assert args.ocp_fp8_cache_weights_mode == mode
    args_off = parser.parse_args(["--no-batched-ns"])
    assert args_off.no_batched_ns is True


def test_call_rocm_varlen_helpers_have_no_torch_scoping_shadow(monkeypatch):
    import types
    import orrery.modeling_orrery as modeling

    calls = []
    stub_ns = types.SimpleNamespace(
        _varlen_attn=lambda *a: (calls.append(("fwd", len(a))) or (a[0], a[0], a[0])),
        _varlen_attn_backward=lambda *a: (calls.append(("bwd", len(a))) or (a[0], a[1], a[2])),
    )
    monkeypatch.setattr(torch.ops, "torch_attn", stub_ns, raising=False)
    t = torch.zeros(4, 2, 8)
    cu = torch.tensor([0, 4], dtype=torch.int32)
    modeling._call_rocm_varlen_fwd(t, t, t, cu, 4, True)
    modeling._call_rocm_varlen_bwd(t, t, t, t, t, t, t, cu, 4)
    assert calls == [("fwd", 14), ("bwd", 14)]


def test_rocm_qknorm_rope_qkv_packed_fwd_bwd_and_compile_fullgraph(monkeypatch):
    import orrery.fused_rocm_ops as rocm_ops
    import orrery.lowprec_training as lp
    import orrery.modeling_orrery as modeling
    from orrery.configuration_orrery import OrreryConfig

    torch.manual_seed(31)
    B, T, H_q, H_kv, D = 2, 16, 4, 2, 128
    qkv = torch.randn(B, T, (H_q + 2 * H_kv) * D, dtype=torch.bfloat16, requires_grad=True)
    qw = torch.randn(D, dtype=torch.float32, requires_grad=True)
    kw = torch.randn(D, dtype=torch.float32, requires_grad=True)
    cos = torch.randn(1, T, D, dtype=torch.float32)
    sin = torch.randn(1, T, D, dtype=torch.float32)

    # 1. Exact fwd+bwd parity vs RMSNorm + apply_rope + split reference
    q_p, k_p, v_p = rocm_ops.rocm_qknorm_rope_qkv_packed(qkv, qw, kw, cos, sin, H_q, H_kv, eps=1e-6)
    gq = torch.randn_like(q_p)
    gk = torch.randn_like(k_p)
    gv = torch.randn_like(v_p)
    (q_p.float() * gq.float()).sum().add((k_p.float() * gk.float()).sum()).add((v_p.float() * gv.float()).sum()).backward()
    dqkv_got, dqw_got, dkw_got = qkv.grad.clone(), qw.grad.clone(), kw.grad.clone()

    qkv_r = qkv.detach().clone().requires_grad_(True)
    qw_r = qw.detach().clone().requires_grad_(True)
    kw_r = kw.detach().clone().requires_grad_(True)
    qf, kf, vf = qkv_r.split((H_q * D, H_kv * D, H_kv * D), dim=-1)
    q4 = qf.view(B, T, H_q, D).transpose(1, 2)
    k4 = kf.view(B, T, H_kv, D).transpose(1, 2)
    qn = (torch.nn.functional.rms_norm(q4.float(), (D,), None, 1e-6).to(torch.bfloat16) * qw_r)
    kn = (torch.nn.functional.rms_norm(k4.float(), (D,), None, 1e-6).to(torch.bfloat16) * kw_r)
    qr = modeling.apply_rope(qn, cos, sin).transpose(1, 2).to(torch.bfloat16).reshape(B * T, H_q, D)
    kr = modeling.apply_rope(kn, cos, sin).transpose(1, 2).to(torch.bfloat16).reshape(B * T, H_kv, D)
    vr = vf.reshape(B * T, H_kv, D)
    (qr.float() * gq.float()).sum().add((kr.float() * gk.float()).sum()).add((vr.float() * gv.float()).sum()).backward()

    assert torch.allclose(q_p.float(), qr.float(), atol=2e-2, rtol=2e-2)
    assert torch.allclose(k_p.float(), kr.float(), atol=2e-2, rtol=2e-2)
    assert torch.equal(v_p, vr)
    assert float((dqkv_got.float() - qkv_r.grad.float()).norm() / qkv_r.grad.float().norm().clamp(min=1e-6)) < 5e-3
    assert float((dqw_got - qw_r.grad).norm() / qw_r.grad.norm().clamp(min=1e-6)) < 5e-3
    assert float((dkw_got - kw_r.grad).norm() / kw_r.grad.norm().clamp(min=1e-6)) < 5e-3

    # 2. fullgraph=True compile with fused_projections + head_dim=128 + attn_value_residual (0 graph breaks!)
    def _fake_varlen_fwd(q, k, v, cu, max_len, enable_gqa):
        out = q.clone()
        lse = torch.zeros((q.size(1), q.size(0)), dtype=torch.float32, device=q.device)
        rng = torch.zeros((2,), dtype=torch.uint64, device=q.device)
        return out, lse, rng

    def _fake_varlen_bwd(grad_out, q, k, v, out, lse, rng_state, cu, max_len):
        return grad_out * 0.5, torch.zeros_like(k), torch.zeros_like(v)

    monkeypatch.setattr(modeling, "_call_rocm_varlen_fwd", _fake_varlen_fwd)
    monkeypatch.setattr(modeling, "_call_rocm_varlen_bwd", _fake_varlen_bwd)
    monkeypatch.setattr(modeling, "_intra_doc_uses_flex", lambda backend, dev_type: True)
    monkeypatch.setattr(lp, "_use_rocm_rdna4_fp8_hip_kernels", lambda dev: True)
    monkeypatch.setitem(modeling._LOWPREC_TRAINING_CACHE, "mod", lp)
    monkeypatch.setitem(modeling._FUSED_ROCM_OPS_CACHE, "mod", rocm_ops)
    monkeypatch.delenv("ORRERY_DISABLE_ROCM_QKNORM_ROPE_PACKED", raising=False)

    cfg = OrreryConfig.minimal_pretrain_core(
        vocab_size=64,
        hidden_size=256,
        intermediate_size=512,
        num_trunk_layers=2,
        trunk_layer_types=["gqa", "gqa"],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=128,
        max_position_embeddings=32,
        bos_token_id=1,
        intra_doc_mask=True,
        attn_value_residual=True,
    )
    b0 = modeling.OrreryBlock(cfg, "gqa")
    b1 = modeling.OrreryBlock(cfg, "gqa")
    b0.mixer.vres_role = "first"
    b1.mixer.vres_role = "mix"
    if b1.mixer.value_lam is None:
        b1.mixer.value_lam = torch.nn.Parameter(torch.tensor(0.5))
    for b in (b0, b1):
        b.mixer.intra_doc_backend = "flex"
        b.mixer.fuse_projections()

    compile_count = 0

    def _counting_backend(gm, example_inputs):
        nonlocal compile_count
        compile_count += 1
        return torch._dynamo.backends.debugging.aot_eager(gm, example_inputs)

    try:
        torch._dynamo.reset()
        c0 = torch.compile(b0, fullgraph=True, dynamic=False, backend=_counting_backend)
        c1 = torch.compile(b1, fullgraph=True, dynamic=False, backend=_counting_backend)
        for doc_ids in (
            torch.tensor([[0] * 8 + [1] * 8, [0] * 16], dtype=torch.long),
            torch.tensor([[0, 0, 1, 1, 2, 2, 3, 3] * 2, [0] * 4 + [1] * 12], dtype=torch.long),
        ):
            ctx = modeling._AttnForwardCtx(doc_ids=doc_ids, value_residual=True)
            ctx.varlen_meta()
            x = torch.randn(2, 16, 256, dtype=torch.float32, requires_grad=True)
            with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                h, _ = c0(x, cos=cos, sin=sin, attn_ctx=ctx)
                y, _ = c1(h, cos=cos, sin=sin, attn_ctx=ctx)
            y.float().sum().backward()
            assert x.grad is not None and torch.isfinite(x.grad).all()
        assert compile_count == 2, f"Expected 2 compiles (1 per block, 0 recompiles), got {compile_count}"
    finally:
        torch._dynamo.reset()


def test_rocm_sr_bf16_muon_update_cpu_fallback_guard():
    import orrery.fused_rocm_ops as rocm_ops

    p = torch.randn(64, 64, dtype=torch.bfloat16)
    orth = torch.randn(64, 64, dtype=torch.float32)
    assert rocm_ops.rocm_sr_bf16_muon_update_(p, orth, lr_wd=1e-4, neg_lr_scale=-1e-3, cautious_wd=False) is False



