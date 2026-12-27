"""CPU unit tests for Revision-3 T1: Cross-GA OCP FP8 weight-scale caching (COAT Appendix G.5)."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import orrery.lowprec_training as lp


def _fake_scaled_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    assert a.ndim == 2 and b.ndim == 2
    assert a.is_contiguous()
    assert b.stride(0) == 1 and b.stride(1) == b.shape[0]
    assert scale_a.dtype == torch.float32 and scale_b.dtype == torch.float32
    out = (a.float() * scale_a) @ (b.float() * scale_b)
    return out.to(out_dtype)


@pytest.mark.parametrize("recipe", ["tensorwise", "rowwise"])
def test_cross_ga_32_microbatches_single_miss_and_bit_exact_scale(recipe: str, monkeypatch):
    torch.manual_seed(17)
    base = nn.Linear(32, 48, bias=True, dtype=torch.bfloat16)
    mod = lp.OrreryFP8Linear.from_linear(base, recipe=recipe, cache_weight_scales=True)

    compute_calls = 0
    orig_compute = lp._compute_fp8_weight_scale

    def _counting_compute(x, r, fp8_dtype=lp.OCP_FP8_FWD_DTYPE, fp8_max=lp.OCP_E4M3_MAX):
        nonlocal compute_calls
        compute_calls += 1
        return orig_compute(x, r, fp8_dtype, fp8_max)

    monkeypatch.setattr(lp, "_compute_fp8_weight_scale", _counting_compute)

    scales: list[torch.Tensor] = []
    inv_scales: list[torch.Tensor] = []
    for _ in range(32):
        sw, inv_sw = mod.compute_or_get_weight_scale(return_inv=True)
        scales.append(sw)
        inv_scales.append(inv_sw)

    assert compute_calls == 1
    stats = lp.get_ocp_fp8_weight_scale_cache_stats(mod)
    assert stats == {
        "hits": 31,
        "misses": 1,
        "invalidations": 0,
        "modules": 1,
        "scale_checked_layers": 0,
        "scale_mismatch_layers": 0,
    }

    # All 32 microbatches receive the exact same cached scale tensor object.
    assert all(s is scales[0] for s in scales)
    assert all(inv is inv_scales[0] for inv in inv_scales)
    assert scales[0].dtype == torch.float32
    assert scales[0].shape == (() if recipe == "tensorwise" else (48, 1))

    # Cache must never store persistent FP8 weight payloads.
    assert mod._cached_sw is scales[0]
    assert mod._weight_scale_cache.cached_sw is scales[0]
    assert mod._weight_scale_cache.cached_sw.dtype == torch.float32
    for attr_val in vars(mod).values():
        if isinstance(attr_val, torch.Tensor):
            assert attr_val.dtype not in (lp.OCP_FP8_FWD_DTYPE, lp.OCP_FP8_BWD_DTYPE)

    # Bit-identical sw and wq vs fresh _quantize_fp8_* computation.
    w_2d = mod.weight.contiguous()
    if recipe == "tensorwise":
        wq_ref, sw_ref = lp._quantize_fp8_tensorwise(w_2d, lp.OCP_FP8_FWD_DTYPE, lp.OCP_E4M3_MAX)
        wq_cached, sw_cached = lp._quantize_fp8_tensorwise_with_scale(
            w_2d, lp.OCP_FP8_FWD_DTYPE, lp.OCP_E4M3_MAX, scales[0], inv_scales[0]
        )
    else:
        wq_ref, sw_ref = lp._quantize_fp8_rowwise(w_2d, lp.OCP_FP8_FWD_DTYPE, lp.OCP_E4M3_MAX)
        wq_cached, sw_cached = lp._quantize_fp8_rowwise_with_scale(
            w_2d, lp.OCP_FP8_FWD_DTYPE, lp.OCP_E4M3_MAX, scales[0], inv_scales[0]
        )

    assert torch.equal(sw_cached, sw_ref)
    assert torch.equal(wq_cached.view(torch.uint8), wq_ref.view(torch.uint8))


@pytest.mark.parametrize("recipe", ["tensorwise", "rowwise"])
def test_inplace_weight_mutation_and_generation_bump_invalidates_stale_scale(recipe: str):
    torch.manual_seed(29)
    model = nn.Sequential(
        lp.OrreryFP8Linear(32, 48, bias=False, recipe=recipe, cache_weight_scales=True, dtype=torch.bfloat16),
        nn.ReLU(),
        lp.OrreryFP8Linear(48, 32, bias=True, recipe=recipe, cache_weight_scales=True, dtype=torch.bfloat16),
    )

    sw0_before = model[0].compute_or_get_weight_scale().clone()
    sw2_before = model[2].compute_or_get_weight_scale().clone()
    assert lp.get_ocp_fp8_weight_scale_cache_stats(model) == {
        "hits": 0,
        "misses": 2,
        "invalidations": 0,
        "modules": 2,
        "scale_checked_layers": 0,
        "scale_mismatch_layers": 0,
    }

    # Simulate in-place optimizer.step() / DiLoCo pull / checkpoint load mutating weights in place.
    with torch.no_grad():
        model[0].weight.mul_(4.0)
        model[2].weight.mul_(0.25)

    n_bumped = lp.bump_ocp_fp8_weight_generation(model)
    assert n_bumped == 2
    assert model[0].weight_generation == 1
    assert model[2].weight_generation == 1
    assert model[0]._cached_sw is None
    assert model[2]._cached_sw is None

    sw0_after = model[0].compute_or_get_weight_scale()
    sw2_after = model[2].compute_or_get_weight_scale()

    _, sw0_expected = lp._quantize_fp8_tensorwise(model[0].weight, lp.OCP_FP8_FWD_DTYPE, lp.OCP_E4M3_MAX) if recipe == "tensorwise" else lp._quantize_fp8_rowwise(model[0].weight, lp.OCP_FP8_FWD_DTYPE, lp.OCP_E4M3_MAX)
    _, sw2_expected = lp._quantize_fp8_tensorwise(model[2].weight, lp.OCP_FP8_FWD_DTYPE, lp.OCP_E4M3_MAX) if recipe == "tensorwise" else lp._quantize_fp8_rowwise(model[2].weight, lp.OCP_FP8_FWD_DTYPE, lp.OCP_E4M3_MAX)

    assert not torch.equal(sw0_after, sw0_before)
    assert not torch.equal(sw2_after, sw2_before)
    assert torch.equal(sw0_after, sw0_expected)
    assert torch.equal(sw2_after, sw2_expected)

    # Explicit invalidate_ocp_fp8_weight_scale_cache also clears and bumps generation.
    assert lp.invalidate_ocp_fp8_weight_scale_cache(model) == 2
    assert model[0].weight_generation == 2
    assert model[0]._cached_sw is None
    assert lp.get_ocp_fp8_weight_scale_cache_stats(model) == {
        "hits": 0,
        "misses": 4,
        "invalidations": 4,
        "modules": 2,
        "scale_checked_layers": 0,
        "scale_mismatch_layers": 0,
    }


def test_cache_key_discriminates_pointer_recipe_dtype_shape_and_phase_toggle():
    torch.manual_seed(31)
    mod = lp.OrreryFP8Linear(32, 48, bias=False, recipe="tensorwise", cache_weight_scales=True, dtype=torch.bfloat16)
    model = nn.Sequential(mod)

    s1 = mod.compute_or_get_weight_scale()
    # Same weight, same recipe -> hit
    assert mod.compute_or_get_weight_scale() is s1

    # Recipe change -> cache miss (key includes recipe)
    mod.fp8_recipe = "rowwise"
    s2 = mod.compute_or_get_weight_scale()
    assert s2.shape == (48, 1)
    assert s2 is not s1

    # Tensor replacement (id(weight) change) -> cache miss
    mod.weight = nn.Parameter(torch.randn(48, 32, dtype=torch.bfloat16))
    s3 = mod.compute_or_get_weight_scale()
    assert s3 is not s2

    # Dtype change in cache lookup -> cache miss
    mod.weight = nn.Parameter(mod.weight.detach().float())
    s4 = mod.compute_or_get_weight_scale()
    assert s4 is not s3

    # Shape change in cache key -> cache miss
    w_other_shape = torch.randn(64, 32, dtype=torch.float32)
    s5, _ = mod._weight_scale_cache.get_or_compute(w_other_shape, "rowwise")
    assert s5.shape == (64, 1)

    # Re-populate for mod.weight, then toggle precision phase False -> True -> must invalidate!
    mod.compute_or_get_weight_scale()
    gen_before = mod.weight_generation
    assert mod._cached_sw is not None

    assert lp.set_ocp_fp8_enabled(model, False) == 1
    assert mod.fp8_enabled is False
    assert mod._cached_sw is None
    assert mod.weight_generation == gen_before + 1

    assert lp.set_ocp_fp8_enabled(model, True) == 1
    assert mod.fp8_enabled is True
    assert mod._cached_sw is None
    assert mod.weight_generation == gen_before + 2


@pytest.mark.parametrize("recipe", ["tensorwise", "rowwise"])
def test_forward_backward_end_to_end_gradient_parity_across_4_microbatches(recipe: str, monkeypatch):
    monkeypatch.setattr(lp, "_can_use_hardware_fp8", lambda x, w: True)
    monkeypatch.setattr(lp, "_call_scaled_mm", _fake_scaled_mm)

    torch.manual_seed(101)
    base = nn.Linear(32, 48, bias=True).float()
    uncached = lp.OrreryFP8Linear.from_linear(
        copy.deepcopy(base), recipe=recipe, cache_weight_scales=False
    )
    cached = lp.OrreryFP8Linear.from_linear(
        copy.deepcopy(base), recipe=recipe, cache_weight_scales=True
    )

    # Count weight-scale computations specifically during cached vs uncached runs.
    orig_compute = lp._compute_fp8_weight_scale
    compute_calls: list[tuple[tuple[int, ...], torch.dtype]] = []

    def _spy_compute(x, r, fp8_dtype=lp.OCP_FP8_FWD_DTYPE, fp8_max=lp.OCP_E4M3_MAX):
        compute_calls.append((tuple(x.shape), fp8_dtype))
        return orig_compute(x, r, fp8_dtype, fp8_max)

    monkeypatch.setattr(lp, "_compute_fp8_weight_scale", _spy_compute)

    microbatches = [torch.randn(1, 16, 32) for _ in range(4)]
    grad_outs = [torch.randn(1, 16, 48) for _ in range(4)]

    # Run uncached baseline across 4 microbatches (accumulating gradients).
    uncached_x_grads: list[torch.Tensor] = []
    uncached_ys: list[torch.Tensor] = []
    for x_mb, g_mb in zip(microbatches, grad_outs):
        xu = x_mb.clone().requires_grad_(True)
        yu = uncached(xu)
        yu.backward(g_mb)
        assert xu.grad is not None
        uncached_ys.append(yu.detach())
        uncached_x_grads.append(xu.grad.detach())

    uncached_weight_scale_calls = sum(
        1 for shape, dt in compute_calls if shape == (48, 32) and dt == lp.OCP_FP8_FWD_DTYPE
    )
    assert uncached_weight_scale_calls == 4
    assert lp.get_ocp_fp8_weight_scale_cache_stats(uncached) == {
        "hits": 0,
        "misses": 0,
        "invalidations": 0,
        "modules": 1,
        "scale_checked_layers": 0,
        "scale_mismatch_layers": 0,
    }

    # Run cached across the same 4 microbatches (accumulating gradients).
    compute_calls.clear()
    cached_x_grads: list[torch.Tensor] = []
    cached_ys: list[torch.Tensor] = []
    for x_mb, g_mb in zip(microbatches, grad_outs):
        xc = x_mb.clone().requires_grad_(True)
        yc = cached(xc)
        yc.backward(g_mb)
        assert xc.grad is not None
        cached_ys.append(yc.detach())
        cached_x_grads.append(xc.grad.detach())

    cached_weight_scale_calls = sum(
        1 for shape, dt in compute_calls if shape == (48, 32) and dt == lp.OCP_FP8_FWD_DTYPE
    )
    assert cached_weight_scale_calls == 1
    assert lp.get_ocp_fp8_weight_scale_cache_stats(cached) == {
        "hits": 3,
        "misses": 1,
        "invalidations": 0,
        "modules": 1,
        "scale_checked_layers": 0,
        "scale_mismatch_layers": 0,
    }

    # Exact bit-for-bit forward & gradient parity (dx, dw, db) vs cache_weight_scales=False.
    for mb_idx in range(4):
        assert torch.equal(cached_ys[mb_idx], uncached_ys[mb_idx])
        assert torch.equal(cached_x_grads[mb_idx], uncached_x_grads[mb_idx])
    assert cached.weight.grad is not None and uncached.weight.grad is not None
    assert cached.bias.grad is not None and uncached.bias.grad is not None
    assert torch.equal(cached.weight.grad, uncached.weight.grad)
    assert torch.equal(cached.bias.grad, uncached.bias.grad)


def test_convert_to_ocp_fp8_linear_opt_in_default_false_and_compile_safe(monkeypatch):
    class TinyBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(32, 32, bias=False)
            self.lm_head = nn.Linear(32, 32, bias=False)

        def forward(self, x):
            return self.lm_head(self.proj(x))

    m_default = TinyBlock()
    assert lp.convert_to_ocp_fp8_linear(m_default, recipe="tensorwise", min_dim=16) == 1
    assert m_default.proj.cache_weight_scales is False

    m_cached = TinyBlock()
    assert lp.convert_to_ocp_fp8_linear(
        m_cached, recipe="tensorwise", min_dim=16, cache_weight_scales=True
    ) == 1
    assert m_cached.proj.cache_weight_scales is True

    # CPU fallback stays finite and works cleanly under torch.compile(aot_eager) both cold & warm.
    compiled = torch.compile(m_cached, backend="aot_eager")
    y_cold = compiled(torch.randn(2, 8, 32))
    assert torch.isfinite(y_cold).all()

    # Warm the cache eagerly, then exercise mocked _scaled_mm under torch.compile without stat mutation errors.
    m_cached.to(torch.bfloat16)
    monkeypatch.setattr(lp, "_can_use_hardware_fp8", lambda x, w: True)
    monkeypatch.setattr(lp, "_call_scaled_mm", _fake_scaled_mm)
    m_cached.proj.compute_or_get_weight_scale()
    stats_before = lp.get_ocp_fp8_weight_scale_cache_stats(m_cached)
    compiled2 = torch.compile(m_cached, backend="aot_eager")
    y_warm = compiled2(torch.randn(2, 16, 32, dtype=torch.bfloat16))
    assert torch.isfinite(y_warm).all()
    # Stats were NOT mutated inside torch.compiler.is_compiling() during trace/compile.
    assert lp.get_ocp_fp8_weight_scale_cache_stats(m_cached)["misses"] == stats_before["misses"]


@pytest.mark.parametrize("recipe", ["tensorwise", "rowwise"])
def test_torch_compile_multistep_multi_microbatch_hits_cache_with_zero_recompiles_and_no_weight_amax(
    recipe: str, monkeypatch
):
    monkeypatch.setattr(lp, "_can_use_hardware_fp8", lambda x, w: True)
    monkeypatch.setattr(lp, "_call_scaled_mm", _fake_scaled_mm)

    torch.manual_seed(203)
    base = nn.Linear(32, 48, bias=True, dtype=torch.bfloat16)
    m_compiled = nn.Sequential(
        lp.OrreryFP8Linear.from_linear(copy.deepcopy(base), recipe=recipe, cache_weight_scales=True)
    )
    m_uncached = nn.Sequential(
        lp.OrreryFP8Linear.from_linear(copy.deepcopy(base), recipe=recipe, cache_weight_scales=False)
    )

    def _count_fx_amax(gm: torch.fx.GraphModule) -> int:
        return sum(1 for node in gm.graph.nodes if "amax" in str(node.target))

    def _compile_with_spy(mod: nn.Module):
        compiled_graphs: list[int] = []

        def _backend(gm, example_inputs):
            fwd_amax = _count_fx_amax(gm.fwd_body_0) if hasattr(gm, "fwd_body_0") else _count_fx_amax(gm)
            compiled_graphs.append(fwd_amax)
            return torch._dynamo.backends.debugging.aot_eager(gm, example_inputs)

        return torch.compile(mod, backend=_backend, dynamic=False), compiled_graphs

    torch._dynamo.reset()
    uncached_compiled, uncached_graphs = _compile_with_spy(m_uncached)
    y_u0 = uncached_compiled(torch.randn(2, 16, 32, dtype=torch.bfloat16))
    y_u0.sum().backward()
    assert len(uncached_graphs) == 1
    assert uncached_graphs[0] == 2  # both activation x and weight w compute amax

    torch._dynamo.reset()
    compiled_mod, cached_graphs = _compile_with_spy(m_compiled)
    opt_c = torch.optim.SGD(m_compiled.parameters(), lr=0.05)
    opt_u = torch.optim.SGD(m_uncached.parameters(), lr=0.05)

    for step in range(4):
        lp.refresh_ocp_fp8_weight_scales(m_compiled)
        opt_c.zero_grad(set_to_none=True)
        opt_u.zero_grad(set_to_none=True)
        for mb in range(4):
            x_mb = torch.randn(2, 16, 32, dtype=torch.bfloat16)
            xc = x_mb.clone().requires_grad_(True)
            xu = x_mb.clone().requires_grad_(True)
            yc = compiled_mod(xc)
            yu = m_uncached(xu)
            assert torch.equal(yc, yu), f"{recipe} step={step} mb={mb} forward mismatch"
            g_out = torch.randn_like(yc)
            yc.backward(g_out)
            yu.backward(g_out)
            assert xc.grad is not None and xu.grad is not None
            assert torch.equal(xc.grad, xu.grad), f"{recipe} step={step} mb={mb} dx mismatch"
        assert torch.equal(m_compiled[0].weight.grad, m_uncached[0].weight.grad)
        assert torch.equal(m_compiled[0].bias.grad, m_uncached[0].bias.grad)
        opt_c.step()
        opt_u.step()
        lp.bump_ocp_fp8_weight_generation(m_compiled)

    # Compiled BEFORE step 0, refreshed in-place via .copy_() outside the graph:
    # exactly 1 compilation total and ONLY 1 amax in fwd_body_0 (activation only, never weight!).
    assert len(cached_graphs) == 1, f"unexpected Dynamo recompilations: {cached_graphs}"
    assert cached_graphs[0] == 1, f"expected 1 amax (activation only), got {cached_graphs}"


@pytest.mark.parametrize("recipe", ["tensorwise", "rowwise"])
def test_load_state_dict_inplace_mutation_and_sync_invalidation(recipe: str, monkeypatch):
    monkeypatch.setattr(lp, "_can_use_hardware_fp8", lambda x, w: True)
    monkeypatch.setattr(lp, "_call_scaled_mm", _fake_scaled_mm)

    torch.manual_seed(307)
    mod = lp.OrreryFP8Linear(32, 48, bias=True, recipe=recipe, cache_weight_scales=True, dtype=torch.bfloat16)
    # state_dict compatibility: non-persistent scale buffers are never persisted.
    assert set(mod.state_dict().keys()) == {"weight", "bias"}

    # Casting module dtype keeps non-persistent scale buffers in float32.
    mod.to(torch.bfloat16)
    assert mod._fp8_sw_buf.dtype == torch.float32 and mod._fp8_inv_sw_buf.dtype == torch.float32

    torch._dynamo.reset()
    compiled = torch.compile(mod, backend="aot_eager", dynamic=False)
    x = torch.randn(2, 16, 32, dtype=torch.bfloat16)

    sw_before = mod.compute_or_get_weight_scale().clone()
    y_before = compiled(x)

    # 1. load_state_dict with 10x scaled weights invalidates cache AND updates compiled buffers!
    new_w = mod.weight.detach() * 10.0
    mod.load_state_dict({"weight": new_w}, strict=False)
    assert mod._cached_sw is None
    sw_after_load = mod.compute_or_get_weight_scale()
    expected_sw = lp._compute_fp8_weight_scale(new_w, recipe, lp.OCP_FP8_FWD_DTYPE, lp.OCP_E4M3_MAX)[0]
    assert torch.allclose(sw_after_load, sw_before * 10.0, rtol=1e-2)
    assert torch.equal(sw_after_load, expected_sw)
    assert torch.equal(mod._fp8_sw_buf, expected_sw)

    y_after_load = compiled(x)
    ref_uncached = lp.OrreryFP8Linear.from_linear(
        nn.Linear(32, 48, bias=True, dtype=torch.bfloat16), recipe=recipe, cache_weight_scales=False
    )
    ref_uncached.load_state_dict(mod.state_dict())
    assert torch.equal(y_after_load, ref_uncached(x))
    assert not torch.equal(y_after_load, y_before)

    # 2. Untracked in-place weight mutation is caught eagerly by weight._version in make_key.
    with torch.no_grad():
        mod.weight.mul_(0.25)
    sw_after_inplace = mod.compute_or_get_weight_scale()
    expected_inplace = lp._compute_fp8_weight_scale(mod.weight, recipe, lp.OCP_FP8_FWD_DTYPE, lp.OCP_E4M3_MAX)[0]
    assert torch.equal(sw_after_inplace, expected_inplace)
    assert torch.equal(mod._fp8_sw_buf, expected_inplace)

    # 3. Simulated SparseLoCo pull / sync after a skipped step via load_clean_model_state_dict + refresh.
    from orrery.checkpointing import load_clean_model_state_dict

    wrapper = nn.Sequential(mod)
    pulled_w = mod.weight.detach() * 6.0
    load_clean_model_state_dict(wrapper, {"0.weight": pulled_w, "0.bias": mod.bias.detach()}, strict=True)
    lp.bump_ocp_fp8_weight_generation(wrapper)
    lp.refresh_ocp_fp8_weight_scales(wrapper)
    expected_pulled = lp._compute_fp8_weight_scale(pulled_w, recipe, lp.OCP_FP8_FWD_DTYPE, lp.OCP_E4M3_MAX)[0]
    assert torch.equal(mod._fp8_sw_buf, expected_pulled)

    # 4. Compiled post-step eval immediately after optimizer.step + bump + refresh has 0 drift vs uncached.
    opt = torch.optim.SGD([mod.weight, mod.bias], lr=1.0)
    opt.zero_grad(set_to_none=True)
    y_step = compiled(x)
    y_step.sum().backward()
    opt.step()
    lp.bump_ocp_fp8_weight_generation(wrapper)
    lp.refresh_ocp_fp8_weight_scales(wrapper)
    ref_post = lp.OrreryFP8Linear.from_linear(
        nn.Linear(32, 48, bias=True, dtype=torch.bfloat16), recipe=recipe, cache_weight_scales=False
    )
    ref_post.load_state_dict(mod.state_dict())
    with torch.no_grad():
        assert torch.equal(compiled(x), ref_post(x))

    # 5. Materializing a meta OrreryFP8Linear via .to_empty() succeeds without meta-copy errors.
    meta_mod = lp.OrreryFP8Linear(32, 48, bias=False, recipe=recipe, cache_weight_scales=True, device="meta")
    real_mod = meta_mod.to_empty(device="cpu")
    with torch.no_grad():
        real_mod.weight.normal_(0.0, 0.02)
    lp.refresh_ocp_fp8_weight_scales(real_mod)
    assert real_mod._fp8_sw_buf.device.type == "cpu" and real_mod._fp8_sw_buf.dtype == torch.float32
    assert torch.isfinite(real_mod._fp8_sw_buf).all()
