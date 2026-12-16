"""Comprehensive unit, numerical parity, left-padding, CUDA-Graph, and quantization tests for
Orrery fast inference (`orrery/low_precision.py` + `orrery/modeling_orrery.py` inference hooks).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orrery.configuration_orrery import OrreryConfig  # noqa: E402
from orrery.modeling_orrery import (  # noqa: E402
    OrreryForCausalLM,
    RMSNorm,
    RotaryEmbedding,
    set_attention_backend,
)

CUDA = torch.cuda.is_available()
needs_cuda = pytest.mark.skipif(not CUDA, reason="CUDA GPU required")


def _small_gqa_cfg(**overrides) -> OrreryConfig:
    base = dict(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_prelude_layers=0,
        num_trunk_layers=3,
        num_coda_layers=0,
        num_recursions=1,
        max_recursions=1,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=32,
        trunk_layer_types=["gqa", "gqa", "gqa"],
        use_engram=False,
        use_loop_cond=False,
        num_experts=1,
        attn_value_residual=True,
        max_position_embeddings=256,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        logit_softcap=0.0,
    )
    base.update(overrides)
    return OrreryConfig(**base)


# --------------------------------------------------------------------------------------
# 1. CPU & General Inference Contract Tests
# --------------------------------------------------------------------------------------
def test_rotary_typed_cache_keeps_fp32_guards_and_invalidates_on_theta():
    rope = RotaryEmbedding(head_dim=32, max_position_embeddings=64, theta=10000.0)
    with torch.inference_mode():
        c1, s1 = rope(None, dtype=torch.bfloat16, past_len=0, seq_len=16, device=torch.device("cpu"))
        c2, s2 = rope(None, dtype=torch.bfloat16, past_len=4, seq_len=8, device=torch.device("cpu"))
    assert rope._cos_cache.dtype == torch.float32
    assert rope._sin_cache.dtype == torch.float32
    assert c1.dtype == torch.bfloat16 and c2.dtype == torch.bfloat16
    assert torch.equal(c1[:, 4:12], c2) and torch.equal(s1[:, 4:12], s2)

    rope.set_theta(500000.0)
    assert rope._typed_cache == {}
    with torch.inference_mode():
        c3, _ = rope(None, dtype=torch.bfloat16, past_len=4, seq_len=8, device=torch.device("cpu"))
    assert not torch.equal(c2, c3)


def test_masked_single_token_decode_matches_full_forward_and_all_pad_is_finite():
    torch.manual_seed(7)
    model = OrreryForCausalLM(_small_gqa_cfg()).eval()
    ids = torch.randint(3, 250, (2, 14))
    mask = torch.ones(2, 14, dtype=torch.long)
    mask[0, :4] = 0  # left-padded row 0
    with torch.inference_mode():
        full = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        pref = model(input_ids=ids[:, :11], attention_mask=mask[:, :11], use_cache=True)
        cache = getattr(pref, "cache", None) or pref.past_key_values
        steps = [pref.logits]
        for t in range(11, 14):
            o = model(input_ids=ids[:, t : t + 1], attention_mask=mask[:, : t + 1], past_key_values=cache, use_cache=True)
            cache = getattr(o, "cache", None) or o.past_key_values
            steps.append(o.logits)
        inc = torch.cat(steps, dim=1)
    torch.testing.assert_close(inc[:, 4:], full[:, 4:], atol=1e-4, rtol=1e-4)

    # All-pad row guard must stay finite (no NaN from all-False SDPA mask)
    zero_mask = torch.zeros(1, 5, dtype=torch.long)
    with torch.inference_mode():
        p0 = model(input_ids=ids[:1, :4], attention_mask=zero_mask[:, :4], use_cache=True)
        c0 = getattr(p0, "cache", None) or p0.past_key_values
        o0 = model(input_ids=ids[:1, 4:5], attention_mask=zero_mask, past_key_values=c0, use_cache=True)
    assert torch.isfinite(o0.logits).all()


def test_enable_fast_inference_rejects_cpu_cleanly():
    model = OrreryForCausalLM(_small_gqa_cfg()).eval()
    with pytest.raises(ValueError, match="CUDA"):
        model.enable_fast_inference()


# --------------------------------------------------------------------------------------
# 2. CUDA Triton Kernel Parity Tests
# --------------------------------------------------------------------------------------
@needs_cuda
def test_triton_elementwise_kernels_match_pytorch_exact():
    from orrery.low_precision import triton_residual_rmsnorm, triton_rmsnorm, triton_swiglu

    torch.manual_seed(0)
    dev = torch.device("cuda")
    D, I = 2048, 5632
    x = torch.randn(4, 17, D, device=dev, dtype=torch.bfloat16)
    r = torch.randn(4, 17, D, device=dev, dtype=torch.bfloat16)
    norm = RMSNorm(D, eps=1e-6).to(dev, torch.bfloat16)

    y_ref = norm(x)
    y_tri = triton_rmsnorm(x, norm.weight, norm.eps)
    assert (y_ref.float() - y_tri.float()).abs().max().item() <= 2e-2

    h_ref = x + r
    yr_ref = norm(h_ref)
    h_tri, yr_tri = triton_residual_rmsnorm(x, r, norm.weight, norm.eps)
    assert torch.equal(h_ref, h_tri)
    assert (yr_ref.float() - yr_tri.float()).abs().max().item() <= 2e-2

    gu = torch.randn(4, 17, 2 * I, device=dev, dtype=torch.bfloat16)
    g, u = gu.chunk(2, dim=-1)
    sw_ref = F.silu(g) * u
    sw_tri = triton_swiglu(gu)
    assert (sw_ref.float() - sw_tri.float()).abs().max().item() <= 2e-2


@needs_cuda
@pytest.mark.parametrize("M", [1, 4, 8, 16])
def test_triton_bf16_splitk_linear_matches_cublas(M):
    from orrery.low_precision import triton_bf16_splitk_linear

    torch.manual_seed(11 + M)
    dev = torch.device("cuda")
    K, N = 2048, 3072
    x = torch.randn(M, K, device=dev, dtype=torch.bfloat16) * 0.1
    w = torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.1
    ref = F.linear(x, w)
    part = torch.empty((4, M, N), device=dev, dtype=torch.float32)
    out = torch.empty((M, N), device=dev, dtype=torch.bfloat16)
    bn, bk, nw = (64, 128, 8) if M == 1 else (32, 64, 4)
    got = triton_bf16_splitk_linear(x, w, part, out, block_n=bn, block_k=bk, split_k=4, num_warps=nw)
    rel = float((got.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6))
    assert rel < 1e-2, f"M={M} rel_err={rel}"


@needs_cuda
def test_quantized_linear_modules_decode_and_prefill_accuracy():
    from orrery.low_precision import (
        OrreryFP8Linear,
        OrreryInt4Linear,
        OrreryMXFP8Linear,
        OrreryNVFP4Linear,
    )

    torch.manual_seed(21)
    dev = torch.device("cuda")
    lin = nn.Linear(512, 256, bias=False, device=dev, dtype=torch.bfloat16)
    nn.init.normal_(lin.weight, std=0.05)

    for name, mod, tol in [
        ("fp8_tw", OrreryFP8Linear.from_linear(lin), 0.04),
        ("mxfp8", OrreryMXFP8Linear.from_linear(lin), 0.05),
        ("int4", OrreryInt4Linear.from_linear(lin, group_size=128, inner_k_tiles=2), 0.12),
        ("nvfp4", OrreryNVFP4Linear.from_linear(lin, decode_w4a16=True), 0.12),
        ("nvfp4_w4a4", OrreryNVFP4Linear.from_linear(lin, decode_w4a16=False), 0.16),
    ]:
        for M in (1, 4, 16, 128):
            x = torch.randn(M, 512, device=dev, dtype=torch.bfloat16) * 0.5
            with torch.inference_mode():
                ref = lin(x).float()
                got = mod(x).float()
            assert torch.isfinite(got).all(), f"{name} M={M} non-finite"
            rel = float((got - ref).norm() / ref.norm().clamp_min(1e-6))
            eff_tol = 0.16 if (name == "nvfp4" and M >= 2) else tol
            assert rel < eff_tol, f"{name} M={M} rel_err={rel:.4f} >= {eff_tol}"


@needs_cuda
def test_quantized_large_n_direct_store_and_int4_triton_dequant():
    from orrery.low_precision import OrreryInt4Linear, OrreryMXFP8Linear, OrreryNVFP4Linear

    torch.manual_seed(33)
    dev = torch.device("cuda")
    # Exercises SPLIT_K=1 direct BF16 store path (out_features >= 16384)
    lin = nn.Linear(256, 16384, bias=False, device=dev, dtype=torch.bfloat16)
    nn.init.normal_(lin.weight, std=0.04)
    x1 = torch.randn(1, 256, device=dev, dtype=torch.bfloat16) * 0.5
    x4 = torch.randn(4, 256, device=dev, dtype=torch.bfloat16) * 0.5

    mx = OrreryMXFP8Linear.from_linear(lin)
    assert mx._split_k == 1
    nv = OrreryNVFP4Linear.from_linear(lin, decode_w4a16=True)
    assert nv._split_k == 1
    i4 = OrreryInt4Linear.from_linear(lin, group_size=128, inner_k_tiles=2)

    with torch.inference_mode():
        ref1 = lin(x1).float()
        ref4 = lin(x4).float()
        assert float((mx(x1).float() - ref1).norm() / ref1.norm()) < 0.05
        assert float((mx(x4).float() - ref4).norm() / ref4.norm()) < 0.05
        assert float((nv(x1).float() - ref1).norm() / ref1.norm()) < 0.12
        assert float((nv(x4).float() - ref4).norm() / ref4.norm()) < 0.16

        # Verify fused Triton INT4 dequant matches eager reference formula
        w_triton = i4._dequant_bf16().float()
        hi = (i4.w_raw_u8 >> 4).float()
        lo = (i4.w_raw_u8 & 0xF).float()
        q = torch.stack((hi, lo), dim=-1).view(16384, 2, 128)
        w_ref = ((q - 8.0) * i4.w_scale.float().unsqueeze(-1) + i4.w_zero.float().unsqueeze(-1)).to(torch.bfloat16).float().view(16384, 256)
        assert torch.equal(w_triton, w_ref), f"max_diff={(w_triton - w_ref).abs().max().item()}"


# --------------------------------------------------------------------------------------
# 3. CUDA-Graph Fast Engine End-to-End Parity Tests
# --------------------------------------------------------------------------------------
@needs_cuda
@pytest.mark.parametrize("batch_size,left_pad", [(1, False), (4, True), (16, False)])
def test_fast_engine_cuda_graph_matches_eager_generate(batch_size, left_pad):
    torch.manual_seed(101)
    dev = torch.device("cuda")
    cfg = _small_gqa_cfg(hidden_size=256, intermediate_size=512, num_attention_heads=8, num_key_value_heads=2, head_dim=32)
    # Use head_dim=64 for Triton FlashDecoding tensor-core tile compatibility
    cfg = _small_gqa_cfg(hidden_size=512, intermediate_size=1024, num_attention_heads=8, num_key_value_heads=2, head_dim=64)
    model = OrreryForCausalLM(cfg).to(dev, torch.bfloat16).eval()
    set_attention_backend(model, "cudnn")

    prompt_len = 24
    ids = torch.randint(3, 250, (batch_size, prompt_len), device=dev, dtype=torch.long)
    mask = None
    if left_pad:
        mask = torch.ones_like(ids)
        for b in range(batch_size):
            pad_n = (b * 3) % 10
            if pad_n > 0:
                ids[b, :pad_n] = 0
                mask[b, :pad_n] = 0

    with torch.inference_mode():
        ref_out = model.generate(
            input_ids=ids,
            attention_mask=mask,
            max_new_tokens=16,
            do_sample=False,
            use_cache=True,
            eos_token_id=None,
            logits_to_keep=1,
        )

    model.enable_fast_inference(max_seq_len=128, use_cuda_graph=True)
    try:
        with torch.inference_mode():
            fast_out = model.generate(
                input_ids=ids,
                attention_mask=mask,
                max_new_tokens=16,
                do_sample=False,
                use_cache=True,
                eos_token_id=None,
            )
    finally:
        model.disable_fast_inference()

    assert fast_out.shape == ref_out.shape
    assert torch.equal(fast_out, ref_out), (
        f"Mismatch B={batch_size} left_pad={left_pad}: "
        f"fast={fast_out[0, prompt_len:].tolist()} vs ref={ref_out[0, prompt_len:].tolist()}"
    )


@needs_cuda
def test_fast_engine_eos_stopping_trims_cleanly():
    torch.manual_seed(202)
    dev = torch.device("cuda")
    cfg = _small_gqa_cfg(hidden_size=512, intermediate_size=1024, num_attention_heads=8, num_key_value_heads=2, head_dim=64)
    model = OrreryForCausalLM(cfg).to(dev, torch.bfloat16).eval()
    ids = torch.randint(3, 250, (1, 16), device=dev, dtype=torch.long)
    with torch.inference_mode():
        full = model.generate(input_ids=ids, max_new_tokens=20, do_sample=False, use_cache=True, eos_token_id=None)
    # Pick the 7th generated token as our EOS id to verify early stopping!
    target_eos = int(full[0, 16 + 6].item())
    with torch.inference_mode():
        ref_eos = model.generate(input_ids=ids, max_new_tokens=20, do_sample=False, use_cache=True, eos_token_id=target_eos)

    model.enable_fast_inference(max_seq_len=128, use_cuda_graph=True)
    try:
        with torch.inference_mode():
            fast_eos = model.generate(input_ids=ids, max_new_tokens=20, do_sample=False, use_cache=True, eos_token_id=target_eos)
    finally:
        model.disable_fast_inference()

    assert torch.equal(fast_eos, ref_eos)


@needs_cuda
def test_decode_step_after_prefill_preserves_kv_slot16_and_small_max_seq_len():
    from orrery.low_precision import OrreryFastInferenceEngine

    torch.manual_seed(303)
    dev = torch.device("cuda")
    cfg = _small_gqa_cfg(hidden_size=512, intermediate_size=1024, num_attention_heads=8, num_key_value_heads=2, head_dim=64)
    model = OrreryForCausalLM(cfg).to(dev, torch.bfloat16).eval()
    set_attention_backend(model, "cudnn")

    # 1. Exact repro of prefill(T=32) -> decode_step() triggering graph capture over live KV cache
    ids = torch.randint(3, 250, (1, 32), device=dev, dtype=torch.long)
    eng_graph = OrreryFastInferenceEngine(model, max_seq_len=64, use_cuda_graph=True)
    eng_eager = OrreryFastInferenceEngine(model, max_seq_len=64, use_cuda_graph=False)

    with torch.inference_mode():
        l0_g, cache_g = eng_graph.prefill(ids, logits_to_keep=1)
        l0_e, cache_e = eng_eager.prefill(ids, logits_to_keep=1)
        snap_k = [kc[:, :, :32, :].clone() for kc in cache_g.k_cache]
        snap_v = [vc[:, :, :32, :].clone() for vc in cache_g.v_cache]
        tok0 = l0_g[:, -1:, :].argmax(dim=-1)
        tok1_g, lg1_g = eng_graph.decode_step(tok0, cache_g, return_logits=True)
        tok1_e, lg1_e = eng_eager.decode_step(tok0, cache_e, return_logits=True)

    for layer_idx, (kc, sk, vc, sv) in enumerate(zip(cache_g.k_cache, snap_k, cache_g.v_cache, snap_v)):
        assert torch.equal(kc[:, :, :32, :], sk), f"Layer {layer_idx} k_cache corrupted during graph capture!"
        assert torch.equal(vc[:, :, :32, :], sv), f"Layer {layer_idx} v_cache corrupted during graph capture!"
    assert torch.equal(tok1_g, tok1_e)
    assert torch.equal(lg1_g, lg1_e), f"Graph vs ungraphed logit diff={(lg1_g - lg1_e).abs().max().item()}"

    # 2. Small max_seq_len <= 16 (must clamp capture slot without OOB write!)
    ids_small = torch.randint(3, 250, (1, 6), device=dev, dtype=torch.long)
    with torch.inference_mode():
        ref_small = model.generate(
            input_ids=ids_small, max_new_tokens=4, do_sample=False, use_cache=True, eos_token_id=None, logits_to_keep=1
        )
    eng_small = OrreryFastInferenceEngine(model, max_seq_len=12, use_cuda_graph=True)
    with torch.inference_mode():
        l_s, cache_s = eng_small.prefill(ids_small, logits_to_keep=1)
        t_cur = l_s[:, -1:, :].argmax(dim=-1)
        gen = [t_cur]
        for _ in range(3):
            t_cur, _ = eng_small.decode_step(t_cur, cache_s)
            gen.append(t_cur.clone())
        got_small = torch.cat([ids_small, *gen], dim=1)
    assert torch.equal(got_small, ref_small)


def test_cli_rejects_low_precision_dtype_on_cpu(tmp_path):
    from orrery import coder_chat, generate_code_eval
    from orrery.low_precision import configure_cuda_inference

    dummy_model = tmp_path / "m"
    dummy_prompts = tmp_path / "p.jsonl"
    dummy_out = tmp_path / "o.jsonl"
    for dt in ("fp8", "mxfp8", "int4", "nvfp4"):
        with pytest.raises(SystemExit) as e1:
            coder_chat.main(["--model", str(dummy_model), "--prompt", "hi", "--device", "cpu", "--dtype", dt])
        assert e1.value.code == 2
        with pytest.raises(SystemExit) as e2:
            generate_code_eval.main([
                "--model", str(dummy_model), "--prompts", str(dummy_prompts),
                "--out", str(dummy_out), "--device", "cpu", "--dtype", dt,
            ])
        assert e2.value.code == 2
        with pytest.raises(ValueError, match="requires --device cuda"):
            configure_cuda_inference(nn.Linear(128, 128), torch.device("cpu"), dt)


@needs_cuda
def test_configure_cuda_inference_no_silent_fallback():
    from orrery.low_precision import (
        OrreryInt4Linear,
        OrreryMXFP8Linear,
        configure_cuda_inference,
        is_fast_engine_eligible,
    )

    torch.manual_seed(404)
    dev = torch.device("cuda")
    cfg = _small_gqa_cfg(hidden_size=256, intermediate_size=512, num_attention_heads=4, num_key_value_heads=2, head_dim=64)

    # Case A: --no-fast-inference with --dtype mxfp8 + --quantize-lm-head MUST still quantize!
    m1 = OrreryForCausalLM(cfg).to(dev, torch.bfloat16).eval()
    res1 = configure_cuda_inference(m1, dev, "mxfp8", quantize_lm_head=True, use_fast_inference=False)
    assert res1["fast_inference"] is False
    assert getattr(m1, "_fast_inference_engine", None) is None
    assert res1["quant"]["converted_layers"] > 0
    assert isinstance(m1.lm_head, OrreryMXFP8Linear)
    ids = torch.randint(3, 250, (1, 12), device=dev, dtype=torch.long)
    with torch.inference_mode():
        out1 = m1.generate(input_ids=ids, max_new_tokens=4, do_sample=False, use_cache=True, eos_token_id=None)
    assert out1.shape == (1, 16)

    # Case B: Ineligible architecture (num_recursions=2) with --dtype int4 MUST still quantize!
    cfg_inelig = _small_gqa_cfg(
        hidden_size=256, intermediate_size=512, num_attention_heads=4, num_key_value_heads=2, head_dim=64, num_recursions=2
    )
    m2 = OrreryForCausalLM(cfg_inelig).to(dev, torch.bfloat16).eval()
    assert not is_fast_engine_eligible(m2)
    res2 = configure_cuda_inference(m2, dev, "int4", quantize_lm_head=False, use_fast_inference=True)
    assert res2["fast_inference"] is False
    assert getattr(m2, "_fast_inference_engine", None) is None
    assert res2["quant"]["converted_layers"] > 0
    assert any(isinstance(mod, OrreryInt4Linear) for mod in m2.modules())
    with torch.inference_mode():
        out2 = m2.generate(input_ids=ids, max_new_tokens=4, do_sample=False, use_cache=True, eos_token_id=None)
    assert out2.shape == (1, 16)

    # Case C: Unquantizable dims (hidden_size=64, intermediate_size=64 — none % 128 == 0) MUST raise rather than silently drop!
    cfg_tiny = _small_gqa_cfg(hidden_size=64, intermediate_size=64, num_attention_heads=2, num_key_value_heads=2, head_dim=32)
    m3 = OrreryForCausalLM(cfg_tiny).to(dev, torch.bfloat16).eval()
    with pytest.raises(RuntimeError, match="quantized 0 layers"):
        configure_cuda_inference(m3, dev, "mxfp8", use_fast_inference=False)
