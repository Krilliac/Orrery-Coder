"""Unit, numerical parity, NaN-regression, HIP-Graph, and RDNA4 low-precision tests for
Orrery-Coder AMD ROCm (gfx1200) fast inference (`orrery/low_precision.py` + CLI hooks).
"""
from __future__ import annotations

import sys
from pathlib import Path

try:
    import pytest
except ImportError:  # pragma: no cover - Node1 venv may omit pytest
    class _MiniPytestMark:
        @staticmethod
        def skipif(cond, reason=""):
            def _dec(fn):
                fn._skip = bool(cond)
                fn._skip_reason = reason
                return fn
            return _dec

        @staticmethod
        def parametrize(argnames, argvalues):
            names = [a.strip() for a in argnames.split(",")]
            def _dec(fn):
                prev = getattr(fn, "_params", [])
                prev.append((names, list(argvalues)))
                fn._params = prev
                return fn
            return _dec

    class _MiniRaises:
        def __init__(self, exc_type, match=None):
            self.exc_type = exc_type
            self.match = match
            self.value = None
        def __enter__(self):
            return self
        def __exit__(self, et, ev, tb):
            if et is None:
                raise AssertionError(f"Expected {self.exc_type}, none raised")
            if not issubclass(et, self.exc_type):
                return False
            self.value = ev
            if self.match and self.match not in str(ev):
                raise AssertionError(f"Expected match {self.match!r} in {str(ev)!r}")
            return True

    class _MiniPytest:
        mark = _MiniPytestMark()
        @staticmethod
        def raises(exc_type, match=None):
            return _MiniRaises(exc_type, match=match)

    pytest = _MiniPytest()  # type: ignore
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orrery.configuration_orrery import OrreryConfig  # noqa: E402
from orrery.modeling_orrery import OrreryForCausalLM  # noqa: E402

CUDA = torch.cuda.is_available()
IS_ROCM = getattr(torch.version, "hip", None) is not None
needs_gpu = pytest.mark.skipif(not CUDA, reason="ROCm/CUDA GPU required")
needs_rocm = pytest.mark.skipif(not (CUDA and IS_ROCM), reason="ROCm GPU required")


def _small_gqa_cfg(**overrides) -> OrreryConfig:
    base = dict(
        vocab_size=256,
        hidden_size=512,
        intermediate_size=1024,
        num_prelude_layers=0,
        num_trunk_layers=3,
        num_coda_layers=0,
        num_recursions=1,
        max_recursions=1,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=64,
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


def test_pure_quantize_int4_and_nvfp4_helpers_on_cpu():
    from orrery.low_precision import _quantize_int4_affine_pure, _quantize_nvfp4_pure

    torch.manual_seed(7)
    w = torch.randn(64, 256, dtype=torch.bfloat16) * 0.05
    q, s, z = _quantize_int4_affine_pure(w, group_size=128)
    assert q.shape == (64, 256) and q.min().item() >= 0 and q.max().item() <= 15
    w_hat = ((q.view(64, 2, 128).float() - 8.0) * s.float().unsqueeze(-1) + z.float().unsqueeze(-1)).view(64, 256)
    rel = float((w_hat - w.float()).norm() / w.float().norm().clamp_min(1e-6))
    assert rel < 0.12, f"INT4 pure quant rel_err={rel}"

    w_u8, bs, gs = _quantize_nvfp4_pure(w)
    assert w_u8.shape == (64, 128) and w_u8.dtype == torch.uint8
    assert bs.shape == (64, 16) and bs.dtype == torch.float8_e4m3fn
    assert gs.ndim == 0 and torch.isfinite(gs).item()


@needs_gpu
def test_flash_decode_resists_nan_poisoned_mid_o_on_short_prompts():
    """Regression test: empty split-K blocks must never propagate NaN * 0.0 from mid_o."""
    from orrery.low_precision import OrreryFastInferenceEngine

    torch.manual_seed(42)
    dev = torch.device("cuda")
    model = OrreryForCausalLM(_small_gqa_cfg()).to(dev, torch.bfloat16).eval()
    # Short prompt L=20 < BLOCK_N=64 forces empty splits in Stage 1!
    ids = torch.randint(3, 250, (1, 20), device=dev, dtype=torch.long)

    with torch.inference_mode():
        ref = model.generate(input_ids=ids, max_new_tokens=12, do_sample=False, use_cache=True, eos_token_id=None, logits_to_keep=1)

    eng = OrreryFastInferenceEngine(model, max_seq_len=128, use_cuda_graph=False, num_splits=8)
    with torch.inference_mode():
        l0, cache = eng.prefill(ids, logits_to_keep=1)
        assert cache.mid_o is not None
        cache.mid_o.fill_(float("nan"))  # Explicitly poison uninitialized VRAM!
        tok = l0[:, -1:, :].argmax(dim=-1)
        gen = [tok]
        for _ in range(11):
            tok, logits = eng.decode_step(tok, cache, return_logits=True)
            assert torch.isfinite(logits).all(), "NaN leaked from poisoned mid_o!"
            gen.append(tok.clone())
        got = torch.cat([ids, *gen], dim=1)
    assert torch.equal(got, ref), f"Mismatch: got={got[0, 20:].tolist()} vs ref={ref[0, 20:].tolist()}"


@needs_gpu
def test_hip_graph_multibatch_and_empty_cache_preserves_exact_parity():
    """Regression test: capturing B=1,4,8 graphs + empty_cache() + replaying B=1 on L=24/L=96 stays finite & exact."""
    from orrery.low_precision import OrreryFastInferenceEngine

    torch.manual_seed(99)
    dev = torch.device("cuda")
    model = OrreryForCausalLM(_small_gqa_cfg()).to(dev, torch.bfloat16).eval()
    eng = OrreryFastInferenceEngine(model, max_seq_len=160, use_cuda_graph=True)

    ids_short = torch.randint(3, 250, (1, 24), device=dev, dtype=torch.long)
    ids_med = torch.randint(3, 250, (1, 96), device=dev, dtype=torch.long)

    with torch.inference_mode():
        ref_short = model.generate(input_ids=ids_short, max_new_tokens=12, do_sample=False, use_cache=True, eos_token_id=None, logits_to_keep=1)
        ref_med = model.generate(input_ids=ids_med, max_new_tokens=12, do_sample=False, use_cache=True, eos_token_id=None, logits_to_keep=1)

        # Capture multiple batch graphs, then call empty_cache(), then replay B=1!
        for B in (1, 4, 8):
            xb = torch.randint(3, 250, (B, 64), device=dev, dtype=torch.long)
            fids, _, _ = eng.generate_tokens(xb, max_new_tokens=8)
            assert fids.shape == (B, 72)

        torch.cuda.empty_cache()

        l_s, _ = eng.prefill(ids_short, logits_to_keep=1)
        assert torch.isfinite(l_s).all()
        got_short, _, _ = eng.generate_tokens(ids_short, max_new_tokens=12)
        got_med, _, _ = eng.generate_tokens(ids_med, max_new_tokens=12)

    assert torch.equal(got_short, ref_short), f"Short mismatch: {got_short[0, 24:].tolist()} vs {ref_short[0, 24:].tolist()}"
    assert torch.equal(got_med, ref_med), f"Med mismatch: {got_med[0, 96:].tolist()} vs {ref_med[0, 96:].tolist()}"


@needs_gpu
@pytest.mark.parametrize("K,N,bias", [(256, 256, False), (512, 1024, True), (256, 16384, False)])
def test_int4_w4a16_all_m_regimes_match_dequant_exact(K, N, bias):
    from orrery.low_precision import OrreryInt4Linear

    torch.manual_seed(123 + N)
    dev = torch.device("cuda")
    lin = nn.Linear(K, N, bias=bias, device=dev, dtype=torch.bfloat16)
    nn.init.normal_(lin.weight, std=0.04)
    if bias:
        nn.init.normal_(lin.bias, std=0.02)

    i4 = OrreryInt4Linear.from_linear(lin, group_size=128)
    with torch.inference_mode():
        w_deq = i4._dequant_bf16()
        assert w_deq.shape == (N, K) and w_deq.dtype == torch.bfloat16
        for M in (1, 2, 3, 4, 5, 8, 16, 64):
            x = torch.randn(M, K, device=dev, dtype=torch.bfloat16) * 0.5
            got = i4(x).float()
            ref_deq = F.linear(x, w_deq, i4.bias).float()
            ref_bf16 = lin(x).float()
            assert torch.isfinite(got).all()
            rel_deq = float((got - ref_deq).norm() / ref_deq.norm().clamp_min(1e-6))
            rel_bf16 = float((got - ref_bf16).norm() / ref_bf16.norm().clamp_min(1e-6))
            assert rel_deq < 1.5e-2, f"INT4 M={M} (K={K},N={N}) kernel vs dequant rel_err={rel_deq:.5f}"
            assert rel_bf16 < 0.12, f"INT4 M={M} (K={K},N={N}) vs BF16 rel_err={rel_bf16:.5f}"
        # Verify lazy w_raw_u8 / w_scale / w_zero views reconstruct exact same dequantized weights!
        w_u8 = i4.w_raw_u8
        ws = i4.w_scale
        wz = i4.w_zero
        assert w_u8.shape == (N, K // 2) and ws.shape == (N, K // 128) and wz.shape == (N, K // 128)
        q_even = (w_u8 >> 4).to(torch.int32)
        q_odd = (w_u8 & 0xF).to(torch.int32)
        q_rec = torch.stack([q_even, q_odd], dim=-1).reshape(N, K // 128, 128)
        w_rec = ((q_rec.float() - 8.0) * ws.float().unsqueeze(-1) + wz.float().unsqueeze(-1)).reshape(N, K).to(torch.bfloat16)
        assert float((w_rec.float() - w_deq.float()).abs().max()) < 1e-2


@needs_gpu
def test_fused_fp8_norm_swiglu_and_onepass_quant_exact_parity():
    """Fused RMSNorm/ResidualRMSNorm/SwiGLU -> FP8 kernels must match unfused Triton ops bit-for-bit."""
    from orrery.low_precision import (
        OrreryFP8Linear,
        triton_bf16_to_fp8_tw,
        triton_residual_rmsnorm,
        triton_residual_rmsnorm_fp8,
        triton_rmsnorm,
        triton_rmsnorm_fp8,
        triton_swiglu,
        triton_swiglu_fp8,
    )

    torch.manual_seed(314)
    dev = torch.device("cuda")
    D, I = 2048, 5632
    x = torch.randn(1, 1, D, device=dev, dtype=torch.bfloat16)
    r = torch.randn(1, 1, D, device=dev, dtype=torch.bfloat16)
    w = torch.randn(D, device=dev, dtype=torch.bfloat16).abs() + 0.5
    gu = torch.randn(1, 1, 2 * I, device=dev, dtype=torch.bfloat16)

    with torch.inference_mode():
        # 1. RMSNorm + FP8
        y_ref = triton_rmsnorm(x, w, 1e-6)
        yq_ref, s_ref = triton_bf16_to_fp8_tw(y_ref.reshape(1, D))
        yq_got, s_got = triton_rmsnorm_fp8(x, w, 1e-6)
        assert torch.equal(yq_got.view(torch.uint8), yq_ref.view(torch.uint8))
        assert float((s_got - s_ref).abs()) == 0.0

        # 2. Residual + RMSNorm + FP8 (including in-place h_out=h aliasing)
        h_ref, ry_ref = triton_residual_rmsnorm(x.clone(), r, w, 1e-6)
        ryq_ref, rs_ref = triton_bf16_to_fp8_tw(ry_ref.reshape(1, D))
        h_in = x.clone()
        h_got, ryq_got, rs_got = triton_residual_rmsnorm_fp8(h_in, r, w, 1e-6, h_out=h_in)
        assert torch.equal(h_got, h_ref)
        assert torch.equal(ryq_got.view(torch.uint8), ryq_ref.view(torch.uint8))
        assert float((rs_got - rs_ref).abs()) == 0.0

        # 3. SwiGLU + FP8
        sg_ref = triton_swiglu(gu)
        sgq_ref, sgs_ref = triton_bf16_to_fp8_tw(sg_ref.reshape(1, I))
        sgq_got, sgs_got = triton_swiglu_fp8(gu)
        assert torch.equal(sgq_got.view(torch.uint8), sgq_ref.view(torch.uint8))
        assert float((sgs_got - sgs_ref).abs()) == 0.0

        # 4. forward_prequant parity vs forward()
        lin = nn.Linear(D, 1024, bias=True, device=dev, dtype=torch.bfloat16)
        fp8 = OrreryFP8Linear.from_linear(lin)
        out_a = fp8(y_ref).reshape(1, 1024)
        out_b = fp8.forward_prequant(yq_got, s_got)
        assert torch.equal(out_a, out_b)

        # 4b. Bit-exact E4M3FN int32 bitcast W8A16 kernel across all 254 finite bytes (incl. subnormals)
        from orrery.low_precision import _fp8_nk_i32_bitcast_m1_kernel

        w_u8 = torch.randint(0, 256, (64, 256), device=dev, dtype=torch.uint8)
        w_u8 = torch.where((w_u8 == 0x7F) | (w_u8 == 0xFF), torch.zeros_like(w_u8), w_u8)
        w_u8[0, :254] = torch.tensor([b for b in range(256) if b not in (0x7F, 0xFF)], device=dev, dtype=torch.uint8)
        x_bc = torch.randn(1, 256, device=dev, dtype=torch.bfloat16)
        ws_bc = torch.tensor(0.0025, dtype=torch.float32, device=dev)
        ref_bc = (x_bc.float() @ (w_u8.view(torch.float8_e4m3fn).float() * ws_bc).t()).to(torch.bfloat16)
        out_bc = torch.empty((1, 64), device=dev, dtype=torch.bfloat16)
        w_i32 = w_u8.view(torch.int32)
        _fp8_nk_i32_bitcast_m1_kernel[(2,)](
            x_bc, w_i32, ws_bc, out_bc, w_i32.stride(0), N=64, K=256, BLOCK_N=32, BLOCK_K4=64, num_warps=8
        )
        rel_bc = float((out_bc.float() - ref_bc.float()).norm() / ref_bc.float().norm().clamp_min(1e-6))
        assert rel_bc < 1e-3, f"FP8 bitcast subnormal/normal rel_err={rel_bc}"

        # 5. Fused FlashDecode Stage-2 + FP8 quant (with NaN-poisoned empty splits!)
        import triton
        from orrery.low_precision import _gqa_flash_decode_stage2_fp8_kernel, _gqa_flash_decode_stage2_kernel

        H_Q, HEAD_DIM, NUM_SPLITS = 16, 128, 8
        mid_o = torch.randn(1, H_Q, NUM_SPLITS, HEAD_DIM, device=dev, dtype=torch.float32) * 0.5
        mid_lse = torch.randn(1, H_Q, NUM_SPLITS, device=dev, dtype=torch.float32)
        # Poison empty splits 5..7 with NaN in mid_o and -inf in mid_lse!
        mid_o[:, :, 5:, :] = float("nan")
        mid_lse[:, :, 5:] = -float("inf")
        attn_ref = torch.empty((1, H_Q, HEAD_DIM), device=dev, dtype=torch.bfloat16)
        _gqa_flash_decode_stage2_kernel[(H_Q,)](
            mid_o, mid_lse, attn_ref,
            mid_o.stride(0), mid_o.stride(1), mid_o.stride(2),
            mid_lse.stride(0), mid_lse.stride(1),
            attn_ref.stride(0), attn_ref.stride(1),
            H_Q=H_Q, HEAD_DIM=HEAD_DIM, NUM_SPLITS=NUM_SPLITS, num_warps=4,
        )
        fq_ref, fs_ref = triton_bf16_to_fp8_tw(attn_ref.reshape(1, H_Q * HEAD_DIM))
        fq_got = torch.empty((1, H_Q * HEAD_DIM), device=dev, dtype=torch.float8_e4m3fn)
        fs_got = torch.empty((), device=dev, dtype=torch.float32)
        _gqa_flash_decode_stage2_fp8_kernel[(1,)](
            mid_o, mid_lse, fq_got, fs_got,
            mid_o.stride(1), mid_o.stride(2), mid_lse.stride(1),
            H_Q=H_Q, H_Q_PAD=triton.next_power_of_2(H_Q), HEAD_DIM=HEAD_DIM, NUM_SPLITS=NUM_SPLITS, num_warps=8,
        )
        assert torch.isfinite(fs_got).all()
        rel_s = float((fs_got - fs_ref).abs() / fs_ref.abs().clamp_min(1e-8))
        assert rel_s < 1e-4, f"Stage2 FP8 scale mismatch: got={float(fs_got)} ref={float(fs_ref)}"
        # Dequantized FP8 outputs match closely (tiny 1-ULP fp32 add order vs tl.sum)
        dq_got = fq_got.float() * fs_got
        dq_ref = fq_ref.float() * fs_ref
        rel_o = float((dq_got - dq_ref).norm() / dq_ref.norm().clamp_min(1e-6))
        assert rel_o < 5e-3, f"Stage2 FP8 output mismatch rel={rel_o}"


@needs_rocm
def test_round4_fused_swiglu_down_and_splitk_residual_rmsnorm_exact(tmp_path):
    """Verify BF16 fused SwiGLU+down, FP8 forward_w8a16_into, INT4 Split-K Reduce+ResidualRMSNorm (M=1,4),
    and TunableOp mixed-e5m2 filter."""
    import triton
    from orrery.low_precision import (
        OrreryFP8Linear,
        OrreryInt4Linear,
        _bf16_swiglu_down_m1_kernel,
        load_rocm_tunableop_csv,
        triton_bf16_splitk_linear,
        triton_residual_rmsnorm,
        triton_splitk_reduce_residual_rmsnorm,
        triton_swiglu,
    )

    torch.manual_seed(2026)
    dev = torch.device("cuda")
    I, D = 5632, 2048
    gu = torch.randn(1, 1, 2 * I, device=dev, dtype=torch.bfloat16) * 0.5
    h = torch.randn(1, 1, D, device=dev, dtype=torch.bfloat16) * 0.5
    nw = torch.randn(D, device=dev, dtype=torch.bfloat16).abs() + 0.5
    lin = nn.Linear(I, D, bias=False, device=dev, dtype=torch.bfloat16)
    nn.init.normal_(lin.weight, std=0.03)

    with torch.inference_mode():
        sw = triton_swiglu(gu)

        # 1. BF16 fused SwiGLU + down
        out_bf16_ref = torch.empty((1, 1, D), device=dev, dtype=torch.bfloat16)
        triton_bf16_splitk_linear(sw, lin.weight, None, out_bf16_ref, block_n=32, block_k=256, split_k=1, num_warps=8)
        out_bf16_got = torch.empty((1, 1, D), device=dev, dtype=torch.bfloat16)
        _bf16_swiglu_down_m1_kernel[(triton.cdiv(D, 32),)](
            gu.reshape(-1), lin.weight, out_bf16_got.reshape(-1), lin.weight.stride(0), N=D, K=I, BLOCK_N=32, BLOCK_K=256, num_warps=8
        )
        assert torch.equal(out_bf16_got, out_bf16_ref), "BF16 fused SwiGLU+down must match bit-for-bit!"

        # 2. FP8 zero-alloc forward_w8a16_into parity
        fp8 = OrreryFP8Linear.from_linear(lin)
        out_fp8_ref = fp8(sw)
        out_fp8_got = torch.empty((1, 1, D), device=dev, dtype=torch.bfloat16)
        fp8.forward_w8a16_into(sw, out_fp8_got)
        assert torch.equal(out_fp8_got, out_fp8_ref), "FP8 forward_w8a16_into must match bit-for-bit!"

        # 3. INT4 Split-K + fused Reduce + ResidualRMSNorm (both M=1 and M=4!)
        i4 = OrreryInt4Linear.from_linear(lin, group_size=128)
        for B in (1, 4):
            xb = torch.randn(B, 1, I, device=dev, dtype=torch.bfloat16) * 0.5
            hb = torch.randn(B, 1, D, device=dev, dtype=torch.bfloat16) * 0.5
            r_ref = i4(xb)
            h_ref, y_ref = triton_residual_rmsnorm(hb.clone(), r_ref, nw, 1e-6)
            sk = min(i4._m1_sk if B == 1 else i4._sm_sk, I // 128)
            part = torch.empty((sk, B, D), device=dev, dtype=torch.float32)
            i4._rocm_launch_splitk_part(xb.reshape(B, I), part)
            h_in = hb.clone()
            h_got, y_got = triton_splitk_reduce_residual_rmsnorm(part, h_in, nw, 1e-6, h_out=h_in)
            assert torch.equal(h_got, h_ref), f"INT4 fused ResNorm B={B} h mismatch!"
            assert torch.equal(y_got, y_ref), f"INT4 fused ResNorm B={B} y mismatch!"

        # 4. TunableOp CSV loader filters mixed e5m2/e4m3fn entries defensively
        csv_file = tmp_path / "test_mixed.csv"
        csv_file.write_text(
            "Validator,GCN_ARCH_NAME,gfx1200\n"
            "ScaledGemmTunableOp_Float8_e5m2_Float8_e4m3fn_BFloat16_TN,tn_2048_16_2048,Default,0.1\n",
            encoding="utf-8",
        )
        load_rocm_tunableop_csv(csv_file)
        if hasattr(torch.cuda, "tunable"):
            res = torch.cuda.tunable.get_results()
            assert not any("e5m2" in str(r) and "e4m3fn" in str(r) for r in res)


@needs_gpu
@pytest.mark.parametrize("K,N,bias", [(256, 512, False), (512, 1024, True), (256, 16384, False)])
def test_fp8_w8a16_and_scaled_mm_accuracy(K, N, bias):
    from orrery.low_precision import OrreryFP8Linear

    torch.manual_seed(77 + N)
    dev = torch.device("cuda")
    lin = nn.Linear(K, N, bias=bias, device=dev, dtype=torch.bfloat16)
    nn.init.normal_(lin.weight, std=0.04)
    if bias:
        nn.init.normal_(lin.bias, std=0.02)

    fp8 = OrreryFP8Linear.from_linear(lin)
    with torch.inference_mode():
        for M in (1, 4, 16, 64):
            x = torch.randn(M, K, device=dev, dtype=torch.bfloat16) * 0.5
            got = fp8(x).float()
            ref = lin(x).float()
            assert torch.isfinite(got).all()
            rel = float((got - ref).norm() / ref.norm().clamp_min(1e-6))
            assert rel < 0.04, f"FP8 M={M} (K={K},N={N}) rel_err={rel:.5f}"


@needs_rocm
def test_rocm_quantized_fast_engine_e2e_fp8_and_int4():
    """Verify full OrreryForCausalLM fast engine with HIP Graphs works end-to-end in FP8 & INT4 on ROCm."""
    dev = torch.device("cuda")
    cfg = _small_gqa_cfg()
    ids = torch.randint(3, 250, (2, 32), device=dev, dtype=torch.long)

    for mode in ("fp8_tw", "int4", "mxfp8", "nvfp4"):
        for q_lm in (True, False):
            torch.manual_seed(55)
            model = OrreryForCausalLM(cfg).to(dev, torch.bfloat16).eval()
            res = model.enable_fast_inference(dtype=mode, max_seq_len=128, use_cuda_graph=True, quantize_lm_head=q_lm)
            assert res["enabled"] is True
            assert res["quant"]["converted_layers"] > 0
            with torch.inference_mode():
                # Test B=1 (exercises fused FP8 norm/swiglu & M=1 INT4!) AND B=2 (exercises M=2..4!)
                out1 = model.generate(input_ids=ids[:1], max_new_tokens=8, do_sample=False, use_cache=True, eos_token_id=None)
                out2 = model.generate(input_ids=ids, max_new_tokens=8, do_sample=False, use_cache=True, eos_token_id=None)
            assert out1.shape == (1, 40) and out2.shape == (2, 40)
            model.disable_fast_inference()


@needs_rocm
def test_rocm_fp8_wide_head_dim_and_mixed_o_proj_parity():
    """Regression test (#61): wide head_dim (`H_Q * D != hidden_size`) FP8 fast engine must not
    write out-of-bounds into `normed_fp8`, and mixed INT4 `o_proj` + FP8 `gate_up_proj` must not trip."""
    from orrery.low_precision import OrreryFP8Linear, OrreryInt4Linear

    dev = torch.device("cuda")
    # Valid config where H_Q * D = 8 * 128 = 1024 != hidden_size = 512!
    cfg = _small_gqa_cfg(hidden_size=512, num_attention_heads=8, num_key_value_heads=2, head_dim=128)
    ids = torch.randint(3, 250, (1, 24), device=dev, dtype=torch.long)

    torch.manual_seed(61)
    model_ref = OrreryForCausalLM(cfg).to(dev, torch.bfloat16).eval()
    with torch.inference_mode():
        ref_logits = model_ref(input_ids=ids, use_cache=False).logits[:, -1, :].float()

    for mode in ("fp8_tw", "int4"):
        torch.manual_seed(61)
        model = OrreryForCausalLM(cfg).to(dev, torch.bfloat16).eval()
        res = model.enable_fast_inference(dtype=mode, max_seq_len=128, use_cuda_graph=True, quantize_lm_head=True)
        assert res["enabled"] is True
        with torch.inference_mode():
            eng = model._fast_inference_engine
            l0, cache = eng.prefill(ids, logits_to_keep=1)
            assert torch.isfinite(l0).all()
            rel = float((l0[:, -1, :].float() - ref_logits).norm() / ref_logits.norm().clamp_min(1e-6))
            assert rel < (0.20 if mode == "fp8_tw" else 0.35), f"wide head_dim {mode} prefill rel={rel}"
            tok0 = l0[:, -1:, :].argmax(dim=-1)
            tok, dec_l1 = eng.decode_step(tok0, cache, return_logits=True)
            dec_l1 = dec_l1.clone()
            assert torch.isfinite(dec_l1).all(), f"wide head_dim {mode} decode step 1 non-finite"
            for _ in range(7):
                tok, dec_l = eng.decode_step(tok, cache, return_logits=True)
                assert torch.isfinite(dec_l).all(), f"wide head_dim {mode} decode non-finite"
            # Verify fused HIP-Graph decode step 1 matches quantized prefill on [ids, tok0] (proves zero OOB in attn_out_fp8!)
            l1_ref, _ = eng.prefill(torch.cat([ids, tok0], dim=1), logits_to_keep=1)
            rel_dp = float((dec_l1[:, -1, :].float() - l1_ref[:, -1, :].float()).norm() / l1_ref[:, -1, :].float().norm().clamp_min(1e-6))
            assert rel_dp < (0.12 if mode == "fp8_tw" else 0.12), f"wide head_dim {mode} decode vs prefill rel={rel_dp}"
        model.disable_fast_inference()

    # Mixed layer test: INT4 o_proj followed by FP8 gate_up_proj must cleanly disable o_fused_norm
    torch.manual_seed(62)
    model_mix = OrreryForCausalLM(cfg).to(dev, torch.bfloat16).eval()
    model_mix.enable_fast_inference(dtype="fp8_tw", max_seq_len=128, use_cuda_graph=False, quantize_lm_head=False)
    # Replace layer 0 o_proj with OrreryInt4Linear while gate_up_proj remains OrreryFP8Linear
    blk0 = model_mix.model.trunk[0]
    w_o = blk0.mixer.o_proj.w_q.float() * blk0.mixer.o_proj.w_scale
    lin_o = nn.Linear(w_o.shape[1], w_o.shape[0], bias=False, device=dev, dtype=torch.bfloat16)
    lin_o.weight.data.copy_(w_o.to(torch.bfloat16))
    blk0.mixer.o_proj = OrreryInt4Linear.from_linear(lin_o, group_size=128)
    assert isinstance(blk0.ffn.ffn.gate_up_proj, OrreryFP8Linear)
    model_mix._fast_inference_engine._refresh_layer_refs()
    with torch.inference_mode():
        out_mix = model_mix.generate(input_ids=ids, max_new_tokens=6, do_sample=False, use_cache=True, eos_token_id=None)
    assert out_mix.shape == (1, 30)
    model_mix.disable_fast_inference()


if __name__ == "__main__":
    if hasattr(pytest, "main"):
        raise SystemExit(pytest.main(["-v", __file__, str(Path(__file__).resolve().parent / "nv_gen_tests.py")]))
    import inspect, itertools, tempfile

    def _run_module_tests(mod_globals: dict, label: str) -> tuple[int, int]:
        passed = 0
        skipped = 0
        for name, fn in list(mod_globals.items()):
            if not (name.startswith("test_") and callable(fn)):
                continue
            if getattr(fn, "_skip", False):
                skipped += 1
                print(f"[SKIP] {label}::{name} ({getattr(fn, '_skip_reason', '')})", flush=True)
                continue
            param_specs = getattr(fn, "_params", [])
            if not param_specs:
                cases = [{}]
            else:
                all_lists = []
                for names, vals in param_specs:
                    if len(names) == 1:
                        all_lists.append([{names[0]: v} for v in vals])
                    else:
                        all_lists.append([dict(zip(names, v)) for v in vals])
                cases = []
                for combo in itertools.product(*all_lists):
                    merged = {}
                    for d in combo:
                        merged.update(d)
                    cases.append(merged)
            sig = inspect.signature(fn)
            for idx, kw in enumerate(cases):
                if "tmp_path" in sig.parameters:
                    with tempfile.TemporaryDirectory() as td:
                        fn(tmp_path=Path(td), **kw)
                else:
                    fn(**kw)
                passed += 1
                suffix = f"[{kw}]" if kw else ""
                print(f"[PASS] {label}::{name}{suffix}", flush=True)
        return passed, skipped

    p1, s1 = _run_module_tests(globals(), "amd_gen_tests")
    # Also run nv_gen_tests via the same lightweight runner if pytest is unavailable
    sys.modules.setdefault("pytest", pytest)
    import importlib.util
    nv_path = Path(__file__).resolve().parent / "nv_gen_tests.py"
    spec = importlib.util.spec_from_file_location("nv_gen_tests", nv_path)
    nv_mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(nv_mod)
    p2, s2 = _run_module_tests(vars(nv_mod), "nv_gen_tests")
    print(f"[DONE] amd_gen_tests + nv_gen_tests: {p1 + p2} passed, {s1 + s2} skipped, 0 failed", flush=True)
