"""High-throughput CUDA inference, fused Triton kernels, static KV cache, CUDA-Graph decode,
and Blackwell (sm_120) low-precision linear modules for Orrery-Coder.

Supports:
  - Lossless BF16 (`OrreryFastInferenceEngine`): fused Triton RMSNorm, Residual+RMSNorm,
    QK-Norm+RoPE+ValueResidual+StaticKV scatter, SwiGLU, adaptive Split-K FlashDecoding GQA,
    hoisted CUDNN prefill, and whole-step CUDA-Graph decode.
  - Blackwell OCP FP8 tensorwise (`OrreryFP8Linear`, `fp8_tw`): fused Triton activation quant
    + `torch._scaled_mm(..., use_fast_accum=True)`.
  - Blackwell native MXFP8 block-32 (`OrreryMXFP8Linear`, `mxfp8`): fused Triton
    quant+swizzle + `torch._scaled_mm` (~315-332 TFLOPS) for prefill, plus custom Triton
    Split-K W8A16-MXFP8 GEMV for decode (zero activation quant error, ~700 GB/s).
  - Direct groupwise INT4 (`OrreryInt4Linear`, `int4`): direct `aten._weight_int4pack_mm`
    (W4A16 g=128, inner_k_tiles=2, zero TorchAO dispatch overhead) for decode + fast
    dequantized BF16 GEMM for prefill (eliminating the 5x tinygemm prefill cliff).
  - Blackwell native NVFP4 block-16 (`OrreryNVFP4Linear`, `nvfp4`): two-level `e4m3fn`
    block-16 `float4_e2m1fn_x2` — fused Triton quant+swizzle + `torch._scaled_mm`
    (~640 TFLOPS) for prefill, plus custom Triton Split-K W4A16-NVFP4 GEMV for decode.

Strictly inference-focused; preserves default training and CPU forward behavior unchanged.
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore
    tl = None  # type: ignore
    _HAS_TRITON = False


# ======================================================================================
# 1. Fused Triton Inference Kernels (exact BF16 rounding parity)
# ======================================================================================
if _HAS_TRITON:

    @triton.jit
    def _rmsnorm_fwd_kernel(
        X_ptr,
        W_ptr,
        Y_ptr,
        stride_x,
        stride_y,
        D: tl.constexpr,
        eps,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(X_ptr + row * stride_x + offs, mask=mask, other=0.0)
        xf = x.to(tl.float32)
        mean_sq = tl.sum(xf * xf, axis=0) / D
        rstd = tl.rsqrt(mean_sq + eps)
        normed = (xf * rstd).to(x.dtype)
        w = tl.load(W_ptr + offs, mask=mask, other=0.0)
        y = (normed.to(tl.float32) * w.to(tl.float32)).to(Y_ptr.dtype.element_ty)
        tl.store(Y_ptr + row * stride_y + offs, y, mask=mask)

    @triton.jit
    def _residual_rmsnorm_fwd_kernel(
        H_ptr,
        R_ptr,
        W_ptr,
        H_out_ptr,
        Y_out_ptr,
        stride_h,
        stride_r,
        stride_ho,
        stride_yo,
        D: tl.constexpr,
        eps,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        h = tl.load(H_ptr + row * stride_h + offs, mask=mask, other=0.0)
        r = tl.load(R_ptr + row * stride_r + offs, mask=mask, other=0.0)
        h_new = (h.to(tl.float32) + r.to(tl.float32)).to(H_out_ptr.dtype.element_ty)
        tl.store(H_out_ptr + row * stride_ho + offs, h_new, mask=mask)
        hf = h_new.to(tl.float32)
        mean_sq = tl.sum(hf * hf, axis=0) / D
        rstd = tl.rsqrt(mean_sq + eps)
        normed = (hf * rstd).to(h_new.dtype)
        w = tl.load(W_ptr + offs, mask=mask, other=0.0)
        y = (normed.to(tl.float32) * w.to(tl.float32)).to(Y_out_ptr.dtype.element_ty)
        tl.store(Y_out_ptr + row * stride_yo + offs, y, mask=mask)

    @triton.jit
    def _swiglu_from_gate_up_kernel(
        GU_ptr,
        OUT_ptr,
        stride_gu,
        stride_out,
        I: tl.constexpr,
        BLOCK_I: tl.constexpr,
    ):
        row = tl.program_id(0)
        blk = tl.program_id(1)
        offs = blk * BLOCK_I + tl.arange(0, BLOCK_I)
        mask = offs < I
        base = GU_ptr + row * stride_gu
        g = tl.load(base + offs, mask=mask, other=0.0)
        u = tl.load(base + I + offs, mask=mask, other=0.0)
        gf = g.to(tl.float32)
        silu_g = (gf * tl.sigmoid(gf)).to(g.dtype)
        out = (silu_g.to(tl.float32) * u.to(tl.float32)).to(OUT_ptr.dtype.element_ty)
        tl.store(OUT_ptr + row * stride_out + offs, out, mask=mask)

    @triton.jit
    def _qknorm_rope_vres_kv_kernel(
        QKV_ptr,
        QW_ptr,
        KW_ptr,
        COS_ptr,
        SIN_ptr,
        POS_ptr,
        Q_out_ptr,
        K_cache_ptr,
        V_cache_ptr,
        V_first_ptr,
        LAM_ptr,
        stride_qkv_b,
        stride_qkv_t,
        stride_cos_p,
        stride_qo_b,
        stride_qo_h,
        stride_qo_t,
        stride_kc_b,
        stride_kc_h,
        stride_kc_t,
        stride_vf_b,
        stride_vf_h,
        stride_vf_t,
        T,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HALF_DIM: tl.constexpr,
        eps,
        IS_DECODE: tl.constexpr,
        VRES_MODE: tl.constexpr,  # 0=off, 1=first, 2=mix
    ):
        """Fused QK-RMSNorm + RoPE + ResFormer value-residual + static KV-cache scatter.

        Preserves PyTorch BF16 rounding points:
          - RoPE: `(n1 * c1)_bf16 - (n2 * s1)_bf16` and `(n2 * c2)_bf16 + (n1 * s2)_bf16`
          - VRes: `(lam * v)_bf16 + ((1 - lam) * vf)_bf16`
        """
        bt = tl.program_id(0)
        pid_h = tl.program_id(1)
        b = bt // T
        t = bt % T

        if IS_DECODE:
            cache_t = tl.load(POS_ptr + b).to(tl.int64)
            rope_pos = tl.load(POS_ptr + tl.num_programs(0) + b).to(tl.int64)
        else:
            cache_t = t.to(tl.int64)
            rope_pos = tl.load(POS_ptr + bt).to(tl.int64)
        b64 = b.to(tl.int64)
        t64 = t.to(tl.int64)

        offs_half = tl.arange(0, HALF_DIM)
        qkv_row = QKV_ptr + b64 * stride_qkv_b + t64 * stride_qkv_t

        if pid_h < H_Q:
            h = pid_h
            q_base = qkv_row + h * HEAD_DIM
            x1 = tl.load(q_base + offs_half)
            x2 = tl.load(q_base + HALF_DIM + offs_half)
            x1f = x1.to(tl.float32)
            x2f = x2.to(tl.float32)
            ss = tl.sum(x1f * x1f, axis=0) + tl.sum(x2f * x2f, axis=0)
            rstd = tl.rsqrt(ss / HEAD_DIM + eps)
            w1 = tl.load(QW_ptr + offs_half)
            w2 = tl.load(QW_ptr + HALF_DIM + offs_half)
            n1 = ((x1f * rstd).to(x1.dtype).to(tl.float32) * w1.to(tl.float32)).to(Q_out_ptr.dtype.element_ty)
            n2 = ((x2f * rstd).to(x2.dtype).to(tl.float32) * w2.to(tl.float32)).to(Q_out_ptr.dtype.element_ty)

            cs_base = rope_pos * stride_cos_p
            c1 = tl.load(COS_ptr + cs_base + offs_half).to(tl.float32)
            s1 = tl.load(SIN_ptr + cs_base + offs_half).to(tl.float32)
            c2 = tl.load(COS_ptr + cs_base + HALF_DIM + offs_half).to(tl.float32)
            s2 = tl.load(SIN_ptr + cs_base + HALF_DIM + offs_half).to(tl.float32)

            n1f = n1.to(tl.float32)
            n2f = n2.to(tl.float32)
            p1a = (n1f * c1).to(Q_out_ptr.dtype.element_ty).to(tl.float32)
            p1b = ((-n2f) * s1).to(Q_out_ptr.dtype.element_ty).to(tl.float32)
            r1 = (p1a + p1b).to(Q_out_ptr.dtype.element_ty)
            p2a = (n2f * c2).to(Q_out_ptr.dtype.element_ty).to(tl.float32)
            p2b = (n1f * s2).to(Q_out_ptr.dtype.element_ty).to(tl.float32)
            r2 = (p2a + p2b).to(Q_out_ptr.dtype.element_ty)

            q_dst = Q_out_ptr + b64 * stride_qo_b + h * stride_qo_h + t64 * stride_qo_t
            tl.store(q_dst + offs_half, r1)
            tl.store(q_dst + HALF_DIM + offs_half, r2)
        elif pid_h < H_Q + H_KV:
            h_kv = pid_h - H_Q
            k_base = qkv_row + (H_Q + h_kv) * HEAD_DIM
            x1 = tl.load(k_base + offs_half)
            x2 = tl.load(k_base + HALF_DIM + offs_half)
            x1f = x1.to(tl.float32)
            x2f = x2.to(tl.float32)
            ss = tl.sum(x1f * x1f, axis=0) + tl.sum(x2f * x2f, axis=0)
            rstd = tl.rsqrt(ss / HEAD_DIM + eps)
            w1 = tl.load(KW_ptr + offs_half)
            w2 = tl.load(KW_ptr + HALF_DIM + offs_half)
            n1 = ((x1f * rstd).to(x1.dtype).to(tl.float32) * w1.to(tl.float32)).to(K_cache_ptr.dtype.element_ty)
            n2 = ((x2f * rstd).to(x2.dtype).to(tl.float32) * w2.to(tl.float32)).to(K_cache_ptr.dtype.element_ty)

            cs_base = rope_pos * stride_cos_p
            c1 = tl.load(COS_ptr + cs_base + offs_half).to(tl.float32)
            s1 = tl.load(SIN_ptr + cs_base + offs_half).to(tl.float32)
            c2 = tl.load(COS_ptr + cs_base + HALF_DIM + offs_half).to(tl.float32)
            s2 = tl.load(SIN_ptr + cs_base + HALF_DIM + offs_half).to(tl.float32)

            n1f = n1.to(tl.float32)
            n2f = n2.to(tl.float32)
            p1a = (n1f * c1).to(K_cache_ptr.dtype.element_ty).to(tl.float32)
            p1b = ((-n2f) * s1).to(K_cache_ptr.dtype.element_ty).to(tl.float32)
            r1 = (p1a + p1b).to(K_cache_ptr.dtype.element_ty)
            p2a = (n2f * c2).to(K_cache_ptr.dtype.element_ty).to(tl.float32)
            p2b = (n1f * s2).to(K_cache_ptr.dtype.element_ty).to(tl.float32)
            r2 = (p2a + p2b).to(K_cache_ptr.dtype.element_ty)

            k_dst = K_cache_ptr + b64 * stride_kc_b + h_kv * stride_kc_h + cache_t * stride_kc_t
            tl.store(k_dst + offs_half, r1)
            tl.store(k_dst + HALF_DIM + offs_half, r2)
        else:
            h_kv = pid_h - H_Q - H_KV
            v_base = qkv_row + (H_Q + H_KV + h_kv) * HEAD_DIM
            offs_full = tl.arange(0, HEAD_DIM)
            v = tl.load(v_base + offs_full)
            if VRES_MODE == 1:
                vf_dst = V_first_ptr + b64 * stride_vf_b + h_kv * stride_vf_h + t64 * stride_vf_t
                tl.store(vf_dst + offs_full, v)
            elif VRES_MODE == 2:
                vf_src = V_first_ptr + b64 * stride_vf_b + h_kv * stride_vf_h + t64 * stride_vf_t
                vf = tl.load(vf_src + offs_full)
                lam_dt = tl.load(LAM_ptr).to(V_cache_ptr.dtype.element_ty)
                one_minus = (1.0 - lam_dt.to(tl.float32)).to(V_cache_ptr.dtype.element_ty)
                t1 = (lam_dt.to(tl.float32) * v.to(tl.float32)).to(V_cache_ptr.dtype.element_ty).to(tl.float32)
                t2 = (one_minus.to(tl.float32) * vf.to(tl.float32)).to(V_cache_ptr.dtype.element_ty).to(tl.float32)
                v = (t1 + t2).to(V_cache_ptr.dtype.element_ty)
            v_dst = V_cache_ptr + b64 * stride_kc_b + h_kv * stride_kc_h + cache_t * stride_kc_t
            tl.store(v_dst + offs_full, v)

    @triton.jit
    def _gqa_flash_decode_single_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        START_ptr,
        END_ptr,
        OUT_ptr,
        stride_q_b,
        stride_q_h,
        stride_k_b,
        stride_k_h,
        stride_k_t,
        stride_out_b,
        stride_out_h,
        sm_scale,
        H_KV: tl.constexpr,
        G: tl.constexpr,
        G_PAD: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HAS_START: tl.constexpr,
    ):
        """Single-pass GQA FlashDecoding when B * H_KV already saturates SMs (no Stage-2 reduction!)."""
        pid_bh = tl.program_id(0)
        b = pid_bh // H_KV
        h_kv = pid_bh % H_KV

        kv_start_seq = tl.load(START_ptr + b) if HAS_START else 0
        kv_end_seq = tl.load(END_ptr + b)
        total_len = kv_end_seq - kv_start_seq
        num_blocks = (total_len + BLOCK_N - 1) // BLOCK_N

        offs_g = tl.arange(0, G_PAD)
        mask_g = offs_g < G
        offs_d = tl.arange(0, HEAD_DIM)

        q_ptrs = Q_ptr + b * stride_q_b + (h_kv * G + offs_g[:, None]) * stride_q_h + offs_d[None, :]
        q = tl.load(q_ptrs, mask=mask_g[:, None], other=0.0)

        m_i = tl.full((G_PAD,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((G_PAD,), dtype=tl.float32)
        acc = tl.zeros((G_PAD, HEAD_DIM), dtype=tl.float32)

        k_base = K_ptr + b * stride_k_b + h_kv * stride_k_h
        v_base = V_ptr + b * stride_k_b + h_kv * stride_k_h
        offs_n = tl.arange(0, BLOCK_N)
        qk_scale = sm_scale * 1.4426950408889634

        for blk in range(0, num_blocks):
            t_idx = kv_start_seq + blk * BLOCK_N + offs_n
            mask_n = t_idx < kv_end_seq
            k = tl.load(k_base + t_idx[:, None] * stride_k_t + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * qk_scale
            qk = tl.where(mask_n[None, :], qk, -float("inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.math.exp2(qk - m_ij[:, None])
            alpha = tl.math.exp2(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]

            v = tl.load(v_base + t_idx[:, None] * stride_k_t + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            acc += tl.dot(p.to(v.dtype), v, out_dtype=tl.float32)
            m_i = m_ij

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        out = (acc * inv_l[:, None]).to(OUT_ptr.dtype.element_ty)
        out_ptrs = OUT_ptr + b * stride_out_b + (h_kv * G + offs_g[:, None]) * stride_out_h + offs_d[None, :]
        tl.store(out_ptrs, out, mask=mask_g[:, None])

    @triton.jit
    def _gqa_flash_decode_stage1_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        START_ptr,
        END_ptr,
        MID_O_ptr,
        MID_LSE_ptr,
        stride_q_b,
        stride_q_h,
        stride_k_b,
        stride_k_h,
        stride_k_t,
        stride_mo_b,
        stride_mo_h,
        stride_mo_s,
        stride_ml_b,
        stride_ml_h,
        sm_scale,
        H_KV: tl.constexpr,
        G: tl.constexpr,
        G_PAD: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_N: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        HAS_START: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        split_id = tl.program_id(1)
        b = pid_bh // H_KV
        h_kv = pid_bh % H_KV

        kv_start_seq = tl.load(START_ptr + b) if HAS_START else 0
        kv_end_seq = tl.load(END_ptr + b)
        total_len = kv_end_seq - kv_start_seq
        num_blocks = (total_len + BLOCK_N - 1) // BLOCK_N
        blocks_per_split = (num_blocks + NUM_SPLITS - 1) // NUM_SPLITS
        blk_start = split_id * blocks_per_split
        blk_end = tl.minimum(blk_start + blocks_per_split, num_blocks)

        offs_g = tl.arange(0, G_PAD)
        mask_g = offs_g < G
        offs_d = tl.arange(0, HEAD_DIM)

        if blk_start >= blk_end:
            ml_base = MID_LSE_ptr + b * stride_ml_b + (h_kv * G + offs_g) * stride_ml_h + split_id
            tl.store(ml_base, tl.full((G_PAD,), -float("inf"), dtype=tl.float32), mask=mask_g)
            return

        q_ptrs = Q_ptr + b * stride_q_b + (h_kv * G + offs_g[:, None]) * stride_q_h + offs_d[None, :]
        q = tl.load(q_ptrs, mask=mask_g[:, None], other=0.0)

        m_i = tl.full((G_PAD,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((G_PAD,), dtype=tl.float32)
        acc = tl.zeros((G_PAD, HEAD_DIM), dtype=tl.float32)

        k_base = K_ptr + b * stride_k_b + h_kv * stride_k_h
        v_base = V_ptr + b * stride_k_b + h_kv * stride_k_h
        offs_n = tl.arange(0, BLOCK_N)
        qk_scale = sm_scale * 1.4426950408889634

        for blk in range(blk_start, blk_end):
            t_idx = kv_start_seq + blk * BLOCK_N + offs_n
            mask_n = t_idx < kv_end_seq
            k = tl.load(k_base + t_idx[:, None] * stride_k_t + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * qk_scale
            qk = tl.where(mask_n[None, :], qk, -float("inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.math.exp2(qk - m_ij[:, None])
            alpha = tl.math.exp2(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]

            v = tl.load(v_base + t_idx[:, None] * stride_k_t + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            acc += tl.dot(p.to(v.dtype), v, out_dtype=tl.float32)
            m_i = m_ij

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        acc = acc * inv_l[:, None]
        lse = m_i + tl.math.log2(tl.where(l_i > 0.0, l_i, 1.0))

        mo_ptrs = (
            MID_O_ptr
            + b * stride_mo_b
            + (h_kv * G + offs_g[:, None]) * stride_mo_h
            + split_id * stride_mo_s
            + offs_d[None, :]
        )
        tl.store(mo_ptrs, acc, mask=mask_g[:, None])
        ml_ptrs = MID_LSE_ptr + b * stride_ml_b + (h_kv * G + offs_g) * stride_ml_h + split_id
        tl.store(ml_ptrs, lse, mask=mask_g)

    @triton.jit
    def _gqa_flash_decode_stage2_kernel(
        MID_O_ptr,
        MID_LSE_ptr,
        OUT_ptr,
        stride_mo_b,
        stride_mo_h,
        stride_mo_s,
        stride_ml_b,
        stride_ml_h,
        stride_out_b,
        stride_out_h,
        H_Q: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        b = pid // H_Q
        h = pid % H_Q

        offs_s = tl.arange(0, NUM_SPLITS)
        offs_d = tl.arange(0, HEAD_DIM)
        ml_base = MID_LSE_ptr + b * stride_ml_b + h * stride_ml_h
        lses = tl.load(ml_base + offs_s)
        m_max = tl.max(lses, axis=0)
        w = tl.math.exp2(lses - m_max)
        w = tl.where(lses > -1e30, w, 0.0)
        w_sum = tl.sum(w, axis=0)
        w_norm = tl.where(w_sum > 0.0, w / w_sum, 0.0)

        mo_base = MID_O_ptr + b * stride_mo_b + h * stride_mo_h
        partials = tl.load(mo_base + offs_s[:, None] * stride_mo_s + offs_d[None, :])
        out = tl.sum(partials * w_norm[:, None], axis=0)
        tl.store(OUT_ptr + b * stride_out_b + h * stride_out_h + offs_d, out.to(OUT_ptr.dtype.element_ty))

    # ----------------------------------------------------------------------------------
    # Blackwell Low-Precision Quantization & Split-K W8A16/W4A16 GEMV Kernels
    # ----------------------------------------------------------------------------------
    @triton.jit
    def _fp8_tw_quant_small_kernel(
        X_ptr,
        XQ_ptr,
        SCALE_ptr,
        NUMEL: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Single-CTA fused amax + FP8 e4m3fn tensorwise quant for small M (decode B=1..16)."""
        amax = 0.0
        for off in range(0, NUMEL, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            mask = idx < NUMEL
            v = tl.load(X_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            amax = tl.maximum(amax, tl.max(tl.abs(v), axis=0))
        scale = tl.maximum(amax / 448.0, 1e-12)
        inv_scale = 1.0 / scale
        tl.store(SCALE_ptr, scale)
        for off in range(0, NUMEL, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            mask = idx < NUMEL
            v = tl.load(X_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            q = tl.clamp(v * inv_scale, -448.0, 448.0).to(tl.float8e4nv)
            tl.store(XQ_ptr + idx, q, mask=mask)

    @triton.jit
    def _fp8_tw_quant_with_amax_kernel(
        X_ptr,
        AMAX_ptr,
        XQ_ptr,
        SCALE_ptr,
        NUMEL,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        amax = tl.load(AMAX_ptr).to(tl.float32)
        scale = tl.maximum(amax / 448.0, 1e-12)
        if pid == 0:
            tl.store(SCALE_ptr, scale)
        inv_scale = 1.0 / scale
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < NUMEL
        v = tl.load(X_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        q = tl.clamp(v * inv_scale, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(XQ_ptr + offs, q, mask=mask)

    @triton.jit
    def _bf16_to_mxfp8_blocked_kernel(
        X_ptr,
        XQ_ptr,
        SB_ptr,  # uint8 view of swizzled float8_e8m0fnu
        stride_xm,
        stride_xqm,
        M,
        K: tl.constexpr,
        N_COL_BLOCKS: tl.constexpr,  # K // 128
    ):
        """Fused BF16 -> MXFP8 (e4m3fn + swizzled e8m0fnu block-32) in ONE coalesced pass.

        Grid: (ceil(M / 128) * 4, K // 128)
        Each CTA processes a 32x128 tile (32 rows x 4 blocks of 32), writing exact cuBLASLt
        32x16 swizzled scales directly (zero intermediate buffers or padding kernels!).
        """
        pid_r = tl.program_id(0)  # 0 .. n_row_blocks*4 - 1
        cb = tl.program_id(1)     # 0 .. K//128 - 1

        rb = pid_r // 4
        r_grp = pid_r % 4
        offs_r = tl.arange(0, 32)  # r_sub in 0..31
        rows = pid_r * 32 + offs_r
        row_mask = rows < M
        offs_32 = tl.arange(0, 32)
        sb_tile_base = (rb * N_COL_BLOCKS + cb) * 512 + offs_r * 16 + r_grp * 4

        for c_sub in tl.static_range(4):
            k_base = cb * 128 + c_sub * 32
            x_ptrs = X_ptr + rows[:, None] * stride_xm + (k_base + offs_32[None, :])
            xf = tl.load(x_ptrs, mask=row_mask[:, None], other=0.0).to(tl.float32)
            amax = tl.max(tl.abs(xf), axis=1)  # [32]
            descale = amax / 448.0
            # OCP MX RCEIL exponent (e8m0 biased by 127)
            exp_f = tl.where(descale > 0.0, tl.ceil(tl.math.log2(descale)), 0.0)
            exp_i = tl.where(descale > 0.0, tl.clamp(exp_f, -126.0, 126.0).to(tl.int32) + 127, 127)
            rcp = tl.cast(((254 - exp_i) << 23), tl.float32, bitcast=True)
            xq = tl.clamp(xf * rcp[:, None], -448.0, 448.0).to(tl.float8e4nv)

            xq_ptrs = XQ_ptr + rows[:, None] * stride_xqm + (k_base + offs_32[None, :])
            tl.store(xq_ptrs, xq, mask=row_mask[:, None])

            sb_val = tl.where(row_mask, exp_i, 0).to(tl.uint8)
            tl.store(SB_ptr + sb_tile_base + c_sub, sb_val)

    @triton.jit
    def _bf16_absmax_atomic_kernel(
        X_ptr,
        AMAX_I32_ptr,  # single int32 initialized to 0 (bitcast of non-negative fp32)
        NUMEL: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < NUMEL
        v = tl.load(X_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        blk_max = tl.max(tl.abs(v), axis=0)
        # Non-negative IEEE-754 float32 bit patterns are strictly monotonic as signed int32!
        tl.atomic_max(AMAX_I32_ptr, tl.cast(blk_max, tl.int32, bitcast=True))

    @triton.jit
    def _bf16_absmax_small_kernel(
        X_ptr,
        AMAX_F32_ptr,  # single fp32 scalar (no zero-init required!)
        NUMEL: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        acc = 0.0
        for start in range(0, NUMEL, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < NUMEL
            v = tl.load(X_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            acc = tl.maximum(acc, tl.max(tl.abs(v), axis=0))
        tl.store(AMAX_F32_ptr, acc)

    @triton.jit
    def _bf16_to_nvfp4_blocked_kernel(
        X_ptr,
        XQ_ptr,  # uint8 [M, K // 2] (view as float4_e2m1fn_x2)
        SB_ptr,  # float8_e4m3fn swizzled
        AMAX_ptr,  # scalar fp32 (raw amax if FROM_AMAX else precomputed global_scale)
        stride_xm,
        stride_xqm,
        M,
        K: tl.constexpr,
        N_COL_BLOCKS: tl.constexpr,  # K // 64
        USE_GLOBAL_SCALE: tl.constexpr,
        FROM_AMAX: tl.constexpr,
    ):
        """Fused BF16 -> NVFP4 (float4_e2m1fn_x2 + swizzled e4m3fn block-16) in ONE pass.

        Grid: (ceil(M / 128) * 4, K // 64)
        Each CTA handles a 32x64 tile (32 rows x 4 blocks of 16), matching cuBLASLt 32x16 swizzle!
        """
        pid_r = tl.program_id(0)
        cb = tl.program_id(1)

        rb = pid_r // 4
        r_grp = pid_r % 4
        offs_r = tl.arange(0, 32)
        rows = pid_r * 32 + offs_r
        row_mask = rows < M
        offs_8 = tl.arange(0, 8)
        sb_tile_base = (rb * N_COL_BLOCKS + cb) * 512 + offs_r * 16 + r_grp * 4
        if USE_GLOBAL_SCALE:
            raw_s = tl.load(AMAX_ptr).to(tl.float32)
            g_scale = (tl.maximum(raw_s, 1e-12) / (448.0 * 6.0)) if FROM_AMAX else raw_s
        else:
            g_scale = 1.0

        for c_sub in tl.static_range(4):
            k_base = cb * 64 + c_sub * 16
            x_even = tl.load(
                X_ptr + rows[:, None] * stride_xm + (k_base + offs_8[None, :] * 2),
                mask=row_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            x_odd = tl.load(
                X_ptr + rows[:, None] * stride_xm + (k_base + offs_8[None, :] * 2 + 1),
                mask=row_mask[:, None],
                other=0.0,
            ).to(tl.float32)

            amax = tl.maximum(tl.max(tl.abs(x_even), axis=1), tl.max(tl.abs(x_odd), axis=1))
            bscale_raw = (amax / 6.0) / g_scale
            bscale_fp8 = tl.clamp(bscale_raw, 0.001953125, 448.0).to(tl.float8e4nv)
            bscale_f32 = bscale_fp8.to(tl.float32)
            rcp = (1.0 / (g_scale * bscale_f32))[:, None]

            ve = tl.clamp(x_even * rcp, -6.0, 6.0)
            vo = tl.clamp(x_odd * rcp, -6.0, 6.0)

            ae = tl.abs(ve)
            me = (
                (ae > 0.25).to(tl.int32)
                + (ae >= 0.75).to(tl.int32)
                + (ae > 1.25).to(tl.int32)
                + (ae >= 1.75).to(tl.int32)
                + (ae > 2.5).to(tl.int32)
                + (ae >= 3.5).to(tl.int32)
                + (ae > 5.0).to(tl.int32)
            )
            ne = me | tl.where(ve < 0.0, 8, 0)

            ao = tl.abs(vo)
            mo = (
                (ao > 0.25).to(tl.int32)
                + (ao >= 0.75).to(tl.int32)
                + (ao > 1.25).to(tl.int32)
                + (ao >= 1.75).to(tl.int32)
                + (ao > 2.5).to(tl.int32)
                + (ao >= 3.5).to(tl.int32)
                + (ao > 5.0).to(tl.int32)
            )
            no = mo | tl.where(vo < 0.0, 8, 0)

            packed = (ne | (no << 4)).to(tl.uint8)
            xq_ptrs = XQ_ptr + rows[:, None] * stride_xqm + (cb * 32 + c_sub * 8 + offs_8[None, :])
            tl.store(xq_ptrs, packed, mask=row_mask[:, None])

            sb_val = tl.where(row_mask, bscale_fp8, tl.zeros((32,), dtype=tl.float8e4nv))
            tl.store(SB_ptr + sb_tile_base + c_sub, sb_val)

    @triton.jit
    def _nvfp4_post_scale_inplace_kernel(
        Y_ptr,          # [M, N] bf16 (modified in-place!)
        AMAX_ptr,       # scalar fp32 activation absmax
        W_GSCALE_ptr,   # scalar fp32 weight global scale
        BIAS_ptr,       # [N] bf16 or dummy
        N: tl.constexpr,
        NUMEL,
        HAS_BIAS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < NUMEL
        a_amax = tl.load(AMAX_ptr).to(tl.float32)
        w_gs = tl.load(W_GSCALE_ptr).to(tl.float32)
        scale = (tl.maximum(a_amax, 1e-12) / (448.0 * 6.0)) * w_gs
        y = tl.load(Y_ptr + offs, mask=mask, other=0.0).to(tl.float32) * scale
        if HAS_BIAS:
            b = tl.load(BIAS_ptr + (offs % N), mask=mask, other=0.0).to(tl.float32)
            y = y + b
        tl.store(Y_ptr + offs, y.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _dequant_int4_to_bf16_kernel(
        W_U8_ptr,    # [N, K // 2] uint8 (hi nibble = even col, lo nibble = odd col)
        S_ptr,       # [N, K // G] bf16 scale
        Z_ptr,       # [N, K // G] bf16 zero_point
        OUT_ptr,     # [N, K] bf16
        stride_wn,
        stride_sn,
        stride_on,
        N: tl.constexpr,
        G: tl.constexpr,        # 128
        HALF_G: tl.constexpr,   # 64
        BLOCK_N: tl.constexpr,
    ):
        """Fused 1-kernel tinygemm INT4 (g=128) -> BF16 dequantization for fast cuBLAS prefill."""
        pid_n = tl.program_id(0)
        g = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        offs_hg = tl.arange(0, HALF_G)

        b = tl.load(
            W_U8_ptr + offs_n[:, None] * stride_wn + (g * HALF_G + offs_hg[None, :]),
            mask=mask_n[:, None],
            other=0,
        ).to(tl.int32)
        s = tl.load(S_ptr + offs_n * stride_sn + g, mask=mask_n, other=0.0).to(tl.float32)[:, None]
        z = tl.load(Z_ptr + offs_n * stride_sn + g, mask=mask_n, other=0.0).to(tl.float32)[:, None]

        hi = (((b >> 4).to(tl.float32) - 8.0) * s + z).to(tl.bfloat16)
        lo = (((b & 0xF).to(tl.float32) - 8.0) * s + z).to(tl.bfloat16)
        out_tile = tl.interleave(hi, lo)  # [BLOCK_N, G]

        offs_g = tl.arange(0, G)
        tl.store(
            OUT_ptr + offs_n[:, None] * stride_on + (g * G + offs_g[None, :]),
            out_tile,
            mask=mask_n[:, None],
        )

    @triton.jit
    def _mxfp8_w8a16_splitk_gemv_kernel(
        A_ptr,       # [M, K] bf16
        WQ_ptr,      # [N, K] float8_e4m3fn
        WS_ptr,      # [N, K // 32] uint8 (e8m0)
        OUT_ptr,     # [SPLIT_K, M, N] fp32 when SPLIT_K > 1, else [M, N] bf16!
        stride_am,
        stride_wn,
        stride_wsn,
        stride_ps,
        stride_pm,
        M: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        SPLIT_K: tl.constexpr,
    ):
        """Coalesced 128-byte-row Split-K W8A16 MXFP8 GEMV/Small-M kernel.

        Loads 128 consecutive FP8 weights + 4 e8m0 scales per row in single coalesced vector loads.
        Supports direct BF16 store when SPLIT_K == 1 (zero reduce kernel overhead for lm_head/large N!).
        """
        pid_n = tl.program_id(0)
        pid_s = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N

        k_blocks = K // 128
        blks_per_split = (k_blocks + SPLIT_K - 1) // SPLIT_K
        blk_start = pid_s * blks_per_split
        blk_end = tl.minimum(blk_start + blks_per_split, k_blocks)

        offs_128 = tl.arange(0, 128)
        offs_4 = tl.arange(0, 4)

        if M == 1:
            acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
            for blk in range(blk_start, blk_end):
                k_base = blk * 128
                s_base = blk * 4
                a = tl.load(A_ptr + k_base + offs_128).to(tl.float32)  # [128]
                a4 = tl.reshape(a, (4, 32))
                wq = tl.load(
                    WQ_ptr + offs_n[:, None] * stride_wn + (k_base + offs_128[None, :]),
                    mask=mask_n[:, None],
                    other=0.0,
                ).to(tl.float32)  # [BLOCK_N, 128] -> full 128B coalesced row load!
                wq4 = tl.reshape(wq, (BLOCK_N, 4, 32))
                ws_u8 = tl.load(
                    WS_ptr + offs_n[:, None] * stride_wsn + (s_base + offs_4[None, :]),
                    mask=mask_n[:, None],
                    other=127,
                )  # [BLOCK_N, 4] -> single 4B coalesced load!
                ws = tl.cast(ws_u8.to(tl.int32) << 23, tl.float32, bitcast=True)
                dot4 = tl.sum(wq4 * a4[None, :, :], axis=2)  # [BLOCK_N, 4]
                acc += tl.sum(dot4 * ws, axis=1)
            if SPLIT_K == 1:
                tl.store(OUT_ptr + offs_n, acc.to(OUT_ptr.dtype.element_ty), mask=mask_n)
            else:
                tl.store(OUT_ptr + pid_s * stride_ps + offs_n, acc, mask=mask_n)
        else:
            offs_m = tl.arange(0, 16)
            mask_m = offs_m < M
            acc = tl.zeros((16, BLOCK_N), dtype=tl.float32)
            for blk in range(blk_start, blk_end):
                k_base = blk * 128
                s_base = blk * 4
                a = tl.load(
                    A_ptr + offs_m[:, None] * stride_am + (k_base + offs_128[None, :]),
                    mask=mask_m[:, None],
                    other=0.0,
                )  # [16, 128] bf16
                wq = tl.load(
                    WQ_ptr + offs_n[:, None] * stride_wn + (k_base + offs_128[None, :]),
                    mask=mask_n[:, None],
                    other=0.0,
                ).to(tl.float32)  # [BLOCK_N, 128]
                ws_u8 = tl.load(
                    WS_ptr + offs_n[:, None] * stride_wsn + (s_base + offs_4[None, :]),
                    mask=mask_n[:, None],
                    other=127,
                )  # [BLOCK_N, 4]
                ws = tl.cast(ws_u8.to(tl.int32) << 23, tl.float32, bitcast=True)
                # e4m3fn * 2^e (e8m0) is exact in BF16 (7 mantissa bits >= 3, same 8-bit exponent)!
                w_deq = tl.reshape(tl.reshape(wq, (BLOCK_N, 4, 32)) * ws[:, :, None], (BLOCK_N, 128)).to(tl.bfloat16)
                acc += tl.dot(a, tl.trans(w_deq), out_dtype=tl.float32)
            if SPLIT_K == 1:
                tl.store(
                    OUT_ptr + offs_m[:, None] * stride_pm + offs_n[None, :],
                    acc.to(OUT_ptr.dtype.element_ty),
                    mask=mask_m[:, None] & mask_n[None, :],
                )
            else:
                tl.store(
                    OUT_ptr + pid_s * stride_ps + offs_m[:, None] * stride_pm + offs_n[None, :],
                    acc,
                    mask=mask_m[:, None] & mask_n[None, :],
                )

    @triton.jit
    def _nvfp4_w4a16_splitk_gemv_kernel(
        A_ptr,            # [1, K] bf16 (M == 1 specialized coalesced kernel!)
        WQ_ptr,           # [N, K // 2] uint8 (packed E2M1 nibbles)
        WS_ptr,           # [N, K // 16] float8_e4m3fn
        GSCALE_ptr,       # scalar fp32
        OUT_ptr,          # [SPLIT_K, 1, N] fp32 when SPLIT_K > 1, else [1, N] bf16!
        stride_wn,
        stride_wsn,
        stride_ps,
        N: tl.constexpr,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        SPLIT_K: tl.constexpr,
    ):
        """Coalesced 64-byte-row Split-K W4A16 NVFP4 GEMV (M=1, 128 K-elems = 8 blocks of 16 per step!)."""
        pid_n = tl.program_id(0)
        pid_s = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N

        k_blocks = K // 128
        blks_per_split = (k_blocks + SPLIT_K - 1) // SPLIT_K
        blk_start = pid_s * blks_per_split
        blk_end = tl.minimum(blk_start + blks_per_split, k_blocks)

        g_scale = tl.load(GSCALE_ptr).to(tl.float32)
        offs_128 = tl.arange(0, 128)
        offs_64 = tl.arange(0, 64)
        offs_8 = tl.arange(0, 8)

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for blk in range(blk_start, blk_end):
            k_base = blk * 128
            p_base = blk * 64
            s_base = blk * 8

            a = tl.load(A_ptr + k_base + offs_128).to(tl.float32)
            ae, ao = tl.split(tl.reshape(a, (64, 2)))

            wb = tl.load(
                WQ_ptr + offs_n[:, None] * stride_wn + (p_base + offs_64[None, :]),
                mask=mask_n[:, None],
                other=0,
            ).to(tl.int32)  # [BLOCK_N, 64] -> single 64B coalesced load per row!
            ws = tl.load(
                WS_ptr + offs_n[:, None] * stride_wsn + (s_base + offs_8[None, :]),
                mask=mask_n[:, None],
                other=0.0,
            ).to(tl.float32)  # [BLOCK_N, 8] -> single 8B coalesced load per row!

            le = wb & 0xF
            em_e = le & 7
            exp_e = em_e >> 1
            man_e = (em_e & 1).to(tl.float32)
            ve = tl.where(
                exp_e == 0,
                man_e * 0.5,
                (1.0 + 0.5 * man_e) * tl.cast((exp_e + 126) << 23, tl.float32, bitcast=True),
            )
            ve = tl.where((le & 8) != 0, -ve, ve)

            hi = (wb >> 4) & 0xF
            em_o = hi & 7
            exp_o = em_o >> 1
            man_o = (em_o & 1).to(tl.float32)
            vo = tl.where(
                exp_o == 0,
                man_o * 0.5,
                (1.0 + 0.5 * man_o) * tl.cast((exp_o + 126) << 23, tl.float32, bitcast=True),
            )
            vo = tl.where((hi & 8) != 0, -vo, vo)

            prod = ve * ae[None, :] + vo * ao[None, :]  # [BLOCK_N, 64]
            dot8 = tl.sum(tl.reshape(prod, (BLOCK_N, 8, 8)), axis=2)  # [BLOCK_N, 8]
            acc += tl.sum(dot8 * ws, axis=1)

        acc = acc * g_scale
        if SPLIT_K == 1:
            tl.store(OUT_ptr + offs_n, acc.to(OUT_ptr.dtype.element_ty), mask=mask_n)
        else:
            tl.store(OUT_ptr + pid_s * stride_ps + offs_n, acc, mask=mask_n)

    @triton.jit
    def _bf16_gemv_splitk_kernel(
        A_ptr,       # [M, K] bf16
        W_ptr,       # [N, K] bf16 (row-major!)
        PART_ptr,    # [SPLIT_K, M, N] fp32
        stride_am,
        stride_wn,
        stride_ps,
        stride_pm,
        M: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        SPLIT_K: tl.constexpr,
    ):
        """Deterministic Split-K BF16 GEMV/Small-M kernel saturating all 70 SMs on RTX 5070 Ti."""
        pid_n = tl.program_id(0)
        pid_s = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N

        k_per_split = tl.cdiv(K, SPLIT_K)
        k_per_split = tl.cdiv(k_per_split, BLOCK_K) * BLOCK_K
        k_start = pid_s * k_per_split
        k_end = tl.minimum(k_start + k_per_split, K)

        if M == 1:
            acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
            for k in range(k_start, k_end, BLOCK_K):
                offs_k = k + tl.arange(0, BLOCK_K)
                mask_k = offs_k < K
                a = tl.load(A_ptr + offs_k, mask=mask_k, other=0.0).to(tl.float32)
                w = tl.load(
                    W_ptr + offs_n[:, None] * stride_wn + offs_k[None, :],
                    mask=mask_n[:, None] & mask_k[None, :],
                    other=0.0,
                ).to(tl.float32)
                acc += tl.sum(w * a[None, :], axis=1)
            tl.store(PART_ptr + pid_s * stride_ps + offs_n, acc, mask=mask_n)
        else:
            offs_m = tl.arange(0, 16)
            mask_m = offs_m < M
            acc = tl.zeros((16, BLOCK_N), dtype=tl.float32)
            for k in range(k_start, k_end, BLOCK_K):
                offs_k = k + tl.arange(0, BLOCK_K)
                mask_k = offs_k < K
                a = tl.load(
                    A_ptr + offs_m[:, None] * stride_am + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :],
                    other=0.0,
                )
                w = tl.load(
                    W_ptr + offs_n[:, None] * stride_wn + offs_k[None, :],
                    mask=mask_n[:, None] & mask_k[None, :],
                    other=0.0,
                )
                acc += tl.dot(a, tl.trans(w), out_dtype=tl.float32)
            tl.store(
                PART_ptr + pid_s * stride_ps + offs_m[:, None] * stride_pm + offs_n[None, :],
                acc,
                mask=mask_m[:, None] & mask_n[None, :],
            )

    @triton.jit
    def _splitk_reduce_kernel(
        PART_ptr,
        OUT_ptr,
        stride_ps,
        stride_pm,
        stride_om,
        N: tl.constexpr,
        SPLIT_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        base = PART_ptr + pid_m * stride_pm + offs_n
        for s in tl.static_range(SPLIT_K):
            acc += tl.load(base + s * stride_ps, mask=mask_n, other=0.0)
        tl.store(OUT_ptr + pid_m * stride_om + offs_n, acc.to(OUT_ptr.dtype.element_ty), mask=mask_n)


# ======================================================================================
# 2. Python Wrappers for Fused Inference Ops
# ======================================================================================
def triton_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float, out: torch.Tensor | None = None) -> torch.Tensor:
    orig_shape = x.shape
    D = orig_shape[-1]
    x2d = x.reshape(-1, D)
    N = x2d.shape[0]
    if out is None:
        out = torch.empty_like(x)
    out2d = out.reshape(N, D)
    BLOCK_D = triton.next_power_of_2(D)
    _rmsnorm_fwd_kernel[(N,)](
        x2d, weight, out2d, x2d.stride(0), out2d.stride(0), D=D, eps=eps, BLOCK_D=BLOCK_D, num_warps=4 if D <= 2048 else 8
    )
    return out


def triton_residual_rmsnorm(
    h: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    h_out: torch.Tensor | None = None,
    y_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    D = h.shape[-1]
    h2d = h.reshape(-1, D)
    r2d = residual.reshape(-1, D)
    N = h2d.shape[0]
    if h_out is None:
        h_out = torch.empty_like(h)
    if y_out is None:
        y_out = torch.empty_like(h)
    ho2d = h_out.reshape(N, D)
    yo2d = y_out.reshape(N, D)
    BLOCK_D = triton.next_power_of_2(D)
    _residual_rmsnorm_fwd_kernel[(N,)](
        h2d,
        r2d,
        weight,
        ho2d,
        yo2d,
        h2d.stride(0),
        r2d.stride(0),
        ho2d.stride(0),
        yo2d.stride(0),
        D=D,
        eps=eps,
        BLOCK_D=BLOCK_D,
        num_warps=4 if D <= 2048 else 8,
    )
    return h_out, y_out


def triton_swiglu(gate_up: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    orig_shape = gate_up.shape
    I = orig_shape[-1] // 2
    gu2d = gate_up.reshape(-1, 2 * I)
    N = gu2d.shape[0]
    if out is None:
        out = torch.empty((*orig_shape[:-1], I), device=gate_up.device, dtype=gate_up.dtype)
    out2d = out.reshape(N, I)
    BLOCK_I = 1024 if I >= 1024 else triton.next_power_of_2(I)
    grid = (N, triton.cdiv(I, BLOCK_I))
    _swiglu_from_gate_up_kernel[grid](
        gu2d, out2d, gu2d.stride(0), out2d.stride(0), I=I, BLOCK_I=BLOCK_I, num_warps=4
    )
    return out


def triton_bf16_splitk_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    part_buf: torch.Tensor,
    out_buf: torch.Tensor,
    *,
    block_n: int,
    block_k: int,
    split_k: int,
    num_warps: int,
) -> torch.Tensor:
    """Fast Split-K BF16 linear for M <= 16 (beats cuBLAS by 1.21x-1.56x on sm_120!)."""
    orig_shape = x.shape
    K = weight.shape[1]
    N = weight.shape[0]
    x2d = x.reshape(-1, K)
    M = x2d.shape[0]
    out2d = out_buf.reshape(M, N)
    _bf16_gemv_splitk_kernel[(triton.cdiv(N, block_n), split_k)](
        x2d,
        weight,
        part_buf,
        x2d.stride(0),
        weight.stride(0),
        part_buf.stride(0),
        part_buf.stride(1),
        M=M,
        N=N,
        K=K,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        SPLIT_K=split_k,
        num_warps=num_warps,
    )
    _splitk_reduce_kernel[(triton.cdiv(N, 256), M)](
        part_buf,
        out2d,
        part_buf.stride(0),
        part_buf.stride(1),
        out2d.stride(0),
        N=N,
        SPLIT_K=split_k,
        BLOCK_N=256,
        num_warps=4,
    )
    return out_buf.reshape(*orig_shape[:-1], N)


def triton_bf16_to_fp8_tw(x2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [M, K] BF16 -> (float8_e4m3fn [M, K], scalar float32 scale) with minimal launches."""
    x_c = x2d.contiguous()
    numel = x_c.numel()
    xq = torch.empty(x_c.shape, dtype=torch.float8_e4m3fn, device=x_c.device)
    scale = torch.empty((), dtype=torch.float32, device=x_c.device)
    if numel <= 131072:
        _fp8_tw_quant_small_kernel[(1,)](x_c, xq, scale, NUMEL=numel, BLOCK=2048, num_warps=8)
    else:
        amax = x_c.abs().amax()
        BLOCK = 4096
        _fp8_tw_quant_with_amax_kernel[(triton.cdiv(numel, BLOCK),)](
            x_c, amax, xq, scale, NUMEL=numel, BLOCK=BLOCK, num_warps=8
        )
    return xq, scale


def triton_bf16_to_mxfp8_blocked(x2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused [M, K] BF16 -> (float8_e4m3fn [M, K], swizzled float8_e8m0fnu) in 1 kernel."""
    x_c = x2d.contiguous()
    M, K = x_c.shape
    assert K % 128 == 0, f"MXFP8 requires K % 128 == 0, got {K}"
    xq = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=x_c.device)
    n_row_blocks = (M + 127) // 128
    n_col_blocks = K // 128
    sb_u8 = torch.empty((n_row_blocks * n_col_blocks * 512,), dtype=torch.uint8, device=x_c.device)
    _bf16_to_mxfp8_blocked_kernel[(n_row_blocks * 4, n_col_blocks)](
        x_c, xq, sb_u8, x_c.stride(0), xq.stride(0), M, K=K, N_COL_BLOCKS=n_col_blocks, num_warps=4
    )
    return xq, sb_u8.view(torch.float8_e8m0fnu)


def triton_bf16_to_nvfp4_blocked(
    x2d: torch.Tensor,
    global_scale: torch.Tensor | None = None,
    *,
    from_amax: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused [M, K] BF16 -> (float4_e2m1fn_x2 [M, K//2], swizzled float8_e4m3fn) in 1 kernel."""
    x_c = x2d.contiguous()
    M, K = x_c.shape
    assert K % 64 == 0, f"NVFP4 requires K % 64 == 0, got {K}"
    xq_u8 = torch.empty((M, K // 2), dtype=torch.uint8, device=x_c.device)
    n_row_blocks = (M + 127) // 128
    n_col_blocks = K // 64
    sb_fp8 = torch.empty((n_row_blocks * n_col_blocks * 512,), dtype=torch.float8_e4m3fn, device=x_c.device)
    use_gs = global_scale is not None
    gs = global_scale if use_gs else x_c.new_ones((), dtype=torch.float32)
    _bf16_to_nvfp4_blocked_kernel[(n_row_blocks * 4, n_col_blocks)](
        x_c,
        xq_u8,
        sb_fp8,
        gs,
        x_c.stride(0),
        xq_u8.stride(0),
        M,
        K=K,
        N_COL_BLOCKS=n_col_blocks,
        USE_GLOBAL_SCALE=use_gs,
        FROM_AMAX=from_amax,
        num_warps=4,
    )
    return xq_u8.view(torch.float4_e2m1fn_x2), sb_fp8


def triton_bf16_absmax(x2d: torch.Tensor, out_i32: torch.Tensor) -> torch.Tensor:
    """Compute scalar FP32 absmax of BF16 `x2d` into `out_i32` (1-element int32 view as float32) with ZERO FP32 copy."""
    numel = x2d.numel()
    out_f32 = out_i32.view(torch.float32)
    if numel <= 131072:
        _bf16_absmax_small_kernel[(1,)](x2d, out_f32, NUMEL=numel, BLOCK=2048, num_warps=8)
    else:
        out_i32.zero_()
        BLOCK = 8192
        _bf16_absmax_atomic_kernel[(triton.cdiv(numel, BLOCK),)](x2d, out_i32, NUMEL=numel, BLOCK=BLOCK, num_warps=8)
    return out_f32


def triton_dequant_int4_to_bf16(
    w_raw_u8: torch.Tensor, w_scale: torch.Tensor, w_zero: torch.Tensor, group_size: int = 128
) -> torch.Tensor:
    """Fused 1-kernel tinygemm INT4 -> BF16 dequantization (~3 ms total across 1B model vs 31 ms eager!)."""
    N = w_raw_u8.shape[0]
    K = w_raw_u8.shape[1] * 2
    out = torch.empty((N, K), dtype=torch.bfloat16, device=w_raw_u8.device)
    bn = 32
    _dequant_int4_to_bf16_kernel[(triton.cdiv(N, bn), K // group_size)](
        w_raw_u8,
        w_scale,
        w_zero,
        out,
        w_raw_u8.stride(0),
        w_scale.stride(0),
        out.stride(0),
        N=N,
        G=group_size,
        HALF_G=group_size // 2,
        BLOCK_N=bn,
        num_warps=4,
    )
    return out


# ======================================================================================
# 3. Blackwell sm_120 Low-Precision Inference Linear Modules
# ======================================================================================
class OrreryFP8Linear(nn.Module):
    """OCP FP8 (float8_e4m3fn) tensorwise inference linear using Blackwell torch._scaled_mm."""

    def __init__(self, in_features: int, out_features: int, *, bias: bool = False):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.register_buffer("w_q", torch.empty((out_features, in_features), dtype=torch.float8_e4m3fn))
        self.register_buffer("w_scale", torch.ones((), dtype=torch.float32))
        if bias:
            self.register_buffer("bias", torch.zeros(out_features, dtype=torch.bfloat16))
        else:
            self.bias = None

    @classmethod
    @torch.no_grad()
    def from_linear(cls, linear: nn.Linear) -> "OrreryFP8Linear":
        w = linear.weight.detach()
        mod = cls(linear.in_features, linear.out_features, bias=(linear.bias is not None)).to(w.device)
        amax = w.float().abs().amax().clamp(min=1e-12)
        scale = (amax / 448.0).to(torch.float32)
        wq = (w.float() / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
        mod.w_q = wq
        mod.w_scale = scale.reshape(())
        if linear.bias is not None:
            mod.bias = linear.bias.detach().to(torch.bfloat16).contiguous()
        return mod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, self.in_features)
        xq, sx = triton_bf16_to_fp8_tw(x2d)
        y = torch._scaled_mm(
            xq, self.w_q.t(), scale_a=sx, scale_b=self.w_scale, out_dtype=torch.bfloat16, use_fast_accum=True
        )
        if isinstance(y, tuple):
            y = y[0]
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*orig_shape[:-1], self.out_features)


class OrreryMXFP8Linear(nn.Module):
    """Blackwell native MXFP8 (e4m3fn + e8m0fnu block-32) inference linear.

    - Prefill (M >= 32): fused Triton quant+swizzle + `torch._scaled_mm` (~315-332 TFLOPS!)
    - Decode (M <= 16): custom Triton Split-K W8A16-MXFP8 GEMV (full BF16 activations, ~700 GB/s!)
    """

    def __init__(self, in_features: int, out_features: int, *, bias: bool = False):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.register_buffer("w_q", torch.empty((out_features, in_features), dtype=torch.float8_e4m3fn))
        self.register_buffer("w_s_lin", torch.empty((out_features, in_features // 32), dtype=torch.uint8))
        self.register_buffer("w_s_blk", torch.empty((1,), dtype=torch.float8_e8m0fnu))
        if bias:
            self.register_buffer("bias", torch.zeros(out_features, dtype=torch.bfloat16))
        else:
            self.bias = None
        if out_features >= 16384:
            self._split_k = 1
            self._bn_m1 = 64
            self._nw_m1 = 8
        elif out_features >= 8192:
            self._split_k = 2
            self._bn_m1 = 64
            self._nw_m1 = 8
        else:
            self._split_k = 4
            self._bn_m1 = 32
            self._nw_m1 = 4
        self._part_cache: dict[int, torch.Tensor] = {}

    @classmethod
    @torch.no_grad()
    def from_linear(cls, linear: nn.Linear) -> "OrreryMXFP8Linear":
        from torchao.prototype.mx_formats.utils import to_blocked

        w = linear.weight.detach().to(torch.bfloat16).contiguous()
        N, K = w.shape
        mod = cls(K, N, bias=(linear.bias is not None)).to(w.device)
        # Exact OCP MX RCEIL block-32 quantization along K
        wf = w.float().view(N, K // 32, 32)
        amax = wf.abs().amax(dim=-1)  # [N, K//32]
        descale = amax / 448.0
        exp = torch.where(
            descale > 0.0,
            torch.clamp(torch.ceil(torch.log2(descale.clamp_min(1e-38))), -126.0, 126.0).to(torch.int32) + 127,
            torch.full_like(descale, 127, dtype=torch.int32),
        )
        rcp = torch.exp2(127.0 - exp.float()).unsqueeze(-1)
        wq = (wf * rcp).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(N, K).contiguous()
        ws_u8 = exp.to(torch.uint8).contiguous()
        ws_blk = to_blocked(ws_u8.view(torch.float8_e8m0fnu)).contiguous()
        mod.w_q = wq
        mod.w_s_lin = ws_u8
        mod.w_s_blk = ws_blk
        if linear.bias is not None:
            mod.bias = linear.bias.detach().to(torch.bfloat16).contiguous()
        return mod

    def _get_part(self, M: int, device: torch.device) -> torch.Tensor:
        p = self._part_cache.get(M)
        if p is None or p.device != device:
            p = torch.empty((self._split_k, M, self.out_features), dtype=torch.float32, device=device)
            self._part_cache[M] = p
        return p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, self.in_features).contiguous()
        M = x2d.shape[0]
        if M <= 16:
            sk = self._split_k
            bn = self._bn_m1 if M == 1 else (64 if self.out_features >= 8192 else 32)
            nw = self._nw_m1 if M == 1 else 4
            out = torch.empty((M, self.out_features), dtype=torch.bfloat16, device=x2d.device)
            if sk == 1:
                _mxfp8_w8a16_splitk_gemv_kernel[(triton.cdiv(self.out_features, bn), 1)](
                    x2d,
                    self.w_q,
                    self.w_s_lin,
                    out,
                    x2d.stride(0),
                    self.w_q.stride(0),
                    self.w_s_lin.stride(0),
                    0,
                    out.stride(0),
                    M=M,
                    N=self.out_features,
                    K=self.in_features,
                    BLOCK_N=bn,
                    SPLIT_K=1,
                    num_warps=nw,
                )
            else:
                part = self._get_part(M, x2d.device)
                _mxfp8_w8a16_splitk_gemv_kernel[(triton.cdiv(self.out_features, bn), sk)](
                    x2d,
                    self.w_q,
                    self.w_s_lin,
                    part,
                    x2d.stride(0),
                    self.w_q.stride(0),
                    self.w_s_lin.stride(0),
                    part.stride(0),
                    part.stride(1),
                    M=M,
                    N=self.out_features,
                    K=self.in_features,
                    BLOCK_N=bn,
                    SPLIT_K=sk,
                    num_warps=nw,
                )
                _splitk_reduce_kernel[(triton.cdiv(self.out_features, 256), M)](
                    part, out, part.stride(0), part.stride(1), out.stride(0), N=self.out_features, SPLIT_K=sk, BLOCK_N=256, num_warps=4
                )
            y = out
        else:
            xq, sa_blk = triton_bf16_to_mxfp8_blocked(x2d)
            y = torch._scaled_mm(xq, self.w_q.t(), scale_a=sa_blk, scale_b=self.w_s_blk, out_dtype=torch.bfloat16)
            if isinstance(y, tuple):
                y = y[0]
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*orig_shape[:-1], self.out_features)


class OrreryInt4Linear(nn.Module):
    """Direct groupwise INT4 (W4A16, g=128) inference linear bypassing TorchAO dispatch overhead.

    - Decode (M <= 16): direct `torch.ops.aten._weight_int4pack_mm` (`inner_k_tiles=2`, 12-22 us!)
    - Prefill (M > 16): fast chunked dequantized BF16 GEMM (avoids tinygemm's 5x prefill cliff!)
      using compact uint4 storage when `keep_prefill_raw=True` or direct `_weight_int4pack_mm` fallback.
    """

    def __init__(self, in_features: int, out_features: int, group_size: int = 128, *, bias: bool = False):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.group_size = int(group_size)
        self.register_buffer("w_packed", torch.empty((1,), dtype=torch.int32))
        self.register_buffer("scale_and_zero", torch.empty((1,), dtype=torch.bfloat16))
        self.register_buffer("w_raw_u8", torch.empty((0,), dtype=torch.uint8))
        self.register_buffer("w_scale", torch.empty((0,), dtype=torch.bfloat16))
        self.register_buffer("w_zero", torch.empty((0,), dtype=torch.bfloat16))
        if bias:
            self.register_buffer("bias", torch.zeros(out_features, dtype=torch.bfloat16))
        else:
            self.bias = None

    @classmethod
    @torch.no_grad()
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        group_size: int = 128,
        inner_k_tiles: int = 2,
        keep_prefill_dequant: bool = True,
    ) -> "OrreryInt4Linear":
        from torchao.quantization.quant_primitives import (
            MappingType,
            _choose_qparams_affine_tinygemm,
            _quantize_affine_tinygemm,
        )
        from torchao.quantization.utils import pack_tinygemm_scales_and_zeros

        w = linear.weight.detach().to(torch.bfloat16).contiguous()
        N, K = w.shape
        assert K % group_size == 0 and N % 8 == 0, f"INT4 requires K%{group_size}==0 and N%8==0, got {(N, K)}"
        mod = cls(K, N, group_size=group_size, bias=(linear.bias is not None)).to(w.device)

        scale, zero_point = _choose_qparams_affine_tinygemm(
            w,
            mapping_type=MappingType.ASYMMETRIC,
            block_size=(1, group_size),
            target_dtype=torch.int32,
            quant_min=0,
            quant_max=15,
            scale_dtype=torch.bfloat16,
            zero_point_dtype=torch.bfloat16,
        )
        int_data = _quantize_affine_tinygemm(
            w,
            [1, group_size],
            scale,
            zero_point,
            torch.int32,
            quant_min=0,
            quant_max=15,
        )
        # Pack into uint8 (high nibble = even, low nibble = odd — exact tinygemm convention)
        w_u8 = ((int_data[:, ::2] << 4) | int_data[:, 1::2]).to(torch.uint8).contiguous()
        mod.w_packed = torch.ops.aten._convert_weight_to_int4pack(w_u8, inner_k_tiles)
        scale_2d = scale.reshape(N, -1).contiguous()
        zp_2d = zero_point.reshape(N, -1).contiguous()
        mod.scale_and_zero = pack_tinygemm_scales_and_zeros(scale_2d, zp_2d, torch.bfloat16).contiguous()
        if keep_prefill_dequant:
            # Keep raw uint8 + scale/zero for fast BF16 prefill dequant (only 0.5 GB extra on 1B, or off for low-VRAM!)
            mod.w_raw_u8 = w_u8
            mod.w_scale = scale_2d
            mod.w_zero = zp_2d
        if linear.bias is not None:
            mod.bias = linear.bias.detach().to(torch.bfloat16).contiguous()
        return mod

    def _dequant_bf16(self) -> torch.Tensor:
        return triton_dequant_int4_to_bf16(self.w_raw_u8, self.w_scale, self.w_zero, group_size=self.group_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, self.in_features).to(torch.bfloat16).contiguous()
        M = x2d.shape[0]
        if M <= 16 or self.w_raw_u8.numel() == 0:
            y = torch.ops.aten._weight_int4pack_mm(x2d, self.w_packed, self.group_size, self.scale_and_zero)
        else:
            # Fast dequant + cuBLAS BF16 GEMM avoids tinygemm's 5x prefill slowdown
            w_bf16 = self._dequant_bf16()
            y = F.linear(x2d, w_bf16)
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*orig_shape[:-1], self.out_features)


class OrreryNVFP4Linear(nn.Module):
    """Blackwell native NVFP4 (float4_e2m1fn_x2 + e4m3fn block-16) inference linear.

    Uses ONE single 0.5625 B/param weight layout:
      - Prefill (M >= 32) & batched M >= 16: fused Triton quant+swizzle + `torch._scaled_mm` (~640 TFLOPS!)
      - Decode (M <= 16): choice of Triton Split-K W4A16-NVFP4 GEMV (BF16 activations, higher quality!)
        or direct `torch._scaled_mm` NVFP4 W4A4 (`13-28 us`, fastest batched M=8/16!).
    """

    def __init__(self, in_features: int, out_features: int, *, bias: bool = False, decode_w4a16: bool = True):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.decode_w4a16 = bool(decode_w4a16)
        self.register_buffer("w_q_u8", torch.empty((out_features, in_features // 2), dtype=torch.uint8))
        self.register_buffer("w_s_lin", torch.empty((out_features, in_features // 16), dtype=torch.float8_e4m3fn))
        self.register_buffer("w_s_blk", torch.empty((1,), dtype=torch.float8_e4m3fn))
        self.register_buffer("w_global_scale", torch.ones((), dtype=torch.float32))
        self.register_buffer("_amax_i32", torch.zeros((1,), dtype=torch.int32), persistent=False)
        if bias:
            self.register_buffer("bias", torch.zeros(out_features, dtype=torch.bfloat16))
        else:
            self.bias = None
        if out_features >= 16384:
            self._split_k = 1
            self._bn_m1 = 64
            self._nw_m1 = 8
        elif out_features >= 8192:
            self._split_k = 2
            self._bn_m1 = 64
            self._nw_m1 = 8
        else:
            self._split_k = 4
            self._bn_m1 = 32
            self._nw_m1 = 4
        self._part_cache: dict[int, torch.Tensor] = {}

    @classmethod
    @torch.no_grad()
    def from_linear(cls, linear: nn.Linear, *, decode_w4a16: bool = True) -> "OrreryNVFP4Linear":
        from torchao.prototype.mx_formats.nvfp4_tensor import nvfp4_quantize, per_tensor_amax_to_scale
        from torchao.prototype.mx_formats.utils import to_blocked

        w = linear.weight.detach().to(torch.bfloat16).contiguous()
        N, K = w.shape
        assert K % 64 == 0 and N % 16 == 0, f"NVFP4 requires K%64==0 and N%16==0, got {(N, K)}"
        mod = cls(K, N, bias=(linear.bias is not None), decode_w4a16=decode_w4a16).to(w.device)

        g_amax = w.float().abs().amax().clamp(min=1e-12)
        g_scale = per_tensor_amax_to_scale(g_amax).reshape(())
        ws_lin, wq_u8 = nvfp4_quantize(w, block_size=16, per_tensor_scale=g_scale)
        ws_blk = to_blocked(ws_lin.contiguous()).contiguous()

        mod.w_q_u8 = wq_u8.contiguous()
        mod.w_s_lin = ws_lin.contiguous()
        mod.w_s_blk = ws_blk
        mod.w_global_scale = g_scale.to(torch.float32)
        if linear.bias is not None:
            mod.bias = linear.bias.detach().to(torch.bfloat16).contiguous()
        return mod

    def _get_part(self, M: int, device: torch.device) -> torch.Tensor:
        p = self._part_cache.get(M)
        if p is None or p.device != device:
            p = torch.empty((self._split_k, M, self.out_features), dtype=torch.float32, device=device)
            self._part_cache[M] = p
        return p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, self.in_features).to(torch.bfloat16).contiguous()
        M = x2d.shape[0]
        if M == 1 and self.decode_w4a16 and self.in_features % 128 == 0:
            sk = self._split_k
            bn = self._bn_m1
            nw = self._nw_m1
            out = torch.empty((1, self.out_features), dtype=torch.bfloat16, device=x2d.device)
            if sk == 1:
                _nvfp4_w4a16_splitk_gemv_kernel[(triton.cdiv(self.out_features, bn), 1)](
                    x2d,
                    self.w_q_u8,
                    self.w_s_lin,
                    self.w_global_scale,
                    out,
                    self.w_q_u8.stride(0),
                    self.w_s_lin.stride(0),
                    0,
                    N=self.out_features,
                    K=self.in_features,
                    BLOCK_N=bn,
                    SPLIT_K=1,
                    num_warps=nw,
                )
            else:
                part = self._get_part(1, x2d.device)
                _nvfp4_w4a16_splitk_gemv_kernel[(triton.cdiv(self.out_features, bn), sk)](
                    x2d,
                    self.w_q_u8,
                    self.w_s_lin,
                    self.w_global_scale,
                    part,
                    self.w_q_u8.stride(0),
                    self.w_s_lin.stride(0),
                    part.stride(0),
                    N=self.out_features,
                    K=self.in_features,
                    BLOCK_N=bn,
                    SPLIT_K=sk,
                    num_warps=nw,
                )
                _splitk_reduce_kernel[(triton.cdiv(self.out_features, 256), 1)](
                    part, out, part.stride(0), part.stride(1), out.stride(0), N=self.out_features, SPLIT_K=sk, BLOCK_N=256, num_warps=4
                )
            y = out
            if self.bias is not None:
                y = y + self.bias
            return y.reshape(*orig_shape[:-1], self.out_features)
        else:
            # Zero-copy 3-kernel Blackwell W4A4 Tensor Core path (fused absmax + quant+swizzle + in-place post-scale!)
            amax_f32 = triton_bf16_absmax(x2d, self._amax_i32)
            xq_fp4, sa_blk = triton_bf16_to_nvfp4_blocked(x2d, global_scale=amax_f32, from_amax=True)
            w_fp4_t = self.w_q_u8.view(torch.float4_e2m1fn_x2).t()
            y = torch._scaled_mm(xq_fp4, w_fp4_t, scale_a=sa_blk, scale_b=self.w_s_blk, out_dtype=torch.bfloat16)
            if isinstance(y, tuple):
                y = y[0]
            numel = y.numel()
            blk = 4096 if numel >= 65536 else 1024
            has_bias = self.bias is not None
            b_ptr = self.bias if has_bias else y
            _nvfp4_post_scale_inplace_kernel[(triton.cdiv(numel, blk),)](
                y,
                amax_f32,
                self.w_global_scale,
                b_ptr,
                N=self.out_features,
                NUMEL=numel,
                HAS_BIAS=has_bias,
                BLOCK=blk,
                num_warps=8 if blk == 4096 else 4,
            )
            return y.reshape(*orig_shape[:-1], self.out_features)


QUANT_MODES = ("bf16", "fp8_tw", "mxfp8", "int4", "nvfp4", "nvfp4_w4a4")
CLI_LOW_PRECISION_DTYPES = ("fp8", "mxfp8", "int4", "nvfp4")
CLI_DTYPE_TO_QUANT_MODE = {
    "fp8": "fp8_tw",
    "mxfp8": "mxfp8",
    "int4": "int4",
    "nvfp4": "nvfp4",
}
_QUANTIZED_MODULE_TYPES = (OrreryFP8Linear, OrreryMXFP8Linear, OrreryInt4Linear, OrreryNVFP4Linear)


@torch.no_grad()
def quantize_model_for_inference(
    model: nn.Module,
    mode: str,
    *,
    quantize_lm_head: bool = False,
    keep_int4_prefill_dequant: bool = True,
) -> dict[str, Any]:
    """Convert eligible transformer Linear layers (after fusing QKV/GateUp) to Blackwell low-precision modules.

    Keeps `embed_tokens`, `RMSNorm`, `RotaryEmbedding`, `value_lam`, and (unless `quantize_lm_head=True`)
    `lm_head` in BF16/FP32. When `quantize_lm_head=True`, `embed_tokens` stays BF16 while `lm_head` gets an
    independent quantized weight (breaking weight tying cleanly for fast decode vocab projection!).
    """
    if mode not in QUANT_MODES:
        raise ValueError(f"Unknown quant mode {mode!r}; expected one of {QUANT_MODES}")
    if mode == "bf16":
        return {"mode": "bf16", "converted_layers": 0}

    if hasattr(model, "fuse_projections"):
        model.fuse_projections()

    eligible_leaf_names = {"qkv_proj", "q_proj", "k_proj", "v_proj", "o_proj", "gate_up_proj", "gate_proj", "up_proj", "down_proj"}
    converted = 0

    def _convert_linear(lin: nn.Linear) -> nn.Module:
        if mode == "fp8_tw":
            return OrreryFP8Linear.from_linear(lin)
        if mode == "mxfp8":
            return OrreryMXFP8Linear.from_linear(lin)
        if mode == "int4":
            return OrreryInt4Linear.from_linear(lin, group_size=128, inner_k_tiles=2, keep_prefill_dequant=keep_int4_prefill_dequant)
        if mode == "nvfp4":
            return OrreryNVFP4Linear.from_linear(lin, decode_w4a16=True)
        if mode == "nvfp4_w4a4":
            return OrreryNVFP4Linear.from_linear(lin, decode_w4a16=False)
        raise ValueError(mode)

    has_delta_head = getattr(model, "delta_head", None) is not None
    for parent_name, parent in list(model.named_modules()):
        for child_name, child in list(parent._modules.items()):
            if not isinstance(child, nn.Linear):
                continue
            is_head = (parent_name == "" and child_name == "lm_head")
            if is_head and (not quantize_lm_head or has_delta_head):
                continue
            if not is_head and child_name not in eligible_leaf_names:
                continue
            if child.in_features % 128 != 0 or child.out_features % 16 != 0:
                continue
            parent._modules[child_name] = _convert_linear(child)
            converted += 1

    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return {"mode": mode, "converted_layers": converted, "quantize_lm_head": bool(quantize_lm_head and not has_delta_head)}


def configure_cuda_inference(
    model: nn.Module,
    device: torch.device,
    dtype: str,
    *,
    quantize_lm_head: bool = False,
    use_fast_inference: bool = True,
) -> dict[str, Any]:
    """Apply CUDA fast inference and/or low-precision quantization without silent fallbacks.

    - Rejects low-precision `dtype` (`fp8`, `mxfp8`, `int4`, `nvfp4`) on non-CUDA devices.
    - When `use_fast_inference=True` and the model is eligible, enables `OrreryFastInferenceEngine`
      (and applies requested quantization).
    - When `use_fast_inference=False` OR the model architecture is ineligible for the fast engine
      (e.g. MoE / DeltaNet / Engram), ALWAYS applies requested low-precision quantization via
      `quantize_model_for_inference()` (with `low_precision.pack_large_linears` fallback for MoE INT4).
    - Raises `RuntimeError` if an explicitly requested low-precision `dtype` quantizes zero layers.
    """
    dev = torch.device(device)
    quant_mode = CLI_DTYPE_TO_QUANT_MODE.get(dtype)
    if quant_mode is not None and dev.type != "cuda":
        raise ValueError(f"--dtype {dtype} requires --device cuda")
    if dev.type != "cuda":
        return {"fast_inference": False, "quant": None}

    if use_fast_inference and hasattr(model, "enable_fast_inference") and is_fast_engine_eligible(model):
        try:
            res = model.enable_fast_inference(dtype=quant_mode, quantize_lm_head=quantize_lm_head)
            qinfo = res.get("quant")
            if quant_mode is not None and (not qinfo or int(qinfo.get("converted_layers", 0)) <= 0):
                raise RuntimeError(f"Requested --dtype {dtype} quantized 0 layers on this model.")
            return {"fast_inference": True, "quant": qinfo}
        except RuntimeError as exc:
            # Allow graceful fallback to eager + quantization only if Triton itself is unavailable.
            if "requires Triton" not in str(exc):
                raise

    if quant_mode is not None:
        try:
            qinfo = quantize_model_for_inference(model, quant_mode, quantize_lm_head=quantize_lm_head)
        except ImportError as exc:
            if dtype == "int4":
                raise ValueError("For INT4, install torchao==0.18.0 in the Torch environment.") from exc
            raise
        if int(qinfo.get("converted_layers", 0)) == 0:
            if dtype == "int4":
                try:
                    import torchao.quantization  # noqa: F401
                except ImportError as exc:
                    raise ValueError("For INT4, install torchao==0.18.0 in the Torch environment.") from exc
                from low_precision import pack_large_linears

                packed = pack_large_linears(model, dev)
                qinfo = {"mode": "int4", "converted_layers": int(packed) if isinstance(packed, int) else -1, "fallback": "pack_large_linears"}
            else:
                raise RuntimeError(f"Requested --dtype {dtype} quantized 0 layers on this model.")
        return {"fast_inference": False, "quant": qinfo}

    return {"fast_inference": False, "quant": None}


# ======================================================================================
# 4. Static KV Cache & CUDA-Graph Decode Engine for OrreryForCausalLM
# ======================================================================================
class StaticOrreryCache:
    """Fixed-shape pre-allocated GPU KV cache for zero-allocation CUDA-Graph autoregressive decode."""

    def __init__(
        self,
        num_layers: int,
        batch_size: int,
        num_kv_heads: int,
        max_seq_len: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
        *,
        num_heads: int = 16,
        num_splits: int | None = None,
    ):
        self.num_layers = int(num_layers)
        self.batch_size = int(batch_size)
        self.num_kv_heads = int(num_kv_heads)
        self.num_heads = int(num_heads)
        self.max_seq_len = int(max_seq_len)
        self.head_dim = int(head_dim)
        self.dtype = dtype
        self.device = device
        # Adaptive split-K: fill ~64+ blocks across 70 SMs without over-splitting at large batch sizes!
        if num_splits is None:
            target_blocks = 64
            raw_splits = max(1, target_blocks // max(1, batch_size * num_kv_heads))
            # Round down to power of 2 in {1, 2, 4, 8, 16}
            p = 1
            while p * 2 <= min(16, raw_splits):
                p *= 2
            self.num_splits = p
        else:
            self.num_splits = int(num_splits)

        self.k_cache: list[torch.Tensor] = [
            torch.empty((batch_size, num_kv_heads, max_seq_len, head_dim), dtype=dtype, device=device)
            for _ in range(num_layers)
        ]
        self.v_cache: list[torch.Tensor] = [
            torch.empty((batch_size, num_kv_heads, max_seq_len, head_dim), dtype=dtype, device=device)
            for _ in range(num_layers)
        ]
        self.decode_pos = torch.zeros((2 * batch_size,), dtype=torch.int32, device=device)
        self.kv_start = torch.zeros((batch_size,), dtype=torch.int32, device=device)
        self.kv_end = torch.zeros((batch_size,), dtype=torch.int32, device=device)
        self.has_left_pad: bool = False

        if self.num_splits > 1:
            self.mid_o = torch.empty((batch_size, num_heads, self.num_splits, head_dim), dtype=torch.float32, device=device)
            self.mid_lse = torch.empty((batch_size, num_heads, self.num_splits), dtype=torch.float32, device=device)
        else:
            self.mid_o = None
            self.mid_lse = None

    def reset_for_prefill(self, prompt_len: int, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        B = self.batch_size
        dev = self.device
        if attention_mask is None:
            self.has_left_pad = False
            self.kv_start.zero_()
            self.kv_end.fill_(prompt_len)
            self.decode_pos[:B].fill_(prompt_len)
            self.decode_pos[B:].fill_(prompt_len)
            pos_1d = torch.arange(prompt_len, dtype=torch.int32, device=dev)
            return pos_1d.unsqueeze(0).expand(B, prompt_len).contiguous()

        am = attention_mask.to(device=dev)
        valid_len = am.sum(dim=1, dtype=torch.int32)
        left_pad = prompt_len - valid_len
        self.has_left_pad = True
        self.kv_start.copy_(left_pad)
        self.kv_end.fill_(prompt_len)
        self.decode_pos[:B].fill_(prompt_len)
        self.decode_pos[B:].copy_(valid_len)
        rope_pos = (am.to(torch.int32).cumsum(dim=1) - 1).clamp_(min=0).contiguous()
        return rope_pos


def is_fast_engine_eligible(model: nn.Module) -> bool:
    """True when `model` is a linear pure-GQA OrreryForCausalLM without MoE/Engram/DeltaNet/recursion."""
    cfg = getattr(model, "config", None)
    if cfg is None:
        return False
    inner = getattr(model, "model", None)
    if inner is None or not hasattr(inner, "trunk"):
        return False
    if len(inner.prelude) != 0 or len(inner.coda) != 0:
        return False
    if int(getattr(cfg, "num_recursions", 1)) != 1:
        return False
    if getattr(inner, "engram", None) is not None:
        return False
    if getattr(inner, "pkm", None) is not None or getattr(inner, "adaptive_loop", None) is not None:
        return False
    if getattr(inner, "smear", None) is not None or getattr(inner, "unet_skip_gates", None) is not None:
        return False
    if getattr(inner, "value_embeds", None) is not None or getattr(inner, "loop_cond", None) is not None:
        return False
    if getattr(inner, "mor_router", None) is not None or getattr(inner, "value_res_gate", None) is not None:
        return False
    if getattr(inner, "embed_norm", None) is not None:
        return False
    if getattr(model, "delta_head", None) is not None:
        return False
    if int(getattr(cfg, "num_experts", 1)) != 1:
        return False
    if str(getattr(cfg, "mlp_act", "swiglu")) != "swiglu":
        return False
    for blk in inner.trunk:
        if getattr(blk, "layer_type", None) != "gqa":
            return False
        if getattr(blk.mixer, "attn_gate", None) is not None or getattr(blk.mixer, "kv_conv", None) is not None:
            return False
    return True


class OrreryFastInferenceEngine:
    """Fused-Triton + Static-KV-Cache + Whole-Step CUDA-Graph inference engine for OrreryForCausalLM."""

    def __init__(
        self,
        model: nn.Module,
        *,
        max_seq_len: int = 2304,
        use_cuda_graph: bool = True,
        num_splits: int | None = None,
    ):
        if not _HAS_TRITON:
            raise RuntimeError("OrreryFastInferenceEngine requires Triton on CUDA.")
        if not is_fast_engine_eligible(model):
            raise ValueError("Model architecture is not eligible for OrreryFastInferenceEngine.")

        self.model = model
        self.inner = model.model
        self.cfg = model.config
        self.device = self.inner.embed_tokens.weight.device
        self.dtype = self.inner.embed_tokens.weight.dtype
        self.max_seq_len = int(max_seq_len)
        self.use_cuda_graph = bool(use_cuda_graph)
        self.num_splits = num_splits
        self.use_triton_bf16_gemv = True

        if hasattr(model, "fuse_projections"):
            model.fuse_projections()

        self.layers = list(self.inner.trunk)
        self.num_layers = len(self.layers)
        self.hidden_size = int(self.cfg.hidden_size)
        self.intermediate_size = int(self.cfg.intermediate_size)
        self.num_heads = int(self.cfg.num_attention_heads)
        self.num_kv_heads = int(self.cfg.num_key_value_heads)
        self.head_dim = int(self.cfg.head_dim)
        self.gqa_group = self.num_heads // self.num_kv_heads
        self.sm_scale = 1.0 / math.sqrt(self.head_dim)
        self.rms_eps = float(self.cfg.rms_norm_eps)
        self.softcap = float(getattr(self.cfg, "logit_softcap", 0.0))
        self.use_vres = bool(getattr(self.cfg, "attn_value_residual", False))

        rope = self.inner.rotary_emb
        rope._ensure_cache(self.max_seq_len, device=self.device)
        self.cos_table = rope._cos_cache[: self.max_seq_len].to(dtype=self.dtype).contiguous()
        self.sin_table = rope._sin_cache[: self.max_seq_len].to(dtype=self.dtype).contiguous()

        self._refresh_layer_refs()
        self._dummy_lam = torch.zeros(1, dtype=torch.float32, device=self.device)
        self._caches: dict[int, StaticOrreryCache] = {}
        self._graphs: dict[tuple[int, bool], dict[str, Any]] = {}

    def _refresh_layer_refs(self) -> None:
        self._attn_norm_w = [blk.attn_norm.weight for blk in self.layers]
        self._ffn_norm_w = [blk.ffn_norm.weight for blk in self.layers]
        self._q_norm_w = [blk.mixer.q_norm.weight for blk in self.layers]
        self._k_norm_w = [blk.mixer.k_norm.weight for blk in self.layers]
        self._qkv_proj = [blk.mixer.qkv_proj for blk in self.layers]
        self._o_proj = [blk.mixer.o_proj for blk in self.layers]
        self._gate_up_proj = [blk.ffn.ffn.gate_up_proj for blk in self.layers]
        self._down_proj = [blk.ffn.ffn.down_proj for blk in self.layers]
        self._vres_role = [blk.mixer.vres_role for blk in self.layers]
        self._value_lam = [blk.mixer.value_lam for blk in self.layers]
        self._final_norm_w = self.inner.norm.weight

    def _get_cache(self, batch_size: int) -> StaticOrreryCache:
        cache = self._caches.get(batch_size)
        if cache is None:
            cache = StaticOrreryCache(
                num_layers=self.num_layers,
                batch_size=batch_size,
                num_kv_heads=self.num_kv_heads,
                max_seq_len=self.max_seq_len,
                head_dim=self.head_dim,
                dtype=self.dtype,
                device=self.device,
                num_heads=self.num_heads,
                num_splits=self.num_splits,
            )
            self._caches[batch_size] = cache
        return cache

    def _decode_step_impl(
        self,
        token_ids: torch.Tensor,
        cache: StaticOrreryCache,
        buffers: dict[str, torch.Tensor],
        has_left_pad: bool,
    ) -> torch.Tensor:
        B = cache.batch_size
        H_Q = self.num_heads
        H_KV = self.num_kv_heads
        D = self.head_dim
        G = self.gqa_group
        G_PAD = max(16, triton.next_power_of_2(G))
        BLOCK_N = 64

        h = buffers["h"]
        normed = buffers["normed"]
        q_buf = buffers["q"]
        attn_out_4d = buffers["attn_out"]
        v_first = buffers["v_first"]
        swiglu_buf = buffers["swiglu"]
        qkv_out_buf = buffers["qkv_out"]
        o_out_buf = buffers["o_out"]
        gu_out_buf = buffers["gu_out"]
        down_out_buf = buffers["down_out"]
        part_max = buffers["part_max"]
        use_tgemv = self.use_triton_bf16_gemv and self.dtype == torch.bfloat16 and B <= 16

        h.copy_(self.inner.embed_tokens(token_ids))
        triton_rmsnorm(h, self._attn_norm_w[0], self.rms_eps, out=normed)
        cache.kv_end.add_(1)

        grid_qk = (B, H_Q + 2 * H_KV)
        use_split = cache.num_splits > 1
        grid_s1 = (B * H_KV, cache.num_splits) if use_split else (B * H_KV,)
        grid_s2 = (B * H_Q,)

        for i in range(self.num_layers):
            qkv_mod = self._qkv_proj[i]
            if use_tgemv and type(qkv_mod) is nn.Linear and qkv_mod.bias is None:
                bn, bk, sk, nw = (64, 128, 4, 8) if B == 1 else (64 if B <= 8 else 32, 64, 4, 4)
                part_v = part_max[:sk, :, : qkv_mod.out_features]
                qkv = triton_bf16_splitk_linear(normed, qkv_mod.weight, part_v, qkv_out_buf, block_n=bn, block_k=bk, split_k=sk, num_warps=nw)
            else:
                qkv = qkv_mod(normed)

            if not self.use_vres or self._vres_role[i] is None:
                vres_mode = 0
                lam_ptr = self._dummy_lam
            elif self._vres_role[i] == "first":
                vres_mode = 1
                lam_ptr = self._dummy_lam
            else:
                vres_mode = 2
                lam_ptr = self._value_lam[i]

            kc = cache.k_cache[i]
            vc = cache.v_cache[i]
            _qknorm_rope_vres_kv_kernel[grid_qk](
                qkv,
                self._q_norm_w[i],
                self._k_norm_w[i],
                self.cos_table,
                self.sin_table,
                cache.decode_pos,
                q_buf,
                kc,
                vc,
                v_first,
                lam_ptr,
                qkv.stride(0),
                qkv.stride(1),
                self.cos_table.stride(0),
                q_buf.stride(0),
                q_buf.stride(1),
                q_buf.stride(2),
                kc.stride(0),
                kc.stride(1),
                kc.stride(2),
                v_first.stride(0),
                v_first.stride(1),
                v_first.stride(2),
                1,
                H_Q=H_Q,
                H_KV=H_KV,
                HEAD_DIM=D,
                HALF_DIM=D // 2,
                eps=self.rms_eps,
                IS_DECODE=True,
                VRES_MODE=vres_mode,
                num_warps=4,
            )

            if use_split:
                _gqa_flash_decode_stage1_kernel[grid_s1](
                    q_buf,
                    kc,
                    vc,
                    cache.kv_start,
                    cache.kv_end,
                    cache.mid_o,
                    cache.mid_lse,
                    q_buf.stride(0),
                    q_buf.stride(1),
                    kc.stride(0),
                    kc.stride(1),
                    kc.stride(2),
                    cache.mid_o.stride(0),
                    cache.mid_o.stride(1),
                    cache.mid_o.stride(2),
                    cache.mid_lse.stride(0),
                    cache.mid_lse.stride(1),
                    self.sm_scale,
                    H_KV=H_KV,
                    G=G,
                    G_PAD=G_PAD,
                    HEAD_DIM=D,
                    BLOCK_N=BLOCK_N,
                    NUM_SPLITS=cache.num_splits,
                    HAS_START=has_left_pad,
                    num_warps=4,
                )
                _gqa_flash_decode_stage2_kernel[grid_s2](
                    cache.mid_o,
                    cache.mid_lse,
                    attn_out_4d,
                    cache.mid_o.stride(0),
                    cache.mid_o.stride(1),
                    cache.mid_o.stride(2),
                    cache.mid_lse.stride(0),
                    cache.mid_lse.stride(1),
                    attn_out_4d.stride(0),
                    attn_out_4d.stride(1),
                    H_Q=H_Q,
                    HEAD_DIM=D,
                    NUM_SPLITS=cache.num_splits,
                    num_warps=4,
                )
            else:
                _gqa_flash_decode_single_kernel[grid_s1](
                    q_buf,
                    kc,
                    vc,
                    cache.kv_start,
                    cache.kv_end,
                    attn_out_4d,
                    q_buf.stride(0),
                    q_buf.stride(1),
                    kc.stride(0),
                    kc.stride(1),
                    kc.stride(2),
                    attn_out_4d.stride(0),
                    attn_out_4d.stride(1),
                    self.sm_scale,
                    H_KV=H_KV,
                    G=G,
                    G_PAD=G_PAD,
                    HEAD_DIM=D,
                    BLOCK_N=BLOCK_N,
                    HAS_START=has_left_pad,
                    num_warps=4,
                )

            o_mod = self._o_proj[i]
            attn_in = attn_out_4d.view(B, 1, H_Q * D)
            if use_tgemv and type(o_mod) is nn.Linear and o_mod.bias is None:
                bn, bk, sk, nw = (16, 128, 4, 4) if B == 1 else (32, 64, 4, 4)
                part_v = part_max[:sk, :, : o_mod.out_features]
                o_out = triton_bf16_splitk_linear(attn_in, o_mod.weight, part_v, o_out_buf, block_n=bn, block_k=bk, split_k=sk, num_warps=nw)
            else:
                o_out = o_mod(attn_in)
            triton_residual_rmsnorm(h, o_out, self._ffn_norm_w[i], self.rms_eps, h_out=h, y_out=normed)

            gu_mod = self._gate_up_proj[i]
            if use_tgemv and type(gu_mod) is nn.Linear and gu_mod.bias is None:
                bn, bk, sk, nw = (64, 128, 4, 8) if B == 1 else (64 if B <= 8 else 32, 64, 4, 4)
                part_v = part_max[:sk, :, : gu_mod.out_features]
                gu = triton_bf16_splitk_linear(normed, gu_mod.weight, part_v, gu_out_buf, block_n=bn, block_k=bk, split_k=sk, num_warps=nw)
            else:
                gu = gu_mod(normed)
            triton_swiglu(gu, out=swiglu_buf)

            down_mod = self._down_proj[i]
            if use_tgemv and type(down_mod) is nn.Linear and down_mod.bias is None:
                bn, bk, sk, nw = (32, 128, 4, 4) if B == 1 else (64, 64, 4, 4)
                part_v = part_max[:sk, :, : down_mod.out_features]
                ffn_out = triton_bf16_splitk_linear(swiglu_buf, down_mod.weight, part_v, down_out_buf, block_n=bn, block_k=bk, split_k=sk, num_warps=nw)
            else:
                ffn_out = down_mod(swiglu_buf)

            next_norm_w = self._attn_norm_w[i + 1] if (i + 1) < self.num_layers else self._final_norm_w
            triton_residual_rmsnorm(h, ffn_out, next_norm_w, self.rms_eps, h_out=h, y_out=normed)

        cache.decode_pos.add_(1)

        logits = self.model.lm_head(normed)
        if self.softcap > 0.0:
            logits = self.softcap * torch.tanh(logits / self.softcap)
        return logits

    def _get_or_capture_graph(self, batch_size: int, has_left_pad: bool) -> dict[str, Any]:
        key = (batch_size, has_left_pad)
        entry = self._graphs.get(key)
        if entry is not None:
            return entry

        cache = self._get_cache(batch_size)
        qkv_dim = (self.num_heads + 2 * self.num_kv_heads) * self.head_dim
        gu_dim = 2 * self.intermediate_size
        max_proj_out = max(qkv_dim, self.hidden_size, gu_dim)
        buffers = {
            "h": torch.empty((batch_size, 1, self.hidden_size), dtype=self.dtype, device=self.device),
            "normed": torch.empty((batch_size, 1, self.hidden_size), dtype=self.dtype, device=self.device),
            "q": torch.empty((batch_size, self.num_heads, 1, self.head_dim), dtype=self.dtype, device=self.device),
            "attn_out": torch.empty((batch_size, self.num_heads, self.head_dim), dtype=self.dtype, device=self.device),
            "v_first": torch.empty((batch_size, self.num_kv_heads, 1, self.head_dim), dtype=self.dtype, device=self.device),
            "swiglu": torch.empty((batch_size, 1, self.intermediate_size), dtype=self.dtype, device=self.device),
            "qkv_out": torch.empty((batch_size, 1, qkv_dim), dtype=self.dtype, device=self.device),
            "o_out": torch.empty((batch_size, 1, self.hidden_size), dtype=self.dtype, device=self.device),
            "gu_out": torch.empty((batch_size, 1, gu_dim), dtype=self.dtype, device=self.device),
            "down_out": torch.empty((batch_size, 1, self.hidden_size), dtype=self.dtype, device=self.device),
            "part_max": torch.empty((8, batch_size, max_proj_out), dtype=torch.float32, device=self.device),
        }
        static_in_tok = torch.zeros((batch_size, 1), dtype=torch.long, device=self.device)
        static_out_logits = torch.empty((batch_size, 1, int(self.cfg.vocab_size)), dtype=self.dtype, device=self.device)
        static_next_tok = torch.empty((batch_size, 1), dtype=torch.long, device=self.device)

        cap_pos = min(16, max(0, cache.max_seq_len - 1))
        saved_pos = cache.decode_pos.clone()
        saved_start = cache.kv_start.clone()
        saved_end = cache.kv_end.clone()
        saved_k = [kc[:, :, cap_pos : cap_pos + 1, :].clone() for kc in cache.k_cache]
        saved_v = [vc[:, :, cap_pos : cap_pos + 1, :].clone() for vc in cache.v_cache]

        try:
            cache.kv_start.zero_()
            cache.kv_end.fill_(cap_pos)
            cache.decode_pos[:batch_size].fill_(cap_pos)
            cache.decode_pos[batch_size:].fill_(cap_pos)

            if self.use_cuda_graph:
                s = torch.cuda.Stream(device=self.device)
                s.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(s):
                    for _ in range(3):
                        cache.kv_end.fill_(cap_pos)
                        cache.decode_pos[:batch_size].fill_(cap_pos)
                        cache.decode_pos[batch_size:].fill_(cap_pos)
                        logits = self._decode_step_impl(static_in_tok, cache, buffers, has_left_pad)
                        static_out_logits.copy_(logits)
                        torch.argmax(static_out_logits, dim=-1, out=static_next_tok)
                torch.cuda.current_stream(self.device).wait_stream(s)
                torch.cuda.synchronize(self.device)

                cache.kv_end.fill_(cap_pos)
                cache.decode_pos[:batch_size].fill_(cap_pos)
                cache.decode_pos[batch_size:].fill_(cap_pos)

                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    logits = self._decode_step_impl(static_in_tok, cache, buffers, has_left_pad)
                    static_out_logits.copy_(logits)
                    torch.argmax(static_out_logits, dim=-1, out=static_next_tok)
            else:
                g = None
        finally:
            for kc, sk in zip(cache.k_cache, saved_k):
                kc[:, :, cap_pos : cap_pos + 1, :].copy_(sk)
            for vc, sv in zip(cache.v_cache, saved_v):
                vc[:, :, cap_pos : cap_pos + 1, :].copy_(sv)
            cache.decode_pos.copy_(saved_pos)
            cache.kv_start.copy_(saved_start)
            cache.kv_end.copy_(saved_end)

        entry = {
            "graph": g,
            "buffers": buffers,
            "static_in_tok": static_in_tok,
            "static_out_logits": static_out_logits,
            "static_next_tok": static_next_tok,
        }
        self._graphs[key] = entry
        return entry

    @torch.inference_mode()
    def prefill(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        logits_to_keep: int = 1,
    ) -> tuple[torch.Tensor, StaticOrreryCache]:
        """Fast prefill populating the static KV cache, using fused Triton ops + hoisted CUDNN SDPA."""
        from torch.nn.attention import SDPBackend, sdpa_kernel

        B, T = int(input_ids.shape[0]), int(input_ids.shape[1])
        if T > self.max_seq_len:
            raise ValueError(f"Prompt length {T} exceeds engine max_seq_len={self.max_seq_len}")
        cache = self._get_cache(B)
        eff_mask = attention_mask
        rope_pos = cache.reset_for_prefill(T, eff_mask)

        H_Q = self.num_heads
        H_KV = self.num_kv_heads
        D = self.head_dim

        h = self.inner.embed_tokens(input_ids)
        normed = triton_rmsnorm(h, self._attn_norm_w[0], self.rms_eps)
        q_buf = torch.empty((B, H_Q, T, D), dtype=self.dtype, device=self.device)
        v_first = (
            torch.empty((B, H_KV, T, D), dtype=self.dtype, device=self.device)
            if self.use_vres
            else torch.empty((1, 1, 1, 1), dtype=self.dtype, device=self.device)
        )
        sw_buf = torch.empty((B, T, self.intermediate_size), dtype=self.dtype, device=self.device)

        sdpa_mask: torch.Tensor | None = None
        if eff_mask is not None:
            idx = torch.arange(T, device=self.device)
            causal = (idx.unsqueeze(0) <= idx.unsqueeze(1)).unsqueeze(0).unsqueeze(0)
            key_valid = eff_mask.to(device=self.device).bool().unsqueeze(1).unsqueeze(2)
            sdpa_mask = causal & key_valid
            has_any = sdpa_mask.any(dim=-1, keepdim=True)
            diag = (idx.unsqueeze(0) == idx.unsqueeze(1)).unsqueeze(0).unsqueeze(0)
            sdpa_mask = sdpa_mask | (~has_any & diag)

        grid_qk = (B * T, H_Q + 2 * H_KV)
        backends = [SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
        enable_gqa = self.gqa_group > 1

        # Hoist sdpa_kernel context manager OUTSIDE the 20-layer loop!
        with sdpa_kernel(backends, set_priority=True):
            for i in range(self.num_layers):
                qkv = self._qkv_proj[i](normed)
                if not self.use_vres or self._vres_role[i] is None:
                    vres_mode = 0
                    lam_ptr = self._dummy_lam
                elif self._vres_role[i] == "first":
                    vres_mode = 1
                    lam_ptr = self._dummy_lam
                else:
                    vres_mode = 2
                    lam_ptr = self._value_lam[i]

                kc = cache.k_cache[i]
                vc = cache.v_cache[i]
                _qknorm_rope_vres_kv_kernel[grid_qk](
                    qkv,
                    self._q_norm_w[i],
                    self._k_norm_w[i],
                    self.cos_table,
                    self.sin_table,
                    rope_pos,
                    q_buf,
                    kc,
                    vc,
                    v_first,
                    lam_ptr,
                    qkv.stride(0),
                    qkv.stride(1),
                    self.cos_table.stride(0),
                    q_buf.stride(0),
                    q_buf.stride(1),
                    q_buf.stride(2),
                    kc.stride(0),
                    kc.stride(1),
                    kc.stride(2),
                    v_first.stride(0),
                    v_first.stride(1),
                    v_first.stride(2),
                    T,
                    H_Q=H_Q,
                    H_KV=H_KV,
                    HEAD_DIM=D,
                    HALF_DIM=D // 2,
                    eps=self.rms_eps,
                    IS_DECODE=False,
                    VRES_MODE=vres_mode,
                    num_warps=4,
                )

                k_view = kc[:, :, :T, :]
                v_view = vc[:, :, :T, :]
                if sdpa_mask is not None:
                    attn_out = F.scaled_dot_product_attention(
                        q_buf, k_view, v_view, attn_mask=sdpa_mask, is_causal=False, enable_gqa=enable_gqa
                    )
                else:
                    attn_out = F.scaled_dot_product_attention(
                        q_buf, k_view, v_view, is_causal=True, enable_gqa=enable_gqa
                    )

                attn_flat = attn_out.transpose(1, 2).reshape(B, T, H_Q * D)
                o_out = self._o_proj[i](attn_flat)
                triton_residual_rmsnorm(h, o_out, self._ffn_norm_w[i], self.rms_eps, h_out=h, y_out=normed)

                gu = self._gate_up_proj[i](normed)
                triton_swiglu(gu, out=sw_buf)
                ffn_out = self._down_proj[i](sw_buf)
                next_norm_w = self._attn_norm_w[i + 1] if (i + 1) < self.num_layers else self._final_norm_w
                triton_residual_rmsnorm(h, ffn_out, next_norm_w, self.rms_eps, h_out=h, y_out=normed)

        h_tail = normed[:, -logits_to_keep:, :] if logits_to_keep > 0 else normed
        logits = self.model.lm_head(h_tail)
        if self.softcap > 0.0:
            logits = self.softcap * torch.tanh(logits / self.softcap)
        return logits, cache

    @torch.inference_mode()
    def decode_step(
        self,
        token_ids: torch.Tensor,
        cache: StaticOrreryCache,
        *,
        return_logits: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B = cache.batch_size
        entry = self._get_or_capture_graph(B, cache.has_left_pad)
        if entry["graph"] is not None:
            entry["static_in_tok"].copy_(token_ids)
            entry["graph"].replay()
            return entry["static_next_tok"], (entry["static_out_logits"] if return_logits else None)
        logits = self._decode_step_impl(token_ids, cache, entry["buffers"], cache.has_left_pad)
        next_tok = logits.argmax(dim=-1)
        return next_tok, (logits if return_logits else None)

    @torch.inference_mode()
    def generate_tokens(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 0.95,
        eos_token_ids: list[int] | None = None,
        pad_token_id: int = 0,
    ) -> tuple[torch.Tensor, float, float]:
        """End-to-end fast prefill + CUDA-Graph decode. Returns (full_ids, ttft_ms, decode_ms)."""
        B, T = int(input_ids.shape[0]), int(input_ids.shape[1])
        if T + max_new_tokens > self.max_seq_len:
            raise ValueError(f"Sequence {T}+{max_new_tokens} exceeds max_seq_len={self.max_seq_len}")

        has_pad = attention_mask is not None
        self._get_or_capture_graph(B, has_pad)

        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev2 = torch.cuda.Event(enable_timing=True)

        ev0.record()
        logits, cache = self.prefill(input_ids, attention_mask=attention_mask, logits_to_keep=1)
        next_tok = self._sample_from_logits(logits[:, -1:, :], temperature=temperature, top_p=top_p)
        ev1.record()

        out_tokens = torch.empty((B, max_new_tokens), dtype=torch.long, device=self.device)
        out_tokens[:, 0:1].copy_(next_tok)

        use_eos = bool(eos_token_ids)
        if use_eos:
            eos_t = torch.tensor(eos_token_ids, dtype=torch.long, device=self.device)
            finished = (next_tok == eos_t.view(1, -1)).any(dim=-1)
        else:
            eos_t = None
            finished = None

        entry = self._graphs[(B, cache.has_left_pad)]
        graph = entry["graph"]
        static_in = entry["static_in_tok"]
        static_logits = entry["static_out_logits"]
        static_next = entry["static_next_tok"]
        greedy = temperature <= 0.0

        generated_steps = 1
        for step in range(1, max_new_tokens):
            if use_eos and step % 4 == 0:
                if bool(finished.all().item()):
                    break
            if graph is not None:
                static_in.copy_(next_tok)
                graph.replay()
                if greedy:
                    next_tok = static_next
                else:
                    next_tok = self._sample_from_logits(static_logits, temperature=temperature, top_p=top_p)
            else:
                logits_step = self._decode_step_impl(next_tok, cache, entry["buffers"], cache.has_left_pad)
                next_tok = self._sample_from_logits(logits_step, temperature=temperature, top_p=top_p)

            if use_eos:
                tok_to_write = torch.where(finished.unsqueeze(1), pad_token_id, next_tok)
                out_tokens[:, step : step + 1].copy_(tok_to_write)
                finished = finished | (next_tok == eos_t.view(1, -1)).any(dim=-1)
                next_tok = tok_to_write
            else:
                out_tokens[:, step : step + 1].copy_(next_tok)
            generated_steps = step + 1

        ev2.record()
        torch.cuda.synchronize(self.device)

        if use_eos:
            gen_slice = out_tokens[:, :generated_steps]
            is_eos_grid = (gen_slice.unsqueeze(-1) == eos_t.view(1, 1, -1)).any(dim=-1)
            if bool(is_eos_grid.any(dim=1).all().item()):
                first_eos = is_eos_grid.to(torch.int32).argmax(dim=1)
                trim_len = int(first_eos.max().item()) + 1
                gen_slice = gen_slice[:, :trim_len]
        else:
            gen_slice = out_tokens[:, :generated_steps]

        full_ids = torch.cat([input_ids, gen_slice], dim=1)
        return full_ids, float(ev0.elapsed_time(ev1)), float(ev1.elapsed_time(ev2))

    @staticmethod
    def _sample_from_logits(logits: torch.Tensor, *, temperature: float = 0.0, top_p: float = 0.95) -> torch.Tensor:
        if temperature <= 0.0:
            return logits.argmax(dim=-1)
        scaled = logits[:, -1, :].float() / float(temperature)
        probs = F.softmax(scaled, dim=-1)
        if 0.0 < top_p < 1.0:
            sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
            cum_probs = torch.cumsum(sorted_probs, dim=-1)
            remove = cum_probs - sorted_probs > top_p
            sorted_probs = sorted_probs.masked_fill(remove, 0.0)
            sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            sampled_sorted = torch.multinomial(sorted_probs, num_samples=1)
            return torch.gather(sorted_idx, -1, sampled_sorted)
        return torch.multinomial(probs, num_samples=1)
