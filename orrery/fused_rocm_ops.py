"""Opt-in ROCm/HIP fused elementwise & zero-checkpoint chunked linear cross-entropy ops for Orrery.

Reuses the dynamic ``gcnArchName`` -> ``hipcc --genco`` -> ``amdhip64_7.dll`` (``ctypes``) loader pattern from
``orrery/fused_deltanet_hip.py``, with exact pure-PyTorch reference fallbacks on CPU, NVIDIA CUDA, or ROCm hosts
without ``hipcc``.

Architecture IDs are ALWAYS discovered dynamically from ``torch.cuda.get_device_properties(device).gcnArchName``
(for example ``gfx1200`` on Radeon RX 9060 XT / Navi 44, ``gfx1100``, ``gfx942``, etc.) — never hardcoded.

Every fused op is opt-in (except the zero-checkpoint ROCm linear-CE path when ROCm has no FLA kernel), so default
CUDA and CPU forward/backward behavior remains byte-identical.
"""
from __future__ import annotations

import ctypes
import glob
import hashlib
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

_LOGGER = logging.getLogger("orrery.fused_rocm_ops")

# 512 x 32768 x 2 B (BF16) = 32 MiB: fits RDNA4's 32 MB Infinity Cache with in-place dlogits overwrite.
DEFAULT_ROCM_CE_CHUNK_SIZE = 512

_LOCK = threading.Lock()
_HIP_DLL: Any = None
_LOADED_MODULES: dict[tuple[int, str], tuple[Any, dict[str, Any]]] = {}
_HIP_AVAIL_LOCK = threading.Lock()
_HIP_AVAIL_CACHE: bool | None = None

_LIGER_FLCE: Any = None
_LIGER_CHECKED: bool = False


_HIP_KERNEL_SOURCE = r"""
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <math.h>

// IEEE round-to-nearest-even FP32 <-> BF16 conversions (header-version independent across ROCm 6.x / 7.x).
__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rounding_bias = 0x7fffu + lsb;
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

template <typename T>
__device__ __forceinline__ float load_f32(const T* ptr, int64_t idx);

template <>
__device__ __forceinline__ float load_f32<float>(const float* ptr, int64_t idx) {
    return ptr[idx];
}

template <>
__device__ __forceinline__ float load_f32<uint16_t>(const uint16_t* ptr, int64_t idx) {
    return bf16_to_f32(ptr[idx]);
}

template <typename T>
__device__ __forceinline__ T round_to_type(float x);

template <>
__device__ __forceinline__ float round_to_type<float>(float x) {
    return x;
}

template <>
__device__ __forceinline__ uint16_t round_to_type<uint16_t>(float x) {
    return f32_to_bf16(x);
}

template <typename T>
__device__ __forceinline__ float round_trip_f32(float x);

template <>
__device__ __forceinline__ float round_trip_f32<float>(float x) {
    return x;
}

template <>
__device__ __forceinline__ float round_trip_f32<uint16_t>(float x) {
    return bf16_to_f32(f32_to_bf16(x));
}

// Wave32/Wave64-agnostic block reductions using 256-slot LDS.
__device__ __forceinline__ float block_reduce_sum_256(float val, float* smem) {
    const int tid = threadIdx.x;
    smem[tid] = val;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            smem[tid] += smem[tid + stride];
        }
        __syncthreads();
    }
    return smem[0];
}

__device__ __forceinline__ float block_reduce_max_256(float val, float* smem) {
    const int tid = threadIdx.x;
    smem[tid] = val;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float other = smem[tid + stride];
            if (other > smem[tid]) {
                smem[tid] = other;
            }
        }
        __syncthreads();
    }
    return smem[0];
}

// -----------------------------------------------------------------------------
// 1. Fused Residual Add + RMSNorm
// -----------------------------------------------------------------------------
template <typename T_IN, typename T_OUT>
__device__ void residual_rmsnorm_fwd_impl(
    const T_IN* __restrict__ x,
    const T_IN* __restrict__ residual,
    const float* __restrict__ weight,
    T_IN* __restrict__ h_out,
    T_OUT* __restrict__ y_out,
    float* __restrict__ rstd_out,
    int64_t N,
    int D,
    float eps
) {
    __shared__ float smem[256];
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= N) return;
    const int tid = threadIdx.x;
    const int64_t base = row * static_cast<int64_t>(D);

    float ss = 0.0f;
    for (int c = tid; c < D; c += blockDim.x) {
        float xv = load_f32<T_IN>(x, base + c);
        float rv = load_f32<T_IN>(residual, base + c);
        T_IN hv_t = round_to_type<T_IN>(xv + rv);
        h_out[base + c] = hv_t;
        float hf = load_f32<T_IN>(&hv_t, 0);
        ss += hf * hf;
    }
    float row_ss = block_reduce_sum_256(ss, smem);
    float inv_rms = rsqrtf(row_ss / static_cast<float>(D) + eps);
    if (tid == 0) {
        rstd_out[row] = inv_rms;
    }
    for (int c = tid; c < D; c += blockDim.x) {
        float hf = load_f32<T_IN>(h_out, base + c);
        float normed_in = round_trip_f32<T_IN>(hf * inv_rms);
        y_out[base + c] = round_to_type<T_OUT>(normed_in * weight[c]);
    }
}

template <typename T_IN, typename T_OUT>
__device__ void residual_rmsnorm_bwd_impl(
    const T_OUT* __restrict__ dy,
    const T_IN* __restrict__ dh_in,
    const T_IN* __restrict__ h,
    const float* __restrict__ weight,
    const float* __restrict__ rstd,
    T_IN* __restrict__ dx_out,
    float* __restrict__ partial_dw,
    int64_t N,
    int D,
    int has_dh_in
) {
    __shared__ float smem[256];
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int64_t dw_base = static_cast<int64_t>(bid) * static_cast<int64_t>(D);

    for (int c = tid; c < D; c += blockDim.x) {
        partial_dw[dw_base + c] = 0.0f;
    }
    __syncthreads();

    for (int64_t row = bid; row < N; row += gridDim.x) {
        const int64_t base = row * static_cast<int64_t>(D);
        const float inv_rms = rstd[row];
        float dot = 0.0f;
        for (int c = tid; c < D; c += blockDim.x) {
            float dy_f = load_f32<T_OUT>(dy, base + c);
            float hf = load_f32<T_IN>(h, base + c);
            float y_hat = hf * inv_rms;
            dot += (dy_f * weight[c]) * y_hat;
        }
        float mean_dot = block_reduce_sum_256(dot, smem) / static_cast<float>(D);
        for (int c = tid; c < D; c += blockDim.x) {
            float dy_f = load_f32<T_OUT>(dy, base + c);
            float hf = load_f32<T_IN>(h, base + c);
            float y_hat = hf * inv_rms;
            float dh_norm = inv_rms * (dy_f * weight[c] - y_hat * mean_dot);
            float dh_skip = has_dh_in ? load_f32<T_IN>(dh_in, base + c) : 0.0f;
            dx_out[base + c] = round_to_type<T_IN>(dh_skip + dh_norm);
            partial_dw[dw_base + c] += dy_f * y_hat;
        }
    }
}

extern "C" __global__ void fused_residual_rmsnorm_fwd_f32(
    const float* x, const float* residual, const float* weight,
    float* h_out, float* y_out, float* rstd_out, int64_t N, int D, float eps
) {
    residual_rmsnorm_fwd_impl<float, float>(x, residual, weight, h_out, y_out, rstd_out, N, D, eps);
}

extern "C" __global__ void fused_residual_rmsnorm_fwd_bf16_yf32(
    const uint16_t* x, const uint16_t* residual, const float* weight,
    uint16_t* h_out, float* y_out, float* rstd_out, int64_t N, int D, float eps
) {
    residual_rmsnorm_fwd_impl<uint16_t, float>(x, residual, weight, h_out, y_out, rstd_out, N, D, eps);
}

extern "C" __global__ void fused_residual_rmsnorm_fwd_bf16_ybf16(
    const uint16_t* x, const uint16_t* residual, const float* weight,
    uint16_t* h_out, uint16_t* y_out, float* rstd_out, int64_t N, int D, float eps
) {
    residual_rmsnorm_fwd_impl<uint16_t, uint16_t>(x, residual, weight, h_out, y_out, rstd_out, N, D, eps);
}

extern "C" __global__ void fused_residual_rmsnorm_bwd_f32(
    const float* dy, const float* dh_in, const float* h, const float* weight, const float* rstd,
    float* dx_out, float* partial_dw, int64_t N, int D, int has_dh_in
) {
    residual_rmsnorm_bwd_impl<float, float>(dy, dh_in, h, weight, rstd, dx_out, partial_dw, N, D, has_dh_in);
}

extern "C" __global__ void fused_residual_rmsnorm_bwd_bf16_yf32(
    const float* dy, const uint16_t* dh_in, const uint16_t* h, const float* weight, const float* rstd,
    uint16_t* dx_out, float* partial_dw, int64_t N, int D, int has_dh_in
) {
    residual_rmsnorm_bwd_impl<uint16_t, float>(dy, dh_in, h, weight, rstd, dx_out, partial_dw, N, D, has_dh_in);
}

extern "C" __global__ void fused_residual_rmsnorm_bwd_bf16_ybf16(
    const uint16_t* dy, const uint16_t* dh_in, const uint16_t* h, const float* weight, const float* rstd,
    uint16_t* dx_out, float* partial_dw, int64_t N, int D, int has_dh_in
) {
    residual_rmsnorm_bwd_impl<uint16_t, uint16_t>(dy, dh_in, h, weight, rstd, dx_out, partial_dw, N, D, has_dh_in);
}

// -----------------------------------------------------------------------------
// 2. Fused QK-RMSNorm + RoPE (single launch for both Q and K)
// -----------------------------------------------------------------------------
template <typename T_IN, typename T_OUT>
__device__ void qknorm_rope_fwd_impl(
    const T_IN* __restrict__ q,
    const T_IN* __restrict__ k,
    const float* __restrict__ qw,
    const float* __restrict__ kw,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    T_OUT* __restrict__ q_out,
    T_OUT* __restrict__ k_out,
    float* __restrict__ rstd_q,
    float* __restrict__ rstd_k,
    int B,
    int H_q,
    int H_kv,
    int T,
    int D,
    int B_cos,
    float eps
) {
    __shared__ float smem[256];
    const int bt = blockIdx.x;
    const int h_global = blockIdx.y;
    const int tid = threadIdx.x;
    if (bt >= B * T || h_global >= H_q + H_kv) return;

    const int b = bt / T;
    const int t = bt % T;
    const bool is_k = (h_global >= H_q);
    const int h = is_k ? (h_global - H_q) : h_global;
    const int H_this = is_k ? H_kv : H_q;

    const T_IN* in_ptr = is_k ? k : q;
    T_OUT* out_ptr = is_k ? k_out : q_out;
    const float* w_ptr = is_k ? kw : qw;
    float* rstd_ptr = is_k ? rstd_k : rstd_q;

    const int64_t row_idx = (static_cast<int64_t>(b) * H_this + h) * T + t;
    const int64_t base = row_idx * D;
    const int b_c = (B_cos == 1) ? 0 : b;
    const int64_t cs_base = (static_cast<int64_t>(b_c) * T + t) * D;

    float ss = 0.0f;
    for (int c = tid; c < D; c += blockDim.x) {
        float v = load_f32<T_IN>(in_ptr, base + c);
        ss += v * v;
    }
    float inv_rms = rsqrtf(block_reduce_sum_256(ss, smem) / static_cast<float>(D) + eps);
    if (tid == 0) {
        rstd_ptr[row_idx] = inv_rms;
    }

    const int half = D >> 1;
    for (int j = tid; j < half; j += blockDim.x) {
        float x1 = load_f32<T_IN>(in_ptr, base + j);
        float x2 = load_f32<T_IN>(in_ptr, base + j + half);
        float x1_n = round_trip_f32<T_IN>(x1 * inv_rms) * w_ptr[j];
        float x2_n = round_trip_f32<T_IN>(x2 * inv_rms) * w_ptr[j + half];
        float c1 = cos_tab[cs_base + j];
        float s1 = sin_tab[cs_base + j];
        float c2 = cos_tab[cs_base + j + half];
        float s2 = sin_tab[cs_base + j + half];
        out_ptr[base + j] = round_to_type<T_OUT>(x1_n * c1 - x2_n * s1);
        out_ptr[base + j + half] = round_to_type<T_OUT>(x2_n * c2 + x1_n * s2);
    }
}

template <typename T_IN, typename T_OUT>
__device__ void qknorm_rope_bwd_impl(
    const T_OUT* __restrict__ dq_out,
    const T_OUT* __restrict__ dk_out,
    const T_IN* __restrict__ q,
    const T_IN* __restrict__ k,
    const float* __restrict__ qw,
    const float* __restrict__ kw,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    const float* __restrict__ rstd_q,
    const float* __restrict__ rstd_k,
    T_IN* __restrict__ dq_in,
    T_IN* __restrict__ dk_in,
    float* __restrict__ partial_dqw,
    float* __restrict__ partial_dkw,
    int B,
    int H_q,
    int H_kv,
    int T,
    int D,
    int B_cos
) {
    __shared__ float smem[256];
    const int bid = blockIdx.x;
    const bool is_k = (blockIdx.y != 0);
    const int tid = threadIdx.x;

    const int H_this = is_k ? H_kv : H_q;
    const int64_t total_rows = static_cast<int64_t>(B) * H_this * T;
    const T_OUT* dout_ptr = is_k ? dk_out : dq_out;
    const T_IN* in_ptr = is_k ? k : q;
    T_IN* din_ptr = is_k ? dk_in : dq_in;
    const float* w_ptr = is_k ? kw : qw;
    const float* rstd_ptr = is_k ? rstd_k : rstd_q;
    float* partial_dw = is_k ? partial_dkw : partial_dqw;

    const int64_t dw_base = static_cast<int64_t>(bid) * D;
    for (int c = tid; c < D; c += blockDim.x) {
        partial_dw[dw_base + c] = 0.0f;
    }
    __syncthreads();

    const int half = D >> 1;
    for (int64_t row = bid; row < total_rows; row += gridDim.x) {
        const int t = static_cast<int>(row % T);
        const int64_t tmp = row / T;
        const int b = static_cast<int>(tmp / H_this);
        const int b_c = (B_cos == 1) ? 0 : b;
        const int64_t base = row * D;
        const int64_t cs_base = (static_cast<int64_t>(b_c) * T + t) * D;
        const float inv_rms = rstd_ptr[row];

        float dot = 0.0f;
        for (int j = tid; j < half; j += blockDim.x) {
            float g1 = load_f32<T_OUT>(dout_ptr, base + j);
            float g2 = load_f32<T_OUT>(dout_ptr, base + j + half);
            float c1 = cos_tab[cs_base + j];
            float s1 = sin_tab[cs_base + j];
            float c2 = cos_tab[cs_base + j + half];
            float s2 = sin_tab[cs_base + j + half];
            float dy1 = g1 * c1 + g2 * s2;
            float dy2 = -g1 * s1 + g2 * c2;
            float y1_hat = load_f32<T_IN>(in_ptr, base + j) * inv_rms;
            float y2_hat = load_f32<T_IN>(in_ptr, base + j + half) * inv_rms;
            dot += (dy1 * w_ptr[j]) * y1_hat + (dy2 * w_ptr[j + half]) * y2_hat;
        }
        float mean_dot = block_reduce_sum_256(dot, smem) / static_cast<float>(D);

        for (int j = tid; j < half; j += blockDim.x) {
            float g1 = load_f32<T_OUT>(dout_ptr, base + j);
            float g2 = load_f32<T_OUT>(dout_ptr, base + j + half);
            float c1 = cos_tab[cs_base + j];
            float s1 = sin_tab[cs_base + j];
            float c2 = cos_tab[cs_base + j + half];
            float s2 = sin_tab[cs_base + j + half];
            float dy1 = g1 * c1 + g2 * s2;
            float dy2 = -g1 * s1 + g2 * c2;
            float y1_hat = load_f32<T_IN>(in_ptr, base + j) * inv_rms;
            float y2_hat = load_f32<T_IN>(in_ptr, base + j + half) * inv_rms;
            float dx1 = inv_rms * (dy1 * w_ptr[j] - y1_hat * mean_dot);
            float dx2 = inv_rms * (dy2 * w_ptr[j + half] - y2_hat * mean_dot);
            din_ptr[base + j] = round_to_type<T_IN>(dx1);
            din_ptr[base + j + half] = round_to_type<T_IN>(dx2);
            partial_dw[dw_base + j] += dy1 * y1_hat;
            partial_dw[dw_base + j + half] += dy2 * y2_hat;
        }
    }
}

extern "C" __global__ void fused_qknorm_rope_fwd_f32(
    const float* q, const float* k, const float* qw, const float* kw,
    const float* cos_tab, const float* sin_tab,
    float* q_out, float* k_out, float* rstd_q, float* rstd_k,
    int B, int H_q, int H_kv, int T, int D, int B_cos, float eps
) {
    qknorm_rope_fwd_impl<float, float>(
        q, k, qw, kw, cos_tab, sin_tab, q_out, k_out, rstd_q, rstd_k, B, H_q, H_kv, T, D, B_cos, eps
    );
}

extern "C" __global__ void fused_qknorm_rope_fwd_bf16_yf32(
    const uint16_t* q, const uint16_t* k, const float* qw, const float* kw,
    const float* cos_tab, const float* sin_tab,
    float* q_out, float* k_out, float* rstd_q, float* rstd_k,
    int B, int H_q, int H_kv, int T, int D, int B_cos, float eps
) {
    qknorm_rope_fwd_impl<uint16_t, float>(
        q, k, qw, kw, cos_tab, sin_tab, q_out, k_out, rstd_q, rstd_k, B, H_q, H_kv, T, D, B_cos, eps
    );
}

extern "C" __global__ void fused_qknorm_rope_fwd_bf16_ybf16(
    const uint16_t* q, const uint16_t* k, const float* qw, const float* kw,
    const float* cos_tab, const float* sin_tab,
    uint16_t* q_out, uint16_t* k_out, float* rstd_q, float* rstd_k,
    int B, int H_q, int H_kv, int T, int D, int B_cos, float eps
) {
    qknorm_rope_fwd_impl<uint16_t, uint16_t>(
        q, k, qw, kw, cos_tab, sin_tab, q_out, k_out, rstd_q, rstd_k, B, H_q, H_kv, T, D, B_cos, eps
    );
}

extern "C" __global__ void fused_qknorm_rope_bwd_f32(
    const float* dq_out, const float* dk_out, const float* q, const float* k,
    const float* qw, const float* kw, const float* cos_tab, const float* sin_tab,
    const float* rstd_q, const float* rstd_k,
    float* dq_in, float* dk_in, float* partial_dqw, float* partial_dkw,
    int B, int H_q, int H_kv, int T, int D, int B_cos
) {
    qknorm_rope_bwd_impl<float, float>(
        dq_out, dk_out, q, k, qw, kw, cos_tab, sin_tab, rstd_q, rstd_k,
        dq_in, dk_in, partial_dqw, partial_dkw, B, H_q, H_kv, T, D, B_cos
    );
}

extern "C" __global__ void fused_qknorm_rope_bwd_bf16_yf32(
    const float* dq_out, const float* dk_out, const uint16_t* q, const uint16_t* k,
    const float* qw, const float* kw, const float* cos_tab, const float* sin_tab,
    const float* rstd_q, const float* rstd_k,
    uint16_t* dq_in, uint16_t* dk_in, float* partial_dqw, float* partial_dkw,
    int B, int H_q, int H_kv, int T, int D, int B_cos
) {
    qknorm_rope_bwd_impl<uint16_t, float>(
        dq_out, dk_out, q, k, qw, kw, cos_tab, sin_tab, rstd_q, rstd_k,
        dq_in, dk_in, partial_dqw, partial_dkw, B, H_q, H_kv, T, D, B_cos
    );
}

extern "C" __global__ void fused_qknorm_rope_bwd_bf16_ybf16(
    const uint16_t* dq_out, const uint16_t* dk_out, const uint16_t* q, const uint16_t* k,
    const float* qw, const float* kw, const float* cos_tab, const float* sin_tab,
    const float* rstd_q, const float* rstd_k,
    uint16_t* dq_in, uint16_t* dk_in, float* partial_dqw, float* partial_dkw,
    int B, int H_q, int H_kv, int T, int D, int B_cos
) {
    qknorm_rope_bwd_impl<uint16_t, uint16_t>(
        dq_out, dk_out, q, k, qw, kw, cos_tab, sin_tab, rstd_q, rstd_k,
        dq_in, dk_in, partial_dqw, partial_dkw, B, H_q, H_kv, T, D, B_cos
    );
}

// -----------------------------------------------------------------------------
// 3. Fused SwiGLU (silu(gate) * up)
// -----------------------------------------------------------------------------
template <typename T>
__device__ void swiglu_fwd_impl(const T* __restrict__ gate, const T* __restrict__ up, T* __restrict__ out, int64_t n) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        float g = load_f32<T>(gate, i);
        float u = load_f32<T>(up, i);
        float s = 1.0f / (1.0f + expf(-g));
        out[i] = round_to_type<T>((g * s) * u);
    }
}

template <typename T>
__device__ void swiglu_bwd_impl(
    const T* __restrict__ dout, const T* __restrict__ gate, const T* __restrict__ up,
    T* __restrict__ dgate, T* __restrict__ dup, int64_t n
) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        float d = load_f32<T>(dout, i);
        float g = load_f32<T>(gate, i);
        float u = load_f32<T>(up, i);
        float s = 1.0f / (1.0f + expf(-g));
        float silu_g = g * s;
        float dsilu = s * (1.0f + g * (1.0f - s));
        dup[i] = round_to_type<T>(d * silu_g);
        dgate[i] = round_to_type<T>(d * u * dsilu);
    }
}

extern "C" __global__ void fused_swiglu_fwd_f32(const float* gate, const float* up, float* out, int64_t n) {
    swiglu_fwd_impl<float>(gate, up, out, n);
}

extern "C" __global__ void fused_swiglu_fwd_bf16(const uint16_t* gate, const uint16_t* up, uint16_t* out, int64_t n) {
    swiglu_fwd_impl<uint16_t>(gate, up, out, n);
}

extern "C" __global__ void fused_swiglu_bwd_f32(
    const float* dout, const float* gate, const float* up, float* dgate, float* dup, int64_t n
) {
    swiglu_bwd_impl<float>(dout, gate, up, dgate, dup, n);
}

extern "C" __global__ void fused_swiglu_bwd_bf16(
    const uint16_t* dout, const uint16_t* gate, const uint16_t* up, uint16_t* dgate, uint16_t* dup, int64_t n
) {
    swiglu_bwd_impl<uint16_t>(dout, gate, up, dgate, dup, n);
}

// -----------------------------------------------------------------------------
// 4. Online Cross-Entropy + Softcap + Z-Loss + In-Place dLogits (chunk-level fused kernel)
// -----------------------------------------------------------------------------
template <typename T>
__device__ void online_ce_fwd_bwd_impl(
    const T* logits,
    const int64_t* __restrict__ targets,
    T* dlogits_out,
    float* __restrict__ ce_out,
    float* __restrict__ z_out,
    int C,
    int V,
    float softcap,
    float scale_ce,
    float scale_z,
    int write_grad
) {
    __shared__ float smem[256];
    const int row = blockIdx.x;
    if (row >= C) return;
    const int tid = threadIdx.x;
    const int64_t base = static_cast<int64_t>(row) * static_cast<int64_t>(V);
    const int64_t y = targets[row];

    if (y == -100 || y < 0 || y >= V) {
        if (tid == 0) {
            ce_out[row] = 0.0f;
            z_out[row] = 0.0f;
        }
        if (write_grad) {
            T zero_v = round_to_type<T>(0.0f);
            for (int j = tid; j < V; j += blockDim.x) {
                dlogits_out[base + j] = zero_v;
            }
        }
        return;
    }

    float local_m = -INFINITY;
    float local_s = 0.0f;
    for (int j = tid; j < V; j += blockDim.x) {
        float v = load_f32<T>(logits, base + j);
        if (softcap > 0.0f) {
            v = softcap * tanhf(v / softcap);
        }
        if (v > local_m) {
            local_s = (local_m == -INFINITY ? 0.0f : local_s * expf(local_m - v)) + 1.0f;
            local_m = v;
        } else {
            local_s += expf(v - local_m);
        }
    }
    float row_m = block_reduce_max_256(local_m, smem);
    float adj_s = (local_m == -INFINITY) ? 0.0f : local_s * expf(local_m - row_m);
    float row_s = block_reduce_sum_256(adj_s, smem);
    float lse = row_m + logf(row_s);

    if (tid == 0) {
        float ly = load_f32<T>(logits, base + y);
        if (softcap > 0.0f) {
            ly = softcap * tanhf(ly / softcap);
        }
        ce_out[row] = lse - ly;
        z_out[row] = lse * lse;
    }
    // Synchronise before in-place overwrite (logits == dlogits_out) so tid 0 finishes reading logits[base + y].
    __syncthreads();

    if (write_grad) {
        float inv_s = 1.0f / row_s;
        float z_coeff = 2.0f * lse * scale_z;
        for (int j = tid; j < V; j += blockDim.x) {
            float raw = load_f32<T>(logits, base + j);
            float v = raw;
            float cap_deriv = 1.0f;
            if (softcap > 0.0f) {
                float th = tanhf(raw / softcap);
                v = softcap * th;
                cap_deriv = 1.0f - th * th;
            }
            float p = expf(v - row_m) * inv_s;
            float dl = (scale_ce * (p - (j == y ? 1.0f : 0.0f)) + z_coeff * p) * cap_deriv;
            dlogits_out[base + j] = round_to_type<T>(dl);
        }
    }
}

extern "C" __global__ void online_ce_fwd_bwd_f32(
    const float* logits, const int64_t* targets, float* dlogits_out,
    float* ce_out, float* z_out, int C, int V, float softcap, float scale_ce, float scale_z, int write_grad
) {
    online_ce_fwd_bwd_impl<float>(logits, targets, dlogits_out, ce_out, z_out, C, V, softcap, scale_ce, scale_z, write_grad);
}

extern "C" __global__ void online_ce_fwd_bwd_bf16(
    const uint16_t* logits, const int64_t* targets, uint16_t* dlogits_out,
    float* ce_out, float* z_out, int C, int V, float softcap, float scale_ce, float scale_z, int write_grad
) {
    online_ce_fwd_bwd_impl<uint16_t>(logits, targets, dlogits_out, ce_out, z_out, C, V, softcap, scale_ce, scale_z, write_grad);
}
"""

_KERNEL_NAMES = (
    "fused_residual_rmsnorm_fwd_f32",
    "fused_residual_rmsnorm_fwd_bf16_yf32",
    "fused_residual_rmsnorm_fwd_bf16_ybf16",
    "fused_residual_rmsnorm_bwd_f32",
    "fused_residual_rmsnorm_bwd_bf16_yf32",
    "fused_residual_rmsnorm_bwd_bf16_ybf16",
    "fused_qknorm_rope_fwd_f32",
    "fused_qknorm_rope_fwd_bf16_yf32",
    "fused_qknorm_rope_fwd_bf16_ybf16",
    "fused_qknorm_rope_bwd_f32",
    "fused_qknorm_rope_bwd_bf16_yf32",
    "fused_qknorm_rope_bwd_bf16_ybf16",
    "fused_swiglu_fwd_f32",
    "fused_swiglu_fwd_bf16",
    "fused_swiglu_bwd_f32",
    "fused_swiglu_bwd_bf16",
    "online_ce_fwd_bwd_f32",
    "online_ce_fwd_bwd_bf16",
)


def _is_hip() -> bool:
    return getattr(torch.version, "hip", None) is not None


def parse_gcn_arch_name(raw: str | None) -> str:
    """Strip ROCm target features (e.g. ``gfx1200:xnack-`` -> ``gfx1200``) without ever hardcoding an arch."""
    arch = str(raw or "").split(":")[0].strip()
    if not arch:
        raise RuntimeError(f"Could not determine gcnArchName from {raw!r}")
    return arch


def _device_arch(device: torch.device) -> str:
    props = torch.cuda.get_device_properties(device)
    return parse_gcn_arch_name(getattr(props, "gcnArchName", None))


def get_hip_cache_dir() -> Path:
    """Return a non-repo cache directory for compiled ``.hsaco`` binaries."""
    override = os.environ.get("ORRERY_HIP_CACHE")
    if override:
        return Path(override)
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA")
        if base:
            return Path(base) / "orrery" / "hip_cache"
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        return Path(xdg) / "orrery" / "hip_cache"
    return Path.home() / ".cache" / "orrery" / "hip_cache"


def _windows_rocm_roots() -> list[Path]:
    """Build Windows ROCm installation candidate roots dynamically from environment variables."""
    roots: list[Path] = []
    for key in ("HIP_PATH", "ROCM_PATH"):
        val = os.environ.get(key)
        if val:
            roots.append(Path(val))
    prog_files = os.environ.get("ProgramFiles")
    if prog_files:
        amd_rocm = Path(prog_files) / "AMD" / "ROCm"
        if amd_rocm.is_dir():
            roots.extend(sorted((p for p in amd_rocm.iterdir() if p.is_dir()), reverse=True))
    return roots


def _find_hipcc() -> str:
    env_hipcc = os.environ.get("ORRERY_HIPCC")
    if env_hipcc and Path(env_hipcc).is_file():
        return env_hipcc

    which_hipcc = shutil.which("hipcc") or shutil.which("hipcc.exe")
    if which_hipcc:
        return which_hipcc

    exe = "hipcc.exe" if os.name == "nt" else "hipcc"
    candidates: list[Path] = []
    if os.name == "nt":
        for root in _windows_rocm_roots():
            candidates.append(root / "bin" / exe)
        torch_root = Path(torch.__file__).resolve().parent.parent
        candidates.extend(
            [
                torch_root / "_rocm_sdk_devel" / "bin" / exe,
                torch_root / "_rocm_sdk_core" / "bin" / exe,
            ]
        )
    else:
        for key in ("HIP_PATH", "ROCM_PATH"):
            val = os.environ.get(key)
            if val:
                candidates.append(Path(val) / "bin" / exe)
        candidates.extend([Path("/opt/rocm/bin/hipcc"), Path("/usr/bin/hipcc")])

    for cand in candidates:
        if cand.is_file():
            return str(cand)
    raise RuntimeError(
        "Could not find ROCm `hipcc` compiler. Checked ORRERY_HIPCC, PATH, HIP_PATH/ROCM_PATH, "
        "PyTorch _rocm_sdk_* directories, and standard ROCm install paths."
    )


def _bind_hip_dll():
    global _HIP_DLL
    if _HIP_DLL is not None:
        return _HIP_DLL

    torch.cuda.init()

    dll_path: str | None = None
    if os.name == "nt":
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
        k32.GetModuleHandleW.restype = ctypes.c_void_p
        k32.GetModuleFileNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint]
        k32.GetModuleFileNameW.restype = ctypes.c_uint

        # Prefer the exact DLL already loaded into the process by PyTorch so stream handles match.
        for mod_name in ("amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll"):
            handle = k32.GetModuleHandleW(mod_name)
            if handle:
                buf = ctypes.create_unicode_buffer(1024)
                n_chars = k32.GetModuleFileNameW(handle, buf, 1024)
                if n_chars > 0:
                    dll_path = buf.value
                    break

        if dll_path is None:
            torch_root = Path(torch.__file__).resolve().parent.parent
            search_paths: list[Path] = [
                Path(torch.__file__).resolve().parent / "lib" / "amdhip64_7.dll",
                torch_root / "_rocm_sdk_core" / "bin" / "amdhip64_7.dll",
            ]
            for root in _windows_rocm_roots():
                search_paths.extend(Path(p) for p in sorted(glob.glob(str(root / "bin" / "amdhip64*.dll")), reverse=True))
            for cand in search_paths:
                if cand.is_file():
                    dll_path = str(cand)
                    break
    else:
        for cand_name in ("libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6"):
            try:
                _HIP_DLL = ctypes.CDLL(cand_name)
                break
            except OSError:
                continue

    if _HIP_DLL is None:
        if dll_path is None:
            raise RuntimeError("Could not locate `amdhip64_7.dll` / `libamdhip64.so` for HIP kernel dispatch.")
        _HIP_DLL = ctypes.CDLL(dll_path)

    hip = _HIP_DLL
    hip.hipModuleLoad.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p]
    hip.hipModuleLoad.restype = ctypes.c_int

    hip.hipModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
    hip.hipModuleGetFunction.restype = ctypes.c_int

    hip.hipModuleLaunchKernel.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
    ]
    hip.hipModuleLaunchKernel.restype = ctypes.c_int

    if hasattr(hip, "hipGetErrorString"):
        hip.hipGetErrorString.argtypes = [ctypes.c_int]
        hip.hipGetErrorString.restype = ctypes.c_char_p
    return hip


def _check_hip(hip: Any, rc: int, what: str) -> None:
    if rc == 0:
        return
    msg = f"code={rc}"
    if hasattr(hip, "hipGetErrorString"):
        raw = hip.hipGetErrorString(rc)
        if raw:
            msg = f"{msg} ({raw.decode('utf-8', errors='replace')})"
    raise RuntimeError(f"HIP error in {what}: {msg}")


def _compile_or_load_hsaco(arch: str) -> Path:
    cache_dir = get_hip_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(f"{arch}\n{_HIP_KERNEL_SOURCE}".encode("utf-8")).hexdigest()[:24]
    hsaco_path = cache_dir / f"orrery_rocm_ops_{arch}_{digest}.hsaco"
    if hsaco_path.is_file() and hsaco_path.stat().st_size > 0:
        return hsaco_path

    hipcc = _find_hipcc()
    tmp_src_fd, tmp_src_name = tempfile.mkstemp(prefix="orrery_rocm_ops_", suffix=".hip", dir=str(cache_dir))
    os.close(tmp_src_fd)
    tmp_src = Path(tmp_src_name)
    tmp_hsaco = cache_dir / f"orrery_rocm_ops_{arch}_{digest}.{os.getpid()}.tmp.hsaco"
    try:
        tmp_src.write_text(_HIP_KERNEL_SOURCE, encoding="utf-8", newline="\n")
        cmd = [
            hipcc,
            "--genco",
            "-O3",
            "-std=c++17",
            f"--offload-arch={arch}",
            str(tmp_src),
            "-o",
            str(tmp_hsaco),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"hipcc failed compiling Orrery ROCm fused kernels for {arch} (rc={proc.returncode}):\n"
                f"CMD: {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        try:
            os.replace(tmp_hsaco, hsaco_path)
        except OSError:
            if hsaco_path.is_file() and hsaco_path.stat().st_size > 0:
                return hsaco_path
            raise
    finally:
        tmp_src.unlink(missing_ok=True)
        if tmp_hsaco.exists() and tmp_hsaco != hsaco_path:
            tmp_hsaco.unlink(missing_ok=True)
    return hsaco_path


def _get_kernels(device: torch.device) -> tuple[Any, dict[str, Any]]:
    dev_idx = 0 if device.index is None else int(device.index)
    arch = _device_arch(device)
    key = (dev_idx, arch)
    cached = _LOADED_MODULES.get(key)
    if cached is not None:
        return cached

    with _LOCK:
        cached = _LOADED_MODULES.get(key)
        if cached is not None:
            return cached
        hip = _bind_hip_dll()
        hsaco_path = _compile_or_load_hsaco(arch)
        with torch.cuda.device(device):
            mod = ctypes.c_void_p()
            _check_hip(
                hip,
                hip.hipModuleLoad(ctypes.byref(mod), str(hsaco_path).encode("utf-8")),
                f"hipModuleLoad({hsaco_path})",
            )
            funcs: dict[str, Any] = {}
            for kname in _KERNEL_NAMES:
                fn = ctypes.c_void_p()
                _check_hip(
                    hip,
                    hip.hipModuleGetFunction(ctypes.byref(fn), mod, kname.encode("ascii")),
                    f"hipModuleGetFunction({kname})",
                )
                funcs[kname] = fn
            entry = (mod, funcs)
            _LOADED_MODULES[key] = entry
            return entry


def _launch_kernel(
    device: torch.device,
    fn_name: str,
    grid: tuple[int, int, int],
    block: tuple[int, int, int],
    c_args: list[Any],
) -> None:
    hip = _bind_hip_dll()
    _, funcs = _get_kernels(device)
    fn = funcs[fn_name]
    stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)
    param_arr = (ctypes.c_void_p * len(c_args))(*(ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in c_args))
    rc = hip.hipModuleLaunchKernel(
        fn,
        int(grid[0]), int(grid[1]), int(grid[2]),
        int(block[0]), int(block[1]), int(block[2]),
        0,
        ctypes.c_void_p(stream_ptr),
        param_arr,
        None,
    )
    _check_hip(hip, rc, f"hipModuleLaunchKernel({fn_name})")


def rocm_fused_ops_available() -> bool:
    """Return True if running on PyTorch ROCm with a usable HIP DLL and ``hipcc`` compiler."""
    global _HIP_AVAIL_CACHE
    if not _is_hip() or not torch.cuda.is_available():
        return False
    if _HIP_AVAIL_CACHE is not None:
        return _HIP_AVAIL_CACHE
    if hasattr(torch, "compiler") and torch.compiler.is_compiling():
        return True
    with _HIP_AVAIL_LOCK:
        if _HIP_AVAIL_CACHE is not None:
            return _HIP_AVAIL_CACHE
        try:
            _bind_hip_dll()
            _find_hipcc()
            _HIP_AVAIL_CACHE = True
        except Exception:
            _HIP_AVAIL_CACHE = False
        return _HIP_AVAIL_CACHE


def _can_use_hip_tensor(t: torch.Tensor, *, force_reference: bool = False) -> bool:
    return (
        not force_reference
        and t.device.type == "cuda"
        and t.dtype in (torch.float32, torch.bfloat16)
        and rocm_fused_ops_available()
    )


def _get_liger_flce():
    global _LIGER_FLCE, _LIGER_CHECKED
    if _LIGER_CHECKED:
        return _LIGER_FLCE
    _LIGER_CHECKED = True
    try:
        from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy  # type: ignore

        _LIGER_FLCE = liger_fused_linear_cross_entropy
    except Exception:
        _LIGER_FLCE = None
    return _LIGER_FLCE


def _res_rms_suffix(in_dtype: torch.dtype, out_dtype: torch.dtype) -> str:
    if in_dtype == torch.float32:
        return "f32"
    if out_dtype == torch.bfloat16:
        return "bf16_ybf16"
    return "bf16_yf32"


# -----------------------------------------------------------------------------
# Pure-PyTorch exact references (CPU / CUDA / fallback)
# -----------------------------------------------------------------------------
def _residual_rmsnorm_ref(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    h = x + residual
    orig_dtype = h.dtype
    hf = h.float()
    if hasattr(F, "rms_norm"):
        normed = F.rms_norm(hf, (hf.shape[-1],), None, eps).to(orig_dtype) * weight
    else:
        inv_rms = torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + eps)
        normed = (hf * inv_rms).to(orig_dtype) * weight
    return h, normed


def _qknorm_rope_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    def _norm(t: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        orig_dtype = t.dtype
        tf = t.float()
        if hasattr(F, "rms_norm"):
            return F.rms_norm(tf, (tf.shape[-1],), None, eps).to(orig_dtype) * w
        inv_rms = torch.rsqrt(tf.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (tf * inv_rms).to(orig_dtype) * w

    def _rope(t: torch.Tensor) -> torch.Tensor:
        c = cos.unsqueeze(1)
        s = sin.unsqueeze(1)
        half = t.shape[-1] // 2
        x1, x2 = t[..., :half], t[..., half:]
        rotated = torch.cat((-x2, x1), dim=-1)
        return t * c + rotated * s

    return _rope(_norm(q, q_weight)), _rope(_norm(k, k_weight))


def _swiglu_ref(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return F.silu(gate) * up


# -----------------------------------------------------------------------------
# HIP + PyTorch kernel implementations (wrapped as torch.library.custom_op for 0 graph breaks)
# -----------------------------------------------------------------------------
def _hip_residual_rmsnorm_fwd_impl(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    in_dtype = torch.promote_types(x.dtype, residual.dtype)
    xc = x.to(in_dtype).contiguous()
    rc = residual.to(in_dtype).contiguous()
    wf = weight.float().contiguous()
    out_dtype = torch.promote_types(in_dtype, weight.dtype)
    shape = xc.shape
    D = int(shape[-1])
    N = xc.numel() // max(1, D)

    if xc.device.type == "cuda" and in_dtype in (torch.float32, torch.bfloat16) and rocm_fused_ops_available():
        h = torch.empty_like(xc)
        y = torch.empty(shape, device=xc.device, dtype=out_dtype)
        rstd = torch.empty((N,), device=xc.device, dtype=torch.float32)
        if N > 0:
            suffix = _res_rms_suffix(in_dtype, out_dtype)
            _launch_kernel(
                xc.device,
                f"fused_residual_rmsnorm_fwd_{suffix}",
                (N, 1, 1),
                (256, 1, 1),
                [
                    ctypes.c_void_p(xc.data_ptr()),
                    ctypes.c_void_p(rc.data_ptr()),
                    ctypes.c_void_p(wf.data_ptr()),
                    ctypes.c_void_p(h.data_ptr()),
                    ctypes.c_void_p(y.data_ptr()),
                    ctypes.c_void_p(rstd.data_ptr()),
                    ctypes.c_int64(N),
                    ctypes.c_int32(D),
                    ctypes.c_float(float(eps)),
                ],
            )
        return h, y, rstd

    h = xc + rc
    hf = h.float()
    rstd = torch.rsqrt(hf.pow(2).mean(dim=-1) + float(eps)).reshape(N)
    if hasattr(F, "rms_norm"):
        y = (F.rms_norm(hf, (D,), None, float(eps)).to(in_dtype) * weight).to(out_dtype)
    else:
        y = ((hf * rstd.reshape(*shape[:-1], 1)).to(in_dtype) * weight).to(out_dtype)
    return h, y, rstd


def _hip_residual_rmsnorm_bwd_impl(
    dy: torch.Tensor,
    dh_in: Optional[torch.Tensor],
    h: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    in_dtype = h.dtype
    out_dtype = torch.promote_types(in_dtype, weight.dtype)
    wf = weight.float().contiguous()
    shape = h.shape
    D = int(shape[-1])
    N = h.numel() // max(1, D)

    if h.device.type == "cuda" and in_dtype in (torch.float32, torch.bfloat16) and rocm_fused_ops_available():
        hc = h.contiguous()
        dy_c = dy.to(out_dtype).contiguous()
        has_dh = 1 if dh_in is not None else 0
        dh_c = dh_in.to(in_dtype).contiguous() if dh_in is not None else hc
        dx_buf = torch.empty_like(hc)
        G = max(1, min(N, 128))
        partial_dw = torch.zeros((G, D), device=hc.device, dtype=torch.float32)
        if N > 0:
            suffix = _res_rms_suffix(in_dtype, out_dtype)
            _launch_kernel(
                hc.device,
                f"fused_residual_rmsnorm_bwd_{suffix}",
                (G, 1, 1),
                (256, 1, 1),
                [
                    ctypes.c_void_p(dy_c.data_ptr()),
                    ctypes.c_void_p(dh_c.data_ptr()),
                    ctypes.c_void_p(hc.data_ptr()),
                    ctypes.c_void_p(wf.data_ptr()),
                    ctypes.c_void_p(rstd.contiguous().data_ptr()),
                    ctypes.c_void_p(dx_buf.data_ptr()),
                    ctypes.c_void_p(partial_dw.data_ptr()),
                    ctypes.c_int64(N),
                    ctypes.c_int32(D),
                    ctypes.c_int32(has_dh),
                ],
            )
        return dx_buf, partial_dw.sum(dim=0)

    hf = h.float().reshape(N, D)
    dy_f = dy.float().reshape(N, D)
    inv_rms = rstd.reshape(N, 1)
    y_hat = hf * inv_rms
    dy_w = dy_f * wf.unsqueeze(0)
    mean_dot = (dy_w * y_hat).mean(dim=-1, keepdim=True)
    dh_norm = inv_rms * (dy_w - y_hat * mean_dot)
    if dh_in is not None:
        dh_norm = dh_norm + dh_in.float().reshape(N, D)
    dx_buf = dh_norm.reshape(shape).to(in_dtype)
    dw = (dy_f * y_hat).sum(dim=0)
    return dx_buf, dw


def _hip_qknorm_rope_fwd_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    in_dtype = torch.promote_types(q.dtype, k.dtype)
    qc = q.to(in_dtype).contiguous()
    kc = k.to(in_dtype).contiguous()
    qwf = qw.float().contiguous()
    kwf = kw.float().contiguous()
    cosf = cos.float().contiguous()
    sinf = sin.float().contiguous()

    q_out_dtype = torch.promote_types(torch.promote_types(in_dtype, qw.dtype), cos.dtype)
    k_out_dtype = torch.promote_types(torch.promote_types(in_dtype, kw.dtype), cos.dtype)
    out_dtype = torch.promote_types(q_out_dtype, k_out_dtype)

    B, H_q, T, D = qc.shape
    H_kv = kc.shape[1]
    B_cos = int(cosf.shape[0])

    if qc.device.type == "cuda" and in_dtype in (torch.float32, torch.bfloat16) and rocm_fused_ops_available():
        q_out = torch.empty((B, H_q, T, D), device=qc.device, dtype=out_dtype)
        k_out = torch.empty((B, H_kv, T, D), device=kc.device, dtype=out_dtype)
        rstd_q = torch.empty((B, H_q, T), device=qc.device, dtype=torch.float32)
        rstd_k = torch.empty((B, H_kv, T), device=kc.device, dtype=torch.float32)
        if B * T > 0:
            suffix = _res_rms_suffix(in_dtype, out_dtype)
            _launch_kernel(
                qc.device,
                f"fused_qknorm_rope_fwd_{suffix}",
                (B * T, H_q + H_kv, 1),
                (256, 1, 1),
                [
                    ctypes.c_void_p(qc.data_ptr()),
                    ctypes.c_void_p(kc.data_ptr()),
                    ctypes.c_void_p(qwf.data_ptr()),
                    ctypes.c_void_p(kwf.data_ptr()),
                    ctypes.c_void_p(cosf.data_ptr()),
                    ctypes.c_void_p(sinf.data_ptr()),
                    ctypes.c_void_p(q_out.data_ptr()),
                    ctypes.c_void_p(k_out.data_ptr()),
                    ctypes.c_void_p(rstd_q.data_ptr()),
                    ctypes.c_void_p(rstd_k.data_ptr()),
                    ctypes.c_int32(B),
                    ctypes.c_int32(H_q),
                    ctypes.c_int32(H_kv),
                    ctypes.c_int32(T),
                    ctypes.c_int32(D),
                    ctypes.c_int32(B_cos),
                    ctypes.c_float(float(eps)),
                ],
            )
        return q_out.to(q_out_dtype), k_out.to(k_out_dtype), rstd_q, rstd_k

    rstd_q = torch.rsqrt(qc.float().pow(2).mean(dim=-1) + float(eps))
    rstd_k = torch.rsqrt(kc.float().pow(2).mean(dim=-1) + float(eps))
    q_out, k_out = _qknorm_rope_ref(qc, kc, qw, kw, cos, sin, float(eps))
    return q_out.to(q_out_dtype), k_out.to(k_out_dtype), rstd_q, rstd_k


def _hip_qknorm_rope_bwd_impl(
    dq_out: Optional[torch.Tensor],
    dk_out: Optional[torch.Tensor],
    q: torch.Tensor,
    k: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rstd_q: torch.Tensor,
    rstd_k: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    in_dtype = torch.promote_types(q.dtype, k.dtype)
    qc = q.to(in_dtype).contiguous()
    kc = k.to(in_dtype).contiguous()
    qwf = qw.float().contiguous()
    kwf = kw.float().contiguous()
    cosf = cos.float().contiguous()
    sinf = sin.float().contiguous()

    q_out_dtype = torch.promote_types(torch.promote_types(in_dtype, qw.dtype), cos.dtype)
    k_out_dtype = torch.promote_types(torch.promote_types(in_dtype, kw.dtype), cos.dtype)
    out_dtype = torch.promote_types(q_out_dtype, k_out_dtype)

    B, H_q, T, D = qc.shape
    H_kv = kc.shape[1]
    B_cos = int(cosf.shape[0])

    if qc.device.type == "cuda" and in_dtype in (torch.float32, torch.bfloat16) and rocm_fused_ops_available():
        dq_c = dq_out.to(out_dtype).contiguous() if dq_out is not None else torch.zeros_like(qc, dtype=out_dtype)
        dk_c = dk_out.to(out_dtype).contiguous() if dk_out is not None else torch.zeros_like(kc, dtype=out_dtype)
        dq_in = torch.empty_like(qc)
        dk_in = torch.empty_like(kc)
        G = max(1, min(B * T * max(H_q, H_kv), 128))
        partial_dqw = torch.zeros((G, D), device=qc.device, dtype=torch.float32)
        partial_dkw = torch.zeros((G, D), device=kc.device, dtype=torch.float32)
        if B * T > 0:
            suffix = _res_rms_suffix(in_dtype, out_dtype)
            _launch_kernel(
                qc.device,
                f"fused_qknorm_rope_bwd_{suffix}",
                (G, 2, 1),
                (256, 1, 1),
                [
                    ctypes.c_void_p(dq_c.data_ptr()),
                    ctypes.c_void_p(dk_c.data_ptr()),
                    ctypes.c_void_p(qc.data_ptr()),
                    ctypes.c_void_p(kc.data_ptr()),
                    ctypes.c_void_p(qwf.data_ptr()),
                    ctypes.c_void_p(kwf.data_ptr()),
                    ctypes.c_void_p(cosf.data_ptr()),
                    ctypes.c_void_p(sinf.data_ptr()),
                    ctypes.c_void_p(rstd_q.contiguous().data_ptr()),
                    ctypes.c_void_p(rstd_k.contiguous().data_ptr()),
                    ctypes.c_void_p(dq_in.data_ptr()),
                    ctypes.c_void_p(dk_in.data_ptr()),
                    ctypes.c_void_p(partial_dqw.data_ptr()),
                    ctypes.c_void_p(partial_dkw.data_ptr()),
                    ctypes.c_int32(B),
                    ctypes.c_int32(H_q),
                    ctypes.c_int32(H_kv),
                    ctypes.c_int32(T),
                    ctypes.c_int32(D),
                    ctypes.c_int32(B_cos),
                ],
            )
        return dq_in, dk_in, partial_dqw.sum(dim=0), partial_dkw.sum(dim=0)

    half = D // 2
    c_u = cosf.unsqueeze(1)
    s_u = sinf.unsqueeze(1)

    def _bwd_one(
        dout: Optional[torch.Tensor], x: torch.Tensor, w: torch.Tensor, rstd: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if dout is None:
            return torch.zeros_like(x), torch.zeros((D,), device=x.device, dtype=torch.float32)
        g = dout.float()
        g1, g2 = g[..., :half], g[..., half:]
        c1, c2 = c_u[..., :half], c_u[..., half:]
        s1, s2 = s_u[..., :half], s_u[..., half:]
        dy = torch.cat((g1 * c1 + g2 * s2, -g1 * s1 + g2 * c2), dim=-1)
        inv_r = rstd.unsqueeze(-1)
        y_hat = x.float() * inv_r
        dy_w = dy * w
        mean_dot = (dy_w * y_hat).mean(dim=-1, keepdim=True)
        dx = (inv_r * (dy_w - y_hat * mean_dot)).to(in_dtype)
        dw = (dy * y_hat).sum(dim=(0, 1, 2))
        return dx, dw

    dq_in, dqw = _bwd_one(dq_out, qc, qwf, rstd_q)
    dk_in, dkw = _bwd_one(dk_out, kc, kwf, rstd_k)
    return dq_in, dk_in, dqw, dkw


def _hip_swiglu_fwd_impl(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    dtype = torch.promote_types(gate.dtype, up.dtype)
    gc = gate.to(dtype).contiguous()
    uc = up.to(dtype).contiguous()
    if gc.device.type == "cuda" and dtype in (torch.float32, torch.bfloat16) and rocm_fused_ops_available():
        out = torch.empty_like(gc)
        n = gc.numel()
        if n > 0:
            suffix = "bf16" if dtype == torch.bfloat16 else "f32"
            blocks = min(65535, (n + 255) // 256)
            _launch_kernel(
                gc.device,
                f"fused_swiglu_fwd_{suffix}",
                (blocks, 1, 1),
                (256, 1, 1),
                [
                    ctypes.c_void_p(gc.data_ptr()),
                    ctypes.c_void_p(uc.data_ptr()),
                    ctypes.c_void_p(out.data_ptr()),
                    ctypes.c_int64(n),
                ],
            )
        return out
    return _swiglu_ref(gc, uc)


def _hip_swiglu_bwd_impl(
    dout: torch.Tensor, gate: torch.Tensor, up: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    dtype = torch.promote_types(gate.dtype, up.dtype)
    gc = gate.to(dtype).contiguous()
    uc = up.to(dtype).contiguous()
    dc = dout.to(dtype).contiguous()
    if gc.device.type == "cuda" and dtype in (torch.float32, torch.bfloat16) and rocm_fused_ops_available():
        dgate = torch.empty_like(gc)
        dup = torch.empty_like(uc)
        n = gc.numel()
        if n > 0:
            suffix = "bf16" if dtype == torch.bfloat16 else "f32"
            blocks = min(65535, (n + 255) // 256)
            _launch_kernel(
                gc.device,
                f"fused_swiglu_bwd_{suffix}",
                (blocks, 1, 1),
                (256, 1, 1),
                [
                    ctypes.c_void_p(dc.data_ptr()),
                    ctypes.c_void_p(gc.data_ptr()),
                    ctypes.c_void_p(uc.data_ptr()),
                    ctypes.c_void_p(dgate.data_ptr()),
                    ctypes.c_void_p(dup.data_ptr()),
                    ctypes.c_int64(n),
                ],
            )
        return dgate, dup

    df = dc.float()
    gf = gc.float()
    uf = uc.float()
    s = torch.sigmoid(gf)
    dup = (df * (gf * s)).to(dtype)
    dgate = (df * uf * s * (1.0 + gf * (1.0 - s))).to(dtype)
    return dgate, dup


# -----------------------------------------------------------------------------
# torch.library.custom_op registrations (0 graph breaks under torch.compile)
# -----------------------------------------------------------------------------
_HAS_CUSTOM_OP = hasattr(torch.library, "custom_op")

if _HAS_CUSTOM_OP:
    if not hasattr(getattr(torch.ops, "orrery", None), "fused_residual_rmsnorm_bwd"):

        @torch.library.custom_op(
            "orrery::fused_residual_rmsnorm_bwd",
            mutates_args=(),
            schema="(Tensor dy, Tensor? dh_in, Tensor h, Tensor weight, Tensor rstd) -> (Tensor, Tensor)",
        )
        def _fused_residual_rmsnorm_bwd_op(
            dy: torch.Tensor,
            dh_in: Optional[torch.Tensor],
            h: torch.Tensor,
            weight: torch.Tensor,
            rstd: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return _hip_residual_rmsnorm_bwd_impl(dy, dh_in, h, weight, rstd)

        @_fused_residual_rmsnorm_bwd_op.register_fake
        def _fused_residual_rmsnorm_bwd_fake(
            dy: torch.Tensor,
            dh_in: Optional[torch.Tensor],
            h: torch.Tensor,
            weight: torch.Tensor,
            rstd: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return (
                torch.empty_like(h),
                torch.empty((h.shape[-1],), device=h.device, dtype=torch.float32),
            )

    if not hasattr(getattr(torch.ops, "orrery", None), "fused_residual_rmsnorm_fwd"):

        @torch.library.custom_op(
            "orrery::fused_residual_rmsnorm_fwd",
            mutates_args=(),
            schema="(Tensor x, Tensor residual, Tensor weight, float eps) -> (Tensor, Tensor, Tensor)",
        )
        def _fused_residual_rmsnorm_fwd_op(
            x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return _hip_residual_rmsnorm_fwd_impl(x, residual, weight, eps)

        @_fused_residual_rmsnorm_fwd_op.register_fake
        def _fused_residual_rmsnorm_fwd_fake(
            x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            in_dtype = torch.promote_types(x.dtype, residual.dtype)
            out_dtype = torch.promote_types(in_dtype, weight.dtype)
            D = x.shape[-1]
            N = x.numel() // max(1, D)
            return (
                torch.empty(x.shape, device=x.device, dtype=in_dtype),
                torch.empty(x.shape, device=x.device, dtype=out_dtype),
                torch.empty((N,), device=x.device, dtype=torch.float32),
            )

        def _fused_residual_rmsnorm_setup_context(ctx, inputs, output):
            x, residual, weight, _eps = inputs
            h, _y, rstd = output
            ctx.save_for_backward(h, weight, rstd)
            ctx.x_dtype = x.dtype
            ctx.r_dtype = residual.dtype
            ctx.w_dtype = weight.dtype

        def _fused_residual_rmsnorm_autograd_bwd(ctx, dh_in, dy, _drstd):
            h, weight, rstd = ctx.saved_tensors
            if dy is None:
                dx = dh_in.to(ctx.x_dtype) if (dh_in is not None and ctx.needs_input_grad[0]) else None
                dr = dh_in.to(ctx.r_dtype) if (dh_in is not None and ctx.needs_input_grad[1]) else None
                dw = torch.zeros_like(weight) if ctx.needs_input_grad[2] else None
                return dx, dr, dw, None
            dx_buf, dw_f = torch.ops.orrery.fused_residual_rmsnorm_bwd(dy, dh_in, h, weight, rstd)
            dx = dx_buf.to(ctx.x_dtype) if ctx.needs_input_grad[0] else None
            dr = dx_buf.to(ctx.r_dtype) if ctx.needs_input_grad[1] else None
            dw = dw_f.to(ctx.w_dtype) if ctx.needs_input_grad[2] else None
            return dx, dr, dw, None

        _fused_residual_rmsnorm_fwd_op.register_autograd(
            _fused_residual_rmsnorm_autograd_bwd,
            setup_context=_fused_residual_rmsnorm_setup_context,
        )

    if not hasattr(getattr(torch.ops, "orrery", None), "fused_qknorm_rope_bwd"):

        @torch.library.custom_op(
            "orrery::fused_qknorm_rope_bwd",
            mutates_args=(),
            schema=(
                "(Tensor? dq_out, Tensor? dk_out, Tensor q, Tensor k, Tensor qw, Tensor kw, "
                "Tensor cos, Tensor sin, Tensor rstd_q, Tensor rstd_k) -> (Tensor, Tensor, Tensor, Tensor)"
            ),
        )
        def _fused_qknorm_rope_bwd_op(
            dq_out: Optional[torch.Tensor],
            dk_out: Optional[torch.Tensor],
            q: torch.Tensor,
            k: torch.Tensor,
            qw: torch.Tensor,
            kw: torch.Tensor,
            cos: torch.Tensor,
            sin: torch.Tensor,
            rstd_q: torch.Tensor,
            rstd_k: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            return _hip_qknorm_rope_bwd_impl(dq_out, dk_out, q, k, qw, kw, cos, sin, rstd_q, rstd_k)

        @_fused_qknorm_rope_bwd_op.register_fake
        def _fused_qknorm_rope_bwd_fake(
            dq_out: Optional[torch.Tensor],
            dk_out: Optional[torch.Tensor],
            q: torch.Tensor,
            k: torch.Tensor,
            qw: torch.Tensor,
            kw: torch.Tensor,
            cos: torch.Tensor,
            sin: torch.Tensor,
            rstd_q: torch.Tensor,
            rstd_k: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            in_dtype = torch.promote_types(q.dtype, k.dtype)
            D = q.shape[-1]
            return (
                torch.empty(q.shape, device=q.device, dtype=in_dtype),
                torch.empty(k.shape, device=k.device, dtype=in_dtype),
                torch.empty((D,), device=q.device, dtype=torch.float32),
                torch.empty((D,), device=k.device, dtype=torch.float32),
            )

    if not hasattr(getattr(torch.ops, "orrery", None), "fused_qknorm_rope_fwd"):

        @torch.library.custom_op(
            "orrery::fused_qknorm_rope_fwd",
            mutates_args=(),
            schema=(
                "(Tensor q, Tensor k, Tensor qw, Tensor kw, Tensor cos, Tensor sin, float eps) "
                "-> (Tensor, Tensor, Tensor, Tensor)"
            ),
        )
        def _fused_qknorm_rope_fwd_op(
            q: torch.Tensor,
            k: torch.Tensor,
            qw: torch.Tensor,
            kw: torch.Tensor,
            cos: torch.Tensor,
            sin: torch.Tensor,
            eps: float,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            return _hip_qknorm_rope_fwd_impl(q, k, qw, kw, cos, sin, eps)

        @_fused_qknorm_rope_fwd_op.register_fake
        def _fused_qknorm_rope_fwd_fake(
            q: torch.Tensor,
            k: torch.Tensor,
            qw: torch.Tensor,
            kw: torch.Tensor,
            cos: torch.Tensor,
            sin: torch.Tensor,
            eps: float,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            in_dtype = torch.promote_types(q.dtype, k.dtype)
            q_out_dtype = torch.promote_types(torch.promote_types(in_dtype, qw.dtype), cos.dtype)
            k_out_dtype = torch.promote_types(torch.promote_types(in_dtype, kw.dtype), cos.dtype)
            B, H_q, T, D = q.shape
            H_kv = k.shape[1]
            return (
                torch.empty((B, H_q, T, D), device=q.device, dtype=q_out_dtype),
                torch.empty((B, H_kv, T, D), device=k.device, dtype=k_out_dtype),
                torch.empty((B, H_q, T), device=q.device, dtype=torch.float32),
                torch.empty((B, H_kv, T), device=k.device, dtype=torch.float32),
            )

        def _fused_qknorm_rope_setup_context(ctx, inputs, output):
            q, k, qw, kw, cos, sin, _eps = inputs
            _q_out, _k_out, rstd_q, rstd_k = output
            ctx.save_for_backward(q, k, qw, kw, cos, sin, rstd_q, rstd_k)
            ctx.q_dtype = q.dtype
            ctx.k_dtype = k.dtype
            ctx.qw_dtype = qw.dtype
            ctx.kw_dtype = kw.dtype

        def _fused_qknorm_rope_autograd_bwd(ctx, dq_out, dk_out, _drq, _drk):
            q, k, qw, kw, cos, sin, rstd_q, rstd_k = ctx.saved_tensors
            dq_in, dk_in, dqw_f, dkw_f = torch.ops.orrery.fused_qknorm_rope_bwd(
                dq_out, dk_out, q, k, qw, kw, cos, sin, rstd_q, rstd_k
            )
            dq = dq_in.to(ctx.q_dtype) if ctx.needs_input_grad[0] else None
            dk = dk_in.to(ctx.k_dtype) if ctx.needs_input_grad[1] else None
            dqw = dqw_f.to(ctx.qw_dtype) if ctx.needs_input_grad[2] else None
            dkw = dkw_f.to(ctx.kw_dtype) if ctx.needs_input_grad[3] else None
            return dq, dk, dqw, dkw, None, None, None

        _fused_qknorm_rope_fwd_op.register_autograd(
            _fused_qknorm_rope_autograd_bwd,
            setup_context=_fused_qknorm_rope_setup_context,
        )

    if not hasattr(getattr(torch.ops, "orrery", None), "fused_swiglu_bwd"):

        @torch.library.custom_op(
            "orrery::fused_swiglu_bwd",
            mutates_args=(),
            schema="(Tensor dout, Tensor gate, Tensor up) -> (Tensor, Tensor)",
        )
        def _fused_swiglu_bwd_op(
            dout: torch.Tensor, gate: torch.Tensor, up: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return _hip_swiglu_bwd_impl(dout, gate, up)

        @_fused_swiglu_bwd_op.register_fake
        def _fused_swiglu_bwd_fake(
            dout: torch.Tensor, gate: torch.Tensor, up: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            dtype = torch.promote_types(gate.dtype, up.dtype)
            return (
                torch.empty(gate.shape, device=gate.device, dtype=dtype),
                torch.empty(up.shape, device=up.device, dtype=dtype),
            )

    if not hasattr(getattr(torch.ops, "orrery", None), "fused_swiglu_fwd"):

        @torch.library.custom_op(
            "orrery::fused_swiglu_fwd",
            mutates_args=(),
            schema="(Tensor gate, Tensor up) -> Tensor",
        )
        def _fused_swiglu_fwd_op(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
            return _hip_swiglu_fwd_impl(gate, up)

        @_fused_swiglu_fwd_op.register_fake
        def _fused_swiglu_fwd_fake(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
            dtype = torch.promote_types(gate.dtype, up.dtype)
            return torch.empty(gate.shape, device=gate.device, dtype=dtype)

        def _fused_swiglu_setup_context(ctx, inputs, output):
            gate, up = inputs
            ctx.save_for_backward(gate, up)
            ctx.gate_dtype = gate.dtype
            ctx.up_dtype = up.dtype

        def _fused_swiglu_autograd_bwd(ctx, dout):
            gate, up = ctx.saved_tensors
            dgate, dup = torch.ops.orrery.fused_swiglu_bwd(dout, gate, up)
            dg = dgate.to(ctx.gate_dtype) if ctx.needs_input_grad[0] else None
            du = dup.to(ctx.up_dtype) if ctx.needs_input_grad[1] else None
            return dg, du

        _fused_swiglu_fwd_op.register_autograd(
            _fused_swiglu_autograd_bwd,
            setup_context=_fused_swiglu_setup_context,
        )


# -----------------------------------------------------------------------------
# Public fused elementwise API (torch.library.custom_op on ROCm, exact PyTorch fallback elsewhere)
# -----------------------------------------------------------------------------
def _fused_residual_rmsnorm_hip(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float):
    h, y, _ = torch.ops.orrery.fused_residual_rmsnorm_fwd(x, residual, weight, float(eps))
    return h, y


def _fused_qknorm_rope_hip(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
):
    q_out, k_out, _, _ = torch.ops.orrery.fused_qknorm_rope_fwd(q, k, q_weight, k_weight, cos, sin, float(eps))
    return q_out, k_out


def _fused_swiglu_hip(gate: torch.Tensor, up: torch.Tensor):
    return torch.ops.orrery.fused_swiglu_fwd(gate, up)


def fused_residual_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    force_reference: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``(h = x + residual, RMSNorm(h, weight, eps))`` in one fused kernel on ROCm."""
    if _HAS_CUSTOM_OP and _can_use_hip_tensor(x, force_reference=force_reference) and residual.dtype in (torch.float32, torch.bfloat16):
        return _fused_residual_rmsnorm_hip(x, residual, weight, eps)
    return _residual_rmsnorm_ref(x, residual, weight, eps)


def fused_qknorm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-6,
    *,
    force_reference: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``(apply_rope(RMSNorm(q), cos, sin), apply_rope(RMSNorm(k), cos, sin))`` in one kernel on ROCm."""
    if (
        _HAS_CUSTOM_OP
        and _can_use_hip_tensor(q, force_reference=force_reference)
        and k.dtype in (torch.float32, torch.bfloat16)
        and q.ndim == 4
        and k.ndim == 4
        and q.shape[-1] == k.shape[-1]
        and (q.shape[-1] % 2 == 0)
    ):
        return _fused_qknorm_rope_hip(q, k, q_weight, k_weight, cos, sin, eps)
    return _qknorm_rope_ref(q, k, q_weight, k_weight, cos, sin, eps)


def fused_swiglu(
    gate: torch.Tensor,
    up: torch.Tensor,
    *,
    force_reference: bool = False,
) -> torch.Tensor:
    """Compute ``F.silu(gate) * up`` in one fused kernel on ROCm."""
    if _HAS_CUSTOM_OP and _can_use_hip_tensor(gate, force_reference=force_reference) and up.dtype in (torch.float32, torch.bfloat16):
        return _fused_swiglu_hip(gate, up)
    return _swiglu_ref(gate, up)


# -----------------------------------------------------------------------------
# 4. Zero-Checkpoint Chunked Linear Cross-Entropy (eliminates nested checkpointing on ROCm)
# -----------------------------------------------------------------------------
def _ce_chunk_eval_and_grad(
    logits_raw: torch.Tensor,
    y_chunk: torch.Tensor,
    *,
    softcap: float,
    scale_ce: float | torch.Tensor,
    scale_z: float | torch.Tensor,
    need_grad: bool,
    use_hip_kernel: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Evaluate chunk summed CE, summed z-loss, and optional in-place ``dlogits`` overwriting ``logits_raw``."""
    C, V = int(logits_raw.shape[0]), int(logits_raw.shape[1])
    if use_hip_kernel and logits_raw.device.type == "cuda" and logits_raw.dtype in (torch.float32, torch.bfloat16):
        lc = logits_raw if logits_raw.is_contiguous() else logits_raw.contiguous()
        yc = y_chunk.to(dtype=torch.int64, device=lc.device).contiguous()
        ce_row = torch.empty((C,), device=lc.device, dtype=torch.float32)
        z_row = torch.empty((C,), device=lc.device, dtype=torch.float32)
        # In-place dlogits overwrite (lc == dlogits_out): 512 x 32768 x 2 B = 32 MiB fits RDNA4's 32 MB Infinity Cache.
        sc_ce = float(scale_ce.item()) if isinstance(scale_ce, torch.Tensor) else float(scale_ce)
        sc_z = float(scale_z.item()) if isinstance(scale_z, torch.Tensor) else float(scale_z)
        suffix = "bf16" if lc.dtype == torch.bfloat16 else "f32"
        _launch_kernel(
            lc.device,
            f"online_ce_fwd_bwd_{suffix}",
            (C, 1, 1),
            (256, 1, 1),
            [
                ctypes.c_void_p(lc.data_ptr()),
                ctypes.c_void_p(yc.data_ptr()),
                ctypes.c_void_p(lc.data_ptr()),
                ctypes.c_void_p(ce_row.data_ptr()),
                ctypes.c_void_p(z_row.data_ptr()),
                ctypes.c_int32(C),
                ctypes.c_int32(V),
                ctypes.c_float(float(softcap)),
                ctypes.c_float(sc_ce),
                ctypes.c_float(sc_z),
                ctypes.c_int32(1 if need_grad else 0),
            ],
        )
        return ce_row.sum(), z_row.sum(), (lc if need_grad else None)

    logits_f = logits_raw.float()
    cap_deriv: torch.Tensor | None = None
    if softcap > 0.0:
        th = torch.tanh(logits_f / softcap)
        logits_f = th * softcap
        if need_grad:
            cap_deriv = th.mul_(th).neg_().add_(1.0)

    valid_mask = y_chunk != -100
    safe_y = torch.where(valid_mask, y_chunk, torch.zeros_like(y_chunk))
    lse = torch.logsumexp(logits_f, dim=-1)  # [C]
    target_logits = logits_f.gather(1, safe_y.unsqueeze(1)).squeeze(1)
    m_f = valid_mask.to(torch.float32)
    ce_sum = ((lse - target_logits) * m_f).sum()
    z_sum = (lse.square() * m_f).sum()

    if not need_grad:
        return ce_sum, z_sum, None

    # In-place softmax + dlogits overwrite: zero probs.clone() / zero extra [C, V] buffer.
    logits_f.sub_(lse.unsqueeze(-1)).exp_()
    has_ce = isinstance(scale_ce, torch.Tensor) or scale_ce != 0.0
    has_z = isinstance(scale_z, torch.Tensor) or scale_z != 0.0
    if has_ce and has_z:
        logits_f.mul_((scale_ce + 2.0 * scale_z * lse).unsqueeze(-1))
        rows = torch.arange(C, device=logits_f.device)
        logits_f[rows, safe_y] -= scale_ce
    elif has_ce:
        rows = torch.arange(C, device=logits_f.device)
        logits_f[rows, safe_y] -= 1.0
        if isinstance(scale_ce, torch.Tensor) or scale_ce != 1.0:
            logits_f.mul_(scale_ce)
    elif has_z:
        logits_f.mul_((2.0 * scale_z * lse).unsqueeze(-1))
    else:
        logits_f.zero_()
    logits_f.mul_(m_f.unsqueeze(-1))
    if cap_deriv is not None:
        logits_f.mul_(cap_deriv)
    if logits_f.data_ptr() != logits_raw.data_ptr():
        logits_raw.copy_(logits_f)
    return ce_sum, z_sum, logits_raw


def _resolve_mm_dtype(flat_h: torch.Tensor, weight: torch.Tensor) -> torch.dtype:
    dev_type = flat_h.device.type
    if torch.is_autocast_enabled(dev_type):
        return torch.get_autocast_dtype(dev_type)
    return torch.promote_types(flat_h.dtype, weight.dtype)


def _alloc_dw_accum(
    weight: torch.Tensor, mm_dtype: torch.dtype, n_chunks: int
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Allocate ``grad_w`` accumulator with zero per-chunk FP32 ``dw_c.float()`` temporaries.

    - Standard training (``mm_dtype == fp32``, matching weight dtype, or ``<= 8`` chunks such as ``T<=4096`` at
      ``chunk_size=512``): accumulate directly into ``grad_w_acc`` (``mm_dtype``) via in-place ``addmm_`` (0 B
      per-chunk temporaries, 128 MiB BF16 footprint instead of 640 MiB peak).
    - High-chunk-count BF16 with FP32 master weights (``n_chunks > 8``): reuse a single pre-allocated ``dw_buf``
      (``mm_dtype``) with ``torch.mm(..., out=dw_buf)`` + in-place mixed-dtype ``grad_w_acc.add_(dw_buf)`` (0 B
      FP32 ``dw_c.float()`` temporary).
    """
    if mm_dtype == torch.float32 or weight.dtype == mm_dtype or n_chunks <= 8:
        return torch.zeros(weight.shape, device=weight.device, dtype=mm_dtype), None
    grad_w_acc = torch.zeros(weight.shape, device=weight.device, dtype=torch.float32)
    dw_buf = torch.empty(weight.shape, device=weight.device, dtype=mm_dtype)
    return grad_w_acc, dw_buf


def _accum_dw_chunk(
    grad_w_acc: torch.Tensor, dw_buf: torch.Tensor | None, dlogits: torch.Tensor, h_mm: torch.Tensor
) -> None:
    if dw_buf is None:
        grad_w_acc.addmm_(dlogits.transpose(0, 1), h_mm)
    else:
        torch.mm(dlogits.transpose(0, 1), h_mm, out=dw_buf)
        grad_w_acc.add_(dw_buf)


def _pad_ce_tail_chunk(
    h_mm: torch.Tensor, y_c: torch.Tensor, chunk_size: int
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Pad an unaligned CUDA tail chunk (e.g. 511 -> 512) to a multiple of 16 so hipBLASLt/rocBLAS hits fast tiles.

    Padded rows carry zero hidden states and ``ignore_index=-100`` targets, so CE loss, z-loss, ``dlogits``,
    and ``grad_w`` accumulation remain mathematically exact.
    """
    cur_c = int(h_mm.shape[0])
    if h_mm.device.type != "cuda" or chunk_size < 16 or (cur_c % 16) == 0:
        return h_mm, y_c, cur_c
    padded_c = min(chunk_size, ((cur_c + 15) // 16) * 16)
    if padded_c <= cur_c:
        return h_mm, y_c, cur_c
    pad = padded_c - cur_c
    h_pad = torch.zeros((padded_c, int(h_mm.shape[1])), device=h_mm.device, dtype=h_mm.dtype)
    h_pad[:cur_c].copy_(h_mm)
    y_pad = torch.full((padded_c,), -100, device=y_c.device, dtype=y_c.dtype)
    y_pad[:cur_c].copy_(y_c)
    return h_pad, y_pad, padded_c


def _chunked_ce_fwd_impl(
    flat_h: torch.Tensor,
    weight: torch.Tensor,
    flat_y: torch.Tensor,
    chunk_size: int,
    softcap: float,
    use_hip_kernel: bool,
    mm_bf16: bool,
    need_h: bool,
    need_w: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-pass chunked linear CE computing loss + optional ``(grad_h, grad_w_raw, inv_denom)``."""
    n = int(flat_h.shape[0])
    need_grad = need_h or need_w

    if n == 0:
        zero = flat_h.new_zeros((), dtype=torch.float32)
        one = flat_h.new_ones((), dtype=torch.float32)
        gh = torch.zeros_like(flat_h) if need_h else flat_h.new_empty(0)
        gw = torch.zeros_like(weight) if need_w else weight.new_empty(0)
        return zero, gh, gw, one

    denom = (flat_y != -100).sum().clamp(min=1).to(torch.float32)
    inv_denom = 1.0 / denom
    mm_dtype = torch.bfloat16 if mm_bf16 else torch.promote_types(flat_h.dtype, weight.dtype)
    w_mm = weight.detach().to(mm_dtype)
    w_mm_t = w_mm.transpose(0, 1)
    n_chunks = (n + chunk_size - 1) // chunk_size
    grad_h = torch.empty_like(flat_h) if need_h else None
    grad_w_acc, dw_buf = _alloc_dw_accum(weight, mm_dtype, n_chunks) if need_w else (None, None)
    max_chunk = min(chunk_size, ((n + 15) // 16) * 16) if (flat_h.device.type == "cuda" and chunk_size >= 16) else min(chunk_size, n)
    logits_buf = torch.empty((max_chunk, int(weight.shape[0])), device=flat_h.device, dtype=mm_dtype)
    ce_total = flat_h.new_zeros((), dtype=torch.float32)

    with torch.no_grad():
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            cur_c = end - start
            h_mm = flat_h.detach()[start:end].to(mm_dtype)
            y_c = flat_y[start:end]
            h_run, y_run, run_c = _pad_ce_tail_chunk(h_mm, y_c, chunk_size)
            logits_raw = logits_buf[:run_c]
            torch.mm(h_run, w_mm_t, out=logits_raw)
            ce_c, _, dlogits = _ce_chunk_eval_and_grad(
                logits_raw,
                y_run,
                softcap=softcap,
                scale_ce=1.0,
                scale_z=0.0,
                need_grad=need_grad,
                use_hip_kernel=use_hip_kernel,
            )
            ce_total = ce_total + ce_c
            if dlogits is not None:
                if grad_h is not None:
                    if run_c == cur_c and grad_h.dtype == mm_dtype:
                        torch.mm(dlogits, w_mm, out=grad_h[start:end])
                    else:
                        dh_chunk = torch.mm(dlogits, w_mm)
                        grad_h[start:end].copy_(dh_chunk[:cur_c])
                if grad_w_acc is not None:
                    _accum_dw_chunk(grad_w_acc, dw_buf, dlogits, h_run)

        if grad_h is not None:
            grad_h.mul_(inv_denom.to(grad_h.dtype))
        # Defer grad_w_acc FP32 cast and inv_denom * grad_ce scaling to backward: saves 134 MiB saved-tensor
        # VRAM (keeps BF16 accumulator) and avoids two full [V, D] FP32 sweeps per microstep.
        gw_out = grad_w_acc if grad_w_acc is not None else weight.new_empty(0)

    ce_loss = ce_total * inv_denom
    gh_out = grad_h if grad_h is not None else flat_h.new_empty(0)
    return ce_loss, gh_out, gw_out, inv_denom


def _chunked_ce_zloss_fwd_impl(
    flat_h: torch.Tensor,
    weight: torch.Tensor,
    flat_y: torch.Tensor,
    chunk_size: int,
    softcap: float,
    use_hip_kernel: bool,
    mm_bf16: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n = int(flat_h.shape[0])
    denom = (flat_y != -100).sum().clamp(min=1).to(torch.float32)
    inv_denom = 1.0 / denom
    mm_dtype = torch.bfloat16 if mm_bf16 else torch.promote_types(flat_h.dtype, weight.dtype)
    ce_total = flat_h.new_zeros((), dtype=torch.float32)
    z_total = flat_h.new_zeros((), dtype=torch.float32)

    if n > 0:
        w_mm_t = weight.detach().to(mm_dtype).transpose(0, 1)
        logits_buf = torch.empty((min(chunk_size, n), int(weight.shape[0])), device=flat_h.device, dtype=mm_dtype)
        with torch.no_grad():
            for start in range(0, n, chunk_size):
                end = min(start + chunk_size, n)
                cur_c = end - start
                h_mm = flat_h.detach()[start:end].to(mm_dtype)
                logits_raw = logits_buf[:cur_c]
                torch.mm(h_mm, w_mm_t, out=logits_raw)
                ce_c, z_c, _ = _ce_chunk_eval_and_grad(
                    logits_raw,
                    flat_y[start:end],
                    softcap=softcap,
                    scale_ce=0.0,
                    scale_z=0.0,
                    need_grad=False,
                    use_hip_kernel=use_hip_kernel,
                )
                ce_total = ce_total + ce_c
                z_total = z_total + z_c
    return ce_total * inv_denom, z_total * inv_denom, inv_denom


def _chunked_ce_zloss_bwd_impl(
    grad_ce: Optional[torch.Tensor],
    grad_z: Optional[torch.Tensor],
    flat_h: torch.Tensor,
    weight: torch.Tensor,
    flat_y: torch.Tensor,
    inv_denom: torch.Tensor,
    chunk_size: int,
    softcap: float,
    use_hip_kernel: bool,
    mm_bf16: bool,
    need_h: bool,
    need_w: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    n = int(flat_h.shape[0])
    if n == 0 or not (need_h or need_w):
        gh = torch.zeros_like(flat_h) if need_h else flat_h.new_empty(0)
        gw = torch.zeros_like(weight) if need_w else weight.new_empty(0)
        return gh, gw

    scale_ce: float | torch.Tensor = (grad_ce.float() * inv_denom) if grad_ce is not None else 0.0
    scale_z: float | torch.Tensor = (grad_z.float() * inv_denom) if grad_z is not None else 0.0
    mm_dtype = torch.bfloat16 if mm_bf16 else torch.promote_types(flat_h.dtype, weight.dtype)
    w_mm = weight.detach().to(mm_dtype)
    w_mm_t = w_mm.transpose(0, 1)
    n_chunks = (n + chunk_size - 1) // chunk_size
    grad_h = torch.empty_like(flat_h) if need_h else None
    grad_w_acc, dw_buf = _alloc_dw_accum(weight, mm_dtype, n_chunks) if need_w else (None, None)
    logits_buf = torch.empty((min(chunk_size, n), int(weight.shape[0])), device=flat_h.device, dtype=mm_dtype)

    with torch.no_grad():
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            cur_c = end - start
            h_mm = flat_h.detach()[start:end].to(mm_dtype)
            logits_raw = logits_buf[:cur_c]
            torch.mm(h_mm, w_mm_t, out=logits_raw)
            _, _, dlogits = _ce_chunk_eval_and_grad(
                logits_raw,
                flat_y[start:end],
                softcap=softcap,
                scale_ce=scale_ce,
                scale_z=scale_z,
                need_grad=True,
                use_hip_kernel=use_hip_kernel,
            )
            assert dlogits is not None
            if grad_h is not None:
                if grad_h.dtype == mm_dtype:
                    torch.mm(dlogits, w_mm, out=grad_h[start:end])
                else:
                    grad_h[start:end] = torch.matmul(dlogits, w_mm).to(flat_h.dtype)
            if grad_w_acc is not None:
                _accum_dw_chunk(grad_w_acc, dw_buf, dlogits, h_mm)

    gh_out = grad_h if grad_h is not None else flat_h.new_empty(0)
    gw_out = grad_w_acc.to(weight.dtype) if grad_w_acc is not None else weight.new_empty(0)
    return gh_out, gw_out


if _HAS_CUSTOM_OP:
    if not hasattr(getattr(torch.ops, "orrery", None), "chunked_linear_ce_fwd"):

        @torch.library.custom_op(
            "orrery::chunked_linear_ce_fwd",
            mutates_args=(),
            schema=(
                "(Tensor flat_h, Tensor weight, Tensor flat_y, int chunk_size, float softcap, "
                "bool use_hip_kernel, bool mm_bf16, bool need_h, bool need_w) -> (Tensor, Tensor, Tensor, Tensor)"
            ),
        )
        def _chunked_linear_ce_fwd_op(
            flat_h: torch.Tensor,
            weight: torch.Tensor,
            flat_y: torch.Tensor,
            chunk_size: int,
            softcap: float,
            use_hip_kernel: bool,
            mm_bf16: bool,
            need_h: bool,
            need_w: bool,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            return _chunked_ce_fwd_impl(
                flat_h, weight, flat_y, chunk_size, softcap, use_hip_kernel, mm_bf16, need_h, need_w
            )

        @_chunked_linear_ce_fwd_op.register_fake
        def _chunked_linear_ce_fwd_fake(
            flat_h: torch.Tensor,
            weight: torch.Tensor,
            flat_y: torch.Tensor,
            chunk_size: int,
            softcap: float,
            use_hip_kernel: bool,
            mm_bf16: bool,
            need_h: bool,
            need_w: bool,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            n = int(flat_h.shape[0])
            mm_dtype = torch.bfloat16 if mm_bf16 else torch.promote_types(flat_h.dtype, weight.dtype)
            n_chunks = (n + chunk_size - 1) // chunk_size if n > 0 else 0
            gw_dtype = (
                mm_dtype
                if (n > 0 and (mm_dtype == torch.float32 or weight.dtype == mm_dtype or n_chunks <= 8))
                else weight.dtype
            )
            return (
                flat_h.new_empty((), dtype=torch.float32),
                torch.empty_like(flat_h) if need_h else flat_h.new_empty(0),
                weight.new_empty(weight.shape, dtype=gw_dtype) if need_w else weight.new_empty(0),
                flat_h.new_empty((), dtype=torch.float32),
            )

        def _chunked_linear_ce_setup_context(ctx, inputs, output):
            _flat_h, weight, _flat_y, _cs, _sc, _hip, _bf16, need_h, need_w = inputs
            _ce_loss, grad_h, grad_w, inv_denom = output
            ctx.save_for_backward(grad_h, grad_w, inv_denom)
            ctx.has_gh = bool(need_h)
            ctx.has_gw = bool(need_w)
            ctx.weight_dtype = weight.dtype

        def _chunked_linear_ce_autograd_bwd(ctx, grad_ce, _dgh, _dgw, _dinv):
            gh, gw, inv_denom = ctx.saved_tensors
            g_h = (gh * grad_ce.to(gh.dtype)) if (ctx.has_gh and ctx.needs_input_grad[0]) else None
            if ctx.has_gw and ctx.needs_input_grad[1]:
                scale_w = grad_ce.float() * inv_denom
                if gw.dtype == ctx.weight_dtype:
                    g_w = gw * scale_w.to(gw.dtype)
                else:
                    g_w = gw.to(ctx.weight_dtype).mul_(scale_w.to(ctx.weight_dtype))
            else:
                g_w = None
            return g_h, g_w, None, None, None, None, None, None, None

        _chunked_linear_ce_fwd_op.register_autograd(
            _chunked_linear_ce_autograd_bwd,
            setup_context=_chunked_linear_ce_setup_context,
        )

    if not hasattr(getattr(torch.ops, "orrery", None), "chunked_linear_ce_zloss_bwd"):

        @torch.library.custom_op(
            "orrery::chunked_linear_ce_zloss_bwd",
            mutates_args=(),
            schema=(
                "(Tensor? grad_ce, Tensor? grad_z, Tensor flat_h, Tensor weight, Tensor flat_y, "
                "Tensor inv_denom, int chunk_size, float softcap, bool use_hip_kernel, bool mm_bf16, "
                "bool need_h, bool need_w) -> (Tensor, Tensor)"
            ),
        )
        def _chunked_linear_ce_zloss_bwd_op(
            grad_ce: Optional[torch.Tensor],
            grad_z: Optional[torch.Tensor],
            flat_h: torch.Tensor,
            weight: torch.Tensor,
            flat_y: torch.Tensor,
            inv_denom: torch.Tensor,
            chunk_size: int,
            softcap: float,
            use_hip_kernel: bool,
            mm_bf16: bool,
            need_h: bool,
            need_w: bool,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return _chunked_ce_zloss_bwd_impl(
                grad_ce, grad_z, flat_h, weight, flat_y, inv_denom, chunk_size, softcap, use_hip_kernel, mm_bf16, need_h, need_w
            )

        @_chunked_linear_ce_zloss_bwd_op.register_fake
        def _chunked_linear_ce_zloss_bwd_fake(
            grad_ce: Optional[torch.Tensor],
            grad_z: Optional[torch.Tensor],
            flat_h: torch.Tensor,
            weight: torch.Tensor,
            flat_y: torch.Tensor,
            inv_denom: torch.Tensor,
            chunk_size: int,
            softcap: float,
            use_hip_kernel: bool,
            mm_bf16: bool,
            need_h: bool,
            need_w: bool,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return (
                torch.empty_like(flat_h) if need_h else flat_h.new_empty(0),
                torch.empty_like(weight) if need_w else weight.new_empty(0),
            )

    if not hasattr(getattr(torch.ops, "orrery", None), "chunked_linear_ce_zloss_fwd"):

        @torch.library.custom_op(
            "orrery::chunked_linear_ce_zloss_fwd",
            mutates_args=(),
            schema=(
                "(Tensor flat_h, Tensor weight, Tensor flat_y, int chunk_size, float softcap, "
                "bool use_hip_kernel, bool mm_bf16) -> (Tensor, Tensor, Tensor)"
            ),
        )
        def _chunked_linear_ce_zloss_fwd_op(
            flat_h: torch.Tensor,
            weight: torch.Tensor,
            flat_y: torch.Tensor,
            chunk_size: int,
            softcap: float,
            use_hip_kernel: bool,
            mm_bf16: bool,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return _chunked_ce_zloss_fwd_impl(flat_h, weight, flat_y, chunk_size, softcap, use_hip_kernel, mm_bf16)

        @_chunked_linear_ce_zloss_fwd_op.register_fake
        def _chunked_linear_ce_zloss_fwd_fake(
            flat_h: torch.Tensor,
            weight: torch.Tensor,
            flat_y: torch.Tensor,
            chunk_size: int,
            softcap: float,
            use_hip_kernel: bool,
            mm_bf16: bool,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return (
                flat_h.new_empty((), dtype=torch.float32),
                flat_h.new_empty((), dtype=torch.float32),
                flat_h.new_empty((), dtype=torch.float32),
            )

        def _chunked_linear_ce_zloss_setup_context(ctx, inputs, output):
            flat_h, weight, flat_y, chunk_size, softcap, use_hip_kernel, mm_bf16 = inputs
            _ce, _z, inv_denom = output
            ctx.save_for_backward(flat_h, weight, flat_y, inv_denom)
            ctx.chunk_size = int(chunk_size)
            ctx.softcap = float(softcap)
            ctx.use_hip_kernel = bool(use_hip_kernel)
            ctx.mm_bf16 = bool(mm_bf16)

        def _chunked_linear_ce_zloss_autograd_bwd(ctx, grad_ce, grad_z, _d_inv):
            flat_h, weight, flat_y, inv_denom = ctx.saved_tensors
            need_h = bool(ctx.needs_input_grad[0])
            need_w = bool(ctx.needs_input_grad[1])
            if not (need_h or need_w):
                return None, None, None, None, None, None, None
            gh, gw = torch.ops.orrery.chunked_linear_ce_zloss_bwd(
                grad_ce,
                grad_z,
                flat_h,
                weight,
                flat_y,
                inv_denom,
                ctx.chunk_size,
                ctx.softcap,
                ctx.use_hip_kernel,
                ctx.mm_bf16,
                need_h,
                need_w,
            )
            return (gh if need_h else None), (gw if need_w else None), None, None, None, None, None

        _chunked_linear_ce_zloss_fwd_op.register_autograd(
            _chunked_linear_ce_zloss_autograd_bwd,
            setup_context=_chunked_linear_ce_zloss_setup_context,
        )


def chunked_linear_cross_entropy(
    flat_h: torch.Tensor,
    lm_head_weight: torch.Tensor,
    flat_y: torch.Tensor,
    *,
    chunk_size: int = DEFAULT_ROCM_CE_CHUNK_SIZE,
    softcap: float = 0.0,
    z_loss: bool = False,
    prefer_liger: bool = False,
    force_reference: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Zero-checkpoint chunked linear cross-entropy (+ optional PaLM z-loss and logit softcap).

    Eliminates the ROCm-only ``torch.utils.checkpoint.checkpoint`` loop in ``_chunked_lm_loss``:
    - Defaults to ``chunk_size=512`` (32 MiB BF16 logits, fitting RDNA4's 32 MB Infinity Cache) with in-place
      ``dlogits`` overwrite and zero per-chunk ``dw_c.float()`` temporaries.
    - Registered via ``torch.library.custom_op`` (zero Dynamo graph breaks).
    - Keeps ``prefer_liger=False`` by default (live Node1 probing showed Liger Triton CE loses to tuned chunked CE
      on ``gfx1200``).
    """
    chunk_size = max(1, int(chunk_size))
    softcap = float(softcap) if softcap > 0.0 else 0.0

    if (
        prefer_liger
        and not force_reference
        and not z_loss
        and softcap == 0.0
        and flat_h.device.type == "cuda"
        and torch.is_grad_enabled()
    ):
        liger_fn = _get_liger_flce()
        if liger_fn is not None:
            return liger_fn(flat_h, lm_head_weight.to(flat_h.dtype), flat_y, ignore_index=-100)

    use_hip_kernel = _can_use_hip_tensor(flat_h, force_reference=force_reference)
    mm_bf16 = _resolve_mm_dtype(flat_h, lm_head_weight) == torch.bfloat16
    need_h = bool(torch.is_grad_enabled() and flat_h.requires_grad)
    need_w = bool(torch.is_grad_enabled() and lm_head_weight.requires_grad)

    if not (need_h or need_w):
        if _HAS_CUSTOM_OP:
            ce_val, z_val, _ = torch.ops.orrery.chunked_linear_ce_zloss_fwd(
                flat_h, lm_head_weight, flat_y, chunk_size, softcap, use_hip_kernel, mm_bf16
            )
        else:
            ce_val, z_val, _ = _chunked_ce_zloss_fwd_impl(
                flat_h, lm_head_weight, flat_y, chunk_size, softcap, use_hip_kernel, mm_bf16
            )
        return (ce_val, z_val) if z_loss else ce_val

    if z_loss:
        ce_val, z_val, _ = torch.ops.orrery.chunked_linear_ce_zloss_fwd(
            flat_h, lm_head_weight, flat_y, chunk_size, softcap, use_hip_kernel, mm_bf16
        )
        return ce_val, z_val

    ce_val, _, _, _ = torch.ops.orrery.chunked_linear_ce_fwd(
        flat_h, lm_head_weight, flat_y, chunk_size, softcap, use_hip_kernel, mm_bf16, need_h, need_w
    )
    return ce_val


# -----------------------------------------------------------------------------
# Model opt-in & ROCm TunableOp runtime helpers
# -----------------------------------------------------------------------------
def enable_rocm_fused_ops(model: nn.Module, *, enabled: bool = True) -> dict[str, Any]:
    """Toggle opt-in ROCm fused elementwise ops on every compatible module under ``model``.

    Runtime-only plain boolean attribute (never stored in ``config`` or ``state_dict``).
    """
    flag = bool(enabled)
    # Pre-warm modeling_orrery's module cache so torch.compile(--compile-mode blocks) never traces _load_sibling().
    if flag:
        modeling_mod = sys.modules.get("orrery.modeling_orrery")
        cache = getattr(modeling_mod, "_FUSED_ROCM_OPS_CACHE", None)
        if isinstance(cache, dict):
            cache["mod"] = sys.modules[__name__]
    blocks = 0
    gqa = 0
    swiglu = 0
    for mod in model.modules():
        cls_name = type(mod).__name__
        if cls_name == "OrreryBlock" and hasattr(mod, "_rocm_fused_ops"):
            mod._rocm_fused_ops = flag
            blocks += 1
        elif cls_name == "GroupedQueryAttention" and hasattr(mod, "_rocm_fused_ops"):
            mod._rocm_fused_ops = flag
            gqa += 1
        elif cls_name == "SwiGLUFFN" and hasattr(mod, "_rocm_fused_ops"):
            mod._rocm_fused_ops = flag
            swiglu += 1
    return {
        "enabled": flag,
        "blocks": blocks,
        "gqa": gqa,
        "swiglu": swiglu,
        "hip_kernels_available": rocm_fused_ops_available(),
    }


def configure_rocm_tunableop(
    tunableop_file: str | Path | None = None,
    *,
    tuning: bool = False,
    prefer_hipblaslt: bool = True,
    max_tuning_ms: int = 30,
    enable_aotriton: bool = True,
    environ: dict[str, str] | None = None,
) -> dict[str, str]:
    """Configure ROCm TunableOp / hipBLASLt / AOTriton runtime settings.

    Writes to ``environ`` (defaults to ``os.environ``) and, when operating on the live environment on a ROCm host
    with ``torch.cuda.tunable``, also applies the live PyTorch TunableOp API so settings take effect even if
    PyTorch was already imported.
    """
    target_env = os.environ if environ is None else environ
    updates: dict[str, str] = {
        "PYTORCH_TUNABLEOP_ENABLED": "1",
        "PYTORCH_TUNABLEOP_TUNING": "1" if tuning else "0",
        "PYTORCH_TUNABLEOP_MAX_TUNING_DURATION_MS": str(max(1, int(max_tuning_ms))),
    }
    if tunableop_file is not None:
        updates["PYTORCH_TUNABLEOP_FILENAME"] = str(tunableop_file)
    if prefer_hipblaslt:
        updates["TORCH_BLAS_PREFER_HIPBLASLT"] = "1"
    if enable_aotriton:
        updates["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = "1"

    target_env.update(updates)

    if environ is None and _is_hip() and torch.cuda.is_available():
        tunable = getattr(torch.cuda, "tunable", None)
        if tunable is not None:
            try:
                if hasattr(tunable, "enable"):
                    tunable.enable(True)
                if hasattr(tunable, "tuning_enable"):
                    tunable.tuning_enable(bool(tuning))
                if hasattr(tunable, "set_max_tuning_duration"):
                    tunable.set_max_tuning_duration(max(1, int(max_tuning_ms)))
                if tunableop_file is not None and hasattr(tunable, "set_filename"):
                    tunable.set_filename(str(tunableop_file))
                if tunableop_file is not None and Path(tunableop_file).is_file() and hasattr(tunable, "read_file"):
                    tunable.read_file(str(tunableop_file))
            except Exception as exc:
                _LOGGER.warning("Could not apply live torch.cuda.tunable settings: %s", exc)
    return updates
