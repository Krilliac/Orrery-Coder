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
DEFAULT_ROCM_CE_CHUNK_SIZE = max(64, int(os.environ.get("ORRERY_ROCM_CE_CHUNK_SIZE", "512")))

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

// Wave32/Wave64-agnostic warp-shuffle block reductions (3 barriers instead of 9; the last one makes reusing ``smem`` safe).
__device__ __forceinline__ float block_reduce_sum_256(float val, float* smem) {
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int nthreads = blockDim.x * blockDim.y;
    const int lane = tid & (warpSize - 1);
    const int wid = tid / warpSize;
    const int nwarps = (nthreads + warpSize - 1) / warpSize;
    for (int offset = warpSize >> 1; offset > 0; offset >>= 1) {
        val += __shfl_xor(val, offset, warpSize);
    }
    if (lane == 0) {
        smem[wid] = val;
    }
    __syncthreads();
    if (wid == 0) {
        val = (lane < nwarps) ? smem[lane] : 0.0f;
        for (int offset = warpSize >> 1; offset > 0; offset >>= 1) {
            val += __shfl_xor(val, offset, warpSize);
        }
        if (lane == 0) {
            smem[0] = val;
        }
    }
    __syncthreads();
    // Read the result, then hold every thread at a barrier. A caller that reuses ``smem`` for a second reduction
    // (the CE kernel: max, then sum) would otherwise let a fast wave overwrite smem[0] before a slow wave read it.
    const auto reduced = smem[0];
    __syncthreads();
    return reduced;
}

__device__ __forceinline__ float block_reduce_max_256(float val, float* smem) {
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int nthreads = blockDim.x * blockDim.y;
    const int lane = tid & (warpSize - 1);
    const int wid = tid / warpSize;
    const int nwarps = (nthreads + warpSize - 1) / warpSize;
    for (int offset = warpSize >> 1; offset > 0; offset >>= 1) {
        float other = __shfl_xor(val, offset, warpSize);
        if (other > val) {
            val = other;
        }
    }
    if (lane == 0) {
        smem[wid] = val;
    }
    __syncthreads();
    if (wid == 0) {
        val = (lane < nwarps) ? smem[lane] : -INFINITY;
        for (int offset = warpSize >> 1; offset > 0; offset >>= 1) {
            float other = __shfl_xor(val, offset, warpSize);
            if (other > val) {
                val = other;
            }
        }
        if (lane == 0) {
            smem[0] = val;
        }
    }
    __syncthreads();
    // Read the result, then hold every thread at a barrier. A caller that reuses ``smem`` for a second reduction
    // (the CE kernel: max, then sum) would otherwise let a fast wave overwrite smem[0] before a slow wave read it.
    const auto reduced = smem[0];
    __syncthreads();
    return reduced;
}

__device__ __forceinline__ uint32_t block_reduce_max_u32(uint32_t val, uint32_t* smem) {
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int nthreads = blockDim.x * blockDim.y;
    const int lane = tid & (warpSize - 1);
    const int wid = tid / warpSize;
    const int nwarps = (nthreads + warpSize - 1) / warpSize;
    for (int offset = warpSize >> 1; offset > 0; offset >>= 1) {
        uint32_t other = __shfl_xor(val, offset, warpSize);
        if (other > val) {
            val = other;
        }
    }
    if (lane == 0) {
        smem[wid] = val;
    }
    __syncthreads();
    if (wid == 0) {
        val = (lane < nwarps) ? smem[lane] : 0u;
        for (int offset = warpSize >> 1; offset > 0; offset >>= 1) {
            uint32_t other = __shfl_xor(val, offset, warpSize);
            if (other > val) {
                val = other;
            }
        }
        if (lane == 0) {
            smem[0] = val;
        }
    }
    __syncthreads();
    // Read the result, then hold every thread at a barrier. A caller that reuses ``smem`` for a second reduction
    // (the CE kernel: max, then sum) would otherwise let a fast wave overwrite smem[0] before a slow wave read it.
    const auto reduced = smem[0];
    __syncthreads();
    return reduced;
}

__device__ __forceinline__ void bf16x2_to_f32(uint32_t packed, float& a, float& b) {
    a = __uint_as_float(packed << 16);
    b = __uint_as_float(packed & 0xffff0000u);
}

__device__ __forceinline__ uint32_t f32x2_to_bf16x2(float a, float b) {
    uint32_t lo = static_cast<uint32_t>(f32_to_bf16(a));
    uint32_t hi = static_cast<uint32_t>(f32_to_bf16(b));
    return lo | (hi << 16);
}

// Preserves NaN while clamping finite values to [-max_v, max_v].
__device__ __forceinline__ float clamp_fp8_preserve_nan(float v, float max_v) {
    return (v > max_v) ? max_v : ((v < -max_v) ? -max_v : v);
}

#if defined(ORRERY_RDNA4_PK_FP8) && ORRERY_RDNA4_PK_FP8
__device__ __forceinline__ uint32_t pack4_ocp_e4m3(float f0, float f1, float f2, float f3) {
    f0 = clamp_fp8_preserve_nan(f0, 448.0f);
    f1 = clamp_fp8_preserve_nan(f1, 448.0f);
    f2 = clamp_fp8_preserve_nan(f2, 448.0f);
    f3 = clamp_fp8_preserve_nan(f3, 448.0f);
    uint32_t pk = __builtin_amdgcn_cvt_pk_fp8_f32(f0, f1, 0u, false);
    pk = __builtin_amdgcn_cvt_pk_fp8_f32(f2, f3, pk, true);
    return pk;
}

__device__ __forceinline__ uint32_t pack4_ocp_e5m2(float f0, float f1, float f2, float f3) {
    f0 = clamp_fp8_preserve_nan(f0, 57344.0f);
    f1 = clamp_fp8_preserve_nan(f1, 57344.0f);
    f2 = clamp_fp8_preserve_nan(f2, 57344.0f);
    f3 = clamp_fp8_preserve_nan(f3, 57344.0f);
    uint32_t pk = __builtin_amdgcn_cvt_pk_bf8_f32(f0, f1, 0u, false);
    pk = __builtin_amdgcn_cvt_pk_bf8_f32(f2, f3, pk, true);
    return pk;
}

__device__ __forceinline__ uint8_t cvt1_ocp_e4m3(float f0) {
    f0 = clamp_fp8_preserve_nan(f0, 448.0f);
    uint32_t pk = __builtin_amdgcn_cvt_pk_fp8_f32(f0, 0.0f, 0u, false);
    return static_cast<uint8_t>(pk & 0xffu);
}

__device__ __forceinline__ uint8_t cvt1_ocp_e5m2(float f0) {
    f0 = clamp_fp8_preserve_nan(f0, 57344.0f);
    uint32_t pk = __builtin_amdgcn_cvt_pk_bf8_f32(f0, 0.0f, 0u, false);
    return static_cast<uint8_t>(pk & 0xffu);
}
#else
// Portable IEEE-754 OCP FP8 software fallback for non-RDNA4 architectures.
__device__ __forceinline__ uint8_t cvt1_ocp_e4m3(float x) {
    x = clamp_fp8_preserve_nan(x, 448.0f);
    uint32_t u = __float_as_uint(x);
    uint8_t sign = static_cast<uint8_t>((u >> 24) & 0x80u);
    uint32_t mag = u & 0x7fffffffu;
    if (mag > 0x7f800000u) return static_cast<uint8_t>(sign | 0x7fu);
    if (mag >= 0x43e00000u) return static_cast<uint8_t>(sign | 0x7eu);
    if (mag < 0x3b800000u) return sign;
    int exp_unbiased = static_cast<int>((mag >> 23) & 0xffu) - 127;
    uint32_t mant = mag & 0x7fffffu;
    if (exp_unbiased < -6) {
        uint32_t full_m = (1u << 23) | mant;
        int shift = 20 + (-6 - exp_unbiased);
        uint32_t q = full_m >> shift;
        uint32_t rem = full_m & ((1u << shift) - 1u);
        uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (q & 1u))) q += 1u;
        return static_cast<uint8_t>(sign | (q & 0x7fu));
    }
    uint32_t e = static_cast<uint32_t>(exp_unbiased + 7);
    uint32_t q = mant >> 20;
    uint32_t rem = mant & 0xfffffu;
    if (rem > 0x80000u || (rem == 0x80000u && (q & 1u))) {
        q += 1u;
        if (q == 8u) {
            q = 0u;
            e += 1u;
        }
    }
    uint32_t res = (e << 3) | q;
    if (res > 0x7eu) res = 0x7eu;
    return static_cast<uint8_t>(sign | res);
}

__device__ __forceinline__ uint8_t cvt1_ocp_e5m2(float x) {
    x = clamp_fp8_preserve_nan(x, 57344.0f);
    uint32_t u = __float_as_uint(x);
    uint8_t sign = static_cast<uint8_t>((u >> 24) & 0x80u);
    uint32_t mag = u & 0x7fffffffu;
    if (mag > 0x7f800000u) return static_cast<uint8_t>(sign | 0x7fu);
    if (mag >= 0x47600000u) return static_cast<uint8_t>(sign | 0x7bu);
    if (mag < 0x37000000u) return sign;
    int exp_unbiased = static_cast<int>((mag >> 23) & 0xffu) - 127;
    uint32_t mant = mag & 0x7fffffu;
    if (exp_unbiased < -14) {
        uint32_t full_m = (1u << 23) | mant;
        int shift = 21 + (-14 - exp_unbiased);
        uint32_t q = full_m >> shift;
        uint32_t rem = full_m & ((1u << shift) - 1u);
        uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (q & 1u))) q += 1u;
        return static_cast<uint8_t>(sign | (q & 0x7fu));
    }
    uint32_t e = static_cast<uint32_t>(exp_unbiased + 15);
    uint32_t q = mant >> 21;
    uint32_t rem = mant & 0x1fffffu;
    if (rem > 0x100000u || (rem == 0x100000u && (q & 1u))) {
        q += 1u;
        if (q == 4u) {
            q = 0u;
            e += 1u;
        }
    }
    uint32_t res = (e << 2) | q;
    if (res > 0x7bu) res = 0x7bu;
    return static_cast<uint8_t>(sign | res);
}

__device__ __forceinline__ uint32_t pack4_ocp_e4m3(float f0, float f1, float f2, float f3) {
    return static_cast<uint32_t>(cvt1_ocp_e4m3(f0))
         | (static_cast<uint32_t>(cvt1_ocp_e4m3(f1)) << 8)
         | (static_cast<uint32_t>(cvt1_ocp_e4m3(f2)) << 16)
         | (static_cast<uint32_t>(cvt1_ocp_e4m3(f3)) << 24);
}

__device__ __forceinline__ uint32_t pack4_ocp_e5m2(float f0, float f1, float f2, float f3) {
    return static_cast<uint32_t>(cvt1_ocp_e5m2(f0))
         | (static_cast<uint32_t>(cvt1_ocp_e5m2(f1)) << 8)
         | (static_cast<uint32_t>(cvt1_ocp_e5m2(f2)) << 16)
         | (static_cast<uint32_t>(cvt1_ocp_e5m2(f3)) << 24);
}
#endif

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
    const bool bf16_vec =
        (sizeof(T) == 2)
        && ((V & 7) == 0)
        && ((reinterpret_cast<uintptr_t>(logits + base) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(dlogits_out + base) & 15u) == 0u);

    if (bf16_vec) {
        const uint4* lvec = reinterpret_cast<const uint4*>(logits + base);
        const int v8 = V >> 3;
        if (softcap <= 0.0f) {
            for (int j8 = tid; j8 < v8; j8 += blockDim.x) {
                uint4 pk = lvec[j8];
                float vals[8];
                bf16x2_to_f32(pk.x, vals[0], vals[1]);
                bf16x2_to_f32(pk.y, vals[2], vals[3]);
                bf16x2_to_f32(pk.z, vals[4], vals[5]);
                bf16x2_to_f32(pk.w, vals[6], vals[7]);
                float bmax = vals[0];
                #pragma unroll
                for (int k = 1; k < 8; ++k) {
                    if (vals[k] > bmax) bmax = vals[k];
                }
                if (bmax > local_m) {
                    local_s = (local_m == -INFINITY) ? 0.0f : local_s * expf(local_m - bmax);
                    local_m = bmax;
                }
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    local_s += expf(vals[k] - local_m);
                }
            }
        } else {
            const float inv_cap = 1.0f / softcap;
            for (int j8 = tid; j8 < v8; j8 += blockDim.x) {
                uint4 pk = lvec[j8];
                float vals[8];
                bf16x2_to_f32(pk.x, vals[0], vals[1]);
                bf16x2_to_f32(pk.y, vals[2], vals[3]);
                bf16x2_to_f32(pk.z, vals[4], vals[5]);
                bf16x2_to_f32(pk.w, vals[6], vals[7]);
                float bmax = -INFINITY;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    vals[k] = softcap * tanhf(vals[k] * inv_cap);
                    if (vals[k] > bmax) bmax = vals[k];
                }
                if (bmax > local_m) {
                    local_s = (local_m == -INFINITY) ? 0.0f : local_s * expf(local_m - bmax);
                    local_m = bmax;
                }
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    local_s += expf(vals[k] - local_m);
                }
            }
        }
    } else {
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
        float p_coeff = (scale_ce + z_coeff) * inv_s;
        if (bf16_vec) {
            const uint4* lvec = reinterpret_cast<const uint4*>(logits + base);
            uint4* dvec = reinterpret_cast<uint4*>(dlogits_out + base);
            const int v8 = V >> 3;
            const int y8 = static_cast<int>(y >> 3);
            const int y_lane = static_cast<int>(y & 7);
            if (softcap <= 0.0f) {
                for (int j8 = tid; j8 < v8; j8 += blockDim.x) {
                    uint4 pk = lvec[j8];
                    float vals[8];
                    bf16x2_to_f32(pk.x, vals[0], vals[1]);
                    bf16x2_to_f32(pk.y, vals[2], vals[3]);
                    bf16x2_to_f32(pk.z, vals[4], vals[5]);
                    bf16x2_to_f32(pk.w, vals[6], vals[7]);
                    float dl[8];
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        dl[k] = expf(vals[k] - row_m) * p_coeff;
                    }
                    if (j8 == y8) {
                        dl[y_lane] -= scale_ce;
                    }
                    uint4 out_pk;
                    out_pk.x = f32x2_to_bf16x2(dl[0], dl[1]);
                    out_pk.y = f32x2_to_bf16x2(dl[2], dl[3]);
                    out_pk.z = f32x2_to_bf16x2(dl[4], dl[5]);
                    out_pk.w = f32x2_to_bf16x2(dl[6], dl[7]);
                    dvec[j8] = out_pk;
                }
            } else {
                const float inv_cap = 1.0f / softcap;
                for (int j8 = tid; j8 < v8; j8 += blockDim.x) {
                    uint4 pk = lvec[j8];
                    float vals[8];
                    bf16x2_to_f32(pk.x, vals[0], vals[1]);
                    bf16x2_to_f32(pk.y, vals[2], vals[3]);
                    bf16x2_to_f32(pk.z, vals[4], vals[5]);
                    bf16x2_to_f32(pk.w, vals[6], vals[7]);
                    float dl[8];
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        float th = tanhf(vals[k] * inv_cap);
                        float v = softcap * th;
                        float cap_deriv = 1.0f - th * th;
                        float p = expf(v - row_m) * inv_s;
                        float is_t = (j8 == y8 && k == y_lane) ? 1.0f : 0.0f;
                        dl[k] = (scale_ce * (p - is_t) + z_coeff * p) * cap_deriv;
                    }
                    uint4 out_pk;
                    out_pk.x = f32x2_to_bf16x2(dl[0], dl[1]);
                    out_pk.y = f32x2_to_bf16x2(dl[2], dl[3]);
                    out_pk.z = f32x2_to_bf16x2(dl[4], dl[5]);
                    out_pk.w = f32x2_to_bf16x2(dl[6], dl[7]);
                    dvec[j8] = out_pk;
                }
            }
        } else {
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

// -----------------------------------------------------------------------------
// 5. Native RDNA 4 Hardware OCP FP8 Quantization, Tiled LDS Transpose, & Fused SwiGLU-FP8
// -----------------------------------------------------------------------------
__device__ __forceinline__ uint32_t load_partials_amax_u32(
    const uint32_t* __restrict__ partials, int n_partials, uint32_t* smem_u32
) {
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    uint32_t v = (tid < n_partials) ? partials[tid] : 0u;
    return block_reduce_max_u32(v, smem_u32);
}

__device__ __forceinline__ void resolve_fp8_scale_from_partials(
    const uint32_t* __restrict__ partials,
    int n_partials,
    float fp8_max,
    uint32_t* smem_u32,
    float& scale_out,
    float& inv_scale_out
) {
    uint32_t amax_u = load_partials_amax_u32(partials, n_partials, smem_u32);
    float raw_amax = __uint_as_float(amax_u);
    float amax = (raw_amax < 1e-12f) ? 1e-12f : raw_amax;
    scale_out = amax / fp8_max;
    inv_scale_out = fp8_max / amax;
}

extern "C" __global__ void fp8_amax_partials_bf16(
    const uint16_t* __restrict__ x, uint32_t* __restrict__ partials, int64_t n
) {
    __shared__ uint32_t smem[16];
    const int tid = threadIdx.x;
    const int64_t gtid = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    uint32_t max_u16 = 0u;
    if ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) {
        const uint4* xv = reinterpret_cast<const uint4*>(x);
        const int64_t n8 = n >> 3;
        for (int64_t i = gtid; i < n8; i += stride) {
            uint4 pk = xv[i];
            uint32_t w0 = pk.x & 0x7fff7fffu;
            uint32_t w1 = pk.y & 0x7fff7fffu;
            uint32_t w2 = pk.z & 0x7fff7fffu;
            uint32_t w3 = pk.w & 0x7fff7fffu;
            uint32_t m0 = max(w0 & 0xffffu, w0 >> 16);
            uint32_t m1 = max(w1 & 0xffffu, w1 >> 16);
            uint32_t m2 = max(w2 & 0xffffu, w2 >> 16);
            uint32_t m3 = max(w3 & 0xffffu, w3 >> 16);
            max_u16 = max(max_u16, max(max(m0, m1), max(m2, m3)));
        }
        for (int64_t i = (n8 << 3) + gtid; i < n; i += stride) {
            uint32_t u = static_cast<uint32_t>(x[i]) & 0x7fffu;
            if (u > max_u16) max_u16 = u;
        }
    } else {
        for (int64_t i = gtid; i < n; i += stride) {
            uint32_t u = static_cast<uint32_t>(x[i]) & 0x7fffu;
            if (u > max_u16) max_u16 = u;
        }
    }
    uint32_t res = block_reduce_max_u32(max_u16 << 16, smem);
    if (tid == 0) {
        partials[blockIdx.x] = res;
    }
}

extern "C" __global__ void fp8_amax_partials_f32(
    const float* __restrict__ x, uint32_t* __restrict__ partials, int64_t n
) {
    __shared__ uint32_t smem[16];
    const int tid = threadIdx.x;
    const int64_t gtid = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    uint32_t max_u = 0u;
    if ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) {
        const uint4* xv = reinterpret_cast<const uint4*>(x);
        const int64_t n4 = n >> 2;
        for (int64_t i = gtid; i < n4; i += stride) {
            uint4 pk = xv[i];
            uint32_t m0 = max(pk.x & 0x7fffffffu, pk.y & 0x7fffffffu);
            uint32_t m1 = max(pk.z & 0x7fffffffu, pk.w & 0x7fffffffu);
            max_u = max(max_u, max(m0, m1));
        }
        for (int64_t i = (n4 << 2) + gtid; i < n; i += stride) {
            uint32_t u = __float_as_uint(x[i]) & 0x7fffffffu;
            if (u > max_u) max_u = u;
        }
    } else {
        for (int64_t i = gtid; i < n; i += stride) {
            uint32_t u = __float_as_uint(x[i]) & 0x7fffffffu;
            if (u > max_u) max_u = u;
        }
    }
    uint32_t res = block_reduce_max_u32(max_u, smem);
    if (tid == 0) {
        partials[blockIdx.x] = res;
    }
}

template <bool IS_E5M2>
__device__ __forceinline__ void quantize_row_bf16_core(
    const uint16_t* __restrict__ x, float inv_scale, uint8_t* __restrict__ out, int64_t n
) {
    const int64_t gtid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    if (((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(out) & 7u) == 0u)) {
        const uint4* xv = reinterpret_cast<const uint4*>(x);
        uint2* ov = reinterpret_cast<uint2*>(out);
        const int64_t n8 = n >> 3;
        for (int64_t i = gtid; i < n8; i += stride) {
            uint4 pk = xv[i];
            float f0, f1, f2, f3, f4, f5, f6, f7;
            bf16x2_to_f32(pk.x, f0, f1);
            bf16x2_to_f32(pk.y, f2, f3);
            bf16x2_to_f32(pk.z, f4, f5);
            bf16x2_to_f32(pk.w, f6, f7);
            uint2 res;
            if constexpr (IS_E5M2) {
                res.x = pack4_ocp_e5m2(f0 * inv_scale, f1 * inv_scale, f2 * inv_scale, f3 * inv_scale);
                res.y = pack4_ocp_e5m2(f4 * inv_scale, f5 * inv_scale, f6 * inv_scale, f7 * inv_scale);
            } else {
                res.x = pack4_ocp_e4m3(f0 * inv_scale, f1 * inv_scale, f2 * inv_scale, f3 * inv_scale);
                res.y = pack4_ocp_e4m3(f4 * inv_scale, f5 * inv_scale, f6 * inv_scale, f7 * inv_scale);
            }
            ov[i] = res;
        }
        for (int64_t i = (n8 << 3) + gtid; i < n; i += stride) {
            float v = bf16_to_f32(x[i]) * inv_scale;
            out[i] = IS_E5M2 ? cvt1_ocp_e5m2(v) : cvt1_ocp_e4m3(v);
        }
    } else {
        for (int64_t i = gtid; i < n; i += stride) {
            float v = bf16_to_f32(x[i]) * inv_scale;
            out[i] = IS_E5M2 ? cvt1_ocp_e5m2(v) : cvt1_ocp_e4m3(v);
        }
    }
}

template <bool IS_E5M2>
__device__ __forceinline__ void quantize_row_f32_core(
    const float* __restrict__ x, float inv_scale, uint8_t* __restrict__ out, int64_t n
) {
    const int64_t gtid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    if (((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(out) & 3u) == 0u)) {
        const float4* xv = reinterpret_cast<const float4*>(x);
        uint32_t* ov = reinterpret_cast<uint32_t*>(out);
        const int64_t n4 = n >> 2;
        for (int64_t i = gtid; i < n4; i += stride) {
            float4 v = xv[i];
            if constexpr (IS_E5M2) {
                ov[i] = pack4_ocp_e5m2(v.x * inv_scale, v.y * inv_scale, v.z * inv_scale, v.w * inv_scale);
            } else {
                ov[i] = pack4_ocp_e4m3(v.x * inv_scale, v.y * inv_scale, v.z * inv_scale, v.w * inv_scale);
            }
        }
        for (int64_t i = (n4 << 2) + gtid; i < n; i += stride) {
            float v = x[i] * inv_scale;
            out[i] = IS_E5M2 ? cvt1_ocp_e5m2(v) : cvt1_ocp_e4m3(v);
        }
    } else {
        for (int64_t i = gtid; i < n; i += stride) {
            float v = x[i] * inv_scale;
            out[i] = IS_E5M2 ? cvt1_ocp_e5m2(v) : cvt1_ocp_e4m3(v);
        }
    }
}

extern "C" __global__ void fp8_quantize_e4m3_bf16(
    const uint16_t* __restrict__ x,
    const uint32_t* __restrict__ partials,
    uint8_t* __restrict__ out,
    float* __restrict__ scale_out,
    int64_t n,
    int n_partials
) {
    __shared__ uint32_t smem[16];
    float scale, inv_scale;
    resolve_fp8_scale_from_partials(partials, n_partials, 448.0f, smem, scale, inv_scale);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        scale_out[0] = scale;
    }
    quantize_row_bf16_core<false>(x, inv_scale, out, n);
}

extern "C" __global__ void fp8_quantize_e4m3_f32(
    const float* __restrict__ x,
    const uint32_t* __restrict__ partials,
    uint8_t* __restrict__ out,
    float* __restrict__ scale_out,
    int64_t n,
    int n_partials
) {
    __shared__ uint32_t smem[16];
    float scale, inv_scale;
    resolve_fp8_scale_from_partials(partials, n_partials, 448.0f, smem, scale, inv_scale);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        scale_out[0] = scale;
    }
    quantize_row_f32_core<false>(x, inv_scale, out, n);
}

extern "C" __global__ void fp8_quantize_e5m2_bf16(
    const uint16_t* __restrict__ x,
    const uint32_t* __restrict__ partials,
    uint8_t* __restrict__ out,
    float* __restrict__ scale_out,
    int64_t n,
    int n_partials
) {
    __shared__ uint32_t smem[16];
    float scale, inv_scale;
    resolve_fp8_scale_from_partials(partials, n_partials, 57344.0f, smem, scale, inv_scale);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        scale_out[0] = scale;
    }
    quantize_row_bf16_core<true>(x, inv_scale, out, n);
}

extern "C" __global__ void fp8_quantize_e5m2_f32(
    const float* __restrict__ x,
    const uint32_t* __restrict__ partials,
    uint8_t* __restrict__ out,
    float* __restrict__ scale_out,
    int64_t n,
    int n_partials
) {
    __shared__ uint32_t smem[16];
    float scale, inv_scale;
    resolve_fp8_scale_from_partials(partials, n_partials, 57344.0f, smem, scale, inv_scale);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        scale_out[0] = scale;
    }
    quantize_row_f32_core<true>(x, inv_scale, out, n);
}

extern "C" __global__ void fp8_quantize_e4m3_with_scale_bf16(
    const uint16_t* __restrict__ x,
    const float* __restrict__ inv_scale_ptr,
    uint8_t* __restrict__ out,
    int64_t n
) {
    float inv_scale = inv_scale_ptr[0];
    quantize_row_bf16_core<false>(x, inv_scale, out, n);
}

extern "C" __global__ void fp8_quantize_e4m3_with_scale_f32(
    const float* __restrict__ x,
    const float* __restrict__ inv_scale_ptr,
    uint8_t* __restrict__ out,
    int64_t n
) {
    float inv_scale = inv_scale_ptr[0];
    quantize_row_f32_core<false>(x, inv_scale, out, n);
}

// Zero-bank-conflict XOR swizzle for uint32_t tile[64][16] (4096 bytes, 0 padding):
// - Write (ty=0..3 in Wave32, tx=0..7): bit 1 of r flips bit 0 of word -> all 32 lanes hit 32 distinct banks.
// - Read  (ty=0..3 broadcast same k_word, tx=0..7): bits [5:3] of r = tx -> 8 distinct even banks across tx.
__device__ __forceinline__ int lds_swizzle_word(int r, int w) {
    const int sw = ((r & 2) >> 1) | ((r & 56) >> 2);
    return w ^ sw;
}

// 64x64 zero-bank-conflict XOR-LDS tile + diagonal block swizzle:
// converts [M, K] -> row-major out[M, K] AND transposed out_t[K, M].
// Launched with blockDim=(256, 1, 1), gridDim=(ceil(K/64), ceil(M/64), 1).
template <typename T_IN, bool IS_E5M2>
__device__ __forceinline__ void quantize_dual_tiled64_core(
    const T_IN* __restrict__ x,
    float inv_scale,
    uint8_t* __restrict__ out,
    uint8_t* __restrict__ out_t,
    int M,
    int K
) {
    __shared__ uint32_t tile[64][16];
    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid & 7;   // 0..7 (8 cols per thread = 64 cols)
    const int ty = tid >> 3;  // 0..31 (2 rows per thread = 64 rows)
    const int bx = static_cast<int>(blockIdx.x);
    const int by = (bx + static_cast<int>(blockIdx.y)) % static_cast<int>(gridDim.y);
    const int col0 = bx * 64;
    const int row0 = by * 64;

    const bool full_tile = (row0 + 64 <= M) && (col0 + 64 <= K);
    const bool vec_ok =
        full_tile
        && ((K & 7) == 0)
        && ((M & 7) == 0)
        && ((reinterpret_cast<uintptr_t>(out) & 7u) == 0u)
        && ((reinterpret_cast<uintptr_t>(out_t) & 7u) == 0u)
        && ((sizeof(T_IN) == 2 && (reinterpret_cast<uintptr_t>(x) & 15u) == 0u)
            || (sizeof(T_IN) == 4 && (reinterpret_cast<uintptr_t>(x) & 15u) == 0u));

    if (vec_ok) {
        const int c = col0 + tx * 8;
        #pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            const int r_loc = ty + ri * 32;
            const int r = row0 + r_loc;
            const int64_t idx = static_cast<int64_t>(r) * K + c;
            float f[8];
            if constexpr (sizeof(T_IN) == 2) {
                uint4 pk = *reinterpret_cast<const uint4*>(x + idx);
                bf16x2_to_f32(pk.x, f[0], f[1]);
                bf16x2_to_f32(pk.y, f[2], f[3]);
                bf16x2_to_f32(pk.z, f[4], f[5]);
                bf16x2_to_f32(pk.w, f[6], f[7]);
            } else {
                const float4* fv = reinterpret_cast<const float4*>(x + idx);
                float4 v0 = fv[0];
                float4 v1 = fv[1];
                f[0] = v0.x; f[1] = v0.y; f[2] = v0.z; f[3] = v0.w;
                f[4] = v1.x; f[5] = v1.y; f[6] = v1.z; f[7] = v1.w;
            }
            uint2 q8;
            if constexpr (IS_E5M2) {
                q8.x = pack4_ocp_e5m2(f[0] * inv_scale, f[1] * inv_scale, f[2] * inv_scale, f[3] * inv_scale);
                q8.y = pack4_ocp_e5m2(f[4] * inv_scale, f[5] * inv_scale, f[6] * inv_scale, f[7] * inv_scale);
            } else {
                q8.x = pack4_ocp_e4m3(f[0] * inv_scale, f[1] * inv_scale, f[2] * inv_scale, f[3] * inv_scale);
                q8.y = pack4_ocp_e4m3(f[4] * inv_scale, f[5] * inv_scale, f[6] * inv_scale, f[7] * inv_scale);
            }
            uint64_t q64 = static_cast<uint64_t>(q8.x) | (static_cast<uint64_t>(q8.y) << 32);
            __builtin_nontemporal_store(q64, reinterpret_cast<uint64_t*>(out + idx));
            tile[r_loc][lds_swizzle_word(r_loc, tx * 2 + 0)] = q8.x;
            tile[r_loc][lds_swizzle_word(r_loc, tx * 2 + 1)] = q8.y;
        }
        __syncthreads();
        const int mr = row0 + tx * 8;
        const int m_loc = tx * 8;
        #pragma unroll
        for (int ki = 0; ki < 2; ++ki) {
            const int k_loc = ty + ki * 32;
            const int kc = col0 + k_loc;
            const int k_word = k_loc >> 2;
            const int k_shift = (k_loc & 3) * 8;
            uint32_t b0 = (tile[m_loc + 0][lds_swizzle_word(m_loc + 0, k_word)] >> k_shift) & 0xffu;
            uint32_t b1 = (tile[m_loc + 1][lds_swizzle_word(m_loc + 1, k_word)] >> k_shift) & 0xffu;
            uint32_t b2 = (tile[m_loc + 2][lds_swizzle_word(m_loc + 2, k_word)] >> k_shift) & 0xffu;
            uint32_t b3 = (tile[m_loc + 3][lds_swizzle_word(m_loc + 3, k_word)] >> k_shift) & 0xffu;
            uint32_t b4 = (tile[m_loc + 4][lds_swizzle_word(m_loc + 4, k_word)] >> k_shift) & 0xffu;
            uint32_t b5 = (tile[m_loc + 5][lds_swizzle_word(m_loc + 5, k_word)] >> k_shift) & 0xffu;
            uint32_t b6 = (tile[m_loc + 6][lds_swizzle_word(m_loc + 6, k_word)] >> k_shift) & 0xffu;
            uint32_t b7 = (tile[m_loc + 7][lds_swizzle_word(m_loc + 7, k_word)] >> k_shift) & 0xffu;
            uint32_t lo = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            uint32_t hi = b4 | (b5 << 8) | (b6 << 16) | (b7 << 24);
            uint64_t t64 = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
            __builtin_nontemporal_store(t64, reinterpret_cast<uint64_t*>(out_t + static_cast<int64_t>(kc) * M + mr));
        }
    } else {
        uint8_t* tile_u8 = reinterpret_cast<uint8_t*>(&tile[0][0]);
        #pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            const int r_loc = ty + ri * 32;
            const int r = row0 + r_loc;
            #pragma unroll
            for (int ci = 0; ci < 8; ++ci) {
                const int c_loc = tx * 8 + ci;
                const int c = col0 + c_loc;
                if (r < M && c < K) {
                    float f = load_f32<T_IN>(x, static_cast<int64_t>(r) * K + c) * inv_scale;
                    uint8_t q = IS_E5M2 ? cvt1_ocp_e5m2(f) : cvt1_ocp_e4m3(f);
                    out[static_cast<int64_t>(r) * K + c] = q;
                    tile_u8[r_loc * 64 + c_loc] = q;
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (int ki = 0; ki < 2; ++ki) {
            const int k_loc = ty + ki * 32;
            const int kc = col0 + k_loc;
            #pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                const int m_loc = tx * 8 + mi;
                const int mr = row0 + m_loc;
                if (kc < K && mr < M) {
                    out_t[static_cast<int64_t>(kc) * M + mr] = tile_u8[m_loc * 64 + k_loc];
                }
            }
        }
    }
}

extern "C" __global__ void fp8_quantize_e4m3_with_scale_dual_bf16(
    const uint16_t* __restrict__ x,
    const float* __restrict__ inv_scale_ptr,
    uint8_t* __restrict__ out,
    uint8_t* __restrict__ out_t,
    int M,
    int K
) {
    float inv_scale = inv_scale_ptr[0];
    quantize_dual_tiled64_core<uint16_t, false>(x, inv_scale, out, out_t, M, K);
}

extern "C" __global__ void fp8_quantize_e4m3_with_scale_dual_f32(
    const float* __restrict__ x,
    const float* __restrict__ inv_scale_ptr,
    uint8_t* __restrict__ out,
    uint8_t* __restrict__ out_t,
    int M,
    int K
) {
    float inv_scale = inv_scale_ptr[0];
    quantize_dual_tiled64_core<float, false>(x, inv_scale, out, out_t, M, K);
}

extern "C" __global__ void fp8_quantize_e4m3_dual_bf16(
    const uint16_t* __restrict__ x,
    const uint32_t* __restrict__ partials,
    uint8_t* __restrict__ out,
    uint8_t* __restrict__ out_t,
    float* __restrict__ scale_out,
    int M,
    int K,
    int n_partials
) {
    __shared__ uint32_t rsmem[16];
    float scale, inv_scale;
    resolve_fp8_scale_from_partials(partials, n_partials, 448.0f, rsmem, scale, inv_scale);
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
        scale_out[0] = scale;
    }
    quantize_dual_tiled64_core<uint16_t, false>(x, inv_scale, out, out_t, M, K);
}

extern "C" __global__ void fp8_quantize_e4m3_dual_f32(
    const float* __restrict__ x,
    const uint32_t* __restrict__ partials,
    uint8_t* __restrict__ out,
    uint8_t* __restrict__ out_t,
    float* __restrict__ scale_out,
    int M,
    int K,
    int n_partials
) {
    __shared__ uint32_t rsmem[16];
    float scale, inv_scale;
    resolve_fp8_scale_from_partials(partials, n_partials, 448.0f, rsmem, scale, inv_scale);
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
        scale_out[0] = scale;
    }
    quantize_dual_tiled64_core<float, false>(x, inv_scale, out, out_t, M, K);
}

extern "C" __global__ void fp8_quantize_e5m2_dual_bf16(
    const uint16_t* __restrict__ x,
    const uint32_t* __restrict__ partials,
    uint8_t* __restrict__ out,
    uint8_t* __restrict__ out_t,
    float* __restrict__ scale_out,
    int M,
    int K,
    int n_partials
) {
    __shared__ uint32_t rsmem[16];
    float scale, inv_scale;
    resolve_fp8_scale_from_partials(partials, n_partials, 57344.0f, rsmem, scale, inv_scale);
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
        scale_out[0] = scale;
    }
    quantize_dual_tiled64_core<uint16_t, true>(x, inv_scale, out, out_t, M, K);
}

extern "C" __global__ void fp8_quantize_e5m2_dual_f32(
    const float* __restrict__ x,
    const uint32_t* __restrict__ partials,
    uint8_t* __restrict__ out,
    uint8_t* __restrict__ out_t,
    float* __restrict__ scale_out,
    int M,
    int K,
    int n_partials
) {
    __shared__ uint32_t rsmem[16];
    float scale, inv_scale;
    resolve_fp8_scale_from_partials(partials, n_partials, 57344.0f, rsmem, scale, inv_scale);
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
        scale_out[0] = scale;
    }
    quantize_dual_tiled64_core<float, true>(x, inv_scale, out, out_t, M, K);
}

extern "C" __global__ void fp8_transpose_u8(
    const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int M, int K
) {
    __shared__ uint32_t tile[64][16];
    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid & 7;
    const int ty = tid >> 3;
    const int bx = static_cast<int>(blockIdx.x);
    const int by = (bx + static_cast<int>(blockIdx.y)) % static_cast<int>(gridDim.y);
    const int col0 = bx * 64;
    const int row0 = by * 64;
    const bool full_tile = (row0 + 64 <= M) && (col0 + 64 <= K);
    const bool vec_ok =
        full_tile
        && ((K & 7) == 0)
        && ((M & 7) == 0)
        && ((reinterpret_cast<uintptr_t>(src) & 7u) == 0u)
        && ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u);

    if (vec_ok) {
        const int c = col0 + tx * 8;
        #pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            const int r_loc = ty + ri * 32;
            const int r = row0 + r_loc;
            uint2 q8 = *reinterpret_cast<const uint2*>(src + static_cast<int64_t>(r) * K + c);
            tile[r_loc][lds_swizzle_word(r_loc, tx * 2 + 0)] = q8.x;
            tile[r_loc][lds_swizzle_word(r_loc, tx * 2 + 1)] = q8.y;
        }
        __syncthreads();
        const int mr = row0 + tx * 8;
        const int m_loc = tx * 8;
        #pragma unroll
        for (int ki = 0; ki < 2; ++ki) {
            const int k_loc = ty + ki * 32;
            const int kc = col0 + k_loc;
            const int k_word = k_loc >> 2;
            const int k_shift = (k_loc & 3) * 8;
            uint32_t b0 = (tile[m_loc + 0][lds_swizzle_word(m_loc + 0, k_word)] >> k_shift) & 0xffu;
            uint32_t b1 = (tile[m_loc + 1][lds_swizzle_word(m_loc + 1, k_word)] >> k_shift) & 0xffu;
            uint32_t b2 = (tile[m_loc + 2][lds_swizzle_word(m_loc + 2, k_word)] >> k_shift) & 0xffu;
            uint32_t b3 = (tile[m_loc + 3][lds_swizzle_word(m_loc + 3, k_word)] >> k_shift) & 0xffu;
            uint32_t b4 = (tile[m_loc + 4][lds_swizzle_word(m_loc + 4, k_word)] >> k_shift) & 0xffu;
            uint32_t b5 = (tile[m_loc + 5][lds_swizzle_word(m_loc + 5, k_word)] >> k_shift) & 0xffu;
            uint32_t b6 = (tile[m_loc + 6][lds_swizzle_word(m_loc + 6, k_word)] >> k_shift) & 0xffu;
            uint32_t b7 = (tile[m_loc + 7][lds_swizzle_word(m_loc + 7, k_word)] >> k_shift) & 0xffu;
            uint32_t lo = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            uint32_t hi = b4 | (b5 << 8) | (b6 << 16) | (b7 << 24);
            uint64_t t64 = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
            __builtin_nontemporal_store(t64, reinterpret_cast<uint64_t*>(dst + static_cast<int64_t>(kc) * M + mr));
        }
    } else {
        uint8_t* tile_u8 = reinterpret_cast<uint8_t*>(&tile[0][0]);
        #pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            const int r_loc = ty + ri * 32;
            const int r = row0 + r_loc;
            #pragma unroll
            for (int ci = 0; ci < 8; ++ci) {
                const int c_loc = tx * 8 + ci;
                const int c = col0 + c_loc;
                if (r < M && c < K) {
                    tile_u8[r_loc * 64 + c_loc] = src[static_cast<int64_t>(r) * K + c];
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (int ki = 0; ki < 2; ++ki) {
            const int k_loc = ty + ki * 32;
            const int kc = col0 + k_loc;
            #pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                const int m_loc = tx * 8 + mi;
                const int mr = row0 + m_loc;
                if (kc < K && mr < M) {
                    dst[static_cast<int64_t>(kc) * M + mr] = tile_u8[m_loc * 64 + k_loc];
                }
            }
        }
    }
}

__device__ __forceinline__ float fast_sigmoid_f32(float g) {
    return 1.0f / (1.0f + __expf(-g));
}

__device__ __forceinline__ float silu_mul_f32(float g, float u) {
    float s = fast_sigmoid_f32(g);
    return (g * s) * u;
}

extern "C" __global__ void swiglu_fwd_fp8_amax_bf16(
    const uint16_t* __restrict__ gate_up, uint32_t* __restrict__ partials, int M, int I
) {
    __shared__ uint32_t smem[16];
    const int tid = static_cast<int>(threadIdx.x);
    uint32_t max_u = 0u;
    if (((I & 7) == 0) && ((reinterpret_cast<uintptr_t>(gate_up) & 15u) == 0u)) {
        const int i8_stride = I >> 3;
        const int row_u4 = I >> 2;  // 2*I bf16 = I/4 uint4
        const uint4* gu_v = reinterpret_cast<const uint4*>(gate_up);
        for (int r = static_cast<int>(blockIdx.x); r < M; r += static_cast<int>(gridDim.x)) {
            const int64_t row_base = static_cast<int64_t>(r) * row_u4;
            for (int c8 = tid; c8 < i8_stride; c8 += static_cast<int>(blockDim.x)) {
                uint4 gpk = gu_v[row_base + c8];
                uint4 upk = gu_v[row_base + i8_stride + c8];
                float g[8], u[8];
                bf16x2_to_f32(gpk.x, g[0], g[1]); bf16x2_to_f32(upk.x, u[0], u[1]);
                bf16x2_to_f32(gpk.y, g[2], g[3]); bf16x2_to_f32(upk.y, u[2], u[3]);
                bf16x2_to_f32(gpk.z, g[4], g[5]); bf16x2_to_f32(upk.z, u[4], u[5]);
                bf16x2_to_f32(gpk.w, g[6], g[7]); bf16x2_to_f32(upk.w, u[6], u[7]);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    uint32_t bits = __float_as_uint(silu_mul_f32(g[k], u[k])) & 0x7fffffffu;
                    if (bits > max_u) max_u = bits;
                }
            }
        }
    } else {
        const int64_t row_w = static_cast<int64_t>(I) * 2;
        for (int r = static_cast<int>(blockIdx.x); r < M; r += static_cast<int>(gridDim.x)) {
            const int64_t row_base = static_cast<int64_t>(r) * row_w;
            for (int c = tid; c < I; c += static_cast<int>(blockDim.x)) {
                float g = bf16_to_f32(gate_up[row_base + c]);
                float u = bf16_to_f32(gate_up[row_base + I + c]);
                uint32_t bits = __float_as_uint(silu_mul_f32(g, u)) & 0x7fffffffu;
                if (bits > max_u) max_u = bits;
            }
        }
    }
    uint32_t res = block_reduce_max_u32(max_u, smem);
    if (tid == 0) {
        partials[blockIdx.x] = res;
    }
}

extern "C" __global__ void swiglu_fwd_fp8_e4m3_bf16(
    const uint16_t* __restrict__ gate_up,
    const uint32_t* __restrict__ partials,
    uint8_t* __restrict__ xq_out,
    float* __restrict__ scale_out,
    int M,
    int I,
    int n_partials
) {
    __shared__ uint32_t smem[16];
    float scale, inv_scale;
    resolve_fp8_scale_from_partials(partials, n_partials, 448.0f, smem, scale, inv_scale);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        scale_out[0] = scale;
    }
    const int tid = static_cast<int>(threadIdx.x);
    if (
        ((I & 7) == 0)
        && ((reinterpret_cast<uintptr_t>(gate_up) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(xq_out) & 7u) == 0u)
    ) {
        const int i8_stride = I >> 3;
        const int row_u4 = I >> 2;
        const uint4* gu_v = reinterpret_cast<const uint4*>(gate_up);
        uint2* ov = reinterpret_cast<uint2*>(xq_out);
        for (int r = static_cast<int>(blockIdx.x); r < M; r += static_cast<int>(gridDim.x)) {
            const int64_t row_base = static_cast<int64_t>(r) * row_u4;
            const int64_t out_base = static_cast<int64_t>(r) * i8_stride;
            for (int c8 = tid; c8 < i8_stride; c8 += static_cast<int>(blockDim.x)) {
                uint4 gpk = gu_v[row_base + c8];
                uint4 upk = gu_v[row_base + i8_stride + c8];
                float g[8], u[8];
                bf16x2_to_f32(gpk.x, g[0], g[1]); bf16x2_to_f32(upk.x, u[0], u[1]);
                bf16x2_to_f32(gpk.y, g[2], g[3]); bf16x2_to_f32(upk.y, u[2], u[3]);
                bf16x2_to_f32(gpk.z, g[4], g[5]); bf16x2_to_f32(upk.z, u[4], u[5]);
                bf16x2_to_f32(gpk.w, g[6], g[7]); bf16x2_to_f32(upk.w, u[6], u[7]);
                uint2 res;
                res.x = pack4_ocp_e4m3(
                    silu_mul_f32(g[0], u[0]) * inv_scale,
                    silu_mul_f32(g[1], u[1]) * inv_scale,
                    silu_mul_f32(g[2], u[2]) * inv_scale,
                    silu_mul_f32(g[3], u[3]) * inv_scale
                );
                res.y = pack4_ocp_e4m3(
                    silu_mul_f32(g[4], u[4]) * inv_scale,
                    silu_mul_f32(g[5], u[5]) * inv_scale,
                    silu_mul_f32(g[6], u[6]) * inv_scale,
                    silu_mul_f32(g[7], u[7]) * inv_scale
                );
                ov[out_base + c8] = res;
            }
        }
    } else {
        const int64_t row_w = static_cast<int64_t>(I) * 2;
        for (int r = static_cast<int>(blockIdx.x); r < M; r += static_cast<int>(gridDim.x)) {
            const int64_t row_base = static_cast<int64_t>(r) * row_w;
            const int64_t out_base = static_cast<int64_t>(r) * I;
            for (int c = tid; c < I; c += static_cast<int>(blockDim.x)) {
                float g = bf16_to_f32(gate_up[row_base + c]);
                float u = bf16_to_f32(gate_up[row_base + I + c]);
                xq_out[out_base + c] = cvt1_ocp_e4m3(silu_mul_f32(g, u) * inv_scale);
            }
        }
    }
}

extern "C" __global__ void swiglu_fwd_fp8_e4m3_t_bf16(
    const uint16_t* __restrict__ gate_up,
    const float* __restrict__ scale_in,
    uint8_t* __restrict__ xtq_out,
    int M,
    int I
) {
    __shared__ uint32_t tile[64][16];
    const float inv_scale = 1.0f / scale_in[0];
    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid & 7;
    const int ty = tid >> 3;
    const int bx = static_cast<int>(blockIdx.x);
    const int by = (bx + static_cast<int>(blockIdx.y)) % static_cast<int>(gridDim.y);
    const int col0 = bx * 64;
    const int row0 = by * 64;
    const int64_t row_w = static_cast<int64_t>(I) * 2;
    const bool full_tile = (row0 + 64 <= M) && (col0 + 64 <= I);
    const bool vec_ok =
        full_tile
        && ((I & 7) == 0)
        && ((M & 7) == 0)
        && ((reinterpret_cast<uintptr_t>(gate_up) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(xtq_out) & 7u) == 0u);

    if (vec_ok) {
        const int c = col0 + tx * 8;
        #pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            const int r_loc = ty + ri * 32;
            const int r = row0 + r_loc;
            const int64_t base = static_cast<int64_t>(r) * row_w + c;
            uint4 gpk = *reinterpret_cast<const uint4*>(gate_up + base);
            uint4 upk = *reinterpret_cast<const uint4*>(gate_up + base + I);
            float g[8], u[8];
            bf16x2_to_f32(gpk.x, g[0], g[1]); bf16x2_to_f32(upk.x, u[0], u[1]);
            bf16x2_to_f32(gpk.y, g[2], g[3]); bf16x2_to_f32(upk.y, u[2], u[3]);
            bf16x2_to_f32(gpk.z, g[4], g[5]); bf16x2_to_f32(upk.z, u[4], u[5]);
            bf16x2_to_f32(gpk.w, g[6], g[7]); bf16x2_to_f32(upk.w, u[6], u[7]);
            uint32_t q0 = pack4_ocp_e4m3(
                silu_mul_f32(g[0], u[0]) * inv_scale,
                silu_mul_f32(g[1], u[1]) * inv_scale,
                silu_mul_f32(g[2], u[2]) * inv_scale,
                silu_mul_f32(g[3], u[3]) * inv_scale
            );
            uint32_t q1 = pack4_ocp_e4m3(
                silu_mul_f32(g[4], u[4]) * inv_scale,
                silu_mul_f32(g[5], u[5]) * inv_scale,
                silu_mul_f32(g[6], u[6]) * inv_scale,
                silu_mul_f32(g[7], u[7]) * inv_scale
            );
            tile[r_loc][lds_swizzle_word(r_loc, tx * 2 + 0)] = q0;
            tile[r_loc][lds_swizzle_word(r_loc, tx * 2 + 1)] = q1;
        }
        __syncthreads();
        const int mr = row0 + tx * 8;
        const int m_loc = tx * 8;
        #pragma unroll
        for (int ki = 0; ki < 2; ++ki) {
            const int k_loc = ty + ki * 32;
            const int kc = col0 + k_loc;
            const int k_word = k_loc >> 2;
            const int k_shift = (k_loc & 3) * 8;
            uint32_t b0 = (tile[m_loc + 0][lds_swizzle_word(m_loc + 0, k_word)] >> k_shift) & 0xffu;
            uint32_t b1 = (tile[m_loc + 1][lds_swizzle_word(m_loc + 1, k_word)] >> k_shift) & 0xffu;
            uint32_t b2 = (tile[m_loc + 2][lds_swizzle_word(m_loc + 2, k_word)] >> k_shift) & 0xffu;
            uint32_t b3 = (tile[m_loc + 3][lds_swizzle_word(m_loc + 3, k_word)] >> k_shift) & 0xffu;
            uint32_t b4 = (tile[m_loc + 4][lds_swizzle_word(m_loc + 4, k_word)] >> k_shift) & 0xffu;
            uint32_t b5 = (tile[m_loc + 5][lds_swizzle_word(m_loc + 5, k_word)] >> k_shift) & 0xffu;
            uint32_t b6 = (tile[m_loc + 6][lds_swizzle_word(m_loc + 6, k_word)] >> k_shift) & 0xffu;
            uint32_t b7 = (tile[m_loc + 7][lds_swizzle_word(m_loc + 7, k_word)] >> k_shift) & 0xffu;
            uint32_t lo = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            uint32_t hi = b4 | (b5 << 8) | (b6 << 16) | (b7 << 24);
            uint64_t t64 = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
            __builtin_nontemporal_store(t64, reinterpret_cast<uint64_t*>(xtq_out + static_cast<int64_t>(kc) * M + mr));
        }
    } else {
        uint8_t* tile_u8 = reinterpret_cast<uint8_t*>(&tile[0][0]);
        #pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            const int r_loc = ty + ri * 32;
            const int r = row0 + r_loc;
            #pragma unroll
            for (int ci = 0; ci < 8; ++ci) {
                const int c_loc = tx * 8 + ci;
                const int c = col0 + c_loc;
                if (r < M && c < I) {
                    float g = bf16_to_f32(gate_up[static_cast<int64_t>(r) * row_w + c]);
                    float u = bf16_to_f32(gate_up[static_cast<int64_t>(r) * row_w + I + c]);
                    tile_u8[r_loc * 64 + c_loc] = cvt1_ocp_e4m3(silu_mul_f32(g, u) * inv_scale);
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (int ki = 0; ki < 2; ++ki) {
            const int k_loc = ty + ki * 32;
            const int kc = col0 + k_loc;
            #pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                const int m_loc = tx * 8 + mi;
                const int mr = row0 + m_loc;
                if (kc < I && mr < M) {
                    xtq_out[static_cast<int64_t>(kc) * M + mr] = tile_u8[m_loc * 64 + k_loc];
                }
            }
        }
    }
}

extern "C" __global__ void swiglu_bwd_fp8_amax_bf16(
    const uint16_t* __restrict__ d_swiglu,
    const uint16_t* __restrict__ gate_up,
    uint32_t* __restrict__ partials,
    int M,
    int I
) {
    __shared__ uint32_t smem[16];
    const int tid = static_cast<int>(threadIdx.x);
    uint32_t max_u = 0u;
    if (
        ((I & 7) == 0)
        && ((reinterpret_cast<uintptr_t>(d_swiglu) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(gate_up) & 15u) == 0u)
    ) {
        const int i8_stride = I >> 3;
        const int row_u4 = I >> 2;
        const uint4* ds_v = reinterpret_cast<const uint4*>(d_swiglu);
        const uint4* gu_v = reinterpret_cast<const uint4*>(gate_up);
        for (int r = static_cast<int>(blockIdx.x); r < M; r += static_cast<int>(gridDim.x)) {
            const int64_t ds_base = static_cast<int64_t>(r) * i8_stride;
            const int64_t row_base = static_cast<int64_t>(r) * row_u4;
            for (int c8 = tid; c8 < i8_stride; c8 += static_cast<int>(blockDim.x)) {
                uint4 dpk = ds_v[ds_base + c8];
                uint4 gpk = gu_v[row_base + c8];
                uint4 upk = gu_v[row_base + i8_stride + c8];
                float d[8], g[8], u[8];
                bf16x2_to_f32(dpk.x, d[0], d[1]); bf16x2_to_f32(gpk.x, g[0], g[1]); bf16x2_to_f32(upk.x, u[0], u[1]);
                bf16x2_to_f32(dpk.y, d[2], d[3]); bf16x2_to_f32(gpk.y, g[2], g[3]); bf16x2_to_f32(upk.y, u[2], u[3]);
                bf16x2_to_f32(dpk.z, d[4], d[5]); bf16x2_to_f32(gpk.z, g[4], g[5]); bf16x2_to_f32(upk.z, u[4], u[5]);
                bf16x2_to_f32(dpk.w, d[6], d[7]); bf16x2_to_f32(gpk.w, g[6], g[7]); bf16x2_to_f32(upk.w, u[6], u[7]);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float s = fast_sigmoid_f32(g[k]);
                    float dup = d[k] * (g[k] * s);
                    float dgate = d[k] * u[k] * s * (1.0f + g[k] * (1.0f - s));
                    uint32_t bu = __float_as_uint(dup) & 0x7fffffffu;
                    uint32_t bg = __float_as_uint(dgate) & 0x7fffffffu;
                    uint32_t b = (bu > bg) ? bu : bg;
                    if (b > max_u) max_u = b;
                }
            }
        }
    } else {
        const int64_t row_w = static_cast<int64_t>(I) * 2;
        for (int r = static_cast<int>(blockIdx.x); r < M; r += static_cast<int>(gridDim.x)) {
            const int64_t ds_base = static_cast<int64_t>(r) * I;
            const int64_t row_base = static_cast<int64_t>(r) * row_w;
            for (int c = tid; c < I; c += static_cast<int>(blockDim.x)) {
                float d = bf16_to_f32(d_swiglu[ds_base + c]);
                float g = bf16_to_f32(gate_up[row_base + c]);
                float u = bf16_to_f32(gate_up[row_base + I + c]);
                float s = fast_sigmoid_f32(g);
                float dup = d * (g * s);
                float dgate = d * u * s * (1.0f + g * (1.0f - s));
                uint32_t bu = __float_as_uint(dup) & 0x7fffffffu;
                uint32_t bg = __float_as_uint(dgate) & 0x7fffffffu;
                uint32_t b = (bu > bg) ? bu : bg;
                if (b > max_u) max_u = b;
            }
        }
    }
    uint32_t res = block_reduce_max_u32(max_u, smem);
    if (tid == 0) {
        partials[blockIdx.x] = res;
    }
}

// 2D tiled kernel fusing swiglu_fwd_fp8_e4m3_t + swiglu_bwd_fp8_amax into ONE pass over gate_up:
// launched with grid=(ceil(I/64), ceil(M/64), 1), block=(256, 1, 1); reduces amax into 64 zeroed partials via atomicMax.
extern "C" __global__ void swiglu_bwd_xtq_and_amax_bf16(
    const uint16_t* __restrict__ d_swiglu,
    const uint16_t* __restrict__ gate_up,
    const float* __restrict__ scale_fwd_in,
    uint8_t* __restrict__ xtq_out,
    uint32_t* __restrict__ partials,
    int M,
    int I
) {
    __shared__ uint32_t tile[64][16];
    __shared__ uint32_t rsmem[16];
    const float inv_scale = 1.0f / scale_fwd_in[0];
    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid & 7;
    const int ty = tid >> 3;
    const int bx = static_cast<int>(blockIdx.x);
    const int by = (bx + static_cast<int>(blockIdx.y)) % static_cast<int>(gridDim.y);
    const int col0 = bx * 64;
    const int row0 = by * 64;
    const int64_t row_w = static_cast<int64_t>(I) * 2;
    const bool full_tile = (row0 + 64 <= M) && (col0 + 64 <= I);
    const bool vec_ok =
        full_tile
        && ((I & 7) == 0)
        && ((M & 7) == 0)
        && ((reinterpret_cast<uintptr_t>(d_swiglu) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(gate_up) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(xtq_out) & 7u) == 0u);

    uint32_t max_u = 0u;
    if (vec_ok) {
        const int c = col0 + tx * 8;
            #pragma unroll
            for (int ri = 0; ri < 2; ++ri) {
                const int r_loc = ty + ri * 32;
                const int r = row0 + r_loc;
                const int64_t d_idx = static_cast<int64_t>(r) * I + c;
                const int64_t gu_idx = static_cast<int64_t>(r) * row_w + c;
                uint4 dpk = *reinterpret_cast<const uint4*>(d_swiglu + d_idx);
                uint4 gpk = *reinterpret_cast<const uint4*>(gate_up + gu_idx);
                uint4 upk = *reinterpret_cast<const uint4*>(gate_up + gu_idx + I);
                uint32_t d_w[4] = {dpk.x, dpk.y, dpk.z, dpk.w};
                uint32_t g_w[4] = {gpk.x, gpk.y, gpk.z, gpk.w};
                uint32_t u_w[4] = {upk.x, upk.y, upk.z, upk.w};
                float a0, a1, a2, a3;
                uint32_t q_out[2];
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    float d0, d1, g0, g1, u0, u1;
                    bf16x2_to_f32(d_w[half * 2 + 0], d0, d1);
                    bf16x2_to_f32(g_w[half * 2 + 0], g0, g1);
                    bf16x2_to_f32(u_w[half * 2 + 0], u0, u1);
                    float s0 = fast_sigmoid_f32(g0), s1 = fast_sigmoid_f32(g1);
                    float gs0 = g0 * s0, gs1 = g1 * s1;
                    a0 = (gs0 * u0) * inv_scale; a1 = (gs1 * u1) * inv_scale;
                    uint32_t b0 = max(__float_as_uint(d0 * gs0) & 0x7fffffffu, __float_as_uint(d0 * u0 * s0 * (1.0f + g0 * (1.0f - s0))) & 0x7fffffffu);
                    uint32_t b1 = max(__float_as_uint(d1 * gs1) & 0x7fffffffu, __float_as_uint(d1 * u1 * s1 * (1.0f + g1 * (1.0f - s1))) & 0x7fffffffu);
                    max_u = max(max_u, max(b0, b1));

                    bf16x2_to_f32(d_w[half * 2 + 1], d0, d1);
                    bf16x2_to_f32(g_w[half * 2 + 1], g0, g1);
                    bf16x2_to_f32(u_w[half * 2 + 1], u0, u1);
                    s0 = fast_sigmoid_f32(g0); s1 = fast_sigmoid_f32(g1);
                    gs0 = g0 * s0; gs1 = g1 * s1;
                    a2 = (gs0 * u0) * inv_scale; a3 = (gs1 * u1) * inv_scale;
                    b0 = max(__float_as_uint(d0 * gs0) & 0x7fffffffu, __float_as_uint(d0 * u0 * s0 * (1.0f + g0 * (1.0f - s0))) & 0x7fffffffu);
                    b1 = max(__float_as_uint(d1 * gs1) & 0x7fffffffu, __float_as_uint(d1 * u1 * s1 * (1.0f + g1 * (1.0f - s1))) & 0x7fffffffu);
                    max_u = max(max_u, max(b0, b1));

                    q_out[half] = pack4_ocp_e4m3(a0, a1, a2, a3);
                }
                tile[r_loc][lds_swizzle_word(r_loc, tx * 2 + 0)] = q_out[0];
                tile[r_loc][lds_swizzle_word(r_loc, tx * 2 + 1)] = q_out[1];
            }
        __syncthreads();
        const int mr = row0 + tx * 8;
        const int m_loc = tx * 8;
        #pragma unroll
        for (int ki = 0; ki < 2; ++ki) {
            const int k_loc = ty + ki * 32;
            const int kc = col0 + k_loc;
            const int k_word = k_loc >> 2;
            const int k_shift = (k_loc & 3) * 8;
            uint32_t b0 = (tile[m_loc + 0][lds_swizzle_word(m_loc + 0, k_word)] >> k_shift) & 0xffu;
            uint32_t b1 = (tile[m_loc + 1][lds_swizzle_word(m_loc + 1, k_word)] >> k_shift) & 0xffu;
            uint32_t b2 = (tile[m_loc + 2][lds_swizzle_word(m_loc + 2, k_word)] >> k_shift) & 0xffu;
            uint32_t b3 = (tile[m_loc + 3][lds_swizzle_word(m_loc + 3, k_word)] >> k_shift) & 0xffu;
            uint32_t b4 = (tile[m_loc + 4][lds_swizzle_word(m_loc + 4, k_word)] >> k_shift) & 0xffu;
            uint32_t b5 = (tile[m_loc + 5][lds_swizzle_word(m_loc + 5, k_word)] >> k_shift) & 0xffu;
            uint32_t b6 = (tile[m_loc + 6][lds_swizzle_word(m_loc + 6, k_word)] >> k_shift) & 0xffu;
            uint32_t b7 = (tile[m_loc + 7][lds_swizzle_word(m_loc + 7, k_word)] >> k_shift) & 0xffu;
            uint32_t lo = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            uint32_t hi = b4 | (b5 << 8) | (b6 << 16) | (b7 << 24);
            uint64_t t64 = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
            __builtin_nontemporal_store(t64, reinterpret_cast<uint64_t*>(xtq_out + static_cast<int64_t>(kc) * M + mr));
        }
    } else {
        uint8_t* tile_u8 = reinterpret_cast<uint8_t*>(&tile[0][0]);
        #pragma nounroll
        for (int ri = 0; ri < 2; ++ri) {
            const int r_loc = ty + ri * 32;
            const int r = row0 + r_loc;
            #pragma nounroll
            for (int ci = 0; ci < 8; ++ci) {
                const int c_loc = tx * 8 + ci;
                const int c = col0 + c_loc;
                if (r < M && c < I) {
                    const int64_t d_idx = static_cast<int64_t>(r) * I + c;
                    const int64_t gu_idx = static_cast<int64_t>(r) * row_w + c;
                    float d = bf16_to_f32(d_swiglu[d_idx]);
                    float g = bf16_to_f32(gate_up[gu_idx]);
                    float u = bf16_to_f32(gate_up[gu_idx + I]);
                    float s = fast_sigmoid_f32(g);
                    float gs = g * s;
                    tile_u8[r_loc * 64 + c_loc] = cvt1_ocp_e4m3((gs * u) * inv_scale);
                    float dup = d * gs;
                    float dgate = d * u * s * (1.0f + g * (1.0f - s));
                    uint32_t bu = __float_as_uint(dup) & 0x7fffffffu;
                    uint32_t bg = __float_as_uint(dgate) & 0x7fffffffu;
                    uint32_t b = (bu > bg) ? bu : bg;
                    if (b > max_u) max_u = b;
                }
            }
        }
        __syncthreads();
        #pragma nounroll
        for (int ki = 0; ki < 2; ++ki) {
            const int k_loc = ty + ki * 32;
            const int kc = col0 + k_loc;
            #pragma nounroll
            for (int mi = 0; mi < 8; ++mi) {
                const int m_loc = tx * 8 + mi;
                const int mr = row0 + m_loc;
                if (kc < I && mr < M) {
                    xtq_out[static_cast<int64_t>(kc) * M + mr] = tile_u8[m_loc * 64 + k_loc];
                }
            }
        }
    }
    uint32_t res = block_reduce_max_u32(max_u, rsmem);
    if (tid == 0) {
        atomicMax(reinterpret_cast<unsigned int*>(partials + ((bx + by) & 63)), static_cast<unsigned int>(res));
    }
}

// Row-only SwiGLU backward -> OCP FP8 e5m2 (zero LDS, zero transpose writes; used for frozen weights).
extern "C" __global__ void swiglu_bwd_fp8_e5m2_bf16(
    const uint16_t* __restrict__ d_swiglu,
    const uint16_t* __restrict__ gate_up,
    const uint32_t* __restrict__ partials,
    uint8_t* __restrict__ dyq_out,
    float* __restrict__ scale_out,
    int M,
    int I,
    int n_partials
) {
    __shared__ uint32_t smem[16];
    float scale, inv_scale;
    resolve_fp8_scale_from_partials(partials, n_partials, 57344.0f, smem, scale, inv_scale);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        scale_out[0] = scale;
    }
    const int tid = static_cast<int>(threadIdx.x);
    if (
        ((I & 7) == 0)
        && ((reinterpret_cast<uintptr_t>(d_swiglu) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(gate_up) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(dyq_out) & 7u) == 0u)
    ) {
        const int i8_stride = I >> 3;
        const int row_u4 = I >> 2;
        const uint4* ds_v = reinterpret_cast<const uint4*>(d_swiglu);
        const uint4* gu_v = reinterpret_cast<const uint4*>(gate_up);
        uint2* ov = reinterpret_cast<uint2*>(dyq_out);
        for (int r = static_cast<int>(blockIdx.x); r < M; r += static_cast<int>(gridDim.x)) {
            const int64_t ds_base = static_cast<int64_t>(r) * i8_stride;
            const int64_t row_base = static_cast<int64_t>(r) * row_u4;
            for (int c8 = tid; c8 < i8_stride; c8 += static_cast<int>(blockDim.x)) {
                uint4 dpk = ds_v[ds_base + c8];
                uint4 gpk = gu_v[row_base + c8];
                uint4 upk = gu_v[row_base + i8_stride + c8];
                uint32_t d_w[4] = {dpk.x, dpk.y, dpk.z, dpk.w};
                uint32_t g_w[4] = {gpk.x, gpk.y, gpk.z, gpk.w};
                uint32_t u_w[4] = {upk.x, upk.y, upk.z, upk.w};
                uint32_t qg_w[2], qu_w[2];
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    float d0, d1, g0, g1, u0, u1;
                    bf16x2_to_f32(d_w[half * 2 + 0], d0, d1);
                    bf16x2_to_f32(g_w[half * 2 + 0], g0, g1);
                    bf16x2_to_f32(u_w[half * 2 + 0], u0, u1);
                    float s0 = fast_sigmoid_f32(g0), s1 = fast_sigmoid_f32(g1);
                    float du0 = (d0 * (g0 * s0)) * inv_scale;
                    float dg0 = (d0 * u0 * s0 * (1.0f + g0 * (1.0f - s0))) * inv_scale;
                    float du1 = (d1 * (g1 * s1)) * inv_scale;
                    float dg1 = (d1 * u1 * s1 * (1.0f + g1 * (1.0f - s1))) * inv_scale;

                    bf16x2_to_f32(d_w[half * 2 + 1], d0, d1);
                    bf16x2_to_f32(g_w[half * 2 + 1], g0, g1);
                    bf16x2_to_f32(u_w[half * 2 + 1], u0, u1);
                    s0 = fast_sigmoid_f32(g0); s1 = fast_sigmoid_f32(g1);
                    float du2 = (d0 * (g0 * s0)) * inv_scale;
                    float dg2 = (d0 * u0 * s0 * (1.0f + g0 * (1.0f - s0))) * inv_scale;
                    float du3 = (d1 * (g1 * s1)) * inv_scale;
                    float dg3 = (d1 * u1 * s1 * (1.0f + g1 * (1.0f - s1))) * inv_scale;

                    qg_w[half] = pack4_ocp_e5m2(dg0, dg1, dg2, dg3);
                    qu_w[half] = pack4_ocp_e5m2(du0, du1, du2, du3);
                }
                uint2 qg_res, qu_res;
                qg_res.x = qg_w[0];
                qg_res.y = qg_w[1];
                qu_res.x = qu_w[0];
                qu_res.y = qu_w[1];
                ov[row_base + c8] = qg_res;
                ov[row_base + i8_stride + c8] = qu_res;
            }
        }
    } else {
        const int64_t row_w = static_cast<int64_t>(I) * 2;
        for (int r = static_cast<int>(blockIdx.x); r < M; r += static_cast<int>(gridDim.x)) {
            const int64_t ds_base = static_cast<int64_t>(r) * I;
            const int64_t row_base = static_cast<int64_t>(r) * row_w;
            for (int c = tid; c < I; c += static_cast<int>(blockDim.x)) {
                float d = bf16_to_f32(d_swiglu[ds_base + c]);
                float g = bf16_to_f32(gate_up[row_base + c]);
                float u = bf16_to_f32(gate_up[row_base + I + c]);
                float s = fast_sigmoid_f32(g);
                dyq_out[row_base + c] = cvt1_ocp_e5m2((d * u * s * (1.0f + g * (1.0f - s))) * inv_scale);
                dyq_out[row_base + I + c] = cvt1_ocp_e5m2((d * (g * s)) * inv_scale);
            }
        }
    }
}

// Single-tile (4096 B LDS) sequential transpose for gate & up halves:
// halves LDS usage (8256 -> 4160 B, 2x workgroups/CU) and eliminates simultaneous tg/tu GDDR6 channel clashing.
extern "C" __global__ void swiglu_bwd_fp8_e5m2_dual_bf16(
    const uint16_t* __restrict__ d_swiglu,
    const uint16_t* __restrict__ gate_up,
    const uint32_t* __restrict__ partials,
    uint8_t* __restrict__ dyq_out,
    uint8_t* __restrict__ dytq_out,
    float* __restrict__ scale_out,
    int M,
    int I,
    int n_partials
) {
    __shared__ uint32_t rsmem[16];
    __shared__ uint32_t tile[64][16];
    float scale, inv_scale;
    resolve_fp8_scale_from_partials(partials, n_partials, 57344.0f, rsmem, scale, inv_scale);
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
        scale_out[0] = scale;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid & 7;
    const int ty = tid >> 3;
    const int bx = static_cast<int>(blockIdx.x);
    const int by = (bx + static_cast<int>(blockIdx.y)) % static_cast<int>(gridDim.y);
    const int col0 = bx * 64;
    const int row0 = by * 64;
    const int64_t row_w = static_cast<int64_t>(I) * 2;
    const bool full_tile = (row0 + 64 <= M) && (col0 + 64 <= I);
    const bool vec_ok =
        full_tile
        && ((I & 7) == 0)
        && ((M & 7) == 0)
        && ((reinterpret_cast<uintptr_t>(d_swiglu) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(gate_up) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(dyq_out) & 7u) == 0u)
        && ((reinterpret_cast<uintptr_t>(dytq_out) & 7u) == 0u);

    if (vec_ok) {
        const int c = col0 + tx * 8;
        uint2 qu_save[2];
        #pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            const int r_loc = ty + ri * 32;
            const int r = row0 + r_loc;
            const int64_t d_idx = static_cast<int64_t>(r) * I + c;
            const int64_t gu_idx = static_cast<int64_t>(r) * row_w + c;
            uint4 dpk = *reinterpret_cast<const uint4*>(d_swiglu + d_idx);
            uint4 gpk = *reinterpret_cast<const uint4*>(gate_up + gu_idx);
            uint4 upk = *reinterpret_cast<const uint4*>(gate_up + gu_idx + I);
            uint32_t d_w[4] = {dpk.x, dpk.y, dpk.z, dpk.w};
            uint32_t g_w[4] = {gpk.x, gpk.y, gpk.z, gpk.w};
            uint32_t u_w[4] = {upk.x, upk.y, upk.z, upk.w};
            uint32_t qg_w[2], qu_w[2];
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                float d0, d1, g0, g1, u0, u1;
                bf16x2_to_f32(d_w[half * 2 + 0], d0, d1);
                bf16x2_to_f32(g_w[half * 2 + 0], g0, g1);
                bf16x2_to_f32(u_w[half * 2 + 0], u0, u1);
                float s0 = fast_sigmoid_f32(g0), s1 = fast_sigmoid_f32(g1);
                float du0 = (d0 * (g0 * s0)) * inv_scale;
                float dg0 = (d0 * u0 * s0 * (1.0f + g0 * (1.0f - s0))) * inv_scale;
                float du1 = (d1 * (g1 * s1)) * inv_scale;
                float dg1 = (d1 * u1 * s1 * (1.0f + g1 * (1.0f - s1))) * inv_scale;

                bf16x2_to_f32(d_w[half * 2 + 1], d0, d1);
                bf16x2_to_f32(g_w[half * 2 + 1], g0, g1);
                bf16x2_to_f32(u_w[half * 2 + 1], u0, u1);
                s0 = fast_sigmoid_f32(g0); s1 = fast_sigmoid_f32(g1);
                float du2 = (d0 * (g0 * s0)) * inv_scale;
                float dg2 = (d0 * u0 * s0 * (1.0f + g0 * (1.0f - s0))) * inv_scale;
                float du3 = (d1 * (g1 * s1)) * inv_scale;
                float dg3 = (d1 * u1 * s1 * (1.0f + g1 * (1.0f - s1))) * inv_scale;

                qg_w[half] = pack4_ocp_e5m2(dg0, dg1, dg2, dg3);
                qu_w[half] = pack4_ocp_e5m2(du0, du1, du2, du3);
            }
            uint64_t qg64 = static_cast<uint64_t>(qg_w[0]) | (static_cast<uint64_t>(qg_w[1]) << 32);
            uint64_t qu64 = static_cast<uint64_t>(qu_w[0]) | (static_cast<uint64_t>(qu_w[1]) << 32);
            __builtin_nontemporal_store(qg64, reinterpret_cast<uint64_t*>(dyq_out + gu_idx));
            __builtin_nontemporal_store(qu64, reinterpret_cast<uint64_t*>(dyq_out + gu_idx + I));
            tile[r_loc][lds_swizzle_word(r_loc, tx * 2 + 0)] = qg_w[0];
            tile[r_loc][lds_swizzle_word(r_loc, tx * 2 + 1)] = qg_w[1];
            qu_save[ri].x = qu_w[0];
            qu_save[ri].y = qu_w[1];
        }
        __syncthreads();
        const int mr = row0 + tx * 8;
        const int m_loc = tx * 8;
        #pragma unroll
        for (int ki = 0; ki < 2; ++ki) {
            const int k_loc = ty + ki * 32;
            const int kc = col0 + k_loc;
            const int k_word = k_loc >> 2;
            const int k_shift = (k_loc & 3) * 8;
            uint32_t g0 = (tile[m_loc + 0][lds_swizzle_word(m_loc + 0, k_word)] >> k_shift) & 0xffu;
            uint32_t g1 = (tile[m_loc + 1][lds_swizzle_word(m_loc + 1, k_word)] >> k_shift) & 0xffu;
            uint32_t g2 = (tile[m_loc + 2][lds_swizzle_word(m_loc + 2, k_word)] >> k_shift) & 0xffu;
            uint32_t g3 = (tile[m_loc + 3][lds_swizzle_word(m_loc + 3, k_word)] >> k_shift) & 0xffu;
            uint32_t g4 = (tile[m_loc + 4][lds_swizzle_word(m_loc + 4, k_word)] >> k_shift) & 0xffu;
            uint32_t g5 = (tile[m_loc + 5][lds_swizzle_word(m_loc + 5, k_word)] >> k_shift) & 0xffu;
            uint32_t g6 = (tile[m_loc + 6][lds_swizzle_word(m_loc + 6, k_word)] >> k_shift) & 0xffu;
            uint32_t g7 = (tile[m_loc + 7][lds_swizzle_word(m_loc + 7, k_word)] >> k_shift) & 0xffu;
            uint32_t lo = g0 | (g1 << 8) | (g2 << 16) | (g3 << 24);
            uint32_t hi = g4 | (g5 << 8) | (g6 << 16) | (g7 << 24);
            uint64_t tg64 = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
            __builtin_nontemporal_store(tg64, reinterpret_cast<uint64_t*>(dytq_out + static_cast<int64_t>(kc) * M + mr));
        }
        __syncthreads();
        #pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            const int r_loc = ty + ri * 32;
            tile[r_loc][lds_swizzle_word(r_loc, tx * 2 + 0)] = qu_save[ri].x;
            tile[r_loc][lds_swizzle_word(r_loc, tx * 2 + 1)] = qu_save[ri].y;
        }
        __syncthreads();
        #pragma unroll
        for (int ki = 0; ki < 2; ++ki) {
            const int k_loc = ty + ki * 32;
            const int kc = col0 + k_loc;
            const int k_word = k_loc >> 2;
            const int k_shift = (k_loc & 3) * 8;
            uint32_t u0 = (tile[m_loc + 0][lds_swizzle_word(m_loc + 0, k_word)] >> k_shift) & 0xffu;
            uint32_t u1 = (tile[m_loc + 1][lds_swizzle_word(m_loc + 1, k_word)] >> k_shift) & 0xffu;
            uint32_t u2 = (tile[m_loc + 2][lds_swizzle_word(m_loc + 2, k_word)] >> k_shift) & 0xffu;
            uint32_t u3 = (tile[m_loc + 3][lds_swizzle_word(m_loc + 3, k_word)] >> k_shift) & 0xffu;
            uint32_t u4 = (tile[m_loc + 4][lds_swizzle_word(m_loc + 4, k_word)] >> k_shift) & 0xffu;
            uint32_t u5 = (tile[m_loc + 5][lds_swizzle_word(m_loc + 5, k_word)] >> k_shift) & 0xffu;
            uint32_t u6 = (tile[m_loc + 6][lds_swizzle_word(m_loc + 6, k_word)] >> k_shift) & 0xffu;
            uint32_t u7 = (tile[m_loc + 7][lds_swizzle_word(m_loc + 7, k_word)] >> k_shift) & 0xffu;
            uint32_t lo = u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
            uint32_t hi = u4 | (u5 << 8) | (u6 << 16) | (u7 << 24);
            uint64_t tu64 = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
            __builtin_nontemporal_store(tu64, reinterpret_cast<uint64_t*>(dytq_out + static_cast<int64_t>(kc + I) * M + mr));
        }
    } else {
        uint8_t* tile_u8 = reinterpret_cast<uint8_t*>(&tile[0][0]);
        uint64_t qu_row0 = 0ull;
        uint64_t qu_row1 = 0ull;
        #pragma nounroll
        for (int ri = 0; ri < 2; ++ri) {
            const int r_loc = ty + ri * 32;
            const int r = row0 + r_loc;
            uint64_t packed_u = 0ull;
            #pragma nounroll
            for (int ci = 0; ci < 8; ++ci) {
                const int c_loc = tx * 8 + ci;
                const int c = col0 + c_loc;
                if (r < M && c < I) {
                    const int64_t d_idx = static_cast<int64_t>(r) * I + c;
                    const int64_t gu_idx = static_cast<int64_t>(r) * row_w + c;
                    float d = bf16_to_f32(d_swiglu[d_idx]);
                    float g = bf16_to_f32(gate_up[gu_idx]);
                    float u = bf16_to_f32(gate_up[gu_idx + I]);
                    float s = fast_sigmoid_f32(g);
                    uint8_t qg = cvt1_ocp_e5m2((d * u * s * (1.0f + g * (1.0f - s))) * inv_scale);
                    uint8_t qu = cvt1_ocp_e5m2((d * (g * s)) * inv_scale);
                    dyq_out[gu_idx] = qg;
                    dyq_out[gu_idx + I] = qu;
                    tile_u8[r_loc * 64 + c_loc] = qg;
                    packed_u |= (static_cast<uint64_t>(qu) << (ci * 8));
                }
            }
            if (ri == 0) qu_row0 = packed_u;
            else qu_row1 = packed_u;
        }
        __syncthreads();
        #pragma nounroll
        for (int ki = 0; ki < 2; ++ki) {
            const int k_loc = ty + ki * 32;
            const int kc = col0 + k_loc;
            #pragma nounroll
            for (int mi = 0; mi < 8; ++mi) {
                const int m_loc = tx * 8 + mi;
                const int mr = row0 + m_loc;
                if (kc < I && mr < M) {
                    dytq_out[static_cast<int64_t>(kc) * M + mr] = tile_u8[m_loc * 64 + k_loc];
                }
            }
        }
        __syncthreads();
        #pragma nounroll
        for (int ri = 0; ri < 2; ++ri) {
            const int r_loc = ty + ri * 32;
            uint64_t packed_u = (ri == 0) ? qu_row0 : qu_row1;
            #pragma nounroll
            for (int ci = 0; ci < 8; ++ci) {
                const int c_loc = tx * 8 + ci;
                tile_u8[r_loc * 64 + c_loc] = static_cast<uint8_t>((packed_u >> (ci * 8)) & 0xffull);
            }
        }
        __syncthreads();
        #pragma nounroll
        for (int ki = 0; ki < 2; ++ki) {
            const int k_loc = ty + ki * 32;
            const int kc = col0 + k_loc;
            #pragma nounroll
            for (int mi = 0; mi < 8; ++mi) {
                const int m_loc = tx * 8 + mi;
                const int mr = row0 + m_loc;
                if (kc < I && mr < M) {
                    dytq_out[static_cast<int64_t>(kc + I) * M + mr] = tile_u8[m_loc * 64 + k_loc];
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 6. Wave32-per-Head Fused QK-RMSNorm + RoPE + Varlen Packing (D == 128, BF16)
// -----------------------------------------------------------------------------
// 0 LDS, 0 __syncthreads(): each 32-lane wavefront owns 1 head of D=128 (4 elems/lane: {lane, +32, +64, +96}),
// keeping RoPE pairs (lane, lane+64) and (lane+32, lane+96) in the same thread's registers.
extern "C" __global__ void qknorm_rope_qkv_packed_fwd_bf16_d128(
    const uint16_t* __restrict__ qkv,
    const float* __restrict__ qw,
    const float* __restrict__ kw,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    uint16_t* __restrict__ q_out,
    uint16_t* __restrict__ k_out,
    uint16_t* __restrict__ v_out,
    float* __restrict__ rstd_q,
    float* __restrict__ rstd_k,
    int N_tok,
    int T,
    int H_q,
    int H_kv,
    int B_cos,
    float eps
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int H_tot = H_q + 2 * H_kv;
    const int wave_idx = static_cast<int>(blockIdx.x) * 8 + wid;
    const int total_waves = N_tok * H_tot;
    if (wave_idx >= total_waves) return;

    const int tok = wave_idx / H_tot;
    const int h_all = wave_idx - tok * H_tot;
    const int64_t qkv_base = (static_cast<int64_t>(tok) * H_tot + h_all) * 128;

    if (h_all >= H_q + H_kv) {
        const int h_v = h_all - H_q - H_kv;
        const int64_t v_base = (static_cast<int64_t>(tok) * H_kv + h_v) * 128;
        const uint2* v_src = reinterpret_cast<const uint2*>(qkv + qkv_base);
        uint2* v_dst = reinterpret_cast<uint2*>(v_out + v_base);
        v_dst[lane] = v_src[lane];
        return;
    }

    const bool is_k = (h_all >= H_q);
    const int h_local = is_k ? (h_all - H_q) : h_all;
    const int H_this = is_k ? H_kv : H_q;
    const float* w_ptr = is_k ? kw : qw;
    uint16_t* out_ptr = is_k ? k_out : q_out;
    float* rstd_ptr = is_k ? rstd_k : rstd_q;

    float x0 = bf16_to_f32(qkv[qkv_base + lane]);
    float x1 = bf16_to_f32(qkv[qkv_base + lane + 32]);
    float x2 = bf16_to_f32(qkv[qkv_base + lane + 64]);
    float x3 = bf16_to_f32(qkv[qkv_base + lane + 96]);
    float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor(ss, off, 32);
    }
    float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);
    if (lane == 0) {
        rstd_ptr[static_cast<int64_t>(tok) * H_this + h_local] = inv_rms;
    }

    float y0 = round_trip_f32<uint16_t>(x0 * inv_rms) * w_ptr[lane];
    float y1 = round_trip_f32<uint16_t>(x1 * inv_rms) * w_ptr[lane + 32];
    float y2 = round_trip_f32<uint16_t>(x2 * inv_rms) * w_ptr[lane + 64];
    float y3 = round_trip_f32<uint16_t>(x3 * inv_rms) * w_ptr[lane + 96];

    const int t_idx = (B_cos == 1) ? (tok % T) : tok;
    const int64_t cs_base = static_cast<int64_t>(t_idx) * 128;
    float c0 = cos_tab[cs_base + lane];
    float s0 = sin_tab[cs_base + lane];
    float c1 = cos_tab[cs_base + lane + 32];
    float s1 = sin_tab[cs_base + lane + 32];
    float c2 = cos_tab[cs_base + lane + 64];
    float s2 = sin_tab[cs_base + lane + 64];
    float c3 = cos_tab[cs_base + lane + 96];
    float s3 = sin_tab[cs_base + lane + 96];

    const int64_t out_base = (static_cast<int64_t>(tok) * H_this + h_local) * 128;
    out_ptr[out_base + lane]      = f32_to_bf16(y0 * c0 - y2 * s0);
    out_ptr[out_base + lane + 32] = f32_to_bf16(y1 * c1 - y3 * s1);
    out_ptr[out_base + lane + 64] = f32_to_bf16(y2 * c2 + y0 * s2);
    out_ptr[out_base + lane + 96] = f32_to_bf16(y3 * c3 + y1 * s3);
}

extern "C" __global__ void qknorm_rope_qkv_packed_bwd_bf16_d128(
    const uint16_t* __restrict__ dq_out,
    const uint16_t* __restrict__ dk_out,
    const uint16_t* __restrict__ dv_out,
    const uint16_t* __restrict__ qkv,
    const float* __restrict__ qw,
    const float* __restrict__ kw,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    const float* __restrict__ rstd_q,
    const float* __restrict__ rstd_k,
    uint16_t* __restrict__ dqkv,
    float* __restrict__ dqw_out,
    float* __restrict__ dkw_out,
    int N_tok,
    int T,
    int H_q,
    int H_kv,
    int B_cos
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int H_tot = H_q + 2 * H_kv;
    const int n_chunks = (N_tok + 15) >> 4;
    const int wave_idx = static_cast<int>(blockIdx.x) * 8 + wid;
    if (wave_idx >= n_chunks * H_tot) return;

    const int chunk = wave_idx / H_tot;
    const int h_all = wave_idx - chunk * H_tot;
    const int tok0 = chunk * 16;
    const int tok1 = (tok0 + 16 < N_tok) ? (tok0 + 16) : N_tok;

    if (h_all >= H_q + H_kv) {
        const int h_v = h_all - H_q - H_kv;
        for (int tok = tok0; tok < tok1; ++tok) {
            const int64_t v_base = (static_cast<int64_t>(tok) * H_kv + h_v) * 128;
            const int64_t qkv_base = (static_cast<int64_t>(tok) * H_tot + h_all) * 128;
            const uint2* dv_src = reinterpret_cast<const uint2*>(dv_out + v_base);
            uint2* dqkv_dst = reinterpret_cast<uint2*>(dqkv + qkv_base);
            dqkv_dst[lane] = dv_src[lane];
        }
        return;
    }

    const bool is_k = (h_all >= H_q);
    const int h_local = is_k ? (h_all - H_q) : h_all;
    const int H_this = is_k ? H_kv : H_q;
    const uint16_t* dout_ptr = is_k ? dk_out : dq_out;
    const float* w_ptr = is_k ? kw : qw;
    const float* rstd_ptr = is_k ? rstd_k : rstd_q;
    float* dw_ptr = is_k ? dkw_out : dqw_out;

    const float w0 = w_ptr[lane];
    const float w1 = w_ptr[lane + 32];
    const float w2 = w_ptr[lane + 64];
    const float w3 = w_ptr[lane + 96];
    float dw0 = 0.0f, dw1 = 0.0f, dw2 = 0.0f, dw3 = 0.0f;

    for (int tok = tok0; tok < tok1; ++tok) {
        const int64_t head_idx = static_cast<int64_t>(tok) * H_this + h_local;
        const int64_t out_base = head_idx * 128;
        const int64_t qkv_base = (static_cast<int64_t>(tok) * H_tot + h_all) * 128;
        const int t_idx = (B_cos == 1) ? (tok % T) : tok;
        const int64_t cs_base = static_cast<int64_t>(t_idx) * 128;
        const float inv_rms = rstd_ptr[head_idx];

        float g0 = bf16_to_f32(dout_ptr[out_base + lane]);
        float g1 = bf16_to_f32(dout_ptr[out_base + lane + 32]);
        float g2 = bf16_to_f32(dout_ptr[out_base + lane + 64]);
        float g3 = bf16_to_f32(dout_ptr[out_base + lane + 96]);

        float c0 = cos_tab[cs_base + lane];
        float s0 = sin_tab[cs_base + lane];
        float c1 = cos_tab[cs_base + lane + 32];
        float s1 = sin_tab[cs_base + lane + 32];
        float c2 = cos_tab[cs_base + lane + 64];
        float s2 = sin_tab[cs_base + lane + 64];
        float c3 = cos_tab[cs_base + lane + 96];
        float s3 = sin_tab[cs_base + lane + 96];

        float dy0 = g0 * c0 + g2 * s2;
        float dy2 = -g0 * s0 + g2 * c2;
        float dy1 = g1 * c1 + g3 * s3;
        float dy3 = -g1 * s1 + g3 * c3;

        float yh0 = bf16_to_f32(qkv[qkv_base + lane]) * inv_rms;
        float yh1 = bf16_to_f32(qkv[qkv_base + lane + 32]) * inv_rms;
        float yh2 = bf16_to_f32(qkv[qkv_base + lane + 64]) * inv_rms;
        float yh3 = bf16_to_f32(qkv[qkv_base + lane + 96]) * inv_rms;

        float dot = (dy0 * w0) * yh0 + (dy1 * w1) * yh1 + (dy2 * w2) * yh2 + (dy3 * w3) * yh3;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor(dot, off, 32);
        }
        float mean_dot = dot * (1.0f / 128.0f);

        dqkv[qkv_base + lane]      = f32_to_bf16(inv_rms * (dy0 * w0 - yh0 * mean_dot));
        dqkv[qkv_base + lane + 32] = f32_to_bf16(inv_rms * (dy1 * w1 - yh1 * mean_dot));
        dqkv[qkv_base + lane + 64] = f32_to_bf16(inv_rms * (dy2 * w2 - yh2 * mean_dot));
        dqkv[qkv_base + lane + 96] = f32_to_bf16(inv_rms * (dy3 * w3 - yh3 * mean_dot));

        if (dw_ptr != nullptr) {
            dw0 += dy0 * yh0;
            dw1 += dy1 * yh1;
            dw2 += dy2 * yh2;
            dw3 += dy3 * yh3;
        }
    }

    if (dw_ptr != nullptr) {
        atomicAdd(dw_ptr + lane,      dw0);
        atomicAdd(dw_ptr + lane + 32, dw1);
        atomicAdd(dw_ptr + lane + 64, dw2);
        atomicAdd(dw_ptr + lane + 96, dw3);
    }
}

// -----------------------------------------------------------------------------
// 7. Fused SR-BF16 Muon Weight Decay + Step + Unbiased Philox Stochastic Rounding
// -----------------------------------------------------------------------------
__device__ __forceinline__ uint4 philox4x32_7(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, uint32_t k0, uint32_t k1) {
    #pragma unroll
    for (int r = 0; r < 7; ++r) {
        uint64_t p0 = static_cast<uint64_t>(c0) * 0xD2511F53ull;
        uint64_t p1 = static_cast<uint64_t>(c2) * 0xCD9E8D57ull;
        uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        uint32_t lo0 = static_cast<uint32_t>(p0);
        uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        uint32_t lo1 = static_cast<uint32_t>(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    uint4 out;
    out.x = c0; out.y = c1; out.z = c2; out.w = c3;
    return out;
}

__device__ __forceinline__ uint16_t sr_f32_to_bf16(float pv, uint32_t r16) {
    uint32_t bits = __float_as_uint(pv);
    if ((bits & 0x7f800000u) == 0x7f800000u) {
        return f32_to_bf16(pv);
    }
    return static_cast<uint16_t>((bits + r16) >> 16);
}

template <typename T_UPD>
__device__ __forceinline__ void sr_bf16_muon_update_impl(
    uint16_t* __restrict__ p,
    const T_UPD* __restrict__ upd,
    const uint32_t* __restrict__ seed_ptr,
    float lr_wd,
    float neg_lr_scale,
    int cautious_wd,
    int64_t n
) {
    const uint32_t k0 = seed_ptr[0];
    const uint32_t k1 = seed_ptr[1];
    const int64_t gtid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const float wd_keep = 1.0f - lr_wd;
    const bool aligned =
        ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(upd) & 15u) == 0u);

    if (aligned) {
        uint4* pv_ptr = reinterpret_cast<uint4*>(p);
        const int64_t n8 = n >> 3;
        for (int64_t i = gtid; i < n8; i += stride) {
            uint4 pk = pv_ptr[i];
            float pf[8], uf[8];
            bf16x2_to_f32(pk.x, pf[0], pf[1]);
            bf16x2_to_f32(pk.y, pf[2], pf[3]);
            bf16x2_to_f32(pk.z, pf[4], pf[5]);
            bf16x2_to_f32(pk.w, pf[6], pf[7]);
            if constexpr (sizeof(T_UPD) == 4) {
                const float4* uv = reinterpret_cast<const float4*>(upd + (i << 3));
                float4 u0 = uv[0], u1 = uv[1];
                uf[0] = u0.x; uf[1] = u0.y; uf[2] = u0.z; uf[3] = u0.w;
                uf[4] = u1.x; uf[5] = u1.y; uf[6] = u1.z; uf[7] = u1.w;
            } else {
                uint4 uk = *reinterpret_cast<const uint4*>(upd + (i << 3));
                bf16x2_to_f32(uk.x, uf[0], uf[1]);
                bf16x2_to_f32(uk.y, uf[2], uf[3]);
                bf16x2_to_f32(uk.z, uf[4], uf[5]);
                bf16x2_to_f32(uk.w, uf[6], uf[7]);
            }
            uint4 rnd = philox4x32_7(static_cast<uint32_t>(i), static_cast<uint32_t>(i >> 32), 0x243F6A88u, 0x85A308D3u, k0, k1);
            uint32_t r16[8] = {
                rnd.x & 0xffffu, rnd.x >> 16,
                rnd.y & 0xffffu, rnd.y >> 16,
                rnd.z & 0xffffu, rnd.z >> 16,
                rnd.w & 0xffffu, rnd.w >> 16
            };
            uint16_t ob[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float v = pf[j];
                float u = uf[j];
                if (lr_wd != 0.0f) {
                    if (cautious_wd) {
                        if (v * u > 0.0f) v -= v * lr_wd;
                    } else {
                        v *= wd_keep;
                    }
                }
                v += neg_lr_scale * u;
                ob[j] = sr_f32_to_bf16(v, r16[j]);
            }
            uint4 out_pk;
            out_pk.x = static_cast<uint32_t>(ob[0]) | (static_cast<uint32_t>(ob[1]) << 16);
            out_pk.y = static_cast<uint32_t>(ob[2]) | (static_cast<uint32_t>(ob[3]) << 16);
            out_pk.z = static_cast<uint32_t>(ob[4]) | (static_cast<uint32_t>(ob[5]) << 16);
            out_pk.w = static_cast<uint32_t>(ob[6]) | (static_cast<uint32_t>(ob[7]) << 16);
            pv_ptr[i] = out_pk;
        }
        for (int64_t i = (n8 << 3) + gtid; i < n; i += stride) {
            float v = bf16_to_f32(p[i]);
            float u = load_f32<T_UPD>(upd, i);
            if (lr_wd != 0.0f) {
                if (cautious_wd) {
                    if (v * u > 0.0f) v -= v * lr_wd;
                } else {
                    v *= wd_keep;
                }
            }
            v += neg_lr_scale * u;
            uint4 rnd = philox4x32_7(static_cast<uint32_t>(i), static_cast<uint32_t>(i >> 32), 0x13198A2Eu, 0x03707344u, k0, k1);
            p[i] = sr_f32_to_bf16(v, rnd.x & 0xffffu);
        }
    } else {
        for (int64_t i = gtid; i < n; i += stride) {
            float v = bf16_to_f32(p[i]);
            float u = load_f32<T_UPD>(upd, i);
            if (lr_wd != 0.0f) {
                if (cautious_wd) {
                    if (v * u > 0.0f) v -= v * lr_wd;
                } else {
                    v *= wd_keep;
                }
            }
            v += neg_lr_scale * u;
            uint4 rnd = philox4x32_7(static_cast<uint32_t>(i), static_cast<uint32_t>(i >> 32), 0x13198A2Eu, 0x03707344u, k0, k1);
            p[i] = sr_f32_to_bf16(v, rnd.x & 0xffffu);
        }
    }
}

extern "C" __global__ void fused_sr_bf16_muon_update_f32(
    uint16_t* p, const float* upd, const uint32_t* seed_ptr, float lr_wd, float neg_lr_scale, int cautious_wd, int64_t n
) {
    sr_bf16_muon_update_impl<float>(p, upd, seed_ptr, lr_wd, neg_lr_scale, cautious_wd, n);
}

extern "C" __global__ void fused_sr_bf16_muon_update_bf16(
    uint16_t* p, const uint16_t* upd, const uint32_t* seed_ptr, float lr_wd, float neg_lr_scale, int cautious_wd, int64_t n
) {
    sr_bf16_muon_update_impl<uint16_t>(p, upd, seed_ptr, lr_wd, neg_lr_scale, cautious_wd, n);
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
    "fp8_amax_partials_bf16",
    "fp8_amax_partials_f32",
    "fp8_quantize_e4m3_bf16",
    "fp8_quantize_e4m3_f32",
    "fp8_quantize_e4m3_with_scale_bf16",
    "fp8_quantize_e4m3_with_scale_f32",
    "fp8_quantize_e4m3_with_scale_dual_bf16",
    "fp8_quantize_e4m3_with_scale_dual_f32",
    "fp8_quantize_e4m3_dual_bf16",
    "fp8_quantize_e4m3_dual_f32",
    "fp8_quantize_e5m2_bf16",
    "fp8_quantize_e5m2_f32",
    "fp8_quantize_e5m2_dual_bf16",
    "fp8_quantize_e5m2_dual_f32",
    "fp8_transpose_u8",
    "swiglu_fwd_fp8_amax_bf16",
    "swiglu_fwd_fp8_e4m3_bf16",
    "swiglu_fwd_fp8_e4m3_t_bf16",
    "swiglu_bwd_fp8_amax_bf16",
    "swiglu_bwd_xtq_and_amax_bf16",
    "swiglu_bwd_fp8_e5m2_bf16",
    "swiglu_bwd_fp8_e5m2_dual_bf16",
    "qknorm_rope_qkv_packed_fwd_bf16_d128",
    "qknorm_rope_qkv_packed_bwd_bf16_d128",
    "fused_sr_bf16_muon_update_f32",
    "fused_sr_bf16_muon_update_bf16",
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
        torch_root = Path(torch.__file__).resolve().parent.parent
        candidates.extend(
            [
                torch_root / "_rocm_sdk_devel" / "bin" / exe,
                torch_root / "_rocm_sdk_core" / "bin" / exe,
                Path("/opt/rocm/bin/hipcc"),
                Path("/usr/bin/hipcc"),
            ]
        )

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
        torch_root = Path(torch.__file__).resolve().parent.parent
        linux_cands: list[str] = [
            "libamdhip64.so",
            "libamdhip64.so.7",
            "libamdhip64.so.6",
            str(torch_root / "_rocm_sdk_core" / "lib" / "libamdhip64.so.7"),
            str(torch_root / "_rocm_sdk_core" / "lib" / "libamdhip64.so"),
        ]
        for cand_name in linux_cands:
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
    rdna4_pk_fp8 = 1 if arch.lower().startswith("gfx12") else 0
    digest = hashlib.sha256(f"{arch}\npk_fp8={rdna4_pk_fp8}\n{_HIP_KERNEL_SOURCE}".encode("utf-8")).hexdigest()[:24]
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
            f"-DORRERY_RDNA4_PK_FP8={rdna4_pk_fp8}",
            f"--offload-arch={arch}",
        ]
        hip_env = os.environ.copy()
        if "HIPCC_COMPILE_FLAGS_APPEND" not in hip_env:
            rocm_core = Path(torch.__file__).resolve().parent.parent / "_rocm_sdk_core"
            bitcode_dir = rocm_core / "lib" / "llvm" / "amdgcn" / "bitcode"
            if bitcode_dir.is_dir():
                hip_env.setdefault("ROCM_PATH", str(rocm_core))
                cmd.append(f"--rocm-device-lib-path={bitcode_dir}")
        cmd.extend([str(tmp_src), "-o", str(tmp_hsaco)])
        proc = subprocess.run(cmd, capture_output=True, text=True, env=hip_env, timeout=300)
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
# 5. Native RDNA 4 Hardware FP8 Quantization, 1-Byte Tiled LDS Transpose, & Fused SwiGLU-FP8
# -----------------------------------------------------------------------------
_FP8_E4M3_DTYPE: torch.dtype = torch.float8_e4m3fn
_FP8_E5M2_DTYPE: torch.dtype = torch.float8_e5m2
_FP8_E4M3_MAX: float = float(torch.finfo(_FP8_E4M3_DTYPE).max)
_FP8_E5M2_MAX: float = float(torch.finfo(_FP8_E5M2_DTYPE).max)
_FP8_AMAX_PARTIALS: int = 256


def _can_use_hip_fp8_tensor(t: torch.Tensor) -> bool:
    return (
        t.device.type == "cuda"
        and t.dtype in (torch.bfloat16, torch.float32)
        and rocm_fused_ops_available()
    )


def _hip_fp8_quantize_row_impl(
    x: torch.Tensor,
    fp8_dtype: torch.dtype,
    fp8_max: float,
    kernel_prefix: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    xc = x.contiguous()
    n = int(xc.numel())
    if n == 0:
        return (
            torch.empty(xc.shape, device=xc.device, dtype=fp8_dtype),
            torch.tensor(1e-12 / fp8_max, device=xc.device, dtype=torch.float32),
        )
    if _can_use_hip_fp8_tensor(xc):
        suffix = "bf16" if xc.dtype == torch.bfloat16 else "f32"
        partials = torch.empty((_FP8_AMAX_PARTIALS,), device=xc.device, dtype=torch.int32)
        out = torch.empty(xc.shape, device=xc.device, dtype=fp8_dtype)
        scale = torch.empty((), device=xc.device, dtype=torch.float32)
        _launch_kernel(
            xc.device,
            f"fp8_amax_partials_{suffix}",
            (_FP8_AMAX_PARTIALS, 1, 1),
            (256, 1, 1),
            [ctypes.c_void_p(xc.data_ptr()), ctypes.c_void_p(partials.data_ptr()), ctypes.c_int64(n)],
        )
        elems_per_thread = 8 if xc.dtype == torch.bfloat16 else 4
        blocks = max(1, min(2048, (n + 256 * elems_per_thread - 1) // (256 * elems_per_thread)))
        _launch_kernel(
            xc.device,
            f"{kernel_prefix}_{suffix}",
            (blocks, 1, 1),
            (256, 1, 1),
            [
                ctypes.c_void_p(xc.data_ptr()),
                ctypes.c_void_p(partials.data_ptr()),
                ctypes.c_void_p(out.data_ptr()),
                ctypes.c_void_p(scale.data_ptr()),
                ctypes.c_int64(n),
                ctypes.c_int32(_FP8_AMAX_PARTIALS),
            ],
        )
        return out, scale
    amax = xc.detach().abs().amax().to(torch.float32).clamp(min=1e-12)
    scale = (amax / fp8_max).reshape(())
    inv_scale = (fp8_max / amax).reshape(())
    out = (xc.to(torch.float32) * inv_scale).clamp(-fp8_max, fp8_max).to(fp8_dtype)
    return out, scale


def _hip_fp8_quantize_e4m3_impl(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return _hip_fp8_quantize_row_impl(x, _FP8_E4M3_DTYPE, _FP8_E4M3_MAX, "fp8_quantize_e4m3")


def _hip_fp8_quantize_e5m2_impl(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return _hip_fp8_quantize_row_impl(x, _FP8_E5M2_DTYPE, _FP8_E5M2_MAX, "fp8_quantize_e5m2")


def _hip_fp8_quantize_e4m3_with_scale_impl(x: torch.Tensor, inv_scale: torch.Tensor) -> torch.Tensor:
    xc = x.contiguous()
    n = int(xc.numel())
    if n == 0:
        return torch.empty(xc.shape, device=xc.device, dtype=_FP8_E4M3_DTYPE)
    inv = inv_scale.to(device=xc.device, dtype=torch.float32).contiguous()
    if _can_use_hip_fp8_tensor(xc):
        suffix = "bf16" if xc.dtype == torch.bfloat16 else "f32"
        out = torch.empty(xc.shape, device=xc.device, dtype=_FP8_E4M3_DTYPE)
        elems_per_thread = 8 if xc.dtype == torch.bfloat16 else 4
        blocks = max(1, min(2048, (n + 256 * elems_per_thread - 1) // (256 * elems_per_thread)))
        _launch_kernel(
            xc.device,
            f"fp8_quantize_e4m3_with_scale_{suffix}",
            (blocks, 1, 1),
            (256, 1, 1),
            [
                ctypes.c_void_p(xc.data_ptr()),
                ctypes.c_void_p(inv.data_ptr()),
                ctypes.c_void_p(out.data_ptr()),
                ctypes.c_int64(n),
            ],
        )
        return out
    return (xc.to(torch.float32) * inv).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(_FP8_E4M3_DTYPE)


def _hip_fp8_quantize_e4m3_with_scale_dual_impl(
    x: torch.Tensor, inv_scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    xc = x.contiguous()
    M, K = int(xc.shape[0]), int(xc.shape[1])
    if M == 0 or K == 0:
        return (
            torch.empty((M, K), device=xc.device, dtype=_FP8_E4M3_DTYPE),
            torch.empty((K, M), device=xc.device, dtype=_FP8_E4M3_DTYPE),
        )
    inv = inv_scale.to(device=xc.device, dtype=torch.float32).contiguous()
    if _can_use_hip_fp8_tensor(xc):
        suffix = "bf16" if xc.dtype == torch.bfloat16 else "f32"
        out = torch.empty((M, K), device=xc.device, dtype=_FP8_E4M3_DTYPE)
        out_t = torch.empty((K, M), device=xc.device, dtype=_FP8_E4M3_DTYPE)
        gx = (K + 63) // 64
        gy = (M + 63) // 64
        _launch_kernel(
            xc.device,
            f"fp8_quantize_e4m3_with_scale_dual_{suffix}",
            (gx, gy, 1),
            (256, 1, 1),
            [
                ctypes.c_void_p(xc.data_ptr()),
                ctypes.c_void_p(inv.data_ptr()),
                ctypes.c_void_p(out.data_ptr()),
                ctypes.c_void_p(out_t.data_ptr()),
                ctypes.c_int32(M),
                ctypes.c_int32(K),
            ],
        )
        return out, out_t
    out = (xc.to(torch.float32) * inv).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(_FP8_E4M3_DTYPE)
    out_t = out.view(torch.uint8).t().contiguous().view(_FP8_E4M3_DTYPE)
    return out, out_t


def rocm_fp8_quantize_e4m3_with_scale_dual_into_(
    x: torch.Tensor,
    inv_scale: torch.Tensor,
    out: torch.Tensor,
    out_t: torch.Tensor,
) -> bool:
    """In-place RDNA 4 HIP dual FP8 e4m3 quantize + transpose into existing buffers (zero extra alloc/copy)."""
    xc = x.contiguous()
    M, K = int(xc.shape[0]), int(xc.shape[1])
    if M == 0 or K == 0:
        return True
    if not (
        _can_use_hip_fp8_tensor(xc)
        and out.is_contiguous()
        and out_t.is_contiguous()
        and out.device == xc.device
        and out_t.device == xc.device
        and tuple(out.shape) == (M, K)
        and tuple(out_t.shape) == (K, M)
        and out.dtype == _FP8_E4M3_DTYPE
        and out_t.dtype == _FP8_E4M3_DTYPE
    ):
        return False
    inv = inv_scale.to(device=xc.device, dtype=torch.float32).contiguous()
    suffix = "bf16" if xc.dtype == torch.bfloat16 else "f32"
    gx = (K + 63) // 64
    gy = (M + 63) // 64
    _launch_kernel(
        xc.device,
        f"fp8_quantize_e4m3_with_scale_dual_{suffix}",
        (gx, gy, 1),
        (256, 1, 1),
        [
            ctypes.c_void_p(xc.data_ptr()),
            ctypes.c_void_p(inv.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            ctypes.c_void_p(out_t.data_ptr()),
            ctypes.c_int32(M),
            ctypes.c_int32(K),
        ],
    )
    return True


def _hip_fp8_quantize_e4m3_dual_impl(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    xc = x.contiguous()
    M, K = int(xc.shape[0]), int(xc.shape[1])
    n = M * K
    if n == 0:
        return (
            torch.empty((M, K), device=xc.device, dtype=_FP8_E4M3_DTYPE),
            torch.empty((K, M), device=xc.device, dtype=_FP8_E4M3_DTYPE),
            torch.tensor(1e-12 / _FP8_E4M3_MAX, device=xc.device, dtype=torch.float32),
        )
    if _can_use_hip_fp8_tensor(xc):
        suffix = "bf16" if xc.dtype == torch.bfloat16 else "f32"
        partials = torch.empty((_FP8_AMAX_PARTIALS,), device=xc.device, dtype=torch.int32)
        out = torch.empty((M, K), device=xc.device, dtype=_FP8_E4M3_DTYPE)
        out_t = torch.empty((K, M), device=xc.device, dtype=_FP8_E4M3_DTYPE)
        scale = torch.empty((), device=xc.device, dtype=torch.float32)
        _launch_kernel(
            xc.device,
            f"fp8_amax_partials_{suffix}",
            (_FP8_AMAX_PARTIALS, 1, 1),
            (256, 1, 1),
            [ctypes.c_void_p(xc.data_ptr()), ctypes.c_void_p(partials.data_ptr()), ctypes.c_int64(n)],
        )
        gx = (K + 63) // 64
        gy = (M + 63) // 64
        _launch_kernel(
            xc.device,
            f"fp8_quantize_e4m3_dual_{suffix}",
            (gx, gy, 1),
            (256, 1, 1),
            [
                ctypes.c_void_p(xc.data_ptr()),
                ctypes.c_void_p(partials.data_ptr()),
                ctypes.c_void_p(out.data_ptr()),
                ctypes.c_void_p(out_t.data_ptr()),
                ctypes.c_void_p(scale.data_ptr()),
                ctypes.c_int32(M),
                ctypes.c_int32(K),
                ctypes.c_int32(_FP8_AMAX_PARTIALS),
            ],
        )
        return out, out_t, scale
    amax = xc.detach().abs().amax().to(torch.float32).clamp(min=1e-12)
    scale = (amax / _FP8_E4M3_MAX).reshape(())
    inv_scale = (_FP8_E4M3_MAX / amax).reshape(())
    out = (xc.to(torch.float32) * inv_scale).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(_FP8_E4M3_DTYPE)
    out_t = out.view(torch.uint8).t().contiguous().view(_FP8_E4M3_DTYPE)
    return out, out_t, scale


def _hip_fp8_quantize_e5m2_dual_impl(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    xc = x.contiguous()
    M, K = int(xc.shape[0]), int(xc.shape[1])
    n = M * K
    if n == 0:
        return (
            torch.empty((M, K), device=xc.device, dtype=_FP8_E5M2_DTYPE),
            torch.empty((K, M), device=xc.device, dtype=_FP8_E5M2_DTYPE),
            torch.tensor(1e-12 / _FP8_E5M2_MAX, device=xc.device, dtype=torch.float32),
        )
    if _can_use_hip_fp8_tensor(xc):
        suffix = "bf16" if xc.dtype == torch.bfloat16 else "f32"
        partials = torch.empty((_FP8_AMAX_PARTIALS,), device=xc.device, dtype=torch.int32)
        out = torch.empty((M, K), device=xc.device, dtype=_FP8_E5M2_DTYPE)
        out_t = torch.empty((K, M), device=xc.device, dtype=_FP8_E5M2_DTYPE)
        scale = torch.empty((), device=xc.device, dtype=torch.float32)
        _launch_kernel(
            xc.device,
            f"fp8_amax_partials_{suffix}",
            (_FP8_AMAX_PARTIALS, 1, 1),
            (256, 1, 1),
            [ctypes.c_void_p(xc.data_ptr()), ctypes.c_void_p(partials.data_ptr()), ctypes.c_int64(n)],
        )
        gx = (K + 63) // 64
        gy = (M + 63) // 64
        _launch_kernel(
            xc.device,
            f"fp8_quantize_e5m2_dual_{suffix}",
            (gx, gy, 1),
            (256, 1, 1),
            [
                ctypes.c_void_p(xc.data_ptr()),
                ctypes.c_void_p(partials.data_ptr()),
                ctypes.c_void_p(out.data_ptr()),
                ctypes.c_void_p(out_t.data_ptr()),
                ctypes.c_void_p(scale.data_ptr()),
                ctypes.c_int32(M),
                ctypes.c_int32(K),
                ctypes.c_int32(_FP8_AMAX_PARTIALS),
            ],
        )
        return out, out_t, scale
    amax = xc.detach().abs().amax().to(torch.float32).clamp(min=1e-12)
    scale = (amax / _FP8_E5M2_MAX).reshape(())
    inv_scale = (_FP8_E5M2_MAX / amax).reshape(())
    out = (xc.to(torch.float32) * inv_scale).clamp(-_FP8_E5M2_MAX, _FP8_E5M2_MAX).to(_FP8_E5M2_DTYPE)
    out_t = out.view(torch.uint8).t().contiguous().view(_FP8_E5M2_DTYPE)
    return out, out_t, scale


def _hip_fp8_transpose_u8_impl(x: torch.Tensor) -> torch.Tensor:
    xc = x.contiguous()
    M, K = int(xc.shape[0]), int(xc.shape[1])
    if M == 0 or K == 0:
        return torch.empty((K, M), device=xc.device, dtype=xc.dtype)
    if xc.device.type == "cuda" and xc.element_size() == 1 and rocm_fused_ops_available():
        dst = torch.empty((K, M), device=xc.device, dtype=xc.dtype)
        gx = (K + 63) // 64
        gy = (M + 63) // 64
        _launch_kernel(
            xc.device,
            "fp8_transpose_u8",
            (gx, gy, 1),
            (256, 1, 1),
            [
                ctypes.c_void_p(xc.data_ptr()),
                ctypes.c_void_p(dst.data_ptr()),
                ctypes.c_int32(M),
                ctypes.c_int32(K),
            ],
        )
        return dst
    return xc.view(torch.uint8).t().contiguous().view(xc.dtype)


def _hip_swiglu_fwd_fp8_e4m3_impl(gate_up: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    guc = gate_up.contiguous()
    M, two_I = int(guc.shape[0]), int(guc.shape[1])
    I = two_I // 2
    if M == 0 or I == 0:
        return (
            torch.empty((M, I), device=guc.device, dtype=_FP8_E4M3_DTYPE),
            torch.tensor(1e-12 / _FP8_E4M3_MAX, device=guc.device, dtype=torch.float32),
        )
    if guc.device.type == "cuda" and guc.dtype == torch.bfloat16 and rocm_fused_ops_available():
        partials = torch.empty((_FP8_AMAX_PARTIALS,), device=guc.device, dtype=torch.int32)
        out = torch.empty((M, I), device=guc.device, dtype=_FP8_E4M3_DTYPE)
        scale = torch.empty((), device=guc.device, dtype=torch.float32)
        _launch_kernel(
            guc.device,
            "swiglu_fwd_fp8_amax_bf16",
            (_FP8_AMAX_PARTIALS, 1, 1),
            (256, 1, 1),
            [
                ctypes.c_void_p(guc.data_ptr()),
                ctypes.c_void_p(partials.data_ptr()),
                ctypes.c_int32(M),
                ctypes.c_int32(I),
            ],
        )
        blocks = max(1, min(2048, M))
        _launch_kernel(
            guc.device,
            "swiglu_fwd_fp8_e4m3_bf16",
            (blocks, 1, 1),
            (256, 1, 1),
            [
                ctypes.c_void_p(guc.data_ptr()),
                ctypes.c_void_p(partials.data_ptr()),
                ctypes.c_void_p(out.data_ptr()),
                ctypes.c_void_p(scale.data_ptr()),
                ctypes.c_int32(M),
                ctypes.c_int32(I),
                ctypes.c_int32(_FP8_AMAX_PARTIALS),
            ],
        )
        return out, scale
    g, u = guc.float().chunk(2, dim=-1)
    y = F.silu(g) * u
    amax = y.abs().amax().clamp(min=1e-12)
    scale = (amax / _FP8_E4M3_MAX).reshape(())
    inv_scale = (_FP8_E4M3_MAX / amax).reshape(())
    return (y * inv_scale).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(_FP8_E4M3_DTYPE), scale


def _hip_swiglu_fwd_fp8_e4m3_t_impl(gate_up: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    guc = gate_up.contiguous()
    M, two_I = int(guc.shape[0]), int(guc.shape[1])
    I = two_I // 2
    if M == 0 or I == 0:
        return torch.empty((I, M), device=guc.device, dtype=_FP8_E4M3_DTYPE)
    sc = scale.to(device=guc.device, dtype=torch.float32).contiguous()
    if guc.device.type == "cuda" and guc.dtype == torch.bfloat16 and rocm_fused_ops_available():
        xtq = torch.empty((I, M), device=guc.device, dtype=_FP8_E4M3_DTYPE)
        gx = (I + 63) // 64
        gy = (M + 63) // 64
        _launch_kernel(
            guc.device,
            "swiglu_fwd_fp8_e4m3_t_bf16",
            (gx, gy, 1),
            (256, 1, 1),
            [
                ctypes.c_void_p(guc.data_ptr()),
                ctypes.c_void_p(sc.data_ptr()),
                ctypes.c_void_p(xtq.data_ptr()),
                ctypes.c_int32(M),
                ctypes.c_int32(I),
            ],
        )
        return xtq
    g, u = guc.float().chunk(2, dim=-1)
    y = F.silu(g) * u
    q = (y * (1.0 / sc)).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(_FP8_E4M3_DTYPE)
    return q.view(torch.uint8).t().contiguous().view(_FP8_E4M3_DTYPE)


def _hip_swiglu_bwd_fp8_e5m2_impl(
    d_swiglu: torch.Tensor, gate_up: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    dsc = d_swiglu.contiguous()
    guc = gate_up.contiguous()
    M, two_I = int(guc.shape[0]), int(guc.shape[1])
    I = two_I // 2
    if M == 0 or I == 0:
        return (
            torch.empty((M, two_I), device=guc.device, dtype=_FP8_E5M2_DTYPE),
            torch.tensor(1e-12 / _FP8_E5M2_MAX, device=guc.device, dtype=torch.float32),
        )
    if (
        guc.device.type == "cuda"
        and guc.dtype == torch.bfloat16
        and dsc.dtype == torch.bfloat16
        and rocm_fused_ops_available()
    ):
        partials = torch.empty((_FP8_AMAX_PARTIALS,), device=guc.device, dtype=torch.int32)
        dyq = torch.empty((M, two_I), device=guc.device, dtype=_FP8_E5M2_DTYPE)
        scale = torch.empty((), device=guc.device, dtype=torch.float32)
        _launch_kernel(
            guc.device,
            "swiglu_bwd_fp8_amax_bf16",
            (_FP8_AMAX_PARTIALS, 1, 1),
            (256, 1, 1),
            [
                ctypes.c_void_p(dsc.data_ptr()),
                ctypes.c_void_p(guc.data_ptr()),
                ctypes.c_void_p(partials.data_ptr()),
                ctypes.c_int32(M),
                ctypes.c_int32(I),
            ],
        )
        blocks = max(1, min(2048, M))
        _launch_kernel(
            guc.device,
            "swiglu_bwd_fp8_e5m2_bf16",
            (blocks, 1, 1),
            (256, 1, 1),
            [
                ctypes.c_void_p(dsc.data_ptr()),
                ctypes.c_void_p(guc.data_ptr()),
                ctypes.c_void_p(partials.data_ptr()),
                ctypes.c_void_p(dyq.data_ptr()),
                ctypes.c_void_p(scale.data_ptr()),
                ctypes.c_int32(M),
                ctypes.c_int32(I),
                ctypes.c_int32(_FP8_AMAX_PARTIALS),
            ],
        )
        return dyq, scale
    df = dsc.float()
    gf, uf = guc.float().chunk(2, dim=-1)
    s = torch.sigmoid(gf)
    dgate = df * uf * s * (1.0 + gf * (1.0 - s))
    dup = df * (gf * s)
    dgu = torch.cat((dgate, dup), dim=-1)
    amax = dgu.abs().amax().clamp(min=1e-12)
    scale = (amax / _FP8_E5M2_MAX).reshape(())
    inv_scale = (_FP8_E5M2_MAX / amax).reshape(())
    dyq = (dgu * inv_scale).clamp(-_FP8_E5M2_MAX, _FP8_E5M2_MAX).to(_FP8_E5M2_DTYPE)
    return dyq, scale


def _hip_swiglu_bwd_fp8_e5m2_dual_impl(
    d_swiglu: torch.Tensor, gate_up: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dsc = d_swiglu.contiguous()
    guc = gate_up.contiguous()
    M, two_I = int(guc.shape[0]), int(guc.shape[1])
    I = two_I // 2
    if M == 0 or I == 0:
        return (
            torch.empty((M, two_I), device=guc.device, dtype=_FP8_E5M2_DTYPE),
            torch.empty((two_I, M), device=guc.device, dtype=_FP8_E5M2_DTYPE),
            torch.tensor(1e-12 / _FP8_E5M2_MAX, device=guc.device, dtype=torch.float32),
        )
    if (
        guc.device.type == "cuda"
        and guc.dtype == torch.bfloat16
        and dsc.dtype == torch.bfloat16
        and rocm_fused_ops_available()
    ):
        partials = torch.empty((_FP8_AMAX_PARTIALS,), device=guc.device, dtype=torch.int32)
        dyq = torch.empty((M, two_I), device=guc.device, dtype=_FP8_E5M2_DTYPE)
        dytq = torch.empty((two_I, M), device=guc.device, dtype=_FP8_E5M2_DTYPE)
        scale = torch.empty((), device=guc.device, dtype=torch.float32)
        _launch_kernel(
            guc.device,
            "swiglu_bwd_fp8_amax_bf16",
            (_FP8_AMAX_PARTIALS, 1, 1),
            (256, 1, 1),
            [
                ctypes.c_void_p(dsc.data_ptr()),
                ctypes.c_void_p(guc.data_ptr()),
                ctypes.c_void_p(partials.data_ptr()),
                ctypes.c_int32(M),
                ctypes.c_int32(I),
            ],
        )
        gx = (I + 63) // 64
        gy = (M + 63) // 64
        _launch_kernel(
            guc.device,
            "swiglu_bwd_fp8_e5m2_dual_bf16",
            (gx, gy, 1),
            (256, 1, 1),
            [
                ctypes.c_void_p(dsc.data_ptr()),
                ctypes.c_void_p(guc.data_ptr()),
                ctypes.c_void_p(partials.data_ptr()),
                ctypes.c_void_p(dyq.data_ptr()),
                ctypes.c_void_p(dytq.data_ptr()),
                ctypes.c_void_p(scale.data_ptr()),
                ctypes.c_int32(M),
                ctypes.c_int32(I),
                ctypes.c_int32(_FP8_AMAX_PARTIALS),
            ],
        )
        return dyq, dytq, scale
    df = dsc.float()
    gf, uf = guc.float().chunk(2, dim=-1)
    s = torch.sigmoid(gf)
    dgate = df * uf * s * (1.0 + gf * (1.0 - s))
    dup = df * (gf * s)
    dgu = torch.cat((dgate, dup), dim=-1)
    amax = dgu.abs().amax().clamp(min=1e-12)
    scale = (amax / _FP8_E5M2_MAX).reshape(())
    inv_scale = (_FP8_E5M2_MAX / amax).reshape(())
    dyq = (dgu * inv_scale).clamp(-_FP8_E5M2_MAX, _FP8_E5M2_MAX).to(_FP8_E5M2_DTYPE)
    dytq = dyq.view(torch.uint8).t().contiguous().view(_FP8_E5M2_DTYPE)
    return dyq, dytq, scale


def _hip_swiglu_bwd_xtq_and_e5m2_dual_impl(
    d_swiglu: torch.Tensor, gate_up: torch.Tensor, scale_fwd: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dsc = d_swiglu.contiguous()
    guc = gate_up.contiguous()
    M, two_I = int(guc.shape[0]), int(guc.shape[1])
    I = two_I // 2
    if M == 0 or I == 0:
        return (
            torch.empty((I, M), device=guc.device, dtype=_FP8_E4M3_DTYPE),
            torch.empty((M, two_I), device=guc.device, dtype=_FP8_E5M2_DTYPE),
            torch.empty((two_I, M), device=guc.device, dtype=_FP8_E5M2_DTYPE),
            torch.tensor(1e-12 / _FP8_E5M2_MAX, device=guc.device, dtype=torch.float32),
        )
    sc = scale_fwd.to(device=guc.device, dtype=torch.float32).contiguous()
    if (
        guc.device.type == "cuda"
        and guc.dtype == torch.bfloat16
        and dsc.dtype == torch.bfloat16
        and rocm_fused_ops_available()
    ):
        gx = (I + 63) // 64
        gy = (M + 63) // 64
        n_partials = 64
        partials = torch.zeros((n_partials,), device=guc.device, dtype=torch.int32)
        xtq = torch.empty((I, M), device=guc.device, dtype=_FP8_E4M3_DTYPE)
        dyq = torch.empty((M, two_I), device=guc.device, dtype=_FP8_E5M2_DTYPE)
        dytq = torch.empty((two_I, M), device=guc.device, dtype=_FP8_E5M2_DTYPE)
        scale = torch.empty((), device=guc.device, dtype=torch.float32)
        _launch_kernel(
            guc.device,
            "swiglu_bwd_xtq_and_amax_bf16",
            (gx, gy, 1),
            (256, 1, 1),
            [
                ctypes.c_void_p(dsc.data_ptr()),
                ctypes.c_void_p(guc.data_ptr()),
                ctypes.c_void_p(sc.data_ptr()),
                ctypes.c_void_p(xtq.data_ptr()),
                ctypes.c_void_p(partials.data_ptr()),
                ctypes.c_int32(M),
                ctypes.c_int32(I),
            ],
        )
        _launch_kernel(
            guc.device,
            "swiglu_bwd_fp8_e5m2_dual_bf16",
            (gx, gy, 1),
            (256, 1, 1),
            [
                ctypes.c_void_p(dsc.data_ptr()),
                ctypes.c_void_p(guc.data_ptr()),
                ctypes.c_void_p(partials.data_ptr()),
                ctypes.c_void_p(dyq.data_ptr()),
                ctypes.c_void_p(dytq.data_ptr()),
                ctypes.c_void_p(scale.data_ptr()),
                ctypes.c_int32(M),
                ctypes.c_int32(I),
                ctypes.c_int32(n_partials),
            ],
        )
        return xtq, dyq, dytq, scale
    xtq = _hip_swiglu_fwd_fp8_e4m3_t_impl(guc, sc)
    dyq, dytq, scale = _hip_swiglu_bwd_fp8_e5m2_dual_impl(dsc, guc)
    return xtq, dyq, dytq, scale


if _HAS_CUSTOM_OP:
    if not hasattr(getattr(torch.ops, "orrery", None), "rocm_fp8_quantize_e4m3"):

        @torch.library.custom_op(
            "orrery::rocm_fp8_quantize_e4m3",
            mutates_args=(),
            schema="(Tensor x) -> (Tensor, Tensor)",
        )
        def _rocm_fp8_quantize_e4m3_op(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return _hip_fp8_quantize_e4m3_impl(x)

        @_rocm_fp8_quantize_e4m3_op.register_fake
        def _rocm_fp8_quantize_e4m3_fake(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return (
                torch.empty(x.shape, device=x.device, dtype=_FP8_E4M3_DTYPE),
                torch.empty((), device=x.device, dtype=torch.float32),
            )

    if not hasattr(getattr(torch.ops, "orrery", None), "rocm_fp8_quantize_e4m3_with_scale"):

        @torch.library.custom_op(
            "orrery::rocm_fp8_quantize_e4m3_with_scale",
            mutates_args=(),
            schema="(Tensor x, Tensor inv_scale) -> Tensor",
        )
        def _rocm_fp8_quantize_e4m3_with_scale_op(x: torch.Tensor, inv_scale: torch.Tensor) -> torch.Tensor:
            return _hip_fp8_quantize_e4m3_with_scale_impl(x, inv_scale)

        @_rocm_fp8_quantize_e4m3_with_scale_op.register_fake
        def _rocm_fp8_quantize_e4m3_with_scale_fake(x: torch.Tensor, inv_scale: torch.Tensor) -> torch.Tensor:
            return torch.empty(x.shape, device=x.device, dtype=_FP8_E4M3_DTYPE)

    if not hasattr(getattr(torch.ops, "orrery", None), "rocm_fp8_quantize_e4m3_with_scale_dual"):

        @torch.library.custom_op(
            "orrery::rocm_fp8_quantize_e4m3_with_scale_dual",
            mutates_args=(),
            schema="(Tensor x, Tensor inv_scale) -> (Tensor, Tensor)",
        )
        def _rocm_fp8_quantize_e4m3_with_scale_dual_op(
            x: torch.Tensor, inv_scale: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return _hip_fp8_quantize_e4m3_with_scale_dual_impl(x, inv_scale)

        @_rocm_fp8_quantize_e4m3_with_scale_dual_op.register_fake
        def _rocm_fp8_quantize_e4m3_with_scale_dual_fake(
            x: torch.Tensor, inv_scale: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return (
                torch.empty((x.shape[0], x.shape[1]), device=x.device, dtype=_FP8_E4M3_DTYPE),
                torch.empty((x.shape[1], x.shape[0]), device=x.device, dtype=_FP8_E4M3_DTYPE),
            )

    if not hasattr(getattr(torch.ops, "orrery", None), "rocm_fp8_quantize_e4m3_dual"):

        @torch.library.custom_op(
            "orrery::rocm_fp8_quantize_e4m3_dual",
            mutates_args=(),
            schema="(Tensor x) -> (Tensor, Tensor, Tensor)",
        )
        def _rocm_fp8_quantize_e4m3_dual_op(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return _hip_fp8_quantize_e4m3_dual_impl(x)

        @_rocm_fp8_quantize_e4m3_dual_op.register_fake
        def _rocm_fp8_quantize_e4m3_dual_fake(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return (
                torch.empty((x.shape[0], x.shape[1]), device=x.device, dtype=_FP8_E4M3_DTYPE),
                torch.empty((x.shape[1], x.shape[0]), device=x.device, dtype=_FP8_E4M3_DTYPE),
                torch.empty((), device=x.device, dtype=torch.float32),
            )

    if not hasattr(getattr(torch.ops, "orrery", None), "rocm_fp8_quantize_e5m2"):

        @torch.library.custom_op(
            "orrery::rocm_fp8_quantize_e5m2",
            mutates_args=(),
            schema="(Tensor x) -> (Tensor, Tensor)",
        )
        def _rocm_fp8_quantize_e5m2_op(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return _hip_fp8_quantize_e5m2_impl(x)

        @_rocm_fp8_quantize_e5m2_op.register_fake
        def _rocm_fp8_quantize_e5m2_fake(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return (
                torch.empty(x.shape, device=x.device, dtype=_FP8_E5M2_DTYPE),
                torch.empty((), device=x.device, dtype=torch.float32),
            )

    if not hasattr(getattr(torch.ops, "orrery", None), "rocm_fp8_quantize_e5m2_dual"):

        @torch.library.custom_op(
            "orrery::rocm_fp8_quantize_e5m2_dual",
            mutates_args=(),
            schema="(Tensor x) -> (Tensor, Tensor, Tensor)",
        )
        def _rocm_fp8_quantize_e5m2_dual_op(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return _hip_fp8_quantize_e5m2_dual_impl(x)

        @_rocm_fp8_quantize_e5m2_dual_op.register_fake
        def _rocm_fp8_quantize_e5m2_dual_fake(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return (
                torch.empty((x.shape[0], x.shape[1]), device=x.device, dtype=_FP8_E5M2_DTYPE),
                torch.empty((x.shape[1], x.shape[0]), device=x.device, dtype=_FP8_E5M2_DTYPE),
                torch.empty((), device=x.device, dtype=torch.float32),
            )

    if not hasattr(getattr(torch.ops, "orrery", None), "rocm_fp8_transpose_u8"):

        @torch.library.custom_op(
            "orrery::rocm_fp8_transpose_u8",
            mutates_args=(),
            schema="(Tensor x) -> Tensor",
        )
        def _rocm_fp8_transpose_u8_op(x: torch.Tensor) -> torch.Tensor:
            return _hip_fp8_transpose_u8_impl(x)

        @_rocm_fp8_transpose_u8_op.register_fake
        def _rocm_fp8_transpose_u8_fake(x: torch.Tensor) -> torch.Tensor:
            return torch.empty((x.shape[1], x.shape[0]), device=x.device, dtype=x.dtype)

    if not hasattr(getattr(torch.ops, "orrery", None), "rocm_swiglu_fwd_fp8_e4m3"):

        @torch.library.custom_op(
            "orrery::rocm_swiglu_fwd_fp8_e4m3",
            mutates_args=(),
            schema="(Tensor gate_up) -> (Tensor, Tensor)",
        )
        def _rocm_swiglu_fwd_fp8_e4m3_op(gate_up: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return _hip_swiglu_fwd_fp8_e4m3_impl(gate_up)

        @_rocm_swiglu_fwd_fp8_e4m3_op.register_fake
        def _rocm_swiglu_fwd_fp8_e4m3_fake(gate_up: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return (
                torch.empty((gate_up.shape[0], gate_up.shape[1] // 2), device=gate_up.device, dtype=_FP8_E4M3_DTYPE),
                torch.empty((), device=gate_up.device, dtype=torch.float32),
            )

    if not hasattr(getattr(torch.ops, "orrery", None), "rocm_swiglu_fwd_fp8_e4m3_t"):

        @torch.library.custom_op(
            "orrery::rocm_swiglu_fwd_fp8_e4m3_t",
            mutates_args=(),
            schema="(Tensor gate_up, Tensor scale) -> Tensor",
        )
        def _rocm_swiglu_fwd_fp8_e4m3_t_op(gate_up: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
            return _hip_swiglu_fwd_fp8_e4m3_t_impl(gate_up, scale)

        @_rocm_swiglu_fwd_fp8_e4m3_t_op.register_fake
        def _rocm_swiglu_fwd_fp8_e4m3_t_fake(gate_up: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
            return torch.empty(
                (gate_up.shape[1] // 2, gate_up.shape[0]), device=gate_up.device, dtype=_FP8_E4M3_DTYPE
            )

    if not hasattr(getattr(torch.ops, "orrery", None), "rocm_swiglu_bwd_fp8_e5m2"):

        @torch.library.custom_op(
            "orrery::rocm_swiglu_bwd_fp8_e5m2",
            mutates_args=(),
            schema="(Tensor d_swiglu, Tensor gate_up) -> (Tensor, Tensor)",
        )
        def _rocm_swiglu_bwd_fp8_e5m2_op(
            d_swiglu: torch.Tensor, gate_up: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return _hip_swiglu_bwd_fp8_e5m2_impl(d_swiglu, gate_up)

        @_rocm_swiglu_bwd_fp8_e5m2_op.register_fake
        def _rocm_swiglu_bwd_fp8_e5m2_fake(
            d_swiglu: torch.Tensor, gate_up: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return (
                torch.empty((gate_up.shape[0], gate_up.shape[1]), device=gate_up.device, dtype=_FP8_E5M2_DTYPE),
                torch.empty((), device=gate_up.device, dtype=torch.float32),
            )

    if not hasattr(getattr(torch.ops, "orrery", None), "rocm_swiglu_bwd_fp8_e5m2_dual"):

        @torch.library.custom_op(
            "orrery::rocm_swiglu_bwd_fp8_e5m2_dual",
            mutates_args=(),
            schema="(Tensor d_swiglu, Tensor gate_up) -> (Tensor, Tensor, Tensor)",
        )
        def _rocm_swiglu_bwd_fp8_e5m2_dual_op(
            d_swiglu: torch.Tensor, gate_up: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return _hip_swiglu_bwd_fp8_e5m2_dual_impl(d_swiglu, gate_up)

        @_rocm_swiglu_bwd_fp8_e5m2_dual_op.register_fake
        def _rocm_swiglu_bwd_fp8_e5m2_dual_fake(
            d_swiglu: torch.Tensor, gate_up: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return (
                torch.empty((gate_up.shape[0], gate_up.shape[1]), device=gate_up.device, dtype=_FP8_E5M2_DTYPE),
                torch.empty((gate_up.shape[1], gate_up.shape[0]), device=gate_up.device, dtype=_FP8_E5M2_DTYPE),
                torch.empty((), device=gate_up.device, dtype=torch.float32),
            )

    if not hasattr(getattr(torch.ops, "orrery", None), "rocm_swiglu_bwd_xtq_and_e5m2_dual"):

        @torch.library.custom_op(
            "orrery::rocm_swiglu_bwd_xtq_and_e5m2_dual",
            mutates_args=(),
            schema="(Tensor d_swiglu, Tensor gate_up, Tensor scale_fwd) -> (Tensor, Tensor, Tensor, Tensor)",
        )
        def _rocm_swiglu_bwd_xtq_and_e5m2_dual_op(
            d_swiglu: torch.Tensor, gate_up: torch.Tensor, scale_fwd: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            return _hip_swiglu_bwd_xtq_and_e5m2_dual_impl(d_swiglu, gate_up, scale_fwd)

        @_rocm_swiglu_bwd_xtq_and_e5m2_dual_op.register_fake
        def _rocm_swiglu_bwd_xtq_and_e5m2_dual_fake(
            d_swiglu: torch.Tensor, gate_up: torch.Tensor, scale_fwd: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            return (
                torch.empty((gate_up.shape[1] // 2, gate_up.shape[0]), device=gate_up.device, dtype=_FP8_E4M3_DTYPE),
                torch.empty((gate_up.shape[0], gate_up.shape[1]), device=gate_up.device, dtype=_FP8_E5M2_DTYPE),
                torch.empty((gate_up.shape[1], gate_up.shape[0]), device=gate_up.device, dtype=_FP8_E5M2_DTYPE),
                torch.empty((), device=gate_up.device, dtype=torch.float32),
            )


def rocm_fp8_quantize_e4m3(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if _HAS_CUSTOM_OP:
        return torch.ops.orrery.rocm_fp8_quantize_e4m3(x)
    return _hip_fp8_quantize_e4m3_impl(x)


def rocm_fp8_quantize_e4m3_with_scale(x: torch.Tensor, inv_scale: torch.Tensor) -> torch.Tensor:
    if _HAS_CUSTOM_OP:
        return torch.ops.orrery.rocm_fp8_quantize_e4m3_with_scale(x, inv_scale)
    return _hip_fp8_quantize_e4m3_with_scale_impl(x, inv_scale)


def rocm_fp8_quantize_e4m3_with_scale_dual(
    x: torch.Tensor, inv_scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    if _HAS_CUSTOM_OP:
        return torch.ops.orrery.rocm_fp8_quantize_e4m3_with_scale_dual(x, inv_scale)
    return _hip_fp8_quantize_e4m3_with_scale_dual_impl(x, inv_scale)


def rocm_fp8_quantize_e5m2(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if _HAS_CUSTOM_OP:
        return torch.ops.orrery.rocm_fp8_quantize_e5m2(x)
    return _hip_fp8_quantize_e5m2_impl(x)


def rocm_fp8_quantize_e5m2_dual(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if _HAS_CUSTOM_OP:
        return torch.ops.orrery.rocm_fp8_quantize_e5m2_dual(x)
    return _hip_fp8_quantize_e5m2_dual_impl(x)


def rocm_fp8_transpose_u8(x: torch.Tensor) -> torch.Tensor:
    if _HAS_CUSTOM_OP:
        return torch.ops.orrery.rocm_fp8_transpose_u8(x)
    return _hip_fp8_transpose_u8_impl(x)


def rocm_swiglu_fwd_fp8_e4m3(gate_up: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if _HAS_CUSTOM_OP:
        return torch.ops.orrery.rocm_swiglu_fwd_fp8_e4m3(gate_up)
    return _hip_swiglu_fwd_fp8_e4m3_impl(gate_up)


def rocm_swiglu_fwd_fp8_e4m3_t(gate_up: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    if _HAS_CUSTOM_OP:
        return torch.ops.orrery.rocm_swiglu_fwd_fp8_e4m3_t(gate_up, scale)
    return _hip_swiglu_fwd_fp8_e4m3_t_impl(gate_up, scale)


def rocm_swiglu_bwd_fp8_e5m2(
    d_swiglu: torch.Tensor, gate_up: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    if _HAS_CUSTOM_OP:
        return torch.ops.orrery.rocm_swiglu_bwd_fp8_e5m2(d_swiglu, gate_up)
    return _hip_swiglu_bwd_fp8_e5m2_impl(d_swiglu, gate_up)


def rocm_swiglu_bwd_fp8_e5m2_dual(
    d_swiglu: torch.Tensor, gate_up: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if _HAS_CUSTOM_OP:
        return torch.ops.orrery.rocm_swiglu_bwd_fp8_e5m2_dual(d_swiglu, gate_up)
    return _hip_swiglu_bwd_fp8_e5m2_dual_impl(d_swiglu, gate_up)


def rocm_swiglu_bwd_xtq_and_e5m2_dual(
    d_swiglu: torch.Tensor, gate_up: torch.Tensor, scale_fwd: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if _HAS_CUSTOM_OP:
        return torch.ops.orrery.rocm_swiglu_bwd_xtq_and_e5m2_dual(d_swiglu, gate_up, scale_fwd)
    return _hip_swiglu_bwd_xtq_and_e5m2_dual_impl(d_swiglu, gate_up, scale_fwd)


# -----------------------------------------------------------------------------
# 6. Wave32-per-Head Fused QK-RMSNorm + RoPE + Packed Varlen QKV (D == 128, BF16)
# -----------------------------------------------------------------------------
def _hip_qknorm_rope_qkv_packed_fwd_impl(
    qkv: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    qkvc = qkv.contiguous()
    qwf = qw.float().contiguous()
    kwf = kw.float().contiguous()
    cosf = cos.float().contiguous()
    sinf = sin.float().contiguous()
    B, T, total_dim = int(qkvc.shape[0]), int(qkvc.shape[1]), int(qkvc.shape[2])
    H_q = int(num_heads)
    H_kv = int(num_kv_heads)
    H_tot = H_q + 2 * H_kv
    D = total_dim // H_tot
    N_tok = B * T
    B_cos = int(cosf.shape[0])

    if (
        qkvc.device.type == "cuda"
        and qkvc.dtype == torch.bfloat16
        and D == 128
        and rocm_fused_ops_available()
        and int(torch.cuda.get_device_properties(qkvc.device).warp_size) == 32
    ):
        q_out = torch.empty((N_tok, H_q, D), device=qkvc.device, dtype=torch.bfloat16)
        k_out = torch.empty((N_tok, H_kv, D), device=qkvc.device, dtype=torch.bfloat16)
        v_out = torch.empty((N_tok, H_kv, D), device=qkvc.device, dtype=torch.bfloat16)
        rstd_q = torch.empty((N_tok, H_q), device=qkvc.device, dtype=torch.float32)
        rstd_k = torch.empty((N_tok, H_kv), device=qkvc.device, dtype=torch.float32)
        if N_tok > 0:
            total_waves = N_tok * H_tot
            blocks = (total_waves + 7) // 8
            _launch_kernel(
                qkvc.device,
                "qknorm_rope_qkv_packed_fwd_bf16_d128",
                (blocks, 1, 1),
                (256, 1, 1),
                [
                    ctypes.c_void_p(qkvc.data_ptr()),
                    ctypes.c_void_p(qwf.data_ptr()),
                    ctypes.c_void_p(kwf.data_ptr()),
                    ctypes.c_void_p(cosf.data_ptr()),
                    ctypes.c_void_p(sinf.data_ptr()),
                    ctypes.c_void_p(q_out.data_ptr()),
                    ctypes.c_void_p(k_out.data_ptr()),
                    ctypes.c_void_p(v_out.data_ptr()),
                    ctypes.c_void_p(rstd_q.data_ptr()),
                    ctypes.c_void_p(rstd_k.data_ptr()),
                    ctypes.c_int32(N_tok),
                    ctypes.c_int32(T),
                    ctypes.c_int32(H_q),
                    ctypes.c_int32(H_kv),
                    ctypes.c_int32(B_cos),
                    ctypes.c_float(float(eps)),
                ],
            )
        return q_out, k_out, v_out, rstd_q, rstd_k

    # Reference fallback (CPU or non-D128/non-Wave32)
    q_dim = H_q * D
    kv_dim = H_kv * D
    q_f, k_f, v_f = qkvc.split((q_dim, kv_dim, kv_dim), dim=-1)
    q_4d = q_f.view(B, T, H_q, D).transpose(1, 2)
    k_4d = k_f.view(B, T, H_kv, D).transpose(1, 2)
    rstd_q = torch.rsqrt(q_4d.float().pow(2).mean(dim=-1) + float(eps)).transpose(1, 2).reshape(N_tok, H_q).contiguous()
    rstd_k = torch.rsqrt(k_4d.float().pow(2).mean(dim=-1) + float(eps)).transpose(1, 2).reshape(N_tok, H_kv).contiguous()
    q_r, k_r = _qknorm_rope_ref(q_4d, k_4d, qwf, kwf, cosf, sinf, float(eps))
    q_out = q_r.transpose(1, 2).to(dtype=qkvc.dtype, memory_format=torch.contiguous_format).reshape(N_tok, H_q, D)
    k_out = k_r.transpose(1, 2).to(dtype=qkvc.dtype, memory_format=torch.contiguous_format).reshape(N_tok, H_kv, D)
    v_out = v_f.contiguous().reshape(N_tok, H_kv, D)
    return q_out, k_out, v_out, rstd_q, rstd_k


def _hip_qknorm_rope_qkv_packed_bwd_impl(
    dq_out: Optional[torch.Tensor],
    dk_out: Optional[torch.Tensor],
    dv_out: Optional[torch.Tensor],
    qkv: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rstd_q: torch.Tensor,
    rstd_k: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    need_dqw: bool = True,
    need_dkw: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    qkvc = qkv.contiguous()
    qwf = qw.float().contiguous()
    kwf = kw.float().contiguous()
    cosf = cos.float().contiguous()
    sinf = sin.float().contiguous()
    rq = rstd_q.float().contiguous()
    rk = rstd_k.float().contiguous()
    B, T, total_dim = int(qkvc.shape[0]), int(qkvc.shape[1]), int(qkvc.shape[2])
    H_q = int(num_heads)
    H_kv = int(num_kv_heads)
    H_tot = H_q + 2 * H_kv
    D = total_dim // H_tot
    N_tok = B * T
    B_cos = int(cosf.shape[0])

    dq_c = (
        dq_out.to(qkvc.dtype).contiguous()
        if dq_out is not None
        else torch.zeros((N_tok, H_q, D), device=qkvc.device, dtype=qkvc.dtype)
    )
    dk_c = (
        dk_out.to(qkvc.dtype).contiguous()
        if dk_out is not None
        else torch.zeros((N_tok, H_kv, D), device=qkvc.device, dtype=qkvc.dtype)
    )
    dv_c = (
        dv_out.to(qkvc.dtype).contiguous()
        if dv_out is not None
        else torch.zeros((N_tok, H_kv, D), device=qkvc.device, dtype=qkvc.dtype)
    )

    if (
        qkvc.device.type == "cuda"
        and qkvc.dtype == torch.bfloat16
        and D == 128
        and rocm_fused_ops_available()
        and int(torch.cuda.get_device_properties(qkvc.device).warp_size) == 32
    ):
        dqkv = torch.empty_like(qkvc)
        dqw = (
            torch.zeros((D,), device=qkvc.device, dtype=torch.float32)
            if need_dqw
            else torch.empty((0,), device=qkvc.device, dtype=torch.float32)
        )
        dkw = (
            torch.zeros((D,), device=qkvc.device, dtype=torch.float32)
            if need_dkw
            else torch.empty((0,), device=qkvc.device, dtype=torch.float32)
        )
        if N_tok > 0:
            n_chunks = (N_tok + 15) // 16
            total_waves = n_chunks * H_tot
            blocks = (total_waves + 7) // 8
            _launch_kernel(
                qkvc.device,
                "qknorm_rope_qkv_packed_bwd_bf16_d128",
                (blocks, 1, 1),
                (256, 1, 1),
                [
                    ctypes.c_void_p(dq_c.data_ptr()),
                    ctypes.c_void_p(dk_c.data_ptr()),
                    ctypes.c_void_p(dv_c.data_ptr()),
                    ctypes.c_void_p(qkvc.data_ptr()),
                    ctypes.c_void_p(qwf.data_ptr()),
                    ctypes.c_void_p(kwf.data_ptr()),
                    ctypes.c_void_p(cosf.data_ptr()),
                    ctypes.c_void_p(sinf.data_ptr()),
                    ctypes.c_void_p(rq.data_ptr()),
                    ctypes.c_void_p(rk.data_ptr()),
                    ctypes.c_void_p(dqkv.data_ptr()),
                    ctypes.c_void_p(dqw.data_ptr() if need_dqw else 0),
                    ctypes.c_void_p(dkw.data_ptr() if need_dkw else 0),
                    ctypes.c_int32(N_tok),
                    ctypes.c_int32(T),
                    ctypes.c_int32(H_q),
                    ctypes.c_int32(H_kv),
                    ctypes.c_int32(B_cos),
                ],
            )
        return dqkv, dqw, dkw

    # Reference fallback
    q_dim = H_q * D
    kv_dim = H_kv * D
    q_f, k_f, _ = qkvc.split((q_dim, kv_dim, kv_dim), dim=-1)
    q_4d = q_f.view(B, T, H_q, D).transpose(1, 2)
    k_4d = k_f.view(B, T, H_kv, D).transpose(1, 2)
    dq_4d = dq_c.view(B, T, H_q, D).transpose(1, 2)
    dk_4d = dk_c.view(B, T, H_kv, D).transpose(1, 2)
    rq_4d = rq.view(B, T, H_q).transpose(1, 2)
    rk_4d = rk.view(B, T, H_kv).transpose(1, 2)
    half = D // 2
    c_u = cosf.unsqueeze(1)
    s_u = sinf.unsqueeze(1)

    def _bwd_one(dout, x, w, rstd, need_dw: bool):
        g = dout.float()
        g1, g2 = g[..., :half], g[..., half:]
        c1, c2 = c_u[..., :half], c_u[..., half:]
        s1, s2 = s_u[..., :half], s_u[..., half:]
        dy = torch.cat((g1 * c1 + g2 * s2, -g1 * s1 + g2 * c2), dim=-1)
        inv_r = rstd.unsqueeze(-1)
        y_hat = x.float() * inv_r
        dy_w = dy * w
        mean_dot = (dy_w * y_hat).mean(dim=-1, keepdim=True)
        dx = (inv_r * (dy_w - y_hat * mean_dot)).to(qkvc.dtype)
        dw = (
            (dy * y_hat).sum(dim=(0, 1, 2))
            if need_dw
            else torch.empty((0,), device=qkvc.device, dtype=torch.float32)
        )
        return dx, dw

    dq_in, dqw = _bwd_one(dq_4d, q_4d, qwf, rq_4d, bool(need_dqw))
    dk_in, dkw = _bwd_one(dk_4d, k_4d, kwf, rk_4d, bool(need_dkw))
    dqkv = torch.cat(
        (
            dq_in.transpose(1, 2).reshape(B, T, q_dim),
            dk_in.transpose(1, 2).reshape(B, T, kv_dim),
            dv_c.view(B, T, kv_dim),
        ),
        dim=-1,
    )
    return dqkv, dqw, dkw


if _HAS_CUSTOM_OP:
    if not hasattr(getattr(torch.ops, "orrery", None), "rocm_qknorm_rope_qkv_packed_bwd"):

        @torch.library.custom_op(
            "orrery::rocm_qknorm_rope_qkv_packed_bwd",
            mutates_args=(),
            schema=(
                "(Tensor? dq_out, Tensor? dk_out, Tensor? dv_out, Tensor qkv, Tensor qw, Tensor kw, "
                "Tensor cos, Tensor sin, Tensor rstd_q, Tensor rstd_k, int num_heads, int num_kv_heads, "
                "bool need_dqw=True, bool need_dkw=True) "
                "-> (Tensor, Tensor, Tensor)"
            ),
        )
        def _rocm_qknorm_rope_qkv_packed_bwd_op(
            dq_out: Optional[torch.Tensor],
            dk_out: Optional[torch.Tensor],
            dv_out: Optional[torch.Tensor],
            qkv: torch.Tensor,
            qw: torch.Tensor,
            kw: torch.Tensor,
            cos: torch.Tensor,
            sin: torch.Tensor,
            rstd_q: torch.Tensor,
            rstd_k: torch.Tensor,
            num_heads: int,
            num_kv_heads: int,
            need_dqw: bool = True,
            need_dkw: bool = True,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return _hip_qknorm_rope_qkv_packed_bwd_impl(
                dq_out,
                dk_out,
                dv_out,
                qkv,
                qw,
                kw,
                cos,
                sin,
                rstd_q,
                rstd_k,
                num_heads,
                num_kv_heads,
                need_dqw,
                need_dkw,
            )

        @_rocm_qknorm_rope_qkv_packed_bwd_op.register_fake
        def _rocm_qknorm_rope_qkv_packed_bwd_fake(
            dq_out: Optional[torch.Tensor],
            dk_out: Optional[torch.Tensor],
            dv_out: Optional[torch.Tensor],
            qkv: torch.Tensor,
            qw: torch.Tensor,
            kw: torch.Tensor,
            cos: torch.Tensor,
            sin: torch.Tensor,
            rstd_q: torch.Tensor,
            rstd_k: torch.Tensor,
            num_heads: int,
            num_kv_heads: int,
            need_dqw: bool = True,
            need_dkw: bool = True,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            D = qkv.shape[-1] // (int(num_heads) + 2 * int(num_kv_heads))
            return (
                torch.empty_like(qkv, memory_format=torch.contiguous_format),
                torch.empty((D,) if need_dqw else (0,), device=qkv.device, dtype=torch.float32),
                torch.empty((D,) if need_dkw else (0,), device=qkv.device, dtype=torch.float32),
            )

    if not hasattr(getattr(torch.ops, "orrery", None), "rocm_qknorm_rope_qkv_packed_fwd"):

        @torch.library.custom_op(
            "orrery::rocm_qknorm_rope_qkv_packed_fwd",
            mutates_args=(),
            schema=(
                "(Tensor qkv, Tensor qw, Tensor kw, Tensor cos, Tensor sin, int num_heads, int num_kv_heads, float eps) "
                "-> (Tensor, Tensor, Tensor, Tensor, Tensor)"
            ),
        )
        def _rocm_qknorm_rope_qkv_packed_fwd_op(
            qkv: torch.Tensor,
            qw: torch.Tensor,
            kw: torch.Tensor,
            cos: torch.Tensor,
            sin: torch.Tensor,
            num_heads: int,
            num_kv_heads: int,
            eps: float,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            return _hip_qknorm_rope_qkv_packed_fwd_impl(qkv, qw, kw, cos, sin, num_heads, num_kv_heads, eps)

        @_rocm_qknorm_rope_qkv_packed_fwd_op.register_fake
        def _rocm_qknorm_rope_qkv_packed_fwd_fake(
            qkv: torch.Tensor,
            qw: torch.Tensor,
            kw: torch.Tensor,
            cos: torch.Tensor,
            sin: torch.Tensor,
            num_heads: int,
            num_kv_heads: int,
            eps: float,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            B, T, total_dim = qkv.shape
            H_q = int(num_heads)
            H_kv = int(num_kv_heads)
            D = total_dim // (H_q + 2 * H_kv)
            N_tok = B * T
            return (
                torch.empty((N_tok, H_q, D), device=qkv.device, dtype=qkv.dtype),
                torch.empty((N_tok, H_kv, D), device=qkv.device, dtype=qkv.dtype),
                torch.empty((N_tok, H_kv, D), device=qkv.device, dtype=qkv.dtype),
                torch.empty((N_tok, H_q), device=qkv.device, dtype=torch.float32),
                torch.empty((N_tok, H_kv), device=qkv.device, dtype=torch.float32),
            )

        def _rocm_qknorm_rope_qkv_packed_setup_context(ctx, inputs, output):
            qkv, qw, kw, cos, sin, num_heads, num_kv_heads, _eps = inputs
            _q, _k, _v, rstd_q, rstd_k = output
            ctx.save_for_backward(qkv, qw, kw, cos, sin, rstd_q, rstd_k)
            ctx.num_heads = int(num_heads)
            ctx.num_kv_heads = int(num_kv_heads)
            ctx.qw_dtype = qw.dtype
            ctx.kw_dtype = kw.dtype

        def _rocm_qknorm_rope_qkv_packed_autograd_bwd(ctx, dq_out, dk_out, dv_out, _drq, _drk):
            qkv, qw, kw, cos, sin, rstd_q, rstd_k = ctx.saved_tensors
            need_dqw = bool(ctx.needs_input_grad[1])
            need_dkw = bool(ctx.needs_input_grad[2])
            dqkv, dqw_f, dkw_f = torch.ops.orrery.rocm_qknorm_rope_qkv_packed_bwd(
                dq_out,
                dk_out,
                dv_out,
                qkv,
                qw,
                kw,
                cos,
                sin,
                rstd_q,
                rstd_k,
                ctx.num_heads,
                ctx.num_kv_heads,
                need_dqw,
                need_dkw,
            )
            return (
                dqkv if ctx.needs_input_grad[0] else None,
                dqw_f.to(ctx.qw_dtype) if need_dqw else None,
                dkw_f.to(ctx.kw_dtype) if need_dkw else None,
                None,
                None,
                None,
                None,
                None,
            )

        _rocm_qknorm_rope_qkv_packed_fwd_op.register_autograd(
            _rocm_qknorm_rope_qkv_packed_autograd_bwd,
            setup_context=_rocm_qknorm_rope_qkv_packed_setup_context,
        )


def rocm_qknorm_rope_qkv_packed(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused QK-RMSNorm + RoPE + packed varlen ``(q, k, v)`` projection split for ``[B, T, (H_q+2*H_kv)*D]``."""
    if _HAS_CUSTOM_OP:
        q_p, k_p, v_p, _, _ = torch.ops.orrery.rocm_qknorm_rope_qkv_packed_fwd(
            qkv, q_weight, k_weight, cos, sin, int(num_heads), int(num_kv_heads), float(eps)
        )
        return q_p, k_p, v_p
    q_p, k_p, v_p, _, _ = _hip_qknorm_rope_qkv_packed_fwd_impl(
        qkv, q_weight, k_weight, cos, sin, int(num_heads), int(num_kv_heads), float(eps)
    )
    return q_p, k_p, v_p


# -----------------------------------------------------------------------------
# 7. Fused SR-BF16 Muon Weight Update (Philox4x32-7 in registers, zero temp allocs)
# -----------------------------------------------------------------------------
@torch.no_grad()
def rocm_sr_bf16_muon_update_(
    p: torch.Tensor,
    orth: torch.Tensor,
    *,
    lr_wd: float,
    neg_lr_scale: float,
    cautious_wd: bool,
    generator: torch.Generator | None = None,
) -> bool:
    """In-place fused FP32 weight-decay + step + unbiased SR-BF16 writeback on ROCm.

    Returns ``True`` if executed via the fused HIP kernel, else ``False`` so caller falls back to eager ``store_state_``.
    """
    if (
        p.device.type != "cuda"
        or p.dtype != torch.bfloat16
        or not p.is_contiguous()
        or orth.dtype not in (torch.float32, torch.bfloat16)
        or not rocm_fused_ops_available()
    ):
        return False
    n = int(p.numel())
    if n == 0:
        return True
    upd = orth.contiguous()
    if int(upd.numel()) != n:
        return False
    seed_t = torch.randint(0, 0x7FFFFFFF, (2,), dtype=torch.int32, device=p.device, generator=generator)
    suffix = "f32" if upd.dtype == torch.float32 else "bf16"
    blocks = max(1, min(2048, (n + 256 * 8 - 1) // (256 * 8)))
    _launch_kernel(
        p.device,
        f"fused_sr_bf16_muon_update_{suffix}",
        (blocks, 1, 1),
        (256, 1, 1),
        [
            ctypes.c_void_p(p.data_ptr()),
            ctypes.c_void_p(upd.data_ptr()),
            ctypes.c_void_p(seed_t.data_ptr()),
            ctypes.c_float(float(lr_wd)),
            ctypes.c_float(float(neg_lr_scale)),
            ctypes.c_int32(1 if cautious_wd else 0),
            ctypes.c_int64(n),
        ],
    )
    return True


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
        return torch.empty(weight.shape, device=weight.device, dtype=mm_dtype), None
    grad_w_acc = torch.zeros(weight.shape, device=weight.device, dtype=torch.float32)
    dw_buf = torch.empty(weight.shape, device=weight.device, dtype=mm_dtype)
    return grad_w_acc, dw_buf


def _accum_dw_chunk(
    grad_w_acc: torch.Tensor,
    dw_buf: torch.Tensor | None,
    dlogits: torch.Tensor,
    h_mm: torch.Tensor,
    *,
    first_chunk: bool = False,
) -> None:
    if first_chunk and grad_w_acc.dtype == dlogits.dtype:
        torch.mm(dlogits.transpose(0, 1), h_mm, out=grad_w_acc)
    elif dw_buf is None:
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
                    _accum_dw_chunk(grad_w_acc, dw_buf, dlogits, h_run, first_chunk=(start == 0))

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
                _accum_dw_chunk(grad_w_acc, dw_buf, dlogits, h_mm, first_chunk=(start == 0))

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
                torch.cuda.init()
                if hasattr(tunable, "enable"):
                    tunable.enable(True)
                if hasattr(tunable, "tuning_enable"):
                    tunable.tuning_enable(bool(tuning))
                if hasattr(tunable, "set_max_tuning_duration"):
                    tunable.set_max_tuning_duration(max(1, int(max_tuning_ms)))
                resolved_file: Path | None = None
                if tunableop_file is not None:
                    p_req = Path(tunableop_file)
                    if p_req.is_file():
                        resolved_file = p_req
                    else:
                        alt = p_req.with_name(f"{p_req.stem}0{p_req.suffix}")
                        if alt.is_file():
                            resolved_file = alt
                    read_target = resolved_file
                    if (
                        resolved_file is not None
                        and not tuning
                        and os.environ.get("ORRERY_ALLOW_ROCM_MIXED_FP8_TUNABLEOP") != "1"
                    ):
                        # PyTorch 2.14.0+rocm10.1.0 ScaledGemmTunableOp swaps A/B dtypes on mixed e5m2 x e4m3fn
                        # entries (silent ~80% numerical corruption -> step-1 NaN). Filter them defensively.
                        try:
                            raw_lines = resolved_file.read_text(encoding="utf-8").splitlines()
                            filtered_lines = [
                                ln
                                for ln in raw_lines
                                if not (
                                    ln.startswith("ScaledGemmTunableOp_Float8_e5m2_Float8_e4m3fn_")
                                    or ln.startswith("ScaledGemmTunableOp_Float8_e4m3fn_Float8_e5m2_")
                                )
                            ]
                            dropped = len(raw_lines) - len(filtered_lines)
                            if dropped > 0:
                                _LOGGER.warning(
                                    "Filtered %d mixed-FP8 ScaledGemmTunableOp row(s) from %s "
                                    "(ROCm PyTorch ScaledGemmTunableOp swaps A/B dtypes on mixed e5m2/e4m3fn; "
                                    "set ORRERY_ALLOW_ROCM_MIXED_FP8_TUNABLEOP=1 to override).",
                                    dropped,
                                    resolved_file,
                                )
                                tmp_san = get_hip_cache_dir() / f"tunableop_sanitized_{os.getpid()}.csv"
                                tmp_san.parent.mkdir(parents=True, exist_ok=True)
                                tmp_san.write_text("\n".join(filtered_lines) + "\n", encoding="utf-8")
                                read_target = tmp_san
                        except OSError:
                            read_target = resolved_file
                    if hasattr(tunable, "set_filename"):
                        try:
                            tunable.set_filename(str(p_req), insert_device_ordinal=False)
                        except TypeError:
                            tunable.set_filename(str(p_req))
                    if read_target is not None and hasattr(tunable, "read_file"):
                        tunable.read_file(str(read_target))
                if hasattr(tunable, "get_results"):
                    loaded_n = len(tunable.get_results())
                    updates["TUNABLEOP_LOADED_ENTRIES"] = str(loaded_n)
                    if resolved_file is not None and not tuning and loaded_n == 0:
                        _LOGGER.warning(
                            "ROCm TunableOp read_file(%s) loaded 0 entries (check Validator headers/arch).",
                            resolved_file,
                        )
            except Exception as exc:
                _LOGGER.warning("Could not apply live torch.cuda.tunable settings: %s", exc)
    return updates
