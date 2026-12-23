"""Native HIP C++ kernels for Orrery-Zero fused chunkwise-WY GatedDeltaNet on AMD ROCm GPUs.

Implements the 4 exact HIP ops dispatched by `orrery/fused_deltanet.py` when running
on PyTorch ROCm (`torch.version.hip is not None`):
  - `wy_solve_fwd_hip(M, rhs_wu) -> solved_wu`
  - `inter_chunk_scan_fwd_hip(W, U0, K_end, gamma_end, S0) -> (S_all, U_all, S_final)`
  - `inter_chunk_scan_bwd_hip(W, K_end, gamma_end, S_all, dS_from_O, dU_from_O, dS_final) -> (dU, dS_next_all, dgamma_end, dS0)`
  - `wy_solve_bwd_hip(M, dSolved_wu) -> G_wu`

Embedded HIP C++ kernels are compiled once per `(arch, hipcc, source_hash)` via
`hipcc --genco -O3 -std=c++17 --offload-arch=<arch>` and cached as `.hsaco` under
`%LOCALAPPDATA%/orrery/hip_cache` (never inside the repository). Kernels are loaded
into PyTorch's active `amdhip64_7.dll` runtime and launched directly on
`torch.cuda.current_stream(device).cuda_stream` (compatible with `torch.cuda.CUDAGraph`).
"""
from __future__ import annotations

import ctypes
import glob
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
from typing import Any

import torch

SUPPORTED_CHUNK_SIZES = (16, 32, 64)
SUPPORTED_HEAD_DIMS = (16, 32, 64, 128)

_HIP_KERNEL_SOURCE = r"""
#include <hip/hip_runtime.h>
#include <stdint.h>

template <int C, int TILE_COL>
__device__ __forceinline__ void wy_solve_fwd_impl(
    const float* __restrict__ M_ptr,
    const float* __restrict__ rhs_ptr,
    float* __restrict__ out_ptr,
    int two_d
) {
    const int64_t b = static_cast<int64_t>(blockIdx.x);
    const int tx = static_cast<int>(threadIdx.x);
    const int col = static_cast<int>(blockIdx.y) * TILE_COL + tx;

    const float* M_b = M_ptr + b * static_cast<int64_t>(C * C);
    const float* rhs_b = rhs_ptr + b * static_cast<int64_t>(C) * static_cast<int64_t>(two_d);
    float* out_b = out_ptr + b * static_cast<int64_t>(C) * static_cast<int64_t>(two_d);

    __shared__ float s_M[C * C];
    __shared__ float s_X[C * TILE_COL];

    for (int idx = tx; idx < C * C; idx += TILE_COL) {
        s_M[idx] = M_b[idx];
    }
    __syncthreads();

    for (int i = 0; i < C; ++i) {
        float acc = rhs_b[i * two_d + col];
        const float* m_row = &s_M[i * C];
        #pragma unroll 4
        for (int j = 0; j < i; ++j) {
            acc -= m_row[j] * s_X[j * TILE_COL + tx];
        }
        s_X[i * TILE_COL + tx] = acc;
        out_b[i * two_d + col] = acc;
    }
}

template <int C, int TILE_COL>
__device__ __forceinline__ void wy_solve_bwd_impl(
    const float* __restrict__ M_ptr,
    const float* __restrict__ dsolved_ptr,
    float* __restrict__ out_ptr,
    int two_d
) {
    const int64_t b = static_cast<int64_t>(blockIdx.x);
    const int tx = static_cast<int>(threadIdx.x);
    const int col = static_cast<int>(blockIdx.y) * TILE_COL + tx;

    const float* M_b = M_ptr + b * static_cast<int64_t>(C * C);
    const float* ds_b = dsolved_ptr + b * static_cast<int64_t>(C) * static_cast<int64_t>(two_d);
    float* out_b = out_ptr + b * static_cast<int64_t>(C) * static_cast<int64_t>(two_d);

    __shared__ float s_MT[C * (C + 1)];
    __shared__ float s_G[C * TILE_COL];

    for (int idx = tx; idx < C * C; idx += TILE_COL) {
        const int row = idx / C;
        const int c_idx = idx % C;
        s_MT[c_idx * (C + 1) + row] = M_b[idx];
    }
    __syncthreads();

    for (int i = C - 1; i >= 0; --i) {
        float acc = ds_b[i * two_d + col];
        const float* mt_row = &s_MT[i * (C + 1)];
        #pragma unroll 4
        for (int j = i + 1; j < C; ++j) {
            acc -= mt_row[j] * s_G[j * TILE_COL + tx];
        }
        s_G[i * TILE_COL + tx] = acc;
        out_b[i * two_d + col] = acc;
    }
}

template <int C, int D>
__device__ __forceinline__ void inter_chunk_scan_fwd_impl(
    const float* __restrict__ W_ptr,
    const float* __restrict__ U0_ptr,
    const float* __restrict__ K_ptr,
    const float* __restrict__ gamma_ptr,
    const float* __restrict__ S0_ptr,
    float* __restrict__ S_all_ptr,
    float* __restrict__ U_all_ptr,
    float* __restrict__ S_final_ptr,
    int N
) {
    constexpr int THREADS = 256;
    constexpr int TY = THREADS / D;
    constexpr int R_PER_T = D / TY;
    constexpr int T_TILE = (D == 128 && C == 64) ? 32 : C;
    constexpr int T_BLK = (D == 16) ? 4 : ((D == 32) ? 8 : 16);
    constexpr int LDS_COLS = D + 1;
    constexpr int BUF_ROWS = (T_TILE > (TY * T_BLK)) ? T_TILE : (TY * T_BLK);
    constexpr int NUM_T_TILES = C / T_TILE;

    const int64_t bh = static_cast<int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int ty = tid / D;
    const int tx = tid % D;
    const int r_start = ty * R_PER_T;

    const int64_t chunk_stride_cd = static_cast<int64_t>(C) * D;
    const int64_t chunk_stride_dd = static_cast<int64_t>(D) * D;
    const int64_t bh_off_ncd = bh * static_cast<int64_t>(N) * chunk_stride_cd;
    const int64_t bh_off_ndd = bh * static_cast<int64_t>(N) * chunk_stride_dd;
    const int64_t bh_off_dd = bh * chunk_stride_dd;

    const float* W_bh = W_ptr + bh_off_ncd;
    const float* U0_bh = U0_ptr + bh_off_ncd;
    const float* K_bh = K_ptr + bh_off_ncd;
    const float* gamma_bh = gamma_ptr + bh * static_cast<int64_t>(N);
    const float* S0_bh = S0_ptr + bh_off_dd;

    float* S_all_bh = S_all_ptr + bh_off_ndd;
    float* U_all_bh = U_all_ptr + bh_off_ncd;
    float* S_final_bh = S_final_ptr + bh_off_dd;

    __shared__ float lds_A[BUF_ROWS * LDS_COLS];
    __shared__ float lds_B[BUF_ROWS * LDS_COLS];

    float s_reg[R_PER_T];
    #pragma unroll
    for (int r = 0; r < R_PER_T; ++r) {
        s_reg[r] = S0_bh[(r_start + r) * D + tx];
    }

    for (int c = 0; c < N; ++c) {
        const float* W_c = W_bh + static_cast<int64_t>(c) * chunk_stride_cd;
        const float* U0_c = U0_bh + static_cast<int64_t>(c) * chunk_stride_cd;
        const float* K_c = K_bh + static_cast<int64_t>(c) * chunk_stride_cd;
        float* S_all_c = S_all_bh + static_cast<int64_t>(c) * chunk_stride_dd;
        float* U_all_c = U_all_bh + static_cast<int64_t>(c) * chunk_stride_cd;
        const float g_end = gamma_bh[c];

        #pragma unroll
        for (int r = 0; r < R_PER_T; ++r) {
            S_all_c[(r_start + r) * D + tx] = s_reg[r];
        }

        for (int tt = 0; tt < NUM_T_TILES; ++tt) {
            const int t_off = tt * T_TILE;
            for (int t = ty; t < T_TILE; t += TY) {
                lds_A[t * LDS_COLS + tx] = W_c[(t_off + t) * D + tx];
            }
            __syncthreads();

            for (int tb = 0; tb < T_TILE; tb += T_BLK) {
                float p[T_BLK];
                #pragma unroll
                for (int dt = 0; dt < T_BLK; ++dt) {
                    float acc = 0.0f;
                    const float* w_row = &lds_A[(tb + dt) * LDS_COLS + r_start];
                    #pragma unroll
                    for (int r = 0; r < R_PER_T; ++r) {
                        acc += w_row[r] * s_reg[r];
                    }
                    p[dt] = acc;
                }
                #pragma unroll
                for (int dt = 0; dt < T_BLK; ++dt) {
                    lds_B[(ty * T_BLK + dt) * LDS_COLS + tx] = p[dt];
                }
                __syncthreads();

                for (int dt = ty; dt < T_BLK; dt += TY) {
                    float sum_p = 0.0f;
                    #pragma unroll
                    for (int py = 0; py < TY; ++py) {
                        sum_p += lds_B[(py * T_BLK + dt) * LDS_COLS + tx];
                    }
                    const int row_idx = t_off + tb + dt;
                    const float u_val = U0_c[row_idx * D + tx] - sum_p;
                    U_all_c[row_idx * D + tx] = u_val;
                    if (NUM_T_TILES == 1) {
                        lds_A[(tb + dt) * LDS_COLS + tx] = u_val;
                    }
                }
                __syncthreads();
            }
        }

        if (NUM_T_TILES > 1) {
            __threadfence_block();
        }

        #pragma unroll
        for (int r = 0; r < R_PER_T; ++r) {
            s_reg[r] *= g_end;
        }

        for (int tt = 0; tt < NUM_T_TILES; ++tt) {
            const int t_off = tt * T_TILE;
            for (int t = ty; t < T_TILE; t += TY) {
                lds_B[t * LDS_COLS + tx] = K_c[(t_off + t) * D + tx];
                if (NUM_T_TILES > 1) {
                    lds_A[t * LDS_COLS + tx] = U_all_c[(t_off + t) * D + tx];
                }
            }
            __syncthreads();

            for (int t = 0; t < T_TILE; ++t) {
                const float u_val = lds_A[t * LDS_COLS + tx];
                const float* k_row = &lds_B[t * LDS_COLS + r_start];
                #pragma unroll
                for (int r = 0; r < R_PER_T; ++r) {
                    s_reg[r] += k_row[r] * u_val;
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int r = 0; r < R_PER_T; ++r) {
        S_final_bh[(r_start + r) * D + tx] = s_reg[r];
    }
}

template <int C, int D>
__device__ __forceinline__ void inter_chunk_scan_bwd_impl(
    const float* __restrict__ W_ptr,
    const float* __restrict__ K_ptr,
    const float* __restrict__ gamma_ptr,
    const float* __restrict__ S_all_ptr,
    const float* __restrict__ dS_O_ptr,
    const float* __restrict__ dU_O_ptr,
    const float* __restrict__ dS_final_ptr,
    float* __restrict__ dU_ptr,
    float* __restrict__ dS_next_ptr,
    float* __restrict__ dgamma_ptr,
    float* __restrict__ dS0_ptr,
    int N
) {
    constexpr int THREADS = 256;
    constexpr int TY = THREADS / D;
    constexpr int R_PER_T = D / TY;
    constexpr int T_TILE = (D == 128 && C == 64) ? 32 : C;
    constexpr int T_BLK = (D == 16) ? 4 : ((D == 32) ? 8 : 16);
    constexpr int LDS_COLS = D + 1;
    constexpr int BUF_ROWS = (T_TILE > (TY * T_BLK)) ? T_TILE : (TY * T_BLK);
    constexpr int NUM_T_TILES = C / T_TILE;

    const int64_t bh = static_cast<int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int ty = tid / D;
    const int tx = tid % D;
    const int r_start = ty * R_PER_T;

    const int64_t chunk_stride_cd = static_cast<int64_t>(C) * D;
    const int64_t chunk_stride_dd = static_cast<int64_t>(D) * D;
    const int64_t bh_off_ncd = bh * static_cast<int64_t>(N) * chunk_stride_cd;
    const int64_t bh_off_ndd = bh * static_cast<int64_t>(N) * chunk_stride_dd;
    const int64_t bh_off_dd = bh * chunk_stride_dd;

    const float* W_bh = W_ptr + bh_off_ncd;
    const float* K_bh = K_ptr + bh_off_ncd;
    const float* gamma_bh = gamma_ptr + bh * static_cast<int64_t>(N);
    const float* S_all_bh = S_all_ptr + bh_off_ndd;
    const float* dS_O_bh = dS_O_ptr + bh_off_ndd;
    const float* dU_O_bh = dU_O_ptr + bh_off_ncd;
    const float* dS_final_bh = dS_final_ptr + bh_off_dd;

    float* dU_bh = dU_ptr + bh_off_ncd;
    float* dS_next_bh = dS_next_ptr + bh_off_ndd;
    float* dgamma_bh = dgamma_ptr + bh * static_cast<int64_t>(N);
    float* dS0_bh = dS0_ptr + bh_off_dd;

    __shared__ float lds_A[BUF_ROWS * LDS_COLS];
    __shared__ float lds_B[BUF_ROWS * LDS_COLS];
    __shared__ float s_red[THREADS];

    float ds_reg[R_PER_T];
    #pragma unroll
    for (int r = 0; r < R_PER_T; ++r) {
        ds_reg[r] = dS_final_bh[(r_start + r) * D + tx];
    }

    for (int c = N - 1; c >= 0; --c) {
        const float* W_c = W_bh + static_cast<int64_t>(c) * chunk_stride_cd;
        const float* K_c = K_bh + static_cast<int64_t>(c) * chunk_stride_cd;
        const float* S_all_c = S_all_bh + static_cast<int64_t>(c) * chunk_stride_dd;
        const float* dS_O_c = dS_O_bh + static_cast<int64_t>(c) * chunk_stride_dd;
        const float* dU_O_c = dU_O_bh + static_cast<int64_t>(c) * chunk_stride_cd;

        float* dU_c = dU_bh + static_cast<int64_t>(c) * chunk_stride_cd;
        float* dS_next_c = dS_next_bh + static_cast<int64_t>(c) * chunk_stride_dd;
        const float g_end = gamma_bh[c];

        float dg_local = 0.0f;
        #pragma unroll
        for (int r = 0; r < R_PER_T; ++r) {
            const int row_dd = (r_start + r) * D + tx;
            const float ds_val = ds_reg[r];
            dS_next_c[row_dd] = ds_val;
            dg_local += ds_val * S_all_c[row_dd];
        }
        s_red[tid] = dg_local;
        __syncthreads();
        for (int stride = 128; stride >= 1; stride >>= 1) {
            if (tid < stride) {
                s_red[tid] += s_red[tid + stride];
            }
            __syncthreads();
        }
        if (tid == 0) {
            dgamma_bh[c] = s_red[0];
        }

        for (int tt = 0; tt < NUM_T_TILES; ++tt) {
            const int t_off = tt * T_TILE;
            for (int t = ty; t < T_TILE; t += TY) {
                lds_A[t * LDS_COLS + tx] = K_c[(t_off + t) * D + tx];
            }
            __syncthreads();

            for (int tb = 0; tb < T_TILE; tb += T_BLK) {
                float p[T_BLK];
                #pragma unroll
                for (int dt = 0; dt < T_BLK; ++dt) {
                    float acc = 0.0f;
                    const float* k_row = &lds_A[(tb + dt) * LDS_COLS + r_start];
                    #pragma unroll
                    for (int r = 0; r < R_PER_T; ++r) {
                        acc += k_row[r] * ds_reg[r];
                    }
                    p[dt] = acc;
                }
                #pragma unroll
                for (int dt = 0; dt < T_BLK; ++dt) {
                    lds_B[(ty * T_BLK + dt) * LDS_COLS + tx] = p[dt];
                }
                __syncthreads();

                for (int dt = ty; dt < T_BLK; dt += TY) {
                    float sum_p = 0.0f;
                    #pragma unroll
                    for (int py = 0; py < TY; ++py) {
                        sum_p += lds_B[(py * T_BLK + dt) * LDS_COLS + tx];
                    }
                    const int row_idx = t_off + tb + dt;
                    const float du_val = dU_O_c[row_idx * D + tx] + sum_p;
                    dU_c[row_idx * D + tx] = du_val;
                    if (NUM_T_TILES == 1) {
                        lds_A[(tb + dt) * LDS_COLS + tx] = du_val;
                    }
                }
                __syncthreads();
            }
        }

        if (NUM_T_TILES > 1) {
            __threadfence_block();
        }

        #pragma unroll
        for (int r = 0; r < R_PER_T; ++r) {
            ds_reg[r] = dS_O_c[(r_start + r) * D + tx] + g_end * ds_reg[r];
        }

        for (int tt = 0; tt < NUM_T_TILES; ++tt) {
            const int t_off = tt * T_TILE;
            for (int t = ty; t < T_TILE; t += TY) {
                lds_B[t * LDS_COLS + tx] = W_c[(t_off + t) * D + tx];
                if (NUM_T_TILES > 1) {
                    lds_A[t * LDS_COLS + tx] = dU_c[(t_off + t) * D + tx];
                }
            }
            __syncthreads();

            for (int t = 0; t < T_TILE; ++t) {
                const float du_val = lds_A[t * LDS_COLS + tx];
                const float* w_row = &lds_B[t * LDS_COLS + r_start];
                #pragma unroll
                for (int r = 0; r < R_PER_T; ++r) {
                    ds_reg[r] -= w_row[r] * du_val;
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int r = 0; r < R_PER_T; ++r) {
        dS0_bh[(r_start + r) * D + tx] = ds_reg[r];
    }
}

#define DEFINE_WY_WRAPPERS(C, TC) \
extern "C" __global__ void wy_solve_fwd_c##C##_tc##TC( \
    const float* __restrict__ M_ptr, \
    const float* __restrict__ rhs_ptr, \
    float* __restrict__ out_ptr, \
    int two_d \
) { \
    wy_solve_fwd_impl<C, TC>(M_ptr, rhs_ptr, out_ptr, two_d); \
} \
extern "C" __global__ void wy_solve_bwd_c##C##_tc##TC( \
    const float* __restrict__ M_ptr, \
    const float* __restrict__ dsolved_ptr, \
    float* __restrict__ out_ptr, \
    int two_d \
) { \
    wy_solve_bwd_impl<C, TC>(M_ptr, dsolved_ptr, out_ptr, two_d); \
}

#define DEFINE_SCAN_WRAPPERS(C, D) \
extern "C" __global__ void inter_chunk_scan_fwd_c##C##_d##D( \
    const float* __restrict__ W_ptr, \
    const float* __restrict__ U0_ptr, \
    const float* __restrict__ K_ptr, \
    const float* __restrict__ gamma_ptr, \
    const float* __restrict__ S0_ptr, \
    float* __restrict__ S_all_ptr, \
    float* __restrict__ U_all_ptr, \
    float* __restrict__ S_final_ptr, \
    int N \
) { \
    inter_chunk_scan_fwd_impl<C, D>(W_ptr, U0_ptr, K_ptr, gamma_ptr, S0_ptr, S_all_ptr, U_all_ptr, S_final_ptr, N); \
} \
extern "C" __global__ void inter_chunk_scan_bwd_c##C##_d##D( \
    const float* __restrict__ W_ptr, \
    const float* __restrict__ K_ptr, \
    const float* __restrict__ gamma_ptr, \
    const float* __restrict__ S_all_ptr, \
    const float* __restrict__ dS_O_ptr, \
    const float* __restrict__ dU_O_ptr, \
    const float* __restrict__ dS_final_ptr, \
    float* __restrict__ dU_ptr, \
    float* __restrict__ dS_next_ptr, \
    float* __restrict__ dgamma_ptr, \
    float* __restrict__ dS0_ptr, \
    int N \
) { \
    inter_chunk_scan_bwd_impl<C, D>(W_ptr, K_ptr, gamma_ptr, S_all_ptr, dS_O_ptr, dU_O_ptr, dS_final_ptr, dU_ptr, dS_next_ptr, dgamma_ptr, dS0_ptr, N); \
}

DEFINE_WY_WRAPPERS(16, 32)
DEFINE_WY_WRAPPERS(16, 64)
DEFINE_WY_WRAPPERS(32, 32)
DEFINE_WY_WRAPPERS(32, 64)
DEFINE_WY_WRAPPERS(64, 32)
DEFINE_WY_WRAPPERS(64, 64)

DEFINE_SCAN_WRAPPERS(16, 16)
DEFINE_SCAN_WRAPPERS(16, 32)
DEFINE_SCAN_WRAPPERS(16, 64)
DEFINE_SCAN_WRAPPERS(16, 128)
DEFINE_SCAN_WRAPPERS(32, 16)
DEFINE_SCAN_WRAPPERS(32, 32)
DEFINE_SCAN_WRAPPERS(32, 64)
DEFINE_SCAN_WRAPPERS(32, 128)
DEFINE_SCAN_WRAPPERS(64, 16)
DEFINE_SCAN_WRAPPERS(64, 32)
DEFINE_SCAN_WRAPPERS(64, 64)
DEFINE_SCAN_WRAPPERS(64, 128)
"""

_LOCK = threading.Lock()
_HIP_DLL: Any = None
_LOADED_MODULES: dict[tuple[int, str], tuple[Any, dict[str, Any]]] = {}
_HIP_AVAIL_LOCK = threading.Lock()
_HIP_AVAIL_CACHE: bool | None = None
_HAS_CUSTOM_OP = False


def get_hip_cache_dir() -> Path:
    """Return the local (non-repo) cache directory for compiled `.hsaco` binaries."""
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


def _find_hipcc() -> str:
    env_hipcc = os.environ.get("ORRERY_HIPCC")
    if env_hipcc and Path(env_hipcc).is_file():
        return env_hipcc

    which_hipcc = shutil.which("hipcc") or shutil.which("hipcc.exe")
    if which_hipcc:
        return which_hipcc

    candidates: list[Path] = []
    for env_key in ("HIP_PATH", "ROCM_PATH"):
        val = os.environ.get(env_key)
        if val:
            candidates.append(Path(val) / "bin" / ("hipcc.exe" if os.name == "nt" else "hipcc"))

    if os.name == "nt":
        candidates.append(Path(r"C:\Program Files\AMD\ROCm\7.2\bin\hipcc.exe"))
        rocm_glob = sorted(glob.glob(r"C:\Program Files\AMD\ROCm\*\bin\hipcc.exe"), reverse=True)
        candidates.extend(Path(p) for p in rocm_glob)
        torch_root = Path(torch.__file__).resolve().parent.parent
        candidates.extend(
            [
                torch_root / "_rocm_sdk_devel" / "bin" / "hipcc.exe",
                torch_root / "_rocm_sdk_core" / "bin" / "hipcc.exe",
            ]
        )
    else:
        candidates.extend([Path("/opt/rocm/bin/hipcc"), Path("/usr/bin/hipcc")])

    for cand in candidates:
        if cand.is_file():
            return str(cand)
    raise RuntimeError(
        "Could not find ROCm `hipcc` compiler. Checked PATH, HIP_PATH/ROCM_PATH, and "
        "C:\\Program Files\\AMD\\ROCm\\7.2\\bin\\hipcc.exe."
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
            search_paths = [
                Path(torch.__file__).resolve().parent / "lib" / "amdhip64_7.dll",
                torch_root / "_rocm_sdk_core" / "bin" / "amdhip64_7.dll",
                Path(r"C:\Program Files\AMD\ROCm\7.2\bin\amdhip64_7.dll"),
            ]
            search_paths.extend(Path(p) for p in sorted(glob.glob(r"C:\Program Files\AMD\ROCm\*\bin\amdhip64*.dll"), reverse=True))
            for cand in search_paths:
                if cand.is_file():
                    dll_path = str(cand)
                    break
    else:
        for cand_name in ("libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6"):
            try:
                lib = ctypes.CDLL(cand_name)
                dll_path = cand_name
                _HIP_DLL = lib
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
        ctypes.c_void_p,  # function
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,  # gridDim
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,  # blockDim
        ctypes.c_uint,  # sharedMemBytes
        ctypes.c_void_p,  # stream
        ctypes.POINTER(ctypes.c_void_p),  # kernelParams
        ctypes.c_void_p,  # extra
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


def _device_arch(device: torch.device) -> str:
    props = torch.cuda.get_device_properties(device)
    arch = str(getattr(props, "gcnArchName", "") or "").split(":")[0].strip()
    if not arch:
        raise RuntimeError(f"Could not determine gcnArchName for ROCm device {device}: {props}")
    return arch


def _all_kernel_names() -> list[str]:
    names: list[str] = []
    for C in SUPPORTED_CHUNK_SIZES:
        for tc in (32, 64):
            names.append(f"wy_solve_fwd_c{C}_tc{tc}")
            names.append(f"wy_solve_bwd_c{C}_tc{tc}")
        for D in SUPPORTED_HEAD_DIMS:
            names.append(f"inter_chunk_scan_fwd_c{C}_d{D}")
            names.append(f"inter_chunk_scan_bwd_c{C}_d{D}")
    return names


def _compile_or_load_hsaco(arch: str) -> Path:
    cache_dir = get_hip_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(f"{arch}\n{_HIP_KERNEL_SOURCE}".encode("utf-8")).hexdigest()[:24]
    hsaco_path = cache_dir / f"orrery_deltanet_{arch}_{digest}.hsaco"
    if hsaco_path.is_file() and hsaco_path.stat().st_size > 0:
        return hsaco_path

    hipcc = _find_hipcc()
    tmp_src_fd, tmp_src_name = tempfile.mkstemp(prefix="orrery_dn_", suffix=".hip", dir=str(cache_dir))
    os.close(tmp_src_fd)
    tmp_src = Path(tmp_src_name)
    tmp_hsaco = cache_dir / f"orrery_deltanet_{arch}_{digest}.{os.getpid()}.tmp.hsaco"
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
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if proc.returncode != 0:
            raise RuntimeError(
                f"hipcc failed compiling GatedDeltaNet kernels for {arch} (rc={proc.returncode}):\n"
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
            _check_hip(hip, hip.hipModuleLoad(ctypes.byref(mod), str(hsaco_path).encode("utf-8")), f"hipModuleLoad({hsaco_path})")
            funcs: dict[str, Any] = {}
            for kname in _all_kernel_names():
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


def _validate_f32_cuda(tensor: torch.Tensor, name: str, *, expected_device: torch.device | None = None) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor)}")
    if tensor.device.type != "cuda":
        raise ValueError(f"{name} must be on a ROCm CUDA device, got {tensor.device}")
    if expected_device is not None and tensor.device != expected_device:
        raise ValueError(f"{name} device {tensor.device} does not match expected {expected_device}")
    if tensor.dtype != torch.float32:
        raise ValueError(f"{name} must be float32, got {tensor.dtype}")
    return tensor.contiguous()


def hip_backend_available() -> bool:
    """Return True if running on PyTorch ROCm with a reachable hipcc compiler or cached hsaco."""
    global _HIP_AVAIL_CACHE
    if getattr(torch.version, "hip", None) is None or not torch.cuda.is_available():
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


def _wy_solve_fwd_hip_impl(M: torch.Tensor, rhs_wu: torch.Tensor) -> torch.Tensor:
    """Solve `(I + M) X = rhs_wu` by unit lower-triangular forward substitution in FP32.

    Args:
        M: `[BHN, C, C]` float32 contiguous strictly lower-triangular matrix.
        rhs_wu: `[BHN, C, 2*D]` float32 contiguous RHS `[rhs_w | rhs_u]`.
    Returns:
        `solved_wu`: `[BHN, C, 2*D]` float32 contiguous.
    """
    M = _validate_f32_cuda(M, "M")
    rhs_wu = _validate_f32_cuda(rhs_wu, "rhs_wu", expected_device=M.device)
    if M.ndim != 3 or rhs_wu.ndim != 3:
        raise ValueError(f"Expected 3D tensors, got M{tuple(M.shape)}, rhs_wu{tuple(rhs_wu.shape)}")
    bhn, c1, c2 = M.shape
    bhn_r, c_r, two_d = rhs_wu.shape
    if bhn != bhn_r or c1 != c2 or c1 != c_r:
        raise ValueError(f"Shape mismatch: M{tuple(M.shape)}, rhs_wu{tuple(rhs_wu.shape)}")
    if c1 not in SUPPORTED_CHUNK_SIZES:
        raise ValueError(f"Unsupported chunk size C={c1}; expected one of {SUPPORTED_CHUNK_SIZES}")
    if two_d % 2 != 0 or (two_d // 2) not in SUPPORTED_HEAD_DIMS:
        raise ValueError(f"Unsupported 2*D={two_d}; expected 2*D for D in {SUPPORTED_HEAD_DIMS}")

    out = torch.empty_like(rhs_wu)
    if bhn == 0:
        return out

    D = two_d // 2
    tile_col = 32 if D == 16 else 64
    grid_y = two_d // tile_col
    c_args = [
        ctypes.c_void_p(M.data_ptr()),
        ctypes.c_void_p(rhs_wu.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        ctypes.c_int32(two_d),
    ]
    _launch_kernel(
        M.device,
        f"wy_solve_fwd_c{c1}_tc{tile_col}",
        (bhn, grid_y, 1),
        (tile_col, 1, 1),
        c_args,
    )
    return out


def _wy_solve_bwd_hip_impl(M: torch.Tensor, dSolved_wu: torch.Tensor) -> torch.Tensor:
    """Solve `(I + M)^T G = dSolved_wu` by unit upper-triangular back-substitution in FP32.

    Args:
        M: `[BHN, C, C]` float32 contiguous strictly lower-triangular matrix.
        dSolved_wu: `[BHN, C, 2*D]` float32 contiguous `[dW | dU0]`.
    Returns:
        `G_wu`: `[BHN, C, 2*D]` float32 contiguous.
    """
    M = _validate_f32_cuda(M, "M")
    dSolved_wu = _validate_f32_cuda(dSolved_wu, "dSolved_wu", expected_device=M.device)
    if M.ndim != 3 or dSolved_wu.ndim != 3:
        raise ValueError(f"Expected 3D tensors, got M{tuple(M.shape)}, dSolved_wu{tuple(dSolved_wu.shape)}")
    bhn, c1, c2 = M.shape
    bhn_r, c_r, two_d = dSolved_wu.shape
    if bhn != bhn_r or c1 != c2 or c1 != c_r:
        raise ValueError(f"Shape mismatch: M{tuple(M.shape)}, dSolved_wu{tuple(dSolved_wu.shape)}")
    if c1 not in SUPPORTED_CHUNK_SIZES:
        raise ValueError(f"Unsupported chunk size C={c1}; expected one of {SUPPORTED_CHUNK_SIZES}")
    if two_d % 2 != 0 or (two_d // 2) not in SUPPORTED_HEAD_DIMS:
        raise ValueError(f"Unsupported 2*D={two_d}; expected 2*D for D in {SUPPORTED_HEAD_DIMS}")

    out = torch.empty_like(dSolved_wu)
    if bhn == 0:
        return out

    D = two_d // 2
    tile_col = 32 if D == 16 else 64
    grid_y = two_d // tile_col
    c_args = [
        ctypes.c_void_p(M.data_ptr()),
        ctypes.c_void_p(dSolved_wu.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        ctypes.c_int32(two_d),
    ]
    _launch_kernel(
        M.device,
        f"wy_solve_bwd_c{c1}_tc{tile_col}",
        (bhn, grid_y, 1),
        (tile_col, 1, 1),
        c_args,
    )
    return out


def _inter_chunk_scan_fwd_hip_impl(
    W: torch.Tensor,
    U0: torch.Tensor,
    K_end: torch.Tensor,
    gamma_end: torch.Tensor,
    S0: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run fused inter-chunk recurrent state scan across `c = 0..N-1` in FP32.

    Args:
        W: `[BH, N, C, D]` float32 contiguous.
        U0: `[BH, N, C, D]` float32 contiguous.
        K_end: `[BH, N, C, D]` float32 contiguous.
        gamma_end: `[BH, N]` float32 contiguous.
        S0: `[BH, D, D]` float32 contiguous.
    Returns:
        `(S_all [BH, N, D, D], U_all [BH, N, C, D], S_final [BH, D, D])`.
    """
    W = _validate_f32_cuda(W, "W")
    dev = W.device
    U0 = _validate_f32_cuda(U0, "U0", expected_device=dev)
    K_end = _validate_f32_cuda(K_end, "K_end", expected_device=dev)
    gamma_end = _validate_f32_cuda(gamma_end, "gamma_end", expected_device=dev)
    S0 = _validate_f32_cuda(S0, "S0", expected_device=dev)

    if W.ndim != 4 or U0.shape != W.shape or K_end.shape != W.shape:
        raise ValueError(f"Expected W/U0/K_end with matching 4D shape, got W{tuple(W.shape)}, U0{tuple(U0.shape)}, K_end{tuple(K_end.shape)}")
    bh, N, C, D = W.shape
    if gamma_end.shape != (bh, N) or S0.shape != (bh, D, D):
        raise ValueError(f"Shape mismatch: gamma_end{tuple(gamma_end.shape)}, S0{tuple(S0.shape)} for W{tuple(W.shape)}")
    if C not in SUPPORTED_CHUNK_SIZES:
        raise ValueError(f"Unsupported chunk size C={C}; expected one of {SUPPORTED_CHUNK_SIZES}")
    if D not in SUPPORTED_HEAD_DIMS:
        raise ValueError(f"Unsupported head dim D={D}; expected one of {SUPPORTED_HEAD_DIMS}")

    S_all = torch.empty((bh, N, D, D), device=dev, dtype=torch.float32)
    U_all = torch.empty((bh, N, C, D), device=dev, dtype=torch.float32)
    if bh == 0 or N == 0:
        return S_all, U_all, S0.clone()

    S_final = torch.empty((bh, D, D), device=dev, dtype=torch.float32)
    c_args = [
        ctypes.c_void_p(W.data_ptr()),
        ctypes.c_void_p(U0.data_ptr()),
        ctypes.c_void_p(K_end.data_ptr()),
        ctypes.c_void_p(gamma_end.data_ptr()),
        ctypes.c_void_p(S0.data_ptr()),
        ctypes.c_void_p(S_all.data_ptr()),
        ctypes.c_void_p(U_all.data_ptr()),
        ctypes.c_void_p(S_final.data_ptr()),
        ctypes.c_int32(N),
    ]
    _launch_kernel(
        dev,
        f"inter_chunk_scan_fwd_c{C}_d{D}",
        (bh, 1, 1),
        (256, 1, 1),
        c_args,
    )
    return S_all, U_all, S_final


def _inter_chunk_scan_bwd_hip_impl(
    W: torch.Tensor,
    K_end: torch.Tensor,
    gamma_end: torch.Tensor,
    S_all: torch.Tensor,
    dS_from_O: torch.Tensor,
    dU_from_O: torch.Tensor,
    dS_final: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run fused backward inter-chunk recurrent scan across `c = N-1..0` in FP32.

    Args:
        W: `[BH, N, C, D]` float32 contiguous.
        K_end: `[BH, N, C, D]` float32 contiguous.
        gamma_end: `[BH, N]` float32 contiguous.
        S_all: `[BH, N, D, D]` float32 contiguous.
        dS_from_O: `[BH, N, D, D]` float32 contiguous.
        dU_from_O: `[BH, N, C, D]` float32 contiguous.
        dS_final: `[BH, D, D]` float32 contiguous.
    Returns:
        `(dU [BH, N, C, D], dS_next_all [BH, N, D, D], dgamma_end [BH, N], dS0 [BH, D, D])`.
    """
    W = _validate_f32_cuda(W, "W")
    dev = W.device
    K_end = _validate_f32_cuda(K_end, "K_end", expected_device=dev)
    gamma_end = _validate_f32_cuda(gamma_end, "gamma_end", expected_device=dev)
    S_all = _validate_f32_cuda(S_all, "S_all", expected_device=dev)
    dS_from_O = _validate_f32_cuda(dS_from_O, "dS_from_O", expected_device=dev)
    dU_from_O = _validate_f32_cuda(dU_from_O, "dU_from_O", expected_device=dev)
    dS_final = _validate_f32_cuda(dS_final, "dS_final", expected_device=dev)

    if W.ndim != 4 or K_end.shape != W.shape or dU_from_O.shape != W.shape:
        raise ValueError(
            f"Expected W/K_end/dU_from_O with matching 4D shape, got W{tuple(W.shape)}, "
            f"K_end{tuple(K_end.shape)}, dU_from_O{tuple(dU_from_O.shape)}"
        )
    bh, N, C, D = W.shape
    if gamma_end.shape != (bh, N) or S_all.shape != (bh, N, D, D) or dS_from_O.shape != (bh, N, D, D) or dS_final.shape != (bh, D, D):
        raise ValueError(
            f"Shape mismatch for W{tuple(W.shape)}: gamma_end{tuple(gamma_end.shape)}, "
            f"S_all{tuple(S_all.shape)}, dS_from_O{tuple(dS_from_O.shape)}, dS_final{tuple(dS_final.shape)}"
        )
    if C not in SUPPORTED_CHUNK_SIZES:
        raise ValueError(f"Unsupported chunk size C={C}; expected one of {SUPPORTED_CHUNK_SIZES}")
    if D not in SUPPORTED_HEAD_DIMS:
        raise ValueError(f"Unsupported head dim D={D}; expected one of {SUPPORTED_HEAD_DIMS}")

    dU = torch.empty((bh, N, C, D), device=dev, dtype=torch.float32)
    dS_next_all = torch.empty((bh, N, D, D), device=dev, dtype=torch.float32)
    dgamma_end = torch.empty((bh, N), device=dev, dtype=torch.float32)
    if bh == 0 or N == 0:
        return dU, dS_next_all, dgamma_end, dS_final.clone()

    dS0 = torch.empty((bh, D, D), device=dev, dtype=torch.float32)
    c_args = [
        ctypes.c_void_p(W.data_ptr()),
        ctypes.c_void_p(K_end.data_ptr()),
        ctypes.c_void_p(gamma_end.data_ptr()),
        ctypes.c_void_p(S_all.data_ptr()),
        ctypes.c_void_p(dS_from_O.data_ptr()),
        ctypes.c_void_p(dU_from_O.data_ptr()),
        ctypes.c_void_p(dS_final.data_ptr()),
        ctypes.c_void_p(dU.data_ptr()),
        ctypes.c_void_p(dS_next_all.data_ptr()),
        ctypes.c_void_p(dgamma_end.data_ptr()),
        ctypes.c_void_p(dS0.data_ptr()),
        ctypes.c_int32(N),
    ]
    _launch_kernel(
        dev,
        f"inter_chunk_scan_bwd_c{C}_d{D}",
        (bh, 1, 1),
        (256, 1, 1),
        c_args,
    )
    return dU, dS_next_all, dgamma_end, dS0


def _validate_fake_f32_cuda(tensor: torch.Tensor, name: str, *, expected_device: torch.device | None = None) -> None:
    if tensor.device.type != "cuda":
        raise ValueError(f"{name} must be on a ROCm CUDA device, got {tensor.device}")
    if expected_device is not None and tensor.device != expected_device:
        raise ValueError(f"{name} device {tensor.device} does not match expected {expected_device}")
    if tensor.dtype != torch.float32:
        raise ValueError(f"{name} must be float32, got {tensor.dtype}")


if hasattr(torch.library, "custom_op"):
    if not hasattr(getattr(torch.ops, "orrery", None), "wy_solve_fwd_hip"):

        @torch.library.custom_op(
            "orrery::wy_solve_fwd_hip",
            mutates_args=(),
            schema="(Tensor M, Tensor rhs_wu) -> Tensor",
        )
        def _wy_solve_fwd_hip_op(M: torch.Tensor, rhs_wu: torch.Tensor) -> torch.Tensor:
            return _wy_solve_fwd_hip_impl(M, rhs_wu)

        @_wy_solve_fwd_hip_op.register_fake
        def _wy_solve_fwd_hip_fake(M: torch.Tensor, rhs_wu: torch.Tensor) -> torch.Tensor:
            _validate_fake_f32_cuda(M, "M")
            _validate_fake_f32_cuda(rhs_wu, "rhs_wu", expected_device=M.device)
            if M.ndim != 3 or rhs_wu.ndim != 3:
                raise ValueError(f"Expected 3D tensors, got M{tuple(M.shape)}, rhs_wu{tuple(rhs_wu.shape)}")
            return torch.empty(rhs_wu.shape, device=rhs_wu.device, dtype=torch.float32)

    if not hasattr(getattr(torch.ops, "orrery", None), "wy_solve_bwd_hip"):

        @torch.library.custom_op(
            "orrery::wy_solve_bwd_hip",
            mutates_args=(),
            schema="(Tensor M, Tensor dSolved_wu) -> Tensor",
        )
        def _wy_solve_bwd_hip_op(M: torch.Tensor, dSolved_wu: torch.Tensor) -> torch.Tensor:
            return _wy_solve_bwd_hip_impl(M, dSolved_wu)

        @_wy_solve_bwd_hip_op.register_fake
        def _wy_solve_bwd_hip_fake(M: torch.Tensor, dSolved_wu: torch.Tensor) -> torch.Tensor:
            _validate_fake_f32_cuda(M, "M")
            _validate_fake_f32_cuda(dSolved_wu, "dSolved_wu", expected_device=M.device)
            if M.ndim != 3 or dSolved_wu.ndim != 3:
                raise ValueError(f"Expected 3D tensors, got M{tuple(M.shape)}, dSolved_wu{tuple(dSolved_wu.shape)}")
            return torch.empty(dSolved_wu.shape, device=dSolved_wu.device, dtype=torch.float32)

    if not hasattr(getattr(torch.ops, "orrery", None), "inter_chunk_scan_fwd_hip"):

        @torch.library.custom_op(
            "orrery::inter_chunk_scan_fwd_hip",
            mutates_args=(),
            schema="(Tensor W, Tensor U0, Tensor K_end, Tensor gamma_end, Tensor S0) -> (Tensor, Tensor, Tensor)",
        )
        def _inter_chunk_scan_fwd_hip_op(
            W: torch.Tensor,
            U0: torch.Tensor,
            K_end: torch.Tensor,
            gamma_end: torch.Tensor,
            S0: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return _inter_chunk_scan_fwd_hip_impl(W, U0, K_end, gamma_end, S0)

        @_inter_chunk_scan_fwd_hip_op.register_fake
        def _inter_chunk_scan_fwd_hip_fake(
            W: torch.Tensor,
            U0: torch.Tensor,
            K_end: torch.Tensor,
            gamma_end: torch.Tensor,
            S0: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            _validate_fake_f32_cuda(W, "W")
            dev = W.device
            _validate_fake_f32_cuda(U0, "U0", expected_device=dev)
            _validate_fake_f32_cuda(K_end, "K_end", expected_device=dev)
            _validate_fake_f32_cuda(gamma_end, "gamma_end", expected_device=dev)
            _validate_fake_f32_cuda(S0, "S0", expected_device=dev)
            if W.ndim != 4 or U0.shape != W.shape or K_end.shape != W.shape:
                raise ValueError(f"Expected 4D matching W/U0/K_end, got {tuple(W.shape)}")
            bh, N, C, D = W.shape
            S_all = torch.empty((bh, N, D, D), device=dev, dtype=torch.float32)
            U_all = torch.empty((bh, N, C, D), device=dev, dtype=torch.float32)
            S_final = torch.empty((bh, D, D), device=dev, dtype=torch.float32)
            return S_all, U_all, S_final

    if not hasattr(getattr(torch.ops, "orrery", None), "inter_chunk_scan_bwd_hip"):

        @torch.library.custom_op(
            "orrery::inter_chunk_scan_bwd_hip",
            mutates_args=(),
            schema=(
                "(Tensor W, Tensor K_end, Tensor gamma_end, Tensor S_all, "
                "Tensor dS_from_O, Tensor dU_from_O, Tensor dS_final) -> (Tensor, Tensor, Tensor, Tensor)"
            ),
        )
        def _inter_chunk_scan_bwd_hip_op(
            W: torch.Tensor,
            K_end: torch.Tensor,
            gamma_end: torch.Tensor,
            S_all: torch.Tensor,
            dS_from_O: torch.Tensor,
            dU_from_O: torch.Tensor,
            dS_final: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            return _inter_chunk_scan_bwd_hip_impl(W, K_end, gamma_end, S_all, dS_from_O, dU_from_O, dS_final)

        @_inter_chunk_scan_bwd_hip_op.register_fake
        def _inter_chunk_scan_bwd_hip_fake(
            W: torch.Tensor,
            K_end: torch.Tensor,
            gamma_end: torch.Tensor,
            S_all: torch.Tensor,
            dS_from_O: torch.Tensor,
            dU_from_O: torch.Tensor,
            dS_final: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            _validate_fake_f32_cuda(W, "W")
            dev = W.device
            _validate_fake_f32_cuda(K_end, "K_end", expected_device=dev)
            _validate_fake_f32_cuda(gamma_end, "gamma_end", expected_device=dev)
            _validate_fake_f32_cuda(S_all, "S_all", expected_device=dev)
            _validate_fake_f32_cuda(dS_from_O, "dS_from_O", expected_device=dev)
            _validate_fake_f32_cuda(dU_from_O, "dU_from_O", expected_device=dev)
            _validate_fake_f32_cuda(dS_final, "dS_final", expected_device=dev)
            if W.ndim != 4 or K_end.shape != W.shape or dU_from_O.shape != W.shape:
                raise ValueError(f"Expected 4D matching W/K_end/dU_from_O, got {tuple(W.shape)}")
            bh, N, C, D = W.shape
            dU = torch.empty((bh, N, C, D), device=dev, dtype=torch.float32)
            dS_next_all = torch.empty((bh, N, D, D), device=dev, dtype=torch.float32)
            dgamma_end = torch.empty((bh, N), device=dev, dtype=torch.float32)
            dS0 = torch.empty((bh, D, D), device=dev, dtype=torch.float32)
            return dU, dS_next_all, dgamma_end, dS0

    _HAS_CUSTOM_OP = True


def wy_solve_fwd_hip(M: torch.Tensor, rhs_wu: torch.Tensor) -> torch.Tensor:
    """Solve `(I + M) X = rhs_wu` via HIP kernel (custom_op under torch.compile)."""
    if _HAS_CUSTOM_OP and hasattr(torch, "compiler") and torch.compiler.is_compiling():
        return torch.ops.orrery.wy_solve_fwd_hip(M, rhs_wu)
    return _wy_solve_fwd_hip_impl(M, rhs_wu)


def wy_solve_bwd_hip(M: torch.Tensor, dSolved_wu: torch.Tensor) -> torch.Tensor:
    """Solve `(I + M)^T G = dSolved_wu` via HIP kernel (custom_op under torch.compile)."""
    if _HAS_CUSTOM_OP and hasattr(torch, "compiler") and torch.compiler.is_compiling():
        return torch.ops.orrery.wy_solve_bwd_hip(M, dSolved_wu)
    return _wy_solve_bwd_hip_impl(M, dSolved_wu)


def inter_chunk_scan_fwd_hip(
    W: torch.Tensor,
    U0: torch.Tensor,
    K_end: torch.Tensor,
    gamma_end: torch.Tensor,
    S0: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run fused forward inter-chunk scan via HIP kernel (custom_op under torch.compile)."""
    if _HAS_CUSTOM_OP and hasattr(torch, "compiler") and torch.compiler.is_compiling():
        return torch.ops.orrery.inter_chunk_scan_fwd_hip(W, U0, K_end, gamma_end, S0)
    return _inter_chunk_scan_fwd_hip_impl(W, U0, K_end, gamma_end, S0)


def inter_chunk_scan_bwd_hip(
    W: torch.Tensor,
    K_end: torch.Tensor,
    gamma_end: torch.Tensor,
    S_all: torch.Tensor,
    dS_from_O: torch.Tensor,
    dU_from_O: torch.Tensor,
    dS_final: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run fused backward inter-chunk scan via HIP kernel (custom_op under torch.compile)."""
    if _HAS_CUSTOM_OP and hasattr(torch, "compiler") and torch.compiler.is_compiling():
        return torch.ops.orrery.inter_chunk_scan_bwd_hip(W, K_end, gamma_end, S_all, dS_from_O, dU_from_O, dS_final)
    return _inter_chunk_scan_bwd_hip_impl(W, K_end, gamma_end, S_all, dS_from_O, dU_from_O, dS_final)


__all__ = [
    "SUPPORTED_CHUNK_SIZES",
    "SUPPORTED_HEAD_DIMS",
    "get_hip_cache_dir",
    "hip_backend_available",
    "inter_chunk_scan_bwd_hip",
    "inter_chunk_scan_fwd_hip",
    "wy_solve_bwd_hip",
    "wy_solve_fwd_hip",
]
