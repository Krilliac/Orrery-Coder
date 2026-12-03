"""First-party fused chunkwise-WY GatedDeltaNet CUDA/Triton & ROCm/HIP kernels.

Implements exact chunkwise-WY parallel training + fused SRAM inter-chunk recurrent
scan and analytical backward across all 6 inputs ``(q, k, v, log_alpha, beta,
initial_state)``:
  - NVIDIA CUDA (`torch.version.hip is None`): fused Triton kernels with
    auto-configured Windows MSVC/WinSDK build environment and fixed tile configs.
  - AMD ROCm (`torch.version.hip is not None`): lazy-dispatched native HIP C++
    kernels via sibling `fused_deltanet_hip.py` (`wy_solve_fwd_hip`,
    `inter_chunk_scan_fwd_hip`, `inter_chunk_scan_bwd_hip`, `wy_solve_bwd_hip`).
  - CPU / fallback: pure-PyTorch FP32 reference executing the exact same 4-stage
    mathematical decomposition.
"""
from __future__ import annotations

from contextlib import nullcontext
import glob
import importlib
import importlib.util
import logging
import os
from pathlib import Path
import shutil
import sys
import threading
from typing import Any

import torch
import torch.nn.functional as F

SUPPORTED_CHUNK_SIZES: tuple[int, ...] = (16, 32, 64)
SUPPORTED_HEAD_DIMS: tuple[int, ...] = (16, 32, 64, 128)

_LOGGER = logging.getLogger("orrery.fused_deltanet")
_ENV_LOCK = threading.Lock()
_ENV_CONFIGURED = False
_HIP_MOD_LOCK = threading.Lock()
_HIP_MOD_CACHE: Any = None
_HIP_MOD_ATTEMPTED = False
_HIP_IMPORT_ERROR: str | None = None
_TRITON_IMPORT_ERROR: str | None = None


def _ensure_windows_triton_msvc_env() -> None:
    """Populate VS2022 MSVC + Windows Kits 10 env vars and sanitize polluted CC/CXX on Windows."""
    global _ENV_CONFIGURED
    if os.name != "nt":
        return
    with _ENV_LOCK:
        cleared_compiler_cache = False
        valid_cc_names = {
            "cl",
            "cl.exe",
            "clang-cl",
            "clang-cl.exe",
            "gcc",
            "gcc.exe",
            "g++",
            "g++.exe",
            "clang",
            "clang.exe",
            "clang++",
            "clang++.exe",
            "tcc",
            "tcc.exe",
        }
        for var in ("CC", "CXX"):
            val = os.environ.get(var)
            if val:
                base = os.path.basename(val).lower()
                if base not in valid_cc_names or (not os.path.exists(val) and shutil.which(val) is None):
                    os.environ.pop(var, None)
                    cleared_compiler_cache = True

        if not _ENV_CONFIGURED:
            msvc_candidates: list[str] = []
            for pf in (r"C:\Program Files", r"C:\Program Files (x86)"):
                msvc_candidates.extend(
                    sorted(glob.glob(rf"{pf}\Microsoft Visual Studio\2022\*\VC\Tools\MSVC\*"))
                )
            for msvc_dir in reversed(msvc_candidates):
                bin_dir = os.path.join(msvc_dir, "bin", "Hostx64", "x64")
                inc_dir = os.path.join(msvc_dir, "include")
                lib_dir = os.path.join(msvc_dir, "lib", "x64")
                if (
                    os.path.isfile(os.path.join(bin_dir, "cl.exe"))
                    and os.path.isdir(inc_dir)
                    and os.path.isdir(lib_dir)
                ):
                    path_parts = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
                    if bin_dir not in path_parts:
                        os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
                    inc_parts = [p for p in os.environ.get("INCLUDE", "").split(os.pathsep) if p]
                    if inc_dir not in inc_parts:
                        inc_parts.insert(0, inc_dir)
                    os.environ["INCLUDE"] = os.pathsep.join(inc_parts)
                    lib_parts = [p for p in os.environ.get("LIB", "").split(os.pathsep) if p]
                    if lib_dir not in lib_parts:
                        lib_parts.insert(0, lib_dir)
                    os.environ["LIB"] = os.pathsep.join(lib_parts)
                    vc_dir = os.path.dirname(os.path.dirname(os.path.dirname(msvc_dir)))
                    os.environ.setdefault("VCINSTALLDIR", vc_dir + os.sep)
                    os.environ.setdefault("VCToolsVersion", os.path.basename(msvc_dir))
                    break

            sdk_root = r"C:\Program Files (x86)\Windows Kits\10"
            sdk_inc_root = os.path.join(sdk_root, "Include")
            if os.path.isdir(sdk_inc_root):
                for ver in reversed(sorted(os.listdir(sdk_inc_root))):
                    ucrt_inc = os.path.join(sdk_root, "Include", ver, "ucrt")
                    shared_inc = os.path.join(sdk_root, "Include", ver, "shared")
                    um_inc = os.path.join(sdk_root, "Include", ver, "um")
                    ucrt_lib = os.path.join(sdk_root, "Lib", ver, "ucrt", "x64")
                    um_lib = os.path.join(sdk_root, "Lib", ver, "um", "x64")
                    if os.path.isfile(os.path.join(ucrt_inc, "stdlib.h")) and os.path.isfile(
                        os.path.join(ucrt_lib, "ucrt.lib")
                    ):
                        inc_parts = [p for p in os.environ.get("INCLUDE", "").split(os.pathsep) if p]
                        for d in (ucrt_inc, shared_inc, um_inc):
                            if os.path.isdir(d) and d not in inc_parts:
                                inc_parts.append(d)
                        os.environ["INCLUDE"] = os.pathsep.join(inc_parts)
                        lib_parts = [p for p in os.environ.get("LIB", "").split(os.pathsep) if p]
                        for d in (ucrt_lib, um_lib):
                            if os.path.isdir(d) and d not in lib_parts:
                                lib_parts.append(d)
                        os.environ["LIB"] = os.pathsep.join(lib_parts)
                        os.environ.setdefault("WindowsSdkDir", sdk_root + os.sep)
                        os.environ.setdefault("WindowsSDKVersion", ver + os.sep)
                        break

            _ENV_CONFIGURED = True

        if cleared_compiler_cache:
            try:
                import triton.runtime.build as _tb

                if hasattr(_tb, "_find_compiler") and hasattr(_tb._find_compiler, "cache_clear"):
                    _tb._find_compiler.cache_clear()
            except Exception:
                pass


def _is_hip_runtime() -> bool:
    return getattr(torch.version, "hip", None) is not None


def _load_hip_backend(optional: bool = True) -> Any:
    global _HIP_MOD_CACHE, _HIP_MOD_ATTEMPTED, _HIP_IMPORT_ERROR
    if _HIP_MOD_CACHE is not None:
        return _HIP_MOD_CACHE
    with _HIP_MOD_LOCK:
        if _HIP_MOD_CACHE is not None:
            return _HIP_MOD_CACHE
        if _HIP_MOD_ATTEMPTED and optional:
            return None
        _HIP_MOD_ATTEMPTED = True

        if __package__:
            try:
                _HIP_MOD_CACHE = importlib.import_module(".fused_deltanet_hip", __package__)
                return _HIP_MOD_CACHE
            except Exception as exc:
                _HIP_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"

        local_file = Path(__file__).with_name("fused_deltanet_hip.py")
        if local_file.is_file():
            mod_name = f"{__package__}.fused_deltanet_hip" if __package__ else "_orrery_fused_deltanet_hip"
            cached = sys.modules.get(mod_name)
            if cached is not None and getattr(cached, "__file__", None) == str(local_file):
                _HIP_MOD_CACHE = cached
                return _HIP_MOD_CACHE
            spec = importlib.util.spec_from_file_location(mod_name, local_file)
            if spec is not None and spec.loader is not None:
                try:
                    mod = importlib.util.module_from_spec(spec)
                    sys.modules[mod_name] = mod
                    spec.loader.exec_module(mod)
                    _HIP_MOD_CACHE = mod
                    return _HIP_MOD_CACHE
                except Exception as exc:
                    _HIP_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"

        for name in ("orrery.fused_deltanet_hip", "fused_deltanet_hip"):
            try:
                _HIP_MOD_CACHE = importlib.import_module(name)
                return _HIP_MOD_CACHE
            except Exception as exc:
                _HIP_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"

        if not optional:
            raise ImportError(
                "ROCm/HIP fused GatedDeltaNet requires fused_deltanet_hip.py alongside fused_deltanet.py "
                f"(last error: {_HIP_IMPORT_ERROR!r})."
            )
        return None


_ensure_windows_triton_msvc_env()

try:
    if not _is_hip_runtime():
        import triton
        import triton.language as tl

        _HAS_TRITON = True
    else:
        triton = None  # type: ignore[assignment]
        tl = None  # type: ignore[assignment]
        _HAS_TRITON = False
except Exception as exc:
    _TRITON_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"
    _LOGGER.warning("Triton import failed (%s); Triton fused DeltaNet kernel unavailable.", _TRITON_IMPORT_ERROR)
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


def fused_deltanet_backend(device: torch.device | str | None = None) -> str:
    """Return active backend name for ``device``: ``'hip'``, ``'triton'``, or ``'torch_fallback'``."""
    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        if _is_hip_runtime():
            hip_mod = _load_hip_backend(optional=True)
            if hip_mod is not None and hip_mod.hip_backend_available():
                return "hip"
            return "torch_fallback"
        if _HAS_TRITON:
            return "triton"
    return "torch_fallback"


def fused_deltanet_available(device: torch.device | str | None = None) -> bool:
    """True when an accelerated GPU backend (Triton on CUDA or HIP on ROCm) is ready for ``device``."""
    return fused_deltanet_backend(device) in ("triton", "hip")


def require_accelerated_backend(device: torch.device | str | None = None) -> str:
    """Require an accelerated GPU backend (``'triton'`` or ``'hip'``) or raise ``RuntimeError``."""
    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backend = fused_deltanet_backend(dev)
    if backend in ("triton", "hip"):
        return backend
    detail = _HIP_IMPORT_ERROR if _is_hip_runtime() else _TRITON_IMPORT_ERROR
    raise RuntimeError(
        f"Explicit 'orrery_fused' DeltaNet backend requires 'triton' or 'hip' on device={dev!s}, "
        f"but resolved to {backend!r} (_HAS_TRITON={_HAS_TRITON}, import_error={detail!r})."
    )


def compute_state_index_stats(
    batch_size: int,
    num_heads: int,
    num_chunks: int,
    chunk_size: int,
    head_dim: int,
) -> dict[str, int | bool | str]:
    """Host offset-bounds helper verifying int64 Triton indexing for large state tensors."""
    bh = int(batch_size) * int(num_heads)
    bhn = bh * int(num_chunks)
    max_s_all_elems = bhn * int(head_dim) * int(head_dim)
    max_cd_elems = bhn * int(chunk_size) * int(head_dim)
    int32_max = (1 << 31) - 1
    return {
        "max_s_all_elems": max_s_all_elems,
        "max_cd_elems": max_cd_elems,
        "int32_max": int32_max,
        "exceeds_int32": bool(max_s_all_elems > int32_max or max_cd_elems > int32_max),
        "index_dtype": "int64",
    }


if _HAS_TRITON:

    @triton.jit
    def _precompute_vec_kernel(
        la_ptr,
        bc_ptr,
        qc_ptr,
        kc_ptr,
        vc_ptr,
        log_gamma_ptr,
        gamma_ptr,
        gamma_end_ptr,
        q_gamma_ptr,
        K_end_ptr,
        C: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        o_c = tl.arange(0, C).to(tl.int64)
        C_i64 = tl.full((), C, tl.int64)
        D_i64 = tl.full((), D, tl.int64)
        base_c = pid * C_i64
        base_cd = pid * (C_i64 * D_i64)
        la = tl.load(la_ptr + base_c + o_c).to(tl.float32)
        la = tl.maximum(tl.minimum(la, 0.0), -10000.0)

        lg = tl.cumsum(la, axis=0)
        gam = tl.exp(lg)
        lg_end = tl.sum(tl.where(o_c == (C - 1), lg, 0.0))
        gam_end = tl.exp(lg_end)
        k_end_scale = tl.exp(tl.minimum(lg_end - lg, 0.0))

        tl.store(log_gamma_ptr + base_c + o_c, lg)
        tl.store(gamma_ptr + base_c + o_c, gam)
        tl.store(gamma_end_ptr + pid, gam_end)

        for d_off in range(0, D, BLOCK_D):
            o_d = (d_off + tl.arange(0, BLOCK_D)).to(tl.int64)
            offs_cd = base_cd + o_c[:, None] * D_i64 + o_d[None, :]
            q_val = tl.load(qc_ptr + offs_cd).to(tl.float32)
            k_val = tl.load(kc_ptr + offs_cd).to(tl.float32)
            tl.store(q_gamma_ptr + offs_cd, q_val * gam[:, None])
            tl.store(K_end_ptr + offs_cd, k_val * k_end_scale[:, None])

    @triton.jit
    def _precompute_m_qk_kernel(
        log_gamma_ptr,
        bc_ptr,
        kk_ptr,
        qk_ptr,
        M_ptr,
        qk_decay_ptr,
        C: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        o = tl.arange(0, C).to(tl.int64)
        C_i64 = tl.full((), C, tl.int64)
        base_c = pid * C_i64
        base_cc = pid * (C_i64 * C_i64)
        lg = tl.load(log_gamma_ptr + base_c + o).to(tl.float32)
        b_i = tl.load(bc_ptr + base_c + o).to(tl.float32)

        diff = lg[:, None] - lg[None, :]
        m_tril = o[:, None] >= o[None, :]
        m_strict = o[:, None] > o[None, :]
        decay = tl.exp(tl.where(m_tril, diff, -1.0e9))
        decay_t = tl.where(m_tril, decay, 0.0)
        decay_s = tl.where(m_strict, decay, 0.0)

        offs_mat = base_cc + o[:, None] * C_i64 + o[None, :]
        kk = tl.load(kk_ptr + offs_mat).to(tl.float32)
        qk = tl.load(qk_ptr + offs_mat).to(tl.float32)

        tl.store(M_ptr + offs_mat, (b_i[:, None] * decay_s) * kk)
        tl.store(qk_decay_ptr + offs_mat, qk * decay_t)

    @triton.jit
    def _inv16_block(M_ptr, base_m, r0: tl.constexpr, C: tl.constexpr):
        o16 = tl.arange(0, 16).to(tl.int64)
        C_i64 = tl.full((), C, tl.int64)
        m_strict = o16[:, None] > o16[None, :]
        m_eye = o16[:, None] == o16[None, :]
        p_m = M_ptr + base_m + (r0 + o16[:, None]) * C_i64 + (r0 + o16[None, :])
        A = -tl.where(m_strict, tl.load(p_m).to(tl.float32), 0.0)
        for i in range(2, 16):
            row_i64 = tl.full((), r0 + i, tl.int64)
            row_a = -tl.load(M_ptr + base_m + row_i64 * C_i64 + (r0 + o16)).to(tl.float32)
            row_a = tl.where(o16 < i, row_a, 0.0)
            row_a = row_a + tl.sum(row_a[:, None] * A, axis=0)
            A = tl.where((o16 == i)[:, None], row_a[None, :], A)
        return A + tl.where(m_eye, 1.0, 0.0)

    @triton.jit
    def _load16_block(M_ptr, base_m, r0: tl.constexpr, c0: tl.constexpr, C: tl.constexpr):
        o16 = tl.arange(0, 16).to(tl.int64)
        C_i64 = tl.full((), C, tl.int64)
        p = M_ptr + base_m + (r0 + o16[:, None]) * C_i64 + (c0 + o16[None, :])
        return tl.load(p).to(tl.float32)

    @triton.jit
    def _wy_solve_fwd_kernel(
        M_ptr,
        K_ptr,
        V_ptr,
        bc_ptr,
        gamma_ptr,
        W_ptr,
        U0_ptr,
        C: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Kernel 1: Solve (I + M) [W | U0] = [diag(beta * gamma) K | diag(beta) V] in FP32."""
        pid = tl.program_id(0).to(tl.int64)
        C_i64 = tl.full((), C, tl.int64)
        D_i64 = tl.full((), D, tl.int64)
        base_m = pid * (C_i64 * C_i64)
        base_cd = pid * (C_i64 * D_i64)
        base_c = pid * C_i64
        o16 = tl.arange(0, 16).to(tl.int64)

        Ai0 = _inv16_block(M_ptr, base_m, 0, C)
        b0 = tl.load(bc_ptr + base_c + o16).to(tl.float32)
        bg0 = b0 * tl.load(gamma_ptr + base_c + o16).to(tl.float32)
        if C >= 32:
            Ai1 = _inv16_block(M_ptr, base_m, 16, C)
            M10 = _load16_block(M_ptr, base_m, 16, 0, C)
            b1 = tl.load(bc_ptr + base_c + 16 + o16).to(tl.float32)
            bg1 = b1 * tl.load(gamma_ptr + base_c + 16 + o16).to(tl.float32)
        if C == 64:
            Ai2 = _inv16_block(M_ptr, base_m, 32, C)
            Ai3 = _inv16_block(M_ptr, base_m, 48, C)
            M20 = _load16_block(M_ptr, base_m, 32, 0, C)
            M21 = _load16_block(M_ptr, base_m, 32, 16, C)
            M30 = _load16_block(M_ptr, base_m, 48, 0, C)
            M31 = _load16_block(M_ptr, base_m, 48, 16, C)
            M32 = _load16_block(M_ptr, base_m, 48, 32, C)
            b2 = tl.load(bc_ptr + base_c + 32 + o16).to(tl.float32)
            bg2 = b2 * tl.load(gamma_ptr + base_c + 32 + o16).to(tl.float32)
            b3 = tl.load(bc_ptr + base_c + 48 + o16).to(tl.float32)
            bg3 = b3 * tl.load(gamma_ptr + base_c + 48 + o16).to(tl.float32)

        for d_off in range(0, D, BLOCK_D):
            offs_d = (d_off + tl.arange(0, BLOCK_D)).to(tl.int64)
            # Solve W = (I + M)^{-1} (bc * gamma * K)
            rw0 = tl.load(K_ptr + base_cd + o16[:, None] * D_i64 + offs_d[None, :]).to(tl.float32) * bg0[:, None]
            w0 = tl.dot(Ai0, rw0, input_precision="ieee")
            tl.store(W_ptr + base_cd + o16[:, None] * D_i64 + offs_d[None, :], w0)

            ru0 = tl.load(V_ptr + base_cd + o16[:, None] * D_i64 + offs_d[None, :]).to(tl.float32) * b0[:, None]
            u0 = tl.dot(Ai0, ru0, input_precision="ieee")
            tl.store(U0_ptr + base_cd + o16[:, None] * D_i64 + offs_d[None, :], u0)

            if C >= 32:
                rw1 = tl.load(K_ptr + base_cd + (16 + o16[:, None]) * D_i64 + offs_d[None, :]).to(tl.float32) * bg1[:, None]
                rw1 = rw1 - tl.dot(M10, w0, input_precision="ieee")
                w1 = tl.dot(Ai1, rw1, input_precision="ieee")
                tl.store(W_ptr + base_cd + (16 + o16[:, None]) * D_i64 + offs_d[None, :], w1)

                ru1 = tl.load(V_ptr + base_cd + (16 + o16[:, None]) * D_i64 + offs_d[None, :]).to(tl.float32) * b1[:, None]
                ru1 = ru1 - tl.dot(M10, u0, input_precision="ieee")
                u1 = tl.dot(Ai1, ru1, input_precision="ieee")
                tl.store(U0_ptr + base_cd + (16 + o16[:, None]) * D_i64 + offs_d[None, :], u1)

            if C == 64:
                rw2 = tl.load(K_ptr + base_cd + (32 + o16[:, None]) * D_i64 + offs_d[None, :]).to(tl.float32) * bg2[:, None]
                rw2 = rw2 - tl.dot(M20, w0, input_precision="ieee") - tl.dot(M21, w1, input_precision="ieee")
                w2 = tl.dot(Ai2, rw2, input_precision="ieee")
                tl.store(W_ptr + base_cd + (32 + o16[:, None]) * D_i64 + offs_d[None, :], w2)

                ru2 = tl.load(V_ptr + base_cd + (32 + o16[:, None]) * D_i64 + offs_d[None, :]).to(tl.float32) * b2[:, None]
                ru2 = ru2 - tl.dot(M20, u0, input_precision="ieee") - tl.dot(M21, u1, input_precision="ieee")
                u2 = tl.dot(Ai2, ru2, input_precision="ieee")
                tl.store(U0_ptr + base_cd + (32 + o16[:, None]) * D_i64 + offs_d[None, :], u2)

                rw3 = tl.load(K_ptr + base_cd + (48 + o16[:, None]) * D_i64 + offs_d[None, :]).to(tl.float32) * bg3[:, None]
                rw3 = (
                    rw3
                    - tl.dot(M30, w0, input_precision="ieee")
                    - tl.dot(M31, w1, input_precision="ieee")
                    - tl.dot(M32, w2, input_precision="ieee")
                )
                w3 = tl.dot(Ai3, rw3, input_precision="ieee")
                tl.store(W_ptr + base_cd + (48 + o16[:, None]) * D_i64 + offs_d[None, :], w3)

                ru3 = tl.load(V_ptr + base_cd + (48 + o16[:, None]) * D_i64 + offs_d[None, :]).to(tl.float32) * b3[:, None]
                ru3 = (
                    ru3
                    - tl.dot(M30, u0, input_precision="ieee")
                    - tl.dot(M31, u1, input_precision="ieee")
                    - tl.dot(M32, u2, input_precision="ieee")
                )
                u3 = tl.dot(Ai3, ru3, input_precision="ieee")
                tl.store(U0_ptr + base_cd + (48 + o16[:, None]) * D_i64 + offs_d[None, :], u3)

    @triton.jit
    def _wy_solve_bwd_kernel(
        M_ptr,
        dW_ptr,
        dU0_ptr,
        drhs_w_ptr,
        drhs_u_ptr,
        C: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Kernel 4: Solve (I + M)^T [GW | GU0] = [dW | dU0] by back-substitution in FP32."""
        pid = tl.program_id(0).to(tl.int64)
        C_i64 = tl.full((), C, tl.int64)
        D_i64 = tl.full((), D, tl.int64)
        base_m = pid * (C_i64 * C_i64)
        base_cd = pid * (C_i64 * D_i64)
        o16 = tl.arange(0, 16).to(tl.int64)

        Ai0T = tl.trans(_inv16_block(M_ptr, base_m, 0, C))
        if C >= 32:
            Ai1T = tl.trans(_inv16_block(M_ptr, base_m, 16, C))
            M10T = tl.trans(_load16_block(M_ptr, base_m, 16, 0, C))
        if C == 64:
            Ai2T = tl.trans(_inv16_block(M_ptr, base_m, 32, C))
            Ai3T = tl.trans(_inv16_block(M_ptr, base_m, 48, C))
            M20T = tl.trans(_load16_block(M_ptr, base_m, 32, 0, C))
            M21T = tl.trans(_load16_block(M_ptr, base_m, 32, 16, C))
            M30T = tl.trans(_load16_block(M_ptr, base_m, 48, 0, C))
            M31T = tl.trans(_load16_block(M_ptr, base_m, 48, 16, C))
            M32T = tl.trans(_load16_block(M_ptr, base_m, 48, 32, C))

        for d_off in range(0, D, BLOCK_D):
            offs_d = (d_off + tl.arange(0, BLOCK_D)).to(tl.int64)
            if C == 16:
                dw0 = tl.load(dW_ptr + base_cd + o16[:, None] * D_i64 + offs_d[None, :]).to(tl.float32)
                gw0 = tl.dot(Ai0T, dw0, input_precision="ieee")
                tl.store(drhs_w_ptr + base_cd + o16[:, None] * D_i64 + offs_d[None, :], gw0)

                du0 = tl.load(dU0_ptr + base_cd + o16[:, None] * D_i64 + offs_d[None, :]).to(tl.float32)
                gu0 = tl.dot(Ai0T, du0, input_precision="ieee")
                tl.store(drhs_u_ptr + base_cd + o16[:, None] * D_i64 + offs_d[None, :], gu0)
            elif C == 32:
                dw1 = tl.load(dW_ptr + base_cd + (16 + o16[:, None]) * D_i64 + offs_d[None, :]).to(tl.float32)
                gw1 = tl.dot(Ai1T, dw1, input_precision="ieee")
                tl.store(drhs_w_ptr + base_cd + (16 + o16[:, None]) * D_i64 + offs_d[None, :], gw1)
                dw0 = tl.load(dW_ptr + base_cd + o16[:, None] * D_i64 + offs_d[None, :]).to(tl.float32)
                dw0 = dw0 - tl.dot(M10T, gw1, input_precision="ieee")
                gw0 = tl.dot(Ai0T, dw0, input_precision="ieee")
                tl.store(drhs_w_ptr + base_cd + o16[:, None] * D_i64 + offs_d[None, :], gw0)

                du1 = tl.load(dU0_ptr + base_cd + (16 + o16[:, None]) * D_i64 + offs_d[None, :]).to(tl.float32)
                gu1 = tl.dot(Ai1T, du1, input_precision="ieee")
                tl.store(drhs_u_ptr + base_cd + (16 + o16[:, None]) * D_i64 + offs_d[None, :], gu1)
                du0 = tl.load(dU0_ptr + base_cd + o16[:, None] * D_i64 + offs_d[None, :]).to(tl.float32)
                du0 = du0 - tl.dot(M10T, gu1, input_precision="ieee")
                gu0 = tl.dot(Ai0T, du0, input_precision="ieee")
                tl.store(drhs_u_ptr + base_cd + o16[:, None] * D_i64 + offs_d[None, :], gu0)
            else:
                dw3 = tl.load(dW_ptr + base_cd + (48 + o16[:, None]) * D_i64 + offs_d[None, :]).to(tl.float32)
                gw3 = tl.dot(Ai3T, dw3, input_precision="ieee")
                tl.store(drhs_w_ptr + base_cd + (48 + o16[:, None]) * D_i64 + offs_d[None, :], gw3)
                dw2 = tl.load(dW_ptr + base_cd + (32 + o16[:, None]) * D_i64 + offs_d[None, :]).to(tl.float32)
                dw2 = dw2 - tl.dot(M32T, gw3, input_precision="ieee")
                gw2 = tl.dot(Ai2T, dw2, input_precision="ieee")
                tl.store(drhs_w_ptr + base_cd + (32 + o16[:, None]) * D_i64 + offs_d[None, :], gw2)
                dw1 = tl.load(dW_ptr + base_cd + (16 + o16[:, None]) * D_i64 + offs_d[None, :]).to(tl.float32)
                dw1 = dw1 - tl.dot(M21T, gw2, input_precision="ieee") - tl.dot(M31T, gw3, input_precision="ieee")
                gw1 = tl.dot(Ai1T, dw1, input_precision="ieee")
                tl.store(drhs_w_ptr + base_cd + (16 + o16[:, None]) * D_i64 + offs_d[None, :], gw1)
                dw0 = tl.load(dW_ptr + base_cd + o16[:, None] * D_i64 + offs_d[None, :]).to(tl.float32)
                dw0 = (
                    dw0
                    - tl.dot(M10T, gw1, input_precision="ieee")
                    - tl.dot(M20T, gw2, input_precision="ieee")
                    - tl.dot(M30T, gw3, input_precision="ieee")
                )
                gw0 = tl.dot(Ai0T, dw0, input_precision="ieee")
                tl.store(drhs_w_ptr + base_cd + o16[:, None] * D_i64 + offs_d[None, :], gw0)

                du3 = tl.load(dU0_ptr + base_cd + (48 + o16[:, None]) * D_i64 + offs_d[None, :]).to(tl.float32)
                gu3 = tl.dot(Ai3T, du3, input_precision="ieee")
                tl.store(drhs_u_ptr + base_cd + (48 + o16[:, None]) * D_i64 + offs_d[None, :], gu3)
                du2 = tl.load(dU0_ptr + base_cd + (32 + o16[:, None]) * D_i64 + offs_d[None, :]).to(tl.float32)
                du2 = du2 - tl.dot(M32T, gu3, input_precision="ieee")
                gu2 = tl.dot(Ai2T, du2, input_precision="ieee")
                tl.store(drhs_u_ptr + base_cd + (32 + o16[:, None]) * D_i64 + offs_d[None, :], gu2)
                du1 = tl.load(dU0_ptr + base_cd + (16 + o16[:, None]) * D_i64 + offs_d[None, :]).to(tl.float32)
                du1 = du1 - tl.dot(M21T, gu2, input_precision="ieee") - tl.dot(M31T, gu3, input_precision="ieee")
                gu1 = tl.dot(Ai1T, du1, input_precision="ieee")
                tl.store(drhs_u_ptr + base_cd + (16 + o16[:, None]) * D_i64 + offs_d[None, :], gu1)
                du0 = tl.load(dU0_ptr + base_cd + o16[:, None] * D_i64 + offs_d[None, :]).to(tl.float32)
                du0 = (
                    du0
                    - tl.dot(M10T, gu1, input_precision="ieee")
                    - tl.dot(M20T, gu2, input_precision="ieee")
                    - tl.dot(M30T, gu3, input_precision="ieee")
                )
                gu0 = tl.dot(Ai0T, du0, input_precision="ieee")
                tl.store(drhs_u_ptr + base_cd + o16[:, None] * D_i64 + offs_d[None, :], gu0)

    @triton.jit
    def _inter_chunk_scan_fwd_kernel(
        W_ptr,
        U0_ptr,
        K_end_ptr,
        gamma_end_ptr,
        S0_ptr,
        S_all_ptr,
        U_all_ptr,
        S_final_ptr,
        N,
        C: tl.constexpr,
        D: tl.constexpr,
        BV: tl.constexpr,
    ):
        """Kernel 2: Fused inter-chunk recurrent scan in FP32 SRAM across c = 0..N-1."""
        bh = tl.program_id(0).to(tl.int64)
        v_tile = tl.program_id(1).to(tl.int64)
        N_i64 = tl.zeros((), dtype=tl.int64) + N
        C_i64 = tl.full((), C, tl.int64)
        D_i64 = tl.full((), D, tl.int64)
        BV_i64 = tl.full((), BV, tl.int64)
        stride_s = D_i64 * D_i64
        stride_cd = C_i64 * D_i64

        offs_k = tl.arange(0, D).to(tl.int64)
        offs_v = v_tile * BV_i64 + tl.arange(0, BV).to(tl.int64)
        offs_c = tl.arange(0, C).to(tl.int64)
        s_offs = offs_k[:, None] * D_i64 + offs_v[None, :]
        cd_k_offs = offs_c[:, None] * D_i64 + offs_k[None, :]
        cd_v_offs = offs_c[:, None] * D_i64 + offs_v[None, :]

        S = tl.load(S0_ptr + bh * stride_s + s_offs).to(tl.float32)

        for c in range(0, N):
            chunk_idx = bh * N_i64 + c
            tl.store(S_all_ptr + chunk_idx * stride_s + s_offs, S)

            W_c = tl.load(W_ptr + chunk_idx * stride_cd + cd_k_offs).to(tl.float32)
            U0_c = tl.load(U0_ptr + chunk_idx * stride_cd + cd_v_offs).to(tl.float32)
            U_c = U0_c - tl.dot(W_c, S, input_precision="ieee")
            tl.store(U_all_ptr + chunk_idx * stride_cd + cd_v_offs, U_c)

            K_end_c = tl.load(K_end_ptr + chunk_idx * stride_cd + cd_k_offs).to(tl.float32)
            g_c = tl.load(gamma_end_ptr + chunk_idx).to(tl.float32)
            S = g_c * S + tl.dot(tl.trans(K_end_c), U_c, input_precision="ieee")

        tl.store(S_final_ptr + bh * stride_s + s_offs, S)

    @triton.jit
    def _inter_chunk_scan_bwd_kernel(
        W_ptr,
        K_end_ptr,
        gamma_end_ptr,
        S_all_ptr,
        dS_from_O_ptr,
        dU_from_O_ptr,
        dS_final_ptr,
        dU_ptr,
        dS_next_all_ptr,
        dgamma_partial_ptr,
        dS0_ptr,
        N,
        num_v_tiles: tl.constexpr,
        C: tl.constexpr,
        D: tl.constexpr,
        BV: tl.constexpr,
    ):
        """Kernel 3: Reverse inter-chunk scan across c = N-1..0 in FP32 SRAM."""
        bh = tl.program_id(0).to(tl.int64)
        v_tile = tl.program_id(1).to(tl.int64)
        N_i64 = tl.zeros((), dtype=tl.int64) + N
        num_v_tiles_i64 = tl.full((), num_v_tiles, tl.int64)
        C_i64 = tl.full((), C, tl.int64)
        D_i64 = tl.full((), D, tl.int64)
        BV_i64 = tl.full((), BV, tl.int64)
        stride_s = D_i64 * D_i64
        stride_cd = C_i64 * D_i64

        offs_k = tl.arange(0, D).to(tl.int64)
        offs_v = v_tile * BV_i64 + tl.arange(0, BV).to(tl.int64)
        offs_c = tl.arange(0, C).to(tl.int64)
        s_offs = offs_k[:, None] * D_i64 + offs_v[None, :]
        cd_k_offs = offs_c[:, None] * D_i64 + offs_k[None, :]
        cd_v_offs = offs_c[:, None] * D_i64 + offs_v[None, :]

        gS = tl.load(dS_final_ptr + bh * stride_s + s_offs).to(tl.float32)

        for rev_c in range(0, N):
            c = N_i64 - 1 - rev_c
            chunk_idx = bh * N_i64 + c
            tl.store(dS_next_all_ptr + chunk_idx * stride_s + s_offs, gS)

            S_c = tl.load(S_all_ptr + chunk_idx * stride_s + s_offs).to(tl.float32)
            dg_c = tl.sum(gS * S_c)
            tl.store(dgamma_partial_ptr + (bh * num_v_tiles_i64 + v_tile) * N_i64 + c, dg_c)

            dU_o_c = tl.load(dU_from_O_ptr + chunk_idx * stride_cd + cd_v_offs).to(tl.float32)
            K_end_c = tl.load(K_end_ptr + chunk_idx * stride_cd + cd_k_offs).to(tl.float32)
            dU_c = dU_o_c + tl.dot(K_end_c, gS, input_precision="ieee")
            tl.store(dU_ptr + chunk_idx * stride_cd + cd_v_offs, dU_c)

            W_c = tl.load(W_ptr + chunk_idx * stride_cd + cd_k_offs).to(tl.float32)
            dS_o_c = tl.load(dS_from_O_ptr + chunk_idx * stride_s + s_offs).to(tl.float32)
            g_c = tl.load(gamma_end_ptr + chunk_idx).to(tl.float32)
            gS = dS_o_c + g_c * gS - tl.dot(tl.trans(W_c), dU_c, input_precision="ieee")

        tl.store(dS0_ptr + bh * stride_s + s_offs, gS)


# ---------------------------------------------------------------------------
# Pure-PyTorch CPU / fallback primitives matching the exact 4-kernel contract
# ---------------------------------------------------------------------------


def _wy_solve_fwd_torch(M: torch.Tensor, rhs_wu: torch.Tensor) -> torch.Tensor:
    C = M.shape[-1]
    eye = torch.eye(C, device=M.device, dtype=torch.float32)
    return torch.linalg.solve_triangular(eye + M, rhs_wu, upper=False, unitriangular=True)


def _wy_solve_bwd_torch(M: torch.Tensor, dSolved_wu: torch.Tensor) -> torch.Tensor:
    C = M.shape[-1]
    eye = torch.eye(C, device=M.device, dtype=torch.float32)
    return torch.linalg.solve_triangular(eye + M.transpose(-1, -2), dSolved_wu, upper=True, unitriangular=True)


def _inter_chunk_scan_fwd_torch(
    W: torch.Tensor,
    U0: torch.Tensor,
    K_end: torch.Tensor,
    gamma_end: torch.Tensor,
    S0: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bh, N, C, D = W.shape
    S_all = torch.empty((bh, N, D, D), device=W.device, dtype=torch.float32)
    U_all = torch.empty((bh, N, C, D), device=W.device, dtype=torch.float32)
    S = S0.float().clone()
    for c in range(N):
        S_all[:, c] = S
        U_c = U0[:, c] - torch.matmul(W[:, c], S)
        U_all[:, c] = U_c
        S = gamma_end[:, c].reshape(bh, 1, 1) * S + torch.matmul(K_end[:, c].transpose(-1, -2), U_c)
    return S_all, U_all, S


def _inter_chunk_scan_bwd_torch(
    W: torch.Tensor,
    K_end: torch.Tensor,
    gamma_end: torch.Tensor,
    S_all: torch.Tensor,
    dS_from_O: torch.Tensor,
    dU_from_O: torch.Tensor,
    dS_final: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bh, N, C, D = W.shape
    dU = torch.empty((bh, N, C, D), device=W.device, dtype=torch.float32)
    dS_next_all = torch.empty((bh, N, D, D), device=W.device, dtype=torch.float32)
    dgamma_end = torch.empty((bh, N), device=W.device, dtype=torch.float32)
    gS = dS_final.float().clone()
    for c in range(N - 1, -1, -1):
        dS_next_all[:, c] = gS
        dgamma_end[:, c] = (gS * S_all[:, c]).sum(dim=(-2, -1))
        dU_c = dU_from_O[:, c] + torch.matmul(K_end[:, c], gS)
        dU[:, c] = dU_c
        gS = dS_from_O[:, c] + gamma_end[:, c].reshape(bh, 1, 1) * gS - torch.matmul(W[:, c].transpose(-1, -2), dU_c)
    return dU, dS_next_all, dgamma_end, gS


def _pad_and_chunk_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_alpha: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int,
    mm_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    bsz, heads, seq_len, dim = q.shape
    C = chunk_size
    pad = (C - (seq_len % C)) % C
    qm = q.to(mm_dtype).contiguous()
    km = k.to(mm_dtype).contiguous()
    vm = v.to(mm_dtype).contiguous()
    laf = log_alpha.float().clamp(min=-1.0e4, max=0.0).contiguous()
    bf = beta.float().contiguous()
    if pad > 0:
        qm = F.pad(qm, (0, 0, 0, pad))
        km = F.pad(km, (0, 0, 0, pad))
        vm = F.pad(vm, (0, 0, 0, pad))
        laf = F.pad(laf, (0, pad), value=0.0)
        bf = F.pad(bf, (0, pad), value=0.0)
    T_pad = seq_len + pad
    N = T_pad // C
    BH = bsz * heads
    return (
        qm.reshape(BH, N, C, dim),
        km.reshape(BH, N, C, dim),
        vm.reshape(BH, N, C, dim),
        laf.reshape(BH, N, C),
        bf.reshape(BH, N, C),
        N,
        T_pad,
    )


def _chunk_masks(C: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        tril_mask = torch.ones(C, C, device=device, dtype=torch.bool).tril(diagonal=0)
        strict_tril = torch.ones(C, C, device=device, dtype=torch.bool).tril(diagonal=-1)
    return tril_mask, strict_tril


def _precompute_torch_chunk_terms(
    qc: torch.Tensor,
    kc: torch.Tensor,
    vc: torch.Tensor,
    la: torch.Tensor,
    bc: torch.Tensor,
    mm_dtype: torch.dtype,
    need_outputs: bool = True,
) -> dict[str, torch.Tensor]:
    BH, N, C, D = qc.shape
    tril_mask, strict_tril = _chunk_masks(C, qc.device)
    log_gamma = torch.cumsum(la, dim=-1)
    gamma = torch.exp(log_gamma)
    diff = log_gamma.unsqueeze(-1) - log_gamma.unsqueeze(-2)
    decay_tril = torch.exp(diff.masked_fill(~tril_mask, -1.0e9)) * tril_mask
    decay_strict = decay_tril * strict_tril
    kc_f = kc.float()
    kk = torch.matmul(kc_f, kc_f.transpose(-1, -2))
    M = (bc.unsqueeze(-1) * decay_strict) * kk
    log_gamma_end = log_gamma[..., -1:]
    gamma_end = torch.exp(log_gamma_end.squeeze(-1)).contiguous()
    k_end_scale = torch.exp((log_gamma_end - log_gamma).clamp(max=0.0))
    K_end = (k_end_scale.unsqueeze(-1) * kc_f).contiguous()
    res: dict[str, torch.Tensor] = {
        "log_gamma": log_gamma,
        "gamma": gamma,
        "decay_tril": decay_tril,
        "decay_strict": decay_strict,
        "kk": kk,
        "M": M,
        "gamma_end": gamma_end,
        "k_end_scale": k_end_scale,
        "K_end": K_end,
    }
    if need_outputs:
        rhs_w = (bc * gamma).unsqueeze(-1) * kc_f
        rhs_u = bc.unsqueeze(-1) * vc.float()
        res["rhs_wu"] = torch.cat([rhs_w, rhs_u], dim=-1).reshape(BH * N, C, 2 * D).contiguous()
        res["q_gamma"] = qc * gamma.to(mm_dtype).unsqueeze(-1)
        qk = torch.matmul(qc, kc.transpose(-1, -2))
        res["qk_decay"] = qk * decay_tril.to(mm_dtype)
    return res


def _triton_scan_launch_params(C: int, D: int) -> tuple[int, int, int, int]:
    BV = 32 if D >= 64 else D
    num_v_tiles = D // BV
    num_warps = 8 if D >= 64 else 4
    num_stages = 1 if (C == 64 and D >= 64) else 2
    return BV, num_v_tiles, num_warps, num_stages


def _triton_precompute(
    qc: torch.Tensor,
    kc: torch.Tensor,
    vc: torch.Tensor,
    la: torch.Tensor,
    bc: torch.Tensor,
    mm_dtype: torch.dtype,
    need_qk_and_m: bool = True,
    return_kk: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    BH, N, C, D = qc.shape
    BHN = BH * N
    dev = qc.device
    log_gamma = torch.empty((BHN, C), device=dev, dtype=torch.float32)
    gamma = torch.empty((BHN, C), device=dev, dtype=torch.float32)
    gamma_end = torch.empty((BH, N), device=dev, dtype=torch.float32)
    q_gamma = torch.empty((BH, N, C, D), device=dev, dtype=mm_dtype)
    K_end = torch.empty((BH, N, C, D), device=dev, dtype=torch.float32)

    _precompute_vec_kernel[(BHN,)](
        la.reshape(BHN, C),
        bc.reshape(BHN, C),
        qc.reshape(BHN, C, D),
        kc.reshape(BHN, C, D),
        vc.reshape(BHN, C, D),
        log_gamma,
        gamma,
        gamma_end.reshape(-1),
        q_gamma.reshape(BHN, C, D),
        K_end.reshape(BHN, C, D),
        C=C,
        D=D,
        BLOCK_D=min(D, 64),
        num_warps=4,
    )

    if not need_qk_and_m:
        return log_gamma.reshape(BH, N, C), gamma.reshape(BH, N, C), gamma_end, q_gamma, K_end, None, None, None

    kc_f = kc.float()
    kk = torch.matmul(kc_f, kc_f.transpose(-1, -2))
    qk = torch.matmul(qc, kc.transpose(-1, -2))
    M = torch.empty((BHN, C, C), device=dev, dtype=torch.float32)
    qk_decay = torch.empty((BH, N, C, C), device=dev, dtype=mm_dtype)
    _precompute_m_qk_kernel[(BHN,)](
        log_gamma,
        bc.reshape(BHN, C),
        kk.reshape(BHN, C, C),
        qk.reshape(BHN, C, C),
        M,
        qk_decay.reshape(BHN, C, C),
        C=C,
        num_warps=4,
    )
    del qk
    if not return_kk:
        del kk
        kk_ret = None
    else:
        kk_ret = kk
    return log_gamma.reshape(BH, N, C), gamma.reshape(BH, N, C), gamma_end, q_gamma, K_end, M, qk_decay, kk_ret


def _forward_core(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_alpha: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    chunk_size: int,
    output_final_state: bool,
    require_accelerated: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.dtype, str]:
    dev = q.device
    bsz, heads, seq_len, dim = q.shape
    backend = require_accelerated_backend(dev) if require_accelerated else fused_deltanet_backend(dev)
    amp_ctx = torch.amp.autocast("cuda", enabled=False) if dev.type == "cuda" else nullcontext()

    with amp_ctx:
        mm_dtype = torch.bfloat16 if (dev.type == "cuda" and q.dtype == torch.bfloat16) else torch.float32
        qc, kc, vc, la, bc, N, T_pad = _pad_and_chunk_inputs(q, k, v, log_alpha, beta, chunk_size, mm_dtype)
        BH = bsz * heads
        BHN = BH * N
        C = chunk_size
        S0_flat = (
            torch.zeros((BH, dim, dim), device=dev, dtype=torch.float32)
            if initial_state is None
            else initial_state.float().reshape(BH, dim, dim).contiguous()
        )

        if backend == "triton":
            if not _ENV_CONFIGURED:
                _ensure_windows_triton_msvc_env()
            _, gamma, gamma_end, q_gamma, K_end, M_flat, qk_decay, _ = _triton_precompute(
                qc, kc, vc, la, bc, mm_dtype, need_qk_and_m=True
            )
            assert M_flat is not None and qk_decay is not None
            W = torch.empty((BH, N, C, dim), device=dev, dtype=torch.float32)
            U0 = torch.empty((BH, N, C, dim), device=dev, dtype=torch.float32)
            _wy_solve_fwd_kernel[(BHN,)](
                M_flat,
                kc.reshape(BHN, C, dim),
                vc.reshape(BHN, C, dim),
                bc.reshape(BHN, C),
                gamma.reshape(BHN, C),
                W.reshape(BHN, C, dim),
                U0.reshape(BHN, C, dim),
                C=C,
                D=dim,
                BLOCK_D=min(dim, 64),
                num_warps=4,
            )
            del M_flat, gamma, kc, vc, la, bc

            BV, num_v_tiles, num_warps, num_stages = _triton_scan_launch_params(C, dim)
            S_all = torch.empty((BH, N, dim, dim), device=dev, dtype=torch.float32)
            U_all = torch.empty((BH, N, C, dim), device=dev, dtype=torch.float32)
            S_final = torch.empty((BH, dim, dim), device=dev, dtype=torch.float32)
            _inter_chunk_scan_fwd_kernel[(BH, num_v_tiles)](
                W,
                U0,
                K_end,
                gamma_end,
                S0_flat,
                S_all,
                U_all,
                S_final,
                N=N,
                C=C,
                D=dim,
                BV=BV,
                num_warps=num_warps,
                num_stages=num_stages,
            )
            del W, U0, K_end, gamma_end, S0_flat
        elif backend == "hip":
            hip_mod = _load_hip_backend(optional=False)
            terms = _precompute_torch_chunk_terms(qc, kc, vc, la, bc, mm_dtype, need_outputs=True)
            q_gamma = terms["q_gamma"]
            qk_decay = terms["qk_decay"]
            K_end = terms["K_end"]
            gamma_end = terms["gamma_end"]
            M_flat = terms["M"].reshape(BHN, C, C).contiguous()
            solved_wu = hip_mod.wy_solve_fwd_hip(M_flat, terms["rhs_wu"])
            del terms, M_flat, qc, kc, vc, la, bc
            solved_4d = solved_wu.reshape(BH, N, C, 2 * dim)
            W = solved_4d[..., :dim].contiguous()
            U0 = solved_4d[..., dim:].contiguous()
            del solved_wu, solved_4d
            S_all, U_all, S_final = hip_mod.inter_chunk_scan_fwd_hip(W, U0, K_end, gamma_end, S0_flat)
            del W, U0, K_end, gamma_end, S0_flat
        else:
            terms = _precompute_torch_chunk_terms(qc, kc, vc, la, bc, mm_dtype, need_outputs=True)
            q_gamma = terms["q_gamma"]
            qk_decay = terms["qk_decay"]
            K_end = terms["K_end"]
            gamma_end = terms["gamma_end"]
            M_flat = terms["M"].reshape(BHN, C, C).contiguous()
            solved_wu = _wy_solve_fwd_torch(M_flat, terms["rhs_wu"])
            del terms, M_flat, qc, kc, vc, la, bc
            solved_4d = solved_wu.reshape(BH, N, C, 2 * dim)
            W = solved_4d[..., :dim].contiguous()
            U0 = solved_4d[..., dim:].contiguous()
            del solved_wu, solved_4d
            S_all, U_all, S_final = _inter_chunk_scan_fwd_torch(W, U0, K_end, gamma_end, S0_flat)
            del W, U0, K_end, gamma_end, S0_flat

        O_chunks = torch.matmul(q_gamma, S_all.to(mm_dtype))
        del q_gamma, S_all
        O_chunks.add_(torch.matmul(qk_decay, U_all.to(mm_dtype)))
        del qk_decay, U_all
        out = O_chunks.reshape(bsz, heads, T_pad, dim)[:, :, :seq_len, :].to(q.dtype).contiguous()
        del O_chunks
        final_state = S_final.reshape(bsz, heads, dim, dim).contiguous() if output_final_state else None
        del S_final
    return out, final_state, mm_dtype, backend


def _backward_core(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_alpha: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    grad_out: torch.Tensor | None,
    grad_final_state: torch.Tensor | None,
    *,
    chunk_size: int,
    backend: str,
    mm_dtype: torch.dtype,
    has_initial_state: bool,
    initial_state_dtype: torch.dtype,
    needs_input_grad: tuple[bool, ...],
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    need_q, need_k, need_v, need_la, need_b, need_s0 = needs_input_grad[:6]
    if not any((need_q, need_k, need_v, need_la, need_b, need_s0)):
        return None, None, None, None, None, None

    dev = q.device
    bsz, heads, seq_len, dim = q.shape
    C = chunk_size
    pad = (C - (seq_len % C)) % C
    T_pad = seq_len + pad
    N = T_pad // C
    BH = bsz * heads
    BHN = BH * N

    amp_ctx = torch.amp.autocast("cuda", enabled=False) if dev.type == "cuda" else nullcontext()
    with amp_ctx:
        qc, kc, vc, la, bc, N, T_pad = _pad_and_chunk_inputs(q, k, v, log_alpha, beta, C, mm_dtype)
        tril_mask, strict_tril = _chunk_masks(C, dev)
        S0_flat = (
            torch.zeros((BH, dim, dim), device=dev, dtype=torch.float32)
            if initial_state is None
            else initial_state.float().reshape(BH, dim, dim).contiguous()
        )

        if grad_out is None:
            dO_mm = torch.zeros((BH, N, C, dim), device=dev, dtype=mm_dtype)
        else:
            g_o = grad_out.to(mm_dtype).contiguous()
            if pad > 0:
                g_o = F.pad(g_o, (0, 0, 0, pad))
            dO_mm = g_o.reshape(BH, N, C, dim)

        if grad_final_state is None or grad_final_state.numel() == 0:
            dS_final = torch.zeros((BH, dim, dim), device=dev, dtype=torch.float32)
        else:
            dS_final = grad_final_state.float().reshape(BH, dim, dim).contiguous()

        # Recompute per-chunk states (W, U0, S_all, U_all) in backward instead of retaining
        # O(B * H * N * D^2) FP32 activations across layers, and aggressively release
        # intermediate [BH, N, C, C] / [BH, N, D, D] buffers between phases (K8).
        if backend == "triton":
            if not _ENV_CONFIGURED:
                _ensure_windows_triton_msvc_env()
            log_gamma, gamma, gamma_end, q_gamma, K_end, M_flat, qk_decay, _ = _triton_precompute(
                qc, kc, vc, la, bc, mm_dtype, need_qk_and_m=True, return_kk=False
            )
            assert M_flat is not None and qk_decay is not None
            k_end_scale = torch.exp((log_gamma[..., -1:] - log_gamma).clamp(max=0.0))
            W = torch.empty((BH, N, C, dim), device=dev, dtype=torch.float32)
            U0 = torch.empty((BH, N, C, dim), device=dev, dtype=torch.float32)
            _wy_solve_fwd_kernel[(BHN,)](
                M_flat,
                kc.reshape(BHN, C, dim),
                vc.reshape(BHN, C, dim),
                bc.reshape(BHN, C),
                gamma.reshape(BHN, C),
                W.reshape(BHN, C, dim),
                U0.reshape(BHN, C, dim),
                C=C,
                D=dim,
                BLOCK_D=min(dim, 64),
                num_warps=4,
            )
            BV, num_v_tiles, num_warps, num_stages = _triton_scan_launch_params(C, dim)
            S_all = torch.empty((BH, N, dim, dim), device=dev, dtype=torch.float32)
            U_all = torch.empty((BH, N, C, dim), device=dev, dtype=torch.float32)
            S_final_recomp = torch.empty((BH, dim, dim), device=dev, dtype=torch.float32)
            _inter_chunk_scan_fwd_kernel[(BH, num_v_tiles)](
                W,
                U0,
                K_end,
                gamma_end,
                S0_flat,
                S_all,
                U_all,
                S_final_recomp,
                N=N,
                C=C,
                D=dim,
                BV=BV,
                num_warps=num_warps,
                num_stages=num_stages,
            )
            del S_final_recomp, S0_flat
        else:
            log_gamma = torch.cumsum(la, dim=-1)
            gamma = torch.exp(log_gamma)
            diff = log_gamma.unsqueeze(-1) - log_gamma.unsqueeze(-2)
            decay_tril = torch.exp(diff.masked_fill(~tril_mask, -1.0e9)) * tril_mask
            del diff
            decay_strict = decay_tril * strict_tril
            kc_f_tmp = kc.float()
            M_flat = ((bc.unsqueeze(-1) * decay_strict) * torch.matmul(kc_f_tmp, kc_f_tmp.transpose(-1, -2))).reshape(
                BHN, C, C
            ).contiguous()
            del decay_strict
            log_gamma_end = log_gamma[..., -1:]
            gamma_end = torch.exp(log_gamma_end.squeeze(-1)).contiguous()
            k_end_scale = torch.exp((log_gamma_end - log_gamma).clamp(max=0.0))
            K_end = (k_end_scale.unsqueeze(-1) * kc_f_tmp).contiguous()
            q_gamma = qc * gamma.to(mm_dtype).unsqueeze(-1)
            qk_decay = torch.matmul(qc, kc.transpose(-1, -2)) * decay_tril.to(mm_dtype)
            del decay_tril
            rhs_w = (bc * gamma).unsqueeze(-1) * kc_f_tmp
            rhs_u = bc.unsqueeze(-1) * vc.float()
            del kc_f_tmp
            rhs_wu = torch.cat([rhs_w, rhs_u], dim=-1).reshape(BHN, C, 2 * dim).contiguous()
            del rhs_w, rhs_u
            if backend == "hip":
                hip_mod = _load_hip_backend(optional=False)
                solved_wu = hip_mod.wy_solve_fwd_hip(M_flat, rhs_wu)
            else:
                solved_wu = _wy_solve_fwd_torch(M_flat, rhs_wu)
            del rhs_wu
            solved_4d = solved_wu.reshape(BH, N, C, 2 * dim)
            W = solved_4d[..., :dim].contiguous()
            U0 = solved_4d[..., dim:].contiguous()
            del solved_wu, solved_4d
            if backend == "hip":
                S_all, U_all, _ = hip_mod.inter_chunk_scan_fwd_hip(W, U0, K_end, gamma_end, S0_flat)
            else:
                S_all, U_all, _ = _inter_chunk_scan_fwd_torch(W, U0, K_end, gamma_end, S0_flat)
            del S0_flat

        S_all_mm = S_all.to(mm_dtype)
        dS_from_O = torch.matmul(q_gamma.transpose(-1, -2), dO_mm).float().contiguous()
        dq_gamma = torch.matmul(dO_mm, S_all_mm.transpose(-1, -2)).float()
        del q_gamma, S_all_mm

        U_all_mm = U_all.to(mm_dtype)
        dU_from_O = torch.matmul(qk_decay.transpose(-1, -2), dO_mm).float().contiguous()
        dqk_decay = torch.matmul(dO_mm, U_all_mm.transpose(-1, -2)).float()
        del qk_decay, U_all_mm, dO_mm

        if backend == "triton":
            dU0 = torch.empty((BH, N, C, dim), device=dev, dtype=torch.float32)
            dS_next_all = torch.empty((BH, N, dim, dim), device=dev, dtype=torch.float32)
            dgamma_partial = torch.empty((BH, num_v_tiles, N), device=dev, dtype=torch.float32)
            dS0_flat = torch.empty((BH, dim, dim), device=dev, dtype=torch.float32)
            _inter_chunk_scan_bwd_kernel[(BH, num_v_tiles)](
                W,
                K_end,
                gamma_end,
                S_all,
                dS_from_O,
                dU_from_O,
                dS_final,
                dU0,
                dS_next_all,
                dgamma_partial,
                dS0_flat,
                N=N,
                num_v_tiles=num_v_tiles,
                C=C,
                D=dim,
                BV=BV,
                num_warps=num_warps,
                num_stages=num_stages,
            )
            del dS_from_O, dU_from_O, dS_final, K_end
            dgamma_end = dgamma_partial.sum(dim=1) if num_v_tiles > 1 else dgamma_partial.squeeze(1)
            del dgamma_partial

            dW = -torch.matmul(dU0, S_all.transpose(-1, -2)).contiguous()
            del S_all
            dK_end = torch.matmul(U_all, dS_next_all.transpose(-1, -2))
            del U_all, dS_next_all

            drhs_w = torch.empty((BH, N, C, dim), device=dev, dtype=torch.float32)
            drhs_u = torch.empty((BH, N, C, dim), device=dev, dtype=torch.float32)
            _wy_solve_bwd_kernel[(BHN,)](
                M_flat,
                dW.reshape(BHN, C, dim),
                dU0.reshape(BHN, C, dim),
                drhs_w.reshape(BHN, C, dim),
                drhs_u.reshape(BHN, C, dim),
                C=C,
                D=dim,
                BLOCK_D=min(dim, 64),
                num_warps=4,
            )
            del M_flat, dW, dU0
            dM = -(
                torch.matmul(drhs_w, W.transpose(-1, -2)) + torch.matmul(drhs_u, U0.transpose(-1, -2))
            ) * strict_tril
            del W, U0
        elif backend == "hip":
            hip_mod = _load_hip_backend(optional=False)
            dU0, dS_next_all, dgamma_end, dS0_flat = hip_mod.inter_chunk_scan_bwd_hip(
                W.contiguous(),
                K_end.contiguous(),
                gamma_end.contiguous(),
                S_all.contiguous(),
                dS_from_O.contiguous(),
                dU_from_O.contiguous(),
                dS_final.contiguous(),
            )
            del dS_from_O, dU_from_O, dS_final, K_end
            dW = -torch.matmul(dU0, S_all.transpose(-1, -2))
            del S_all
            dK_end = torch.matmul(U_all, dS_next_all.transpose(-1, -2))
            del U_all, dS_next_all
            dSolved_wu = torch.cat([dW, dU0], dim=-1).reshape(BHN, C, 2 * dim).contiguous()
            del dW, dU0
            G_wu = hip_mod.wy_solve_bwd_hip(M_flat, dSolved_wu)
            del M_flat, dSolved_wu
            G_4d = G_wu.reshape(BH, N, C, 2 * dim)
            drhs_w = G_4d[..., :dim].contiguous()
            drhs_u = G_4d[..., dim:].contiguous()
            solved_wu = torch.cat([W, U0], dim=-1).reshape(BHN, C, 2 * dim)
            del W, U0, G_4d
            dM = -torch.matmul(G_wu, solved_wu.transpose(-1, -2)).reshape(BH, N, C, C) * strict_tril
            del G_wu, solved_wu
        else:
            dU0, dS_next_all, dgamma_end, dS0_flat = _inter_chunk_scan_bwd_torch(
                W, K_end, gamma_end, S_all, dS_from_O, dU_from_O, dS_final
            )
            del dS_from_O, dU_from_O, dS_final, K_end
            dW = -torch.matmul(dU0, S_all.transpose(-1, -2))
            del S_all
            dK_end = torch.matmul(U_all, dS_next_all.transpose(-1, -2))
            del U_all, dS_next_all
            dSolved_wu = torch.cat([dW, dU0], dim=-1).reshape(BHN, C, 2 * dim).contiguous()
            del dW, dU0
            G_wu = _wy_solve_bwd_torch(M_flat, dSolved_wu)
            del M_flat, dSolved_wu
            G_4d = G_wu.reshape(BH, N, C, 2 * dim)
            drhs_w = G_4d[..., :dim].contiguous()
            drhs_u = G_4d[..., dim:].contiguous()
            solved_wu = torch.cat([W, U0], dim=-1).reshape(BHN, C, 2 * dim)
            del W, U0, G_4d
            dM = -torch.matmul(G_wu, solved_wu.transpose(-1, -2)).reshape(BH, N, C, C) * strict_tril
            del G_wu, solved_wu

        # Chain rule back to (q, k, v, log_alpha, beta, initial_state) in bounded chunk blocks
        # along N so no full [BH, N, C, C] temporaries accumulate across the sequence (K8).
        dqc = torch.empty((BH, N, C, dim), device=dev, dtype=torch.float32) if need_q else None
        dkc = torch.empty((BH, N, C, dim), device=dev, dtype=torch.float32) if need_k else None
        dvc = torch.empty((BH, N, C, dim), device=dev, dtype=torch.float32) if need_v else None
        dlog_gamma = torch.empty((BH, N, C), device=dev, dtype=torch.float32) if need_la else None
        d_log_k_end_scale_sum = torch.empty((BH, N), device=dev, dtype=torch.float32) if need_la else None
        dbeta_c = torch.empty((BH, N, C), device=dev, dtype=torch.float32) if need_b else None

        block_n = min(N, 32)
        for n0 in range(0, N, block_n):
            n1 = min(N, n0 + block_n)
            s = slice(n0, n1)

            lg_s = log_gamma[:, s]
            diff_s = lg_s.unsqueeze(-1) - lg_s.unsqueeze(-2)
            d_tril_s = torch.exp(diff_s.masked_fill(~tril_mask, -1.0e9)) * tril_mask
            d_strict_s = d_tril_s * strict_tril
            dqk_dec_s = dqk_decay[:, s]
            dM_s = dM[:, s]
            bc_s = bc[:, s]
            gamma_s = gamma[:, s]
            qc_s = qc[:, s]
            kc_s = kc[:, s]

            if need_q and dqc is not None:
                dqk_mm_s = (dqk_dec_s * d_tril_s).to(mm_dtype)
                dqc[:, s] = dq_gamma[:, s] * gamma_s.unsqueeze(-1) + torch.matmul(dqk_mm_s, kc_s).float()

            need_k_terms = need_k or need_la or need_b
            kc_f_s = kc_s.float() if need_k_terms else None
            need_kk = need_la or need_b
            kk_s = torch.matmul(kc_f_s, kc_f_s.transpose(-1, -2)) if need_kk and kc_f_s is not None else None

            if need_k and dkc is not None and kc_f_s is not None:
                dkk_s = dM_s * (bc_s.unsqueeze(-1) * d_strict_s)
                dkk_sym_s = dkk_s + dkk_s.transpose(-1, -2)
                dqk_mm_k_s = (dqk_dec_s * d_tril_s).to(mm_dtype)
                dkc[:, s] = (
                    torch.matmul(dqk_mm_k_s.transpose(-1, -2), qc_s).float()
                    + dK_end[:, s] * k_end_scale[:, s].unsqueeze(-1)
                    + torch.matmul(dkk_sym_s, kc_f_s)
                    + drhs_w[:, s] * (bc_s * gamma_s).unsqueeze(-1)
                )

            if need_v and dvc is not None:
                dvc[:, s] = drhs_u[:, s] * bc_s.unsqueeze(-1)

            if need_la and dlog_gamma is not None and d_log_k_end_scale_sum is not None and kc_f_s is not None and kk_s is not None:
                qk_s = torch.matmul(qc_s, kc_s.transpose(-1, -2)).float()
                ddecay_tril_s = dqk_dec_s * qk_s
                ddecay_strict_s = dM_s * bc_s.unsqueeze(-1) * kk_s
                d_log_decay_s = ((ddecay_tril_s * d_tril_s) + (ddecay_strict_s * d_strict_s)) * strict_tril
                dgamma_s = (dq_gamma[:, s] * qc_s.float()).sum(dim=-1) + (drhs_w[:, s] * kc_f_s).sum(dim=-1) * bc_s
                d_log_k_end_scale_s = (dK_end[:, s] * kc_f_s).sum(dim=-1) * k_end_scale[:, s]
                dlog_gamma[:, s] = (
                    dgamma_s * gamma_s
                    + (d_log_decay_s.sum(dim=-1) - d_log_decay_s.sum(dim=-2))
                    - d_log_k_end_scale_s
                )
                d_log_k_end_scale_sum[:, s] = d_log_k_end_scale_s.sum(dim=-1)

            if need_b and dbeta_c is not None and kc_f_s is not None and kk_s is not None:
                dbeta_c[:, s] = (
                    (dM_s * d_strict_s * kk_s).sum(dim=-1)
                    + (drhs_w[:, s] * kc_f_s).sum(dim=-1) * gamma_s
                    + (drhs_u[:, s] * vc[:, s].float()).sum(dim=-1)
                )

        del dqk_decay, dM, dq_gamma, dK_end, drhs_w, drhs_u

        dq_out: torch.Tensor | None = None
        if need_q and dqc is not None:
            dq_out = dqc.reshape(bsz, heads, T_pad, dim)[:, :, :seq_len, :].to(q.dtype).contiguous()
            del dqc

        dk_out: torch.Tensor | None = None
        if need_k and dkc is not None:
            dk_out = dkc.reshape(bsz, heads, T_pad, dim)[:, :, :seq_len, :].to(k.dtype).contiguous()
            del dkc

        dv_out: torch.Tensor | None = None
        if need_v and dvc is not None:
            dv_out = dvc.reshape(bsz, heads, T_pad, dim)[:, :, :seq_len, :].to(v.dtype).contiguous()
            del dvc

        dla_out: torch.Tensor | None = None
        if need_la and dlog_gamma is not None and d_log_k_end_scale_sum is not None:
            dlog_gamma[..., -1] = dlog_gamma[..., -1] + dgamma_end * gamma_end + d_log_k_end_scale_sum
            del d_log_k_end_scale_sum
            dlog_a = torch.flip(torch.cumsum(torch.flip(dlog_gamma, (-1,)), dim=-1), (-1,))
            del dlog_gamma
            dla_raw = dlog_a.reshape(bsz, heads, T_pad)[:, :, :seq_len].to(log_alpha.dtype)
            dla_out = torch.where((log_alpha < -1.0e4) | (log_alpha > 0.0), 0.0, dla_raw).contiguous()

        dbeta_out: torch.Tensor | None = None
        if need_b and dbeta_c is not None:
            dbeta_out = dbeta_c.reshape(bsz, heads, T_pad)[:, :, :seq_len].to(beta.dtype).contiguous()
            del dbeta_c

        dS0_out: torch.Tensor | None = None
        if need_s0 and has_initial_state:
            dS0_out = dS0_flat.reshape(bsz, heads, dim, dim).to(initial_state_dtype).contiguous()

    return dq_out, dk_out, dv_out, dla_out, dbeta_out, dS0_out


def _restore_transposed_grad_layout(grad: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Restore transposed [B, H, T, ...] input layout after custom_op backward returns contiguous tensors."""
    if not ref.is_contiguous() and ref.ndim >= 3 and ref.transpose(1, 2).is_contiguous():
        return grad.transpose(1, 2).contiguous().transpose(1, 2)
    return grad


class FusedChunkwiseGatedDeltaNetFn(torch.autograd.Function):
    """Exact differentiable chunkwise-WY + fused SRAM scan GatedDeltaNet operator."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        log_alpha: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor | None,
        chunk_size: int,
        output_final_state: bool,
        require_accelerated: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        out, final_state, mm_dtype, backend = _forward_core(
            q,
            k,
            v,
            log_alpha,
            beta,
            initial_state,
            int(chunk_size),
            bool(output_final_state),
            bool(require_accelerated),
        )
        if initial_state is not None:
            ctx.save_for_backward(q, k, v, log_alpha, beta, initial_state)
        else:
            ctx.save_for_backward(q, k, v, log_alpha, beta)
        ctx.chunk_size = int(chunk_size)
        ctx.backend = backend
        ctx.mm_dtype = mm_dtype
        ctx.has_initial_state = initial_state is not None
        ctx.initial_state_dtype = initial_state.dtype if initial_state is not None else torch.float32
        return out, final_state

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor | None, grad_final_state: torch.Tensor | None):
        saved = ctx.saved_tensors
        q, k, v, log_alpha, beta = saved[:5]
        initial_state = saved[5] if ctx.has_initial_state else None
        dq, dk, dv, dla, db, dS0 = _backward_core(
            q,
            k,
            v,
            log_alpha,
            beta,
            initial_state,
            grad_out,
            grad_final_state,
            chunk_size=ctx.chunk_size,
            backend=ctx.backend,
            mm_dtype=ctx.mm_dtype,
            has_initial_state=ctx.has_initial_state,
            initial_state_dtype=ctx.initial_state_dtype,
            needs_input_grad=ctx.needs_input_grad[:6],
        )
        return dq, dk, dv, dla, db, dS0, None, None, None


_HAS_CUSTOM_OP = False
if hasattr(torch.library, "custom_op"):
    if not hasattr(getattr(torch.ops, "orrery", None), "fused_chunkwise_gated_deltanet_bwd"):

        @torch.library.custom_op(
            "orrery::fused_chunkwise_gated_deltanet_bwd",
            mutates_args=(),
            schema=(
                "(Tensor q, Tensor k, Tensor v, Tensor log_alpha, Tensor beta, "
                "Tensor? initial_state, Tensor? grad_out, Tensor? grad_final_state, "
                "int chunk_size, bool need_q, bool need_k, bool need_v, "
                "bool need_la, bool need_b, bool need_s0) "
                "-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)"
            ),
        )
        def _orrery_fused_gdn_bwd_op(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            log_alpha: torch.Tensor,
            beta: torch.Tensor,
            initial_state: torch.Tensor | None,
            grad_out: torch.Tensor | None,
            grad_final_state: torch.Tensor | None,
            chunk_size: int,
            need_q: bool,
            need_k: bool,
            need_v: bool,
            need_la: bool,
            need_b: bool,
            need_s0: bool,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            mm_dtype = torch.bfloat16 if (q.device.type == "cuda" and q.dtype == torch.bfloat16) else torch.float32
            backend = fused_deltanet_backend(q.device)
            has_s0 = initial_state is not None
            s0_dtype = initial_state.dtype if initial_state is not None else torch.float32
            dq, dk, dv, dla, db, dS0 = _backward_core(
                q,
                k,
                v,
                log_alpha,
                beta,
                initial_state,
                grad_out,
                grad_final_state,
                chunk_size=int(chunk_size),
                backend=backend,
                mm_dtype=mm_dtype,
                has_initial_state=has_s0,
                initial_state_dtype=s0_dtype,
                needs_input_grad=(need_q, need_k, need_v, need_la, need_b, need_s0),
            )
            empty = torch.empty((0,), device=q.device, dtype=torch.float32)
            return (
                dq if dq is not None else empty,
                dk if dk is not None else empty,
                dv if dv is not None else empty,
                dla if dla is not None else empty,
                db if db is not None else empty,
                dS0 if dS0 is not None else empty,
            )

        @_orrery_fused_gdn_bwd_op.register_fake
        def _orrery_fused_gdn_bwd_fake(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            log_alpha: torch.Tensor,
            beta: torch.Tensor,
            initial_state: torch.Tensor | None,
            grad_out: torch.Tensor | None,
            grad_final_state: torch.Tensor | None,
            chunk_size: int,
            need_q: bool,
            need_k: bool,
            need_v: bool,
            need_la: bool,
            need_b: bool,
            need_s0: bool,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            empty = torch.empty((0,), device=q.device, dtype=torch.float32)
            return (
                torch.empty(q.shape, device=q.device, dtype=q.dtype) if need_q else empty,
                torch.empty(k.shape, device=k.device, dtype=k.dtype) if need_k else empty,
                torch.empty(v.shape, device=v.device, dtype=v.dtype) if need_v else empty,
                torch.empty(log_alpha.shape, device=log_alpha.device, dtype=log_alpha.dtype) if need_la else empty,
                torch.empty(beta.shape, device=beta.device, dtype=beta.dtype) if need_b else empty,
                (
                    torch.empty(initial_state.shape, device=initial_state.device, dtype=initial_state.dtype)
                    if (need_s0 and initial_state is not None)
                    else empty
                ),
            )

    if not hasattr(getattr(torch.ops, "orrery", None), "fused_chunkwise_gated_deltanet"):

        @torch.library.custom_op(
            "orrery::fused_chunkwise_gated_deltanet",
            mutates_args=(),
            schema=(
                "(Tensor q, Tensor k, Tensor v, Tensor log_alpha, Tensor beta, "
                "Tensor? initial_state=None, int chunk_size=64, "
                "bool output_final_state=False, bool require_accelerated=False) -> (Tensor, Tensor)"
            ),
        )
        def _orrery_fused_gdn_op(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            log_alpha: torch.Tensor,
            beta: torch.Tensor,
            initial_state: torch.Tensor | None = None,
            chunk_size: int = 64,
            output_final_state: bool = False,
            require_accelerated: bool = False,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            out, sf, _, _ = _forward_core(
                q,
                k,
                v,
                log_alpha,
                beta,
                initial_state,
                int(chunk_size),
                bool(output_final_state),
                bool(require_accelerated),
            )
            if sf is None:
                sf = torch.empty((0,), device=q.device, dtype=torch.float32)
            return out, sf

        @_orrery_fused_gdn_op.register_fake
        def _orrery_fused_gdn_fake(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            log_alpha: torch.Tensor,
            beta: torch.Tensor,
            initial_state: torch.Tensor | None = None,
            chunk_size: int = 64,
            output_final_state: bool = False,
            require_accelerated: bool = False,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
            if output_final_state:
                bsz, heads, _, dim = q.shape
                sf = torch.empty((bsz, heads, dim, dim), device=q.device, dtype=torch.float32)
            else:
                sf = torch.empty((0,), device=q.device, dtype=torch.float32)
            return out, sf

        def _orrery_fused_gdn_setup(ctx, inputs, output):
            q, k, v, log_alpha, beta, initial_state, chunk_size, output_final_state, _ = inputs
            if initial_state is not None:
                ctx.save_for_backward(q, k, v, log_alpha, beta, initial_state)
            else:
                ctx.save_for_backward(q, k, v, log_alpha, beta)
            ctx.chunk_size = int(chunk_size)
            ctx.output_final_state = bool(output_final_state)
            ctx.has_initial_state = initial_state is not None

        def _orrery_fused_gdn_bwd(ctx, grad_out, grad_final_state):
            saved = ctx.saved_tensors
            q, k, v, log_alpha, beta = saved[:5]
            initial_state = saved[5] if ctx.has_initial_state else None
            nig = tuple(ctx.needs_input_grad)
            need_q = bool(nig[0]) if len(nig) > 0 else False
            need_k = bool(nig[1]) if len(nig) > 1 else False
            need_v = bool(nig[2]) if len(nig) > 2 else False
            need_la = bool(nig[3]) if len(nig) > 3 else False
            need_b = bool(nig[4]) if len(nig) > 4 else False
            need_s0 = bool(nig[5]) if (ctx.has_initial_state and len(nig) > 5) else False
            dq, dk, dv, dla, db, dS0 = torch.ops.orrery.fused_chunkwise_gated_deltanet_bwd(
                q,
                k,
                v,
                log_alpha,
                beta,
                initial_state,
                grad_out,
                grad_final_state if ctx.output_final_state else None,
                ctx.chunk_size,
                need_q,
                need_k,
                need_v,
                need_la,
                need_b,
                need_s0,
            )
            full_grads = (
                _restore_transposed_grad_layout(dq, q) if need_q else None,
                _restore_transposed_grad_layout(dk, k) if need_k else None,
                _restore_transposed_grad_layout(dv, v) if need_v else None,
                _restore_transposed_grad_layout(dla, log_alpha) if need_la else None,
                _restore_transposed_grad_layout(db, beta) if need_b else None,
                dS0 if (need_s0 and ctx.has_initial_state) else None,
                None,
                None,
                None,
            )
            return full_grads[: len(nig)]

        _orrery_fused_gdn_op.register_autograd(_orrery_fused_gdn_bwd, setup_context=_orrery_fused_gdn_setup)
    _HAS_CUSTOM_OP = True


def fused_chunkwise_gated_deltanet(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_alpha: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    chunk_size: int = 64,
    output_final_state: bool = False,
    *,
    require_accelerated: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fused chunkwise-WY GatedDeltaNet over ``[B, H, T, D]`` sequences.

    Args:
        q: ``[B, H, T, D]`` L2-normalized queries.
        k: ``[B, H, T, D]`` L2-normalized keys.
        v: ``[B, H, T, D]`` values.
        log_alpha: ``[B, H, T]`` FP32 log-decay gates (``<= 0``).
        beta: ``[B, H, T]`` FP32 write gates.
        initial_state: Optional ``[B, H, D, D]`` FP32 initial matrix state.
        chunk_size: Chunk size in ``{16, 32, 64}``.
        output_final_state: Whether to return the final FP32 state ``[B, H, D, D]``.
        require_accelerated: Raise ``RuntimeError`` if neither Triton nor HIP is available.

    Returns:
        ``(out [B, H, T, D], final_state [B, H, D, D] | None)``.
    """
    if q.ndim != 4 or k.shape != q.shape or v.shape != q.shape:
        raise ValueError(f"Expected 4D q, k, v with matching shapes, got q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}")
    bsz, heads, seq_len, dim = q.shape
    if log_alpha.shape != (bsz, heads, seq_len) or beta.shape != (bsz, heads, seq_len):
        raise ValueError(
            f"Expected log_alpha and beta shape {(bsz, heads, seq_len)}, "
            f"got log_alpha={tuple(log_alpha.shape)}, beta={tuple(beta.shape)}"
        )
    if initial_state is not None and initial_state.shape != (bsz, heads, dim, dim):
        raise ValueError(
            f"Expected initial_state shape {(bsz, heads, dim, dim)}, got {tuple(initial_state.shape)}"
        )
    if chunk_size not in SUPPORTED_CHUNK_SIZES:
        raise ValueError(f"chunk_size must be in {SUPPORTED_CHUNK_SIZES}, got {chunk_size}")
    if dim not in SUPPORTED_HEAD_DIMS:
        raise ValueError(f"head_dim must be in {SUPPORTED_HEAD_DIMS}, got {dim}")

    if bsz == 0 or heads == 0 or seq_len == 0:
        if require_accelerated and not (hasattr(torch, "compiler") and torch.compiler.is_compiling()):
            require_accelerated_backend(q.device)
        empty_out = q.new_empty(q.shape)
        if not output_final_state:
            return empty_out, None
        final_s = (
            initial_state.float().clone()
            if initial_state is not None
            else torch.zeros((bsz, heads, dim, dim), device=q.device, dtype=torch.float32)
        )
        return empty_out, final_s

    if _HAS_CUSTOM_OP and hasattr(torch, "compiler") and torch.compiler.is_compiling():
        out, sf = torch.ops.orrery.fused_chunkwise_gated_deltanet(
            q,
            k,
            v,
            log_alpha,
            beta,
            initial_state,
            int(chunk_size),
            bool(output_final_state),
            bool(require_accelerated),
        )
        return out, (sf if output_final_state else None)

    return FusedChunkwiseGatedDeltaNetFn.apply(
        q,
        k,
        v,
        log_alpha,
        beta,
        initial_state,
        int(chunk_size),
        bool(output_final_state),
        bool(require_accelerated),
    )


__all__ = [
    "FusedChunkwiseGatedDeltaNetFn",
    "SUPPORTED_CHUNK_SIZES",
    "SUPPORTED_HEAD_DIMS",
    "_TRITON_IMPORT_ERROR",
    "compute_state_index_stats",
    "fused_chunkwise_gated_deltanet",
    "fused_deltanet_available",
    "fused_deltanet_backend",
    "require_accelerated_backend",
]
