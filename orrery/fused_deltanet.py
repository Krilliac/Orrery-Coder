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

_ENV_LOCK = threading.Lock()
_ENV_CONFIGURED = False
_HIP_MOD_LOCK = threading.Lock()
_HIP_MOD_CACHE: Any = None
_HIP_MOD_ATTEMPTED = False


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
    global _HIP_MOD_CACHE, _HIP_MOD_ATTEMPTED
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
            except ImportError:
                pass

        local_file = Path(__file__).with_name("fused_deltanet_hip.py")
        if local_file.is_file():
            mod_name = f"{__package__}.fused_deltanet_hip" if __package__ else "_orrery_fused_deltanet_hip"
            cached = sys.modules.get(mod_name)
            if cached is not None and getattr(cached, "__file__", None) == str(local_file):
                _HIP_MOD_CACHE = cached
                return _HIP_MOD_CACHE
            spec = importlib.util.spec_from_file_location(mod_name, local_file)
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                sys.modules[mod_name] = mod
                spec.loader.exec_module(mod)
                _HIP_MOD_CACHE = mod
                return _HIP_MOD_CACHE

        for name in ("orrery.fused_deltanet_hip", "fused_deltanet_hip"):
            try:
                _HIP_MOD_CACHE = importlib.import_module(name)
                return _HIP_MOD_CACHE
            except ImportError:
                pass

        if not optional:
            raise ImportError(
                "ROCm/HIP fused GatedDeltaNet requires fused_deltanet_hip.py alongside fused_deltanet.py."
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
except Exception:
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
        pid = tl.program_id(0)
        o_c = tl.arange(0, C)
        la = tl.load(la_ptr + pid * C + o_c).to(tl.float32)
        la = tl.minimum(la, 0.0)

        lg = tl.cumsum(la, axis=0)
        gam = tl.exp(lg)
        lg_end = tl.sum(tl.where(o_c == (C - 1), lg, 0.0))
        gam_end = tl.exp(lg_end)
        k_end_scale = tl.exp(tl.minimum(lg_end - lg, 0.0))

        tl.store(log_gamma_ptr + pid * C + o_c, lg)
        tl.store(gamma_ptr + pid * C + o_c, gam)
        tl.store(gamma_end_ptr + pid, gam_end)

        for d_off in range(0, D, BLOCK_D):
            o_d = d_off + tl.arange(0, BLOCK_D)
            offs_cd = pid * (C * D) + o_c[:, None] * D + o_d[None, :]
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
        pid = tl.program_id(0)
        o = tl.arange(0, C)
        lg = tl.load(log_gamma_ptr + pid * C + o).to(tl.float32)
        b_i = tl.load(bc_ptr + pid * C + o).to(tl.float32)

        diff = lg[:, None] - lg[None, :]
        m_tril = o[:, None] >= o[None, :]
        m_strict = o[:, None] > o[None, :]
        decay = tl.exp(tl.where(m_tril, diff, -1.0e9))
        decay_t = tl.where(m_tril, decay, 0.0)
        decay_s = tl.where(m_strict, decay, 0.0)

        offs_mat = pid * (C * C) + o[:, None] * C + o[None, :]
        kk = tl.load(kk_ptr + offs_mat).to(tl.float32)
        qk = tl.load(qk_ptr + offs_mat).to(tl.float32)

        tl.store(M_ptr + offs_mat, (b_i[:, None] * decay_s) * kk)
        tl.store(qk_decay_ptr + offs_mat, qk * decay_t)

    @triton.jit
    def _inv16_block(M_ptr, base_m, r0: tl.constexpr, C: tl.constexpr):
        o16 = tl.arange(0, 16)
        m_strict = o16[:, None] > o16[None, :]
        m_eye = o16[:, None] == o16[None, :]
        p_m = M_ptr + base_m + (r0 + o16[:, None]) * C + (r0 + o16[None, :])
        A = -tl.where(m_strict, tl.load(p_m).to(tl.float32), 0.0)
        for i in range(2, 16):
            row_a = -tl.load(M_ptr + base_m + (r0 + i) * C + (r0 + o16)).to(tl.float32)
            row_a = tl.where(o16 < i, row_a, 0.0)
            row_a = row_a + tl.sum(row_a[:, None] * A, axis=0)
            A = tl.where((o16 == i)[:, None], row_a[None, :], A)
        return A + tl.where(m_eye, 1.0, 0.0)

    @triton.jit
    def _load16_block(M_ptr, base_m, r0: tl.constexpr, c0: tl.constexpr, C: tl.constexpr):
        o16 = tl.arange(0, 16)
        p = M_ptr + base_m + (r0 + o16[:, None]) * C + (c0 + o16[None, :])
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
        pid = tl.program_id(0)
        base_m = pid * (C * C)
        base_cd = pid * (C * D)
        base_c = pid * C
        o16 = tl.arange(0, 16)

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
            offs_d = d_off + tl.arange(0, BLOCK_D)
            # Solve W = (I + M)^{-1} (bc * gamma * K)
            rw0 = tl.load(K_ptr + base_cd + o16[:, None] * D + offs_d[None, :]).to(tl.float32) * bg0[:, None]
            w0 = tl.dot(Ai0, rw0, input_precision="ieee")
            tl.store(W_ptr + base_cd + o16[:, None] * D + offs_d[None, :], w0)

            ru0 = tl.load(V_ptr + base_cd + o16[:, None] * D + offs_d[None, :]).to(tl.float32) * b0[:, None]
            u0 = tl.dot(Ai0, ru0, input_precision="ieee")
            tl.store(U0_ptr + base_cd + o16[:, None] * D + offs_d[None, :], u0)

            if C >= 32:
                rw1 = tl.load(K_ptr + base_cd + (16 + o16[:, None]) * D + offs_d[None, :]).to(tl.float32) * bg1[:, None]
                rw1 = rw1 - tl.dot(M10, w0, input_precision="ieee")
                w1 = tl.dot(Ai1, rw1, input_precision="ieee")
                tl.store(W_ptr + base_cd + (16 + o16[:, None]) * D + offs_d[None, :], w1)

                ru1 = tl.load(V_ptr + base_cd + (16 + o16[:, None]) * D + offs_d[None, :]).to(tl.float32) * b1[:, None]
                ru1 = ru1 - tl.dot(M10, u0, input_precision="ieee")
                u1 = tl.dot(Ai1, ru1, input_precision="ieee")
                tl.store(U0_ptr + base_cd + (16 + o16[:, None]) * D + offs_d[None, :], u1)

            if C == 64:
                rw2 = tl.load(K_ptr + base_cd + (32 + o16[:, None]) * D + offs_d[None, :]).to(tl.float32) * bg2[:, None]
                rw2 = rw2 - tl.dot(M20, w0, input_precision="ieee") - tl.dot(M21, w1, input_precision="ieee")
                w2 = tl.dot(Ai2, rw2, input_precision="ieee")
                tl.store(W_ptr + base_cd + (32 + o16[:, None]) * D + offs_d[None, :], w2)

                ru2 = tl.load(V_ptr + base_cd + (32 + o16[:, None]) * D + offs_d[None, :]).to(tl.float32) * b2[:, None]
                ru2 = ru2 - tl.dot(M20, u0, input_precision="ieee") - tl.dot(M21, u1, input_precision="ieee")
                u2 = tl.dot(Ai2, ru2, input_precision="ieee")
                tl.store(U0_ptr + base_cd + (32 + o16[:, None]) * D + offs_d[None, :], u2)

                rw3 = tl.load(K_ptr + base_cd + (48 + o16[:, None]) * D + offs_d[None, :]).to(tl.float32) * bg3[:, None]
                rw3 = (
                    rw3
                    - tl.dot(M30, w0, input_precision="ieee")
                    - tl.dot(M31, w1, input_precision="ieee")
                    - tl.dot(M32, w2, input_precision="ieee")
                )
                w3 = tl.dot(Ai3, rw3, input_precision="ieee")
                tl.store(W_ptr + base_cd + (48 + o16[:, None]) * D + offs_d[None, :], w3)

                ru3 = tl.load(V_ptr + base_cd + (48 + o16[:, None]) * D + offs_d[None, :]).to(tl.float32) * b3[:, None]
                ru3 = (
                    ru3
                    - tl.dot(M30, u0, input_precision="ieee")
                    - tl.dot(M31, u1, input_precision="ieee")
                    - tl.dot(M32, u2, input_precision="ieee")
                )
                u3 = tl.dot(Ai3, ru3, input_precision="ieee")
                tl.store(U0_ptr + base_cd + (48 + o16[:, None]) * D + offs_d[None, :], u3)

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
        pid = tl.program_id(0)
        base_m = pid * (C * C)
        base_cd = pid * (C * D)
        o16 = tl.arange(0, 16)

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
            offs_d = d_off + tl.arange(0, BLOCK_D)
            if C == 16:
                dw0 = tl.load(dW_ptr + base_cd + o16[:, None] * D + offs_d[None, :]).to(tl.float32)
                gw0 = tl.dot(Ai0T, dw0, input_precision="ieee")
                tl.store(drhs_w_ptr + base_cd + o16[:, None] * D + offs_d[None, :], gw0)

                du0 = tl.load(dU0_ptr + base_cd + o16[:, None] * D + offs_d[None, :]).to(tl.float32)
                gu0 = tl.dot(Ai0T, du0, input_precision="ieee")
                tl.store(drhs_u_ptr + base_cd + o16[:, None] * D + offs_d[None, :], gu0)
            elif C == 32:
                dw1 = tl.load(dW_ptr + base_cd + (16 + o16[:, None]) * D + offs_d[None, :]).to(tl.float32)
                gw1 = tl.dot(Ai1T, dw1, input_precision="ieee")
                tl.store(drhs_w_ptr + base_cd + (16 + o16[:, None]) * D + offs_d[None, :], gw1)
                dw0 = tl.load(dW_ptr + base_cd + o16[:, None] * D + offs_d[None, :]).to(tl.float32)
                dw0 = dw0 - tl.dot(M10T, gw1, input_precision="ieee")
                gw0 = tl.dot(Ai0T, dw0, input_precision="ieee")
                tl.store(drhs_w_ptr + base_cd + o16[:, None] * D + offs_d[None, :], gw0)

                du1 = tl.load(dU0_ptr + base_cd + (16 + o16[:, None]) * D + offs_d[None, :]).to(tl.float32)
                gu1 = tl.dot(Ai1T, du1, input_precision="ieee")
                tl.store(drhs_u_ptr + base_cd + (16 + o16[:, None]) * D + offs_d[None, :], gu1)
                du0 = tl.load(dU0_ptr + base_cd + o16[:, None] * D + offs_d[None, :]).to(tl.float32)
                du0 = du0 - tl.dot(M10T, gu1, input_precision="ieee")
                gu0 = tl.dot(Ai0T, du0, input_precision="ieee")
                tl.store(drhs_u_ptr + base_cd + o16[:, None] * D + offs_d[None, :], gu0)
            else:
                dw3 = tl.load(dW_ptr + base_cd + (48 + o16[:, None]) * D + offs_d[None, :]).to(tl.float32)
                gw3 = tl.dot(Ai3T, dw3, input_precision="ieee")
                tl.store(drhs_w_ptr + base_cd + (48 + o16[:, None]) * D + offs_d[None, :], gw3)
                dw2 = tl.load(dW_ptr + base_cd + (32 + o16[:, None]) * D + offs_d[None, :]).to(tl.float32)
                dw2 = dw2 - tl.dot(M32T, gw3, input_precision="ieee")
                gw2 = tl.dot(Ai2T, dw2, input_precision="ieee")
                tl.store(drhs_w_ptr + base_cd + (32 + o16[:, None]) * D + offs_d[None, :], gw2)
                dw1 = tl.load(dW_ptr + base_cd + (16 + o16[:, None]) * D + offs_d[None, :]).to(tl.float32)
                dw1 = dw1 - tl.dot(M21T, gw2, input_precision="ieee") - tl.dot(M31T, gw3, input_precision="ieee")
                gw1 = tl.dot(Ai1T, dw1, input_precision="ieee")
                tl.store(drhs_w_ptr + base_cd + (16 + o16[:, None]) * D + offs_d[None, :], gw1)
                dw0 = tl.load(dW_ptr + base_cd + o16[:, None] * D + offs_d[None, :]).to(tl.float32)
                dw0 = (
                    dw0
                    - tl.dot(M10T, gw1, input_precision="ieee")
                    - tl.dot(M20T, gw2, input_precision="ieee")
                    - tl.dot(M30T, gw3, input_precision="ieee")
                )
                gw0 = tl.dot(Ai0T, dw0, input_precision="ieee")
                tl.store(drhs_w_ptr + base_cd + o16[:, None] * D + offs_d[None, :], gw0)

                du3 = tl.load(dU0_ptr + base_cd + (48 + o16[:, None]) * D + offs_d[None, :]).to(tl.float32)
                gu3 = tl.dot(Ai3T, du3, input_precision="ieee")
                tl.store(drhs_u_ptr + base_cd + (48 + o16[:, None]) * D + offs_d[None, :], gu3)
                du2 = tl.load(dU0_ptr + base_cd + (32 + o16[:, None]) * D + offs_d[None, :]).to(tl.float32)
                du2 = du2 - tl.dot(M32T, gu3, input_precision="ieee")
                gu2 = tl.dot(Ai2T, du2, input_precision="ieee")
                tl.store(drhs_u_ptr + base_cd + (32 + o16[:, None]) * D + offs_d[None, :], gu2)
                du1 = tl.load(dU0_ptr + base_cd + (16 + o16[:, None]) * D + offs_d[None, :]).to(tl.float32)
                du1 = du1 - tl.dot(M21T, gu2, input_precision="ieee") - tl.dot(M31T, gu3, input_precision="ieee")
                gu1 = tl.dot(Ai1T, du1, input_precision="ieee")
                tl.store(drhs_u_ptr + base_cd + (16 + o16[:, None]) * D + offs_d[None, :], gu1)
                du0 = tl.load(dU0_ptr + base_cd + o16[:, None] * D + offs_d[None, :]).to(tl.float32)
                du0 = (
                    du0
                    - tl.dot(M10T, gu1, input_precision="ieee")
                    - tl.dot(M20T, gu2, input_precision="ieee")
                    - tl.dot(M30T, gu3, input_precision="ieee")
                )
                gu0 = tl.dot(Ai0T, du0, input_precision="ieee")
                tl.store(drhs_u_ptr + base_cd + o16[:, None] * D + offs_d[None, :], gu0)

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
        bh = tl.program_id(0)
        v_tile = tl.program_id(1)
        offs_k = tl.arange(0, D)
        offs_v = v_tile * BV + tl.arange(0, BV)
        offs_c = tl.arange(0, C)
        s_offs = offs_k[:, None] * D + offs_v[None, :]

        S = tl.load(S0_ptr + bh * (D * D) + s_offs).to(tl.float32)

        for c in range(0, N):
            chunk_idx = bh * N + c
            tl.store(S_all_ptr + chunk_idx * (D * D) + s_offs, S)

            W_c = tl.load(W_ptr + chunk_idx * (C * D) + offs_c[:, None] * D + offs_k[None, :]).to(tl.float32)
            U0_c = tl.load(U0_ptr + chunk_idx * (C * D) + offs_c[:, None] * D + offs_v[None, :]).to(tl.float32)
            U_c = U0_c - tl.dot(W_c, S, input_precision="ieee")
            tl.store(U_all_ptr + chunk_idx * (C * D) + offs_c[:, None] * D + offs_v[None, :], U_c)

            K_end_c = tl.load(K_end_ptr + chunk_idx * (C * D) + offs_c[:, None] * D + offs_k[None, :]).to(tl.float32)
            g_c = tl.load(gamma_end_ptr + chunk_idx).to(tl.float32)
            S = g_c * S + tl.dot(tl.trans(K_end_c), U_c, input_precision="ieee")

        tl.store(S_final_ptr + bh * (D * D) + s_offs, S)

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
        bh = tl.program_id(0)
        v_tile = tl.program_id(1)
        offs_k = tl.arange(0, D)
        offs_v = v_tile * BV + tl.arange(0, BV)
        offs_c = tl.arange(0, C)
        s_offs = offs_k[:, None] * D + offs_v[None, :]

        gS = tl.load(dS_final_ptr + bh * (D * D) + s_offs).to(tl.float32)

        for rev_c in range(0, N):
            c = N - 1 - rev_c
            chunk_idx = bh * N + c
            tl.store(dS_next_all_ptr + chunk_idx * (D * D) + s_offs, gS)

            S_c = tl.load(S_all_ptr + chunk_idx * (D * D) + s_offs).to(tl.float32)
            dg_c = tl.sum(gS * S_c)
            tl.store(dgamma_partial_ptr + (bh * num_v_tiles + v_tile) * N + c, dg_c)

            dU_o_c = tl.load(dU_from_O_ptr + chunk_idx * (C * D) + offs_c[:, None] * D + offs_v[None, :]).to(tl.float32)
            K_end_c = tl.load(K_end_ptr + chunk_idx * (C * D) + offs_c[:, None] * D + offs_k[None, :]).to(tl.float32)
            dU_c = dU_o_c + tl.dot(K_end_c, gS, input_precision="ieee")
            tl.store(dU_ptr + chunk_idx * (C * D) + offs_c[:, None] * D + offs_v[None, :], dU_c)

            W_c = tl.load(W_ptr + chunk_idx * (C * D) + offs_c[:, None] * D + offs_k[None, :]).to(tl.float32)
            dS_o_c = tl.load(dS_from_O_ptr + chunk_idx * (D * D) + s_offs).to(tl.float32)
            g_c = tl.load(gamma_end_ptr + chunk_idx).to(tl.float32)
            gS = dS_o_c + g_c * gS - tl.dot(tl.trans(W_c), dU_c, input_precision="ieee")

        tl.store(dS0_ptr + bh * (D * D) + s_offs, gS)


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
    laf = log_alpha.float().clamp(max=0.0).contiguous()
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
    kk = torch.matmul(kc, kc.transpose(-1, -2)).float()
    M = (bc.unsqueeze(-1) * decay_strict) * kk
    log_gamma_end = log_gamma[..., -1:]
    gamma_end = torch.exp(log_gamma_end.squeeze(-1)).contiguous()
    k_end_scale = torch.exp((log_gamma_end - log_gamma).clamp(max=0.0))
    K_end = (k_end_scale.unsqueeze(-1) * kc.float()).contiguous()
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
        rhs_w = (bc * gamma).unsqueeze(-1) * kc.float()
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

    kk = torch.matmul(kc, kc.transpose(-1, -2)).float()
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
    return log_gamma.reshape(BH, N, C), gamma.reshape(BH, N, C), gamma_end, q_gamma, K_end, M, qk_decay, kk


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
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        dev = q.device
        bsz, heads, seq_len, dim = q.shape
        backend = fused_deltanet_backend(dev)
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
            elif backend == "hip":
                hip_mod = _load_hip_backend(optional=False)
                terms = _precompute_torch_chunk_terms(qc, kc, vc, la, bc, mm_dtype, need_outputs=True)
                q_gamma = terms["q_gamma"]
                qk_decay = terms["qk_decay"]
                K_end = terms["K_end"]
                gamma_end = terms["gamma_end"]
                M_flat = terms["M"].reshape(BHN, C, C).contiguous()
                solved_wu = hip_mod.wy_solve_fwd_hip(M_flat, terms["rhs_wu"])
                solved_4d = solved_wu.reshape(BH, N, C, 2 * dim)
                W = solved_4d[..., :dim].contiguous()
                U0 = solved_4d[..., dim:].contiguous()
                S_all, U_all, S_final = hip_mod.inter_chunk_scan_fwd_hip(W, U0, K_end, gamma_end, S0_flat)
            else:
                terms = _precompute_torch_chunk_terms(qc, kc, vc, la, bc, mm_dtype, need_outputs=True)
                q_gamma = terms["q_gamma"]
                qk_decay = terms["qk_decay"]
                K_end = terms["K_end"]
                gamma_end = terms["gamma_end"]
                M_flat = terms["M"].reshape(BHN, C, C).contiguous()
                solved_wu = _wy_solve_fwd_torch(M_flat, terms["rhs_wu"])
                solved_4d = solved_wu.reshape(BH, N, C, 2 * dim)
                W = solved_4d[..., :dim].contiguous()
                U0 = solved_4d[..., dim:].contiguous()
                S_all, U_all, S_final = _inter_chunk_scan_fwd_torch(W, U0, K_end, gamma_end, S0_flat)

            O_chunks = torch.matmul(q_gamma, S_all.to(mm_dtype)) + torch.matmul(qk_decay, U_all.to(mm_dtype))
            out = O_chunks.reshape(bsz, heads, T_pad, dim)[:, :, :seq_len, :].to(q.dtype)
            final_state = S_final.reshape(bsz, heads, dim, dim) if output_final_state else None

        ctx.save_for_backward(q, k, v, log_alpha, beta, W, U0, S_all, U_all)
        ctx.chunk_size = C
        ctx.backend = backend
        ctx.mm_dtype = mm_dtype
        ctx.has_initial_state = initial_state is not None
        ctx.initial_state_dtype = initial_state.dtype if initial_state is not None else torch.float32
        return out, final_state

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor | None, grad_final_state: torch.Tensor | None):
        q, k, v, log_alpha, beta, W, U0, S_all, U_all = ctx.saved_tensors
        need_q, need_k, need_v, need_la, need_b, need_s0 = ctx.needs_input_grad[:6]
        if not any((need_q, need_k, need_v, need_la, need_b, need_s0)):
            return None, None, None, None, None, None, None, None

        dev = q.device
        bsz, heads, seq_len, dim = q.shape
        C = ctx.chunk_size
        backend = ctx.backend
        mm_dtype = ctx.mm_dtype
        pad = (C - (seq_len % C)) % C
        T_pad = seq_len + pad
        N = T_pad // C
        BH = bsz * heads
        BHN = BH * N

        amp_ctx = torch.amp.autocast("cuda", enabled=False) if dev.type == "cuda" else nullcontext()
        with amp_ctx:
            qc, kc, vc, la, bc, N, T_pad = _pad_and_chunk_inputs(q, k, v, log_alpha, beta, C, mm_dtype)
            tril_mask, strict_tril = _chunk_masks(C, dev)

            if grad_out is None:
                dO_mm = torch.zeros((BH, N, C, dim), device=dev, dtype=mm_dtype)
            else:
                g_o = grad_out.to(mm_dtype).contiguous()
                if pad > 0:
                    g_o = F.pad(g_o, (0, 0, 0, pad))
                dO_mm = g_o.reshape(BH, N, C, dim)

            dS_final = (
                torch.zeros((BH, dim, dim), device=dev, dtype=torch.float32)
                if grad_final_state is None
                else grad_final_state.float().reshape(BH, dim, dim).contiguous()
            )

            log_gamma = torch.cumsum(la, dim=-1)
            gamma = torch.exp(log_gamma)
            diff = log_gamma.unsqueeze(-1) - log_gamma.unsqueeze(-2)
            decay_tril = torch.exp(diff.masked_fill(~tril_mask, -1.0e9)) * tril_mask
            decay_strict = decay_tril * strict_tril
            kk = torch.matmul(kc, kc.transpose(-1, -2)).float()
            M = (bc.unsqueeze(-1) * decay_strict) * kk
            log_gamma_end = log_gamma[..., -1:]
            gamma_end = torch.exp(log_gamma_end.squeeze(-1)).contiguous()
            k_end_scale = torch.exp((log_gamma_end - log_gamma).clamp(max=0.0))
            K_end = (k_end_scale.unsqueeze(-1) * kc.float()).contiguous()

            q_gamma = qc * gamma.to(mm_dtype).unsqueeze(-1)
            qk = torch.matmul(qc, kc.transpose(-1, -2))
            qk_decay = qk * decay_tril.to(mm_dtype)

            S_all_mm = S_all.to(mm_dtype)
            U_all_mm = U_all.to(mm_dtype)
            dS_from_O = torch.matmul(q_gamma.transpose(-1, -2), dO_mm).float().contiguous()
            dq_gamma = torch.matmul(dO_mm, S_all_mm.transpose(-1, -2)).float()
            dU_from_O = torch.matmul(qk_decay.transpose(-1, -2), dO_mm).float().contiguous()
            dqk_decay = torch.matmul(dO_mm, U_all_mm.transpose(-1, -2)).float()

            M_flat = M.reshape(BHN, C, C).contiguous()

            if backend == "triton":
                _ensure_windows_triton_msvc_env()
                BV, num_v_tiles, num_warps, num_stages = _triton_scan_launch_params(C, dim)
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
                dgamma_end = dgamma_partial.sum(dim=1) if num_v_tiles > 1 else dgamma_partial.squeeze(1)

                dW = -torch.matmul(dU0, S_all.transpose(-1, -2)).contiguous()
                dK_end = torch.matmul(U_all, dS_next_all.transpose(-1, -2))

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
                dM = -(
                    torch.matmul(drhs_w, W.transpose(-1, -2)) + torch.matmul(drhs_u, U0.transpose(-1, -2))
                ) * strict_tril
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
                dW = -torch.matmul(dU0, S_all.transpose(-1, -2))
                dK_end = torch.matmul(U_all, dS_next_all.transpose(-1, -2))
                dSolved_wu = torch.cat([dW, dU0], dim=-1).reshape(BHN, C, 2 * dim).contiguous()
                G_wu = hip_mod.wy_solve_bwd_hip(M_flat, dSolved_wu)
                G_4d = G_wu.reshape(BH, N, C, 2 * dim)
                drhs_w = G_4d[..., :dim]
                drhs_u = G_4d[..., dim:]
                solved_wu = torch.cat([W, U0], dim=-1).reshape(BHN, C, 2 * dim)
                dM = -torch.matmul(G_wu, solved_wu.transpose(-1, -2)).reshape(BH, N, C, C) * strict_tril
            else:
                dU0, dS_next_all, dgamma_end, dS0_flat = _inter_chunk_scan_bwd_torch(
                    W, K_end, gamma_end, S_all, dS_from_O, dU_from_O, dS_final
                )
                dW = -torch.matmul(dU0, S_all.transpose(-1, -2))
                dK_end = torch.matmul(U_all, dS_next_all.transpose(-1, -2))
                dSolved_wu = torch.cat([dW, dU0], dim=-1).reshape(BHN, C, 2 * dim).contiguous()
                G_wu = _wy_solve_bwd_torch(M_flat, dSolved_wu)
                G_4d = G_wu.reshape(BH, N, C, 2 * dim)
                drhs_w = G_4d[..., :dim]
                drhs_u = G_4d[..., dim:]
                solved_wu = torch.cat([W, U0], dim=-1).reshape(BHN, C, 2 * dim)
                dM = -torch.matmul(G_wu, solved_wu.transpose(-1, -2)).reshape(BH, N, C, C) * strict_tril

            # Chain rule back to (q, k, v, log_alpha, beta, initial_state)
            dqk = dqk_decay * decay_tril
            dqk_mm = dqk.to(mm_dtype)
            qc_f = qc.float()
            kc_f = kc.float()
            vc_f = vc.float()

            dq_out: torch.Tensor | None = None
            if need_q:
                dqc = dq_gamma * gamma.unsqueeze(-1) + torch.matmul(dqk_mm, kc).float()
                dq_out = dqc.reshape(bsz, heads, T_pad, dim)[:, :, :seq_len, :].to(q.dtype)

            dk_out: torch.Tensor | None = None
            if need_k:
                dkk = dM * (bc.unsqueeze(-1) * decay_strict)
                dkk_sym = (dkk + dkk.transpose(-1, -2)).to(mm_dtype)
                dkc = (
                    torch.matmul(dqk_mm.transpose(-1, -2), qc).float()
                    + dK_end * k_end_scale.unsqueeze(-1)
                    + torch.matmul(dkk_sym, kc).float()
                    + drhs_w * (bc * gamma).unsqueeze(-1)
                )
                dk_out = dkc.reshape(bsz, heads, T_pad, dim)[:, :, :seq_len, :].to(k.dtype)

            dv_out: torch.Tensor | None = None
            if need_v:
                dvc = drhs_u * bc.unsqueeze(-1)
                dv_out = dvc.reshape(bsz, heads, T_pad, dim)[:, :, :seq_len, :].to(v.dtype)

            dla_out: torch.Tensor | None = None
            if need_la:
                ddecay_tril = dqk_decay * qk.float()
                ddecay_strict = dM * bc.unsqueeze(-1) * kk
                d_log_decay = ((ddecay_tril * decay_tril) + (ddecay_strict * decay_strict)) * strict_tril
                dgamma = (dq_gamma * qc_f).sum(dim=-1) + (drhs_w * kc_f).sum(dim=-1) * bc
                d_log_k_end_scale = (dK_end * kc_f).sum(dim=-1) * k_end_scale
                dlog_gamma = (
                    dgamma * gamma
                    + (d_log_decay.sum(dim=-1) - d_log_decay.sum(dim=-2))
                    - d_log_k_end_scale
                )
                dlog_gamma[..., -1] = (
                    dlog_gamma[..., -1] + dgamma_end * gamma_end + d_log_k_end_scale.sum(dim=-1)
                )
                dlog_a = torch.flip(torch.cumsum(torch.flip(dlog_gamma, (-1,)), dim=-1), (-1,))
                dla_raw = dlog_a.reshape(bsz, heads, T_pad)[:, :, :seq_len].to(log_alpha.dtype)
                dla_out = torch.where(log_alpha > 0.0, 0.0, dla_raw)

            dbeta_out: torch.Tensor | None = None
            if need_b:
                dbeta_c = (
                    (dM * decay_strict * kk).sum(dim=-1)
                    + (drhs_w * kc_f).sum(dim=-1) * gamma
                    + (drhs_u * vc_f).sum(dim=-1)
                )
                dbeta_out = dbeta_c.reshape(bsz, heads, T_pad)[:, :, :seq_len].to(beta.dtype)

            dS0_out: torch.Tensor | None = None
            if need_s0 and ctx.has_initial_state:
                dS0_out = dS0_flat.reshape(bsz, heads, dim, dim).to(ctx.initial_state_dtype)

        return dq_out, dk_out, dv_out, dla_out, dbeta_out, dS0_out, None, None


def fused_chunkwise_gated_deltanet(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_alpha: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    chunk_size: int = 64,
    output_final_state: bool = False,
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
        empty_out = q.new_empty(q.shape)
        if not output_final_state:
            return empty_out, None
        final_s = (
            initial_state.float().clone()
            if initial_state is not None
            else torch.zeros((bsz, heads, dim, dim), device=q.device, dtype=torch.float32)
        )
        return empty_out, final_s

    return FusedChunkwiseGatedDeltaNetFn.apply(
        q,
        k,
        v,
        log_alpha,
        beta,
        initial_state,
        int(chunk_size),
        bool(output_final_state),
    )


__all__ = [
    "FusedChunkwiseGatedDeltaNetFn",
    "SUPPORTED_CHUNK_SIZES",
    "SUPPORTED_HEAD_DIMS",
    "fused_chunkwise_gated_deltanet",
    "fused_deltanet_available",
    "fused_deltanet_backend",
]
