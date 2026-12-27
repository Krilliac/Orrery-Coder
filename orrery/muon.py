"""Hybrid Muon + AdamW + Sparse Row-Only CPU Engram optimizer for consumer-VRAM training.

Features:
  - Muon (MomentUm Orthogonalized by Newton-Schulz) for 2D hidden matrices:
    uses a SINGLE momentum buffer (half the state of AdamW; float32 by default, bf16 with
    `state_dtype="bf16"`, see below) with Moonlight RMS aspect scaling `0.2 * sqrt(max(m, n))`.
  - `state_dtype="bf16"` (opt-in): Muon momentum, the NorMuon second moment and the AdamW
    `exp_avg`/`exp_avg_sq` of the non-Muon dense parameters are stored in bf16, written back by unbiased
    stochastic rounding; every update is computed in fp32. The sparse Engram tables stay fp32.
  - Shape-batched 5-step quintic Newton-Schulz (`batched_ns=True`, optional
    `compile_ns=True`): groups 2D Muon parameters by identical `(rows, cols)` shape
    and orthogonalizes each group in a single batched `bmm` pass.
  - Standard decoupled AdamW for 1D parameters, embeddings, and small gates
    (accelerated with `_foreach` multi-tensor kernels on FP32 tensors).
  - Sparse Row-Only Lazy AdamW for CPU-resident Engram Conditional Memory tables:
    updates ONLY the unique bucket rows touched during the step (with per-row step
    counters for exact bias correction), making 250M-2B Host-RAM Engram tables
    ~50x-500x faster to step on CPU.
  - `build_fused_adamw_with_sparse_engram` / `DualOptimizer`: pairs PyTorch's native
    `torch.optim.AdamW(..., fused=True)` on GPU core parameters with the exact same
    sparse row-only CPU Engram Adam policy for apples-to-apples Muon vs. AdamW studies.
  - Live telemetry (`engram_stats()`, `optimizer_state_bytes(device_type=...)`).
"""
from __future__ import annotations

import hashlib
import math
import os
import time
import warnings
from collections import defaultdict
from typing import Any, Collection, Iterable

import torch
from torch.optim import Optimizer

_GPU_TRITON_AVAILABLE: bool = False
_IS_HIP_TRITON: bool = getattr(torch.version, "hip", None) is not None
_IS_NVIDIA_CUDA_TRITON: bool = False
try:
    import triton as _triton
    import triton.language as _tl

    _GPU_TRITON_AVAILABLE = True
    _IS_NVIDIA_CUDA_TRITON = not _IS_HIP_TRITON
except Exception:
    _triton = None  # type: ignore[assignment]
    _tl = None  # type: ignore[assignment]

if _GPU_TRITON_AVAILABLE:
    from ._muon_triton import (
        _triton_momentum_bf16_sr_to_bf16_kernel,
        _triton_momentum_fp32_to_bf16_kernel,
        _triton_momentum_int8_to_bf16_kernel,
        _triton_sr_muon_update_kernel,
    )


# When True, the turbo4 Newton-Schulz cores skip the BF16 X-space fast path and use the legacy preconditioning (the
# turbo4 path before that fast path existed): FP32 Frobenius normalisation and AOL scaling, then Gram-space for
# rectangular matrices (aspect > 1.5). On CUDA/ROCm (device type "cuda") the iteration itself still runs in BF16,
# for square matrices and for the final X-space products. Default False = current behaviour. Process-wide, set once
# before training.
_NS_TURBO4_LEGACY: bool = False


def set_ns_turbo4_legacy(enabled: bool) -> None:
    """Select the legacy turbo4 NS path (--muon-ns-turbo4-legacy) instead of the BF16 X-space fast path."""
    global _NS_TURBO4_LEGACY
    _NS_TURBO4_LEGACY = bool(enabled)


# Small-Block FP32 Newton-Schulz threshold (arXiv:2612.08388): when > 0 and min(rows, cols) <= dim, Newton-Schulz
# cores execute all iterations in FP32 (and bypass the BF16 X-space fast path) before casting back to G.dtype.
_NS_SMALL_BLOCK_FP32_DIM: int = 0


def set_ns_small_block_fp32_dim(dim: int) -> None:
    """Run Newton-Schulz iterations in FP32 when ``min(rows, cols) <= dim`` (0 disables; arXiv:2612.08388)."""
    global _NS_SMALL_BLOCK_FP32_DIM
    if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0:
        raise ValueError(f"small_block_fp32_dim must be an int >= 0, got {dim!r}")
    _NS_SMALL_BLOCK_FP32_DIM = int(dim)


def get_ns_small_block_fp32_dim() -> int:
    """Return the active process-wide small-block FP32 Newton-Schulz threshold (0 = disabled)."""
    return _NS_SMALL_BLOCK_FP32_DIM


def _ns_use_small_block_fp32(G: torch.Tensor, small_block_fp32_dim: int | None = None) -> bool:
    eff_dim = get_ns_small_block_fp32_dim() if small_block_fp32_dim is None else int(small_block_fp32_dim)
    return eff_dim > 0 and min(int(G.size(-2)), int(G.size(-1))) <= eff_dim


def _turbo4_bf16_xspace(force_gram: bool, device_type: str) -> bool:
    """True when the turbo4 NS cores take the CUDA BF16 X-space fast path (the default on CUDA)."""
    return not force_gram and not _NS_TURBO4_LEGACY and device_type == "cuda"


def _is_nvidia_cuda_tensor(t: torch.Tensor) -> bool:
    return _IS_NVIDIA_CUDA_TRITON and t.device.type == "cuda" and getattr(torch.version, "hip", None) is None


def _is_gpu_triton_tensor(t: torch.Tensor) -> bool:
    return _GPU_TRITON_AVAILABLE and t.device.type == "cuda"


def _triton_sr_muon_update_(
    p: torch.Tensor,
    orth: torch.Tensor,
    *,
    lr: float,
    scale: float,
    wd: float,
    cautious_wd: bool,
    seed: int,
) -> None:
    n = p.numel()
    if n == 0:
        return
    u = orth if orth.is_contiguous() else orth.contiguous()
    decay_mul = 1.0 - lr * wd if wd != 0.0 else 1.0
    _triton_sr_muon_update_kernel[(_triton.cdiv(n, 1024),)](
        p,
        u,
        n,
        float(decay_mul),
        float(-lr * scale),
        int(seed & 0x7FFFFFFF),
        CAUTIOUS_WD=bool(cautious_wd and wd != 0.0),
        LR_WD=float(lr * wd),
        BLOCK_SIZE=1024,
    )


def _triton_momentum_update_to_bf16_(
    buf: torch.Tensor,
    g: torch.Tensor,
    mom: float,
    nesterov: bool,
    *,
    seed: int = 0,
) -> torch.Tensor:
    g_c = g if g.is_contiguous() else g.contiguous()
    out = torch.empty(buf.shape, dtype=torch.bfloat16, device=buf.device)
    n = buf.numel()
    if n == 0:
        return out
    grid = (_triton.cdiv(n, 1024),)
    if buf.dtype == torch.float32:
        _triton_momentum_fp32_to_bf16_kernel[grid](
            buf, g_c, out, n, float(mom), NESTEROV=bool(nesterov), BLOCK_SIZE=1024
        )
    else:
        _triton_momentum_bf16_sr_to_bf16_kernel[grid](
            buf, g_c, out, n, float(mom), int(seed & 0x7FFFFFFF), NESTEROV=bool(nesterov), BLOCK_SIZE=1024
        )
    return out


def _triton_momentum_update_int8_to_bf16_(
    q_buf: torch.Tensor,
    s_buf: torch.Tensor,
    g: torch.Tensor,
    mom: float,
    nesterov: bool,
    block_size: int,
) -> torch.Tensor:
    g_c = g if g.is_contiguous() else g.contiguous()
    out = torch.empty(q_buf.shape, dtype=torch.bfloat16, device=q_buf.device)
    n = q_buf.numel()
    if n == 0:
        return out
    n_blocks = (n + block_size - 1) // block_size
    _triton_momentum_int8_to_bf16_kernel[(n_blocks,)](
        q_buf,
        s_buf,
        g_c,
        out,
        n,
        float(mom),
        NESTEROV=bool(nesterov),
        BLOCK_SIZE=int(block_size),
        IS_HIP=bool(_IS_HIP_TRITON),
    )
    return out


_COMPILED_NS5_SINGLE: dict[tuple[int, str, bool], Any] = {}
_COMPILED_NS5_BATCHED: dict[tuple[int, str, bool], Any] = {}
_COMPILED_NS_GRAM_SINGLE: dict[tuple[int, str, bool, bool], Any] = {}
_COMPILED_NS_GRAM_BATCHED: dict[tuple[int, str, bool, bool], Any] = {}
_COMPILED_NS_TURBO4_SINGLE: dict[tuple[int, str, bool, bool], Any] = {}
_COMPILED_NS_TURBO4_BATCHED: dict[tuple[int, str, bool, bool], Any] = {}
_COMPILED_NS_TURBO4_MXFP8_SINGLE: dict[tuple[int, str], Any] = {}
_COMPILED_NS_TURBO4_FP8_SINGLE: dict[tuple[int, str], Any] = {}

_DEFAULT_NS_COEFFS: tuple[float, float, float] = (3.4445, -4.7750, 2.0315)
# Per-iteration quintic coefficients (a, b, c) of Polar Express (Amsel et al. 2025): iteration i applies
# X <- a_i X + b_i X^3 + c_i X^5 (on the singular values), each polynomial being the minimax-optimal odd quintic
# for the interval left by the previous one, designed for singular values in [1e-3, 1]. As in the reference
# implementation every polynomial but the last is divided by a 1.01 safety factor (a/s, b/s^3, c/s^5) to absorb
# bf16 rounding; the last entry is the fixed point of the schedule and is reused when more steps are requested.
# The values were transcribed from the published schedule without access to the paper at write time; they are
# therefore checked numerically rather than trusted (tests/test_muon_options.py: five iterations map every
# singular value in [1e-3, 1] into [0.8, 1.2]).
_POLAR_EXPRESS_BASE: tuple[tuple[float, float, float], ...] = (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
    (1.891301407787398, -1.2679958271945868, 0.37680408948524835),
    (1.8750014808534479, -1.2500016453999487, 0.3750001645474248),
    (1.875, -1.25, 0.375),
)
_POLAR_EXPRESS_SAFETY = 1.01
NS_COEFF_SCHEDULES = ("default", "polar_express")
NS_MODES = ("standard", "gram", "turbo4")
ALL_NS_MODES = (*NS_MODES, "turbo4_mxfp8", "turbo4_fp8")
# Aspect-ratio crossover (cols / rows > 1.5) where Gram-space NS costs fewer FLOPs than X-space NS for every K >= 2:
#   Plain GEMM: 2s + 4K - 3 < K(2s + 1)  <=>  s > 3/2 = 1.5
#   SYRK (0.5x for M @ M^T): 1.5s + 3K - 2.5 < K(1.5s + 0.5)  <=>  s > 5/3 ~= 1.667
_GRAM_SWITCH_ASPECT = 1.5


def ns_coeff_schedule(name: str, steps: int) -> tuple[tuple[float, float, float], ...]:
    """Return the ``steps`` per-iteration ``(a, b, c)`` quintic coefficients for schedule ``name``."""
    if name == "default":
        return (_DEFAULT_NS_COEFFS,) * int(steps)
    if name == "polar_express":
        s = _POLAR_EXPRESS_SAFETY
        scaled = [(a / s, b / s**3, c / s**5) for a, b, c in _POLAR_EXPRESS_BASE[:-1]]
        scaled.append(_POLAR_EXPRESS_BASE[-1])
        return tuple(scaled[min(i, len(scaled) - 1)] for i in range(int(steps)))
    raise ValueError(f"ns_coeffs must be one of {NS_COEFF_SCHEDULES}, got {name!r}")


def _ns_norm_inflation(coeffs: str) -> float:
    """Factor on ``||X||`` in the initial normalisation. The Polar Express reference divides by
    ``||X||_F * 1.01 + eps`` (its coefficient safety factor covers the same bf16 slack); "default" keeps ``||X|| + eps``."""
    return _POLAR_EXPRESS_SAFETY if coeffs == "polar_express" else 1.0


def _ns5_single_core(
    G: torch.Tensor,
    steps: int = 5,
    eps: float = 1e-7,
    coeffs: str = "default",
    *,
    small_block_fp32_dim: int | None = None,
    _force_fp32: bool = False,
) -> torch.Tensor:
    assert G.ndim == 2
    schedule = ns_coeff_schedule(coeffs, steps)
    force_fp32 = _force_fp32 or _ns_use_small_block_fp32(G, small_block_fp32_dim)
    compute_dtype = (
        torch.float32
        if (force_fp32 or G.device.type not in ("cuda", "xpu"))
        else torch.bfloat16
    )
    X = G.to(compute_dtype)
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    inflate = _ns_norm_inflation(coeffs)
    norm = X.norm()
    X = X / ((norm * inflate if inflate != 1.0 else norm) + eps)
    for a, b, c in schedule:
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


def _ns5_batched_core(
    G: torch.Tensor,
    steps: int = 5,
    eps: float = 1e-7,
    coeffs: str = "default",
    *,
    small_block_fp32_dim: int | None = None,
    _force_fp32: bool = False,
) -> torch.Tensor:
    assert G.ndim == 3
    schedule = ns_coeff_schedule(coeffs, steps)
    force_fp32 = _force_fp32 or _ns_use_small_block_fp32(G, small_block_fp32_dim)
    compute_dtype = (
        torch.float32
        if (force_fp32 or G.device.type not in ("cuda", "xpu"))
        else torch.bfloat16
    )
    X = G.to(compute_dtype)
    transposed = X.size(1) > X.size(2)
    if transposed:
        X = X.transpose(-2, -1)
    inflate = _ns_norm_inflation(coeffs)
    norm = X.norm(dim=(-2, -1), keepdim=True)
    X = X / ((norm * inflate if inflate != 1.0 else norm) + eps)
    for a, b, c in schedule:
        A = torch.bmm(X, X.transpose(-2, -1))
        B = b * A + c * torch.bmm(A, A)
        X = a * X + torch.bmm(B, X)
    if transposed:
        X = X.transpose(-2, -1)
    return X.to(G.dtype)


def _get_compiled_ns5_single(steps: int, coeffs: str = "default", force_fp32: bool = False):
    key = (steps, coeffs, bool(force_fp32))
    fn = _COMPILED_NS5_SINGLE.get(key)
    if fn is None:
        def _fixed(G: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
            return _ns5_single_core(G, steps=steps, eps=eps, coeffs=coeffs, _force_fp32=force_fp32)

        fn = torch.compile(_fixed)
        _COMPILED_NS5_SINGLE[key] = fn
    return fn


def _get_compiled_ns5_batched(steps: int, coeffs: str = "default", force_fp32: bool = False):
    key = (steps, coeffs, bool(force_fp32))
    fn = _COMPILED_NS5_BATCHED.get(key)
    if fn is None:
        def _fixed(G: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
            return _ns5_batched_core(G, steps=steps, eps=eps, coeffs=coeffs, _force_fp32=force_fp32)

        fn = torch.compile(_fixed)
        _COMPILED_NS5_BATCHED[key] = fn
    return fn


@torch.no_grad()
def _newton_schulz_5_impl(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """5-step quintic Newton-Schulz iteration approximating the polar factor U V^T."""
    return _ns5_single_core(G, steps=steps, eps=eps)


def _turbo4_coeff_schedule(name: str, steps: int) -> tuple[tuple[float, float, float], ...]:
    """Per-iteration quintic coefficients for Turbo-Muon AOL-preconditioned NS.

    AOL preconditioning already lifts the bottom singular values well above the ``1e-3`` floor that Polar Express
    step 0 was designed for, so for ``name == "polar_express"`` at ``steps == 4`` we start at step 1 and end on the
    contracting step 4 (matching or beating 5-step Polar Express in 4 steps). ``"default"`` uses the fixed quintic.
    """
    if name == "polar_express" and int(steps) == 4:
        s = _POLAR_EXPRESS_SAFETY
        return tuple((a / s, b / s**3, c / s**5) for a, b, c in _POLAR_EXPRESS_BASE[1:4]) + (_POLAR_EXPRESS_BASE[4],)
    return ns_coeff_schedule(name, steps)


def symmul(X: torch.Tensor) -> torch.Tensor:
    """Symmetric Gram product ``X @ X.T`` for a 2-D matrix ``[r, c] -> [r, r]``."""
    return torch.mm(X, X.T)


def symmul_batched(X: torch.Tensor) -> torch.Tensor:
    """Batched symmetric Gram product ``X @ X^T`` for ``[N, r, c] -> [N, r, r]``."""
    return torch.bmm(X, X.transpose(-2, -1))


def newton_schulz_flops(
    rows: int,
    cols: int,
    steps: int = 5,
    mode: str = "standard",
    *,
    assume_syrk: bool = True,
    force_gram: bool = False,
) -> int:
    """Exact multiply-add FLOP count for one ``(rows, cols)`` Newton-Schulz orthogonalisation.

    Counts ``2 * m * n * k`` per dense GEMM and ``m * n * k`` (half-triangle) per symmetric ``M @ M^T`` (`symmul`)
    when ``assume_syrk=True`` (the hardware FLOP count of symmetric SYRK kernels as in Dion3 / Polar Switch).
    When ``assume_syrk=False``, counts full dense GEMM FLOPs for every call.
    """
    if mode not in ALL_NS_MODES:
        raise ValueError(f"mode must be one of {ALL_NS_MODES}, got {mode!r}")
    r = min(int(rows), int(cols))
    c = max(int(rows), int(cols))
    k = int(steps)
    if k <= 0 or r <= 0 or c <= 0:
        return 0
    if mode == "standard":
        # Each iteration: A = X @ X^T (2 r^2 c), A^2 = A @ A (2 r^3), B @ X (2 r^2 c)
        return k * (4 * r * r * c + 2 * r * r * r)
    use_gram = force_gram or (k >= 2 and c > _GRAM_SWITCH_ASPECT * r)
    if use_gram:
        # Init A0 = X0 @ X0^T + k-1 square P_i^2 A_i updates + k square A_i^2 + k-1 square P_i Q_i + final Q @ X0
        if assume_syrk:
            return 3 * r * r * c + (6 * k - 5) * r * r * r
        return 4 * r * r * c + (8 * k - 6) * r * r * r
    # Square / near-square X-space path (uses symmul for X @ X^T and A @ A^T)
    if assume_syrk:
        return k * (3 * r * r * c + r * r * r)
    return k * (4 * r * r * c + 2 * r * r * r)


def _ns_gram_single_core(
    G: torch.Tensor,
    steps: int = 5,
    eps: float = 1e-7,
    coeffs: str = "default",
    *,
    force_gram: bool = False,
    small_block_fp32_dim: int | None = None,
    _force_fp32: bool = False,
) -> torch.Tensor:
    """Exact-equivalent Dion3 / Polar-Switch Gram-NS (2-D).

    For rectangular matrices (``c / r > 1.5``), iterates the quintic polynomial in the smaller ``[r, r]`` Gram space
    (``A_k = X_k X_k^T``, ``Q_{k+1} = P_k Q_k``, ``A_{k+1} = P_k^2 A_k``) and applies ``Q_K @ X_0`` once at the end,
    cutting rectangular ``r x c`` matmuls from ``2*steps`` to ``2``. The ``[r, r]`` Gram recurrence runs in ``fp32``
    so 7-bit ``bf16`` truncation never corrupts small eigenvalues of ``A_0 = X_0 X_0^T`` on ill-conditioned spectra.
    For square / near-square matrices (``c / r <= 1.5``), stays in ``X``-space with ``symmul`` (where ``X``-space has
    strictly fewer FLOPs than Gram-space).
    """
    assert G.ndim == 2
    schedule = ns_coeff_schedule(coeffs, steps)
    force_fp32 = _force_fp32 or _ns_use_small_block_fp32(G, small_block_fp32_dim)
    compute_dtype = (
        torch.float32
        if (force_fp32 or G.device.type not in ("cuda", "xpu"))
        else torch.bfloat16
    )
    X = G.to(compute_dtype)
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    inflate = _ns_norm_inflation(coeffs)
    norm = X.float().norm()
    denom = (norm * inflate if inflate != 1.0 else norm) + eps
    X = (X.float() / denom).to(compute_dtype)
    use_gram = force_gram or (steps >= 2 and X.size(1) > _GRAM_SWITCH_ASPECT * X.size(0))
    if use_gram and steps > 0:
        Xf = X.float()
        A = symmul(Xf)
        Q: torch.Tensor | None = None
        last = len(schedule) - 1
        for k, (a, b, c) in enumerate(schedule):
            A2 = symmul(A)
            P = b * A + c * A2
            P.diagonal(dim1=-2, dim2=-1).add_(a)
            Q = P if Q is None else torch.mm(P, Q)
            if k < last:
                P2 = symmul(P)
                A_next = torch.mm(P2, A)
                A = 0.5 * (A_next + A_next.T)
        assert Q is not None
        X = torch.mm(Q.to(compute_dtype), X)
    else:
        for a, b, c in schedule:
            A = symmul(X)
            B = b * A + c * symmul(A)
            X = a * X + torch.mm(B, X)
    if transposed:
        X = X.T
    return X.to(G.dtype)


def _ns_gram_batched_core(
    G: torch.Tensor,
    steps: int = 5,
    eps: float = 1e-7,
    coeffs: str = "default",
    *,
    force_gram: bool = False,
    small_block_fp32_dim: int | None = None,
    _force_fp32: bool = False,
) -> torch.Tensor:
    """Batched ``[N, R, C]`` counterpart of ``_ns_gram_single_core``."""
    assert G.ndim == 3
    schedule = ns_coeff_schedule(coeffs, steps)
    force_fp32 = _force_fp32 or _ns_use_small_block_fp32(G, small_block_fp32_dim)
    compute_dtype = (
        torch.float32
        if (force_fp32 or G.device.type not in ("cuda", "xpu"))
        else torch.bfloat16
    )
    X = G.to(compute_dtype)
    transposed = X.size(1) > X.size(2)
    if transposed:
        X = X.transpose(-2, -1)
    inflate = _ns_norm_inflation(coeffs)
    norm = X.float().norm(dim=(-2, -1), keepdim=True)
    denom = (norm * inflate if inflate != 1.0 else norm) + eps
    X = (X.float() / denom).to(compute_dtype)
    use_gram = force_gram or (steps >= 2 and X.size(2) > _GRAM_SWITCH_ASPECT * X.size(1))
    if use_gram and steps > 0:
        Xf = X.float()
        A = symmul_batched(Xf)
        Q: torch.Tensor | None = None
        last = len(schedule) - 1
        for k, (a, b, c) in enumerate(schedule):
            A2 = symmul_batched(A)
            P = b * A + c * A2
            P.diagonal(dim1=-2, dim2=-1).add_(a)
            Q = P if Q is None else torch.bmm(P, Q)
            if k < last:
                P2 = symmul_batched(P)
                A_next = torch.bmm(P2, A)
                A = 0.5 * (A_next + A_next.transpose(-2, -1))
        assert Q is not None
        X = torch.bmm(Q.to(compute_dtype), X)
    else:
        for a, b, c in schedule:
            A = symmul_batched(X)
            B = b * A + c * symmul_batched(A)
            X = a * X + torch.bmm(B, X)
    if transposed:
        X = X.transpose(-2, -1)
    return X.to(G.dtype)


def _ns_turbo4_single_core(
    G: torch.Tensor,
    steps: int = 4,
    eps: float = 1e-7,
    coeffs: str = "default",
    *,
    force_gram: bool = False,
    small_block_fp32_dim: int | None = None,
    _force_fp32: bool = False,
) -> torch.Tensor:
    """Turbo-Muon AOL-preconditioned Newton-Schulz (arXiv:2512.04632v2, 2-D).

    Fuses Almost-Orthogonal Layer (Gershgorin) diagonal rescaling ``s_i = 1 / sqrt(sum_j |A_ij|)`` into the initial
    Gram step ``A = X @ X^T``, bounding ``sigma_max(diag(s) X) <= 1`` while lifting small singular values so 4 NS
    steps match or approach 5-step standard NS. Uses Gram-space for rectangular shapes (``c / r > 1.5``).
    """
    assert G.ndim == 2
    schedule = _turbo4_coeff_schedule(coeffs, steps)
    force_fp32 = _force_fp32 or _ns_use_small_block_fp32(G, small_block_fp32_dim)
    compute_dtype = (
        torch.float32
        if (force_fp32 or G.device.type not in ("cuda", "xpu"))
        else torch.bfloat16
    )
    X = G.to(compute_dtype)
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    # On GPU (CUDA/ROCm where BF16 matrix cores are ~2-2.5x faster than FP32/TF32), BF16 X-space AOL-preconditioned
    # 4-step NS is faster than FP32 Gram-space. It is NOT numerically equivalent: a CPU emulation measured cosine
    # similarity of only ~0.995 against the FP32 Gram path for 5632x2048 and 512x2048 gradient-like matrices (not
    # > 0.9997 as an earlier comment claimed). ``set_ns_turbo4_legacy(True)`` (--muon-ns-turbo4-legacy) selects the
    # legacy turbo4 preconditioning (Gram-space for aspect > 1.5) in both cores; it applies on CUDA and ROCm alike.
    gpu_bf16_xspace = (not force_fp32) and _turbo4_bf16_xspace(force_gram, G.device.type)
    if gpu_bf16_xspace:
        norm = X.float().norm()
        X = (X.float() / (norm + eps)).to(compute_dtype)
        A_bf = symmul(X)
        inflate = _ns_norm_inflation(coeffs)
        s = (A_bf.float().abs().sum(dim=-1) * (inflate * inflate)).clamp_min(eps).rsqrt()
        X = (s.unsqueeze(-1) * X.float()).to(compute_dtype)
        A0 = ((s.unsqueeze(-1) * A_bf.float()) * s.unsqueeze(-2)).to(compute_dtype)
        for k, (a, b, c) in enumerate(schedule):
            A_cur = A0 if k == 0 else symmul(X)
            B = b * A_cur + c * symmul(A_cur)
            X = a * X + torch.mm(B, X)
        if transposed:
            X = X.T
        return X.to(G.dtype)
    # Pre-scale by Frobenius norm (AOL is scale-invariant) so A = X @ X^T never overflows/underflows.
    Xf = X.float()
    Xf = Xf / (Xf.norm() + eps)
    A = symmul(Xf)
    inflate = _ns_norm_inflation(coeffs)
    s = (A.abs().sum(dim=-1) * (inflate * inflate)).clamp_min(eps).rsqrt()
    X = (s.unsqueeze(-1) * Xf).to(compute_dtype)
    A = (s.unsqueeze(-1) * A) * s.unsqueeze(-2)
    use_gram = force_gram or (steps >= 2 and X.size(1) > _GRAM_SWITCH_ASPECT * X.size(0))
    if use_gram and steps > 0:
        Q: torch.Tensor | None = None
        last = len(schedule) - 1
        for k, (a, b, c) in enumerate(schedule):
            A2 = symmul(A)
            P = b * A + c * A2
            P.diagonal(dim1=-2, dim2=-1).add_(a)
            Q = P if Q is None else torch.mm(P, Q)
            if k < last:
                P2 = symmul(P)
                A_next = torch.mm(P2, A)
                A = 0.5 * (A_next + A_next.T)
        assert Q is not None
        X = torch.mm(Q.to(compute_dtype), X)
    else:
        for k, (a, b, c) in enumerate(schedule):
            A_cur = A.to(compute_dtype) if k == 0 else symmul(X)
            B = b * A_cur + c * symmul(A_cur)
            X = a * X + torch.mm(B, X)
    if transposed:
        X = X.T
    return X.to(G.dtype)


def _ns_turbo4_batched_core(
    G: torch.Tensor,
    steps: int = 4,
    eps: float = 1e-7,
    coeffs: str = "default",
    *,
    force_gram: bool = False,
    small_block_fp32_dim: int | None = None,
    _force_fp32: bool = False,
) -> torch.Tensor:
    """Batched ``[N, R, C]`` counterpart of ``_ns_turbo4_single_core``."""
    assert G.ndim == 3
    schedule = _turbo4_coeff_schedule(coeffs, steps)
    force_fp32 = _force_fp32 or _ns_use_small_block_fp32(G, small_block_fp32_dim)
    compute_dtype = (
        torch.float32
        if (force_fp32 or G.device.type not in ("cuda", "xpu"))
        else torch.bfloat16
    )
    X = G.to(compute_dtype)
    transposed = X.size(1) > X.size(2)
    if transposed:
        X = X.transpose(-2, -1)
    gpu_bf16_xspace = (not force_fp32) and _turbo4_bf16_xspace(force_gram, G.device.type)
    if gpu_bf16_xspace:
        norm = X.float().norm(dim=(-2, -1), keepdim=True)
        X = (X.float() / (norm + eps)).to(compute_dtype)
        A_bf = symmul_batched(X)
        inflate = _ns_norm_inflation(coeffs)
        s = (A_bf.float().abs().sum(dim=-1) * (inflate * inflate)).clamp_min(eps).rsqrt()
        X = (s.unsqueeze(-1) * X.float()).to(compute_dtype)
        A0 = ((s.unsqueeze(-1) * A_bf.float()) * s.unsqueeze(-2)).to(compute_dtype)
        for k, (a, b, c) in enumerate(schedule):
            A_cur = A0 if k == 0 else symmul_batched(X)
            B = b * A_cur + c * symmul_batched(A_cur)
            X = a * X + torch.bmm(B, X)
        if transposed:
            X = X.transpose(-2, -1)
        return X.to(G.dtype)
    Xf = X.float()
    Xf = Xf / (Xf.norm(dim=(-2, -1), keepdim=True) + eps)
    A = symmul_batched(Xf)
    inflate = _ns_norm_inflation(coeffs)
    s = (A.abs().sum(dim=-1) * (inflate * inflate)).clamp_min(eps).rsqrt()
    X = (s.unsqueeze(-1) * Xf).to(compute_dtype)
    A = (s.unsqueeze(-1) * A) * s.unsqueeze(-2)
    use_gram = force_gram or (steps >= 2 and X.size(2) > _GRAM_SWITCH_ASPECT * X.size(1))
    if use_gram and steps > 0:
        Q: torch.Tensor | None = None
        last = len(schedule) - 1
        for k, (a, b, c) in enumerate(schedule):
            A2 = symmul_batched(A)
            P = b * A + c * A2
            P.diagonal(dim1=-2, dim2=-1).add_(a)
            Q = P if Q is None else torch.bmm(P, Q)
            if k < last:
                P2 = symmul_batched(P)
                A_next = torch.bmm(P2, A)
                A = 0.5 * (A_next + A_next.transpose(-2, -1))
        assert Q is not None
        X = torch.bmm(Q.to(compute_dtype), X)
    else:
        for k, (a, b, c) in enumerate(schedule):
            A_cur = A.to(compute_dtype) if k == 0 else symmul_batched(X)
            B = b * A_cur + c * symmul_batched(A_cur)
            X = a * X + torch.bmm(B, X)
    if transposed:
        X = X.transpose(-2, -1)
    return X.to(G.dtype)


def _can_mxfp8_ns(G: torch.Tensor) -> bool:
    if G.ndim != 2 or G.device.type != "cuda" or getattr(torch.version, "hip", None) is not None:
        return False
    from .lowprec_training import _TRITON_MXFP8_AVAILABLE, _is_blackwell_cuda

    r, c = int(G.shape[0]), int(G.shape[1])
    return (
        _TRITON_MXFP8_AVAILABLE
        and _is_blackwell_cuda(G.device)
        and (r % 32 == 0)
        and (c % 32 == 0)
        and min(r, c) >= 1024
        and (r * c) >= 4_194_304
    )


def _ns_turbo4_mxfp8_single_core(
    G: torch.Tensor,
    steps: int = 4,
    eps: float = 1e-7,
    coeffs: str = "default",
) -> torch.Tensor:
    """Blackwell sm_120 hybrid MXFP8 + BF16-polish AOL-preconditioned 4-step Newton-Schulz.

    Runs the initial AOL Gram + first ``steps - 1`` quintic iterations on Blackwell's 330 TFLOPS
    native MXFP8 pipe and executes the final polishing iteration in exact BF16 Tensor Core.
    Assumes ``_can_mxfp8_ns(G)`` has been verified by the caller.
    """
    assert G.ndim == 2
    from .lowprec_training import _call_mxfp8_scaled_mm

    schedule = _turbo4_coeff_schedule(coeffs, steps)
    X = G.to(torch.bfloat16)
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X.contiguous()
    norm = X.float().norm()
    X = (X.float() / (norm + eps)).to(torch.bfloat16)
    xq, xs = torch.ops.orrery.mxfp8_quant_row_blocked(X)
    A_bf = _call_mxfp8_scaled_mm(xq, xq.t(), xs, xs, torch.bfloat16)
    inflate = _ns_norm_inflation(coeffs)
    s = (A_bf.float().abs().sum(dim=-1) * (inflate * inflate)).clamp_min(eps).rsqrt()
    X = (s.unsqueeze(-1) * X.float()).to(torch.bfloat16)
    A0 = ((s.unsqueeze(-1) * A_bf.float()) * s.unsqueeze(-2)).to(torch.bfloat16)
    last = len(schedule) - 1
    for k, (a, b, c_coef) in enumerate(schedule):
        if k < last:
            if k == 0:
                A_cur = A0
                xct, xcs = torch.ops.orrery.mxfp8_quant_col_blocked(X)
            else:
                xq, xs, xct, xcs = torch.ops.orrery.mxfp8_quant_dual_blocked(X)
                A_cur = _call_mxfp8_scaled_mm(xq, xq.t(), xs, xs, torch.bfloat16)
            # Compute small [R, R] A^2 in exact BF16 and split B's O(1) diagonal before MXFP8 quant
            # so diagonal entries do not poison 32-element off-diagonal block scales (cos_sim > 0.996).
            A2 = symmul(A_cur)
            B = (b * A_cur + c_coef * A2).to(torch.bfloat16)
            db = B.diagonal().clone()
            B.diagonal().zero_()
            bq, bs = torch.ops.orrery.mxfp8_quant_row_blocked(B)
            BX = _call_mxfp8_scaled_mm(bq, xct.t(), bs, xcs, torch.bfloat16)
            X = ((a + db).unsqueeze(-1) * X + BX).to(torch.bfloat16)
        else:
            A_cur = symmul(X)
            B = b * A_cur + c_coef * symmul(A_cur)
            X = a * X + torch.mm(B, X)
    if transposed:
        X = X.T
    return X.to(G.dtype)


def _get_compiled_ns_turbo4_mxfp8_single(steps: int, coeffs: str = "default"):
    key = (steps, coeffs)
    fn = _COMPILED_NS_TURBO4_MXFP8_SINGLE.get(key)
    if fn is None:
        def _fixed(G: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
            return _ns_turbo4_mxfp8_single_core(G, steps=steps, eps=eps, coeffs=coeffs)

        fn = torch.compile(_fixed)
        _COMPILED_NS_TURBO4_MXFP8_SINGLE[key] = fn
    return fn


@torch.no_grad()
def newton_schulz_turbo4_mxfp8(
    G: torch.Tensor,
    steps: int = 4,
    eps: float = 1e-7,
    compiled: bool = False,
    coeffs: str = "default",
    *,
    small_block_fp32_dim: int | None = None,
) -> torch.Tensor:
    """Blackwell hybrid MXFP8 + BF16-polish 4-step Turbo-Muon Newton-Schulz."""
    if _ns_use_small_block_fp32(G, small_block_fp32_dim) or not _can_mxfp8_ns(G):
        return newton_schulz_turbo4(
            G, steps=steps, eps=eps, compiled=compiled, coeffs=coeffs, small_block_fp32_dim=small_block_fp32_dim
        )
    if compiled:
        return _get_compiled_ns_turbo4_mxfp8_single(steps, coeffs)(G, eps=eps)
    return _ns_turbo4_mxfp8_single_core(G, steps=steps, eps=eps, coeffs=coeffs)


def _can_rocm_fp8_ns(G: torch.Tensor) -> bool:
    if G.ndim != 2 or G.device.type != "cuda" or getattr(torch.version, "hip", None) is None:
        return False
    r, c = int(G.shape[0]), int(G.shape[1])
    if (r % 16 != 0) or (c % 16 != 0) or min(r, c) < 1024 or (r * c) < 4_194_304:
        return False
    from .lowprec_training import _use_rocm_rdna4_fp8_hip_kernels, is_rocm_rdna4_device

    return bool(is_rocm_rdna4_device(G.device) and _use_rocm_rdna4_fp8_hip_kernels(G.device))


def _ns_turbo4_fp8_single_core(
    G: torch.Tensor,
    steps: int = 4,
    eps: float = 1e-7,
    coeffs: str = "default",
) -> torch.Tensor:
    """RDNA 4 (gfx12*) hybrid OCP FP8 tensorwise + BF16-polish AOL-preconditioned 4-step Newton-Schulz.

    Runs the initial AOL Gram + first ``steps - 1`` large rectangular matmuls on RDNA 4's ~140-160 TFLOPS
    OCP ``e4m3fn`` pipe (with diagonal-split on ``B`` for full off-diagonal dynamic range) and executes the
    small ``[R, R]`` ``A^2`` products plus the final polishing iteration in exact BF16.
    """
    assert G.ndim == 2
    from .lowprec_training import _call_scaled_mm

    schedule = _turbo4_coeff_schedule(coeffs, steps)
    X = G.to(torch.bfloat16)
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X.contiguous()
    norm = X.float().norm()
    X = (X.float() / (norm + eps)).to(torch.bfloat16)
    xq, sx = torch.ops.orrery.rocm_fp8_quantize_e4m3(X)
    A_bf = _call_scaled_mm(xq, xq.t(), sx, sx, torch.bfloat16)
    inflate = _ns_norm_inflation(coeffs)
    s = (A_bf.float().abs().sum(dim=-1) * (inflate * inflate)).clamp_min(eps).rsqrt()
    X = (s.unsqueeze(-1) * X.float()).to(torch.bfloat16)
    A0 = ((s.unsqueeze(-1) * A_bf.float()) * s.unsqueeze(-2)).to(torch.bfloat16)
    last = len(schedule) - 1
    for k, (a, b, c_coef) in enumerate(schedule):
        if k < last:
            xq, xtq, sx = torch.ops.orrery.rocm_fp8_quantize_e4m3_dual(X)
            A_cur = A0 if k == 0 else _call_scaled_mm(xq, xq.t(), sx, sx, torch.bfloat16)
            A2 = symmul(A_cur)
            B = (b * A_cur + c_coef * A2).to(torch.bfloat16)
            db = B.diagonal().clone()
            B.diagonal().zero_()
            bq, sb = torch.ops.orrery.rocm_fp8_quantize_e4m3(B)
            BX = _call_scaled_mm(bq, xtq.t(), sb, sx, torch.bfloat16)
            X = ((a + db).unsqueeze(-1) * X + BX).to(torch.bfloat16)
        else:
            A_cur = symmul(X)
            B = b * A_cur + c_coef * symmul(A_cur)
            X = a * X + torch.mm(B, X)
    if transposed:
        X = X.T
    return X.to(G.dtype)


def _get_compiled_ns_turbo4_fp8_single(steps: int, coeffs: str = "default"):
    key = (steps, coeffs)
    fn = _COMPILED_NS_TURBO4_FP8_SINGLE.get(key)
    if fn is None:
        def _fixed(G: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
            return _ns_turbo4_fp8_single_core(G, steps=steps, eps=eps, coeffs=coeffs)

        fn = torch.compile(_fixed)
        _COMPILED_NS_TURBO4_FP8_SINGLE[key] = fn
    return fn


@torch.no_grad()
def newton_schulz_turbo4_fp8(
    G: torch.Tensor,
    steps: int = 4,
    eps: float = 1e-7,
    compiled: bool = False,
    coeffs: str = "default",
    *,
    small_block_fp32_dim: int | None = None,
) -> torch.Tensor:
    """RDNA 4 hybrid OCP FP8 tensorwise + BF16-polish 4-step Turbo-Muon Newton-Schulz."""
    if _ns_use_small_block_fp32(G, small_block_fp32_dim) or not _can_rocm_fp8_ns(G):
        return newton_schulz_turbo4(
            G, steps=steps, eps=eps, compiled=compiled, coeffs=coeffs, small_block_fp32_dim=small_block_fp32_dim
        )
    if compiled:
        return _get_compiled_ns_turbo4_fp8_single(steps, coeffs)(G, eps=eps)
    return _ns_turbo4_fp8_single_core(G, steps=steps, eps=eps, coeffs=coeffs)


def _get_compiled_ns_gram_single(
    steps: int, coeffs: str = "default", force_gram: bool = False, force_fp32: bool = False
):
    key = (steps, coeffs, force_gram, bool(force_fp32))
    fn = _COMPILED_NS_GRAM_SINGLE.get(key)
    if fn is None:
        def _fixed(G: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
            return _ns_gram_single_core(
                G, steps=steps, eps=eps, coeffs=coeffs, force_gram=force_gram, _force_fp32=force_fp32
            )

        fn = torch.compile(_fixed)
        _COMPILED_NS_GRAM_SINGLE[key] = fn
    return fn


def _get_compiled_ns_gram_batched(
    steps: int, coeffs: str = "default", force_gram: bool = False, force_fp32: bool = False
):
    key = (steps, coeffs, force_gram, bool(force_fp32))
    fn = _COMPILED_NS_GRAM_BATCHED.get(key)
    if fn is None:
        def _fixed(G: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
            return _ns_gram_batched_core(
                G, steps=steps, eps=eps, coeffs=coeffs, force_gram=force_gram, _force_fp32=force_fp32
            )

        fn = torch.compile(_fixed)
        _COMPILED_NS_GRAM_BATCHED[key] = fn
    return fn


def _get_compiled_ns_turbo4_single(
    steps: int, coeffs: str = "default", force_gram: bool = False, force_fp32: bool = False
):
    key = (steps, coeffs, force_gram, bool(force_fp32))
    fn = _COMPILED_NS_TURBO4_SINGLE.get(key)
    if fn is None:
        def _fixed(G: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
            return _ns_turbo4_single_core(
                G, steps=steps, eps=eps, coeffs=coeffs, force_gram=force_gram, _force_fp32=force_fp32
            )

        fn = torch.compile(_fixed)
        _COMPILED_NS_TURBO4_SINGLE[key] = fn
    return fn


def _get_compiled_ns_turbo4_batched(
    steps: int, coeffs: str = "default", force_gram: bool = False, force_fp32: bool = False
):
    key = (steps, coeffs, force_gram, bool(force_fp32))
    fn = _COMPILED_NS_TURBO4_BATCHED.get(key)
    if fn is None:
        def _fixed(G: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
            return _ns_turbo4_batched_core(
                G, steps=steps, eps=eps, coeffs=coeffs, force_gram=force_gram, _force_fp32=force_fp32
            )

        fn = torch.compile(_fixed)
        _COMPILED_NS_TURBO4_BATCHED[key] = fn
    return fn


@torch.no_grad()
def newton_schulz_gram(
    G: torch.Tensor,
    steps: int = 5,
    eps: float = 1e-7,
    compiled: bool = False,
    coeffs: str = "default",
    *,
    force_gram: bool = False,
    small_block_fp32_dim: int | None = None,
) -> torch.Tensor:
    """Dion3 / Polar-Switch Gram-NS (exact mathematical equivalence to 5-step quintic NS)."""
    force_fp32 = _ns_use_small_block_fp32(G, small_block_fp32_dim)
    if compiled and G.device.type in ("cuda", "xpu"):
        return _get_compiled_ns_gram_single(steps, coeffs, force_gram, force_fp32)(G, eps=eps)
    return _ns_gram_single_core(
        G, steps=steps, eps=eps, coeffs=coeffs, force_gram=force_gram, _force_fp32=force_fp32
    )


@torch.no_grad()
def newton_schulz_gram_batched(
    G: torch.Tensor,
    steps: int = 5,
    eps: float = 1e-7,
    compiled: bool = False,
    coeffs: str = "default",
    *,
    force_gram: bool = False,
    small_block_fp32_dim: int | None = None,
) -> torch.Tensor:
    """Shape-batched Dion3 / Polar-Switch Gram-NS over ``[N, R, C]``."""
    force_fp32 = _ns_use_small_block_fp32(G, small_block_fp32_dim)
    if compiled and G.device.type in ("cuda", "xpu"):
        return _get_compiled_ns_gram_batched(steps, coeffs, force_gram, force_fp32)(G, eps=eps)
    return _ns_gram_batched_core(
        G, steps=steps, eps=eps, coeffs=coeffs, force_gram=force_gram, _force_fp32=force_fp32
    )


@torch.no_grad()
def newton_schulz_turbo4(
    G: torch.Tensor,
    steps: int = 4,
    eps: float = 1e-7,
    compiled: bool = False,
    coeffs: str = "default",
    *,
    force_gram: bool = False,
    small_block_fp32_dim: int | None = None,
) -> torch.Tensor:
    """Turbo-Muon AOL-preconditioned 4-step Newton-Schulz (arXiv:2512.04632v2)."""
    force_fp32 = _ns_use_small_block_fp32(G, small_block_fp32_dim)
    if compiled and G.device.type in ("cuda", "xpu"):
        return _get_compiled_ns_turbo4_single(steps, coeffs, force_gram, force_fp32)(G, eps=eps)
    return _ns_turbo4_single_core(
        G, steps=steps, eps=eps, coeffs=coeffs, force_gram=force_gram, _force_fp32=force_fp32
    )


@torch.no_grad()
def newton_schulz_turbo4_batched(
    G: torch.Tensor,
    steps: int = 4,
    eps: float = 1e-7,
    compiled: bool = False,
    coeffs: str = "default",
    *,
    force_gram: bool = False,
    small_block_fp32_dim: int | None = None,
) -> torch.Tensor:
    """Shape-batched Turbo-Muon AOL-preconditioned 4-step Newton-Schulz over ``[N, R, C]``."""
    force_fp32 = _ns_use_small_block_fp32(G, small_block_fp32_dim)
    if compiled and G.device.type in ("cuda", "xpu"):
        return _get_compiled_ns_turbo4_batched(steps, coeffs, force_gram, force_fp32)(G, eps=eps)
    return _ns_turbo4_batched_core(
        G, steps=steps, eps=eps, coeffs=coeffs, force_gram=force_gram, _force_fp32=force_fp32
    )


@torch.no_grad()
def newton_schulz_5(
    G: torch.Tensor,
    steps: int | None = None,
    eps: float = 1e-7,
    compiled: bool = False,
    coeffs: str = "default",
    mode: str = "standard",
    *,
    small_block_fp32_dim: int | None = None,
) -> torch.Tensor:
    if mode == "standard":
        resolved = 5 if steps is None else int(steps)
        force_fp32 = _ns_use_small_block_fp32(G, small_block_fp32_dim)
        if compiled and G.device.type in ("cuda", "xpu"):
            return _get_compiled_ns5_single(resolved, coeffs, force_fp32)(G, eps=eps)
        return _ns5_single_core(G, steps=resolved, eps=eps, coeffs=coeffs, _force_fp32=force_fp32)
    if mode == "gram":
        resolved = 5 if steps is None else int(steps)
        return newton_schulz_gram(
            G, steps=resolved, eps=eps, compiled=compiled, coeffs=coeffs, small_block_fp32_dim=small_block_fp32_dim
        )
    if mode == "turbo4":
        resolved = 4 if steps is None else int(steps)
        return newton_schulz_turbo4(
            G, steps=resolved, eps=eps, compiled=compiled, coeffs=coeffs, small_block_fp32_dim=small_block_fp32_dim
        )
    if mode == "turbo4_mxfp8":
        resolved = 4 if steps is None else int(steps)
        return newton_schulz_turbo4_mxfp8(
            G, steps=resolved, eps=eps, compiled=compiled, coeffs=coeffs, small_block_fp32_dim=small_block_fp32_dim
        )
    if mode == "turbo4_fp8":
        resolved = 4 if steps is None else int(steps)
        return newton_schulz_turbo4_fp8(
            G, steps=resolved, eps=eps, compiled=compiled, coeffs=coeffs, small_block_fp32_dim=small_block_fp32_dim
        )
    raise ValueError(f"mode must be one of {ALL_NS_MODES}, got {mode!r}")


@torch.no_grad()
def newton_schulz_5_batched(
    G: torch.Tensor,
    steps: int | None = None,
    eps: float = 1e-7,
    compiled: bool = False,
    coeffs: str = "default",
    mode: str = "standard",
    *,
    small_block_fp32_dim: int | None = None,
) -> torch.Tensor:
    """Shape-batched quintic Newton-Schulz over `[N, R, C]` via batched `bmm`."""
    if mode == "standard":
        resolved = 5 if steps is None else int(steps)
        force_fp32 = _ns_use_small_block_fp32(G, small_block_fp32_dim)
        if compiled and G.device.type in ("cuda", "xpu"):
            return _get_compiled_ns5_batched(resolved, coeffs, force_fp32)(G, eps=eps)
        return _ns5_batched_core(G, steps=resolved, eps=eps, coeffs=coeffs, _force_fp32=force_fp32)
    if mode == "gram":
        resolved = 5 if steps is None else int(steps)
        return newton_schulz_gram_batched(
            G, steps=resolved, eps=eps, compiled=compiled, coeffs=coeffs, small_block_fp32_dim=small_block_fp32_dim
        )
    if mode == "turbo4":
        resolved = 4 if steps is None else int(steps)
        return newton_schulz_turbo4_batched(
            G, steps=resolved, eps=eps, compiled=compiled, coeffs=coeffs, small_block_fp32_dim=small_block_fp32_dim
        )
    if mode == "turbo4_mxfp8":
        resolved = 4 if steps is None else int(steps)
        out = torch.empty_like(G)
        for i in range(G.shape[0]):
            out[i].copy_(
                newton_schulz_turbo4_mxfp8(
                    G[i],
                    steps=resolved,
                    eps=eps,
                    compiled=compiled,
                    coeffs=coeffs,
                    small_block_fp32_dim=small_block_fp32_dim,
                )
            )
        return out
    if mode == "turbo4_fp8":
        resolved = 4 if steps is None else int(steps)
        out = torch.empty_like(G)
        for i in range(G.shape[0]):
            out[i].copy_(
                newton_schulz_turbo4_fp8(
                    G[i],
                    steps=resolved,
                    eps=eps,
                    compiled=compiled,
                    coeffs=coeffs,
                    small_block_fp32_dim=small_block_fp32_dim,
                )
            )
        return out
    raise ValueError(f"mode must be one of {ALL_NS_MODES}, got {mode!r}")


_NORMUON_EPS = 1e-8

OPTIM_STATE_DTYPES: dict[str, torch.dtype] = {"fp32": torch.float32, "bf16": torch.bfloat16}
DEFAULT_MUON_INT8_BLOCK_SIZE: int = 2048
_SR_CHUNK_ELEMS = 1 << 24  # bounds the fp32/int32 temporaries of a stochastic-rounding store to ~64 MB each


def resolve_state_dtype(value: Any, *, allow_int8: bool = False) -> torch.dtype:
    """``"fp32"`` / ``"bf16"`` (and optionally ``"int8"``) -> the dtype of the optimizer's moment buffers."""
    if allow_int8 and (value == "int8" or value is torch.int8):
        return torch.int8
    if isinstance(value, torch.dtype):
        if value in OPTIM_STATE_DTYPES.values():
            return value
    elif value in OPTIM_STATE_DTYPES:
        return OPTIM_STATE_DTYPES[value]
    valid = sorted((*OPTIM_STATE_DTYPES, "int8")) if allow_int8 else sorted(OPTIM_STATE_DTYPES)
    raise ValueError(f"optimizer state dtype must be one of {valid}, got {value!r}")


@torch.no_grad()
def quantize_blockwise_int8(
    tensor: torch.Tensor,
    block_size: int = DEFAULT_MUON_INT8_BLOCK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``tensor`` symmetrically per contiguous block of ``block_size`` elements into int8 + fp32 scales.

    Zero blocks and non-finite blocks receive a finite unit scale ``1.0`` so dequantization never produces NaN/Inf
    or divides by zero. Returns ``(q_int8_same_shape, scales_fp32_1d)``.
    """
    bs = int(block_size)
    if bs < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size!r}")
    flat = tensor.detach().float().reshape(-1)
    numel = flat.numel()
    if numel == 0:
        return (
            torch.empty(tensor.shape, dtype=torch.int8, device=tensor.device),
            torch.empty(0, dtype=torch.float32, device=tensor.device),
        )
    rem = numel % bs
    padded = flat if rem == 0 else torch.cat([flat, flat.new_zeros(bs - rem)], dim=0)
    blocks = padded.view(-1, bs)
    amax = blocks.abs().amax(dim=-1)
    raw_scale = amax / 127.0
    safe = torch.isfinite(raw_scale) & (raw_scale > 0.0)
    scale = torch.where(safe, raw_scale, torch.ones_like(amax))
    scaled = torch.nan_to_num(blocks / scale.unsqueeze(-1), nan=0.0, posinf=127.0, neginf=-127.0)
    q_blocks = torch.clamp(torch.round(scaled), -127, 127).to(torch.int8)
    q = q_blocks.reshape(-1)[:numel].reshape(tensor.shape).contiguous()
    return q, scale.to(torch.float32).contiguous()


@torch.no_grad()
def dequantize_blockwise_int8(
    q: torch.Tensor,
    scales: torch.Tensor,
    block_size: int = DEFAULT_MUON_INT8_BLOCK_SIZE,
) -> torch.Tensor:
    """Reconstruct an fp32 tensor of shape ``q.shape`` from symmetric blockwise int8 ``q`` and ``scales``."""
    bs = int(block_size)
    if bs < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size!r}")
    numel = q.numel()
    if numel == 0:
        return torch.empty(q.shape, dtype=torch.float32, device=q.device)
    expected_blocks = (numel + bs - 1) // bs
    if scales.numel() != expected_blocks:
        raise ValueError(
            f"scales length {scales.numel()} does not match numel={numel} with block_size={bs} (expected {expected_blocks})"
        )
    q_flat = q.reshape(-1).float()
    rem = numel % bs
    padded = q_flat if rem == 0 else torch.cat([q_flat, q_flat.new_zeros(bs - rem)], dim=0)
    blocks = padded.view(expected_blocks, bs)
    sc = scales.to(device=q.device, dtype=torch.float32).view(expected_blocks, 1)
    return (blocks * sc).reshape(-1)[:numel].reshape(q.shape).contiguous()


@torch.no_grad()
def store_state_(dst: torch.Tensor, src: torch.Tensor, generator: torch.Generator | None = None) -> None:
    """Write the fp32 ``src`` into the moment buffer ``dst``. A same-dtype ``dst`` is a plain copy; a bf16 ``dst``
    is written with unbiased stochastic rounding.

    Round-to-nearest into bf16 (8 significant bits) is biased for an EMA: ``v <- b v + (1-b) x`` changes ``v`` by
    far less than half an ulp once ``x`` is close to ``v``, so it sticks, and a slowly decaying buffer rounds back
    up. Stochastic rounding adds a uniform 16-bit integer below the bf16 mantissa to the fp32 bit pattern and
    truncates, so the stored value is correct in expectation. ``src`` is not modified; ``dst`` must be contiguous.

    Non-finite elements (inf, NaN of any payload) are copied through unperturbed: the noise is zeroed there so the
    integer add can never carry into the sign bit (or overflow int32), and the rounded result is discarded for them
    (a payload held only in the low 16 bits would otherwise be truncated to inf). Finite magnitudes saturate at the
    largest finite bf16 bit pattern (``0x7f7f0000``) rather than overflowing ``0x7f7fffff + noise`` to ``+/-inf``,
    matching ``_muon_triton._triton_sr_muon_update_kernel``.
    """
    if dst.dtype == src.dtype or dst.dtype != torch.bfloat16 or src.dtype != torch.float32:
        dst.copy_(src)
        return
    flat_dst = dst.view(-1)
    flat_src = src.reshape(-1)
    sign_mask = -(1 << 31)  # 0x80000000 in two's-complement int32
    for i in range(0, flat_src.numel(), _SR_CHUNK_ELEMS):
        original = flat_src[i : i + _SR_CHUNK_ELEMS]
        chunk = original.clone()
        nonfinite = ~torch.isfinite(original)
        bits = chunk.view(torch.int32)
        noise = torch.randint(0, 1 << 16, bits.shape, dtype=torch.int32, device=chunk.device, generator=generator)
        noise.masked_fill_(nonfinite, 0)
        sign = bits & sign_mask
        mag = bits & 0x7FFFFFFF
        rounded_mag = ((mag + noise) & 0x7FFF0000).clamp_max_(0x7F7F0000)
        bits.copy_(sign | rounded_mag)
        # exact for finite values: the low 16 bits are already zero; non-finite ones keep their own bits (NaN stays NaN)
        flat_dst[i : i + _SR_CHUNK_ELEMS].copy_(torch.where(nonfinite, original, chunk))


@torch.no_grad()
def normuon_normalize_(
    orth: torch.Tensor,
    v_views: list[torch.Tensor],
    beta2: float,
    eps: float = _NORMUON_EPS,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """NorMuon: per-neuron (row) second-moment normalisation of orthogonalised updates.

    ``orth`` is ``[N, R, C]``; ``v_views`` holds ``N`` buffers of shape ``[R, 1]`` (one per matrix, updated in
    place; float32, or bf16 written back by stochastic rounding with ``generator`` while the update math stays
    fp32): ``v <- beta2 v + (1 - beta2) mean_cols(orth^2)``. Each row is divided by ``sqrt(v) + eps``
    and every matrix is rescaled back to its pre-normalisation Frobenius norm, so only the *distribution* of
    update magnitude over neurons changes, not the overall step size. No bias correction is applied: it would
    multiply all rows by one scalar, which the norm-preserving rescale removes anyway.
    """
    o = orth.float()
    v = torch.stack(v_views, dim=0).float()  # no copy-cast for float32 buffers beyond the stack itself
    v.lerp_(o.square().mean(dim=-1, keepdim=True), 1.0 - beta2)
    for view, new in zip(v_views, v.unbind(0)):
        store_state_(view, new, generator)
    out = o / (v.sqrt() + eps)
    before = o.norm(dim=(-2, -1), keepdim=True)
    after = out.norm(dim=(-2, -1), keepdim=True)
    out = out * (before / after.clamp_min(1e-30))
    return out.to(orth.dtype)


@torch.no_grad()
def normuon_normalize_fused_(
    orth: torch.Tensor,
    v_views: list[torch.Tensor],
    beta2: float,
    eps: float = _NORMUON_EPS,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Fused 2-pass NorMuon row-norm update (mathematically identical to ``normuon_normalize_``).

    Computes per-row L2 norms ``rn`` in a single fp32-accumulated reduction without materialising an ``[N, R, C]``
    ``o.square()`` buffer, derives both the pre-normalisation and post-normalisation Frobenius norms directly from
    ``rn`` (shape ``[N, R, 1]``) with zero extra full-matrix scans, and applies the combined per-row scale factor in
    one final pass. Cuts HBM/GDDR traffic by ~3.5x and eliminates 3 full-tensor fp32 allocations.
    """
    cols = max(1, int(orth.size(-1)))
    rn = torch.linalg.vector_norm(orth, dim=-1, keepdim=True, dtype=torch.float32)
    row_ms = (rn / math.sqrt(cols)).square()
    v = torch.stack(v_views, dim=0).float()
    v.lerp_(row_ms, 1.0 - beta2)
    for view, new in zip(v_views, v.unbind(0)):
        store_state_(view, new, generator)
    inv_std = (v.sqrt() + eps).reciprocal()
    before = torch.linalg.vector_norm(rn, dim=-2, keepdim=True)
    after = torch.linalg.vector_norm(rn * inv_std, dim=-2, keepdim=True)
    row_scale = inv_std * (before / after.clamp_min(1e-30))
    if orth.dtype == torch.float32:
        return orth * row_scale
    return (orth.float() * row_scale).to(orth.dtype)


@torch.no_grad()
def _muon_gs_project(orth: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """MuonGS radial Gram-Schmidt projection (arXiv:2610.37647): project out component of ``orth`` parallel to ``w`` in FP32.

    Supports both 2-D ``[R, C]`` and batched 3-D ``[N, R, C]`` slice tensors.
    """
    w_f = w.detach().float()
    d_f = orth.float()
    coeff = (d_f * w_f).sum(dim=(-2, -1), keepdim=True) / (w_f.square().sum(dim=(-2, -1), keepdim=True) + 1e-12)
    return (d_f - coeff * w_f).to(orth.dtype)


@torch.no_grad()
def _cautious_decay_(p: torch.Tensor, direction: torch.Tensor, lr_wd: float) -> None:
    """Decoupled weight decay applied only where the update agrees with the parameter's sign.

    ``direction`` is the quantity the optimizer SUBTRACTS (times lr) from ``p``; where ``sign(direction) ==
    sign(p)`` the step itself moves the weight toward zero, so decay is consistent with it, elsewhere the
    update is growing |p| and decay is skipped (Cautious Weight Decay). Must run before ``p`` is updated.
    """
    mask = (p * direction.to(p.dtype)) > 0
    p.sub_(p * mask.to(p.dtype), alpha=lr_wd)


@torch.no_grad()
def _cautious_decay_foreach_(
    params: list[torch.Tensor], directions: list[torch.Tensor], lr_wd: float
) -> None:
    """``_cautious_decay_`` over a list of same-device, same-dtype parameters in four foreach launches instead of
    three kernels per parameter. ``directions`` must already be in the parameters' dtype. Identical to the
    per-parameter form except for NaN products (the per-parameter form skips them, this one propagates NaN into
    ``p``, which the NaN direction would do on the very next ``p.add_`` anyway)."""
    if not params:
        return
    mask = torch._foreach_mul(params, directions)
    torch._foreach_sign_(mask)
    torch._foreach_clamp_min_(mask, 0.0)  # 1 where sign(p) == sign(direction), else 0
    torch._foreach_mul_(mask, params)
    torch._foreach_add_(params, mask, alpha=-lr_wd)


def _timing_sync(enabled: bool) -> None:
    """Wait for queued CUDA work so a ``perf_counter`` interval measures the work, not its launch.

    Optimizer step timers (``core_step_ms`` / ``engram_step_ms``) are unsynchronised by default: CUDA
    kernels are asynchronous, so they then report launch time only and under-count GPU work. Set
    ``optimizer.sync_timing = True`` (``train_lm.py --sync-optimizer-timing``) to bracket each timed
    region with ``torch.cuda.synchronize()``. That costs two host syncs per timed region and changes
    no update maths.
    """
    if enabled and torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.synchronize()


def _resolve_muon_split_sizes(p: torch.nn.Parameter, group: dict[str, Any]) -> tuple[int, ...] | None:
    """Return explicit dim-0 split sizes for a fused 2D parameter, or ``None`` for an unsplit parameter.

    ``p._muon_split_sizes`` takes precedence over ``p._muon_split_dim0`` / ``group["split_dim0"]`` so unequal
    fused projections (such as GQA ``qkv_proj`` with ``(q_dim, kv_dim, kv_dim)``) orthogonalise and scale each
    logical matrix independently even when ``sum(sizes)`` happens to be divisible by 3.
    """
    if p.ndim != 2:
        return None
    raw_sizes = getattr(p, "_muon_split_sizes", None)
    if raw_sizes is not None:
        sizes = tuple(int(s) for s in raw_sizes)
        if not sizes or any(s <= 0 for s in sizes) or sum(sizes) != p.shape[0]:
            raise ValueError(
                f"Invalid _muon_split_sizes={raw_sizes!r} for parameter of shape {tuple(p.shape)}: "
                f"sizes must be positive ints summing to dim 0 ({p.shape[0]})."
            )
        return sizes if len(sizes) > 1 else None
    split_n = int(getattr(p, "_muon_split_dim0", group.get("split_dim0", 1)))
    if split_n > 1 and p.shape[0] % split_n == 0:
        return (p.shape[0] // split_n,) * split_n
    return None


def _is_contiguous_slices(slices: tuple[tuple[int, int], ...]) -> bool:
    return all(slices[i + 1][0] == slices[i][0] + slices[i][1] for i in range(len(slices) - 1))


def _find_engram_module(model: torch.nn.Module) -> Any:
    raw = getattr(model, "_orig_mod", model)
    inner = getattr(raw, "model", raw)
    inner = getattr(inner, "_orig_mod", inner)
    return getattr(inner, "engram", None)


def core_parameters(model: torch.nn.Module) -> list[torch.nn.Parameter]:
    """Return trainable GPU/core parameters excluding CPU-offloaded Engram tables (for fast grad clipping)."""
    out = []
    seen: set[int] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if "engram.table" in name.lower() and p.device.type == "cpu":
            continue
        out.append(p)
    return out


def engram_cpu_grads_finite(model: torch.nn.Module) -> bool:
    """False if a CPU-offloaded Engram table holds a non-finite gradient in a row the optimizer will update.

    ``core_parameters`` (and so the gradient-norm guard) leaves the CPU table out, so this covers it. Only
    the rows touched this step are read (the sparse optimizer reads no others), through CPU tensors only:
    no CUDA synchronisation and no scan of the whole table. Call before ``optimizer.step()`` (which drains
    the touched-row list). True when there is no CPU table or no gradient. A sparse gradient, or a dense one with no touched-row
    list, is scanned in full (that is what the optimizer would then read).
    """
    engram = _find_engram_module(model)
    table = getattr(engram, "table", None)
    weight = getattr(table, "weight", None)
    if weight is None or weight.device.type != "cpu" or weight.grad is None:
        return True
    grad = weight.grad
    if grad.is_sparse:
        return bool(torch.isfinite(grad.coalesce().values()).all())
    chunks = getattr(engram, "_touched_bucket_chunks", None)
    if not chunks:
        # No row list: the optimizer would fall back to a dense update, so scan the whole gradient.
        return bool(torch.isfinite(grad).all())
    rows = torch.unique(torch.cat(chunks)).to(device=grad.device, dtype=torch.int64)
    return bool(torch.isfinite(grad.index_select(0, rows)).all())


def _extract_raw_state_tensors(
    param_groups: list[dict[str, Any]],
    state_dict: dict[str, Any],
    keys: tuple[str, ...],
) -> dict[tuple[int, int], dict[str, torch.Tensor]]:
    """Capture exact-dtype state tensors before PyTorch's Optimizer.load_state_dict casts them."""
    saved: dict[tuple[int, int], dict[str, torch.Tensor]] = {}
    sd_state = state_dict.get("state", {})
    sd_groups = state_dict.get("param_groups", [])
    for g_idx, (grp, sd_grp) in enumerate(zip(param_groups, sd_groups)):
        sd_pids = sd_grp.get("params", [])
        for p_idx, pid in enumerate(sd_pids):
            entry = sd_state.get(pid)
            if not isinstance(entry, dict):
                continue
            kept = {k: entry[k] for k in keys if k in entry and isinstance(entry[k], torch.Tensor)}
            if kept:
                saved[(g_idx, p_idx)] = kept
    return saved


def _strip_state_keys(state_dict: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    """A shallow copy of ``state_dict`` whose per-parameter entries lack the tensor entries named in ``keys``.

    ``Optimizer.load_state_dict`` casts every floating state tensor to the parameter's dtype and device, which for
    bf16 optimizer state would materialise a full fp32 copy of it only for the caller to replace it again. Handing
    it this stripped copy (after ``_extract_raw_state_tensors`` captured the originals) avoids that transient. The
    caller's dict and tensors are not modified.
    """
    out = dict(state_dict)
    out["state"] = {
        pid: ({k: v for k, v in entry.items() if not (k in keys and isinstance(v, torch.Tensor))} if isinstance(entry, dict) else entry)
        for pid, entry in state_dict.get("state", {}).items()
    }
    return out


try:  # resolved once: this guard runs for every Muon parameter on every step
    from torch.distributed.tensor import DTensor as _DTensor
except Exception:  # torch built without torch.distributed, or an older torch without the public DTensor module
    _DTensor = None


def _is_sharded_param(p: torch.Tensor) -> bool:
    """True for an FSDP1 flat parameter or sharded view, or an FSDP2/tensor-parallel ``DTensor`` (a shard, not the whole matrix).

    A real FSDP1 ``FlatParameter`` is built with ``nn.Parameter.__new__`` and so reports ``type(p).__name__ ==
    'Parameter'``; it is recognised by the ``_is_flat_param`` flag its metaclass tests. ``use_orig_params=True`` sharded
    views are plain Parameters marked ``_fsdp_flattened`` (torch.distributed.fsdp._common_utils.FSDP_FLATTENED).
    """
    if getattr(p, "_is_flat_param", False) or getattr(p, "_fsdp_flattened", False):
        return True
    if type(p).__name__ == "DTensor":
        return True
    return _DTensor is not None and isinstance(p, _DTensor)


def _plain(value: Any) -> Any:
    """``value`` with lists turned into tuples, so a checkpoint round-tripped through JSON compares equal."""
    return tuple(value) if isinstance(value, (list, tuple)) else value


def _install_state_tensor(src: torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """``src`` on ``device`` as ``dtype``, contiguous and owned by the optimizer."""
    t = src.to(device=device, dtype=dtype).contiguous()
    return t.clone() if t is src else t


def _step_sparse_engram_params(
    params: list[torch.nn.Parameter],
    state: dict[torch.nn.Parameter, dict[str, Any]],
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    touched_idx: torch.Tensor | None,
) -> tuple[int, int]:
    """Shared Sparse Row-Only Lazy CPU Engram Adam (with GPU/dense fallback).

    Returns `(newly_occupied_buckets, unique_rows_this_step)`.
    """
    newly_occupied = 0
    unique_rows = 0
    for p in params:
        if p.grad is None:
            continue
        if p.grad.is_sparse:
            g_sp = p.grad.coalesce()
            if g_sp._nnz() == 0:
                continue
            idx = g_sp.indices()[0]
            g_rows = g_sp.values().float()
            st = state[p]
            if "exp_avg" not in st:
                st["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                st["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                st["row_step"] = torch.zeros(p.size(0), dtype=torch.int64, device=p.device)
            unique_rows += int(idx.numel())
            m_rows = st["exp_avg"].index_select(0, idx)
            v_rows = st["exp_avg_sq"].index_select(0, idx)
            prev_steps = st["row_step"].index_select(0, idx)
            newly_occupied += int((prev_steps == 0).sum().item())
            r_steps = prev_steps + 1
            m_rows.mul_(beta1).add_(g_rows, alpha=1.0 - beta1)
            v_rows.mul_(beta2).addcmul_(g_rows, g_rows, value=1.0 - beta2)
            r_f = r_steps.float().unsqueeze(-1)
            bc1 = 1.0 - (beta1 ** r_f)
            bc2 = 1.0 - (beta2 ** r_f)
            denom = (v_rows.sqrt() / bc2.sqrt()).add_(eps)
            delta = (m_rows / denom) * (-lr / bc1)
            st["exp_avg"].index_copy_(0, idx, m_rows)
            st["exp_avg_sq"].index_copy_(0, idx, v_rows)
            st["row_step"].index_copy_(0, idx, r_steps)
            p.index_add_(0, idx, delta.to(p.dtype))
            continue
        if p.device.type == "cpu" and touched_idx is not None and touched_idx.numel() > 0:
            st = state[p]
            if "exp_avg" not in st:
                st["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                st["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                st["row_step"] = torch.zeros(p.size(0), dtype=torch.int64, device=p.device)

            idx = touched_idx.to(device=p.device, dtype=torch.int64)
            unique_rows += int(idx.numel())

            g_rows = p.grad.index_select(0, idx).float()
            m_rows = st["exp_avg"].index_select(0, idx)
            v_rows = st["exp_avg_sq"].index_select(0, idx)
            prev_steps = st["row_step"].index_select(0, idx)
            newly_occupied += int((prev_steps == 0).sum().item())
            r_steps = prev_steps + 1

            m_rows.mul_(beta1).add_(g_rows, alpha=1.0 - beta1)
            v_rows.mul_(beta2).addcmul_(g_rows, g_rows, value=1.0 - beta2)

            r_f = r_steps.float().unsqueeze(-1)
            bc1 = 1.0 - (beta1 ** r_f)
            bc2 = 1.0 - (beta2 ** r_f)
            denom = (v_rows.sqrt() / bc2.sqrt()).add_(eps)
            delta = (m_rows / denom) * (-lr / bc1)

            st["exp_avg"].index_copy_(0, idx, m_rows)
            st["exp_avg_sq"].index_copy_(0, idx, v_rows)
            st["row_step"].index_copy_(0, idx, r_steps)
            p.index_add_(0, idx, delta.to(p.dtype))
        else:
            # Dense fallback when Engram table is GPU-resident or no sparse indices were recorded
            g = p.grad.float()
            st = state[p]
            if "step" not in st:
                st["step"] = 0
                st["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                st["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
            st["step"] += 1
            m, v = st["exp_avg"], st["exp_avg_sq"]
            m.mul_(beta1).add_(g, alpha=1.0 - beta1)
            v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
            bc1 = 1.0 - beta1 ** st["step"]
            bc2 = 1.0 - beta2 ** st["step"]
            denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)
            p.add_((m / denom).to(p.dtype), alpha=-(lr / bc1))

    return newly_occupied, unique_rows


def _count_occupied_buckets(
    params: Iterable[torch.nn.Parameter],
    state: dict[torch.nn.Parameter, dict[str, Any]],
) -> tuple[int, int, int | None]:
    """Compute `(occupied_buckets, total_buckets, live_grad_unique_rows_or_None)` lazily."""
    occupied = 0
    total = 0
    live_rows: int | None = None
    for p in params:
        if p.ndim >= 2:
            total += int(p.size(0))
        st = state.get(p)
        if st:
            if "row_step" in st and isinstance(st["row_step"], torch.Tensor):
                occupied += int((st["row_step"] > 0).sum().item())
            elif "exp_avg_sq" in st and isinstance(st["exp_avg_sq"], torch.Tensor) and st["exp_avg_sq"].ndim >= 2:
                occupied += int((st["exp_avg_sq"].detach().sum(dim=-1) > 0).sum().item())
        if p.grad is not None and p.grad.ndim >= 2 and p.device.type != "cpu":
            rows = int((p.grad.detach().abs().sum(dim=-1) > 0).sum().item())
            live_rows = rows if live_rows is None else (live_rows + rows)
    return occupied, total, live_rows


class SparseEngramAdamW(Optimizer):
    """Standalone Sparse Row-Only Lazy CPU Engram AdamW (exact same policy as HybridMuonAdamW)."""

    def __init__(
        self,
        param_groups: Iterable[dict[str, Any]],
        lr: float = 1.2e-3,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        engram_module: Any = None,
    ):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(param_groups, defaults)
        self._engram_module = engram_module
        self._occupied_buckets: int = 0
        self._has_cpu_sparse_rows: bool = False
        self._last_unique_rows: int = 0
        self._total_unique_rows: int = 0
        self._engram_steps: int = 0
        self._last_step_ms: float = 0.0
        self._total_step_ms: float = 0.0
        self.sync_timing: bool = False  # see _timing_sync

    def _all_params(self) -> list[torch.nn.Parameter]:
        return [p for g in self.param_groups for p in g["params"]]

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        keys = ("exp_avg", "exp_avg_sq", "row_step")
        raw = _extract_raw_state_tensors(self.param_groups, state_dict, keys)
        super().load_state_dict(_strip_state_keys(state_dict, keys))
        occupied = 0
        has_sparse = False
        for g_idx, group in enumerate(self.param_groups):
            for p_idx, p in enumerate(group["params"]):
                st = self.state.get(p)
                if st is None:
                    continue
                kept = raw.get((g_idx, p_idx), {})
                if "exp_avg" in kept:
                    st["exp_avg"] = _install_state_tensor(kept["exp_avg"], p.device, torch.float32)
                if "exp_avg_sq" in kept:
                    st["exp_avg_sq"] = _install_state_tensor(kept["exp_avg_sq"], p.device, torch.float32)
                if "row_step" in kept:
                    st["row_step"] = _install_state_tensor(kept["row_step"], p.device, torch.int64)
                    occupied += int((st["row_step"] > 0).sum().item())
                    has_sparse = True
        self._occupied_buckets = occupied
        self._has_cpu_sparse_rows = has_sparse
        tel = state_dict.get("telemetry") or {}
        self._engram_steps = int(tel.get("engram_steps", 0))
        self._total_step_ms = float(tel.get("total_step_ms", 0.0))
        self._last_step_ms = float(tel.get("last_step_ms", 0.0))
        self._total_unique_rows = int(tel.get("total_unique_rows", 0))
        self._last_unique_rows = int(tel.get("last_unique_rows", 0))

    def state_dict(self) -> dict[str, Any]:
        sd = super().state_dict()
        # Step-time / unique-row counters, so the means reported after a resume cover the whole run.
        sd["telemetry"] = {
            "engram_steps": self._engram_steps,
            "total_step_ms": self._total_step_ms,
            "last_step_ms": self._last_step_ms,
            "total_unique_rows": self._total_unique_rows,
            "last_unique_rows": self._last_unique_rows,
        }
        return sd

    def optimizer_state_bytes(self, device_type: str | None = None) -> int:
        total = 0
        for st in self.state.values():
            for v in st.values():
                if isinstance(v, torch.Tensor):
                    if device_type is None or v.device.type == device_type:
                        total += v.numel() * v.element_size()
        return total

    def engram_stats(self) -> dict[str, Any]:
        params = self._all_params()
        total_buckets = sum(int(p.size(0)) for p in params if p.ndim >= 2)
        if self._has_cpu_sparse_rows:
            occupied = self._occupied_buckets
            last_rows = self._last_unique_rows
        else:
            occupied, total_buckets, live_rows = _count_occupied_buckets(params, self.state)
            last_rows = live_rows if live_rows is not None else self._last_unique_rows
        steps = max(1, self._engram_steps)
        return {
            "occupied_buckets": int(occupied),
            "total_buckets": int(total_buckets),
            "last_unique_rows": int(last_rows),
            "mean_unique_rows": round(self._total_unique_rows / steps, 2) if self._engram_steps else 0.0,
            "engram_step_ms": round(self._last_step_ms, 4),
            "core_step_ms": 0.0,
            "mean_engram_step_ms": round(self._total_step_ms / steps, 4) if self._engram_steps else 0.0,
            "mean_core_step_ms": 0.0,
        }

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        _timing_sync(self.sync_timing)
        t0 = time.perf_counter()
        touched_idx = (
            self._engram_module.pop_touched_buckets()
            if self._engram_module is not None and hasattr(self._engram_module, "pop_touched_buckets")
            else None
        )
        step_unique_rows = 0
        step_newly_occupied = 0
        ran_any = False
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            has_grad = any(p.grad is not None for p in group["params"])
            if not has_grad:
                continue
            ran_any = True
            new_occ, u_rows = _step_sparse_engram_params(
                group["params"], self.state, lr, beta1, beta2, eps, touched_idx
            )
            step_newly_occupied += new_occ
            step_unique_rows += u_rows
            if u_rows > 0:
                self._has_cpu_sparse_rows = True

        _timing_sync(self.sync_timing)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self._last_step_ms = dt_ms
        if ran_any:
            self._engram_steps += 1
            self._total_step_ms += dt_ms
            self._occupied_buckets += step_newly_occupied
            self._last_unique_rows = step_unique_rows
            self._total_unique_rows += step_unique_rows
        return loss


class HybridMuonAdamW(Optimizer):
    """Single optimizer combining Muon (2D hidden), AdamW (1D/embeddings), and Sparse CPU Engram Adam."""

    def __init__(
        self,
        param_groups: Iterable[dict[str, Any]],
        lr: float = 3e-4,
        muon_lr: float = 2e-3,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.05,
        engram_module: Any = None,
        batched_ns: bool = True,
        compile_ns: bool = False,
        normuon: bool = False,
        normuon_beta2: float = 0.95,
        ns_coeffs: str = "default",
        ns_mode: str = "standard",
        cautious_wd: bool = False,
        state_dtype: str | torch.dtype = "fp32",
        ns_bucket_bytes: int | None = None,
        sr_weights: bool = False,
        samuon_rho: float = 0.0,
        int8_block_size: int = DEFAULT_MUON_INT8_BLOCK_SIZE,
        sr_seed_salt: int = 0,
        small_block_fp32_dim: int = 0,
        muon_gs: bool = False,
        wd_delay_frac: float = 0.0,
    ):
        if ns_coeffs not in NS_COEFF_SCHEDULES:
            raise ValueError(f"ns_coeffs must be one of {NS_COEFF_SCHEDULES}, got {ns_coeffs!r}")
        if ns_mode not in ALL_NS_MODES:
            raise ValueError(f"ns_mode must be one of {ALL_NS_MODES}, got {ns_mode!r}")
        if not (0.0 <= float(normuon_beta2) < 1.0):
            raise ValueError(f"normuon_beta2 must be in [0, 1), got {normuon_beta2!r}")
        if not (0.0 <= float(samuon_rho) < 1.0):
            raise ValueError(f"samuon_rho must be in [0, 1), got {samuon_rho!r}")
        if int(int8_block_size) < 1:
            raise ValueError(f"int8_block_size must be >= 1, got {int8_block_size!r}")
        if not (0 <= int(sr_seed_salt) <= 0x7FFFFFFF):
            raise ValueError(f"sr_seed_salt must be in [0, 2**31), got {sr_seed_salt!r}")
        if isinstance(small_block_fp32_dim, bool) or not isinstance(small_block_fp32_dim, int) or small_block_fp32_dim < 0:
            raise ValueError(f"small_block_fp32_dim must be an int >= 0, got {small_block_fp32_dim!r}")
        if not (math.isfinite(float(wd_delay_frac)) and 0.0 <= float(wd_delay_frac) < 1.0):
            raise ValueError(f"wd_delay_frac must be in [0, 1), got {wd_delay_frac!r}")
        defaults = dict(
            lr=lr,
            muon_lr=muon_lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            use_muon=False,
            sparse_engram=False,
        )
        super().__init__(param_groups, defaults)
        self._engram_module = engram_module
        self.batched_ns = bool(batched_ns)
        if ns_bucket_bytes is not None and int(ns_bucket_bytes) < 1:
            raise ValueError(f"ns_bucket_bytes must be a positive byte count or None, got {ns_bucket_bytes!r}")
        # Cap on the fp32 bytes of matrices stacked into one batched NS call (None = one call per shape bucket). A
        # parameter is never split across calls, so one larger than the cap runs alone. Per matrix the math is the
        # same, but batched matmul results can differ at ULP level with the batch size (about 2e-7 on CPU fp32), and
        # with bf16 state + NorMuon the cap also reorders the stochastic-rounding draws (about 3e-5): a run resumed
        # under another cap is not bit-for-bit the run it continues.
        self.ns_bucket_bytes = None if ns_bucket_bytes is None else int(ns_bucket_bytes)
        self.compile_ns = bool(compile_ns)
        # Training-dynamics options (all default to the original behaviour). Instance attributes, not param-group
        # keys, so optimizer state dicts written before they existed still load.
        self.normuon = bool(normuon)  # per-neuron second-moment normalisation of the Muon update
        self.normuon_beta2 = float(normuon_beta2)
        self.ns_coeffs = str(ns_coeffs)  # Newton-Schulz coefficient schedule: "default" | "polar_express"
        self.ns_mode = str(ns_mode)  # Newton-Schulz execution mode: "standard" | "gram" | "turbo4"
        self.cautious_wd = bool(cautious_wd)  # decoupled weight decay only where sign(update) == sign(param)
        self.sr_weights = bool(sr_weights)  # unbiased stochastic rounding when updating bfloat16 parameters
        self.samuon_rho = float(samuon_rho)  # SAMuon-lite rank-1 spectral head/bulk allocation (0 = off)
        self.small_block_fp32_dim: int = int(small_block_fp32_dim)
        self.muon_gs: bool = bool(muon_gs)  # MuonGS radial Gram-Schmidt projection (arXiv:2610.37647)
        self.wd_delay_frac: float = float(wd_delay_frac)  # Delayed weight decay fraction metadata (arXiv:2611.17876)
        self.sync_timing: bool = False  # see _timing_sync
        # Storage dtype of the Muon momentum, the NorMuon second moment and the dense AdamW moments.
        self.state_dtype: torch.dtype = resolve_state_dtype(state_dtype, allow_int8=True)
        self.int8_block_size: int = int(int8_block_size)
        self.is_int8_muon: bool = self.state_dtype == torch.int8
        # Private rounding streams (the global RNG is untouched), one per device, all seeded identically. Under DDP
        # every rank sees the same all-reduced gradients and draws the same amounts, so ranks stay in lockstep and
        # round identically; this relies on identical gradients on every rank.
        self._sr_generators: dict[torch.device, torch.Generator] = {}
        self._sr_triton_counter: int = 0
        # Base of the SR seed streams: the fixed private 0x0BF16 XOR an optional salt. Salt 0 (the default) is exactly
        # the original stream. Not checkpointed (a resume takes the salt from the command line). The Triton stream is
        # a function of (base, counter), so it changes at once. The torch.Generator streams are restored from the
        # checkpoint on resume, so load_state_dict re-salts each restored generator when the salt is non-zero (see
        # _resalt_generator): from the resume point on the stream differs from the unsalted one, reproducibly.
        self._sr_seed_salt: int = int(sr_seed_salt)
        self._sr_seed_base: int = 0x0BF16 ^ self._sr_seed_salt

        # Live telemetry
        self._occupied_buckets: int = 0
        self._has_cpu_sparse_rows: bool = False
        self._last_unique_rows: int = 0
        self._total_unique_rows: int = 0
        self._engram_step_ms: float = 0.0
        self._core_step_ms: float = 0.0
        self._total_engram_step_ms: float = 0.0
        self._total_core_step_ms: float = 0.0
        self._engram_steps: int = 0
        self._core_steps: int = 0

    def _sr_generator(self, device: torch.device) -> torch.Generator | None:
        """The stochastic-rounding stream of ``device`` (None when neither state nor weights use SR)."""
        if self.state_dtype == torch.float32 and not self.sr_weights:
            return None
        gen = self._sr_generators.get(device)
        if gen is None:
            gen = torch.Generator(device=device)
            gen.manual_seed(self._sr_seed_base)
            self._sr_generators[device] = gen
        return gen

    def _resalt_generator(self, gen: torch.Generator, restored_state: torch.Tensor) -> None:
        """Reseed a generator restored from a checkpoint with a value derived from its restored state XOR the salt:
        deterministic for the same checkpoint and salt, different from the unsalted continuation. No-op for salt 0."""
        if self._sr_seed_salt == 0:
            return
        digest = hashlib.sha256(restored_state.cpu().contiguous().numpy().tobytes()).digest()
        gen.manual_seed((int.from_bytes(digest[:8], "little") ^ self._sr_seed_salt) & 0x7FFFFFFFFFFFFFFF)

    def _next_sr_triton_seed(self, device: torch.device) -> int:
        """Zero-sync deterministic Philox seed stream for CUDA Triton SR kernels."""
        self._sr_generator(device)  # keep sr_generator_states initialized for checkpoint compatibility
        c = self._sr_triton_counter
        self._sr_triton_counter = c + 1
        # Mix counter with the private SR seed base (0x0BF16 ^ salt) via Knuth multiplicative hash
        return ((self._sr_seed_base ^ (c * 2654435761)) & 0x7FFFFFFF)

    @classmethod
    def from_model(
        cls,
        model: torch.nn.Module,
        adam_lr: float = 6e-4,
        muon_lr: float = 4e-3,
        weight_decay: float = 0.05,
        engram_lr: float | None = None,
        batched_ns: bool = True,
        compile_ns: bool = False,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        normuon: bool = False,
        normuon_beta2: float = 0.95,
        ns_coeffs: str = "default",
        ns_mode: str = "standard",
        cautious_wd: bool = False,
        embed_lr_mult: float = 1.0,
        lm_head_lr_mult: float = 1.0,
        optim_state_dtype: str | torch.dtype = "fp32",
        ns_bucket_bytes: int | None = None,
        sr_weights: bool = False,
        samuon_rho: float = 0.0,
        int8_block_size: int = DEFAULT_MUON_INT8_BLOCK_SIZE,
        sr_seed_salt: int = 0,
        small_block_fp32_dim: int = 0,
        muon_gs: bool = False,
        wd_delay_frac: float = 0.0,
        donor_lr_mult: float = 1.0,
        donor_param_ids: Collection[int] | None = None,
    ) -> "HybridMuonAdamW":
        """Automatically partition parameters into Muon (2D hidden), AdamW (rest), and Sparse Engram.

        ``embed_lr_mult`` / ``lm_head_lr_mult`` scale the Adam learning rate of the input embedding table and of an
        untied output head. A multiplier of exactly 1.0 keeps the parameter in the shared no-decay group (the
        original layout); any other value moves it into its own group (still no weight decay). With tied
        embeddings the shared tensor is a single parameter and takes ``embed_lr_mult``.
        ``donor_lr_mult`` (with ``donor_param_ids``) splits each group into growth (``1.0x``) and donor
        (``donor_lr_mult``) sub-groups for S3 differential depth-upcycle schedules.
        """
        if embed_lr_mult <= 0.0 or lm_head_lr_mult <= 0.0:
            raise ValueError("embed_lr_mult and lm_head_lr_mult must be > 0")
        if not (math.isfinite(donor_lr_mult) and 0.0 < donor_lr_mult <= 1.0):
            raise ValueError(f"donor_lr_mult must be finite and in (0, 1], got {donor_lr_mult!r}")
        donor_ids_set = frozenset(donor_param_ids) if donor_param_ids else frozenset()
        muon_params, adam_decay, adam_nodecay, engram_params = [], [], [], []
        embed_params: list[torch.nn.Parameter] = []
        head_params: list[torch.nn.Parameter] = []
        seen: set[int] = set()
        # Preserve fused projection split sizes even if a wrapper (e.g. FP8 Linear) swapped the Parameter object.
        split_meta_by_id: dict[int, tuple[int, ...]] = {}
        for mod in model.modules():
            if getattr(mod, "fused_projections", False):
                qkv_m = getattr(mod, "qkv_proj", None)
                if qkv_m is not None and getattr(qkv_m, "weight", None) is not None and hasattr(mod, "_qkv_split_sizes"):
                    split_meta_by_id[id(qkv_m.weight)] = tuple(mod._qkv_split_sizes)
                gu_m = getattr(mod, "gate_up_proj", None)
                if gu_m is not None and getattr(gu_m, "weight", None) is not None and hasattr(mod, "_gate_up_split_sizes"):
                    split_meta_by_id[id(gu_m.weight)] = tuple(mod._gate_up_split_sizes)
        # the input embedding table by identity (a name match on "embed" would also take model.value_embeds.*)
        in_emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
        input_embed_id = id(in_emb.weight) if in_emb is not None and getattr(in_emb, "weight", None) is not None else None
        for name, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            lname = name.lower()
            if "engram.table" in lname or getattr(p, "_orrery_sparse_embed", False):
                engram_params.append(p)
            elif "kv_conv" in lname or "short_conv" in lname or "router" in lname:
                # Identity-initialised conv taps & routing gates never go to Muon and are exempt from weight decay.
                adam_nodecay.append(p)
            elif (
                p.ndim == 2
                and "embed" not in lname
                and "lm_head" not in lname
                and "sub_keys" not in lname
                and "alpha_proj" not in lname
                and "beta_proj" not in lname
                and min(p.shape) >= 32
            ):
                if getattr(p, "_muon_split_sizes", None) is None and id(p) in split_meta_by_id:
                    p._muon_split_sizes = split_meta_by_id[id(p)]
                if getattr(p, "_muon_split_sizes", None) is None:
                    if "qkv_proj" in lname and p.shape[0] % 3 == 0:
                        p._muon_split_dim0 = 3
                    elif "gate_up_proj" in lname and p.shape[0] % 2 == 0:
                        p._muon_split_dim0 = 2
                muon_params.append(p)
            elif p.ndim >= 2 and "embed" not in lname and "lm_head" not in lname:
                adam_decay.append(p)
            elif embed_lr_mult != 1.0 and p.ndim == 2 and id(p) == input_embed_id:
                embed_params.append(p)
            elif lm_head_lr_mult != 1.0 and p.ndim == 2 and "lm_head" in lname:
                head_params.append(p)
            else:
                adam_nodecay.append(p)

        if lm_head_lr_mult != 1.0 and not head_params:
            warnings.warn(
                f"lm_head_lr_mult={lm_head_lr_mult} has no effect: there is no separate lm_head parameter "
                "(tied embeddings use embed_lr_mult)",
                stacklevel=2,
            )
        engram_mod = _find_engram_module(model)

        def _append_group(
            out_groups: list[dict[str, Any]],
            params: list[torch.nn.Parameter],
            *,
            use_muon: bool,
            sparse_engram: bool,
            lr_val: float,
            wd_val: float,
        ) -> None:
            if not params:
                return
            if donor_ids_set and donor_lr_mult < 1.0:
                g_params = [p for p in params if id(p) not in donor_ids_set]
                d_params = [p for p in params if id(p) in donor_ids_set]
                if g_params:
                    out_groups.append(
                        {
                            "params": g_params,
                            "use_muon": use_muon,
                            "sparse_engram": sparse_engram,
                            "lr": lr_val,
                            "weight_decay": wd_val,
                            "is_donor": False,
                        }
                    )
                if d_params:
                    out_groups.append(
                        {
                            "params": d_params,
                            "use_muon": use_muon,
                            "sparse_engram": sparse_engram,
                            "lr": lr_val * donor_lr_mult,
                            "weight_decay": wd_val,
                            "is_donor": True,
                        }
                    )
            else:
                out_groups.append(
                    {
                        "params": params,
                        "use_muon": use_muon,
                        "sparse_engram": sparse_engram,
                        "lr": lr_val,
                        "weight_decay": wd_val,
                    }
                )

        groups: list[dict[str, Any]] = []
        _append_group(groups, muon_params, use_muon=True, sparse_engram=False, lr_val=muon_lr, wd_val=weight_decay)
        _append_group(groups, adam_decay, use_muon=False, sparse_engram=False, lr_val=adam_lr, wd_val=weight_decay)
        _append_group(groups, adam_nodecay, use_muon=False, sparse_engram=False, lr_val=adam_lr, wd_val=0.0)
        for mult, params in ((embed_lr_mult, embed_params), (lm_head_lr_mult, head_params)):
            _append_group(groups, params, use_muon=False, sparse_engram=False, lr_val=adam_lr * mult, wd_val=0.0)
        _append_group(
            groups,
            engram_params,
            use_muon=False,
            sparse_engram=True,
            lr_val=engram_lr if engram_lr is not None else adam_lr * 2.0,
            wd_val=0.0,
        )
        return cls(
            groups,
            lr=adam_lr,
            muon_lr=muon_lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            engram_module=engram_mod,
            batched_ns=batched_ns,
            compile_ns=compile_ns,
            normuon=normuon,
            normuon_beta2=normuon_beta2,
            ns_coeffs=ns_coeffs,
            ns_mode=ns_mode,
            cautious_wd=cautious_wd,
            state_dtype=optim_state_dtype,
            ns_bucket_bytes=ns_bucket_bytes,
            sr_weights=sr_weights,
            samuon_rho=samuon_rho,
            int8_block_size=int8_block_size,
            sr_seed_salt=sr_seed_salt,
            small_block_fp32_dim=small_block_fp32_dim,
            muon_gs=muon_gs,
            wd_delay_frac=wd_delay_frac,
        )

    def state_dict(self) -> dict[str, Any]:
        sd = super().state_dict()
        if self._sr_generators:  # bf16 state: the rounding streams, so a resumed run continues them bit for bit
            # Keyed "<type>:<ordinal among this process's devices of that type>", never by absolute device index:
            # under DDP rank r runs on cuda:r but only rank 0 saves, and every rank must restore the same stream.
            by_type: dict[str, list[torch.device]] = defaultdict(list)
            for dev in sorted(self._sr_generators, key=lambda d: (d.type, d.index or 0)):
                by_type[dev.type].append(dev)
            sd["sr_generator_states"] = {
                f"{dev_type}:{n}": self._sr_generators[dev].get_state()
                for dev_type, devs in by_type.items()
                for n, dev in enumerate(devs)
            }
        if self._sr_triton_counter > 0:
            sd["sr_triton_counter"] = int(self._sr_triton_counter)
        # Instance-level update-rule options (not param-group keys): recorded so a resume can say when the launcher
        # no longer matches the run that wrote the state.
        sd["optimizer_options"] = {
            "normuon": self.normuon,
            "normuon_beta2": self.normuon_beta2,
            "ns_coeffs": self.ns_coeffs,
            "ns_mode": self.ns_mode,
            "cautious_wd": self.cautious_wd,
            "state_dtype": "int8" if self.is_int8_muon else str(self.state_dtype),
            "sr_weights": self.sr_weights,
            "samuon_rho": self.samuon_rho,
        }
        if self.is_int8_muon:
            sd["optimizer_options"]["int8_block_size"] = self.int8_block_size
        if self.muon_gs:
            sd["optimizer_options"]["muon_gs"] = True
        # Step-time / unique-row counters, so the means reported after a resume cover the whole run (DualOptimizer
        # persists its own the same way).
        sd["telemetry"] = {
            "core_steps": self._core_steps,
            "total_core_step_ms": self._total_core_step_ms,
            "engram_steps": self._engram_steps,
            "total_engram_step_ms": self._total_engram_step_ms,
            "total_unique_rows": self._total_unique_rows,
            "last_unique_rows": self._last_unique_rows,
        }
        return sd

    # weight_decay is not warned about: train_lm re-applies this run's per-group weight decay after every resume, so a
    # changed --weight-decay is the intended behaviour and a warning would fire on every such resume.
    _RESUME_GROUP_KEYS = ("momentum", "nesterov", "ns_steps", "betas", "eps")

    def _warn_on_resume_mismatches(
        self, state_dict: dict[str, Any], current_groups: list[dict[str, Any]]
    ) -> None:
        """Warn (never raise) when a resume silently swaps recipe settings.

        Two directions: the saved ``optimizer_options`` differ from this run's instance options (the saved moments are
        then interpreted by a different update rule), and ``Optimizer.load_state_dict`` has just replaced this run's
        group hyperparameters (``current_groups`` is the snapshot from before the load) with the checkpoint's.
        ``lr`` is excluded: the scheduler owns it.
        """
        saved_opts = state_dict.get("optimizer_options")
        if isinstance(saved_opts, dict):
            now: dict[str, Any] = {
                "normuon": self.normuon,
                "normuon_beta2": self.normuon_beta2,
                "ns_coeffs": self.ns_coeffs,
                "ns_mode": self.ns_mode,
                "cautious_wd": self.cautious_wd,
                "state_dtype": "int8" if self.is_int8_muon else str(self.state_dtype),
                "sr_weights": self.sr_weights,
                "samuon_rho": self.samuon_rho,
            }
            if self.is_int8_muon:
                now["int8_block_size"] = self.int8_block_size
            diff = {k: (saved_opts[k], now[k]) for k in now if k in saved_opts and saved_opts[k] != now[k]}
            saved_gs = bool(saved_opts.get("muon_gs", False))
            if saved_gs != self.muon_gs:
                diff["muon_gs"] = (saved_gs, self.muon_gs)
            if diff:
                detail = ", ".join(f"{k}: checkpoint={a!r} this run={b!r}" for k, (a, b) in diff.items())
                warnings.warn(
                    f"optimizer resume: update-rule options differ from the run that wrote this state ({detail}); "
                    "the restored moments will be used under this run's options",
                    RuntimeWarning,
                    stacklevel=3,
                )
        changed: list[str] = []
        for g_idx, (before, group) in enumerate(zip(current_groups, self.param_groups)):
            for key in self._RESUME_GROUP_KEYS:
                if key in before and key in group and _plain(before[key]) != _plain(group[key]):
                    changed.append(f"group {g_idx} {key}: this run={before[key]!r} checkpoint={group[key]!r}")
        if changed:
            warnings.warn(
                "optimizer resume: the checkpoint's group hyperparameters replaced this run's ("
                + "; ".join(changed)
                + "); re-apply the values you want after load_state_dict",
                RuntimeWarning,
                stacklevel=3,
            )

    def _uses_int8_momentum(self, p: torch.Tensor) -> bool:
        return self.is_int8_muon and p.ndim == 2 and p.numel() >= self.int8_block_size

    def _aux_state_dtype(self) -> torch.dtype:
        return torch.bfloat16 if self.is_int8_muon else self.state_dtype

    def _adam_state_dtype(self) -> torch.dtype:
        return torch.float32 if self.is_int8_muon else self.state_dtype

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        keys = (
            "momentum_buffer",
            "momentum_buffer_int8",
            "momentum_buffer_scales",
            "normuon_v",
            "samuon_v",
            "exp_avg",
            "exp_avg_sq",
            "row_step",
        )
        raw = _extract_raw_state_tensors(self.param_groups, state_dict, keys)
        current_groups = [{k: g[k] for k in self._RESUME_GROUP_KEYS if k in g} for g in self.param_groups]
        # The moment tensors are installed below from the exact saved copies, so they are withheld from the stock
        # loader (which would first cast each to the parameter dtype: a transient fp32 copy of all bf16/int8 state).
        super().load_state_dict(_strip_state_keys(state_dict, keys))
        self._warn_on_resume_mismatches(state_dict, current_groups)
        self._sr_triton_counter = int(state_dict.get("sr_triton_counter", 0))
        if self.state_dtype != torch.float32 or self.sr_weights:
            # Map each saved stream onto this process's own devices of the same type (in index order); streams of
            # a type with no local device (a GPU checkpoint on a CPU-only host) are skipped, and no generator or
            # CUDA context is created for a device this optimizer does not use.
            saved: dict[str, list[tuple[int, torch.Tensor]]] = defaultdict(list)
            for key, gen_state in (state_dict.get("sr_generator_states") or {}).items():
                dev = torch.device(key)
                saved[dev.type].append((dev.index or 0, gen_state))
            local: dict[str, set[torch.device]] = defaultdict(set)
            for group in self.param_groups:
                if not group.get("sparse_engram", False):
                    for p in group["params"]:
                        local[p.device.type].add(p.device)
            for dev_type, entries in saved.items():
                devices = sorted(local.get(dev_type, ()), key=lambda d: d.index or 0)
                for (_, gen_state), dev in zip(sorted(entries, key=lambda e: e[0]), devices):
                    gen = self._sr_generator(dev)
                    if gen is not None:
                        gen.set_state(gen_state.cpu())
                        self._resalt_generator(gen, gen_state)
        occupied = 0
        has_sparse = False
        aux_dtype = self._aux_state_dtype()
        adam_dtype = self._adam_state_dtype()
        for g_idx, group in enumerate(self.param_groups):
            is_muon = bool(group.get("use_muon", False))
            for p_idx, p in enumerate(group["params"]):
                st = self.state.get(p)
                if st is None:
                    continue
                kept = raw.get((g_idx, p_idx), {})
                # A saved buffer of the other dtype is converted to this optimizer's (fp32 -> bf16 rounds to nearest,
                # bf16 -> fp32 is exact, fp32/bf16 <-> int8 quantizes/dequantizes blockwise); row-sparse (Engram)
                # Adam state is always fp32.
                sparse_state = bool(group.get("sparse_engram", False)) or "row_step" in kept
                moment_dtype = torch.float32 if sparse_state else adam_dtype
                if is_muon:
                    want_int8 = self._uses_int8_momentum(p)
                    has_int8 = "momentum_buffer_int8" in kept and "momentum_buffer_scales" in kept
                    saved_bs = int(st.pop("momentum_buffer_block_size", self.int8_block_size))
                    if want_int8 and has_int8:
                        if saved_bs == self.int8_block_size:
                            st["momentum_buffer_int8"] = _install_state_tensor(
                                kept["momentum_buffer_int8"], p.device, torch.int8
                            )
                            st["momentum_buffer_scales"] = _install_state_tensor(
                                kept["momentum_buffer_scales"], p.device, torch.float32
                            )
                        else:
                            buf32 = dequantize_blockwise_int8(
                                kept["momentum_buffer_int8"].to(device=p.device),
                                kept["momentum_buffer_scales"].to(device=p.device, dtype=torch.float32),
                                saved_bs,
                            )
                            q_new, s_new = quantize_blockwise_int8(buf32, self.int8_block_size)
                            st["momentum_buffer_int8"] = q_new
                            st["momentum_buffer_scales"] = s_new
                        st["momentum_buffer_block_size"] = self.int8_block_size
                    elif want_int8 and "momentum_buffer" in kept:
                        q_new, s_new = quantize_blockwise_int8(
                            kept["momentum_buffer"].to(device=p.device, dtype=torch.float32), self.int8_block_size
                        )
                        st["momentum_buffer_int8"] = q_new
                        st["momentum_buffer_scales"] = s_new
                        st["momentum_buffer_block_size"] = self.int8_block_size
                    elif not want_int8 and has_int8:
                        target_mom_dt = torch.float32 if self.is_int8_muon else self.state_dtype
                        buf32 = dequantize_blockwise_int8(
                            kept["momentum_buffer_int8"].to(device=p.device),
                            kept["momentum_buffer_scales"].to(device=p.device, dtype=torch.float32),
                            saved_bs,
                        )
                        st["momentum_buffer"] = buf32.to(dtype=target_mom_dt)
                    elif not want_int8 and "momentum_buffer" in kept:
                        target_mom_dt = torch.float32 if self.is_int8_muon else self.state_dtype
                        st["momentum_buffer"] = _install_state_tensor(kept["momentum_buffer"], p.device, target_mom_dt)
                if is_muon and "normuon_v" in kept:
                    st["normuon_v"] = _install_state_tensor(kept["normuon_v"], p.device, aux_dtype)
                if is_muon and "samuon_v" in kept:
                    st["samuon_v"] = _install_state_tensor(kept["samuon_v"], p.device, aux_dtype)
                if "exp_avg" in kept:
                    st["exp_avg"] = _install_state_tensor(kept["exp_avg"], p.device, moment_dtype)
                if "exp_avg_sq" in kept:
                    st["exp_avg_sq"] = _install_state_tensor(kept["exp_avg_sq"], p.device, moment_dtype)
                if "row_step" in kept:
                    st["row_step"] = _install_state_tensor(kept["row_step"], p.device, torch.int64)
                    occupied += int((st["row_step"] > 0).sum().item())
                    has_sparse = True
                # A Muon-only moment saved in a non-Muon group has no counterpart here; keep what the stock loader
                # would have produced (the parameter's dtype and device) rather than dropping it.
                for k in ("momentum_buffer", "normuon_v"):
                    if not is_muon and k in kept:
                        st[k] = _install_state_tensor(kept[k], p.device, p.dtype)
        self._occupied_buckets = occupied
        self._has_cpu_sparse_rows = has_sparse
        tel = state_dict.get("telemetry") or {}
        self._core_steps = int(tel.get("core_steps", 0))
        self._total_core_step_ms = float(tel.get("total_core_step_ms", 0.0))
        self._engram_steps = int(tel.get("engram_steps", 0))
        self._total_engram_step_ms = float(tel.get("total_engram_step_ms", 0.0))
        self._total_unique_rows = int(tel.get("total_unique_rows", 0))
        self._last_unique_rows = int(tel.get("last_unique_rows", 0))

    def state_bytes(self, device_type: str | None = None) -> int:
        """Alias for `optimizer_state_bytes(device_type)` matching `SNOOOuterOptimizer.state_bytes`."""
        return self.optimizer_state_bytes(device_type)

    def newton_schulz_step_flops(self, *, steps: int | None = None, assume_syrk: bool = True) -> int:
        """Estimate total per-step Newton-Schulz FLOPs across Muon param groups using `self.ns_mode`."""
        total = 0
        ns_mode = self.ns_mode if self.ns_mode in ALL_NS_MODES else "standard"
        for grp in self.param_groups:
            if not grp.get("use_muon", False):
                continue
            ns_steps = int(steps if steps is not None else grp.get("ns_steps", 5))
            grp_mode = str(grp.get("ns_mode", ns_mode))
            if grp_mode not in ALL_NS_MODES:
                grp_mode = ns_mode
            for p in grp.get("params", ()):
                if p.ndim >= 2:
                    total += newton_schulz_flops(
                        int(p.shape[0]),
                        int(p.numel() // max(1, p.shape[0])),
                        steps=ns_steps,
                        mode=grp_mode,
                        assume_syrk=assume_syrk,
                    )
        return total

    def optimizer_state_bytes(self, device_type: str | None = None) -> int:
        total = 0
        for st in self.state.values():
            for v in st.values():
                if isinstance(v, torch.Tensor):
                    if device_type is None or v.device.type == device_type:
                        total += v.numel() * v.element_size()
        return total

    def engram_stats(self) -> dict[str, Any]:
        engram_params = [
            p for g in self.param_groups if g.get("sparse_engram", False) for p in g["params"]
        ]
        total_buckets = sum(int(p.size(0)) for p in engram_params if p.ndim >= 2)
        if not engram_params:
            occupied = 0
            last_rows = 0
        elif self._has_cpu_sparse_rows:
            occupied = self._occupied_buckets
            last_rows = self._last_unique_rows
        else:
            occupied, total_buckets, live_rows = _count_occupied_buckets(engram_params, self.state)
            last_rows = live_rows if live_rows is not None else self._last_unique_rows
        e_steps = max(1, self._engram_steps)
        c_steps = max(1, self._core_steps)
        return {
            "occupied_buckets": int(occupied),
            "total_buckets": int(total_buckets),
            "last_unique_rows": int(last_rows),
            "mean_unique_rows": round(self._total_unique_rows / e_steps, 2) if self._engram_steps else 0.0,
            "engram_step_ms": round(self._engram_step_ms, 4),
            "core_step_ms": round(self._core_step_ms, 4),
            "mean_engram_step_ms": round(self._total_engram_step_ms / e_steps, 4) if self._engram_steps else 0.0,
            "mean_core_step_ms": round(self._total_core_step_ms / c_steps, 4) if self._core_steps else 0.0,
        }

    def _normuon_views(self, p: torch.nn.Parameter, split_n: int) -> list[torch.Tensor]:
        """The per-chunk ``[rows, 1]`` second-moment views of ``p`` (``split_n`` equal row blocks), created lazily."""
        st = self.state[p]
        if "normuon_v" not in st:
            st["normuon_v"] = torch.zeros(p.shape[0], 1, dtype=self._aux_state_dtype(), device=p.device)
        return list(st["normuon_v"].chunk(split_n, dim=0)) if split_n > 1 else [st["normuon_v"]]

    def _normuon_views_for_slices(
        self, p: torch.nn.Parameter, slices: tuple[tuple[int, int], ...] | list[tuple[int, int]]
    ) -> list[torch.Tensor]:
        """Mutable ``[length, 1]`` second-moment views for dim-0 ``(start, length)`` slices of ``p``."""
        st = self.state[p]
        if "normuon_v" not in st:
            st["normuon_v"] = torch.zeros(p.shape[0], 1, dtype=self._aux_state_dtype(), device=p.device)
        buf = st["normuon_v"]
        return [buf.narrow(0, start, length) for start, length in slices]

    def _normuon(self, orth: torch.Tensor, v_views: list[torch.Tensor]) -> torch.Tensor:
        if self.ns_mode == "standard" and orth.device.type != "cuda":
            return normuon_normalize_(orth, v_views, self.normuon_beta2, generator=self._sr_generator(orth.device))
        return normuon_normalize_fused_(orth, v_views, self.normuon_beta2, generator=self._sr_generator(orth.device))

    def _ns_single(self, update: torch.Tensor, ns_steps: int) -> torch.Tensor:
        sb_dim = self.small_block_fp32_dim or None
        if self.ns_mode == "standard":
            return newton_schulz_5(
                update, steps=ns_steps, compiled=self.compile_ns, coeffs=self.ns_coeffs, small_block_fp32_dim=sb_dim
            )
        if self.ns_mode == "gram":
            return newton_schulz_gram(
                update, steps=ns_steps, compiled=self.compile_ns, coeffs=self.ns_coeffs, small_block_fp32_dim=sb_dim
            )
        eff_steps = 4 if int(ns_steps) == 5 else int(ns_steps)
        if self.ns_mode == "turbo4_mxfp8":
            return newton_schulz_turbo4_mxfp8(
                update, steps=eff_steps, compiled=self.compile_ns, coeffs=self.ns_coeffs, small_block_fp32_dim=sb_dim
            )
        if self.ns_mode == "turbo4_fp8":
            return newton_schulz_turbo4_fp8(
                update, steps=eff_steps, compiled=self.compile_ns, coeffs=self.ns_coeffs, small_block_fp32_dim=sb_dim
            )
        return newton_schulz_turbo4(
            update, steps=eff_steps, compiled=self.compile_ns, coeffs=self.ns_coeffs, small_block_fp32_dim=sb_dim
        )

    def _ns_batched(self, stacked: torch.Tensor, ns_steps: int) -> torch.Tensor:
        sb_dim = self.small_block_fp32_dim or None
        if self.ns_mode == "standard":
            return newton_schulz_5_batched(
                stacked, steps=ns_steps, compiled=self.compile_ns, coeffs=self.ns_coeffs, small_block_fp32_dim=sb_dim
            )
        if self.ns_mode == "gram":
            return newton_schulz_gram_batched(
                stacked, steps=ns_steps, compiled=self.compile_ns, coeffs=self.ns_coeffs, small_block_fp32_dim=sb_dim
            )
        eff_steps = 4 if int(ns_steps) == 5 else int(ns_steps)
        if self.ns_mode == "turbo4_mxfp8":
            out = torch.empty_like(stacked)
            for i in range(stacked.shape[0]):
                out[i].copy_(
                    newton_schulz_turbo4_mxfp8(
                        stacked[i],
                        steps=eff_steps,
                        compiled=self.compile_ns,
                        coeffs=self.ns_coeffs,
                        small_block_fp32_dim=sb_dim,
                    )
                )
            return out
        if self.ns_mode == "turbo4_fp8":
            out = torch.empty_like(stacked)
            for i in range(stacked.shape[0]):
                out[i].copy_(
                    newton_schulz_turbo4_fp8(
                        stacked[i],
                        steps=eff_steps,
                        compiled=self.compile_ns,
                        coeffs=self.ns_coeffs,
                        small_block_fp32_dim=sb_dim,
                    )
                )
            return out
        return newton_schulz_turbo4_batched(
            stacked, steps=eff_steps, compiled=self.compile_ns, coeffs=self.ns_coeffs, small_block_fp32_dim=sb_dim
        )

    def _samuon_views(self, p: torch.nn.Parameter, split_n: int) -> list[torch.Tensor]:
        """Per-chunk rank-1 right singular vector state ``[split_n, cols]`` for SAMuon-lite, created lazily."""
        st = self.state[p]
        n_cols = int(p.shape[1])
        if "samuon_v" not in st:
            st["samuon_v"] = torch.full(
                (split_n, n_cols),
                1.0 / math.sqrt(max(1, n_cols)),
                dtype=self._aux_state_dtype(),
                device=p.device,
            )
        buf = st["samuon_v"]
        return [buf[i] for i in range(split_n)]

    def _samuon_views_for_indices(
        self, p: torch.nn.Parameter, total_splits: int, indices: tuple[int, ...] | list[int]
    ) -> list[torch.Tensor]:
        """Mutable per-slice ``[cols]`` SAMuon-lite views for selected split indices of ``p``."""
        views = self._samuon_views(p, total_splits)
        return [views[i] for i in indices]

    def _apply_samuon(
        self,
        pre_list: list[torch.Tensor],
        orth_list: list[torch.Tensor],
        v_views: list[torch.Tensor],
    ) -> list[torch.Tensor]:
        from .lowprec_training import samuon_lite_apply_

        gen = self._sr_generator(orth_list[0].device) if orth_list else None
        return [
            samuon_lite_apply_(pre, orth, v_buf, rho=self.samuon_rho, generator=gen)
            for pre, orth, v_buf in zip(pre_list, orth_list, v_views)
        ]

    def _sr_apply_muon_update_(
        self,
        p: torch.nn.Parameter,
        orth: torch.Tensor,
        *,
        lr: float,
        scale: float,
        wd: float,
    ) -> None:
        """Apply Muon weight decay + step in FP32 and write back to BF16 ``p`` via unbiased SR."""
        if (
            p.device.type == "cuda"
            and p.dtype == torch.bfloat16
            and p.is_contiguous()
            and getattr(torch.version, "hip", None) is not None
            and os.environ.get("ORRERY_DISABLE_ROCM_SR_MUON") != "1"
        ):
            try:
                from . import fused_rocm_ops as _rocm_ops
                from . import lowprec_training as _lp

                if _lp._use_rocm_rdna4_fp8_hip_kernels(p.device) and _rocm_ops.rocm_sr_bf16_muon_update_(
                    p,
                    orth,
                    lr_wd=lr * wd,
                    neg_lr_scale=-lr * scale,
                    cautious_wd=self.cautious_wd,
                    generator=self._sr_generator(p.device),
                ):
                    return
            except Exception:
                pass
        if _is_gpu_triton_tensor(p) and p.dtype == torch.bfloat16 and p.is_contiguous():
            _triton_sr_muon_update_(
                p,
                orth,
                lr=lr,
                scale=scale,
                wd=wd,
                cautious_wd=self.cautious_wd,
                seed=self._next_sr_triton_seed(p.device),
            )
            return
        p32 = p.float()
        upd32 = orth.float()
        if wd != 0.0:
            if self.cautious_wd:
                _cautious_decay_(p32, upd32, lr * wd)
            else:
                p32.mul_(1.0 - lr * wd)
        p32.add_(upd32, alpha=-lr * scale)
        store_state_(p, p32, self._sr_generator(p.device))

    def _init_int8_momentum_state(self, st: dict[str, Any], p: torch.nn.Parameter) -> None:
        n_blocks = (p.numel() + self.int8_block_size - 1) // self.int8_block_size
        st["momentum_buffer_int8"] = torch.zeros(p.shape, dtype=torch.int8, device=p.device)
        st["momentum_buffer_scales"] = torch.ones(n_blocks, dtype=torch.float32, device=p.device)
        st["momentum_buffer_block_size"] = self.int8_block_size

    def _momentum_update(self, p: torch.nn.Parameter, g: torch.Tensor, mom: float, nesterov: bool) -> torch.Tensor:
        """Advance ``p``'s momentum buffer with ``g`` and return the (Nesterov) update to orthogonalise.

        fp32 state is updated in place exactly as before. bf16 and blockwise int8 states are read into an fp32
        temporary, advanced there, and stored back (by stochastic rounding for bf16, or symmetric blockwise
        quantization for int8), so the update itself never sees quantized moments of this step.
        """
        st = self.state[p]
        if self._uses_int8_momentum(p):
            if "momentum_buffer_int8" not in st:
                self._init_int8_momentum_state(st, p)
            bs = int(st.get("momentum_buffer_block_size", self.int8_block_size))
            if (
                self.samuon_rho == 0.0
                and _is_gpu_triton_tensor(p)
                and bs in (64, 128, 256, 512, 1024, 2048, 4096)
                and st["momentum_buffer_int8"].is_contiguous()
                and st["momentum_buffer_scales"].is_contiguous()
                and g.dtype in (torch.bfloat16, torch.float32)
            ):
                return _triton_momentum_update_int8_to_bf16_(
                    st["momentum_buffer_int8"], st["momentum_buffer_scales"], g, mom, nesterov, bs
                )
            b32 = dequantize_blockwise_int8(st["momentum_buffer_int8"], st["momentum_buffer_scales"], bs)
            g32 = g.float()
            b32.mul_(mom).add_(g32)
            update = g32.add(b32, alpha=mom) if nesterov else b32
            q_new, s_new = quantize_blockwise_int8(b32, bs)
            st["momentum_buffer_int8"].copy_(q_new)
            st["momentum_buffer_scales"].copy_(s_new)
            return update
        if self.state_dtype == torch.float32 or self.is_int8_muon:
            if "momentum_buffer" not in st:
                st["momentum_buffer"] = torch.zeros_like(p, dtype=torch.float32)
            buf = st["momentum_buffer"]
            if (
                self.samuon_rho == 0.0
                and _is_gpu_triton_tensor(buf)
                and buf.is_contiguous()
                and g.dtype in (torch.bfloat16, torch.float32)
            ):
                return _triton_momentum_update_to_bf16_(buf, g, mom, nesterov)
            g_buf = g.to(buf.dtype)
            buf.mul_(mom).add_(g_buf)
            return g_buf.add(buf, alpha=mom) if nesterov else buf
        if "momentum_buffer" not in st:
            st["momentum_buffer"] = torch.zeros(p.shape, dtype=self.state_dtype, device=p.device)
        buf = st["momentum_buffer"]
        if (
            self.samuon_rho == 0.0
            and _is_gpu_triton_tensor(buf)
            and buf.dtype == torch.bfloat16
            and buf.is_contiguous()
            and g.dtype in (torch.bfloat16, torch.float32)
        ):
            return _triton_momentum_update_to_bf16_(
                buf, g, mom, nesterov, seed=self._next_sr_triton_seed(p.device)
            )
        g32 = g.float()
        b32 = buf.float()
        b32.mul_(mom).add_(g32)
        # With nesterov=False the returned update IS b32: in the batched path it stays alive until the end of the step
        # (one fp32 copy per Muon parameter), unlike the nesterov path where b32 dies here. Use nesterov (the
        # default and the recipe) when memory is tight.
        update = g32.add(b32, alpha=mom) if nesterov else b32
        store_state_(buf, b32, self._sr_generator(p.device))
        return update

    def _momentum_update_slices(
        self,
        p: torch.nn.Parameter,
        slices: tuple[tuple[int, int], ...],
        mom: float,
        nesterov: bool,
    ) -> list[torch.Tensor]:
        """Advance disjoint dim-0 slices of ``p``'s momentum buffer in place, returning per-slice updates."""
        st = self.state[p]
        grad = p.grad
        assert grad is not None
        if self._uses_int8_momentum(p):
            if "momentum_buffer_int8" not in st:
                self._init_int8_momentum_state(st, p)
            bs = int(st.get("momentum_buffer_block_size", self.int8_block_size))
            if (
                self.samuon_rho == 0.0
                and _is_gpu_triton_tensor(p)
                and bs in (64, 128, 256, 512, 1024, 2048, 4096)
                and st["momentum_buffer_int8"].is_contiguous()
                and st["momentum_buffer_scales"].is_contiguous()
                and grad.dtype in (torch.bfloat16, torch.float32)
                and sum(length for _s, length in slices) == int(p.shape[0])
            ):
                # Full-coverage fused projection slices (e.g. qkv_proj / gate_up_proj): single fused Triton pass.
                upd_full = _triton_momentum_update_int8_to_bf16_(
                    st["momentum_buffer_int8"], st["momentum_buffer_scales"], grad, mom, nesterov, bs
                )
                return [upd_full.narrow(0, start, length) for start, length in slices]
            q_flat = st["momentum_buffer_int8"].view(-1)
            scales = st["momentum_buffer_scales"]
            total = q_flat.numel()
            n_cols = int(p.shape[1])
            # Merge overlapping block intervals touched by `slices` so untouched blocks suffer zero re-quantization.
            raw_spans: list[tuple[int, int, int, int, int]] = []
            for idx, (start, length) in enumerate(slices):
                s_lo = start * n_cols
                s_hi = (start + length) * n_cols
                b0 = s_lo // bs
                b1 = (s_hi - 1) // bs + 1
                raw_spans.append((b0, b1, idx, start, length))
            raw_spans.sort(key=lambda x: (x[0], x[1]))
            merged: list[tuple[int, int, list[tuple[int, int, int]]]] = []
            for b0, b1, idx, start, length in raw_spans:
                if merged and b0 <= merged[-1][1]:
                    prev_b0, prev_b1, items = merged[-1]
                    items.append((idx, start, length))
                    merged[-1] = (prev_b0, max(prev_b1, b1), items)
                else:
                    merged.append((b0, b1, [(idx, start, length)]))
            out_by_idx: list[torch.Tensor | None] = [None] * len(slices)
            for b0, b1, items in merged:
                e0 = b0 * bs
                e1 = min(total, b1 * bs)
                seg32 = dequantize_blockwise_int8(q_flat[e0:e1], scales[b0:b1], bs)
                for idx, start, length in items:
                    s_lo = start * n_cols
                    s_hi = (start + length) * n_cols
                    buf_s = seg32[s_lo - e0 : s_hi - e0]
                    g_s = grad.narrow(0, start, length).reshape(-1).float()
                    buf_s.mul_(mom).add_(g_s)
                    upd = g_s.add(buf_s, alpha=mom) if nesterov else buf_s.clone()
                    out_by_idx[idx] = upd.reshape(length, n_cols)
                q_seg, s_seg = quantize_blockwise_int8(seg32, bs)
                q_flat[e0:e1].copy_(q_seg)
                scales[b0:b1].copy_(s_seg)
            return [u for u in out_by_idx if u is not None]
        if "momentum_buffer" not in st:
            if self.state_dtype == torch.float32 or self.is_int8_muon:
                st["momentum_buffer"] = torch.zeros_like(p, dtype=torch.float32)
            else:
                st["momentum_buffer"] = torch.zeros(p.shape, dtype=self.state_dtype, device=p.device)
        buf = st["momentum_buffer"]
        if (
            self.samuon_rho == 0.0
            and _is_gpu_triton_tensor(buf)
            and buf.is_contiguous()
            and grad.dtype in (torch.bfloat16, torch.float32)
            and sum(length for _s, length in slices) == int(p.shape[0])
            and (buf.dtype == torch.float32 or buf.dtype == torch.bfloat16)
        ):
            seed = self._next_sr_triton_seed(p.device) if buf.dtype == torch.bfloat16 else 0
            upd_full = _triton_momentum_update_to_bf16_(buf, grad, mom, nesterov, seed=seed)
            return [upd_full.narrow(0, start, length) for start, length in slices]
        updates: list[torch.Tensor] = []
        if self.state_dtype == torch.float32 or self.is_int8_muon:
            for start, length in slices:
                buf_s = buf.narrow(0, start, length)
                g_s = grad.narrow(0, start, length).to(buf.dtype)
                buf_s.mul_(mom).add_(g_s)
                updates.append(g_s.add(buf_s, alpha=mom) if nesterov else buf_s)
            return updates
        gen = self._sr_generator(p.device)
        for start, length in slices:
            buf_s = buf.narrow(0, start, length)
            g32 = grad.narrow(0, start, length).float()
            b32 = buf_s.float()
            b32.mul_(mom).add_(g32)
            updates.append(g32.add(b32, alpha=mom) if nesterov else b32)
            store_state_(buf_s, b32, gen)
        return updates

    def _step_muon_group(self, group: dict[str, Any]) -> None:
        lr = group["lr"]
        wd = group["weight_decay"]
        mom = group["momentum"]
        nesterov = group["nesterov"]
        ns_steps = group["ns_steps"]

        for p in group["params"]:
            if p.grad is not None and _is_sharded_param(p):
                raise NotImplementedError(
                    "Muon orthogonalises whole matrices from each rank's local p.grad and p.shape; a sharded parameter "
                    f"({type(p).__name__}, local shape {tuple(p.shape)}) would be orthogonalised per shard with shard-shaped "
                    "scaling, a silently different update. Use DDP (replicated parameters) or an AdamW optimizer."
                )

        if not self.batched_ns:
            for p in group["params"]:
                if p.grad is None:
                    continue
                update = self._momentum_update(p, p.grad, mom, nesterov)
                split_sizes = _resolve_muon_split_sizes(p, group)
                if split_sizes is not None:
                    all_equal = len(set(split_sizes)) == 1
                    raw_chunks = list(
                        update.chunk(len(split_sizes), dim=0) if all_equal else update.split(split_sizes, dim=0)
                    )
                    chunks = [self._ns_single(chunk, ns_steps) for chunk in raw_chunks]
                    if self.samuon_rho > 0.0:
                        chunks = self._apply_samuon(raw_chunks, chunks, self._samuon_views(p, len(split_sizes)))
                    if all_equal:
                        if self.normuon:
                            chunks = list(
                                self._normuon(
                                    torch.stack(chunks, dim=0), self._normuon_views(p, len(split_sizes))
                                ).unbind(0)
                            )
                        if self.muon_gs:
                            sub_sz = split_sizes[0]
                            w_stack = p.detach().reshape(len(split_sizes), sub_sz, p.shape[1])
                            chunks = list(_muon_gs_project(torch.stack(chunks, dim=0), w_stack).unbind(0))
                        scale = 0.2 * math.sqrt(max(split_sizes[0], p.shape[1]))
                        if self.sr_weights and p.dtype == torch.bfloat16:
                            sub_sz = split_sizes[0]
                            for idx_c, ch in enumerate(chunks):
                                p_view = p.narrow(0, idx_c * sub_sz, sub_sz)
                                self._sr_apply_muon_update_(p_view, ch, lr=lr, scale=scale, wd=wd)
                        else:
                            orth = torch.cat(chunks, dim=0)
                            if wd != 0.0:
                                if self.cautious_wd:
                                    _cautious_decay_(p, orth, lr * wd)
                                else:
                                    p.mul_(1.0 - lr * wd)
                            p.add_(orth.to(p.dtype), alpha=-lr * scale)
                    else:
                        offsets: list[tuple[int, int]] = []
                        pos = 0
                        for sz in split_sizes:
                            offsets.append((pos, sz))
                            pos += sz
                        if self.normuon:
                            v_views = self._normuon_views_for_slices(p, offsets)
                            chunks = [
                                self._normuon(ch.unsqueeze(0), [vv])[0] for ch, vv in zip(chunks, v_views)
                            ]
                        if self.muon_gs:
                            chunks = [
                                _muon_gs_project(ch, p.narrow(0, start, sz))
                                for (start, sz), ch in zip(offsets, chunks)
                            ]
                        for (start, sz), ch in zip(offsets, chunks):
                            p_view = p.narrow(0, start, sz)
                            scale = 0.2 * math.sqrt(max(sz, p.shape[1]))
                            if self.sr_weights and p.dtype == torch.bfloat16:
                                self._sr_apply_muon_update_(p_view, ch, lr=lr, scale=scale, wd=wd)
                            else:
                                if wd != 0.0:
                                    if self.cautious_wd:
                                        _cautious_decay_(p_view, ch, lr * wd)
                                    else:
                                        p_view.mul_(1.0 - lr * wd)
                                p_view.add_(ch.to(p.dtype), alpha=-lr * scale)
                else:
                    orth = self._ns_single(update, ns_steps)
                    if self.samuon_rho > 0.0:
                        orth = self._apply_samuon([update], [orth], self._samuon_views(p, 1))[0]
                    if self.normuon:
                        orth = self._normuon(orth.unsqueeze(0), self._normuon_views(p, 1))[0]
                    if self.muon_gs:
                        orth = _muon_gs_project(orth, p)
                    scale = 0.2 * math.sqrt(max(p.shape[0], p.shape[1]))
                    if self.sr_weights and p.dtype == torch.bfloat16:
                        self._sr_apply_muon_update_(p, orth, lr=lr, scale=scale, wd=wd)
                    else:
                        if wd != 0.0:
                            if self.cautious_wd:
                                _cautious_decay_(p, orth, lr * wd)
                            else:
                                p.mul_(1.0 - lr * wd)
                        p.add_(orth.to(p.dtype), alpha=-lr * scale)
            return

        # Shape-batched Muon: split fused projections (e.g. qkv_proj -> Q, K, V; gate_up_proj -> gate, up) and batch
        # NS5 by chunk shape. Unequal slices (such as GQA Q vs K/V) land in their own shape buckets, advance only
        # their own disjoint slice of momentum_buffer and normuon_v, and apply each shape's exact Moonlight scale.
        # Each member tuple is (param, tuple_of_(start, length)_slices, whole_param_bool).
        buckets: dict[
            tuple[torch.device, torch.dtype, int, int],
            list[tuple[torch.nn.Parameter, tuple[tuple[int, int], ...], bool]],
        ] = defaultdict(list)
        for p in group["params"]:
            if p.grad is None:
                continue
            split_sizes = _resolve_muon_split_sizes(p, group)
            if split_sizes is None:
                key = (p.device, p.dtype, p.shape[0], p.shape[1])
                buckets[key].append((p, ((0, p.shape[0]),), True))
            elif len(set(split_sizes)) == 1:
                sub_rows = split_sizes[0]
                slices = tuple((i * sub_rows, sub_rows) for i in range(len(split_sizes)))
                key = (p.device, p.dtype, sub_rows, p.shape[1])
                buckets[key].append((p, slices, True))
            else:
                by_rows: dict[int, list[tuple[int, int]]] = defaultdict(list)
                pos = 0
                for sz in split_sizes:
                    by_rows[sz].append((pos, sz))
                    pos += sz
                for sub_rows, row_slices in by_rows.items():
                    key = (p.device, p.dtype, sub_rows, p.shape[1])
                    buckets[key].append((p, tuple(row_slices), False))

        # Optional cap on the matrices stacked per NS call: a shape bucket becomes several consecutive calls, each at
        # most ns_bucket_bytes of fp32 update (a member entry is atomic). Same math per matrix, bounded transient.
        sub_buckets: list[
            tuple[
                tuple[torch.device, torch.dtype, int, int],
                list[tuple[torch.nn.Parameter, tuple[tuple[int, int], ...], bool]],
            ]
        ] = []
        for key, all_members in buckets.items():
            if self.ns_bucket_bytes is None:
                sub_buckets.append((key, all_members))
                continue
            cur: list[tuple[torch.nn.Parameter, tuple[tuple[int, int], ...], bool]] = []
            cur_bytes = 0
            for member in all_members:
                p_m, slices_m, _ = member
                nbytes = sum(ln for _, ln in slices_m) * p_m.shape[1] * 4
                if cur and cur_bytes + nbytes > self.ns_bucket_bytes:
                    sub_buckets.append((key, cur))
                    cur, cur_bytes = [], 0
                cur.append(member)
                cur_bytes += nbytes
            if cur:
                sub_buckets.append((key, cur))

        for (_, p_dtype, sub_rows, n_cols), members in sub_buckets:
            # Every chunk of a bucket has the same shape, hence the same Moonlight scale.
            scale = 0.2 * math.sqrt(max(sub_rows, n_cols))
            chunk_list: list[torch.Tensor] = []
            views: list[torch.Tensor] = []
            samuon_views: list[torch.Tensor] = []
            for p, slices, whole_param in members:
                if whole_param:
                    update = self._momentum_update(p, p.grad, mom, nesterov)
                    if len(slices) > 1:
                        chunk_list.extend(update.chunk(len(slices), dim=0))
                    else:
                        chunk_list.append(update)
                    del update
                    if self.samuon_rho > 0.0:
                        samuon_views.extend(self._samuon_views(p, len(slices)))
                    if self.normuon:
                        views.extend(self._normuon_views(p, len(slices)))
                else:
                    chunk_list.extend(self._momentum_update_slices(p, slices, mom, nesterov))
                    if self.samuon_rho > 0.0:
                        all_sz = _resolve_muon_split_sizes(p, group) or (p.shape[0],)
                        start_to_idx: dict[int, int] = {}
                        off = 0
                        for idx, sz in enumerate(all_sz):
                            start_to_idx[off] = idx
                            off += sz
                        samuon_views.extend(
                            self._samuon_views_for_indices(p, len(all_sz), [start_to_idx[st] for st, _ in slices])
                        )
                    if self.normuon:
                        views.extend(self._normuon_views_for_slices(p, slices))
            stacked = chunk_list[0].unsqueeze(0) if len(chunk_list) == 1 else torch.stack(chunk_list, dim=0)
            del chunk_list  # the updates are now referenced only by `stacked` (a copy, or the single update's view)
            orth_batch = self._ns_batched(stacked, ns_steps)
            if self.samuon_rho > 0.0:
                sa_chunks = self._apply_samuon(list(stacked.unbind(0)), list(orth_batch.unbind(0)), samuon_views)
                orth_batch = sa_chunks[0].unsqueeze(0) if len(sa_chunks) == 1 else torch.stack(sa_chunks, dim=0)
            del stacked
            if self.normuon:  # on the NS output's own dtype, like the unbatched path, before the cast
                orth_batch = self._normuon(orth_batch, views)
            if self.muon_gs:
                w_slices = [
                    p if (whole_param and len(slices) == 1) else p.narrow(0, start, length)
                    for p, slices, whole_param in members
                    for start, length in slices
                ]
                w_batch = w_slices[0].unsqueeze(0) if len(w_slices) == 1 else torch.stack(w_slices, dim=0)
                orth_batch = _muon_gs_project(orth_batch, w_batch)
                del w_slices, w_batch
            if self.sr_weights and p_dtype == torch.bfloat16:
                orth_chunks = orth_batch.unbind(0)
                pos = 0
                for p, slices, whole_param in members:
                    n_parts = len(slices)
                    parts = orth_chunks[pos : pos + n_parts]
                    pos += n_parts
                    if whole_param:
                        orth_p = parts[0] if n_parts == 1 else torch.cat(parts, dim=0)
                        self._sr_apply_muon_update_(p, orth_p, lr=lr, scale=scale, wd=wd)
                    elif _is_contiguous_slices(slices):
                        total_len = sum(ln for _, ln in slices)
                        orth_p = parts[0] if n_parts == 1 else torch.cat(parts, dim=0)
                        self._sr_apply_muon_update_(
                            p.narrow(0, slices[0][0], total_len), orth_p, lr=lr, scale=scale, wd=wd
                        )
                    else:
                        for (start, length), part in zip(slices, parts):
                            self._sr_apply_muon_update_(
                                p.narrow(0, start, length), part, lr=lr, scale=scale, wd=wd
                            )
                del orth_chunks, orth_batch
                continue
            orth_batch = orth_batch.to(p_dtype)
            orth_chunks = orth_batch.unbind(0)
            orth_list: list[torch.Tensor] = []
            ps: list[torch.Tensor] = []
            pos = 0
            for p, slices, whole_param in members:
                n_parts = len(slices)
                parts = orth_chunks[pos : pos + n_parts]
                pos += n_parts
                if whole_param:
                    orth_list.append(parts[0] if n_parts == 1 else torch.cat(parts, dim=0))
                    ps.append(p)
                elif _is_contiguous_slices(slices):
                    total_len = sum(ln for _, ln in slices)
                    orth_list.append(parts[0] if n_parts == 1 else torch.cat(parts, dim=0))
                    ps.append(p.narrow(0, slices[0][0], total_len))
                else:
                    for (start, length), part in zip(slices, parts):
                        orth_list.append(part)
                        ps.append(p.narrow(0, start, length))
            del orth_chunks, orth_batch

            if wd != 0.0 and self.cautious_wd:
                _cautious_decay_foreach_(ps, orth_list, lr * wd)
            if len(ps) == 1:
                if wd != 0.0 and not self.cautious_wd:
                    ps[0].mul_(1.0 - lr * wd)
                ps[0].add_(orth_list[0], alpha=-lr * scale)
            else:
                if wd != 0.0 and not self.cautious_wd:
                    torch._foreach_mul_(ps, 1.0 - lr * wd)
                torch._foreach_add_(ps, orth_list, alpha=-lr * scale)
            del orth_list, ps

    def _step_adamw_group(self, group: dict[str, Any]) -> None:
        lr = group["lr"]
        wd = group["weight_decay"]
        beta1, beta2 = group["betas"]
        eps = group["eps"]

        # Fast-path foreach buckets for same-device FP32 params at the same step
        foreach_buckets: dict[tuple[torch.device, int], tuple[list, list, list, list]] = {}
        scalar_params: list[torch.nn.Parameter] = []

        for p in group["params"]:
            if p.grad is None:
                continue
            st = self.state[p]
            if p.grad.is_sparse:
                g_sp = p.grad.coalesce()
                if g_sp._nnz() == 0:
                    continue
                idx = g_sp.indices()[0]
                g_rows = g_sp.values().float()
                if "exp_avg" not in st:
                    st["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                    st["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                    st["row_step"] = torch.zeros(p.size(0), dtype=torch.int64, device=p.device)
                m_rows = st["exp_avg"].index_select(0, idx)
                v_rows = st["exp_avg_sq"].index_select(0, idx)
                r_steps = st["row_step"].index_select(0, idx) + 1
                m_rows.mul_(beta1).add_(g_rows, alpha=1.0 - beta1)
                v_rows.mul_(beta2).addcmul_(g_rows, g_rows, value=1.0 - beta2)
                r_f = r_steps.float().unsqueeze(-1)
                bc1 = 1.0 - (beta1 ** r_f)
                bc2 = 1.0 - (beta2 ** r_f)
                denom = (v_rows.sqrt() / bc2.sqrt()).add_(eps)
                delta = (m_rows / denom) * (-lr / bc1)
                if wd != 0.0:
                    p_rows = p.index_select(0, idx).float()
                    decay_rows = p_rows * ((m_rows * p_rows) > 0).to(p_rows.dtype) if self.cautious_wd else p_rows
                    delta = delta - (lr * wd) * decay_rows
                st["exp_avg"].index_copy_(0, idx, m_rows)
                st["exp_avg_sq"].index_copy_(0, idx, v_rows)
                st["row_step"].index_copy_(0, idx, r_steps)
                p.index_add_(0, idx, delta.to(p.dtype))
                continue

            if "step" not in st:
                st["step"] = 0
                adam_dt = self._adam_state_dtype()
                if adam_dt == torch.float32:
                    st["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                    st["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                else:
                    st["exp_avg"] = torch.zeros(p.shape, dtype=adam_dt, device=p.device)
                    st["exp_avg_sq"] = torch.zeros(p.shape, dtype=adam_dt, device=p.device)
            st["step"] += 1
            if (
                p.dtype == torch.float32
                and p.grad.dtype == torch.float32
                and st["exp_avg"].dtype == torch.float32
                and st["exp_avg_sq"].dtype == torch.float32
            ):
                key = (p.device, int(st["step"]))
                if key not in foreach_buckets:
                    foreach_buckets[key] = ([], [], [], [])
                ps, gs, ms, vs = foreach_buckets[key]
                ps.append(p)
                gs.append(p.grad)
                ms.append(st["exp_avg"])
                vs.append(st["exp_avg_sq"])
            else:
                scalar_params.append(p)

        for (_, step_val), (ps, gs, ms, vs) in foreach_buckets.items():
            torch._foreach_mul_(ms, beta1)
            torch._foreach_add_(ms, gs, alpha=1.0 - beta1)
            torch._foreach_mul_(vs, beta2)
            torch._foreach_addcmul_(vs, gs, gs, value=1.0 - beta2)
            bc1 = 1.0 - beta1 ** step_val
            bc2 = 1.0 - beta2 ** step_val
            if wd != 0.0:
                if self.cautious_wd:
                    _cautious_decay_foreach_(ps, ms, lr * wd)
                else:
                    torch._foreach_mul_(ps, 1.0 - lr * wd)
            denom = torch._foreach_sqrt(vs)
            torch._foreach_div_(denom, math.sqrt(bc2))
            torch._foreach_add_(denom, eps)
            torch._foreach_addcdiv_(ps, ms, denom, value=-(lr / bc1))

        for p in scalar_params:
            g = p.grad.float()
            st = self.state[p]
            m_store, v_store = st["exp_avg"], st["exp_avg_sq"]
            low_precision_state = m_store.dtype != torch.float32 or v_store.dtype != torch.float32
            # fp32 state is updated in place; bf16 state is advanced in fp32 temporaries and stored back rounded.
            m = m_store.float() if low_precision_state else m_store
            v = v_store.float() if low_precision_state else v_store
            m.mul_(beta1).add_(g, alpha=1.0 - beta1)
            v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
            bc1 = 1.0 - beta1 ** st["step"]
            bc2 = 1.0 - beta2 ** st["step"]
            denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)
            if self.sr_weights and p.dtype == torch.bfloat16:
                p32 = p.float()
                if wd != 0.0:
                    if self.cautious_wd:
                        _cautious_decay_(p32, m, lr * wd)
                    else:
                        p32.mul_(1.0 - lr * wd)
                p32.addcdiv_(m, denom, value=-(lr / bc1))
                store_state_(p, p32, self._sr_generator(p.device))
            else:
                if wd != 0.0:
                    if self.cautious_wd:
                        _cautious_decay_(p, m, lr * wd)
                    else:
                        p.mul_(1.0 - lr * wd)
                p.add_((m / denom).to(p.dtype), alpha=-(lr / bc1))
            if low_precision_state:
                gen = self._sr_generator(p.device)
                store_state_(m_store, m, gen)
                store_state_(v_store, v, gen)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        core_ms = 0.0
        engram_ms = 0.0
        ran_core = False
        ran_engram = False
        step_unique_rows = 0
        step_newly_occupied = 0

        for group in self.param_groups:
            if group.get("use_muon", False):
                _timing_sync(self.sync_timing)
                t0 = time.perf_counter()
                self._step_muon_group(group)
                _timing_sync(self.sync_timing)
                core_ms += (time.perf_counter() - t0) * 1000.0
                ran_core = True

            elif group.get("sparse_engram", False):
                _timing_sync(self.sync_timing)
                t0 = time.perf_counter()
                touched_idx = (
                    self._engram_module.pop_touched_buckets()
                    if self._engram_module is not None and hasattr(self._engram_module, "pop_touched_buckets")
                    else None
                )
                has_grad = any(p.grad is not None for p in group["params"])
                if has_grad:
                    beta1, beta2 = group["betas"]
                    new_occ, u_rows = _step_sparse_engram_params(
                        group["params"],
                        self.state,
                        group["lr"],
                        beta1,
                        beta2,
                        group["eps"],
                        touched_idx,
                    )
                    step_newly_occupied += new_occ
                    step_unique_rows += u_rows
                    if u_rows > 0:
                        self._has_cpu_sparse_rows = True
                    ran_engram = True
                _timing_sync(self.sync_timing)
                engram_ms += (time.perf_counter() - t0) * 1000.0

            else:
                _timing_sync(self.sync_timing)
                t0 = time.perf_counter()
                self._step_adamw_group(group)
                _timing_sync(self.sync_timing)
                core_ms += (time.perf_counter() - t0) * 1000.0
                ran_core = True

        self._core_step_ms = core_ms
        self._engram_step_ms = engram_ms
        if ran_core:
            self._core_steps += 1
            self._total_core_step_ms += core_ms
        if ran_engram:
            self._engram_steps += 1
            self._total_engram_step_ms += engram_ms
            self._occupied_buckets += step_newly_occupied
            self._last_unique_rows = step_unique_rows
            self._total_unique_rows += step_unique_rows

        return loss


class _DirectMLAdamW(torch.optim.AdamW):
    """Scalar FP32 AdamW using device-supported multiply/add first-moment updates.

    Native AdamW's ``lerp_`` first-moment update falls back to CPU in torch-directml
    0.2.5. The state layout stays compatible with native AdamW checkpoints.
    """

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if any(group.get(flag, False) for flag in ("capturable", "differentiable", "fused", "foreach")):
                raise ValueError("DirectML AdamW requires scalar, non-capturable updates")
            if isinstance(group["lr"], torch.Tensor):
                raise ValueError("DirectML AdamW requires a numeric learning rate")
            for param in group["params"]:
                if param.dtype != torch.float32:
                    raise ValueError("DirectML AdamW requires FP32 parameters")
                if param.grad is not None and param.grad.is_sparse:
                    raise RuntimeError("AdamW does not support sparse gradients")

        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for param in group["params"]:
                if param.grad is None:
                    continue
                grad = -param.grad if group["maximize"] else param.grad
                state = self.state[param]
                if not state:
                    state["step"] = torch.tensor(0.0, device="cpu")
                    state["exp_avg"] = torch.zeros_like(param, memory_format=torch.preserve_format)
                    state["exp_avg_sq"] = torch.zeros_like(param, memory_format=torch.preserve_format)
                    if group["amsgrad"]:
                        state["max_exp_avg_sq"] = torch.zeros_like(param, memory_format=torch.preserve_format)

                state["step"].add_(1)
                step = state["step"].item()
                param.mul_(1.0 - group["lr"] * group["weight_decay"])
                exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
                exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                variance = exp_avg_sq
                if group["amsgrad"]:
                    variance = state["max_exp_avg_sq"]
                    torch.maximum(variance, exp_avg_sq, out=variance)
                denom = (variance.sqrt() / math.sqrt(1.0 - beta2 ** step)).add_(group["eps"])
                param.addcdiv_(exp_avg, denom, value=-(group["lr"] / (1.0 - beta1 ** step)))
        return loss


class DualOptimizer:
    """Thin wrapper pairing a native fused GPU core optimizer with sparse row-only CPU Engram AdamW.

    Exposes the full optimizer contract expected by `train_lm.py` and `checkpointing.py`:
    `param_groups`, `zero_grad`, `step`, `state_dict`, `load_state_dict`,
    `optimizer_state_bytes`, and `engram_stats`.
    """

    def __init__(
        self,
        core_optimizer: Optimizer | None,
        engram_optimizer: Optimizer | None = None,
        engram_module: Any = None,
        router_rows: dict | None = None,
    ):
        self.core_optimizer = core_optimizer
        self.engram_optimizer = engram_optimizer
        self._engram_module = engram_module
        self.router_rows = router_rows or {}
        self._core_step_ms: float = 0.0
        self._engram_step_ms: float = 0.0
        self._total_core_step_ms: float = 0.0
        self._total_engram_step_ms: float = 0.0
        self._core_steps: int = 0
        self._engram_steps: int = 0
        self._sync_timing: bool = False  # see _timing_sync

    @property
    def sync_timing(self) -> bool:
        return self._sync_timing

    @sync_timing.setter
    def sync_timing(self, enabled: bool) -> None:
        self._sync_timing = bool(enabled)
        if isinstance(self.engram_optimizer, SparseEngramAdamW):
            self.engram_optimizer.sync_timing = self._sync_timing

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        groups: list[dict[str, Any]] = []
        if self.core_optimizer is not None:
            groups.extend(self.core_optimizer.param_groups)
        if self.engram_optimizer is not None:
            groups.extend(self.engram_optimizer.param_groups)
        return groups

    @property
    def defaults(self) -> dict[str, Any]:
        if self.core_optimizer is not None:
            return self.core_optimizer.defaults
        if self.engram_optimizer is not None:
            return self.engram_optimizer.defaults
        return {}

    @property
    def state(self) -> dict[torch.nn.Parameter, dict[str, Any]]:
        merged: dict[torch.nn.Parameter, dict[str, Any]] = {}
        if self.core_optimizer is not None:
            merged.update(self.core_optimizer.state)
        if self.engram_optimizer is not None:
            merged.update(self.engram_optimizer.state)
        return merged

    def zero_grad(self, set_to_none: bool = True) -> None:
        # Autograd accumulates into the full checkpoint parameter, Adam owns the two views.
        for full in self.router_rows:
            if set_to_none:
                full.grad = None
            elif full.grad is not None:
                full.grad.zero_()
        if self.core_optimizer is not None:
            self.core_optimizer.zero_grad(set_to_none=set_to_none)
        if self.engram_optimizer is not None:
            self.engram_optimizer.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        core_ms = 0.0
        if self.core_optimizer is not None:
            # Slice only after accumulation, finite checks and global clipping. No LR
            # scaling here. Each leaf has a separate native Adam step and moments.
            for full, (prefix, suffix) in self.router_rows.items():
                n = prefix.shape[0]
                prefix.grad = full.grad[:n] if prefix.requires_grad and full.grad is not None else None
                suffix.grad = full.grad[n:] if full.grad is not None else None
            _timing_sync(self.sync_timing)
            t0 = time.perf_counter()
            self.core_optimizer.step()
            _timing_sync(self.sync_timing)
            core_ms = (time.perf_counter() - t0) * 1000.0
            self._core_steps += 1
            self._total_core_step_ms += core_ms
        self._core_step_ms = core_ms

        engram_ms = 0.0
        if self.engram_optimizer is not None:
            if isinstance(self.engram_optimizer, SparseEngramAdamW):
                self.engram_optimizer.sync_timing = self._sync_timing
                self.engram_optimizer.step()
                engram_ms = self.engram_optimizer._last_step_ms
            else:
                _timing_sync(self._sync_timing)
                t0 = time.perf_counter()
                self.engram_optimizer.step()
                _timing_sync(self._sync_timing)
                engram_ms = (time.perf_counter() - t0) * 1000.0
            self._engram_steps += 1
            self._total_engram_step_ms += engram_ms
        self._engram_step_ms = engram_ms

        return loss

    def state_dict(self) -> dict[str, Any]:
        return {
            "type": "DualOptimizer",
            "core": self.core_optimizer.state_dict() if self.core_optimizer is not None else None,
            "engram": self.engram_optimizer.state_dict() if self.engram_optimizer is not None else None,
            "telemetry": {
                "core_step_ms": self._core_step_ms,
                "engram_step_ms": self._engram_step_ms,
                "total_core_step_ms": self._total_core_step_ms,
                "total_engram_step_ms": self._total_engram_step_ms,
                "core_steps": self._core_steps,
                "engram_steps": self._engram_steps,
            },
        }

    def load_state_dict(self, state_dict: dict[str, Any], allow_partial: bool = False) -> None:
        """Restore both sub-optimizers; refuse a checkpoint that does not hold state for one of them.

        A state dict written by another optimizer type (``HybridMuonAdamW``, a plain AdamW) or without the core or
        engram half this optimizer has would otherwise leave that half at zero moments with no message. Pass
        ``allow_partial=True`` to accept the second case deliberately (a warning is emitted instead of an error); the
        first, a foreign state dict, is always refused. A dict with no ``"type"`` marker but a ``"core"`` or
        ``"engram"`` entry is accepted as before.
        """
        saved_type = state_dict.get("type")
        if (saved_type is not None and saved_type != "DualOptimizer") or (
            "core" not in state_dict and "engram" not in state_dict
        ):
            raise ValueError(
                f"DualOptimizer.load_state_dict: not a DualOptimizer state dict (type={saved_type!r}, "
                f"keys={sorted(str(k) for k in state_dict)[:6]}); refusing to resume with fresh moments"
            )
        for label, optimizer, saved in (
            ("core", self.core_optimizer, state_dict.get("core")),
            ("engram", self.engram_optimizer, state_dict.get("engram")),
        ):
            if optimizer is None:
                continue
            if saved is None:
                message = (
                    f"DualOptimizer.load_state_dict: the checkpoint has no {label} optimizer state but this "
                    f"optimizer has a {label} half; it would start from zero moments"
                )
                if not allow_partial:
                    raise ValueError(message + " (pass allow_partial=True to accept that)")
                warnings.warn(message, RuntimeWarning, stacklevel=2)
                continue
            if isinstance(optimizer, torch.optim.AdamW) and any(
                p.device.type == "privateuseone" for group in optimizer.param_groups for p in group["params"]
            ):
                # A CUDA checkpoint may restore fused/capturable flags and device step
                # counters. Keep DirectML on scalar AdamW before PyTorch casts the state.
                saved = dict(saved)
                groups = [dict(group) for group in saved["param_groups"]]
                states = dict(saved["state"])
                for current_group, saved_group in zip(optimizer.param_groups, groups):
                    if any(p.device.type == "privateuseone" for p in current_group["params"]):
                        saved_group.update(fused=False, foreach=False, capturable=False)
                        for param_id in saved_group["params"]:
                            entry = states.get(param_id)
                            if isinstance(entry, dict) and isinstance(entry.get("step"), torch.Tensor):
                                entry = dict(entry)
                                entry["step"] = entry["step"].detach().cpu()
                                states[param_id] = entry
                saved["param_groups"] = groups
                saved["state"] = states
            optimizer.load_state_dict(saved)
        tel = state_dict.get("telemetry") or {}
        self._core_step_ms = float(tel.get("core_step_ms", 0.0))
        self._engram_step_ms = float(tel.get("engram_step_ms", 0.0))
        self._total_core_step_ms = float(tel.get("total_core_step_ms", 0.0))
        self._total_engram_step_ms = float(tel.get("total_engram_step_ms", 0.0))
        self._core_steps = int(tel.get("core_steps", 0))
        self._engram_steps = int(tel.get("engram_steps", 0))

    def state_bytes(self, device_type: str | None = None) -> int:
        """Alias for `optimizer_state_bytes(device_type)` matching `SNOOOuterOptimizer.state_bytes`."""
        return self.optimizer_state_bytes(device_type)

    def newton_schulz_step_flops(self, *, steps: int | None = None, assume_syrk: bool = True) -> int:
        """Estimate total per-step Newton-Schulz FLOPs across Muon param groups in `core_optimizer`."""
        core = self.core_optimizer
        if core is None:
            return 0
        if hasattr(core, "newton_schulz_step_flops"):
            return int(core.newton_schulz_step_flops(steps=steps, assume_syrk=assume_syrk))
        if not hasattr(core, "param_groups"):
            return 0
        fallback_mode = str(getattr(core, "ns_mode", "standard"))
        if fallback_mode not in ALL_NS_MODES:
            fallback_mode = "standard"
        total = 0
        for grp in core.param_groups:
            if not grp.get("use_muon", False):
                continue
            ns_steps = int(steps if steps is not None else grp.get("ns_steps", 5))
            ns_mode = str(grp.get("ns_mode", fallback_mode))
            if ns_mode not in ALL_NS_MODES:
                ns_mode = fallback_mode
            for p in grp.get("params", ()):
                if p.ndim >= 2:
                    total += newton_schulz_flops(
                        int(p.shape[0]),
                        int(p.numel() // max(1, p.shape[0])),
                        steps=ns_steps,
                        mode=ns_mode,
                        assume_syrk=assume_syrk,
                    )
        return total

    def optimizer_state_bytes(self, device_type: str | None = None) -> int:
        total = 0
        for opt in (self.core_optimizer, self.engram_optimizer):
            if opt is None:
                continue
            if hasattr(opt, "optimizer_state_bytes"):
                total += int(opt.optimizer_state_bytes(device_type=device_type))
            else:
                for st in opt.state.values():
                    for v in st.values():
                        if isinstance(v, torch.Tensor):
                            if device_type is None or v.device.type == device_type:
                                total += v.numel() * v.element_size()
        return total

    def engram_stats(self) -> dict[str, Any]:
        c_steps = max(1, self._core_steps)
        e_steps = max(1, self._engram_steps)
        if self.engram_optimizer is None:
            return {
                "occupied_buckets": 0,
                "total_buckets": 0,
                "last_unique_rows": 0,
                "mean_unique_rows": 0.0,
                "engram_step_ms": 0.0,
                "core_step_ms": round(self._core_step_ms, 4),
                "mean_engram_step_ms": 0.0,
                "mean_core_step_ms": round(self._total_core_step_ms / c_steps, 4) if self._core_steps else 0.0,
            }

        if isinstance(self.engram_optimizer, SparseEngramAdamW):
            stats = self.engram_optimizer.engram_stats()
            stats["core_step_ms"] = round(self._core_step_ms, 4)
            stats["mean_core_step_ms"] = (
                round(self._total_core_step_ms / c_steps, 4) if self._core_steps else 0.0
            )
            return stats

        # GPU-resident fused AdamW Engram optimizer
        engram_params = [p for g in self.engram_optimizer.param_groups for p in g["params"]]
        occupied, total_buckets, live_rows = _count_occupied_buckets(
            engram_params, self.engram_optimizer.state
        )
        return {
            "occupied_buckets": int(occupied),
            "total_buckets": int(total_buckets),
            "last_unique_rows": int(live_rows) if live_rows is not None else 0,
            "mean_unique_rows": 0.0,
            "engram_step_ms": round(self._engram_step_ms, 4),
            "core_step_ms": round(self._core_step_ms, 4),
            "mean_engram_step_ms": round(self._total_engram_step_ms / e_steps, 4) if self._engram_steps else 0.0,
            "mean_core_step_ms": round(self._total_core_step_ms / c_steps, 4) if self._core_steps else 0.0,
        }


def build_fused_adamw_with_sparse_engram(
    model: torch.nn.Module,
    lr: float = 6e-4,
    weight_decay: float = 0.05,
    engram_lr: float | None = None,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    fused: bool | None = None,
    donor_lr_mult: float = 1.0,
    donor_param_ids: Collection[int] | None = None,
    router_rows: dict[torch.nn.Parameter, tuple[torch.nn.Parameter, torch.nn.Parameter]] | None = None,
) -> DualOptimizer:
    """Pair native AdamW on core params with sparse CPU Engram Adam.

    CUDA core params use fused AdamW by default. DirectML (``privateuseone``) params
    use scalar AdamW updates with ``foreach=False`` for its portable FP32 path.

    Parameter decay policy matches `HybridMuonAdamW.from_model` exactly:
      - 2D+ core weights (excluding embeddings & lm_head) get `weight_decay`.
      - 1D norms/biases/gates, embeddings, lm_head and the K/V short-conv taps (`kv_conv`) get `weight_decay=0.0`.
      - `engram.table` gets `weight_decay=0.0`, `lr=engram_lr or lr * 2.0`, and uses
        the exact same sparse row-only CPU Adam update when pinned on CPU.
    """
    adam_decay: list[torch.nn.Parameter] = []
    adam_nodecay: list[torch.nn.Parameter] = []
    engram_params: list[torch.nn.Parameter] = []
    seen: set[int] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        lname = name.lower()
        if router_rows and p in router_rows:
            prefix, suffix = router_rows[p]
            adam_nodecay.append(suffix)
            if prefix.requires_grad:
                adam_nodecay.append(prefix)
        elif "engram.table" in lname or getattr(p, "_orrery_sparse_embed", False):
            engram_params.append(p)
        elif "kv_conv" in lname or "short_conv" in lname or "router" in lname:
            adam_nodecay.append(p)  # conv taps & routing weights: exempt from weight decay
        elif p.ndim >= 2 and "embed" not in lname and "lm_head" not in lname:
            adam_decay.append(p)
        else:
            adam_nodecay.append(p)

    if not (math.isfinite(donor_lr_mult) and 0.0 < donor_lr_mult <= 1.0):
        raise ValueError(f"donor_lr_mult must be finite and in (0, 1], got {donor_lr_mult!r}")
    donor_ids_set = frozenset(donor_param_ids) if donor_param_ids else frozenset()

    def _split_adam_group(
        out_groups: list[dict[str, Any]],
        params: list[torch.nn.Parameter],
        *,
        lr_val: float,
        wd_val: float,
    ) -> None:
        if not params:
            return
        if donor_ids_set and donor_lr_mult < 1.0:
            g_params = [p for p in params if id(p) not in donor_ids_set]
            d_params = [p for p in params if id(p) in donor_ids_set]
            if g_params:
                out_groups.append({"params": g_params, "lr": lr_val, "weight_decay": wd_val, "is_donor": False})
            if d_params:
                out_groups.append(
                    {"params": d_params, "lr": lr_val * donor_lr_mult, "weight_decay": wd_val, "is_donor": True}
                )
        else:
            out_groups.append({"params": params, "lr": lr_val, "weight_decay": wd_val})

    core_groups: list[dict[str, Any]] = []
    _split_adam_group(core_groups, adam_decay, lr_val=lr, wd_val=weight_decay)
    _split_adam_group(core_groups, adam_nodecay, lr_val=lr, wd_val=0.0)

    core_all = adam_decay + adam_nodecay
    core_foreach = False if any(p.device.type == "privateuseone" for p in core_all) else None
    core_optimizer_cls = _DirectMLAdamW if core_foreach is False else torch.optim.AdamW
    if fused is None:
        use_fused_core = bool(core_all) and all(p.device.type == "cuda" for p in core_all)
    else:
        use_fused_core = bool(fused)

    core_opt: Optimizer | None = None
    if core_groups:
        try:
            core_opt = core_optimizer_cls(
                core_groups,
                lr=lr,
                betas=betas,
                eps=eps,
                weight_decay=weight_decay,
                fused=use_fused_core,
                foreach=core_foreach,
            )
        except RuntimeError:
            core_opt = core_optimizer_cls(
                core_groups,
                lr=lr,
                betas=betas,
                eps=eps,
                weight_decay=weight_decay,
                fused=False,
                foreach=core_foreach,
            )

    engram_mod = _find_engram_module(model)
    eng_lr = engram_lr if engram_lr is not None else lr * 2.0
    engram_groups: list[dict[str, Any]] = []
    _split_adam_group(engram_groups, engram_params, lr_val=eng_lr, wd_val=0.0)
    engram_opt: Optimizer | None = None
    if engram_params:
        if any(p.device.type == "cpu" or getattr(p, "_orrery_sparse_embed", False) for p in engram_params):
            engram_opt = SparseEngramAdamW(
                engram_groups,
                lr=eng_lr,
                betas=betas,
                eps=eps,
                weight_decay=0.0,
                engram_module=engram_mod,
            )
        else:
            use_fused_eng = all(p.device.type == "cuda" for p in engram_params) if fused is None else bool(fused)
            engram_foreach = False if any(p.device.type == "privateuseone" for p in engram_params) else None
            engram_optimizer_cls = _DirectMLAdamW if engram_foreach is False else torch.optim.AdamW
            try:
                engram_opt = engram_optimizer_cls(
                    engram_groups,
                    lr=eng_lr,
                    betas=betas,
                    eps=eps,
                    weight_decay=0.0,
                    fused=use_fused_eng,
                    foreach=engram_foreach,
                )
            except RuntimeError:
                engram_opt = engram_optimizer_cls(
                    [{"params": engram_params, "lr": eng_lr, "weight_decay": 0.0}],
                    lr=eng_lr,
                    betas=betas,
                    eps=eps,
                    weight_decay=0.0,
                    fused=False,
                    foreach=engram_foreach,
                )

    return DualOptimizer(
        core_optimizer=core_opt,
        engram_optimizer=engram_opt,
        engram_module=engram_mod,
        router_rows=router_rows,
    )


def _snoo_canonical_params(model: torch.nn.Module) -> list[tuple[str, torch.nn.Parameter]]:
    """Unique trainable core parameters with ``_orig_mod`` stripped from keys (tied weights appear once)."""
    raw = getattr(model, "_orig_mod", model)
    out: list[tuple[str, torch.nn.Parameter]] = []
    seen: set[int] = set()
    for name, p in raw.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        canonical = ".".join(part for part in name.split(".") if part != "_orig_mod")
        if "engram.table" in canonical.lower() and p.device.type == "cpu":
            continue
        out.append((canonical, p))
    return out


class SNOOOuterOptimizer:
    """Single-GPU ``K=1`` Step-K Nesterov Outer Optimizer (SNOO, arXiv:2510.15830v1).

    Wraps any inner optimizer (Muon/NorMuon or AdamW) without modifying inner moments. Every ``every`` completed
    inner optimizer steps, computes the pseudo-gradient ``delta = anchor - theta_cur`` and applies one PyTorch-exact
    Nesterov SGD outer step::

        b <- mu * b + delta
        theta_new <- anchor - outer_lr * (delta + mu * b)
        anchor <- theta_new;  theta_live <- theta_new

    All outer state (fp32 anchor + fp32 or bf16-SR momentum) lives on ``offload_device`` (default ``"cpu"``) and
    streams one parameter at a time, adding **0 bytes of GPU VRAM** while preserving exact mid-round checkpoint/resume.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        every: int = 20,
        outer_lr: float = 0.7,
        outer_momentum: float = 0.6,
        state_dtype: str | torch.dtype = "fp32",
        offload_device: str | torch.device = "cpu",
    ) -> None:
        if int(every) < 1:
            raise ValueError(f"snoo_every must be >= 1, got {every!r}")
        if not (math.isfinite(float(outer_lr)) and float(outer_lr) > 0.0):
            raise ValueError(f"snoo_lr must be finite and > 0, got {outer_lr!r}")
        if not (math.isfinite(float(outer_momentum)) and 0.0 <= float(outer_momentum) < 1.0):
            raise ValueError(f"snoo_momentum must be in [0, 1), got {outer_momentum!r}")
        self.every: int = int(every)
        self.outer_lr: float = float(outer_lr)
        self.outer_momentum: float = float(outer_momentum)
        eff_snoo_dtype = "bf16" if (state_dtype == "int8" or state_dtype is torch.int8) else state_dtype
        self._state_dtype: torch.dtype = resolve_state_dtype(eff_snoo_dtype)
        self._offload_device: torch.device = torch.device(offload_device)
        self._sr_gen: torch.Generator | None = None
        self.inner_step: int = 0
        self.outer_step: int = 0
        self._last_outer_step_ms: float = 0.0
        self._total_outer_step_ms: float = 0.0
        self._anchor: dict[str, torch.Tensor] = {}
        self._momentum: dict[str, torch.Tensor] = {}
        self.sync_anchor(model)

    def _sr_generator(self) -> torch.Generator | None:
        if self._state_dtype == torch.float32:
            return None
        if self._sr_gen is None:
            gen = torch.Generator(device=self._offload_device)
            gen.manual_seed(0x5A00)
            self._sr_gen = gen
        return self._sr_gen

    @torch.no_grad()
    def sync_anchor(self, model: torch.nn.Module) -> None:
        """Capture the current model parameters as the round-start fp32 anchor."""
        self._anchor.clear()
        for name, p in _snoo_canonical_params(model):
            self._anchor[name] = p.detach().to(device=self._offload_device, dtype=torch.float32).clone()

    @torch.no_grad()
    def step(self, model: torch.nn.Module) -> dict[str, Any] | None:
        """Advance the inner-step counter; every ``every`` steps apply one outer Nesterov update and return stats."""
        self.inner_step += 1
        if self.inner_step < self.every:
            return None

        t0 = time.perf_counter()
        params = _snoo_canonical_params(model)
        mu = self.outer_momentum
        lr = self.outer_lr
        gen = self._sr_generator()
        delta_sq = 0.0

        for name, p in params:
            if name not in self._anchor:
                raise KeyError(f"SNOOOuterOptimizer: parameter {name!r} missing from anchor (model changed mid-run?)")
            anc = self._anchor[name]
            cur = p.detach().to(device=self._offload_device, dtype=torch.float32)
            delta = anc - cur
            delta_sq += float(delta.double().square().sum().item())

            if name not in self._momentum:
                buf = delta.clone()
                buf_store = torch.empty(anc.shape, dtype=self._state_dtype, device=self._offload_device)
                store_state_(buf_store, buf, gen)
                self._momentum[name] = buf_store
            else:
                buf_store = self._momentum[name]
                if buf_store.dtype == torch.float32:
                    buf = buf_store
                    buf.mul_(mu).add_(delta)
                else:
                    buf = buf_store.float()
                    buf.mul_(mu).add_(delta)
                    store_state_(buf_store, buf, gen)

            nesterov_g = delta.add(buf, alpha=mu) if mu != 0.0 else delta
            anc.add_(nesterov_g, alpha=-lr)
            p.copy_(anc.to(device=p.device, dtype=p.dtype))

        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.inner_step = 0
        self.outer_step += 1
        self._last_outer_step_ms = dt_ms
        self._total_outer_step_ms += dt_ms
        return {
            "outer_step": self.outer_step,
            "delta_norm": math.sqrt(delta_sq),
            "outer_step_ms": round(dt_ms, 3),
        }

    def state_bytes(self, device_type: str | None = None) -> int:
        total = 0
        for mapping in (self._anchor, self._momentum):
            for t in mapping.values():
                if device_type is None or t.device.type == device_type:
                    total += t.numel() * t.element_size()
        return total

    def state_dict(self) -> dict[str, Any]:
        """Plain-dict + tensor state suitable for ``torch.load(..., weights_only=True)``."""
        return {
            "format": "snoo_v1",
            "every": self.every,
            "outer_lr": self.outer_lr,
            "outer_momentum": self.outer_momentum,
            "state_dtype": "bf16" if self._state_dtype == torch.bfloat16 else "fp32",
            "inner_step": self.inner_step,
            "outer_step": self.outer_step,
            "anchor": {k: v.detach().cpu().clone() for k, v in self._anchor.items()},
            "momentum": {k: v.detach().cpu().clone() for k, v in self._momentum.items()},
            "sr_generator_state": self._sr_gen.get_state().cpu() if self._sr_gen is not None else None,
            "telemetry": {
                "last_outer_step_ms": self._last_outer_step_ms,
                "total_outer_step_ms": self._total_outer_step_ms,
            },
        }

    @torch.no_grad()
    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if not isinstance(state_dict, dict) or state_dict.get("format") != "snoo_v1":
            raise ValueError(
                f"SNOOOuterOptimizer.load_state_dict: expected format='snoo_v1', got {state_dict.get('format') if isinstance(state_dict, dict) else type(state_dict).__name__!r}"
            )
        saved_anchor = state_dict.get("anchor")
        if not isinstance(saved_anchor, dict):
            raise ValueError("SNOOOuterOptimizer.load_state_dict: missing 'anchor' dict")
        expected_keys = set(self._anchor.keys())
        saved_keys = set(saved_anchor.keys())
        if saved_keys != expected_keys:
            missing = sorted(expected_keys - saved_keys)[:5]
            extra = sorted(saved_keys - expected_keys)[:5]
            raise ValueError(
                f"SNOOOuterOptimizer.load_state_dict: anchor parameter mismatch (missing={missing}, extra={extra})"
            )
        for name, cur_anc in self._anchor.items():
            src = saved_anchor[name]
            if tuple(src.shape) != tuple(cur_anc.shape):
                raise ValueError(
                    f"SNOOOuterOptimizer.load_state_dict: shape mismatch for {name!r}: "
                    f"saved {tuple(src.shape)} vs current {tuple(cur_anc.shape)}"
                )
            self._anchor[name] = _install_state_tensor(src, self._offload_device, torch.float32)

        saved_mom = state_dict.get("momentum") or {}
        if not isinstance(saved_mom, dict):
            raise ValueError("SNOOOuterOptimizer.load_state_dict: invalid 'momentum' payload")
        self._momentum.clear()
        for name, src in saved_mom.items():
            if name not in self._anchor:
                raise ValueError(f"SNOOOuterOptimizer.load_state_dict: unexpected momentum key {name!r}")
            if tuple(src.shape) != tuple(self._anchor[name].shape):
                raise ValueError(
                    f"SNOOOuterOptimizer.load_state_dict: momentum shape mismatch for {name!r}: "
                    f"saved {tuple(src.shape)} vs anchor {tuple(self._anchor[name].shape)}"
                )
            self._momentum[name] = _install_state_tensor(src, self._offload_device, self._state_dtype)

        self.inner_step = int(state_dict.get("inner_step", 0))
        self.outer_step = int(state_dict.get("outer_step", 0))
        if self._state_dtype != torch.float32:
            gen_state = state_dict.get("sr_generator_state")
            if isinstance(gen_state, torch.Tensor):
                gen = self._sr_generator()
                if gen is not None:
                    gen.set_state(gen_state.cpu())
        tel = state_dict.get("telemetry") or {}
        self._last_outer_step_ms = float(tel.get("last_outer_step_ms", 0.0))
        self._total_outer_step_ms = float(tel.get("total_outer_step_ms", 0.0))
