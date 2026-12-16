"""Tier-B low-precision training primitives for Orrery (S3).

All mechanisms here are strictly opt-in and lazy-imported by ``orrery.train_lm`` / ``orrery.muon`` so the
default FP32/BF16-autocast training path stays 0 ULP byte-identical when no Tier-B flag is passed:

1. **Pure SR-BF16 Weights + FP32 Guards** (``--sr-bf16-weights``; arXiv:2502.20566v1, 2411.13476v2):
   Stores eligible 2D transformer Linear weights natively in ``bfloat16`` and applies updates via unbiased
   stochastic rounding from FP32 accumulators (reusing ``orrery.muon.store_state_``), while enforcing FP32
   on precision-sensitive guards (``RMSNorm``, ``QK-Norm``, ``RotaryEmbedding`` caches, ``value_lam``,
   ``ve_gate``, DeltaNet scalar gates, router/control projections, embeddings/``lm_head`` by default, and CE).

2. **Compiled OCP FP8 Linear + Late BF16 Decay** (``--ocp-fp8-linear``, ``--fp8-decay-to-bf16-frac``;
   arXiv:2409.12517v2):
   ``OrreryFP8Linear`` subclasses ``nn.Linear`` (preserving exact parameter identity, Muon classification, and
   plain-safetensors export) and executes OCP ``float8_e4m3fn`` (activations/weights) + ``float8_e5m2``
   (``grad_output``) matmuls via ``torch._scaled_mm`` with ``rowwise`` or ``tensorwise`` scaling compatible
   with both Blackwell ``sm_120`` and RDNA4 ``gfx1200``. CDNA ``fnuz`` dtypes are explicitly forbidden.
   CPU runs use a clean pure-BF16 fallback, and ``fp8_enabled`` switches cleanly to plain BF16 for the final
   ``--fp8-decay-to-bf16-frac`` of training without rebuilding parameters or optimizer state.

3. **SAMuon-lite** (``--samuon-rho``; arXiv:2608.25990v1):
   Rank-1 power-iteration spectral head/bulk allocation over Newton-Schulz orthogonalized Muon updates,
   preserving overall Frobenius norm and persisting its rank-1 vector ``samuon_v`` across checkpoints.
"""
from __future__ import annotations

import math
import os
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

# OCP FP8 formats (supported by Blackwell sm_120 and RDNA4 gfx1200). NEVER use CDNA fnuz formats.
OCP_FP8_FWD_DTYPE: torch.dtype = torch.float8_e4m3fn
OCP_FP8_BWD_DTYPE: torch.dtype = torch.float8_e5m2
OCP_E4M3_MAX: float = float(torch.finfo(OCP_FP8_FWD_DTYPE).max)
OCP_E5M2_MAX: float = float(torch.finfo(OCP_FP8_BWD_DTYPE).max)
OCP_FP8_RECIPES: tuple[str, ...] = ("rowwise", "tensorwise")
OCP_FP8_WEIGHT_CACHE_MODES: tuple[str, ...] = ("both", "bwd", "fwd")
DEFAULT_OCP_FP8_MIN_DIM: int = 256

_FORBIDDEN_FNUZ_DTYPES: tuple[torch.dtype, ...] = tuple(
    getattr(torch, name)
    for name in ("float8_e4m3fnuz", "float8_e5m2fnuz")
    if hasattr(torch, name)
)

_CONTROL_EXCLUDED_SUBSTRINGS: tuple[str, ...] = (
    "lm_head",
    "mtp_heads",
    "router",
    "alpha_proj",
    "beta_proj",
    "attn_gate",
    "engram",
)

_FP32_GUARD_PARAM_SUFFIXES: tuple[str, ...] = (
    "value_lam",
    "ve_gate",
    "A_log",
    "dt_bias",
)


def assert_ocp_fp8_dtype(dtype: torch.dtype) -> None:
    """Fail closed if a non-OCP or CDNA ``fnuz`` FP8 dtype is ever supplied."""
    if dtype in _FORBIDDEN_FNUZ_DTYPES:
        raise ValueError(
            f"CDNA fnuz FP8 dtype {dtype} is forbidden; Orrery uses OCP float8_e4m3fn / float8_e5m2 only."
        )
    if dtype not in (OCP_FP8_FWD_DTYPE, OCP_FP8_BWD_DTYPE):
        raise ValueError(
            f"Expected OCP FP8 dtype ({OCP_FP8_FWD_DTYPE} or {OCP_FP8_BWD_DTYPE}), got {dtype}."
        )


# --------------------------------------------------------------------------------------------------------------
# Pillar 1: Pure SR-BF16 Weights + FP32 Guards
# --------------------------------------------------------------------------------------------------------------
def is_sr_bf16_eligible_linear(
    fqn: str,
    module: nn.Module,
    *,
    include_embeddings: bool = False,
) -> bool:
    """True for 2D transformer Linear layers eligible for native SR-BF16 weight storage."""
    if not isinstance(module, nn.Linear):
        return False
    if module.weight.ndim != 2:
        return False
    if include_embeddings and (fqn == "lm_head" or fqn.endswith(".lm_head")):
        return True
    for bad in _CONTROL_EXCLUDED_SUBSTRINGS:
        if bad in fqn:
            return False
    if not include_embeddings and "embed" in fqn:
        return False
    return True


def verify_fp32_guards(model: nn.Module, *, include_embeddings: bool = False) -> dict[str, Any]:
    """Audit that precision-sensitive parameters and caches remain ``torch.float32``."""
    violations: list[str] = []
    checked_norms = 0
    checked_ropes = 0
    checked_params = 0

    for name, mod in model.named_modules():
        cls_name = type(mod).__name__
        if cls_name == "RMSNorm":
            checked_norms += 1
            if getattr(mod, "weight", None) is not None and mod.weight.dtype != torch.float32:
                violations.append(f"RMSNorm {name}.weight is {mod.weight.dtype} (expected float32)")
        elif cls_name == "RotaryEmbedding":
            checked_ropes += 1
            for attr in ("_cos_cache", "_sin_cache"):
                buf = getattr(mod, attr, None)
                if isinstance(buf, torch.Tensor) and buf.dtype != torch.float32:
                    violations.append(f"RotaryEmbedding {name}.{attr} is {buf.dtype} (expected float32)")

    for name, param in model.named_parameters():
        guarded = False
        if any(name == s or name.endswith("." + s) for s in _FP32_GUARD_PARAM_SUFFIXES):
            guarded = True
        elif any(tag in name for tag in ("router", "alpha_proj", "beta_proj", "attn_gate", "mtp_heads")):
            guarded = True
        elif not include_embeddings and ("embed_tokens" in name or name == "lm_head.weight" or name.endswith(".lm_head.weight")):
            guarded = True
        if guarded:
            checked_params += 1
            if param.dtype != torch.float32:
                violations.append(f"{name} is {param.dtype} (expected float32)")

    if violations:
        raise RuntimeError("FP32 guard violation(s) under SR-BF16 weights: " + "; ".join(violations))
    return {
        "fp32_guards_ok": True,
        "checked_norm_modules": checked_norms,
        "checked_rope_modules": checked_ropes,
        "checked_guarded_params": checked_params,
    }


def sr_bf16_memory_report(model: nn.Module) -> dict[str, int]:
    """Count unique parameter bytes split by dtype (deduplicated by storage parameter id for tied weights)."""
    seen: set[int] = set()
    bf16_bytes = 0
    fp32_bytes = 0
    other_bytes = 0
    for p in model.parameters():
        pid = id(p)
        if pid in seen:
            continue
        seen.add(pid)
        nbytes = p.numel() * p.element_size()
        if p.dtype == torch.bfloat16:
            bf16_bytes += nbytes
        elif p.dtype == torch.float32:
            fp32_bytes += nbytes
        else:
            other_bytes += nbytes
    return {
        "bf16_param_bytes": bf16_bytes,
        "fp32_param_bytes": fp32_bytes,
        "other_param_bytes": other_bytes,
        "total_param_bytes": bf16_bytes + fp32_bytes + other_bytes,
    }


def apply_sr_bf16_weights(
    model: nn.Module,
    *,
    include_embeddings: bool = False,
) -> dict[str, Any]:
    """Convert eligible 2D transformer Linear weights in-place to ``bfloat16`` for SR-BF16 training.

    Precision-sensitive layers (``RMSNorm``, ``QK-Norm``, ``RotaryEmbedding``, ``value_lam``, control heads,
    and embeddings/``lm_head`` unless ``include_embeddings=True``) are audited to remain ``float32``.
    """
    before = sr_bf16_memory_report(model)
    converted_modules = 0
    converted_param_ids: set[int] = set()
    converted_params = 0

    for fqn, mod in model.named_modules():
        if is_sr_bf16_eligible_linear(fqn, mod, include_embeddings=include_embeddings):
            w = mod.weight
            if w.dtype != torch.bfloat16:
                w.data = w.data.to(torch.bfloat16)
            converted_modules += 1
            if id(w) not in converted_param_ids:
                converted_param_ids.add(id(w))
                converted_params += int(w.numel())
        elif include_embeddings and isinstance(mod, nn.Embedding) and "engram" not in fqn:
            w = mod.weight
            if w.dtype != torch.bfloat16:
                w.data = w.data.to(torch.bfloat16)
            converted_modules += 1
            if id(w) not in converted_param_ids:
                converted_param_ids.add(id(w))
                converted_params += int(w.numel())

    # Restore FP32 master precision on any non-converted floating-point parameter (e.g. RMSNorm/embeddings/value_lam
    # loaded from a BF16 HF export via --resume) before auditing the FP32 guard contract.
    for p in model.parameters():
        if p.is_floating_point() and id(p) not in converted_param_ids and p.dtype != torch.float32:
            p.data = p.data.to(torch.float32)

    guard_info = verify_fp32_guards(model, include_embeddings=include_embeddings)
    after = sr_bf16_memory_report(model)
    return {
        "converted_modules": converted_modules,
        "converted_params": converted_params,
        "saved_bytes": max(0, before["total_param_bytes"] - after["total_param_bytes"]),
        **after,
        **guard_info,
    }


@torch.no_grad()
def sr_weight_update_(
    param: torch.Tensor,
    delta_fp32: torch.Tensor,
    *,
    lr: float,
    step_scale: float = 1.0,
    weight_decay: float = 0.0,
    cautious_wd: bool = False,
    generator: torch.Generator | None = None,
) -> None:
    """Apply decoupled/cautious weight decay + step in FP32, then write into ``param`` with unbiased SR.

    When ``param.dtype == torch.bfloat16``, computing the update in FP32 and writing back via
    ``orrery.muon.store_state_`` eliminates round-to-nearest stagnation for sub-0.5-ULP steps.
    """
    from .muon import _cautious_decay_, store_state_

    p32 = param.float()
    upd = delta_fp32.float()
    if weight_decay != 0.0:
        if cautious_wd:
            _cautious_decay_(p32, upd, lr * weight_decay)
        else:
            p32.mul_(1.0 - lr * weight_decay)
    p32.add_(upd, alpha=-(lr * step_scale))
    store_state_(param, p32, generator)


# --------------------------------------------------------------------------------------------------------------
# Pillar 2: Compiled OCP FP8 Linear (e4m3fn + e5m2 via torch._scaled_mm) + Late BF16 Decay
# --------------------------------------------------------------------------------------------------------------
def _compute_fp8_weight_scale(
    x: torch.Tensor,
    recipe: str,
    fp8_dtype: torch.dtype = OCP_FP8_FWD_DTYPE,
    fp8_max: float = OCP_E4M3_MAX,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute OCP FP8 quantization ``(scale, inv_scale)`` for ``tensorwise`` or ``rowwise``."""
    assert_ocp_fp8_dtype(fp8_dtype)
    if recipe == "rowwise":
        amax = x.detach().abs().amax(dim=-1, keepdim=True).to(torch.float32).clamp(min=1e-12)
        scale = amax / fp8_max
        inv_scale = fp8_max / amax
        return scale, inv_scale
    if recipe == "tensorwise":
        amax = x.detach().abs().amax().to(torch.float32).clamp(min=1e-12)
        scale = (amax / fp8_max).reshape(())
        inv_scale = (fp8_max / amax).reshape(())
        return scale, inv_scale
    raise ValueError(f"ocp_fp8_recipe must be one of {OCP_FP8_RECIPES}, got {recipe!r}")


def _quantize_fp8_tensorwise_with_scale(
    x: torch.Tensor,
    fp8_dtype: torch.dtype,
    fp8_max: float,
    scale: torch.Tensor,
    inv_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert_ocp_fp8_dtype(fp8_dtype)
    inv = (1.0 / scale) if inv_scale is None else inv_scale
    q = (x.to(torch.float32) * inv).clamp(-fp8_max, fp8_max).to(fp8_dtype)
    return q, scale


def _quantize_fp8_rowwise_with_scale(
    x_2d: torch.Tensor,
    fp8_dtype: torch.dtype,
    fp8_max: float,
    scale: torch.Tensor,
    inv_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert_ocp_fp8_dtype(fp8_dtype)
    inv = (1.0 / scale) if inv_scale is None else inv_scale
    q = (x_2d.to(torch.float32) * inv).clamp(-fp8_max, fp8_max).to(fp8_dtype)
    return q, scale


def _quantize_fp8_tensorwise(
    x: torch.Tensor,
    fp8_dtype: torch.dtype,
    fp8_max: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    scale, inv_scale = _compute_fp8_weight_scale(x, "tensorwise", fp8_dtype, fp8_max)
    return _quantize_fp8_tensorwise_with_scale(x, fp8_dtype, fp8_max, scale, inv_scale)


def _quantize_fp8_rowwise(
    x_2d: torch.Tensor,
    fp8_dtype: torch.dtype,
    fp8_max: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    scale, inv_scale = _compute_fp8_weight_scale(x_2d, "rowwise", fp8_dtype, fp8_max)
    return _quantize_fp8_rowwise_with_scale(x_2d, fp8_dtype, fp8_max, scale, inv_scale)


class OcpFP8WeightScaleCache:
    """Lightweight per-layer FP8 weight-scale cache across gradient accumulation microbatches.

    Reference: COAT Appendix G.5 (arXiv:2410.19313v2). Stores only float32 scale tensors (scalar
    for ``tensorwise``; ``[out, 1]`` for ``rowwise``) — never persistent FP8 weight payloads.
    Cache hits require an exact key match on
    ``(id(weight), weight.data_ptr(), weight._version, recipe, weight.dtype, weight.shape, weight.device, weight_generation)``
    so in-place weight updates (``optimizer.step()``, DiLoCo/SparseLoCo pulls, checkpoint loads,
    precision toggles) invalidate stale scales deterministically.
    """

    __slots__ = (
        "weight_generation",
        "hits",
        "misses",
        "invalidations",
        "cached_sw",
        "cached_inv_sw",
        "cached_key",
    )

    def __init__(self) -> None:
        self.weight_generation: int = 0
        self.hits: int = 0
        self.misses: int = 0
        self.invalidations: int = 0
        self.cached_sw: torch.Tensor | None = None
        self.cached_inv_sw: torch.Tensor | None = None
        self.cached_key: tuple[int, int, int, str, torch.dtype, torch.Size, torch.device, int] | None = None

    def make_key(
        self,
        weight: torch.Tensor,
        recipe: str,
    ) -> tuple[int, int, int, str, torch.dtype, torch.Size, torch.device, int]:
        return (
            id(weight),
            int(weight.data_ptr()),
            int(weight._version),
            recipe,
            weight.dtype,
            weight.shape,
            weight.device,
            self.weight_generation,
        )

    def invalidate(self, *, bump_generation: bool = True) -> int:
        if bump_generation:
            self.weight_generation += 1
        self.cached_sw = None
        self.cached_inv_sw = None
        self.cached_key = None
        self.invalidations += 1
        return self.weight_generation

    def get_or_compute(
        self,
        weight: torch.Tensor,
        recipe: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if recipe not in OCP_FP8_RECIPES:
            raise ValueError(f"ocp_fp8_recipe must be one of {OCP_FP8_RECIPES}, got {recipe!r}")
        is_compiling = torch.compiler.is_compiling()
        key = self.make_key(weight, recipe)
        if self.cached_sw is not None and self.cached_inv_sw is not None and self.cached_key == key:
            if not is_compiling:
                self.hits += 1
            return self.cached_sw, self.cached_inv_sw
        w_2d = weight if weight.ndim == 2 else weight.reshape(-1, weight.shape[-1])
        sw, inv_sw = _compute_fp8_weight_scale(w_2d, recipe, OCP_FP8_FWD_DTYPE, OCP_E4M3_MAX)
        if not is_compiling:
            self.misses += 1
            self.cached_sw = sw
            self.cached_inv_sw = inv_sw
            self.cached_key = key
        return sw, inv_sw


def is_rocm_rdna4_device(device: torch.device | str | None) -> bool:
    """True when ``device`` is a ROCm/HIP RDNA 4 (``gfx12*``) GPU."""
    if device is None or getattr(torch.version, "hip", None) is None:
        return False
    dev = torch.device(device) if isinstance(device, str) else device
    if dev.type != "cuda":
        return False
    try:
        props = torch.cuda.get_device_properties(dev)
    except Exception:
        return False
    arch = str(getattr(props, "gcnArchName", "") or "").split(":", 1)[0].strip().lower()
    return arch.startswith("gfx12")


_ROCM_RDNA4_BWD_FAST_ACCUM: bool | None = None
_ROCM_RDNA4_FP8_HIP_KERNELS: bool | None = None


def configure_rocm_rdna4_fp8_hip_kernels(device: torch.device | str | None) -> bool:
    """Resolve and cache whether native RDNA 4 ``hipcc --genco`` FP8 kernels should run.

    On AMD RDNA 4 (``gfx12*``), TorchInductor/Triton lacks hardware FP8 conversion codegen and emits
    software bit-twiddling emulation; native HIP kernels using ``v_cvt_pk_fp8_f32`` / ``v_cvt_pk_bf8_f32``
    and 64x64 LDS-tiled transposes eliminate that overhead while preserving OCP FP8 semantics.
    Set ``ORRERY_DISABLE_ROCM_FP8_HIP_KERNELS=1`` to disable.
    """
    global _ROCM_RDNA4_FP8_HIP_KERNELS
    if os.environ.get("ORRERY_DISABLE_ROCM_FP8_HIP_KERNELS") == "1":
        _ROCM_RDNA4_FP8_HIP_KERNELS = False
        return False
    if not is_rocm_rdna4_device(device):
        _ROCM_RDNA4_FP8_HIP_KERNELS = False
        return False
    try:
        from . import fused_rocm_ops as _rocm_ops

        enabled = bool(_rocm_ops.rocm_fused_ops_available() and hasattr(getattr(torch.ops, "orrery", None), "rocm_fp8_quantize_e4m3"))
    except Exception:
        enabled = False
    _ROCM_RDNA4_FP8_HIP_KERNELS = enabled
    return enabled


def _use_rocm_rdna4_fp8_hip_kernels(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    if os.environ.get("ORRERY_DISABLE_ROCM_FP8_HIP_KERNELS") == "1":
        return False
    if torch.compiler.is_compiling():
        return bool(_ROCM_RDNA4_FP8_HIP_KERNELS)
    if _ROCM_RDNA4_FP8_HIP_KERNELS is not None:
        return bool(_ROCM_RDNA4_FP8_HIP_KERNELS)
    return configure_rocm_rdna4_fp8_hip_kernels(device)


def configure_rocm_rdna4_bwd_fast_accum(device: torch.device | str | None) -> bool:
    """Resolve and cache whether backward ``torch._scaled_mm`` should use ``use_fast_accum=True`` on RDNA 4.

    On AMD RDNA 4 (``gfx12*``), hardware FP8 WMMA always accumulates in FP32, while ``use_fast_accum=True``
    unlocks ``ScaledGemmTunableOp`` and faster hipBLASLt heuristics for ``e5m2 x e4m3fn`` backward GEMMs.
    Set ``ORRERY_DISABLE_ROCM_FP8_BWD_FAST_ACCUM=1`` to force ``use_fast_accum=False`` on backward GEMMs.
    """
    global _ROCM_RDNA4_BWD_FAST_ACCUM
    if os.environ.get("ORRERY_DISABLE_ROCM_FP8_BWD_FAST_ACCUM") == "1":
        _ROCM_RDNA4_BWD_FAST_ACCUM = False
        return False
    enabled = is_rocm_rdna4_device(device)
    _ROCM_RDNA4_BWD_FAST_ACCUM = enabled
    return enabled


def _use_rocm_rdna4_bwd_fast_accum(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    if os.environ.get("ORRERY_DISABLE_ROCM_FP8_BWD_FAST_ACCUM") == "1":
        return False
    if torch.compiler.is_compiling():
        return bool(_ROCM_RDNA4_BWD_FAST_ACCUM)
    return configure_rocm_rdna4_bwd_fast_accum(device)


def resolve_ocp_fp8_recipe(
    recipe: str,
    device: torch.device | str | None,
    *,
    allow_rocm_rowwise: bool = False,
) -> tuple[str, str | None]:
    """Validate and resolve the OCP FP8 scaling recipe for ``device``.

    On ROCm RDNA 4 (``gfx12*``), ``hipBLASLt`` lacks a compiled backward solution for ``rowwise``
    ``torch._scaled_mm(..., use_fast_accum=False)`` and raises ``RuntimeError: could not find valid hipblaslt
    solution``, while ``tensorwise`` runs natively at ~109-140 TFLOPS and saves activation VRAM. Unless
    ``allow_rocm_rowwise=True`` or ``ORRERY_ALLOW_ROCM_ROWWISE_FP8=1`` is set, switch ``rowwise`` -> ``tensorwise``
    and return a human-readable warning reason.
    """
    if recipe not in OCP_FP8_RECIPES:
        raise ValueError(f"ocp_fp8_recipe must be one of {OCP_FP8_RECIPES}, got {recipe!r}")
    configure_rocm_rdna4_bwd_fast_accum(device)
    configure_rocm_rdna4_fp8_hip_kernels(device)
    if (
        recipe == "rowwise"
        and not allow_rocm_rowwise
        and os.environ.get("ORRERY_ALLOW_ROCM_ROWWISE_FP8") != "1"
        and is_rocm_rdna4_device(device)
    ):
        return (
            "tensorwise",
            "ROCm RDNA 4 (gfx12*) hipBLASLt lacks a compiled backward rowwise _scaled_mm kernel "
            "(and tensorwise is faster + lower VRAM); switching --ocp-fp8-recipe rowwise -> tensorwise "
            "(set ORRERY_ALLOW_ROCM_ROWWISE_FP8=1 to override).",
        )
    return recipe, None


def _can_use_hardware_fp8(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """True when ``torch._scaled_mm`` OCP FP8 tensor-core path is supported for these operands."""
    if x.device.type != "cuda" or weight.device.type != "cuda":
        return False
    if not hasattr(torch, "_scaled_mm"):
        return False
    n_out, k_in = int(weight.shape[0]), int(weight.shape[1])
    m_rows = int(x.numel() // k_in) if k_in > 0 else 0
    return m_rows > 0 and (m_rows % 16 == 0) and (k_in % 16 == 0) and (n_out % 16 == 0)


def _call_scaled_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    assert_ocp_fp8_dtype(a.dtype)
    assert_ocp_fp8_dtype(b.dtype)
    use_fast_accum = (
        (
            (a.dtype == OCP_FP8_FWD_DTYPE and b.dtype == OCP_FP8_FWD_DTYPE)
            or _use_rocm_rdna4_bwd_fast_accum(a.device)
        )
        and scale_a.ndim == 0
        and scale_b.ndim == 0
    )
    res = torch._scaled_mm(
        a,
        b,
        scale_a=scale_a,
        scale_b=scale_b,
        out_dtype=out_dtype,
        use_fast_accum=use_fast_accum,
    )
    if isinstance(res, tuple):
        return res[0]
    return res


class _OcpFP8LinearFn(torch.autograd.Function):
    """Autograd OCP FP8 linear matmul using ``e4m3fn`` (X, W) and ``e5m2`` (dY) via ``torch._scaled_mm``."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        recipe: str,
        cached_sw: torch.Tensor | None = None,
        cached_inv_sw: torch.Tensor | None = None,
        cached_wq: torch.Tensor | None = None,
        cached_wtq: torch.Tensor | None = None,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
        rowwise = recipe == "rowwise"
        use_hip = (
            not rowwise
            and _use_rocm_rdna4_fp8_hip_kernels(x.device)
            and x_2d.dtype in (torch.bfloat16, torch.float32)
        )

        if rowwise:
            w_2d = weight.contiguous()
            xq, sx = _quantize_fp8_rowwise(x_2d, OCP_FP8_FWD_DTYPE, OCP_E4M3_MAX)
            if cached_sw is not None:
                wq, sw = _quantize_fp8_rowwise_with_scale(
                    w_2d, OCP_FP8_FWD_DTYPE, OCP_E4M3_MAX, cached_sw, cached_inv_sw
                )
            else:
                wq, sw = _quantize_fp8_rowwise(w_2d, OCP_FP8_FWD_DTYPE, OCP_E4M3_MAX)
            sb = sw.t()
            n_out = int(w_2d.shape[0])
        elif use_hip:
            xq, sx = torch.ops.orrery.rocm_fp8_quantize_e4m3(x_2d)
            if cached_wq is not None and cached_sw is not None:
                wq, sw = cached_wq, cached_sw
                n_out = int(wq.shape[0])
            elif cached_wtq is not None and cached_sw is not None:
                # 1-byte LDS-tiled transpose of cached wtq avoids BF16 weight reads and FP32/FP8 re-quantization.
                wq = torch.ops.orrery.rocm_fp8_transpose_u8(cached_wtq)
                sw = cached_sw
                n_out = int(wq.shape[0])
            else:
                w_2d = weight.contiguous()
                if cached_sw is not None:
                    inv_sw = (1.0 / cached_sw) if cached_inv_sw is None else cached_inv_sw
                    wq = torch.ops.orrery.rocm_fp8_quantize_e4m3_with_scale(w_2d, inv_sw)
                    sw = cached_sw
                else:
                    wq, sw = torch.ops.orrery.rocm_fp8_quantize_e4m3(w_2d)
                n_out = int(w_2d.shape[0])
            sb = sw
        else:
            xq, sx = _quantize_fp8_tensorwise(x_2d, OCP_FP8_FWD_DTYPE, OCP_E4M3_MAX)
            if cached_wq is not None and cached_sw is not None:
                wq, sw = cached_wq, cached_sw
                n_out = int(wq.shape[0])
            elif cached_wtq is not None and cached_sw is not None and os.environ.get("ORRERY_DISABLE_FP8_UINT8_TRANSPOSE") != "1":
                wq = cached_wtq.view(torch.uint8).t().contiguous().view(OCP_FP8_FWD_DTYPE)
                sw = cached_sw
                n_out = int(wq.shape[0])
            else:
                w_2d = weight.contiguous()
                if cached_sw is not None:
                    wq, sw = _quantize_fp8_tensorwise_with_scale(
                        w_2d, OCP_FP8_FWD_DTYPE, OCP_E4M3_MAX, cached_sw, cached_inv_sw
                    )
                else:
                    wq, sw = _quantize_fp8_tensorwise(w_2d, OCP_FP8_FWD_DTYPE, OCP_E4M3_MAX)
                n_out = int(w_2d.shape[0])
            sb = sw

        y_2d = _call_scaled_mm(xq, wq.t(), scale_a=sx, scale_b=sb, out_dtype=torch.bfloat16)
        if bias is not None:
            y_2d = y_2d + bias.to(y_2d.dtype)
        y = y_2d.reshape(*orig_shape[:-1], n_out)

        if rowwise:
            ctx.save_for_backward(x, weight)
            ctx.cached_w_kind = "none"
        elif cached_wtq is not None:
            # Tensorwise cached-weight fast-path: save 1-byte xq + pre-transposed FP8 wtq (0 weight cast/transpose in bwd).
            ctx.save_for_backward(xq, sx, cached_wtq, sw)
            ctx.cached_w_kind = "wtq"
        elif cached_wq is not None:
            # Tensorwise fwd-only cached weight: save 1-byte xq + FP8 wq (1-byte transpose in bwd, 0 BF16 re-quantize).
            ctx.save_for_backward(xq, sx, cached_wq, sw)
            ctx.cached_w_kind = "wq"
        else:
            # Tensorwise fast-path: save 1-byte FP8 activation xq + scalar scales (halves saved activation VRAM
            # and eliminates backward amax/re-quantize passes on x_t, w_t, and dy_t).
            ctx.save_for_backward(xq, sx, weight, sw)
            ctx.cached_w_kind = "none"
        ctx.x_shape = orig_shape
        ctx.x_dtype = x.dtype
        ctx.weight_dtype = weight.dtype
        ctx.has_bias = bias is not None
        ctx.bias_dtype = bias.dtype if bias is not None else None
        ctx.recipe = recipe
        ctx.use_hip = use_hip
        return y

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        rowwise = ctx.recipe == "rowwise"
        dy_2d = grad_output.reshape(-1, grad_output.shape[-1]).contiguous()

        if rowwise:
            x, weight = ctx.saved_tensors
            x_2d = x.reshape(-1, x.shape[-1]).contiguous()
            dx = None
            if ctx.needs_input_grad[0]:
                w_t = weight.t().contiguous()
                dyq, s_dy = _quantize_fp8_rowwise(dy_2d, OCP_FP8_BWD_DTYPE, OCP_E5M2_MAX)
                wtq, s_wt = _quantize_fp8_rowwise(w_t, OCP_FP8_FWD_DTYPE, OCP_E4M3_MAX)
                dx_2d = _call_scaled_mm(dyq, wtq.t(), scale_a=s_dy, scale_b=s_wt.t(), out_dtype=torch.bfloat16)
                dx = dx_2d.to(ctx.x_dtype).reshape(ctx.x_shape)
            dw = None
            if ctx.needs_input_grad[1]:
                dy_t = dy_2d.t().contiguous()
                x_t = x_2d.t().contiguous()
                dytq, s_dyt = _quantize_fp8_rowwise(dy_t, OCP_FP8_BWD_DTYPE, OCP_E5M2_MAX)
                xtq, s_xt = _quantize_fp8_rowwise(x_t, OCP_FP8_FWD_DTYPE, OCP_E4M3_MAX)
                dw_raw = _call_scaled_mm(dytq, xtq.t(), scale_a=s_dyt, scale_b=s_xt.t(), out_dtype=torch.bfloat16)
                dw = dw_raw.to(ctx.weight_dtype)
        elif ctx.use_hip and dy_2d.dtype in (torch.bfloat16, torch.float32):
            xq, sx, w_or_cached, sw = ctx.saved_tensors
            dyq = dytq = s_dy = None
            if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
                dyq, dytq, s_dy = torch.ops.orrery.rocm_fp8_quantize_e5m2_dual(dy_2d)
            dx = None
            if ctx.needs_input_grad[0]:
                assert dyq is not None and s_dy is not None
                if ctx.cached_w_kind == "wtq":
                    wtq = w_or_cached
                elif ctx.cached_w_kind == "wq":
                    wtq = torch.ops.orrery.rocm_fp8_transpose_u8(w_or_cached)
                else:
                    _, wtq = torch.ops.orrery.rocm_fp8_quantize_e4m3_with_scale_dual(
                        w_or_cached.contiguous(), (1.0 / sw)
                    )
                dx_2d = _call_scaled_mm(dyq, wtq.t(), scale_a=s_dy, scale_b=sw, out_dtype=torch.bfloat16)
                dx = dx_2d.to(ctx.x_dtype).reshape(ctx.x_shape)
            dw = None
            if ctx.needs_input_grad[1]:
                assert dytq is not None and s_dy is not None
                xtq = torch.ops.orrery.rocm_fp8_transpose_u8(xq)
                dw_raw = _call_scaled_mm(dytq, xtq.t(), scale_a=s_dy, scale_b=sx, out_dtype=torch.bfloat16)
                dw = dw_raw.to(ctx.weight_dtype)
        else:
            xq, sx, w_or_cached, sw = ctx.saved_tensors
            dyq = s_dy = None
            if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
                dyq, s_dy = _quantize_fp8_tensorwise(dy_2d, OCP_FP8_BWD_DTYPE, OCP_E5M2_MAX)
            dx = None
            if ctx.needs_input_grad[0]:
                assert dyq is not None and s_dy is not None
                if ctx.cached_w_kind == "wtq":
                    wtq = w_or_cached
                elif ctx.cached_w_kind == "wq":
                    wtq = w_or_cached.view(torch.uint8).t().contiguous().view(OCP_FP8_FWD_DTYPE)
                else:
                    inv_sw = (1.0 / sw)
                    wtq = (w_or_cached.t().contiguous().float() * inv_sw).clamp(-OCP_E4M3_MAX, OCP_E4M3_MAX).to(OCP_FP8_FWD_DTYPE)
                dx_2d = _call_scaled_mm(dyq, wtq.t(), scale_a=s_dy, scale_b=sw, out_dtype=torch.bfloat16)
                dx = dx_2d.to(ctx.x_dtype).reshape(ctx.x_shape)
            dw = None
            if ctx.needs_input_grad[1]:
                assert s_dy is not None
                if os.environ.get("ORRERY_DISABLE_FP8_UINT8_TRANSPOSE") == "1" or dyq is None:
                    # Fallback: quantize dy_t from BF16 using the already-computed s_dy.
                    dytq = (
                        dy_2d.t().contiguous().float() * (1.0 / s_dy)
                    ).clamp(-OCP_E5M2_MAX, OCP_E5M2_MAX).to(OCP_FP8_BWD_DTYPE)
                else:
                    # 1-byte uint8 transpose avoids both Inductor's e5m2 transpose NaN bug and redundant BF16->FP32->e5m2 re-quantization.
                    dytq = dyq.view(torch.uint8).t().contiguous().view(OCP_FP8_BWD_DTYPE)
                xtq = xq.t().contiguous()
                dw_raw = _call_scaled_mm(dytq, xtq.t(), scale_a=s_dy, scale_b=sx, out_dtype=torch.bfloat16)
                dw = dw_raw.to(ctx.weight_dtype)

        db = None
        if ctx.has_bias and ctx.needs_input_grad[2]:
            db = dy_2d.float().sum(dim=0).to(ctx.bias_dtype)

        return dx, dw, db, None, None, None, None, None


class _OcpFP8FusedSwiGLUFFNFn(torch.autograd.Function):
    """Fused OCP FP8 tensorwise SwiGLU FFN (``gate_up_proj -> silu(gate)*up -> down_proj``) for RDNA 4.

    Eliminates intermediate BF16 SwiGLU activation buffers, Inductor's branching ``cat`` backward double-read,
    the 92 MiB BF16 ``d_gate_up`` temporary, and Triton's software FP8 conversion emulation while preserving
    exact OCP FP8 ``e4m3fn``/``e5m2`` GEMM semantics and zero extra activation VRAM.
    """

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        gu_weight: torch.Tensor,
        down_weight: torch.Tensor,
        gu_sw: torch.Tensor | None,
        gu_inv_sw: torch.Tensor | None,
        gu_wq: torch.Tensor | None,
        gu_wtq: torch.Tensor | None,
        down_sw: torch.Tensor | None,
        down_inv_sw: torch.Tensor | None,
        down_wq: torch.Tensor | None,
        down_wtq: torch.Tensor | None,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1]).contiguous()

        xq_in, sx_in = torch.ops.orrery.rocm_fp8_quantize_e4m3(x_2d)
        if gu_wq is not None and gu_sw is not None:
            gu_wq_use, gu_sw_use = gu_wq, gu_sw
        elif gu_wtq is not None and gu_sw is not None:
            gu_wq_use = torch.ops.orrery.rocm_fp8_transpose_u8(gu_wtq)
            gu_sw_use = gu_sw
        else:
            w_2d = gu_weight.contiguous()
            if gu_sw is not None:
                inv = (1.0 / gu_sw) if gu_inv_sw is None else gu_inv_sw
                gu_wq_use = torch.ops.orrery.rocm_fp8_quantize_e4m3_with_scale(w_2d, inv)
                gu_sw_use = gu_sw
            else:
                gu_wq_use, gu_sw_use = torch.ops.orrery.rocm_fp8_quantize_e4m3(w_2d)

        gate_up = _call_scaled_mm(xq_in, gu_wq_use.t(), scale_a=sx_in, scale_b=gu_sw_use, out_dtype=torch.bfloat16)
        act_q, s_act = torch.ops.orrery.rocm_swiglu_fwd_fp8_e4m3(gate_up)

        if down_wq is not None and down_sw is not None:
            down_wq_use, down_sw_use = down_wq, down_sw
            n_out = int(down_wq_use.shape[0])
        elif down_wtq is not None and down_sw is not None:
            down_wq_use = torch.ops.orrery.rocm_fp8_transpose_u8(down_wtq)
            down_sw_use = down_sw
            n_out = int(down_wq_use.shape[0])
        else:
            dw_2d = down_weight.contiguous()
            if down_sw is not None:
                inv = (1.0 / down_sw) if down_inv_sw is None else down_inv_sw
                down_wq_use = torch.ops.orrery.rocm_fp8_quantize_e4m3_with_scale(dw_2d, inv)
                down_sw_use = down_sw
            else:
                down_wq_use, down_sw_use = torch.ops.orrery.rocm_fp8_quantize_e4m3(dw_2d)
            n_out = int(dw_2d.shape[0])

        out_2d = _call_scaled_mm(act_q, down_wq_use.t(), scale_a=s_act, scale_b=down_sw_use, out_dtype=torch.bfloat16)

        if gu_wtq is not None:
            gu_saved, gu_kind = gu_wtq, "wtq"
        elif gu_wq is not None:
            gu_saved, gu_kind = gu_wq, "wq"
        else:
            gu_saved, gu_kind = gu_weight, "none"

        if down_wtq is not None:
            down_saved, down_kind = down_wtq, "wtq"
        elif down_wq is not None:
            down_saved, down_kind = down_wq, "wq"
        else:
            down_saved, down_kind = down_weight, "none"

        ctx.save_for_backward(xq_in, sx_in, gate_up, s_act, gu_saved, gu_sw_use, down_saved, down_sw_use)
        ctx.gu_kind = gu_kind
        ctx.down_kind = down_kind
        ctx.x_shape = orig_shape
        ctx.x_dtype = x.dtype
        ctx.gu_w_dtype = gu_weight.dtype
        ctx.down_w_dtype = down_weight.dtype
        return out_2d.reshape(*orig_shape[:-1], n_out)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        xq_in, sx_in, gate_up, s_act, gu_saved, gu_sw, down_saved, down_sw = ctx.saved_tensors
        dy_2d = grad_output.reshape(-1, grad_output.shape[-1]).contiguous()
        need_x = ctx.needs_input_grad[0]
        need_gu = ctx.needs_input_grad[1]
        need_down = ctx.needs_input_grad[2]

        dyq, dytq, s_dy = torch.ops.orrery.rocm_fp8_quantize_e5m2_dual(dy_2d)

        dx = None
        dw_gu = None
        dw_down = None
        if need_x or need_gu:
            if ctx.down_kind == "wtq":
                down_wtq = down_saved
            elif ctx.down_kind == "wq":
                down_wtq = torch.ops.orrery.rocm_fp8_transpose_u8(down_saved)
            else:
                _, down_wtq = torch.ops.orrery.rocm_fp8_quantize_e4m3_with_scale_dual(
                    down_saved.contiguous(), (1.0 / down_sw)
                )
            d_swiglu = _call_scaled_mm(dyq, down_wtq.t(), scale_a=s_dy, scale_b=down_sw, out_dtype=torch.bfloat16)
            if need_down:
                act_tq, dgu_q, dgu_tq, s_dgu = torch.ops.orrery.rocm_swiglu_bwd_xtq_and_e5m2_dual(
                    d_swiglu, gate_up, s_act
                )
                dw_down_raw = _call_scaled_mm(dytq, act_tq.t(), scale_a=s_dy, scale_b=s_act, out_dtype=torch.bfloat16)
                dw_down = dw_down_raw.to(ctx.down_w_dtype)
            else:
                dgu_q, dgu_tq, s_dgu = torch.ops.orrery.rocm_swiglu_bwd_fp8_e5m2_dual(d_swiglu, gate_up)

            if need_x:
                if ctx.gu_kind == "wtq":
                    gu_wtq = gu_saved
                elif ctx.gu_kind == "wq":
                    gu_wtq = torch.ops.orrery.rocm_fp8_transpose_u8(gu_saved)
                else:
                    _, gu_wtq = torch.ops.orrery.rocm_fp8_quantize_e4m3_with_scale_dual(
                        gu_saved.contiguous(), (1.0 / gu_sw)
                    )
                dx_2d = _call_scaled_mm(dgu_q, gu_wtq.t(), scale_a=s_dgu, scale_b=gu_sw, out_dtype=torch.bfloat16)
                dx = dx_2d.to(ctx.x_dtype).reshape(ctx.x_shape)
            if need_gu:
                xq_in_t = torch.ops.orrery.rocm_fp8_transpose_u8(xq_in)
                dw_gu_raw = _call_scaled_mm(dgu_tq, xq_in_t.t(), scale_a=s_dgu, scale_b=sx_in, out_dtype=torch.bfloat16)
                dw_gu = dw_gu_raw.to(ctx.gu_w_dtype)
        elif need_down:
            act_tq = torch.ops.orrery.rocm_swiglu_fwd_fp8_e4m3_t(gate_up, s_act)
            dw_down_raw = _call_scaled_mm(dytq, act_tq.t(), scale_a=s_dy, scale_b=s_act, out_dtype=torch.bfloat16)
            dw_down = dw_down_raw.to(ctx.down_w_dtype)

        return dx, dw_gu, dw_down, None, None, None, None, None, None, None, None


def can_use_rocm_fp8_fused_swiglu(
    x: torch.Tensor, gate_up_mod: nn.Module, down_mod: nn.Module
) -> bool:
    """True when RDNA 4 fused OCP FP8 SwiGLU FFN can run without changing semantics."""
    if os.environ.get("ORRERY_DISABLE_ROCM_FP8_SWIGLU") == "1":
        return False
    if not (
        getattr(gate_up_mod, "_is_orrery_ocp_fp8_linear", False)
        and getattr(down_mod, "_is_orrery_ocp_fp8_linear", False)
    ):
        return False
    if not (
        gate_up_mod.fp8_enabled
        and down_mod.fp8_enabled
        and gate_up_mod.fp8_recipe == "tensorwise"
        and down_mod.fp8_recipe == "tensorwise"
        and gate_up_mod.bias is None
        and down_mod.bias is None
    ):
        return False
    if x.dtype not in (torch.bfloat16, torch.float32):
        return False
    if not _use_rocm_rdna4_fp8_hip_kernels(x.device):
        return False
    if not (_can_use_hardware_fp8(x, gate_up_mod.weight) and gate_up_mod.out_features == 2 * down_mod.in_features):
        return False
    return (down_mod.in_features % 16 == 0) and (down_mod.out_features % 16 == 0)


def ocp_fp8_fused_swiglu_ffn(
    x: torch.Tensor, gate_up_mod: "OrreryFP8Linear", down_mod: "OrreryFP8Linear"
) -> torch.Tensor:
    """Execute fused ``gate_up_proj -> SwiGLU -> down_proj`` in OCP FP8 on RDNA 4."""
    gu_sw, gu_inv_sw, gu_wq, gu_wtq = gate_up_mod._get_cached_fp8_args(x, skip_shape_check=True)
    down_sw, down_inv_sw, down_wq, down_wtq = down_mod._get_cached_fp8_args(x, skip_shape_check=True)
    return _OcpFP8FusedSwiGLUFFNFn.apply(
        x,
        gate_up_mod.weight,
        down_mod.weight,
        gu_sw,
        gu_inv_sw,
        gu_wq,
        gu_wtq,
        down_sw,
        down_inv_sw,
        down_wq,
        down_wtq,
    )


def ocp_fp8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    recipe: str = "rowwise",
    cached_sw: torch.Tensor | None = None,
    cached_inv_sw: torch.Tensor | None = None,
    cached_wq: torch.Tensor | None = None,
    cached_wtq: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute an OCP FP8 linear layer on CUDA/ROCm or fall back cleanly to pure BF16 on CPU."""
    if recipe not in OCP_FP8_RECIPES:
        raise ValueError(f"ocp_fp8_recipe must be one of {OCP_FP8_RECIPES}, got {recipe!r}")
    if _can_use_hardware_fp8(x, weight):
        return _OcpFP8LinearFn.apply(
            x, weight, bias, recipe, cached_sw, cached_inv_sw, cached_wq, cached_wtq
        )
    # Pure-BF16 CPU (or non-16-aligned edge-batch) fallback
    b_bf16 = bias.to(torch.bfloat16) if bias is not None else None
    y = F.linear(x.to(torch.bfloat16), weight.to(torch.bfloat16), b_bf16)
    if torch.is_autocast_enabled() or x.dtype == torch.bfloat16:
        return y
    return y.to(x.dtype)


class OrreryFP8Linear(nn.Linear):
    """Drop-in ``nn.Linear`` subclass for compiled OCP FP8 training with live BF16 decay toggle.

    Subclassing ``nn.Linear`` keeps state_dict keys, Muon 2D parameter classification, and safetensors
    export 100% compatible with plain ``nn.Linear`` without any extra buffers or parameter copies.
    """

    _is_orrery_ocp_fp8_linear: bool = True

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        recipe: str = "rowwise",
        fp8_enabled: bool = True,
        cache_weight_scales: bool = False,
        cache_weights: bool = False,
        cache_weights_mode: str = "both",
        device=None,
        dtype=None,
    ) -> None:
        if recipe not in OCP_FP8_RECIPES:
            raise ValueError(f"ocp_fp8_recipe must be one of {OCP_FP8_RECIPES}, got {recipe!r}")
        if cache_weights_mode not in OCP_FP8_WEIGHT_CACHE_MODES:
            raise ValueError(
                f"cache_weights_mode must be one of {OCP_FP8_WEIGHT_CACHE_MODES}, got {cache_weights_mode!r}"
            )
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        self._fp8_recipe: str = str(recipe)
        self.fp8_enabled: bool = bool(fp8_enabled)
        self.cache_weights: bool = bool(cache_weights)
        self.cache_weights_mode: str = str(cache_weights_mode)
        self.cache_weight_scales: bool = bool(cache_weight_scales or self.cache_weights)
        self._weight_scale_cache: OcpFP8WeightScaleCache = OcpFP8WeightScaleCache()
        self.register_buffer("_fp8_sw_buf", None, persistent=False)
        self.register_buffer("_fp8_inv_sw_buf", None, persistent=False)
        self.register_buffer("_fp8_wq_buf", None, persistent=False)
        self.register_buffer("_fp8_wtq_buf", None, persistent=False)
        if self.cache_weight_scales and self.weight is not None:
            self._init_scale_buffers_from_weight()

    @property
    def fp8_recipe(self) -> str:
        return self._fp8_recipe

    @fp8_recipe.setter
    def fp8_recipe(self, value: str) -> None:
        recipe = str(value)
        if recipe not in OCP_FP8_RECIPES:
            raise ValueError(f"ocp_fp8_recipe must be one of {OCP_FP8_RECIPES}, got {value!r}")
        prev = getattr(self, "_fp8_recipe", None)
        self._fp8_recipe = recipe
        if prev is not None and prev != recipe:
            if self._weight_scale_cache.cached_sw is not None:
                self._weight_scale_cache.invalidate(bump_generation=True)
            if self.cache_weight_scales and self.weight is not None:
                self._init_scale_buffers_from_weight()

    @property
    def weight_generation(self) -> int:
        return self._weight_scale_cache.weight_generation

    @property
    def _cached_sw(self) -> torch.Tensor | None:
        return self._weight_scale_cache.cached_sw

    @property
    def _cached_gen(self) -> int:
        return self._weight_scale_cache.weight_generation

    @property
    def _cached_key(self) -> tuple[int, int, int, str, torch.dtype, torch.Size, torch.device, int] | None:
        return self._weight_scale_cache.cached_key

    def _scale_shape(self) -> tuple[int, ...]:
        if self._fp8_recipe == "tensorwise":
            return ()
        n_rows = int(self.weight.shape[0]) if self.weight is not None and self.weight.ndim >= 1 else int(self.out_features)
        return (n_rows, 1)

    @torch.no_grad()
    def _sync_scale_buffers(self, sw: torch.Tensor, inv_sw: torch.Tensor) -> None:
        target_dev = self.weight.device if self.weight is not None else sw.device
        sw_f32 = sw.detach().to(device=target_dev, dtype=torch.float32)
        inv_f32 = inv_sw.detach().to(device=target_dev, dtype=torch.float32)
        cur_sw = self._buffers.get("_fp8_sw_buf")
        cur_inv = self._buffers.get("_fp8_inv_sw_buf")
        if (
            cur_sw is None
            or cur_inv is None
            or cur_sw.device != sw_f32.device
            or cur_sw.shape != sw_f32.shape
            or cur_sw.dtype != torch.float32
            or cur_inv.device != inv_f32.device
            or cur_inv.shape != inv_f32.shape
            or cur_inv.dtype != torch.float32
        ):
            self.register_buffer("_fp8_sw_buf", sw_f32.clone(), persistent=False)
            self.register_buffer("_fp8_inv_sw_buf", inv_f32.clone(), persistent=False)
        else:
            cur_sw.copy_(sw_f32)
            cur_inv.copy_(inv_f32)

    @torch.no_grad()
    def _clear_weight_buffers(self) -> None:
        self._buffers["_fp8_wq_buf"] = None
        self._buffers["_fp8_wtq_buf"] = None

    def _cache_fwd_weight(self) -> bool:
        return self.cache_weights and self.cache_weights_mode in ("both", "fwd")

    def _cache_bwd_weight(self) -> bool:
        return self.cache_weights and self.cache_weights_mode in ("both", "bwd")

    def _weight_buffers_missing(self) -> bool:
        if not self.cache_weights or self._fp8_recipe != "tensorwise" or not self.fp8_enabled:
            return False
        if self._cache_bwd_weight() and self._buffers.get("_fp8_wtq_buf") is None:
            return True
        if self._cache_fwd_weight() and self._buffers.get("_fp8_wq_buf") is None:
            return True
        return False

    @torch.no_grad()
    def _sync_weight_buffers(self, sw: torch.Tensor, inv_sw: torch.Tensor) -> None:
        if (
            not self.cache_weights
            or not self.fp8_enabled
            or self._fp8_recipe != "tensorwise"
            or self.weight is None
        ):
            self._clear_weight_buffers()
            return
        cache_fwd = self._cache_fwd_weight()
        cache_bwd = self._cache_bwd_weight()
        w = self.weight
        w_shape = (int(w.shape[0]), int(w.shape[1])) if w.ndim == 2 else (int(w.numel() // max(1, w.shape[-1])), int(w.shape[-1]))
        wt_shape = (w_shape[1], w_shape[0])
        if w.device.type == "meta":
            if cache_fwd:
                self.register_buffer("_fp8_wq_buf", torch.empty(w_shape, dtype=OCP_FP8_FWD_DTYPE, device="meta"), persistent=False)
            else:
                self._buffers["_fp8_wq_buf"] = None
            if cache_bwd:
                self.register_buffer("_fp8_wtq_buf", torch.empty(wt_shape, dtype=OCP_FP8_FWD_DTYPE, device="meta"), persistent=False)
            else:
                self._buffers["_fp8_wtq_buf"] = None
            return
        w_2d = (w.detach() if w.ndim == 2 else w.detach().reshape(-1, w.shape[-1])).contiguous()
        sw_dev = sw.detach().to(device=w_2d.device, dtype=torch.float32)
        inv_dev = inv_sw.detach().to(device=w_2d.device, dtype=torch.float32)
        use_hip = _use_rocm_rdna4_fp8_hip_kernels(w_2d.device) and w_2d.dtype in (torch.bfloat16, torch.float32)
        wq: torch.Tensor | None = None
        wtq: torch.Tensor | None = None
        if use_hip:
            if cache_bwd:
                wq_tmp, wtq = torch.ops.orrery.rocm_fp8_quantize_e4m3_with_scale_dual(w_2d, inv_dev)
                if cache_fwd:
                    wq = wq_tmp
            elif cache_fwd:
                wq = torch.ops.orrery.rocm_fp8_quantize_e4m3_with_scale(w_2d, inv_dev)
        else:
            wq_tmp, _ = _quantize_fp8_tensorwise_with_scale(w_2d, OCP_FP8_FWD_DTYPE, OCP_E4M3_MAX, sw_dev, inv_dev)
            if cache_fwd:
                wq = wq_tmp
            if cache_bwd:
                wtq = wq_tmp.view(torch.uint8).t().contiguous().view(OCP_FP8_FWD_DTYPE)
        if cache_fwd and wq is not None:
            cur_wq = self._buffers.get("_fp8_wq_buf")
            if (
                cur_wq is None
                or cur_wq.device != wq.device
                or cur_wq.shape != wq.shape
                or cur_wq.dtype != OCP_FP8_FWD_DTYPE
            ):
                self.register_buffer("_fp8_wq_buf", wq.clone(), persistent=False)
            else:
                cur_wq.copy_(wq)
        else:
            self._buffers["_fp8_wq_buf"] = None
        if cache_bwd and wtq is not None:
            cur_wtq = self._buffers.get("_fp8_wtq_buf")
            if (
                cur_wtq is None
                or cur_wtq.device != wtq.device
                or cur_wtq.shape != wtq.shape
                or cur_wtq.dtype != OCP_FP8_FWD_DTYPE
            ):
                self.register_buffer("_fp8_wtq_buf", wtq.clone(), persistent=False)
            else:
                cur_wtq.copy_(wtq)
        else:
            self._buffers["_fp8_wtq_buf"] = None

    @torch.no_grad()
    def _init_scale_buffers_from_weight(self) -> None:
        if not self.cache_weight_scales or self.weight is None:
            return
        if self.weight.device.type == "meta":
            shape = self._scale_shape()
            self.register_buffer("_fp8_sw_buf", torch.empty(shape, dtype=torch.float32, device="meta"), persistent=False)
            self.register_buffer("_fp8_inv_sw_buf", torch.empty(shape, dtype=torch.float32, device="meta"), persistent=False)
            if self.cache_weights and self._fp8_recipe == "tensorwise" and self.fp8_enabled:
                self._sync_weight_buffers(self._buffers["_fp8_sw_buf"], self._buffers["_fp8_inv_sw_buf"])
            return
        w_2d = self.weight if self.weight.ndim == 2 else self.weight.reshape(-1, self.weight.shape[-1])
        sw, inv_sw = _compute_fp8_weight_scale(w_2d, self._fp8_recipe, OCP_FP8_FWD_DTYPE, OCP_E4M3_MAX)
        self._sync_scale_buffers(sw, inv_sw)
        if self.cache_weights:
            self._sync_weight_buffers(sw, inv_sw)

    @torch.no_grad()
    def refresh_weight_scale(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Eagerly compute/validate and copy in-place the fixed-shape FP8 scale (and optional weight) buffers."""
        if not self.cache_weight_scales or self.weight is None or self.weight.device.type == "meta":
            return None
        key_before = self._weight_scale_cache.cached_key
        sw, inv_sw = self._weight_scale_cache.get_or_compute(self.weight, self._fp8_recipe)
        self._sync_scale_buffers(sw, inv_sw)
        if self.cache_weights and (
            self._weight_scale_cache.cached_key != key_before or self._weight_buffers_missing()
        ):
            self._sync_weight_buffers(sw, inv_sw)
        return sw, inv_sw

    def _apply(self, fn: Any, recurse: bool = True) -> "OrreryFP8Linear":
        sw_buf = self._buffers.get("_fp8_sw_buf")
        inv_buf = self._buffers.get("_fp8_inv_sw_buf")
        wq_buf = self._buffers.get("_fp8_wq_buf")
        wtq_buf = self._buffers.get("_fp8_wtq_buf")
        self._buffers["_fp8_sw_buf"] = None
        self._buffers["_fp8_inv_sw_buf"] = None
        self._buffers["_fp8_wq_buf"] = None
        self._buffers["_fp8_wtq_buf"] = None
        try:
            ret = super()._apply(fn, recurse=recurse)
        finally:
            w = self.weight
            if sw_buf is not None:
                if w is not None and w.device.type == "meta":
                    sw_buf = torch.empty(sw_buf.shape, dtype=torch.float32, device="meta")
                elif w is not None and sw_buf.device.type == "meta":
                    sw_buf = torch.empty(sw_buf.shape, dtype=torch.float32, device=w.device)
                elif w is not None and sw_buf.device != w.device:
                    sw_buf = sw_buf.to(device=w.device, dtype=torch.float32)
            if inv_buf is not None:
                if w is not None and w.device.type == "meta":
                    inv_buf = torch.empty(inv_buf.shape, dtype=torch.float32, device="meta")
                elif w is not None and inv_buf.device.type == "meta":
                    inv_buf = torch.empty(inv_buf.shape, dtype=torch.float32, device=w.device)
                elif w is not None and inv_buf.device != w.device:
                    inv_buf = inv_buf.to(device=w.device, dtype=torch.float32)
            if wq_buf is not None:
                if w is not None and w.device.type == "meta":
                    wq_buf = torch.empty(wq_buf.shape, dtype=OCP_FP8_FWD_DTYPE, device="meta")
                elif w is not None and wq_buf.device.type == "meta":
                    wq_buf = torch.empty(wq_buf.shape, dtype=OCP_FP8_FWD_DTYPE, device=w.device)
                elif w is not None and wq_buf.device != w.device:
                    wq_buf = wq_buf.to(device=w.device, dtype=OCP_FP8_FWD_DTYPE)
            if wtq_buf is not None:
                if w is not None and w.device.type == "meta":
                    wtq_buf = torch.empty(wtq_buf.shape, dtype=OCP_FP8_FWD_DTYPE, device="meta")
                elif w is not None and wtq_buf.device.type == "meta":
                    wtq_buf = torch.empty(wtq_buf.shape, dtype=OCP_FP8_FWD_DTYPE, device=w.device)
                elif w is not None and wtq_buf.device != w.device:
                    wtq_buf = wtq_buf.to(device=w.device, dtype=OCP_FP8_FWD_DTYPE)
            self._buffers["_fp8_sw_buf"] = sw_buf
            self._buffers["_fp8_inv_sw_buf"] = inv_buf
            self._buffers["_fp8_wq_buf"] = wq_buf
            self._buffers["_fp8_wtq_buf"] = wtq_buf
        if self._weight_scale_cache.cached_sw is not None:
            self._weight_scale_cache.invalidate(bump_generation=True)
        if self.cache_weight_scales and self.weight is not None:
            self._init_scale_buffers_from_weight()
        return ret

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        self._weight_scale_cache.invalidate(bump_generation=True)
        if (
            self.cache_weight_scales
            and self.weight is not None
            and self.weight.device.type != "meta"
            and self.weight.ndim >= 1
            and self.weight.numel() > 0
        ):
            self._init_scale_buffers_from_weight()

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        recipe: str = "rowwise",
        fp8_enabled: bool = True,
        cache_weight_scales: bool = False,
        cache_weights: bool = False,
        cache_weights_mode: str = "both",
    ) -> "OrreryFP8Linear":
        """Wrap an existing ``nn.Linear`` in-place with zero parameter allocation or copy."""
        mod = cls(
            linear.in_features,
            linear.out_features,
            bias=linear.bias is not None,
            recipe=recipe,
            fp8_enabled=fp8_enabled,
            cache_weight_scales=cache_weight_scales,
            cache_weights=cache_weights,
            cache_weights_mode=cache_weights_mode,
            device="meta",
        )
        mod.weight = linear.weight
        mod.bias = linear.bias
        if mod.cache_weight_scales:
            mod._init_scale_buffers_from_weight()
        return mod

    def compute_or_get_weight_scale(
        self,
        *,
        return_inv: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Compute or retrieve the cached FP8 weight scale (CPU/GPU compatible for testing & GA reuse)."""
        if self.cache_weight_scales:
            if torch.compiler.is_compiling():
                sw = self._buffers.get("_fp8_sw_buf")
                inv_sw = self._buffers.get("_fp8_inv_sw_buf")
                if sw is None or inv_sw is None:
                    sw, inv_sw = self._weight_scale_cache.get_or_compute(self.weight, self._fp8_recipe)
            else:
                sw, inv_sw = self._weight_scale_cache.get_or_compute(self.weight, self._fp8_recipe)
                self._sync_scale_buffers(sw, inv_sw)
        else:
            w_2d = self.weight if self.weight.ndim == 2 else self.weight.reshape(-1, self.weight.shape[-1])
            sw, inv_sw = _compute_fp8_weight_scale(w_2d, self._fp8_recipe, OCP_FP8_FWD_DTYPE, OCP_E4M3_MAX)
        return (sw, inv_sw) if return_inv else sw

    def _get_cached_fp8_args(
        self, input: torch.Tensor, *, skip_shape_check: bool = False
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        cached_sw: torch.Tensor | None = None
        cached_inv_sw: torch.Tensor | None = None
        cached_wq: torch.Tensor | None = None
        cached_wtq: torch.Tensor | None = None
        hw_ok = (
            (input.device.type == "cuda" and self.weight.device.type == "cuda" and hasattr(torch, "_scaled_mm"))
            if skip_shape_check
            else _can_use_hardware_fp8(input, self.weight)
        )
        if self.cache_weight_scales and hw_ok:
            if torch.compiler.is_compiling():
                cached_sw = self._buffers.get("_fp8_sw_buf")
                cached_inv_sw = self._buffers.get("_fp8_inv_sw_buf")
                if self.cache_weights and self._fp8_recipe == "tensorwise":
                    cached_wq = self._buffers.get("_fp8_wq_buf")
                    cached_wtq = self._buffers.get("_fp8_wtq_buf")
            else:
                key_before = self._weight_scale_cache.cached_key
                cached_sw, cached_inv_sw = self._weight_scale_cache.get_or_compute(self.weight, self._fp8_recipe)
                self._sync_scale_buffers(cached_sw, cached_inv_sw)
                if self.cache_weights and self._fp8_recipe == "tensorwise":
                    if self._weight_scale_cache.cached_key != key_before or self._weight_buffers_missing():
                        self._sync_weight_buffers(cached_sw, cached_inv_sw)
                    cached_wq = self._buffers.get("_fp8_wq_buf")
                    cached_wtq = self._buffers.get("_fp8_wtq_buf")
        return cached_sw, cached_inv_sw, cached_wq, cached_wtq

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if not self.fp8_enabled:
            if not torch.is_autocast_enabled() and input.dtype != self.weight.dtype:
                b = self.bias.to(self.weight.dtype) if self.bias is not None else None
                return F.linear(input.to(self.weight.dtype), self.weight, b).to(input.dtype)
            return F.linear(input, self.weight, self.bias)
        cached_sw, cached_inv_sw, cached_wq, cached_wtq = self._get_cached_fp8_args(input)
        return ocp_fp8_linear(
            input,
            self.weight,
            self.bias,
            recipe=self._fp8_recipe,
            cached_sw=cached_sw,
            cached_inv_sw=cached_inv_sw,
            cached_wq=cached_wq,
            cached_wtq=cached_wtq,
        )

    def extra_repr(self) -> str:
        return (
            f"{super().extra_repr()}, ocp_fp8_recipe={self.fp8_recipe!r}, "
            f"fp8_enabled={self.fp8_enabled}, cache_weight_scales={self.cache_weight_scales}, "
            f"cache_weights={self.cache_weights}"
        )


def is_ocp_fp8_eligible_linear(
    mod: nn.Module,
    fqn: str,
    *,
    min_dim: int | None = None,
) -> bool:
    """True for large 2D hidden Linear layers eligible for OCP FP8 conversion."""
    if not isinstance(mod, nn.Linear) or isinstance(mod, OrreryFP8Linear):
        return False
    for bad in _CONTROL_EXCLUDED_SUBSTRINGS:
        if bad in fqn:
            return False
    if "embed" in fqn:
        return False
    floor = DEFAULT_OCP_FP8_MIN_DIM if min_dim is None else int(min_dim)
    return (
        mod.in_features % 16 == 0
        and mod.out_features % 16 == 0
        and min(mod.in_features, mod.out_features) >= floor
    )


def convert_to_ocp_fp8_linear(
    model: nn.Module,
    *,
    recipe: str = "rowwise",
    min_dim: int | None = None,
    strict: bool = True,
    cache_weight_scales: bool = False,
    cache_weights: bool = False,
    cache_weights_mode: str = "both",
) -> int:
    """Replace eligible 2D hidden ``nn.Linear`` modules in-place with ``OrreryFP8Linear``."""
    if recipe not in OCP_FP8_RECIPES:
        raise ValueError(f"ocp_fp8_recipe must be one of {OCP_FP8_RECIPES}, got {recipe!r}")
    if cache_weights_mode not in OCP_FP8_WEIGHT_CACHE_MODES:
        raise ValueError(
            f"cache_weights_mode must be one of {OCP_FP8_WEIGHT_CACHE_MODES}, got {cache_weights_mode!r}"
        )
    targets: list[tuple[str, nn.Linear]] = [
        (fqn, mod)
        for fqn, mod in model.named_modules()
        if is_ocp_fp8_eligible_linear(mod, fqn, min_dim=min_dim)
    ]
    if not targets:
        if strict:
            raise RuntimeError(
                "--ocp-fp8-linear was requested but no Linear layer is eligible for OCP FP8 conversion; "
                "refusing silent no-op."
            )
        return 0
    # Pre-warm modeling_orrery's lazy cache so torch.compile(--compile-mode blocks) never traces _load_sibling().
    import sys as _sys

    _modeling_mod = _sys.modules.get("orrery.modeling_orrery")
    _lp_cache = getattr(_modeling_mod, "_LOWPREC_TRAINING_CACHE", None)
    if isinstance(_lp_cache, dict):
        _lp_cache["mod"] = _sys.modules[__name__]
    _rocm_cache = getattr(_modeling_mod, "_FUSED_ROCM_OPS_CACHE", None)
    if isinstance(_rocm_cache, dict) and "mod" not in _rocm_cache:
        try:
            from . import fused_rocm_ops as _fro

            _rocm_cache["mod"] = _fro
        except Exception:
            pass
    for fqn, mod in targets:
        parent_name, _, child_name = fqn.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(
            parent,
            child_name,
            OrreryFP8Linear.from_linear(
                mod,
                recipe=recipe,
                fp8_enabled=True,
                cache_weight_scales=cache_weight_scales,
                cache_weights=cache_weights,
                cache_weights_mode=cache_weights_mode,
            ),
        )
    return len(targets)


def bump_ocp_fp8_weight_generation(model: nn.Module) -> int:
    """Increment ``weight_generation`` and drop cached weight scales on all ``OrreryFP8Linear`` modules."""
    count = 0
    for mod in model.modules():
        if getattr(mod, "_is_orrery_ocp_fp8_linear", False):
            mod._weight_scale_cache.invalidate(bump_generation=True)
            count += 1
    return count


def invalidate_ocp_fp8_weight_scale_cache(model: nn.Module) -> int:
    """Clear cached FP8 weight scales and bump generation on all ``OrreryFP8Linear`` modules."""
    return bump_ocp_fp8_weight_generation(model)


@torch.no_grad()
def refresh_ocp_fp8_weight_scales(model: nn.Module, *, force: bool = False) -> int:
    """Eagerly compute and update fixed-shape non-persistent FP8 scale buffers in place outside compiled blocks."""
    count = 0
    for mod in model.modules():
        if getattr(mod, "_is_orrery_ocp_fp8_linear", False) and mod.cache_weight_scales and mod.fp8_enabled:
            if force:
                mod._weight_scale_cache.invalidate(bump_generation=True)
            mod.refresh_weight_scale()
            count += 1
    return count


def get_ocp_fp8_weight_scale_cache_stats(model: nn.Module) -> dict[str, int]:
    """Return aggregate ``{"hits", "misses", "invalidations", "modules"}`` across ``OrreryFP8Linear`` layers."""
    hits = 0
    misses = 0
    invalidations = 0
    modules = 0
    for mod in model.modules():
        if getattr(mod, "_is_orrery_ocp_fp8_linear", False):
            cache = mod._weight_scale_cache
            hits += int(cache.hits)
            misses += int(cache.misses)
            invalidations += int(cache.invalidations)
            modules += 1
    return {
        "hits": hits,
        "misses": misses,
        "invalidations": invalidations,
        "modules": modules,
    }


def set_ocp_fp8_enabled(model: nn.Module, enabled: bool) -> int:
    """Toggle ``fp8_enabled`` on every ``OrreryFP8Linear`` inside ``model`` without rebuilding params."""
    count = 0
    flag = bool(enabled)
    for mod in model.modules():
        if getattr(mod, "_is_orrery_ocp_fp8_linear", False):
            changed = mod.fp8_enabled != flag
            mod.fp8_enabled = flag
            if changed:
                mod._weight_scale_cache.invalidate(bump_generation=True)
                if not flag:
                    mod._clear_weight_buffers()
                elif mod.cache_weight_scales and mod.weight is not None and mod.weight.device.type != "meta":
                    mod._init_scale_buffers_from_weight()
            count += 1
    return count


def ocp_fp8_should_decay(step: int, total_steps: int, decay_frac: float) -> bool:
    """True when 0-indexed ``step`` is inside the final ``decay_frac`` BF16-decay phase of training."""
    frac = float(decay_frac)
    if frac <= 0.0 or total_steps <= 0:
        return False
    if frac >= 1.0:
        return True
    decay_start = max(0, int(math.floor((1.0 - frac) * int(total_steps))))
    return int(step) >= decay_start


def ocp_fp8_should_decay_tokens(tokens_seen: int, total_tokens: int, decay_frac: float) -> bool:
    """True when committed ``tokens_seen`` has entered the final ``decay_frac`` BF16-decay phase of ``total_tokens``."""
    frac = float(decay_frac)
    if frac <= 0.0 or total_tokens <= 0:
        return False
    if frac >= 1.0:
        return True
    decay_start = max(0, int(math.floor((1.0 - frac) * int(total_tokens))))
    return int(tokens_seen) >= decay_start


# --------------------------------------------------------------------------------------------------------------
# Pillar 3: SAMuon-lite (Rank-1 Power-Iteration Spectral Head/Bulk Allocation)
# --------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def samuon_lite_apply_(
    pre_ns: torch.Tensor,
    orth: torch.Tensor,
    v_buf: torch.Tensor,
    *,
    rho: float,
    eps: float = 1e-8,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Rank-1 power-iteration spectral head/bulk reweighting of a Newton-Schulz orthogonalized matrix.

    Tracks the dominant right singular vector ``v_buf`` (shape ``[n_cols]``) of ``pre_ns`` (shape ``[m, n]``)
    using one O(mn) power iteration in FP32, boosts the rank-1 spectral head component by ``(1 + rho)`` and
    attenuates the orthogonal bulk by ``(1 - rho)``, and rescales back to ``||orth||_F`` so Muon's LR scale
    is preserved. Mutates ``v_buf`` in place (using stochastic rounding if ``v_buf`` is ``bfloat16``).
    """
    rho_f = float(rho)
    if not (0.0 <= rho_f < 1.0):
        raise ValueError(f"samuon_rho must be in [0, 1), got {rho!r}")
    if rho_f == 0.0:
        return orth

    m = pre_ns.float()
    o = orth.float()
    v = v_buf.float()
    u = m @ v
    u_norm = u.norm()
    if not torch.isfinite(u_norm) or float(u_norm.item()) <= eps:
        return orth
    u_hat = u / u_norm
    v_new = m.t() @ u_hat
    v_norm = v_new.norm()
    if not torch.isfinite(v_norm) or float(v_norm.item()) <= eps:
        return orth
    v_hat = v_new / v_norm

    if v_buf.dtype == torch.bfloat16 and generator is not None:
        from .muon import store_state_

        store_state_(v_buf, v_hat, generator)
    else:
        v_buf.copy_(v_hat.to(v_buf.dtype))

    s = torch.dot(u_hat, o @ v_hat)
    o_norm = o.norm()
    o_sa = (1.0 - rho_f) * o + (2.0 * rho_f * s) * torch.outer(u_hat, v_hat)
    o_sa_norm = o_sa.norm()
    if torch.isfinite(o_sa_norm) and float(o_sa_norm.item()) > eps and float(o_norm.item()) > eps:
        o_sa = o_sa * (o_norm / o_sa_norm)
    return o_sa.to(orth.dtype)
