"""Orrery Hugging Face PreTrainedModel implementation.

Normally loaded through the in-package classes; a checkpoint may also opt in to remote code explicitly:
  - Chunkwise parallel WY Gated DeltaNet (exact parity with O(1) step recurrence)
  - Full RoPE Grouped-Query Attention with QK-RMSNorm
  - Weight-tied Recursive Hybrid Trunk with Huginn-style prelude injection,
    per-loop FiLM + low-rank modulation, and Mixture-of-Recursions token gating
  - Engram Conditional Memory (deterministic bigram/trigram hashed table with
    optional host-CPU RAM offload and context-aware gated residual fusion)
  - Pluggable FlexOlmo / Branch-Train-Mix sparse SwiGLU expert banks
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.util
import itertools
import json
import logging
import math
import os
from pathlib import Path
import shutil
import struct
import sys
from dataclasses import dataclass
from typing import Any, Collection, Iterable, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GenerationMixin, PreTrainedModel
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast

_USE_CACHE_FIELD = "cache" in getattr(BaseModelOutputWithPast, "__dataclass_fields__", {})

from .configuration_orrery import (
    ROUTER_BIAS_MODES,
    OrreryConfig,
    has_any_delta_pillar,
    has_any_v3_pillar,
    normalize_attn_output_gate,
    normalize_delta_config,
    normalize_v3_config,
    validate_core_v2_config,
    validate_kv_short_conv,
)

if False:  # pragma: no cover - never executed
    # These statically visible relative imports are what make transformers copy the sibling files next to
    # this module when a checkpoint is *explicitly* loaded with trust_remote_code=True. The loaders below
    # then import them as in-package siblings; they never read or fetch files themselves.
    from .delta_core import *  # noqa: F401,F403
    from .fused_deltanet import *  # noqa: F401,F403
    from .v3_core import *  # noqa: F401,F403


def _load_sibling(name: str, purpose: str, *, optional: bool = False):
    """Import an Orrery helper module that ships inside the installed package, failing closed.

    Nothing is fetched from the Hub, read from ``config._name_or_path``, or taken from ``sys.path``:
    the only file ever executed is ``<name>.py`` next to this module, i.e. inside the installed
    package directory. A missing module raises ImportError naming it (or returns None if optional).
    """
    if __package__:
        try:
            return importlib.import_module("." + name, __package__)
        except ImportError:
            pass
    else:
        path = Path(__file__).resolve().with_name(name + ".py")
        if path.is_file():
            mod_name = "_orrery_" + name
            cached_mod = sys.modules.get(mod_name)
            if cached_mod is not None and getattr(cached_mod, "__file__", None) == str(path):
                return cached_mod
            spec = importlib.util.spec_from_file_location(mod_name, path)
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                sys.modules[mod_name] = mod
                spec.loader.exec_module(mod)
                return mod
    if optional:
        return None
    raise ImportError(f"{purpose} requires the in-package module {name!r}, which could not be imported; "
                      "remote or checkpoint-supplied copies are never loaded.")


def _load_v3_core(config: Any = None):
    """Load the in-package `v3_core` lazily (``config`` is accepted for compatibility and ignored)."""
    return _load_sibling("v3_core", "Orrery-v3 features")


def _load_delta_core(config: Any = None):
    """Load the in-package `delta_core` lazily (``config`` is accepted for compatibility and ignored)."""
    return _load_sibling("delta_core", "Orrery-Delta features")


def _load_fused_deltanet(config: Any = None, *, optional: bool = False):
    """Load the in-package `fused_deltanet` lazily (``config`` is accepted for compatibility and ignored)."""
    return _load_sibling("fused_deltanet", "Orrery fused DeltaNet", optional=optional)


def _load_cplm_lexical(config: Any = None):
    """Load the in-package `cplm_lexical` lazily (``config`` is accepted for compatibility and ignored)."""
    return _load_sibling("cplm_lexical", "Orrery CPLM lexical features")


_MAX_MANIFEST_BYTES = 16 * 1024 * 1024
_FILE_ATTRIBUTE_REPARSE_POINT = getattr(os, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
_FAST_INFERENCE_INIT_LOCK = __import__("threading").Lock()


def _assert_no_symlink_or_reparse_chain(
    raw_path: Path, *, label: str, allowed_root: str | Path | None = None
) -> None:
    """Reject symlinks and Windows reparse points on ``raw_path`` and its ancestors before ``realpath()``."""
    import stat as _stat

    raw_str = str(raw_path)
    if "\x00" in raw_str:
        raise ValueError(f"Unsafe NUL byte in {label}: {raw_path!r}")
    reparse_flag = int(getattr(_stat, "FILE_ATTRIBUTE_REPARSE_POINT", _FILE_ATTRIBUTE_REPARSE_POINT))
    seen: set[str] = set()

    def _visit(cand: str) -> None:
        if not cand or cand in seen:
            return
        seen.add(cand)
        try:
            st = os.lstat(cand)
        except FileNotFoundError:
            return
        except OSError as exc:
            raise ValueError(f"Cannot inspect {label} path component {cand}: {exc}") from exc
        if _stat.S_ISLNK(st.st_mode):
            raise ValueError(f"Refusing symlink in {label} path component: {cand}")
        if int(getattr(st, "st_file_attributes", 0) or 0) & reparse_flag:
            raise ValueError(f"Refusing reparse point/junction in {label} path component: {cand}")

    if allowed_root is not None:
        root_real = os.path.realpath(str(allowed_root))
        root_pfx = root_real if root_real.endswith(os.sep) else root_real + os.sep
        root_nc = os.path.normcase(root_real)
        root_pfx_nc = os.path.normcase(root_pfx)
        cand_abs = os.path.abspath(raw_str)
        cand_nc = os.path.normcase(cand_abs)
        if cand_nc != root_nc and not cand_nc.startswith(root_pfx_nc):
            raise ValueError(f"{label} resolves outside {root_real}: {raw_path}")
        _visit(root_real)
        rel = os.path.relpath(cand_abs, root_real)
        if rel not in ("", "."):
            cur_s = root_real
            for part in Path(rel).parts:
                if part in ("", "."):
                    continue
                if part == "..":
                    raise ValueError(f"{label} contains traversal outside {root_real}: {raw_path}")
                cur_s = os.path.join(cur_s, part)
                cur_abs = os.path.abspath(cur_s)
                if not cur_abs.startswith(root_pfx) or not os.path.normcase(cur_abs).startswith(root_pfx_nc):
                    raise ValueError(f"{label} resolves outside {root_real}: {raw_path}")
                _visit(cur_abs)
        return

    candidates: list[str] = []
    parts = raw_path.parts
    if parts:
        acc = parts[0]
        candidates.append(acc)
        for part in parts[1:]:
            acc = os.path.join(acc, part)
            candidates.append(acc)
    cur = Path(os.path.abspath(raw_str))
    while True:
        candidates.append(str(cur))
        parent = cur.parent
        if parent == cur:
            break
        cur = parent
    for cand in candidates:
        _visit(cand)


def _read_json_file_bounded(
    path: str | Path,
    *,
    max_bytes: int = _MAX_MANIFEST_BYTES,
    allowed_root: str | Path | None = None,
    label: str = "JSON file",
) -> Any:
    """Safely read a JSON file via pre-``realpath`` ``lstat``, ``O_NOFOLLOW``, ``S_ISREG``, and size bound."""
    import json as _json
    import stat as _stat

    raw_path = Path(path)
    _assert_no_symlink_or_reparse_chain(raw_path, label=label)
    real_p = os.path.normcase(os.path.realpath(str(raw_path)))
    if allowed_root is not None:
        root_base = os.path.normcase(os.path.realpath(str(allowed_root)))
        root_prefix = root_base if root_base.endswith(os.sep) else root_base + os.sep
        if not real_p.startswith(root_prefix):
            raise ValueError(f"{label} resolves outside allowed root {root_base}: {raw_path}")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(real_p, flags)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"{label} does not exist: {raw_path}") from exc
    except OSError as exc:
        raise ValueError(f"Refusing {label} {raw_path}: {exc}") from exc
    try:
        st = os.fstat(fd)
        if not _stat.S_ISREG(st.st_mode):
            raise ValueError(f"{label} is not a regular file: {raw_path}")
        file_size = int(st.st_size)
        if file_size > max_bytes:
            raise ValueError(f"{label} ({file_size} bytes) exceeds max_bytes ({max_bytes}): {raw_path}")
        with os.fdopen(fd, "rb", closefd=False) as fh:
            data = fh.read(file_size + 1)
        if len(data) != file_size:
            raise ValueError(f"{label} size changed during read: {raw_path}")
    finally:
        os.close(fd)
    try:
        return _json.loads(data.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"Corrupt JSON in {label} {raw_path}: {exc}") from exc

# The loaded ``fused_deltanet`` module is cached here, keyed by the config's ``_name_or_path`` (None = default
# lookup), and never stored on a layer: a module object in instance state makes ``copy.deepcopy(model)`` and
# ``torch.save(model)`` fail with "cannot pickle 'module' object". A cached None records "not available".
_FUSED_DELTANET_CACHE: dict[str | None, Any] = {}


def _cached_fused_deltanet(key: str | None, *, optional: bool = True):
    """``_load_fused_deltanet`` memoised per config path (module-level state, safe to call from a layer)."""
    if key in _FUSED_DELTANET_CACHE:
        mod = _FUSED_DELTANET_CACHE[key]
        if mod is not None or optional:
            return mod
    mod = _load_fused_deltanet(key, optional=optional)
    if not (hasattr(torch, "compiler") and torch.compiler.is_compiling()):
        _FUSED_DELTANET_CACHE[key] = mod
    return mod


# Module-level lazy cache for opt-in ROCm fused ops (never stored on layers; no static remote-code import).
_FUSED_ROCM_OPS_CACHE: dict[str, Any] = {}
_LOWPREC_TRAINING_CACHE: dict[str, Any] = {}


def _cached_fused_rocm_ops(*, optional: bool = True):
    """Load the in-package ``fused_rocm_ops`` module lazily without adding a static sibling import."""
    if "mod" in _FUSED_ROCM_OPS_CACHE:
        mod = _FUSED_ROCM_OPS_CACHE["mod"]
        if mod is not None or optional:
            return mod
    mod = _load_sibling("fused_rocm_ops", "Orrery ROCm fused ops", optional=optional)
    if not (hasattr(torch, "compiler") and torch.compiler.is_compiling()):
        _FUSED_ROCM_OPS_CACHE["mod"] = mod
    return mod


def _cached_lowprec_training(*, optional: bool = True):
    """Load the in-package ``lowprec_training`` module lazily without adding a static sibling import."""
    if "mod" in _LOWPREC_TRAINING_CACHE:
        mod = _LOWPREC_TRAINING_CACHE["mod"]
        if mod is not None or optional:
            return mod
    mod = _load_sibling("lowprec_training", "Orrery low-precision training", optional=optional)
    if not (hasattr(torch, "compiler") and torch.compiler.is_compiling()):
        _LOWPREC_TRAINING_CACHE["mod"] = mod
    return mod


try:
    from transformers.cache_utils import Cache
except Exception:  # pragma: no cover
    Cache = object  # type: ignore

# flash-linear-attention kernels are optional. A failed import is recorded here (kernel name -> "ExcType: message")
# instead of being swallowed, so a slow fallback on CUDA can name its cause (see _warn_fla_fallback_once).
_FLA_IMPORT_ERRORS: dict[str, str] = {}

try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _FLA_CHUNK_GDN
except Exception as _fla_exc:  # pragma: no cover
    _FLA_CHUNK_GDN = None
    _FLA_IMPORT_ERRORS["chunk_gated_delta_rule"] = f"{type(_fla_exc).__name__}: {_fla_exc}"

try:
    from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule as _FLA_RECURRENT_GDN
except Exception as _fla_exc:  # pragma: no cover
    _FLA_RECURRENT_GDN = None
    _FLA_IMPORT_ERRORS["fused_recurrent_gated_delta_rule"] = f"{type(_fla_exc).__name__}: {_fla_exc}"

try:
    from fla.modules import FusedLinearCrossEntropyLoss as _FLA_FLCE
except Exception as _fla_exc:  # pragma: no cover
    _FLA_FLCE = None
    _FLA_IMPORT_ERRORS["FusedLinearCrossEntropyLoss"] = f"{type(_fla_exc).__name__}: {_fla_exc}"


_HAS_F_RMS_NORM = hasattr(F, "rms_norm")


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        if _HAS_F_RMS_NORM:
            # Fused fp32 kernel with the same rounding points as the eager fallback below (fp32 normalise -> cast back
            # to the input dtype -> multiply the weight). Measured 2-2.5x faster on gfx1200, within 1 bf16 ulp.
            return F.rms_norm(xf, (xf.shape[-1],), None, self.eps).to(orig_dtype) * self.weight
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv_rms).to(orig_dtype) * self.weight


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_position_embeddings: int = 2048, theta: float = 10000.0):
        super().__init__()
        self.head_dim = head_dim
        self.theta = float(theta)
        self.default_max_pos = max_position_embeddings
        # Keep caches as plain attributes (not non-persistent buffers) so transformers 5.x
        # meta-device initialization / to_empty() never leaves uninitialized RoPE tables.
        self._cos_cache: torch.Tensor | None = None
        self._sin_cache: torch.Tensor | None = None
        self._cached_len: int = 0
        self._cached_device: torch.device | None = None
        # Inference-only pre-cast tables keyed by (dtype, device); _cos_cache/_sin_cache stay strictly FP32.
        self._typed_cache: dict[tuple[torch.dtype, torch.device], tuple[torch.Tensor, torch.Tensor, int]] = {}

    def set_theta(self, theta: float) -> None:
        """Update the RoPE base frequency (e.g. ABF context extension on resume) and invalidate cached tables."""
        val = float(theta)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"rope_theta must be finite and > 0, got {theta!r}")
        self.theta = val
        self._cos_cache = None
        self._sin_cache = None
        self._cached_len = 0
        self._cached_device = None
        self._typed_cache.clear()

    def _inv_freq(self, device: torch.device) -> torch.Tensor:
        return 1.0 / (
            self.theta ** (torch.arange(0, self.head_dim, 2, device=device, dtype=torch.float32) / self.head_dim)
        )

    def _build_cache(self, seq_len: int, device: torch.device):
        inv_freq = self._inv_freq(device)
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self._cos_cache = emb.cos()
        self._sin_cache = emb.sin()
        self._cached_len = seq_len
        self._cached_device = device
        self._typed_cache.clear()

    def _ensure_cache(self, need: int, device: torch.device):
        if (
            self._cos_cache is None
            or need > self._cached_len
            or self._cached_device != device
        ):
            target = max(need, self.default_max_pos)
            if self._cached_device == device and need > self._cached_len and self._cached_len > 0:
                target = max(target, self._cached_len * 2)
            self._build_cache(target, device=device)

    def forward(
        self,
        position_ids: torch.Tensor | None = None,
        dtype: torch.dtype = torch.float32,
        past_len: int | None = None,
        seq_len: int | None = None,
        device: torch.device | None = None,
        max_pos: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Keep RoPE cos/sin tables in at least FP32 (arXiv:2411.13476) so BF16/FP16 models never
        # truncate trigonometric tables prior to FP32 rotary multiply-add in `apply_rope`.
        out_dtype = torch.float32 if dtype in (torch.bfloat16, torch.float16) else dtype
        if position_ids is None:
            if past_len is None or seq_len is None:
                raise ValueError(
                    "RotaryEmbedding.forward requires either `position_ids` or both `past_len` and `seq_len`."
                )
            dev = device if device is not None else (self._cached_device or torch.device("cpu"))
            start = int(past_len)
            length = int(seq_len)
            need = max(1, start + length)
            self._ensure_cache(need, device=dev)
            if out_dtype == torch.float32:
                return (
                    self._cos_cache[start : start + length].unsqueeze(0),
                    self._sin_cache[start : start + length].unsqueeze(0),
                )
            if (
                not torch.is_grad_enabled()
                and not (hasattr(torch, "compiler") and torch.compiler.is_compiling())
            ):
                key = (out_dtype, dev)
                tc = self._typed_cache.get(key)
                if tc is None or tc[2] != self._cached_len:
                    c_cast = self._cos_cache.to(out_dtype)
                    s_cast = self._sin_cache.to(out_dtype)
                    self._typed_cache[key] = (c_cast, s_cast, self._cached_len)
                else:
                    c_cast, s_cast, _ = tc
                return c_cast[start : start + length].unsqueeze(0), s_cast[start : start + length].unsqueeze(0)
            cos = self._cos_cache[start : start + length].to(out_dtype).unsqueeze(0)
            sin = self._sin_cache[start : start + length].to(out_dtype).unsqueeze(0)
            return cos, sin

        if max_pos is None:
            # Caller-supplied positions with no known bound: compute the angles directly instead of
            # reading the largest position back from the device (a `.item()` sync) to size the table.
            # Same FP32 products as `_build_cache`, so the values are identical to the cached lookup.
            inv_freq = self._inv_freq(position_ids.device)
            freqs = position_ids.to(torch.float32).unsqueeze(-1) * inv_freq
            emb = torch.cat([freqs, freqs], dim=-1)
            if out_dtype == torch.float32:
                return emb.cos(), emb.sin()
            return emb.cos().to(out_dtype), emb.sin().to(out_dtype)
        need = max(1, int(max_pos) + 1)
        self._ensure_cache(need, device=position_ids.device)
        if out_dtype == torch.float32:
            return self._cos_cache[position_ids], self._sin_cache[position_ids]
        cos = self._cos_cache[position_ids].to(out_dtype)
        sin = self._sin_cache[position_ids].to(out_dtype)
        return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embeddings with FP32 multiply-add for BF16/FP16 inputs (arXiv:2411.13476)."""
    # x: [B, H, T, D], cos/sin: [B, T, D] -> [B, 1, T, D]
    orig_dtype = x.dtype
    compute_dtype = torch.float32 if orig_dtype in (torch.bfloat16, torch.float16) else orig_dtype
    xf = x if orig_dtype == compute_dtype else x.to(compute_dtype)
    c = (cos if cos.dtype == compute_dtype else cos.to(compute_dtype)).unsqueeze(1)
    s = (sin if sin.dtype == compute_dtype else sin.to(compute_dtype)).unsqueeze(1)
    half = xf.shape[-1] // 2
    x1, x2 = xf[..., :half], xf[..., half:]
    rotated = torch.cat((-x2, x1), dim=-1)
    out = xf * c + rotated * s
    return out if orig_dtype == compute_dtype else out.to(orig_dtype)


class OrreryCache(Cache):
    """Unified hybrid cache for Orrery.

    Holds:
      - GQA KV caches keyed by execution slot index
      - Gated DeltaNet recurrent matrix states `S` and causal Conv1d states by slot index
      - Engram rolling 2-token history and Engram causal Conv1d state
    """

    def __init__(self):
        # transformers 5.x requires layers=[] in Cache.__init__; fall back cleanly for 4.x
        try:
            super().__init__(layers=[])
        except TypeError:
            try:
                super().__init__()
            except Exception:
                pass
        # Per slot: exact-length (K, V). After the first decode step these are prefix views of the over-allocated
        # buffers in ``_kv_buf``, so appending a token writes in place instead of re-copying the whole history.
        self.kv_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._kv_buf: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.delta_state: dict[int, torch.Tensor] = {}
        self.conv_state: dict[int, torch.Tensor] = {}
        # GQA K/V short-conv history (config.kv_short_conv = k): per execution slot, the last k-1
        # PRE-conv K and V projection rows, each [B, k-1, num_kv_heads * head_dim] (zeros for masked rows).
        self.kvconv_state: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.engram_last_tokens: torch.Tensor | None = None
        self.engram_conv_state: torch.Tensor | None = None
        # config.smear_gate: the last PRE-smear embedding row [B, 1, hidden] (the next call's "previous token").
        self.smear_prev: torch.Tensor | None = None
        self.adaptive_kv_mask: dict[int, torch.Tensor] = {}
        self.delta_copy_keys: torch.Tensor | None = None
        self.delta_copy_ids: torch.Tensor | None = None
        self.delta_copy_mask: torch.Tensor | None = None
        self.v3_cont_keys: torch.Tensor | None = None
        self.kv_valid_mask: torch.Tensor | None = None
        self._kv_has_pad: bool = False
        self.cplm_k_sym: torch.Tensor | None = None
        self.cplm_k_ind: torch.Tensor | None = None
        self.cplm_ids: torch.Tensor | None = None
        self.cplm_mask: torch.Tensor | None = None
        self.cplm_doc_ids: torch.Tensor | None = None
        self.cplm_doc_pos: torch.Tensor | None = None
        self.cplm_last_start_idx: torch.Tensor | None = None
        self.cplm_any_valid: torch.Tensor | None = None
        self.cplm_bos_id: int | None = None
        self._cplm_buf: dict[str, torch.Tensor] = {}
        self._adaptive_packed: bool = False
        self._seen_tokens: int = 0
        # Number of block executions (prelude + trunk * recursions + coda) that filled this cache
        self._num_slots: int | None = None

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx in self.kv_cache:
            return int(self.kv_cache[layer_idx][0].shape[2])
        return self._seen_tokens

    def get_max_cache_shape(self) -> int | None:
        return None

    def get_max_length(self) -> int | None:
        return None

    def __len__(self) -> int:
        return max(len(self.kv_cache), len(self.delta_state))

    @property
    def is_croppable(self) -> bool:
        """True only when no recurrent DeltaNet/Conv/Engram or packed adaptive states are present."""
        return not (
            bool(self.delta_state)
            or bool(self.conv_state)
            or bool(self.kvconv_state)
            or self.engram_conv_state is not None
            or self.engram_last_tokens is not None
            or self.smear_prev is not None
            or self._adaptive_packed
        )

    @property
    def batch_size(self) -> int:
        """Batch dimension of cached tensors, or -1 if the cache has not been populated yet."""
        if self.kv_cache:
            return int(next(iter(self.kv_cache.values()))[0].shape[0])
        if self.delta_state:
            return int(next(iter(self.delta_state.values())).shape[0])
        if self.conv_state:
            return int(next(iter(self.conv_state.values())).shape[0])
        if self.kvconv_state:
            return int(next(iter(self.kvconv_state.values()))[0].shape[0])
        if self.engram_last_tokens is not None:
            return int(self.engram_last_tokens.shape[0])
        if self.engram_conv_state is not None:
            return int(self.engram_conv_state.shape[0])
        if self.smear_prev is not None:
            return int(self.smear_prev.shape[0])
        if self.delta_copy_keys is not None:
            return int(self.delta_copy_keys.shape[0])
        if self.cplm_k_sym is not None:
            return int(self.cplm_k_sym.shape[0])
        if self.kv_valid_mask is not None:
            return int(self.kv_valid_mask.shape[0])
        if self.adaptive_kv_mask:
            return int(next(iter(self.adaptive_kv_mask.values())).shape[0])
        return -1

    def reset(self) -> None:
        """Clear all cached KV, recurrent, conv, Engram, and Orrery-Delta states."""
        self.kv_cache.clear()
        self._kv_buf.clear()
        self.delta_state.clear()
        self.conv_state.clear()
        self.kvconv_state.clear()
        self.engram_last_tokens = None
        self.engram_conv_state = None
        self.smear_prev = None
        self.adaptive_kv_mask.clear()
        self.delta_copy_keys = None
        self.delta_copy_ids = None
        self.delta_copy_mask = None
        self.v3_cont_keys = None
        self.kv_valid_mask = None
        self._kv_has_pad = False
        self.cplm_k_sym = None
        self.cplm_k_ind = None
        self.cplm_ids = None
        self.cplm_mask = None
        self.cplm_doc_ids = None
        self.cplm_doc_pos = None
        self.cplm_last_start_idx = None
        self.cplm_any_valid = None
        self.cplm_bos_id = None
        self._cplm_buf.clear()
        self._adaptive_packed = False
        self._seen_tokens = 0
        self._num_slots = None

    @staticmethod
    def _is_prefix_view(view: torch.Tensor, buf: torch.Tensor) -> bool:
        """True when ``view`` is exactly ``buf[:, :, :view.shape[2]]`` (same storage, offset and strides)."""
        return (
            view.dim() == 4
            and buf.dim() == 4
            and view.untyped_storage().data_ptr() == buf.untyped_storage().data_ptr()
            and view.data_ptr() == buf.data_ptr()
            and view.stride() == buf.stride()
            and view.shape[0] == buf.shape[0]
            and view.shape[1] == buf.shape[1]
            and view.shape[3] == buf.shape[3]
            and view.shape[2] <= buf.shape[2]
        )

    def update_kv(
        self, slot_idx: int, key_states: torch.Tensor, value_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prev = self.kv_cache.get(slot_idx)
        if prev is None:
            self._kv_buf.pop(slot_idx, None)
            self.kv_cache[slot_idx] = (key_states, value_states)
            return key_states, value_states
        prev_k, prev_v = prev
        grad_tracked = torch.is_grad_enabled() and (key_states.requires_grad or value_states.requires_grad)
        in_place = (
            not grad_tracked
            and key_states.dim() == 4
            and value_states.dim() == 4
            and prev_k.dtype == key_states.dtype
            and prev_v.dtype == value_states.dtype
            and prev_k.device == key_states.device
            and prev_v.device == value_states.device
            and prev_k.shape[:2] == key_states.shape[:2]
            and prev_v.shape[:2] == value_states.shape[:2]
            and prev_k.shape[3] == key_states.shape[3]
            and prev_v.shape[3] == value_states.shape[3]
        )
        if not in_place:
            # Autograd-tracked states (an in-place write into a buffer would invalidate saved views) or a layout this
            # path does not own: plain concatenation, as before.
            self._kv_buf.pop(slot_idx, None)
            key_states = torch.cat([prev_k, key_states], dim=2)
            value_states = torch.cat([prev_v, value_states], dim=2)
            self.kv_cache[slot_idx] = (key_states, value_states)
            return key_states, value_states
        old_t = prev_k.shape[2]
        new_t = old_t + key_states.shape[2]
        bufs = self._kv_buf.get(slot_idx)
        if (
            bufs is None
            or bufs[0].shape[2] < new_t
            # buffers allocated under torch.inference_mode() cannot be written in place outside it
            or (bufs[0].is_inference() and not torch.is_inference_mode_enabled())
            or not self._is_prefix_view(prev_k, bufs[0])
            or not self._is_prefix_view(prev_v, bufs[1])
        ):
            # Geometric headroom (x1.5, at least 64 rows): total copy traffic over N decode steps is O(N), not O(N^2).
            # The price is up to ~50% extra KV memory per slot (and a 64-row floor for short sequences) versus the
            # exact-size torch.cat it replaced.
            cap = new_t + max(64, new_t // 2)
            kbuf = prev_k.new_empty(prev_k.shape[0], prev_k.shape[1], cap, prev_k.shape[3])
            vbuf = prev_v.new_empty(prev_v.shape[0], prev_v.shape[1], cap, prev_v.shape[3])
            kbuf[:, :, :old_t] = prev_k
            vbuf[:, :, :old_t] = prev_v
            bufs = (kbuf, vbuf)
            self._kv_buf[slot_idx] = bufs
        kbuf, vbuf = bufs
        kbuf[:, :, old_t:new_t] = key_states
        vbuf[:, :, old_t:new_t] = value_states
        key_states, value_states = kbuf[:, :, :new_t], vbuf[:, :, :new_t]
        self.kv_cache[slot_idx] = (key_states, value_states)
        return key_states, value_states

    @staticmethod
    def _is_prefix_view_1d_seq(view: torch.Tensor, buf: torch.Tensor) -> bool:
        """True when ``view`` is ``buf[:, :view.shape[1], ...]`` sharing storage, offset and strides."""
        return (
            view.dim() == buf.dim()
            and view.dim() in (2, 3)
            and view.untyped_storage().data_ptr() == buf.untyped_storage().data_ptr()
            and view.data_ptr() == buf.data_ptr()
            and view.stride() == buf.stride()
            and view.shape[0] == buf.shape[0]
            and (view.dim() == 2 or view.shape[2] == buf.shape[2])
            and view.shape[1] <= buf.shape[1]
        )

    def _append_cplm_buf(self, key: str, prev: torch.Tensor | None, cur: torch.Tensor) -> torch.Tensor:
        if prev is None:
            self._cplm_buf.pop(key, None)
            return cur
        grad_tracked = torch.is_grad_enabled() and (prev.requires_grad or cur.requires_grad)
        same_layout = (
            not grad_tracked
            and prev.dim() == cur.dim()
            and prev.dim() in (2, 3)
            and prev.dtype == cur.dtype
            and prev.device == cur.device
            and prev.shape[0] == cur.shape[0]
            and (prev.dim() == 2 or prev.shape[2] == cur.shape[2])
        )
        if not same_layout:
            self._cplm_buf.pop(key, None)
            return torch.cat([prev, cur], dim=1)
        old_t = int(prev.shape[1])
        new_t = old_t + int(cur.shape[1])
        buf = self._cplm_buf.get(key)
        if (
            buf is None
            or buf.shape[1] < new_t
            or (buf.is_inference() and not torch.is_inference_mode_enabled())
            or not self._is_prefix_view_1d_seq(prev, buf)
        ):
            cap = new_t + max(64, new_t // 2)
            shape = (prev.shape[0], cap) if prev.dim() == 2 else (prev.shape[0], cap, prev.shape[2])
            buf = prev.new_empty(shape)
            buf[:, :old_t] = prev
            self._cplm_buf[key] = buf
        buf[:, old_t:new_t] = cur
        return buf[:, :new_t]

    def crop(self, max_length: int):
        if max_length < 0:
            max_length = max(0, self._seen_tokens + max_length)
        if not self.is_croppable and max_length < self._seen_tokens:
            raise NotImplementedError(
                f"Cannot crop OrreryCache from {self._seen_tokens} to {max_length}: "
                "Gated DeltaNet / Conv1d / Engram recurrent states cannot be truncated "
                "without rollback or recomputing from the prefix."
            )
        self._seen_tokens = min(self._seen_tokens, max_length)
        for k, (ks, vs) in list(self.kv_cache.items()):
            self.kv_cache[k] = (ks[:, :, :max_length, :], vs[:, :, :max_length, :])
        for k, m in list(self.adaptive_kv_mask.items()):
            self.adaptive_kv_mask[k] = m[:, :max_length]
        if self.delta_copy_keys is not None:
            self.delta_copy_keys = self.delta_copy_keys[:, :max_length, :]
        if self.delta_copy_ids is not None:
            self.delta_copy_ids = self.delta_copy_ids[:, :max_length]
        if self.delta_copy_mask is not None:
            self.delta_copy_mask = self.delta_copy_mask[:, :max_length]
        if self.v3_cont_keys is not None:
            self.v3_cont_keys = self.v3_cont_keys[:, :max_length, :]
        if self.kv_valid_mask is not None:
            self.kv_valid_mask = self.kv_valid_mask[:, :max_length]
            self._kv_has_pad = bool((~self.kv_valid_mask).any().item()) if self._kv_has_pad else False
        if self.cplm_k_sym is not None:
            self.cplm_k_sym = self.cplm_k_sym[:, :max_length, :]
        if self.cplm_k_ind is not None:
            self.cplm_k_ind = self.cplm_k_ind[:, :max_length, :]
        if self.cplm_ids is not None:
            self.cplm_ids = self.cplm_ids[:, :max_length]
        if self.cplm_mask is not None:
            self.cplm_mask = self.cplm_mask[:, :max_length]
        if self.cplm_doc_ids is not None:
            self.cplm_doc_ids = self.cplm_doc_ids[:, :max_length]
        if self.cplm_doc_pos is not None:
            self.cplm_doc_pos = self.cplm_doc_pos[:, :max_length]
        self.cplm_last_start_idx = None
        self.cplm_any_valid = None
        if self._seen_tokens == 0:
            self._num_slots = None
            self._cplm_buf.clear()

    def batch_repeat_interleave(self, repeats: int):
        self._kv_buf.clear()  # the repeated tensors are fresh; the old over-allocated buffers must not outlive them
        self._cplm_buf.clear()
        for k, (ks, vs) in list(self.kv_cache.items()):
            self.kv_cache[k] = (
                ks.repeat_interleave(repeats, dim=0),
                vs.repeat_interleave(repeats, dim=0),
            )
        for k, s in list(self.delta_state.items()):
            self.delta_state[k] = s.repeat_interleave(repeats, dim=0)
        for k, c in list(self.conv_state.items()):
            self.conv_state[k] = c.repeat_interleave(repeats, dim=0)
        for k, (kc, vc) in list(self.kvconv_state.items()):
            self.kvconv_state[k] = (kc.repeat_interleave(repeats, dim=0), vc.repeat_interleave(repeats, dim=0))
        if self.engram_last_tokens is not None:
            self.engram_last_tokens = self.engram_last_tokens.repeat_interleave(repeats, dim=0)
        if self.engram_conv_state is not None:
            self.engram_conv_state = self.engram_conv_state.repeat_interleave(repeats, dim=0)
        if self.smear_prev is not None:
            self.smear_prev = self.smear_prev.repeat_interleave(repeats, dim=0)
        for k, m in list(self.adaptive_kv_mask.items()):
            self.adaptive_kv_mask[k] = m.repeat_interleave(repeats, dim=0)
        if self.delta_copy_keys is not None:
            self.delta_copy_keys = self.delta_copy_keys.repeat_interleave(repeats, dim=0)
        if self.delta_copy_ids is not None:
            self.delta_copy_ids = self.delta_copy_ids.repeat_interleave(repeats, dim=0)
        if self.delta_copy_mask is not None:
            self.delta_copy_mask = self.delta_copy_mask.repeat_interleave(repeats, dim=0)
        if self.v3_cont_keys is not None:
            self.v3_cont_keys = self.v3_cont_keys.repeat_interleave(repeats, dim=0)
        if self.kv_valid_mask is not None:
            self.kv_valid_mask = self.kv_valid_mask.repeat_interleave(repeats, dim=0)
        if self.cplm_k_sym is not None:
            self.cplm_k_sym = self.cplm_k_sym.repeat_interleave(repeats, dim=0)
        if self.cplm_k_ind is not None:
            self.cplm_k_ind = self.cplm_k_ind.repeat_interleave(repeats, dim=0)
        if self.cplm_ids is not None:
            self.cplm_ids = self.cplm_ids.repeat_interleave(repeats, dim=0)
        if self.cplm_mask is not None:
            self.cplm_mask = self.cplm_mask.repeat_interleave(repeats, dim=0)
        if self.cplm_doc_ids is not None:
            self.cplm_doc_ids = self.cplm_doc_ids.repeat_interleave(repeats, dim=0)
        if self.cplm_doc_pos is not None:
            self.cplm_doc_pos = self.cplm_doc_pos.repeat_interleave(repeats, dim=0)
        if self.cplm_last_start_idx is not None:
            self.cplm_last_start_idx = self.cplm_last_start_idx.repeat_interleave(repeats, dim=0)
        if self.cplm_any_valid is not None:
            self.cplm_any_valid = self.cplm_any_valid.repeat_interleave(repeats, dim=0)

    def batch_select_indices(self, indices: torch.Tensor):
        self._kv_buf.clear()
        self._cplm_buf.clear()
        for k, (ks, vs) in list(self.kv_cache.items()):
            idx = indices.to(device=ks.device)
            self.kv_cache[k] = (ks[idx], vs[idx])
        for k, s in list(self.delta_state.items()):
            self.delta_state[k] = s[indices.to(device=s.device)]
        for k, c in list(self.conv_state.items()):
            self.conv_state[k] = c[indices.to(device=c.device)]
        for k, (kc, vc) in list(self.kvconv_state.items()):
            idx = indices.to(device=kc.device)
            self.kvconv_state[k] = (kc[idx], vc[idx])
        if self.engram_last_tokens is not None:
            self.engram_last_tokens = self.engram_last_tokens[
                indices.to(device=self.engram_last_tokens.device)
            ]
        if self.engram_conv_state is not None:
            self.engram_conv_state = self.engram_conv_state[
                indices.to(device=self.engram_conv_state.device)
            ]
        if self.smear_prev is not None:
            self.smear_prev = self.smear_prev[indices.to(device=self.smear_prev.device)]
        for k, m in list(self.adaptive_kv_mask.items()):
            self.adaptive_kv_mask[k] = m[indices.to(device=m.device)]
        if self.delta_copy_keys is not None:
            self.delta_copy_keys = self.delta_copy_keys[indices.to(device=self.delta_copy_keys.device)]
        if self.delta_copy_ids is not None:
            self.delta_copy_ids = self.delta_copy_ids[indices.to(device=self.delta_copy_ids.device)]
        if self.delta_copy_mask is not None:
            self.delta_copy_mask = self.delta_copy_mask[indices.to(device=self.delta_copy_mask.device)]
        if self.v3_cont_keys is not None:
            self.v3_cont_keys = self.v3_cont_keys[indices.to(device=self.v3_cont_keys.device)]
        if self.kv_valid_mask is not None:
            self.kv_valid_mask = self.kv_valid_mask[indices.to(device=self.kv_valid_mask.device)]
        if self.cplm_k_sym is not None:
            self.cplm_k_sym = self.cplm_k_sym[indices.to(device=self.cplm_k_sym.device)]
        if self.cplm_k_ind is not None:
            self.cplm_k_ind = self.cplm_k_ind[indices.to(device=self.cplm_k_ind.device)]
        if self.cplm_ids is not None:
            self.cplm_ids = self.cplm_ids[indices.to(device=self.cplm_ids.device)]
        if self.cplm_mask is not None:
            self.cplm_mask = self.cplm_mask[indices.to(device=self.cplm_mask.device)]
        if self.cplm_doc_ids is not None:
            self.cplm_doc_ids = self.cplm_doc_ids[indices.to(device=self.cplm_doc_ids.device)]
        if self.cplm_doc_pos is not None:
            self.cplm_doc_pos = self.cplm_doc_pos[indices.to(device=self.cplm_doc_pos.device)]
        if self.cplm_last_start_idx is not None:
            self.cplm_last_start_idx = self.cplm_last_start_idx[indices.to(device=self.cplm_last_start_idx.device)]
        if self.cplm_any_valid is not None:
            self.cplm_any_valid = self.cplm_any_valid[indices.to(device=self.cplm_any_valid.device)]

    def reorder_cache(self, beam_idx: torch.LongTensor):
        """Reorder every cached KV, DeltaNet, Conv1d, and Engram state for beam search."""
        self.batch_select_indices(beam_idx)


class CausalDepthwiseConv1d(nn.Module):
    """Depthwise causal Conv1d with exact incremental state support."""

    def __init__(self, channels: int, kernel_size: int = 4):
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            groups=channels,
            bias=True,
        )

    def forward(
        self,
        x: torch.Tensor,
        conv_state: torch.Tensor | None = None,
        doc_positions: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # x: [B, T, C]
        bsz, seq_len, channels = x.shape
        xt = x.transpose(1, 2)  # [B, C, T]
        pad_len = self.kernel_size - 1
        if pad_len == 0:
            return self.conv(xt).transpose(1, 2), xt.new_empty(bsz, channels, 0)

        if conv_state is None:
            prefix = torch.zeros(bsz, channels, pad_len, device=x.device, dtype=x.dtype)
        else:
            prefix = conv_state.to(device=x.device, dtype=x.dtype)

        full = torch.cat([prefix, xt], dim=-1)  # [B, C, T + K - 1]
        new_state = full[:, :, -pad_len:].detach()
        if doc_positions is None:
            out = self.conv(full)  # [B, C, T]
            return out.transpose(1, 2), new_state

        # Intra-document isolation (`intra_doc_mask=True`): zero every tap `lag` that crosses `<|file_sep|>`
        # (`doc_positions < lag`), matching standalone per-document zero-padded causal convolution bit-for-bit.
        dp = doc_positions.to(device=x.device)
        w = self.conv.weight  # [C, 1, K]
        acc = full[:, :, pad_len : pad_len + seq_len] * w[:, 0, self.kernel_size - 1].view(1, channels, 1)
        for lag in range(1, self.kernel_size):
            tap = full[:, :, pad_len - lag : pad_len - lag + seq_len]
            keep = (dp >= lag).to(dtype=tap.dtype).unsqueeze(1)  # [B, 1, T]
            acc = acc + (tap * keep) * w[:, 0, self.kernel_size - 1 - lag].view(1, channels, 1)
        if self.conv.bias is not None:
            acc = acc + self.conv.bias.view(1, channels, 1)
        return acc.transpose(1, 2), new_state


class _ZeroInitLinear(nn.Linear):
    """Linear whose weight and bias start at exactly zero and that draws no random numbers, so adding it
    never shifts the RNG stream of the surrounding model (same seed -> same shared weights)."""

    _orrery_zero_init = True

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)


class KVShortConv(nn.Module):
    """Depthwise causal 1-D conv (kernel k, no bias) over the sequence, separately for K and V projections.

    Weights are [C, 1, k] (tap k-1 is the current token) and initialised to the identity, so a freshly
    built layer is function-preserving. The caller passes the last k-1 pre-conv rows of the previous call
    (or None for zeros) and receives the new tail, which makes step-by-step decoding equal the full forward.
    """

    def __init__(self, channels: int, kernel_size: int):
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.k_weight = nn.Parameter(torch.zeros(channels, 1, kernel_size))
        self.v_weight = nn.Parameter(torch.zeros(channels, 1, kernel_size))
        self.reset_identity()

    def reset_identity(self) -> None:
        with torch.no_grad():
            for w in (self.k_weight, self.v_weight):
                w.zero_()
                w[:, 0, -1] = 1.0

    def _conv(
        self, x: torch.Tensor, weight: torch.Tensor, prefix: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # x: [B, T, C] -> out [B, T, C], tail [B, k-1, C] (pre-conv rows)
        pad = self.kernel_size - 1
        if prefix is None:
            full = F.pad(x, (0, 0, pad, 0))  # zero history without a separate prefix tensor
        else:
            full = torch.cat([prefix.to(device=x.device, dtype=x.dtype), x], dim=1)
        out = F.conv1d(full.transpose(1, 2), weight.to(dtype=x.dtype), groups=self.channels)
        # Contiguous [B, T, C]: a transposed view would hand SDPA K/V with stride(-1) != 1, which every fused
        # kernel refuses (silent fallback to the math kernel).
        return out.transpose(1, 2).contiguous(), full[:, -pad:, :].detach()

    def forward(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        k_out, k_tail = self._conv(k, self.k_weight, None if state is None else state[0])
        v_out, v_tail = self._conv(v, self.v_weight, None if state is None else state[1])
        return k_out, v_out, (k_tail, v_tail)


_LOGGER = logging.getLogger("orrery.modeling_orrery")
# K1 RTX 5070 Ti benchmark (s135m + 1B, T=2048..16384): fla 0.6.0 outperformed orrery_fused across all points;
# ROCm/HIP still routes to orrery_fused (fused_deltanet_hip), and explicit set_deltanet_backend('orrery_fused') stays available.
_AUTO_CUDA_DELTANET_PREFERENCE = "fla"
_LOGGED_AUTO_BACKENDS: set[tuple[str, str]] = set()


_WARNED_FLA_FALLBACKS: set[str] = set()


def _warn_fla_fallback_once(feature: str, kernels: tuple[str, ...]) -> None:
    """One WARNING per ``feature`` naming why the fla kernels in ``kernels`` are unavailable (CUDA fallbacks only)."""
    if feature in _WARNED_FLA_FALLBACKS:
        return
    _WARNED_FLA_FALLBACKS.add(feature)
    reasons = "; ".join(f"{k}: {_FLA_IMPORT_ERRORS.get(k, 'not imported')}" for k in kernels)
    _LOGGER.warning(
        "%s is running on its slow fallback path because flash-linear-attention could not be used (%s). "
        "Throughput will be below the calibrated figure; call require_fla() to fail fast instead.",
        feature,
        reasons,
    )


def require_fla() -> None:
    """Raise RuntimeError unless every fla kernel this module can use imported (fail-fast for paid CUDA runs)."""
    available = {
        "chunk_gated_delta_rule": _FLA_CHUNK_GDN,
        "fused_recurrent_gated_delta_rule": _FLA_RECURRENT_GDN,
        "FusedLinearCrossEntropyLoss": _FLA_FLCE,
    }
    missing = [name for name, fn in available.items() if fn is None]
    if missing:
        detail = "; ".join(f"{n}: {_FLA_IMPORT_ERRORS.get(n, 'not imported')}" for n in missing)
        raise RuntimeError(f"flash-linear-attention kernels unavailable ({detail})")


def _log_auto_deltanet_backend_once(device: torch.device, resolved_name: str) -> None:
    key = (str(device), str(resolved_name))
    if key not in _LOGGED_AUTO_BACKENDS:
        _LOGGED_AUTO_BACKENDS.add(key)
        _LOGGER.info("GatedDeltaNet backend 'auto' on %s resolved to %r", device, resolved_name)
        if device.type == "cuda" and str(resolved_name).startswith("eager") and _FLA_CHUNK_GDN is None:
            _warn_fla_fallback_once(
                "GatedDeltaNet", ("chunk_gated_delta_rule", "fused_recurrent_gated_delta_rule")
            )


DELTANET_BACKENDS = ("auto", "orrery_fused", "fla", "eager")

# Forward calls per resolved GatedDeltaNet backend ("orrery_fused", "fla", "fla_recurrent", "eager"). Plain Python
# counters: no tensor reads, so no host sync.
# - Eager forwards increment _RESOLVED_DELTANET_BACKENDS (one per call).
# - Under torch.compile that dict must NOT be touched: dynamo guards on a dict it reads or mutates, and a counter
#   that changes every call recompiles every call (hitting recompile_limit). Instead the traced body does a
#   write-only setattr on _CompiledBackendMarks (an opaque object: no guard, no graph break, no recompile). That
#   records "layer <uid> resolved to <backend> in some compilation" once, however many steps run. The snapshot adds
#   one count per marked layer, so compiled layers show up as 1 each (not per step).
_RESOLVED_DELTANET_BACKENDS: dict[str, int] = {}


class _CompiledBackendMarks:
    """Write-only (from traced code) record of (layer uid, resolved backend) pairs seen while compiling."""


_COMPILED_BACKEND_MARKS = _CompiledBackendMarks()
_DELTANET_LAYER_UIDS = itertools.count()


def resolved_deltanet_backends() -> dict[str, int]:
    """Counts per resolved backend since the last reset: eager calls per call, compiled layers once per layer."""
    out = dict(_RESOLVED_DELTANET_BACKENDS)
    for attr in vars(_COMPILED_BACKEND_MARKS):
        key = attr.rsplit("|", 1)[1]
        out[key] = out.get(key, 0) + 1
    return out


def reset_resolved_deltanet_backends() -> None:
    _RESOLVED_DELTANET_BACKENDS.clear()
    vars(_COMPILED_BACKEND_MARKS).clear()


def set_deltanet_backend(model: nn.Module, name: str) -> int:
    """Select the chunkwise GatedDeltaNet backend on every ``GatedDeltaNetAttention`` under ``model``."""
    if name not in DELTANET_BACKENDS:
        raise ValueError(f"Unknown deltanet backend {name!r}; expected one of {DELTANET_BACKENDS}")
    count = 0
    for module in model.modules():
        if isinstance(module, GatedDeltaNetAttention):
            module.deltanet_backend = name
            count += 1
    return count


class GatedDeltaNetAttention(nn.Module):
    """Exact Gated DeltaNet with chunkwise WY parallel training & O(1) recurrent decode.

    Recurrence per head:
        S_t = alpha_t * S_{t-1} + beta_t * k_t * (v_t - alpha_t * S_{t-1}^T k_t)^T
        o_t = S_t^T q_t

    In chunkwise WY form over chunk length C:
        gamma_i = prod_{m=0}^i alpha_m
        M_{i,j} = beta_i * (gamma_i / gamma_j) * (k_i^T k_j)  for i > j, else 0
        W = (I + M)^{-1} (diag(beta * gamma) K)
        U_0 = (I + M)^{-1} (diag(beta) V)
        U = U_0 - W S_init
        O = (diag(gamma) Q) S_init + tril((Q K^T) * (gamma_i / gamma_j)) U
        S_next = gamma_{C-1} S_init + (diag(gamma_{C-1} / gamma) K)^T U
    """

    deltanet_backend: str = "auto"  # runtime-only, see set_deltanet_backend

    def __init__(self, config: OrreryConfig):
        super().__init__()
        self._layer_uid = next(_DELTANET_LAYER_UIDS)
        self.hidden_size = config.hidden_size
        self.num_heads = config.deltanet_heads
        self.head_dim = config.deltanet_head_dim
        self.inner_dim = self.num_heads * self.head_dim
        self.chunk_size = config.deltanet_chunk_size
        self._config_name_or_path = getattr(config, "_name_or_path", None)
        # OrreryConfig always carries the attribute (default 'mamba2'), so the 'logsigmoid' fallback only serves a
        # duck-typed config object. An old checkpoint whose config.json omits the key therefore builds the mamba2
        # layout; OrreryForCausalLM.from_pretrained refuses that mismatch (see _refuse_deltanet_decay_mismatch).
        self.decay_mode = str(getattr(config, "deltanet_decay_mode", "logsigmoid"))

        self.qkv_proj = nn.Linear(self.hidden_size, 3 * self.inner_dim, bias=False)
        self.qkv_proj.weight._muon_split_dim0 = 3
        self.short_conv = CausalDepthwiseConv1d(3 * self.inner_dim, kernel_size=config.deltanet_conv_kernel)
        if self.decay_mode == "mamba2":
            # Canonical Mamba-2 / Gated DeltaNet multi-scale log-decay:
            # g = -exp(A_log) * softplus(alpha_proj(x) + dt_bias)
            self.alpha_proj = nn.Linear(self.hidden_size, self.num_heads, bias=False)
            self.beta_proj = nn.Linear(self.hidden_size, self.num_heads, bias=True)
            self.A_log = nn.Parameter(torch.zeros(self.num_heads, dtype=torch.float32))
            self.dt_bias = nn.Parameter(torch.zeros(self.num_heads, dtype=torch.float32))
            self.A_log._no_weight_decay = True
            self.dt_bias._no_weight_decay = True
        else:
            self.alpha_proj = nn.Linear(self.hidden_size, self.num_heads, bias=True)
            self.beta_proj = nn.Linear(self.hidden_size, self.num_heads, bias=True)
            self.A_log = None
            self.dt_bias = None
        self.g_proj = nn.Linear(self.hidden_size, self.inner_dim, bias=False)
        self.head_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.o_proj = nn.Linear(self.inner_dim, self.hidden_size, bias=False)
        self.o_proj._orrery_residual_out = True
        _cached_fused_deltanet(self._config_name_or_path, optional=True)

        self._reset_decay_parameters()

    @property
    def _fused_deltanet_mod(self):
        """The fused DeltaNet module (or None), read from the module-level cache, never held in instance state.

        The cache is process-global and keyed by ``_name_or_path``: the setter therefore affects every layer and
        model sharing that key, not just this instance. Nothing in the repo assigns it."""
        return _cached_fused_deltanet(getattr(self, "_config_name_or_path", None), optional=True)

    @_fused_deltanet_mod.setter
    def _fused_deltanet_mod(self, value) -> None:
        _FUSED_DELTANET_CACHE[getattr(self, "_config_name_or_path", None)] = value

    def _reset_decay_parameters(self):
        """Initialize decay and write-gate parameters cleanly (safe across post_init & meta device)."""
        if self.decay_mode == "mamba2":
            if self.A_log is not None and self.A_log.device.type != "meta":
                with torch.no_grad():
                    if self.num_heads == 1:
                        u = torch.tensor([0.5], dtype=torch.float32, device=self.A_log.device)
                    else:
                        u = torch.linspace(0.0, 1.0, self.num_heads, dtype=torch.float32, device=self.A_log.device)
                    # Stratified geometric multi-scale coverage across heads:
                    # A in [0.5, 16.0], dt in [0.001, 0.1] -> initial half-lives span ~0.4 to ~1,386 tokens.
                    a_init = 0.5 * (32.0 ** u)
                    dt_init = 0.001 * (100.0 ** u)
                    inv_dt = dt_init + torch.log(-torch.expm1(-dt_init))
                    self.A_log.copy_(torch.log(a_init).to(dtype=self.A_log.dtype))
                    self.dt_bias.copy_(inv_dt.to(dtype=self.dt_bias.dtype))
            if self.beta_proj.bias is not None and self.beta_proj.bias.device.type != "meta":
                nn.init.zeros_(self.beta_proj.bias)
        else:
            # Legacy uniform logsigmoid retention (~0.90) and beta (~0.27)
            if self.alpha_proj.bias is not None and self.alpha_proj.bias.device.type != "meta":
                nn.init.constant_(self.alpha_proj.bias, 2.2)
            if self.beta_proj.bias is not None and self.beta_proj.bias.device.type != "meta":
                nn.init.constant_(self.beta_proj.bias, -1.0)

    def check_deltanet_index_bounds(self, batch_size: int, seq_len: int) -> dict[str, int | bool | str]:
        """Preflight DeltaNet state-tensor indexing bounds using `compute_state_index_stats`."""
        b = int(batch_size)
        t = int(seq_len)
        if b <= 0 or t <= 0:
            raise ValueError(f"DeltaNet index preflight requires batch_size > 0 and seq_len > 0, got {(b, t)}")
        c = int(getattr(self, "chunk_size", 64))
        n_chunks = (t + c - 1) // c
        fdn = self._fused_deltanet_mod
        if fdn is not None and hasattr(fdn, "compute_state_index_stats"):
            stats = fdn.compute_state_index_stats(b, self.num_heads, n_chunks, c, self.head_dim)
        else:
            max_s = b * self.num_heads * n_chunks * self.head_dim * self.head_dim
            max_cd = b * self.num_heads * n_chunks * c * self.head_dim
            i32 = (1 << 31) - 1
            stats = {
                "max_s_all_elems": max_s,
                "max_cd_elems": max_cd,
                "int32_max": i32,
                "exceeds_int32": bool(max_s > i32 or max_cd > i32),
                "index_dtype": "int64",
            }
        if stats["exceeds_int32"] and stats.get("index_dtype") != "int64":
            raise OverflowError(f"DeltaNet state tensor exceeds int32 indexing without int64 support: {stats}")
        return stats

    @staticmethod
    def _get_chunk_masks(C: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Pure functional creation (constant-folded by torch.compile, safe under activation checkpointing)
        with torch.no_grad():
            tril_mask = torch.ones(C, C, device=device, dtype=torch.bool).tril(diagonal=0)
            strict_tril = torch.ones(C, C, device=device, dtype=torch.bool).tril(diagonal=-1)
            eye = torch.eye(C, device=device, dtype=torch.float32)
        return tril_mask, strict_tril, eye

    def _step_recurrent(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        state: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # q, k, v: [B, H, T, D]; alpha, beta: [B, H, T]
        bsz, heads, seq_len, dim = q.shape
        if state is None:
            S = torch.zeros(bsz, heads, dim, dim, device=q.device, dtype=torch.float32)
        else:
            S = state.float()

        qf, kf, vf = q.float(), k.float(), v.float()
        af, bf = alpha.float(), beta.float()
        outs = []
        for t in range(seq_len):
            qt = qf[:, :, t, :]  # [B, H, D]
            kt = kf[:, :, t, :]
            vt = vf[:, :, t, :]
            at = af[:, :, t].unsqueeze(-1).unsqueeze(-1)  # [B, H, 1, 1]
            bt = bf[:, :, t].unsqueeze(-1)  # [B, H, 1]

            S_decayed = at * S
            pred = torch.einsum("bhdk,bhd->bhk", S_decayed, kt)  # S_decayed^T k_t
            ut = bt * (vt - pred)  # [B, H, D]
            S = S_decayed + torch.einsum("bhd,bhk->bhdk", kt, ut)
            ot = torch.einsum("bhdk,bhd->bhk", S, qt)
            outs.append(ot)

        out = torch.stack(outs, dim=2).to(q.dtype)
        return out, S

    def _chunkwise_parallel(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        log_alpha: torch.Tensor,
        beta: torch.Tensor,
        state: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # q, k, v: [B, H, T, D]; log_alpha (<= 0), beta: [B, H, T]
        bsz, heads, seq_len, dim = q.shape
        C = self.chunk_size
        pad = (C - (seq_len % C)) % C

        # Use native BF16 Tensor Cores on CUDA for heavy C x D matmuls when input is BF16;
        # keep exact FP32 when input is FP32 (for strict numerical parity tests).
        use_bf16_mm = q.device.type == "cuda" and q.dtype == torch.bfloat16
        mm_dtype = torch.bfloat16 if use_bf16_mm else torch.float32

        qm, km, vm = q.to(mm_dtype), k.to(mm_dtype), v.to(mm_dtype)
        laf = log_alpha.float().clamp(min=-1.0e4, max=0.0)
        bf = beta.float()

        if pad > 0:
            qm = F.pad(qm, (0, 0, 0, pad))
            km = F.pad(km, (0, 0, 0, pad))
            vm = F.pad(vm, (0, 0, 0, pad))
            laf = F.pad(laf, (0, pad), value=0.0)
            bf = F.pad(bf, (0, pad), value=0.0)

        num_chunks = (seq_len + pad) // C
        qc = qm.view(bsz, heads, num_chunks, C, dim)
        kc = km.view(bsz, heads, num_chunks, C, dim)
        vc = vm.view(bsz, heads, num_chunks, C, dim)
        log_a = laf.view(bsz, heads, num_chunks, C)
        bc = bf.view(bsz, heads, num_chunks, C)

        # Cumulative log-decay inside each chunk in FP32: log_gamma <= 0, so exp(diff) <= 1 on lower triangle
        log_gamma = torch.cumsum(log_a, dim=-1)  # [B, H, N, C]
        gamma = torch.exp(log_gamma)  # [B, H, N, C]

        tril_mask, strict_tril, eye = self._get_chunk_masks(C, q.device)
        diff = log_gamma.unsqueeze(-1) - log_gamma.unsqueeze(-2)
        decay_tril = torch.exp(diff.masked_fill(~tril_mask, -1e9)) * tril_mask
        decay_strict = torch.exp(diff.masked_fill(~strict_tril, -1e9)) * strict_tril

        # Build strictly lower-triangular M across ALL chunks in parallel in FP32
        kc_f = kc.float()
        kk = torch.matmul(kc_f, kc_f.transpose(-1, -2))
        M = (bc.unsqueeze(-1) * decay_strict) * kk

        # Solve (I + M) [W | U0] = [diag(beta * gamma) K | diag(beta) V] by forward substitution in FP32.
        # (I + M) is unit lower-triangular, so the solve is backward-stable for any key correlation;
        # the former explicit inverse (I - M)(I + M^2)(I + M^4)... lost all precision at chunk 64 once
        # keys were correlated (the powers of M grow before they vanish and cancel catastrophically).
        rhs_w = (bc * gamma).unsqueeze(-1) * kc.float()
        rhs_u = bc.unsqueeze(-1) * vc.float()
        solved = torch.linalg.solve_triangular(
            eye + M, torch.cat([rhs_w, rhs_u], dim=-1), upper=False, unitriangular=True
        )
        W = solved[..., :dim].to(mm_dtype)
        U0 = solved[..., dim:].to(mm_dtype)

        # Precompute intra-chunk attention weights & state-update key weights across all chunks
        qk_decay = (torch.matmul(qc, kc.transpose(-1, -2)) * decay_tril.to(mm_dtype))
        q_gamma = qc * gamma.to(mm_dtype).unsqueeze(-1)
        log_gamma_end = log_gamma[..., -1:]
        gamma_end = torch.exp(log_gamma_end).unsqueeze(-1)  # FP32 [B, H, N, 1, 1]
        k_end_scale = (torch.exp((log_gamma_end - log_gamma).clamp(max=0.0)).to(mm_dtype).unsqueeze(-1) * kc)

        if state is None:
            S = torch.zeros(bsz, heads, dim, dim, device=q.device, dtype=torch.float32)
        else:
            S = state.float()

        out_chunks = []
        for c in range(num_chunks):
            S_mm = S.to(mm_dtype)
            U = U0[:, :, c] - torch.matmul(W[:, :, c], S_mm)
            O_c = torch.matmul(q_gamma[:, :, c], S_mm) + torch.matmul(qk_decay[:, :, c], U)
            out_chunks.append(O_c)
            S = gamma_end[:, :, c] * S + torch.matmul(k_end_scale[:, :, c].transpose(-1, -2), U).float()

        out = torch.cat(out_chunks, dim=2)[:, :, :seq_len, :].to(q.dtype)
        return out, S

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        cache: OrreryCache | None = None,
        slot_idx: int = 0,
        use_cache: bool = False,
        force_recurrent: bool = False,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        self.check_deltanet_index_bounds(bsz, seq_len)

        qkv = self.qkv_proj(hidden_states)
        if attention_mask is not None:
            m_bt = attention_mask.to(dtype=qkv.dtype).unsqueeze(-1)  # [B, T, 1]
            qkv = qkv * m_bt
        else:
            m_bt = None

        prev_conv = cache.conv_state.get(slot_idx) if cache is not None else None
        qkv, new_conv = self.short_conv(qkv, conv_state=prev_conv)
        if attention_mask is not None and prev_conv is not None and seq_len == 1:
            new_conv = torch.where(
                attention_mask[:, :1].bool().unsqueeze(-1),
                new_conv,
                prev_conv.to(device=new_conv.device, dtype=new_conv.dtype),
            )
        qkv = F.silu(qkv)
        if m_bt is not None:
            qkv = qkv * m_bt
        q, k, v = qkv.chunk(3, dim=-1)

        prev_state = cache.delta_state.get(slot_idx) if cache is not None else None
        deltanet_backend = getattr(self, "deltanet_backend", "auto")
        if deltanet_backend not in DELTANET_BACKENDS:
            raise ValueError(
                f"Unknown deltanet backend {deltanet_backend!r}; expected one of {DELTANET_BACKENDS}"
            )

        is_cuda = hidden_states.device.type == "cuda"
        is_hip = getattr(torch.version, "hip", None) is not None
        can_orrery_fused = (
            is_cuda
            and not force_recurrent
            and seq_len > 1
            and self.chunk_size in (16, 32, 64)
            and self.head_dim in (16, 32, 64, 128)
        )
        fd_mod = self._fused_deltanet_mod
        use_orrery_fused = False
        if deltanet_backend == "orrery_fused" and is_cuda and not force_recurrent and seq_len > 1:
            if fd_mod is None:
                fd_mod = _cached_fused_deltanet(getattr(self, "_config_name_or_path", None), optional=False)
            if not (hasattr(torch, "compiler") and torch.compiler.is_compiling()):
                fd_mod.require_accelerated_backend(hidden_states.device)
            if not can_orrery_fused:
                raise RuntimeError(
                    f"Explicit deltanet_backend='orrery_fused' requires chunk_size in (16, 32, 64) "
                    f"and head_dim in (16, 32, 64, 128), got chunk_size={self.chunk_size}, head_dim={self.head_dim}."
                )
            use_orrery_fused = True
        elif deltanet_backend == "auto" and can_orrery_fused:
            fused_ready = fd_mod is not None and fd_mod.fused_deltanet_available(hidden_states.device)
            fla_ready = _FLA_CHUNK_GDN is not None and self.head_dim >= 16 and not is_hip
            # fla 0.6.0 uses TF32 tl.dot on FP32 tensors (~3e-4 drift vs CPU FP32); route BF16/FP16
            # (all training/fast-inference paths, where fla wins K1) to fla and preserve IEEE FP32 via orrery_fused.
            prefer_fla = _AUTO_CUDA_DELTANET_PREFERENCE == "fla" and q.dtype in (torch.bfloat16, torch.float16)
            if is_hip or (not prefer_fla and fused_ready) or not fla_ready:
                use_orrery_fused = bool(fused_ready)

        use_fla_chunk = (
            not use_orrery_fused
            and deltanet_backend in ("auto", "fla")
            and _FLA_CHUNK_GDN is not None
            and is_cuda
            and not force_recurrent
            and seq_len > 1
            and self.chunk_size in (16, 32, 64)
            and self.head_dim >= 16
        )
        use_fla_recurrent = (
            deltanet_backend != "eager"
            and _FLA_RECURRENT_GDN is not None
            and is_cuda
            and not force_recurrent
            and seq_len == 1
            and self.head_dim >= 16
        )
        if use_orrery_fused:
            _resolved_key = "orrery_fused"
        elif use_fla_chunk:
            _resolved_key = "fla"
        elif use_fla_recurrent:
            _resolved_key = "fla_recurrent"
        else:
            _resolved_key = "eager"
        if hasattr(torch, "compiler") and torch.compiler.is_compiling():
            setattr(_COMPILED_BACKEND_MARKS, f"{self._layer_uid}|{_resolved_key}", True)
        else:
            _RESOLVED_DELTANET_BACKENDS[_resolved_key] = _RESOLVED_DELTANET_BACKENDS.get(_resolved_key, 0) + 1
        if deltanet_backend == "auto" and not (hasattr(torch, "compiler") and torch.compiler.is_compiling()):
            if use_orrery_fused:
                resolved_auto = f"orrery_fused:{fd_mod.fused_deltanet_backend(hidden_states.device)}"
            elif use_fla_chunk:
                resolved_auto = "fla_chunk"
            elif use_fla_recurrent:
                resolved_auto = "fla_recurrent"
            elif force_recurrent or seq_len == 1:
                resolved_auto = "eager_recurrent"
            else:
                resolved_auto = "eager_chunkwise"
            _log_auto_deltanet_backend_once(hidden_states.device, resolved_auto)

        if use_fla_chunk or use_fla_recurrent:
            if fd_mod is not None and not getattr(fd_mod, "_ENV_CONFIGURED", True):
                fd_mod._ensure_windows_triton_msvc_env()
            # Accelerated SRAM Triton paths (flash-linear-attention): exact match to our recurrence!
            q_bt = q.view(bsz, seq_len, self.num_heads, self.head_dim)
            k_bt = k.view(bsz, seq_len, self.num_heads, self.head_dim)
            v_bt = v.view(bsz, seq_len, self.num_heads, self.head_dim)
            alpha_raw = self.alpha_proj(hidden_states)
            beta_raw = self.beta_proj(hidden_states)
            if self.decay_mode == "mamba2" and attention_mask is None:
                # Fused in-kernel Mamba-2 / GDN gate: g = -exp(A_log) * softplus(alpha_raw + dt_bias)
                g_arg = alpha_raw
                use_gate_in_kernel = True
                a_log_arg = self.A_log
                dt_bias_arg = self.dt_bias
                beta_arg = beta_raw
                use_beta_sig = True
            else:
                if self.decay_mode == "mamba2":
                    g_log = -self.A_log.float().exp() * F.softplus(alpha_raw.float() + self.dt_bias.float())
                else:
                    g_log = F.logsigmoid(alpha_raw.float())
                use_gate_in_kernel = False
                a_log_arg = None
                dt_bias_arg = None
                if attention_mask is not None:
                    m_f = attention_mask.float().unsqueeze(-1)  # [B, T, 1]
                    g_log = g_log * m_f  # exp(0) = 1.0 -> leave state undecayed on pad
                    beta_arg = (torch.sigmoid(beta_raw.float()) * m_f).to(q_bt.dtype)
                    use_beta_sig = False
                else:
                    beta_arg = beta_raw
                    use_beta_sig = True
                g_arg = g_log

            if use_fla_chunk:
                o_bt, new_state = _FLA_CHUNK_GDN(
                    q_bt,
                    k_bt,
                    v_bt,
                    g_arg,
                    beta_arg,
                    scale=1.0,
                    initial_state=prev_state,
                    output_final_state=use_cache,
                    use_qk_l2norm_in_kernel=True,
                    use_gate_in_kernel=use_gate_in_kernel,
                    A_log=a_log_arg,
                    dt_bias=dt_bias_arg,
                    use_beta_sigmoid_in_kernel=use_beta_sig,
                    chunk_size=self.chunk_size,
                )
            else:
                o_bt, new_state = _FLA_RECURRENT_GDN(
                    q_bt,
                    k_bt,
                    v_bt,
                    g=g_arg,
                    beta=beta_arg,
                    scale=1.0,
                    initial_state=prev_state,
                    output_final_state=use_cache,
                    use_qk_l2norm_in_kernel=True,
                    use_gate_in_kernel=use_gate_in_kernel,
                    A_log=a_log_arg,
                    dt_bias=dt_bias_arg,
                    use_beta_sigmoid_in_kernel=use_beta_sig,
                )
            if use_cache and cache is not None:
                cache.conv_state[slot_idx] = new_conv
                cache.delta_state[slot_idx] = new_state.detach()
            o = self.head_norm(o_bt).reshape(bsz, seq_len, self.inner_dim)
            gate = F.silu(self.g_proj(hidden_states))
            out = self.o_proj(o * gate)
            if m_bt is not None:
                out = out * m_bt.to(dtype=out.dtype)
            return out

        q = q.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # L2-normalize Q and K per head for eigenvalue stability of (I - beta k k^T)
        norm_dtype = v.dtype if use_orrery_fused else hidden_states.dtype
        q = F.normalize(q.float(), p=2, dim=-1, eps=1e-6).to(norm_dtype)
        k = F.normalize(k.float(), p=2, dim=-1, eps=1e-6).to(norm_dtype)

        alpha_raw = self.alpha_proj(hidden_states).float()
        if self.decay_mode == "mamba2":
            log_alpha = (-self.A_log.float().exp() * F.softplus(alpha_raw + self.dt_bias.float())).transpose(1, 2)
        else:
            log_alpha = F.logsigmoid(alpha_raw).transpose(1, 2)  # [B, H, T]
        beta = torch.sigmoid(self.beta_proj(hidden_states).float()).transpose(1, 2)  # [B, H, T]
        if attention_mask is not None:
            m_bh = attention_mask.unsqueeze(1).to(dtype=log_alpha.dtype)  # [B, 1, T]
            log_alpha = log_alpha * m_bh  # exp(0) = 1.0 on pad
            beta = beta * m_bh.to(dtype=beta.dtype)

        if force_recurrent or seq_len == 1:
            o, new_state = self._step_recurrent(q, k, v, torch.exp(log_alpha), beta, prev_state)
        elif use_orrery_fused:
            o, new_state = fd_mod.fused_chunkwise_gated_deltanet(
                q,
                k,
                v,
                log_alpha,
                beta,
                initial_state=prev_state,
                chunk_size=self.chunk_size,
                output_final_state=use_cache,
                require_accelerated=(deltanet_backend == "orrery_fused"),
            )
        else:
            o, new_state = self._chunkwise_parallel(q, k, v, log_alpha, beta, prev_state)

        if use_cache and cache is not None:
            cache.conv_state[slot_idx] = new_conv
            cache.delta_state[slot_idx] = new_state.detach()

        # Per-head RMSNorm + SiLU output gating
        o = self.head_norm(o)
        o = o.transpose(1, 2).reshape(bsz, seq_len, self.inner_dim)
        gate = F.silu(self.g_proj(hidden_states))
        out = self.o_proj(o * gate)
        if m_bt is not None:
            out = out * m_bt.to(dtype=out.dtype)
        return out


ATTENTION_BACKENDS = ("auto", "cudnn", "efficient", "math")


def _sdpa_backend_list(name: str) -> list | None:
    """Priority-ordered ``SDPBackend`` list for a runtime backend name (None = leave PyTorch's dispatch alone).

    Every list ends in a backend that accepts any input (MATH, or EFFICIENT then MATH), so SDPA's kernel
    selection falls back to the next entry when a backend does not support the input (for example cuDNN with
    fp32). Only selection falls back: an error raised inside a kernel after it was selected is not retried.
    """
    if name == "auto":
        return None
    from torch.nn.attention import SDPBackend

    if name == "cudnn":
        return [SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
    if name == "efficient":
        return [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
    return [SDPBackend.MATH]


def set_attention_backend(model: nn.Module, name: str) -> int:
    """Select the SDPA kernel family on every ``GroupedQueryAttention`` under ``model``; returns how many.

    A runtime setting only: it is a plain attribute on the modules, never part of the config, the state
    dict or an export. Call it before ``torch.compile`` (the attribute is guarded by the compiled graph).
    """
    if name not in ATTENTION_BACKENDS:
        raise ValueError(f"Unknown attention backend {name!r}; expected one of {ATTENTION_BACKENDS}")
    count = 0
    for module in model.modules():
        if isinstance(module, GroupedQueryAttention):
            module.attn_backend = name
            count += 1
    return count


INTRA_DOC_BACKENDS = ("auto", "flex", "sdpa")
_COMPILED_FLEX_ATTENTION: Any = None


def _get_flex_attention(device_type: str):
    """``flex_attention``; compiled once for CUDA (its fused kernel needs torch.compile), eager elsewhere."""
    global _COMPILED_FLEX_ATTENTION
    from torch.nn.attention.flex_attention import flex_attention

    if device_type != "cuda" or (hasattr(torch, "compiler") and torch.compiler.is_compiling()):
        return flex_attention
    if _COMPILED_FLEX_ATTENTION is None:
        # dynamic=False: every distinct (B, H, T, D) gets its own specialised kernel and nothing is generalised after
        # the fact. Without it, the second distinct shape (e.g. the training shape after a small self-check shape)
        # triggers a Dynamo "automatic dynamic" recompile, so the kernel the self-check validated would not be the one
        # training runs. configure_intra_doc_backend therefore runs the self-check at the training (B, T).
        _COMPILED_FLEX_ATTENTION = torch.compile(flex_attention, dynamic=False)
    return _COMPILED_FLEX_ATTENTION


def _intra_doc_uses_flex(backend: str, device_type: str) -> bool:
    """Whether intra-document attention runs through flex_attention (else the boolean-mask SDPA).

    "auto" picks flex only on NVIDIA CUDA. ROCm also reports device type "cuda", but without Triton the compiled flex
    falls back to eager, which rejects autocast's mixed dtypes (q/k float32 after the norms and RoPE, v bfloat16).
    """
    if backend == "flex":
        return True
    return backend == "auto" and device_type == "cuda" and getattr(torch.version, "hip", None) is None


def set_intra_doc_backend(model: nn.Module, name: str) -> int:
    """Select how intra-document attention runs on every ``GroupedQueryAttention`` under ``model``.

    "auto" = flex_attention on CUDA and a boolean-mask SDPA elsewhere; "flex" / "sdpa" force one of them (both give
    the same result; flex runs on CPU only under torch.no_grad(), because FlexAttention has no CPU backward, which is
    how the two are tested against each other). Runtime-only.
    """
    if name not in INTRA_DOC_BACKENDS:
        raise ValueError(f"Unknown intra-doc backend {name!r}; expected one of {INTRA_DOC_BACKENDS}")
    count = 0
    for module in model.modules():
        if isinstance(module, GroupedQueryAttention):
            module.intra_doc_backend = name
            count += 1
    return count


def _is_hip() -> bool:
    return getattr(torch.version, "hip", None) is not None


_FLEX_BLACKWELL_CACHE: dict[int, bool] = {}
_FLEX_SM120_OPTS_B1: dict[str, int] = {
    "BLOCK_M": 128,
    "BLOCK_N": 64,
    "BLOCK_M1": 64,
    "BLOCK_N1": 64,
    "BLOCK_M2": 64,
    "BLOCK_N2": 64,
    "num_warps": 8,
}
_FLEX_SM120_OPTS_B2: dict[str, int] = {
    "BLOCK_M": 128,
    "BLOCK_N": 64,
    "BLOCK_M1": 64,
    "BLOCK_N1": 64,
    "BLOCK_M2": 64,
    "BLOCK_N2": 64,
    "num_warps": 8,
    "num_stages": 3,
}


def _sm120_flex_kernel_options(q: torch.Tensor) -> dict[str, int] | None:
    """Blackwell (sm >= 100) tuned Triton flex_attention tiling for head_dim=128 training (0 ULP vs default)."""
    if q.device.type != "cuda" or _is_hip() or not torch.is_grad_enabled():
        return None
    if int(q.shape[-1]) != 128 or int(q.shape[-2]) < 256:
        return None
    idx = 0 if q.device.index is None else int(q.device.index)
    is_bw = _FLEX_BLACKWELL_CACHE.get(idx)
    if is_bw is None:
        major, _ = torch.cuda.get_device_capability(idx)
        is_bw = major >= 10
        _FLEX_BLACKWELL_CACHE[idx] = is_bw
    if not is_bw:
        return None
    return _FLEX_SM120_OPTS_B1 if int(q.shape[0]) == 1 else _FLEX_SM120_OPTS_B2


def _flex_operands(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The (q, k, v) handed to flex_attention.

    Off ROCm the tensors are returned as they are (the same objects). On ROCm/HIP, q and k are cast to v's dtype:
    eager flex there rejects autocast's mixed operands (fp32 q/k after the norms and RoPE, bf16 v). This loses nothing
    against the NVIDIA path: under autocast flex_attention's own autocast rule casts q, k and v to the autocast dtype
    before the kernel runs (torch/_higher_order_ops/flex_attention.py, ``_flex_attention_autocast_impl``), so both
    paths compute the same bf16 kernel. Up-casting v to fp32 instead would change the kernel (measured on Node1: 33x
    slower forward, 7.8x forward+backward) and mixed dtypes fail in the backward.
    """
    if not _is_hip():
        return q, k, v
    # Contiguous layout keeps Layer 0 (strided qkv split) and Layers 1..N (contiguous value-residual blend)
    # stride-identical so torch._dynamo does not hit recompile_limit on '_doc_attention'.
    return q.to(v.dtype).contiguous(), k.to(v.dtype).contiguous(), v.contiguous()


def _triton_importable() -> bool:
    try:
        import triton  # noqa: F401
    except Exception:
        return False
    return True


def intra_doc_selfcheck(
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    device: torch.device | str,
    *,
    dtype: torch.dtype = torch.bfloat16,
    batch: int = 2,
    seq_len: int = 256,
    rel_tol: float = 2e-2,
    backward: bool = True,
    seed: int = 0,
) -> dict[str, Any]:
    """Run flex_attention against the dense boolean-mask SDPA on a small doc-masked batch (fwd, and bwd by default).

    The reference is the dense SDPA evaluated in float32 on the same inputs. Returns ``{"ok", "reason", "max_rel_err",
    "rel_tol", ...}``; never raises (an exception inside flex is reported as ``ok=False`` with the error text).
    ``rel_tol`` bounds ``max|a-b| / max|b|`` for the output and for each of dq/dk/dv. The default 2e-2 is sized for the
    bf16 kernel training runs: bf16 operand rounding alone gives about 3e-3 on the forward (CPU eager: 2.8e-3 at
    4/2 heads x 16 dims x 128 tokens, 3.4e-3 at 16/4 x 64 x 256; Node1 HIP flex ~2.8e-3), leaving ~6x headroom, while
    a flex that ignores the document mask exceeds it (test_flex_doc_mask). Runs on the caller's thread, with
    no model weights; uses a private CPU/GPU generator seed so the training RNG stream is untouched.
    """
    device = torch.device(device)
    info: dict[str, Any] = {"ok": False, "reason": None, "max_rel_err": None, "rel_tol": rel_tol, "backward": backward}
    try:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        group = max(1, num_heads // max(1, num_kv_heads))

        def rnd(h: int) -> torch.Tensor:
            return torch.randn(batch, h, seq_len, head_dim, generator=gen).to(device=device, dtype=dtype)

        # All three operands in ``dtype``: with the default bf16 this is the kernel bf16-autocast training runs (flex's
        # autocast rule casts q/k/v to bf16 on CUDA and ROCm alike), although this check itself runs outside autocast.
        q0, k0, v0 = rnd(num_heads), rnd(num_kv_heads), rnd(num_kv_heads)
        # Four documents of unequal length per row, boundaries shifted per row.
        doc_ids = torch.zeros(batch, seq_len, dtype=torch.long)
        for b in range(batch):
            cuts = [seq_len // 8 + 7 * b, seq_len // 2 + 3 * b, (3 * seq_len) // 4 + 11 * b]
            for c in cuts:
                doc_ids[b, c:] += 1
        ctx = _AttnForwardCtx(doc_ids=doc_ids.to(device))

        def leaf(t: torch.Tensor) -> torch.Tensor:
            return t.detach().clone().requires_grad_(backward)

        grad_out = torch.randn(batch, num_heads, seq_len, head_dim, generator=gen).to(device=device, dtype=torch.float32)

        def run(flex_path: bool):
            q, k, v = leaf(q0), leaf(k0), leaf(v0)
            if flex_path:
                # Same operands as the training path (_doc_attention).
                out = _get_flex_attention(device.type)(
                    *_flex_operands(q, k, v), block_mask=ctx.block_mask(), enable_gqa=group > 1
                )
            else:
                q_chunk = 512
                if seq_len <= q_chunk:
                    qf, kf, vf = q.float(), k.float(), v.float()
                    out = F.scaled_dot_product_attention(
                        qf, kf, vf, attn_mask=ctx.dense_mask(), is_causal=False, enable_gqa=group > 1
                    )
                    grads = []
                    if backward:
                        out.float().backward(grad_out)
                        grads = [q.grad, k.grad, v.grad]
                    return out.detach().float(), [g.detach().float() for g in grads]
                # Chunk dense FP32 reference along query rows with FP32 leaf tensors so 8K+ self-checks stay well
                # within 16 GB VRAM (avoiding a 4+ GiB [B, H, T, T] allocation on ROCm) without bf16 grad-accum drift.
                qf = q0.detach().float().requires_grad_(backward)
                kf = k0.detach().float().requires_grad_(backward)
                vf = v0.detach().float().requires_grad_(backward)
                full_mask = ctx.dense_mask()
                out_chunks: list[torch.Tensor] = []
                for qs in range(0, seq_len, q_chunk):
                    qe = min(seq_len, qs + q_chunk)
                    out_c = F.scaled_dot_product_attention(
                        qf[:, :, qs:qe, :],
                        kf,
                        vf,
                        attn_mask=full_mask[:, :, qs:qe, :],
                        is_causal=False,
                        enable_gqa=group > 1,
                    )
                    out_chunks.append(out_c.detach().float())
                    if backward:
                        out_c.backward(grad_out[:, :, qs:qe, :])
                out = torch.cat(out_chunks, dim=2)
                grads = [qf.grad.detach(), kf.grad.detach(), vf.grad.detach()] if backward else []
                return out, grads
            grads: list[torch.Tensor] = []
            if backward:
                out.float().backward(grad_out)
                grads = [q.grad, k.grad, v.grad]
            return out.detach().float(), [g.detach().float() for g in grads]

        def rel(a: torch.Tensor, b: torch.Tensor) -> float:
            if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
                return float("inf")
            return float((a - b).abs().max() / b.abs().max().clamp_min(1e-12))

        ctx_mgr = torch.enable_grad() if backward else torch.no_grad()
        disable_hip_tf32 = _is_hip() and device.type == "cuda"
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if disable_hip_tf32 else None
        try:
            if disable_hip_tf32:
                # ROCm hipBLASLt rejects TF32 strided batched GEMM in dense FP32 reference SDPA (6 UserWarnings);
                # exact FP32 reference math should not use TF32 anyway.
                torch.backends.cuda.matmul.allow_tf32 = False
            with ctx_mgr:
                out_f, grads_f = run(True)
                out_r, grads_r = run(False)
        finally:
            if disable_hip_tf32 and prev_tf32 is not None:
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32
            if device.type == "cuda":
                torch.cuda.empty_cache()
        errs = [rel(out_f, out_r)] + [rel(a, b) for a, b in zip(grads_f, grads_r)]
        worst = max(errs)
        if worst == float("inf"):
            # Non-finite output: keep the receipt strict-JSON (no Infinity token).
            info["max_rel_err"] = None
            info["ok"] = False
            info["reason"] = "non-finite output in flex or reference path"
        else:
            info["max_rel_err"] = worst
            info["ok"] = bool(worst <= rel_tol)
            info["reason"] = None if info["ok"] else f"max relative error {worst:.4g} > {rel_tol:g}"
    except Exception as exc:  # flex compile/launch failures surface as many exception types
        info["ok"] = False
        info["reason"] = f"{type(exc).__name__}: {exc}"[:500]
    return info


def configure_intra_doc_backend(
    model: nn.Module,
    requested: str,
    device: torch.device | str,
    *,
    selfcheck=None,
    check_shape: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Apply ``requested`` to every attention module and report what will actually run.

    Returns ``{"requested", "resolved" ("flex" | "sdpa" | "n/a"), "selfcheck", "fallback_reason"}``. On NVIDIA CUDA,
    ``auto`` resolves directly to ``flex`` (no self-check). On ROCm/HIP, both ``auto`` and ``flex`` probe Triton and
    run the startup flex-vs-SDPA self-check; when supported and passing, every attention module is configured to
    ``flex`` (avoiding the O(T^2) dense boolean-mask SDPA fallback), otherwise the model is switched to ``sdpa`` with
    a logged warning and explicit ``fallback_reason``. ``selfcheck`` overrides ``intra_doc_selfcheck`` (tests).
    ``check_shape`` = (batch, seq_len) of the training micro-batch: the self-check then runs at that shape so the
    compiled flex kernel it validates is the one training uses (see ``_get_flex_attention``).
    """
    device = torch.device(device)
    gqa = [m for m in model.modules() if isinstance(m, GroupedQueryAttention)]
    result: dict[str, Any] = {"requested": requested, "resolved": "n/a", "selfcheck": None, "fallback_reason": None}
    if not gqa or not bool(getattr(getattr(model, "config", None), "intra_doc_mask", False)):
        # No attention layers, or intra_doc_mask is off: no intra-document path runs, so nothing to resolve or check.
        set_intra_doc_backend(model, requested)
        return result
    set_intra_doc_backend(model, requested)
    resolved = "flex" if _intra_doc_uses_flex(requested, device.type) else "sdpa"
    if requested in ("auto", "flex") and device.type == "cuda" and _is_hip():
        reason = None
        if not _triton_importable():
            reason = "triton is not importable"
        elif selfcheck is None and not torch.cuda.is_available():
            reason = "rocm device is not available"
        else:
            run = selfcheck or intra_doc_selfcheck
            first = gqa[0]
            shape_kw = {"batch": check_shape[0], "seq_len": check_shape[1]} if check_shape else {}
            check = run(first.num_heads, first.num_kv_heads, first.head_dim, device, **shape_kw)
            result["selfcheck"] = check
            if not check.get("ok"):
                reason = f"flex self-check failed: {check.get('reason')}"
        if reason is None:
            set_intra_doc_backend(model, "flex")
            resolved = "flex"
        else:
            _LOGGER.warning("intra-doc flex on ROCm unavailable (%s); falling back to boolean-mask SDPA", reason)
            set_intra_doc_backend(model, "sdpa")
            resolved = "sdpa"
            result["fallback_reason"] = reason
    result["resolved"] = resolved
    return result


# Above this sequence length the dense SDPA fallback mask ([B, 1, T, T] bool) is a real memory cost.
_DENSE_DOC_MASK_WARN_T = 8192
_WARNED_DENSE_DOC_MASK: set[int] = set()


def _block_mask_compile(device: torch.device) -> bool:
    """Whether ``create_block_mask`` should build its mask through ``torch.compile`` (CUDA, not already tracing)."""
    return device.type == "cuda" and not (hasattr(torch, "compiler") and torch.compiler.is_compiling())


_COMPILED_CREATE_BLOCK_MASK: Any = None


def _get_create_block_mask(compiled: bool):
    """``create_block_mask``; with ``compiled`` a ``torch.compile`` wrapper built once per process.

    This replaces ``create_block_mask(..., _compile=True)``, which is deprecated (DeprecationWarning, to be removed) and
    builds a fresh ``torch.compile`` wrapper on every call, i.e. on every CUDA forward.
    """
    global _COMPILED_CREATE_BLOCK_MASK
    from torch.nn.attention.flex_attention import create_block_mask

    if not compiled:
        return create_block_mask
    if _COMPILED_CREATE_BLOCK_MASK is None:
        _COMPILED_CREATE_BLOCK_MASK = torch.compile(create_block_mask)
    return _COMPILED_CREATE_BLOCK_MASK


_ROCM_VARLEN_ATTN_IMPORTABLE: bool | None = None


def _rocm_varlen_attn_available() -> bool:
    """True when ROCm/HIP can dispatch packed intra-doc attention to AOTriton ``varlen_attn``.

    AOTriton FlashAttention ``varlen_attn`` runs much faster end-to-end than Triton ``flex_attention`` on RDNA 4
    (``gfx1200``) when ``kv_valid`` padding is absent. Set ``ORRERY_DISABLE_ROCM_VARLEN_ATTN=1`` to force
    ``flex_attention`` instead.
    """
    global _ROCM_VARLEN_ATTN_IMPORTABLE
    if not _is_hip() or os.environ.get("ORRERY_DISABLE_ROCM_VARLEN_ATTN") == "1":
        return False
    if _ROCM_VARLEN_ATTN_IMPORTABLE is None:
        try:
            from torch.nn.attention.varlen import varlen_attn  # noqa: F401

            _ROCM_VARLEN_ATTN_IMPORTABLE = True
        except Exception:
            _ROCM_VARLEN_ATTN_IMPORTABLE = False
    return bool(_ROCM_VARLEN_ATTN_IMPORTABLE)


def build_varlen_cu_seqlens_from_ids(input_ids_cpu: Any, bos_id: int) -> tuple[torch.Tensor, int]:
    """Compute CPU int32 ``(cu_seqlens, max_seqlen)`` from CPU ``[B, T]`` token IDs with zero GPU->CPU sync."""
    ids_t = input_ids_cpu if isinstance(input_ids_cpu, torch.Tensor) else torch.as_tensor(input_ids_cpu)
    if ids_t.device.type != "cpu":
        raise ValueError(f"build_varlen_cu_seqlens_from_ids requires a CPU tensor, got device={ids_t.device}")
    if ids_t.ndim != 2:
        raise ValueError(f"build_varlen_cu_seqlens_from_ids requires a rank-2 [B, T] input, got shape={tuple(ids_t.shape)}")
    b, t = int(ids_t.shape[0]), int(ids_t.shape[1])
    if b == 0 or t == 0:
        return torch.tensor([0], dtype=torch.int32), 0
    total = b * t
    if total > 0x7FFFFFFF:
        raise ValueError(f"build_varlen_cu_seqlens_from_ids batch size B*T={total} exceeds int32 range")
    flags = ids_t == int(bos_id)
    flags[:, 0] = True
    bounds = flags.reshape(-1).nonzero(as_tuple=False).flatten().tolist() + [total]
    max_len = max((z - a for a, z in zip(bounds, bounds[1:])), default=0)
    cu = torch.tensor(bounds, dtype=torch.int32)
    return cu, int(max_len)


def _build_varlen_cu_seqlens(doc_ids: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Convert ``[B, T]`` document IDs into packed ``(cu_seqlens_int32, max_seqlen)`` for ``varlen_attn``."""
    b, t = int(doc_ids.shape[0]), int(doc_ids.shape[1])
    flags = torch.ones_like(doc_ids, dtype=torch.bool)
    if t > 1:
        flags[:, 1:] = doc_ids[:, 1:] != doc_ids[:, :-1]
    bounds = flags.reshape(-1).cpu().nonzero(as_tuple=False).flatten().tolist() + [b * t]
    max_len = max((z - a for a, z in zip(bounds, bounds[1:])), default=0)
    cu = torch.tensor(bounds, dtype=torch.int32, device=doc_ids.device)
    return cu, int(max_len)


def _pack_rocm_varlen_tensor(x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Fuse dtype cast and ``[B, H, T, D] -> [B*T, H, D]`` contiguous layout into a single copy."""
    b, h, t, d = x.shape
    xt = x.transpose(1, 2)
    if xt.dtype != dtype:
        xt = xt.to(dtype=dtype, memory_format=torch.contiguous_format)
    return xt.contiguous().reshape(b * t, h, d)


_ACTIVE_ROCM_VARLEN_META: tuple[torch.Tensor, int] | None = None
_ROCM_VARLEN_LSE_META: dict[int, tuple[torch.Tensor, int]] = {}
_PRECOMPUTED_ROCM_VARLEN_MAX = 4
_PRECOMPUTED_ROCM_VARLEN: dict[tuple[int, tuple[int, int]], tuple[torch.Tensor, int]] = {}
_HAS_ROCM_VARLEN_CUSTOM_OP: bool = hasattr(torch.library, "custom_op")


def set_precomputed_rocm_varlen_meta(
    input_ids_gpu: torch.Tensor, cu_seqlens_gpu: torch.Tensor, max_seqlen: int
) -> None:
    """Register precomputed ``(cu_seqlens, max_seqlen)`` for ``input_ids_gpu`` to avoid GPU->CPU sync in prepare_ctx.

    Callers transfer the small ``int32`` metadata with ``non_blocking=True`` only when pinned (otherwise synchronously).
    A bounded 4-entry FIFO preserves metadata across back-to-back ``next_batch()`` prefetches.
    """
    key = (int(input_ids_gpu.data_ptr()), (int(input_ids_gpu.shape[0]), int(input_ids_gpu.shape[1])))
    if key in _PRECOMPUTED_ROCM_VARLEN:
        del _PRECOMPUTED_ROCM_VARLEN[key]
    elif len(_PRECOMPUTED_ROCM_VARLEN) >= _PRECOMPUTED_ROCM_VARLEN_MAX:
        _PRECOMPUTED_ROCM_VARLEN.pop(next(iter(_PRECOMPUTED_ROCM_VARLEN)))
    _PRECOMPUTED_ROCM_VARLEN[key] = (cu_seqlens_gpu, int(max_seqlen))


def _consume_precomputed_rocm_varlen_meta(input_ids_gpu: torch.Tensor | None) -> tuple[torch.Tensor, int] | None:
    if not _PRECOMPUTED_ROCM_VARLEN or input_ids_gpu is None or input_ids_gpu.ndim != 2:
        return None
    key = (int(input_ids_gpu.data_ptr()), (int(input_ids_gpu.shape[0]), int(input_ids_gpu.shape[1])))
    rec = _PRECOMPUTED_ROCM_VARLEN.get(key)
    if rec is None:
        return None
    cu, max_len = rec
    if (
        isinstance(cu, torch.Tensor)
        and cu.device == input_ids_gpu.device
        and cu.ndim == 1
        and cu.dtype == torch.int32
        and cu.numel() >= 1
        and max_len >= 0
    ):
        del _PRECOMPUTED_ROCM_VARLEN[key]
        return cu, max_len
    return None


def _call_rocm_varlen_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu: torch.Tensor,
    max_len: int,
    enable_gqa: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not hasattr(torch.ops, "torch_attn"):
        importlib.import_module("torch.nn.attention.varlen")
    return torch.ops.torch_attn._varlen_attn(
        q, k, v, cu, cu, int(max_len), int(max_len), False, None, [-1, 0], bool(enable_gqa), None, None, None
    )


def _call_rocm_varlen_bwd(
    grad_out: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    rng_state: torch.Tensor,
    cu: torch.Tensor,
    max_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not hasattr(torch.ops, "torch_attn"):
        importlib.import_module("torch.nn.attention.varlen")
    return torch.ops.torch_attn._varlen_attn_backward(
        grad_out, q, k, v, out, lse, cu, cu, int(max_len), int(max_len), False, rng_state, None, [-1, 0]
    )


if _HAS_ROCM_VARLEN_CUSTOM_OP:
    if not hasattr(getattr(torch.ops, "orrery", None), "rocm_varlen_attn_packed_bwd"):

        @torch.library.custom_op(
            "orrery::rocm_varlen_attn_packed_bwd",
            mutates_args=(),
            schema=(
                "(Tensor grad_out, Tensor q, Tensor k, Tensor v, Tensor out, Tensor lse, Tensor rng_state) "
                "-> (Tensor, Tensor, Tensor)"
            ),
        )
        def _rocm_varlen_attn_packed_bwd_op(
            grad_out: torch.Tensor,
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            out: torch.Tensor,
            lse: torch.Tensor,
            rng_state: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            meta = _ROCM_VARLEN_LSE_META.get(int(lse.data_ptr()), _ACTIVE_ROCM_VARLEN_META)
            if meta is None:
                raise RuntimeError("rocm_varlen_attn_packed_bwd called without active varlen cu_seqlens metadata.")
            cu, max_len = meta
            return _call_rocm_varlen_bwd(grad_out, q, k, v, out, lse, rng_state, cu, max_len)

        @_rocm_varlen_attn_packed_bwd_op.register_fake
        def _rocm_varlen_attn_packed_bwd_fake(
            grad_out: torch.Tensor,
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            out: torch.Tensor,
            lse: torch.Tensor,
            rng_state: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)

    if not hasattr(getattr(torch.ops, "orrery", None), "rocm_varlen_attn_packed_fwd"):

        @torch.library.custom_op(
            "orrery::rocm_varlen_attn_packed_fwd",
            mutates_args=(),
            schema="(Tensor q, Tensor k, Tensor v, bool enable_gqa) -> (Tensor, Tensor, Tensor)",
        )
        def _rocm_varlen_attn_packed_fwd_op(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            enable_gqa: bool,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            meta = _ACTIVE_ROCM_VARLEN_META
            if meta is None:
                raise RuntimeError("rocm_varlen_attn_packed_fwd called without active varlen cu_seqlens metadata.")
            cu, max_len = meta
            out, lse, rng_state = _call_rocm_varlen_fwd(q, k, v, cu, max_len, enable_gqa)
            if len(_ROCM_VARLEN_LSE_META) > 256:
                _ROCM_VARLEN_LSE_META.pop(next(iter(_ROCM_VARLEN_LSE_META)))
            _ROCM_VARLEN_LSE_META[int(lse.data_ptr())] = (cu, max_len)
            return out, lse, rng_state

        @_rocm_varlen_attn_packed_fwd_op.register_fake
        def _rocm_varlen_attn_packed_fwd_fake(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            enable_gqa: bool,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            total_q = q.size(0)
            num_heads = q.size(1)
            return (
                torch.empty_like(q),
                torch.empty((num_heads, total_q), dtype=torch.float32, device=q.device),
                torch.empty((2,), dtype=torch.uint64, device=q.device),
            )

        def _rocm_varlen_attn_packed_setup_context(ctx, inputs, output):
            q, k, v, _enable_gqa = inputs
            out, lse, rng_state = output
            ctx.save_for_backward(q, k, v, out, lse, rng_state)

        def _rocm_varlen_attn_packed_autograd_bwd(ctx, grad_out, _grad_lse, _grad_rng):
            q, k, v, out, lse, rng_state = ctx.saved_tensors
            dq, dk, dv = torch.ops.orrery.rocm_varlen_attn_packed_bwd(
                grad_out.contiguous(), q, k, v, out, lse, rng_state
            )
            return (
                dq if ctx.needs_input_grad[0] else None,
                dk if ctx.needs_input_grad[1] else None,
                dv if ctx.needs_input_grad[2] else None,
                None,
            )

        _rocm_varlen_attn_packed_fwd_op.register_autograd(
            _rocm_varlen_attn_packed_autograd_bwd,
            setup_context=_rocm_varlen_attn_packed_setup_context,
        )


@torch.compiler.disable
def _rocm_varlen_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu: torch.Tensor,
    max_len: int,
    grouped: bool,
) -> torch.Tensor:
    """Packed causal intra-document FlashAttention via ROCm AOTriton ``varlen_attn``."""
    from torch.nn.attention.varlen import varlen_attn

    b, h, t, d = q.shape
    dtype = v.dtype
    output = varlen_attn(
        _pack_rocm_varlen_tensor(q, dtype),
        _pack_rocm_varlen_tensor(k, dtype),
        _pack_rocm_varlen_tensor(v, dtype),
        cu,
        cu,
        max_len,
        max_len,
        window_size=(-1, 0),
        enable_gqa=grouped,
    )
    return output.reshape(b, t, h, d).transpose(1, 2)


@torch.compiler.disable
def _rocm_varlen_attention_from_ctx(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    ctx: "_AttnForwardCtx",
    grouped: bool,
) -> torch.Tensor:
    """Read dynamic ``(cu_seqlens, max_len)`` outside Dynamo so compiled blocks never recompile per batch."""
    cu, max_len = ctx.varlen_meta()
    return _rocm_varlen_attention(q, k, v, cu, max_len, grouped)


class _AttnForwardCtx:
    """Per-forward state shared by the GQA layers of one OrreryModel.forward call (never stored on a module).

    Holds the document ids of a packed row (intra_doc_mask) with cached attention masks, and the first GQA layer's
    value states (attn_value_residual). ``OrreryModel.prepare_ctx`` builds the masks the layers will read before any
    block runs, so no mask is first built inside a (checkpointed, compiled) block; direct callers still get them built
    lazily on first use. Thread affinity: created and consumed by one forward call.
    """

    __slots__ = (
        "doc_ids",
        "kv_valid",
        "value_residual",
        "causal_right_padding",
        "v_first",
        "_dense",
        "_block_mask",
        "_rocm_varlen_meta",
        "_use_rocm_varlen",
    )

    def __init__(
        self,
        doc_ids: torch.Tensor | None = None,
        kv_valid: torch.Tensor | None = None,
        value_residual: bool = False,
        rocm_varlen_meta: tuple[torch.Tensor, int] | None = None,
        causal_right_padding: bool = False,
    ):
        self.doc_ids = doc_ids  # [B, T] long, or None
        self.kv_valid = kv_valid  # [B, T] bool (False = pad key), or None
        self.value_residual = value_residual
        self.causal_right_padding = bool(causal_right_padding)
        self.v_first: torch.Tensor | None = None
        self._dense: torch.Tensor | None = None
        self._block_mask: Any = None
        self._rocm_varlen_meta: tuple[torch.Tensor, int] | None = rocm_varlen_meta
        self._use_rocm_varlen: bool = False

    def varlen_meta(self) -> tuple[torch.Tensor, int]:
        global _ACTIVE_ROCM_VARLEN_META
        if self._rocm_varlen_meta is None:
            self._rocm_varlen_meta = _build_varlen_cu_seqlens(self.doc_ids)
        self._use_rocm_varlen = True
        _ACTIVE_ROCM_VARLEN_META = self._rocm_varlen_meta
        return self._rocm_varlen_meta

    def dense_mask(self) -> torch.Tensor:
        """[B, 1, T, T] bool: key <= query, same document, key not padded (the diagonal is always allowed)."""
        if self._dense is None:
            doc = self.doc_ids
            t = doc.shape[1]
            if (
                t > _DENSE_DOC_MASK_WARN_T
                and t not in _WARNED_DENSE_DOC_MASK
                and not (hasattr(torch, "compiler") and torch.compiler.is_compiling())
            ):
                _WARNED_DENSE_DOC_MASK.add(t)
                _LOGGER.warning(
                    "intra_doc_mask is using the dense SDPA fallback at T=%d: it materialises a [B, 1, T, T] bool mask "
                    "(%.1f GB at B=%d). Use the flex_attention backend for long sequences.",
                    t,
                    doc.shape[0] * t * t / 1e9,
                    doc.shape[0],
                )
            idx = torch.arange(t, device=doc.device)
            allowed = (idx.unsqueeze(1) >= idx.unsqueeze(0)).unsqueeze(0) & (doc.unsqueeze(2) == doc.unsqueeze(1))
            if self.kv_valid is not None:
                allowed = allowed & (self.kv_valid.unsqueeze(1) | (idx.unsqueeze(1) == idx.unsqueeze(0)).unsqueeze(0))
            self._dense = allowed.unsqueeze(1)
        return self._dense

    def block_mask(self):
        """flex_attention BlockMask with the same rule as ``dense_mask``."""
        if self._block_mask is None:
            doc = self.doc_ids
            valid = self.kv_valid

            def mask_mod(b, h, q_idx, kv_idx):
                ok = (q_idx >= kv_idx) & (doc[b, q_idx] == doc[b, kv_idx])
                if valid is not None:
                    ok = ok & (valid[b, kv_idx] | (q_idx == kv_idx))
                return ok

            bsz, t = doc.shape
            # The compiled create_block_mask builds the block-granular mask without materialising the dense [B, 1, T, T]
            # grid (and its int64 doc-id gathers) that the eager path does; only worth (and safe) on CUDA outside a
            # compile trace.
            create_block_mask = _get_create_block_mask(_block_mask_compile(doc.device))
            self._block_mask = create_block_mask(
                mask_mod,
                B=bsz,
                H=None,
                Q_LEN=t,
                KV_LEN=t,
                device=doc.device,
            )
        return self._block_mask


class GroupedQueryAttention(nn.Module):
    """Full causal RoPE Grouped-Query Attention with QK-RMSNorm and SDPA."""

    attn_backend: str = "auto"  # runtime-only, see set_attention_backend
    intra_doc_backend: str = "auto"  # runtime-only, see set_intra_doc_backend
    _rocm_fused_ops: bool = False  # runtime-only opt-in, see orrery.fused_rocm_ops.enable_rocm_fused_ops

    def __init__(self, config: OrreryConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self._qkv_split_sizes = (
            self.num_heads * self.head_dim,
            self.num_kv_heads * self.head_dim,
            self.num_kv_heads * self.head_dim,
        )
        self.fused_projections: bool = False

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        self.o_proj._orrery_residual_out = True

        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)

        # out = attn * 2*sigmoid(W_g x + b_g); zero-initialised so the gate is exactly 1.0 at init.
        #   "elementwise": one gate per head channel (num_heads * head_dim); "headwise": one per head.
        #   Normalised here (not trusted from the config) so __init__ and forward always agree.
        self.attn_gate_mode = normalize_attn_output_gate(getattr(config, "attn_output_gate", False))
        if self.attn_gate_mode:
            gate_out = self.num_heads * self.head_dim if self.attn_gate_mode == "elementwise" else self.num_heads
            self.attn_gate = _ZeroInitLinear(self.hidden_size, gate_out, bias=True)
        else:
            self.attn_gate = None
        kv_conv_k = validate_kv_short_conv(getattr(config, "kv_short_conv", 0))
        self.kv_conv = (
            KVShortConv(self.num_kv_heads * self.head_dim, kv_conv_k) if kv_conv_k > 0 else None
        )
        # attn_value_residual (ResFormer): None = off; "first" = stores its values for later layers; "mix" = blends them.
        self.vres_role: str | None = None
        self.value_lam: nn.Parameter | None = None
        self.vres_gate_norm: RMSNorm | None = None
        self.vres_gate_proj: _ZeroInitLinear | None = None
        # config.value_embeds: index of the OrreryModel.value_embeds table feeding this layer, and its scalar gate (init 0).
        self.ve_table: int | None = None
        self.ve_gate: nn.Parameter | None = None

    def enable_value_embed(self, table_idx: int) -> None:
        """Add ``ve_gate * value_embed`` to this layer's V (the embedding rows come from OrreryModel.value_embeds)."""
        self.ve_table = int(table_idx)
        self.ve_gate = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        self.ve_gate._no_weight_decay = True

    def reset_value_embed(self) -> None:
        if self.ve_gate is not None and self.ve_gate.device.type != "meta":
            with torch.no_grad():
                self.ve_gate.zero_()

    def enable_value_residual(self, first: bool, *, per_head: bool = False, dynamic: bool = False) -> None:
        """Turn on ResFormer value mixing for this layer. The first GQA layer owns no parameter; the rest own ``lam``.

        When ``per_head=True`` (MHAR, arXiv:2607.27230), allocates one FP32 scalar per KV head ``(num_kv_heads,)``
        instead of a single layer-wide scalar ``(1,)``. When ``dynamic=True`` (MUDDFormer + MHAR, arXiv:2502.12170),
        allocates a zero-init token-dependent per-KV-head gate ``sigmoid(W * RMSNorm(x) + b)`` starting at ``0.5``.
        """
        self.vres_role = "first" if first else "mix"
        if not first:
            if dynamic:
                self.value_lam = None
                self.vres_gate_norm = RMSNorm(self.hidden_size, eps=self.q_norm.eps)
                self.vres_gate_proj = _ZeroInitLinear(self.hidden_size, self.num_kv_heads, bias=True)
                self.vres_gate_proj.weight._no_weight_decay = True
                if self.vres_gate_proj.bias is not None:
                    self.vres_gate_proj.bias._no_weight_decay = True
            else:
                shape = (self.num_kv_heads,) if per_head else (1,)
                self.value_lam = nn.Parameter(torch.full(shape, 0.5, dtype=torch.float32))
                self.value_lam._no_weight_decay = True

    def reset_value_residual(self) -> None:
        if self.value_lam is not None and self.value_lam.device.type != "meta":
            with torch.no_grad():
                self.value_lam.fill_(0.5)
        if self.vres_gate_norm is not None and self.vres_gate_norm.weight.device.type != "meta":
            with torch.no_grad():
                self.vres_gate_norm.weight.fill_(1.0)
        if self.vres_gate_proj is not None and self.vres_gate_proj.weight.device.type != "meta":
            with torch.no_grad():
                self.vres_gate_proj.reset_parameters()

    def fuse_projections(self) -> bool:
        """Pack ``q_proj``, ``k_proj``, ``v_proj`` into one ``qkv_proj`` with per-slice Muon split metadata."""
        if self.fused_projections:
            return False
        q_w, k_w, v_w = self.q_proj.weight, self.k_proj.weight, self.v_proj.weight
        total_out = sum(self._qkv_split_sizes)
        qkv = nn.Linear(self.hidden_size, total_out, bias=False, device=q_w.device, dtype=q_w.dtype)
        if q_w.device.type != "meta":
            with torch.no_grad():
                qkv.weight.copy_(torch.cat([q_w.detach(), k_w.detach(), v_w.detach()], dim=0))
        qkv.weight.requires_grad_(q_w.requires_grad or k_w.requires_grad or v_w.requires_grad)
        qkv.weight._muon_split_sizes = self._qkv_split_sizes
        qkv._qkv_split_sizes = self._qkv_split_sizes
        del self.q_proj
        del self.k_proj
        del self.v_proj
        self.qkv_proj = qkv
        self.fused_projections = True
        return True

    def unfuse_projections(self) -> bool:
        """Split ``qkv_proj`` back into separate ``q_proj``, ``k_proj``, ``v_proj`` layers."""
        if not self.fused_projections:
            return False
        qkv_w = self.qkv_proj.weight
        q_dim, kv_dim, _ = self._qkv_split_sizes
        q_proj = nn.Linear(self.hidden_size, q_dim, bias=False, device=qkv_w.device, dtype=qkv_w.dtype)
        k_proj = nn.Linear(self.hidden_size, kv_dim, bias=False, device=qkv_w.device, dtype=qkv_w.dtype)
        v_proj = nn.Linear(self.hidden_size, kv_dim, bias=False, device=qkv_w.device, dtype=qkv_w.dtype)
        if qkv_w.device.type != "meta":
            q_part, k_part, v_part = qkv_w.detach().split(self._qkv_split_sizes, dim=0)
            with torch.no_grad():
                q_proj.weight.copy_(q_part.contiguous())
                k_proj.weight.copy_(k_part.contiguous())
                v_proj.weight.copy_(v_part.contiguous())
        req = qkv_w.requires_grad
        q_proj.weight.requires_grad_(req)
        k_proj.weight.requires_grad_(req)
        v_proj.weight.requires_grad_(req)
        del self.qkv_proj
        self.q_proj = q_proj
        self.k_proj = k_proj
        self.v_proj = v_proj
        self.fused_projections = False
        return True

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        qkv_key = prefix + "qkv_proj.weight"
        q_key = prefix + "q_proj.weight"
        k_key = prefix + "k_proj.weight"
        v_key = prefix + "v_proj.weight"
        has_qkv = qkv_key in state_dict
        has_all_unfused = q_key in state_dict and k_key in state_dict and v_key in state_dict
        has_any_unfused = q_key in state_dict or k_key in state_dict or v_key in state_dict

        if self.fused_projections and not has_qkv and has_all_unfused:
            q_w, k_w, v_w = state_dict[q_key], state_dict[k_key], state_dict[v_key]
            q_dim, kv_dim, _ = self._qkv_split_sizes
            if (
                tuple(q_w.shape) == (q_dim, self.hidden_size)
                and tuple(k_w.shape) == (kv_dim, self.hidden_size)
                and tuple(v_w.shape) == (kv_dim, self.hidden_size)
            ):
                state_dict.pop(q_key)
                state_dict.pop(k_key)
                state_dict.pop(v_key)
                state_dict[qkv_key] = torch.cat([q_w, k_w, v_w], dim=0)
            else:
                error_msgs.append(
                    f"size mismatch converting unfused Q/K/V to {qkv_key}: got "
                    f"{tuple(q_w.shape)}, {tuple(k_w.shape)}, {tuple(v_w.shape)} "
                    f"vs expected ({q_dim}, {self.hidden_size}) and ({kv_dim}, {self.hidden_size})"
                )
        elif not self.fused_projections and has_qkv and not has_any_unfused:
            qkv_w = state_dict[qkv_key]
            expected = (sum(self._qkv_split_sizes), self.hidden_size)
            if tuple(qkv_w.shape) == expected:
                state_dict.pop(qkv_key)
                q_w, k_w, v_w = qkv_w.split(self._qkv_split_sizes, dim=0)
                state_dict[q_key] = q_w.contiguous()
                state_dict[k_key] = k_w.contiguous()
                state_dict[v_key] = v_w.contiguous()
            else:
                error_msgs.append(
                    f"size mismatch converting fused {qkv_key}: got {tuple(qkv_w.shape)}, expected {expected}"
                )

        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def _doc_attention(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, ctx: _AttnForwardCtx
    ) -> torch.Tensor:
        backend = self.intra_doc_backend
        if ctx._use_rocm_varlen and _intra_doc_uses_flex(backend, q.device.type):
            if (
                _HAS_ROCM_VARLEN_CUSTOM_OP
                and os.environ.get("ORRERY_DISABLE_ROCM_VARLEN_CUSTOM_OP") != "1"
            ):
                b, h, t, d = q.shape
                h_kv = k.shape[1]
                dtype = v.dtype
                qp = q.transpose(1, 2).to(dtype).reshape(b * t, h, d).contiguous()
                kp = k.transpose(1, 2).to(dtype).reshape(b * t, h_kv, d).contiguous()
                vp = v.transpose(1, 2).reshape(b * t, h_kv, d).contiguous()
                out, _, _ = torch.ops.orrery.rocm_varlen_attn_packed_fwd(qp, kp, vp, self.num_kv_groups > 1)
                return out.reshape(b, t, h, d).transpose(1, 2)
            return _rocm_varlen_attention_from_ctx(q, k, v, ctx, self.num_kv_groups > 1)
        if backend not in INTRA_DOC_BACKENDS:
            raise ValueError(f"Unknown intra-doc backend {backend!r}; expected one of {INTRA_DOC_BACKENDS}")
        if _intra_doc_uses_flex(backend, q.device.type):
            flex = _get_flex_attention(q.device.type)
            # ROCm: q/k follow v's dtype (eager flex rejects mixed dtypes; see _flex_operands); NVIDIA: untouched.
            q, k, v = _flex_operands(q, k, v)
            kopts = _sm120_flex_kernel_options(q)
            if kopts is not None:
                return flex(q, k, v, block_mask=ctx.block_mask(), enable_gqa=self.num_kv_groups > 1, kernel_options=kopts)
            return flex(q, k, v, block_mask=ctx.block_mask(), enable_gqa=self.num_kv_groups > 1)
        return self._sdpa(q, k, v, attn_mask=ctx.dense_mask(), is_causal=False)

    def _sdpa(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        is_causal: bool = False,
    ) -> torch.Tensor:
        backends = _sdpa_backend_list(self.attn_backend)
        if backends is None:
            return self._sdpa_dispatch(q, k, v, attn_mask, is_causal)
        from torch.nn.attention import sdpa_kernel

        with sdpa_kernel(backends, set_priority=True):
            return self._sdpa_dispatch(q, k, v, attn_mask, is_causal)

    def _sdpa_dispatch(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: torch.Tensor | None,
        is_causal: bool,
    ) -> torch.Tensor:
        enable_gqa = self.num_kv_groups > 1
        try:
            return F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, is_causal=is_causal, enable_gqa=enable_gqa
            )
        except TypeError:
            if enable_gqa:
                k = k.repeat_interleave(self.num_kv_groups, dim=1)
                v = v.repeat_interleave(self.num_kv_groups, dim=1)
            return F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, is_causal=is_causal
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: OrreryCache | None = None,
        slot_idx: int = 0,
        use_cache: bool = False,
        attention_mask: torch.Tensor | None = None,
        attn_ctx: _AttnForwardCtx | None = None,
        value_embed: torch.Tensor | None = None,
        v_first_in: torch.Tensor | None = None,
        return_v_first: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        bsz, seq_len, _ = hidden_states.shape
        if self.fused_projections:
            qkv = self.qkv_proj(hidden_states)
            # RDNA 4 fast path: fuse QK-RMSNorm + RoPE + packed [B*T, H, D] layout for AOTriton varlen_attn,
            # eliminating 33.5 MiB FP32 buf32 and 8 fragmented Triton kernels per layer (0 graph breaks).
            if (
                qkv.dtype == torch.bfloat16
                and self.head_dim == 128
                and self.kv_conv is None
                and self.vres_gate_proj is None
                and value_embed is None
                and cache is None
                and attn_ctx is not None
                and attn_ctx.doc_ids is not None
                and attn_ctx._use_rocm_varlen
                and _HAS_ROCM_VARLEN_CUSTOM_OP
                and os.environ.get("ORRERY_DISABLE_ROCM_VARLEN_CUSTOM_OP") != "1"
                and os.environ.get("ORRERY_DISABLE_ROCM_QKNORM_ROPE_PACKED") != "1"
                and _intra_doc_uses_flex(self.intra_doc_backend, qkv.device.type)
            ):
                lp = _cached_lowprec_training(optional=True)
                rocm_ops = _cached_fused_rocm_ops(optional=True)
                if (
                    lp is not None
                    and rocm_ops is not None
                    and lp._use_rocm_rdna4_fp8_hip_kernels(qkv.device)
                ):
                    q_p, k_p, v_p = rocm_ops.rocm_qknorm_rope_qkv_packed(
                        qkv,
                        self.q_norm.weight,
                        self.k_norm.weight,
                        cos,
                        sin,
                        self.num_heads,
                        self.num_kv_heads,
                        eps=self.q_norm.eps,
                    )
                    v_first_out: torch.Tensor | None = v_first_in
                    if attn_ctx.value_residual and self.vres_role is not None:
                        if self.vres_role == "first":
                            if return_v_first:
                                v_first_out = v_p
                            else:
                                attn_ctx.v_first = v_p
                        else:
                            vf = v_first_in if return_v_first else attn_ctx.v_first
                            if vf is None:
                                raise RuntimeError(
                                    "attn_value_residual: a mixing GQA layer ran before the first GQA layer."
                                )
                            if vf.ndim == 4:
                                vf = vf.transpose(1, 2).contiguous().reshape(
                                    bsz * seq_len, self.num_kv_heads, self.head_dim
                                )
                            lam = self.value_lam.to(v_p.dtype)
                            if lam.numel() > 1:
                                lam = lam.view(1, self.num_kv_heads, 1)
                            v_p = lam * v_p + (1.0 - lam) * vf.to(v_p.dtype)
                    attn_packed, _, _ = torch.ops.orrery.rocm_varlen_attn_packed_fwd(
                        q_p, k_p, v_p, bool(self.num_kv_groups > 1)
                    )
                    attn_out = attn_packed.reshape(bsz, seq_len, self.num_heads * self.head_dim)
                    if self.attn_gate is not None:
                        gate = 2.0 * torch.sigmoid(self.attn_gate(hidden_states))
                        if self.attn_gate_mode == "headwise":
                            attn_out = (
                                attn_out.view(bsz, seq_len, self.num_heads, self.head_dim) * gate.unsqueeze(-1)
                            ).reshape(bsz, seq_len, self.num_heads * self.head_dim)
                        else:
                            attn_out = attn_out * gate
                    out = self.o_proj(attn_out)
                    if return_v_first:
                        return out, v_first_out
                    return out
            q_flat, k_flat, v_flat = qkv.split(self._qkv_split_sizes, dim=-1)
            q = q_flat.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        else:
            q = self.q_proj(hidden_states).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            k_flat = self.k_proj(hidden_states)
            v_flat = self.v_proj(hidden_states)
        if self.kv_conv is not None:
            if attention_mask is not None:
                # Masked (left-pad) rows must not feed the conv: zero them before it. They are never attended.
                row_valid = attention_mask[:, -seq_len:].to(device=k_flat.device, dtype=k_flat.dtype).unsqueeze(-1)
                k_flat = k_flat * row_valid
                v_flat = v_flat * row_valid
            prev_state = cache.kvconv_state.get(slot_idx) if cache is not None else None
            k_flat, v_flat, new_state = self.kv_conv(k_flat, v_flat, prev_state)
            if cache is not None and use_cache:
                cache.kvconv_state[slot_idx] = new_state
        k = k_flat.view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v_flat.view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        if value_embed is not None:
            # value_embeds: v += gate * E[token]. A pure per-token term, added before the value residual and before the
            # KV-cache update, so cached decode and a full forward see the same V.
            ve = value_embed.view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = v + self.ve_gate.to(v.dtype) * ve.to(v.dtype)

        if self._rocm_fused_ops:
            rocm_ops = _cached_fused_rocm_ops(optional=True)
            if rocm_ops is not None:
                # fused_qknorm_rope computes in FP32 internally, but promotes output dtype with cos.dtype;
                # cast back to match `apply_rope(q_norm(q), ...)` so BF16 models keep q/k/v dtypes aligned.
                q_target_dtype = torch.promote_types(q.dtype, self.q_norm.weight.dtype)
                k_target_dtype = torch.promote_types(k.dtype, self.k_norm.weight.dtype)
                q, k = rocm_ops.fused_qknorm_rope(
                    q, k, self.q_norm.weight, self.k_norm.weight, cos, sin, eps=self.q_norm.eps
                )
                if q.dtype != q_target_dtype:
                    q = q.to(q_target_dtype)
                if k.dtype != k_target_dtype:
                    k = k.to(k_target_dtype)
            else:
                q = apply_rope(self.q_norm(q), cos, sin)
                k = apply_rope(self.k_norm(k), cos, sin)
        else:
            q = apply_rope(self.q_norm(q), cos, sin)
            k = apply_rope(self.k_norm(k), cos, sin)

        v_first_out: torch.Tensor | None = v_first_in
        if attn_ctx is not None and attn_ctx.value_residual and self.vres_role is not None:
            # ResFormer: v = lam * v + (1 - lam) * v_first, before the KV-cache update so the cache holds the mixed values.
            # Under functional threading (return_v_first=True, used by activation checkpointing), never read or mutate
            # attn_ctx.v_first so checkpoint forward and recompute graphs are strictly side-effect-free.
            if self.vres_role == "first":
                if return_v_first:
                    v_first_out = v
                else:
                    attn_ctx.v_first = v
            else:
                vf = v_first_in if return_v_first else attn_ctx.v_first
                if vf is None:
                    raise RuntimeError("attn_value_residual: a mixing GQA layer ran before the first GQA layer.")
                if self.vres_gate_proj is not None and self.vres_gate_norm is not None:
                    h_vg = (
                        hidden_states
                        if torch.is_autocast_enabled() or hidden_states.dtype == self.vres_gate_proj.weight.dtype
                        else hidden_states.to(self.vres_gate_proj.weight.dtype)
                    )
                    norm_vg = self.vres_gate_norm(h_vg)
                    if not torch.is_autocast_enabled() and norm_vg.dtype != self.vres_gate_proj.weight.dtype:
                        norm_vg = norm_vg.to(self.vres_gate_proj.weight.dtype)
                    lam_logits = self.vres_gate_proj(norm_vg).float()
                    lam = torch.sigmoid(lam_logits).permute(0, 2, 1).unsqueeze(-1).to(v.dtype)
                else:
                    lam = self.value_lam.to(v.dtype)
                    if lam.numel() > 1:
                        lam = lam.view(1, self.num_kv_heads, 1, 1)
                v = lam * v + (1.0 - lam) * vf.to(v.dtype)

        if cache is not None:
            if use_cache:
                k, v = cache.update_kv(slot_idx, k, v)
            elif slot_idx in cache.kv_cache:
                # Read-only continuation against an existing prefix cache without mutating it.
                prev_k, prev_v = cache.kv_cache[slot_idx]
                k = torch.cat([prev_k, k], dim=2)
                v = torch.cat([prev_v, v], dim=2)

        kv_len = k.shape[2]
        if attn_ctx is not None and attn_ctx.doc_ids is not None:
            if kv_len != seq_len:
                raise ValueError("intra_doc_mask attention cannot be combined with a KV cache or past keys.")
            attn_out = self._doc_attention(q, k, v, attn_ctx)
        elif (
            attention_mask is not None
            and attn_ctx is not None
            and attn_ctx.causal_right_padding
            and seq_len == kv_len
        ):
            # Caller guarantees strictly right-padded valid prefixes with loss masking on pad rows:
            # native causal SDPA avoids materializing quadratic [B, 1, T, T] boolean masks while keeping
            # the 2D [B, T] mask available for router stats, CPLM state, and recurrent layers.
            attn_out = self._sdpa(q, k, v, is_causal=True)
        elif attention_mask is not None:
            # attention_mask: [B, kv_len] (1=real token, 0=pad)
            if seq_len == 1 and not self.training:
                # Single-token decode: every cached key satisfies k_idx <= q_idx = kv_len - 1.
                mask = attention_mask.bool().unsqueeze(1).unsqueeze(2)  # [B, 1, 1, KV]
                has_any = mask.any(dim=-1, keepdim=True)
                if not (hasattr(torch, "compiler") and torch.compiler.is_compiling()):
                    # Preserve NaN guard on all-False rows without allocating full arange/causal grids
                    mask = mask.clone()
                    mask[..., -1:] = mask[..., -1:] | (~has_any)
                else:
                    diag = torch.zeros((1, 1, 1, kv_len), dtype=torch.bool, device=q.device)
                    diag[..., -1] = True
                    mask = mask | (~has_any & diag)
                attn_out = self._sdpa(q, k, v, attn_mask=mask, is_causal=False)
            else:
                past_len = kv_len - seq_len
                q_idx = torch.arange(seq_len, device=q.device).unsqueeze(1) + past_len
                k_idx = torch.arange(kv_len, device=q.device).unsqueeze(0)
                causal = (k_idx <= q_idx).unsqueeze(0).unsqueeze(0)  # [1, 1, T, KV]
                key_valid = attention_mask.bool().unsqueeze(1).unsqueeze(2)  # [B, 1, 1, KV]
                mask = causal & key_valid
                # Guard against all-False rows (e.g., left-padded query positions) which yield NaN in SDPA
                has_any = mask.any(dim=-1, keepdim=True)
                diag = (k_idx == q_idx).unsqueeze(0).unsqueeze(0)
                mask = mask | (~has_any & diag)
                attn_out = self._sdpa(q, k, v, attn_mask=mask, is_causal=False)
        elif seq_len == kv_len:
            attn_out = self._sdpa(q, k, v, is_causal=True)
        elif seq_len == 1:
            attn_out = self._sdpa(q, k, v, is_causal=False)
        else:
            past_len = kv_len - seq_len
            q_idx = torch.arange(seq_len, device=q.device).unsqueeze(1) + past_len
            k_idx = torch.arange(kv_len, device=q.device).unsqueeze(0)
            mask = k_idx <= q_idx
            attn_out = self._sdpa(q, k, v, attn_mask=mask, is_causal=False)

        attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, self.num_heads * self.head_dim)
        if self.attn_gate is not None:
            gate = 2.0 * torch.sigmoid(self.attn_gate(hidden_states))
            if self.attn_gate_mode == "headwise":
                attn_out = (attn_out.view(bsz, seq_len, self.num_heads, self.head_dim) * gate.unsqueeze(-1)).reshape(
                    bsz, seq_len, self.num_heads * self.head_dim
                )
            else:
                attn_out = attn_out * gate
        out = self.o_proj(attn_out)
        if return_v_first:
            return out, v_first_out
        return out


class SwiGLUFFN(nn.Module):
    _rocm_fused_ops: bool = False  # runtime-only opt-in, see orrery.fused_rocm_ops.enable_rocm_fused_ops

    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self._gate_up_split_sizes = (intermediate_size, intermediate_size)
        self.fused_projections: bool = False
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        # Marks residual-stream output projections for `residual_init="scaled"` (see `_init_weights`)
        self.down_proj._orrery_residual_out = True

    def fuse_projections(self) -> bool:
        """Pack ``gate_proj`` and ``up_proj`` into one ``gate_up_proj`` with per-slice Muon split metadata."""
        if self.fused_projections:
            return False
        g_w, u_w = self.gate_proj.weight, self.up_proj.weight
        gate_up = nn.Linear(
            self.hidden_size, 2 * self.intermediate_size, bias=False, device=g_w.device, dtype=g_w.dtype
        )
        if g_w.device.type != "meta":
            with torch.no_grad():
                gate_up.weight.copy_(torch.cat([g_w.detach(), u_w.detach()], dim=0))
        gate_up.weight.requires_grad_(g_w.requires_grad or u_w.requires_grad)
        gate_up.weight._muon_split_sizes = self._gate_up_split_sizes
        del self.gate_proj
        del self.up_proj
        self.gate_up_proj = gate_up
        self.fused_projections = True
        return True

    def unfuse_projections(self) -> bool:
        """Split ``gate_up_proj`` back into separate ``gate_proj`` and ``up_proj`` layers."""
        if not self.fused_projections:
            return False
        gu_w = self.gate_up_proj.weight
        gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False, device=gu_w.device, dtype=gu_w.dtype)
        up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False, device=gu_w.device, dtype=gu_w.dtype)
        if gu_w.device.type != "meta":
            g_part, u_part = gu_w.detach().chunk(2, dim=0)
            with torch.no_grad():
                gate_proj.weight.copy_(g_part.contiguous())
                up_proj.weight.copy_(u_part.contiguous())
        req = gu_w.requires_grad
        gate_proj.weight.requires_grad_(req)
        up_proj.weight.requires_grad_(req)
        del self.gate_up_proj
        self.gate_proj = gate_proj
        self.up_proj = up_proj
        self.fused_projections = False
        return True

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        gu_key = prefix + "gate_up_proj.weight"
        g_key = prefix + "gate_proj.weight"
        u_key = prefix + "up_proj.weight"
        has_gu = gu_key in state_dict
        has_both = g_key in state_dict and u_key in state_dict
        has_any = g_key in state_dict or u_key in state_dict

        if self.fused_projections and not has_gu and has_both:
            g_w, u_w = state_dict[g_key], state_dict[u_key]
            expected = (self.intermediate_size, self.hidden_size)
            if tuple(g_w.shape) == expected and tuple(u_w.shape) == expected:
                state_dict.pop(g_key)
                state_dict.pop(u_key)
                state_dict[gu_key] = torch.cat([g_w, u_w], dim=0)
            else:
                error_msgs.append(
                    f"size mismatch converting unfused gate/up to {gu_key}: got "
                    f"{tuple(g_w.shape)}, {tuple(u_w.shape)} vs expected {expected}"
                )
        elif not self.fused_projections and has_gu and not has_any:
            gu_w = state_dict[gu_key]
            expected = (2 * self.intermediate_size, self.hidden_size)
            if tuple(gu_w.shape) == expected:
                state_dict.pop(gu_key)
                g_w, u_w = gu_w.chunk(2, dim=0)
                state_dict[g_key] = g_w.contiguous()
                state_dict[u_key] = u_w.contiguous()
            else:
                error_msgs.append(
                    f"size mismatch converting fused {gu_key}: got {tuple(gu_w.shape)}, expected {expected}"
                )

        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused_projections:
            if getattr(self.gate_up_proj, "_is_orrery_ocp_fp8_linear", False) and getattr(
                self.down_proj, "_is_orrery_ocp_fp8_linear", False
            ):
                lp_mod = _cached_lowprec_training(optional=True)
                if lp_mod is not None and lp_mod.can_use_rocm_fp8_fused_swiglu(x, self.gate_up_proj, self.down_proj):
                    return lp_mod.ocp_fp8_fused_swiglu_ffn(x, self.gate_up_proj, self.down_proj)
            gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        else:
            gate, up = self.gate_proj(x), self.up_proj(x)
        if self._rocm_fused_ops:
            rocm_ops = _cached_fused_rocm_ops(optional=True)
            if rocm_ops is not None:
                return self.down_proj(rocm_ops.fused_swiglu(gate, up))
        return self.down_proj(F.silu(gate) * up)


class ReLU2FFN(nn.Module):
    """Non-gated squared-ReLU MLP: ``down(relu(up(x)) ** 2)``. Two matrices, so ``intermediate = 1.5 * swiglu_i`` matches params."""

    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.down_proj._orrery_residual_out = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.relu(self.up_proj(x)).square())


def _expert_fp8_pad_align(expert: nn.Module, device_type: str) -> int:
    """Return token-row padding multiple for an active ``OrreryFP8Linear`` expert (128 MXFP8, 64 FP8, 0 otherwise)."""
    if device_type != "cuda":
        return 0
    raw = expert
    while hasattr(raw, "_orig_mod"):
        raw = raw._orig_mod
    align = 0
    for attr in ("gate_up_proj", "gate_proj", "up_proj", "down_proj"):
        mod = getattr(raw, attr, None)
        if mod is not None and getattr(mod, "_is_orrery_ocp_fp8_linear", False) and getattr(mod, "fp8_enabled", False):
            if getattr(mod, "fp8_recipe", "") == "mxfp8":
                return 128
            align = max(align, 64)
    return align


def warm_router_logits(router: nn.Module, x: torch.Tensor, base: int, progress: float) -> torch.Tensor:
    """Keep the donor GEMM dimensions at the exact endpoint, including its reduction order."""
    if progress == 0.0:
        return torch.cat(
            (F.linear(x, router.weight[:base]), F.linear(x, router.weight[base:])),
            dim=-1,
        )
    return router(x)


def warm_topk(
    logits: torch.Tensor,
    selection_bias: torch.Tensor | None,
    k: int,
    base: int,
    mode: str,
    progress: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """FP32 ordinary dispatch. Keep selection bias out of the mixture coefficients."""
    if not (
        mode in ("A1", "A2")
        and 1 <= k <= base < logits.size(-1)
        and 0.0 <= progress <= 1.0
        and logits.dtype == torch.float32
    ):
        raise ValueError("Invalid warm append configuration")
    old, new = logits[:, :base], logits[:, base:]
    # A1 uses -80 at step 0. A2 multiplies the new partition function by p.
    # Both have a structural endpoint guard, independent of finite-bias underflow.
    if mode == "A1":
        new = new - 80.0 * (1.0 - progress)
    elif progress > 0.0:
        new = new + math.log(progress)
    z = old.contiguous() if progress == 0.0 else torch.cat((old, new), dim=-1)
    probs = F.softmax(z, dim=-1)
    if selection_bias is None:
        vals, idx = torch.topk(probs, k, dim=-1)
    else:
        idx = torch.topk(probs + selection_bias[: z.size(-1)].float(), k, dim=-1).indices
        vals = probs.gather(-1, idx)
    if k > 1:
        vals = vals / vals.sum(dim=-1, keepdim=True).clamp(min=1e-9)
    if progress == 0.0:
        probs = F.pad(probs, (0, logits.size(-1) - base))
        if mode == "A2" and torch.is_grad_enabled():
            # Surrogate leakage of donor mass. Subtract BEFORE adding to avoid roundoff.
            # Detach old logits and values so this term trains only through the new scores.
            full = F.softmax(torch.cat((old.detach(), new), dim=-1), dim=-1)
            mass = full[:, base:].sum(-1, keepdim=True)
            vals = vals - vals.detach() * (mass - mass.detach())
    return probs, vals, idx


class FlexOlmoMoEFFN(nn.Module):
    """Modular Expert FFN supporting zero-sync Branch-Train-Mix / FlexOlmo training.

    When `num_experts == 1`, acts as a single SwiGLU FFN with zero routing overhead.
    When `num_experts > 1`, pairs an always-active shared expert with `num_experts`
    routed domain experts that can be frozen/unfrozen individually per GPU/node.
    """

    def __init__(self, config: OrreryConfig):
        super().__init__()
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.router_aux_loss_coef = config.router_aux_loss_coef
        self.use_aux_loss_free_router = bool(getattr(config, "use_aux_loss_free_router", False))
        self.router_bias_update_speed = float(getattr(config, "router_bias_update_speed", 0.001))
        rb_mode = getattr(config, "router_bias_mode", "sign")
        if not isinstance(rb_mode, str) or rb_mode not in ROUTER_BIAS_MODES:
            raise ValueError(f"router_bias_mode must be one of {ROUTER_BIAS_MODES}, got {rb_mode!r}")
        self.router_bias_mode: str = rb_mode
        self.moe_dispatch_mode: str = "segmented"
        self.append_mode = getattr(config, "warm_append_mode", None)
        self.append_base = int(getattr(config, "warm_append_base", 0) or 0)
        self.append_progress = float(getattr(config, "warm_append_progress", 0.0) or 0.0)
        if self.append_mode is not None and not (
            self.append_mode in ("A1", "A2")
            and 1 <= self.top_k <= self.append_base < self.num_experts
            and math.isfinite(self.append_progress)
            and 0.0 <= self.append_progress <= 1.0
        ):
            raise ValueError("Invalid warm append metadata")

        if self.num_experts == 1:
            ffn_cls = ReLU2FFN if getattr(config, "mlp_act", "swiglu") == "relu2" else SwiGLUFFN
            self.ffn = ffn_cls(config.hidden_size, config.intermediate_size)
            self.hero_alpha: nn.Parameter | None = None
        else:
            self.shared_expert = SwiGLUFFN(
                config.hidden_size, config.shared_expert_intermediate_size
            )
            self.router = nn.Linear(config.hidden_size, self.num_experts, bias=False)
            if bool(getattr(config, "use_hero_router", False)):
                self.hero_alpha = nn.Parameter(torch.zeros(self.num_experts, dtype=torch.float32))
                self.hero_alpha._no_weight_decay = True
            else:
                self.hero_alpha = None
            self.experts = nn.ModuleList(
                [SwiGLUFFN(config.hidden_size, config.intermediate_size) for _ in range(self.num_experts)]
            )
            # Non-persistent FP32 microbatch/DDP accumulators and PI anti-windup integral for aux-loss-free balancing.
            self.register_buffer("_expert_load_sum", torch.zeros(self.num_experts, dtype=torch.float32), persistent=False)
            self.register_buffer("_expert_load_tokens", torch.zeros((), dtype=torch.float32), persistent=False)
            self.register_buffer("_expert_load_integral", torch.zeros(self.num_experts, dtype=torch.float32), persistent=False)
            if self.use_aux_loss_free_router:
                # DeepSeek-V3 / GLM-4.5 aux-loss-free selection bias (`exp_probs_b.bias` in glm4moe GGUF).
                self.register_buffer("exp_probs_b", torch.zeros(self.num_experts, dtype=torch.float32))
            else:
                self.register_buffer("exp_probs_b", None)
        # Opt-in Wave-13 Lane 06 C3 solo-safe ordinary-dispatch modules (default off -> zero extra params).
        self.moe_use_domain_posterior_router: bool = bool(getattr(config, "moe_use_domain_posterior_router", False))
        self.moe_num_domains: int = int(getattr(config, "moe_num_domains", 3) or 3)
        self.moe_ordinary_shared_adapter_rank: int = int(getattr(config, "moe_ordinary_shared_adapter_rank", 0) or 0)
        if self.num_experts > 1 and self.moe_use_domain_posterior_router:
            if self.moe_num_domains < 2:
                raise ValueError(
                    f"moe_use_domain_posterior_router=True requires moe_num_domains >= 2, got {self.moe_num_domains}"
                )
            self.domain_posterior_proj: nn.Linear | None = nn.Linear(
                config.hidden_size, self.moe_num_domains, bias=True, dtype=torch.float32
            )
            self.domain_posterior_proj.requires_grad_(False)
            self.router_domain_bias: nn.Linear | None = nn.Linear(
                self.moe_num_domains, self.num_experts, bias=False, dtype=torch.float32
            )
            nn.init.zeros_(self.router_domain_bias.weight)
            self.router_domain_bias._orrery_zero_init = True
            self.router_domain_bias.weight._no_weight_decay = True
            self.router_logit_bias: nn.Parameter | None = nn.Parameter(
                torch.zeros(self.num_experts, dtype=torch.float32)
            )
            self.router_logit_bias._no_weight_decay = True
            self.router_log_temp: nn.Parameter | None = nn.Parameter(torch.zeros((), dtype=torch.float32))
            self.router_log_temp._no_weight_decay = True
        else:
            self.domain_posterior_proj = None
            self.router_domain_bias = None
            self.router_logit_bias = None
            self.router_log_temp = None
        if self.num_experts > 1 and self.moe_ordinary_shared_adapter_rank > 0:
            r_c3 = self.moe_ordinary_shared_adapter_rank
            if not (1 <= r_c3 <= 256):
                raise ValueError(
                    f"moe_ordinary_shared_adapter_rank must be in [0, 256], got {r_c3}"
                )
            self.ordinary_adapter_v: nn.Linear | None = nn.Linear(
                config.shared_expert_intermediate_size, r_c3, bias=False, dtype=torch.float32
            )
            self.ordinary_adapter_u: nn.Linear | None = nn.Linear(
                r_c3, config.hidden_size, bias=False, dtype=torch.float32
            )
            nn.init.zeros_(self.ordinary_adapter_u.weight)
            self.ordinary_adapter_u._orrery_zero_init = True
        else:
            self.ordinary_adapter_v = None
            self.ordinary_adapter_u = None
        # When set by `freeze_for_expert(..., offload_inactive_experts=True)`, only this
        # branch expert resides on GPU and runs via a static-shape, compile-friendly path.
        self._active_branch_expert: int | None = None
        # Optional fixed scalar weight (e.g. 1 / top_k) used during single-expert branch
        # specialization of newly appended experts so router=0 rows never starve them of grads.
        self._force_active_branch_weight: float | None = None
        # True when inactive sibling experts (j != _active_branch_expert) were skipped on load (meta, 0 B RAM).
        self._unloaded_inactive_experts: bool = False

    def enable_aux_loss_free_router(
        self,
        speed: float | None = None,
        mode: str | None = None,
    ) -> None:
        """Enable DeepSeek-V3 / GLM-4.5 aux-loss-free router balancing in-place."""
        if mode is not None:
            if not isinstance(mode, str) or mode not in ROUTER_BIAS_MODES:
                raise ValueError(f"router_bias_mode must be one of {ROUTER_BIAS_MODES}, got {mode!r}")
            self.router_bias_mode = mode
        if self.num_experts <= 1:
            return
        if speed is not None:
            val = float(speed)
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"router_bias_update_speed must be finite and >= 0, got {speed!r}")
            self.router_bias_update_speed = val
        self.use_aux_loss_free_router = True
        dev = self.router.weight.device
        if self.exp_probs_b is None:
            if "exp_probs_b" in self.__dict__:
                delattr(self, "exp_probs_b")
            self.register_buffer("exp_probs_b", torch.zeros(self.num_experts, device=dev, dtype=torch.float32))
        elif self.exp_probs_b.dtype != torch.float32 or self.exp_probs_b.device != dev:
            self.exp_probs_b.data = self.exp_probs_b.data.to(device=dev, dtype=torch.float32)
        self._expert_load_sum = self._expert_load_sum.to(device=dev, dtype=torch.float32)
        self._expert_load_tokens = self._expert_load_tokens.to(device=dev, dtype=torch.float32)
        self._expert_load_integral = self._expert_load_integral.to(device=dev, dtype=torch.float32)
        self.reset_expert_load_stats_()

    def reset_hero_router(self) -> None:
        if self.hero_alpha is not None and not self.hero_alpha.is_meta:
            with torch.no_grad():
                self.hero_alpha.zero_()
            self.hero_alpha._no_weight_decay = True

    def enable_hero_router(self) -> None:
        """Enable HERO-MoE zero-init cross-layer router fusion in-place (preserving existing weights if already active)."""
        if self.num_experts <= 1:
            return
        dev = self.router.weight.device
        if self.hero_alpha is None:
            if "hero_alpha" in self.__dict__:
                delattr(self, "hero_alpha")
            self.hero_alpha = nn.Parameter(torch.zeros(self.num_experts, device=dev, dtype=torch.float32))
        elif self.hero_alpha.dtype != torch.float32 or self.hero_alpha.device != dev:
            self.hero_alpha.data = self.hero_alpha.data.to(device=dev, dtype=torch.float32)
        self.hero_alpha._no_weight_decay = True

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        record_expert_load: bool = True,
        return_expert_load: bool = False,
        prev_router_logits: torch.Tensor | None = None,
        return_router_logits: bool = False,
    ) -> tuple:
        # attention_mask: optional [B, T] (1 = real token); only used to keep padded positions out of
        # the load-balancing statistics. Routing itself is per token and unaffected.
        if self.num_experts == 1:
            out = self.ffn(x)
            if return_expert_load and return_router_logits:
                return out, None, None, None
            if return_expert_load or return_router_logits:
                return out, None, None
            return out, None

        unloaded_inactive = bool(getattr(self, "_unloaded_inactive_experts", False))
        router_wants_grad = (
            self.router.weight.requires_grad
            or (self.hero_alpha is not None and self.hero_alpha.requires_grad)
            or (self.router_domain_bias is not None and self.router_domain_bias.weight.requires_grad)
            or (self.router_logit_bias is not None and self.router_logit_bias.requires_grad)
            or (self.router_log_temp is not None and self.router_log_temp.requires_grad)
        )
        if unloaded_inactive:
            if self._active_branch_expert is None or self._force_active_branch_weight is None:
                raise RuntimeError(
                    "Inactive experts are unloaded (meta device); active_branch_expert and "
                    "force_active_branch_weight must remain set."
                )
            if torch.is_grad_enabled() and router_wants_grad:
                raise RuntimeError(
                    "Router gradients must be disabled while inactive experts are unloaded (meta device); "
                    "call freeze_for_expert(K, train_router=False, offload_inactive_experts=True, force_active=True)."
                )
            routed_3d = self.experts[self._active_branch_expert](x) * self._force_active_branch_weight
            out = self.shared_expert(x) + routed_3d
            aux_loss = x.new_zeros((), dtype=torch.float32)
            if return_expert_load and return_router_logits:
                return out, aux_loss, None, None
            if return_expert_load or return_router_logits:
                return out, aux_loss, None
            return out, aux_loss

        # Force-route single-expert fast path: during frozen-router specialist training
        # (`freeze_for_expert(..., train_router=False, offload_inactive_experts=True, force_active=True)`),
        # `_core_loss` drops `aux_loss` and every token routes through `_active_branch_expert` at fixed
        # `_force_active_branch_weight`, so we short-circuit before `self.router(flat)` / softmax / topk / one_hot.
        if (
            self._active_branch_expert is not None
            and self._force_active_branch_weight is not None
            and (not router_wants_grad or getattr(self, "_forced_rehearsal", False))
        ):
            routed_3d = self.experts[self._active_branch_expert](x) * self._force_active_branch_weight
            out = self.shared_expert(x) + routed_3d
            aux_loss = x.new_zeros((), dtype=torch.float32)
            if return_expert_load and return_router_logits:
                return out, aux_loss, None, None
            if return_expert_load or return_router_logits:
                return out, aux_loss, None
            return out, aux_loss

        bsz, seq_len, dim = x.shape
        flat = x.reshape(-1, dim)
        router_in = (
            flat
            if (torch.is_autocast_enabled(flat.device.type) or flat.dtype == self.router.weight.dtype)
            else flat.to(self.router.weight.dtype)
        )
        warm = (
            self.append_mode is not None
            and self.append_progress < 1.0
            and self._active_branch_expert is None
        )
        logits = (
            warm_router_logits(self.router, router_in, self.append_base, self.append_progress)
            if warm
            else self.router(router_in)
        )
        logits_f32 = logits.float()
        # Wave-13 Lane 06 C3: domain-posterior router bias + temperature apply ONLY on ordinary dispatch.
        if (
            self._active_branch_expert is None
            and self.domain_posterior_proj is not None
            and self.router_domain_bias is not None
            and self.router_logit_bias is not None
            and self.router_log_temp is not None
        ):
            x_fp32 = flat.float()
            dp_bias = (
                self.domain_posterior_proj.bias.float()
                if self.domain_posterior_proj.bias is not None
                else None
            )
            q_dom = F.softmax(F.linear(x_fp32, self.domain_posterior_proj.weight.float(), dp_bias), dim=-1)
            q_centered = q_dom - (1.0 / float(self.moe_num_domains))
            # A trained C3 correction must keep the donor GEMM shape too. Merely
            # appending zero rows can change the FP32 reduction order.
            domain_w = self.router_domain_bias.weight.float()
            if warm and self.append_progress == 0.0:
                dom_corr = torch.cat((
                    F.linear(q_centered, domain_w[:self.append_base]),
                    F.linear(q_centered, domain_w[self.append_base:]),
                ), dim=-1)
            else:
                dom_corr = F.linear(q_centered, domain_w)
            log_t = self.router_log_temp.float().clamp(-3.0, 3.0)
            logits_f32 = (logits_f32 + dom_corr + self.router_logit_bias.float()) / torch.exp(log_t)
        if (
            self.hero_alpha is not None
            and prev_router_logits is not None
            and prev_router_logits.shape == logits_f32.shape
        ):
            logits_f32 = logits_f32 + self.hero_alpha.float() * prev_router_logits.float()
        if warm:
            probs, topk_vals, topk_idx = warm_topk(
                logits_f32,
                self.exp_probs_b,
                self.top_k,
                self.append_base,
                self.append_mode,
                self.append_progress,
            )
        else:
            probs = F.softmax(logits_f32, dim=-1)
            if self.exp_probs_b is not None:
                # Match llama.cpp glm4moe semantics: bias shifts top-k selection only; unbiased probs weight experts.
                selection_probs = probs + self.exp_probs_b.float()
                topk_idx = torch.topk(selection_probs, self.top_k, dim=-1).indices
                topk_vals = torch.gather(probs, dim=-1, index=topk_idx)
            else:
                topk_vals, topk_idx = torch.topk(probs, self.top_k, dim=-1)
            if self.top_k > 1:
                topk_vals = topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp(min=1e-9)
        topk_vals = topk_vals.to(x.dtype)

        if self._active_branch_expert is not None:
            # FlexOlmo single-expert branch fast path: inactive sibling experts stay parked
            # in CPU RAM (zero VRAM, zero .nonzero() syncs, zero torch.compile graph breaks).
            e_idx = self._active_branch_expert
            if self._force_active_branch_weight is not None:
                routed_3d = self.experts[e_idx](x) * self._force_active_branch_weight
            else:
                mask = (topk_idx == e_idx).to(topk_vals.dtype)  # [N, top_k]
                weight_e = (topk_vals * mask).sum(dim=-1).view(bsz, seq_len, 1)
                routed_3d = self.experts[e_idx](x) * weight_e
            routed_counts_f32: torch.Tensor | None = None
        else:
            if self.moe_dispatch_mode == "padded_zero_sync":
                routed, routed_counts_f32 = self._dispatch_routed_experts_zero_sync(flat, topk_idx, topk_vals)
            else:
                routed, routed_counts_f32 = self._dispatch_routed_experts(flat, topk_idx, topk_vals)
            routed_3d = routed.view(bsz, seq_len, dim)

        # Switch/GShard load-balancing auxiliary loss: f_i is the dispatch frequency over all top-k assignments
        # (summed over the k slots, divided by k so it sums to 1 per token), not only the first choice.
        if attention_mask is None:
            if routed_counts_f32 is not None:
                load_sum = routed_counts_f32
            else:
                one_hot = F.one_hot(topk_idx, num_classes=self.num_experts).float().sum(dim=1) / self.top_k
                load_sum = one_hot.sum(dim=0)
            load_tokens = probs.new_full((), float(flat.shape[0]), dtype=torch.float32)
            f_i = load_sum / load_tokens.clamp(min=1.0)
            p_i = probs.mean(dim=0) if flat.shape[0] > 0 else probs.new_zeros((self.num_experts,))
        else:
            one_hot = F.one_hot(topk_idx, num_classes=self.num_experts).float().sum(dim=1) / self.top_k
            valid = attention_mask.reshape(-1, 1).to(dtype=probs.dtype)
            load_sum = (one_hot * valid).sum(dim=0)
            load_tokens = valid.sum().to(dtype=torch.float32).reshape(())
            denom = load_tokens.clamp(min=1.0)
            f_i = load_sum / denom
            p_i = (probs * valid).sum(dim=0) / denom

        load_vec: torch.Tensor | None = None
        if (
            self.use_aux_loss_free_router
            and self.training
            and self._active_branch_expert is None
            and (self.router.weight.requires_grad or (self.hero_alpha is not None and self.hero_alpha.requires_grad))
        ):
            load_vec = torch.cat([load_sum.detach().to(torch.float32), load_tokens.detach().reshape(1)])
            if record_expert_load and not return_expert_load:
                self._accumulate_expert_load_(load_vec)
        if self.router_aux_loss_coef > 0.0:
            aux_loss = self.router_aux_loss_coef * self.num_experts * (f_i * p_i).sum()
        else:
            aux_loss = probs.new_zeros(())

        # Wave-13 Lane 06 C3 solo-safe invariant: ordinary_adapter runs ONLY when _active_branch_expert is None.
        if (
            self._active_branch_expert is None
            and self.ordinary_adapter_v is not None
            and self.ordinary_adapter_u is not None
        ):
            if self.shared_expert.fused_projections:
                gu_sh = self.shared_expert.gate_up_proj(x)
                g_sh, u_sh = torch.split(gu_sh, self.shared_expert._gate_up_split_sizes, dim=-1)
            else:
                g_sh = self.shared_expert.gate_proj(x)
                u_sh = self.shared_expert.up_proj(x)
            h_sh = F.silu(g_sh) * u_sh
            shared_out = self.shared_expert.down_proj(h_sh)
            ad_in = (
                h_sh
                if (torch.is_autocast_enabled(h_sh.device.type) or h_sh.dtype == self.ordinary_adapter_v.weight.dtype)
                else h_sh.to(dtype=self.ordinary_adapter_v.weight.dtype)
            )
            ad_out = self.ordinary_adapter_u(self.ordinary_adapter_v(ad_in))
            shared_out = shared_out + ad_out.to(dtype=shared_out.dtype)
        else:
            shared_out = self.shared_expert(x)
        out = shared_out + routed_3d
        if return_expert_load and return_router_logits:
            return out, aux_loss, load_vec, logits_f32
        if return_expert_load:
            return out, aux_loss, load_vec
        if return_router_logits:
            return out, aux_loss, logits_f32
        return out, aux_loss

    @torch._dynamo.disable
    def _dispatch_routed_experts(
        self,
        flat: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_vals: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Dispatch tokens across routed experts with one D2H count sync and FP8/MXFP8-aligned zero padding."""
        if getattr(self, "_unloaded_inactive_experts", False):
            raise RuntimeError("Cannot dispatch inactive experts while they are unloaded (meta device).")
        n_tok, _dim = flat.shape
        if n_tok == 0:
            return flat.clone(), flat.new_zeros((self.num_experts,), dtype=torch.float32)

        flat_idx = topk_idx.reshape(-1)
        flat_vals = topk_vals.reshape(-1)
        counts_i64 = torch.bincount(flat_idx, minlength=self.num_experts)
        counts_list: list[int] = counts_i64.tolist()
        perm = torch.argsort(flat_idx, stable=True)

        override_align = getattr(self, "_routed_pad_align_override", None)
        dev_type = flat.device.type

        if self.top_k == 1:
            outs: list[torch.Tensor] = []
            offset = 0
            for e_idx, expert in enumerate(self.experts):
                cnt = counts_list[e_idx]
                if cnt <= 0:
                    continue
                p_e = perm[offset : offset + cnt]
                offset += cnt
                x_e = flat.index_select(0, p_e)
                align = int(override_align) if override_align is not None else _expert_fp8_pad_align(expert, dev_type)
                if align > 1:
                    rem = cnt % align
                    if rem != 0:
                        y_e = expert(F.pad(x_e, (0, 0, 0, align - rem)))[:cnt]
                    else:
                        y_e = expert(x_e)
                else:
                    y_e = expert(x_e)
                w_e = flat_vals.index_select(0, p_e).unsqueeze(-1)
                outs.append(y_e * w_e)
            cat_out = torch.cat(outs, dim=0)
            inv_perm = torch.empty_like(perm)
            inv_perm[perm] = torch.arange(n_tok, device=perm.device, dtype=perm.dtype)
            routed = cat_out.index_select(0, inv_perm)
        else:
            routed = torch.zeros_like(flat)
            offset = 0
            for e_idx, expert in enumerate(self.experts):
                cnt = counts_list[e_idx]
                if cnt <= 0:
                    continue
                p_e = perm[offset : offset + cnt]
                offset += cnt
                tok_ids = torch.div(p_e, self.top_k, rounding_mode="floor")
                x_e = flat.index_select(0, tok_ids)
                align = int(override_align) if override_align is not None else _expert_fp8_pad_align(expert, dev_type)
                if align > 1:
                    rem = cnt % align
                    if rem != 0:
                        y_e = expert(F.pad(x_e, (0, 0, 0, align - rem)))[:cnt]
                    else:
                        y_e = expert(x_e)
                else:
                    y_e = expert(x_e)
                w_e = flat_vals.index_select(0, p_e).unsqueeze(-1)
                routed.index_add_(0, tok_ids, y_e * w_e)

        return routed, counts_i64.to(dtype=torch.float32) / float(self.top_k)

    def _dispatch_routed_experts_zero_sync(
        self,
        flat: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_vals: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Dispatch routed experts with zero D2H host syncs and FP8/MXFP8-aligned zero padding.

        Ideal for compact expert banks (e.g. 3x1 top_k=2) and ``torch.compile``: eliminates
        ``counts_i64.tolist()`` host synchronization and Dynamo graph breaks while preserving
        exact per-token gating and aligned GEMM row counts.

        Caveats vs segmented dispatch:
        - Runs all ``num_experts`` on ``pad_align(N)`` rows (``E * pad_align(N)`` dense FLOPs/activations);
          avoid on sparse banks where ``num_experts / top_k > 2.0``.
        - Empty-expert weights receive exact ``0.0`` gradients (rather than ``None``), which triggers
          AdamW weight decay on inactive experts if used outside standard training.
        - IEEE-754 ``0 * Inf/NaN == NaN``: assumes finite hidden states and weights.
        """
        if getattr(self, "_unloaded_inactive_experts", False):
            raise RuntimeError("Cannot run zero-sync dense dispatch while inactive experts are unloaded (meta device).")
        n_tok, _dim = flat.shape
        if n_tok == 0:
            return flat.clone(), flat.new_zeros((self.num_experts,), dtype=torch.float32)

        override_align = getattr(self, "_routed_pad_align_override", None)
        dev_type = flat.device.type
        if override_align is not None:
            align = max(1, int(override_align))
        else:
            align = 1
            for expert in self.experts:
                align = max(align, _expert_fp8_pad_align(expert, dev_type))

        if align > 1:
            rem = n_tok % align
            x_in = F.pad(flat, (0, 0, 0, align - rem)) if rem != 0 else flat
        else:
            x_in = flat

        routed: torch.Tensor | None = None
        expert_counts: list[torch.Tensor] = []
        for e_idx, expert in enumerate(self.experts):
            is_e = topk_idx == e_idx  # [N, top_k]
            expert_counts.append(is_e.sum())
            w_e = (topk_vals * is_e.to(dtype=topk_vals.dtype)).sum(dim=-1, keepdim=True)  # [N, 1]
            y_e = expert(x_in)
            if x_in is not flat:
                y_e = y_e[:n_tok]
            contrib = y_e * w_e
            routed = contrib if routed is None else (routed + contrib)

        assert routed is not None
        counts_f32 = torch.stack(expert_counts, dim=0).to(dtype=torch.float32)
        return routed, counts_f32 / float(self.top_k)

    def set_moe_dispatch_mode(self, mode: str) -> None:
        if mode not in ("segmented", "padded_zero_sync"):
            raise ValueError(f"moe_dispatch_mode must be 'segmented' or 'padded_zero_sync', got {mode!r}")
        if mode == "padded_zero_sync" and self.num_experts > 1:
            ratio = float(self.num_experts) / max(1, int(self.top_k))
            if ratio > 2.0 and not getattr(self, "_warned_padded_zero_sync_ratio", False):
                self._warned_padded_zero_sync_ratio = True
                _LOGGER.warning(
                    "moe_dispatch_mode='padded_zero_sync' enabled with num_experts=%d, top_k=%d "
                    "(E/top_k=%.2f > 2.0); dense padded dispatch evaluates all experts on every token.",
                    self.num_experts,
                    self.top_k,
                    ratio,
                )
        self.moe_dispatch_mode = mode

    @torch.no_grad()
    def _accumulate_expert_load_(self, load_vec: torch.Tensor | None) -> None:
        if load_vec is None or self.exp_probs_b is None:
            return
        if self._expert_load_sum.dtype != torch.float32:
            self._expert_load_sum = self._expert_load_sum.to(dtype=torch.float32)
        if self._expert_load_tokens.dtype != torch.float32:
            self._expert_load_tokens = self._expert_load_tokens.to(dtype=torch.float32)
        lv = load_vec.detach().to(device=self._expert_load_sum.device, dtype=torch.float32)
        self._expert_load_sum.add_(lv[:-1])
        self._expert_load_tokens.add_(lv[-1])

    @torch.no_grad()
    def reset_expert_load_stats_(self, *, reset_integral: bool = True) -> None:
        if self.num_experts > 1 and not self._expert_load_sum.is_meta:
            dev = self._expert_load_sum.device
            if self._expert_load_sum.dtype != torch.float32:
                self._expert_load_sum = torch.zeros(
                    self.num_experts, device=dev, dtype=torch.float32
                )
            else:
                self._expert_load_sum.zero_()
            if self._expert_load_tokens.dtype != torch.float32:
                self._expert_load_tokens = torch.zeros(
                    (), device=self._expert_load_tokens.device, dtype=torch.float32
                )
            else:
                self._expert_load_tokens.zero_()
            if self._expert_load_integral.is_meta or self._expert_load_integral.dtype != torch.float32:
                if reset_integral or self._expert_load_integral.is_meta:
                    self._expert_load_integral = torch.zeros(
                        self.num_experts, device=dev, dtype=torch.float32
                    )
                else:
                    self._expert_load_integral = self._expert_load_integral.to(device=dev, dtype=torch.float32)
            elif reset_integral:
                self._expert_load_integral.zero_()

    @torch.no_grad()
    def update_router_bias_(
        self,
        load_sum: torch.Tensor | None = None,
        load_tokens: torch.Tensor | None = None,
        *,
        sync_host: bool = True,
    ) -> bool | torch.Tensor:
        """Apply one aux-loss-free DeepSeek-V3/GLM-4.5 sign or non-stationary PI bias update from accumulated load.

        When ``sync_host=False``, performs purely on-device tensor updates with zero ``.item()`` host
        synchronization and returns a 3-element float32 tensor ``[updated_flag, min_bias, max_bias]``.
        """
        if self.exp_probs_b is None:
            self.reset_expert_load_stats_(reset_integral=False)
            if not sync_host:
                return torch.zeros(3, device=self._expert_load_sum.device, dtype=torch.float32)
            return False
        if self.exp_probs_b.dtype != torch.float32:
            self.exp_probs_b.data = self.exp_probs_b.data.to(dtype=torch.float32)
        dev = self.exp_probs_b.device
        if self._expert_load_integral.dtype != torch.float32 or self._expert_load_integral.device != dev:
            self._expert_load_integral = self._expert_load_integral.to(device=dev, dtype=torch.float32)
        l_sum = self._expert_load_sum if load_sum is None else load_sum
        l_tok = self._expert_load_tokens if load_tokens is None else load_tokens
        if not sync_host:
            l_tok_f = l_tok.detach().to(device=dev, dtype=torch.float32).reshape(())
            tok_ok = torch.isfinite(l_tok_f) & (l_tok_f > 0.0)
            safe_tok = torch.where(tok_ok, l_tok_f, torch.ones_like(l_tok_f))
            f_i = l_sum.detach().to(device=dev, dtype=torch.float32) / safe_tok
            valid = tok_ok & torch.isfinite(f_i).all()
            target = 1.0 / float(self.num_experts)
            f_i_safe = torch.where(valid, f_i, torch.full_like(f_i, target))
            speed = float(self.router_bias_update_speed)
            if self.router_bias_mode == "sign":
                delta = speed * torch.sign(target - f_i_safe)
            elif self.router_bias_mode == "pi":
                err = (target - f_i_safe) / max(target, 1e-6)
                integ_cand = (self._expert_load_integral * 0.9 + err).clamp(-5.0, 5.0)
                self._expert_load_integral.copy_(torch.where(valid, integ_cand, self._expert_load_integral))
                delta = (speed * (err + 0.25 * self._expert_load_integral)).clamp(-2.0 * speed, 2.0 * speed)
                delta = delta - delta.mean()
            else:
                raise ValueError(f"router_bias_mode must be one of {ROUTER_BIAS_MODES}, got {self.router_bias_mode!r}")
            bias_cand = self.exp_probs_b + delta
            bias_cand = bias_cand - bias_cand.mean()
            self.exp_probs_b.copy_(torch.where(valid, bias_cand, self.exp_probs_b))
            self.reset_expert_load_stats_(reset_integral=False)
            return torch.stack(
                [
                    valid.to(dtype=torch.float32),
                    self.exp_probs_b.detach().min(),
                    self.exp_probs_b.detach().max(),
                ]
            )
        tok_val = float(l_tok.detach().item())
        if not math.isfinite(tok_val) or tok_val <= 0.0:
            self.reset_expert_load_stats_(reset_integral=False)
            return False
        f_i = l_sum.detach().to(device=dev, dtype=torch.float32) / tok_val
        if not torch.isfinite(f_i).all().item():
            self.reset_expert_load_stats_(reset_integral=False)
            return False
        target = 1.0 / float(self.num_experts)
        speed = float(self.router_bias_update_speed)
        if self.router_bias_mode == "sign":
            delta = speed * torch.sign(target - f_i)
        elif self.router_bias_mode == "pi":
            err = (target - f_i) / max(target, 1e-6)
            self._expert_load_integral.mul_(0.9).add_(err).clamp_(-5.0, 5.0)
            delta = (speed * (err + 0.25 * self._expert_load_integral)).clamp(-2.0 * speed, 2.0 * speed)
            delta = delta - delta.mean()
        else:
            raise ValueError(f"router_bias_mode must be one of {ROUTER_BIAS_MODES}, got {self.router_bias_mode!r}")
        self.exp_probs_b.add_(delta)
        self.exp_probs_b.sub_(self.exp_probs_b.mean())
        self.reset_expert_load_stats_(reset_integral=False)
        return True


class EngramConditionalMemory(nn.Module):
    """DeepSeek-Engram-style O(1) hashed N-gram Conditional Memory table.

    Maps local bigrams (t-1, t) and trigrams (t-2, t-1, t) via deterministic multi-head
    integer hashing into a large sparse embedding table that can reside in Host CPU RAM
    (`engram_device='cpu'`) to sidestep GPU VRAM limits, fused via a context-aware gate.
    """

    _PRIMES_A = (1000003, 1000033, 1000037, 1000039, 1000081, 1000099, 1000117, 1000121)
    _PRIMES_B = (2000003, 2000029, 2000039, 2000081, 2000083, 2000093, 2000107, 2000113)
    _PRIMES_C = (3000017, 3000029, 3000047, 3000061, 3000073, 3000077, 3000089, 3000103)

    def __init__(self, config: OrreryConfig):
        super().__init__()
        self.num_buckets = config.engram_num_buckets
        self.engram_dim = config.engram_dim
        self.num_heads = config.engram_num_heads
        if self.engram_dim % self.num_heads != 0:
            raise ValueError("engram_dim must be divisible by engram_num_heads")
        self.head_dim = self.engram_dim // self.num_heads
        self.hidden_size = config.hidden_size
        self.engram_device_pref = config.engram_device

        self.table = nn.Embedding(self.num_buckets, self.head_dim)
        nn.init.normal_(self.table.weight, mean=0.0, std=0.02)

        self.key_proj = nn.Linear(self.engram_dim, self.hidden_size, bias=False)
        self.val_proj = nn.Linear(self.engram_dim, self.hidden_size, bias=False)
        self.h_norm = RMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.gate_bias = nn.Parameter(torch.tensor(-1.5))
        self.short_conv = CausalDepthwiseConv1d(self.hidden_size, kernel_size=config.engram_conv_kernel)
        # Tracks touched bucket indices when table is on CPU for sparse row-only optimizer steps
        self._touched_bucket_chunks: list[torch.Tensor] = []

    def place_table_on_cpu(self):
        """Pin the sparse lookup table in host CPU RAM to save GPU VRAM (meta-device safe)."""
        if self.table.weight.device.type != "meta":
            self.table = self.table.to(device="cpu")

    def pop_touched_buckets(self) -> torch.Tensor | None:
        if not self._touched_bucket_chunks:
            return None
        idx = torch.unique(torch.cat(self._touched_bucket_chunks))
        self._touched_bucket_chunks.clear()
        return idx

    def _compute_hashes(
        self, ids_with_hist: torch.Tensor, doc_positions: torch.Tensor | None = None
    ) -> torch.Tensor:
        # ids_with_hist: [B, T + 2] (prepended with 2 history tokens)
        t0 = ids_with_hist[:, 2:].to(torch.int64)
        t1 = ids_with_hist[:, 1:-1].to(torch.int64)
        t2 = ids_with_hist[:, :-2].to(torch.int64)
        if doc_positions is not None:
            dp = doc_positions.to(device=t0.device)
            t1 = torch.where(dp >= 1, t1, torch.zeros_like(t1))
            t2 = torch.where(dp >= 2, t2, torch.zeros_like(t2))
        mod = self.num_buckets
        # Half heads hash bigrams, half hash trigrams
        half = max(1, self.num_heads // 2)
        buckets = []
        for h in range(self.num_heads):
            pa = self._PRIMES_A[h % len(self._PRIMES_A)]
            pb = self._PRIMES_B[h % len(self._PRIMES_B)]
            pc = self._PRIMES_C[h % len(self._PRIMES_C)]
            if h < half:
                # Python precedence: `+` binds tighter than `^`, so the head salt is added to the
                # last product before the XOR. Kept as-is (explicitly parenthesised) because the
                # bucket mapping is part of any trained Engram table; changing it would remap rows.
                val = ((t0 * pa) ^ ((t1 * pb) + (h + 1) * 1315423911)) % mod
            else:
                val = ((t0 * pa) ^ (t1 * pb) ^ ((t2 * pc) + (h + 1) * 2654435761)) % mod
            buckets.append(val)
        return torch.stack(buckets, dim=-1)  # [B, T, num_heads]

    def forward(
        self,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        cache: OrreryCache | None = None,
        use_cache: bool = False,
        attention_mask: torch.Tensor | None = None,
        doc_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        if cache is not None and cache.engram_last_tokens is not None:
            hist = cache.engram_last_tokens.to(device=input_ids.device, dtype=input_ids.dtype)
        else:
            hist = torch.zeros(bsz, 2, device=input_ids.device, dtype=input_ids.dtype)

        mask_bool: torch.Tensor | None = (
            attention_mask.to(device=input_ids.device, dtype=torch.bool) if attention_mask is not None else None
        )
        has_masked = mask_bool is not None and not bool(mask_bool.all())

        if not has_masked:
            ids_with_hist = torch.cat([hist, input_ids], dim=1)  # [B, T + 2]
            new_hist = ids_with_hist[:, -2:].detach()
            table_dev = self.table.weight.device
            bucket_ids = self._compute_hashes(ids_with_hist.to(table_dev), doc_positions=doc_positions)  # [B, T, H]
        else:
            assert mask_bool is not None
            eff_ids = torch.where(mask_bool, input_ids, torch.zeros_like(input_ids))
            cur_hist = hist
            triples: list[torch.Tensor] = []
            for t in range(seq_len):
                tok_t = eff_ids[:, t : t + 1]
                valid_t = mask_bool[:, t : t + 1]
                triples.append(torch.cat([cur_hist, tok_t], dim=1))  # [B, 3] = (t2, t1, t0)
                cand_hist = torch.cat([cur_hist[:, 1:], tok_t], dim=1)
                cur_hist = torch.where(valid_t, cand_hist, cur_hist)
            new_hist = cur_hist.detach()
            table_dev = self.table.weight.device
            if seq_len == 0:
                bucket_ids = torch.empty((bsz, 0, self.num_heads), device=table_dev, dtype=torch.int64)
            else:
                triples_cat = torch.stack(triples, dim=1).to(table_dev)  # [B, T, 3]
                t2 = triples_cat[:, :, 0].to(torch.int64)
                t1 = triples_cat[:, :, 1].to(torch.int64)
                t0 = triples_cat[:, :, 2].to(torch.int64)
                if doc_positions is not None:
                    dp = doc_positions.to(device=table_dev)
                    t1 = torch.where(dp >= 1, t1, torch.zeros_like(t1))
                    t2 = torch.where(dp >= 2, t2, torch.zeros_like(t2))
                mod = self.num_buckets
                half = max(1, self.num_heads // 2)
                buckets = []
                for h in range(self.num_heads):
                    pa = self._PRIMES_A[h % len(self._PRIMES_A)]
                    pb = self._PRIMES_B[h % len(self._PRIMES_B)]
                    pc = self._PRIMES_C[h % len(self._PRIMES_C)]
                    if h < half:
                        val = ((t0 * pa) ^ ((t1 * pb) + (h + 1) * 1315423911)) % mod
                    else:
                        val = ((t0 * pa) ^ (t1 * pb) ^ ((t2 * pc) + (h + 1) * 2654435761)) % mod
                    buckets.append(val)
                bucket_ids = torch.stack(buckets, dim=-1)

        if use_cache and cache is not None:
            cache.engram_last_tokens = new_hist

        # Only the sparse row-only optimizer group drains this list, and that group exists only for a
        # trainable table: recording for a frozen table would grow host RAM without bound.
        if self.training and table_dev.type == "cpu" and self.table.weight.requires_grad:
            if mask_bool is not None:
                valid_buckets = bucket_ids.detach()[mask_bool.to(table_dev)]
                if valid_buckets.numel() > 0:
                    self._touched_bucket_chunks.append(valid_buckets.reshape(-1))
            else:
                self._touched_bucket_chunks.append(bucket_ids.detach().reshape(-1))
        fetched = self.table(bucket_ids).reshape(bsz, seq_len, self.engram_dim)
        if fetched.device != hidden_states.device or fetched.dtype != hidden_states.dtype:
            fetched = fetched.to(
                device=hidden_states.device,
                dtype=hidden_states.dtype,
                non_blocking=(table_dev.type == "cpu" and hidden_states.device.type == "cuda"),
            )

        # Context-aware scalar gate: suppresses noisy hash collisions dynamically
        k_vec = self.k_norm(self.key_proj(fetched))
        h_vec = self.h_norm(hidden_states)
        score = (h_vec * k_vec).sum(dim=-1, keepdim=True) / math.sqrt(self.hidden_size)
        gate = torch.sigmoid(score + self.gate_bias)
        gated_val = gate * self.val_proj(fetched)
        if mask_bool is not None:
            gated_val = gated_val * mask_bool.to(device=gated_val.device, dtype=gated_val.dtype).unsqueeze(-1)

        prev_conv = cache.engram_conv_state if cache is not None else None
        if not has_masked:
            smoothed, new_conv = self.short_conv(gated_val, conv_state=prev_conv, doc_positions=doc_positions)
        else:
            assert mask_bool is not None
            pad_len = self.short_conv.kernel_size - 1
            channels = self.short_conv.channels
            if pad_len == 0 or seq_len == 0:
                smoothed, new_conv = self.short_conv(gated_val, conv_state=prev_conv, doc_positions=doc_positions)
            else:
                cur_buf = (
                    torch.zeros(bsz, channels, pad_len, device=gated_val.device, dtype=gated_val.dtype)
                    if prev_conv is None
                    else prev_conv.to(device=gated_val.device, dtype=gated_val.dtype)
                )
                mask_dev = mask_bool.to(device=gated_val.device)
                windows: list[torch.Tensor] = []
                for t in range(seq_len):
                    xt_t = gated_val[:, t, :].unsqueeze(-1)  # [B, C, 1]
                    win_t = torch.cat([cur_buf, xt_t], dim=-1)  # [B, C, K]
                    windows.append(win_t)
                    cand_buf = win_t[:, :, 1:]
                    cur_buf = torch.where(mask_dev[:, t].view(bsz, 1, 1), cand_buf, cur_buf)
                new_conv = cur_buf.detach()
                win_stack = torch.stack(windows, dim=2)  # [B, C, T, K]
                w_conv = self.short_conv.conv.weight.to(dtype=win_stack.dtype)  # [C, 1, K]
                if doc_positions is not None:
                    dp = doc_positions.to(device=gated_val.device)
                    k_sz = self.short_conv.kernel_size
                    acc = win_stack[:, :, :, k_sz - 1] * w_conv[:, 0, k_sz - 1].view(1, channels, 1)
                    for lag in range(1, k_sz):
                        tap = win_stack[:, :, :, k_sz - 1 - lag]
                        keep = (dp >= lag).to(dtype=tap.dtype).unsqueeze(1)
                        acc = acc + (tap * keep) * w_conv[:, 0, k_sz - 1 - lag].view(1, channels, 1)
                else:
                    acc = (win_stack * w_conv[:, 0, :].view(1, channels, 1, -1)).sum(dim=-1)
                if self.short_conv.conv.bias is not None:
                    acc = acc + self.short_conv.conv.bias.to(dtype=acc.dtype).view(1, channels, 1)
                smoothed = acc.transpose(1, 2)

        if use_cache and cache is not None:
            cache.engram_conv_state = new_conv

        delta = F.silu(smoothed)
        if mask_bool is not None:
            delta = delta * mask_bool.to(device=delta.device, dtype=delta.dtype).unsqueeze(-1)
        return hidden_states + delta


class LoopStepConditioner(nn.Module):
    """Per-recursion lightweight FiLM + low-rank modulation so shared trunk weights specialize."""

    def __init__(self, hidden_size: int, max_recursions: int, rank: int = 16):
        super().__init__()
        self.max_recursions = max_recursions
        self.rank = rank
        self.gamma = nn.Parameter(torch.zeros(max_recursions, hidden_size))
        self.beta = nn.Parameter(torch.zeros(max_recursions, hidden_size))
        if rank > 0:
            self.lora_a = nn.Parameter(torch.randn(max_recursions, hidden_size, rank) * 0.02)
            self.lora_b = nn.Parameter(torch.zeros(max_recursions, rank, hidden_size))

    def forward(self, x: torch.Tensor, loop_idx: int) -> torch.Tensor:
        idx = min(loop_idx, self.max_recursions - 1)
        out = x * (1.0 + self.gamma[idx]) + self.beta[idx]
        if self.rank > 0:
            out = out + torch.matmul(torch.matmul(x, self.lora_a[idx]), self.lora_b[idx])
        return out


SMEAR_GATE_DIMS = 12
SMEAR_GATE_BIAS_INIT = -3.0  # sigmoid(-3) ~ 0.047: the gate starts nearly closed


class SmearGate(nn.Module):
    """Token-shift "smear": ``x_t += scale * sigmoid(w . x_t[:12] + b) * x_{t-1}`` at the embedding output.

    ``scale`` starts at exactly 0 (and the sigmoid starts nearly closed), so a freshly built model computes the same
    function as one without the gate. The previous token of the first position comes from ``prev`` (the KV-cache
    equivalent for generation) or is absent. A position is not smeared when its predecessor is a pad row (``valid``),
    or when it starts a document (``boundary``: intra_doc_mask training, so documents do not leak into each other).
    Parameters are fp32 scalars/vectors; state: none besides the parameters; thread affinity: none.
    """

    def __init__(self, hidden_size: int):
        super().__init__()
        self.gate_dims = min(SMEAR_GATE_DIMS, int(hidden_size))
        self.weight = nn.Parameter(torch.zeros(self.gate_dims, dtype=torch.float32))
        self.bias = nn.Parameter(torch.full((1,), SMEAR_GATE_BIAS_INIT, dtype=torch.float32))
        self.scale = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        for p in (self.weight, self.bias, self.scale):
            p._no_weight_decay = True

    def reset_parameters(self) -> None:
        if self.weight.device.type == "meta":
            return
        with torch.no_grad():
            self.weight.zero_()
            self.bias.fill_(SMEAR_GATE_BIAS_INIT)
            self.scale.zero_()

    def forward(
        self,
        x: torch.Tensor,
        prev: torch.Tensor | None = None,
        boundary: torch.Tensor | None = None,
        valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``x`` [B, T, H]; ``prev`` [B, 1, H] or None; ``boundary`` [B, T] bool (True = first token of a document);
        ``valid`` [B, T] bool/int (False = pad row). Returns ``(smeared x, x[:, -1:] before smearing)``."""
        bsz, seq_len, hidden = x.shape
        first = prev.to(device=x.device, dtype=x.dtype) if prev is not None else x.new_zeros(bsz, 1, hidden)
        prev_x = torch.cat([first, x[:, :-1]], dim=1)
        keep = torch.ones(bsz, seq_len, dtype=torch.bool, device=x.device)
        if prev is None:
            keep[:, 0] = False
        if valid is not None:
            keep[:, 1:] &= valid[:, :-1].to(device=x.device).bool()
        if boundary is not None:
            keep &= ~boundary.to(device=x.device)
        logit = (x[..., : self.gate_dims].float() * self.weight).sum(-1, keepdim=True) + self.bias
        amount = self.scale * torch.sigmoid(logit) * keep.unsqueeze(-1).to(logit.dtype)
        return x + amount.to(x.dtype) * prev_x, x[:, -1:, :].detach()


class UNetSkipGates(nn.Module):
    """One scalar gate per U-Net skip, all exactly 0 at init (fp32, no weight decay)."""

    def __init__(self, num_skips: int):
        super().__init__()
        self.gate = nn.Parameter(torch.zeros(int(num_skips), dtype=torch.float32))
        self.gate._no_weight_decay = True

    def reset_parameters(self) -> None:
        if self.gate.device.type != "meta":
            with torch.no_grad():
                self.gate.zero_()


class OrreryBlock(nn.Module):
    _rocm_fused_ops: bool = False  # runtime-only opt-in, see orrery.fused_rocm_ops.enable_rocm_fused_ops

    def __init__(self, config: OrreryConfig, layer_type: str):
        super().__init__()
        self.layer_type = layer_type
        self.attn_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        if layer_type == "deltanet":
            self.mixer = GatedDeltaNetAttention(config)
        elif layer_type == "gqa":
            self.mixer = GroupedQueryAttention(config)
        else:
            raise ValueError(f"Unknown layer_type: {layer_type!r} (expected 'deltanet' or 'gqa')")
        self.ffn_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.ffn = FlexOlmoMoEFFN(config)
        self.resid_dropout = float(getattr(config, "resid_dropout", 0.0))

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: OrreryCache | None = None,
        slot_idx: int = 0,
        use_cache: bool = False,
        force_recurrent: bool = False,
        cur_mask: torch.Tensor | None = None,
        kv_mask: torch.Tensor | None = None,
        attn_ctx: _AttnForwardCtx | None = None,
        value_embed: torch.Tensor | None = None,
        v_first_in: torch.Tensor | None = None,
        return_v_first: bool = False,
        return_expert_load: bool = False,
        prev_router_logits: torch.Tensor | None = None,
        return_router_logits: bool = False,
    ) -> tuple:
        normed = self.attn_norm(hidden_states)
        v_first_out: torch.Tensor | None = v_first_in
        if self.layer_type == "deltanet":
            mixed = self.mixer(
                normed,
                cache=cache,
                slot_idx=slot_idx,
                use_cache=use_cache,
                force_recurrent=force_recurrent,
                attention_mask=cur_mask,
            )
        else:
            gqa_kwargs = {} if attn_ctx is None else {"attn_ctx": attn_ctx}
            if value_embed is not None:
                gqa_kwargs["value_embed"] = value_embed
            if return_v_first:
                gqa_kwargs["v_first_in"] = v_first_in
                gqa_kwargs["return_v_first"] = True
            gqa_res = self.mixer(
                normed,
                cos=cos,
                sin=sin,
                cache=cache,
                slot_idx=slot_idx,
                use_cache=use_cache,
                attention_mask=kv_mask,
                **gqa_kwargs,
            )
            if return_v_first:
                mixed, v_first_out = gqa_res
            else:
                mixed = gqa_res
        if self.resid_dropout > 0.0:
            mixed = F.dropout(mixed, p=self.resid_dropout, training=self.training)
        if self._rocm_fused_ops:
            rocm_ops = _cached_fused_rocm_ops(optional=True)
            if rocm_ops is not None:
                hidden_states, ffn_in = rocm_ops.fused_residual_rmsnorm(
                    hidden_states, mixed, self.ffn_norm.weight, self.ffn_norm.eps
                )
            else:
                hidden_states = hidden_states + mixed
                ffn_in = self.ffn_norm(hidden_states)
        else:
            hidden_states = hidden_states + mixed
            ffn_in = self.ffn_norm(hidden_states)
        router_logits_out: torch.Tensor | None = None
        ffn_extra_kw: dict[str, Any] = {}
        if prev_router_logits is not None:
            ffn_extra_kw["prev_router_logits"] = prev_router_logits
        if return_router_logits:
            ffn_extra_kw["return_router_logits"] = True
        if return_expert_load and return_router_logits:
            ffn_out, aux_loss, load_vec, router_logits_out = self.ffn(
                ffn_in,
                attention_mask=cur_mask,
                record_expert_load=False,
                return_expert_load=True,
                **ffn_extra_kw,
            )
        elif return_expert_load:
            ffn_out, aux_loss, load_vec = self.ffn(
                ffn_in,
                attention_mask=cur_mask,
                record_expert_load=False,
                return_expert_load=True,
                **ffn_extra_kw,
            )
        elif return_router_logits:
            ffn_out, aux_loss, router_logits_out = self.ffn(
                ffn_in,
                attention_mask=cur_mask,
                **ffn_extra_kw,
            )
            load_vec = None
        else:
            ffn_out, aux_loss = self.ffn(ffn_in, attention_mask=cur_mask, **ffn_extra_kw)
            load_vec = None
        if self.resid_dropout > 0.0:
            ffn_out = F.dropout(ffn_out, p=self.resid_dropout, training=self.training)
        hidden_states = hidden_states + ffn_out
        out_items: list[Any] = [hidden_states, aux_loss]
        if return_v_first:
            out_items.append(v_first_out)
        if return_expert_load:
            out_items.append(load_vec)
        if return_router_logits:
            out_items.append(router_logits_out)
        return tuple(out_items)

    def _forward_partial_checkpoint(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        partial_kind: str,
        slot_idx: int = 0,
        force_recurrent: bool = False,
        cur_mask: torch.Tensor | None = None,
        kv_mask: torch.Tensor | None = None,
        attn_ctx: _AttnForwardCtx | None = None,
        value_embed: torch.Tensor | None = None,
        v_first_in: torch.Tensor | None = None,
        return_v_first: bool = False,
        return_expert_load: bool = False,
        prev_router_logits: torch.Tensor | None = None,
        return_router_logits: bool = False,
    ) -> tuple:
        """Exact non-reentrant partial checkpointing for ``attn_only`` or ``ffn_only``."""
        if partial_kind not in ("attn_only", "ffn_only"):
            raise ValueError(f"partial_kind must be 'attn_only' or 'ffn_only', got {partial_kind!r}")

        def _attn_fn(h: torch.Tensor, vf_in: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
            normed = self.attn_norm(h)
            vf_out: torch.Tensor | None = vf_in
            if self.layer_type == "deltanet":
                mixed_t = self.mixer(
                    normed,
                    cache=None,
                    slot_idx=slot_idx,
                    use_cache=False,
                    force_recurrent=force_recurrent,
                    attention_mask=cur_mask,
                )
            else:
                gqa_kwargs = {} if attn_ctx is None else {"attn_ctx": attn_ctx}
                if value_embed is not None:
                    gqa_kwargs["value_embed"] = value_embed
                if return_v_first:
                    gqa_kwargs["v_first_in"] = vf_in
                    gqa_kwargs["return_v_first"] = True
                gqa_res = self.mixer(
                    normed,
                    cos=cos,
                    sin=sin,
                    cache=None,
                    slot_idx=slot_idx,
                    use_cache=False,
                    attention_mask=kv_mask,
                    **gqa_kwargs,
                )
                if return_v_first:
                    mixed_t, vf_out = gqa_res
                else:
                    mixed_t = gqa_res
            if self.resid_dropout > 0.0:
                mixed_t = F.dropout(mixed_t, p=self.resid_dropout, training=self.training)
            vf_ret = h.new_zeros(()) if vf_out is None else vf_out
            return mixed_t, vf_ret

        if partial_kind == "attn_only":
            mixed, vf_ret = torch.utils.checkpoint.checkpoint(
                _attn_fn, hidden_states, v_first_in, use_reentrant=False
            )
            v_first_out: torch.Tensor | None = vf_ret if return_v_first else v_first_in
        else:
            mixed, vf_ret = _attn_fn(hidden_states, v_first_in)
            v_first_out = vf_ret if return_v_first else v_first_in

        if self._rocm_fused_ops:
            rocm_ops = _cached_fused_rocm_ops(optional=True)
            if rocm_ops is not None:
                hidden_states, ffn_in = rocm_ops.fused_residual_rmsnorm(
                    hidden_states, mixed, self.ffn_norm.weight, self.ffn_norm.eps
                )
            else:
                hidden_states = hidden_states + mixed
                ffn_in = self.ffn_norm(hidden_states)
        else:
            hidden_states = hidden_states + mixed
            ffn_in = self.ffn_norm(hidden_states)

        def _ffn_fn(
            h_in: torch.Tensor, prev_rl: torch.Tensor | None
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            ffn_extra_kw: dict[str, Any] = {}
            if prev_rl is not None:
                ffn_extra_kw["prev_router_logits"] = prev_rl
            if return_router_logits:
                ffn_extra_kw["return_router_logits"] = True
            rl_out: torch.Tensor | None = None
            lv_out: torch.Tensor | None = None
            if return_expert_load and return_router_logits:
                out_f, aux_f, lv_out, rl_out = self.ffn(
                    h_in,
                    attention_mask=cur_mask,
                    record_expert_load=False,
                    return_expert_load=True,
                    **ffn_extra_kw,
                )
            elif return_expert_load:
                out_f, aux_f, lv_out = self.ffn(
                    h_in,
                    attention_mask=cur_mask,
                    record_expert_load=False,
                    return_expert_load=True,
                    **ffn_extra_kw,
                )
            elif return_router_logits:
                out_f, aux_f, rl_out = self.ffn(
                    h_in,
                    attention_mask=cur_mask,
                    **ffn_extra_kw,
                )
            else:
                out_f, aux_f = self.ffn(h_in, attention_mask=cur_mask, **ffn_extra_kw)
            if self.resid_dropout > 0.0:
                out_f = F.dropout(out_f, p=self.resid_dropout, training=self.training)
            aux_ret = h_in.new_zeros(()) if aux_f is None else aux_f
            lv_ret = h_in.new_zeros(()) if lv_out is None else lv_out
            rl_ret = h_in.new_zeros(()) if rl_out is None else rl_out
            return out_f, aux_ret, lv_ret, rl_ret

        if partial_kind == "ffn_only":
            ffn_out, aux_loss, lv_ret, rl_ret = torch.utils.checkpoint.checkpoint(
                _ffn_fn, ffn_in, prev_router_logits, use_reentrant=False
            )
        else:
            ffn_out, aux_loss, lv_ret, rl_ret = _ffn_fn(ffn_in, prev_router_logits)

        hidden_states = hidden_states + ffn_out
        out_items: list[Any] = [hidden_states, aux_loss]
        if return_v_first:
            out_items.append(v_first_out)
        if return_expert_load:
            out_items.append(lv_ret)
        if return_router_logits:
            out_items.append(rl_ret)
        return tuple(out_items)


def unwrap_compiled_model(model: nn.Module) -> nn.Module:
    """Unwrap a torch.compile-wrapped model and any compiled submodules in-place."""
    while hasattr(model, "_orig_mod"):
        model = model._orig_mod

    def _unwrap_children(mod: nn.Module):
        for child_name, child in list(mod._modules.items()):
            if child is None:
                continue
            while hasattr(child, "_orig_mod"):
                child = child._orig_mod
            mod._modules[child_name] = child
            _unwrap_children(child)

    _unwrap_children(model)
    return model


GRAD_CHECKPOINT_MODES: tuple[str, ...] = ("full", "sac")


def parse_layer_range_spec(raw: str, *, flag_name: str = "layers") -> list[int]:
    """Parse ASCII zero-based stack layer range specs such as ``'1-14'`` or ``'0,2,4-10'``.

    Fails closed on empty strings, whitespace-only segments, non-ASCII characters,
    negative/reversed ranges, malformed hyphenation, and duplicate indices.
    """
    if not isinstance(raw, str):
        raise ValueError(f"{flag_name} must be a string range spec, got {type(raw).__name__}")
    text = raw.strip()
    if not text:
        raise ValueError(f"{flag_name} must be a non-empty layer range spec")
    out: list[int] = []
    seen: set[int] = set()
    for part in text.split(","):
        tok = part.strip()
        if not tok or not tok.isascii():
            raise ValueError(f"Invalid {flag_name} segment {part!r} in {raw!r}")
        if "-" in tok:
            bounds = tok.split("-")
            if len(bounds) != 2:
                raise ValueError(f"Invalid range {tok!r} in {flag_name}: {raw!r}")
            lo_s, hi_s = bounds[0].strip(), bounds[1].strip()
            if not (lo_s and hi_s and lo_s.isdecimal() and hi_s.isdecimal()):
                raise ValueError(f"Invalid range bounds {tok!r} in {flag_name}: {raw!r}")
            if len(lo_s) > 6 or len(hi_s) > 6:
                raise ValueError(f"Range bound exceeds 6-digit limit {tok!r} in {flag_name}: {raw!r}")
            lo, hi = int(lo_s), int(hi_s)
            if lo > 4096 or hi > 4096 or (hi - lo) > 4096:
                raise ValueError(f"Range {tok!r} exceeds max index/span 4096 in {flag_name}: {raw!r}")
            if hi < lo:
                raise ValueError(f"Reversed range {tok!r} in {flag_name}: {raw!r}")
            seq = range(lo, hi + 1)
        else:
            if not tok.isdecimal():
                raise ValueError(f"Invalid layer index {tok!r} in {flag_name}: {raw!r}")
            if len(tok) > 6:
                raise ValueError(f"Layer index exceeds 6-digit limit {tok!r} in {flag_name}: {raw!r}")
            idx_val = int(tok)
            if idx_val > 4096:
                raise ValueError(f"Layer index {idx_val} exceeds max 4096 in {flag_name}: {raw!r}")
            seq = (idx_val,)
        for idx in seq:
            if idx in seen:
                raise ValueError(f"Duplicate layer index {idx} in {flag_name}: {raw!r}")
            seen.add(idx)
            out.append(idx)
    return out


def _build_sac_save_ops() -> frozenset[Any]:
    """Ops whose forward outputs Op-Level SAC saves (GEMMs + attention); cheap elementwise ops recompute."""
    ops: set[Any] = {
        torch.ops.aten.mm.default,
        torch.ops.aten.addmm.default,
        torch.ops.aten.bmm.default,
    }
    for name in (
        "_scaled_mm",
        "_scaled_dot_product_flash_attention",
        "_scaled_dot_product_flash_attention_for_cpu",
        "_scaled_dot_product_efficient_attention",
        "_scaled_dot_product_cudnn_attention",
        "_scaled_dot_product_attention_math",
        "_scaled_dot_product_attention_math_for_mps",
        "_scaled_dot_product_fused_attention_overrideable",
        "_flash_attention_forward",
        "_efficient_attention_forward",
    ):
        pkt = getattr(torch.ops.aten, name, None)
        if pkt is not None and hasattr(pkt, "default"):
            ops.add(pkt.default)
    higher_order = getattr(torch.ops, "higher_order", None)
    flex_hop = getattr(higher_order, "flex_attention", None) if higher_order is not None else None
    if flex_hop is not None:
        ops.add(flex_hop)
    return frozenset(ops)


_SAC_SAVE_OPS: frozenset[Any] = _build_sac_save_ops()


def _sac_policy_fn(ctx, op, *args, **kwargs):
    policy = torch.utils.checkpoint.CheckpointPolicy
    if op in _SAC_SAVE_OPS:
        return policy.MUST_SAVE
    return policy.PREFER_RECOMPUTE


def _sac_context_fn():
    return torch.utils.checkpoint.create_selective_checkpoint_contexts(_sac_policy_fn)


def _gqa_layer_prefixes(config: Any) -> set[str]:
    """Return all GQA block prefixes (with and without ``model.`` prefix) so DeltaNet ``qkv_proj`` is never touched."""
    prefixes: set[str] = set()
    for group in ("prelude", "trunk", "coda"):
        layer_types = getattr(config, f"{group}_layer_types", None)
        if layer_types is None and isinstance(config, dict):
            layer_types = config.get(f"{group}_layer_types")
        for idx, lt in enumerate(layer_types or ()):
            if str(lt) == "gqa":
                prefixes.add(f"{group}.{idx}")
                prefixes.add(f"model.{group}.{idx}")
    return prefixes


def _cfg_int(config: Any, key: str, default: int | None = None) -> int:
    val = config.get(key) if isinstance(config, dict) else getattr(config, key, None)
    if val is None:
        if default is None:
            raise ValueError(f"Config is missing required integer field {key!r}")
        return int(default)
    return int(val)


def unfuse_projection_state_dict(
    state_dict: dict[str, torch.Tensor], config: Any
) -> dict[str, torch.Tensor]:
    """Convert fused GQA ``mixer.qkv_proj.weight`` and SwiGLU ``gate_up_proj.weight`` to canonical unfused keys.

    DeltaNet ``mixer.qkv_proj.weight`` is never in the GQA prefix set and passes through untouched. All newly
    sliced tensors are contiguous clones (no shared storage aliases for safetensors); unmodified tensors keep
    their exact object identity (preserving tied ``lm_head.weight`` / ``model.embed_tokens.weight``).
    """
    hidden = _cfg_int(config, "hidden_size")
    heads = _cfg_int(config, "num_attention_heads")
    kv_heads = _cfg_int(config, "num_key_value_heads")
    head_dim = _cfg_int(config, "head_dim", hidden // heads)
    q_dim = heads * head_dim
    kv_dim = kv_heads * head_dim
    gqa_prefixes = _gqa_layer_prefixes(config)

    out: dict[str, torch.Tensor] = {}
    for key, tensor in state_dict.items():
        if key.endswith(".mixer.qkv_proj.weight"):
            prefix = key[: -len(".mixer.qkv_proj.weight")]
            if prefix in gqa_prefixes:
                q_k = f"{prefix}.mixer.q_proj.weight"
                k_k = f"{prefix}.mixer.k_proj.weight"
                v_k = f"{prefix}.mixer.v_proj.weight"
                if any(k in state_dict for k in (q_k, k_k, v_k)):
                    raise ValueError(f"Ambiguous state_dict: both {key!r} and unfused Q/K/V keys exist")
                expected = (q_dim + 2 * kv_dim, hidden)
                if tuple(tensor.shape) != expected:
                    raise ValueError(f"Tensor {key!r} has shape {tuple(tensor.shape)}, expected {expected}")
                q_t, k_t, v_t = tensor.split((q_dim, kv_dim, kv_dim), dim=0)
                out[q_k] = q_t.contiguous().clone()
                out[k_k] = k_t.contiguous().clone()
                out[v_k] = v_t.contiguous().clone()
                continue
        if key.endswith(".gate_up_proj.weight"):
            base = key[: -len("gate_up_proj.weight")]
            g_k = base + "gate_proj.weight"
            u_k = base + "up_proj.weight"
            if g_k in state_dict or u_k in state_dict:
                raise ValueError(f"Ambiguous state_dict: both {key!r} and unfused gate/up keys exist")
            if tensor.ndim != 2 or tensor.shape[0] % 2 != 0 or tensor.shape[1] != hidden:
                raise ValueError(
                    f"Tensor {key!r} has invalid fused gate_up shape {tuple(tensor.shape)} (hidden={hidden})"
                )
            g_t, u_t = tensor.chunk(2, dim=0)
            out[g_k] = g_t.contiguous().clone()
            out[u_k] = u_t.contiguous().clone()
            continue
        out[key] = tensor
    return out


def fuse_projection_state_dict(
    state_dict: dict[str, torch.Tensor], config: Any
) -> dict[str, torch.Tensor]:
    """Convert unfused GQA Q/K/V and SwiGLU gate/up state_dict entries into fused ``qkv_proj`` / ``gate_up_proj``."""
    gqa_prefixes = _gqa_layer_prefixes(config)
    consumed: set[str] = set()
    out: dict[str, torch.Tensor] = {}

    for prefix in sorted(gqa_prefixes):
        q_k = f"{prefix}.mixer.q_proj.weight"
        k_k = f"{prefix}.mixer.k_proj.weight"
        v_k = f"{prefix}.mixer.v_proj.weight"
        qkv_k = f"{prefix}.mixer.qkv_proj.weight"
        if q_k in state_dict and k_k in state_dict and v_k in state_dict and qkv_k not in state_dict:
            out[qkv_k] = torch.cat([state_dict[q_k], state_dict[k_k], state_dict[v_k]], dim=0).contiguous()
            consumed.update((q_k, k_k, v_k))

    for key in list(state_dict.keys()):
        if key.endswith(".gate_proj.weight"):
            base = key[: -len("gate_proj.weight")]
            u_k = base + "up_proj.weight"
            gu_k = base + "gate_up_proj.weight"
            if u_k in state_dict and gu_k not in state_dict:
                out[gu_k] = torch.cat([state_dict[key], state_dict[u_k]], dim=0).contiguous()
                consumed.update((key, u_k))

    for key, tensor in state_dict.items():
        if key not in consumed and key not in out:
            out[key] = tensor
    return out


def _extract_pickle_keys_safe(pkl_bytes: bytes) -> list[str]:
    """Extract ONLY root state-dict string keys via a bounded, non-executing pickletools stack parser.

    Supports root ``dict`` and ``collections.OrderedDict`` containers (including memoized string keys)
    across pickle protocols 0-5. Dict values and nested containers are ignored so a fused-looking
    string stored solely as a value or nested key cannot false-positive. Fails closed on malformed,
    truncated, oversized, or unsupported root structures. Never executes pickle callables.
    """
    import pickletools as _pickletools

    _max_ops = 1_500_000
    _max_memo = 500_000
    _max_stack = 250_000
    _max_dict_keys = 250_000

    _opaque = object()
    _mark = object()
    _global_dict = object()
    _global_ordered_dict = object()

    class _DictBox:
        __slots__ = ("keys", "is_ordered_dict")

        def __init__(self, *, is_ordered_dict: bool = False) -> None:
            self.keys: list[str] = []
            self.is_ordered_dict = bool(is_ordered_dict)

    class _SeqBox:
        __slots__ = ("items",)

        def __init__(self, items: list[Any] | None = None) -> None:
            self.items: list[Any] = [] if items is None else items

    stack: list[Any] = []
    memo: dict[int, Any] = {}
    total_entries_scanned = 0
    saw_stop = False

    def _check_stack_cap() -> None:
        if len(stack) > _max_stack:
            raise ValueError("Pickle metadata exceeds stack bound")

    def _pop() -> Any:
        if not stack:
            raise ValueError("Malformed pickle metadata: stack underflow")
        val = stack.pop()
        if val is _mark:
            raise ValueError("Malformed pickle metadata: unexpected MARK")
        return val

    def _pop_to_mark() -> list[Any]:
        for idx in range(len(stack) - 1, -1, -1):
            if stack[idx] is _mark:
                items = stack[idx + 1 :]
                del stack[idx:]
                return items
        raise ValueError("Malformed pickle metadata: missing MARK")

    def _add_dict_key(box: _DictBox, key: Any) -> None:
        nonlocal total_entries_scanned
        total_entries_scanned += 1
        if total_entries_scanned > _max_dict_keys:
            raise ValueError("Pickle metadata exceeds dict entry bound")
        if isinstance(key, str):
            box.keys.append(key)

    def _build_dict_from_ctor_args(args_obj: Any, *, is_ordered_dict: bool = False) -> _DictBox:
        if not isinstance(args_obj, _SeqBox):
            raise ValueError("Unsupported pickle dict/OrderedDict constructor args")
        if len(args_obj.items) == 0:
            return _DictBox(is_ordered_dict=is_ordered_dict)
        if len(args_obj.items) == 1:
            first = args_obj.items[0]
            if isinstance(first, _DictBox):
                box = _DictBox(is_ordered_dict=is_ordered_dict)
                for k in first.keys:
                    _add_dict_key(box, k)
                return box
            if isinstance(first, _SeqBox):
                box = _DictBox(is_ordered_dict=is_ordered_dict)
                for pair in first.items:
                    if not isinstance(pair, _SeqBox) or len(pair.items) != 2:
                        raise ValueError("Unsupported pickle dict/OrderedDict item pair")
                    _add_dict_key(box, pair.items[0])
                return box
        raise ValueError("Unsupported pickle dict/OrderedDict constructor argument shape")

    def _is_dict_ctor(obj: Any) -> bool:
        return obj is _global_dict or obj is _global_ordered_dict

    def _classify_global(module: str, name: str) -> Any:
        if module == "collections" and name == "OrderedDict":
            return _global_ordered_dict
        if module == "builtins" and name == "dict":
            return _global_dict
        return _opaque

    def _memo_index(raw_arg: Any) -> int:
        if isinstance(raw_arg, bool):
            raise ValueError("Malformed pickle memo index")
        if isinstance(raw_arg, int):
            idx = raw_arg
        elif isinstance(raw_arg, str) and raw_arg.isascii() and raw_arg.isdigit():
            idx = int(raw_arg)
        else:
            raise ValueError(f"Malformed pickle memo index: {raw_arg!r}")
        if idx < 0:
            raise ValueError("Malformed pickle negative memo index")
        return idx

    def _memo_store(idx: int, val: Any) -> None:
        if idx not in memo and len(memo) >= _max_memo:
            raise ValueError("Pickle metadata exceeds memo bound")
        memo[idx] = val

    op_count = 0
    for opcode, arg, _pos in _pickletools.genops(pkl_bytes):
        op_count += 1
        if op_count > _max_ops:
            raise ValueError("Pickle metadata exceeds opcode bound")
        name = opcode.name
        if name in ("PROTO", "FRAME"):
            continue
        if name == "STOP":
            saw_stop = True
            break
        if name == "MARK":
            stack.append(_mark)
            _check_stack_cap()
        elif name in ("SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE"):
            if not isinstance(arg, str):
                raise ValueError(f"Malformed pickle unicode literal for {name}")
            stack.append(arg)
            _check_stack_cap()
        elif name in (
            "NONE", "NEWTRUE", "NEWFALSE",
            "INT", "BININT", "BININT1", "BININT2",
            "LONG", "LONG1", "LONG4",
            "FLOAT", "BINFLOAT",
            "STRING", "BINSTRING", "SHORT_BINSTRING",
            "BINBYTES", "SHORT_BINBYTES", "BINBYTES8", "BYTEARRAY8",
            "EMPTY_SET", "PERSID", "NEXT_BUFFER",
        ):
            stack.append(_opaque)
            _check_stack_cap()
        elif name == "BINPERSID":
            _pop()
            stack.append(_opaque)
        elif name == "READONLY_BUFFER":
            if not stack or stack[-1] is _mark:
                raise ValueError("Malformed pickle metadata: READONLY_BUFFER underflow")
        elif name == "POP":
            if not stack:
                raise ValueError("Malformed pickle metadata: POP underflow")
            stack.pop()
        elif name == "POP_MARK":
            _pop_to_mark()
        elif name == "DUP":
            if not stack or stack[-1] is _mark:
                raise ValueError("Malformed pickle metadata: DUP underflow")
            stack.append(stack[-1])
            _check_stack_cap()
        elif name == "MEMOIZE":
            if not stack or stack[-1] is _mark:
                raise ValueError("Malformed pickle metadata: MEMOIZE underflow")
            _memo_store(len(memo), stack[-1])
        elif name in ("PUT", "BINPUT", "LONG_BINPUT"):
            if not stack or stack[-1] is _mark:
                raise ValueError(f"Malformed pickle metadata: {name} underflow")
            _memo_store(_memo_index(arg), stack[-1])
        elif name in ("GET", "BINGET", "LONG_BINGET"):
            idx = _memo_index(arg)
            if idx not in memo:
                raise ValueError(f"Malformed pickle metadata: missing memo entry {idx}")
            stack.append(memo[idx])
            _check_stack_cap()
        elif name == "GLOBAL":
            if not isinstance(arg, str):
                raise ValueError("Malformed pickle GLOBAL arg")
            parts = arg.split()
            if len(parts) != 2:
                raise ValueError("Malformed pickle GLOBAL target")
            stack.append(_classify_global(parts[0], parts[1]))
            _check_stack_cap()
        elif name == "STACK_GLOBAL":
            gname = _pop()
            gmod = _pop()
            if not isinstance(gmod, str) or not isinstance(gname, str):
                raise ValueError("Malformed pickle STACK_GLOBAL target")
            stack.append(_classify_global(gmod, gname))
            _check_stack_cap()
        elif name == "EMPTY_DICT":
            stack.append(_DictBox())
            _check_stack_cap()
        elif name == "DICT":
            items = _pop_to_mark()
            if len(items) % 2 != 0:
                raise ValueError("Malformed pickle DICT: odd item count")
            box = _DictBox()
            for i in range(0, len(items), 2):
                _add_dict_key(box, items[i])
            stack.append(box)
            _check_stack_cap()
        elif name == "SETITEM":
            _val = _pop()
            key = _pop()
            if not stack or stack[-1] is _mark:
                raise ValueError("Malformed pickle SETITEM: missing target")
            if isinstance(stack[-1], _DictBox):
                _add_dict_key(stack[-1], key)
        elif name == "SETITEMS":
            items = _pop_to_mark()
            if len(items) % 2 != 0:
                raise ValueError("Malformed pickle SETITEMS: odd item count")
            if not stack or stack[-1] is _mark:
                raise ValueError("Malformed pickle SETITEMS: missing target")
            if isinstance(stack[-1], _DictBox):
                target = stack[-1]
                for i in range(0, len(items), 2):
                    _add_dict_key(target, items[i])
        elif name == "EMPTY_TUPLE" or name == "EMPTY_LIST":
            stack.append(_SeqBox())
            _check_stack_cap()
        elif name == "TUPLE1":
            stack.append(_SeqBox([_pop()]))
        elif name == "TUPLE2":
            b = _pop()
            a = _pop()
            stack.append(_SeqBox([a, b]))
        elif name == "TUPLE3":
            c = _pop()
            b = _pop()
            a = _pop()
            stack.append(_SeqBox([a, b, c]))
        elif name in ("TUPLE", "LIST"):
            stack.append(_SeqBox(_pop_to_mark()))
            _check_stack_cap()
        elif name == "APPEND":
            item = _pop()
            if not stack or stack[-1] is _mark:
                raise ValueError("Malformed pickle APPEND: missing target")
            if isinstance(stack[-1], _SeqBox):
                stack[-1].items.append(item)
        elif name == "APPENDS":
            items = _pop_to_mark()
            if not stack or stack[-1] is _mark:
                raise ValueError("Malformed pickle APPENDS: missing target")
            if isinstance(stack[-1], _SeqBox):
                stack[-1].items.extend(items)
        elif name == "FROZENSET":
            _pop_to_mark()
            stack.append(_opaque)
            _check_stack_cap()
        elif name == "ADDITEMS":
            _pop_to_mark()
            if not stack or stack[-1] is _mark:
                raise ValueError("Malformed pickle ADDITEMS: missing target")
        elif name == "REDUCE":
            args_obj = _pop()
            ctor = _pop()
            if _is_dict_ctor(ctor):
                stack.append(_build_dict_from_ctor_args(args_obj, is_ordered_dict=(ctor is _global_ordered_dict)))
            else:
                stack.append(_opaque)
        elif name == "NEWOBJ":
            args_obj = _pop()
            cls_obj = _pop()
            if _is_dict_ctor(cls_obj):
                stack.append(_build_dict_from_ctor_args(args_obj, is_ordered_dict=(cls_obj is _global_ordered_dict)))
            else:
                stack.append(_opaque)
        elif name == "NEWOBJ_EX":
            _kwargs = _pop()
            _args = _pop()
            cls_obj = _pop()
            if _is_dict_ctor(cls_obj):
                raise ValueError("Unsupported pickle NEWOBJ_EX dict/OrderedDict construction")
            stack.append(_opaque)
        elif name == "OBJ":
            items = _pop_to_mark()
            if not items:
                raise ValueError("Malformed pickle OBJ: missing class")
            if _is_dict_ctor(items[0]):
                if len(items) != 1:
                    raise ValueError("Unsupported pickle OBJ dict/OrderedDict constructor args")
                stack.append(_DictBox(is_ordered_dict=(items[0] is _global_ordered_dict)))
            else:
                stack.append(_opaque)
        elif name == "INST":
            items = _pop_to_mark()
            if not isinstance(arg, str):
                raise ValueError("Malformed pickle INST arg")
            parts = arg.split()
            if len(parts) != 2:
                raise ValueError("Malformed pickle INST target")
            cls_obj = _classify_global(parts[0], parts[1])
            if _is_dict_ctor(cls_obj):
                if items:
                    raise ValueError("Unsupported pickle INST dict/OrderedDict constructor args")
                stack.append(_DictBox(is_ordered_dict=(cls_obj is _global_ordered_dict)))
            else:
                stack.append(_opaque)
        elif name == "BUILD":
            state = _pop()
            if not stack or stack[-1] is _mark:
                raise ValueError("Malformed pickle BUILD: missing target")
            if isinstance(stack[-1], _DictBox):
                if not stack[-1].is_ordered_dict:
                    raise ValueError("Unsupported pickle BUILD on root dict")
                valid_state = isinstance(state, _DictBox) or (
                    isinstance(state, _SeqBox)
                    and len(state.items) == 2
                    and state.items[0] is _opaque
                    and isinstance(state.items[1], _DictBox)
                )
                if not valid_state:
                    raise ValueError("Unsupported pickle BUILD state on root OrderedDict")
        else:
            raise ValueError(f"Unsupported pickle opcode in metadata: {name}")

    if not saw_stop:
        raise ValueError("Malformed pickle metadata: missing STOP opcode")
    if len(stack) != 1 or stack[0] is _mark:
        raise ValueError("Malformed pickle metadata: invalid final stack state")
    if not isinstance(stack[0], _DictBox):
        raise ValueError("Unsupported pickle root structure: expected dict or collections.OrderedDict")
    return list(stack[0].keys)


def _validate_confined_checkpoint_shard(
    ckpt_dir: Path,
    shard_name: str,
    *,
    label: str = "checkpoint shard",
    require_exists: bool = False,
) -> str:
    """Validate that ``shard_name`` is a plain local basename confined inside ``ckpt_dir`` without symlinks/reparse."""
    import stat as _stat

    _assert_no_symlink_or_reparse_chain(ckpt_dir, label="checkpoint directory")
    if (
        not isinstance(shard_name, str)
        or not shard_name
        or shard_name in (".", "..")
        or any(ch in shard_name for ch in ("/", "\\", ":", "\x00"))
        or Path(shard_name).name != shard_name
    ):
        raise ValueError(f"Unsafe {label} name: {shard_name!r}")
    ckpt_real = os.path.realpath(str(ckpt_dir))
    ckpt_pfx = ckpt_real if ckpt_real.endswith(os.sep) else (ckpt_real + os.sep)
    ckpt_pfx_nc = os.path.normcase(ckpt_pfx)
    raw_abs = os.path.abspath(os.path.join(ckpt_real, shard_name))
    if not raw_abs.startswith(ckpt_pfx) or not os.path.normcase(raw_abs).startswith(ckpt_pfx_nc):
        raise ValueError(f"{label} escapes checkpoint directory: {shard_name!r}")
    reparse_flag = int(getattr(_stat, "FILE_ATTRIBUTE_REPARSE_POINT", _FILE_ATTRIBUTE_REPARSE_POINT))
    if os.path.lexists(raw_abs):
        st = os.lstat(raw_abs)
        if _stat.S_ISLNK(st.st_mode) or bool(int(getattr(st, "st_file_attributes", 0) or 0) & reparse_flag):
            raise ValueError(f"Refusing symlink/reparse {label}: {shard_name!r}")
        if not _stat.S_ISREG(st.st_mode):
            raise ValueError(f"{label} is not a regular file: {shard_name!r}")
    elif require_exists:
        raise FileNotFoundError(f"Missing {label}: {raw_abs}")
    shard_real = os.path.realpath(raw_abs)
    if (
        not shard_real.startswith(ckpt_pfx)
        or not os.path.normcase(shard_real).startswith(ckpt_pfx_nc)
        or os.path.normcase(os.path.dirname(shard_real)) != os.path.normcase(ckpt_real)
    ):
        raise ValueError(f"{label} resolves outside checkpoint directory: {shard_name!r}")
    return shard_real


def _open_confined_regular_fd(
    ckpt_dir: Path,
    filename: str,
    *,
    label: str,
    max_bytes: int | None = None,
) -> tuple[int, str, os.stat_result]:
    """Open a confined regular file inside ``ckpt_dir`` rejecting links/reparse points and verifying fd identity."""
    import stat as _stat

    _rd_flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    _assert_no_symlink_or_reparse_chain(ckpt_dir, label="checkpoint directory")
    ckpt_real = os.path.realpath(str(ckpt_dir))
    ckpt_pfx = ckpt_real if ckpt_real.endswith(os.sep) else (ckpt_real + os.sep)
    ckpt_pfx_nc = os.path.normcase(ckpt_pfx)
    file_real = _validate_confined_checkpoint_shard(
        ckpt_dir, filename, label=label, require_exists=True
    )
    if (
        not file_real.startswith(ckpt_pfx)
        or not os.path.normcase(file_real).startswith(ckpt_pfx_nc)
        or os.path.normcase(os.path.dirname(file_real)) != os.path.normcase(ckpt_real)
    ):
        raise ValueError(f"{label} resolves outside checkpoint root {ckpt_real}: {filename!r}")
    raw_abs = os.path.abspath(os.path.join(ckpt_real, filename))
    if not raw_abs.startswith(ckpt_pfx) or not os.path.normcase(raw_abs).startswith(ckpt_pfx_nc):
        raise ValueError(f"{label} escapes checkpoint root {ckpt_real}: {filename!r}")
    reparse_flag = int(getattr(_stat, "FILE_ATTRIBUTE_REPARSE_POINT", _FILE_ATTRIBUTE_REPARSE_POINT))
    lstat_before = os.lstat(raw_abs)
    if _stat.S_ISLNK(lstat_before.st_mode) or bool(int(getattr(lstat_before, "st_file_attributes", 0) or 0) & reparse_flag):
        raise ValueError(f"Refusing symlink/reparse {label}: {filename!r}")
    if not _stat.S_ISREG(lstat_before.st_mode):
        raise ValueError(f"{label} is not a regular file: {filename!r}")
    fd = os.open(file_real, _rd_flags)
    try:
        fstat_opened = os.fstat(fd)
        if not _stat.S_ISREG(fstat_opened.st_mode):
            raise ValueError(f"{label} is not a regular file: {filename!r}")
        if (fstat_opened.st_dev, fstat_opened.st_ino, fstat_opened.st_size) != (
            lstat_before.st_dev,
            lstat_before.st_ino,
            lstat_before.st_size,
        ):
            raise ValueError(f"{label} changed during confined open: {filename!r}")
        if max_bytes is not None and int(fstat_opened.st_size) > max_bytes:
            raise ValueError(f"{label} ({fstat_opened.st_size} bytes) exceeds cap ({max_bytes}): {filename!r}")
    except BaseException:
        os.close(fd)
        raise
    return fd, file_real, fstat_opened


def _read_confined_bounded_bytes(
    ckpt_dir: Path,
    filename: str,
    *,
    label: str,
    max_bytes: int,
) -> bytes:
    """Read an entire confined regular file inside ``ckpt_dir`` through a verified fd with a hard byte cap."""
    fd, _file_real, st_open = _open_confined_regular_fd(
        ckpt_dir, filename, label=label, max_bytes=max_bytes
    )
    try:
        expected_size = int(st_open.st_size)
        with os.fdopen(fd, "rb", closefd=False) as fh:
            data = fh.read(max_bytes + 1)
        st_after = os.fstat(fd)
        if len(data) > max_bytes or len(data) != expected_size or (
            st_after.st_dev,
            st_after.st_ino,
            st_after.st_size,
        ) != (st_open.st_dev, st_open.st_ino, st_open.st_size):
            raise ValueError(f"{label} changed or exceeded cap during read: {filename!r}")
        return data
    finally:
        os.close(fd)


def _checkpoint_dir_has_fused_keys(ckpt_dir: Path) -> bool:
    """Cheap header-only, zero-mmap check: True iff a local checkpoint dir holds fused qkv_proj or gate_up_proj."""
    import stat as _stat
    import zipfile as _zipfile

    _max_header_bytes = 16 * 1024 * 1024
    _rd_flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)

    if not os.path.lexists(ckpt_dir):
        return False
    _assert_no_symlink_or_reparse_chain(ckpt_dir, label="checkpoint directory")
    cbase = os.path.normcase(os.path.realpath(str(ckpt_dir)))
    cpfx = cbase if cbase.endswith(os.sep) else cbase + os.sep

    cfg_path = ckpt_dir / "config.json"
    if not os.path.lexists(cfg_path):
        return False
    _assert_no_symlink_or_reparse_chain(cfg_path, label="checkpoint config.json")
    cfg_real = os.path.normcase(os.path.realpath(str(cfg_path)))
    if not cfg_real.startswith(cpfx) or os.path.dirname(cfg_real) != cbase:
        raise ValueError(f"Checkpoint config.json resolves outside {cbase}")
    cfg_fd = os.open(cfg_real, _rd_flags)
    try:
        cfg_st = os.fstat(cfg_fd)
        if not _stat.S_ISREG(cfg_st.st_mode):
            raise ValueError(f"Checkpoint config.json is not a regular file: {cfg_path}")
        if int(cfg_st.st_size) > _max_header_bytes:
            raise ValueError(f"Checkpoint config.json exceeds 16 MiB cap: {cfg_path}")
        with os.fdopen(cfg_fd, "rb", closefd=False) as cfg_fh:
            cfg_bytes = cfg_fh.read(_max_header_bytes + 1)
    finally:
        os.close(cfg_fd)
    if len(cfg_bytes) > _max_header_bytes:
        raise ValueError(f"Checkpoint config.json exceeds 16 MiB cap: {cfg_path}")
    try:
        cfg_dict = json.loads(cfg_bytes.decode("utf-8"))
    except Exception:
        return False
    if not isinstance(cfg_dict, dict):
        return False

    gqa_prefixes = _gqa_layer_prefixes(cfg_dict)
    keys: list[str] = []
    index_path = ckpt_dir / "model.safetensors.index.json"
    single_st = ckpt_dir / "model.safetensors"
    single_bin = ckpt_dir / "pytorch_model.bin"
    if os.path.lexists(index_path):
        _assert_no_symlink_or_reparse_chain(index_path, label="checkpoint index")
        idx_real = os.path.normcase(os.path.realpath(str(index_path)))
        if not idx_real.startswith(cpfx) or os.path.dirname(idx_real) != cbase:
            raise ValueError(f"Checkpoint index resolves outside {cbase}")
        idx_fd = os.open(idx_real, _rd_flags)
        try:
            idx_st = os.fstat(idx_fd)
            if not _stat.S_ISREG(idx_st.st_mode):
                raise ValueError(f"Checkpoint index is not a regular file: {index_path}")
            if int(idx_st.st_size) > _max_header_bytes:
                raise ValueError(f"Checkpoint index exceeds 16 MiB cap: {index_path}")
            with os.fdopen(idx_fd, "rb", closefd=False) as idx_fh:
                idx_bytes = idx_fh.read(_max_header_bytes + 1)
        finally:
            os.close(idx_fd)
        if len(idx_bytes) > _max_header_bytes:
            raise ValueError(f"Checkpoint index exceeds 16 MiB cap: {index_path}")
        try:
            idx = json.loads(idx_bytes.decode("utf-8"))
        except Exception as exc:
            raise ValueError(f"Malformed checkpoint index JSON in {index_path}: {exc}") from exc
        if not isinstance(idx, dict):
            raise ValueError(f"Invalid checkpoint index root in {index_path}: expected dict")
        weight_map = idx.get("weight_map")
        if weight_map is not None:
            if not isinstance(weight_map, dict):
                raise ValueError(f"Invalid checkpoint index weight_map in {index_path}: expected dict")
            seen_shards: set[str] = set()
            for wm_key, wm_shard in weight_map.items():
                if not isinstance(wm_key, str) or not isinstance(wm_shard, str):
                    raise ValueError(f"Invalid checkpoint index weight_map entry in {index_path}")
                if wm_shard not in seen_shards:
                    _validate_confined_checkpoint_shard(
                        ckpt_dir, wm_shard, label="indexed checkpoint shard", require_exists=False
                    )
                    seen_shards.add(wm_shard)
            keys = list(weight_map.keys())
        else:
            keys = []
    elif os.path.lexists(single_st):
        _assert_no_symlink_or_reparse_chain(single_st, label="checkpoint safetensors")
        st_real = os.path.normcase(os.path.realpath(str(single_st)))
        if not st_real.startswith(cpfx) or os.path.dirname(st_real) != cbase:
            raise ValueError(f"Checkpoint safetensors resolves outside {cbase}")
        st_fd = os.open(st_real, _rd_flags)
        try:
            st_stat = os.fstat(st_fd)
            if not _stat.S_ISREG(st_stat.st_mode):
                raise ValueError(f"Checkpoint safetensors is not a regular file: {single_st}")
            st_size = int(st_stat.st_size)
            if st_size < 8:
                raise ValueError(f"Checkpoint safetensors header truncated ({st_size} bytes): {single_st}")
            with os.fdopen(st_fd, "rb", closefd=False) as st_fh:
                len_buf = st_fh.read(8)
                if len(len_buf) != 8:
                    raise ValueError(f"Checkpoint safetensors header length truncated: {single_st}")
                (hdr_len,) = struct.unpack("<Q", len_buf)
                if hdr_len < 1 or hdr_len > _max_header_bytes:
                    raise ValueError(f"Checkpoint safetensors header length out of bounds ({hdr_len}): {single_st}")
                if 8 + hdr_len > st_size:
                    raise ValueError(f"Checkpoint safetensors header exceeds file size ({hdr_len} > {st_size - 8}): {single_st}")
                hdr_bytes = st_fh.read(hdr_len)
        finally:
            os.close(st_fd)
        if len(hdr_bytes) != hdr_len:
            raise ValueError(f"Checkpoint safetensors header truncated during read: {single_st}")
        try:
            hdr_obj = json.loads(hdr_bytes.decode("utf-8"))
        except Exception as exc:
            raise ValueError(f"Malformed safetensors JSON header in {single_st}: {exc}") from exc
        if not isinstance(hdr_obj, dict):
            raise ValueError(f"Invalid safetensors header root in {single_st}: expected dict")
        keys = [k for k in hdr_obj.keys() if isinstance(k, str) and k != "__metadata__"]
    elif os.path.lexists(single_bin):
        _assert_no_symlink_or_reparse_chain(single_bin, label="checkpoint pytorch_model.bin")
        bin_real = os.path.normcase(os.path.realpath(str(single_bin)))
        if not bin_real.startswith(cpfx) or os.path.dirname(bin_real) != cbase:
            raise ValueError(f"Checkpoint pytorch_model.bin resolves outside {cbase}")
        bin_fd = os.open(bin_real, _rd_flags)
        try:
            bin_stat = os.fstat(bin_fd)
            if not _stat.S_ISREG(bin_stat.st_mode):
                raise ValueError(f"Checkpoint pytorch_model.bin is not a regular file: {single_bin}")
            bin_size = int(bin_stat.st_size)
            with os.fdopen(bin_fd, "rb", closefd=False) as bin_fh:
                if _zipfile.is_zipfile(bin_fh):
                    bin_fh.seek(0)
                    try:
                        with _zipfile.ZipFile(bin_fh, "r") as zf:
                            pkl_infos = [
                                info
                                for info in zf.infolist()
                                if info.filename == "data.pkl" or info.filename.endswith("/data.pkl")
                            ]
                            if not pkl_infos:
                                raise ValueError(f"Checkpoint pytorch_model.bin missing data.pkl: {single_bin}")
                            pkl_info = pkl_infos[0]
                            if pkl_info.file_size > _max_header_bytes:
                                raise ValueError(
                                    f"Checkpoint pytorch_model.bin data.pkl exceeds 16 MiB cap: {single_bin}"
                                )
                            with zf.open(pkl_info, "r") as pkl_fh:
                                pkl_bytes = pkl_fh.read(_max_header_bytes + 1)
                    except _zipfile.BadZipFile as exc:
                        raise ValueError(f"Malformed checkpoint zip archive {single_bin}: {exc}") from exc
                    if len(pkl_bytes) > _max_header_bytes:
                        raise ValueError(f"Checkpoint pytorch_model.bin data.pkl exceeds 16 MiB cap: {single_bin}")
                    try:
                        keys = _extract_pickle_keys_safe(pkl_bytes)
                    except Exception as exc:
                        raise ValueError(f"Malformed pickle metadata in {single_bin}: {exc}") from exc
                else:
                    if bin_size > _max_header_bytes:
                        raise ValueError(f"Legacy checkpoint pytorch_model.bin exceeds 16 MiB cap: {single_bin}")
                    bin_fh.seek(0)
                    raw_sd = torch.load(bin_fh, map_location="cpu", weights_only=True, mmap=False)
                    keys = [k for k in raw_sd.keys() if isinstance(k, str)] if isinstance(raw_sd, dict) else []
        finally:
            os.close(bin_fd)
    for raw_key in keys:
        clean = ".".join(part for part in raw_key.split(".") if part != "_orig_mod")
        if clean.endswith(".gate_up_proj.weight"):
            return True
        if clean.endswith(".mixer.qkv_proj.weight"):
            prefix = clean[: -len(".mixer.qkv_proj.weight")]
            if prefix in gqa_prefixes:
                return True
    return False


def _load_local_checkpoint_state_dict(ckpt_dir: Path) -> dict[str, torch.Tensor]:
    import stat as _stat

    _max_index_bytes = 16 * 1024 * 1024
    _rd_flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    _assert_no_symlink_or_reparse_chain(ckpt_dir, label="checkpoint directory")
    ckpt_real = os.path.realpath(str(ckpt_dir))
    ckpt_pfx = ckpt_real if ckpt_real.endswith(os.sep) else (ckpt_real + os.sep)
    ckpt_pfx_nc = os.path.normcase(ckpt_pfx)
    index_path = ckpt_dir / "model.safetensors.index.json"
    raw_sd: dict[str, torch.Tensor] = {}
    st_abs = os.path.abspath(os.path.join(ckpt_real, "model.safetensors"))
    if not st_abs.startswith(ckpt_pfx) or not os.path.normcase(st_abs).startswith(ckpt_pfx_nc):
        raise ValueError(f"Checkpoint model.safetensors escapes {ckpt_real}")
    bin_abs = os.path.abspath(os.path.join(ckpt_real, "pytorch_model.bin"))
    if not bin_abs.startswith(ckpt_pfx) or not os.path.normcase(bin_abs).startswith(ckpt_pfx_nc):
        raise ValueError(f"Checkpoint pytorch_model.bin escapes {ckpt_real}")
    if os.path.lexists(index_path):
        from safetensors import safe_open

        idx_real = _validate_confined_checkpoint_shard(
            ckpt_dir, "model.safetensors.index.json", label="checkpoint index", require_exists=True
        )
        if not idx_real.startswith(ckpt_pfx) or not os.path.normcase(idx_real).startswith(ckpt_pfx_nc):
            raise ValueError(f"Checkpoint index resolves outside {ckpt_real}")
        idx_fd = os.open(idx_real, _rd_flags)
        try:
            idx_st = os.fstat(idx_fd)
            if not _stat.S_ISREG(idx_st.st_mode):
                raise ValueError(f"Checkpoint index is not a regular file: {index_path}")
            if int(idx_st.st_size) > _max_index_bytes:
                raise ValueError(f"Checkpoint index exceeds 16 MiB cap: {index_path}")
            with os.fdopen(idx_fd, "rb", closefd=False) as idx_fh:
                idx_bytes = idx_fh.read(_max_index_bytes + 1)
        finally:
            os.close(idx_fd)
        if len(idx_bytes) > _max_index_bytes:
            raise ValueError(f"Checkpoint index exceeds 16 MiB cap: {index_path}")
        idx = json.loads(idx_bytes.decode("utf-8"))
        if not isinstance(idx, dict) or not isinstance(idx.get("weight_map"), dict):
            raise ValueError(f"Invalid checkpoint index weight_map in {index_path}")
        weight_map: dict[str, str] = idx["weight_map"]
        by_shard: dict[str, list[str]] = {}
        for k, shard in weight_map.items():
            if not isinstance(k, str) or not isinstance(shard, str):
                raise ValueError(f"Invalid checkpoint index weight_map entry in {index_path}")
            by_shard.setdefault(shard, []).append(k)
        validated_shards: dict[str, str] = {}
        for shard in by_shard:
            validated_shards[shard] = _validate_confined_checkpoint_shard(
                ckpt_dir, shard, label="indexed checkpoint shard", require_exists=True
            )
        for shard, shard_keys in by_shard.items():
            shard_path = os.path.realpath(validated_shards[shard])
            if not shard_path.startswith(ckpt_pfx) or not os.path.normcase(shard_path).startswith(ckpt_pfx_nc):
                raise ValueError(f"Indexed checkpoint shard resolves outside {ckpt_real}: {shard!r}")
            raw_shard_abs = os.path.abspath(os.path.join(ckpt_real, shard))
            if not raw_shard_abs.startswith(ckpt_pfx) or not os.path.normcase(raw_shard_abs).startswith(ckpt_pfx_nc):
                raise ValueError(f"Indexed checkpoint shard escapes {ckpt_real}: {shard!r}")
            lstat_shard = os.lstat(raw_shard_abs)
            pin_fd = os.open(shard_path, _rd_flags)
            try:
                fstat_shard = os.fstat(pin_fd)
                if not _stat.S_ISREG(fstat_shard.st_mode) or (fstat_shard.st_dev, fstat_shard.st_ino) != (
                    lstat_shard.st_dev,
                    lstat_shard.st_ino,
                ):
                    raise ValueError(f"Indexed checkpoint shard changed during validation: {shard!r}")
                with safe_open(shard_path, framework="pt", device="cpu", backend="pread") as h:
                    post_open_st = os.stat(shard_path)
                    if (post_open_st.st_dev, post_open_st.st_ino) != (fstat_shard.st_dev, fstat_shard.st_ino):
                        raise ValueError(f"Indexed checkpoint shard swapped during safe_open: {shard!r}")
                    for k in shard_keys:
                        clean = ".".join(part for part in k.split(".") if part != "_orig_mod")
                        raw_sd[clean] = h.get_tensor(k)
            finally:
                os.close(pin_fd)
    elif os.path.lexists(st_abs):
        from safetensors import safe_open

        st_real = os.path.realpath(
            _validate_confined_checkpoint_shard(
                ckpt_dir, "model.safetensors", label="checkpoint safetensors", require_exists=True
            )
        )
        if not st_real.startswith(ckpt_pfx) or not os.path.normcase(st_real).startswith(ckpt_pfx_nc):
            raise ValueError(f"Checkpoint model.safetensors resolves outside {ckpt_real}")
        lstat_st = os.lstat(st_abs)
        pin_fd = os.open(st_real, _rd_flags)
        try:
            fstat_st = os.fstat(pin_fd)
            if not _stat.S_ISREG(fstat_st.st_mode) or (fstat_st.st_dev, fstat_st.st_ino) != (
                lstat_st.st_dev,
                lstat_st.st_ino,
            ):
                raise ValueError("Checkpoint model.safetensors changed during validation")
            with safe_open(st_real, framework="pt", device="cpu", backend="pread") as h:
                post_open_st = os.stat(st_real)
                if (post_open_st.st_dev, post_open_st.st_ino) != (fstat_st.st_dev, fstat_st.st_ino):
                    raise ValueError("Checkpoint model.safetensors swapped during safe_open")
                for k in h.keys():
                    clean = ".".join(part for part in k.split(".") if part != "_orig_mod")
                    raw_sd[clean] = h.get_tensor(k)
        finally:
            os.close(pin_fd)
    elif os.path.lexists(bin_abs):
        bin_real = os.path.realpath(
            _validate_confined_checkpoint_shard(
                ckpt_dir, "pytorch_model.bin", label="checkpoint pytorch_model.bin", require_exists=True
            )
        )
        if not bin_real.startswith(ckpt_pfx) or not os.path.normcase(bin_real).startswith(ckpt_pfx_nc):
            raise ValueError(f"Checkpoint pytorch_model.bin resolves outside {ckpt_real}")
        lstat_bin = os.lstat(bin_abs)
        pin_fd = os.open(bin_real, _rd_flags)
        try:
            fstat_bin = os.fstat(pin_fd)
            if not _stat.S_ISREG(fstat_bin.st_mode) or (fstat_bin.st_dev, fstat_bin.st_ino) != (
                lstat_bin.st_dev,
                lstat_bin.st_ino,
            ):
                raise ValueError("Checkpoint pytorch_model.bin changed during validation")
            with os.fdopen(pin_fd, "rb") as bin_fh:
                pin_fd = -1
                loaded = torch.load(bin_fh, map_location="cpu", weights_only=True, mmap=False)
        finally:
            if pin_fd >= 0:
                os.close(pin_fd)
        for k, v in loaded.items():
            clean = ".".join(part for part in k.split(".") if part != "_orig_mod")
            raw_sd[clean] = v
    else:
        raise FileNotFoundError(f"No safetensors or pytorch_model.bin weights found in {ckpt_dir}")
    return raw_sd


class OrreryPreTrainedModel(PreTrainedModel):
    config_class = OrreryConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["OrreryBlock"]

    def _init_weights(self, module: nn.Module):
        std = self.config.initializer_range
        if isinstance(module, nn.Linear) and getattr(module, "_orrery_zero_init", False):
            nn.init.zeros_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, KVShortConv):
            module.reset_identity()
        elif isinstance(module, GroupedQueryAttention) and (
            getattr(module, "value_lam", None) is not None or getattr(module, "ve_gate", None) is not None
        ):
            # Warm-start (flag turned on for an old checkpoint): HF re-inits missing keys through here.
            module.reset_value_residual()
            module.reset_value_embed()
        elif isinstance(module, (SmearGate, UNetSkipGates)):
            module.reset_parameters()
        elif isinstance(module, nn.Linear):
            if getattr(module, "_orrery_residual_out", False) and (
                getattr(self.config, "residual_init", "scaled") == "scaled"
            ):
                # GPT-2 scheme: each block adds two branches to the residual stream, so their output
                # projections are scaled down to keep the stream variance flat with depth.
                std = std / math.sqrt(2.0 * max(1, self.config.effective_depth()))
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)

    def unwrap_compiled(self):
        """Unwrap any torch.compile-wrapped submodules in-place and return self."""
        return unwrap_compiled_model(self)

    def fuse_projections(self) -> int:
        """Pack GQA q/k/v into ``qkv_proj`` and SwiGLU gate/up into ``gate_up_proj`` in place.

        Leaves DeltaNet ``qkv_proj`` and ``ReLU2FFN`` untouched. Returns the number of modules converted.
        """
        converted = 0
        for mod in self.modules():
            if isinstance(mod, (GroupedQueryAttention, SwiGLUFFN)) and mod.fuse_projections():
                converted += 1
        return converted

    def unfuse_projections(self) -> int:
        """Unpack fused GQA ``qkv_proj`` and SwiGLU ``gate_up_proj`` back into separate projections in place."""
        converted = 0
        for mod in self.modules():
            if isinstance(mod, (GroupedQueryAttention, SwiGLUFFN)) and mod.unfuse_projections():
                converted += 1
        return converted

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *model_args, **kwargs):
        active_routed_expert_only = kwargs.pop("active_routed_expert_only", None)
        if active_routed_expert_only is not None:
            return _load_model_with_unloaded_inactive_experts(
                cls, pretrained_model_name_or_path, active_routed_expert_only, *model_args, **kwargs
            )
        if pretrained_model_name_or_path is not None and kwargs.get("state_dict") is None:
            ckpt_dir = Path(str(pretrained_model_name_or_path))
            if ckpt_dir.is_dir() and _checkpoint_dir_has_fused_keys(ckpt_dir):
                want_info = bool(kwargs.pop("output_loading_info", False))
                cfg = kwargs.pop("config", None)
                if cfg is None:
                    cfg_kw = {
                        k: kwargs[k]
                        for k in ("local_files_only", "revision", "token", "cache_dir")
                        if k in kwargs
                    }
                    cfg = cls.config_class.from_pretrained(ckpt_dir, **cfg_kw)
                raw_sd = _load_local_checkpoint_state_dict(ckpt_dir)
                unfused_sd = unfuse_projection_state_dict(raw_sd, cfg)
                model = cls(cfg)
                req_dtype = kwargs.get("dtype", kwargs.get("torch_dtype"))
                if isinstance(req_dtype, torch.dtype):
                    model = model.to(dtype=req_dtype)
                incompatible = model.load_state_dict(unfused_sd, strict=False)
                missing = set(incompatible.missing_keys)
                unexpected = set(incompatible.unexpected_keys)
                if getattr(cfg, "tie_word_embeddings", True):
                    model.tie_weights()
                    if "lm_head.weight" in missing and "model.embed_tokens.weight" in unfused_sd:
                        missing.discard("lm_head.weight")
                model.eval()
                for mod in model.modules():
                    if isinstance(mod, FlexOlmoMoEFFN):
                        mod.reset_expert_load_stats_()
                        if mod.hero_alpha is not None:
                            if mod.hero_alpha.dtype != torch.float32:
                                mod.hero_alpha.data = mod.hero_alpha.data.to(dtype=torch.float32)
                            mod.hero_alpha._no_weight_decay = True
                loading_info = {
                    "missing_keys": missing,
                    "unexpected_keys": unexpected,
                    "mismatched_keys": [],
                    "error_msgs": [],
                }
                return (model, loading_info) if want_info else model
        caller_wants_info = bool(kwargs.get("output_loading_info", False))
        kwargs["output_loading_info"] = True
        loaded, loading_info = super().from_pretrained(pretrained_model_name_or_path, *model_args, **kwargs)
        # transformers 5.x initializes on meta and materializes non-persistent buffers (and warm-start missing
        # parameters) via to_empty() without zeroing them, leaving uninitialized memory in _expert_load_* / missing keys.
        missing_keys = set(loading_info.get("missing_keys") or ())
        for fqn, mod in loaded.named_modules():
            if isinstance(mod, FlexOlmoMoEFFN):
                mod.reset_expert_load_stats_()
                if mod.hero_alpha is not None:
                    if mod.hero_alpha.dtype != torch.float32:
                        mod.hero_alpha.data = mod.hero_alpha.data.to(dtype=torch.float32)
                    mod.hero_alpha._no_weight_decay = True
                    hero_key = f"{fqn}.hero_alpha" if fqn else "hero_alpha"
                    if hero_key in missing_keys or any(k.endswith(f".{hero_key}") for k in missing_keys):
                        mod.reset_hero_router()
        return (loaded, loading_info) if caller_wants_info else loaded

    def save_pretrained(self, save_directory, *args, **kwargs):
        if getattr(self, "_unloaded_inactive_experts_source_dir", None) is not None and kwargs.get("state_dict") is None:
            return _save_pretrained_with_unloaded_experts(self, save_directory, **kwargs)
        # Ensure compiled submodules (`_orig_mod.`) and fused training projections (`qkv_proj`/`gate_up_proj`)
        # always export clean canonical unfused safetensors/bin checkpoints.
        if kwargs.get("state_dict") is None:
            sd = self.state_dict()
            has_orig_mod = any("_orig_mod" in k.split(".") for k in sd)
            has_fused = any(
                isinstance(m, (GroupedQueryAttention, SwiGLUFFN)) and m.fused_projections
                for m in self.modules()
            )
            if has_orig_mod or has_fused:
                clean_sd = (
                    {
                        ".".join(part for part in k.split(".") if part != "_orig_mod"): v
                        for k, v in sd.items()
                    }
                    if has_orig_mod
                    else sd
                )
                if has_fused:
                    clean_sd = unfuse_projection_state_dict(clean_sd, self.config)
                kwargs["state_dict"] = clean_sd
        res = super().save_pretrained(save_directory, *args, **kwargs)
        has_deltanet = "deltanet" in (
            list(getattr(self.config, "prelude_layer_types", []) or [])
            + list(getattr(self.config, "trunk_layer_types", []) or [])
            + list(getattr(self.config, "coda_layer_types", []) or [])
        )
        if has_deltanet or has_any_delta_pillar(self.config) or has_any_v3_pillar(self.config):
            out_dir = Path(save_directory)
            if out_dir.is_dir():
                src_dir = Path(__file__).resolve().parent
                file_map = {
                    "configuration_orrery.py": src_dir / "configuration_orrery.py",
                    "modeling_orrery.py": Path(__file__).resolve(),
                }
                if has_any_delta_pillar(self.config) or has_any_v3_pillar(self.config):
                    dc_mod = _load_delta_core(self.config)
                    file_map["delta_core.py"] = Path(getattr(dc_mod, "__file__", src_dir / "delta_core.py")).resolve()
                if has_any_v3_pillar(self.config):
                    v3_mod = _load_v3_core(self.config)
                    file_map["v3_core.py"] = Path(getattr(v3_mod, "__file__", src_dir / "v3_core.py")).resolve()
                fd_mod = _load_fused_deltanet(self.config, optional=True)
                fd_path = (
                    Path(getattr(fd_mod, "__file__", src_dir / "fused_deltanet.py")).resolve()
                    if fd_mod is not None
                    else (src_dir / "fused_deltanet.py")
                )
                if fd_path.is_file():
                    file_map["fused_deltanet.py"] = fd_path
                    fd_hip_path = fd_path.with_name("fused_deltanet_hip.py")
                else:
                    fd_hip_path = src_dir / "fused_deltanet_hip.py"
                if fd_hip_path.is_file():
                    file_map["fused_deltanet_hip.py"] = fd_hip_path
                for fname, src_f in file_map.items():
                    dst_f = out_dir / fname
                    if src_f.is_file() and (not dst_f.exists() or src_f.resolve() != dst_f.resolve()):
                        shutil.copy2(src_f, dst_f)
                inner = getattr(self, "model", self)
                pkm = getattr(inner, "pkm", None)
                if pkm is not None and len(pkm.episodic_vault) > 0:
                    ckpt_sha = _dir_weights_sha256(out_dir)
                    if ckpt_sha is not None:
                        pkm.episodic_vault.checkpoint_sha256 = ckpt_sha
                    torch.save(
                        pkm.episodic_vault.state_dict(checkpoint_sha256=ckpt_sha),
                        out_dir / "episodic_vault.pt",
                    )
        return res


def _dir_weights_sha256(ckpt_dir: Path) -> str | None:
    weight_files = sorted(ckpt_dir.glob("*.safetensors"))
    if not weight_files:
        weight_files = sorted(ckpt_dir.glob("pytorch_model*.bin"))
    if not weight_files:
        return None
    h = hashlib.sha256()
    for wf in weight_files:
        h.update(wf.name.encode("utf-8"))
        with wf.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()


_UNLOADED_EXPERT_STREAM_CHUNK = 16 << 20  # 16 MiB chunked copy (zero mmap)
_UNLOADED_SAVE_DEFAULT_MAX_SHARD = 4 * 1024 * 1024 * 1024  # 4 GiB
_ST_DTYPE_TO_TORCH_MAP: dict[str, torch.dtype] = {
    "BOOL": torch.bool,
    "U8": torch.uint8,
    "I8": torch.int8,
    "I16": torch.int16,
    "U16": torch.uint16,
    "I32": torch.int32,
    "U32": torch.uint32,
    "I64": torch.int64,
    "U64": torch.uint64,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
}
_TORCH_TO_ST_DTYPE_MAP: dict[torch.dtype, str] = {v: k for k, v in _ST_DTYPE_TO_TORCH_MAP.items()}


def _is_inactive_expert_key(key: str, active_expert_idx: int) -> bool:
    if ".ffn.experts." not in key:
        return False
    after = key.split(".ffn.experts.", 1)[1]
    idx_str, sep, _rest = after.partition(".")
    if not sep or not idx_str.isascii() or not idx_str.isdigit():
        return False
    return int(idx_str) != active_expert_idx


def _parse_max_shard_bytes(max_shard_size: int | str | None) -> int:
    if max_shard_size is None:
        return _UNLOADED_SAVE_DEFAULT_MAX_SHARD
    if isinstance(max_shard_size, int) and not isinstance(max_shard_size, bool):
        return max(1, max_shard_size)
    s = str(max_shard_size).strip().upper()
    multipliers = {"GB": 1000**3, "GIB": 1024**3, "MB": 1000**2, "MIB": 1024**2, "KB": 1000, "KIB": 1024, "B": 1}
    for suf, mult in multipliers.items():
        if s.endswith(suf):
            return max(1, int(float(s[: -len(suf)].strip()) * mult))
    return max(1, int(s))


def _load_model_with_unloaded_inactive_experts(
    cls: Any,
    pretrained_model_name_or_path: Any,
    active_expert_idx: Any,
    *model_args: Any,
    **kwargs: Any,
) -> Any:
    """Zero-mmap safetensors loader that skips reading inactive routed experts (leaving them on ``meta``)."""
    del model_args
    if isinstance(active_expert_idx, bool) or not isinstance(active_expert_idx, int) or active_expert_idx < 0:
        raise ValueError(f"active_routed_expert_only must be a non-negative int, got {active_expert_idx!r}")
    if pretrained_model_name_or_path is None or kwargs.get("state_dict") is not None:
        raise ValueError("active_routed_expert_only requires a local checkpoint directory without state_dict override")
    want_info = bool(kwargs.pop("output_loading_info", False))
    allow_decay_mismatch = bool(kwargs.pop("allow_deltanet_decay_mismatch", False))
    req_dtype = kwargs.get("dtype", kwargs.get("torch_dtype"))
    ckpt_dir = Path(str(pretrained_model_name_or_path))

    _assert_no_symlink_or_reparse_chain(ckpt_dir, label="checkpoint directory")
    if not ckpt_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint directory does not exist for lazy expert load: {ckpt_dir}")

    import stat as _stat

    def _safe_open_ro_fd(raw_p: Path, *, label: str) -> Any:
        _assert_no_symlink_or_reparse_chain(raw_p, label=label)
        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(os.path.normcase(os.path.realpath(str(raw_p))), flags)
        try:
            if not _stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError(f"{label} is not a regular file: {raw_p}")
            return os.fdopen(fd, "rb")
        except BaseException:
            os.close(fd)
            raise

    def _validate_shard_name(sname: Any) -> str:
        if (
            not isinstance(sname, str)
            or not sname
            or "\x00" in sname
            or "/" in sname
            or "\\" in sname
            or ":" in sname
            or sname in (".", "..")
        ):
            raise ValueError(f"Rejected unsafe shard path in weight_map: {sname!r}")
        return sname

    cfg = kwargs.pop("config", None)
    if cfg is None:
        cfg_kw = {
            k: kwargs[k] for k in ("local_files_only", "revision", "token", "cache_dir") if k in kwargs
        }
        cfg = cls.config_class.from_pretrained(ckpt_dir, **cfg_kw)
    if int(getattr(cfg, "num_experts", 1)) <= 1:
        raise ValueError(
            f"active_routed_expert_only={active_expert_idx} requires config.num_experts > 1, "
            f"got {getattr(cfg, 'num_experts', 1)}"
        )
    if active_expert_idx >= int(cfg.num_experts):
        raise ValueError(
            f"active_routed_expert_only={active_expert_idx} out of range [0, {int(cfg.num_experts)})"
        )

    def _read_st_hdr(sf_path: Path) -> tuple[dict[str, Any], int, int]:
        with _safe_open_ro_fd(sf_path, label="checkpoint shard") as fh:
            fsize = int(os.fstat(fh.fileno()).st_size)
            hlen_b = fh.read(8)
            if len(hlen_b) != 8:
                raise ValueError(f"Truncated safetensors header in {sf_path}")
            hlen = int(struct.unpack("<Q", hlen_b)[0])
            if hlen <= 0 or hlen > 100 * 1024 * 1024 or 8 + hlen > fsize:
                raise ValueError(f"Invalid safetensors header length {hlen} in {sf_path}")
            hdr = json.loads(fh.read(hlen).decode("utf-8"))
        if not isinstance(hdr, dict):
            raise ValueError(f"Invalid safetensors header root in {sf_path}: expected dict")
        return hdr, 8 + hlen, fsize

    idx_path = ckpt_dir / "model.safetensors.index.json"
    single_st = ckpt_dir / "model.safetensors"
    _assert_no_symlink_or_reparse_chain(idx_path, label="checkpoint index")
    _assert_no_symlink_or_reparse_chain(single_st, label="checkpoint safetensors")
    wm: dict[str, str] | None = None
    if idx_path.is_file():
        with _safe_open_ro_fd(idx_path, label="checkpoint index") as idx_fh:
            idx_bytes = idx_fh.read(16 * 1024 * 1024 + 1)
        if len(idx_bytes) > 16 * 1024 * 1024:
            raise ValueError(f"Checkpoint index exceeds 16 MiB cap: {idx_path}")
        idx_obj = json.loads(idx_bytes.decode("utf-8"))
        if not isinstance(idx_obj, dict):
            raise ValueError(f"Invalid checkpoint index root in {idx_path}: expected dict")
        wm = idx_obj.get("weight_map")
        if not isinstance(wm, dict) or not wm:
            raise ValueError(f"Invalid or empty weight_map in {idx_path}")
        rbase = os.path.normcase(os.path.realpath(str(ckpt_dir)))
        rpfx = rbase if rbase.endswith(os.sep) else rbase + os.sep
        validated_names: set[str] = set()
        for k_wm, sname_raw in wm.items():
            if not isinstance(k_wm, str):
                raise ValueError(f"Invalid non-string weight_map key in {idx_path}: {k_wm!r}")
            validated_names.add(_validate_shard_name(sname_raw))
        norm_to_orig: dict[str, str] = {}
        st_files: list[tuple[Path, str | None]] = []
        for sname in sorted(validated_names):
            snorm = os.path.normcase(sname)
            if snorm in norm_to_orig and norm_to_orig[snorm] != sname:
                raise ValueError(
                    f"Case-colliding shard names in weight_map: {norm_to_orig[snorm]!r} vs {sname!r}"
                )
            norm_to_orig[snorm] = sname
            joined_raw = ckpt_dir / sname
            _assert_no_symlink_or_reparse_chain(joined_raw, label="checkpoint shard")
            rs = os.path.normcase(os.path.realpath(str(joined_raw)))
            if not rs.startswith(rpfx) or os.path.dirname(rs) != rbase:
                raise ValueError(f"Shard {sname!r} resolves outside checkpoint root {rbase}")
            st_files.append((Path(rs), sname))
    elif single_st.is_file():
        st_files = [(single_st, None)]
    else:
        raise FileNotFoundError(
            f"active_routed_expert_only requires safetensors checkpoint in {ckpt_dir}"
        )

    import hashlib as _hashlib

    loaded_sd: dict[str, torch.Tensor] = {}
    unloaded_manifest: dict[str, dict[str, Any]] = {}
    has_fused = False

    for sf, expected_sname in st_files:
        _assert_no_symlink_or_reparse_chain(sf, label="checkpoint shard")
        if not sf.is_file():
            raise FileNotFoundError(f"Checkpoint shard missing: {sf}")
        hdr, data_start, fsize = _read_st_hdr(sf)
        # Preserve original weight_map shard casing on case-insensitive Windows paths.
        sf_name = expected_sname if expected_sname is not None else sf.name
        expected_snorm = os.path.normcase(expected_sname) if expected_sname is not None else None
        with _safe_open_ro_fd(sf, label="checkpoint shard") as fh:
            for raw_key, tmeta in hdr.items():
                if raw_key == "__metadata__":
                    continue
                if wm is not None:
                    wm_shard = wm.get(raw_key)
                    if not isinstance(wm_shard, str) or expected_snorm is None or os.path.normcase(wm_shard) != expected_snorm:
                        continue
                if not isinstance(tmeta, dict):
                    raise ValueError(f"Invalid tensor metadata entry for {raw_key!r} in {sf}")
                dt_raw = tmeta.get("dtype")
                if not isinstance(dt_raw, str):
                    raise ValueError(f"Invalid or missing safetensors dtype for {raw_key!r} in {sf}")
                dt_name = dt_raw
                if dt_name not in _ST_DTYPE_TO_TORCH_MAP:
                    raise ValueError(f"Unsupported safetensors dtype {dt_name!r} for {raw_key!r}")
                raw_shape = tmeta.get("shape")
                if (
                    not isinstance(raw_shape, list)
                    or not all(isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in raw_shape)
                ):
                    raise ValueError(f"Invalid safetensors shape for {raw_key!r} in {sf}: {raw_shape!r}")
                shape = tuple(raw_shape)
                raw_offsets = tmeta.get("data_offsets")
                if (
                    not isinstance(raw_offsets, list)
                    or len(raw_offsets) != 2
                    or not all(isinstance(o, int) and not isinstance(o, bool) for o in raw_offsets)
                ):
                    raise ValueError(f"Invalid safetensors data_offsets for {raw_key!r} in {sf}: {raw_offsets!r}")
                begin, end = raw_offsets
                if begin < 0 or end < begin or data_start + end > fsize:
                    raise ValueError(f"Out-of-bounds safetensors offsets for {raw_key!r} in {sf}")
                clean_key = raw_key.replace("._orig_mod.", ".").removeprefix("_orig_mod.")
                dt = _ST_DTYPE_TO_TORCH_MAP[dt_name]
                nbytes = end - begin
                expected_nb = math.prod(shape) * int(torch.empty((), dtype=dt).element_size())
                if nbytes != expected_nb:
                    raise ValueError(f"Byte length mismatch for {raw_key!r}: got {nbytes}, expected {expected_nb}")

                if _is_inactive_expert_key(clean_key, active_expert_idx):
                    # Stream-hash inactive expert slice without retaining its bytes in host RAM.
                    h = _hashlib.sha256()
                    if nbytes > 0:
                        fh.seek(data_start + begin)
                        rem = nbytes
                        while rem > 0:
                            chunk = fh.read(min(_UNLOADED_EXPERT_STREAM_CHUNK, rem))
                            if not chunk:
                                raise ValueError(f"Short read hashing inactive expert {raw_key!r} in {sf}")
                            h.update(chunk)
                            rem -= len(chunk)
                    unloaded_manifest[clean_key] = {
                        "shard": sf_name,
                        "source_key": raw_key,
                        "dtype": dt_name,
                        "shape": list(shape),
                        "data_offsets": [begin, end],
                        "data_start": data_start,
                        "sha256": h.hexdigest(),
                    }
                    continue

                if (
                    (clean_key.endswith(".mixer.qkv_proj.weight") or clean_key.endswith(".ffn.gate_up_proj.weight"))
                    and ".delta_" not in clean_key
                ):
                    has_fused = True
                if nbytes == 0:
                    loaded_sd[clean_key] = torch.empty(shape, dtype=dt)
                else:
                    fh.seek(data_start + begin)
                    buf = bytearray(nbytes)
                    got = fh.readinto(buf)
                    if got != nbytes:
                        raise ValueError(f"Short read for {raw_key!r}: got {got}/{nbytes} bytes")
                    loaded_sd[clean_key] = torch.frombuffer(buf, dtype=dt).reshape(shape)

    if has_fused:
        loaded_sd = unfuse_projection_state_dict(loaded_sd, cfg)
        if any(k.endswith(".gate_up_proj.weight") for k in unloaded_manifest):
            raise ValueError(
                "active_routed_expert_only with fused inactive expert gate_up_proj is not supported "
                "for direct stream-copy save; unfuse checkpoint first."
            )

    # Extract variable-length CPLM lexical & morphology buffers before load_state_dict(assign=True).
    _wants_novel_lex = bool(getattr(cfg, "cplm_use_novel_lexical_mem", False))
    _wants_skip_lex = bool(getattr(cfg, "cplm_use_skip_bigram", False))
    _wants_morph_lex = bool(getattr(cfg, "cplm_use_subword_morphology", False))
    _dyn_keys: list[str] = []
    if _wants_novel_lex:
        _dyn_keys.extend(
            (
                "cplm_head.lex_uni_keys",
                "cplm_head.lex_uni_ids",
                "cplm_head.lex_uni_cnts",
                "cplm_head.lex_bi_keys",
                "cplm_head.lex_bi_ids",
                "cplm_head.lex_bi_cnts",
            )
        )
        if _wants_skip_lex:
            _dyn_keys.extend(("cplm_head.lex_skip_keys", "cplm_head.lex_skip_ids", "cplm_head.lex_skip_cnts"))
    if _wants_morph_lex:
        _dyn_keys.extend(
            ("cplm_head.morph_stem_of_tok", "cplm_head.morph_indptr", "cplm_head.morph_members")
        )
    saved_dyn_bufs = {k: loaded_sd.pop(k) for k in _dyn_keys if k in loaded_sd}

    # Preserve FP32 master copies if a reduced dtype (e.g. BF16) is requested.
    _c3_master_suffixes = (
        ".domain_posterior_proj.weight",
        ".domain_posterior_proj.bias",
        ".router_domain_bias.weight",
        ".router_logit_bias",
        ".router_log_temp",
        ".ordinary_adapter_v.weight",
        ".ordinary_adapter_u.weight",
    )
    _fp32_master_keys = (
        "cplm_head.support_tilt_proj.weight",
        "cplm_head.support_tilt_proj.bias",
        "cplm_head.novel_lex_gate_proj.weight",
        "cplm_head.novel_lex_gate_proj.bias",
        "cplm_head.morph_gate_proj.weight",
        "cplm_head.morph_gate_proj.bias",
        "cplm_head.raw_dirichlet_tau",
        "cplm_head.raw_count_gamma",
        "cplm_head.raw_skip_tau",
        "cplm_head.raw_beta_skip",
    )
    fp32_master_snap = {
        mk: loaded_sd[mk].detach().clone().to(dtype=torch.float32)
        for mk in _fp32_master_keys
        if mk in loaded_sd and loaded_sd[mk].is_floating_point()
    }
    for mk, mv in loaded_sd.items():
        if mk.endswith(_c3_master_suffixes) and mv.is_floating_point():
            fp32_master_snap[mk] = mv.detach().clone().to(dtype=torch.float32)

    with torch.device("meta"):
        model = cls(cfg)
    incompat = model.load_state_dict(loaded_sd, strict=False, assign=True)
    missing = set(incompat.missing_keys) - set(saved_dyn_bufs) - set(unloaded_manifest)
    unexpected = set(incompat.unexpected_keys)

    # Materialize non-persistent meta buffers (and aux-loss-free exp_probs_b) on CPU.
    for fqn, mod in model.named_modules():
        np_set = getattr(mod, "_non_persistent_buffers_set", set())
        for bname, bt in list(mod.named_buffers(recurse=False)):
            if bt is not None and bt.is_meta:
                full_bn = f"{fqn}.{bname}" if fqn else bname
                if bname in np_set:
                    mod.register_buffer(bname, torch.zeros(bt.shape, dtype=bt.dtype), persistent=False)
                    missing.discard(full_bn)
                elif bname == "exp_probs_b" and getattr(cfg, "use_aux_loss_free_router", False):
                    mod.register_buffer(bname, torch.zeros(bt.shape, dtype=torch.float32), persistent=True)
                    missing.discard(full_bn)

    if getattr(cfg, "tie_word_embeddings", True) and hasattr(model, "tie_weights"):
        model.tie_weights()
        if "lm_head.weight" in missing and "model.embed_tokens.weight" in loaded_sd:
            missing.discard("lm_head.weight")

    if isinstance(req_dtype, torch.dtype):
        # Convert live CPU tensors to req_dtype without materializing meta inactive experts.
        for fqn, mod in model.named_modules():
            for pname, p in list(mod.named_parameters(recurse=False)):
                if p is not None and not p.is_meta and p.is_floating_point() and p.dtype != req_dtype:
                    p.data = p.data.to(dtype=req_dtype)
            for bname, b in list(mod.named_buffers(recurse=False)):
                if b is not None and not b.is_meta and b.is_floating_point() and b.dtype != req_dtype:
                    if bname in ("exp_probs_b", "_expert_load_sum", "_expert_load_tokens", "_expert_load_integral"):
                        continue
                    b.data = b.data.to(dtype=req_dtype)
        if getattr(cfg, "tie_word_embeddings", True) and hasattr(model, "tie_weights"):
            model.tie_weights()

    if _wants_novel_lex and getattr(model, "cplm_head", None) is not None and saved_dyn_bufs:
        model.cplm_head.set_lexical_memory(
            uni_keys=saved_dyn_bufs["cplm_head.lex_uni_keys"],
            uni_ids=saved_dyn_bufs["cplm_head.lex_uni_ids"],
            uni_cnts=saved_dyn_bufs["cplm_head.lex_uni_cnts"],
            bi_keys=saved_dyn_bufs["cplm_head.lex_bi_keys"],
            bi_ids=saved_dyn_bufs["cplm_head.lex_bi_ids"],
            bi_cnts=saved_dyn_bufs["cplm_head.lex_bi_cnts"],
            skip_keys=saved_dyn_bufs["cplm_head.lex_skip_keys"] if _wants_skip_lex else None,
            skip_ids=saved_dyn_bufs["cplm_head.lex_skip_ids"] if _wants_skip_lex else None,
            skip_cnts=saved_dyn_bufs["cplm_head.lex_skip_cnts"] if _wants_skip_lex else None,
        )
    if _wants_morph_lex and getattr(model, "cplm_head", None) is not None and "cplm_head.morph_stem_of_tok" in saved_dyn_bufs:
        model.cplm_head.set_subword_morphology_csr(
            stem_of_tok=saved_dyn_bufs["cplm_head.morph_stem_of_tok"],
            indptr=saved_dyn_bufs["cplm_head.morph_indptr"],
            members=saved_dyn_bufs["cplm_head.morph_members"],
        )

    # Restore exact FP32 master parameters for CPLM/C3 controls if dtype cast ran.
    if fp32_master_snap:
        named_p = dict(model.named_parameters(remove_duplicate=False))
        for mk, mval in fp32_master_snap.items():
            target_p = named_p.get(mk)
            if target_p is not None and not target_p.is_meta:
                target_p.data = mval.to(device=target_p.device, dtype=torch.float32)

    # Ensure inactive experts stay on meta with requires_grad=False and configure force-route metadata.
    for mod in model.modules():
        if isinstance(mod, FlexOlmoMoEFFN) and mod.num_experts > 1:
            mod.reset_expert_load_stats_()
            mod._active_branch_expert = int(active_expert_idx)
            mod._force_active_branch_weight = 1.0 / float(mod.top_k)
            mod._unloaded_inactive_experts = True
            for j, exp in enumerate(mod.experts):
                if j != active_expert_idx:
                    for p in exp.parameters():
                        p.requires_grad_(False)
            if mod.hero_alpha is not None and not mod.hero_alpha.is_meta:
                if mod.hero_alpha.dtype != torch.float32:
                    mod.hero_alpha.data = mod.hero_alpha.data.to(dtype=torch.float32)
                mod.hero_alpha._no_weight_decay = True

    bad_meta = [
        n
        for n, p in model.named_parameters()
        if p.is_meta and not _is_inactive_expert_key(n, active_expert_idx)
    ]
    if bad_meta:
        raise ValueError(f"Lazy expert load left unexpected meta parameter(s): {bad_meta[:8]}")

    model._unloaded_inactive_experts_source_dir = str(ckpt_dir.resolve())
    model._unloaded_inactive_experts_active_idx = int(active_expert_idx)
    model._unloaded_inactive_experts_manifest = unloaded_manifest
    model.eval()

    loading_info = {
        "missing_keys": missing,
        "unexpected_keys": unexpected,
        "mismatched_keys": [],
        "error_msgs": [],
        "unloaded_inactive_expert_keys": len(unloaded_manifest),
    }
    if not allow_decay_mismatch:
        _refuse_deltanet_decay_mismatch(loading_info, getattr(cfg, "deltanet_decay_mode", None))
    return (model, loading_info) if want_info else model


def _save_pretrained_with_unloaded_experts(model: Any, save_directory: Any, **kwargs: Any) -> None:
    """Stream-save a complete Nx1 safetensors checkpoint, copying unloaded inactive experts from disk."""
    import hashlib as _hashlib
    import secrets as _secrets
    import stat as _stat

    out_dir = Path(save_directory)
    source_dir = Path(str(model._unloaded_inactive_experts_source_dir))
    _assert_no_symlink_or_reparse_chain(source_dir, label="unloaded expert source directory")
    _assert_no_symlink_or_reparse_chain(out_dir, label="save directory")

    src_root_real = os.path.normcase(os.path.realpath(str(source_dir)))
    out_root_real = os.path.normcase(os.path.realpath(str(out_dir)))
    if out_root_real == src_root_real:
        raise ValueError(
            f"Refusing in-place save over unloaded-expert source directory {source_dir}; "
            "specify a fresh output directory so donor expert shards are not clobbered."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, dict[str, Any]] = dict(model._unloaded_inactive_experts_manifest)
    max_shard_bytes = _parse_max_shard_bytes(kwargs.get("max_shard_size"))

    raw_sd = model.state_dict()
    has_orig_mod = any("_orig_mod" in k.split(".") for k in raw_sd)
    if has_orig_mod:
        clean_sd = {".".join(part for part in k.split(".") if part != "_orig_mod"): v for k, v in raw_sd.items()}
    else:
        clean_sd = dict(raw_sd)

    has_fused = any(
        isinstance(m, (GroupedQueryAttention, SwiGLUFFN)) and m.fused_projections
        for m in model.modules()
    )
    if has_fused:
        live_only = {k: v for k, v in clean_sd.items() if not v.is_meta}
        live_only = unfuse_projection_state_dict(live_only, model.config)
        for k in list(clean_sd):
            if not clean_sd[k].is_meta:
                clean_sd.pop(k)
        clean_sd.update(live_only)

    # Deduplicate tied lm_head.weight matching Hugging Face save_pretrained convention.
    if (
        getattr(model.config, "tie_word_embeddings", True)
        and "lm_head.weight" in clean_sd
        and "model.embed_tokens.weight" in clean_sd
        and not clean_sd["lm_head.weight"].is_meta
        and clean_sd["lm_head.weight"].data_ptr() == clean_sd["model.embed_tokens.weight"].data_ptr()
    ):
        clean_sd.pop("lm_head.weight")

    # Build unified sorted tensor descriptors (live CPU tensor OR disk-backed unloaded expert slice).
    entries: list[tuple[str, str, list[int], int, torch.Tensor | None, dict[str, Any] | None]] = []
    for k in sorted(clean_sd):
        t = clean_sd[k]
        if t.is_meta:
            if k not in manifest:
                raise ValueError(f"Cannot save meta tensor {k!r}: missing from unloaded expert manifest")
            m_ent = manifest[k]
            dt_str = str(m_ent["dtype"])
            shape = [int(d) for d in m_ent["shape"]]
            if list(int(d) for d in t.shape) != shape:
                raise ValueError(f"Meta tensor shape mismatch for {k!r}: model={tuple(t.shape)} vs manifest={shape}")
            raw_offsets = m_ent.get("data_offsets")
            if (
                not isinstance(raw_offsets, list)
                or len(raw_offsets) != 2
                or not all(isinstance(o, int) and not isinstance(o, bool) for o in raw_offsets)
            ):
                raise ValueError(f"Invalid data_offsets in unloaded expert manifest for {k!r}: {raw_offsets!r}")
            begin, end = raw_offsets
            if begin < 0 or end < begin:
                raise ValueError(f"Out-of-bounds data_offsets in unloaded expert manifest for {k!r}: {raw_offsets!r}")
            nbytes = end - begin
            entries.append((k, dt_str, shape, nbytes, None, m_ent))
        else:
            dt_str = _TORCH_TO_ST_DTYPE_MAP.get(t.dtype)
            if dt_str is None:
                raise ValueError(f"Unsupported tensor dtype for streaming save {k!r}: {t.dtype}")
            t_cpu = t.detach().cpu().contiguous()
            shape = [int(d) for d in t_cpu.shape]
            nbytes = int(t_cpu.numel() * t_cpu.element_size())
            entries.append((k, dt_str, shape, nbytes, t_cpu, None))

    # Partition into shards (single model.safetensors when total_bytes <= max_shard_bytes).
    shards: list[list[tuple[str, str, list[int], int, torch.Tensor | None, dict[str, Any] | None]]] = []
    cur_shard: list[tuple[str, str, list[int], int, torch.Tensor | None, dict[str, Any] | None]] = []
    cur_bytes = 0
    for ent in entries:
        nb = ent[3]
        if cur_shard and cur_bytes + nb > max_shard_bytes:
            shards.append(cur_shard)
            cur_shard = []
            cur_bytes = 0
        cur_shard.append(ent)
        cur_bytes += nb
    if cur_shard:
        shards.append(cur_shard)

    use_index = len(shards) > 1
    total_bytes = sum(e[3] for e in entries)
    weight_map: dict[str, str] = {}
    src_handles: dict[str, Any] = {}
    src_prefix = src_root_real if src_root_real.endswith(os.sep) else src_root_real + os.sep
    staged_shards: list[tuple[Path, Path]] = []
    staged_index: tuple[Path, Path] | None = None
    tmp_files: list[Path] = []
    backups: list[tuple[Path, Path]] = []
    committed_new: list[Path] = []
    nonce = f"{os.getpid()}-{_secrets.token_hex(4)}"
    wr_flags = (
        os.O_CREAT
        | os.O_EXCL
        | os.O_WRONLY
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    rd_flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    _hex_chars = frozenset("0123456789abcdef")
    _link_kw = {"follow_symlinks": False} if os.link in os.supports_follow_symlinks else {}
    backed_up_set: set[str] = set()

    def _backup_existing(dst: Path, *, move_only: bool = False) -> None:
        dst_norm = os.path.normcase(str(dst))
        if dst_norm in backed_up_set or not os.path.lexists(str(dst)):
            return
        _assert_no_symlink_or_reparse_chain(dst, label="existing checkpoint artifact")
        bak = dst.with_name(f"{dst.name}.{nonce}.bak")
        if move_only:
            # Move instead of hardlinking so in-place writers (e.g. save_pretrained) cannot overwrite the backup inode.
            os.replace(dst, bak)
        else:
            try:
                os.link(dst, bak, **_link_kw)
            except OSError:
                os.replace(dst, bak)
        backups.append((dst, bak))
        backed_up_set.add(dst_norm)

    try:
        # Phase 1: stage ALL shards (and index) completely while verifying donor SHA-256 digests.
        for s_idx, shard_ents in enumerate(shards, 1):
            shard_name = (
                f"model-{s_idx:05d}-of-{len(shards):05d}.safetensors" if use_index else "model.safetensors"
            )
            header: dict[str, Any] = {"__metadata__": {"format": "pt"}}
            cursor = 0
            for k, dt_str, shape, nb, _t, _m in shard_ents:
                header[k] = {"dtype": dt_str, "shape": shape, "data_offsets": [cursor, cursor + nb]}
                cursor += nb
                weight_map[k] = shard_name
            hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
            pad = (-len(hdr_bytes)) % 8
            if pad:
                hdr_bytes += b" " * pad

            final_path = out_dir / shard_name
            tmp_path = out_dir / f"{shard_name}.{nonce}.tmp"
            out_fd = os.open(str(tmp_path), wr_flags, 0o600)
            tmp_files.append(tmp_path)
            with os.fdopen(out_fd, "wb") as out_fh:
                out_fh.write(struct.pack("<Q", len(hdr_bytes)))
                out_fh.write(hdr_bytes)
                for k, _dt_str, _shape, nb, t_cpu, m_ent in shard_ents:
                    if t_cpu is not None:
                        if nb == 0:
                            continue
                        raw_u8 = t_cpu.reshape(-1).view(torch.uint8).numpy()
                        out_fh.write(memoryview(raw_u8).cast("B"))
                    else:
                        assert m_ent is not None
                        expected_sha = m_ent.get("sha256")
                        if (
                            not isinstance(expected_sha, str)
                            or len(expected_sha) != 64
                            or not all(ch in _hex_chars for ch in expected_sha)
                        ):
                            raise ValueError(
                                f"Missing or invalid donor slice sha256 digest for unloaded expert {k!r}"
                            )
                        slice_hash = _hashlib.sha256()
                        sname = str(m_ent["shard"])
                        if (
                            not sname
                            or "\x00" in sname
                            or "/" in sname
                            or "\\" in sname
                            or ":" in sname
                            or sname in (".", "..")
                        ):
                            raise ValueError(f"Rejected unsafe source shard name {sname!r}")
                        if nb > 0:
                            if sname not in src_handles:
                                raw_cand = source_dir / sname
                                _assert_no_symlink_or_reparse_chain(raw_cand, label="unloaded expert source shard")
                                cand = os.path.normcase(os.path.realpath(str(raw_cand)))
                                if not cand.startswith(src_prefix) or os.path.dirname(cand) != src_root_real:
                                    raise ValueError(f"Source shard {sname!r} resolves outside {src_root_real}")
                                sfd = os.open(cand, rd_flags)
                                try:
                                    if not _stat.S_ISREG(os.fstat(sfd).st_mode):
                                        raise ValueError(f"Source shard is not a regular file: {raw_cand}")
                                    src_handles[sname] = os.fdopen(sfd, "rb")
                                except BaseException:
                                    os.close(sfd)
                                    raise
                            sfh = src_handles[sname]
                            raw_ds = m_ent.get("data_start")
                            if isinstance(raw_ds, bool) or not isinstance(raw_ds, int) or raw_ds < 0:
                                raise ValueError(f"Invalid data_start in unloaded expert manifest for {k!r}: {raw_ds!r}")
                            off_begin, off_end = m_ent["data_offsets"]
                            src_fsize = int(os.fstat(sfh.fileno()).st_size)
                            if raw_ds + off_end > src_fsize:
                                raise ValueError(
                                    f"Unexpected EOF streaming unloaded expert {k!r} from {sname}: "
                                    f"slice end {raw_ds + off_end} exceeds shard size {src_fsize}"
                                )
                            sfh.seek(raw_ds + off_begin)
                            rem = nb
                            while rem > 0:
                                chunk = sfh.read(min(_UNLOADED_EXPERT_STREAM_CHUNK, rem))
                                if not chunk:
                                    raise ValueError(f"Unexpected EOF streaming unloaded expert {k!r} from {sname}")
                                slice_hash.update(chunk)
                                out_fh.write(chunk)
                                rem -= len(chunk)
                        actual_sha = slice_hash.hexdigest()
                        if actual_sha != expected_sha:
                            raise ValueError(
                                f"Donor slice SHA-256 mismatch for unloaded expert {k!r} from {sname}: "
                                f"expected {expected_sha}, got {actual_sha}"
                            )
                out_fh.flush()
                os.fsync(out_fh.fileno())
            staged_shards.append((tmp_path, final_path))

        if use_index:
            idx_final = out_dir / "model.safetensors.index.json"
            idx_tmp = out_dir / f"model.safetensors.index.json.{nonce}.tmp"
            idx_fd = os.open(str(idx_tmp), wr_flags, 0o600)
            tmp_files.append(idx_tmp)
            idx_obj = {"metadata": {"total_size": total_bytes}, "weight_map": weight_map}
            with os.fdopen(idx_fd, "wb") as idx_fh:
                idx_fh.write((json.dumps(idx_obj, indent=2, sort_keys=True) + "\n").encode("utf-8"))
                idx_fh.flush()
                os.fsync(idx_fh.fileno())
            staged_index = (idx_tmp, idx_final)

        # Phase 2: discover obsolete shards + configs, back up prior generation, then commit atomically.
        import re as _re

        out_root_real = os.path.normcase(os.path.realpath(str(out_dir)))
        out_prefix = out_root_real if out_root_real.endswith(os.sep) else out_root_real + os.sep
        stale_single = out_dir / "model.safetensors"
        stale_idx = out_dir / "model.safetensors.index.json"
        new_shard_names_norm = {os.path.normcase(final_p.name) for _tmp_p, final_p in staged_shards}
        obsolete_shards: list[Path] = []
        obsolete_seen: set[str] = set()
        _sharded_re = _re.compile(
            r"^(?:model-([0-9]{5})-of-([0-9]{5})\.safetensors|pytorch_model-([0-9]{5})-of-([0-9]{5})\.bin)$",
            _re.ASCII | _re.IGNORECASE,
        )
        _max_old_idx_bytes = 16 * 1024 * 1024

        def _is_owned_checkpoint_shard_name(name: str) -> bool:
            if (
                not name
                or "\x00" in name
                or "/" in name
                or "\\" in name
                or ":" in name
                or name in (".", "..")
            ):
                return False
            low = name.lower()
            if low.endswith(".cplm.safetensors"):
                return False
            if low in ("model.safetensors", "pytorch_model.bin"):
                return True
            match = _sharded_re.fullmatch(name)
            if match is None:
                return False
            idx_s, tot_s = (
                (match.group(1), match.group(2))
                if match.group(1) is not None
                else (match.group(3), match.group(4))
            )
            idx_i, tot_i = int(idx_s), int(tot_s)
            return 1 <= idx_i <= tot_i <= 99999

        def _add_obsolete(name: str) -> None:
            if not _is_owned_checkpoint_shard_name(name):
                return
            snorm = os.path.normcase(name)
            if snorm in new_shard_names_norm or snorm in obsolete_seen:
                return
            cand = out_dir / name
            try:
                _assert_no_symlink_or_reparse_chain(cand, label="obsolete checkpoint shard")
            except ValueError:
                return
            real_obs = os.path.normcase(os.path.realpath(str(cand)))
            if not real_obs.startswith(out_prefix) or os.path.dirname(real_obs) != out_root_real:
                return
            if os.path.isfile(real_obs):
                obsolete_seen.add(snorm)
                obsolete_shards.append(cand)

        if os.path.lexists(str(stale_idx)):
            try:
                _assert_no_symlink_or_reparse_chain(stale_idx, label="existing checkpoint index")
                if stale_idx.is_file():
                    real_stale_idx = os.path.normcase(os.path.realpath(str(stale_idx)))
                    if real_stale_idx.startswith(out_prefix) and os.path.dirname(real_stale_idx) == out_root_real:
                        ifd = os.open(real_stale_idx, rd_flags)
                        try:
                            if _stat.S_ISREG(os.fstat(ifd).st_mode):
                                with os.fdopen(ifd, "rb") as ifh:
                                    ifd = -1
                                    raw_old_idx = ifh.read(_max_old_idx_bytes + 1)
                                if len(raw_old_idx) <= _max_old_idx_bytes:
                                    old_idx_obj = json.loads(raw_old_idx.decode("utf-8"))
                                    old_wm = old_idx_obj.get("weight_map") if isinstance(old_idx_obj, dict) else None
                                    if isinstance(old_wm, dict):
                                        for old_sn in old_wm.values():
                                            if isinstance(old_sn, str):
                                                _add_obsolete(old_sn)
                        finally:
                            if ifd >= 0:
                                os.close(ifd)
            except (OSError, UnicodeDecodeError, ValueError):
                pass
        for existing in out_dir.iterdir():
            if not existing.is_symlink() and existing.is_file() and _sharded_re.fullmatch(existing.name):
                _add_obsolete(existing.name)

        gen_cfg = getattr(model, "generation_config", None)
        has_gen_writer = gen_cfg is not None and hasattr(gen_cfg, "save_pretrained")
        cfg_paths = [out_dir / "config.json"]
        if has_gen_writer:
            cfg_paths.append(out_dir / "generation_config.json")
        for _tmp_p, final_p in staged_shards:
            _backup_existing(final_p)
        if staged_index is not None:
            _backup_existing(staged_index[1])
            _backup_existing(stale_single)
        else:
            _backup_existing(stale_idx)
        for obs_p in obsolete_shards:
            _backup_existing(obs_p)
        for cfg_p in cfg_paths:
            _backup_existing(cfg_p, move_only=True)

        backed_up_paths_norm = {os.path.normcase(str(dst)) for dst, _bak in backups}
        for tmp_p, final_p in staged_shards:
            os.replace(tmp_p, final_p)
            if tmp_p in tmp_files:
                tmp_files.remove(tmp_p)
            if os.path.normcase(str(final_p)) not in backed_up_paths_norm:
                committed_new.append(final_p)

        if staged_index is not None:
            os.replace(staged_index[0], staged_index[1])
            if staged_index[0] in tmp_files:
                tmp_files.remove(staged_index[0])
            if os.path.normcase(str(staged_index[1])) not in backed_up_paths_norm:
                committed_new.append(staged_index[1])
            if stale_single.exists():
                stale_single.unlink()
        else:
            if stale_idx.exists():
                stale_idx.unlink()

        for obs_p in obsolete_shards:
            if (
                not _is_owned_checkpoint_shard_name(obs_p.name)
                or os.path.normcase(obs_p.name) in new_shard_names_norm
            ):
                continue
            try:
                _assert_no_symlink_or_reparse_chain(obs_p, label="obsolete checkpoint shard")
            except ValueError:
                continue
            real_unlink = os.path.normcase(os.path.realpath(str(obs_p)))
            if (
                real_unlink.startswith(out_prefix)
                and os.path.dirname(real_unlink) == out_root_real
                and _is_owned_checkpoint_shard_name(os.path.basename(real_unlink))
                and os.path.isfile(real_unlink)
            ):
                os.unlink(real_unlink)

        # Pre-enroll previously absent config destinations before calling writers so any
        # mid-write exception cleans up newly created partial config files during rollback.
        for cfg_p in cfg_paths:
            if os.path.normcase(str(cfg_p)) not in backed_up_paths_norm and cfg_p not in committed_new:
                committed_new.append(cfg_p)
        model.config.save_pretrained(out_dir)
        gen_cfg = getattr(model, "generation_config", None)
        if gen_cfg is not None and hasattr(gen_cfg, "save_pretrained"):
            gen_cfg.save_pretrained(out_dir)
    except BaseException:
        for dst, bak in reversed(backups):
            try:
                if bak.exists():
                    os.replace(bak, dst)
            except OSError:
                pass
        for new_p in reversed(committed_new):
            try:
                if os.path.lexists(str(new_p)) and (os.path.islink(str(new_p)) or not os.path.isdir(str(new_p))):
                    new_p.unlink()
            except OSError:
                pass
        raise
    else:
        for _dst, bak in backups:
            try:
                if bak.exists():
                    bak.unlink()
            except OSError:
                pass
    finally:
        for fh in src_handles.values():
            try:
                fh.close()
            except OSError:
                pass
        for tf in tmp_files:
            try:
                if tf.exists():
                    tf.unlink()
            except OSError:
                pass


@dataclass
class OrreryForwardCtx:
    """Everything one forward over one micro-batch shares besides the hidden state (``OrreryModel.prepare_ctx``).

    Built from ``input_ids`` (and the optional mask / positions / cache arguments) alone, so a pipeline stage that
    receives only the hidden state rebuilds an identical context from the same ``input_ids``: document ids and
    per-document positions, RoPE cos/sin, the intra-document attention masks (built eagerly, outside any
    checkpointed region) and the attention-mask views. ``attn_ctx.v_first`` is per-call state that ``run_blocks``
    sets from its ``v_first`` argument; nothing else is mutated after construction except ``cos``/``sin``/
    ``rope_dtype``, which ``embed`` recomputes if the embedding output dtype differs from the predicted one.

    Ownership: owned by the caller of ``prepare_ctx``; holds references (no copies) to ``input_ids``, the masks and
    ``cache``. Not thread-safe; use one context per micro-batch and thread. Move/copy: plain dataclass, never
    serialised.
    """

    input_ids: torch.Tensor | None
    batch_size: int
    seq_len: int
    past_len: int
    device: torch.device
    cache: OrreryCache | None
    use_cache: bool
    force_recurrent: bool
    recursions: int
    num_slots: int
    cur_mask: torch.Tensor | None
    kv_mask: torch.Tensor | None
    position_ids: torch.Tensor | None
    doc_positions: torch.Tensor | None
    attn_ctx: _AttnForwardCtx | None
    rope_dtype: torch.dtype
    cos: torch.Tensor | None = None
    sin: torch.Tensor | None = None


@dataclass
class OrreryStageOutput:
    """Result of ``OrreryModel.run_blocks`` over one layer range.

    ``hidden``: the residual stream after the range (pre final norm), [B, T, hidden].
    ``v_first``: the attn_value_residual stream after the range, [B, kv_heads, T, head_dim] (a transposed view of the
    first GQA layer's V), or None when the model has no value residual. It is the tensor that was passed in unless
    the range contains the first GQA layer (or a checkpointed block re-emits it).
    ``aux_sum`` / ``aux_layers``: the MoE balancing terms summed over the range and their count; the model-level aux
    loss is ``sum(aux_sum) / sum(aux_layers)`` over all ranges (None / 0 without routed experts).
    ``surprise_logits`` / ``surprise_scores``: adaptive-loop outputs (full-range runs only).
    """

    hidden: torch.Tensor
    v_first: torch.Tensor | None
    aux_sum: torch.Tensor | None
    aux_layers: int
    surprise_logits: torch.Tensor | None = None
    surprise_scores: torch.Tensor | None = None
    captured_hidden: torch.Tensor | None = None
    captured_trunk_hidden: torch.Tensor | None = None


def _unwrap_block_ffn(block: nn.Module) -> FlexOlmoMoEFFN | None:
    """Unwrap any ``_orig_mod`` compile/wrapper chain and return ``.ffn`` (or ``None`` for custom seam blocks)."""
    cur: Any = block
    while hasattr(cur, "_orig_mod"):
        cur = cur._orig_mod
    return getattr(cur, "ffn", None)


class OrreryModel(OrreryPreTrainedModel):
    # intra_doc_mask sanity check (runtime-only, never serialised): set once a batch with a document start was seen.
    _intra_doc_bos_seen: bool = False
    _intra_doc_bos_warned: bool = False
    # Selective activation checkpointing (runtime-only, never serialised; see set_checkpoint_layers): None = every
    # block is checkpointed when gradient checkpointing is on, else only the blocks at these stack positions.
    checkpoint_layers: frozenset[int] | None = None
    # Blocks never checkpointed even when gradient checkpointing is on (set_checkpoint_skip_layers); wins over
    # checkpoint_layers. Runtime-only. Empty = unchanged behaviour.
    checkpoint_skip_layers: frozenset[int] = frozenset()
    # Activation checkpoint policy (runtime-only, never serialised; see set_checkpoint_mode):
    # "full" = checkpoint whole blocks (default, 0 ULP unchanged), "sac" = op-level selective checkpointing
    # saving GEMM + attention outputs while recomputing cheap elementwise ops.
    checkpoint_mode: str = "full"

    def __init__(self, config: OrreryConfig):
        normalize_v3_config(config)
        normalize_delta_config(config)
        validate_core_v2_config(config)
        super().__init__(config)
        # Per-block partial activation checkpointing (runtime-only, never serialised;
        # maps stack position -> "attn_only" | "ffn_only"). Instance dict (not mutable class default).
        self.checkpoint_partial_layers: dict[int, str] = {}
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.embed_norm = (
            RMSNorm(config.hidden_size, eps=config.rms_norm_eps) if getattr(config, "embed_norm", False) else None
        )
        self.rotary_emb = RotaryEmbedding(
            config.head_dim,
            max_position_embeddings=config.max_position_embeddings,
            theta=config.rope_theta,
        )

        self.engram = EngramConditionalMemory(config) if config.use_engram else None
        self.prelude = nn.ModuleList(
            [OrreryBlock(config, lt) for lt in config.prelude_layer_types]
        )
        self.trunk = nn.ModuleList(
            [OrreryBlock(config, lt) for lt in config.trunk_layer_types]
        )
        self.coda = nn.ModuleList(
            [OrreryBlock(config, lt) for lt in config.coda_layer_types]
        )
        if getattr(config, "attn_value_residual", False):
            # First GQA layer in execution order (prelude, trunk, coda) provides v_first; every later one mixes it.
            vr_per_head = bool(getattr(config, "attn_value_residual_per_head", False))
            vr_dynamic = bool(getattr(config, "attn_value_residual_dynamic", False))
            seen_first = False
            for block in (*self.prelude, *self.trunk, *self.coda):
                if block.layer_type == "gqa":
                    block.mixer.enable_value_residual(
                        first=not seen_first, per_head=vr_per_head, dynamic=vr_dynamic
                    )
                    seen_first = True
        self.embed_dropout = float(getattr(config, "embed_dropout", 0.0))

        # Residual-pathway options (all default off: no parameters, no extra work in forward).
        n_stack = len(self.prelude) + len(self.trunk) + len(self.coda)
        self.unet_skip_gates = (
            UNetSkipGates(n_stack // 2) if getattr(config, "unet_skips", False) else None
        )
        self.smear = SmearGate(config.hidden_size) if getattr(config, "smear_gate", False) else None
        n_ve = int(getattr(config, "value_embeds", 0) or 0)
        if n_ve > 0:
            # k tables; the first k gqa layers (execution order) use tables 0..k-1 and the last k reuse them in order.
            kv_dim = config.num_key_value_heads * config.head_dim
            self.value_embeds = nn.ModuleList([nn.Embedding(config.vocab_size, kv_dim) for _ in range(n_ve)])
            gqa_blocks = [b for b in (*self.prelude, *self.trunk, *self.coda) if b.layer_type == "gqa"]
            for j, block in enumerate(gqa_blocks[:n_ve]):
                block.mixer.enable_value_embed(j)
            for j, block in enumerate(gqa_blocks[len(gqa_blocks) - n_ve :]):
                block.mixer.enable_value_embed(j)
        else:
            self.value_embeds = None

        self.loop_cond = (
            LoopStepConditioner(
                config.hidden_size, config.max_recursions, rank=config.loop_lora_rank
            )
            if getattr(config, "use_loop_cond", True)
            else None
        )
        if config.use_prelude_injection:
            self.inject_gate = nn.Linear(2 * config.hidden_size, config.hidden_size, bias=True)
            nn.init.zeros_(self.inject_gate.weight)
            nn.init.constant_(self.inject_gate.bias, -1.0)
        else:
            self.inject_gate = None

        if config.use_mor_gating:
            # Mixture-of-Recursions token-level adaptive residual gating across loop steps
            self.mor_router = nn.Linear(config.hidden_size, 1, bias=True)
            nn.init.zeros_(self.mor_router.weight)
            nn.init.constant_(self.mor_router.bias, 1.5)
        else:
            self.mor_router = None

        if config.use_value_residual:
            self.value_res_gate = nn.Parameter(torch.zeros(config.hidden_size))
        else:
            self.value_res_gate = None

        dc = _load_delta_core(config) if has_any_delta_pillar(config) else None
        v3c = _load_v3_core(config) if has_any_v3_pillar(config) else None
        if getattr(config, "use_boundary_deliberation", False) and v3c is not None:
            start, end = config.adaptive_loop_range
            self.adaptive_loop = v3c.BoundaryDeliberationLoop(
                config.hidden_size,
                start,
                end,
                max_passes=config.adaptive_max_passes,
                msg_rank=config.adaptive_msg_rank,
                threshold=config.adaptive_threshold,
                rms_norm_eps=config.rms_norm_eps,
                boundary_token_ids=getattr(config, "deliberation_boundary_ids", None),
            )
        elif getattr(config, "use_adaptive_loop", False):
            start, end = config.adaptive_loop_range
            self.adaptive_loop = dc.AdaptiveMiddleLoop(
                config.hidden_size,
                start,
                end,
                max_passes=config.adaptive_max_passes,
                msg_rank=config.adaptive_msg_rank,
                threshold=config.adaptive_threshold,
                rms_norm_eps=config.rms_norm_eps,
            )
        else:
            self.adaptive_loop = None

        if getattr(config, "use_pkm_memory", False):
            self.pkm = dc.ProductKeyMicroMemory(
                config.hidden_size,
                subkeys=config.pkm_subkeys,
                top_k=config.pkm_top_k,
                pkm_dim=config.pkm_dim,
                pkm_device=config.pkm_device,
                rms_norm_eps=config.rms_norm_eps,
            )
            if getattr(config, "use_key_ridge_vault", False) and v3c is not None:
                self.pkm.episodic_vault = v3c.KeyRidgeEpisodicVault(
                    config.hidden_size,
                    ridge_lambda=float(getattr(config, "key_ridge_lambda", 0.05)),
                )
            if config.pkm_layer_idx is not None:
                pkm_idx = int(config.pkm_layer_idx)
                if pkm_idx < 0 or pkm_idx > len(self.trunk):
                    raise ValueError(f"pkm_layer_idx={pkm_idx} out of bounds [0, {len(self.trunk)}]")
                if self.adaptive_loop is not None and self.adaptive_loop.start_idx < pkm_idx < self.adaptive_loop.end_idx:
                    raise ValueError(
                        f"pkm_layer_idx={pkm_idx} cannot lie strictly inside adaptive_loop_range="
                        f"{tuple(config.adaptive_loop_range)}"
                    )
                self._pkm_layer_idx = pkm_idx
            elif self.adaptive_loop is not None:
                self._pkm_layer_idx = self.adaptive_loop.end_idx
            else:
                self._pkm_layer_idx = max(1, len(self.trunk) // 2) if len(self.trunk) > 0 else 0
        else:
            self.pkm = None
            self._pkm_layer_idx = -1

        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.gradient_checkpointing = False

        self.post_init()
        # Re-apply Gated DeltaNet decay/write parameters and Engram gate bias after post_init
        for m in self.modules():
            if isinstance(m, GatedDeltaNetAttention):
                m._reset_decay_parameters()
            elif isinstance(m, GroupedQueryAttention):
                m.reset_value_residual()
                m.reset_value_embed()
            elif isinstance(m, (SmearGate, UNetSkipGates)):
                m.reset_parameters()
            elif isinstance(m, FlexOlmoMoEFFN):
                m.reset_hero_router()
            elif isinstance(m, EngramConditionalMemory):
                nn.init.constant_(m.gate_bias, -1.5)
        if self.inject_gate is not None:
            nn.init.zeros_(self.inject_gate.weight)
            nn.init.constant_(self.inject_gate.bias, -1.0)
        if self.mor_router is not None:
            nn.init.zeros_(self.mor_router.weight)
            nn.init.constant_(self.mor_router.bias, 1.5)
        if self.adaptive_loop is not None:
            self.adaptive_loop.reset_delta_parameters()
        if self.pkm is not None:
            self.pkm.reset_delta_parameters()
            if config.pkm_device == "cpu":
                self.pkm.place_table_on_cpu()

        if self.engram is not None and config.engram_device == "cpu":
            self.engram.place_table_on_cpu()

    def write_verified_episode(
        self,
        hidden_key: torch.Tensor,
        value_vec: torch.Tensor,
        receipt_sha256: str,
        **kwargs,
    ) -> dict[str, Any]:
        if self.pkm is None:
            raise ValueError("write_verified_episode requires use_pkm_memory=True")
        return self.pkm.write_verified_episode(hidden_key, value_vec, receipt_sha256, **kwargs)

    def query_episodic_vault(self, hidden_key: torch.Tensor, top_k: int = 3) -> list[dict[str, Any]]:
        if self.pkm is None:
            raise ValueError("query_episodic_vault requires use_pkm_memory=True")
        return self.pkm.query_episodic_vault(hidden_key, top_k=top_k)

    def router_requires_grad(self) -> bool:
        """True when at least one MoE router is trainable (the only case the aux loss can act on)."""
        for block in (*self.prelude, *self.trunk, *self.coda):
            ffn = _unwrap_block_ffn(block)
            if ffn is not None and ffn.num_experts > 1 and (
                ffn.router.weight.requires_grad
                or (ffn.hero_alpha is not None and ffn.hero_alpha.requires_grad)
            ):
                return True
        return False

    def _stack_blocks(self) -> list[nn.Module]:
        """Every block in execution order for one pass: prelude, trunk, coda. A block's index here is its stack
        position (``layer_range`` / ``checkpoint_layers`` index); for a trunk-only model it is the trunk layer index."""
        return [*self.prelude, *self.trunk, *self.coda]

    def split_blockers(self, num_recursions: int | None = None) -> list[str]:
        """Features that make the layer stack non-linear, so ``run_blocks`` refuses a partial ``layer_range``.

        Each one carries state from one stack position to a later, non-adjacent one (or re-runs blocks), which a
        range boundary would cut: recursion (trunk re-entry), the adaptive middle loop, PKM memory, the per-loop
        conditioner, MoR gating and the prelude-anchor value residual (trunk entry -> exit), and U-Net skips
        (first half -> second half). ``resid_dropout > 0`` is refused too: each block's dropout masks depend on the
        RNG stream position, which stages on different devices / processes do not share, so a split run would not be
        the single-device run. (Embedding dropout runs in ``embed``, on the first stage only, so it is not a blocker.)
        An empty list means a range boundary carries only the hidden state, the attn_value_residual ``v_first``
        stream and what ``prepare_ctx`` rebuilds from ``input_ids``.
        """
        recursions = self.config.num_recursions if num_recursions is None else int(num_recursions)
        blockers: list[str] = []
        if recursions != 1:
            blockers.append(f"num_recursions={recursions}")
        if self.adaptive_loop is not None:
            blockers.append("adaptive_loop")
        if self.pkm is not None:
            blockers.append("use_pkm_memory")
        if self.loop_cond is not None:
            blockers.append("use_loop_cond")
        if self.mor_router is not None:
            blockers.append("use_mor_gating")
        if self.value_res_gate is not None:
            blockers.append("use_value_residual")
        if self.unet_skip_gates is not None:
            blockers.append("unet_skips")
        if getattr(self.config, "use_hero_router", False) or any(
            getattr(_unwrap_block_ffn(b), "hero_alpha", None) is not None for b in (*self.prelude, *self.trunk, *self.coda)
        ):
            blockers.append("use_hero_router")
        resid_dropout = float(getattr(self.config, "resid_dropout", 0.0) or 0.0)
        if resid_dropout > 0.0:
            blockers.append(f"resid_dropout={resid_dropout:g}")
        return blockers

    def _validated_checkpoint_layers(self, layers: Collection[int] | None) -> frozenset[int] | None:
        if layers is None:
            return None
        n_stack = len(self.prelude) + len(self.trunk) + len(self.coda)
        out = frozenset(int(i) for i in layers)
        bad = sorted(i for i in out if not 0 <= i < n_stack)
        if bad:
            raise ValueError(f"checkpoint_layers {bad} out of range: stack positions are 0..{n_stack - 1}")
        return out

    def set_checkpoint_layers(self, layers: Collection[int] | None) -> None:
        """Selective activation checkpointing: with gradient checkpointing on, checkpoint only the blocks at these
        stack positions (``_stack_blocks`` order; trunk layer index for a trunk-only model). ``None`` restores the
        default (every block). Runtime-only: not in the config, the state dict or an export. Exact: checkpointing
        recomputes the same forward, so the choice changes memory and time only (dropout 0, as in the C1 recipe;
        with dropout > 0 the recompute replays the saved RNG state, also exact)."""
        self.checkpoint_layers = self._validated_checkpoint_layers(layers)

    def set_checkpoint_skip_layers(self, indices: Collection[int]) -> None:
        """With gradient checkpointing on, run the blocks at these flat stack positions (prelude, trunk, coda order)
        directly, without ``checkpoint()``: the complement form of ``set_checkpoint_layers`` (train_lm
        ``--grad-checkpoint-every``). Empty (the default) keeps every block checkpointed. Takes precedence over
        ``checkpoint_layers``. Runtime-only; exact (memory/time trade only)."""
        validated = self._validated_checkpoint_layers(indices)
        self.checkpoint_skip_layers = validated if validated is not None else frozenset()

    def set_checkpoint_mode(self, mode: str) -> None:
        """Set activation checkpointing mode: ``"full"`` (whole block, default) or ``"sac"`` (op-level selective
        checkpointing saving GEMMs + attention, recomputing cheap elementwise ops). Runtime-only; exact."""
        if not isinstance(mode, str) or mode not in GRAD_CHECKPOINT_MODES:
            raise ValueError(f"checkpoint_mode must be one of {GRAD_CHECKPOINT_MODES}, got {mode!r}")
        self.checkpoint_mode = mode

    def configure_selective_checkpointing(
        self,
        *,
        full_layers: Collection[int] = (),
        attn_layers: Collection[int] = (),
        ffn_layers: Collection[int] = (),
    ) -> list[str]:
        """Configure disjoint per-block ``full_block`` / ``attn_only`` / ``ffn_only`` activation checkpointing.

        Runtime-only and exact (``use_reentrant=False``). Requires ``gradient_checkpointing`` enabled,
        ``checkpoint_mode == "full"``, no ``checkpoint_skip_layers``, and a linear stack.
        """
        n_stack = len(self._stack_blocks())
        plan: dict[int, str] = {}
        for kind, group in (("full_block", full_layers), ("attn_only", attn_layers), ("ffn_only", ffn_layers)):
            for idx in group:
                if isinstance(idx, bool) or not isinstance(idx, int) or not (0 <= idx < n_stack):
                    raise ValueError(
                        f"Selective checkpoint index {idx!r} out of range: stack positions are 0..{n_stack - 1}"
                    )
                if idx in plan:
                    raise ValueError(
                        f"Layer {idx} assigned multiple checkpoint kinds ({plan[idx]!r} and {kind!r}); "
                        "layer sets must be mutually exclusive"
                    )
                plan[idx] = kind
        if not self.gradient_checkpointing:
            raise ValueError("configure_selective_checkpointing requires gradient_checkpointing enabled")
        if self.checkpoint_mode != "full":
            raise ValueError(
                f"configure_selective_checkpointing requires checkpoint_mode='full', got {self.checkpoint_mode!r}"
            )
        if self.checkpoint_skip_layers:
            raise ValueError("configure_selective_checkpointing cannot be combined with checkpoint_skip_layers")
        blockers = self.split_blockers()
        if blockers:
            raise ValueError(f"configure_selective_checkpointing requires a linear stack; blockers={blockers}")
        self.set_checkpoint_layers([i for i, kind in plan.items() if kind == "full_block"])
        self.checkpoint_partial_layers = {
            i: kind for i, kind in plan.items() if kind in ("attn_only", "ffn_only")
        }
        return [plan.get(i, "none") for i in range(n_stack)]

    def _wants_checkpoint(self, block: nn.Module, stack_idx: int | None, layers: frozenset[int] | None) -> bool:
        skip = self.checkpoint_skip_layers
        if layers is None and not skip:
            return True
        if stack_idx is None:
            stack_idx = next((i for i, b in enumerate(self._stack_blocks()) if b is block), -1)
        if stack_idx in skip:
            return False
        return layers is None or stack_idx in layers

    def _run_block(
        self,
        block: OrreryBlock,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: OrreryCache | None,
        slot_idx: int,
        use_cache: bool,
        force_recurrent: bool,
        cur_mask: torch.Tensor | None = None,
        kv_mask: torch.Tensor | None = None,
        attn_ctx: _AttnForwardCtx | None = None,
        value_embed: torch.Tensor | None = None,
        checkpoint: bool | None = None,
        prev_router_logits: torch.Tensor | None = None,
        return_router_logits: bool = False,
    ) -> tuple:
        """One block. ``checkpoint``: whether this block is checkpointed when gradient checkpointing is on (None =
        decide from ``self.checkpoint_layers`` by the block's stack position)."""
        ctx_kwargs: dict[str, Any] = {} if attn_ctx is None else {"attn_ctx": attn_ctx}
        if value_embed is not None:
            ctx_kwargs["value_embed"] = value_embed
        partial_kind: str | None = None
        if (
            self.checkpoint_partial_layers
            and self.gradient_checkpointing
            and self.training
            and not use_cache
            and not checkpoint
        ):
            raw_block = getattr(block, "_orig_mod", block)
            stack_idx = next(
                (i for i, b in enumerate(self._stack_blocks()) if getattr(b, "_orig_mod", b) is raw_block),
                -1,
            )
            partial_kind = self.checkpoint_partial_layers.get(stack_idx)
        if partial_kind is not None:
            raw_block = getattr(block, "_orig_mod", block)
            raw_ffn = _unwrap_block_ffn(raw_block)
            track_vr = bool(attn_ctx is not None and attn_ctx.value_residual)
            track_alf = bool(
                raw_ffn is not None
                and raw_ffn.num_experts > 1
                and raw_ffn.use_aux_loss_free_router
                and raw_ffn._active_branch_expert is None
            )
            p_kw = dict(ctx_kwargs)
            if track_vr:
                p_kw["v_first_in"] = attn_ctx.v_first
                p_kw["return_v_first"] = True
            if track_alf:
                p_kw["return_expert_load"] = True
            if prev_router_logits is not None:
                p_kw["prev_router_logits"] = prev_router_logits
            if return_router_logits:
                p_kw["return_router_logits"] = True
            p_res = raw_block._forward_partial_checkpoint(
                x,
                cos=cos,
                sin=sin,
                partial_kind=partial_kind,
                slot_idx=slot_idx,
                force_recurrent=force_recurrent,
                cur_mask=cur_mask,
                kv_mask=kv_mask,
                **p_kw,
            )
            out = p_res[0]
            aux = p_res[1]
            tail_idx = 2
            if track_vr:
                attn_ctx.v_first = p_res[tail_idx]
                tail_idx += 1
            if track_alf and raw_ffn is not None:
                raw_ffn._accumulate_expert_load_(p_res[tail_idx])
                tail_idx += 1
            router_logits_next = p_res[tail_idx] if return_router_logits else None
            eff_aux = aux if self.config.num_experts > 1 else None
            if return_router_logits:
                return out, eff_aux, router_logits_next
            return out, eff_aux
        if (
            self.gradient_checkpointing
            and self.training
            and not use_cache
            and (checkpoint if checkpoint is not None else self._wants_checkpoint(block, None, self.checkpoint_layers))
        ):
            # Functional v_first, aux-loss-free load & HERO router-logit threading: never mutate attn_ctx.v_first or
            # _expert_load_sum inside the checkpointed closure, so non-reentrant checkpointing (full/SAC)
            # and torch.compile never double-count during backward recomputation.
            ckpt_kwargs: dict[str, Any] = {"use_reentrant": False}
            if self.checkpoint_mode == "sac":
                ckpt_kwargs["context_fn"] = _sac_context_fn
            elif self.checkpoint_mode != "full":
                raise ValueError(
                    f"checkpoint_mode must be one of {GRAD_CHECKPOINT_MODES}, got {self.checkpoint_mode!r}"
                )
            raw_ffn = _unwrap_block_ffn(block)
            track_vr = bool(attn_ctx is not None and attn_ctx.value_residual)
            track_alf = bool(
                raw_ffn is not None
                and raw_ffn.num_experts > 1
                and raw_ffn.use_aux_loss_free_router
                and raw_ffn._active_branch_expert is None
            )

            def _ckpt_fn(
                h: torch.Tensor,
                v_first: torch.Tensor | None,
                prev_rl: torch.Tensor | None,
            ):
                b_kw = dict(ctx_kwargs)
                if track_vr:
                    b_kw["v_first_in"] = v_first
                    b_kw["return_v_first"] = True
                if track_alf:
                    b_kw["return_expert_load"] = True
                if prev_rl is not None:
                    b_kw["prev_router_logits"] = prev_rl
                if return_router_logits:
                    b_kw["return_router_logits"] = True
                res = block(
                    h,
                    cos=cos,
                    sin=sin,
                    cache=None,
                    slot_idx=slot_idx,
                    use_cache=False,
                    force_recurrent=force_recurrent,
                    cur_mask=cur_mask,
                    kv_mask=kv_mask,
                    **b_kw,
                )
                out_h = res[0]
                aux_val = h.new_zeros(()) if res[1] is None else res[1]
                return (out_h, aux_val, *res[2:])

            v_in = attn_ctx.v_first if track_vr else None
            ckpt_res = torch.utils.checkpoint.checkpoint(
                _ckpt_fn, x, v_in, prev_router_logits, **ckpt_kwargs
            )
            out = ckpt_res[0]
            aux = ckpt_res[1]
            tail_idx = 2
            if track_vr:
                attn_ctx.v_first = ckpt_res[tail_idx]
                tail_idx += 1
            if track_alf and raw_ffn is not None:
                raw_ffn._accumulate_expert_load_(ckpt_res[tail_idx])
                tail_idx += 1
            router_logits_next = ckpt_res[tail_idx] if return_router_logits else None
            eff_aux = aux if self.config.num_experts > 1 else None
            if return_router_logits:
                return out, eff_aux, router_logits_next
            return out, eff_aux
        if prev_router_logits is not None:
            ctx_kwargs["prev_router_logits"] = prev_router_logits
        if return_router_logits:
            ctx_kwargs["return_router_logits"] = True
        return block(
            x, cos=cos, sin=sin, cache=cache, slot_idx=slot_idx,
            use_cache=use_cache, force_recurrent=force_recurrent,
            cur_mask=cur_mask, kv_mask=kv_mask, **ctx_kwargs,
        )

    # --- forward seams ---------------------------------------------------------------------------------------------
    # forward == prepare_ctx -> embed -> run_blocks (whole stack) -> norm. A pipeline runs the same seams per stage:
    # the first stage prepare_ctx + embed + run_blocks(range 0), later stages prepare_ctx (rebuilt from input_ids) +
    # run_blocks(their range, v_first), and the stage holding the LM head OrreryForCausalLM.head_loss.

    def _embed_dtype(self, inputs_embeds: torch.Tensor | None) -> torch.dtype:
        """The dtype ``embed`` produces before Engram (the RoPE table dtype ``forward`` has always used)."""
        dtype = inputs_embeds.dtype if inputs_embeds is not None else self.embed_tokens.weight.dtype
        if self.embed_norm is not None:
            # RMSNorm returns ``normed.to(input dtype) * weight``.
            dtype = torch.promote_types(dtype, self.embed_norm.weight.dtype)
        return dtype

    def _rope_tables(self, ctx: OrreryForwardCtx, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        # Keep RoPE cos/sin tables in at least FP32 (arXiv:2411.13476); `apply_rope` casts output back to x.dtype.
        table_dtype = torch.float32 if dtype in (torch.bfloat16, torch.float16) else dtype
        if ctx.position_ids is None and ctx.doc_positions is not None:
            return self.rotary_emb(ctx.doc_positions, dtype=table_dtype, max_pos=ctx.seq_len - 1)
        if ctx.position_ids is None:
            if ctx.kv_mask is not None:
                pos_from_mask = (ctx.kv_mask.long().cumsum(dim=-1) - 1).clamp(min=0)[:, -ctx.seq_len:]
                return self.rotary_emb(pos_from_mask, dtype=table_dtype, max_pos=ctx.kv_mask.shape[1] - 1)
            return self.rotary_emb(
                position_ids=None,
                dtype=table_dtype,
                past_len=ctx.past_len,
                seq_len=ctx.seq_len,
                device=ctx.device,
            )
        pos = ctx.position_ids.unsqueeze(0) if ctx.position_ids.ndim == 1 else ctx.position_ids
        return self.rotary_emb(pos, dtype=table_dtype)

    def _prebuild_doc_masks(self, attn_ctx: _AttnForwardCtx, device: torch.device) -> None:
        """Build the intra-document masks the GQA layers of this model will read, now, outside every block.

        Built lazily inside the first GQA block instead, the mask is created inside a checkpointed (and, with
        ``--compile-mode blocks``, compiled) region on the forward but already exists on the recompute, so the two
        take different paths (F143: CheckpointError "recomputed values ... have different metadata").
        """
        backends = {
            b.mixer.intra_doc_backend for b in self._stack_blocks() if getattr(b, "layer_type", None) == "gqa"
        }
        backends &= set(INTRA_DOC_BACKENDS)  # an unknown name raises in _doc_attention; build nothing for it
        if any(_intra_doc_uses_flex(b, device.type) for b in backends):
            if device.type == "cuda" and attn_ctx.kv_valid is None and _rocm_varlen_attn_available():
                attn_ctx.varlen_meta()
            else:
                attn_ctx.block_mask()
        if any(not _intra_doc_uses_flex(b, device.type) for b in backends):
            attn_ctx.dense_mask()

    def prepare_ctx(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: OrreryCache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        num_recursions: int | None = None,
        force_recurrent: bool = False,
        packed_doc_mask: bool | None = None,
        causal_right_padding: bool = False,
        *,
        rope_dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> OrreryForwardCtx:
        """Validate the inputs and build the per-micro-batch context (see ``OrreryForwardCtx``).

        Covers the cache resolution, the attention-mask views, document ids / per-document positions and the
        intra-document masks (``intra_doc_mask``, training mode or ``packed_doc_mask=True``), and RoPE cos/sin.
        ``inputs_embeds`` is only read for its shape, device and dtype. ``rope_dtype`` overrides the RoPE table dtype
        (default: the dtype ``embed`` will produce, which is what ``forward`` uses) and ``device`` the device the
        context is built on (default: the embedding's device, or ``inputs_embeds``'s), so a pipeline stage that does
        not hold the embedding can still build it. ``device`` requires an explicit ``rope_dtype``: such a stage never
        runs ``embed``, so nothing would correct a mispredicted RoPE dtype there. Raises the errors ``forward`` always
        has (input validation now runs before the embedding lookup). Must run outside any checkpointed region.
        """
        if device is not None and rope_dtype is None:
            raise ValueError(
                "prepare_ctx(device=...) needs an explicit rope_dtype (the embedding output dtype of the stage that "
                "embeds, e.g. torch.float32): a stage without the embedding cannot predict or correct it."
            )
        had_past_key_values = past_key_values is not None
        use_cache = bool(use_cache) if use_cache is not None else False
        if past_key_values is not None and not isinstance(past_key_values, OrreryCache):
            other_len = past_key_values.get_seq_length() if hasattr(past_key_values, "get_seq_length") else 0
            if other_len > 0:
                raise TypeError(
                    f"OrreryModel requires OrreryCache for non-empty past states, got {type(past_key_values).__name__}."
                )
            past_key_values = OrreryCache() if use_cache else None
        if use_cache and past_key_values is None:
            past_key_values = OrreryCache()
        cache = past_key_values if isinstance(past_key_values, OrreryCache) else None

        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("Either input_ids or inputs_embeds must be provided.")
            bsz, seq_len = input_ids.shape
            ctx_device = self.embed_tokens.weight.device
        else:
            bsz, seq_len, _ = inputs_embeds.shape
            ctx_device = inputs_embeds.device
        device = ctx_device if device is None else torch.device(device)

        if self.engram is not None and input_ids is None:
            raise ValueError(
                "Engram is enabled (config.use_engram=True) and hashes token ids, so `inputs_embeds` without "
                "`input_ids` would silently skip it. Pass `input_ids` (optionally together with `inputs_embeds`)."
            )

        if self.value_embeds is not None and input_ids is None:
            raise ValueError(
                "value_embeds is enabled (config.value_embeds > 0) and looks tokens up by id, so `inputs_embeds` "
                "without `input_ids` cannot be used. Pass `input_ids`."
            )

        past_len = cache.get_seq_length() if cache is not None else 0

        recursions = self.config.num_recursions if num_recursions is None else int(num_recursions)
        if recursions != 1 and (self.unet_skip_gates is not None or self.value_embeds is not None):
            raise ValueError(
                f"unet_skips / value_embeds are defined over one pass through the layer stack; got num_recursions={recursions}."
            )
        extra_mid_slots = (
            (self.adaptive_loop.max_passes - 1) * (self.adaptive_loop.end_idx - self.adaptive_loop.start_idx)
            if self.adaptive_loop is not None
            else 0
        )
        num_slots = len(self.prelude) + (len(self.trunk) + extra_mid_slots) * recursions + len(self.coda)
        cached_slots = getattr(cache, "_num_slots", None) if cache is not None else None
        if cached_slots is not None and cached_slots != num_slots:
            raise ValueError(
                f"Cache was filled by {cached_slots} block executions but this call runs {num_slots} "
                f"(num_recursions={recursions}). Prefill and decode must use the same num_recursions; "
                "a different count would silently drop or misalign per-slot history."
            )

        cur_mask: torch.Tensor | None = None
        kv_mask: torch.Tensor | None = None
        if attention_mask is not None:
            if attention_mask.ndim != 2:
                raise ValueError(
                    f"OrreryModel expects 2D attention_mask [B, T] or [B, past_len+T], got {tuple(attention_mask.shape)}"
                )
            am = attention_mask.to(device=device)
            if am.shape[1] == past_len + seq_len:
                kv_mask = am
                cur_mask = am[:, -seq_len:]
            elif am.shape[1] == seq_len and past_len > 0:
                cur_mask = am
                if cache is not None and cache.kv_valid_mask is not None and cache.kv_valid_mask.shape[1] >= past_len:
                    past_mask = cache.kv_valid_mask[:, :past_len].to(device=device, dtype=am.dtype)
                else:
                    past_mask = am.new_ones(bsz, past_len)
                kv_mask = torch.cat([past_mask, am], dim=1)
            else:
                raise ValueError(
                    f"attention_mask length {am.shape[1]} does not match past_len+seq_len ({past_len + seq_len}) or seq_len ({seq_len})"
                )
        elif past_len > 0 and cache is not None and getattr(cache, "_kv_has_pad", False) and cache.kv_valid_mask is not None and cache.kv_valid_mask.shape[1] >= past_len:
            past_mask_b = cache.kv_valid_mask[:, :past_len].to(device=device)
            cur_ones = torch.ones((bsz, seq_len), device=device, dtype=torch.long)
            kv_mask = torch.cat([past_mask_b.to(dtype=torch.long), cur_ones], dim=1)
            cur_mask = cur_ones

        # Packed-row attention: each document (starting at a BOS token) attends only to itself, and its RoPE positions
        # restart at 0. By default it is training-only (``packed_doc_mask=None`` follows ``self.training``), so
        # eval/generation run the ordinary causal path and a model trained with intra_doc_mask still decodes normally.
        # A validation loop that scores packed multi-document rows passes ``packed_doc_mask=True`` to measure the same
        # regime the model trains in (still refused with a cache); ``False`` forces the plain causal path in training.
        attn_ctx: _AttnForwardCtx | None = None
        doc_positions: torch.Tensor | None = None
        use_value_residual_mix = bool(getattr(self.config, "attn_value_residual", False))
        intra_doc_cfg = bool(getattr(self.config, "intra_doc_mask", False))
        if packed_doc_mask and not intra_doc_cfg:
            raise ValueError("packed_doc_mask=True needs a config with intra_doc_mask=True.")
        use_doc_mask = self.training if packed_doc_mask is None else bool(packed_doc_mask)
        if intra_doc_cfg and use_doc_mask:
            if use_cache or had_past_key_values:
                raise ValueError(
                    "intra_doc_mask=True is a training-time packed-row mask: it cannot be used with use_cache=True "
                    "or past_key_values."
                )
            if input_ids is None:
                raise ValueError("intra_doc_mask=True needs `input_ids` to find document boundaries.")
            if position_ids is not None:
                raise ValueError(
                    "intra_doc_mask=True derives per-document RoPE positions itself; do not pass position_ids."
                )
            bos_id = getattr(self.config, "bos_token_id", None)
            if bos_id is None:
                raise ValueError("intra_doc_mask=True needs config.bos_token_id to mark document starts.")
            is_bos = input_ids == bos_id
            if not self._intra_doc_bos_seen and not (hasattr(torch, "compiler") and torch.compiler.is_compiling()):
                # Until a batch with a document start is seen, check each one (one host sync); a whole batch with none
                # means the mask is a plain causal mask, almost always a packer/tokenizer id mismatch.
                if bool(is_bos.any()):
                    self._intra_doc_bos_seen = True
                elif not self._intra_doc_bos_warned:
                    self._intra_doc_bos_warned = True
                    _LOGGER.warning(
                        "intra_doc_mask=True but no token in this batch equals config.bos_token_id=%s: the mask is "
                        "a plain causal mask and RoPE positions do not restart. Check that the packer's document-start "
                        "id matches config.bos_token_id.",
                        bos_id,
                    )
            doc_ids = is_bos.long().cumsum(dim=-1)
            idx = torch.arange(seq_len, device=device).unsqueeze(0).expand_as(doc_ids)
            doc_start = torch.cummax(torch.where(is_bos, idx, torch.zeros_like(idx)), dim=-1).values
            doc_positions = idx - doc_start
            precomputed_varlen = _consume_precomputed_rocm_varlen_meta(input_ids)
            attn_ctx = _AttnForwardCtx(
                doc_ids=doc_ids,
                kv_valid=None if cur_mask is None else cur_mask.bool(),
                value_residual=use_value_residual_mix,
                rocm_varlen_meta=precomputed_varlen,
            )
            self._prebuild_doc_masks(attn_ctx, device)
        elif use_value_residual_mix or (causal_right_padding and kv_mask is not None and past_len == 0):
            attn_ctx = _AttnForwardCtx(
                value_residual=use_value_residual_mix,
                causal_right_padding=bool(causal_right_padding and kv_mask is not None and past_len == 0),
            )

        ctx = OrreryForwardCtx(
            input_ids=input_ids,
            batch_size=int(bsz),
            seq_len=int(seq_len),
            past_len=int(past_len),
            device=device,
            cache=cache,
            use_cache=use_cache,
            force_recurrent=bool(force_recurrent),
            recursions=recursions,
            num_slots=num_slots,
            cur_mask=cur_mask,
            kv_mask=kv_mask,
            position_ids=position_ids,
            doc_positions=doc_positions,
            attn_ctx=attn_ctx,
            rope_dtype=self._embed_dtype(inputs_embeds) if rope_dtype is None else rope_dtype,
        )
        ctx.cos, ctx.sin = self._rope_tables(ctx, ctx.rope_dtype)
        return ctx

    def embed(self, ctx: OrreryForwardCtx, inputs_embeds: torch.FloatTensor | None = None) -> torch.Tensor:
        """Token embedding (or ``inputs_embeds``), embed norm, embed dropout, token smear and Engram: the residual
        stream entering the first block, [B, T, hidden]. Reads ``ctx.input_ids``; updates the cache's smear / Engram
        state when ``ctx.use_cache``."""
        input_ids = ctx.input_ids
        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("Either input_ids or inputs_embeds must be provided.")
            x = self.embed_tokens(input_ids)
        else:
            x = inputs_embeds
        if self.embed_norm is not None:
            x = self.embed_norm(x)
        if self.embed_dropout > 0.0:
            x = F.dropout(x, p=self.embed_dropout, training=self.training)

        cache = ctx.cache
        if self.smear is not None:
            # Token smear on the embedding output. Under the training-time packed-row mask a document's first token (BOS)
            # is not smeared from the previous document; pad rows never feed a real token.
            smear_boundary: torch.Tensor | None = None
            if ctx.attn_ctx is not None and ctx.attn_ctx.doc_ids is not None:
                smear_boundary = input_ids == self.config.bos_token_id
            x, smear_last = self.smear(
                x,
                prev=cache.smear_prev if cache is not None else None,
                boundary=smear_boundary,
                valid=ctx.cur_mask,
            )
            if ctx.use_cache and cache is not None:
                cache.smear_prev = smear_last

        if x.dtype != ctx.rope_dtype:
            # The RoPE tables stay in at least FP32; only rebuild when the effective table dtype changes (e.g. FP64).
            prev_table_dtype = torch.float32 if ctx.rope_dtype in (torch.bfloat16, torch.float16) else ctx.rope_dtype
            next_table_dtype = torch.float32 if x.dtype in (torch.bfloat16, torch.float16) else x.dtype
            ctx.rope_dtype = x.dtype
            if next_table_dtype != prev_table_dtype:
                ctx.cos, ctx.sin = self._rope_tables(ctx, x.dtype)

        if self.engram is not None and input_ids is not None:
            engram_doc_pos = (
                ctx.doc_positions
                if (ctx.attn_ctx is not None and ctx.attn_ctx.doc_ids is not None)
                else None
            )
            x = self.engram(
                input_ids,
                x,
                cache=cache,
                use_cache=ctx.use_cache,
                attention_mask=ctx.cur_mask,
                doc_positions=engram_doc_pos,
            )
        return x

    def run_blocks(
        self,
        x: torch.Tensor,
        ctx: OrreryForwardCtx,
        layer_range: tuple[int, int] | None = None,
        v_first: torch.Tensor | None = None,
        *,
        checkpoint_layers: Collection[int] | None = None,
        capture_recursion: int | None = None,
    ) -> OrreryStageOutput:
        """Run the blocks at stack positions ``[start, end)`` (``_stack_blocks`` order).

        ``layer_range=None`` runs the whole stack through the same loop ``forward`` has always used, for every
        architecture; an explicit range runs the linear-stack loop (also for ``(0, n)``).

        ``v_first`` is the attn_value_residual stream produced by the first GQA layer: None when the range contains
        that layer (or the model has no value residual), else the tensor an earlier range returned. A partial range
        needs a linear stack (``split_blockers()`` empty); the whole stack runs every architecture. Blocks are
        indexed by stack position, so a pipeline stage that drops blocks it does not own must keep the positions
        (replace, do not delete). ``checkpoint_layers`` overrides ``self.checkpoint_layers`` for this call.
        """
        n_stack = len(self.prelude) + len(self.trunk) + len(self.coda)
        start, end = (0, n_stack) if layer_range is None else (int(layer_range[0]), int(layer_range[1]))
        if not 0 <= start <= end <= n_stack:
            raise ValueError(f"layer_range {layer_range!r} is not within the {n_stack}-block stack")
        attn_ctx = ctx.attn_ctx
        if v_first is not None and (attn_ctx is None or not attn_ctx.value_residual):
            raise ValueError("v_first was passed, but this model/context has no attn_value_residual stream.")
        layers = (
            self.checkpoint_layers if checkpoint_layers is None else self._validated_checkpoint_layers(checkpoint_layers)
        )
        blockers = self.split_blockers(ctx.recursions)
        if blockers and (start, end) != (0, n_stack):
            raise ValueError(
                f"run_blocks over a partial layer range needs a linear layer stack; this model uses: {', '.join(blockers)}"
            )
        if capture_recursion is not None:
            if isinstance(capture_recursion, bool) or not isinstance(capture_recursion, int):
                raise ValueError(f"capture_recursion must be an int or None, got {capture_recursion!r}")
            if not (1 <= capture_recursion <= ctx.recursions):
                raise ValueError(
                    f"capture_recursion={capture_recursion} out of bounds [1, {ctx.recursions}]"
                )
            if layer_range is not None:
                raise ValueError("capture_recursion cannot be combined with a partial layer_range")
        if attn_ctx is not None:
            attn_ctx.v_first = v_first
            if attn_ctx._use_rocm_varlen and attn_ctx._rocm_varlen_meta is not None:
                global _ACTIVE_ROCM_VARLEN_META
                _ACTIVE_ROCM_VARLEN_META = attn_ctx._rocm_varlen_meta
        captured_slot: dict[str, torch.Tensor | None] | None = (
            {} if capture_recursion is not None else None
        )
        if layer_range is None or blockers:
            # The default (forward's) path never depends on split_blockers being complete: it is the whole-stack
            # loop for every architecture. Only an explicit range takes the linear-stack loop.
            x, total_aux, aux_layers, s_logits, s_scores = self._run_stack_full(
                x,
                ctx,
                layers,
                capture_recursion=capture_recursion,
                captured_out=captured_slot,
            )
        else:
            x, total_aux, aux_layers = self._run_stack_range(x, ctx, start, end, layers)
            s_logits = s_scores = None
        return OrreryStageOutput(
            hidden=x,
            v_first=attn_ctx.v_first if attn_ctx is not None else None,
            aux_sum=total_aux,
            aux_layers=aux_layers,
            surprise_logits=s_logits,
            surprise_scores=s_scores,
            captured_hidden=captured_slot.get("hidden") if captured_slot is not None else None,
            captured_trunk_hidden=captured_slot.get("trunk_hidden") if captured_slot is not None else None,
        )

    def _run_stack_range(
        self, x: torch.Tensor, ctx: OrreryForwardCtx, start: int, end: int, layers: frozenset[int] | None
    ) -> tuple[torch.Tensor, torch.Tensor | None, int]:
        """Linear stack: block at stack position p runs as cache slot p (one pass, no adaptive loop)."""
        stack = self._stack_blocks()
        # Per-token value embeddings: one lookup per table, shared by the layers that use it within this call. Kept
        # out of OrreryBlock.forward so a per-block torch.compile never sees state that crosses blocks.
        ve_tables: dict[int, torch.Tensor] = {}
        total_aux: torch.Tensor | None = None
        aux_layers = 0
        for pos in range(start, end):
            block = stack[pos]
            ve = None
            if self.value_embeds is not None and block.layer_type == "gqa" and block.mixer.ve_table is not None:
                table = block.mixer.ve_table
                ve = ve_tables.get(table)
                if ve is None:
                    ve = ve_tables[table] = self.value_embeds[table](ctx.input_ids)
            x, aux = self._run_block(
                block, x, ctx.cos, ctx.sin, ctx.cache, pos, ctx.use_cache, ctx.force_recurrent,
                cur_mask=ctx.cur_mask, kv_mask=ctx.kv_mask, attn_ctx=ctx.attn_ctx, value_embed=ve,
                checkpoint=self._wants_checkpoint(block, pos, layers),
            )
            if aux is not None:
                total_aux = aux if total_aux is None else total_aux + aux
                aux_layers += 1
        return x, total_aux, aux_layers

    def _run_stack_full(
        self,
        x: torch.Tensor,
        ctx: OrreryForwardCtx,
        layers: frozenset[int] | None,
        *,
        capture_recursion: int | None = None,
        captured_out: dict[str, torch.Tensor | None] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, int, torch.Tensor | None, torch.Tensor | None]:
        """The whole stack for every architecture (recursion, adaptive loop, PKM, U-Net skips, ...)."""
        input_ids = ctx.input_ids
        cos, sin = ctx.cos, ctx.sin
        cache, use_cache, force_recurrent = ctx.cache, ctx.use_cache, ctx.force_recurrent
        cur_mask, kv_mask, attn_ctx = ctx.cur_mask, ctx.kv_mask, ctx.attn_ctx
        recursions = ctx.recursions

        total_aux: torch.Tensor | None = None
        aux_layers = 0
        slot = 0

        # Per-token value embeddings (one lookup per table) and the U-Net skip bookkeeping. Both live out here, not in
        # OrreryBlock.forward, so a per-block torch.compile never sees state that crosses blocks.
        ve_tables = None if self.value_embeds is None else [emb(input_ids) for emb in self.value_embeds]
        skip_gates = None if self.unet_skip_gates is None else self.unet_skip_gates.gate
        n_stack = len(self.prelude) + len(self.trunk) + len(self.coda)
        n_skips = n_stack // 2
        skip_saved: dict[int, torch.Tensor] = {}
        stack_pos = 0
        n_prelude = len(self.prelude)
        use_hero = int(getattr(self.config, "num_experts", 1) or 1) > 1 and (
            bool(getattr(self.config, "use_hero_router", False))
            or any(getattr(_unwrap_block_ffn(b), "hero_alpha", None) is not None for b in (*self.prelude, *self.trunk, *self.coda))
        )
        prev_router_logits: torch.Tensor | None = None
        captured_trunk_hidden: torch.Tensor | None = None
        captured_v_first: torch.Tensor | None = None
        captured_prev_rl: torch.Tensor | None = None

        def _step(block: OrreryBlock, h: torch.Tensor, slot_idx: int) -> tuple[torch.Tensor, torch.Tensor | None]:
            nonlocal stack_pos, prev_router_logits
            pos = stack_pos
            stack_pos += 1
            if skip_gates is not None and pos >= n_stack - n_skips:
                src = n_stack - 1 - pos
                h = h + skip_gates[src].to(h.dtype) * skip_saved.pop(src)
            ve = None
            if ve_tables is not None and block.layer_type == "gqa" and block.mixer.ve_table is not None:
                ve = ve_tables[block.mixer.ve_table]
            if use_hero:
                h, aux_out, prev_router_logits = self._run_block(
                    block, h, cos, sin, cache, slot_idx, use_cache, force_recurrent,
                    cur_mask=cur_mask, kv_mask=kv_mask, attn_ctx=attn_ctx, value_embed=ve,
                    checkpoint=self._wants_checkpoint(block, None, layers),
                    prev_router_logits=prev_router_logits,
                    return_router_logits=True,
                )
            else:
                h, aux_out = self._run_block(
                    block, h, cos, sin, cache, slot_idx, use_cache, force_recurrent,
                    cur_mask=cur_mask, kv_mask=kv_mask, attn_ctx=attn_ctx, value_embed=ve,
                    checkpoint=self._wants_checkpoint(block, None, layers),
                )
            if skip_gates is not None and pos < n_skips:
                skip_saved[pos] = h
            return h, aux_out

        # 1. Prelude
        for block in self.prelude:
            x, aux = _step(block, x, slot)
            if aux is not None:
                total_aux = aux if total_aux is None else total_aux + aux
                aux_layers += 1
            slot += 1

        # 2. Weight-Tied Recursive Hybrid Trunk
        prelude_anchor = x
        last_surprise_logits: torch.Tensor | None = None
        last_surprise_scores: torch.Tensor | None = None
        for r in range(recursions):
            if r > 0 and self.inject_gate is not None:
                g = torch.sigmoid(self.inject_gate(torch.cat([x, prelude_anchor], dim=-1)))
                x = x * (1.0 - g) + prelude_anchor * g

            x_before_loop = x
            if self.loop_cond is not None:
                x = self.loop_cond(x, r)

            if self.adaptive_loop is None:
                for b_idx, block in enumerate(self.trunk):
                    if self.pkm is not None and b_idx == self._pkm_layer_idx:
                        x = self.pkm(x, attention_mask=cur_mask)
                    x, aux = _step(block, x, slot)
                    if aux is not None:
                        total_aux = aux if total_aux is None else total_aux + aux
                        aux_layers += 1
                    slot += 1
                if self.pkm is not None and self._pkm_layer_idx == len(self.trunk):
                    x = self.pkm(x, attention_mask=cur_mask)
            else:
                start_idx, end_idx = self.adaptive_loop.start_idx, self.adaptive_loop.end_idx
                full_tokens = int(x.shape[0]) * int(x.shape[1])
                for b_idx in range(start_idx):
                    if self.pkm is not None and b_idx == self._pkm_layer_idx:
                        x = self.pkm(x, attention_mask=cur_mask)
                    if use_hero:
                        x, aux, prev_router_logits = self._run_block(
                            self.trunk[b_idx], x, cos, sin, cache, slot, use_cache, force_recurrent,
                            cur_mask=cur_mask, kv_mask=kv_mask, attn_ctx=attn_ctx,
                            checkpoint=self._wants_checkpoint(self.trunk[b_idx], n_prelude + b_idx, layers),
                            prev_router_logits=prev_router_logits,
                            return_router_logits=True,
                        )
                    else:
                        x, aux = self._run_block(
                            self.trunk[b_idx], x, cos, sin, cache, slot, use_cache, force_recurrent,
                            cur_mask=cur_mask, kv_mask=kv_mask, attn_ctx=attn_ctx,
                            checkpoint=self._wants_checkpoint(self.trunk[b_idx], n_prelude + b_idx, layers),
                        )
                    if aux is not None:
                        total_aux = aux if total_aux is None else total_aux + aux
                        aux_layers += 1
                    slot += 1
                if self.pkm is not None and self._pkm_layer_idx == start_idx:
                    x = self.pkm(x, attention_mask=cur_mask)

                extra_mid_kw = (
                    {"input_ids": input_ids}
                    if getattr(self.adaptive_loop, "accepts_input_ids", False)
                    else {}
                )
                if use_hero:
                    def _run_mid_block(
                        blk: OrreryBlock,
                        h_mid: torch.Tensor,
                        *mid_args: Any,
                        _full_toks: int = full_tokens,
                        **mid_kwargs: Any,
                    ) -> tuple[torch.Tensor, torch.Tensor | None]:
                        nonlocal prev_router_logits
                        mid_toks = int(h_mid.shape[0]) * int(h_mid.shape[1])
                        prev_rl = (
                            prev_router_logits
                            if (prev_router_logits is not None and prev_router_logits.shape[0] == mid_toks)
                            else None
                        )
                        out_h, out_aux, rl_next = self._run_block(
                            blk,
                            h_mid,
                            *mid_args,
                            prev_router_logits=prev_rl,
                            return_router_logits=True,
                            **mid_kwargs,
                        )
                        if mid_toks == _full_toks:
                            prev_router_logits = rl_next
                        return out_h, out_aux

                    mid_runner: Any = _run_mid_block
                else:
                    mid_runner = self._run_block
                # The middle blocks run through self._run_block without a ``checkpoint`` argument, so they follow
                # self.checkpoint_layers (a run_blocks ``checkpoint_layers`` override does not reach them).
                x, mid_aux, mid_aux_cnt, s_logits, s_probs = self.adaptive_loop.forward_middle(
                    x,
                    self.trunk[start_idx:end_idx],
                    mid_runner,
                    cos,
                    sin,
                    cache,
                    slot,
                    use_cache,
                    force_recurrent,
                    cur_mask,
                    kv_mask,
                    extra_pass_mask_base=r * max(1, self.adaptive_loop.max_passes - 1),
                    **extra_mid_kw,
                )
                last_surprise_logits = s_logits
                last_surprise_scores = s_probs
                if mid_aux is not None:
                    total_aux = mid_aux if total_aux is None else total_aux + mid_aux
                    aux_layers += mid_aux_cnt
                slot += self.adaptive_loop.max_passes * (end_idx - start_idx)

                if self.pkm is not None and self._pkm_layer_idx == end_idx:
                    x = self.pkm(x, attention_mask=cur_mask)
                for b_idx in range(end_idx, len(self.trunk)):
                    if self.pkm is not None and b_idx == self._pkm_layer_idx and b_idx > end_idx:
                        x = self.pkm(x, attention_mask=cur_mask)
                    if use_hero:
                        x, aux, prev_router_logits = self._run_block(
                            self.trunk[b_idx], x, cos, sin, cache, slot, use_cache, force_recurrent,
                            cur_mask=cur_mask, kv_mask=kv_mask, attn_ctx=attn_ctx,
                            checkpoint=self._wants_checkpoint(self.trunk[b_idx], n_prelude + b_idx, layers),
                            prev_router_logits=prev_router_logits,
                            return_router_logits=True,
                        )
                    else:
                        x, aux = self._run_block(
                            self.trunk[b_idx], x, cos, sin, cache, slot, use_cache, force_recurrent,
                            cur_mask=cur_mask, kv_mask=kv_mask, attn_ctx=attn_ctx,
                            checkpoint=self._wants_checkpoint(self.trunk[b_idx], n_prelude + b_idx, layers),
                        )
                    if aux is not None:
                        total_aux = aux if total_aux is None else total_aux + aux
                        aux_layers += 1
                    slot += 1
                if self.pkm is not None and self._pkm_layer_idx == len(self.trunk) and self._pkm_layer_idx > end_idx:
                    x = self.pkm(x, attention_mask=cur_mask)

            if self.mor_router is not None:
                # Token-level soft adaptive recursion gate (allows easy tokens to bypass deep edits)
                mor_w = torch.sigmoid(self.mor_router(x_before_loop))
                x = x_before_loop + mor_w * (x - x_before_loop)

            if capture_recursion is not None and (r + 1) == capture_recursion:
                captured_trunk_hidden = x
                captured_v_first = attn_ctx.v_first if attn_ctx is not None else None
                captured_prev_rl = prev_router_logits

        if captured_trunk_hidden is not None and captured_out is not None:
            captured_out["trunk_hidden"] = captured_trunk_hidden
            h_cap = captured_trunk_hidden
            if len(self.coda) > 0:
                saved_vf = attn_ctx.v_first if attn_ctx is not None else None
                if attn_ctx is not None:
                    attn_ctx.v_first = captured_v_first
                cap_rl = captured_prev_rl
                cap_skip_saved = dict(skip_saved) if skip_gates is not None else None
                try:
                    for c_idx, c_block in enumerate(self.coda):
                        pos = stack_pos + c_idx
                        if skip_gates is not None and cap_skip_saved is not None and pos >= n_stack - n_skips:
                            src = n_stack - 1 - pos
                            h_cap = h_cap + skip_gates[src].to(h_cap.dtype) * cap_skip_saved[src]
                        raw_cb: Any = c_block
                        while hasattr(raw_cb, "_orig_mod"):
                            raw_cb = raw_cb._orig_mod
                        ve = None
                        if (
                            ve_tables is not None
                            and getattr(raw_cb, "layer_type", None) == "gqa"
                            and getattr(getattr(raw_cb, "mixer", None), "ve_table", None) is not None
                        ):
                            ve = ve_tables[raw_cb.mixer.ve_table]
                        c_ffn = _unwrap_block_ffn(c_block)
                        saved_load = (
                            (c_ffn._expert_load_sum.clone(), c_ffn._expert_load_tokens.clone())
                            if (
                                self.training
                                and c_ffn is not None
                                and c_ffn.num_experts > 1
                                and c_ffn.exp_probs_b is not None
                            )
                            else None
                        )
                        if use_hero:
                            h_cap, _, cap_rl = self._run_block(
                                c_block, h_cap, cos, sin, cache, slot + c_idx, False, force_recurrent,
                                cur_mask=cur_mask, kv_mask=kv_mask, attn_ctx=attn_ctx, value_embed=ve,
                                checkpoint=self._wants_checkpoint(c_block, None, layers),
                                prev_router_logits=cap_rl,
                                return_router_logits=True,
                            )
                        else:
                            h_cap, _ = self._run_block(
                                c_block, h_cap, cos, sin, cache, slot + c_idx, False, force_recurrent,
                                cur_mask=cur_mask, kv_mask=kv_mask, attn_ctx=attn_ctx, value_embed=ve,
                                checkpoint=self._wants_checkpoint(c_block, None, layers),
                            )
                        if skip_gates is not None and cap_skip_saved is not None and pos < n_skips:
                            cap_skip_saved[pos] = h_cap
                        if saved_load is not None and c_ffn is not None:
                            c_ffn._expert_load_sum.copy_(saved_load[0])
                            c_ffn._expert_load_tokens.copy_(saved_load[1])
                finally:
                    if attn_ctx is not None:
                        attn_ctx.v_first = saved_vf
            if self.value_res_gate is not None:
                h_cap = h_cap + self.value_res_gate * prelude_anchor
            captured_out["hidden"] = h_cap

        # 3. Coda
        for block in self.coda:
            x, aux = _step(block, x, slot)
            if aux is not None:
                total_aux = aux if total_aux is None else total_aux + aux
                aux_layers += 1
            slot += 1

        if self.value_res_gate is not None:
            x = x + self.value_res_gate * prelude_anchor

        return x, total_aux, aux_layers, last_surprise_logits, last_surprise_scores

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: OrreryCache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        num_recursions: int | None = None,
        force_recurrent: bool = False,
        return_dict: bool | None = True,
        packed_doc_mask: bool | None = None,
        capture_recursion: int | None = None,
        causal_right_padding: bool = False,
        **kwargs,
    ) -> BaseModelOutputWithPast:
        if "cache" in kwargs and past_key_values is None:
            past_key_values = kwargs.pop("cache")

        ctx = self.prepare_ctx(
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            num_recursions=num_recursions,
            force_recurrent=force_recurrent,
            packed_doc_mask=packed_doc_mask,
            causal_right_padding=causal_right_padding,
        )
        x = self.embed(ctx, inputs_embeds=inputs_embeds)
        stage = self.run_blocks(x, ctx, capture_recursion=capture_recursion)
        x = self.norm(stage.hidden)
        captured_normed = self.norm(stage.captured_hidden) if stage.captured_hidden is not None else None

        cache = ctx.cache
        use_cache = ctx.use_cache
        if use_cache and cache is not None:
            cache._seen_tokens = ctx.past_len + ctx.seq_len
            cache._num_slots = ctx.num_slots
            if ctx.kv_mask is not None:
                kv_mask_b = ctx.kv_mask.to(dtype=torch.bool).detach()
                cache.kv_valid_mask = kv_mask_b
                cache._kv_has_pad = bool((~kv_mask_b).any().item())
            elif getattr(cache, "_kv_has_pad", False) and cache.kv_valid_mask is not None:
                cur_valid_ones = torch.ones(
                    (ctx.batch_size, ctx.seq_len), device=cache.kv_valid_mask.device, dtype=torch.bool
                )
                cache.kv_valid_mask = torch.cat([cache.kv_valid_mask[:, : ctx.past_len], cur_valid_ones], dim=1)

        cache_kwarg = {"cache": cache if use_cache else None} if _USE_CACHE_FIELD else {"past_key_values": cache if use_cache else None}
        out = BaseModelOutputWithPast(
            last_hidden_state=x,
            **cache_kwarg,
        )
        # Mean over the MoE layer executions, so the balancing term does not scale with depth
        out.aux_loss = stage.aux_sum / stage.aux_layers if stage.aux_sum is not None else None
        out.surprise_logits = stage.surprise_logits
        out.surprise_scores = stage.surprise_scores
        out.ponder_loss = getattr(self.adaptive_loop, "last_ponder_cost", None) if self.adaptive_loop is not None else None
        if capture_recursion is not None:
            out.captured_hidden = captured_normed
            out.captured_trunk_hidden = stage.captured_trunk_hidden
        return out


def _ce_chunk_sum(
    h_chunk: torch.Tensor,
    weight: torch.Tensor,
    y_chunk: torch.Tensor,
    softcap: float,
    fp32_softcap: bool = False,
    z_loss: bool = False,
) -> torch.Tensor:
    """Summed CE of one chunk. With ``z_loss`` returns ``stack([ce_sum, z_sum])`` where ``z_sum`` is the sum over
    non-ignored tokens of ``logsumexp(logits) ** 2`` (the PaLM auxiliary z-loss numerator)."""
    logits = F.linear(h_chunk, weight)
    if fp32_softcap:
        # Forward-only (validation) path: upcast before the softcap like FLA's fused kernel does, so tanh does not
        # run on bf16 logits under autocast. The training path keeps its original arithmetic (fp32_softcap=False).
        logits = logits.float()
    if softcap > 0.0:
        logits = softcap * torch.tanh(logits / softcap)
    ce_sum = F.cross_entropy(logits.float(), y_chunk, ignore_index=-100, reduction="sum")
    if not z_loss:
        return ce_sum
    lse = torch.logsumexp(logits.float(), dim=-1)
    z_sum = (lse.square() * (y_chunk != -100).to(lse.dtype)).sum()
    return torch.stack([ce_sum, z_sum])


_FLCE_CACHE: dict[Any, Any] = {}

# When True, the FLA fused linear cross-entropy path keeps h and the tied lm_head weight in their own dtype (no BF16
# cast) and uses FLA's default weight-grad accumulation with 8 chunks: the behaviour before the BF16/accumulate_grad_in_fp32
# =False path was added. Default False = current behaviour. Process-wide, set once before training.
_FLCE_FP32_ACCUM: bool = False


def set_flce_fp32_accum(enabled: bool) -> None:
    """Select the pre-BF16 fused linear cross-entropy precision (--flce-fp32-accum)."""
    global _FLCE_FP32_ACCUM
    _FLCE_FP32_ACCUM = bool(enabled)


def _fused_ce_device(flat_h: torch.Tensor) -> bool:
    return flat_h.device.type == "cuda"


def _chunked_lm_loss(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    target_ids: torch.Tensor,
    chunk_size: int = 1024,
    softcap: float = 0.0,
    z_loss: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Memory-efficient fused/chunked cross-entropy (avoids [B*T, V] FP32 logit tensor).

    With ``z_loss=True`` returns ``(ce, z)``, both normalised by the number of non-ignored tokens, where ``z`` is
    the mean of ``logsumexp(logits) ** 2``. That always takes the chunked path (the FLA fused kernel has no z-loss
    term wired in here).
    """
    flat_h = hidden_states.reshape(-1, hidden_states.size(-1))
    flat_y = target_ids.reshape(-1)
    if (
        _FLA_FLCE is None
        and not z_loss
        and torch.is_grad_enabled()
        and _fused_ce_device(flat_h)
        and getattr(torch.version, "hip", None) is None  # ROCm also reports "cuda"; fla is not expected there
        and not (hasattr(torch, "compiler") and torch.compiler.is_compiling())
    ):
        _warn_fla_fallback_once("Fused linear cross-entropy", ("FusedLinearCrossEntropyLoss",))
    # FLA's fused loss runs the CE backward and the weight-gradient matmuls inside its forward, so it is only
    # worth using when gradients are wanted; validation (no_grad) takes the forward-only chunked path below.
    if (
        not z_loss
        and _FLA_FLCE is not None
        and torch.is_grad_enabled()
        and _fused_ce_device(flat_h)
        and flat_h.size(0) >= 64
    ):
        cap = float(softcap) if softcap > 0.0 else 0.0
        n_rows = int(flat_h.size(0))
        num_chunks = 2 if n_rows <= 2048 else (4 if n_rows <= 4096 else 8)
        bf16_autocast = bool(
            torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16
        )
        if _FLCE_FP32_ACCUM:
            # Same construction as the original (pre-BF16) path: 8 chunks, no BF16 casts, FLA's default accumulation.
            num_chunks = 8
            bf16_autocast = False
        cache_key = (cap, num_chunks, bf16_autocast)
        fn = _FLCE_CACHE.get(cache_key)
        if fn is None:
            if bf16_autocast:
                try:
                    fn = _FLA_FLCE(
                        ignore_index=-100,
                        logit_softcapping=(cap if cap > 0.0 else None),
                        num_chunks=num_chunks,
                        accumulate_grad_in_fp32=False,
                    )
                except TypeError:
                    fn = _FLA_FLCE(
                        ignore_index=-100,
                        logit_softcapping=(cap if cap > 0.0 else None),
                        num_chunks=num_chunks,
                    )
            else:
                fn = _FLA_FLCE(
                    ignore_index=-100,
                    logit_softcapping=(cap if cap > 0.0 else None),
                    num_chunks=num_chunks,
                )
            _FLCE_CACHE[cache_key] = fn
        if bf16_autocast:
            return fn(flat_h.to(torch.bfloat16), flat_y, lm_head_weight.to(torch.bfloat16))
        return fn(flat_h, flat_y, lm_head_weight.to(flat_h.dtype))

    # ROCm/HIP: avoid the nested torch.utils.checkpoint.checkpoint loop below (which doubles LM-head forward matmuls
    # and introduces Dynamo checkpoint graph breaks when FLA is absent). Cap chunk size to 512 (32 MiB BF16 logits)
    # so each chunk fits inside RDNA4's 32 MB Infinity Cache. CPU and NVIDIA CUDA paths are untouched.
    if (
        _is_hip()
        and torch.is_grad_enabled()
        and _fused_ce_device(flat_h)
        and (flat_h.requires_grad or lm_head_weight.requires_grad)
    ):
        rocm_ops = _cached_fused_rocm_ops(optional=True)
        if rocm_ops is not None:
            rocm_chunk = min(int(chunk_size), int(getattr(rocm_ops, "DEFAULT_ROCM_CE_CHUNK_SIZE", 512)))
            return rocm_ops.chunked_linear_cross_entropy(
                flat_h,
                lm_head_weight,
                flat_y,
                chunk_size=rocm_chunk,
                softcap=softcap,
                z_loss=z_loss,
                prefer_liger=False,
            )

    valid = (flat_y != -100).sum()
    n = flat_h.size(0)
    fwd_only = not torch.is_grad_enabled()
    if n <= chunk_size:
        out = _ce_chunk_sum(flat_h, lm_head_weight, flat_y, softcap, fwd_only, z_loss)
        out = out / valid.clamp(min=1)
        return (out[0], out[1]) if z_loss else out

    total = hidden_states.new_zeros((2,) if z_loss else (), dtype=torch.float32)
    use_ckpt = torch.is_grad_enabled() and (flat_h.requires_grad or lm_head_weight.requires_grad)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        hc, yc = flat_h[start:end], flat_y[start:end]
        if use_ckpt:
            if z_loss:
                c_loss = torch.utils.checkpoint.checkpoint(
                    _ce_chunk_sum, hc, lm_head_weight, yc, softcap, False, True, use_reentrant=False
                )
            else:
                c_loss = torch.utils.checkpoint.checkpoint(
                    _ce_chunk_sum, hc, lm_head_weight, yc, softcap, use_reentrant=False
                )
        else:
            c_loss = _ce_chunk_sum(hc, lm_head_weight, yc, softcap, fwd_only, z_loss)
        total = total + c_loss
    total = total / valid.clamp(min=1)
    return (total[0], total[1]) if z_loss else total


def _fast_chunk_top2(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized 128-wide sub-block `amax` top-2 over the last dim (~3x faster than scalar `torch.topk(k=2)` on CPU)."""
    vc = int(x.shape[-1])
    if vc < 2:
        neg_inf = torch.full(x.shape[:-1], float("-inf"), device=x.device, dtype=x.dtype)
        if vc == 1:
            return x[..., 0].clone(), neg_inf
        return neg_inf, neg_inf.clone()
    orig_shape = x.shape[:-1]
    x2 = x.reshape(-1, vc)
    nt = int(x2.shape[0])
    if nt == 0 or vc < 256 or (vc & 127) != 0:
        t2 = torch.topk(x2, k=2, dim=-1).values
        return t2[:, 0].reshape(orig_shape), t2[:, 1].reshape(orig_shape)
    n_blk = vc >> 7
    xv = x2.reshape(nt, n_blk, 128)
    bmax = xv.amax(dim=-1)
    top1, wblk = bmax.max(dim=-1)
    ar = torch.arange(nt, device=x.device)
    bmax[ar, wblk] = float("-inf")
    other_max = bmax.amax(dim=-1)
    wsub = xv[ar, wblk, :].clone()
    inner_idx = wsub.argmax(dim=-1)
    wsub[ar, inner_idx] = float("-inf")
    inner_second = wsub.amax(dim=-1)
    top2 = torch.maximum(other_max, inner_second)
    return top1.reshape(orig_shape), top2.reshape(orig_shape)


def _resolve_cplm_gemm_dtype(h: torch.Tensor, w: torch.Tensor) -> torch.dtype:
    dev_type = h.device.type
    if torch.is_autocast_enabled(dev_type):
        return torch.get_autocast_dtype(dev_type)
    return w.dtype


class _L2VocabChunkedLMStatsFn(torch.autograd.Function):
    """Non-materializing L2-vocab-chunked `[lse_v, log_p_target, lm_uncert_feats, lb_outside, top1_seen]` autograd kernel.

    Streams `[tok_chunk, vocab_chunk]` tiles (`[512, 4096]` = 8 MiB FP32 scratch, fitting L2/L3 cache)
    without ever allocating a `[B, T, V]` logits, softmax, entropy, or tanh-saved activation tensor.
    When optional `seen_mask` (`[N, V]` bool, typically one 256-token query tile) is supplied, also computes
    differentiable `lb_outside = LSE_{v not in S_t}(z_v) - LSE_v(z_v)` and stop-grad `top1_seen` in the same pass.
    """

    @staticmethod
    def forward(
        ctx: Any,
        flat_h: torch.Tensor,
        lm_head_weight: torch.Tensor,
        flat_y: torch.Tensor,
        use_pmi: bool,
        unigram_log_prior: torch.Tensor | None,
        prior_scale: torch.Tensor | None,
        lm_delta_bias: torch.Tensor | None,
        softcap: float,
        need_uncert: bool,
        vocab_chunk: int,
        tok_chunk: int,
        seen_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        dev = flat_h.device
        dev_type = dev.type
        n_tok, _ = flat_h.shape
        vocab_size = int(lm_head_weight.shape[0])
        need_support = seen_mask is not None

        if n_tok == 0:
            ctx.save_for_backward(
                flat_h,
                lm_head_weight,
                flat_y,
                torch.empty((0,), device=dev, dtype=torch.float32),
                unigram_log_prior if use_pmi and unigram_log_prior is not None else torch.empty(0, device=dev),
                prior_scale if use_pmi and prior_scale is not None else torch.empty(0, device=dev),
                lm_delta_bias if use_pmi and lm_delta_bias is not None else torch.empty(0, device=dev),
                torch.empty((0, vocab_size), device=dev, dtype=torch.bool) if need_support else torch.empty(0, device=dev, dtype=torch.bool),
                torch.empty((0,), device=dev, dtype=torch.float32),
                torch.empty((0,), device=dev, dtype=torch.bool),
            )
            ctx.use_pmi = use_pmi
            ctx.softcap = float(softcap)
            ctx.vocab_chunk = int(vocab_chunk)
            ctx.tok_chunk = int(tok_chunk)
            ctx.gemm_dtype = _resolve_cplm_gemm_dtype(flat_h, lm_head_weight)
            ctx.need_support = need_support
            empty_1d = torch.empty((0,), device=dev, dtype=torch.float32)
            empty_unc = torch.empty((0, 3), device=dev, dtype=torch.float32) if need_uncert else None
            empty_sup = torch.empty((0,), device=dev, dtype=torch.float32) if need_support else None
            return empty_1d, empty_1d, empty_unc, empty_sup, empty_sup

        gemm_dtype = _resolve_cplm_gemm_dtype(flat_h, lm_head_weight)
        sc = float(softcap)
        do_sc = sc > 0.0
        inv_sc = (1.0 / sc) if do_sc else 0.0
        v_step = max(1, min(vocab_size, int(vocab_chunk)))
        t_step = max(1, min(n_tok, int(tok_chunk)))

        if use_pmi:
            assert unigram_log_prior is not None and prior_scale is not None and lm_delta_bias is not None
            pmi_bias = (
                prior_scale.float() * unigram_log_prior.to(device=dev, dtype=torch.float32) + lm_delta_bias.float()
            )
            if gemm_dtype != torch.float32:
                w_mean = lm_head_weight.mean(dim=0, keepdim=True)
                w_cast = torch.empty(lm_head_weight.shape, device=dev, dtype=gemm_dtype)
                for v0 in range(0, vocab_size, v_step):
                    v1 = min(vocab_size, v0 + v_step)
                    w_cast[v0:v1] = (lm_head_weight[v0:v1] - w_mean).to(gemm_dtype)
                w_mean_f32 = None
            else:
                w_cast = lm_head_weight if lm_head_weight.dtype == gemm_dtype else lm_head_weight.to(gemm_dtype)
                w_mean_f32 = lm_head_weight.float().mean(dim=0, keepdim=True)
        else:
            w_cast = lm_head_weight if lm_head_weight.dtype == gemm_dtype else lm_head_weight.to(gemm_dtype)
            w_mean_f32 = None
            pmi_bias = None

        lse_out = torch.empty((n_tok,), device=dev, dtype=torch.float32)
        z_tgt_out = torch.zeros((n_tok,), device=dev, dtype=torch.float32)
        uncert_out = torch.empty((n_tok, 3), device=dev, dtype=torch.float32) if need_uncert else None
        lse_outside_out = torch.empty((n_tok,), device=dev, dtype=torch.float32) if need_support else None
        full_seen_out = torch.empty((n_tok,), device=dev, dtype=torch.bool) if need_support else None
        top1_seen_out = torch.empty((n_tok,), device=dev, dtype=torch.float32) if need_support else None

        z_buf = torch.empty((t_step, v_step), device=dev, dtype=torch.float32)
        e_buf = torch.empty((t_step, v_step), device=dev, dtype=torch.float32)
        eo_buf = torch.empty((t_step, v_step), device=dev, dtype=torch.float32) if need_support else None
        ln_v = math.log(max(2, vocab_size))

        _lb_shifted: torch.Tensor | None = (
            torch.empty((n_tok,), device=dev, dtype=torch.float32) if need_support else None
        )
        with torch.amp.autocast(dev_type, enabled=False):
            for n0 in range(0, n_tok, t_step):
                n1 = min(n_tok, n0 + t_step)
                nt = n1 - n0
                h_slice = flat_h[n0:n1]
                h_t = h_slice if h_slice.dtype == gemm_dtype else h_slice.to(gemm_dtype)
                y_t = flat_y[n0:n1]
                c_shift = F.linear(h_slice.float(), w_mean_f32) if (use_pmi and w_mean_f32 is not None) else None

                m_acc = torch.full((nt,), float("-inf"), device=dev, dtype=torch.float32)
                s_acc = torch.zeros((nt,), device=dev, dtype=torch.float32)
                t_acc = torch.zeros((nt,), device=dev, dtype=torch.float32) if need_uncert else None
                top1 = torch.full((nt,), float("-inf"), device=dev, dtype=torch.float32) if need_uncert else None
                top2 = torch.full((nt,), float("-inf"), device=dev, dtype=torch.float32) if need_uncert else None
                zt_tile = z_tgt_out[n0:n1]

                if need_support:
                    assert seen_mask is not None
                    seen_tile = seen_mask[n0:n1]
                    full_tile = seen_tile.all(dim=-1)
                    mo_acc = torch.full((nt,), float("-inf"), device=dev, dtype=torch.float32)
                    so_acc = torch.zeros((nt,), device=dev, dtype=torch.float32)
                    best_v = torch.full((nt,), float("-inf"), device=dev, dtype=torch.float32)
                    best_idx = torch.zeros((nt,), device=dev, dtype=torch.long)
                else:
                    seen_tile = None
                    full_tile = None
                    mo_acc = so_acc = best_v = best_idx = None

                for v0 in range(0, vocab_size, v_step):
                    v1 = min(vocab_size, v0 + v_step)
                    vc = v1 - v0
                    u = F.linear(h_t, w_cast[v0:v1])
                    z = z_buf[:nt, :vc]
                    z.copy_(u)
                    if c_shift is not None:
                        z.sub_(c_shift)
                    if do_sc:
                        z.mul_(inv_sc)
                        torch.tanh_(z)
                        z.mul_(sc)
                    if pmi_bias is not None:
                        z.add_(pmi_bias[v0:v1].unsqueeze(0))

                    in_chunk = (y_t >= v0) & (y_t < v1)
                    if bool(in_chunk.any()):
                        rel_idx = (y_t - v0).clamp(0, vc - 1).unsqueeze(-1)
                        gathered = z.gather(-1, rel_idx).squeeze(-1)
                        zt_tile.copy_(torch.where(in_chunk, gathered, zt_tile))

                    if need_support:
                        assert (
                            seen_tile is not None
                            and full_tile is not None
                            and mo_acc is not None
                            and so_acc is not None
                            and best_v is not None
                            and best_idx is not None
                            and eo_buf is not None
                        )
                        c_max, c_arg = z.max(dim=-1)
                        better = c_max > best_v
                        best_idx = torch.where(better, v0 + c_arg, best_idx)
                        best_v = torch.where(better, c_max, best_v)

                        seen_c = seen_tile[:, v0:v1]
                        eo = eo_buf[:nt, :vc]
                        eo.copy_(z)
                        eo.masked_fill_(seen_c, float("-inf"))
                        mco = eo.amax(dim=-1)
                        has_out_c = torch.isfinite(mco)
                        mco_safe = torch.where(has_out_c, mco, torch.zeros_like(mco))
                        eo.sub_(mco_safe.unsqueeze(-1))
                        torch.exp_(eo)
                        sco_sum = torch.where(has_out_c, eo.sum(dim=-1), torch.zeros_like(mco))
                        mo_new = torch.maximum(mo_acc, mco)
                        mo_new_safe = torch.where(torch.isfinite(mo_new), mo_new, torch.zeros_like(mo_new))
                        so_acc = so_acc * torch.where(
                            torch.isfinite(mo_acc), torch.exp(mo_acc - mo_new_safe), torch.zeros_like(mo_acc)
                        ) + sco_sum * torch.where(has_out_c, torch.exp(mco_safe - mo_new_safe), torch.zeros_like(mco))
                        mo_acc = mo_new

                    if need_uncert:
                        assert t_acc is not None and top1 is not None and top2 is not None
                        if vocab_size >= 2:
                            c1, c2 = _fast_chunk_top2(z)
                            mc = c1
                            new_top1 = torch.maximum(top1, c1)
                            top2 = torch.maximum(torch.minimum(top1, c1), torch.maximum(top2, c2))
                            top1 = new_top1
                        else:
                            mc = z[:, 0].clone()
                            top1 = mc
                            top2 = mc

                        mc_safe = torch.where(torch.isfinite(mc), mc, torch.zeros_like(mc))
                        # In IEEE-754 float32, exp(x) == 0.0f for all x <= -104; clamping at -120.0
                        # preserves exact float32 values while avoiding (-inf) * 0.0 = NaN in-place.
                        z.sub_(mc_safe.unsqueeze(-1)).clamp_min_(-120.0)
                        e = e_buf[:nt, :vc]
                        torch.exp(z, out=e)
                        sc_sum = e.sum(dim=-1)
                        z.mul_(e)
                        tc_sum = -z.sum(dim=-1)

                        m_new = torch.maximum(m_acc, mc)
                        m_new_safe = torch.where(torch.isfinite(m_new), m_new, torch.zeros_like(m_new))
                        alpha = torch.exp(m_acc - m_new_safe)
                        beta = torch.exp(mc - m_new_safe)
                        da = torch.where(alpha > 0.0, m_new_safe - m_acc, torch.zeros_like(m_acc))
                        db = torch.where(beta > 0.0, m_new_safe - mc, torch.zeros_like(mc))
                        t_acc = alpha * (t_acc + da * s_acc) + beta * (tc_sum + db * sc_sum)
                        s_acc = alpha * s_acc + beta * sc_sum
                        m_acc = m_new
                    else:
                        mc = z.amax(dim=-1)
                        mc_safe = torch.where(torch.isfinite(mc), mc, torch.zeros_like(mc))
                        e = e_buf[:nt, :vc]
                        torch.sub(z, mc_safe.unsqueeze(-1), out=e)
                        torch.exp_(e)
                        sc_sum = e.sum(dim=-1)
                        m_new = torch.maximum(m_acc, mc)
                        m_new_safe = torch.where(torch.isfinite(m_new), m_new, torch.zeros_like(m_new))
                        s_acc = s_acc * torch.exp(m_acc - m_new_safe) + sc_sum * torch.exp(mc - m_new_safe)
                        m_acc = m_new

                ln_s = torch.log(s_acc)
                lse_tile = m_acc + ln_s
                lse_out[n0:n1] = lse_tile
                # Shift by m_acc first to avoid FP32 cancellation when logits compete near +150.
                z_tgt_out[n0:n1] = (z_tgt_out[n0:n1] - m_acc) - ln_s

                if need_support:
                    assert (
                        lse_outside_out is not None
                        and full_seen_out is not None
                        and top1_seen_out is not None
                        and seen_tile is not None
                        and full_tile is not None
                        and mo_acc is not None
                        and so_acc is not None
                        and best_idx is not None
                    )
                    has_any_out = (~full_tile) & (so_acc > 0.0)
                    ln_so = torch.log(torch.where(has_any_out, so_acc, torch.ones_like(so_acc)))
                    lse_out_tile = torch.where(
                        has_any_out,
                        mo_acc + ln_so,
                        torch.full_like(lse_tile, float("-inf")),
                    )
                    lse_outside_out[n0:n1] = lse_out_tile
                    full_seen_out[n0:n1] = ~has_any_out
                    top1_seen_out[n0:n1] = seen_tile.gather(1, best_idx.unsqueeze(1)).squeeze(1).float()
                    # Shifted outside log-mass ratio avoids FP32 cancellation near +150.
                    assert _lb_shifted is not None
                    _lb_shifted[n0:n1] = torch.where(
                        has_any_out,
                        (mo_acc - m_acc) + ln_so - ln_s,
                        torch.full_like(lse_tile, float("-inf")),
                    )

                if need_uncert:
                    assert uncert_out is not None and t_acc is not None and top1 is not None and top2 is not None
                    safe_s = torch.where(s_acc > 0.0, s_acc, torch.ones_like(s_acc))
                    ent = torch.where(s_acc > 0.0, ln_s + t_acc / safe_s, torch.zeros_like(s_acc))
                    uncert_out[n0:n1, 0] = ent / ln_v - 0.50
                    uncert_out[n0:n1, 1] = -((top1 - m_acc) - ln_s) / ln_v - 0.40
                    uncert_out[n0:n1, 2] = 0.50 - torch.tanh((top1 - top2).clamp_min(0.0) * 0.35)

        lp_tgt_out = z_tgt_out
        if need_support:
            assert lse_outside_out is not None and full_seen_out is not None and _lb_shifted is not None
            lb_out: torch.Tensor | None = _lb_shifted
        else:
            lb_out = None
        ctx.save_for_backward(
            flat_h,
            lm_head_weight,
            flat_y,
            lse_out,
            unigram_log_prior if use_pmi and unigram_log_prior is not None else torch.empty(0, device=dev),
            prior_scale if use_pmi and prior_scale is not None else torch.empty(0, device=dev),
            lm_delta_bias if use_pmi and lm_delta_bias is not None else torch.empty(0, device=dev),
            seen_mask if need_support and seen_mask is not None else torch.empty(0, device=dev, dtype=torch.bool),
            lse_outside_out if need_support and lse_outside_out is not None else torch.empty(0, device=dev),
            full_seen_out if need_support and full_seen_out is not None else torch.empty(0, device=dev, dtype=torch.bool),
        )
        ctx.use_pmi = use_pmi
        ctx.softcap = sc
        ctx.vocab_chunk = v_step
        ctx.tok_chunk = t_step
        ctx.gemm_dtype = gemm_dtype
        ctx.need_support = need_support
        return lse_out, lp_tgt_out, uncert_out, lb_out, top1_seen_out

    @staticmethod
    def backward(
        ctx: Any,
        grad_lse: torch.Tensor | None,
        grad_lp_tgt: torch.Tensor | None,
        grad_uncert: torch.Tensor | None,
        grad_lb: torch.Tensor | None = None,
        grad_top1_seen: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, ...]:
        del grad_uncert, grad_top1_seen  # stop-grad features carry zero gradient by definition
        (
            flat_h,
            lm_head_weight,
            flat_y,
            lse_out,
            unigram_log_prior,
            prior_scale,
            lm_delta_bias,
            seen_mask,
            lse_outside_out,
            full_seen_out,
        ) = ctx.saved_tensors
        use_pmi: bool = ctx.use_pmi
        sc: float = ctx.softcap
        gemm_dtype: torch.dtype = ctx.gemm_dtype
        need_support: bool = ctx.need_support

        need_h_grad = bool(ctx.needs_input_grad[0])
        need_w_grad = bool(ctx.needs_input_grad[1])
        need_ps_grad = bool(use_pmi and ctx.needs_input_grad[5])
        need_db_grad = bool(use_pmi and ctx.needs_input_grad[6])
        need_pmi_grad = need_ps_grad or need_db_grad

        if not (need_h_grad or need_w_grad or need_pmi_grad):
            return (None, None, None, None, None, None, None, None, None, None, None, None)

        dev = flat_h.device
        dev_type = dev.type
        n_tok, dim = flat_h.shape
        vocab_size = int(lm_head_weight.shape[0])

        if n_tok == 0:
            gh0 = torch.zeros_like(flat_h) if need_h_grad else None
            gw0 = torch.zeros_like(lm_head_weight) if need_w_grad else None
            gps0 = torch.zeros_like(prior_scale) if need_ps_grad else None
            gdb0 = torch.zeros_like(lm_delta_bias) if need_db_grad else None
            return (gh0, gw0, None, None, None, gps0, gdb0, None, None, None, None, None)

        v_step: int = ctx.vocab_chunk
        t_step: int = ctx.tok_chunk
        do_sc = sc > 0.0
        inv_sc = (1.0 / sc) if do_sc else 0.0

        glse = (
            grad_lse.float()
            if grad_lse is not None
            else torch.zeros((n_tok,), device=dev, dtype=torch.float32)
        )
        glp = (
            grad_lp_tgt.float()
            if grad_lp_tgt is not None
            else torch.zeros((n_tok,), device=dev, dtype=torch.float32)
        )
        if need_support and grad_lb is not None:
            glb = torch.where(full_seen_out, torch.zeros((n_tok,), device=dev, dtype=torch.float32), grad_lb.float())
            has_glb = bool(glb.any())
        else:
            glb = None
            has_glb = False
        coeff_all = (glse - glp - glb) if (glb is not None and has_glb) else (glse - glp)

        if use_pmi:
            unigram_f32 = unigram_log_prior.to(device=dev, dtype=torch.float32)
            pmi_bias = prior_scale.float() * unigram_f32 + lm_delta_bias.float()
            if gemm_dtype != torch.float32:
                w_mean = lm_head_weight.mean(dim=0, keepdim=True)
                w_cast = torch.empty(lm_head_weight.shape, device=dev, dtype=gemm_dtype)
                for v0 in range(0, vocab_size, v_step):
                    v1 = min(vocab_size, v0 + v_step)
                    w_cast[v0:v1] = (lm_head_weight[v0:v1] - w_mean).to(gemm_dtype)
                w_mean_f32 = None
            else:
                w_cast = lm_head_weight if lm_head_weight.dtype == gemm_dtype else lm_head_weight.to(gemm_dtype)
                w_mean_f32 = lm_head_weight.float().mean(dim=0, keepdim=True)
        else:
            w_cast = lm_head_weight if lm_head_weight.dtype == gemm_dtype else lm_head_weight.to(gemm_dtype)
            w_mean_f32 = None
            unigram_f32 = None
            pmi_bias = None

        grad_h = torch.zeros((n_tok, dim), device=dev, dtype=flat_h.dtype) if need_h_grad else None
        grad_w_f32 = torch.zeros((vocab_size, dim), device=dev, dtype=torch.float32) if need_w_grad else None
        grad_pmi_vec = torch.zeros((vocab_size,), device=dev, dtype=torch.float32) if need_pmi_grad else None

        z_buf = torch.empty((t_step, v_step), device=dev, dtype=torch.float32)
        zo_buf = torch.empty((t_step, v_step), device=dev, dtype=torch.float32) if has_glb else None
        s_buf = torch.empty((t_step, v_step), device=dev, dtype=torch.float32) if do_sc else None

        with torch.amp.autocast(dev_type, enabled=False):
            for n0 in range(0, n_tok, t_step):
                n1 = min(n_tok, n0 + t_step)
                nt = n1 - n0
                coeff_t = coeff_all[n0:n1]
                glp_t = glp[n0:n1]
                glb_t = glb[n0:n1] if (glb is not None and has_glb) else None
                tile_has_glb = glb_t is not None and bool(glb_t.any())
                if not (bool(coeff_t.any()) or bool(glp_t.any()) or tile_has_glb):
                    continue

                h_slice = flat_h[n0:n1]
                h_t = h_slice if h_slice.dtype == gemm_dtype else h_slice.to(gemm_dtype)
                y_t = flat_y[n0:n1]
                lse_t = lse_out[n0:n1]
                safe_lse = torch.where(torch.isfinite(lse_t), lse_t, torch.zeros_like(lse_t)).unsqueeze(-1)
                coeff_col = coeff_t.unsqueeze(-1)
                c_shift = F.linear(h_slice.float(), w_mean_f32) if (use_pmi and w_mean_f32 is not None) else None
                if tile_has_glb:
                    assert glb_t is not None
                    lse_out_t = lse_outside_out[n0:n1]
                    safe_lse_out = torch.where(
                        torch.isfinite(lse_out_t), lse_out_t, torch.zeros_like(lse_out_t)
                    ).unsqueeze(-1)
                    glb_col = glb_t.unsqueeze(-1)
                    seen_tile = seen_mask[n0:n1]
                else:
                    safe_lse_out = glb_col = seen_tile = None

                gh_acc = torch.zeros((nt, dim), device=dev, dtype=torch.float32) if need_h_grad else None
                du_row_sum = (
                    torch.zeros((nt, 1), device=dev, dtype=torch.float32)
                    if (need_h_grad and w_mean_f32 is not None)
                    else None
                )

                for v0 in range(0, vocab_size, v_step):
                    v1 = min(vocab_size, v0 + v_step)
                    vc = v1 - v0
                    w_c = w_cast[v0:v1]
                    u = F.linear(h_t, w_c)
                    z = z_buf[:nt, :vc]
                    if do_sc:
                        assert s_buf is not None
                        s = s_buf[:nt, :vc]
                        s.copy_(u)
                        if c_shift is not None:
                            s.sub_(c_shift)
                        s.mul_(inv_sc)
                        torch.tanh_(s)
                        torch.mul(s, sc, out=z)
                    else:
                        z.copy_(u)
                        if c_shift is not None:
                            z.sub_(c_shift)
                        s = None
                    if pmi_bias is not None:
                        z.add_(pmi_bias[v0:v1].unsqueeze(0))

                    if tile_has_glb:
                        assert (
                            zo_buf is not None
                            and safe_lse_out is not None
                            and glb_col is not None
                            and seen_tile is not None
                        )
                        zo = zo_buf[:nt, :vc]
                        zo.copy_(z)
                        zo.sub_(safe_lse_out)
                        zo.masked_fill_(seen_tile[:, v0:v1], float("-inf"))
                        torch.exp_(zo)
                        zo.mul_(glb_col)
                    else:
                        zo = None

                    z.sub_(safe_lse)
                    torch.exp_(z)
                    z.mul_(coeff_col)
                    if zo is not None:
                        z.add_(zo)

                    in_chunk = (y_t >= v0) & (y_t < v1)
                    if bool(in_chunk.any()):
                        rows = torch.nonzero(in_chunk, as_tuple=False).squeeze(-1)
                        cols = y_t[rows] - v0
                        z[rows, cols] += glp_t[rows]

                    if grad_pmi_vec is not None:
                        grad_pmi_vec[v0:v1].add_(z.sum(dim=0))

                    if s is not None:
                        s.mul_(s)
                        s.neg_().add_(1.0)
                        z.mul_(s)

                    if need_h_grad or need_w_grad:
                        if du_row_sum is not None:
                            du_row_sum.add_(z.sum(dim=-1, keepdim=True))
                        du_cast = z if gemm_dtype == torch.float32 else z.to(gemm_dtype)
                        if gh_acc is not None:
                            gh_acc.add_(torch.matmul(du_cast, w_c).float())
                        if grad_w_f32 is not None:
                            grad_w_f32[v0:v1].add_(torch.matmul(du_cast.t(), h_t).float())

                if grad_h is not None and gh_acc is not None:
                    if du_row_sum is not None and w_mean_f32 is not None:
                        gh_acc.sub_(du_row_sum * w_mean_f32)
                    grad_h[n0:n1] = gh_acc.to(flat_h.dtype)

        if grad_w_f32 is not None:
            if use_pmi:
                grad_w_f32.sub_(grad_w_f32.mean(dim=0, keepdim=True))
            grad_w = grad_w_f32.to(lm_head_weight.dtype)
        else:
            grad_w = None

        grad_ps = (
            (grad_pmi_vec * unigram_f32).sum().to(prior_scale.dtype)
            if (need_ps_grad and grad_pmi_vec is not None and unigram_f32 is not None)
            else None
        )
        grad_db = (
            grad_pmi_vec.to(lm_delta_bias.dtype) if (need_db_grad and grad_pmi_vec is not None) else None
        )
        return (grad_h, grad_w, None, None, None, grad_ps, grad_db, None, None, None, None, None)


class CPLMPointerHead(nn.Module):
    """Exact-normalized `<|file_sep|>`-isolated Copy-Pointer Language Model head (`CPLM` / Bifocal `ICPLM`).

    Supports two strictly causal, intra-document (`doc_ids_q == doc_ids_k`), exact-sum-to-1 pointer modes:
      - ``use_induction=False`` (Wave-6 ``S2_cplm_rope``): QK-RMSNorm + per-document RoPE symbol pointer
        ``j <= t -> x_j`` with learnable ``<sink>`` key and ``ln|V|`` copy-gate calibration.
      - ``use_induction=True`` (Wave-6 ``ICPLM`` Bifocal Champion): sharp symbol stream ``j <= t -> x_j`` PLUS
        distance-invariant Partial-RoPE twin-init induction stream ``j < t -> x_{j+1}`` with learnable
        ``1/2/3``-gram intra-document exact suffix match bonuses, log-recency decay, Scalable-Softmax, and a
        length-calibrated ``<sink_ind>`` (``+ scale * ln(doc_pos + 1)``) that suppresses novel-token tax at 4K/8K+.

    Optional ``use_pmi_prior=True`` adds Output Embedding Centering (arXiv:2601.02031) plus a train-unigram
    log-prior buffer ``unigram_log_prior``. Optional ``cplm_use_uncertainty_gate=True`` (Wave-7 ``W1`` champion)
    replaces the uncalibrated ``lse_v`` mixture anchor with a shift-invariant (``z_lm == 0.0``) 10-feature
    stop-grad predictive-uncertainty + intra-document suffix/pointer match-margin gate (+228 params).
    Base-LM ``logsumexp`` is evaluated chunkwise and pointer attention is evaluated in query tiles of
    ``query_tile_size`` so peak memory stays bounded at 4K/8K/16K context lengths.
    """

    NUM_GATE_FEATURES = 10
    _UNCERT_GATE_PRIOR_INIT = (
        (1.55, 1.05),    # f0: H_norm(p_lm) - 0.50 (suppress copy when trunk is certain)
        (1.15, 0.85),    # f1: top1_uncert - 0.40
        (0.75, 0.55),    # f2: ambig_12 - 0.50
        (0.80, -0.15),   # f3: sym_adv (best symbol score over sink)
        (0.90, -0.15),   # f4: sym_sharp (symbol peak over prefix lse)
        (-0.50, 2.35),   # f5: ind_adv (best induction score over sink)
        (0.50, 0.30),    # f6: log_doc_prog (richer intra-doc cache deep in file)
        (-2.20, -3.50),  # f7: is_doc_start (suppress futile copy at doc_pos == 0)
        (0.85, 1.25),    # f8: has_m1 - 0.65 (whether x_t has appeared in active doc)
        (-0.40, 1.15),   # f9: has_m2 + 0.5*has_m3 (exact 2/3-gram replay -> surge w_ind)
    )

    def __init__(self, config: OrreryConfig):
        super().__init__()
        self.hidden_size = int(config.hidden_size)
        self.vocab_size = int(config.vocab_size)
        self.copy_dim = int(getattr(config, "cplm_dim", 64))
        self.use_induction = bool(getattr(config, "cplm_use_induction", True))
        self.use_pmi_prior = bool(getattr(config, "cplm_use_pmi_prior", False))
        self.use_uncertainty_gate = bool(getattr(config, "cplm_use_uncertainty_gate", False))
        self.use_support_tilt = bool(getattr(config, "cplm_use_support_tilt", False))
        self.use_novel_lexical_mem = bool(getattr(config, "cplm_use_novel_lexical_mem", False))
        self.use_dirichlet_backoff = bool(getattr(config, "cplm_use_dirichlet_backoff", False))
        self.use_mkn_backoff = bool(getattr(config, "cplm_use_mkn_backoff", False))
        self.use_skip_bigram = bool(getattr(config, "cplm_use_skip_bigram", False))
        self.use_rich_lex_gate = bool(getattr(config, "cplm_use_rich_lex_gate", False))
        self.use_subword_morphology = bool(getattr(config, "cplm_use_subword_morphology", False))
        self.lexical_top_k = int(getattr(config, "cplm_lexical_top_k", 32))
        if self.use_uncertainty_gate and not self.use_induction:
            raise ValueError("cplm_use_uncertainty_gate=True requires cplm_use_induction=True.")
        if self.use_support_tilt and not (self.use_uncertainty_gate and self.use_induction):
            raise ValueError("cplm_use_support_tilt=True requires cplm_use_uncertainty_gate=True and cplm_use_induction=True.")
        if self.use_novel_lexical_mem and not (self.use_uncertainty_gate and self.use_induction):
            raise ValueError("cplm_use_novel_lexical_mem=True requires cplm_use_uncertainty_gate=True and cplm_use_induction=True.")
        if self.use_dirichlet_backoff and not (self.use_novel_lexical_mem and self.use_uncertainty_gate and self.use_induction):
            raise ValueError(
                "cplm_use_dirichlet_backoff=True requires cplm_use_novel_lexical_mem=True, "
                "cplm_use_uncertainty_gate=True, and cplm_use_induction=True."
            )
        if self.use_mkn_backoff:
            if self.use_dirichlet_backoff:
                raise ValueError("cplm_use_mkn_backoff=True is mutually exclusive with cplm_use_dirichlet_backoff=True.")
            if not (self.use_novel_lexical_mem and self.use_uncertainty_gate and self.use_induction):
                raise ValueError(
                    "cplm_use_mkn_backoff=True requires cplm_use_novel_lexical_mem=True, "
                    "cplm_use_uncertainty_gate=True, and cplm_use_induction=True."
                )
        if self.use_skip_bigram and not (self.use_novel_lexical_mem and self.use_uncertainty_gate and self.use_induction):
            raise ValueError(
                "cplm_use_skip_bigram=True requires cplm_use_novel_lexical_mem=True, "
                "cplm_use_uncertainty_gate=True, and cplm_use_induction=True."
            )
        if self.use_rich_lex_gate and not (self.use_novel_lexical_mem and self.use_uncertainty_gate and self.use_induction):
            raise ValueError(
                "cplm_use_rich_lex_gate=True requires cplm_use_novel_lexical_mem=True, "
                "cplm_use_uncertainty_gate=True, and cplm_use_induction=True."
            )
        if self.use_subword_morphology and not (self.use_uncertainty_gate and self.use_induction):
            raise ValueError(
                "cplm_use_subword_morphology=True requires cplm_use_uncertainty_gate=True and cplm_use_induction=True."
            )
        self.query_tile_size = int(getattr(config, "cplm_query_tile_size", 256))
        self.vocab_chunk_size = int(getattr(config, "cplm_vocab_chunk_size", 4096))
        self.copy_bias_offset = float(getattr(config, "cplm_copy_bias_offset", -2.2))
        self.init_sink_bias = float(getattr(config, "cplm_sink_bias", 1.0))
        self.rms_norm_eps = float(config.rms_norm_eps)
        self.bos_token_id = getattr(config, "bos_token_id", None)

        init_sym_bias = -1.70 if self.use_uncertainty_gate else (math.log(max(2, self.vocab_size)) + self.copy_bias_offset)
        init_ind_bias = -1.40 if self.use_uncertainty_gate else (math.log(max(2, self.vocab_size)) - 1.5)

        # Stream 1: Symbol Copy (`j <= t -> x_j`)
        self.q_sym_proj = nn.Linear(self.hidden_size, self.copy_dim, bias=False)
        self.k_sym_proj = nn.Linear(self.hidden_size, self.copy_dim, bias=False)
        self.q_sym_norm = RMSNorm(self.copy_dim, eps=self.rms_norm_eps)
        self.k_sym_norm = RMSNorm(self.copy_dim, eps=self.rms_norm_eps)
        self.sym_rotary = RotaryEmbedding(
            self.copy_dim,
            max_position_embeddings=int(config.max_position_embeddings),
            theta=float(config.rope_theta),
        )
        self.w_copy_sym = nn.Parameter(torch.zeros(self.hidden_size))
        self.copy_sym_bias = nn.Parameter(torch.tensor(init_sym_bias))
        self.k_sym_sink = nn.Parameter(torch.zeros(self.copy_dim))
        self.sink_sym_bias = nn.Parameter(torch.tensor(self.init_sink_bias))
        for p_nd in (self.w_copy_sym, self.copy_sym_bias, self.k_sym_sink, self.sink_sym_bias):
            p_nd._no_weight_decay = True

        # Stream 2: Induction-Shifted Copy (`j < t -> x_{j+1}`)
        if self.use_induction:
            self.ind_rope_dim = max(2, (self.copy_dim // 2) & ~1)
            self.q_ind_proj = nn.Linear(self.hidden_size, self.copy_dim, bias=False)
            self.k_ind_proj = nn.Linear(self.hidden_size, self.copy_dim, bias=False)
            self.q_ind_norm = RMSNorm(self.copy_dim, eps=self.rms_norm_eps)
            self.k_ind_norm = RMSNorm(self.copy_dim, eps=self.rms_norm_eps)
            self.ind_rotary = RotaryEmbedding(
                self.ind_rope_dim,
                max_position_embeddings=int(config.max_position_embeddings),
                theta=float(config.rope_theta),
            )
            self.w_copy_ind = nn.Parameter(torch.zeros(self.hidden_size))
            self.copy_ind_bias = nn.Parameter(torch.tensor(init_ind_bias))
            self.k_ind_sink = nn.Parameter(torch.zeros(self.copy_dim))
            self.sink_ind_bias = nn.Parameter(torch.tensor(3.2))
            self.sink_ind_len_scale = nn.Parameter(torch.tensor(1.0))
            self.ssmax_ind = nn.Parameter(torch.tensor(0.35))
            self.sfx_weights = nn.Parameter(torch.tensor([3.2, 3.6, 4.0]))
            self.raw_recency = nn.Parameter(torch.tensor(-1.0))
            for p_ind in (
                self.w_copy_ind,
                self.copy_ind_bias,
                self.k_ind_sink,
                self.sink_ind_bias,
                self.sink_ind_len_scale,
                self.ssmax_ind,
                self.sfx_weights,
                self.raw_recency,
            ):
                p_ind._no_weight_decay = True

        if self.use_uncertainty_gate:
            self.router_gate_prior: nn.Parameter | None = nn.Parameter(
                torch.tensor(self._UNCERT_GATE_PRIOR_INIT, dtype=torch.float32)
            )
            self.router_gate_fc1: nn.Linear | None = nn.Linear(self.NUM_GATE_FEATURES, 16, bias=True)
            self.router_gate_fc2: nn.Linear | None = nn.Linear(16, 2, bias=False)
            self.router_gate_prior._no_weight_decay = True
            self.router_gate_fc1.weight._no_weight_decay = True
            if self.router_gate_fc1.bias is not None:
                self.router_gate_fc1.bias._no_weight_decay = True
            self.router_gate_fc2.weight._no_weight_decay = True
        else:
            self.router_gate_prior = None
            self.router_gate_fc1 = None
            self.router_gate_fc2 = None

        if self.use_pmi_prior:
            self.register_buffer("unigram_log_prior", torch.zeros(self.vocab_size, dtype=torch.float32), persistent=True)
            self.prior_scale = nn.Parameter(torch.tensor(0.85))
            self.lm_delta_bias = nn.Parameter(torch.zeros(self.vocab_size))
            self.prior_scale._no_weight_decay = True
            self.lm_delta_bias._no_weight_decay = True

        if self.use_support_tilt:
            self.support_tilt_proj: _ZeroInitLinear | None = _ZeroInitLinear(self.NUM_GATE_FEATURES + 2, 1, bias=True)
            self.support_tilt_proj.weight._no_weight_decay = True
            if self.support_tilt_proj.bias is not None:
                self.support_tilt_proj.bias._no_weight_decay = True
        else:
            self.support_tilt_proj = None

        if self.use_novel_lexical_mem:
            cplm_novel_lex_gate_in_features = _load_cplm_lexical().cplm_novel_lex_gate_in_features

            lex_gate_in = cplm_novel_lex_gate_in_features(
                use_dirichlet_backoff=self.use_dirichlet_backoff,
                use_mkn_backoff=self.use_mkn_backoff,
                use_skip_bigram=self.use_skip_bigram,
                use_rich_lex_gate=self.use_rich_lex_gate,
            )
            self.novel_lex_gate_proj: _ZeroInitLinear | None = _ZeroInitLinear(lex_gate_in, 1, bias=True)
            self.novel_lex_gate_proj.weight._no_weight_decay = True
            if self.novel_lex_gate_proj.bias is not None:
                self.novel_lex_gate_proj.bias._no_weight_decay = True
            if self.use_dirichlet_backoff:
                self.raw_dirichlet_tau: nn.Parameter | None = nn.Parameter(torch.tensor(math.log(math.expm1(6.0)), dtype=torch.float32))
                self.raw_count_gamma: nn.Parameter | None = nn.Parameter(torch.tensor(2.5, dtype=torch.float32))
                self.raw_dirichlet_tau._no_weight_decay = True
                self.raw_count_gamma._no_weight_decay = True
            else:
                self.raw_dirichlet_tau = None
                self.raw_count_gamma = None
            if self.use_skip_bigram and self.use_dirichlet_backoff:
                self.raw_skip_tau: nn.Parameter | None = nn.Parameter(torch.tensor(math.log(math.expm1(10.0)), dtype=torch.float32))
                self.raw_skip_tau._no_weight_decay = True
                self.raw_beta_skip: nn.Parameter | None = None
            elif self.use_skip_bigram:
                self.raw_skip_tau = None
                self.raw_beta_skip = nn.Parameter(torch.tensor(math.log(math.expm1(0.5)), dtype=torch.float32))
                self.raw_beta_skip._no_weight_decay = True
            else:
                self.raw_skip_tau = None
                self.raw_beta_skip = None
            self.register_buffer("lex_uni_keys", torch.empty(0, dtype=torch.int64), persistent=True)
            self.register_buffer("lex_uni_ids", torch.empty((0, self.lexical_top_k), dtype=torch.int32), persistent=True)
            self.register_buffer("lex_uni_cnts", torch.empty((0, self.lexical_top_k), dtype=torch.float32), persistent=True)
            self.register_buffer("lex_bi_keys", torch.empty(0, dtype=torch.int64), persistent=True)
            self.register_buffer("lex_bi_ids", torch.empty((0, self.lexical_top_k), dtype=torch.int32), persistent=True)
            self.register_buffer("lex_bi_cnts", torch.empty((0, self.lexical_top_k), dtype=torch.float32), persistent=True)
            if self.use_skip_bigram:
                self.register_buffer("lex_skip_keys", torch.empty(0, dtype=torch.int64), persistent=True)
                self.register_buffer("lex_skip_ids", torch.empty((0, self.lexical_top_k), dtype=torch.int32), persistent=True)
                self.register_buffer("lex_skip_cnts", torch.empty((0, self.lexical_top_k), dtype=torch.float32), persistent=True)
        else:
            self.novel_lex_gate_proj = None
            self.raw_dirichlet_tau = None
            self.raw_count_gamma = None
            self.raw_skip_tau = None
            self.raw_beta_skip = None

        if self.use_subword_morphology:
            self.morph_gate_proj: _ZeroInitLinear | None = _ZeroInitLinear(self.NUM_GATE_FEATURES + 4, 1, bias=True)
            self.morph_gate_proj.weight._no_weight_decay = True
            if self.morph_gate_proj.bias is not None:
                self.morph_gate_proj.bias._no_weight_decay = True
            self.register_buffer("morph_stem_of_tok", torch.full((self.vocab_size,), -1, dtype=torch.int16), persistent=True)
            self.register_buffer("morph_indptr", torch.zeros(1, dtype=torch.uint16), persistent=True)
            self.register_buffer("morph_members", torch.empty(0, dtype=torch.uint16), persistent=True)
        else:
            self.morph_gate_proj = None

        self.reset_cplm_parameters()

    def reset_cplm_parameters(self) -> None:
        if self.q_sym_proj.weight.device.type == "meta":
            return
        with torch.no_grad():
            init_sym_bias = -1.70 if self.use_uncertainty_gate else (math.log(max(2, self.vocab_size)) + self.copy_bias_offset)
            init_ind_bias = -1.40 if self.use_uncertainty_gate else (math.log(max(2, self.vocab_size)) - 1.5)
            nn.init.normal_(self.q_sym_proj.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.k_sym_proj.weight, mean=0.0, std=0.02)
            self.q_sym_norm.weight.fill_(1.0)
            self.k_sym_norm.weight.fill_(1.0)
            self.w_copy_sym.zero_()
            self.copy_sym_bias.fill_(init_sym_bias)
            self.k_sym_sink.zero_()
            self.sink_sym_bias.fill_(self.init_sink_bias)
            if self.use_induction:
                nn.init.normal_(self.q_ind_proj.weight, mean=0.0, std=0.02)
                self.k_ind_proj.weight.copy_(self.q_ind_proj.weight)
                self.q_ind_norm.weight.fill_(1.0)
                self.k_ind_norm.weight.fill_(1.0)
                self.w_copy_ind.zero_()
                self.copy_ind_bias.fill_(init_ind_bias)
                self.k_ind_sink.zero_()
                self.sink_ind_bias.fill_(3.2)
                self.sink_ind_len_scale.fill_(1.0)
                self.ssmax_ind.fill_(0.35)
                self.sfx_weights.copy_(torch.tensor([3.2, 3.6, 4.0], device=self.sfx_weights.device))
                self.raw_recency.fill_(-1.0)
            if (
                self.use_uncertainty_gate
                and self.router_gate_prior is not None
                and self.router_gate_fc1 is not None
                and self.router_gate_fc2 is not None
            ):
                self.router_gate_prior.copy_(
                    torch.tensor(
                        self._UNCERT_GATE_PRIOR_INIT,
                        dtype=self.router_gate_prior.dtype,
                        device=self.router_gate_prior.device,
                    )
                )
                nn.init.normal_(self.router_gate_fc1.weight, mean=0.0, std=0.15)
                if self.router_gate_fc1.bias is not None:
                    nn.init.zeros_(self.router_gate_fc1.bias)
                nn.init.zeros_(self.router_gate_fc2.weight)
            if self.use_pmi_prior:
                self.prior_scale.fill_(0.85)
                self.lm_delta_bias.zero_()
            if self.support_tilt_proj is not None:
                self.support_tilt_proj.reset_parameters()
            if self.novel_lex_gate_proj is not None:
                self.novel_lex_gate_proj.reset_parameters()
            if self.raw_dirichlet_tau is not None:
                self.raw_dirichlet_tau.fill_(math.log(math.expm1(6.0)))
            if self.raw_count_gamma is not None:
                self.raw_count_gamma.fill_(2.5)
            if self.raw_skip_tau is not None:
                self.raw_skip_tau.fill_(math.log(math.expm1(10.0)))
            if self.raw_beta_skip is not None:
                self.raw_beta_skip.fill_(math.log(math.expm1(0.5)))
            if self.morph_gate_proj is not None:
                self.morph_gate_proj.reset_parameters()

    @staticmethod
    def smoothed_log_prior_from_counts(
        counts: torch.Tensor, vocab_size: int, *, smoothing: float = 1.0
    ) -> torch.Tensor:
        if isinstance(smoothing, bool) or not isinstance(smoothing, (int, float)) or not math.isfinite(float(smoothing)) or float(smoothing) <= 0.0:
            raise ValueError(f"smoothing must be a finite float > 0, got {smoothing!r}")
        if counts.ndim != 1 or counts.numel() != int(vocab_size):
            raise ValueError(f"Expected 1-D counts of length {vocab_size}, got {tuple(counts.shape)}")
        c64 = counts.detach().to(dtype=torch.float64)
        if not bool(torch.isfinite(c64).all()) or bool((c64 < 0.0).any()):
            raise ValueError("Token counts for unigram_log_prior must be finite and non-negative")
        log_p = torch.log(c64 + float(smoothing))
        return (log_p - log_p.mean()).to(dtype=torch.float32)

    @torch.no_grad()
    def set_unigram_counts(self, counts: torch.Tensor, *, smoothing: float = 1.0) -> None:
        self.set_unigram_log_prior(
            self.smoothed_log_prior_from_counts(counts, self.vocab_size, smoothing=smoothing)
        )

    @torch.no_grad()
    def set_unigram_log_prior(self, log_prior: torch.Tensor) -> None:
        if not self.use_pmi_prior:
            raise ValueError("set_unigram_log_prior requires config.cplm_use_pmi_prior=True")
        if log_prior.ndim != 1 or log_prior.numel() != self.vocab_size:
            raise ValueError(f"Expected 1-D unigram_log_prior of length {self.vocab_size}, got {tuple(log_prior.shape)}")
        p = log_prior.detach().to(device=self.unigram_log_prior.device, dtype=torch.float32)
        if not bool(torch.isfinite(p).all()):
            raise ValueError(
                "set_unigram_log_prior received non-finite values (NaN or +/-inf); apply positive smoothing before log()"
            )
        self.unigram_log_prior.copy_(p - p.mean())

    @torch.no_grad()
    def set_lexical_memory(
        self,
        *,
        uni_keys: torch.Tensor,
        uni_ids: torch.Tensor,
        uni_cnts: torch.Tensor,
        bi_keys: torch.Tensor,
        bi_ids: torch.Tensor,
        bi_cnts: torch.Tensor,
        skip_keys: torch.Tensor | None = None,
        skip_ids: torch.Tensor | None = None,
        skip_cnts: torch.Tensor | None = None,
    ) -> None:
        if not self.use_novel_lexical_mem:
            raise ValueError("set_lexical_memory requires config.cplm_use_novel_lexical_mem=True")
        dev = self.q_sym_proj.weight.device
        tables = [
            ("uni", uni_keys, uni_ids, uni_cnts),
            ("bi", bi_keys, bi_ids, bi_cnts),
        ]
        skip_args = (skip_keys, skip_ids, skip_cnts)
        if any(t is not None for t in skip_args):
            if not all(t is not None for t in skip_args):
                raise ValueError("skip_keys, skip_ids, and skip_cnts must all be provided together")
            if not self.use_skip_bigram:
                raise ValueError("skip tables supplied but config.cplm_use_skip_bigram=False")
            assert skip_keys is not None and skip_ids is not None and skip_cnts is not None
            tables.append(("skip", skip_keys, skip_ids, skip_cnts))
        for name, keys_t, ids_t, cnts_t in tables:
            if keys_t.ndim != 1:
                raise ValueError(f"{name}_keys must be 1-D, got {tuple(keys_t.shape)}")
            m = int(keys_t.numel())
            if ids_t.shape != (m, self.lexical_top_k) or cnts_t.shape != (m, self.lexical_top_k):
                raise ValueError(
                    f"{name}_ids/{name}_cnts must have shape ({m}, {self.lexical_top_k}), got {tuple(ids_t.shape)} / {tuple(cnts_t.shape)}"
                )
            if m > 1 and bool((keys_t[1:] <= keys_t[:-1]).any()):
                raise ValueError(f"{name}_keys must be strictly sorted ascending")
            if not bool(torch.isfinite(cnts_t.float()).all()) or bool((cnts_t.float() < 0.0).any()):
                raise ValueError(f"{name}_cnts must be finite and non-negative")
        self.register_buffer("lex_uni_keys", uni_keys.detach().to(device=dev, dtype=torch.int64).contiguous(), persistent=True)
        self.register_buffer("lex_uni_ids", uni_ids.detach().to(device=dev, dtype=torch.int32).contiguous(), persistent=True)
        self.register_buffer("lex_uni_cnts", uni_cnts.detach().to(device=dev, dtype=torch.float32).contiguous(), persistent=True)
        self.register_buffer("lex_bi_keys", bi_keys.detach().to(device=dev, dtype=torch.int64).contiguous(), persistent=True)
        self.register_buffer("lex_bi_ids", bi_ids.detach().to(device=dev, dtype=torch.int32).contiguous(), persistent=True)
        self.register_buffer("lex_bi_cnts", bi_cnts.detach().to(device=dev, dtype=torch.float32).contiguous(), persistent=True)
        if self.use_skip_bigram and skip_keys is not None and skip_ids is not None and skip_cnts is not None:
            self.register_buffer("lex_skip_keys", skip_keys.detach().to(device=dev, dtype=torch.int64).contiguous(), persistent=True)
            self.register_buffer("lex_skip_ids", skip_ids.detach().to(device=dev, dtype=torch.int32).contiguous(), persistent=True)
            self.register_buffer("lex_skip_cnts", skip_cnts.detach().to(device=dev, dtype=torch.float32).contiguous(), persistent=True)

    @torch.no_grad()
    def set_subword_morphology_csr(
        self,
        stem_of_tok: torch.Tensor,
        indptr: torch.Tensor,
        members: torch.Tensor,
    ) -> None:
        if not self.use_subword_morphology:
            raise ValueError("set_subword_morphology_csr requires config.cplm_use_subword_morphology=True")
        validate_subword_morphology_csr = _load_cplm_lexical().validate_subword_morphology_csr

        validate_subword_morphology_csr(
            stem_of_tok,
            indptr,
            members,
            vocab_size=self.vocab_size,
            sep_token_id=self.bos_token_id,
        )
        dev = self.q_sym_proj.weight.device
        self.register_buffer("morph_stem_of_tok", stem_of_tok.detach().to(device=dev, dtype=torch.int16).contiguous(), persistent=True)
        self.register_buffer("morph_indptr", indptr.detach().to(device=dev, dtype=torch.uint16).contiguous(), persistent=True)
        self.register_buffer("morph_members", members.detach().to(device=dev, dtype=torch.uint16).contiguous(), persistent=True)

    @torch.no_grad()
    def build_and_set_lexical_memory(
        self,
        tokens: torch.Tensor | Iterable[torch.Tensor | None],
        *,
        bos_token_id: int | None = None,
        min_count: int = 2,
        mkn_discounts: tuple[float, float, float] | None = None,
    ) -> dict[str, int]:
        """Build document-isolated 1-gram, 2-gram, and optional skip-bigram top-K successor tables."""
        if not self.use_novel_lexical_mem:
            raise ValueError("build_and_set_lexical_memory requires config.cplm_use_novel_lexical_mem=True")
        eff_bos = self.bos_token_id if bos_token_id is None else bos_token_id
        if self.use_mkn_backoff or self.use_skip_bigram:
            build_cplm_mkn_and_skip_tables = _load_cplm_lexical().build_cplm_mkn_and_skip_tables

            def _iter_tok_stream() -> Iterator[torch.Tensor | None]:
                if isinstance(tokens, torch.Tensor):
                    rows = tokens.detach().cpu().to(torch.int64)
                    if rows.ndim == 1:
                        yield rows
                    elif rows.ndim == 2:
                        for r_idx in range(rows.shape[0]):
                            if r_idx > 0:
                                yield None
                            yield rows[r_idx]
                    else:
                        raise ValueError(f"Expected 1-D or 2-D token tensor, got {tuple(rows.shape)}")
                else:
                    for chunk in tokens:
                        if chunk is None:
                            yield None
                        elif isinstance(chunk, torch.Tensor):
                            c_cpu = chunk.detach().cpu().to(torch.int64)
                            if c_cpu.ndim == 1:
                                yield c_cpu
                            elif c_cpu.ndim == 2:
                                for r_idx in range(c_cpu.shape[0]):
                                    yield None
                                    yield c_cpu[r_idx]
                            else:
                                raise ValueError(f"Expected 1-D or 2-D token chunk, got {tuple(c_cpu.shape)}")
                        else:
                            raise ValueError(f"Expected torch.Tensor or None in token stream, got {type(chunk).__name__}")

            bufs, stats = build_cplm_mkn_and_skip_tables(
                _iter_tok_stream(),
                vocab_size=self.vocab_size,
                bos_token_id=eff_bos,
                min_count=max(1, int(min_count)),
                top_k=self.lexical_top_k,
                use_mkn_backoff=self.use_mkn_backoff,
                use_skip_bigram=self.use_skip_bigram,
                mkn_discounts=mkn_discounts,
            )
            self.set_lexical_memory(
                uni_keys=bufs["uni_keys"],
                uni_ids=bufs["uni_ids"],
                uni_cnts=bufs["uni_cnts"],
                bi_keys=bufs["bi_keys"],
                bi_ids=bufs["bi_ids"],
                bi_cnts=bufs["bi_cnts"],
                skip_keys=bufs.get("skip_keys"),
                skip_ids=bufs.get("skip_ids"),
                skip_cnts=bufs.get("skip_cnts"),
            )
            out_counts = {
                "uni_contexts": int(stats["uni_contexts"]),
                "bi_contexts": int(stats["bi_contexts"]),
                "stored_entries": int(stats["stored_entries"]),
            }
            if self.use_skip_bigram:
                out_counts["skip_contexts"] = int(stats.get("skip_contexts", 0))
            return out_counts
        from collections import Counter, defaultdict

        uni_map: dict[int, Counter[int]] = defaultdict(Counter)
        bi_map: dict[int, Counter[int]] = defaultdict(Counter)
        v_cap = self.vocab_size
        sep_id = int(eff_bos) if eff_bos is not None else -1

        def _ingest_row(row_list: list[int], prev_tail: list[int]) -> list[int]:
            if not row_list:
                return prev_tail
            combined = (prev_tail + row_list) if prev_tail else row_list
            prefix_len = len(prev_tail)
            n = len(combined)
            # Emit every transition (cur_tok -> nxt_tok) whose nxt_tok lies in row_list (index >= prefix_len).
            start_idx = max(0, prefix_len - 1)
            for idx in range(start_idx, n - 1):
                cur_tok = int(combined[idx])
                nxt_tok = int(combined[idx + 1])
                if not (0 <= cur_tok < v_cap and 0 <= nxt_tok < v_cap):
                    continue
                if nxt_tok == sep_id:
                    continue  # never cross a document boundary or emit separator as a successor
                uni_map[cur_tok][nxt_tok] += 1
                if idx >= 1 and cur_tok != sep_id:
                    prev_tok = int(combined[idx - 1])
                    if 0 <= prev_tok < v_cap:
                        bi_key = (prev_tok << 32) | cur_tok
                        bi_map[bi_key][nxt_tok] += 1
            return [int(combined[-2]), int(combined[-1])] if n >= 2 else [int(combined[-1])]

        if isinstance(tokens, torch.Tensor):
            rows = tokens.detach().cpu().to(torch.int64)
            if rows.ndim == 1:
                rows = rows.unsqueeze(0)
            elif rows.ndim != 2:
                raise ValueError(f"Expected 1-D or 2-D token tensor, got {tuple(rows.shape)}")
            for row_list in rows.tolist():
                _ingest_row(row_list, [])
        else:
            carry: list[int] = []
            for chunk in tokens:
                if chunk is None:
                    carry = []
                    continue
                if not isinstance(chunk, torch.Tensor):
                    raise ValueError(f"Expected torch.Tensor or None in token stream, got {type(chunk).__name__}")
                rows = chunk.detach().cpu().to(torch.int64)
                if rows.ndim == 1:
                    carry = _ingest_row(rows.tolist(), carry)
                elif rows.ndim == 2:
                    carry = []
                    for row_list in rows.tolist():
                        _ingest_row(row_list, [])
                else:
                    raise ValueError(f"Expected 1-D or 2-D token chunk, got {tuple(rows.shape)}")

        k_cap = self.lexical_top_k
        min_c = max(1, int(min_count))

        def _pack_table(raw_map: dict[int, Counter[int]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
            kept_keys: list[int] = []
            kept_ids: list[list[int]] = []
            kept_cnts: list[list[float]] = []
            entries = 0
            for ctx_k in sorted(raw_map):
                cands = [(cnt, -cand, cand) for cand, cnt in raw_map[ctx_k].items() if cnt >= min_c]
                if not cands:
                    continue
                cands.sort(reverse=True)
                top = cands[:k_cap]
                entries += len(top)
                pad_n = k_cap - len(top)
                kept_keys.append(ctx_k)
                kept_ids.append([item[2] for item in top] + [v_cap] * pad_n)
                kept_cnts.append([float(item[0]) for item in top] + [0.0] * pad_n)
            if not kept_keys:
                return (
                    torch.empty(0, dtype=torch.int64),
                    torch.empty((0, k_cap), dtype=torch.int32),
                    torch.empty((0, k_cap), dtype=torch.float32),
                    0,
                )
            return (
                torch.tensor(kept_keys, dtype=torch.int64),
                torch.tensor(kept_ids, dtype=torch.int32),
                torch.tensor(kept_cnts, dtype=torch.float32),
                entries,
            )

        uk, ui, uc, n_u = _pack_table(uni_map)
        bk, bi, bc, n_b = _pack_table(bi_map)
        self.set_lexical_memory(uni_keys=uk, uni_ids=ui, uni_cnts=uc, bi_keys=bk, bi_ids=bi, bi_cnts=bc)
        return {"uni_contexts": int(uk.numel()), "bi_contexts": int(bk.numel()), "stored_entries": n_u + n_b}

    @staticmethod
    def _segment_doc_ids_positions_and_tail(
        ids_all: torch.Tensor,
        valid_all: torch.Tensor,
        bos_token_id: int | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, total_len = ids_all.shape
        cum_valid = valid_all.long().cumsum(dim=-1)
        first_valid = valid_all & (cum_valid == 1)
        if bos_token_id is not None:
            is_start = first_valid | (valid_all & (ids_all == int(bos_token_id)))
        else:
            is_start = first_valid
        doc_ids = is_start.long().cumsum(dim=-1)
        idx = torch.arange(total_len, device=ids_all.device, dtype=torch.long).unsqueeze(0).expand_as(doc_ids)
        start_idx = torch.cummax(torch.where(is_start, idx, torch.zeros_like(idx)), dim=-1).values
        doc_pos = (idx - start_idx) * valid_all.long()
        if total_len > 0:
            last_start = start_idx[:, -1:]
            any_valid = cum_valid[:, -1:] > 0
        else:
            last_start = torch.zeros((bsz, 1), device=ids_all.device, dtype=torch.long)
            any_valid = torch.zeros((bsz, 1), device=valid_all.device, dtype=torch.bool)
        return doc_ids, doc_pos, last_start, any_valid

    @staticmethod
    def _segment_doc_ids_and_positions(
        ids_all: torch.Tensor,
        valid_all: torch.Tensor,
        bos_token_id: int | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        doc_ids, doc_pos, _, _ = CPLMPointerHead._segment_doc_ids_positions_and_tail(
            ids_all, valid_all, bos_token_id
        )
        return doc_ids, doc_pos

    def base_lm_logits(
        self,
        h_slice: torch.Tensor,
        lm_head_weight: torch.Tensor,
        softcap: float = 0.0,
    ) -> torch.Tensor:
        dev_type = h_slice.device.type
        ac_on = torch.is_autocast_enabled(dev_type)
        gemm_dtype = _resolve_cplm_gemm_dtype(h_slice, lm_head_weight)
        if self.use_pmi_prior and gemm_dtype != torch.float32:
            w_eff = lm_head_weight - lm_head_weight.mean(dim=0, keepdim=True)
            h_in = h_slice if ac_on or h_slice.dtype == w_eff.dtype else h_slice.to(w_eff.dtype)
            logits = F.linear(h_in, w_eff).float()
        else:
            h_in = (
                h_slice
                if ac_on or h_slice.dtype == lm_head_weight.dtype
                else h_slice.to(lm_head_weight.dtype)
            )
            logits = F.linear(h_in, lm_head_weight).float()
            if self.use_pmi_prior:
                w_mean = lm_head_weight.float().mean(dim=0, keepdim=True)
                logits = logits - F.linear(h_slice.float(), w_mean)
        if softcap > 0.0:
            logits = softcap * torch.tanh(logits / softcap)
        if self.use_pmi_prior:
            logits = (
                logits
                + self.prior_scale.float() * self.unigram_log_prior.to(device=logits.device, dtype=torch.float32)
                + self.lm_delta_bias.float()
            )
        return logits

    @torch.no_grad()
    def _vocab_chunked_logits_stats(
        self,
        logits: torch.Tensor,
        lse_precomputed: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `(lse, [h_norm, top1_uncert, ambig_12])` in L2-sized vocab chunks with zero `[..., V]` temporaries."""
        orig_shape = logits.shape[:-1]
        v_tot = int(logits.shape[-1])
        flat_lg = logits.detach().float().reshape(-1, v_tot)
        n_rows = int(flat_lg.shape[0])
        dev = flat_lg.device
        ln_v = math.log(max(2, v_tot))
        if n_rows == 0:
            e_lse = (
                lse_precomputed.detach().float()
                if lse_precomputed is not None
                else torch.empty(orig_shape, device=dev, dtype=torch.float32)
            )
            return e_lse, torch.empty((*orig_shape, 3), device=dev, dtype=torch.float32)

        v_step = max(1, min(v_tot, int(self.vocab_chunk_size)))
        m_acc = torch.full((n_rows,), float("-inf"), device=dev, dtype=torch.float32)
        s_acc = torch.zeros((n_rows,), device=dev, dtype=torch.float32)
        t_acc = torch.zeros((n_rows,), device=dev, dtype=torch.float32)
        top1 = torch.full((n_rows,), float("-inf"), device=dev, dtype=torch.float32)
        top2 = torch.full((n_rows,), float("-inf"), device=dev, dtype=torch.float32)
        d_buf = torch.empty((n_rows, v_step), device=dev, dtype=torch.float32)
        e_buf = torch.empty((n_rows, v_step), device=dev, dtype=torch.float32)

        for v0 in range(0, v_tot, v_step):
            v1 = min(v_tot, v0 + v_step)
            vc = v1 - v0
            z = flat_lg[:, v0:v1]
            if v_tot >= 2:
                c1, c2 = _fast_chunk_top2(z)
                mc = c1
                new_top1 = torch.maximum(top1, c1)
                top2 = torch.maximum(torch.minimum(top1, c1), torch.maximum(top2, c2))
                top1 = new_top1
            else:
                mc = z[:, 0].clone()
                top1 = mc
                top2 = mc

            mc_safe = torch.where(torch.isfinite(mc), mc, torch.zeros_like(mc))
            d = d_buf[:, :vc]
            torch.sub(z, mc_safe.unsqueeze(-1), out=d)
            d.clamp_min_(-120.0)
            e = e_buf[:, :vc]
            torch.exp(d, out=e)
            sc_sum = e.sum(dim=-1)
            d.mul_(e)
            tc_sum = -d.sum(dim=-1)

            m_new = torch.maximum(m_acc, mc)
            m_new_safe = torch.where(torch.isfinite(m_new), m_new, torch.zeros_like(m_new))
            alpha = torch.exp(m_acc - m_new_safe)
            beta = torch.exp(mc - m_new_safe)
            da = torch.where(alpha > 0.0, m_new_safe - m_acc, torch.zeros_like(m_acc))
            db = torch.where(beta > 0.0, m_new_safe - mc, torch.zeros_like(mc))
            t_acc = alpha * (t_acc + da * s_acc) + beta * (tc_sum + db * sc_sum)
            s_acc = alpha * s_acc + beta * sc_sum
            m_acc = m_new

        ln_s = torch.log(s_acc)
        lse_flat = (
            lse_precomputed.detach().float().reshape(n_rows)
            if lse_precomputed is not None
            else (m_acc + ln_s)
        )
        safe_s = torch.where(s_acc > 0.0, s_acc, torch.ones_like(s_acc))
        ent = torch.where(s_acc > 0.0, ln_s + t_acc / safe_s, torch.zeros_like(s_acc))
        h_norm_feat = ent / ln_v - 0.50
        top1_uncert_feat = -(top1 - lse_flat) / ln_v - 0.40
        ambig_12_feat = 0.50 - torch.tanh((top1 - top2).clamp_min(0.0) * 0.35)
        uncert = torch.stack([h_norm_feat, top1_uncert_feat, ambig_12_feat], dim=-1).reshape(*orig_shape, 3)
        return lse_flat.reshape(orig_shape), uncert

    @torch.no_grad()
    def _lm_uncertainty_features(self, logits: torch.Tensor, lse: torch.Tensor | None = None) -> torch.Tensor:
        """Compute stop-grad shift-invariant base-LM uncertainty features `[h_norm, top1_uncert, ambig_12]`."""
        _, uncert = self._vocab_chunked_logits_stats(logits, lse_precomputed=lse)
        return uncert

    def _chunked_lse_target_and_support(
        self,
        h_shift: torch.Tensor,
        lm_head_weight: torch.Tensor,
        shift_labels: torch.Tensor,
        *,
        chunk_size: int = 1024,
        softcap: float = 0.0,
        seen_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        bsz, slen, dim = h_shift.shape
        flat_h = h_shift.reshape(-1, dim)
        flat_y = shift_labels.reshape(-1).clamp(min=0, max=max(0, self.vocab_size - 1))
        flat_seen = seen_mask.reshape(-1, self.vocab_size) if seen_mask is not None else None
        tok_chunk = min(max(1, int(chunk_size)), 512)
        lse_flat, lp_flat, uncert_flat, lb_flat, top1_seen_flat = _L2VocabChunkedLMStatsFn.apply(
            flat_h,
            lm_head_weight,
            flat_y,
            self.use_pmi_prior,
            self.unigram_log_prior if self.use_pmi_prior else None,
            self.prior_scale if self.use_pmi_prior else None,
            self.lm_delta_bias if self.use_pmi_prior else None,
            float(softcap),
            self.use_uncertainty_gate,
            int(self.vocab_chunk_size),
            tok_chunk,
            flat_seen,
        )
        return (
            lse_flat.reshape(bsz, slen),
            lp_flat.reshape(bsz, slen),
            uncert_flat.reshape(bsz, slen, 3) if uncert_flat is not None else None,
            lb_flat.reshape(bsz, slen) if lb_flat is not None else None,
            top1_seen_flat.reshape(bsz, slen) if top1_seen_flat is not None else None,
        )

    def _chunked_lse_and_target_logp(
        self,
        h_shift: torch.Tensor,
        lm_head_weight: torch.Tensor,
        shift_labels: torch.Tensor,
        *,
        chunk_size: int = 1024,
        softcap: float = 0.0,
        use_ckpt: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        del use_ckpt  # _L2VocabChunkedLMStatsFn never saves [B, T, V] activations
        lse, lp, uncert, _, _ = self._chunked_lse_target_and_support(
            h_shift,
            lm_head_weight,
            shift_labels,
            chunk_size=chunk_size,
            softcap=softcap,
            seen_mask=None,
        )
        return lse, lp, uncert

    def _prepare_pointer_state(
        self,
        h_normed: torch.Tensor,
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        cache: OrreryCache | None = None,
        use_cache: bool = False,
        bos_token_id: int | None = None,
    ) -> dict[str, Any]:
        bsz, seq_len, _ = h_normed.shape
        if attention_mask is not None:
            cur_valid = attention_mask[:, -seq_len:].to(device=h_normed.device, dtype=torch.bool)
        else:
            cur_valid = torch.ones((bsz, seq_len), device=h_normed.device, dtype=torch.bool)

        eff_bos = self.bos_token_id if bos_token_id is None else bos_token_id
        eff_bos_int = int(eff_bos) if eff_bos is not None else None
        has_past = cache is not None and cache.cplm_ids is not None and cache.cplm_k_sym is not None

        if has_past:
            assert cache is not None and cache.cplm_ids is not None and cache.cplm_mask is not None
            past_ids = cache.cplm_ids.to(device=input_ids.device)
            past_valid = cache.cplm_mask.to(device=h_normed.device, dtype=torch.bool)
            past_len = int(past_ids.shape[1])

            can_inc_seg = (
                past_len > 0
                and cache.cplm_doc_ids is not None
                and cache.cplm_doc_pos is not None
                and cache.cplm_last_start_idx is not None
                and cache.cplm_any_valid is not None
                and cache.cplm_bos_id == eff_bos_int
                and cache.cplm_doc_ids.shape[1] == past_len
                and cache.cplm_doc_pos.shape[1] == past_len
            )
            if can_inc_seg:
                assert (
                    cache.cplm_doc_ids is not None
                    and cache.cplm_doc_pos is not None
                    and cache.cplm_last_start_idx is not None
                    and cache.cplm_any_valid is not None
                )
                past_doc_ids = cache.cplm_doc_ids.to(device=input_ids.device)
                past_doc_pos = cache.cplm_doc_pos.to(device=input_ids.device)
                past_last_start = cache.cplm_last_start_idx.to(device=input_ids.device)
                past_any_valid = cache.cplm_any_valid.to(device=h_normed.device, dtype=torch.bool)

                if seq_len == 1:
                    # O(1) fast path for single-token autoregressive decode (no arange/cumsum/cummax kernel launches).
                    cur_first_valid = cur_valid & (~past_any_valid)
                    if eff_bos_int is not None:
                        cur_is_start = cur_first_valid | (cur_valid & (input_ids == eff_bos_int))
                    else:
                        cur_is_start = cur_first_valid
                    cur_doc_ids = past_doc_ids[:, -1:] + cur_is_start.long()
                    cur_start_idx = torch.where(cur_is_start, past_last_start.new_full(past_last_start.shape, past_len), past_last_start)
                    cur_doc_pos = (past_len - cur_start_idx) * cur_valid.long()
                    new_last_start = cur_start_idx
                    new_any_valid = past_any_valid | cur_valid
                else:
                    cur_cum_valid = cur_valid.long().cumsum(dim=-1)
                    cur_first_valid = cur_valid & (~past_any_valid) & (cur_cum_valid == 1)
                    if eff_bos_int is not None:
                        cur_is_start = cur_first_valid | (cur_valid & (input_ids == eff_bos_int))
                    else:
                        cur_is_start = cur_first_valid
                    cur_doc_ids = past_doc_ids[:, -1:] + cur_is_start.long().cumsum(dim=-1)
                    cur_idx = (
                        past_len + torch.arange(seq_len, device=input_ids.device, dtype=torch.long).unsqueeze(0).expand(bsz, seq_len)
                    )
                    cur_local_start = torch.cummax(
                        torch.where(cur_is_start, cur_idx, torch.full_like(cur_idx, -1)), dim=-1
                    ).values
                    cur_start_idx = torch.maximum(past_last_start, cur_local_start)
                    cur_doc_pos = (cur_idx - cur_start_idx) * cur_valid.long()
                    new_last_start = cur_start_idx[:, -1:] if seq_len > 0 else past_last_start
                    new_any_valid = past_any_valid | (cur_cum_valid[:, -1:] > 0 if seq_len > 0 else past_any_valid)
                if use_cache:
                    ids_all = cache._append_cplm_buf("ids", past_ids, input_ids)
                    valid_all = cache._append_cplm_buf("mask", past_valid, cur_valid)
                    doc_ids_all = cache._append_cplm_buf("doc_ids", past_doc_ids, cur_doc_ids)
                    doc_pos_all = cache._append_cplm_buf("doc_pos", past_doc_pos, cur_doc_pos)
                else:
                    ids_all = torch.cat([past_ids, input_ids], dim=1)
                    valid_all = torch.cat([past_valid, cur_valid], dim=1)
                    doc_ids_all = torch.cat([past_doc_ids, cur_doc_ids], dim=1)
                    doc_pos_all = torch.cat([past_doc_pos, cur_doc_pos], dim=1)
            else:
                ids_all = cache._append_cplm_buf("ids", past_ids, input_ids) if use_cache else torch.cat([past_ids, input_ids], dim=1)
                valid_all = cache._append_cplm_buf("mask", past_valid, cur_valid) if use_cache else torch.cat([past_valid, cur_valid], dim=1)
                doc_ids_all, doc_pos_all, new_last_start, new_any_valid = self._segment_doc_ids_positions_and_tail(
                    ids_all, valid_all, eff_bos_int
                )
                cur_doc_pos = doc_pos_all[:, past_len:]
        else:
            past_len = 0
            ids_all = input_ids
            valid_all = cur_valid
            doc_ids_all, doc_pos_all, new_last_start, new_any_valid = self._segment_doc_ids_positions_and_tail(
                ids_all, valid_all, eff_bos_int
            )
            cur_doc_pos = doc_pos_all

        dev_type = h_normed.device.type
        ac_on = torch.is_autocast_enabled(dev_type)
        h_sym = (
            h_normed
            if ac_on or h_normed.dtype == self.q_sym_proj.weight.dtype
            else h_normed.to(self.q_sym_proj.weight.dtype)
        )
        q_sym = self.q_sym_norm(self.q_sym_proj(h_sym))
        k_sym = self.k_sym_norm(self.k_sym_proj(h_sym))
        cos_s, sin_s = self.sym_rotary(position_ids=cur_doc_pos, dtype=torch.float32)
        q_sym = apply_rope(q_sym.unsqueeze(1), cos_s, sin_s).squeeze(1).float()
        k_sym = apply_rope(k_sym.unsqueeze(1), cos_s, sin_s).squeeze(1).float()

        if has_past:
            assert cache is not None and cache.cplm_k_sym is not None
            prev_ks = cache.cplm_k_sym.to(device=k_sym.device, dtype=k_sym.dtype)
            k_sym_all = cache._append_cplm_buf("k_sym", prev_ks, k_sym) if use_cache else torch.cat([prev_ks, k_sym], dim=1)
        else:
            if use_cache and cache is not None:
                cache._cplm_buf.pop("k_sym", None)
            k_sym_all = k_sym

        q_ind: torch.Tensor | None = None
        k_ind_all: torch.Tensor | None = None
        if self.use_induction:
            h_ind = (
                h_normed
                if ac_on or h_normed.dtype == self.q_ind_proj.weight.dtype
                else h_normed.to(self.q_ind_proj.weight.dtype)
            )
            q_ind_raw = self.q_ind_norm(self.q_ind_proj(h_ind)).float()
            k_ind_raw = self.k_ind_norm(self.k_ind_proj(h_ind)).float()
            cos_i, sin_i = self.ind_rotary(position_ids=cur_doc_pos, dtype=torch.float32)
            rdim = self.ind_rope_dim
            q_ind = torch.cat(
                [q_ind_raw[..., :-rdim], apply_rope(q_ind_raw[..., -rdim:].unsqueeze(1), cos_i, sin_i).squeeze(1)],
                dim=-1,
            )
            k_ind = torch.cat(
                [k_ind_raw[..., :-rdim], apply_rope(k_ind_raw[..., -rdim:].unsqueeze(1), cos_i, sin_i).squeeze(1)],
                dim=-1,
            )
            if has_past and cache is not None and cache.cplm_k_ind is not None:
                prev_ki = cache.cplm_k_ind.to(device=k_ind.device, dtype=k_ind.dtype)
                k_ind_all = cache._append_cplm_buf("k_ind", prev_ki, k_ind) if use_cache else torch.cat([prev_ki, k_ind], dim=1)
            else:
                if use_cache and cache is not None:
                    cache._cplm_buf.pop("k_ind", None)
                k_ind_all = k_ind

        if use_cache and cache is not None:
            if not has_past:
                for b_key in ("ids", "mask", "doc_ids", "doc_pos"):
                    cache._cplm_buf.pop(b_key, None)
            cache.cplm_k_sym = k_sym_all.detach()
            cache.cplm_k_ind = k_ind_all.detach() if k_ind_all is not None else None
            cache.cplm_ids = ids_all.detach()
            cache.cplm_mask = valid_all.detach()
            cache.cplm_doc_ids = doc_ids_all.detach()
            cache.cplm_doc_pos = doc_pos_all.detach()
            cache.cplm_last_start_idx = new_last_start.detach()
            cache.cplm_any_valid = new_any_valid.detach()
            cache.cplm_bos_id = eff_bos_int

        return {
            "past_len": past_len,
            "ids_all": ids_all,
            "valid_all": valid_all,
            "doc_ids_all": doc_ids_all,
            "doc_pos_all": doc_pos_all,
            "q_sym": q_sym,
            "k_sym_all": k_sym_all,
            "q_ind": q_ind,
            "k_ind_all": k_ind_all,
        }

    def _mixture_gate_logs(
        self, h_q: torch.Tensor, lse_q: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hf = h_q.float()
        z_sym = (hf * self.w_copy_sym.float().view(1, 1, -1)).sum(dim=-1) + self.copy_sym_bias.float()
        if self.use_induction:
            z_ind = (hf * self.w_copy_ind.float().view(1, 1, -1)).sum(dim=-1) + self.copy_ind_bias.float()
            log_w = F.log_softmax(torch.stack([lse_q, z_sym, z_ind], dim=-1), dim=-1)
            return log_w[..., 0], log_w[..., 1], log_w[..., 2]
        log_w = F.log_softmax(torch.stack([lse_q, z_sym], dim=-1), dim=-1)
        return log_w[..., 0], log_w[..., 1], torch.full_like(log_w[..., 0], float("-inf"))

    def _tile_mixture_gate_logs(
        self,
        h_tile: torch.Tensor,
        lse_tile: torch.Tensor,
        lm_uncert_tile: torch.Tensor | None = None,
        ptr_gate_tile: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not self.use_uncertainty_gate:
            return self._mixture_gate_logs(h_tile, lse_tile)
        assert (
            lm_uncert_tile is not None
            and ptr_gate_tile is not None
            and self.router_gate_prior is not None
            and self.router_gate_fc1 is not None
            and self.router_gate_fc2 is not None
        )
        phi = torch.cat([lm_uncert_tile, ptr_gate_tile], dim=-1)
        hf = h_tile.float()
        base_z_sym = (hf * self.w_copy_sym.float().view(1, 1, -1)).sum(dim=-1) + self.copy_sym_bias.float()
        base_z_ind = (hf * self.w_copy_ind.float().view(1, 1, -1)).sum(dim=-1) + self.copy_ind_bias.float()
        ac_on = torch.is_autocast_enabled(phi.device.type)
        phi_fc = (
            phi
            if ac_on or phi.dtype == self.router_gate_fc1.weight.dtype
            else phi.to(self.router_gate_fc1.weight.dtype)
        )
        fc1_out = F.silu(self.router_gate_fc1(phi_fc))
        if not ac_on and fc1_out.dtype != self.router_gate_fc2.weight.dtype:
            fc1_out = fc1_out.to(self.router_gate_fc2.weight.dtype)
        gate_mod = torch.matmul(phi, self.router_gate_prior.float()) + 4.0 * self.router_gate_fc2(fc1_out).float()
        z_sym_t = base_z_sym + gate_mod[..., 0]
        z_ind_t = base_z_ind + gate_mod[..., 1]
        z_lm_t = torch.zeros_like(z_sym_t)
        log_w = F.log_softmax(torch.stack([z_lm_t, z_sym_t, z_ind_t], dim=-1), dim=-1)
        return log_w[..., 0], log_w[..., 1], log_w[..., 2]

    def _tile_pointer_attention(
        self,
        state: dict[str, Any],
        q_abs_idx: torch.Tensor,
        q_rel_slice: slice | torch.Tensor,
        *,
        max_k: int | None = None,
    ) -> dict[str, Any]:
        ids_all: torch.Tensor = state["ids_all"]
        valid_all: torch.Tensor = state["valid_all"]
        doc_ids_all: torch.Tensor = state["doc_ids_all"]
        doc_pos_all: torch.Tensor = state["doc_pos_all"]

        if max_k is None:
            eff_max_k = int(q_abs_idx.max().item()) + 1 if q_abs_idx.numel() > 0 else 0
        else:
            eff_max_k = max(0, min(int(max_k), int(ids_all.shape[1])))
        k_idx = torch.arange(eff_max_k, device=ids_all.device, dtype=torch.long)

        q_doc = doc_ids_all[:, q_abs_idx]
        k_doc = doc_ids_all[:, :eff_max_k]
        k_valid = valid_all[:, :eff_max_k]
        same_doc = (q_doc[:, :, None] == k_doc[:, None, :]) & k_valid[:, None, :]
        valid_sym = same_doc & (q_abs_idx[None, :, None] >= k_idx[None, None, :])

        base_scale = 1.0 / math.sqrt(self.copy_dim)
        qs_c = state["q_sym"][:, q_rel_slice]
        ks_c = state["k_sym_all"][:, :eff_max_k]
        k_sym_sink = F.rms_norm(self.k_sym_sink.float(), (self.copy_dim,), None, self.rms_norm_eps)
        sc_sym = (torch.bmm(qs_c, ks_c.transpose(1, 2)) * base_scale).masked_fill(~valid_sym, float("-inf"))
        sk_sym = ((qs_c * k_sym_sink.view(1, 1, -1)).sum(dim=-1, keepdim=True) * base_scale) + self.sink_sym_bias.float()
        la_sym_all = F.log_softmax(torch.cat([sc_sym, sk_sym], dim=-1), dim=-1)
        la_sym, ls_sym = la_sym_all[..., :-1], la_sym_all[..., -1]

        out: dict[str, Any] = {
            "max_k": eff_max_k,
            "inp_k": ids_all[:, :eff_max_k],
            "valid_sym": valid_sym,
            "la_sym": la_sym,
            "ls_sym": ls_sym,
        }

        if self.use_induction:
            next_valid = F.pad(valid_all[:, 1:], (0, 1), value=False)[:, :eff_max_k]
            valid_ind = same_doc & next_valid[:, None, :] & (q_abs_idx[None, :, None] > k_idx[None, None, :])
            qi_c = state["q_ind"][:, q_rel_slice]
            ki_c = state["k_ind_all"][:, :eff_max_k]
            dp_q_f = doc_pos_all[:, q_abs_idx].float()
            ss_mult_ind = (1.0 + F.softplus(self.ssmax_ind.float()) * torch.log(dp_q_f + math.e) / 4.0).unsqueeze(-1)
            sink_len_ind = F.softplus(self.sink_ind_len_scale.float()) * torch.log(dp_q_f + 1.0)
            sc_ind = torch.bmm(qi_c, ki_c.transpose(1, 2)) * base_scale * ss_mult_ind

            inp_q = ids_all[:, q_abs_idx]
            inp_k = ids_all[:, :eff_max_k]
            dp_q = doc_pos_all[:, q_abs_idx]
            dp_k = doc_pos_all[:, :eff_max_k]
            prev1_all = F.pad(ids_all[:, :-1], (1, 0), value=-2)
            prev2_all = F.pad(ids_all[:, :-2], (2, 0), value=-3)
            m1 = (inp_q[:, :, None] == inp_k[:, None, :]) & valid_ind
            m2 = m1 & (dp_q[:, :, None] >= 1) & (dp_k[:, None, :] >= 1) & (
                prev1_all[:, q_abs_idx, None] == prev1_all[:, None, :eff_max_k]
            )
            m3 = m2 & (dp_q[:, :, None] >= 2) & (dp_k[:, None, :] >= 2) & (
                prev2_all[:, q_abs_idx, None] == prev2_all[:, None, :eff_max_k]
            )
            sfx_w = F.softplus(self.sfx_weights.float())
            sfx_c1 = sfx_w[0]
            sfx_c2 = sfx_c1 + sfx_w[1]
            sfx_c3 = sfx_c2 + sfx_w[2]
            sfx_z0 = sfx_w.new_zeros(())
            sfx_bonus = torch.where(m3, sfx_c3, torch.where(m2, sfx_c2, torch.where(m1, sfx_c1, sfx_z0)))
            recency_coef = F.softplus(self.raw_recency.float())
            dist = (q_abs_idx[:, None] - k_idx[None, :]).clamp_min(1).float().unsqueeze(0)
            bonus = sfx_bonus - recency_coef * torch.log(dist)
            sc_ind = (sc_ind + bonus).masked_fill(~valid_ind, float("-inf"))
            k_ind_sink = F.rms_norm(self.k_ind_sink.float(), (self.copy_dim,), None, self.rms_norm_eps)
            sk_ind = (
                (qi_c * k_ind_sink.view(1, 1, -1)).sum(dim=-1) * base_scale
                + self.sink_ind_bias.float()
                + sink_len_ind
            ).unsqueeze(-1)
            la_ind_all = F.log_softmax(torch.cat([sc_ind, sk_ind], dim=-1), dim=-1)
            out["valid_ind"] = valid_ind
            out["la_ind"] = la_ind_all[..., :-1]
            out["ls_ind"] = la_ind_all[..., -1]
            out["nxt_k"] = F.pad(ids_all[:, 1:], (0, 1), value=0)[:, :eff_max_k]
            out["q_tok"] = inp_q
            out["q_prev_tok"] = torch.where(dp_q >= 1, prev1_all[:, q_abs_idx], torch.full_like(inp_q, -1))
            out["q_doc_pos"] = dp_q
            out["q_valid"] = valid_all[:, q_abs_idx]
            out["q_abs_idx"] = q_abs_idx
            if self.use_skip_bigram:
                sep_id = int(self.bos_token_id) if self.bos_token_id is not None else -1
                q_prev1 = torch.where(dp_q >= 1, prev1_all[:, q_abs_idx], torch.full_like(inp_q, -1))
                q_prev2_raw = torch.where(dp_q >= 2, prev2_all[:, q_abs_idx], torch.full_like(inp_q, -1))
                valid_skip_q = (
                    valid_all[:, q_abs_idx]
                    & (dp_q >= 2)
                    & (inp_q != sep_id)
                    & (q_prev1 != sep_id)
                    & (q_prev1 >= 0)
                    & (q_prev2_raw >= 0)
                )
                out["q_prev2_tok"] = torch.where(valid_skip_q, q_prev2_raw, torch.full_like(inp_q, -1))
                out["q_valid_skip"] = valid_skip_q
            if self.use_subword_morphology:
                out["morph_ids_all"] = state["ids_all"][:, :eff_max_k]
                out["morph_valid_all"] = state["valid_all"][:, :eff_max_k]
                out["morph_doc_ids_all"] = state["doc_ids_all"][:, :eff_max_k]
            if self.use_uncertainty_gate:
                with torch.no_grad():
                    sc_sym_d = sc_sym.detach()
                    sk_sym_d = sk_sym.detach()
                    sc_ind_d = sc_ind.detach()
                    sk_ind_d = sk_ind.detach()
                    has_valid_sym = valid_sym.any(dim=-1)
                    raw_max_sym = sc_sym_d.amax(dim=-1)
                    raw_lse_sym = torch.logsumexp(sc_sym_d, dim=-1)
                    max_sc_sym = torch.where(has_valid_sym, raw_max_sym, torch.zeros_like(raw_max_sym))
                    lse_sc_sym = torch.where(has_valid_sym, raw_lse_sym, torch.zeros_like(raw_lse_sym))
                    doc_len_q = dp_q_f + 1.0
                    sym_adv_feat = torch.where(
                        has_valid_sym,
                        torch.tanh((max_sc_sym - sk_sym_d.squeeze(-1)) / 3.0),
                        torch.full_like(max_sc_sym, -1.0),
                    )
                    sym_sharp_feat = torch.where(
                        has_valid_sym,
                        torch.tanh((max_sc_sym - (lse_sc_sym - torch.log(doc_len_q))) / 2.5),
                        torch.zeros_like(max_sc_sym),
                    )
                    has_valid_ind = valid_ind.any(dim=-1)
                    raw_max_ind = sc_ind_d.amax(dim=-1)
                    max_sc_ind = torch.where(has_valid_ind, raw_max_ind, torch.zeros_like(raw_max_ind))
                    raw_ind_adv = torch.where(
                        has_valid_ind,
                        (max_sc_ind - sk_ind_d.squeeze(-1)) / 3.5,
                        torch.full_like(max_sc_ind, -4.0),
                    )
                    ind_adv_feat = torch.tanh(raw_ind_adv)
                    log_doc_prog_feat = torch.log(doc_len_q) / math.log(257.0) - 0.50
                    is_doc_start_feat = (dp_q == 0).float()
                    has_m1_feat = m1.any(dim=-1).float() - 0.65
                    has_multigram_feat = m2.any(dim=-1).float() + 0.50 * m3.any(dim=-1).float()
                    out["ptr_gate_feats"] = torch.stack(
                        [
                            sym_adv_feat,
                            sym_sharp_feat,
                            ind_adv_feat,
                            log_doc_prog_feat,
                            is_doc_start_feat,
                            has_m1_feat,
                            has_multigram_feat,
                        ],
                        dim=-1,
                    )
        return out

    def _build_seen_support_pad(self, inp_k: torch.Tensor, valid_sym: torch.Tensor) -> torch.Tensor:
        """Return `[B, Q_tile, V + 1]` active-file support mask with sentinel column `V` set to `True`."""
        bsz, q_tile, _ = valid_sym.shape
        seen_pad = torch.zeros((bsz, q_tile, self.vocab_size + 1), device=valid_sym.device, dtype=torch.bool)
        if inp_k.shape[1] > 0:
            clamped_k = inp_k.clamp(0, self.vocab_size - 1).unsqueeze(1).expand(bsz, q_tile, -1)
            scatter_idx = clamped_k.masked_fill(~valid_sym, self.vocab_size)
            seen_pad.scatter_(-1, scatter_idx, True)
        seen_pad[..., self.vocab_size] = True
        return seen_pad

    @torch.no_grad()
    def _lookup_lexical_candidates(
        self,
        q_tok: torch.Tensor,
        q_prev_tok: torch.Tensor,
        q_valid: torch.Tensor,
        q_prev2_tok: torch.Tensor | None = None,
        q_valid_skip: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Retrieve `[B, Q_tile, S, K_lex]` 2-gram (0), 1-gram (1), and optional skip-bigram (2) candidates."""
        bsz, q_tile = q_tok.shape
        dev = q_tok.device
        k_cap = self.lexical_top_k
        n_streams = 3 if self.use_skip_bigram else 2
        rid = torch.full((bsz, q_tile, n_streams, k_cap), self.vocab_size, device=dev, dtype=torch.long)
        cnt = torch.zeros((bsz, q_tile, n_streams, k_cap), device=dev, dtype=torch.float32)
        if not self.use_novel_lexical_mem:
            return rid, cnt

        if self.lex_bi_keys.numel() > 0:
            bi_keys = self.lex_bi_keys.to(device=dev)
            bi_valid = q_valid & (q_prev_tok >= 0) & (q_tok >= 0) & (q_tok < self.vocab_size)
            bi_query = ((q_prev_tok.clamp_min(0).to(torch.int64) << 32) | q_tok.clamp_min(0).to(torch.int64)).reshape(-1)
            bi_pos = torch.searchsorted(bi_keys, bi_query).clamp(max=bi_keys.numel() - 1)
            bi_hit = (bi_keys[bi_pos] == bi_query) & bi_valid.reshape(-1)
            if bool(bi_hit.any()):
                bi_ids_g = self.lex_bi_ids.to(device=dev)[bi_pos].to(torch.long).view(bsz, q_tile, k_cap)
                bi_cnt_g = self.lex_bi_cnts.to(device=dev)[bi_pos].view(bsz, q_tile, k_cap)
                mask_3d = bi_hit.view(bsz, q_tile, 1)
                rid[:, :, 0, :] = torch.where(mask_3d, bi_ids_g, rid[:, :, 0, :])
                cnt[:, :, 0, :] = torch.where(mask_3d, bi_cnt_g, cnt[:, :, 0, :])

        if self.lex_uni_keys.numel() > 0:
            uni_keys = self.lex_uni_keys.to(device=dev)
            uni_valid = q_valid & (q_tok >= 0) & (q_tok < self.vocab_size)
            uni_query = q_tok.clamp_min(0).to(torch.int64).reshape(-1)
            uni_pos = torch.searchsorted(uni_keys, uni_query).clamp(max=uni_keys.numel() - 1)
            uni_hit = (uni_keys[uni_pos] == uni_query) & uni_valid.reshape(-1)
            if bool(uni_hit.any()):
                uni_ids_g = self.lex_uni_ids.to(device=dev)[uni_pos].to(torch.long).view(bsz, q_tile, k_cap)
                uni_cnt_g = self.lex_uni_cnts.to(device=dev)[uni_pos].view(bsz, q_tile, k_cap)
                mask_3d = uni_hit.view(bsz, q_tile, 1)
                rid[:, :, 1, :] = torch.where(mask_3d, uni_ids_g, rid[:, :, 1, :])
                cnt[:, :, 1, :] = torch.where(mask_3d, uni_cnt_g, cnt[:, :, 1, :])

        if (
            self.use_skip_bigram
            and q_prev2_tok is not None
            and q_valid_skip is not None
            and self.lex_skip_keys.numel() > 0
        ):
            sk_keys = self.lex_skip_keys.to(device=dev)
            sk_valid = q_valid & q_valid_skip & (q_prev2_tok >= 0) & (q_tok >= 0) & (q_tok < self.vocab_size)
            sk_query = ((q_prev2_tok.clamp_min(0).to(torch.int64) << 32) | q_tok.clamp_min(0).to(torch.int64)).reshape(-1)
            sk_pos = torch.searchsorted(sk_keys, sk_query).clamp(max=sk_keys.numel() - 1)
            sk_hit = (sk_keys[sk_pos] == sk_query) & sk_valid.reshape(-1)
            if bool(sk_hit.any()):
                sk_ids_g = self.lex_skip_ids.to(device=dev)[sk_pos].to(torch.long).view(bsz, q_tile, k_cap)
                sk_cnt_g = self.lex_skip_cnts.to(device=dev)[sk_pos].view(bsz, q_tile, k_cap)
                mask_3d = sk_hit.view(bsz, q_tile, 1)
                rid[:, :, 2, :] = torch.where(mask_3d, sk_ids_g, rid[:, :, 2, :])
                cnt[:, :, 2, :] = torch.where(mask_3d, sk_cnt_g, cnt[:, :, 2, :])

        return rid, cnt

    @torch.no_grad()
    def _compute_subword_morphology_route(
        self,
        *,
        t_attn: dict[str, Any],
        seen_pad: torch.Tensor,
        cand_ids: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Causal, ``<|file_sep|>``-isolated subword morphology stem transfer (exact FP64 conservation)."""
        bsz, q_tile = t_attn["q_tok"].shape
        dev = t_attn["q_tok"].device
        r_shape = (bsz, q_tile, 1) if cand_ids is not None else (bsz, q_tile, self.vocab_size)
        r_prob = torch.zeros(r_shape, device=dev, dtype=torch.float64)
        extra = torch.zeros((bsz, q_tile, 2), device=dev, dtype=torch.float32)
        active = torch.zeros((bsz, q_tile), device=dev, dtype=torch.bool)
        if not self.use_subword_morphology or int(self.morph_indptr.numel()) <= 1:
            return r_prob, extra, active

        stem_lut = self.morph_stem_of_tok.to(device=dev, dtype=torch.long)
        indptr = self.morph_indptr.to(device=dev, dtype=torch.long)
        members = self.morph_members.to(device=dev, dtype=torch.long)
        num_classes = int(indptr.numel()) - 1
        stem_size = indptr[1:] - indptr[:-1]
        if self.use_pmi_prior:
            lp_all = self.unigram_log_prior.to(device=dev, dtype=torch.float64)
            # Per-stem max-shift avoids global exp() underflow when all members of a stem have very negative log-prior.
            mem_stems = stem_lut[members]
            stem_max_lp = torch.full((num_classes,), float("-inf"), device=dev, dtype=torch.float64)
            stem_max_lp.scatter_reduce_(0, mem_stems, 0.5 * lp_all[members], reduce="amax", include_self=True)
            stem_shift_tok = stem_max_lp[stem_lut.clamp_min(0)]
            shifted_arg = (0.5 * lp_all - stem_shift_tok).clamp(max=0.0)
            prior_w = torch.where(stem_lut >= 0, torch.exp(shifted_arg), torch.ones_like(lp_all))
        else:
            mem_stems = stem_lut[members]
            prior_w = torch.ones(self.vocab_size, device=dev, dtype=torch.float64)
        stem_total_w = torch.zeros(num_classes, device=dev, dtype=torch.float64)
        stem_total_w.scatter_add_(0, mem_stems, prior_w[members])

        ids_all = t_attn["morph_ids_all"].clamp(0, self.vocab_size - 1)
        valid_all = t_attn["morph_valid_all"]
        doc_ids_all = t_attn["morph_doc_ids_all"]
        q_abs_idx = t_attn["q_abs_idx"]

        for b in range(bsz):
            q_valid_b = valid_all[b, q_abs_idx]
            if not bool(q_valid_b.any()):
                continue
            q_docs_b = doc_ids_all[b, q_abs_idx]
            for d_val in torch.unique(q_docs_b[q_valid_b]).tolist():
                q_sel = (q_docs_b == d_val) & q_valid_b
                q_local = torch.nonzero(q_sel, as_tuple=False).squeeze(-1)
                q_abs_here = q_abs_idx[q_local]
                max_q = int(q_abs_here.max().item())
                src_mask = (doc_ids_all[b, : max_q + 1] == d_val) & valid_all[b, : max_q + 1]
                src_pos = torch.nonzero(src_mask, as_tuple=False).squeeze(-1)
                seg_len = int(src_pos.numel())
                if seg_len == 0:
                    continue
                x_seg = ids_all[b, src_pos]
                g_seg = stem_lut[x_seg]
                valid_g = g_seg >= 0
                if not bool(valid_g.any()):
                    continue
                uniq_stems, inv_valid = torch.unique(g_seg[valid_g], sorted=True, return_inverse=True)
                stem_size_loc = stem_size[uniq_stems]
                if not bool((stem_size_loc > 1).any()):
                    continue
                n_uniq = int(uniq_stems.numel())
                local_g = torch.full((seg_len,), -1, device=dev, dtype=torch.long)
                local_g[valid_g] = inv_valid
                local_g_safe = local_g.clamp_min(0)
                pos_ar = torch.arange(seg_len, device=dev, dtype=torch.long)
                q_in_seg = torch.searchsorted(src_pos, q_abs_here)

                first_pos = torch.full((self.vocab_size,), seg_len, device=dev, dtype=torch.long)
                first_pos.scatter_reduce_(0, x_seg, pos_ar, reduce="amin", include_self=True)
                is_first = first_pos[x_seg] == pos_ar
                fg_mask = is_first & valid_g

                first_c = torch.zeros((seg_len, n_uniq), device=dev, dtype=torch.int64)
                first_w = torch.zeros((seg_len, n_uniq), device=dev, dtype=torch.float64)
                if bool(fg_mask.any()):
                    fg_pos = pos_ar[fg_mask]
                    fg_loc = local_g[fg_mask]
                    first_c[fg_pos, fg_loc] = 1
                    first_w[fg_pos, fg_loc] = prior_w[x_seg[fg_mask]]
                cum_c = first_c.cumsum(dim=0)
                cum_w = first_w.cumsum(dim=0)

                occ_mat = torch.zeros((seg_len, n_uniq), device=dev, dtype=torch.int64)
                occ_mat[pos_ar[valid_g], inv_valid] = 1
                occ_count = occ_mat.cumsum(dim=0)[pos_ar, local_g_safe]

                stem_total_w_loc = stem_total_w[uniq_stems]
                nleft_qd = stem_size_loc.unsqueeze(0) - cum_c[q_in_seg]
                wleft_qd = stem_total_w_loc.unsqueeze(0) - cum_w[q_in_seg]
                nleft_qj = nleft_qd[:, local_g_safe]
                wleft_qj = wleft_qd[:, local_g_safe]

                lag_qj = q_in_seg.unsqueeze(1) - pos_ar.unsqueeze(0)
                live = (lag_qj >= 0) & valid_g.unsqueeze(0) & (nleft_qj > 0)
                g_prev = torch.cat([g_seg.new_full((1,), -1), g_seg[:-1]], dim=0)
                g_q = g_seg[q_in_seg]
                induction = (g_q.unsqueeze(1) >= 0) & (g_q.unsqueeze(1) == g_prev.unsqueeze(0))

                lag_f = lag_qj.clamp_min(0).to(torch.float64)
                occ_f = occ_count.clamp_min(1).to(torch.float64).unsqueeze(0)
                votes = ((1.0 / torch.sqrt(1.0 + lag_f)) + 8.0 * induction.to(torch.float64)) / torch.sqrt(occ_f)
                votes = votes.masked_fill(~live, 0.0)
                z = votes.sum(dim=-1, keepdim=True)
                attn = votes / z.clamp_min(1e-30)

                if bool((live & (wleft_qj <= 0.0)).any()):
                    # Exact unseen member weight sum fallback if extreme priors cause subtraction cancellation.
                    q_len = int(q_in_seg.numel())
                    wleft_exact = torch.zeros((q_len, n_uniq), device=dev, dtype=torch.float64)
                    seen_v_q = seen_pad[b, q_local, : self.vocab_size]
                    for d_i in range(n_uniq):
                        cls_id = int(uniq_stems[d_i].item())
                        m_toks = members[indptr[cls_id] : indptr[cls_id + 1]]
                        m_unseen = ~seen_v_q[:, m_toks]
                        wleft_exact[:, d_i] = (m_unseen.to(torch.float64) * prior_w[m_toks].unsqueeze(0)).sum(dim=-1)
                    wleft_qj = wleft_exact[:, local_g_safe]

                # Drop any live source whose remaining unseen cousin weight underflowed to 0 so mass is strictly conserved.
                if bool((live & (wleft_qj <= 0.0)).any()):
                    live = live & (wleft_qj > 0.0)
                    votes = votes.masked_fill(~live, 0.0)
                    z = votes.sum(dim=-1, keepdim=True)
                    attn = votes / z.clamp_min(1e-30)

                coef = torch.where(live & (wleft_qj > 0.0), attn / wleft_qj.clamp_min(1e-300), torch.zeros_like(attn))
                extra[b, q_local, 0] = torch.log1p(live.sum(dim=-1).float()) / 4.0
                extra[b, q_local, 1] = (induction & live).any(dim=-1).float()
                active[b, q_local] = (z.squeeze(-1) > 0.0) & (coef.sum(dim=-1) > 0.0)

                if cand_ids is not None:
                    y_here = cand_ids[b, q_local, 0].clamp(0, self.vocab_size - 1)
                    y_g = stem_lut[y_here]
                    matching = (g_seg.unsqueeze(0) == y_g.unsqueeze(1)) & live
                    r_val = (coef * matching.to(torch.float64)).sum(dim=-1) * prior_w[y_here]
                    r_val = r_val.masked_fill(seen_pad[b, q_local, y_here], 0.0)
                    r_prob[b, q_local, 0] = r_val
                else:
                    q_len = int(q_in_seg.numel())
                    stem_mass = torch.zeros((q_len, n_uniq), device=dev, dtype=torch.float64)
                    stem_mass.scatter_add_(1, local_g_safe.unsqueeze(0).expand(q_len, seg_len), coef)
                    s_starts = indptr[uniq_stems]
                    d_ids = torch.arange(n_uniq, device=dev, dtype=torch.long)
                    local_d_of_m = torch.repeat_interleave(d_ids, stem_size_loc)
                    base_off = torch.repeat_interleave(s_starts, stem_size_loc)
                    cum_sizes = torch.cumsum(stem_size_loc, dim=0) - stem_size_loc
                    within_off = torch.arange(int(stem_size_loc.sum().item()), device=dev, dtype=torch.long) - torch.repeat_interleave(
                        cum_sizes, stem_size_loc
                    )
                    mem_toks = members[base_off + within_off]
                    vals = stem_mass[:, local_d_of_m] * prior_w[mem_toks].unsqueeze(0)
                    r_prob[b, q_local.unsqueeze(1), mem_toks.unsqueeze(0)] = vals
                    r_prob[b, q_local] = r_prob[b, q_local].masked_fill(seen_pad[b, q_local, : self.vocab_size], 0.0)

        return r_prob, extra, active

    def _apply_support_tilt_and_lexical_mem(
        self,
        *,
        phi: torch.Tensor,
        seen_pad: torch.Tensor,
        lb_outside: torch.Tensor,
        top1_seen: torch.Tensor,
        log_w_gen: torch.Tensor,
        lp_base: torch.Tensor,
        cand_ids: torch.Tensor | None,
        t_attn: dict[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply exact support-partitioned log-odds tilt (`Z_t = 1 + u_t(exp(delta_t) - 1)`), novel lexical memory, and morphology.

        ``lp_base`` has shape `[B, Q_tile, 1]` when ``cand_ids`` is `[B, Q_tile, 1]` (`forward_nll`),
        or `[B, Q_tile, V]` when ``cand_ids`` is ``None`` (`forward_log_probs`). Returns `(lp_corrected, log_z)`.
        """
        use_fp64_fuse = (
            self.use_mkn_backoff
            or self.use_skip_bigram
            or self.use_rich_lex_gate
            or self.use_subword_morphology
        )
        bsz, q_tile = log_w_gen.shape
        has_outside = torch.isfinite(lb_outside)
        if use_fp64_fuse:
            lw_g = log_w_gen.double()
            lb_o = lb_outside.double()
            lu = torch.where(has_outside, (lw_g + lb_o).clamp_max(0.0), torch.full_like(lw_g, float("-inf")))
            u_prob = torch.where(has_outside, torch.exp(lu), torch.zeros_like(lw_g))
        else:
            lu = torch.where(has_outside, (log_w_gen + lb_outside).clamp_max(0.0), torch.full_like(log_w_gen, float("-inf")))
            u_prob = torch.where(has_outside, torch.exp(lu), torch.zeros_like(log_w_gen))

        phi_det = phi.detach().float()
        top1_det = top1_seen.detach().float().unsqueeze(-1)
        u_det = u_prob.detach().float().unsqueeze(-1)
        base_f = torch.cat([phi_det, top1_det, u_det], dim=-1)

        if self.use_support_tilt and self.support_tilt_proj is not None:
            ac_on = torch.is_autocast_enabled(base_f.device.type)
            tf_in = (
                base_f
                if ac_on or base_f.dtype == self.support_tilt_proj.weight.dtype
                else base_f.to(self.support_tilt_proj.weight.dtype)
            )
            if use_fp64_fuse:
                raw_d = self.support_tilt_proj(tf_in).double().squeeze(-1)
                delta = 2.0 * torch.tanh(raw_d * 0.5)
                log_z = torch.log1p((u_prob * torch.expm1(delta)).clamp_min(-1.0 + 1e-12))
            else:
                raw_d = self.support_tilt_proj(tf_in).float().squeeze(-1)
                delta = 2.0 * torch.tanh(raw_d * 0.5)
                log_z = torch.log1p((u_prob * torch.expm1(delta)).clamp_min(-1.0 + 1e-7))
        else:
            delta = torch.zeros_like(u_prob)
            log_z = torch.zeros_like(u_prob)

        novel_lp = lp_base.double() if use_fp64_fuse else lp_base
        if self.use_novel_lexical_mem and self.novel_lex_gate_proj is not None:
            rid, cnt = self._lookup_lexical_candidates(
                t_attn["q_tok"],
                t_attn["q_prev_tok"],
                t_attn["q_valid"],
                t_attn.get("q_prev2_tok"),
                t_attn.get("q_valid_skip"),
            )
            hit = seen_pad.gather(-1, rid.flatten(-2)).view_as(rid)
            c_masked = (cnt.double() if use_fp64_fuse else cnt).masked_fill(hit, 0.0)
            if self.use_dirichlet_backoff and self.raw_dirichlet_tau is not None and self.raw_count_gamma is not None:
                work_dt = torch.float64 if use_fp64_fuse else torch.float32
                tau = F.softplus(self.raw_dirichlet_tau.to(work_dt)).clamp_min(0.25)
                gamma = 0.5 + 0.5 * torch.sigmoid(self.raw_count_gamma.to(work_dt))
                c_bi = c_masked[:, :, 0, :]
                c_uni = c_masked[:, :, 1, :]
                s_bi = c_bi.sum(dim=-1, keepdim=True)
                s_uni = c_uni.sum(dim=-1, keepdim=True)
                p_bi_num = torch.where(c_bi > 0.0, torch.pow(torch.where(c_bi > 0.0, c_bi, torch.ones_like(c_bi)), gamma), torch.zeros_like(c_bi))
                p_uni_num = torch.where(c_uni > 0.0, torch.pow(torch.where(c_uni > 0.0, c_uni, torch.ones_like(c_uni)), gamma), torch.zeros_like(c_uni))
                p_bi = p_bi_num / p_bi_num.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                p_uni = p_uni_num / p_uni_num.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                has_bi = s_bi > 0.0
                has_uni = s_uni > 0.0
                lam_bi = torch.where(
                    has_bi & has_uni,
                    s_bi / (s_bi + tau),
                    torch.where(has_bi, torch.ones_like(s_bi), torch.zeros_like(s_bi)),
                )
                w_bi_sc = lam_bi * p_bi
                w_uni_sc = (1.0 - lam_bi) * p_uni
                if self.use_skip_bigram and self.raw_skip_tau is not None:
                    c_sk = c_masked[:, :, 2, :]
                    s_sk = c_sk.sum(dim=-1, keepdim=True)
                    tau_sk = F.softplus(self.raw_skip_tau.to(work_dt)).clamp_min(0.25)
                    p_sk_num = torch.where(c_sk > 0.0, torch.pow(torch.where(c_sk > 0.0, c_sk, torch.ones_like(c_sk)), gamma), torch.zeros_like(c_sk))
                    p_sk = p_sk_num / p_sk_num.sum(dim=-1, keepdim=True).clamp_min(1e-30)
                    has_bu = (s_bi + s_uni) > 0.0
                    has_sk = s_sk > 0.0
                    lam_sk = torch.where(
                        has_bu & has_sk,
                        0.5 * s_sk / (s_sk + tau_sk),
                        torch.where(has_sk, torch.ones_like(s_sk), torch.zeros_like(s_sk)),
                    )
                    k_sel = rid.flatten(-2)
                    w_raw_3 = torch.cat(((1.0 - lam_sk) * w_bi_sc, (1.0 - lam_sk) * w_uni_sc, lam_sk * p_sk), dim=-1)
                    w_norm = w_raw_3 / w_raw_3.sum(dim=-1, keepdim=True).clamp_min(1e-30)
                    count_tot = s_bi + s_uni + s_sk
                    extra_list = [
                        s_bi.detach().float().log1p() / 8.0,
                        s_uni.detach().float().log1p() / 8.0,
                        lam_bi.detach().float(),
                        s_sk.detach().float().log1p() / 8.0,
                        lam_sk.detach().float(),
                        w_norm.detach().float().amax(dim=-1, keepdim=True),
                    ]
                    if self.use_rich_lex_gate:
                        extra_list.append((c_masked > 0.0).sum(dim=-1).float().log1p() / 4.0)
                    lex_feats = torch.cat([base_f, *extra_list], dim=-1)
                else:
                    k_bi = rid[:, :, 0, :]
                    k_uni = rid[:, :, 1, :]
                    match_bu = (k_bi.unsqueeze(-1) == k_uni.unsqueeze(-2)) & (w_bi_sc.unsqueeze(-1) > 0.0) & (w_uni_sc.unsqueeze(-2) > 0.0)
                    w_bi_merged = w_bi_sc + (match_bu.to(work_dt) * w_uni_sc.unsqueeze(-2)).sum(dim=-1)
                    w_uni_merged = w_uni_sc.masked_fill(match_bu.any(dim=-2), 0.0)
                    k_sel = torch.cat([k_bi, k_uni], dim=-1)
                    w_norm = torch.cat([w_bi_merged, w_uni_merged], dim=-1)
                    count_tot = s_bi + s_uni
                    extra_list = [
                        s_bi.detach().float().log1p() / 8.0,
                        s_uni.detach().float().log1p() / 8.0,
                        lam_bi.detach().float(),
                        w_norm.detach().float().amax(dim=-1, keepdim=True),
                    ]
                    if self.use_rich_lex_gate:
                        extra_list.append((c_masked > 0.0).sum(dim=-1).float().log1p() / 4.0)
                    lex_feats = torch.cat([base_f, *extra_list], dim=-1)
                has_cand = (count_tot > 0.0) & has_outside.unsqueeze(-1)
            elif self.use_mkn_backoff:
                c_bi = c_masked[:, :, 0, :]
                c_uni = c_masked[:, :, 1, :]
                sb = c_bi.sum(dim=-1, keepdim=True)
                su = c_uni.sum(dim=-1, keepdim=True)
                k_sel = rid.flatten(-2)
                if self.use_skip_bigram and self.raw_beta_skip is not None:
                    beta = F.softplus(self.raw_beta_skip.double()).clamp(0.01, 10.0)
                    c_sk_scaled = beta * c_masked[:, :, 2, :]
                    ssk = c_sk_scaled.sum(dim=-1, keepdim=True)
                    w_cat = torch.cat((c_bi, c_uni, c_sk_scaled), dim=-1)
                    tot_w = (sb + su + ssk).clamp_min(1e-30)
                    w_norm = w_cat / w_cat.sum(dim=-1, keepdim=True).clamp_min(1e-30)
                    count_tot = sb + su + ssk
                    cards = (c_masked > 0.0).sum(dim=-1).float().log1p() / 4.0
                    if self.use_rich_lex_gate:
                        lex_feats = torch.cat(
                            [
                                base_f,
                                sb.detach().float().log1p() / 4.0,
                                su.detach().float(),
                                ssk.detach().float().log1p() / 4.0,
                                (sb / tot_w).detach().float(),
                                (ssk / tot_w).detach().float(),
                                w_norm.detach().float().amax(dim=-1, keepdim=True),
                                cards,
                            ],
                            dim=-1,
                        )
                    else:
                        lex_feats = torch.cat([base_f, cards], dim=-1)
                else:
                    w_cat = torch.cat((c_bi, c_uni), dim=-1)
                    tot_w = (sb + su).clamp_min(1e-30)
                    w_norm = w_cat / w_cat.sum(dim=-1, keepdim=True).clamp_min(1e-30)
                    count_tot = sb + su
                    cards = (c_masked > 0.0).sum(dim=-1).float().log1p() / 4.0
                    if self.use_rich_lex_gate:
                        lex_feats = torch.cat(
                            [
                                base_f,
                                sb.detach().float().log1p() / 4.0,
                                su.detach().float(),
                                (sb / tot_w).detach().float(),
                                w_norm.detach().float().amax(dim=-1, keepdim=True),
                                cards,
                            ],
                            dim=-1,
                        )
                    else:
                        lex_feats = torch.cat([base_f, cards], dim=-1)
                has_cand = (count_tot > 0.0) & has_outside.unsqueeze(-1)
            elif self.use_skip_bigram and self.raw_beta_skip is not None:
                beta = F.softplus(self.raw_beta_skip.double()).clamp(0.01, 10.0)
                c_bi = c_masked[:, :, 0, :]
                c_uni = c_masked[:, :, 1, :]
                c_sk_scaled = beta * c_masked[:, :, 2, :]
                sb = c_bi.sum(dim=-1, keepdim=True)
                su = c_uni.sum(dim=-1, keepdim=True)
                ssk = c_sk_scaled.sum(dim=-1, keepdim=True)
                w_cat = torch.cat((c_bi, c_uni, c_sk_scaled), dim=-1)
                tot_w = (sb + su + ssk).clamp_min(1e-30)
                k_sel = rid.flatten(-2)
                w_norm = w_cat / w_cat.sum(dim=-1, keepdim=True).clamp_min(1e-30)
                count_tot = sb + su + ssk
                has_cand = (count_tot > 0.0) & has_outside.unsqueeze(-1)
                if self.use_rich_lex_gate:
                    cards = (c_masked > 0.0).sum(dim=-1).float().log1p() / 4.0
                    lex_feats = torch.cat(
                        [
                            base_f,
                            sb.detach().float().log1p() / 4.0,
                            su.detach().float(),
                            ssk.detach().float().log1p() / 4.0,
                            (sb / tot_w).detach().float(),
                            (ssk / tot_w).detach().float(),
                            w_norm.detach().float().amax(dim=-1, keepdim=True),
                            cards,
                        ],
                        dim=-1,
                    )
                else:
                    lex_feats = torch.cat(
                        [
                            base_f,
                            count_tot.detach().float().log1p() / 8.0,
                            ssk.detach().float().log1p() / 8.0,
                            w_norm.detach().float().amax(dim=-1, keepdim=True),
                        ],
                        dim=-1,
                    )
            else:
                use2 = c_masked[:, :, 0, :].sum(dim=-1, keepdim=True) > 0.0
                k_sel = torch.where(use2, rid[:, :, 0, :], rid[:, :, 1, :])
                w_raw = torch.where(use2, c_masked[:, :, 0, :], c_masked[:, :, 1, :])
                count_tot = w_raw.sum(dim=-1, keepdim=True)
                has_cand = (count_tot > 0.0) & has_outside.unsqueeze(-1)
                w_norm = w_raw / count_tot.clamp_min(1.0)
                if self.use_rich_lex_gate:
                    sb = c_masked[:, :, 0, :].sum(dim=-1, keepdim=True)
                    su = c_masked[:, :, 1, :].sum(dim=-1, keepdim=True)
                    tot_w = (sb + su).clamp_min(1e-30)
                    cards = (c_masked > 0.0).sum(dim=-1).float().log1p() / 4.0
                    lex_feats = torch.cat(
                        [
                            base_f,
                            sb.detach().float().log1p() / 4.0,
                            su.detach().float(),
                            (sb / tot_w).detach().float(),
                            w_norm.detach().float().amax(dim=-1, keepdim=True),
                            cards,
                        ],
                        dim=-1,
                    )
                else:
                    lex_feats = torch.cat(
                        [base_f, count_tot.detach().float().log1p() / 8.0, w_norm.detach().float().amax(dim=-1, keepdim=True)],
                        dim=-1,
                    )
            ac_on = torch.is_autocast_enabled(lex_feats.device.type)
            lf_in = (
                lex_feats
                if ac_on or lex_feats.dtype == self.novel_lex_gate_proj.weight.dtype
                else lex_feats.to(self.novel_lex_gate_proj.weight.dtype)
            )
            raw_b = (self.novel_lex_gate_proj(lf_in).double() if use_fp64_fuse else self.novel_lex_gate_proj(lf_in).float()) - 3.89182
            log_keep = torch.where(has_cand, F.logsigmoid(-raw_b), torch.zeros_like(raw_b))
            safe_lu = torch.where(has_outside, lu, torch.zeros_like(lu)).unsqueeze(-1)
            log_mem_w = safe_lu + F.logsigmoid(raw_b)

            if cand_ids is not None:
                r_prob = (w_norm * (k_sel == cand_ids).to(w_norm.dtype)).sum(dim=-1, keepdim=True)
            else:
                r_buf = w_norm.new_zeros((bsz, q_tile, self.vocab_size + 1))
                r_buf.scatter_add_(-1, k_sel, w_norm)
                r_prob = r_buf[..., : self.vocab_size]

            has_r = has_cand & (r_prob > 0.0)
            safe_log_r = torch.log(torch.where(has_r, r_prob, torch.ones_like(r_prob)))
            lp_kept = novel_lp + log_keep
            novel_lp = torch.where(has_r, torch.logaddexp(lp_kept, log_mem_w + safe_log_r), lp_kept)

        if self.use_subword_morphology and self.morph_gate_proj is not None:
            m_r, m_extra, m_act_flag = self._compute_subword_morphology_route(
                t_attn=t_attn,
                seen_pad=seen_pad,
                cand_ids=cand_ids,
            )
            morph_feats = torch.cat([base_f, m_extra.detach().float()], dim=-1)
            ac_on = torch.is_autocast_enabled(morph_feats.device.type)
            mf_in = (
                morph_feats
                if ac_on or morph_feats.dtype == self.morph_gate_proj.weight.dtype
                else morph_feats.to(self.morph_gate_proj.weight.dtype)
            )
            raw_m = self.morph_gate_proj(mf_in).double() - 3.5
            m_active = (m_act_flag & has_outside).unsqueeze(-1)
            m_keep = torch.where(m_active, F.logsigmoid(-raw_m), torch.zeros_like(raw_m))
            safe_lu = torch.where(has_outside, lu, torch.zeros_like(lu)).unsqueeze(-1)
            m_mem_w = safe_lu + F.logsigmoid(raw_m)
            m_has_r = m_active & (m_r > 0.0)
            safe_log_mr = torch.log(torch.where(m_has_r, m_r, torch.ones_like(m_r)))
            novel_lp = torch.where(m_has_r, torch.logaddexp(novel_lp + m_keep, m_mem_w + safe_log_mr), novel_lp + m_keep)

        if cand_ids is not None:
            is_novel = ~seen_pad.gather(-1, cand_ids)
        else:
            is_novel = ~seen_pad[..., : self.vocab_size]

        lp_base_w = lp_base.double() if use_fp64_fuse else lp_base
        lp_out = torch.where(is_novel, novel_lp + delta.unsqueeze(-1), lp_base_w) - log_z.unsqueeze(-1)
        if use_fp64_fuse:
            return lp_out.float(), log_z.float()
        return lp_out, log_z

    def _run_nll_tile(
        self,
        state: dict[str, Any],
        t0: int,
        t1: int,
        past_len: int,
        h_tile: torch.Tensor,
        tgt_c: torch.Tensor,
        lm_head_weight: torch.Tensor,
        softcap: float,
        chunk_size: int,
        need_support: bool,
        lse_tile_pre: torch.Tensor | None,
        lp_lm_tile_pre: torch.Tensor | None,
        uncert_tile_pre: torch.Tensor | None,
        static_lw_lm0: torch.Tensor | None,
        static_lw_sym: torch.Tensor | None,
        static_lw_ind: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q_abs = past_len + torch.arange(t0, t1, device=h_tile.device, dtype=torch.long)
        t_attn = self._tile_pointer_attention(state, q_abs, slice(t0, t1), max_k=past_len + t1)

        inp_k = t_attn["inp_k"]
        valid_sym = t_attn["valid_sym"]

        if need_support:
            seen_pad = self._build_seen_support_pad(inp_k, valid_sym)
            lse_tile, lp_lm_tile, uncert_tile, lb_tile, top1_seen_tile = self._chunked_lse_target_and_support(
                h_tile,
                lm_head_weight,
                tgt_c,
                chunk_size=chunk_size,
                softcap=softcap,
                seen_mask=seen_pad[..., : self.vocab_size],
            )
        else:
            assert lse_tile_pre is not None and lp_lm_tile_pre is not None
            seen_pad = None
            lse_tile = lse_tile_pre
            lp_lm_tile = lp_lm_tile_pre
            uncert_tile = uncert_tile_pre
            lb_tile = None
            top1_seen_tile = None

        if self.use_uncertainty_gate:
            assert uncert_tile is not None
            lw_lm0, lw_sym, lw_ind = self._tile_mixture_gate_logs(
                h_tile,
                lse_tile,
                uncert_tile,
                t_attn.get("ptr_gate_feats"),
            )
        else:
            assert static_lw_lm0 is not None and static_lw_sym is not None and static_lw_ind is not None
            lw_lm0 = static_lw_lm0
            lw_sym = static_lw_sym
            lw_ind = static_lw_ind

        la_sym, ls_sym = t_attn["la_sym"], t_attn["ls_sym"]
        match_sym = (inp_k.unsqueeze(1) == tgt_c.unsqueeze(2)) & valid_sym
        has_sym = match_sym.any(dim=-1)
        mla_sym = la_sym.masked_fill(~match_sym, float("-inf"))
        safe_sym = torch.where(has_sym.unsqueeze(-1), mla_sym, torch.zeros_like(mla_sym))
        sym_term = torch.where(
            has_sym,
            lw_sym + torch.logsumexp(safe_sym, dim=-1),
            torch.full_like(ls_sym, float("-inf")),
        )

        if self.use_induction:
            valid_ind = t_attn["valid_ind"]
            la_ind, ls_ind = t_attn["la_ind"], t_attn["ls_ind"]
            nxt_k = t_attn["nxt_k"]
            match_ind = (nxt_k.unsqueeze(1) == tgt_c.unsqueeze(2)) & valid_ind
            has_ind = match_ind.any(dim=-1)
            mla_ind = la_ind.masked_fill(~match_ind, float("-inf"))
            safe_ind = torch.where(has_ind.unsqueeze(-1), mla_ind, torch.zeros_like(mla_ind))
            ind_term = torch.where(
                has_ind,
                lw_ind + torch.logsumexp(safe_ind, dim=-1),
                torch.full_like(ls_ind, float("-inf")),
            )
            log_w_gen = torch.logsumexp(
                torch.stack([lw_lm0, lw_sym + ls_sym, lw_ind + ls_ind], dim=-1),
                dim=-1,
            )
        else:
            log_w_gen = torch.logaddexp(lw_lm0, lw_sym + ls_sym)
            has_ind = torch.zeros_like(has_sym)
            ind_term = torch.full_like(ls_sym, float("-inf"))

        gen_term = log_w_gen + lp_lm_tile
        lp_c = torch.where(has_sym, torch.logaddexp(gen_term, sym_term), gen_term)
        if self.use_induction:
            lp_c = torch.where(has_ind, torch.logaddexp(lp_c, ind_term), lp_c)

        if need_support:
            assert (
                seen_pad is not None
                and lb_tile is not None
                and top1_seen_tile is not None
                and uncert_tile is not None
            )
            ptr_feats = t_attn["ptr_gate_feats"]
            phi_tile = torch.cat([uncert_tile, ptr_feats], dim=-1)
            lp_corr, log_z = self._apply_support_tilt_and_lexical_mem(
                phi=phi_tile,
                seen_pad=seen_pad,
                lb_outside=lb_tile,
                top1_seen=top1_seen_tile,
                log_w_gen=log_w_gen,
                lp_base=lp_c.unsqueeze(-1),
                cand_ids=tgt_c.unsqueeze(-1),
                t_attn=t_attn,
            )
            lp_final = lp_corr.squeeze(-1)
            with torch.no_grad():
                gate_t = ((1.0 - torch.exp(log_w_gen)) * torch.exp(-log_z)).clamp(0.0, 1.0)
        else:
            lp_final = lp_c
            with torch.no_grad():
                gate_t = (1.0 - torch.exp(log_w_gen)).clamp(0.0, 1.0)

        return -lp_final, gate_t.detach(), lse_tile

    def forward_nll(
        self,
        h_normed: torch.Tensor,
        input_ids: torch.Tensor,
        shift_labels: torch.Tensor,
        lm_head_weight: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        cache: OrreryCache | None = None,
        use_cache: bool = False,
        bos_token_id: int | None = None,
        softcap: float = 0.0,
        chunk_size: int = 1024,
        use_chunked: bool = True,
        compute_z_loss: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Compute exact `[B, T_q]` next-token NLL (`T_q = shift_labels.shape[1]`), optional z-loss, and `g_t`."""
        tq = int(shift_labels.shape[1])
        h_shift = h_normed[:, :tq, :]
        state = self._prepare_pointer_state(
            h_normed,
            input_ids,
            attention_mask=attention_mask,
            cache=cache,
            use_cache=use_cache,
            bos_token_id=bos_token_id,
        )
        past_len: int = state["past_len"]
        need_support = (
            self.use_support_tilt
            or self.use_novel_lexical_mem
            or self.use_subword_morphology
        )

        if not need_support:
            lse_v, log_p_lm_target, uncert_feats = self._chunked_lse_and_target_logp(
                h_shift,
                lm_head_weight,
                shift_labels,
                chunk_size=chunk_size,
                softcap=softcap,
                use_ckpt=use_chunked,
            )
            if not self.use_uncertainty_gate:
                static_lw_lm0, static_lw_sym, static_lw_ind = self._mixture_gate_logs(h_shift, lse_v)
            else:
                static_lw_lm0 = static_lw_sym = static_lw_ind = None
        else:
            lse_v = log_p_lm_target = uncert_feats = None
            static_lw_lm0 = static_lw_sym = static_lw_ind = None

        safe_targets = shift_labels.clamp(min=0)
        tile = max(1, min(tq, self.query_tile_size))
        nll_chunks: list[torch.Tensor] = []
        gate_chunks: list[torch.Tensor] = []
        lse_chunks: list[torch.Tensor] = []

        ckpt_tiles = bool(
            use_chunked
            and torch.is_grad_enabled()
            and (
                h_normed.requires_grad
                or lm_head_weight.requires_grad
                or any(p.requires_grad for p in self.parameters())
            )
        )

        for t0 in range(0, tq, tile):
            t1 = min(tq, t0 + tile)
            h_tile = h_shift[:, t0:t1]
            tgt_c = safe_targets[:, t0:t1]
            lse_pre = lse_v[:, t0:t1] if lse_v is not None else None
            lp_pre = log_p_lm_target[:, t0:t1] if log_p_lm_target is not None else None
            unc_pre = uncert_feats[:, t0:t1] if uncert_feats is not None else None
            slw0 = static_lw_lm0[:, t0:t1] if static_lw_lm0 is not None else None
            slws = static_lw_sym[:, t0:t1] if static_lw_sym is not None else None
            slwi = static_lw_ind[:, t0:t1] if static_lw_ind is not None else None

            def _tile_fn(
                _h: torch.Tensor,
                _w: torch.Tensor,
                _lse: torch.Tensor | None,
                _lp: torch.Tensor | None,
                _sl0: torch.Tensor | None,
                _sls: torch.Tensor | None,
                _sli: torch.Tensor | None,
                _t0: int = t0,
                _t1: int = t1,
                _tgt: torch.Tensor = tgt_c,
                _unc: torch.Tensor | None = unc_pre,
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                return self._run_nll_tile(
                    state,
                    _t0,
                    _t1,
                    past_len,
                    _h,
                    _tgt,
                    _w,
                    softcap,
                    chunk_size,
                    need_support,
                    _lse,
                    _lp,
                    _unc,
                    _sl0,
                    _sls,
                    _sli,
                )

            if ckpt_tiles:
                nll_t, gate_t, lse_t = torch.utils.checkpoint.checkpoint(
                    _tile_fn,
                    h_tile,
                    lm_head_weight,
                    lse_pre,
                    lp_pre,
                    slw0,
                    slws,
                    slwi,
                    use_reentrant=False,
                )
            else:
                nll_t, gate_t, lse_t = _tile_fn(h_tile, lm_head_weight, lse_pre, lp_pre, slw0, slws, slwi)
            nll_chunks.append(nll_t)
            gate_chunks.append(gate_t)
            if compute_z_loss and need_support:
                lse_chunks.append(lse_t)

        z_loss_val: torch.Tensor | None = None
        if compute_z_loss:
            lse_for_z = torch.cat(lse_chunks, dim=1) if need_support else lse_v
            assert lse_for_z is not None
            valid_tok = shift_labels != -100
            z_loss_val = (lse_for_z.square() * valid_tok.to(lse_for_z.dtype)).sum() / valid_tok.sum().clamp(min=1)

        token_nll = torch.cat(nll_chunks, dim=1)
        token_nll = torch.where(shift_labels != -100, token_nll, torch.zeros_like(token_nll))
        g_t = torch.cat(gate_chunks, dim=1)
        return token_nll, z_loss_val, g_t

    def forward_log_probs(
        self,
        h_normed: torch.Tensor,
        input_ids: torch.Tensor,
        lm_head_weight: torch.Tensor,
        *,
        logits_to_keep: int | torch.Tensor = 0,
        attention_mask: torch.Tensor | None = None,
        cache: OrreryCache | None = None,
        use_cache: bool = False,
        bos_token_id: int | None = None,
        softcap: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return exact normalized `[B, Q, V]` log-probabilities (`sum_v exp(log_p) == 1.0`) and `[B, Q]` copy gate `g_t`."""
        bsz = int(h_normed.shape[0])
        seq_len = int(h_normed.shape[1])
        state = self._prepare_pointer_state(
            h_normed,
            input_ids,
            attention_mask=attention_mask,
            cache=cache,
            use_cache=use_cache,
            bos_token_id=bos_token_id,
        )
        past_len: int = state["past_len"]
        is_contiguous_keep = isinstance(logits_to_keep, int)
        if is_contiguous_keep:
            start_pos = max(0, seq_len - logits_to_keep) if logits_to_keep > 0 else 0
            q_rel_all = torch.arange(start_pos, seq_len, device=h_normed.device, dtype=torch.long)
        else:
            start_pos = 0
            q_rel_all = torch.remainder(logits_to_keep.to(device=h_normed.device, dtype=torch.long), seq_len)

        nq = int(q_rel_all.numel())
        if nq == 0:
            return (
                h_normed.new_empty((bsz, 0, self.vocab_size), dtype=torch.float32),
                h_normed.new_empty((bsz, 0), dtype=torch.float32),
            )

        need_support = (
            self.use_support_tilt
            or self.use_novel_lexical_mem
            or self.use_subword_morphology
        )
        tile = max(1, min(nq, self.query_tile_size))
        lp_chunks: list[torch.Tensor] = []
        gate_chunks: list[torch.Tensor] = []

        for q0 in range(0, nq, tile):
            q1 = min(nq, q0 + tile)
            q_tile = q1 - q0
            if is_contiguous_keep:
                rel_s = start_pos + q0
                rel_e = start_pos + q1
                q_rel = q_rel_all[q0:q1]
                q_abs = past_len + q_rel
                h_c = h_normed[:, rel_s:rel_e, :]
                t_attn = self._tile_pointer_attention(state, q_abs, slice(rel_s, rel_e), max_k=past_len + rel_e)
            else:
                q_rel = q_rel_all[q0:q1]
                q_abs = past_len + q_rel
                h_c = h_normed[:, q_rel, :]
                t_attn = self._tile_pointer_attention(state, q_abs, q_rel)

            logits_c = self.base_lm_logits(h_c, lm_head_weight, softcap=softcap)
            if self.use_uncertainty_gate:
                if torch.is_grad_enabled():
                    lse_c = torch.logsumexp(logits_c, dim=-1)
                    _, lm_uncert_c = self._vocab_chunked_logits_stats(logits_c, lse_precomputed=lse_c)
                else:
                    lse_c, lm_uncert_c = self._vocab_chunked_logits_stats(logits_c)
            else:
                lse_c = torch.logsumexp(logits_c, dim=-1)
                lm_uncert_c = None
            log_w_lm0, log_w_sym, log_w_ind = self._tile_mixture_gate_logs(
                h_c, lse_c, lm_uncert_c, t_attn.get("ptr_gate_feats")
            )

            ls_sym = t_attn["ls_sym"]
            if self.use_induction:
                ls_ind = t_attn["ls_ind"]
                log_w_gen = torch.logsumexp(
                    torch.stack([log_w_lm0, log_w_sym + ls_sym, log_w_ind + ls_ind], dim=-1),
                    dim=-1,
                )
            else:
                log_w_gen = torch.logaddexp(log_w_lm0, log_w_sym + ls_sym)

            z_max_c = logits_c.amax(dim=-1, keepdim=True)
            z_shift_c = logits_c - z_max_c
            lse_shift_c = torch.logsumexp(z_shift_c, dim=-1, keepdim=True)
            lp_gen_all = log_w_gen.unsqueeze(-1) + (z_shift_c - lse_shift_c)
            inp_k = t_attn["inp_k"].clamp(0, self.vocab_size - 1)
            max_k = int(inp_k.shape[1])
            if max_k > 0:
                idx_sym = inp_k.unsqueeze(1).expand(bsz, q_tile, max_k)
                lw_sym_tok = log_w_sym.unsqueeze(-1) + t_attn["la_sym"]
                if self.use_induction:
                    nxt_k = t_attn["nxt_k"].clamp(0, self.vocab_size - 1)
                    idx_ind = nxt_k.unsqueeze(1).expand(bsz, q_tile, max_k)
                    lw_ind_tok = log_w_ind.unsqueeze(-1) + t_attn["la_ind"]
                    copy_idx = torch.cat([idx_sym, idx_ind], dim=-1)
                    copy_logw = torch.cat([lw_sym_tok, lw_ind_tok], dim=-1)
                else:
                    copy_idx = idx_sym
                    copy_logw = lw_sym_tok

                # Grouped log-sum-exp in log space (`O13`): avoids FP32 `exp()` underflow on extreme negative scores.
                m_v = lp_gen_all.detach().clone()
                m_v.scatter_reduce_(-1, copy_idx, copy_logw.detach(), reduce="amax", include_self=True)
                m_safe = torch.where(torch.isfinite(m_v), m_v, torch.zeros_like(m_v))
                sum_exp = torch.exp(lp_gen_all - m_safe)
                m_for_copy = m_safe.gather(-1, copy_idx)
                copy_exp = torch.where(
                    torch.isfinite(copy_logw),
                    torch.exp(copy_logw - m_for_copy),
                    torch.zeros_like(copy_logw),
                )
                sum_exp = sum_exp.scatter_add(-1, copy_idx, copy_exp)
                lp_tile = torch.where(sum_exp > 0.0, m_safe + torch.log(sum_exp), lp_gen_all)
            else:
                lp_tile = lp_gen_all

            if need_support:
                assert lm_uncert_c is not None
                seen_pad = self._build_seen_support_pad(t_attn["inp_k"], t_attn["valid_sym"])
                seen_v = seen_pad[..., : self.vocab_size]
                full_seen = seen_v.all(dim=-1)
                use_fp64_lb = (
                    self.use_mkn_backoff
                    or self.use_skip_bigram
                    or self.use_rich_lex_gate
                    or self.use_subword_morphology
                )
                z_shift_f = z_shift_c.double() if use_fp64_lb else z_shift_c
                lse_shift_f = torch.logsumexp(z_shift_f, dim=-1, keepdim=True)
                zo_shift = z_shift_f.masked_fill(seen_v & ~full_seen.unsqueeze(-1), float("-inf"))
                lb_outside = (torch.logsumexp(zo_shift, dim=-1) - lse_shift_f.squeeze(-1)).masked_fill(
                    full_seen, float("-inf")
                )
                top1_seen = seen_v.gather(-1, logits_c.argmax(dim=-1, keepdim=True)).squeeze(-1).float()
                phi_c = torch.cat([lm_uncert_c, t_attn["ptr_gate_feats"]], dim=-1)
                lp_tile, log_z = self._apply_support_tilt_and_lexical_mem(
                    phi=phi_c,
                    seen_pad=seen_pad,
                    lb_outside=lb_outside,
                    top1_seen=top1_seen,
                    log_w_gen=log_w_gen,
                    lp_base=lp_tile,
                    cand_ids=None,
                    t_attn=t_attn,
                )
                with torch.no_grad():
                    gate_chunks.append(((1.0 - torch.exp(log_w_gen)) * torch.exp(-log_z)).clamp(0.0, 1.0))
            else:
                with torch.no_grad():
                    gate_chunks.append((1.0 - torch.exp(log_w_gen)).clamp(0.0, 1.0))

            lp_chunks.append(lp_tile)

        return torch.cat(lp_chunks, dim=1), torch.cat(gate_chunks, dim=1)


class MultiTokenPredictionHead(nn.Module):
    """DeepSeek-V3 style lightweight Multi-Token Prediction (MTP) auxiliary block.

    Fuses RMSNorm(h_t) with RMSNorm(embed(tok_{t+1})) to predict tok_{t+2} using the
    shared lm_head during training (+15-25% sample efficiency, zero inference overhead).
    """

    def __init__(self, config: OrreryConfig):
        super().__init__()
        self.h_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.e_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.proj = nn.Linear(2 * config.hidden_size, config.hidden_size, bias=False)
        self.ffn_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.ffn = SwiGLUFFN(config.hidden_size, config.intermediate_size // 2)
        self.out_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, h: torch.Tensor, next_embeds: torch.Tensor) -> torch.Tensor:
        x = self.proj(torch.cat([self.h_norm(h), self.e_norm(next_embeds)], dim=-1))
        x = x + self.ffn(self.ffn_norm(x))
        return self.out_norm(x)


def _chunked_per_token_ce_detached(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    target_ids: torch.Tensor,
    chunk_size: int = 1024,
    softcap: float = 0.0,
) -> torch.Tensor:
    """Compute detached `[B, T]` per-token CE chunkwise without materializing `[B, T, V]`."""
    bsz, seq_len, dim = hidden_states.shape
    flat_h = hidden_states.reshape(-1, dim)
    flat_y = target_ids.reshape(-1)
    n = flat_h.size(0)
    parts: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            logits = F.linear(flat_h[start:end], lm_head_weight).float()
            if softcap > 0.0:
                logits = softcap * torch.tanh(logits / softcap)
            parts.append(F.cross_entropy(logits, flat_y[start:end], ignore_index=-100, reduction="none"))
    return torch.cat(parts, dim=0).reshape(bsz, seq_len)


def _delta_aux_terms_from_chunk(
    y_c: torch.Tensor,
    alpha_logits_c: torch.Tensor,
    attn_c: torch.Tensor | None,
    valid_mask_c: torch.Tensor | None,
    ids_all: torch.Tensor | None,
    div_c: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute `(copy_sum, copy_cnt, mut_sum, mut_cnt)` for a chunk of `shift_labels`."""
    valid_tok = y_c != -100  # [B, C]
    y_safe = y_c.clamp(min=0)
    zero = y_c.new_zeros((), dtype=torch.float32)

    if attn_c is not None and valid_mask_c is not None and ids_all is not None:
        match_mask = (ids_all.unsqueeze(1) == y_safe.unsqueeze(-1)) & valid_mask_c  # [B, C, KV]
        has_match = match_mask.any(dim=-1) & valid_tok  # [B, C]
        if div_c is not None:
            copy_elig = has_match & (~div_c.bool())
        else:
            copy_elig = has_match
        copy_mass = (attn_c.float() * match_mask.to(torch.float32)).sum(dim=-1)
        copy_nll = -torch.log(copy_mass.clamp(min=1e-6)) * copy_elig.to(torch.float32)
        copy_sum = copy_nll.sum()
        copy_cnt = copy_elig.to(torch.float32).sum()
        mut_tgt = div_c.to(torch.float32) if div_c is not None else (~has_match).to(torch.float32)
    else:
        copy_sum = zero
        copy_cnt = zero
        mut_tgt = div_c.to(torch.float32) if div_c is not None else torch.zeros_like(y_c, dtype=torch.float32)

    mut_bce = F.binary_cross_entropy_with_logits(
        alpha_logits_c.squeeze(-1).float(),
        mut_tgt,
        reduction="none",
    ) * valid_tok.to(torch.float32)
    mut_sum = mut_bce.sum()
    mut_cnt = valid_tok.to(torch.float32).sum()
    return copy_sum, copy_cnt, mut_sum, mut_cnt


_DELTANET_DECAY_PARAM_SUFFIXES = (".mixer.A_log", ".mixer.dt_bias", ".mixer.alpha_proj.bias")


def _refuse_deltanet_decay_mismatch(loading_info: dict[str, Any], decay_mode: str | None) -> None:
    """Raise when a checkpoint's DeltaNet decay parameters do not match the layout the config built.

    OrreryConfig defaults ``deltanet_decay_mode`` to ``"mamba2"``, so a checkpoint written before that field existed
    (``alpha_proj.bias``, no ``A_log``/``dt_bias``) would otherwise load "successfully" as a different model: the
    saved ``alpha_proj.bias`` dropped as an unexpected key and ``A_log``/``dt_bias`` freshly initialised.
    """

    def hits(keys: Any) -> list[str]:
        return sorted(k for k in (keys or ()) if any(str(k).endswith(sfx) and ".mixer." in str(k) for sfx in _DELTANET_DECAY_PARAM_SUFFIXES))

    bad = hits(loading_info.get("missing_keys")) + hits(loading_info.get("unexpected_keys"))
    if bad:
        raise ValueError(
            f"Checkpoint DeltaNet decay parameters do not match config.deltanet_decay_mode={decay_mode!r} "
            f"(missing or unexpected: {bad[:4]}{' ...' if len(bad) > 4 else ''}). A checkpoint written before the "
            "field existed uses 'logsigmoid': set \"deltanet_decay_mode\": \"logsigmoid\" in its config.json, or pass "
            "allow_deltanet_decay_mismatch=True to load it knowingly with re-initialised decay parameters."
        )


def _check_logits_to_keep(logits_to_keep: int | torch.Tensor) -> None:
    # Keep full-sequence logits/loss when labels are present. Inference may
    # project the last N positions, or a one-dimensional LongTensor index.
    if isinstance(logits_to_keep, torch.Tensor):
        if logits_to_keep.ndim != 1 or logits_to_keep.dtype != torch.long:
            raise ValueError("logits_to_keep indices must be a one-dimensional LongTensor")
    elif type(logits_to_keep) is not int or logits_to_keep < 0:
        raise ValueError("logits_to_keep must be a nonnegative integer or LongTensor")


class OrreryForCausalLM(OrreryPreTrainedModel, GenerationMixin):
    config_class = OrreryConfig
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config: OrreryConfig):
        normalize_v3_config(config)
        normalize_delta_config(config)
        super().__init__(config)
        self.model = OrreryModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        # Training-only auxiliary z-loss coefficient on the LM-head logits (PaLM: coef * mean(logsumexp(logits)^2)).
        # A runtime knob set by the trainer, deliberately not an OrreryConfig field: it changes no inference math
        # and is never serialised into an exported config. 0.0 (default) disables it.
        self.z_loss_coef: float = 0.0
        self.mtp_heads = (
            nn.ModuleList([MultiTokenPredictionHead(config) for _ in range(config.mtp_steps)])
            if config.mtp_steps > 0
            else None
        )
        dc = _load_delta_core(config) if has_any_delta_pillar(config) else None
        v3c = _load_v3_core(config) if has_any_v3_pillar(config) else None
        if getattr(config, "use_span_delta", False) and v3c is not None:
            self.delta_head = v3c.SpanDeltaHead(
                config.hidden_size,
                delta_rank=config.delta_rank,
                rms_norm_eps=config.rms_norm_eps,
                suppress_context_repeats=bool(getattr(config, "delta_suppress_context_repeats", False)),
                span_max_len=int(getattr(config, "span_max_len", 64)),
            )
        elif getattr(config, "use_delta_head", False):
            self.delta_head = dc.DeltaOutputHead(
                config.hidden_size,
                delta_rank=config.delta_rank,
                rms_norm_eps=config.rms_norm_eps,
                suppress_context_repeats=bool(getattr(config, "delta_suppress_context_repeats", False)),
            )
        else:
            self.delta_head = None

        if getattr(config, "use_cplm_head", False):
            self.cplm_head: CPLMPointerHead | None = CPLMPointerHead(config)
        else:
            self.cplm_head = None

        if getattr(config, "use_line_critic", False) and v3c is not None:
            self.mental_compiler_head = v3c.LineExecutionCritic(
                config.hidden_size,
                hidden_dim=config.mental_compiler_hidden_dim,
                rms_norm_eps=config.rms_norm_eps,
                enable_fault_noop_heads=bool(getattr(config, "use_line_critic_fault_heads", False)),
            )
        elif getattr(config, "use_mental_compiler", False):
            self.mental_compiler_head = dc.MentalCompilerHead(
                config.hidden_size,
                hidden_dim=config.mental_compiler_hidden_dim,
                rms_norm_eps=config.rms_norm_eps,
            )
        else:
            self.mental_compiler_head = None
        self.post_init()
        if self.delta_head is not None:
            self.delta_head.reset_delta_parameters()
        if self.cplm_head is not None:
            self.cplm_head.reset_cplm_parameters()

    def set_rope_theta(self, theta: float) -> int:
        """Update ``config.rope_theta`` and every ``RotaryEmbedding`` submodule (clears cached cos/sin tables)."""
        val = float(theta)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"rope_theta must be finite and > 0, got {theta!r}")
        self.config.rope_theta = val
        updated = 0
        for mod in self.modules():
            if isinstance(mod, RotaryEmbedding):
                mod.set_theta(val)
                updated += 1
        return updated

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *model_args, **kwargs):
        active_routed_expert_only = kwargs.pop("active_routed_expert_only", None)
        if active_routed_expert_only is not None:
            return _load_model_with_unloaded_inactive_experts(
                cls, pretrained_model_name_or_path, active_routed_expert_only, *model_args, **kwargs
            )
        want_info = bool(kwargs.pop("output_loading_info", False))
        allow_decay_mismatch = bool(kwargs.pop("allow_deltanet_decay_mismatch", False))
        saved_lex_bufs: dict[str, torch.Tensor] | None = None
        if pretrained_model_name_or_path is not None and kwargs.get("state_dict") is None:
            _ckpt_dir_lex = Path(str(pretrained_model_name_or_path))
            _wants_novel_lex = False
            _cfg_passed = kwargs.get("config")
            _wants_skip_lex = False
            _wants_morph_lex = False
            if _cfg_passed is not None:
                _wants_novel_lex = bool(getattr(_cfg_passed, "cplm_use_novel_lexical_mem", False))
                _wants_skip_lex = bool(getattr(_cfg_passed, "cplm_use_skip_bigram", False))
                _wants_morph_lex = bool(getattr(_cfg_passed, "cplm_use_subword_morphology", False))
            elif _ckpt_dir_lex.is_dir():
                _max_cfg_bytes = 16 * 1024 * 1024
                _cfg_json_p = _ckpt_dir_lex / "config.json"
                if os.path.lexists(_cfg_json_p):
                    import json as _json_lex_cfg

                    _cfg_bytes = _read_confined_bounded_bytes(
                        _ckpt_dir_lex, "config.json", label="CPLM checkpoint config.json", max_bytes=_max_cfg_bytes
                    )
                    try:
                        _raw_cfg = _json_lex_cfg.loads(_cfg_bytes.decode("utf-8"))
                    except (UnicodeDecodeError, ValueError):
                        _raw_cfg = {}
                    if isinstance(_raw_cfg, dict):
                        _wants_novel_lex = bool(_raw_cfg.get("cplm_use_novel_lexical_mem", False))
                        _wants_skip_lex = bool(_raw_cfg.get("cplm_use_skip_bigram", False))
                        _wants_morph_lex = bool(_raw_cfg.get("cplm_use_subword_morphology", False))
            if (_wants_novel_lex or _wants_morph_lex) and _ckpt_dir_lex.is_dir():
                import json as _json_lex
                import struct as _struct_lex

                _max_idx_bytes_lex = 16 * 1024 * 1024
                _max_st_hdr_bytes_lex = 100 * 1024 * 1024
                _assert_no_symlink_or_reparse_chain(_ckpt_dir_lex, label="checkpoint directory")
                _lex_keys: tuple[str, ...] = (
                    "cplm_head.lex_uni_keys",
                    "cplm_head.lex_uni_ids",
                    "cplm_head.lex_uni_cnts",
                    "cplm_head.lex_bi_keys",
                    "cplm_head.lex_bi_ids",
                    "cplm_head.lex_bi_cnts",
                ) if _wants_novel_lex else ()
                if _wants_skip_lex:
                    _lex_keys = (
                        *_lex_keys,
                        "cplm_head.lex_skip_keys",
                        "cplm_head.lex_skip_ids",
                        "cplm_head.lex_skip_cnts",
                    )
                _morph_keys: tuple[str, ...] = (
                    "cplm_head.morph_stem_of_tok",
                    "cplm_head.morph_indptr",
                    "cplm_head.morph_members",
                ) if _wants_morph_lex else ()
                _dyn_keys = (*_lex_keys, *_morph_keys)
                _st_dtype_map = {
                    "BOOL": torch.bool,
                    "U8": torch.uint8,
                    "I8": torch.int8,
                    "I16": torch.int16,
                    "U16": torch.uint16,
                    "I32": torch.int32,
                    "I64": torch.int64,
                    "F16": torch.float16,
                    "BF16": torch.bfloat16,
                    "F32": torch.float32,
                    "F64": torch.float64,
                }

                def _read_st_header_from_fd(_fd: int, _fsize: int, _label_name: str) -> tuple[dict[str, Any], int, int]:
                    os.lseek(_fd, 0, os.SEEK_SET)
                    with os.fdopen(_fd, "rb", closefd=False) as _fh:
                        _hlen_b = _fh.read(8)
                        if len(_hlen_b) != 8:
                            raise ValueError(f"Truncated safetensors header in {_label_name}")
                        _hlen = int(_struct_lex.unpack("<Q", _hlen_b)[0])
                        if _hlen <= 0 or _hlen > _max_st_hdr_bytes_lex or 8 + _hlen > _fsize:
                            raise ValueError(f"Invalid safetensors header length {_hlen} in {_label_name}")
                        _hdr_raw = _fh.read(_hlen)
                        if len(_hdr_raw) != _hlen:
                            raise ValueError(f"Truncated safetensors JSON header in {_label_name}")
                        _hdr = _json_lex.loads(_hdr_raw.decode("utf-8"))
                    if not isinstance(_hdr, dict):
                        raise ValueError(f"Invalid safetensors header object in {_label_name}")
                    return _hdr, 8 + _hlen, _fsize

                _st_names = ["model.safetensors"]
                _idx_f = _ckpt_dir_lex / "model.safetensors.index.json"
                _wm: dict[str, str] | None = None
                if os.path.lexists(_idx_f):
                    _idx_bytes = _read_confined_bounded_bytes(
                        _ckpt_dir_lex,
                        "model.safetensors.index.json",
                        label="CPLM checkpoint index",
                        max_bytes=_max_idx_bytes_lex,
                    )
                    _idx_obj = _json_lex.loads(_idx_bytes.decode("utf-8"))
                    if not isinstance(_idx_obj, dict):
                        raise ValueError("Invalid CPLM checkpoint index JSON root: expected dict")
                    _wm_raw = _idx_obj.get("weight_map")
                    _wm = _wm_raw if isinstance(_wm_raw, dict) else {}
                    _rbase = os.path.realpath(str(_ckpt_dir_lex))
                    _rpfx = _rbase if _rbase.endswith(os.sep) else (_rbase + os.sep)
                    _rpfx_nc = os.path.normcase(_rpfx)
                    _st_names = []
                    for _sname in sorted(set(_wm.values())):
                        _rs = _validate_confined_checkpoint_shard(
                            _ckpt_dir_lex, _sname, label="CPLM indexed checkpoint shard", require_exists=False
                        )
                        if not _rs.startswith(_rpfx) or not os.path.normcase(_rs).startswith(_rpfx_nc) or os.path.normcase(os.path.dirname(_rs)) != os.path.normcase(_rbase):
                            raise ValueError(f"Shard {_sname!r} resolves outside checkpoint root {_rbase}")
                        _st_names.append(_sname)
                _has_var_lex = False
                _has_fused = False
                for _sf_name in _st_names:
                    try:
                        _sfd, _sreal, _sst = _open_confined_regular_fd(
                            _ckpt_dir_lex, _sf_name, label="CPLM checkpoint shard"
                        )
                    except FileNotFoundError:
                        continue
                    try:
                        _hdr, _, _ = _read_st_header_from_fd(_sfd, int(_sst.st_size), _sf_name)
                    finally:
                        os.close(_sfd)
                    if any(
                        isinstance(_k, str)
                        and (_k.endswith(".mixer.qkv_proj.weight") or _k.endswith(".ffn.gate_up_proj.weight"))
                        and ".delta_" not in _k
                        for _k in _hdr
                    ):
                        _has_fused = True
                        break
                    for _lk in _dyn_keys:
                        _meta = _hdr.get(_lk)
                        if isinstance(_meta, dict) and _meta.get("shape"):
                            _has_var_lex = True
                if _has_var_lex and not _has_fused:
                    # Zero-mmap full safetensors load via pinned confined descriptor (no TOCTOU between header and tensor reads).
                    _full_sd: dict[str, torch.Tensor] = {}
                    for _sf_name in _st_names:
                        _sfd, _sreal, _sst = _open_confined_regular_fd(
                            _ckpt_dir_lex, _sf_name, label="CPLM checkpoint shard"
                        )
                        try:
                            _hdr, _data_start, _fsize = _read_st_header_from_fd(_sfd, int(_sst.st_size), _sf_name)
                            with os.fdopen(_sfd, "rb", closefd=False) as _fh:
                                for _tk, _tmeta in _hdr.items():
                                    if _tk == "__metadata__":
                                        continue
                                    if _wm is not None and _wm.get(_tk) != _sf_name:
                                        continue
                                    _dt_name = str(_tmeta["dtype"])
                                    if _dt_name not in _st_dtype_map:
                                        raise ValueError(f"Unsupported safetensors dtype {_dt_name!r} for {_tk!r}")
                                    _dt = _st_dtype_map[_dt_name]
                                    _shape = tuple(int(d) for d in _tmeta["shape"])
                                    _begin, _end = int(_tmeta["data_offsets"][0]), int(_tmeta["data_offsets"][1])
                                    if _begin < 0 or _end < _begin or _data_start + _end > _fsize:
                                        raise ValueError(f"Out-of-bounds safetensors offsets for {_tk!r} in {_sf_name}")
                                    _nbytes = _end - _begin
                                    _expected_nb = math.prod(_shape) * int(torch.empty((), dtype=_dt).element_size())
                                    if _nbytes != _expected_nb:
                                        raise ValueError(f"Byte length mismatch for {_tk!r}: got {_nbytes}, expected {_expected_nb}")
                                    if _nbytes == 0:
                                        _full_sd[_tk] = torch.empty(_shape, dtype=_dt)
                                    else:
                                        _fh.seek(_data_start + _begin)
                                        _buf = bytearray(_nbytes)
                                        _got = _fh.readinto(_buf)
                                        if _got != _nbytes:
                                            raise ValueError(f"Short read for {_tk!r}: got {_got}/{_nbytes} bytes")
                                        _full_sd[_tk] = torch.frombuffer(_buf, dtype=_dt).reshape(_shape)
                            _sst_after = os.fstat(_sfd)
                            if (_sst_after.st_dev, _sst_after.st_ino, _sst_after.st_size) != (
                                _sst.st_dev, _sst.st_ino, _sst.st_size
                            ):
                                raise ValueError(f"CPLM checkpoint shard changed during read: {_sf_name!r}")
                        finally:
                            os.close(_sfd)
                    saved_lex_bufs = {k: _full_sd.pop(k) for k in _dyn_keys if k in _full_sd}
                    if _wants_novel_lex and not all(k in saved_lex_bufs for k in _lex_keys):
                        raise ValueError(f"Incomplete CPLM lexical memory buffers in checkpoint: found {sorted(saved_lex_bufs)}")
                    if _wants_morph_lex and not all(k in saved_lex_bufs for k in _morph_keys):
                        raise ValueError(f"Incomplete CPLM morphology CSR buffers in checkpoint: found {sorted(saved_lex_bufs)}")
                    _cfg_lex = kwargs.pop("config", None)
                    if _cfg_lex is None:
                        _cfg_kw = {k: kwargs[k] for k in ("local_files_only", "revision", "token", "cache_dir") if k in kwargs}
                        _cfg_lex = cls.config_class.from_pretrained(_ckpt_dir_lex, **_cfg_kw)
                    # Build on meta & assign=True to preserve stored checkpoint dtypes (e.g. BF16 under dtype="auto")
                    # without doubling host RAM during load.
                    with torch.device("meta"):
                        model = cls(_cfg_lex)
                    _incompat = model.load_state_dict(_full_sd, strict=False, assign=True)
                    _missing = set(_incompat.missing_keys) - set(saved_lex_bufs)
                    _unexpected = set(_incompat.unexpected_keys)
                    # Materialize non-persistent meta buffers (and tied lm_head) cleanly on CPU.
                    for _fqn, _mod in model.named_modules():
                        _np_set = getattr(_mod, "_non_persistent_buffers_set", set())
                        for _bname, _bt in list(_mod.named_buffers(recurse=False)):
                            if _bt is not None and _bt.is_meta:
                                _full_bn = f"{_fqn}.{_bname}" if _fqn else _bname
                                if _bname in _np_set:
                                    _mod.register_buffer(_bname, torch.zeros(_bt.shape, dtype=_bt.dtype), persistent=False)
                                    _missing.discard(_full_bn)
                                elif _bname == "exp_probs_b" and getattr(_cfg_lex, "use_aux_loss_free_router", False):
                                    _mod.register_buffer(_bname, torch.zeros(_bt.shape, dtype=torch.float32), persistent=True)
                    if getattr(_cfg_lex, "tie_word_embeddings", True):
                        model.tie_weights()
                        if "lm_head.weight" in _missing and "model.embed_tokens.weight" in _full_sd:
                            _missing.discard("lm_head.weight")
                    _c3_master_suffixes = (
                        ".domain_posterior_proj.weight",
                        ".domain_posterior_proj.bias",
                        ".router_domain_bias.weight",
                        ".router_logit_bias",
                        ".router_log_temp",
                        ".ordinary_adapter_v.weight",
                        ".ordinary_adapter_u.weight",
                    )
                    _fp32_master_keys = (
                        "cplm_head.support_tilt_proj.weight",
                        "cplm_head.support_tilt_proj.bias",
                        "cplm_head.novel_lex_gate_proj.weight",
                        "cplm_head.novel_lex_gate_proj.bias",
                        "cplm_head.morph_gate_proj.weight",
                        "cplm_head.morph_gate_proj.bias",
                        "cplm_head.raw_dirichlet_tau",
                        "cplm_head.raw_count_gamma",
                        "cplm_head.raw_skip_tau",
                        "cplm_head.raw_beta_skip",
                    )
                    _fp32_master_snap = {
                        _mk: _full_sd[_mk].detach().clone().to(dtype=torch.float32)
                        for _mk in _fp32_master_keys
                        if _mk in _full_sd and _full_sd[_mk].is_floating_point()
                    }
                    for _mk, _mv in _full_sd.items():
                        if _mk.endswith(_c3_master_suffixes) and _mv.is_floating_point():
                            _fp32_master_snap[_mk] = _mv.detach().clone().to(dtype=torch.float32)
                    _req_dtype = kwargs.get("dtype", kwargs.get("torch_dtype"))
                    if isinstance(_req_dtype, torch.dtype):
                        model = model.to(dtype=_req_dtype)
                    assert model.cplm_head is not None
                    if _wants_novel_lex:
                        assert model.cplm_head.use_novel_lexical_mem
                        model.cplm_head.set_lexical_memory(
                            uni_keys=saved_lex_bufs["cplm_head.lex_uni_keys"],
                            uni_ids=saved_lex_bufs["cplm_head.lex_uni_ids"],
                            uni_cnts=saved_lex_bufs["cplm_head.lex_uni_cnts"],
                            bi_keys=saved_lex_bufs["cplm_head.lex_bi_keys"],
                            bi_ids=saved_lex_bufs["cplm_head.lex_bi_ids"],
                            bi_cnts=saved_lex_bufs["cplm_head.lex_bi_cnts"],
                            skip_keys=saved_lex_bufs["cplm_head.lex_skip_keys"] if _wants_skip_lex else None,
                            skip_ids=saved_lex_bufs["cplm_head.lex_skip_ids"] if _wants_skip_lex else None,
                            skip_cnts=saved_lex_bufs["cplm_head.lex_skip_cnts"] if _wants_skip_lex else None,
                        )
                    if _wants_morph_lex:
                        assert model.cplm_head.use_subword_morphology
                        model.cplm_head.set_subword_morphology_csr(
                            stem_of_tok=saved_lex_bufs["cplm_head.morph_stem_of_tok"],
                            indptr=saved_lex_bufs["cplm_head.morph_indptr"],
                            members=saved_lex_bufs["cplm_head.morph_members"],
                        )
                    # Restore exact FP32 master control scalars and gates (zero BF16 round-trip truncation).
                    _ch = model.cplm_head
                    for _mod_name in ("support_tilt_proj", "novel_lex_gate_proj", "morph_gate_proj"):
                        _gm = getattr(_ch, _mod_name, None)
                        if _gm is not None:
                            _gm.float()
                            with torch.no_grad():
                                _wk = f"cplm_head.{_mod_name}.weight"
                                _bk = f"cplm_head.{_mod_name}.bias"
                                if _wk in _fp32_master_snap:
                                    _gm.weight.copy_(_fp32_master_snap[_wk].to(device=_gm.weight.device))
                                    _gm.weight._no_weight_decay = True
                                if _bk in _fp32_master_snap and _gm.bias is not None:
                                    _gm.bias.copy_(_fp32_master_snap[_bk].to(device=_gm.bias.device))
                                    _gm.bias._no_weight_decay = True
                    for _sname in ("raw_dirichlet_tau", "raw_count_gamma", "raw_skip_tau", "raw_beta_skip"):
                        _sp = getattr(_ch, _sname, None)
                        if _sp is not None:
                            _sk = f"cplm_head.{_sname}"
                            _src = _fp32_master_snap.get(_sk)
                            if _src is not None:
                                _sp.data = _src.to(device=_sp.device, dtype=torch.float32)
                            elif _sp.dtype != torch.float32:
                                _sp.data = _sp.data.to(dtype=torch.float32)
                            _sp._no_weight_decay = True
                    model.eval()
                    for _fqn, _mod in model.named_modules():
                        if isinstance(_mod, FlexOlmoMoEFFN):
                            _mod.reset_expert_load_stats_()
                            if _mod.hero_alpha is not None:
                                if _mod.hero_alpha.dtype != torch.float32:
                                    _mod.hero_alpha.data = _mod.hero_alpha.data.to(dtype=torch.float32)
                                _mod.hero_alpha._no_weight_decay = True
                            for _c3_mod_name in ("domain_posterior_proj", "router_domain_bias", "ordinary_adapter_v", "ordinary_adapter_u"):
                                _cm = getattr(_mod, _c3_mod_name, None)
                                if _cm is None:
                                    continue
                                _cm.float()
                                with torch.no_grad():
                                    _wk = f"{_fqn}.{_c3_mod_name}.weight"
                                    _bk = f"{_fqn}.{_c3_mod_name}.bias"
                                    if _wk in _fp32_master_snap:
                                        _cm.weight.copy_(_fp32_master_snap[_wk].to(device=_cm.weight.device))
                                    if _bk in _fp32_master_snap and _cm.bias is not None:
                                        _cm.bias.copy_(_fp32_master_snap[_bk].to(device=_cm.bias.device))
                                if _c3_mod_name == "domain_posterior_proj":
                                    _cm.requires_grad_(False)
                                elif _c3_mod_name == "router_domain_bias":
                                    _cm.weight._no_weight_decay = True
                            for _c3_pname in ("router_logit_bias", "router_log_temp"):
                                _cp = getattr(_mod, _c3_pname, None)
                                if _cp is None:
                                    continue
                                _ck = f"{_fqn}.{_c3_pname}"
                                _csrc = _fp32_master_snap.get(_ck)
                                if _csrc is not None:
                                    _cp.data = _csrc.to(device=_cp.device, dtype=torch.float32)
                                elif _cp.dtype != torch.float32:
                                    _cp.data = _cp.data.to(dtype=torch.float32)
                                _cp._no_weight_decay = True
                    loading_info = {
                        "missing_keys": sorted(_missing),
                        "unexpected_keys": sorted(_unexpected),
                        "mismatched_keys": [],
                        "error_msgs": [],
                    }
                    if not allow_decay_mismatch:
                        _refuse_deltanet_decay_mismatch(loading_info, getattr(model.config, "deltanet_decay_mode", None))
                    return (model, loading_info) if want_info else model
        model, loading_info = super().from_pretrained(
            pretrained_model_name_or_path, *model_args, output_loading_info=True, **kwargs
        )
        if not allow_decay_mismatch:
            _refuse_deltanet_decay_mismatch(loading_info, getattr(model.config, "deltanet_decay_mode", None))
        # Preserve exact FP32 master precision for C3 params across `from_pretrained(..., dtype=bfloat16)`.
        _req_dtype_c3 = kwargs.get("dtype", kwargs.get("torch_dtype"))
        _has_c3_cfg = bool(
            getattr(model.config, "moe_use_domain_posterior_router", False)
            or int(getattr(model.config, "moe_ordinary_shared_adapter_rank", 0) or 0) > 0
        )
        if _has_c3_cfg and isinstance(_req_dtype_c3, torch.dtype) and _req_dtype_c3 != torch.float32:
            _c3_snap: dict[str, torch.Tensor] = {}
            _c3_dir = Path(str(pretrained_model_name_or_path)) if pretrained_model_name_or_path is not None else None
            if _c3_dir is not None and _c3_dir.is_dir():
                import json as _json_c3
                import struct as _struct_c3

                _assert_no_symlink_or_reparse_chain(_c3_dir, label="checkpoint dir")
                _rbase = os.path.normcase(os.path.realpath(str(_c3_dir)))
                _rpfx = _rbase if _rbase.endswith(os.sep) else _rbase + os.sep
                _c3_suffixes = (
                    ".domain_posterior_proj.weight",
                    ".domain_posterior_proj.bias",
                    ".router_domain_bias.weight",
                    ".router_logit_bias",
                    ".router_log_temp",
                    ".ordinary_adapter_v.weight",
                    ".ordinary_adapter_u.weight",
                )
                _c3_dmap = {
                    "F16": torch.float16,
                    "BF16": torch.bfloat16,
                    "F32": torch.float32,
                    "F64": torch.float64,
                }
                _c3_files = [_c3_dir / "model.safetensors"]
                _c3_idx = _c3_dir / "model.safetensors.index.json"
                _c3_wm: dict[str, str] | None = None
                _assert_no_symlink_or_reparse_chain(_c3_idx, label="model.safetensors.index.json")
                if os.path.lexists(str(_c3_idx)):
                    _idx_obj = _read_json_file_bounded(
                        _c3_idx,
                        max_bytes=_MAX_MANIFEST_BYTES,
                        allowed_root=_c3_dir,
                        label="model.safetensors.index.json",
                    )
                    _c3_wm = (_idx_obj.get("weight_map") if isinstance(_idx_obj, dict) else None) or {}
                    _c3_files = []
                    for _sn in sorted(set(_c3_wm.values())):
                        if (
                            not isinstance(_sn, str)
                            or not _sn
                            or "\x00" in _sn
                            or "/" in _sn
                            or "\\" in _sn
                            or ":" in _sn
                            or _sn in (".", "..")
                        ):
                            raise ValueError(f"Rejected unsafe shard path in weight_map: {_sn!r}")
                        _cand_sf = _c3_dir / _sn
                        _assert_no_symlink_or_reparse_chain(_cand_sf, label="checkpoint shard")
                        _rs = os.path.normcase(os.path.realpath(str(_cand_sf)))
                        if not _rs.startswith(_rpfx) or os.path.dirname(_rs) != _rbase:
                            raise ValueError(f"Shard {_sn!r} resolves outside checkpoint root {_rbase}")
                        _c3_files.append(Path(_rs))
                for _sf in _c3_files:
                    _assert_no_symlink_or_reparse_chain(_sf, label="checkpoint shard")
                    _sf_real = os.path.normcase(os.path.realpath(str(_sf)))
                    if not _sf_real.startswith(_rpfx):
                        raise ValueError(f"Checkpoint shard escapes checkpoint root {_rbase}: {_sf}")
                    if not os.path.isfile(_sf_real):
                        continue
                    with open(_sf_real, "rb") as _fh:
                        _fsize = int(os.fstat(_fh.fileno()).st_size)
                        _hb = _fh.read(8)
                        if len(_hb) != 8:
                            continue
                        _hl = int(_struct_c3.unpack("<Q", _hb)[0])
                        if _hl <= 0 or _hl > 100 * 1024 * 1024 or 8 + _hl > _fsize:
                            continue
                        _hdr = _json_c3.loads(_fh.read(_hl).decode("utf-8"))
                        _dstart = 8 + _hl
                        for _tk, _tm in _hdr.items():
                            if _tk == "__metadata__" or not _tk.endswith(_c3_suffixes):
                                continue
                            if _c3_wm is not None and _c3_wm.get(_tk) != _sf.name:
                                continue
                            _dt = _c3_dmap.get(str(_tm.get("dtype")))
                            if _dt is None:
                                continue
                            _raw_shape = _tm.get("shape")
                            if not isinstance(_raw_shape, list) or not all(
                                isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in _raw_shape
                            ):
                                continue
                            _shape = tuple(_raw_shape)
                            _b0, _b1 = int(_tm["data_offsets"][0]), int(_tm["data_offsets"][1])
                            if _b0 < 0 or _b1 < _b0 or _dstart + _b1 > _fsize:
                                continue
                            _nb = _b1 - _b0
                            if _nb != math.prod(_shape) * int(torch.empty((), dtype=_dt).element_size()):
                                continue
                            if _nb == 0:
                                continue
                            _fh.seek(_dstart + _b0)
                            _buf = bytearray(_nb)
                            if _fh.readinto(_buf) == _nb:
                                _c3_snap[_tk] = torch.frombuffer(_buf, dtype=_dt).reshape(_shape).clone().to(dtype=torch.float32)
            for _fqn, _mod in model.named_modules():
                if not isinstance(_mod, FlexOlmoMoEFFN):
                    continue
                for _c3_mod_name in ("domain_posterior_proj", "router_domain_bias", "ordinary_adapter_v", "ordinary_adapter_u"):
                    _cm = getattr(_mod, _c3_mod_name, None)
                    if _cm is None:
                        continue
                    _cm.float()
                    with torch.no_grad():
                        _wk = f"{_fqn}.{_c3_mod_name}.weight"
                        _bk = f"{_fqn}.{_c3_mod_name}.bias"
                        if _wk in _c3_snap:
                            _cm.weight.copy_(_c3_snap[_wk].to(device=_cm.weight.device))
                        if _bk in _c3_snap and _cm.bias is not None:
                            _cm.bias.copy_(_c3_snap[_bk].to(device=_cm.bias.device))
                    if _c3_mod_name == "domain_posterior_proj":
                        _cm.requires_grad_(False)
                    elif _c3_mod_name == "router_domain_bias":
                        _cm.weight._no_weight_decay = True
                for _c3_pname in ("router_logit_bias", "router_log_temp"):
                    _cp = getattr(_mod, _c3_pname, None)
                    if _cp is None:
                        continue
                    _ck = f"{_fqn}.{_c3_pname}"
                    _csrc = _c3_snap.get(_ck)
                    if _csrc is not None:
                        _cp.data = _csrc.to(device=_cp.device, dtype=torch.float32)
                    elif _cp.dtype != torch.float32:
                        _cp.data = _cp.data.to(dtype=torch.float32)
                    _cp._no_weight_decay = True
        if _has_c3_cfg:
            # transformers from_pretrained() can replace meta leaves with requires_grad=True on FP32 loads too.
            for _mod in model.modules():
                if isinstance(_mod, FlexOlmoMoEFFN) and _mod.domain_posterior_proj is not None:
                    _mod.domain_posterior_proj.requires_grad_(False)
        inner = getattr(model, "model", model)
        pkm = getattr(inner, "pkm", None)
        if pkm is not None:
            if getattr(model.config, "pkm_device", "cpu") == "cpu":
                pkm.place_table_on_cpu()
            if pretrained_model_name_or_path is not None:
                ckpt_dir = Path(str(pretrained_model_name_or_path))
                vault_path = ckpt_dir / "episodic_vault.pt"
                if vault_path.is_file():
                    ckpt_sha = _dir_weights_sha256(ckpt_dir)
                    pkm.episodic_vault.load_state_dict(
                        torch.load(vault_path, map_location="cpu", weights_only=True),
                        expected_checkpoint_sha256=ckpt_sha,
                    )
        return (model, loading_info) if want_info else model

    def write_verified_episode(
        self,
        hidden_key: torch.Tensor,
        value_vec: torch.Tensor,
        receipt_sha256: str,
        **kwargs,
    ) -> dict[str, Any]:
        return self.model.write_verified_episode(hidden_key, value_vec, receipt_sha256, **kwargs)

    def query_episodic_vault(self, hidden_key: torch.Tensor, top_k: int = 3) -> list[dict[str, Any]]:
        return self.model.query_episodic_vault(hidden_key, top_k=top_k)

    def generate_mtp(
        self,
        input_ids: torch.LongTensor,
        *,
        max_new_tokens: int,
        eos_token_id: int | list[int] | tuple[int, ...] | set[int] | None = None,
        return_stats: bool = False,
    ):
        """Lossless greedy MTP speculative decode delegating to `orrery.v3_core.generate_mtp_speculative`."""
        generate_mtp_speculative = _load_v3_core().generate_mtp_speculative

        return generate_mtp_speculative(
            self,
            input_ids,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
            return_stats=return_stats,
        )

    def generate_with_mental_compiler(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        *,
        k: int = 4,
        **kwargs,
    ):
        dc = _load_delta_core(self.config)
        return dc.generate_with_mental_compiler_lookahead(
            self,
            input_ids=input_ids,
            attention_mask=attention_mask,
            k=k,
            **kwargs,
        )

    def generate_v3(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        *,
        k: int = 4,
        **kwargs,
    ):
        v3c = _load_v3_core(self.config)
        return v3c.generate_v3_tree_search(
            self,
            input_ids=input_ids,
            attention_mask=attention_mask,
            k=k,
            **kwargs,
        )

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.embed_tokens

    def set_input_embeddings(self, value: nn.Embedding):
        self.model.embed_tokens = value

    def get_output_embeddings(self) -> nn.Linear:
        return self.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Linear):
        self.lm_head = new_embeddings

    def replace_token_embeddings(
        self,
        input_embeddings: nn.Embedding | None = None,
        output_embeddings: nn.Linear | None = None,
        *,
        retie: bool = True,
    ) -> tuple[nn.Embedding, nn.Linear]:
        """Replace input and/or output token embedding layers and optionally re-tie weights."""
        if input_embeddings is not None:
            if not isinstance(input_embeddings, nn.Embedding):
                raise TypeError(
                    f"Expected nn.Embedding for input_embeddings, got {type(input_embeddings).__name__}"
                )
            self.set_input_embeddings(input_embeddings)
        if output_embeddings is not None:
            if not isinstance(output_embeddings, nn.Linear):
                raise TypeError(
                    f"Expected nn.Linear for output_embeddings, got {type(output_embeddings).__name__}"
                )
            self.set_output_embeddings(output_embeddings)
        if retie and getattr(self.config, "tie_word_embeddings", True):
            self.tie_weights()
        return self.get_input_embeddings(), self.get_output_embeddings()

    def resize_token_embeddings(
        self,
        new_num_tokens: int | None = None,
        pad_to_multiple_of: int | None = None,
        mean_resizing: bool = True,
    ) -> nn.Embedding:
        """Resize token embeddings and commit updated layers via ``replace_token_embeddings``."""
        model_embeds = super().resize_token_embeddings(
            new_num_tokens=new_num_tokens,
            pad_to_multiple_of=pad_to_multiple_of,
            mean_resizing=mean_resizing,
        )
        if new_num_tokens is None and pad_to_multiple_of is None:
            return model_embeds
        in_emb, _out_emb = self.replace_token_embeddings(
            input_embeddings=model_embeds,
            output_embeddings=self.get_output_embeddings(),
            retie=True,
        )
        return in_emb

    def freeze_for_expert(
        self,
        expert_idx: int,
        train_router: bool = False,
        offload_inactive_experts: bool = True,
        force_active: bool = False,
    ):
        """FlexOlmo / Branch-Train-Mix helper: freeze everything except expert `expert_idx`.

        When `offload_inactive_experts=True` (default), parks all sibling experts `j != expert_idx`
        in host CPU RAM and routes only `experts[expert_idx]` on GPU so 1B/3B/9B/12B expert branching
        fits inside a single 16 GB consumer GPU with zero WDDM VRAM spill and zero compile graph breaks.
        When `force_active=True` (requires `train_router=False` and `offload_inactive_experts=True`),
        applies a fixed `1 / top_k` branch weight to every token so newly appended experts never suffer
        zero-gradient starvation behind already-trained router rows.
        """
        if self.config.num_experts <= 1:
            raise ValueError("freeze_for_expert requires config.num_experts > 1")
        if not (0 <= expert_idx < self.config.num_experts):
            raise ValueError(f"expert_idx={expert_idx} out of range [0, {self.config.num_experts})")
        if force_active and (train_router or not offload_inactive_experts):
            raise ValueError(
                "force_active=True requires train_router=False and offload_inactive_experts=True"
            )
        has_unloaded = any(
            isinstance(m, FlexOlmoMoEFFN) and getattr(m, "_unloaded_inactive_experts", False)
            for m in self.modules()
        )
        if has_unloaded and (train_router or not offload_inactive_experts or not force_active):
            raise ValueError(
                "Inactive experts are unloaded (meta device); freeze_for_expert requires "
                "train_router=False, offload_inactive_experts=True, and force_active=True."
            )
        for p in self.parameters():
            p.requires_grad = False
        for m in self.modules():
            if isinstance(m, FlexOlmoMoEFFN) and m.num_experts > 1:
                for p in m.experts[expert_idx].parameters():
                    p.requires_grad = True
                if train_router:
                    for p in m.router.parameters():
                        p.requires_grad = True
                    if m.hero_alpha is not None:
                        m.hero_alpha.requires_grad = True
                if offload_inactive_experts:
                    m._active_branch_expert = expert_idx
                    m._force_active_branch_weight = (1.0 / m.top_k) if force_active else None
                    for j, exp in enumerate(m.experts):
                        if j != expert_idx:
                            first_p = next(exp.parameters(), None)
                            if first_p is not None and first_p.device.type not in ("cpu", "meta"):
                                exp.to("cpu")
                else:
                    m._active_branch_expert = None
                    m._force_active_branch_weight = None

    def freeze_for_trunk_layers(self, layer_indices: Sequence[int]) -> dict[str, Any]:
        """Freeze all parameters except the specified ``model.trunk[i]`` blocks (for zero-init depth-upcycle warmup).

        Allows warming up newly interleaved zero-output layers on 16 GB consumer GPUs without allocating
        gradients or optimizer states for the frozen base layers and without disturbing pretrained weights.
        """
        num_trunk = len(self.model.trunk)
        if not layer_indices:
            raise ValueError("layer_indices must be non-empty")
        cleaned: list[int] = []
        for idx in layer_indices:
            if isinstance(idx, bool) or not isinstance(idx, int):
                raise ValueError(f"Trunk layer index must be an int, got {idx!r}")
            if not (0 <= idx < num_trunk):
                raise ValueError(f"Trunk layer index {idx} out of range [0, {num_trunk})")
            if idx not in cleaned:
                cleaned.append(idx)
        cleaned.sort()
        for p in self.parameters():
            p.requires_grad = False
        for m in self.modules():
            if isinstance(m, FlexOlmoMoEFFN) and m.num_experts > 1:
                m._active_branch_expert = None
                m._force_active_branch_weight = None
        for idx in cleaned:
            for p in self.model.trunk[idx].parameters():
                p.requires_grad = True
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen = sum(p.numel() for p in self.parameters() if not p.requires_grad)
        return {"layers": cleaned, "trainable": trainable, "frozen": frozen}

    def enable_aux_loss_free_router(
        self,
        *,
        speed: float | None = None,
        router_aux_loss_coef: float | None = None,
        mode: str | None = None,
    ) -> int:
        """Enable DeepSeek-V3 / GLM-4.5 aux-loss-free routing on every MoE block and update config."""
        if speed is not None:
            val = float(speed)
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"router_bias_update_speed must be finite and >= 0, got {speed!r}")
            self.config.router_bias_update_speed = val
        if router_aux_loss_coef is not None:
            coef = float(router_aux_loss_coef)
            if not math.isfinite(coef) or coef < 0.0:
                raise ValueError(f"router_aux_loss_coef must be finite and >= 0, got {router_aux_loss_coef!r}")
            self.config.router_aux_loss_coef = coef
        if mode is not None:
            if not isinstance(mode, str) or mode not in ROUTER_BIAS_MODES:
                raise ValueError(f"router_bias_mode must be one of {ROUTER_BIAS_MODES}, got {mode!r}")
            self.config.router_bias_mode = mode
            if hasattr(self, "model") and getattr(self.model, "config", None) is not None:
                self.model.config.router_bias_mode = mode
        eff_mode = str(getattr(self.config, "router_bias_mode", "sign"))
        if eff_mode not in ROUTER_BIAS_MODES:
            raise ValueError(f"router_bias_mode must be one of {ROUTER_BIAS_MODES}, got {eff_mode!r}")
        self.config.use_aux_loss_free_router = True
        enabled = 0
        for m in self.modules():
            if isinstance(m, FlexOlmoMoEFFN) and m.num_experts > 1:
                if router_aux_loss_coef is not None:
                    m.router_aux_loss_coef = float(router_aux_loss_coef)
                m.enable_aux_loss_free_router(
                    speed=self.config.router_bias_update_speed,
                    mode=eff_mode,
                )
                enabled += 1
        return enabled

    def enable_hero_router(self) -> int:
        """Enable HERO-MoE zero-init cross-layer router fusion on every MoE block and update config."""
        if int(getattr(self.config, "num_experts", 1) or 1) <= 1:
            raise ValueError("use_hero_router=True requires num_experts > 1")
        self.config.use_hero_router = True
        if hasattr(self, "model") and getattr(self.model, "config", None) is not None:
            self.model.config.use_hero_router = True
        enabled = 0
        for m in self.modules():
            if isinstance(m, FlexOlmoMoEFFN) and m.num_experts > 1:
                m.enable_hero_router()
                enabled += 1
        return enabled

    def enable_cplm_head(
        self,
        *,
        cplm_dim: int | None = None,
        use_induction: bool | None = None,
        use_pmi_prior: bool | None = None,
        use_uncertainty_gate: bool | None = None,
        use_support_tilt: bool | None = None,
        use_novel_lexical_mem: bool | None = None,
        use_dirichlet_backoff: bool | None = None,
        use_mkn_backoff: bool | None = None,
        use_skip_bigram: bool | None = None,
        use_rich_lex_gate: bool | None = None,
        use_subword_morphology: bool | None = None,
        lexical_top_k: int | None = None,
        query_tile_size: int | None = None,
    ) -> CPLMPointerHead:
        """Attach or upgrade an opt-in ``CPLMPointerHead`` in-place (for post-merge calibration or ``--resume``)."""
        if self.delta_head is not None:
            raise ValueError("use_cplm_head=True cannot be combined with a delta/span output head")
        if cplm_dim is not None:
            self.config.cplm_dim = int(cplm_dim)
        if use_induction is not None:
            self.config.cplm_use_induction = bool(use_induction)
        if use_pmi_prior is not None:
            self.config.cplm_use_pmi_prior = bool(use_pmi_prior)
        if use_uncertainty_gate is not None:
            self.config.cplm_use_uncertainty_gate = bool(use_uncertainty_gate)
        if use_support_tilt is not None:
            self.config.cplm_use_support_tilt = bool(use_support_tilt)
        if use_novel_lexical_mem is not None:
            self.config.cplm_use_novel_lexical_mem = bool(use_novel_lexical_mem)
        if use_dirichlet_backoff is not None:
            self.config.cplm_use_dirichlet_backoff = bool(use_dirichlet_backoff)
        if use_mkn_backoff is not None:
            self.config.cplm_use_mkn_backoff = bool(use_mkn_backoff)
        if use_skip_bigram is not None:
            self.config.cplm_use_skip_bigram = bool(use_skip_bigram)
        if use_rich_lex_gate is not None:
            self.config.cplm_use_rich_lex_gate = bool(use_rich_lex_gate)
        if use_subword_morphology is not None:
            self.config.cplm_use_subword_morphology = bool(use_subword_morphology)
        if lexical_top_k is not None:
            self.config.cplm_lexical_top_k = int(lexical_top_k)
        if query_tile_size is not None:
            self.config.cplm_query_tile_size = int(query_tile_size)
        self.config.use_cplm_head = True
        if hasattr(self, "model") and getattr(self.model, "config", None) is not None:
            for attr in (
                "use_cplm_head",
                "cplm_dim",
                "cplm_use_induction",
                "cplm_use_pmi_prior",
                "cplm_use_uncertainty_gate",
                "cplm_use_support_tilt",
                "cplm_use_novel_lexical_mem",
                "cplm_use_dirichlet_backoff",
                "cplm_use_mkn_backoff",
                "cplm_use_skip_bigram",
                "cplm_use_rich_lex_gate",
                "cplm_use_subword_morphology",
                "cplm_lexical_top_k",
                "cplm_query_tile_size",
            ):
                setattr(self.model.config, attr, getattr(self.config, attr))
        validate_core_v2_config(self.config)
        dev = self.lm_head.weight.device
        if self.cplm_head is None:
            self.cplm_head = CPLMPointerHead(self.config)
            if dev.type != "meta":
                self.cplm_head = self.cplm_head.to(device=dev)
        else:
            self.cplm_head.query_tile_size = int(self.config.cplm_query_tile_size)
            needs_rebuild = (
                self.cplm_head.copy_dim != int(self.config.cplm_dim)
                or self.cplm_head.use_induction != bool(self.config.cplm_use_induction)
                or self.cplm_head.use_pmi_prior != bool(self.config.cplm_use_pmi_prior)
                or self.cplm_head.use_uncertainty_gate != bool(self.config.cplm_use_uncertainty_gate)
                or self.cplm_head.use_support_tilt != bool(self.config.cplm_use_support_tilt)
                or self.cplm_head.use_novel_lexical_mem != bool(self.config.cplm_use_novel_lexical_mem)
                or self.cplm_head.use_dirichlet_backoff != bool(getattr(self.config, "cplm_use_dirichlet_backoff", False))
                or self.cplm_head.use_mkn_backoff != bool(getattr(self.config, "cplm_use_mkn_backoff", False))
                or self.cplm_head.use_skip_bigram != bool(getattr(self.config, "cplm_use_skip_bigram", False))
                or self.cplm_head.use_rich_lex_gate != bool(getattr(self.config, "cplm_use_rich_lex_gate", False))
                or self.cplm_head.use_subword_morphology != bool(getattr(self.config, "cplm_use_subword_morphology", False))
                or self.cplm_head.lexical_top_k != int(getattr(self.config, "cplm_lexical_top_k", 32))
            )
            if needs_rebuild:
                old_head = self.cplm_head
                gate_mode_changed = old_head.use_uncertainty_gate != bool(self.config.cplm_use_uncertainty_gate)
                target_dtype = old_head.q_sym_proj.weight.dtype
                new_head = CPLMPointerHead(self.config)
                if dev.type != "meta":
                    new_head = new_head.to(device=dev, dtype=target_dtype)
                    # Promote small master control gates & scalars to FP32 BEFORE copying old_sd so zero BF16 truncation occurs.
                    for _mod_name in ("support_tilt_proj", "novel_lex_gate_proj", "morph_gate_proj"):
                        _gm = getattr(new_head, _mod_name, None)
                        if _gm is not None:
                            _gm.float()
                            _gm.weight._no_weight_decay = True
                            if _gm.bias is not None:
                                _gm.bias._no_weight_decay = True
                    for _sname in ("raw_dirichlet_tau", "raw_count_gamma", "raw_skip_tau", "raw_beta_skip"):
                        _sp = getattr(new_head, _sname, None)
                        if _sp is not None:
                            setattr(new_head, _sname, nn.Parameter(_sp.detach().to(device=dev, dtype=torch.float32)))
                            getattr(new_head, _sname)._no_weight_decay = True
                    with torch.no_grad():
                        old_sd = old_head.state_dict()
                        new_sd = new_head.state_dict()
                        for k_name, old_t in old_sd.items():
                            if gate_mode_changed and k_name in ("copy_sym_bias", "copy_ind_bias"):
                                continue
                            if k_name in new_sd and new_sd[k_name].shape == old_t.shape:
                                new_sd[k_name].copy_(old_t.to(device=new_sd[k_name].device, dtype=new_sd[k_name].dtype))
                    # Preserve populated variable-length lexical memory buffers across rebuilds (e.g. enabling support tilt).
                    if (
                        old_head.use_novel_lexical_mem
                        and new_head.use_novel_lexical_mem
                        and old_head.lexical_top_k == new_head.lexical_top_k
                    ):
                        keep_skip = old_head.use_skip_bigram and new_head.use_skip_bigram
                        new_head.set_lexical_memory(
                            uni_keys=old_head.lex_uni_keys,
                            uni_ids=old_head.lex_uni_ids,
                            uni_cnts=old_head.lex_uni_cnts,
                            bi_keys=old_head.lex_bi_keys,
                            bi_ids=old_head.lex_bi_ids,
                            bi_cnts=old_head.lex_bi_cnts,
                            skip_keys=old_head.lex_skip_keys if keep_skip else None,
                            skip_ids=old_head.lex_skip_ids if keep_skip else None,
                            skip_cnts=old_head.lex_skip_cnts if keep_skip else None,
                        )
                    if old_head.use_subword_morphology and new_head.use_subword_morphology and int(old_head.morph_indptr.numel()) > 1:
                        new_head.set_subword_morphology_csr(
                            old_head.morph_stem_of_tok,
                            old_head.morph_indptr,
                            old_head.morph_members,
                        )
                self.cplm_head = new_head
        return self.cplm_head

    def set_moe_dispatch_mode(self, mode: str) -> int:
        """Set runtime MoE routed-expert dispatch mode ('segmented' or 'padded_zero_sync') on all MoE blocks."""
        if mode not in ("segmented", "padded_zero_sync"):
            raise ValueError(f"moe_dispatch_mode must be 'segmented' or 'padded_zero_sync', got {mode!r}")
        count = 0
        for m in self.modules():
            if isinstance(m, FlexOlmoMoEFFN) and m.num_experts > 1:
                m.set_moe_dispatch_mode(mode)
                count += 1
        return count

    @torch.no_grad()
    def reset_aux_loss_free_router_accumulators(self, *, reset_integral: bool = False) -> None:
        """Discard accumulated microbatch expert load stats (e.g. on skipped or diagnostic steps)."""
        for m in self.modules():
            if isinstance(m, FlexOlmoMoEFFN) and m.num_experts > 1:
                m.reset_expert_load_stats_(reset_integral=reset_integral)

    @torch.no_grad()
    def apply_post_optimizer_moe_router_maintenance(
        self, *, frozen_prefixes: dict[int, int] | None = None, _sync_mode: str = "diag"
    ) -> dict[str, Any]:
        """Post-optimizer aux-loss-free router bias update delegating to ``FlexOlmoMoEFFN.update_router_bias_``.

        Updates each owned ``FlexOlmoMoEFFN`` module whose aux-loss-free bias controller is enabled
        once per accepted optimizer step (DDP-safe single ``all_reduce`` when distributed), resets
        accumulated expert load at the same boundary, and returns aggregate finite diagnostics
        ``{"updated_layers": int, "min_bias": float | None, "max_bias": float | None}``.
        """
        mods = [
            m
            for m in self.modules()
            if isinstance(m, FlexOlmoMoEFFN)
            and m.num_experts > 1
            and m.exp_probs_b is not None
            and (m.router.weight.requires_grad or (m.hero_alpha is not None and m.hero_alpha.requires_grad))
        ]
        if not mods:
            self.reset_aux_loss_free_router_accumulators()
            return {"updated_layers": 0, "min_bias": None, "max_bias": None}
        ddp_sync = (
            torch.distributed.is_available()
            and torch.distributed.is_initialized()
            and torch.distributed.get_world_size() > 1
        )
        for m in mods:
            assert m.exp_probs_b is not None
            if m.exp_probs_b.dtype != torch.float32:
                m.exp_probs_b.data = m.exp_probs_b.data.to(dtype=torch.float32)
            mode = str(m.router_bias_mode)
            if mode not in ROUTER_BIAS_MODES:
                raise ValueError(f"router_bias_mode must be one of {ROUTER_BIAS_MODES}, got {mode!r}")

        packed_all: torch.Tensor | None = None
        if ddp_sync:
            # Preserve exact single all_reduce across all active MoE layers (matching legacy DDP ordering).
            reduce_dev = mods[0]._expert_load_sum.device
            max_e = max(int(m.num_experts) for m in mods)
            rows_ddp: list[torch.Tensor] = []
            for m in mods:
                e_m = int(m.num_experts)
                ls = m._expert_load_sum.to(device=reduce_dev, dtype=torch.float32)
                if e_m < max_e:
                    ls = F.pad(ls, (0, max_e - e_m))
                lt = m._expert_load_tokens.to(device=reduce_dev, dtype=torch.float32).reshape(1)
                rows_ddp.append(torch.cat([ls, lt], dim=0))
            packed_all = torch.stack(rows_ddp, dim=0)
            torch.distributed.all_reduce(packed_all, op=torch.distributed.ReduceOp.SUM)

        summary_rows: list[torch.Tensor] = []
        for idx, m in enumerate(mods):
            assert m.exp_probs_b is not None
            dev = m.exp_probs_b.device
            start = (frozen_prefixes or {}).get(id(m.router.weight), 0)
            saved_bias = m.exp_probs_b[:start].clone() if start > 0 else None
            saved_integ = (
                m._expert_load_integral[:start].clone()
                if start > 0 and m._expert_load_integral.shape[0] >= start
                else None
            )
            if packed_all is not None:
                e_m = int(m.num_experts)
                row = packed_all[idx].to(device=dev, dtype=torch.float32)
                layer_summary = m.update_router_bias_(load_sum=row[:e_m], load_tokens=row[-1], sync_host=False)
            else:
                layer_summary = m.update_router_bias_(sync_host=False)
            if saved_bias is not None:
                m.exp_probs_b[:start].copy_(saved_bias)
                if saved_integ is not None:
                    m._expert_load_integral[:start].copy_(saved_integ)
            if isinstance(layer_summary, torch.Tensor):
                # Recompute min/max on-device if a frozen prefix was restored (still zero .item() syncs).
                if saved_bias is not None:
                    layer_summary = torch.stack(
                        [
                            layer_summary[0],
                            m.exp_probs_b.detach().min(),
                            m.exp_probs_b.detach().max(),
                        ]
                    )
                summary_rows.append(layer_summary.to(device=mods[0].exp_probs_b.device, dtype=torch.float32))
            else:
                summary_rows.append(
                    torch.tensor(
                        [1.0 if layer_summary else 0.0, float("nan"), float("nan")],
                        device=mods[0].exp_probs_b.device,
                        dtype=torch.float32,
                    )
                )

        # Single batched device-to-host transfer across all owned FlexOlmoMoEFFN layers.
        updated_layers = 0
        min_bias: float | None = None
        max_bias: float | None = None
        if summary_rows and _sync_mode == "diag":
            batch_vals = torch.stack(summary_rows, dim=0).detach().cpu().tolist()
            for upd_f, b_min, b_max in batch_vals:
                if upd_f > 0.5:
                    updated_layers += 1
                    if math.isfinite(b_min):
                        min_bias = b_min if min_bias is None else min(min_bias, b_min)
                    if math.isfinite(b_max):
                        max_bias = b_max if max_bias is None else max(max_bias, b_max)
        elif summary_rows and _sync_mode == "count":
            updated_layers = int(torch.stack(summary_rows, dim=0)[:, 0].gt(0.5).sum().item())
        # Clear accumulated stats on disabled/frozen MoE blocks at the same accepted-step boundary.
        active_ids = {id(m) for m in mods}
        for m in self.modules():
            if isinstance(m, FlexOlmoMoEFFN) and m.num_experts > 1 and id(m) not in active_ids:
                m.reset_expert_load_stats_(reset_integral=False)
        return {
            "updated_layers": updated_layers,
            "min_bias": min_bias,
            "max_bias": max_bias,
        }

    @torch.no_grad()
    def update_aux_loss_free_router_biases(
        self, *, return_count: bool = True, frozen_prefixes: dict[int, int] | None = None
    ) -> int:
        """Vectorized aux-loss-free `exp_probs_b` update across all MoE blocks (DDP-safe)."""
        diag = self.apply_post_optimizer_moe_router_maintenance(
            frozen_prefixes=frozen_prefixes,
            _sync_mode=("count" if return_count else "none"),
        )
        return int(diag["updated_layers"]) if return_count else 0

    def parameter_summary(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        engram = (
            sum(p.numel() for p in self.model.engram.table.parameters())
            if self.model.engram is not None
            else 0
        )
        pkm_mod = getattr(self.model, "pkm", None)
        pkm_table = sum(p.numel() for p in pkm_mod.value_embed.parameters()) if pkm_mod is not None else 0
        pkm_cpu = pkm_table if (pkm_mod is not None and getattr(self.config, "pkm_device", "cpu") == "cpu") else 0
        core = total - engram - pkm_cpu
        trunk = sum(p.numel() for p in self.model.trunk.parameters())
        effective_unrolled = core + trunk * max(0, self.config.num_recursions - 1)
        # Parameters one token actually reads: every routed expert outside the top-k is skipped, and
        # the Engram/PKM tables contribute only the selected slots per token instead of the whole table.
        inactive_experts = 0
        for m in self.modules():
            if isinstance(m, FlexOlmoMoEFFN) and m.num_experts > 1:
                per_expert = sum(p.numel() for p in m.experts[0].parameters())
                inactive_experts += (m.num_experts - m.top_k) * per_expert
        engram_rows_read = (
            self.model.engram.num_heads * self.model.engram.head_dim if self.model.engram is not None else 0
        )
        pkm_rows_read = (pkm_mod.top_k * pkm_mod.pkm_dim) if pkm_mod is not None else 0
        # value_embeds tables: a token reads one row (num_kv_heads * head_dim) per table, not the whole table.
        ve_mod = getattr(self.model, "value_embeds", None)
        ve_table = sum(p.numel() for p in ve_mod.parameters()) if ve_mod is not None else 0
        ve_rows_read = (len(ve_mod) * self.config.num_key_value_heads * self.config.head_dim) if ve_mod is not None else 0
        active = total - inactive_experts - engram + engram_rows_read - pkm_table + pkm_rows_read - ve_table + ve_rows_read
        summary = {
            "total_params": total,
            "active_params_per_token": active,
            "core_vram_params": core,
            "engram_table_params": engram,
            "unique_trunk_params": trunk,
            "effective_unrolled_core_params": effective_unrolled,
            "effective_depth_layers": self.config.effective_depth(),
        }
        if has_any_delta_pillar(self.config):
            summary["pkm_table_params"] = pkm_table
        return summary

    def pillar_summary(self) -> dict[str, Any]:
        """Summarize whether delta/v3 pillars are enabled alongside effective unrolled depth."""
        return self.config.pillar_summary()

    def pkm_dead_slot_summary(self) -> dict[str, Any]:
        """Aggregate PKM dead-slot statistics across all ``ProductKeyMicroMemory`` submodules."""
        dc = _load_delta_core(self.config)
        return dc.collect_pkm_dead_slot_stats(self)

    def drain_pkm_touched_slots(self) -> dict[str, Any]:
        """Drain touched PKM slot indices across all materialized ``ProductKeyMicroMemory`` submodules."""
        dc = _load_delta_core(self.config)
        return dc.drain_pkm_touched_slots(self)

    # --- LM-head seam ----------------------------------------------------------------------------------------------

    def _lm_ce_terms(
        self,
        h: torch.Tensor,
        labels: torch.LongTensor | None,
        *,
        use_chunked: bool,
        use_z: bool,
        softcap: float,
        need_aux_signals: bool,
        logits_to_keep: int | torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Tied LM head + next-token CE (+ z-loss) on the normed hidden state, without a delta head.

        Returns ``(ce_loss, z_loss, logits, detached per-token CE)``; logits is None on the chunked path."""
        bsz, seq_len, _ = h.shape
        ce_loss: torch.Tensor | None = None
        z_loss_val: torch.Tensor | None = None
        logits: torch.Tensor | None = None
        per_tok_ce_detached: torch.Tensor | None = None
        if use_chunked:
            chunk_sz = int(getattr(self.config, "chunked_ce_size", 1024))
            ce_res = _chunked_lm_loss(
                h[:, :-1, :].contiguous(),
                self.lm_head.weight,
                labels[:, 1:].contiguous(),
                chunk_size=chunk_sz,
                softcap=softcap,
                z_loss=use_z,
            )
            if use_z:
                ce_loss, z_loss_val = ce_res
            else:
                ce_loss = ce_res
            if need_aux_signals and seq_len > 1:
                per_tok_ce_detached = _chunked_per_token_ce_detached(
                    h[:, :-1, :].contiguous(),
                    self.lm_head.weight,
                    labels[:, 1:].contiguous(),
                    chunk_size=chunk_sz,
                    softcap=softcap,
                )
        else:
            positions = slice(None)
            if labels is None:
                positions = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
            logits = self.lm_head(h[:, positions, :])
            if softcap > 0.0:
                logits = softcap * torch.tanh(logits / softcap)
            if labels is not None:
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()
                valid = (shift_labels != -100).sum()
                per_tok = F.cross_entropy(
                    shift_logits.float().view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=-100,
                    reduction="none",
                ).reshape(bsz, max(0, seq_len - 1))
                ce_loss = per_tok.sum() / valid.clamp(min=1)
                if use_z:
                    lse = torch.logsumexp(shift_logits.float(), dim=-1)
                    z_loss_val = (lse.square() * (shift_labels != -100).to(lse.dtype)).sum() / valid.clamp(min=1)
                if need_aux_signals and seq_len > 1:
                    per_tok_ce_detached = per_tok.detach()
        return ce_loss, z_loss_val, logits, per_tok_ce_detached

    def _mtp_terms(
        self,
        h: torch.Tensor,
        labels: torch.LongTensor | None,
        input_ids: torch.LongTensor | None,
        *,
        return_pure_ce: bool,
        softcap: float,
    ) -> torch.Tensor | None:
        """Multi-token-prediction loss (mean over the MTP heads) on the normed hidden state, or None."""
        mtp_loss: torch.Tensor | None = None
        if (
            labels is not None
            and not return_pure_ce
            and self.mtp_heads is not None
            and input_ids is not None
            and h.size(1) > 2
        ):
            mtp_h = h
            mtp_loss_sum = h.new_zeros((), dtype=torch.float32)
            mtp_count = 0
            for k_idx, head in enumerate(self.mtp_heads):
                offset = k_idx + 2
                if h.size(1) <= offset:
                    break
                cur_h = mtp_h[:, :-offset, :] if k_idx == 0 else mtp_h[:, :-1, :]
                next_tok = input_ids[:, k_idx + 1 : h.size(1) - 1]
                next_emb = self.model.embed_tokens(next_tok)
                mtp_h = head(cur_h, next_emb)
                tgt = labels[:, offset:].contiguous()
                mtp_loss_sum = mtp_loss_sum + _chunked_lm_loss(
                    mtp_h.contiguous(),
                    self.lm_head.weight,
                    tgt,
                    chunk_size=int(getattr(self.config, "chunked_ce_size", 1024)),
                    softcap=softcap,
                )
                mtp_count += 1
            if mtp_count > 0:
                mtp_loss = mtp_loss_sum / mtp_count
        return mtp_loss

    def _core_loss(
        self,
        ce_loss: torch.Tensor | None,
        z_loss_val: torch.Tensor | None,
        z_coef: float,
        mtp_loss: torch.Tensor | None,
        aux_loss: torch.Tensor | None,
        *,
        return_pure_ce: bool,
    ) -> torch.Tensor | None:
        """CE + z-loss + MTP + MoE aux, in forward's order (forward adds its delta / critic / ponder terms after)."""
        if ce_loss is None:
            return None
        if return_pure_ce:
            # Pure-CE mode drops every auxiliary term except the z-loss, which is part of the training objective
            # (it only fires in train mode with a nonzero coefficient; evaluation reads ``ce_loss``).
            return ce_loss if z_loss_val is None else ce_loss + z_coef * z_loss_val
        loss = ce_loss
        if z_loss_val is not None:
            loss = loss + z_coef * z_loss_val
        if mtp_loss is not None:
            loss = loss + float(getattr(self.config, "mtp_loss_weight", 0.3)) * mtp_loss
        # With every router frozen the balancing term cannot change the routing; adding it would only
        # offset the reported loss and push gradient into upstream weights through the router input.
        if aux_loss is not None and self.model.router_requires_grad():
            loss = loss + aux_loss
        return loss

    def head_split_blockers(self) -> list[str]:
        """Output heads that ``head_loss`` does not cover (they read more than the last hidden state and labels)."""
        blockers: list[str] = []
        if self.delta_head is not None:
            blockers.append("delta/span output head")
        if self.cplm_head is not None:
            blockers.append("cplm pointer output head")
        if self.mental_compiler_head is not None:
            blockers.append("mental compiler / line critic head")
        if self.model.adaptive_loop is not None:
            blockers.append("adaptive loop (surprise / ponder losses)")
        return blockers

    def head_loss(
        self,
        hidden_states: torch.Tensor,
        labels: torch.LongTensor | None = None,
        *,
        input_ids: torch.LongTensor | None = None,
        aux_loss: torch.Tensor | None = None,
        return_pure_ce: bool = False,
        return_logits: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
    ) -> CausalLMOutputWithPast:
        """Final RMSNorm, tied LM head and CE on the last block's (pre-norm) hidden state: the LM-head pipeline seam.

        ``forward`` computes exactly this after ``OrreryModel.forward`` (same operations in the same order) for a
        model without the heads in ``head_split_blockers``, which this refuses. Includes the z-loss (train mode,
        ``z_loss_coef > 0``) and MTP (``input_ids`` needed, for the next-token embeddings). ``aux_loss`` is the MoE
        balancing term to add (added only while a router is trainable, as in forward); a pipeline whose blocks are
        split across devices passes None here and seeds each stage's own ``aux_sum / total aux_layers`` instead, and
        only while ``self.model.router_requires_grad()`` is True: forward drops the term when every router is frozen,
        so an ungated per-stage seed would push gradient that the single-device run never has.
        Returns a ``CausalLMOutputWithPast`` with ``loss`` / ``logits`` and the ``ce_loss`` / ``z_loss`` /
        ``mtp_loss`` / ``aux_loss`` attributes forward sets.
        """
        _check_logits_to_keep(logits_to_keep)
        blockers = self.head_split_blockers()
        if blockers:
            raise ValueError(f"head_loss does not cover these output heads: {', '.join(blockers)}")
        h = self.model.norm(hidden_states)
        softcap = float(getattr(self.config, "logit_softcap", 0.0))
        use_chunked = (
            labels is not None
            and bool(getattr(self.config, "use_chunked_ce", False))
            and return_logits is not True
        )
        z_coef = float(getattr(self, "z_loss_coef", 0.0))
        use_z = labels is not None and self.training and z_coef > 0.0
        ce_loss, z_loss_val, logits, _ = self._lm_ce_terms(
            h,
            labels,
            use_chunked=use_chunked,
            use_z=use_z,
            softcap=softcap,
            need_aux_signals=False,
            logits_to_keep=logits_to_keep,
        )
        mtp_loss = self._mtp_terms(h, labels, input_ids, return_pure_ce=return_pure_ce, softcap=softcap)
        loss = self._core_loss(ce_loss, z_loss_val, z_coef, mtp_loss, aux_loss, return_pure_ce=return_pure_ce)
        out = CausalLMOutputWithPast(loss=loss, logits=logits)
        out.ce_loss = ce_loss
        out.z_loss = z_loss_val
        out.aux_loss = aux_loss
        out.mtp_loss = mtp_loss
        return out

    def loop_contrastive_logits(
        self,
        input_ids: torch.LongTensor,
        *,
        alpha: float = 0.5,
        plausibility_tau: float = 0.1,
        early_recursion: int = 1,
        num_recursions: int | None = None,
        logits_to_keep: int | torch.Tensor = 1,
        **kwargs,
    ) -> torch.Tensor:
        """Training-free Loop Contrastive Decoding across recurrent trunk passes (LoopCD, arXiv:2610.02185).

        Runs a single prelude + ``R``-pass trunk recurrence capturing the early hidden state after pass
        ``early_recursion`` (applying any ``coda`` blocks, ``value_res_gate``, and final ``RMSNorm`` to both
        branches), projects the ``logits_to_keep`` slice through ``lm_head`` (+ ``logit_softcap`` if ``> 0``),
        and returns FP32 contrastive logits masked by the Adaptive Plausibility Constraint (APC).
        """
        if num_recursions is not None and isinstance(num_recursions, bool):
            raise ValueError(f"num_recursions must be an int >= 2, got {num_recursions!r}")
        r_total = int(self.config.num_recursions if num_recursions is None else num_recursions)
        if r_total < 2:
            raise ValueError(f"loop_contrastive_logits requires num_recursions >= 2, got {r_total}")
        if isinstance(early_recursion, bool) or not isinstance(early_recursion, int):
            raise ValueError(f"early_recursion must be an int, got {early_recursion!r}")
        if not (1 <= early_recursion < r_total):
            raise ValueError(
                f"early_recursion must satisfy 1 <= early_recursion < num_recursions ({r_total}), got {early_recursion}"
            )
        if (
            isinstance(alpha, bool)
            or not isinstance(alpha, (int, float))
            or not math.isfinite(float(alpha))
            or float(alpha) < 0.0
        ):
            raise ValueError(f"alpha must be a finite float >= 0.0, got {alpha!r}")
        if (
            isinstance(plausibility_tau, bool)
            or not isinstance(plausibility_tau, (int, float))
            or not math.isfinite(float(plausibility_tau))
            or not (0.0 < float(plausibility_tau) <= 1.0)
        ):
            raise ValueError(f"plausibility_tau must be a finite float in (0.0, 1.0], got {plausibility_tau!r}")
        _check_logits_to_keep(logits_to_keep)
        if self.delta_head is not None:
            raise ValueError("loop_contrastive_logits is not supported with a delta/span output head")
        if self.cplm_head is not None:
            raise ValueError("loop_contrastive_logits is not supported with a cplm pointer output head")

        alpha_f = float(alpha)
        tau_f = float(plausibility_tau)
        kwargs.pop("capture_recursion", None)
        kwargs.pop("return_dict", None)

        outputs = self.model(
            input_ids=input_ids,
            num_recursions=r_total,
            capture_recursion=early_recursion,
            return_dict=True,
            **kwargs,
        )
        h_final = outputs.last_hidden_state
        h_early = getattr(outputs, "captured_hidden", None)
        if h_early is None:
            raise RuntimeError("OrreryModel did not return captured_hidden for capture_recursion")

        positions = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits_final = self.lm_head(h_final[:, positions, :])
        logits_early = self.lm_head(h_early[:, positions, :])
        softcap = float(getattr(self.config, "logit_softcap", 0.0))
        if softcap > 0.0:
            logits_final = softcap * torch.tanh(logits_final / softcap)
            logits_early = softcap * torch.tanh(logits_early / softcap)

        lf_f32 = logits_final.float()
        le_f32 = logits_early.float()
        cutoff = math.log(tau_f) + lf_f32.max(dim=-1, keepdim=True).values
        cd = (1.0 + alpha_f) * lf_f32 - alpha_f * le_f32
        cd = cd.masked_fill(lf_f32 < cutoff, torch.finfo(cd.dtype).min)
        return cd

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: OrreryCache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        num_recursions: int | None = None,
        force_recurrent: bool = False,
        return_logits: bool | None = None,
        return_pure_ce: bool = False,
        return_dict: bool | None = True,
        logits_to_keep: int | torch.Tensor = 0,
        diverging_mask: torch.Tensor | None = None,
        surprise_targets: torch.Tensor | None = None,
        mental_compiler_targets: torch.Tensor | None = None,
        line_critic_targets: Sequence[Mapping[str, Any] | None] | Mapping[str, Any] | None = None,
        delta_aux_weights: dict[str, float] | None = None,
        *,
        split_block_at: int | None = None,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        """Run the LM, optionally splitting a labeled token batch at an interior block index.

        The two stages share one autograd graph and the tied embedding. The split route
        uses the uncached linear stack and returns the loss components from head_loss.
        """
        _check_logits_to_keep(logits_to_keep)
        if split_block_at is not None:
            inner = self.model
            n_blocks = len(inner.prelude) + len(inner.trunk) + len(inner.coda)
            if type(split_block_at) is not int or not 0 < split_block_at < n_blocks:
                raise ValueError(f"split_block_at must be an integer between 1 and {n_blocks - 1}")
            blockers = self.head_split_blockers() + inner.split_blockers(num_recursions)
            if blockers:
                raise ValueError(f"split_block_at is incompatible with: {', '.join(blockers)}")
            if (
                input_ids is None
                or input_ids.ndim != 2
                or labels is None
                or labels.shape != input_ids.shape
                or inputs_embeds is not None
            ):
                raise ValueError("split_block_at requires [batch, seq] input_ids and matching labels")
            if use_cache or past_key_values is not None or kwargs.get("cache") is not None:
                raise ValueError("split_block_at requires an uncached batch")
            if kwargs.get("capture_recursion") is not None:
                raise ValueError("split_block_at does not support recursion capture")
            if line_critic_targets is not None:
                raise ValueError("split_block_at is incompatible with: line_critic_targets")

            ctx = inner.prepare_ctx(
                input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                num_recursions=num_recursions,
                force_recurrent=force_recurrent,
                packed_doc_mask=kwargs.get("packed_doc_mask"),
                causal_right_padding=kwargs.get("causal_right_padding", False),
            )
            first = inner.run_blocks(inner.embed(ctx), ctx, (0, split_block_at))
            second = inner.run_blocks(first.hidden, ctx, (split_block_at, n_blocks), v_first=first.v_first)
            aux_sum = first.aux_sum
            if second.aux_sum is not None:
                aux_sum = second.aux_sum if aux_sum is None else aux_sum + second.aux_sum
            aux_loss = aux_sum / (first.aux_layers + second.aux_layers) if aux_sum is not None else None
            return self.head_loss(
                second.hidden,
                labels,
                input_ids=input_ids,
                aux_loss=aux_loss,
                return_pure_ce=return_pure_ce,
                return_logits=return_logits,
                logits_to_keep=logits_to_keep,
            )

        in_cache = (
            past_key_values
            if isinstance(past_key_values, OrreryCache)
            else (kwargs.get("cache") if isinstance(kwargs.get("cache"), OrreryCache) else None)
        )
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            num_recursions=num_recursions,
            force_recurrent=force_recurrent,
            return_dict=True,
            **kwargs,
        )
        h = outputs.last_hidden_state
        bsz, seq_len, _ = h.shape
        softcap = float(getattr(self.config, "logit_softcap", 0.0))
        use_chunked = (
            labels is not None
            and bool(getattr(self.config, "use_chunked_ce", False))
            and return_logits is not True
        )

        z_coef = float(getattr(self, "z_loss_coef", 0.0))
        use_z = labels is not None and self.training and z_coef > 0.0
        if use_z and self.delta_head is not None:
            raise ValueError("z_loss_coef > 0 is not supported together with a delta/span output head")
        z_loss_val: torch.Tensor | None = None

        ce_loss: torch.Tensor | None = None
        logits = None
        per_tok_ce_detached: torch.Tensor | None = None
        delta_copy_loss: torch.Tensor | None = None
        delta_mut_loss: torch.Tensor | None = None
        delta_ortho_loss: torch.Tensor | None = None
        mutation_gate_logits: torch.Tensor | None = None
        mutation_gate: torch.Tensor | None = None
        cplm_copy_gate: torch.Tensor | None = None

        need_aux_signals = (
            labels is not None
            and not return_pure_ce
            and (
                self.model.adaptive_loop is not None
                or self.delta_head is not None
            )
        )

        if self.cplm_head is not None:
            if input_ids is None:
                raise ValueError("use_cplm_head=True requires input_ids (cannot copy tokens from inputs_embeds alone).")
            cplm_cache = (
                in_cache
                if in_cache is not None
                else (getattr(outputs, "cache", None) if _USE_CACHE_FIELD else outputs.past_key_values)
            )
            bos_id = getattr(self.config, "bos_token_id", None)
            chunk_sz = int(getattr(self.config, "chunked_ce_size", 1024))
            if labels is None:
                logits, g_t = self.cplm_head.forward_log_probs(
                    h,
                    input_ids,
                    self.lm_head.weight,
                    logits_to_keep=logits_to_keep,
                    attention_mask=attention_mask,
                    cache=cplm_cache,
                    use_cache=bool(use_cache),
                    bos_token_id=bos_id,
                    softcap=softcap,
                )
                cplm_copy_gate = g_t.detach()
            elif return_logits is True:
                logits, g_t = self.cplm_head.forward_log_probs(
                    h,
                    input_ids,
                    self.lm_head.weight,
                    logits_to_keep=0,
                    attention_mask=attention_mask,
                    cache=cplm_cache,
                    use_cache=bool(use_cache),
                    bos_token_id=bos_id,
                    softcap=softcap,
                )
                cplm_copy_gate = g_t.detach()
                if seq_len <= 1:
                    ce_loss = h.new_zeros((), dtype=torch.float32)
                else:
                    shift_lp = logits[:, :-1, :]
                    shift_labels = labels[:, 1:].contiguous()
                    valid_mask = shift_labels != -100
                    valid = valid_mask.sum()
                    per_tok = -shift_lp.gather(-1, shift_labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
                    per_tok = torch.where(valid_mask, per_tok, torch.zeros_like(per_tok))
                    ce_loss = per_tok.sum() / valid.clamp(min=1)
                    if need_aux_signals:
                        per_tok_ce_detached = per_tok.detach()
                    if use_z:
                        _, z_loss_val, _ = self.cplm_head.forward_nll(
                            h,
                            input_ids,
                            shift_labels,
                            self.lm_head.weight,
                            attention_mask=attention_mask,
                            cache=None,
                            use_cache=False,
                            bos_token_id=bos_id,
                            softcap=softcap,
                            chunk_size=chunk_sz,
                            use_chunked=use_chunked,
                            compute_z_loss=True,
                        )
            else:
                if seq_len <= 1:
                    if bool(use_cache) and cplm_cache is not None and seq_len == 1:
                        self.cplm_head._prepare_pointer_state(
                            h,
                            input_ids,
                            attention_mask=attention_mask,
                            cache=cplm_cache,
                            use_cache=True,
                            bos_token_id=bos_id,
                        )
                    ce_loss = h.new_zeros((), dtype=torch.float32)
                    cplm_copy_gate = h.new_zeros((bsz, 0), dtype=torch.float32)
                else:
                    shift_labels = labels[:, 1:].contiguous()
                    valid = (shift_labels != -100).sum()
                    per_tok, z_loss_val, g_t = self.cplm_head.forward_nll(
                        h,
                        input_ids,
                        shift_labels,
                        self.lm_head.weight,
                        attention_mask=attention_mask,
                        cache=cplm_cache,
                        use_cache=bool(use_cache),
                        bos_token_id=bos_id,
                        softcap=softcap,
                        chunk_size=chunk_sz,
                        use_chunked=use_chunked,
                        compute_z_loss=use_z,
                    )
                    ce_loss = per_tok.sum() / valid.clamp(min=1)
                    cplm_copy_gate = g_t.detach()
                    if need_aux_signals:
                        per_tok_ce_detached = per_tok.detach()
        elif self.delta_head is None:
            ce_loss, z_loss_val, logits, per_tok_ce_detached = self._lm_ce_terms(
                h,
                labels,
                use_chunked=use_chunked,
                use_z=use_z,
                softcap=softcap,
                need_aux_signals=need_aux_signals,
                logits_to_keep=logits_to_keep,
            )
        else:
            delta_cache = (
                in_cache
                if in_cache is not None
                else (getattr(outputs, "cache", None) if _USE_CACHE_FIELD else outputs.past_key_values)
            )
            cur_mask_in = (
                attention_mask[:, -seq_len:].to(device=h.device)
                if (attention_mask is not None and input_ids is not None)
                else None
            )
            h_norm, k_all, ids_all, kv_mask, delta_past_len = self.delta_head.prepare_copy_context(
                h,
                input_ids,
                cur_mask=cur_mask_in,
                cache=delta_cache,
                use_cache=bool(use_cache),
            )
            is_span_delta = bool(getattr(self.delta_head, "is_span_delta", False))
            k_cont_all = getattr(self.delta_head, "_last_k_cont_all", None) if is_span_delta else None
            span_kw = {"k_cont_all": k_cont_all} if is_span_delta else {}
            if labels is None:
                if isinstance(logits_to_keep, int):
                    start_pos = max(0, seq_len - logits_to_keep) if logits_to_keep > 0 else 0
                    q_rel_idx = torch.arange(start_pos, seq_len, device=h.device, dtype=torch.long)
                else:
                    q_rel_idx = torch.remainder(logits_to_keep.to(device=h.device, dtype=torch.long), seq_len)
                q_abs_pos = delta_past_len + q_rel_idx
                logits, mutation_gate_logits, mutation_gate, _, _, _ = self.delta_head.forward_logits(
                    h[:, q_rel_idx, :],
                    h_norm[:, q_rel_idx, :],
                    self.lm_head.weight,
                    q_abs_positions=q_abs_pos,
                    k_all=k_all,
                    ids_all=ids_all,
                    kv_mask=kv_mask,
                    softcap=softcap,
                    fp32_softcap=(not torch.is_grad_enabled()),
                    **span_kw,
                )
            elif not use_chunked:
                q_abs_pos = delta_past_len + torch.arange(seq_len, device=h.device, dtype=torch.long)
                logits, alpha_logits, alpha, attn, _, valid_mask = self.delta_head.forward_logits(
                    h,
                    h_norm,
                    self.lm_head.weight,
                    q_abs_positions=q_abs_pos,
                    k_all=k_all,
                    ids_all=ids_all,
                    kv_mask=kv_mask,
                    softcap=softcap,
                    fp32_softcap=(not torch.is_grad_enabled()),
                    **span_kw,
                )
                mutation_gate_logits = alpha_logits
                mutation_gate = alpha
                if seq_len <= 1:
                    ce_loss = h.new_zeros((), dtype=torch.float32)
                else:
                    shift_logits = logits[:, :-1, :].contiguous()
                    shift_labels = labels[:, 1:].contiguous()
                    valid = (shift_labels != -100).sum()
                    per_tok = F.cross_entropy(
                        shift_logits.float().view(-1, shift_logits.size(-1)),
                        shift_labels.view(-1),
                        ignore_index=-100,
                        reduction="none",
                    ).reshape(bsz, seq_len - 1)
                    ce_loss = per_tok.sum() / valid.clamp(min=1)
                    per_tok_ce_detached = per_tok.detach()
                    if not return_pure_ce:
                        div_shift = diverging_mask[:, 1:].to(device=h.device) if diverging_mask is not None else None
                        c_sum, c_cnt, m_sum, m_cnt = _delta_aux_terms_from_chunk(
                            shift_labels,
                            alpha_logits[:, :-1, :],
                            attn[:, :-1, :] if attn is not None else None,
                            valid_mask[:, :-1, :] if valid_mask is not None else None,
                            ids_all,
                            div_shift,
                        )
                        delta_copy_loss = torch.where(
                            c_cnt > 0.0,
                            c_sum / c_cnt.clamp(min=1.0),
                            c_sum.new_zeros(()),
                        )
                        delta_mut_loss = m_sum / m_cnt.clamp(min=1.0)
                        delta_ortho_loss = self.delta_head.subspace_orthogonality_loss()
            else:
                if seq_len <= 1:
                    ce_loss = h.new_zeros((), dtype=torch.float32)
                else:
                    shift_labels = labels[:, 1:].contiguous()
                    valid = (shift_labels != -100).sum()
                    chunk_sz = min(int(getattr(self.config, "chunked_ce_size", 1024)), 512)
                    div_shift = diverging_mask[:, 1:].to(device=h.device) if diverging_mask is not None else None
                    fwd_only = not torch.is_grad_enabled()
                    use_ckpt = torch.is_grad_enabled() and (h.requires_grad or self.lm_head.weight.requires_grad)

                    def _delta_chunk_step(
                        h_c: torch.Tensor,
                        hn_c: torch.Tensor,
                        y_c: torch.Tensor,
                        q_abs_c: torch.Tensor,
                        k_a: torch.Tensor | None,
                        ids_a: torch.Tensor | None,
                        kvm_a: torch.Tensor | None,
                        lm_w: torch.Tensor,
                        div_c: torch.Tensor | None,
                        kc_a: torch.Tensor | None = None,
                    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                        c_kw = {"k_cont_all": kc_a} if is_span_delta else {}
                        logits_c, al_c, _, attn_c, _, vm_c = self.delta_head.forward_logits(
                            h_c,
                            hn_c,
                            lm_w,
                            q_abs_positions=q_abs_c,
                            k_all=k_a,
                            ids_all=ids_a,
                            kv_mask=kvm_a,
                            softcap=softcap,
                            fp32_softcap=fwd_only,
                            **c_kw,
                        )
                        pt_c = F.cross_entropy(
                            logits_c.float().reshape(-1, logits_c.size(-1)),
                            y_c.reshape(-1),
                            ignore_index=-100,
                            reduction="none",
                        ).reshape(y_c.shape[0], y_c.shape[1])
                        c_sum, c_cnt, m_sum, m_cnt = _delta_aux_terms_from_chunk(
                            y_c, al_c, attn_c, vm_c, ids_a, div_c
                        )
                        return pt_c.sum(), pt_c.detach(), c_sum, c_cnt.detach(), m_sum, m_cnt.detach(), al_c

                    ce_total = h.new_zeros((), dtype=torch.float32)
                    copy_sum_tot = h.new_zeros((), dtype=torch.float32)
                    copy_cnt_tot = h.new_zeros((), dtype=torch.float32)
                    mut_sum_tot = h.new_zeros((), dtype=torch.float32)
                    mut_cnt_tot = h.new_zeros((), dtype=torch.float32)
                    pt_parts: list[torch.Tensor] = []
                    al_parts: list[torch.Tensor] = []

                    for start in range(0, seq_len - 1, chunk_sz):
                        end = min(start + chunk_sz, seq_len - 1)
                        q_abs_c = delta_past_len + torch.arange(start, end, device=h.device, dtype=torch.long)
                        div_c = div_shift[:, start:end] if div_shift is not None else None
                        args_c = (
                            h[:, start:end, :],
                            h_norm[:, start:end, :],
                            shift_labels[:, start:end],
                            q_abs_c,
                            k_all,
                            ids_all,
                            kv_mask,
                            self.lm_head.weight,
                            div_c,
                            k_cont_all,
                        )
                        if use_ckpt:
                            ce_s, pt_c, cs, cc, ms, mc, al_c = torch.utils.checkpoint.checkpoint(
                                _delta_chunk_step, *args_c, use_reentrant=False
                            )
                        else:
                            ce_s, pt_c, cs, cc, ms, mc, al_c = _delta_chunk_step(*args_c)
                        ce_total = ce_total + ce_s
                        pt_parts.append(pt_c)
                        copy_sum_tot = copy_sum_tot + cs
                        copy_cnt_tot = copy_cnt_tot + cc
                        mut_sum_tot = mut_sum_tot + ms
                        mut_cnt_tot = mut_cnt_tot + mc
                        al_parts.append(al_c)

                    ce_loss = ce_total / valid.clamp(min=1)
                    per_tok_ce_detached = torch.cat(pt_parts, dim=1)
                    mutation_gate_logits = torch.cat(al_parts, dim=1)
                    mutation_gate = torch.sigmoid(mutation_gate_logits.float())
                    if not return_pure_ce:
                        delta_copy_loss = torch.where(
                            copy_cnt_tot > 0.0,
                            copy_sum_tot / copy_cnt_tot.clamp(min=1.0),
                            copy_sum_tot.new_zeros(()),
                        )
                        delta_mut_loss = mut_sum_tot / mut_cnt_tot.clamp(min=1.0)
                        delta_ortho_loss = self.delta_head.subspace_orthogonality_loss()

        span_loss: torch.Tensor | None = None
        if (
            labels is not None
            and not return_pure_ce
            and self.delta_head is not None
            and getattr(self.delta_head, "is_span_delta", False)
            and seq_len > 1
        ):
            span_loss = self.delta_head.compute_span_supervision_loss(
                h_norm, ids_all, kv_mask, labels, diverging_mask=diverging_mask
            )

        # Optional Pillar 4 Mental Compiler value head
        mc_logits: torch.Tensor | None = None
        mc_scores: torch.Tensor | None = None
        if self.mental_compiler_head is not None:
            mc_logits, mc_scores = self.mental_compiler_head(h)

        # Optional Multi-Token Prediction (DeepSeek-V3 style) during training
        mtp_loss = self._mtp_terms(h, labels, input_ids, return_pure_ce=return_pure_ce, softcap=softcap)

        aux_loss: torch.Tensor | None = getattr(outputs, "aux_loss", None)
        surprise_logits: torch.Tensor | None = getattr(outputs, "surprise_logits", None)
        surprise_scores: torch.Tensor | None = getattr(outputs, "surprise_scores", None)

        surprise_loss: torch.Tensor | None = None
        mc_loss: torch.Tensor | None = None
        if labels is not None and not return_pure_ce and seq_len > 1:
            shift_labels = labels[:, 1:]
            valid_shift = (shift_labels != -100).to(torch.float32)
            valid_denom = valid_shift.sum().clamp(min=1.0)
            w_cfg = delta_aux_weights or {}

            if surprise_logits is not None and per_tok_ce_detached is not None:
                if surprise_targets is not None:
                    s_tgt = surprise_targets[:, 1:].to(device=h.device, dtype=torch.float32)
                else:
                    s_tgt = (per_tok_ce_detached / 3.0).clamp(0.0, 1.0)
                    if diverging_mask is not None:
                        s_tgt = torch.maximum(s_tgt, diverging_mask[:, 1:].to(device=h.device, dtype=torch.float32))
                s_bce = F.binary_cross_entropy_with_logits(
                    surprise_logits[:, :-1, 0].float(), s_tgt, reduction="none"
                ) * valid_shift
                surprise_loss = s_bce.sum() / valid_denom

            if mc_logits is not None and mental_compiler_targets is not None:
                mct = mental_compiler_targets.to(device=h.device, dtype=torch.float32)
                if mct.ndim == 1:
                    mct = mct.unsqueeze(1).expand(bsz, seq_len - 1)
                else:
                    mct = mct[:, 1:] if mct.shape[1] == seq_len else mct
                m_mask = (mct >= 0.0).to(torch.float32) * valid_shift
                m_tgt = mct.clamp(0.0, 1.0)
                m_sum = m_mask.sum()
                mc_bce = F.binary_cross_entropy_with_logits(
                    mc_logits[:, :-1, 0].float(), m_tgt, reduction="none"
                ) * m_mask
                mc_loss = torch.where(
                    m_sum > 0.0,
                    mc_bce.sum() / m_sum.clamp(min=1.0),
                    mc_bce.new_zeros(()),
                )

            if line_critic_targets is not None and self.mental_compiler_head is not None:
                v3c = _load_sibling("v3_core", "Orrery-v3 features", optional=True)
                if v3c is not None and isinstance(self.mental_compiler_head, v3c.LineExecutionCritic):
                    if isinstance(line_critic_targets, Mapping):
                        row_targets: Sequence[Mapping[str, Any] | None] = [line_critic_targets] * bsz
                    elif isinstance(line_critic_targets, Sequence) and not isinstance(line_critic_targets, (str, bytes)):
                        if len(line_critic_targets) != bsz:
                            raise ValueError(
                                f"line_critic_targets length ({len(line_critic_targets)}) must match batch size ({bsz})"
                            )
                        row_targets = line_critic_targets
                    else:
                        raise TypeError("line_critic_targets must be a Mapping or Sequence of Mappings")
                    lc_terms: list[torch.Tensor] = []
                    for b, t in enumerate(row_targets):
                        if t is None:
                            continue
                        if not isinstance(t, Mapping) or "prompt_len" not in t or "passed" not in t:
                            raise ValueError(
                                "Each line_critic_targets entry must be a Mapping with 'prompt_len' and 'passed'"
                            )
                        p_len = int(t["prompt_len"])
                        if p_len < 1 or p_len > seq_len:
                            raise ValueError(f"line_critic_targets prompt_len ({p_len}) must be in [1, {seq_len}]")
                        lc_terms.append(
                            v3c.compute_line_critic_loss(
                                self.mental_compiler_head,
                                h[b : b + 1],
                                p_len,
                                passed=float(t["passed"]),
                                fault_token_pos=t.get("fault_token_pos"),
                                is_noop=bool(t.get("is_noop", False)),
                            )
                        )
                    if lc_terms:
                        lc_loss = torch.stack(lc_terms).mean()
                        mc_loss = lc_loss if mc_loss is None else (mc_loss + lc_loss)

        ponder_loss: torch.Tensor | None = getattr(outputs, "ponder_loss", None)

        loss = self._core_loss(ce_loss, z_loss_val, z_coef, mtp_loss, aux_loss, return_pure_ce=return_pure_ce)
        if loss is not None and not return_pure_ce:
            w_cfg = delta_aux_weights or {}
            if surprise_loss is not None:
                loss = loss + float(w_cfg.get("surprise", 0.05)) * surprise_loss
            if delta_copy_loss is not None:
                loss = loss + float(w_cfg.get("copy_ptr", 0.05)) * delta_copy_loss
            if delta_mut_loss is not None:
                loss = loss + float(w_cfg.get("mutation_gate", 0.10)) * delta_mut_loss
            if delta_ortho_loss is not None:
                loss = loss + float(w_cfg.get("orthogonality", 0.01)) * delta_ortho_loss
            if mc_loss is not None:
                loss = loss + float(w_cfg.get("mental_compiler", 0.10)) * mc_loss
            if span_loss is not None:
                loss = loss + float(w_cfg.get("span_ptr", 0.08)) * span_loss
            if ponder_loss is not None:
                ponder_w = float(w_cfg.get("ponder", getattr(self.config, "deliberation_ponder_weight", 0.02)))
                if ponder_w > 0.0:
                    loss = loss + ponder_w * ponder_loss

        out_cache = getattr(outputs, "cache", None) if _USE_CACHE_FIELD else outputs.past_key_values
        cache_kwarg = {"cache": out_cache} if _USE_CACHE_FIELD else {"past_key_values": out_cache}
        out = CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            **cache_kwarg,
        )
        out.ce_loss = ce_loss
        # The normed final hidden state the LM head read (a reference, no copy): lets an evaluation derive per-token
        # losses from the same forward without a second trunk pass. Only set without grad, so a training step does not
        # keep it alive past its own forward (it is not otherwise saved for backward).
        out.final_hidden = None if torch.is_grad_enabled() else h
        out.z_loss = z_loss_val
        out.aux_loss = aux_loss
        out.mtp_loss = mtp_loss
        out.surprise_logits = surprise_logits
        out.surprise_scores = surprise_scores
        out.mutation_gate_logits = mutation_gate_logits
        out.cplm_copy_gate = cplm_copy_gate
        out.mutation_gate = mutation_gate
        out.mental_compiler_logits = mc_logits
        out.mental_compiler_scores = mc_scores
        out.surprise_loss = surprise_loss
        out.span_loss = span_loss
        out.ponder_loss = ponder_loss
        out.delta_copy_loss = delta_copy_loss
        out.delta_mut_loss = delta_mut_loss
        out.delta_ortho_loss = delta_ortho_loss
        out.mental_compiler_loss = mc_loss
        return out

    def prepare_inputs_for_generation(
        self,
        input_ids: torch.LongTensor | None = None,
        past_key_values: OrreryCache | None = None,
        attention_mask: torch.Tensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool = True,
        cache: OrreryCache | None = None,
        **kwargs,
    ) -> dict[str, Any]:
        # `cache` is the transformers 5.x name, `past_key_values` the 4.x one; both are accepted.
        if past_key_values is None:
            past_key_values = cache
        if inputs_embeds is not None and self.model.engram is not None:
            raise ValueError(
                "generate() with `inputs_embeds` is not supported while Engram is enabled: Engram hashes "
                "token ids. Pass `input_ids` instead."
            )
        past_len = past_key_values.get_seq_length() if isinstance(past_key_values, OrreryCache) else 0
        is_first = kwargs.get("is_first_iteration")
        use_embeds = inputs_embeds is not None and (past_len == 0 if is_first is None else bool(is_first))
        if use_embeds:
            if past_len > 0:
                total_len = inputs_embeds.shape[1]
                if attention_mask is not None and attention_mask.shape[1] > total_len:
                    total_len = attention_mask.shape[1]
                num_new = total_len - past_len
                if num_new <= 0 or num_new > inputs_embeds.shape[1]:
                    raise ValueError(
                        f"Cache already holds {past_len} tokens but inputs_embeds spans {total_len} "
                        f"(inputs_embeds length {inputs_embeds.shape[1]}): there are no new tokens to feed."
                    )
                inputs_embeds = inputs_embeds[:, inputs_embeds.shape[1] - num_new :, :]
            elif not isinstance(past_key_values, OrreryCache):
                past_key_values = OrreryCache() if use_cache else None
            model_input_ids = None
            model_inputs_embeds = inputs_embeds
            cur_len = model_inputs_embeds.shape[1]
        else:
            if input_ids is None:
                raise ValueError("prepare_inputs_for_generation requires `input_ids` or `inputs_embeds`.")
            if past_len > 0:
                # Feed every token the cache has not seen yet (a user prefix cache can be several tokens
                # behind the prompt), never just the last one. `input_ids` is either the full sequence,
                # only the new tokens (with a full-length attention_mask), or the tokens generated after
                # an initial `inputs_embeds` prompt (whose length precedes `input_ids`).
                total_len = input_ids.shape[1] + (inputs_embeds.shape[1] if inputs_embeds is not None else 0)
                if attention_mask is not None and attention_mask.shape[1] > total_len:
                    total_len = attention_mask.shape[1]
                num_new = total_len - past_len
                if num_new <= 0 or num_new > input_ids.shape[1]:
                    raise ValueError(
                        f"Cache already holds {past_len} tokens but the inputs span {total_len} "
                        f"(input_ids length {input_ids.shape[1]}): there are no new tokens to feed, or the "
                        "inputs do not line up with the cache. Pass the full sequence (prefix + new tokens), "
                        "or the new tokens with a full-length attention_mask."
                    )
                input_ids = input_ids[:, input_ids.shape[1] - num_new :]
            elif not isinstance(past_key_values, OrreryCache):
                # generate() may hand over a generic DynamicCache; Orrery needs its own hybrid cache.
                past_key_values = OrreryCache() if use_cache else None
            model_input_ids = input_ids
            model_inputs_embeds = None
            cur_len = model_input_ids.shape[1]

        position_ids = kwargs.get("position_ids", None)
        if position_ids is not None and past_len > 0:
            position_ids = position_ids[:, -cur_len :]

        out: dict[str, Any] = {
            "input_ids": model_input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "use_cache": use_cache,
            "num_recursions": kwargs.get("num_recursions", None),
            "logits_to_keep": kwargs.get("logits_to_keep", 0),
        }
        if model_inputs_embeds is not None:
            out["inputs_embeds"] = model_inputs_embeds
        if _USE_CACHE_FIELD:
            out["cache"] = past_key_values
        else:
            out["past_key_values"] = past_key_values
        return out

    def enable_fast_inference(
        self,
        *,
        dtype: str | None = None,
        max_seq_len: int | None = None,
        use_cuda_graph: bool = True,
        quantize_lm_head: bool = False,
    ) -> dict[str, Any]:
        """Attach `OrreryFastInferenceEngine` (fused Triton + static KV cache + CUDA-Graph decode) for CUDA `generate()`.

        Optionally converts linear weights to Blackwell low-precision (`fp8_tw`, `mxfp8`, `int4`, `nvfp4`).
        Returns status metadata; leaves non-eligible or CPU models untouched when called safely via try/except.
        """
        # Inside try/except on purpose: transformers' trust_remote_code loader (check_imports) rejects any import of
        # a package it cannot find unless the import sits in a try block, and a saved checkpoint's copy of this file
        # must load standalone, without the orrery package installed. The fast engine itself does need the package.
        try:
            from orrery.low_precision import (
                OrreryFastInferenceEngine,
                is_fast_engine_eligible,
                quantize_model_for_inference,
            )
        except ImportError as exc:
            raise ImportError(
                "enable_fast_inference needs the orrery package (orrery.low_precision); it is not available when "
                "the model was loaded standalone via trust_remote_code."
            ) from exc

        if self.model.embed_tokens.weight.device.type != "cuda":
            raise ValueError("enable_fast_inference requires the model to be placed on a CUDA device.")
        if getattr(self.config, "use_hero_router", False) or not is_fast_engine_eligible(self):
            raise ValueError("This Orrery architecture is not eligible for OrreryFastInferenceEngine.")
        self.eval()
        quant_info = None
        if dtype is not None and dtype != "bf16":
            quant_info = quantize_model_for_inference(
                self, dtype, quantize_lm_head=quantize_lm_head
            )
        cap = int(max_seq_len) if max_seq_len is not None else min(int(self.config.max_position_embeddings), 4096)
        _lock, cond = self._get_fast_inference_sync()
        with cond:
            self._fast_inference_engine = OrreryFastInferenceEngine(
                self,
                max_seq_len=cap,
                use_cuda_graph=use_cuda_graph,
            )
            self._fast_inference_quant_info = quant_info
        return {"enabled": True, "max_seq_len": cap, "cuda_graph": bool(use_cuda_graph), "quant": quant_info}

    def _get_fast_inference_sync(self) -> tuple[Any, Any]:
        import threading

        lock = getattr(self, "_fast_inference_lock", None)
        cond = getattr(self, "_fast_inference_cond", None)
        if lock is None or cond is None:
            with _FAST_INFERENCE_INIT_LOCK:
                lock = getattr(self, "_fast_inference_lock", None)
                cond = getattr(self, "_fast_inference_cond", None)
                if lock is None or cond is None:
                    lock = threading.RLock()
                    cond = threading.Condition(lock)
                    self._fast_inference_lock = lock
                    self._fast_inference_cond = cond
                    if not hasattr(self, "_fast_inference_inflight"):
                        self._fast_inference_inflight = 0
                    if not hasattr(self, "_fast_inference_draining"):
                        self._fast_inference_draining = False
        return lock, cond

    def _weight_representation_status(self) -> tuple[str, str | None]:
        quant_info = getattr(self, "_fast_inference_quant_info", None)
        if isinstance(quant_info, dict) and quant_info.get("dtype"):
            return "quantized", str(quant_info["dtype"])
        for mod in self.modules():
            if getattr(mod, "_orrery_quant_dtype", None) is not None or type(mod).__name__.endswith(("QuantLinear", "FP8Linear", "Int4Linear", "NVFP4Linear", "MXFP8Linear")):
                qd = getattr(mod, "_orrery_quant_dtype", None)
                return "quantized", (str(qd) if qd is not None else type(mod).__name__)
        return "dense", None

    def disable_fast_inference(self) -> None:
        """Detach any active `OrreryFastInferenceEngine` so `generate()` uses standard HF generation."""
        self._fast_inference_engine = None

    def request_standard_inference(
        self,
        *,
        reason: str = "manual_fallback",
        timeout: float | None = 30.0,
    ) -> dict[str, Any]:
        """Drain in-flight fast generation, detach the fast engine, and return structured mode/weight status."""
        import time as _time

        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"fallback reason must be a non-empty string, got {reason!r}")
        if timeout is not None and (isinstance(timeout, bool) or not math.isfinite(float(timeout)) or float(timeout) < 0.0):
            raise ValueError(f"timeout must be finite and >= 0 or None, got {timeout!r}")
        lock, cond = self._get_fast_inference_sync()
        deadline = None if timeout is None else (_time.monotonic() + float(timeout))
        with cond:
            self._fast_inference_draining = True
            drained_initial = int(getattr(self, "_fast_inference_inflight", 0))
            try:
                while int(getattr(self, "_fast_inference_inflight", 0)) > 0:
                    if deadline is None:
                        cond.wait()
                    else:
                        rem = deadline - _time.monotonic()
                        if rem <= 0.0:
                            raise TimeoutError("Timed out draining in-flight fast inference before fallback")
                        cond.wait(timeout=rem)
                was_enabled = getattr(self, "_fast_inference_engine", None) is not None
                self.disable_fast_inference()
                weight_repr, quant_dtype = self._weight_representation_status()
            finally:
                self._fast_inference_draining = False
                cond.notify_all()
        return {
            "fast_inference_enabled": False,
            "was_enabled": was_enabled,
            "weight_representation": weight_repr,
            "quant_dtype": quant_dtype,
            "fallback_reason": reason.strip(),
            "drained_inflight": drained_initial,
        }

    def set_inference_mode(
        self,
        mode: str,
        *,
        reason: str = "mode_switch",
        timeout: float | None = 30.0,
    ) -> dict[str, Any]:
        """Switch inference mode between ``'standard'`` (draining via ``request_standard_inference``) and ``'fast'``."""
        if not isinstance(mode, str):
            raise ValueError(f"mode must be 'standard' or 'fast', got {type(mode).__name__}")
        norm = mode.strip().lower()
        if norm == "standard":
            return self.request_standard_inference(reason=reason, timeout=timeout)
        if norm == "fast":
            _lock, cond = self._get_fast_inference_sync()
            with cond:
                if getattr(self, "_fast_inference_draining", False):
                    raise RuntimeError("Fast inference is currently draining")
                if getattr(self, "_fast_inference_engine", None) is not None:
                    weight_repr, quant_dtype = self._weight_representation_status()
                    return {
                        "fast_inference_enabled": True,
                        "already_enabled": True,
                        "weight_representation": weight_repr,
                        "quant_dtype": quant_dtype,
                        "reason": reason.strip() if isinstance(reason, str) and reason.strip() else "mode_switch",
                    }
            return self.enable_fast_inference()
        raise ValueError(f"Unsupported inference mode {mode!r}; expected 'standard' or 'fast'")

    def generate(self, *args, **kwargs):
        force_standard = bool(kwargs.pop("force_standard_inference", False))
        if force_standard:
            self.request_standard_inference(reason="generate_force_standard", timeout=30.0)
            return super().generate(*args, **kwargs)
        lock, cond = self._get_fast_inference_sync()
        engine = None
        entered_fast = False
        with cond:
            if not getattr(self, "_fast_inference_draining", False):
                engine = getattr(self, "_fast_inference_engine", None)
                if engine is not None and not self.training:
                    self._fast_inference_inflight = int(getattr(self, "_fast_inference_inflight", 0)) + 1
                    entered_fast = True
        if entered_fast and engine is not None:
            try:
                input_ids = args[0] if len(args) > 0 else kwargs.get("input_ids")
                unsupported_keys = (
                    "inputs_embeds",
                    "past_key_values",
                    "cache",
                    "logits_processor",
                    "stopping_criteria",
                    "prefix_allowed_tokens_fn",
                    "synced_gpus",
                    "streamer",
                    "generation_config",
                    "assistant_model",
                    "prompt_lookup_num_tokens",
                )
                num_beams = int(kwargs.get("num_beams", 1) or 1)
                num_return = int(kwargs.get("num_return_sequences", 1) or 1)
                rep_pen = kwargs.get("repetition_penalty")
                top_k = kwargs.get("top_k")
                use_cache = kwargs.get("use_cache", True)
                max_new = kwargs.get("max_new_tokens")
                min_new = int(kwargs.get("min_new_tokens", 0) or 0)
                eos_raw = kwargs.get("eos_token_id", getattr(self.generation_config, "eos_token_id", None))
                can_fast = (
                    isinstance(input_ids, torch.Tensor)
                    and input_ids.ndim == 2
                    and input_ids.device.type == "cuda"
                    and use_cache is not False
                    and num_beams == 1
                    and num_return == 1
                    and (rep_pen is None or float(rep_pen) == 1.0)
                    and (top_k is None or int(top_k) == 0)
                    and max_new is not None
                    and int(max_new) >= 1
                    and int(input_ids.shape[1]) + int(max_new) <= engine.max_seq_len
                    and not kwargs.get("return_dict_in_generate", False)
                    and not kwargs.get("output_scores", False)
                    and not kwargs.get("output_logits", False)
                    and not any(kwargs.get(k) is not None for k in unsupported_keys)
                    and not (min_new > 0 and eos_raw is not None)
                )
                if can_fast:
                    do_sample = bool(kwargs.get("do_sample", False))
                    temperature = float(kwargs.get("temperature", 1.0)) if do_sample else 0.0
                    top_p = float(kwargs.get("top_p", 1.0)) if do_sample else 1.0
                    if isinstance(eos_raw, int):
                        eos_ids: list[int] | None = [eos_raw]
                    elif isinstance(eos_raw, (list, tuple)):
                        eos_ids = [int(v) for v in eos_raw if isinstance(v, int)]
                    else:
                        eos_ids = None
                    pad_id = kwargs.get("pad_token_id", getattr(self.config, "pad_token_id", 0))
                    pad_id = 0 if pad_id is None else int(pad_id)
                    attn_mask = kwargs.get("attention_mask")
                    if attn_mask is not None and attn_mask.shape[0] == 1:
                        # Single sequence: if unpadded (all ones), drop mask for fast CUDNN causal SDPA
                        if bool(attn_mask.all().item()):
                            attn_mask = None
                    full_ids, _, _ = engine.generate_tokens(
                        input_ids,
                        attention_mask=attn_mask,
                        max_new_tokens=int(max_new),
                        temperature=temperature,
                        top_p=top_p,
                        eos_token_ids=eos_ids,
                        pad_token_id=pad_id,
                    )
                    return full_ids
            finally:
                with cond:
                    self._fast_inference_inflight = max(0, int(getattr(self, "_fast_inference_inflight", 1)) - 1)
                    if self._fast_inference_inflight == 0:
                        cond.notify_all()
        return super().generate(*args, **kwargs)


OrreryModel.register_for_auto_class("AutoModel")
OrreryForCausalLM.register_for_auto_class("AutoModelForCausalLM")
