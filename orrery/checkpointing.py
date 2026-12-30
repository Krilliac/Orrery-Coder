"""Exact resumable training-state checkpointing for Orrery.

Separate from portable Hugging Face ``save_pretrained`` exports, this module saves
and restores full training state so an interrupted run continues the same trajectory
(verified on CPU to ``atol=1e-6`` on a small model; not claimed bitwise on GPU):
  - Cleanly unwrapped model weights (strips ``torch.compile`` ``_orig_mod`` wrappers at
    both top-level and per-block submodule levels).
  - Full optimizer state (compatible with ``HybridMuonAdamW``, ``DualOptimizer``, or any
    standard PyTorch optimizer).
  - Global ``step``, ``tokens_seen``, and ``loader.state_dict()``.
  - Python, NumPy, Torch CPU, and (when initialized) Torch CUDA RNG states.
  - Tokenizer (``tokenizer.json``) and shard ``manifest.json`` SHA-256 verification on
    both save and restore.

Safety:
  - Writes go to a temp file that is flushed and fsynced before the atomic rename.
  - A state with non-finite weights is refused, so a NaN run never replaces a good state.
  - ``CheckpointRotator`` gives every training trajectory its own directory ``runs/<run_id>/``
    (a fresh run and every resume get a new ``run_id``; a resume records its ``parent``). It keeps
    the newest ``keep_last`` step states plus write-once milestones there, and never deletes,
    overwrites or moves a state file outside its own run directory. ``training_state.pt`` and
    ``latest.json`` next to ``runs/`` point at the newest state of the run that saved last.
  - ``validate_resume_config`` compares the run settings saved in a state with the ones
    a resume was started with.
"""
from __future__ import annotations

import importlib.util
import json
import os
import pickle
import random
import re
import secrets
import shutil
import stat
import time
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from orrery.data_pipeline import (
    compute_file_sha256,
    compute_tokenizer_sha256,
    is_network_or_device_path,
    load_manifest,
)


CHECKPOINT_FORMAT_VERSION = 1


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    """Unwrap top-level ``torch.compile`` (``_orig_mod``) wrappers cleanly."""
    cur = model
    while hasattr(cur, "_orig_mod"):
        cur = getattr(cur, "_orig_mod")
    return cur


def _strip_orig_mod_key(key: str) -> str:
    """Remove any ``_orig_mod`` segments introduced by top-level or per-block ``torch.compile``."""
    parts = [part for part in key.split(".") if part != "_orig_mod"]
    return ".".join(parts)


def clean_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Return a state_dict with all ``_orig_mod`` key segments removed."""
    cleaned: dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        ck = _strip_orig_mod_key(k)
        if ck in cleaned:
            raise ValueError(f"Duplicate canonical state_dict key after unwrapping _orig_mod: {ck!r}")
        cleaned[ck] = v
    return cleaned


def extract_clean_model_state_dict(
    model: torch.nn.Module,
    *,
    to_cpu: bool = True,
) -> dict[str, torch.Tensor]:
    """Extract canonical unwrapped model state_dict cleanly across eager or compiled models."""
    raw = unwrap_model(model)
    raw_sd = clean_state_dict(raw.state_dict())
    unloaded_idx = getattr(raw, "_unloaded_inactive_experts_active_idx", None)
    if unloaded_idx is not None:
        raw_sd = {k: v for k, v in raw_sd.items() if not v.is_meta}
    if not to_cpu:
        return raw_sd
    return {k: v.detach().cpu() for k, v in raw_sd.items()}


def _model_state_for_save(model: torch.nn.Module, *, stream_device_weights: bool) -> dict[str, torch.Tensor]:
    """Model weights in the form ``torch.save`` is given.

    With ``stream_device_weights`` (the default) CUDA tensors stay on the GPU: ``torch.save`` copies one storage at
    a time to host memory while it writes (``torch.serialization._save``), so the peak extra host memory is the
    largest single tensor instead of a second copy of every weight (about 3.6 GiB for the 1B model). The file holds
    the same values; only the recorded storage location of those tensors says ``cuda:N`` (as the optimizer state in
    the same file already does), so it is read with ``map_location="cpu"``, which every loader here uses. Devices
    other than CPU and CUDA (DirectML) are copied to host as before.
    """
    raw_sd = extract_clean_model_state_dict(model, to_cpu=False)
    out: dict[str, torch.Tensor] = {}
    for key, tensor in raw_sd.items():
        tensor = tensor.detach()
        out[key] = tensor if (stream_device_weights and tensor.device.type in ("cpu", "cuda")) else tensor.cpu()
    return out


def load_clean_model_state_dict(
    model: torch.nn.Module,
    saved_state_dict: dict[str, torch.Tensor],
    *,
    strict: bool = True,
) -> Any:
    """Load a canonical unwrapped state_dict into either an eager or compiled target model."""
    target = unwrap_model(model)
    canonical_saved = clean_state_dict(saved_state_dict)

    target_keys = list(target.state_dict().keys())
    canon_to_target: dict[str, str] = {}
    for tk in target_keys:
        ck = _strip_orig_mod_key(tk)
        if ck in canon_to_target:
            raise ValueError(f"Duplicate canonical key in target model: {ck!r}")
        canon_to_target[ck] = tk

    # Harmonise fused vs unfused projection keys before _orig_mod remapping so compiled blocks interop cleanly.
    cfg = getattr(target, "config", None)
    if cfg is not None:
        target_fused = any(getattr(m, "fused_projections", False) for m in target.modules())
        if target_fused and any(ck not in canon_to_target for ck in canonical_saved):
            from orrery.modeling_orrery import fuse_projection_state_dict

            canonical_saved = fuse_projection_state_dict(canonical_saved, cfg)
        elif not target_fused and any(
            ck not in canon_to_target and (ck.endswith(".gate_up_proj.weight") or ck.endswith(".mixer.qkv_proj.weight"))
            for ck in canonical_saved
        ):
            from orrery.modeling_orrery import unfuse_projection_state_dict

            canonical_saved = unfuse_projection_state_dict(canonical_saved, cfg)

    remapped: dict[str, torch.Tensor] = {}
    for ck, tensor in canonical_saved.items():
        tk = canon_to_target.get(ck, ck)
        remapped[tk] = tensor

    unloaded_idx = getattr(target, "_unloaded_inactive_experts_active_idx", None)
    if unloaded_idx is not None and strict:
        from orrery.modeling_orrery import _is_inactive_expert_key

        incompat = target.load_state_dict(remapped, strict=False)
        target_sd = target.state_dict()
        bad_missing = [
            mk
            for mk in incompat.missing_keys
            if not (
                _is_inactive_expert_key(_strip_orig_mod_key(mk), int(unloaded_idx))
                and mk in target_sd
                and target_sd[mk].is_meta
            )
        ]
        bad_unexpected = list(incompat.unexpected_keys)
        if bad_missing or bad_unexpected:
            raise RuntimeError(
                f"Error(s) in loading state_dict for lazy unloaded-expert model: "
                f"missing={bad_missing[:8]}, unexpected={bad_unexpected[:8]}"
            )
        return incompat

    return target.load_state_dict(remapped, strict=strict)


def _numpy_safe_globals() -> list[Any]:
    """The numpy objects a pickled ``np.random.get_state()`` tuple refers to (the NumPy RNG state in old and new states).

    ``numpy.dtypes.UInt32DType`` is needed although ``torch.serialization.get_unsafe_globals_in_checkpoint`` does not
    list it. The ``_reconstruct`` function lives in ``numpy._core`` (NumPy 2) or ``numpy.core`` (NumPy 1).
    """
    allowed: list[Any] = [np.ndarray, np.dtype]
    dtypes_mod = getattr(np, "dtypes", None)
    if dtypes_mod is not None and hasattr(dtypes_mod, "UInt32DType"):
        allowed.append(dtypes_mod.UInt32DType)
    reconstruct = None
    for core_name in ("_core", "core"):
        core = getattr(np, core_name, None)
        multiarray = getattr(core, "multiarray", None)
        if multiarray is not None and hasattr(multiarray, "_reconstruct"):
            reconstruct = multiarray._reconstruct
            allowed.append(reconstruct)
            break
    if reconstruct is not None:
        # States pickled under NumPy 1.x name the function ``numpy.core.multiarray._reconstruct``; torch accepts a
        # (function, "renamed.path") tuple for exactly that, whether or not that module path imports here.
        allowed.append((reconstruct, "numpy.core.multiarray._reconstruct"))
    return allowed


class UntrustedStatePickleError(RuntimeError):
    """A training state needs full pickle loading (arbitrary code execution) and the caller did not opt in."""


@lru_cache(maxsize=1)
def _torch24_checkpoint_unpickler():
    """Give the 2.4 weights-only reader the same NumPy permissions as the newer scoped API."""
    # The 2.4 add_safe_globals API changes policy for the entire process. Load
    # the installed reader in its own namespace instead, using its unchanged
    # opcode checks and a fixed mapping for historical NumPy RNG state.
    spec = torch._weights_only_unpickler.__spec__
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    allowed = {}
    for entry in _numpy_safe_globals():
        if isinstance(entry, tuple):
            value, name = entry
        else:
            value, name = entry, f"{entry.__module__}.{entry.__name__}"
        allowed[name] = value
    allowed["numpy._core.multiarray._reconstruct"] = allowed["numpy.core.multiarray._reconstruct"]
    # Protocol 2 represents the RNG byte array as Latin-1 text. Its pickle
    # names _codecs.encode, but the input must never select a codec or handler.
    def rng_bytes(value: str, encoding: str) -> bytes:
        if type(value) is not str or type(encoding) is not str or encoding != "latin1":
            raise pickle.UnpicklingError("Expected a Latin-1 byte string in NumPy RNG state")
        return value.encode("latin1")

    allowed["_codecs.encode"] = rng_bytes
    reader._get_user_allowed_globals = lambda: allowed
    return reader


def _load_torch24_checkpoint(path: str | Path, map_location: Any, mmap: bool) -> Any:
    # torch-directml pins 2.4. Its public loader may dispatch to TorchScript
    # or the legacy reader even in weights-only mode. Accept only tensor ZIPs.
    reader = _torch24_checkpoint_unpickler()
    with open(path, "rb") as source, torch.serialization._open_zipfile_reader(source) as archive:
        if not archive.has_record("data.pkl") or archive.has_record("constants.pkl"):
            raise ValueError(f"Expected a tensor checkpoint archive at {path}")
        storage = None
        if mmap:
            storage = torch.UntypedStorage.from_file(os.fspath(path), False, os.path.getsize(path))
        try:
            return torch.serialization._load(archive, map_location, reader, overall_storage=storage)
        except RuntimeError as exc:
            # The 2.4 unpickler uses RuntimeError for its format/policy refusals.
            # Only translate exceptions raised by the restricted decoder itself.
            trace = exc.__traceback__
            while trace.tb_next is not None:
                trace = trace.tb_next
            if trace.tb_frame.f_code is not reader.Unpickler.load.__code__:
                raise
            raise pickle.UnpicklingError(str(exc)) from exc


def load_state_file(
    path: str | Path,
    *,
    map_location: Any = "cpu",
    mmap: bool = False,
    trust_legacy_pickle: bool = False,
) -> Any:
    """Load a training-state file without executing pickled code.

    Uses ``torch.load(weights_only=True)`` with only the NumPy RNG-state classes allowed, so a crafted state (a
    ``__reduce__`` payload) cannot run code. A file that does not fit that restricted format raises
    ``UntrustedStatePickleError`` naming ``--trust-legacy-state-pickle``; with ``trust_legacy_pickle=True`` it is
    loaded with ``weights_only=False`` after a warning (only for a state file you wrote yourself).
    """
    kwargs: dict[str, Any] = {"map_location": map_location}
    if mmap:
        kwargs["mmap"] = True
    try:
        if not hasattr(torch.serialization, "safe_globals"):
            return _load_torch24_checkpoint(path, map_location, mmap)
        # Torch's context adds by set union, then removes every supplied entry
        # on exit rather than restoring a snapshot. Do not hand it globals the
        # caller already registered, or exiting would revoke caller policy.
        existing_globals = set(torch.serialization.get_safe_globals())
        temporary_globals = [entry for entry in _numpy_safe_globals() if entry not in existing_globals]
        with torch.serialization.safe_globals(temporary_globals):
            return torch.load(path, weights_only=True, **kwargs)
    except pickle.UnpicklingError as exc:  # the restricted unpickler refused a global; truncation/OSError propagate as themselves
        if not trust_legacy_pickle:
            raise UntrustedStatePickleError(
                f"{path} cannot be loaded in the restricted (weights_only) format: {type(exc).__name__}: "
                f"{str(exc).splitlines()[0] if str(exc) else ''}. If you wrote this state yourself and it predates "
                f"the restricted format, load it once with --trust-legacy-state-pickle (this runs arbitrary pickled "
                f"code: never use it for a file from anyone else)."
            ) from exc
        safe_print(f"WARNING: loading {path} with full pickle (--trust-legacy-state-pickle); it can run arbitrary code.")
        return torch.load(path, weights_only=False, **kwargs)


def capture_rng_state() -> dict[str, Any]:
    """Capture Python, NumPy, Torch CPU, and (if active) Torch CUDA RNG states without initializing CUDA."""
    cuda_states: list[torch.Tensor] | None = None
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        cuda_states = [s.detach().cpu().to(torch.uint8) for s in torch.cuda.get_rng_state_all()]
    algorithm, keys, pos, has_gauss, cached_gauss = np.random.get_state()
    return {
        "python": random.getstate(),
        # Both old and new NumPy accept a list of uint32 keys in set_state().
        # Plain integers also round-trip through torch's restricted ZIP reader.
        "numpy": (algorithm, keys.tolist(), pos, has_gauss, cached_gauss),
        "torch_cpu": torch.get_rng_state().detach().cpu().to(torch.uint8),
        "torch_cuda": cuda_states,
    }


def restore_rng_state(rng_state: dict[str, Any]) -> None:
    """Restore Python, NumPy, Torch CPU, and (if saved & available) Torch CUDA RNG states."""
    if not isinstance(rng_state, dict):
        raise ValueError(f"Invalid rng_state payload: expected dict, got {type(rng_state).__name__}")

    if "python" in rng_state and rng_state["python"] is not None:
        random.setstate(rng_state["python"])
    if "numpy" in rng_state and rng_state["numpy"] is not None:
        np.random.set_state(rng_state["numpy"])
    if "torch_cpu" in rng_state and rng_state["torch_cpu"] is not None:
        cpu_state = rng_state["torch_cpu"]
        if not isinstance(cpu_state, torch.Tensor):
            cpu_state = torch.tensor(cpu_state, dtype=torch.uint8)
        torch.set_rng_state(cpu_state.to(device="cpu", dtype=torch.uint8))

    cuda_states = rng_state.get("torch_cuda")
    if cuda_states is not None and torch.cuda.is_available():
        num_devs = torch.cuda.device_count()
        if len(cuda_states) == num_devs:
            torch.cuda.set_rng_state_all(
                [s.to(device="cpu", dtype=torch.uint8) for s in cuda_states]
            )
        else:
            for dev_idx in range(min(len(cuda_states), num_devs)):
                torch.cuda.set_rng_state(
                    cuda_states[dev_idx].to(device="cpu", dtype=torch.uint8),
                    device=dev_idx,
                )


def _resolve_manifest_path(manifest_path: str | Path) -> Path:
    p = Path(manifest_path)
    return p / "manifest.json" if p.is_dir() else p


def _validate_manifest_tokenizer_consistency(
    manifest_path: Path,
    tokenizer_sha256: str,
) -> None:
    manifest = load_manifest(manifest_path)
    manifest_tok_sha = manifest.get("tokenizer_json_sha256")
    if manifest_tok_sha is not None and manifest_tok_sha != tokenizer_sha256:
        raise ValueError(
            f"Tokenizer SHA-256 does not match manifest {manifest_path}: "
            f"manifest={manifest_tok_sha}, tokenizer={tokenizer_sha256}"
        )


class NonFiniteStateError(ValueError):
    """Raised instead of saving a training state whose loss or weights are NaN/Inf."""


class ResumeMismatchError(ValueError):
    """Raised when a resume is started with settings that differ from the saved run."""


def _active_router_pi_integral_buffers(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Canonical-name mapping of active non-persistent PI router integral buffers (`_expert_load_integral`)."""
    raw = unwrap_model(model)
    active_ids: set[int] = set()
    for mod in raw.modules():
        if (
            int(getattr(mod, "num_experts", 1) or 1) > 1
            and getattr(mod, "exp_probs_b", None) is not None
            and getattr(mod, "router_bias_mode", "sign") == "pi"
        ):
            integ = getattr(mod, "_expert_load_integral", None)
            if isinstance(integ, torch.Tensor):
                active_ids.add(id(integ))
    if not active_ids:
        return {}
    return clean_state_dict({name: buf for name, buf in raw.named_buffers() if id(buf) in active_ids})


def extract_router_pi_integrals(model: torch.nn.Module, *, to_cpu: bool = True) -> dict[str, torch.Tensor]:
    """Clone active PI router integral buffers for resumable training-state persistence (kept out of save_pretrained)."""
    bufs = _active_router_pi_integral_buffers(model)
    if not bufs:
        return {}
    if to_cpu:
        return {k: v.detach().cpu().to(dtype=torch.float32).clone() for k, v in bufs.items()}
    return {k: v.detach().to(dtype=torch.float32).clone() for k, v in bufs.items()}


def load_router_pi_integrals(
    model: torch.nn.Module,
    saved_integrals: dict[str, torch.Tensor] | None,
) -> int:
    """Restore active PI router integral buffers from a training-state payload (backward-compatible no-op if absent)."""
    if not saved_integrals:
        return 0
    if not isinstance(saved_integrals, dict):
        raise ValueError(f"Invalid router_pi_integrals payload: expected dict, got {type(saved_integrals).__name__}")
    canonical_saved = clean_state_dict(saved_integrals)
    raw = unwrap_model(model)
    target_bufs = clean_state_dict(dict(raw.named_buffers()))
    missing = [k for k in canonical_saved if k not in target_bufs]
    if missing:
        raise ValueError(f"Saved router_pi_integrals key(s) missing from target model: {missing[:4]}")
    for k, src in canonical_saved.items():
        tgt = target_bufs[k]
        if not isinstance(src, torch.Tensor) or tuple(src.shape) != tuple(tgt.shape):
            raise ValueError(
                f"Saved router_pi_integrals tensor {k!r} shape mismatch: "
                f"got {tuple(src.shape) if isinstance(src, torch.Tensor) else type(src).__name__}, "
                f"expected {tuple(tgt.shape)}"
            )
        if not bool(torch.isfinite(src).all().item()):
            raise ValueError(f"Saved router_pi_integrals tensor {k!r} contains non-finite values")
    with torch.no_grad():
        for k, src in canonical_saved.items():
            tgt = target_bufs[k]
            tgt.copy_(src.to(device=tgt.device, dtype=tgt.dtype))
    return len(canonical_saved)


def find_non_finite_tensors(model: torch.nn.Module) -> list[str]:
    """Return the names of floating-point parameters/buffers that hold any NaN or Inf.

    One ``isfinite().all()`` reduction per tensor on its own device and a single host sync per device.
    Also checks active non-persistent PI router integral buffers (`_expert_load_integral`).
    """
    by_device: dict[torch.device, tuple[list[str], list[torch.Tensor]]] = {}
    items = list(unwrap_model(model).state_dict().items())
    for pi_name, pi_buf in _active_router_pi_integral_buffers(model).items():
        items.append((pi_name, pi_buf))
    for name, tensor in items:
        if tensor.is_meta:
            continue
        if tensor.is_floating_point() and tensor.numel() > 0:
            dev = tensor.device
            if dev not in by_device:
                by_device[dev] = ([], [])
            by_device[dev][0].append(_strip_orig_mod_key(name))
            by_device[dev][1].append(torch.isfinite(tensor).all())
    bad: list[str] = []
    for names, flags in by_device.values():
        ok = torch.stack(flags).cpu().tolist()
        bad.extend(name for name, good in zip(names, ok) if not good)
    return bad


def _fsync_dir(directory: Path) -> None:
    """Best-effort directory flush; unsupported FUSE mounts and Windows cannot promise power-loss durability."""
    if os.name != "posix":
        return
    try:
        fd = os.open(str(directory), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _portable_optimizer_state(value: Any) -> Any:
    """DirectML's opaque tensors otherwise serialize through a device-specific NumPy rebuilder."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu() if value.device.type == "privateuseone" else value
    if isinstance(value, dict):
        return {key: _portable_optimizer_state(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_portable_optimizer_state(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_portable_optimizer_state(item) for item in value)
    return value


def save_training_state(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: Any,
    step: int,
    tokens_seen: int,
    loader: Any,
    tokenizer_dir: str | Path,
    manifest_path: str | Path,
    extra: dict[str, Any] | None = None,
    *,
    require_finite: bool = True,
    rng_state: dict[str, Any] | None = None,
    stream_device_weights: bool = True,
) -> dict[str, Any]:
    """Atomically save complete resumable training state with SHA-256 integrity hashes.

    The payload is written to a same-directory temp file, flushed and fsynced, then renamed over ``path``.
    This protects against ordinary interrupted writes on filesystems with atomic rename; FUSE and Windows
    power-loss durability depends on the mounted filesystem and cannot be guaranteed here.
    With ``require_finite`` (default) a model holding any NaN/Inf weight raises
    ``NonFiniteStateError`` before anything is written, leaving the previous state in place.
    When rolling back a partial step, pass the RNG snapshot taken alongside the saved loader cursor.
    ``stream_device_weights`` (default) lets ``torch.save`` copy CUDA weights to the file one tensor at a time instead of
    first building a full host copy (see ``_model_state_for_save``); False restores the old full host copy.

    Returns a compact metadata summary dict.
    """
    ckpt_path = Path(path)
    if require_finite:
        bad = find_non_finite_tensors(model)
        if bad:
            raise NonFiniteStateError(
                f"Refusing to save non-finite model state to {ckpt_path} (step {int(step)}): "
                f"{len(bad)} tensor(s) hold NaN/Inf, e.g. {bad[:3]}. The previous state was left untouched."
            )
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    m_path = _resolve_manifest_path(manifest_path)

    tokenizer_sha256 = compute_tokenizer_sha256(tokenizer_dir)
    manifest_sha256 = compute_file_sha256(m_path)
    _validate_manifest_tokenizer_consistency(m_path, tokenizer_sha256)

    optimizer_state = optimizer.state_dict() if optimizer is not None else None
    if optimizer_state is not None and any(p.device.type == "privateuseone" for p in model.parameters()):
        optimizer_state = _portable_optimizer_state(optimizer_state)
    pi_integrals = extract_router_pi_integrals(model, to_cpu=True)
    payload: dict[str, Any] = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "tokenizer_sha256": tokenizer_sha256,
        "manifest_sha256": manifest_sha256,
        "model_state_dict": _model_state_for_save(model, stream_device_weights=stream_device_weights),
        "optimizer_state_dict": optimizer_state,
        "loader_state_dict": loader.state_dict() if loader is not None else None,
        "rng_state": capture_rng_state() if rng_state is None else rng_state,
        "extra": extra,
    }
    if pi_integrals:
        payload["router_pi_integrals"] = pi_integrals
    unloaded_idx = getattr(unwrap_model(model), "_unloaded_inactive_experts_active_idx", None)
    if unloaded_idx is not None:
        payload["unloaded_inactive_experts_active_idx"] = int(unloaded_idx)

    tmp_path = ckpt_path.with_name(f"{ckpt_path.name}.{os.getpid()}-{secrets.token_hex(4)}.tmp")
    created = False
    try:
        with tmp_path.open("xb") as f:
            created = True
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, ckpt_path)
        _fsync_dir(ckpt_path.parent)
    except BaseException:
        if created:
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise

    return {
        "path": str(ckpt_path.resolve()),
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "tokenizer_sha256": tokenizer_sha256,
        "manifest_sha256": manifest_sha256,
        "num_bytes": ckpt_path.stat().st_size,
    }


def _default_mmap() -> bool:
    """Map state files on resume by default everywhere except Windows (commit is charged for the whole mapping)."""
    return os.name != "nt"


def _preflight_resume_payload(ckpt: dict[str, Any], optimizer: Any | None, loader: Any | None) -> None:
    """Reject malformed required state before mutating the model, optimizer, loader or RNG."""
    version = ckpt.get("format_version", 1)  # oldest saved states predate the explicit version field
    if type(version) is not int or version != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(f"Unsupported training checkpoint format_version: {version!r}")
    for key in ("step", "tokens_seen"):
        value = ckpt.get(key)
        if type(value) is not int or value < 0:
            raise ValueError(f"Invalid checkpoint {key}: {value!r}")
    state = ckpt.get("model_state_dict")
    if not isinstance(state, dict) or not all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in state.items()):
        raise ValueError("Checkpoint has no valid model_state_dict")
    if optimizer is not None and not isinstance(ckpt.get("optimizer_state_dict"), dict):
        raise ValueError("Checkpoint has no valid optimizer_state_dict to restore")
    if loader is not None and not isinstance(ckpt.get("loader_state_dict"), dict):
        raise ValueError("Checkpoint has no valid loader_state_dict to restore")
    if ckpt.get("rng_state") is not None and not isinstance(ckpt["rng_state"], dict):
        raise ValueError("Checkpoint has invalid rng_state")


def load_training_state(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: Any | None = None,
    loader: Any | None = None,
    tokenizer_dir: str | Path | None = None,
    manifest_path: str | Path | None = None,
    *,
    strict: bool = True,
    restore_rng: bool = True,
    map_location: Any = "cpu",
    validate_extra: Callable[[dict[str, Any]], None] | None = None,
    trust_legacy_pickle: bool = False,
    mmap: bool | None = None,
) -> dict[str, Any]:
    """Validate tokenizer & manifest SHA-256 hashes and restore exact training state.

    ``mmap`` maps the state file instead of reading it into host RAM first (weights and optimizer moments of a
    large model otherwise sit in RAM twice while ``load_state_dict`` copies them). ``None`` (default) maps it
    except on Windows. There ``mmap=True`` works (``os.replace`` and ``unlink`` of a mapped state file succeed on
    torch 2.14, so the pointer update is not blocked) but the mapping is charged to the commit limit for the whole
    file when it is created, so it saves no commit, and any one surviving CPU tensor (CPU-resident optimizer state)
    keeps the whole file mapped. It stays available as an explicit ``mmap=True``. A file that cannot be mapped
    (not the zip format) is read normally. The loaded dict is released before returning.

    ``validate_extra`` (optional) is called with the saved ``extra`` dict after the hash checks and
    before the model, optimizer, loader or RNG are touched; raise from it to refuse the resume.

    The file is read with ``torch.load(weights_only=True)`` (see ``load_state_file``), so loading a state never runs
    pickled code; ``trust_legacy_pickle=True`` is the explicit, warned escape hatch for a state that does not fit.
    """
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Training checkpoint not found: {ckpt_path}")
    if tokenizer_dir is None:
        raise ValueError("tokenizer_dir is required to verify tokenizer SHA-256 on restore.")
    if manifest_path is None:
        raise ValueError("manifest_path is required to verify manifest SHA-256 on restore.")

    m_path = _resolve_manifest_path(manifest_path)
    actual_tokenizer_sha256 = compute_tokenizer_sha256(tokenizer_dir)
    actual_manifest_sha256 = compute_file_sha256(m_path)

    # torch.load does not establish that every tensor ZIP record still matches its stored CRC.
    # Stream all records before any target state is changed; this does not mmap the file.
    import zipfile

    if zipfile.is_zipfile(ckpt_path) and not _state_zip_readable(ckpt_path):
        raise ValueError(f"Training checkpoint ZIP record CRC failed: {ckpt_path}")

    use_mmap = _default_mmap() if mmap is None else bool(mmap)
    try:
        ckpt = load_state_file(
            ckpt_path, map_location=map_location, mmap=use_mmap, trust_legacy_pickle=trust_legacy_pickle
        )
    except RuntimeError as exc:
        if not (use_mmap and "mmap" in str(exc).lower()):
            raise
        ckpt = load_state_file(  # torch refuses to map a file that is not in the zip format
            ckpt_path, map_location=map_location, mmap=False, trust_legacy_pickle=trust_legacy_pickle
        )
    if not isinstance(ckpt, dict):
        raise ValueError(f"Invalid checkpoint object in {ckpt_path}: expected dict")
    _preflight_resume_payload(ckpt, optimizer, loader)

    saved_tokenizer_sha256 = ckpt.get("tokenizer_sha256")
    if saved_tokenizer_sha256 != actual_tokenizer_sha256:
        raise ValueError(
            f"Tokenizer SHA-256 mismatch when restoring {ckpt_path}: "
            f"checkpoint={saved_tokenizer_sha256}, current={actual_tokenizer_sha256}"
        )

    saved_manifest_sha256 = ckpt.get("manifest_sha256")
    if saved_manifest_sha256 != actual_manifest_sha256:
        raise ValueError(
            f"Manifest SHA-256 mismatch when restoring {ckpt_path}: "
            f"checkpoint={saved_manifest_sha256}, current={actual_manifest_sha256}"
        )

    _validate_manifest_tokenizer_consistency(m_path, actual_tokenizer_sha256)

    if validate_extra is not None:
        validate_extra(ckpt.get("extra") or {})

    saved_unloaded_idx = ckpt.get("unloaded_inactive_experts_active_idx")
    cur_unloaded_idx = getattr(unwrap_model(model), "_unloaded_inactive_experts_active_idx", None)
    if saved_unloaded_idx is not None and saved_unloaded_idx != cur_unloaded_idx:
        raise ValueError(
            f"Unloaded inactive expert mismatch when restoring {ckpt_path}: "
            f"checkpoint={saved_unloaded_idx!r}, current={cur_unloaded_idx!r}"
        )
    if cur_unloaded_idx is not None and saved_unloaded_idx is None:
        raise ValueError(
            f"Checkpoint {ckpt_path} does not record unloaded_inactive_experts_active_idx, "
            f"cannot safely resume into lazy unloaded-expert model (active_idx={cur_unloaded_idx})."
        )
    load_clean_model_state_dict(model, ckpt["model_state_dict"], strict=strict)
    load_router_pi_integrals(model, ckpt.get("router_pi_integrals"))

    if optimizer is not None:
        opt_sd = ckpt.get("optimizer_state_dict")
        if opt_sd is None:
            raise ValueError(f"Checkpoint {ckpt_path} has no optimizer_state_dict to restore.")
        # With mmap on (the Linux default) Optimizer.load_state_dict keeps the mmap-backed tensors (MAP_PRIVATE) as the
        # state of CPU-resident parameters (the Engram table), because .to() is a no-op for them. That is safe only
        # because no state file is ever rewritten in place (_link_or_copy writes a temp file and os.replace()s it);
        # truncating or overwriting a state file that a live run loaded would SIGBUS the process on its next page-in.
        optimizer.load_state_dict(opt_sd)

    if loader is not None:
        loader_sd = ckpt.get("loader_state_dict")
        if loader_sd is None:
            raise ValueError(f"Checkpoint {ckpt_path} has no loader_state_dict to restore.")
        loader.load_state_dict(loader_sd)

    if restore_rng and ckpt.get("rng_state") is not None:
        restore_rng_state(ckpt["rng_state"])

    result = {
        "format_version": int(ckpt.get("format_version", 1)),
        "step": int(ckpt["step"]),
        "tokens_seen": int(ckpt["tokens_seen"]),
        "tokenizer_sha256": saved_tokenizer_sha256,
        "manifest_sha256": saved_manifest_sha256,
        "extra": ckpt.get("extra"),
    }
    del ckpt  # drop the weights now (with mmap this unmaps them) instead of when the caller's frame ends
    return result


def validate_resume_config(
    saved: dict[str, Any] | None,
    current: dict[str, Any],
    *,
    allow_mismatch: bool = False,
) -> list[str]:
    """Compare the run settings stored in a state with the settings of the resuming run.

    Only keys present in both are compared, at every nesting level (states written before a key existed skip it). Returns the
    list of human-readable differences; raises ``ResumeMismatchError`` when there are any and
    ``allow_mismatch`` is False.
    """
    diffs: list[str] = []

    def compare(saved_map: dict[str, Any], current_map: dict[str, Any], prefix: str) -> None:
        for key in sorted(set(saved_map) & set(current_map)):
            a, b = saved_map[key], current_map[key]
            if isinstance(a, dict) and isinstance(b, dict):
                compare(a, b, f"{prefix}{key}.")  # nested settings (e.g. "architecture") skip missing keys too
            elif a != b:
                diffs.append(f"{prefix}{key}: saved={a!r}, now={b!r}")

    compare(saved or {}, current, "")
    if diffs and not allow_mismatch:
        raise ResumeMismatchError(
            "Resume arguments differ from the saved run (" + "; ".join(diffs) + "). "
            "Restart with the original arguments, or pass --allow-resume-mismatch to continue anyway "
            "(the schedule and data order will not match the original run)."
        )
    return diffs


def append_jsonl(path: str | Path, record: dict[str, Any]) -> None:
    """Append one JSON record as a line and flush it to the OS (one open/close per call)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(record, separators=(",", ":")) + "\n")
        f.flush()


_MILESTONE_TAG_RE = re.compile(r"[^A-Za-z0-9_.-]+")

RUNS_DIRNAME = "runs"
RUN_JSON_NAME = "run.json"
LATEST_JSON_NAME = "latest.json"
RUN_LAYOUT_VERSION = 1


def new_run_id(now: datetime | None = None) -> str:
    """A new run id: UTC timestamp to the second plus four random hex digits, e.g. ``20261128T071233-a3f9``.

    Ids sort by creation time (to the second). The suffix only keeps two runs started in the same second
    apart; ``CheckpointRotator.begin_run`` draws another id if the directory already exists.
    """
    stamp = (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%S")
    return f"{stamp}-{secrets.token_hex(2)}"


def safe_print(message: str) -> None:
    """Print a status line; best effort: a closed or broken stdout must never end or mask a training run.

    The one shared helper (``train_lm`` imports it); a test that wants to break stdout patches ``print`` here.
    """
    try:
        print(message, flush=True)
    except Exception:  # noqa: BLE001 - reporting must not take the run down
        pass


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Write ``payload`` to ``path`` through a unique, fsynced temp file and a rename. Raises ``OSError``."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}-{secrets.token_hex(4)}.tmp")
    created = False
    try:
        with tmp.open("x", encoding="utf-8", newline="\n") as f:
            created = True
            f.write(json.dumps(payload, indent=2) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if created:
            try:
                tmp.unlink()
            except OSError:
                pass
        raise
    _fsync_dir(path.parent)


def run_states(run_dir: str | Path, suffix: str = ".pt") -> list[tuple[int, Path]]:
    """Rolling states ``state.stepNNNNNNNNN<suffix>`` directly inside one run directory, lowest step first."""
    pattern = re.compile(r"state\.step(\d+)" + re.escape(suffix) + r"$")
    found: list[tuple[int, Path]] = []
    directory = Path(run_dir)
    if directory.is_dir():
        for entry in directory.iterdir():
            m = pattern.match(entry.name)
            if m and entry.is_file():
                found.append((int(m.group(1)), entry))
    return sorted(found)


def _is_confined_relative(raw: str) -> bool:
    """Lexical test: a plain relative path whose segments (split on / and \\) are not empty-rooted, ``..`` or drive-like."""
    if not raw or raw[0] in "/\\" or ":" in raw or "\x00" in raw:
        return False
    return all(part not in ("..",) for part in re.split(r"[\\/]", raw))


def _unresolved_latest_hint(root: Path) -> str:
    """`` (it was branching from <file> at step N)`` read from a latest.json that records an unfinished branch."""
    try:
        raw = json.loads((root / LATEST_JSON_NAME).read_text(encoding="utf-8"))
        parent_file = raw.get("parent_file")
        if isinstance(parent_file, str):
            return f" (it was branching from {parent_file} at step {raw.get('step')})"
    except (OSError, ValueError, AttributeError):
        pass
    return ""


def read_latest(root: str | Path) -> dict[str, Any] | None:
    """Return ``latest.json`` of a state directory with ``path`` made absolute, or None if absent/unreadable."""
    root_path = Path(root)
    try:
        loaded = json.loads((root_path / LATEST_JSON_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(loaded, dict) or not isinstance(loaded.get("path"), str):
        return None
    raw = loaded["path"]
    if not _is_confined_relative(raw):
        # An absolute, UNC, drive or '..' target could point outside the state root (and, on Windows, probing a UNC
        # path leaks credentials), so latest.json is treated as absent. Checked before any filesystem call.
        return None
    loaded["path"] = str(root_path / raw)
    return loaded


def existing_state_artifacts(state_path: str | Path) -> list[str]:
    """Names of training-state files already present next to ``state_path`` (empty list: none).

    Looks for ``runs/`` with anything in it, the plain state file, ``latest.json``, files of the older flat
    layout (``<stem>.stepN<suffix>``, ``<stem>.milestone-*<suffix>``, any other ``<stem>.*<suffix>``) and a
    ``superseded/`` directory. Read-only.
    """
    plain = Path(state_path)
    root = plain.parent
    if not root.is_dir():
        return []
    found: list[str] = []
    runs = root / RUNS_DIRNAME
    if runs.is_dir() and any(runs.iterdir()):
        found.append(f"{RUNS_DIRNAME}/")
    if (root / "superseded").is_dir():
        found.append("superseded/")
    flat = re.compile(re.escape(plain.stem) + r"\..+" + re.escape(plain.suffix) + r"$")
    for entry in sorted(root.iterdir()):
        if entry.is_file() and (entry.name in (plain.name, LATEST_JSON_NAME) or flat.match(entry.name)):
            found.append(entry.name)
    return found


def resolve_resume_target(spec: str | Path, state_path: str | Path) -> Path:
    """Turn a ``--resume-state`` value into the state file to load. Read-only; raises ``FileNotFoundError``.

    ``spec`` is one of:
      - ``latest``: the file named by ``latest.json`` next to ``state_path``; if there is no usable
        ``latest.json`` (a directory written by the older flat layout), the plain ``state_path`` itself;
      - a run directory (``<out>/runs/<run_id>``): its rolling state with the highest step;
      - a state file: a rolling state, a milestone, the plain ``training_state.pt``, or a file of the older
        flat layout.
    """
    plain = Path(state_path)
    root = plain.parent
    if str(spec) == "latest":
        latest = read_latest(root)
        if latest is None and (root / LATEST_JSON_NAME).is_file():
            hint = _unresolved_latest_hint(root)
            raise ValueError(
                f"--resume-state latest: {root / LATEST_JSON_NAME} exists but names no usable state (an unreadable "
                f"file, a path outside the state directory, or a branch from another directory whose pointer copy "
                f"did not complete){hint}. Falling back to {plain.name} could resume the wrong trajectory, so pass "
                f"the state file you mean explicitly."
            )
        named = Path(latest["path"]) if latest is not None and Path(latest["path"]).is_file() else None
        if named is None:
            if plain.is_file():
                named_run_id = latest.get("run_id") if latest is not None else None
                if named_run_id is not None:
                    # latest.json names a state that is gone: the plain file is only acceptable if it belongs to the
                    # same run, as in the branch below. Otherwise it could be another trajectory's pointer.
                    pointer_run_id, pointer_step = _state_identity(plain, root)
                    if pointer_run_id != named_run_id:
                        raise ValueError(
                            f"--resume-state latest: {root / LATEST_JSON_NAME} names run {named_run_id!r} (step "
                            f"{latest.get('step')}) but its file {latest['path']} is missing, and {plain.name} holds "
                            f"{'run ' + repr(pointer_run_id) if pointer_run_id else 'a state of unknown run'}"
                            f"{'' if pointer_step is None else f' (step {pointer_step})'}. Falling back to it could "
                            f"resume the wrong trajectory, so pass the state file you mean explicitly."
                        )
                return plain
            raise FileNotFoundError(
                f"--resume-state latest: neither {root / LATEST_JSON_NAME} (naming an existing file) nor {plain} exists."
            )
        if plain.is_file():
            try:
                same_as_named = _same_content(named, plain)
            except OSError:
                same_as_named = False
            if not same_as_named:
                # latest.json and the pointer are written one after the other; if one write failed they differ.
                # Only prefer the pointer when it belongs to the same run and holds a strictly newer step, so
                # `latest` never jumps back to a higher-step abandoned run after branching or --new-run.
                pointer_run_id, pointer_step = _state_identity(plain, root)
                named_run_id = latest.get("run_id")
                named_step = latest.get("step") if isinstance(latest.get("step"), int) else _state_step(named, root)
                same_run = (named_run_id is None) or (pointer_run_id == named_run_id)
                if same_run and pointer_step is not None and (named_step is None or pointer_step > named_step):
                    return plain
        return named
    target = Path(spec)
    if target.is_dir():
        states = run_states(target, plain.suffix)
        if not states:
            raise FileNotFoundError(
                f"--resume-state {target} is a directory without a state.stepNNNNNNNNN{plain.suffix} file. Pass a run "
                f"directory ({root / RUNS_DIRNAME / '<run_id>'}), a state file, or 'latest'."
            )
        return states[-1][1]
    if target.is_file():
        return target
    raise FileNotFoundError(f"--resume-state {target}: no such state file or run directory.")


def _is_same_file(a: Path, b: Path) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def _run_state_files(root: Path, suffix: str = ".pt") -> list[Path]:
    """Every rolling state and milestone inside ``<root>/runs/*/`` (read-only; empty if there is none)."""
    found: list[Path] = []
    runs = root / RUNS_DIRNAME
    try:
        run_dirs = [d for d in runs.iterdir() if d.is_dir()] if runs.is_dir() else []
        for run_dir in run_dirs:
            for entry in run_dir.iterdir():
                if entry.is_file() and entry.suffix == suffix and (
                    entry.name.startswith("state.step") or entry.name.startswith("milestone-")
                ):
                    found.append(entry)
    except OSError:
        pass
    return found


def _state_identity(path: Path, root: Path) -> tuple[str | None, int | None]:
    """``(run_id, step)`` held by a state file: matched against rolling run files first, else read from disk.

    Returns ``(None, None)`` when unreadable. Read-only.
    """
    pattern = re.compile(r"state\.step(\d+)" + re.escape(path.suffix) + r"$")
    try:
        size = path.stat().st_size
        for entry in _run_state_files(root, path.suffix):
            m = pattern.match(entry.name)
            if m and entry.stat().st_size == size and _same_content(entry, path):  # size first: no hashing on a mismatch
                return entry.parent.name, int(m.group(1))
    except OSError:
        pass
    try:
        loaded = load_state_file(path, map_location="cpu", mmap=True)
        if not isinstance(loaded, dict):
            return None, None
        step = loaded.get("step")
        extra = loaded.get("extra")
        run_id = extra.get("run_id") if isinstance(extra, dict) else None
        return (
            run_id if isinstance(run_id, str) else None,
            int(step) if isinstance(step, int) else None,
        )
    except Exception:  # noqa: BLE001 - unreadable state: unknown identity
        return None, None


def _state_step(path: Path, root: Path) -> int | None:
    """Step held by a state file: from a same-content rolling state of some run, else read from the file.

    Returns None if it cannot be determined. Read-only.
    """
    return _state_identity(path, root)[1]


def resume_parent_file(resume_file: str | Path, state_path: str | Path, run_id: str | None) -> dict[str, str]:
    """The ``file`` (and, when needed, ``file_sha256``) to record as the parent of a resumed run.

    The plain ``training_state.pt`` is only a pointer that the next save re-points, so when
    ``resume_file`` is that pointer (same file, or an identical copy) the real file is recorded: the
    rolling state or milestone of run ``run_id`` (or a flat-layout state next to it) it equals. If there is none, the resolved pointer
    path is recorded together with the SHA-256 of its bytes. Any other ``resume_file`` is recorded as
    its resolved path. Read-only.
    """
    resume = Path(resume_file)
    plain = Path(state_path)
    resolved = resume.resolve()
    if not _is_same_file(resume, plain):
        return {"file": str(resolved)}
    if run_id:
        candidates = [p for p in _run_state_files(plain.parent, plain.suffix) if p.parent.name == run_id]
        for candidate in sorted(candidates, key=lambda c: (not c.name.startswith("state.step"), c.name)):
            try:
                if _same_content(candidate, resume):
                    return {"file": str(candidate.resolve())}
            except OSError:
                continue
    # A state of the older flat layout that the pointer duplicates (``<stem>.stepN<suffix>`` and the like).
    try:
        flat = sorted(
            e for e in plain.parent.iterdir()
            if e.is_file() and e.name != plain.name and e.name.startswith(plain.stem + ".") and e.suffix == plain.suffix
        )
    except OSError:
        flat = []
    for candidate in flat:
        try:
            if _same_content(candidate, resume):
                return {"file": str(candidate.resolve())}
        except OSError:
            continue
    return {"file": str(resolved), "file_sha256": compute_file_sha256(resume)}


def _same_content(a: Path, b: Path) -> bool:
    """True if two paths are the same file (hard links) or hold identical bytes (size, then SHA-256)."""
    try:
        if os.path.samefile(a, b):
            return True
    except OSError:
        pass
    if a.stat().st_size != b.stat().st_size:
        return False
    return compute_file_sha256(a) == compute_file_sha256(b)


_PROCESS_START = time.time()  # orphaned temp files must be older than this to be swept
_TMP_TAIL = r"\.(\d+)-([0-9a-f]{8})\.tmp$"  # what every temp name of this module ends in: ``.<pid>-<8 hex>.tmp``
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")

# Limit of the link checks below (sweep and prune): they are check-then-delete. Windows has no handle-relative
# delete, so a directory swapped for a junction between the check and the unlink is not detected. The damage is
# bounded: only a file whose name matches this module's own temp or state-file pattern can be removed, and only
# by a process that already has write access to the state root.


def _norm_id(run_id: str) -> str:
    """Comparison key of a run id: NTFS treats case and trailing dots/spaces as the same directory name."""
    return os.path.normcase(run_id).rstrip(" .")


def _is_link_or_reparse(path: Path) -> bool:
    """True for a symlink, a Windows junction or any other reparse point; also True when it cannot be examined."""
    try:
        st = os.lstat(path)
    except OSError:
        return True
    if stat.S_ISLNK(st.st_mode):
        return True
    reparse = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    return bool(getattr(st, "st_file_attributes", 0) & reparse)


def _is_real_dir_within(path: Path, base_resolved: Path) -> bool:
    """A directory that is not a link and whose fully resolved path lies inside ``base_resolved``."""
    try:
        if _is_link_or_reparse(path) or not stat.S_ISDIR(os.lstat(path).st_mode):
            return False
        return path.resolve(strict=True).is_relative_to(base_resolved)
    except (OSError, RuntimeError, ValueError):
        return False


def _is_regular_file_within(path: Path, base_resolved: Path) -> bool:
    """A regular file that is not a link and whose fully resolved path lies inside ``base_resolved``."""
    try:
        if _is_link_or_reparse(path) or not stat.S_ISREG(os.lstat(path).st_mode):
            return False
        return path.resolve(strict=True).is_relative_to(base_resolved)
    except (OSError, RuntimeError, ValueError):
        return False


def _pid_alive(pid: int) -> bool:
    """Whether process ``pid`` may still be running. Errs towards True (a live writer's temp file is never swept)."""
    if pid == os.getpid():
        return True
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.OpenProcess.restype = ctypes.c_void_p
            handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
            if not handle:
                return ctypes.get_last_error() != 87  # ERROR_INVALID_PARAMETER: no such process
            try:
                code = ctypes.c_ulong()
                if not kernel32.GetExitCodeProcess(ctypes.c_void_p(handle), ctypes.byref(code)):
                    return True
                return code.value == 259  # STILL_ACTIVE
            finally:
                kernel32.CloseHandle(ctypes.c_void_p(handle))
        except Exception:  # noqa: BLE001 - cannot tell: keep the file
            return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return True


def _state_zip_readable(path: Path) -> bool:
    """Stream and CRC-check every ZIP record before trusting or pruning a saved state.

    ZIP CRC is an accidental-corruption check, not a cryptographic authenticity guarantee.
    """
    import zipfile

    try:
        with zipfile.ZipFile(path) as archive:
            names = [n for n in archive.namelist() if n == "data.pkl" or n.endswith("/data.pkl")]
            if len(names) != 1:
                return False
            return archive.testzip() is None
    except (OSError, zipfile.BadZipFile, EOFError, ValueError, RuntimeError):
        return False


class CheckpointRotator:
    """Training-state saves of one trajectory (one ``run_id``), kept in that run's own directory.

    Layout for ``state_path = <root>/training_state.pt``:
      - ``<root>/runs/<run_id>/state.step000001234.pt``: rolling saves; only the newest ``keep_last``
        written by this object are kept.
      - ``<root>/runs/<run_id>/milestone-<tag>.pt``: milestones; write-once, never deleted here.
      - ``<root>/runs/<run_id>/run.json``: run id, creation time, ``parent`` and the caller's ``run_meta``.
      - ``<root>/training_state.pt`` and ``<root>/latest.json``: pointer to the newest state of the run
        that saved last (``latest.json`` holds ``run_id``, ``step``, ``path``). A convenience copy: the
        file in the run directory is the durable one.

    Run identity: one object is one trajectory. A fresh run and every resume construct a new object and
    so get a new ``run_id`` and a new, empty directory (``begin_run`` refuses to adopt an existing one).
    A resume passes ``parent = {"run_id", "step", "file"}`` naming the state it continues from; it is
    written to ``run.json`` and into the ``extra`` of every state saved (keys ``run_id`` and ``parent``).

    What is written where: state files, milestones and ``run.json`` are created only inside
    ``runs/<run_id>/``, and rotation deletes only rolling files that this object itself wrote. Outside
    that directory the only paths ever written are the pointer pair above (and their ``.tmp`` files).
    Files of other runs and of the older flat layout (``training_state.stepN.pt``,
    ``training_state.milestone-*.pt``, ``superseded/``) are never deleted, overwritten or moved. One
    exception keeps data rather than removing it: a plain ``training_state.pt`` that is not known to be
    a duplicate (a single hard link, and no ``latest.json`` naming another existing file of the same
    size) is renamed to ``training_state.preserved-<utc>-<hex>.pt`` before the pointer is replaced.

    Hard links are used for the pointer and for milestones where the filesystem allows (NTFS, ext4), so
    they cost no extra disk; otherwise they are fsynced copies. Each state is written through
    ``save_training_state`` (temp file, fsync, atomic rename); a failed or refused save leaves every
    existing state as it was.

    Housekeeping (both confined to the state root; nothing is ever followed through a symlink or junction):
      - ``sweep_orphans`` (default on): ``begin_run`` removes temp files (``<name>.<pid>-<8 hex>.tmp`` of this module's
        own file names) that a hard-killed process left in the state root, this run's directory and the parent
        run's directory, when they are older than this process and their writer pid is gone.
      - ``prune_parent_states=K`` (default off): after this run has saved a state and moved the pointer, the rolling
        states of the runs this one resumed from (the ``parent`` chain) are deleted except the newest ``K`` of the
        whole chain (this run's included). Milestones, ``run.json`` and every other file are never touched.

    Ownership/threading: holds its paths, the list of rolling files it wrote (in save order) and the
    step the pointer holds. Copying or sharing an object between processes is not supported; one writer
    per run directory; not thread-safe.
    """

    def __init__(
        self,
        state_path: str | Path,
        keep_last: int = 2,
        *,
        run_id: str | None = None,
        parent: dict[str, Any] | None = None,
        run_meta: dict[str, Any] | None = None,
        sweep_orphans: bool = True,
        prune_parent_states: int | None = None,
    ) -> None:
        if keep_last < 1:
            raise ValueError(f"keep_last must be >= 1, got {keep_last}")
        if prune_parent_states is not None and int(prune_parent_states) < 1:
            raise ValueError(f"prune_parent_states must be >= 1 or None, got {prune_parent_states}")
        if run_id is not None and (not run_id or _MILESTONE_TAG_RE.search(run_id) or run_id in (".", "..")):
            raise ValueError(f"run_id may only hold letters, digits, '_', '.' and '-', got {run_id!r}")
        if parent is not None and not {"run_id", "step", "file"} <= set(parent):
            raise ValueError(f"parent needs the keys run_id, step and file, got {sorted(parent)}")
        self.state_path = Path(state_path)
        self.keep_last = int(keep_last)
        self._stem = self.state_path.stem
        self._suffix = self.state_path.suffix
        self._explicit_run_id = run_id is not None
        self._run_id = run_id if run_id is not None else new_run_id()
        self.parent: dict[str, Any] | None = (
            None
            if parent is None
            else {
                "run_id": parent["run_id"],
                "step": int(parent["step"]),
                "file": str(parent["file"]),
                **({"file_sha256": str(parent["file_sha256"])} if parent.get("file_sha256") else {}),
            }
        )
        self._run_meta = dict(run_meta or {})
        self._sweep_orphans = bool(sweep_orphans)
        self._prune_parent_states = None if prune_parent_states is None else int(prune_parent_states)
        self._begun = False
        # Rolling files written by this object, oldest save first: the only files rotation may delete.
        self._rolling: list[Path] = []
        # Step held by the plain ``state_path`` when this object wrote it (None otherwise).
        self._latest_step: int | None = None
        # (size, mtime_ns) of the plain ``state_path`` right after this object wrote it: a pointer that still
        # has that stamp is a copy of a state this object saved, whatever latest.json says.
        self._pointer_stamp: tuple[int, int] | None = None
        # The state file that copy was made from (resolved path); see ``point_latest_at``.
        self._pointer_src: Path | None = None
        # Rotated-out rolling files that could not be deleted yet; retried on every later save.
        self._undeleted: list[Path] = []

    @property
    def run_id(self) -> str:
        """This trajectory's id. Final once ``begin_run`` has returned (it may redraw a colliding id)."""
        return self._run_id

    @property
    def root(self) -> Path:
        return self.state_path.parent

    @property
    def runs_dir(self) -> Path:
        return self.root / RUNS_DIRNAME

    @property
    def run_dir(self) -> Path:
        return self.runs_dir / self._run_id

    @property
    def latest_json_path(self) -> Path:
        return self.root / LATEST_JSON_NAME

    def step_path(self, step: int) -> Path:
        return self.run_dir / f"state.step{int(step):09d}{self._suffix}"

    def milestone_path(self, tag: str) -> Path:
        clean = _MILESTONE_TAG_RE.sub("-", str(tag)).strip("-") or "milestone"
        return self.run_dir / f"milestone-{clean}{self._suffix}"

    def rolling_states(self) -> list[tuple[int, Path]]:
        """Rolling states present in this run's directory, lowest step first."""
        return run_states(self.run_dir, self._suffix)

    def rotation_summary(self) -> dict[str, Any]:
        """Read-only summary of rolling states in this run directory (zero ``.pt`` opens, zero ``mmap``)."""
        states = self.rolling_states()
        return {
            "run_dir": self.run_dir.name,
            "keep_last": self.keep_last,
            "rolling_count": len(states),
            "steps": [s for s, _ in states],
            "latest_step": states[-1][0] if states else None,
        }

    def begin_run(self) -> Path:
        """Create this run's directory and ``run.json`` (idempotent); return the directory.

        The directory must not exist yet: a generated id is redrawn on a collision, an explicit
        ``run_id`` that already has a directory raises ``FileExistsError``. Raises ``OSError`` if the
        directory or ``run.json`` cannot be written. Nothing outside ``runs/<run_id>/`` is touched.
        """
        if self._begun:
            return self.run_dir
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        for attempt in range(16):
            try:
                self.run_dir.mkdir()
                break
            except FileExistsError:
                if self._explicit_run_id or attempt == 15:
                    raise FileExistsError(
                        f"Run directory {self.run_dir} already exists; a run never reuses another run's directory."
                    ) from None
                self._run_id = new_run_id()
        try:
            _write_json_atomic(
                self.run_dir / RUN_JSON_NAME,
                {
                    "layout_version": RUN_LAYOUT_VERSION,
                    "run_id": self._run_id,
                    "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "parent": self.parent,
                    "keep_last": self.keep_last,
                    **self._run_meta,
                },
            )
        except BaseException:
            try:
                self.run_dir.rmdir()
            except OSError:
                pass
            raise
        _fsync_dir(self.runs_dir)
        self._begun = True
        if self._sweep_orphans:
            try:
                self.sweep_orphan_tmp()
            except Exception as exc:  # noqa: BLE001 - housekeeping must never stop a run from starting
                safe_print(f"WARNING: orphaned temp file sweep failed: {type(exc).__name__}: {exc}")
        return self.run_dir

    def _run_dir_for(self, run_id: Any) -> Path | None:
        """``runs/<run_id>`` if the id is a plain directory name that resolves to exactly that child of ``runs/``.

        Rejects ids that are not letters, digits, ``_``, ``.``, ``-``, ``.``/``..``, or that do not round-trip through
        ``resolve()`` (a case or trailing-dot alias such as ``RUNB-0001`` or ``runb-0001.`` names the same NTFS
        directory under another spelling) or that resolve outside ``runs/``. Does not require the directory to exist.
        """
        if not isinstance(run_id, str) or not _RUN_ID_RE.match(run_id) or run_id in (".", ".."):
            return None
        directory = self.runs_dir / run_id
        try:
            resolved = directory.resolve()
            runs_resolved = self.runs_dir.resolve()
        except (OSError, RuntimeError):
            return None
        if resolved.parent != runs_resolved or resolved.name != run_id:
            return None
        return directory

    def _ancestor_run_ids(self) -> list[str]:
        """Run ids of the ``parent`` chain, nearest first, as far as their ``run.json`` files inside this root lead.

        Ids are compared by ``_norm_id`` (case, trailing dots and spaces), so no alias of this run's own id, or of one
        already seen, enters the chain.
        """
        ids: list[str] = []
        seen = {_norm_id(self._run_id)}
        current = self.parent["run_id"] if self.parent else None
        root_resolved = self.root.resolve()
        while isinstance(current, str) and self._run_dir_for(current) is not None \
                and _norm_id(current) not in seen and len(ids) < 10000:
            seen.add(_norm_id(current))
            ids.append(current)
            run_json = self.runs_dir / current / RUN_JSON_NAME
            nxt = None
            if _is_regular_file_within(run_json, root_resolved):
                try:
                    meta = json.loads(run_json.read_text(encoding="utf-8"))
                    parent = meta.get("parent") if isinstance(meta, dict) else None
                    nxt = parent.get("run_id") if isinstance(parent, dict) else None
                except (OSError, ValueError):
                    nxt = None
            current = nxt
        return ids

    def sweep_orphan_tmp(self, *, before: float | None = None) -> list[Path]:
        """Delete temp files a hard-killed process left behind; return the paths removed.

        Candidates are files directly inside the state root, this run's directory and the parent run's directory
        whose whole name is one of this module's own (``<state or pointer file name>.<pid>-<8 hex>.tmp``), that are
        regular files (not links), were last modified before ``before`` (default: this process's start) and whose
        writer pid is not running. A directory that is a symlink or junction, or resolves outside the state root,
        is skipped, so nothing outside the root can be deleted. Individual failures are skipped.
        """
        cutoff = _PROCESS_START if before is None else float(before)
        root = self.root
        if not root.is_dir():
            return []
        root_resolved = root.resolve()
        suffix = re.escape(self._suffix)
        root_re = re.compile("^(?:" + re.escape(self.state_path.name) + "|" + re.escape(LATEST_JSON_NAME) + ")" + _TMP_TAIL)
        run_re = re.compile(
            "^(?:state\\.step\\d+" + suffix + "|milestone-[A-Za-z0-9_.-]+" + suffix + "|" + re.escape(RUN_JSON_NAME) + ")"
            + _TMP_TAIL
        )
        targets: list[tuple[Path, re.Pattern[str]]] = [(root, root_re)]
        if _is_real_dir_within(self.runs_dir, root_resolved):
            run_ids = [self._run_id] + ([self.parent["run_id"]] if self.parent else [])
            for rid in dict.fromkeys(run_ids):
                directory = self._run_dir_for(rid)
                if directory is not None:
                    targets.append((directory, run_re))
        removed: list[Path] = []
        for directory, pattern in targets:
            if directory != root and not _is_real_dir_within(directory, root_resolved):
                continue
            try:
                entries = list(directory.iterdir())
            except OSError:
                continue
            for entry in entries:
                m = pattern.match(entry.name)
                if m is None or not _is_regular_file_within(entry, root_resolved):
                    continue
                try:
                    if os.lstat(entry).st_mtime >= cutoff or _pid_alive(int(m.group(1))):
                        continue
                    entry.unlink()
                except (OSError, ValueError):
                    continue
                removed.append(entry)
                safe_print(f"NOTE: removed orphaned temp file {entry} left by an interrupted save.")
        return removed

    def prune_ancestor_states(self, keep_newest: int) -> list[Path]:
        """Delete rolling states of the runs this one resumed from, keeping the newest ``keep_newest`` of the chain.

        The chain is this run, its parent, the parent's parent and so on (``run.json`` ``parent.run_id``, only runs
        whose directory is inside this root). Recency is: this run before its parent before the grandparent, and
        by step (higher first) inside one run, so a resume from an older step is not mistaken for old data.
        This run's own states are counted but never deleted here (``keep_last`` rotation owns them); only files
        named ``state.stepNNNNNNNNN<suffix>`` that are regular, non-link files directly inside ``runs/<id>/`` of an
        ancestor are removed. Milestones, ``run.json`` and anything else stay. Returns the paths removed.
        """
        keep_newest = int(keep_newest)
        if keep_newest < 1:
            raise ValueError(f"keep_newest must be >= 1, got {keep_newest}")
        root_resolved = self.root.resolve()
        if not _is_real_dir_within(self.runs_dir, root_resolved):
            return []
        runs_resolved = self.runs_dir.resolve()
        name_re = re.compile(r"^state\.step\d+" + re.escape(self._suffix) + "$")

        own_resolved = self.run_dir.resolve()
        own_files = [path for _, path in run_states(self.run_dir, self._suffix)]

        def states_of(run_id: str) -> list[Path]:
            directory = self.run_dir if run_id == self._run_id else self._run_dir_for(run_id)
            if directory is None or not _is_real_dir_within(directory, runs_resolved):
                return []
            return [
                path for _, path in sorted(run_states(directory, self._suffix), reverse=True)
                if name_re.match(path.name) and _is_regular_file_within(path, runs_resolved)
            ]

        ordered: list[tuple[bool, Path]] = [(False, p) for p in states_of(self._run_id)]
        for rid in self._ancestor_run_ids():
            ordered.extend((True, p) for p in states_of(rid))
        removed: list[Path] = []
        for is_ancestor, path in ordered[keep_newest:]:
            if not is_ancestor:
                continue
            try:
                if not _is_regular_file_within(path, runs_resolved):
                    continue
                # Whatever the ids said: never delete in this run's own directory or any file that is one of this
                # run's states (a case/dot alias, a hard link). See the TOCTOU note at ``_norm_id``.
                if path.resolve().parent == own_resolved or any(_is_same_file(path, own) for own in own_files):
                    continue
                path.unlink()
            except OSError as exc:
                safe_print(f"WARNING: could not delete parent-run state {path}: {type(exc).__name__}: {exc}")
                continue
            removed.append(path)
            safe_print(f"NOTE: pruned parent-run state {path} (keeping the newest {keep_newest} of the resume chain).")
        return removed

    @staticmethod
    def _link_or_copy(src: Path, dst: Path) -> None:
        """Make ``dst`` refer to the same content as ``src`` atomically (hard link, else fsynced copy).

        Replaces an existing ``dst``. The temp file has a unique name (pid and random token) and is only
        ever created exclusively (``os.link`` and ``open(..., 'xb')`` both refuse an existing path), so a
        file of another process is never written to. A ``FileExistsError`` from the link is raised, not
        answered with a copy; any other link error falls back to copying. Raises ``OSError`` (on Windows
        ``PermissionError`` when another process has ``dst`` open); a temp file this call created is
        removed again in that case.
        """
        tmp = dst.with_name(f"{dst.name}.{os.getpid()}-{secrets.token_hex(4)}.tmp")
        created = False
        try:
            try:
                os.link(src, tmp)
                created = True
            except FileExistsError:
                raise
            except OSError:
                with src.open("rb") as fin, tmp.open("xb") as fout:
                    created = True
                    shutil.copyfileobj(fin, fout, 1 << 20)
                    fout.flush()
                    os.fsync(fout.fileno())
            os.replace(tmp, dst)
            # POSIX rename(2) does nothing when both names are hard links to one file, which is the case when dst already
            # links to src: the temp name is then still there.
            try:
                tmp.unlink()
            except FileNotFoundError:
                pass
        except BaseException:
            if created:
                try:
                    tmp.unlink()
                except OSError:
                    pass
            raise
        _fsync_dir(dst.parent)

    def _pointer_is_known_duplicate(self) -> bool:
        """True when replacing the plain ``state_path`` cannot lose a state (or there is none to lose)."""
        try:
            st = os.stat(self.state_path)
        except FileNotFoundError:
            return True
        if st.st_nlink > 1:
            return True
        if self._pointer_stamp == (st.st_size, st.st_mtime_ns):
            return True  # untouched since this object copied a state it saved onto it
        if self._latest_names_another_copy(read_latest(self.root), st.st_size):
            return True
        if self._pointer_is_copy_of_branch_parent():
            return True
        # An identical copy of the pointer in some run directory (same size, then SHA-256).
        for candidate in _run_state_files(self.root, self._suffix):
            try:
                if candidate.stat().st_size == st.st_size and _same_content(candidate, self.state_path):
                    return True
            except OSError:
                continue
        return False

    def _pointer_is_untouched_copy_of_other_state(self, src_path: Path) -> bool:
        """True when the plain pointer is exactly the copy this object last made and ``src_path`` is another file."""
        if self._pointer_stamp is None or self._pointer_src is None:
            return False
        try:
            st = os.stat(self.state_path)
            return self._pointer_stamp == (st.st_size, st.st_mtime_ns) and src_path.resolve() != self._pointer_src
        except OSError:
            return False

    def _pointer_is_copy_of_branch_parent(self) -> bool:
        """True when latest.json records a branch from a file outside the root and the pointer is a copy of it."""
        try:
            raw = json.loads(self.latest_json_path.read_text(encoding="utf-8"))
            parent_file = raw.get("parent_file") if isinstance(raw, dict) else None
            if not isinstance(parent_file, str) or is_network_or_device_path(parent_file):
                return False  # never probe a network path named by a file
            parent = Path(parent_file)
            return parent.is_file() and _same_content(parent, self.state_path)
        except (OSError, ValueError):
            return False

    def _latest_names_another_copy(self, latest: dict[str, Any] | None, pointer_size: int) -> bool:
        """True when ``latest.json`` names an existing file, other than the pointer, with identical bytes."""
        if latest is None:
            return False
        named = Path(latest["path"])
        try:
            return (
                named.is_file()
                and not os.path.samefile(named, self.state_path)
                and named.stat().st_size == pointer_size
                and _same_content(named, self.state_path)
            )
        except OSError:
            return False

    def point_latest_at(self, src: str | Path, *, run_id: str | None, step: int) -> str | None:
        """Point ``latest.json`` and the plain ``state_path`` at the saved state ``src``.

        Never raises for a filesystem error: every ``OSError`` (for example ``PermissionError``
        WinError 5 from ``os.replace`` on Windows while another process has ``training_state.pt`` open)
        is caught, printed as a warning and returned as text. Returns None when both were updated.
        ``src`` itself is only read (hard-linked or copied). When ``src`` is the plain ``state_path``
        itself and ``latest.json`` already names the file it is a copy of (same step), nothing is
        written.
        """
        src_path = Path(src)
        step = int(step)
        errors: list[str] = []
        try:
            if self.state_path.exists() and os.path.samefile(src_path, self.state_path):
                latest = read_latest(self.root)
                if (
                    latest is not None
                    and latest.get("step") == step
                    and self._latest_names_another_copy(latest, self.state_path.stat().st_size)
                ):
                    return None
        except OSError:
            pass
        try:
            duplicate = self._pointer_is_known_duplicate()
        except OSError as exc:
            duplicate = False
            errors.append(f"checking {self.state_path.name}: {type(exc).__name__}: {exc}")
        try:
            try:
                recorded: str | None = src_path.resolve().relative_to(self.root.resolve()).as_posix()
            except ValueError:
                recorded = None  # a parent outside the state directory: see below
            latest_payload: dict[str, Any] = {
                "run_id": run_id,
                "step": step,
                "path": recorded,
                "updated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            if recorded is None:
                # latest.json must never name a target outside the state directory. Until the plain pointer really
                # holds the parent, it says "unresolved" (path null) and `--resume-state latest` refuses loudly
                # instead of falling back to another run's pointer; the parent file is kept as information only.
                latest_payload["parent_file"] = str(src_path.resolve())
            _write_json_atomic(self.latest_json_path, latest_payload)
        except OSError as exc:
            errors.append(f"{LATEST_JSON_NAME}: {type(exc).__name__}: {exc}")
        try:
            same_file = self.state_path.exists() and _is_same_file(src_path, self.state_path)
            already = same_file
            if not same_file:
                try:
                    pointer_nlink = os.stat(self.state_path).st_nlink
                except FileNotFoundError:
                    pointer_nlink = 0
                # Content hashing (two full reads of the state) is only for a pointer that is a standalone
                # copy (copy mode, a legacy file, a resume). A hard-linked pointer is a link to some other
                # state file; relinking it to ``src`` is cheap, so the normal save path never hashes.
                if pointer_nlink == 1:
                    if self._pointer_is_untouched_copy_of_other_state(src_path):
                        # Copy mode (no hard links): the pointer still carries the stamp of the copy this object
                        # made of an EARLIER save, and ``src`` is a different, newer state file, so they differ.
                        # Hashing two multi-GB files to learn that would repeat on every save.
                        already = False
                    else:
                        already = _same_content(src_path, self.state_path)
            # If latest.json could not be written the pointer stays where it is, so both name the same
            # (older) state; moving only the pointer would make `latest` ambiguous.
            if not already and not any(e.startswith(LATEST_JSON_NAME) for e in errors):
                if not duplicate and self.state_path.exists():
                    kept = self.root / (
                        f"{self._stem}.preserved-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}-"
                        f"{secrets.token_hex(2)}{self._suffix}"
                    )
                    os.replace(self.state_path, kept)
                    safe_print(
                        f"NOTE: {self.state_path} was not a known copy of another state file, so it was kept as "
                        f"{kept.name} before the pointer was replaced."
                    )
                self._link_or_copy(src_path, self.state_path)
                try:
                    st = os.stat(self.state_path)
                    self._pointer_stamp = (st.st_size, st.st_mtime_ns)
                    self._pointer_src = src_path.resolve()
                except OSError:
                    self._pointer_stamp = None
                    self._pointer_src = None
            elif already and not same_file and not any(e.startswith(LATEST_JSON_NAME) for e in errors):
                try:
                    st = os.stat(self.state_path)
                    self._pointer_stamp = (st.st_size, st.st_mtime_ns)
                    self._pointer_src = src_path.resolve()
                except OSError:
                    self._pointer_stamp = None
                    self._pointer_src = None
        except OSError as exc:
            errors.append(f"{self.state_path.name}: {type(exc).__name__}: {exc}")
        if not errors and recorded is None:
            # The pointer now holds the out-of-root parent: latest.json may name it (root-relative).
            try:
                latest_payload["path"] = self.state_path.name
                _write_json_atomic(self.latest_json_path, latest_payload)
            except OSError as exc:
                errors.append(f"{LATEST_JSON_NAME}: {type(exc).__name__}: {exc}")
        if not errors:
            return None
        message = "; ".join(errors)
        safe_print(
            f"WARNING: could not point {self.state_path.name}/{LATEST_JSON_NAME} at {src_path} ({message})."
        )
        return message

    def save(self, *, step: int, milestone: str | None = None, **save_kwargs: Any) -> dict[str, Any]:
        """Save one state for ``step`` into this run's directory, update the pointer, then rotate.

        ``save_kwargs`` go to ``save_training_state``; ``extra`` gains ``run_id`` and ``parent``.

        Raises exactly two kinds of error, both before or while the state file is written, and both
        leave every existing state untouched:
          - whatever ``save_training_state`` raises: ``NonFiniteStateError`` (NaN/Inf weights),
            ``ValueError`` (tokenizer does not match the manifest), ``OSError`` (tokenizer or manifest
            unreadable, or the state file could not be written);
          - ``OSError`` from ``begin_run`` on the first save, if the run directory or ``run.json``
            cannot be created.
        Once the state file is on disk nothing raises ``OSError``: a failed pointer update is reported
        as ``latest_error`` in the returned dict, a failed milestone as ``milestone_error``, and a
        rolling file that cannot be deleted stays; each is printed as a warning.

        Returns the ``save_training_state`` summary plus ``run_id``, ``latest_path`` (or
        ``latest_error``) and, with ``milestone``, ``milestone_path`` (or ``milestone_error``).
        """
        step = int(step)
        self.begin_run()
        extra = dict(save_kwargs.pop("extra", None) or {})
        extra["run_id"] = self._run_id
        extra["parent"] = self.parent
        step_file = self.step_path(step)
        info = save_training_state(step_file, step=step, extra=extra, **save_kwargs)
        info["run_id"] = self._run_id
        if step_file in self._rolling:
            self._rolling.remove(step_file)
        if step_file in self._undeleted:
            self._undeleted.remove(step_file)
        self._rolling.append(step_file)

        latest_error = self.point_latest_at(step_file, run_id=self._run_id, step=step)
        if latest_error is None:
            self._latest_step = step
            info["latest_path"] = str(self.state_path.resolve())
        else:
            self._latest_step = None
            info["latest_error"] = latest_error
            safe_print(
                f"Training continues; {step_file} itself is complete and is the one to resume from."
            )

        if milestone is not None:
            try:
                info["milestone_path"] = str(self.mark_milestone(step, milestone).resolve())
            except OSError as exc:
                info["milestone_error"] = f"{type(exc).__name__}: {exc}"
                safe_print(
                    f"WARNING: state of step {step} was saved, but milestone {milestone!r} could not be "
                    f"written: {type(exc).__name__}: {exc}"
                )

        # Rotation: only files this object wrote, oldest save first; the file just written is last.
        # Files that could not be deleted earlier are retried first and stay listed until they are gone.
        pending = self._undeleted
        self._undeleted = []
        while len(self._rolling) > self.keep_last:
            pending.append(self._rolling.pop(0))
        for old_path in pending:
            if old_path in self._rolling:
                continue
            try:
                old_path.unlink()
            except FileNotFoundError:
                pass
            except OSError as exc:
                self._undeleted.append(old_path)
                safe_print(
                    f"WARNING: could not delete rotated-out state {old_path}: {type(exc).__name__}: {exc}. "
                    f"It is left in place and deleted on a later save."
                )
        if self._prune_parent_states is not None and latest_error is None and self.parent is not None:
            try:
                if not (info.get("num_bytes") and step_file.stat().st_size == info["num_bytes"]):
                    safe_print(f"WARNING: parent-run states were not pruned: {step_file} does not have the size just written.")
                elif not _state_zip_readable(step_file):
                    safe_print(
                        f"WARNING: parent-run states were not pruned: the new state {step_file} did not pass the "
                        f"integrity check (every ZIP record must read with a valid CRC)."
                    )
                else:
                    info["pruned_parent_states"] = [str(p) for p in self.prune_ancestor_states(self._prune_parent_states)]
            except Exception as exc:  # noqa: BLE001 - the new state is safe on disk; pruning is best effort
                safe_print(f"WARNING: pruning parent-run states failed: {type(exc).__name__}: {exc}")
        return info

    def mark_milestone(self, step: int, tag: str) -> Path:
        """Keep the already-saved state of ``step`` as this run's milestone ``tag`` (write-once).

        Source: this run's step file; if that is gone, the plain ``state_path`` when this object's last
        pointer update was for ``step``. A milestone file that already exists is never replaced: if it
        holds the same state (same file or identical bytes) its path is returned, otherwise
        ``FileExistsError`` is raised. Raises ``FileNotFoundError`` when no saved state of ``step`` is
        available, and ``OSError`` if the link/copy fails (a caller inside a training loop should warn
        and continue rather than let any of these end the run).
        """
        step = int(step)
        step_file = self.step_path(step)
        if step_file.is_file():
            src = step_file
        elif self._latest_step == step and self.state_path.is_file():
            src = self.state_path
        else:
            raise FileNotFoundError(f"No saved state for step {step} to mark as milestone {tag!r}: {step_file}")
        dst = self.milestone_path(tag)
        if dst.exists():
            if _same_content(src, dst):
                return dst
            raise FileExistsError(
                f"Milestone {dst} already exists in run {self._run_id} with a different state; milestones are "
                f"write-once and it was left as it is (asked to mark step {step})."
            )
        self.begin_run()
        try:
            os.link(src, dst)  # fails rather than replaces if dst appeared meanwhile
        except FileExistsError:
            raise
        except OSError:
            tmp = dst.with_name(f"{dst.name}.{os.getpid()}-{secrets.token_hex(4)}.tmp")
            created = False
            try:
                with src.open("rb") as fin, tmp.open("xb") as fout:
                    created = True
                    shutil.copyfileobj(fin, fout, 1 << 20)
                    fout.flush()
                    os.fsync(fout.fileno())
                if dst.exists():
                    raise FileExistsError(f"Milestone {dst} already exists; it was left as it is.")
                os.rename(tmp, dst)
            except BaseException:
                if created:
                    try:
                        tmp.unlink()
                    except OSError:
                        pass
                raise
        _fsync_dir(dst.parent)
        return dst
