"""Exact resumable training-state checkpointing for Orrery.

Separate from portable Hugging Face ``save_pretrained`` exports, this module saves
and restores full training state for bitwise-exact interruption parity:
  - Cleanly unwrapped model weights (strips ``torch.compile`` ``_orig_mod`` wrappers at
    both top-level and per-block submodule levels).
  - Full optimizer state (compatible with ``HybridMuonAdamW``, ``DualOptimizer``, or any
    standard PyTorch optimizer).
  - Global ``step``, ``tokens_seen``, and ``loader.state_dict()``.
  - Python, NumPy, Torch CPU, and (when initialized) Torch CUDA RNG states.
  - Tokenizer (``tokenizer.json``) and shard ``manifest.json`` SHA-256 verification on
    both save and restore.
"""
from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from orrery.data_pipeline import (
    compute_file_sha256,
    compute_tokenizer_sha256,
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
    if not to_cpu:
        return raw_sd
    return {k: v.detach().cpu() for k, v in raw_sd.items()}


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

    remapped: dict[str, torch.Tensor] = {}
    for ck, tensor in canonical_saved.items():
        tk = canon_to_target.get(ck, ck)
        remapped[tk] = tensor

    return target.load_state_dict(remapped, strict=strict)


def capture_rng_state() -> dict[str, Any]:
    """Capture Python, NumPy, Torch CPU, and (if active) Torch CUDA RNG states without initializing CUDA."""
    cuda_states: list[torch.Tensor] | None = None
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        cuda_states = [s.detach().cpu().to(torch.uint8) for s in torch.cuda.get_rng_state_all()]
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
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
) -> dict[str, Any]:
    """Atomically save complete resumable training state with SHA-256 integrity hashes.

    Returns a compact metadata summary dict.
    """
    ckpt_path = Path(path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    m_path = _resolve_manifest_path(manifest_path)

    tokenizer_sha256 = compute_tokenizer_sha256(tokenizer_dir)
    manifest_sha256 = compute_file_sha256(m_path)
    _validate_manifest_tokenizer_consistency(m_path, tokenizer_sha256)

    payload: dict[str, Any] = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "tokenizer_sha256": tokenizer_sha256,
        "manifest_sha256": manifest_sha256,
        "model_state_dict": extract_clean_model_state_dict(model, to_cpu=True),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "loader_state_dict": loader.state_dict() if loader is not None else None,
        "rng_state": capture_rng_state(),
        "extra": extra,
    }

    tmp_path = ckpt_path.with_name(ckpt_path.name + ".tmp")
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, ckpt_path)
    except Exception:
        if tmp_path.exists():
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
) -> dict[str, Any]:
    """Validate tokenizer & manifest SHA-256 hashes and restore exact training state.

    Note: Uses ``torch.load(..., weights_only=False)`` because full training checkpoints
    include Python/NumPy RNG states and arbitrary ``extra`` metadata. Only load trusted
    local training checkpoints; use safetensors HF exports for untrusted/portable weights.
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

    ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError(f"Invalid checkpoint object in {ckpt_path}: expected dict")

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

    load_clean_model_state_dict(model, ckpt["model_state_dict"], strict=strict)

    if optimizer is not None:
        opt_sd = ckpt.get("optimizer_state_dict")
        if opt_sd is None:
            raise ValueError(f"Checkpoint {ckpt_path} has no optimizer_state_dict to restore.")
        optimizer.load_state_dict(opt_sd)

    if loader is not None:
        loader_sd = ckpt.get("loader_state_dict")
        if loader_sd is None:
            raise ValueError(f"Checkpoint {ckpt_path} has no loader_state_dict to restore.")
        loader.load_state_dict(loader_sd)

    if restore_rng and ckpt.get("rng_state") is not None:
        restore_rng_state(ckpt["rng_state"])

    return {
        "format_version": int(ckpt.get("format_version", 1)),
        "step": int(ckpt["step"]),
        "tokens_seen": int(ckpt["tokens_seen"]),
        "tokenizer_sha256": saved_tokenizer_sha256,
        "manifest_sha256": saved_manifest_sha256,
        "extra": ckpt.get("extra"),
    }
