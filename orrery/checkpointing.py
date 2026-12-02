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
  - ``CheckpointRotator`` keeps the newest ``keep_last`` step-stamped states plus named
    milestones, with the plain state path always pointing at the newest good state.
  - ``validate_resume_config`` compares the run settings saved in a state with the ones
    a resume was started with.
"""
from __future__ import annotations

import json
import os
import random
import re
import shutil
from pathlib import Path
from typing import Any, Callable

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


class NonFiniteStateError(ValueError):
    """Raised instead of saving a training state whose loss or weights are NaN/Inf."""


class ResumeMismatchError(ValueError):
    """Raised when a resume is started with settings that differ from the saved run."""


def find_non_finite_tensors(model: torch.nn.Module) -> list[str]:
    """Return the names of floating-point parameters/buffers that hold any NaN or Inf.

    One ``isfinite().all()`` reduction per tensor on its own device and a single host sync at the end.
    """
    names: list[str] = []
    flags: list[torch.Tensor] = []
    for name, tensor in unwrap_model(model).state_dict().items():
        if tensor.is_floating_point() and tensor.numel() > 0:
            names.append(_strip_orig_mod_key(name))
            flags.append(torch.isfinite(tensor).all().to("cpu"))
    if not flags:
        return []
    ok = torch.stack(flags).tolist()
    return [name for name, good in zip(names, ok) if not good]


def _fsync_dir(directory: Path) -> None:
    """Flush a directory entry after a rename (POSIX only; Windows has no directory fsync)."""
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
) -> dict[str, Any]:
    """Atomically save complete resumable training state with SHA-256 integrity hashes.

    The payload is written to ``<path>.tmp``, flushed and fsynced, then renamed over ``path``, so a
    crash or power loss leaves either the previous state or the new one, never a torn file.
    With ``require_finite`` (default) a model holding any NaN/Inf weight raises
    ``NonFiniteStateError`` before anything is written, leaving the previous state in place.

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
        with tmp_path.open("wb") as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, ckpt_path)
        _fsync_dir(ckpt_path.parent)
    except BaseException:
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
    validate_extra: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Validate tokenizer & manifest SHA-256 hashes and restore exact training state.

    ``validate_extra`` (optional) is called with the saved ``extra`` dict after the hash checks and
    before the model, optimizer, loader or RNG are touched; raise from it to refuse the resume.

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

    if validate_extra is not None:
        validate_extra(ckpt.get("extra") or {})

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


def validate_resume_config(
    saved: dict[str, Any] | None,
    current: dict[str, Any],
    *,
    allow_mismatch: bool = False,
) -> list[str]:
    """Compare the run settings stored in a state with the settings of the resuming run.

    Only keys present in both are compared (states written before a key existed skip it). Returns the
    list of human-readable differences; raises ``ResumeMismatchError`` when there are any and
    ``allow_mismatch`` is False.
    """
    saved_cfg = saved or {}
    diffs: list[str] = []
    for key in sorted(set(saved_cfg) & set(current)):
        if saved_cfg[key] != current[key]:
            diffs.append(f"{key}: saved={saved_cfg[key]!r}, now={current[key]!r}")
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


class CheckpointRotator:
    """Rotating training-state saves: the newest ``keep_last`` step states plus named milestones.

    Layout for ``state_path = <dir>/training_state.pt``:
      - ``training_state.step000001234.pt``: step-stamped saves; only the newest ``keep_last`` are kept.
      - ``training_state.milestone-<tag>.pt``: milestone saves; never deleted by rotation.
      - ``training_state.pt``: always the newest good state (what ``--resume-state`` normally points at).

    The plain path and milestones are hard links to the step file where the filesystem allows it (NTFS,
    ext4), so they cost no extra disk; otherwise they are copies. Each save is written through
    ``save_training_state`` (temp file, fsync, atomic rename), and a failed or refused save changes
    nothing on disk.

    Ownership/threading: stateless apart from its paths (the directory is re-listed on every save, so a
    resumed run continues the same rotation). One writer per directory; not thread-safe.
    """

    def __init__(self, state_path: str | Path, keep_last: int = 2) -> None:
        if keep_last < 1:
            raise ValueError(f"keep_last must be >= 1, got {keep_last}")
        self.state_path = Path(state_path)
        self.keep_last = int(keep_last)
        self._stem = self.state_path.stem
        self._suffix = self.state_path.suffix
        self._step_re = re.compile(re.escape(self._stem) + r"\.step(\d+)" + re.escape(self._suffix) + r"$")

    def step_path(self, step: int) -> Path:
        return self.state_path.with_name(f"{self._stem}.step{int(step):09d}{self._suffix}")

    def milestone_path(self, tag: str) -> Path:
        clean = _MILESTONE_TAG_RE.sub("-", str(tag)).strip("-") or "milestone"
        return self.state_path.with_name(f"{self._stem}.milestone-{clean}{self._suffix}")

    def rolling_states(self) -> list[tuple[int, Path]]:
        """Step-stamped states on disk, oldest first."""
        found: list[tuple[int, Path]] = []
        parent = self.state_path.parent
        if parent.is_dir():
            for entry in parent.iterdir():
                m = self._step_re.match(entry.name)
                if m and entry.is_file():
                    found.append((int(m.group(1)), entry))
        return sorted(found)

    @staticmethod
    def _link_or_copy(src: Path, dst: Path) -> None:
        """Make ``dst`` refer to the same content as ``src`` atomically (hard link, else fsynced copy)."""
        tmp = dst.with_name(dst.name + ".tmp")
        if tmp.exists():
            tmp.unlink()
        try:
            os.link(src, tmp)
        except OSError:
            shutil.copyfile(src, tmp)
            with tmp.open("rb+") as f:
                os.fsync(f.fileno())
        os.replace(tmp, dst)
        _fsync_dir(dst.parent)

    def save(self, *, step: int, milestone: str | None = None, **save_kwargs: Any) -> dict[str, Any]:
        """Save one state for ``step`` (``save_kwargs`` go to ``save_training_state``), then rotate."""
        step_file = self.step_path(step)
        info = save_training_state(step_file, step=step, **save_kwargs)
        self._link_or_copy(step_file, self.state_path)
        info["latest_path"] = str(self.state_path.resolve())
        if milestone is not None:
            info["milestone_path"] = str(self.mark_milestone(step, milestone).resolve())
        for _old_step, old_path in self.rolling_states()[: -self.keep_last]:
            try:
                old_path.unlink()
            except OSError:
                pass
        return info

    def mark_milestone(self, step: int, tag: str) -> Path:
        """Keep the already-saved state of ``step`` as milestone ``tag``."""
        step_file = self.step_path(step)
        if not step_file.is_file():
            raise FileNotFoundError(f"No saved state for step {step} to mark as milestone {tag!r}: {step_file}")
        dst = self.milestone_path(tag)
        self._link_or_copy(step_file, dst)
        return dst
