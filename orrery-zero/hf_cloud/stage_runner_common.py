"""Shared security, runtime, and checkpoint helpers for portable Orrery HF Jobs cloud runners.

Centralizes:
- Pinned runtime dependency list matching `hf_jobs_burst.py` / `orrery_cloud_train.py`.
- Env-var path/numeric parsing with empty/root rejection and optional directory confinement.
- Defense-in-depth `tarfile` extraction (member type/path/duplicate/count/byte pre-validation + `filter="data"`).
- Path-confined `latest.json` checkpoint backup/restore preserving `runs/<run_id>/state.step*.pt`,
  snapshot-atomic `latest.json` publishing (no TOCTOU mismatch during multi-GB `.pt` copies),
  `local_run/metrics.jsonl` mirroring, and lock-safe background periodic bucket syncing.
- Atomic bucket winner publishing (stage -> swap -> remove old) so interrupted copies never wipe
  an existing published model.
"""
from __future__ import annotations

import json
import math
import os
import secrets
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

RUNNER_PIP_PACKAGES: tuple[str, ...] = (
    "transformers==5.25.0",
    "safetensors==0.8.0",
    "tokenizers==0.23.3",
    "flash-linear-attention==0.6.0",
)

MAX_TAR_MEMBERS: int = 10_000
MAX_TAR_BYTES: int = 512 * 1024 * 1024
_WIN_RESERVED_NAMES: frozenset[str] = frozenset(
    {"con", "prn", "aux", "nul"}
    | {f"com{i}" for i in range(1, 10)}
    | {f"lpt{i}" for i in range(1, 10)}
)


def _is_windows_unsafe_component(part: str) -> bool:
    if not part or part in (".", "..") or part.endswith((".", " ")):
        return True
    stem = part.split(".", 1)[0].lower()
    return stem in _WIN_RESERVED_NAMES


def _realpath_norm(path: Path | str) -> str:
    return os.path.normcase(os.path.realpath(str(path)))


def is_strictly_under(path: Path | str, root: Path | str) -> bool:
    """Return True iff `realpath(path)` is strictly inside `realpath(root)`."""
    root_real = _realpath_norm(root)
    path_real = _realpath_norm(path)
    prefix = root_real if root_real.endswith(os.sep) else root_real + os.sep
    return path_real.startswith(prefix)


def validate_non_root_path(path: Path, *, label: str) -> Path:
    raw = str(path)
    if not raw or not raw.strip() or "\x00" in raw:
        raise ValueError(f"{label} must be a non-empty valid path, got {raw!r}")
    if raw.strip() in (".", "..", "/", "\\"):
        raise ValueError(f"{label} refuses unsafe relative/root path {raw!r}")
    resolved = Path(os.path.realpath(raw))
    if resolved == resolved.parent:
        raise ValueError(f"{label} refuses filesystem root {resolved}")
    return path


def resolve_env_path(
    env_name: str,
    default: Path,
    *,
    must_be_under: Path | None = None,
) -> Path:
    """Resolve an env-configured path, rejecting empty/root values and optional parent escapes."""
    raw = os.environ.get(env_name)
    if raw is not None:
        if not raw.strip() or "\x00" in raw:
            raise ValueError(f"Environment variable {env_name} must not be empty or contain NUL bytes")
        candidate = Path(raw.strip())
    else:
        candidate = default
    validate_non_root_path(candidate, label=env_name)
    if must_be_under is not None and not is_strictly_under(candidate, must_be_under):
        raise ValueError(f"{env_name}={candidate} must stay strictly inside {must_be_under}")
    return candidate


def resolve_optional_env_dir(env_name: str, scratch_root: Path, subdir: str) -> Path:
    """Return validated env override if set, else a fresh subdirectory inside `scratch_root`."""
    raw = os.environ.get(env_name)
    if raw is None:
        return scratch_root / subdir
    if not raw.strip() or "\x00" in raw:
        raise ValueError(f"Environment variable {env_name} must not be empty or contain NUL bytes")
    candidate = Path(raw.strip())
    validate_non_root_path(candidate, label=env_name)
    return candidate


def resolve_positive_int_env(env_name: str, default: str) -> int:
    raw = os.environ.get(env_name, default).strip()
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(f"{env_name} must be a positive integer, got {raw!r}") from exc
    if val <= 0:
        raise ValueError(f"{env_name} must be > 0, got {val}")
    return val


def resolve_positive_float_env(env_name: str, default: str) -> str:
    raw = os.environ.get(env_name, default).strip()
    try:
        val = float(raw)
    except ValueError as exc:
        raise ValueError(f"{env_name} must be a finite positive float, got {raw!r}") from exc
    if not (math.isfinite(val) and val > 0.0):
        raise ValueError(f"{env_name} must be a finite float > 0, got {raw!r}")
    return raw


def normalize_and_validate_tar_member_name(name: str, *, is_dir: bool) -> str:
    """Validate one tar member path against traversal, absolute/Windows paths, and control chars."""
    if not name or "\x00" in name or "\\" in name or ":" in name:
        raise ValueError(f"Unsafe tar member path: {name!r}")
    cleaned = name
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    if is_dir:
        cleaned = cleaned.rstrip("/")
        if cleaned in ("", "."):
            return "."
    if not cleaned or cleaned.startswith("/"):
        raise ValueError(f"Unsafe absolute or empty tar member path: {name!r}")
    parts = cleaned.split("/")
    for part in parts:
        if _is_windows_unsafe_component(part):
            raise ValueError(f"Unsafe tar member component {part!r} in {name!r}")
    return cleaned


def validate_code_tar_members(
    tf: tarfile.TarFile,
    *,
    max_members: int = MAX_TAR_MEMBERS,
    max_bytes: int = MAX_TAR_BYTES,
) -> tuple[list[tarfile.TarInfo], set[str]]:
    """Pre-validate every member in a code tarball (defense-in-depth beyond `filter='data'`)."""
    members: list[tarfile.TarInfo] = []
    normalized_names: set[str] = set()
    total_bytes = 0
    for member in tf:
        if len(members) >= max_members:
            raise ValueError(f"Code tarball exceeds max_members={max_members}")
        if not (member.isreg() or member.isdir()):
            raise ValueError(
                f"Code tarball refuses non-regular/non-dir member {member.name!r} (type={member.type!r})"
            )
        norm = normalize_and_validate_tar_member_name(member.name, is_dir=member.isdir())
        if member.size < 0:
            raise ValueError(f"Code tarball member {member.name!r} has negative size {member.size}")
        if norm != ".":
            if norm in normalized_names:
                raise ValueError(f"Code tarball contains duplicate member path: {norm!r}")
            normalized_names.add(norm)
        total_bytes += member.size
        if total_bytes > max_bytes:
            raise ValueError(f"Code tarball exceeds max_bytes={max_bytes}")
        members.append(member)
    return members, normalized_names


def safe_extract_code_tar(
    tar_path: Path,
    dest_dir: Path,
    *,
    max_members: int = MAX_TAR_MEMBERS,
    max_bytes: int = MAX_TAR_BYTES,
) -> Path:
    """Safely unpack a trusted code archive into a clean directory with CVE-2025-4517 guards."""
    validate_non_root_path(dest_dir, label="dest_dir")
    dest_dir.mkdir(parents=True, exist_ok=True)
    if any(dest_dir.iterdir()):
        raise ValueError(f"Refusing to extract into non-empty directory: {dest_dir}")
    dest_real = _realpath_norm(dest_dir)
    dest_prefix = dest_real if dest_real.endswith(os.sep) else dest_real + os.sep

    with tarfile.open(tar_path, "r:gz") as tf:
        members, _ = validate_code_tar_members(tf, max_members=max_members, max_bytes=max_bytes)
        for member in members:
            norm = normalize_and_validate_tar_member_name(member.name, is_dir=member.isdir())
            if norm == ".":
                continue
            target_real = _realpath_norm(os.path.join(dest_real, *norm.split("/")))
            if not target_real.startswith(dest_prefix):
                raise ValueError(f"Tar member {member.name!r} escapes {dest_dir}")
        tf.extractall(dest_dir, members=members, filter="data")
    return dest_dir


def run_checked(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[Any]:
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=cwd, env=env, check=True)


def _pip_install_cmd() -> list[str]:
    """Build a PEP 668-safe pip install command for ephemeral cloud containers."""
    import sysconfig

    cmd = [sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir"]
    in_venv = sys.prefix != sys.base_prefix
    if not in_venv:
        for key in ("stdlib", "platstdlib"):
            p = sysconfig.get_path(key)
            if p and (Path(p) / "EXTERNALLY-MANAGED").is_file():
                cmd.append("--break-system-packages")
                break
    cmd.extend(RUNNER_PIP_PACKAGES)
    return cmd


def bootstrap_runtime(code_tar: Path, code_dir: Path, *, install_deps: bool = True) -> dict[str, str]:
    """Extract `code_tar` safely into `code_dir`, install pinned deps, and return subprocess env."""
    if code_dir.exists() and any(code_dir.iterdir()):
        validate_non_root_path(code_dir, label="ORRERY_CODE_DIR")
        shutil.rmtree(code_dir)
    safe_extract_code_tar(code_tar, code_dir)
    if install_deps:
        run_checked(_pip_install_cmd())
    env = os.environ.copy()
    env["PYTHONPATH"] = str(code_dir)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    return env


def resolve_confined_checkpoint_relpath(raw_path: object, root: Path) -> tuple[str, Path]:
    """Validate `latest.json` relative `path` and return `(posix_relpath, confined_abs_path)`.

    Rejects non-strings, empty values, NUL bytes, drive/anchor prefixes, backslashes, `..`/`.`
    components, and any symlink or traversal that escapes `realpath(root)`.
    """
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError(f"Checkpoint metadata 'path' must be a non-empty string, got {raw_path!r}")
    if "\x00" in raw_path or "\\" in raw_path or ":" in raw_path:
        raise ValueError(f"Unsafe checkpoint metadata path: {raw_path!r}")
    posix_p = PurePosixPath(raw_path)
    win_p = PureWindowsPath(raw_path)
    if posix_p.is_absolute() or win_p.is_absolute() or win_p.drive or win_p.anchor:
        raise ValueError(f"Checkpoint metadata path must be relative: {raw_path!r}")
    parts = raw_path.split("/")
    if not parts or any(_is_windows_unsafe_component(part) for part in parts):
        raise ValueError(f"Unsafe component in checkpoint metadata path: {raw_path!r}")

    root_norm = _realpath_norm(root)
    cand_norm = _realpath_norm(os.path.join(root_norm, *parts))
    prefix = root_norm if root_norm.endswith(os.sep) else root_norm + os.sep
    if not cand_norm.startswith(prefix):
        raise ValueError(f"Checkpoint path {raw_path!r} escapes root {root}")
    return "/".join(parts), Path(cand_norm)


def copy_file_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        shutil.copy2(src, tmp_path)
        os.replace(tmp_path, dst)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _write_bytes_atomic(data: bytes, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp_path, dst)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def restore_latest_checkpoint(bucket_run: Path, local_run: Path) -> str | None:
    """Restore `latest.json` + its relative checkpoint from bucket to local."""
    bucket_latest = bucket_run / "latest.json"
    if not bucket_latest.is_file():
        return None
    raw_latest = bucket_latest.read_bytes()
    meta = json.loads(raw_latest.decode("utf-8"))
    if not isinstance(meta, dict):
        raise ValueError(f"Invalid latest.json payload in {bucket_latest}")
    raw_path = meta.get("path")
    if raw_path is None:
        print(f"[RESUME] {bucket_latest} has path=null (unresolved); starting fresh", flush=True)
        return None
    rel_posix, b_pt = resolve_confined_checkpoint_relpath(raw_path, bucket_run)
    _, l_pt = resolve_confined_checkpoint_relpath(rel_posix, local_run)
    if not b_pt.is_file():
        print(f"[RESUME] Bucket checkpoint {rel_posix} missing at {b_pt}; starting fresh", flush=True)
        return None
    copy_file_atomic(b_pt, l_pt)
    _write_bytes_atomic(raw_latest, local_run / "latest.json")
    print(f"[RESUME] Restored bucket checkpoint step={meta.get('step')} ({rel_posix})", flush=True)
    return "latest"


def backup_latest_checkpoint(local_run: Path, bucket_run: Path) -> tuple[dict[str, Any], Path]:
    """Atomically back up `local_run`'s latest state + `latest.json` + `metrics.jsonl` to bucket.

    Snapshots `local_run/latest.json` bytes ONCE before copying the `.pt` checkpoint, then writes
    those exact snapshot bytes to `bucket_run/latest.json` after the `.pt` copy completes so a
    concurrent checkpoint rotation during a slow FUSE copy can never publish a `latest.json`
    pointing at an uncopied step.
    """
    local_latest = local_run / "latest.json"
    if not local_latest.is_file():
        raise FileNotFoundError(f"Missing local latest.json at {local_latest}")
    raw_latest = local_latest.read_bytes()
    meta = json.loads(raw_latest.decode("utf-8"))
    if not isinstance(meta, dict):
        raise ValueError(f"Invalid latest.json payload in {local_latest}")
    rel_posix, final_pt = resolve_confined_checkpoint_relpath(meta.get("path"), local_run)
    if not final_pt.is_file():
        raise FileNotFoundError(f"Local latest.json points to missing checkpoint: {final_pt}")
    _, bucket_pt = resolve_confined_checkpoint_relpath(rel_posix, bucket_run)

    copy_file_atomic(final_pt, bucket_pt)
    _write_bytes_atomic(raw_latest, bucket_run / "latest.json")

    # `orrery.train_lm` writes metrics to `args.out / "metrics.jsonl"` (`local_run / "metrics.jsonl"`).
    top_metrics = local_run / "metrics.jsonl"
    if top_metrics.is_file():
        copy_file_atomic(top_metrics, bucket_run / "metrics.jsonl")

    # Also mirror a per-run metrics file if present inside a nested `runs/<run_id>/` directory.
    rel_parent = PurePosixPath(rel_posix).parent
    if rel_parent != PurePosixPath("."):
        run_metrics = final_pt.parent / "metrics.jsonl"
        if run_metrics.is_file():
            _, bucket_run_metrics = resolve_confined_checkpoint_relpath(
                f"{rel_parent.as_posix()}/metrics.jsonl", bucket_run
            )
            copy_file_atomic(run_metrics, bucket_run_metrics)
            if not top_metrics.is_file():
                copy_file_atomic(run_metrics, bucket_run / "metrics.jsonl")

    return meta, final_pt


class CheckpointSyncThread:
    """Periodic background checkpoint mirror from `local_run` to `bucket_run` during training."""

    def __init__(
        self,
        local_run: Path,
        bucket_run: Path,
        *,
        interval_s: float = 120.0,
        seed_from_local: bool = False,
    ) -> None:
        self._local_run = local_run
        self._bucket_run = bucket_run
        self._interval_s = max(5.0, float(interval_s))
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._last_synced_rel: str | None = self._read_local_relpath() if seed_from_local else None
        self._thread = threading.Thread(target=self._loop, name="orrery-ckpt-sync", daemon=True)

    def _read_local_relpath(self) -> str | None:
        local_latest = self._local_run / "latest.json"
        if not local_latest.is_file():
            return None
        try:
            meta = json.loads(local_latest.read_text(encoding="utf-8"))
            if isinstance(meta, dict) and meta.get("path"):
                rel_posix, _ = resolve_confined_checkpoint_relpath(meta["path"], self._local_run)
                return rel_posix
        except (OSError, ValueError, json.JSONDecodeError):
            return None
        return None

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        """Signal shutdown and wait for any in-flight checkpoint copy to finish cleanly."""
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join()

    def sync_once(self) -> bool:
        with self._lock:
            local_latest = self._local_run / "latest.json"
            if not local_latest.is_file():
                return False
            try:
                meta = json.loads(local_latest.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return False
            if not isinstance(meta, dict) or not meta.get("path"):
                return False
            try:
                rel_posix, _ = resolve_confined_checkpoint_relpath(meta["path"], self._local_run)
            except ValueError as exc:
                print(f"[SYNC] Refused invalid checkpoint path in latest.json: {exc}", flush=True)
                return False
            if rel_posix == self._last_synced_rel:
                return False
            try:
                backed_meta, _ = backup_latest_checkpoint(self._local_run, self._bucket_run)
                backed_rel, _ = resolve_confined_checkpoint_relpath(backed_meta["path"], self._local_run)
                self._last_synced_rel = backed_rel
                print(
                    f"[SYNC] Mirrored checkpoint step={backed_meta.get('step')} ({backed_rel}) to bucket",
                    flush=True,
                )
                return True
            except (OSError, ValueError) as exc:
                # Mid-rotation race (file replaced while reading); retry next tick.
                print(f"[SYNC] Skipped transient checkpoint mirror race: {exc}", flush=True)
                return False

    def _loop(self) -> None:
        while not self._stop.wait(self._interval_s):
            self.sync_once()


def publish_dir_atomic(src_dir: Path, dst_dir: Path, *, bucket_root: Path) -> None:
    """Publish `src_dir` to `dst_dir` under `bucket_root` via stage -> swap -> cleanup."""
    validate_non_root_path(dst_dir, label="dst_dir")
    if not is_strictly_under(dst_dir, bucket_root):
        raise ValueError(f"Refusing to publish outside bucket root {bucket_root}: {dst_dir}")
    dst_dir.parent.mkdir(parents=True, exist_ok=True)
    stamp = f"{os.getpid()}-{int(time.time() * 1000)}-{secrets.token_hex(4)}"
    staging = dst_dir.parent / f".{dst_dir.name}.staging-{stamp}"
    backup = dst_dir.parent / f".{dst_dir.name}.prev-{stamp}"
    try:
        shutil.copytree(src_dir, staging)
        had_existing = dst_dir.exists()
        if had_existing:
            os.replace(dst_dir, backup)
        try:
            os.replace(staging, dst_dir)
        except Exception:
            if had_existing and backup.exists() and not dst_dir.exists():
                os.replace(backup, dst_dir)
            raise
        if backup.exists():
            shutil.rmtree(backup)
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
