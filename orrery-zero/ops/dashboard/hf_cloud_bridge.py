"""HF Jobs Cloud Telemetry Bridge for Orrery Command Center (:8788) & 3D Neural Map (:8789).

Polls an active or recent Hugging Face Jobs GPU run (read-only HfApi.inspect_job +
fetch_job_logs + checkpoint_repo latest.json) strictly on CPU (0 MB local GPU VRAM),
scrubs all secrets, persists structured cloud_metrics.jsonl + hf_job_live.log +
cloud_status.json under <run_dir>/cloud_relay/, and optionally pulls finished or
periodic HF checkpoints into <run_dir>/cloud_relay/checkpoints/ so the 3D Live
Neural Map (:8789) morphs seamlessly across HF Cloud GPU runs.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("HIP_VISIBLE_DEVICES", "-1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

_SECRET_RE = re.compile(
    r"(hf_[A-Za-z0-9]{10,}|ghp_[A-Za-z0-9]{10,}|github_pat_[A-Za-z0-9_]{10,}|"
    r"Authorization:\s*(?:Bearer|Basic)\s+\S+|Bearer\s+[A-Za-z0-9._\-]{12,}|"
    r"--(?:diloco-)?psk(?:=|\s+)\S+|"
    r"\b(?:ORRERY_DILOCO_PSK|DILOCO_PSK|HF_TOKEN|ORRERY_HF_JOB_TOKEN)\s*=\s*\S+)",
    re.IGNORECASE,
)

# step   225/4578 | seq=2048 | loss=5.4422 | ce=5.4422 | [mtp=... |] lr_mult=1.0000 | ep=0 | tok=7,372,800 | 29,203 tok/s | wall=300.6s
_STEP_RE = re.compile(
    r"step\s+(\d+)/(\d+)\s*\|\s*seq=(\d+)\s*\|\s*loss=([0-9.eE+-]+)\s*\|\s*ce=([0-9.eE+-]+)"
    r"(?:\s*\|\s*mtp=([0-9.eE+-]+))?\s*\|\s*lr_mult=([0-9.eE+-]+)\s*\|\s*ep=(\d+)\s*\|"
    r"\s*tok=([0-9,]+)\s*\|\s*([0-9,]+(?:\.[0-9]+)?)\s*tok/s\s*\|\s*wall=([0-9.]+)s"
)

# EVAL step 225 (wall=315.9s): {'val_loss': 5.6317, 'val_bpb': 0.7245, ...}
_EVAL_RE = re.compile(r"EVAL\s+step\s+(\d+)\s*\(wall=([0-9.]+)s\):\s*(\{.*\})")
_KV_FLOAT_RE = re.compile(r"['\"]([a-zA-Z0-9_]+)['\"]\s*:\s*([0-9.eE+-]+)")
_DEVICE_RE = re.compile(r"Device:\s*cuda\s*\(([^)]+)\)")
_VRAM_RE = re.compile(r"peak_vram_(?:allocated|reserved)_mb[\"']?\s*[:=]\s*([0-9.]+)")
_UPLOAD_RE = re.compile(r"(?:Uploaded|state/step_(\d+)|Upload Orrery-Zero cloud release \(step=(\d+)\))")

ACTIVE_STAGES = frozenset(
    {"PENDING", "STARTING", "RUNNING", "QUEUED", "SCHEDULED", "SCHEDULING", "PROVISIONING", "INITIALIZING"}
)
TERMINAL_STAGES = frozenset({"COMPLETED", "ERROR", "CANCELED", "CANCELLED", "DELETED", "FAILED", "TIMEOUT"})
OPS_ROOT = Path(__file__).resolve().parent.parent
ROOT_WEIGHTS = "model.safetensors"
# A live job whose step has not advanced for this long is "stale" (its step log lines are seconds apart; an eval
# or a compile pause is well inside five minutes). Override per relay with ``progress_stale_seconds``.
PROGRESS_STALE_S = 300.0
# With no successful backend answer for this long the job's state is "unknown" (polls are 12-45 s apart).
# Override per relay with ``backend_stale_seconds``.
BACKEND_STALE_S = 120.0
# Automatic snapshot pulls wait this long after a failed pull, doubling per consecutive failure up to the cap
# (a failed pull can have downloaded a multi-GiB training state first).
PULL_BACKOFF_BASE_S = 600.0
PULL_BACKOFF_MAX_S = 7200.0


def _try_lock_file(path: Path) -> Any | None:
    """Take an exclusive, non-blocking OS lock on ``path``; the open file object, or None if another holder has it.

    The lock lives as long as the returned file stays open and is dropped by the OS when the process ends, so
    there is no stale lock to detect. Platform-specific: ``msvcrt.locking`` on Windows (per handle, so a second
    open in the same process is refused too), ``fcntl.flock`` elsewhere (per open file description, likewise).
    """
    fh = open(path, "a+b")
    try:
        if os.name == "nt":
            import msvcrt

            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fh.close()
        return None
    return fh


def _unlock_file(fh: Any) -> None:
    try:
        if os.name == "nt":
            import msvcrt

            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass
    finally:
        fh.close()


def pull_backoff_seconds(consecutive_failures: int) -> float:
    """Wait before the next automatic pull: 10 min after the first failure, doubling, capped at 2 h; 0 for none."""
    if consecutive_failures <= 0:
        return 0.0
    return min(PULL_BACKOFF_MAX_S, PULL_BACKOFF_BASE_S * (2.0 ** min(consecutive_failures - 1, 16)))
_HEX40_RE = re.compile(r"[0-9a-f]{40}")
_HEX64_RE = re.compile(r"[0-9a-f]{64}")


class SnapshotIdentityError(RuntimeError):
    """A pulled checkpoint could not be tied to one Hub revision, one pointer and one verified weight file."""


def scrub_secrets(text: str) -> str:
    return _SECRET_RE.sub("[REDACTED]", text)


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _sha256_file(path: Path) -> str:
    """SHA-256 of a file, read in 1 MiB blocks (the weight files are several GiB)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def safe_repo_path(raw: Any) -> str | None:
    """``raw`` as a repo-relative POSIX path, or None when it is not one (absolute, drive, backslash, ``..``)."""
    if not isinstance(raw, str):
        return None
    p = raw.strip()
    if not p or len(p) > 512 or p.startswith("/") or any(ch in p for ch in ("\\", ":", "\x00")):
        return None
    if any(part in ("", ".", "..") for part in p.split("/")):
        return None
    return p


def _hex64(raw: Any) -> str | None:
    val = str(raw or "").strip().lower()
    return val if _HEX64_RE.fullmatch(val) else None


def _sibling_sha256(sibling: Any) -> str | None:
    """The LFS SHA-256 the Hub lists for a file (``model_info(..., files_metadata=True)``), or None."""
    lfs = getattr(sibling, "lfs", None)
    if lfs is None:
        return None
    return _hex64(lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None))


def parse_hf_job_logs(
    lines: list[str],
    *,
    job_id: str,
    burst_index: int,
    handoff_tokens: int,
    handoff_step: int,
    prior_cloud_tokens: int = 0,
    tokens_are_cumulative: bool = True,
) -> dict[str, Any]:
    """Parse raw train_lm stdout lines from an HF Job into structured step/eval telemetry."""
    trains: list[dict[str, Any]] = []
    evals: list[dict[str, Any]] = []
    device_name: str | None = None
    last_upload_line: str | None = None
    last_phase_line: str | None = None
    peak_vram_mb: float | None = None

    for raw in lines:
        ln = scrub_secrets(raw.rstrip("\r\n"))
        if not ln:
            continue
        dm = _DEVICE_RE.search(ln)
        if dm:
            device_name = dm.group(1).strip()

        sm = _STEP_RE.search(ln)
        if sm:
            step = int(sm.group(1))
            steps_total = int(sm.group(2))
            seq_len = int(sm.group(3))
            loss = float(sm.group(4))
            ce_loss = float(sm.group(5))
            lr_mult = float(sm.group(7))
            epoch = int(sm.group(8))
            tok_seen = int(sm.group(9).replace(",", ""))
            sess_tps = float(sm.group(10).replace(",", ""))
            wall_s = float(sm.group(11))
            cloud_tok = tok_seen if tokens_are_cumulative else (prior_cloud_tokens + tok_seen)
            trains.append({
                "event": "train",
                "source": "hf_cloud",
                "job_id": job_id,
                "burst_index": burst_index,
                "cloud_step": step,
                "steps_total": steps_total,
                "step": handoff_step + step,
                "seq_len": seq_len,
                "loss": loss,
                "ce_loss": ce_loss,
                "lr_mult": lr_mult,
                "epoch": epoch,
                "cloud_tokens": cloud_tok,
                "tokens": handoff_tokens + cloud_tok,
                "tokens_per_sec": round(sess_tps, 1),
                "wall_seconds": wall_s,
            })
            continue

        em = _EVAL_RE.search(ln)
        if em:
            ev_step = int(em.group(1))
            ev_wall = float(em.group(2))
            kv = {k: float(v) for k, v in _KV_FLOAT_RE.findall(em.group(3))}
            if "val_loss" in kv:
                evals.append({
                    "event": "eval",
                    "source": "hf_cloud",
                    "job_id": job_id,
                    "burst_index": burst_index,
                    "cloud_step": ev_step,
                    "step": handoff_step + ev_step,
                    "wall_seconds": ev_wall,
                    "val_loss": round(kv["val_loss"], 4),
                    "val_bpb": round(kv["val_bpb"], 5) if "val_bpb" in kv else None,
                    "val_ppl": round(kv["val_ppl"], 2) if "val_ppl" in kv else None,
                })
            continue

        vm = _VRAM_RE.search(ln)
        if vm:
            try:
                peak_vram_mb = max(peak_vram_mb or 0.0, float(vm.group(1)))
            except ValueError:
                pass

        if _UPLOAD_RE.search(ln) or "latest.json" in ln:
            last_upload_line = ln[-180:]
        elif any(k in ln for k in ("Downloading", "Loaded pretokenized", "Compiling", "Resuming", "Reached ", "CLOUD-TRAIN-RECEIPT")):
            last_phase_line = ln[-180:]

    for idx, t in enumerate(trains):
        win_start = max(0, idx - 8)
        if idx > win_start:
            dt_w = t["wall_seconds"] - trains[win_start]["wall_seconds"]
            dt_tok = t["cloud_tokens"] - trains[win_start]["cloud_tokens"]
            if dt_w > 0.2 and dt_tok > 0:
                t["recent_tok_s"] = round(dt_tok / dt_w, 1)
                continue
        t["recent_tok_s"] = t["tokens_per_sec"]

    return {
        "trains": trains,
        "evals": evals,
        "device_name": device_name,
        "peak_vram_mb": peak_vram_mb,
        "last_upload_line": last_upload_line,
        "last_phase_line": last_phase_line,
    }


def eval_at_or_before(evals: Any, global_step: int) -> dict[str, Any]:
    """The newest eval taken at or before ``global_step`` (eval records carry ``step`` = handoff_step + cloud_step).

    A pulled checkpoint is labelled with the eval of the weights it holds, not with whatever eval is
    newest when the pull happens (the uploaded checkpoint can lag the live job by hundreds of steps).
    Global steps, not cloud steps, so a later relay that restarts its cloud-step counter from a new
    hand-off cannot pick up an older relay's eval. Returns {} when no eval qualifies.
    """
    best: dict[str, Any] = {}
    for e in evals or ():
        st = e.get("step")
        if st is None or int(st) > int(global_step):
            continue
        if not best or int(st) >= int(best.get("step") or -1):
            best = e
    return best


def _parse_utc(raw: Any) -> dt.datetime | None:
    """An ISO-8601 time as an aware UTC datetime, or None."""
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        val = dt.datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return (val if val.tzinfo is not None else val.replace(tzinfo=dt.timezone.utc)).astimezone(dt.timezone.utc)


def _age_s(raw: Any, now: dt.datetime) -> int | None:
    then = _parse_utc(raw)
    return None if then is None else max(0, int((now - then).total_seconds()))


def _positive_seconds(raw: Any, default: float) -> float:
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return default
    return val if val > 0 else default


def compute_progress_status(status: dict[str, Any], now: dt.datetime) -> dict[str, Any]:
    """Whether training is moving, judged at ``now`` from what was observed and when (pure; no I/O).

    ``running``  the job reports a live stage and its step advanced within ``progress_stale_after_s``
    ``stale``    the job reports a live stage but no step advance was observed for longer than that
    ``stopped``  the last backend answer gave a terminal stage (that does not change with time)
    ``unknown``  no job, the backend has not answered for ``backend_stale_after_s``, or a live job whose
                 first step has not been seen yet

    Polling is not progress: only ``last_step_advanced_at`` (set when the observed step rises) counts, and a
    poll that fell back to cached logs does not count as a backend answer. Callers apply this when the status
    is READ, so a status file from an earlier session cannot look live.
    """
    stale_after = _positive_seconds(status.get("progress_stale_after_s"), PROGRESS_STALE_S)
    backend_after = _positive_seconds(status.get("backend_stale_after_s"), BACKEND_STALE_S)
    backend_age = _age_s(status.get("last_backend_success_at"), now)
    progress_age = _age_s(status.get("last_step_advanced_at"), now)
    stage = str(status.get("last_known_job_stage") or status.get("job_stage") or "").upper()
    last_poll_failed = bool(status.get("api_error"))

    if not status.get("configured") or not str(status.get("job_id") or "").strip():
        state, reason = "unknown", "no HF job is connected"
    elif backend_age is None:
        state, reason = "unknown", "the HF backend has not answered yet"
    elif stage in TERMINAL_STAGES:
        state, reason = "stopped", f"the job is {stage}"
    elif backend_age > backend_after:
        state, reason = "unknown", f"the HF backend has not answered for {backend_age} s"
    elif stage not in ACTIVE_STAGES:
        state, reason = "unknown", f"job stage {stage or 'UNKNOWN'}"
    elif progress_age is None:
        state, reason = "unknown", f"the job is {stage}; no training step observed yet"
    elif progress_age > stale_after:
        state, reason = "stale", f"the job is {stage} but no step advanced for {progress_age} s"
    else:
        state, reason = "running", f"step advanced {progress_age} s ago"
    if last_poll_failed and state != "unknown":
        reason += "; the last backend poll failed"
    return {
        "progress_status": state,
        "progress_status_reason": reason,
        "progress_age_s": progress_age,
        "backend_age_s": backend_age,
        "backend_ok": backend_age is not None and backend_age <= backend_after and not last_poll_failed,
        "progress_stale_after_s": stale_after,
        "backend_stale_after_s": backend_after,
    }


def _read_spend_ledger_usd(ledger_path: Path | None) -> float | None:
    """Sum recorded USD spend matching orrery_cloud_train.py (actual_usd for finalized_from_evidence, else estimated_usd)."""
    if ledger_path is None or not ledger_path.is_file():
        return None
    try:
        doc = json.loads(ledger_path.read_text(encoding="utf-8"))
        entries = doc.get("entries") or doc.get("launches") or []
        total = 0.0
        for e in entries:
            if not isinstance(e, dict):
                continue
            val = e.get("actual_usd") if e.get("status") == "finalized_from_evidence" else None
            if val is None:
                val = e.get("estimated_usd")
            if val is not None:
                total += float(val)
        return round(total, 4)
    except Exception:
        return None


def _resolve_extractor_script(run_dir: Path) -> Path | None:
    for cand in (OPS_ROOT / "neural_map" / "extractor.py", run_dir / "neural_map" / "extractor.py"):
        if cand.is_file():
            return cand
    return None


class HFCloudBridge:
    """Background HF Jobs telemetry + checkpoint-to-3D-map sync bridge for :8788 & :8789."""

    def __init__(self, run_dir: Path, python_exe: str | None = None, *, start_poller: bool = True) -> None:
        self.run_dir = Path(run_dir)
        self.relay_dir = self.run_dir / "cloud_relay"
        self.config_path = self.relay_dir / "active_relay.json"
        self.status_path = self.relay_dir / "cloud_status.json"
        self.metrics_path = self.relay_dir / "cloud_metrics.jsonl"
        self.live_log_path = self.relay_dir / "hf_job_live.log"
        self.ckpt_dir = self.relay_dir / "checkpoints"
        self.python_exe = python_exe or sys.executable

        self._lock = threading.Lock()
        self._status: dict[str, Any] = {"configured": False, "active": False}
        self._last_poll_ts = 0.0
        self._last_remote_ckpt_poll_ts = 0.0
        self._polling = False
        self._pulling_snapshot = False
        self._remote_latest: dict[str, Any] | None = None
        self._last_extracted_cloud_step: int = -1
        self._last_failed_pull_step: int = -1
        self._last_failed_pull_ts: float = 0.0
        self._pull_failures: int = 0            # consecutive failed pulls (pull thread writes, poll thread reads)
        self._pull_retry_after_ts: float = 0.0  # wall time before which no automatic pull is started
        # Exclusive lock on checkpoints/ for this bridge's lifetime: only its holder cleans up or pulls there.
        self._own_guard = threading.Lock()
        self._ckpt_lock_file: Any | None = None
        self._checkpoints_read_only = False
        self._last_snapshot_pull_msg: str | None = None
        # The bridge's clock (aware UTC). Read on the poll thread and by get_status(); tests replace it.
        self._clock = lambda: dt.datetime.now(dt.timezone.utc)

        self._load_cached_status()
        if self.ckpt_dir.is_dir() and self.owns_checkpoints():
            self._remove_pull_leftovers()
        if start_poller:
            threading.Thread(target=self._poll_loop, daemon=True).start()

    def _load_cached_status(self) -> None:
        if self.status_path.is_file():
            try:
                doc = json.loads(self.status_path.read_text(encoding="utf-8"))
                if isinstance(doc, dict):
                    self._status = doc
            except Exception:
                pass
        if self.ckpt_dir.is_dir():
            for meta in self.ckpt_dir.glob("*/meta.json"):
                try:
                    m = json.loads(meta.read_text(encoding="utf-8"))
                    cs = int(m.get("cloud_step") or 0)
                    if cs > self._last_extracted_cloud_step:
                        self._last_extracted_cloud_step = cs
                except Exception:
                    pass

    def owns_checkpoints(self) -> bool:
        """True when this bridge holds the exclusive lock on ``cloud_relay/checkpoints`` (taking it if it is free).

        A second bridge on the same run directory (another dashboard process, say) does not get it and stays
        read-only: it still polls and shows status, but never cleans up or pulls, because the staging folder
        and the training state there may be the first bridge's live data. It gets the lock on a later call
        once the holder has gone. Needs the directory to exist. Any thread.
        """
        with self._own_guard:
            if self._ckpt_lock_file is not None:
                return True
            try:
                self._ckpt_lock_file = _try_lock_file(self.ckpt_dir / ".bridge.lock")
            except OSError:
                self._ckpt_lock_file = None
            held = self._ckpt_lock_file is not None
            if not held and not self._checkpoints_read_only:
                print(
                    f"[hf-cloud-bridge] another bridge instance holds {self.ckpt_dir / '.bridge.lock'}: this one "
                    "runs read-only (status only; no snapshot pulls, no cleanup)",
                    file=sys.stderr,
                    flush=True,
                )
            self._checkpoints_read_only = not held
            return held

    def close(self) -> None:
        """Give up the checkpoints lock (process exit does the same). The poller thread, if any, keeps running."""
        with self._own_guard:
            if self._ckpt_lock_file is not None:
                _unlock_file(self._ckpt_lock_file)
                self._ckpt_lock_file = None

    def _remove_pull_leftovers(self) -> None:
        """Delete what a killed pull or a killed extraction left behind (bridge start, and before each pull).

        Callers hold the checkpoints lock (``owns_checkpoints``); without it nothing is deleted.

        ``checkpoints/_incoming`` is the staging folder of a pull, and a ``*.pt`` under ``hf_step_*`` is a full
        training state that is only kept while the extractor reads it. Both are several GiB; left in place
        they can keep the free-disk gate closed for good. Exported ``model.safetensors`` files and every
        ``meta.json`` stay. Only called when no pull of this bridge is running.
        """
        if not self.ckpt_dir.is_dir() or self._ckpt_lock_file is None:
            return
        shutil.rmtree(self.ckpt_dir / "_incoming", ignore_errors=True)
        for snap in self.ckpt_dir.glob("hf_step_*"):
            if not snap.is_dir():
                continue
            for orphan in snap.rglob("*.pt"):
                try:
                    orphan.unlink()
                except OSError:
                    pass

    def auto_pull_allowed(self) -> bool:
        """False while the back-off after a failed pull is running (a manual pull is not held back)."""
        return time.time() >= self._pull_retry_after_ts

    def _note_pull_failure(self, cloud_step: int, message: str) -> None:
        """Record a failed pull and push the next automatic one out (pull thread)."""
        now = time.time()
        if cloud_step > 0:
            self._last_failed_pull_step = cloud_step
        self._last_failed_pull_ts = now
        self._pull_failures += 1
        wait = pull_backoff_seconds(self._pull_failures)
        self._pull_retry_after_ts = now + wait
        self._last_snapshot_pull_msg = (
            f"{scrub_secrets(str(message))}; auto-retry in {int(wait // 60)} min (failure {self._pull_failures} in a row)"
        )
        print(f"[hf-cloud-bridge] snapshot pull failed: {self._last_snapshot_pull_msg}", file=sys.stderr, flush=True)

    def read_config(self) -> dict[str, Any] | None:
        if not self.config_path.is_file():
            return None
        try:
            doc = json.loads(self.config_path.read_text(encoding="utf-8"))
            return doc if isinstance(doc, dict) else None
        except Exception:
            return None

    def _poll_loop(self) -> None:
        while True:
            try:
                cfg = self.read_config()
                if cfg and cfg.get("active", True) and cfg.get("job_id"):
                    stage = str(self._status.get("job_stage") or "").upper()
                    job_changed = str(cfg.get("job_id") or "") != str(self._status.get("job_id") or "")
                    interval = 12.0 if (not stage or stage in ACTIVE_STAGES) else 45.0
                    if job_changed or (time.time() - self._last_poll_ts >= interval):
                        self.poll_once()
                else:
                    with self._lock:
                        if cfg is None:
                            self._status = {"configured": False, "active": False}
                        else:
                            self._status["configured"] = True
                            self._status["active"] = bool(cfg.get("active", False))
            except Exception:
                pass
            time.sleep(3.0)

    def _load_persisted_metrics(self) -> tuple[dict[int, dict[str, Any]], dict[int, dict[str, Any]]]:
        train_by_step: dict[int, dict[str, Any]] = {}
        eval_by_step: dict[int, dict[str, Any]] = {}
        if not self.metrics_path.is_file():
            return train_by_step, eval_by_step
        for ln in self.metrics_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
            except Exception:
                continue
            ev = r.get("event")
            st = r.get("step")
            if st is None:
                continue
            if ev == "train":
                train_by_step[int(st)] = r
            elif ev == "eval":
                eval_by_step[int(st)] = r
        return train_by_step, eval_by_step

    def _save_persisted_metrics(
        self,
        train_by_step: dict[int, dict[str, Any]],
        eval_by_step: dict[int, dict[str, Any]],
    ) -> None:
        rows: list[str] = []
        for k in sorted(train_by_step.keys()):
            rows.append(json.dumps(train_by_step[k], separators=(",", ":")))
        for k in sorted(eval_by_step.keys()):
            rows.append(json.dumps(eval_by_step[k], separators=(",", ":")))
        _atomic_write_text(self.metrics_path, "\n".join(rows) + ("\n" if rows else ""))

    def _poll_remote_latest(self, api: Any, ckpt_repo: str) -> dict[str, Any] | None:
        now = time.time()
        if now - self._last_remote_ckpt_poll_ts < 45.0 and self._remote_latest is not None:
            return self._remote_latest
        self._last_remote_ckpt_poll_ts = now
        try:
            from huggingface_hub import hf_hub_download

            tmp_dir = self.relay_dir / "_meta_cache"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            p = hf_hub_download(
                repo_id=ckpt_repo,
                repo_type="model",
                filename="latest.json",
                local_dir=str(tmp_dir),
                force_download=True,
            )
            doc = json.loads(Path(p).read_text(encoding="utf-8"))
            self._remote_latest = doc
            return doc
        except Exception:
            return self._remote_latest

    def poll_once(self) -> dict[str, Any]:
        with self._lock:
            if self._polling:
                return dict(self._status)
            self._polling = True
        try:
            cfg = self.read_config()
            if not cfg:
                st = {"configured": False, "active": False}
                with self._lock:
                    self._status = st
                    self._last_poll_ts = time.time()
                return st

            job_id = str(cfg.get("job_id") or "").strip()
            burst_index = int(cfg.get("burst_index") or 1)
            handoff_tokens = int(cfg.get("handoff_tokens") or 0)
            handoff_step = int(cfg.get("handoff_step") or 0)
            prior_cloud_tokens = int(cfg.get("prior_cloud_tokens") or 0)
            prior_spend_usd = float(cfg.get("prior_spend_usd") or 0.0)
            hourly_usd = float(cfg.get("hourly_usd") or 2.75)
            budget_cap_usd = float(cfg.get("budget_cap_usd") or 49.80)
            max_minutes = float(cfg.get("max_minutes") or 360.0)
            ckpt_repo = str(cfg.get("checkpoint_repo") or "")
            staging_repo = str(cfg.get("staging_repo") or "")
            staging_family = cfg.get("staging_family")
            flavor = str(cfg.get("flavor") or "rtx-pro-6000")
            gpu_name = str(cfg.get("gpu_name") or "NVIDIA RTX PRO 6000 Blackwell 96GB")
            ledger_path = Path(cfg["spend_ledger_path"]) if cfg.get("spend_ledger_path") else None

            now_utc = self._clock()
            with self._lock:
                prev_status = dict(self._status)
            # What was observed about THIS job on earlier polls (another job starts from nothing).
            prev = prev_status if str(prev_status.get("job_id") or "") == job_id else {}
            job_stage = "UNKNOWN"
            job_message = None
            hf_ns = str(cfg.get("hf_namespace") or os.environ.get("ORRERY_HF_NAMESPACE") or "").strip()
            job_url = cfg.get("job_url") or (f"https://huggingface.co/jobs/{hf_ns}/{job_id}" if (job_id and hf_ns) else None)
            created_at_iso = cfg.get("started_utc")
            elapsed_min = 0.0
            api_error = None
            raw_lines: list[str] = []

            if job_id:
                try:
                    from huggingface_hub import HfApi

                    api = HfApi()
                    ns_arg = hf_ns or None
                    jinfo = api.inspect_job(job_id=job_id, namespace=ns_arg)
                    jstatus = getattr(jinfo, "status", None)
                    job_stage = str(getattr(jstatus, "stage", None) or "UNKNOWN").upper()
                    raw_msg = getattr(jstatus, "message", None)
                    job_message = scrub_secrets(str(raw_msg)) if raw_msg is not None else None
                    job_url = getattr(jinfo, "url", None) or job_url
                    flavor = str(getattr(jinfo, "flavor", None) or flavor)
                    cat = getattr(jinfo, "created_at", None)
                    if isinstance(cat, dt.datetime):
                        if cat.tzinfo is None:
                            cat = cat.replace(tzinfo=dt.timezone.utc)
                        created_at_iso = cat.isoformat()
                        elapsed_min = max(0.0, (now_utc - cat).total_seconds() / 60.0)
                    raw_lines = [
                        scrub_secrets(str(x))
                        for x in api.fetch_job_logs(job_id=job_id, namespace=ns_arg, follow=False, tail=3500)
                    ]
                    if raw_lines:
                        _atomic_write_text(self.live_log_path, "\n".join(raw_lines) + "\n")
                    if ckpt_repo:
                        self._poll_remote_latest(api, ckpt_repo)
                except Exception as exc:
                    api_error = scrub_secrets(f"{type(exc).__name__}: {exc}")[:260]
                    if created_at_iso:
                        try:
                            c_dt = dt.datetime.fromisoformat(str(created_at_iso).replace("Z", "+00:00"))
                            elapsed_min = max(0.0, (now_utc - c_dt).total_seconds() / 60.0)
                        except Exception:
                            pass
                    if self.live_log_path.is_file():
                        raw_lines = self.live_log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            else:
                job_stage = "STANDBY"

            parsed = parse_hf_job_logs(
                raw_lines,
                job_id=job_id or "standby",
                burst_index=burst_index,
                handoff_tokens=handoff_tokens,
                handoff_step=handoff_step,
                prior_cloud_tokens=prior_cloud_tokens,
                tokens_are_cumulative=bool(cfg.get("tokens_are_cumulative", True)),
            )

            train_by_step, eval_by_step = self._load_persisted_metrics()
            ts_now = now_utc.isoformat()
            # Only a backend answer is an observation. After an API failure ``parsed`` holds the cached log:
            # it may describe the device and the last upload, but nothing in it is stamped as seen now.
            backend_ok = bool(job_id) and api_error is None
            if backend_ok:
                # A stored first-seen time is reused only for a row of THIS job. A relaunched job that replays
                # steps an earlier job already logged is seeing them for the first time now.
                def _first_seen(stored: dict[str, Any] | None) -> str:
                    if stored and str(stored.get("job_id") or "") == job_id and stored.get("time_utc"):
                        return str(stored["time_utc"])
                    return ts_now

                for r in parsed["trains"]:
                    r["time_utc"] = _first_seen(train_by_step.get(r["step"]))
                    train_by_step[int(r["step"])] = r
                for e in parsed["evals"]:
                    e["time_utc"] = _first_seen(eval_by_step.get(e["step"]))
                    eval_by_step[int(e["step"])] = e
                if parsed["trains"] or parsed["evals"]:
                    self._save_persisted_metrics(train_by_step, eval_by_step)

            all_trains = [train_by_step[k] for k in sorted(train_by_step.keys())]
            all_evals = [eval_by_step[k] for k in sorted(eval_by_step.keys())]
            last_train = all_trains[-1] if all_trains else {}
            last_eval = all_evals[-1] if all_evals else {}
            cur_job_last_train = parsed["trains"][-1] if parsed["trains"] else {}

            if job_stage in TERMINAL_STAGES:
                last_wall = float(cur_job_last_train.get("wall_seconds") or 0.0)
                if last_wall > 0:
                    elapsed_min = min(elapsed_min or max_minutes, (last_wall + 90.0) / 60.0)
                elapsed_min = min(elapsed_min, max_minutes)

            cur_burst_est_usd = round((min(elapsed_min, max_minutes) / 60.0) * hourly_usd, 3) if job_id else 0.0
            live_spent_usd = round(prior_spend_usd + cur_burst_est_usd, 2)
            ledger_usd = _read_spend_ledger_usd(ledger_path)
            budget_rem_usd = round(max(0.0, budget_cap_usd - live_spent_usd), 2)

            cloud_tokens = int(last_train.get("cloud_tokens") or prior_cloud_tokens or 0)
            global_tokens = handoff_tokens + cloud_tokens
            recent_tps = float(last_train.get("recent_tok_s") or last_train.get("tokens_per_sec") or 0.0)
            session_tps = float(last_train.get("tokens_per_sec") or 0.0)
            tok_per_usd = round((recent_tps * 3600.0) / hourly_usd, 0) if (recent_tps > 100 and hourly_usd > 0) else None
            relay_target_tokens = int(cfg.get("target_tokens") or (handoff_tokens + int(3.2e9)))

            tps_pts = [
                {
                    "step": r["step"],
                    "cloud_step": r["cloud_step"],
                    "tok_s": r.get("recent_tok_s") or r.get("tokens_per_sec"),
                    "session_tok_s": r.get("tokens_per_sec"),
                    "tokens": r["tokens"],
                }
                for r in all_trains
                if (r.get("recent_tok_s") or r.get("tokens_per_sec") or 0) > 0
            ]
            if len(tps_pts) > 60:
                stride = max(1, len(tps_pts) // 60)
                sampled = tps_pts[::stride]
                if sampled[-1]["step"] != tps_pts[-1]["step"]:
                    sampled.append(tps_pts[-1])
                tps_pts = sampled

            is_live_job = job_stage in ACTIVE_STAGES
            relay_active = bool(cfg.get("active", True)) and (is_live_job or bool(cfg.get("pin_view", True)))

            # --- freshness: five separate clocks, none of which is "we polled" -------------------------
            last_backend_success_at = ts_now if backend_ok else prev.get("last_backend_success_at")
            last_known_job_stage = job_stage if backend_ok else prev.get("last_known_job_stage")
            # Training moved only if this job's newest step is higher than the highest one seen before.
            progress_step = prev.get("progress_step")
            last_step_advanced_at = prev.get("last_step_advanced_at")
            cur_job_step = int(cur_job_last_train.get("step") or 0) if backend_ok else 0
            if cur_job_step > 0 and (progress_step is None or cur_job_step > int(progress_step)):
                progress_step = cur_job_step
                # first-observed time of that step (now, unless an earlier session already recorded it)
                last_step_advanced_at = cur_job_last_train.get("time_utc") or ts_now
            # The remote pointer is committed after its state file, so it names a durable artifact.
            remote = self._remote_latest if isinstance(self._remote_latest, dict) else {}
            try:
                ckpt_step = int(remote.get("step") or 0)
            except (TypeError, ValueError):
                ckpt_step = 0
            last_checkpoint_step = ckpt_step if ckpt_step > 0 else None
            pointer_time = _parse_utc(remote.get("updated_utc"))
            if last_checkpoint_step is None:
                last_checkpoint_uploaded_at = None
            elif pointer_time is not None:
                last_checkpoint_uploaded_at = pointer_time.isoformat()
            elif prev_status.get("last_checkpoint_step") == last_checkpoint_step and prev_status.get("last_checkpoint_uploaded_at"):
                last_checkpoint_uploaded_at = prev_status["last_checkpoint_uploaded_at"]
            else:
                last_checkpoint_uploaded_at = ts_now  # the pointer carries no time: when this step was first seen

            status_obj: dict[str, Any] = {
                "configured": True,
                "active": relay_active,
                "job_live": is_live_job,
                "label": cfg.get("label") or "Stage 1 HF Cloud Relay",
                "job_id": job_id,
                "job_url": job_url,
                "job_stage": job_stage,
                "job_message": job_message,
                "burst_index": burst_index,
                "flavor": flavor,
                "gpu_name": parsed["device_name"] or gpu_name,
                "hourly_usd": hourly_usd,
                "budget_cap_usd": budget_cap_usd,
                "prior_spend_usd": prior_spend_usd,
                "current_burst_est_usd": cur_burst_est_usd,
                "live_spent_usd": live_spent_usd,
                "budget_remaining_usd": budget_rem_usd,
                "budget_pct": round(min(100.0, (live_spent_usd / max(budget_cap_usd, 0.01)) * 100.0), 1),
                "spend_ledger_usd": ledger_usd,
                "max_minutes": max_minutes,
                "elapsed_minutes": round(elapsed_min, 1),
                "remaining_minutes": round(max(0.0, max_minutes - elapsed_min), 1) if is_live_job else 0.0,
                "created_at_utc": created_at_iso,
                "polled_utc": ts_now,  # same as last_poll_at (kept for older readers); NOT a training time
                "last_poll_at": ts_now,
                "last_backend_success_at": last_backend_success_at,
                "last_known_job_stage": last_known_job_stage,
                "last_step_advanced_at": last_step_advanced_at,
                "progress_step": progress_step,
                "last_checkpoint_uploaded_at": last_checkpoint_uploaded_at,
                "last_checkpoint_step": last_checkpoint_step,
                "last_eval_at": last_eval.get("time_utc"),
                "last_eval_step": last_eval.get("step"),
                "progress_stale_after_s": _positive_seconds(cfg.get("progress_stale_seconds"), PROGRESS_STALE_S),
                "backend_stale_after_s": _positive_seconds(cfg.get("backend_stale_seconds"), BACKEND_STALE_S),
                "handoff_tokens": handoff_tokens,
                "handoff_step": handoff_step,
                "cloud_tokens": cloud_tokens,
                "global_tokens": global_tokens,
                "target_tokens": relay_target_tokens,
                "cloud_step": last_train.get("cloud_step", 0),
                "global_step": last_train.get("step", handoff_step),
                "loss": last_train.get("loss"),
                "ce_loss": last_train.get("ce_loss"),
                "lr_mult": last_train.get("lr_mult"),
                "epoch": last_train.get("epoch"),
                "recent_tok_s": recent_tps or None,
                "session_tok_s": session_tps or None,
                "tok_per_usd": tok_per_usd,
                "peak_vram_mb": parsed["peak_vram_mb"],
                "last_eval": last_eval or None,
                "checkpoint_repo": ckpt_repo,
                "staging_repo": staging_repo,
                "staging_family": staging_family,
                "remote_latest": self._remote_latest,
                "last_upload_line": parsed["last_upload_line"],
                "last_phase_line": parsed["last_phase_line"],
                "log_line_count": len(raw_lines),
                "train_series": all_trains[-240:],
                "eval_series": all_evals[-40:],
                "tps_series": tps_pts,
                "pulling_snapshot": self._pulling_snapshot,
                "last_extracted_cloud_step": self._last_extracted_cloud_step,
                "last_snapshot_pull_msg": self._last_snapshot_pull_msg,
                "api_error": api_error,
            }
            status_obj.update(compute_progress_status(status_obj, now_utc))

            with self._lock:
                self._status = status_obj
                self._last_poll_ts = time.time()
            _atomic_write_json(self.status_path, status_obj)

            auto_pull = bool(cfg.get("auto_pull_neural_snapshots", True))
            if auto_pull and ckpt_repo and not self._pulling_snapshot:
                rem_step = int((self._remote_latest or {}).get("step") or 0)
                # after a failed pull the next automatic one waits 10 min, doubling to 2 h (pull_backoff_seconds)
                if self.auto_pull_allowed() and rem_step > self._last_extracted_cloud_step and (
                    job_stage == "COMPLETED" or (rem_step - max(0, self._last_extracted_cloud_step)) >= 600
                ):
                    self.pull_snapshot_async(prefer_safetensors=(job_stage == "COMPLETED"))

            return status_obj
        finally:
            with self._lock:
                self._polling = False

    def get_status(self) -> dict[str, Any]:
        """The last polled status, with the progress state judged at the time of this call (any thread)."""
        with self._lock:
            st = dict(self._status)
        st.update(compute_progress_status(st, self._clock()))
        st["snapshot_pulls_read_only"] = self._checkpoints_read_only
        return st

    def refresh_async(self) -> dict[str, Any]:
        threading.Thread(target=self.poll_once, daemon=True).start()
        return self.get_status()

    def connect_job(self, *, job_id: str | None = None, auto_detect: bool = False) -> dict[str, Any]:
        from huggingface_hub import HfApi

        api = HfApi()
        prior = self.read_config() or {}
        hf_ns = str(prior.get("hf_namespace") or os.environ.get("ORRERY_HF_NAMESPACE") or "").strip() or None
        chosen = None
        try:
            if auto_detect or not (job_id or "").strip():
                jobs = list(api.list_jobs(namespace=hf_ns))
                if not jobs:
                    return {"ok": False, "error": "No Hugging Face Jobs found on this account."}
                for j in jobs:
                    st = str(getattr(getattr(j, "status", None), "stage", None) or "").upper()
                    if st in ACTIVE_STAGES:
                        chosen = j
                        break
                if chosen is None:
                    chosen = jobs[0]
                eff_id = str(getattr(chosen, "id", "") or "")
            else:
                eff_id = str(job_id).strip()
                if not re.fullmatch(r"[A-Za-z0-9_-]{6,64}", eff_id):
                    return {"ok": False, "error": "Invalid HF Job ID format."}
                chosen = api.inspect_job(job_id=eff_id, namespace=hf_ns)
        except Exception as exc:
            return {"ok": False, "error": scrub_secrets(f"HF API error: {type(exc).__name__}: {exc}")}

        handoff_p = self.relay_dir / "handoff_receipt.json"
        handoff = json.loads(handoff_p.read_text(encoding="utf-8")) if handoff_p.is_file() else {}
        flavor = str(getattr(chosen, "flavor", None) or prior.get("flavor") or "rtx-pro-6000")
        url = getattr(chosen, "url", None) or prior.get("job_url")
        cfg = {
            **prior,
            "active": True,
            "pin_view": True,
            "hf_namespace": hf_ns or "",
            "label": prior.get("label") or f"HF Cloud Job ({flavor})",
            "job_id": eff_id,
            "job_url": url,
            "burst_index": int(prior.get("burst_index") or 1),
            "flavor": flavor,
            "gpu_name": prior.get("gpu_name") or ("NVIDIA RTX PRO 6000 Blackwell 96GB" if "rtx-pro-6000" in flavor else flavor),
            "hourly_usd": float(prior.get("hourly_usd") or (2.75 if "rtx-pro-6000" in flavor else 5.0)),
            "budget_cap_usd": float(prior.get("budget_cap_usd") or 49.80),
            "max_minutes": float(prior.get("max_minutes") or 350.0),
            "handoff_tokens": int(prior.get("handoff_tokens") or handoff.get("global_tokens") or 0),
            "handoff_step": int(prior.get("handoff_step") or handoff.get("step") or 0),
            "checkpoint_repo": prior.get("checkpoint_repo") or os.environ.get("ORRERY_CLOUD_CKPT_REPO", ""),
            "staging_repo": prior.get("staging_repo") or os.environ.get("ORRERY_CLOUD_STAGING_REPO", ""),
            "staging_family": prior.get("staging_family") or "pretrain_v4_fim",
            "auto_pull_neural_snapshots": True,
        }
        _atomic_write_json(self.config_path, cfg)
        st = self.poll_once()
        return {"ok": True, "job_id": eff_id, "job_stage": st.get("job_stage"), "cloud_relay": st}

    def disconnect_relay(self) -> dict[str, Any]:
        prior = self.read_config() or {}
        prior["active"] = False
        prior["pin_view"] = False
        _atomic_write_json(self.config_path, prior)
        with self._lock:
            self._status["active"] = False
            self._status["configured"] = True
        return {"ok": True, "message": "Switched viewers back to local 2-GPU mode (HF job itself is unaffected)."}

    def pull_snapshot_async(self, *, prefer_safetensors: bool = True) -> dict[str, Any]:
        if self.ckpt_dir.is_dir() and not self.owns_checkpoints():
            return {"ok": False, "status": "read_only", "error": "Another bridge instance owns this run's checkpoints."}
        with self._lock:
            if self._pulling_snapshot:
                return {"ok": True, "status": "already_pulling"}
            self._pulling_snapshot = True
        threading.Thread(
            target=self._pull_snapshot_worker,
            kwargs={"prefer_safetensors": prefer_safetensors},
            daemon=True,
        ).start()
        return {"ok": True, "status": "started"}

    def _pull_snapshot_worker(self, *, prefer_safetensors: bool = True) -> None:
        """Pull one checkpoint as a single bundle bound to one immutable Hub revision, then run the extractor.

        The repo's commit sha is resolved once; the file listing, ``latest.json`` and the weights are all read
        from that revision, so a pointer that moves while the pull runs cannot mix two checkpoints. The weights
        are the file ``latest.json`` names. The root ``model.safetensors`` is used only when it is that same
        artifact (the pointer names it, or the Hub lists it with the SHA-256 the pointer records). The
        downloaded file is hashed and checked before the snapshot is labelled; anything that does not add up
        is rejected and leaves no snapshot behind. Runs on the pull thread (one at a time, ``_pulling_snapshot``).

        With the current publisher the root branches never fire: its pointer always names the training state
        (``state/step_NNNNNN/training_state.pt``), whose hash an exported safetensors file cannot share, so
        every pull downloads that state (about 6 GiB) and ``prefer_safetensors`` has no effect. Using the
        end-of-burst export would need the publisher to bind it to a step (its release receipt); not built.
        """
        temp_dl_path: Path | None = None
        incoming: Path | None = None
        cloud_step = 0
        try:
            cfg = self.read_config() or {}
            ckpt_repo = str(cfg.get("checkpoint_repo") or "")
            if not ckpt_repo:
                self._last_snapshot_pull_msg = "No checkpoint_repo configured"
                return
            ext_script = _resolve_extractor_script(self.run_dir)
            if ext_script is None:
                self._last_snapshot_pull_msg = "Skipped pull: neural_map/extractor.py not found"
                return
            self.ckpt_dir.mkdir(parents=True, exist_ok=True)
            if not self.owns_checkpoints():
                self._last_snapshot_pull_msg = "Skipped pull: another bridge instance owns this run's checkpoints (read-only)"
                return
            self._remove_pull_leftovers()  # before measuring: a killed pull must not keep this gate closed
            du = shutil.disk_usage(str(self.run_dir.anchor or self.run_dir))
            if du.free < 18 * (1024 ** 3):
                self._last_snapshot_pull_msg = f"Skipped pull: free disk {du.free / (1024**3):.1f} GiB < 18 GiB"
                return

            from huggingface_hub import HfApi, hf_hub_download

            api = HfApi()
            # Resolve the branch head to a commit sha ONCE. Everything below names that revision.
            revision = str(getattr(api.model_info(repo_id=ckpt_repo), "sha", None) or "").strip().lower()
            if not _HEX40_RE.fullmatch(revision):
                raise SnapshotIdentityError("the Hub returned no commit sha for the checkpoint repo")
            info = api.model_info(repo_id=ckpt_repo, revision=revision, files_metadata=True)
            if str(getattr(info, "sha", None) or "").strip().lower() != revision:
                raise SnapshotIdentityError(f"listing of revision {revision[:12]} came back for another commit")
            files = {str(getattr(sib, "rfilename", "")): sib for sib in (getattr(info, "siblings", None) or [])}
            if "latest.json" not in files:
                self._last_snapshot_pull_msg = "No remote cloud checkpoint uploaded yet"
                return

            self.ckpt_dir.mkdir(parents=True, exist_ok=True)
            incoming = self.ckpt_dir / "_incoming"
            shutil.rmtree(incoming, ignore_errors=True)
            incoming.mkdir(parents=True, exist_ok=True)

            pointer_file = Path(
                hf_hub_download(
                    repo_id=ckpt_repo,
                    repo_type="model",
                    filename="latest.json",
                    revision=revision,
                    local_dir=str(incoming / "pointer"),
                    force_download=True,
                )
            )
            latest_doc = json.loads(pointer_file.read_text(encoding="utf-8"))
            if not isinstance(latest_doc, dict):
                raise SnapshotIdentityError("latest.json is not a JSON object")
            # The step comes from the pointer alone. The live job's step says nothing about an uploaded file.
            try:
                cloud_step = int(latest_doc.get("step") or 0)
            except (TypeError, ValueError):
                cloud_step = 0
            if cloud_step <= 0:
                self._last_snapshot_pull_msg = "Rejected pull: the latest.json pointer names no checkpoint step"
                return

            pointer_path = safe_repo_path(latest_doc.get("path"))
            pointer_sha = _hex64(latest_doc.get("sha256"))
            if pointer_path is None:
                raise SnapshotIdentityError(
                    f"the latest.json pointer for step {cloud_step} names no weight path, so no file in the repo "
                    "can be tied to that step"
                )
            root_is_pointer_artifact = ROOT_WEIGHTS in files and (
                pointer_path == ROOT_WEIGHTS
                or (pointer_sha is not None and _sibling_sha256(files[ROOT_WEIGHTS]) == pointer_sha)
            )
            if prefer_safetensors and root_is_pointer_artifact:
                repo_path = ROOT_WEIGHTS
            elif pointer_path in files:
                repo_path = pointer_path
            elif root_is_pointer_artifact:
                repo_path = ROOT_WEIGHTS
            else:
                raise SnapshotIdentityError(
                    f"the pointer for step {cloud_step} names {pointer_path}, which is not in revision {revision[:12]}"
                )
            listed_sha = _sibling_sha256(files[repo_path])
            if pointer_sha is not None and listed_sha is not None and listed_sha != pointer_sha:
                raise SnapshotIdentityError(
                    f"{repo_path} is listed with sha256 {listed_sha[:12]}, the pointer for step {cloud_step} "
                    f"records {pointer_sha[:12]}"
                )

            handoff_tokens = int(cfg.get("handoff_tokens") or 0)
            handoff_step = int(cfg.get("handoff_step") or 0)
            # Tokens follow the checkpoint step (the step also names the weight file). The pointer's
            # tokens_seen has been seen running ahead of its step by 65-191 steps, while the training log's
            # cloud tokens are always exactly cloud_step * tokens_per_step.
            tps_step = int(cfg.get("tokens_per_step") or 262144)
            cloud_tokens = cloud_step * tps_step
            global_tokens = handoff_tokens + cloud_tokens
            global_step = handoff_step + cloud_step

            staged = Path(
                hf_hub_download(
                    repo_id=ckpt_repo,
                    repo_type="model",
                    filename=repo_path,
                    revision=revision,
                    local_dir=str(incoming / "weights"),
                    force_download=True,
                )
            )
            weight_size = int(staged.stat().st_size)
            weight_sha = _sha256_file(staged)
            verified_by: list[str] = []
            for source, expected in (("pointer_sha256", pointer_sha), ("hub_lfs_sha256", listed_sha)):
                if expected is None:
                    continue
                if expected != weight_sha:
                    raise SnapshotIdentityError(
                        f"downloaded {repo_path} has sha256 {weight_sha[:12]}, {source} says {expected[:12]}"
                    )
                verified_by.append(source)
            pointer_size = latest_doc.get("size_bytes")
            if pointer_sha is not None and isinstance(pointer_size, int) and pointer_size != weight_size:
                raise SnapshotIdentityError(
                    f"downloaded {repo_path} is {weight_size} bytes, the pointer records {pointer_size}"
                )

            # Verified: only now does the file enter a snapshot folder and get a label.
            snap_folder = self.ckpt_dir / f"hf_step_{global_step:07d}"
            dl_path = snap_folder / repo_path
            dl_path.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staged, dl_path)
            weight_file = repo_path
            if repo_path != ROOT_WEIGHTS:
                temp_dl_path = dl_path  # a full training state: removed again once the extractor has read it

            _, eval_by_step = self._load_persisted_metrics()
            le = eval_at_or_before(eval_by_step.values(), global_step)
            meta = {
                "id": f"hf_step_{global_step:07d}",
                "source": "hf_cloud",
                "job_id": cfg.get("job_id"),
                "flavor": cfg.get("flavor"),
                "cloud_step": cloud_step,
                "step": global_step,
                "cloud_tokens": cloud_tokens,
                "global_tokens": global_tokens,
                "val_loss": le.get("val_loss"),
                "val_bpb": le.get("val_bpb"),
                # The eval is the newest one at or before this checkpoint, not a measurement of these weights.
                "eval_step": le.get("step"),
                "weight_file": weight_file,
                "timestamp_utc": self._clock().isoformat(),
                "identity_status": "bound",
                "hub_revision": revision,
                "weight_repo_path": repo_path,
                "weight_sha256": weight_sha,
                "weight_size_bytes": weight_size,
                "weight_verified_by": verified_by,
                "pointer": {
                    k: (scrub_secrets(latest_doc[k]) if isinstance(latest_doc[k], str) else latest_doc[k])
                    for k in ("step", "run_id", "path", "sha256", "size_bytes", "updated_utc")
                    if isinstance(latest_doc.get(k), (str, int))
                },
            }
            _atomic_write_json(snap_folder / "meta.json", meta)

            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = "-1"
            env["HIP_VISIBLE_DEVICES"] = "-1"
            env["ORRERY_RUN_DIR"] = str(self.run_dir)
            r = subprocess.run(
                [self.python_exe, "-u", str(ext_script), "--run-dir", str(self.run_dir)],
                cwd=str(ext_script.parent),
                env=env,
                capture_output=True,
                text=True,
                timeout=300,
            )
            # Exit 0 is not enough: the step counts as extracted only when its snapshot is really there.
            snap_json = self.run_dir / "neural_map" / "snapshots" / f"{meta['id']}.json"
            if r.returncode == 0 and not snap_json.is_file():
                self._note_pull_failure(
                    cloud_step,
                    scrub_secrets(f"Extractor exited 0 but wrote no {snap_json.name}: {(r.stdout or r.stderr)[-140:]}"),
                )
            elif r.returncode == 0:
                self._last_extracted_cloud_step = max(self._last_extracted_cloud_step, cloud_step)
                self._pull_failures = 0
                self._pull_retry_after_ts = 0.0
                self._last_snapshot_pull_msg = f"Extracted 3D Neural Map snapshot {global_tokens / 1e9:.3f}B · HF (s{global_step})"
            else:
                self._note_pull_failure(cloud_step, scrub_secrets(f"Extractor rc={r.returncode}: {(r.stderr or r.stdout)[-180:]}"))
        except Exception as exc:
            what = "Rejected pull" if isinstance(exc, SnapshotIdentityError) else f"Pull failed: {type(exc).__name__}"
            self._note_pull_failure(cloud_step, scrub_secrets(f"{what}: {exc}")[:260])
        finally:
            if incoming is not None:
                shutil.rmtree(incoming, ignore_errors=True)
            if temp_dl_path is not None:
                try:
                    temp_dl_path.unlink(missing_ok=True)
                except Exception:
                    pass
            with self._lock:
                self._pulling_snapshot = False
                self._status["pulling_snapshot"] = False
                self._status["last_extracted_cloud_step"] = self._last_extracted_cloud_step
                self._status["last_snapshot_pull_msg"] = self._last_snapshot_pull_msg
            try:
                _atomic_write_json(self.status_path, self._status)
            except Exception:
                pass
