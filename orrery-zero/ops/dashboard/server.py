"""Orrery Command Center — Localhost-only (127.0.0.1) Training & Model Control Server.

Zero third-party web framework dependencies (Python stdlib ThreadingHTTPServer).
Security & safety invariants:
- Strictly binds to 127.0.0.1 only (never 0.0.0.0).
- Every POST route requires per-session X-Orrery-Token CSRF header + localhost Host/Origin check.
- Strictly allowlisted actions only — zero arbitrary command execution.
- Secrets (PSKs, HF tokens, bearer strings) are automatically scrubbed from log tails & responses.
- Checkpoint export and Model Playground ALWAYS run with CUDA_VISIBLE_DEVICES="" (0 MB GPU VRAM)
  so live 2-GPU training on RTX 5070 Ti is never disrupted.
"""
from __future__ import annotations

import argparse
import base64
import ctypes
import datetime as dt
import json
import math
import mimetypes
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import http_drain  # noqa: E402
from hf_cloud_bridge import HFCloudBridge, scrub_secrets  # noqa: E402

OPS_ROOT = Path(__file__).resolve().parent.parent
_SSH_HOST_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._@-]{0,127}$")
_SAFE_REMOTE_DIR_RE = re.compile(r"^[A-Za-z0-9_.:/\\ -]{1,240}$")

DASHBOARD_DIR = Path(__file__).resolve().parent
STATIC_DIR = DASHBOARD_DIR / "static"

DEFAULT_REPO_ROOT = Path(os.environ.get("ORRERY_REPO_ROOT") or Path(__file__).resolve().parents[3])
DEFAULT_RUN_DIR = Path(os.environ.get("ORRERY_RUN_DIR") or (Path.cwd() / "orrery_run"))
DEFAULT_STAGE2_SCRIPT = Path(os.environ.get("ORRERY_STAGE2_SCRIPT") or (DEFAULT_RUN_DIR / "stage2_hf_rtxpro6000_dryrun.ps1"))
DEFAULT_TOK_DIR = Path(os.environ.get("ORRERY_TOK_DIR") or (DEFAULT_RUN_DIR / "tokenizer"))
DEFAULT_PYTHON = Path(os.environ.get("ORRERY_PYTHON") or sys.executable)
DEFAULT_HF_REPO = os.environ.get("ORRERY_HF_REPO", "")
DEFAULT_NODE1_SSH_HOST = os.environ.get("ORRERY_NODE1_SSH_HOST", "")
DEFAULT_NODE1_WORK_DIR = os.environ.get("ORRERY_NODE1_WORK_DIR", "")
NODE1_UNCONFIGURED_MSG = (
    "Node1 status not configured: set ORRERY_NODE1_SSH_HOST on the dashboard server (see start_dashboard.ps1)."
)
NODE1_INVALID_HOST_MSG = (
    "Node1 status not configured: ORRERY_NODE1_SSH_HOST is set but is not a valid SSH host name "
    "(see start_dashboard.ps1)."
)


def node1_ssh_configured() -> bool:
    """True when ORRERY_NODE1_SSH_HOST holds a usable host. False means Node1 is never probed over SSH."""
    return bool(DEFAULT_NODE1_SSH_HOST) and _SSH_HOST_RE.fullmatch(DEFAULT_NODE1_SSH_HOST) is not None


def node1_unconfigured_message() -> str:
    return NODE1_INVALID_HOST_MSG if DEFAULT_NODE1_SSH_HOST else NODE1_UNCONFIGURED_MSG
DEFAULT_TOTAL_TOKENS = int(os.environ.get("ORRERY_TOTAL_TOKENS") or 15_000_000_000)
STAGE_MILESTONES_B = (0.5, 1.0, 2.5, 5.0, 7.5, 10.0, 12.75, 15.0)

SONDER_INFER_CANDIDATES: tuple[Path, ...] = tuple(
    Path(p) for p in (os.environ.get("ORRERY_SONDER_INFER_BIN", ""),) if p.strip()
)

def _is_confined_path(base_dir: Path, raw_rel: str) -> Path | None:
    """Resolve ``raw_rel`` inside ``base_dir`` strictly via ``Path.is_relative_to`` (rejecting absolute paths)."""
    if not raw_rel or "\x00" in raw_rel:
        return None
    rel_p = Path(raw_rel)
    if rel_p.is_absolute():
        return None
    root = base_dir.resolve()
    cand = (root / rel_p).resolve()
    return cand if cand.is_relative_to(root) else None


def read_text_auto(path: Path, max_bytes: int | None = None) -> str:
    """Read UTF-16LE (PowerShell Tee-Object) or UTF-8 files cleanly, optionally reading only the tail."""
    if not path.is_file():
        return ""
    size = path.stat().st_size
    with path.open("rb") as f:
        head = f.read(min(64, size))
        is_utf16 = head.startswith(b"\xff\xfe") or (len(head) >= 8 and head.count(b"\x00") > len(head) // 4)
        if max_bytes is not None and size > max_bytes:
            offset = size - max_bytes
            if is_utf16 and (offset % 2 == 1):
                offset += 1
            f.seek(offset)
            data = f.read()
        else:
            f.seek(0)
            data = f.read()
    if is_utf16:
        return data.decode("utf-16-le", errors="replace").lstrip("\ufeff")
    return data.decode("utf-8", errors="replace").lstrip("\ufeff")


def tail_lines(path: Path, n: int = 150, query: str = "") -> dict[str, Any]:
    if not path.is_file():
        return {"exists": False, "lines": [], "size_bytes": 0, "mtime_utc": None}
    st = path.stat()
    # Read generous tail bytes so we comfortably have n lines even for UTF-16LE
    read_bytes = min(st.st_size, max(256_000, n * 1024))
    text = read_text_auto(path, max_bytes=read_bytes)
    all_lines = [scrub_secrets(ln) for ln in text.splitlines() if ln.strip() != ""]
    if query:
        ql = query.lower()
        all_lines = [ln for ln in all_lines if ql in ln.lower()]
    return {
        "exists": True,
        "lines": all_lines[-n:],
        "total_matched": len(all_lines),
        "size_bytes": st.st_size,
        "mtime_utc": dt.datetime.fromtimestamp(st.st_mtime, tz=dt.timezone.utc).isoformat(),
    }


def find_value_residual_sonder_infer() -> Path | None:
    for c in SONDER_INFER_CANDIDATES:
        if not c.is_file():
            continue
        try:
            files = [c] + [d for d in c.parent.glob("*.dll") if "llama" in d.name.lower() or "sonder" in d.name.lower()]
            for fp in files:
                raw = fp.read_bytes()
                if b"attn_v_residual" in raw or b"value_residual" in raw:
                    return c
        except Exception:
            continue
    return None


def get_windows_memory_info() -> dict[str, Any]:
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    try:
        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
        return {
            "ram_total_gib": round(stat.ullTotalPhys / (1024**3), 2),
            "ram_free_gib": round(stat.ullAvailPhys / (1024**3), 2),
            "commit_total_gib": round(stat.ullTotalPageFile / (1024**3), 2),
            "commit_free_gib": round(stat.ullAvailPageFile / (1024**3), 2),
            "commit_free_pct": round((stat.ullAvailPageFile / max(stat.ullTotalPageFile, 1)) * 100.0, 1),
            "memory_load_pct": int(stat.dwMemoryLoad),
        }
    except Exception:
        return {}


_COORDINATOR_NEVER_MARKERS = (
    "dashboard", "neural_map", "relay_watch", "chain_relay_bursts",
    "resume_chain_after_burst", "checkpoint_pipeline", "extractor", "pytest",
)


def _norm_cmd(text: str) -> str:
    return text.replace("\\", "/").replace('"', "").lower()


def _run_dir_regex(run_dir: Path) -> "re.Pattern[str]":
    """Regex matching the normalised run dir only at a path boundary (not as a prefix of a sibling dir)."""
    text = str(run_dir)
    if os.name != "nt" and re.match(r"^(?:[A-Za-z]:[\\/]|\\\\)", text):
        # A Windows path named on a non-Windows host (the process list was read elsewhere): Path.resolve would prefix the cwd.
        resolved = text
    else:
        resolved = str(Path(run_dir).resolve())
    rd = _norm_cmd(resolved).rstrip("/")
    return re.compile(re.escape(rd) + r"(?=[/\s'\"]|$)")


def select_coordinator_pids(processes: list[tuple[int, str, str]], run_dir: Path, self_pid: int) -> list[int]:
    """Pick only this run's coordinator processes from (pid, name, command line) tuples.

    Matches python/powershell processes running ``launch_coordinator.ps1`` from ``run_dir``, or
    ``orrery.supervise_train`` / ``orrery.train_lm`` with ``run_dir`` (at a path boundary) on the
    command line. ``run_dir`` is resolved first. Never selects ``self_pid`` or any
    viewer/relay/export/test process (see ``_COORDINATOR_NEVER_MARKERS``).
    """
    rx = _run_dir_regex(run_dir)
    launcher_rx = re.compile(rx.pattern.replace(r"(?=", r"/launch_coordinator\.ps1(?=", 1))
    out: list[int] = []
    for pid, name, cmd in processes:
        if pid == self_pid:
            continue
        low_name = (name or "").lower()
        if "python" not in low_name and "powershell" not in low_name and "pwsh" not in low_name:
            continue
        norm = _norm_cmd(cmd or "")
        if not norm:
            continue
        # Remove the run-dir text so a run dir whose own name contains a marker is not self-excluding.
        scrubbed = rx.sub("", norm)
        if any(m in scrubbed for m in _COORDINATOR_NEVER_MARKERS):
            continue
        is_trainer = ("orrery.train_lm" in norm or "orrery.supervise_train" in norm) and rx.search(norm)
        if launcher_rx.search(norm) or is_trainer:
            out.append(int(pid))
    return out


def _proc_tuples(allp: list[dict[str, Any]]) -> list[tuple[int, str, str]]:
    return [(int(p["ProcessId"]), str(p.get("Name") or ""), str(p.get("CommandLine") or "")) for p in allp]


def list_windows_processes(timeout: float = 8.0) -> list[dict[str, Any]] | None:
    """Read-only python/powershell enumeration (Win32_Process). Returns None if enumeration failed."""
    ps = (
        "$ErrorActionPreference='Stop'; "
        "@(Get-CimInstance Win32_Process -Filter \"Name='python.exe' OR Name='pythonw.exe' OR "
        "Name='powershell.exe' OR Name='pwsh.exe'\" | "
        "Select-Object ProcessId,Name,WorkingSetSize,CommandLine) | ConvertTo-Json -Compress"
    )
    enc = base64.b64encode(ps.encode("utf-16-le")).decode("ascii")
    try:
        r = subprocess.run(["powershell.exe", "-NoProfile", "-EncodedCommand", enc], capture_output=True, text=True, timeout=timeout)
        if r.returncode != 0 or not r.stdout.strip():
            return None
        parsed = json.loads(r.stdout.strip())
    except Exception:
        return None
    if isinstance(parsed, dict):
        parsed = [parsed]
    if not isinstance(parsed, list):
        return None
    return [p for p in parsed if isinstance(p, dict) and p.get("ProcessId") is not None]


def _counter(value: Any) -> int | None:
    """Accept recorded nonnegative integer counters without coercing booleans, strings or floats."""
    return value if type(value) is int and value >= 0 else None


def _active_peer_losses(run_dir: Path, active_rid: str, run_ids: list[str]) -> tuple[int | None, str | None]:
    """Use one explicitly run-scoped coordinator log. Unmarked stderr cannot establish ownership.

    Logs may mirror each other, so select the largest observed count from a single source instead of
    summing them. Read-only and local to the caller, with no shared state or background work.
    """
    best: tuple[int, str] | None = None
    unattributed = False
    known = set(run_ids)
    names = {p.name for p in run_dir.glob("coordinator*_live*.log") if p.is_file()}
    for name in sorted(names):
        try:
            text = read_text_auto(run_dir / name, max_bytes=512_000)
        except OSError:
            # Rotation during polling cannot establish a zero-error observation.
            unattributed = True
            continue
        # Tokenize once per line regardless of the number of previous restarts.
        scope = None
        seen = False
        count = 0
        if active_rid not in text and "PeerLost:" not in text and "remote peer disconnected" not in text:
            continue
        for line in text.splitlines():
            mentioned = known.intersection(re.findall(r"[A-Za-z0-9_-]+", line))
            if mentioned:
                scope = next(iter(mentioned)) if len(mentioned) == 1 else None
                seen = seen or scope == active_rid
            drops = line.count("PeerLost:") or int("remote peer disconnected" in line)
            if drops and scope is None:
                unattributed = True
            elif scope == active_rid:
                count += drops
        if seen and (best is None or count > best[0]):
            best = count, name
    return best if best is not None and not unattributed else (None, None)


class CommandCenterState:
    """Thread-safe telemetry cache, process controller, and CPU-only job manager."""

    def __init__(self, run_dir: Path, port: int) -> None:
        self.run_dir = run_dir
        self.port = port
        self.csrf_token = secrets.token_hex(24)
        self.started_at = time.time()
        self.python_exe = str(DEFAULT_PYTHON if DEFAULT_PYTHON.is_file() else Path(sys.executable))

        self._lock = threading.Lock()
        self._gpu_cache: dict[str, Any] = {"ts": 0.0, "data": {}}
        self._proc_cache: dict[str, Any] = {"ts": 0.0, "data": {}}
        self._node1_cache: dict[str, Any] = {"ts": 0.0, "data": {"status": "initializing"}}
        self._node1_polling = False
        self._jobs: dict[str, dict[str, Any]] = {}
        self._job_counter = 0
        self.cloud_bridge = HFCloudBridge(run_dir=self.run_dir, python_exe=self.python_exe)

        # Kick off initial background Node1 health poll without blocking server startup
        self.refresh_node1_async(force=True)

    # ---- Metrics & Log Parsing ----
    def parse_metrics(self) -> dict[str, Any]:
        mpath = self.run_dir / "metrics.jsonl"
        if not mpath.is_file():
            return {"exists": False}

        runs: dict[str, list[dict[str, Any]]] = {}
        all_evals: list[dict[str, Any]] = []
        run_order: list[str] = []
        for raw in mpath.read_text(encoding="utf-8", errors="replace").splitlines():
            if not raw.strip():
                continue
            try:
                rec = json.loads(raw)
            except Exception:
                continue
            if not isinstance(rec, dict):
                continue
            rid = str(rec.get("run_id") or "unknown")
            if rid not in runs:
                runs[rid] = []
                run_order.append(rid)
            runs[rid].append(rec)
            if "val_loss" in rec and rec.get("val_loss") is not None:
                all_evals.append({
                    "run_id": rid,
                    "step": rec.get("step"),
                    "tokens": rec.get("tokens"),
                    "val_loss": rec.get("val_loss"),
                    "val_bpb": rec.get("val_bpb"),
                    "time_utc": rec.get("time_utc"),
                })

        if not run_order:
            return {"exists": True, "active_run_id": None}

        active_rid = run_order[-1]
        active_rows = runs[active_rid]
        trains = [r for r in active_rows if r.get("event") == "train"]
        syncs = [r for r in active_rows if r.get("event") == "diloco_sync"]

        # Build deduplicated global train loss series across runs (keeping latest run when steps overlap)
        by_step: dict[int, dict[str, Any]] = {}
        for rid in run_order:
            for r in runs[rid]:
                if r.get("event") == "train" and _counter(r.get("step")) is not None:
                    st = int(r["step"])
                    by_step[st] = {
                        "step": st,
                        "loss": r.get("loss"),
                        "ce_loss": r.get("ce_loss"),
                        "grad_norm": r.get("grad_norm"),
                        "tokens": r.get("tokens"),
                        "tokens_per_sec": r.get("tokens_per_sec"),
                        "lr_mult": r.get("lr_mult"),
                        "run_id": rid,
                    }
        train_series = [by_step[k] for k in sorted(by_step.keys())]
        # Downsample cleanly if very long (keep <= 300 points + always latest)
        if len(train_series) > 300:
            stride = max(1, len(train_series) // 300)
            sampled = train_series[::stride]
            if sampled[-1]["step"] != train_series[-1]["step"]:
                sampled.append(train_series[-1])
            train_series = sampled

        # Deduplicate eval points by step (keep latest run)
        eval_by_step: dict[int, dict[str, Any]] = {}
        for e in all_evals:
            if _counter(e.get("step")) is not None:
                eval_by_step[int(e["step"])] = e
        eval_series = [eval_by_step[k] for k in sorted(eval_by_step.keys())]

        # Build sync rounds series (across all runs, keeping latest run on version collision)
        sync_by_ver: dict[int, dict[str, Any]] = {}
        for rid in run_order:
            rs = [r for r in runs[rid] if r.get("event") == "diloco_sync"]
            for idx, s in enumerate(rs):
                ver = _counter(s.get("version"))
                if ver is None:
                    continue
                committed_tps = None
                main_tps = None
                node1_tps = None
                dt_s = None
                if idx > 0 and s.get("time_utc") and rs[idx - 1].get("time_utc"):
                    try:
                        t0 = dt.datetime.fromisoformat(rs[idx - 1]["time_utc"].replace("Z", "+00:00"))
                        t1 = dt.datetime.fromisoformat(s["time_utc"].replace("Z", "+00:00"))
                        dt_s = (t1 - t0).total_seconds()
                        dg = int(s.get("global_tokens_seen", 0)) - int(rs[idx - 1].get("global_tokens_seen", 0))
                        dm = int(s.get("main_tokens", 0))
                        dr = int(s.get("remote_tokens", 0))
                        if dt_s > 1.0 and dg > 0:
                            committed_tps = round(dg / dt_s, 1)
                            main_tps = round(dm / dt_s, 1)
                            node1_tps = round(dr / dt_s, 1)
                    except Exception:
                        pass
                sync_by_ver[ver] = {
                    "version": ver,
                    "run_id": rid,
                    "step": s.get("step"),
                    "global_tokens_seen": s.get("global_tokens_seen"),
                    "main_tokens": s.get("main_tokens"),
                    "remote_tokens": s.get("remote_tokens"),
                    "remote_steps": s.get("remote_steps"),
                    "fp8_decay_active": s.get("fp8_decay_active", False),
                    "phase": s.get("phase"),
                    "dt_s": round(dt_s, 1) if dt_s is not None else None,
                    "committed_tok_s": committed_tps,
                    "main_tok_s": main_tps,
                    "node1_tok_s": node1_tps,
                    "time_utc": s.get("time_utc"),
                }
        sync_series = [sync_by_ver[k] for k in sorted(sync_by_ver.keys())]

        # Compute steady committed tok/s across active run's syncs (or last 5 valid rounds)
        steady_committed_tps = None
        steady_main_tps = None
        steady_node1_tps = None
        if len(syncs) >= 2:
            try:
                t0 = dt.datetime.fromisoformat(syncs[0]["time_utc"].replace("Z", "+00:00"))
                t1 = dt.datetime.fromisoformat(syncs[-1]["time_utc"].replace("Z", "+00:00"))
                dt_tot = (t1 - t0).total_seconds()
                dg_tot = int(syncs[-1]["global_tokens_seen"]) - int(syncs[0]["global_tokens_seen"])
                dm_tot = sum(int(s.get("main_tokens", 0)) for s in syncs[1:])
                dr_tot = sum(int(s.get("remote_tokens", 0)) for s in syncs[1:])
                if dt_tot > 1.0 and dg_tot > 0:
                    steady_committed_tps = round(dg_tot / dt_tot, 1)
                    steady_main_tps = round(dm_tot / dt_tot, 1)
                    steady_node1_tps = round(dr_tot / dt_tot, 1)
            except Exception:
                pass
        if steady_committed_tps is None:
            valid_rounds = [x for x in sync_series if x.get("run_id") == active_rid and x.get("committed_tok_s")]
            if valid_rounds:
                recent = valid_rounds[-5:]
                steady_committed_tps = round(sum(x["committed_tok_s"] for x in recent) / len(recent), 1)
                steady_main_tps = round(sum(x["main_tok_s"] or 0 for x in recent) / len(recent), 1)
                steady_node1_tps = round(sum(x["node1_tok_s"] or 0 for x in recent) / len(recent), 1)

        # Current cards use only the active run. Historical series remain available for charts.
        last_train = trains[-1] if trains else {}
        valid_syncs = [row for row in syncs if _counter(row.get("global_tokens_seen")) is not None
                       and _counter(row.get("step")) is not None]
        last_sync = valid_syncs[-1] if valid_syncs else {}
        last_eval = next((e for e in reversed(all_evals) if e["run_id"] == active_rid), {})
        diloco = any(row.get("event") == "diloco_sync" for rows in runs.values() for row in rows)
        gtok_available = bool(last_sync) or (not diloco and _counter(last_train.get("tokens")) is not None)
        gtok = _counter(last_sync.get("global_tokens_seen")) if last_sync else None
        if gtok is None:
            gtok = (_counter(last_train.get("tokens")) or 0) if not diloco else 0
        gtok_est = gtok
        main_tokens_per_step = None
        if last_sync:
            main_tokens = _counter(last_sync.get("main_tokens"))
            main_steps = _counter(last_sync.get("main_steps"))
            if main_tokens is not None and main_tokens > 0 and main_steps and main_tokens % main_steps == 0:
                main_tokens_per_step = main_tokens // main_steps
            train_step = _counter(last_train.get("step"))
            if main_tokens_per_step is not None and train_step is not None:
                gtok_est += max(0, train_step - last_sync["step"]) * main_tokens_per_step

        active_drops, peer_loss_source = _active_peer_losses(self.run_dir, active_rid, run_order)

        rate_for_eta = steady_committed_tps or float(last_train.get("tokens_per_sec") or 0) or 0.0
        next_stage_b = next((m for m in STAGE_MILESTONES_B if m * 1e9 > gtok_est), STAGE_MILESTONES_B[-1])
        eta_next_stage_h = round((next_stage_b * 1e9 - gtok_est) / (rate_for_eta * 3600.0), 2) if gtok_available and rate_for_eta > 100 else None
        eta_pre_decay_h = round(max(0.0, 12.75e9 - gtok_est) / (rate_for_eta * 3600.0), 1) if gtok_available and rate_for_eta > 100 else None
        eta_15b_h = round(max(0.0, DEFAULT_TOTAL_TOKENS - gtok_est) / (rate_for_eta * 3600.0), 1) if gtok_available and rate_for_eta > 100 else None

        return {
            "exists": True,
            "active_run_id": active_rid,
            "run_count": len(run_order),
            "step": last_train.get("step", 0),
            "main_tokens": last_train.get("tokens", 0),
            "global_tokens_committed": gtok if gtok_available else None,
            "global_tokens_est": gtok_est if gtok_available else None,
            "global_tokens_available": gtok_available,
            "main_tokens_per_step": main_tokens_per_step,
            "total_tokens_budget": DEFAULT_TOTAL_TOKENS,
            "progress_pct": round((gtok_est / DEFAULT_TOTAL_TOKENS) * 100.0, 3) if gtok_available else None,
            "next_stage_b": next_stage_b if gtok_available else None,
            "eta_next_stage_h": eta_next_stage_h,
            "eta_pre_decay_h": eta_pre_decay_h,
            "eta_15b_h": eta_15b_h,
            "loss": last_train.get("loss"),
            "grad_norm": last_train.get("grad_norm"),
            "lr_mult": last_train.get("lr_mult"),
            "main_step_tok_s": last_train.get("tokens_per_sec"),
            "steady_committed_tok_s": steady_committed_tps,
            "steady_main_tok_s": steady_main_tps,
            "steady_node1_tok_s": steady_node1_tps,
            "node1_share_pct": (
                round((steady_node1_tps / steady_committed_tps) * 100.0, 1)
                if steady_committed_tps and steady_node1_tps is not None and steady_committed_tps > 0
                else None
            ),
            "diloco_version": last_sync.get("version"),
            "fp8_decay_active": bool(last_sync.get("fp8_decay_active", False)),
            "phase": last_sync.get("phase"),
            "active_run_peer_lost": active_drops,
            "active_run_peer_lost_available": active_drops is not None,
            "active_run_peer_lost_source": peer_loss_source,
            "last_train_utc": last_train.get("time_utc"),
            "last_sync_utc": last_sync.get("time_utc"),
            "last_eval": last_eval,
            "train_series": train_series[-240:],
            "eval_series": eval_series,
            "sync_series": sync_series[-40:],
        }

    # ---- Hardware & Process Probes ----
    def get_main_gpu(self) -> dict[str, Any]:
        now = time.time()
        with self._lock:
            if now - self._gpu_cache["ts"] < 3.0 and self._gpu_cache["data"]:
                return self._gpu_cache["data"]
        info: dict[str, Any] = {"ok": False}
        try:
            r = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,clocks.sm",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=4,
            )
            if r.returncode == 0 and r.stdout.strip():
                parts = [p.strip() for p in r.stdout.strip().splitlines()[0].split(",")]
                if len(parts) >= 7:
                    def _opt_float(val: str) -> float | None:
                        try:
                            out = float(val)
                            return out if math.isfinite(out) else None
                        except ValueError:
                            return None

                    mem_used = _opt_float(parts[2])
                    mem_total = _opt_float(parts[3])
                    info = {
                        "ok": True,
                        "name": parts[0],
                        "util_pct": _opt_float(parts[1]),
                        "mem_used_mib": mem_used,
                        "mem_total_mib": mem_total,
                        "mem_free_mib": round(mem_total - mem_used, 1) if (mem_total is not None and mem_used is not None) else None,
                        "temp_c": _opt_float(parts[4]),
                        "power_w": _opt_float(parts[5]),
                        "clock_sm_mhz": _opt_float(parts[6]),
                    }
        except Exception as exc:
            info["error"] = str(exc)

        try:
            du = shutil.disk_usage(str(self.run_dir.anchor or self.run_dir))
            info["disk_free_gib"] = round(du.free / (1024**3), 2)
            info["disk_total_gib"] = round(du.total / (1024**3), 2)
        except Exception:
            pass
        info["host_mem"] = get_windows_memory_info() if sys.platform == "win32" else {}

        with self._lock:
            self._gpu_cache = {"ts": now, "data": info}
        return info

    def get_coordinator_process(self) -> dict[str, Any]:
        now = time.time()
        with self._lock:
            if now - self._proc_cache["ts"] < 3.0 and self._proc_cache["data"]:
                return self._proc_cache["data"]
        res: dict[str, Any] = {"running": False, "processes": []}
        try:
            allp = list_windows_processes(timeout=5)
            if allp is None:
                raise RuntimeError("process enumeration failed")
            keep = set(select_coordinator_pids(_proc_tuples(allp), self.run_dir, os.getpid()))
            procs = []
            for p in allp:
                if int(p["ProcessId"]) not in keep:
                    continue
                cmd = str(p.get("CommandLine") or "")
                role = ("supervisor" if ("supervise_train" in cmd or "supervisor" in cmd)
                        else ("trainer" if "orrery.train_lm" in cmd else "launcher"))
                procs.append({
                    "pid": p.get("ProcessId"),
                    "name": p.get("Name"),
                    "role": role,
                    "ws_mb": round(float(p.get("WorkingSetSize") or 0) / (1024**2), 1),
                })
            res = {
                "running": any(x["role"] in ("trainer", "supervisor") for x in procs),
                "processes": procs,
            }
        except Exception as exc:
            res["error"] = str(exc)
            res["unknown"] = True
        with self._lock:
            self._proc_cache = {"ts": now, "data": res}
        return res

    def _poll_node1_sync(self) -> dict[str, Any]:
        # Always include local worker_node1_live.log tail info even if SSH is slow
        wlog_info = tail_lines(self.run_dir / "worker_node1_live.log", n=6)
        data: dict[str, Any] = {
            "reachable": False,
            "worker_running": False,
            "checked_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "local_log_tail": wlog_info.get("lines", [])[-3:],
        }
        n1_script = r"""
$procs = @(Get-CimInstance Win32_Process | Where-Object {
  ($_.Name -match 'python|powershell') -and ($_.CommandLine -match 'optb-stage1|orrery\.train_lm')
} | Select-Object ProcessId,Name,WorkingSetSize,CommandLine)
$py = @($procs | Where-Object { $_.Name -match 'python' })
$os = Get-CimInstance Win32_OperatingSystem
$ev = @(Get-WinEvent -FilterHashtable @{LogName='System'; StartTime=(Get-Date).AddHours(-4)} -ErrorAction SilentlyContinue | Where-Object { $_.ProviderName -match 'Display|amdwddmg|WHEA|amdkmdag' })
$gw = if ($env:ORRERY_NODE1_WORK_DIR) { Get-ChildItem (Join-Path $env:ORRERY_NODE1_WORK_DIR "*watch*") -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending | Select-Object -First 1 } else { $null }
$gwTail = if ($gw) { @(Get-Content $gw.FullName -Tail 2) } else { @() }
@{
  worker_running = ($py.Count -gt 0)
  python_pids = @($py | ForEach-Object { @{ pid = $_.ProcessId; ws_mb = [math]::Round($_.WorkingSetSize/1MB,1) } })
  free_ram_gb = [math]::Round($os.FreePhysicalMemory/1MB, 1)
  total_ram_gb = [math]::Round($os.TotalVisibleMemorySize/1MB, 1)
  display_whea_4h = $ev.Count
  gpuwatch_tail = $gwTail
} | ConvertTo-Json -Compress -Depth 4
"""
        # "status" tells the card why there is no live reading: "unconfigured" (no SSH host set, so
        # nothing was probed), "unreachable" (a configured host did not answer) or "ok".
        if not node1_ssh_configured():
            data["status"] = "unconfigured"
            data["status_detail"] = node1_unconfigured_message()
            with self._lock:
                self._node1_cache = {"ts": time.time(), "data": data}
                self._node1_polling = False
            return data
        try:
            enc = base64.b64encode(n1_script.encode("utf-16-le")).decode("ascii")
            r = subprocess.run(
                [
                    "ssh",
                    "-o", "BatchMode=yes",
                    "-o", "StrictHostKeyChecking=yes",
                    "-o", "ConnectTimeout=5",
                    DEFAULT_NODE1_SSH_HOST,
                    f"powershell -NoProfile -EncodedCommand {enc}",
                ],
                capture_output=True,
                text=True,
                timeout=12,
            )
            if r.returncode == 0 and r.stdout.strip():
                # Find last JSON line
                for line in reversed(r.stdout.strip().splitlines()):
                    line = line.strip()
                    if line.startswith("{") and line.endswith("}"):
                        parsed = json.loads(line)
                        data.update(parsed)
                        data["reachable"] = True
                        break
            else:
                data["ssh_err"] = scrub_secrets((r.stderr or r.stdout or "").strip())[-200:]
        except Exception as exc:
            data["ssh_err"] = scrub_secrets(str(exc))[-200:]
        data["status"] = "ok" if data["reachable"] else "unreachable"
        with self._lock:
            self._node1_cache = {"ts": time.time(), "data": data}
            self._node1_polling = False
        return data

    def refresh_node1_async(self, force: bool = False) -> dict[str, Any]:
        with self._lock:
            age = time.time() - self._node1_cache["ts"]
            cur = dict(self._node1_cache["data"])
            should_spawn = (force or age > 20.0) and not self._node1_polling
            if should_spawn:
                self._node1_polling = True
        if should_spawn:
            threading.Thread(target=self._poll_node1_sync, daemon=True).start()
        return cur

    # ---- Checkpoints & Exports ----
    def list_checkpoints(self) -> dict[str, Any]:
        states: list[dict[str, Any]] = []
        candidates = list(self.run_dir.glob("*.pt")) + list(self.run_dir.glob("runs/**/*.pt"))
        seen: set[str] = set()
        for p in sorted(candidates, key=lambda x: x.stat().st_mtime, reverse=True):
            rp = str(p.resolve())
            if rp in seen:
                continue
            seen.add(rp)
            st = p.stat()
            states.append({
                "name": p.name,
                "rel_path": str(p.relative_to(self.run_dir)).replace("\\", "/"),
                "size_gib": round(st.st_size / (1024**3), 2),
                "mtime_utc": dt.datetime.fromtimestamp(st.st_mtime, tz=dt.timezone.utc).isoformat(),
            })

        exports: list[dict[str, Any]] = []
        exp_root = self.run_dir / "exports"
        if exp_root.is_dir():
            for d in sorted(exp_root.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
                if not d.is_dir():
                    continue
                hf_dir = d / "hf"
                ggufs = sorted(d.glob("*.gguf"))
                rec_path = d / "stage_receipt.json"
                receipt = None
                if rec_path.is_file():
                    try:
                        receipt = json.loads(rec_path.read_text(encoding="utf-8"))
                    except Exception:
                        pass
                exports.append({
                    "id": d.name,
                    "has_hf": (hf_dir / "config.json").is_file(),
                    "hf_rel": f"exports/{d.name}/hf",
                    "gguf_name": ggufs[0].name if ggufs else None,
                    "gguf_rel": f"exports/{d.name}/{ggufs[0].name}" if ggufs else None,
                    "gguf_mb": round(ggufs[0].stat().st_size / 1e6, 1) if ggufs else None,
                    "receipt": receipt,
                })

        eval_history: list[dict[str, Any]] = []
        elog = self.run_dir / "sonder_eval_log.jsonl"
        if elog.is_file():
            for ln in elog.read_text(encoding="utf-8", errors="replace").splitlines()[-20:]:
                if ln.strip():
                    try:
                        eval_history.append(json.loads(ln))
                    except Exception:
                        pass

        si_bin = find_value_residual_sonder_infer()
        return {
            "states": states[:30],
            "exports": exports,
            "eval_history": list(reversed(eval_history)),
            "hf_repo": DEFAULT_HF_REPO,
            "stage2_script_exists": DEFAULT_STAGE2_SCRIPT.is_file(),
            "sonder_infer_vr_ready": si_bin is not None,
            "sonder_infer_vr_path": str(si_bin) if si_bin else None,
        }

    # ---- Background Job Runner (CPU-only Export / Dry-run / Health) ----
    def start_job(self, kind: str, title: str, cmd: list[str], env_override: dict[str, str] | None = None, cwd: str | None = None) -> dict[str, Any]:
        with self._lock:
            self._job_counter += 1
            jid = f"job-{self._job_counter}-{int(time.time())}"
            job = {
                "id": jid,
                "kind": kind,
                "title": title,
                "status": "running",
                "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "finished_utc": None,
                "rc": None,
                "lines": [],
            }
            self._jobs[jid] = job

        def _worker() -> None:
            env = dict(os.environ)
            if env_override:
                env.update(env_override)
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=cwd,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
                assert proc.stdout is not None
                for line in proc.stdout:
                    clean = scrub_secrets(line.rstrip("\r\n"))
                    with self._lock:
                        job["lines"].append(clean)
                        if len(job["lines"]) > 500:
                            job["lines"] = job["lines"][-500:]
                rc = proc.wait()
                with self._lock:
                    job["rc"] = rc
                    job["status"] = "done" if rc == 0 else "failed"
                    job["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
            except Exception as exc:
                with self._lock:
                    job["lines"].append(scrub_secrets(f"[ERROR] {exc}"))
                    job["rc"] = -1
                    job["status"] = "failed"
                    job["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()

        threading.Thread(target=_worker, daemon=True).start()
        return {"id": jid, "kind": kind, "title": title, "status": "running"}

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._jobs.values())
        return [
            {
                "id": j["id"],
                "kind": j["kind"],
                "title": j["title"],
                "status": j["status"],
                "started_utc": j["started_utc"],
                "finished_utc": j["finished_utc"],
                "rc": j["rc"],
                "line_count": len(j["lines"]),
                "tail": j["lines"][-8:],
            }
            for j in reversed(items[-20:])
        ]

    def get_job_lines(self, jid: str, n: int = 200, query: str = "") -> dict[str, Any]:
        with self._lock:
            j = self._jobs.get(jid)
            lines = list(j["lines"]) if j else []
            status = j["status"] if j else "not_found"
        if query:
            ql = query.lower()
            lines = [ln for ln in lines if ql in ln.lower()]
        return {"exists": j is not None, "status": status, "lines": lines[-n:], "total_matched": len(lines)}

    # ---- Allowlisted Process Controls ----
    def control_coordinator(self, action: str) -> dict[str, Any]:
        if action not in ("start", "resume", "stop", "restart"):
            return {"ok": False, "error": f"Unsupported coordinator action: {action}"}
        proc_info = self.get_coordinator_process()
        if action in ("stop", "restart"):
            allp = list_windows_processes(timeout=10)
            if allp is None:
                return {"ok": False, "error": "Could not enumerate processes; nothing was stopped or relaunched."}
            pids = select_coordinator_pids(_proc_tuples(allp), self.run_dir, os.getpid())
            if pids:
                id_list = ",".join(str(int(x)) for x in pids)
                subprocess.run(
                    ["powershell.exe", "-NoProfile", "-Command", f"Stop-Process -Id {id_list} -Force -ErrorAction SilentlyContinue"],
                    capture_output=True, text=True, timeout=15,
                )
                remaining: list[int] = list(pids)
                for _ in range(10):
                    time.sleep(0.5)
                    again = list_windows_processes(timeout=10)
                    if again is None:
                        return {"ok": False, "error": "Stop sent, but could not re-enumerate processes to confirm; not relaunching."}
                    alive = set(select_coordinator_pids(_proc_tuples(again), self.run_dir, os.getpid()))
                    remaining = [x for x in pids if x in alive]
                    if not remaining:
                        break
                if remaining:
                    with self._lock:
                        self._proc_cache["ts"] = 0.0
                    return {"ok": False, "error": f"Coordinator processes still running after stop: {remaining}"}
            with self._lock:
                self._proc_cache["ts"] = 0.0
            if action == "stop":
                if not pids:
                    return {"ok": True, "message": "No coordinator processes found for this run; nothing to stop."}
                return {"ok": True, "message": "Stopped Main RTX 5070 Ti Coordinator processes cleanly."}
            time.sleep(3.0)

        if action in ("start", "resume", "restart"):
            if action != "restart" and proc_info.get("unknown"):
                return {"ok": False, "error": "Could not determine whether the coordinator is running; not launching."}
            if action != "restart" and proc_info.get("running"):
                return {"ok": False, "error": "Coordinator is already running; use Restart or Stop first."}
            launcher = self.run_dir / "launch_coordinator.ps1"
            if not launcher.is_file():
                return {"ok": False, "error": f"Missing {launcher}"}
            log_path = self.run_dir / "coordinator_live.log"
            CREATE_NEW_PROCESS_GROUP = 0x00000200
            CREATE_NO_WINDOW = 0x08000000  # not DETACHED_PROCESS: powershell.exe without a console exits rc 0, script never runs
            cflags = (CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW) if sys.platform == "win32" else 0
            log_fh = log_path.open("a", encoding="utf-8", errors="replace")
            try:
                subprocess.Popen(
                    ["powershell.exe", "-NoProfile", "-File", str(launcher)],
                    cwd=str(self.run_dir),
                    creationflags=cflags,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                )
            finally:
                log_fh.close()
            with self._lock:
                self._proc_cache["ts"] = 0.0
            return {"ok": True, "message": "Launched Main Coordinator (auto-resuming latest state)."}
        return {"ok": False, "error": "Unhandled action"}

    def control_node1(self, action: str) -> dict[str, Any]:
        if action not in ("start", "stop", "restart", "health"):
            return {"ok": False, "error": f"Unsupported Node1 action: {action}"}
        if action == "health":
            res = self._poll_node1_sync()
            out: dict[str, Any] = {"ok": bool(res.get("reachable")), "node1": res}
            if res.get("status") == "unconfigured":
                out["status"] = "unconfigured"
                out["error"] = node1_unconfigured_message()
            return out

        if not node1_ssh_configured():
            return {"ok": False, "status": "unconfigured", "error": node1_unconfigured_message()}
        if action in ("stop", "restart"):
            stop_n1 = (
                "Get-CimInstance Win32_Process | Where-Object { "
                "($_.Name -match 'python|powershell') -and ($_.ProcessId -ne $PID) "
                "-and (($_.CommandLine -match 'launch_worker|launch_node1_worker') "
                "-or (($_.CommandLine -match 'orrery\\.(train_lm|supervise_train)') -and ($_.CommandLine -match 'optb-stage1'))) "
                "-and ($_.CommandLine -notmatch 'dashboard|neural_map|relay_watch|chain_relay_bursts|resume_chain_after_burst|checkpoint_pipeline|extractor|pytest') "
                "} | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"
            )
            enc = base64.b64encode(stop_n1.encode("utf-16-le")).decode("ascii")
            subprocess.run(
                ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=8", DEFAULT_NODE1_SSH_HOST, f"powershell -NoProfile -EncodedCommand {enc}"],
                capture_output=True,
                text=True,
                timeout=15,
            )
            if action == "stop":
                self.refresh_node1_async(force=True)
                return {"ok": True, "message": "Stopped remote Node1 Worker processes."}
            time.sleep(2.0)

        if action in ("start", "restart"):
            if not DEFAULT_NODE1_WORK_DIR or not _SAFE_REMOTE_DIR_RE.fullmatch(DEFAULT_NODE1_WORK_DIR):
                return {"ok": False, "error": "ORRERY_NODE1_WORK_DIR is not configured or contains unsafe characters."}
            safe_dir = DEFAULT_NODE1_WORK_DIR.replace("'", "''")
            run_n1 = (
                f"& powershell.exe -NoProfile -File (Join-Path '{safe_dir}' 'launch_worker.ps1') "
                f"*>&1 | Tee-Object -FilePath (Join-Path '{safe_dir}' 'worker_live.log') -Append"
            )
            enc = base64.b64encode(run_n1.encode("utf-16-le")).decode("ascii")
            wlog = self.run_dir / "worker_node1_live.log"
            CREATE_NEW_PROCESS_GROUP = 0x00000200
            DETACHED_PROCESS = 0x00000008
            cflags = (CREATE_NEW_PROCESS_GROUP | DETACHED_PROCESS) if sys.platform == "win32" else 0
            wlog_fh = wlog.open("a", encoding="utf-8", errors="replace")
            try:
                subprocess.Popen(
                    [
                        "ssh",
                        "-o", "BatchMode=yes",
                        "-o", "StrictHostKeyChecking=yes",
                        "-o", "ServerAliveInterval=30",
                        "-o", "ServerAliveCountMax=6",
                        DEFAULT_NODE1_SSH_HOST,
                        f"powershell -NoProfile -EncodedCommand {enc}",
                    ],
                    cwd=str(self.run_dir),
                    creationflags=cflags,
                    stdout=wlog_fh,
                    stderr=subprocess.STDOUT,
                )
            finally:
                wlog_fh.close()
            self.refresh_node1_async(force=True)
            return {"ok": True, "message": "Launched remote Node1 DiLoCo Worker."}
        return {"ok": False, "error": "Unhandled action"}

    def trigger_export(self, opts: dict[str, Any]) -> dict[str, Any]:
        pipeline = OPS_ROOT / "checkpoint_pipeline.py"
        if not pipeline.is_file():
            pipeline = self.run_dir / "checkpoint_pipeline.py"
        if not pipeline.is_file():
            return {"ok": False, "error": f"Missing checkpoint_pipeline.py ({pipeline})"}
        outtype = str(opts.get("outtype") or "f16").lower()
        if outtype not in ("f16", "bf16", "f32"):
            return {"ok": False, "error": f"Invalid outtype {outtype}"}
        cmd = [self.python_exe, "-u", str(pipeline), "--run-dir", str(self.run_dir), "--outtype", outtype]
        if opts.get("skip_upload", True):
            cmd.append("--skip-upload")
        if opts.get("skip_smoke", False):
            cmd.append("--skip-smoke")
        stage_label = str(opts.get("stage_label") or "").strip()
        if stage_label:
            if not re.fullmatch(r"[A-Za-z0-9._\-]{1,40}", stage_label):
                return {"ok": False, "error": "Invalid stage_label characters"}
            cmd.extend(["--stage-label", stage_label])
        job = self.start_job(
            kind="export",
            title=f"CPU Checkpoint Export ({outtype}{', +HF upload' if not opts.get('skip_upload', True) else ''})",
            cmd=cmd,
            env_override={"CUDA_VISIBLE_DEVICES": "-1", "HIP_VISIBLE_DEVICES": "-1"},
            cwd=str(self.run_dir),
        )
        return {"ok": True, "job": job}

    def trigger_stage2_dryrun(self) -> dict[str, Any]:
        if not DEFAULT_STAGE2_SCRIPT.is_file():
            return {"ok": False, "error": f"Missing {DEFAULT_STAGE2_SCRIPT}"}
        r = subprocess.run(
            ["powershell.exe", "-NoProfile", "-File", str(DEFAULT_STAGE2_SCRIPT)],
            capture_output=True,
            text=True,
            timeout=20,
        )
        return {
            "ok": r.returncode == 0,
            "rc": r.returncode,
            "output": scrub_secrets((r.stdout or "") + ("\n" + r.stderr if r.stderr else "")),
        }

    def run_playground_cpu(self, body: dict[str, Any]) -> dict[str, Any]:
        """Strictly CPU-only (CUDA_VISIBLE_DEVICES='') inference via faithful PyTorch OrreryForCausalLM or Sonder-Inference."""
        prompt = str(body.get("prompt") or "")
        if not prompt or len(prompt) > 4000:
            return {"ok": False, "error": "Prompt must be 1..4000 characters."}
        max_new = max(1, min(256, int(body.get("max_new_tokens") or 64)))
        temp = max(0.0, min(1.5, float(body.get("temperature") or 0.0)))
        engine = str(body.get("engine") or "pytorch_cpu")
        source = str(body.get("source") or "latest_pt")

        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        env["HIP_VISIBLE_DEVICES"] = "-1"
        env["PYTHONPATH"] = str(DEFAULT_REPO_ROOT)

        # Resolve target safely inside run_dir only
        target_path: Path | None = None
        if source == "latest_pt":
            latest_list = self.list_checkpoints()["states"]
            if not latest_list:
                return {"ok": False, "error": "No saved .pt checkpoints found yet."}
            target_path = (self.run_dir / latest_list[0]["rel_path"]).resolve()
        else:
            cand = _is_confined_path(self.run_dir, source)
            if cand is None:
                return {"ok": False, "error": "Invalid model source path."}
            if not cand.exists():
                return {"ok": False, "error": f"Model source not found: {source}"}
            target_path = cand

        if engine == "sonder_infer_cpu":
            si_bin = find_value_residual_sonder_infer()
            if si_bin is None:
                return {"ok": False, "error": "No value_residual-capable sonder-infer.exe (SI patch 0004) built yet."}
            gguf = target_path if target_path.suffix == ".gguf" else next(target_path.parent.glob("*.gguf"), None)
            fallback_note = None
            if gguf is None and source != "latest_pt":
                # An explicitly chosen model without a GGUF must not be swapped for another stage's GGUF:
                # the output would be attributed to a model that never produced it.
                return {"ok": False, "error": f"{source} has no exported GGUF. Pick the PyTorch CPU engine for it, "
                        "or run the CPU GGUF export for this stage first."}
            if gguf is None:
                # Source left on latest_pt (a training state, no GGUF): use the newest exported GGUF and say so
                exps = self.list_checkpoints().get("exports") or []
                for e in exps:
                    if e.get("gguf_rel"):
                        cand_g = (self.run_dir / e["gguf_rel"]).resolve()
                        if cand_g.is_file():
                            gguf = cand_g
                            fallback_note = f"latest training state has no GGUF; ran newest exported GGUF {e.get('id')}"
                            break
            if gguf is None or not gguf.is_file():
                return {"ok": False, "error": "No exported GGUF found yet. Click 'Run CPU Export' in Checkpoints tab first."}
            t0 = time.perf_counter()
            r = subprocess.run(
                [
                    str(si_bin),
                    "generate",
                    "--backend", "llamacpp",
                    "--n-gpu-layers", "0",
                    "--model", str(gguf),
                    "--prompt", prompt,
                    "--max-tokens", str(max_new),
                    "--temperature", str(temp),
                ],
                capture_output=True,
                text=True,
                timeout=180,
                env=env,
            )
            dt_s = round(time.perf_counter() - t0, 2)
            out_txt = (r.stdout or "").strip()
            return {
                "ok": r.returncode == 0,
                "engine": "sonder_infer_cpu",
                "binary": si_bin.name,
                "model_file": gguf.name,
                "fallback_note": fallback_note,
                "gpu_vram_mb": 0,
                "wall_s": dt_s,
                "load_s": dt_s,
                "generated_tokens": max_new,
                "tok_per_s": round(max_new / max(dt_s, 1e-6), 2),
                "output": scrub_secrets(out_txt),
                "error": scrub_secrets((r.stderr or "").strip()[-400:]) if r.returncode != 0 else None,
            }

        # Default: 100% architecture-faithful PyTorch CPU OrreryForCausalLM subprocess (mmap=True -> low RAM, exits cleanly!)
        runner = r"""
import json, os, sys, time, traceback, warnings
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HIP_VISIBLE_DEVICES"] = "-1"
warnings.filterwarnings("ignore")

try:
    import torch
    from transformers import PreTrainedTokenizerFast
    from orrery.configuration_orrery import OrreryConfig
    from orrery.modeling_orrery import OrreryForCausalLM, unfuse_projection_state_dict

    cfg_in = json.loads(sys.stdin.read())
    target = Path(cfg_in["target"])
    tok_dir = Path(cfg_in["tok_dir"])
    prompt = cfg_in["prompt"]
    max_new = int(cfg_in["max_new"])
    temp = float(cfg_in["temp"])

    t_load0 = time.perf_counter()
    if target.is_dir():
        model = OrreryForCausalLM.from_pretrained(str(target), torch_dtype=torch.bfloat16)
        tok = PreTrainedTokenizerFast.from_pretrained(str(target))
    else:
        # mmap=True avoids paging the 4+ GB FP32 optimizer state into physical RAM!
        from orrery import train_lm as _train_lm
        torch.set_num_threads(min(8, os.cpu_count() or 4))
        payload = torch.load(target, map_location="cpu", weights_only=True, mmap=True)
        extra = payload.get("extra") or {}
        run_cfg = extra.get("run_config") or {}
        raw_sd = (
            payload.get("model_state_dict")
            or payload.get("model_state")
            or payload.get("model")
            or payload.get("state_dict")
        )
        if not isinstance(raw_sd, dict):
            raise RuntimeError(f"Checkpoint missing model_state_dict (keys={sorted(payload.keys())})")
        clean = {}
        for k, v in raw_sd.items():
            if not isinstance(v, torch.Tensor):
                continue
            nk = k.replace("._orig_mod.", ".").removeprefix("_orig_mod.")
            clean[nk] = v.detach().to(device="cpu", dtype=torch.float32 if v.is_floating_point() else v.dtype).clone()
        preset_name = extra.get("preset") or run_cfg.get("preset")
        cfg_kwargs = {}
        if preset_name and preset_name in _train_lm.PRESETS:
            cfg_kwargs.update(_train_lm.PRESETS[preset_name])
        arch_dict = run_cfg.get("model_config") or payload.get("model_config") or payload.get("config") or run_cfg.get("architecture") or {}
        cfg_kwargs.update({k: v for k, v in arch_dict.items() if not str(k).startswith("__")})
        if any(k.endswith(".value_lam") or ".value_lam" in k for k in clean):
            cfg_kwargs["attn_value_residual"] = True
        cfg_kwargs["fused_projections"] = False
        del payload, raw_sd
        config = OrreryConfig(**cfg_kwargs)
        if any(".qkv_proj." in k or ".gate_up_proj." in k for k in clean):
            clean = unfuse_projection_state_dict(clean, config)
        if getattr(config, "tie_word_embeddings", True) and "model.embed_tokens.weight" in clean:
            clean["lm_head.weight"] = clean["model.embed_tokens.weight"]
        model = OrreryForCausalLM(config)
        model.load_state_dict(clean, strict=False)
        del clean
        tok = PreTrainedTokenizerFast.from_pretrained(str(tok_dir))
    model.eval()
    load_s = round(time.perf_counter() - t_load0, 2)

    enc = tok(prompt, return_tensors="pt", add_special_tokens=False)
    in_ids = enc["input_ids"]
    t0 = time.perf_counter()
    with torch.no_grad():
        gen_kw = dict(
            input_ids=in_ids,
            max_new_tokens=max_new,
            use_cache=True,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
        )
        if temp > 1e-4:
            gen_kw.update(do_sample=True, temperature=temp, top_p=0.9)
        else:
            gen_kw.update(do_sample=False)
        out_ids = model.generate(**gen_kw)
    gen_s = round(time.perf_counter() - t0, 2)
    new_ids = out_ids[0, in_ids.shape[1]:].tolist()
    text = tok.decode(new_ids, skip_special_tokens=False)
    print("ORRERY_PG_JSON:" + json.dumps({
        "ok": True,
        "engine": "pytorch_cpu_orrery",
        "faithful_value_residual": bool(getattr(model.config, "attn_value_residual", False)),
        "gpu_vram_mb": 0,
        "load_s": load_s,
        "gen_s": gen_s,
        "generated_tokens": len(new_ids),
        "tok_per_s": round(len(new_ids) / max(gen_s, 1e-6), 2),
        "output": text,
    }), flush=True)
except Exception as exc:
    print("ORRERY_PG_JSON:" + json.dumps({
        "ok": False,
        "error": f"{type(exc).__name__}: {exc}\n" + traceback.format_exc()[-1200:],
    }), flush=True)
    raise SystemExit(1)
"""
        try:
            tok_dir_eff = (self.run_dir / "tokenizer") if (self.run_dir / "tokenizer").is_dir() else DEFAULT_TOK_DIR
            r = subprocess.run(
                [self.python_exe, "-c", runner],
                input=json.dumps({
                    "target": str(target_path),
                    "tok_dir": str(tok_dir_eff),
                    "prompt": prompt,
                    "max_new": max_new,
                    "temp": temp,
                }),
                capture_output=True,
                text=True,
                timeout=240,
                env=env,
            )
            for ln in reversed((r.stdout or "").splitlines()):
                if ln.startswith("ORRERY_PG_JSON:"):
                    res_obj = json.loads(ln.removeprefix("ORRERY_PG_JSON:"))
                    if isinstance(res_obj.get("error"), str):
                        res_obj["error"] = scrub_secrets(res_obj["error"])
                    return res_obj
            if r.returncode != 0:
                err_lines = [l for l in (r.stderr or "").splitlines() if "register_constant()" not in l and "KernelPreference" not in l and "ScaleCalculationMode" not in l]
                err_msg = "\n".join(err_lines[-15:]).strip() or f"CPU runner exited rc={r.returncode} (possible RAM/commit limit while loading {target_path.name})"
                return {"ok": False, "error": scrub_secrets(err_msg)}
            return {"ok": False, "error": "No JSON output from CPU runner."}
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": "CPU generation timed out (>240s). Try fewer max_new_tokens."}
        except Exception as exc:
            return {"ok": False, "error": scrub_secrets(str(exc))}


def merge_cloud_into_metrics(
    metrics: dict[str, Any], cloud: dict[str, Any], *, coordinator_running: bool
) -> dict[str, Any]:
    """Merge an active HF cloud relay into the unified Stage 1 telemetry (mutates and returns ``metrics``).

    ``cloud`` is ``HFCloudBridge.get_status()``. Its poll time is never a training time: ``last_train_utc``
    becomes the relay's ``last_step_advanced_at`` (the last observed step increase; None when no step of this
    job was seen), and the ETAs are extrapolated only while the relay's ``progress_status`` is ``running``.
    When it is ``stale``, ``stopped`` or ``unknown`` the tokens, step and curves are still merged (a pinned
    historical view stays usable) but the ETAs are None and ``eta_suspended`` says why. Pure apart from
    mutating ``metrics``; called on the request thread.
    """
    if not (cloud.get("active") and not coordinator_running):
        metrics["mode"] = "local_2gpu"
        return metrics
    metrics["exists"] = True
    c_gtok = int(cloud.get("global_tokens") or 0)
    loc_gtok = int(metrics.get("global_tokens_est") or 0)
    eff_gtok = max(loc_gtok, c_gtok)
    c_tps = float(cloud.get("recent_tok_s") or cloud.get("session_tok_s") or 0.0)
    rate_for_eta = c_tps if c_tps > 100 else float(metrics.get("steady_committed_tok_s") or 0.0)
    next_stage_b = next((m for m in STAGE_MILESTONES_B if m * 1e9 > eff_gtok), STAGE_MILESTONES_B[-1])
    progress_status = str(cloud.get("progress_status") or "unknown")
    progress_fresh = progress_status == "running"
    if not progress_fresh:
        rate_for_eta = 0.0  # an old throughput sample extrapolates to a date nobody can stand behind
    metrics["mode"] = "hf_cloud"
    metrics["progress_status"] = progress_status
    metrics["progress_status_reason"] = cloud.get("progress_status_reason")
    metrics["eta_suspended"] = not progress_fresh
    metrics["eta_suspended_reason"] = None if progress_fresh else cloud.get("progress_status_reason")
    available = _counter(cloud.get("global_tokens")) is not None or _counter(metrics.get("global_tokens_est")) is not None
    metrics["global_tokens_available"] = available
    if not available:
        rate_for_eta = 0.0
    metrics["global_tokens_committed"] = max(int(metrics.get("global_tokens_committed") or 0), c_gtok) if available else None
    metrics["global_tokens_est"] = eff_gtok if available else None
    metrics["progress_pct"] = round((eff_gtok / DEFAULT_TOTAL_TOKENS) * 100.0, 3) if available else None
    metrics["next_stage_b"] = next_stage_b if available else None
    metrics["eta_next_stage_h"] = round((next_stage_b * 1e9 - eff_gtok) / (rate_for_eta * 3600.0), 2) if rate_for_eta > 100 else None
    metrics["eta_pre_decay_h"] = round(max(0.0, 12.75e9 - eff_gtok) / (rate_for_eta * 3600.0), 1) if rate_for_eta > 100 else None
    metrics["eta_15b_h"] = round(max(0.0, DEFAULT_TOTAL_TOKENS - eff_gtok) / (rate_for_eta * 3600.0), 1) if rate_for_eta > 100 else None
    if cloud.get("global_step"):
        metrics["step"] = int(cloud["global_step"])
    if cloud.get("loss") is not None:
        metrics["loss"] = cloud["loss"]
    if cloud.get("lr_mult") is not None:
        metrics["lr_mult"] = cloud["lr_mult"]
    if c_tps > 0:
        metrics["steady_committed_tok_s"] = round(c_tps, 1)
    # The throughput figure is as old as the last step that produced it.
    metrics["throughput_sample_utc"] = cloud.get("last_step_advanced_at")
    if cloud.get("last_eval"):
        metrics["last_eval"] = cloud["last_eval"]
    # "Training updated" is the last observed step increase, never the time of a poll.
    metrics["last_train_utc"] = cloud.get("last_step_advanced_at")
    # Append HF cloud points onto the unified train & eval curves
    loc_tr = list(metrics.get("train_series") or [])
    c_tr = list(cloud.get("train_series") or [])
    if c_tr:
        merged_tr = loc_tr + c_tr
        if len(merged_tr) > 260:
            stride = max(1, len(merged_tr) // 260)
            sampled = merged_tr[::stride]
            if sampled[-1]["step"] != merged_tr[-1]["step"]:
                sampled.append(merged_tr[-1])
            merged_tr = sampled
        metrics["train_series"] = merged_tr
    c_ev = list(cloud.get("eval_series") or [])
    if c_ev:
        metrics["eval_series"] = list(metrics.get("eval_series") or []) + c_ev
    metrics["cloud_tps_series"] = list(cloud.get("tps_series") or [])
    return metrics


def make_handler(state: CommandCenterState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            # Quiet standard HTTP logs unless errors occur
            return

        def _send_json(self, payload: Any, code: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _drain_body(self) -> None:
            http_drain.drain_request_body(self)

        def _check_post_security(self) -> bool:
            host = (self.headers.get("Host") or "").split(":")[0].lower()
            if host not in ("127.0.0.1", "localhost"):
                self._drain_body()
                self._send_json({"ok": False, "error": "Forbidden host"}, HTTPStatus.FORBIDDEN)
                return False
            origin = self.headers.get("Origin")
            if origin:
                parsed = urllib.parse.urlparse(origin)
                if parsed.hostname not in ("127.0.0.1", "localhost"):
                    self._drain_body()
                    self._send_json({"ok": False, "error": "Forbidden origin"}, HTTPStatus.FORBIDDEN)
                    return False
            tok = self.headers.get("X-Orrery-Token") or ""
            if not secrets.compare_digest(tok, state.csrf_token):
                self._drain_body()
                self._send_json({"ok": False, "error": "Invalid CSRF token"}, HTTPStatus.FORBIDDEN)
                return False
            return True

        def _read_json_body(self) -> dict[str, Any]:
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                self.close_connection = True  # malformed length: treat as no body, as an empty POST
                return {}
            if length <= 0:
                return {}
            if length > 1_000_000:
                self.close_connection = True  # oversize: reject without waiting on the body
                return {}
            raw = self.rfile.read(length)
            try:
                val = json.loads(raw.decode("utf-8"))
                return val if isinstance(val, dict) else {}
            except Exception:
                return {}

        def _check_localhost_host(self) -> bool:
            host = (self.headers.get("Host") or "").split(":")[0].lower()
            if host and host not in ("127.0.0.1", "localhost"):
                self._send_json({"ok": False, "error": "Forbidden host"}, HTTPStatus.FORBIDDEN)
                return False
            return True

        def do_GET(self) -> None:
            if not self._check_localhost_host():
                return
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            if path == "/" or path == "/index.html":
                html_path = STATIC_DIR / "index.html"
                if not html_path.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                html = html_path.read_text(encoding="utf-8").replace("__ORRERY_CSRF_TOKEN__", state.csrf_token)
                raw = html.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if path.startswith("/static/"):
                rel = path.removeprefix("/static/")
                fp = _is_confined_path(STATIC_DIR, rel)
                if fp is None or not fp.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                ctype, _ = mimetypes.guess_type(str(fp))
                raw = fp.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", f"{ctype or 'application/octet-stream'}; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if path == "/api/status":
                si_bin = find_value_residual_sonder_infer()
                metrics = state.parse_metrics()
                cloud = state.cloud_bridge.get_status()
                coord = state.get_coordinator_process()
                merge_cloud_into_metrics(metrics, cloud, coordinator_running=bool(coord.get("running")))
                self._send_json({
                    "server_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                    "run_dir": str(state.run_dir),
                    "mode": metrics.get("mode", "local_2gpu"),
                    "metrics": metrics,
                    "cloud_relay": cloud,
                    "main_gpu": state.get_main_gpu(),
                    "coordinator": coord,
                    "node1": state.refresh_node1_async(force=False),
                    "jobs": state.list_jobs(),
                    "sonder_infer_vr_ready": si_bin is not None,
                    "sonder_infer_vr_binary": si_bin.name if si_bin else None,
                    "milestones_b": list(STAGE_MILESTONES_B),
                })
                return

            if path == "/api/checkpoints":
                self._send_json(state.list_checkpoints())
                return

            if path == "/api/logs":
                source = (qs.get("source") or ["coordinator"])[0]
                n = max(10, min(1000, int((qs.get("lines") or ["160"])[0])))
                q = (qs.get("q") or [""])[0]
                if source == "coordinator":
                    self._send_json(tail_lines(state.run_dir / "coordinator_live.log", n=n, query=q))
                elif source == "worker":
                    self._send_json(tail_lines(state.run_dir / "worker_node1_live.log", n=n, query=q))
                elif source == "metrics":
                    self._send_json(tail_lines(state.run_dir / "metrics.jsonl", n=n, query=q))
                elif source == "eval_log":
                    self._send_json(tail_lines(state.run_dir / "sonder_eval_log.jsonl", n=n, query=q))
                elif source == "hf_cloud":
                    self._send_json(tail_lines(state.run_dir / "cloud_relay" / "hf_job_live.log", n=n, query=q))
                elif source == "hf_metrics":
                    self._send_json(tail_lines(state.run_dir / "cloud_relay" / "cloud_metrics.jsonl", n=n, query=q))
                elif source.startswith("job:"):
                    self._send_json(state.get_job_lines(source.removeprefix("job:"), n=n, query=q))
                else:
                    self._send_json({"ok": False, "error": f"Unknown log source: {source}"}, HTTPStatus.BAD_REQUEST)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if not self._check_post_security():
                return
            path = urllib.parse.urlparse(self.path).path
            body = self._read_json_body()

            if path == "/api/control/coordinator":
                self._send_json(state.control_coordinator(str(body.get("action") or "")))
                return
            if path == "/api/control/node1":
                self._send_json(state.control_node1(str(body.get("action") or "")))
                return
            if path == "/api/control/export":
                self._send_json(state.trigger_export(body))
                return
            if path == "/api/control/stage2_dryrun":
                self._send_json(state.trigger_stage2_dryrun())
                return
            if path == "/api/playground/generate":
                self._send_json(state.run_playground_cpu(body))
                return
            if path == "/api/cloud/refresh":
                self._send_json({"ok": True, "cloud_relay": state.cloud_bridge.refresh_async()})
                return
            if path == "/api/cloud/connect":
                self._send_json(state.cloud_bridge.connect_job(
                    job_id=body.get("job_id"),
                    auto_detect=bool(body.get("auto_detect", False)),
                ))
                return
            if path == "/api/cloud/disconnect":
                self._send_json(state.cloud_bridge.disconnect_relay())
                return
            if path == "/api/cloud/pull_snapshot":
                self._send_json(state.cloud_bridge.pull_snapshot_async(prefer_safetensors=bool(body.get("prefer_safetensors", True))))
                return

            self._send_json({"ok": False, "error": f"Unknown POST route: {path}"}, HTTPStatus.NOT_FOUND)

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description="Orrery Command Center local web dashboard (127.0.0.1 only).")
    ap.add_argument("--port", type=int, default=8788)
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    args = ap.parse_args()

    state = CommandCenterState(run_dir=args.run_dir.resolve(), port=args.port)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(state))
    print(f"ORRERY_DASHBOARD_READY http://127.0.0.1:{args.port} (run_dir={state.run_dir})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
