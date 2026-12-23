"""Read-only watcher for an Orrery training run (HF cloud relay and/or local run): one line per event.

Cloud mode reads what the relay chain and the dashboard poller keep in ``<run-dir>/cloud_relay/``:
``cloud_status.json`` (job stage, tokens, loss, last eval, spend), ``chain_log.jsonl`` (burst
launches/submits) and ``hf_job_live.log`` (the job's own log tail).
Local mode reads ``<run-dir>/metrics.jsonl`` (train/eval/save/abort/run_start/diloco_sync events
from train_lm.py) and tails ``coordinator_live.log`` / ``worker_*_live.log`` (UTF-8 or the UTF-16
that PowerShell's Tee writes). It never writes to any of them, never talks to Hugging Face, and
never touches GPUs.

Cloud events: STAGE change, new EVAL, STALE poller (status not refreshed), STALL (tokens flat
while RUNNING), LOSS anomaly (NaN/inf or above a ceiling), BUDGET over cap, new CHAIN entries,
LOG error lines. Local events (prefixed ``LOCAL``): RUN_START, EVAL, milestone SAVE, ABORT, LOSS
or grad-norm anomaly, STALL (no train event for ``--stall-min`` after the run was seen training),
LOG error lines, WORKER ABSENT / BACK (DiLoCo remote worker missing from consecutive
``diloco_sync`` rounds, ``--absent-rounds``, default 2; silent for runs with no ``diloco_sync``).
Named local runs report exact local tokens and the latest observed same-run committed tokens,
with their synchronization step. Missing or invalid counters remain unknown.
Silence means nothing changed, so ``--heartbeat-min`` can add a status line.

Usage (e.g. as a Claude Code Monitor command, or in a terminal)::

    python -u orrery-zero/ops/relay_watch.py --run-dir "$ORRERY_RUN_DIR"            # auto: both if present
    python -u orrery-zero/ops/relay_watch.py --run-dir "$ORRERY_RUN_DIR" --mode local
    python -u orrery-zero/ops/relay_watch.py --once                                    # status line(s), exit

``--run-dir`` defaults to ``$ORRERY_RUN_DIR`` and then the current directory.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ERROR_RE = re.compile(
    r"Traceback|\bError\b|error:|out of memory|\bOOM\b|\bnan\b|\binf\b|Killed|FAILED|Exception",
    re.IGNORECASE,
)

WORKER_ABSENT_ROUNDS = 2  # consecutive diloco_sync rounds without remote tokens before WORKER ABSENT fires


@dataclass
class WatchState:
    stage: str | None = None
    last_eval: str | None = None
    tok_hist: list[tuple[float, int]] = field(default_factory=list)
    chain_lines: int = 0
    log_pos: int = 0
    stale_warned: bool = False
    stall_warned: bool = False
    loss_warned: bool = False
    budget_warned: bool = False


def _utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def load_status(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):  # missing or caught mid-write: try again next poll
        return None


def summary(st: dict[str, Any]) -> str:
    tok = st.get("global_tokens") or 0
    return (
        f"stage={st.get('job_stage')} burst={st.get('burst_index')} tok={tok / 1e9:.3f}B "
        f"step={st.get('global_step')} loss={st.get('loss')} tok/s={st.get('recent_tok_s')} "
        f"spent=${st.get('live_spent_usd')}/${st.get('budget_cap_usd')}"
    )


def check_status(
    st: dict[str, Any],
    ws: WatchState,
    *,
    now_s: float,
    now_utc: dt.datetime,
    stale_min: float,
    stall_min: float,
    loss_ceiling: float,
) -> list[str]:
    """Compare one status snapshot with the watch state; return event lines, update the state."""
    ev: list[str] = []
    stage = st.get("job_stage")
    if stage != ws.stage:
        ev.append(f"STAGE {ws.stage} -> {stage} burst={st.get('burst_index')} job={st.get('job_id')} msg={st.get('job_message')}")
        ws.stage = stage
        ws.tok_hist.clear()
        ws.stall_warned = False

    last_eval = st.get("last_eval")
    key = json.dumps(last_eval, sort_keys=True) if last_eval else None
    if key and key != ws.last_eval:
        ev.append(
            f"EVAL step={last_eval.get('step')} val_loss={last_eval.get('val_loss')} "
            f"val_bpb={last_eval.get('val_bpb')} | {summary(st)}"
        )
    ws.last_eval = key or ws.last_eval

    polled = st.get("polled_utc")
    if polled:
        try:
            polled_dt = dt.datetime.fromisoformat(polled)
            if polled_dt.tzinfo is None:
                polled_dt = polled_dt.replace(tzinfo=dt.timezone.utc)
            age = (now_utc - polled_dt).total_seconds() / 60
        except (ValueError, TypeError):
            age = 0.0
        if age > stale_min and not ws.stale_warned:
            ev.append(f"STALE poller: cloud_status.json last polled {age:.0f} min ago")
            ws.stale_warned = True
        elif age <= stale_min:
            ws.stale_warned = False

    loss = st.get("loss")
    if isinstance(loss, (int, float)) and not isinstance(loss, bool):
        bad = math.isnan(loss) or math.isinf(loss) or loss > loss_ceiling
        if bad and not ws.loss_warned:
            ev.append(f"LOSS anomaly loss={loss} step={st.get('global_step')}")
        ws.loss_warned = bad

    tokens = int(st.get("global_tokens") or 0)
    ws.tok_hist.append((now_s, tokens))
    ws.tok_hist[:] = [t for t in ws.tok_hist if now_s - t[0] <= stall_min * 60]
    span = ws.tok_hist[-1][0] - ws.tok_hist[0][0]
    flat = ws.tok_hist[-1][1] <= ws.tok_hist[0][1]
    if str(stage).upper() == "RUNNING" and flat and span >= stall_min * 60 * 0.9 and not ws.stall_warned:
        ev.append(f"STALL tokens flat at {tokens} for {span / 60:.0f} min while RUNNING")
        ws.stall_warned = True
    elif not flat:
        ws.stall_warned = False

    spent, cap = st.get("live_spent_usd"), st.get("budget_cap_usd")
    over = (
        isinstance(spent, (int, float))
        and not isinstance(spent, bool)
        and isinstance(cap, (int, float))
        and not isinstance(cap, bool)
        and spent > cap
    )
    if over and not ws.budget_warned:
        ev.append(f"BUDGET over cap: ${spent} > ${cap}")
    ws.budget_warned = over
    return ev


def new_chain_lines(path: Path, ws: WatchState) -> list[str]:
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    out = [f"CHAIN {line[:300]}" for line in lines[ws.chain_lines:]]
    ws.chain_lines = len(lines)
    return out


def _log_encoding(path: Path) -> str:
    """UTF-16 for PowerShell Tee/Out-File logs (BOM or NUL-interleaved ASCII), else UTF-8."""
    with path.open("rb") as f:
        head = f.read(64)
    if head.startswith((b"\xff\xfe", b"\xfe\xff")):
        return "utf-16-be" if head.startswith(b"\xfe\xff") else "utf-16-le"
    if len(head) >= 8 and head[1::2].count(0) >= len(head[1::2]) * 0.8:
        return "utf-16-le"
    return "utf-8"


def tail_new_text(path: Path, pos: int) -> tuple[str, int]:
    """Text appended to ``path`` since byte ``pos``; a shrunken file resumes at its end without replay."""
    if not path.exists():
        return "", pos
    size = path.stat().st_size
    if size < pos:
        return "", size
    enc = _log_encoding(path)
    if enc.startswith("utf-16"):
        pos -= pos % 2
    with path.open("rb") as f:
        f.seek(pos)
        raw = f.read()
    if enc.startswith("utf-16") and len(raw) % 2:
        raw = raw[:-1]
    return raw.decode(enc, "replace").lstrip("﻿"), pos + len(raw)


def error_lines(text: str, prefix: str, limit: int = 5) -> list[str]:
    hits = []
    for ln in text.splitlines():
        if not ERROR_RE.search(ln):
            continue
        # Ignore normal training-step progress lines while still surfacing crashes that mention loss=.
        if "loss=" in ln and not re.search(
            r"\b(?:traceback|fatal|abort|oom|out of memory)\b|(?:error|exception)\b|\bloss=(?:nan|inf)(?![a-zA-Z0-9_-])",
            ln,
            re.I,
        ):
            continue
        hits.append(ln.strip())
    return [f"{prefix} {ln[:300]}" for ln in hits[:limit]]


def new_log_errors(path: Path, ws: WatchState, limit: int = 5) -> list[str]:
    text, ws.log_pos = tail_new_text(path, ws.log_pos)
    return error_lines(text, "LOG", limit)


@dataclass
class LocalState:
    metrics_pos: int = 0
    run_id: str | None = None
    sync: dict[str, Any] = field(default_factory=dict)
    log_pos: dict[str, int] = field(default_factory=dict)
    last_train_s: float | None = None  # wall time we last saw a train event (None: run not seen training)
    last: dict[str, Any] = field(default_factory=dict)
    stall_warned: bool = False
    loss_warned: bool = False
    main_only_rounds: int = 0  # consecutive diloco_sync rounds with remote_tokens 0/missing
    absent_since: tuple[Any, Any] | None = None  # (step, time_utc) of the first main-only round of the streak
    worker_absent: bool = False  # WORKER ABSENT already reported and no return seen yet


def _reset_local_run(ls: LocalState, run_id: str | None) -> None:
    """Reset caller-owned local state on its polling thread."""
    ls.run_id = run_id
    ls.sync = {}
    ls.last = {}
    ls.last_train_s = None
    ls.stall_warned = ls.loss_warned = ls.worker_absent = False
    ls.main_only_rounds = 0
    ls.absent_since = None


def _local_tokens(d: dict[str, Any], ls: LocalState) -> str:
    """Format borrowed records without inferring any token counts."""
    if "run_id" not in d:
        return f"tok={(d.get('tokens') or 0) / 1e9:.3f}B"
    local = d.get("tokens")
    if type(local) is not int or local < 0:
        local = "unknown"
    sync = ls.sync if d.get("run_id") == ls.run_id else {}
    return (f"local_tokens={local} committed_tokens={sync.get('global_tokens_seen', 'unknown')} "
            f"sync_step={sync.get('step', 'unknown')}")


def local_summary(ls: LocalState) -> str:
    d = ls.last
    if not d:
        return "LOCAL no train events seen yet"
    return (f"LOCAL run={d.get('run_id')} step={d.get('step')} {_local_tokens(d, ls)} loss={d.get('loss')} "
            f"grad_norm={d.get('grad_norm')} tok/s={d.get('tokens_per_sec')} at={d.get('time_utc')}")


def check_local_events(
    lines: list[str], ls: LocalState, *, now_s: float, stall_min: float, loss_ceiling: float,
    absent_rounds: int = WORKER_ABSENT_ROUNDS,
) -> list[str]:
    """Turn new metrics.jsonl lines into events; also fire a one-shot STALL when training goes quiet."""
    ev: list[str] = []
    for line in lines:
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if not isinstance(d, dict):
            continue
        kind = d.get("event")
        rid = d.get("run_id")
        named = isinstance(rid, str) and bool(rid)
        if kind == "run_start":
            _reset_local_run(ls, rid if named else None)
        elif named and (ls.run_id is None or (kind == "train" and rid != ls.run_id)):
            _reset_local_run(ls, rid)
        if kind == "train":
            ls.last, ls.last_train_s, ls.stall_warned = d, now_s, False
            vals = [d.get("loss"), d.get("grad_norm")]
            loss_val = d.get("loss")
            bad = any(
                isinstance(v, (int, float)) and not isinstance(v, bool) and (math.isnan(v) or math.isinf(v))
                for v in vals
            ) or (
                isinstance(loss_val, (int, float)) and not isinstance(loss_val, bool) and loss_val > loss_ceiling
            )
            if bad and not ls.loss_warned:
                ev.append(f"LOCAL LOSS anomaly step={d.get('step')} loss={d.get('loss')} grad_norm={d.get('grad_norm')}")
            ls.loss_warned = bad
        elif kind == "eval":
            ev.append(f"LOCAL EVAL step={d.get('step')} val_loss={d.get('val_loss')} val_bpb={d.get('val_bpb')} "
                      f"{_local_tokens(d, ls)}")
        elif kind == "save" and d.get("milestone"):
            ev.append(f"LOCAL SAVE milestone step={d.get('step')} reason={d.get('reason')} path={d.get('path')}")
        elif kind == "abort":
            ev.append(f"LOCAL ABORT step={d.get('step')} reason={d.get('reason')} error={str(d.get('error'))[:200]}")
        elif kind == "run_start":
            ev.append(f"LOCAL RUN_START run={d.get('run_id')} resumed_from={d.get('resumed_from')}")
        elif kind == "diloco_sync":
            if named:
                if rid != ls.run_id:
                    continue
                ls.sync = {}
                if all(type(d.get(k)) is int and d[k] >= 0 for k in ("step", "global_tokens_seen")):
                    ls.sync = d
            remote = d.get("remote_tokens")
            if isinstance(remote, (int, float)) and not isinstance(remote, bool) and remote > 0:
                if ls.worker_absent:
                    ev.append(f"LOCAL WORKER BACK: step {d.get('step')} remote_tokens {remote}")
                ls.main_only_rounds, ls.absent_since, ls.worker_absent = 0, None, False
            else:
                if ls.main_only_rounds == 0:
                    ls.absent_since = (d.get("step"), d.get("time_utc"))
                ls.main_only_rounds += 1
                if ls.main_only_rounds >= absent_rounds and not ls.worker_absent:
                    step, when = ls.absent_since or (None, None)
                    ev.append(f"LOCAL WORKER ABSENT: last {ls.main_only_rounds} sync rounds main-only "
                              f"(remote_tokens 0) since step {step} / time {when}")
                    ls.worker_absent = True
    if ls.last_train_s is not None and not ls.stall_warned and now_s - ls.last_train_s >= stall_min * 60:
        ev.append(f"LOCAL STALL no train event for {(now_s - ls.last_train_s) / 60:.0f} min "
                  f"(last step={ls.last.get('step')})")
        ls.stall_warned = True
    return ev


def poll_local(run_dir: Path, ls: LocalState, *, now_s: float, stall_min: float, loss_ceiling: float,
               absent_rounds: int = WORKER_ABSENT_ROUNDS) -> list[str]:
    text, ls.metrics_pos = tail_new_text(run_dir / "metrics.jsonl", ls.metrics_pos)
    if text and not text.endswith("\n"):  # writer is mid-line: leave the partial line for the next poll
        partial = text.rsplit("\n", 1)[-1]
        text = text[: len(text) - len(partial)]
        ls.metrics_pos -= len(partial.encode("utf-8"))
    ev = check_local_events(text.splitlines(), ls, now_s=now_s, stall_min=stall_min, loss_ceiling=loss_ceiling,
                            absent_rounds=absent_rounds)
    for log in sorted(run_dir.glob("coordinator*_live.log")) + sorted(run_dir.glob("worker*_live.log")):
        new, ls.log_pos[log.name] = tail_new_text(log, ls.log_pos.get(log.name, 0))
        ev += error_lines(new, f"LOCAL LOG {log.name}:")
    return ev


def arm_local(run_dir: Path, ls: LocalState, *, now_s: float, stall_min: float) -> None:
    """Start at the current ends; count the run as training only if its last train event is recent."""
    _reset_local_run(ls, None)
    metrics = run_dir / "metrics.jsonl"
    if metrics.exists():
        # Read a bounded snapshot and leave the final incomplete record for poll_local.
        with metrics.open("rb") as stream:
            end = stream.seek(0, os.SEEK_END)
            start = max(0, end - 256 * 1024)
            stream.seek(start)
            raw = stream.read(end - start)
        if start:
            raw = raw.partition(b"\n")[2]
        complete, separator, partial = raw.rpartition(b"\n")
        ls.metrics_pos = end - len(partial)
        if not separator:
            complete = b""
            ls.metrics_pos = end - len(raw)
        check_local_events(complete.decode("utf-8", "replace").splitlines()[-400:], ls,
                           now_s=now_s, stall_min=stall_min, loss_ceiling=float("inf"))
        # Startup suppresses historical alerts; warnings still arm on newly polled records.
        ls.stall_warned = ls.loss_warned = ls.worker_absent = False
        ls.main_only_rounds, ls.absent_since = 0, None
        ls.last_train_s = None
        if ls.last:
            try:
                age = (_utcnow() - dt.datetime.fromisoformat(ls.last["time_utc"])).total_seconds()
            except (KeyError, TypeError, ValueError):
                age = float("inf")
            if 0 <= age < stall_min * 60:
                ls.last_train_s = now_s - age
    for log in list(run_dir.glob("coordinator*_live.log")) + list(run_dir.glob("worker*_live.log")):
        ls.log_pos[log.name] = log.stat().st_size


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run-dir", type=Path, default=Path(os.environ.get("ORRERY_RUN_DIR") or "."))
    p.add_argument("--interval", type=float, default=60.0, help="seconds between polls")
    p.add_argument("--stale-min", type=float, default=15.0, help="warn when status is older than this")
    p.add_argument("--stall-min", type=float, default=25.0, help="warn when tokens are flat this long while RUNNING")
    p.add_argument("--loss-ceiling", type=float, default=3.0)
    p.add_argument("--absent-rounds", type=int, default=WORKER_ABSENT_ROUNDS,
                   help="consecutive main-only diloco_sync rounds before LOCAL WORKER ABSENT")
    p.add_argument("--heartbeat-min", type=float, default=0.0, help="also print a status line this often (0 = off)")
    p.add_argument("--mode", choices=("auto", "cloud", "local", "both"), default="auto",
                   help="auto watches whichever of cloud_relay/cloud_status.json and metrics.jsonl exist")
    p.add_argument("--once", action="store_true", help="print status line(s) and exit")
    a = p.parse_args(argv)

    relay = a.run_dir / "cloud_relay"
    status_path = relay / "cloud_status.json"
    has_cloud, has_local = status_path.exists(), (a.run_dir / "metrics.jsonl").exists()
    cloud = a.mode in ("cloud", "both") or (a.mode == "auto" and has_cloud)
    local = a.mode in ("local", "both") or (a.mode == "auto" and has_local)
    st = load_status(status_path) if cloud else None
    if cloud and st is None:
        print(f"no readable {status_path}", file=sys.stderr)
        return 2
    if local and not has_local:
        print(f"no {a.run_dir / 'metrics.jsonl'}", file=sys.stderr)
        return 2
    if not (cloud or local):
        print(f"nothing to watch in {a.run_dir} (no cloud_relay/cloud_status.json, no metrics.jsonl)", file=sys.stderr)
        return 2

    def say(msg: str) -> None:
        print(f"[{_utcnow():%H:%MZ}] {msg}", flush=True)

    ws, ls = WatchState(), LocalState()
    now_s = time.time()
    log = relay / "hf_job_live.log"
    if cloud:
        check_status(st, ws, now_s=now_s, now_utc=_utcnow(), stale_min=a.stale_min,
                     stall_min=a.stall_min, loss_ceiling=a.loss_ceiling)
        new_chain_lines(relay / "chain_log.jsonl", ws)  # baseline: report only entries added from now on
        ws.log_pos = log.stat().st_size if log.exists() else 0
    if local:
        arm_local(a.run_dir, ls, now_s=now_s, stall_min=a.stall_min)

    def status_lines() -> list[str]:
        out = [summary(st)] if cloud and st is not None else []
        if local:
            out.append(local_summary(ls) + ("" if ls.last_train_s is not None else " (idle)"))
        return out

    if a.once:
        for line in status_lines():
            say(line)
        return 0
    for line in status_lines():
        say(f"armed: {line}")
    last_beat = time.time()
    while True:
        time.sleep(a.interval)
        events: list[str] = []
        if cloud:
            st = load_status(status_path) or st
            events += check_status(st, ws, now_s=time.time(), now_utc=_utcnow(), stale_min=a.stale_min,
                                   stall_min=a.stall_min, loss_ceiling=a.loss_ceiling)
            events += new_chain_lines(relay / "chain_log.jsonl", ws)
            events += new_log_errors(log, ws)
        if local:
            events += poll_local(a.run_dir, ls, now_s=time.time(), stall_min=a.stall_min, loss_ceiling=a.loss_ceiling,
                                absent_rounds=a.absent_rounds)
        if a.heartbeat_min and time.time() - last_beat >= a.heartbeat_min * 60:
            events += [f"BEAT {line}" for line in status_lines()]
            last_beat = time.time()
        for e in events:
            say(e)


if __name__ == "__main__":
    raise SystemExit(main())
