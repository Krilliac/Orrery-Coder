"""Read-only watcher for an HF cloud relay run: prints one line per event worth acting on.

Reads the files the relay chain and the dashboard poller keep in ``<run-dir>/cloud_relay/``:
``cloud_status.json`` (job stage, tokens, loss, last eval, spend), ``chain_log.jsonl`` (burst
launches/submits) and ``hf_job_live.log`` (the job's own log tail). It never writes to them,
never talks to Hugging Face, and never touches GPUs.

Events: STAGE change, new EVAL, STALE poller (status not refreshed), STALL (tokens flat while
RUNNING), LOSS anomaly (NaN/inf or above a ceiling), BUDGET over cap, new CHAIN entries, LOG
error lines. Silence means nothing changed, so ``--heartbeat`` can add a periodic status line.

Usage (e.g. as a Claude Code Monitor command, or in a terminal)::

    python -u orrery-zero/ops/relay_watch.py --run-dir D:/OrreryRuns/<run>
    python -u orrery-zero/ops/relay_watch.py --once          # one status line and exit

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
            age = (now_utc - dt.datetime.fromisoformat(polled)).total_seconds() / 60
        except ValueError:
            age = 0.0
        if age > stale_min and not ws.stale_warned:
            ev.append(f"STALE poller: cloud_status.json last polled {age:.0f} min ago")
            ws.stale_warned = True
        elif age <= stale_min:
            ws.stale_warned = False

    loss = st.get("loss")
    if isinstance(loss, (int, float)):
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
    over = isinstance(spent, (int, float)) and isinstance(cap, (int, float)) and spent > cap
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


def new_log_errors(path: Path, ws: WatchState, limit: int = 5) -> list[str]:
    if not path.exists():
        return []
    size = path.stat().st_size
    if size < ws.log_pos:  # log was rotated/rewritten: resume from its current end, do not replay it
        ws.log_pos = size
        return []
    with path.open("rb") as f:
        f.seek(ws.log_pos)
        chunk = f.read().decode("utf-8", "replace")
    ws.log_pos = size
    hits = [ln for ln in chunk.splitlines() if ERROR_RE.search(ln) and "loss=" not in ln]
    return [f"LOG {ln[:300]}" for ln in hits[:limit]]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run-dir", type=Path, default=Path(os.environ.get("ORRERY_RUN_DIR") or "."))
    p.add_argument("--interval", type=float, default=60.0, help="seconds between polls")
    p.add_argument("--stale-min", type=float, default=15.0, help="warn when status is older than this")
    p.add_argument("--stall-min", type=float, default=25.0, help="warn when tokens are flat this long while RUNNING")
    p.add_argument("--loss-ceiling", type=float, default=3.0)
    p.add_argument("--heartbeat-min", type=float, default=0.0, help="also print a status line this often (0 = off)")
    p.add_argument("--once", action="store_true", help="print one status line and exit")
    a = p.parse_args(argv)

    relay = a.run_dir / "cloud_relay"
    status_path = relay / "cloud_status.json"
    st = load_status(status_path)
    if st is None:
        print(f"no readable {status_path}", file=sys.stderr)
        return 2

    def say(msg: str) -> None:
        print(f"[{_utcnow():%H:%MZ}] {msg}", flush=True)

    if a.once:
        say(summary(st))
        return 0

    ws = WatchState()
    check_status(st, ws, now_s=time.time(), now_utc=_utcnow(), stale_min=a.stale_min,
                 stall_min=a.stall_min, loss_ceiling=a.loss_ceiling)
    new_chain_lines(relay / "chain_log.jsonl", ws)  # baseline: report only entries added from now on
    log = relay / "hf_job_live.log"
    ws.log_pos = log.stat().st_size if log.exists() else 0
    say(f"armed: {summary(st)}")
    last_beat = time.time()
    while True:
        time.sleep(a.interval)
        st = load_status(status_path)
        events: list[str] = []
        if st is not None:
            events += check_status(st, ws, now_s=time.time(), now_utc=_utcnow(), stale_min=a.stale_min,
                                   stall_min=a.stall_min, loss_ceiling=a.loss_ceiling)
        events += new_chain_lines(relay / "chain_log.jsonl", ws)
        events += new_log_errors(log, ws)
        if a.heartbeat_min and st is not None and time.time() - last_beat >= a.heartbeat_min * 60:
            events.append(f"BEAT {summary(st)}")
            last_beat = time.time()
        for e in events:
            say(e)


if __name__ == "__main__":
    raise SystemExit(main())
