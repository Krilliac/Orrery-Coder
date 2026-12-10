"""CPU unit tests for orrery-zero/ops/relay_watch.py (read-only HF cloud relay watcher)."""
from __future__ import annotations

import datetime as dt
import importlib.util
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("ops_relay_watch", REPO_ROOT / "orrery-zero" / "ops" / "relay_watch.py")
assert _spec is not None and _spec.loader is not None
rw = importlib.util.module_from_spec(_spec)
sys.modules["ops_relay_watch"] = rw
_spec.loader.exec_module(rw)

T0 = dt.datetime(2026, 12, 10, 8, 0, tzinfo=dt.timezone.utc)
KW = dict(stale_min=15.0, stall_min=25.0, loss_ceiling=3.0)


def _st(**over):
    st = {"job_stage": "RUNNING", "burst_index": 2, "global_tokens": 1000, "global_step": 10,
          "loss": 1.2, "live_spent_usd": 5.0, "budget_cap_usd": 49.8, "polled_utc": T0.isoformat(),
          "last_eval": {"step": 10, "val_loss": 1.6, "val_bpb": 0.76}}
    st.update(over)
    return st


def _armed():
    ws = rw.WatchState()
    rw.check_status(_st(), ws, now_s=0, now_utc=T0, **KW)
    return ws


def test_quiet_when_nothing_changes():
    ws = _armed()
    assert rw.check_status(_st(global_tokens=2000), ws, now_s=60, now_utc=T0, **KW) == []


def test_stage_change_and_new_eval_are_reported_once():
    ws = _armed()
    ev = rw.check_status(_st(job_stage="COMPLETED", last_eval={"step": 20, "val_bpb": 0.7}), ws, now_s=60, now_utc=T0, **KW)
    assert any(e.startswith("STAGE RUNNING -> COMPLETED") for e in ev)
    assert any(e.startswith("EVAL step=20") for e in ev)
    again = rw.check_status(_st(job_stage="COMPLETED", last_eval={"step": 20, "val_bpb": 0.7}), ws, now_s=120, now_utc=T0, **KW)
    assert again == []


def test_stall_fires_only_after_window_and_rearms_on_progress():
    ws = _armed()
    for t in range(60, 22 * 60, 60):  # fires once >= 90% of the window has been flat
        assert not any("STALL" in e for e in rw.check_status(_st(), ws, now_s=t, now_utc=T0, **KW)), t
    ev = rw.check_status(_st(), ws, now_s=25 * 60, now_utc=T0, **KW)
    assert any(e.startswith("STALL") for e in ev)
    assert not any("STALL" in e for e in rw.check_status(_st(), ws, now_s=26 * 60, now_utc=T0, **KW))
    rw.check_status(_st(global_tokens=5000), ws, now_s=27 * 60, now_utc=T0, **KW)
    assert ws.stall_warned is False


def test_no_stall_when_not_running():
    ws = rw.WatchState()
    for t in range(0, 40 * 60, 60):
        assert not any("STALL" in e for e in rw.check_status(_st(job_stage="QUEUED"), ws, now_s=t, now_utc=T0, **KW))


def test_stale_poller_nan_loss_and_budget():
    ws = _armed()
    late = T0 + dt.timedelta(minutes=20)
    ev = rw.check_status(_st(loss=float("nan"), live_spent_usd=50.0, global_tokens=9), ws, now_s=60, now_utc=late, **KW)
    kinds = {e.split()[0] for e in ev}
    assert {"STALE", "LOSS", "BUDGET"} <= kinds
    ev2 = rw.check_status(_st(loss=float("nan"), live_spent_usd=50.0, global_tokens=99), ws, now_s=120, now_utc=late, **KW)
    assert ev2 == []  # each warning fires once until it clears


def test_chain_and_log_tail_report_only_new_lines(tmp_path: Path):
    ws = rw.WatchState()
    chain = tmp_path / "chain_log.jsonl"
    chain.write_text(json.dumps({"event": "old"}) + "\n", encoding="utf-8")
    assert len(rw.new_chain_lines(chain, ws)) == 1
    with chain.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"event": "job_submitted", "burst": 3}) + "\n")
    assert rw.new_chain_lines(chain, ws) == ['CHAIN {"event": "job_submitted", "burst": 3}']

    log = tmp_path / "hf_job_live.log"
    log.write_text("step 1 | loss=nan-free line ok\nTraceback (most recent call last):\n", encoding="utf-8")
    ws.log_pos = 0
    hits = rw.new_log_errors(log, ws)
    assert hits == ["LOG Traceback (most recent call last):"]
    assert rw.new_log_errors(log, ws) == []
    log.write_text("short\n", encoding="utf-8")  # rewritten smaller: skip, do not replay
    assert rw.new_log_errors(log, ws) == []


def test_once_mode_prints_status(tmp_path: Path, capsys):
    (tmp_path / "cloud_relay").mkdir()
    (tmp_path / "cloud_relay" / "cloud_status.json").write_text(json.dumps(_st()), encoding="utf-8")
    assert rw.main(["--run-dir", str(tmp_path), "--once"]) == 0
    assert "stage=RUNNING" in capsys.readouterr().out
    assert rw.main(["--run-dir", str(tmp_path / "missing"), "--once"]) == 2
