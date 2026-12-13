"""CPU unit tests for orrery-zero/ops/relay_watch.py (read-only cloud relay + local run watcher)."""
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


def _train(step, loss=1.3, grad=0.1, t="2026-12-10T06:00:00+00:00"):
    return json.dumps({"event": "train", "run_id": "r1", "step": step, "loss": loss, "grad_norm": grad,
                       "tokens": step * 131072, "tokens_per_sec": 9500.0, "time_utc": t})


def test_local_events_eval_save_abort_runstart_and_anomaly():
    ls = rw.LocalState()
    lines = [
        json.dumps({"event": "run_start", "run_id": "r1", "resumed_from": "state.pt"}),
        _train(1),
        json.dumps({"event": "eval", "step": 1, "val_loss": 1.6, "val_bpb": 0.75, "tokens": 131072}),
        json.dumps({"event": "save", "step": 1, "milestone": True, "reason": "1B", "path": "m.pt"}),
        json.dumps({"event": "save", "step": 2, "milestone": False, "reason": "periodic", "path": "s.pt"}),
        _train(2, loss=float("nan")),
        "not json",
        json.dumps({"event": "abort", "step": 2, "reason": "nonfinite", "error": "loss is nan"}),
    ]
    ev = rw.check_local_events(lines, ls, now_s=0, stall_min=25, loss_ceiling=3.0)
    kinds = [e.split()[1] for e in ev]
    assert kinds == ["RUN_START", "EVAL", "SAVE", "LOSS", "ABORT"]
    assert "val_bpb=0.75" in ev[1]
    # anomaly fires once while it persists, re-arms after a clean step
    assert rw.check_local_events([_train(3, loss=float("inf"))], ls, now_s=1, stall_min=25, loss_ceiling=3.0) == []
    rw.check_local_events([_train(4)], ls, now_s=2, stall_min=25, loss_ceiling=3.0)
    assert ls.loss_warned is False


def test_local_stall_only_after_training_was_seen():
    idle = rw.LocalState()
    assert rw.check_local_events([], idle, now_s=10_000, stall_min=25, loss_ceiling=3.0) == []
    ls = rw.LocalState()
    rw.check_local_events([_train(1)], ls, now_s=0, stall_min=25, loss_ceiling=3.0)
    assert rw.check_local_events([], ls, now_s=24 * 60, stall_min=25, loss_ceiling=3.0) == []
    ev = rw.check_local_events([], ls, now_s=25 * 60, stall_min=25, loss_ceiling=3.0)
    assert len(ev) == 1 and ev[0].startswith("LOCAL STALL")
    assert rw.check_local_events([], ls, now_s=30 * 60, stall_min=25, loss_ceiling=3.0) == []
    rw.check_local_events([_train(2)], ls, now_s=31 * 60, stall_min=25, loss_ceiling=3.0)
    assert ls.stall_warned is False


def test_poll_local_reads_utf16_logs_and_keeps_partial_metrics_line(tmp_path: Path):
    metrics = tmp_path / "metrics.jsonl"
    metrics.write_text(_train(1) + "\n", encoding="utf-8")
    coord = tmp_path / "coordinator_live.log"
    coord.write_text("step 1 | loss=1.3\n", encoding="utf-16")  # BOM + UTF-16-LE, like PowerShell Tee
    ls = rw.LocalState()
    rw.arm_local(tmp_path, ls, now_s=0, stall_min=25)
    assert ls.last["step"] == 1 and ls.last_train_s is None  # old event: armed idle

    eval_line = json.dumps({"event": "eval", "step": 2, "val_loss": 1.5, "val_bpb": 0.7, "tokens": 1})
    with metrics.open("a", encoding="utf-8") as f:
        f.write(eval_line[:20])  # partial write
    with coord.open("a", encoding="utf-16-le") as f:
        f.write("RuntimeError: NCCL timeout\n")
    ev = rw.poll_local(tmp_path, ls, now_s=60, stall_min=25, loss_ceiling=3.0)
    assert ev == ["LOCAL LOG coordinator_live.log: RuntimeError: NCCL timeout"]
    with metrics.open("a", encoding="utf-8") as f:
        f.write(eval_line[20:] + "\n")
    ev = rw.poll_local(tmp_path, ls, now_s=120, stall_min=25, loss_ceiling=3.0)
    assert ev == ["LOCAL EVAL step=2 val_loss=1.5 val_bpb=0.7 tok=0.000B"]


def test_main_auto_mode_picks_what_exists(tmp_path: Path, capsys):
    (tmp_path / "metrics.jsonl").write_text(_train(7) + "\n", encoding="utf-8")
    assert rw.main(["--run-dir", str(tmp_path), "--once"]) == 0
    out = capsys.readouterr().out
    assert "LOCAL run=r1 step=7" in out and "stage=" not in out
    assert rw.main(["--run-dir", str(tmp_path), "--once", "--mode", "cloud"]) == 2
    empty = tmp_path / "empty"
    empty.mkdir()
    assert rw.main(["--run-dir", str(empty), "--once"]) == 2


def _sync(step, remote=0, t="2026-12-11T06:44:03+00:00"):
    d = {"event": "diloco_sync", "time_utc": t, "step": step, "main_tokens": 6553600,
         "remote_tokens": remote, "remote_steps": 0 if not remote else 50,
         "remote_worker_id": None if not remote else "node1"}
    return json.dumps(d)


def _loc(lines, ls):
    return rw.check_local_events(lines, ls, now_s=0, stall_min=25, loss_ceiling=3.0)


def test_worker_absent_after_two_main_only_rounds():
    ls = rw.LocalState()
    ev = _loc([_sync(25781), _sync(25831)], ls)
    assert ev == ["LOCAL WORKER ABSENT: last 2 sync rounds main-only (remote_tokens 0) "
                  "since step 25781 / time 2026-12-11T06:44:03+00:00"]
    missing = rw.LocalState()  # a missing remote_tokens field counts as absent
    ev = _loc([json.dumps({"event": "diloco_sync", "step": 1}), json.dumps({"event": "diloco_sync", "step": 2})], missing)
    assert len(ev) == 1 and "since step 1" in ev[0]


def test_no_worker_alert_after_single_main_only_round():
    ls = rw.LocalState()
    assert _loc([_sync(1)], ls) == []
    assert _loc([_sync(2, remote=100)], ls) == []  # streak broken by a participating round
    assert _loc([_sync(3)], ls) == []


def test_worker_back_event_once():
    ls = rw.LocalState()
    _loc([_sync(1), _sync(2)], ls)
    ev = _loc([_sync(3, remote=6553600)], ls)
    assert ev == ["LOCAL WORKER BACK: step 3 remote_tokens 6553600"]
    assert _loc([_sync(4, remote=6553600)], ls) == []
    assert len(_loc([_sync(5), _sync(6)], ls)) == 1  # a new absence reports again


def test_worker_absent_not_repeated_while_unchanged():
    ls = rw.LocalState()
    assert len(_loc([_sync(1), _sync(2)], ls)) == 1
    assert _loc([_sync(3), _sync(4), _sync(5)], ls) == []


def test_no_worker_alert_without_diloco_events():
    ls = rw.LocalState()
    assert _loc([_train(1), _train(2), _train(3)], ls) == []
    ls2 = rw.LocalState()
    ev = rw.check_local_events([_sync(1), _sync(2), _sync(3)], ls2, now_s=0, stall_min=25,
                               loss_ceiling=3.0, absent_rounds=3)
    assert len(ev) == 1 and "last 3 sync rounds" in ev[0]


# Values below reproduce the observed local/synchronized counts at step 32,750.
def _counted(kind, run="r1", **fields):
    return json.dumps({"event": kind, "run_id": run, **fields})


def _counted_train(run="r1", **fields):
    return _counted("train", run, step=32750, tokens=6_651_641_856,
                    loss=1.242872, grad_norm=0.064425,
                    time_utc=T0.isoformat(), **fields)


def _counted_sync(run="r1", **fields):
    return _counted("diloco_sync", run, step=32731,
                    global_tokens_seen=7_642_808_320, **fields)


def _counted_eval(run="r1"):
    return _counted("eval", run, step=32750, tokens=6_651_641_856,
                    val_loss=1.5918, val_bpb=0.7262391665599225)


def test_named_local_and_committed_counts_are_distinct_exact_integers():
    ls = rw.LocalState()
    events = _loc([_counted("run_start"), _counted_sync(), _counted_train(),
                   _counted_eval()], ls)
    evaluation, = [event for event in events if event.startswith("LOCAL EVAL")]
    for output in (evaluation, rw.local_summary(ls)):
        assert "local_tokens=6651641856 committed_tokens=7642808320 sync_step=32731" in output
        assert "tok=6.652B" not in output


def test_named_missing_and_invalid_sync_counts_are_unknown():
    for bad in (None, True, -1, 7_642_808_320.0, "7642808320"):
        ls = rw.LocalState()
        fields = {"step": 32731}
        if bad is not None:
            fields["global_tokens_seen"] = bad
        events = _loc([_counted("run_start"), _counted_sync(), _counted_train(),
                       _counted("diloco_sync", **fields), _counted_eval()], ls)
        evaluation, = [event for event in events if event.startswith("LOCAL EVAL")]
        for output in (evaluation, rw.local_summary(ls)):
            assert "local_tokens=6651641856 committed_tokens=unknown" in output
            assert "committed_tokens=7642808320" not in output
    ls = rw.LocalState()
    _loc([_counted_train()], ls)
    assert "committed_tokens=unknown" in rw.local_summary(ls)


def test_named_zero_sync_count_is_valid():
    ls = rw.LocalState()
    _loc([_counted("run_start"),
          _counted("diloco_sync", step=0, global_tokens_seen=0),
          _counted_train()], ls)
    assert "committed_tokens=0 sync_step=0" in rw.local_summary(ls)


def test_named_counts_reset_on_new_run_and_ignore_foreign_sync():
    for explicit_start in (False, True):
        ls = rw.LocalState()
        _loc([_counted("run_start"), _counted_sync(), _counted_train()], ls)
        lines = [_counted("run_start", "r2")] if explicit_start else []
        events = _loc(lines + [_counted_train("r2"), _counted_sync("r1"),
                              _counted_eval("r2")], ls)
        evaluation, = [event for event in events if event.startswith("LOCAL EVAL")]
        for output in (evaluation, rw.local_summary(ls)):
            assert "committed_tokens=unknown" in output
            assert "7642808320" not in output


def test_arm_seeds_only_current_run_and_all_complete_sync_records(tmp_path: Path):
    metrics = tmp_path / "metrics.jsonl"
    for newer_sync in (False, True):
        current = [_counted("run_start", "r2")]
        if not newer_sync:
            current.append(_counted_sync("r2"))
        current.append(_counted_train("r2"))
        if newer_sync:
            current.append(_counted("diloco_sync", "r2", step=32756,
                                    global_tokens_seen=7_649_361_920))
        metrics.write_text("\n".join([_counted("run_start"), _counted_sync(),
                                      _counted_train(), *current]) + "\n", encoding="utf-8")
        ls = rw.LocalState()
        rw.arm_local(tmp_path, ls, now_s=0, stall_min=25)
        expected = ("committed_tokens=7649361920 sync_step=32756" if newer_sync
                    else "committed_tokens=7642808320 sync_step=32731")
        summary = rw.local_summary(ls)
        assert "LOCAL run=r2 step=32750" in summary and expected in summary


def test_arm_keeps_partial_sync_record_for_next_poll(tmp_path: Path):
    metrics = tmp_path / "metrics.jsonl"
    partial = _counted_sync()
    split = len(partial) // 2
    metrics.write_text(_counted("run_start") + "\n" + _counted_train() + "\n"
                       + partial[:split], encoding="utf-8")
    ls = rw.LocalState()
    rw.arm_local(tmp_path, ls, now_s=0, stall_min=25)
    assert "committed_tokens=unknown" in rw.local_summary(ls)
    with metrics.open("a", encoding="utf-8") as stream:
        stream.write(partial[split:] + "\n" + _counted_eval() + "\n")
    events = rw.poll_local(tmp_path, ls, now_s=1, stall_min=25, loss_ceiling=3.0)
    evaluation, = [event for event in events if event.startswith("LOCAL EVAL")]
    assert "local_tokens=6651641856 committed_tokens=7642808320 sync_step=32731" in evaluation
    assert rw.poll_local(tmp_path, ls, now_s=2, stall_min=25, loss_ceiling=3.0) == []


def test_arm_new_run_without_train_does_not_reuse_prior_count(tmp_path: Path):
    (tmp_path / "metrics.jsonl").write_text(
        "\n".join([_counted("run_start"), _counted_sync(), _counted_train(),
                   _counted("run_start", "r2")]) + "\n", encoding="utf-8")
    ls = rw.LocalState()
    rw.arm_local(tmp_path, ls, now_s=0, stall_min=25)
    assert rw.local_summary(ls) == "LOCAL no train events seen yet"
