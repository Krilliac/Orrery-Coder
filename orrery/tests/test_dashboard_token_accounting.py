"""Offline regressions for active-run committed counts and coordinator log attribution."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest


@pytest.fixture
def server():
    path = Path(__file__).resolve().parents[2] / "orrery-zero/ops/dashboard/server.py"
    spec = importlib.util.spec_from_file_location("dashboard_token_accounting", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def parse(server, tmp_path, rows):
    (tmp_path / "metrics.jsonl").write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    state = server.CommandCenterState.__new__(server.CommandCenterState)
    state.run_dir = tmp_path
    return state.parse_metrics()


def row(event, step, **values):
    return dict(event=event, step=step, run_id="current", **values)


@pytest.mark.parametrize("batch", [131072, 262144])
def test_estimate_uses_the_active_sync_batch_and_keeps_committed_count(server, tmp_path, batch):
    out = parse(server, tmp_path, [
        row("diloco_sync", 29956, version=431, global_tokens_seen=6834356224,
            main_tokens=batch * 25, main_steps=25),
        row("train", 29970, tokens=5922881536),
    ])
    assert out["global_tokens_committed"] == 6834356224
    assert out["global_tokens_est"] == 6834356224 + 14 * batch
    assert out["main_tokens_per_step"] == batch
    assert out["global_tokens_available"] is True


@pytest.mark.parametrize("main_tokens,main_steps", [(None, None), (6553600, 0), (-1, 25),
                                                   (6553600, True), ("6553600", 25),
                                                   (6553601, 25), (6553600, 25.0)])
def test_invalid_batch_cannot_invent_progress(server, tmp_path, main_tokens, main_steps):
    out = parse(server, tmp_path, [
        row("diloco_sync", 50, version=1, global_tokens_seen=100000,
            main_tokens=main_tokens, main_steps=main_steps),
        row("train", 60, tokens=999999),
    ])
    assert out["global_tokens_committed"] == out["global_tokens_est"] == 100000
    assert out["main_tokens_per_step"] is None


def test_restart_does_not_borrow_previous_runs_counter_or_rate(server, tmp_path):
    out = parse(server, tmp_path, [
        dict(event="diloco_sync", step=100, version=1, run_id="previous",
             global_tokens_seen=8000000, main_tokens=100000, main_steps=10),
        dict(event="train", step=110, tokens=9999999, run_id="previous"),
        row("run_start", 20),
        row("train", 21, tokens=1000, tokens_per_sec=2000),
    ])
    assert out["active_run_id"] == "current"
    assert out["global_tokens_committed"] is out["global_tokens_est"] is out["progress_pct"] is None
    assert out["global_tokens_available"] is False
    assert out["eta_15b_h"] is None
    assert out["last_sync_utc"] is None
    assert out["diloco_version"] is None


def test_standalone_run_keeps_its_own_tokens(server, tmp_path):
    out = parse(server, tmp_path, [row("train", 10, tokens=9000)])
    assert out["global_tokens_available"] is True
    assert out["global_tokens_committed"] == out["global_tokens_est"] == 9000


@pytest.mark.parametrize("value", [None, True, -1, "7000000000", 7000000000.0])
def test_malformed_global_count_is_unknown_for_diloco(server, tmp_path, value):
    out = parse(server, tmp_path, [
        row("diloco_sync", 40, version=2, global_tokens_seen=value, main_tokens=1000, main_steps=10),
        row("train", 45, tokens=9999999),
    ])
    assert out["global_tokens_committed"] is out["global_tokens_est"] is out["progress_pct"] is None
    assert out["global_tokens_available"] is False


def test_empty_restarted_run_does_not_borrow_previous_train_or_eval(server, tmp_path):
    out = parse(server, tmp_path, [
        dict(event="train", step=100, tokens=8000, run_id="previous"),
        dict(event="eval", step=100, val_loss=1.2, run_id="previous"),
        row("run_start", 100),
    ])
    assert out["step"] == out["main_tokens"] == 0
    assert out["last_eval"] == {}


def test_unmarked_error_log_reports_unknown_instead_of_zero(server, tmp_path):
    (tmp_path / "coordinator_tps_live.err.log").write_text(
        "AsymmetricDiLoCo remote peer disconnected\n", encoding="utf-8")
    out = parse(server, tmp_path, [row("train", 10, tokens=100)])
    assert out["active_run_peer_lost"] is None
    assert out["active_run_peer_lost_available"] is False
    assert out["active_run_peer_lost_source"] is None


def test_run_scoped_current_error_log_is_used_and_mirrors_are_not_added(server, tmp_path):
    text = "run previous\nPeerLost: old\nrun current\nPeerLost: one\nPeerLost: two\n"
    for name in ("coordinator_tps_live.err.log", "coordinator_tps_live.log"):
        (tmp_path / name).write_text(text, encoding="utf-8")
    (tmp_path / "coordinator_live.log").write_text("run previous\nPeerLost: stale\n", encoding="utf-8")
    out = parse(server, tmp_path, [dict(event="train", step=1, run_id="previous", tokens=10),
                                  row("train", 2, tokens=20)])
    assert out["active_run_peer_lost"] == 2
    assert out["active_run_peer_lost_available"] is True
    assert out["active_run_peer_lost_source"] == "coordinator_tps_live.err.log"



def test_scoped_stdout_cannot_hide_unattributed_stderr_disconnect(server, tmp_path):
    (tmp_path / "coordinator_tps_live.log").write_text("run current\ntraining started\n", encoding="utf-8")
    (tmp_path / "coordinator_tps_live.err.log").write_text("remote peer disconnected\n", encoding="utf-8")
    out = parse(server, tmp_path, [row("train", 2, tokens=20)])
    assert out["active_run_peer_lost"] is None
    assert out["active_run_peer_lost_available"] is False


def test_unscoped_dropout_before_first_run_marker_stays_unknown(server, tmp_path):
    (tmp_path / "coordinator_live.log").write_text("PeerLost: old or new?\nrun current\n", encoding="utf-8")
    out = parse(server, tmp_path, [row("train", 2, tokens=20)])
    assert out["active_run_peer_lost"] is None


def test_unavailable_until_cloud_supplies_measured_progress(server, tmp_path):
    local = parse(server, tmp_path, [row("run_start", 100)])
    assert local["progress_pct"] is None
    unknown = server.merge_cloud_into_metrics(local.copy(), {"active": True}, coordinator_running=False)
    assert unknown["global_tokens_est"] is unknown["progress_pct"] is None
    cloud = server.merge_cloud_into_metrics(local.copy(), {"active": True, "global_tokens": 987654321}, coordinator_running=False)
    assert cloud["global_tokens_available"] is True
    assert cloud["global_tokens_est"] == cloud["global_tokens_committed"] == 987654321
    assert cloud["progress_pct"] > 0
