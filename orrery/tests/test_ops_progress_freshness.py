"""CPU tests: the cloud bridge and the Command Center keep "we polled" apart from "training moved".

No network: ``huggingface_hub`` is a fake whose job stage, log lines and failures the test sets, and the
bridge's clock is a value the test advances.
"""
from __future__ import annotations

import datetime as dt
import importlib.util
import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
OPS_ROOT = REPO_ROOT / "orrery-zero" / "ops"
T0 = dt.datetime(2026, 1, 2, 12, 0, 0, tzinfo=dt.timezone.utc)
HANDOFF_STEP = 12600


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _step_line(step: int) -> str:
    return (
        f"step {step:5d}/20000 | seq=2048 | loss=1.5000 | ce=1.5000 | lr_mult=1.0000 | ep=0 | "
        f"tok={step * 262144:,} | 29,000 tok/s | wall={step * 9.0:.1f}s"
    )


def _eval_line(step: int) -> str:
    return f"  EVAL step {step} (wall={step * 9.0 + 3:.1f}s): {{'val_loss': 1.6, 'val_bpb': 0.75, 'val_ppl': 4.9}}"


class FakeJobs:
    """The HF Jobs backend as the bridge sees it."""

    def __init__(self) -> None:
        self.stage = "RUNNING"
        self.lines: list[str] = []
        self.fail: Exception | None = None
        self.pointer: dict[str, Any] | None = None
        self.calls = 0

    def module(self) -> types.ModuleType:
        jobs = self

        class _Api:
            def inspect_job(self, *, job_id: str, namespace: str | None = None):
                jobs.calls += 1
                if jobs.fail is not None:
                    raise jobs.fail
                return types.SimpleNamespace(
                    status=types.SimpleNamespace(stage=jobs.stage, message=None),
                    url=None, flavor="test-flavor", created_at=T0 - dt.timedelta(minutes=30),
                )

            def fetch_job_logs(self, *, job_id: str, namespace: str | None = None, follow: bool = False, tail: int = 0):
                if jobs.fail is not None:
                    raise jobs.fail
                return list(jobs.lines)

        def _download(repo_id: str, filename: str, *, local_dir: str, **_kw: Any) -> str:
            if jobs.pointer is None:
                raise FileNotFoundError(filename)
            dest = Path(local_dir) / filename
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps(jobs.pointer), encoding="utf-8")
            return str(dest)

        mod = types.ModuleType("huggingface_hub")
        mod.HfApi = _Api  # type: ignore[attr-defined]
        mod.hf_hub_download = _download  # type: ignore[attr-defined]
        return mod


class Clock:
    def __init__(self) -> None:
        self.now = T0

    def __call__(self) -> dt.datetime:
        return self.now

    def tick(self, seconds: float) -> str:
        self.now += dt.timedelta(seconds=seconds)
        return self.now.isoformat()


def _bridge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tag: str, **cfg: Any):
    mod = _load_module(f"ops_hf_cloud_bridge_fresh_{tag}", OPS_ROOT / "dashboard" / "hf_cloud_bridge.py")
    jobs, clock = FakeJobs(), Clock()
    monkeypatch.setitem(sys.modules, "huggingface_hub", jobs.module())
    bridge = mod.HFCloudBridge(tmp_path, start_poller=False)
    bridge._clock = clock
    bridge.relay_dir.mkdir(parents=True, exist_ok=True)
    bridge.config_path.write_text(
        json.dumps({
            "job_id": "job-test-1", "handoff_step": HANDOFF_STEP, "handoff_tokens": 2_224_160_768,
            "auto_pull_neural_snapshots": False, **cfg,
        }),
        encoding="utf-8",
    )
    return mod, bridge, jobs, clock


def test_repeated_polls_with_an_unchanged_step_never_advance_training_updated(tmp_path: Path, monkeypatch) -> None:
    _mod, bridge, jobs, clock = _bridge(tmp_path, monkeypatch, "unchanged")
    jobs.lines = [_step_line(1), _step_line(2), _step_line(3)]
    t_first = clock.now.isoformat()
    first = bridge.poll_once()
    assert first["global_step"] == HANDOFF_STEP + 3
    assert first["last_step_advanced_at"] == t_first
    assert first["last_poll_at"] == t_first and first["last_backend_success_at"] == t_first
    assert first["progress_status"] == "running"

    seen_polls = {t_first}
    for _ in range(6):  # 6 more polls, 60 s apart, the job answers but its step does not move
        t = clock.tick(60)
        st = bridge.poll_once()
        seen_polls.add(st["last_poll_at"])
        assert st["last_poll_at"] == t and st["last_backend_success_at"] == t
        assert st["last_step_advanced_at"] == t_first, "polling is not progress"
        assert st["progress_step"] == HANDOFF_STEP + 3
    assert len(seen_polls) == 7
    assert st["job_live"] is True and st["progress_status"] == "stale"       # 360 s without a step, limit 300 s
    assert "360" in st["progress_status_reason"] or "6 min" in st["progress_status_reason"]

    t_adv = clock.tick(10)
    jobs.lines.append(_step_line(4))
    st = bridge.poll_once()
    assert st["last_step_advanced_at"] == t_adv and st["progress_step"] == HANDOFF_STEP + 4
    assert st["progress_status"] == "running"


def test_backend_failure_stays_visible_and_cached_logs_are_not_progress(tmp_path: Path, monkeypatch) -> None:
    _mod, bridge, jobs, clock = _bridge(tmp_path, monkeypatch, "failure")
    jobs.lines = [_step_line(1), _step_line(2)]
    t_ok = clock.now.isoformat()
    bridge.poll_once()

    # The API goes away. The bridge still has the cached log; the local /api/status keeps answering.
    jobs.fail = ConnectionError("hub unreachable")
    # A step that only exists in the cached log (written, never merged) must not be stamped "now" either.
    bridge.live_log_path.write_text("\n".join([_step_line(1), _step_line(2), _step_line(3)]) + "\n", encoding="utf-8")
    t_fail = clock.tick(30)
    st = bridge.poll_once()
    assert st["api_error"] and "ConnectionError" in st["api_error"]
    assert st["last_poll_at"] == t_fail
    assert st["last_backend_success_at"] == t_ok, "a failed poll is not a backend success"
    assert st["last_step_advanced_at"] == t_ok
    assert st["progress_step"] == HANDOFF_STEP + 2
    assert st["backend_ok"] is False
    assert st["progress_status"] == "running"  # 30 s since the last good answer: still within tolerance

    for _ in range(5):
        clock.tick(30)
        st = bridge.poll_once()
    assert st["last_backend_success_at"] == t_ok and st["last_step_advanced_at"] == t_ok
    assert st["progress_status"] == "unknown", "the backend has not answered for 180 s: nobody knows"
    assert "backend" in st["progress_status_reason"].lower()
    assert st["job_stage"] != "RUNNING" or st["backend_ok"] is False

    # What a reader gets between polls is judged against the time of reading, not the time of the last poll.
    clock.tick(3600)
    read = bridge.get_status()
    assert read["progress_status"] == "unknown" and read["last_poll_at"] == st["last_poll_at"]

    # Back again: the cached step 3 is now really observed, and counts from this moment.
    jobs.fail = None
    jobs.lines = [_step_line(1), _step_line(2), _step_line(3)]
    t_back = clock.tick(5)
    st = bridge.poll_once()
    assert st["api_error"] is None and st["backend_ok"] is True
    assert st["last_backend_success_at"] == t_back and st["last_step_advanced_at"] == t_back
    assert st["progress_status"] == "running"


def test_a_finished_job_is_stopped_however_often_it_is_polled(tmp_path: Path, monkeypatch) -> None:
    _mod, bridge, jobs, clock = _bridge(tmp_path, monkeypatch, "stopped", pin_view=True)
    jobs.lines = [_step_line(1), _step_line(2), _eval_line(2)]
    t_run = clock.now.isoformat()
    bridge.poll_once()
    jobs.stage = "COMPLETED"
    for _ in range(4):
        clock.tick(45)
        st = bridge.poll_once()
    assert st["active"] is True and st["job_live"] is False  # the pinned (historical) view stays usable
    assert st["progress_status"] == "stopped"
    assert st["last_step_advanced_at"] == t_run
    assert st["last_eval_at"] == t_run and st["last_eval_step"] == HANDOFF_STEP + 2

    # A status file from a past session: reading it days later must not look live.
    mod2 = _load_module("ops_hf_cloud_bridge_fresh_reload", OPS_ROOT / "dashboard" / "hf_cloud_bridge.py")
    again = mod2.HFCloudBridge(tmp_path, start_poller=False)
    again._clock = lambda: T0 + dt.timedelta(days=3)
    assert again.get_status()["progress_status"] == "stopped"


def test_checkpoint_and_eval_times_are_their_own_fields(tmp_path: Path, monkeypatch) -> None:
    _mod, bridge, jobs, clock = _bridge(tmp_path, monkeypatch, "ckpt", checkpoint_repo="example/fake-ckpt-repo")
    jobs.lines = [_step_line(1)]
    st = bridge.poll_once()
    assert st["last_checkpoint_uploaded_at"] is None and st["last_checkpoint_step"] is None
    assert st["last_eval_at"] is None and st["last_eval_step"] is None

    jobs.pointer = {"step": 600, "path": "state/step_000600/training_state.pt", "updated_utc": "2026-01-02T11:58:00+00:00"}
    jobs.lines += [_step_line(2), _eval_line(2)]
    t_eval = clock.tick(60)
    bridge._last_remote_ckpt_poll_ts = 0.0  # the pointer is re-read at most every 45 s of wall time
    st = bridge.poll_once()
    assert st["last_checkpoint_step"] == 600
    assert st["last_checkpoint_uploaded_at"] == "2026-01-02T11:58:00+00:00"  # the uploader's own time
    assert st["last_eval_at"] == t_eval and st["last_eval_step"] == HANDOFF_STEP + 2

    # A pointer without its own time: the first time the bridge saw that step.
    jobs.pointer = {"step": 700, "path": "state/step_000700/training_state.pt"}
    t_seen = clock.tick(60)
    bridge._last_remote_ckpt_poll_ts = 0.0
    st = bridge.poll_once()
    assert st["last_checkpoint_step"] == 700 and st["last_checkpoint_uploaded_at"] == t_seen
    clock.tick(60)
    st = bridge.poll_once()
    assert st["last_checkpoint_uploaded_at"] == t_seen, "an unchanged pointer is not a new upload"
    assert st["last_eval_at"] == t_eval, "an unchanged eval is not a new eval"


def test_progress_status_rules() -> None:
    mod = _load_module("ops_hf_cloud_bridge_fresh_rules", OPS_ROOT / "dashboard" / "hf_cloud_bridge.py")
    now = T0
    ago = lambda s: (now - dt.timedelta(seconds=s)).isoformat()  # noqa: E731
    base = {"configured": True, "job_id": "j", "job_stage": "RUNNING",
            "last_backend_success_at": ago(5), "last_step_advanced_at": ago(20)}

    def status(**over: Any) -> str:
        return mod.compute_progress_status({**base, **over}, now)["progress_status"]

    assert status() == "running"
    assert status(last_step_advanced_at=ago(299)) == "running"
    assert status(last_step_advanced_at=ago(301)) == "stale"
    assert status(last_step_advanced_at=ago(301), progress_stale_after_s=900) == "running"
    assert status(last_step_advanced_at=None) == "unknown"            # live, but no step seen yet
    assert status(job_stage="STARTING", last_step_advanced_at=None) == "unknown"
    assert status(last_backend_success_at=ago(121)) == "unknown"       # cannot see the job any more
    assert status(last_backend_success_at=None) == "unknown"
    assert status(last_backend_success_at="not a time") == "unknown"
    for stage in ("COMPLETED", "ERROR", "CANCELED", "TIMEOUT"):
        assert status(job_stage=stage) == "stopped"
        assert status(job_stage=stage, last_backend_success_at=ago(86400)) == "stopped"  # terminal stays terminal
    assert status(job_stage="STANDBY") == "unknown"
    assert status(configured=False) == "unknown"
    assert status(job_id="") == "unknown"
    out = mod.compute_progress_status({**base, "last_step_advanced_at": ago(400)}, now)
    assert out["progress_age_s"] == 400 and out["backend_age_s"] == 5 and out["backend_ok"] is True
    assert out["progress_status_reason"]
    assert mod.compute_progress_status({**base, "api_error": "boom"}, now)["backend_ok"] is False


def _dashboard():
    dash_dir = str(OPS_ROOT / "dashboard")
    if dash_dir not in sys.path:
        sys.path.insert(0, dash_dir)
    return _load_module("ops_dashboard_server_fresh", OPS_ROOT / "dashboard" / "server.py")


def _local_metrics() -> dict[str, Any]:
    return {
        "exists": True, "step": 12600, "global_tokens_committed": 2_224_160_768, "global_tokens_est": 2_224_160_768,
        "steady_committed_tok_s": 9000.0, "last_train_utc": "2025-12-20T00:00:00+00:00",
        "eta_next_stage_h": 1.0, "eta_pre_decay_h": 2.0, "eta_15b_h": 3.0, "train_series": [], "eval_series": [],
    }


def _cloud(status: str, **over: Any) -> dict[str, Any]:
    return {
        "configured": True, "active": True, "job_id": "j", "job_live": status in ("running", "stale"),
        "global_tokens": 2_400_000_000, "global_step": 13270, "recent_tok_s": 29000.0, "loss": 1.4,
        "polled_utc": "2026-01-02T12:10:00+00:00", "last_poll_at": "2026-01-02T12:10:00+00:00",
        "last_backend_success_at": "2026-01-02T12:10:00+00:00",
        "last_step_advanced_at": "2026-01-02T12:00:00+00:00",
        "progress_status": status, "progress_status_reason": f"because {status}",
        "train_series": [], "eval_series": [], "tps_series": [],
        **over,
    }


def test_dashboard_training_time_is_the_step_advance_not_the_poll(tmp_path: Path) -> None:
    srv = _dashboard()
    m = srv.merge_cloud_into_metrics(_local_metrics(), _cloud("running"), coordinator_running=False)
    assert m["mode"] == "hf_cloud"
    assert m["last_train_utc"] == "2026-01-02T12:00:00+00:00"  # not the 12:10 poll
    assert m["progress_status"] == "running" and m["eta_suspended"] is False
    assert m["eta_15b_h"] is not None and m["eta_next_stage_h"] is not None

    # No step ever observed for this job: the local run's old timestamp must not stand in for it.
    m = srv.merge_cloud_into_metrics(_local_metrics(), _cloud("unknown", last_step_advanced_at=None), coordinator_running=False)
    assert m["last_train_utc"] is None


@pytest.mark.parametrize("status", ["stale", "stopped", "unknown"])
def test_dashboard_suspends_eta_without_fresh_progress(status: str) -> None:
    srv = _dashboard()
    m = srv.merge_cloud_into_metrics(_local_metrics(), _cloud(status), coordinator_running=False)
    assert m["mode"] == "hf_cloud" and m["progress_status"] == status
    assert m["eta_suspended"] is True and m["eta_suspended_reason"] == f"because {status}"
    assert m["eta_next_stage_h"] is None and m["eta_pre_decay_h"] is None and m["eta_15b_h"] is None
    assert m["global_tokens_est"] == 2_400_000_000 and m["step"] == 13270  # the historical view itself is intact
    assert m["throughput_sample_utc"] == "2026-01-02T12:00:00+00:00"


def test_dashboard_local_mode_is_left_alone() -> None:
    srv = _dashboard()
    before = _local_metrics()
    m = srv.merge_cloud_into_metrics(dict(before), _cloud("running"), coordinator_running=True)
    assert m["mode"] == "local_2gpu"
    assert {k: m[k] for k in before} == before
    m = srv.merge_cloud_into_metrics(dict(before), {"configured": False, "active": False}, coordinator_running=False)
    assert m["mode"] == "local_2gpu" and m["eta_15b_h"] == 3.0


def test_a_relaunched_job_replaying_earlier_steps_is_running_not_stale(tmp_path: Path, monkeypatch) -> None:
    _mod, bridge, jobs, clock = _bridge(tmp_path, monkeypatch, "relaunch")
    jobs.lines = [_step_line(s) for s in range(1, 401)]
    assert bridge.poll_once()["progress_status"] == "running"

    # Two hours later a second job resumes from the checkpoint at step 300 and logs steps the first job
    # already logged. Those rows were first seen two hours ago, but for ANOTHER job.
    clock.tick(7200)
    cfg = json.loads(bridge.config_path.read_text(encoding="utf-8"))
    cfg["job_id"] = "job-test-2"
    bridge.config_path.write_text(json.dumps(cfg), encoding="utf-8")
    last_adv = None
    for newest in (301, 302, 350, 400, 401):
        jobs.lines = [_step_line(s) for s in range(301, newest + 1)]
        t = clock.tick(12)
        st = bridge.poll_once()
        assert st["job_id"] == "job-test-2"
        assert st["progress_status"] == "running", (newest, st["progress_status_reason"])
        assert st["progress_age_s"] == 0 and st["last_step_advanced_at"] == t, newest
        assert st["progress_step"] == HANDOFF_STEP + newest
        assert last_adv != st["last_step_advanced_at"]
        last_adv = st["last_step_advanced_at"]
    # the replayed rows now belong to the job that last logged them, with the time it logged them
    rows = [json.loads(ln) for ln in bridge.metrics_path.read_text(encoding="utf-8").splitlines()]
    by_step = {r["step"]: r for r in rows if r["event"] == "train"}
    assert by_step[HANDOFF_STEP + 300]["job_id"] == "job-test-1"
    assert by_step[HANDOFF_STEP + 350]["job_id"] == "job-test-2"
    assert by_step[HANDOFF_STEP + 350]["time_utc"] > by_step[HANDOFF_STEP + 300]["time_utc"]
    # and a re-poll of the same job does not restamp its own rows
    before = by_step[HANDOFF_STEP + 350]["time_utc"]
    clock.tick(12)
    bridge.poll_once()
    rows = [json.loads(ln) for ln in bridge.metrics_path.read_text(encoding="utf-8").splitlines()]
    assert {r["step"]: r for r in rows if r["event"] == "train"}[HANDOFF_STEP + 350]["time_utc"] == before


def test_backend_stale_threshold_is_configurable(tmp_path: Path, monkeypatch) -> None:
    _mod, bridge, jobs, clock = _bridge(tmp_path, monkeypatch, "backend_cfg", backend_stale_seconds=600, progress_stale_seconds=900)
    jobs.lines = [_step_line(1)]
    st = bridge.poll_once()
    assert st["backend_stale_after_s"] == 600 and st["progress_stale_after_s"] == 900
    jobs.fail = ConnectionError("down")
    clock.tick(300)
    assert bridge.poll_once()["progress_status"] == "running"   # 300 s without an answer, limit 600 s
    clock.tick(400)
    assert bridge.poll_once()["progress_status"] == "unknown"
