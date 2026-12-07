"""orrery.supervise_train: restart policy against a fake child, plus one real kill-and-resume run (CPU)."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import orrery.supervise_train as st  # noqa: E402
from orrery.tests.test_training_fixes import _load_state, run_env  # noqa: E402,F401  (run_env is a fixture)

FAKE_CHILD = textwrap.dedent(
    """
    import sys
    from pathlib import Path
    import json
    seq_file = Path(sys.argv[1])
    metrics = Path(sys.argv[2])
    codes = seq_file.read_text().split()
    counter = Path(sys.argv[1] + ".n")
    n = int(counter.read_text()) if counter.exists() else 0
    counter.write_text(str(n + 1))
    tok = codes[min(n, len(codes) - 1)]
    code = int("".join(ch for ch in tok if ch.isdigit()))
    if code == 1:
        sys.stderr.write("boom line 1\\nboom line 2\\n")
    if code == 0 and not tok.endswith("n"):
        with metrics.open("a") as fh:
            fh.write(json.dumps({"event": "run_end", "step": 7, "stopped_by_signal": "SIGTERM" if tok.endswith("s") else None,
                                 "stopped_by_clock": tok.endswith("c") or tok.endswith("s"), "final_state_saved": True}) + "\\n")
    sys.exit(code)
    """
)


class FakeClock:
    def __init__(self):
        self.now = 1000.0
        self.delays: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, stop, seconds: float) -> bool:
        self.delays.append(seconds)
        self.now += seconds
        return False


@pytest.fixture()
def harness(tmp_path, monkeypatch):
    child = tmp_path / "fake_child.py"
    child.write_text(FAKE_CHILD, encoding="utf-8")
    clock = FakeClock()
    monkeypatch.setattr(st, "time", SimpleNamespace(monotonic=clock.monotonic, sleep=time.sleep))
    monkeypatch.setattr(st, "_sleep", clock.sleep)
    out_dir = tmp_path / "run_out"
    out_dir.mkdir()

    def run(codes, *, extra_cmd=(), **kw):
        seq = tmp_path / "seq.txt"
        seq.write_text(" ".join(str(c) for c in codes))
        for stale in (tmp_path / "seq.txt.n", tmp_path / "run_out.supervisor.jsonl", out_dir / "metrics.jsonl"):
            if stale.exists():
                stale.unlink()
        kw.setdefault("min_free_bytes", 0)
        kw.setdefault("max_restarts", 100)
        kw.setdefault("healthy_seconds", 1e12)
        sup = st.Supervisor(
            [sys.executable, str(child), str(seq), str(out_dir / "metrics.jsonl"), *extra_cmd],
            out_dir,
            tmp_path / "run_out.supervisor.jsonl",
            **kw
        )
        rc = sup.run()
        events = [json.loads(line) for line in (tmp_path / "run_out.supervisor.jsonl").read_text().splitlines()]
        return rc, events

    return SimpleNamespace(run=run, clock=clock, out=out_dir, tmp=tmp_path)


def _starts(events):
    return [e for e in events if e["event"] == "child_start"]


# ---------------------------------------------------------------- pure helpers
def test_backoff_schedule_values():
    assert [st.backoff_delay(i) for i in range(8)] == [30, 60, 120, 240, 480, 900, 900, 900]
    assert st.backoff_delay(500) == 900


def test_restart_command_replaces_resume_state_and_out_dir_is_found():
    assert st.restart_command(["py", "--a", "1"]) == ["py", "--a", "1", "--resume-state", "auto"]
    assert st.restart_command(["py", "--resume-state", "x.pt", "--b"]) == ["py", "--b", "--resume-state", "auto"]
    assert st.restart_command(["py", "--resume-state=x.pt"]) == ["py", "--resume-state", "auto"]
    assert st.out_dir_from_command(["py", "--out", "RUN"]) == Path("RUN")
    assert st.out_dir_from_command(["py", "--out=RUN"]) == Path("RUN")
    assert st.out_dir_from_command(["py"]) is None


# ---------------------------------------------------------------- exit-code policy
def _toggle_states(monkeypatch, *answers):
    """has_state_artifacts answers each launch in turn (the last answer repeats)."""
    calls = {"n": 0}

    def fake(path):
        n = calls["n"]
        calls["n"] += 1
        return answers[min(n, len(answers) - 1)]

    monkeypatch.setattr(st, "has_state_artifacts", fake)


def test_restart_on_exit_1_keeps_an_explicit_resume_state_only_until_states_exist(harness, monkeypatch):
    _toggle_states(monkeypatch, False, True)
    rc, events = harness.run([1, 0], extra_cmd=("--resume-state", "old.pt"))
    assert rc == 0
    starts = _starts(events)
    assert len(starts) == 2
    assert starts[0]["argv"][-2:] == ["--resume-state", "old.pt"], "empty state dir: the explicit state is kept"
    assert starts[1]["argv"][-2:] == ["--resume-state", "auto"] and "old.pt" not in starts[1]["argv"]
    assert [e["code"] for e in events if e["event"] == "child_exit"] == [1, 0]
    assert events[-1]["event"] == "done"


def test_launch_command_cases(tmp_path):
    outside = str(tmp_path / "old" / "r1" / "state.step000000100.pt")
    # Regression: an explicit state from another run is NOT replaced by auto while the state dir is empty.
    assert st.launch_command(["t", "--out", "NEW", "--resume-state", outside], False) == (["t", "--out", "NEW", "--resume-state", outside], False)
    assert st.launch_command(["t", "--resume-state=" + outside], False)[0] == ["t", "--resume-state=" + outside]
    # `latest` into an empty dir stays `latest` (train_lm then refuses with FileNotFoundError, it does not start fresh).
    assert st.launch_command(["t", "--resume-state", "latest"], False)[0] == ["t", "--resume-state", "latest"]
    # No --resume-state: auto is added; with states: any explicit value becomes auto.
    assert st.launch_command(["t", "--out", "N"], False) == (["t", "--out", "N", "--resume-state", "auto"], False)
    assert st.launch_command(["t", "--resume-state", outside], True)[0] == ["t", "--resume-state", "auto"]
    assert st.launch_command(["t", "--new-run"], True) == (["t", "--resume-state", "auto"], True)
    assert st.launch_command(["t", "--new-run"], False)[0] == ["t", "--new-run", "--resume-state", "auto"]


def test_explicit_state_outside_the_out_dir_really_launches_as_given(harness):
    outside = harness.tmp / "elsewhere" / "state.step000000100.pt"
    rc, events = harness.run([0], extra_cmd=("--resume-state", str(outside)))
    assert rc == 0
    assert _starts(events)[0]["argv"][-2:] == ["--resume-state", str(outside)]
    assert harness.clock.delays == []


@pytest.mark.parametrize("code,expected_rc", [(0, 0), (2, 2), (87, 87)])
def test_no_restart_on_0_2_87(harness, code, expected_rc):
    rc, events = harness.run([code, 0])
    assert rc == expected_rc
    assert len(_starts(events)) == 1
    assert harness.clock.delays == []


def test_signal_death_and_other_codes_restart(harness):
    rc, events = harness.run([137, 3, 247, 0])
    assert rc == 0 and len(_starts(events)) == 4


def test_backoff_schedule_is_30_60_doubling_capped_at_15_minutes(harness):
    rc, events = harness.run([1] * 8 + [0])
    assert rc == 0
    assert harness.clock.delays == [30, 60, 120, 240, 480, 900, 900, 900]
    assert [e["delay_seconds"] for e in events if e["event"] == "restart_scheduled"] == harness.clock.delays


def test_backoff_streak_resets_after_a_healthy_run(harness, monkeypatch):
    # Each child "runs" 2 h on the fake clock (patched through the spawn wrapper), above healthy_seconds.
    real_run_child = st.Supervisor._run_child

    def long_run(self, cmd):
        result = real_run_child(self, cmd)
        harness.clock.now += 7200
        return result

    monkeypatch.setattr(st.Supervisor, "_run_child", long_run)
    rc, _ = harness.run([1, 1, 1, 0], healthy_seconds=3600)
    assert rc == 0 and harness.clock.delays == [30, 30, 30]


# ---------------------------------------------------------------- 24 h cap
def test_restart_cap_per_rolling_24h_stops_with_a_message(harness):
    rc, events = harness.run([1] * 10, max_restarts=3)
    assert rc == st.EXIT_RESTART_CAP
    assert len(_starts(events)) == 4, "the first run plus three restarts"
    last = events[-1]
    assert last["event"] == "give_up" and "restart cap" in last["reason"] and "max 3" in last["reason"]


def test_restart_cap_window_rolls_after_24h(harness):
    # Backoff of 25 h: older restarts leave the 24 h window before the next failure, so a cap of 2 never trips.
    rc, events = harness.run([1, 1, 1, 1, 0], max_restarts=2, backoff_initial=25 * 3600, backoff_max=25 * 3600)
    assert rc == 0 and len(_starts(events)) == 5
    # Control: a 12 h backoff keeps both restarts inside the window and trips the cap.
    rc2, _ = harness.run([1, 1, 1, 1, 0], max_restarts=2, backoff_initial=12 * 3600, backoff_max=12 * 3600)
    assert rc2 == st.EXIT_RESTART_CAP


# ---------------------------------------------------------------- disk floor
def test_disk_floor_refuses_restart_below_twice_the_latest_state(harness, monkeypatch):
    (harness.out / "training_state.pt").write_bytes(b"x" * 100)
    monkeypatch.setattr(st, "free_bytes", lambda p: 199)
    rc, events = harness.run([1, 0], min_free_bytes=None)
    assert rc == st.EXIT_DISK_LOW
    assert len(_starts(events)) == 1
    assert events[-1]["event"] == "give_up" and events[-1]["needed_bytes"] == 200 and events[-1]["free_bytes"] == 199
    assert harness.clock.delays == []


def test_disk_floor_allows_restart_at_exactly_the_threshold(harness, monkeypatch):
    (harness.out / "training_state.pt").write_bytes(b"x" * 100)
    monkeypatch.setattr(st, "free_bytes", lambda p: 200)
    rc, events = harness.run([1, 0], min_free_bytes=None)
    assert rc == 0 and len(_starts(events)) == 2


def test_explicit_min_free_overrides_the_default(harness, monkeypatch):
    monkeypatch.setattr(st, "free_bytes", lambda p: 50)
    rc, _ = harness.run([1, 0], min_free_bytes=51)
    assert rc == st.EXIT_DISK_LOW


def test_latest_state_size_picks_the_newest_state_file(tmp_path):
    run = tmp_path / "runs" / "r1"
    run.mkdir(parents=True)
    old = run / "state.step000000001.pt"
    new = tmp_path / "training_state.pt"
    old.write_bytes(b"a" * 10)
    new.write_bytes(b"b" * 30)
    os.utime(old, (1_000_000_000, 1_000_000_000))
    assert st.latest_state_size(tmp_path) == 30
    (tmp_path / "my_state.pt").write_bytes(b"c" * 50)
    assert st.latest_state_size(tmp_path, "my_state.pt") == 50
    assert st.latest_state_size(tmp_path / "missing") == 0


# ---------------------------------------------------------------- main(): argument handling
def test_main_requires_a_command_and_an_out_dir(capsys):
    with pytest.raises(SystemExit) as exc:
        st.main(["--"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        st.main(["--", sys.executable, "-c", "pass"])
    assert exc.value.code == 2


# ---------------------------------------------------------------- B2: first launch resumes; --new-run never survives
def test_first_launch_resumes_an_out_dir_that_holds_states_without_burning_a_restart(harness, monkeypatch):
    seen = {}

    def fake_has_state(path):
        seen["path"] = path
        return True

    monkeypatch.setattr(st, "has_state_artifacts", fake_has_state)
    rc, events = harness.run([0])
    starts = _starts(events)
    assert rc == 0 and len(starts) == 1
    assert starts[0]["argv"][-2:] == ["--resume-state", "auto"]
    assert not [e for e in events if e["event"] == "restart_scheduled"]
    assert harness.clock.delays == []


def test_first_launch_new_run_with_existing_states_is_refused_with_exit_2(harness, monkeypatch):
    monkeypatch.setattr(st, "has_state_artifacts", lambda p: True)
    rc, events = harness.run([0], extra_cmd=("--new-run",))
    assert rc == st.EXIT_USAGE
    assert not _starts(events), "no child was started"
    assert "--new-run" in events[-1]["reason"] and "already holds training states" in events[-1]["reason"]


def test_new_run_is_kept_on_a_fresh_first_launch_and_stripped_on_restarts(harness, monkeypatch):
    _toggle_states(monkeypatch, False, True)
    rc, events = harness.run([1, 0], extra_cmd=("--new-run",))
    assert rc == 0
    starts = _starts(events)
    assert "--new-run" in starts[0]["argv"] and "--new-run" not in starts[1]["argv"]
    assert [e["event"] for e in events].count("new_run_stripped") == 1


def test_has_state_artifacts_matches_checkpointings_own_function_on_several_layouts(tmp_path):
    from orrery.checkpointing import existing_state_artifacts

    def check(root: Path, expected: bool, name: str = "training_state.pt"):
        sp = root / name
        assert st.has_state_artifacts(sp) is expected is bool(existing_state_artifacts(sp))

    empty = tmp_path / "empty"
    empty.mkdir()
    check(empty, False)
    check(tmp_path / "missing", False)
    for label, files in {
        "runs": ["runs/r1/run.json"],
        "plain": ["training_state.pt"],
        "latest": ["latest.json"],
        "flat": ["training_state.step5.pt"],
        "other": ["unrelated.txt"],
    }.items():
        root = tmp_path / label
        for f in files:
            (root / f).parent.mkdir(parents=True, exist_ok=True)
            (root / f).write_text("x")
        check(root, label != "other")
    (tmp_path / "emptyruns" / "runs").mkdir(parents=True)
    check(tmp_path / "emptyruns", False)
    (tmp_path / "sup" / "superseded").mkdir(parents=True)
    check(tmp_path / "sup", True)
    custom = tmp_path / "custom"
    custom.mkdir()
    (custom / "my.step1.pt").write_text("x")
    check(custom, True, "my.pt")
    check(custom, False, "other.pt")


def test_supervisor_module_does_not_import_torch():
    code = "import sys, orrery.supervise_train; sys.exit(1 if 'torch' in sys.modules else 0)"
    assert subprocess.run([sys.executable, "-c", code], cwd=ROOT).returncode == 0


# ---------------------------------------------------------------- N1: exit 0 is not necessarily done
@pytest.mark.parametrize("token,expected", [("0", 0), ("0s", st.EXIT_STOPPED_EARLY), ("0c", st.EXIT_STOPPED_EARLY), ("0n", st.EXIT_UNVERIFIED_DONE)])
def test_exit_0_is_judged_by_the_run_end_event(harness, token, expected):
    rc, events = harness.run([token, 0])
    assert rc == expected
    assert len(_starts(events)) == 1, "never restarted"
    assert harness.clock.delays == []


def test_a_stale_run_end_from_an_earlier_session_does_not_count(harness):
    (harness.out / "metrics.jsonl").write_text(json.dumps({"event": "run_end", "stopped_by_signal": None}) + "\n")
    seq = harness.tmp / "seq.txt"
    # harness.run clears metrics.jsonl, so drive the offset logic directly
    assert st.last_run_end(harness.out / "metrics.jsonl", 0) is not None
    size = (harness.out / "metrics.jsonl").stat().st_size
    assert st.last_run_end(harness.out / "metrics.jsonl", size) is None
    (harness.out / "metrics.jsonl").write_text("not json\n", encoding="utf-8")
    assert st.last_run_end(harness.out / "metrics.jsonl", 0) is None
    assert st.last_run_end(harness.out / "absent.jsonl", 0) is None


# ---------------------------------------------------------------- N3 / N4
def test_state_path_and_metrics_path_flags_of_the_child_command_are_honoured(tmp_path):
    out = tmp_path / "o"
    assert st.state_path_from_command(["x", "--state-path", "S/a.pt"], out) == Path("S/a.pt")
    assert st.state_path_from_command(["x"], out) == out / "training_state.pt"
    assert st.metrics_path_from_command(["x", "--metrics-jsonl=M.jsonl"], out) == Path("M.jsonl")


def test_disk_floor_uses_the_state_path_directory(harness, monkeypatch):
    other = harness.tmp / "elsewhere"
    other.mkdir()
    (other / "s.pt").write_bytes(b"x" * 100)
    (harness.out / "training_state.pt").write_bytes(b"x" * 10_000)  # must be ignored
    seen = []
    monkeypatch.setattr(st, "free_bytes", lambda p: seen.append(p) or 199)
    rc, events = harness.run([1, 0], min_free_bytes=None, state_path=other / "s.pt")
    assert rc == st.EXIT_DISK_LOW and events[-1]["needed_bytes"] == 200
    assert seen == [other]


def test_stderr_tail_is_logged_on_failure_and_passed_through(harness, capfd):
    rc, events = harness.run([1, 0])
    failed = [e for e in events if e["event"] == "child_exit"][0]
    assert failed["stderr_tail"] == ["boom line 1", "boom line 2"]
    assert "stderr_tail" not in [e for e in events if e["event"] == "child_exit"][1]
    assert "boom line 2" in capfd.readouterr().err


def test_log_write_failure_is_not_fatal(harness, monkeypatch, capsys):
    real_open = Path.open

    def failing_open(self, *a, **k):
        if self.name.endswith(".supervisor.jsonl"):
            raise OSError(28, "No space left on device")
        return real_open(self, *a, **k)

    monkeypatch.setattr(Path, "open", failing_open)
    sup = st.Supervisor(
        [sys.executable, "-c", "import sys; sys.exit(2)"], harness.out, harness.tmp / "x.supervisor.jsonl", min_free_bytes=0
    )
    assert sup.run() == 2
    assert "could not write" in capsys.readouterr().out


# ---------------------------------------------------------------- N2: lock file and job object
def test_a_lock_file_naming_a_live_unrelated_pid_does_not_block(harness):
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        (harness.out / st.LOCK_NAME).write_text(str(sleeper.pid))  # a leftover from a dead supervisor, pid since reused
        rc, events = harness.run([0])
        assert rc == 0, "only an OS-held lock blocks; the pid text means nothing"
    finally:
        sleeper.kill()
        sleeper.wait()


def test_two_locks_race_and_only_one_wins(tmp_path):
    path = tmp_path / "d" / "l.lock"
    first, second = st.RunLock(path), st.RunLock(path)
    assert first.acquire() is None
    assert second.acquire() == os.getpid(), "refused, and the holder's pid is reported"
    first.release()
    assert second.acquire() is None
    second.release()
    assert st.RunLock(path).acquire() is None


def test_second_supervisor_on_the_same_out_dir_exits_72(harness):
    holder = st.RunLock(harness.out / st.LOCK_NAME)
    assert holder.acquire() is None
    try:
        rc, events = harness.run([0])
        assert rc == st.EXIT_LOCKED and events[-1]["event"] == "stopped" and "another supervisor" in events[-1]["reason"]
        assert not _starts(events)
    finally:
        holder.release()
    rc, _ = harness.run([0])
    assert rc == 0, "released: the next supervisor runs"


HOLDER = textwrap.dedent(
    """
    import sys, time
    from pathlib import Path
    sys.path.insert(0, sys.argv[2])
    from orrery.supervise_train import RunLock
    lock = RunLock(Path(sys.argv[1]))
    assert lock.acquire() is None
    Path(sys.argv[1] + ".ready").write_text("1")
    time.sleep(120)
    """
)


def test_lock_is_released_by_the_os_when_the_holder_process_is_killed(tmp_path):
    path = tmp_path / "l.lock"
    script = tmp_path / "holder.py"
    script.write_text(HOLDER, encoding="utf-8")
    holder = subprocess.Popen([sys.executable, str(script), str(path), str(ROOT)])
    try:
        assert _wait_for(Path(str(path) + ".ready")), "the holder never took the lock"
        probe = st.RunLock(path)
        held_by = probe.acquire()  # the venv's python launcher can make holder.pid differ from the real holder's pid
        assert held_by not in (None, 0, os.getpid()), "held by the live process"
        holder.kill()  # no handler, no finally: the OS must drop the lock
        holder.wait(timeout=30)
        deadline = time.time() + 10
        got = probe.acquire()
        while got is not None and time.time() < deadline:
            time.sleep(0.1)
            got = probe.acquire()
        assert got is None, "the lock stayed held after its holder was killed"
        probe.release()
    finally:
        if holder.poll() is None:
            holder.kill()


def test_unopenable_lock_file_exits_73_with_a_message(harness):
    (harness.out / st.LOCK_NAME).mkdir()  # a directory where the lock file should be
    rc, events = harness.run([0])
    assert rc == st.EXIT_LOCK_ERROR and "cannot open or lock" in events[-1]["reason"]


def test_failed_graceful_signal_goes_straight_to_terminate(tmp_path, monkeypatch):
    monkeypatch.setattr(st, "_send_graceful", lambda proc: "OSError: no console")
    sup = st.Supervisor(
        [sys.executable, "-c", "import time; time.sleep(120)"], tmp_path / "out", tmp_path / "s.jsonl",
        min_free_bytes=0, grace_seconds=300, use_job_object=False,
    )
    threading.Timer(1.5, sup.stop.set).start()
    t0 = time.time()
    assert sup.run() == st.EXIT_INTERRUPTED
    assert time.time() - t0 < 60, "did not wait out the 300 s grace"
    events = [json.loads(line)["event"] for line in (tmp_path / "s.jsonl").read_text().splitlines()]
    assert "graceful_signal_failed" in events and "grace_expired" in events


def test_child_stderr_pipe_is_closed_after_each_child(tmp_path):
    seen = []

    def spawn(cmd):
        proc = st._spawn(cmd)
        seen.append(proc)
        return proc

    sup = st.Supervisor(
        [sys.executable, "-c", "import sys; sys.stderr.write('x\\n'); sys.exit(2)"], tmp_path / "out", tmp_path / "s.jsonl",
        min_free_bytes=0, spawn=spawn, use_job_object=False,
    )
    assert sup.run() == 2
    assert seen and seen[0].stderr.closed


@pytest.mark.skipif(os.name != "nt", reason="job objects are Windows-only (elsewhere the child is not tied to the supervisor)")
def test_killing_the_supervisor_kills_the_trainer_on_windows(tmp_path):
    log = tmp_path / "sup.jsonl"
    sup = subprocess.Popen(
        [
            sys.executable, "-m", "orrery.supervise_train", "--out-dir", str(tmp_path / "out"), "--log", str(log),
            "--min-free-gb", "0", "--", sys.executable, "-c", "import time; time.sleep(120)",
        ],
        cwd=ROOT,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
    )
    child_pid = None
    try:
        end = time.time() + 30
        while time.time() < end and child_pid is None:
            if log.exists():
                for line in log.read_text().splitlines():
                    rec = json.loads(line)
                    if rec["event"] == "child_start":
                        child_pid = rec["pid"]
                        assert rec["in_job_object"] is True
            time.sleep(0.1)
        assert child_pid is not None
        sup.kill()  # TerminateProcess: no handler runs, only the job object can clean up
        sup.wait(timeout=30)
        from orrery.checkpointing import _pid_alive

        end = time.time() + 20
        while time.time() < end and _pid_alive(child_pid):
            time.sleep(0.2)
        assert not _pid_alive(child_pid), "the trainer outlived a killed supervisor"
    finally:
        if sup.poll() is None:
            sup.kill()
        if child_pid is not None:
            subprocess.run(["taskkill", "/F", "/PID", str(child_pid)], capture_output=True)


# ---------------------------------------------------------------- signal forwarding (real processes)
SIGNAL_CHILD = textwrap.dedent(
    """
    import os, signal, sys, time
    from pathlib import Path
    marker_dir = Path(sys.argv[1])
    def on_sig(signum, frame):
        (marker_dir / "got_signal").write_text(str(signum))
        sys.exit(0)
    for name in ("SIGTERM", "SIGBREAK"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), on_sig)
    (marker_dir / "child_started").write_text("1")
    while True:
        time.sleep(0.1)
    """
)


def _wait_for(path: Path, seconds: float = 30.0) -> bool:
    end = time.time() + seconds
    while time.time() < end:
        if path.exists():
            return True
        time.sleep(0.1)
    return False


def test_signal_to_supervisor_is_forwarded_to_the_child_and_does_not_restart(tmp_path):
    child = tmp_path / "sig_child.py"
    child.write_text(SIGNAL_CHILD, encoding="utf-8")
    run_dir = tmp_path / "markers"
    run_dir.mkdir()
    log = tmp_path / "sup.jsonl"
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    sup = subprocess.Popen(
        [
            sys.executable, "-m", "orrery.supervise_train", "--out-dir", str(tmp_path / "out"), "--log", str(log),
            "--grace-seconds", "30", "--min-free-gb", "0", "--",
            sys.executable, str(child), str(run_dir),
        ],
        cwd=ROOT,
        creationflags=flags,
    )
    try:
        assert _wait_for(run_dir / "child_started"), "the child never started"
        time.sleep(0.5)
        if os.name == "nt":
            os.kill(sup.pid, signal.CTRL_BREAK_EVENT)
        else:
            sup.send_signal(signal.SIGTERM)
        rc = sup.wait(timeout=60)
    finally:
        if sup.poll() is None:
            sup.kill()
    assert rc == st.EXIT_INTERRUPTED
    assert (run_dir / "got_signal").exists(), "the child did not receive the forwarded signal"
    events = [json.loads(line) for line in log.read_text().splitlines()]
    assert [e["event"] for e in events].count("child_start") == 1, "no restart after an interrupt"
    assert "stop_requested" in [e["event"] for e in events]


# ---------------------------------------------------------------- real train_lm: killed mid-run, resumed to the end
LAUNCHER = textwrap.dedent(
    """
    import os, sys
    root, marker, kill_at = sys.argv[1], sys.argv[2], int(sys.argv[3])
    sys.path.insert(0, root)
    import torch
    torch.cuda.is_available = lambda: False
    import orrery.train_lm as tl
    from orrery.tests.test_training_fixes import MICRO_PRESET
    tl.PRESETS["tiny"] = dict(MICRO_PRESET)
    if not os.path.exists(marker):
        orig = tl.OrreryForCausalLM.forward
        calls = {"n": 0}
        def wrapped(self, *a, **k):
            out = orig(self, *a, **k)
            if self.training:
                calls["n"] += 1
                if calls["n"] == kill_at:
                    open(marker, "w").write("killed")
                    os._exit(137)  # a hard kill: no handler, no final save
            return out
        tl.OrreryForCausalLM.forward = wrapped
    sys.exit(tl.cli_main(sys.argv[4:]))
    """
)


def test_killed_run_is_resumed_by_the_supervisor_to_the_target_step(run_env, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    launcher = run_env["tmp"] / "launcher.py"
    launcher.write_text(LAUNCHER, encoding="utf-8")
    marker = run_env["tmp"] / "killed.marker"
    argv = run_env["argv"]("--steps", "6", "--save-state-every", "1", "--save-every-minutes", "0")
    cmd = [sys.executable, str(launcher), str(ROOT), str(marker), "4", *argv]
    log = run_env["tmp"] / "sup.jsonl"
    sup = st.Supervisor(
        cmd, run_env["out"], log, max_restarts=3, backoff_initial=0.05, backoff_max=0.05, min_free_bytes=0, grace_seconds=30
    )
    assert sup.run() == 0
    events = [json.loads(line) for line in log.read_text().splitlines()]
    assert [e["code"] for e in events if e["event"] == "child_exit"] == [137, 0]
    restarted = [e for e in events if e["event"] == "child_start"][1]["argv"]
    assert restarted[-2:] == ["--resume-state", "auto"]
    assert marker.exists()
    state = _load_state(run_env["out"] / "training_state.pt")
    assert state["step"] == 6, "the resumed run reached the target step"
