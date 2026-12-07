"""orrery.supervise_train: restart policy against a fake child, plus one real kill-and-resume run (CPU)."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import textwrap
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
    seq_file = Path(sys.argv[1])
    codes = [int(c) for c in seq_file.read_text().split()]
    counter = Path(sys.argv[1] + ".n")
    n = int(counter.read_text()) if counter.exists() else 0
    counter.write_text(str(n + 1))
    sys.exit(codes[min(n, len(codes) - 1)])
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
        for stale in (tmp_path / "seq.txt.n", tmp_path / "run_out.supervisor.jsonl"):
            if stale.exists():
                stale.unlink()
        kw.setdefault("min_free_bytes", 0)
        kw.setdefault("max_restarts", 100)
        kw.setdefault("healthy_seconds", 1e12)
        sup = st.Supervisor(
            [sys.executable, str(child), str(seq), *extra_cmd], out_dir, tmp_path / "run_out.supervisor.jsonl", **kw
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
def test_restart_on_exit_1_with_resume_state_auto(harness):
    rc, events = harness.run([1, 0], extra_cmd=("--resume-state", "old.pt"))
    assert rc == 0
    starts = _starts(events)
    assert len(starts) == 2
    assert starts[0]["argv"][-2:] == ["--resume-state", "old.pt"], "the first launch runs the command as given"
    assert starts[1]["argv"][-2:] == ["--resume-state", "auto"] and "old.pt" not in starts[1]["argv"]
    assert [e["code"] for e in events if e["event"] == "child_exit"] == [1, 0]
    assert events[-1]["event"] == "done"


@pytest.mark.parametrize("code,expected_rc", [(0, 0), (2, 2), (87, 87)])
def test_no_restart_on_0_2_87(harness, code, expected_rc):
    rc, events = harness.run([code, 0])
    assert rc == expected_rc
    assert len(_starts(events)) == 1
    assert harness.clock.delays == []


def test_signal_death_and_other_codes_restart(harness):
    rc, events = harness.run([137, 3, -9 & 0xFF, 0])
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
    assert st.latest_state_size(tmp_path / "missing") == 0


# ---------------------------------------------------------------- main(): argument handling
def test_main_requires_a_command_and_an_out_dir(capsys):
    with pytest.raises(SystemExit) as exc:
        st.main(["--"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        st.main(["--", sys.executable, "-c", "pass"])
    assert exc.value.code == 2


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
