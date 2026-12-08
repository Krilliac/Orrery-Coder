"""orrery.supervise_train: restart policy against a fake child, plus real kill-and-resume runs (CPU).

The supervisor never decides lineage: every launch passes ``--resume-state latest`` except the one-shot first launch
of ``--start-fresh`` / ``--start-from X``, and a one-shot that dies before ``latest.json`` names its run stops with 77.
"""
from __future__ import annotations

import ast
import builtins
import errno
import inspect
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
from orrery.tests.test_training_fixes import _load_state, _read_jsonl, run_env  # noqa: E402,F401  (run_env is a fixture)

# Token grammar of the fake child: the digits are the exit code; letters add behaviour:
#   x  no run_start record          n  exit 0 without run_end          s / c  run_end with stop flags
#   L  write <metrics dir>/latest.json naming this child's run id (as train_lm's first save does)
#   O  latest.json naming another run id                                P  latest.json with this run id, path null
FAKE_CHILD = textwrap.dedent(
    """
    import json, sys
    from pathlib import Path
    seq_file = Path(sys.argv[1])
    metrics = Path(sys.argv[2])
    codes = seq_file.read_text().split()
    counter = Path(sys.argv[1] + ".n")
    n = int(counter.read_text()) if counter.exists() else 0
    counter.write_text(str(n + 1))
    tok = codes[min(n, len(codes) - 1)]
    code = int("".join(ch for ch in tok if ch.isdigit()))
    flags = "".join(ch for ch in tok if not ch.isdigit())
    run_id = "run%d" % (n + 1)
    resumed = sys.argv[sys.argv.index("--resume-state") + 1] if "--resume-state" in sys.argv else None
    if "x" not in flags:
        with metrics.open("a") as fh:
            fh.write(json.dumps({"event": "run_start", "run_id": run_id, "resumed_from": resumed}) + "\\n")
    latest = metrics.parent / "latest.json"
    if "L" in flags:
        latest.write_text(json.dumps({"run_id": run_id, "path": "runs/%s/state.step000000001.pt" % run_id}))
    if "O" in flags:
        latest.write_text(json.dumps({"run_id": "another-run", "path": "runs/another-run/state.step000000001.pt"}))
    if "P" in flags:
        latest.write_text(json.dumps({"run_id": run_id, "path": None}))
    if code == 1:
        sys.stderr.write("boom line 1\\nboom line 2\\n")
    if code == 78:
        sys.stderr.write("LINEAGE REFUSED (exit 78): nothing to resume\\n")
    if code == 0 and "n" not in flags:
        with metrics.open("a") as fh:
            fh.write(json.dumps({"event": "run_end", "step": 7, "stopped_by_signal": "SIGTERM" if "s" in flags else None,
                                 "stopped_by_clock": "c" in flags or "s" in flags, "final_state_saved": True}) + "\\n")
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


def _assert_supervisor_accepts(kw) -> None:
    """A precondition, so a missing option fails as an assertion rather than a TypeError."""
    missing = sorted(set(kw) - set(inspect.signature(st.Supervisor).parameters))
    assert not missing, f"Supervisor does not accept {missing}"


@pytest.fixture()
def harness(tmp_path, monkeypatch):
    child = tmp_path / "fake_child.py"
    child.write_text(FAKE_CHILD, encoding="utf-8")
    clock = FakeClock()
    monkeypatch.setattr(st, "time", SimpleNamespace(monotonic=clock.monotonic, sleep=time.sleep))
    monkeypatch.setattr(st, "_sleep", clock.sleep)
    out_dir = tmp_path / "run_out"
    out_dir.mkdir()
    recorded: list[dict] = []
    real_log = st.Supervisor.log

    def recording_log(self, event, **fields):
        recorded.append({"event": event, **fields})
        real_log(self, event, **fields)

    monkeypatch.setattr(st.Supervisor, "log", recording_log)

    def run(codes, *, extra_cmd=(), log_path=None, **kw):
        _assert_supervisor_accepts(kw)
        seq = tmp_path / "seq.txt"
        seq.write_text(" ".join(str(c) for c in codes))
        for stale in (tmp_path / "seq.txt.n", tmp_path / "run_out.supervisor.jsonl", out_dir / "metrics.jsonl",
                      out_dir / "latest.json"):
            if stale.exists():
                stale.unlink()
        recorded.clear()
        kw.setdefault("min_free_bytes", 0)
        kw.setdefault("max_restarts", 100)
        kw.setdefault("healthy_seconds", 1e12)
        sup = st.Supervisor(
            [sys.executable, str(child), str(seq), str(out_dir / "metrics.jsonl"), *extra_cmd],
            out_dir,
            log_path if log_path is not None else tmp_path / "run_out.supervisor.jsonl",
            **kw
        )
        rc = sup.run()
        return rc, list(recorded)

    return SimpleNamespace(run=run, clock=clock, out=out_dir, tmp=tmp_path, child=child)


def _starts(events):
    return [e for e in events if e["event"] == "child_start"]


def _names(events):
    return [e["event"] for e in events]


# ---------------------------------------------------------------- pure helpers
def test_backoff_schedule_values():
    assert [st.backoff_delay(i) for i in range(8)] == [30, 60, 120, 240, 480, 900, 900, 900]
    assert st.backoff_delay(500) == 900


def test_out_dir_is_found_in_the_child_command():
    assert st.out_dir_from_command(["py", "--out", "RUN"]) == Path("RUN")
    assert st.out_dir_from_command(["py", "--out=RUN"]) == Path("RUN")
    assert st.out_dir_from_command(["py"]) is None


def test_forbidden_child_flags_finds_every_lineage_flag_and_their_abbreviations():
    assert st.forbidden_child_flags(["py", "--out", "o", "--steps", "9"]) == []
    assert st.forbidden_child_flags(["py", "--resume", "hf_dir"]) == [], "--resume (an HF checkpoint) is another flag"
    assert st.forbidden_child_flags(["py", "--resume-state", "x.pt", "--new-run"]) == ["--resume-state", "--new-run"]
    assert st.forbidden_child_flags(["py", "--resume-state=auto"]) == ["--resume-state=auto"]
    # train_lm's argparse accepts unique prefixes, so these would reach it as --resume-state / --new-run.
    assert st.forbidden_child_flags(["py", "--resume-st", "latest", "--new-r"]) == ["--resume-st", "--new-r"]


@pytest.mark.parametrize(
    "bad",
    [
        ("--ou", "X"),
        ("--ou=X",),
        ("--sta", "S/a.pt"),
        ("--state-p=S/a.pt",),
        ("--me", "M.jsonl"),
        ("--metrics-j=M.jsonl",),
        ("--wall-deadline-f", "D.txt"),
        ("--wall-deadline-fil=D.txt",),
    ],
)
def test_abbreviated_watched_child_flags_are_refused(harness, capsys, bad):
    rc, events = harness.run([0], extra_cmd=bad)
    assert rc == st.EXIT_USAGE and not _starts(events)
    assert events[-1]["event"] == "stopped"
    with pytest.raises(SystemExit) as exc:
        st.main(["--out-dir", str(harness.out), "--", sys.executable, "-c", "pass", *bad])
    assert exc.value.code == 2 and capsys.readouterr().err


@pytest.mark.parametrize(
    "bad",
    [
        ("--out", "A", "--out", "B"),
        ("--out=A", "--out=B"),
        ("--out", "A", "--out=B"),
        ("--state-path", "A.pt", "--state-path", "B.pt"),
        ("--state-path=A.pt", "--state-path", "B.pt"),
        ("--metrics-jsonl", "A.jsonl", "--metrics-jsonl=B.jsonl"),
        ("--wall-deadline-file", "A.txt", "--wall-deadline-file", "B.txt"),
    ],
)
def test_repeated_watched_child_flags_are_refused(harness, capsys, bad):
    rc, events = harness.run([0], extra_cmd=bad)
    assert rc == st.EXIT_USAGE and not _starts(events)
    assert events[-1]["event"] == "stopped"
    with pytest.raises(SystemExit) as exc:
        st.main(["--out-dir", str(harness.out), "--", sys.executable, "-c", "pass", *bad])
    assert exc.value.code == 2 and capsys.readouterr().err


def test_flag_extractors_refuse_abbreviated_or_repeated_watched_flags(tmp_path):
    out = tmp_path / "o"
    # Sibling flags sharing prefixes stay allowed.
    ok_cmd = ["py", "--optimizer", "muon", "--steps", "10", "--min-lr-ratio", "0.1", "--wall-deadline-epoch", "999999"]
    assert st.out_dir_from_command(ok_cmd) is None
    assert st.state_path_from_command(ok_cmd, out) == out / "training_state.pt"
    assert st.metrics_path_from_command(ok_cmd, out) == out / "metrics.jsonl"
    assert st.deadline_file_passed(ok_cmd, 0.0) is None

    for bad_out in (["py", "--ou", "R"], ["py", "--ou=R"], ["py", "--out", "A", "--out", "B"], ["py", "--out=A", "--out", "B"]):
        with pytest.raises(ValueError):
            st.out_dir_from_command(bad_out)
    for bad_state in (["py", "--sta", "S/a.pt"], ["py", "--state-p=S/a.pt"], ["py", "--state-path", "a.pt", "--state-path=b.pt"]):
        with pytest.raises(ValueError):
            st.state_path_from_command(bad_state, out)
    for bad_metrics in (["py", "--me", "M.jsonl"], ["py", "--metrics-j=M.jsonl"], ["py", "--metrics-jsonl=a", "--metrics-jsonl=b"]):
        with pytest.raises(ValueError):
            st.metrics_path_from_command(bad_metrics, out)
    for bad_deadline in (["py", "--wall-deadline-f", "d.txt"], ["py", "--wall-deadline-file", "a", "--wall-deadline-file=b"]):
        with pytest.raises(ValueError):
            st.deadline_file_passed(bad_deadline, 0.0)


def test_watched_and_lineage_flag_prefixes_match_train_lm_ast():
    assert hasattr(st, "_WATCHED_FLAGS"), "supervise_train must declare _WATCHED_FLAGS"
    tree = ast.parse((ROOT / "orrery" / "train_lm.py").read_text(encoding="utf-8"))
    opts = sorted(
        {
            arg.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument"
            for arg in node.args
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("--")
        }
    )
    for flag, shortest in (*st._LINEAGE_FLAGS, *st._WATCHED_FLAGS):
        assert flag in opts, f"{flag} missing from train_lm.py"
        expected = next(k for k in range(3, len(flag) + 1) if [o for o in opts if o.startswith(flag[:k])] == [flag])
        assert shortest == expected, f"{flag}: expected shortest unique prefix len {expected} ({flag[:expected]}), got {shortest}"


def test_latest_run_id_reads_only_a_well_formed_latest_json(tmp_path):
    assert st.latest_run_id(tmp_path) is None
    assert st.latest_run_id(tmp_path / "missing") is None
    latest = tmp_path / "latest.json"
    for content in ("{not json", "[]", json.dumps({"run_id": "r1", "path": None}), json.dumps({"run_id": 5, "path": "p"}),
                    json.dumps({"path": "p"}), json.dumps({"run_id": "", "path": "p"}), "[" * 100_000):
        latest.write_text(content)
        assert st.latest_run_id(tmp_path) is None, content[:40]
    latest.write_bytes(b"\xff\xfe\x00bad")
    assert st.latest_run_id(tmp_path) is None
    latest.write_text(json.dumps({"run_id": "r1", "path": "runs/r1/state.step000000001.pt"}))
    assert st.latest_run_id(tmp_path) == "r1"


# ---------------------------------------------------------------- 1: default mode always resumes with latest
def test_default_mode_every_launch_ends_with_resume_state_latest(harness):
    rc, events = harness.run([1, 137, 0])
    assert rc == 0
    starts = _starts(events)
    assert len(starts) == 3
    for start in starts:
        assert start["argv"][-2:] == ["--resume-state", "latest"]
        assert "auto" not in start["argv"] and "--new-run" not in start["argv"]


# ---------------------------------------------------------------- 2 / 3: refused arguments
@pytest.mark.parametrize("bad", [("--resume-state", "X.pt"), ("--resume-state=auto",), ("--resume-state", "auto"), ("--new-run",)])
def test_forbidden_child_flags_exit_2_without_a_child(harness, capsys, bad):
    rc, events = harness.run([0], extra_cmd=bad)
    assert rc == st.EXIT_USAGE and not _starts(events)
    assert events[-1]["event"] == "stopped" and "--resume-state latest" in events[-1]["reason"]
    with pytest.raises(SystemExit) as exc:
        st.main(["--out-dir", str(harness.out), "--", sys.executable, "-c", "pass", *bad])
    assert exc.value.code == 2
    assert "--start-fresh" in capsys.readouterr().err


def test_one_shot_options_are_validated(tmp_path, capsys):
    child = ["--", sys.executable, "-c", "pass"]
    with pytest.raises(SystemExit) as exc:
        st.main(["--out-dir", str(tmp_path), "--start-fresh", "--start-from", "X.pt", *child])
    assert exc.value.code == 2 and "not allowed with" in capsys.readouterr().err
    for bad in ("auto", "latest", "", "  "):
        with pytest.raises(SystemExit) as exc:
            st.main(["--out-dir", str(tmp_path), "--start-from", bad, *child])
        assert exc.value.code == 2 and "--start-from" in capsys.readouterr().err
    with pytest.raises(SystemExit) as exc:
        st.main(["--out-dir", str(tmp_path), "--start-fre", *child])
    assert exc.value.code == 2 and "unrecognized arguments: --start-fre" in capsys.readouterr().err
    with pytest.raises(SystemExit) as exc:
        st.main(["--out-dir", str(tmp_path), "--mount-wait-seconds", "-1", *child])
    assert exc.value.code == 2
    with pytest.raises(ValueError):
        st.Supervisor(["py"], tmp_path, tmp_path / "s.jsonl", start_fresh=True, start_from="X.pt")
    with pytest.raises(ValueError):
        st.Supervisor(["py"], tmp_path, tmp_path / "s.jsonl", start_from="latest")


# ---------------------------------------------------------------- 4-8: one-shot launches
def test_one_shot_start_from_is_used_once_and_an_unconfirmed_death_stops_77(harness):
    rc, events = harness.run([1, 1, 0], start_from="M.pt")
    assert rc == st.EXIT_ONESHOT_UNCONFIRMED == 77
    starts = _starts(events)
    assert len(starts) == 1 and starts[0]["argv"][-2:] == ["--resume-state", "M.pt"]
    stop = events[-1]
    assert stop["event"] == "stopped" and stop["mode"] == "start-from" and stop["start_from"] == "M.pt"
    assert stop["child_code"] == 1 and stop["child_run_id"] == "run1" and stop["latest_names_run"] is None
    assert stop["stderr_tail"] == ["boom line 1", "boom line 2"]
    assert "restart_scheduled" not in _names(events)


def test_one_shot_child_without_run_start_stops_77(harness):
    rc, events = harness.run(["1x", 0], start_from="M.pt")
    assert rc == st.EXIT_ONESHOT_UNCONFIRMED
    assert len(_starts(events)) == 1
    assert events[-1]["child_run_id"] is None


def test_confirmed_one_shot_then_restarts_with_latest(harness):
    rc, events = harness.run(["1L", 0], start_from="M.pt")
    assert rc == 0
    names = _names(events)
    assert "oneshot_confirmed" in names and names.index("oneshot_confirmed") < names.index("child_exit")
    confirmed = events[names.index("oneshot_confirmed")]
    assert confirmed["mode"] == "start-from" and confirmed["run_id"] == "run1"
    assert [s["argv"][-2:] for s in _starts(events)] == [["--resume-state", "M.pt"], ["--resume-state", "latest"]]


def test_start_fresh_launches_the_command_as_given_then_latest_after_confirmation(harness):
    rc, events = harness.run(["137L", 0], start_fresh=True)
    assert rc == 0
    starts = _starts(events)
    assert "--resume-state" not in starts[0]["argv"]
    assert starts[1]["argv"][-2:] == ["--resume-state", "latest"]


@pytest.mark.parametrize("token", ["1O", "1P"])
def test_latest_json_naming_another_run_or_no_path_does_not_confirm(harness, token):
    rc, events = harness.run([token, 0], start_from="M.pt")
    assert rc == st.EXIT_ONESHOT_UNCONFIRMED
    assert "oneshot_confirmed" not in _names(events) and len(_starts(events)) == 1


@pytest.mark.parametrize("token,expected", [("0", 0), ("0s", st.EXIT_STOPPED_EARLY), ("87", 87), ("78", 78), ("2", 2)])
def test_one_shot_non_restart_exits_keep_their_own_code(harness, token, expected):
    rc, events = harness.run([token, 0], start_from="M.pt")
    assert rc == expected
    assert len(_starts(events)) == 1


# ---------------------------------------------------------------- 9-13: the out dir and the state dir
def test_late_mount_waits_for_the_out_dir_and_never_reads_a_stale_record(harness, monkeypatch):
    out = harness.out
    out.rmdir()
    sleeps = {"n": 0}
    test_writing = {"on": False}

    def mounting_sleep(stop, seconds):
        harness.clock.delays.append(seconds)
        harness.clock.now += seconds
        sleeps["n"] += 1
        if sleeps["n"] == 2:  # the drive appears after two polls, with a record left by an older supervisor
            out.mkdir()
            test_writing["on"] = True
            try:
                (out / "supervisor.resume.json").write_text(json.dumps({"value": "OLD.pt", "resolved": "OLD.pt"}))
            finally:
                test_writing["on"] = False
        return False

    monkeypatch.setattr(st, "_sleep", mounting_sleep)
    reads: list[str] = []

    def spy(orig):
        def wrapped(target, *a, **k):
            if Path(str(target)).name == "supervisor.resume.json" and not test_writing["on"]:
                reads.append(str(target))
            return orig(target, *a, **k)

        return wrapped

    for owner, name in ((Path, "read_text"), (Path, "read_bytes"), (Path, "open"), (builtins, "open"), (os, "open")):
        monkeypatch.setattr(owner, name, spy(getattr(owner, name)))
    rc, events = harness.run([0])
    names = _names(events)
    assert "state_dir_wait" in names and "state_dir_present" in names
    assert rc == 0
    starts = _starts(events)
    assert len(starts) == 1 and starts[0]["argv"][-2:] == ["--resume-state", "latest"]
    assert not reads, "the supervisor read a resume record"


def test_dirs_that_never_appear_stop_74_and_nothing_is_created(harness):
    out = harness.out
    out.rmdir()
    log = harness.tmp / "logs" / "sup.jsonl"
    rc, events = harness.run([0], log_path=log)
    assert rc == 74 and getattr(st, "EXIT_STATE_DIR_MISSING", None) == 74
    assert not _starts(events)
    assert not out.exists() and not log.parent.exists()
    assert events[-1]["event"] == "stopped" and "did not appear" in events[-1]["reason"]
    assert sum(harness.clock.delays) == pytest.approx(600.0)


def test_a_stop_while_waiting_for_the_state_dir_exits_130(harness, monkeypatch):
    harness.out.rmdir()
    monkeypatch.setattr(st, "_sleep", lambda stop, seconds: True)
    rc, events = harness.run([0])
    assert rc == st.EXIT_INTERRUPTED and not _starts(events)


def test_a_missing_separate_state_dir_is_waited_for_then_74(harness):
    state_dir = harness.tmp / "states"
    rc, events = harness.run([0], state_path=state_dir / "s.pt", mount_wait_seconds=30)
    assert rc == st.EXIT_STATE_DIR_MISSING and not _starts(events)
    assert str(state_dir) in events[-1]["reason"] and not state_dir.exists()


def test_a_state_dir_vanishing_between_restarts_is_waited_for_before_the_disk_check(harness, monkeypatch):
    state_dir = harness.tmp / "states"
    state_dir.mkdir()
    real_run_child = st.Supervisor._run_child

    def run_then_unmount(self, cmd):
        result = real_run_child(self, cmd)
        state_dir.rmdir()
        return result

    monkeypatch.setattr(st.Supervisor, "_run_child", run_then_unmount)
    checked: list[Path] = []
    monkeypatch.setattr(st, "free_bytes", lambda p: checked.append(p) or 10 ** 15)
    rc, events = harness.run([1, 0], state_path=state_dir / "s.pt", mount_wait_seconds=30, min_free_bytes=1)
    assert rc == st.EXIT_STATE_DIR_MISSING and len(_starts(events)) == 1
    assert checked == [], "the disk floor ran on a vanished state dir"


def test_a_drive_vanishing_at_the_disk_check_stops_74_without_a_traceback(harness, monkeypatch):
    def gone(path):
        raise OSError(errno.ENOENT, "the drive is gone")

    monkeypatch.setattr(st, "free_bytes", gone)
    rc, events = harness.run([1, 0], min_free_bytes=1)
    assert rc == st.EXIT_STATE_DIR_MISSING and len(_starts(events)) == 1
    assert events[-1]["event"] == "stopped" and "the drive is gone" in events[-1]["reason"]


def test_start_fresh_creates_a_missing_out_dir_and_default_mode_does_not(harness):
    harness.out.rmdir()
    rc, events = harness.run([0], start_fresh=True)
    assert rc == 0 and harness.out.is_dir() and len(_starts(events)) == 1
    # default mode on a missing out dir: covered by test_dirs_that_never_appear_stop_74_and_nothing_is_created


def test_resume_mode_lock_race_does_not_recreate_vanished_out_dir(harness, monkeypatch):
    real_wait = st.Supervisor._wait_for_dirs

    def wait_then_vanish(self):
        res = real_wait(self)
        if res is None and harness.out.exists():
            harness.out.rmdir()  # out_dir vanishes between _wait_for_dirs and RunLock.acquire
        return res

    monkeypatch.setattr(st.Supervisor, "_wait_for_dirs", wait_then_vanish)
    rc, events = harness.run([0])
    assert rc == st.EXIT_STATE_DIR_MISSING
    assert not _starts(events)
    assert not harness.out.exists(), "RunLock.acquire recreated the vanished out dir in resume mode"
    assert events[-1]["event"] == "stopped" and "disappeared" in events[-1]["reason"]

    assert "create_parent" in inspect.signature(st.RunLock).parameters
    missing = harness.tmp / "never_create"
    with pytest.raises(FileNotFoundError):
        st.RunLock(missing / st.LOCK_NAME, create_parent=False).acquire()
    assert not missing.exists()


# ---------------------------------------------------------------- 14 / 15: 78 and the deadline file
def test_child_exit_78_is_passed_through_without_a_restart(harness):
    rc, events = harness.run([78, 0])
    assert rc == st.EXIT_LINEAGE_REFUSED == 78
    assert len(_starts(events)) == 1 and "restart_scheduled" not in _names(events)
    assert events[-1]["event"] == "stopped" and any("LINEAGE REFUSED" in line for line in events[-1]["stderr_tail"])


def test_launch_stops_75_while_the_deadline_file_holds_a_past_epoch(harness):
    deadline = harness.tmp / "deadline.txt"
    deadline.write_text("1")
    rc, events = harness.run([0], extra_cmd=("--wall-deadline-file", str(deadline)))
    assert rc == st.EXIT_STOPPED_EARLY == 75 and not _starts(events)
    assert "already passed" in events[-1]["reason"] and str(deadline) in events[-1]["reason"]
    deadline.write_text(json.dumps({"stop_before_epoch": 2}))
    assert harness.run([0], extra_cmd=("--wall-deadline-file", str(deadline)))[0] == st.EXIT_STOPPED_EARLY


def test_future_missing_or_unparsable_deadline_files_do_not_block(harness):
    deadline = harness.tmp / "deadline.txt"
    assert harness.run([0], extra_cmd=("--wall-deadline-file", str(deadline)))[0] == 0  # absent
    deadline.write_text(str(time.time() + 3600))
    assert harness.run([0], extra_cmd=("--wall-deadline-file", str(deadline)))[0] == 0
    deadline.write_text("soon")
    assert harness.run([0], extra_cmd=("--wall-deadline-file", str(deadline)))[0] == 0


# ---------------------------------------------------------------- 16 / 17: pins and deletion guard
def test_lineage_refused_exit_code_matches_train_lm_without_importing_it():
    tree = ast.parse((ROOT / "orrery" / "train_lm.py").read_text(encoding="utf-8"))
    values = [
        node.value.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "LINEAGE_REFUSED_EXIT_CODE" for t in node.targets)
        and isinstance(node.value, ast.Constant)
    ]
    assert values == [78] and st.EXIT_LINEAGE_REFUSED == 78


def test_supervisor_module_does_not_import_torch():
    code = "import sys, orrery.supervise_train; sys.exit(1 if 'torch' in sys.modules else 0)"
    assert subprocess.run([sys.executable, "-c", code], cwd=ROOT).returncode == 0


def test_lineage_deciding_code_is_gone():
    for name in ("has_real_states", "has_state_artifacts", "launch_command", "write_resume_record", "RESUME_RECORD_NAME",
                 "restart_command", "has_resume_state", "read_resume_record", "ResumeRecordError", "RUNS_DIRNAME"):
        assert not hasattr(st, name), name
    source = Path(st.__file__).read_text(encoding="utf-8")
    assert "new_run_added" not in source and "supervisor.resume.json" not in source


def test_unused_no_restart_codes_is_removed():
    assert not hasattr(st, "NO_RESTART_CODES")
    assert "NO_RESTART_CODES" not in Path(st.__file__).read_text(encoding="utf-8")


# ---------------------------------------------------------------- exit-code policy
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


# ---------------------------------------------------------------- lock errno handling
def test_lock_held_and_lock_unsupported_are_told_apart(tmp_path, monkeypatch):
    held = st.RunLock(tmp_path / "a.lock")
    assert held.acquire() is None
    assert st.RunLock(tmp_path / "a.lock").acquire() == os.getpid(), "contention is reported as a holder, not an error"
    held.release()
    # A filesystem that cannot lock raises another errno: that must surface as OSError (exit 73), not "held".
    if os.name == "nt":
        import msvcrt

        def cannot(fd, mode, nbytes):
            raise OSError(errno.ENOSYS, "locking not supported")

        monkeypatch.setattr(msvcrt, "locking", cannot)
    else:
        import fcntl

        def cannot(fd, op):
            raise OSError(errno.ENOLCK, "no locks available")

        monkeypatch.setattr(fcntl, "flock", cannot)
    with pytest.raises(OSError):
        st.RunLock(tmp_path / "b.lock").acquire()


def test_unsupported_locking_exits_73_not_72(harness, monkeypatch):
    def boom(self):
        raise OSError(errno.ENOSYS, "locking not supported")

    monkeypatch.setattr(st.RunLock, "acquire", boom)
    rc, events = harness.run([0])
    assert rc == st.EXIT_LOCK_ERROR


def test_pid_write_failure_after_locking_is_not_fatal(tmp_path, monkeypatch):
    real_write = os.write

    def failing_write(fd, data):
        raise OSError(errno.ENOSPC, "disk full")

    lock = st.RunLock(tmp_path / "c.lock")
    monkeypatch.setattr(os, "write", failing_write)
    assert lock.acquire() is None, "the lock is held even though the pid text could not be written"
    monkeypatch.setattr(os, "write", real_write)
    assert st.RunLock(tmp_path / "c.lock").acquire() is not None
    lock.release()


# ---------------------------------------------------------------- exit 0 is not necessarily done
@pytest.mark.parametrize("token,expected", [("0", 0), ("0s", st.EXIT_STOPPED_EARLY), ("0c", st.EXIT_STOPPED_EARLY), ("0n", st.EXIT_UNVERIFIED_DONE)])
def test_exit_0_is_judged_by_the_run_end_event(harness, token, expected):
    rc, events = harness.run([token, 0])
    assert rc == expected
    assert len(_starts(events)) == 1, "never restarted"
    assert harness.clock.delays == []


def test_a_stale_run_end_from_an_earlier_session_does_not_count(harness):
    (harness.out / "metrics.jsonl").write_text(json.dumps({"event": "run_end", "stopped_by_signal": None}) + "\n")
    # harness.run clears metrics.jsonl, so drive the offset logic directly
    assert st.last_run_end(harness.out / "metrics.jsonl", 0) is not None
    size = (harness.out / "metrics.jsonl").stat().st_size
    assert st.last_run_end(harness.out / "metrics.jsonl", size) is None
    (harness.out / "metrics.jsonl").write_text("not json\n", encoding="utf-8")
    assert st.last_run_end(harness.out / "metrics.jsonl", 0) is None
    assert st.last_run_end(harness.out / "absent.jsonl", 0) is None


# ---------------------------------------------------------------- child --state-path / --metrics-jsonl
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


def test_log_does_not_create_a_missing_log_directory(tmp_path, capsys):
    log = tmp_path / "absent" / "s.jsonl"
    sup = st.Supervisor(["py"], tmp_path, log)
    sup.log("probe", x=1)
    assert not log.parent.exists() and "could not write" in capsys.readouterr().out


# ---------------------------------------------------------------- lock file and job object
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
    (tmp_path / "out").mkdir()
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

    (tmp_path / "out").mkdir()
    sup = st.Supervisor(
        [sys.executable, "-c", "import sys; sys.stderr.write('x\\n'); sys.exit(2)"], tmp_path / "out", tmp_path / "s.jsonl",
        min_free_bytes=0, spawn=spawn, use_job_object=False,
    )
    assert sup.run() == 2
    assert seen and seen[0].stderr.closed


@pytest.mark.skipif(os.name != "nt", reason="job objects are Windows-only (elsewhere the child is not tied to the supervisor)")
def test_killing_the_supervisor_kills_the_trainer_on_windows(tmp_path):
    log = tmp_path / "sup.jsonl"
    (tmp_path / "out").mkdir()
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
    (tmp_path / "out").mkdir()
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


# ---------------------------------------------------------------- real train_lm runs (CPU)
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

REAL_KW = dict(max_restarts=3, backoff_initial=0.05, backoff_max=0.05, min_free_bytes=0, grace_seconds=30)


def _launcher(run_env) -> Path:
    launcher = run_env["tmp"] / "launcher.py"
    launcher.write_text(LAUNCHER, encoding="utf-8")
    return launcher


def _log_events(log: Path) -> list[dict]:
    return [json.loads(line) for line in log.read_text().splitlines()]


def _run_dirs(out: Path) -> list[str]:
    runs = out / "runs"
    return sorted(p.name for p in runs.iterdir()) if runs.is_dir() else []


def test_r1_start_fresh_killed_after_saves_is_confirmed_then_resumed_to_the_target_step(run_env, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    marker = run_env["tmp"] / "killed.marker"
    argv = run_env["argv"]("--steps", "6", "--save-state-every", "1", "--save-every-minutes", "0")
    cmd = [sys.executable, str(_launcher(run_env)), str(ROOT), str(marker), "4", *argv]
    log = run_env["tmp"] / "sup.jsonl"
    _assert_supervisor_accepts({"start_fresh": True})
    sup = st.Supervisor(cmd, run_env["out"], log, start_fresh=True, **REAL_KW)
    assert sup.run() == 0
    events = _log_events(log)
    names = _names(events)
    assert [e["code"] for e in events if e["event"] == "child_exit"] == [137, 0]
    assert names.index("oneshot_confirmed") < names.index("child_exit")
    starts = _starts(events)
    assert "--resume-state" not in starts[0]["argv"]
    assert starts[1]["argv"][-2:] == ["--resume-state", "latest"]
    assert marker.exists()
    assert _load_state(run_env["out"] / "training_state.pt")["step"] == 6, "the resumed run reached the target step"


def test_r2_r3_start_fresh_killed_before_its_first_save_stops_77_and_a_default_launch_refuses_78(run_env, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    out = run_env["out"]
    marker = run_env["tmp"] / "killed.marker"
    argv = run_env["argv"]("--steps", "4", "--save-state-every", "1", "--save-every-minutes", "0")
    cmd = [sys.executable, str(_launcher(run_env)), str(ROOT), str(marker), "1", *argv]  # killed in the very first forward
    log = run_env["tmp"] / "sup.jsonl"
    _assert_supervisor_accepts({"start_fresh": True})
    sup = st.Supervisor(cmd, out, log, start_fresh=True, **REAL_KW)
    assert sup.run() == st.EXIT_ONESHOT_UNCONFIRMED
    events = _log_events(log)
    assert len(_starts(events)) == 1 and marker.exists()
    stop = events[-1]
    assert stop["event"] == "stopped" and stop["mode"] == "start-fresh" and stop["child_code"] == 137
    assert len(_run_dirs(out)) == 1, "only the dead run's directory"
    assert stop["child_run_id"] == _run_dirs(out)[0] and stop["latest_names_run"] is None

    # R3: a default launch (the scheduled task after a reboot) on that out dir refuses; nothing new appears.
    log3 = run_env["tmp"] / "sup3.jsonl"
    assert st.Supervisor(cmd, out, log3, **REAL_KW).run() == st.EXIT_LINEAGE_REFUSED
    events3 = _log_events(log3)
    starts3 = _starts(events3)
    assert len(starts3) == 1 and starts3[0]["argv"][-2:] == ["--resume-state", "latest"]
    assert any("LINEAGE REFUSED" in line for line in events3[-1]["stderr_tail"])
    assert len(_run_dirs(out)) == 1 and not (out / "latest.json").exists()


def test_r4_start_from_an_older_state_in_the_same_out_dir(run_env, monkeypatch):
    import orrery.checkpointing as checkpointing
    import orrery.train_lm as train_lm

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    out = run_env["out"]
    base = ("--save-state-every", "1", "--save-every-minutes", "0", "--keep-last", "10")
    first = train_lm.main(run_env["argv"]("--steps", "6", *base))
    step2 = out / "runs" / first["run_id"] / "state.step000000002.pt"
    assert step2.is_file() and _load_state(out / "training_state.pt")["step"] == 6
    launcher = _launcher(run_env)
    argv8 = run_env["argv"]("--steps", "8", *base, "--allow-resume-mismatch")

    _assert_supervisor_accepts({"start_from": str(step2)})
    log = run_env["tmp"] / "sup.jsonl"
    cmd = [sys.executable, str(launcher), str(ROOT), str(run_env["tmp"] / "never.marker"), "999", *argv8]
    assert st.Supervisor(cmd, out, log, start_from=str(step2), **REAL_KW).run() == 0
    events = _log_events(log)
    assert _starts(events)[0]["argv"][-2:] == ["--resume-state", str(step2)]
    confirmed = [e for e in events if e["event"] == "oneshot_confirmed"]
    assert len(confirmed) == 1 and confirmed[0]["run_id"] != first["run_id"]
    assert _load_state(out / "training_state.pt")["step"] == 8
    run_json = json.loads((out / "runs" / confirmed[0]["run_id"] / "run.json").read_text(encoding="utf-8"))
    assert run_json["parent"]["file"] == str(step2.resolve()) and run_json["parent"]["step"] == 2

    # Variant: the same rollback killed in its first training step stops 77, and latest already names the step-2 state.
    log2 = run_env["tmp"] / "sup2.jsonl"
    cmd2 = [sys.executable, str(launcher), str(ROOT), str(run_env["tmp"] / "kill.marker"), "1", *argv8]
    assert st.Supervisor(cmd2, out, log2, start_from=str(step2), **REAL_KW).run() == st.EXIT_ONESHOT_UNCONFIRMED
    assert len(_starts(_log_events(log2))) == 1
    resolved = checkpointing.resolve_resume_target("latest", out / "training_state.pt")
    assert resolved.resolve() == step2.resolve()


def test_r5_default_mode_on_an_existing_empty_out_dir_refuses_78(run_env, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    out = run_env["out"]
    out.mkdir()
    argv = run_env["argv"]("--steps", "2", "--save-state-every", "1")
    cmd = [sys.executable, str(_launcher(run_env)), str(ROOT), str(run_env["tmp"] / "never.marker"), "999", *argv]
    log = run_env["tmp"] / "sup.jsonl"
    assert st.Supervisor(cmd, out, log, **REAL_KW).run() == st.EXIT_LINEAGE_REFUSED
    assert not (out / "runs").exists() and not (out / "latest.json").exists()


def test_r6_default_mode_first_launch_resumes_existing_run_with_real_train_lm(run_env, monkeypatch):
    import orrery.train_lm as train_lm

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    out = run_env["out"]
    base = ("--save-state-every", "1", "--save-every-minutes", "0")
    first = train_lm.main(run_env["argv"]("--steps", "3", *base))
    assert _load_state(out / "training_state.pt")["step"] == 3
    offset = len(_read_jsonl(out / "metrics.jsonl"))

    argv = run_env["argv"]("--steps", "6", *base, "--allow-resume-mismatch")
    cmd = [sys.executable, str(_launcher(run_env)), str(ROOT), str(run_env["tmp"] / "never.marker"), "999", *argv]
    log = run_env["tmp"] / "sup.jsonl"
    assert st.Supervisor(cmd, out, log, **REAL_KW).run() == 0
    events = _log_events(log)
    names = _names(events)
    assert events[names.index("supervisor_start")]["mode"] == "resume"
    starts = _starts(events)
    assert len(starts) == 1 and starts[0]["argv"][-2:] == ["--resume-state", "latest"]
    assert "oneshot_confirmed" not in names
    done = events[names.index("done")]
    assert done["attempts"] == 1 and done["step"] == 6
    assert _load_state(out / "training_state.pt")["step"] == 6

    resumed_starts = [r for r in _read_jsonl(out / "metrics.jsonl")[offset:] if r.get("event") == "run_start"]
    assert len(resumed_starts) == 1 and resumed_starts[0]["step"] == 3
    new_run_id = resumed_starts[0]["run_id"]
    assert new_run_id != first["run_id"]
    run_json = json.loads((out / "runs" / new_run_id / "run.json").read_text(encoding="utf-8"))
    assert run_json["parent"]["run_id"] == first["run_id"] and run_json["parent"]["step"] == 3


MIDRUN_POLL_CHILD = textwrap.dedent(
    """
    import json, sys, time
    from pathlib import Path
    out = Path(sys.argv[1])
    sup_log = Path(sys.argv[2])
    marker = Path(sys.argv[3])
    counter = out / "attempts.n"
    n = int(counter.read_text()) if counter.exists() else 0
    counter.write_text(str(n + 1))
    metrics = out / "metrics.jsonl"
    run_id = f"midrun{n + 1}"
    with metrics.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"event": "run_start", "run_id": run_id}) + "\\n")
    if n == 0:
        (out / "latest.json").write_text(
            json.dumps({"run_id": run_id, "path": f"runs/{run_id}/state.step000000001.pt"}),
            encoding="utf-8",
        )
        deadline = time.monotonic() + 15.0
        confirmed = False
        while time.monotonic() < deadline:
            if sup_log.exists():
                for line in sup_log.read_text(encoding="utf-8").splitlines():
                    try:
                        rec = json.loads(line)
                    except ValueError:
                        continue
                    if rec.get("event") == "oneshot_confirmed" and rec.get("run_id") == run_id:
                        confirmed = True
                        break
            if confirmed:
                break
            time.sleep(0.05)
        marker.write_text("alive_when_confirmed" if confirmed else "timed_out", encoding="utf-8")
        sys.exit(1 if confirmed else 99)
    with metrics.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"event": "run_end", "step": 2, "stopped_by_signal": None, "stopped_by_clock": False}) + "\\n")
    sys.exit(0)
    """
)


def test_one_shot_confirmed_while_child_is_still_running_via_periodic_poll(tmp_path):
    out = tmp_path / "run_out"
    log = tmp_path / "sup.jsonl"
    marker = tmp_path / "midrun.marker"
    child = tmp_path / "midrun_child.py"
    child.write_text(MIDRUN_POLL_CHILD, encoding="utf-8")
    sup = st.Supervisor(
        [sys.executable, str(child), str(out), str(log), str(marker)],
        out,
        log,
        start_from="M.pt",
        max_restarts=3,
        backoff_initial=0.05,
        backoff_max=0.05,
        min_free_bytes=0,
        grace_seconds=10,
        use_job_object=False,
    )
    assert sup.run() == 0
    assert marker.read_text(encoding="utf-8") == "alive_when_confirmed"
    events = _log_events(log)
    names = _names(events)
    assert names.count("oneshot_confirmed") == 1
    assert names.index("oneshot_confirmed") < names.index("child_exit")
    assert events[names.index("oneshot_confirmed")]["run_id"] == "midrun1"
    assert [s["argv"][-2:] for s in _starts(events)] == [["--resume-state", "M.pt"], ["--resume-state", "latest"]]
