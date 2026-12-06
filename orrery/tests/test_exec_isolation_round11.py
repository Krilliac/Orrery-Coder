"""Round 11 of the isolation lane: the quota walk's miss rule against temp-file churn, the WSL terminate after every identity check, the
run-report counters, and the review's small items. Fake layers only; no guest is started."""
from __future__ import annotations

import errno
import logging
import os
import sys
import threading
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "orrery-zero"))

import orrery.exec_isolation as isolation  # noqa: E402
from orrery.exec_isolation import wire, wsb, wsl  # noqa: E402
from orrery.exec_isolation.guest import bundle, linux_runner, winuser  # noqa: E402
from orrery.tests.exec_isolation_fakes import (FakeWslTransport, ScriptedExecutor, echo_token_script, fake_home,  # noqa: E402,F401
                                               wsl_config)
from orrery.tests.test_exec_isolation_hardening import make_session as wsb_sessions  # noqa: E402,F401
from orrery.tests.test_exec_isolation_round10 import _wsl  # noqa: E402

pytestmark = pytest.mark.usefixtures("fake_home")


# ====================================================================================================== 1: temp-file churn is not hiding
def test_sustained_temp_file_churn_never_produces_an_over_quota_verdict(tmp_path):
    root = tmp_path / "job"
    (root / "tmp").mkdir(parents=True)
    (root / "work").mkdir()
    (root / "work" / "main.c").write_bytes(b"x" * 100)
    stop = threading.Event()
    failures = []

    def churn():  # a compiler or interpreter creating and removing its temp files as fast as it can
        counter = 0
        while not stop.is_set():
            path = root / "tmp" / f"t{counter % 40}"
            try:
                path.write_bytes(b"y")
                path.unlink()
            except OSError as exc:
                failures.append(exc)
            counter += 1
    worker = threading.Thread(target=churn, daemon=True)
    worker.start()
    try:
        misses: dict[str, int] = {}
        for _ in range(100):
            assert linux_runner._tree_bytes(str(root), misses) < linux_runner.UNREADABLE_TREE
            assert linux_runner._quota_exceeded(str(root), 1 << 20, None, None, misses) is False
    finally:
        stop.set()
        worker.join(timeout=5)
    assert not failures


def test_a_file_missing_at_every_poll_is_still_not_an_over_quota_verdict(tmp_path, monkeypatch):
    (tmp_path / "keep").write_bytes(b"x" * 5)
    real = os.lstat

    def lstat(path, *a, **k):
        if os.path.basename(str(path)) == "t0":
            raise FileNotFoundError(errno.ENOENT, "gone")
        return real(path, *a, **k)
    (tmp_path / "t0").write_bytes(b"y")
    monkeypatch.setattr(linux_runner.os, "lstat", lstat)
    misses: dict[str, int] = {}
    assert [linux_runner._tree_bytes(str(tmp_path), misses) for _ in range(100)] == [5] * 100 and misses == {}


def test_a_directory_renamed_within_the_tree_is_counted_under_its_new_name_by_the_rewalk(monkeypatch):
    scans = iter([(5, ["/job/tmp"], []), (1005, [], [])])  # first walk lost the directory, the immediate re-walk finds it renamed
    monkeypatch.setattr(linux_runner, "_scan", lambda path: next(scans))
    misses: dict[str, int] = {}
    assert linux_runner._tree_bytes("/job", misses) == 1005 and misses == {}


def test_renaming_a_large_directory_away_under_rotating_names_is_caught_by_its_parent(tmp_path, monkeypatch):
    (tmp_path / "tmp").mkdir()
    (tmp_path / "keep").write_bytes(b"x" * 5)
    real_walk = os.walk
    state = {"n": 0}

    def walk(path, onerror=None, **kw):
        yield from real_walk(path, onerror=onerror, **kw)
        state["n"] += 1
        # the hider is always one step ahead: whatever name the directory had when it was listed, it is gone when entered
        onerror(FileNotFoundError(errno.ENOENT, "gone", os.path.join(path, "tmp", f"big{state['n']}")))
    monkeypatch.setattr(linux_runner.os, "walk", walk)
    misses: dict[str, int] = {}
    results = [linux_runner._tree_bytes(str(tmp_path), misses) for _ in range(3)]
    assert results[:2] == [5, 5] and results[2] == linux_runner.UNREADABLE_TREE  # keyed by the parent, not by the rotating name
    assert misses == {"tmp": 3}


def test_misses_under_different_parents_do_not_add_up(tmp_path, monkeypatch):
    for name in ("a", "b", "c"):
        (tmp_path / name).mkdir()
    real_walk = os.walk
    state = {"n": 0}

    def walk(path, onerror=None, **kw):
        yield from real_walk(path, onerror=onerror, **kw)
        # both walks of a poll (the walk and its re-walk) lose a directory, under a different parent each poll: a, b, c, a, b, c ...
        onerror(FileNotFoundError(errno.ENOENT, "gone", os.path.join(path, "abc"[state["n"] // 2 % 3], "x")))
        state["n"] += 1
    monkeypatch.setattr(linux_runner.os, "walk", walk)
    misses: dict[str, int] = {}
    assert [linux_runner._tree_bytes(str(tmp_path), misses) for _ in range(9)] == [0] * 9
    assert set(misses) <= {"a", "b", "c"} and max(misses.values()) == 1


def test_the_disk_backstop_still_catches_hidden_space(tmp_path):
    assert linux_runner._quota_exceeded(str(tmp_path), 100, 10_000, 10_000 - 300, {}) is True


def test_the_readme_describes_the_real_miss_rule():
    text = (ROOT / "orrery-zero" / "exec_isolation" / "README.md").read_text(encoding="utf-8")
    assert "vanishes during the quota walk" in text and "parent directory" in text and "re-walk" in text
    assert "top-level entry of the job tree that vanishes" not in text


# ====================================================================================================== 2: terminate after every identity check
def test_unsafe_registry_flags_are_refused_before_any_terminate(tmp_path, monkeypatch):
    session, transport = _wsl(tmp_path, monkeypatch, lxss=1)
    try:
        with pytest.raises(Exception, match="interop|registry"):
            session.capabilities()
        assert transport.terminations == 0 and session._identity_ok is False
    finally:
        session.close()


def test_unreadable_registry_flags_are_refused_before_any_terminate(tmp_path, monkeypatch):
    session, transport = _wsl(tmp_path, monkeypatch)
    transport.lxss_flags = lambda: None  # type: ignore[method-assign]
    try:
        with pytest.raises(Exception, match="registry flags"):
            session.capabilities()
        assert transport.terminations == 0
    finally:
        session.close()


def test_a_runner_hash_mismatch_is_refused_before_any_terminate(tmp_path, monkeypatch):
    session, transport = _wsl(tmp_path, monkeypatch, cfg=wsl_config(runner_sha256="0" * 64))
    try:
        with pytest.raises(Exception, match="pinned"):
            session.capabilities()
        assert transport.terminations == 0
    finally:
        session.close()


def test_a_close_after_a_refused_identity_does_not_terminate(tmp_path, monkeypatch):
    session, transport = _wsl(tmp_path, monkeypatch, cfg=wsl_config(distro="Ubuntu-24.04"))
    with pytest.raises(Exception, match="dedicated"):
        session.capabilities()
    session._terminate_first = True  # even if a restart were owed
    session.close()
    assert transport.terminations == 0


def test_a_close_after_a_passed_identity_terminates(tmp_path, monkeypatch):
    session, transport = _wsl(tmp_path, monkeypatch)
    session.capabilities()
    assert transport.terminations == 1 and session._identity_ok is True
    session._terminate_first = True
    session.close()
    assert transport.terminations == 2


def test_a_later_refused_verify_clears_the_identity_flag(tmp_path, monkeypatch):
    session, transport = _wsl(tmp_path, monkeypatch)
    try:
        session.capabilities()
        assert session._identity_ok is True
        transport.lxss = 1
        session._verified_jobs = None
        with pytest.raises(Exception):
            session.ensure_ready()
        assert session._identity_ok is False
    finally:
        session.close()


def test_the_readme_says_the_restart_follows_every_identity_check():
    text = (ROOT / "orrery-zero" / "exec_isolation" / "README.md").read_text(encoding="utf-8")
    assert "after every identity check" in text and "registry flags" in text and "runner hash" in text


# ====================================================================================================== 3: counters reach the reports
def test_isolation_counters_are_empty_without_a_session_and_read_the_live_ones(wsb_sessions, tmp_path, monkeypatch):
    monkeypatch.setattr(wsb, "_SESSION", None)
    monkeypatch.setattr(wsl, "_SESSION", None)
    assert isolation.isolation_counters() == {}
    session, _driver = wsb_sessions()
    session.not_quiet_samples, session.untrusted_tooluse_samples = 2, 3
    wsb.set_session(session)
    try:
        assert isolation.isolation_counters() == {"windows-sandbox": session.summary()}
        assert session.summary()["not_quiet_samples"] == 2 and session.summary()["untrusted_tooluse_samples"] == 3
        monkeypatch.setattr(wsl, "_SESSION", types.SimpleNamespace(summary=lambda: {"untrusted_tooluse_samples": 1}))
        assert isolation.isolation_counters()["wsl"] == {"untrusted_tooluse_samples": 1}
    finally:
        wsb.set_session(None)


def test_both_run_reports_carry_the_counters():
    for relative in ("orrery-zero/eval/multilang/run_multilang_eval.py", "orrery-zero/tooluse/eval_tooluse.py"):
        source = (ROOT / relative).read_text(encoding="utf-8")
        assert "isolation_counters()" in source and 'report["isolation"] = counters' in source, relative


# ====================================================================================================== 4: tests the review asked for
def test_the_wsl_tooluse_path_passes_its_session_so_a_hostile_result_is_counted(tmp_path, monkeypatch):
    from tooluse import sandbox as sb
    step = types.SimpleNamespace(stderr=b"", truncated=False, exit=0, stdout=b"", timed_out=False)
    result = types.SimpleNamespace(status="ok", steps=[step], bundle_overflow=False, bundle_dropped=0)
    session = types.SimpleNamespace(cfg=types.SimpleNamespace(rlimits={}), untrusted_tooluse_samples=0,
                                    execute=lambda *a, **k: (result, b"bundle"))
    monkeypatch.setattr(wsl, "get_session", lambda: session)
    monkeypatch.setattr(wire, "verify_bundle_bytes", lambda out, res: [])
    monkeypatch.setattr(wire, "apply_tree", lambda root, entries: (_ for _ in ()).throw(wire.UntrustedData("x")))
    with sb.Sandbox(root=tmp_path, path_dirs=[]) as box:
        out = wsl.wsl_backend(kind="tooluse", workdir=str(box.workdir), limits={"max_stderr_bytes": 100})
    assert out["exit"] == -1 and wire.UNTRUSTED_FLAG.encode() in out["stderr"] and session.untrusted_tooluse_samples == 1


def _box(tmp_path):
    from tooluse import sandbox as sb
    return sb.Sandbox(root=tmp_path, path_dirs=[])


@pytest.mark.parametrize("length,allowed", [(195, True), (196, False)])
def test_the_name_length_limit_counts_the_work_prefix(tmp_path, length, allowed):
    from tooluse import protocol
    name = "n" * length
    assert bundle.valid_relpath("work/" + name) is allowed
    with _box(tmp_path) as box:
        assert protocol.execute_call(box, "write_file", {"path": name, "content": "x"})["ok"] is allowed


@pytest.mark.parametrize("levels,allowed", [(15, True), (16, False)])
def test_the_depth_limit_counts_the_work_directory(tmp_path, levels, allowed):
    from tooluse import protocol
    path = "/".join(["d"] * (levels - 1) + ["f.c"])
    assert bundle.valid_relpath("work/" + path) is allowed
    with _box(tmp_path) as box:
        assert protocol.execute_call(box, "write_file", {"path": path, "content": "x"})["ok"] is allowed


def test_write_file_uses_the_limits_the_pack_uses(tmp_path, monkeypatch):
    from tooluse import protocol
    monkeypatch.setattr(wire, "BUNDLE_LIMITS", bundle.Limits(max_name_bytes=20))
    with _box(tmp_path) as box:
        assert protocol.execute_call(box, "write_file", {"path": "x" * 30, "content": "x"})["ok"] is False
        assert protocol.execute_call(box, "write_file", {"path": "x" * 10, "content": "x"})["ok"] is True


# ====================================================================================================== 5: small items
class _CountingLock:
    def __init__(self):
        self.entered = 0

    def __enter__(self):
        self.entered += 1

    def __exit__(self, *exc):
        return False


def test_the_untrusted_counter_is_incremented_under_the_session_lock():
    session = types.SimpleNamespace(untrusted_tooluse_samples=0, _state=_CountingLock())
    wsb.untrusted_tooluse(session)
    assert session._state.entered == 1 and session.untrusted_tooluse_samples == 1


def test_concurrent_untrusted_results_are_all_counted(wsb_sessions):
    session, _driver = wsb_sessions()

    def work():
        for _ in range(300):
            wsb.untrusted_tooluse(session)
    threads = [threading.Thread(target=work) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert session.untrusted_tooluse_samples == 2400


def test_verify_owner_wraps_an_lstat_failure(tmp_path, monkeypatch):
    (tmp_path / "f").write_bytes(b"x")
    api = winuser.Win32UserApi.__new__(winuser.Win32UserApi)
    api.owner_sid = lambda path: "S-1-5-21-1-2-3-1001"  # type: ignore[method-assign]
    real = os.lstat

    def lstat(path, *a, **k):
        if os.path.basename(str(path)) == "f":
            raise FileNotFoundError(errno.ENOENT, "gone")
        return real(path, *a, **k)
    monkeypatch.setattr(winuser.os, "lstat", lstat)
    with pytest.raises(winuser.JobUserError, match="cannot examine"):
        api.verify_owner(str(tmp_path), "S-1-5-21-1-2-3-1001")


def test_closing_a_wsl_session_twice_logs_and_terminates_once(tmp_path, monkeypatch, caplog):
    session, transport = _wsl(tmp_path, monkeypatch)
    session.capabilities()
    session.untrusted_tooluse_samples = 1
    session._terminate_first = True
    with caplog.at_level(logging.WARNING, logger="orrery.exec_isolation"):
        session.close()
        session.close()  # what the atexit hook does for a session that was already closed
    assert transport.terminations == 2 and sum("tool-use call(s) failed as untrusted" in r.getMessage() for r in caplog.records) == 1
