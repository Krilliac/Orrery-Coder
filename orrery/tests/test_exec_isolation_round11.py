"""Round 11 of the isolation lane: the WSL terminate after every identity check, the run-report counters, and the review's small items.
(Round 11's quota-walk miss rule is gone: round 12 replaced the walk with a kernel-enforced job filesystem, see
test_exec_isolation_round12.py.) Fake layers only; no guest is started."""
from __future__ import annotations

import errno
import logging
import os
import sys
import threading
import time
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


class _SlowCounter:
    """A session whose counter read and write are apart (the read sleeps, so the GIL is handed to another thread in between): unless the
    increment holds the session lock, concurrent increments overwrite each other and counts are lost. A bare ``+= 1`` on a plain int
    attribute almost never loses one under the GIL, so a test built on it could not fail."""

    def __init__(self, lock) -> None:
        self._state = lock
        self._value = 0

    @property
    def untrusted_tooluse_samples(self) -> int:
        value = self._value
        time.sleep(0.0005)
        return value

    @untrusted_tooluse_samples.setter
    def untrusted_tooluse_samples(self, value: int) -> None:
        self._value = value


def _hammer(session, threads: int = 8, each: int = 25) -> int:
    def work():
        for _ in range(each):
            wsb.untrusted_tooluse(session)
    workers = [threading.Thread(target=work) for _ in range(threads)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    return session._value


def test_concurrent_untrusted_results_are_all_counted(wsb_sessions):
    session, _driver = wsb_sessions()
    assert _hammer(_SlowCounter(session._state)) == 200  # the real session's lock: nothing lost


def test_the_concurrency_test_can_fail_without_the_lock():
    assert _hammer(_SlowCounter(None)) < 200  # the same load with no lock (untrusted_tooluse's lock-less branch) loses counts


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
