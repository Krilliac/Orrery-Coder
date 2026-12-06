"""Round 10 of the isolation lane: the two regressions round 9 introduced (a terminate before the lock and the distro checks, ``./x`` refused as
an unportable name) and the review's should-fix items. Fake layers only; no guest is started."""
from __future__ import annotations

import atexit
import errno
import logging
import os
import stat
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "orrery-zero"))

from orrery.exec_isolation import wire, wsb, wsl  # noqa: E402
from orrery.exec_isolation.guest import bundle, linux_runner, winuser  # noqa: E402
from orrery.execution_guard import ExecutionRefused  # noqa: E402
from orrery.tests.exec_isolation_fakes import (FakeWslTransport, ScriptedExecutor, echo_token_script, fake_home,  # noqa: E402,F401
                                               wsl_config)
from orrery.tests.test_exec_isolation_hardening import make_session as wsb_sessions  # noqa: E402,F401
from orrery.tests.test_exec_isolation_round9 import _posix_stat  # noqa: E402

pytestmark = pytest.mark.usefixtures("fake_home")

SID = "S-1-5-21-1-2-3-1001"


# ====================================================================================================== BLOCKING 1: terminate only after lock + identity
def _wsl(tmp_path, monkeypatch, *, cfg=None, **transport_kw):
    monkeypatch.setattr(wsl, "_lock_dir", lambda: tmp_path)
    transport = FakeWslTransport(tmp_path, ScriptedExecutor(echo_token_script), **transport_kw)
    session = wsl.WslSession(cfg or wsl_config(), transport)
    return session, transport


def test_a_general_purpose_distro_is_refused_and_never_terminated(tmp_path, monkeypatch):
    session, transport = _wsl(tmp_path, monkeypatch, cfg=wsl_config(distro="Ubuntu-24.04"))
    try:
        with pytest.raises(ExecutionRefused, match="dedicated"):
            session.capabilities()
        assert transport.terminations == 0
    finally:
        session.close()
        atexit.unregister(session.close)


@pytest.mark.parametrize("distros", [[("orrery-exec", True, 2)], [("orrery-exec", False, 1)], [("other", False, 2)]])
def test_a_default_wsl1_or_missing_distro_is_never_terminated(tmp_path, monkeypatch, distros):
    session, transport = _wsl(tmp_path, monkeypatch, distros=distros)
    try:
        with pytest.raises(ExecutionRefused):
            session.capabilities()
        assert transport.terminations == 0
    finally:
        session.close()
        atexit.unregister(session.close)


def test_nothing_is_terminated_without_the_host_lock(tmp_path, monkeypatch):
    session, transport = _wsl(tmp_path, monkeypatch)

    def busy():
        raise ExecutionRefused("another process holds the wsl distro")
    monkeypatch.setattr(session, "_take_host_lock", busy)
    try:
        with pytest.raises(ExecutionRefused, match="another process"):
            session.capabilities()
        assert transport.terminations == 0  # a job running in another process is not killed
    finally:
        session.close()
        atexit.unregister(session.close)


def test_the_first_start_terminates_after_the_lock_and_exactly_once(tmp_path, monkeypatch):
    session, transport = _wsl(tmp_path, monkeypatch)
    events = []
    real_lock, real_terminate = session._take_host_lock, transport.terminate
    monkeypatch.setattr(session, "_take_host_lock", lambda: (events.append("lock"), real_lock())[1])
    monkeypatch.setattr(transport, "terminate", lambda: (events.append("terminate"), real_terminate())[1])
    try:
        session.capabilities()
        assert events == ["lock", "terminate"] and transport.terminations == 1
        session.capabilities()
        assert transport.terminations == 1
    finally:
        session.close()
        atexit.unregister(session.close)


# ====================================================================================================== BLOCKING 2: ./x is a fine name
def _box(tmp_path):
    from tooluse import sandbox as sb
    return sb.Sandbox(root=tmp_path, path_dirs=[])


@pytest.mark.parametrize("path,expected", [("./main.py", "main.py"), ("src/../main.py", "main.py"), ("./src/app.py", "src/app.py"),
                                           ("a/./b/../c.txt", "a/c.txt")])
def test_dot_and_dotdot_components_are_resolved_before_the_name_check(tmp_path, path, expected):
    from tooluse import protocol
    with _box(tmp_path) as box:
        assert protocol.execute_call(box, "write_file", {"path": path, "content": "x"})["ok"] is True
        assert (box.workdir / expected).read_text() == "x"


@pytest.mark.parametrize("path", ["com\u00b9.txt", "lpt\u00b2.c", "com\u00b3", "x" * 201 + ".c", "/".join(["d"] * 16) + "/f.c",
                                  "bad\ud800name.txt", "tab\tname.txt", "nul.", "src/../con.c"])
def test_write_file_uses_the_transfer_formats_own_name_rules(tmp_path, path):
    from tooluse import protocol
    with _box(tmp_path) as box:
        out = protocol.execute_call(box, "write_file", {"path": path, "content": "x"})
        assert out["ok"] is False, path


def test_the_check_is_the_bundles_function_not_a_copy():
    source = (ROOT / "orrery-zero" / "tooluse" / "sandbox.py").read_text(encoding="utf-8")
    assert "bundle.valid_relpath(" in source and "_UNPORTABLE_PART" not in source


# ====================================================================================================== SHOULD 2: counting untrusted tool-use calls
def test_an_untrusted_tooluse_is_counted_on_the_session():
    session = types.SimpleNamespace(untrusted_tooluse_samples=0)
    assert wsb.untrusted_tooluse(session)["exit"] == -1 and wsb.untrusted_tooluse(session)["exit"] == -1
    assert session.untrusted_tooluse_samples == 2
    wsb.untrusted_tooluse(None)  # no session: still the same outcome


def test_an_unpackable_tree_is_counted_in_both_backends(tmp_path, monkeypatch):
    from tooluse import sandbox as sb
    with sb.Sandbox(root=tmp_path, path_dirs=[]) as box:
        (box.workdir / "notes~1.txt").write_bytes(b"x")
        request = {"workdir": str(box.workdir), "limits": {}}
        counted = types.SimpleNamespace(untrusted_tooluse_samples=0)
        assert wsb.run_tooluse(counted, request)["exit"] == -1 and counted.untrusted_tooluse_samples == 1
        session = types.SimpleNamespace(cfg=types.SimpleNamespace(rlimits={}), untrusted_tooluse_samples=0)
        monkeypatch.setattr(wsl, "get_session", lambda: session)
        assert wsl.wsl_backend(kind="tooluse", workdir=str(box.workdir), limits={})["exit"] == -1
        assert session.untrusted_tooluse_samples == 1


def test_a_hostile_result_is_counted_too(tmp_path, monkeypatch):
    step = types.SimpleNamespace(stderr=b"", truncated=False, exit=0, stdout=b"", timed_out=False)
    result = types.SimpleNamespace(status="ok", steps=[step], bundle_overflow=False, bundle_dropped=0)
    monkeypatch.setattr(wire, "verify_bundle_bytes", lambda out, res: [])
    monkeypatch.setattr(wire, "apply_tree", lambda root, entries: (_ for _ in ()).throw(wire.UntrustedData("x")))
    counted = types.SimpleNamespace(untrusted_tooluse_samples=0)
    assert wsb.finish_tooluse(tmp_path, result, b"bundle", 1000, counted)["exit"] == -1 and counted.untrusted_tooluse_samples == 1


def test_the_run_summary_and_the_close_log_carry_the_count(wsb_sessions, caplog):
    session, _driver = wsb_sessions()
    session.untrusted_tooluse_samples = 3
    assert session.summary()["untrusted_tooluse_samples"] == 3
    with caplog.at_level(logging.WARNING, logger="orrery.exec_isolation"):
        session.close()
    assert any("3 tool-use call(s) failed as untrusted" in record.getMessage() for record in caplog.records)


def test_the_wsl_session_logs_and_summarises_the_count_too(tmp_path, monkeypatch, caplog):
    session, _transport = _wsl(tmp_path, monkeypatch)
    session.untrusted_tooluse_samples = 2
    assert session.summary()["untrusted_tooluse_samples"] == 2
    with caplog.at_level(logging.WARNING, logger="orrery.exec_isolation"):
        session.close()
    atexit.unregister(session.close)
    assert any("2 tool-use call(s) failed as untrusted" in record.getMessage() for record in caplog.records)


# ====================================================================================================== SHOULD 3: verify_owner and links
def _verifier(monkeypatch, attrs=None):
    api = winuser.Win32UserApi.__new__(winuser.Win32UserApi)
    api.owner_sid = lambda path: SID  # type: ignore[method-assign]
    if attrs:
        real = os.lstat

        def lstat(path, *a, **k):
            info = real(path, *a, **k)
            for name, (mode, attributes) in attrs.items():
                if os.path.basename(str(path)) == name:
                    return types.SimpleNamespace(st_mode=mode, st_file_attributes=attributes)
            return info
        monkeypatch.setattr(winuser.os, "lstat", lstat)
    return api


@pytest.mark.parametrize("mode,attributes", [(stat.S_IFLNK | 0o777, 0), (stat.S_IFDIR | 0o777, 0x400)])  # a symlink; a junction
def test_verify_owner_refuses_a_link_like_entry_instead_of_walking_into_it(tmp_path, monkeypatch, mode, attributes):
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "f").write_bytes(b"x")
    api = _verifier(monkeypatch, {"d": (mode, attributes)})
    with pytest.raises(winuser.JobUserError, match="link"):
        api.verify_owner(str(tmp_path), SID)


def test_verify_owner_refuses_a_root_that_is_a_link(tmp_path, monkeypatch):
    api = _verifier(monkeypatch, {tmp_path.name: (stat.S_IFDIR | 0o777, 0x400)})
    with pytest.raises(winuser.JobUserError, match="link"):
        api.verify_owner(str(tmp_path), SID)


def test_verify_owner_refuses_when_the_tree_cannot_be_listed(tmp_path, monkeypatch):
    (tmp_path / "d").mkdir()
    api = _verifier(monkeypatch)
    real_walk = os.walk

    def walk(path, onerror=None, **kw):
        if onerror is not None:
            onerror(PermissionError(errno.EACCES, "scandir denied"))  # what os.walk reports for a directory it cannot list
        yield from real_walk(path, onerror=onerror, **kw)
    monkeypatch.setattr(winuser.os, "walk", walk)
    with pytest.raises(winuser.JobUserError, match="cannot list"):
        api.verify_owner(str(tmp_path), SID)


def test_verify_owner_accepts_a_plain_tree_owned_by_the_job_user(tmp_path, monkeypatch):
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "f").write_bytes(b"x")
    _verifier(monkeypatch).verify_owner(str(tmp_path), SID)


# ====================================================================================================== SHOULD 4: missing components
def _store(tmp_path, monkeypatch, error, *, remove_staging=False):
    root = tmp_path / "sandbox"
    for name in ("work", "home", "tmp"):
        (root / name).mkdir(parents=True)

    def write_entries(entries, staging):
        if remove_staging:
            import shutil
            shutil.rmtree(staging)
        raise error(staging) if callable(error) else error
    monkeypatch.setattr(bundle, "write_entries", write_entries)
    return root


@pytest.mark.parametrize("code", [errno.ENOENT, errno.ENOTDIR])
def test_a_missing_component_under_the_guests_path_is_the_guests_fault(tmp_path, monkeypatch, code):
    root = _store(tmp_path, monkeypatch, lambda staging: OSError(code, "x", os.path.join(staging, "work", "a" * 300)))
    with pytest.raises(wire.UntrustedData):
        wire.apply_tree(root, [])


@pytest.mark.parametrize("code", [errno.ENOENT, errno.ENOTDIR])
def test_a_missing_host_staging_folder_is_a_host_error(tmp_path, monkeypatch, code):
    root = _store(tmp_path, monkeypatch, lambda staging: OSError(code, "x", os.path.join(staging, "work", "f")), remove_staging=True)
    with pytest.raises(ExecutionRefused) as info:
        wire.apply_tree(root, [])
    assert type(info.value) is ExecutionRefused


def test_a_missing_path_outside_the_staging_folder_is_a_host_error(tmp_path, monkeypatch):
    root = _store(tmp_path, monkeypatch, OSError(errno.ENOENT, "x", str(tmp_path / "somewhere" / "else")))
    with pytest.raises(ExecutionRefused) as info:
        wire.apply_tree(root, [])
    assert type(info.value) is ExecutionRefused


def test_a_missing_component_without_a_filename_counts_only_while_the_host_side_is_intact(tmp_path, monkeypatch):
    root = _store(tmp_path, monkeypatch, OSError(errno.ENOENT, "x"))
    with pytest.raises(wire.UntrustedData):
        wire.apply_tree(root, [])


@pytest.mark.skipif(os.name != "nt", reason="winerror codes")
@pytest.mark.parametrize("winerror", [3, 161, 267])
def test_the_real_windows_too_long_path_shape_is_the_guests_fault(tmp_path, monkeypatch, winerror):
    root = _store(tmp_path, monkeypatch, lambda staging: OSError(2, "The system cannot find the path specified", os.path.join(staging, "work", "a" * 300), winerror))
    with pytest.raises(wire.UntrustedData):
        wire.apply_tree(root, [])


@pytest.mark.skipif(os.name != "nt", reason="winerror codes")
def test_windows_path_not_found_with_the_staging_folder_gone_is_a_host_error(tmp_path, monkeypatch):
    root = _store(tmp_path, monkeypatch, lambda staging: OSError(2, "x", os.path.join(staging, "work", "f"), 3), remove_staging=True)
    with pytest.raises(ExecutionRefused) as info:
        wire.apply_tree(root, [])
    assert type(info.value) is ExecutionRefused


# ====================================================================================================== SHOULD 5: the stale-root sweep and the parent checks
def test_a_stale_symlink_named_like_a_job_root_is_not_followed_or_removed_as_a_directory(tmp_path, monkeypatch):
    parent = tmp_path / "jobs"
    (parent / "orrery-real").mkdir(parents=True)
    (parent / "orrery-link").mkdir()
    (parent / "orrery-link" / "keep").write_bytes(b"x")  # stands in for the target a symlink would point at
    for name in ("orrery-real", "orrery-link"):
        os.utime(parent / name, (1000.0, 1000.0))
    _posix_stat(monkeypatch, parent)
    real = linux_runner.os.lstat

    def lstat(path, *a, **k):
        if os.path.basename(str(path)) == "orrery-link":
            return types.SimpleNamespace(st_mode=stat.S_IFLNK | 0o777, st_uid=1000, st_mtime=1000.0)
        return real(path, *a, **k)
    monkeypatch.setattr(linux_runner.os, "lstat", lstat)
    removed = []
    real_remove = linux_runner._remove_job_root
    monkeypatch.setattr(linux_runner, "_remove_job_root", lambda path: (removed.append(os.path.basename(path)), real_remove(path))[1])
    linux_runner.ensure_job_parent(str(parent))
    assert removed == ["orrery-real"]  # the link-like entry is never handed to the recursive remover
    assert sorted(p.name for p in parent.iterdir()) == ["orrery-link"]  # the real stale root went, the link-like entry was left alone
    assert (parent / "orrery-link" / "keep").exists()


def test_a_job_parent_that_is_a_link_is_refused_by_the_directory_check_alone(tmp_path, monkeypatch):
    parent = tmp_path / "jobs"
    parent.mkdir()
    _posix_stat(monkeypatch, parent, mode=stat.S_IFLNK | 0o700, uid=1000)  # private, ours: only "not a directory" can refuse it
    with pytest.raises(OSError, match="not a directory"):
        linux_runner.ensure_job_parent(str(parent))


# ====================================================================================================== SHOULD 6: repeated misses of one entry
def test_the_same_entry_vanishing_poll_after_poll_is_treated_as_hiding(tmp_path, monkeypatch):
    (tmp_path / "keep").write_bytes(b"x" * 5)
    (tmp_path / "hide").write_bytes(b"y")
    real = os.lstat

    def lstat(path, *a, **k):
        if os.path.basename(str(path)) == "hide":
            raise FileNotFoundError(errno.ENOENT, "gone")
        return real(path, *a, **k)
    monkeypatch.setattr(linux_runner.os, "lstat", lstat)
    misses: dict[str, int] = {}
    assert linux_runner._tree_bytes(str(tmp_path), misses) == 5
    assert linux_runner._tree_bytes(str(tmp_path), misses) == 5
    assert linux_runner._tree_bytes(str(tmp_path), misses) == linux_runner.UNREADABLE_TREE  # the third poll in a row


def test_a_miss_that_does_not_repeat_is_forgotten(tmp_path, monkeypatch):
    (tmp_path / "a").write_bytes(b"x")
    (tmp_path / "b").write_bytes(b"x")
    real = os.lstat
    gone = {"name": "a"}

    def lstat(path, *a, **k):
        if os.path.basename(str(path)) == gone["name"]:
            raise FileNotFoundError(errno.ENOENT, "gone")
        return real(path, *a, **k)
    monkeypatch.setattr(linux_runner.os, "lstat", lstat)
    misses: dict[str, int] = {}
    for name in ("a", "b", "a", "b", "a", "b"):  # alternating entries: never three in a row for one of them
        gone["name"] = name
        assert linux_runner._tree_bytes(str(tmp_path), misses) == 1
    gone["name"] = "none"
    assert linux_runner._tree_bytes(str(tmp_path), misses) == 2 and misses == {}


def test_a_directory_that_vanishes_repeatedly_is_counted_by_its_top_level_entry(tmp_path, monkeypatch):
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "f").write_bytes(b"x")
    real_walk = os.walk

    def walk(path, onerror=None, **kw):
        yield from real_walk(path, onerror=onerror, **kw)
        onerror(FileNotFoundError(errno.ENOENT, "gone", os.path.join(path, "d", "sub")))
    monkeypatch.setattr(linux_runner.os, "walk", walk)
    misses: dict[str, int] = {}
    results = [linux_runner._tree_bytes(str(tmp_path), misses) for _ in range(3)]
    assert results[:2] == [1, 1] and results[2] == linux_runner.UNREADABLE_TREE and misses == {"d": 3}


def test_the_watcher_keeps_the_miss_counts_between_polls():
    source = (ROOT / "orrery" / "exec_isolation" / "guest" / "linux_runner.py").read_text(encoding="utf-8")
    assert "misses: dict[str, int] = {}" in source
    assert "_quota_exceeded(self.job_root, limit, free_at_start, _free_bytes(self.job_root), misses)" in source


# ====================================================================================================== SHOULD 8: icacls output decoding
def test_icacls_output_is_decoded_with_the_oem_code_page(monkeypatch):
    api = winuser.Win32UserApi.__new__(winuser.Win32UserApi)
    api._oem_encoding = lambda: "cp850"  # type: ignore[method-assign]
    seen = {}

    def run(argv, timeout=60, encoding="utf-8"):
        seen["encoding"] = encoding
        return "ok"
    api._run = run  # type: ignore[method-assign]
    assert api._icacls("C:\\sandbox", "/grant", "x") == "ok" and seen["encoding"] == "cp850"


def test_the_failure_count_is_found_in_text_decoded_from_an_oem_page():
    api = winuser.Win32UserApi.__new__(winuser.Win32UserApi)
    api._oem_encoding = lambda: "cp850"  # type: ignore[method-assign]
    api._system32 = lambda name: name  # type: ignore[method-assign]
    api.verify_owner = lambda path, sid: None  # type: ignore[method-assign]
    text = "Verarbeitete Datei: \u00e4\u00f6\u00fc\r\nSuccessfully processed 0 files; Failed processing 2 files\r\n".encode("cp850")
    api._run = lambda argv, timeout=60, encoding="utf-8": text.decode(encoding, "replace")  # type: ignore[method-assign]
    with pytest.raises(winuser.JobUserError, match="2 files"):
        api.set_owner("C:\\sandbox", SID)


def test_run_really_decodes_the_bytes_it_is_given_with_the_encoding_argument(monkeypatch):
    api = winuser.Win32UserApi.__new__(winuser.Win32UserApi)
    monkeypatch.setattr(winuser.subprocess, "run", lambda *a, **k: types.SimpleNamespace(returncode=0, stdout="\u00e4\u00f6".encode("cp850")))
    assert api._run(["x"], encoding="cp850") == "\u00e4\u00f6"


# ====================================================================================================== SHOULD 9 and the fake guest
def test_a_session_whose_close_fails_is_not_left_registered_for_exit(tmp_path, monkeypatch):
    session, transport = _wsl(tmp_path, monkeypatch)
    session._terminate_first = True
    transport.terminate = lambda: (_ for _ in ()).throw(OSError("wsl.exe did not answer"))  # type: ignore[method-assign]
    session.close()
    atexit.unregister(session.close)
    assert session.close_errors == ["terminate-failed: OSError"]


def test_the_round9_test_unregisters_its_failing_session():
    source = (ROOT / "orrery" / "tests" / "test_exec_isolation_round9.py").read_text(encoding="utf-8")
    assert "atexit.unregister(session.close)" in source


def test_a_fake_guest_that_raises_is_recorded_not_swallowed(tmp_path):
    from orrery.tests import exec_isolation_fakes as fakes
    guest = fakes.FakeGuest(tmp_path, tmp_path, None)
    job = tmp_path / "job"
    job.mkdir()
    guest._handle = lambda host: (_ for _ in ()).throw(RuntimeError("copytree: sharing violation"))  # type: ignore[method-assign]
    guest.handle(job)
    assert job.name in guest.finished and any("sharing violation" in entry for entry in fakes.GUEST_ERRORS)
    fakes.GUEST_ERRORS.clear()  # the fixture would (rightly) fail this test otherwise
