"""Round 9 of the isolation lane: the failed review of round 8 (icacls exits 0 whatever failed, a ~digit file name aborting the whole eval,
a vanishing temp file killing a correct job) and the should-fix items. Fake layers only; no guest is started."""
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

from orrery.exec_isolation import mapping, wire, wsb, wsl  # noqa: E402
from orrery.exec_isolation.guest import bundle, jobcore, linux_runner, seccomp, winuser  # noqa: E402
from orrery.execution_guard import ExecutionRefused  # noqa: E402
from orrery.tests.exec_isolation_fakes import fake_home  # noqa: E402,F401
from orrery.tests.test_exec_isolation_hardening import make_session, run_py  # noqa: E402,F401
from orrery.tests.test_exec_isolation_round4 import elsewhere, tree  # noqa: E402

pytestmark = pytest.mark.usefixtures("fake_home")

SID = "S-1-5-21-1-2-3-1001"


# ====================================================================================================== BLOCKING 1: icacls exits 0
def _api(output, calls=None, verify=None):
    api = winuser.Win32UserApi.__new__(winuser.Win32UserApi)

    def run(argv, timeout=60, encoding="utf-8"):
        if calls is not None:
            calls.append(list(argv))
        return output
    api._run = run  # type: ignore[method-assign]
    api._oem_encoding = lambda: "utf-8"  # type: ignore[method-assign]
    api.verify_owner = verify or (lambda path, sid: None)  # type: ignore[method-assign]
    return api


def test_icacls_exiting_zero_with_failed_files_refuses():
    api = _api("processed file: x\nSuccessfully processed 0 files; Failed processing 4 files\n")
    with pytest.raises(winuser.JobUserError, match="4 files"):
        api.set_owner("C:\\sandbox", SID)


def test_set_owner_has_no_continue_flag_and_reads_the_owner_back():
    calls, verified = [], []
    api = _api("Successfully processed 3 files; Failed processing 0 files\n", calls, lambda path, sid: verified.append((path, sid)))
    api.set_owner("C:\\sandbox", SID)
    assert "/C" not in calls[0] and "/T" in calls[0] and "/setowner" in calls[0]
    assert verified == [("C:\\sandbox", SID)]


def test_a_localized_icacls_message_is_not_trusted_the_owner_read_back_decides():
    def verify(path, sid):
        raise winuser.JobUserError("a work path is not owned by the job user")
    api = _api("Dateien verarbeitet: 0, Fehler: 4\n", verify=verify)  # no English "Failed processing" text at all
    with pytest.raises(winuser.JobUserError, match="not owned"):
        api.set_owner("C:\\sandbox", SID)


def test_adopt_refuses_the_job_when_the_real_api_cannot_change_the_owner():
    api = _api("Successfully processed 0 files; Failed processing 4 files\n")
    mgr = winuser.JobUserManager(api, work_paths=["C:\\sandbox"], protected_paths=["C:\\exchange"])
    with pytest.raises(winuser.JobUserError):
        mgr.adopt(types.SimpleNamespace(sid=SID))


@pytest.mark.skipif(os.name != "nt", reason="reads Windows owners")
def test_the_real_owner_read_back_accepts_the_owner_and_refuses_anyone_else(tmp_path):
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "f.txt").write_bytes(b"x")
    api = winuser.Win32UserApi()
    owner = api.owner_sid(str(tmp_path))
    assert owner.startswith("S-1-")
    api.verify_owner(str(tmp_path), owner)  # every entry has the same owner as the folder
    with pytest.raises(winuser.JobUserError, match="not owned"):
        api.verify_owner(str(tmp_path), "S-1-5-21-1-2-3-9999")


def test_the_readme_describes_the_owner_read_back_and_the_protected_dacl_residual():
    text = (ROOT / "orrery-zero" / "exec_isolation" / "README.md").read_text(encoding="utf-8")
    assert "GetNamedSecurityInfo" in text and "without `/C`" in text
    assert "explicit protected DACL" in text and "fail-closed" in text


# ====================================================================================================== BLOCKING 2: ~digit names
def _box(tmp_path):
    from tooluse import sandbox as sb
    return sb.Sandbox(root=tmp_path, path_dirs=[])


@pytest.mark.parametrize("path", ["notes~1.txt", "sub/a~2.c", "con.txt", "trailing.", "a:b.txt", "q?.txt"])
def test_write_file_refuses_names_the_bundle_refuses(tmp_path, path):
    from tooluse import protocol
    assert not bundle.valid_relpath(path)  # the same names the bundle refuses
    if path == "trailing." and os.name == "nt":
        pytest.skip("Windows itself drops a trailing dot: the file that is written is called 'trailing'")
    with _box(tmp_path) as box:
        out = protocol.execute_call(box, "write_file", {"path": path, "content": "x"})
        assert out["ok"] is False
        if not (os.name == "nt" and path in ("a:b.txt", "q?.txt")):  # only these two are rejected by Windows itself, before the name rule
            assert "not allowed" in out["error"], out
        assert not any(p.name == Path(path).name for p in box.workdir.rglob("*"))


def test_write_file_still_writes_ordinary_names(tmp_path):
    from tooluse import protocol
    with _box(tmp_path) as box:
        for path in ("notes.txt", "dir/a~b.txt", "x~.c", "main.py", "./x.py", "a/../x2.py", "./src/app.py"):
            assert protocol.execute_call(box, "write_file", {"path": path, "content": "x"})["ok"] is True


def _wsb_backend():
    def backend(**request):
        if request["kind"] == "capabilities":
            return {"languages": {}, "shells": {"bash": "x"}}
        return wsb.run_tooluse(None, request)  # the pack fails before the (absent) session is touched
    return backend


def test_a_file_the_bundle_refuses_fails_that_sample_not_the_run_through_the_real_protocol(tmp_path):
    from tooluse import protocol
    with _box(tmp_path) as box:
        (box.workdir / "notes~1.txt").write_bytes(b"x")  # as if a script had left it, bypassing write_file
        out = protocol.execute_call(box, "run", {"shell": "bash", "script": "echo hi"}, execution_backend=_wsb_backend())
        assert out["exit"] == -1 and wire.UNTRUSTED_FLAG in out["stderr"]  # a flagged sample, not ExecutionRefused


def test_the_same_holds_for_the_wsl_backend(tmp_path, monkeypatch):
    from tooluse import protocol
    monkeypatch.setattr(wsl, "get_session", lambda: types.SimpleNamespace(
        cfg=types.SimpleNamespace(rlimits={}), capabilities=lambda: {"languages": {}, "shells": {"bash": "x"}}))
    with _box(tmp_path) as box:
        (box.workdir / "notes~1.txt").write_bytes(b"x")
        out = protocol.execute_call(box, "run", {"shell": "bash", "script": "echo hi"}, execution_backend=wsl.wsl_backend)
        assert out["exit"] == -1 and wire.UNTRUSTED_FLAG in out["stderr"]


def test_pack_sandbox_tree_names_the_model_content_as_untrusted_and_a_host_error_as_a_refusal(tmp_path, monkeypatch):
    from tooluse import protocol  # noqa: F401
    with _box(tmp_path) as box:
        (box.workdir / "notes~1.txt").write_bytes(b"x")
        with pytest.raises(wire.UntrustedData):
            wire.pack_sandbox_tree(box.root)
        (box.workdir / "notes~1.txt").unlink()
        monkeypatch.setattr(bundle, "pack_roots", lambda *a, **k: (_ for _ in ()).throw(PermissionError("denied")))
        with pytest.raises(ExecutionRefused) as info:
            wire.pack_sandbox_tree(box.root)
        assert type(info.value) is ExecutionRefused


# ====================================================================================================== BLOCKING 3: vanishing files
def test_a_file_that_vanishes_between_the_listing_and_the_look_is_not_over_quota(tmp_path, monkeypatch):
    (tmp_path / "keep").write_bytes(b"x" * 7)
    (tmp_path / "gone").write_bytes(b"y" * 9)
    real = os.lstat

    def lstat(path, *a, **k):
        if os.path.basename(str(path)) == "gone":
            raise FileNotFoundError(errno.ENOENT, "vanished")
        return real(path, *a, **k)
    monkeypatch.setattr(linux_runner.os, "lstat", lstat)
    assert linux_runner._tree_bytes(str(tmp_path)) == 7


def test_a_directory_that_vanishes_during_the_walk_is_not_over_quota(tmp_path, monkeypatch):
    (tmp_path / "keep").write_bytes(b"x" * 7)
    real_walk = os.walk

    def walk(path, onerror=None, **kw):
        yield from real_walk(path, onerror=onerror, **kw)
        onerror(FileNotFoundError(errno.ENOENT, "scandir: the directory is gone"))
    monkeypatch.setattr(linux_runner.os, "walk", walk)
    assert linux_runner._tree_bytes(str(tmp_path)) == 7


@pytest.mark.parametrize("code", [errno.EACCES, errno.EPERM, errno.EIO])
def test_other_errors_still_count_as_unreadable(tmp_path, monkeypatch, code):
    (tmp_path / "keep").write_bytes(b"x")
    real_walk, real_lstat = os.walk, os.lstat

    def walk(path, onerror=None, **kw):
        yield from real_walk(path, onerror=onerror, **kw)
        onerror(OSError(code, "denied"))
    monkeypatch.setattr(linux_runner.os, "walk", walk)
    assert linux_runner._tree_bytes(str(tmp_path)) == linux_runner.UNREADABLE_TREE
    monkeypatch.undo()

    def lstat(path, *a, **k):
        if os.path.basename(str(path)) == "keep":
            raise OSError(code, "denied")
        return real_lstat(path, *a, **k)
    monkeypatch.setattr(linux_runner.os, "lstat", lstat)
    assert linux_runner._tree_bytes(str(tmp_path)) == linux_runner.UNREADABLE_TREE


# ====================================================================================================== SHOULD: the job parent
def _posix_stat(monkeypatch, parent, *, mode=stat.S_IFDIR | 0o700, uid=1000):
    """Make ``lstat(parent)`` answer like a Linux directory (the fakes run on Windows too) and the runner believe it is on POSIX."""
    real = os.lstat

    def lstat(path, *a, **k):
        if str(path) == str(parent):
            return types.SimpleNamespace(st_mode=mode, st_uid=uid, st_mtime=real(path).st_mtime)
        return real(path, *a, **k)
    monkeypatch.setattr(linux_runner.os, "lstat", lstat)
    monkeypatch.setattr(linux_runner, "_is_posix", lambda: True)
    monkeypatch.setattr(linux_runner.os, "geteuid", lambda: 1000, raising=False)


def test_the_job_parent_is_created_with_mode_0700(tmp_path, monkeypatch):
    parent = tmp_path / "jobs"
    modes = []
    real = os.makedirs
    monkeypatch.setattr(linux_runner.os, "makedirs", lambda path, mode=0o777, exist_ok=False: (modes.append(mode), real(path, exist_ok=exist_ok))[1])
    _posix_stat(monkeypatch, parent)
    linux_runner.ensure_job_parent(str(parent))
    assert modes == [0o700]


@pytest.mark.parametrize("mode,uid,message", [(stat.S_IFDIR | 0o770, 1000, "writable"), (stat.S_IFDIR | 0o707, 1000, "writable"),
                                              (stat.S_IFDIR | 0o700, 1001, "not owned"), (stat.S_IFLNK | 0o700, 1000, "not a directory")])
def test_an_existing_job_parent_that_is_not_ours_and_private_is_refused(tmp_path, monkeypatch, mode, uid, message):
    parent = tmp_path / "jobs"
    parent.mkdir()
    _posix_stat(monkeypatch, parent, mode=mode, uid=uid)
    with pytest.raises(OSError, match=message):
        linux_runner.ensure_job_parent(str(parent))


def test_job_roots_a_crashed_runner_left_behind_are_removed_at_start(tmp_path, monkeypatch):
    parent = tmp_path / "jobs"
    for name in ("orrery-old", "orrery-new", "other-old"):
        (parent / name).mkdir(parents=True)
        (parent / name / "f").write_bytes(b"x")
    long_ago = 1000.0
    for name in ("orrery-old", "other-old"):
        os.utime(parent / name, (long_ago, long_ago))
    _posix_stat(monkeypatch, parent)
    linux_runner.ensure_job_parent(str(parent))
    assert sorted(p.name for p in parent.iterdir()) == ["orrery-new", "other-old"]  # only stale orrery-* roots are touched


def test_handle_and_the_probe_both_go_through_ensure_job_parent():
    source = (ROOT / "orrery" / "exec_isolation" / "guest" / "linux_runner.py").read_text(encoding="utf-8")
    assert source.count("ensure_job_parent(job_parent)") == 1 and source.count("ensure_job_parent(JOB_PARENT)") == 1
    assert source.count("os.makedirs(job_parent, mode=0o700, exist_ok=True)") == 1  # only inside ensure_job_parent
    assert "makedirs(JOB_PARENT" not in source


# ====================================================================================================== SHOULD: credential configs
@pytest.mark.parametrize("name,content", [
    ("pip.ini", b"[global]\nindex-url = https://TOKEN:@pypi.example/simple\n"),
    ("pip.conf", b"[global]\nindex-url = https://ghp_abcdef@pypi.example/simple\n"),
    (".netrc", b"machine example.org login me password hunter2\n"),
    ("_netrc", b"machine example.org login me password hunter2\n"),
    (".pypirc", b"[pypi]\nusername = __token__\npassword = pypi-AgEI\n"),
    (".yarnrc.yml", b"npmRegistries:\n  'https://r.example':\n    npmAuthToken: abc\n"),
    (".yarnrc", b"registry \"https://r.example\"\n_authToken abc\n"),
])
def test_more_credential_shapes_and_files_are_refused(tmp_path, name, content):
    root = tree(tmp_path, {"cfg/" + name: content})
    with pytest.raises(ExecutionRefused, match="credentials|password-store"):  # .netrc / .pypirc are also refused by name
        mapping.check_mapping_path(root, [], home=elsewhere(tmp_path))


def test_a_plain_index_url_and_a_user_less_config_are_fine(tmp_path):
    root = tree(tmp_path, {"cfg/pip.ini": b"[global]\nindex-url = https://pypi.example/simple\nextra = https://x.example/a/b@c\n",
                           "cfg/.yarnrc.yml": b"nodeLinker: node-modules\n"})
    assert mapping.check_mapping_path(root, [], home=elsewhere(tmp_path)) == root.resolve()


# ====================================================================================================== SHOULD: seccomp
@pytest.mark.parametrize("arch,shmget,secret", [("x86_64", 29, 447), ("aarch64", 194, 447)])
def test_shmget_and_memfd_secret_are_denied_in_the_evaluated_filter(arch, shmget, secret):
    prog = seccomp.build_filter(arch)
    for number in (shmget, secret):
        assert seccomp.evaluate(prog, arch, number, (0, 0, 0)) == 0x00050000 | seccomp.EPERM
    table = seccomp.denied_actions(arch)
    assert table["shmget"] == (shmget, seccomp.EPERM) and table["memfd_secret"] == (secret, seccomp.EPERM)
    # the neighbours stay allowed: shmat/shmdt are useless without a segment, and a number next to memfd_secret is some other call
    assert seccomp.evaluate(prog, arch, 446, (0, 0, 0)) == seccomp.RET_ALLOW


def test_the_seccomp_tables_cite_their_kernel_sources():
    source = (ROOT / "orrery" / "exec_isolation" / "guest" / "seccomp.py").read_text(encoding="utf-8")
    assert "syscall_64.tbl: 29 shmget" in source and "__NR_shmget 194" in source and "memfd_secret is 447" in source


# ====================================================================================================== SHOULD: wsl close and start
def _wsl_pair(tmp_path, monkeypatch):
    from orrery.tests.exec_isolation_fakes import FakeWslTransport, ScriptedExecutor, echo_token_script, wsl_config
    monkeypatch.setattr(wsl, "_lock_dir", lambda: tmp_path)
    transport = FakeWslTransport(tmp_path, ScriptedExecutor(echo_token_script))
    return wsl.WslSession(wsl_config(), transport), transport


def test_close_records_a_terminate_that_failed(tmp_path, monkeypatch, caplog):
    session, transport = _wsl_pair(tmp_path, monkeypatch)
    session._terminate_first = True
    session._identity_ok = True
    transport.terminate = lambda: (_ for _ in ()).throw(OSError("wsl.exe did not answer"))  # type: ignore[method-assign]
    with caplog.at_level(logging.WARNING):
        session.close()
    atexit.unregister(session.close)  # a session whose terminate raises must not stay registered for the interpreter's exit
    assert session.close_errors == ["terminate-failed: OSError"] and session._terminate_first is True  # the restart is still owed
    assert any("could not be terminated" in record.getMessage() for record in caplog.records)


def test_a_new_session_restarts_the_distro_before_its_first_verification(tmp_path, monkeypatch):
    session, transport = _wsl_pair(tmp_path, monkeypatch)
    try:
        assert transport.terminations == 0
        session.capabilities()  # first use: terminate, then verify
        assert transport.terminations == 1 and session._never_started is False
        session._verified_jobs = 0
        session.ensure_ready()
        assert transport.terminations == 1  # a verified distro is not restarted again for nothing
    finally:
        session.close()


# ====================================================================================================== SHOULD: only name errors are the sample's fault
@pytest.mark.parametrize("code,expected", [(errno.ENAMETOOLONG, wire.UntrustedData), (errno.EEXIST, wire.UntrustedData),
                                           (errno.EINVAL, wire.UntrustedData), (errno.ENOSPC, ExecutionRefused),
                                           (errno.EACCES, ExecutionRefused), (errno.EIO, ExecutionRefused)])
def test_only_name_type_storage_errors_are_blamed_on_the_guest(tmp_path, monkeypatch, code, expected):
    root = tmp_path / "sandbox"
    for name in ("work", "home", "tmp"):
        (root / name).mkdir(parents=True)
    monkeypatch.setattr(bundle, "write_entries", lambda *a, **k: (_ for _ in ()).throw(OSError(code, "x")))
    with pytest.raises(expected) as info:
        wire.apply_tree(root, [])
    assert type(info.value) is expected


@pytest.mark.skipif(os.name != "nt", reason="winerror codes")
@pytest.mark.parametrize("winerror,expected", [(206, wire.UntrustedData), (123, wire.UntrustedData), (112, ExecutionRefused), (32, ExecutionRefused)])
def test_windows_storage_errors_by_winerror(tmp_path, monkeypatch, winerror, expected):
    root = tmp_path / "sandbox"
    for name in ("work", "home", "tmp"):
        (root / name).mkdir(parents=True)
    monkeypatch.setattr(bundle, "write_entries", lambda *a, **k: (_ for _ in ()).throw(OSError(0, "x", None, winerror)))
    with pytest.raises(expected) as info:
        wire.apply_tree(root, [])
    assert type(info.value) is expected


# ====================================================================================================== SHOULD: tests for the surviving mutations
def test_the_watcher_verdict_combines_the_walk_and_the_disk(tmp_path):
    (tmp_path / "f").write_bytes(b"x" * 10)
    limit = 100
    assert linux_runner._quota_exceeded(str(tmp_path), limit, 10_000, 10_000) is False
    assert linux_runner._quota_exceeded(str(tmp_path), limit, 10_000, 10_000 - 3 * limit) is True  # small walk, big disk loss
    assert linux_runner._quota_exceeded(str(tmp_path), 5, 10_000, 10_000) is True  # big walk, no disk loss
    assert linux_runner._quota_exceeded(str(tmp_path), limit, None, None) is False  # no free-space reading: the walk decides


def test_the_watcher_thread_uses_that_verdict():
    source = (ROOT / "orrery" / "exec_isolation" / "guest" / "linux_runner.py").read_text(encoding="utf-8")
    assert "if _quota_exceeded(self.job_root, limit, free_at_start, _free_bytes(self.job_root), misses):" in source


def test_the_wsb_session_hands_its_inside_roots_to_the_mapping_check(make_session, tmp_path, monkeypatch):
    sentinel = tmp_path / "nowhere"
    monkeypatch.setattr(wsb.WsbSession, "_forbidden_inside", lambda self: [sentinel])  # fake_home stubs it to []; this test does not
    seen = []
    real = wsb.check_mapping_path
    monkeypatch.setattr(wsb, "check_mapping_path", lambda path, roots, **kw: (seen.append(kw.get("forbidden_inside")), real(path, roots, **kw))[1])
    session, _driver = make_session()
    run_py(session)
    assert seen and all(entry == [sentinel] for entry in seen)


@pytest.mark.skipif(os.name != "nt", reason="the handle-based open is the Windows path")
def test_read_untrusted_file_opens_through_the_handle_check_on_windows(tmp_path, monkeypatch):
    target = tmp_path / "f.bin"
    target.write_bytes(b"data")
    seen = []
    real = wire._open_regular_no_reparse
    monkeypatch.setattr(wire, "_open_regular_no_reparse", lambda path: (seen.append(path), real(path))[1])
    assert wire.read_untrusted_file(str(target), 100) == b"data" and seen == [str(target)]


def test_a_reader_still_blocked_on_a_pipe_marks_the_linux_job_dirty(tmp_path, monkeypatch):
    import threading

    class FastJoin(threading.Thread):
        def join(self, timeout=None):
            super().join(min(timeout or 0.1, 0.1))

    read_fd, write_fd = os.pipe()  # the write end stays open: something outside the job holds it
    other_read, other_write = os.pipe()
    os.close(other_write)  # stderr is at EOF at once
    proc = types.SimpleNamespace(pid=1, returncode=0, stdout=os.fdopen(read_fd, "rb"), stderr=os.fdopen(other_read, "rb"),
                                 wait=lambda timeout=None: 0)
    monkeypatch.setattr(linux_runner.subprocess, "Popen", lambda *a, **k: proc)
    monkeypatch.setattr(linux_runner, "seccomp_pipe", lambda: os.pipe()[0])
    monkeypatch.setattr(linux_runner, "_kill_session", lambda pid: None)
    monkeypatch.setattr(linux_runner.os, "killpg", lambda *a: None, raising=False)
    monkeypatch.setattr(linux_runner, "signal", types.SimpleNamespace(SIGKILL=9))
    monkeypatch.setattr(linux_runner.BwrapExecutor, "_limits", lambda self, timeout: None)
    monkeypatch.setattr(linux_runner, "threading", types.SimpleNamespace(Thread=FastJoin, Event=threading.Event))
    executor = linux_runner.BwrapExecutor(str(tmp_path), {})
    try:
        outcome = executor.run(["/bin/true"], str(tmp_path), {}, 5, 1000, 1000, False)
        assert outcome.exit == 0 and "output-pipe-held-open" in executor.dirty
    finally:
        os.close(write_fd)


def test_the_windows_runner_reports_the_same_reason():
    source = (ROOT / "orrery" / "exec_isolation" / "guest" / "win_runner.py").read_text(encoding="utf-8")
    assert 'self.dirty.append("output-pipe-held-open")' in source


# ====================================================================================================== SHOULD: OEM code page and README
class _Kernel:
    def __init__(self, cp):
        self.cp = cp

    def GetOEMCP(self):
        if self.cp is None:
            raise OSError("no")
        return self.cp


@pytest.mark.parametrize("cp,expected", [(850, "cp850"), (99999, "cp437"), (None, "cp437")])
def test_the_oem_code_page_falls_back_when_python_does_not_know_it(cp, expected):
    api = winuser.Win32UserApi.__new__(winuser.Win32UserApi)
    api.k32 = _Kernel(cp)
    assert api._oem_encoding() == expected


def test_a_task_listing_with_an_unknown_code_page_still_decodes():
    api = winuser.Win32UserApi.__new__(winuser.Win32UserApi)
    api.k32 = _Kernel(99999)
    api._run = lambda argv, timeout=60, encoding="utf-8": b"\"\\T\xe9st\",\"x\",\"y\"\r\n".decode(encoding, "replace")  # type: ignore[method-assign]
    assert api.task_names() == {"\\T" + b"\xe9".decode("cp437") + "st"}  # decoded with cp437 instead of a LookupError


def test_verify_owner_checks_every_entry_below_the_root_not_only_the_root(tmp_path):
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "f.txt").write_bytes(b"x")
    api = winuser.Win32UserApi.__new__(winuser.Win32UserApi)
    api.owner_sid = lambda path: "S-1-5-18" if path.endswith("f.txt") else SID  # type: ignore[method-assign]  # System still owns one input
    with pytest.raises(winuser.JobUserError, match="not owned"):
        api.verify_owner(str(tmp_path), SID)
    api.owner_sid = lambda path: SID  # type: ignore[method-assign]
    api.verify_owner(str(tmp_path), SID)
