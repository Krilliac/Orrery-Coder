"""Round 8 of the isolation lane: the confirmed findings of the external review (F-01 owner-charged quota, F-05 WSL quota, F-06 one bad
sample must not abort the run, F-08 handle-based reparse check, F-07 stream close, F-04 mapping guards, F-03 DACL and clear_dir, F-10
schtasks decoding / profile / list probes) and PATH-07 (no host toolchain probing without permission). Fake layers only."""
from __future__ import annotations

import ast
import ctypes
import errno
import os
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "orrery-zero"))
sys.path.insert(0, str(ROOT / "orrery-zero" / "eval" / "multilang"))

from orrery.exec_isolation import mapping, wire, wsb, wsl  # noqa: E402
from orrery.exec_isolation.guest import bundle, jobcore, linux_runner, seccomp, winuser  # noqa: E402
from orrery.execution_guard import ExecutionRefused  # noqa: E402
from orrery.tests.exec_isolation_fakes import FakeJobQuota, fake_home  # noqa: E402,F401
from orrery.tests.test_exec_isolation_hardening import FakeUserApi  # noqa: E402
from orrery.tests.test_exec_isolation_round4 import elsewhere, tree  # noqa: E402
from orrery.tests.test_exec_isolation_round5 import _mgr  # noqa: E402

pytestmark = pytest.mark.usefixtures("fake_home")


# ====================================================================================================== F-01
def test_the_job_user_is_made_owner_of_every_work_path():
    api = FakeUserApi()
    mgr = winuser.JobUserManager(api, work_paths=["WORK", "OTHER"], protected_paths=["EXCHANGE"])
    user = mgr.create()
    mgr.adopt(user)
    assert [c for c in api.calls if c[0] == "set_owner"] == [("set_owner", "WORK", user.sid), ("set_owner", "OTHER", user.sid)]


def test_a_failed_ownership_change_refuses_the_job():
    api = FakeUserApi()
    mgr = _mgr(api)
    user = mgr.create()
    api.fail_on = "set_owner"
    with pytest.raises(winuser.JobUserError):
        mgr.adopt(user)


def _spec(label="run"):
    return {"proto": 1, "job": "a" * 32, "steps": [{"argv": ["x"], "timeout_s": 5, "label": label}],
            "limits": {"max_stdout_bytes": 1000, "max_stderr_bytes": 1000}, "return_tree": False,
            "extra_files": [{"path": "scripts/run.sh", "b64": "ZWNobyBoaQ=="}]}


def test_the_inputs_are_adopted_after_they_are_written_and_before_the_first_step(tmp_path):
    events = []
    root = tmp_path / "sb"

    class Executor:
        dirty: list = []

        def adopt_inputs(self):
            events.append(("adopt", (root / "scripts" / "run.sh").is_file()))  # the extra file already exists

        def run(self, argv, cwd, env, timeout, max_out, max_err, tail):
            events.append(("run", None))
            return jobcore.StepOutcome(0, stdout=b"ok")
    jobcore.run_job(_spec(), None, str(root), Executor(), sep="/", tokens={}, passthrough_env={})
    assert events == [("adopt", True), ("run", None)]


def test_a_job_whose_inputs_cannot_be_adopted_never_runs(tmp_path):
    ran = []

    class Executor:
        dirty: list = []

        def adopt_inputs(self):
            raise winuser.JobUserError("icacls failed")

        def run(self, *a):
            ran.append(1)
    with pytest.raises(winuser.JobUserError):
        jobcore.run_job(_spec(), None, str(tmp_path / "sb"), Executor(), sep="/", tokens={}, passthrough_env={})
    assert ran == []


def test_the_real_api_sets_the_owner_recursively_and_never_continues_past_errors():
    api = winuser.Win32UserApi.__new__(winuser.Win32UserApi)
    captured = []
    api._icacls = lambda path, *args: captured.append((path, args))  # type: ignore[method-assign]
    api.verify_owner = lambda path, sid: None  # type: ignore[method-assign]
    api.set_owner("C:\\sandbox", "S-1-5-21-1-2-3-1001")
    assert captured == [("C:\\sandbox", ("/setowner", "*S-1-5-21-1-2-3-1001", "/T"))]  # no /C: icacls would exit 0 whatever failed


@pytest.mark.skipif(os.name != "nt", reason="win_runner binds ctypes.WinDLL")
def test_the_windows_executor_adopts_through_its_manager():
    from orrery.exec_isolation.guest import win_runner
    api = FakeUserApi()
    mgr = _mgr(api)
    executor = win_runner.WindowsExecutor(manager=mgr)
    executor.adopt_inputs()  # no user yet: nothing to do
    assert not [c for c in api.calls if c[0] == "set_owner"]
    executor._user = mgr.create()
    executor.adopt_inputs()
    assert [c for c in api.calls if c[0] == "set_owner"] == [("set_owner", "WORK", executor._user.sid)]


# ====================================================================================================== F-05
def test_wsl_jobs_live_on_the_distros_disk_not_in_ram():
    assert linux_runner.JOB_PARENT == "/var/tmp/orrery-jobs" and not linux_runner.JOB_PARENT.startswith("/dev/shm")


@pytest.mark.parametrize("arch,number", [("x86_64", 319), ("aarch64", 279)])
def test_memfd_create_is_denied(arch, number):
    table = seccomp.denied_actions(arch)
    assert table["memfd_create"] == (number, seccomp.EPERM)
    assert seccomp.evaluate(seccomp.build_filter(arch), arch, number, ()) == 0x00050000 | seccomp.EPERM


def test_the_job_root_is_made_owner_accessible_before_the_walk(tmp_path, monkeypatch):
    job_root = tmp_path / "job"
    (job_root / "sub").mkdir(parents=True)
    calls = []
    real_chmod = os.chmod
    monkeypatch.setattr(linux_runner.os, "chmod", lambda p, m, **kw: (calls.append(str(p)), real_chmod(p, m))[1])
    assert linux_runner._remove_job_root(str(job_root)) is False
    assert calls[0] == str(job_root)


def test_the_job_parent_is_created_with_owner_only_mode(tmp_path):
    parent = tmp_path / "jobs"
    out = []

    class Out:
        def write(self, data):
            out.append(data)

        def flush(self):
            pass

    class Executor:
        dirty: list = []

        def run(self, *a):
            return jobcore.StepOutcome(0)
    spec = _spec()
    spec["nonce"] = "n" * 32
    linux_runner.handle(spec, b"", Out(), executor_factory=lambda root, rl: Executor(), job_parent=str(parent), quota_factory=FakeJobQuota)
    assert parent.is_dir() and out


def test_closing_a_session_terminates_a_distro_that_was_flagged_suspicious(tmp_path, monkeypatch):
    from orrery.tests.exec_isolation_fakes import FakeWslTransport, ScriptedExecutor, echo_token_script, wsl_config
    monkeypatch.setattr(wsl, "_lock_dir", lambda: tmp_path)
    transport = FakeWslTransport(tmp_path, ScriptedExecutor(echo_token_script))
    session = wsl.WslSession(wsl_config(), transport)
    session._terminate_first = True
    session._identity_ok = True  # the last verify() got past every identity check
    session.close()
    assert transport.terminations == 1 and session._terminate_first is False
    clean = wsl.WslSession(wsl_config(), FakeWslTransport(tmp_path, ScriptedExecutor(echo_token_script)))
    clean.close()
    assert clean.transport.terminations == 0


# ====================================================================================================== F-06
def _box(tmp_path):
    return types.SimpleNamespace(workdir=tmp_path, env_extra={}, needs=(), hide=(), _clean=lambda text, *a: text)


def _tooluse_backend(delay):
    def backend(**request):
        if request["kind"] == "capabilities":
            return {"languages": {}, "shells": {"bash": "x"}}
        time.sleep(delay)
        return {"exit": 0, "stdout": b"ok", "stderr": b"", "timed_out": False, "truncated": False}
    return backend


def test_a_tiny_model_chosen_timeout_is_a_timeout_not_an_aborted_run(tmp_path):
    from tooluse import protocol
    out = protocol.execute_call(_box(tmp_path), "run", {"shell": "bash", "script": "echo hi", "timeout_s": 0.1},
                                execution_backend=_tooluse_backend(0.4))  # the backend's own floor is longer than 0.1 s
    assert out["stdout"] == "ok"


def test_a_backend_that_really_hangs_still_aborts(tmp_path, monkeypatch):
    from tooluse import protocol
    monkeypatch.setattr(protocol, "BACKEND_MIN_WALL_S", 0.05)
    with pytest.raises(ExecutionRefused, match="wall time"):
        protocol.execute_call(_box(tmp_path), "run", {"shell": "bash", "script": "echo hi", "timeout_s": 0.1},
                              execution_backend=_tooluse_backend(0.5))


def test_guest_data_that_cannot_be_stored_on_this_host_fails_the_sample_not_the_run(tmp_path, monkeypatch):
    root = tmp_path / "sandbox"
    for name in ("work", "home", "tmp"):
        (root / name).mkdir(parents=True)
    (root / "work" / "keep.txt").write_text("before")
    monkeypatch.setattr(bundle, "write_entries", lambda *a, **k: (_ for _ in ()).throw(OSError(errno.ENAMETOOLONG, "path too long")))
    with pytest.raises(wire.UntrustedData):
        wire.apply_tree(root, [bundle.Entry(bundle.KIND_FILE, "work/" + "a" * 150, b"x")])
    assert (root / "work" / "keep.txt").read_text() == "before"  # the previous tree is intact
    assert sorted(p.name for p in root.iterdir()) == ["home", "tmp", "work"]  # staging cleaned up


def test_finish_tooluse_turns_unstorable_guest_data_into_an_untrusted_sample(tmp_path, monkeypatch):
    step = types.SimpleNamespace(stderr=b"", truncated=False, exit=0, stdout=b"", timed_out=False)
    result = types.SimpleNamespace(status="ok", steps=[step], bundle_overflow=False, bundle_dropped=0)
    monkeypatch.setattr(wire, "verify_bundle_bytes", lambda out, res: [])
    monkeypatch.setattr(wire, "apply_tree", lambda root, entries: (_ for _ in ()).throw(wire.UntrustedData("x")))
    out = wsb.finish_tooluse(tmp_path, result, b"bundle", 1000)
    assert out["exit"] == -1 and wire.UNTRUSTED_FLAG.encode() in out["stderr"]


def test_a_host_side_failure_to_swap_the_tree_is_still_a_refusal(tmp_path, monkeypatch):
    root = tmp_path / "sandbox"
    for name in ("work", "home", "tmp"):
        (root / name).mkdir(parents=True)
    monkeypatch.setattr(wire.os, "rename", lambda *a, **k: (_ for _ in ()).throw(PermissionError("busy")))
    monkeypatch.setattr(wire.time, "sleep", lambda s: None)
    with pytest.raises(ExecutionRefused) as info:
        wire.apply_tree(root, [])
    assert type(info.value) is ExecutionRefused  # not UntrustedData: the guest is not to blame


@pytest.mark.parametrize("name", ["a~1.txt", "dir/LONGFI~1.TXT", "x~9", "work/0longf~1.txt"])
def test_names_that_look_like_ntfs_short_aliases_are_not_portable(name):
    assert bundle.valid_relpath(name) is False


@pytest.mark.parametrize("name", ["a~b.txt", "~tmp", "file~.txt", "a.b~", "x~y1"])
def test_other_tildes_are_fine(name):
    assert bundle.valid_relpath(name) is True


def test_skipped_entries_count_toward_the_entry_cap(tmp_path):
    base = tmp_path / "t"
    (base / "work").mkdir(parents=True)
    for index in range(5):
        (base / "work" / f"bad~{index}.txt").write_bytes(b"x")  # dropped: a short-alias name
    limits = bundle.Limits(max_entries=3)
    with pytest.raises(bundle.BundleError, match="skipped"):
        bundle.pack_roots(base, ("work",), limits, on_link="skip")
    data, dropped = bundle.pack_roots(base, ("work",), bundle.Limits(max_entries=10), on_link="skip")
    assert dropped == 5


# ====================================================================================================== F-08
@pytest.mark.skipif(os.name != "nt", reason="reparse points and handles")
def test_the_handle_based_open_refuses_a_junction_a_directory_and_accepts_a_file(tmp_path):
    target = tmp_path / "target"
    target.mkdir()
    plain = tmp_path / "plain.bin"
    plain.write_bytes(b"data")
    junction = tmp_path / "junction"
    made = subprocess.run(["cmd", "/c", "mklink", "/J", str(junction), str(target)], capture_output=True)
    if made.returncode != 0:
        pytest.skip("cannot create a junction here")
    fd = wire._open_regular_no_reparse(str(plain))
    try:
        assert os.read(fd, 10) == b"data"
    finally:
        os.close(fd)
    for bad in (junction, target):  # a directory (or a junction, which is one) cannot even be opened as a file: access denied, or refused
        with pytest.raises((wire.UntrustedData, PermissionError)):
            wire._open_regular_no_reparse(str(bad))
        with pytest.raises(wire.UntrustedData):  # and through the real reader that is an untrusted file
            monkeypatched = wire.read_untrusted_file
            wire._real_regular_stat, saved = (lambda path: os.lstat(plain)), wire._real_regular_stat
            try:
                monkeypatched(str(bad), 100)
            finally:
                wire._real_regular_stat = saved


@pytest.mark.skipif(os.name != "nt", reason="reparse points and handles")
def test_a_link_swapped_in_after_the_lstat_is_refused_at_open(tmp_path, monkeypatch):
    target = tmp_path / "secret_dir"
    target.mkdir()
    plain = tmp_path / "plain.bin"
    plain.write_bytes(b"data")
    swapped = tmp_path / "swapped"
    made = subprocess.run(["cmd", "/c", "mklink", "/J", str(swapped), str(target)], capture_output=True)
    if made.returncode != 0:
        pytest.skip("cannot create a junction here")
    monkeypatch.setattr(wire, "_real_regular_stat", lambda path: os.lstat(plain))  # the lstat saw a regular file...
    with pytest.raises(wire.UntrustedData):  # ...but the path is a link by the time it is opened
        wire.read_untrusted_file(str(swapped), 1000)


def test_a_regular_file_is_still_read(tmp_path):
    path = tmp_path / "f"
    path.write_bytes(b"abc")
    assert wire.read_untrusted_file(str(path), 100) == b"abc"
    assert wire.OPEN_TRIES <= 5  # the sharing-violation retry is bounded to a few short tries


# ====================================================================================================== F-07
class _Reader:
    def __init__(self, alive):
        self._alive = alive

    def is_alive(self):
        return self._alive


class _Stream:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


def test_a_stream_a_live_reader_is_blocked_on_is_not_closed():
    live, done = _Stream(), _Stream()
    left = jobcore.close_idle_streams((live, done), (_Reader(True), _Reader(False)))
    assert left == [True, False] and live.closed is False and done.closed is True


def test_both_runners_close_streams_through_the_guarded_helper():
    for name in ("win_runner.py", "linux_runner.py"):
        source = (ROOT / "orrery" / "exec_isolation" / "guest" / name).read_text(encoding="utf-8")
        assert "close_idle_streams((proc.stdout, proc.stderr), readers)" in source and "stream.close()" not in source


# ====================================================================================================== F-04
def test_a_toolchain_inside_the_repository_or_temp_is_refused(tmp_path):
    repo = tmp_path / "repo"
    (repo / "sub" / "tool").mkdir(parents=True)
    (tmp_path / "tools" / "py").mkdir(parents=True)
    home = elsewhere(tmp_path)
    with pytest.raises(ExecutionRefused):
        mapping.check_mapping_path(repo / "sub" / "tool", [], home=home, forbidden_inside=[repo])
    with pytest.raises(ExecutionRefused):
        mapping.check_mapping_path(repo, [], home=home, forbidden_inside=[repo])
    assert mapping.check_mapping_path(tmp_path / "tools" / "py", [], home=home, forbidden_inside=[repo]) == (tmp_path / "tools" / "py").resolve()
    with pytest.raises(ExecutionRefused):  # an ancestor of a forbidden root is still refused, as before
        mapping.check_mapping_path(tmp_path, [repo], home=home)


def test_the_session_passes_the_exchange_temp_and_repository_as_inside_roots(tmp_path, monkeypatch):
    monkeypatch.undo()  # fake_home stubs the method out for the other tests; this one wants the real one
    from orrery.exec_isolation.wsb import WsbSession
    cfg = types.SimpleNamespace(exchange_root=tmp_path)
    roots = WsbSession._forbidden_inside(types.SimpleNamespace(cfg=cfg))
    assert tmp_path in roots and Path(__file__).resolve().parents[2] in roots
    import tempfile
    assert Path(tempfile.gettempdir()) in roots
    assert Path.home() not in roots  # the profile has its own allowlist (AppData/Local/Programs/<tool> is allowed)


@pytest.mark.skipif(os.name != "nt", reason="8.3 short names")
def test_a_short_name_spelling_of_a_forbidden_root_still_matches(tmp_path):
    long_dir = tmp_path / "a_rather_long_directory_name"
    (long_dir / "tool").mkdir(parents=True)
    k32 = ctypes.WinDLL("kernel32")
    buf = ctypes.create_unicode_buffer(1024)
    if not k32.GetShortPathNameW(str(long_dir), buf, 1024) or buf.value.lower() == str(long_dir).lower():
        pytest.skip("8.3 names are not enabled on this volume")
    with pytest.raises(ExecutionRefused):
        mapping.check_mapping_path(long_dir / "tool", [], home=elsewhere(tmp_path), forbidden_inside=[Path(buf.value)])


@pytest.mark.parametrize("name", [".npmrc", "npmrc", "pip.ini", "pip.conf"])
def test_a_credential_far_into_a_package_manager_config_is_found(tmp_path, name):
    padding = b"# filler\n" * 20000  # well past the old 64 KiB window
    assert len(padding) > 1 << 17
    root = tree(tmp_path, {"cfg/" + name: padding + b"//registry.example/:_authToken=abc123\n"})
    with pytest.raises(ExecutionRefused, match="credentials"):
        mapping.check_mapping_path(root, [], home=elsewhere(tmp_path))


def test_an_index_url_with_a_password_is_a_credential_and_a_plain_one_is_not(tmp_path):
    bad = tree(tmp_path / "bad", {"cfg/pip.ini": b"[global]\nindex-url = https://user:s3cret@pypi.example/simple\n"})
    with pytest.raises(ExecutionRefused, match="credentials"):
        mapping.check_mapping_path(bad, [], home=elsewhere(tmp_path / "bad"))
    good = tree(tmp_path / "good", {"cfg/pip.ini": b"[global]\nindex-url = https://pypi.example/simple\n", "cfg/.npmrc": b"registry=https://r.example/\n"})
    assert mapping.check_mapping_path(good, [], home=elsewhere(tmp_path / "good")) == good.resolve()


def test_an_oversized_package_manager_config_is_refused_not_skipped(tmp_path, monkeypatch):
    monkeypatch.setattr(mapping, "MAX_CONTENT_SCAN_BYTES", 100)
    root = tree(tmp_path, {"cfg/pip.ini": b"x" * 500})
    with pytest.raises(ExecutionRefused, match="too large"):
        mapping.check_mapping_path(root, [], home=elsewhere(tmp_path))


# ====================================================================================================== F-03
def test_an_owner_rights_entry_is_granted_with_the_job_users_modify_right():
    api = winuser.Win32UserApi.__new__(winuser.Win32UserApi)
    captured = []
    api._icacls = lambda path, *args: captured.append(args)  # type: ignore[method-assign]
    api.grant("C:\\sandbox", "S-1-5-21-1-2-3-1001")
    assert ("/grant", "*S-1-3-4:(OI)(CI)M") in captured  # replaces the owner's implicit READ_CONTROL | WRITE_DAC


def test_clear_dir_is_iterative_and_removes_a_deep_tree(tmp_path, monkeypatch):
    deepest = tmp_path / "r"
    for part in "abcdefgh":
        deepest = deepest / part
    deepest.mkdir(parents=True)
    (deepest / "f.txt").write_text("x")
    (tmp_path / "r" / "top.txt").write_text("x")
    open_now, peak = [0], [0]
    real = os.scandir

    class Counting:
        def __init__(self, it):
            self.it = it

        def __enter__(self):
            open_now[0] += 1
            peak[0] = max(peak[0], open_now[0])
            return self.it.__enter__()

        def __exit__(self, *a):
            open_now[0] -= 1
            return self.it.__exit__(*a)
    monkeypatch.setattr(bundle.os, "scandir", lambda p: Counting(real(p)))
    bundle.clear_dir(tmp_path / "r")
    assert os.listdir(tmp_path / "r") == [] and peak[0] == 1  # never nested: depth no longer matters


def test_a_previous_jobs_undeletable_files_make_the_next_sample_untrusted_not_an_abort(tmp_path, monkeypatch):
    root = tmp_path / "sb"
    root.mkdir()
    (root / "poison").write_text("x")
    monkeypatch.setattr(jobcore.bundle, "clear_dir", lambda p: (_ for _ in ()).throw(PermissionError("denied")))

    class Executor:
        dirty: list = []

        def run(self, *a):
            raise AssertionError("must not run")
    with pytest.raises(jobcore.NotQuiet):
        jobcore.run_job(_spec(), None, str(root), Executor(), sep="/", tokens={}, passthrough_env={})


def test_the_exchange_loop_reports_that_as_a_not_quiet_result(tmp_path, monkeypatch):
    from orrery.exec_isolation.guest import exchange
    monkeypatch.setattr(jobcore, "run_job", lambda *a, **k: (_ for _ in ()).throw(jobcore.NotQuiet()))
    job = "b" * 32
    job_dir = tmp_path / "jobs" / job
    job_dir.mkdir(parents=True)
    import json
    (job_dir / "spec.json").write_text(json.dumps({"job": job}))

    class Executor:
        dirty: list = []
    exchange.process_job(str(job_dir), Executor(), sandbox_root=str(tmp_path / "sb"), tokens={}, passthrough={}, key=b"k" * 32)
    assert json.loads((job_dir / "result.json").read_text())["error"] == jobcore.NOT_QUIET


# ====================================================================================================== F-10
def test_schtasks_output_is_decoded_with_the_oem_code_page():
    api = winuser.Win32UserApi.__new__(winuser.Win32UserApi)
    seen = {}
    api._system32 = lambda name: name  # type: ignore[method-assign]
    api._oem_encoding = lambda: "cp850"  # type: ignore[method-assign]
    api._run = lambda argv, timeout=60, encoding="utf-8": seen.setdefault("enc", encoding) and '"\\caf\u00e9","N/A","Ready"\n'  # type: ignore[method-assign]
    assert api.task_names() == {"\\caf\u00e9"} and seen["enc"] == "cp850"


def test_run_decodes_bytes_with_the_requested_encoding(monkeypatch):
    api = winuser.Win32UserApi.__new__(winuser.Win32UserApi)
    monkeypatch.setattr(winuser.subprocess, "run", lambda *a, **k: types.SimpleNamespace(returncode=0, stdout=b"\x82"))
    assert api._run(["x"], encoding="cp850") == "\u00e9" and api._run(["x"]) == "\ufffd"


@pytest.mark.skipif(os.name != "nt", reason="winuser.Win32UserApi drives userenv.dll and ctypes.set_last_error, which exist only on Windows")
@pytest.mark.parametrize("error,raises", [(5, True), (2, False), (3, False), (0, False)])
def test_delete_profile_checks_the_result(error, raises):
    api = winuser.Win32UserApi.__new__(winuser.Win32UserApi)
    api.ct, api.wt = ctypes, __import__("ctypes").wintypes if os.name == "nt" else types.SimpleNamespace(BOOL=int)

    def delete(sid, a, b):
        ctypes.set_last_error(error)
        return 0 if error else 1
    api.userenv = types.SimpleNamespace(DeleteProfileW=delete)
    if raises:
        with pytest.raises(winuser.JobUserError):
            api.delete_profile("S-1")
    else:
        api.delete_profile("S-1")


def test_a_failed_profile_delete_is_reported_by_destroy():
    api = FakeUserApi()
    mgr = _mgr(api)
    user = mgr.create()
    api.fail_on = "delete_profile"
    assert "delete-profile" in mgr.destroy(user)


@pytest.mark.skipif(os.name != "nt", reason="win_runner binds ctypes.WinDLL")
def test_the_preflight_also_probes_listing_the_exchange_and_jobs_folders(monkeypatch, tmp_path):
    source = (ROOT / "orrery" / "exec_isolation" / "guest" / "win_runner.py").read_text(encoding="utf-8")
    assert '("exchange-list", "list", exchange_dir)' in source and '("jobs-list", "list", os.path.join(exchange_dir, "jobs"))' in source


# ====================================================================================================== PATH-07
@pytest.fixture
def executors(monkeypatch):
    import executors as ex
    monkeypatch.delenv("ORRERY_EXEC_ISOLATION", raising=False)
    return ex


def test_without_a_backend_or_permission_no_host_toolchain_is_probed(executors, monkeypatch):
    monkeypatch.setattr(executors, "detect_toolchains", lambda *a, **k: pytest.fail("host compilers were probed"))
    status = executors.execution_toolchains()
    assert set(status) == set(executors.LANGS) and not any(t.available for t in status.values())
    assert "not probed" in status["py"].version
    assert executors.toolchain_status("py").available is False


def test_with_the_explicit_permission_the_host_is_probed(executors, monkeypatch):
    sentinel = {lang: executors.Toolchain(True, "probed", None, {}) for lang in executors.LANGS}
    monkeypatch.setattr(executors, "detect_toolchains", lambda *a, **k: sentinel)
    assert executors.execution_toolchains(allow_unsandboxed_exec=True) is sentinel


def test_the_rustup_probe_runs_with_a_scrubbed_environment(executors, monkeypatch):
    seen = []
    which = {"rustc": "C:/x/rustc", "rustup": "C:/x/rustup"}
    monkeypatch.setattr(executors, "_TOOLCHAIN_CACHE", None)
    monkeypatch.setattr(executors.shutil, "which", lambda name, *a, **k: which.get(name))
    monkeypatch.setattr(executors, "_probe", lambda *a, **k: "v")
    monkeypatch.setattr(executors, "find_git_bash", lambda: None)
    monkeypatch.setenv("ORRERY_FAKE_SECRET_TOKEN", "hunter2")
    monkeypatch.setattr(executors.subprocess, "run", lambda argv, **kw: seen.append((argv, kw)) or types.SimpleNamespace(returncode=1, stdout=""))
    executors.detect_toolchains(refresh=True)
    (argv, kw), = [item for item in seen if item[0][1:] == ["which", "rustc"]]
    assert "env" in kw and "ORRERY_FAKE_SECRET_TOKEN" not in kw["env"]


def test_the_eval_main_passes_its_permission_flag_to_toolchain_discovery():
    source = (ROOT / "orrery-zero" / "eval" / "multilang" / "run_multilang_eval.py").read_text(encoding="utf-8")
    mod = ast.parse(source)
    discovery_calls = []
    forward_calls = []

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.scope: list[str] = []

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self.scope.append(node.name)
            self.generic_visit(node)
            self.scope.pop()

        def visit_Attribute(self, node: ast.Attribute) -> None:
            assert node.attr != "detect_toolchains", "run_multilang_eval must never touch detect_toolchains directly"
            self.generic_visit(node)

        def visit_Name(self, node: ast.Name) -> None:
            assert node.id != "detect_toolchains", "run_multilang_eval must never touch detect_toolchains directly"
            self.generic_visit(node)

        def visit_Call(self, node: ast.Call) -> None:
            fn = (
                node.func.attr
                if isinstance(node.func, ast.Attribute)
                else (node.func.id if isinstance(node.func, ast.Name) else None)
            )
            if fn in ("toolchain_status", "execution_toolchains", "run_self_check", "evaluate_language"):
                kws = {kw.arg: ast.unparse(kw.value) for kw in node.keywords if kw.arg}
                entry = (".".join(self.scope), fn, kws.get("allow_unsandboxed_exec"))
                if fn in ("toolchain_status", "execution_toolchains"):
                    discovery_calls.append(entry)
                else:
                    forward_calls.append(entry)
            self.generic_visit(node)

    _Visitor().visit(mod)
    assert discovery_calls == [
        ("evaluate_language", "toolchain_status", "allow_unsandboxed_exec"),
        ("run_self_check", "toolchain_status", "allow_unsandboxed_exec"),
        ("main", "execution_toolchains", "bool(args.allow_unsandboxed_exec)"),
    ]
    assert forward_calls == [
        ("main", "run_self_check", "args.allow_unsandboxed_exec"),
        ("main", "evaluate_language", "args.allow_unsandboxed_exec"),
    ]


@pytest.mark.skipif(os.name != "nt", reason="reparse points and handles")
def test_a_file_symlink_swapped_in_after_the_lstat_is_refused_by_the_handle_check(tmp_path, monkeypatch):
    target = tmp_path / "host_secret.txt"
    target.write_bytes(b"host secret")
    plain = tmp_path / "plain.bin"
    plain.write_bytes(b"data")
    link = tmp_path / "link.bin"
    try:
        os.symlink(target, link)
    except OSError:
        pytest.skip("cannot create a file symlink here")
    monkeypatch.setattr(wire, "_real_regular_stat", lambda path: os.lstat(plain))  # the lstat saw a plain file; the path is a link at open time
    with pytest.raises(wire.UntrustedData):
        wire.read_untrusted_file(str(link), 1000)
    with pytest.raises(wire.UntrustedData, match="link"):
        wire._open_regular_no_reparse(str(link))


# ====================================================================================================== round 7 review items
def test_a_kill_failure_alone_keeps_the_first_pass_unclean():
    """With no new task and no process, the failed kill is the only problem on the first pass: the pass must still not be quiet."""
    api = FakeUserApi()  # tasks_after == tasks_before: no task appears
    api.process_script = [[]]
    mgr = _mgr(api)
    user = mgr.create()
    state = {"n": 0}
    real = api.kill_user_processes

    def flaky(name):
        state["n"] += 1
        if state["n"] == 1:
            raise winuser.JobUserError("taskkill failed")
        return real(name)
    api.kill_user_processes = flaky  # type: ignore[method-assign]
    mgr.quiesce(user, sleep=lambda s: None)
    assert state["n"] == 2  # a second pass was needed because the first was not quiet


def test_a_task_that_appeared_during_the_job_is_fatal_even_when_every_pass_after_it_is_clean():
    api = FakeUserApi(tasks_after=(r"\Microsoft\Windows\Defrag", r"\evil"))
    mgr = _mgr(api)
    user = mgr.create()
    problems = mgr.quiesce(user, sleep=lambda s: None)
    assert "new-task" in problems and "not-quiet" in problems and ("delete_task", r"\evil") in api.calls
    assert "new-task" in winuser._FATAL_QUIESCE_PROBLEMS


def test_close_token_reports_a_failed_close():
    api = winuser.Win32UserApi.__new__(winuser.Win32UserApi)
    api.wt = types.SimpleNamespace(HANDLE=lambda v: v)
    api.k32 = types.SimpleNamespace(CloseHandle=lambda h: 0)
    with pytest.raises(winuser.JobUserError):
        api.close_token(5)
    api.k32 = types.SimpleNamespace(CloseHandle=lambda h: 1)
    api.close_token(5)


def test_a_failure_to_drop_debug_privilege_after_listing_is_an_error():
    api = winuser.Win32UserApi.__new__(winuser.Win32UserApi)
    api._list_processes = lambda: {1: None}  # type: ignore[method-assign]
    api._enable_debug_privilege = lambda enable=True: bool(enable)  # type: ignore[method-assign]  # enabling works, dropping "fails"
    with pytest.raises(winuser.JobUserError, match="switch SeDebugPrivilege off"):
        api.list_processes()
    api._enable_debug_privilege = lambda enable=True: True
    assert api.list_processes() == {1: None}


def test_a_quiesce_whose_listing_fails_on_the_privilege_drop_is_not_quiet():
    api = FakeUserApi()
    mgr = _mgr(api)
    user = mgr.create()
    api.fail_on = "list_processes"  # the api raises JobUserError from list_processes, as the privilege drop does
    problems = mgr.quiesce(user, sleep=lambda s: None, attempts=2)
    assert "enumerate-processes" in problems and "not-quiet" in problems


def test_the_quiesce_docstring_does_not_claim_the_account_disable_stops_running_processes():
    doc = winuser.JobUserManager.quiesce.__doc__
    assert "NEW" in doc and "logons only" in doc and "nothing can be started as the user from now on" not in doc


def test_the_readme_describes_what_the_code_does_for_new_tasks():
    text = (ROOT / "orrery-zero" / "exec_isolation" / "README.md").read_text(encoding="utf-8")
    assert "`new-task`" in text and "measure" in text
