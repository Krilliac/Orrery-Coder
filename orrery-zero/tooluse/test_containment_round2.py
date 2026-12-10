"""Benign fixtures for exceptional process ownership and file safety."""
from __future__ import annotations

import io
import os
from pathlib import Path
import stat
import subprocess
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
for directory in (ROOT, ROOT / "orrery-zero", ROOT / "orrery-zero/eval/multilang"):
    sys.path.insert(0, str(directory))
from tooluse import sandbox as sb
import executors as ex
from orrery import process_containment as pc


@pytest.mark.parametrize("runner", ["tooluse", "multilang", "capture"])
@pytest.mark.parametrize("failure", ["second_start", "wait"])
def test_exceptional_reader_or_wait_failure_closes_container(monkeypatch, tmp_path, runner, failure):
    events = []
    class Reader:
        def __init__(self, *args, **kwargs):
            self.started = False
        def start(self):
            events.append("start")
            if failure == "second_start" and events.count("start") == 2:
                raise RuntimeError("fixture start failure")
            self.started = True
        def join(self, *args, **kwargs):
            assert self.started
        def is_alive(self):
            return False
        def text(self):
            return ""
    def wait(**kwargs):
        raise RuntimeError("fixture wait failure")
    proc = SimpleNamespace(stdout=io.BytesIO(), stderr=io.BytesIO(), returncode=0, wait=wait)
    group = SimpleNamespace(contained=True, close=lambda: events.append("close"))
    if runner == "tooluse":
        monkeypatch.setattr(sb, "find_shell", lambda shell: "fixture")
        monkeypatch.setattr(sb, "_spawn", lambda *args: (proc, group))
        monkeypatch.setattr(sb.threading, "Thread", Reader)
        with sb.Sandbox(root=tmp_path, path_dirs=[]) as box:
            with pytest.raises(RuntimeError, match="fixture"):
                box.run("pwsh", "Write-Output benign")
    elif runner == "multilang":
        monkeypatch.setattr(ex, "spawn_contained", lambda *args, **kwargs: (proc, group))
        monkeypatch.setattr(ex, "_TailReader", Reader)
        with pytest.raises(RuntimeError, match="fixture"):
            ex.run_process(["fixture"], cwd=str(tmp_path), env={}, timeout=1)
    else:
        monkeypatch.setattr(pc.threading, "Thread", Reader)
        with pytest.raises(RuntimeError, match="fixture"):
            pc.capture_bounded(proc, group, timeout=1)
    assert events.count("close") == 1
    assert proc.stdout.closed and proc.stderr.closed


def test_tooluse_second_start_failure_closes_unowned_stderr_while_stdout_reader_alive(monkeypatch, tmp_path):
    """S1: if stdout's reader stays alive and stderr's Thread.start fails, close stderr without touching stdout."""
    class LivePipe(io.BytesIO):
        def close(self):
            pytest.fail("caller synchronously closed a live reader's stdout pipe")

    started_count = 0

    class Reader:
        def __init__(self, *args, **kwargs):
            self.alive = False

        def start(self):
            nonlocal started_count
            started_count += 1
            if started_count == 2:
                raise RuntimeError("fixture stderr start failure")
            self.alive = True

        def join(self, *args, **kwargs):
            pass

        def is_alive(self):
            return self.alive

    proc = SimpleNamespace(stdout=LivePipe(), stderr=io.BytesIO(), returncode=0, wait=lambda **kwargs: 0)
    closed_groups = []
    group = SimpleNamespace(contained=True, close=lambda: closed_groups.append(True))
    monkeypatch.setattr(sb, "find_shell", lambda shell: "fixture")
    monkeypatch.setattr(sb, "_spawn", lambda *args: (proc, group))
    monkeypatch.setattr(sb.threading, "Thread", Reader)
    try:
        with sb.Sandbox(root=tmp_path, path_dirs=[]) as box:
            with pytest.raises(RuntimeError, match="fixture stderr start failure"):
                box.run("pwsh", "Write-Output benign")
        assert closed_groups == [True]
        assert proc.stderr.closed, "unowned stderr pipe leaked when stdout reader remained alive"
    finally:
        io.BytesIO.close(proc.stdout)


@pytest.mark.skipif(os.name != "nt", reason="Windows ctypes prototypes")
def test_windows_ctypes_prototypes_and_short_path_use_private_kernel32(monkeypatch, tmp_path):
    """X1: every kernel32/ntdll function has explicit argtypes+restype and _root_spellings avoids global windll."""
    import ctypes

    lib = pc._kernel32()
    for name in (
        "CreateJobObjectW", "SetInformationJobObject", "AssignProcessToJobObject",
        "TerminateJobObject", "CloseHandle", "CreateToolhelp32Snapshot",
        "Thread32First", "Thread32Next", "OpenThread", "ResumeThread",
        "GetShortPathNameW",
    ):
        fn = getattr(lib, name)
        assert fn.argtypes is not None, f"{name} missing argtypes"
        assert fn.restype is not None, f"{name} missing restype"

    ntdll = pc._ntdll()
    assert ntdll.NtResumeProcess.argtypes is not None
    assert ntdll.NtResumeProcess.restype is not None

    calls = []

    class FakeKernel32:
        def GetShortPathNameW(self, src, buf, size):
            calls.append((src, size))
            buf.value = "C:\\SHORT~1\\root"
            return len(buf.value)

    monkeypatch.setattr(sb, "_kernel32", lambda: FakeKernel32())
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(kernel32=SimpleNamespace(
        GetShortPathNameW=lambda *a: pytest.fail("global ctypes.windll.kernel32 was called"),
    )))
    spellings = sb._root_spellings(tmp_path, str(tmp_path))
    assert calls, "_root_spellings did not call private _kernel32().GetShortPathNameW"
    assert "C:\\SHORT~1\\root" in spellings


def test_process_group_close_never_double_closes_job_handle(monkeypatch):
    """X1: clearing self.job before CloseHandle prevents double-close if CloseHandle raises or close repeats."""
    closed = []

    def fail_once(handle):
        closed.append(handle)
        raise OSError("fixture CloseHandle failure")

    fake_k32 = SimpleNamespace(TerminateJobObject=lambda *a: True, CloseHandle=fail_once)
    monkeypatch.setattr(pc, "_kernel32", lambda: fake_k32)
    monkeypatch.setattr(sb, "_kernel32", lambda: fake_k32)
    monkeypatch.setattr(pc, "IS_WINDOWS", True)
    monkeypatch.setattr(sb, "IS_WINDOWS", True)

    for cls in (pc._ProcessGroup, sb._ProcessGroup):
        closed.clear()
        group = object.__new__(cls)
        group.proc = SimpleNamespace(kill=lambda: None)
        group.job = 12345
        group.job_error = ""
        with pytest.raises(OSError, match="fixture CloseHandle failure"):
            group.close()
        group.close()
        assert closed == [12345]


@pytest.mark.parametrize("runner", ["multilang", "capture"])
def test_cleanup_does_not_close_pipe_owned_by_live_reader(monkeypatch, tmp_path, runner):
    class Pipe(io.BytesIO):
        def close(self):
            pytest.fail("caller synchronously closed a live reader's pipe")
    class Reader:
        def __init__(self, *args, **kwargs):
            pass
        def start(self):
            pass
        def join(self, *args, **kwargs):
            pass
        def is_alive(self):
            return True
        def text(self):
            return ""
    proc = SimpleNamespace(stdout=Pipe(), stderr=Pipe(), returncode=0, wait=lambda **kwargs: 0)
    closed = []
    group = SimpleNamespace(close=lambda: closed.append(True))
    try:
        if runner == "multilang":
            monkeypatch.setattr(ex, "spawn_contained", lambda *args, **kwargs: (proc, group))
            monkeypatch.setattr(ex, "_TailReader", Reader)
            ex.run_process(["fixture"], cwd=str(tmp_path), env={}, timeout=1)
        else:
            monkeypatch.setattr(pc.threading, "Thread", Reader)
            pc.capture_bounded(proc, group, timeout=1)
        assert closed == [True]
    finally:
        io.BytesIO.close(proc.stdout)
        io.BytesIO.close(proc.stderr)


@pytest.mark.skipif(sys.platform != "win32", reason="process_containment builds Win32 Job Object structures (ctypes.wintypes) only on Windows")
@pytest.mark.parametrize("api", ["SetInformationJobObject", "AssignProcessToJobObject"])
def test_later_job_api_exception_closes_every_created_handle(monkeypatch, api):
    created, closed = [], []
    def create(*args):
        created.append(len(created) + 1)
        return created[-1]
    def fail(*args):
        raise OSError("fixture API failure")
    kernel = SimpleNamespace(CreateJobObjectW=create, SetInformationJobObject=lambda *args: True,
                             AssignProcessToJobObject=lambda *args: True, CloseHandle=closed.append)
    setattr(kernel, api, fail)
    monkeypatch.setattr(pc, "_kernel32", lambda: kernel)
    monkeypatch.setattr(pc.time, "sleep", lambda seconds: None)
    assert pc._assign_job(SimpleNamespace(_handle=1))[0] is None
    assert closed == created


def test_cpp_verification_bounds_captured_output(monkeypatch, tmp_path):
    pytest.importorskip("tree_sitter")
    from orrery import cpp_mutator

    vcvars = tmp_path / "vcvars64.bat"
    vcvars.write_text("fixture", encoding="utf-8")
    monkeypatch.setenv("SystemRoot", str(tmp_path))
    events = []
    proc = SimpleNamespace(stdout=io.BytesIO(b"a" * (2 << 20)), stderr=io.BytesIO(), returncode=1,
                           wait=lambda **kwargs: 1,
                           communicate=lambda **kwargs: pytest.fail("unbounded communicate reached"))
    group = SimpleNamespace(contained=True, close=lambda: events.append("close"))
    monkeypatch.setattr(cpp_mutator, "spawn_contained", lambda *args, **kwargs: (proc, group))
    with pytest.raises(RuntimeError, match="MSVC compile failed") as error:
        cpp_mutator.verify_cpp_pair_with_msvc("broken", "fixed", "broken", "fixed", "", vcvars64=vcvars, allow_unsandboxed_exec=True)
    assert len(str(error.value).encode("utf-8")) < 100_000
    assert events == ["close"]


def test_pwsh_profile_paths_are_redirected(monkeypatch, tmp_path):
    monkeypatch.setattr(sb, "IS_WINDOWS", True)
    monkeypatch.setenv("LOCALAPPDATA", "fixture-private-profile")
    with sb.Sandbox(root=tmp_path, path_dirs=[]) as box:
        env = box.build_env("pwsh")
        assert env["LOCALAPPDATA"] == str(box.home)


@pytest.mark.parametrize("alias_subdir", ["", "Microsoft.PowerShell_fixture"])
def test_store_pwsh_alias_is_resolved_during_discovery(monkeypatch, tmp_path, alias_subdir):
    home = tmp_path / "PowerShell"
    home.mkdir()
    real = home / "pwsh.exe"
    real.write_bytes(b"fixture")
    alias = tmp_path / "WindowsApps" / alias_subdir / "pwsh.exe"
    monkeypatch.setattr(sb, "IS_WINDOWS", True)
    monkeypatch.setattr(sb, "_program_dirs", lambda: [])
    monkeypatch.setattr(sb.shutil, "which", lambda name: str(alias))
    calls = []
    def discover(argv, **kwargs):
        calls.append(argv)
        return SimpleNamespace(returncode=0, stdout=str(home).encode(), stderr=b"")
    monkeypatch.setattr(sb.subprocess, "run", discover)
    sb.find_shell.cache_clear()
    try:
        assert sb.find_shell("pwsh") == str(real)
        assert calls and "-NoProfile" in calls[0] and "$PSHOME" in calls[0][-1]
    finally:
        sb.find_shell.cache_clear()


def test_write_file_refuses_hardlink_before_truncation(tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"original")
    with sb.Sandbox(root=tmp_path, path_dirs=[]) as box:
        try:
            os.link(outside, box.workdir / "alias.txt")
        except OSError as error:
            pytest.skip(f"hardlinks unavailable: {type(error).__name__}")
        with pytest.raises(sb.SandboxError, match="link"):
            box.write_file("alias.txt", b"replacement")
        assert outside.read_bytes() == b"original"


@pytest.mark.parametrize("operation", ["write", "read"])
@pytest.mark.parametrize("linked_root", ["work", "sandbox"])
@pytest.mark.parametrize("link_kind", ["symlink", "reparse"])
def test_work_helpers_refuse_linked_roots(monkeypatch, tmp_path, operation, linked_root, link_kind):
    with sb.Sandbox(root=tmp_path, path_dirs=[]) as box:
        box.write_file("benign.txt", b"original")
        linked = box.workdir if linked_root == "work" else box.root
        original_lstat = Path.lstat
        def lstat(path):
            if path == linked:
                return SimpleNamespace(st_mode=stat.S_IFLNK if link_kind == "symlink" else stat.S_IFDIR,
                                       st_file_attributes=0x400 if link_kind == "reparse" else 0, st_nlink=1)
            return original_lstat(path)
        with monkeypatch.context() as patched:
            patched.setattr(Path, "lstat", lstat)
            with pytest.raises(sb.SandboxError, match="linked work paths"):
                if operation == "write":
                    box.write_file("benign.txt", b"replacement")
                else:
                    box.read_file("benign.txt")
        assert (box.workdir / "benign.txt").read_bytes() == b"original"


@pytest.mark.skipif(not hasattr(os, "O_NOFOLLOW"), reason="platform has no O_NOFOLLOW")
@pytest.mark.parametrize("operation", ["write", "read"])
def test_work_file_opens_with_nofollow(monkeypatch, tmp_path, operation):
    flags = []
    original = os.open
    def capture(path, mode, *args, **kwargs):
        flags.append(mode)
        return original(path, mode, *args, **kwargs)
    with sb.Sandbox(root=tmp_path, path_dirs=[]) as box:
        box.write_file("benign.txt", "hello")
        monkeypatch.setattr(sb.os, "open", capture)
        if operation == "write":
            box.write_file("benign.txt", "hello")
        else:
            box.read_file("benign.txt")
        assert flags and flags[-1] & os.O_NOFOLLOW


@pytest.mark.skipif(os.name == "nt", reason="POSIX resource semantics")
def test_posix_bootstrap_preserves_ambient_user_process_limit(tmp_path):
    import resource
    expected = resource.getrlimit(resource.RLIMIT_NPROC)
    script = "import resource; print(resource.getrlimit(resource.RLIMIT_NPROC))"
    proc = subprocess.run([sys.executable, "-I", "-S", "-B", str(ROOT / "orrery/_posix_exec_limits.py"),
                           str(2 << 30), "32", "10", sys.executable, "-I", "-S", "-B", "-c", script],
                          cwd=tmp_path, capture_output=True, text=True, timeout=15, check=True)
    assert proc.stdout.strip() == str(expected)
