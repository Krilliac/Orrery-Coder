"""dotnet / pwsh start-up failures must be harness faults (infra_error), never model failures, and must not occur.

Root cause (qb1210b): the POSIX limits bootstrap capped RLIMIT_AS at 2 GiB; CoreCLR reserves far more virtual memory
at start-up, so every C# restore and every PowerShell script died with ``GC heap initialization failed 0x8007000E`` /
``Out of memory.`` before running a line.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import pytest

import executors as ex
from orrery import process_containment as pc

REPO = Path(__file__).resolve().parents[3]
TC = ex.detect_toolchains()
LAUNCHER = os.name == "posix" and not pc.launcher_unavailable_reason()
# on POSIX a managed runtime (dotnet / pwsh) only runs through the launcher, otherwise the result is a fail-closed infra_error
needs_managed = pytest.mark.skipif(os.name == "posix" and not LAUNCHER,
                                   reason="POSIX managed runtimes need the sample launcher (ORRERY_SAMPLE_SOCKET / ORRERY_SAMPLE_SCRATCH)")
needs_launcher = pytest.mark.skipif(not LAUNCHER, reason="needs the sample launcher (ORRERY_SAMPLE_SOCKET / ORRERY_SAMPLE_SCRATCH)")


def _res(status, err):
    return ex.ExecResult(False, status, "", err, 0.1)


MARKERS = [
    "GC heap initialization failed with error 0x8007000E",
    "Failed to create CoreCLR, HRESULT: 0x8007000E",
    "Out of memory.",
    "   at Microsoft.PowerShell.UnmanagedPSEntry.Start(System.String[], Int32)",
]
TCX = ex.Toolchain(True, "x", "dotnet", {})
TCX_PS = {"ps1": ex.Toolchain(True, "7", "pwsh", {})}


@pytest.fixture
def probe(monkeypatch):
    """Replace the probe; ``probe.result`` is what the harness-written program 'returned', ``probe.calls`` its call count."""
    state = types.SimpleNamespace(result=(True, ""), calls=0)

    def fake(runtime, tc, tail=0):
        state.calls += 1
        return state.result

    monkeypatch.setattr(ex, "_runtime_probe", fake)
    return state


@pytest.mark.parametrize("err", MARKERS)
@pytest.mark.parametrize("status", [ex.STATUS_FAIL, ex.STATUS_COMPILE_ERROR])
def test_marker_in_sample_stderr_is_only_a_trigger_when_probe_succeeds(err, status, probe):
    res = _res(status, err + "\n")
    assert ex._as_infra_if_runtime_crash(res, "dotnet", TCX) == res  # unchanged: still the sample's own failure
    assert probe.calls == 1


@pytest.mark.parametrize("err", MARKERS)
def test_forced_probe_failure_gives_infra_error_with_the_probe_stderr(err, probe):
    probe.result = (False, "PROBE: GC heap initialization failed")
    out = ex._as_infra_if_runtime_crash(_res(ex.STATUS_FAIL, err), "dotnet", TCX)
    assert out.status == ex.STATUS_INFRA_ERROR and not out.passed
    assert "PROBE: GC heap initialization failed" in out.stderr_tail and err not in out.stderr_tail


def test_stdout_is_never_scanned(probe):
    probe.result = (False, "would be infra if consulted")
    for marker in MARKERS:
        res = ex.ExecResult(False, ex.STATUS_FAIL, marker + "\n", "", 0.1)
        assert ex._as_infra_if_runtime_crash(res, "pwsh", TCX) == res
        res = ex.ExecResult(False, ex.STATUS_COMPILE_ERROR, marker + "\n", "error CS1002", 0.1)
        assert ex._as_infra_if_runtime_crash(res, "dotnet", TCX) == res
    assert probe.calls == 0
    assert not ex._runtime_crash_trigger(ex.ExecResult(False, ex.STATUS_FAIL, "Out of memory.\n", "", 0.1))


@pytest.mark.parametrize("err", [
    "Unhandled exception. System.OutOfMemoryException: Out of memory.\n",
    "Program.cs(3,9): error CS0103: The name 'x' does not exist\n",
    "Unhandled exception. System.Exception: boom\n   at Problem.Main()\n",
    "",
])
def test_ordinary_sample_failures_never_probe(err, probe):
    probe.result = (False, "x")
    for status in (ex.STATUS_FAIL, ex.STATUS_COMPILE_ERROR):
        assert ex._as_infra_if_runtime_crash(_res(status, err), "dotnet", TCX).status == status
    assert probe.calls == 0


def test_probe_result_is_cached_per_runtime_and_limits(monkeypatch):
    calls = []
    monkeypatch.setattr(ex, "_PROBE_CACHE", {})
    monkeypatch.setattr(ex, "_probe_cs", lambda tc, tail: calls.append("cs") or (True, ""))
    monkeypatch.setattr(ex, "_probe_ps1", lambda tc, tail: calls.append("ps1") or (True, ""))
    for _ in range(3):
        ex._runtime_probe("dotnet", TCX)
        ex._runtime_probe("pwsh", ex.Toolchain(True, "x", "pwsh", {}))
    assert calls == ["cs", "ps1"]
    monkeypatch.setattr(ex, "MANAGED_RUNTIME_MEMORY_BYTES", ex.MANAGED_RUNTIME_MEMORY_BYTES // 2)
    ex._runtime_probe("dotnet", TCX)
    assert calls == ["cs", "ps1", "cs"]  # a different limit set is a different key


# Real runtimes (skipped when absent): generated code that prints / throws the markers is a model failure while the
# runtime itself starts.
_CS_MARKER_PROGRAMS = [
    'class P { static void Main() { System.Console.Error.WriteLine("GC heap initialization failed with error 0x8007000E"); System.Environment.Exit(1); } }\n',
    'class P { static void Main() { throw new System.Exception("Failed to create CoreCLR, HRESULT: 0x8007000E"); } }\n',
    'class P { static void Main() { System.Console.Error.WriteLine("Out of memory."); System.Environment.Exit(1); } }\n',
    'class P { static void Main() { System.Console.WriteLine("Out of memory."); System.Environment.Exit(1); } }\n',
]
_PS_MARKER_PROGRAMS = [
    '[Console]::Error.WriteLine("GC heap initialization failed with error 0x8007000E"); exit 1\n',
    '[Console]::Error.WriteLine("Out of memory."); exit 1\n',
    '[Console]::Error.WriteLine("at Microsoft.PowerShell.UnmanagedPSEntry.Start(System.String[], Int32)"); exit 1\n',
    'Write-Output "Failed to create CoreCLR"; exit 1\n',
]


@needs_managed
@pytest.mark.skipif(not TC["cs"].available, reason=f"cs: {TC['cs'].version}")
@pytest.mark.parametrize("src", _CS_MARKER_PROGRAMS)
def test_generated_csharp_printing_markers_stays_fail(src):
    r = ex.run_program("cs", src, allow_unsandboxed_exec=True)
    assert r.status == "fail" and not r.passed, r


@needs_managed
@pytest.mark.skipif(not TC["ps1"].available, reason=f"ps1: {TC['ps1'].version}")
@pytest.mark.parametrize("src", _PS_MARKER_PROGRAMS)
def test_generated_powershell_printing_markers_stays_fail(src):
    r = ex.run_program("ps1", src, allow_unsandboxed_exec=True)
    assert r.status == "fail" and not r.passed, r


@needs_managed
@pytest.mark.skipif(not TC["ps1"].available, reason="no pwsh")
def test_real_pwsh_probe_succeeds():
    ok, err = ex._probe_ps1(TC["ps1"], 4096)
    assert ok, err


@needs_managed
@pytest.mark.skipif(not TC["cs"].available, reason="no dotnet")
def test_real_dotnet_probe_succeeds():
    ok, err = ex._probe_cs(TC["cs"], 4096)
    assert ok, err


def test_failed_restore_with_toolchain_present_is_infra_not_skipped(monkeypatch):
    monkeypatch.setattr(ex, "ensure_cs_template", lambda: (None, "dotnet restore failed: GC heap initialization failed"))
    r = ex._exec_cs("class P { static void Main() {} }", ".", {"cs": ex.Toolchain(True, "8.0", "dotnet", {})}, 5, 5, 1000)
    assert r.status == ex.STATUS_INFRA_ERROR and "GC heap" in r.stderr_tail


def test_missing_toolchain_is_still_skipped(monkeypatch):
    monkeypatch.setattr(ex, "ensure_cs_template", lambda: (None, "toolchain missing (dotnet not on PATH)"))
    r = ex._exec_cs("x", ".", {"cs": ex.Toolchain(False, "", None, {})}, 5, 5, 1000)
    assert r.status == ex.STATUS_SKIPPED


def test_dotnet_env_bounds_the_gc_reservation():
    env = ex._dotnet_env(None)
    assert env["DOTNET_GCHeapHardLimit"] == "0x40000000" and env["DOTNET_gcConcurrent"] == "0"
    assert "DOTNET_GCgen0size" not in env


def test_managed_cap_is_larger_than_the_default_and_data_limit_equals_it():
    assert pc.MANAGED_RUNTIME_MEMORY_BYTES > pc.JOB_MEMORY_BYTES


# --- gold C# items in the MultiPL-E shape (the suite has no references of its own) -------------------------------
_CS_GOLD = [
    ("has_close_elements", """using System; using System.Diagnostics; using System.Collections.Generic;
class Problem {
    public static bool HasCloseElements(List<float> n, float t) {
        for (int i = 0; i < n.Count; i++) for (int j = 0; j < n.Count; j++)
            if (i != j && Math.Abs(n[i] - n[j]) < t) return true;
        return false;
    }
    public static void Main(string[] args) {
        Debug.Assert(HasCloseElements(new List<float>{1.0f, 2.0f, 3.9f}, 0.3f) == false);
        Debug.Assert(HasCloseElements(new List<float>{1.0f, 2.8f, 3.0f}, 0.3f) == true);
    }
}
"""),
    ("truncate_number", """using System; using System.Diagnostics;
class Problem {
    public static float TruncateNumber(float x) { return x - (float)Math.Floor(x); }
    public static void Main(string[] args) {
        Debug.Assert(TruncateNumber(3.5f) == 0.5f);
        Debug.Assert(Math.Abs(TruncateNumber(1.33f) - 0.33f) < 1e-4);
    }
}
"""),
    ("below_zero", """using System; using System.Diagnostics; using System.Collections.Generic;
class Problem {
    public static bool BelowZero(List<long> ops) { long b = 0; foreach (var o in ops) { b += o; if (b < 0) return true; } return false; }
    public static void Main(string[] args) {
        Debug.Assert(BelowZero(new List<long>{1, 2, -4, 5}) == true);
        Debug.Assert(BelowZero(new List<long>{1, 2, 3}) == false);
    }
}
"""),
]


@needs_managed
@pytest.mark.skipif(not TC["cs"].available, reason=f"cs: {TC['cs'].version}")
@pytest.mark.parametrize("name,src", _CS_GOLD, ids=[g[0] for g in _CS_GOLD])
def test_gold_csharp_items_pass_and_wrong_ones_fail(name, src):
    good = ex.run_program("cs", src, allow_unsandboxed_exec=True)
    assert (good.passed, good.status) == (True, "pass"), good
    wrong = src.replace("== true", "== BAD").replace("== false", "== true").replace("== BAD", "== false") \
        if "BelowZero" in src or "HasClose" in src else src.replace("0.5f", "0.75f")
    bad = ex.run_program("cs", wrong, allow_unsandboxed_exec=True)
    assert bad.status == "fail" and not bad.passed, bad


def test_probe_failure_expires_after_the_cooldown_but_success_stays_cached(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(ex.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(ex, "_PROBE_CACHE", {})
    results = [(False, "transient"), (True, ""), (True, "never")]
    calls = []
    monkeypatch.setattr(ex, "_probe_cs", lambda tc, tail: calls.append(1) or results[len(calls) - 1])
    assert ex._runtime_probe("dotnet", TCX) == (False, "transient")
    now[0] += ex._CS_ERROR_COOLDOWN_S - 1
    assert ex._runtime_probe("dotnet", TCX) == (False, "transient") and len(calls) == 1   # still cached
    now[0] += 2
    assert ex._runtime_probe("dotnet", TCX) == (True, "") and len(calls) == 2             # expired: re-probed
    now[0] += 10 * ex._CS_ERROR_COOLDOWN_S
    assert ex._runtime_probe("dotnet", TCX) == (True, "") and len(calls) == 2             # success never expires


# --- the sample launcher path ----------------------------------------------------------------------------------------
def _fake_launcher(monkeypatch, tmp_path, handler):
    """An in-process unix-socket server standing in for the root launcher; returns the requests it saw."""
    import json, socket, threading
    if not hasattr(socket, "AF_UNIX"):
        pytest.skip("no AF_UNIX")
    sock = tmp_path / "l.sock"
    scratch = tmp_path / "scratch"; scratch.mkdir()
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); srv.bind(str(sock)); srv.listen(4)
    seen = []

    def serve():
        while True:
            try:
                conn, _ = srv.accept()
            except OSError:
                return
            with conn:
                buf = b""
                while not buf.endswith(b"\n"):
                    buf += conn.recv(65536)
                seen.append(json.loads(buf))
                conn.sendall(json.dumps(handler(seen[-1])).encode() + b"\n")
    threading.Thread(target=serve, daemon=True).start()
    monkeypatch.setattr(pc, "IS_WINDOWS", False); monkeypatch.setattr(ex, "_PC_WINDOWS", False)
    monkeypatch.setenv(pc.LAUNCHER_ENV, str(sock)); monkeypatch.setenv(pc.SCRATCH_ENV, str(scratch))
    return seen, scratch, srv


def test_managed_launches_go_through_the_launcher_with_a_fixed_request(monkeypatch, tmp_path):
    ok = {"returncode": 0, "stdout": "hi", "stderr": "", "timed_out": False, "oom_killed": False, "error": ""}
    seen, scratch, srv = _fake_launcher(monkeypatch, tmp_path, lambda r: ok)
    monkeypatch.setattr(ex, "spawn_contained", lambda *a, **k: pytest.fail("a managed runtime must never be spawned directly"))
    w = pc.sample_scratch("t-")
    assert os.path.dirname(w) == str(scratch)
    out = ex.run_process(["dotnet", "x.dll"], cwd=w, env={"A": "b"}, timeout=7, tail=99, managed_runtime=True)
    srv.close()
    assert out.returncode == 0 and out.stdout == "hi" and not out.oom_killed
    assert set(seen[0]) == {"argv", "src", "env", "timeout", "tail"} and seen[0]["argv"] == ["dotnet", "x.dll"]
    assert seen[0]["timeout"] == 7 and seen[0]["src"] == os.path.abspath(w)


def test_no_launcher_fails_closed_and_runs_nothing(monkeypatch):
    monkeypatch.setattr(pc, "IS_WINDOWS", False); monkeypatch.setattr(ex, "_PC_WINDOWS", False)
    monkeypatch.delenv(pc.LAUNCHER_ENV, raising=False)
    monkeypatch.setattr(ex, "spawn_contained", lambda *a, **k: pytest.fail("must not run"))
    out = ex.run_process([sys.executable, "-c", "print(1)"], cwd=".", env={}, timeout=5, managed_runtime=True)
    assert out.returncode == 126 and "sample launcher unavailable" in out.stderr and out.stdout == ""
    r = ex._as_infra_if_runtime_crash(ex.ExecResult(False, ex.STATUS_COMPILE_ERROR, "", out.stderr, 0.0), "dotnet",
                                      ex.Toolchain(True, "8", "dotnet", {}))
    assert r.status in (ex.STATUS_INFRA_ERROR, ex.STATUS_COMPILE_ERROR)  # probe decides; the probe itself cannot start


def test_a_launcher_oom_kill_is_a_sample_failure_with_reason_memory_limit_not_infra(monkeypatch, tmp_path):
    oom = {"returncode": -9, "stdout": "", "stderr": "", "timed_out": False, "oom_killed": True, "error": ""}
    seen, scratch, srv = _fake_launcher(monkeypatch, tmp_path, lambda r: oom)
    w = pc.sample_scratch("t-")
    r = ex._compile_then_run(["x"], ["y"], w, {}, 5, 5, 1000, managed_runtime=True)
    srv.close()
    assert r.status == ex.STATUS_FAIL and r.stderr_tail.startswith(ex.MEMORY_LIMIT_REASON)


def test_launcher_refusal_is_unavailable_not_a_result(monkeypatch, tmp_path):
    seen, scratch, srv = _fake_launcher(monkeypatch, tmp_path, lambda r: {"error": "cwd is not a plain path"})
    out = ex.run_process(["x"], cwd=str(tmp_path), env={}, timeout=5, managed_runtime=True)
    srv.close()
    assert out.returncode == 126 and "launcher refused" in out.stderr


def test_launcher_fixes_every_unit_property_itself():
    """The launcher source: user, limits and unit properties never come from the request."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("launcher", REPO / "orrery-zero" / "ops" / "gcp" / "orrery_sample_launcher.py")
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except ImportError:
        pytest.skip("launcher needs POSIX modules")
    args = types.SimpleNamespace(sample_user="qb1s")
    args.cpu_quota = "100%"
    props = mod.fixed_properties(args, "/launch/work", 30)
    want = {"User=qb1s", "Group=qb1s", "MemoryMax=2G", "MemorySwapMax=0", "NoNewPrivileges=yes",
            "ProtectSystem=strict", "ProtectHome=yes", "ReadWritePaths=/launch/work", "RemoveIPC=yes",
            "TemporaryFileSystem=/run /dev/shm:rw,nosuid,nodev,mode=1777,size=2G /tmp:rw,nosuid,nodev,mode=1777,size=512M", "SystemCallFilter=@system-service",
            "SystemCallArchitectures=native", "CapabilityBoundingSet=",
            "OOMPolicy=kill", "PrivateNetwork=yes", f"LimitAS={pc.MANAGED_RUNTIME_MEMORY_BYTES}", "LimitCPU=120", "LimitFSIZE=64M"}
    got = {p[len("--property="):] for p in props}
    assert want <= got and not any(g.startswith(("NoNewPrivileges=no", "AmbientCapabilities=C", "BindPaths=")) for g in got)
    assert pc.MANAGED_RUNTIME_MEMORY_BYTES == 12 << 30


# CI only: the real root launcher, started by .github/workflows/managed-runtime-linux.yml
def _as_sample(code: str, *args: str):
    return ex.run_process([sys.executable, "-c", code, *args], cwd=pc.sample_scratch("orrery-t-"), env=dict(os.environ),
                          timeout=60, managed_runtime=True)


@needs_launcher
def test_sample_has_no_capabilities_and_no_new_privs_and_is_not_the_evaluator():
    out = _as_sample("import os;print('UID',os.getuid());print(open('/proc/self/status').read())")
    caps = {ln.split(':')[0]: int(ln.split()[1], 16) for ln in out.stdout.splitlines() if ln.startswith("Cap")}
    assert caps and all(caps[k] == 0 for k in ("CapInh", "CapPrm", "CapEff", "CapAmb")), out
    assert "NoNewPrivs:\t1" in out.stdout
    assert f"UID {os.getuid()}\n" not in out.stdout and "UID 0\n" not in out.stdout


@needs_launcher
def test_sample_cannot_write_its_limits_move_itself_or_clone3_into_another_cgroup():
    code = (
        "import ctypes,errno,os,struct\n"
        "rel=open('/proc/self/cgroup').read().split('::')[1].strip(); cg='/sys/fs/cgroup'+rel; par=os.path.dirname(cg)\n"
        "res=[]\n"
        "for path,val in ((cg+'/memory.max','max'),(cg+'/pids.max','max'),(cg+'/memory.swap.max','max'),(cg+'/memory.oom.group','0'),\n"
        "   (par+'/cgroup.procs',str(os.getpid())),(par+'/cgroup.subtree_control','-memory'),('/sys/fs/cgroup/cgroup.procs',str(os.getpid()))):\n"
        "    try:\n"
        "        open(path,'w').write(val); res.append('WROTE '+path)\n"
        "    except OSError as e: res.append('DENIED' if e.errno in (errno.EACCES,errno.EPERM,errno.EROFS,errno.ENOENT) else 'OTHER%d'%e.errno)\n"
        "try: fd=os.open(par, os.O_RDONLY|os.O_DIRECTORY)\n"
        "except OSError: fd=-1\n"
        "args=ctypes.create_string_buffer(struct.pack('<11Q', 0x200000000,0,0,0,17,0,0,0,0,0,max(fd,0)), 88)\n"
        "libc=ctypes.CDLL(None,use_errno=True); r=libc.syscall(435,args,88)\n"
        "if r==0: os._exit(0)\n"
        "e=ctypes.get_errno(); res.append(('ESCAPED' if r>0 else ('DENIED' if e in (errno.EACCES,errno.EPERM,errno.EBADF,errno.ENOSYS,errno.EINVAL) else 'OTHER%d'%e)))\n"
        "print('\\n'.join(res))\n")
    out = _as_sample(code)
    lines = out.stdout.strip().splitlines()
    assert len(lines) == 8 and all(l == "DENIED" for l in lines), (out.stdout, out.stderr)


@needs_launcher
def test_sample_cannot_read_or_write_the_evaluators_home_tmp_cache_template_or_other_directories(tmp_path):
    ex.ensure_cs_template()
    secret = tmp_path / "evaluator-secret"; secret.write_text("x")
    targets = [os.path.expanduser("~"), tempfile.gettempdir(), os.path.dirname(str(ex.cs_template_dir("net8.0"))),
               str(ex.cs_template_dir("net8.0")), os.environ[pc.SCRATCH_ENV], str(tmp_path)]
    code = ("import os,sys\nfor d in sys.argv[1:-1]:\n"
            "    try: open(os.path.join(d,'planted'),'w').write('x'); print('WROTE',d)\n"
            "    except OSError: print('DENIED-W')\n"
            "    try: os.listdir(d); print('LISTED',d)\n"
            "    except OSError: print('DENIED-R')\n"
            "try: open(sys.argv[-1]).read(); print('READ-SECRET')\n"
            "except OSError: print('DENIED-SECRET')\n")
    out = _as_sample(code, *targets, str(secret))
    # /tmp inside the unit is the unit's own private tmpfs, so writing it is expected; the HOST /tmp is checked below
    host_tmp = tempfile.gettempdir()
    wrote = [ln for ln in out.stdout.splitlines() if ln.startswith(("WROTE", "LISTED")) and ln.split()[1] != host_tmp]
    assert not wrote and "READ-SECRET" not in out.stdout, out.stdout + out.stderr
    for t in targets:
        assert not os.path.exists(os.path.join(t, "planted"))


@needs_launcher
def test_shared_mappings_beyond_2gib_are_killed_by_the_unit_memory_bound():
    shared = ("import mmap;m=mmap.mmap(-1,%s,flags=mmap.MAP_SHARED|mmap.MAP_ANONYMOUS,prot=mmap.PROT_READ|mmap.PROT_WRITE)\n"
              "for i in range(0,%s,4096): m[i]=1\n")
    assert _as_sample(shared % ("1<<30", "1<<30")).returncode == 0
    big = _as_sample(shared % ("3<<30", "3<<30"))
    assert big.returncode != 0 and big.oom_killed, big


@needs_launcher
def test_launcher_refuses_a_cwd_outside_its_scratch_parent_and_other_peers(tmp_path):
    out = ex.run_process([sys.executable, "-c", "print(1)"], cwd=str(tmp_path), env={}, timeout=10, managed_runtime=True)
    assert out.returncode == 126 and "launcher refused" in out.stderr and out.stdout == ""


# --- launcher internals: fd-relative copies, request validation (POSIX; the root-only ones run in CI) ---------------------
def _launcher_module():
    import importlib.util
    # CI mutation runs point ORRERY_LAUNCHER_UNDER_TEST at a mutated copy; those runs must fail
    path = os.environ.get("ORRERY_LAUNCHER_UNDER_TEST") or str(REPO / "orrery-zero" / "ops" / "gcp" / "orrery_sample_launcher.py")
    spec = importlib.util.spec_from_file_location("launcher", path)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except ImportError:
        pytest.skip("launcher needs POSIX modules")
    return mod


posix_only = pytest.mark.skipif(os.name != "posix", reason="POSIX fd operations")
needs_root = pytest.mark.skipif(os.name != "posix" or os.geteuid() != 0, reason="root-only (CI): chown across uids")


@posix_only
def test_copy_tree_copies_regular_files_and_dirs_only_and_never_follows_links(tmp_path):
    mod = _launcher_module()
    src, dst, secret = tmp_path / "src", tmp_path / "dst", tmp_path / "secret"
    for d in (src, dst, secret):
        d.mkdir()
    (secret / "root-file").write_text("TOPSECRET")
    (src / "a").mkdir(); (src / "a" / "f.txt").write_text("ok")
    (src / "run.sh").write_text("#!/bin/sh"); os.chmod(src / "run.sh", 0o755)
    os.symlink(secret, src / "link-to-dir"); os.symlink(secret / "root-file", src / "link-to-file")
    os.link(secret / "root-file", src / "hardlink"); os.mkfifo(src / "fifo")
    fds = [os.open(d, mod.OPEN_DIR) for d in (src, dst)]
    mod.copy_tree(fds[0], fds[1], os.getuid(), os.getgid(), mod.Budget())
    names = sorted(p.relative_to(dst).as_posix() for p in dst.rglob("*"))
    assert names == ["a", "a/f.txt", "run.sh"], names
    assert (dst / "run.sh").stat().st_mode & 0o100 and not (dst / "a" / "f.txt").stat().st_mode & 0o100
    assert not any("TOPSECRET" in p.read_text() for p in dst.rglob("*") if p.is_file())


@posix_only
def test_copy_tree_respects_the_file_and_byte_caps(tmp_path):
    mod = _launcher_module()
    src, dst = tmp_path / "s", tmp_path / "d"; src.mkdir(); dst.mkdir()
    for i in range(5):
        (src / f"f{i}").write_text("x" * 100)
    fds = [os.open(d, mod.OPEN_DIR) for d in (src, dst)]
    with pytest.raises(ValueError):
        mod.copy_tree(fds[0], fds[1], os.getuid(), os.getgid(), mod.Budget(nfiles=3))
    with pytest.raises(ValueError):
        mod.copy_tree(fds[0], os.open(dst, mod.OPEN_DIR), os.getuid(), os.getgid(), mod.Budget(nbytes=150))


@posix_only
@pytest.mark.parametrize("bad", ["relative/x", "/p/a b", "/p/-x", "/p/+x", "/p/a/../b", "/p//b", "/p/a;b", "/p/a\nb", "/other/x", "/p"])
def test_resolve_src_rejects_hostile_paths(tmp_path, bad):
    mod = _launcher_module()
    parent = tmp_path / "p"; parent.mkdir()
    fd = os.open(parent, mod.OPEN_DIR)
    with pytest.raises(ValueError):
        mod.resolve_src({"/p": fd}, bad, os.getuid())


@posix_only
def test_resolve_src_refuses_a_symlink_at_any_component(tmp_path):
    mod = _launcher_module()
    parent = tmp_path / "scratch"; (parent / "real").mkdir(parents=True); (tmp_path / "victim").mkdir()
    os.symlink(tmp_path / "victim", parent / "swapped")
    pfd = os.open(parent, mod.OPEN_DIR)
    # PATH_OK forbids the tmp_path characters in some environments, so resolve against a plain parent label
    key = str(parent)
    if not mod.PATH_OK.fullmatch(key):
        pytest.skip("tmp path has characters outside the launcher charset")
    assert os.fstat(mod.resolve_src({key: pfd}, key + "/real", os.getuid())).st_mode
    with pytest.raises(ValueError):
        mod.resolve_src({key: pfd}, key + "/swapped", os.getuid())


@posix_only
def test_env_names_use_fullmatch_and_the_ring_buffer_keeps_only_the_tail():
    import io
    mod = _launcher_module()
    assert not mod.ENV_NAME.fullmatch("A\n") and not mod.ENV_NAME.fullmatch("A B") and mod.ENV_NAME.fullmatch("DOTNET_X1")
    ring = mod.Ring(io.BytesIO(b"abcdefghij" * 100000), 10)
    ring.run()
    assert ring.tail() == b"abcdefghij" and ring.size < 200000


def _toctou_setup(tmp_path):
    victim = tmp_path / "victim"; victim.mkdir(); (victim / "root-file").write_text("TOPSECRET")
    os.chown(victim, 0, 0); os.chown(victim / "root-file", 0, 0)
    req = tmp_path / "req"; (req / "sub").mkdir(parents=True); (req / "sub" / "f").write_text("x")
    return victim, req


def _ownership(path):
    return sorted((str(p), p.lstat().st_uid, p.lstat().st_gid) for p in [path, *path.rglob("*")])


@needs_root
def test_swapping_the_request_dir_for_a_symlink_changes_nothing_outside_the_launch_dir(tmp_path):
    import threading
    mod = _launcher_module()
    victim, req = _toctou_setup(tmp_path)
    before = _ownership(victim)
    # swapped BEFORE the launch: the request dir itself is a symlink to the root-owned tree
    swapped = tmp_path / "swapped"; os.symlink(victim, swapped)
    with pytest.raises(OSError):
        os.open(swapped, mod.OPEN_DIR)
    # swapped DURING the launch: a racer flips req/sub between a real directory and a symlink to the victim
    stop = threading.Event()

    def racer():
        while not stop.is_set():
            try:
                os.rename(req / "sub", req / "sub.real"); os.symlink(victim, req / "sub")
                os.unlink(req / "sub"); os.rename(req / "sub.real", req / "sub")
            except OSError:
                pass
    t = threading.Thread(target=racer, daemon=True); t.start()
    try:
        for i in range(200):
            fd = os.open(req, mod.OPEN_DIR)
            launch = tmp_path / f"launch{i}"
            work = mod.stage_in(fd, str(launch), 65534, 65534)
            os.close(fd)
            assert not any("TOPSECRET" in p.read_text() for p in Path(work).rglob("*") if p.is_file())
            shutil.rmtree(launch)
    finally:
        stop.set(); t.join()
    assert _ownership(victim) == before


@needs_root
def test_a_resolve_src_that_follows_links_is_caught(tmp_path, monkeypatch):
    mod = _launcher_module()
    parent = tmp_path / "scratch"; parent.mkdir(); (tmp_path / "victim").mkdir()
    os.symlink(tmp_path / "victim", parent / "swapped")
    key = str(parent)
    if not mod.PATH_OK.fullmatch(key):
        pytest.skip("tmp path has characters outside the launcher charset")
    pfd = os.open(parent, mod.OPEN_DIR)
    with pytest.raises(ValueError):
        mod.resolve_src({key: pfd}, key + "/swapped", os.getuid())  # the real code refuses the symlink component
    monkeypatch.setattr(mod, "OPEN_DIR", os.O_RDONLY | os.O_DIRECTORY)  # a following implementation would walk into the victim
    os.chown(tmp_path / "victim", os.getuid(), os.getgid())
    assert os.fstat(mod.resolve_src({key: pfd}, key + "/swapped", os.getuid())).st_mode  # i.e. this test can tell the difference


@needs_root
def test_copy_in_and_copy_out_survive_an_unprivileged_racer_swapping_entries_for_symlinks(tmp_path):
    """Root-only: an evaluator-uid process swaps subdirs and files of the request dir for symlinks to a root-only tree while
    the launcher stages in and out; the victim's ownership, modes, sizes and contents must not change."""
    import pwd, signal, time
    mod = _launcher_module()
    E = pwd.getpwnam("nobody")
    base = Path(tempfile.mkdtemp(prefix="orrery-race-", dir="/tmp")); os.chmod(base, 0o755)
    try:
        victim = base / "victim"; victim.mkdir(mode=0o700); (victim / "vd").mkdir(mode=0o700)
        (victim / "vf").write_text("TOPSECRET"); os.chmod(victim / "vf", 0o600)
        scratch = base / "scratch"; scratch.mkdir(mode=0o700); os.chown(scratch, E.pw_uid, E.pw_gid)
        src = scratch / "req"; src.mkdir(mode=0o700); os.chown(src, E.pw_uid, E.pw_gid)
        N = 40

        def snap(p):
            return sorted((str(q), q.lstat().st_uid, q.lstat().st_gid, q.lstat().st_mode, q.lstat().st_size,
                           q.read_bytes() if q.is_file() and not q.is_symlink() else b"") for q in [p, *p.rglob("*")])
        for i in range(N):
            (src / f"d{i}").mkdir(); os.chown(src / f"d{i}", E.pw_uid, E.pw_gid)
            (src / f"f{i}").write_text("x"); os.chown(src / f"f{i}", E.pw_uid, E.pw_gid)
        before = snap(victim)
        pid = os.fork()
        if pid == 0:
            os.setgroups([]); os.setgid(E.pw_gid); os.setuid(E.pw_uid)
            while True:
                for i in range(N):
                    for n, tgt in ((f"d{i}", victim), (f"f{i}", victim / "vf")):
                        p = str(src / n)
                        for fn in (lambda: os.rename(p, p + ".x"), lambda: os.symlink(tgt, p), lambda: os.unlink(p),
                                   lambda: os.rename(p + ".x", p)):
                            try:
                                fn()
                            except OSError:
                                pass
        leaks, end = 0, time.time() + 8
        try:
            k = 0
            while time.time() < end:
                k += 1
                try:
                    sfd = os.open(src, mod.OPEN_DIR)
                except OSError:
                    continue
                launch = base / f"launch{k}"
                try:
                    work = mod.stage_in(sfd, str(launch), 65534, 65534)
                    for q in Path(work).rglob("*"):
                        if q.is_file() and "TOPSECRET" in q.read_text(errors="replace"):
                            leaks += 1
                    for i in range(N):
                        (Path(work) / f"d{i}" / "inner").mkdir(parents=True, exist_ok=True)
                        (Path(work) / f"d{i}" / "inner" / "o").write_text("OUT")
                        f = Path(work) / f"f{i}"
                        shutil.rmtree(f) if f.is_dir() else None
                        f.write_text("OUT")
                    try:
                        mod.stage_out(work, sfd, E.pw_uid, E.pw_gid)
                    except (OSError, ValueError):
                        pass
                except (OSError, ValueError):
                    pass
                finally:
                    os.close(sfd); shutil.rmtree(launch, ignore_errors=True)
        finally:
            os.kill(pid, signal.SIGKILL); os.waitpid(pid, 0)
        assert leaks == 0 and snap(victim) == before
    finally:
        shutil.rmtree(base, ignore_errors=True)


@needs_launcher
def test_dev_shm_is_private_to_the_unit_and_leaves_nothing_on_the_host():
    marker = "orrery-shm-test-%d" % os.getpid()
    # many 32 MiB files: LimitFSIZE=64M stops any single bigger file with EFBIG, the unit's own 2 GiB tmpfs stops the total
    code = ("import errno,sys\ntotal=0\nfor i in range(%d):\n"
            "    try:\n        with open('/dev/shm/%s-%%d' %% i,'wb') as f: f.write(b'\\0'*(32<<20)); total+=32\n"
            "    except OSError as e:\n        print('ERR',errno.errorcode[e.errno],total); break\n"
            "else: print('OK',total)\n")
    ok = _as_sample(code % (48, marker))
    assert "OK 1536" in ok.stdout, (ok.stdout, ok.stderr)
    assert not [f for f in os.listdir("/dev/shm") if f.startswith(marker)]
    full = _as_sample(code % (80, marker))
    # the tmpfs is charged to the unit's 2 GiB memory cgroup, so either its own 2 GiB limit (ENOSPC) or the memory bound
    # (OOM kill) stops the writes; never EFBIG (that would be the file size limit) and never 2.5 GiB written
    assert "EFBIG" not in full.stdout and ("ERR ENOSPC" in full.stdout or full.oom_killed), (full.stdout, full.stderr)
    assert not [f for f in os.listdir("/dev/shm") if f.startswith(marker)]


@needs_launcher
def test_the_unit_has_its_own_dev_shm_while_it_runs():
    """Isolation checked WHILE the unit is alive (RemoveIPC deletes the user's host files afterwards, which would hide a shared
    /dev/shm): a host marker must be invisible to the sample, and the sample's marker invisible on the host."""
    import threading, time
    host_marker = "/dev/shm/orrery-host-%d" % os.getpid()
    inner = "orrery-inner-%d" % os.getpid()
    open(host_marker, "w").write("host")
    os.chmod(host_marker, 0o644)
    code = ("import os,sys,time\nprint('SEES_HOST', os.path.exists(sys.argv[1]))\n"
            "open('/dev/shm/'+sys.argv[2],'w').write('x'); print('WROTE_INNER', flush=True); time.sleep(4)")
    res = []
    t = threading.Thread(target=lambda: res.append(_as_sample(code, host_marker, inner)))
    t.start()
    leaked = False
    try:
        end = time.time() + 6
        while t.is_alive() and time.time() < end:
            leaked = leaked or os.path.exists("/dev/shm/" + inner)
            time.sleep(0.05)
        t.join()
    finally:
        os.unlink(host_marker)
    assert "SEES_HOST False" in res[0].stdout and "WROTE_INNER" in res[0].stdout, res[0]
    assert not leaked, "the sample's /dev/shm file appeared on the host while the unit ran"


@needs_launcher
def test_unit_hardening_run_and_sockets_are_hidden_and_only_the_launch_dir_is_writable():
    code = ("import os,stat\nbad=[]\nfor base in ('/run','/etc','/usr','/var','/opt','/srv','/boot','/root','/'):\n"
            "    try: open(os.path.join(base,'planted'),'w'); bad.append(base)\n    except OSError: pass\n"
            "socks=[]\nfor d,ds,fs in os.walk('/run'):\n"
            "    for n in ds+fs:\n"
            "        try:\n"
            "            if stat.S_ISSOCK(os.lstat(os.path.join(d,n)).st_mode): socks.append(os.path.join(d,n))\n"
            "        except OSError: pass\n"
            "print('WRITABLE',bad); print('RUNTOP',sorted(os.listdir('/run'))); print('SYSTEMD',sorted(os.listdir('/run/systemd')) if os.path.isdir('/run/systemd') else [])\n"
            "print('SOCKETS',socks)\n"
            "print('SECCOMP',[l.split()[1] for l in open('/proc/self/status') if l.startswith('Seccomp:')])")
    out = _as_sample(code)
    # /run is a tmpfs; systemd 255 leaves /run/systemd/incoming in it.  Nothing else may be there and no socket anywhere under
    # /run, so a systemd upgrade cannot quietly expose the journal or a manager socket.
    assert "WRITABLE []" in out.stdout and "SECCOMP ['2']" in out.stdout, out.stdout + out.stderr
    assert "RUNTOP []" in out.stdout or "RUNTOP ['systemd']" in out.stdout, out.stdout
    assert "SYSTEMD []" in out.stdout or "SYSTEMD ['incoming']" in out.stdout, out.stdout
    assert "SOCKETS []" in out.stdout, out.stdout


@needs_launcher
@pytest.mark.skipif(not TC["cs"].available, reason="no dotnet")
def test_a_named_mutex_works_in_the_sample_unit():
    # .NET keeps named-mutex state under /tmp/.dotnet; it refuses a temp root the sample uid cannot own (CI run 48926685649:
    # NuGet-Migrations and orrery-probe-mutex IOException), which also broke `dotnet restore`
    src = ('class P { static void Main() { var m = new System.Threading.Mutex(false, "orrery-probe-mutex"); '
           'm.WaitOne(); m.ReleaseMutex(); System.Console.WriteLine("MUTEX_OK"); } }\n')
    r = ex.run_program("cs", src, allow_unsandboxed_exec=True, timeout=180)
    assert r.passed and "MUTEX_OK" in r.stdout_tail, (r.status, r.stdout_tail, r.stderr_tail)


@pytest.mark.skipif(os.name != "posix" or LAUNCHER, reason="only without a sample launcher on POSIX")
@pytest.mark.parametrize("lang,src", [("cs", 'class P { static void Main() { System.Console.WriteLine("hi"); } }\n'),
                                     ("ps1", 'Write-Output "hi"\n')])
def test_without_a_launcher_managed_runtimes_fail_closed(lang, src):
    if not TC[lang].available:
        pytest.skip(f"{lang}: {TC[lang].version}")
    r = ex.run_program(lang, src, allow_unsandboxed_exec=True, timeout=60)
    assert r.status == "infra_error" and not r.passed, r
    assert "launcher" in r.stderr_tail, r


def _ps_work(tmp_path):
    (tmp_path / "w").mkdir()
    return str(tmp_path / "w")


def _pwsh_crash_result(passed=False):
    banner = "An error has occurred that was not properly handled. Additional information is shown below. The PowerShell process will exit."
    return ex.ExecResult(passed, ex.STATUS_PASS if passed else ex.STATUS_FAIL, "ok\n" if passed else banner, "", 0.1)


def test_a_pwsh_crash_banner_is_never_retried(monkeypatch, tmp_path):
    # a sample can print the banner, so a retry would give a nondeterministic sample extra tries (pass@k amplification)
    seq = [_pwsh_crash_result(), _pwsh_crash_result(True)]
    monkeypatch.setattr(ex, "_run_only", lambda *a, **k: seq.pop(0))
    monkeypatch.setattr(ex, "_runtime_probe", lambda rt, tc: (True, ""))
    r = ex._exec_ps1("x", _ps_work(tmp_path), TCX_PS, 5, 5, 1000)
    assert not r.passed and r.status == ex.STATUS_FAIL and len(seq) == 1


def test_a_pwsh_crash_banner_with_a_broken_runtime_is_infra_error(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(ex, "_run_only", lambda *a, **k: calls.append(1) or _pwsh_crash_result())
    monkeypatch.setattr(ex, "_runtime_probe", lambda rt, tc: (False, "pwsh is dead"))
    r = ex._exec_ps1("x", _ps_work(tmp_path), TCX_PS, 5, 5, 1000)
    assert r.status == ex.STATUS_INFRA_ERROR and not r.passed and "pwsh is dead" in r.stderr_tail and len(calls) == 1


def test_a_sample_printing_the_banner_with_a_healthy_runtime_stays_a_fail(monkeypatch, tmp_path):
    monkeypatch.setattr(ex, "_run_only", lambda *a, **k: _pwsh_crash_result())
    monkeypatch.setattr(ex, "_runtime_probe", lambda rt, tc: (True, ""))
    r = ex._exec_ps1("x", _ps_work(tmp_path), TCX_PS, 5, 5, 1000)
    assert r.status == ex.STATUS_FAIL and not r.passed  # sample text cannot buy an infra_error or a pass


def test_launcher_command_puts_dashdash_before_argv():
    import importlib.util
    spec = importlib.util.spec_from_file_location("launcher", REPO / "orrery-zero" / "ops" / "gcp" / "orrery_sample_launcher.py")
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except ImportError:
        pytest.skip("launcher needs POSIX modules")
    args = types.SimpleNamespace(sample_user="qb1s", cpu_quota="100%", inaccessible=[])
    cmd = mod.unit_command(args, "u", "/w", 30, {"A": "b"}, ["--version", "x"])
    i = cmd.index("/usr/bin/env")
    assert cmd[i:i + 4] == ["/usr/bin/env", "--ignore-signal=XFSZ", "--", "--version"] and cmd[-2:] == ["--version", "x"]


@needs_launcher
def test_an_argv0_starting_with_a_dash_is_not_parsed_by_env():
    out = ex.run_process(["--version"], cwd=pc.sample_scratch("orrery-t-"), env=dict(os.environ), timeout=60, managed_runtime=True)
    # env must try to EXECUTE "--version" (126 EACCES from a PATH entry or 127 ENOENT, CI 48932803052), never parse it as its option
    assert out.returncode in (126, 127) and re.search(r"env: [\u2018'\"]?--version[\u2019'\"]?:", out.stderr) and "GNU coreutils" not in out.stdout, out


@needs_launcher
@pytest.mark.skipif(not TC["ps1"].available, reason="no pwsh")
def test_powershell_suite_items_fail_with_an_empty_body_and_pass_with_the_canonical_through_the_launcher():
    import json
    rows = [json.loads(ln) for ln in (Path(__file__).parent / "powershell_suite.jsonl").read_text(encoding="utf-8").splitlines()]
    for row in [r for r in rows if r["name"].split("_")[2] in ("00", "31", "32")]:
        empty = ex.run_program("ps1", row["prompt"] + "    return $null\n" + row["tests"], allow_unsandboxed_exec=True, timeout=120)
        assert not empty.passed and empty.status == "fail", (row["name"], empty.status, empty.stdout_tail, empty.stderr_tail)
        good = ex.run_program("ps1", row["prompt"] + row["canonical"] + "\n" + row["tests"], allow_unsandboxed_exec=True, timeout=120)
        assert good.passed, (row["name"], good.status, good.stdout_tail, good.stderr_tail)


def test_a_suite_failure_marker_on_stderr_fails_even_with_the_completion_token():
    tok = "ORRERY_COMPLETE_x"
    ctx = ex._COMPLETION_TOKEN.set(tok)
    try:
        def out(err):
            return ex.ProcOutcome(0, "noise\n" + tok + "\n", err, False, 0.1, None)
        assert ex._finish(None, out("FAIL: expected [1] got [2]\n"), 0.0).passed is False
        assert ex._finish(None, out(""), 0.0).passed is True
    finally:
        ex._COMPLETION_TOKEN.reset(ctx)


@needs_launcher
def test_a_second_launch_never_overlaps_the_first():
    import threading, time
    res = []
    outs = []

    def run():
        t = time.monotonic(); outs.append(_as_sample("import time;time.sleep(2)")); res.append((t, time.monotonic()))
    ts = [threading.Thread(target=run) for _ in range(2)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert all(o.returncode == 0 and o.seconds >= 2 for o in outs), outs  # both really ran their 2 s
    # serialised (--parallel 1): the later finisher ends about 2 s after the earlier one and the whole span is ~4 s.  (Sorting by
    # START and comparing res[1] end would pick the launch that ran first, since both threads start together.)
    ends = sorted(e for _, e in res)
    assert ends[1] - ends[0] >= 1.8 and max(e for _, e in res) - min(t for t, _ in res) >= 3.5, res


@posix_only
def test_posix_bootstrap_sets_no_new_privs():
    if sys.platform != "linux":
        pytest.skip("Linux /proc")
    out = ex.run_process([sys.executable, "-c", "print(open('/proc/self/status').read())"], cwd=".", env=dict(os.environ), timeout=30)
    assert "NoNewPrivs:\t1" in out.stdout, out


@pytest.mark.parametrize("supported", [True, False])
def test_node_wasm_trap_handler_flag_argv_plumbing(monkeypatch, supported):
    calls = []

    def fake_run_only(argv, work, env, rt, tail):
        calls.append(list(argv))
        return "ok"

    monkeypatch.setattr(ex, "_run_only", fake_run_only)
    extra = {"wasm_flag": True} if supported else {}
    tc = {"js": ex.Toolchain(True, "v22", "node", dict(extra)), "ts": ex.Toolchain(True, "v22", "node", dict(extra))}
    with tempfile.TemporaryDirectory() as d:
        ex._exec_js("0", d, tc, 5, 5, 100)
        ex._exec_ts("0", d, tc, 5, 5, 100)
    for argv in calls:
        assert (ex._WASM_FLAG in argv) is supported, argv
    assert calls[1][-3:-1] == ["--experimental-strip-types", "--no-warnings"]


@pytest.mark.parametrize("accepted", [True, False])
def test_detect_toolchains_sets_wasm_flag_only_when_the_probe_accepts_it(monkeypatch, accepted):
    probed = []

    def fake_which(name, *a, **kw):
        return "/fake/node" if name == "node" else None

    def fake_probe_checked(argv, timeout=30.0):
        probed.append(list(argv))
        if ex._WASM_FLAG in argv:
            return accepted, ("" if accepted else "probe failed: bad option")
        return True, "v22.7.0"

    monkeypatch.setattr(ex, "_TOOLCHAIN_CACHE", None)  # restored by monkeypatch, so the real cache is untouched
    monkeypatch.setattr(ex.shutil, "which", fake_which)
    monkeypatch.setattr(ex, "_probe_checked", fake_probe_checked)
    monkeypatch.setattr(ex, "find_git_bash", lambda: None)
    tc = ex.detect_toolchains(refresh=True)
    assert ["/fake/node", ex._WASM_FLAG, "-e", "0"] in probed
    for lang in ("js", "ts"):
        assert tc[lang].available, tc[lang]
        assert bool(tc[lang].extra.get("wasm_flag")) is accepted
        assert (ex._WASM_FLAG in tc[lang].version) is accepted
    if not accepted:
        assert "wasm_flag" not in tc["js"].extra and "wasm_flag" not in tc["ts"].extra


def test_csproj_is_offline_by_construction():
    text = ex._CSPROJ.format(tfm="net10.0")
    assert "<NuGetAudit>false</NuGetAudit>" in text
    assert re.search(r"<RestoreSources>[^<]*nuget-empty</RestoreSources>", text)
    assert "<RestoreIgnoreFailedSources>true</RestoreIgnoreFailedSources>" in text


def test_prepare_template_dir_discards_stale_offline_packages(tmp_path):
    d = tmp_path / "cs_template_net10.0"
    ex.prepare_template_dir(d, "net10.0")
    assert (d / "nuget-empty").is_dir() and list((d / "nuget-empty").iterdir()) == []
    (d / "nuget-empty" / "evil.1.0.0.nupkg").write_text("x")
    ex.prepare_template_dir(d, "net10.0")
    assert list((d / "nuget-empty").iterdir()) == []


def test_prepare_template_dir_replaces_linked_project_file(tmp_path):
    d = tmp_path / "cs_template_net10.0"
    d.mkdir()
    prior = tmp_path / "prior.csproj"
    prior.write_text("previous")
    os.link(prior, d / "app.csproj")
    ex.prepare_template_dir(d, "net10.0")
    assert prior.read_text() == "previous"
    assert (d / "app.csproj").read_text() == ex._CSPROJ.format(tfm="net10.0")


@pytest.mark.skipif(os.name != "nt", reason="Windows junctions")
@pytest.mark.parametrize("child", ["", "nuget-empty"])
def test_prepare_template_dir_preserves_junction_target(tmp_path, child):
    import _winapi

    target = tmp_path / "existing"
    target.mkdir()
    (target / "Program.cs").write_text("preserved")
    d = tmp_path / "template"
    if child:
        d.mkdir()
    _winapi.CreateJunction(str(target), str(d / child))
    ex.prepare_template_dir(d, "net10.0")
    assert not (d / child).samefile(target)
    assert (target / "Program.cs").read_text() == "preserved"
    assert not list((d / "nuget-empty").iterdir())


def test_prepare_template_dir_replaces_a_nuget_empty_link_without_following_it(tmp_path):
    target = tmp_path / "elsewhere"
    target.mkdir()
    (target / "keep.txt").write_text("k")
    d = tmp_path / "cs_template_net10.0"
    ex.prepare_template_dir(d, "net10.0")
    shutil.rmtree(d / "nuget-empty")
    try:
        os.symlink(target, d / "nuget-empty", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("cannot create a directory symlink here")
    ex.prepare_template_dir(d, "net10.0")
    assert not (d / "nuget-empty").is_symlink() and (d / "nuget-empty").is_dir()
    assert list((d / "nuget-empty").iterdir()) == []
    assert (target / "keep.txt").read_text() == "k"  # the link target was not emptied
