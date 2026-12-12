"""dotnet / pwsh start-up failures must be harness faults (infra_error), never model failures, and must not occur.

Root cause (qb1210b): the POSIX limits bootstrap capped RLIMIT_AS at 2 GiB; CoreCLR reserves far more virtual memory
at start-up, so every C# restore and every PowerShell script died with ``GC heap initialization failed 0x8007000E`` /
``Out of memory.`` before running a line.
"""
from __future__ import annotations

import os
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


@pytest.mark.skipif(not TC["cs"].available, reason=f"cs: {TC['cs'].version}")
@pytest.mark.parametrize("src", _CS_MARKER_PROGRAMS)
def test_generated_csharp_printing_markers_stays_fail(src):
    r = ex.run_program("cs", src, allow_unsandboxed_exec=True)
    assert r.status == "fail" and not r.passed, r


@pytest.mark.skipif(not TC["ps1"].available, reason=f"ps1: {TC['ps1'].version}")
@pytest.mark.parametrize("src", _PS_MARKER_PROGRAMS)
def test_generated_powershell_printing_markers_stays_fail(src):
    r = ex.run_program("ps1", src, allow_unsandboxed_exec=True)
    assert r.status == "fail" and not r.passed, r


@pytest.mark.skipif(not TC["ps1"].available, reason="no pwsh")
def test_real_pwsh_probe_succeeds():
    ok, err = ex._probe_ps1(TC["ps1"], 4096)
    assert ok, err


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
    assert set(seen[0]) == {"argv", "cwd", "env", "timeout", "tail"} and seen[0]["argv"] == ["dotnet", "x.dll"]
    assert seen[0]["timeout"] == 7 and seen[0]["cwd"] == os.path.abspath(w)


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
    props = mod.fixed_properties(args, "/scratch/x", 30)
    want = {"User=qb1s", "Group=qb1s", "MemoryMax=2G", "MemorySwapMax=0", "NoNewPrivileges=yes", "PrivateTmp=yes",
            "ProtectSystem=strict", "ProtectHome=yes", "ReadWritePaths=/scratch/x", "CapabilityBoundingSet=",
            "OOMPolicy=kill", "PrivateNetwork=yes", f"LimitAS={pc.MANAGED_RUNTIME_MEMORY_BYTES}", "LimitCPU=120", "LimitFSIZE=64M"}
    got = {p[len("--property="):] for p in props}
    assert want <= got and not any(g.startswith(("NoNewPrivileges=no", "AmbientCapabilities=C")) for g in got)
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
    assert "WROTE" not in out.stdout and "LISTED" not in out.stdout and "READ-SECRET" not in out.stdout, out.stdout + out.stderr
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
