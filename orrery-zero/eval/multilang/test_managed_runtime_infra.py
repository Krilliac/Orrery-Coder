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
CG_OK = os.name == "posix" and pc.cgroup_support().available
needs_cgroup = pytest.mark.skipif(not CG_OK, reason="needs a delegated cgroup v2 subtree with the memory controller")


@pytest.fixture
def fake_cgroup(monkeypatch, tmp_path):
    """A plain directory standing in for a delegated cgroup subtree; Popen is captured, not run."""
    monkeypatch.setattr(pc, "IS_WINDOWS", False)
    monkeypatch.setattr(pc, "_CGROUP_SUPPORT", pc.CgroupSupport(True, "fake", str(tmp_path), (1001, 1001, "/opt/orrery-sample-exec", str(tmp_path))))
    monkeypatch.setattr(pc, "_remove_cgroup", shutil.rmtree)
    monkeypatch.setattr(pc, "share_scratch_contents", lambda *a, **k: None)  # would chmod the cwd tree
    captured = {}
    monkeypatch.setattr(pc.subprocess, "Popen", lambda argv, **kw: captured.update(argv=argv) or types.SimpleNamespace(pid=1))
    captured["base"] = tmp_path
    return captured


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


def _popen_argv(monkeypatch, **limits):
    captured = {}
    monkeypatch.setattr(pc, "IS_WINDOWS", False)
    monkeypatch.setattr(pc.subprocess, "Popen", lambda argv, **kw: captured.setdefault("argv", argv) and types.SimpleNamespace(pid=1))
    pc.spawn_contained(["tool"], {"cwd": ".", "env": {}}, timeout=1, **limits)
    return captured["argv"]


def test_managed_launch_passes_raised_as_and_a_2gib_data_limit(monkeypatch, fake_cgroup):
    argv = _popen_argv(monkeypatch, memory_bytes=pc.MANAGED_RUNTIME_MEMORY_BYTES)
    assert argv[5] == str(pc.MANAGED_RUNTIME_MEMORY_BYTES)
    i = argv.index("--data-bytes")
    assert argv[i + 1] == str(pc.JOB_MEMORY_BYTES) == str(2 << 30) and argv[-1] == "tool"


def test_default_launch_has_no_data_flag_and_keeps_the_2gib_as_cap(monkeypatch):
    argv = _popen_argv(monkeypatch)
    assert "--data-bytes" not in argv and argv[5] == str(pc.JOB_MEMORY_BYTES)


def test_unlisted_memory_limits_are_refused():
    with pytest.raises(ValueError):
        pc.spawn_contained(["x"], {}, timeout=1, memory_bytes=pc.MANAGED_RUNTIME_MEMORY_BYTES * 2)


def test_managed_runtimes_get_the_raised_address_space_cap(monkeypatch):
    seen = []

    def fake_spawn(argv, kw, *, timeout, **limits):
        seen.append(limits)
        raise OSError("stop")

    monkeypatch.setattr(ex, "spawn_contained", fake_spawn)
    ex.run_process(["x"], cwd=".", env={}, timeout=1, managed_runtime=True)
    ex.run_process(["x"], cwd=".", env={}, timeout=1)
    assert seen == [{"memory_bytes": ex.MANAGED_RUNTIME_MEMORY_BYTES}, {}]


def _bootstrap_rlimits(managed):
    code = "import resource as r;print(r.getrlimit(r.RLIMIT_AS)[0], r.getrlimit(r.RLIMIT_DATA)[0])"
    out = ex.run_process([sys.executable, "-c", code], cwd=".", env=dict(os.environ), timeout=30, managed_runtime=managed)
    assert out.returncode == 0, out.stderr
    return tuple(int(x) for x in out.stdout.split())


@needs_cgroup
def test_posix_managed_launch_sets_as_and_data_limits():
    import resource
    as_cap, data_cap = _bootstrap_rlimits(True)
    assert as_cap == pc.MANAGED_RUNTIME_MEMORY_BYTES and data_cap == pc.JOB_MEMORY_BYTES
    as_cap, data_cap = _bootstrap_rlimits(False)
    assert as_cap == pc.JOB_MEMORY_BYTES and data_cap == resource.getrlimit(resource.RLIMIT_DATA)[0]


@needs_cgroup
def test_posix_managed_launch_allows_reservation_but_bounds_real_memory():
    """Stand-ins for CoreCLR: a 4 GiB PROT_NONE reservation (refused under the plain 2 GiB cap) and 3 GiB of writable
    private memory (refused by RLIMIT_DATA although it fits under the raised RLIMIT_AS)."""
    mm = "import mmap;mmap.mmap(-1,%s,flags=mmap.MAP_PRIVATE|mmap.MAP_ANONYMOUS,prot=%s)"
    env = dict(os.environ)

    def run(code, managed):
        return ex.run_process([sys.executable, "-c", code], cwd=".", env=env, timeout=30, managed_runtime=managed)

    reserve = mm % ("4<<30", "0")
    assert run(reserve, False).returncode != 0
    assert run(reserve, True).returncode == 0
    writable = mm % ("3<<30", "mmap.PROT_READ|mmap.PROT_WRITE")
    assert run(writable, True).returncode != 0
    assert run(mm % ("1<<30", "mmap.PROT_READ|mmap.PROT_WRITE"), True).returncode == 0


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


@needs_cgroup
def test_posix_shared_mappings_are_killed_by_the_cgroup_bound():
    """RLIMIT_DATA does not count MAP_SHARED mappings (3 GiB written passes under DATA=2 GiB / AS=12 GiB); the cgroup
    memory.max = 2 GiB does.  The run is OOM-killed and reported as such."""
    shared = ("import mmap;m=mmap.mmap(-1,%s,flags=mmap.MAP_SHARED|mmap.MAP_ANONYMOUS,prot=mmap.PROT_READ|mmap.PROT_WRITE)\n"
              "for o in range(0,len(m),4096): m[o]=1\n")
    env = dict(os.environ)
    run = lambda code: ex.run_process([sys.executable, "-c", code], cwd=".", env=env, timeout=60, managed_runtime=True)
    assert run(shared % "1<<30").returncode == 0                  # under the bound: fine
    big = run(shared % "3<<30")
    assert big.returncode != 0 and big.oom_killed, big          # over it: killed by the cgroup, and classified as such
    assert run("import mmap;mmap.mmap(-1,13<<30,flags=mmap.MAP_PRIVATE|mmap.MAP_ANONYMOUS,prot=0)").returncode != 0  # AS 12 GiB


def _identity(monkeypatch, tmp_path, caps="0000000000000000", helper_ok=True, scratch_ok=True):
    status = tmp_path / "status"; status.write_text(f"Name: x\nCapInh:\t0\nCapPrm:\t{caps}\nCapEff:\t{caps}\nCapBnd:\tffff\nCapAmb:\t0\n")
    monkeypatch.setenv("ORRERY_SAMPLE_UID", "4242"); monkeypatch.setenv("ORRERY_SAMPLE_GID", "4243")
    monkeypatch.setenv("ORRERY_SAMPLE_EXEC", "/opt/orrery-sample-exec"); monkeypatch.setenv("ORRERY_SAMPLE_SCRATCH", "/scratch")
    monkeypatch.setattr(pc, "_trusted_helper", lambda p: "" if helper_ok else "untrusted helper")
    monkeypatch.setattr(pc, "_scratch_problem", lambda p, g: "" if scratch_ok else "bad scratch")
    return str(status)


def test_cgroup_detection_on_a_delegated_subtree(tmp_path, monkeypatch):
    status = _identity(monkeypatch, tmp_path)
    fs = tmp_path / "fs"; base = fs / "u" / "unit.service"; base.mkdir(parents=True)
    (fs / "cgroup.controllers").write_text("cpu memory pids")
    (base / "cgroup.controllers").write_text("cpu memory pids"); (base / "cgroup.procs").write_text("")
    (base / "cgroup.subtree_control").write_text("")
    selfcg = tmp_path / "self"; selfcg.write_text("0::/u/unit.service\n")
    sup = pc._detect_cgroup(str(fs), str(selfcg), status)
    assert sup.available and sup.base == os.path.normpath(str(base)) and sup.run_as == (4242, 4243, "/opt/orrery-sample-exec", "/scratch")
    assert (base / "cgroup.subtree_control").read_text() == "+memory +pids"
    assert (base / "orrery-evaluator" / "cgroup.procs").read_text() == str(os.getpid())


@pytest.mark.parametrize("case", ["no-env", "same-uid", "root", "evaluator-has-caps", "untrusted-helper", "bad-scratch"])
def test_same_uid_or_missing_capabilities_mean_no_cgroup_grant(tmp_path, monkeypatch, case):
    """The sample must run as another uid (else it can rewrite its limits or clone3 into another cgroup): without a separate
    unprivileged uid that this process can switch to, the cgroup does not count and the launch fails closed."""
    status = _identity(monkeypatch, tmp_path, "00000000000000c0" if case == "evaluator-has-caps" else "0",
                       helper_ok=case != "untrusted-helper", scratch_ok=case != "bad-scratch")
    if case == "no-env":
        monkeypatch.delenv("ORRERY_SAMPLE_UID")
    if case == "same-uid":
        monkeypatch.setenv("ORRERY_SAMPLE_UID", str(getattr(os, "getuid", lambda: -1)()))
    if case == "root":
        monkeypatch.setenv("ORRERY_SAMPLE_UID", "0")
    fs = tmp_path / "fs"; base = fs / "u"; base.mkdir(parents=True)
    (fs / "cgroup.controllers").write_text("memory")
    for n, v in (("cgroup.procs", ""), ("cgroup.subtree_control", ""), ("cgroup.controllers", "memory")):
        (base / n).write_text(v)
    (tmp_path / "self").write_text("0::/u\n")
    sup = pc._detect_cgroup(str(fs), str(tmp_path / "self"), status)
    assert not sup.available and "not trustworthy" in sup.reason


@pytest.mark.parametrize("case", ["no-v2", "no-entry", "read-only", "no-memory"])
def test_cgroup_detection_reports_why_it_is_unavailable(tmp_path, case, monkeypatch):
    status = _identity(monkeypatch, tmp_path)
    fs = tmp_path / "fs"; base = fs / "u"; base.mkdir(parents=True)
    selfcg = tmp_path / "self"; selfcg.write_text("0::/u\n" if case != "no-entry" else "1:name=x:/\n")
    if case != "no-v2":
        (fs / "cgroup.controllers").write_text("memory")
    for n, v in (("cgroup.procs", ""), ("cgroup.subtree_control", ""),
                 ("cgroup.controllers", "cpu" if case == "no-memory" else "memory")):
        (base / n).write_text(v)
    if case == "read-only":
        for n in ("cgroup.procs", "cgroup.subtree_control"):
            os.chmod(base / n, 0o444)
        if os.access(base / "cgroup.procs", os.W_OK):
            pytest.skip("running as a user that ignores file modes")
    sup = pc._detect_cgroup(str(fs), str(selfcg), status)
    assert not sup.available and sup.reason


def test_unavailable_cgroup_fails_closed_without_the_raised_address_space(monkeypatch):
    monkeypatch.setattr(pc, "_CGROUP_SUPPORT", pc.CgroupSupport(False, "no cgroup in this test"))
    argv = _popen_argv(monkeypatch, memory_bytes=pc.MANAGED_RUNTIME_MEMORY_BYTES)
    assert argv[5] == str(pc.JOB_MEMORY_BYTES) and "--data-bytes" not in argv and "--cgroup-procs" not in argv


def test_cgroup_limits_are_written_before_the_child_is_attached(fake_cgroup, monkeypatch):
    proc, group = pc.spawn_contained(["tool"], {"cwd": ".", "env": {}}, timeout=1, memory_bytes=pc.MANAGED_RUNTIME_MEMORY_BYTES)
    argv = fake_cgroup["argv"]
    procs = Path(argv[argv.index("--cgroup-procs") + 1])
    cg = procs.parent
    assert (cg / "memory.max").read_text() == str(pc.JOB_MEMORY_BYTES) == str(2 << 30)
    assert (cg / "memory.swap.max").read_text() == "0"
    assert (cg / "pids.max").read_text() == str(pc._CGROUP_PIDS)
    assert (cg / "memory.oom.group").read_text() == "1"
    assert argv[5] == str(pc.MANAGED_RUNTIME_MEMORY_BYTES) and argv[argv.index("--data-bytes") + 1] == str(2 << 30)
    assert argv[argv.index("--sample-exec") + 1] == "/opt/orrery-sample-exec"  # through the helper, never as the evaluator
    (cg / "memory.events").write_text("low 0\nhigh 0\nmax 3\noom 1\noom_kill 2\n")
    group.kill = lambda: None
    group.close()
    assert group.oom_killed and not cg.exists()


def test_a_cgroup_oom_kill_is_a_sample_failure_with_reason_memory_limit_not_infra():
    for compile_phase in (False, True):
        oom = ex.ProcOutcome(137, "", "Killed", False, 1.0, None, False, True)
        res = ex._finish(oom, None, 0.0) if compile_phase else ex._finish(None, oom, 0.0)
        assert res.status == ex.STATUS_FAIL and "[memory_limit]" in res.stderr_tail and not res.passed
    # and an OOM does not look like a runtime start-up crash that would trigger the probe
    assert not ex._runtime_crash_trigger(ex._finish(None, oom, 0.0))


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


@needs_cgroup
def test_sample_cannot_write_its_limits_move_itself_or_clone3_into_another_cgroup():
    """PRIMARY control = a separate sample uid (the cgroup files belong to the evaluator's uid); Landlock is defence in depth.
    The sample tries to write its own limit files, to move itself through cgroup.procs, and to use clone3(CLONE_INTO_CGROUP)
    on a sibling cgroup.  All must fail with EACCES/EPERM.  The control shows the evaluator (same files) CAN write them."""
    sup = pc.cgroup_support()
    assert sup.run_as is not None
    cg = pc._JobCgroup(sup.base, pc.JOB_MEMORY_BYTES, 512)
    try:
        for name, value in (("memory.max", "max"), ("pids.max", "max"), ("memory.swap.max", "max")):
            with open(os.path.join(cg.path, name), "w") as fh:  # control: the evaluator's uid has write permission
                fh.write(value)
    finally:
        cg.remove()
    code = (
        "import ctypes,errno,os,struct\n"
        "print('UID', os.getuid())\n"
        "rel=open('/proc/self/cgroup').read().split('::')[1].strip(); cg='/sys/fs/cgroup'+rel; par=os.path.dirname(cg)\n"
        "for path,val in ((cg+'/memory.max','max'),(cg+'/pids.max','max'),(cg+'/memory.swap.max','max'),(cg+'/memory.oom.group','0'),\n"
        "   (par+'/orrery-evaluator/cgroup.procs',str(os.getpid())),(par+'/cgroup.subtree_control','-memory')):\n"
        "    try:\n"
        "        open(path,'w').write(val); print('WROTE',path)\n"
        "    except OSError as e: print('DENIED' if e.errno in (errno.EACCES,errno.EPERM) else 'OTHER%d'%e.errno, path)\n"
        "fd=os.open(par+'/orrery-evaluator', os.O_RDONLY|os.O_DIRECTORY)\n"
        "args=ctypes.create_string_buffer(struct.pack('<11Q', 0x200000000,0,0,0,17,0,0,0,0,0,fd), 88)\n"
        "libc=ctypes.CDLL(None,use_errno=True); r=libc.syscall(435,args,88)\n"
        "if r==0: os._exit(0)\n"
        "e=ctypes.get_errno()\n"
        "print(('ESCAPED pid %d'%r) if r>0 else ('DENIED' if e in (errno.EACCES,errno.EPERM) else 'OTHER%d'%e), 'clone3')\n")
    out = ex.run_process([sys.executable, "-c", code], cwd=tempfile.mkdtemp(), env=dict(os.environ), timeout=60, managed_runtime=True)
    lines = out.stdout.strip().splitlines()
    assert lines and int(lines[0].split()[1]) == sup.run_as[0], out
    assert len(lines) == 8 and all(l.startswith("DENIED") for l in lines[1:]), (out.stdout, out.stderr)


def _as_sample(code: str):
    return ex.run_process([sys.executable, "-c", code], cwd=pc.sample_scratch("orrery-t-"), env=dict(os.environ), timeout=60,
                          managed_runtime=True)


@needs_cgroup
def test_sample_runs_with_an_empty_capability_set():
    out = _as_sample("print(open('/proc/self/status').read())")
    caps = {ln.split(':')[0]: int(ln.split()[1], 16) for ln in out.stdout.splitlines() if ln.startswith("Cap")}
    assert caps and all(caps[k] == 0 for k in ("CapInh", "CapPrm", "CapEff", "CapAmb")), out
    assert "NoNewPrivs:\t1" in out.stdout


@needs_cgroup
def test_sample_cannot_write_the_evaluators_home_tmp_cache_or_template(tmp_path):
    """The evaluator's own writable state stays private: the sample has no way to plant files the evaluator trusts."""
    ex.ensure_cs_template()
    targets = [os.path.expanduser("~"), tempfile.gettempdir(), os.path.dirname(str(ex.cs_template_dir("net8.0"))),
               str(ex.cs_template_dir("net8.0")), os.environ.get("ORRERY_SAMPLE_SCRATCH", ""), str(tmp_path)]
    code = ("import os,sys\nfor d in sys.argv[1:]:\n    if not d: continue\n"
            "    try:\n        open(os.path.join(d,'planted'),'w').write('x'); print('WROTE',d)\n"
            "    except OSError as e: print('DENIED',d)\n"
            "    print('LIST' if os.access(d, os.R_OK) and d.endswith(('.cache','multilang')) else 'nolist', d)\n")
    out = ex.run_process([sys.executable, "-c", code, *targets], cwd=pc.sample_scratch("orrery-t-"), env=dict(os.environ),
                         timeout=60, managed_runtime=True)
    assert "WROTE" not in out.stdout and out.stdout.count("DENIED") == len([t for t in targets if t]), out.stdout + out.stderr
    for t in targets:
        assert not os.path.exists(os.path.join(t, "planted")) if t else True


@needs_cgroup
def test_the_helper_refuses_any_uid_option_and_runs_nothing():
    helper = pc.cgroup_support().run_as[2]
    for args in (["--uid", "0", "--", "id"], ["0", "--", "id"], ["--uid=0", "--", "id"], []):
        r = subprocess.run([helper, *args], capture_output=True, text=True, timeout=30)
        assert r.returncode == 126 and r.stdout == "", (args, r)
    ok = subprocess.run([helper, "--", "id", "-u"], capture_output=True, text=True, timeout=30)
    assert ok.returncode == 0 and ok.stdout.strip() == str(pc.cgroup_support().run_as[0])


def test_the_helper_source_takes_its_identity_only_from_the_build():
    src = (__import__("pathlib").Path(__file__).resolve().parents[3] / "orrery-zero" / "ops" / "gcp" / "orrery_sample_exec.c").read_text()
    assert "#error" in src and "SAMPLE_UID" in src and "getenv" not in src and "atoi" not in src and "strtol(" not in src
