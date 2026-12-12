"""dotnet / pwsh start-up failures must be harness faults (infra_error), never model failures, and must not occur.

Root cause (qb1210b): the POSIX limits bootstrap capped RLIMIT_AS at 2 GiB; CoreCLR reserves far more virtual memory
at start-up, so every C# restore and every PowerShell script died with ``GC heap initialization failed 0x8007000E`` /
``Out of memory.`` before running a line.
"""
from __future__ import annotations

import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

import executors as ex
from orrery import process_containment as pc

REPO = Path(__file__).resolve().parents[3]
TC = ex.detect_toolchains()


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


def test_managed_launch_passes_raised_as_and_a_2gib_data_limit(monkeypatch):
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


@pytest.mark.skipif(os.name != "posix", reason="RLIMIT_AS / RLIMIT_DATA are POSIX only")
def test_posix_managed_launch_sets_as_and_data_limits():
    import resource
    as_cap, data_cap = _bootstrap_rlimits(True)
    assert as_cap == pc.MANAGED_RUNTIME_MEMORY_BYTES and data_cap == pc.JOB_MEMORY_BYTES
    as_cap, data_cap = _bootstrap_rlimits(False)
    assert as_cap == pc.JOB_MEMORY_BYTES and data_cap == resource.getrlimit(resource.RLIMIT_DATA)[0]


@pytest.mark.skipif(os.name != "posix", reason="RLIMIT_AS is POSIX only")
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


@pytest.mark.skipif(os.name != "posix", reason="RLIMIT_AS / RLIMIT_DATA are POSIX only")
def test_posix_shared_mappings_are_not_counted_by_rlimit_data():
    """Documents the residual: 3 GiB of MAP_SHARED|MAP_ANONYMOUS memory, written to, is NOT stopped by RLIMIT_DATA (2 GiB);
    only RLIMIT_AS bounds it.  If this test starts failing the bound changed: update the wording in process_containment.py,
    executors.py and ops/README.md."""
    shared = ("import mmap;m=mmap.mmap(-1,%s,flags=mmap.MAP_SHARED|mmap.MAP_ANONYMOUS,prot=mmap.PROT_READ|mmap.PROT_WRITE)\n"
              "for o in range(0,len(m),4096): m[o]=1\n")
    env = dict(os.environ)

    def run(code, managed):
        return ex.run_process([sys.executable, "-c", code], cwd=".", env=env, timeout=60, managed_runtime=managed)

    assert run(shared % "3<<30", True).returncode == 0           # shared 3 GiB passes under DATA=2 GiB / AS=12 GiB
    assert run(shared % "1<<30", False).returncode == 0
    assert run(shared % "3<<30", False).returncode != 0          # the plain 2 GiB RLIMIT_AS does stop it
    assert run(shared % "13<<30", True).returncode != 0          # and the raised 12 GiB RLIMIT_AS stops 13 GiB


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
