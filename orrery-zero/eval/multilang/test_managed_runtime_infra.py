"""dotnet / pwsh start-up failures must be harness faults (infra_error), never model failures, and must not occur.

Root cause (qb1210b): the POSIX limits bootstrap capped RLIMIT_AS at 2 GiB; CoreCLR reserves far more virtual memory
at start-up, so every C# restore and every PowerShell script died with ``GC heap initialization failed 0x8007000E`` /
``Out of memory.`` before running a line.
"""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import executors as ex

REPO = Path(__file__).resolve().parents[3]
TC = ex.detect_toolchains()


def _res(status, err):
    return ex.ExecResult(False, status, "", err, 0.1)


@pytest.mark.parametrize("err", [
    "GC heap initialization failed with error 0x8007000E\nFailed to create CoreCLR, HRESULT: 0x8007000E\n",
    "Out of memory.\n",
    "   at Microsoft.PowerShell.UnmanagedPSEntry.Start(System.String[], Int32)\n",
])
@pytest.mark.parametrize("status", [ex.STATUS_FAIL, ex.STATUS_COMPILE_ERROR])
def test_runtime_bootstrap_crash_is_infra_error(err, status):
    out = ex._as_infra_if_runtime_crash(_res(status, err), "dotnet")
    assert out.status == ex.STATUS_INFRA_ERROR and not out.passed
    assert err.strip().splitlines()[0] in out.stderr_tail


@pytest.mark.parametrize("err", [
    "Unhandled exception. System.OutOfMemoryException: Out of memory.\n",
    "Program.cs(3,9): error CS0103: The name 'x' does not exist\n",
    "Unhandled exception. System.Exception: boom\n   at Problem.Main()\n",
    "",
])
def test_real_sample_failures_stay_model_failures(err):
    for status in (ex.STATUS_FAIL, ex.STATUS_COMPILE_ERROR):
        assert ex._as_infra_if_runtime_crash(_res(status, err), "dotnet").status == status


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


def test_managed_runtimes_get_the_raised_address_space_cap(monkeypatch):
    seen = []

    def fake_spawn(argv, kw, *, timeout, **limits):
        seen.append(limits)
        raise OSError("stop")

    monkeypatch.setattr(ex, "spawn_contained", fake_spawn)
    ex.run_process(["x"], cwd=".", env={}, timeout=1, managed_runtime=True)
    ex.run_process(["x"], cwd=".", env={}, timeout=1)
    assert seen == [{"memory_bytes": ex.MANAGED_RUNTIME_MEMORY_BYTES}, {}]


@pytest.mark.skipif(os.name != "posix", reason="RLIMIT_AS is POSIX only")
def test_posix_cap_blocks_a_coreclr_sized_reservation_unless_managed():
    """Stand-in for CoreCLR's start-up: reserve (PROT_NONE) a few GiB of address space."""
    prog = "import mmap;mmap.mmap(-1, 4<<30, flags=mmap.MAP_PRIVATE|mmap.MAP_ANONYMOUS, prot=0)"
    pyargv = [sys.executable, "-c", prog]
    plain = ex.run_process(pyargv, cwd=".", env=dict(os.environ), timeout=30)
    managed = ex.run_process(pyargv, cwd=".", env=dict(os.environ), timeout=30, managed_runtime=True)
    assert plain.returncode != 0
    assert managed.returncode == 0, managed.stderr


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
