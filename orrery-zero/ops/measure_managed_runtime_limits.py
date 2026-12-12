"""Measure how little RLIMIT_AS / RLIMIT_DATA dotnet 8 and pwsh need to start (Linux only; run on a throwaway VM or CI).

Prints one ``RESULT ...`` line per measurement.  Uses the harness's own bootstrap (orrery/_posix_exec_limits.py) and the
harness's GC environment, so the numbers are what ``executors.run_process(managed_runtime=True)`` would see.

  python orrery-zero/ops/measure_managed_runtime_limits.py [--data-gib 2] [--as-gib 16]
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "orrery-zero" / "eval" / "multilang")]
import executors as ex  # noqa: E402

BOOT = ROOT / "orrery" / "_posix_exec_limits.py"
MIB = 1 << 20


def run(argv, as_b, data_b, env, cwd, timeout=180):
    cmd = [sys.executable, "-I", "-S", "-B", str(BOOT), str(as_b), "32", "300"]
    if data_b:
        cmd += ["--data-bytes", str(data_b)]
    try:
        p = subprocess.run(cmd + list(argv), cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout,
                           stdin=subprocess.DEVNULL)
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired:
        return -999, "", "timeout"


def bisect(ok, lo_mib, hi_mib):
    """Smallest MiB in (lo, hi] for which ok(mib) holds, assuming monotonic; None if even hi fails."""
    if not ok(hi_mib):
        return None
    while hi_mib - lo_mib > 64:
        mid = (lo_mib + hi_mib) // 2
        if ok(mid):
            hi_mib = mid
        else:
            lo_mib = mid
    return hi_mib


GC_PROGRAM = r'''
using System; using System.Collections.Generic; using System.Runtime.InteropServices;
class P { static void Main() {
  try { AppContext.SetData("GCHeapHardLimit", (ulong)(8UL << 30)); GC.RefreshMemoryLimit(); Console.WriteLine("refresh ok"); }
  catch (Exception e) { Console.WriteLine("refresh threw " + e.GetType().Name); }
  try { var l = new List<byte[]>(); for (int i = 0; i < 48; i++) { var b = new byte[64 << 20]; Array.Fill(b, (byte)1); l.Add(b); }
        Console.WriteLine("MANAGED_3GIB_ALLOCATED"); } catch (OutOfMemoryException) { Console.WriteLine("MANAGED_OOM"); }
  try { for (int i = 0; i < 48; i++) { IntPtr p = Marshal.AllocHGlobal(64 << 20); for (int o = 0; o < (64 << 20); o += 4096) Marshal.WriteByte(p, o, 1); }
        Console.WriteLine("NATIVE_3GIB_ALLOCATED"); } catch (OutOfMemoryException) { Console.WriteLine("NATIVE_OOM"); }
} }
'''


def build_app(tc, src, work):
    template, err = ex.ensure_cs_template()
    if template is None:
        raise SystemExit(f"no template: {err}")
    shutil.copy2(template / "app.csproj", Path(work, "app.csproj"))
    shutil.copytree(template / "obj", Path(work, "obj"))
    Path(work, "Directory.Build.props").write_text(ex._EMPTY_PROJECT)
    Path(work, "Directory.Build.targets").write_text(ex._EMPTY_PROJECT)
    Path(work, "Program.cs").write_text(src)
    env = ex._dotnet_env(work)
    r = subprocess.run([tc.exe, "build", "app.csproj", "--no-restore", "-c", "Debug", "-nologo", "-v", "q", "-nodeReuse:false",
                        "-p:UseSharedCompilation=false", "-o", os.path.join(work, "out")], cwd=work, env=env,
                       capture_output=True, text=True, timeout=300)
    if r.returncode:
        raise SystemExit("unrestricted build failed: " + r.stdout[-500:] + r.stderr[-500:])
    return env


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-gib", type=int, default=2)
    ap.add_argument("--as-gib", type=int, default=16)
    a = ap.parse_args()
    data_b, as_b = a.data_gib << 30, a.as_gib << 30
    tcs = ex.detect_toolchains()
    cs, ps = tcs["cs"], tcs["ps1"]
    print("RESULT versions", cs.version, "|", ps.version)
    work = tempfile.mkdtemp(prefix="orrery-measure-")
    try:
        hello = Path(work, "hello"); hello.mkdir()
        env_cs = build_app(cs, 'class P { static void Main() { System.Console.WriteLine("ok"); } }\n', str(hello))
        gcw = Path(work, "gc"); gcw.mkdir()
        build_app(cs, GC_PROGRAM, str(gcw))
        env_ps = ex._ps1_env(work)
        run_hello = [cs.exe, str(hello / "out" / "app.dll")]
        run_ps = [ps.exe, "-NoProfile", "-NonInteractive", "-Command", "exit 0"]

        def hello_ok(argv, env):
            return lambda as_mib, data: run(argv, as_mib * MIB, data, env, work)[0] == 0

        for name, argv, env in (("dotnet-run", run_hello, env_cs), ("pwsh", run_ps, env_ps)):
            ok = hello_ok(argv, env)
            print("RESULT", name, "starts with AS=%dGiB DATA=%dGiB:" % (a.as_gib, a.data_gib), ok(as_b // MIB, data_b))
            print("RESULT", name, "starts with AS=%dGiB and NO data limit:" % a.as_gib, ok(as_b // MIB, 0))
            print("RESULT", name, "smallest RLIMIT_AS MiB (DATA=%dGiB):" % a.data_gib,
                  bisect(lambda m: ok(m, data_b), 128, 65536))
            print("RESULT", name, "smallest RLIMIT_DATA MiB (AS=%dGiB):" % a.as_gib,
                  bisect(lambda m: run(argv, as_b, m * MIB, env, work)[0] == 0, 16, 8192))
        # build phase: msbuild + Roslyn under the same limits
        bw = Path(work, "buildprobe"); bw.mkdir()
        build_env = build_app(cs, 'class P { static void Main() {} }\n', str(bw))
        shutil.rmtree(bw / "out", ignore_errors=True)
        build_cmd = [cs.exe, "build", "app.csproj", "--no-restore", "-c", "Debug", "-nologo", "-v", "q", "-nodeReuse:false",
                     "-p:UseSharedCompilation=false", "-o", str(bw / "out")]

        def build_ok(as_mib, data):
            shutil.rmtree(bw / "out", ignore_errors=True); shutil.rmtree(bw / "bin", ignore_errors=True)
            return run(build_cmd, as_mib * MIB, data, build_env, str(bw), 300)[0] == 0

        print("RESULT dotnet-build starts with AS=%dGiB DATA=%dGiB:" % (a.as_gib, a.data_gib), build_ok(as_b // MIB, data_b))
        print("RESULT dotnet-build smallest RLIMIT_AS MiB (DATA=%dGiB):" % a.data_gib,
              bisect(lambda m: build_ok(m, data_b), 128, 65536))
        print("RESULT dotnet-build smallest RLIMIT_DATA MiB (AS=%dGiB):" % a.as_gib,
              bisect(lambda m: build_ok(as_b // MIB, m * MIB), 64, 8192))
        # can GC.RefreshMemoryLimit / AppContext.SetData lift the bound?  (RLIMIT_DATA is kernel-enforced, so it must not)
        for label, d in (("DATA=%dGiB" % a.data_gib, data_b), ("no data limit (control)", 0)):
            rc, out, err = run([cs.exe, str(gcw / "out" / "app.dll")], as_b, d, env_cs, work)
            print("RESULT GC.RefreshMemoryLimit program,", label, "rc=%d" % rc, "stdout=%r" % out.strip().replace("\n", " | "),
                  "stderr_tail=%r" % err.strip()[-160:])
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
