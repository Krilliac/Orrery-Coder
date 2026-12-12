"""Measure the smallest cgroup memory.max that dotnet 8 and pwsh start and build under (Linux, delegated cgroup v2).

Goes through the harness's own path (executors.run_process(managed_runtime=True): bootstrap, RLIMIT_AS / RLIMIT_DATA, cgroup,
GC environment); only the cgroup's memory.max is varied.  Prints ``RESULT`` lines.  Run inside a delegated unit, e.g.
  sudo systemd-run --uid=$(id -u) --gid=$(id -g) -p Delegate=yes --pipe --wait --collect -- python <this file>
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "orrery-zero" / "eval" / "multilang")]
import executors as ex  # noqa: E402
from orrery import process_containment as pc  # noqa: E402

MIB = 1 << 20


def bisect(ok, lo, hi):
    if not ok(hi):
        return None
    while hi - lo > 32:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if ok(mid) else (mid, hi)
    return hi


def build_app(tc, work):
    template, err = ex.ensure_cs_template()
    if template is None:
        raise SystemExit(f"no template: {err}")
    shutil.copy2(template / "app.csproj", Path(work, "app.csproj"))
    shutil.copytree(template / "obj", Path(work, "obj"))
    Path(work, "Directory.Build.props").write_text(ex._EMPTY_PROJECT)
    Path(work, "Directory.Build.targets").write_text(ex._EMPTY_PROJECT)
    Path(work, "Program.cs").write_text(ex._PROBE_HELLO_CS)
    return ex._dotnet_env(work)


def main() -> None:
    sup = pc.cgroup_support()
    print("RESULT cgroup support:", sup.available, sup.reason)
    if not sup.available:
        raise SystemExit("no delegated cgroup: run inside `systemd-run -p Delegate=yes`")
    tcs = ex.detect_toolchains(); cs, ps = tcs["cs"], tcs["ps1"]
    print("RESULT versions", cs.version, "|", ps.version)
    work = tempfile.mkdtemp(prefix="orrery-measure-")
    try:
        env_cs = build_app(cs, work)
        build_cmd = [cs.exe, "build", "app.csproj", "--no-restore", "-c", "Debug", "-nologo", "-v", "q", "-nodeReuse:false",
                     "-p:UseSharedCompilation=false", "-o", os.path.join(work, "out")]
        r = subprocess.run(build_cmd, cwd=work, env=env_cs, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-300:] + r.stderr[-300:]
        env_ps = ex._ps1_env(work)

        counter = [0]

        def at(mib, argv, env, cleanup=False, pids=512):
            pc._CGROUP_MEMORY_BYTES = mib * MIB
            pc._CGROUP_PIDS = pids
            if cleanup:  # a changed Program.cs forces a real Roslyn compile (an up-to-date build would skip it)
                counter[0] += 1
                Path(work, "Program.cs").write_text(ex._PROBE_HELLO_CS + f"// {counter[0]}\n")
                shutil.rmtree(os.path.join(work, "out"), ignore_errors=True); shutil.rmtree(os.path.join(work, "bin"), ignore_errors=True)
            o = ex.run_process(argv, cwd=work, env=env, timeout=300, managed_runtime=True)
            return o.returncode == 0 and not o.launch_error
        cases = (("dotnet-run", [cs.exe, os.path.join(work, "out", "app.dll")], env_cs, False),
                 ("pwsh", [ps.exe, "-NoProfile", "-NonInteractive", "-Command", "exit 0"], env_ps, False),
                 ("dotnet-build", build_cmd, env_cs, True))
        for name, argv, env, cl in cases:
            print("RESULT", name, "works at memory.max=2048MiB pids.max=512:", at(2048, argv, env, cl))
            print("RESULT", name, "smallest memory.max MiB:", bisect(lambda m: at(m, argv, env, cl), 64, 8192))
            print("RESULT", name, "smallest pids.max (tasks, threads included) at 2048MiB:",
                  bisect(lambda n: at(2048, argv, env, cl, n), 8, 1024))
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
