"""Measure what dotnet 8 and pwsh actually use under the sample launcher's fixed bound (MemoryMax 2 GiB, TasksMax 512).

Goes through the harness's own path (executors.run_process(managed_runtime=True) -> launcher -> root-owned unit).  The limits
are fixed by the launcher, so this reports whether each case works under them and the unit's peak memory (systemd MemoryPeak,
cgroup memory.peak, shared memory and page cache included).  Prints ``RESULT`` lines.
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "orrery-zero" / "eval" / "multilang")]
import executors as ex  # noqa: E402
from orrery import process_containment as pc  # noqa: E402

MIB = 1 << 20


def main() -> None:
    why = pc.launcher_unavailable_reason()
    print("RESULT launcher:", "available" if not why else why)
    if why:
        raise SystemExit(1)
    tcs = ex.detect_toolchains(); cs, ps = tcs["cs"], tcs["ps1"]
    print("RESULT versions", cs.version, "|", ps.version)
    template, err = ex.ensure_cs_template()
    if template is None:
        raise SystemExit(f"no template: {err}")
    work = pc.sample_scratch("orrery-measure-")
    bad = 0
    try:
        shutil.copy2(template / "app.csproj", Path(work, "app.csproj"))
        shutil.copytree(template / "obj", Path(work, "obj"))
        Path(work, "Directory.Build.props").write_text(ex._EMPTY_PROJECT)
        Path(work, "Directory.Build.targets").write_text(ex._EMPTY_PROJECT)
        env_cs, env_ps = ex._dotnet_env(work), ex._ps1_env(work)
        build = [cs.exe, "build", "app.csproj", "--no-restore", "-c", "Debug", "-nologo", "-v", "q", "-nodeReuse:false",
                 "-p:UseSharedCompilation=false", "-o", os.path.join(work, "out")]
        Path(work, "Program.cs").write_text(ex._PROBE_HELLO_CS + "// measure\n")
        cases = (("dotnet-build", build, env_cs), ("dotnet-run", [cs.exe, os.path.join(work, "out", "app.dll")], env_cs),
                 ("pwsh", [ps.exe, "-NoProfile", "-NonInteractive", "-Command", "exit 0"], env_ps))
        for name, argv, env in cases:
            reply = pc.launcher_run(argv, work, env, 300, 4000)
            ok = reply["returncode"] == 0
            peak = reply.get("memory_peak")
            print("RESULT", name, "works under MemoryMax=2048MiB TasksMax=512:", ok, "| peak MiB:",
                  None if peak is None else peak // MIB)
            if not ok:
                bad = 1
                print("RESULT", name, "stderr:", reply["stderr"][-300:])
    finally:
        shutil.rmtree(work, ignore_errors=True)
    sys.exit(bad)


if __name__ == "__main__":
    main()
