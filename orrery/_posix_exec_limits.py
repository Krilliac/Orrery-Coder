"""Trusted stdlib bootstrap used with Python -I -S -B before native exec.

RLIMIT_AS and RLIMIT_CPU apply per process. RLIMIT_NPROC counts every process
and thread owned by the real user, so imposing a small value would make valid
compiles depend on ambient host activity (and privileged users may bypass it).
We preserve the inherited NPROC limit. At the wall deadline the parent signals
the original process group. Descendants that leave that group escape this
cleanup. Per-job namespace isolation belongs to the WSL backend.
"""
from __future__ import annotations

import os
import sys

try:
    import resource
except ImportError:  # Windows: main() is POSIX-only
    resource = None  # type: ignore[assignment]

def main() -> None:
    memory_bytes, _active_processes, cpu_seconds = map(int, sys.argv[1:4])
    argv = sys.argv[4:]
    limits = [("RLIMIT_AS", memory_bytes), ("RLIMIT_CPU", cpu_seconds), ("RLIMIT_FSIZE", 64 << 20)]
    helper = None
    if argv[:1] == ["--cgroup-procs"]:
        # Attach to the job's cgroup (memory.max, memory.swap.max, pids.max already written by the parent) BEFORE exec, so
        # nothing the program starts can exist outside it.  Failing closed: never exec unbounded.
        cgroup_procs = argv[1]
        argv = argv[2:]
        try:
            with open(cgroup_procs, "w") as fh:
                fh.write(str(os.getpid()))
        except OSError as exc:
            sys.stderr.write(f"orrery-bootstrap: cgroup attach failed: {exc}\n")
            sys.exit(126)
    if argv[:1] == ["--sample-exec"]:
        # PRIMARY control: the program runs as a separate unprivileged uid through the per-label, root-owned, file-capability
        # helper (orrery-zero/ops/gcp/orrery_sample_exec.c), the only holder of CAP_SETUID/CAP_SETGID; this evaluator process
        # and everything it starts hold no capability.  That uid has no write permission on any cgroup file, so the program
        # cannot raise its limits, move itself or clone3(CLONE_INTO_CGROUP).  The helper sets no_new_privs itself.
        helper = argv[1]
        argv = argv[2:]
    if argv[:1] == ["--data-bytes"]:
        # Optional RLIMIT_DATA (brk + private writable mappings, kernel-enforced, inherited by children). Used with a
        # raised RLIMIT_AS so a managed runtime's virtual reservation is allowed but its real memory stays bounded.
        limits.append(("RLIMIT_DATA", int(argv[1])))
        argv = argv[2:]
    for name, limit in limits:
        kind = getattr(resource, name, None)
        if kind is not None:
            _, hard = resource.getrlimit(kind)
            value = limit if hard == resource.RLIM_INFINITY else min(limit, hard)
            resource.setrlimit(kind, (value, value))
    if helper is not None:
        argv = [helper, "--"] + argv
    else:
        try:  # every other launch: no way to regain privileges through a setuid/file-capability binary
            import ctypes
            if ctypes.CDLL(None).prctl(38, 1, 0, 0, 0) != 0:  # PR_SET_NO_NEW_PRIVS
                raise OSError("prctl failed")
        except OSError as exc:
            sys.stderr.write(f"orrery-bootstrap: cannot set no_new_privs: {exc}\n")
            sys.exit(126)
    os.execvpe(argv[0], argv, os.environ)


if __name__ == "__main__":
    main()
