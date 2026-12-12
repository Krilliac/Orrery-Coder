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
import resource
import sys


def main() -> None:
    memory_bytes, _active_processes, cpu_seconds = map(int, sys.argv[1:4])
    for name, limit in (("RLIMIT_AS", memory_bytes), ("RLIMIT_CPU", cpu_seconds),
                        ("RLIMIT_FSIZE", 64 << 20)):
        kind = getattr(resource, name, None)
        if kind is not None:
            _, hard = resource.getrlimit(kind)
            value = limit if hard == resource.RLIM_INFINITY else min(limit, hard)
            resource.setrlimit(kind, (value, value))
    argv = sys.argv[4:]
    try:  # no setuid / file-capability binary can raise privileges in anything a sample starts
        import ctypes
        if ctypes.CDLL(None, use_errno=True).prctl(38, 1, 0, 0, 0) != 0:  # PR_SET_NO_NEW_PRIVS
            raise OSError(ctypes.get_errno(), "prctl failed")
    except (OSError, AttributeError) as exc:
        sys.stderr.write(f"orrery-bootstrap: cannot set no_new_privs: {exc}\n")
        sys.exit(126)
    os.execvpe(argv[0], argv, os.environ)


if __name__ == "__main__":
    main()
