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
except ImportError:  # Windows: only the Landlock helpers are imported there (for tests); main() is POSIX-only
    resource = None  # type: ignore[assignment]

# --- Landlock: keep the sample from writing its own cgroup limits -----------------------------------------------------
# The job cgroup lives in a subtree delegated to the evaluator's uid, which is also the sample's uid, so file permissions
# alone would let the sample raise its own memory.max / pids.max or move itself out.  Landlock (unprivileged, irrevocable,
# inherited by every child, needs no capability and no setuid helper) is applied just before exec and denies every
# write-type filesystem access beneath /sys, where cgroupfs is mounted.  It is allow-list based, so write access is granted
# on each top-level directory of / except sys (and cgroup2 mounted anywhere else is refused).  Failing closed: any error
# here ends the launch with exit 126 and the program never runs.
_SYS_landlock_create_ruleset, _SYS_landlock_add_rule, _SYS_landlock_restrict_self = 444, 445, 446
_LANDLOCK_CREATE_RULESET_VERSION = 1 << 0
_LANDLOCK_RULE_PATH_BENEATH = 1
# ABI 1 write-type rights: WRITE_FILE, REMOVE_DIR, REMOVE_FILE, MAKE_CHAR, MAKE_DIR, MAKE_REG, MAKE_SOCK, MAKE_FIFO,
# MAKE_BLOCK, MAKE_SYM; ABI 2 adds REFER (1<<13), ABI 3 adds TRUNCATE (1<<14).
_LL_WRITE_V1 = (1 << 1) | sum(1 << b for b in range(4, 13))


def drop_to_sample_user(uid: int, gid: int) -> None:
    """setgroups/setresgid/setresuid to the sample identity, then remove every capability and set no_new_privs.  Verifies
    the result (uids, CapEff/CapPrm/CapAmb all zero) and raises if anything is left."""
    import ctypes
    import struct
    if uid == 0 or gid == 0:
        raise OSError("refusing to run a sample as root")
    libc = ctypes.CDLL(None, use_errno=True)
    os.setgroups([])
    os.setresgid(gid, gid, gid)
    os.setresuid(uid, uid, uid)
    os.umask(0o002)  # group-writable results: the evaluator (same group) must be able to delete them
    drop_capabilities(no_new_privs=True)
    if (os.getresuid(), os.getresgid()) != ((uid, uid, uid), (gid, gid, gid)):
        raise OSError("uid/gid switch incomplete")


def drop_capabilities(no_new_privs: bool) -> None:
    """Clear ambient, inheritable, permitted and effective capabilities (the bounding set cannot be shrunk without CAP_SETPCAP; with the other sets empty and no_new_privs it cannot be used to gain anything) (the evaluator's unit grants CAP_SETUID /
    CAP_SETGID; nothing a sample runs may keep them) and verify through /proc/self/status."""
    import ctypes
    import struct
    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl(47, 4, 0, 0, 0)  # PR_CAP_AMBIENT, PR_CAP_AMBIENT_CLEAR_ALL
    for cap in range(0, 64):
        if libc.prctl(24, cap, 0, 0, 0) != 0 and ctypes.get_errno() == 22:  # PR_CAPBSET_DROP; EINVAL = past the last cap
            break
    hdr = ctypes.create_string_buffer(struct.pack("<Ii", 0x20080522, 0))  # _LINUX_CAPABILITY_VERSION_3, this process
    data = ctypes.create_string_buffer(24)  # two zeroed cap_user_data_t
    nr = {"x86_64": 126, "aarch64": 91}.get(os.uname().machine)  # __NR_capset
    if nr is None or libc.syscall(nr, hdr, data) != 0:  # capset
        raise OSError(ctypes.get_errno(), "capset failed")
    if no_new_privs and libc.prctl(38, 1, 0, 0, 0) != 0:
        raise OSError("PR_SET_NO_NEW_PRIVS failed")
    for line in open("/proc/self/status"):
        if line.split(":")[0] in ("CapInh", "CapPrm", "CapEff", "CapAmb") and int(line.split()[1], 16) != 0:
            raise OSError("capabilities remain: " + line.strip())


def landlock_abi() -> int:
    """Landlock ABI version of this kernel (0 = unavailable)."""
    try:
        import ctypes
        libc = ctypes.CDLL(None, use_errno=True)
        v = libc.syscall(_SYS_landlock_create_ruleset, None, ctypes.c_size_t(0), ctypes.c_uint32(_LANDLOCK_CREATE_RULESET_VERSION))
        return int(v) if v > 0 else 0
    except (OSError, AttributeError):
        return 0


def _cgroup2_mounts_outside_sys() -> list:
    bad = []
    with open("/proc/self/mountinfo") as fh:
        for line in fh:
            left, _, right = line.partition(" - ")
            if right.split(" ", 1)[0] == "cgroup2":
                mp = left.split(" ")[4]
                if mp != "/sys" and not mp.startswith("/sys/"):
                    bad.append(mp)
    return bad


def apply_landlock_deny_sys_writes() -> None:
    import ctypes
    import struct
    abi = landlock_abi()
    if abi < 1:
        raise OSError("Landlock is not available on this kernel")
    handled = _LL_WRITE_V1 | ((1 << 13) if abi >= 2 else 0) | ((1 << 14) if abi >= 3 else 0)
    bad = _cgroup2_mounts_outside_sys()
    if bad:
        raise OSError(f"cgroup2 is mounted outside /sys: {bad}")
    libc = ctypes.CDLL(None, use_errno=True)

    def call(*args):
        r = libc.syscall(*args)
        if r < 0:
            e = ctypes.get_errno()
            raise OSError(e, os.strerror(e))
        return r
    attr = ctypes.create_string_buffer(struct.pack("<Q", handled))
    rfd = call(_SYS_landlock_create_ruleset, attr, ctypes.c_size_t(8), ctypes.c_uint32(0))
    try:
        granted = 0
        for name in sorted(os.listdir("/")):
            path = "/" + name
            if name == "sys" or os.path.realpath(path).startswith("/sys") or not os.path.isdir(path):  # dir-only rights
                continue
            try:
                fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
            except OSError:
                continue
            try:
                rule = ctypes.create_string_buffer(struct.pack("<Qi", handled, fd))
                call(_SYS_landlock_add_rule, ctypes.c_int(rfd), ctypes.c_int(_LANDLOCK_RULE_PATH_BENEATH), rule, ctypes.c_uint32(0))
                granted += 1
            finally:
                os.close(fd)
        if not granted:
            raise OSError("no writable top-level directory could be granted")
        if libc.prctl(38, 1, 0, 0, 0) != 0:  # PR_SET_NO_NEW_PRIVS
            raise OSError("PR_SET_NO_NEW_PRIVS failed")
        call(_SYS_landlock_restrict_self, ctypes.c_int(rfd), ctypes.c_uint32(0))
    finally:
        os.close(rfd)


def main() -> None:
    memory_bytes, _active_processes, cpu_seconds = map(int, sys.argv[1:4])
    argv = sys.argv[4:]
    cgroup_procs = None
    landlock = False
    limits = [("RLIMIT_AS", memory_bytes), ("RLIMIT_CPU", cpu_seconds), ("RLIMIT_FSIZE", 64 << 20)]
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
        landlock = True
    run_as = None
    if argv[:1] == ["--run-as"]:
        # PRIMARY control: run the program as a separate unprivileged uid that has no write permission anywhere in the
        # delegated cgroup subtree (those files belong to the evaluator's uid).  Requires CAP_SETUID/CAP_SETGID, which
        # exist only in this bootstrap and are dropped (capset, ambient, NNP) before exec.
        uid_s, gid_s = argv[1].split(":")
        run_as = (int(uid_s), int(gid_s))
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
    if run_as is not None:
        try:
            drop_to_sample_user(*run_as)
        except OSError as exc:
            sys.stderr.write(f"orrery-bootstrap: cgroup attach failed: cannot switch to the sample uid: {exc}\n")
            sys.exit(126)
    if run_as is None:
        try:
            drop_capabilities(no_new_privs=False)  # ambient CAP_SETUID/SETGID of the evaluator's unit must not reach any sample
        except OSError as exc:
            sys.stderr.write(f"orrery-bootstrap: cgroup attach failed: cannot drop capabilities: {exc}\n")
            sys.exit(126)
    if landlock:
        try:
            apply_landlock_deny_sys_writes()
        except OSError as exc:
            sys.stderr.write(f"orrery-bootstrap: cgroup attach failed: cannot protect the cgroup limits (Landlock): {exc}\n")
            sys.exit(126)
    os.execvpe(argv[0], argv, os.environ)


if __name__ == "__main__":
    main()
