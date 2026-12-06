"""Hand-built seccomp-bpf filter for jobs run under bubblewrap (Linux only at run time; pure stdlib, loadable anywhere).

The filter denies, for the job and everything it spawns:
  * ``socket(domain, ...)`` for any domain other than AF_UNIX / AF_INET / AF_INET6 (so no AF_VSOCK, AF_NETLINK, AF_PACKET);
  * ``clone`` / ``unshare`` carrying CLONE_NEWUSER (no nested user namespaces); ``clone3`` answers ENOSYS (its flags
    live in user memory and cannot be inspected by BPF, glibc falls back to ``clone``);
  * ``socketpair`` with a domain outside that set; io_uring (``IORING_OP_SOCKET`` creates AF_VSOCK sockets in-kernel and never
    passes the socket() rule), setns, bpf, perf_event_open, userfaultfd, keyrings, kexec, kernel modules, handle syscalls, the
    mount family (mount, umount2, pivot_root, fsopen/fsconfig/fsmount/fspick, open_tree, move_mount, mount_setattr), ptrace,
    process_vm_*, pidfd_getfd, process_madvise, kcmp, fanotify_init, syslog, iopl/ioperm/modify_ldt/uselib (x86_64),
    quotactl and quotactl_fd, swap, reboot, acct, memfd_create and memfd_secret (anonymous RAM that no tree walk counts) and shmget (SysV shared memory, same reason);
  * every syscall of a foreign ABI (32-bit compat, x32).
Everything else is allowed (deliberately: see the comment above ARCHES).
Delivered to bwrap with ``--seccomp <fd>``; bwrap sets no_new_privs before loading it.
"""
from __future__ import annotations

import platform
import struct

AF_UNIX, AF_INET, AF_INET6 = 1, 2, 10
ALLOWED_DOMAINS = (AF_UNIX, AF_INET, AF_INET6)
CLONE_NEWUSER = 0x10000000
X32_BIT = 0x40000000

RET_ALLOW = 0x7FFF0000
RET_KILL = 0x80000000  # SECCOMP_RET_KILL_PROCESS


def _errno(value: int) -> int:
    return 0x00050000 | value


EPERM, ENOSYS, EAFNOSUPPORT = 1, 38, 97

# Denied syscalls (name -> number) per architecture; everything not listed here and not special-cased below is ALLOWED. The
# default is allow on purpose: an allowlist for gcc/rustc/node/java/go/ruby/php would be larger than its benefit and break
# toolchains; the denied set is everything a job could use to reach other VMs, other namespaces, the kernel or the host.
# Numbers are from the kernel syscall tables (x86_64: arch/x86/entry/syscalls/syscall_64.tbl, aarch64: the generic table).
_COMMON_NEW = {"io_uring_setup": 425, "io_uring_enter": 426, "io_uring_register": 427,  # IORING_OP_SOCKET bypasses socket()
               "open_tree": 428, "move_mount": 429, "fsopen": 430, "fsconfig": 431, "fsmount": 432, "fspick": 433,
               "mount_setattr": 442,
               "pidfd_getfd": 438, "process_madvise": 440, "quotactl_fd": 443,
               "memfd_secret": 447}  # unified numbering since 5.14: memfd_secret is 447 on x86_64 and aarch64 (anonymous RAM, like memfd_create)
_X86 = {"setns": 308, "bpf": 321, "perf_event_open": 298, "userfaultfd": 323, "keyctl": 250, "add_key": 248,
        "request_key": 249, "kexec_load": 246, "kexec_file_load": 320, "init_module": 175, "finit_module": 313,
        "delete_module": 176, "open_by_handle_at": 304, "name_to_handle_at": 303, "mount": 165, "umount2": 166,
        "pivot_root": 155, "ptrace": 101, "process_vm_readv": 310, "process_vm_writev": 311, "iopl": 172, "ioperm": 173,
        "quotactl": 179, "swapon": 167, "swapoff": 168, "reboot": 169, "acct": 163, "lookup_dcookie": 212,
        "modify_ldt": 154, "syslog": 103, "uselib": 134, "fanotify_init": 300, "kcmp": 312, "memfd_create": 319,
        "shmget": 29}  # arch/x86/entry/syscalls/syscall_64.tbl: 29 shmget (SysV shared memory is RAM no tree walk counts)
_ARM = {"setns": 268, "bpf": 280, "perf_event_open": 241, "userfaultfd": 282, "keyctl": 219, "add_key": 217,
        "request_key": 218, "kexec_load": 104, "kexec_file_load": 294, "init_module": 105, "finit_module": 273,
        "delete_module": 106, "open_by_handle_at": 265, "name_to_handle_at": 264, "mount": 40, "umount2": 39,
        "pivot_root": 41, "ptrace": 117, "process_vm_readv": 270, "process_vm_writev": 271,  # no iopl/ioperm on aarch64
        "quotactl": 60, "swapon": 224, "swapoff": 225, "reboot": 142, "acct": 89, "lookup_dcookie": 18,
        "syslog": 116, "fanotify_init": 262, "kcmp": 272, "memfd_create": 279,
        "shmget": 194}  # no modify_ldt / uselib on aarch64; include/uapi/asm-generic/unistd.h: __NR_shmget 194
ENOSYS_NAMES = frozenset({"io_uring_setup", "io_uring_enter", "io_uring_register"})

ARCHES = {
    "x86_64": {"audit": 0xC000003E, "socket": 41, "socketpair": 53, "clone": 56, "unshare": 272, "clone3": 435, "x32": True,
               "deny": {**_COMMON_NEW, **_X86}},
    "aarch64": {"audit": 0xC00000B7, "socket": 198, "socketpair": 199, "clone": 220, "unshare": 97, "clone3": 435, "x32": False,
                "deny": {**_COMMON_NEW, **_ARM}},
}
_ALIASES = {"amd64": "x86_64", "arm64": "aarch64"}

_LD, _JEQ, _JSET, _RET = 0x20, 0x15, 0x45, 0x06


def machine_arch() -> str:
    machine = platform.machine().lower()
    return _ALIASES.get(machine, machine)


def denied_actions(arch: str) -> dict[str, tuple[int, int]]:
    """name -> (syscall number, errno) for every unconditionally denied syscall on ``arch`` (test aid and documentation)."""
    spec = ARCHES[_ALIASES.get(arch, arch)]
    out = {name: (nr, ENOSYS if name in ENOSYS_NAMES else EPERM) for name, nr in spec["deny"].items()}
    out["clone3"] = (spec["clone3"], ENOSYS)
    return out


def build_filter(arch: str | None = None) -> bytes:
    """The raw ``struct sock_filter[]`` for ``arch`` (default: this machine). Raises ValueError on unsupported arches."""
    name = _ALIASES.get(arch or machine_arch(), arch or machine_arch())
    if name not in ARCHES:
        raise ValueError("no seccomp filter for architecture " + name)
    spec = ARCHES[name]
    prog: list[tuple] = [("ld", 4), ("jeq", spec["audit"], None, "kill"), ("ld", 0)]
    if spec["x32"]:
        prog.append(("jset", X32_BIT, "eperm", None))
    prog += [("jeq", spec["socket"], "sock", None), ("jeq", spec["socketpair"], "sock", None),
             ("jeq", spec["clone"], "clone", None), ("jeq", spec["unshare"], "clone", None),
             ("jeq", spec["clone3"], "nosys", None)]
    for sysname, nr in sorted(spec["deny"].items(), key=lambda item: item[1]):
        prog.append(("jeq", nr, "nosys" if sysname in ENOSYS_NAMES else "eperm", None))
    prog.append(("ret", RET_ALLOW))
    prog += [("label", "sock"), ("ld", 16)]
    for domain in ALLOWED_DOMAINS:
        prog.append(("jeq", domain, "allow", None))
    prog += [("ret", _errno(EAFNOSUPPORT)),
             ("label", "clone"), ("ld", 16), ("jset", CLONE_NEWUSER, "eperm", None), ("ret", RET_ALLOW),
             ("label", "nosys"), ("ret", _errno(ENOSYS)),
             ("label", "eperm"), ("ret", _errno(EPERM)),
             ("label", "kill"), ("ret", RET_KILL),
             ("label", "allow"), ("ret", RET_ALLOW)]
    index: dict[str, int] = {}
    count = 0
    for item in prog:
        if item[0] == "label":
            index[item[1]] = count
        else:
            count += 1
    out = bytearray()
    pos = 0
    for item in prog:
        kind = item[0]
        if kind == "label":
            continue
        if kind == "ld":
            out += struct.pack("<HBBI", _LD, 0, 0, item[1])
        elif kind == "ret":
            out += struct.pack("<HBBI", _RET, 0, 0, item[1])
        else:
            _k, value, jt, jf = item
            jt_off = index[jt] - pos - 1 if jt else 0
            jf_off = index[jf] - pos - 1 if jf else 0
            if not (0 <= jt_off < 256 and 0 <= jf_off < 256):
                raise ValueError("seccomp jump out of range")
            out += struct.pack("<HBBI", _JEQ if kind == "jeq" else _JSET, jt_off, jf_off, value)
        pos += 1
    return bytes(out)


def evaluate(program: bytes, arch: str, nr: int, args: tuple[int, ...] = (), arch_value: int | None = None) -> int:
    """Run ``program`` over a synthetic seccomp_data (test aid; the kernel is the real interpreter). Returns the verdict.
    ``arch_value`` overrides the AUDIT_ARCH_* the task reports (a foreign-ABI call); default is ``arch``'s own."""
    name = _ALIASES.get(arch, arch)
    audit = ARCHES[name]["audit"] if arch_value is None else arch_value
    data = struct.pack("<IIQ6Q", nr & 0xFFFFFFFF, audit, 0, *((tuple(args) + (0,) * 6)[:6]))
    insns = [struct.unpack_from("<HBBI", program, i) for i in range(0, len(program), 8)]
    acc, pc = 0, 0
    for _ in range(len(insns) + 1):
        code, jt, jf, k = insns[pc]
        pc += 1
        if code == _LD:
            acc = struct.unpack_from("<I", data, k)[0]
        elif code == _JEQ:
            pc += jt if acc == k else jf
        elif code == _JSET:
            pc += jt if acc & k else jf
        elif code == _RET:
            return k
        else:
            raise ValueError("unsupported opcode")
    raise ValueError("filter fell off the end")
