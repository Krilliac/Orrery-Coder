"""Seccomp filter for the compile sandbox, built as classic BPF in pure Python (no libseccomp needed).

``build_filter(arch)`` returns the program bytes for ``bwrap --seccomp FD``: an array of ``struct sock_filter`` (u16 code, u8 jt,
u8 jf, u32 k), native endian (little endian on x86-64 and AArch64). Policy: ALLOW everything except

* kernel attack surface a compiler never needs: ``bpf``, ``userfaultfd``, ``keyctl``, ``add_key``, ``request_key``,
  ``perf_event_open``, ``io_uring_setup/enter/register``, ``ptrace``, ``kexec_*``, ``reboot``, ``swapon/swapoff``, ``chroot``;
* ways to change the mount or namespace layout: ``mount``, ``umount2``, ``pivot_root``, ``unshare``, ``setns``, the new mount API
  (``open_tree``, ``move_mount``, ``fsopen``, ``fsconfig``, ``fsmount``, ``fspick``, ``mount_setattr``);
* ``clone`` with any ``CLONE_NEW*`` flag (plain fork/vfork/thread clones stay allowed), and ``clone3`` entirely, ``syslog`` (kernel log), and ``socket``/``socketpair`` for any family but AF_UNIX (1) (its flags are in a
  struct the filter cannot read, so it returns ENOSYS and libc falls back to ``clone``).
Denied calls fail with EPERM (ENOSYS for ``clone3``). A foreign architecture, and on x86_64 any number with the x32 bit (0x40000000) set, is killed.

``simulate`` is a small BPF interpreter used by the tests to check decisions without a kernel.
"""
from __future__ import annotations

import platform
import struct
from typing import Optional

EPERM, ENOSYS = 1, 38
RET_ALLOW, RET_KILL = 0x7FFF0000, 0x80000000
RET_ERRNO = 0x00050000
AUDIT_ARCH = {"x86_64": 0xC000003E, "aarch64": 0xC00000B7}
CLONE_NEW_MASK = 0x00020000 | 0x02000000 | 0x04000000 | 0x08000000 | 0x10000000 | 0x20000000 | 0x40000000 | 0x00000080

# syscall numbers per architecture (the kernel ABI tables)
SYSCALLS: dict[str, dict[str, int]] = {
    "x86_64": {"bpf": 321, "userfaultfd": 323, "keyctl": 250, "add_key": 248, "request_key": 249, "perf_event_open": 298,
               "io_uring_setup": 425, "io_uring_enter": 426, "io_uring_register": 427, "ptrace": 101, "kexec_load": 246,
               "kexec_file_load": 320, "reboot": 169, "swapon": 167, "swapoff": 168, "chroot": 161, "mount": 165, "umount2": 166,
               "pivot_root": 155, "unshare": 272, "setns": 308, "open_tree": 428, "move_mount": 429, "fsopen": 430,
               "fsconfig": 431, "fsmount": 432, "fspick": 433, "mount_setattr": 442, "clone": 56, "clone3": 435,
               "syslog": 103, "socket": 41, "socketpair": 53},
    "aarch64": {"bpf": 280, "userfaultfd": 282, "keyctl": 219, "add_key": 217, "request_key": 218, "perf_event_open": 241,
                "io_uring_setup": 425, "io_uring_enter": 426, "io_uring_register": 427, "ptrace": 117, "kexec_load": 104,
                "kexec_file_load": 294, "reboot": 142, "swapon": 224, "swapoff": 225, "chroot": 51, "mount": 40, "umount2": 39,
                "pivot_root": 41, "unshare": 97, "setns": 268, "open_tree": 428, "move_mount": 429, "fsopen": 430,
                "fsconfig": 431, "fsmount": 432, "fspick": 433, "mount_setattr": 442, "clone": 220, "clone3": 435,
                "syslog": 116, "socket": 198, "socketpair": 199},
}

LD_W_ABS, JEQ_K, JGE_K, JSET_K, RET_K = 0x20, 0x15, 0x35, 0x45, 0x06
X32_SYSCALL_BIT = 0x40000000  # x86_64 only: numbers with this bit set select the x32 ABI table and would skip every comparison below
OFF_NR, OFF_ARCH, OFF_ARG0 = 0, 4, 16


def host_arch() -> str:
    m = platform.machine().lower()
    return "aarch64" if m in ("aarch64", "arm64") else "x86_64"


def build_filter(arch: Optional[str] = None) -> bytes:
    arch = arch or host_arch()
    nums = SYSCALLS[arch]
    plain = sorted(v for k, v in nums.items() if k not in ("clone", "clone3", "socket", "socketpair"))
    # ops: (code, jt_label|int, jf_label|int, k) with labels resolved to relative offsets afterwards
    ops: list[tuple[int, object, object, int]] = []
    labels: dict[str, int] = {}

    def L(name: str) -> None:
        labels[name] = len(ops)

    ops.append((LD_W_ABS, 0, 0, OFF_ARCH))
    ops.append((JEQ_K, 1, 0, AUDIT_ARCH[arch]))
    ops.append((RET_K, 0, 0, RET_KILL))
    ops.append((LD_W_ABS, 0, 0, OFF_NR))
    if arch == "x86_64":
        ops.append((JGE_K, "kill", 0, X32_SYSCALL_BIT))
    for n in plain:
        ops.append((JEQ_K, "deny", 0, n))
    ops.append((JEQ_K, "nosys", 0, nums["clone3"]))
    ops.append((JEQ_K, "clone", 0, nums["clone"]))
    ops.append((JEQ_K, "sock", 0, nums["socket"]))
    ops.append((JEQ_K, "sock", 0, nums["socketpair"]))
    L("allow")
    ops.append((RET_K, 0, 0, RET_ALLOW))
    L("clone")  # only clone() reaches here: CLONE_NEW* in the flags (args[0], low 32 bits) is denied, everything else allowed
    ops.append((LD_W_ABS, 0, 0, OFF_ARG0))
    ops.append((JSET_K, "deny", 0, CLONE_NEW_MASK))
    ops.append((RET_K, 0, 0, RET_ALLOW))
    L("sock")  # socket()/socketpair(): only AF_UNIX (1); AF_VSOCK, AF_NETLINK, AF_INET ... are denied
    ops.append((LD_W_ABS, 0, 0, OFF_ARG0))
    ops.append((JEQ_K, 0, 1, 1))  # AF_UNIX: fall into the RET_ALLOW below, anything else skips it into deny
    ops.append((RET_K, 0, 0, RET_ALLOW))
    L("deny")
    ops.append((RET_K, 0, 0, RET_ERRNO | EPERM))
    L("kill")
    ops.append((RET_K, 0, 0, RET_KILL))
    L("nosys")
    ops.append((RET_K, 0, 0, RET_ERRNO | ENOSYS))
    out = bytearray()
    for i, (code, jt, jf, k) in enumerate(ops):
        def rel(x: object) -> int:
            if isinstance(x, str):
                off = labels[x] - (i + 1)
                if not 0 <= off <= 255:
                    raise ValueError(f"jump out of range at {i}")
                return off
            return int(x)  # type: ignore[arg-type]
        out += struct.pack("=HBBI", code, rel(jt), rel(jf), k)
    return bytes(out)


def simulate(program: bytes, arch: str, nr: int, args: tuple[int, ...] = ()) -> int:
    """Run the filter on one syscall and return the SECCOMP_RET value (for tests)."""
    data = {OFF_NR: nr, OFF_ARCH: AUDIT_ARCH[arch]}
    for i, a in enumerate(args):
        data[OFF_ARG0 + 8 * i] = a & 0xFFFFFFFF
    acc, pc = 0, 0
    insns = [struct.unpack_from("=HBBI", program, o) for o in range(0, len(program), 8)]
    while True:
        code, jt, jf, k = insns[pc]
        pc += 1
        if code == LD_W_ABS:
            acc = data.get(k, 0)
        elif code == JEQ_K:
            pc += jt if acc == k else jf
        elif code == JGE_K:
            pc += jt if acc >= k else jf
        elif code == JSET_K:
            pc += jt if acc & k else jf
        elif code == RET_K:
            return k
        else:
            raise ValueError(f"unsupported opcode {code:#x}")
