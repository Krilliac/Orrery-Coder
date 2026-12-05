"""Hand-built seccomp-bpf filter for jobs run under bubblewrap (Linux only at run time; pure stdlib, loadable anywhere).

The filter denies, for the job and everything it spawns:
  * ``socket(domain, ...)`` for any domain other than AF_UNIX / AF_INET / AF_INET6 (so no AF_VSOCK, AF_NETLINK, AF_PACKET);
  * ``clone`` / ``unshare`` carrying CLONE_NEWUSER (no nested user namespaces); ``clone3`` answers ENOSYS (its flags
    live in user memory and cannot be inspected by BPF, glibc falls back to ``clone``);
  * every syscall of a foreign ABI (32-bit compat, x32).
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

ARCHES = {
    "x86_64": {"audit": 0xC000003E, "socket": 41, "clone": 56, "unshare": 272, "clone3": 435, "x32": True},
    "aarch64": {"audit": 0xC00000B7, "socket": 198, "clone": 220, "unshare": 97, "clone3": 435, "x32": False},
}
_ALIASES = {"amd64": "x86_64", "arm64": "aarch64"}

_LD, _JEQ, _JSET, _RET = 0x20, 0x15, 0x45, 0x06


def machine_arch() -> str:
    machine = platform.machine().lower()
    return _ALIASES.get(machine, machine)


def build_filter(arch: str | None = None) -> bytes:
    """The raw ``struct sock_filter[]`` for ``arch`` (default: this machine). Raises ValueError on unsupported arches."""
    name = _ALIASES.get(arch or machine_arch(), arch or machine_arch())
    if name not in ARCHES:
        raise ValueError("no seccomp filter for architecture " + name)
    spec = ARCHES[name]
    prog: list[tuple] = [("ld", 4), ("jeq", spec["audit"], None, "kill"), ("ld", 0)]
    if spec["x32"]:
        prog.append(("jset", X32_BIT, "eperm", None))
    prog += [("jeq", spec["socket"], "sock", None), ("jeq", spec["clone"], "clone", None),
             ("jeq", spec["unshare"], "clone", None), ("jeq", spec["clone3"], "nosys", None), ("ret", RET_ALLOW)]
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


def evaluate(program: bytes, arch: str, nr: int, args: tuple[int, ...] = ()) -> int:
    """Run ``program`` over a synthetic seccomp_data (test aid; the kernel is the real interpreter). Returns the verdict."""
    name = _ALIASES.get(arch, arch)
    data = struct.pack("<IIQ6Q", nr & 0xFFFFFFFF, ARCHES[name]["audit"], 0, *((tuple(args) + (0,) * 6)[:6]))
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
