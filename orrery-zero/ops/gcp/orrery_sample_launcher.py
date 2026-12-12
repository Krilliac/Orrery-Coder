#!/usr/bin/env python3
"""Root-owned sample launcher: one instance per label, started by the VM startup script (and by CI).

Each managed-runtime launch (dotnet / pwsh, i.e. anything that needs more address space than the 2 GiB RLIMIT_AS) becomes its
own transient unit started by the SYSTEM manager, so its cgroup and every limit are owned by root and the sample, running as
the label's unprivileged sample user, can never write them.

Threat model: every request is hostile (any non-managed model sample runs as the evaluator uid and can reach the socket).
What this process permits, exactly:
  * one unix socket, mode 0600, owned by the label's evaluator uid; SO_PEERCRED is checked again; at most MAX_CONN
    concurrent connections, 1 MiB request cap, 30 s read timeout;
  * a request is JSON {argv, src, env, timeout, tail}.  ``src`` is a directory the evaluator owns under one of the launcher's
    scratch parents.  It is only ever opened relative to a directory fd the launcher holds, one component at a time with
    O_NOFOLLOW|O_DIRECTORY; the launcher never chowns, chmods or walks by path anything the evaluator controls;
  * the launcher creates the launch directory itself (<launch-root>/<random>/work, root 0711, work owned by the
    sample user, 0700), copies the request directory into it (regular files and directories only, no-follow, byte and file
    caps), runs the unit with the launch ``work`` as its only writable directory, copies the results back into ``src`` with the
    same rules (files chowned to the evaluator via the new fd) and removes the launch directory;
  * it chooses the user, the unit name and every unit property; only the timeout comes from the request (bounded).
It runs no code from a directory the sample can write.  The evaluator learns only the exit code, the output tail, the unit's
peak memory and whether the OOM killer fired.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import pwd
import re
import secrets
import shutil
import signal
import socket
import stat
import struct
import subprocess
import sys
import threading

ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
PATH_OK = re.compile(r"[A-Za-z0-9._/-]+")
MAX_REQUEST = 1 << 20
MAX_TAIL = 1 << 20
MAX_CONN = 8
MAX_BYTES = 1 << 30        # per direction
MAX_FILES = 50000
MAX_DEPTH = 40
OPEN_DIR = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC


class Budget:
    def __init__(self, nbytes: int = MAX_BYTES, nfiles: int = MAX_FILES):
        self.bytes, self.files = nbytes, nfiles

    def file(self) -> None:
        self.files -= 1
        if self.files < 0:
            raise ValueError("too many files")


def fixed_properties(args, work: str, timeout: float) -> list:
    """Every property of the sample's unit.  Nothing here comes from the request except the timeout."""
    props = {
        "User": args.sample_user, "Group": args.sample_user,
        "MemoryMax": "2G", "MemorySwapMax": "0", "TasksMax": "512", "OOMPolicy": "kill", "CPUQuota": args.cpu_quota,
        "NoNewPrivileges": "yes", "CapabilityBoundingSet": "", "AmbientCapabilities": "", "RemoveIPC": "yes",
        "PrivateNetwork": "yes", "PrivateDevices": "yes", "PrivateIPC": "yes",
        # /tmp is the unit's own 1777 tmpfs (charged to its 2 GiB memory cgroup, capped at 512M): .NET's named mutexes and
        # NuGet's migration mutex keep state under /tmp/.dotnet and need a world-writable sticky temp root they own
        "TemporaryFileSystem": "/run /dev/shm:rw,nosuid,nodev,mode=1777,size=2G /tmp:rw,nosuid,nodev,mode=1777,size=512M",
        "ProtectSystem": "strict", "ProtectHome": "yes", "ProtectProc": "invisible", "ProtectControlGroups": "yes",
        "ProtectKernelTunables": "yes", "ProtectKernelModules": "yes", "ProtectKernelLogs": "yes", "ProtectClock": "yes",
        "ProtectHostname": "yes", "RestrictNamespaces": "yes", "LockPersonality": "yes", "RestrictRealtime": "yes",
        "RestrictSUIDSGID": "yes", "RestrictAddressFamilies": "AF_UNIX",
        "SystemCallArchitectures": "native", "SystemCallFilter": "@system-service", "SystemCallErrorNumber": "EPERM",
        "ReadWritePaths": work, "WorkingDirectory": work, "UMask": "0077",
        "RuntimeMaxSec": str(int(timeout) + 1), "LimitCPU": "120", "LimitFSIZE": "64M",
        "LimitAS": str(12 << 30), "LimitDATA": str(2 << 30), "LimitCORE": "0",
        "KillMode": "control-group", "TimeoutStopSec": "10",
    }
    if getattr(args, "inaccessible", None):
        props["InaccessiblePaths"] = " ".join("-" + p for p in args.inaccessible)
    out = [f"--property={k}={v}" for k, v in props.items()]
    out.append("--property=SystemCallFilter=~io_uring_setup io_uring_enter io_uring_register")  # a second, deny-list entry
    return out


# --- fd-relative, no-follow copying ----------------------------------------------------------------------------------
def _open_child_dir(parent_fd: int, name: str, create_mode: int, uid: int, gid: int) -> int:
    """Open (creating, or replacing a non-directory) ``name`` under ``parent_fd`` without following symlinks."""
    try:
        return os.open(name, OPEN_DIR, dir_fd=parent_fd)
    except FileNotFoundError:
        pass
    except OSError:  # a symlink or a file in the way: replace it (inside the destination only)
        os.unlink(name, dir_fd=parent_fd)
    os.mkdir(name, create_mode, dir_fd=parent_fd)
    fd = os.open(name, OPEN_DIR, dir_fd=parent_fd)
    os.fchown(fd, uid, gid)
    os.fchmod(fd, create_mode)
    return fd


def copy_tree(src_fd: int, dst_fd: int, uid: int, gid: int, budget: Budget, depth: int = 0) -> None:
    """Copy directories and regular files from src_fd into dst_fd; everything else (symlinks, devices, fifos, sockets,
    hard-linked files) is skipped.  All operations are relative to directory fds and never follow a symlink."""
    if depth > MAX_DEPTH:
        raise ValueError("tree too deep")
    for name in os.listdir(src_fd):
        if name in (".", "..") or "/" in name or "\0" in name:
            continue
        try:
            st = os.stat(name, dir_fd=src_fd, follow_symlinks=False)
        except OSError:
            continue
        if stat.S_ISDIR(st.st_mode):
            budget.file()
            try:
                sub_src = os.open(name, OPEN_DIR, dir_fd=src_fd)
            except OSError:
                continue
            try:
                sub_dst = _open_child_dir(dst_fd, name, 0o700, uid, gid)
                try:
                    copy_tree(sub_src, sub_dst, uid, gid, budget, depth + 1)
                finally:
                    os.close(sub_dst)
            finally:
                os.close(sub_src)
        elif stat.S_ISREG(st.st_mode) and st.st_nlink == 1:
            budget.file()
            try:
                in_fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=src_fd)
            except OSError:
                continue
            try:
                ist = os.fstat(in_fd)
                if not stat.S_ISREG(ist.st_mode) or ist.st_nlink != 1:
                    continue
                try:
                    os.unlink(name, dir_fd=dst_fd)
                except IsADirectoryError:
                    shutil.rmtree(name, dir_fd=dst_fd)
                except FileNotFoundError:
                    pass
                out_fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
                                 0o700 if ist.st_mode & 0o100 else 0o600, dir_fd=dst_fd)
                try:
                    os.fchown(out_fd, uid, gid)
                    while True:
                        chunk = os.read(in_fd, 1 << 20)
                        if not chunk:
                            break
                        budget.bytes -= len(chunk)
                        if budget.bytes < 0:
                            raise ValueError("too many bytes")
                        os.write(out_fd, chunk)
                finally:
                    os.close(out_fd)
            finally:
                os.close(in_fd)


def resolve_src(parents: dict, src: str, eval_uid: int) -> int:
    """An fd for the evaluator's request directory, resolved component by component from a scratch-parent fd the launcher
    opened at start-up (no symlink can be followed at any step).  Returns -1 style errors as ValueError."""
    if not isinstance(src, str) or not PATH_OK.fullmatch(src) or not src.startswith("/"):
        raise ValueError("src has a character outside [A-Za-z0-9._/-]")
    parts = src.split("/")[1:]
    if any(p in ("", ".", "..") or p[0] in "-+" for p in parts):
        raise ValueError("src has an empty, dot, leading '-' or '+' component")
    for parent, pfd in parents.items():
        pparts = parent.split("/")[1:]
        if parts[:len(pparts)] == pparts and len(parts) > len(pparts):
            fd = os.dup(pfd)
            try:
                for comp in parts[len(pparts):]:
                    nxt = os.open(comp, OPEN_DIR, dir_fd=fd)
                    os.close(fd)
                    fd = nxt
                if os.fstat(fd).st_uid != eval_uid:
                    raise ValueError("src is not owned by the evaluator")
                return fd
            except OSError as exc:
                os.close(fd)
                raise ValueError(f"src is not a plain directory: {exc.strerror}") from exc
            except ValueError:
                os.close(fd)
                raise
    raise ValueError("src is not under a scratch parent")


def stage_in(src_fd: int, launch: str, sample_uid: int, sample_gid: int) -> str:
    """Create <launch>/work (launcher-generated name) and copy the request directory into it.  Returns work."""
    os.mkdir(launch, 0o711)
    work = os.path.join(launch, "work")
    os.mkdir(work, 0o700)
    os.chown(work, sample_uid, sample_gid)
    wfd = os.open(work, OPEN_DIR)
    try:
        copy_tree(src_fd, wfd, sample_uid, sample_gid, Budget())
    finally:
        os.close(wfd)
    return work


def stage_out(work: str, src_fd: int, eval_uid: int, eval_gid: int) -> None:
    wfd = os.open(work, OPEN_DIR)
    try:
        copy_tree(wfd, src_fd, eval_uid, eval_gid, Budget())
    finally:
        os.close(wfd)


class Ring(threading.Thread):
    """Reads a pipe to EOF keeping only the last ``limit`` bytes."""

    def __init__(self, stream, limit: int):
        super().__init__(daemon=True)
        self.stream, self.limit, self.chunks, self.size = stream, limit, collections.deque(), 0
        self.lock = threading.Lock()

    def run(self) -> None:
        while True:
            data = self.stream.read1(1 << 16) if hasattr(self.stream, "read1") else self.stream.read(1 << 16)
            if not data:
                return
            with self.lock:
                self.chunks.append(data)
                self.size += len(data)
                while self.size - len(self.chunks[0]) >= self.limit:
                    self.size -= len(self.chunks.popleft())

    def tail(self) -> bytes:
        with self.lock:
            return b"".join(self.chunks)[-self.limit:]


def unit_command(args, unit: str, work: str, timeout: float, env: dict, argv: list) -> list:
    """The systemd-run command line.  `--` after the env options so an argv[0] that starts with `-` is never parsed by env."""
    return ["systemd-run", "--quiet", "--wait", "--pipe", f"--unit={unit}", *fixed_properties(args, work, timeout),
            *[f"--setenv={k}={v}" for k, v in env.items()], "--", "/usr/bin/env", "--ignore-signal=XFSZ", "--", *argv]


def handle(conn: socket.socket, args, sem: threading.Semaphore, parents: dict) -> None:
    with conn:
        conn.settimeout(30)
        try:
            pid, uid, gid = struct.unpack("3i", conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i")))
            if uid != args.eval_uid:
                conn.sendall(json.dumps({"error": "peer uid not allowed"}).encode() + b"\n")
                return
            buf = b""
            while not buf.endswith(b"\n"):
                chunk = conn.recv(1 << 16)
                if not chunk:
                    break
                buf += chunk
                if len(buf) > MAX_REQUEST:
                    raise ValueError("request too large")
            req = json.loads(buf)
            argv, src, env = req["argv"], req["src"], req["env"]
            timeout, tail = float(req["timeout"]), int(req["tail"])
            if (not isinstance(argv, list) or not argv or not all(isinstance(a, str) and "\0" not in a for a in argv)
                    or not isinstance(env, dict)
                    or not all(ENV_NAME.fullmatch(k) and isinstance(v, str) and "\0" not in v for k, v in env.items())
                    or not 0 < timeout <= 1800 or not 0 < tail <= MAX_TAIL):
                raise ValueError("malformed request")
            src_fd = resolve_src(parents, src, args.eval_uid)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            try:
                conn.sendall(json.dumps({"error": str(exc)}).encode() + b"\n")
            except OSError:
                pass
            return
        sample = pwd.getpwnam(args.sample_user)
        launch = os.path.join(args.launch_root, secrets.token_hex(8))
        unit = f"orrery-sample-{args.label}-{secrets.token_hex(6)}"
        reply = {"returncode": None, "stdout": "", "stderr": "", "timed_out": False, "oom_killed": False, "error": ""}
        try:
            with sem:
                work = stage_in(src_fd, launch, sample.pw_uid, sample.pw_gid)
                sub = lambda text: text.replace(src, work)
                # Python ignores SIGXFSZ at start-up and the evaluator's children inherit that, so a write past LimitFSIZE (e.g.
                # .NET's W^X memfd ftruncate) just fails with EFBIG and the runtime falls back.  A systemd unit starts with
                # the default disposition, which dumps core with SIGXFSZ (CI run 48923430286): ignore it the same way.
                # XDG_RUNTIME_DIR=/tmp is what fixes named mutexes: the sample users have no home (-M -d /nonexistent), and
                # without it .NET 8 on Linux keeps its named-mutex state (NuGet-Migrations, generated C# Mutex) in a per-user
                # location tied to the passwd home, which fails with IOException (CI runs 48926685649, 48929313358, 48930073682;
                # TMPDIR alone does not help).  /tmp is this unit's private tmpfs, so nothing is shared between units.  The
                # evaluator's scrub_env sends HOME and TMPDIR itself (the request dir, i.e. the launch's work dir), which
                # overrides these defaults; HOME/DOTNET_CLI_HOME below only matter for a request that sends none.
                defaults = {"HOME": "/tmp", "DOTNET_CLI_HOME": "/tmp", "XDG_RUNTIME_DIR": "/tmp", "DOTNET_SKIP_FIRST_TIME_EXPERIENCE": "1", "DOTNET_NOLOGO": "1",
                            "DOTNET_CLI_TELEMETRY_OPTOUT": "1", "DOTNET_GENERATE_ASPNET_CERTIFICATE": "false"}
                merged = {**defaults, **{k: sub(v) for k, v in env.items()}}
                cmd = unit_command(args, unit, work, timeout, merged, [sub(a) for a in argv])
                proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                rings = (Ring(proc.stdout, tail), Ring(proc.stderr, tail))
                for r in rings:
                    r.start()
                try:
                    proc.wait(timeout=timeout + 20)
                except subprocess.TimeoutExpired:
                    subprocess.run(["systemctl", "kill", "--kill-whom=all", "-s", "KILL", unit + ".service"], timeout=30)
                    proc.kill()
                    proc.wait()
                    reply["timed_out"] = True
                for r in rings:
                    r.join(timeout=10)
                show = subprocess.run(["systemctl", "show", unit + ".service", "-p", "Result", "-p", "ExecMainCode",
                                       "-p", "ExecMainStatus", "-p", "MemoryPeak"], capture_output=True, text=True,
                                      timeout=30).stdout
                info = dict(ln.split("=", 1) for ln in show.splitlines() if "=" in ln)
                code, status = int(info.get("ExecMainCode") or 0), int(info.get("ExecMainStatus") or 0)
                reply["returncode"] = -status if code == 2 else (status if code else proc.returncode)
                peak = info.get("MemoryPeak", "")
                reply["memory_peak"] = int(peak) if peak.isdigit() else None  # measurement only
                result = info.get("Result", "")
                reply["oom_killed"] = result == "oom-kill"
                reply["timed_out"] = reply["timed_out"] or result == "timeout"
                back = lambda b: b.decode("utf-8", "replace").replace(work, src)
                reply["stdout"], reply["stderr"] = back(rings[0].tail()), back(rings[1].tail())
                if reply["returncode"] != 0 and not reply["stderr"].strip() and not reply["stdout"].strip():
                    # the unit produced no output at all: systemd's own messages (e.g. a failed exec step) say why
                    jr = subprocess.run(["journalctl", "-u", unit + ".service", "--no-pager", "-n", "20", "-o", "cat"],
                                        capture_output=True, text=True, timeout=30).stdout
                    reply["stderr"] = ("[launcher] unit gave no output; result=%s status=%s code=%s; systemd: %s"
                                       % (info.get("Result"), status, code, jr.replace(work, src)))[-tail:]
                subprocess.run(["systemctl", "kill", "-s", "KILL", unit + ".service"], capture_output=True)
                subprocess.run(["systemctl", "reset-failed", unit + ".service"], capture_output=True)
                stage_out(work, src_fd, args.eval_uid, args.eval_gid)
        except Exception as exc:  # fail closed: the evaluator gets an error, never a result
            reply["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            subprocess.run(["systemctl", "kill", "-s", "KILL", unit + ".service"], capture_output=True)
            subprocess.run(["systemctl", "reset-failed", unit + ".service"], capture_output=True)
            shutil.rmtree(launch, ignore_errors=True)
            os.close(src_fd)
        try:
            conn.sendall(json.dumps(reply).encode() + b"\n")
        except OSError:
            pass


def cleanup_orphans(args) -> None:
    """After a restart: stop the label's leftover sample units and remove leftover launch directories."""
    out = subprocess.run(["systemctl", "list-units", "--plain", "--no-legend", "--all", f"orrery-sample-{args.label}-*"],
                         capture_output=True, text=True).stdout
    for ln in out.splitlines():
        unit = ln.split()[0] if ln.split() else ""
        if unit.startswith(f"orrery-sample-{args.label}-"):
            subprocess.run(["systemctl", "kill", "-s", "KILL", unit], capture_output=True)
            subprocess.run(["systemctl", "reset-failed", unit], capture_output=True)
    for name in os.listdir(args.launch_root):
        shutil.rmtree(os.path.join(args.launch_root, name), ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--socket", required=True)
    ap.add_argument("--eval-uid", type=int, required=True)
    ap.add_argument("--eval-gid", type=int, required=True)
    ap.add_argument("--sample-user", required=True)
    ap.add_argument("--scratch-parent", action="append", required=True)
    ap.add_argument("--launch-root", required=True, help="root-owned parent of the per-launch directories (on the label's file system)")
    ap.add_argument("--inaccessible", action="append", default=[])
    ap.add_argument("--cpu-quota", default="100%")
    ap.add_argument("--parallel", type=int, default=1, help="1: one sample uid, so launches never run concurrently")
    args = ap.parse_args()
    if os.geteuid() != 0:
        sys.exit("must run as root")
    if not re.fullmatch(r"[a-z][a-z0-9_-]{0,30}", args.label):
        sys.exit("bad label")
    sample = pwd.getpwnam(args.sample_user)
    if sample.pw_uid in (0, args.eval_uid):
        sys.exit("the sample user must be unprivileged and differ from the evaluator")
    os.makedirs(args.launch_root, exist_ok=True)
    os.chown(args.launch_root, 0, 0)
    os.chmod(args.launch_root, 0o711)  # the sample user traverses it to its own launch directory, nothing else
    cleanup_orphans(args)
    parents = {}
    for p in args.scratch_parent:
        if os.path.realpath(p) != p or not PATH_OK.fullmatch(p):
            sys.exit(f"scratch parent {p} must be a plain absolute path")
        parents[p] = os.open(p, OPEN_DIR)
    if os.path.exists(args.socket):
        os.unlink(args.socket)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    old = os.umask(0o177)
    srv.bind(args.socket)
    os.umask(old)
    os.chown(args.socket, args.eval_uid, args.eval_gid)
    os.chmod(args.socket, 0o600)
    srv.listen(16)
    sem = threading.Semaphore(args.parallel)
    conns = threading.BoundedSemaphore(MAX_CONN)
    signal.signal(signal.SIGTERM, lambda *a: os._exit(0))

    def run(conn):
        try:
            handle(conn, args, sem, parents)
        finally:
            conns.release()
    while True:
        try:
            conn, _ = srv.accept()
        except OSError:
            continue
        if not conns.acquire(blocking=False):
            try:
                conn.sendall(b'{"error": "launcher busy"}\n')
            except OSError:
                pass
            conn.close()
            continue
        threading.Thread(target=run, args=(conn,), daemon=True).start()


if __name__ == "__main__":
    main()
