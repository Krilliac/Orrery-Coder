#!/usr/bin/env python3
"""Root-owned sample launcher: one instance per label, started by the VM startup script (and by CI).

Each managed-runtime launch (dotnet / pwsh, i.e. anything that needs more address space than the 2 GiB RLIMIT_AS) becomes
its own transient unit started by the SYSTEM manager, so its cgroup and every limit are owned by root and the sample, running
as the label's unprivileged sample user, can never write them.

What this process permits, exactly:
  * it listens on one unix socket, mode 0600, owned by the label's evaluator uid; every connection is checked again with
    SO_PEERCRED against that uid;
  * a request is JSON {argv, cwd, env, timeout, tail}; cwd must be a directory under the label's scratch parent, owned by the
    evaluator uid, with no symlink in its resolved path; argv/env are just strings;
  * it chooses, and the caller cannot influence, the user (the label's sample user), the unit name, the limits and every
    unit property (below);
  * for the launch it hands cwd to the sample user (lchown, no symlink following) and returns it to the evaluator afterwards.
It runs no code from any directory the sample can write and holds nothing the evaluator can reuse: the evaluator learns
only the program's exit code, output tail, and whether the cgroup OOM killer fired.
"""
from __future__ import annotations

import argparse
import json
import os
import pwd
import grp
import re
import secrets
import signal
import socket
import struct
import subprocess
import sys
import threading

ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def fixed_properties(args, cwd: str, timeout: float) -> list:
    """Every property of the sample's unit.  Nothing here comes from the request except cwd (validated) and the timeout."""
    props = {
        "User": args.sample_user, "Group": args.sample_user,
        "MemoryMax": "2G", "MemorySwapMax": "0", "TasksMax": "512", "OOMPolicy": "kill",
        "NoNewPrivileges": "yes", "CapabilityBoundingSet": "", "AmbientCapabilities": "",
        "PrivateTmp": "yes", "PrivateNetwork": "yes", "PrivateDevices": "yes", "PrivateIPC": "yes",
        "ProtectSystem": "strict", "ProtectHome": "yes", "ProtectProc": "invisible", "ProtectControlGroups": "yes",
        "ProtectKernelTunables": "yes", "ProtectKernelModules": "yes", "ProtectKernelLogs": "yes", "ProtectClock": "yes",
        "ProtectHostname": "yes", "RestrictNamespaces": "yes", "LockPersonality": "yes", "RestrictRealtime": "yes",
        "RestrictSUIDSGID": "yes", "RestrictAddressFamilies": "AF_UNIX",
        "ReadWritePaths": cwd, "WorkingDirectory": cwd, "UMask": "0077",
        "RuntimeMaxSec": str(int(timeout) + 1), "LimitCPU": "120", "LimitFSIZE": "64M",
        "LimitAS": str(12 << 30), "LimitDATA": str(2 << 30), "LimitCORE": "0",
        "KillMode": "control-group", "TimeoutStopSec": "10",
    }
    return [f"--property={k}={v}" for k, v in props.items()]


def chown_tree(root: str, uid: int, gid: int) -> None:
    os.lchown(root, uid, gid)
    for base, dirs, files in os.walk(root, followlinks=False):
        for name in dirs + files:
            try:
                os.lchown(os.path.join(base, name), uid, gid)
            except OSError:
                pass


def validate_cwd(cwd: str, scratch_parents: list, eval_uid: int) -> str:
    reals = [os.path.realpath(p) for p in scratch_parents]
    if os.path.realpath(cwd) != os.path.abspath(cwd) or not any(os.path.abspath(cwd).startswith(r + os.sep) for r in reals):
        return "cwd is not a plain path under the label's scratch parent"
    st = os.lstat(cwd)
    if not os.path.isdir(cwd) or os.path.islink(cwd) or st.st_uid != eval_uid:
        return "cwd must be a directory owned by the evaluator"
    return ""


def handle(conn: socket.socket, args, sem: threading.Semaphore) -> None:
    with conn:
        try:
            pid, uid, gid = struct.unpack("3i", conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i")))
            if uid != args.eval_uid:
                conn.sendall(json.dumps({"error": "peer uid not allowed"}).encode() + b"\n")
                return
            buf = b""
            while not buf.endswith(b"\n") and len(buf) < (8 << 20):
                chunk = conn.recv(1 << 16)
                if not chunk:
                    break
                buf += chunk
            req = json.loads(buf)
            argv, cwd, env = req["argv"], req["cwd"], req["env"]
            timeout, tail = float(req["timeout"]), int(req["tail"])
            if (not isinstance(argv, list) or not argv or not all(isinstance(a, str) for a in argv)
                    or not isinstance(env, dict) or not all(ENV_NAME.match(k) and isinstance(v, str) for k, v in env.items())
                    or not 0 < timeout <= 1800 or not 0 < tail <= (1 << 20) or not isinstance(cwd, str)):
                raise ValueError("malformed request")
            why = validate_cwd(cwd, args.scratch_parent, args.eval_uid)
            if why:
                raise ValueError(why)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            conn.sendall(json.dumps({"error": str(exc)}).encode() + b"\n")
            return
        unit = f"orrery-sample-{args.label}-{secrets.token_hex(6)}"
        sample = pwd.getpwnam(args.sample_user)
        reply = {"returncode": None, "stdout": "", "stderr": "", "timed_out": False, "oom_killed": False, "error": ""}
        with sem:
            try:
                chown_tree(cwd, sample.pw_uid, sample.pw_gid)
                cmd = ["systemd-run", "--quiet", "--wait", "--pipe", f"--unit={unit}", *fixed_properties(args, cwd, timeout),
                       *[f"--setenv={k}={v}" for k, v in env.items()], "--", *argv]
                proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                try:
                    out, err = proc.communicate(timeout=timeout + 20)
                except subprocess.TimeoutExpired:
                    subprocess.run(["systemctl", "kill", "--kill-whom=all", "-s", "KILL", unit + ".service"], timeout=30)
                    proc.kill()
                    out, err = proc.communicate()
                    reply["timed_out"] = True
                show = subprocess.run(["systemctl", "show", unit + ".service", "-p", "Result", "-p", "ExecMainCode",
                                       "-p", "ExecMainStatus", "-p", "MemoryPeak"], capture_output=True, text=True, timeout=30).stdout
                info = dict(ln.split("=", 1) for ln in show.splitlines() if "=" in ln)
                code, status = int(info.get("ExecMainCode") or 0), int(info.get("ExecMainStatus") or 0)
                reply["returncode"] = -status if code == 2 else (status if code else proc.returncode)
                peak = info.get("MemoryPeak", "")
                reply["memory_peak"] = int(peak) if peak.isdigit() else None  # measurement only
                result = info.get("Result", "")
                reply["oom_killed"] = result == "oom-kill"
                reply["timed_out"] = reply["timed_out"] or result == "timeout"
                reply["stdout"] = out[-tail:].decode("utf-8", "replace")
                reply["stderr"] = err[-tail:].decode("utf-8", "replace")
            except Exception as exc:  # fail closed, never run anything on the evaluator's side
                reply["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                subprocess.run(["systemctl", "kill", "-s", "KILL", unit + ".service"], capture_output=True)
                subprocess.run(["systemctl", "reset-failed", unit + ".service"], capture_output=True)
                try:
                    chown_tree(cwd, args.eval_uid, args.eval_gid)
                except OSError:
                    pass
        conn.sendall(json.dumps(reply).encode() + b"\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--socket", required=True)
    ap.add_argument("--eval-uid", type=int, required=True)
    ap.add_argument("--eval-gid", type=int, required=True)
    ap.add_argument("--sample-user", required=True)
    ap.add_argument("--scratch-parent", action="append", required=True)
    ap.add_argument("--parallel", type=int, default=2)
    args = ap.parse_args()
    if os.geteuid() != 0:
        sys.exit("must run as root")
    if not re.fullmatch(r"[a-z][a-z0-9_-]{0,30}", args.label):
        sys.exit("bad label")
    sample = pwd.getpwnam(args.sample_user)
    if sample.pw_uid in (0, args.eval_uid):
        sys.exit("the sample user must be unprivileged and differ from the evaluator")
    # the sample user may traverse (not list) the 0700 scratch parent: a named ACL entry for that one user
    for parent in args.scratch_parent:
        subprocess.run(["setfacl", "-m", f"u:{args.sample_user}:--x", parent], check=True)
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
    signal.signal(signal.SIGTERM, lambda *a: os._exit(0))
    while True:
        conn, _ = srv.accept()
        threading.Thread(target=handle, args=(conn, args, sem), daemon=True).start()


if __name__ == "__main__":
    main()
