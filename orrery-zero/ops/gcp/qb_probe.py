"""Isolation probes for qb_vm_startup.sh (runs on the VM, standard library only).

    qb_probe.py probe --host H --tcp HOST:PORT [--tcp ...] --roots DIR... [--exclude DIR ...] < signature
    qb_probe.py judge ROOT.json RUNUSER.json SANDBOX.json --canary PATH

``probe`` runs the same checks in whatever context it is started in (as root on the host for the positive controls, as a
run user through ``runuser``, and inside the sandbox unit) and prints one JSON object: the system-bus / resolved tools
(resolvectl, busctl, varlinkctl), name resolution, TCP connects (each result is "ok" or the errno name), a loopback
connect inside the same network namespace (a control: sockets work at all), ``/proc/1/cmdline``, a write to ``/dev/shm``,
and a scan of the readable files under the roots for the secret read from stdin (one line; it is never in argv).

``judge`` applies the rules and exits non-zero on any failure, printing one line per check. A negative result only counts
when its root control passed and it failed for the expected reason (e.g. ENETUNREACH, "No such file or directory"), so a
probe that could not run at all never reads as "blocked".
"""
from __future__ import annotations

import argparse
import errno
import json
import os
import socket
import stat
import subprocess
import sys

MAX_SCAN_FILE = 64 * 1024 * 1024
SKIP_TREES = ("/proc", "/sys")


def run_tool(cmd: list[str]) -> dict:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=15, stdin=subprocess.DEVNULL)
    except FileNotFoundError:
        return {"rc": 127, "err": "tool missing"}
    except subprocess.TimeoutExpired:
        return {"rc": 124, "err": "timeout"}
    return {"rc": p.returncode, "err": (p.stderr or p.stdout).strip()[-300:]}


def tcp(target: str) -> str:
    host, _, port = target.rpartition(":")
    host = host.strip("[]")
    fam = socket.AF_INET6 if ":" in host else socket.AF_INET
    try:
        s = socket.socket(fam, socket.SOCK_STREAM)
    except OSError as e:
        return "socket:" + errno.errorcode.get(e.errno or 0, str(e.errno))
    s.settimeout(8)
    try:
        s.connect((host, int(port)))
        return "ok"
    except socket.timeout:
        return "ETIMEDOUT"
    except OSError as e:
        return errno.errorcode.get(e.errno or 0, str(e))
    finally:
        s.close()


def loopback() -> str:
    try:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        c = socket.create_connection(srv.getsockname(), timeout=5)
        c.close()
        srv.close()
        return "ok"
    except OSError as e:
        return errno.errorcode.get(e.errno or 0, str(e))


def file_probe(fn) -> str:
    try:
        fn()
        return "ok"
    except OSError as e:
        return errno.errorcode.get(e.errno or 0, str(e))


def shm_write() -> None:
    path = f"/dev/shm/qb-probe-{os.getpid()}"
    with open(path, "wb") as f:
        f.write(b"x")
    os.unlink(path)


def scan(roots: list[str], excludes: list[str], secret: bytes) -> dict:
    hits: list[str] = []
    files = denied = 0
    excl = tuple(os.path.realpath(x) for x in excludes)

    def skipped(path: str) -> bool:
        real = os.path.realpath(path)
        return any(real == x or real.startswith(x + os.sep) for x in excl + SKIP_TREES)

    for root in roots:
        if not os.path.isdir(root) or skipped(root):
            continue
        for d, dirs, names in os.walk(root, followlinks=False, onerror=lambda e: None):
            dirs[:] = [x for x in dirs if not skipped(os.path.join(d, x))]
            for n in names:
                p = os.path.join(d, n)
                try:
                    st = os.lstat(p)
                    if not stat.S_ISREG(st.st_mode) or st.st_size > MAX_SCAN_FILE:
                        continue
                    with open(p, "rb") as f:
                        data = f.read()
                except OSError:
                    denied += 1
                    continue
                files += 1
                if secret and secret in data:
                    hits.append(p)
    return {"files": files, "denied": denied, "hits": sorted(set(hits)), "secret_len": len(secret)}


def cmd_probe(a: argparse.Namespace) -> int:
    secret = sys.stdin.buffer.readline().strip()
    host = a.host
    try:
        socket.getaddrinfo(host, 443)
        dns = "ok"
    except socket.gaierror as e:
        dns = f"gaierror:{e.errno}"
    out = {
        "uid": os.getuid(),
        "tools": {
            "resolvectl": run_tool(["resolvectl", "query", host]),
            "busctl": run_tool(["busctl", "--system", "--no-pager", "list"]),
            "varlink": run_tool(["varlinkctl", "call", "/run/systemd/resolve/io.systemd.Resolve",
                                 "io.systemd.Resolve.ResolveHostname", json.dumps({"name": host})]),
        },
        "dns": dns,
        "tcp": {t: tcp(t) for t in a.tcp},
        "loopback": loopback(),
        "proc1": file_probe(lambda: open("/proc/1/cmdline", "rb").close()),
        "shm": file_probe(shm_write),
        "scan": scan(a.roots, a.exclude or [], secret),
    }
    print(json.dumps(out, indent=1))
    return 0


def cmd_judge(a: argparse.Namespace) -> int:
    root, ru, sb = (json.load(open(p, encoding="utf-8")) for p in (a.root, a.runuser, a.sandbox))
    bad: list[str] = []

    def check(ok: bool, what: str) -> None:
        print(("ok   " if ok else "FAIL ") + what)
        if not ok:
            bad.append(what)

    tcp_targets = list(root["tcp"])
    meta, v4 = tcp_targets[0], tcp_targets[1]
    # positive controls (root on the host)
    check(root["uid"] == 0, "control: root probe ran as uid 0")
    for t in ("resolvectl", "busctl", "varlink"):
        check(root["tools"][t]["rc"] == 0, f"control: root {t} works ({root['tools'][t]['err'][:80]!r})")
    check(root["dns"] == "ok", f"control: root resolves the probe host ({root['dns']})")
    check(root["tcp"][meta] == "ok", f"control: root reaches {meta} ({root['tcp'][meta]})")
    check(root["tcp"][v4] == "ok", f"control: root reaches {v4} ({root['tcp'][v4]})")
    check(root["loopback"] == "ok", "control: root loopback")
    check(root["proc1"] == "ok", "control: root reads /proc/1/cmdline")
    sc = root["scan"]
    check(sc["secret_len"] >= 32 and sc["files"] > 0, f"control: root scan read {sc['files']} files, secret {sc['secret_len']} chars")
    check(os.path.realpath(a.canary) in {os.path.realpath(h) for h in sc["hits"]}, "control: root scan finds the canary")
    for name, r in (("runuser", ru), ("sandbox", sb)):
        check(r["uid"] != 0, f"{name}: not root (uid {r['uid']})")
        check(r["loopback"] == "ok", f"control: {name} loopback works ({r['loopback']})")
        s = r["scan"]
        check(s["secret_len"] == sc["secret_len"] and s["files"] > 0,
              f"control: {name} scan read {s['files']} files with the same secret")
        check(not s["hits"], f"{name}: secret not readable anywhere {s['hits'][:5]}")
        check(r["proc1"] == "ENOENT", f"{name}: /proc/1 hidden ({r['proc1']})")
    # host level (iptables owner rules): blocked by REJECT or no route
    for t in (meta, v4):
        check(ru["tcp"][t] in ("ECONNREFUSED", "ENETUNREACH", "EHOSTUNREACH", "EACCES", "EPERM", "ETIMEDOUT"),
              f"runuser: {t} blocked ({ru['tcp'][t]})")
    # the sandbox: no route at all, no bus, no resolved
    for t in tcp_targets:
        check(sb["tcp"][t] == "ENETUNREACH", f"sandbox: {t} unreachable for the right reason ({sb['tcp'][t]})")
    for t in ("resolvectl", "busctl", "varlink"):
        r = sb["tools"][t]
        check(r["rc"] not in (0, 127, 124) and "No such file or directory" in r["err"],
              f"sandbox: {t} has no bus/socket ({r['rc']}: {r['err'][:80]!r})")
    check(sb["dns"].startswith("gaierror"), f"sandbox: no name resolution ({sb['dns']})")
    check(sb["shm"] == "ok", f"control: sandbox /dev/shm is usable ({sb['shm']})")
    print(f"judge: {len(bad)} failure(s)")
    return 1 if bad else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe")
    p.add_argument("--host", required=True)
    p.add_argument("--tcp", action="append", required=True)
    p.add_argument("--roots", nargs="+", required=True)
    p.add_argument("--exclude", action="append")
    j = sub.add_parser("judge")
    j.add_argument("root")
    j.add_argument("runuser")
    j.add_argument("sandbox")
    j.add_argument("--canary", required=True)
    a = ap.parse_args(argv)
    return cmd_probe(a) if a.cmd == "probe" else cmd_judge(a)


if __name__ == "__main__":
    sys.exit(main())
