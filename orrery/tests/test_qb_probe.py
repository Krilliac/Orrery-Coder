"""The judge in orrery-zero/ops/gcp/qb_probe.py: every negative check needs its control and the right failure reason."""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

PROBE = Path(__file__).resolve().parents[2] / "orrery-zero" / "ops" / "gcp" / "qb_probe.py"
spec = importlib.util.spec_from_file_location("qb_probe", PROBE)
qp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qp)

META, V4, V6 = "169.254.169.254:80", "142.250.0.1:443", "[2001:4860::1]:443"
OUT, HOME = "/var/lib/qb/lbl/a/out/quick/a", "/var/lib/qb/lbl/a/home/quick"
EXPECT_RW = [OUT, HOME, "/tmp", "/var/tmp", "/dev/shm", "/dev/mqueue"]
NOENT = {"rc": 1, "err": "Failed to connect: No such file or directory"}


def _good() -> tuple[dict, dict, dict]:
    scan = {"files": 10, "denied": 2, "hits": [], "secret_len": 128}
    root = {"uid": 0, "tools": {t: {"rc": 0, "err": ""} for t in ("resolvectl", "busctl", "varlink")}, "dns": "ok",
            "tcp": {META: "ok", V4: "ok", V6: "ENETUNREACH"}, "loopback": "ok", "proc1": "ok", "shm": "ok", "io_uring": "ok",
            "scan": dict(scan, hits=["/var/lib/qb-secrets/canary"]),
            "sockets": {"seen": 3, "connected": ["/run/dbus/system_bus_socket"]}}
    runuser = {"uid": 1001, "tools": root["tools"], "dns": "ok", "tcp": {META: "ECONNREFUSED", V4: "ECONNREFUSED", V6: "EACCES"},
               "loopback": "ok", "proc1": "ENOENT", "shm": "ok", "io_uring": "EPERM", "scan": dict(scan)}
    sandbox = {"uid": 1001, "tools": {t: dict(NOENT) for t in ("resolvectl", "busctl", "varlink")}, "dns": "gaierror:-3",
               "tcp": {META: "ENETUNREACH", V4: "ENETUNREACH", V6: "ENETUNREACH"}, "loopback": "ok", "proc1": "ENOENT",
               "shm": "ok", "io_uring": "EPERM", "scan": dict(scan), "sockets": {"seen": 0, "connected": []},
               # /run is empty in the unit, so the walk sees nothing there: root's sockets are retried explicitly
               "tried_sockets": {"/run/dbus/system_bus_socket": "ENOENT"},
               "writable": {OUT: 7, HOME: 7, "/tmp": 7, "/var/tmp": 7, "/dev/shm": 30, "/dev/mqueue": 31}}
    return root, runuser, sandbox


def _judge(tmp_path: Path, root: dict, runuser: dict, sandbox: dict, capsys) -> tuple[int, str]:
    paths = []
    for name, d in (("root", root), ("runuser", runuser), ("sandbox", sandbox)):
        p = tmp_path / f"{name}.json"
        p.write_text(json.dumps(d), encoding="utf-8")
        paths.append(str(p))
    rc = qp.main(["judge", *paths, "--canary", "/var/lib/qb-secrets/canary", "--expect-rw", *EXPECT_RW])
    return rc, capsys.readouterr().out


def test_judge_passes_a_clean_set(tmp_path, capsys):
    rc, out = _judge(tmp_path, *_good(), capsys)
    assert rc == 0, out
    assert "judge: 0 failure(s)" in out and "FAIL" not in out
    assert "ok   sandbox: io_uring_setup refused (EPERM; root: ok)" in out


@pytest.mark.parametrize("mutate, reason", [
    (lambda r, u, s: s.update(io_uring="ok"), "sandbox: io_uring_setup refused"),
    (lambda r, u, s: s.update(io_uring="ENOSYS"), "sandbox: io_uring_setup refused"),
    (lambda r, u, s: s["sockets"]["connected"].append("/var/lib/x.sock"), "sandbox: no socket file accepts"),
    (lambda r, u, s: s.pop("sockets"), "sandbox: no socket file accepts"),
    (lambda r, u, s: r["sockets"].update(connected=[]), "control: root connects to socket files"),
    (lambda r, u, s: r.pop("sockets"), "control: root connects to socket files"),
    (lambda r, u, s: s.pop("tried_sockets"), "sockets refused"),
    (lambda r, u, s: s.update(tried_sockets={}), "sockets refused"),
    (lambda r, u, s: s["tried_sockets"].update({"/run/dbus/system_bus_socket": "ok"}), "sockets refused"),
    (lambda r, u, s: s["tried_sockets"].update({"/run/dbus/system_bus_socket": "ETIMEDOUT"}), "sockets refused"),
    (lambda r, u, s: r["sockets"]["connected"].append("/var/lib/x.sock"), "sockets refused"),  # not tried in the unit
    (lambda r, u, s: s["writable"].update({"/var/lib/qb/up": 7}), "writable directories are exactly"),
    (lambda r, u, s: s["writable"].pop("/dev/mqueue"), "writable directories are exactly"),
    (lambda r, u, s: s.pop("writable"), "writable directories are exactly"),
    (lambda r, u, s: s["writable"].update({"/tmp": 1}), "sandbox: /tmp is on the label's own file system"),
    (lambda r, u, s: s["writable"].update({"/var/tmp": 1}), "sandbox: /var/tmp is on the label's own file system"),
])
def test_judge_fails_each_new_check(tmp_path, capsys, mutate, reason):
    root, runuser, sandbox = (copy.deepcopy(x) for x in _good())
    mutate(root, runuser, sandbox)
    rc, out = _judge(tmp_path, root, runuser, sandbox, capsys)
    assert rc == 1
    assert any(line.startswith("FAIL ") and reason in line for line in out.splitlines()), out
