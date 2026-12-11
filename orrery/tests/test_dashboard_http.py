"""HTTP-level tests for the Command Center dashboard handler: rejections must reply cleanly and promptly."""
from __future__ import annotations

import http.client
import importlib.util
import json
import socket
import sys
import subprocess
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
OPS_ROOT = REPO_ROOT / "orrery-zero" / "ops"


def _load_dashboard():
    spec = importlib.util.spec_from_file_location("ops_dashboard_server_http", str(OPS_ROOT / "dashboard" / "server.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ops_dashboard_server_http"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture()
def dashboard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    mod = _load_dashboard()
    monkeypatch.setattr(mod.CommandCenterState, "refresh_node1_async", lambda self, force=False: None)
    state = mod.CommandCenterState(tmp_path, 0)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), mod.make_handler(state))
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        yield state, httpd.server_address[1]
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_bad_csrf_post_with_unread_32k_body_gets_clean_403(dashboard) -> None:
    _state, port = dashboard
    payload = b"x" * (32 * 1024)
    for _ in range(50):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request("POST", "/api/cloud/refresh", body=payload, headers={"X-Orrery-Token": "wrong"})
            r = conn.getresponse()
            r.read()
            assert r.status == 403
        finally:
            conn.close()


def test_oversize_declared_body_without_sending_it_replies_promptly(dashboard) -> None:
    state, port = dashboard
    req = (
        "POST /api/nonexistent HTTP/1.1\r\nHost: 127.0.0.1\r\n"
        f"X-Orrery-Token: {state.csrf_token}\r\nContent-Length: 1000001\r\n\r\n"
    ).encode("ascii")
    with socket.create_connection(("127.0.0.1", port), timeout=8) as s:
        s.sendall(req)
        t0 = time.monotonic()
        first = s.recv(4096)
        assert time.monotonic() - t0 < 5.0
        assert first.startswith(b"HTTP/1.")
        assert b" 404 " in first.split(b"\r\n", 1)[0]


def _forbid_ssh(*_args, **_kwargs):
    raise AssertionError("ssh must not be started when ORRERY_NODE1_SSH_HOST is not configured")


def _post_json(port: int, token: str, path: str, body: dict) -> tuple[int, dict]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=8)
    try:
        conn.request(
            "POST", path, body=json.dumps(body).encode("utf-8"),
            headers={"X-Orrery-Token": token, "Content-Type": "application/json"},
        )
        r = conn.getresponse()
        return r.status, json.loads(r.read().decode("utf-8"))
    finally:
        conn.close()


@pytest.mark.parametrize("host", ["", "bad host; rm -rf"])
def test_node1_without_ssh_host_is_unconfigured_not_unreachable(dashboard, monkeypatch: pytest.MonkeyPatch, host: str) -> None:
    state, _port = dashboard
    mod = sys.modules["ops_dashboard_server_http"]
    monkeypatch.setattr(mod, "DEFAULT_NODE1_SSH_HOST", host)
    monkeypatch.setattr(mod.subprocess, "run", _forbid_ssh)
    monkeypatch.setattr(mod.subprocess, "Popen", _forbid_ssh)

    data = state._poll_node1_sync()
    assert data["status"] == "unconfigured"
    assert data["reachable"] is False and data["worker_running"] is False
    assert "ssh_err" not in data
    assert data["status_detail"].startswith("Node1 status not configured:")
    assert "ORRERY_NODE1_SSH_HOST" in data["status_detail"] and "start_dashboard.ps1" in data["status_detail"]
    # The poll result is what /api/status hands to the card.
    assert state._node1_cache["data"]["status"] == "unconfigured"


@pytest.mark.parametrize("action", ["start", "stop", "restart", "health"])
def test_node1_controls_say_unconfigured_over_http(dashboard, monkeypatch: pytest.MonkeyPatch, action: str) -> None:
    state, port = dashboard
    mod = sys.modules["ops_dashboard_server_http"]
    monkeypatch.setattr(mod, "DEFAULT_NODE1_SSH_HOST", "")
    monkeypatch.setattr(mod.subprocess, "run", _forbid_ssh)
    monkeypatch.setattr(mod.subprocess, "Popen", _forbid_ssh)

    status, body = _post_json(port, state.csrf_token, "/api/control/node1", {"action": action})
    assert status == 200
    assert body["ok"] is False
    assert body["status"] == "unconfigured"
    assert body["error"].startswith("Node1 status not configured: set ORRERY_NODE1_SSH_HOST")
    assert "unreachable" not in body["error"].lower()


def test_configured_node1_that_does_not_answer_is_unreachable(dashboard, monkeypatch: pytest.MonkeyPatch) -> None:
    state, _port = dashboard
    mod = sys.modules["ops_dashboard_server_http"]
    monkeypatch.setattr(mod, "DEFAULT_NODE1_SSH_HOST", "node1.test.invalid")
    calls: list[list[str]] = []

    def fake_run(cmd, **_kwargs):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 255, stdout="", stderr="ssh: connect to host node1.test.invalid port 22: timed out")

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    data = state._poll_node1_sync()
    assert len(calls) == 1 and calls[0][0] == "ssh" and "node1.test.invalid" in calls[0]
    assert data["status"] == "unreachable"
    assert data["reachable"] is False
    assert "timed out" in data["ssh_err"]
    assert "status_detail" not in data

    def fake_run_ok(cmd, **_kwargs):
        out = json.dumps({"worker_running": True, "free_ram_gb": 20.5, "total_ram_gb": 31.9, "display_whea_4h": 0})
        return subprocess.CompletedProcess(cmd, 0, stdout=out + "\n", stderr="")

    monkeypatch.setattr(mod.subprocess, "run", fake_run_ok)
    data = state._poll_node1_sync()
    assert data["status"] == "ok"
    assert data["reachable"] is True and data["worker_running"] is True
