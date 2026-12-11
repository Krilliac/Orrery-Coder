"""HTTP-level tests for the Command Center dashboard handler: rejections must reply cleanly and promptly."""
from __future__ import annotations

import http.client
import importlib.util
import socket
import sys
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
