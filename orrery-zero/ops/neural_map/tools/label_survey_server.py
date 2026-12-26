"""Stand-in for the neural-map server, for the label survey (label_survey.mjs) and other private browser checks.

Serves the page and its two scripts from this checkout, three.js and real snapshots from a run directory (opened
read only), the snapshots' overlay sidecars when they exist, and a fixed /api/live. It loads no model, starts no
extraction and writes nothing. Loopback only.

    python label_survey_server.py --run-dir <run dir> --port 18941 [--last 2] [--app <dir with index.html>]

<run dir>/neural_map/ must hold snapshots/ (index.json, <id>.json, <id>.bin) and vendor/ (three.module.min.js,
OrbitControls.js); overlays/ beside snapshots/ is optional. --app serves another copy of the page (an older
commit, for a before / after comparison).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

TYPES = {".js": "text/javascript", ".mjs": "text/javascript", ".json": "application/json", ".html": "text/html; charset=utf-8"}
ALLOWED_LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "[::1]")


def _is_allowed_loopback_host(raw_hosts: list[str] | None, bound_port: int) -> bool:
    if not raw_hosts or len(raw_hosts) != 1:
        return False
    host_hdr = raw_hosts[0].strip().lower()
    if not host_hdr or any(ch.isspace() or ch in "/\\?#@%" for ch in host_hdr):
        return False
    allowed = {
        *(h for h in ALLOWED_LOOPBACK_HOSTS),
        *(f"{h}:{bound_port}" for h in ALLOWED_LOOPBACK_HOSTS),
    }
    return host_hdr in allowed


def make_handler(app: Path, snap: Path, vendor: Path, overlays: Path, entries: list[dict]) -> type[BaseHTTPRequestHandler]:
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    newest = entries[-1] if entries else {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            return

        def send(self, body: bytes, ctype: str = "application/octet-stream", status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def js(self, obj: object, status: int = 200) -> None:
            self.send(json.dumps(obj).encode("utf-8"), "application/json", status)

        def file(self, directory: Path, name: str) -> bool:
            """Sends directory/name when it is a file directly inside directory (no path components)."""
            leaf = Path(name).name
            if not leaf or leaf in (".", "..") or "\x00" in leaf or "/" in leaf or "\\" in leaf or ":" in leaf:
                return False
            root_base = os.path.realpath(str(directory))
            root_prefix = root_base + os.sep
            resolved_str = os.path.realpath(os.path.join(root_base, leaf))
            if not resolved_str.startswith(root_prefix) or os.path.dirname(resolved_str) != root_base:
                return False
            if os.path.isfile(resolved_str):
                fp = Path(resolved_str)
                self.send(fp.read_bytes(), TYPES.get(fp.suffix, "application/octet-stream"))
                return True
            return False

        def _check_host(self) -> bool:
            raw_hosts = self.headers.get_all("Host") if hasattr(self.headers, "get_all") else None
            if raw_hosts is None:
                single = self.headers.get("Host")
                raw_hosts = [single] if single is not None else []
            bound_port = int(self.server.server_address[1])
            return _is_allowed_loopback_host(raw_hosts, bound_port)

        def do_GET(self) -> None:  # noqa: N802 (http.server's name)
            if not self._check_host():
                self.js({"error": "forbidden host"}, 403)
                return
            path = self.path.split("?", 1)[0]
            sync = {"running": False, "last_utc": None, "last_error": None, "count": len(entries)}
            if path == "/":
                self.send((app / "index.html").read_bytes(), TYPES[".html"])
            elif path in ("/prompt_mode.js", "/overlays.mjs"):
                self.send((app / path[1:]).read_bytes(), "text/javascript")
            elif path.startswith("/vendor/"):
                if not self.file(vendor, path):
                    self.js({"error": "vendor asset not found"}, 404)
            elif path == "/api/live":
                # one fixed answer: the step never advances, so no step or sync light starts by itself
                self.js({"ok": True, "mode": "local_2gpu", "step": int(newest.get("step") or 0), "loss": 1.35, "grad_norm": 0.3,
                         "last_train_utc": started, "server_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                         "diloco_version": 1, "phase": "stable", "lr_mult": 1.0,
                         "global_tokens_est": newest.get("global_tokens"), "total_tokens_budget": 15e9, "sync_state": sync})
            elif path == "/api/snapshots":
                self.js({"snapshots": entries, "count": len(entries), "sync_state": sync})
            elif path.startswith("/api/snapshot/"):
                if not self.file(snap, path):
                    self.js({"error": "not found"}, 404)
            elif path.startswith("/api/overlays/snapshot/"):
                if not (overlays.is_dir() and self.file(overlays, Path(path).name + ".json")):
                    self.js({})          # no sidecar: an empty answer, which the page caches
            elif path.startswith("/api/overlays/"):
                self.js({})
            elif path == "/api/prompt/status":
                self.js({"available": False, "reason": "label survey server: prompt mode is not served"})
            else:
                self.js({"error": "not found"}, 404)

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True, help="run directory holding neural_map/snapshots and neural_map/vendor")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--last", type=int, default=2, help="serve only the newest N snapshots (default 2)")
    ap.add_argument("--app", type=Path, default=Path(__file__).resolve().parents[1], help="directory with index.html, prompt_mode.js and overlays.mjs")
    args = ap.parse_args()
    base = args.run_dir.resolve() / "neural_map"
    snap, vendor, overlays = base / "snapshots", base / "vendor", base / "overlays"
    index = json.loads((snap / "index.json").read_text(encoding="utf-8"))
    entries = [e for e in index.get("snapshots", []) if (snap / f"{e.get('id')}.json").is_file()][-max(1, args.last):]
    if not entries:
        raise SystemExit(f"no snapshot of {snap / 'index.json'} has its .json file")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(args.app.resolve(), snap, vendor, overlays, entries))
    print(f"label survey server: http://127.0.0.1:{args.port}/ - {len(entries)} snapshot(s), newest {entries[-1].get('id')}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
