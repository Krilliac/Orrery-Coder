"""Test-only fake llama-server: serves ``POST /completion`` on localhost and records what it was sent."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakeLlamaServer:
    """``content`` is a string or ``callable(prompt_ids) -> str``; ``prompt_n_delta`` skews the reported prompt count
    (negative = the server pretends it reused a cached prefix); ``fields`` picks which count fields are reported."""

    def __init__(self, content="", *, prompt_n_delta: int = 0, fields=("timings.prompt_n",)) -> None:
        self.content = content
        self.prompt_n_delta = prompt_n_delta
        self.fields = tuple(fields)
        self.requests: list[dict] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
                outer.requests.append(body)
                n = len(body["prompt"]) + outer.prompt_n_delta
                text = outer.content(body["prompt"]) if callable(outer.content) else outer.content
                resp: dict = {"content": text}
                if "timings.prompt_n" in outer.fields:
                    resp["timings"] = {"prompt_n": n, "predicted_n": 1}
                if "tokens_evaluated" in outer.fields:
                    resp["tokens_evaluated"] = n
                data = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):  # noqa: N802
                data = b'{"status":"ok"}'
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):  # noqa: D401
                return

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._httpd.server_address[1]}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def __enter__(self) -> "FakeLlamaServer":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(5)
