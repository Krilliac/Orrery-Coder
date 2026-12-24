"""Standalone companion HTTP server for the Orrery 1B 3D Live Neural Map.

Serves http://127.0.0.1:8789/ without touching or restarting the running
Orrery Command Center on :8788, never allocates GPU VRAM, and periodically
runs the CPU-only mmap extractor whenever a new hourly .pt or milestone export
appears on disk (only when host RAM headroom is healthy).
"""
from __future__ import annotations

import argparse
import ctypes
import json
import mimetypes
import os
import re
import secrets
import sys
import threading
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HIP_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("OMP_NUM_THREADS", "4")

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

_OPS_DIR = Path(__file__).resolve().parent.parent
if str(_OPS_DIR) not in sys.path:
    sys.path.insert(0, str(_OPS_DIR))
import extractor
import http_drain
import overlays

try:  # prompt mode is optional: a deployment without inference.py keeps every other route
    import inference
except Exception as _exc:  # pragma: no cover - reported through /api/prompt/status
    inference = None  # type: ignore[assignment]
    # The page gets the exception type (and the missing module's name); the full text can carry local paths and
    # goes to stderr only.
    print(f"[prompt mode] not available: {type(_exc).__name__}: {_exc}", file=sys.stderr, flush=True)
    _missing = getattr(_exc, "name", None) if isinstance(_exc, ImportError) else None
    _PROMPT_IMPORT_ERROR = type(_exc).__name__ + (f" (module {_missing!r} is missing)" if _missing else "") + "; see the server log"
else:
    _PROMPT_IMPORT_ERROR = ""

RUN_DIR = Path(os.environ.get("ORRERY_RUN_DIR") or Path.cwd()).resolve()
TOK_DIR: Path | None = Path(os.environ["ORRERY_TOK_DIR"]).resolve() if os.environ.get("ORRERY_TOK_DIR") else None
SNAP_DIR = RUN_DIR / "neural_map" / "snapshots"
VENDOR_DIRS: tuple[Path, ...] = (RUN_DIR / "neural_map" / "vendor", APP_DIR / "vendor")
STATUS_URL = os.environ.get("ORRERY_DASHBOARD_STATUS_URL", "http://127.0.0.1:8788/api/status")
ALLOWED_LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")

_LOOPBACK_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_SYNC_LOCK = threading.Lock()
_SYNC_STATE: dict[str, Any] = {"running": False, "last_utc": None, "last_error": None, "count": 0}
CSRF_TOKEN = secrets.token_urlsafe(24)
# Overlay inputs (all optional, all read only): quality-baseline receipts, the shard token histogram, training states.
OVERLAY_OPTS: dict[str, Any] = {"baseline_dir": None, "token_histogram": None, "train_states": [], "fim_rate": 0.0}
EXPORTS_DIR: Path | None = None              # HF exports offered to prompt mode; default <run_dir>/exports
_PROMPT_ENGINE: Any = None
_PROMPT_ENGINE_LOCK = threading.Lock()
PROMPT_MAX_BODY = 262144


def overlay_dir() -> Path:
    """Where overlay sidecars are written and read: always under the run directory, so ``--snapshot-dir`` stays
    read only."""
    return RUN_DIR / "neural_map" / "overlays"


def prompt_engine() -> Any:
    """The process-wide prompt-mode engine (created on first use; it loads no model until a run asks for one)."""
    global _PROMPT_ENGINE
    if inference is None:
        return None
    with _PROMPT_ENGINE_LOCK:
        if _PROMPT_ENGINE is None:
            _PROMPT_ENGINE = inference.PromptEngine(EXPORTS_DIR or RUN_DIR / "exports", free_ram_gb=avail_ram_gb)
        return _PROMPT_ENGINE


def configure_paths(run_dir: Path, tok_dir: Path | None = None, status_url: str | None = None) -> None:
    """Bind server runtime directories strictly to `run_dir` (never mutating the source tree)."""
    global RUN_DIR, TOK_DIR, SNAP_DIR, VENDOR_DIRS, STATUS_URL
    RUN_DIR = Path(run_dir).resolve()
    TOK_DIR = Path(tok_dir).resolve() if tok_dir is not None else None
    SNAP_DIR = RUN_DIR / "neural_map" / "snapshots"
    VENDOR_DIRS = (RUN_DIR / "neural_map" / "vendor", APP_DIR / "vendor")
    if status_url:
        STATUS_URL = status_url


def avail_ram_gb() -> float:
    if sys.platform == "win32":
        import ctypes.wintypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.wintypes.DWORD),
                ("dwMemoryLoad", ctypes.wintypes.DWORD),
                ("ullTotalPhys", ctypes.c_uint64),
                ("ullAvailPhys", ctypes.c_uint64),
                ("ullTotalPageFile", ctypes.c_uint64),
                ("ullAvailPageFile", ctypes.c_uint64),
                ("ullTotalVirtual", ctypes.c_uint64),
                ("ullAvailVirtual", ctypes.c_uint64),
                ("ullAvailExtendedVirtual", ctypes.c_uint64),
            ]

        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(st)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return st.ullAvailPhys / (1024.0 ** 3)
        return 8.0
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("MemAvailable:"):
                    kb = int(line.split()[1])
                    return kb / (1024.0 ** 2)
        except Exception:
            pass
    return 8.0


def _tail_recent_trains(limit: int = 40, *, use_cloud: bool = False) -> list[dict[str, Any]]:
    """Read the latest un-strided train loss entries directly from metrics.jsonl or cloud_metrics.jsonl."""
    mpath = (RUN_DIR / "cloud_relay" / "cloud_metrics.jsonl") if use_cloud else (RUN_DIR / "metrics.jsonl")
    if not mpath.is_file():
        return []
    try:
        size = mpath.stat().st_size
        read_bytes = min(size, 65536)
        with mpath.open("rb") as fh:
            if size > read_bytes:
                fh.seek(size - read_bytes)
            chunk = fh.read().decode("utf-8", errors="replace")
        out: list[dict[str, Any]] = []
        for line in chunk.splitlines():
            if '"event": "train"' not in line and '"event":"train"' not in line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if rec.get("event") == "train" and isinstance(rec.get("loss"), (int, float)):
                out.append({"step": rec.get("step"), "loss": float(rec["loss"]), "grad_norm": rec.get("grad_norm")})
        return out[-limit:]
    except Exception:
        return []


def fetch_live_status() -> dict[str, Any]:
    try:
        with _LOOPBACK_OPENER.open(STATUS_URL, timeout=4) as r:
            raw = json.loads(r.read().decode("utf-8"))
        m = raw.get("metrics") or {}
        gpu = raw.get("main_gpu") or {}
        n1 = raw.get("node1") or {}
        cr = raw.get("cloud_relay") or {}
        mode = raw.get("mode") or m.get("mode") or "local_2gpu"
        is_cloud = mode == "hf_cloud"
        syncs = (m.get("sync_series") or m.get("diloco_syncs") or [])[-8:]
        evals = (m.get("eval_series") or [])[-12:]
        trains = (
            (_tail_recent_trains(40, use_cloud=True) if is_cloud else [])
            or _tail_recent_trains(40, use_cloud=False)
            or (m.get("train_series") or [])[-30:]
        )
        return {
            "ok": True,
            "mode": mode,
            "server_utc": raw.get("server_utc"),
            "step": m.get("step"),
            "global_tokens_committed": m.get("global_tokens_committed"),
            "global_tokens_est": m.get("global_tokens_est"),
            "total_tokens_budget": m.get("total_tokens_budget"),
            "progress_pct": m.get("progress_pct"),
            "loss": m.get("loss"),
            "grad_norm": m.get("grad_norm"),
            "lr_mult": m.get("lr_mult"),
            "phase": m.get("phase"),
            "steady_committed_tok_s": m.get("steady_committed_tok_s"),
            "steady_main_tok_s": m.get("steady_main_tok_s"),
            "steady_node1_tok_s": m.get("steady_node1_tok_s"),
            "node1_share_pct": m.get("node1_share_pct"),
            "diloco_version": m.get("diloco_version"),
            "active_run_peer_lost": m.get("active_run_peer_lost"),
            "last_train_utc": m.get("last_train_utc"),
            "progress_status": m.get("progress_status"),
            "eta_suspended": m.get("eta_suspended"),
            "last_sync_utc": m.get("last_sync_utc"),
            "last_eval": m.get("last_eval"),
            "cloud_relay": {
                "active": bool(cr.get("active")),
                "job_live": bool(cr.get("job_live")),
                "job_id": cr.get("job_id"),
                "job_stage": cr.get("job_stage"),
                "flavor": cr.get("flavor"),
                "gpu_name": cr.get("gpu_name"),
                "burst_index": cr.get("burst_index"),
                "cloud_step": cr.get("cloud_step"),
                "cloud_tokens": cr.get("cloud_tokens"),
                "recent_tok_s": cr.get("recent_tok_s"),
                "tok_per_usd": cr.get("tok_per_usd"),
                "live_spent_usd": cr.get("live_spent_usd"),
                "budget_cap_usd": cr.get("budget_cap_usd"),
                "elapsed_minutes": cr.get("elapsed_minutes"),
                "max_minutes": cr.get("max_minutes"),
                "remote_ckpt_step": (cr.get("remote_latest") or {}).get("step"),
                # Freshness as the bridge reports it: a poll time is not a training time.
                "progress_status": cr.get("progress_status"),
                "progress_status_reason": cr.get("progress_status_reason"),
                "backend_ok": cr.get("backend_ok"),
                "last_poll_at": cr.get("last_poll_at"),
                "last_backend_success_at": cr.get("last_backend_success_at"),
                "last_step_advanced_at": cr.get("last_step_advanced_at"),
                "last_checkpoint_uploaded_at": cr.get("last_checkpoint_uploaded_at"),
                "last_checkpoint_step": cr.get("last_checkpoint_step"),
                "last_eval_at": cr.get("last_eval_at"),
                "last_eval_step": cr.get("last_eval_step"),
            } if cr.get("configured") else None,
            "main_gpu": {
                "name": gpu.get("name"),
                "util_pct": gpu.get("util_pct"),
                "mem_used_mib": gpu.get("mem_used_mib"),
                "mem_total_mib": gpu.get("mem_total_mib"),
                "temp_c": gpu.get("temp_c"),
                "power_w": gpu.get("power_w"),
            },
            "node1": {
                "reachable": n1.get("reachable"),
                "worker_running": n1.get("worker_running"),
                "display_whea_4h": n1.get("display_whea_4h"),
            },
            "recent_syncs": syncs,
            "recent_evals": evals,
            "recent_trains": trains,
            "sync_state": dict(_SYNC_STATE),
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc), "sync_state": dict(_SYNC_STATE)}


def maybe_sync_checkpoints(force: bool = False) -> dict[str, Any]:
    if not _SYNC_LOCK.acquire(blocking=False):
        return {"status": "busy", "sync_state": dict(_SYNC_STATE)}
    try:
        free_gb = avail_ram_gb()
        if free_gb < 3.0 and not force:
            _SYNC_STATE["last_error"] = f"skipped: free RAM {free_gb:.1f}G < 3.0G"
            return {"status": "deferred_low_ram", "free_ram_gb": round(free_gb, 2)}
        _SYNC_STATE["running"] = True
        _SYNC_STATE["last_error"] = None
        idx = extractor.sync_all(RUN_DIR, force=force, tok_dir=TOK_DIR, out_dir=RUN_DIR / "neural_map")
        _SYNC_STATE["last_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        _SYNC_STATE["count"] = idx.get("count", 0)
        if OVERLAY_OPTS["token_histogram"] is not None or OVERLAY_OPTS["train_states"]:
            overlays.sync_overlays(
                RUN_DIR, tok_dir=TOK_DIR, histogram_path=OVERLAY_OPTS["token_histogram"],
                fim_rate=OVERLAY_OPTS["fim_rate"], train_states=OVERLAY_OPTS["train_states"], snapshot_dir=SNAP_DIR,
                overlay_dir=overlay_dir(),
            )
        return {"status": "ok", "count": idx.get("count", 0)}
    except Exception as exc:
        _SYNC_STATE["last_error"] = f"{type(exc).__name__}: {exc}"
        return {"status": "error", "error": _SYNC_STATE["last_error"]}
    finally:
        _SYNC_STATE["running"] = False
        _SYNC_LOCK.release()


def watcher_loop(interval_s: int = 120) -> None:
    while True:
        time.sleep(interval_s)
        try:
            maybe_sync_checkpoints(force=False)
        except Exception:
            pass


class NeuralMapHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
        return  # quiet console

    def _send_bytes(self, body: bytes, content_type: str, status: int = 200, cache_control: str = "no-store") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache_control)
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, obj: Any, status: int = 200) -> None:
        self._send_bytes(json.dumps(obj, separators=(",", ":")).encode("utf-8"), "application/json; charset=utf-8", status)

    def _check_loopback_host(self) -> bool:
        host = (self.headers.get("Host") or "").strip().lower()
        if not host:
            return True
        try:
            parsed = urllib.parse.urlparse(f"http://{host}")
        except ValueError:
            return False
        if parsed.path or parsed.query or parsed.fragment or parsed.username or parsed.password:
            return False
        return (parsed.hostname or "").lower() in ALLOWED_LOOPBACK_HOSTS

    def _drain_body(self) -> None:
        http_drain.drain_request_body(self)

    def _check_csrf(self) -> bool:
        if not self._check_loopback_host():
            return False
        origin = (self.headers.get("Origin") or "").strip()
        if origin:
            try:
                parsed = urllib.parse.urlparse(origin)
            except ValueError:
                return False
            if parsed.scheme.lower() != "http" or (parsed.hostname or "").lower() not in ALLOWED_LOOPBACK_HOSTS:
                return False
        tok = (self.headers.get("X-Orrery-Token") or "").strip()
        return bool(tok) and secrets.compare_digest(tok, CSRF_TOKEN)

    def do_GET(self) -> None:
        if not self._check_loopback_host():
            self._send_json({"error": "forbidden host"}, 403)
            return
        path = self.path.split("?", 1)[0]

        if path == "/favicon.ico":
            self._send_bytes(b"", "image/x-icon", status=204)
            return

        if path in ("/", "/index.html"):
            fp = APP_DIR / "index.html"
            if not fp.is_file():
                self._send_json({"error": "index.html missing"}, 404)
                return
            html = fp.read_text(encoding="utf-8").replace("__ORRERY_CSRF_TOKEN__", CSRF_TOKEN)
            self._send_bytes(html.encode("utf-8"), "text/html; charset=utf-8")
            return

        if path.startswith("/vendor/"):
            name = Path(path[len("/vendor/"):]).name
            fp: Path | None = None
            for vdir in VENDOR_DIRS:
                vroot = vdir.resolve()
                cand = (vroot / name).resolve()
                if cand.is_file() and cand.is_relative_to(vroot):
                    fp = cand
                    break
            if fp is None:
                self._send_json(
                    {
                        "error": f"vendor asset {name!r} not found",
                        "hint": "Place Three.js r160+ three.module.min.js and OrbitControls.js in <run_dir>/neural_map/vendor/ or orrery-zero/ops/neural_map/vendor/ (see orrery-zero/ops/README.md).",
                    },
                    404,
                )
                return
            ctype, _ = mimetypes.guess_type(str(fp))
            if name.endswith(".js"):
                ctype = "application/javascript; charset=utf-8"
            self._send_bytes(fp.read_bytes(), ctype or "application/octet-stream", cache_control="public, max-age=86400")
            return

        if path in ("/anatomy_explorer.mjs", "/model_census.mjs", "/anatomy.css",
                    "/dock_views.mjs", "/dock_views.css", "/layer_profile.mjs", "/layer_profile.css"):
            file = APP_DIR / path[1:]
            if not file.is_file():
                self._send_json({"error": "architecture module missing"}, 404)
                return
            mime = "text/css" if path.endswith(".css") else "application/javascript"
            self._send_bytes(file.read_bytes(), mime + "; charset=utf-8")
            return

        if path == "/prompt_mode.js":
            fp = APP_DIR / "prompt_mode.js"
            if not fp.is_file():
                self._send_json({"error": "prompt_mode.js missing"}, 404)
                return
            self._send_bytes(fp.read_bytes(), "application/javascript; charset=utf-8")
            return

        if path.startswith("/api/prompt/"):
            engine = prompt_engine()
            if engine is None:
                self._send_json({"available": False, "error": f"prompt mode is not available: {_PROMPT_IMPORT_ERROR}"}, 503)
                return
            status, ctype, body = inference.handle_get(engine, path, self.path.partition("?")[2])
            self._send_bytes(body, ctype, status)
            return

        if path == "/api/live":
            self._send_json(fetch_live_status())
            return

        overlay = overlays.handle_get(path, run_dir=RUN_DIR, tok_dir=TOK_DIR, baseline_dir=OVERLAY_OPTS["baseline_dir"],
                                      snapshot_dir=SNAP_DIR, overlay_dir=overlay_dir())
        if overlay is not None:
            self._send_bytes(overlay[2], overlay[1], overlay[0])
            return

        if path == "/api/snapshots":
            idx_path = SNAP_DIR / "index.json"
            if not idx_path.is_file():
                self._send_json({"snapshots": [], "count": 0, "sync_state": dict(_SYNC_STATE)})
                return
            doc = json.loads(idx_path.read_text(encoding="utf-8"))
            doc["sync_state"] = dict(_SYNC_STATE)
            self._send_json(doc)
            return

        if path.startswith("/api/snapshot/"):
            raw_rel = path[len("/api/snapshot/"):]
            if "/" in raw_rel or "\\" in raw_rel or ".." in raw_rel or not re.fullmatch(r"[A-Za-z0-9._-]+", raw_rel):
                self._send_json({"error": "snapshot not found"}, 404)
                return
            if not (raw_rel.endswith(".json") or raw_rel.endswith(".bin")):
                self._send_json({"error": "unsupported file"}, 400)
                return
            sroot_str = os.path.normpath(str(SNAP_DIR.resolve()))
            sroot_prefix = sroot_str if sroot_str.endswith(os.sep) else (sroot_str + os.sep)
            fp_str = os.path.normpath(os.path.join(sroot_str, raw_rel))
            if not fp_str.startswith(sroot_prefix) or not os.path.isfile(fp_str):
                self._send_json({"error": "snapshot not found"}, 404)
                return
            ctype = "application/json; charset=utf-8" if raw_rel.endswith(".json") else "application/octet-stream"
            self._send_bytes(Path(fp_str).read_bytes(), ctype, cache_control="public, max-age=3600")
            return

        if path == "/api/rescan":
            self._send_json({"error": "use POST /api/rescan with X-Orrery-Token"}, 405)
            return

        self._send_json({"error": f"unknown route {path}"}, 404)

    def do_POST(self) -> None:
        if not self._check_csrf():
            self._drain_body()
            self._send_json({"error": "forbidden (invalid host/origin/CSRF token)"}, 403)
            return
        path = self.path.split("?", 1)[0]
        if not path.startswith("/api/prompt/"):
            self._drain_body()
        if path == "/api/rescan":
            threading.Thread(target=maybe_sync_checkpoints, kwargs={"force": False}, daemon=True).start()
            self._send_json({"queued": True, "sync_state": dict(_SYNC_STATE)})
            return
        if path.startswith("/api/prompt/"):
            engine = prompt_engine()
            if engine is None:
                self._drain_body()
                self._send_json({"available": False, "error": f"prompt mode is not available: {_PROMPT_IMPORT_ERROR}"}, 503)
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if length < 0 or length > PROMPT_MAX_BODY:
                self.close_connection = True  # refuse from Content-Length alone, never wait on the body
                self._send_json({"error": f"body must be 0..{PROMPT_MAX_BODY} bytes with a Content-Length"}, 413)
                return
            status, ctype, body = inference.handle_post(engine, path, self.rfile.read(length))
            self._send_bytes(body, ctype, status)
            return
        self._send_json({"error": f"unknown route {path}"}, 404)


def main() -> int:
    ap = argparse.ArgumentParser(description="Orrery 1B 3D Live Neural Map Server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8789)
    ap.add_argument("--run-dir", type=Path, default=RUN_DIR)
    ap.add_argument("--tok-dir", type=Path, default=TOK_DIR)
    ap.add_argument("--status-url", default=STATUS_URL)
    ap.add_argument("--watch-interval", type=int, default=120)
    ap.add_argument("--baseline-dir", type=Path, default=None,
                    help="directory of quality-baseline receipts (<label>.baseline.json) for the benchmark panel")
    ap.add_argument("--token-histogram", type=Path, default=None,
                    help="token_histogram.npy of the training shards; enables the under-trained token scan")
    ap.add_argument("--fim-rate", type=float, default=0.0, help="FIM rate of the run (> 0 treats ids 10-12 as trained)")
    ap.add_argument("--train-state", action="append", default=[], metavar="[ID=]PATH",
                    help="training_state.pt to read optimizer state from (read only, mmap); repeatable")
    ap.add_argument("--snapshot-dir", type=Path, default=None,
                    help="serve snapshots from this directory instead of <run-dir>/neural_map/snapshots (read only; "
                         "the extractor still writes under --run-dir)")
    ap.add_argument("--exports-dir", type=Path, default=None,
                    help="HF exports offered to prompt mode (default <run-dir>/exports)")
    args = ap.parse_args()

    if args.host not in ALLOWED_LOOPBACK_HOSTS:
        raise SystemExit(f"REFUSING non-loopback --host {args.host!r}; allowed: {ALLOWED_LOOPBACK_HOSTS}")

    configure_paths(args.run_dir, tok_dir=args.tok_dir, status_url=args.status_url)
    OVERLAY_OPTS.update(
        baseline_dir=args.baseline_dir.resolve() if args.baseline_dir else None,
        token_histogram=args.token_histogram.resolve() if args.token_histogram else None,
        fim_rate=float(args.fim_rate),
        train_states=[overlays._parse_state_arg(s) for s in args.train_state],
    )
    global SNAP_DIR, EXPORTS_DIR
    if args.snapshot_dir is not None:
        SNAP_DIR = Path(args.snapshot_dir).resolve()
    if args.exports_dir is not None:
        EXPORTS_DIR = Path(args.exports_dir).resolve()

    idx_path = SNAP_DIR / "index.json"
    if idx_path.is_file():
        try:
            _SYNC_STATE["count"] = json.loads(idx_path.read_text(encoding="utf-8")).get("count", 0)
        except Exception:
            pass
    threading.Thread(target=watcher_loop, args=(args.watch_interval,), daemon=True).start()
    srv = ThreadingHTTPServer((args.host, args.port), NeuralMapHandler)
    print(f"ORRERY_NEURAL_MAP_READY http://{args.host}:{args.port}/ (snapshots={_SYNC_STATE['count']}, run_dir={RUN_DIR})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
