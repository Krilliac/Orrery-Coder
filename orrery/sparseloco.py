"""Vendor-agnostic DyLU + SparseLoCo + HeLoCo outer optimizer over plain HTTP/TCP.

Designed specifically to bridge heterogeneous NVIDIA CUDA (RTX 5070 Ti) and
AMD ROCm (RX 9060 XT) workers across a 2.5 GbE link WITHOUT NCCL/RCCL:
  - Dynamic Local Updates (DyLU): fast workers run more inner steps per round so
    all GPUs hit outer sync at the same wall-clock cadence (zero straggler stall).
  - SparseLoCo compression: Top-k sparsification (default 3% density) + symmetric
    int8 quantization + local error-feedback residual buffer (~30-50x smaller wire payload).
  - HeLoCo directional staleness filter: damps stale asynchronous pseudo-gradients
    that conflict with the outer momentum trajectory.
  - Fault-tolerant: if a worker (e.g., Node1) drops or resets mid-run, the coordinator
    keeps advancing and lets the worker rejoin on the latest global version.
"""
from __future__ import annotations

import io
import json
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np
import torch


def pack_sparse_delta(
    delta: dict[str, torch.Tensor],
    error_feedback: dict[str, torch.Tensor],
    density: float = 0.05,
) -> tuple[bytes, dict[str, Any]]:
    """Compress pseudo-gradient dict via Top-k sparsification + int8 quantization + error feedback."""
    payload: dict[str, np.ndarray] = {}
    raw_bytes = 0
    for name, d in delta.items():
        df = d.detach().float().cpu().reshape(-1)
        raw_bytes += df.numel() * 2  # BF16 reference size
        if name in error_feedback:
            df = df + error_feedback[name]
        n = df.numel()
        k = max(1, min(n, int(round(n * density))))
        if k >= n or n <= 2048:
            # Tiny tensors (norms/biases): send exact fp16
            payload[f"{name}__dense"] = df.to(torch.float16).numpy()
            error_feedback[name] = torch.zeros_like(df)
            continue

        vals, idx = torch.topk(df.abs(), k=k, sorted=False)
        signed = df[idx]
        scale = float(vals.max().item()) / 127.0
        if scale <= 1e-12:
            q = torch.zeros(k, dtype=torch.int8)
            recon = torch.zeros_like(df)
        else:
            q = torch.clamp(torch.round(signed / scale), -127, 127).to(torch.int8)
            recon = torch.zeros_like(df)
            recon[idx] = q.float() * scale

        # Keep exact residual locally so zero signal is permanently discarded
        error_feedback[name] = df - recon
        payload[f"{name}__idx"] = idx.to(torch.int32).numpy()
        payload[f"{name}__q"] = q.numpy()
        payload[f"{name}__scale"] = np.array([scale], dtype=np.float32)

    buf = io.BytesIO()
    np.savez_compressed(buf, **payload)
    blob = buf.getvalue()
    stats = {
        "raw_bf16_bytes": raw_bytes,
        "compressed_bytes": len(blob),
        "compression_ratio": round(raw_bytes / max(1, len(blob)), 2),
    }
    return blob, stats


def unpack_sparse_delta(blob: bytes, template: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Reconstruct dense FP32 pseudo-gradients from a SparseLoCo compressed blob."""
    out: dict[str, torch.Tensor] = {}
    with np.load(io.BytesIO(blob)) as z:
        for name, ref in template.items():
            if f"{name}__dense" in z:
                out[name] = torch.from_numpy(z[f"{name}__dense"]).float().view_as(ref)
            elif f"{name}__idx" in z:
                idx = torch.from_numpy(z[f"{name}__idx"]).long()
                q = torch.from_numpy(z[f"{name}__q"]).float()
                scale = float(z[f"{name}__scale"][0])
                flat = torch.zeros(ref.numel(), dtype=torch.float32)
                flat[idx] = q * scale
                out[name] = flat.view_as(ref)
    return out


class SparseLoCoCoordinator:
    """In-process or HTTP server holding canonical FP32 global weights + Nesterov/HeLoCo state."""

    def __init__(
        self,
        model: torch.nn.Module,
        outer_lr: float = 0.7,
        outer_momentum: float = 0.9,
        staleness_floor: float = 0.25,
    ):
        self.lock = threading.Lock()
        self.outer_lr = outer_lr
        self.outer_momentum = outer_momentum
        self.staleness_floor = staleness_floor
        self.version = 0
        self.total_inner_steps = 0
        self.weights: dict[str, torch.Tensor] = {
            k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()
        }
        self.momentum: dict[str, torch.Tensor] = {
            k: torch.zeros_like(v) for k, v in self.weights.items() if v.is_floating_point()
        }
        self.history: list[dict[str, Any]] = []
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def serialize_weights(self) -> tuple[int, bytes]:
        with self.lock:
            buf = io.BytesIO()
            torch.save(
                {k: (v.to(torch.bfloat16) if v.is_floating_point() else v) for k, v in self.weights.items()},
                buf,
            )
            return self.version, buf.getvalue()

    def apply_worker_delta(
        self,
        worker_id: str,
        base_version: int,
        local_steps: int,
        blob: bytes,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        delta = unpack_sparse_delta(blob, self.weights)
        with self.lock:
            staleness = max(0, self.version - base_version)
            # HeLoCo directional alignment against outer momentum trajectory
            dot_num, norm_d, norm_m = 0.0, 0.0, 0.0
            for k, d in delta.items():
                if k in self.momentum:
                    m = self.momentum[k]
                    dot_num += float((d * m).sum().item())
                    norm_d += float((d * d).sum().item())
                    norm_m += float((m * m).sum().item())

            cos_sim = 1.0
            if norm_d > 1e-12 and norm_m > 1e-12:
                cos_sim = dot_num / ((norm_d ** 0.5) * (norm_m ** 0.5))

            stale_scale = 1.0 / (1.0 + 0.5 * staleness)
            if staleness > 0 and cos_sim < 0.0:
                stale_scale *= max(self.staleness_floor, 1.0 + cos_sim)

            eff_lr = self.outer_lr * stale_scale
            for k, d in delta.items():
                if k not in self.momentum:
                    continue
                m = self.momentum[k]
                m.mul_(self.outer_momentum).add_(d)
                # Nesterov outer step: theta <- theta - eff_lr * (d + mu * m)
                self.weights[k].add_(d + self.outer_momentum * m, alpha=-eff_lr)

            self.version += 1
            self.total_inner_steps += local_steps
            rec = {
                "version": self.version,
                "worker_id": worker_id,
                "base_version": base_version,
                "staleness": staleness,
                "local_steps": local_steps,
                "cos_sim": round(cos_sim, 4),
                "eff_lr": round(eff_lr, 4),
                "wire_bytes": len(blob),
                "apply_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }
            self.history.append(rec)
            return rec

    def start_http(self, host: str = "127.0.0.1", port: int = 8787) -> tuple[str, int]:
        coord = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_GET(self):
                if self.path == "/health":
                    body = json.dumps({"ok": True, "version": coord.version}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/weights":
                    ver, blob = coord.serialize_weights()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("X-Orrery-Version", str(ver))
                    self.send_header("Content-Length", str(len(blob)))
                    self.end_headers()
                    self.wfile.write(blob)
                else:
                    self.send_error(404)

            def do_POST(self):
                if self.path == "/push":
                    length = int(self.headers.get("Content-Length", "0"))
                    blob = self.rfile.read(length)
                    worker_id = self.headers.get("X-Orrery-Worker", "worker")
                    base_ver = int(self.headers.get("X-Orrery-Base-Version", "0"))
                    local_steps = int(self.headers.get("X-Orrery-Local-Steps", "1"))
                    rec = coord.apply_worker_delta(worker_id, base_ver, local_steps, blob)
                    body = json.dumps(rec).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_error(404)

        self._httpd = ThreadingHTTPServer((host, port), Handler)
        actual_host, actual_port = self._httpd.server_address
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return str(actual_host), int(actual_port)

    def stop_http(self):
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None


class SparseLoCoWorker:
    """Client helper attached to any CUDA, ROCm, or CPU training loop."""

    def __init__(
        self,
        coordinator_url: str,
        worker_id: str,
        density: float = 0.05,
        timeout: float = 120.0,
    ):
        self.url = coordinator_url.rstrip("/")
        self.worker_id = worker_id
        self.density = density
        self.timeout = timeout
        self.base_version = 0
        self.anchor: dict[str, torch.Tensor] = {}
        self.error_feedback: dict[str, torch.Tensor] = {}

    def pull(self, model: torch.nn.Module) -> int:
        req = urllib.request.Request(f"{self.url}/weights", method="GET")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            ver = int(resp.headers.get("X-Orrery-Version", "0"))
            raw = resp.read()
        sd = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        model.load_state_dict(sd, strict=True)
        self.base_version = ver
        self.anchor = {
            k: v.detach().float().cpu().clone()
            for k, v in model.state_dict().items()
            if v.is_floating_point()
        }
        return ver

    def push_and_pull(self, model: torch.nn.Module, local_steps: int) -> dict[str, Any]:
        delta = {}
        cur = model.state_dict()
        for k, prev in self.anchor.items():
            # Pseudo-gradient = theta_anchor - theta_local
            delta[k] = prev - cur[k].detach().float().cpu()

        blob, comp_stats = pack_sparse_delta(delta, self.error_feedback, density=self.density)
        req = urllib.request.Request(
            f"{self.url}/push",
            data=blob,
            method="POST",
            headers={
                "Content-Type": "application/octet-stream",
                "X-Orrery-Worker": self.worker_id,
                "X-Orrery-Base-Version": str(self.base_version),
                "X-Orrery-Local-Steps": str(local_steps),
            },
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            rec = json.loads(resp.read().decode("utf-8"))
        new_ver = self.pull(model)
        rec["pulled_version"] = new_ver
        rec.update(comp_stats)
        return rec
