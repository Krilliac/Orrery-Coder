"""Vendor-agnostic DyLU + SparseLoCo + HeLoCo outer optimizer over plain HTTP/TCP.

Designed specifically to bridge heterogeneous NVIDIA CUDA (RTX 5070 Ti) and
AMD ROCm (RX 9060 XT) workers across a 2.5 GbE link WITHOUT NCCL/RCCL:
  - Local updates: each worker runs its own number of inner steps between syncs. The count is
    chosen by the caller (``--sync-every``) and only logged here; speed-proportional Dynamic Local
    Updates (DyLU) are not implemented.
  - SparseLoCo compression: Top-k sparsification (default 5% density) + symmetric
    int8 quantization + local error-feedback residual buffer on the push. The pull is the full
    BF16 model.
  - HeLoCo directional staleness filter: damps stale asynchronous pseudo-gradients
    that conflict with the outer momentum trajectory.
  - Fault-tolerant: if a worker (e.g., Node1) drops or resets mid-run, the coordinator
    keeps advancing and lets the worker rejoin on the latest global version.

State-dict keys are canonical on the wire: ``torch.compile`` ``_orig_mod`` segments are stripped on
both sides, so compiled and eager models interoperate. Tensors that share storage (the tied
embedding / LM head) are stored and sent once under their first key.

The HTTP endpoint binds 127.0.0.1 by default and ``/push`` bodies are capped by ``max_push_bytes``. It is plain
HTTP: give the coordinator and every worker the same shared secret (``auth_token=`` or the
``ORRERY_SPARSELOCO_TOKEN`` environment variable) and ``/weights`` and ``/push`` then require it in an
``X-Orrery-Auth`` header while the weights response carries an HMAC the worker verifies before loading it. The secret
authenticates; it does not encrypt, so still only expose the port on a trusted link. With no secret configured,
``/push`` still refuses browser-originated requests (an ``Origin`` header) and any body that is not
``application/octet-stream``.
"""
from __future__ import annotations

import hashlib
import hmac
import io
import json
import logging
import math
import os
import threading
import time
import urllib.request
import zipfile
from collections.abc import Iterable, Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np
import torch

from orrery.checkpointing import clean_state_dict, load_clean_model_state_dict, unwrap_model

_LOGGER = logging.getLogger("orrery.sparseloco")
AUTH_ENV_VAR = "ORRERY_SPARSELOCO_TOKEN"
_AUTH_HEADER = "X-Orrery-Auth"
_MAC_HEADER = "X-Orrery-Weights-MAC"


def _resolve_token(explicit: str | None) -> str | None:
    """The shared secret: the explicit argument, else the environment variable, else None (no authentication)."""
    token = explicit if explicit is not None else os.environ.get(AUTH_ENV_VAR)
    return token if token else None


def _weights_mac(token: str, version: int, blob: bytes) -> str:
    """Hex HMAC-SHA256 binding a /weights body to its version under the shared secret."""
    mac = hmac.new(token.encode("utf-8"), digestmod=hashlib.sha256)
    mac.update(f"{int(version)}\n".encode("ascii"))
    mac.update(blob)
    return mac.hexdigest()


# Bytes of an over-limit /push body that are read and discarded so the client can receive the 413.
_REJECT_DRAIN_BYTES = 1 << 20


def canonical_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """``model.state_dict()`` with ``torch.compile`` ``_orig_mod`` key segments removed (no copies)."""
    return clean_state_dict(unwrap_model(model).state_dict())


def tied_state_aliases(model: torch.nn.Module) -> dict[str, str]:
    """Map each floating-point state key that shares storage with an earlier key to that earlier key.

    Covers the tied token embedding / LM head, which appear under two keys in ``state_dict()``.
    """
    first_by_storage: dict[tuple[Any, ...], str] = {}
    aliases: dict[str, str] = {}
    for key, tensor in canonical_state_dict(model).items():
        if not tensor.is_floating_point() or tensor.numel() == 0:
            continue
        ident = (str(tensor.device), tensor.data_ptr(), tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype)
        primary = first_by_storage.setdefault(ident, key)
        if primary != key:
            aliases[key] = primary
    return aliases


def pack_sparse_delta(
    delta: Mapping[str, torch.Tensor] | Iterable[tuple[str, torch.Tensor]],
    error_feedback: dict[str, torch.Tensor],
    density: float = 0.05,
    new_error_feedback: dict[str, torch.Tensor] | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Compress pseudo-gradients via Top-k sparsification + int8 quantization + error feedback.

    ``delta`` is a mapping or any iterable of ``(name, tensor)`` pairs; an iterator lets the caller produce one
    tensor at a time instead of holding the whole fp32 model delta. The residual of each tensor is written to
    ``new_error_feedback`` when given (``error_feedback`` is then only read, so a failed push can discard the new
    residuals), else back into ``error_feedback`` as before.
    """
    payload: dict[str, np.ndarray] = {}
    raw_bytes = 0
    residuals = error_feedback if new_error_feedback is None else new_error_feedback
    items = delta.items() if isinstance(delta, Mapping) else delta
    for name, d in items:
        df = d.detach().float().cpu().reshape(-1)
        raw_bytes += df.numel() * 2  # BF16 reference size
        if name in error_feedback:
            df = df + error_feedback[name]
        n = df.numel()
        k = max(1, min(n, int(round(n * density))))
        if k >= n or n <= 2048:
            if not torch.isfinite(df).all():
                raise ValueError(f"Non-finite pseudo-gradient delta for tensor {name!r}")
            # Tiny tensors (norms/biases): send exact fp16
            payload[f"{name}__dense"] = df.to(torch.float16).numpy()
            residuals[name] = torch.zeros_like(df)
            continue

        if not torch.isfinite(df).all():
            raise ValueError(f"Non-finite pseudo-gradient delta for tensor {name!r}")
        vals, idx = torch.topk(df.abs(), k=k, sorted=False)
        signed = df[idx]
        scale = float(vals.max().item()) / 127.0
        if not math.isfinite(scale):
            raise ValueError(f"Non-finite scale for tensor {name!r}")
        if scale <= 1e-12:
            q = torch.zeros(k, dtype=torch.int8)
            recon = torch.zeros_like(df)
        else:
            q = torch.clamp(torch.round(signed / scale), -127, 127).to(torch.int8)
            recon = torch.zeros_like(df)
            recon[idx] = q.float() * scale

        # Keep exact residual locally so zero signal is permanently discarded
        residuals[name] = df - recon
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
    """Reconstruct dense FP32 pseudo-gradients from a SparseLoCo compressed blob.

    Strict: every floating-point template tensor must be present, no blob key may fall outside the
    template, and sparse indexes must lie in ``[0, numel)``. An empty or partial delta is an error, never
    a silent no-op.
    """
    out: dict[str, torch.Tensor] = {}
    with np.load(io.BytesIO(blob)) as z:
        known = {
            f"{name}__{suffix}"
            for name, ref in template.items()
            if ref.is_floating_point()
            for suffix in ("dense", "idx", "q", "scale")
        }
        unknown = sorted(set(z.files) - known)
        if unknown:
            raise ValueError(f"Delta blob has keys outside the template: {unknown[:5]}")
        missing: list[str] = []
        for name, ref in template.items():
            if not ref.is_floating_point():
                continue
            if f"{name}__dense" in z:
                out[name] = torch.from_numpy(z[f"{name}__dense"]).float().view_as(ref)
            elif f"{name}__idx" in z:
                idx = torch.from_numpy(z[f"{name}__idx"]).long()
                q = torch.from_numpy(z[f"{name}__q"]).float()
                scale = float(z[f"{name}__scale"][0])
                if idx.numel() != q.numel():
                    raise ValueError(f"Delta tensor {name!r} has {idx.numel()} indexes for {q.numel()} values")
                if idx.numel() and (int(idx.min()) < 0 or int(idx.max()) >= ref.numel()):
                    raise ValueError(f"Delta tensor {name!r} has an index outside [0, {ref.numel()})")
                flat = torch.zeros(ref.numel(), dtype=torch.float32)
                flat[idx] = q * scale
                out[name] = flat.view_as(ref)
            else:
                missing.append(name)
        if missing:
            raise ValueError(f"Delta blob is missing {len(missing)} template tensors: {missing[:5]}")
    if not out:
        raise ValueError("Delta blob holds no tensors")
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
        # Canonical keys (no ``_orig_mod``); tied tensors are held once under their first key.
        self.aliases: dict[str, str] = tied_state_aliases(model)
        self.weights: dict[str, torch.Tensor] = {
            # Floating tensors are held in FP32; integer/bool buffers keep their ORIGINAL dtype so the
            # strict delta check can tell which keys a worker is required to send.
            k: (v.detach().float() if v.is_floating_point() else v.detach()).cpu().clone()
            for k, v in canonical_state_dict(model).items()
            if k not in self.aliases
        }
        self.momentum: dict[str, torch.Tensor] = {
            k: torch.zeros_like(v) for k, v in self.weights.items() if v.is_floating_point()
        }
        self.history: list[dict[str, Any]] = []
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._weights_cache: tuple[int, bytes] | None = None  # (version, blob), dropped when the version advances

    def serialize_weights(self) -> tuple[int, bytes]:
        """``(version, bf16 torch.save blob)``; one build per version, shared by every pull of that version.

        Memory: the cached blob keeps a bf16 copy of the whole model (2 bytes per parameter) in coordinator RAM between
        pulls, until the version advances; before the cache it was a transient per request.
        """
        with self.lock:
            cached = self._weights_cache
            if cached is not None and cached[0] == self.version:
                return cached
            buf = io.BytesIO()
            torch.save(
                {k: (v.to(torch.bfloat16) if v.is_floating_point() else v) for k, v in self.weights.items()},
                buf,
            )
            self._weights_cache = (self.version, buf.getvalue())
            return self._weights_cache

    def apply_worker_delta(
        self,
        worker_id: str,
        base_version: int,
        local_steps: int,
        blob: bytes,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        delta = unpack_sparse_delta(blob, self.weights)
        for k, d in delta.items():
            if not torch.isfinite(d).all():
                raise ValueError(f"Refusing non-finite delta for tensor {k!r} from worker {worker_id!r}")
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
            self._weights_cache = None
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

    def default_max_push_bytes(self) -> int:
        """Upper bound for one honest push: 6 bytes per float element plus per-tensor and fixed slack.

        A sparse entry costs 5 bytes (int32 index + int8 value) and a dense fallback 2 bytes per element.
        """
        floats = [v for v in self.weights.values() if v.is_floating_point()]
        return 6 * sum(v.numel() for v in floats) + 4096 * len(floats) + (1 << 20)

    def start_http(
        self,
        host: str = "127.0.0.1",
        port: int = 8787,
        max_push_bytes: int | None = None,
        auth_token: str | None = None,
    ) -> tuple[str, int]:
        """Serve ``/health``, ``/weights`` and ``/push`` on a daemon thread.

        ``/push`` requests whose ``Content-Length`` is missing, malformed or above ``max_push_bytes``
        (default ``default_max_push_bytes()``) are refused without buffering the body. A ``/push`` that carries an
        ``Origin`` header (a browser) or a Content-Type other than ``application/octet-stream`` is refused too.
        With a shared secret (``auth_token`` or ``ORRERY_SPARSELOCO_TOKEN``) ``/weights`` and ``/push`` also need a
        matching ``X-Orrery-Auth`` header, checked before any body is read, and ``/weights`` carries an HMAC.
        """
        coord = self
        push_limit = int(max_push_bytes) if max_push_bytes is not None else self.default_max_push_bytes()
        if push_limit <= 0:
            raise ValueError(f"max_push_bytes must be > 0, got {push_limit}")
        token = _resolve_token(auth_token)
        if token is None and host not in ("127.0.0.1", "localhost", "::1"):
            _LOGGER.warning(
                "SparseLoCo coordinator is listening on %s without a shared secret: anyone who can reach the port can "
                "read the weights and push deltas. Set %s (or pass auth_token=).",
                host,
                AUTH_ENV_VAR,
            )

        def _authorised(headers) -> bool:
            if token is None:
                return True
            return hmac.compare_digest((headers.get(_AUTH_HEADER) or "").encode("utf-8"), token.encode("utf-8"))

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
                    if not _authorised(self.headers):
                        self.send_error(403, "Missing or invalid X-Orrery-Auth")
                        return
                    ver, blob = coord.serialize_weights()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("X-Orrery-Version", str(ver))
                    if token is not None:
                        self.send_header(_MAC_HEADER, _weights_mac(token, ver, blob))
                    self.send_header("Content-Length", str(len(blob)))
                    self.end_headers()
                    self.wfile.write(blob)
                else:
                    self.send_error(404)

            def _refuse_push(self, code: int, message: str) -> None:
                """Reply to a refused /push: discard a bounded part of the unread body, then drop the connection.

                Closing a socket that still holds unread request bytes makes the OS send a reset, which can destroy
                the reply before the client reads it. The drain is bounded in bytes (``_REJECT_DRAIN_BYTES``) and in
                time (5 s per read), so an unauthenticated client that announces a body and never sends it cannot
                hold the handler thread.
                """
                try:
                    declared = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    declared = 0
                to_drain = max(0, min(declared, _REJECT_DRAIN_BYTES))
                try:
                    self.connection.settimeout(5.0)
                    while to_drain > 0:
                        chunk = self.rfile.read(min(65536, to_drain))
                        if not chunk:
                            break
                        to_drain -= len(chunk)
                except OSError:
                    pass
                self.close_connection = True
                self.send_error(code, message)

            def do_POST(self):
                if self.path == "/push":
                    # Refused before the body is parsed; the connection is dropped so unread bytes cannot be reused.
                    if not _authorised(self.headers):
                        self._refuse_push(403, "Missing or invalid X-Orrery-Auth")
                        return
                    if self.headers.get("Origin") is not None:
                        self._refuse_push(403, "Browser-originated pushes (Origin header) are refused")
                        return
                    content_type = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
                    if content_type != "application/octet-stream":
                        self._refuse_push(415, "Content-Type must be application/octet-stream")
                        return
                    raw_length = self.headers.get("Content-Length")
                    try:
                        length = int(raw_length) if raw_length is not None else -1
                    except ValueError:
                        length = -1
                    if length < 0:
                        self.close_connection = True
                        self.send_error(411 if raw_length is None else 400, "A valid Content-Length is required")
                        return
                    if length > push_limit:
                        # Discard a bounded part of the body so the client can read the reply, then drop the link.
                        self._refuse_push(413, f"Push body of {length} bytes exceeds the {push_limit}-byte limit")
                        return
                    blob = self.rfile.read(length)
                    if len(blob) != length:
                        self.close_connection = True
                        self.send_error(400, f"Truncated /push body: expected {length} bytes, got {len(blob)}")
                        return
                    worker_id = self.headers.get("X-Orrery-Worker", "worker")
                    try:
                        base_ver = int(self.headers.get("X-Orrery-Base-Version", "0"))
                        local_steps = int(self.headers.get("X-Orrery-Local-Steps", "1"))
                    except ValueError:
                        self.send_error(400, "Invalid integer in X-Orrery-Base-Version or X-Orrery-Local-Steps")
                        return
                    if base_ver < 0 or local_steps < 1:
                        self.send_error(400, "X-Orrery-Base-Version must be >= 0 and X-Orrery-Local-Steps must be >= 1")
                        return
                    try:
                        rec = coord.apply_worker_delta(worker_id, base_ver, local_steps, blob)
                    except (ValueError, KeyError, IndexError, EOFError, zipfile.BadZipFile, OSError) as exc:
                        self.send_error(400, f"Invalid delta payload: {exc}")
                        return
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
        auth_token: str | None = None,
    ):
        self.auth_token = _resolve_token(auth_token)
        self.url = coordinator_url.rstrip("/")
        self.worker_id = worker_id
        self.density = density
        self.timeout = timeout
        self.base_version = 0
        self.anchor: dict[str, torch.Tensor] = {}
        self.error_feedback: dict[str, torch.Tensor] = {}

    def pull(self, model: torch.nn.Module) -> int:
        req = urllib.request.Request(f"{self.url}/weights", method="GET")
        if self.auth_token is not None:
            req.add_header(_AUTH_HEADER, self.auth_token)
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            ver = int(resp.headers.get("X-Orrery-Version", "0"))
            mac = resp.headers.get(_MAC_HEADER)
            raw = resp.read()
        if self.auth_token is not None:
            self._verify_weights_mac(self.auth_token, ver, raw, mac)
        sd = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        # The coordinator sends each tied tensor once; fill this model's alias keys from the primary.
        aliases = tied_state_aliases(model)
        for alias, primary in aliases.items():
            if alias not in sd and primary in sd:
                sd[alias] = sd[primary]
        # Canonical keys on the wire: maps onto eager and torch.compile'd (``_orig_mod``) models alike.
        load_clean_model_state_dict(model, sd, strict=True)
        self.base_version = ver
        self.anchor = {
            k: v.detach().float().cpu().clone()
            for k, v in canonical_state_dict(model).items()
            if v.is_floating_point() and k not in aliases
        }
        return ver

    @staticmethod
    def _verify_weights_mac(token: str, version: int, raw: bytes, mac: str | None) -> None:
        """Refuse a /weights body whose HMAC is absent or wrong, before it reaches ``torch.load``."""
        if mac is None or not hmac.compare_digest(mac.encode("ascii", "replace"), _weights_mac(token, version, raw).encode("ascii")):
            raise ValueError("SparseLoCo /weights response failed HMAC verification (wrong secret or tampered in transit)")

    def push_and_pull(self, model: torch.nn.Module, local_steps: int) -> dict[str, Any]:
        if not self.anchor:
            raise RuntimeError("SparseLoCoWorker.pull(model) must be called before push_and_pull(model).")
        cur = canonical_state_dict(model)

        def stream_delta():
            # One fp32 pseudo-gradient tensor at a time (theta_anchor - theta_local), never the whole-model dict.
            for k, prev in self.anchor.items():
                yield k, prev - cur[k].detach().float().cpu()

        # The new residuals go to a separate dict and replace self.error_feedback only after the push succeeded.
        next_error_feedback: dict[str, torch.Tensor] = {}
        blob, comp_stats = pack_sparse_delta(
            stream_delta(), self.error_feedback, density=self.density, new_error_feedback=next_error_feedback
        )
        req = urllib.request.Request(
            f"{self.url}/push",
            data=blob,
            method="POST",
            headers={
                "Content-Type": "application/octet-stream",
                "X-Orrery-Worker": self.worker_id,
                "X-Orrery-Base-Version": str(self.base_version),
                "X-Orrery-Local-Steps": str(local_steps),
                **({_AUTH_HEADER: self.auth_token} if self.auth_token is not None else {}),
            },
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            rec = json.loads(resp.read().decode("utf-8"))
        self.error_feedback = next_error_feedback
        new_ver = self.pull(model)
        rec["pulled_version"] = new_ver
        rec.update(comp_stats)
        return rec
