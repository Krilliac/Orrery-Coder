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

import copy
import functools
import hashlib
import hmac
import io
import json
import logging
import math
import os
import select
import threading
import time
import urllib.request
import zipfile
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np
import torch

from orrery import pp_transport
from orrery.checkpointing import clean_state_dict, load_clean_model_state_dict, unwrap_model
from orrery.muon import resolve_state_dtype, store_state_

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
        if isinstance(local_steps, bool) or local_steps <= 0:
            raise ValueError(f"local_steps must be positive, got {local_steps!r} from worker {worker_id!r}")
        delta = unpack_sparse_delta(blob, self.weights)
        for k, d in delta.items():
            if not torch.isfinite(d).all():
                raise ValueError(f"Refusing non-finite delta for tensor {k!r} from worker {worker_id!r}")
        with self.lock:
            if isinstance(base_version, bool) or base_version < 0 or base_version > self.version:
                raise ValueError(f"Invalid base_version={base_version} (server version={self.version})")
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
                self.weights[k].add_(d, alpha=-eff_lr)
                self.weights[k].add_(m, alpha=-eff_lr * self.outer_momentum)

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


# ----------------------------------------------------------------------------------------------------------------
# Asymmetric DiLoCo / SparseLoCo v2: DCT-64 top-k (u12+int4) push, coupled INT4 (g=64) delta-pull,
# bf16-SR outer momentum, streaming per-tensor apply, and 8-stream pp_transport integration.
# ----------------------------------------------------------------------------------------------------------------

_DILOCO_V2_FORMAT_VERSION = 1
_DCT_MAX_BLOCK = 64
_INT4_MAX_Q = 7
_INT4_BIAS = 7
_INT4_MAX_BIASED = 14
_DEFAULT_SMALL_THRESHOLD = 2048
_DEFAULT_SNAPSHOT_CHUNK_BYTES = 256 << 20
_ACCEPT_ERROR_BACKOFF_S = 0.5
_DILOCO_SR_SEED = 0xD110C0
DEFAULT_DILOCO_HEARTBEAT_TIMEOUT_S = 30.0
DEFAULT_DILOCO_HEARTBEAT_INTERVAL_S = 5.0
DEFAULT_DILOCO_MISSED_HEARTBEATS = 6


def diloco_heartbeat_params(timeout_s: float = DEFAULT_DILOCO_HEARTBEAT_TIMEOUT_S) -> tuple[float, int]:
    """Return ``(heartbeat_interval, missed_heartbeats)`` whose product equals ``timeout_s`` (``missed >= 3``).

    DiLoCo runs alongside multi-GB checkpoint saves and periodic evaluations that can hold the Python GIL
    for >6 s; a 30 s default watchdog avoids spurious snapshot-reconnect loops while still detecting dead peers.
    """
    t = float(timeout_s)
    if not (math.isfinite(t) and t > 0.0):
        raise ValueError(f"diloco heartbeat timeout must be finite > 0, got {timeout_s}")
    missed = 6 if t >= 12.0 else 3
    return (t / float(missed), missed)
_TAG_SNAP = "diloco.snap"
_TAG_PUSH = "diloco.push"
_TAG_PULL = "diloco.pull"
_TAG_SYNC_SOON = "diloco.sync_soon"


@functools.lru_cache(maxsize=32)
def _dct_matrix(block_size: int, device_str: str = "cpu") -> torch.Tensor:
    """Orthonormal 1D DCT-II transform matrix of shape ``[B, B]`` in float32."""
    if block_size < 1 or block_size > _DCT_MAX_BLOCK:
        raise ValueError(f"DCT block_size must be in 1..{_DCT_MAX_BLOCK}, got {block_size}")
    dev = torch.device(device_str)
    n = torch.arange(block_size, dtype=torch.float64)
    k = n.unsqueeze(1)
    mat = torch.cos(math.pi * (2.0 * n + 1.0) * k / (2.0 * block_size))
    mat[0] *= math.sqrt(1.0 / block_size)
    if block_size > 1:
        mat[1:] *= math.sqrt(2.0 / block_size)
    return mat.to(device=dev, dtype=torch.float32).contiguous()


def dct_tile_size_for_shape(
    shape: tuple[int, ...],
    block_size: int = _DCT_MAX_BLOCK,
    small_threshold: int = _DEFAULT_SMALL_THRESHOLD,
) -> int | None:
    """Tile width ``b`` for 2D block-DCT, or ``None`` if the tensor should be sent exact fp32."""
    if block_size < 8 or block_size > _DCT_MAX_BLOCK:
        raise ValueError(f"block_size must be in 8..{_DCT_MAX_BLOCK}, got {block_size}")
    if len(shape) != 2:
        return None
    rows, cols = int(shape[0]), int(shape[1])
    if rows * cols <= small_threshold or min(rows, cols) < 8:
        return None
    m = min(rows, cols)
    if m >= block_size:
        return int(block_size)
    return 1 << (m.bit_length() - 1)


def _pad_and_tile_2d(x: torch.Tensor, tile: int) -> tuple[torch.Tensor, int, int]:
    rows, cols = int(x.shape[0]), int(x.shape[1])
    r_pad = ((rows + tile - 1) // tile) * tile
    c_pad = ((cols + tile - 1) // tile) * tile
    if r_pad != rows or c_pad != cols:
        buf = torch.zeros((r_pad, c_pad), dtype=torch.float32, device=x.device)
        buf[:rows, :cols] = x
    else:
        buf = x
    nr, nc = r_pad // tile, c_pad // tile
    tiles = buf.view(nr, tile, nc, tile).permute(0, 2, 1, 3).reshape(nr * nc, tile, tile)
    return tiles, nr, nc


def _untile_2d(tiles: torch.Tensor, nr: int, nc: int, tile: int, rows: int, cols: int) -> torch.Tensor:
    out = tiles.view(nr, nc, tile, tile).permute(0, 2, 1, 3).reshape(nr * tile, nc * tile)
    return out[:rows, :cols].contiguous()


def quantize_dct_tensor(
    tensor: torch.Tensor,
    *,
    density: float = 0.03,
    block_size: int = _DCT_MAX_BLOCK,
    small_threshold: int = _DEFAULT_SMALL_THRESHOLD,
) -> tuple[dict[str, Any], torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
    """Encode one fp32 tensor via 2D block-DCT + per-tile top-k packed ``uint16`` (12-bit idx + symmetric INT4).

    Small or non-2D tensors (norms, biases, ``value_lam``) stay exact fp32.
    Returns ``(entry_meta, packed_u16, scales_bf16, small_fp32, recon_fp32)``.
    """
    if not (0.0 < float(density) <= 1.0):
        raise ValueError(f"density must be in (0, 1], got {density}")
    x = tensor.detach().float()
    if not torch.isfinite(x).all():
        raise ValueError("Non-finite values in tensor passed to quantize_dct_tensor")
    shape = tuple(int(s) for s in x.shape)
    tile = dct_tile_size_for_shape(shape, block_size=block_size, small_threshold=small_threshold)
    if tile is None:
        flat = x.reshape(-1).contiguous()
        return {"kind": "fp32", "shape": list(shape), "numel": flat.numel()}, None, None, flat, x.clone()

    tiles, nr, nc = _pad_and_tile_2d(x, tile)
    n_tiles = nr * nc
    c_mat = _dct_matrix(tile, str(x.device))
    # Forward orthonormal 2D DCT-II: C @ X_tile @ C^T
    y = torch.matmul(torch.matmul(c_mat, tiles), c_mat.T)
    tile_elems = tile * tile
    k = max(1, min(tile_elems, int(round(tile_elems * float(density)))))
    y_flat = y.reshape(n_tiles, tile_elems)
    vals, idx = torch.topk(y_flat.abs(), k=k, dim=-1, sorted=False)
    signed = torch.gather(y_flat, 1, idx)
    absmax = vals.amax(dim=-1, keepdim=True)
    scales_bf16 = (absmax / float(_INT4_MAX_Q)).to(torch.bfloat16)
    scale_f = scales_bf16.float()
    nz = scale_f > 0.0
    q = torch.where(
        nz,
        torch.clamp(torch.round(signed / scale_f.clamp_min(1e-38)), -_INT4_MAX_Q, _INT4_MAX_Q),
        torch.zeros_like(signed),
    ).to(torch.int32)
    packed_u16 = ((idx.to(torch.int32) << 4) | (q + _INT4_BIAS)).to(torch.uint16).reshape(-1).contiguous()

    recon_flat = torch.zeros_like(y_flat)
    recon_flat.scatter_(1, idx, q.float() * scale_f)
    x_hat_tiles = torch.matmul(torch.matmul(c_mat.T, recon_flat.view(n_tiles, tile, tile)), c_mat)
    recon = _untile_2d(x_hat_tiles, nr, nc, tile, shape[0], shape[1])
    entry = {
        "kind": "dct",
        "shape": list(shape),
        "tile": tile,
        "nr": nr,
        "nc": nc,
        "k": k,
        "packed_len": int(packed_u16.numel()),
        "scale_len": int(n_tiles),
    }
    return entry, packed_u16, scales_bf16.reshape(-1).contiguous(), None, recon


def dequantize_dct_tensor(
    entry: Mapping[str, Any],
    packed_u16: torch.Tensor,
    scales_bf16: torch.Tensor,
    small_fp32: torch.Tensor,
    ref_shape: tuple[int, ...],
) -> torch.Tensor:
    """Decode one tensor encoded by ``quantize_dct_tensor`` into fp32 with strict validation."""
    kind = entry.get("kind")
    shape = tuple(int(s) for s in entry.get("shape", ()))
    if shape != tuple(int(s) for s in ref_shape):
        raise ValueError(f"Shape mismatch: payload has {shape}, template expects {ref_shape}")
    if kind == "fp32":
        off = int(entry["off"])
        length = int(entry["len"])
        if length != math.prod(shape) or off < 0 or off + length > small_fp32.numel():
            raise ValueError(f"Out-of-bounds fp32 slice [{off}:{off + length}] for shape {shape}")
        out = small_fp32[off : off + length].float().reshape(shape).contiguous()
        if not torch.isfinite(out).all():
            raise ValueError("Non-finite values in fp32 delta payload")
        return out
    if kind != "dct":
        raise ValueError(f"Unknown DCT payload entry kind {kind!r}")

    tile = int(entry["tile"])
    nr, nc, k = int(entry["nr"]), int(entry["nc"]), int(entry["k"])
    if not (1 <= tile <= _DCT_MAX_BLOCK) or nr < 1 or nc < 1 or not (1 <= k <= tile * tile):
        raise ValueError(f"Invalid DCT geometry tile={tile}, nr={nr}, nc={nc}, k={k}")
    if nr * tile < shape[0] or nc * tile < shape[1]:
        raise ValueError(f"DCT tile grid ({nr}x{nc} of {tile}) smaller than shape {shape}")
    n_tiles = nr * nc
    p_off, p_len = int(entry["p_off"]), int(entry["p_len"])
    s_off, s_len = int(entry["s_off"]), int(entry["s_len"])
    if p_len != n_tiles * k or s_len != n_tiles:
        raise ValueError(f"Inconsistent DCT slice lengths: p_len={p_len}, s_len={s_len}, n_tiles={n_tiles}, k={k}")
    if p_off < 0 or p_off + p_len > packed_u16.numel() or s_off < 0 or s_off + s_len > scales_bf16.numel():
        raise ValueError("Out-of-bounds DCT packed/scale slice")

    raw_i32 = packed_u16[p_off : p_off + p_len].to(torch.int32).view(n_tiles, k)
    idx = (raw_i32 >> 4) & 0xFFF
    q_u4 = raw_i32 & 0xF
    if int(q_u4.max().item()) > _INT4_MAX_BIASED or int(idx.max().item()) >= tile * tile:
        raise ValueError("Corrupted DCT uint16 entry: quantized nibble or tile index out of range")
    scales = scales_bf16[s_off : s_off + s_len].float().view(n_tiles, 1)
    if not torch.isfinite(scales).all():
        raise ValueError("Non-finite DCT tile scale")

    q_signed = (q_u4 - _INT4_BIAS).float()
    recon_flat = torch.zeros((n_tiles, tile * tile), dtype=torch.float32, device=scales.device)
    recon_flat.scatter_(1, idx.long(), q_signed * scales)
    c_mat = _dct_matrix(tile, str(scales.device))
    x_hat_tiles = torch.matmul(torch.matmul(c_mat.T, recon_flat.view(n_tiles, tile, tile)), c_mat)
    return _untile_2d(x_hat_tiles, nr, nc, tile, shape[0], shape[1])


def quantize_int4_tensor(
    tensor: torch.Tensor,
    *,
    group_size: int = 64,
    small_threshold: int = _DEFAULT_SMALL_THRESHOLD,
) -> tuple[dict[str, Any], torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
    """Encode one fp32 tensor via groupwise symmetric INT4 (2 biased nibbles per ``uint8`` + ``bfloat16`` scales).

    Small or non-2D tensors stay exact fp32.
    Returns ``(entry_meta, packed_u8, scales_bf16, small_fp32, recon_fp32)``.
    """
    if group_size < 2 or group_size % 2 != 0:
        raise ValueError(f"group_size must be an even integer >= 2, got {group_size}")
    x = tensor.detach().float()
    if not torch.isfinite(x).all():
        raise ValueError("Non-finite values in tensor passed to quantize_int4_tensor")
    shape = tuple(int(s) for s in x.shape)
    numel = x.numel()
    if x.ndim < 2 or numel <= small_threshold:
        flat = x.reshape(-1).contiguous()
        return {"kind": "fp32", "shape": list(shape), "numel": numel}, None, None, flat, x.clone()

    flat = x.reshape(-1)
    n_groups = (numel + group_size - 1) // group_size
    n_pad = n_groups * group_size
    if n_pad != numel:
        padded = torch.zeros(n_pad, dtype=torch.float32, device=x.device)
        padded[:numel] = flat
    else:
        padded = flat
    groups = padded.view(n_groups, group_size)
    absmax = groups.abs().amax(dim=-1, keepdim=True)
    scales_bf16 = (absmax / float(_INT4_MAX_Q)).to(torch.bfloat16)
    scale_f = scales_bf16.float()
    nz = scale_f > 0.0
    q = torch.where(
        nz,
        torch.clamp(torch.round(groups / scale_f.clamp_min(1e-38)), -_INT4_MAX_Q, _INT4_MAX_Q),
        torch.zeros_like(groups),
    ).to(torch.int32)
    u4 = (q + _INT4_BIAS).reshape(-1, 2)
    packed_u8 = (u4[:, 0] | (u4[:, 1] << 4)).to(torch.uint8).contiguous()
    recon = (q.float() * scale_f).reshape(-1)[:numel].view(shape).contiguous()
    entry = {
        "kind": "int4",
        "shape": list(shape),
        "group_size": int(group_size),
        "n_groups": int(n_groups),
        "packed_len": int(packed_u8.numel()),
        "scale_len": int(n_groups),
    }
    return entry, packed_u8, scales_bf16.reshape(-1).contiguous(), None, recon


def dequantize_int4_tensor(
    entry: Mapping[str, Any],
    packed_u8: torch.Tensor,
    scales_bf16: torch.Tensor,
    small_fp32: torch.Tensor,
    ref_shape: tuple[int, ...],
) -> torch.Tensor:
    """Decode one tensor encoded by ``quantize_int4_tensor`` into fp32 with strict validation."""
    kind = entry.get("kind")
    shape = tuple(int(s) for s in entry.get("shape", ()))
    if shape != tuple(int(s) for s in ref_shape):
        raise ValueError(f"Shape mismatch: payload has {shape}, template expects {ref_shape}")
    numel = math.prod(shape)
    if kind == "fp32":
        off = int(entry["off"])
        length = int(entry["len"])
        if length != numel or off < 0 or off + length > small_fp32.numel():
            raise ValueError(f"Out-of-bounds fp32 slice [{off}:{off + length}] for shape {shape}")
        out = small_fp32[off : off + length].float().reshape(shape).contiguous()
        if not torch.isfinite(out).all():
            raise ValueError("Non-finite values in fp32 delta payload")
        return out
    if kind != "int4":
        raise ValueError(f"Unknown INT4 payload entry kind {kind!r}")

    group_size = int(entry["group_size"])
    n_groups = int(entry["n_groups"])
    if group_size < 2 or group_size % 2 != 0 or n_groups != (numel + group_size - 1) // group_size:
        raise ValueError(f"Invalid INT4 geometry group_size={group_size}, n_groups={n_groups} for numel={numel}")
    p_off, p_len = int(entry["p_off"]), int(entry["p_len"])
    s_off, s_len = int(entry["s_off"]), int(entry["s_len"])
    expected_packed = (n_groups * group_size) // 2
    if p_len != expected_packed or s_len != n_groups:
        raise ValueError(f"Inconsistent INT4 slice lengths: p_len={p_len}, s_len={s_len}")
    if p_off < 0 or p_off + p_len > packed_u8.numel() or s_off < 0 or s_off + s_len > scales_bf16.numel():
        raise ValueError("Out-of-bounds INT4 packed/scale slice")

    raw = packed_u8[p_off : p_off + p_len].to(torch.int32)
    lo = raw & 0xF
    hi = (raw >> 4) & 0xF
    if int(lo.max().item()) > _INT4_MAX_BIASED or int(hi.max().item()) > _INT4_MAX_BIASED:
        raise ValueError("Corrupted INT4 nibble > 14")
    scales = scales_bf16[s_off : s_off + s_len].float().view(n_groups, 1)
    if not torch.isfinite(scales).all():
        raise ValueError("Non-finite INT4 group scale")
    q_signed = torch.stack((lo - _INT4_BIAS, hi - _INT4_BIAS), dim=-1).reshape(n_groups, group_size).float()
    return (q_signed * scales).reshape(-1)[:numel].view(shape).contiguous()


def _cuda_safe_scratch_bytes(dev: torch.device, os_reserve_bytes: int = 768 * 1024 * 1024) -> int:
    """Bytes safely reusable on ``dev`` from PyTorch's idle cached pool plus OS headroom beyond WDDM reserve."""
    free_b, _ = torch.cuda.mem_get_info(dev)
    cached_free_b = max(0, int(torch.cuda.memory_reserved(dev)) - int(torch.cuda.memory_allocated(dev)))
    return cached_free_b + max(0, int(free_b) - int(os_reserve_bytes))


def _dequant_int4_entry(
    entry: Mapping[str, Any],
    packed_u8: torch.Tensor,
    scales_bf16: torch.Tensor,
    small_fp32: torch.Tensor,
    ref_shape: tuple[int, ...],
    *,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Fast decode of an already-validated INT4 entry onto ``device`` (no redundant host max-check syncs)."""
    kind = entry.get("kind")
    numel = math.prod(ref_shape)
    if kind == "fp32":
        off = int(entry["off"])
        length = int(entry["len"])
        sl = small_fp32[off : off + length]
        if device is not None and sl.device != device:
            sl = sl.to(device=device)
        return sl.float().reshape(ref_shape).contiguous()
    gs = int(entry["group_size"])
    ng = int(entry["n_groups"])
    p_off, p_len = int(entry["p_off"]), int(entry["p_len"])
    s_off, s_len = int(entry["s_off"]), int(entry["s_len"])
    raw = packed_u8[p_off : p_off + p_len]
    sc = scales_bf16[s_off : s_off + s_len]
    if device is not None:
        if raw.device != device:
            raw = raw.to(device=device)
        if sc.device != device:
            sc = sc.to(device=device)
    raw_i = raw.to(torch.int32)
    lo = (raw_i & 0xF) - _INT4_BIAS
    hi = ((raw_i >> 4) & 0xF) - _INT4_BIAS
    q_signed = torch.stack((lo, hi), dim=-1).reshape(ng, gs).float()
    return (q_signed * sc.float().view(ng, 1)).reshape(-1)[:numel].view(ref_shape).contiguous()


def _int4_bundle_norms(
    tensors: Mapping[str, torch.Tensor],
    meta: Mapping[str, Any],
    template: Mapping[str, torch.Tensor],
    *,
    prevalidated: bool = False,
) -> tuple[dict[str, tuple[float, int]], str | None]:
    """Compute exact per-tensor L2 norms directly from packed INT4 nibbles + scales (no full FP32 unpack).

    Returns ``(norms_by_key, nonfinite_key)`` matching ``iter_unpack_int4_delta`` + ``torch.linalg.vector_norm``.
    Validates layout, dtypes, slice bounds, nibbles (<= 14 unless ``prevalidated``), finiteness, and FP32 decode overflow (fail-closed).
    """
    layout = _validate_packed_bundle_layout(meta, template, "int4_g64")
    packed = tensors.get("int4_packed")
    scales = tensors.get("int4_scales")
    small = tensors.get("small_fp32")
    if packed is None or scales is None or small is None:
        raise ValueError("INT4 delta bundle missing required tensors (int4_packed, int4_scales, small_fp32)")
    if packed.dtype != torch.uint8 or scales.dtype != torch.bfloat16 or small.dtype != torch.float32:
        raise ValueError(f"Unexpected INT4 bundle dtypes: {(packed.dtype, scales.dtype, small.dtype)}")
    if not prevalidated and packed.numel():
        if int((packed & 0x0F).max().item()) > _INT4_MAX_BIASED or int((packed >> 4).max().item()) > _INT4_MAX_BIASED:
            raise ValueError("Corrupted INT4 nibble > 14")
    norms: dict[str, tuple[float, int]] = {}
    for entry in layout:
        name = entry["name"]
        ref = template[name]
        if not ref.is_floating_point():
            continue
        ref_shape = tuple(int(s) for s in ref.shape)
        if tuple(int(s) for s in entry.get("shape", ())) != ref_shape:
            raise ValueError(f"Shape mismatch for {name!r}: {entry.get('shape')} vs {ref_shape}")
        numel = math.prod(ref_shape)
        kind = entry.get("kind")
        if kind == "fp32":
            off, length = int(entry["off"]), int(entry["len"])
            if length != numel or off < 0 or off + length > small.numel():
                raise ValueError(f"Out-of-bounds fp32 slice for {name!r}")
            sl = small[off : off + length]
            if length and not torch.isfinite(sl).all():
                return norms, name
            n_k = float(torch.linalg.vector_norm(sl).item())
        elif kind == "int4":
            gs = int(entry["group_size"])
            ng = int(entry["n_groups"])
            if gs < 2 or gs % 2 != 0 or ng != (numel + gs - 1) // gs:
                raise ValueError(f"Invalid INT4 geometry for {name!r}")
            p_off, p_len = int(entry["p_off"]), int(entry["p_len"])
            s_off, s_len = int(entry["s_off"]), int(entry["s_len"])
            if p_len != (ng * gs) // 2 or s_len != ng:
                raise ValueError(f"Inconsistent INT4 slice lengths for {name!r}")
            if p_off < 0 or p_off + p_len > packed.numel() or s_off < 0 or s_off + s_len > scales.numel():
                raise ValueError(f"Out-of-bounds INT4 slice for {name!r}")
            sc = scales[s_off : s_off + s_len]
            if s_len and not torch.isfinite(sc).all():
                return norms, name
            raw_i = packed[p_off : p_off + p_len].to(torch.int16)
            lo = (raw_i & 0xF) - _INT4_BIAS
            hi = ((raw_i >> 4) & 0xF) - _INT4_BIAS
            q = torch.stack((lo, hi), dim=-1).reshape(-1)
            n_pad = ng * gs
            if n_pad != numel:
                q = q.clone()
                q[numel:] = 0
            q_g = q.view(ng, gs)
            sc_f = sc.float()
            # Fail closed if bf16 scale * max |nibble| in a group overflows fp32 (matches dequantize_int4_tensor).
            max_abs_q = q_g.abs().amax(dim=-1).float()
            if not torch.isfinite(sc_f * max_abs_q).all():
                return norms, name
            q_f = q_g.float()
            group_sq = (q_f * q_f).sum(dim=-1, dtype=torch.float64)
            sc_d = sc_f.double()
            t_sq = float((group_sq * (sc_d * sc_d)).sum().item())
            if not math.isfinite(t_sq):
                return norms, name
            n_k = math.sqrt(t_sq)
        else:
            raise ValueError(f"Unknown layout kind {kind!r} for {name!r}")
        if not math.isfinite(n_k):
            return norms, name
        norms[name] = (n_k, int(numel))
    return norms, None


def _store_ef_tensor(
    residuals: dict[str, torch.Tensor],
    name: str,
    res_fp32: torch.Tensor,
    ef_dtype: torch.dtype,
    sr_generator: torch.Generator | None,
) -> None:
    if ef_dtype == torch.float32:
        residuals[name] = res_fp32.cpu().contiguous()
        return
    dst = torch.empty(res_fp32.shape, dtype=ef_dtype, device="cpu")
    store_state_(dst, res_fp32.cpu(), sr_generator)
    residuals[name] = dst


def pack_dct_delta(
    delta: Mapping[str, torch.Tensor] | Iterable[tuple[str, torch.Tensor]],
    error_feedback: dict[str, torch.Tensor] | None = None,
    *,
    density: float = 0.03,
    block_size: int = _DCT_MAX_BLOCK,
    small_threshold: int = _DEFAULT_SMALL_THRESHOLD,
    ef_dtype: str | torch.dtype = "bf16",
    new_error_feedback: dict[str, torch.Tensor] | None = None,
    sr_generator: torch.Generator | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Compress streamed pseudo-gradients via 2D DCT-64 top-k (packed ``uint16``) + optional error feedback.

    Produces a compact 3-tensor wire bundle ``{"dct_packed", "dct_scales", "small_fp32"}`` plus JSON ``meta``
    ready for ``pp_transport.Channel.send`` without pickle or zlib overhead. Residual updates are staged and
    committed atomically only after every tensor packs cleanly.
    """
    ef_dt = resolve_state_dtype(ef_dtype)
    target_ef = error_feedback if new_error_feedback is None else new_error_feedback
    staged_ef: dict[str, torch.Tensor] | None = {} if target_ef is not None else None
    items = delta.items() if isinstance(delta, Mapping) else delta

    packed_parts: list[torch.Tensor] = []
    scale_parts: list[torch.Tensor] = []
    small_parts: list[torch.Tensor] = []
    layout: list[dict[str, Any]] = []
    p_off = s_off = f_off = 0
    raw_bf16_bytes = 0

    for name, d in items:
        df = d.detach().float().cpu()
        raw_bf16_bytes += df.numel() * 2
        if error_feedback is not None and name in error_feedback:
            df = df + error_feedback[name].float()
        entry, packed, scales, small, recon = quantize_dct_tensor(
            df, density=density, block_size=block_size, small_threshold=small_threshold
        )
        if staged_ef is not None:
            _store_ef_tensor(staged_ef, name, df - recon, ef_dt, sr_generator)
        entry["name"] = name
        if entry["kind"] == "dct":
            assert packed is not None and scales is not None
            entry["p_off"] = p_off
            entry["p_len"] = int(packed.numel())
            entry["s_off"] = s_off
            entry["s_len"] = int(scales.numel())
            p_off += entry["p_len"]
            s_off += entry["s_len"]
            packed_parts.append(packed)
            scale_parts.append(scales)
        else:
            assert small is not None
            entry["off"] = f_off
            entry["len"] = int(small.numel())
            f_off += entry["len"]
            small_parts.append(small)
        layout.append(entry)

    if target_ef is not None and staged_ef is not None:
        target_ef.update(staged_ef)

    tensors = {
        "dct_packed": torch.cat(packed_parts) if packed_parts else torch.empty(0, dtype=torch.uint16),
        "dct_scales": torch.cat(scale_parts) if scale_parts else torch.empty(0, dtype=torch.bfloat16),
        "small_fp32": torch.cat(small_parts) if small_parts else torch.empty(0, dtype=torch.float32),
    }
    wire_bytes = sum(t.numel() * t.element_size() for t in tensors.values())
    meta = {
        "codec": "dct64_int4",
        "density": float(density),
        "block_size": int(block_size),
        "layout": layout,
        "raw_bf16_bytes": raw_bf16_bytes,
        "wire_bytes": wire_bytes,
        "compression_ratio": round(raw_bf16_bytes / max(1, wire_bytes), 2),
    }
    return tensors, meta


def _validate_packed_bundle_layout(
    meta: Mapping[str, Any],
    template: Mapping[str, torch.Tensor],
    expected_codec: str,
) -> list[dict[str, Any]]:
    if meta.get("codec") != expected_codec:
        raise ValueError(f"Expected codec {expected_codec!r}, got {meta.get('codec')!r}")
    layout = meta.get("layout")
    if not isinstance(layout, list) or not layout:
        raise ValueError("Compressed delta payload has an empty or malformed layout")
    float_keys = {k for k, v in template.items() if v.is_floating_point()}
    seen: set[str] = set()
    for entry in layout:
        if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
            raise ValueError("Malformed layout entry in compressed delta payload")
        name = entry["name"]
        if name not in float_keys:
            raise ValueError(f"Delta payload key {name!r} is not a floating-point template parameter")
        if name in seen:
            raise ValueError(f"Duplicate delta payload key {name!r}")
        seen.add(name)
    missing = sorted(float_keys - seen)
    if missing:
        raise ValueError(f"Delta payload is missing {len(missing)} template tensor(s): {missing[:5]}")
    return layout


def validate_dct_delta_bundle(
    tensors: Mapping[str, torch.Tensor],
    meta: Mapping[str, Any],
    template: Mapping[str, torch.Tensor],
) -> list[dict[str, Any]]:
    """Pre-validate a DCT delta bundle on compact tensors before any state mutation."""
    layout = _validate_packed_bundle_layout(meta, template, "dct64_int4")
    packed = tensors.get("dct_packed")
    scales = tensors.get("dct_scales")
    small = tensors.get("small_fp32")
    if packed is None or scales is None or small is None:
        raise ValueError("DCT delta bundle missing required tensors (dct_packed, dct_scales, small_fp32)")
    if packed.dtype != torch.uint16 or scales.dtype != torch.bfloat16 or small.dtype != torch.float32:
        raise ValueError(f"Unexpected DCT bundle dtypes: {(packed.dtype, scales.dtype, small.dtype)}")
    if scales.numel() and not torch.isfinite(scales).all():
        raise ValueError("Non-finite scale in DCT delta bundle")
    if small.numel() and not torch.isfinite(small).all():
        raise ValueError("Non-finite value in small_fp32 delta bundle")
    if packed.numel():
        raw_i32 = packed.to(torch.int32)
        if int((raw_i32 & 0xF).max().item()) > _INT4_MAX_BIASED:
            raise ValueError("Corrupted INT4 nibble in dct_packed")
    for entry in layout:
        name = entry["name"]
        ref_shape = tuple(int(s) for s in template[name].shape)
        if tuple(int(s) for s in entry.get("shape", ())) != ref_shape:
            raise ValueError(f"Shape mismatch for {name!r}: {entry.get('shape')} vs {ref_shape}")
        if entry.get("kind") == "dct":
            tile = int(entry["tile"])
            nr, nc, k = int(entry["nr"]), int(entry["nc"]), int(entry["k"])
            if not (1 <= tile <= _DCT_MAX_BLOCK) or nr < 1 or nc < 1 or not (1 <= k <= tile * tile):
                raise ValueError(f"Invalid DCT geometry for {name!r}")
            p_off, p_len = int(entry["p_off"]), int(entry["p_len"])
            s_off, s_len = int(entry["s_off"]), int(entry["s_len"])
            if p_len != nr * nc * k or s_len != nr * nc:
                raise ValueError(f"Inconsistent DCT slice lengths for {name!r}")
            if p_off < 0 or p_off + p_len > packed.numel() or s_off < 0 or s_off + s_len > scales.numel():
                raise ValueError(f"Out-of-bounds DCT slice for {name!r}")
            if p_len:
                idx_max = int(((packed[p_off : p_off + p_len].to(torch.int32) >> 4) & 0xFFF).max().item())
                if idx_max >= tile * tile:
                    raise ValueError(f"Out-of-range DCT tile index {idx_max} >= {tile * tile} for {name!r}")
        elif entry.get("kind") == "fp32":
            off, length = int(entry["off"]), int(entry["len"])
            if length != math.prod(ref_shape) or off < 0 or off + length > small.numel():
                raise ValueError(f"Out-of-bounds fp32 slice for {name!r}")
        else:
            raise ValueError(f"Unknown layout kind {entry.get('kind')!r} for {name!r}")
    return layout


def iter_unpack_dct_delta(
    tensors: Mapping[str, torch.Tensor],
    meta: Mapping[str, Any],
    template: Mapping[str, torch.Tensor],
) -> Iterator[tuple[str, torch.Tensor]]:
    """Validate eagerly, then stream-decode a DCT delta bundle one fp32 tensor at a time (O(largest tensor) RAM)."""
    layout = validate_dct_delta_bundle(tensors, meta, template)
    packed = tensors["dct_packed"]
    scales = tensors["dct_scales"]
    small = tensors["small_fp32"]

    def _gen() -> Iterator[tuple[str, torch.Tensor]]:
        for entry in layout:
            name = entry["name"]
            yield name, dequantize_dct_tensor(entry, packed, scales, small, tuple(template[name].shape))

    return _gen()


def pack_int4_delta(
    delta: Mapping[str, torch.Tensor] | Iterable[tuple[str, torch.Tensor]],
    error_feedback: dict[str, torch.Tensor] | None = None,
    *,
    group_size: int = 64,
    small_threshold: int = _DEFAULT_SMALL_THRESHOLD,
    ef_dtype: str | torch.dtype = "bf16",
    new_error_feedback: dict[str, torch.Tensor] | None = None,
    sr_generator: torch.Generator | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Compress streamed deltas via groupwise symmetric INT4 (g=64) + optional error feedback (atomic EF commit)."""
    ef_dt = resolve_state_dtype(ef_dtype)
    target_ef = error_feedback if new_error_feedback is None else new_error_feedback
    staged_ef: dict[str, torch.Tensor] | None = {} if target_ef is not None else None
    items = delta.items() if isinstance(delta, Mapping) else delta

    packed_parts: list[torch.Tensor] = []
    scale_parts: list[torch.Tensor] = []
    small_parts: list[torch.Tensor] = []
    layout: list[dict[str, Any]] = []
    p_off = s_off = f_off = 0
    raw_bf16_bytes = 0

    for name, d in items:
        df = d.detach().float().cpu()
        raw_bf16_bytes += df.numel() * 2
        if error_feedback is not None and name in error_feedback:
            df = df + error_feedback[name].float()
        entry, packed, scales, small, recon = quantize_int4_tensor(
            df, group_size=group_size, small_threshold=small_threshold
        )
        if staged_ef is not None:
            _store_ef_tensor(staged_ef, name, df - recon, ef_dt, sr_generator)
        entry["name"] = name
        if entry["kind"] == "int4":
            assert packed is not None and scales is not None
            entry["p_off"] = p_off
            entry["p_len"] = int(packed.numel())
            entry["s_off"] = s_off
            entry["s_len"] = int(scales.numel())
            p_off += entry["p_len"]
            s_off += entry["s_len"]
            packed_parts.append(packed)
            scale_parts.append(scales)
        else:
            assert small is not None
            entry["off"] = f_off
            entry["len"] = int(small.numel())
            f_off += entry["len"]
            small_parts.append(small)
        layout.append(entry)

    if target_ef is not None and staged_ef is not None:
        target_ef.update(staged_ef)

    tensors = {
        "int4_packed": torch.cat(packed_parts) if packed_parts else torch.empty(0, dtype=torch.uint8),
        "int4_scales": torch.cat(scale_parts) if scale_parts else torch.empty(0, dtype=torch.bfloat16),
        "small_fp32": torch.cat(small_parts) if small_parts else torch.empty(0, dtype=torch.float32),
    }
    wire_bytes = sum(t.numel() * t.element_size() for t in tensors.values())
    meta = {
        "codec": "int4_g64",
        "group_size": int(group_size),
        "layout": layout,
        "raw_bf16_bytes": raw_bf16_bytes,
        "wire_bytes": wire_bytes,
        "compression_ratio": round(raw_bf16_bytes / max(1, wire_bytes), 2),
    }
    return tensors, meta


def validate_int4_delta_bundle(
    tensors: Mapping[str, torch.Tensor],
    meta: Mapping[str, Any],
    template: Mapping[str, torch.Tensor],
) -> list[dict[str, Any]]:
    """Pre-validate an INT4 delta bundle on compact tensors before any state mutation."""
    layout = _validate_packed_bundle_layout(meta, template, "int4_g64")
    packed = tensors.get("int4_packed")
    scales = tensors.get("int4_scales")
    small = tensors.get("small_fp32")
    if packed is None or scales is None or small is None:
        raise ValueError("INT4 delta bundle missing required tensors (int4_packed, int4_scales, small_fp32)")
    if packed.dtype != torch.uint8 or scales.dtype != torch.bfloat16 or small.dtype != torch.float32:
        raise ValueError(f"Unexpected INT4 bundle dtypes: {(packed.dtype, scales.dtype, small.dtype)}")
    if scales.numel() and not torch.isfinite(scales).all():
        raise ValueError("Non-finite scale in INT4 delta bundle")
    if small.numel() and not torch.isfinite(small).all():
        raise ValueError("Non-finite value in small_fp32 delta bundle")
    if packed.numel():
        if int((packed & 0x0F).max().item()) > _INT4_MAX_BIASED or int((packed >> 4).max().item()) > _INT4_MAX_BIASED:
            raise ValueError("Corrupted INT4 nibble > 14")
    for entry in layout:
        name = entry["name"]
        ref_shape = tuple(int(s) for s in template[name].shape)
        if tuple(int(s) for s in entry.get("shape", ())) != ref_shape:
            raise ValueError(f"Shape mismatch for {name!r}: {entry.get('shape')} vs {ref_shape}")
        if entry.get("kind") == "int4":
            gs = int(entry["group_size"])
            ng = int(entry["n_groups"])
            numel = math.prod(ref_shape)
            if gs < 2 or gs % 2 != 0 or ng != (numel + gs - 1) // gs:
                raise ValueError(f"Invalid INT4 geometry for {name!r}")
            p_off, p_len = int(entry["p_off"]), int(entry["p_len"])
            s_off, s_len = int(entry["s_off"]), int(entry["s_len"])
            if p_len != (ng * gs) // 2 or s_len != ng:
                raise ValueError(f"Inconsistent INT4 slice lengths for {name!r}")
            if p_off < 0 or p_off + p_len > packed.numel() or s_off < 0 or s_off + s_len > scales.numel():
                raise ValueError(f"Out-of-bounds INT4 slice for {name!r}")
        elif entry.get("kind") == "fp32":
            off, length = int(entry["off"]), int(entry["len"])
            if length != math.prod(ref_shape) or off < 0 or off + length > small.numel():
                raise ValueError(f"Out-of-bounds fp32 slice for {name!r}")
        else:
            raise ValueError(f"Unknown layout kind {entry.get('kind')!r} for {name!r}")
    return layout


def iter_unpack_int4_delta(
    tensors: Mapping[str, torch.Tensor],
    meta: Mapping[str, Any],
    template: Mapping[str, torch.Tensor],
) -> Iterator[tuple[str, torch.Tensor]]:
    """Validate eagerly, then stream-decode an INT4 delta bundle one fp32 tensor at a time (O(largest tensor) RAM)."""
    layout = validate_int4_delta_bundle(tensors, meta, template)
    packed = tensors["int4_packed"]
    scales = tensors["int4_scales"]
    small = tensors["small_fp32"]

    def _gen() -> Iterator[tuple[str, torch.Tensor]]:
        for entry in layout:
            name = entry["name"]
            yield name, dequantize_int4_tensor(entry, packed, scales, small, tuple(template[name].shape))

    return _gen()


_DELTA_NORM_TENSOR_MIN_NUMEL = 4096


def _finite_or_none(x: float | None) -> float | None:
    """JSON-safe float for round records: None for missing or non-finite values."""
    return float(x) if x is not None and math.isfinite(x) else None


def iter_unpack_v2_delta(
    tensors: Mapping[str, torch.Tensor],
    meta: Mapping[str, Any],
    template: Mapping[str, torch.Tensor],
) -> Iterator[tuple[str, torch.Tensor]]:
    """Validate eagerly, then dispatch streaming decode for any v2 wire codec (``dct64_int4``, ``int4_g64``, ``fp32_exact``)."""
    codec = meta.get("codec")
    if codec == "dct64_int4":
        return iter_unpack_dct_delta(tensors, meta, template)
    if codec == "int4_g64":
        return iter_unpack_int4_delta(tensors, meta, template)
    if codec == "fp32_exact":
        float_keys = [k for k, v in template.items() if v.is_floating_point()]
        if set(tensors) != set(float_keys):
            raise ValueError("fp32_exact delta keys do not match template")
        for k in float_keys:
            t = tensors[k]
            if (
                not isinstance(t, torch.Tensor)
                or not t.is_floating_point()
                or tuple(t.shape) != tuple(template[k].shape)
                or not torch.isfinite(t).all()
            ):
                raise ValueError(f"Invalid fp32_exact delta tensor {k!r}")

        def _gen() -> Iterator[tuple[str, torch.Tensor]]:
            for k in float_keys:
                yield k, tensors[k].detach().float().cpu()

        return _gen()
    raise ValueError(f"Unsupported v2 delta codec {codec!r}")


@torch.no_grad()
def damp_optimizer_first_moments(optimizer: Any, factor: float) -> int:
    """Scale first-moment buffers (``momentum_buffer``, ``exp_avg``, and INT8 Muon state) by ``factor`` while preserving second moments.

    ``normuon_v``, ``samuon_v``, and ``exp_avg_sq`` are left completely intact. No-op when ``factor == 1.0``.
    """
    f = float(factor)
    if not (0.0 <= f <= 1.0):
        raise ValueError(f"mom_damp factor must be in [0, 1], got {factor}")
    if f == 1.0 or optimizer is None:
        return 0
    count = 0
    state_map = getattr(optimizer, "state", None)
    if not isinstance(state_map, Mapping):
        return 0
    for st in state_map.values():
        if not isinstance(st, dict):
            continue
        for key in ("momentum_buffer", "exp_avg"):
            buf = st.get(key)
            if isinstance(buf, torch.Tensor) and buf.is_floating_point():
                if buf.dtype == torch.bfloat16:
                    store_state_(buf, buf.float().mul_(f))
                else:
                    buf.mul_(f)
                count += 1
        q_int8 = st.get("momentum_buffer_int8")
        scales = st.get("momentum_buffer_scales")
        if isinstance(q_int8, torch.Tensor) and isinstance(scales, torch.Tensor) and scales.is_floating_point():
            if f == 0.0:
                q_int8.zero_()
                scales.fill_(1.0)
            else:
                scales.mul_(f)
                bad = (~torch.isfinite(scales)) | (scales <= 0.0)
                if bool(bad.any().item()):
                    bs = max(1, int(st.get("momentum_buffer_block_size", 2048)))
                    numel = q_int8.numel()
                    if numel > 0:
                        bad_blocks = torch.nonzero(bad, as_tuple=False).reshape(-1).tolist()
                        if q_int8.is_contiguous():
                            q_flat = q_int8.view(-1)
                            for b_idx in bad_blocks:
                                lo = b_idx * bs
                                hi = min(numel, (b_idx + 1) * bs)
                                if lo < hi:
                                    q_flat[lo:hi].zero_()
                        else:
                            q_flat = q_int8.reshape(-1).contiguous()
                            for b_idx in bad_blocks:
                                lo = b_idx * bs
                                hi = min(numel, (b_idx + 1) * bs)
                                if lo < hi:
                                    q_flat[lo:hi].zero_()
                            q_int8.copy_(q_flat.view(q_int8.shape))
                    scales.masked_fill_(bad, 1.0)
            count += 1
    return count


def _schedule_info(schedule: Any | None, global_tokens_seen: int) -> dict[str, Any]:
    if schedule is None:
        return {"global_tokens_seen": int(global_tokens_seen), "lr_mult": None, "phase": "unknown"}
    pos = int(global_tokens_seen)
    lr_mult = float(schedule(pos))
    warmup = int(getattr(schedule, "warmup", 0))
    if pos < warmup:
        phase = "warmup"
    elif hasattr(schedule, "in_decay") and schedule.in_decay(pos):
        phase = "decay"
    else:
        phase = "stable"
    return {"global_tokens_seen": pos, "lr_mult": lr_mult, "phase": phase}


def send_fp32_snapshot(
    channel: pp_transport.Channel,
    weights: Mapping[str, torch.Tensor],
    *,
    step: int,
    meta: Mapping[str, Any],
    max_chunk_bytes: int = _DEFAULT_SNAPSHOT_CHUNK_BYTES,
    timeout: float | None = None,
) -> int:
    """Send canonical weights in fp32 over ``pp_transport`` in bounded chunks (cold-join / reconnect only)."""
    cap = max(1, int(max_chunk_bytes))
    chunks: list[dict[str, torch.Tensor]] = []
    cur: dict[str, torch.Tensor] = {}
    cur_bytes = 0
    for k, v in weights.items():
        t = v.detach().float().cpu().contiguous() if v.is_floating_point() else v.detach().cpu().contiguous()
        nbytes = max(64, t.numel() * t.element_size())
        if cur and cur_bytes + nbytes > cap:
            chunks.append(cur)
            cur = {}
            cur_bytes = 0
        cur[k] = t
        cur_bytes += nbytes
    if cur or not chunks:
        chunks.append(cur)
    total = len(chunks)
    total_bytes = 0
    for idx, part in enumerate(chunks):
        part_meta = {**meta, "step": int(step), "microbatch": idx, "chunk_idx": idx, "total_chunks": total}
        channel.send(_TAG_SNAP, part, part_meta, timeout=timeout)
        total_bytes += sum(t.numel() * t.element_size() for t in part.values())
    channel.flush(timeout=timeout)
    return total_bytes


def recv_fp32_snapshot(
    channel: pp_transport.Channel,
    model: torch.nn.Module,
    *,
    step: int,
    timeout: float | None = None,
) -> dict[str, Any]:
    """Receive a chunked fp32 snapshot into ``model`` in place (zero bf16 truncation, preserves tied aliases)."""
    aliases = tied_state_aliases(model)
    cur_sd = canonical_state_dict(model)
    expected_keys = {k for k in cur_sd if k not in aliases}
    received_keys: set[str] = set()
    first_meta: dict[str, Any] = {}
    total_chunks: int | None = None
    chunk_idx = 0
    with torch.no_grad():
        while total_chunks is None or chunk_idx < total_chunks:
            tensors, meta = channel.recv(_TAG_SNAP, step=int(step), microbatch=chunk_idx, timeout=timeout)
            if total_chunks is None:
                total_chunks = int(meta["total_chunks"])
                if total_chunks < 1:
                    raise ValueError(f"Invalid snapshot total_chunks={total_chunks}")
                first_meta = dict(meta)
            for k, v in tensors.items():
                if k not in expected_keys:
                    raise ValueError(f"Unexpected snapshot key {k!r}")
                dst = cur_sd[k]
                if tuple(v.shape) != tuple(dst.shape):
                    raise ValueError(f"Snapshot shape mismatch for {k!r}: {tuple(v.shape)} vs {tuple(dst.shape)}")
                if dst.is_floating_point() and not torch.isfinite(v).all():
                    raise ValueError(f"Non-finite snapshot tensor {k!r}")
                dst.copy_(v.to(device=dst.device, dtype=dst.dtype))
                received_keys.add(k)
            chunk_idx += 1
        missing = sorted(expected_keys - received_keys)
        if missing:
            raise ValueError(f"Incomplete fp32 snapshot: missing {len(missing)} key(s), e.g. {missing[:5]}")
        # Tied aliases share storage with their primary; copy only if an alias is a separate tensor view.
        for alias, primary in aliases.items():
            if alias in cur_sd and primary in cur_sd and cur_sd[alias].data_ptr() != cur_sd[primary].data_ptr():
                cur_sd[alias].copy_(cur_sd[primary])
    return first_meta


class _PeerSession:
    """Mutable session state for one connected remote DiLoCo worker over ``pp_transport``."""

    def __init__(self, channel: pp_transport.Channel, base_version: int) -> None:
        self.channel = channel
        self.base_version = int(base_version)
        self.session_round = 0
        self.tx_signal_seq = 0
        self.notified_round = -1
        self.worker_id: str | None = None


DILOCO_MERGE_WEIGHT_MODES: tuple[str, ...] = ("convex", "fednova")


def _validate_main_finiteness(
    current: Mapping[str, torch.Tensor], weights: Mapping[str, torch.Tensor],
) -> None:
    # Reduce each tensor on its own device, then read one scalar per CUDA/ROCm
    # device. Do not flatten or copy parameters into another full-size buffer.
    device_flags: dict[torch.device, list[torch.Tensor]] = {}
    for name, ref in weights.items():
        if not ref.is_floating_point():
            continue
        tensor = current[name]
        finite = torch.isfinite(tensor).all()
        if tensor.device.type == "cuda":
            device_flags.setdefault(tensor.device, []).append(finite)
        elif not bool(finite):
            if not device_flags:
                raise ValueError(f"Non-finite local parameter {name!r} on Main before DiLoCo sync")
            break
    else:
        if all(bool(torch.stack(flags).all()) for flags in device_flags.values()):
            return

    # Only on failure, rescan in canonical order to report the first bad
    # parameter, even in a model spanning multiple devices. No state has changed.
    for name, ref in weights.items():
        if ref.is_floating_point() and not torch.isfinite(current[name]).all():
            raise ValueError(f"Non-finite local parameter {name!r} on Main before DiLoCo sync")
    raise ValueError("Local parameters changed during DiLoCo finiteness validation")


class AsymmetricDiLoCoCoordinator:
    """In-process Asymmetric DiLoCo / SparseLoCo v2 coordinator on Main.

    Memory-bounded for the 31 GB (~36 GB commit) workstation at 1B:
      - ``self.weights`` (fp32 CPU, canonical non-aliased) ALSO serves as Main's exact anchor during each round.
      - ``self.momentum`` is stored in ``momentum_dtype`` (default ``bf16`` with ``muon.store_state_`` unbiased
        stochastic rounding -> 1.94 GB at 1B vs 3.88 GB fp32).
      - ``self.outer_ef`` (coupled INT4 delta-pull residual) is stored in ``ef_dtype`` (default ``bf16``-SR).
      - Per-tensor streaming unpack & apply keeps transient RAM <= O(largest parameter tensor).
    """

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        outer_lr: float = 0.85,
        outer_momentum: float = 0.65,
        momentum_dtype: str | torch.dtype = "bf16",
        pull_codec: str = "int4_g64",
        pull_group_size: int = 64,
        ef_dtype: str | torch.dtype = "bf16",
        small_threshold: int = _DEFAULT_SMALL_THRESHOLD,
        schedule: Any | None = None,
        global_tokens_seen: int = 0,
        snapshot_chunk_bytes: int = _DEFAULT_SNAPSHOT_CHUNK_BYTES,
        auto_outer_lr: bool = False,
        outer_warmup_rounds: int = 0,
        use_rda: bool = False,
        async_pull_tx: bool = True,
        fp8_decay_to_bf16_frac: float = 0.0,
        total_tokens: int | None = None,
        merge_weights: str = "convex",
        min_remote_steps: int = 4,
        min_remote_steps_frac: float = 0.25,
        delta_norm_gate: float = 8.0,
        delta_norm_tensor_gate: float = 0.0,
    ) -> None:
        if pull_codec not in ("int4_g64", "fp32_exact"):
            raise ValueError(f"pull_codec must be 'int4_g64' or 'fp32_exact', got {pull_codec!r}")
        if merge_weights not in DILOCO_MERGE_WEIGHT_MODES:
            raise ValueError(f"merge_weights must be one of {DILOCO_MERGE_WEIGHT_MODES}, got {merge_weights!r}")
        if int(min_remote_steps) < 1:
            raise ValueError(f"min_remote_steps must be >= 1, got {min_remote_steps}")
        if not (math.isfinite(float(min_remote_steps_frac)) and 0.0 <= float(min_remote_steps_frac) <= 1.0):
            raise ValueError(f"min_remote_steps_frac must be in [0, 1], got {min_remote_steps_frac}")
        for _gate_name, _gate_val in (("delta_norm_gate", delta_norm_gate), ("delta_norm_tensor_gate", delta_norm_tensor_gate)):
            if not (math.isfinite(float(_gate_val)) and (float(_gate_val) == 0.0 or float(_gate_val) >= 1.0)):
                raise ValueError(f"{_gate_name} must be 0 (disabled) or finite >= 1, got {_gate_val}")
        if not (math.isfinite(float(outer_lr)) and float(outer_lr) > 0.0):
            raise ValueError(f"outer_lr must be finite > 0, got {outer_lr}")
        if not (0.0 <= float(outer_momentum) < 1.0):
            raise ValueError(f"outer_momentum must be in [0, 1), got {outer_momentum}")
        if int(outer_warmup_rounds) < 0:
            raise ValueError(f"outer_warmup_rounds must be >= 0, got {outer_warmup_rounds}")
        if not (math.isfinite(float(fp8_decay_to_bf16_frac)) and 0.0 <= float(fp8_decay_to_bf16_frac) <= 1.0):
            raise ValueError(f"fp8_decay_to_bf16_frac must be in [0, 1], got {fp8_decay_to_bf16_frac}")
        # Always acquire this gate before self.lock in checkpoint-state writers.
        self._checkpoint_writer_gate = threading.Lock()
        self.lock = threading.Lock()
        self.merge_weights = str(merge_weights)
        self.min_remote_steps = int(min_remote_steps)
        self.min_remote_steps_frac = float(min_remote_steps_frac)
        self.delta_norm_gate = float(delta_norm_gate)
        self.delta_norm_tensor_gate = float(delta_norm_tensor_gate)
        # Main's per-step delta norms of the previous round (global, per tensor); checkpointed in the coordinator
        # state (main_ps_last / main_ps_tensor_last / delta_gate_reject_streak). "current_main" (measure Main's current delta
        # instead) is used only after a fresh start, after loading an older checkpoint without these keys, or after a reset
        # (reset_global_position, cloud hand-back).
        self._main_ps_last: float | None = None
        self._main_ps_tensor_last: dict[str, float] = {}
        # Consecutive remote pushes skipped by the delta-norm/non-finite gate (logged so a persistently bad worker is visible).
        self._delta_gate_reject_streak = 0
        self.outer_lr = float(outer_lr)
        self.outer_momentum = float(outer_momentum)
        self.auto_outer_lr = bool(auto_outer_lr)
        self.outer_warmup_rounds = int(outer_warmup_rounds)
        self.use_rda = bool(use_rda)
        self.async_pull_tx = bool(async_pull_tx)
        self.fp8_decay_to_bf16_frac = float(fp8_decay_to_bf16_frac)
        self.total_tokens: int | None = int(total_tokens) if total_tokens is not None else None
        self.momentum_dtype: torch.dtype = resolve_state_dtype(momentum_dtype)
        self.pull_codec = str(pull_codec)
        self.pull_group_size = int(pull_group_size)
        self.ef_dtype: torch.dtype = resolve_state_dtype(ef_dtype)
        self.small_threshold = int(small_threshold)
        self.schedule = schedule
        self.snapshot_chunk_bytes = int(snapshot_chunk_bytes)

        self.version = 0
        self.global_tokens_seen = int(global_tokens_seen)
        self.total_inner_steps = 0
        self.sync_rounds = 0
        self.remote_sync_rounds = 0
        self.training_complete = False
        self.fp8_decay_active = self._compute_fp8_decay_active(self.global_tokens_seen)
        self.r_ema = 0.0
        self.t_n1_ema = 0.0
        self.t_prep_ema = 0.0
        self.aliases: dict[str, str] = tied_state_aliases(model)
        self.weights: dict[str, torch.Tensor] = {
            k: (v.detach().float() if v.is_floating_point() else v.detach()).cpu().clone()
            for k, v in canonical_state_dict(model).items()
            if k not in self.aliases
        }
        self.momentum: dict[str, torch.Tensor] = {
            k: torch.zeros(v.shape, dtype=self.momentum_dtype, device="cpu")
            for k, v in self.weights.items()
            if v.is_floating_point()
        }
        self.outer_ef: dict[str, torch.Tensor] = {}
        self._sr_gen = torch.Generator(device="cpu")
        self._sr_gen.manual_seed(_DILOCO_SR_SEED)
        self._sr_gen_cuda: dict[torch.device, torch.Generator] = {}

        self.worker_stats: dict[str, dict[str, Any]] = {}
        self.history: list[dict[str, Any]] = []
        self._listener: pp_transport.Listener | None = None
        self._accept_thread: threading.Thread | None = None
        self._stop_transport = threading.Event()
        self._peer_joined = threading.Event()
        self._peer: _PeerSession | None = None
        self._pending_peer: _PeerSession | None = None
        self._transport_cfg: pp_transport.ChannelConfig | None = None
        self._transport_key: pp_transport.PreSharedKey | None = None
        self._pull_tx_thread: threading.Thread | None = None
        self._pull_tx_peer: _PeerSession | None = None
        self._pull_tx_err: list[BaseException | None] = [None]

    def compute_lead_steps(self, sync_every: int, t_main_ema: float, *, lead_mult: float = 0.5) -> int:
        """Compute lead-time ``SYNC_SOON`` advance in Main steps: ``ceil((lead_mult * t_n1 + t_prep) / t_main)``."""
        h = int(sync_every)
        if h <= 1:
            return 0
        tm = float(t_main_ema)
        if not (math.isfinite(tm) and tm > 0.0):
            return 1
        t_n1 = self.t_n1_ema
        if t_n1 <= 0.0 and self.r_ema > 0.0:
            t_n1 = tm / max(self.r_ema, 0.05)
        if t_n1 <= 0.0 and self.t_prep_ema <= 0.0:
            return 1
        lead_s = max(0.0, float(lead_mult)) * max(0.0, t_n1) + max(0.0, self.t_prep_ema)
        return max(1, min(h - 1, int(math.ceil(lead_s / tm))))

    def _sr_gen_for_device(self, device: torch.device) -> torch.Generator:
        if device.type == "cpu":
            return self._sr_gen
        gen = self._sr_gen_cuda.get(device)
        if gen is None:
            seed = int(torch.randint(0, (1 << 31) - 1, (1,), generator=self._sr_gen).item())
            gen = torch.Generator(device=device)
            gen.manual_seed(seed)
            self._sr_gen_cuda[device] = gen
        return gen

    def _join_pull_tx(self) -> None:
        """Wait for any in-flight 1-slot async pull TX thread (never holds ``self.lock`` while joining)."""
        with self.lock:
            th = self._pull_tx_thread
            tx_peer = self._pull_tx_peer
            err_box = self._pull_tx_err
            self._pull_tx_thread = None
            self._pull_tx_peer = None
            self._pull_tx_err = [None]
        if th is not None:
            th.join()
            if err_box[0] is not None:
                with self.lock:
                    if self._peer is tx_peer:
                        self._drop_peer_locked(
                            f"async remote pull send failed: {type(err_box[0]).__name__}: {err_box[0]}")

    @property
    def port(self) -> int | None:
        return self._listener.port if self._listener is not None else None

    @property
    def has_remote_peer(self) -> bool:
        with self.lock:
            return self._peer is not None or self._pending_peer is not None

    def wait_for_peer(self, timeout_s: float) -> bool:
        """Wait up to ``timeout_s`` seconds for a remote worker to finish its initial fp32 join snapshot."""
        if self.has_remote_peer:
            return True
        if float(timeout_s) <= 0.0:
            return False
        return self._peer_joined.wait(timeout=float(timeout_s))

    def memory_bytes(self) -> dict[str, int]:
        """Exact CPU tensor footprint of coordinator state."""
        w_bytes = sum(t.numel() * t.element_size() for t in self.weights.values())
        m_bytes = sum(t.numel() * t.element_size() for t in self.momentum.values())
        ef_bytes = sum(t.numel() * t.element_size() for t in self.outer_ef.values())
        return {
            "weights_bytes": w_bytes,
            "momentum_bytes": m_bytes,
            "outer_ef_bytes": ef_bytes,
            "total_bytes": w_bytes + m_bytes + ef_bytes,
        }

    def _effective_total_tokens(self) -> int:
        if self.total_tokens is not None and self.total_tokens > 0:
            return int(self.total_tokens)
        if self.schedule is not None and hasattr(self.schedule, "total"):
            tot = int(getattr(self.schedule, "total") or 0)
            if tot > 0:
                return tot
        return 0

    def _compute_fp8_decay_active(self, tokens_seen: int) -> bool:
        if self.fp8_decay_to_bf16_frac <= 0.0:
            return False
        eff_total = self._effective_total_tokens()
        if eff_total <= 0:
            return False
        from orrery.lowprec_training import ocp_fp8_should_decay_tokens

        return ocp_fp8_should_decay_tokens(tokens_seen, eff_total, self.fp8_decay_to_bf16_frac)

    def reset_global_position(self, global_tokens_seen: int) -> int:
        """Move the global token count (the LR-schedule position) to ``global_tokens_seen``; return the previous count.

        For a resume that must continue the schedule at a given position (``train_lm --resume-global-tokens``):
        call before ``start_transport``. ``fp8_decay_active`` and ``training_complete`` are recomputed from the new
        position (both can go back to False, unlike during training where they only latch on). Thread-safe (takes
        ``self.lock``).
        """
        new_pos = int(global_tokens_seen)
        if new_pos < 0:
            raise ValueError(f"global_tokens_seen must be >= 0, got {global_tokens_seen}")
        with self._checkpoint_writer_gate, self.lock:
            previous = self.global_tokens_seen
            self.global_tokens_seen = new_pos
            self.fp8_decay_active = self._compute_fp8_decay_active(new_pos)
            total = self._effective_total_tokens()
            self.training_complete = bool(total > 0 and new_pos >= total)
            # The schedule position moved, so the previous-round delta-gate reference is stale.
            self._main_ps_last = None
            self._main_ps_tensor_last = {}
            self._delta_gate_reject_streak = 0
        return previous

    def schedule_state(self, global_tokens: int | None = None) -> dict[str, Any]:
        return _schedule_info(self.schedule, self.global_tokens_seen if global_tokens is None else global_tokens)

    def sync_weights_from_model(self, model: torch.nn.Module) -> None:
        """Refresh canonical fp32 CPU anchor weights from ``model`` (e.g. immediately after resume)."""
        with self._checkpoint_writer_gate, self.lock:
            self._sync_weights_from_model_locked(model)

    def refresh_anchor_on_resume(
        self,
        model: torch.nn.Module,
        *,
        checkpoint_id: str | None = None,
    ) -> dict[str, Any]:
        """Stopped-coordinator checkpoint-resume anchor refresh with schema verification and fail-closed admission."""
        if self._listener is not None or (
            self._accept_thread is not None and self._accept_thread.is_alive()
        ):
            raise RuntimeError("Cannot refresh DiLoCo anchor weights while transport is running")
        ckpt_id = checkpoint_id if isinstance(checkpoint_id, str) and checkpoint_id.strip() else "unspecified"
        cur = {k: v for k, v in canonical_state_dict(model).items() if k not in self.aliases}
        expected_keys = set(self.weights.keys())
        actual_keys = set(cur.keys())
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        if missing or extra:
            self._anchor_resume_failed = True
            raise ValueError(
                f"DiLoCo resume anchor key mismatch: missing={missing[:8]}, extra={extra[:8]}"
            )
        for k, dst in self.weights.items():
            src = cur[k]
            if tuple(src.shape) != tuple(dst.shape):
                self._anchor_resume_failed = True
                raise ValueError(
                    f"DiLoCo resume anchor shape mismatch for {k!r}: "
                    f"expected {tuple(dst.shape)}, got {tuple(src.shape)}"
                )
            if src.is_floating_point() != dst.is_floating_point():
                self._anchor_resume_failed = True
                raise ValueError(
                    f"DiLoCo resume anchor dtype category mismatch for {k!r}: "
                    f"expected {dst.dtype}, got {src.dtype}"
                )
            if not dst.is_floating_point() and src.dtype != dst.dtype:
                self._anchor_resume_failed = True
                raise ValueError(
                    f"DiLoCo resume anchor dtype mismatch for {k!r}: "
                    f"expected {dst.dtype}, got {src.dtype}"
                )
        try:
            self.sync_weights_from_model(model)
        except Exception:
            self._anchor_resume_failed = True
            raise
        self._anchor_resume_failed = False
        return {
            "schema": "orrery_diloco_anchor_refresh_receipt_v1",
            "checkpoint_id": ckpt_id,
            "refreshed_tensors": len(self.weights),
            "transport_stopped": True,
            "ok": True,
        }

    def _sync_weights_from_model_locked(self, model: torch.nn.Module) -> None:
        """Copy model values into owned CPU weights; caller holds the writer gate and self.lock."""
        cur = canonical_state_dict(model)
        for k in self.weights:
            v = cur[k]
            self.weights[k].copy_(v.detach().float().cpu() if v.is_floating_point() else v.detach().cpu())

    def resume_coordinator_anchor(
        self,
        model: torch.nn.Module,
        *,
        checkpoint_id: str | None = None,
        global_tokens_seen: int | None = None,
    ) -> dict[str, Any]:
        """Stopped-transport checkpoint-resume entry point refreshing anchor weights (and optional position)."""
        receipt = self.refresh_anchor_on_resume(model, checkpoint_id=checkpoint_id)
        if global_tokens_seen is not None:
            receipt["previous_global_tokens_seen"] = self.reset_global_position(global_tokens_seen)
            receipt["global_tokens_seen"] = int(self.global_tokens_seen)
        return receipt

    def start_transport(
        self,
        host: str,
        port: int,
        key: pp_transport.PreSharedKey,
        *,
        allowed_peer: str | None = None,
        allow_any_peer: bool = False,
        config: pp_transport.ChannelConfig | None = None,
    ) -> tuple[str, int]:
        """Listen on ``host:port`` via ``pp_transport.Listener`` and accept (and re-accept) a remote worker."""
        if getattr(self, "_anchor_resume_failed", False):
            raise RuntimeError("AsymmetricDiLoCoCoordinator transport admission refused after failed anchor refresh")
        if self._listener is not None:
            raise RuntimeError("AsymmetricDiLoCoCoordinator transport is already running")
        cfg = config or pp_transport.ChannelConfig(
            run_id="orrery-diloco-v2",
            n_streams=8,
            recv_timeout=1800.0,
            send_timeout=120.0,
            progress_timeout=60.0,
            heartbeat_interval=DEFAULT_DILOCO_HEARTBEAT_INTERVAL_S,
            missed_heartbeats=DEFAULT_DILOCO_MISSED_HEARTBEATS,
        )
        pp_transport._allowed_peer(allowed_peer, allow_any_peer)  # fail fast on a bad peer config (ValueError)
        self._transport_cfg = cfg
        self._transport_key = key
        self._stop_transport.clear()
        self._listener = pp_transport.Listener(host, port, socket_buffer_bytes=cfg.socket_buffer_bytes)
        actual_host, actual_port = str(self._listener.address[0]), int(self._listener.port)

        def _accept_loop() -> None:
            while not self._stop_transport.is_set():
                listener = self._listener
                if listener is None:
                    break
                sock = getattr(listener, "_sock", None)
                if sock is None:
                    break
                try:
                    ready, _, _ = select.select([sock], [], [], 0.2)
                except (OSError, ValueError):
                    if self._stop_transport.is_set():
                        break
                    continue
                if not ready:
                    continue
                if self._stop_transport.is_set():
                    break
                try:
                    ch = listener.accept(
                        key,
                        config=cfg,
                        allowed_peer=allowed_peer,
                        allow_any_peer=allow_any_peer,
                        timeout=None,
                    )
                except pp_transport.HandshakeError:
                    continue
                except OSError:
                    if self._stop_transport.is_set():
                        break
                    continue
                except Exception as exc:  # noqa: BLE001 - a failing connection must never kill the accept thread
                    _LOGGER.warning(
                        "AsymmetricDiLoCo handshake with a new peer failed (%s: %s); still accepting",
                        type(exc).__name__, exc,
                    )
                    if self._stop_transport.wait(_ACCEPT_ERROR_BACKOFF_S):
                        break
                    continue
                sess: _PeerSession | None = None
                try:
                    with self.lock:
                        snap_meta = {
                            "version": self.version,
                            "r_ema": round(self.r_ema, 6),
                            "training_complete": bool(self.training_complete),
                            "fp8_decay_active": bool(self.fp8_decay_active),
                            **self.schedule_state(),
                        }
                        send_fp32_snapshot(
                            ch,
                            self.weights,
                            step=0,
                            meta=snap_meta,
                            max_chunk_bytes=self.snapshot_chunk_bytes,
                            timeout=cfg.send_timeout,
                        )
                        sess = _PeerSession(ch, base_version=self.version)
                        if self._peer is not None and self._peer.channel.error is not None:
                            self._peer.channel.close(timeout=1.0)
                            self._peer = None
                        if self._peer is None:
                            self._peer = sess
                        else:
                            # Replace stale pending peer if a worker reconnected before the old one was reaped.
                            if self._pending_peer is not None:
                                self._pending_peer.channel.close(timeout=1.0)
                            self._pending_peer = sess
                        self._peer_joined.set()
                except Exception as exc:  # noqa: BLE001 - includes MemoryError; the coordinator keeps training solo
                    _LOGGER.warning(
                        "AsymmetricDiLoCo join of peer %s failed (%s: %s); dropping it and still accepting",
                        getattr(ch, "peer", "?"), type(exc).__name__, exc,
                    )
                    with self.lock:
                        # No half-initialised peer may stay registered: the sync path must see the worker as absent.
                        if sess is not None and self._peer is sess:
                            self._peer = None
                        if sess is not None and self._pending_peer is sess:
                            self._pending_peer = None
                        if self._peer is None and self._pending_peer is None:
                            self._peer_joined.clear()
                    try:
                        ch.close(timeout=1.0)  # also releases the channel's pooled staging buffers
                    except Exception:  # noqa: BLE001
                        _LOGGER.debug("closing failed join channel raised", exc_info=True)
                    if self._stop_transport.wait(_ACCEPT_ERROR_BACKOFF_S):
                        break

        self._accept_thread = threading.Thread(target=_accept_loop, name="diloco-accept", daemon=True)
        self._accept_thread.start()
        return actual_host, actual_port

    def stop_transport(self) -> None:
        self._join_pull_tx()
        self._stop_transport.set()
        if self._listener is not None:
            self._listener.close()
            self._listener = None
        if self._accept_thread is not None:
            self._accept_thread.join(timeout=2.0)
            self._accept_thread = None
        self._peer_joined.clear()
        with self.lock:
            for sess in (self._peer, self._pending_peer):
                if sess is not None:
                    sess.channel.close(timeout=2.0)
            self._peer = None
            self._pending_peer = None

    def _drop_peer_locked(self, reason: str) -> None:
        if self._peer is not None:
            _LOGGER.warning("AsymmetricDiLoCo remote peer disconnected (%s); continuing Main solo", reason)
            self._peer.channel.close(timeout=1.0)
            self._peer = None
        if self._pending_peer is not None:
            self._peer = self._pending_peer
            self._pending_peer = None

    def notify_sync_soon(self) -> bool:
        """Signal connected remote worker to finish its current step and push for the upcoming sync round."""
        self._join_pull_tx()
        with self.lock:
            peer = self._peer
            if peer is None or peer.base_version != self.version or peer.notified_round >= peer.session_round:
                return False
            try:
                peer.channel.send_scalar(_TAG_SYNC_SOON, float(peer.session_round), step=peer.tx_signal_seq)
                peer.tx_signal_seq += 1
                peer.notified_round = peer.session_round
                return True
            except (pp_transport.TransportError, OSError) as exc:
                self._drop_peer_locked(f"sync_soon failed: {exc}")
                return False

    def sync_global_grad_norm(
        self,
        local_grad_norm: float | torch.Tensor,
        *,
        step: int | None = None,
        timeout: float | None = None,
    ) -> float:
        """Synchronize global gradient L2 norm with the active remote worker when connected, else return ``float(local_grad_norm)``."""
        val = float(local_grad_norm.detach().item()) if isinstance(local_grad_norm, torch.Tensor) else float(local_grad_norm)
        if val < 0.0:
            raise ValueError(f"local_grad_norm must be non-negative, got {val!r}")
        self._join_pull_tx()
        with self.lock:
            peer = self._peer
            if peer is None or peer.base_version != self.version:
                return val
            ch = peer.channel
            eff_step = peer.session_round if step is None else int(step)
        return pp_transport.sync_global_grad_norm(
            ch, val, step=eff_step, timeout=timeout
        )

    def _ensure_outer_ef_locked(self, name: str, ref: torch.Tensor) -> torch.Tensor:
        buf = self.outer_ef.get(name)
        if buf is None:
            buf = torch.zeros(ref.shape, dtype=self.ef_dtype, device="cpu")
            self.outer_ef[name] = buf
        return buf

    @torch.no_grad()
    def step_round(
        self,
        main_model: torch.nn.Module,
        *,
        main_tokens: int,
        main_steps: int,
        remote_wait_s: float = 120.0,
        remote_push: tuple[Mapping[str, torch.Tensor], Mapping[str, Any]] | None = None,
        remote_tokens: int = 0,
        remote_steps: int = 0,
        remote_worker_id: str | None = None,
        is_final: bool = False,
    ) -> dict[str, Any]:
        """Run one synchronous Asymmetric DiLoCo outer round (``merge_weights``: ``convex`` default, or ``fednova``).

        ``convex`` weights are ``T_i / (T_0 + T_1)`` (sum to 1). The ``fednova`` rule below is kept for comparison;
        with equal per-step batch its weights sum to ``H_0 / (H_0 + H_1) * 2`` > 1 and over-apply the delta.
        A remote with fewer steps than ``max(min_remote_steps, ceil(min_remote_steps_frac * main_steps))`` is skipped
        (solo merge, ``remote_skipped_reason="too_few_steps"``).

        FedNova aggregation rule: ``Delta_global = (H_0 / (T_0 + T_1)) * (B_0 * Delta_0 + B_1 * Delta_1)`` where
        ``B_i = T_i / H_i``. Reduces identically to single-GPU (``Delta_0``) when ``T_1 == 0``, to
        ``(T_0 / (T_0 + T_1)) * (Delta_0 + Delta_1)`` when ``B_0 == B_1``, and to exact symmetric DiLoCo
        (``0.5 * (Delta_0 + Delta_1)``) when ``B_0 == B_1`` and ``H_0 == H_1``, while staying unbiased for
        arbitrary mismatched batch sizes ``B_1 != B_0``.
        """
        t0 = time.perf_counter()
        if int(main_tokens) < 1 or int(main_steps) < 1:
            raise ValueError(f"main_tokens and main_steps must be >= 1, got {(main_tokens, main_steps)}")

        cur_main = canonical_state_dict(main_model)
        # Fail before touching any coordinator or transport state.
        _validate_main_finiteness(cur_main, self.weights)
        validated_at = time.perf_counter()

        self._join_pull_tx()
        pull_joined_at = time.perf_counter()

        with self._checkpoint_writer_gate, self.lock:
            if self._peer is None and self._pending_peer is not None:
                self._peer = self._pending_peer
                self._pending_peer = None
            if self._peer is not None and (
                self._peer.channel.error is not None or self._peer.base_version != self.version
            ):
                self._drop_peer_locked("stale version or failed channel before round")

            peer = self._peer
            live_peer_used = False
            push_tensors: Mapping[str, torch.Tensor] | None = None
            push_meta: Mapping[str, Any] | None = None
            r_tokens = int(remote_tokens)
            r_steps = int(remote_steps)
            r_wid = remote_worker_id
            peer_receive_s = 0.0

            if remote_push is not None:
                push_tensors, push_meta = remote_push
                if r_tokens < 1 or r_steps < 1:
                    raise ValueError("remote_tokens and remote_steps must be >= 1 when remote_push is supplied")
            elif peer is not None and peer.base_version == self.version:
                # Notify peer if Main did not call notify_sync_soon() earlier.
                if peer.notified_round < peer.session_round:
                    try:
                        peer.channel.send_scalar(_TAG_SYNC_SOON, float(peer.session_round), step=peer.tx_signal_seq)
                        peer.tx_signal_seq += 1
                        peer.notified_round = peer.session_round
                    except (pp_transport.TransportError, OSError) as exc:
                        self._drop_peer_locked(f"sync_soon in step_round failed: {exc}")
                        peer = None
                if peer is not None:
                    try:
                        receive_started_at = time.perf_counter()
                        try:
                            got_tensors, got_meta = peer.channel.recv(
                                _TAG_PUSH, step=peer.session_round, microbatch=0, timeout=float(remote_wait_s)
                            )
                        finally:
                            peer_receive_s = time.perf_counter() - receive_started_at
                        base_v = int(got_meta.get("base_version", -1))
                        got_tok = int(got_meta.get("local_tokens", 0))
                        got_steps = int(got_meta.get("local_steps", 0))
                        if base_v != self.version or got_tok < 1 or got_steps < 1:
                            raise ValueError(
                                f"Invalid remote push metadata (base_version={base_v} vs {self.version}, "
                                f"local_tokens={got_tok}, local_steps={got_steps})"
                            )
                        push_tensors, push_meta = got_tensors, got_meta
                        r_tokens, r_steps = got_tok, got_steps
                        r_wid = str(got_meta.get("worker_id", "remote"))
                        peer.worker_id = r_wid
                        live_peer_used = True
                    except (pp_transport.TransportError, OSError, ValueError) as exc:
                        self._drop_peer_locked(f"remote push failed: {exc}")
                        peer = None

            # Eagerly pre-validate compact remote bundle BEFORE mutating any weights or momentum.
            remote_iter: Iterator[tuple[str, torch.Tensor]] | None = None
            remote_int4_entries: dict[str, dict[str, Any]] | None = None
            remote_rejected_reason: str | None = None
            push_wire_bytes = 0
            if push_tensors is not None and push_meta is not None:
                try:
                    if push_meta.get("codec") == "int4_g64":
                        validated_layout = validate_int4_delta_bundle(push_tensors, push_meta, self.weights)
                        remote_int4_entries = {e["name"]: e for e in validated_layout}
                    else:
                        remote_iter = iter_unpack_v2_delta(push_tensors, push_meta, self.weights)
                    push_wire_bytes = int(
                        push_meta.get("wire_bytes", sum(t.numel() * t.element_size() for t in push_tensors.values()))
                    )
                except ValueError as exc:
                    if remote_push is not None:
                        raise
                    remote_rejected_reason = str(exc)
                    _LOGGER.warning("Rejected malformed remote delta (%s); continuing Main solo", exc)
                    self._drop_peer_locked(f"bad remote delta: {exc}")
                    peer = None
                    live_peer_used = False
                    r_tokens = 0
                    r_steps = 0
                    remote_iter = None
                    remote_int4_entries = None

            remote_participated = (remote_iter is not None or remote_int4_entries is not None) and r_tokens > 0
            # Too-few-steps gate: a remote delta from only a handful of inner steps (e.g. the first round after a
            # worker relaunch) is merged as a solo round: the remote delta gets weight 0. The unconsumed remote_iter is
            # simply never advanced (it was fully validated when built); momentum takes only Main's delta, and r_ema/
            # t_n1_ema/t_prep_ema, worker_stats and remote counters are untouched. A live peer still receives the normal
            # pull (live_peer_used is unchanged), so with pull_codec=int4_g64 the round stays on the coupled int4 path and
            # updates outer EF exactly as a solo round with a live peer would. The worker is not told its push was skipped,
            # so with push_ef enabled the worker's EF commit for that push is lost (live dense_int4 runs with push_ef off).
            remote_skipped_reason: str | None = None
            remote_min_steps_required = 0
            skipped_r_tokens = 0
            skipped_r_steps = 0
            if remote_participated:
                remote_min_steps_required = max(
                    self.min_remote_steps, int(math.ceil(self.min_remote_steps_frac * float(main_steps)))
                )
                if r_steps < remote_min_steps_required:
                    remote_skipped_reason = "too_few_steps"
                    skipped_r_tokens = r_tokens
                    skipped_r_steps = r_steps
                    remote_participated = False
                    _LOGGER.warning(
                        "Skipping remote delta from %s: %d steps < required %d (main_steps=%d); merging Main solo",
                        r_wid, r_steps, remote_min_steps_required, int(main_steps),
                    )
            # Delta-size gate: a finite but wrong remote delta (hung or garbled eGPU computation) passes the format and
            # finiteness checks, so compare its per-step L2 norm with Main's per-step norm from the previous round (or,
            # when no reference exists: a fresh start, an older checkpoint without it, or a reset, Main's current delta). Non-finite norms always reject. Runs
            # on a FRESH decode iterator (the merge iterator stays unconsumed), one tensor alive at a time, before any
            # state is mutated. A rejection is handled exactly like too_few_steps (solo merge, weight 0, live peer still
            # gets the pull). Per-tensor ratios are always computed and logged; they only gate when the tensor gate > 0.
            norm_ran = False
            norm_global = norm_global_ps = 0.0
            norm_ratio: float | None = None
            norm_ref_source: str | None = None
            norm_worst_key: str | None = None
            norm_worst_rel: float | None = None
            norm_nonfinite_key: str | None = None
            norm_prepass_s = 0.0
            norm_device = "cpu"
            gpu_push_tensors: dict[str, torch.Tensor] | None = None
            gpu_merge_tensors = 0
            cpu_merge_tensors = 0
            if remote_participated and push_tensors is not None and push_meta is not None:
                norm_ran = True
                norm_started_at = time.perf_counter()
                r_norms: dict[str, tuple[float, int]] = {}
                r_sum_sq = 0.0
                if push_meta.get("codec") == "int4_g64":
                    norm_tensors: Mapping[str, torch.Tensor] = push_tensors
                    # Compute packed INT4 L2 norms on GPU when idle allocator pool + OS headroom allows, and keep
                    # ``gpu_push_tensors`` resident for the outer merge loop so slices avoid re-uploading over PCIe.
                    gpu_dev = next((v.device for v in cur_main.values() if v.device.type == "cuda"), None)
                    if gpu_dev is not None:
                        bundle_bytes = sum(t.numel() * t.element_size() for t in push_tensors.values())
                        try:
                            avail_b = _cuda_safe_scratch_bytes(gpu_dev)
                            if avail_b >= max(768 * 1024 * 1024, bundle_bytes * 2):
                                gpu_push_tensors = {nk: tv.to(device=gpu_dev) for nk, tv in push_tensors.items()}
                                norm_tensors = gpu_push_tensors
                                norm_device = str(gpu_dev)
                        except torch.cuda.OutOfMemoryError:
                            gpu_push_tensors = None
                            norm_device = "cpu"
                            torch.cuda.empty_cache()
                            norm_tensors = push_tensors
                    try:
                        r_norms, norm_nonfinite_key = _int4_bundle_norms(
                            norm_tensors,
                            push_meta,
                            self.weights,
                            prevalidated=(remote_int4_entries is not None),
                        )
                    except torch.cuda.OutOfMemoryError:
                        gpu_push_tensors = None
                        norm_device = "cpu"
                        torch.cuda.empty_cache()
                        r_norms, norm_nonfinite_key = _int4_bundle_norms(
                            push_tensors,
                            push_meta,
                            self.weights,
                            prevalidated=(remote_int4_entries is not None),
                        )
                    if norm_nonfinite_key is None:
                        r_sum_sq = sum(n_k * n_k for n_k, _ in r_norms.values())
                else:
                    for nk, nv in iter_unpack_v2_delta(push_tensors, push_meta, self.weights):
                        if not self.weights[nk].is_floating_point():
                            continue
                        n_k = float(torch.linalg.vector_norm(nv).item())
                        if not math.isfinite(n_k):
                            norm_nonfinite_key = nk
                            break
                        r_norms[nk] = (n_k, int(nv.numel()))
                        r_sum_sq += n_k * n_k
                        del nv
                if norm_nonfinite_key is None:
                    norm_global = math.sqrt(r_sum_sq)
                    if not math.isfinite(norm_global):
                        norm_nonfinite_key = "<global>"
                    norm_global_ps = norm_global / float(r_steps)
                main_ref_ps: float | None = self._main_ps_last
                main_ref_tensor_ps: dict[str, float] = self._main_ps_tensor_last
                if norm_nonfinite_key is None:
                    if main_ref_ps is not None:
                        norm_ref_source = "previous_round"
                    else:
                        norm_ref_source = "current_main"
                        main_ref_tensor_ps = {}
                        m_sq = 0.0
                        for mk, mref in self.weights.items():
                            if not mref.is_floating_point():
                                continue
                            m_n = float(
                                torch.linalg.vector_norm(
                                    mref - cur_main[mk].detach().float().cpu()
                                ).item()
                            )
                            m_sq += m_n * m_n
                            main_ref_tensor_ps[mk] = m_n / float(main_steps)
                        main_ref_ps = math.sqrt(m_sq) / float(main_steps)
                        if not math.isfinite(main_ref_ps):
                            main_ref_ps = None
                    if main_ref_ps is not None and main_ref_ps > 0.0:
                        norm_ratio = norm_global_ps / main_ref_ps
                    if norm_ratio is not None and norm_ratio > 0.0:
                        worst_factor = 0.0
                        for tk, (t_n, t_numel) in r_norms.items():
                            t_ref = main_ref_tensor_ps.get(tk, 0.0)
                            if t_numel < _DELTA_NORM_TENSOR_MIN_NUMEL or not (t_ref > 0.0):
                                continue
                            t_rel = (t_n / float(r_steps) / t_ref) / norm_ratio
                            t_factor = max(t_rel, 1.0 / t_rel) if t_rel > 0.0 else float("inf")
                            if t_factor > worst_factor:
                                worst_factor = t_factor
                                norm_worst_key = tk
                                norm_worst_rel = t_rel
                    del r_norms
                norm_prepass_s = time.perf_counter() - norm_started_at
                norm_reason: str | None = None
                if norm_nonfinite_key is not None:
                    norm_reason = "delta_nonfinite"
                    # The pre-pass stopped before a global norm existed: report it as unknown, not 0.
                    norm_global = float("nan")
                    norm_global_ps = float("nan")
                elif (
                    self.delta_norm_gate > 0.0
                    and norm_ratio is not None
                    and (norm_ratio > self.delta_norm_gate or norm_ratio < 1.0 / self.delta_norm_gate)
                ):
                    norm_reason = "delta_norm_outlier"
                elif (
                    self.delta_norm_tensor_gate > 0.0
                    and norm_worst_rel is not None
                    and (
                        norm_worst_rel > self.delta_norm_tensor_gate
                        or norm_worst_rel < 1.0 / self.delta_norm_tensor_gate
                    )
                ):
                    norm_reason = "delta_norm_tensor_outlier"
                if norm_reason is not None:
                    remote_skipped_reason = norm_reason
                    skipped_r_tokens = r_tokens
                    skipped_r_steps = r_steps
                    remote_participated = False
                    _LOGGER.warning(
                        "Skipping remote delta from %s: %s (nonfinite tensor %s, remote norm/step %s, ratio to Main %s "
                        "(%s); worst tensor %s rel ratio %s; gates %.3g/%.3g); merging Main solo",
                        r_wid, norm_reason, norm_nonfinite_key,
                        "unknown" if not math.isfinite(norm_global_ps) else f"{norm_global_ps:.6g}",
                        "n/a" if norm_ratio is None else f"{norm_ratio:.3f}", norm_ref_source,
                        norm_worst_key, "n/a" if norm_worst_rel is None else f"{norm_worst_rel:.3f}",
                        self.delta_norm_gate, self.delta_norm_tensor_gate,
                    )
            if remote_participated:
                if self.merge_weights == "fednova":
                    b0 = float(main_tokens) / float(main_steps)
                    b1 = float(r_tokens) / float(r_steps)
                    denom = float(main_tokens + r_tokens)
                    w_main = float(main_steps) * b0 / denom
                    w_remote = float(main_steps) * b1 / denom
                else:
                    denom = float(main_tokens + r_tokens)
                    w_main = float(main_tokens) / denom
                    w_remote = float(r_tokens) / denom
                r_round = float(r_tokens) / float(main_tokens)
                r_ema_next = r_round if self.r_ema <= 0.0 else (0.7 * self.r_ema + 0.3 * r_round)
                if push_meta is not None:
                    ws_s = push_meta.get("worker_step_s")
                    if isinstance(ws_s, (int, float)) and math.isfinite(float(ws_s)) and float(ws_s) > 0.0:
                        self.t_n1_ema = float(ws_s) if self.t_n1_ema <= 0.0 else (0.7 * self.t_n1_ema + 0.3 * float(ws_s))
                    wp_s = push_meta.get("worker_prep_s")
                    if isinstance(wp_s, (int, float)) and math.isfinite(float(wp_s)) and float(wp_s) >= 0.0:
                        self.t_prep_ema = float(wp_s) if self.t_prep_ema <= 0.0 else (0.7 * self.t_prep_ema + 0.3 * float(wp_s))
            else:
                gpu_push_tensors = None
                w_main = 1.0
                w_remote = 0.0
                r_round = 0.0
                r_ema_next = self.r_ema

            eff_outer_lr = (
                (0.7 + 0.2 * min(r_ema_next, 1.0)) if (self.auto_outer_lr and remote_participated)
                else (0.7 if self.auto_outer_lr else self.outer_lr)
            )
            eff_outer_mom = (
                self.outer_momentum * (float(self.sync_rounds) / float(self.outer_warmup_rounds))
                if (self.outer_warmup_rounds > 0 and self.sync_rounds < self.outer_warmup_rounds)
                else self.outer_momentum
            )
            use_coupled_int4 = self.pull_codec == "int4_g64" and (remote_participated or live_peer_used)

            pull_packed_parts: list[torch.Tensor] = []
            pull_scale_parts: list[torch.Tensor] = []
            pull_small_parts: list[torch.Tensor] = []
            pull_layout: list[dict[str, Any]] = []
            pull_fp32_map: dict[str, torch.Tensor] = {}
            p_off = s_off = f_off = 0

            # Streaming per-tensor apply: peak transient RAM = O(largest tensor).
            remote_map_stream: dict[str, torch.Tensor] = {}
            if remote_iter is not None:
                def _next_remote(target_key: str) -> torch.Tensor:
                    if target_key in remote_map_stream:
                        return remote_map_stream.pop(target_key)
                    assert remote_iter is not None
                    for rk, rv in remote_iter:
                        if rk == target_key:
                            return rv
                        remote_map_stream[rk] = rv
                    raise KeyError(f"Remote delta missing key {target_key!r}")
            else:
                def _next_remote(target_key: str) -> torch.Tensor:  # pragma: no cover - unused when solo
                    raise KeyError(target_key)

            merge_started_at = time.perf_counter()
            readback_s = writeback_s = 0.0
            main_sq_sum = 0.0
            main_tensor_ps: dict[str, float] = {}
            try:
                for k, ref in self.weights.items():
                    if not ref.is_floating_point():
                        continue
                    dst_param = cur_main[k]
                    m_buf = self.momentum[k]
                    can_gpu = (
                        dst_param.device.type == "cuda"
                        and ref.ndim >= 2
                        and ref.numel() > self.small_threshold
                        and (not remote_participated or (remote_int4_entries is not None and k in remote_int4_entries))
                    )
                    gpu_done = False
                    if can_gpu:
                        dev = dst_param.device
                        try:
                            avail_b = _cuda_safe_scratch_bytes(dev)
                            need_b = max(512 * 1024 * 1024, ref.numel() * 20)
                            if avail_b >= need_b:
                                sr_gen_g = self._sr_gen_for_device(dev)
                                ref_g = ref.to(device=dev)
                                d0_g = ref_g - dst_param.detach().float()
                                d0_norm_g = float(torch.linalg.vector_norm(d0_g).item())
                                if remote_participated and remote_int4_entries is not None and push_tensors is not None:
                                    src_push = gpu_push_tensors if gpu_push_tensors is not None else push_tensors
                                    d1_g = _dequant_int4_entry(
                                        remote_int4_entries[k],
                                        src_push["int4_packed"],
                                        src_push["int4_scales"],
                                        src_push["small_fp32"],
                                        tuple(int(s) for s in ref.shape),
                                        device=dev,
                                    )
                                    d_comb_g = d0_g.mul(w_main).add_(d1_g, alpha=w_remote)
                                    if self.use_rda and "embed" not in k.lower() and "lm_head" not in k.lower():
                                        comb_norm = float(d_comb_g.norm().item())
                                        if comb_norm > 1e-12:
                                            target_norm = w_main * d0_norm_g + w_remote * float(d1_g.norm().item())
                                            d_comb_g.mul_(target_norm / comb_norm)
                                    del d1_g, d0_g
                                else:
                                    d_comb_g = d0_g
                                m_buf_g = m_buf.to(device=dev)
                                m32_g = m_buf_g.float().mul_(eff_outer_mom).add_(d_comb_g)
                                store_state_(m_buf_g, m32_g, sr_gen_g)
                                u_exact_g = d_comb_g.add_(m32_g, alpha=eff_outer_mom).mul_(-eff_outer_lr)
                                del m32_g
                                ef_buf = None
                                ef_buf_g = None
                                if use_coupled_int4:
                                    ef_buf = self._ensure_outer_ef_locked(k, ref)
                                    ef_buf_g = ef_buf.to(device=dev)
                                    u_eff_g = u_exact_g.add_(ef_buf_g.float())
                                    del u_exact_g
                                    entry_g, packed_g, scales_g, small_g, u_hat_g = quantize_int4_tensor(
                                        u_eff_g, group_size=self.pull_group_size, small_threshold=self.small_threshold
                                    )
                                    store_state_(ef_buf_g, u_eff_g.sub_(u_hat_g), sr_gen_g)
                                    del u_eff_g
                                    packed_c = packed_g.cpu() if packed_g is not None else None
                                    scales_c = scales_g.cpu() if scales_g is not None else None
                                    small_c = small_g.cpu() if small_g is not None else None
                                    del packed_g, scales_g, small_g
                                    applied_g = u_hat_g
                                else:
                                    applied_g = u_exact_g
                                    entry_g = packed_c = scales_c = small_c = None
                                ref_g.add_(applied_g)
                                dst_param.copy_(ref_g.to(dtype=dst_param.dtype))
                                ref_c = ref_g.cpu()
                                m_buf_c = m_buf_g.cpu()
                                ef_buf_c = ef_buf_g.cpu() if ef_buf_g is not None else None
                                applied_c = applied_g.cpu() if (not use_coupled_int4 and (live_peer_used or remote_push is not None)) else None
                                del ref_g, m_buf_g, ef_buf_g, applied_g
                                ref.copy_(ref_c)
                                m_buf.copy_(m_buf_c)
                                if ef_buf is not None and ef_buf_c is not None:
                                    ef_buf.copy_(ef_buf_c)
                                main_sq_sum += d0_norm_g * d0_norm_g
                                main_tensor_ps[k] = d0_norm_g / float(main_steps)
                                if use_coupled_int4:
                                    assert entry_g is not None
                                    entry_g["name"] = k
                                    if entry_g["kind"] == "int4":
                                        assert packed_c is not None and scales_c is not None
                                        entry_g["p_off"] = p_off
                                        entry_g["p_len"] = int(packed_c.numel())
                                        entry_g["s_off"] = s_off
                                        entry_g["s_len"] = int(scales_c.numel())
                                        p_off += entry_g["p_len"]
                                        s_off += entry_g["s_len"]
                                        pull_packed_parts.append(packed_c)
                                        pull_scale_parts.append(scales_c)
                                    else:
                                        assert small_c is not None
                                        entry_g["off"] = f_off
                                        entry_g["len"] = int(small_c.numel())
                                        f_off += entry_g["len"]
                                        pull_small_parts.append(small_c)
                                    pull_layout.append(entry_g)
                                elif applied_c is not None:
                                    pull_fp32_map[k] = applied_c
                                gpu_done = True
                        except torch.cuda.OutOfMemoryError:
                            torch.cuda.empty_cache()
                            gpu_done = False
                    if gpu_done:
                        gpu_merge_tensors += 1
                        continue
                    cpu_merge_tensors += 1

                    transfer_start = time.perf_counter()
                    main_value = dst_param.detach().float().cpu()
                    readback_s += time.perf_counter() - transfer_start
                    d0 = ref - main_value
                    del main_value
                    d0_norm = float(torch.linalg.vector_norm(d0).item())
                    main_sq_sum += d0_norm * d0_norm
                    main_tensor_ps[k] = d0_norm / float(main_steps)
                    if remote_participated:
                        if remote_int4_entries is not None and push_tensors is not None:
                            d1 = _dequant_int4_entry(
                                remote_int4_entries[k],
                                push_tensors["int4_packed"],
                                push_tensors["int4_scales"],
                                push_tensors["small_fp32"],
                                tuple(int(s) for s in ref.shape),
                                device=torch.device("cpu"),
                            )
                        else:
                            d1 = _next_remote(k)
                        d_comb = d0 * w_main + d1 * w_remote
                        if self.use_rda and ref.ndim >= 2 and "embed" not in k.lower() and "lm_head" not in k.lower():
                            comb_norm = float(d_comb.norm().item())
                            if comb_norm > 1e-12:
                                target_norm = w_main * float(d0.norm().item()) + w_remote * float(d1.norm().item())
                                d_comb = d_comb * (target_norm / comb_norm)
                    else:
                        d_comb = d0

                    m32 = m_buf.float()
                    m32.mul_(eff_outer_mom).add_(d_comb)
                    store_state_(m_buf, m32, self._sr_gen)
                    # Nesterov outer update: u_exact = -outer_lr * (d + mu * m)
                    u_exact = (d_comb + eff_outer_mom * m32).mul_(-eff_outer_lr)

                    if use_coupled_int4:
                        ef_buf = self._ensure_outer_ef_locked(k, ref)
                        u_eff = u_exact + ef_buf.float()
                        entry, packed, scales, small, u_hat = quantize_int4_tensor(
                            u_eff, group_size=self.pull_group_size, small_threshold=self.small_threshold
                        )
                        store_state_(ef_buf, u_eff - u_hat, self._sr_gen)
                        entry["name"] = k
                        if entry["kind"] == "int4":
                            assert packed is not None and scales is not None
                            entry["p_off"] = p_off
                            entry["p_len"] = int(packed.numel())
                            entry["s_off"] = s_off
                            entry["s_len"] = int(scales.numel())
                            p_off += entry["p_len"]
                            s_off += entry["s_len"]
                            pull_packed_parts.append(packed)
                            pull_scale_parts.append(scales)
                        else:
                            assert small is not None
                            entry["off"] = f_off
                            entry["len"] = int(small.numel())
                            f_off += entry["len"]
                            pull_small_parts.append(small)
                        pull_layout.append(entry)
                        applied = u_hat
                    else:
                        applied = u_exact
                        if live_peer_used or remote_push is not None:
                            pull_fp32_map[k] = applied.clone()

                    # Apply in fp32 to coordinator master weights AND back to Main model (zero bf16 truncation).
                    ref.add_(applied)
                    transfer_start = time.perf_counter()
                    dst_param.copy_(ref.to(device=dst_param.device, dtype=dst_param.dtype))
                    writeback_s += time.perf_counter() - transfer_start
            finally:
                gpu_push_tensors = None

            aliases_started_at = time.perf_counter()
            for alias, primary in self.aliases.items():
                if alias in cur_main and primary in cur_main and cur_main[alias].data_ptr() != cur_main[primary].data_ptr():
                    cur_main[alias].copy_(cur_main[primary])
            finalized_started_at = time.perf_counter()

            self.version += 1
            self.sync_rounds += 1
            if remote_participated:
                self.remote_sync_rounds += 1
                self.r_ema = r_ema_next
            main_norm = math.sqrt(main_sq_sum)
            main_norm_ps = main_norm / float(main_steps)
            if math.isfinite(main_norm_ps):
                self._main_ps_last = main_norm_ps
                self._main_ps_tensor_last = main_tensor_ps
            self.global_tokens_seen += int(main_tokens) + (r_tokens if remote_participated else 0)
            self.total_inner_steps += int(main_steps) + (r_steps if remote_participated else 0)
            sched = self.schedule_state()
            training_complete = bool(is_final) or (
                self.schedule is not None
                and hasattr(self.schedule, "total")
                and self.global_tokens_seen >= int(self.schedule.total)
            )
            if training_complete:
                self.training_complete = True
            if self._compute_fp8_decay_active(self.global_tokens_seen):
                self.fp8_decay_active = True

            pull_tensors: dict[str, torch.Tensor] | None = None
            pull_meta: dict[str, Any] | None = None
            pull_wire_bytes = 0
            if use_coupled_int4:
                pull_tensors = {
                    "int4_packed": torch.cat(pull_packed_parts) if pull_packed_parts else torch.empty(0, dtype=torch.uint8),
                    "int4_scales": torch.cat(pull_scale_parts) if pull_scale_parts else torch.empty(0, dtype=torch.bfloat16),
                    "small_fp32": torch.cat(pull_small_parts) if pull_small_parts else torch.empty(0, dtype=torch.float32),
                }
                pull_wire_bytes = sum(t.numel() * t.element_size() for t in pull_tensors.values())
                pull_meta = {
                    "codec": "int4_g64",
                    "group_size": self.pull_group_size,
                    "layout": pull_layout,
                    "version": self.version,
                    "wire_bytes": pull_wire_bytes,
                    "r_ema": round(self.r_ema, 6),
                    "training_complete": bool(training_complete),
                    "fp8_decay_active": bool(self.fp8_decay_active),
                    **sched,
                }
            elif live_peer_used or remote_push is not None:
                pull_tensors = pull_fp32_map
                pull_wire_bytes = sum(t.numel() * t.element_size() for t in pull_tensors.values())
                pull_meta = {
                    "codec": "fp32_exact",
                    "version": self.version,
                    "wire_bytes": pull_wire_bytes,
                    "r_ema": round(self.r_ema, 6),
                    "training_complete": bool(training_complete),
                    "fp8_decay_active": bool(self.fp8_decay_active),
                    **sched,
                }

            if live_peer_used and peer is not None and pull_tensors is not None and pull_meta is not None:
                send_meta = {**pull_meta, "step": peer.session_round, "microbatch": 0}
                peer.base_version = self.version
                peer.session_round += 1
                if self.async_pull_tx and not training_complete:
                    tx_ch = peer.channel
                    tx_tensors = pull_tensors
                    err_box: list[BaseException | None] = [None]

                    def _tx_pull() -> None:
                        try:
                            tx_ch.send(_TAG_PULL, tx_tensors, send_meta)
                            tx_ch.flush()
                        except Exception as exc:  # noqa: BLE001 - any failure must reach _join_pull_tx, never die silently
                            err_box[0] = exc

                    th = threading.Thread(target=_tx_pull, name="diloco-pull-tx", daemon=True)
                    self._pull_tx_peer = peer
                    self._pull_tx_err = err_box
                    self._pull_tx_thread = th
                    th.start()
                else:
                    try:
                        peer.channel.send(_TAG_PULL, pull_tensors, send_meta)
                        peer.channel.flush()
                    except (pp_transport.TransportError, OSError) as exc:
                        self._drop_peer_locked(f"remote pull send failed: {exc}")
            elif self._peer is not None and not live_peer_used and self._peer.base_version != self.version:
                # Peer stayed at the previous version during a solo round; close so it reconnects with a fresh snapshot.
                self._drop_peer_locked("version advanced past idle peer")

            if remote_participated and r_wid:
                ws = self.worker_stats.setdefault(
                    r_wid, {"tokens_total": 0, "steps_total": 0, "rounds": 0, "r_ema": r_round}
                )
                ws["tokens_total"] += r_tokens
                ws["steps_total"] += r_steps
                ws["rounds"] += 1
                ws["r_ema"] = 0.7 * float(ws["r_ema"]) + 0.3 * r_round
                ws["last_version"] = self.version
                r_ema_rec = float(ws["r_ema"])
            else:
                r_ema_rec = float(self.r_ema)

            ended_at = time.perf_counter()
            # Host-observed durations. Do not insert extra device barriers:
            # queued writebacks can be charged to a subsequent blocking read.
            breakdown_s = {
                "local_validate": validated_at - t0,
                "prior_pull_wait": pull_joined_at - validated_at,
                "peer_receive": peer_receive_s,
                "round_prepare": max(0.0, merge_started_at - pull_joined_at - peer_receive_s),
                "main_readback_host": readback_s,
                "outer_math_and_codec": max(0.0, aliases_started_at - merge_started_at - readback_s - writeback_s),
                "main_writeback_host": writeback_s,
                "aliases": finalized_started_at - aliases_started_at,
                "finalize": ended_at - finalized_started_at,
            }
            rec: dict[str, Any] = {
                "version": self.version,
                "sync_rounds": self.sync_rounds,
                "main_tokens": int(main_tokens),
                "main_steps": int(main_steps),
                "remote_tokens": int(r_tokens) if remote_participated else 0,
                "remote_steps": int(r_steps) if remote_participated else 0,
                "remote_worker_id": r_wid if remote_participated else None,
                "remote_participated": remote_participated,
                "weight_main": round(w_main, 6),
                "weight_remote": round(w_remote, 6),
                "merge_weights": self.merge_weights,
                "outer_lr_used": round(eff_outer_lr, 6),
                "outer_mom_used": round(eff_outer_mom, 6),
                "r_round": round(r_round, 4),
                "r_ema": round(r_ema_rec, 4),
                "training_complete": bool(training_complete),
                "fp8_decay_active": bool(self.fp8_decay_active),
                "push_wire_bytes": push_wire_bytes,
                "pull_wire_bytes": pull_wire_bytes,
                "apply_ms": round((ended_at - t0) * 1000.0, 2),
                "apply_breakdown_ms": {key: round(seconds * 1000.0, 2) for key, seconds in breakdown_s.items()},
                "gpu_merge_tensors": gpu_merge_tensors,
                "cpu_merge_tensors": cpu_merge_tensors,
                **sched,
            }
            if remote_rejected_reason is not None:
                rec["remote_rejected"] = remote_rejected_reason
            if remote_skipped_reason is not None:
                rec["remote_skipped_reason"] = remote_skipped_reason
                rec["remote_skipped_tokens"] = int(skipped_r_tokens)
                rec["remote_skipped_steps"] = int(skipped_r_steps)
                if remote_skipped_reason == "too_few_steps":
                    rec["remote_min_steps_required"] = int(remote_min_steps_required)
            rec["main_delta_norm"] = _finite_or_none(main_norm)
            rec["main_delta_norm_per_step"] = _finite_or_none(main_norm_ps)
            if norm_ran:
                gate_rejected = remote_skipped_reason in ("delta_nonfinite", "delta_norm_outlier", "delta_norm_tensor_outlier")
                self._delta_gate_reject_streak = self._delta_gate_reject_streak + 1 if gate_rejected else 0
                rec["remote_delta_gate_reject_streak"] = self._delta_gate_reject_streak
                rec["remote_delta_norm"] = _finite_or_none(norm_global)
                rec["remote_delta_norm_per_step"] = _finite_or_none(norm_global_ps)
                rec["remote_delta_norm_ratio"] = _finite_or_none(norm_ratio)
                rec["remote_delta_ref_source"] = norm_ref_source
                rec["remote_delta_worst_tensor"] = norm_worst_key
                rec["remote_delta_worst_tensor_rel_ratio"] = _finite_or_none(norm_worst_rel)
                rec["remote_delta_norm_s"] = norm_prepass_s
                rec["remote_delta_norm_device"] = norm_device
                if norm_nonfinite_key is not None:
                    rec["remote_delta_nonfinite_tensor"] = norm_nonfinite_key
            self.history.append(rec)
            # Attach pull payload only for direct in-process callers (not over network).
            if remote_push is not None and pull_tensors is not None and pull_meta is not None:
                rec["_pull_bundle"] = (pull_tensors, pull_meta)
            return rec

    def state_dict(self, *, include_round_anchor: bool = False) -> dict[str, Any]:
        """Clone the training tensors. History retains its existing shallow record references.

        Only mid-round restores need a copy of the round anchor.
        """
        with self.lock:
            return self._state_dict_locked(include_round_anchor=include_round_anchor, clone_tensors=True)

    @contextmanager
    def checkpoint_state(self, *, include_round_anchor: bool = False) -> Iterator[dict[str, Any]]:
        """Borrow detached CPU tensors for a private, synchronous checkpoint save only.

        The caller must treat tensors as read-only, discard the state before leaving
        this context, and never invoke a coordinator mutator inside it. The writer
        gate is held through serialization; self.lock is released before yielding
        so transport and peer handshakes can proceed. Metadata and RNG state are owned.
        """
        with self._checkpoint_writer_gate:
            with self.lock:
                state = self._state_dict_locked(include_round_anchor=include_round_anchor, clone_tensors=False)
            yield state

    def _state_dict_locked(self, *, include_round_anchor: bool, clone_tensors: bool) -> dict[str, Any]:
        """Build state under self.lock; borrowed tensor callers also hold the writer gate."""
        def snapshot_tensor(tensor: torch.Tensor) -> torch.Tensor:
            detached = tensor.detach().cpu()
            return detached.clone() if clone_tensors else detached

        history = list(self.history[-200:])
        if not clone_tensors:
            # Records contain scalar schedule/round data, plus an optional direct-
            # caller pull bundle. Own its metadata without cloning payload tensors.
            history = [dict(record) for record in history]
            for record in history:
                if "_pull_bundle" in record:
                    tensors, metadata = record["_pull_bundle"]
                    record["_pull_bundle"] = (
                        {key: tensor.detach().cpu() for key, tensor in tensors.items()},
                        copy.deepcopy(metadata),
                    )

        out: dict[str, Any] = {
            "format_version": _DILOCO_V2_FORMAT_VERSION,
            "version": self.version,
            "global_tokens_seen": self.global_tokens_seen,
            "total_inner_steps": self.total_inner_steps,
            "sync_rounds": self.sync_rounds,
            "remote_sync_rounds": self.remote_sync_rounds,
            "training_complete": bool(self.training_complete),
            "fp8_decay_active": bool(self.fp8_decay_active),
            "r_ema": float(self.r_ema),
            "t_n1_ema": float(self.t_n1_ema),
            "t_prep_ema": float(self.t_prep_ema),
            "outer_lr": self.outer_lr,
            "outer_momentum": self.outer_momentum,
            "auto_outer_lr": bool(self.auto_outer_lr),
            "outer_warmup_rounds": int(self.outer_warmup_rounds),
            "use_rda": bool(self.use_rda),
            "momentum_dtype": str(self.momentum_dtype),
            "pull_codec": self.pull_codec,
            "pull_group_size": self.pull_group_size,
            "ef_dtype": str(self.ef_dtype),
            "momentum": {k: snapshot_tensor(v) for k, v in self.momentum.items()},
            "outer_ef": {k: snapshot_tensor(v) for k, v in self.outer_ef.items()},
            "sr_generator_state": self._sr_gen.get_state().cpu().clone(),
            "worker_stats": json.loads(json.dumps(self.worker_stats)),
            "main_ps_last": None if self._main_ps_last is None else float(self._main_ps_last),
            "main_ps_tensor_last": {str(k): float(v) for k, v in self._main_ps_tensor_last.items()},
            "delta_gate_reject_streak": int(self._delta_gate_reject_streak),
            "history": history,
        }
        if include_round_anchor:
            out["round_anchor"] = {k: snapshot_tensor(v) for k, v in self.weights.items()}
        return out

    def load_state_dict(self, state: Mapping[str, Any], model: torch.nn.Module | None = None) -> None:
        if not isinstance(state, Mapping):
            raise ValueError(f"Expected coordinator state_dict mapping, got {type(state).__name__}")
        if int(state.get("format_version", -1)) != _DILOCO_V2_FORMAT_VERSION:
            raise ValueError(f"Unsupported DiLoCo coordinator state format_version={state.get('format_version')!r}")
        restored_anchor = False
        with self._checkpoint_writer_gate, self.lock:
            self.version = int(state["version"])
            self.global_tokens_seen = int(state["global_tokens_seen"])
            self.total_inner_steps = int(state["total_inner_steps"])
            self.sync_rounds = int(state["sync_rounds"])
            self.remote_sync_rounds = int(state.get("remote_sync_rounds", 0))
            self.training_complete = bool(state.get("training_complete", False))
            self.fp8_decay_active = bool(state.get("fp8_decay_active", False)) or self._compute_fp8_decay_active(
                self.global_tokens_seen
            )
            self.r_ema = float(state.get("r_ema", 0.0))
            self.t_n1_ema = float(state.get("t_n1_ema", 0.0))
            self.t_prep_ema = float(state.get("t_prep_ema", 0.0))
            saved_mom = state.get("momentum") or {}
            for k, dst in self.momentum.items():
                if k not in saved_mom:
                    raise ValueError(f"Coordinator state missing momentum key {k!r}")
                src = saved_mom[k]
                if tuple(src.shape) != tuple(dst.shape):
                    raise ValueError(f"Coordinator momentum shape mismatch for {k!r}")
                dst.copy_(src.to(device="cpu", dtype=self.momentum_dtype))
            saved_ef = state.get("outer_ef") or {}
            self.outer_ef = {}
            for k, src in saved_ef.items():
                if k not in self.weights:
                    raise ValueError(f"Coordinator state has unknown outer_ef key {k!r}")
                if tuple(src.shape) != tuple(self.weights[k].shape):
                    raise ValueError(f"Coordinator outer_ef shape mismatch for {k!r}")
                self.outer_ef[k] = src.to(device="cpu", dtype=self.ef_dtype).clone()
            saved_anchor = state.get("round_anchor")
            if isinstance(saved_anchor, Mapping):
                for k, dst in self.weights.items():
                    if k not in saved_anchor:
                        raise ValueError(f"Coordinator round_anchor missing key {k!r}")
                    src = saved_anchor[k]
                    if tuple(src.shape) != tuple(dst.shape):
                        raise ValueError(f"Coordinator round_anchor shape mismatch for {k!r}")
                    dst.copy_(src.to(device="cpu", dtype=dst.dtype))
                restored_anchor = True
            sr_state = state.get("sr_generator_state")
            if isinstance(sr_state, torch.Tensor):
                self._sr_gen.set_state(sr_state.cpu())
            self.worker_stats = dict(state.get("worker_stats") or {})
            self.history = list(state.get("history") or [])
            # Finite and >= 0 round-trips exactly (the live code stores 0.0 for a tensor or round that did not move);
            # NaN, inf and negatives are corrupt and fall back to the "current_main" reference.
            saved_main_ps = state.get("main_ps_last")
            self._main_ps_last = (
                float(saved_main_ps) if saved_main_ps is not None and 0.0 <= float(saved_main_ps) < math.inf else None
            )
            self._main_ps_tensor_last = {
                str(k): float(v)
                for k, v in (state.get("main_ps_tensor_last") or {}).items()
                if 0.0 <= float(v) < math.inf
            }
            self._delta_gate_reject_streak = max(0, int(state.get("delta_gate_reject_streak", 0)))
            if model is not None and not restored_anchor:
                self._sync_weights_from_model_locked(model)


class AsymmetricDiLoCoWorker:
    """Remote worker client (Node1) speaking SparseLoCo v2 over 8-stream ``pp_transport.Channel``."""

    def __init__(
        self,
        host: str,
        port: int,
        worker_id: str,
        key: pp_transport.PreSharedKey,
        *,
        density: float = 0.03,
        block_size: int = _DCT_MAX_BLOCK,
        push_codec: str = "dense_int4",
        push_ef: bool | None = None,
        ef_dtype: str | torch.dtype = "bf16",
        small_threshold: int = _DEFAULT_SMALL_THRESHOLD,
        fp16_patch_h2d: bool = False,
        config: pp_transport.ChannelConfig | None = None,
    ) -> None:
        if push_codec not in ("dct64_int4", "dense_int4"):
            raise ValueError(f"push_codec must be 'dct64_int4' or 'dense_int4', got {push_codec!r}")
        self.host = str(host)
        self.port = int(port)
        self.worker_id = str(worker_id)
        self.key = key
        self.density = float(density)
        self.block_size = int(block_size)
        self.push_codec = str(push_codec)
        self.push_ef = (self.push_codec == "dct64_int4") if push_ef is None else bool(push_ef)
        self.ef_dtype: torch.dtype = resolve_state_dtype(ef_dtype)
        self.small_threshold = int(small_threshold)
        self.fp16_patch_h2d = bool(fp16_patch_h2d)
        self.config = config or pp_transport.ChannelConfig(
            run_id="orrery-diloco-v2",
            n_streams=8,
            recv_timeout=1800.0,
            send_timeout=120.0,
            progress_timeout=60.0,
            heartbeat_interval=DEFAULT_DILOCO_HEARTBEAT_INTERVAL_S,
            missed_heartbeats=DEFAULT_DILOCO_MISSED_HEARTBEATS,
        )
        self.channel: pp_transport.Channel | None = None
        self.base_version = 0
        self.global_tokens_seen = 0
        self.lr_mult: float | None = None
        self.phase: str = "unknown"
        self.r_ema: float = 0.0
        self.training_complete: bool = False
        self.fp8_decay_active: bool = False
        self.anchor: dict[str, torch.Tensor] = {}
        self.error_feedback: dict[str, torch.Tensor] = {}
        self._sr_gen = torch.Generator(device="cpu")
        self._sr_gen.manual_seed(_DILOCO_SR_SEED + 1)
        self._session_round = 0
        self.sync_rounds = 0
        self._rx_signal_seq = 0
        self._sync_requested_round = -1

    def connect_and_pull(self, model: torch.nn.Module, *, timeout: float | None = None) -> dict[str, Any]:
        """Connect out to Main's ``Listener``, pull the full fp32 snapshot, and anchor on it."""
        self.close()
        ch = pp_transport.connect(self.host, self.port, self.key, config=self.config, timeout=timeout)
        try:
            meta = recv_fp32_snapshot(ch, model, step=0, timeout=timeout)
        except BaseException:
            ch.close(timeout=1.0)
            raise
        self.channel = ch
        self._session_round = 0
        self._rx_signal_seq = 0
        self._sync_requested_round = -1
        self.base_version = int(meta.get("version", 0))
        self.global_tokens_seen = int(meta.get("global_tokens_seen", 0))
        self.lr_mult = meta.get("lr_mult")
        self.phase = str(meta.get("phase", "unknown"))
        self.r_ema = float(meta.get("r_ema", self.r_ema))
        self.training_complete = bool(meta.get("training_complete", False))
        self.fp8_decay_active = bool(self.fp8_decay_active or meta.get("fp8_decay_active", False))
        aliases = tied_state_aliases(model)
        self.anchor = {
            k: v.detach().float().cpu().clone()
            for k, v in canonical_state_dict(model).items()
            if v.is_floating_point() and k not in aliases
        }
        return {
            "version": self.base_version,
            "global_tokens_seen": self.global_tokens_seen,
            "lr_mult": self.lr_mult,
            "phase": self.phase,
            "r_ema": self.r_ema,
            "training_complete": self.training_complete,
            "fp8_decay_active": self.fp8_decay_active,
        }

    def should_sync(self) -> bool:
        """Non-blocking check for Coordinator's ``SYNC_SOON`` signal."""
        if self.channel is None:
            return False
        while True:
            try:
                val = self.channel.recv_scalar(_TAG_SYNC_SOON, step=self._rx_signal_seq, timeout=0.0)
                self._rx_signal_seq += 1
                self._sync_requested_round = max(self._sync_requested_round, int(round(val)))
            except pp_transport.RecvTimeout:
                break
        return self._sync_requested_round >= self._session_round

    @torch.no_grad()
    def apply_pull_bundle(
        self,
        model: torch.nn.Module,
        pull_tensors: Mapping[str, torch.Tensor],
        pull_meta: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Apply a coupled delta-pull bundle in fp32 (or optional FP16-patch H2D) to ``self.anchor`` and ``model``."""
        cur = canonical_state_dict(model)
        aliases = tied_state_aliases(model)
        # iter_unpack_v2_delta validates eagerly before yielding a single tensor.
        for name, u_hat in iter_unpack_v2_delta(pull_tensors, pull_meta, self.anchor):
            self.anchor[name].add_(u_hat)
            dst = cur[name]
            if (
                self.fp16_patch_h2d
                and dst.is_floating_point()
                and dst.dtype == torch.float32
                and dst.ndim >= 2
                and dst.numel() > self.small_threshold
            ):
                cur_cpu = dst.detach().float().cpu()
                delta_patch = self.anchor[name] - cur_cpu
                if float(delta_patch.abs().max().item()) <= 60000.0:
                    patch_fp16 = delta_patch.to(torch.float16)
                    # Sync anchor BEFORE mutating dst in place (cur_cpu aliases dst when dst is on CPU).
                    self.anchor[name].copy_(cur_cpu + patch_fp16.float())
                    dst.add_(patch_fp16.to(device=dst.device, dtype=dst.dtype))
                    continue
            dst.copy_(self.anchor[name].to(device=dst.device, dtype=dst.dtype))
        for alias, primary in aliases.items():
            if alias in cur and primary in cur and cur[alias].data_ptr() != cur[primary].data_ptr():
                cur[alias].copy_(cur[primary])
        self.base_version = int(pull_meta.get("version", self.base_version + 1))
        self.global_tokens_seen = int(pull_meta.get("global_tokens_seen", self.global_tokens_seen))
        self.lr_mult = pull_meta.get("lr_mult", self.lr_mult)
        self.phase = str(pull_meta.get("phase", self.phase))
        if "r_ema" in pull_meta and pull_meta["r_ema"] is not None:
            self.r_ema = float(pull_meta["r_ema"])
        self.training_complete = bool(pull_meta.get("training_complete", self.training_complete))
        self.fp8_decay_active = bool(self.fp8_decay_active or pull_meta.get("fp8_decay_active", False))
        return {
            "pulled_version": self.base_version,
            "global_tokens_seen": self.global_tokens_seen,
            "lr_mult": self.lr_mult,
            "phase": self.phase,
            "r_ema": self.r_ema,
            "training_complete": self.training_complete,
            "fp8_decay_active": self.fp8_decay_active,
            "pull_wire_bytes": int(pull_meta.get("wire_bytes", 0)),
        }

    def push_and_pull(
        self,
        model: torch.nn.Module,
        *,
        local_steps: int,
        local_tokens: int,
        step_time_s: float | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Compress local pseudo-gradient, push over 8-stream ``pp_transport``, and apply coupled fp32 delta-pull."""
        if self.channel is None or not self.anchor:
            raise RuntimeError("AsymmetricDiLoCoWorker.connect_and_pull(model) must be called before push_and_pull")
        if int(local_steps) < 1 or int(local_tokens) < 1:
            raise ValueError(f"local_steps and local_tokens must be >= 1, got {(local_steps, local_tokens)}")
        prep_t0 = time.perf_counter()
        cur = canonical_state_dict(model)

        def _stream_delta() -> Iterator[tuple[str, torch.Tensor]]:
            for k, prev in self.anchor.items():
                yield k, prev - cur[k].detach().float().cpu()

        ef_in = self.error_feedback if self.push_ef else None
        next_ef: dict[str, torch.Tensor] | None = {} if self.push_ef else None
        if self.push_codec == "dct64_int4":
            push_tensors, push_meta = pack_dct_delta(
                _stream_delta(),
                ef_in,
                density=self.density,
                block_size=self.block_size,
                small_threshold=self.small_threshold,
                ef_dtype=self.ef_dtype,
                new_error_feedback=next_ef,
                sr_generator=self._sr_gen,
            )
        else:
            push_tensors, push_meta = pack_int4_delta(
                _stream_delta(),
                ef_in,
                small_threshold=self.small_threshold,
                ef_dtype=self.ef_dtype,
                new_error_feedback=next_ef,
                sr_generator=self._sr_gen,
            )

        prep_s = time.perf_counter() - prep_t0
        send_meta: dict[str, Any] = {
            **push_meta,
            "step": self._session_round,
            "microbatch": 0,
            "worker_id": self.worker_id,
            "base_version": self.base_version,
            "local_steps": int(local_steps),
            "local_tokens": int(local_tokens),
            "worker_prep_s": round(prep_s, 4),
        }
        if step_time_s is not None and math.isfinite(float(step_time_s)) and float(step_time_s) > 0.0:
            send_meta["worker_step_s"] = round(float(step_time_s), 4)
        self.channel.send(_TAG_PUSH, push_tensors, send_meta, timeout=timeout)
        self.channel.flush(timeout=timeout)
        pull_tensors, pull_meta = self.channel.recv(
            _TAG_PULL, step=self._session_round, microbatch=0, timeout=timeout
        )
        # Commit updated error feedback only after the round completes.
        if next_ef is not None:
            self.error_feedback = next_ef
        else:
            self.error_feedback.clear()
        rec = self.apply_pull_bundle(model, pull_tensors, pull_meta)
        self._session_round += 1
        self.sync_rounds += 1
        rec["push_wire_bytes"] = int(push_meta["wire_bytes"])
        rec["compression_ratio"] = push_meta["compression_ratio"]
        rec["local_steps"] = int(local_steps)
        rec["local_tokens"] = int(local_tokens)
        return rec

    def sync_global_grad_norm(
        self,
        local_grad_norm: float | torch.Tensor,
        *,
        step: int | None = None,
        timeout: float | None = None,
    ) -> float:
        """Synchronize global gradient L2 norm with the connected coordinator via ``pp_transport.sync_global_grad_norm``."""
        if self.channel is None:
            raise RuntimeError(
                "AsymmetricDiLoCoWorker.connect_and_pull(model) must be called before sync_global_grad_norm"
            )
        eff_step = self._session_round if step is None else int(step)
        return pp_transport.sync_global_grad_norm(
            self.channel, local_grad_norm, step=eff_step, timeout=timeout
        )

    def close(self) -> None:
        if self.channel is not None:
            self.channel.close(timeout=2.0)
            self.channel = None

    def state_dict(self) -> dict[str, Any]:
        return {
            "format_version": _DILOCO_V2_FORMAT_VERSION,
            "worker_id": self.worker_id,
            "base_version": self.base_version,
            "global_tokens_seen": self.global_tokens_seen,
            "r_ema": float(self.r_ema),
            "training_complete": bool(self.training_complete),
            "fp8_decay_active": bool(self.fp8_decay_active),
            "ef_dtype": str(self.ef_dtype),
            "error_feedback": {k: v.detach().cpu().clone() for k, v in self.error_feedback.items()},
            "sr_generator_state": self._sr_gen.get_state().cpu().clone(),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if not isinstance(state, Mapping):
            raise ValueError(f"Expected worker state_dict mapping, got {type(state).__name__}")
        if int(state.get("format_version", -1)) != _DILOCO_V2_FORMAT_VERSION:
            raise ValueError(f"Unsupported DiLoCo worker state format_version={state.get('format_version')!r}")
        self.base_version = int(state.get("base_version", 0))
        self.global_tokens_seen = int(state.get("global_tokens_seen", 0))
        self.r_ema = float(state.get("r_ema", 0.0))
        self.training_complete = bool(state.get("training_complete", False))
        self.fp8_decay_active = bool(state.get("fp8_decay_active", False))
        saved_ef = state.get("error_feedback") or {}
        if self.push_ef:
            self.error_feedback = {
                k: v.to(device="cpu", dtype=self.ef_dtype).clone() for k, v in saved_ef.items()
            }
        else:
            self.error_feedback = {}
        sr_state = state.get("sr_generator_state")
        if isinstance(sr_state, torch.Tensor):
            self._sr_gen.set_state(sr_state.cpu())

