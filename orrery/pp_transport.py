"""Point-to-point tensor transport for the two-host pipeline (PIPELINE-1B-2GPU design, sections 4.3, 4.6, 4.7).

One process listens (``serve`` / ``Listener``, main in the design) and its peer connects out (``connect``, Node1), so
the connecting host needs no inbound firewall rule. Both get a ``Channel``:

- ``send(tag, tensors, meta)`` / ``recv(tag, step=..., microbatch=...) -> (tensors, meta)`` move a framed dict of
  tensors. ``meta`` carries the integer ``step`` and ``microbatch`` ids plus any JSON values; the receiver states the
  ids it expects and a mismatch is a ``FrameSequenceError`` that aborts the channel. Per tag, (step, microbatch) must
  strictly increase, and every frame carries a per-direction sequence number that must arrive without gaps.
- ``send_scalar`` / ``recv_scalar`` / ``allreduce_scalar`` exchange float64 scalars (grad norms, clip coefficients,
  finite flags). ``allreduce_scalar`` is computed on the listening side only and sent back, so both sides return the
  same bits whatever their CPU kernels do.

Wire: one control socket (TCP_NODELAY) carries headers, scalars, credits, heartbeats and close/abort; ``n_streams``
data sockets per direction (each used one way) carry payload bytes. A frame is a control message whose JSON header
lists (name, dtype, shape, offset, nbytes) per tensor, the tag, step, microbatch and sequence number; its payload is
the exact bytes of every tensor (64-byte aligned, zero padding) striped over the data streams in contiguous segments
and reassembled in place. Nothing is converted: the receiver gets the sender's bytes.

Security (authentication and integrity only; NOTHING IS ENCRYPTED, anyone on the cable can read tensors):
- A pre-shared key (``PreSharedKey``, >= 32 bytes, from a key file or an env var the caller names; never a literal)
  drives a mutual HMAC-SHA256 challenge-response at connect with fresh 32-byte nonces from both sides. Session keys
  are derived per direction from the key and the transcript, so a recorded session cannot be replayed into another
  and one direction's messages cannot be reflected back.
- Every control message carries an HMAC over an implicit per-direction counter, its header and body; every frame
  additionally carries an HMAC over its header and payload, checked before the frame is delivered. Comparisons use
  ``hmac.compare_digest``. A bad MAC aborts the channel with ``AuthenticationError``.
- Data sockets are bound to the session by an HMAC proof. The listener requires the peer's source address
  (``allowed_peer``) unless the caller passes ``allow_any_peer=True``, which is logged. Silent, malformed or
  unauthenticated connections are closed after ``preauth_timeout`` and skipped, so they cannot fail the accept;
  a host on the link can still delay it by up to ``preauth_timeout`` per connection it opens.
- The key never appears in reprs, exception text or logs, and ``PreSharedKey`` refuses to pickle.

Reliability: every blocking wait has a timeout. A heartbeat thread sends every ``heartbeat_interval`` seconds and
declares the peer lost after ``missed_heartbeats`` intervals of silence; socket errors, EOF and a data stream with no
progress for ``progress_timeout`` seconds also raise ``PeerLost`` (``PeerAborted`` when the peer reported an error).
There are no retries after the handshake, frames are delivered only whole and verified, and a failed channel stays
failed: every later call raises the same error class.

Flow control: each tag has ``max_inflight`` credits (default 2, double buffering). ``send`` stages the tensors into a
host buffer and returns; it blocks only while the receiver holds ``max_inflight`` unconsumed frames of that tag.
Device tensors are staged through pinned host buffers on a dedicated copy stream when CUDA is present (ROCm measured
no gain from pinning, so the default pins only on CUDA builds; ``ChannelConfig.pin_memory`` overrides).

Threads (all daemon, per channel): control reader, heartbeat, send pump, frame assembler, one writer per outgoing data
stream and one reader per incoming data stream. ``Channel`` methods are thread-safe; frames of one tag must come from
one sending thread (or be ordered by the caller), otherwise the strict (step, microbatch) order check fires.

Dependencies: Python stdlib and torch only.
"""

from __future__ import annotations

import collections
import ctypes
import hashlib
import hmac
import ipaddress
import json
import logging
import math
import os
import queue
import secrets
import socket
import string
import struct
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import torch

log = logging.getLogger("orrery.pp_transport")

PROTO_VERSION = 1
MAGIC = b"ORPP"
KEY_FILE_ENV = "ORRERY_PP_SECRET_FILE"
MIN_KEY_BYTES = 32

_ALIGN = 64
_MIN_STRIPE = 256 * 1024
_STRIPE_ROUND = 4096
_IO_CHUNK = 1 << 20
_POLL = 0.25
_MAX_CTRL_BODY = 1 << 20
_MAX_HANDSHAKE_BODY = 4096
_MAX_TENSORS = 1024
_MAX_NDIM = 16
_MAX_META_BYTES = 64 * 1024
_MAX_QUEUED_SCALARS = 64
_POOL_KEEP = 4
_DIGEST = 32

_PREFIX = struct.Struct("<4sHBxI")  # magic, protocol version, kind, pad, body length
_CTR = struct.Struct("<Q")

_K_HELLO, _K_CHALLENGE, _K_RESPONSE, _K_DATA_HELLO, _K_READY = 1, 2, 3, 4, 5
_K_FRAME, _K_SCALAR, _K_CREDIT, _K_HEARTBEAT, _K_CLOSE, _K_ABORT = 10, 11, 12, 13, 14, 15

_L_SERVER = b"orrery-pp/v1/proof/server"
_L_CLIENT = b"orrery-pp/v1/proof/client"
_L_AUTH = b"orrery-pp/v1/key/auth"
_L_C2S = b"orrery-pp/v1/key/c2s"
_L_S2C = b"orrery-pp/v1/key/s2c"
_L_DATA = b"orrery-pp/v1/data-stream"
_L_SID = b"orrery-pp/v1/session-id"
_L_FRAME = b"orrery-pp/v1/frame"

_DTYPE_NAMES = (
    "float64", "float32", "float16", "bfloat16", "float8_e4m3fn", "float8_e5m2",
    "int64", "int32", "int16", "int8", "uint8", "uint16", "uint32", "uint64", "bool",
)
_DTYPES: dict[str, torch.dtype] = {
    n: getattr(torch, n) for n in _DTYPE_NAMES if isinstance(getattr(torch, n, None), torch.dtype)
}
_DTYPE_TO_NAME = {v: k for k, v in _DTYPES.items()}
_TAG_CHARS = frozenset(string.ascii_letters + string.digits + "._:/-")


# ----------------------------------------------------------------------------------------------------------------
# Errors


class TransportError(Exception):
    """Base class of every error raised by this module."""


class KeyLoadError(TransportError, ValueError):
    """The pre-shared key could not be loaded or is malformed (the message never contains key material)."""


class HandshakeError(TransportError):
    """Connection set-up failed: wrong key, mismatched run/stream settings, refused address or timeout."""


class AuthenticationError(TransportError):
    """A message or frame failed HMAC verification. The channel is aborted."""


class ProtocolError(TransportError):
    """The peer sent something malformed or out of order. The channel is aborted."""


class FrameSequenceError(ProtocolError):
    """A frame's step / microbatch / order does not match what this side expects."""


class TransportTimeout(TransportError, TimeoutError):
    """A bounded wait expired. The channel stays usable."""


class RecvTimeout(TransportTimeout):
    """``recv`` / ``recv_scalar`` saw no matching message within the timeout."""


class SendTimeout(TransportTimeout):
    """``send`` waited for a credit, or ``flush`` for the outbound queue, longer than the timeout."""


class PeerLost(TransportError):
    """The peer is gone or silent beyond the bound. Catch this to checkpoint and stop."""


class PeerAborted(PeerLost):
    """The peer detected an error and aborted the channel."""


class ChannelClosed(TransportError):
    """The channel was closed (locally, or by the peer after its last frame was consumed)."""


class _Stopped(Exception):
    pass


class _EOF(Exception):
    pass


# ----------------------------------------------------------------------------------------------------------------
# Keys


class _Mac:
    """HMAC-SHA256 with a fixed key. Holds only the keyed hash state, never prints it. Immutable, thread-safe."""

    __slots__ = ("_base",)

    def __init__(self, key: bytes) -> None:
        self._base = hmac.new(bytes(key), digestmod=hashlib.sha256)

    def digest(self, *parts: Any) -> bytes:
        h = self._base.copy()
        for part in parts:
            h.update(part)
        return h.digest()

    def __repr__(self) -> str:
        return f"{type(self).__name__}(<redacted>)"

    __str__ = __repr__

    def __reduce__(self):
        raise TypeError(f"{type(self).__name__} holds key material and cannot be pickled")


class PreSharedKey(_Mac):
    """The channel's pre-shared secret (>= ``MIN_KEY_BYTES`` bytes). Load it with ``load_key``; never write it in code."""

    __slots__ = ()

    def __init__(self, secret: bytes | bytearray) -> None:
        if not isinstance(secret, (bytes, bytearray)):
            raise TypeError("the pre-shared key must be bytes")
        if len(secret) < MIN_KEY_BYTES:
            raise KeyLoadError(f"the pre-shared key must be at least {MIN_KEY_BYTES} bytes (got {len(secret)})")
        super().__init__(secret)


def _decode_key_material(raw: bytes, *, text_only: bool, source: str) -> bytes:
    stripped = raw.strip()
    try:
        text = stripped.decode("ascii")
    except UnicodeDecodeError:
        text = ""
    if text and len(text) % 2 == 0 and all(c in string.hexdigits for c in text):
        decoded = bytes.fromhex(text)
        if len(decoded) < MIN_KEY_BYTES:
            raise KeyLoadError(f"the {source} holds {len(decoded)} key bytes; at least {MIN_KEY_BYTES} are required")
        return decoded
    if text_only:
        raise KeyLoadError(f"the {source} must hold the key as hex ({2 * MIN_KEY_BYTES}+ hex digits)")
    if len(raw) < MIN_KEY_BYTES:
        raise KeyLoadError(f"the {source} holds {len(raw)} bytes; at least {MIN_KEY_BYTES} are required")
    return raw


def load_key(key_file: str | os.PathLike | None = None, *, env_var: str | None = None) -> PreSharedKey:
    """Load the pre-shared key.

    ``key_file``: a file holding >= 32 raw bytes, or >= 64 hex digits (surrounding whitespace ignored).
    ``env_var``: the NAME of an environment variable holding the key as hex.
    Neither: the file named by ``$ORRERY_PP_SECRET_FILE``. Errors name the source, never the contents.
    """
    if key_file is not None and env_var is not None:
        raise ValueError("pass key_file or env_var, not both")
    if key_file is None and env_var is None:
        key_file = os.environ.get(KEY_FILE_ENV) or None
        if key_file is None:
            raise KeyLoadError(f"no pre-shared key: pass key_file or env_var, or set {KEY_FILE_ENV} to a key file path")
    if key_file is not None:
        try:
            raw = Path(key_file).read_bytes()
        except OSError as exc:
            raise KeyLoadError(f"cannot read the pre-shared key file: {exc.strerror or type(exc).__name__}") from None
        return PreSharedKey(_decode_key_material(raw, text_only=False, source="key file"))
    value = os.environ.get(env_var or "")
    if not value:
        raise KeyLoadError(f"environment variable {env_var} is unset or empty")
    return PreSharedKey(_decode_key_material(value.encode("utf-8", "replace"), text_only=True,
                                             source=f"environment variable {env_var}"))


# ----------------------------------------------------------------------------------------------------------------
# Configuration


@dataclass(frozen=True)
class ChannelConfig:
    """Channel settings. ``run_id``, ``n_streams`` and ``max_inflight`` must match on both sides (checked at connect);
    the timeouts, ``device`` and ``pin_memory`` are local."""

    run_id: str = "orrery-pp"
    n_streams: int = 8
    max_inflight: int = 2
    recv_timeout: float = 60.0
    send_timeout: float = 60.0
    progress_timeout: float = 60.0
    heartbeat_interval: float = 2.0
    missed_heartbeats: int = 3
    handshake_timeout: float = 30.0
    preauth_timeout: float = 5.0
    device: str | torch.device | None = None
    pin_memory: bool | None = None
    max_frame_bytes: int = 1 << 30
    socket_buffer_bytes: int = 4 << 20

    def __post_init__(self) -> None:
        if not isinstance(self.run_id, str) or not 0 < len(self.run_id) <= 128:
            raise ValueError("run_id must be a non-empty string of at most 128 characters")
        # Store the coerced values, so the handshake compares and the channel uses exactly what was validated.
        for name in ("n_streams", "max_inflight", "missed_heartbeats", "max_frame_bytes", "socket_buffer_bytes"):
            object.__setattr__(self, name, int(getattr(self, name)))
        for name in ("recv_timeout", "send_timeout", "progress_timeout", "heartbeat_interval", "handshake_timeout",
                     "preauth_timeout"):
            object.__setattr__(self, name, float(getattr(self, name)))
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be > 0")
        if not 1 <= self.n_streams <= 64:
            raise ValueError("n_streams must be in 1..64")
        if not 1 <= self.max_inflight <= 64:
            raise ValueError("max_inflight must be in 1..64")
        if self.missed_heartbeats < 1:
            raise ValueError("missed_heartbeats must be >= 1")
        if not 0 < self.max_frame_bytes <= 1 << 40:
            raise ValueError("max_frame_bytes out of range")

    @property
    def peer_loss_bound(self) -> float:
        """Longest silence (seconds) tolerated before the heartbeat watchdog raises ``PeerLost``."""
        return float(self.heartbeat_interval) * int(self.missed_heartbeats)


def _resolve_device(cfg: ChannelConfig) -> torch.device | None:
    if cfg.device is None:
        return None
    dev = torch.device(cfg.device)
    return None if dev.type == "cpu" else dev


def _resolve_pin(cfg: ChannelConfig) -> bool:
    if not torch.cuda.is_available():
        return False
    if cfg.pin_memory is not None:
        return bool(cfg.pin_memory)
    return torch.version.hip is None


# ----------------------------------------------------------------------------------------------------------------
# Host buffers


def _ctypes_view(t: torch.Tensor) -> memoryview:
    """Writable byte view over a contiguous CPU uint8 tensor. The caller keeps ``t`` alive while the view is used."""
    n = t.numel()
    return memoryview((ctypes.c_char * n).from_address(t.data_ptr())).cast("B")


class _HostBuf:
    """A host staging buffer: ``tensor`` (uint8, 1-D) and ``view`` alias the same bytes. Owned by one frame at a time."""

    __slots__ = ("tensor", "view", "capacity", "pinned", "event", "_owner")

    def __init__(self, capacity: int, pinned: bool) -> None:
        self.capacity = capacity
        self.pinned = pinned
        self.event: Any = None
        if pinned:
            self.tensor = torch.empty(capacity, dtype=torch.uint8, pin_memory=True)
            self.view = _ctypes_view(self.tensor)
            self._owner = None
        else:
            # The bytearray owns the memory; the tensor and the memoryview both keep it alive (no raw pointers).
            self._owner = bytearray(max(1, capacity))
            self.tensor = torch.frombuffer(self._owner, dtype=torch.uint8)[:capacity]
            self.view = memoryview(self._owner)[:capacity]


class _HostPool:
    """Reusable staging buffers for one channel. Thread-safe. Keeps every pinned buffer alive until ``clear`` (called
    after the channel threads are joined), so no raw view can outlive its memory."""

    def __init__(self, pinned: bool) -> None:
        self.pinned = pinned
        self._lock = threading.Lock()
        self._idle: list[_HostBuf] = []

    def acquire(self, nbytes: int) -> _HostBuf:
        with self._lock:
            best = None
            for buf in self._idle:
                if buf.capacity >= nbytes and (buf.event is None or buf.event.query()):
                    if best is None or buf.capacity < best.capacity:
                        best = buf
            if best is not None:
                self._idle.remove(best)
                best.event = None
                return best
        cap = max(_IO_CHUNK, -(-nbytes // _IO_CHUNK) * _IO_CHUNK)
        return _HostBuf(cap, self.pinned)

    def release(self, buf: _HostBuf, event: Any = None) -> None:
        buf.event = event
        with self._lock:
            self._idle.append(buf)
            while len(self._idle) > _POOL_KEEP:
                victim = min(self._idle, key=lambda b: b.capacity)
                self._idle.remove(victim)
                if victim.event is not None:
                    victim.event.synchronize()

    def clear(self) -> None:
        with self._lock:
            for buf in self._idle:
                if buf.event is not None:
                    buf.event.synchronize()
            self._idle.clear()


def _stripes(nbytes: int, n_streams: int, seq: int) -> list[tuple[int, int, int]]:
    """Deterministic (stream index, start, end) segments of a payload. Both sides compute the same list."""
    if nbytes <= 0:
        return []
    k = max(1, min(n_streams, -(-nbytes // _MIN_STRIPE)))
    seg = -(-nbytes // k)
    seg = -(-seg // _STRIPE_ROUND) * _STRIPE_ROUND
    first = seq % n_streams
    out = []
    for i in range(k):
        start = i * seg
        if start >= nbytes:
            break
        out.append(((first + i) % n_streams, start, min(nbytes, start + seg)))
    return out


# ----------------------------------------------------------------------------------------------------------------
# Socket helpers


def _recv_into_exact(sock: socket.socket, view: memoryview, progress_timeout: float | None,
                     stopped: Callable[[], bool]) -> None:
    got, n, last = 0, len(view), time.monotonic()
    while got < n:
        if stopped():
            raise _Stopped
        try:
            k = sock.recv_into(view[got:], min(n - got, _IO_CHUNK))
        except socket.timeout:
            if progress_timeout is not None and time.monotonic() - last > progress_timeout:
                raise PeerLost(f"no data from the peer for {progress_timeout:.1f} s in the middle of a message") from None
            continue
        if k == 0:
            raise _EOF
        got += k
        last = time.monotonic()


def _send_segment(sock: socket.socket, view: memoryview, progress_timeout: float | None,
                  stopped: Callable[[], bool]) -> None:
    """Write one payload segment (module-level so tests can intercept bytes in flight)."""
    sent, n, last = 0, len(view), time.monotonic()
    while sent < n:
        if stopped():
            raise _Stopped
        try:
            k = sock.send(view[sent:sent + _IO_CHUNK])
        except socket.timeout:
            if progress_timeout is not None and time.monotonic() - last > progress_timeout:
                raise PeerLost(f"the peer accepted no data for {progress_timeout:.1f} s") from None
            continue
        sent += k
        last = time.monotonic()


def _tune(sock: socket.socket, buf_bytes: int) -> None:
    for level, opt, value in ((socket.IPPROTO_TCP, socket.TCP_NODELAY, 1),
                              (socket.SOL_SOCKET, socket.SO_SNDBUF, int(buf_bytes)),
                              (socket.SOL_SOCKET, socket.SO_RCVBUF, int(buf_bytes))):
        try:
            sock.setsockopt(level, opt, value)
        except OSError:
            pass


def _remaining(deadline: float) -> float:
    left = deadline - time.monotonic()
    if left <= 0:
        raise HandshakeError("the handshake timed out")
    return left


def _hs_send(sock: socket.socket, kind: int, body: bytes, deadline: float) -> None:
    sock.settimeout(_remaining(deadline))
    sock.sendall(_PREFIX.pack(MAGIC, PROTO_VERSION, kind, len(body)) + body)


def _hs_recv_exact(sock: socket.socket, n: int, deadline: float, what: str) -> bytes:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        sock.settimeout(_remaining(deadline))
        try:
            k = sock.recv_into(view[got:], n - got)
        except socket.timeout:
            raise HandshakeError(f"the handshake timed out waiting for {what}") from None
        if k == 0:
            raise HandshakeError(f"the peer closed the connection while this side waited for {what}")
        got += k
    return bytes(buf)


def _hs_recv(sock: socket.socket, want: int, deadline: float, what: str) -> tuple[bytes, bytes]:
    prefix = _hs_recv_exact(sock, _PREFIX.size, deadline, what)
    magic, ver, kind, blen = _PREFIX.unpack(prefix)
    if magic != MAGIC:
        raise HandshakeError(f"the peer is not an orrery pp transport endpoint (bad magic while waiting for {what})")
    if ver != PROTO_VERSION:
        raise HandshakeError(f"protocol version mismatch: peer {ver}, this side {PROTO_VERSION}")
    if kind != want:
        raise HandshakeError(f"unexpected handshake message kind {kind} while waiting for {what}")
    limit = 0 if want == _K_READY else _MAX_HANDSHAKE_BODY
    if blen > limit:
        raise HandshakeError(f"oversized handshake message ({blen} bytes) while waiting for {what}")
    return prefix, _hs_recv_exact(sock, blen, deadline, what) if blen else b""


def _json_obj(body: bytes, what: str, exc_type: type[TransportError]) -> dict:
    try:
        obj = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise exc_type(f"malformed {what}") from None
    if not isinstance(obj, dict):
        raise exc_type(f"malformed {what}")
    return obj


def _hex_field(obj: dict, name: str, n: int, what: str) -> bytes:
    value = obj.get(name)
    try:
        raw = bytes.fromhex(value) if isinstance(value, str) else b""
    except ValueError:
        raw = b""
    if len(raw) != n:
        raise HandshakeError(f"malformed {what}: field {name!r}")
    return raw


def _is_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _check_tag(tag: Any) -> str:
    if not isinstance(tag, str) or not 0 < len(tag) <= 64 or not set(tag) <= _TAG_CHARS:
        raise ValueError("tag must be 1-64 characters from [A-Za-z0-9._:/-]")
    return tag


def _ip(addr: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    ip = ipaddress.ip_address(addr.split("%", 1)[0])
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return ip.ipv4_mapped
    return ip


def _encode_ctrl(mac: _Mac, ctr: int, kind: int, body: bytes, extra: bytes = b"") -> bytes:
    prefix = _PREFIX.pack(MAGIC, PROTO_VERSION, kind, len(body))
    return prefix + body + extra + mac.digest(_CTR.pack(ctr), prefix, body, extra)


# ----------------------------------------------------------------------------------------------------------------
# Frames


class _Layout:
    """Parsed, validated frame header. Immutable after construction."""

    __slots__ = ("seq", "tag", "step", "mb", "meta", "nbytes", "tensors", "body", "frame_mac")

    def __init__(self, body: bytes, frame_mac: bytes, max_frame_bytes: int) -> None:
        d = _json_obj(body, "frame header", ProtocolError)
        seq, tag, step, mb, meta, total, tensors = (d.get(k) for k in
                                                    ("seq", "tag", "step", "mb", "meta", "nbytes", "tensors"))
        if not (_is_int(seq) and seq >= 0 and _is_int(step) and step >= 0 and _is_int(mb) and mb >= 0):
            raise ProtocolError("frame header: bad seq/step/microbatch")
        try:
            _check_tag(tag)
        except ValueError:
            raise ProtocolError("frame header: bad tag") from None
        if not isinstance(meta, dict) or not _is_int(total) or not 0 <= total <= max_frame_bytes:
            raise ProtocolError("frame header: bad meta or payload size")
        if not isinstance(tensors, list) or len(tensors) > _MAX_TENSORS:
            raise ProtocolError("frame header: bad tensor list")
        parsed, names, cursor = [], set(), 0
        for entry in tensors:
            if not (isinstance(entry, list) and len(entry) == 5):
                raise ProtocolError("frame header: bad tensor entry")
            name, dtname, shape, off, n = entry
            if not isinstance(name, str) or not 0 < len(name) <= 256 or name in names:
                raise ProtocolError("frame header: bad or duplicate tensor name")
            if dtname not in _DTYPES:
                raise ProtocolError(f"frame header: unsupported dtype {dtname!r}")
            if not (isinstance(shape, list) and len(shape) <= _MAX_NDIM and all(_is_int(s) and s >= 0 for s in shape)):
                raise ProtocolError("frame header: bad shape")
            dtype = _DTYPES[dtname]
            if not (_is_int(off) and _is_int(n) and n == math.prod(shape) * dtype.itemsize):
                raise ProtocolError("frame header: tensor size does not match dtype and shape")
            if off % _ALIGN or off < cursor or off + n > total:
                raise ProtocolError("frame header: bad tensor offset")
            names.add(name)
            cursor = off + n
            parsed.append((name, dtype, tuple(shape), off, n))
        if cursor != total:
            raise ProtocolError("frame header: payload size does not match the tensor list")
        self.seq, self.tag, self.step, self.mb = seq, tag, step, mb
        self.meta, self.nbytes, self.tensors = meta, total, parsed
        self.body, self.frame_mac = body, frame_mac


class _TxFrame:
    __slots__ = ("seq", "body", "buf", "nbytes", "pending", "lock")

    def __init__(self, seq: int, body: bytes, buf: _HostBuf | None, nbytes: int) -> None:
        self.seq, self.body, self.buf, self.nbytes = seq, body, buf, nbytes
        self.pending = 0
        self.lock = threading.Lock()


class _RxFrame:
    __slots__ = ("layout", "buf", "pending", "lock", "done")

    def __init__(self, layout: _Layout, buf: _HostBuf | None, pending: int) -> None:
        self.layout, self.buf, self.pending = layout, buf, pending
        self.lock = threading.Lock()
        self.done = threading.Event()
        if pending == 0:
            self.done.set()

    def segment_done(self) -> None:
        with self.lock:
            self.pending -= 1
            if self.pending == 0:
                self.done.set()


# ----------------------------------------------------------------------------------------------------------------
# Channel


class Channel:
    """An authenticated point-to-point tensor channel. Created by ``serve`` / ``Listener.accept`` / ``connect``.

    Owns its sockets, threads and staging buffers; ``close`` (or the context manager) releases them. Thread-safe.
    """

    def __init__(self, *, role: str, ctrl: socket.socket, out_streams: list[socket.socket],
                 in_streams: list[socket.socket], send_mac: _Mac, recv_mac: _Mac, tx_ctr: int, rx_ctr: int,
                 config: ChannelConfig, peer: str) -> None:
        self._role, self._cfg, self.peer = role, config, peer
        self._ctrl, self._out, self._in = ctrl, out_streams, in_streams
        self._send_mac, self._recv_mac = send_mac, recv_mac
        self._tx_ctr, self._rx_ctr = tx_ctr, rx_ctr
        self._device = _resolve_device(config)
        pin = _resolve_pin(config)
        self._tx_pinned = _HostPool(pinned=True) if pin else None
        self._tx_pageable = _HostPool(pinned=False)
        self._rx_pool = _HostPool(pinned=pin and self._device is not None and self._device.type == "cuda")
        self._copy_streams: dict[Any, Any] = {}

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._ctrl_wlock = threading.Lock()
        self._send_lock = threading.Lock()
        self._stop = threading.Event()
        self._error: TransportError | None = None
        self._peer_closed = False
        self._closing = False
        self._closed = False
        self._ctrl_wr_closed = False
        self._ctrl_eof = threading.Event()

        self._send_seq = 0
        self._recv_seq = 0
        self._credits: dict[str, int] = collections.defaultdict(lambda: config.max_inflight)
        self._last_sent: dict[str, tuple[int, int]] = {}
        self._last_recv: dict[str, tuple[int, int]] = {}
        self._outbound: collections.deque[_TxFrame] = collections.deque()
        self._unsent = 0
        self._headers: collections.deque[_Layout] = collections.deque()
        self._rx_pending = 0  # frame headers received whose payload is not yet queued for recv
        self._inbound: dict[str, collections.deque] = collections.defaultdict(collections.deque)
        self._scalars: dict[str, collections.deque] = collections.defaultdict(collections.deque)
        self._last_rx = time.monotonic()

        for s in self._sockets():
            s.settimeout(_POLL)
        self._threads: list[threading.Thread] = []
        self._wq = [queue.SimpleQueue() for _ in self._out]
        self._rq = [queue.SimpleQueue() for _ in self._in]
        self._spawn("ctrl-reader", self._ctrl_reader)
        self._spawn("heartbeat", self._heartbeat)
        self._spawn("send-pump", self._pump)
        self._spawn("assembler", self._assembler)
        for i, (s, q) in enumerate(zip(self._out, self._wq)):
            self._spawn(f"writer-{i}", self._writer, s, q)
        for i, (s, q) in enumerate(zip(self._in, self._rq)):
            self._spawn(f"reader-{i}", self._reader, s, q)

    # -- public API ------------------------------------------------------------------------------------------------

    @property
    def role(self) -> str:
        return self._role

    @property
    def config(self) -> ChannelConfig:
        return self._cfg

    def send(self, tag: str, tensors: Mapping[str, torch.Tensor], meta: Mapping[str, Any],
             *, timeout: float | None = None) -> None:
        """Queue one frame. ``meta`` must hold int ``step`` and ``microbatch`` (>= 0); other values must be JSON.

        The tensors are copied (exact bytes) before this returns, so the caller may reuse them. Blocks while
        ``max_inflight`` frames of ``tag`` are unconsumed by the peer (``SendTimeout`` after ``timeout``).
        """
        _check_tag(tag)
        if not isinstance(meta, Mapping):
            raise TypeError("meta must be a mapping with int 'step' and 'microbatch'")
        step, mb = meta.get("step"), meta.get("microbatch")
        if not (_is_int(step) and step >= 0 and _is_int(mb) and mb >= 0):
            raise ValueError("meta needs int 'step' and 'microbatch' >= 0")
        meta_dict = {str(k): v for k, v in meta.items()}
        try:
            meta_json = json.dumps(meta_dict, sort_keys=True)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"meta must be JSON-serialisable: {exc}") from None
        if len(meta_json) > _MAX_META_BYTES:
            raise ValueError("meta is too large")
        if not isinstance(tensors, Mapping) or len(tensors) > _MAX_TENSORS:
            raise TypeError(f"tensors must be a mapping of at most {_MAX_TENSORS} name -> Tensor")
        entries, cursor = [], 0
        for name, t in tensors.items():
            if not isinstance(name, str) or not 0 < len(name) <= 256:
                raise ValueError("tensor names must be non-empty strings of at most 256 characters")
            if not isinstance(t, torch.Tensor) or t.layout != torch.strided:
                raise TypeError(f"tensor {name!r} must be a dense torch.Tensor")
            dtname = _DTYPE_TO_NAME.get(t.dtype)
            if dtname is None:
                raise TypeError(f"tensor {name!r}: dtype {t.dtype} is not supported")
            off = -(-cursor // _ALIGN) * _ALIGN
            n = t.numel() * t.dtype.itemsize
            entries.append((name, t, dtname, off, n))
            cursor = off + n
        if cursor > self._cfg.max_frame_bytes:
            raise ValueError(f"frame of {cursor} bytes exceeds max_frame_bytes={self._cfg.max_frame_bytes}")

        self._take_credit(tag, timeout)
        try:
            with self._send_lock:
                self._raise_if_unusable()
                last = self._last_sent.get(tag)
                if last is not None and (step, mb) <= last:
                    raise FrameSequenceError(f"tag {tag!r}: send of (step {step}, microbatch {mb}) after "
                                             f"(step {last[0]}, microbatch {last[1]}); ids must strictly increase")
                # Build and check the header first: an error here must not consume a sequence number (the peer
                # would see a gap and abort) or a staging buffer.
                seq = self._send_seq
                body = json.dumps({
                    "seq": seq, "tag": tag, "step": step, "mb": mb, "meta": meta_dict, "nbytes": cursor,
                    "tensors": [[name, dtname, list(t.shape), off, n] for name, t, dtname, off, n in entries],
                }, sort_keys=True, separators=(",", ":")).encode("utf-8")
                if len(body) > _MAX_CTRL_BODY:
                    raise ValueError("frame header is too large (too many tensors or too much meta)")
                buf = self._stage(entries, cursor)  # returns only after every byte is in host memory
                self._send_seq = seq + 1
                self._last_sent[tag] = (step, mb)
                frame = _TxFrame(seq, body, buf, cursor)
                with self._cond:
                    self._outbound.append(frame)
                    self._unsent += 1
                    self._cond.notify_all()
        except BaseException:
            with self._cond:
                self._credits[tag] += 1
                self._cond.notify_all()
            raise

    def recv(self, tag: str, *, step: int, microbatch: int,
             timeout: float | None = None) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        """Return the next frame of ``tag``; it must carry exactly (``step``, ``microbatch``).

        Tensors are on ``ChannelConfig.device`` (CPU by default). A mismatch raises ``FrameSequenceError`` and aborts
        the channel; no frame within ``timeout`` (default ``recv_timeout``) raises ``RecvTimeout``.
        """
        _check_tag(tag)
        limit = self._cfg.recv_timeout if timeout is None else float(timeout)
        deadline = time.monotonic() + limit
        with self._cond:
            while True:
                self._raise_if_unusable()
                q = self._inbound.get(tag)
                if q:
                    frame = q.popleft()
                    break
                if self._peer_closed and self._rx_pending == 0:
                    raise ChannelClosed("the peer closed the channel")
                left = deadline - time.monotonic()
                if left <= 0:
                    raise RecvTimeout(f"no frame for tag {tag!r} within {limit:.1f} s")
                self._cond.wait(min(left, _POLL))
        lay = frame.layout
        if (lay.step, lay.mb) != (step, microbatch):
            exc = FrameSequenceError(f"tag {tag!r}: expected (step {step}, microbatch {microbatch}), the peer sent "
                                     f"(step {lay.step}, microbatch {lay.mb})")
            self._fail(exc, abort_peer=True)
            raise exc
        tensors = self._deliver(frame)
        try:
            self._send_ctrl(_K_CREDIT, json.dumps({"tag": tag}).encode("utf-8"))
        except TransportError:
            if not self._peer_closed:
                raise
        return tensors, dict(lay.meta)

    def send_scalar(self, tag: str, value: float, *, step: int) -> None:
        """Send one float64 scalar for ``step``; its exact bits arrive (NaN sign and payload included)."""
        _check_tag(tag)
        if not (_is_int(step) and step >= 0):
            raise ValueError("step must be an int >= 0")
        self._raise_if_unusable()
        # The raw IEEE-754 bits, so NaN sign and payload survive (float.hex() would canonicalise NaN).
        body = json.dumps({"tag": tag, "step": step, "value": struct.pack("<d", float(value)).hex()}).encode("utf-8")
        self._send_ctrl(_K_SCALAR, body)

    def recv_scalar(self, tag: str, *, step: int, timeout: float | None = None) -> float:
        """Return the next scalar of ``tag``; it must be for ``step`` (else ``FrameSequenceError``, channel aborted)."""
        _check_tag(tag)
        limit = self._cfg.recv_timeout if timeout is None else float(timeout)
        deadline = time.monotonic() + limit
        with self._cond:
            while True:
                self._raise_if_unusable()
                q = self._scalars.get(tag)
                if q:
                    got_step, value = q.popleft()
                    break
                if self._peer_closed:
                    raise ChannelClosed("the peer closed the channel")
                left = deadline - time.monotonic()
                if left <= 0:
                    raise RecvTimeout(f"no scalar for tag {tag!r} within {limit:.1f} s")
                self._cond.wait(min(left, _POLL))
        if got_step != step:
            exc = FrameSequenceError(f"scalar {tag!r}: expected step {step}, the peer sent step {got_step}")
            self._fail(exc, abort_peer=True)
            raise exc
        return value

    def allreduce_scalar(self, tag: str, value: float, *, step: int, op: str = "sum",
                         dtype: torch.dtype = torch.float64, timeout: float | None = None) -> float:
        """Combine one scalar from each side; both sides get the same bits.

        ``op``: ``"sum"``, ``"max"``, ``"min"`` (NaN propagates) or ``"norm"`` (``torch.linalg.vector_norm`` of the pair,
        as in a global grad-norm clip). The listening side computes ``op`` on ``torch.tensor([own, peer], dtype=dtype)``
        in that order and sends the result back, so no cross-host kernel difference can split the values.
        """
        if op not in ("sum", "max", "min", "norm"):
            raise ValueError(f"unknown op {op!r}")
        own = float(value)
        if self._role == "server":
            other = self.recv_scalar(tag, step=step, timeout=timeout)
            pair = torch.tensor([own, other], dtype=dtype)
            if op == "sum":
                result = pair.sum()
            elif op == "max":
                result = pair.max()
            elif op == "min":
                result = pair.min()
            else:
                result = torch.linalg.vector_norm(pair)
            out = float(result.item())
            self.send_scalar(tag, out, step=step)
            return out
        self.send_scalar(tag, own, step=step)
        return self.recv_scalar(tag, step=step, timeout=timeout)

    def flush(self, timeout: float | None = None) -> None:
        """Wait until every queued frame has been fully written to the sockets."""
        limit = self._cfg.send_timeout if timeout is None else float(timeout)
        deadline = time.monotonic() + limit
        with self._cond:
            while self._unsent:
                self._raise_if_unusable()
                left = deadline - time.monotonic()
                if left <= 0:
                    raise SendTimeout(f"{self._unsent} frame(s) still unsent after {limit:.1f} s")
                self._cond.wait(min(left, _POLL))
            self._raise_if_unusable()

    @property
    def error(self) -> TransportError | None:
        """The error that failed the channel, or None."""
        return self._error

    def close(self, timeout: float = 5.0) -> None:
        """Flush, tell the peer, stop threads and close sockets. Idempotent; never raises transport errors.

        Anything still unsent after ``timeout`` or received but not consumed is dropped with a logged warning.
        """
        if self._closed:
            return
        if self._error is None and not self._peer_closed:
            try:
                self.flush(timeout)
            except (TransportError, OSError):
                # Unsent frames are abandoned (reported below); no CLOSE, so the peer reports PeerLost.
                pass
            else:
                try:
                    self._closing = True
                    self._send_ctrl(_K_CLOSE, b"")
                    self._half_close()
                    # The peer answers CLOSE by half-closing its control socket; waiting for that EOF means the peer
                    # has read everything this side wrote, so tearing down cannot reset data it still has to read.
                    self._ctrl_eof.wait(timeout)
                except (TransportError, OSError):
                    pass
        self._closing = True
        self._closed = True
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
            unsent = self._unsent
            unread = sum(len(q) for q in self._inbound.values()) + self._rx_pending
            unread_scalars = sum(len(q) for q in self._scalars.values())
        if unsent or unread or unread_scalars:
            log.warning("pp channel (%s, peer %s) closed with %d unsent frame(s), %d received but unconsumed "
                        "frame(s) and %d unconsumed scalar(s); they are dropped", self._role, self.peer, unsent,
                        unread, unread_scalars)
        for q in (*self._wq, *self._rq):
            q.put(None)
        self._shutdown_sockets()
        for t in self._threads:
            if t is not threading.current_thread():
                t.join(timeout)
        for s in self._sockets():
            try:
                s.close()
            except OSError:
                pass
        if self._tx_pinned is not None:
            self._tx_pinned.clear()
        self._tx_pageable.clear()
        self._rx_pool.clear()

    def __enter__(self) -> Channel:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __repr__(self) -> str:
        state = "failed" if self._error else ("closed" if self._closed else "open")
        return f"Channel(role={self._role}, peer={self.peer}, streams={len(self._out)}, {state})"

    # -- internals: state --------------------------------------------------------------------------------------------

    def _sockets(self) -> list[socket.socket]:
        return [self._ctrl, *self._out, *self._in]

    def _stopped(self) -> bool:
        return self._stop.is_set() or self._error is not None

    def _raise_if_unusable(self) -> None:
        err = self._error
        if err is not None:
            raise type(err)(*err.args) from err
        if self._closed:
            raise ChannelClosed("the channel is closed")

    def _fail(self, exc: TransportError, *, abort_peer: bool) -> None:
        with self._cond:
            if self._error is not None or self._stop.is_set():
                return
            self._error = exc
            self._cond.notify_all()
        log.warning("pp channel (%s, peer %s) failed: %s: %s", self._role, self.peer, type(exc).__name__, exc)
        if abort_peer:
            body = json.dumps({"reason": type(exc).__name__, "message": str(exc)[:500]}).encode("utf-8")
            if self._ctrl_wlock.acquire(timeout=1.0):
                try:
                    self._ctrl.sendall(_encode_ctrl(self._send_mac, self._tx_ctr, _K_ABORT, body))
                    self._tx_ctr += 1
                except OSError:
                    pass
                finally:
                    self._ctrl_wlock.release()
        self._shutdown_sockets()

    def _half_close(self) -> None:
        """Stop writing: FIN after the queued bytes on the control socket and every outgoing data stream."""
        with self._ctrl_wlock:
            self._ctrl_wr_closed = True
            for s in (self._ctrl, *self._out):
                try:
                    s.shutdown(socket.SHUT_WR)
                except OSError:
                    pass

    def _quiet(self) -> bool:
        return self._peer_closed or self._closing or self._stop.is_set()

    def _shutdown_sockets(self) -> None:
        for s in self._sockets():
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def _spawn(self, name: str, fn: Callable[..., None], *args: Any) -> None:
        def body() -> None:
            try:
                fn(*args)
            except _Stopped:
                pass
            except _EOF:
                if not self._quiet():
                    self._fail(PeerLost(f"{name}: the peer closed the connection"), abort_peer=False)
            except PeerLost as exc:
                if not self._quiet():
                    self._fail(exc, abort_peer=False)
            except (ChannelClosed, PeerAborted) as exc:
                if not self._quiet() or isinstance(exc, PeerAborted):
                    self._fail(exc, abort_peer=False)
            except TransportError as exc:
                self._fail(exc, abort_peer=True)
            except OSError as exc:
                if not self._quiet():
                    self._fail(PeerLost(f"{name}: socket error: {exc}"), abort_peer=False)
            except Exception as exc:  # an internal bug must still fail the channel, not hang it
                self._fail(TransportError(f"{name}: internal error: {type(exc).__name__}: {exc}"), abort_peer=True)

        t = threading.Thread(target=body, name=f"pp-{self._role}-{name}", daemon=True)
        self._threads.append(t)
        t.start()

    def _send_ctrl(self, kind: int, body: bytes, extra: bytes = b"") -> None:
        with self._ctrl_wlock:
            if self._error is not None:
                self._raise_if_unusable()
            if self._ctrl_wr_closed:
                raise ChannelClosed("the channel is closing")
            msg = _encode_ctrl(self._send_mac, self._tx_ctr, kind, body, extra)
            self._tx_ctr += 1
            try:
                _send_segment(self._ctrl, memoryview(msg), self._cfg.progress_timeout, self._stop.is_set)
            except _Stopped:
                raise ChannelClosed("the channel is closed") from None
            except OSError as exc:
                err = PeerLost(f"control socket write failed: {exc}")
                if not self._peer_closed:
                    self._fail(err, abort_peer=False)  # abort_peer=False: _fail does not take _ctrl_wlock
                raise err from None

    def _send_heartbeat(self) -> None:
        self._send_ctrl(_K_HEARTBEAT, b"")

    def _take_credit(self, tag: str, timeout: float | None) -> None:
        limit = self._cfg.send_timeout if timeout is None else float(timeout)
        deadline = time.monotonic() + limit
        with self._cond:
            while True:
                self._raise_if_unusable()
                if self._peer_closed:
                    raise ChannelClosed("the peer closed the channel")
                if self._credits[tag] > 0:
                    self._credits[tag] -= 1
                    return
                left = deadline - time.monotonic()
                if left <= 0:
                    raise SendTimeout(f"tag {tag!r}: the peer holds {self._cfg.max_inflight} unconsumed frame(s) "
                                      f"after {limit:.1f} s")
                self._cond.wait(min(left, _POLL))

    def _copy_stream(self, dev: torch.device) -> Any:
        key = dev.index if dev.index is not None else torch.cuda.current_device()
        stream = self._copy_streams.get(key)
        if stream is None:
            stream = torch.cuda.Stream(device=key)
            self._copy_streams[key] = stream
        return stream

    # -- internals: staging and delivery -------------------------------------------------------------------------

    def _stage(self, entries: list, total: int) -> _HostBuf | None:
        """Copy every tensor's exact bytes into one host buffer and return only once the copies are complete.

        Runs on the caller's thread. Device tensors go through a copy stream that first waits for the caller's
        current stream (so pending producers finish); the events are synchronised before returning, so an in-place
        update the caller makes after ``send`` returns can never reach the wire. The buffer goes back to its pool if
        anything fails.
        """
        if total == 0:
            return None
        use_pinned = self._tx_pinned is not None and any(t.device.type == "cuda" for _, t, _, _, _ in entries)
        pool = self._tx_pinned if use_pinned else self._tx_pageable
        buf = pool.acquire(total)
        try:
            dst_all = buf.tensor
            cursor = 0
            streams_used: dict[Any, Any] = {}
            for _, t, _, off, n in entries:
                if off > cursor:
                    dst_all[cursor:off].zero_()
                cursor = off + n
                if n == 0:
                    continue
                src = t.detach()
                dst = dst_all[off:off + n]
                if src.device.type == "cuda" and buf.pinned:
                    dev = src.device
                    cs = self._copy_stream(dev)
                    if dev.index not in streams_used:
                        cs.wait_stream(torch.cuda.current_stream(dev))
                        streams_used[dev.index] = cs
                    with torch.cuda.stream(cs):
                        dst.copy_(src.contiguous().reshape(-1).view(torch.uint8), non_blocking=True)
                else:
                    if src.device.type not in ("cpu", "cuda"):
                        src = src.to("cpu")
                    dst.copy_(src.contiguous().reshape(-1).view(torch.uint8))  # blocking for pageable targets
            for cs in streams_used.values():
                ev = torch.cuda.Event()
                ev.record(cs)
                ev.synchronize()  # the send() contract: the bytes are in host memory before send returns
        except BaseException:
            pool.release(buf)
            raise
        return buf

    def _deliver(self, frame: _RxFrame) -> dict[str, torch.Tensor]:
        lay, buf = frame.layout, frame.buf
        dev = self._device
        out: dict[str, torch.Tensor] = {}
        if dev is None:
            for name, dtype, shape, off, n in lay.tensors:
                out[name] = (buf.tensor[off:off + n].view(dtype).reshape(shape) if n
                             else torch.empty(shape, dtype=dtype))
            return out  # views keep the frame's own buffer alive; nothing is pooled on this path
        if dev.type != "cuda":
            for name, dtype, shape, off, n in lay.tensors:
                host = buf.tensor[off:off + n].view(dtype).reshape(shape) if n else torch.empty(shape, dtype=dtype)
                out[name] = host.to(dev, copy=True)
            if buf is not None:
                self._rx_pool.release(buf)
            return out
        cur = torch.cuda.current_stream(dev)
        cs = self._copy_stream(dev)
        cs.wait_stream(cur)  # fresh allocations may reuse memory the compute stream freed but has not finished with
        dsts = []
        for name, dtype, shape, off, n in lay.tensors:
            dst = torch.empty(shape, dtype=dtype, device=dev)
            if n:
                with torch.cuda.stream(cs):
                    dst.copy_(buf.tensor[off:off + n].view(dtype).reshape(shape), non_blocking=buf.pinned)
                dsts.append(dst)
            out[name] = dst
        ev = torch.cuda.Event()
        ev.record(cs)
        cur.wait_event(ev)
        for dst in dsts:
            dst.record_stream(cs)
        if buf is not None:
            self._rx_pool.release(buf, ev if buf.pinned else None)
        return out

    # -- internals: threads ------------------------------------------------------------------------------------------

    def _heartbeat(self) -> None:
        interval = float(self._cfg.heartbeat_interval)
        bound = self._cfg.peer_loss_bound
        next_send = time.monotonic()
        while not self._stopped():
            if self._peer_closed or self._closing:
                self._stop.wait(_POLL)
                continue
            now = time.monotonic()
            if now >= next_send:
                self._send_heartbeat()
                next_send = now + interval
            silent = now - self._last_rx
            if silent > bound:
                raise PeerLost(f"no message from the peer for {silent:.1f} s (bound {bound:.1f} s: "
                               f"{self._cfg.missed_heartbeats} heartbeats of {interval:.2f} s)")
            self._stop.wait(min(interval / 4.0, _POLL))

    def _ctrl_reader(self) -> None:
        sock, ptime = self._ctrl, self._cfg.progress_timeout
        prefix_buf = bytearray(_PREFIX.size)
        while True:
            try:
                _recv_into_exact(sock, memoryview(prefix_buf), None, self._stopped)
            except _EOF:
                self._ctrl_eof.set()
                raise
            prefix = bytes(prefix_buf)
            magic, ver, kind, blen = _PREFIX.unpack(prefix)
            if magic != MAGIC or ver != PROTO_VERSION or blen > _MAX_CTRL_BODY:
                raise ProtocolError("malformed control message prefix")
            rest = bytearray(blen + (_DIGEST if kind == _K_FRAME else 0) + _DIGEST)
            _recv_into_exact(sock, memoryview(rest), ptime, self._stopped)
            body = bytes(rest[:blen])
            extra = bytes(rest[blen:len(rest) - _DIGEST])
            got_mac = bytes(rest[len(rest) - _DIGEST:])
            want = self._recv_mac.digest(_CTR.pack(self._rx_ctr), prefix, body, extra)
            self._rx_ctr += 1
            if not hmac.compare_digest(got_mac, want):
                raise AuthenticationError("a control message failed HMAC verification (tampered or corrupted)")
            self._last_rx = time.monotonic()
            self._dispatch(kind, body, extra)

    def _dispatch(self, kind: int, body: bytes, extra: bytes) -> None:
        if kind == _K_HEARTBEAT:
            return
        if kind == _K_FRAME:
            lay = _Layout(body, extra, self._cfg.max_frame_bytes)
            if lay.seq != self._recv_seq:
                raise ProtocolError(f"frame sequence number {lay.seq}, expected {self._recv_seq}")
            self._recv_seq += 1
            last = self._last_recv.get(lay.tag)
            if last is not None and (lay.step, lay.mb) <= last:
                raise FrameSequenceError(f"tag {lay.tag!r}: frame (step {lay.step}, microbatch {lay.mb}) after "
                                         f"(step {last[0]}, microbatch {last[1]})")
            self._last_recv[lay.tag] = (lay.step, lay.mb)
            with self._cond:
                self._headers.append(lay)
                self._rx_pending += 1
                self._cond.notify_all()
            return
        if kind == _K_SCALAR:
            d = _json_obj(body, "scalar message", ProtocolError)
            tag, step, value = d.get("tag"), d.get("step"), d.get("value")
            try:
                _check_tag(tag)
                raw = bytes.fromhex(value) if isinstance(value, str) else b""
                fval = struct.unpack("<d", raw)[0] if len(raw) == 8 else None
            except (ValueError, TypeError):
                fval = None
            if fval is None or not (_is_int(step) and step >= 0):
                raise ProtocolError("malformed scalar message")
            with self._cond:
                q = self._scalars[tag]
                if len(q) >= _MAX_QUEUED_SCALARS:
                    raise ProtocolError(f"scalar {tag!r}: more than {_MAX_QUEUED_SCALARS} unconsumed values")
                q.append((step, fval))
                self._cond.notify_all()
            return
        if kind == _K_CREDIT:
            d = _json_obj(body, "credit message", ProtocolError)
            tag = d.get("tag")
            try:
                _check_tag(tag)
            except ValueError:
                raise ProtocolError("malformed credit message") from None
            with self._cond:
                if self._credits[tag] >= self._cfg.max_inflight:
                    raise ProtocolError(f"tag {tag!r}: credit returned for a frame that was never sent")
                self._credits[tag] += 1
                self._cond.notify_all()
            return
        if kind == _K_CLOSE:
            with self._cond:
                self._peer_closed = True
                self._cond.notify_all()
            self._half_close()  # tells the closing side that everything it sent has been read off the control socket
            return
        if kind == _K_ABORT:
            d = _json_obj(body, "abort message", ProtocolError)
            reason, message = str(d.get("reason", "?"))[:64], str(d.get("message", ""))[:500]
            raise PeerAborted(f"the peer aborted the channel: {reason}: {message}")
        raise ProtocolError(f"unknown control message kind {kind}")

    def _pump(self) -> None:
        while True:
            with self._cond:
                while not self._outbound:
                    if self._stopped():
                        raise _Stopped
                    self._cond.wait(_POLL)
                frame = self._outbound.popleft()
            view = frame.buf.view[:frame.nbytes] if frame.buf is not None else memoryview(b"")
            frame_mac = self._send_mac.digest(_L_FRAME, frame.body, view)
            stripes = _stripes(frame.nbytes, len(self._out), frame.seq)
            frame.pending = len(stripes)
            self._send_ctrl(_K_FRAME, frame.body, frame_mac)
            if not stripes:
                self._tx_done(frame)
                continue
            for idx, start, end in stripes:
                self._wq[idx].put((frame, start, end))

    def _tx_done(self, frame: _TxFrame) -> None:
        if frame.buf is not None:
            (self._tx_pinned if frame.buf.pinned else self._tx_pageable).release(frame.buf)
        frame.buf = None
        with self._cond:
            self._unsent -= 1
            self._cond.notify_all()

    def _writer(self, sock: socket.socket, q: queue.SimpleQueue) -> None:
        while True:
            try:
                item = q.get(timeout=_POLL)
            except queue.Empty:
                if self._stopped():
                    return
                continue
            if item is None:
                return
            frame, start, end = item
            _send_segment(sock, frame.buf.view[start:end], self._cfg.progress_timeout, self._stopped)
            with frame.lock:
                frame.pending -= 1
                last = frame.pending == 0
            if last:
                self._tx_done(frame)

    def _reader(self, sock: socket.socket, q: queue.SimpleQueue) -> None:
        while True:
            try:
                item = q.get(timeout=_POLL)
            except queue.Empty:
                if self._stopped():
                    return
                continue
            if item is None:
                return
            frame, start, end = item
            try:
                _recv_into_exact(sock, frame.buf.view[start:end], self._cfg.progress_timeout, self._stopped)
            except (_EOF, OSError, PeerLost) as exc:
                # Even after the peer's CLOSE (which _quiet() would otherwise swallow): the peer flushed before
                # closing, so a stream cut, reset or stalled mid-frame means lost data, never a clean end.
                why = "closed" if isinstance(exc, _EOF) else f"failed ({exc})"
                self._fail(PeerLost(f"a data stream {why} in the middle of a frame; the partial frame was dropped"),
                           abort_peer=False)
                return
            self._last_rx = time.monotonic()
            frame.segment_done()

    def _assembler(self) -> None:
        while True:
            with self._cond:
                while not self._headers:
                    if self._stopped():
                        raise _Stopped
                    self._cond.wait(_POLL)
                lay = self._headers.popleft()
            if lay.nbytes == 0:
                buf = None
            elif self._device is not None and self._device.type == "cuda":
                buf = self._rx_pool.acquire(lay.nbytes)
            else:
                buf = _HostBuf(lay.nbytes, False)  # owned by the delivered tensors
            stripes = _stripes(lay.nbytes, len(self._in), lay.seq)
            frame = _RxFrame(lay, buf, len(stripes))
            for idx, start, end in stripes:
                self._rq[idx].put((frame, start, end))
            while not frame.done.wait(_POLL):
                if self._stopped():
                    raise _Stopped
            view = buf.view[:lay.nbytes] if buf is not None else memoryview(b"")
            want = self._recv_mac.digest(_L_FRAME, lay.body, view)
            if not hmac.compare_digest(lay.frame_mac, want):
                raise AuthenticationError(f"frame seq {lay.seq} (tag {lay.tag!r}) failed HMAC verification: the payload "
                                          "was tampered with or corrupted; nothing was delivered")
            with self._cond:
                q = self._inbound[lay.tag]
                if len(q) >= self._cfg.max_inflight:
                    raise ProtocolError(f"tag {lay.tag!r}: the peer exceeded {self._cfg.max_inflight} in-flight frames")
                q.append(frame)
                self._rx_pending -= 1
                self._cond.notify_all()


# ----------------------------------------------------------------------------------------------------------------
# Connection set-up


class Listener:
    """A listening socket bound to an explicit ``host`` and ``port`` (``port=0`` picks a free one; see ``.port``).

    ``accept`` waits for one peer, authenticates it and returns a ``Channel``. Owns the listening socket only.
    The default backlog (160) holds a control socket plus 2 x 64 data sockets, the most ``n_streams`` allows.
    """

    def __init__(self, host: str, port: int, *, socket_buffer_bytes: int = 4 << 20, backlog: int = 160) -> None:
        if not host:
            raise ValueError("host must be given explicitly (the address to bind)")
        family, stype, proto, _, addr = socket.getaddrinfo(host, int(port), type=socket.SOCK_STREAM)[0]
        sock = socket.socket(family, stype, proto)
        try:
            if sys.platform == "win32" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            else:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            _tune(sock, socket_buffer_bytes)  # accepted sockets inherit the buffer sizes
            sock.bind(addr)
            sock.listen(backlog)
        except BaseException:
            sock.close()
            raise
        self._sock = sock

    @property
    def address(self) -> tuple:
        return self._sock.getsockname()

    @property
    def port(self) -> int:
        return int(self._sock.getsockname()[1])

    def accept(self, key: PreSharedKey, *, config: ChannelConfig | None = None, allowed_peer: str | None = None,
               allow_any_peer: bool = False, timeout: float | None = None) -> Channel:
        """Wait for one peer and authenticate it.

        ``allowed_peer`` (an IP literal, required unless ``allow_any_peer=True``) refuses every other source address.
        Connections that stay silent past ``ChannelConfig.preauth_timeout``, are malformed, or fail authentication
        are logged, closed and skipped; the accept keeps waiting until the handshake deadline, then raises
        ``HandshakeError`` naming the last rejection.
        """
        if not isinstance(key, PreSharedKey):
            raise TypeError("key must be a PreSharedKey (see load_key)")
        cfg = config or ChannelConfig()
        allowed = _allowed_peer(allowed_peer, allow_any_peer)
        deadline = time.monotonic() + (cfg.handshake_timeout if timeout is None else float(timeout))
        return _server_handshake(self._sock, key, cfg, allowed, deadline)

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass

    def __enter__(self) -> Listener:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def _allowed_peer(allowed_peer: str | None, allow_any_peer: bool) -> Any:
    if allowed_peer is not None and allow_any_peer:
        raise ValueError("pass allowed_peer or allow_any_peer=True, not both")
    if allowed_peer is None:
        if not allow_any_peer:
            raise ValueError("pass allowed_peer=<the peer's IP address> (design section 4.6), or allow_any_peer=True "
                             "to accept any source address")
        log.warning("pp listener accepts connections from any source address (allow_any_peer=True)")
        return None
    return _ip(allowed_peer)


def _short(value: Any) -> str:
    """A bounded repr of an unauthenticated peer value, for error text."""
    text = repr(value)
    return text if len(text) <= 40 else text[:37] + "..."


def _accept_from(lsock: socket.socket, allowed: Any, deadline: float, what: str,
                 buf_bytes: int) -> tuple[socket.socket, str]:
    while True:
        try:
            lsock.settimeout(_remaining(deadline))
            conn, addr = lsock.accept()
        except socket.timeout:
            raise HandshakeError(f"no {what} connection arrived before the handshake deadline") from None
        if allowed is not None and _ip(addr[0]) != allowed:
            log.warning("pp listener refused a %s connection from %s (allowed peer %s)", what, addr[0], allowed)
            conn.close()
            continue
        _tune(conn, buf_bytes)
        return conn, addr[0]


def _close_all(socks: list[socket.socket]) -> None:
    for s in socks:
        try:
            s.close()
        except OSError:
            pass


def _server_auth(ctrl: socket.socket, key: PreSharedKey, cfg: ChannelConfig, deadline: float) -> bytes:
    """Run the challenge-response on one control connection; return the transcript. Raises HandshakeError/OSError."""
    _, hello_body = _hs_recv(ctrl, _K_HELLO, deadline, "the client hello")
    hello = _json_obj(hello_body, "client hello", HandshakeError)
    if hello.get("proto") != PROTO_VERSION:
        raise HandshakeError(f"the client hello has protocol {_short(hello.get('proto'))}, this side {PROTO_VERSION}")
    _hex_field(hello, "nonce", 32, "client hello")  # the client nonce enters the transcript through hello_body
    mine = {"run_id": cfg.run_id, "n_streams": cfg.n_streams, "max_inflight": cfg.max_inflight}
    theirs = {k: hello.get(k) for k in mine}
    if theirs != mine:
        shown = ", ".join(f"{k}={_short(v)}" for k, v in theirs.items())
        raise HandshakeError(f"the client's settings ({shown}) do not match this side's {mine}")
    nonce_s = secrets.token_bytes(32)
    transcript = hello_body + nonce_s
    challenge = {"nonce": nonce_s.hex(), "proof": key.digest(_L_SERVER, transcript).hex()}
    _hs_send(ctrl, _K_CHALLENGE, json.dumps(challenge).encode("utf-8"), deadline)
    _, resp_body = _hs_recv(ctrl, _K_RESPONSE, deadline, "the client proof")
    proof_c = _hex_field(_json_obj(resp_body, "client proof", HandshakeError), "proof", _DIGEST, "client proof")
    if not hmac.compare_digest(proof_c, key.digest(_L_CLIENT, transcript)):
        raise HandshakeError("the client failed HMAC authentication (the pre-shared keys differ)")
    return transcript


def _server_handshake(lsock: socket.socket, key: PreSharedKey, cfg: ChannelConfig, allowed: Any,
                      deadline: float) -> Channel:
    last_rejection = None
    while True:  # control phase: skip silent, malformed or unauthenticated connections until the deadline
        try:
            ctrl, peer = _accept_from(lsock, allowed, deadline, "control", cfg.socket_buffer_bytes)
        except HandshakeError as exc:
            if last_rejection is None:
                raise
            raise HandshakeError(f"{exc}; last rejected connection: {last_rejection}") from None
        conn_deadline = min(deadline, time.monotonic() + cfg.preauth_timeout)
        try:
            transcript = _server_auth(ctrl, key, cfg, conn_deadline)
            break
        except (HandshakeError, OSError) as exc:
            last_rejection = str(exc) if isinstance(exc, HandshakeError) else f"socket error: {exc}"
            log.warning("pp listener rejected a control connection from %s: %s", peer, last_rejection)
            _close_all([ctrl])
        except Exception:  # e.g. MemoryError: never leak the accepted control socket
            _close_all([ctrl])
            raise
    opened: list[socket.socket] = [ctrl]
    try:
        auth = _Mac(key.digest(_L_AUTH, transcript))
        sid = auth.digest(_L_SID)[:16]
        c2s, s2c = _Mac(key.digest(_L_C2S, transcript)), _Mac(key.digest(_L_S2C, transcript))
        streams: dict[tuple[str, int], socket.socket] = {}
        peer_ip = _ip(peer)
        while len(streams) < 2 * cfg.n_streams:
            conn, _ = _accept_from(lsock, peer_ip, deadline, "data", cfg.socket_buffer_bytes)
            conn_deadline = min(deadline, time.monotonic() + cfg.preauth_timeout)
            try:
                _, dbody = _hs_recv(conn, _K_DATA_HELLO, conn_deadline, "a data stream hello")
                d = _json_obj(dbody, "data stream hello", HandshakeError)
                direction, index = d.get("dir"), d.get("index")
                got_sid = _hex_field(d, "sid", 16, "data stream hello")
                proof = _hex_field(d, "proof", _DIGEST, "data stream hello")
                if direction not in ("c2s", "s2c") or not _is_int(index) or not 0 <= index < cfg.n_streams:
                    raise HandshakeError("malformed data stream hello")
                want = auth.digest(_L_DATA, sid, direction.encode("ascii"), struct.pack("<I", index))
                if not (hmac.compare_digest(got_sid, sid) and hmac.compare_digest(proof, want)):
                    raise HandshakeError("a data stream failed HMAC authentication")
            except (HandshakeError, OSError) as exc:
                log.warning("pp listener rejected a data connection from %s: %s", peer, exc)
                _close_all([conn])
                continue
            except Exception:  # e.g. MemoryError: never leak the accepted data socket
                _close_all([conn])
                raise
            opened.append(conn)
            if (direction, index) in streams:  # only the authenticated client can produce a valid proof
                raise HandshakeError(f"duplicate data stream {direction}/{index}")
            streams[(direction, index)] = conn
        ctrl.settimeout(_remaining(deadline))
        ctrl.sendall(_encode_ctrl(s2c, 0, _K_READY, b""))
        return Channel(role="server", ctrl=ctrl,
                       out_streams=[streams[("s2c", i)] for i in range(cfg.n_streams)],
                       in_streams=[streams[("c2s", i)] for i in range(cfg.n_streams)],
                       send_mac=s2c, recv_mac=c2s, tx_ctr=1, rx_ctr=0, config=cfg, peer=peer)
    except BaseException as exc:
        _close_all(opened)
        if isinstance(exc, OSError):
            raise HandshakeError(f"socket error during the handshake: {exc}") from None
        raise


def _open(host: str, port: int, deadline: float, buf_bytes: int, retry_refused: bool) -> socket.socket:
    last: OSError | None = None
    while True:
        for family, stype, proto, _, addr in socket.getaddrinfo(host, int(port), type=socket.SOCK_STREAM):
            sock = socket.socket(family, stype, proto)
            try:
                _tune(sock, buf_bytes)
                sock.settimeout(_remaining(deadline))
                sock.connect(addr)
                return sock
            except OSError as exc:
                sock.close()
                last = exc
        if not retry_refused or time.monotonic() + 0.2 >= deadline:
            raise HandshakeError(f"cannot connect to {host}:{port}: {last}")
        time.sleep(0.2)  # the listener may not be up yet; nothing has been sent, so a retry is safe


def connect(host: str, port: int, key: PreSharedKey, *, config: ChannelConfig | None = None,
            timeout: float | None = None) -> Channel:
    """Connect out to a ``serve``/``Listener`` at an explicit ``host``:``port`` and authenticate both ways.

    Refused connections are retried until the handshake deadline (nothing has been sent yet); nothing is retried after.
    """
    if not isinstance(key, PreSharedKey):
        raise TypeError("key must be a PreSharedKey (see load_key)")
    if not host:
        raise ValueError("host must be given explicitly")
    cfg = config or ChannelConfig()
    deadline = time.monotonic() + (cfg.handshake_timeout if timeout is None else float(timeout))
    opened: list[socket.socket] = []
    try:
        ctrl = _open(host, port, deadline, cfg.socket_buffer_bytes, retry_refused=True)
        opened.append(ctrl)
        nonce_c = secrets.token_bytes(32)
        hello_body = json.dumps({"proto": PROTO_VERSION, "run_id": cfg.run_id, "n_streams": cfg.n_streams,
                                 "max_inflight": cfg.max_inflight, "nonce": nonce_c.hex()},
                                sort_keys=True).encode("utf-8")
        _hs_send(ctrl, _K_HELLO, hello_body, deadline)
        try:
            _, ch_body = _hs_recv(ctrl, _K_CHALLENGE, deadline, "the server challenge")
        except HandshakeError as exc:
            raise HandshakeError(f"{exc} (the server refused this client's address or its run_id / n_streams / "
                                 "max_inflight settings)") from None
        ch = _json_obj(ch_body, "server challenge", HandshakeError)
        nonce_s = _hex_field(ch, "nonce", 32, "server challenge")
        proof_s = _hex_field(ch, "proof", _DIGEST, "server challenge")
        transcript = hello_body + nonce_s
        if not hmac.compare_digest(proof_s, key.digest(_L_SERVER, transcript)):
            raise HandshakeError("the server failed HMAC authentication (the pre-shared keys differ)")
        _hs_send(ctrl, _K_RESPONSE, json.dumps({"proof": key.digest(_L_CLIENT, transcript).hex()}).encode("utf-8"),
                 deadline)
        auth = _Mac(key.digest(_L_AUTH, transcript))
        sid = auth.digest(_L_SID)[:16]
        c2s, s2c = _Mac(key.digest(_L_C2S, transcript)), _Mac(key.digest(_L_S2C, transcript))
        streams: dict[tuple[str, int], socket.socket] = {}
        for direction in ("c2s", "s2c"):
            for index in range(cfg.n_streams):
                s = _open(host, port, deadline, cfg.socket_buffer_bytes, retry_refused=False)
                opened.append(s)
                proof = auth.digest(_L_DATA, sid, direction.encode("ascii"), struct.pack("<I", index))
                body = json.dumps({"sid": sid.hex(), "dir": direction, "index": index, "proof": proof.hex()})
                _hs_send(s, _K_DATA_HELLO, body.encode("utf-8"), deadline)
                streams[(direction, index)] = s
        try:
            prefix, _ = _hs_recv(ctrl, _K_READY, deadline, "the server READY")
            got = _hs_recv_exact(ctrl, _DIGEST, deadline, "the server READY")
        except HandshakeError as exc:
            raise HandshakeError(f"{exc} (the server rejected this client's proof or a data stream)") from None
        if not hmac.compare_digest(got, s2c.digest(_CTR.pack(0), prefix, b"", b"")):
            raise HandshakeError("the server READY failed HMAC verification")
        return Channel(role="client", ctrl=ctrl,
                       out_streams=[streams[("c2s", i)] for i in range(cfg.n_streams)],
                       in_streams=[streams[("s2c", i)] for i in range(cfg.n_streams)],
                       send_mac=c2s, recv_mac=s2c, tx_ctr=0, rx_ctr=1, config=cfg, peer=f"{host}:{port}")
    except BaseException as exc:
        for s in opened:
            try:
                s.close()
            except OSError:
                pass
        if isinstance(exc, OSError):
            raise HandshakeError(f"socket error during the handshake: {exc}") from None
        raise


def serve(host: str, port: int, key: PreSharedKey, *, config: ChannelConfig | None = None,
          allowed_peer: str | None = None, allow_any_peer: bool = False, timeout: float | None = None) -> Channel:
    """Listen on an explicit ``host``:``port``, accept one authenticated peer, close the listener, return the channel.

    ``allowed_peer`` (the peer's IP) is required unless ``allow_any_peer=True``; see ``Listener.accept``.
    """
    cfg = config or ChannelConfig()
    if allowed_peer is None and not allow_any_peer:
        _allowed_peer(None, False)  # raises before binding
    with Listener(host, port, socket_buffer_bytes=cfg.socket_buffer_bytes) as lst:
        return lst.accept(key, config=cfg, allowed_peer=allowed_peer, allow_any_peer=allow_any_peer, timeout=timeout)


def sync_global_grad_norm(
    channel: Channel,
    local_grad_norm: float | torch.Tensor,
    *,
    step: int,
    timeout: float | None = None,
) -> float:
    """Reduce per-stage gradient L2 norms across an authenticated ``Channel`` with bit-identical IEEE-754 output.

    Delegates to ``channel.allreduce_scalar("grad_norm", val, step=step, op="norm", timeout=timeout)`` so the
    server side computes ``torch.linalg.vector_norm(torch.tensor([own, peer], dtype=torch.float64))`` and sends
    the exact reduced bits back to the client (NaN propagates to both peers if either stage is non-finite).
    """
    if not isinstance(channel, Channel):
        raise TypeError(f"Expected pp_transport.Channel, got {type(channel).__name__}")
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError(f"step must be a non-negative int, got {step!r}")
    val = float(local_grad_norm.detach().item()) if isinstance(local_grad_norm, torch.Tensor) else float(local_grad_norm)
    if val < 0.0:
        raise ValueError(f"local_grad_norm must be non-negative, got {val!r}")
    return channel.allreduce_scalar("grad_norm", val, step=step, op="norm", timeout=timeout)


# ----------------------------------------------------------------------------------------------------------------
# Loopback microbenchmark (not a test)


def loopback_bench(n_streams: int = 8, frame_mib: int = 34, frames: int = 24, host: str = "127.0.0.1") -> dict:
    """Send ``frames`` fp32 frames of ``frame_mib`` MiB one way over loopback; return MB/s (1 MB = 1e6 bytes).

    The timing covers staging, both HMACs, striping and reassembly. The key is random per call.
    """
    key = PreSharedKey(secrets.token_bytes(32))
    cfg = ChannelConfig(run_id="loopback-bench", n_streams=n_streams, recv_timeout=120.0, send_timeout=120.0)
    holder: dict[str, Any] = {}

    def dial(port: int) -> None:
        try:
            holder["c"] = connect(host, port, key, config=cfg)
        except BaseException as exc:  # reported below on the calling thread
            holder["e"] = exc

    with Listener(host, 0, socket_buffer_bytes=cfg.socket_buffer_bytes) as lst:
        t = threading.Thread(target=dial, args=(lst.port,))
        t.start()
        server = lst.accept(key, config=cfg, allowed_peer=host)
        t.join()
    if "e" in holder:
        server.close()
        raise holder["e"]
    client = holder["c"]
    try:
        x = torch.empty(frame_mib * (1 << 20) // 4, dtype=torch.float32).uniform_()
        nbytes = x.numel() * 4
        received = []

        def drain() -> None:
            for i in range(frames):
                received.append(server.recv("bench", step=i, microbatch=0)[0]["x"].numel())

        rx = threading.Thread(target=drain)
        start = time.perf_counter()
        rx.start()
        for i in range(frames):
            client.send("bench", {"x": x}, {"step": i, "microbatch": 0})
        client.flush()
        rx.join()
        elapsed = time.perf_counter() - start
        if len(received) != frames:
            raise TransportError(f"bench received {len(received)} of {frames} frames")
        return {"n_streams": n_streams, "frame_bytes": nbytes, "frames": frames, "seconds": elapsed,
                "MB_per_s": frames * nbytes / elapsed / 1e6}
    finally:
        client.close()
        server.close()


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Loopback throughput microbenchmark for the pp transport.")
    ap.add_argument("--streams", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--frame-mib", type=int, default=34)
    ap.add_argument("--frames", type=int, default=24)
    args = ap.parse_args()
    for n in args.streams:
        r = loopback_bench(n_streams=n, frame_mib=args.frame_mib, frames=args.frames)
        print(f"streams={r['n_streams']} frames={r['frames']} x {r['frame_bytes']} B: "
              f"{r['MB_per_s']:.0f} MB/s ({r['seconds']:.2f} s)")
