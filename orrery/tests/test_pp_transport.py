"""Loopback tests for the pipeline tensor transport (``orrery/pp_transport.py``, design section 4.6).

CPU tensors over 127.0.0.1 only, free ephemeral ports (bind to port 0). Keys are random per test; no key is a literal.
"""
from __future__ import annotations

import dataclasses
import json
import logging
import pickle
import secrets
import socket
import struct
import sys
import threading
import time
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import orrery.pp_transport as pp  # noqa: E402

HOST = "127.0.0.1"
CFG = pp.ChannelConfig(run_id="test", n_streams=8, recv_timeout=30.0, send_timeout=30.0,
                       heartbeat_interval=0.5, missed_heartbeats=20, handshake_timeout=20.0)
FAST_LOSS = pp.ChannelConfig(run_id="test", n_streams=4, recv_timeout=30.0, send_timeout=30.0,
                             heartbeat_interval=0.2, missed_heartbeats=3, handshake_timeout=20.0)
_INT_VIEW = {torch.float32: torch.int32, torch.bfloat16: torch.int16, torch.int64: torch.int64,
             torch.uint16: torch.int16, torch.float64: torch.int64, torch.bool: torch.uint8}


def _pair(cfg=CFG, *, secret=None, client_secret=None, allowed_peer=HOST, timeout=20.0):
    """(server, client); either may be the exception its side raised."""
    secret = secret if secret is not None else secrets.token_bytes(32)
    skey = pp.PreSharedKey(secret)
    ckey = pp.PreSharedKey(client_secret if client_secret is not None else secret)
    res = {}
    with pp.Listener(HOST, 0) as lst:
        def dial():
            try:
                res["c"] = pp.connect(HOST, lst.port, ckey, config=cfg, timeout=timeout)
            except BaseException as exc:
                res["c"] = exc

        t = threading.Thread(target=dial, daemon=True)
        t.start()
        try:
            server = lst.accept(skey, config=cfg, allowed_peer=allowed_peer, timeout=timeout)
        except BaseException as exc:
            server = exc
        t.join(timeout + 10)
    return server, res.get("c")


@pytest.fixture
def chan():
    made = []

    def make(cfg=CFG, **kw):
        s, c = _pair(cfg, **kw)
        for x in (s, c):
            if isinstance(x, pp.Channel):
                made.append(x)
        assert isinstance(s, pp.Channel) and isinstance(c, pp.Channel), (s, c)
        return s, c

    yield make
    for ch in made:
        ch.close(timeout=2.0)


class _Bg:
    """Run ``fn`` on a thread; ``result()`` re-raises its exception."""

    def __init__(self, fn, *args, **kw):
        self._out = {}

        def body():
            try:
                self._out["v"] = fn(*args, **kw)
            except BaseException as exc:
                self._out["e"] = exc

        self._t = threading.Thread(target=body, daemon=True)
        self._t.start()

    def result(self, timeout=60.0):
        self._t.join(timeout)
        assert not self._t.is_alive(), "background call did not finish"
        if "e" in self._out:
            raise self._out["e"]
        return self._out.get("v")


def _random(shape, dtype, gen):
    numel = 1
    for d in shape:
        numel *= d
    raw = torch.randint(0, 256, (numel * dtype.itemsize,), dtype=torch.uint8, generator=gen)
    return raw.view(dtype).reshape(shape)


def _same_bits(a, b):
    assert a.dtype == b.dtype and tuple(a.shape) == tuple(b.shape)
    iv = _INT_VIEW[a.dtype]
    return torch.equal(a.contiguous().view(iv), b.contiguous().view(iv))


SHAPES = [(), (0,), (1,), (7,), (3, 5, 2), (4, 0, 3), (1, 2048, 64)]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.int64, torch.uint16],
                         ids=["fp32", "bf16", "int64", "uint16"])
def test_round_trip_is_bit_exact(chan, dtype):
    server, client = chan()
    gen = torch.Generator().manual_seed(1234)
    tensors = {f"t{i}": _random(shape, dtype, gen) for i, shape in enumerate(SHAPES)}
    if dtype.is_floating_point:
        tensors["special"] = torch.tensor([float("nan"), -0.0, float("inf"), -float("inf"), 1e-40, 0.0], dtype=dtype)
    meta = {"step": 3, "microbatch": 1, "lr_mult": 0.1 + 0.2, "mode": "train"}
    client.send("act", tensors, meta)
    got, got_meta = server.recv("act", step=3, microbatch=1)
    assert list(got) == list(tensors)
    for name, t in tensors.items():
        assert _same_bits(t, got[name]), name
    assert got_meta == meta and got_meta["lr_mult"] == 0.1 + 0.2
    # and the other direction
    server.send("grad", tensors, {"step": 3, "microbatch": 1})
    back, _ = client.recv("grad", step=3, microbatch=1)
    assert all(_same_bits(t, back[n]) for n, t in tensors.items())


def test_mixed_dtypes_in_one_frame_and_send_copies_its_input(chan):
    server, client = chan()
    gen = torch.Generator().manual_seed(7)
    x = _random((1, 64, 32), torch.float32, gen)
    v = _random((1, 4, 64, 8), torch.bfloat16, gen)
    ids = torch.arange(64, dtype=torch.int64).reshape(1, 64)
    flags = torch.tensor([True, False, True])
    original = x.clone()
    client.send("c", {"x": x, "v_first": v, "input_ids": ids, "flags": flags}, {"step": 0, "microbatch": 0})
    x.add_(1.0)  # the frame was staged at send time; a later in-place update must not leak into it
    got, _ = server.recv("c", step=0, microbatch=0)
    assert _same_bits(got["x"], original) and _same_bits(got["v_first"], v)
    assert torch.equal(got["input_ids"], ids) and torch.equal(got["flags"], flags)


def test_large_34mib_frame_is_striped_over_8_streams(chan, monkeypatch):
    server, client = chan()
    n = 34 * (1 << 20) // 4
    big = _random((n,), torch.float32, torch.Generator().manual_seed(99))
    segments = []
    real = pp._send_segment

    def recording(sock, view, *a):
        if any(sock is s for s in client._out):
            segments.append((id(sock), len(view)))
        return real(sock, view, *a)

    monkeypatch.setattr(pp, "_send_segment", recording)
    client.send("x", {"x": big}, {"step": 0, "microbatch": 0})
    got, _ = server.recv("x", step=0, microbatch=0, timeout=60)
    assert _same_bits(big, got["x"])
    assert len(segments) == 8 and len({sid for sid, _ in segments}) == 8, segments
    assert sum(size for _, size in segments) == 34 * (1 << 20)
    assert pp._stripes(34 * (1 << 20), 8, 0) == [(i, i * 4456448, (i + 1) * 4456448) for i in range(8)]


def test_stripes_cover_the_payload_exactly():
    for nbytes in (1, 4095, 262144, 262145, 1 << 20, 34 * (1 << 20) + 13):
        for n in (1, 3, 8):
            for seq in (0, 5):
                st = pp._stripes(nbytes, n, seq)
                assert st[0][1] == 0 and st[-1][2] == nbytes
                assert all(a[2] == b[1] for a, b in zip(st, st[1:]))
                assert len({i for i, _, _ in st}) == len(st) <= n
    assert pp._stripes(0, 8, 0) == []


def test_ordering_under_concurrent_sends_in_both_directions(chan):
    server, client = chan()
    frames = 25

    def payload(k, i):
        size = 1000 + (i * 37 % 5) * 70000  # some frames are big enough to stripe
        return {"v": torch.full((size,), k * 1000 + i, dtype=torch.int64)}

    def sender(ch, k):
        for i in range(frames):
            ch.send(f"t{k}", payload(k, i), {"step": i // 5, "microbatch": i % 5})

    def receiver(ch, k):
        for i in range(frames):
            got, meta = ch.recv(f"t{k}", step=i // 5, microbatch=i % 5)
            assert torch.equal(got["v"], payload(k, i)["v"]), (k, i)
        return frames

    jobs = []
    for k in range(4):
        jobs += [_Bg(sender, client, k), _Bg(receiver, server, k), _Bg(sender, server, k + 10),
                 _Bg(receiver, client, k + 10)]
    results = [j.result(120) for j in jobs]
    assert results.count(frames) == 8


def test_microbatch_mismatch_raises_and_aborts_the_channel(chan):
    server, client = chan()
    client.send("act", {"x": torch.ones(4)}, {"step": 2, "microbatch": 0})
    with pytest.raises(pp.FrameSequenceError, match="microbatch"):
        server.recv("act", step=2, microbatch=1)
    with pytest.raises(pp.FrameSequenceError):
        server.recv("act", step=2, microbatch=1)  # the channel stays failed
    with pytest.raises(pp.PeerLost):
        _wait_for_error(client)


def test_step_mismatch_raises(chan):
    server, client = chan()
    client.send("act", {"x": torch.ones(4)}, {"step": 5, "microbatch": 0})
    with pytest.raises(pp.FrameSequenceError, match="step 4"):
        server.recv("act", step=4, microbatch=0)


def test_sequence_number_gap_raises(chan):
    server, client = chan()
    client.send("a", {"x": torch.ones(2)}, {"step": 0, "microbatch": 0})
    assert server.recv("a", step=0, microbatch=0)[0]["x"].sum() == 2
    client._send_seq += 3  # the next frame skips three sequence numbers (validly MACed by the sender)
    client.send("a", {"x": torch.ones(2)}, {"step": 0, "microbatch": 1})
    with pytest.raises(pp.ProtocolError, match="sequence number 4, expected 1"):
        server.recv("a", step=0, microbatch=1)


def test_non_increasing_ids_are_refused_at_send(chan):
    server, client = chan()
    client.send("a", {"x": torch.ones(1)}, {"step": 1, "microbatch": 1})
    with pytest.raises(pp.FrameSequenceError, match="strictly increase"):
        client.send("a", {"x": torch.ones(1)}, {"step": 1, "microbatch": 0})
    server.recv("a", step=1, microbatch=1)
    client.send("a", {"x": torch.ones(1)}, {"step": 2, "microbatch": 0})  # the channel is still healthy
    server.recv("a", step=2, microbatch=0)


def test_wrong_key_fails_the_handshake_on_both_sides():
    server, client = _pair(secret=secrets.token_bytes(32), client_secret=secrets.token_bytes(32), timeout=3.0)
    assert isinstance(client, pp.HandshakeError) and "keys differ" in str(client), client
    assert isinstance(server, pp.HandshakeError) and "last rejected connection" in str(server), server


def test_mismatched_settings_fail_the_handshake():
    secret = secrets.token_bytes(32)
    with pp.Listener(HOST, 0) as lst:
        bg = _Bg(pp.connect, HOST, lst.port, pp.PreSharedKey(secret),
                 config=pp.ChannelConfig(run_id="other", handshake_timeout=10.0))
        with pytest.raises(pp.HandshakeError, match="do not match"):
            lst.accept(pp.PreSharedKey(secret), config=pp.ChannelConfig(run_id="test", handshake_timeout=3.0),
                       allowed_peer=HOST)
        with pytest.raises(pp.HandshakeError):
            bg.result(30)


@pytest.mark.parametrize("phase", ["control", "data"])
def test_non_oserror_during_server_handshake_closes_the_accepted_socket(phase, monkeypatch):
    secret = secrets.token_bytes(32)
    seen: list[socket.socket] = []
    if phase == "control":
        def boom(ctrl, *a, **kw):
            seen.append(ctrl)
            raise MemoryError("injected")

        monkeypatch.setattr(pp, "_server_auth", boom)
    else:
        real_recv = pp._hs_recv
        real_accept = pp._accept_from
        data_conns: list[socket.socket] = []

        def recording_accept(lsock, allowed, deadline, what, buf):
            conn, addr = real_accept(lsock, allowed, deadline, what, buf)
            if what == "data":
                data_conns.append(conn)
            return conn, addr

        def recv(conn, kind, *a, **kw):
            if kind == pp._K_DATA_HELLO:
                seen.extend(data_conns)
                raise MemoryError("injected")
            return real_recv(conn, kind, *a, **kw)

        monkeypatch.setattr(pp, "_accept_from", recording_accept)
        monkeypatch.setattr(pp, "_hs_recv", recv)
    with pp.Listener(HOST, 0) as lst:
        bg = _Bg(pp.connect, HOST, lst.port, pp.PreSharedKey(secret), config=CFG, timeout=5.0)
        with pytest.raises(MemoryError):
            lst.accept(pp.PreSharedKey(secret), config=CFG, allowed_peer=HOST, timeout=5.0)
        with pytest.raises(Exception):
            bg.result(30)
    assert seen and all(s.fileno() == -1 for s in seen), "an accepted socket leaked"


def test_refused_source_address_never_gets_a_channel():
    server, client = _pair(allowed_peer="192.0.2.1", timeout=1.5)  # TEST-NET-1: never the loopback source
    assert isinstance(server, pp.HandshakeError) and "no control connection" in str(server), server
    assert isinstance(client, pp.HandshakeError), client


def test_tampered_payload_is_rejected_and_nothing_is_delivered(chan, monkeypatch):
    server, client = chan()
    real = pp._send_segment
    flipped = []

    def tamper(sock, view, *a):
        if not flipped and any(sock is s for s in client._out):
            bad = bytearray(view)
            bad[len(bad) // 2] ^= 0x01
            flipped.append(True)
            return real(sock, memoryview(bad), *a)
        return real(sock, view, *a)

    monkeypatch.setattr(pp, "_send_segment", tamper)
    client.send("act", {"x": torch.zeros(1 << 20)}, {"step": 0, "microbatch": 0})
    with pytest.raises(pp.AuthenticationError, match="HMAC"):
        server.recv("act", step=0, microbatch=0, timeout=20)
    assert flipped
    assert isinstance(_wait_for_error(client, raise_it=False), pp.PeerLost)  # PeerAborted or the cut connection


def test_recv_timeout_raises_and_the_channel_stays_usable(chan):
    server, client = chan()
    t0 = time.monotonic()
    with pytest.raises(pp.RecvTimeout):
        server.recv("never", step=0, microbatch=0, timeout=0.3)
    assert 0.25 <= time.monotonic() - t0 < 5.0
    with pytest.raises(pp.RecvTimeout):
        server.recv_scalar("never", step=0, timeout=0.2)
    client.send("after", {"x": torch.ones(3)}, {"step": 0, "microbatch": 0})
    assert server.recv("after", step=0, microbatch=0)[0]["x"].sum() == 3


def _wait_for_error(ch, timeout=10.0, raise_it=True):
    deadline = time.monotonic() + timeout
    while ch.error is None and time.monotonic() < deadline:
        time.sleep(0.02)
    if raise_it and ch.error is not None:
        raise ch.error
    return ch.error


def _kill(ch):
    for s in ch._sockets():
        try:
            s.close()
        except OSError:
            pass


def test_killing_the_peer_sockets_raises_peer_lost_within_the_bound(chan):
    server, client = chan(FAST_LOSS)
    waiter = _Bg(server.recv, "act", step=0, microbatch=0, timeout=20)
    time.sleep(0.3)
    t0 = time.monotonic()
    _kill(client)
    with pytest.raises(pp.PeerLost):
        waiter.result(30)
    assert time.monotonic() - t0 <= FAST_LOSS.peer_loss_bound + 2.0


def test_a_silent_peer_is_detected_by_the_heartbeat_within_the_bound(chan, monkeypatch):
    server, client = chan(FAST_LOSS)
    time.sleep(0.5)
    monkeypatch.setattr(client, "_send_heartbeat", lambda: None)  # the peer stays connected but goes silent
    t0 = time.monotonic()
    with pytest.raises(pp.PeerLost, match="no message from the peer"):
        server.recv("act", step=0, microbatch=0, timeout=20)
    elapsed = time.monotonic() - t0
    bound = FAST_LOSS.peer_loss_bound
    assert bound - FAST_LOSS.heartbeat_interval - 0.1 <= elapsed <= bound + 2.0, elapsed


def test_a_peer_lost_mid_frame_delivers_no_partial_frame(chan, monkeypatch):
    server, client = chan(FAST_LOSS)
    real = pp._send_segment

    def die_halfway(sock, view, *a):
        if any(sock is s for s in client._out) and len(view) > 4096:
            real(sock, view[:len(view) // 2], *a)
            _kill(client)
            raise ConnectionResetError("simulated host loss")
        return real(sock, view, *a)

    monkeypatch.setattr(pp, "_send_segment", die_halfway)
    client.send("act", {"x": torch.ones(1 << 20)}, {"step": 0, "microbatch": 0})
    with pytest.raises(pp.PeerLost):
        server.recv("act", step=0, microbatch=0, timeout=20)
    assert not server._inbound.get("act")


@pytest.mark.parametrize("op,dtype", [("norm", torch.float32), ("sum", torch.float64), ("max", torch.float64)])
def test_allreduce_scalar_gives_the_same_bits_on_both_sides(chan, op, dtype):
    server, client = chan()
    a, b = 3.0000001, 4.123456789
    if op == "max":
        b = float("nan")
    for step in range(3):
        bg = _Bg(client.allreduce_scalar, "gn", b, step=step, op=op, dtype=dtype)
        mine = server.allreduce_scalar("gn", a, step=step, op=op, dtype=dtype)
        theirs = bg.result(30)
        assert mine.hex() == theirs.hex()
    pair = torch.tensor([a, b], dtype=dtype)
    want = {"norm": torch.linalg.vector_norm, "sum": torch.sum, "max": torch.max}[op](pair).item()
    assert mine.hex() == float(want).hex()


def test_scalar_step_mismatch_raises(chan):
    server, client = chan()
    client.send_scalar("coef", 0.5, step=7)
    with pytest.raises(pp.FrameSequenceError, match="expected step 8"):
        server.recv_scalar("coef", step=8)


def test_graceful_close_delivers_queued_frames_then_reports_closed(chan):
    server, client = chan()
    client.send("a", {"x": torch.arange(300000)}, {"step": 0, "microbatch": 0})
    client.close()
    got, _ = server.recv("a", step=0, microbatch=0, timeout=10)
    assert torch.equal(got["x"], torch.arange(300000))
    with pytest.raises(pp.ChannelClosed):
        server.recv("a", step=0, microbatch=1, timeout=10)
    assert server.error is None


def test_no_key_material_in_errors_or_logs(chan, monkeypatch, caplog, tmp_path):
    caplog.set_level(logging.DEBUG)
    secret = secrets.token_bytes(32)
    texts = []
    server, client = _pair(secret=secret, client_secret=secrets.token_bytes(32), timeout=3.0)
    texts += [str(server), repr(server), str(client), repr(client)]
    server, client = chan(secret=secret)
    real = pp._send_segment

    def tamper(sock, view, *a):
        if any(sock is s for s in client._out):
            bad = bytearray(view)
            bad[0] ^= 0xFF
            return real(sock, memoryview(bad), *a)
        return real(sock, view, *a)

    monkeypatch.setattr(pp, "_send_segment", tamper)
    client.send("act", {"x": torch.zeros(1 << 18)}, {"step": 0, "microbatch": 0})
    with pytest.raises(pp.AuthenticationError) as info:
        server.recv("act", step=0, microbatch=0, timeout=20)
    texts += [str(info.value), repr(info.value), repr(server), repr(client), repr(pp.PreSharedKey(secret))]
    texts.append(str(_wait_for_error(client, raise_it=False)))
    short = tmp_path / "short.key"
    short.write_bytes(secret[:20])
    with pytest.raises(pp.KeyLoadError) as kinfo:
        pp.load_key(short)
    texts.append(str(kinfo.value))
    texts.append(caplog.text)
    blob = "\n".join(texts)
    for form in (secret.hex(), secret.hex().upper(), repr(secret)[2:-1], secret[:20].hex()):
        assert form not in blob
    assert "AuthenticationError" in caplog.text  # the failure itself is logged


def test_load_key_sources(tmp_path, monkeypatch):
    secret = secrets.token_bytes(32)
    raw = tmp_path / "raw.key"
    raw.write_bytes(secret)
    hexf = tmp_path / "hex.key"
    hexf.write_text(secret.hex() + "\n", encoding="ascii")
    s1, s2 = pp.PreSharedKey(secret), pp.load_key(raw)
    assert s1.digest(b"m") == s2.digest(b"m") == pp.load_key(hexf).digest(b"m")
    monkeypatch.setenv("PP_TEST_KEY_HEX", secret.hex())
    assert pp.load_key(env_var="PP_TEST_KEY_HEX").digest(b"m") == s1.digest(b"m")
    monkeypatch.setenv(pp.KEY_FILE_ENV, str(raw))
    assert pp.load_key().digest(b"m") == s1.digest(b"m")
    monkeypatch.delenv(pp.KEY_FILE_ENV)
    with pytest.raises(pp.KeyLoadError, match=pp.KEY_FILE_ENV):
        pp.load_key()
    monkeypatch.setenv("PP_TEST_KEY_HEX", "not hex at all")
    with pytest.raises(pp.KeyLoadError, match="hex"):
        pp.load_key(env_var="PP_TEST_KEY_HEX")
    with pytest.raises(pp.KeyLoadError):
        pp.load_key(tmp_path / "missing.key")
    with pytest.raises(ValueError):
        pp.load_key(raw, env_var="PP_TEST_KEY_HEX")


def test_key_is_redacted_and_not_picklable():
    secret = secrets.token_bytes(32)
    key = pp.PreSharedKey(secret)
    assert secret.hex() not in repr(key) and "redacted" in repr(key) and str(key) == repr(key)
    with pytest.raises(TypeError):
        pickle.dumps(key)
    with pytest.raises(pp.KeyLoadError):
        pp.PreSharedKey(secret[:31])


def test_ctypes_view_aliases_the_tensor_memory():
    t = torch.zeros(64, dtype=torch.uint8)  # the pinned staging path uses the same view over pinned memory
    view = pp._ctypes_view(t)
    view[5] = 9
    t[6] = 4
    assert t[5].item() == 9 and view[6] == 4 and len(view) == 64


# ---------------------------------------------------------------------------------------------------------------
# Review cycle 1: control-message counter, layout length checks, credits, header size, pre-auth, close, NaN bits


def _ctrl_kind(view):
    return bytes(view[6:7])[0] if len(view) >= 7 else None


def test_a_replayed_control_message_is_rejected(chan, monkeypatch):
    server, client = chan()
    real = pp._send_segment
    done = []

    def replay(sock, view, *a):
        r = real(sock, view, *a)
        if sock is client._ctrl and not done and _ctrl_kind(view) == pp._K_HEARTBEAT:
            done.append(1)
            real(sock, view, *a)  # the exact bytes again
        return r

    monkeypatch.setattr(pp, "_send_segment", replay)
    err = _wait_for_error(server, raise_it=False)
    assert done and isinstance(err, pp.AuthenticationError), err


def test_a_dropped_control_message_is_detected(chan, monkeypatch):
    server, client = chan()
    real = pp._send_segment
    dropped = []

    def drop(sock, view, *a):
        if sock is client._ctrl and not dropped and _ctrl_kind(view) == pp._K_HEARTBEAT:
            dropped.append(1)  # never reaches the wire, but the sender's counter has moved on
            return None
        return real(sock, view, *a)

    monkeypatch.setattr(pp, "_send_segment", drop)
    err = _wait_for_error(server, raise_it=False)
    assert dropped and isinstance(err, pp.AuthenticationError), err


def test_reordered_control_messages_are_detected(chan, monkeypatch):
    server, client = chan()
    real = pp._send_segment
    held = []

    def swap(sock, view, *a):
        if sock is client._ctrl and _ctrl_kind(view) == pp._K_HEARTBEAT:
            if not held:
                held.append(bytes(view))  # hold the first heartbeat ...
                return None
            if held[0] is not None:
                r = real(sock, view, *a)  # ... send the next one ...
                late, held[0] = held[0], None
                real(sock, memoryview(late), *a)  # ... then the held one
                return r
        return real(sock, view, *a)

    monkeypatch.setattr(pp, "_send_segment", swap)
    err = _wait_for_error(server, raise_it=False)
    assert held and held[0] is None and isinstance(err, pp.AuthenticationError), err


def test_a_credit_for_a_tag_never_sent_aborts(chan):
    server, client = chan()
    server._send_ctrl(pp._K_CREDIT, json.dumps({"tag": "ghost"}).encode("utf-8"))  # validly MACed, but bogus
    err = _wait_for_error(client, raise_it=False)
    assert isinstance(err, pp.ProtocolError) and "never sent" in str(err), err


def test_a_frame_beyond_max_inflight_aborts(chan):
    server, client = chan()
    client._credits["t"] = 10  # a sender that ignores its credits
    for mb in range(CFG.max_inflight + 1):
        client.send("t", {"x": torch.ones(8)}, {"step": 0, "microbatch": mb})
    err = _wait_for_error(server, raise_it=False)
    assert isinstance(err, pp.ProtocolError) and "in-flight" in str(err), err


def _header(tensors, nbytes):
    return json.dumps({"seq": 0, "tag": "a", "step": 0, "mb": 0, "meta": {}, "nbytes": nbytes,
                       "tensors": tensors}).encode("utf-8")


def test_a_header_whose_tensor_list_does_not_match_nbytes_is_refused():
    one = [["x", "float32", [4], 0, 16]]
    pp._Layout(_header(one, 16), b"", 1 << 20)  # consistent: accepted
    with pytest.raises(pp.ProtocolError, match="offset"):
        pp._Layout(_header(one, 8), b"", 1 << 20)  # tensor runs past the payload
    with pytest.raises(pp.ProtocolError, match="payload size"):
        pp._Layout(_header(one, 32), b"", 1 << 20)  # payload longer than the tensors
    with pytest.raises(pp.ProtocolError, match="dtype and shape"):
        pp._Layout(_header([["x", "float32", [4], 0, 12]], 12), b"", 1 << 20)


def test_an_oversized_header_burns_no_sequence_number(chan):
    server, client = chan()
    names = {(f"{i:04d}" + "\u00e9" * 252): torch.empty(0) for i in range(1024)}
    with pytest.raises(ValueError, match="frame header is too large"):
        client.send("a", names, {"step": 0, "microbatch": 0})
    assert client._send_seq == 0 and client._credits["a"] == CFG.max_inflight
    client.send("a", {"x": torch.ones(2)}, {"step": 0, "microbatch": 1})
    got, _ = server.recv("a", step=0, microbatch=1, timeout=10)
    assert got["x"].sum() == 2


def test_idle_and_malformed_preauth_connections_do_not_block_the_real_peer():
    cfg = dataclasses.replace(CFG, preauth_timeout=0.5)
    key = pp.PreSharedKey(secrets.token_bytes(32))
    with pp.Listener(HOST, 0) as lst:
        squat = socket.create_connection((HOST, lst.port))  # connects first, never speaks
        junk = socket.create_connection((HOST, lst.port))
        junk.sendall(b"GET / HTTP/1.0\r\n\r\n")
        time.sleep(0.1)
        bg = _Bg(pp.connect, HOST, lst.port, key, config=cfg)
        server = lst.accept(key, config=cfg, allowed_peer=HOST, timeout=10.0)
        client = bg.result(30)
        squat.close()
        junk.close()
    try:
        client.send("a", {"x": torch.ones(3)}, {"step": 0, "microbatch": 0})
        assert server.recv("a", step=0, microbatch=0)[0]["x"].sum() == 3
    finally:
        client.close()
        server.close()


def test_the_listener_requires_an_allowed_peer_or_an_explicit_opt_out(caplog):
    key = pp.PreSharedKey(secrets.token_bytes(32))
    with pp.Listener(HOST, 0) as lst:
        with pytest.raises(ValueError, match="allowed_peer"):
            lst.accept(key, config=CFG)
        with pytest.raises(ValueError, match="not both"):
            lst.accept(key, config=CFG, allowed_peer=HOST, allow_any_peer=True)
    with pytest.raises(ValueError, match="allowed_peer"):
        pp.serve(HOST, 0, key, config=CFG)
    caplog.set_level(logging.WARNING)
    server, client = None, None
    with pp.Listener(HOST, 0) as lst:
        bg = _Bg(pp.connect, HOST, lst.port, key, config=CFG)
        server = lst.accept(key, config=CFG, allow_any_peer=True, timeout=10.0)
        client = bg.result(30)
    client.close()
    server.close()
    assert "any source address" in caplog.text


def _reset(sock):
    linger = struct.pack("HH" if sys.platform == "win32" else "ii", 1, 0)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, linger)
    except OSError:
        pass
    try:
        sock.close()
    except OSError:
        pass


def test_a_payload_cut_after_the_peer_close_raises_peer_lost(chan, monkeypatch):
    server, client = chan()
    real = pp._send_segment
    cut = []

    def close_then_cut(sock, view, *a):
        if any(sock is s for s in client._out) and not cut:
            cut.append(1)
            real(sock, view[:len(view) // 2], *a)
            client._closing = True  # as in close(): the client's own teardown stays quiet (no FIN from _fail)
            client._send_ctrl(pp._K_CLOSE, b"")  # the peer says goodbye ...
            deadline = time.monotonic() + 5
            while not server._peer_closed and time.monotonic() < deadline:
                time.sleep(0.01)
            _reset(sock)  # ... then the stream carrying the half-sent segment is reset (RST, not FIN)
            raise ConnectionResetError("simulated reset")
        return real(sock, view, *a)

    monkeypatch.setattr(pp, "_send_segment", close_then_cut)
    client.send("act", {"x": torch.ones(1 << 20)}, {"step": 0, "microbatch": 0})
    with pytest.raises(pp.PeerLost, match="middle of a frame"):
        server.recv("act", step=0, microbatch=0, timeout=5)
    assert cut and server._peer_closed


def test_close_warns_about_frames_it_drops(chan, caplog):
    server, client = chan()
    client.send("a", {"x": torch.ones(4)}, {"step": 0, "microbatch": 0})
    client.send_scalar("s", 1.0, step=0)
    deadline = time.monotonic() + 10
    while not (server._inbound.get("a") and server._scalars.get("s")) and time.monotonic() < deadline:
        time.sleep(0.02)
    caplog.set_level(logging.WARNING)
    server.close()
    assert "1 received but unconsumed frame(s) and 1 unconsumed scalar(s)" in caplog.text


_NEG_NAN = struct.unpack("<d", struct.pack("<Q", 0xFFF8000000000000))[0]


def _bits(x):
    return struct.pack("<d", x).hex()


def test_negative_nan_scalar_round_trips_bit_exact(chan):
    server, client = chan()
    client.send_scalar("s", _NEG_NAN, step=0)
    assert _bits(server.recv_scalar("s", step=0)) == "000000000000f8ff"
    bg = _Bg(client.allreduce_scalar, "r", _NEG_NAN, step=0, op="sum")
    mine = server.allreduce_scalar("r", 0.0, step=0, op="sum")
    assert _bits(mine) == _bits(bg.result(30))
    bg = _Bg(client.allreduce_scalar, "r", 1.0, step=1, op="max")
    mine = server.allreduce_scalar("r", _NEG_NAN, step=1, op="max")
    assert _bits(mine) == _bits(bg.result(30))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA/ROCm device")
def test_cuda_send_stages_the_bytes_before_it_returns(chan):
    server, client = chan()
    if torch.version.hip is None:
        assert client._tx_pinned is not None  # the async pinned path is the one under test
    x = torch.randn(32 << 20, device="cuda")  # 128 MiB
    work = torch.randn(4096, 4096, device="cuda")
    for step in range(3):
        expected = x.cpu()
        for _ in range(8):
            work = torch.tanh(work @ work)  # queued ahead of the copy, so the copy stream has to wait for it
        client.send("x", {"x": x}, {"step": step, "microbatch": 0})
        x.add_(1.0)  # an in-place update right after send() returns must not reach the wire
        got, _ = server.recv("x", step=step, microbatch=0, timeout=60)
        assert torch.equal(got["x"].view(torch.int32), expected.view(torch.int32)), step
