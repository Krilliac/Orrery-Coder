"""Shared helper for the loopback viewers: drain a small request body before answering without using it.

Closing a socket that still holds unread received data makes Windows send an RST, so the client sees
WSAECONNABORTED (10053) / WSAECONNRESET (10054) instead of the response.
"""
from __future__ import annotations

DRAIN_MAX_BODY = 65536  # most request-body bytes read and discarded before a rejection response
DRAIN_TIMEOUT_S = 3.0  # wall-clock bound on one drain read, so an under-sending client cannot pin a thread


def drain_request_body(handler) -> None:
    """Read and discard the request body of a BaseHTTPRequestHandler, bounded in size and time.

    Declared lengths over DRAIN_MAX_BODY (or invalid ones) are not read: the connection is just closed after the
    response. The socket timeout is set only around the read and restored afterwards.
    """
    try:
        length = int(handler.headers.get("Content-Length") or 0)
    except ValueError:
        handler.close_connection = True
        return
    if length <= 0:
        return
    if length > DRAIN_MAX_BODY:
        handler.close_connection = True
        return
    conn = handler.connection
    prev = conn.gettimeout()
    try:
        conn.settimeout(DRAIN_TIMEOUT_S)
        handler.rfile.read(length)
    except OSError:  # includes TimeoutError
        handler.close_connection = True
    finally:
        try:
            conn.settimeout(prev)
        except OSError:
            handler.close_connection = True
