"""Intake gates: schema marker, metadata size, fetch + verify + strict decode (pointer sources)."""
from __future__ import annotations

import hashlib
from typing import Any, Optional, Protocol

from . import reuse
from .dedup import sha1_git
from .framework import Gate, GateResult, Row, RunContext

MIN_BYTES = 64


class SchemaError(Exception):
    """A whole shard/unit does not match the adapter's schema; maps to exit code 2."""


class FetchError(Exception):
    """The content fetcher could not provide the bytes (missing upstream)."""


class ContentFetcher(Protocol):
    """Provides the raw bytes of a pointer row. Stage 1 ships no network implementation: tests inject fakes and
    real fetchers (SWH S3, GitHub raw at a commit) run later, in an isolated worker, never inside this gate."""

    def fetch(self, row: Row) -> bytes: ...


class IntakeSchemaGate(Gate):
    id = "intake_schema"

    def check(self, row: Row, ctx: RunContext) -> GateResult:
        missing = row.upstream.get("missing_fields")
        if missing:
            return self.drop("missing_field", fields=list(missing)[:5])
        if row.upstream.get("content_tampered"):
            return self.drop("content_tampered")
        return self.keep()


class MetaSizeGate(Gate):
    """Gate 6: uses ``length_bytes`` / ``size_bytes`` / ``file_size_in_byte`` before any fetch."""
    id = "meta_size"

    def check(self, row: Row, ctx: RunContext) -> GateResult:
        n = row.utf8_bytes_meta
        if n is None and row.text is not None:
            n = row.text_bytes()
        if n is None:
            return self.skip("no_size")
        if n > reuse.MAX_FILE_BYTES:
            return self.drop("too_large", bytes=n)
        if n < MIN_BYTES:
            return self.drop("too_small", bytes=n)
        return self.keep(bytes=n)


class FetchVerifyDecodeGate(Gate):
    """Gate 8. Records ``raw_k1`` on the decoded text BEFORE any mutation (metadata strip, redaction)."""
    id = "fetch_verify_decode"

    def check(self, row: Row, ctx: RunContext) -> GateResult:
        if row.text is None:
            if ctx.fetcher is None:
                return self.drop("missing_upstream", detail="no fetcher configured")
            try:
                data = ctx.fetcher.fetch(row)
            except (FetchError, OSError, KeyError) as exc:
                return self.drop("missing_upstream", error=type(exc).__name__)
            if not isinstance(data, (bytes, bytearray)) or not data:
                return self.drop("missing_upstream" if data is None else "empty")
            data = bytes(data)
            want_git = row.upstream.get("sha1_git")
            if want_git and sha1_git(data).hex() != str(want_git).lower():
                return self.drop("hash_mismatch", algo="sha1_git")
            want_sha = row.upstream.get("sha256")
            if want_sha and hashlib.sha256(data).hexdigest() != str(want_sha).lower():
                return self.drop("hash_mismatch", algo="sha256")
            enc = str(row.upstream.get("src_encoding") or "utf-8")
            try:
                text = data.decode(enc)  # strict: never errors='ignore'
            except (UnicodeDecodeError, LookupError):
                return self.drop("decode_error", encoding=enc)
            row.text = text
            row.utf8_bytes_meta = len(text.encode("utf-8", "surrogatepass"))
        if not row.text or not row.text.strip():
            return self.drop("empty")
        if row.raw_k1 is None:
            row.raw_k1 = reuse.dedup_digest(row.text)
        return self.keep()
