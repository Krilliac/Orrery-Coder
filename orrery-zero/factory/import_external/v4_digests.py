"""Rebuild ``dedup_sha1.bin`` for a v4 corpus whose original file is gone.

``fetch_multilang_corpus`` writes, for every kept row, ``sha1 = dedup_digest(raw_text).hex()`` into the row itself, where
``raw_text`` is the text BEFORE PII redaction (``dedup_digest``: whitespace runs collapsed to one space, UTF-8, SHA-1), and
appends the same 20 raw bytes to ``dedup_sha1.bin``. The split corpus (``split_ml_v4/<gen>/train/<lang>.jsonl``) keeps that
field, so the digest file is recovered exactly by reading it back: the digest of each row, in ``<lang>.jsonl`` name order.
(The original append order across languages is not recoverable and does not matter: ``build_v4_index`` sorts and de-duplicates
the digests.)

Verification: the row count must equal the digest count (the same check ``build_v4_index`` enforces). For every
``verify_every``-th row whose text carries no ``<EMAIL>`` / ``<IP_ADDRESS>`` redaction token (those digests were taken before
redaction and cannot be recomputed from the redacted text) ``dedup_digest(text)`` is compared with the stored value and the
agreement is reported (``verified`` / ``mismatched``). On the real split corpus only about half of the rows agree; the rest
carry text that changed after the digest was taken (cause not established), so the stored value is the original-time digest
and the current text is covered by the k2 index that ``build_v4_index`` derives from the text. ``strict`` makes any mismatch an
error. Read-only on the corpus; the output goes where ``out`` points.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from . import reuse
from .dedup import V4IndexError

_HEX40 = re.compile(r"[0-9a-f]{40}\Z")
_REDACTED = ("<EMAIL>", "<IP_ADDRESS>")


def rebuild_v4_digests(split_dir: Path, out: Path, *, verify_every: int = 20, strict: bool = False,
                       log=lambda m: None) -> dict[str, Any]:
    split_dir, out = Path(split_dir), Path(out)
    files = sorted(split_dir.glob("*.jsonl"))
    if not files:
        raise V4IndexError(f"no <lang>.jsonl files in {split_dir}")
    if verify_every < 1:
        raise ValueError("verify_every must be >= 1")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    stats: dict[str, Any] = {"rows": 0, "digests": 0, "verified": 0, "mismatched": 0, "skipped_redacted": 0,
                             "mismatch_examples": [], "per_language": {}}
    with open(tmp, "wb") as fh:
        for p in files:
            n = 0
            with open(p, "rb") as src:
                for line in src:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    sha = rec.get("sha1")
                    if not isinstance(sha, str) or not _HEX40.match(sha):
                        raise V4IndexError(f"{p.name} row {n}: no 40-hex 'sha1' field")
                    fh.write(bytes.fromhex(sha))
                    if stats["rows"] % verify_every == 0:
                        text = rec["text"]
                        if any(t in text for t in _REDACTED):
                            stats["skipped_redacted"] += 1
                        elif reuse.dedup_digest(text).hex() != sha:
                            if strict:
                                raise V4IndexError(f"{p.name} row {n}: stored sha1 {sha} != dedup_digest(text)")
                            stats["mismatched"] += 1
                            if len(stats["mismatch_examples"]) < 5:
                                stats["mismatch_examples"].append(f"{p.name}:{n}")
                        else:
                            stats["verified"] += 1
                    stats["rows"] += 1
                    n += 1
            stats["per_language"][p.stem] = n
            log(f"digests: {p.stem} {n} rows")
        fh.flush()
        os.fsync(fh.fileno())
    stats["digests"] = tmp.stat().st_size // 20
    if stats["digests"] != stats["rows"]:
        raise V4IndexError(f"digest count {stats['digests']} != rows {stats['rows']}")
    tmp.replace(out)
    return stats
