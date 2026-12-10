"""UltraData-Stack-v3-L2 (parquet with ``content``). ``file_meta.file_timestamp`` is the date evidence.

The ``content_id`` hash algorithm is unverified: the adapter measures, per unit, whether ``content_id`` equals
sha1(bytes) or the git blob id over a sample, and raises ``SchemaError`` when neither matches in at least half of
the sample. A row whose id does not match and that carries no StarPII placeholder is ``content_tampered``; a
mismatch with placeholders is left to the placeholder gate. Scores and category are provenance only.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Iterator, Optional

import pyarrow.parquet as pq

from ..dates import UltraDataFileTimestampProvider
from ..dedup import sha1_git
from ..framework import Row
from ..hygiene import STARPII
from ..intake import SchemaError

REQUIRED = ("uuid", "repo_name", "relative_path", "content", "category", "algo_rel_score", "quality_score", "source_meta")
LONG_FILE_CHARS = 32000  # about 8k tokens: the selector only saw the head


def _algo_matches(content: str, cid: str) -> set[str]:
    b = content.encode("utf-8", "surrogatepass")
    out = set()
    if hashlib.sha1(b).hexdigest() == cid:
        out.add("sha1")
    if sha1_git(b).hex() == cid:
        out.add("sha1_git")
    if hashlib.sha256(b).hexdigest() == cid:
        out.add("sha256")
    return out


class UltraDataStackV3L2Adapter:
    name = "ultradata_stack_v3_l2"
    path_blocklist: tuple[tuple[str, str], ...] = ()

    def __init__(self, input_dir: Path, *, name: Optional[str] = None):
        if name:  # a second source config (the Stage 2 fresh variant) reuses this adapter under its own source name
            self.name = name
        self.dir = Path(input_dir)
        self.algorithm: Optional[str] = None

    def units(self) -> list[str]:
        out = []
        for p in sorted(self.dir.rglob("*.parquet")):
            out.extend(f"{p.relative_to(self.dir).as_posix()}#{i}" for i in range(pq.ParquetFile(p).num_row_groups))
        return out

    def estimated_rows(self) -> int:
        """Rows in the input (parquet footers only), used to spread the S13 sample over the whole input."""
        return sum(pq.ParquetFile(p).metadata.num_rows for p in sorted(self.dir.rglob("*.parquet")))

    def date_providers(self) -> list[Any]:
        return [UltraDataFileTimestampProvider()]

    def fetcher(self) -> None:
        return None

    def rows(self, unit_id: str) -> Iterator[Row]:
        rel, rg = unit_id.rsplit("#", 1)
        pf = pq.ParquetFile(self.dir / rel)
        missing = [c for c in REQUIRED if c not in pf.schema_arrow.names]
        if missing:
            raise SchemaError(f"{rel}: missing columns {missing}")
        tbl = pf.read_row_group(int(rg)).to_pydict()
        n = len(tbl["uuid"])
        metas = [(tbl["source_meta"][i] or {}) for i in range(n)]
        fmeta = [(m.get("file_meta") or {}) for m in metas]
        # The algorithm is measured per unit (never carried over from an earlier unit) on the first 200 rows that carry
        # both content and content_id, wherever they sit in the unit. A unit with such rows and no known algorithm
        # is refused; a unit without any has no content_id to verify.
        self.algorithm = None
        sample = [i for i in range(n) if isinstance(tbl["content"][i], str) and fmeta[i].get("content_id")][:200]
        if sample:
            tally: dict[str, int] = {}
            for i in sample:
                for a in _algo_matches(tbl["content"][i], str(fmeta[i]["content_id"])):
                    tally[a] = tally.get(a, 0) + 1
            best = max(tally, key=tally.get) if tally else None
            if best is None or tally[best] / len(sample) < 0.5:
                raise SchemaError(f"{rel}: content_id matches neither sha1 nor git blob id on at least half of the sample")
            self.algorithm = best
        algorithm = self.algorithm
        for i in range(n):
            content = tbl["content"][i]
            fm_ = fmeta[i]
            up: dict[str, Any] = {
                "uuid": tbl["uuid"][i], "content_id": fm_.get("content_id"), "file_timestamp": fm_.get("file_timestamp"),
                "is_vendor": bool(fm_.get("is_vendor")), "repo_created_at": metas[i].get("repo_created_at"),
                "is_fork": metas[i].get("is_fork"), "commit_sha": metas[i].get("commit_id"),
                "selector_scores": {"category": tbl["category"][i], "algo_rel_score": tbl["algo_rel_score"][i],
                                    "quality_score": tbl["quality_score"][i]}}
            if not isinstance(content, str):
                up["missing_fields"] = ["content"]
            else:
                if fm_.get("content_id"):
                    if algorithm is None:  # unreachable while the sample above finds these rows: a fail-closed guard
                        raise SchemaError(f"{rel}: content_id present but the hash algorithm is unknown")
                    if algorithm not in _algo_matches(content, str(fm_["content_id"])) and not STARPII.search(content):
                        up["content_tampered"] = True
            lic = fm_.get("detected_licenses")
            row = Row(row_id=f"{self.name}:{tbl['uuid'][i]}", source=self.name, config=None, lang=None,
                      path=tbl["relative_path"][i] or "", repo=tbl["repo_name"][i],
                      text=content if isinstance(content, str) else None, upstream=up,
                      licence_meta={"license_type": fm_.get("license_type"), "detected_licenses": list(lic) if lic else []},
                      utf8_bytes_meta=len(content.encode("utf-8", "surrogatepass")) if isinstance(content, str) else None)
            if isinstance(content, str) and len(content) > LONG_FILE_CHARS:
                row.tags.add("long_file")
            yield row
