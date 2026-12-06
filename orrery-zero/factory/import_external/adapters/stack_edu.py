"""Stack-Edu metadata (parquet) + content fetched by blob id through an injected ``ContentFetcher``.

Layout: ``<input>/<Config>/*.parquet`` (config = the directory name, for example ``Python`` or ``Markdown``).
Stage 1 ships no network fetcher: ``SwhContentFetcher`` is an interface (SWH S3 by ``blob_id``, verify
``sha1_git == blob_id``, strict decode with ``src_encoding``, isolated worker, SWH bulk terms checked before first
use). The ``score``/``int_score`` selector columns are kept as provenance and never read by a gate.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Iterator, Optional, Protocol

import pyarrow.parquet as pq

from ..dates import StackV2MetaProvider
from ..framework import Row
from ..intake import ContentFetcher, SchemaError

REQUIRED = ("blob_id", "language", "repo_name", "path", "src_encoding", "length_bytes", "score", "int_score",
            "detected_licenses", "license_type")


class SwhContentFetcher(Protocol):
    """Interface only (see module doc). Implementations must run in an isolated worker and never execute content."""

    def fetch(self, row: Row) -> bytes: ...


class StackEduAdapter:
    name = "stack_edu"
    path_blocklist: tuple[tuple[str, str], ...] = ()

    def __init__(self, input_dir: Path, *, fetcher: Optional[ContentFetcher] = None,
                 stackv2_date: Optional[Callable[[Row], Any]] = None):
        self.dir = Path(input_dir)
        self._fetcher = fetcher
        self.v2 = StackV2MetaProvider(stackv2_date)

    def units(self) -> list[str]:
        out = []
        for p in sorted(self.dir.rglob("*.parquet")):
            out.extend(f"{p.relative_to(self.dir).as_posix()}#{i}" for i in range(pq.ParquetFile(p).num_row_groups))
        return out

    def estimated_rows(self) -> int:
        """Rows in the input (parquet footers only), used to spread the S13 sample over the whole input."""
        return sum(pq.ParquetFile(p).metadata.num_rows for p in sorted(self.dir.rglob("*.parquet")))

    def date_providers(self) -> list[Any]:
        return [self.v2]

    def fetcher(self) -> Optional[ContentFetcher]:
        return self._fetcher

    def rows(self, unit_id: str) -> Iterator[Row]:
        rel, rg = unit_id.rsplit("#", 1)
        pf = pq.ParquetFile(self.dir / rel)
        names = pf.schema_arrow.names
        missing = [c for c in REQUIRED if c not in names]
        if missing:
            raise SchemaError(f"{rel}: missing columns {missing}")
        extras = [c for c in names if c not in REQUIRED]
        config = Path(rel).parent.name or None
        tbl = pf.read_row_group(int(rg)).to_pydict()
        for i in range(len(tbl["blob_id"])):
            bid = tbl["blob_id"][i]
            lic = tbl["detected_licenses"][i]
            yield Row(
                row_id=f"{self.name}:{bid}", source=self.name, config=config, lang=tbl["language"][i],
                path=tbl["path"][i] or "", repo=tbl["repo_name"][i], text=None,
                upstream={"blob_id": bid, "sha1_git": bid, "src_encoding": tbl["src_encoding"][i] or "utf-8",
                          "selector_scores": {"score": tbl["score"][i], "int_score": tbl["int_score"][i]},
                          "extra_columns": {c: tbl[c][i] for c in extras}},
                licence_meta={"license_type": tbl["license_type"][i], "detected_licenses": list(lic) if lic else []},
                utf8_bytes_meta=int(tbl["length_bytes"][i]) if tbl["length_bytes"][i] is not None else None)
