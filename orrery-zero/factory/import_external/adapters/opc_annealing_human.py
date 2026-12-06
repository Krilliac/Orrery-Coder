"""opc-annealing ``synthetic_qa`` human-written shard (OpenCoder annealing corpus). Local parquet only.

The audit found the README labels of the shards swapped, so routing is by schema: a shard with a ``type`` column,
or ``type`` values in {qa, snippet}, is a model-generated shard and raises ``SchemaError``. The shard has no repo,
licence or date column: dates need a ``MetadataJoiner`` (RefineCode meta or sha1_git -> Stack v2); without one
every row is quarantined as undated.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Iterator, Optional

import pyarrow.parquet as pq

from ..dates import MetadataJoiner
from ..framework import Row
from ..intake import SchemaError

REQUIRED = ("text", "file_name", "file_ext", "file_size_in_byte", "lang", "program_lang")


class OpcAnnealingHumanAdapter:
    name = "opc_annealing_human"
    path_blocklist: tuple[tuple[str, str], ...] = ()

    def __init__(self, input_dir: Path, *, join: Optional[Callable[[Row], Any]] = None):
        self.dir = Path(input_dir)
        self.joiner = MetadataJoiner(join)

    def units(self) -> list[str]:
        out = []
        for p in sorted(self.dir.rglob("*.parquet")):
            n = pq.ParquetFile(p).num_row_groups
            out.extend(f"{p.relative_to(self.dir).as_posix()}#{i}" for i in range(n))
        return out

    def estimated_rows(self) -> int:
        """Rows in the input (parquet footers only), used to spread the S13 sample over the whole input."""
        return sum(pq.ParquetFile(p).metadata.num_rows for p in sorted(self.dir.rglob("*.parquet")))

    def date_providers(self) -> list[Any]:
        return [self.joiner]

    def fetcher(self) -> None:
        return None

    def rows(self, unit_id: str) -> Iterator[Row]:
        rel, rg = unit_id.rsplit("#", 1)
        pf = pq.ParquetFile(self.dir / rel)
        names = set(pf.schema_arrow.names)
        if "type" in names:
            raise SchemaError(f"{rel}: has a 'type' column: a model-generated shard (algorithmic_corpus / synthetic_code_snippet), not synthetic_qa")
        missing = [c for c in REQUIRED if c not in names]
        if missing:
            raise SchemaError(f"{rel}: missing columns {missing}")
        tbl = pf.read_row_group(int(rg), columns=list(REQUIRED)).to_pydict()
        for i in range(len(tbl["text"])):
            text = tbl["text"][i]
            fname = tbl["file_name"][i] or ""
            yield Row(
                row_id=f"{self.name}:{rel}:{rg}:{i}", source=self.name, config="synthetic_qa", lang=tbl["program_lang"][i],
                path=str(fname), repo=None, text=text if isinstance(text, str) else None,
                upstream={"file_ext": tbl["file_ext"][i], "natural_lang": tbl["lang"][i],
                          **({} if isinstance(text, str) else {"missing_fields": ["text"]})},
                licence_meta={"license_type": "no_license", "detected_licenses": []},
                utf8_bytes_meta=int(tbl["file_size_in_byte"][i]) if tbl["file_size_in_byte"][i] is not None else None)
