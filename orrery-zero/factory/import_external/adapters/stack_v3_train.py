"""HuggingFaceCode/stack-v3-train (The Stack v3): one parquet row per repository with nested per-file records.

Flattened to one ``Row`` per file. Field names were taken from the dataset card (dataset_info features, checked 2026-12-10)
and live in the source JSON under ``adapter`` (``repo_field`` ``repo_path``, ``files_field`` ``files``, ``file_fields``,
``optional_file_fields``). The adapter checks the parquet schema of every unit against those names and raises ``SchemaError``
listing what is missing, so a name that does not exist fails the unit loudly instead of yielding rows with silently empty
fields. A present key whose value is null is different: the file becomes a row flagged ``missing_fields`` for the intake gate
to drop. Language labels are go-enry names; ``language_aliases`` (adapter-local, existing sources are unaffected) maps TSX to
TypeScript and JSX to JavaScript, which the shared label mapping does not know. Row groups are read in small batches
(``batch_size`` repos) because a row group holds thousands of repositories with their full text.

Date evidence is the per-file timestamp (``upstream['file_timestamp']`` read by ``StackV3FileTimestampProvider``); the
source's ``window`` date policy decides. ``stats`` counts files, files with a parseable timestamp and files stamped at or
after ``report_dated_from`` (default 2024-01-01) so the share of recent files is measurable on the real data.
``prefilter_languages`` (default false: the language gate then counts every outside-scope file in the run report) skips
files outside the source's languages early and counts them in ``stats``.

Ownership: the adapter owns ``stats`` and is used from the single thread that drives the run.
"""
from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional

import pyarrow as pa
import pyarrow.parquet as pq

from ..dates import StackV3FileTimestampProvider, parse_timestamp
from ..framework import Row
from ..intake import SchemaError
from ..langscope import canonical_from_label, canonical_from_path

# Names from the dataset card; dotted names descend into nested structs.
DEFAULT_CONFIG: dict[str, Any] = {
    "repo_field": "repo_path",
    "files_field": "files",
    "file_fields": {
        "path": "file_path",
        "content": "content",
        "language": "language",
        "license_type": "license_type",
        "detected_licenses": "detected_licenses",
        "file_timestamp": "file_timestamp",
    },
    "optional_file_fields": {"content_id": "content_id", "is_vendor": "is_vendor"},
    "prefilter_languages": False,
    "report_dated_from": "2024-01-01",
    "language_aliases": {"TSX": "TypeScript", "JSX": "JavaScript"},
    "batch_size": 32,
}


def _merged(cfg: Mapping[str, Any]) -> dict[str, Any]:
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULT_CONFIG.items()}
    for k, v in cfg.items():
        if k.startswith("_"):  # documentation keys in the source JSON
            continue
        if k not in DEFAULT_CONFIG:
            raise SchemaError(f"stack_v3_train: unknown adapter option {k!r}")
        if isinstance(DEFAULT_CONFIG[k], dict):
            if not isinstance(v, Mapping):
                raise SchemaError(f"stack_v3_train: adapter option {k!r} must be an object")
            out[k] = {**out[k], **v}
        else:
            out[k] = v
    return out


def _dig(obj: Any, dotted: str) -> tuple[bool, Any]:
    """-> (key path present, value). A None intermediate counts as present-but-null."""
    cur = obj
    for part in dotted.split("."):
        if cur is None:
            return True, None
        if not isinstance(cur, Mapping) or part not in cur:
            return False, None
        cur = cur[part]
    return True, cur


def _struct_has(t: pa.DataType, dotted: str) -> bool:
    for part in dotted.split("."):
        if not pa.types.is_struct(t):
            return False
        idx = t.get_field_index(part)
        if idx < 0:
            return False
        t = t.field(idx).type
    return True


def check_schema(names_schema: pa.Schema, cfg: Mapping[str, Any], where: str) -> list[str]:
    """Names of the optional file fields absent from the schema. Raises ``SchemaError`` when a required name is missing."""
    problems: list[str] = []
    for key in ("repo_field", "files_field"):
        if names_schema.get_field_index(cfg[key]) < 0:
            problems.append(f"column {cfg[key]!r} ({key})")
    file_type: Optional[pa.DataType] = None
    if names_schema.get_field_index(cfg["files_field"]) >= 0:
        t = names_schema.field(cfg["files_field"]).type
        if pa.types.is_list(t) or pa.types.is_large_list(t) or pa.types.is_fixed_size_list(t):
            file_type = t.value_type
        if file_type is None or not pa.types.is_struct(file_type):
            problems.append(f"column {cfg['files_field']!r} is not a list of structs (got {t})")
            file_type = None
    absent_optional: list[str] = []
    if file_type is not None:
        for key, dotted in cfg["file_fields"].items():
            if not _struct_has(file_type, dotted):
                problems.append(f"file field {dotted!r} ({key})")
        for key, dotted in cfg["optional_file_fields"].items():
            if not _struct_has(file_type, dotted):
                absent_optional.append(key)
    if problems:
        raise SchemaError(f"{where}: stack_v3_train schema mismatch, missing {problems}; present columns "
                          f"{names_schema.names}. Set the real names under 'adapter' in the source JSON.")
    return absent_optional


class StackV3TrainAdapter:
    name = "stack_v3_train"
    path_blocklist: tuple[tuple[str, str], ...] = ()

    def __init__(self, input_dir: Path, *, name: Optional[str] = None, config: Optional[Mapping[str, Any]] = None,
                 languages: Optional[frozenset[str]] = None):
        self.dir = Path(input_dir)
        if name:
            self.name = name
        self.cfg = _merged(config or {})
        self.languages = languages
        try:
            self._dated_from = datetime.combine(date.fromisoformat(str(self.cfg["report_dated_from"])), datetime.min.time(),
                                                tzinfo=timezone.utc)
        except ValueError as exc:
            raise SchemaError(f"stack_v3_train: report_dated_from: {exc}") from None
        self.stats: dict[str, int] = {"repos": 0, "files": 0, "files_dated": 0, "files_timestamp_unparseable": 0,
                                      "files_dated_from": 0, "files_skipped_language": 0, "files_missing_content": 0}
        self.absent_optional: list[str] = []

    def units(self) -> list[str]:
        out = []
        for p in sorted(self.dir.rglob("*.parquet")):
            out.extend(f"{p.relative_to(self.dir).as_posix()}#{i}" for i in range(pq.ParquetFile(p).num_row_groups))
        return out

    def estimated_rows(self) -> int:
        """Repository rows, not files: only a coarse basis for the S13 sample rate."""
        return sum(pq.ParquetFile(p).metadata.num_rows for p in sorted(self.dir.rglob("*.parquet")))

    def date_providers(self) -> list[Any]:
        return [StackV3FileTimestampProvider()]

    def fetcher(self) -> None:
        return None

    def _repos(self, batches: Iterator[Any]) -> Iterator[tuple[Any, Any]]:
        for batch in batches:
            d = batch.to_pydict()
            yield from zip(d[self.cfg["repo_field"]], d[self.cfg["files_field"]])

    def rows(self, unit_id: str) -> Iterator[Row]:
        rel, rg = unit_id.rsplit("#", 1)
        pf = pq.ParquetFile(self.dir / rel)
        self.absent_optional = check_schema(pf.schema_arrow, self.cfg, rel)
        cfg = self.cfg
        ff, of = cfg["file_fields"], cfg["optional_file_fields"]
        aliases = cfg["language_aliases"]
        batches = pf.iter_batches(batch_size=int(cfg["batch_size"]), row_groups=[int(rg)],
                                  columns=[cfg["repo_field"], cfg["files_field"]])
        for i, (repo, files) in enumerate(self._repos(batches)):
            self.stats["repos"] += 1
            for j, f in enumerate(files or []):
                got = {k: _dig(f, d) for k, d in ff.items()}
                absent = [k for k, (present, _v) in got.items() if not present]
                if absent:  # a key missing from a record the schema promised: never skip it silently
                    raise SchemaError(f"{rel}: repo {repo!r} file {j}: record lacks {absent}")
                v = {k: val for k, (_p, val) in got.items()}
                path = v["path"] or ""
                label = v["language"]
                if isinstance(label, str) and label in aliases:
                    label = aliases[label]
                if self.cfg["prefilter_languages"] and self.languages is not None:
                    lang = canonical_from_label(label) or (canonical_from_path(path) if not label else None)
                    if lang is None or lang not in self.languages:
                        self.stats["files_skipped_language"] += 1
                        continue
                self.stats["files"] += 1
                ts_raw = v["file_timestamp"]
                if ts_raw is not None:
                    ts = parse_timestamp(ts_raw)
                    if ts is None:
                        self.stats["files_timestamp_unparseable"] += 1
                    else:
                        self.stats["files_dated"] += 1
                        if ts >= self._dated_from:
                            self.stats["files_dated_from"] += 1
                content = v["content"]
                up: dict[str, Any] = {"file_timestamp": ts_raw, "repo_file_index": [int(rg), i, j]}
                for k in of:
                    if k in self.absent_optional:
                        continue
                    _p, val = _dig(f, of[k])
                    up[k] = val
                if not isinstance(content, str):
                    up["missing_fields"] = ["content"]
                    self.stats["files_missing_content"] += 1
                lic = v["detected_licenses"]
                if isinstance(lic, str):
                    lic = [lic]
                row = Row(row_id=f"{self.name}:{rel}#{rg}:{i}:{j}", source=self.name, config=None,
                          lang=label if isinstance(label, str) and label.strip() else None, path=path,
                          repo=repo if isinstance(repo, str) else None, text=content if isinstance(content, str) else None,
                          upstream=up,
                          licence_meta={"license_type": v["license_type"], "detected_licenses": list(lic) if lic else []},
                          utf8_bytes_meta=len(content.encode("utf-8", "surrogatepass")) if isinstance(content, str) else None)
                yield row
