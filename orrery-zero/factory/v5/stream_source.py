"""Source-agnostic streaming adapter for corpus v5 (lane V5-A).

Pulls ONE pinned revision of a Hugging Face dataset one file at a time, yields normalized documents and deletes
each downloaded file once its documents are consumed.  Raw data therefore never accumulates on disk: at most one
source file (plus the partial download) exists in the scratch dir at any moment.

Supported file formats (chosen by file suffix): ``.parquet`` (streamed row group by row group, never loaded whole)
and ``.jsonl`` / ``.jsonl.gz`` / ``.json.gz`` (one JSON object per line, the Common Pile "dolma" layout; streamed
line by line with a per-line size cap).

Delivery contract (read before consuming)
-----------------------------------------
The unit of commitment is the FILE.  A file is recorded as complete in the state file only when

  1. every one of its documents has been yielded, and
  2. the consumer asked for the next item (so it finished handling the last document), and
  3. the optional ``on_file_end`` callback returned without raising.

Consequences:
  * Files recorded as complete are never fetched or emitted again (no duplicates across restarts at file level).
  * If the process dies mid-file, that file is re-downloaded and re-read from its first row on restart, so its
    documents are emitted AGAIN: delivery is AT-LEAST-ONCE at document level and EXACTLY-ONCE at file level.
  * Re-emitted documents carry the same ``doc_id`` (deterministic: ``<source>/<id>`` when ``id_field`` is set,
    else ``<source>/<file>#<row>``) and the same ``upstream_file``, so a consumer that writes one staging output
    per ``upstream_file`` and publishes it atomically inside ``on_file_end`` gets exactly-once output; a consumer
    that appends blindly must de-duplicate by ``doc_id``.
  * ``max_docs`` (spec cap over all runs, or the per-call argument) can stop inside a file.  The file is then NOT
    marked complete; the state records ``partial[file] = {next_row, docs}`` and the next run re-downloads the file
    and resumes at ``next_row`` (rows before it are skipped without being emitted).  Capped runs therefore make
    progress; the cost is one re-download per capped run.
  * Fail closed: a file whose rows parse but never contain ``text_field`` (or, with ``licence_field``, never
    contain the full dotted path, leaf included) raises ``SchemaError`` and is NOT committed, so a wrong registry
    field name cannot silently turn a source into zero documents.  A file whose documents ALL have an unknown
    licence (``licence_field`` set) is not recorded as completed either: it is recorded under ``quarantined`` in
    the state (see ``quarantined_files``) and ``on_file_end`` is not called, so a rerun after a policy fix reads it
    again.  Silent drops are counted in ``stats``: skipped_rows (blank or non-string text), oversize_lines,
    bad_lines (undecodable JSON or non-object rows), nested_lines (JSON nested deeper than the parser allows: the
    row is rejected, never a RecursionError), unknown_licence, quarantined_files, quarantined_docs (documents of
    quarantined files, already yielded), quarantined_skipped (quarantined files not re-read, see below).
  * QUARANTINE IS BOOKKEEPING, NOT A FILTER.  The documents of an all-unknown file are yielded BEFORE the file is
    judged (the judgement needs the whole file), so a consumer has already seen them.  They reach shards only if the
    licence gate lets ``unknown`` through, which ``licence_v5`` refuses (unknown -> quarantine).  A consumer must keep
    gating by each document's ``licence`` and must not rely on the quarantine to withhold documents.  The state
    records ``docs``, ``unknown`` and the ``policy`` fingerprint per quarantined file.  A rerun re-reads a quarantined
    file unless the caller passes ``policy_fingerprint`` and it equals the recorded one (a policy fix changes the
    fingerprint; without one the file is always re-read), which caps repeated re-downloads of a file that cannot
    change outcome.
  * Model-generated datasets are refused (``SourceDeniedError``): see ``config/model_generated_denylist.json`` and
    ``check_denylist``.  The check runs when a spec is parsed and again before any listing or fetch.

Downloaded data is untrusted: it is only parsed as parquet / JSON, never executed.  All HF-specific plumbing
(redirect-safe download, retries, gated detection, free-space check, directory lock) is reused by import from
``fetch_multilang_corpus`` and not modified.
"""
from __future__ import annotations

import fnmatch
import gzip
import hashlib
import json
import re
import shutil
import sys
import unicodedata
import warnings
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Optional

_FACTORY = Path(__file__).resolve().parent.parent
if str(_FACTORY) not in sys.path:
    sys.path.insert(0, str(_FACTORY))

import fetch_multilang_corpus as _fm  # noqa: E402
from corpus_paths import checked_path  # noqa: E402
from v5.sft_reserve import ShioDisjointError, admit_shio_source_plan, check_shio_spec  # noqa: E402

GatedError = _fm.GatedError
DiskLowError = _fm.DiskLowError
LockError = _fm.LockError
OutDirLock = _fm.OutDirLock
check_free_space = _fm.check_free_space

SCHEMA = "orrery-v5-source-v1"
STATE_SCHEMA = "orrery-v5-stream-state-v1"
DEFAULT_MIN_FREE_BYTES = 20 * 1024 ** 3
DEFAULT_MAX_DOWNLOAD_BYTES = 8 * 1024 ** 3
MAX_LINE_CHARS = 64 * 1024 * 1024
BATCH_ROWS = 256

FAMILIES = ("code", "web_rule", "open_licensed", "qa", "wiki", "books_pd", "textbooks", "papers", "llm_filtered")
PROVENANCES = ("human", "llm_filtered", "mixed")
UNKNOWN_LICENCE = "unknown"

_HEX40 = re.compile(r"[0-9a-f]{40}\Z")
_NAME = re.compile(r"[a-z0-9][a-z0-9_.\-]{0,63}\Z")


class SpecError(ValueError):
    """The source spec is malformed or unsafe."""


class SchemaError(ValueError):
    """A downloaded file lacks a column / key the spec needs."""


class StateMismatchError(RuntimeError):
    """The state file belongs to a different dataset or revision."""


class SourceDisabledError(RuntimeError):
    """The registry entry is switched off (see ``disabled_reason``)."""


class SourceDeniedError(SpecError):
    """The source's id or path matches the model-generated dataset denylist."""


@dataclass(frozen=True)
class SourceSpec:
    name: str
    dataset_id: str
    revision: str
    file_globs: tuple[str, ...]
    text_field: str
    family: str
    provenance: str
    licence: Optional[str] = None
    licence_field: Optional[str] = None
    licence_url: Optional[str] = None
    attribution_text: str = ""
    id_field: Optional[str] = None
    url_field: Optional[str] = None
    exclude_globs: tuple[str, ...] = ()
    max_files: Optional[int] = None
    max_docs: Optional[int] = None
    max_download_bytes: int = DEFAULT_MAX_DOWNLOAD_BYTES
    gated: bool = False
    enabled: bool = True
    disabled_reason: str = ""
    unverified_fields: tuple[str, ...] = ()
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA, "name": self.name, "dataset_id": self.dataset_id, "revision": self.revision,
            "file_globs": list(self.file_globs), "exclude_globs": list(self.exclude_globs),
            "text_field": self.text_field, "id_field": self.id_field, "url_field": self.url_field,
            "licence": self.licence, "licence_field": self.licence_field,
            "licence_url": self.licence_url, "attribution_text": self.attribution_text,
            "family": self.family, "provenance": self.provenance,
            "max_files": self.max_files, "max_docs": self.max_docs,
            "max_download_bytes": self.max_download_bytes, "gated": self.gated, "enabled": self.enabled,
            "disabled_reason": self.disabled_reason, "unverified_fields": list(self.unverified_fields),
            "notes": self.notes,
        }


# --------------------------------------------------------------------------- model-generated denylist

DENYLIST_PATH = Path(__file__).resolve().parent / "config" / "model_generated_denylist.json"
_DENY_FOLD = re.compile(r"[^a-z0-9]+")  # applied after NFKC, so fullwidth and compatibility forms fold too


def _fold(value: str) -> str:
    """Lower case, letters and digits only: ``Open-Code-Instruct``, ``open_code_instruct`` and ``OpenCodeInstruct`` fold
    to the same string, so a separator or camel-case spelling cannot slip past a pattern."""
    return _DENY_FOLD.sub("", unicodedata.normalize("NFKC", value).lower())


@lru_cache(maxsize=1)
def _denylist() -> tuple[tuple[str, str], ...]:
    """(folded pattern, reason).  A missing or malformed file raises: no denylist means no ingest."""
    cfg = json.loads(DENYLIST_PATH.read_text(encoding="utf-8"))
    entries = cfg.get("entries")
    if not isinstance(entries, list) or not entries:
        raise SpecError(f"{DENYLIST_PATH.name} has no entries")
    out = []
    for e in entries:
        if not isinstance(e, dict) or not isinstance(e.get("pattern"), str) or not e["pattern"] \
                or not isinstance(e.get("reason"), str) or not e["reason"]:
            raise SpecError(f"{DENYLIST_PATH.name}: every entry needs a non-empty pattern and reason")
        out.append((_fold(e["pattern"]), e["reason"]))
    return tuple(out)


def check_denylist(spec: "SourceSpec") -> None:
    """Refuse a source whose name, dataset_id or any file glob matches a model-generated dataset pattern."""
    fields = [("name", spec.name), ("dataset_id", spec.dataset_id), *(("file_glob", g) for g in spec.file_globs)]
    for what, value in fields:
        folded = _fold(value)
        for pattern, reason in _denylist():
            if pattern in folded:
                raise SourceDeniedError(f"{spec.name}: {what} {value!r} matches the model-generated dataset denylist "
                                        f"({pattern!r}: {reason})")


def _str_list(raw: Mapping[str, Any], key: str, required: bool) -> tuple[str, ...]:
    v = raw.get(key, [] if not required else None)
    if (not isinstance(v, list) or any(not isinstance(x, str) or not x for x in v)
            or (required and not v)):
        raise SpecError(f"{key} must be a {'non-empty ' if required else ''}list of non-empty strings")
    return tuple(v)


def _opt_pos_int(raw: Mapping[str, Any], key: str) -> Optional[int]:
    v = raw.get(key)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, int) or v < 1:
        raise SpecError(f"{key} must be a positive integer or null")
    return v


def parse_spec(raw: Mapping[str, Any], *, revision: Optional[str] = None) -> SourceSpec:
    """Validate a registry mapping.  ``revision`` overrides the file's value (CLI --revision)."""
    if raw.get("schema", SCHEMA) != SCHEMA:
        raise SpecError(f"unsupported schema {raw.get('schema')!r}")
    name = raw.get("name")
    if not isinstance(name, str) or _NAME.match(name) is None:
        raise SpecError("name must match [a-z0-9][a-z0-9_.-]{0,63}")
    dataset_id = raw.get("dataset_id")
    if not isinstance(dataset_id, str) or re.fullmatch(r"[A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+", dataset_id) is None:
        raise SpecError("dataset_id must look like org/name")
    rev = revision if revision is not None else raw.get("revision")
    if not isinstance(rev, str) or _HEX40.match(rev) is None:
        raise SpecError("revision must be a 40-character lowercase hex commit SHA")
    family, provenance = raw.get("family"), raw.get("provenance")
    if family not in FAMILIES:
        raise SpecError(f"family must be one of {FAMILIES}")
    if provenance not in PROVENANCES:
        raise SpecError(f"provenance must be one of {PROVENANCES}")
    text_field = raw.get("text_field")
    if not isinstance(text_field, str) or not text_field:
        raise SpecError("text_field is required")
    licence, licence_field = raw.get("licence"), raw.get("licence_field")
    if (licence is None) == (licence_field is None):
        raise SpecError("exactly one of licence (fixed) or licence_field (per row) is required")
    for key, val in (("licence", licence), ("licence_field", licence_field),
                     ("id_field", raw.get("id_field")), ("url_field", raw.get("url_field"))):
        if val is not None and (not isinstance(val, str) or not val):
            raise SpecError(f"{key} must be a non-empty string or null")
    licence_url, attribution = raw.get("licence_url"), raw.get("attribution_text") or ""
    if licence_url is not None and (not isinstance(licence_url, str) or not licence_url.startswith(("http://", "https://"))):
        raise SpecError("licence_url must be an http(s) URL or null")
    if not isinstance(attribution, str):
        raise SpecError("attribution_text must be a string")
    if licence is not None and (licence_url is None or not attribution.strip()):
        raise SpecError("a fixed licence requires licence_url and attribution_text")
    mdb = raw.get("max_download_bytes", DEFAULT_MAX_DOWNLOAD_BYTES)
    if isinstance(mdb, bool) or not isinstance(mdb, int) or mdb < 1:
        raise SpecError("max_download_bytes must be a positive integer")
    spec = SourceSpec(
        name=name, dataset_id=dataset_id, revision=rev,
        file_globs=_str_list(raw, "file_globs", True), exclude_globs=_str_list(raw, "exclude_globs", False),
        text_field=text_field, family=family, provenance=provenance,
        licence=licence, licence_field=licence_field, licence_url=licence_url, attribution_text=attribution,
        id_field=raw.get("id_field"), url_field=raw.get("url_field"),
        max_files=_opt_pos_int(raw, "max_files"), max_docs=_opt_pos_int(raw, "max_docs"),
        max_download_bytes=mdb, gated=bool(raw.get("gated", False)), enabled=bool(raw.get("enabled", True)),
        disabled_reason=str(raw.get("disabled_reason") or ""),
        unverified_fields=tuple(str(x) for x in raw.get("unverified_fields", [])),
        notes=str(raw.get("notes") or ""),
    )
    check_denylist(spec)
    _check_shio(spec)
    return spec


def load_spec(path: Path | str, *, revision: Optional[str] = None) -> SourceSpec:
    return parse_spec(json.loads(Path(path).read_text(encoding="utf-8")), revision=revision)


def default_sources_dir() -> Path:
    return Path(__file__).resolve().parent / "sources"


def load_registry(directory: Optional[Path] = None) -> dict[str, SourceSpec]:
    directory = Path(directory) if directory is not None else default_sources_dir()
    out: dict[str, SourceSpec] = {}
    for p in sorted(directory.glob("*.json")):
        spec = load_spec(p)
        if spec.name in out:
            raise SpecError(f"duplicate source name {spec.name}")
        out[spec.name] = spec
    return out


# --------------------------------------------------------------------------- file listing

@dataclass(frozen=True)
class Listing:
    files: tuple[str, ...]
    gated: bool = False


def hub_lister(spec: SourceSpec) -> Listing:
    """Metadata only: dataset flags and file names at the pinned revision (no data download)."""
    from huggingface_hub import HfApi
    api = HfApi()
    info = api.dataset_info(spec.dataset_id, revision=spec.revision)
    files = api.list_repo_files(spec.dataset_id, repo_type="dataset", revision=spec.revision)
    return Listing(tuple(files), bool(info.gated))


def select_files(spec: SourceSpec, all_files: list[str] | tuple[str, ...]) -> list[str]:
    """Allowlist by glob, minus excludes, sorted, capped by ``max_files``.  Deterministic."""
    chosen = sorted(f for f in set(all_files)
                    if any(fnmatch.fnmatchcase(f, g) for g in spec.file_globs)
                    and not any(fnmatch.fnmatchcase(f, g) for g in spec.exclude_globs))
    if spec.max_files is not None:
        chosen = chosen[:spec.max_files]
    return chosen


def _check_shio(spec: SourceSpec, planned_files: list[str] | tuple[str, ...] = ()) -> dict[str, Any]:
    try:
        check_shio_spec(spec, planned_files=planned_files)
    except ShioDisjointError as exc:
        raise SpecError(str(exc)) from exc
    admission = admit_shio_source_plan(spec, planned_files=planned_files)
    if not admission["admitted"]:
        raise SpecError(admission.get("reason") or "ShIO source plan rejected")
    return admission


def plan_files(spec: SourceSpec, lister: Callable[[SourceSpec], Listing] = hub_lister) -> list[str]:
    _require_enabled(spec)
    listing = lister(spec)
    if spec.gated or listing.gated:
        raise GatedError(f"{spec.dataset_id} is gated; gated datasets are refused")
    chosen = select_files(spec, listing.files)
    _check_shio(spec, planned_files=chosen)
    return chosen


def _require_enabled(spec: SourceSpec) -> None:
    check_denylist(spec)  # a SourceSpec built without parse_spec is still refused before any listing or fetch
    _check_shio(spec)
    if not spec.enabled:
        raise SourceDisabledError(f"{spec.name} is disabled: {spec.disabled_reason or 'no reason recorded'}")


# --------------------------------------------------------------------------- state

def _load_state(path: Path, spec: SourceSpec) -> dict[str, Any]:
    if not path.exists():
        return {"schema": STATE_SCHEMA, "name": spec.name, "dataset_id": spec.dataset_id,
                "revision": spec.revision, "completed": {}, "partial": {}, "quarantined": {}}
    st = json.loads(path.read_text(encoding="utf-8"))
    if (st.get("schema") != STATE_SCHEMA or st.get("dataset_id") != spec.dataset_id
            or st.get("revision") != spec.revision or st.get("name") != spec.name):
        raise StateMismatchError(f"{path} was written for another dataset/revision; use a fresh state file")
    if not isinstance(st.get("completed"), dict):
        raise StateMismatchError(f"{path} is malformed")
    if not isinstance(st.setdefault("partial", {}), dict) or not isinstance(st.setdefault("quarantined", {}), dict):
        raise StateMismatchError(f"{path} is malformed")
    return st


def quarantined_files(state_path: Path) -> dict[str, dict[str, Any]]:
    """Files read but NOT committed because every document had an unknown licence (read-only helper)."""
    p = Path(state_path)
    return dict(json.loads(p.read_text(encoding="utf-8")).get("quarantined", {})) if p.exists() else {}


def completed_files(state_path: Path) -> dict[str, int]:
    """Files recorded as fully consumed, with their emitted document counts (read-only helper)."""
    p = Path(state_path)
    return dict(json.loads(p.read_text(encoding="utf-8"))["completed"]) if p.exists() else {}


def partial_files(state_path: Path) -> dict[str, dict[str, int]]:
    """Files stopped by a doc cap, with ``next_row`` and ``docs`` already emitted (read-only helper)."""
    p = Path(state_path)
    return dict(json.loads(p.read_text(encoding="utf-8")).get("partial", {})) if p.exists() else {}


# --------------------------------------------------------------------------- readers

def _path_get(obj: Any, dotted: str) -> Any:
    cur = obj
    for seg in dotted.split("."):
        if isinstance(cur, str):  # struct stored as a JSON string
            try:
                cur = json.loads(cur)
            except (ValueError, RecursionError):  # undecodable, or nested deeper than the parser allows
                return None
        if not isinstance(cur, Mapping):
            return None
        cur = cur.get(seg)
    return cur


def _needed_roots(spec: SourceSpec) -> list[str]:
    fields = [spec.text_field, spec.id_field, spec.url_field, spec.licence_field]
    return list(dict.fromkeys(f.split(".")[0] for f in fields if f))


def _iter_parquet(path: Path, spec: SourceSpec, counters: dict[str, int]) -> Iterator[dict[str, Any]]:
    import pyarrow.parquet as pq
    roots = _needed_roots(spec)
    with pq.ParquetFile(str(path)) as pf:
        names = set(pf.schema_arrow.names)
        missing = [r for r in roots if r not in names]
        if missing:
            raise SchemaError(f"{path.name}: missing columns {missing}; has {sorted(names)}")
        for rg in range(pf.num_row_groups):
            for batch in pf.iter_batches(batch_size=BATCH_ROWS, row_groups=[rg], columns=roots):
                yield from batch.to_pylist()


def _iter_jsonl(path: Path, spec: SourceSpec, counters: dict[str, int]) -> Iterator[dict[str, Any]]:
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(str(path), "rt", encoding="utf-8", errors="replace", newline="\n") as fh:
        while True:
            line = fh.readline(MAX_LINE_CHARS)
            if not line:
                return
            if len(line) >= MAX_LINE_CHARS and not line.endswith("\n"):
                while True:  # oversize row: drop the rest of the line
                    rest = fh.readline(MAX_LINE_CHARS)
                    if not rest or rest.endswith("\n"):
                        break
                counters["oversize_lines"] += 1
                continue
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except RecursionError:  # JSON nested deeper than the interpreter allows: reject the row, keep the file
                counters["nested_lines"] += 1
                continue
            except ValueError:
                counters["bad_lines"] += 1
                continue
            if isinstance(row, dict):
                yield row
            else:
                counters["bad_lines"] += 1


def _reader_for(path: Path) -> Callable[[Path, SourceSpec, dict[str, int]], Iterator[dict[str, Any]]]:
    n = path.name.lower()
    if n.endswith(".parquet"):
        return _iter_parquet
    if n.endswith((".jsonl", ".jsonl.gz", ".json.gz")):
        return _iter_jsonl
    raise SpecError(f"unsupported file type: {path.name}")


def _normalize(spec: SourceSpec, row: Mapping[str, Any], filename: str, index: int) -> Optional[dict[str, Any]]:
    text = _path_get(row, spec.text_field)
    if not isinstance(text, str) or not text.strip():
        return None
    ident = _path_get(row, spec.id_field) if spec.id_field else None
    doc_id = f"{spec.name}/{ident}" if ident not in (None, "") else f"{spec.name}/{filename}#{index}"
    if spec.licence is not None:
        licence = spec.licence
    else:
        lv = _path_get(row, spec.licence_field)  # type: ignore[arg-type]
        licence = lv.strip() if isinstance(lv, str) and lv.strip() else UNKNOWN_LICENCE
    url = _path_get(row, spec.url_field) if spec.url_field else None
    return {"doc_id": doc_id, "text": text, "source_id": spec.name, "licence": licence,
            "url": url if isinstance(url, str) and url else None, "family": spec.family,
            "provenance": spec.provenance, "upstream_file": filename}


@lru_cache(maxsize=1)
def _licence_policy_sha() -> str:
    from v5.licence_v5 import LicencePolicyV5
    return LicencePolicyV5.load().sha256()


def effective_policy_fingerprint(spec: SourceSpec, caller: Optional[str]) -> Optional[str]:
    """The key stored with a quarantined file: the caller's ``policy_fingerprint`` folded with everything that can change
    how a file's licences are read or judged: the spec's ``licence`` / ``licence_field`` and the ``licence_v5`` policy
    digest.  Fixing the spec or the policy therefore always re-reads the file.  None (no caller fingerprint) stays None:
    the file is always re-read."""
    if caller is None:
        return None
    blob = json.dumps({"caller": caller, "licence": spec.licence, "licence_field": spec.licence_field,
                       "licence_url": spec.licence_url, "text_field": spec.text_field,
                       "licence_policy_v5": _licence_policy_sha()}, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- fetch

Fetcher = Callable[[SourceSpec, str, Path], Path]


def make_default_fetcher(spec: SourceSpec, scratch_dir: Path, min_free_bytes: int) -> Fetcher:
    """Wrap fetch_multilang_corpus.make_hf_fetcher (pinned SHA, redirect-safe, retries, free-space check)."""
    class _Shim:  # duck-typed Adapter: only repo_id / revision are read by make_hf_fetcher
        repo_id = spec.dataset_id
        revision = spec.revision
    inner = _fm.make_hf_fetcher(_Shim(), scratch_dir, scratch_dir, min_free_bytes, spec.max_download_bytes)  # type: ignore[arg-type]

    def fetch(_spec: SourceSpec, filename: str, dest_dir: Path) -> Path:
        try:
            return inner((spec.name, filename, None))
        except _fm.GatedError:
            raise GatedError(f"{spec.dataset_id} requires accepting dataset terms (gated); "
                             "v5 refuses gated sources") from None
    return fetch


def _remove(path: Path) -> None:
    for p in (path, path.with_name(path.name + ".partial")):
        try:
            if p.exists():
                _fm._retry_fs(checked_path(p).unlink)
        except FileNotFoundError:
            pass


_MISSING = object()


def _path_present(obj: Any, dotted: str) -> bool:
    """True when every segment of ``dotted`` exists (the leaf may hold null).  Same walk as ``_path_get``."""
    cur = obj
    for seg in dotted.split("."):
        if isinstance(cur, str):
            try:
                cur = json.loads(cur)
            except (ValueError, RecursionError):
                return False
        if not isinstance(cur, Mapping):
            return False
        cur = cur.get(seg, _MISSING)
        if cur is _MISSING:
            return False
    return True


def _check_schema(spec: SourceSpec, filename: str, seen: dict[str, int], counters: dict[str, int]) -> None:
    """Fail closed when a file's rows never carry the configured fields (wrong registry field name)."""
    if seen["rows"] == 0:
        if counters["bad_lines"] or counters["oversize_lines"] or counters["nested_lines"]:
            raise SchemaError(f"{filename}: no readable JSON object rows (bad_lines={counters['bad_lines']}, "
                              f"oversize_lines={counters['oversize_lines']}, nested_lines={counters['nested_lines']})")
        return
    if seen["text_key"] == 0:
        raise SchemaError(f"{filename}: none of {seen['rows']} rows has text_field {spec.text_field!r}")
    if spec.licence_field is not None and seen["licence_leaf"] == 0:
        raise SchemaError(f"{filename}: none of {seen['rows']} rows has the full licence_field path "
                          f"{spec.licence_field!r}")


def iter_documents(spec: SourceSpec, scratch_dir: Path, state_path: Path, *,
                   fetcher: Optional[Fetcher] = None,
                   lister: Callable[[SourceSpec], Listing] = hub_lister,
                   min_free_bytes: int = DEFAULT_MIN_FREE_BYTES,
                   max_docs: Optional[int] = None,
                   policy_fingerprint: Optional[str] = None,
                   on_file_end: Optional[Callable[[str, int], None]] = None,
                   stats: Optional[dict[str, Any]] = None) -> Iterator[dict[str, Any]]:
    """Yield normalized documents file by file (see the module docstring for the delivery contract).

    ``fetcher(spec, filename, scratch_dir) -> Path`` must return a local file; it is deleted by this function
    after use (even on error / early close).  ``max_docs`` limits THIS call; ``spec.max_docs`` limits the total
    across runs; a cap inside a file records a resume offset (``partial`` in the state).  ``policy_fingerprint``
    (optional string, for example the licence policy digest) lets a rerun skip files already quarantined under the same
    fingerprint; it is folded with the spec's licence fields and the licence_v5 policy digest
    (``effective_policy_fingerprint``), so a spec or policy fix always re-reads the file.  ``stats`` (optional dict) receives files_done, docs, skipped_rows, oversize_lines, bad_lines,
    nested_lines, unknown_licence, quarantined_files, quarantined_docs, quarantined_skipped and first_row_keys (field names of the first row, for diagnosing a wrong registry field).  Before each
    fetch the free space must cover the floor plus ``spec.max_download_bytes``.  Not thread-safe: one iterator
    per scratch dir (enforced with an OS lock).
    """
    _require_enabled(spec)
    effective_fp = effective_policy_fingerprint(spec, policy_fingerprint)
    scratch_dir, state_path = Path(scratch_dir), Path(state_path)
    stats = stats if stats is not None else {}
    stats.pop("first_row_keys", None)
    stats.update(files_done=0, docs=0, skipped_rows=0, oversize_lines=0, bad_lines=0, nested_lines=0,
                 unknown_licence=0, quarantined_files=0, quarantined_docs=0, quarantined_skipped=0)
    check_free_space([scratch_dir], min_free_bytes)  # refuse to start below the floor
    with OutDirLock(scratch_dir):
        files = plan_files(spec, lister)
        state = _load_state(state_path, spec)
        work = scratch_dir / spec.name
        shutil.rmtree(checked_path(work), ignore_errors=True)  # leftovers from a crashed run
        work.mkdir(parents=True, exist_ok=True)
        fetch = fetcher or make_default_fetcher(spec, work, min_free_bytes)
        total = (sum(int(v) for v in state["completed"].values())
                 + sum(int(v["docs"]) for v in state["partial"].values()))
        run_docs = 0
        for filename in files:
            if filename in state["completed"]:
                continue
            qrec = state["quarantined"].get(filename)
            if qrec is not None and effective_fp is not None and qrec.get("policy") == effective_fp:
                stats["quarantined_skipped"] += 1  # same policy, same bytes at the pinned revision: same outcome
                continue
            if (spec.max_docs is not None and total >= spec.max_docs) or (
                    max_docs is not None and run_docs >= max_docs):
                return
            check_free_space([scratch_dir], min_free_bytes + spec.max_download_bytes)
            prior = state["partial"].get(filename, {"next_row": 0, "docs": 0})
            start_row, prior_docs = int(prior["next_row"]), int(prior["docs"])
            local = Path(fetch(spec, filename, work))
            emitted = 0
            capped_at: Optional[int] = None
            counters = {"oversize_lines": 0, "bad_lines": 0, "nested_lines": 0}
            seen = {"rows": 0, "text_key": 0, "licence_leaf": 0}
            unknown = 0
            try:
                for index, row in enumerate(_reader_for(local)(local, spec, counters)):
                    if index < start_row:
                        continue
                    if "first_row_keys" not in stats:  # diagnostic: what the real rows look like
                        stats["first_row_keys"] = sorted(
                            [k for k in row if not isinstance(row[k], dict)]
                            + [f"{k}.{kk}" for k in row if isinstance(row[k], dict) for kk in row[k]])
                    seen["rows"] += 1
                    seen["text_key"] += _path_get(row, spec.text_field) is not None
                    if spec.licence_field is not None:
                        seen["licence_leaf"] += _path_present(row, spec.licence_field)
                    doc = _normalize(spec, row, filename, index)
                    if doc is None:
                        stats["skipped_rows"] += 1
                        continue
                    if (spec.max_docs is not None and total + emitted >= spec.max_docs) or (
                            max_docs is not None and run_docs + emitted >= max_docs):
                        capped_at = index
                        break
                    emitted += 1
                    stats["docs"] += 1
                    if spec.licence_field is not None and doc["licence"] == UNKNOWN_LICENCE:
                        unknown += 1
                        stats["unknown_licence"] += 1
                    yield doc
            finally:
                _remove(local)
                for k, v in counters.items():
                    stats[k] += v
            _check_schema(spec, filename, seen, counters)
            run_docs += emitted
            total += emitted
            if unknown and unknown == emitted and capped_at is None:
                warnings.warn(f"{filename}: all {emitted} documents have an unknown licence although "
                              f"licence_field={spec.licence_field!r} is set; the file is quarantined (not marked "
                              f"complete) and is read again on the next run", RuntimeWarning, stacklevel=2)
                state["quarantined"][filename] = {"docs": emitted, "unknown": unknown, "policy": effective_fp}
                _fm.atomic_write_json(state_path, state)
                stats["quarantined_files"] += 1
                stats["quarantined_docs"] += emitted
                continue
            if capped_at is not None:
                state["partial"][filename] = {"next_row": capped_at, "docs": prior_docs + emitted}
                _fm.atomic_write_json(state_path, state)
                return
            if on_file_end is not None:
                on_file_end(filename, prior_docs + emitted)
            state["completed"][filename] = prior_docs + emitted
            state["partial"].pop(filename, None)
            state["quarantined"].pop(filename, None)
            _fm.atomic_write_json(state_path, state)
            stats["files_done"] += 1
