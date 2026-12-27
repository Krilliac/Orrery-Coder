"""G2 post-training data guards for corpus v5:

1. Deterministic ~3% SFT eval reserve (``blake2b(key) mod 100 < 3``) for Stack Exchange questions and GitHub repos
   (G2 plan section 4.4).  Excluded from pretraining shards and used only for disjoint SFT validation / evaluation.
   Fails closed (``SftReserveKeyError``) when a record from a known SE/GitHub source lacks a canonical question or
   repository key so pretraining and SFT keys can never silently diverge.
2. ShIO train-vs-eval disjointness check: enforces that ``jragsdale1/ShIO-bash-26.1`` training configs use only the
   admitted ``GCS`` / ``UCS`` configs (owner D11), never ``eval`` or ``NL2CMD``, requires directory-segment scoping,
   and verifies that training rows (raw ShIO rows or ChatML ``messages`` tool-call traces) are non-empty and never
   overlap the pinned ``shio`` eval split (``data/eval/single.ndjson`` / ``shio/problems.jsonl``).
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence
from urllib.parse import urlsplit

DEFAULT_RESERVE_PCT = 3
DEFAULT_RESERVE_BUCKETS = 100

SHIO_DATASET_ID = "jragsdale1/ShIO-bash-26.1"
SHIO_ALLOWED_TRAIN_CONFIGS = frozenset({"gcs", "ucs"})
SHIO_FORBIDDEN_CONFIGS = frozenset({"eval", "test", "nl2cmd"})

_SE_APEX_DOMAINS = (
    "stackoverflow.com",
    "superuser.com",
    "serverfault.com",
    "askubuntu.com",
    "stackapps.com",
    "mathoverflow.net",
)
_SE_SHORT_SLUGS = {
    "stackoverflow": "stackoverflow.com",
    "superuser": "superuser.com",
    "serverfault": "serverfault.com",
    "askubuntu": "askubuntu.com",
    "stackapps": "stackapps.com",
    "mathoverflow": "mathoverflow.net",
}
_SE_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9\-]*$")
_SE_Q_PATH = re.compile(r"^/(?:questions|q)/([0-9]+)(?:/|$)")
_GH_REPO_RE = re.compile(r"^([A-Za-z0-9_.\-]+)/([A-Za-z0-9_.\-]+)(?:/|$)")
_FOLD_RE = re.compile(r"[^a-z0-9]+")
_GH_SOURCE_MARKERS = ("github", "commitpack", "starcoder", "thestack", "stackv2", "stackv3")
_GLOB_META = frozenset("*?[")
_FILE_ATTRIBUTE_REPARSE_POINT = 0x0400
_DEFAULT_SHIO_MAX_TOTAL_BYTES = 64 * 1024 * 1024
_MAX_SHIO_MANIFEST_BYTES = 1 * 1024 * 1024
_DEFAULT_SHIO_MAX_ROWS = 250_000


def _iter_tagged_blocks(text: str, open_tag: str, close_tag: str) -> Iterable[str]:
    """Linear-time tag extractor avoiding polynomial ReDoS on unclosed tags."""
    pos = 0
    open_len = len(open_tag)
    close_len = len(close_tag)
    while True:
        start = text.find(open_tag, pos)
        if start < 0:
            break
        body_start = start + open_len
        end = text.find(close_tag, body_start)
        if end < 0:
            break
        yield text[body_start:end].strip()
        pos = end + close_len

_DEFAULT_PUBLIC_EVAL_MANIFEST = (
    Path(__file__).resolve().parent.parent / "import_external" / "config" / "public_eval_manifest.json"
)


class SftReserveKeyError(ValueError):
    """Raised (fail closed) when a known SE/GitHub source record lacks a canonical question or repository key."""


class ShioDisjointError(ValueError):
    """Raised (fail closed) when a ShIO training config, glob, file, or row could overlap the shio eval split."""


def _fold(value: str) -> str:
    return _FOLD_RE.sub("", unicodedata.normalize("NFKC", value).lower())


def _validate_int_range(value: Any, name: str, lo: int, hi_exclusive: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not (lo <= value < hi_exclusive):
        raise ValueError(f"{name} must be an integer in [{lo}, {hi_exclusive}), got {value!r}")
    return value


# --------------------------------------------------------------------------- T5(a): ~3% SFT reserve

def sft_reserve_bucket(stable_id: str, *, buckets: int = DEFAULT_RESERVE_BUCKETS) -> int:
    """Deterministic bucket in ``[0, buckets)`` via ``blake2b(stable_id, digest_size=8) mod buckets``."""
    if not isinstance(stable_id, str) or not stable_id.strip():
        raise ValueError(f"stable_id must be a non-empty string, got {stable_id!r}")
    if isinstance(buckets, bool) or not isinstance(buckets, int) or buckets < 1:
        raise ValueError(f"buckets must be an integer >= 1, got {buckets!r}")
    digest = hashlib.blake2b(stable_id.encode("utf-8", "surrogatepass"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % buckets


def is_sft_reserved(
    stable_id: str,
    *,
    reserve_pct: int = DEFAULT_RESERVE_PCT,
    buckets: int = DEFAULT_RESERVE_BUCKETS,
) -> bool:
    """True when ``stable_id`` lands in the deterministic SFT eval reserve (``bucket < reserve_pct``)."""
    if isinstance(buckets, bool) or not isinstance(buckets, int) or buckets < 1:
        raise ValueError(f"buckets must be an integer >= 1, got {buckets!r}")
    _validate_int_range(reserve_pct, "reserve_pct", 0, buckets)
    bucket = sft_reserve_bucket(stable_id, buckets=buckets)
    return bucket < reserve_pct


def _is_se_host(host: str) -> bool:
    h = host.strip().lower().removeprefix("www.")
    if not h:
        return False
    if h in _SE_APEX_DOMAINS:
        return True
    if h.endswith(".stackexchange.com") and len(h) > len(".stackexchange.com"):
        return True
    return any(h.endswith("." + d) and len(h) > len(d) + 1 for d in _SE_APEX_DOMAINS)


def _canonical_se_host(site: str) -> Optional[str]:
    s = site.strip().lower()
    if not s:
        return None
    if "://" in s:
        s = (urlsplit(s).hostname or "").lower()
    s = s.split("/", 1)[0].removeprefix("www.")
    if not s:
        return None
    if s in _SE_SHORT_SLUGS:
        return _SE_SHORT_SLUGS[s]
    if _is_se_host(s):
        return s
    if _SE_SLUG_RE.fullmatch(s):
        return f"{s}.stackexchange.com"
    return None


def stackexchange_reserve_key(
    *,
    url: Optional[str] = None,
    urls: Sequence[str] = (),
    question_id: Optional[Any] = None,
    site: Optional[str] = None,
) -> Optional[str]:
    """Canonical reserve key ``se:<canonical_host>/<qid>`` for a Stack Exchange question.

    Never emits a hostless ``se:<qid>`` key: a question id without a Stack Exchange host/site cannot match
    URL-bearing pretraining records and would collide across sites.
    """
    candidates: list[str] = []
    if isinstance(url, str) and url.strip():
        candidates.append(url.strip())
    for u in urls:
        if isinstance(u, str) and u.strip():
            candidates.append(u.strip())

    fallback_se_host: Optional[str] = None
    for u in candidates:
        parts = urlsplit(u)
        host = (parts.hostname or "").lower().removeprefix("www.")
        if _is_se_host(host):
            if fallback_se_host is None:
                fallback_se_host = host
            m = _SE_Q_PATH.match(parts.path or "")
            if m:
                return f"se:{host}/{m.group(1)}"

    if question_id is not None and not isinstance(question_id, bool):
        qid = str(question_id).strip()
        if qid and not any(ch.isspace() for ch in qid):
            host = _canonical_se_host(site) if isinstance(site, str) and site.strip() else fallback_se_host
            if host is not None:
                return f"se:{host}/{qid}"
    return None


def _normalize_github_repo(value: str, *, require_github_host: bool = False) -> Optional[str]:
    s = value.strip()
    if not s:
        return None
    if "://" in s:
        parts = urlsplit(s)
        host = (parts.hostname or "").lower().removeprefix("www.")
        if host != "github.com":
            return None
        s = (parts.path or "").lstrip("/")
    else:
        matched_host = False
        for prefix in ("www.github.com/", "github.com/"):
            if s.lower().startswith(prefix):
                s = s[len(prefix):]
                matched_host = True
                break
        if require_github_host and not matched_host:
            return None
        s = s.lstrip("/")
    m = _GH_REPO_RE.match(s)
    if not m:
        return None
    owner = m.group(1).lower()
    repo = m.group(2).lower()
    if repo.endswith(".git"):
        repo = repo[:-4]
    if not owner or not repo:
        return None
    return f"gh:{owner}/{repo}"


def github_reserve_key(
    *,
    repo: Optional[str] = None,
    url: Optional[str] = None,
    urls: Sequence[str] = (),
) -> Optional[str]:
    """Canonical reserve key ``gh:<owner>/<repo>`` for a GitHub repository.

    Requires an explicit ``repo`` field or a ``github.com/<owner>/<repo>`` URL; never guesses from opaque ``doc_id``s.
    """
    if isinstance(repo, str) and repo.strip():
        norm = _normalize_github_repo(repo, require_github_host=False)
        if norm is not None:
            return norm
    candidates: list[str] = []
    if isinstance(url, str) and url.strip():
        candidates.append(url.strip())
    for u in urls:
        if isinstance(u, str) and u.strip():
            candidates.append(u.strip())
    for u in candidates:
        norm = _normalize_github_repo(u, require_github_host=True)
        if norm is not None:
            return norm
    return None


def _parse_metadata(raw: Any) -> Any:
    if isinstance(raw, (Mapping, list, tuple)):
        return raw
    if isinstance(raw, str):
        s = raw.strip()
        if s.startswith(("{", "[")):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, (Mapping, list)):
                    return parsed
            except (ValueError, RecursionError):
                return None
    return None


def _collect_record_fields(record: Mapping[str, Any]) -> tuple[list[str], Optional[str], Optional[Any], Optional[str]]:
    """Extract ``(urls, repo, question_id, site)`` from top-level fields and ``record['metadata']``."""
    urls: list[str] = []
    for key in ("url", "source_url", "question_url", "repo_url"):
        val = record.get(key)
        if isinstance(val, str) and val.strip():
            urls.append(val.strip())

    repo: Optional[str] = None
    for key in ("repo", "repo_name", "repository", "max_stars_repo_name"):
        val = record.get(key)
        if isinstance(val, str) and val.strip():
            repo = val.strip()
            break

    qid: Optional[Any] = None
    for key in ("question_id", "qid", "post_id"):
        val = record.get(key)
        if val is not None and not isinstance(val, bool) and str(val).strip():
            qid = val
            break

    site: Optional[str] = None
    for key in ("site", "site_name"):
        val = record.get(key)
        if isinstance(val, str) and val.strip():
            site = val.strip()
            break

    meta = _parse_metadata(record.get("metadata"))
    if isinstance(meta, Mapping):
        for key in ("url", "source_url", "question_url", "repo_url"):
            val = meta.get(key)
            if isinstance(val, str) and val.strip():
                urls.append(val.strip())
        meta_urls = meta.get("urls")
        if isinstance(meta_urls, (list, tuple)):
            for u in meta_urls:
                if isinstance(u, str) and u.strip():
                    urls.append(u.strip())
        if repo is None:
            for key in ("repo", "repo_name", "repository", "max_stars_repo_name"):
                val = meta.get(key)
                if isinstance(val, str) and val.strip():
                    repo = val.strip()
                    break
        if qid is None:
            for key in ("question_id", "qid", "post_id"):
                val = meta.get(key)
                if val is not None and not isinstance(val, bool) and str(val).strip():
                    qid = val
                    break
        if site is None:
            for key in ("site", "site_name"):
                val = meta.get(key)
                if isinstance(val, str) and val.strip():
                    site = val.strip()
                    break
    elif isinstance(meta, (list, tuple)):
        for item in meta:
            if isinstance(item, str) and item.strip():
                urls.append(item.strip())

    # If a caller encoded a github.com URL inside doc_id/id, accept it only when its host is github.com.
    for key in ("doc_id", "id"):
        val = record.get(key)
        if isinstance(val, str):
            s = val.strip()
            parsed = urlsplit(s if "://" in s else f"https://{s}")
            if (parsed.hostname or "").lower() in ("github.com", "www.github.com") and parsed.path.strip("/"):
                urls.append(s)

    return urls, repo, qid, site


def _source_kind(record: Mapping[str, Any], *, dataset_id: Optional[str] = None) -> Optional[str]:
    source_id = record.get("source_id") if isinstance(record.get("source_id"), str) else ""
    ident = _fold(f"{source_id} {dataset_id or ''}")
    if "stackexchange" in ident:
        return "stackexchange"
    if any(marker in ident for marker in _GH_SOURCE_MARKERS):
        return "github"
    return None


def extract_reserve_key(
    record: Mapping[str, Any],
    *,
    dataset_id: Optional[str] = None,
    fail_closed: bool = True,
) -> Optional[str]:
    """Return the canonical SFT reserve key for a Stack Exchange or GitHub record, else ``None``.

    Both pretraining (e.g. Common Pile ``metadata.url`` or normalized ``url``) and SFT (e.g. H4
    ``stack-exchange-preferences`` ``metadata`` URL list, ``site`` + ``qid``, CommitPackFT ``repo``) normalize to the
    exact same key (``se:<canonical_host>/<qid>`` or ``gh:<owner>/<repo>``).

    When ``fail_closed=True`` (the default), a record whose ``source_id``/``dataset_id`` identifies Stack Exchange or
    GitHub but carries no extractable canonical key raises ``SftReserveKeyError`` instead of silently returning
    ``None`` (which would reserve 0%) or fabricating an uncorrelated key.
    """
    explicit = record.get("sft_reserve_key")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()

    urls, repo, qid, site = _collect_record_fields(record)
    kind = _source_kind(record, dataset_id=dataset_id)

    se_key = stackexchange_reserve_key(urls=urls, question_id=qid, site=site)
    if se_key is not None:
        return se_key

    gh_key = github_reserve_key(repo=repo, urls=urls)
    if gh_key is not None:
        return gh_key

    if fail_closed and (kind is not None or qid is not None):
        ident = record.get("doc_id") or record.get("id") or record.get("source_id") or dataset_id or "<unknown>"
        raise SftReserveKeyError(
            f"cannot derive a canonical SFT reserve key for {kind or 'stackexchange'} record {ident!r}: "
            f"expected a Stack Exchange question URL / (site, question_id) or GitHub repo / github.com URL"
        )
    return None


def record_is_sft_reserved(
    record: Mapping[str, Any],
    *,
    reserve_pct: int = DEFAULT_RESERVE_PCT,
    buckets: int = DEFAULT_RESERVE_BUCKETS,
    dataset_id: Optional[str] = None,
    fail_closed: bool = True,
) -> bool:
    """True when ``record`` belongs to a Stack Exchange / GitHub source and falls in the SFT eval reserve."""
    if isinstance(buckets, bool) or not isinstance(buckets, int) or buckets < 1:
        raise ValueError(f"buckets must be an integer >= 1, got {buckets!r}")
    _validate_int_range(reserve_pct, "reserve_pct", 0, buckets)
    if reserve_pct == 0:
        return False
    key = extract_reserve_key(record, dataset_id=dataset_id, fail_closed=fail_closed)
    if key is None:
        return False
    return is_sft_reserved(key, reserve_pct=reserve_pct, buckets=buckets)


def partition_sft_records(
    records: Iterable[Mapping[str, Any]],
    *,
    reserve_pct: int = DEFAULT_RESERVE_PCT,
    buckets: int = DEFAULT_RESERVE_BUCKETS,
    dataset_id: Optional[str] = None,
    fail_closed: bool = True,
) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    """Deterministically split records into ``(train_pool, eval_holdout)`` by the SFT reserve hash bucket."""
    if isinstance(buckets, bool) or not isinstance(buckets, int) or buckets < 1:
        raise ValueError(f"buckets must be an integer >= 1, got {buckets!r}")
    _validate_int_range(reserve_pct, "reserve_pct", 0, buckets)
    train_pool: list[Mapping[str, Any]] = []
    eval_holdout: list[Mapping[str, Any]] = []
    for rec in records:
        if record_is_sft_reserved(
            rec, reserve_pct=reserve_pct, buckets=buckets, dataset_id=dataset_id, fail_closed=fail_closed
        ):
            eval_holdout.append(rec)
        else:
            train_pool.append(rec)
    return train_pool, eval_holdout


# --------------------------------------------------------------------------- T5(c): ShIO train vs eval disjointness

def is_shio_dataset(dataset_id: str) -> bool:
    """True when ``dataset_id`` names ``jragsdale1/ShIO-bash-26.1`` (or any ShIO-bash variant)."""
    folded = _fold(dataset_id)
    return "shiobash" in folded or folded == _fold(SHIO_DATASET_ID)


def shio_eval_manifest_entry(manifest_path: Optional[Path] = None) -> dict[str, Any]:
    """Read the pinned ``shio`` entry from ``public_eval_manifest.json`` (fails closed if absent/malformed)."""
    path = Path(manifest_path) if manifest_path is not None else _DEFAULT_PUBLIC_EVAL_MANIFEST
    if not path.is_file():
        raise ShioDisjointError(f"public eval manifest not found at {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    entry = data.get("sets", {}).get("shio")
    if not isinstance(entry, dict) or not entry.get("sha256") or not entry.get("sources"):
        raise ShioDisjointError(f"{path} has no valid 'shio' eval entry")
    return entry


def shio_eval_files(manifest_path: Optional[Path] = None) -> tuple[str, ...]:
    """Pinned upstream eval file paths for ``shio`` (e.g. ``('data/eval/single.ndjson',)``)."""
    entry = shio_eval_manifest_entry(manifest_path)
    files = [
        str(src["file"]) for src in entry.get("sources", [])
        if isinstance(src, Mapping) and isinstance(src.get("file"), str) and src["file"]
    ]
    if not files:
        raise ShioDisjointError("shio eval manifest lists no upstream eval files")
    return tuple(sorted(set(files)))


def _path_tokens(path_or_glob: str) -> list[str]:
    norm = path_or_glob.replace("\\", "/").lower()
    return [tok for tok in re.split(r"[/._\-]+", norm) if tok]


def _check_shio_dir_scope(path_or_glob: str, *, kind: str) -> None:
    """Require strict directory-segment scoping under ``(data/)?(gcs|ucs)/...`` with no traversal or wildcard prefix."""
    norm = path_or_glob.replace("\\", "/").strip()
    if not norm or norm.startswith("/") or ":" in norm.split("/", 1)[0]:
        raise ShioDisjointError(f"ShIO {kind} {path_or_glob!r} must be a relative path under gcs/ or ucs/")
    segments = norm.split("/")
    if any(seg in ("", ".", "..") for seg in segments):
        raise ShioDisjointError(f"ShIO {kind} {path_or_glob!r} contains empty or relative traversal segments")
    low_segs = [s.lower() for s in segments]
    if any(bad in _path_tokens(norm) for bad in SHIO_FORBIDDEN_CONFIGS):
        raise ShioDisjointError(
            f"ShIO {kind} {path_or_glob!r} references forbidden config/split "
            f"(only {sorted(SHIO_ALLOWED_TRAIN_CONFIGS)} allowed)"
        )
    if len(low_segs) >= 3 and low_segs[0] == "data" and low_segs[1] in SHIO_ALLOWED_TRAIN_CONFIGS:
        prefix_segs = low_segs[:2]
    elif len(low_segs) >= 2 and low_segs[0] in SHIO_ALLOWED_TRAIN_CONFIGS:
        prefix_segs = low_segs[:1]
    else:
        raise ShioDisjointError(
            f"ShIO {kind} {path_or_glob!r} must be scoped under directory (data/)?(gcs|ucs)/... "
            f"so eval/NL2CMD files cannot match"
        )
    if any(any(ch in _GLOB_META for ch in seg) for seg in prefix_segs):
        raise ShioDisjointError(f"ShIO {kind} {path_or_glob!r} uses wildcards in its config directory prefix")


def _check_shio_globs_and_files(
    file_globs: Sequence[str],
    planned_files: Sequence[str] = (),
    manifest_path: Optional[Path] = None,
    *,
    manifest_entry: Optional[Mapping[str, Any]] = None,
) -> None:
    if manifest_entry is not None:
        if not isinstance(manifest_entry, Mapping):
            raise ShioDisjointError("shio eval manifest entry must be a mapping")
        files = [
            str(src["file"])
            for src in manifest_entry.get("sources", [])
            if isinstance(src, Mapping) and isinstance(src.get("file"), str) and src["file"]
        ]
        if not files:
            raise ShioDisjointError("shio eval manifest lists no upstream eval files")
        eval_files = tuple(sorted(set(files)))
    else:
        eval_files = shio_eval_files(manifest_path)
    eval_lower = {f.lower() for f in eval_files}

    for g in file_globs:
        if not isinstance(g, str) or not g.strip():
            raise ShioDisjointError(f"ShIO file_glob must be a non-empty string, got {g!r}")
        g_norm = g.replace("\\", "/").strip()
        g_low = g_norm.lower()
        for ef in eval_files:
            if fnmatch.fnmatchcase(ef, g_norm) or fnmatch.fnmatchcase(ef.lower(), g_low):
                raise ShioDisjointError(
                    f"ShIO training glob {g!r} matches pinned shio eval file {ef!r}"
                )
        _check_shio_dir_scope(g_norm, kind="training glob")

    for pf in planned_files:
        pf_norm = str(pf).replace("\\", "/").strip()
        pf_low = pf_norm.lower()
        if pf_low in eval_lower or pf_low.startswith("data/eval/"):
            raise ShioDisjointError(f"ShIO planned training file {pf!r} overlaps the shio eval split")
        _check_shio_dir_scope(pf_norm, kind="planned training file")


def check_shio_train_configs(
    configs: Sequence[str],
    *,
    file_globs: Sequence[str] = (),
    planned_files: Sequence[str] = (),
    manifest_path: Optional[Path] = None,
    manifest_entry: Optional[Mapping[str, Any]] = None,
) -> None:
    """Verify ShIO training configs/globs/files are strictly admitted (GCS/UCS) and disjoint from ``shio`` eval."""
    if not configs:
        raise ShioDisjointError("ShIO training config list must be non-empty (expected subset of gcs, ucs)")
    for cfg in configs:
        if not isinstance(cfg, str) or not cfg.strip():
            raise ShioDisjointError(f"ShIO config name must be a non-empty string, got {cfg!r}")
        norm = cfg.strip().lower()
        if norm not in SHIO_ALLOWED_TRAIN_CONFIGS:
            raise ShioDisjointError(
                f"ShIO training config {cfg!r} is not allowed; only {sorted(SHIO_ALLOWED_TRAIN_CONFIGS)} are "
                f"admitted (eval/NL2CMD are excluded to keep train disjoint from the shio eval split)"
            )
    _check_shio_globs_and_files(
        file_globs,
        planned_files=planned_files,
        manifest_path=manifest_path,
        manifest_entry=manifest_entry,
    )


def check_shio_spec(
    spec: Any,
    *,
    planned_files: Sequence[str] = (),
    manifest_path: Optional[Path] = None,
) -> None:
    """Validate a ``SourceSpec`` pointing at ShIO so ``eval`` / ``NL2CMD`` / broad globs are refused fail-closed."""
    dataset_id = getattr(spec, "dataset_id", "") or ""
    name = getattr(spec, "name", "") or ""
    if not (is_shio_dataset(dataset_id) or "shio" in _fold(name)):
        return
    file_globs = getattr(spec, "file_globs", ()) or ()
    if not file_globs:
        raise ShioDisjointError(f"ShIO spec {name!r} has no file_globs")
    _check_shio_globs_and_files(file_globs, planned_files=planned_files, manifest_path=manifest_path)


def _infer_shio_configs(spec: Any) -> list[str]:
    explicit = getattr(spec, "shio_configs", None)
    if explicit is not None:
        return [str(c) for c in explicit]
    configs: list[str] = []
    seen: set[str] = set()
    for g in getattr(spec, "file_globs", ()) or ():
        norm = str(g).replace("\\", "/").strip()
        segs = [s.lower() for s in norm.split("/") if s]
        cand = segs[1] if len(segs) >= 2 and segs[0] == "data" else (segs[0] if segs else "")
        if cand and cand not in seen:
            seen.add(cand)
            configs.append(cand)
    return configs


def admit_shio_source_plan(
    spec: Any,
    *,
    configs: Optional[Sequence[str]] = None,
    planned_files: Sequence[str] = (),
    manifest_path: Optional[Path] = None,
    allowed_root: Optional[Path | str] = None,
) -> dict[str, Any]:
    """Preflight a ShIO source plan via ``check_shio_train_configs`` before any stream is opened.

    Translates ``ShioDisjointError`` into a bounded rejection receipt and records admitted config
    names plus the reserve-manifest SHA-256 digest in aggregate provenance on success.
    """
    import os

    dataset_id = getattr(spec, "dataset_id", "") or ""
    name = getattr(spec, "name", "") or ""
    if not (is_shio_dataset(dataset_id) or "shio" in _fold(name)):
        return {"admitted": True, "is_shio": False, "configs": [], "manifest_sha256": None}
    file_globs = tuple(getattr(spec, "file_globs", ()) or ())
    resolved_configs = list(configs) if configs is not None else _infer_shio_configs(spec)
    try:
        if not file_globs:
            raise ShioDisjointError(f"ShIO spec {name!r} has no file_globs")
        if manifest_path is None:
            mp = _DEFAULT_PUBLIC_EVAL_MANIFEST
            eff_root = Path(allowed_root) if allowed_root is not None else _DEFAULT_PUBLIC_EVAL_MANIFEST.parent
        else:
            mp = Path(manifest_path)
            if allowed_root is None:
                raise ShioDisjointError("allowed_root is required when a custom manifest_path is supplied")
            eff_root = Path(allowed_root)
        _assert_no_symlink_or_reparse_chain(eff_root, label="allowed_root")
        root_real = os.path.realpath(str(eff_root))
        root_pfx = root_real if root_real.endswith(os.sep) else root_real + os.sep
        root_pfx_nc = os.path.normcase(root_pfx)
        mp_norm = Path(os.path.normpath(str(mp)))
        _assert_no_symlink_or_reparse_chain(mp_norm, label="shio_eval_manifest", allowed_root=root_real)
        mp_real = os.path.realpath(str(mp_norm))
        if mp_real != root_real and (
            not mp_real.startswith(root_pfx) or not os.path.normcase(mp_real).startswith(root_pfx_nc)
        ):
            raise ShioDisjointError("shio_eval_manifest escapes allowed_root")
        mf_bytes, manifest_sha, _mp_verified = _read_confined_bytes_and_sha256(
            Path(mp_real),
            allowed_root=Path(root_real),
            label="shio_eval_manifest",
            max_bytes=_MAX_SHIO_MANIFEST_BYTES,
        )
        try:
            mf_doc = json.loads(mf_bytes.decode("utf-8"))
        except (UnicodeDecodeError, ValueError, RecursionError) as exc:
            raise ShioDisjointError("Malformed JSON in shio eval manifest") from exc
        if not isinstance(mf_doc, Mapping):
            raise ShioDisjointError("shio eval manifest must be a JSON object")
        entry = (mf_doc.get("sets") or {}).get("shio") if isinstance(mf_doc.get("sets"), Mapping) else None
        if not isinstance(entry, Mapping) or not entry.get("sha256") or not entry.get("sources"):
            raise ShioDisjointError("shio eval manifest lacks valid 'sets.shio' entry")
        check_shio_train_configs(
            resolved_configs,
            file_globs=file_globs,
            planned_files=planned_files,
            manifest_entry=entry,
        )
    except (ShioDisjointError, ValueError, OSError) as exc:
        reason = str(exc)[:240]
        return {
            "admitted": False,
            "is_shio": True,
            "error_kind": "ShioDisjointError" if isinstance(exc, ShioDisjointError) else type(exc).__name__,
            "reason": reason,
            "configs": [],
            "manifest_sha256": None,
        }
    return {
        "admitted": True,
        "is_shio": True,
        "configs": sorted({c.strip().lower() for c in resolved_configs}),
        "manifest_sha256": manifest_sha,
    }


def _norm_shio_text(value: str) -> str:
    return value.replace("\r\n", "\n").replace("\r", "\n").strip()


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_shio_train_commands(row: Mapping[str, Any], row_num: int) -> list[tuple[str, Optional[str]]]:
    """Extract ``(norm_cmd, norm_output_or_None)`` pair(s) from a raw ShIO row or a ChatML ``messages`` row.

    Fails closed (raises ``ShioDisjointError``) when no non-empty command can be extracted so an unexpected schema can
    never silently skip disjointness verification.
    """
    raw_in = row.get("input") if row.get("input") is not None else row.get("command", row.get("cmd"))
    if isinstance(raw_in, str) and raw_in.strip():
        has_out = "output" in row and row["output"] is not None
        return [(_norm_shio_text(raw_in), _norm_shio_text(str(row["output"])) if has_out else None)]

    input_args = row.get("input_args")
    if isinstance(input_args, list) and input_args and all(isinstance(a, str) and a for a in input_args):
        has_out = "output" in row and row["output"] is not None
        return [(_norm_shio_text(" ".join(input_args)), _norm_shio_text(str(row["output"])) if has_out else None)]

    messages = row.get("messages")
    if isinstance(messages, list):
        extracted: list[tuple[str, Optional[str]]] = []
        for idx, msg in enumerate(messages):
            if not isinstance(msg, Mapping):
                continue
            content = msg.get("content")
            if not isinstance(content, str):
                continue
            for raw_payload in _iter_tagged_blocks(content, "<tool_call>", "</tool_call>"):
                try:
                    payload = json.loads(raw_payload)
                except ValueError as exc:
                    raise ShioDisjointError(
                        f"ShIO training row #{row_num} contains unparseable <tool_call> JSON: {exc}"
                    ) from exc
                args = payload.get("arguments") if isinstance(payload, Mapping) else None
                cmd: Optional[str] = None
                if isinstance(args, Mapping):
                    for k in ("cmd", "command", "input"):
                        v = args.get(k)
                        if isinstance(v, str) and v.strip():
                            cmd = _norm_shio_text(v)
                            break
                elif isinstance(args, str) and args.strip():
                    cmd = _norm_shio_text(args)
                if cmd is None:
                    raise ShioDisjointError(
                        f"ShIO training row #{row_num} <tool_call> lacks a command argument (fail closed)"
                    )
                resp_out: Optional[str] = None
                if idx + 1 < len(messages) and isinstance(messages[idx + 1], Mapping):
                    nxt = messages[idx + 1].get("content")
                    if isinstance(nxt, str):
                        for raw_resp in _iter_tagged_blocks(nxt, "<tool_response>", "</tool_response>"):
                            resp_out = _norm_shio_text(raw_resp)
                            break
                extracted.append((cmd, resp_out))
        if extracted:
            return extracted

    raise ShioDisjointError(
        f"ShIO training row #{row_num} has no extractable command (expected 'input'/'command'/'cmd', 'input_args', "
        f"or ChatML 'messages' with <tool_call>); refusing to skip verification"
    )


def check_shio_rows_disjoint(
    train_rows: Iterable[Mapping[str, Any]],
    *,
    eval_path: Optional[Path | str] = None,
    eval_rows: Optional[Iterable[Mapping[str, Any]]] = None,
    verify_manifest_sha: bool = True,
    require_disjoint_inputs: bool = False,
    manifest_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Check that ShIO training rows are non-empty and strictly disjoint from the pinned ``shio`` eval split."""
    if (eval_path is None) == (eval_rows is None):
        raise ShioDisjointError("pass exactly one of eval_path or eval_rows")

    loaded_eval: list[Mapping[str, Any]] = []
    if eval_path is not None:
        ep = Path(eval_path)
        if not ep.is_file():
            raise ShioDisjointError(f"shio eval file not found: {ep}")
        if verify_manifest_sha:
            expected_sha = shio_eval_manifest_entry(manifest_path)["sha256"]
            actual_sha = _file_sha256(ep)
            if actual_sha != expected_sha:
                raise ShioDisjointError(
                    f"shio eval file {ep} sha256 {actual_sha} does not match pinned manifest sha256 {expected_sha}"
                )
        with ep.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    loaded_eval.append(json.loads(line))
    else:
        loaded_eval = list(eval_rows or ())

    if not loaded_eval:
        raise ShioDisjointError("shio eval split is empty; refusing to claim disjointness")

    eval_pairs: set[tuple[str, str]] = set()
    eval_inputs: set[str] = set()
    for er in loaded_eval:
        inp = er.get("input")
        if not isinstance(inp, str) or not inp.strip():
            raise ShioDisjointError("shio eval row is missing a non-empty 'input' field")
        norm_in = _norm_shio_text(inp)
        norm_out = _norm_shio_text(str(er.get("output", "")))
        eval_inputs.add(norm_in)
        eval_pairs.add((norm_in, norm_out))

    n_train = 0
    pair_overlaps: list[str] = []
    input_overlaps: list[str] = []
    for tr in train_rows:
        n_train += 1
        if not isinstance(tr, Mapping):
            raise ShioDisjointError(f"ShIO training row #{n_train} is not a mapping")
        for meta_key in ("config", "split", "subset", "upstream_file", "source_file"):
            mv = tr.get(meta_key)
            if isinstance(mv, str) and mv.strip():
                tokens = _path_tokens(mv)
                if any(bad in tokens for bad in SHIO_FORBIDDEN_CONFIGS):
                    raise ShioDisjointError(
                        f"ShIO training row #{n_train} carries forbidden {meta_key}={mv!r} "
                        f"(only {sorted(SHIO_ALLOWED_TRAIN_CONFIGS)} configs allowed)"
                    )
        for norm_in, norm_out in _extract_shio_train_commands(tr, n_train):
            if norm_out is not None:
                if (norm_in, norm_out) in eval_pairs:
                    pair_overlaps.append(norm_in)
                elif norm_in in eval_inputs:
                    input_overlaps.append(norm_in)
            else:
                if norm_in in eval_inputs:
                    pair_overlaps.append(norm_in)

    if n_train == 0:
        raise ShioDisjointError("ShIO train_rows is empty; refusing to claim disjointness")
    if pair_overlaps:
        sample = pair_overlaps[:5]
        raise ShioDisjointError(
            f"ShIO train/eval overlap: {len(pair_overlaps)} training row(s) match the shio eval split "
            f"(examples: {sample})"
        )
    if require_disjoint_inputs and input_overlaps:
        sample = input_overlaps[:5]
        raise ShioDisjointError(
            f"ShIO train/eval input overlap: {len(input_overlaps)} training row(s) share an eval command "
            f"(examples: {sample})"
        )
    return {
        "train_rows": n_train,
        "eval_rows": len(loaded_eval),
        "pair_overlaps": 0,
        "input_overlaps": len(input_overlaps),
        "disjoint": True,
    }


def _assert_no_symlink_or_reparse_chain(
    raw_path: Path, *, label: str, allowed_root: Optional[str] = None
) -> None:
    import os
    import stat

    raw_str = str(raw_path)
    if "\x00" in raw_str:
        raise ShioDisjointError(f"Unsafe NUL byte in {label}")
    seen: set[str] = set()

    def _visit(cand: str) -> None:
        if not cand or cand in seen:
            return
        seen.add(cand)
        try:
            st = os.lstat(cand)
        except FileNotFoundError:
            return
        except OSError as exc:
            raise ShioDisjointError(f"Cannot inspect {label} path component: {type(exc).__name__}") from exc
        if stat.S_ISLNK(st.st_mode):
            raise ShioDisjointError(f"Refusing symlink in {label}")
        if int(getattr(st, "st_file_attributes", 0) or 0) & _FILE_ATTRIBUTE_REPARSE_POINT:
            raise ShioDisjointError(f"Refusing reparse point in {label}")

    if allowed_root is not None:
        if any(part == ".." for part in raw_path.parts):
            raise ShioDisjointError(f"{label} contains parent traversal")
        root_real = os.path.realpath(allowed_root)
        root_pfx = root_real if root_real.endswith(os.sep) else root_real + os.sep
        root_nc = os.path.normcase(root_real)
        root_pfx_nc = os.path.normcase(root_pfx)
        cand_abs = os.path.abspath(raw_str)
        cand_nc = os.path.normcase(cand_abs)
        if (cand_abs != root_real and not cand_abs.startswith(root_pfx)) or (
            cand_nc != root_nc and not cand_nc.startswith(root_pfx_nc)
        ):
            raise ShioDisjointError(f"{label} escapes allowed_root")
        _visit(root_real)
        rel = os.path.relpath(cand_abs, root_real)
        if rel not in ("", "."):
            cur_s = root_real
            for part in Path(rel).parts:
                if part in ("", "."):
                    continue
                if part == "..":
                    raise ShioDisjointError(f"{label} escapes allowed_root")
                cur_s = os.path.join(cur_s, part)
                cur_abs = os.path.abspath(cur_s)
                if not cur_abs.startswith(root_pfx) or not os.path.normcase(cur_abs).startswith(root_pfx_nc):
                    raise ShioDisjointError(f"{label} escapes allowed_root")
                _visit(cur_abs)
        return

    parts = raw_path.parts
    if parts:
        acc = parts[0]
        _visit(acc)
        for part in parts[1:]:
            if part in ("", "."):
                continue
            acc = os.path.join(acc, part)
            _visit(acc)


def _read_confined_bytes_and_sha256(
    raw_path: Path,
    *,
    allowed_root: str,
    label: str,
    max_bytes: int,
) -> tuple[bytes, str, str]:
    import os
    import stat

    root_real = os.path.realpath(allowed_root)
    root_pfx = root_real if root_real.endswith(os.sep) else root_real + os.sep
    root_pfx_nc = os.path.normcase(root_pfx)
    _assert_no_symlink_or_reparse_chain(raw_path, label=label, allowed_root=root_real)
    real_p = os.path.realpath(str(raw_path))
    if not real_p.startswith(root_pfx) or not os.path.normcase(real_p).startswith(root_pfx_nc):
        raise ShioDisjointError(f"{label} escapes allowed_root")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(real_p, flags)
    except FileNotFoundError as exc:
        raise ShioDisjointError(f"{label} not found") from exc
    except OSError as exc:
        raise ShioDisjointError(f"Cannot open {label}: {type(exc).__name__}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ShioDisjointError(f"{label} is not a regular file")
        fsize = int(st.st_size)
        if fsize > max_bytes:
            raise ShioDisjointError(f"{label} exceeds max bytes ({max_bytes})")
        h = hashlib.sha256()
        chunks: list[bytes] = []
        total = 0
        with os.fdopen(fd, "rb", closefd=False) as fh:
            for chunk in iter(lambda: fh.read(min(1 << 20, max_bytes - total + 1)), b""):
                total += len(chunk)
                if total > max_bytes:
                    raise ShioDisjointError(f"{label} exceeds max bytes ({max_bytes})")
                h.update(chunk)
                chunks.append(chunk)
    finally:
        os.close(fd)
    return b"".join(chunks), h.hexdigest(), real_p


def _row_is_shio_eligible(row: Mapping[str, Any]) -> bool:
    for meta_key in ("dataset_id", "dataset", "source", "source_dataset", "family", "subset"):
        val = row.get(meta_key)
        if isinstance(val, str) and val.strip():
            if is_shio_dataset(val) or "shio" in _fold(val):
                return True
    meta = _parse_metadata(row.get("metadata"))
    if isinstance(meta, Mapping):
        for meta_key in ("dataset_id", "dataset", "source", "source_dataset", "family", "subset"):
            val = meta.get(meta_key)
            if isinstance(val, str) and val.strip():
                if is_shio_dataset(val) or "shio" in _fold(val):
                    return True
    urls, repo, _qid, _site = _collect_record_fields(row)
    if repo and (is_shio_dataset(repo) or "shio" in _fold(repo)):
        return True
    for u in urls:
        if "shio" in _fold(u):
            return True
    return False


def _write_json_atomic(path: Path, payload: Mapping[str, Any], *, allowed_root: str) -> None:
    import os
    import tempfile

    if not isinstance(allowed_root, str) or not allowed_root:
        raise ShioDisjointError("allowed_root is required for _write_json_atomic")
    root_real = os.path.realpath(allowed_root)
    root_pfx = root_real if root_real.endswith(os.sep) else root_real + os.sep
    root_nc = os.path.normcase(root_real)
    root_pfx_nc = os.path.normcase(root_pfx)
    _assert_no_symlink_or_reparse_chain(path, label="receipt_out", allowed_root=root_real)
    out_real = os.path.realpath(str(path))
    if not out_real.startswith(root_pfx) or not os.path.normcase(out_real).startswith(root_pfx_nc):
        raise ShioDisjointError("receipt_out escapes allowed_root")
    out_parent_real = os.path.realpath(os.path.dirname(out_real))
    if (out_parent_real != root_real and not out_parent_real.startswith(root_pfx)) or (
        os.path.normcase(out_parent_real) != root_nc
        and not os.path.normcase(out_parent_real).startswith(root_pfx_nc)
    ):
        raise ShioDisjointError("receipt_out parent escapes allowed_root")
    os.makedirs(out_parent_real, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".shio_receipt_", suffix=".tmp", dir=out_parent_real)
    tmp_real = os.path.realpath(tmp_name)
    if not tmp_real.startswith(root_pfx) or not os.path.normcase(tmp_real).startswith(root_pfx_nc):
        os.close(fd)
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise ShioDisjointError("temp receipt path escapes allowed_root")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_real, out_real)
    finally:
        if os.path.exists(tmp_real):
            try:
                os.unlink(tmp_real)
            except OSError:
                pass


def _validate_manifest_rel_path(cand: str) -> list[str]:
    if not cand or "\x00" in cand:
        raise ShioDisjointError("shio eval manifest contains empty or NUL path")
    norm = cand.replace("\\", "/")
    if norm.startswith("/") or (len(norm) >= 2 and norm[1] == ":"):
        raise ShioDisjointError("shio eval manifest must use relative eval file paths")
    parts = Path(norm).parts
    if not parts or any(p in ("", ".", "..") for p in parts):
        raise ShioDisjointError("shio eval manifest contains unsafe relative path segment")
    return list(parts)


def _resolve_shio_eval_from_entry(
    entry: Mapping[str, Any],
    manifest_dir: str,
    explicit_eval_path: Optional[Path],
) -> Path:
    if explicit_eval_path is not None:
        return Path(explicit_eval_path)
    candidates: list[str] = []
    local_p = entry.get("local_path")
    if isinstance(local_p, str) and local_p.strip():
        candidates.append(local_p.strip())
    for src in entry.get("sources", ()):
        if isinstance(src, Mapping):
            for k in ("local_path", "file"):
                v = src.get(k)
                if isinstance(v, str) and v.strip():
                    candidates.append(v.strip())
    for cand in candidates:
        parts = _validate_manifest_rel_path(cand)
        return Path(manifest_dir).joinpath(*parts)
    raise ShioDisjointError("Could not resolve local shio eval file from manifest; pass --shio-eval-path explicitly")


def verify_shio_jsonl_disjoint(
    train_jsonl: Path | str,
    *,
    manifest_path: Optional[Path | str] = None,
    eval_path: Optional[Path | str] = None,
    receipt_out: Optional[Path | str] = None,
    allowed_root: Optional[Path | str] = None,
    require_disjoint_inputs: bool = False,
    only_shio_rows: bool = False,
    max_total_bytes: int = _DEFAULT_SHIO_MAX_TOTAL_BYTES,
    max_rows: int = _DEFAULT_SHIO_MAX_ROWS,
) -> dict[str, Any]:
    """Stream a JSONL SFT dataset, verify ShIO holdout separation, and emit a content-free receipt."""
    import os

    if isinstance(max_total_bytes, bool) or not isinstance(max_total_bytes, int) or max_total_bytes < 1:
        raise ShioDisjointError("max_total_bytes must be a positive integer")
    if isinstance(max_rows, bool) or not isinstance(max_rows, int) or max_rows < 1:
        raise ShioDisjointError("max_rows must be a positive integer")
    mp = Path(manifest_path) if manifest_path is not None else _DEFAULT_PUBLIC_EVAL_MANIFEST
    tp = Path(train_jsonl)
    root_real: Optional[str] = None
    if allowed_root is not None:
        _assert_no_symlink_or_reparse_chain(Path(allowed_root), label="allowed_root")
        root_real = os.path.realpath(str(allowed_root))

    manifest_sha: Optional[str] = None
    eval_sha: Optional[str] = None
    total_rows = 0
    skipped_non_shio = 0
    eligible_rows: list[Mapping[str, Any]] = []
    try:
        if root_real is None:
            raise ShioDisjointError("allowed_root is required for confined ShIO verification")
        mf_bytes, manifest_sha, mf_real = _read_confined_bytes_and_sha256(
            mp, allowed_root=root_real, label="shio_eval_manifest", max_bytes=_MAX_SHIO_MANIFEST_BYTES
        )
        try:
            mf_doc = json.loads(mf_bytes.decode("utf-8"))
        except (UnicodeDecodeError, ValueError, RecursionError) as exc:
            raise ShioDisjointError("Malformed JSON in shio eval manifest") from exc
        if not isinstance(mf_doc, Mapping):
            raise ShioDisjointError("shio eval manifest must be a JSON object")
        entry = (mf_doc.get("sets") or {}).get("shio") if isinstance(mf_doc.get("sets"), Mapping) else None
        if not isinstance(entry, Mapping) or not entry.get("sha256") or not entry.get("sources"):
            raise ShioDisjointError("shio eval manifest lacks valid 'sets.shio' entry")
        expected_eval_sha = str(entry["sha256"])

        resolved_eval = _resolve_shio_eval_from_entry(
            entry, os.path.dirname(mf_real), Path(eval_path) if eval_path is not None else None
        )
        eval_bytes, eval_sha, _eval_real = _read_confined_bytes_and_sha256(
            resolved_eval, allowed_root=root_real, label="shio_eval_file", max_bytes=max_total_bytes
        )
        if eval_sha != expected_eval_sha:
            raise ShioDisjointError("shio eval file sha256 does not match pinned manifest sha256")
        loaded_eval: list[Mapping[str, Any]] = []
        for lineno, line in enumerate(eval_bytes.decode("utf-8").splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                e_obj = json.loads(stripped)
            except (ValueError, RecursionError) as exc:
                raise ShioDisjointError(f"Malformed JSON on line {lineno} of shio eval file") from exc
            if not isinstance(e_obj, Mapping):
                raise ShioDisjointError(f"shio eval line {lineno} is not a JSON object")
            loaded_eval.append(e_obj)
            if len(loaded_eval) > max_rows:
                raise ShioDisjointError(f"shio eval file exceeds max_rows ({max_rows})")

        train_bytes, _train_sha, _train_real = _read_confined_bytes_and_sha256(
            tp, allowed_root=root_real, label="training_jsonl", max_bytes=max_total_bytes
        )
        for lineno, line in enumerate(train_bytes.decode("utf-8").splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except (ValueError, RecursionError) as exc:
                raise ShioDisjointError(f"Malformed JSON on line {lineno} of training JSONL") from exc
            if not isinstance(obj, Mapping):
                raise ShioDisjointError(f"Training JSONL line {lineno} is not a JSON object")
            total_rows += 1
            if total_rows > max_rows:
                raise ShioDisjointError(f"training JSONL exceeds max_rows ({max_rows})")
            if only_shio_rows and not _row_is_shio_eligible(obj):
                skipped_non_shio += 1
                continue
            eligible_rows.append(obj)

        res = check_shio_rows_disjoint(
            eligible_rows,
            eval_rows=loaded_eval,
            verify_manifest_sha=False,
            require_disjoint_inputs=require_disjoint_inputs,
        )
        receipt = {
            "schema": "orrery_shio_disjoint_receipt_v1",
            "outcome": "pass",
            "disjoint": True,
            "manifest_sha256": manifest_sha,
            "eval_sha256": eval_sha,
            "total_rows_seen": total_rows,
            "shio_rows_checked": int(res["train_rows"]),
            "skipped_non_shio_rows": skipped_non_shio,
            "eval_rows": int(res["eval_rows"]),
            "pair_overlaps": 0,
            "input_overlaps": int(res["input_overlaps"]),
        }
    except (ShioDisjointError, ValueError, UnicodeDecodeError) as exc:
        if receipt_out is not None and root_real is not None:
            fail_receipt = {
                "schema": "orrery_shio_disjoint_receipt_v1",
                "outcome": "fail",
                "disjoint": False,
                "error_kind": type(exc).__name__,
                "manifest_sha256": manifest_sha,
                "eval_sha256": eval_sha,
                "total_rows_seen": total_rows,
                "shio_rows_checked": len(eligible_rows),
                "skipped_non_shio_rows": skipped_non_shio,
            }
            try:
                _write_json_atomic(Path(receipt_out), fail_receipt, allowed_root=root_real)
            except (ShioDisjointError, ValueError):
                pass
        raise
    if receipt_out is not None:
        _write_json_atomic(Path(receipt_out), receipt, allowed_root=root_real)
    return receipt


def _write_bytes_atomic(path: Path, raw_bytes: bytes, *, allowed_root: str, prefix: str = ".sft_part_") -> str:
    """Atomically write bytes under ``allowed_root`` with inline confinement and return SHA-256."""
    import os
    import tempfile

    if not isinstance(allowed_root, str) or not allowed_root:
        raise SftReserveKeyError("allowed_root is required for _write_bytes_atomic")
    root_real = os.path.realpath(allowed_root)
    root_pfx = root_real if root_real.endswith(os.sep) else root_real + os.sep
    root_nc = os.path.normcase(root_real)
    root_pfx_nc = os.path.normcase(root_pfx)
    _assert_no_symlink_or_reparse_chain(path, label="output_path", allowed_root=root_real)
    out_real = os.path.realpath(str(path))
    if not out_real.startswith(root_pfx) or not os.path.normcase(out_real).startswith(root_pfx_nc):
        raise SftReserveKeyError("output_path escapes allowed_root")
    out_parent_real = os.path.realpath(os.path.dirname(out_real))
    if (out_parent_real != root_real and not out_parent_real.startswith(root_pfx)) or (
        os.path.normcase(out_parent_real) != root_nc
        and not os.path.normcase(out_parent_real).startswith(root_pfx_nc)
    ):
        raise SftReserveKeyError("output_path parent escapes allowed_root")
    os.makedirs(out_parent_real, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=prefix, suffix=".tmp", dir=out_parent_real)
    tmp_real = os.path.realpath(tmp_name)
    if not tmp_real.startswith(root_pfx) or not os.path.normcase(tmp_real).startswith(root_pfx_nc):
        os.close(fd)
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise SftReserveKeyError("temp output path escapes allowed_root")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(raw_bytes)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_real, out_real)
    finally:
        if os.path.exists(tmp_real):
            try:
                os.unlink(tmp_real)
            except OSError:
                pass
    return hashlib.sha256(raw_bytes).hexdigest()


def _serialize_jsonl_bytes(records: Sequence[Mapping[str, Any]]) -> bytes:
    lines = [
        json.dumps(rec, sort_keys=True, separators=(",", ":"), allow_nan=False)
        for rec in records
    ]
    return ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")


def partition_sft_jsonl(
    input_jsonl: Path | str,
    *,
    train_out: Path | str,
    holdout_out: Path | str,
    allowed_root: Path | str,
    reserve_pct: int = DEFAULT_RESERVE_PCT,
    buckets: int = DEFAULT_RESERVE_BUCKETS,
    dataset_id: Optional[str] = None,
    fail_closed: bool = True,
    receipt_out: Optional[Path | str] = None,
    verify_shio_disjoint: bool = False,
    shio_eval_manifest: Optional[Path | str] = None,
    shio_eval_path: Optional[Path | str] = None,
    require_disjoint_inputs: bool = False,
    max_total_bytes: int = _DEFAULT_SHIO_MAX_TOTAL_BYTES,
    max_rows: int = _DEFAULT_SHIO_MAX_ROWS,
) -> dict[str, Any]:
    """Confined offline SFT reserve splitter invoking ``partition_sft_records`` with atomic outputs."""
    import os

    if isinstance(max_total_bytes, bool) or not isinstance(max_total_bytes, int) or max_total_bytes < 1:
        raise ValueError("max_total_bytes must be a positive integer")
    if isinstance(max_rows, bool) or not isinstance(max_rows, int) or max_rows < 1:
        raise ValueError("max_rows must be a positive integer")
    if isinstance(buckets, bool) or not isinstance(buckets, int) or buckets < 1:
        raise ValueError(f"buckets must be an integer >= 1, got {buckets!r}")
    _validate_int_range(reserve_pct, "reserve_pct", 0, buckets)

    _assert_no_symlink_or_reparse_chain(Path(allowed_root), label="allowed_root")
    root_real = os.path.realpath(str(allowed_root))
    root_pfx = root_real if root_real.endswith(os.sep) else root_real + os.sep
    root_pfx_nc = os.path.normcase(root_pfx)

    in_p = Path(input_jsonl)
    tr_p = Path(train_out)
    ho_p = Path(holdout_out)
    _assert_no_symlink_or_reparse_chain(in_p, label="input_jsonl", allowed_root=root_real)
    _assert_no_symlink_or_reparse_chain(tr_p, label="train_out", allowed_root=root_real)
    _assert_no_symlink_or_reparse_chain(ho_p, label="holdout_out", allowed_root=root_real)
    in_real = os.path.realpath(str(in_p))
    if not in_real.startswith(root_pfx) or not os.path.normcase(in_real).startswith(root_pfx_nc):
        raise ValueError("input_jsonl escapes allowed_root")
    tr_real = os.path.realpath(str(tr_p))
    if not tr_real.startswith(root_pfx) or not os.path.normcase(tr_real).startswith(root_pfx_nc):
        raise ValueError("train_out escapes allowed_root")
    ho_real = os.path.realpath(str(ho_p))
    if not ho_real.startswith(root_pfx) or not os.path.normcase(ho_real).startswith(root_pfx_nc):
        raise ValueError("holdout_out escapes allowed_root")
    distinct_paths = [
        os.path.normcase(in_real),
        os.path.normcase(tr_real),
        os.path.normcase(ho_real),
    ]
    rc_real: Optional[str] = None
    if receipt_out is not None:
        rc_p = Path(receipt_out)
        _assert_no_symlink_or_reparse_chain(rc_p, label="receipt_out", allowed_root=root_real)
        rc_real = os.path.realpath(str(rc_p))
        if not rc_real.startswith(root_pfx) or not os.path.normcase(rc_real).startswith(root_pfx_nc):
            raise ValueError("receipt_out escapes allowed_root")
        distinct_paths.append(os.path.normcase(rc_real))
    if len(set(distinct_paths)) != len(distinct_paths):
        raise ValueError("input_jsonl, train_out, holdout_out, and receipt_out must be distinct paths")

    # Resolve, confine, and check pairwise distinctness (realpath + st_dev/st_ino via os.path.samefile)
    # across ALL 6 path roles BEFORE reading inputs or writing ANY byte on disk.
    role_paths: list[tuple[str, str]] = [
        ("input_jsonl", in_real),
        ("train_out", tr_real),
        ("holdout_out", ho_real),
    ]
    if rc_real is not None:
        role_paths.append(("receipt_out", rc_real))

    shio_manifest_real: Optional[str] = None
    shio_manifest_sha_pre: Optional[str] = None
    shio_manifest_entry: Optional[Mapping[str, Any]] = None
    shio_expected_eval_sha: Optional[str] = None
    shio_resolved_eval_real: Optional[str] = None
    shio_eval_pin_paths: list[tuple[str, str]] = []
    shio_extra_pin_digests: dict[str, str] = {}
    if verify_shio_disjoint:
        mp = Path(shio_eval_manifest) if shio_eval_manifest is not None else _DEFAULT_PUBLIC_EVAL_MANIFEST
        ep = Path(shio_eval_path) if shio_eval_path is not None else None
        _assert_no_symlink_or_reparse_chain(mp, label="shio_eval_manifest", allowed_root=root_real)
        mf_real_pre = os.path.realpath(str(mp))
        if not mf_real_pre.startswith(root_pfx) or not os.path.normcase(mf_real_pre).startswith(root_pfx_nc):
            raise ValueError("shio_eval_manifest escapes allowed_root")
        role_paths.append(("shio_eval_manifest", mf_real_pre))
        mf_bytes_pre, mf_sha_pre, mf_real_pre = _read_confined_bytes_and_sha256(
            mp, allowed_root=root_real, label="shio_eval_manifest", max_bytes=_MAX_SHIO_MANIFEST_BYTES
        )
        shio_manifest_sha_pre = mf_sha_pre
        try:
            mf_doc_pre = json.loads(mf_bytes_pre.decode("utf-8"))
        except (UnicodeDecodeError, ValueError, RecursionError) as exc:
            raise ShioDisjointError("Malformed JSON in shio eval manifest") from exc
        if not isinstance(mf_doc_pre, Mapping):
            raise ShioDisjointError("shio eval manifest must be a JSON object")
        entry_pre = (mf_doc_pre.get("sets") or {}).get("shio") if isinstance(mf_doc_pre.get("sets"), Mapping) else None
        if not isinstance(entry_pre, Mapping) or not entry_pre.get("sha256") or not entry_pre.get("sources"):
            raise ShioDisjointError("shio eval manifest lacks valid 'sets.shio' entry")
        shio_manifest_real = mf_real_pre
        shio_manifest_entry = entry_pre
        shio_expected_eval_sha = str(entry_pre["sha256"])

        mf_dir = os.path.dirname(mf_real_pre)
        resolved_eval_pre = _resolve_shio_eval_from_entry(entry_pre, mf_dir, ep)
        _assert_no_symlink_or_reparse_chain(resolved_eval_pre, label="shio_eval_file", allowed_root=root_real)
        eval_real_pre = os.path.realpath(str(resolved_eval_pre))
        if not eval_real_pre.startswith(root_pfx) or not os.path.normcase(eval_real_pre).startswith(root_pfx_nc):
            raise ValueError("shio_eval_file escapes allowed_root")
        shio_resolved_eval_real = eval_real_pre
        shio_eval_pin_paths.append(("shio_eval_file", eval_real_pre))
        role_paths.append(("shio_eval_file", eval_real_pre))

        # Also confine & register every source path declared in manifest sets.shio.sources.
        for s_idx, src in enumerate(entry_pre.get("sources", [])):
            if isinstance(src, Mapping) and isinstance(src.get("file"), str) and src["file"].strip():
                rel_parts = _validate_manifest_rel_path(src["file"])
                src_p = Path(mf_dir).joinpath(*rel_parts)
                _assert_no_symlink_or_reparse_chain(src_p, label=f"shio_eval_source[{s_idx}]", allowed_root=root_real)
                src_real = os.path.realpath(str(src_p))
                if not src_real.startswith(root_pfx) or not os.path.normcase(src_real).startswith(root_pfx_nc):
                    raise ValueError(f"shio_eval_source[{s_idx}] escapes allowed_root")
                if os.path.normcase(src_real) != os.path.normcase(eval_real_pre):
                    shio_eval_pin_paths.append((f"shio_eval_source[{s_idx}]", src_real))
                    role_paths.append((f"shio_eval_source[{s_idx}]", src_real))
                    if os.path.exists(src_real):
                        _, src_sha, _ = _read_confined_bytes_and_sha256(
                            Path(src_real),
                            allowed_root=root_real,
                            label=f"shio_eval_source[{s_idx}]",
                            max_bytes=max_total_bytes,
                        )
                        shio_extra_pin_digests[src_real] = src_sha

    # Pairwise distinctness check on normalized realpath AND inode identity (os.path.samefile).
    for i in range(len(role_paths)):
        li, pi = role_paths[i]
        if not pi.startswith(root_pfx) or not os.path.normcase(pi).startswith(root_pfx_nc):
            raise ValueError(f"{li} escapes allowed_root")
        pi_nc = os.path.normcase(pi)
        pi_exists = os.path.exists(pi)
        for j in range(i + 1, len(role_paths)):
            lj, pj = role_paths[j]
            if not pj.startswith(root_pfx) or not os.path.normcase(pj).startswith(root_pfx_nc):
                raise ValueError(f"{lj} escapes allowed_root")
            if pi_nc == os.path.normcase(pj):
                raise ValueError(f"Path collision between {li} and {lj}; all partition and ShIO paths must be distinct")
            if pi_exists and os.path.exists(pj):
                if not pi.startswith(root_pfx) or not pj.startswith(root_pfx):
                    raise ValueError(f"Path collision check escaped allowed_root ({li}, {lj})")
                try:
                    same = os.path.samefile(pi, pj)
                except OSError:
                    same = False
                if same:
                    raise ValueError(
                        f"File-identity collision (hardlink/alias) between {li} and {lj}; "
                        f"all partition and ShIO paths must be distinct"
                    )

    raw_bytes, input_sha256, _ = _read_confined_bytes_and_sha256(
        in_p, allowed_root=root_real, label="input_jsonl", max_bytes=max_total_bytes
    )
    records: list[Mapping[str, Any]] = []
    for lineno, line in enumerate(raw_bytes.decode("utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except (ValueError, RecursionError) as exc:
            raise ValueError(f"Malformed JSON on line {lineno} of input_jsonl") from exc
        if not isinstance(obj, Mapping):
            raise ValueError(f"input_jsonl line {lineno} is not a JSON object")
        records.append(obj)
        if len(records) > max_rows:
            raise ValueError(f"input_jsonl exceeds max_rows ({max_rows})")

    train_pool, holdout_pool = partition_sft_records(
        records,
        reserve_pct=reserve_pct,
        buckets=buckets,
        dataset_id=dataset_id,
        fail_closed=fail_closed,
    )

    train_keys = {
        k for rec in train_pool if (k := extract_reserve_key(rec, dataset_id=dataset_id, fail_closed=fail_closed)) is not None
    }
    holdout_keys = {
        k for rec in holdout_pool if (k := extract_reserve_key(rec, dataset_id=dataset_id, fail_closed=fail_closed)) is not None
    }
    if train_keys & holdout_keys:
        raise SftReserveKeyError("Canonical reserve keys overlapped between train_pool and eval_holdout")

    train_bytes = _serialize_jsonl_bytes(train_pool)
    holdout_bytes = _serialize_jsonl_bytes(holdout_pool)

    # Verify ShIO holdout disjointness BEFORE atomically publishing train/holdout outputs.
    shio_checked = False
    shio_eval_sha256: Optional[str] = None
    if verify_shio_disjoint:
        assert shio_manifest_real is not None and shio_manifest_entry is not None
        assert shio_expected_eval_sha is not None and shio_resolved_eval_real is not None
        eval_bytes, eval_sha, _ = _read_confined_bytes_and_sha256(
            Path(shio_resolved_eval_real), allowed_root=root_real, label="shio_eval_file", max_bytes=max_total_bytes
        )
        if eval_sha != shio_expected_eval_sha:
            raise ShioDisjointError("shio eval file sha256 does not match pinned manifest sha256")
        shio_eval_sha256 = eval_sha
        loaded_eval: list[Mapping[str, Any]] = []
        for lineno, line in enumerate(eval_bytes.decode("utf-8").splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                e_obj = json.loads(stripped)
            except (ValueError, RecursionError) as exc:
                raise ShioDisjointError(f"Malformed JSON on line {lineno} of shio eval file") from exc
            if not isinstance(e_obj, Mapping):
                raise ShioDisjointError(f"shio eval line {lineno} is not a JSON object")
            loaded_eval.append(e_obj)
            if len(loaded_eval) > max_rows:
                raise ShioDisjointError(f"shio eval file exceeds max_rows ({max_rows})")
        for pool_rows in (train_pool, holdout_pool):
            eligible = [r for r in pool_rows if _row_is_shio_eligible(r)]
            check_shio_rows_disjoint(
                eligible,
                eval_rows=loaded_eval,
                verify_manifest_sha=False,
                require_disjoint_inputs=require_disjoint_inputs,
            )
        shio_checked = True

    def _reverify_shio_pins() -> str:
        assert shio_manifest_real is not None and shio_manifest_sha_pre is not None
        assert shio_resolved_eval_real is not None and shio_expected_eval_sha is not None
        _, mf_sha_now, _ = _read_confined_bytes_and_sha256(
            Path(shio_manifest_real),
            allowed_root=root_real,
            label="shio_eval_manifest",
            max_bytes=_MAX_SHIO_MANIFEST_BYTES,
        )
        if mf_sha_now != shio_manifest_sha_pre:
            raise ShioDisjointError("pinned shio eval manifest sha256 changed before issuing partition receipt")
        _, eval_sha_now, _ = _read_confined_bytes_and_sha256(
            Path(shio_resolved_eval_real),
            allowed_root=root_real,
            label="shio_eval_file",
            max_bytes=max_total_bytes,
        )
        if eval_sha_now != shio_expected_eval_sha:
            raise ShioDisjointError("pinned shio eval file sha256 changed before issuing partition receipt")
        for pin_label, pin_path in shio_eval_pin_paths:
            if pin_path in shio_extra_pin_digests:
                _, pin_sha_now, _ = _read_confined_bytes_and_sha256(
                    Path(pin_path),
                    allowed_root=root_real,
                    label=pin_label,
                    max_bytes=max_total_bytes,
                )
                if pin_sha_now != shio_extra_pin_digests[pin_path]:
                    raise ShioDisjointError(f"pinned {pin_label} sha256 changed before issuing partition receipt")
        return eval_sha_now

    # Re-verify pinned ShIO manifest + eval file digests right BEFORE publishing outputs.
    if verify_shio_disjoint:
        shio_eval_sha256 = _reverify_shio_pins()

    train_sha256 = _write_bytes_atomic(tr_p, train_bytes, allowed_root=root_real, prefix=".sft_train_")
    holdout_sha256 = _write_bytes_atomic(ho_p, holdout_bytes, allowed_root=root_real, prefix=".sft_holdout_")

    # Re-verify pinned ShIO manifest + eval file SHA-256 digests right BEFORE issuing a pass receipt.
    if verify_shio_disjoint:
        shio_eval_sha256 = _reverify_shio_pins()

    receipt: dict[str, Any] = {
        "schema": "orrery_sft_partition_receipt_v1",
        "outcome": "pass",
        "reserve_pct": int(reserve_pct),
        "buckets": int(buckets),
        "dataset_id": dataset_id,
        "fail_closed": bool(fail_closed),
        "input_sha256": input_sha256,
        "input_bytes": len(raw_bytes),
        "total_rows": len(records),
        "train_count": len(train_pool),
        "train_bytes": len(train_bytes),
        "train_sha256": train_sha256,
        "holdout_count": len(holdout_pool),
        "holdout_bytes": len(holdout_bytes),
        "holdout_sha256": holdout_sha256,
        "reserve_keys_disjoint": True,
        "shio_disjoint_verified": shio_checked,
    }
    if shio_eval_sha256 is not None:
        receipt["shio_eval_sha256"] = shio_eval_sha256
    if receipt_out is not None:
        _write_json_atomic(Path(receipt_out), receipt, allowed_root=root_real)
    return receipt


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI gate for ShIO holdout disjointness checking and deterministic offline SFT reserve partitioning."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Verify row-level ShIO holdout separation or partition offline SFT JSONL shards."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--check-shio-disjoint",
        type=Path,
        help="Input training JSONL file (raw ShIO or ChatML tool-call messages) to verify.",
    )
    mode.add_argument(
        "--partition-sft",
        type=Path,
        help="Input SFT JSONL file to partition deterministically into train and holdout pools.",
    )
    parser.add_argument(
        "--allowed-root",
        type=Path,
        required=True,
        help="Allowed root directory confining all input/output/manifest/receipt paths.",
    )
    parser.add_argument("--train-out", type=Path, default=None, help="Output train-pool JSONL path for --partition-sft.")
    parser.add_argument("--holdout-out", type=Path, default=None, help="Output holdout JSONL path for --partition-sft.")
    parser.add_argument("--reserve-pct", type=int, default=DEFAULT_RESERVE_PCT)
    parser.add_argument("--reserve-buckets", type=int, default=DEFAULT_RESERVE_BUCKETS)
    parser.add_argument("--dataset-id", type=str, default=None)
    parser.add_argument("--receipt-out", type=Path, default=None, help="Optional content-free receipt JSON output path.")
    parser.add_argument(
        "--allow-missing-reserve-key",
        action="store_true",
        help="Disable fail-closed reserve-key extraction (defaults to fail_closed=True).",
    )
    parser.add_argument(
        "--verify-shio-disjoint",
        action="store_true",
        help="Verify ShIO holdout disjointness on both train and holdout pools after partitioning.",
    )
    parser.add_argument(
        "--shio-eval-manifest",
        type=Path,
        default=_DEFAULT_PUBLIC_EVAL_MANIFEST,
        help="Pinned public_eval_manifest.json containing sets.shio SHA-256.",
    )
    parser.add_argument(
        "--shio-eval-path",
        type=Path,
        default=None,
        help="Optional explicit path to the pinned ShIO eval NDJSON/JSONL file.",
    )
    parser.add_argument(
        "--shio-disjoint-receipt-out",
        type=Path,
        default=None,
        help="Optional output path for the content-free disjointness receipt JSON.",
    )
    parser.add_argument(
        "--max-total-bytes",
        type=int,
        default=_DEFAULT_SHIO_MAX_TOTAL_BYTES,
        help="Maximum bytes read per eval/training JSONL file (default: 64 MiB).",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=_DEFAULT_SHIO_MAX_ROWS,
        help="Maximum rows parsed per eval/training JSONL file (default: 250000).",
    )
    parser.add_argument(
        "--require-disjoint-inputs",
        action="store_true",
        help="Also fail on input-only command overlaps even when outputs differ.",
    )
    parser.add_argument(
        "--only-shio-rows",
        action="store_true",
        help="Filter mixed-family streams to rows tagged as ShIO before disjointness checking.",
    )
    args = parser.parse_args(argv)
    try:
        if args.partition_sft is not None:
            if args.train_out is None or args.holdout_out is None:
                parser.error("--train-out and --holdout-out are required with --partition-sft")
            receipt = partition_sft_jsonl(
                args.partition_sft,
                train_out=args.train_out,
                holdout_out=args.holdout_out,
                allowed_root=args.allowed_root,
                reserve_pct=args.reserve_pct,
                buckets=args.reserve_buckets,
                dataset_id=args.dataset_id,
                fail_closed=not args.allow_missing_reserve_key,
                receipt_out=args.receipt_out,
                verify_shio_disjoint=args.verify_shio_disjoint,
                shio_eval_manifest=args.shio_eval_manifest,
                shio_eval_path=args.shio_eval_path,
                require_disjoint_inputs=args.require_disjoint_inputs,
                max_total_bytes=args.max_total_bytes,
                max_rows=args.max_rows,
            )
        else:
            receipt = verify_shio_jsonl_disjoint(
                args.check_shio_disjoint,
                manifest_path=args.shio_eval_manifest,
                eval_path=args.shio_eval_path,
                receipt_out=args.shio_disjoint_receipt_out,
                allowed_root=args.allowed_root,
                require_disjoint_inputs=args.require_disjoint_inputs,
                only_shio_rows=args.only_shio_rows,
                max_total_bytes=args.max_total_bytes,
                max_rows=args.max_rows,
            )
    except (ShioDisjointError, SftReserveKeyError, ValueError, UnicodeDecodeError) as exc:
        # Emit strictly content-free diagnostics (never print raw row/command samples).
        print(
            json.dumps(
                {"outcome": "fail", "disjoint": False, "error_kind": type(exc).__name__},
                sort_keys=True,
                allow_nan=False,
            )
        )
        return 1
    print(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
