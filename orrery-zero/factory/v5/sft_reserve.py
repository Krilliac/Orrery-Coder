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
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_TOOL_RESP_RE = re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", re.DOTALL)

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
) -> None:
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
    _check_shio_globs_and_files(file_globs, planned_files=planned_files, manifest_path=manifest_path)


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
            for m in _TOOL_CALL_RE.finditer(content):
                try:
                    payload = json.loads(m.group(1))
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
                        rm = _TOOL_RESP_RE.search(nxt)
                        if rm:
                            resp_out = _norm_shio_text(rm.group(1))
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
