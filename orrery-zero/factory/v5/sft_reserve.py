"""G2 post-training data guards for corpus v5:

1. Deterministic ~3% SFT eval reserve (``blake2b(key) mod 100 < 3``) for Stack Exchange questions and GitHub repos
   (G2 plan section 4.4).  Excluded from pretraining shards and used only for disjoint SFT validation / evaluation.
2. ShIO train-vs-eval disjointness check: enforces that ``jragsdale1/ShIO-bash-26.1`` training configs use only the
   admitted ``GCS`` / ``UCS`` configs (owner D11), never ``eval`` or ``NL2CMD``, and never overlap the pinned
   ``shio`` eval split (``data/eval/single.ndjson`` / ``shio/problems.jsonl``).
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

_SE_HOSTS = frozenset({
    "stackoverflow.com", "superuser.com", "serverfault.com",
    "askubuntu.com", "stackapps.com", "mathoverflow.net",
})
_SE_Q_PATH = re.compile(r"^/(?:questions|q)/([0-9]+)(?:/|$)")
_GH_REPO_RE = re.compile(r"^([A-Za-z0-9_.\-]+)/([A-Za-z0-9_.\-]+)(?:/|$)")
_FOLD_RE = re.compile(r"[^a-z0-9]+")
_GH_SOURCE_MARKERS = ("github", "commitpack", "starcoder", "thestack", "stackv2", "stackv3")

_DEFAULT_PUBLIC_EVAL_MANIFEST = (
    Path(__file__).resolve().parent.parent / "import_external" / "config" / "public_eval_manifest.json"
)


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
    return host in _SE_HOSTS or host.endswith(".stackexchange.com")


def stackexchange_reserve_key(
    *,
    url: Optional[str] = None,
    question_id: Optional[Any] = None,
    site: Optional[str] = None,
    doc_id: Optional[str] = None,
    source_id: Optional[str] = None,
) -> Optional[str]:
    """Canonical reserve key ``se:<host>/<qid>`` (or ``se:<id>``) for a Stack Exchange question."""
    if isinstance(url, str) and url.strip():
        parts = urlsplit(url.strip())
        host = (parts.hostname or "").lower().removeprefix("www.")
        if _is_se_host(host):
            m = _SE_Q_PATH.match(parts.path or "")
            if m:
                return f"se:{host}/{m.group(1)}"
    if question_id is not None and str(question_id).strip():
        qid = str(question_id).strip()
        if isinstance(site, str) and site.strip():
            site_norm = site.strip().lower().removeprefix("www.")
            return f"se:{site_norm}/{qid}"
        return f"se:{qid}"
    if isinstance(doc_id, str) and doc_id.strip():
        raw = doc_id.strip()
        if isinstance(source_id, str) and source_id and raw.startswith(f"{source_id}/"):
            raw = raw[len(source_id) + 1:]
        if raw:
            return f"se:{raw}"
    return None


def _normalize_github_repo(value: str) -> Optional[str]:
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
        for prefix in ("www.github.com/", "github.com/"):
            if s.lower().startswith(prefix):
                s = s[len(prefix):]
                break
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
    doc_id: Optional[str] = None,
    source_id: Optional[str] = None,
) -> Optional[str]:
    """Canonical reserve key ``gh:<owner>/<repo>`` (or ``gh_id:<id>``) for a GitHub repository/record."""
    if isinstance(repo, str) and repo.strip():
        norm = _normalize_github_repo(repo)
        if norm is not None:
            return norm
    if isinstance(url, str) and url.strip():
        norm = _normalize_github_repo(url)
        if norm is not None:
            return norm
    if isinstance(doc_id, str) and doc_id.strip():
        raw = doc_id.strip()
        if isinstance(source_id, str) and source_id and raw.startswith(f"{source_id}/"):
            raw = raw[len(source_id) + 1:]
        if raw:
            norm = _normalize_github_repo(raw)
            return norm if norm is not None else f"gh_id:{raw}"
    return None


def extract_reserve_key(record: Mapping[str, Any], *, dataset_id: Optional[str] = None) -> Optional[str]:
    """Return the canonical SFT reserve key for a Stack Exchange or GitHub record, else ``None``.

    Both pretraining and SFT records from the same SE question or GitHub repo normalize to the same key so the
    ~3% holdout bucket is strictly disjoint between pretraining shards and SFT evaluation.
    """
    explicit = record.get("sft_reserve_key")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()

    url = record.get("url") if isinstance(record.get("url"), str) else None
    source_id = record.get("source_id") if isinstance(record.get("source_id"), str) else None
    doc_id = record.get("doc_id") if isinstance(record.get("doc_id"), str) else None

    # 1. Explicit Stack Exchange URL or structured question fields
    if url:
        se_url_key = stackexchange_reserve_key(url=url)
        if se_url_key is not None:
            return se_url_key
    qid = record.get("question_id") if record.get("question_id") is not None else record.get("qid")
    if qid is not None:
        return stackexchange_reserve_key(
            question_id=qid,
            site=record.get("site") if isinstance(record.get("site"), str) else None,
        )

    # 2. Explicit GitHub repo field or GitHub URL
    for field in ("repo", "repo_name", "repository"):
        val = record.get(field)
        if isinstance(val, str) and val.strip():
            gh_key = github_reserve_key(repo=val)
            if gh_key is not None:
                return gh_key
    if url:
        gh_url_key = github_reserve_key(url=url)
        if gh_url_key is not None:
            return gh_url_key

    # 3. Source-identity fallback for Stack Exchange / GitHub datasets without URLs
    ident = _fold(f"{source_id or ''} {dataset_id or ''}")
    if "stackexchange" in ident:
        return stackexchange_reserve_key(doc_id=doc_id, source_id=source_id)
    if any(marker in ident for marker in _GH_SOURCE_MARKERS):
        return github_reserve_key(doc_id=doc_id, source_id=source_id)
    return None


def record_is_sft_reserved(
    record: Mapping[str, Any],
    *,
    reserve_pct: int = DEFAULT_RESERVE_PCT,
    buckets: int = DEFAULT_RESERVE_BUCKETS,
    dataset_id: Optional[str] = None,
) -> bool:
    """True when ``record`` belongs to a Stack Exchange / GitHub source and falls in the SFT eval reserve."""
    if isinstance(buckets, bool) or not isinstance(buckets, int) or buckets < 1:
        raise ValueError(f"buckets must be an integer >= 1, got {buckets!r}")
    _validate_int_range(reserve_pct, "reserve_pct", 0, buckets)
    if reserve_pct == 0:
        return False
    key = extract_reserve_key(record, dataset_id=dataset_id)
    if key is None:
        return False
    return is_sft_reserved(key, reserve_pct=reserve_pct, buckets=buckets)


def partition_sft_records(
    records: Iterable[Mapping[str, Any]],
    *,
    reserve_pct: int = DEFAULT_RESERVE_PCT,
    buckets: int = DEFAULT_RESERVE_BUCKETS,
    dataset_id: Optional[str] = None,
) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    """Deterministically split records into ``(train_pool, eval_holdout)`` by the SFT reserve hash bucket."""
    if isinstance(buckets, bool) or not isinstance(buckets, int) or buckets < 1:
        raise ValueError(f"buckets must be an integer >= 1, got {buckets!r}")
    _validate_int_range(reserve_pct, "reserve_pct", 0, buckets)
    train_pool: list[Mapping[str, Any]] = []
    eval_holdout: list[Mapping[str, Any]] = []
    for rec in records:
        if record_is_sft_reserved(rec, reserve_pct=reserve_pct, buckets=buckets, dataset_id=dataset_id):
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
        tokens = _path_tokens(g_norm)
        if any(bad in tokens for bad in SHIO_FORBIDDEN_CONFIGS):
            raise ShioDisjointError(
                f"ShIO training glob {g!r} references forbidden config/split (only {sorted(SHIO_ALLOWED_TRAIN_CONFIGS)} allowed)"
            )
        for ef in eval_files:
            if fnmatch.fnmatchcase(ef, g_norm) or fnmatch.fnmatchcase(ef.lower(), g_low):
                raise ShioDisjointError(
                    f"ShIO training glob {g!r} matches pinned shio eval file {ef!r}"
                )
        # Fail closed against broad catch-all globs (e.g. "*.ndjson", "data/*/*.ndjson") that do not explicitly
        # scope to an admitted training config (gcs / ucs).
        if not any(cfg in tokens for cfg in SHIO_ALLOWED_TRAIN_CONFIGS):
            raise ShioDisjointError(
                f"ShIO training glob {g!r} must explicitly scope to an admitted train config "
                f"{sorted(SHIO_ALLOWED_TRAIN_CONFIGS)} so eval/NL2CMD files cannot match"
            )

    for pf in planned_files:
        pf_norm = str(pf).replace("\\", "/").strip()
        pf_low = pf_norm.lower()
        tokens = _path_tokens(pf_norm)
        if pf_low in eval_lower or pf_low.startswith("data/eval/") or any(bad in tokens for bad in SHIO_FORBIDDEN_CONFIGS):
            raise ShioDisjointError(f"ShIO planned training file {pf!r} overlaps the shio eval/forbidden split")
        if not any(cfg in tokens for cfg in SHIO_ALLOWED_TRAIN_CONFIGS):
            raise ShioDisjointError(
                f"ShIO planned training file {pf!r} is not under an admitted train config "
                f"{sorted(SHIO_ALLOWED_TRAIN_CONFIGS)}"
            )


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


def check_shio_rows_disjoint(
    train_rows: Iterable[Mapping[str, Any]],
    *,
    eval_path: Optional[Path | str] = None,
    eval_rows: Optional[Iterable[Mapping[str, Any]]] = None,
    verify_manifest_sha: bool = True,
    require_disjoint_inputs: bool = False,
    manifest_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Check that ShIO training rows are strictly disjoint from the pinned ``shio`` eval split (fail closed)."""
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
        for meta_key in ("config", "split", "subset", "upstream_file", "source_file"):
            mv = tr.get(meta_key)
            if isinstance(mv, str) and mv.strip():
                tokens = _path_tokens(mv)
                if any(bad in tokens for bad in SHIO_FORBIDDEN_CONFIGS):
                    raise ShioDisjointError(
                        f"ShIO training row #{n_train} carries forbidden {meta_key}={mv!r} "
                        f"(only {sorted(SHIO_ALLOWED_TRAIN_CONFIGS)} configs allowed)"
                    )
        raw_in = tr.get("input") if tr.get("input") is not None else tr.get("command", tr.get("cmd"))
        if not isinstance(raw_in, str) or not raw_in.strip():
            continue
        norm_in = _norm_shio_text(raw_in)
        has_out = "output" in tr and tr["output"] is not None
        if has_out:
            norm_out = _norm_shio_text(str(tr["output"]))
            if (norm_in, norm_out) in eval_pairs:
                pair_overlaps.append(norm_in)
            elif norm_in in eval_inputs:
                input_overlaps.append(norm_in)
        else:
            if norm_in in eval_inputs:
                pair_overlaps.append(norm_in)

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
