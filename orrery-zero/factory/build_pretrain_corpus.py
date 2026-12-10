"""Build Orrery-Zero permissive pretraining corpus shards and manifest (B8).

Consumes strictly verified human-authored permissive code/documentation sources
by default (``--allow-llm-generated-seeds`` defaults to ``False``):
  - ``foundation-03/release-004`` (never superseded ``release-001..003``)
  - permissive library documents from ``cpt-v2`` (excluding ``bigcode-code-blocks``)

Performs global exact SHA-256 and Python AST deduplication, holds out the
validation set strictly by normalized source-repository module family (zero
family or AST overlap with training), decontaminates against all 38+ eval suites,
tokenizes into native format-2 uint16 shards with ``tok32k_code_v2``, validates
via ``orrery.data_pipeline.verify_manifest`` + ``PinnedShardLoader``, and writes
``heldout_repo_split.jsonl`` + ``PRETRAIN-CORPUS-MANIFEST.json``.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import random
import re
import shutil
import warnings
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from transformers import PreTrainedTokenizerFast

from orrery.artifact_paths import default_work_root, portable_path
from orrery.data_pipeline import (
    MANIFEST_FORMAT_VERSION_SHARDED,
    PinnedShardLoader,
    compute_file_sha256,
    compute_tokenizer_sha256,
    encode_literal_batch,
    relative_tokenizer_dir,
    verify_manifest,
)
from orrery.train_lm import legacy_tokenizer_problems

_SCRATCH_DIR = Path(os.environ.get("ORRERY_EVAL_SCRATCH_ROOT") or (Path.home() / "orrery-scratch"))
DEFAULT_FOUNDATION_R004 = _SCRATCH_DIR / "data" / "foundation-03" / "release-004"
# The CPT corpus has no built-in location: pass --cpt-dir (or ORRERY_CPT_V2_DIR), or opt out with --no-cpt.
CPT_V2_DIR_ENV = "ORRERY_CPT_V2_DIR"

_FORBIDDEN_RELEASES = ("release-001", "release-002", "release-003")

_LICENSE_BY_REPO: dict[str, str] = {
    "attrs": "MIT",
    "boost-geometry": "BSL-1.0 / MIT",
    "boost-math": "BSL-1.0 / MIT",
    "cpython": "PSF-2.0",
    "einops": "MIT",
    "more-itertools": "MIT",
    "mpmath": "BSD-3-Clause",
    "networkx": "BSD-3-Clause",
    "nltk": "Apache-2.0",
    "numpy": "BSD-3-Clause (with retained 0BSD/MIT/Zlib/CC0 notices)",
    "pandas": "BSD-3-Clause",
    "pygments": "BSD-2-Clause",
    "pyyaml": "MIT",
    "scikit-image": "BSD-3-Clause / MIT",
    "scikit-learn": "BSD-3-Clause",
    "scipy": "BSD-3-Clause",
    "seaborn": "BSD-3-Clause",
    "sortedcontainers": "Apache-2.0",
    "spacy": "MIT",
    "statsmodels": "BSD-3-Clause",
    "sympy": "BSD-3-Clause / MIT",
    "torch": "BSD-3-Clause (with retained Apache-2.0/BSL-1.0/MIT notices)",
    "transformers": "Apache-2.0",
    "xarray": "Apache-2.0",
    "bigcode-code-blocks": "ODC-By-1.0 (LLM-generated; opt-in only)",
}


def canon_repo_name(source: str) -> str:
    """Normalize package/repo identifier by stripping version suffixes."""
    low = str(source or "unknown").strip().lower()
    if low == "bigcode-code-blocks":
        return low
    repo = re.sub(r"-(?:boost-)?v?\d+\.\d+.*$", "", low)
    return repo or low


def canon_module_family(source: str, group: str, doc_id: str) -> str:
    """Normalize (repo, module/group family) so split boundaries hold across corpora."""
    repo = canon_repo_name(source)
    g = str(group or "").replace("\\", "/").strip("/").lower()
    if not g and ":" in str(doc_id or ""):
        g = str(doc_id).split(":", 1)[1].replace("\\", "/").strip("/").lower()
    return f"{repo}::{g or repo}"


# --------------------------------------------------------------------------------------
# v2 corpus helpers (all pure functions; opt-in via build_pretrain_corpus kwargs / CLI flags)
# --------------------------------------------------------------------------------------

MIN_SUBSTANTIVE_LINE_CHARS = 8
NEAR_DUP_LINE_FRACTION = 0.8
SPLIT_BY_CHOICES = ("module_family", "repo")
BUDGET_EPOCH_FACTOR = 4


def substantive_lines(text: str) -> list[str]:
    """Stripped lines with len >= 8 that contain at least one alphanumeric character."""
    out: list[str] = []
    for ln in text.splitlines():
        t = ln.strip()
        if len(t) >= MIN_SUBSTANTIVE_LINE_CHARS and any(ch.isalnum() for ch in t):
            out.append(t)
    return out


def line_overlap_fraction(lines: Sequence[str], known: "set[str] | set[int]") -> float:
    """Fraction of ``lines`` present in ``known`` (0.0 when there are no lines)."""
    if not lines:
        return 0.0
    hit = sum(1 for ln in lines if ln in known)
    return hit / len(lines)


def parse_source_version(source: str) -> tuple[int, ...]:
    """Numeric version tuple parsed from a source name (``numpy-2.5.5`` -> (2, 5, 5)); () if none."""
    m = re.search(r"-(?:boost-)?v?(\d+(?:\.\d+)+)", str(source or ""), flags=re.IGNORECASE)
    if not m:
        return ()
    return tuple(int(x) for x in m.group(1).split("."))


def newest_first_key(doc: dict[str, Any]) -> tuple[Any, ...]:
    """Deterministic order: repo name, newest version first, then doc id, then source."""
    version = parse_source_version(doc.get("source", ""))
    return (doc.get("repo", ""), tuple(-v for v in version) if version else (1,), doc.get("id", ""), doc.get("source", ""))


def near_dup_filter(
    docs: Sequence[dict[str, Any]],
    *,
    threshold: float = NEAR_DUP_LINE_FRACTION,
    seed_lines: Iterable[str] = (),
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Drop docs whose substantive lines are >= ``threshold`` already present in previously kept docs.

    Documents are processed in ``newest_first_key`` order (so the newest version of a repo is kept and
    older near-copies are dropped). ``seed_lines`` (e.g. held-out lines) count as already seen but the
    seed docs themselves are never returned. Lines of dropped docs are not added to the seen set.
    Returns (kept docs in processing order, stats).
    """
    seen: set[str] = set(seed_lines)
    kept: list[dict[str, Any]] = []
    dropped_docs = 0
    dropped_chars = 0
    dropped_by_repo: dict[str, int] = {}
    for doc in sorted(docs, key=newest_first_key):
        lines = substantive_lines(doc["text"])
        if lines and line_overlap_fraction(lines, seen) >= threshold:
            dropped_docs += 1
            dropped_chars += len(doc["text"])
            dropped_by_repo[doc.get("repo", "")] = dropped_by_repo.get(doc.get("repo", ""), 0) + 1
            continue
        seen.update(lines)
        kept.append(doc)
    stats = {
        "enabled": True,
        "threshold": threshold,
        "min_line_chars": MIN_SUBSTANTIVE_LINE_CHARS,
        "docs_in": len(docs),
        "docs_kept": len(kept),
        "docs_dropped": dropped_docs,
        "chars_dropped": dropped_chars,
        "docs_dropped_by_repo": dict(sorted(dropped_by_repo.items())),
    }
    return kept, stats


def split_rows_by_repo(
    rows: Sequence[dict[str, Any]], heldout_repos: Iterable[str]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (val_rows, train_rows) where val is every row whose canonical repo is held out."""
    held = {canon_repo_name(r) for r in heldout_repos}
    present = {r["repo"] for r in rows}
    missing = sorted(held - present)
    if missing:
        raise ValueError(f"Held-out repos not present in the sources: {missing}; available: {sorted(present)}")
    val = [r for r in rows if r["repo"] in held]
    train = [r for r in rows if r["repo"] not in held]
    return val, train


def doc_subset_key(doc_id: str) -> float:
    """Stable uniform [0, 1) key from the doc id; subset f keeps docs with key < f, so subsets are nested."""
    h = hashlib.sha256(str(doc_id).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") / float(1 << 64)


def select_subset(docs: Sequence[Any], fraction: float, id_of=lambda d: d["id"]) -> list[Any]:
    """Docs whose id-hash key is below ``fraction`` (order preserved)."""
    return [d for d in docs if doc_subset_key(id_of(d)) < fraction]


def budget_ok(total_train_tokens: int, manifest: dict[str, Any]) -> bool:
    """False when the planned training tokens exceed 4x the corpus's true unique token count."""
    unique = manifest.get("true_unique_train_tokens", manifest.get("unique_train_tokens"))
    if unique is None:
        raise KeyError("manifest has neither true_unique_train_tokens nor unique_train_tokens")
    return int(total_train_tokens) <= BUDGET_EPOCH_FACTOR * int(unique)


def _format_fraction(f: float) -> str:
    return f"{f:g}".replace(".", "p")


def _python_ast_hash(text: str) -> str | None:
    """Normalized Python AST hash for cross-corpus AST dedup (returns None if not Python)."""
    if not any(tok in text for tok in ("def ", "class ", "import ")):
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(text)
        # Strip leading module/class/function docstrings so comment/docstring-only edits still dedup.
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if (
                    node.body
                    and isinstance(node.body[0], ast.Expr)
                    and isinstance(getattr(node.body[0], "value", None), ast.Constant)
                    and isinstance(node.body[0].value.value, str)
                ):
                    node.body = node.body[1:] or [ast.Pass()]
        dumped = ast.dump(tree, annotate_fields=True, include_attributes=False)
        return hashlib.sha256(dumped.encode("utf-8")).hexdigest()
    except (SyntaxError, ValueError, TypeError):
        return None


_U16_LE = np.dtype("<u2")


def _to_u16_array(ids: "Sequence[int] | np.ndarray") -> np.ndarray:
    """Range-checked little-endian uint16 array (2 bytes per token instead of ~36 for a Python int list)."""
    if isinstance(ids, np.ndarray) and ids.dtype == _U16_LE:
        return ids
    arr = np.asarray(ids, dtype=np.int64)
    if arr.size == 0:
        return np.zeros(0, dtype=_U16_LE)
    if int(arr.min()) < 0 or int(arr.max()) > 65535:
        raise ValueError(f"Token ID out of uint16 range: min={arr.min()}, max={arr.max()}")
    return arr.astype(_U16_LE)


def _pack_u16(ids: "Sequence[int] | np.ndarray") -> bytes:
    return _to_u16_array(ids).tobytes()


def _validate_source_dir_safe(path: Path) -> None:
    resolved = Path(path).resolve()  # resolves symlinks and relative spellings
    norm = str(resolved).replace("\\", "/").lower()
    for bad in _FORBIDDEN_RELEASES:
        if any(part.lower().startswith(bad) for part in (*resolved.parts, *Path(path).parts)):
            raise ValueError(f"Refusing superseded foundation release path: {path}")
    if "opencodeinstruct" in norm or "program-foundation-03" in norm or "instruct-03" in norm:
        raise ValueError(f"Refusing LLM-generated OpenCodeInstruct source: {path}")


TAIL_ABSORB_FRACTION = 0.10


def _write_train_shards(
    out_dir: Path, pairs: Sequence[tuple[dict[str, Any], "Sequence[int] | np.ndarray"]], shard_tokens: int, doc_start: int
) -> tuple[list[dict[str, Any]], int]:
    """Write contiguous ``train_NNN.bin`` shards for ``pairs``; returns (shard records, total tokens).

    A shard that has reached ``shard_tokens`` keeps taking documents while the tokens still left are under
    ``TAIL_ABSORB_FRACTION`` of ``shard_tokens``, so the corpus never ends in a tiny stub shard.
    This applies to every mode: when the final shard would hold under that fraction, shard boundaries differ from a
    plain split at ``shard_tokens``, so a rebuild does not reproduce an older shard layout byte for byte.
    """
    records: list[dict[str, Any]] = []
    total = 0
    cursor = doc_start
    idx = 0
    # Tokens still unwritten (documents idx..end), kept as a running difference so the tail test is O(1) per
    # document without a per-document list.
    tokens_left = sum(len(ids) for _, ids in pairs)
    tail_limit = shard_tokens * TAIL_ABSORB_FRACTION
    while idx < len(pairs):
        fname = f"train_{len(records):03d}.bin"
        hasher = hashlib.sha256()
        shard_toks = 0
        shard_docs = 0
        start_doc = cursor
        with (out_dir / fname).open("wb") as sf:
            while idx < len(pairs) and (
                shard_toks < shard_tokens or shard_docs == 0 or tokens_left < tail_limit
            ):
                raw = _pack_u16(pairs[idx][1])
                sf.write(raw)
                hasher.update(raw)
                shard_toks += len(pairs[idx][1])
                tokens_left -= len(pairs[idx][1])
                shard_docs += 1
                cursor += 1
                idx += 1
        total += shard_toks
        records.append(
            {
                "filename": fname,
                "num_tokens": shard_toks,
                "num_bytes": shard_toks * 2,
                "sha256": hasher.hexdigest(),
                "doc_range": [start_doc, cursor],
                "raw_docs": shard_docs,
                "nonempty_docs": shard_docs,
            }
        )
    return records, total


_SWAP_OWNED_NAMES = ("manifest.json", "heldout_repo_split.jsonl")
# Written into every staging dir and into the old generation just before it becomes the backup. A sibling
# "<out_dir>.staging" / "<out_dir>.prev" without it was not made by this builder and is never deleted or moved.
_SWAP_MARKER = ".orrery-swap-owned"


def _swap_sibling(out_dir: Path, suffix: str) -> Path:
    base = Path(os.path.abspath(out_dir))
    if not base.name:
        raise ValueError(f"out_dir {out_dir!r} has no directory name; the staged swap needs a named directory")
    return base.with_name(base.name + suffix)


def _staging_dir(out_dir: Path) -> Path:
    return _swap_sibling(out_dir, ".staging")


def _backup_dir(out_dir: Path) -> Path:
    return _swap_sibling(out_dir, ".prev")


def _is_swap_owned(name: str) -> bool:
    """Entries that belong to a shard generation and are replaced (not carried over) by the swap."""
    return name.endswith(".bin") or name in _SWAP_OWNED_NAMES or name.startswith("subset_") or name == _SWAP_MARKER


def _mark_swap_owned(directory: Path) -> None:
    (directory / _SWAP_MARKER).write_text("created by build_pretrain_corpus.py; safe to delete", encoding="utf-8")


def _require_swap_marker(directory: Path) -> None:
    if not (directory / _SWAP_MARKER).is_file():
        raise RuntimeError(
            f"{directory} already exists but was not created by build_pretrain_corpus.py (no {_SWAP_MARKER}); "
            "refusing to delete or move it. Rename or remove it, then rerun."
        )


def _carry_over_unrelated(backup: Path, out_dir: Path) -> None:
    """Move entries that are not part of a shard generation from the old generation into ``out_dir``."""
    for entry in list(backup.iterdir()):
        if not _is_swap_owned(entry.name) and not (out_dir / entry.name).exists():
            os.replace(entry, out_dir / entry.name)


def _drop_marker(directory: Path) -> None:
    (directory / _SWAP_MARKER).unlink(missing_ok=True)


def _recover_interrupted_swap(out_dir: Path) -> None:
    """Undo what a killed earlier run left behind: a half-built staging dir, or a swap that stopped midway.

    Only directories carrying ``_SWAP_MARKER`` are touched. Unrelated files still sitting in the backup are carried
    over into ``out_dir`` before the backup is deleted, so a run killed during the carry-over loses nothing.
    """
    stage_dir = _staging_dir(out_dir)
    backup = _backup_dir(out_dir)
    if backup.exists():
        _require_swap_marker(backup)
        if out_dir.exists():
            _carry_over_unrelated(backup, out_dir)  # swap finished; only the cleanup of the old generation was cut short
            shutil.rmtree(backup)
            _drop_marker(out_dir)
        else:
            os.replace(backup, out_dir)  # swap stopped between the two renames: put the old generation back
            _drop_marker(out_dir)
    if stage_dir.exists():
        _require_swap_marker(stage_dir)
        shutil.rmtree(stage_dir)


def _swap_in_staged(stage_dir: Path, out_dir: Path) -> list[str]:
    """Replace ``out_dir`` with the verified ``stage_dir``; the old generation survives any failure before the end.

    Once ``stage_dir`` is in place the new generation is complete, so cleanup of the old one is best effort: a
    failure there (an indexer or antivirus holding a handle on Windows) is returned as warnings and the next
    run's ``_recover_interrupted_swap`` finishes it. Returns the cleanup warnings (empty on a clean swap).
    """
    backup = _backup_dir(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    had_old = out_dir.exists()
    if had_old:
        _mark_swap_owned(out_dir)
        try:
            os.replace(out_dir, backup)
        except BaseException:
            _drop_marker(out_dir)
            raise
    try:
        os.replace(stage_dir, out_dir)
    except BaseException:
        if had_old:
            os.replace(backup, out_dir)
            _drop_marker(out_dir)
        raise
    warnings_out: list[str] = []
    if had_old:
        try:
            _carry_over_unrelated(backup, out_dir)
            shutil.rmtree(backup)
        except OSError as exc:
            warnings_out.append(f"previous generation left in {backup} ({exc}); the next build finishes the cleanup")
    try:
        _drop_marker(out_dir)
    except OSError as exc:
        warnings_out.append(f"could not remove {_SWAP_MARKER} from {out_dir} ({exc})")
    return warnings_out


def build_pretrain_corpus(
    *,
    foundation_dir: Path = DEFAULT_FOUNDATION_R004,
    cpt_dir: Path | None = None,
    tokenizer_dir: Path,
    out_dir: Path,
    manifest_out: Path,
    allow_llm_generated_seeds: bool = False,
    shard_tokens: int = 8_000_000,
    min_val_tokens: int = 1_000_000,
    seed: int = 1337,
    decontaminate: bool = True,
    batch_size: int = 64,
    split_by: str = "module_family",
    heldout_repos: Sequence[str] | None = None,
    near_dup: bool = False,
    near_dup_threshold: float = NEAR_DUP_LINE_FRACTION,
    subset_fractions: Sequence[float] = (),
    planned_train_tokens: int | None = None,
) -> dict[str, Any]:
    """Deduplicate, split (module family by default, or whole repo), tokenize, shard, and verify pretrain corpus.

    The v2 options (``split_by="repo"``, ``near_dup``, ``subset_fractions``) are off by default and
    leave the original behaviour unchanged. With any of them on, ``out_dir`` must not already hold
    shards (a new shard set is required; existing sets are never overwritten).

    Everything is written to a sibling staging directory (``<out_dir>.staging``), verified there with
    ``verify_manifest`` and ``PinnedShardLoader``, and only then swapped into ``out_dir``. A failure at any
    point before the swap leaves a previous shard set in ``out_dir`` untouched. ``out_dir`` is therefore the
    shard set's own directory: unrelated files in it are carried over, but the tokenizer must not live inside it.
    The old and new shard sets coexist on disk during the swap (``out_dir`` plus its ``.prev`` backup), so peak disk
    need is about double the shard set. On Windows an open handle inside ``out_dir`` (a tee'd log, a running trainer)
    makes the swap fail only after the whole build has run; close such handles first.

    ``planned_train_tokens`` (optional) is the training budget the owner intends to spend; when given, the
    manifest records whether it fits within ``BUDGET_EPOCH_FACTOR`` epochs of the unique train tokens.
    """
    if allow_llm_generated_seeds:
        from orrery.provenance_guard import refuse_model_generated_script
        refuse_model_generated_script(
            "orrery-zero/factory/build_pretrain_corpus.py (--allow-llm-generated-seeds)",
            "bigcode/self-oss-instruct-sc2-exec-filter-50k",
        )
    if split_by not in SPLIT_BY_CHOICES:
        raise ValueError(f"split_by must be one of {SPLIT_BY_CHOICES}, got {split_by!r}")
    if split_by == "repo" and not heldout_repos:
        raise ValueError("split_by='repo' requires heldout_repos")
    for f in subset_fractions:
        if not 0.0 < float(f) < 1.0:
            raise ValueError(f"subset fraction must be in (0, 1), got {f}")
    if planned_train_tokens is not None and int(planned_train_tokens) <= 0:
        raise ValueError(f"planned_train_tokens must be positive, got {planned_train_tokens}")
    _staging_dir(out_dir)  # refuses an out_dir with no directory name before anything is touched
    out_resolved = Path(os.path.abspath(out_dir))
    tok_resolved = Path(os.path.abspath(tokenizer_dir))
    if tok_resolved == out_resolved or out_resolved in tok_resolved.parents:
        raise ValueError(f"tokenizer_dir {tokenizer_dir} must not live inside out_dir {out_dir}: out_dir is rebuilt by swap")
    v2_mode = split_by != "module_family" or near_dup or bool(subset_fractions)
    _recover_interrupted_swap(out_dir)
    if v2_mode and (out_dir / "manifest.json").exists():
        raise FileExistsError(f"v2 options require a new shard set; {out_dir} already holds a manifest.json")
    stage_dir = _staging_dir(out_dir)
    try:
        pretrain_manifest = _build_into_stage(
            stage_dir=stage_dir,
            foundation_dir=foundation_dir,
            cpt_dir=cpt_dir,
            tokenizer_dir=tokenizer_dir,
            out_dir=out_dir,
            allow_llm_generated_seeds=allow_llm_generated_seeds,
            shard_tokens=shard_tokens,
            min_val_tokens=min_val_tokens,
            seed=seed,
            decontaminate=decontaminate,
            batch_size=batch_size,
            split_by=split_by,
            heldout_repos=heldout_repos,
            near_dup=near_dup,
            near_dup_threshold=near_dup_threshold,
            subset_fractions=subset_fractions,
            planned_train_tokens=planned_train_tokens,
        )
        swap_warnings = _swap_in_staged(stage_dir, out_dir)
    except BaseException:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise
    for message in swap_warnings:
        warnings.warn(message, RuntimeWarning, stacklevel=2)
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    manifest_out.write_text(json.dumps(pretrain_manifest, indent=2) + "\n", encoding="utf-8")
    return pretrain_manifest


def _build_into_stage(
    *,
    stage_dir: Path,
    foundation_dir: Path,
    cpt_dir: Path | None,
    tokenizer_dir: Path,
    out_dir: Path,
    allow_llm_generated_seeds: bool,
    shard_tokens: int,
    min_val_tokens: int,
    seed: int,
    decontaminate: bool,
    batch_size: int,
    split_by: str,
    heldout_repos: Sequence[str] | None,
    near_dup: bool,
    near_dup_threshold: float,
    subset_fractions: Sequence[float],
    planned_train_tokens: int | None,
) -> dict[str, Any]:
    """Build one complete shard generation under ``stage_dir`` and return the pretrain manifest.

    ``out_dir`` is the directory the generation will be swapped into: it is only used for the relative paths
    written into the manifests (``stage_dir`` is its sibling, so they resolve identically after the swap).
    """
    if allow_llm_generated_seeds:
        from orrery.provenance_guard import refuse_model_generated_script
        refuse_model_generated_script(
            "orrery-zero/factory/build_pretrain_corpus.py (--allow-llm-generated-seeds)",
            "bigcode/self-oss-instruct-sc2-exec-filter-50k",
        )
    stage_dir.mkdir(parents=True)
    _mark_swap_owned(stage_dir)
    manifest_tok_dir = relative_tokenizer_dir(tokenizer_dir, out_dir)
    v2_mode = split_by != "module_family" or near_dup or bool(subset_fractions)
    _validate_source_dir_safe(foundation_dir)
    if cpt_dir is not None:
        _validate_source_dir_safe(cpt_dir)
    if not foundation_dir.is_dir():
        raise FileNotFoundError(f"Missing foundation release directory: {foundation_dir}")

    r4_train = foundation_dir / "train_documents.jsonl"
    r4_dev = foundation_dir / "dev_documents.jsonl"
    if not r4_train.is_file() or not r4_dev.is_file():
        raise FileNotFoundError(f"Expected train_documents.jsonl and dev_documents.jsonl in {foundation_dir}")

    # cpt_dir=None is the only opt-out. A configured directory must exist and hold both files, so a
    # mistyped path can never silently produce a corpus without the CPT documents.
    if cpt_dir is not None and not cpt_dir.is_dir():
        raise FileNotFoundError(f"Configured cpt_dir is missing: {cpt_dir} (pass cpt_dir=None / --no-cpt to build without CPT)")
    cpt_train = cpt_dir / "train_documents.jsonl" if cpt_dir is not None else None
    cpt_dev = cpt_dir / "dev_documents.jsonl" if cpt_dir is not None else None

    tok_json = tokenizer_dir / "tokenizer.json"
    if not tok_json.is_file():
        raise FileNotFoundError(f"Missing tokenizer.json in {tokenizer_dir}")
    fast = PreTrainedTokenizerFast.from_pretrained(tokenizer_dir)
    problems = legacy_tokenizer_problems(fast)
    if problems:
        raise RuntimeError(f"Tokenizer {tokenizer_dir} failed validation: {problems}")
    bos_id = int(fast.bos_token_id)
    eos_id = int(fast.eos_token_id)
    pad_id = int(fast.pad_token_id)
    unk_id = int(fast.unk_token_id)

    decon = None
    if decontaminate:
        from orrery.wasi_factory import OrreryZeroDecontaminator
        decon = OrreryZeroDecontaminator()

    input_jsonl_sha256: dict[str, str] = {}

    def _iter_jsonl_rows(path: Path | None, origin_label: str) -> list[dict[str, Any]]:
        if path is None:
            return []
        if not path.is_file():
            raise FileNotFoundError(f"Configured input {origin_label} is missing: {path}")
        rows: list[dict[str, Any]] = []
        digest = hashlib.sha256()
        with path.open("rb") as fh:
            for raw_line in fh:
                digest.update(raw_line)
                line = raw_line.decode("utf-8").strip()
                if not line:
                    continue
                row = json.loads(line)
                src = str(row.get("source") or "unknown")
                repo = canon_repo_name(src)
                if not allow_llm_generated_seeds and repo == "bigcode-code-blocks":
                    continue
                text = row.get("text")
                if not isinstance(text, str) or not text.strip():
                    continue
                if repo not in _LICENSE_BY_REPO:
                    raise ValueError(f"No reviewed license for source {repo!r}")
                fam = canon_module_family(src, str(row.get("group") or ""), str(row.get("id") or ""))
                rows.append(
                    {
                        "id": str(row.get("id") or ""),
                        "source": src,
                        "repo": repo,
                        "license": _LICENSE_BY_REPO[repo],
                        "group": str(row.get("group") or ""),
                        "canon_family": fam,
                        "origin": origin_label,
                        "text": text,
                    }
                )
        input_jsonl_sha256[origin_label] = digest.hexdigest()
        return rows

    raw_val = _iter_jsonl_rows(r4_dev, "foundation-03/release-004:dev") + _iter_jsonl_rows(
        cpt_dev, "cpt-v2:dev"
    )
    raw_train = _iter_jsonl_rows(r4_train, "foundation-03/release-004:train") + _iter_jsonl_rows(
        cpt_train, "cpt-v2:train"
    )

    cross_family_moved = 0
    filtered_raw_train: list[dict[str, Any]] = []
    if split_by == "repo":
        # Whole-repo held-out: every row (dev or train, any corpus) of a held-out canonical repo goes to val.
        raw_val, filtered_raw_train = split_rows_by_repo(raw_val + raw_train, heldout_repos or ())
    else:
        # Identify all held-out module families from dev inputs, and move any cross-corpus same-family rows to val.
        val_families: set[str] = {r["canon_family"] for r in raw_val}
        for r in raw_train:
            if r["canon_family"] in val_families:
                raw_val.append(r)
                cross_family_moved += 1
            else:
                filtered_raw_train.append(r)

    dedup_stats = {
        "raw_val_candidates": len(raw_val),
        "raw_train_candidates": len(filtered_raw_train),
        "cross_split_family_moves": cross_family_moved,
        "exact_sha256_dups_dropped": 0,
        "ast_dups_dropped": 0,
        "eval_decon_dropped": 0,
    }

    seen_sha: set[str] = set()
    seen_ast: set[str] = set()
    val_docs: list[dict[str, Any]] = []
    train_docs: list[dict[str, Any]] = []
    val_sha: set[str] = set()
    val_ast: set[str] = set()

    def _accept_docs(candidates: list[dict[str, Any]], target: list[dict[str, Any]], is_val: bool) -> None:
        for doc in candidates:
            text = doc["text"]
            sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if sha in seen_sha:
                dedup_stats["exact_sha256_dups_dropped"] += 1
                continue
            ast_h = _python_ast_hash(text)
            if ast_h is not None and ast_h in seen_ast:
                dedup_stats["ast_dups_dropped"] += 1
                continue
            if decon is not None and decon.check_document(doc) is not None:
                dedup_stats["eval_decon_dropped"] += 1
                continue
            seen_sha.add(sha)
            if ast_h is not None:
                seen_ast.add(ast_h)
            if is_val:
                val_sha.add(sha)
                if ast_h is not None:
                    val_ast.add(ast_h)
            doc["text_sha256"] = sha
            doc["ast_hash"] = ast_h
            target.append(doc)

    # Admit val first so any duplicate/AST match across splits stays strictly out of train.
    _accept_docs(raw_val, val_docs, is_val=True)
    _accept_docs(filtered_raw_train, train_docs, is_val=False)
    # The accepted docs are the only rows still needed; release the raw candidate lists (and their duplicates).
    del raw_val, raw_train, filtered_raw_train

    # Hard disjointness assertions across final train and val splits.
    train_families = {d["canon_family"] for d in train_docs}
    final_val_families = {d["canon_family"] for d in val_docs}
    train_sha = {d["text_sha256"] for d in train_docs}
    train_ast = {d["ast_hash"] for d in train_docs if d["ast_hash"] is not None}
    if train_families & final_val_families:
        raise ValueError("Held-out family leaked into train")
    if train_sha & val_sha:
        raise ValueError("Exact SHA-256 overlap between train and val")
    if train_ast & val_ast:
        raise ValueError("AST overlap between train and val")
    train_repos = sorted({d["repo"] for d in train_docs})
    val_repos = sorted({d["repo"] for d in val_docs})
    if split_by == "repo" and set(train_repos) & set(val_repos):
        raise ValueError("Held-out repo leaked into train")

    near_dup_stats: dict[str, Any] = {"enabled": False}
    train_docs_pre_near_dup = len(train_docs)
    if near_dup:
        val_line_seed: set[str] = set()
        for d in val_docs:
            val_line_seed.update(substantive_lines(d["text"]))
        train_docs, near_dup_stats = near_dup_filter(
            train_docs, threshold=near_dup_threshold, seed_lines=val_line_seed
        )

    # Deterministic seeded shuffle over unique train docs so each shard covers a balanced mix.
    rng = random.Random(seed)
    rng.shuffle(train_docs)

    def _encode_docs(
        docs: list[dict[str, Any]], *, keep_text: bool
    ) -> tuple[list[np.ndarray], dict[str, dict[str, Any]]]:
        """Encode ``docs`` into compact uint16 arrays. ``keep_text=False`` drops each doc's text once encoded."""
        all_ids: list[np.ndarray] = []
        per_source: dict[str, dict[str, Any]] = {}
        for i in range(0, len(docs), batch_size):
            batch = docs[i : i + batch_size]
            encoded = encode_literal_batch(fast, [d["text"] for d in batch])
            for doc, ids in zip(batch, encoded):
                full_ids = [bos_id, *ids, eos_id] if ids else []
                doc["num_tokens"] = len(full_ids)
                doc["num_chars"] = len(doc["text"])
                all_ids.append(_to_u16_array(full_ids))
                src = doc["source"]
                entry = per_source.setdefault(
                    src,
                    {
                        "repo": doc["repo"],
                        "license": doc["license"],
                        "docs": 0,
                        "chars": 0,
                        "tokens": 0,
                    },
                )
                entry["docs"] += 1
                entry["chars"] += doc["num_chars"]
                entry["tokens"] += len(full_ids)
                if not keep_text:
                    doc["text"] = ""
        return all_ids, per_source

    # Val text is written to heldout_repo_split.jsonl later; train text is never needed again after encoding.
    val_encoded, val_per_source = _encode_docs(val_docs, keep_text=True)
    train_encoded, train_per_source = _encode_docs(train_docs, keep_text=False)

    # Filter out any rare empty encodings if any occurred.
    val_pairs = [(d, ids) for d, ids in zip(val_docs, val_encoded) if ids.size]
    train_pairs = [(d, ids) for d, ids in zip(train_docs, train_encoded) if ids.size]
    del val_encoded, train_encoded
    val_docs = [d for d, _ in val_pairs]
    train_docs = [d for d, _ in train_pairs]

    # Write val.bin + heldout_repo_split.jsonl
    val_bin = stage_dir / "val.bin"
    val_hasher = hashlib.sha256()
    val_tokens = 0
    with val_bin.open("wb") as vf:
        for _, ids in val_pairs:
            raw = _pack_u16(ids)
            vf.write(raw)
            val_hasher.update(raw)
            val_tokens += len(ids)
    if val_tokens < min_val_tokens:
        raise RuntimeError(f"Validation token count {val_tokens} < min_val_tokens={min_val_tokens}")

    heldout_jsonl = stage_dir / "heldout_repo_split.jsonl"
    with heldout_jsonl.open("w", encoding="utf-8") as hf:
        for d in val_docs:
            hf.write(
                json.dumps(
                    {
                        "id": d["id"],
                        "source": d["source"],
                        "repo": d["repo"],
                        "license": d["license"],
                        "group": d["group"],
                        "canon_family": d["canon_family"],
                        "text_sha256": d["text_sha256"],
                        "num_tokens": d["num_tokens"],
                        "text": d["text"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    # Write contiguous train_000.bin, train_001.bin, ... shards.
    n_val = len(val_docs)
    n_train = len(train_docs)
    train_records, train_tokens_total = _write_train_shards(stage_dir, train_pairs, shard_tokens, n_val)

    tok_sha = compute_tokenizer_sha256(tokenizer_dir)
    shard_manifest = {
        "format_version": MANIFEST_FORMAT_VERSION_SHARDED,
        "dtype": "uint16",
        "dataset": "orrery-zero-permissive-code-v1",
        "config": "release-004+cpt-v2-permissive" if cpt_dir is not None else "release-004",
        "split": "train",
        "text_field": "text",
        "tokenizer_dir": manifest_tok_dir,
        "tokenizer_json_sha256": tok_sha,
        "vocab_size": len(fast),
        "bos_token_id": bos_id,
        "eos_token_id": eos_id,
        "pad_token_id": pad_id,
        "unk_token_id": unk_id,
        "special_token_ids": {
            "bos_token_id": bos_id,
            "eos_token_id": eos_id,
            "pad_token_id": pad_id,
            "unk_token_id": unk_id,
        },
        "doc_ranges": {
            "tokenizer_skip": [0, 0],
            "val": [0, n_val],
            "train": [n_val, n_val + n_train],
        },
        "doc_counts": {
            "tokenizer_skip": 0,
            "val_raw_docs": n_val,
            "val_nonempty_docs": n_val,
            "train_raw_docs": n_train,
            "train_nonempty_docs": n_train,
        },
        "token_counts": {
            "val": val_tokens,
            "train": train_tokens_total,
        },
        "target_train_tokens": train_tokens_total,
        "shuffle": {"seed": seed, "scope": "global_train_docs"},
        "complete": True,
        "shards": {
            "val": {
                "filename": "val.bin",
                "num_tokens": val_tokens,
                "num_bytes": val_tokens * 2,
                "sha256": val_hasher.hexdigest(),
            },
            "train_shards": train_records,
        },
    }
    shard_manifest_path = stage_dir / "manifest.json"
    shard_manifest_path.write_text(json.dumps(shard_manifest, indent=2) + "\n", encoding="utf-8")

    # Verify via official orrery.data_pipeline verifier and test reading via PinnedShardLoader!
    verified = verify_manifest(stage_dir, tokenizer_dir=tokenizer_dir)
    train_paths = [stage_dir / r["filename"] for r in train_records]
    with PinnedShardLoader(train_paths, seq_len=1024, batch_size=2, pin_memory=False, epoch_seed=seed) as loader:
        x, y = loader.next_batch("cpu")
        if x.shape != (2, 1024) or y.shape != (2, 1024):
            raise ValueError('Unexpected pinned loader batch shape')

    # Combine per-source accounting for manifest.
    all_sources = sorted(set(train_per_source) | set(val_per_source))
    per_source_report: dict[str, Any] = {}
    for src in all_sources:
        tr_e = train_per_source.get(src, {})
        va_e = val_per_source.get(src, {})
        repo = (tr_e or va_e).get("repo", canon_repo_name(src))
        lic = (tr_e or va_e)["license"]
        per_source_report[src] = {
            "repo": repo,
            "license": lic,
            "train_unique_docs": tr_e.get("docs", 0),
            "train_unique_chars": tr_e.get("chars", 0),
            "train_unique_tokens": tr_e.get("tokens", 0),
            "val_unique_docs": va_e.get("docs", 0),
            "val_unique_chars": va_e.get("chars", 0),
            "val_unique_tokens": va_e.get("tokens", 0),
        }

    total_train_chars = sum(d["num_chars"] for d in train_docs)
    total_val_chars = sum(len(d["text"]) for d in val_docs)
    pretrain_manifest = {
        "schema_version": 1,
        "allow_llm_generated_seeds": allow_llm_generated_seeds,
        "input_jsonl_sha256": input_jsonl_sha256,
        "sources_configured": {
            "foundation_dir": portable_path(foundation_dir, out_dir),
            "cpt_dir": portable_path(cpt_dir, out_dir) if cpt_dir is not None else None,
            "excluded_releases": list(_FORBIDDEN_RELEASES),
            "excluded_llm_sources_by_default": [
                "bigcode/self-oss-instruct-sc2-exec-filter-50k (bigcode-code-blocks)",
                "nvidia/OpenCodeInstruct",
            ],
        },
        "tokenizer_dir": portable_path(tokenizer_dir, out_dir),
        "tokenizer_json_sha256": tok_sha,
        "shards_dir": portable_path(out_dir, out_dir),
        "shard_manifest_sha256": compute_file_sha256(shard_manifest_path),
        "heldout_repo_split_jsonl": portable_path(out_dir / heldout_jsonl.name, out_dir),
        "heldout_repo_split_sha256": compute_file_sha256(heldout_jsonl),
        "format_version": int(verified["format_version"]),
        "num_train_shards": len(train_records),
        "unique_train_docs": n_train,
        "unique_train_chars": total_train_chars,
        "unique_train_tokens": train_tokens_total,
        "unique_val_docs": n_val,
        "unique_val_chars": total_val_chars,
        "unique_val_tokens": val_tokens,
        "max_recommended_budget_tokens": BUDGET_EPOCH_FACTOR * train_tokens_total,
        "dedup_method": ["exact_sha256", "python_docstring_stripped_ast_sha256"]
        + (["near_dup_substantive_lines"] if near_dup else []),
        "dedup_stats": dedup_stats,
        "split_policy": (
            "disjoint_normalized_repo_module_family" if split_by == "module_family" else "disjoint_whole_repo"
        ),
        "split_disjointness": {
            "train_families": len(train_families),
            "val_families": len(final_val_families),
            "family_overlap": len(train_families & final_val_families),
            "sha256_overlap": len(train_sha & val_sha),
            "ast_overlap": len(train_ast & val_ast),
        },
        "eval_decontamination_enabled": decontaminate,
        "per_source": per_source_report,
    }
    if v2_mode:
        pretrain_manifest["split_by"] = split_by
        pretrain_manifest["repos_by_split"] = {"train": train_repos, "val": val_repos}
        pretrain_manifest["split_disjointness"]["repo_overlap"] = len(set(train_repos) & set(val_repos))
        pretrain_manifest["near_dup"] = {
            **near_dup_stats,
            "train_docs_before": train_docs_pre_near_dup,
            "train_docs_after": n_train,
        }
        # Docs are unique by exact SHA-256 and AST hash, plus near-dup line overlap only when it was enabled
        # (see "unique_by"); the written train token count is the unique count under exactly those methods.
        pretrain_manifest["true_unique_train_tokens"] = train_tokens_total
        pretrain_manifest["unique_by"] = ["exact_sha256", "python_docstring_stripped_ast_sha256"] + (
            ["near_dup_substantive_lines"] if near_dup else []
        )
        pretrain_manifest["budget_epoch_factor"] = BUDGET_EPOCH_FACTOR
        subsets_report: dict[str, Any] = {}
        for frac in sorted(float(f) for f in subset_fractions):
            sub_dir = stage_dir / f"subset_{_format_fraction(frac)}"
            sub_dir.mkdir(parents=True, exist_ok=True)
            sub_pairs = [(d, ids) for d, ids in train_pairs if doc_subset_key(d["id"]) < frac]
            shutil.copyfile(val_bin, sub_dir / "val.bin")
            sub_records, sub_tokens = _write_train_shards(sub_dir, sub_pairs, shard_tokens, n_val)
            sub_manifest = dict(shard_manifest)
            sub_manifest["tokenizer_dir"] = relative_tokenizer_dir(tokenizer_dir, sub_dir)
            sub_manifest["doc_ranges"] = {
                "tokenizer_skip": [0, 0],
                "val": [0, n_val],
                "train": [n_val, n_val + len(sub_pairs)],
            }
            sub_manifest["doc_counts"] = {
                **shard_manifest["doc_counts"],
                "train_raw_docs": len(sub_pairs),
                "train_nonempty_docs": len(sub_pairs),
            }
            sub_manifest["token_counts"] = {"val": val_tokens, "train": sub_tokens}
            sub_manifest["target_train_tokens"] = sub_tokens
            sub_manifest["shards"] = {"val": shard_manifest["shards"]["val"], "train_shards": sub_records}
            (sub_dir / "manifest.json").write_text(json.dumps(sub_manifest, indent=2) + "\n", encoding="utf-8")
            verify_manifest(sub_dir, tokenizer_dir=tokenizer_dir)
            subsets_report[f"{frac:g}"] = {
                "dir": portable_path(out_dir / sub_dir.name, out_dir),
                "docs": len(sub_pairs),
                "train_tokens": sub_tokens,
                "num_train_shards": len(sub_records),
                "key": "sha256(doc_id)[:8]/2^64 < fraction (nested)",
            }
        pretrain_manifest["subsets"] = subsets_report

    # Budget fit is only meaningful against a real planned budget: against the corpus's own 4x ceiling it would
    # be a tautology, so it is recorded (in every split mode) only when the owner supplies planned_train_tokens.
    # budget_ok reads true_unique_train_tokens in v2 mode and falls back to unique_train_tokens otherwise.
    if planned_train_tokens is not None:
        pretrain_manifest["planned_train_tokens"] = int(planned_train_tokens)
        pretrain_manifest["budget_ok_for_planned_tokens"] = budget_ok(int(planned_train_tokens), pretrain_manifest)

    return pretrain_manifest


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build Orrery-Zero permissive pretraining shards (B8).")
    p.add_argument("--work-root", type=Path, default=None, help="external work root for default tokenizer/out dirs")
    p.add_argument("--foundation-dir", type=Path, default=DEFAULT_FOUNDATION_R004)
    p.add_argument("--cpt-dir", type=Path, default=None, help=f"CPT corpus directory (or set {CPT_V2_DIR_ENV})")
    p.add_argument("--no-cpt", action="store_true", default=False, help="build without the CPT corpus (explicit opt-out)")
    p.add_argument("--tokenizer-dir", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument(
        "--manifest-out",
        type=Path,
        default=None,
        help="Default: factory/PRETRAIN-CORPUS-MANIFEST.json, or <out-dir>/PRETRAIN-CORPUS-MANIFEST.json when any v2 option is used",
    )
    p.add_argument("--allow-llm-generated-seeds", action="store_true", default=False)
    p.add_argument("--shard-tokens", type=int, default=8_000_000)
    p.add_argument("--min-val-tokens", type=int, default=1_000_000)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--no-decontaminate", action="store_true", default=False)
    p.add_argument("--split-by", choices=SPLIT_BY_CHOICES, default="module_family")
    p.add_argument(
        "--heldout-repos",
        type=str,
        default=None,
        help="Comma-separated canonical repo names held out whole (required with --split-by repo)",
    )
    p.add_argument("--near-dup-filter", action="store_true", default=False)
    p.add_argument("--near-dup-threshold", type=float, default=NEAR_DUP_LINE_FRACTION)
    p.add_argument(
        "--subset-fractions",
        type=str,
        default="",
        help="Comma-separated fractions in (0,1), e.g. 0.25,0.5; writes nested subset shard sets under out-dir",
    )
    p.add_argument(
        "--planned-train-tokens",
        type=int,
        default=None,
        help="Training tokens you intend to spend; the manifest then records whether that fits within 4 epochs of the unique tokens",
    )
    args = p.parse_args(argv)
    if args.no_cpt:
        if args.cpt_dir is not None:
            p.error("--no-cpt and --cpt-dir are mutually exclusive")
    elif args.cpt_dir is None:
        env_cpt = os.environ.get(CPT_V2_DIR_ENV)
        if not env_cpt:
            p.error(f"specify --cpt-dir (or set {CPT_V2_DIR_ENV}), or pass --no-cpt to build without CPT")
        args.cpt_dir = Path(env_cpt)
    if args.tokenizer_dir is None or args.out_dir is None:
        work_default = default_work_root(args.work_root)
        if args.tokenizer_dir is None:
            args.tokenizer_dir = work_default / "orrery-zero" / "tokenizer" / "tok32k_code_v2"
        if args.out_dir is None:
            args.out_dir = work_default / "orrery-zero" / "pretrain_shards"
    return args


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    fractions = tuple(float(x) for x in args.subset_fractions.split(",") if x.strip())
    heldout = tuple(canon_repo_name(x) for x in args.heldout_repos.split(",") if x.strip()) if args.heldout_repos else None
    v2_mode = args.split_by != "module_family" or args.near_dup_filter or bool(fractions)
    if args.manifest_out is None:
        args.manifest_out = (
            args.out_dir / "PRETRAIN-CORPUS-MANIFEST.json"
            if v2_mode
            else Path(__file__).resolve().parent / "PRETRAIN-CORPUS-MANIFEST.json"
        )
    m = build_pretrain_corpus(
        foundation_dir=args.foundation_dir,
        cpt_dir=args.cpt_dir,
        tokenizer_dir=args.tokenizer_dir,
        out_dir=args.out_dir,
        manifest_out=args.manifest_out,
        allow_llm_generated_seeds=args.allow_llm_generated_seeds,
        shard_tokens=args.shard_tokens,
        min_val_tokens=args.min_val_tokens,
        seed=args.seed,
        decontaminate=not args.no_decontaminate,
        split_by=args.split_by,
        heldout_repos=heldout,
        near_dup=args.near_dup_filter,
        near_dup_threshold=args.near_dup_threshold,
        subset_fractions=fractions,
        planned_train_tokens=args.planned_train_tokens,
    )
    print(json.dumps({
        "allow_llm_generated_seeds": m["allow_llm_generated_seeds"],
        "format_version": m["format_version"],
        "num_train_shards": m["num_train_shards"],
        "unique_train_docs": m["unique_train_docs"],
        "unique_train_tokens": m["unique_train_tokens"],
        "unique_val_docs": m["unique_val_docs"],
        "unique_val_tokens": m["unique_val_tokens"],
        "max_recommended_budget_tokens": m["max_recommended_budget_tokens"],
        "dedup_stats": m["dedup_stats"],
        "split_disjointness": m["split_disjointness"],
        **({k: m[k] for k in ("split_by", "repos_by_split", "near_dup", "true_unique_train_tokens", "unique_by", "planned_train_tokens", "budget_ok_for_planned_tokens", "subsets") if k in m}),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
