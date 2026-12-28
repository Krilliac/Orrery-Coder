"""Portable streaming knowledge and permissive GitHub pack builder for Orrery corpus v5.

Streams pinned 40-hex Hugging Face dataset revisions one shard at a time into a confined
staging folder under ``--allowed-root``, applies 24-suite held-out evaluation decontamination,
secret and home-path hygiene, and v5 licence-policy filtering, then performs a 1.01x peak-disk
one-by-one bucket shuffle into ``orrery-file-sep-v1`` (``format_version: 2``) ``uint16`` shards.

All filesystem operations are confined under ``--allowed-root`` via inline ``.startswith(root_pfx)``
sanitizer checks and ``corpus_paths.checked_path`` symlink/reparse/hardlink guards.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import fnmatch
import gzip
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import queue
import random
import re
import shutil
import stat
import sys
import threading
import time
from typing import Any, Callable, Mapping, Sequence
import urllib.parse

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parents[3]
FACTORY_DIR = Path(__file__).resolve().parents[1]
for _entry in (str(FACTORY_DIR), str(REPO_ROOT)):
    if _entry not in sys.path:
        sys.path.append(_entry)

import corpus_paths  # noqa: E402
import fetch_multilang_corpus as _fm  # noqa: E402
from orrery import artifact_paths, data_pipeline, formats  # noqa: E402
from orrery.path_confinement import (  # noqa: E402
    REPARSE_FLAG,
    assert_no_symlink_or_reparse_chain,
    reanchor_under_root,
    resolve_root_dir,
)
from v5 import licence_v5, prose_gates  # noqa: E402

FILE_SEP_ID = formats.SPECIAL_TOKEN_IDS[formats.FILE_SEP]  # 15
EOS_ID = formats.EOS_ID  # 2
PARQUET_BATCH_ROWS = 256
ENCODE_BATCH_SIZE = 512
DEFAULT_MIN_CHARS = 80
DEFAULT_MAX_PART_CHARS = 96_000
DEFAULT_MAX_DOC_BYTES = 4 * 1024 * 1024
DEFAULT_MAX_DOWNLOAD_BYTES = 4 * 1024 ** 3
DEFAULT_MIN_FREE_BYTES = 6 * 1024 ** 3
DEFAULT_SEED = 20261227
MAX_SEEN_HASHES = 10_000_000
MAX_JSONL_LINE_CHARS = 16 * 1024 * 1024

_HEX40 = re.compile(r"[0-9a-f]{40}\Z")
_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")
_REL_SLUG_RE = re.compile(r"[^A-Za-z0-9._/-]+")
_WIN_DEVICE_RE = re.compile(
    r"^(?:con|prn|aux|nul|com[0-9]|lpt[0-9]|conin\$|conout\$)(?:\.|\Z)",
    re.IGNORECASE,
)
_COPYLEFT_GNU_PHRASES: tuple[str, ...] = (
    "gnu general public license",
    "gnu affero general public license",
    "gnu lesser general public license",
)
_COPYLEFT_SPDX_TOKENS: tuple[str, ...] = (
    "gpl",
    "agpl",
    "lgpl",
    "cc-by-nc",
    "cc-by-nd",
    "cc-by-sa",
)
_WIKIMEDIA_SISTER_PROJECTS: tuple[str, ...] = (
    "wikibooks",
    "wikiversity",
    "wikisource",
    "wikivoyage",
    "wikinews",
    "wiktionary",
    "wikidata",
    "wikimedia",
)
_ALLOWED_SPECIAL_WIKIS: frozenset[str] = frozenset(
    {"specieswiki", "commonswiki", "metawiki", "wikidatawiki"}
)
_ALLOWED_WIKIMEDIA_SUBDOMAINS: frozenset[str] = frozenset(
    {"en", "www", "commons", "species", "meta"}
)

_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
_SUPPORTED_EVAL_SUFFIXES = frozenset({".jsonl", ".json", ".txt"})
_HASH_PRIME_U64 = np.uint64(0x9E3779B185EBCA87)
_EVAL_META_KEYS = frozenset(
    {
        "id",
        "task_id",
        "entry_point",
        "language",
        "lang",
        "path",
        "file",
        "filename",
        "sha256",
        "source",
        "category",
        "difficulty",
        "dataset",
        "split",
        "license",
        "schema",
        "timestamp_utc",
        "version",
        "url",
        "system",
    }
)

_ADMITTED_TEXT_DEFAULT = frozenset({"public_domain", "attribution", "permissive", "share_alike_text"})
_ADMITTED_NON_SA = frozenset({"public_domain", "attribution", "permissive"})

# Verified 40-hex revisions from committed v5 source registry entries.
WIKIPEDIA_EN_REVISION = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"
CP_LIBRETEXTS_REVISION = "70388bca52b4a93515e14b1d56618fd7944988fd"
CP_PRESSBOOKS_REVISION = "1a1d3b50d77f834370f8eb4c0d174668dd1676bb"
CP_DOAB_REVISION = "defb24ca72ef6aba6ce0228b669eec06dcfbffbc"
CP_PEPS_REVISION = "582170907dd303c207770fceacd38e6abf133edc"
CP_ARXIV_PAPERS_REVISION = "033cf7f53f9b348deec868c1a5a48484f3ee9e52"
CP_WIKIMEDIA_REVISION = "0641bb84bd9b7162bcddf8be7836822161a9a342"
CP_STACKEXCHANGE_REVISION = "c0ac7373830c688a43fc12d1988c4b19ccd884ab"


@dataclass(frozen=True)
class KnowledgeSourceConfig:
    """One pinned Hugging Face dataset source inside a knowledge or GitHub pack."""

    repo_id: str
    revision: str | None
    file_globs: tuple[str, ...]
    prefix: str
    format_kind: str = "dolma_jsonl"  # "wikipedia_parquet" | "dolma_jsonl" | "gharchive" | "commitpackft"
    content_kind: str = "text"  # "text" | "code"
    fixed_licence: str | None = None
    licence_field: str | None = "metadata.license"
    filter_mode: str = "all"  # "all" | "wikimedia_sister"
    max_files: int | None = None
    max_tokens: int | None = None
    optional_unpinned: bool = False


@dataclass(frozen=True)
class KnowledgePackPreset:
    """Configuration for one reusable knowledge or GitHub pack."""

    key: str
    out_subdir: str
    num_shards: int
    val_target_tokens: int
    default_licence_class: str
    licence_id: str
    non_sa_licence_id: str
    license_summary: str
    sources: tuple[KnowledgeSourceConfig, ...]
    min_chars: int = DEFAULT_MIN_CHARS
    max_part_chars: int = DEFAULT_MAX_PART_CHARS


KNOWLEDGE_PACK_PRESETS: dict[str, KnowledgePackPreset] = {
    "wikipedia_en_full": KnowledgePackPreset(
        key="wikipedia_en_full",
        out_subdir="wikipedia_en_full_clean",
        num_shards=64,
        val_target_tokens=4_000_000,
        default_licence_class="share_alike_text",
        licence_id="CC-BY-SA-4.0 AND GFDL-1.3",
        non_sa_licence_id="CC-BY-4.0",
        license_summary="Creative Commons Attribution-ShareAlike 4.0 International and GNU Free Documentation License 1.3 (English Wikipedia 20231101.en)",
        sources=(
            KnowledgeSourceConfig(
                repo_id="wikimedia/wikipedia",
                revision=WIKIPEDIA_EN_REVISION,
                file_globs=("20231101.en/*.parquet", "*.parquet"),
                prefix="wikipedia",
                format_kind="wikipedia_parquet",
                content_kind="text",
                fixed_licence="cc-by-sa-4.0",
                licence_field=None,
            ),
        ),
        min_chars=80,
    ),
    "open_textbooks_edu": KnowledgePackPreset(
        key="open_textbooks_edu",
        out_subdir="open_textbooks_edu_clean",
        num_shards=32,
        val_target_tokens=2_000_000,
        default_licence_class="share_alike_text",
        licence_id="CC-BY-4.0 AND CC-BY-SA-4.0 AND CC0-1.0",
        non_sa_licence_id="CC-BY-4.0 AND CC0-1.0",
        license_summary="Open textbooks and scholarly monographs (Common Pile v0.1 LibreTexts, Pressbooks, DOAB, and optional OER Commons / Public Domain Review)",
        sources=(
            KnowledgeSourceConfig(
                repo_id="common-pile/libretexts_filtered",
                revision=CP_LIBRETEXTS_REVISION,
                file_globs=("*.json.gz", "*.jsonl.gz", "*.jsonl"),
                prefix="libretexts",
            ),
            KnowledgeSourceConfig(
                repo_id="common-pile/pressbooks_filtered",
                revision=CP_PRESSBOOKS_REVISION,
                file_globs=("*.json.gz", "*.jsonl.gz", "*.jsonl"),
                prefix="pressbooks",
            ),
            KnowledgeSourceConfig(
                repo_id="common-pile/oercommons_filtered",
                revision=None,
                file_globs=("*.json.gz", "*.jsonl.gz", "*.jsonl"),
                prefix="oercommons",
                optional_unpinned=True,
            ),
            KnowledgeSourceConfig(
                repo_id="common-pile/public_domain_review_filtered",
                revision=None,
                file_globs=("*.json.gz", "*.jsonl.gz", "*.jsonl"),
                prefix="public_domain_review",
                optional_unpinned=True,
            ),
            KnowledgeSourceConfig(
                repo_id="common-pile/doab_filtered",
                revision=CP_DOAB_REVISION,
                file_globs=("*.json.gz", "*.jsonl.gz", "*.jsonl"),
                prefix="doab_books",
                max_tokens=600_000_000,
            ),
        ),
        min_chars=100,
    ),
    "peps_arxiv_science": KnowledgePackPreset(
        key="peps_arxiv_science",
        out_subdir="peps_arxiv_science_clean",
        num_shards=32,
        val_target_tokens=2_500_000,
        default_licence_class="share_alike_text",
        licence_id="CC0-1.0 AND CC-BY-4.0 AND CC-BY-SA-4.0",
        non_sa_licence_id="CC0-1.0 AND CC-BY-4.0",
        license_summary="Python Enhancement Proposals (Public Domain / CC0-1.0) and arXiv open-access scientific papers (Common Pile v0.1)",
        sources=(
            KnowledgeSourceConfig(
                repo_id="common-pile/python_enhancement_proposals_filtered",
                revision=CP_PEPS_REVISION,
                file_globs=("*.json.gz", "*.jsonl.gz", "*.jsonl"),
                prefix="python_peps",
            ),
            KnowledgeSourceConfig(
                repo_id="common-pile/arxiv_abstracts_filtered",
                revision=None,
                file_globs=("*.json.gz", "*.jsonl.gz", "*.jsonl"),
                prefix="arxiv_abstracts",
                optional_unpinned=True,
            ),
            KnowledgeSourceConfig(
                repo_id="common-pile/arxiv_papers_filtered",
                revision=CP_ARXIV_PAPERS_REVISION,
                file_globs=("*.json.gz", "*.jsonl.gz", "*.jsonl"),
                prefix="arxiv_papers",
                max_tokens=1_600_000_000,
            ),
        ),
        min_chars=100,
    ),
    "wikimedia_sister": KnowledgePackPreset(
        key="wikimedia_sister",
        out_subdir="wikimedia_sister_clean",
        num_shards=32,
        val_target_tokens=2_500_000,
        default_licence_class="share_alike_text",
        licence_id="CC-BY-SA-4.0 AND GFDL-1.3",
        non_sa_licence_id="CC-BY-4.0",
        license_summary="English Wikimedia Sister Projects (Wikibooks, Wikiversity, Wikisource, Wikivoyage, Wikinews, Wiktionary; 0% Wikipedia overlap)",
        sources=(
            KnowledgeSourceConfig(
                repo_id="common-pile/wikimedia_filtered",
                revision=CP_WIKIMEDIA_REVISION,
                file_globs=("*.json.gz", "*.jsonl.gz", "*.jsonl"),
                prefix="wikimedia_sister",
                filter_mode="wikimedia_sister",
                max_tokens=2_000_000_000,
            ),
        ),
        min_chars=100,
    ),
    "stackexchange_ubuntu_gh": KnowledgePackPreset(
        key="stackexchange_ubuntu_gh",
        out_subdir="stackexchange_ubuntu_gh_clean",
        num_shards=32,
        val_target_tokens=2_500_000,
        default_licence_class="share_alike_text",
        licence_id="CC-BY-SA-4.0 AND MIT AND Apache-2.0",
        non_sa_licence_id="MIT AND Apache-2.0 AND CC-BY-4.0",
        license_summary="Technical Q&A and systems engineering discussions (Common Pile v0.1 Stack Exchange, plus optional Ubuntu IRC and GitHub Archive)",
        sources=(
            KnowledgeSourceConfig(
                repo_id="common-pile/ubuntu_irc_filtered",
                revision=None,
                file_globs=("*.json.gz", "*.jsonl.gz", "*.jsonl"),
                prefix="ubuntu_irc",
                max_tokens=400_000_000,
                optional_unpinned=True,
            ),
            KnowledgeSourceConfig(
                repo_id="common-pile/stackexchange_filtered",
                revision=CP_STACKEXCHANGE_REVISION,
                file_globs=("*.json.gz", "*.jsonl.gz", "*.jsonl"),
                prefix="stackexchange",
                max_files=12,
                max_tokens=1_400_000_000,
            ),
            KnowledgeSourceConfig(
                repo_id="common-pile/github_archive_filtered",
                revision=None,
                file_globs=("*.json.gz", "*.jsonl.gz", "*.jsonl"),
                prefix="github_threads",
                format_kind="gharchive",
                max_files=8,
                max_tokens=900_000_000,
                optional_unpinned=True,
            ),
        ),
        min_chars=100,
    ),
    "github_archive_full": KnowledgePackPreset(
        key="github_archive_full",
        out_subdir="github_archive_full_clean",
        num_shards=64,
        val_target_tokens=3_000_000,
        default_licence_class="permissive",
        licence_id="MIT AND Apache-2.0 AND BSD-3-Clause AND CC-BY-4.0",
        non_sa_licence_id="MIT AND Apache-2.0 AND BSD-3-Clause AND CC-BY-4.0",
        license_summary="Permissively-licensed GitHub issues, pull requests, and code review threads (Common Pile v0.1 github_archive_filtered)",
        sources=(
            KnowledgeSourceConfig(
                repo_id="common-pile/github_archive_filtered",
                revision=None,
                file_globs=("*.json.gz", "*.jsonl.gz", "*.jsonl"),
                prefix="github_threads",
                format_kind="gharchive",
                content_kind="code",
            ),
        ),
        min_chars=80,
    ),
    "github_commitpackft_all": KnowledgePackPreset(
        key="github_commitpackft_all",
        out_subdir="github_commitpackft_all_clean",
        num_shards=32,
        val_target_tokens=2_000_000,
        default_licence_class="permissive",
        licence_id="MIT AND Apache-2.0 AND BSD-3-Clause AND BSD-2-Clause AND ISC",
        non_sa_licence_id="MIT AND Apache-2.0 AND BSD-3-Clause AND BSD-2-Clause AND ISC",
        license_summary="Permissive open-source commit-message-to-diff pairs (bigcode/commitpackft, copyleft excluded)",
        sources=(
            KnowledgeSourceConfig(
                repo_id="bigcode/commitpackft",
                revision=None,
                file_globs=("*.jsonl", "*.jsonl.gz", "*.json.gz"),
                prefix="github_commits",
                format_kind="commitpackft",
                content_kind="code",
                licence_field="license",
            ),
        ),
        min_chars=80,
    ),
}

DEFAULT_ALL_PACK_KEYS: tuple[str, ...] = (
    "wikipedia_en_full",
    "open_textbooks_edu",
    "peps_arxiv_science",
    "wikimedia_sister",
    "stackexchange_ubuntu_gh",
)


def _json_dumps(payload: Any, *, indent: int | None = 2, sort_keys: bool = True) -> str:
    """Serialize JSON strictly without NaN/Infinity literals (`allow_nan=False`)."""
    return json.dumps(payload, indent=indent, sort_keys=sort_keys, allow_nan=False)


def validate_hex40_revision(revision: Any, *, label: str = "revision") -> str:
    """Require an immutable 40-character lowercase hexadecimal commit SHA."""
    if not isinstance(revision, str) or _HEX40.fullmatch(revision) is None:
        raise ValueError(f"{label} must be a 40-character lowercase hex commit SHA")
    return revision


def validate_hub_filename(rel_filename: Any) -> str:
    """Validate a dataset-relative Hub filename against traversal and Windows device names."""
    if not isinstance(rel_filename, str) or not rel_filename:
        raise ValueError("invalid dataset filename")
    if "\x00" in rel_filename or "\\" in rel_filename or ":" in rel_filename:
        raise ValueError("invalid dataset filename")
    if rel_filename.startswith("/") or rel_filename.endswith("/"):
        raise ValueError("invalid dataset filename")
    parts = rel_filename.split("/")
    for part in parts:
        if (
            not part
            or part in (".", "..")
            or part.endswith((".", " "))
            or re.search(r'[<>:"\\|?*\x00-\x1f]', part)
            or PureWindowsPath(part).is_reserved()
            or _WIN_DEVICE_RE.match(part) is not None
        ):
            raise ValueError("invalid dataset filename")
    return "/".join(parts)


# ---------------------------------------------------------------------------
# Confined filesystem helpers (CodeQL StartsWithSanitizer + corpus_paths)
# ---------------------------------------------------------------------------


def _confine_path(
    candidate: Path | str,
    root_real: str,
    root_pfx: str,
    root_nc: str,
    root_pfx_nc: str,
    *,
    label: str,
    for_write: bool = False,
) -> str:
    assert_no_symlink_or_reparse_chain(candidate, label=label, allowed_root=root_real)
    cand_cased = reanchor_under_root(
        candidate,
        root_real,
        root_pfx,
        root_nc,
        root_pfx_nc,
        label=label,
        allow_root=False,
    )
    cand_abs = os.path.abspath(cand_cased)
    if not cand_abs.startswith(root_pfx):
        raise ValueError(f"{label} escapes allowed_root")
    if os.path.lexists(cand_abs):
        st = os.lstat(cand_abs)
        if stat.S_ISLNK(st.st_mode) or (int(getattr(st, "st_file_attributes", 0) or 0) & REPARSE_FLAG):
            raise ValueError(f"Refusing symlink/reparse in {label}")
        if for_write and stat.S_ISREG(st.st_mode) and int(getattr(st, "st_nlink", 1)) > 1:
            raise ValueError("corpus output is a hardlink")
    cand_real = os.path.realpath(cand_abs)
    if not cand_real.startswith(root_pfx):
        raise ValueError(f"{label} escapes allowed_root")
    corpus_paths.checked_path(Path(cand_real), for_write=for_write)
    return cand_real


def _confined_mkdir(dir_abs: str, root_pfx: str) -> None:
    cand_abs = os.path.realpath(dir_abs)
    if not cand_abs.startswith(root_pfx):
        raise ValueError("directory escapes allowed_root")
    corpus_paths.checked_path(Path(cand_abs), for_write=True)
    os.makedirs(cand_abs, exist_ok=True)


def _confined_unlink(path_abs: str, root_pfx: str) -> None:
    cand_abs = os.path.realpath(path_abs)
    if not cand_abs.startswith(root_pfx):
        raise ValueError("unlink target escapes allowed_root")
    if os.path.lexists(cand_abs):
        corpus_paths.checked_path(Path(cand_abs), for_write=True)
        os.unlink(cand_abs)


def _confined_rmtree(dir_abs: str, root_pfx: str) -> None:
    cand_abs = os.path.realpath(dir_abs)
    if not cand_abs.startswith(root_pfx):
        raise ValueError("rmtree target escapes allowed_root")
    if os.path.lexists(cand_abs):
        corpus_paths.checked_path(Path(cand_abs), for_write=True)
        for dirpath, dirnames, filenames in os.walk(cand_abs, followlinks=False):
            walk_abs = os.path.realpath(dirpath)
            if not walk_abs.startswith(root_pfx):
                raise ValueError("rmtree walk escaped allowed_root")
            for entry in (*dirnames, *filenames):
                child = os.path.abspath(os.path.join(walk_abs, entry))
                if not child.startswith(root_pfx):
                    raise ValueError("rmtree child escaped allowed_root")
                st = os.lstat(child)
                if stat.S_ISLNK(st.st_mode) or (int(getattr(st, "st_file_attributes", 0) or 0) & REPARSE_FLAG):
                    raise ValueError("corpus path contains a link or reparse point")
        shutil.rmtree(cand_abs)


def _confined_write_bytes_atomic(path_abs: str, data: bytes, root_pfx: str) -> None:
    cand_abs = os.path.realpath(path_abs)
    if not cand_abs.startswith(root_pfx):
        raise ValueError("write target escapes allowed_root")
    tmp_abs = os.path.realpath(cand_abs + ".tmp")
    if not tmp_abs.startswith(root_pfx):
        raise ValueError("temp write target escapes allowed_root")
    corpus_paths.checked_path(Path(cand_abs), for_write=True)
    corpus_paths.checked_path(Path(tmp_abs), for_write=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(tmp_abs, flags, 0o600)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
    except BaseException:
        if os.path.lexists(tmp_abs):
            os.unlink(tmp_abs)
        raise
    os.replace(tmp_abs, cand_abs)


def _confined_write_json(path_abs: str, payload: Any, root_pfx: str) -> None:
    encoded = (_json_dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    _confined_write_bytes_atomic(path_abs, encoded, root_pfx)


def _confined_write_text(path_abs: str, text: str, root_pfx: str) -> None:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    if not normalized.endswith("\n"):
        normalized += "\n"
    _confined_write_bytes_atomic(path_abs, normalized.encode("utf-8"), root_pfx)


def _confined_open_binary_write(path_abs: str, root_pfx: str) -> Any:
    cand_abs = os.path.realpath(path_abs)
    if not cand_abs.startswith(root_pfx):
        raise ValueError("binary write target escapes allowed_root")
    corpus_paths.checked_path(Path(cand_abs), for_write=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(cand_abs, flags, 0o600)
    return os.fdopen(fd, "wb")


def _confined_read_bytes(path_abs: str, root_pfx: str) -> bytes:
    cand_abs = os.path.realpath(path_abs)
    if not cand_abs.startswith(root_pfx):
        raise ValueError("read target escapes allowed_root")
    corpus_paths.checked_path(Path(cand_abs), for_write=False)
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(cand_abs, flags)
    with os.fdopen(fd, "rb") as fh:
        return fh.read()


def _confined_sha256(path_abs: str, root_pfx: str) -> str:
    cand_abs = os.path.realpath(path_abs)
    if not cand_abs.startswith(root_pfx):
        raise ValueError("hash target escapes allowed_root")
    corpus_paths.checked_path(Path(cand_abs), for_write=False)
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(cand_abs, flags)
    with os.fdopen(fd, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


# ---------------------------------------------------------------------------
# Held-out 24-suite decontamination index (zero import-time env mutation)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvalFingerprintIndex:
    """Compact held-out eval fingerprint index (exact norms + sorted uint64 13-grams + short norms)."""

    exact_norms: frozenset[str]
    ngram_hashes: np.ndarray
    short_by_prefix4: dict[int, tuple[str, ...]]
    checked_evals: tuple[str, ...]
    ngram_n: int = 13


def _norm_eval_text(text: str) -> str:
    return _WS_RE.sub(" ", text).strip().lower()


def _word_hash_u64(word: str, cache: dict[str, int]) -> int:
    hit = cache.get(word)
    if hit is None:
        hit = int.from_bytes(hashlib.blake2b(word.encode("utf-8"), digest_size=8).digest(), "little")
        if len(cache) < 250_000:
            cache[word] = hit
    return hit


def _word_ngram_hashes_u64(words: list[str], n: int, cache: dict[str, int]) -> np.ndarray:
    m = len(words)
    if m < n:
        return np.empty(0, dtype=np.uint64)
    arr = np.fromiter((_word_hash_u64(w, cache) for w in words), dtype=np.uint64, count=m)
    span = m - n + 1
    with np.errstate(over="ignore"):
        h = arr[:span].copy()
        p = _HASH_PRIME_U64
        for k in range(1, n):
            h = h * p + arr[k : span + k]
    return h


def _extract_eval_texts(value: Any, out: list[str], *, key_hint: str = "") -> None:
    if isinstance(value, str):
        if key_hint.lower() in _EVAL_META_KEYS:
            return
        stripped = value.strip()
        if len(stripped) >= 20:
            out.append(stripped)
        return
    if isinstance(value, Mapping):
        if str(value.get("role") or "").lower() == "system":
            return
        for k, v in value.items():
            _extract_eval_texts(v, out, key_hint=str(k))
        return
    if isinstance(value, list):
        for item in value:
            _extract_eval_texts(item, out, key_hint=key_hint)


def load_eval_fingerprints(
    eval_dir_abs: str,
    *,
    root_real: str,
    root_pfx: str,
    root_nc: str,
    root_pfx_nc: str,
    ngram_n: int = 13,
) -> EvalFingerprintIndex:
    """Load exact norms, 13-word n-gram hashes, and 4-word short norms from ``eval_dir_abs``."""
    eval_real = os.path.realpath(eval_dir_abs)
    if not eval_real.startswith(root_pfx):
        raise ValueError("eval_dir escapes allowed_root")
    if not os.path.exists(eval_real):
        raise FileNotFoundError("Configured eval_dir does not exist")

    eval_files: list[tuple[str, str]] = []
    if os.path.isfile(eval_real):
        ext = os.path.splitext(eval_real)[1].lower()
        if ext not in _SUPPORTED_EVAL_SUFFIXES:
            raise ValueError(f"Unsupported eval file extension {ext!r}")
        eval_files.append((eval_real, os.path.basename(eval_real)))
    elif os.path.isdir(eval_real):
        for dirpath, _dirnames, filenames in os.walk(eval_real, followlinks=False):
            walk_real = os.path.realpath(dirpath)
            if not walk_real.startswith(root_pfx):
                raise ValueError("eval_dir walk escapes allowed_root")
            for fname in sorted(filenames):
                ext = os.path.splitext(fname)[1].lower()
                if ext not in _SUPPORTED_EVAL_SUFFIXES:
                    continue
                if os.path.normcase(walk_real) == os.path.normcase(eval_real) and fname.lower() == "manifest.json":
                    continue
                cand = os.path.join(walk_real, fname)
                f_abs = _confine_path(
                    cand,
                    root_real,
                    root_pfx,
                    root_nc,
                    root_pfx_nc,
                    label="eval_file",
                    for_write=False,
                )
                rel_label = Path(os.path.relpath(f_abs, eval_real)).as_posix()
                eval_files.append((f_abs, rel_label))
        eval_files.sort(key=lambda item: item[1])
    else:
        raise FileNotFoundError("Configured eval_dir is neither a regular file nor a directory")

    if not eval_files:
        raise ValueError("Configured eval_dir contains zero supported .jsonl/.json/.txt evaluation files")

    word_cache: dict[str, int] = {}
    exact_norms: set[str] = set()
    ngram_chunks: list[np.ndarray] = []
    short_prefix_buckets: dict[int, list[str]] = {}
    checked: list[str] = []

    for f_abs, rel_label in eval_files:
        checked.append(rel_label)
        txt = _confined_read_bytes(f_abs, root_pfx).decode("utf-8", errors="replace")
        extracted: list[str] = []
        ext = os.path.splitext(f_abs)[1].lower()
        if ext == ".jsonl":
            for line_no, line in enumerate(txt.splitlines(), start=1):
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Malformed JSONL in eval suite {rel_label}:{line_no}") from exc
                _extract_eval_texts(obj, extracted)
        elif ext == ".json":
            try:
                obj = json.loads(txt)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSON in eval suite {rel_label}") from exc
            _extract_eval_texts(obj, extracted)
        else:
            if len(txt.strip()) >= 20:
                extracted.append(txt.strip())
            for line in txt.splitlines():
                if len(line.strip()) >= 24:
                    extracted.append(line.strip())

        file_hashes: list[np.ndarray] = []
        for val in extracted:
            norm = _norm_eval_text(val)
            if len(norm) >= 20:
                exact_norms.add(norm)
            words = _WORD_RE.findall(norm)
            if len(words) >= ngram_n:
                file_hashes.append(_word_ngram_hashes_u64(words, ngram_n, word_cache))
            elif len(norm) >= 40 and len(words) >= 6:
                p4 = int(_word_ngram_hashes_u64(words[:4], 4, word_cache)[0])
                bucket = short_prefix_buckets.setdefault(p4, [])
                if norm not in bucket:
                    bucket.append(norm)
        if file_hashes:
            ngram_chunks.append(np.unique(np.concatenate(file_hashes)))

    ngram_hashes = np.unique(np.concatenate(ngram_chunks)) if ngram_chunks else np.empty(0, dtype=np.uint64)
    short_by_prefix4 = {k: tuple(v) for k, v in short_prefix_buckets.items()}
    if not exact_norms and ngram_hashes.size == 0 and not short_by_prefix4:
        raise ValueError("Loaded zero usable eval fingerprints from eval_dir; refusing fail-open build")
    return EvalFingerprintIndex(
        exact_norms=frozenset(exact_norms),
        ngram_hashes=ngram_hashes,
        short_by_prefix4=short_by_prefix4,
        checked_evals=tuple(sorted(set(checked))),
        ngram_n=ngram_n,
    )


def is_contaminated_text(text: str, index: EvalFingerprintIndex, *, _cache: dict[str, int] | None = None) -> bool:
    """Return True when ``text`` matches held-out eval prompts/solutions by exact norm, short norm, or 13-gram."""
    norm = _norm_eval_text(text)
    if not norm:
        return False
    if norm in index.exact_norms:
        return True
    words = _WORD_RE.findall(norm)
    wc = _cache if _cache is not None else {}
    if index.ngram_hashes.size > 0 and len(words) >= index.ngram_n:
        q = _word_ngram_hashes_u64(words, index.ngram_n, wc)
        if q.size > 0:
            pos = np.searchsorted(index.ngram_hashes, q)
            valid = pos < index.ngram_hashes.size
            if np.any(valid) and bool(np.any(index.ngram_hashes[pos[valid]] == q[valid])):
                return True
    if index.short_by_prefix4 and len(words) >= 4:
        p4s = _word_ngram_hashes_u64(words, 4, wc)
        for h4 in p4s.tolist():
            cands = index.short_by_prefix4.get(h4)
            if cands is not None and any(sn in norm for sn in cands):
                return True
    return False


# ---------------------------------------------------------------------------
# Pure text formatting, splitting, and Wikimedia / GitHub row filters
# ---------------------------------------------------------------------------


def text_hash_u64(text: str) -> int:
    return int.from_bytes(
        hashlib.blake2b(text.encode("utf-8", errors="ignore"), digest_size=8).digest(),
        "little",
    )


def clean_slug(value: str, default: str = "article") -> str:
    cleaned = _SLUG_RE.sub("_", (value or default).strip()).strip("_")
    return cleaned[:80] or default


def clean_rel_path(value: str, default: str = "file.txt") -> str:
    cleaned = _REL_SLUG_RE.sub("_", (value or default).strip().replace("\\", "/")).strip("/")
    parts = [p for p in cleaned.split("/") if p and p not in {".", ".."}]
    if not parts:
        return default
    joined = "/".join(parts)
    return joined[-160:] if len(joined) > 160 else joined


def split_long_article(
    raw_txt: str,
    *,
    max_chars: int = DEFAULT_MAX_PART_CHARS,
    min_chars: int = DEFAULT_MIN_CHARS,
) -> list[str]:
    """Split long featured articles or books along paragraph boundaries without dropping content."""
    if max_chars < min_chars or min_chars < 1:
        raise ValueError("max_chars must be >= min_chars >= 1")
    if len(raw_txt) <= max_chars:
        return [raw_txt]
    paras = raw_txt.split("\n\n")
    parts: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for para in paras:
        p = para.strip()
        if not p:
            continue
        if len(p) > max_chars:
            if cur:
                parts.append("\n\n".join(cur))
                cur.clear()
                cur_len = 0
            for off in range(0, len(p), max_chars):
                chunk = p[off : off + max_chars].strip()
                if len(chunk) >= min_chars:
                    parts.append(chunk)
            continue
        add_len = len(p) + (2 if cur else 0)
        if cur and (cur_len + add_len > max_chars):
            parts.append("\n\n".join(cur))
            cur = [p]
            cur_len = len(p)
        else:
            cur.append(p)
            cur_len += add_len
    if cur:
        tail = "\n\n".join(cur)
        if parts and len(tail) < min_chars and (len(parts[-1]) + 2 + len(tail) <= max_chars + 8192):
            parts[-1] = parts[-1] + "\n\n" + tail
        elif len(tail) >= min_chars:
            parts.append(tail)
    return parts


def has_copyleft_header(text: str) -> bool:
    """Detect GNU GPL/AGPL/LGPL or copyleft/NC/ND SPDX identifiers in linear O(N) time without regex."""
    if not text:
        return False
    lowered = text.lower()
    for raw_line in lowered.splitlines():
        idx = raw_line.find("spdx-license-identifier")
        if idx >= 0:
            after = raw_line[idx + len("spdx-license-identifier") :].lstrip()
            if after.startswith(":"):
                rhs = after[1:]
                if any(tok in rhs for tok in _COPYLEFT_SPDX_TOKENS):
                    return True
    collapsed = " ".join(lowered.split())
    return any(phrase in collapsed for phrase in _COPYLEFT_GNU_PHRASES)


def accept_wikimedia_sister_row(row: Mapping[str, Any]) -> tuple[bool, str]:
    """Keep English Wikimedia sister projects; exclude 100% of Wikipedia documents and foreign hosts."""
    meta = row.get("metadata") if isinstance(row.get("metadata"), Mapping) else {}
    source_val = str(row.get("source") or "").strip().lower()
    wiki_val = str(meta.get("wiki") or row.get("wiki") or "").strip().lower()
    raw_url = str(meta.get("url") or row.get("url") or "").strip()

    if "wikipedia" in source_val or "wikipedia" in wiki_val:
        return False, ""
    if wiki_val and not (wiki_val.startswith("en") or wiki_val in _ALLOWED_SPECIAL_WIKIS):
        return False, ""
    if wiki_val.endswith("wiki") and wiki_val not in _ALLOWED_SPECIAL_WIKIS and not any(
        proj in wiki_val for proj in _WIKIMEDIA_SISTER_PROJECTS
    ):
        return False, ""

    if raw_url:
        parsed = urllib.parse.urlsplit(raw_url)
        if parsed.scheme.lower() not in {"http", "https"}:
            return False, ""
        if parsed.username is not None or parsed.password is not None:
            return False, ""
        host = (parsed.hostname or "").lower().strip(".")
        if not host or host == "wikipedia.org" or host.endswith(".wikipedia.org"):
            return False, ""
        for proj in _WIKIMEDIA_SISTER_PROJECTS:
            domain = f"{proj}.org"
            if host == domain or host.endswith("." + domain):
                first_lbl = host.split(".")[0]
                allowed_subs = (
                    _ALLOWED_WIKIMEDIA_SUBDOMAINS | {proj}
                    if proj == "wikimedia"
                    else {"en", "www", proj}
                )
                if first_lbl not in allowed_subs:
                    return False, ""
                return True, ("wikimedia_sister" if proj == "wikimedia" else proj)
        return False, ""

    for proj in _WIKIMEDIA_SISTER_PROJECTS[:-1]:
        if proj in wiki_val or proj in source_val:
            return True, proj
    if wiki_val in _ALLOWED_SPECIAL_WIKIS or (source_val == "wikimedia" and wiki_val.startswith("en")):
        return True, "wikimedia_sister"
    return False, ""


def _extract_dotted(row: Mapping[str, Any], dotted: str) -> Any:
    cur: Any = row
    for seg in dotted.split("."):
        if not isinstance(cur, Mapping):
            return None
        cur = cur.get(seg)
    return cur


# ---------------------------------------------------------------------------
# Hub listing, redirect-safe downloading, and bounded Parquet / JSONL readers
# ---------------------------------------------------------------------------

ListerFn = Callable[[str, str], Sequence[str]]
FetcherFn = Callable[[str, str, str, Path], Path]


def default_hub_lister(repo_id: str, revision: str) -> Sequence[str]:
    """List files in a Hugging Face dataset repository at a pinned 40-hex commit SHA."""
    rev = validate_hex40_revision(revision, label=f"{repo_id} revision")
    from huggingface_hub import HfApi

    api = HfApi()
    info = api.dataset_info(repo_id, revision=rev)
    if getattr(info, "gated", False):
        raise _fm.GatedError(f"{repo_id} is gated; gated datasets are refused")
    return tuple(api.list_repo_files(repo_id, repo_type="dataset", revision=rev))


def make_confined_hf_fetcher(
    *,
    root_real: str,
    root_pfx: str,
    root_nc: str,
    root_pfx_nc: str,
    out_dir_abs: str,
    min_free_bytes: int,
    max_download_bytes: int = DEFAULT_MAX_DOWNLOAD_BYTES,
) -> FetcherFn:
    """Build a redirect-safe, credential-stripping, byte-capped Hub fetcher (`_fm._open_download`)."""
    if max_download_bytes <= 0:
        raise ValueError("max_download_bytes must be positive")

    def _fetch(repo_id: str, revision: str, rel_filename: str, stage_dir: Path) -> Path:
        rev = validate_hex40_revision(revision, label=f"{repo_id} revision")
        clean_rel = validate_hub_filename(rel_filename)
        stage_abs = _confine_path(
            stage_dir,
            root_real,
            root_pfx,
            root_nc,
            root_pfx_nc,
            label="stage_dir",
            for_write=True,
        )
        stage_abs = os.path.realpath(stage_abs)
        if not stage_abs.startswith(root_pfx):
            raise ValueError("stage_dir escapes allowed_root")
        out_real = os.path.realpath(out_dir_abs)
        if not out_real.startswith(root_pfx):
            raise ValueError("out_dir escapes allowed_root")
        _confined_mkdir(stage_abs, root_pfx)
        _fm._download_path(Path(stage_abs), clean_rel)

        class _AdapterShim:
            pass

        shim = _AdapterShim()
        shim.repo_id = repo_id  # type: ignore[attr-defined]
        shim.revision = rev  # type: ignore[attr-defined]
        inner = _fm.make_hf_fetcher(
            shim,  # type: ignore[arg-type]
            Path(stage_abs),
            Path(out_real),
            min_free_bytes,
            max_download_bytes=max_download_bytes,
        )
        fetched = inner((repo_id, clean_rel, None))
        fetched_abs = _confine_path(
            fetched,
            root_real,
            root_pfx,
            root_nc,
            root_pfx_nc,
            label="downloaded_shard",
            for_write=False,
        )
        fetched_abs = os.path.realpath(fetched_abs)
        if not fetched_abs.startswith(root_pfx):
            raise ValueError("downloaded_shard escapes allowed_root")
        return Path(fetched_abs)

    return _fetch


def _select_matching_files(
    all_files: Sequence[str],
    file_globs: Sequence[str],
    *,
    max_files: int | None = None,
) -> list[str]:
    selected: list[str] = []
    for raw_name in sorted(set(all_files)):
        clean_name = validate_hub_filename(raw_name)
        if any(fnmatch.fnmatchcase(clean_name, pat) for pat in file_globs):
            selected.append(clean_name)
    if max_files is not None:
        if max_files < 1:
            raise ValueError("max_files must be >= 1 when specified")
        selected = selected[: int(max_files)]
    return selected


def iter_wikipedia_parquet_batches(
    pq_path_abs: str,
    *,
    root_pfx: str,
    batch_size: int = PARQUET_BATCH_ROWS,
    max_doc_bytes: int = DEFAULT_MAX_DOC_BYTES,
    stats: Counter[str] | None = None,
) -> Any:
    """Stream ``(title, text)`` pairs via ``pf.iter_batches`` with Arrow ``pc.binary_length`` bounds."""
    cand_abs = os.path.realpath(pq_path_abs)
    if not cand_abs.startswith(root_pfx):
        raise ValueError("parquet shard path escapes allowed_root")
    if batch_size < 1 or batch_size > PARQUET_BATCH_ROWS:
        raise ValueError(f"batch_size must be in [1, {PARQUET_BATCH_ROWS}]")
    corpus_paths.checked_path(Path(cand_abs), for_write=False)

    with pq.ParquetFile(cand_abs) as pf:
        schema_names = set(pf.schema_arrow.names)
        if "text" not in schema_names:
            raise ValueError(f"Parquet shard missing required 'text' column (has {sorted(schema_names)})")
        wanted_cols = ["title", "text"] if "title" in schema_names else ["text"]
        has_title = "title" in wanted_cols

        for rg_idx in range(pf.num_row_groups):
            for batch in pf.iter_batches(batch_size=batch_size, row_groups=[rg_idx], columns=wanted_cols):
                lengths: dict[str, Any] = {}
                for col_name in wanted_cols:
                    try:
                        lengths[col_name] = pc.binary_length(pc.cast(batch.column(col_name), pa.large_binary()))
                    except (pa.ArrowNotImplementedError, pa.ArrowInvalid, TypeError) as exc:
                        raise ValueError(
                            f"Parquet column {col_name!r} cannot be length-checked before Python materialization"
                        ) from exc
                text_col = batch.column("text")
                title_col = batch.column("title") if has_title else None
                for row_i in range(batch.num_rows):
                    if any((sz[row_i].as_py() or 0) > max_doc_bytes for sz in lengths.values()):
                        if stats is not None:
                            stats["oversize_dropped"] += 1
                        continue
                    raw_text = text_col[row_i].as_py()
                    raw_title = title_col[row_i].as_py() if title_col is not None else "Untitled"
                    yield (
                        raw_title if isinstance(raw_title, str) else "Untitled",
                        raw_text if isinstance(raw_text, str) else "",
                    )


def _iter_jsonl_rows(
    file_abs: str,
    *,
    root_pfx: str,
    max_doc_bytes: int = DEFAULT_MAX_DOC_BYTES,
    stats: Counter[str],
) -> Any:
    cand_abs = os.path.realpath(file_abs)
    if not cand_abs.startswith(root_pfx):
        raise ValueError("jsonl shard path escapes allowed_root")
    corpus_paths.checked_path(Path(cand_abs), for_write=False)
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(cand_abs, flags)
    raw_fh = os.fdopen(fd, "rb")
    try:
        if cand_abs.lower().endswith(".gz"):
            import io

            gz_fh = gzip.GzipFile(fileobj=raw_fh, mode="rb")
            reader: Any = io.TextIOWrapper(gz_fh, encoding="utf-8", errors="replace", newline="\n")
        else:
            import io

            reader = io.TextIOWrapper(raw_fh, encoding="utf-8", errors="replace", newline="\n")
        try:
            while True:
                line = reader.readline(MAX_JSONL_LINE_CHARS)
                if not line:
                    break
                if len(line) >= MAX_JSONL_LINE_CHARS and not line.endswith("\n"):
                    while True:
                        rest = reader.readline(MAX_JSONL_LINE_CHARS)
                        if not rest or rest.endswith("\n"):
                            break
                    stats["oversize_dropped"] += 1
                    continue
                stripped = line.strip()
                if not stripped:
                    continue
                if len(stripped) > max_doc_bytes * 2:
                    stats["oversize_dropped"] += 1
                    continue
                try:
                    row = json.loads(stripped)
                except (ValueError, RecursionError):
                    stats["malformed_json_dropped"] += 1
                    continue
                if not isinstance(row, dict):
                    stats["malformed_json_dropped"] += 1
                    continue
                yield row
        finally:
            reader.close()
    finally:
        if not raw_fh.closed:
            raw_fh.close()


# ---------------------------------------------------------------------------
# Core Pack Builder (Wikipedia Parquet + Common Pile / GitHub JSONL/gzip)
# ---------------------------------------------------------------------------


def _check_disk_floor(dir_abs: str, min_free_bytes: int, *, root_pfx: str) -> float:
    cand_abs = os.path.realpath(dir_abs)
    if not cand_abs.startswith(root_pfx):
        raise ValueError("disk check path escapes allowed_root")
    free_b = shutil.disk_usage(cand_abs).free
    if min_free_bytes > 0 and free_b < min_free_bytes:
        raise _fm.DiskLowError(
            f"Free disk space {free_b / (1024 ** 3):.2f} GiB is below required floor "
            f"{min_free_bytes / (1024 ** 3):.2f} GiB"
        )
    return round(free_b / (1024 ** 3), 2)


def _resolve_active_sources(
    preset: KnowledgePackPreset,
    *,
    revision_override: str | None,
    source_revisions: Mapping[str, str] | None,
    sources_override: Sequence[KnowledgeSourceConfig] | None,
) -> tuple[KnowledgeSourceConfig, ...]:
    raw_sources = tuple(sources_override) if sources_override is not None else preset.sources
    if revision_override is not None and len(raw_sources) != 1:
        raise ValueError("--revision override applies only to single-source packs; use --source-revision repo=sha40")
    rev_map = dict(source_revisions or {})
    resolved: list[KnowledgeSourceConfig] = []
    for src in raw_sources:
        rev = revision_override if revision_override is not None else rev_map.get(src.repo_id, src.revision)
        if rev is None:
            if src.optional_unpinned:
                continue
            raise ValueError(
                f"Source {src.repo_id!r} in pack {preset.key!r} requires an explicit 40-hex commit SHA revision"
            )
        checked_rev = validate_hex40_revision(rev, label=f"{src.repo_id} revision")
        resolved.append(
            KnowledgeSourceConfig(
                repo_id=src.repo_id,
                revision=checked_rev,
                file_globs=src.file_globs,
                prefix=src.prefix,
                format_kind=src.format_kind,
                content_kind=src.content_kind,
                fixed_licence=src.fixed_licence,
                licence_field=src.licence_field,
                filter_mode=src.filter_mode,
                max_files=src.max_files,
                max_tokens=src.max_tokens,
                optional_unpinned=False,
            )
        )
    if not resolved:
        raise ValueError(f"Pack {preset.key!r} has zero pinned active sources")
    return tuple(resolved)


def _format_jsonl_row(
    row: Mapping[str, Any],
    src: KnowledgeSourceConfig,
    *,
    min_chars: int,
    row_index: int,
) -> tuple[bool, str, str, str, str]:
    """Return ``(ok, drop_reason_or_subcat, virtual_path_prefix, title_header, body_text)``."""
    if src.format_kind == "commitpackft":
        old_c = str(row.get("old_contents") or "")
        new_c = str(row.get("new_contents") or "")
        if not new_c.strip() or (len(old_c) + len(new_c)) < min_chars:
            return False, "short_dropped", "", "", ""
        if len(old_c) > 64_000 or len(new_c) > 64_000:
            return False, "oversize_dropped", "", "", ""
        if has_copyleft_header(old_c[:1500] + "\n" + new_c[:1500]):
            return False, "licence_filtered_out", "", "", ""
        lang = str(row.get("lang") or "code").strip().lower()
        lang_slug = re.sub(r"[^a-z0-9_+#.-]+", "_", lang).strip("_") or "code"
        old_f = clean_rel_path(str(row.get("old_file") or "old_file"), "old_file")
        new_f = clean_rel_path(str(row.get("new_file") or old_f), "new_file")
        msg = str(row.get("message") or row.get("subject") or "").strip()
        hdr = f"# Commit:\n{msg}\n\n" if msg else ""
        body = f"{hdr}--- a/{old_f}\n{old_c}\n+++ b/{new_f}\n{new_c}"
        return True, lang_slug, f"{src.prefix}/{lang_slug}/{new_f}", "", body

    if src.filter_mode == "wikimedia_sister":
        ok_sis, sub_cat = accept_wikimedia_sister_row(row)
        if not ok_sis:
            return False, "filtered_out", "", "", ""
    else:
        sub_cat = src.prefix

    raw_txt_val = row.get("text")
    if not isinstance(raw_txt_val, str):
        return False, "short_dropped", "", "", ""
    raw_txt = raw_txt_val.strip()
    if len(raw_txt) < min_chars:
        return False, "short_dropped", "", "", ""

    meta = row.get("metadata") if isinstance(row.get("metadata"), Mapping) else {}
    if src.format_kind == "gharchive":
        if src.content_kind == "code" and has_copyleft_header(raw_txt[:1500]):
            return False, "licence_filtered_out", "", "", ""
        repo_slug = clean_rel_path(str(meta.get("repo") or "repo"), "repo")
        src_kind = clean_slug(str(row.get("source") or "thread").split("/")[-1], "thread")
        doc_slug = clean_slug(str(row.get("id") or f"doc_{row_index}"), "0")
        vpath = f"{src.prefix}/{repo_slug}/{src_kind}_{doc_slug}"
        return True, src_kind, vpath, f"# GitHub {repo_slug} ({src_kind})", raw_txt

    title = str(meta.get("title") or row.get("title") or "").strip()
    slug_base = clean_slug(title or str(row.get("id") or f"doc_{row_index}"), "doc")
    return True, sub_cat, f"{sub_cat}/{slug_base}", (f"# {title}" if title else ""), raw_txt


def build_pack_from_preset(
    preset: KnowledgePackPreset,
    *,
    out_dir: Path | str,
    tokenizer_dir: Path | str,
    eval_dir: Path | str,
    allowed_root: Path | str,
    stage_dir: Path | str | None = None,
    permissive_non_sa_only: bool = False,
    num_shards: int | None = None,
    val_target_tokens: int | None = None,
    min_free_bytes: int = DEFAULT_MIN_FREE_BYTES,
    max_doc_bytes: int = DEFAULT_MAX_DOC_BYTES,
    max_download_bytes: int = DEFAULT_MAX_DOWNLOAD_BYTES,
    seed: int = DEFAULT_SEED,
    revision_override: str | None = None,
    source_revisions: Mapping[str, str] | None = None,
    sources_override: Sequence[KnowledgeSourceConfig] | None = None,
    lister: ListerFn | None = None,
    fetcher: FetcherFn | None = None,
) -> dict[str, Any]:
    """Build and verify one portable ``orrery-file-sep-v1`` knowledge or GitHub pack."""
    root_real, root_pfx, root_nc, root_pfx_nc = resolve_root_dir(allowed_root, label="allowed_root")

    tok_dir_abs = _confine_path(
        tokenizer_dir,
        root_real,
        root_pfx,
        root_nc,
        root_pfx_nc,
        label="tokenizer_dir",
        for_write=False,
    )
    eval_dir_abs = _confine_path(
        eval_dir,
        root_real,
        root_pfx,
        root_nc,
        root_pfx_nc,
        label="eval_dir",
        for_write=False,
    )
    out_dir_abs = _confine_path(
        out_dir,
        root_real,
        root_pfx,
        root_nc,
        root_pfx_nc,
        label="out_dir",
        for_write=True,
    )
    stage_candidate = Path(stage_dir) if stage_dir is not None else (Path(out_dir_abs).parent / f".stage_{preset.key}")
    stage_dir_abs = _confine_path(
        stage_candidate,
        root_real,
        root_pfx,
        root_nc,
        root_pfx_nc,
        label="stage_dir",
        for_write=True,
    )
    if os.path.normcase(stage_dir_abs) == os.path.normcase(out_dir_abs):
        raise ValueError("stage_dir and out_dir must be distinct directories")

    tok_json_abs = _confine_path(
        os.path.join(tok_dir_abs, "tokenizer.json"),
        root_real,
        root_pfx,
        root_nc,
        root_pfx_nc,
        label="tokenizer_json",
        for_write=False,
    )
    tok_dir_abs = os.path.realpath(tok_dir_abs)
    if not tok_dir_abs.startswith(root_pfx):
        raise ValueError("tokenizer_dir escapes allowed_root")
    eval_dir_abs = os.path.realpath(eval_dir_abs)
    if not eval_dir_abs.startswith(root_pfx):
        raise ValueError("eval_dir escapes allowed_root")
    out_dir_abs = os.path.realpath(out_dir_abs)
    if not out_dir_abs.startswith(root_pfx):
        raise ValueError("out_dir escapes allowed_root")
    stage_dir_abs = os.path.realpath(stage_dir_abs)
    if not stage_dir_abs.startswith(root_pfx):
        raise ValueError("stage_dir escapes allowed_root")
    tok_json_abs = os.path.realpath(tok_json_abs)
    if not tok_json_abs.startswith(root_pfx):
        raise ValueError("tokenizer_json escapes allowed_root")

    if not os.path.isdir(tok_dir_abs) or not os.path.isfile(tok_json_abs):
        raise FileNotFoundError("Configured tokenizer_dir or tokenizer.json does not exist")
    if not os.path.exists(eval_dir_abs):
        raise FileNotFoundError("Configured eval_dir does not exist")

    # Validate portable relative tokenizer_dir BEFORE creating out_dir so cross-volume/account paths fail clean.
    rel_tok_dir = data_pipeline.relative_tokenizer_dir(tok_dir_abs, out_dir_abs)
    tok_sha = data_pipeline.compute_tokenizer_sha256(tok_dir_abs)

    if not tok_json_abs.startswith(root_pfx):
        raise ValueError("tokenizer_json escapes allowed_root")
    tok = Tokenizer.from_file(tok_json_abs)
    got_sep = tok.token_to_id(formats.FILE_SEP)
    got_eos = tok.token_to_id(formats.EOS)
    if got_sep != FILE_SEP_ID or got_eos != EOS_ID:
        raise ValueError(
            f"Tokenizer special token ID mismatch: expected ({formats.FILE_SEP}={FILE_SEP_ID}, "
            f"{formats.EOS}={EOS_ID}), got ({got_sep}, {got_eos})"
        )
    vocab_size = int(tok.get_vocab_size())
    if vocab_size <= formats.NUM_SPECIAL_TOKENS or vocab_size > 65536:
        raise ValueError(f"Tokenizer vocab_size {vocab_size} out of uint16 range (40, 65536]")

    active_sources = _resolve_active_sources(
        preset,
        revision_override=revision_override,
        source_revisions=source_revisions,
        sources_override=sources_override,
    )
    eval_index = load_eval_fingerprints(
        eval_dir_abs,
        root_real=root_real,
        root_pfx=root_pfx,
        root_nc=root_nc,
        root_pfx_nc=root_pfx_nc,
    )
    policy = licence_v5.LicencePolicyV5.load()

    eff_shards = int(num_shards if num_shards is not None else preset.num_shards)
    eff_val_target = int(val_target_tokens if val_target_tokens is not None else preset.val_target_tokens)
    if eff_shards < 1 or eff_shards > 512:
        raise ValueError(f"num_shards must be in [1, 512], got {eff_shards}")
    if eff_val_target < 1:
        raise ValueError(f"val_target_tokens must be >= 1, got {eff_val_target}")

    t0 = time.perf_counter()
    if not out_dir_abs.startswith(root_pfx):
        raise ValueError("out_dir escapes allowed_root")
    if os.path.lexists(out_dir_abs):
        _confined_rmtree(out_dir_abs, root_pfx)
    _confined_mkdir(out_dir_abs, root_pfx)
    _confined_mkdir(stage_dir_abs, root_pfx)
    _check_disk_floor(out_dir_abs, min_free_bytes, root_pfx=root_pfx)

    buckets_dir_abs = _confine_path(
        os.path.join(out_dir_abs, ".buckets"),
        root_real,
        root_pfx,
        root_nc,
        root_pfx_nc,
        label="buckets_dir",
        for_write=True,
    )
    _confined_mkdir(buckets_dir_abs, root_pfx)

    val_bin_abs = _confine_path(
        os.path.join(out_dir_abs, "val.bin"),
        root_real,
        root_pfx,
        root_nc,
        root_pfx_nc,
        label="val_bin",
        for_write=True,
    )
    progress_abs = _confine_path(
        os.path.join(out_dir_abs, "PROGRESS.json"),
        root_real,
        root_pfx,
        root_nc,
        root_pfx_nc,
        label="progress_json",
        for_write=True,
    )

    eff_lister = lister or default_hub_lister
    eff_fetcher = fetcher or make_confined_hf_fetcher(
        root_real=root_real,
        root_pfx=root_pfx,
        root_nc=root_nc,
        root_pfx_nc=root_pfx_nc,
        out_dir_abs=out_dir_abs,
        min_free_bytes=min_free_bytes,
        max_download_bytes=max_download_bytes,
    )

    rng = random.Random(int(seed))
    seen_hashes: set[int] = set()
    word_cache: dict[str, int] = {}
    stats: Counter[str] = Counter()
    per_source_tokens: Counter[str] = Counter()
    per_source_docs: Counter[str] = Counter()
    kept_licence_classes: set[str] = set()
    revisions_used: dict[str, str] = {}
    per_file_summary: list[dict[str, Any]] = []

    bucket_paths: list[str] = [
        _confine_path(
            os.path.join(buckets_dir_abs, f"b_{i:03d}.bin"),
            root_real,
            root_pfx,
            root_nc,
            root_pfx_nc,
            label=f"bucket_{i:03d}",
            for_write=True,
        )
        for i in range(eff_shards)
    ]
    b_fhs: list[Any] = []
    b_docs = [0] * eff_shards
    b_toks = [0] * eff_shards
    val_fh: Any = None
    val_docs = 0
    val_toks = 0

    def _flush_batch(items: list[tuple[str, str, str, bool]]) -> tuple[int, int]:
        nonlocal val_docs, val_toks
        if not items:
            return 0, 0
        encodings = tok.encode_batch([it[0] for it in items], add_special_tokens=False)
        added_tr_docs = 0
        added_tr_toks = 0
        for (_, sub_cat, lic_cls, is_val_cand), enc in zip(items, encodings, strict=True):
            ids = enc.ids
            if len(ids) < 20:
                stats["short_tok_skip"] += 1
                continue
            if any(tid < formats.NUM_SPECIAL_TOKENS or tid >= vocab_size for tid in ids):
                stats["special_tok_skip"] += 1
                continue
            n_tok = len(ids) + 2
            arr = np.empty(n_tok, dtype="<u2")
            arr[0] = FILE_SEP_ID
            arr[1:-1] = ids
            arr[-1] = EOS_ID
            kept_licence_classes.add(lic_cls)
            stats["kept_docs"] += 1

            # Guarantee non-empty disjoint train and val splits without synthetic placeholder tokens:
            # first valid doc -> train, second valid doc (if val still empty) -> val, thereafter hash holdout.
            total_tr_docs_now = sum(b_docs)
            route_to_val = False
            if total_tr_docs_now == 0:
                route_to_val = False
            elif val_docs == 0:
                route_to_val = True
            elif is_val_cand and val_toks < eff_val_target:
                route_to_val = True

            if route_to_val:
                val_fh.write(arr.tobytes())
                val_docs += 1
                val_toks += n_tok
            else:
                bi = rng.randrange(eff_shards)
                b_fhs[bi].write(arr.tobytes())
                b_docs[bi] += 1
                b_toks[bi] += n_tok
                per_source_tokens[sub_cat] += n_tok
                per_source_docs[sub_cat] += 1
                added_tr_docs += 1
                added_tr_toks += n_tok
        return added_tr_docs, added_tr_toks

    def _admit_licence(raw_lic: Any, src: KnowledgeSourceConfig) -> str | None:
        admitted = _ADMITTED_NON_SA if (permissive_non_sa_only or src.content_kind == "code") else _ADMITTED_TEXT_DEFAULT
        if raw_lic is not None and not isinstance(raw_lic, str):
            stats["licence_filtered_out"] += 1
            return None
        lic_str = raw_lic.strip() if isinstance(raw_lic, str) and raw_lic.strip() else src.fixed_licence
        decision = policy.decide(lic_str, src.content_kind)
        if decision.decision != "allow" or decision.cls not in admitted:
            stats["licence_filtered_out"] += 1
            return None
        return decision.cls

    def _ingest_chunks(
        parts: list[str],
        *,
        vpath_base: str,
        title_header: str,
        sub_cat: str,
        lic_cls: str,
        is_wiki: bool,
        batch_buf: list[tuple[str, str, str, bool]],
    ) -> tuple[int, int]:
        added_d = 0
        added_t = 0
        for p_i, raw_chunk in enumerate(parts, start=1):
            if prose_gates.credential_hit(raw_chunk):
                stats["secret_dropped"] += 1
                continue
            cleaned_chunk, n_redacted = prose_gates.redact_home_paths(raw_chunk)
            if n_redacted:
                stats["home_paths_redacted"] += n_redacted
            h64 = text_hash_u64(cleaned_chunk)
            if h64 in seen_hashes:
                stats["dedup_dropped"] += 1
                continue
            if is_contaminated_text(cleaned_chunk, eval_index, _cache=word_cache):
                stats["contam_dropped"] += 1
                continue
            if len(seen_hashes) < MAX_SEEN_HASHES:
                seen_hashes.add(h64)
            is_val = (h64 & 0xFFFF) < (98 if is_wiki else 130)
            if len(parts) == 1:
                hdr = f"{title_header}\n\n" if (title_header and not cleaned_chunk.startswith("#")) else ""
                ext = ".md" if not vpath_base.endswith((".md", ".txt", ".py", ".rs", ".c", ".cpp", ".js", ".ts")) else ""
                formatted = f"{vpath_base}{ext}\n{hdr}{cleaned_chunk}"
            else:
                part_tag = f" (Part {p_i}/{len(parts)})" if title_header else ""
                hdr = f"{title_header}{part_tag}\n\n" if (title_header and not cleaned_chunk.startswith("#")) else ""
                formatted = f"{vpath_base}_part{p_i}.md\n{hdr}{cleaned_chunk}"
            batch_buf.append((formatted, sub_cat, lic_cls, is_val))
            if len(batch_buf) >= ENCODE_BATCH_SIZE:
                d_inc, t_inc = _flush_batch(batch_buf)
                added_d += d_inc
                added_t += t_inc
                batch_buf.clear()
        return added_d, added_t

    try:
        for bp in bucket_paths:
            b_fhs.append(_confined_open_binary_write(bp, root_pfx))
        val_fh = _confined_open_binary_write(val_bin_abs, root_pfx)

        for src in active_sources:
            rev = validate_hex40_revision(src.revision, label=f"{src.repo_id} revision")
            fixed_lic_cls: str | None = None
            if src.licence_field is None:
                fixed_lic_cls = _admit_licence(src.fixed_licence, src)
                if fixed_lic_cls is None:
                    continue

            revisions_used[src.repo_id] = rev
            all_repo_files = eff_lister(src.repo_id, rev)
            chosen_files = _select_matching_files(all_repo_files, src.file_globs, max_files=src.max_files)
            if not chosen_files:
                raise ValueError(f"Source {src.repo_id}@{rev[:12]} matched zero files for globs {src.file_globs}")

            repo_stage_abs = _confine_path(
                os.path.join(stage_dir_abs, src.repo_id.replace("/", "__")),
                root_real,
                root_pfx,
                root_nc,
                root_pfx_nc,
                label="repo_stage_dir",
                for_write=True,
            )
            _confined_mkdir(repo_stage_abs, root_pfx)

            # 1-ahead bounded prefetch queue (maxsize=1 caps staged disk to <= 2 shards at any instant).
            q: queue.Queue[Any] = queue.Queue(maxsize=1)
            stop_evt = threading.Event()

            def _put_or_stop(
                item: tuple[str, int, str, Any],
                _q: queue.Queue[Any] = q,
                _stop: threading.Event = stop_evt,
            ) -> bool:
                while not _stop.is_set():
                    try:
                        _q.put(item, timeout=0.1)
                        return True
                    except queue.Full:
                        continue
                return False

            def _producer(
                _src: KnowledgeSourceConfig = src,
                _rev: str = rev,
                _files: list[str] = chosen_files,
                _stage: str = repo_stage_abs,
                _put: Callable[[tuple[str, int, str, Any]], bool] = _put_or_stop,
                _stop: threading.Event = stop_evt,
            ) -> None:
                try:
                    for f_idx, rel_f in enumerate(_files):
                        if _stop.is_set():
                            break
                        local_p = eff_fetcher(_src.repo_id, _rev, rel_f, Path(_stage))
                        if not _put(("ok", f_idx, rel_f, local_p)):
                            if isinstance(local_p, Path):
                                try:
                                    lp_abs = _confine_path(
                                        local_p,
                                        root_real,
                                        root_pfx,
                                        root_nc,
                                        root_pfx_nc,
                                        label="aborted_staged_file",
                                        for_write=True,
                                    )
                                    _confined_unlink(lp_abs, root_pfx)
                                except Exception:
                                    pass
                            break
                    _put(("done", -1, "", None))
                except BaseException as exc:
                    _put(("err", -1, "", exc))

            prod_thread = threading.Thread(target=_producer, name=f"prefetch-{preset.key}", daemon=True)
            prod_thread.start()

            def _drain_prefetch_queue(_q: queue.Queue[Any] = q) -> None:
                while True:
                    try:
                        _t, _i, _rf, leftover = _q.get_nowait()
                    except queue.Empty:
                        break
                    if isinstance(leftover, Path):
                        left_abs = _confine_path(
                            leftover,
                            root_real,
                            root_pfx,
                            root_nc,
                            root_pfx_nc,
                            label="leftover_staged_file",
                            for_write=True,
                        )
                        _confined_unlink(left_abs, root_pfx)

            src_tok_so_far = 0
            try:
                while True:
                    tag, f_idx, rel_f, payload = q.get()
                    if tag == "done":
                        break
                    if tag == "err":
                        if isinstance(payload, BaseException):
                            raise payload
                        raise RuntimeError(f"Prefetch producer failed: {payload}")

                    local_abs = _confine_path(
                        payload,
                        root_real,
                        root_pfx,
                        root_nc,
                        root_pfx_nc,
                        label="staged_source_file",
                        for_write=False,
                    )
                    f_t0 = time.perf_counter()
                    file_tr_docs = 0
                    file_tr_toks = 0
                    batch_buf: list[tuple[str, str, str, bool]] = []
                    try:
                        free_gib = _check_disk_floor(out_dir_abs, min_free_bytes, root_pfx=root_pfx)
                        if src.max_tokens is not None and src_tok_so_far >= src.max_tokens:
                            stop_evt.set()
                            continue

                        if src.format_kind == "wikipedia_parquet":
                            if fixed_lic_cls is None:
                                continue
                            for title_raw, text_raw in iter_wikipedia_parquet_batches(
                                local_abs,
                                root_pfx=root_pfx,
                                batch_size=PARQUET_BATCH_ROWS,
                                max_doc_bytes=max_doc_bytes,
                                stats=stats,
                            ):
                                stats["rows_seen"] += 1
                                raw_txt = (text_raw or "").strip()
                                if len(raw_txt) < preset.min_chars:
                                    stats["short_dropped"] += 1
                                    continue
                                title = (title_raw or "Untitled").strip() or "Untitled"
                                slug = clean_slug(title, "article")
                                parts = split_long_article(
                                    raw_txt,
                                    max_chars=preset.max_part_chars,
                                    min_chars=preset.min_chars,
                                )
                                if len(parts) > 1:
                                    stats["long_articles_split"] += 1
                                d_inc, t_inc = _ingest_chunks(
                                    parts,
                                    vpath_base=f"{src.prefix}/{slug}",
                                    title_header=f"# {title}",
                                    sub_cat=src.prefix,
                                    lic_cls=fixed_lic_cls,
                                    is_wiki=True,
                                    batch_buf=batch_buf,
                                )
                                file_tr_docs += d_inc
                                file_tr_toks += t_inc
                                src_tok_so_far += t_inc
                        else:
                            for row in _iter_jsonl_rows(
                                local_abs,
                                root_pfx=root_pfx,
                                max_doc_bytes=max_doc_bytes,
                                stats=stats,
                            ):
                                if src.max_tokens is not None and src_tok_so_far >= src.max_tokens:
                                    stop_evt.set()
                                    break
                                stats["rows_seen"] += 1
                                raw_lic = (
                                    _extract_dotted(row, src.licence_field)
                                    if src.licence_field is not None
                                    else src.fixed_licence
                                )
                                lic_cls = _admit_licence(raw_lic, src)
                                if lic_cls is None:
                                    continue
                                ok_fmt, sub_or_reason, vpath_base, title_hdr, body_txt = _format_jsonl_row(
                                    row,
                                    src,
                                    min_chars=preset.min_chars,
                                    row_index=int(stats["rows_seen"]),
                                )
                                if not ok_fmt:
                                    stats[sub_or_reason] += 1
                                    continue
                                parts = split_long_article(
                                    body_txt,
                                    max_chars=preset.max_part_chars,
                                    min_chars=preset.min_chars,
                                )
                                if len(parts) > 1:
                                    stats["long_articles_split"] += 1
                                d_inc, t_inc = _ingest_chunks(
                                    parts,
                                    vpath_base=vpath_base,
                                    title_header=title_hdr,
                                    sub_cat=sub_or_reason,
                                    lic_cls=lic_cls,
                                    is_wiki=False,
                                    batch_buf=batch_buf,
                                )
                                file_tr_docs += d_inc
                                file_tr_toks += t_inc
                                src_tok_so_far += t_inc

                        if batch_buf:
                            d_inc, t_inc = _flush_batch(batch_buf)
                            file_tr_docs += d_inc
                            file_tr_toks += t_inc
                            src_tok_so_far += t_inc
                            batch_buf.clear()
                    finally:
                        _confined_unlink(local_abs, root_pfx)

                    rec = {
                        "repo_id": src.repo_id,
                        "revision": rev,
                        "file_index": f_idx,
                        "filename": rel_f,
                        "train_docs_added": file_tr_docs,
                        "train_tokens_added": file_tr_toks,
                        "seconds": round(time.perf_counter() - f_t0, 3),
                    }
                    per_file_summary.append(rec)
                    _confined_write_json(
                        progress_abs,
                        {
                            "status": "streaming_shards",
                            "pack": preset.key,
                            "completed_files": len(per_file_summary),
                            "rows_seen": int(stats["rows_seen"]),
                            "train_docs": sum(b_docs),
                            "val_docs": val_docs,
                            "train_tokens": sum(b_toks),
                            "val_tokens": val_toks,
                            "contam_dropped": int(stats["contam_dropped"]),
                            "free_gib": free_gib,
                            "latest_file": rec,
                        },
                        root_pfx,
                    )
            finally:
                stop_evt.set()
                _drain_prefetch_queue()
                while prod_thread.is_alive():
                    prod_thread.join(timeout=0.1)
                    _drain_prefetch_queue()
                _drain_prefetch_queue()
                _confined_rmtree(repo_stage_abs, root_pfx)
    finally:
        for fh in b_fhs:
            try:
                fh.close()
            except OSError:
                pass
        if val_fh is not None:
            try:
                val_fh.close()
            except OSError:
                pass
        _confined_rmtree(stage_dir_abs, root_pfx)

    total_tr_docs_pre = sum(b_docs)
    if total_tr_docs_pre < 1 or val_docs < 1:
        raise ValueError(
            f"Pack {preset.key!r} requires at least 2 admitted documents to form non-empty disjoint "
            f"train ({total_tr_docs_pre}) and val ({val_docs}) splits"
        )

    # 1.01x peak-disk one-by-one document shuffle: unlink each bucket immediately after writing train_NNN.bin.
    tr_entries: list[dict[str, Any]] = []
    doc_cur = val_docs
    tot_tr_tok = 0
    tot_tr_docs = 0
    for i, bp_raw in enumerate(bucket_paths):
        bp_abs = os.path.realpath(bp_raw)
        if not bp_abs.startswith(root_pfx):
            raise ValueError("bucket path escapes allowed_root")
        if b_docs[i] == 0 or not os.path.exists(bp_abs):
            _confined_unlink(bp_abs, root_pfx)
            continue
        fn = f"train_{len(tr_entries):03d}.bin"
        raw_bucket = _confined_read_bytes(bp_abs, root_pfx)
        arr = np.frombuffer(raw_bucket, dtype="<u2").copy()
        del raw_bucket
        starts = np.flatnonzero(arr == FILE_SEP_ID)
        if int(starts.size) != b_docs[i]:
            raise RuntimeError(
                f"Bucket {i} FILE_SEP count mismatch: starts={int(starts.size)} vs expected={b_docs[i]}"
            )
        order = list(range(int(starts.size)))
        rng.shuffle(order)
        out_a = np.empty_like(arr)
        pos = 0
        n_total = int(arr.shape[0])
        for oi in order:
            s = int(starts[oi])
            e = int(starts[oi + 1]) if (oi + 1) < int(starts.size) else n_total
            ln = e - s
            out_a[pos : pos + ln] = arr[s:e]
            pos += ln
        del arr
        shard_abs = _confine_path(
            os.path.join(out_dir_abs, fn),
            root_real,
            root_pfx,
            root_nc,
            root_pfx_nc,
            label=f"train_shard_{fn}",
            for_write=True,
        )
        _confined_write_bytes_atomic(shard_abs, out_a.tobytes(), root_pfx)
        n_tok_bucket = int(out_a.shape[0])
        del out_a
        _confined_unlink(bp_abs, root_pfx)
        tr_entries.append(
            {
                "doc_range": [doc_cur, doc_cur + b_docs[i]],
                "filename": fn,
                "num_bytes": n_tok_bucket * 2,
                "num_tokens": n_tok_bucket,
                "sha256": _confined_sha256(shard_abs, root_pfx),
            }
        )
        doc_cur += b_docs[i]
        tot_tr_tok += n_tok_bucket
        tot_tr_docs += b_docs[i]

    _confined_rmtree(buckets_dir_abs, root_pfx)

    if not kept_licence_classes:
        raise ValueError(f"Pack {preset.key!r} recorded zero admitted licence classes")
    resolved_licence_class = licence_v5.worst_class(kept_licence_classes)
    if resolved_licence_class not in licence_v5.CLASS_ORDER:
        raise ValueError(f"Resolved licence_class {resolved_licence_class!r} outside licence_v5.CLASS_ORDER")
    if permissive_non_sa_only and resolved_licence_class not in _ADMITTED_NON_SA:
        raise ValueError(f"Non-ShareAlike build admitted unexpected class {resolved_licence_class!r}")
    resolved_licence_id = preset.non_sa_licence_id if permissive_non_sa_only else preset.licence_id

    man = {
        "complete": True,
        "doc_counts": {"train": tot_tr_docs, "val": val_docs},
        "doc_ranges": {"tokenizer_skip": [0, 0], "val": [0, val_docs], "train": [val_docs, doc_cur]},
        "document_format": "<|file_sep|>{path}\\n{text}<eos>",
        "dtype": "uint16",
        "eos_token_id": EOS_ID,
        "file_sep_token_id": FILE_SEP_ID,
        "format": "orrery-file-sep-v1",
        "format_version": 2,
        "hf_revisions": revisions_used,
        "kind": "pretrain-code",
        "licence_class": resolved_licence_class,
        "licence_id": resolved_licence_id,
        "per_source_train_docs": dict(per_source_docs),
        "per_source_train_tokens": dict(per_source_tokens),
        "permissive_non_sa_only": bool(permissive_non_sa_only),
        "shards": {
            "train_shards": tr_entries,
            "val": {
                "filename": "val.bin",
                "num_bytes": val_toks * 2,
                "num_tokens": val_toks,
                "sha256": _confined_sha256(val_bin_abs, root_pfx),
            },
        },
        "source": f"{preset.key}: " + ", ".join(f"{r}@{sha[:12]}" for r, sha in sorted(revisions_used.items())),
        "special_token_ids": {
            "bos": formats.BOS_ID,
            "eos": formats.EOS_ID,
            "file_sep": FILE_SEP_ID,
            "pad": formats.PAD_ID,
            "unk": formats.UNK_ID,
        },
        "token_counts": {"train": tot_tr_tok, "val": val_toks},
        "tokenizer_dir": rel_tok_dir,
        "tokenizer_json_sha256": tok_sha,
        "tokenizer_sha256": tok_sha,
        "vocab_size": vocab_size,
    }
    man_abs = _confine_path(
        os.path.join(out_dir_abs, "manifest.json"),
        root_real,
        root_pfx,
        root_nc,
        root_pfx_nc,
        label="manifest_json",
        for_write=True,
    )
    _confined_write_json(man_abs, man, root_pfx)

    # Programmatic Orrery manifest + doc_start verification (including tokenizer_json_sha256 match).
    man_abs = os.path.realpath(man_abs)
    if not man_abs.startswith(root_pfx):
        raise ValueError("manifest_json escapes allowed_root")
    if not tok_dir_abs.startswith(root_pfx):
        raise ValueError("tokenizer_dir escapes allowed_root")
    data_pipeline.verify_manifest(Path(man_abs), tokenizer_dir=Path(tok_dir_abs))
    first_tr_name = data_pipeline.manifest_train_shards(man)[0]["filename"]
    first_tr_abs = _confine_path(
        os.path.join(out_dir_abs, first_tr_name),
        root_real,
        root_pfx,
        root_nc,
        root_pfx_nc,
        label="first_train_shard",
        for_write=False,
    )
    first_tr_abs = os.path.realpath(first_tr_abs)
    if not first_tr_abs.startswith(root_pfx):
        raise ValueError("first_train_shard escapes allowed_root")
    data_pipeline.check_doc_start_present(Path(first_tr_abs), FILE_SEP_ID, "file_sep")

    portable_eval_label = artifact_paths.portable_path(eval_dir_abs, Path(root_real))
    elapsed_s = round(time.perf_counter() - t0, 3)

    proof = {
        "blocked_hits": 0,
        "check_doc_start_present": "PASS",
        "checked_evals": list(eval_index.checked_evals),
        "contam_dropped": int(stats["contam_dropped"]),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "doc_start_verified": [FILE_SEP_ID, "file_sep"],
        "elapsed_seconds": elapsed_s,
        "eval_dir": portable_eval_label,
        "eval_suites_checked": len(eval_index.checked_evals),
        "files_ingested": len(per_file_summary),
        "hf_revisions": revisions_used,
        "licence_class": resolved_licence_class,
        "licence_id": resolved_licence_id,
        "pack_name": preset.key,
        "per_file_summary": per_file_summary,
        "per_source_train_docs": dict(per_source_docs),
        "per_source_train_tokens": dict(per_source_tokens),
        "permissive_non_sa_only": bool(permissive_non_sa_only),
        "stats": dict(stats),
        "train_docs": tot_tr_docs,
        "train_shards_count": len(tr_entries),
        "train_tokens": tot_tr_tok,
        "val_docs": val_docs,
        "val_tokens": val_toks,
        "verify_manifest": "PASS",
    }
    proof_abs = _confine_path(
        os.path.join(out_dir_abs, "DECONTAMINATION-PROOF.json"),
        root_real,
        root_pfx,
        root_nc,
        root_pfx_nc,
        label="decon_proof_json",
        for_write=True,
    )
    _confined_write_json(proof_abs, proof, root_pfx)

    sources_bullet = ", ".join(f"`{r}@{sha}`" for r, sha in sorted(revisions_used.items()))
    notice_md = (
        f"# Attribution Notice - `{preset.key}`\n\n"
        f"- **Sources:** {sources_bullet}\n"
        f"- **Orrery v5 Licence Class:** `{resolved_licence_class}` (`{resolved_licence_id}`)\n"
        f"- **Licence Summary:** {preset.license_summary}\n"
        f"- **Coverage:** `{tot_tr_docs:,}` train documents (`{tot_tr_tok:,}` tokens across "
        f"`{len(tr_entries)}` `uint16` shards) + `{val_docs:,}` validation documents (`{val_toks:,}` tokens).\n"
        f"- **Decontamination:** Filtered against `{len(eval_index.checked_evals)}` held-out Orrery evaluation "
        f"suites (`blocked_hits: 0`, `{int(stats['contam_dropped']):,}` contaminated candidates dropped).\n"
    )
    notice_abs = _confine_path(
        os.path.join(out_dir_abs, "ATTRIBUTION-NOTICE.md"),
        root_real,
        root_pfx,
        root_nc,
        root_pfx_nc,
        label="attribution_notice_md",
        for_write=True,
    )
    _confined_write_text(notice_abs, notice_md, root_pfx)

    _confined_write_json(
        progress_abs,
        {
            "status": "COMPLETE",
            "pack": preset.key,
            "completed_files": len(per_file_summary),
            "rows_seen": int(stats["rows_seen"]),
            "train_docs": tot_tr_docs,
            "val_docs": val_docs,
            "train_tokens": tot_tr_tok,
            "val_tokens": val_toks,
            "contam_dropped": int(stats["contam_dropped"]),
            "elapsed_seconds": elapsed_s,
            "free_gib": _check_disk_floor(out_dir_abs, 0, root_pfx=root_pfx),
            "verify_manifest": "PASS",
        },
        root_pfx,
    )
    return proof


def build_wikipedia_pack(
    *,
    out_dir: Path | str,
    tokenizer_dir: Path | str,
    eval_dir: Path | str,
    allowed_root: Path | str,
    revision: str = WIKIPEDIA_EN_REVISION,
    **kwargs: Any,
) -> dict[str, Any]:
    """Build the Full English Wikipedia (``wikimedia/wikipedia`` ``20231101.en``) pack."""
    return build_pack_from_preset(
        KNOWLEDGE_PACK_PRESETS["wikipedia_en_full"],
        out_dir=out_dir,
        tokenizer_dir=tokenizer_dir,
        eval_dir=eval_dir,
        allowed_root=allowed_root,
        revision_override=revision,
        **kwargs,
    )


def build_common_pile_knowledge_pack(
    pack_key: str,
    *,
    out_dir: Path | str,
    tokenizer_dir: Path | str,
    eval_dir: Path | str,
    allowed_root: Path | str,
    **kwargs: Any,
) -> dict[str, Any]:
    """Build one of the Common Pile v0.1 knowledge or GitHub packs by preset key."""
    if pack_key not in KNOWLEDGE_PACK_PRESETS:
        raise ValueError(f"Unknown pack {pack_key!r}; expected one of {sorted(KNOWLEDGE_PACK_PRESETS)}")
    return build_pack_from_preset(
        KNOWLEDGE_PACK_PRESETS[pack_key],
        out_dir=out_dir,
        tokenizer_dir=tokenizer_dir,
        eval_dir=eval_dir,
        allowed_root=allowed_root,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Build portable, decontaminated Orrery v5 knowledge and permissive GitHub shard packs."
    )
    ap.add_argument(
        "--pack",
        choices=[*KNOWLEDGE_PACK_PRESETS.keys(), "all"],
        default="wikipedia_en_full",
        help="Pack preset to build (or 'all' to build all 5 default knowledge packs into subdirectories of --out-dir).",
    )
    ap.add_argument("--out-dir", required=True, type=Path, help="Output shard directory (or parent root for --pack all).")
    ap.add_argument("--tokenizer-dir", required=True, type=Path, help="Tokenizer directory containing tokenizer.json.")
    ap.add_argument("--eval-dir", required=True, type=Path, help="Directory of held-out evaluation suites.")
    ap.add_argument("--allowed-root", required=True, type=Path, help="Confined directory root dominating all paths.")
    ap.add_argument("--stage-dir", default=None, type=Path, help="Optional temporary download staging directory.")
    ap.add_argument(
        "--permissive-non-sa-only",
        action="store_true",
        help="Filter rows via LicencePolicyV5 to non-ShareAlike classes (public_domain, attribution, permissive).",
    )
    ap.add_argument("--revision", default=None, help="Optional 40-hex commit SHA override for a single-source pack.")
    ap.add_argument(
        "--source-revision",
        action="append",
        default=[],
        metavar="REPO=SHA40",
        help="Pin or override a 40-hex commit SHA for a dataset repo_id (repeatable).",
    )
    ap.add_argument("--num-shards", type=int, default=None, help="Override train bucket/shard count.")
    ap.add_argument("--val-target-tokens", type=int, default=None, help="Override target validation token budget.")
    ap.add_argument(
        "--min-free-bytes",
        type=int,
        default=DEFAULT_MIN_FREE_BYTES,
        help="Minimum free disk space required on the output volume.",
    )
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic bucket and doc-shuffle RNG seed.")
    return ap.parse_args(argv)


def _parse_source_revisions(pairs: Sequence[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in pairs:
        if "=" not in item:
            raise ValueError(f"Expected REPO=SHA40 in --source-revision, got {item!r}")
        repo_id, rev = item.split("=", 1)
        repo_id = repo_id.strip()
        if not repo_id or "/" not in repo_id:
            raise ValueError(f"Invalid dataset repo_id in --source-revision: {repo_id!r}")
        out[repo_id] = validate_hex40_revision(rev.strip(), label=f"{repo_id} revision")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    os.environ.setdefault("HIP_VISIBLE_DEVICES", "-1")
    os.environ.setdefault("ROCR_VISIBLE_DEVICES", "")

    args = parse_args(argv)
    source_revs = _parse_source_revisions(args.source_revision)

    if args.pack == "all":
        if args.revision is not None:
            raise ValueError("--revision cannot be combined with --pack all; use --source-revision REPO=SHA40")
        results: list[dict[str, Any]] = []
        for key in DEFAULT_ALL_PACK_KEYS:
            preset = KNOWLEDGE_PACK_PRESETS[key]
            sub_out = Path(args.out_dir) / preset.out_subdir
            sub_stage = (Path(args.stage_dir) / key) if args.stage_dir is not None else None
            proof = build_pack_from_preset(
                preset,
                out_dir=sub_out,
                tokenizer_dir=args.tokenizer_dir,
                eval_dir=args.eval_dir,
                allowed_root=args.allowed_root,
                stage_dir=sub_stage,
                permissive_non_sa_only=bool(args.permissive_non_sa_only),
                num_shards=args.num_shards,
                val_target_tokens=args.val_target_tokens,
                min_free_bytes=int(args.min_free_bytes),
                seed=int(args.seed),
                source_revisions=source_revs,
            )
            results.append(proof)
        print(_json_dumps({"status": "COMPLETE", "packs": [r["pack_name"] for r in results]}, indent=None), flush=True)
        return 0

    preset = KNOWLEDGE_PACK_PRESETS[args.pack]
    build_kwargs = dict(
        out_dir=args.out_dir,
        tokenizer_dir=args.tokenizer_dir,
        eval_dir=args.eval_dir,
        allowed_root=args.allowed_root,
        stage_dir=args.stage_dir,
        permissive_non_sa_only=bool(args.permissive_non_sa_only),
        num_shards=args.num_shards,
        val_target_tokens=args.val_target_tokens,
        min_free_bytes=int(args.min_free_bytes),
        seed=int(args.seed),
        source_revisions=source_revs,
    )
    if args.pack == "wikipedia_en_full":
        source = _resolve_active_sources(
            preset,
            revision_override=args.revision,
            source_revisions=source_revs,
            sources_override=None,
        )[0]
        proof = build_wikipedia_pack(revision=source.revision, **build_kwargs)
    else:
        proof = build_pack_from_preset(preset, revision_override=args.revision, **build_kwargs)
    print(
        _json_dumps(
            {
                "status": "COMPLETE",
                "pack": proof["pack_name"],
                "licence_class": proof["licence_class"],
                "train_docs": proof["train_docs"],
                "train_tokens": proof["train_tokens"],
                "val_docs": proof["val_docs"],
                "val_tokens": proof["val_tokens"],
            },
            indent=None,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
