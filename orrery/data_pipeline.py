"""Reproducible pretokenized data pipeline and pinned mmap shard loader for Orrery.

Provides:
  - ``prepare_shards`` (also runnable as a CLI): reads documents from a Hugging Face stream
    or from local parquet files (``data_files``) and writes a document-level disjoint ``val.bin``
    and train data. A Hub stream is split by position (the head range the tokenizer was trained
    on, then validation, then training: head-biased). Local parquet files are split by whole row
    groups: the tokenizer's and the validation set's row groups are taken at a fixed stride over
    all files (``row_group_stride_order``) and training reads every remaining row group. Train output
    is either one ``train.bin`` (legacy, manifest format 1) or numbered
    ``train_000.bin, train_001.bin, ...`` shards (manifest format 2) of uint16 tokens packed
    as ``<bos> ... <eos>`` (matching ``PackedTokenStream``), with a SHA-256 verified
    ``manifest.json``. Multi-shard prep shuffles documents inside each shard with a seed,
    rewrites the manifest after every finished shard, and can resume/append.
  - ``PinnedShardLoader``: mmaps one or more uint16 shards as a single token stream,
    partitions it into disjoint contiguous slices across ``world_size`` workers, stages
    batches into a reusable ring of pinned host int64 buffers for ``non_blocking=True`` H2D
    transfers (a CUDA event per ring slot keeps a buffer from being refilled before its copy
    has finished), supports ``set_shape`` without losing cursor position, refuses to wrap into a
    second epoch unless ``allow_epochs=True`` (each later epoch starts at a seeded random
    offset), and exposes an exact ``state_dict`` / ``load_state_dict``.
  - ``load_val_tokens``: a fixed validation slice defined in tokens (independent of batch
    size and sequence length). ``load_val_batches`` is the older batch-count form.
"""
from __future__ import annotations

import argparse
import bisect
import glob
import hashlib
import json
import math
import os
import stat
import sys
import tempfile
import time
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Collection, Iterable, Iterator, Mapping, Sequence

import numpy as np
import torch
from transformers import PreTrainedTokenizerFast

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orrery.document_prompts import encode_document_prompt as encode_document_prompt
from orrery.document_prompts import encode_literal_batch as encode_literal_batch
from orrery.document_prompts import resolve_doc_start as resolve_doc_start


MANIFEST_FORMAT_VERSION = 1  # single train.bin
MANIFEST_FORMAT_VERSION_SHARDED = 2  # train_000.bin, train_001.bin, ...
DEFAULT_VAL_TOKENS = 2_097_152
DEFAULT_VAL_DOCS = 1500  # Hub-stream / dataset_iter validation size (documents)
DEFAULT_SPLIT_SEED = 1337
UINT16_MAX = np.iinfo(np.uint16).max


def compute_file_sha256(path: str | Path) -> str:
    """Compute hex SHA-256 of a file using streaming C-accelerated file_digest."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Expected file does not exist: {file_path}")
    with file_path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def resolve_tokenizer_json(tokenizer_dir: str | Path) -> Path:
    """Resolve ``tokenizer.json`` from either a tokenizer directory or direct file path."""
    p = Path(tokenizer_dir)
    if p.is_file():
        return p
    tok_json = p / "tokenizer.json"
    if not tok_json.is_file():
        raise FileNotFoundError(f"tokenizer.json not found in {p}")
    return tok_json


def compute_tokenizer_sha256(tokenizer_dir: str | Path) -> str:
    """Compute SHA-256 of ``tokenizer.json`` inside ``tokenizer_dir``."""
    return compute_file_sha256(resolve_tokenizer_json(tokenizer_dir))


TOKENIZER_SIDECAR_FILES = ("special_tokens_map.json", "tokenizer_build.json", "tokenizer_config.json")


def compute_tokenizer_sidecars_sha256(tokenizer_dir: str | Path) -> str:
    """SHA-256 over the tokenizer's behaviour and provenance sidecars next to ``tokenizer.json``.

    Covers ``special_tokens_map.json`` (EOS and other special tokens), ``tokenizer_config.json`` and
    ``tokenizer_build.json`` (which documents the tokenizer consumed). ``compute_tokenizer_sha256`` hashes only
    ``tokenizer.json``, so a changed sidecar left it unchanged. The digest covers each name with the hash of its
    bytes, or a marker when the file is absent, so adding, removing and editing a sidecar all change it.
    """
    p = Path(tokenizer_dir)
    base = p.parent if p.is_file() else p
    h = hashlib.sha256()
    for name in TOKENIZER_SIDECAR_FILES:
        f = base / name
        part = compute_file_sha256(f) if f.is_file() else "absent"
        h.update(f"{name}\x00{part}\n".encode("ascii"))
    return h.hexdigest()


def load_manifest(manifest_path: str | Path) -> dict[str, Any]:
    """Load and parse ``manifest.json``."""
    p = Path(manifest_path)
    if not p.is_file():
        raise FileNotFoundError(f"Manifest not found: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def manifest_train_shards(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the ordered train shard records for either manifest format.

    Format 1 has a single ``shards["train"]`` record (``train.bin``); format 2 lists numbered
    shards under ``shards["train_shards"]``.
    """
    shards = manifest.get("shards", {})
    listed = shards.get("train_shards")
    if isinstance(listed, list):
        return [dict(info) for info in listed]
    single = shards.get("train")
    if isinstance(single, dict):
        return [dict(single)]
    return []


def check_doc_start_present(shard: Path, doc_start_id: int, kind: str, scan_tokens: int = 4_000_000) -> None:
    """Raise ``ValueError`` if ``doc_start_id`` never occurs in the first ``scan_tokens`` tokens of ``shard``.

    Document-boundary features (--intra-doc-mask, --doc-shuffle, --fim-rate) split on this id; if the shards never
    contain it they silently do nothing.
    """
    mm = np.memmap(shard, dtype=np.dtype("<u2"), mode="r")
    try:
        # no named view of the map: on Windows a live view keeps the file handle open past this function
        found = bool((mm[: int(scan_tokens)] == doc_start_id).any())
    finally:
        del mm
    if not found:
        raise ValueError(
            f"document-start id {doc_start_id} ({kind}) does not occur in the first {scan_tokens:,} tokens of {shard}: "
            "--intra-doc-mask and --doc-shuffle would silently do nothing, and --fim-rate would cut across documents"
        )


VERIFIED_CACHE_NAME = ".verified_sha256.json"
_VERIFIED_CACHE_VERSION = 1


def _stat_identity(st: os.stat_result) -> dict[str, int]:
    return {
        "size": int(st.st_size),
        "mtime_ns": int(st.st_mtime_ns),
        "ctime_ns": int(st.st_ctime_ns),
        "st_ino": int(st.st_ino),
    }


def _load_verified_cache(cache_path: Path) -> dict[str, dict[str, Any]]:
    """Read the sidecar; any problem (missing is silent, anything else warns) yields an empty cache."""
    try:
        raw = cache_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    except OSError as exc:
        warnings.warn(f"verified-hash cache {cache_path} unreadable ({exc}); hashing every shard", stacklevel=3)
        return {}
    try:
        doc = json.loads(raw)
        shards = doc["shards"]
        if not isinstance(shards, dict) or not all(isinstance(v, dict) for v in shards.values()):
            raise ValueError("'shards' must map filenames to objects")
    except (ValueError, KeyError, TypeError) as exc:
        warnings.warn(
            f"verified-hash cache {cache_path} is corrupt ({type(exc).__name__}: {exc}); hashing every shard",
            stacklevel=3,
        )
        return {}
    version = doc.get("version")
    if type(version) is not int or version != _VERIFIED_CACHE_VERSION:  # a bool (True == 1) is not a version
        warnings.warn(
            f"verified-hash cache {cache_path} has unsupported version {version!r} "
            f"(expected {_VERIFIED_CACHE_VERSION}); hashing every shard",
            stacklevel=3,
        )
        return {}
    return shards


def _ctime_is_change_time() -> bool:
    """True where ``st_ctime`` is the inode change time (POSIX); on Windows it is the creation time."""
    return os.name != "nt"


def _cache_entry_trusted(entry: Any, expected_sha: str, st: os.stat_result) -> bool:
    """True only if the entry vouches for exactly this digest and this file state.

    Compared: size, mtime_ns, the inode when the filesystem reports one, and (POSIX only) ctime_ns, which any
    write, utime or rename bumps. An entry without ``ctime_ns`` is untrusted on POSIX.
    """
    if not isinstance(entry, dict) or entry.get("sha256") != expected_sha:
        return False
    if entry.get("size") != int(st.st_size) or entry.get("mtime_ns") != int(st.st_mtime_ns):
        return False
    ino_then, ino_now = entry.get("st_ino"), int(st.st_ino)
    if ino_now != 0 and ino_then != ino_now:
        return False
    if _ctime_is_change_time() and entry.get("ctime_ns") != int(st.st_ctime_ns):
        return False
    return True


def _write_verified_cache(cache_path: Path, shards: dict[str, dict[str, Any]], temp_dir: Path) -> None:
    """Atomic write (temp file + os.replace); failure warns and leaves any previous cache untouched."""
    tmp_name: str | None = None
    try:
        fd, tmp_name = tempfile.mkstemp(prefix=cache_path.name + ".", suffix=".tmp", dir=temp_dir)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"version": _VERIFIED_CACHE_VERSION, "shards": shards}, f, indent=1, sort_keys=True)
        os.replace(tmp_name, cache_path)
        tmp_name = None
    except OSError as exc:
        warnings.warn(f"verified-hash cache {cache_path} not written ({exc}); the next run hashes again", stacklevel=3)
    finally:
        if tmp_name is not None:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


_MAX_HASH_ATTEMPTS = 3


def is_network_or_device_path(value: Any) -> bool:
    """Lexical test (no filesystem access): True for a value that could name a network host or a device.

    Refused: anything starting with a backslash (UNC ``\\\\host``, ``\\\\?\\``, ``\\\\.\\``, the NT forms
    ``\\??\\UNC\\host``, and a drive-less rooted path), anything starting with ``//``, and on Windows a single
    leading ``/`` too. Only a drive-absolute path (``C:\\...``) or a relative path passes. Probing such a path
    (stat, is_file, realpath) on Windows opens an SMB connection to the named host and leaks the user's NTLM hash.
    """
    if not isinstance(value, str):
        return False
    if value.startswith("\\") or value.startswith("//"):
        return True
    return os.name == "nt" and value.startswith("/")


def relative_tokenizer_dir(tokenizer_dir: str | Path, manifest_dir: str | Path) -> str:
    """Store a usable manifest-relative path without exposing a workstation account path."""
    target = Path(os.path.abspath(tokenizer_dir))
    base = Path(os.path.abspath(manifest_dir))
    staging_help = "Stage the tokenizer beside the shards on the same volume and pass --tokenizer-dir."
    try:
        relative = Path(os.path.relpath(target, base))
    except ValueError:
        raise ValueError(f"Could not make tokenizer_dir relative to the manifest. {staging_help}") from None
    shared = Path(os.path.commonpath((target, base)))
    shared_parts = len(shared.parts)
    exposes_root_home = target.anchor == "/" and target.parts[1:2] == ("root",) and shared_parts == 1
    exposes_account = any(
        part.lower() in ("users", "home") and shared_parts <= i + 1 for i, part in enumerate(target.parts[:-1])
    )
    if exposes_root_home or exposes_account:
        raise ValueError(f"The relative tokenizer_dir would expose an account path. {staging_help}")
    return relative.as_posix()


def resolve_manifest_tokenizer_dir(value: Any, manifest_path: Path) -> Path | None:
    """Resolve a runtime manifest's tokenizer path without probing it."""
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"The manifest {manifest_path} has an invalid tokenizer_dir {value!r}. "
            "Pass --tokenizer-dir explicitly."
        )
    if is_network_or_device_path(value):
        raise ValueError(
            f"The manifest {manifest_path} names tokenizer_dir {value!r}, a network or device "
            f"path; refusing to touch it. Pass --tokenizer-dir explicitly."
        )
    if value.startswith("<WORK>"):
        raise ValueError(
            f"The manifest {manifest_path} contains a publication label for tokenizer_dir. "
            "Pass --tokenizer-dir explicitly."
        )
    return manifest_path.parent / value


def require_plain_shard_name(fname: Any, manifest_path: Path) -> None:
    """Lexical refusal of a manifest-supplied shard name, with NO filesystem access.

    Only a bare file name is accepted: no path separator of either kind (which also excludes absolute paths, UNC and
    ``//`` prefixes and Windows device paths), no drive or stream colon, no ``.``/``..``. This must run
    before any stat/realpath/is_file on the name: on Windows those calls on a UNC path open an SMB connection and
    leak the user's NTLM hash to the server the manifest names.
    """
    if (
        not isinstance(fname, str)
        or not fname
        or "/" in fname
        or "\\" in fname
        or ":" in fname
        or "\x00" in fname
        or fname in (".", "..")
    ):
        raise ValueError(
            f"Shard filename {fname!r} in {manifest_path} must be a plain file name inside the data directory "
            f"(no path separators, drive, UNC prefix or '..')."
        )


def _require_shard_inside_dir(fname: str, shard_path: Path, data_dir: Path, manifest_path: Path) -> None:
    """Refuse a shard that is a link resolving outside the data dir (the name itself is vetted lexically first)."""
    require_plain_shard_name(fname, manifest_path)
    real_dir = os.path.normcase(os.path.realpath(data_dir))
    real_file = os.path.normcase(os.path.realpath(shard_path))
    try:
        inside = os.path.commonpath([real_dir, real_file]) == real_dir
    except ValueError:  # different drives
        inside = False
    if not inside:
        raise ValueError(
            f"Shard {fname!r} in {manifest_path} resolves to {os.path.realpath(shard_path)}, outside the data directory "
            f"{os.path.realpath(data_dir)} (a symlink or junction pointing out of it)."
        )


def verify_manifest(
    manifest_or_dir: str | Path,
    tokenizer_dir: str | Path | None = None,
    *,
    allow_incomplete: bool = False,
    progress: Callable[[str], None] | None = None,
    use_cache: bool = False,
    cache_stats: dict[str, int] | None = None,
    trust_cache: bool = True,
) -> dict[str, Any]:
    """Validate shard existence, sizes, SHA-256 digests, doc disjointness, and optional tokenizer hash.

    ``progress`` (if given) is called with one line before each shard file is hashed.

    A manifest marked ``"complete": false`` (a multi-shard prep that stopped before its token target)
    is refused unless ``allow_incomplete=True`` (``--allow-incomplete-data``); its finished shards are
    valid, but it holds less data than was asked for.

    ``use_cache=True`` lets a shard skip hashing when ``<data dir>/.verified_sha256.json`` records that this
    exact manifest digest was verified for a file with the same size, mtime_ns, (when the filesystem
    reports one) inode and, on POSIX, ctime_ns. Anything else is hashed in full and the entry refreshed on success; a shard that
    fails is never cached. A cache that is corrupt or cannot be written warns and falls back to full hashing.
    An in-place edit that preserves size, mtime and inode defeats the cache on Windows, where ``st_ctime`` is the
    creation time and no ctime check is made; on POSIX the ctime check catches it. ``use_cache=False`` (default) never
    reads or writes the sidecar. ``use_cache=True, trust_cache=False`` is the refresh mode: the sidecar is never
    read or trusted, every shard is hashed, and the sidecar is rewritten from scratch on success (a failure to
    write it only warns). On a mismatch it also writes the shards verified so far (without the failed one) before raising. ``cache_stats`` (if given) receives ``hashed`` and ``trusted`` counts.
    """
    p = Path(manifest_or_dir)
    manifest_path = p / "manifest.json" if p.is_dir() else p
    out_dir = manifest_path.parent
    manifest = load_manifest(manifest_path)

    if manifest.get("complete") is False and not allow_incomplete:
        have = manifest.get("token_counts", {}).get("train")
        want = manifest.get("target_train_tokens")
        raise ValueError(
            f"Data prep in {manifest_path} is incomplete ({have} of {want} train tokens written). "
            f"Finish it (data_pipeline.py --resume) or pass --allow-incomplete-data to use what is there."
        )

    finalized = manifest.get("finalized")
    if finalized is not None:
        # The form written by finalize_exhausted_prep: complete, target = the actual count, reason recorded.
        actual_train = manifest.get("token_counts", {}).get("train")
        if (
            not isinstance(finalized, dict)
            or finalized.get("reason") != "source_exhausted"
            or manifest.get("complete") is not True
            or actual_train is None
            or manifest.get("target_train_tokens") != actual_train
        ):
            raise ValueError(
                f"Invalid finalized record in {manifest_path}: finalized={finalized!r}, complete={manifest.get('complete')!r}, "
                f"target_train_tokens={manifest.get('target_train_tokens')!r}, token_counts.train={actual_train!r}"
            )

    doc_ranges = manifest.get("doc_ranges", {})
    skip_rng = doc_ranges.get("tokenizer_skip")
    val_rng = doc_ranges.get("val")
    train_rng = doc_ranges.get("train")
    split = manifest.get("row_group_split")
    if split is not None:
        # Local parquet source: tokenizer, validation and training are disjoint sets of whole row groups.
        if not (isinstance(train_rng, list) and len(train_rng) == 2 and train_rng[0] == 0 and train_rng[0] < train_rng[1]):
            raise ValueError(f"Invalid doc_ranges in {manifest_path}: {doc_ranges!r}")
        try:
            tok_groups = {(int(f), int(g)) for f, g in split["tokenizer"]}
            val_groups = {(int(f), int(g)) for f, g in split["val"]}
            excluded = {(int(f), int(g)) for f, g in split["excluded_from_train"]}
            listed = len(split["tokenizer"]) + len(split["val"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid row group split in {manifest_path}: {type(exc).__name__}: {exc}") from exc
        if (
            split.get("disjoint") is not True
            or not val_groups
            or tok_groups & val_groups
            or excluded != tok_groups | val_groups
            or listed != len(excluded)
            or len(split["excluded_from_train"]) != len(excluded)
        ):
            raise ValueError(
                f"Row group split in {manifest_path} is not disjoint: {len(tok_groups)} tokenizer and "
                f"{len(val_groups)} validation row groups share {sorted(tok_groups & val_groups)}; "
                f"{len(excluded)} are excluded from training (disjoint={split.get('disjoint')!r})."
            )
    else:
        if not (
            isinstance(skip_rng, list)
            and len(skip_rng) == 2
            and isinstance(val_rng, list)
            and len(val_rng) == 2
            and isinstance(train_rng, list)
            and len(train_rng) == 2
        ):
            raise ValueError(f"Invalid doc_ranges in {manifest_path}: {doc_ranges!r}")

        if not (skip_rng[0] == 0 and skip_rng[1] <= val_rng[0] and val_rng[0] < val_rng[1] and val_rng[1] <= train_rng[0] and train_rng[0] < train_rng[1]):
            raise ValueError(
                f"Document ranges are not strictly ordered and disjoint in {manifest_path}: "
                f"skip={skip_rng}, val={val_rng}, train={train_rng}"
            )

    if tokenizer_dir is not None:
        actual_tok_sha = compute_tokenizer_sha256(tokenizer_dir)
        expected_tok_sha = manifest.get("tokenizer_json_sha256")
        if actual_tok_sha != expected_tok_sha:
            raise ValueError(
                f"Tokenizer SHA-256 mismatch for {manifest_path}: "
                f"expected {expected_tok_sha}, got {actual_tok_sha}"
            )

    shards = manifest.get("shards", {})
    val_info = shards.get("val")
    if not isinstance(val_info, dict):
        raise ValueError(f"Missing shard metadata for 'val' in {manifest_path}")
    train_infos = manifest_train_shards(manifest)
    if not train_infos:
        raise ValueError(f"Missing shard metadata for 'train' in {manifest_path}")

    is_sharded = isinstance(shards.get("train_shards"), list)
    first_start: int | None = None
    prev_end: int | None = None
    for info in train_infos:
        rng = info.get("doc_range")
        if rng is None:
            if is_sharded:
                raise ValueError(f"Missing doc_range for train shard {info.get('filename')!r} in {manifest_path}")
            continue
        if not (isinstance(rng, list) and len(rng) == 2 and rng[0] < rng[1]):
            raise ValueError(f"Invalid doc_range for {info.get('filename')} in {manifest_path}: {rng!r}")
        if rng[0] < train_rng[0] or rng[1] > train_rng[1] or (prev_end is not None and rng[0] != prev_end):
            raise ValueError(
                f"Train shard doc ranges are not contiguous and disjoint in {manifest_path}: "
                f"{info.get('filename')} has {rng}, previous shard ended at {prev_end}, train={train_rng}"
            )
        if first_start is None:
            first_start = int(rng[0])
        prev_end = int(rng[1])
    if first_start is not None and (first_start != int(train_rng[0]) or prev_end != int(train_rng[1])):
        raise ValueError(
            f"Train shard doc ranges [{first_start}, {prev_end}) do not cover doc_ranges.train={train_rng} "
            f"in {manifest_path}"
        )

    token_counts = manifest.get("token_counts", {})
    expected_val_total = token_counts.get("val")
    actual_val_total = int(val_info["num_tokens"])
    if expected_val_total is not None and int(expected_val_total) != actual_val_total:
        raise ValueError(
            f"Validation token count mismatch in {manifest_path}: token_counts.val={expected_val_total}, "
            f"shards.val.num_tokens={actual_val_total}"
        )

    expected_train_total = token_counts.get("train")
    actual_train_total = sum(int(info["num_tokens"]) for info in train_infos)
    if expected_train_total is not None and int(expected_train_total) != actual_train_total:
        raise ValueError(
            f"Train token count mismatch in {manifest_path}: token_counts.train={expected_train_total}, "
            f"sum of shards={actual_train_total}"
        )

    seen_filenames: set[str] = set()
    seen_ids: dict[tuple[int, int], str] = {}
    all_infos = [val_info, *train_infos]
    cache_path = out_dir / VERIFIED_CACHE_NAME
    # Interrupted cache writes must leave an exclusively owned publication directory usable.
    cache_temp_dir = out_dir.parent if manifest.get("dataset") == "orrery-multilang-code-v1" else out_dir
    cached_shards = _load_verified_cache(cache_path) if (use_cache and trust_cache) else {}
    new_cache = dict(cached_shards)
    hashed = trusted = 0
    for position, info in enumerate(all_infos, start=1):
        fname = info.get("filename")
        if not isinstance(fname, str) or not fname:
            raise ValueError(f"Invalid shard filename {fname!r} in {manifest_path}")
        require_plain_shard_name(fname, manifest_path)
        if fname in seen_filenames:
            raise ValueError(f"Duplicate shard filename {fname!r} in {manifest_path}")
        seen_filenames.add(fname)
        shard_path = out_dir / fname
        _require_shard_inside_dir(fname, shard_path, out_dir, manifest_path)
        if not shard_path.is_file():
            raise FileNotFoundError(f"Shard file missing: {shard_path}")
        st_id = shard_path.stat()
        if st_id.st_ino != 0:  # a filesystem that reports no inode numbers cannot tell files apart: skip it
            identity = (st_id.st_dev, st_id.st_ino)
            if identity in seen_ids:
                raise ValueError(
                    f"Shard {fname!r} in {manifest_path} is the same file as {seen_ids[identity]!r} "
                    f"(an alias by link); train and validation shards must be distinct files."
                )
            seen_ids[identity] = fname
        actual_bytes = shard_path.stat().st_size
        expected_bytes = int(info["num_bytes"])
        expected_tokens = int(info["num_tokens"])
        if expected_tokens < 1 or actual_bytes != expected_bytes or expected_bytes != expected_tokens * 2:
            raise ValueError(
                f"Shard byte size mismatch for {shard_path}: "
                f"disk={actual_bytes}, manifest_bytes={expected_bytes}, manifest_tokens={expected_tokens}"
            )
        st_before = shard_path.stat()
        if use_cache and trust_cache and _cache_entry_trusted(cached_shards.get(fname), info["sha256"], st_before):
            trusted += 1
            continue
        if progress is not None:
            progress(f"hashing {fname} ({position}/{len(all_infos)}, {expected_bytes:,} bytes)")
        # The digest must describe the bytes the loader will read: if the file's identity changed while it
        # was being hashed, hash the current bytes again, and give up if it never holds still.
        for attempt in range(_MAX_HASH_ATTEMPTS):
            if attempt:
                st_before = shard_path.stat()
            actual_sha = compute_file_sha256(shard_path)
            hashed += 1
            st_after = shard_path.stat()
            if _stat_identity(st_after) == _stat_identity(st_before):
                break
        else:
            new_cache.pop(fname, None)
            if use_cache:
                _write_verified_cache(cache_path, new_cache, cache_temp_dir)
            raise ValueError(
                f"Shard {shard_path} changed while it was being verified ({_MAX_HASH_ATTEMPTS} attempts); "
                f"its contents are not stable, so no digest can vouch for them. Stop whatever is writing it."
            )
        if actual_sha != info["sha256"]:
            new_cache.pop(fname, None)
            if use_cache:
                # Keep shards verified so far; drop any entry that could vouch for the file that just failed.
                _write_verified_cache(cache_path, new_cache, cache_temp_dir)
            raise ValueError(
                f"Shard SHA-256 mismatch for {shard_path}: "
                f"expected {info['sha256']}, got {actual_sha}"
            )
        # Only a state that held still while it was hashed is recorded (checked by the loop above).
        new_cache[fname] = {"sha256": actual_sha, **_stat_identity(st_after)}

    if cache_stats is not None:
        cache_stats["hashed"] = hashed
        cache_stats["trusted"] = trusted
    if use_cache and (hashed or new_cache != cached_shards):
        _write_verified_cache(cache_path, new_cache, cache_temp_dir)
    return manifest


def resolve_data_files(spec: str | Path | Sequence[str | Path]) -> list[Path]:
    """Resolve ``--data-files`` to parquet files in a fixed order.

    ``spec`` is a directory (its ``*.parquet`` files, not recursive), a glob pattern, one file, or a
    sequence of those. The result is de-duplicated and sorted by file name, then by full path, so the
    document order does not depend on directory listing order. Raises ``FileNotFoundError`` if nothing
    matches.
    """
    items = [spec] if isinstance(spec, (str, os.PathLike)) else list(spec)
    found: dict[str, Path] = {}
    for item in items:
        path = Path(item)
        if path.is_dir():
            matches = [m for m in path.glob("*.parquet") if m.is_file()]
        elif path.is_file():
            matches = [path]
        else:
            matches = [Path(m) for m in glob.glob(str(item)) if Path(m).is_file()]
        for match in matches:
            resolved = match.resolve()
            found[str(resolved)] = resolved
    if not found:
        raise FileNotFoundError(f"No parquet data files match {spec!r}")
    return sorted(found.values(), key=lambda f: (f.name, str(f)))


def describe_data_files(files: Sequence[str | Path]) -> list[dict[str, Any]]:
    """Name, byte size and row count (from the parquet footer; no column data is read) of each file."""
    import pyarrow.parquet as pq

    out: list[dict[str, Any]] = []
    for f in files:
        path = Path(f)
        out.append(
            {"name": path.name, "num_bytes": path.stat().st_size, "num_rows": int(pq.read_metadata(path).num_rows)}
        )
    return out


def _read_parquet_row_group(parquet_file: Any, index: int, text_field: str) -> Any:
    """Read one row group's text column as a ``pyarrow.Table`` (the only place column data is read)."""
    return parquet_file.read_row_group(index, columns=[text_field])


def list_parquet_row_groups(files: Sequence[str | Path]) -> list[tuple[int, int, int]]:
    """``(file_index, row_group_index, num_rows)`` of every row group, in file order then group order.

    Reads the footers only (no column data). ``file_index`` is the position in ``files``.
    """
    import pyarrow.parquet as pq

    groups: list[tuple[int, int, int]] = []
    for file_index, f in enumerate(files):
        meta = pq.read_metadata(str(f))
        for index in range(meta.num_row_groups):
            groups.append((file_index, index, int(meta.row_group(index).num_rows)))
    return groups


def row_group_stride_order(
    groups: Sequence[tuple[int, int, int]],
    seed: int,
) -> tuple[list[tuple[int, int]], dict[str, int]]:
    """Order in which row groups are taken for the tokenizer sample and the validation set.

    The ``G`` non-empty row groups, numbered in file order, are visited at a fixed stride:
    ``position_i = (start + i * step) mod G``, with ``step`` the integer nearest to ``G / golden
    ratio`` that is coprime with ``G`` (so every group is visited exactly once) and ``start`` taken
    from a SHA-256 of ``seed`` and the row-group table. With that stride the first ``n`` groups, for
    any ``n``, lie roughly evenly over the whole corpus, which is what is needed here: how many
    groups hold the tokenizer's byte target is only known once they have been read.

    Deterministic: depends only on ``seed`` and ``groups`` (file order, groups per file, rows per
    group). Returns ``(order, info)``; ``info`` holds ``seed``, ``num_row_groups``, ``start``, ``step``.
    """
    usable = [(int(f), int(g)) for f, g, rows in groups if int(rows) > 0]
    count = len(usable)
    info = {"seed": int(seed), "num_row_groups": count, "start": 0, "step": 1}
    if count == 0:
        return [], info
    table = json.dumps([int(seed), [[int(f), int(g), int(rows)] for f, g, rows in groups]], separators=(",", ":"))
    start = int.from_bytes(hashlib.sha256(table.encode("utf-8")).digest()[:8], "big") % count
    step = max(1, round(count * 0.6180339887498949))
    while math.gcd(step, count) != 1:
        step += 1
    info.update(start=start, step=step)
    return [usable[(start + i * step) % count] for i in range(count)], info


def _open_parquet_text_file(path: str | Path, text_field: str) -> Any:
    """Open one parquet file for reading ``text_field``; the caller closes it. Raises if the column is absent."""
    import pyarrow.parquet as pq

    parquet_file = pq.ParquetFile(str(path))
    if text_field not in parquet_file.schema_arrow.names:
        names = parquet_file.schema_arrow.names
        parquet_file.close()
        raise ValueError(f"{path} has no column {text_field!r} (columns: {names})")
    return parquet_file


def iter_parquet_documents(
    files: Sequence[str | Path],
    text_field: str = "text",
    skip_rows: int = 0,
    exclude_row_groups: Collection[tuple[int, int]] | None = None,
    read_log: list[tuple[int, int]] | None = None,
) -> Iterator[dict[str, str]]:
    """Yield ``{text_field: text}`` for the rows of ``files``, in the given file order and row order.

    Reads one row group of the text column at a time, so memory is bounded by the largest row group
    (never a whole file). A null cell yields an empty string, keeping row indices exact.

    ``exclude_row_groups`` holds ``(file_index, row_group_index)`` pairs that are left out whole:
    they are neither read nor counted. ``skip_rows`` then skips that many leading rows of what
    remains, using the footers' row counts, without reading the row groups that are skipped whole.
    ``read_log`` (optional) receives the ``(file_index, row_group_index)`` of every row group whose
    data is read, just before the read.

    Ownership: opens each file only while iterating over it and closes it afterwards (also when the
    generator is closed early). Single-threaded.
    """
    import pyarrow.parquet as pq

    excluded = {(int(f), int(g)) for f, g in (exclude_row_groups or ())}
    to_skip = max(0, int(skip_rows))
    for file_index, f in enumerate(files):
        parquet_file = pq.ParquetFile(str(f))
        try:
            meta = parquet_file.metadata
            column_checked = False
            for index in range(meta.num_row_groups):
                if (file_index, index) in excluded:
                    continue
                group_rows = meta.row_group(index).num_rows
                if to_skip >= group_rows:
                    to_skip -= group_rows
                    continue
                if not column_checked:
                    if text_field not in parquet_file.schema_arrow.names:
                        raise ValueError(f"{f} has no column {text_field!r} (columns: {parquet_file.schema_arrow.names})")
                    column_checked = True
                if read_log is not None:
                    read_log.append((file_index, index))
                texts = _read_parquet_row_group(parquet_file, index, text_field).column(0).to_pylist()
                if to_skip:
                    texts = texts[to_skip:]
                    to_skip = 0
                for text in texts:
                    yield {text_field: text if isinstance(text, str) else ""}
        finally:
            parquet_file.close()


def iter_parquet_row_groups(
    files: Sequence[str | Path],
    groups: Iterable[tuple[int, int]],
    text_field: str = "text",
    read_log: list[tuple[int, int]] | None = None,
) -> Iterator[dict[str, str]]:
    """Yield ``{text_field: text}`` for every row of the listed row groups, in the order listed.

    ``groups`` holds ``(file_index, row_group_index)`` pairs and is consumed lazily, one row group at
    a time; ``read_log`` (optional) receives each pair just before its data is read, so after an early
    stop it lists exactly the row groups that were read (the last one possibly only partly yielded).
    A null cell yields an empty string.

    Ownership: keeps one file open at a time and closes it when the order moves to another file, at
    the end, and when the generator is closed early. Single-threaded.
    """
    open_index: int | None = None
    parquet_file: Any = None
    try:
        for file_index, group_index in groups:
            file_index, group_index = int(file_index), int(group_index)
            if file_index != open_index:
                if parquet_file is not None:
                    parquet_file.close()
                    parquet_file = None
                parquet_file = _open_parquet_text_file(files[file_index], text_field)
                open_index = file_index
            if read_log is not None:
                read_log.append((file_index, group_index))
            texts = _read_parquet_row_group(parquet_file, group_index, text_field).column(0).to_pylist()
            for text in texts:
                yield {text_field: text if isinstance(text, str) else ""}
    finally:
        if parquet_file is not None:
            parquet_file.close()


def row_groups_covering_head(groups: Sequence[tuple[int, int, int]], head_rows: int) -> list[tuple[int, int]]:
    """Row groups that hold any of the first ``head_rows`` rows of the files (whole groups, file order)."""
    covering: list[tuple[int, int]] = []
    first_row = 0
    for file_index, index, rows in groups:
        if first_row >= head_rows:
            break
        if rows > 0:
            covering.append((int(file_index), int(index)))
        first_row += int(rows)
    return covering


def load_tokenizer_build_record(tokenizer_dir: str | Path) -> dict[str, Any] | None:
    """Return ``tokenizer_build.json`` (written when a tokenizer is trained here), or None if absent."""
    p = Path(tokenizer_dir)
    record = (p if p.is_dir() else p.parent) / "tokenizer_build.json"
    if not record.is_file():
        return None
    loaded = json.loads(record.read_text(encoding="utf-8"))
    return loaded if isinstance(loaded, dict) else None


def _same_document_source(
    build: dict[str, Any],
    dataset: str,
    config: str,
    dataset_revision: str | None,
    data_files: list[dict[str, Any]] | None,
    split: str = "train",
) -> bool:
    """True when a tokenizer build record names the same document stream as this prep.

    Local files: same names and sizes in the same order (``split`` is only a label there: the files
    are the stream). Hub dataset: same dataset, config and split, and the same revision when both are
    recorded. A build record without ``split`` was streamed from ``train`` (the only split the
    tokenizer builder reads).
    """
    build_files = build.get("data_files")
    if data_files is not None or build_files:
        if data_files is None or not isinstance(build_files, list):
            return False
        compare_rows = all("num_rows" in f for f in data_files) and all(
            isinstance(f, dict) and "num_rows" in f for f in build_files
        )
        if compare_rows:
            mine = [(f["name"], int(f["num_bytes"]), int(f["num_rows"])) for f in data_files]
            theirs = [(f.get("name"), int(f.get("num_bytes", -1)), int(f.get("num_rows", -1))) for f in build_files]
        else:
            mine = [(f["name"], int(f["num_bytes"])) for f in data_files]
            theirs = [(f.get("name"), int(f.get("num_bytes", -1))) for f in build_files]
        return mine == theirs
    if build.get("dataset") != dataset or build.get("dataset_config") != config:
        return False
    if (build.get("split") or "train") != split:
        return False
    build_revision = build.get("dataset_revision")
    return not (build_revision and dataset_revision and build_revision != dataset_revision)


def _pack_to_uint16_bytes(token_ids: list[int]) -> bytes:
    """Validate token ID bounds and serialize as little-endian uint16 bytes."""
    if not token_ids:
        return b""
    arr64 = np.asarray(token_ids, dtype=np.int64)
    min_id = int(arr64.min())
    max_id = int(arr64.max())
    if min_id < 0 or max_id > UINT16_MAX:
        raise ValueError(
            f"Token IDs out of uint16 range [0, {UINT16_MAX}]: min={min_id}, max={max_id}"
        )
    return arr64.astype(np.dtype("<u2"), copy=False).tobytes()


# A legacy single train.bin shuffled with ``shuffle_seed`` holds every packed document in RAM until the end.
LEGACY_SHUFFLE_MAX_TOKENS = 500_000_000


def _resolve_dataset_revision(
    dataset: str,
    revision: str | None,
    *,
    attempts: int = 3,
    backoff_seconds: float = 2.0,
) -> str | None:
    """Return the dataset git revision to pin: the explicit one, else the Hub's current commit, else None.

    A failed Hub lookup is retried ``attempts`` times (``backoff_seconds`` * attempt number apart). If every
    attempt fails the stream is NOT pinned, and a loud warning says so; the manifest then records
    ``dataset_revision: null``, which ``prepare_shards`` refuses to resume (see ``_recorded_dataset_revision``).
    """
    if revision:
        return str(revision)
    last_error: Exception | None = None
    for attempt in range(1, max(1, int(attempts)) + 1):
        try:
            from huggingface_hub import HfApi

            sha = HfApi().dataset_info(dataset).sha
            return str(sha) if sha else None
        except Exception as exc:  # noqa: BLE001 - network, rate limit, auth: all mean "could not pin"; retried then reported
            last_error = exc
            if attempt < attempts:
                time.sleep(float(backoff_seconds) * attempt)
    print(
        f"WARNING: could not resolve the Hub revision of {dataset!r} after {attempts} attempts ({last_error!r}); "
        f"the stream is UNPINNED (latest revision) and the manifest will record dataset_revision=null. "
        f"Pass --dataset-revision to pin it.",
        file=sys.stderr,
        flush=True,
    )
    return None


_NO_RECORDED_REVISION = object()


def _recorded_dataset_revision(out_path: Path, dataset: str) -> Any:
    """The ``dataset_revision`` of the earlier prep's manifest in ``out_path`` (``None`` if it was unpinned).

    Returns ``_NO_RECORDED_REVISION`` when there is no readable earlier manifest for ``dataset``; resume
    validation (``_load_resumable_prep``) then reports whatever is wrong with it.
    """
    manifest_path = out_path / "manifest.json"
    if not manifest_path.is_file():
        return _NO_RECORDED_REVISION
    try:
        prev = load_manifest(manifest_path)
    except (OSError, ValueError):
        return _NO_RECORDED_REVISION
    if not isinstance(prev, dict) or prev.get("dataset") != dataset or "dataset_revision" not in prev:
        return _NO_RECORDED_REVISION
    return prev.get("dataset_revision")


def _iter_encoded_docs(
    ds_it: Iterator[Any],
    start_doc_idx: int,
    tokenizer: PreTrainedTokenizerFast,
    text_field: str,
    batch_size_fn: Callable[[], int],
) -> Iterator[tuple[int, list[int] | None]]:
    """Yield ``(raw_doc_index, token_ids_or_None)`` lazily, batch-encoding ``batch_size_fn()`` rows at a time.

    Empty documents (and documents that encode to nothing) yield ``None`` so raw indices stay exact.
    Rows fetched in a batch but not consumed by the caller are discarded with the generator.
    """
    doc_idx = start_doc_idx
    while True:
        want = max(1, int(batch_size_fn()))
        texts: list[str] = []
        for _ in range(want):
            try:
                row = next(ds_it)
            except StopIteration:
                break
            text = row.get(text_field, "") if isinstance(row, dict) else ""
            texts.append(text if isinstance(text, str) and text else "")
        if not texts:
            return
        encoded = iter(encode_literal_batch(tokenizer, [t for t in texts if t]))
        for text in texts:
            ids = next(encoded) if text else None
            yield doc_idx, (ids if ids else None)
            doc_idx += 1


def _fsync_file(f: Any) -> None:
    f.flush()
    os.fsync(f.fileno())


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    try:
        with tmp.open("w", encoding="utf-8") as f:
            f.write(json.dumps(payload, indent=2) + "\n")
            _fsync_file(f)
        os.replace(tmp, path)
    except BaseException:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


def _git_head_commit() -> str | None:
    """HEAD commit of the repository holding this file, or None when git or the repository is unavailable."""
    import subprocess

    try:
        done = subprocess.run(
            ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    commit = done.stdout.strip()
    return commit if done.returncode == 0 and len(commit) == 40 else None


def _prove_parquet_source_exhausted(manifest: dict[str, Any], data_files: str | Path | Sequence[str | Path]) -> int:
    """Raise unless the train shards cover every row of every non-excluded row group of ``data_files``.

    Returns the number of source train rows. Checks, in order: the files are the ones the manifest was
    made from (names, sizes, row counts, in order); the split's excluded row groups exist; the shard doc
    ranges run contiguously from 0 to that row count; and the shards' recorded raw document counts add up
    to it. A prep that stopped for any other reason leaves rows unread, so the counts differ.
    """
    split = manifest.get("row_group_split")
    if not isinstance(split, dict):
        raise ValueError("Manifest has no row_group_split: exhaustion of a local parquet source cannot be proven from it.")
    files = resolve_data_files(data_files)
    recorded = manifest.get("data_files")
    if not isinstance(recorded, list) or not recorded:
        raise ValueError("Manifest records no source data_files to compare with --data-files.")
    actual = describe_data_files(files)
    mine = [(f["name"], int(f["num_bytes"]), int(f["num_rows"])) for f in actual]
    if not all(isinstance(f, dict) for f in recorded):
        raise ValueError(f"Manifest data_files holds a non-object entry: {recorded!r}")
    theirs = [(f.get("name"), int(f.get("num_bytes", -1)), int(f.get("num_rows", -1))) for f in recorded]
    if mine != theirs:
        raise ValueError(
            f"--data-files are not the files this prep was made from (name, bytes, rows): given {mine}, manifest {theirs}"
        )
    groups = list_parquet_row_groups(files)
    excluded = {(int(f), int(g)) for f, g in split["excluded_from_train"]}
    known = {(f, g) for f, g, _rows in groups}
    if not excluded <= known:
        raise ValueError(f"row_group_split excludes row groups missing from the source files: {sorted(excluded - known)}")
    source_rows = sum(rows for f, g, rows in groups if (f, g) not in excluded)

    train_infos = manifest_train_shards(manifest)
    ranges = [info.get("doc_range") for info in train_infos]
    if not train_infos or any(not (isinstance(r, list) and len(r) == 2) for r in ranges):
        raise ValueError("Train shards lack doc_range records; coverage cannot be proven.")
    edges_ok = int(ranges[0][0]) == 0 and all(int(a[1]) == int(b[0]) for a, b in zip(ranges, ranges[1:]))
    covered_end = int(ranges[-1][1])
    raw_docs = sum(int(info.get("raw_docs", -1)) for info in train_infos)
    if not edges_ok or covered_end != source_rows or raw_docs != source_rows:
        raise ValueError(
            f"Not exhausted: the train shards cover rows [{ranges[0][0]}, {covered_end}) with {raw_docs} recorded rows "
            f"but the source holds {source_rows} train rows (contiguous from 0: {edges_ok}). "
            f"The prep was interrupted; resume it (--resume) instead of finalizing."
        )
    return source_rows


def finalize_exhausted_prep(
    out_dir: str | Path,
    data_files: str | Path | Sequence[str | Path] | None = None,
    *,
    progress: Callable[[str], None] | None = print,
) -> dict[str, Any]:
    """Turn a prep that ended because its source ran out into a ``"complete": true`` manifest.

    Refuses unless every shard (val included) matches its recorded size and full SHA-256 and the source
    is proven exhausted (see ``_prove_parquet_source_exhausted``). Only local-parquet preps can be
    finalized: a Hub-stream manifest is refused, because prep does not record exhaustion for it. Then keeps the old
    manifest as ``manifest.pre-finalize.json`` and atomically replaces ``manifest.json`` with
    ``complete`` true, ``target_train_tokens`` set to the real train token count and a ``finalized``
    record. Running it on an already finalized manifest changes nothing.

    Finalizing changes ``manifest.json``'s bytes, and a training state records the manifest's SHA-256, so
    states saved against the pre-finalize manifest will not resume; copying ``manifest.pre-finalize.json``
    back over ``manifest.json`` restores that.

    Ownership: reads and writes only inside ``out_dir``; call from one process at a time.
    """
    out_path = Path(out_dir)
    manifest_path = out_path / "manifest.json"
    manifest = load_manifest(manifest_path)
    say = progress if progress is not None else (lambda _msg: None)

    if manifest.get("complete") is True:
        finalized = manifest.get("finalized")
        if isinstance(finalized, dict) and finalized.get("reason") == "source_exhausted":
            say(f"{manifest_path} is already finalized ({finalized.get('finalized_utc')}); nothing to do.")
            return manifest
        raise ValueError(f"{manifest_path} is already complete and was not finalized; there is nothing to finalize.")
    if manifest.get("complete") is not False:
        raise ValueError(f"{manifest_path} has no 'complete: false' marker (got {manifest.get('complete')!r}); refusing.")

    if manifest.get("row_group_split") is None:
        raise ValueError(
            "Only local-parquet preps can be finalized: this manifest has no row_group_split (a Hub-stream prep), "
            "and prep does not record exhaustion for a stream, so an interrupted prep cannot be told from an exhausted one."
        )

    if data_files is None:
        raise ValueError("--data-files is required: exhaustion is proven against the source parquet files.")

    # Existence, sizes, full SHA-256 of every shard and val.bin, plus the structural manifest checks.
    verify_manifest(manifest_path, allow_incomplete=True, progress=say)

    source_rows = _prove_parquet_source_exhausted(manifest, data_files)
    say(f"source exhausted: train shards cover all {source_rows:,} non-excluded rows")

    actual_tokens = int(manifest["token_counts"]["train"])
    original_target = manifest.get("target_train_tokens")
    if original_target is not None and int(original_target) <= actual_tokens:
        raise ValueError(
            f"target_train_tokens {original_target} is not above the {actual_tokens} written; "
            f"this prep did not end short of its target."
        )

    finalized_record: dict[str, Any] = {
        "reason": "source_exhausted",
        "original_target": original_target,
        "finalized_utc": datetime.now(timezone.utc).isoformat(),
    }
    commit = _git_head_commit()
    if commit is not None:
        finalized_record["code_commit"] = commit
    new_manifest = dict(manifest)
    new_manifest["complete"] = True
    new_manifest["target_train_tokens"] = actual_tokens
    new_manifest["finalized"] = finalized_record

    backup_path = out_path / "manifest.pre-finalize.json"
    old_bytes = manifest_path.read_bytes()
    if backup_path.exists() and backup_path.read_bytes() != old_bytes:
        raise ValueError(
            f"{backup_path} already exists and differs from the current manifest; refusing to overwrite it. "
            f"If a --resume rewrote the manifest since that backup was taken, compare the two, then move or delete "
            f"{backup_path.name} and run --finalize-exhausted again."
        )
    if not backup_path.exists():
        backup_tmp = backup_path.with_name(backup_path.name + ".tmp")
        try:
            with backup_tmp.open("wb") as f:
                f.write(old_bytes)
                _fsync_file(f)
            os.replace(backup_tmp, backup_path)
        except BaseException:
            if backup_tmp.exists():
                try:
                    backup_tmp.unlink()
                except OSError:
                    pass
            raise
    _atomic_write_json(manifest_path, new_manifest)
    say(
        f"finalized {manifest_path}: complete=true, target_train_tokens {original_target} -> {actual_tokens} "
        f"(backup: {backup_path.name})"
    )
    say(
        "note: manifest.json's bytes changed, so its manifest SHA-256 changed; training states saved against the "
        "pre-finalize manifest will not resume. Copy manifest.pre-finalize.json back over manifest.json to resume them."
    )
    return new_manifest


def _load_resumable_prep(
    out_path: Path,
    expected: dict[str, Any],
    shard_tokens: int,
    *,
    train_start_doc: int = 0,
) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
    """Return ``(previous_manifest, finished_train_shards)`` for an appendable earlier prep, or None if absent.

    A shard is finished when it reached ``shard_tokens`` and its file still matches the recorded size,
    SHA-256, filename sequence, and contiguous document range. A trailing short shard (cut at the earlier
    token target) is redone so that prep + append yields the same shards as a single pass. Raises if the
    earlier prep used different inputs.
    """
    manifest_path = out_path / "manifest.json"
    if not manifest_path.is_file():
        return None
    prev = load_manifest(manifest_path)
    if int(prev.get("format_version", 1)) != MANIFEST_FORMAT_VERSION_SHARDED:
        raise ValueError(
            f"Cannot resume/append {manifest_path}: it is a format {prev.get('format_version')} "
            f"(single train.bin) manifest; use a new --out-dir for multi-shard data."
        )
    mismatched = {
        key: (prev.get(key), want)
        for key, want in expected.items()
        if prev.get(key) != want
    }
    if mismatched:
        raise ValueError(
            f"Cannot resume/append {manifest_path}: the earlier prep used different settings "
            f"(saved, requested): {mismatched}"
        )

    val_info = prev["shards"]["val"]
    require_plain_shard_name(val_info.get("filename"), manifest_path)  # before any filesystem access on it
    val_path = out_path / val_info["filename"]
    val_tokens = int(val_info.get("num_tokens", 0))
    val_bytes = int(val_info.get("num_bytes", -1))
    if (
        val_tokens < 1
        or val_bytes != val_tokens * 2
        or not val_path.is_file()
        or val_path.stat().st_size != val_bytes
        or compute_file_sha256(val_path) != val_info["sha256"]
    ):
        raise ValueError(f"Cannot resume/append {manifest_path}: {val_path} is missing or does not match its size/SHA-256.")

    finished: list[dict[str, Any]] = []
    expected_next_doc = int(train_start_doc)
    for info in manifest_train_shards(prev):
        expected_name = f"train_{len(finished):03d}.bin"
        if info.get("filename") != expected_name:
            break
        shard_path = out_path / expected_name
        num_tokens = int(info.get("num_tokens", 0))
        num_bytes = int(info.get("num_bytes", -1))
        rng = info.get("doc_range")
        if num_tokens < shard_tokens or num_bytes != num_tokens * 2:
            break
        if not (isinstance(rng, list) and len(rng) == 2 and int(rng[0]) == expected_next_doc and int(rng[1]) > expected_next_doc):
            break
        if not shard_path.is_file() or shard_path.stat().st_size != num_bytes:
            break
        if compute_file_sha256(shard_path) != info["sha256"]:
            break
        finished.append(info)
        expected_next_doc = int(rng[1])
    return prev, finished


def prepare_shards(
    out_dir: str | Path,
    tokenizer_dir: str | Path,
    dataset: str = "HuggingFaceFW/fineweb-edu",
    config: str = "sample-10BT",
    skip_tokenizer_docs: int | None = None,
    val_docs: int | None = None,
    train_tokens: int = 20_000_000,
    *,
    val_tokens: int | None = None,
    split_seed: int | None = None,
    split: str = "train",
    text_field: str = "text",
    dataset_iter: Iterable[dict[str, Any]] | None = None,
    data_files: str | Path | Sequence[str | Path] | None = None,
    batch_encode_size: int = 512,
    shard_tokens: int | None = None,
    shuffle_seed: int | None = None,
    resume: bool = False,
    dataset_revision: str | None = None,
    repo_topopack: str = "preserve",
    repo_topopack_max_tokens: int = 8192,
    repo_topopack_window_docs: int = 32768,
) -> dict[str, Any]:
    """Stream, tokenize, pack, and persist document-disjoint ``val.bin`` and train shards.

    Document source: local parquet files (``data_files``: a directory, glob or list, in sorted
    file-name order), else ``dataset_iter``, else the Hugging Face dataset ``dataset``/``config``
    streamed in its own order.

    Stream layout (``dataset_iter`` or the Hub; raw 0-based stream indices, empty rows included).
    This split is head-biased: the tokenizer and validation documents are the first documents of
    the stream, whatever order the dataset is stored in.
      - ``[0, skip_tokenizer_docs)``: skipped; this is the head range the tokenizer was trained on.
      - ``[skip_tokenizer_docs, skip_tokenizer_docs + val_docs)``: strictly ``val.bin``
        (``val_docs`` defaults to 1500).
      - ``[skip_tokenizer_docs + val_docs, train_end_doc)``: train data until ``train_tokens``
        tokens are reached (finishing the boundary document cleanly with ``<eos>``).

    Local parquet layout (``data_files``): three disjoint sets of whole row groups.
      - Tokenizer: the row groups listed in ``tokenizer_build.json`` (``row_groups``, written by
        ``train_lm.build_or_load_tokenizer`` for the same files). For a tokenizer built from the
        head of the same files, or with ``skip_tokenizer_docs`` given, the row groups holding rows
        ``[0, N)`` are excluded as well.
      - Validation: whole row groups in ``row_group_stride_order(groups, split_seed)`` order,
        leaving out the tokenizer's, until ``val_tokens`` tokens (default 2,097,152) are written.
        ``split_seed`` defaults to the tokenizer build's ``sample_seed`` (else 1337); with the same
        seed validation continues the stride where the tokenizer sample stopped. ``val_docs`` does
        not apply and is refused.
      - Training: every row of every remaining row group (not the tokenizer's or validation's), in file order. Train document indices
        (``doc_ranges.train``, shard ``doc_range``) count the rows of that stream.
      The manifest's ``row_group_split`` records the three lists as ``[file_index, row_group]``
      pairs (``file_index`` into ``data_files``); a prep that read an excluded row group for
      training raises instead of writing a manifest.

    ``skip_tokenizer_docs=None`` (default) takes the tokenizer's documents from ``tokenizer_build.json``
    in the tokenizer directory (``docs_consumed`` or ``row_groups``, written when the tokenizer is
    trained); without that record the value must be given. If the record names the same source, a
    smaller value is refused, and the manifest's ``tokenizer_sample.disjoint_from_val_and_train`` is
    ``true``. It is ``null`` whenever that cannot be checked (no record, or a tokenizer built from a
    different source): val and train are always disjoint from each other, but disjointness from the
    tokenizer's documents is then unverified.

    Each non-empty document is packed identically to ``PackedTokenStream``:
    ``[bos_token_id] + encode_literal_batch(text) + [eos_token_id]``. Special-token text inside a
    document is encoded as plain bytes, so the only special ids in a shard are those two.

    Train output:
      - ``shard_tokens=None`` (default): one ``train.bin`` and a format-1 manifest, exactly as before.
      - ``shard_tokens=N``: ``train_000.bin, train_001.bin, ...``; each shard takes a contiguous run of
        documents and closes at the first document boundary at or past ``N`` tokens. The format-2
        manifest lists every shard with its SHA-256 and document range, and is rewritten atomically
        after each finished shard, so an interrupted prep keeps what it finished.
      - ``shuffle_seed=S``: documents are shuffled inside each train shard (seeded by ``(S, shard index)``).
        The shuffle window is one shard, held in memory as packed bytes (2 bytes per token).
      - ``resume=True`` (multi-shard only): keeps ``val.bin`` and every finished full shard of an earlier
        prep with the same settings and appends until ``train_tokens``. The stream is still read from
        the start to reach the resume point.

    Ownership/threading: single-threaded; owns the files it writes under ``out_dir``. Not safe to run
    twice concurrently on one ``out_dir``.
    """
    if skip_tokenizer_docs is not None and skip_tokenizer_docs < 0:
        raise ValueError(f"skip_tokenizer_docs must be >= 0, got {skip_tokenizer_docs}")
    if data_files is not None and dataset_iter is not None:
        raise ValueError("Pass either data_files or dataset_iter, not both.")
    grouped = data_files is not None
    if grouped:
        if val_docs is not None:
            raise ValueError(
                "val_docs does not apply to data_files: the validation set is whole row groups sized by "
                "val_tokens (--val-tokens)."
            )
        val_tokens = DEFAULT_VAL_TOKENS if val_tokens is None else int(val_tokens)
        if val_tokens < 1:
            raise ValueError(f"val_tokens must be >= 1, got {val_tokens}")
        val_docs = 0
    else:
        if val_tokens is not None:
            raise ValueError("val_tokens applies to data_files only; a document stream is sized by val_docs (--val-docs).")
        if split_seed is not None:
            raise ValueError("split_seed applies to data_files only (it orders the row groups).")
        val_docs = DEFAULT_VAL_DOCS if val_docs is None else int(val_docs)
        if val_docs < 1:
            raise ValueError(f"val_docs must be >= 1, got {val_docs}")
    if train_tokens < 1:
        raise ValueError(f"train_tokens must be >= 1, got {train_tokens}")
    if batch_encode_size < 1:
        raise ValueError(f"batch_encode_size must be >= 1, got {batch_encode_size}")
    if shard_tokens is not None and shard_tokens < 1:
        raise ValueError(f"shard_tokens must be >= 1 when given, got {shard_tokens}")
    if shuffle_seed is not None and int(shuffle_seed) < 0:
        raise ValueError(f"shuffle_seed must be >= 0 (or None to keep stream order), got {shuffle_seed}")
    topopack_mode = str(repo_topopack).strip().lower()
    if topopack_mode not in ("preserve", "dependency"):
        raise ValueError(
            f"repo_topopack must be 'preserve' or 'dependency', got {repo_topopack!r}"
        )
    if isinstance(repo_topopack_max_tokens, bool) or not isinstance(repo_topopack_max_tokens, int) or repo_topopack_max_tokens < 64:
        raise ValueError(
            f"repo_topopack_max_tokens must be an int >= 64, got {repo_topopack_max_tokens!r}"
        )
    if isinstance(repo_topopack_window_docs, bool) or not isinstance(repo_topopack_window_docs, int) or repo_topopack_window_docs < 1:
        raise ValueError(
            f"repo_topopack_window_docs must be an int >= 1, got {repo_topopack_window_docs!r}"
        )
    sharded = shard_tokens is not None
    if resume and not sharded:
        raise ValueError("resume=True requires multi-shard output (shard_tokens).")
    if not sharded and shuffle_seed is not None and train_tokens > LEGACY_SHUFFLE_MAX_TOKENS:
        raise ValueError(
            f"A single train.bin with shuffle_seed buffers the whole train set in memory ({train_tokens:,} tokens "
            f"is about {train_tokens * 2 / 1e9:.0f} GB packed, more than the {LEGACY_SHUFFLE_MAX_TOKENS:,}-token "
            f"limit). Use shard_tokens (--shard-tokens N, the shuffle window is then one shard) or disable the "
            f"shuffle (shuffle_seed=None, --shuffle-seed -1)."
        )

    out_path = Path(out_dir)
    tok_path = Path(tokenizer_dir)
    manifest_tok_dir = relative_tokenizer_dir(tok_path, out_path)
    out_path.mkdir(parents=True, exist_ok=True)

    tok_sha256 = compute_tokenizer_sha256(tok_path)

    tokenizer = PreTrainedTokenizerFast.from_pretrained(str(tok_path))
    vocab_size = len(tokenizer)
    if vocab_size > UINT16_MAX + 1:
        raise ValueError(
            f"Tokenizer vocab_size={vocab_size} exceeds uint16 capacity ({UINT16_MAX + 1})"
        )

    bos_id = tokenizer.bos_token_id
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    unk_id = tokenizer.unk_token_id
    if bos_id is None or eos_id is None:
        raise ValueError(
            f"Tokenizer must define bos_token_id and eos_token_id (got bos={bos_id}, eos={eos_id})"
        )

    # Local files are opened later, positioned at the first document that is needed.
    parquet_files: list[Path] | None = None
    data_file_records: list[dict[str, Any]] | None = None
    ds_it: Iterator[Any] | None = None
    if data_files is not None:
        parquet_files = resolve_data_files(data_files)
        data_file_records = describe_data_files(parquet_files)
        dataset_revision = str(dataset_revision) if dataset_revision else None
    elif dataset_iter is None:
        from datasets import load_dataset

        if resume and not dataset_revision:
            # A resume continues the earlier prep's stream: reuse the revision it recorded instead of asking the
            # Hub again (a different answer, or a failed lookup, would otherwise make the resume refuse or unpin).
            recorded = _recorded_dataset_revision(out_path, dataset)
            if recorded is None:
                raise ValueError(
                    f"Cannot resume {out_path / 'manifest.json'}: the earlier prep streamed {dataset!r} without a "
                    f"pinned dataset_revision (the Hub lookup failed), so the stream may have changed since and the "
                    f"skipped rows cannot be shown to be the documents the kept shards were built from. Start a "
                    f"new --out-dir with --dataset-revision, or pass the same revision explicitly if you know it."
                )
            if recorded is not _NO_RECORDED_REVISION:
                dataset_revision = str(recorded)
        dataset_revision = _resolve_dataset_revision(dataset, dataset_revision)
        stream = load_dataset(dataset, config, split=split, streaming=True, revision=dataset_revision)
        ds_it = iter(stream)
    else:
        ds_it = iter(dataset_iter)
        if resume:
            print(
                "WARNING: resuming from a caller-supplied dataset_iter: the source identity is not recorded, so the "
                "rows skipped on resume are assumed to be the same documents the kept shards were built from.",
                file=sys.stderr,
                flush=True,
            )

    # Where the tokenizer's documents end, and whether val/train can be shown to start after them.
    tok_build = load_tokenizer_build_record(tok_path)
    tok_docs: int | None = None
    same_source: bool | None = None
    build_groups = tok_build.get("row_groups") if tok_build is not None else None
    if tok_build is not None and isinstance(tok_build.get("docs_consumed"), int) and not isinstance(tok_build.get("docs_consumed"), bool):
        tok_docs = int(tok_build["docs_consumed"])
        same_source = _same_document_source(tok_build, dataset, config, dataset_revision, data_file_records, split)
    elif isinstance(build_groups, list):
        same_source = _same_document_source(tok_build, dataset, config, dataset_revision, data_file_records, split)

    # Local parquet files: the tokenizer's documents are whole row groups.
    all_groups: list[tuple[int, int, int]] = []
    tok_groups: set[tuple[int, int]] = set()
    tok_groups_verified: bool | None = None
    tok_groups_source = "none"
    split_order: list[tuple[int, int]] = []
    split_info: dict[str, int] = {}
    if grouped:
        assert parquet_files is not None
        all_groups = list_parquet_row_groups(parquet_files)
        known_groups = {(f, g) for f, g, _rows in all_groups}
        if isinstance(build_groups, list) and same_source:
            tok_groups = {(int(f), int(g)) for f, g in build_groups}
            unknown = sorted(tok_groups - known_groups)
            if unknown:
                raise ValueError(
                    f"tokenizer_build.json in {tok_path} lists row groups these files do not have: {unknown[:5]}"
                )
            tok_groups_verified = True
            tok_groups_source = "tokenizer_build.json row_groups"
            if skip_tokenizer_docs is None:
                skip_tokenizer_docs = 0
        if skip_tokenizer_docs is None:
            if tok_docs is None:
                raise ValueError(
                    f"{tok_path} has no tokenizer_build.json that lists the documents of these files the tokenizer "
                    f"was trained on, so they cannot be excluded: pass skip_tokenizer_docs (--skip-tokenizer-docs) "
                    f"explicitly (0 excludes nothing; the manifest then records disjointness as unverified)."
                )
            skip_tokenizer_docs = tok_docs
            if not same_source:
                print(
                    f"WARNING: the tokenizer in {tok_path} was built from a different document source than this prep; "
                    f"excluding the row groups of its first {tok_docs:,} documents anyway, but disjointness from it "
                    f"is not verified.",
                    flush=True,
                )
        elif tok_docs is not None and same_source and skip_tokenizer_docs < tok_docs:
            raise ValueError(
                f"skip_tokenizer_docs={skip_tokenizer_docs} is inside the tokenizer's training range: the tokenizer in "
                f"{tok_path} was trained on the first {tok_docs:,} documents of this source. Use {tok_docs} or more "
                f"(or omit it to use the recorded count)."
            )
        if skip_tokenizer_docs > 0:
            tok_groups |= set(row_groups_covering_head(all_groups, skip_tokenizer_docs))
            if tok_groups_source == "none":
                tok_groups_source = f"row groups holding rows [0, {skip_tokenizer_docs})"
            else:
                tok_groups_source += f" + row groups holding rows [0, {skip_tokenizer_docs})"
        if tok_docs is not None and same_source:
            tok_groups_verified = True
        if split_seed is None:
            build_seed = tok_build.get("sample_seed") if tok_build is not None else None
            split_seed = int(build_seed) if (isinstance(build_seed, int) and not isinstance(build_seed, bool)) else DEFAULT_SPLIT_SEED
        split_order, split_info = row_group_stride_order(all_groups, int(split_seed))
    elif skip_tokenizer_docs is None:
        if tok_docs is None:
            raise ValueError(
                f"{tok_path} has no tokenizer_build.json with docs_consumed, so the number of documents the "
                f"tokenizer was trained on is unknown: pass skip_tokenizer_docs (--skip-tokenizer-docs) explicitly."
                + (
                    " (Its build record lists row groups of local parquet files: prepare shards from the same "
                    "files with --data-files.)"
                    if isinstance(build_groups, list)
                    else ""
                )
            )
        skip_tokenizer_docs = tok_docs
        if not same_source:
            print(
                f"WARNING: the tokenizer in {tok_path} was built from a different document source than this prep; "
                f"skipping its {tok_docs:,} documents anyway, but disjointness from it is not verified.",
                flush=True,
            )
    elif tok_docs is not None and same_source and skip_tokenizer_docs < tok_docs:
        raise ValueError(
            f"skip_tokenizer_docs={skip_tokenizer_docs} is inside the tokenizer's training range: the tokenizer in "
            f"{tok_path} was trained on the first {tok_docs:,} documents of this source. Use {tok_docs} or more "
            f"(or omit it to use the recorded count)."
        )
    tokenizer_sample: dict[str, Any] = {
        "docs_consumed": tok_docs,
        "same_source": same_source,
        "disjoint_from_val_and_train": True if (tok_docs is not None and same_source) else None,
    }
    if grouped:
        tokenizer_sample["disjoint_from_val_and_train"] = tok_groups_verified
        tokenizer_sample["layout"] = "row_groups"
        tokenizer_sample["row_groups"] = len(tok_groups)
        tokenizer_sample["row_groups_source"] = tok_groups_source

    t0 = time.perf_counter()

    # Row-group mode: validation is not a document range, and train indices count the train stream.
    val_start_doc = 0 if grouped else skip_tokenizer_docs
    val_end_doc = val_start_doc + val_docs
    train_start_doc = val_end_doc
    val_groups: list[tuple[int, int]] = []
    val_raw_docs = 0 if grouped else val_docs
    train_read_log: list[tuple[int, int]] = []
    shuffle_info = {"seed": int(shuffle_seed), "scope": "within_shard"} if shuffle_seed is not None else None

    kept_shards: list[dict[str, Any]] = []
    prev_manifest: dict[str, Any] | None = None
    if resume:
        assert shard_tokens is not None
        resumable = _load_resumable_prep(
            out_path,
            expected={
                "dataset": dataset,
                "config": config,
                "split": split,
                "text_field": text_field,
                "tokenizer_json_sha256": tok_sha256,
                "shard_tokens": int(shard_tokens),
                "shuffle": shuffle_info,
                "dataset_revision": dataset_revision,
                "data_files": data_file_records,
            },
            shard_tokens=int(shard_tokens),
            train_start_doc=train_start_doc,
        )
        if resumable is not None:
            prev_manifest, kept_shards = resumable
            prev_ranges = prev_manifest.get("doc_ranges", {})
            if grouped:
                prev_split = prev_manifest.get("row_group_split") or {}
                wanted = {
                    "seed": split_info.get("seed"),
                    "num_row_groups": split_info.get("num_row_groups"),
                    "start": split_info.get("start"),
                    "step": split_info.get("step"),
                    "tokenizer": [list(g) for g in sorted(tok_groups)],
                    "val_target_tokens": val_tokens,
                }
                saved = {key: prev_split.get(key) for key in wanted}
                if saved != wanted or not prev_split.get("val"):
                    raise ValueError(
                        f"Cannot resume/append {out_path / 'manifest.json'}: its row-group split differs from this "
                        f"prep (saved seed/val target {saved['seed']}/{saved['val_target_tokens']} with "
                        f"{len(saved['tokenizer'] or [])} tokenizer row groups; requested {wanted['seed']}/"
                        f"{wanted['val_target_tokens']} with {len(wanted['tokenizer'])})."
                    )
                val_groups = [(int(f), int(g)) for f, g in prev_split["val"]]
                known_groups = {(f, g) for f, g, _rows in all_groups}
                if (
                    len(set(val_groups)) != len(val_groups)
                    or not (set(val_groups) <= known_groups)
                    or bool(tok_groups & set(val_groups))
                ):
                    raise ValueError(
                        f"Cannot resume/append {out_path / 'manifest.json'}: saved validation row groups are "
                        f"invalid or overlap tokenizer row groups."
                    )
                val_raw_docs = int(prev_manifest.get("doc_counts", {}).get("val_raw_docs", 0))
            elif prev_ranges.get("tokenizer_skip") != [0, skip_tokenizer_docs] or prev_ranges.get("val") != [
                val_start_doc,
                val_end_doc,
            ]:
                raise ValueError(
                    f"Cannot resume/append {out_path / 'manifest.json'}: skip/val document ranges differ "
                    f"(saved {prev_ranges}, requested skip={skip_tokenizer_docs}, val_docs={val_docs})."
                )

    # Phase 1: strictly skip the prefix [0, skip_tokenizer_docs), plus val and finished train docs on resume.
    resume_doc = int(kept_shards[-1]["doc_range"][1]) if kept_shards else train_start_doc
    kept_tokens = sum(int(r["num_tokens"]) for r in kept_shards)
    need_more_train = prev_manifest is None or kept_tokens < train_tokens
    # (Local parquet: the tokenizer's rows are excluded as row groups, so only finished train rows are skipped.)
    skip_until = resume_doc if (prev_manifest is not None or grouped) else skip_tokenizer_docs
    doc_idx = 0
    # Local parquet files are opened after the validation row groups are known (see below).
    assert grouped or ds_it is not None
    while not grouped and need_more_train and doc_idx < skip_until:
        try:
            next(ds_it)
        except StopIteration as exc:
            raise ValueError(
                f"Dataset exhausted at doc {doc_idx} while skipping {skip_until} already-assigned docs."
            ) from exc
        doc_idx += 1

    val_tmp = out_path / "val.bin.tmp"
    manifest_tmp = out_path / "manifest.json.tmp"
    tmp_paths: list[Path] = [val_tmp, manifest_tmp]

    val_tokens_written = 0
    val_nonempty_docs = 0
    val_sha256 = ""
    docs_gen: Iterator[tuple[int, list[int] | None]] | None = None

    def _row_group_split() -> dict[str, Any]:
        """The three disjoint row-group sets of a local parquet prep; raises if they are not disjoint."""
        excluded = tok_groups | set(val_groups)
        read_excluded = sorted(set(train_read_log) & excluded)
        if tok_groups & set(val_groups) or read_excluded or len(set(val_groups)) != len(val_groups):
            raise RuntimeError(
                f"Row group split is not disjoint: tokenizer/validation overlap {sorted(tok_groups & set(val_groups))}, "
                f"excluded row groups read for training {read_excluded}. No manifest was written."
            )
        return {
            **split_info,
            "order": "position_i = (start + i * step) mod num_row_groups over the non-empty row groups in file order",
            "pairs": "[file_index into data_files, row_group_index]",
            "tokenizer": [list(g) for g in sorted(tok_groups)],
            "tokenizer_source": tok_groups_source,
            "val": [list(g) for g in val_groups],
            "val_target_tokens": val_tokens,
            "excluded_from_train": [list(g) for g in sorted(excluded)],
            "train": "all rows of every row group not in excluded_from_train, in file order",
            "disjoint": True,
        }

    def _build_manifest(train_records: list[dict[str, Any]], complete: bool) -> dict[str, Any]:
        train_total = sum(int(r["num_tokens"]) for r in train_records)
        train_end = int(train_records[-1]["doc_range"][1]) if train_records else train_start_doc
        manifest: dict[str, Any] = {
            "format_version": MANIFEST_FORMAT_VERSION_SHARDED if sharded else MANIFEST_FORMAT_VERSION,
            "dtype": "uint16",
            "dataset": dataset,
            "config": config,
            "split": split,
            "text_field": text_field,
            "dataset_revision": dataset_revision,
            "data_files": data_file_records,
            "tokenizer_sample": tokenizer_sample,
            "tokenizer_dir": manifest_tok_dir,
            "tokenizer_json_sha256": tok_sha256,
            "vocab_size": vocab_size,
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
                "tokenizer_skip": [0, skip_tokenizer_docs],
                "val": [val_start_doc, val_end_doc],
                "train": [train_start_doc, train_end],
            },
            "doc_counts": {
                "tokenizer_skip": skip_tokenizer_docs,
                "val_raw_docs": val_raw_docs,
                "val_nonempty_docs": val_nonempty_docs,
                "train_raw_docs": sum(int(r["raw_docs"]) for r in train_records),
                "train_nonempty_docs": sum(int(r["nonempty_docs"]) for r in train_records),
            },
            "token_counts": {
                "val": val_tokens_written,
                "train": train_total,
            },
            "target_train_tokens": train_tokens,
            "shuffle": shuffle_info,
            "shards": {
                "val": {
                    "filename": "val.bin",
                    "num_tokens": val_tokens_written,
                    "num_bytes": val_tokens_written * 2,
                    "sha256": val_sha256,
                },
            },
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
        if grouped:
            # Tokenizer and validation are row groups, not document ranges; train indices count the
            # rows of the train stream (files in order without the excluded row groups).
            manifest["doc_ranges"] = {
                "tokenizer_skip": None,
                "val": None,
                "train": [train_start_doc, train_end],
                "index_space": "rows of data_files in file order, without row_group_split.excluded_from_train",
            }
            manifest["doc_counts"]["tokenizer_skip"] = None
            manifest["row_group_split"] = _row_group_split()
        if sharded:
            manifest["shard_tokens"] = int(shard_tokens)  # type: ignore[arg-type]
            manifest["complete"] = bool(complete)
            manifest["shards"]["train_shards"] = train_records
        else:
            only = train_records[0]
            manifest["shards"]["train"] = {
                "filename": only["filename"],
                "num_tokens": only["num_tokens"],
                "num_bytes": only["num_bytes"],
                "sha256": only["sha256"],
            }
        if topopack_mode == "dependency":
            manifest["repo_topopack"] = {
                "mode": "dependency",
                "repo_order": "topological_idf",
                "max_tokens": int(repo_topopack_max_tokens),
                "window_docs": int(repo_topopack_window_docs),
            }
        return manifest

    try:
        if prev_manifest is not None:
            # Resume: val.bin was verified against the earlier manifest and is kept untouched.
            prev_val = prev_manifest["shards"]["val"]
            val_tokens_written = int(prev_val["num_tokens"])
            val_sha256 = str(prev_val["sha256"])
            val_nonempty_docs = int(prev_manifest.get("doc_counts", {}).get("val_nonempty_docs", 0))
        elif grouped:
            # Phase 2 (local parquet): whole row groups in stride order, skipping the tokenizer's,
            # until val_tokens tokens are written.
            assert parquet_files is not None and val_tokens is not None
            val_hasher = hashlib.sha256()
            with val_tmp.open("wb") as val_f:
                for candidate in split_order:
                    if val_tokens_written >= val_tokens:
                        break
                    if candidate in tok_groups:
                        continue
                    val_groups.append(candidate)
                    texts = [row[text_field] for row in iter_parquet_row_groups(parquet_files, [candidate], text_field)]
                    val_raw_docs += len(texts)
                    texts = [t for t in texts if t]
                    for offset in range(0, len(texts), batch_encode_size):
                        chunk_ids = []
                        for ids in encode_literal_batch(tokenizer, texts[offset : offset + batch_encode_size]):
                            if ids:
                                val_nonempty_docs += 1
                                chunk_ids.append(bos_id)
                                chunk_ids.extend(ids)
                                chunk_ids.append(eos_id)
                        if chunk_ids:
                            raw = _pack_to_uint16_bytes(chunk_ids)
                            val_f.write(raw)
                            val_hasher.update(raw)
                            val_tokens_written += len(chunk_ids)
                _fsync_file(val_f)

            if val_tokens_written == 0:
                raise ValueError("Validation split produced 0 tokens: no row group is left after the tokenizer's.")
            if val_tokens_written < val_tokens:
                raise ValueError(
                    f"Validation split exhausted all available row groups after {val_tokens_written:,} tokens "
                    f"(requested val_tokens={val_tokens:,}); no row groups remain for training."
                )
            val_sha256 = val_hasher.hexdigest()
            if sharded:
                os.replace(val_tmp, out_path / "val.bin")
        else:
            # Phase 2: strictly pack val docs [skip_tokenizer_docs, skip_tokenizer_docs + val_docs)
            val_hasher = hashlib.sha256()
            with val_tmp.open("wb") as val_f:
                while doc_idx < val_end_doc:
                    want = min(batch_encode_size, val_end_doc - doc_idx)
                    batch_texts: list[str] = []
                    for _ in range(want):
                        try:
                            row = next(ds_it)
                        except StopIteration as exc:
                            raise ValueError(
                                f"Dataset exhausted at doc {doc_idx} before collecting {val_docs} val docs."
                            ) from exc
                        doc_idx += 1
                        text = row.get(text_field, "") if isinstance(row, dict) else ""
                        if isinstance(text, str) and text:
                            batch_texts.append(text)

                    if not batch_texts:
                        continue

                    encoded_batch = encode_literal_batch(tokenizer, batch_texts)
                    chunk_ids: list[int] = []
                    for ids in encoded_batch:
                        if ids:
                            val_nonempty_docs += 1
                            chunk_ids.append(bos_id)
                            chunk_ids.extend(ids)
                            chunk_ids.append(eos_id)
                    if chunk_ids:
                        raw = _pack_to_uint16_bytes(chunk_ids)
                        val_f.write(raw)
                        val_hasher.update(raw)
                        val_tokens_written += len(chunk_ids)
                _fsync_file(val_f)

            if val_tokens_written == 0:
                raise ValueError(
                    f"Validation split produced 0 tokens across docs [{val_start_doc}, {val_end_doc})."
                )
            val_sha256 = val_hasher.hexdigest()
            if sharded:
                os.replace(val_tmp, out_path / "val.bin")

        if grouped:
            # Train stream: every row group that is neither the tokenizer's nor validation's.
            assert parquet_files is not None
            excluded_groups = tok_groups | set(val_groups)
            if tok_groups & set(val_groups):
                raise RuntimeError("tokenizer and validation row groups overlap")
            train_rows = sum(rows for f, g, rows in all_groups if (f, g) not in excluded_groups)
            if skip_until > train_rows:
                raise ValueError(
                    f"Dataset exhausted at doc {train_rows} while skipping {skip_until} already-assigned docs."
                )
            # Row groups that are excluded or skipped whole are not read.
            ds_it = iter_parquet_documents(
                parquet_files,
                text_field=text_field,
                skip_rows=skip_until,
                exclude_row_groups=excluded_groups,
                read_log=train_read_log,
            )
        assert ds_it is not None

        # Phase 3: pack train docs [train_start_doc, ...) until train_tokens reached
        train_records: list[dict[str, Any]] = list(kept_shards)
        total_written = sum(int(r["num_tokens"]) for r in train_records)

        def _adaptive_batch() -> int:
            # Narrow batch size near target so we avoid over-fetching/encoding unused tail docs.
            remaining = train_tokens - total_written
            return min(batch_encode_size, max(8, (remaining // 500) + 8))

        if topopack_mode == "dependency":
            _chunk_target = max(32, min(3900, int(repo_topopack_max_tokens) - 64))
            _win_cap = int(repo_topopack_window_docs)

            def _iter_topopack_windows() -> Iterator[dict[str, Any]]:
                _buf: list[dict[str, Any]] = []
                for _row_i, _row in enumerate(ds_it):
                    if not isinstance(_row, dict):
                        continue
                    _txt = _row.get(text_field, "")
                    if not isinstance(_txt, str) or not _txt:
                        continue
                    _buf.append(
                        {
                            "repo_name": str(_row.get("repo_name") or _row.get("repo") or "repo"),
                            "path": str(_row.get("path") or f"doc_{_row_i}.txt"),
                            "text": _txt,
                        }
                    )
                    if len(_buf) >= _win_cap:
                        _packed = order_repo_documents_topologically(
                            _buf,
                            repo_order="topological_idf",
                            capacity=int(repo_topopack_max_tokens),
                            tokenizer=tokenizer,
                            chunk_target=_chunk_target,
                        )
                        _buf.clear()
                        for _d in _packed:
                            yield {text_field: str(_d.get("text", ""))}
                if _buf:
                    _packed = order_repo_documents_topologically(
                        _buf,
                        repo_order="topological_idf",
                        capacity=int(repo_topopack_max_tokens),
                        tokenizer=tokenizer,
                        chunk_target=_chunk_target,
                    )
                    _buf.clear()
                    for _d in _packed:
                        yield {text_field: str(_d.get("text", ""))}

            train_source_it: Iterable[dict[str, Any]] = _iter_topopack_windows()
        else:
            train_source_it = ds_it

        docs_gen = _iter_encoded_docs(train_source_it, resume_doc, tokenizer, text_field, _adaptive_batch)
        docs = docs_gen
        exhausted = False
        pending_legacy: tuple[Path, Path] | None = None
        while total_written < train_tokens and not exhausted:
            shard_idx = len(train_records)
            filename = f"train_{shard_idx:03d}.bin" if sharded else "train.bin"
            shard_tmp = out_path / (filename + ".tmp")
            tmp_paths.append(shard_tmp)
            hasher = hashlib.sha256()
            shard_written = 0
            shard_raw_docs = 0
            shard_nonempty_docs = 0
            shard_first_doc: int | None = None
            shard_end_doc = 0
            buffered: list[bytes] | None = [] if shuffle_seed is not None else None

            with shard_tmp.open("wb") as train_f:
                for cur_idx, ids in docs:
                    if shard_first_doc is None:
                        shard_first_doc = cur_idx
                    shard_raw_docs += 1
                    shard_end_doc = cur_idx + 1
                    if not ids:
                        continue
                    raw = _pack_to_uint16_bytes([bos_id, *ids, eos_id])
                    shard_nonempty_docs += 1
                    shard_written += len(ids) + 2
                    total_written += len(ids) + 2
                    if buffered is not None:
                        buffered.append(raw)
                    else:
                        train_f.write(raw)
                        hasher.update(raw)
                    if total_written >= train_tokens or (sharded and shard_written >= shard_tokens):  # type: ignore[operator]
                        break
                else:
                    exhausted = True

                if buffered:
                    order = np.random.default_rng([int(shuffle_seed), shard_idx]).permutation(len(buffered))  # type: ignore[arg-type]
                    for j in order.tolist():
                        train_f.write(buffered[j])
                        hasher.update(buffered[j])
                    buffered = None
                _fsync_file(train_f)

            if shard_written == 0 or shard_first_doc is None:
                shard_tmp.unlink()
                if sharded and shard_first_doc is not None and train_records:
                    # Only empty/null rows followed the last full shard. Fold them into that shard's record (its
                    # bytes are unchanged) so the doc ranges still cover the source and the prep can be finalized.
                    last = dict(train_records[-1])
                    last["doc_range"] = [int(last["doc_range"][0]), shard_end_doc]
                    last["raw_docs"] = int(last["raw_docs"]) + shard_raw_docs
                    train_records[-1] = last
                    _atomic_write_json(
                        out_path / "manifest.json", _build_manifest(train_records, total_written >= train_tokens)
                    )
                break

            record = {
                "filename": filename,
                "num_tokens": shard_written,
                "num_bytes": shard_written * 2,
                "sha256": hasher.hexdigest(),
                "doc_range": [shard_first_doc, shard_end_doc],
                "raw_docs": shard_raw_docs,
                "nonempty_docs": shard_nonempty_docs,
            }
            if sharded:
                os.replace(shard_tmp, out_path / filename)
                train_records.append(record)
                _atomic_write_json(out_path / "manifest.json", _build_manifest(train_records, total_written >= train_tokens))
            else:
                train_records.append(record)
                pending_legacy = (shard_tmp, out_path / filename)

        if total_written < train_tokens:
            raise ValueError(
                f"Dataset exhausted after {total_written:,} train tokens "
                f"(requested {train_tokens:,})."
            )

        if sharded:
            manifest = _build_manifest(train_records, True)
            _atomic_write_json(out_path / "manifest.json", manifest)
            return manifest

        assert pending_legacy is not None
        os.replace(val_tmp, out_path / "val.bin")
        os.replace(pending_legacy[0], pending_legacy[1])
        manifest = _build_manifest(train_records, True)
        _atomic_write_json(out_path / "manifest.json", manifest)
        return manifest
    except BaseException:
        for tmp in tmp_paths:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
        raise
    finally:
        close_docs = getattr(docs_gen, "close", None)
        if close_docs is not None:
            close_docs()
        close_source = getattr(ds_it, "close", None)
        if parquet_files is not None and close_source is not None:
            close_source()


class EpochWrapError(RuntimeError):
    """Raised when a loader reaches the end of its data and ``allow_epochs`` is False."""


FIM_MODES = ("random", "ast")
MIDTRAIN_STRUCTURED_KIND = "midtrain-structured"
DEFAULT_AST_MAX_SPAN = 512  # tokens; longest span an AST FIM cut may use as the middle
PACK_MODES = ("concat", "best_fit")
AST_START_MASK = 0x07  # bits 0-2 of an AST-span sidecar byte: kind (1..7) of the span that STARTS at this token
AST_END_SHIFT = 3  # bits 3-5: kind (1..7) of the span that ENDS at this token (inclusive)
# bit 6 marks the first code token of a document and bit 7 a token of a parsed document (builder bookkeeping).


def ast_spans_in_marks(marks: np.ndarray) -> list[tuple[int, int]]:
    """Matched ``(start, end_exclusive)`` spans (relative to ``marks``) of an AST-span sidecar byte row.

    A start mark pushes ``(kind, position)``; an end mark of the same kind as the stack top pops it and yields the
    span ``[start, end + 1)``. An end mark that does not match the stack top (its start lies outside the row or the
    marks were cut by a chunk boundary) and a start that never closes are ignored. A token that carries both a
    start and an end of one kind is a one-token span. Spans covering the whole of ``marks`` are dropped (nothing
    would remain for prefix and suffix). Returned in closing order, so it is deterministic.
    """
    n = int(marks.shape[0])
    hit = np.flatnonzero((marks & 0x3F) != 0)
    stack: list[tuple[int, int]] = []
    spans: list[tuple[int, int]] = []
    for pos in hit.tolist():
        m = int(marks[pos])
        start_kind = m & AST_START_MASK
        end_kind = (m >> AST_END_SHIFT) & AST_START_MASK
        if start_kind:
            stack.append((start_kind, pos))
        if end_kind and stack and stack[-1][0] == end_kind:
            _, st = stack.pop()
            if not (st == 0 and pos + 1 == n):
                spans.append((st, pos + 1))
    return spans


def sidecar_specs_from_manifest(
    manifest: Mapping[str, Any], shard_dir: str | Path, *, verify: bool = True
) -> dict[str, SidecarSpec]:
    """``SidecarSpec`` per entry of a shard manifest's ``sidecars`` table, digests pinned from the manifest.

    ``manifest["sidecars"][name]`` is ``{"train_shards": [{"filename", "sha256"}, ...], "fill_inserted": int,
    "fill_pad": int}`` in train-shard order (written by ``build_midtrain_shards``; ``sidecar_specs_from_ast_report``
    builds the same table from ``build_ast_spans``'s ``ast_spans.json``); the files live in ``shard_dir``. A table
    whose file count differs from the train shard count refuses.

    ``verify=True`` (default) hashes every sidecar file and refuses a mismatch with the pinned digest:
    ``verify_manifest`` does not look at the ``sidecars`` table, and the loader trusts a pinned digest, so this is the
    point where a corrupted or swapped mask is caught on a fresh run. Pass ``verify=False`` only when the caller has
    hashed the files itself.
    """
    base = Path(shard_dir)
    n_train = len(manifest_train_shards(dict(manifest)))
    out: dict[str, SidecarSpec] = {}
    for name, entry in (manifest.get("sidecars") or {}).items():
        files = entry.get("train_shards")
        if not isinstance(files, list) or len(files) != n_train:
            raise ValueError(f"manifest sidecar {name!r} lists {None if files is None else len(files)} files for {n_train} train shards")
        for rec in files:
            require_plain_shard_name(rec.get("filename"), base / "manifest.json")
        if verify:
            for rec in files:
                path = base / rec["filename"]
                if not path.is_file():
                    raise FileNotFoundError(f"manifest sidecar {name!r} file not found: {path}")
                got = compute_file_sha256(path)
                if got != rec["sha256"]:
                    raise ValueError(
                        f"manifest sidecar {name!r} file {path} has sha256 {got} but the manifest pins {rec['sha256']}"
                    )
        out[name] = SidecarSpec(
            [base / rec["filename"] for rec in files],
            sha256=[rec["sha256"] for rec in files],
            fill_inserted=int(entry.get("fill_inserted", 0)),
            fill_pad=int(entry.get("fill_pad", 0)),
            verified=bool(verify),
        )
    return out


def _open_ast_report_file(path: Path, root: Path) -> tuple[Any, Path]:
    """Return an owned confined regular-file stream and its canonical path; caller closes it.

    POSIX opens each directory component relative to an owned descriptor with O_NOFOLLOW.
    Windows validates the actual opened handle's final path. Identity checks reject leaf
    symlinks and reparse points before reading. No shared state or thread affinity.
    """
    local_paths: list[Path] = []
    for value in (path, root):
        text = os.fspath(value)
        if text[:8].upper() == "\\\\?\\UNC\\":
            raise ValueError("AST report paths must be local paths")
        text = text.removeprefix("\\\\?\\")
        if text.startswith(("\\\\", "//")):
            raise ValueError("AST report paths must be local paths")
        local_paths.append(Path(text))
    path, root = local_paths
    root_abs = os.path.normcase(os.path.abspath(root))
    root_abs_pfx = root_abs if root_abs.endswith(os.sep) else root_abs + os.sep
    path_abs = os.path.normcase(os.path.abspath(path))
    if not path_abs.startswith(root_abs_pfx):
        raise ValueError(f"AST file {path} is outside {root}")
    if os.name == "nt":
        current_abs = root_abs
        for component in Path(os.path.relpath(path_abs, root_abs)).parts:
            current_abs = os.path.normcase(os.path.abspath(os.path.join(current_abs, component)))
            if not current_abs.startswith(root_abs_pfx):
                raise ValueError(f"AST path {current_abs} is outside {root}")
            entry = os.lstat(current_abs)
            if stat.S_ISLNK(entry.st_mode) or getattr(entry, "st_file_attributes", 0) & 0x400:
                raise ValueError(f"AST path {current_abs} contains a symlink or reparse point")
    root_real = os.path.normcase(os.path.realpath(root))
    root_pfx = root_real if root_real.endswith(os.sep) else root_real + os.sep
    path_real = os.path.normcase(os.path.realpath(path))
    if not path_real.startswith(root_pfx):
        raise ValueError(f"AST file {path} resolves outside {root}")
    if not path_abs.startswith(root_abs_pfx):
        raise ValueError(f"AST file {path} is outside {root}")
    before = os.lstat(path_abs)
    if not stat.S_ISREG(before.st_mode) or getattr(before, "st_file_attributes", 0) & 0x400:
        raise ValueError(f"AST file {path} must be a regular file without a symlink or reparse point")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    if os.name == "posix":
        directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        directory_fd = os.open(root_real, directory_flags)
        try:
            components = Path(os.path.relpath(path_real, root_real)).parts
            if not components or any(c in ("", ".", "..") for c in components):
                raise ValueError(f"AST file {path} resolves outside {root}")
            walk_real = root_real
            for component in components[:-1]:
                candidate = os.path.normcase(os.path.realpath(os.path.join(walk_real, component)))
                if not candidate.startswith(root_pfx) or os.path.dirname(candidate) != walk_real:
                    raise ValueError(f"AST file {path} traverses outside {root}")
                next_fd = os.open(os.path.basename(candidate), directory_flags, dir_fd=directory_fd)
                prev_fd = directory_fd
                directory_fd = next_fd
                os.close(prev_fd)
                walk_real = candidate
            leaf_candidate = os.path.normcase(os.path.realpath(os.path.join(walk_real, components[-1])))
            if not leaf_candidate.startswith(root_pfx) or os.path.dirname(leaf_candidate) != walk_real:
                raise ValueError(f"AST file {path} resolves outside {root}")
            fd = os.open(os.path.basename(leaf_candidate), flags, dir_fd=directory_fd)
        finally:
            os.close(directory_fd)
    else:
        if not path_real.startswith(root_pfx):
            raise ValueError(f"AST file {path} resolves outside {root}")
        fd = os.open(path_real, flags)
    fd_owned = True
    try:
        opened = os.fstat(fd)
        if not path_abs.startswith(root_abs_pfx):
            raise ValueError(f"AST file {path} moved outside {root}")
        after = os.lstat(path_abs)
        if not stat.S_ISREG(opened.st_mode) or not os.path.samestat(before, opened) or not os.path.samestat(after, opened):
            raise ValueError(f"AST file {path} changed while opening")
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes
            import msvcrt

            final_path = ctypes.WinDLL("kernel32", use_last_error=True).GetFinalPathNameByHandleW
            final_path.argtypes = (wintypes.HANDLE, wintypes.LPWSTR, wintypes.DWORD, wintypes.DWORD)
            final_path.restype = wintypes.DWORD
            handle = msvcrt.get_osfhandle(fd)
            length = final_path(handle, None, 0, 0)
            if not length:
                raise ctypes.WinError(ctypes.get_last_error())
            buffer = ctypes.create_unicode_buffer(length + 1)
            copied = final_path(handle, buffer, length + 1, 0)
            if not copied or copied > length:
                raise ValueError(f"AST file {path} changed while resolving its opened handle")
            handle_real = buffer.value
            if handle_real.startswith("\\\\?\\UNC\\"):
                handle_real = "\\\\" + handle_real[8:]
            elif handle_real.startswith("\\\\?\\"):
                handle_real = handle_real[4:]
            handle_real_nc = os.path.normcase(handle_real)
            if not handle_real_nc.startswith(root_pfx):
                raise ValueError(f"AST file {path} opened outside {root}")
            path_real_out = handle_real
        else:
            path_real_out = path_real
        recheck_real = os.path.normcase(os.path.realpath(path_abs))
        if not recheck_real.startswith(root_pfx):
            raise ValueError(f"AST file {path} moved outside {root} while opening")
        fd_owned = False
        stream = os.fdopen(fd, "rb")
    except BaseException:
        if fd_owned:
            try:
                os.close(fd)
            except OSError:
                pass
        raise
    return stream, Path(path_real_out)


def sidecar_specs_from_ast_report(
    report_path: str | Path, manifest: Mapping[str, Any], *, name: str = "ast", verify: bool = True,
    report_root: str | Path | None = None,
) -> dict[str, SidecarSpec]:
    """Load a confined, at most 16 MiB AST report and its ordered per-shard sidecars.

    Relative report paths resolve under report_root (default the supplied path's parent).
    Sidecar names are plain filenames next to the report. All files are regular and confined
    to report_root. Digest verification streams sidecars without mapping them. Returned
    immutable specs own canonical paths and digests only, with no retained handles or thread
    affinity. Keep the dataset stable after constructing these path-only specs.
    """
    raw_rp = os.fspath(report_path)
    if raw_rp[:8].upper() == "\\\\?\\UNC\\" or raw_rp[:4] in ("\\\\?\\", "\\\\.\\") or raw_rp.startswith(("\\\\", "//")):
        raise ValueError("AST report path must use local paths")
    report_path = Path(raw_rp)
    if report_root is not None:
        raw_root = os.fspath(report_root)
        if raw_root[:8].upper() == "\\\\?\\UNC\\" or raw_root.removeprefix("\\\\?\\").startswith(("\\\\", "//")):
            raise ValueError("AST report root must be a local path")
        root = Path(raw_root.removeprefix("\\\\?\\"))
        root_real_chk = os.path.normcase(os.path.realpath(root))
        root_pfx_chk = root_real_chk if root_real_chk.endswith(os.sep) else root_real_chk + os.sep
        if not report_path.is_absolute():
            joined_rp = os.path.join(root_real_chk, str(report_path))
            candidate_rp = os.path.normcase(os.path.realpath(joined_rp))
            if not candidate_rp.startswith(root_pfx_chk):
                raise ValueError(f"AST report {report_path} resolves outside {root}")
            report_path = Path(joined_rp)
    else:
        root = report_path.parent
    if not isinstance(name, str) or not name.strip():
        raise ValueError("AST sidecar name must be a non-empty string")
    if name in (manifest.get("sidecars") or {}):
        raise ValueError(f"duplicate sidecar name {name!r} in manifest and standalone AST report")
    stream, report_path = _open_ast_report_file(report_path, root)
    with stream:
        limit = 16 * 1024 * 1024
        size = os.fstat(stream.fileno()).st_size
        if size > limit:
            raise ValueError(f"AST report {report_path} exceeds 16 MiB")
        raw = stream.read(size + 1)
        if len(raw) != size:
            raise ValueError(f"AST report {report_path} changed size while reading")
    report = json.loads(raw)
    if not isinstance(report, dict):
        raise ValueError(f"AST report {report_path} must be a JSON object")
    recs = report.get("sidecars")
    shards = manifest_train_shards(dict(manifest))
    if not isinstance(recs, list) or len(recs) != len(shards):
        count = len(recs) if isinstance(recs, list) else None
        raise ValueError(f"{report_path} lists {count} sidecars for {len(shards)} train shards")
    paths: list[Path] = []
    digests: list[str] = []
    filenames: set[str] = set()
    for rec, shard in zip(recs, shards):
        if not isinstance(rec, Mapping):
            raise ValueError(f"{report_path}: each sidecar record must be an object")
        filename = rec.get("filename")
        require_plain_shard_name(filename, report_path)
        normalized = os.path.normcase(filename)
        if normalized in filenames:
            raise ValueError(f"{report_path}: duplicate sidecar filename {filename!r}")
        filenames.add(normalized)
        if rec.get("shard") != shard.get("filename"):
            raise ValueError(f"{report_path}: sidecar {filename!r} was built for shard {rec.get('shard')!r}, manifest has {shard.get('filename')!r}")
        if rec.get("shard_sha256") is not None and shard.get("sha256") is not None and rec["shard_sha256"] != shard["sha256"]:
            raise ValueError(f"{report_path}: sidecar {filename!r} was built from a different shard than the manifest's {shard.get('filename')!r}")
        digest = rec.get("sha256")
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError(f"{report_path}: sidecar {filename!r} needs a SHA-256 hex digest")
        path = report_path.parent / filename
        stream, canonical_path = _open_ast_report_file(path, root)
        with stream:
            if verify and hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(
                    f"{report_path}: manifest pins sidecar {filename!r} whose sha256 differs from the report"
                )
        paths.append(canonical_path)
        digests.append(digest)
    return {name: SidecarSpec(paths, sha256=digests, fill_inserted=0, fill_pad=0, verified=bool(verify))}


@dataclass(frozen=True)
class SidecarSpec:
    """One per-token sidecar of a shard set: a ``uint8`` array with one byte per token of the matching shard.

    ``paths`` are the sidecar files in shard order (``paths[i]`` holds exactly one byte per token of shard ``i``);
    ``sha256`` optionally pins each file's digest (hex, same order), else the loader hashes the files itself.
    ``fill_inserted`` is the value at positions the FIM rewrite inserted (the ``<pre>``/``<suf>``/``<mid>``
    sentinels have no source token) and ``fill_pad`` the value at padding positions of a best-fit packed row.
    A pinned ``sha256`` is re-hashed by the loader on open unless ``verified=True`` (set by the manifest helpers, which
    hash the files when they build the spec). Immutable; safe to share between loaders.
    """

    paths: tuple[Path, ...]
    sha256: tuple[str, ...] | None = None
    dtype: str = "uint8"
    fill_inserted: int = 0
    fill_pad: int = 0
    verified: bool = False

    def __post_init__(self) -> None:
        raw = (self.paths,) if isinstance(self.paths, (str, os.PathLike)) else tuple(self.paths)
        if not raw:
            raise ValueError("SidecarSpec needs at least one file.")
        object.__setattr__(self, "paths", tuple(Path(p).resolve() for p in raw))
        if self.sha256 is not None:
            digests = (self.sha256,) if isinstance(self.sha256, str) else tuple(self.sha256)
            if len(digests) != len(self.paths):
                raise ValueError(f"SidecarSpec sha256 has {len(digests)} entries for {len(self.paths)} files.")
            object.__setattr__(self, "sha256", tuple(str(d) for d in digests))
        if self.dtype != "uint8":
            raise ValueError(f"SidecarSpec dtype must be 'uint8', got {self.dtype!r}")
        for name in ("fill_inserted", "fill_pad"):
            if not (0 <= int(getattr(self, name)) <= 0xFF):
                raise ValueError(f"SidecarSpec {name} must fit uint8, got {getattr(self, name)}")


def apply_fim_row(
    row: np.ndarray,
    rng: np.random.Generator,
    *,
    fim_rate: float,
    fim_spm_rate: float = 0.5,
    fim_ids: Sequence[int] = (10, 11, 12),
    bos_id: int = 1,
    eos_id: int | None = 2,
    min_segment: int = 16,
    return_src_index: bool = False,
    fim_mode: str = "random",
    ast_fraction: float = 0.9,
    ast_max_span: int = DEFAULT_AST_MAX_SPAN,
    ast_marks: np.ndarray | None = None,
    stats: dict[str, int] | None = None,
    no_fim: np.ndarray | None = None,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Fill-in-the-middle rewrite of one token row; the result has the same length and dtype as ``row``.

    The row is split into segments, each starting at a ``bos_id`` token (tokens before the first BOS form
    their own segment). A segment's body (the segment minus its leading BOS, if it has one) of at least
    ``min_segment`` tokens is rewritten with probability ``fim_rate``: two cut points are drawn uniformly
    over ``[0, len(body)]`` giving ``prefix | middle | suffix``, and the body becomes
    ``<pre> prefix <suf> suffix <mid> middle`` (PSM) or, with probability ``fim_spm_rate``,
    ``<pre> <suf> suffix <mid> prefix middle`` (SPM). ``fim_ids`` is ``(pre, suf, mid)``. A leading BOS stays
    in place. Each rewrite adds 3 tokens, so the row is truncated back to its original length.

    A document's trailing ``eos_id`` (the last token of a segment, when it is ``eos_id``) is not part of the
    rewritten body: it is moved back after the middle, so a segment reads ``... <mid> middle <eos>`` and
    ``<eos>`` is never placed before ``<mid>``. ``eos_id=None`` disables this (the legacy layout). The default
    ``2`` is ``formats.EOS_ID``; pass the tokenizer's ``eos_token_id`` when it differs. A segment cut by the
    row's end has no ``<eos>`` and is rewritten as before.

    ``row`` is not modified; when nothing is rewritten ``row`` itself is returned. ``rng`` is consumed in a
    fixed order (one draw per eligible segment, plus the cut points and SPM draw on a rewrite), so a
    per-row seed makes the result deterministic.

    ``return_src_index=True`` returns ``(new_row, src)`` instead, where ``src`` is an int64 array of the row's
    length holding, for each output position, the index of the input position it was copied from (``-1`` at the
    ``<pre>``/``<suf>``/``<mid>`` sentinels the rewrite inserted). Any per-token sidecar row is gathered with the
    same permutation: ``side_out = where(src >= 0, side[src], fill)``. The random stream and the returned tokens
    are identical with and without the flag.

    ``fim_mode="ast"`` (C2-5) needs ``ast_marks``, the row's AST-span sidecar bytes (a hard error when absent). For
    each rewritten segment one extra draw decides, with probability ``ast_fraction``, to cut at one uniformly chosen
    matched AST span of the segment body (see ``ast_spans_in_marks``) of at most ``ast_max_span`` tokens instead of two
    random cut points (plan C2-5: uniform with a length cap, so a class body of nearly the whole file is never the
    middle); a segment with no usable span falls back to random cuts. ``stats`` (if given) accumulates ``ast_attempts`` (segments that
    chose AST) and ``ast_fallbacks`` (of those, the ones without a span). ``fim_mode="random"`` consumes ``rng``
    exactly as before and is bit-identical.

    ``no_fim`` (C4-4) is a boolean array over the row: a segment containing any ``True`` position is never rewritten
    and consumes no random draws (a mid-train document with an unsupervised span must keep its layout).
    """
    if fim_mode not in FIM_MODES:
        raise ValueError(f"fim_mode must be one of {FIM_MODES}, got {fim_mode!r}")
    use_ast_mode = fim_mode == "ast"
    if use_ast_mode:
        if ast_marks is None:
            raise ValueError("fim_mode='ast' needs ast_marks (the AST-span sidecar row); none was given")
        if not (0.0 <= float(ast_fraction) <= 1.0):
            raise ValueError(f"ast_fraction must be in [0, 1], got {ast_fraction}")
        if int(ast_max_span) < 1:
            raise ValueError(f"ast_max_span must be >= 1, got {ast_max_span}")
        if int(ast_marks.shape[0]) != int(row.shape[0]):
            raise ValueError("ast_marks must have the same length as row")
    n = int(row.shape[0])
    track = bool(return_src_index)
    if fim_rate <= 0.0 or n < min_segment:
        return (row, np.arange(n, dtype=np.int64)) if track else row
    pre_id, suf_id, mid_id = (int(t) for t in fim_ids)
    bos_pos = np.flatnonzero(row == bos_id)
    starts = bos_pos.tolist()
    if not starts or starts[0] != 0:
        starts.insert(0, 0)
    starts.append(n)

    pieces: list[np.ndarray] = []
    src_all = np.arange(n, dtype=np.int64) if track else None
    src_pieces: list[np.ndarray] = []
    minus_one = np.full(1, -1, dtype=np.int64)
    changed = False
    for s, e in zip(starts[:-1], starts[1:]):
        has_bos = int(row[s]) == bos_id
        body_start = s + 1 if has_bos else s
        body_end = e - 1 if (eos_id is not None and e > body_start and int(row[e - 1]) == eos_id) else e
        length = body_end - body_start
        if length < min_segment or (no_fim is not None and bool(no_fim[s:e].any())) or rng.random() >= fim_rate:
            pieces.append(row[s:e])
            if track:
                src_pieces.append(src_all[s:e])
            continue
        span: tuple[int, int] | None = None
        if use_ast_mode and rng.random() < ast_fraction:
            spans = [sp for sp in ast_spans_in_marks(ast_marks[body_start:body_end]) if sp[1] - sp[0] <= ast_max_span]
            if stats is not None:
                stats["ast_attempts"] = stats.get("ast_attempts", 0) + 1
            if spans:
                span = spans[int(rng.integers(0, len(spans)))]
            elif stats is not None:
                stats["ast_fallbacks"] = stats.get("ast_fallbacks", 0) + 1
        if span is not None:
            a = body_start + span[0]
            b = body_start + span[1]
        else:
            cuts = np.sort(rng.integers(0, length + 1, size=2))
            a = body_start + int(cuts[0])
            b = body_start + int(cuts[1])
        spm = bool(rng.random() < fim_spm_rate)
        prefix, middle, suffix = row[body_start:a], row[a:b], row[b:body_end]
        tail = row[body_end:e]
        if has_bos:
            pieces.append(row[s:body_start])
        sent = lambda t: np.array([t], dtype=row.dtype)  # noqa: E731
        if spm:
            pieces += [sent(pre_id), sent(suf_id), suffix, sent(mid_id), prefix, middle, tail]
        else:
            pieces += [sent(pre_id), prefix, sent(suf_id), suffix, sent(mid_id), middle, tail]
        if track:
            if has_bos:
                src_pieces.append(src_all[s:body_start])
            sp, sm, ss = src_all[body_start:a], src_all[a:b], src_all[b:body_end]
            st = src_all[body_end:e]
            if spm:
                src_pieces += [minus_one, minus_one, ss, minus_one, sp, sm, st]
            else:
                src_pieces += [minus_one, sp, minus_one, ss, minus_one, sm, st]
        changed = True
    if not changed:
        return (row, np.arange(n, dtype=np.int64)) if track else row
    out = np.concatenate(pieces)[:n]
    if track:
        return out, np.concatenate(src_pieces)[:n]
    return out


def normalize_worker_weights(worker_weights: Sequence[float], world_size: int) -> tuple[float, ...]:
    """Validate and normalize per-rank shard weights to sum to 1.0."""
    if isinstance(worker_weights, (str, bytes)):
        raise ValueError(f"worker_weights must be a sequence of numbers, got {type(worker_weights).__name__}")
    raw = list(worker_weights)
    if len(raw) != int(world_size):
        raise ValueError(
            f"worker_weights has {len(raw)} entries for world_size={world_size} (must provide one positive weight per rank)"
        )
    vals: list[float] = []
    for i, item in enumerate(raw):
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"worker_weights[{i}] must be a finite positive number, got {item!r}")
        fval = float(item)
        if not (math.isfinite(fval) and fval > 0.0):
            raise ValueError(f"worker_weights[{i}] must be a finite positive number, got {item!r}")
        vals.append(fval)
    total = math.fsum(vals)
    return tuple(v / total for v in vals)


def compute_worker_shard_bounds(
    total_tokens: int,
    worker_rank: int,
    world_size: int,
    worker_weights: Sequence[float] | None = None,
) -> tuple[int, int]:
    """Return disjoint contiguous ``[start, end)`` token bounds for ``worker_rank`` of ``world_size``.

    When ``worker_weights`` is ``None``, splits ``[0, total_tokens)`` evenly (identical to the legacy formula).
    When ``worker_weights`` is given, partitions ``[0, total_tokens)`` in proportion to the normalized weights
    with zero overlap and zero dropped tokens across ranks ``0..world_size-1``.
    """
    if worker_weights is None:
        base = total_tokens // world_size
        rem = total_tokens % world_size
        start = worker_rank * base + min(worker_rank, rem)
        end = start + base + (1 if worker_rank < rem else 0)
        return start, end
    norm = normalize_worker_weights(worker_weights, world_size)
    bounds = [0]
    cum = 0.0
    for r in range(world_size - 1):
        cum += norm[r]
        pos = int(round(total_tokens * cum))
        bounds.append(max(bounds[-1], min(total_tokens, pos)))
    bounds.append(total_tokens)
    return bounds[worker_rank], bounds[worker_rank + 1]


def _load_readonly_array_no_mmap(
    path: Path,
    *,
    dtype: np.dtype[Any],
    expected_count: int,
    label: str,
) -> np.ndarray:
    """Load a shard or sidecar into a read-only ``np.ndarray`` using regular file I/O (zero ``mmap``)."""
    dt = np.dtype(dtype)
    if expected_count < 0:
        raise ValueError(f"{label} {path} has invalid expected_count={expected_count}")
    expected_bytes = int(expected_count) * int(dt.itemsize)
    arr = np.empty(expected_count, dtype=dt)
    view = memoryview(arr).cast("B")
    got_bytes = 0
    with open(path, "rb") as fh:
        while got_bytes < expected_bytes:
            n = fh.readinto(view[got_bytes:])
            if not n:
                break
            got_bytes += n
        trailing = fh.read(1)
    if got_bytes != expected_bytes or trailing != b"":
        raise ValueError(f"{label} {path} changed size while the loader was opening it.")
    arr.flags.writeable = False
    return arr


class PinnedShardLoader:
    """Uint16 shard loader with disjoint worker partitioning, pinned ring H2D, and exact resume.

    Defaults to memory-mapped reads (``use_mmap=True``); pass ``use_mmap=False`` or set
    ``ORRERY_DISABLE_MMAP=1`` (also ``true``/``yes``/``on``) to load both ``uint16`` token shards
    and ``uint8`` sidecars via regular buffered file I/O (``_load_readonly_array_no_mmap``, zero
    ``mmap``), which avoids Windows commit-charge pressure during concurrent training.

    ``bin_path`` is one shard file or an ordered sequence of shard files that are read as a single
    concatenated token stream. The worker slice ``[shard_start, shard_end)`` is taken from that stream.

    Epochs: epoch 0 reads the worker slice from its head (or from a seeded offset with
    ``randomize_first_epoch``, or as a permutation of BOS-delimited documents with ``doc_shuffle``). At the end of the slice the loader raises
    ``EpochWrapError`` unless ``allow_epochs=True``; with it, every later epoch reads the whole slice
    once as a ring starting at a random offset seeded by ``(epoch_seed, worker_rank, epoch)``, so window
    boundaries differ between epochs, and the start of each epoch is logged.

    Pinned ring: on CUDA each batch is staged in one of ``ring_size`` pinned host buffers and copied
    with ``non_blocking=True``. A CUDA event is recorded on the copy's stream after each copy and waited
    on before that slot is written again, so a host buffer is never refilled while its copy is still
    in flight, whatever the ring size and however many batches the caller queues. On CPU there are no
    events.

    Ownership/threading: owns its shard arrays (mmaps when ``use_mmap=True``, read-only buffered
    ``np.ndarray`` objects when ``use_mmap=False`` or ``ORRERY_DISABLE_MMAP=1``), host staging ring
    and ring events; use from one thread only; ``close()`` releases both mmaps and buffered arrays
    (needed on Windows before memory-mapped files can be replaced). Hot path (``next_batch``): no
    allocation on CUDA after each slot's first use (ring buffers and events are reused), one or two
    array-to-host copies, one event wait (normally already complete) and one event record per call.
    With ``doc_shuffle`` there is one copy per document piece, and with ``fim_rate > 0`` a
    ``default_rng`` and an ``np.concatenate`` per row; both run synchronously in the caller.

    Sidecars (``sidecars={name: SidecarSpec}``): per-token ``uint8`` arrays loaded with the same
    ``use_mmap`` / ``ORRERY_DISABLE_MMAP`` mode (via ``np.memmap`` or ``_load_readonly_array_no_mmap``),
    slice, document-permutation, ring and epoch logic as the tokens, so ``side[name][r, t]`` always describes
    ``x[r, t]``. The FIM rewrite gathers them with the source index of ``apply_fim_row`` (inserted sentinels take
    ``fill_inserted``). With sidecars ``next_batch`` returns ``(x, y, side)`` where ``side`` maps each name to a
    ``uint8`` tensor shaped like ``x`` on the target device (allocated per call); without them the 2-tuple
    ``(x, y)`` API and every produced batch are unchanged. Each sidecar file must hold exactly one byte per token
    of its shard; its SHA-256 goes into ``state_dict`` and a mismatch on restore refuses.

    ``pack_mode="best_fit"`` (C5-PK) packs whole documents instead of cutting the stream at ``seq_len``: each epoch
    permutes the worker slice's BOS-delimited documents, groups ``pack_buffer_docs`` of them into a buffer, splits any
    document longer than ``seq_len`` into ``seq_len`` chunks, and places the chunks best-fit-decreasing into rows (a
    chunk goes to the row with the least free space that still fits it). Row order inside a buffer is a seeded
    permutation, so the layout is a pure function of ``(epoch_seed, worker_rank, epoch, buffer, seq_len)`` and the
    resume position is ``(epoch, buffer, row)``. The tail of a row is ``pad_id`` with label ``-100`` and the sidecars'
    ``fill_pad``; ``tokens_yielded`` and ``cursor`` count real (non-pad) tokens. Each document token is served exactly
    once per epoch; an epoch ends after its last row (``EpochWrapError`` unless ``allow_epochs``, a partial final batch
    continues into the next epoch). Pack mode needs the document index (built like ``doc_shuffle``), ignores
    ``randomize_first_epoch`` and, because the layout depends on ``seq_len``, rejects ``set_shape`` with another
    ``seq_len``. ``next_batch`` then returns ``y`` distinct from ``x`` (labels with pads set to ``-100``).
    Hot path: laying out one buffer is ``O(chunks log chunks)`` Python (once per ``pack_buffer_docs`` documents).
    """

    def __init__(
        self,
        bin_path: str | Path | Sequence[str | Path],
        seq_len: int,
        batch_size: int,
        worker_rank: int = 0,
        world_size: int = 1,
        ring_size: int = 3,
        pin_memory: bool = True,
        *,
        allow_epochs: bool = False,
        epoch_seed: int = 0,
        known_sha256: Sequence[str] | None = None,
        randomize_first_epoch: bool = False,
        doc_shuffle: bool = False,
        bos_id: int = 1,
        fim_rate: float = 0.0,
        fim_spm_rate: float = 0.5,
        fim_ids: Sequence[int] = (10, 11, 12),
        eos_id: int | None = 2,
        sidecars: Mapping[str, SidecarSpec] | None = None,
        fim_mode: str = "random",
        fim_ast_fraction: float = 0.9,
        fim_ast_sidecar: str = "ast",
        fim_ast_max_span: int = DEFAULT_AST_MAX_SPAN,
        loss_mask_sidecar: str | None = None,
        manifest_kind: str | None = None,
        pack_mode: str = "concat",
        pack_buffer_docs: int = 8192,
        pad_id: int = 0,
        worker_weights: Sequence[float] | None = None,
        use_mmap: bool | None = None,
    ) -> None:
        if seq_len < 1:
            raise ValueError(f"seq_len must be >= 1, got {seq_len}")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if not (0 <= int(bos_id) <= 0xFFFF):
            raise ValueError(f"bos_id must fit uint16, got {bos_id}")
        if eos_id is not None and not (0 <= int(eos_id) <= 0xFFFF):
            raise ValueError(f"eos_id must fit uint16 (or be None), got {eos_id}")
        if not (0.0 <= float(fim_rate) <= 1.0):
            raise ValueError(f"fim_rate must be in [0, 1], got {fim_rate}")
        if not (0.0 <= float(fim_spm_rate) <= 1.0):
            raise ValueError(f"fim_spm_rate must be in [0, 1], got {fim_spm_rate}")
        fim_ids_t = tuple(int(t) for t in fim_ids)
        if len(fim_ids_t) != 3 or len(set(fim_ids_t)) != 3 or min(fim_ids_t) < 0:
            raise ValueError(f"fim_ids must be 3 distinct non-negative ids (prefix, suffix, middle), got {fim_ids}")
        if max(fim_ids_t) > 0xFFFF or int(bos_id) in fim_ids_t:
            raise ValueError(f"fim_ids must fit uint16 and differ from bos_id={bos_id}, got {fim_ids}")
        if fim_mode not in FIM_MODES:
            raise ValueError(f"fim_mode must be one of {FIM_MODES}, got {fim_mode!r}")
        if not (0.0 <= float(fim_ast_fraction) <= 1.0):
            raise ValueError(f"fim_ast_fraction must be in [0, 1], got {fim_ast_fraction}")
        if int(fim_ast_max_span) < 1:
            raise ValueError(f"fim_ast_max_span must be >= 1, got {fim_ast_max_span}")
        if fim_mode == "ast" and (not sidecars or fim_ast_sidecar not in sidecars):
            raise ValueError(
                f"fim_mode='ast' needs the AST-span sidecar {fim_ast_sidecar!r} in sidecars= "
                f"(got {sorted(sidecars) if sidecars else 'no sidecars'}); build it with build_ast_spans.py"
            )
        if pack_mode not in PACK_MODES:
            raise ValueError(f"pack_mode must be one of {PACK_MODES}, got {pack_mode!r}")
        if int(pack_buffer_docs) < 1:
            raise ValueError(f"pack_buffer_docs must be >= 1, got {pack_buffer_docs}")
        if not (0 <= int(pad_id) <= 0xFFFF):
            raise ValueError(f"pad_id must fit uint16, got {pad_id}")
        if manifest_kind == MIDTRAIN_STRUCTURED_KIND and loss_mask_sidecar is None:
            raise ValueError(
                f"a {MIDTRAIN_STRUCTURED_KIND!r} shard set must be loaded with its loss-mask sidecar "
                f"(loss_mask_sidecar=...); training on it unmasked would put tool output in the loss"
            )
        if loss_mask_sidecar is not None:
            if not sidecars or loss_mask_sidecar not in sidecars:
                raise ValueError(
                    f"loss_mask_sidecar={loss_mask_sidecar!r} names a sidecar that was not given "
                    f"(have {sorted(sidecars) if sidecars else 'none'})"
                )
            if float(fim_rate) > 0.0 and sidecars[loss_mask_sidecar].fill_inserted != 1:
                raise ValueError(
                    f"the loss-mask sidecar {loss_mask_sidecar!r} needs fill_inserted=1 with FIM on: "
                    "inserted <pre>/<suf>/<mid> sentinels are supervised"
                )
        if world_size < 1:
            raise ValueError(f"world_size must be >= 1, got {world_size}")
        if not (0 <= worker_rank < world_size):
            raise ValueError(
                f"worker_rank must satisfy 0 <= worker_rank < world_size, "
                f"got worker_rank={worker_rank}, world_size={world_size}"
            )
        norm_worker_weights = (
            normalize_worker_weights(worker_weights, world_size) if worker_weights is not None else None
        )
        if ring_size < 1:
            raise ValueError(f"ring_size must be >= 1, got {ring_size}")
        if int(epoch_seed) < 0:
            raise ValueError(f"epoch_seed must be >= 0, got {epoch_seed}")

        raw_paths = [bin_path] if isinstance(bin_path, (str, os.PathLike)) else list(bin_path)
        if not raw_paths:
            raise ValueError("PinnedShardLoader needs at least one shard file.")
        self.bin_paths: list[Path] = [Path(p).resolve() for p in raw_paths]
        self.bin_path = self.bin_paths[0]
        if known_sha256 is not None and len(known_sha256) != len(self.bin_paths):
            raise ValueError(
                f"known_sha256 has {len(known_sha256)} entries for {len(self.bin_paths)} shard files."
            )

        if use_mmap is not None:
            self.use_mmap: bool = bool(use_mmap)
        else:
            self.use_mmap = os.environ.get("ORRERY_DISABLE_MMAP", "").strip().lower() not in (
                "1",
                "true",
                "yes",
                "on",
            )

        # ``None`` entries are shards that do not overlap this worker's slice (no map, no descriptor held).
        self._mmaps: list[np.ndarray | None] | None = []
        self._sizes: list[int] = []
        self._ring: list[torch.Tensor] | None = None
        self._ring_np: list[np.ndarray] | None = None
        # One CUDA event per ring slot, recorded after the slot's last non-blocking copy (None: no copy pending).
        self._ring_events: list[Any] = [None] * int(ring_size)
        self._ring_device: torch.device | None = None
        self._sidecar_specs: dict[str, SidecarSpec] = {}
        self._sidecar_mmaps: dict[str, list[np.ndarray | None]] = {}
        self.sidecar_sha256: dict[str, str] = {}
        self._side_bufs: dict[str, np.ndarray] = {}
        try:
            for path in self.bin_paths:
                if not path.is_file():
                    raise FileNotFoundError(f"Shard file not found: {path}")
                file_bytes = path.stat().st_size
                if file_bytes == 0 or file_bytes % 2 != 0:
                    raise ValueError(
                        f"Shard {path} must have non-zero even byte length (uint16), got {file_bytes}"
                    )
                self._sizes.append(file_bytes // 2)

            # ``known_sha256`` lets a caller that has just verified the manifest skip a second full read.
            self.shard_sha256s: list[str] = (
                [str(h) for h in known_sha256]
                if known_sha256 is not None
                else [compute_file_sha256(path) for path in self.bin_paths]
            )
            self.shard_sha256 = (
                self.shard_sha256s[0]
                if len(self.shard_sha256s) == 1
                else hashlib.sha256("\n".join(self.shard_sha256s).encode("ascii")).hexdigest()
            )
            self._bounds: list[int] = [0]
            for size in self._sizes:
                self._bounds.append(self._bounds[-1] + size)
            self.total_tokens = self._bounds[-1]

            # Contiguous disjoint partitioning across [0, total_tokens) (balanced when worker_weights is None,
            # proportional to worker_weights for heterogeneous-speed workers such as Asymmetric DiLoCo).
            self.shard_start, self.shard_end = compute_worker_shard_bounds(
                self.total_tokens, worker_rank, world_size, norm_worker_weights
            )
            self.shard_len = self.shard_end - self.shard_start

            if batch_size * seq_len > self.shard_len:
                raise ValueError(
                    f"Worker rank {worker_rank}/{world_size} shard has {self.shard_len} tokens, "
                    f"which is smaller than one batch ({batch_size} * {seq_len} = {batch_size * seq_len})."
                )

            # Map only the shards that overlap the worker slice: every rank used to hold one mmap (and, on POSIX,
            # one file descriptor) per shard in the corpus, which hits RLIMIT_NOFILE with thousands of shards.
            for i, path in enumerate(self.bin_paths):
                if self._bounds[i] < self.shard_end and self._bounds[i + 1] > self.shard_start:
                    if self.use_mmap:
                        mm: np.ndarray = np.memmap(path, dtype=np.dtype("<u2"), mode="r")
                        if int(mm.shape[0]) != self._sizes[i]:
                            raise ValueError(f"Shard {path} changed size while the loader was opening it.")
                    else:
                        mm = _load_readonly_array_no_mmap(
                            path,
                            dtype=np.dtype("<u2"),
                            expected_count=self._sizes[i],
                            label="Shard",
                        )
                    self._mmaps.append(mm)
                else:
                    self._mmaps.append(None)
            if sidecars:
                self._open_sidecars(sidecars)
        except BaseException:
            self.close()
            raise

        self.seq_len = int(seq_len)
        self.batch_size = int(batch_size)
        self.worker_rank = int(worker_rank)
        self.world_size = int(world_size)
        self.worker_weights: tuple[float, ...] | None = norm_worker_weights
        self.ring_size = int(ring_size)
        self.pin_memory = bool(pin_memory)
        self.allow_epochs = bool(allow_epochs)
        self.epoch_seed = int(epoch_seed)

        # ``_cursor`` counts tokens consumed in the current epoch; the read position is
        # ``(_epoch_offset + _cursor) % shard_len`` inside the worker slice.
        self.randomize_first_epoch = bool(randomize_first_epoch)
        self.doc_shuffle = bool(doc_shuffle)
        self.bos_id = int(bos_id)
        self.eos_id = None if eos_id is None else int(eos_id)
        self.fim_rate = float(fim_rate)
        self.fim_spm_rate = float(fim_spm_rate)
        self.fim_ids = fim_ids_t
        self.fim_mode = str(fim_mode)
        self.fim_ast_fraction = float(fim_ast_fraction)
        self.fim_ast_sidecar = str(fim_ast_sidecar)
        self.fim_ast_max_span = int(fim_ast_max_span)
        self.loss_mask_sidecar = None if loss_mask_sidecar is None else str(loss_mask_sidecar)
        self.pack_mode = str(pack_mode)
        self.pack_buffer_docs = int(pack_buffer_docs)
        self.pad_id = int(pad_id)
        self._pack_buffer: int = 0
        self._pack_row: int = 0
        self._pack_key: tuple[int, int, int, int] | None = None
        self._pack_rows: list[list[tuple[int, int]]] = []
        self.fim_ast_stats: dict[str, int] = {"ast_attempts": 0, "ast_fallbacks": 0}
        self._ast_warned = False
        self._cursor: int = 0
        self._epoch: int = 0
        self._epoch_offset: int = self._offset_for_epoch(0)
        self._tokens_yielded: int = 0
        self._rows_yielded: int = 0
        # Document index (doc_shuffle): sorted document starts and lengths inside the worker slice, plus the
        # current epoch's permuted layout (stream start of each permuted document is ``_perm_end - _perm_len``).
        self._doc_starts: np.ndarray | None = None
        self._doc_lens: np.ndarray | None = None
        self._head_is_fragment = False  # the slice starts mid-document (no bos at slice offset 0); see _build_doc_index
        self._perm_key: tuple[int, int] | None = None
        self._perm_src: np.ndarray | None = None
        self._perm_len: np.ndarray | None = None
        self._perm_end: np.ndarray | None = None
        if self.doc_shuffle or self.pack_mode == "best_fit":
            try:
                self._build_doc_index()
            except BaseException:
                self.close()
                raise

        # Reusable host int64 staging ring (lazily allocated per target device type & shape)
        self._ring_pinned: bool = False
        self._ring_idx: int = 0

    def _open_sidecars(self, sidecars: Mapping[str, SidecarSpec]) -> None:
        """Verify and map every sidecar like the token shards (only the shards overlapping this worker's slice)."""
        for name, spec in sidecars.items():
            if not isinstance(name, str) or not name:
                raise ValueError(f"sidecar names must be non-empty strings, got {name!r}")
            if not isinstance(spec, SidecarSpec):
                raise TypeError(f"sidecar {name!r} must be a SidecarSpec, got {type(spec).__name__}")
            if len(spec.paths) != len(self.bin_paths):
                raise ValueError(
                    f"sidecar {name!r} has {len(spec.paths)} files for {len(self.bin_paths)} shard files."
                )
            for i, path in enumerate(spec.paths):
                if not path.is_file():
                    raise FileNotFoundError(f"Sidecar {name!r} file not found: {path}")
                got = path.stat().st_size
                if got != self._sizes[i]:
                    raise ValueError(
                        f"Sidecar {name!r} file {path} has {got} bytes but shard {self.bin_paths[i]} has "
                        f"{self._sizes[i]} tokens (one byte per token required)."
                    )
            digests = (
                list(spec.sha256) if spec.sha256 is not None else [compute_file_sha256(p) for p in spec.paths]
            )
            if spec.sha256 is not None:
                # A pinned digest is checked against the bytes unless the spec says the builder already hashed them
                # (``verified``); only the files this worker maps are read.
                for i, (path, want) in enumerate(zip(spec.paths, digests)):
                    if len(want) != 64 or any(c not in "0123456789abcdef" for c in want):
                        raise ValueError(f"sidecar {name!r} sha256 for {path} is not a hex digest: {want!r}")
                    overlaps = self._bounds[i] < self.shard_end and self._bounds[i + 1] > self.shard_start
                    if not spec.verified and overlaps:
                        got = compute_file_sha256(path)
                        if got != want:
                            raise ValueError(f"Sidecar {name!r} file {path} has sha256 {got} but {want} was pinned.")
            maps: list[np.ndarray | None] = []
            for i, path in enumerate(spec.paths):
                if self._bounds[i] < self.shard_end and self._bounds[i + 1] > self.shard_start:
                    if self.use_mmap:
                        mm: np.ndarray = np.memmap(path, dtype=np.uint8, mode="r")
                        if int(mm.shape[0]) != self._sizes[i]:
                            raise ValueError(f"Sidecar {path} changed size while the loader was opening it.")
                    else:
                        mm = _load_readonly_array_no_mmap(
                            path,
                            dtype=np.dtype(np.uint8),
                            expected_count=self._sizes[i],
                            label="Sidecar",
                        )
                    maps.append(mm)
                else:
                    maps.append(None)
            self._sidecar_specs[name] = spec
            self._sidecar_mmaps[name] = maps
            self.sidecar_sha256[name] = (
                digests[0] if len(digests) == 1 else hashlib.sha256("\n".join(digests).encode("ascii")).hexdigest()
            )

    def _no_fim_row(self, row: np.ndarray, r: int) -> np.ndarray | None:
        """Positions that forbid rewriting their segment under a loss mask (``None`` without one).

        A segment with an unsupervised (mask 0) token is skipped, and so is a segment this row cuts (it starts without
        ``bos_id`` or ends without ``eos_id``), because its unsupervised part may lie outside the row. A segment's own
        leading ``bos_id`` does not count: ``apply_fim_row`` keeps it in place, and the mid-train builder writes every
        document's delimiter with mask 0, so counting it would block FIM for every such document.
        """
        if self.loss_mask_sidecar is None:
            return None
        flags = self._side_bufs[self.loss_mask_sidecar].reshape(self.batch_size, self.seq_len)[r, : row.shape[0]] == 0
        flags[row == self.bos_id] = False  # every bos starts its own segment and is never moved by the rewrite
        if int(row[0]) != self.bos_id:
            flags[0] = True
        if self.eos_id is not None and int(row[-1]) != self.eos_id:
            flags[-1] = True
        return flags

    @property
    def fim_ast_fallback_share(self) -> float:
        """Share of AST-FIM segments so far that had no matched span and fell back to random cuts."""
        attempts = self.fim_ast_stats["ast_attempts"]
        return self.fim_ast_stats["ast_fallbacks"] / attempts if attempts else 0.0

    def _warn_ast_fallbacks(self) -> None:
        if not self._ast_warned and self.fim_ast_stats["ast_attempts"] >= 100 and self.fim_ast_fallback_share > 0.5:
            self._ast_warned = True
            warnings.warn(
                f"AST FIM: {self.fim_ast_fallback_share:.0%} of {self.fim_ast_stats['ast_attempts']} AST segments "
                f"fell back to random cuts (sidecar {self.fim_ast_sidecar!r} has too few matched spans for this data)",
                RuntimeWarning,
                stacklevel=3,
            )

    @property
    def sidecar_names(self) -> tuple[str, ...]:
        return tuple(self._sidecar_specs)

    @property
    def cursor(self) -> int:
        return self._cursor

    @property
    def epoch(self) -> int:
        return self._epoch

    @property
    def epoch_offset(self) -> int:
        return self._epoch_offset

    @property
    def tokens_yielded(self) -> int:
        return self._tokens_yielded

    @property
    def is_pinned(self) -> bool:
        return bool(self._ring and self._ring_pinned)

    def _wait_ring_events(self) -> None:
        """Block until every pending non-blocking copy out of the ring has finished, then forget the events."""
        for event in self._ring_events:
            if event is not None:
                event.synchronize()
        self._ring_events = [None] * len(self._ring_events)

    def _ensure_ring(self, use_pinned: bool) -> None:
        if self._ring is not None and self._ring_pinned == use_pinned:
            return
        # The old buffers are about to be dropped: let their copies finish first.
        self._wait_ring_events()
        self._ring = [
            torch.empty(
                (self.batch_size, self.seq_len),
                dtype=torch.int64,
                pin_memory=use_pinned,
            )
            for _ in range(self.ring_size)
        ]
        self._ring_np = [buf.view(-1).numpy() for buf in self._ring]
        self._ring_pinned = use_pinned
        self._ring_idx = 0

    def set_shape(self, batch_size: int, seq_len: int) -> None:
        """Resize (batch_size, seq_len) for sequence-length warmup while preserving cursor & epoch."""
        if batch_size < 1 or seq_len < 1:
            raise ValueError(f"batch_size and seq_len must be >= 1, got ({batch_size}, {seq_len})")
        if batch_size * seq_len > self.shard_len:
            raise ValueError(
                f"Requested batch ({batch_size} * {seq_len} = {batch_size * seq_len}) exceeds "
                f"worker shard length ({self.shard_len})."
            )
        if self.pack_mode == "best_fit" and int(seq_len) != self.seq_len:
            raise ValueError("pack_mode='best_fit' lays rows out for one seq_len; set_shape may only change batch_size")
        if int(batch_size) != self.batch_size or int(seq_len) != self.seq_len:
            self._wait_ring_events()
            self.batch_size = int(batch_size)
            self.seq_len = int(seq_len)
            self._ring = None
            self._ring_np = None
            self._ring_idx = 0

    def _build_doc_index(self) -> None:
        """Index BOS-delimited documents of the worker slice (vectorised over the memmaps, chunked)."""
        assert self._mmaps is not None
        chunk = 1 << 23
        found: list[np.ndarray] = [np.zeros(1, dtype=np.int64)]
        for idx, mm in enumerate(self._mmaps):
            if mm is None:
                continue  # no overlap with the worker slice
            lo = max(self.shard_start, self._bounds[idx])
            hi = min(self.shard_end, self._bounds[idx + 1])
            for c0 in range(lo, hi, chunk):
                c1 = min(hi, c0 + chunk)
                hits = np.flatnonzero(mm[c0 - self._bounds[idx] : c1 - self._bounds[idx]] == self.bos_id)
                if hits.size:
                    found.append(hits.astype(np.int64) + (c0 - self.shard_start))
        starts = np.unique(np.concatenate(found))  # sorted, 0 always present (head is its own unit)
        self._doc_starts = starts
        self._doc_lens = np.diff(np.append(starts, np.int64(self.shard_len)))
        # With world_size > 1 the slice can start mid-document: the head unit then has no leading bos and is the tail
        # of a document another worker holds. Best-fit packing treats it as a continuation (it heads its own row).
        head = np.zeros(1, dtype=np.int64)
        self._read_linear(0, 1, head)
        self._head_is_fragment = int(head[0]) != int(self.bos_id)

    def _ensure_perm(self) -> None:
        key = (self._epoch, self.epoch_seed)
        if self._perm_key == key:
            return
        assert self._doc_starts is not None and self._doc_lens is not None
        rng = np.random.default_rng([self.epoch_seed, self.worker_rank, self._epoch])
        perm = rng.permutation(self._doc_starts.shape[0])
        self._perm_src = self._doc_starts[perm]
        self._perm_len = self._doc_lens[perm]
        self._perm_end = np.cumsum(self._perm_len)
        self._perm_key = key

    def _read_perm(self, start: int, n: int, out: np.ndarray, mmaps: list | None = None) -> None:
        """Copy ``n`` tokens of the permuted-document stream of the current epoch starting at ``start``."""
        self._ensure_perm()
        assert self._perm_src is not None and self._perm_len is not None and self._perm_end is not None
        done = 0
        pos = start
        while done < n:
            if pos >= self.shard_len:
                pos = 0
            i = int(np.searchsorted(self._perm_end, pos, side="right"))
            seg_begin = int(self._perm_end[i] - self._perm_len[i])
            within = pos - seg_begin
            take = min(n - done, int(self._perm_len[i]) - within)
            self._read_linear(int(self._perm_src[i]) + within, take, out[done : done + take], mmaps)
            done += take
            pos += take

    def _offset_for_epoch(self, epoch: int) -> int:
        if self.doc_shuffle or self.pack_mode == "best_fit":
            return 0  # the document permutation already randomises every epoch, including epoch 0
        if epoch == 0 and not self.randomize_first_epoch:
            return 0
        rng = np.random.default_rng([self.epoch_seed, self.worker_rank, epoch])
        return int(rng.integers(0, self.shard_len))

    def _wrap_error(self) -> EpochWrapError:
        return EpochWrapError(
            f"Training data exhausted: worker rank {self.worker_rank}/{self.world_size} has read "
            f"{self._cursor:,} of {self.shard_len:,} tokens of epoch {self._epoch} and cannot serve another "
            f"batch of {self.batch_size * self.seq_len:,}. Prepare more shards, or pass "
            f"allow_epochs=True (--allow-epochs) to train over the same data again."
        )

    def _begin_next_epoch(self) -> None:
        if not self.allow_epochs:
            raise self._wrap_error()
        self._epoch += 1
        self._epoch_offset = self._offset_for_epoch(self._epoch)
        self._cursor = 0
        self._pack_buffer = 0
        self._pack_row = 0
        try:
            print(
                f"[data] rank {self.worker_rank}/{self.world_size}: epoch {self._epoch} starts at token offset "
                f"{self._epoch_offset:,} of {self.shard_len:,} (epoch_seed={self.epoch_seed})",
                flush=True,
            )
        except (OSError, ValueError):
            pass

    def _read_linear(self, start: int, n: int, out: np.ndarray, mmaps: list | None = None) -> None:
        """Copy ``n`` tokens starting ``start`` tokens into the worker slice (no wrap) into ``out``.

        ``mmaps`` selects the parallel per-shard maps to read (a sidecar's); the default is the token shards.
        """
        if n <= 0:
            return
        if mmaps is None:
            mmaps = self._mmaps
        assert mmaps is not None
        pos = self.shard_start + start
        # Index of the shard file holding ``pos`` (O(log S) across multi-shard corpora).
        idx = bisect.bisect_right(self._bounds, pos) - 1
        done = 0
        while done < n:
            local = pos - self._bounds[idx]
            take = min(n - done, self._sizes[idx] - local)
            mm = mmaps[idx]
            assert mm is not None, "read outside the worker slice"
            out[done : done + take] = mm[local : local + take]
            done += take
            pos += take
            idx += 1

    def _read_ring(self, consumed: int, n: int, out: np.ndarray, mmaps: list | None = None) -> None:
        """Copy ``n`` tokens of the current epoch, starting after ``consumed`` tokens, into ``out``."""
        start = (self._epoch_offset + consumed) % self.shard_len
        if self.doc_shuffle:
            self._read_perm(start, n, out, mmaps)
            return
        first = min(n, self.shard_len - start)
        self._read_linear(start, first, out[:first], mmaps)
        if first < n:
            self._read_linear(0, n - first, out[first:], mmaps)

    def _read_ring_all(self, consumed: int, n: int, lo: int, host_np: np.ndarray) -> None:
        """Read ``n`` tokens of the current epoch into ``host_np[lo:lo+n]`` and every sidecar's buffer likewise."""
        self._read_ring(consumed, n, host_np[lo : lo + n])
        for name, maps in self._sidecar_mmaps.items():
            self._read_ring(consumed, n, self._side_bufs[name][lo : lo + n], maps)

    def _pack_layout(self, buffer: int) -> list[list[tuple[int, int]]]:
        """Rows (lists of ``(slice_start, length)`` chunks) of one buffer of the current epoch, best-fit-decreasing."""
        key = (self._epoch, self.epoch_seed, buffer, self.seq_len)
        if self._pack_key == key:
            return self._pack_rows
        self._ensure_perm()
        assert self._perm_src is not None and self._perm_len is not None
        k = self.pack_buffer_docs
        lo, hi = buffer * k, min((buffer + 1) * k, int(self._perm_src.shape[0]))
        starts: list[int] = []
        lens: list[int] = []
        cont: list[bool] = []  # chunk continues a split document (no leading bos): must head its row
        for src, ln in zip(self._perm_src[lo:hi].tolist(), self._perm_len[lo:hi].tolist()):
            # the slice-head unit (src 0) of a slice that starts mid-document has no bos even at off 0
            head_frag = src == 0 and self._head_is_fragment
            for off in range(0, ln, self.seq_len):
                starts.append(src + off)
                lens.append(min(self.seq_len, ln - off))
                cont.append(off > 0 or head_frag)
        # continuation chunks first (each heads a fresh row), then the rest longest-first into the leftover space
        order = np.lexsort((-np.asarray(lens, dtype=np.int64), ~np.asarray(cont, dtype=bool))).tolist()
        rows: list[list[tuple[int, int]]] = []
        free_rows: dict[int, list[int]] = {}  # free space -> rows with exactly that much space left
        spaces: list[int] = []  # sorted distinct free spaces that have a row
        for i in order:
            ln = lens[i]
            # A continuation chunk has no document-start token; placed after another document it would join that
            # document in the intra-document mask, so it always opens a fresh row.
            at = len(spaces) if cont[i] else bisect.bisect_left(spaces, ln)
            if at == len(spaces):
                rows.append([(starts[i], ln)])
                left = self.seq_len - ln
                row_id = len(rows) - 1
            else:
                space = spaces[at]
                bucket = free_rows[space]
                row_id = bucket.pop()
                if not bucket:
                    del free_rows[space]
                    spaces.pop(at)
                rows[row_id].append((starts[i], ln))
                left = space - ln
            if left > 0:
                if left not in free_rows:
                    free_rows[left] = []
                    bisect.insort(spaces, left)
                free_rows[left].append(row_id)
        rng = np.random.default_rng([self.epoch_seed, self.worker_rank, 2, self._epoch, buffer])
        self._pack_rows = [rows[j] for j in rng.permutation(len(rows)).tolist()]
        self._pack_key = key
        return self._pack_rows

    def _pack_next_row(self) -> list[tuple[int, int]] | None:
        """The next row of the current epoch (advancing ``(buffer, row)``), or ``None`` after the epoch's last row."""
        assert self._doc_starts is not None, "pack mode builds the document index"
        n_buffers = -(-int(self._doc_starts.shape[0]) // self.pack_buffer_docs)
        while self._pack_buffer < n_buffers:
            rows = self._pack_layout(self._pack_buffer)
            if self._pack_row < len(rows):
                row = rows[self._pack_row]
                self._pack_row += 1
                return row
            self._pack_buffer += 1
            self._pack_row = 0
        return None

    def _fill_packed(self, host_np: np.ndarray) -> np.ndarray:
        """Fill ``host_np`` (and the sidecar buffers) with packed rows; return the real-token count of each row."""
        rows_t = host_np.reshape(self.batch_size, self.seq_len)
        real = np.zeros(self.batch_size, dtype=np.int64)
        saved = (self._epoch, self._epoch_offset, self._cursor, self._pack_buffer, self._pack_row)
        for r in range(self.batch_size):
            spec = self._pack_next_row()
            if spec is None:
                if not self.allow_epochs:
                    self._epoch, self._epoch_offset, self._cursor, self._pack_buffer, self._pack_row = saved
                    raise self._wrap_error()
                self._begin_next_epoch()
                spec = self._pack_next_row()
                if spec is None:
                    raise RuntimeError("the worker slice holds no documents")
            row = rows_t[r]
            row[:] = self.pad_id
            side_rows = {
                name: self._side_bufs[name].reshape(self.batch_size, self.seq_len)[r] for name in self._sidecar_mmaps
            }
            for name, srow in side_rows.items():
                srow[:] = self._sidecar_specs[name].fill_pad
            pos = 0
            for start, ln in spec:
                self._read_linear(start, ln, row[pos : pos + ln])
                for name, maps in self._sidecar_mmaps.items():
                    self._read_linear(start, ln, side_rows[name][pos : pos + ln], maps)
                pos += ln
            real[r] = pos
            self._cursor += pos
        return real

    def next_batch(
        self, device: torch.device | str
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Return ``(x, y)`` of shape ``(batch_size, seq_len)`` where ``y`` aliases ``x`` (no clone).

        With ``sidecars`` the result is ``(x, y, side)``, ``side`` mapping each sidecar name to a ``uint8`` tensor
        shaped like ``x`` (see the class doc).

        Uses reusable pinned host int64 buffers and ``non_blocking=True`` DMA on CUDA.
        On CPU, returns a detached copy from the staging buffer so callers holding multiple
        batches never see ring-buffer aliasing, while ``y`` still aliases ``x`` directly.

        Raises ``EpochWrapError`` (cursor and epoch unchanged) when the batch would run past the end
        of the data and ``allow_epochs`` is False.
        """
        if self._mmaps is None:
            raise RuntimeError("PinnedShardLoader has been closed.")

        need = self.batch_size * self.seq_len
        packed = self.pack_mode == "best_fit"
        remaining = self.shard_len - self._cursor
        if not packed and need > remaining and not self.allow_epochs:
            raise self._wrap_error()

        dev = torch.device(device)
        use_pinned = bool(self.pin_memory and dev.type == "cuda" and torch.cuda.is_available())
        if use_pinned and self._ring_device is not None and self._ring_device != dev:
            # CUDA events are bound to the device they were created on.
            self._wait_ring_events()
        self._ensure_ring(use_pinned)
        if use_pinned:
            self._ring_device = dev
        assert self._ring is not None and self._ring_np is not None

        slot = self._ring_idx
        self._ring_idx = (slot + 1) % self.ring_size
        host_buf = self._ring[slot]
        host_np = self._ring_np[slot]
        # This slot's previous non-blocking copy must have left the host buffer before it is refilled.
        slot_event = self._ring_events[slot]
        if slot_event is not None:
            slot_event.synchronize()

        for name in self._sidecar_mmaps:
            buf = self._side_bufs.get(name)
            if buf is None or buf.shape[0] != need:
                self._side_bufs[name] = np.empty(need, dtype=np.uint8)

        real: np.ndarray | None = None
        if packed:
            try:
                real = self._fill_packed(host_np)
            except EpochWrapError:
                self._ring_idx = slot  # nothing was served: give the slot back
                raise
        elif need <= remaining:
            self._read_ring_all(self._cursor, need, 0, host_np)
            self._cursor += need
        else:
            # Finish this epoch, then continue the same batch from the next epoch's offset.
            if remaining > 0:
                self._read_ring_all(self._cursor, remaining, 0, host_np)
            self._begin_next_epoch()
            rest = need - remaining
            self._read_ring_all(0, rest, remaining, host_np)
            self._cursor = rest

        self._tokens_yielded += need if real is None else int(real.sum())

        if self.fim_rate > 0.0:
            rows = host_np.reshape(self.batch_size, self.seq_len)
            for r in range(self.batch_size):
                row_rng = np.random.default_rng([self.epoch_seed, self.worker_rank, 1, self._rows_yielded + r])
                n_real = self.seq_len if real is None else int(real[r])
                row = rows[r, :n_real]
                new = apply_fim_row(
                    row,
                    row_rng,
                    fim_rate=self.fim_rate,
                    fim_spm_rate=self.fim_spm_rate,
                    fim_ids=self.fim_ids,
                    bos_id=self.bos_id,
                    eos_id=self.eos_id,
                    return_src_index=bool(self._side_bufs),
                    fim_mode=self.fim_mode,
                    ast_fraction=self.fim_ast_fraction,
                    ast_max_span=self.fim_ast_max_span,
                    ast_marks=(
                        self._side_bufs[self.fim_ast_sidecar].reshape(self.batch_size, self.seq_len)[r, :n_real]
                        if self.fim_mode == "ast"
                        else None
                    ),
                    stats=self.fim_ast_stats if self.fim_mode == "ast" else None,
                    no_fim=self._no_fim_row(row, r),
                )
                if self._side_bufs:
                    new, src = new
                    if new is not row:
                        inserted = src < 0
                        gather = np.where(inserted, 0, src)
                        for name, buf in self._side_bufs.items():
                            srow = buf.reshape(self.batch_size, self.seq_len)[r, :n_real]
                            moved = srow[gather]
                            moved[inserted] = self._sidecar_specs[name].fill_inserted
                            srow[:] = moved
                if new is not row:
                    row[:] = new
        self._rows_yielded += self.batch_size
        if self.fim_mode == "ast":
            self._warn_ast_fallbacks()

        varlen_bos = getattr(self, "_rocm_varlen_bos_id", None)
        force_varlen = bool(getattr(self, "_force_varlen_meta", False))
        want_varlen = force_varlen or (
            getattr(torch.version, "hip", None) is not None
            and dev.type != "cpu"
            and (varlen_bos is not None or self.bos_id is not None)
        )
        cu_cpu: torch.Tensor | None = None
        varlen_max_len = 0
        if want_varlen and real is None:
            bos_for_varlen = self.bos_id if varlen_bos is None else varlen_bos
            if bos_for_varlen is not None:
                from orrery.modeling_orrery import (
                    build_varlen_cu_seqlens_from_ids,
                    set_precomputed_rocm_varlen_meta,
                )

                cu_cpu, varlen_max_len = build_varlen_cu_seqlens_from_ids(host_buf, int(bos_for_varlen))

        if dev.type == "cpu":
            x = host_buf.clone()
            if cu_cpu is not None:
                set_precomputed_rocm_varlen_meta(x, cu_cpu, varlen_max_len)
        else:
            x = host_buf.to(dev, non_blocking=use_pinned)
            if use_pinned:
                if slot_event is None:
                    slot_event = torch.cuda.Event()
                    self._ring_events[slot] = slot_event
                slot_event.record(torch.cuda.current_stream(dev))
            if cu_cpu is not None:
                cu_dev = cu_cpu.to(dev, non_blocking=(use_pinned and cu_cpu.is_pinned()))
                set_precomputed_rocm_varlen_meta(x, cu_dev, varlen_max_len)
        side: dict[str, torch.Tensor] = {}
        for name, buf in self._side_bufs.items():
            t = torch.from_numpy(buf.reshape(self.batch_size, self.seq_len).copy())
            side[name] = t if dev.type == "cpu" else t.to(dev)
        # Labels: -100 (ignored by the loss) at padding and wherever the loss mask is 0; then y no longer aliases x.
        ignore: torch.Tensor | None = None
        if real is not None:
            pad_np = np.arange(self.seq_len, dtype=np.int64)[None, :] >= real[:, None]
            ignore = torch.from_numpy(pad_np)
            ignore = ignore if dev.type == "cpu" else ignore.to(dev)
        if self.loss_mask_sidecar is not None:
            zero = side[self.loss_mask_sidecar] == 0
            ignore = zero if ignore is None else (ignore | zero)
        y = x if ignore is None else x.masked_fill(ignore, -100)
        return (x, y, side) if side else (x, y)

    def state_dict(self) -> dict[str, Any]:
        """Return exact serializable cursor/epoch/worker/shard-integrity state."""
        state: dict[str, Any] = {
            "format_version": 2,
            "cursor": self._cursor,
            "epoch": self._epoch,
            "epoch_offset": self._epoch_offset,
            "epoch_seed": self.epoch_seed,
            "worker_rank": self.worker_rank,
            "world_size": self.world_size,
            "shard_sha256": self.shard_sha256,
            "num_shard_files": len(self.bin_paths),
            "shard_start": self.shard_start,
            "shard_end": self.shard_end,
            "shard_len": self.shard_len,
            "batch_size": self.batch_size,
            "seq_len": self.seq_len,
            "tokens_yielded": self._tokens_yielded,
        }
        # Extra keys only when a v2 feature is on, so states with every flag off are unchanged.
        if self.worker_weights is not None:
            state["worker_weights"] = [round(float(w), 12) for w in self.worker_weights]
        if self.randomize_first_epoch:
            state["randomize_first_epoch"] = True
        if self.doc_shuffle:
            state["doc_shuffle"] = True
            state["bos_id"] = self.bos_id
        if self.fim_rate > 0.0:
            state["fim_rate"] = self.fim_rate
            state["rows_yielded"] = self._rows_yielded
        if self.sidecar_sha256:
            state["sidecars"] = dict(self.sidecar_sha256)
        if self.loss_mask_sidecar is not None:
            state["loss_mask_sidecar"] = self.loss_mask_sidecar
        if self.pack_mode == "best_fit":
            state.update(
                pack_mode="best_fit", pack_buffer_docs=self.pack_buffer_docs, pad_id=self.pad_id,
                pack_buffer=self._pack_buffer, pack_row=self._pack_row, bos_id=self.bos_id,
            )
        if self.fim_mode == "ast":
            state["fim_mode"] = "ast"
            state["fim_ast_fraction"] = self.fim_ast_fraction
            state["fim_ast_sidecar"] = self.fim_ast_sidecar
            state["fim_ast_max_span"] = self.fim_ast_max_span
            state["fim_ast_sha256"] = self.sidecar_sha256[self.fim_ast_sidecar]
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore exact cursor/epoch after verifying shard SHA-256 and worker geometry.

        The saved ``epoch_seed`` and ``epoch_offset`` win over the constructor's, so a resumed run
        continues the same token order. States written before epoch offsets existed load as offset 0.
        """
        if not isinstance(state, dict):
            raise ValueError(f"Expected loader state_dict to be a dict, got {type(state).__name__}")

        saved_sha = state.get("shard_sha256")
        if saved_sha != self.shard_sha256:
            raise ValueError(
                f"Shard SHA-256 mismatch on loader restore: "
                f"checkpoint={saved_sha}, current={self.shard_sha256} ({self.bin_path})"
            )

        saved_rank = state.get("worker_rank")
        saved_world = state.get("world_size")
        if saved_rank != self.worker_rank or saved_world != self.world_size:
            raise ValueError(
                f"Worker topology mismatch on loader restore: "
                f"checkpoint=(rank={saved_rank}, world={saved_world}), "
                f"current=(rank={self.worker_rank}, world={self.world_size})"
            )
        cur_weights = [round(float(w), 12) for w in self.worker_weights] if self.worker_weights is not None else None
        saved_weights = state.get("worker_weights")
        if saved_weights is not None:
            if not isinstance(saved_weights, list):
                raise ValueError(f"Saved worker_weights must be a list, got {type(saved_weights).__name__}")
            saved_weights = [round(float(w), 12) for w in saved_weights]
        if saved_weights != cur_weights:
            raise ValueError(
                f"Worker weight split mismatch on loader restore: "
                f"checkpoint={saved_weights}, current={cur_weights}"
            )
        if "shard_start" in state and "shard_end" in state:
            if int(state["shard_start"]) != self.shard_start or int(state["shard_end"]) != self.shard_end:
                raise ValueError(
                    f"Worker shard slice mismatch on loader restore: "
                    f"checkpoint=[{state['shard_start']}, {state['shard_end']}), "
                    f"current=[{self.shard_start}, {self.shard_end})"
                )

        if "cursor" not in state or "epoch" not in state:
            raise ValueError(f"Loader state_dict missing required 'cursor' or 'epoch' keys: {sorted(state)}")
        cursor = int(state["cursor"])
        epoch = int(state["epoch"])
        epoch_offset = int(state.get("epoch_offset", 0))
        tokens_yielded = int(state.get("tokens_yielded", 0))
        epoch_seed = int(state["epoch_seed"]) if "epoch_seed" in state else self.epoch_seed
        if not (0 <= cursor <= self.shard_len):
            raise ValueError(
                f"Saved cursor {cursor} out of bounds for worker shard_len={self.shard_len}"
            )
        if epoch < 0:
            raise ValueError(f"Saved epoch must be >= 0, got {epoch}")
        if not (0 <= epoch_offset < self.shard_len):
            raise ValueError(
                f"Saved epoch_offset {epoch_offset} out of bounds for worker shard_len={self.shard_len}"
            )
        if epoch_seed < 0:
            raise ValueError(f"Saved epoch_seed must be >= 0, got {epoch_seed}")
        if tokens_yielded < 0:
            raise ValueError(f"Saved tokens_yielded must be >= 0, got {tokens_yielded}")

        if bool(state.get("doc_shuffle", False)) != self.doc_shuffle:
            raise ValueError(
                f"doc_shuffle mismatch on loader restore: checkpoint={bool(state.get('doc_shuffle', False))}, "
                f"current={self.doc_shuffle}"
            )
        if self.doc_shuffle and int(state.get("bos_id", self.bos_id)) != self.bos_id:
            raise ValueError(
                f"bos_id mismatch on loader restore: checkpoint={state.get('bos_id')}, current={self.bos_id}"
            )
        if float(state.get("fim_rate", 0.0)) != self.fim_rate:
            raise ValueError(
                f"fim_rate mismatch on loader restore: checkpoint={state.get('fim_rate', 0.0)}, "
                f"current={self.fim_rate}"
            )
        saved_side = state.get("sidecars") or {}
        if dict(saved_side) != self.sidecar_sha256:
            raise ValueError(
                f"Sidecar mismatch on loader restore: checkpoint={dict(saved_side)}, current={self.sidecar_sha256}"
            )
        if str(state.get("pack_mode", "concat")) != self.pack_mode:
            raise ValueError(
                f"pack_mode mismatch on loader restore: checkpoint={state.get('pack_mode', 'concat')}, "
                f"current={self.pack_mode}"
            )
        pack_buffer = pack_row = 0
        if self.pack_mode == "best_fit":
            for key, have in (("pack_buffer_docs", self.pack_buffer_docs), ("pad_id", self.pad_id), ("bos_id", self.bos_id)):
                if int(state.get(key, -1)) != have:
                    raise ValueError(f"{key} mismatch on loader restore: checkpoint={state.get(key)}, current={have}")
            pack_buffer, pack_row = int(state.get("pack_buffer", 0)), int(state.get("pack_row", 0))
            if pack_buffer < 0 or pack_row < 0:
                raise ValueError("Saved pack_buffer / pack_row must be >= 0")
        if state.get("loss_mask_sidecar") != self.loss_mask_sidecar:
            raise ValueError(
                f"loss_mask_sidecar mismatch on loader restore: checkpoint={state.get('loss_mask_sidecar')}, "
                f"current={self.loss_mask_sidecar}"
            )
        if str(state.get("fim_mode", "random")) != self.fim_mode:
            raise ValueError(
                f"fim_mode mismatch on loader restore: checkpoint={state.get('fim_mode', 'random')}, "
                f"current={self.fim_mode}"
            )
        if self.fim_mode == "ast":
            want = (
                float(state.get("fim_ast_fraction", -1.0)),
                state.get("fim_ast_sidecar"),
                int(state.get("fim_ast_max_span", -1)),
                state.get("fim_ast_sha256"),
            )
            have = (
                self.fim_ast_fraction,
                self.fim_ast_sidecar,
                self.fim_ast_max_span,
                self.sidecar_sha256[self.fim_ast_sidecar],
            )
            if want != have:
                raise ValueError(f"AST FIM setting mismatch on loader restore: checkpoint={want}, current={have}")
        # "randomize_first_epoch" in the state is informational: the epoch-0 offset it produced is
        # restored through epoch_offset, and later epochs do not depend on the flag.
        rows_yielded = int(state["rows_yielded"]) if "rows_yielded" in state else tokens_yielded // self.seq_len
        if rows_yielded < 0:
            raise ValueError(f"Saved rows_yielded must be >= 0, got {rows_yielded}")

        self._cursor = cursor
        self._epoch = epoch
        self._epoch_offset = epoch_offset
        self.epoch_seed = epoch_seed
        self._tokens_yielded = tokens_yielded
        self._rows_yielded = rows_yielded
        self._pack_buffer = pack_buffer
        self._pack_row = pack_row
        self._pack_key = None
        self._perm_key = None

    def close(self) -> None:
        """Explicitly release underlying mmap handles and read-only buffered arrays (important on Windows)."""
        if getattr(self, "_ring_events", None):
            try:
                self._wait_ring_events()
            except Exception:
                # Interpreter or CUDA shutdown: nothing left to protect.
                self._ring_events = [None] * len(self._ring_events)
        mmaps = getattr(self, "_mmaps", None)
        if mmaps is not None:
            for arr in mmaps:
                mm = getattr(arr, "_mmap", None)
                if mm is not None:
                    try:
                        mm.close()
                    except Exception:
                        pass
            self._mmaps = None
        side_maps = getattr(self, "_sidecar_mmaps", None)
        if side_maps:
            for maps in side_maps.values():
                for arr in maps:
                    mm = getattr(arr, "_mmap", None)
                    if mm is not None:
                        try:
                            mm.close()
                        except Exception:
                            pass
            self._sidecar_mmaps = {}
        self._ring = None
        self._ring_np = None
        self._ring_device = None

    def __enter__(self) -> "PinnedShardLoader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def _val_shard_token_count(val_bin_path: str | Path) -> tuple[Path, int]:
    p = Path(val_bin_path)
    if not p.is_file():
        raise FileNotFoundError(f"Validation shard not found: {p}")
    file_bytes = p.stat().st_size
    if file_bytes == 0 or file_bytes % 2 != 0:
        raise ValueError(
            f"Validation shard {p} must have non-zero even byte length (uint16), got {file_bytes}"
        )
    return p, file_bytes // 2


def _read_val_tokens(p: Path, num_tokens: int) -> torch.Tensor:
    need_bytes = num_tokens * 2
    with p.open("rb") as f:
        raw = f.read(need_bytes)
    if len(raw) != need_bytes:
        raise IOError(f"Short read from {p}: expected {need_bytes} bytes, got {len(raw)}")
    arr16 = np.frombuffer(raw, dtype=np.dtype("<u2"))
    return torch.from_numpy(np.ascontiguousarray(arr16, dtype=np.int64))


def load_val_batches(
    val_bin_path: str | Path,
    seq_len: int,
    batch_size: int,
    max_batches: int = 32,
) -> list[torch.Tensor]:
    """Load up to ``max_batches`` deterministic CPU int64 tensors of shape ``(batch_size, seq_len)``.

    The slice this covers depends on ``batch_size`` and ``seq_len``; prefer ``load_val_tokens`` when
    runs with different shapes must be compared on the same tokens.
    """
    if seq_len < 1 or batch_size < 1 or max_batches < 1:
        raise ValueError(
            f"seq_len, batch_size, and max_batches must all be >= 1 "
            f"(got seq_len={seq_len}, batch_size={batch_size}, max_batches={max_batches})"
        )

    p, total_tokens = _val_shard_token_count(val_bin_path)
    tokens_per_batch = batch_size * seq_len
    available_batches = total_tokens // tokens_per_batch
    if available_batches < 1:
        raise ValueError(
            f"Validation shard {p} has only {total_tokens} tokens, "
            f"fewer than one batch ({batch_size} * {seq_len} = {tokens_per_batch})."
        )

    num_batches = min(max_batches, available_batches)
    tensor = _read_val_tokens(p, num_batches * tokens_per_batch).view(num_batches, batch_size, seq_len)
    return [t.contiguous() for t in tensor.unbind(0)]


def load_val_tokens(
    val_bin_path: str | Path,
    seq_len: int,
    batch_size: int,
    val_tokens: int = DEFAULT_VAL_TOKENS,
) -> list[torch.Tensor]:
    """Load a fixed validation slice defined in tokens as CPU int64 batches of ``(<=batch_size, seq_len)``.

    The slice is the first ``min(val_tokens, tokens in val.bin)`` tokens, rounded down to whole
    sequences. ``batch_size`` only decides how the sequences are grouped (the last batch may be
    smaller), so it never changes which tokens are evaluated; ``seq_len`` changes them only when it does
    not divide the slice (the default 2,097,152 is divisible by every power-of-two length up to 2^21).
    """
    if seq_len < 1 or batch_size < 1 or val_tokens < 1:
        raise ValueError(
            f"seq_len, batch_size, and val_tokens must all be >= 1 "
            f"(got seq_len={seq_len}, batch_size={batch_size}, val_tokens={val_tokens})"
        )
    p, total_tokens = _val_shard_token_count(val_bin_path)
    if val_tokens < seq_len:
        raise ValueError(
            f"Requested val_tokens={val_tokens} is smaller than one sequence of seq_len={seq_len}."
        )
    num_seqs = min(val_tokens, total_tokens) // seq_len
    if num_seqs < 1:
        raise ValueError(
            f"Validation shard {p} has only {total_tokens} tokens, fewer than one sequence of {seq_len}."
        )
    seqs = _read_val_tokens(p, num_seqs * seq_len).view(num_seqs, seq_len)
    return [chunk.contiguous() for chunk in torch.split(seqs, batch_size, dim=0)]


def order_repo_documents_topologically(
    documents: Sequence[dict[str, Any]],
    *,
    repo_order: str = "preserve",
    capacity: int = 8192,
    tokenizer: Any | None = None,
    chunk_target: int = 3900,
    reserve: int | None = None,
    file_sep: str = "<|file_sep|>",
    repo_marker: str = "<|repo_name|>",
    include_repo_header: bool = False,
    passes: int = 2,
    radius: int = 8,
) -> list[dict[str, Any]]:
    """Opt-in topological causal repository packing for document sequences.

    Args:
        documents: Sequence of dicts containing ``path`` and ``text`` (plus optional
            ``repo_name`` / ``repo`` grouping key).
        repo_order: ``"preserve"`` (default, untouched copy), ``"alphabetical"``,
            or ``"topological_idf"`` (uses ``orrery.repo_topopack.order_repo_files``).
        capacity: Maximum context window capacity in tokens.
        file_sep: Boundary marker inserted between packed files (default ``<|file_sep|>``).
        repo_marker: Optional marker prefixed before ``repo_name`` when ``include_repo_header=True``.
    """
    mode = str(repo_order).strip().lower()
    if mode not in ("preserve", "alphabetical", "topological_idf"):
        raise ValueError(
            f"Unsupported repo_order={repo_order!r}; expected 'preserve', 'alphabetical', or 'topological_idf'"
        )
    if mode == "preserve":
        return [dict(doc) for doc in documents]
    if not documents:
        return []

    by_repo: dict[str, list[tuple[str, str]]] = {}
    repo_sequence: list[str] = []
    for doc in documents:
        repo_name = str(doc.get("repo_name") or doc.get("repo") or "repo")
        if repo_name not in by_repo:
            by_repo[repo_name] = []
            repo_sequence.append(repo_name)
        by_repo[repo_name].append((str(doc["path"]), str(doc["text"])))

    if mode == "alphabetical":
        out_docs: list[dict[str, Any]] = []
        for repo_name in repo_sequence:
            for path, text in sorted(by_repo[repo_name], key=lambda item: item[0]):
                out_docs.append({"repo_name": repo_name, "path": path, "text": text, "repo_order": mode})
        return out_docs

    from orrery.repo_topopack import order_repo_files

    packed_docs: list[dict[str, Any]] = []
    for repo_name in repo_sequence:
        windows = order_repo_files(
            by_repo[repo_name],
            repo_name=repo_name,
            tokenizer=tokenizer,
            capacity=capacity,
            chunk_target=chunk_target,
            reserve=reserve,
            passes=passes,
            radius=radius,
        )
        for win_idx, entries in enumerate(windows):
            parts = [f"{file_sep}{rel_path}\n{body}" for rel_path, body in entries]
            prefix = f"{repo_marker}{repo_name}\n" if include_repo_header else ""
            packed_docs.append(
                {
                    "repo_name": repo_name,
                    "window_index": win_idx,
                    "num_files": len(entries),
                    "paths": [rel_path for rel_path, _ in entries],
                    "text": prefix + "".join(parts),
                    "repo_order": mode,
                }
            )
    return packed_docs


def _build_arg_parser() -> argparse.ArgumentParser:
    pkg_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Prepare document-disjoint pretokenized uint16 shards for Orrery.")
    parser.add_argument("--out-dir", type=Path, default=pkg_dir / "data_cache")
    parser.add_argument(
        "--tokenizer-dir",
        type=Path,
        default=pkg_dir / "hf_release" / "_tokenizer_cache",
    )
    parser.add_argument("--dataset", type=str, default="HuggingFaceFW/fineweb-edu")
    parser.add_argument("--config", type=str, default="sample-10BT")
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--text-field", type=str, default="text")
    parser.add_argument(
        "--data-files",
        type=str,
        default=None,
        help="Local parquet source instead of Hub streaming: a directory, a glob, or one file "
        "(sorted by file name). Tokenizer, validation and training are then disjoint sets of whole row groups, "
        "the first two spread over all files. --dataset/--config/--dataset-revision are only recorded.",
    )
    parser.add_argument(
        "--skip-tokenizer-docs",
        type=int,
        default=None,
        help="Leading documents to skip because the tokenizer was trained on them "
        "(default: from tokenizer_build.json in --tokenizer-dir). With --data-files the row groups holding "
        "those rows are excluded, in addition to the row groups the build record lists.",
    )
    parser.add_argument(
        "--val-docs",
        type=int,
        default=None,
        help=f"Validation documents when streaming (default {DEFAULT_VAL_DOCS}); not used with --data-files",
    )
    parser.add_argument(
        "--val-tokens",
        type=int,
        default=None,
        help=f"With --data-files: validation tokens to collect, in whole row groups (default {DEFAULT_VAL_TOKENS:,})",
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        default=None,
        help="With --data-files: seed of the row-group stride that picks the validation row groups "
        f"(default: the tokenizer build's sample seed, else {DEFAULT_SPLIT_SEED})",
    )
    parser.add_argument("--train-tokens", type=int, default=20_000_000)
    parser.add_argument("--batch-encode-size", type=int, default=512)
    parser.add_argument(
        "--shard-tokens",
        type=int,
        default=100_000_000,
        help="Tokens per numbered train shard (train_000.bin, ...). 0 writes the legacy single train.bin.",
    )
    parser.add_argument(
        "--shuffle-seed",
        type=int,
        default=1337,
        help="Seed for the document shuffle inside each train shard. -1 keeps stream order.",
    )
    parser.add_argument(
        "--repo-topopack",
        choices=("preserve", "dependency"),
        default="preserve",
        help="Opt-in topological causal repo packing for train documents ('preserve' keeps stream order bit-identical; "
        "'dependency' orders train repos via orrery.repo_topopack before encoding).",
    )
    parser.add_argument(
        "--repo-topopack-max-tokens",
        type=int,
        default=8192,
        help="Maximum context window capacity in tokens when --repo-topopack dependency is enabled.",
    )
    parser.add_argument(
        "--repo-topopack-window-docs",
        type=int,
        default=32768,
        help="Maximum train documents buffered per topological packing window when --repo-topopack dependency is enabled.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Keep finished shards of an earlier multi-shard prep in --out-dir and append up to --train-tokens.",
    )
    parser.add_argument(
        "--dataset-revision",
        type=str,
        default=None,
        help="Dataset git revision to pin and record (with --data-files: recorded as given, never looked up)",
    )
    parser.add_argument(
        "--finalize-exhausted",
        action="store_true",
        help="Instead of preparing: mark the manifest in --out-dir complete when its prep ended because the source "
        "ran out. Verifies every shard's size and SHA-256 and, with --data-files (the same files), that the train "
        "shards hold every row of every non-excluded row group. Keeps manifest.pre-finalize.json. Idempotent.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    if args.finalize_exhausted:
        allowed = {"out_dir", "data_files", "finalize_exhausted"}
        extra = sorted(
            f"--{dest.replace('_', '-')}"
            for dest, value in vars(args).items()
            if dest not in allowed and value != parser.get_default(dest)
        )
        if extra:
            parser.error(f"--finalize-exhausted does not take other prep options: {', '.join(extra)}")
        finalize_exhausted_prep(args.out_dir, args.data_files)
        return 0
    source = f"local parquet {args.data_files}" if args.data_files else f"{args.dataset}/{args.config}"
    skip_txt = "from tokenizer_build.json" if args.skip_tokenizer_docs is None else str(args.skip_tokenizer_docs)
    val_txt = (
        f"val_tokens={DEFAULT_VAL_TOKENS if args.val_tokens is None else args.val_tokens:,} in whole row groups"
        if args.data_files
        else f"val_docs={DEFAULT_VAL_DOCS if args.val_docs is None else args.val_docs}"
    )
    print(
        f"Preparing shards in {args.out_dir} from {source} "
        f"(skip={skip_txt}, {val_txt}, "
        f"train_tokens={args.train_tokens:,})...",
        flush=True,
    )
    if args.shard_tokens < 0:
        raise ValueError(f"--shard-tokens must be >= 0 (0 writes single train.bin), got {args.shard_tokens}")
    manifest = prepare_shards(
        out_dir=args.out_dir,
        tokenizer_dir=args.tokenizer_dir,
        dataset=args.dataset,
        config=args.config,
        skip_tokenizer_docs=args.skip_tokenizer_docs,
        val_docs=args.val_docs,
        train_tokens=args.train_tokens,
        val_tokens=args.val_tokens,
        split_seed=args.split_seed,
        split=args.split,
        text_field=args.text_field,
        batch_encode_size=args.batch_encode_size,
        shard_tokens=args.shard_tokens if args.shard_tokens > 0 else None,
        shuffle_seed=args.shuffle_seed if args.shuffle_seed >= 0 else None,
        resume=args.resume,
        dataset_revision=args.dataset_revision,
        data_files=args.data_files,
        repo_topopack=args.repo_topopack,
        repo_topopack_max_tokens=args.repo_topopack_max_tokens,
        repo_topopack_window_docs=args.repo_topopack_window_docs,
    )
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
