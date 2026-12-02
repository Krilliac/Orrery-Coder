"""Reproducible pretokenized data pipeline and pinned mmap shard loader for Orrery.

Provides:
  - ``prepare_shards`` (also runnable as a CLI): streams documents from a Hugging Face
    dataset, strictly skips an optional prefix, writes a document-level disjoint ``val.bin``
    and either one ``train.bin`` (legacy, manifest format 1) or numbered
    ``train_000.bin, train_001.bin, ...`` shards (manifest format 2) of uint16 tokens packed
    as ``<bos> ... <eos>`` (matching ``PackedTokenStream``), with a SHA-256 verified
    ``manifest.json``. Multi-shard prep shuffles documents inside each shard with a seed,
    rewrites the manifest after every finished shard, and can resume/append.
  - ``PinnedShardLoader``: mmaps one or more uint16 shards as a single token stream,
    partitions it into disjoint contiguous slices across ``world_size`` workers, stages
    batches into a reusable ring of pinned host int64 buffers for ``non_blocking=True`` H2D
    transfers, supports ``set_shape`` without losing cursor position, refuses to wrap into a
    second epoch unless ``allow_epochs=True`` (each later epoch starts at a seeded random
    offset), and exposes an exact ``state_dict`` / ``load_state_dict``.
  - ``load_val_tokens``: a fixed validation slice defined in tokens (independent of batch
    size and sequence length). ``load_val_batches`` is the older batch-count form.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Sequence

import numpy as np
import torch
from transformers import PreTrainedTokenizerFast


MANIFEST_FORMAT_VERSION = 1  # single train.bin
MANIFEST_FORMAT_VERSION_SHARDED = 2  # train_000.bin, train_001.bin, ...
DEFAULT_VAL_TOKENS = 2_097_152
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


def verify_manifest(
    manifest_or_dir: str | Path,
    tokenizer_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Validate shard existence, sizes, SHA-256 digests, doc disjointness, and optional tokenizer hash."""
    p = Path(manifest_or_dir)
    manifest_path = p / "manifest.json" if p.is_dir() else p
    out_dir = manifest_path.parent
    manifest = load_manifest(manifest_path)

    doc_ranges = manifest.get("doc_ranges", {})
    skip_rng = doc_ranges.get("tokenizer_skip")
    val_rng = doc_ranges.get("val")
    train_rng = doc_ranges.get("train")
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

    prev_end: int | None = None
    for info in train_infos:
        rng = info.get("doc_range")
        if rng is None:
            continue
        if not (isinstance(rng, list) and len(rng) == 2 and rng[0] < rng[1]):
            raise ValueError(f"Invalid doc_range for {info.get('filename')} in {manifest_path}: {rng!r}")
        if rng[0] < train_rng[0] or rng[1] > train_rng[1] or (prev_end is not None and rng[0] != prev_end):
            raise ValueError(
                f"Train shard doc ranges are not contiguous and disjoint in {manifest_path}: "
                f"{info.get('filename')} has {rng}, previous shard ended at {prev_end}, train={train_rng}"
            )
        prev_end = int(rng[1])

    expected_train_total = manifest.get("token_counts", {}).get("train")
    actual_train_total = sum(int(info["num_tokens"]) for info in train_infos)
    if expected_train_total is not None and int(expected_train_total) != actual_train_total:
        raise ValueError(
            f"Train token count mismatch in {manifest_path}: token_counts.train={expected_train_total}, "
            f"sum of shards={actual_train_total}"
        )

    for info in [val_info, *train_infos]:
        shard_path = out_dir / info["filename"]
        if not shard_path.is_file():
            raise FileNotFoundError(f"Shard file missing: {shard_path}")
        actual_bytes = shard_path.stat().st_size
        expected_bytes = int(info["num_bytes"])
        expected_tokens = int(info["num_tokens"])
        if actual_bytes != expected_bytes or expected_bytes != expected_tokens * 2:
            raise ValueError(
                f"Shard byte size mismatch for {shard_path}: "
                f"disk={actual_bytes}, manifest_bytes={expected_bytes}, manifest_tokens={expected_tokens}"
            )
        actual_sha = compute_file_sha256(shard_path)
        if actual_sha != info["sha256"]:
            raise ValueError(
                f"Shard SHA-256 mismatch for {shard_path}: "
                f"expected {info['sha256']}, got {actual_sha}"
            )

    return manifest


def _encode_batch_no_special(tokenizer: PreTrainedTokenizerFast, texts: list[str]) -> list[list[int]]:
    """Batch-encode strings without special tokens, matching ``tokenizer.encode(..., add_special_tokens=False)``."""
    if not texts:
        return []
    fast_backend = getattr(tokenizer, "_tokenizer", None)
    if fast_backend is not None and hasattr(fast_backend, "encode_batch"):
        return [enc.ids for enc in fast_backend.encode_batch(texts, add_special_tokens=False)]
    return [tokenizer.encode(t, add_special_tokens=False) for t in texts]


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
    return arr64.astype(np.uint16, copy=False).tobytes()


def _resolve_dataset_revision(dataset: str, revision: str | None) -> str | None:
    """Return the dataset git revision to pin: the explicit one, else the Hub's current commit, else None."""
    if revision:
        return str(revision)
    try:
        from huggingface_hub import HfApi

        sha = HfApi().dataset_info(dataset).sha
        return str(sha) if sha else None
    except Exception:
        return None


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
            texts.append(text if text else "")
        if not texts:
            return
        encoded = iter(_encode_batch_no_special(tokenizer, [t for t in texts if t]))
        for text in texts:
            ids = next(encoded) if text else None
            yield doc_idx, (ids if ids else None)
            doc_idx += 1


def _fsync_file(f: Any) -> None:
    f.flush()
    os.fsync(f.fileno())


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(json.dumps(payload, indent=2) + "\n")
        _fsync_file(f)
    os.replace(tmp, path)


def _load_resumable_prep(
    out_path: Path,
    expected: dict[str, Any],
    shard_tokens: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
    """Return ``(previous_manifest, finished_train_shards)`` for an appendable earlier prep, or None if absent.

    A shard is finished when it reached ``shard_tokens`` and its file still matches the recorded size and
    SHA-256. A trailing short shard (cut at the earlier token target) is redone so that prep + append yields
    the same shards as a single pass. Raises if the earlier prep used different inputs.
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
    val_path = out_path / val_info["filename"]
    if not val_path.is_file() or compute_file_sha256(val_path) != val_info["sha256"]:
        raise ValueError(f"Cannot resume/append {manifest_path}: {val_path} is missing or does not match its SHA-256.")

    finished: list[dict[str, Any]] = []
    for info in manifest_train_shards(prev):
        shard_path = out_path / info["filename"]
        if int(info["num_tokens"]) < shard_tokens:
            break
        if not shard_path.is_file() or shard_path.stat().st_size != int(info["num_bytes"]):
            break
        if compute_file_sha256(shard_path) != info["sha256"]:
            break
        finished.append(info)
    return prev, finished


def prepare_shards(
    out_dir: str | Path,
    tokenizer_dir: str | Path,
    dataset: str = "HuggingFaceFW/fineweb-edu",
    config: str = "sample-10BT",
    skip_tokenizer_docs: int = 12000,
    val_docs: int = 1500,
    train_tokens: int = 20_000_000,
    *,
    split: str = "train",
    text_field: str = "text",
    dataset_iter: Iterable[dict[str, Any]] | None = None,
    batch_encode_size: int = 512,
    shard_tokens: int | None = None,
    shuffle_seed: int | None = None,
    resume: bool = False,
    dataset_revision: str | None = None,
) -> dict[str, Any]:
    """Stream, tokenize, pack, and persist document-disjoint ``val.bin`` and train shards.

    Document layout (raw 0-based stream indices):
      - ``[0, skip_tokenizer_docs)``: skipped (ZERO overlap with val/train).
      - ``[skip_tokenizer_docs, skip_tokenizer_docs + val_docs)``: strictly ``val.bin``.
      - ``[skip_tokenizer_docs + val_docs, train_end_doc)``: train data until ``train_tokens``
        tokens are reached (finishing the boundary document cleanly with ``<eos>``).

    Each non-empty document is packed identically to ``PackedTokenStream``:
    ``[bos_token_id] + tokenizer.encode(text, add_special_tokens=False) + [eos_token_id]``.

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
    if skip_tokenizer_docs < 0:
        raise ValueError(f"skip_tokenizer_docs must be >= 0, got {skip_tokenizer_docs}")
    if val_docs < 1:
        raise ValueError(f"val_docs must be >= 1, got {val_docs}")
    if train_tokens < 1:
        raise ValueError(f"train_tokens must be >= 1, got {train_tokens}")
    if batch_encode_size < 1:
        raise ValueError(f"batch_encode_size must be >= 1, got {batch_encode_size}")
    if shard_tokens is not None and shard_tokens < 1:
        raise ValueError(f"shard_tokens must be >= 1 when given, got {shard_tokens}")
    sharded = shard_tokens is not None
    if resume and not sharded:
        raise ValueError("resume=True requires multi-shard output (shard_tokens).")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    tok_path = Path(tokenizer_dir)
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

    if dataset_iter is None:
        from datasets import load_dataset

        dataset_revision = _resolve_dataset_revision(dataset, dataset_revision)
        stream = load_dataset(dataset, config, split=split, streaming=True, revision=dataset_revision)
        ds_it = iter(stream)
    else:
        ds_it = iter(dataset_iter)

    t0 = time.perf_counter()

    val_start_doc = skip_tokenizer_docs
    val_end_doc = val_start_doc + val_docs
    train_start_doc = val_end_doc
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
            },
            shard_tokens=int(shard_tokens),
        )
        if resumable is not None:
            prev_manifest, kept_shards = resumable
            prev_ranges = prev_manifest.get("doc_ranges", {})
            if prev_ranges.get("tokenizer_skip") != [0, skip_tokenizer_docs] or prev_ranges.get("val") != [
                val_start_doc,
                val_end_doc,
            ]:
                raise ValueError(
                    f"Cannot resume/append {out_path / 'manifest.json'}: skip/val document ranges differ "
                    f"(saved {prev_ranges}, requested skip={skip_tokenizer_docs}, val_docs={val_docs})."
                )

    # Phase 1: strictly skip the prefix [0, skip_tokenizer_docs), plus val and finished train docs on resume.
    resume_doc = int(kept_shards[-1]["doc_range"][1]) if kept_shards else train_start_doc
    skip_until = resume_doc if prev_manifest is not None else skip_tokenizer_docs
    doc_idx = 0
    while doc_idx < skip_until:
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
            "tokenizer_dir": str(tok_path.resolve()),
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
                "val_raw_docs": val_docs,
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
        return manifest

    try:
        if prev_manifest is not None:
            # Resume: val.bin was verified against the earlier manifest and is kept untouched.
            prev_val = prev_manifest["shards"]["val"]
            val_tokens_written = int(prev_val["num_tokens"])
            val_sha256 = str(prev_val["sha256"])
            val_nonempty_docs = int(prev_manifest.get("doc_counts", {}).get("val_nonempty_docs", 0))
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
                        if text:
                            batch_texts.append(text)

                    if not batch_texts:
                        continue

                    encoded_batch = _encode_batch_no_special(tokenizer, batch_texts)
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

        # Phase 3: pack train docs [train_start_doc, ...) until train_tokens reached
        train_records: list[dict[str, Any]] = list(kept_shards)
        total_written = sum(int(r["num_tokens"]) for r in train_records)

        def _adaptive_batch() -> int:
            # Narrow batch size near target so we avoid over-fetching/encoding unused tail docs.
            remaining = train_tokens - total_written
            return min(batch_encode_size, max(8, (remaining // 500) + 8))

        docs = _iter_encoded_docs(ds_it, resume_doc, tokenizer, text_field, _adaptive_batch)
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
    except Exception:
        for tmp in tmp_paths:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
        raise


class EpochWrapError(RuntimeError):
    """Raised when a loader reaches the end of its data and ``allow_epochs`` is False."""


class PinnedShardLoader:
    """Memory-mapped uint16 shard loader with disjoint worker partitioning, pinned ring H2D, and exact resume.

    ``bin_path`` is one shard file or an ordered sequence of shard files that are read as a single
    concatenated token stream. The worker slice ``[shard_start, shard_end)`` is taken from that stream.

    Epochs: epoch 0 reads the worker slice from its head. At the end of the slice the loader raises
    ``EpochWrapError`` unless ``allow_epochs=True``; with it, every later epoch reads the whole slice
    once as a ring starting at a random offset seeded by ``(epoch_seed, worker_rank, epoch)``, so window
    boundaries differ between epochs, and the start of each epoch is logged.

    Ownership/threading: owns its mmaps and host staging ring; use from one thread only; ``close()``
    releases the mmaps (needed on Windows before the files can be replaced). Hot path (``next_batch``):
    no allocation on CUDA (ring buffers are reused), one or two mmap-to-host copies per call.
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
    ) -> None:
        if seq_len < 1:
            raise ValueError(f"seq_len must be >= 1, got {seq_len}")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if world_size < 1:
            raise ValueError(f"world_size must be >= 1, got {world_size}")
        if not (0 <= worker_rank < world_size):
            raise ValueError(
                f"worker_rank must satisfy 0 <= worker_rank < world_size, "
                f"got worker_rank={worker_rank}, world_size={world_size}"
            )
        if ring_size < 1:
            raise ValueError(f"ring_size must be >= 1, got {ring_size}")

        raw_paths = [bin_path] if isinstance(bin_path, (str, os.PathLike)) else list(bin_path)
        if not raw_paths:
            raise ValueError("PinnedShardLoader needs at least one shard file.")
        self.bin_paths: list[Path] = [Path(p).resolve() for p in raw_paths]
        self.bin_path = self.bin_paths[0]
        if known_sha256 is not None and len(known_sha256) != len(self.bin_paths):
            raise ValueError(
                f"known_sha256 has {len(known_sha256)} entries for {len(self.bin_paths)} shard files."
            )

        self._mmaps: list[np.memmap] | None = []
        self._sizes: list[int] = []
        self._ring: list[torch.Tensor] | None = None
        self._ring_np: list[np.ndarray] | None = None
        for path in self.bin_paths:
            if not path.is_file():
                self.close()
                raise FileNotFoundError(f"Shard file not found: {path}")
            file_bytes = path.stat().st_size
            if file_bytes == 0 or file_bytes % 2 != 0:
                self.close()
                raise ValueError(
                    f"Shard {path} must have non-zero even byte length (uint16), got {file_bytes}"
                )
            mm = np.memmap(path, dtype=np.uint16, mode="r")
            self._mmaps.append(mm)
            self._sizes.append(int(mm.shape[0]))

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

        # Contiguous balanced disjoint partitioning across [0, total_tokens)
        base = self.total_tokens // world_size
        rem = self.total_tokens % world_size
        self.shard_start = worker_rank * base + min(worker_rank, rem)
        self.shard_end = self.shard_start + base + (1 if worker_rank < rem else 0)
        self.shard_len = self.shard_end - self.shard_start

        if batch_size * seq_len > self.shard_len:
            self.close()
            raise ValueError(
                f"Worker rank {worker_rank}/{world_size} shard has {self.shard_len} tokens, "
                f"which is smaller than one batch ({batch_size} * {seq_len} = {batch_size * seq_len})."
            )

        self.seq_len = int(seq_len)
        self.batch_size = int(batch_size)
        self.worker_rank = int(worker_rank)
        self.world_size = int(world_size)
        self.ring_size = int(ring_size)
        self.pin_memory = bool(pin_memory)
        self.allow_epochs = bool(allow_epochs)
        self.epoch_seed = int(epoch_seed)

        # ``_cursor`` counts tokens consumed in the current epoch; the read position is
        # ``(_epoch_offset + _cursor) % shard_len`` inside the worker slice.
        self._cursor: int = 0
        self._epoch: int = 0
        self._epoch_offset: int = 0
        self._tokens_yielded: int = 0

        # Reusable host int64 staging ring (lazily allocated per target device type & shape)
        self._ring_pinned: bool = False
        self._ring_idx: int = 0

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

    def _ensure_ring(self, use_pinned: bool) -> None:
        if self._ring is not None and self._ring_pinned == use_pinned:
            return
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
        if int(batch_size) != self.batch_size or int(seq_len) != self.seq_len:
            self.batch_size = int(batch_size)
            self.seq_len = int(seq_len)
            self._ring = None
            self._ring_np = None
            self._ring_idx = 0

    def _offset_for_epoch(self, epoch: int) -> int:
        if epoch == 0:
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
        print(
            f"[data] rank {self.worker_rank}/{self.world_size}: epoch {self._epoch} starts at token offset "
            f"{self._epoch_offset:,} of {self.shard_len:,} (epoch_seed={self.epoch_seed})",
            flush=True,
        )

    def _read_linear(self, start: int, n: int, out: np.ndarray) -> None:
        """Copy ``n`` tokens starting ``start`` tokens into the worker slice (no wrap) into ``out``."""
        assert self._mmaps is not None
        pos = self.shard_start + start
        # Index of the shard file holding ``pos``.
        idx = 0
        while self._bounds[idx + 1] <= pos:
            idx += 1
        done = 0
        while done < n:
            local = pos - self._bounds[idx]
            take = min(n - done, self._sizes[idx] - local)
            out[done : done + take] = self._mmaps[idx][local : local + take]
            done += take
            pos += take
            idx += 1

    def _read_ring(self, consumed: int, n: int, out: np.ndarray) -> None:
        """Copy ``n`` tokens of the current epoch, starting after ``consumed`` tokens, into ``out``."""
        start = (self._epoch_offset + consumed) % self.shard_len
        first = min(n, self.shard_len - start)
        self._read_linear(start, first, out[:first])
        if first < n:
            self._read_linear(0, n - first, out[first:])

    def next_batch(self, device: torch.device | str) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(x, y)`` of shape ``(batch_size, seq_len)`` where ``y`` aliases ``x`` (no clone).

        Uses reusable pinned host int64 buffers and ``non_blocking=True`` DMA on CUDA.
        On CPU, returns a detached copy from the staging buffer so callers holding multiple
        batches never see ring-buffer aliasing, while ``y`` still aliases ``x`` directly.

        Raises ``EpochWrapError`` (cursor and epoch unchanged) when the batch would run past the end
        of the data and ``allow_epochs`` is False.
        """
        if self._mmaps is None:
            raise RuntimeError("PinnedShardLoader has been closed.")

        need = self.batch_size * self.seq_len
        remaining = self.shard_len - self._cursor
        if need > remaining and not self.allow_epochs:
            raise self._wrap_error()

        dev = torch.device(device)
        use_pinned = bool(self.pin_memory and dev.type == "cuda" and torch.cuda.is_available())
        self._ensure_ring(use_pinned)
        assert self._ring is not None and self._ring_np is not None

        slot = self._ring_idx
        self._ring_idx = (slot + 1) % self.ring_size
        host_buf = self._ring[slot]
        host_np = self._ring_np[slot]

        if need <= remaining:
            self._read_ring(self._cursor, need, host_np)
            self._cursor += need
        else:
            # Finish this epoch, then continue the same batch from the next epoch's offset.
            if remaining > 0:
                self._read_ring(self._cursor, remaining, host_np[:remaining])
            self._begin_next_epoch()
            rest = need - remaining
            self._read_ring(0, rest, host_np[remaining:])
            self._cursor = rest

        self._tokens_yielded += need

        if dev.type == "cpu":
            x = host_buf.clone()
        else:
            x = host_buf.to(dev, non_blocking=use_pinned)
        return x, x

    def state_dict(self) -> dict[str, Any]:
        """Return exact serializable cursor/epoch/worker/shard-integrity state."""
        return {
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

        cursor = int(state["cursor"])
        epoch = int(state["epoch"])
        epoch_offset = int(state.get("epoch_offset", 0))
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

        self._cursor = cursor
        self._epoch = epoch
        self._epoch_offset = epoch_offset
        if "epoch_seed" in state:
            self.epoch_seed = int(state["epoch_seed"])
        self._tokens_yielded = int(state.get("tokens_yielded", 0))

    def close(self) -> None:
        """Explicitly release underlying mmap handles (important on Windows)."""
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
        self._ring = None
        self._ring_np = None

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
    arr16 = np.frombuffer(raw, dtype=np.uint16)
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
    num_seqs = min(val_tokens, total_tokens) // seq_len
    if num_seqs < 1:
        raise ValueError(
            f"Validation shard {p} has only {total_tokens} tokens, fewer than one sequence of {seq_len}."
        )
    seqs = _read_val_tokens(p, num_seqs * seq_len).view(num_seqs, seq_len)
    return [chunk.contiguous() for chunk in torch.split(seqs, batch_size, dim=0)]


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
    parser.add_argument("--skip-tokenizer-docs", type=int, default=12000)
    parser.add_argument("--val-docs", type=int, default=1500)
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
        "--resume",
        action="store_true",
        help="Keep finished shards of an earlier multi-shard prep in --out-dir and append up to --train-tokens.",
    )
    parser.add_argument("--dataset-revision", type=str, default=None, help="Dataset git revision to pin and record")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    print(
        f"Preparing shards in {args.out_dir} from {args.dataset}/{args.config} "
        f"(skip={args.skip_tokenizer_docs}, val_docs={args.val_docs}, "
        f"train_tokens={args.train_tokens:,})...",
        flush=True,
    )
    manifest = prepare_shards(
        out_dir=args.out_dir,
        tokenizer_dir=args.tokenizer_dir,
        dataset=args.dataset,
        config=args.config,
        skip_tokenizer_docs=args.skip_tokenizer_docs,
        val_docs=args.val_docs,
        train_tokens=args.train_tokens,
        split=args.split,
        text_field=args.text_field,
        batch_encode_size=args.batch_encode_size,
        shard_tokens=args.shard_tokens if args.shard_tokens > 0 else None,
        shuffle_seed=args.shuffle_seed if args.shuffle_seed >= 0 else None,
        resume=args.resume,
        dataset_revision=args.dataset_revision,
    )
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
