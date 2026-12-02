"""Reproducible pretokenized data pipeline and pinned mmap shard loader for Orrery.

Provides:
  - ``prepare_shards`` (also runnable as a CLI): streams documents from a Hugging Face
    dataset, strictly skips the prefix used for tokenizer training, writes document-level
    disjoint ``val.bin`` and ``train.bin`` uint16 shards packed with ``<bos> ... <eos>``
    (matching ``PackedTokenStream``), and writes a SHA-256 verified ``manifest.json``.
  - ``PinnedShardLoader``: mmaps a uint16 shard, partitions it into disjoint contiguous
    slices across ``world_size`` workers, stages batches into a reusable ring of pinned
    host int64 buffers for ``non_blocking=True`` H2D transfers, supports ``set_shape``
    without losing cursor position, and exposes bitwise-exact ``state_dict`` /
    ``load_state_dict``.
  - ``load_val_batches``: deterministically loads fixed CPU validation batches from
    ``val.bin``.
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
from typing import Any, Iterable

import numpy as np
import torch
from transformers import PreTrainedTokenizerFast


MANIFEST_FORMAT_VERSION = 1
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
    for split_name in ("val", "train"):
        info = shards.get(split_name)
        if not isinstance(info, dict):
            raise ValueError(f"Missing shard metadata for '{split_name}' in {manifest_path}")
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
) -> dict[str, Any]:
    """Stream, tokenize, pack, and persist document-disjoint ``val.bin`` and ``train.bin`` shards.

    Document layout (raw 0-based stream indices):
      - ``[0, skip_tokenizer_docs)``: skipped (reserved for tokenizer training; ZERO overlap).
      - ``[skip_tokenizer_docs, skip_tokenizer_docs + val_docs)``: strictly ``val.bin``.
      - ``[skip_tokenizer_docs + val_docs, train_end_doc)``: ``train.bin`` until ``train_tokens``
        tokens are reached (finishing the boundary document cleanly with ``<eos>``).

    Each non-empty document is packed identically to ``PackedTokenStream``:
    ``[bos_token_id] + tokenizer.encode(text, add_special_tokens=False) + [eos_token_id]``.
    """
    if skip_tokenizer_docs < 0:
        raise ValueError(f"skip_tokenizer_docs must be >= 0, got {skip_tokenizer_docs}")
    if val_docs < 1:
        raise ValueError(f"val_docs must be >= 1, got {val_docs}")
    if train_tokens < 1:
        raise ValueError(f"train_tokens must be >= 1, got {train_tokens}")
    if batch_encode_size < 1:
        raise ValueError(f"batch_encode_size must be >= 1, got {batch_encode_size}")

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

        stream = load_dataset(dataset, config, split=split, streaming=True)
        ds_it = iter(stream)
    else:
        ds_it = iter(dataset_iter)

    t0 = time.perf_counter()

    # Phase 1: strictly skip tokenizer training docs [0, skip_tokenizer_docs)
    doc_idx = 0
    while doc_idx < skip_tokenizer_docs:
        try:
            next(ds_it)
        except StopIteration as exc:
            raise ValueError(
                f"Dataset exhausted at doc {doc_idx} while skipping {skip_tokenizer_docs} tokenizer docs."
            ) from exc
        doc_idx += 1

    val_start_doc = doc_idx
    val_end_doc = val_start_doc + val_docs
    train_start_doc = val_end_doc

    val_tmp = out_path / "val.bin.tmp"
    train_tmp = out_path / "train.bin.tmp"
    manifest_tmp = out_path / "manifest.json.tmp"

    val_tokens_written = 0
    val_nonempty_docs = 0
    val_hasher = hashlib.sha256()

    train_tokens_written = 0
    train_raw_docs = 0
    train_nonempty_docs = 0
    train_end_doc = train_start_doc
    train_hasher = hashlib.sha256()

    try:
        # Phase 2: strictly pack val docs [skip_tokenizer_docs, skip_tokenizer_docs + val_docs)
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

        if val_tokens_written == 0:
            raise ValueError(
                f"Validation split produced 0 tokens across docs [{val_start_doc}, {val_end_doc})."
            )

        # Phase 3: pack train docs [train_start_doc, ...) until train_tokens reached
        with train_tmp.open("wb") as train_f:
            while train_tokens_written < train_tokens:
                remaining = train_tokens - train_tokens_written
                # Narrow batch size near target so we avoid over-fetching/encoding unused tail docs.
                adaptive_batch = min(batch_encode_size, max(8, (remaining // 500) + 8))
                raw_rows: list[tuple[int, str]] = []
                nonempty_positions: list[int] = []
                nonempty_texts: list[str] = []

                for _ in range(adaptive_batch):
                    try:
                        row = next(ds_it)
                    except StopIteration:
                        break
                    cur_idx = doc_idx
                    doc_idx += 1
                    text = row.get(text_field, "") if isinstance(row, dict) else ""
                    if text:
                        nonempty_positions.append(len(raw_rows))
                        nonempty_texts.append(text)
                    raw_rows.append((cur_idx, text))

                if not raw_rows:
                    break

                encoded_nonempty = _encode_batch_no_special(tokenizer, nonempty_texts)
                encoded_by_pos: dict[int, list[int]] = {
                    pos: ids for pos, ids in zip(nonempty_positions, encoded_nonempty)
                }

                chunk_ids = []
                for pos, (cur_idx, _text) in enumerate(raw_rows):
                    train_raw_docs += 1
                    train_end_doc = cur_idx + 1
                    ids = encoded_by_pos.get(pos)
                    if ids:
                        train_nonempty_docs += 1
                        chunk_ids.append(bos_id)
                        chunk_ids.extend(ids)
                        chunk_ids.append(eos_id)
                        train_tokens_written += len(ids) + 2
                        if train_tokens_written >= train_tokens:
                            break

                if chunk_ids:
                    raw = _pack_to_uint16_bytes(chunk_ids)
                    train_f.write(raw)
                    train_hasher.update(raw)

        if train_tokens_written < train_tokens:
            raise ValueError(
                f"Dataset exhausted after {train_tokens_written:,} train tokens "
                f"(requested {train_tokens:,})."
            )

        val_final = out_path / "val.bin"
        train_final = out_path / "train.bin"
        os.replace(val_tmp, val_final)
        os.replace(train_tmp, train_final)

        elapsed_s = round(time.perf_counter() - t0, 2)
        manifest: dict[str, Any] = {
            "format_version": MANIFEST_FORMAT_VERSION,
            "dtype": "uint16",
            "dataset": dataset,
            "config": config,
            "split": split,
            "text_field": text_field,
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
                "train": [train_start_doc, train_end_doc],
            },
            "doc_counts": {
                "tokenizer_skip": skip_tokenizer_docs,
                "val_raw_docs": val_docs,
                "val_nonempty_docs": val_nonempty_docs,
                "train_raw_docs": train_raw_docs,
                "train_nonempty_docs": train_nonempty_docs,
            },
            "token_counts": {
                "val": val_tokens_written,
                "train": train_tokens_written,
            },
            "target_train_tokens": train_tokens,
            "shards": {
                "val": {
                    "filename": "val.bin",
                    "num_tokens": val_tokens_written,
                    "num_bytes": val_tokens_written * 2,
                    "sha256": val_hasher.hexdigest(),
                },
                "train": {
                    "filename": "train.bin",
                    "num_tokens": train_tokens_written,
                    "num_bytes": train_tokens_written * 2,
                    "sha256": train_hasher.hexdigest(),
                },
            },
            "elapsed_seconds": elapsed_s,
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }

        manifest_tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        os.replace(manifest_tmp, out_path / "manifest.json")
        return manifest
    except Exception:
        for tmp in (val_tmp, train_tmp, manifest_tmp):
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
        raise


class PinnedShardLoader:
    """Memory-mapped uint16 shard loader with disjoint worker partitioning, pinned ring H2D, and exact resume."""

    def __init__(
        self,
        bin_path: str | Path,
        seq_len: int,
        batch_size: int,
        worker_rank: int = 0,
        world_size: int = 1,
        ring_size: int = 3,
        pin_memory: bool = True,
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

        self.bin_path = Path(bin_path).resolve()
        if not self.bin_path.is_file():
            raise FileNotFoundError(f"Shard file not found: {self.bin_path}")
        file_bytes = self.bin_path.stat().st_size
        if file_bytes == 0 or file_bytes % 2 != 0:
            raise ValueError(
                f"Shard {self.bin_path} must have non-zero even byte length (uint16), got {file_bytes}"
            )

        self.shard_sha256 = compute_file_sha256(self.bin_path)
        self._mmap: np.memmap | None = np.memmap(self.bin_path, dtype=np.uint16, mode="r")
        self.total_tokens = int(self._mmap.shape[0])

        # Contiguous balanced disjoint partitioning across [0, total_tokens)
        base = self.total_tokens // world_size
        rem = self.total_tokens % world_size
        self.shard_start = worker_rank * base + min(worker_rank, rem)
        self.shard_end = self.shard_start + base + (1 if worker_rank < rem else 0)
        self._slice: np.ndarray | None = self._mmap[self.shard_start : self.shard_end]
        self.shard_len = int(self._slice.shape[0])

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

        self._cursor: int = 0
        self._epoch: int = 0
        self._tokens_yielded: int = 0

        # Reusable host int64 staging ring (lazily allocated per target device type & shape)
        self._ring: list[torch.Tensor] | None = None
        self._ring_np: list[np.ndarray] | None = None
        self._ring_pinned: bool = False
        self._ring_idx: int = 0

    @property
    def cursor(self) -> int:
        return self._cursor

    @property
    def epoch(self) -> int:
        return self._epoch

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

    def next_batch(self, device: torch.device | str) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(x, y)`` of shape ``(batch_size, seq_len)`` where ``y`` aliases ``x`` (no clone).

        Uses reusable pinned host int64 buffers and ``non_blocking=True`` DMA on CUDA.
        On CPU, returns a detached copy from the staging buffer so callers holding multiple
        batches never see ring-buffer aliasing, while ``y`` still aliases ``x`` directly.
        """
        if self._slice is None:
            raise RuntimeError("PinnedShardLoader has been closed.")

        dev = torch.device(device)
        use_pinned = bool(self.pin_memory and dev.type == "cuda" and torch.cuda.is_available())
        self._ensure_ring(use_pinned)
        assert self._ring is not None and self._ring_np is not None

        slot = self._ring_idx
        self._ring_idx = (slot + 1) % self.ring_size
        host_buf = self._ring[slot]
        host_np = self._ring_np[slot]

        need = self.batch_size * self.seq_len
        end = self._cursor + need
        if end <= self.shard_len:
            host_np[:] = self._slice[self._cursor : end]
            if end == self.shard_len:
                self._cursor = 0
                self._epoch += 1
            else:
                self._cursor = end
        else:
            first = self.shard_len - self._cursor
            rem = need - first
            host_np[:first] = self._slice[self._cursor : self.shard_len]
            host_np[first:] = self._slice[0:rem]
            self._cursor = rem
            self._epoch += 1

        self._tokens_yielded += need

        if dev.type == "cpu":
            x = host_buf.clone()
        else:
            x = host_buf.to(dev, non_blocking=use_pinned)
        return x, x

    def state_dict(self) -> dict[str, Any]:
        """Return exact serializable cursor/epoch/worker/shard-integrity state."""
        return {
            "format_version": 1,
            "cursor": self._cursor,
            "epoch": self._epoch,
            "worker_rank": self.worker_rank,
            "world_size": self.world_size,
            "shard_sha256": self.shard_sha256,
            "shard_start": self.shard_start,
            "shard_end": self.shard_end,
            "shard_len": self.shard_len,
            "batch_size": self.batch_size,
            "seq_len": self.seq_len,
            "tokens_yielded": self._tokens_yielded,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore exact cursor/epoch after verifying shard SHA-256 and worker geometry."""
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
        if not (0 <= cursor < self.shard_len):
            raise ValueError(
                f"Saved cursor {cursor} out of bounds for worker shard_len={self.shard_len}"
            )
        if epoch < 0:
            raise ValueError(f"Saved epoch must be >= 0, got {epoch}")

        self._cursor = cursor
        self._epoch = epoch
        self._tokens_yielded = int(state.get("tokens_yielded", 0))

    def close(self) -> None:
        """Explicitly release underlying mmap handle (important on Windows)."""
        self._slice = None
        if self._mmap is not None:
            mm = getattr(self._mmap, "_mmap", None)
            if mm is not None:
                try:
                    mm.close()
                except Exception:
                    pass
            self._mmap = None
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


def load_val_batches(
    val_bin_path: str | Path,
    seq_len: int,
    batch_size: int,
    max_batches: int = 32,
) -> list[torch.Tensor]:
    """Load up to ``max_batches`` deterministic CPU int64 tensors of shape ``(batch_size, seq_len)``."""
    if seq_len < 1 or batch_size < 1 or max_batches < 1:
        raise ValueError(
            f"seq_len, batch_size, and max_batches must all be >= 1 "
            f"(got seq_len={seq_len}, batch_size={batch_size}, max_batches={max_batches})"
        )

    p = Path(val_bin_path)
    if not p.is_file():
        raise FileNotFoundError(f"Validation shard not found: {p}")
    file_bytes = p.stat().st_size
    if file_bytes == 0 or file_bytes % 2 != 0:
        raise ValueError(
            f"Validation shard {p} must have non-zero even byte length (uint16), got {file_bytes}"
        )

    total_tokens = file_bytes // 2
    tokens_per_batch = batch_size * seq_len
    available_batches = total_tokens // tokens_per_batch
    if available_batches < 1:
        raise ValueError(
            f"Validation shard {p} has only {total_tokens} tokens, "
            f"fewer than one batch ({batch_size} * {seq_len} = {tokens_per_batch})."
        )

    num_batches = min(max_batches, available_batches)
    need_bytes = num_batches * tokens_per_batch * 2
    with p.open("rb") as f:
        raw = f.read(need_bytes)
    if len(raw) != need_bytes:
        raise IOError(f"Short read from {p}: expected {need_bytes} bytes, got {len(raw)}")

    arr16 = np.frombuffer(raw, dtype=np.uint16)
    arr64 = np.ascontiguousarray(arr16, dtype=np.int64)
    tensor = torch.from_numpy(arr64).view(num_batches, batch_size, seq_len)
    return [t.contiguous() for t in tensor.unbind(0)]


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
    )
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
