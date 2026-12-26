"""Zero-`mmap` streaming builder and disjointness guard for CPLM novel lexical memory.

Constructs document-isolated 1-gram and 2-gram top-K successor tables from bounded
streaming reads (`open(..., "rb")`, never `mmap`) of uint16 `.bin` token shards,
verifies strict disjointness against validation and training slices (failing closed
on any overlap, identical content, missing path, or invalid range), populates
``CPLMPointerHead`` via ``build_and_set_lexical_memory``, and writes an atomic
JSON provenance receipt.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import torch

_DEFAULT_CHUNK_BYTES = 4 * 1024 * 1024  # 2,097,152 uint16 tokens per read
_MAX_CHUNK_BYTES = 64 * 1024 * 1024
_MAX_MANIFEST_BYTES = 4 * 1024 * 1024
_LEX_BUFFER_KEYS = (
    "cplm_head.lex_uni_keys",
    "cplm_head.lex_uni_ids",
    "cplm_head.lex_uni_cnts",
    "cplm_head.lex_bi_keys",
    "cplm_head.lex_bi_ids",
    "cplm_head.lex_bi_cnts",
)


def _root_prefix(root_base: str) -> str:
    return root_base if root_base.endswith(os.sep) else root_base + os.sep


def _safe_child_file(root_dir: Path, raw_name: str, *, label: str) -> Path:
    if (
        not isinstance(raw_name, str)
        or not raw_name
        or "\x00" in raw_name
        or "/" in raw_name
        or "\\" in raw_name
        or ":" in raw_name
        or raw_name in (".", "..")
    ):
        raise ValueError(f"Unsafe {label} filename: {raw_name!r}")
    root_base = os.path.realpath(str(root_dir))
    prefix = _root_prefix(root_base)
    resolved_str = os.path.realpath(os.path.join(root_base, raw_name))
    if not resolved_str.startswith(prefix) or os.path.dirname(resolved_str) != root_base:
        raise ValueError(f"{label} {raw_name!r} resolves outside directory {root_base}")
    if not os.path.isfile(resolved_str):
        raise FileNotFoundError(f"{label} {raw_name!r} does not exist in {root_base}")
    return Path(resolved_str)


def resolve_lexical_shards(data_dir: Path) -> tuple[list[Path], list[Path]]:
    """Resolve uint16 `.bin` train lexical shards (and any sibling val shards) inside ``data_dir``.

    Supports both Orrery's `manifest.json` schema (`shards["train_shards"]` / `shards["train"]` +
    `shards["val"]`) and plain directories containing `*.bin` files. Strict realpath containment.
    """
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"CPLM lexical data directory does not exist: {root}")
    root_base = os.path.realpath(str(root))
    prefix = _root_prefix(root_base)

    manifest_candidate = os.path.join(root_base, "manifest.json")
    manifest_real = os.path.realpath(manifest_candidate)
    if os.path.lexists(manifest_candidate):
        if not manifest_real.startswith(prefix) or os.path.dirname(manifest_real) != root_base:
            raise ValueError(f"Manifest path resolves outside directory {root_base}: {manifest_candidate}")
        if not os.path.isfile(manifest_real):
            raise ValueError(f"Manifest path is not a regular file: {manifest_real}")
        man_size = int(os.path.getsize(manifest_real))
        if man_size > _MAX_MANIFEST_BYTES:
            raise ValueError(
                f"Manifest exceeds maximum allowed size ({man_size} > {_MAX_MANIFEST_BYTES}): {manifest_real}"
            )
        raw_manifest = json.loads(Path(manifest_real).read_text(encoding="utf-8"))
        if not isinstance(raw_manifest, dict):
            raise ValueError(f"Invalid manifest root in {manifest_real}: expected dict")
        shards_obj = raw_manifest.get("shards")
        if not isinstance(shards_obj, dict):
            raise ValueError(f"Invalid manifest shards mapping in {manifest_real}: expected dict")
        from orrery.data_pipeline import manifest_train_shards

        train_entries = manifest_train_shards(raw_manifest)
        train_shards: list[Path] = []
        for entry in train_entries:
            if not isinstance(entry, dict):
                raise ValueError(f"Manifest train shard entry must be a dict: {entry!r}")
            fname = entry.get("filename")
            if not isinstance(fname, str):
                raise ValueError(f"Manifest train shard entry missing string filename: {entry!r}")
            train_shards.append(_safe_child_file(root, fname, label="lexical manifest train shard"))
        if not train_shards:
            raise ValueError(f"Manifest in {root} contains no train shards for CPLM lexical memory")
        val_shards: list[Path] = []
        val_entry = shards_obj.get("val")
        if isinstance(val_entry, dict) and isinstance(val_entry.get("filename"), str):
            val_shards.append(_safe_child_file(root, val_entry["filename"], label="lexical manifest val shard"))
        return train_shards, val_shards

    bin_files: list[Path] = []
    for name in sorted(os.listdir(root_base)):
        if not name.lower().endswith(".bin"):
            continue
        candidate = os.path.join(root_base, name)
        resolved_str = os.path.realpath(candidate)
        if not resolved_str.startswith(prefix) or os.path.dirname(resolved_str) != root_base:
            raise ValueError(f"Lexical shard {name!r} resolves outside directory {root_base}")
        if os.path.isfile(resolved_str):
            bin_files.append(Path(resolved_str))
    if not bin_files:
        raise ValueError(f"No uint16 .bin shards found in CPLM lexical data directory: {root}")
    return bin_files, []


def _streaming_file_sha256(path: Path, *, chunk_bytes: int = _DEFAULT_CHUNK_BYTES) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _intervals_overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    return a_start < b_end and b_start < a_end


def _write_receipt_atomic(path: Path, payload: dict[str, Any]) -> None:
    from orrery.checkpointing import _write_json_atomic

    path.parent.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(path, payload)


def build_cplm_lexical_memory_from_dir(
    head: Any,
    *,
    lexical_data_dir: Path,
    max_tokens: int = 6_000_000,
    min_count: int = 2,
    skip_tokens: int = 0,
    bos_token_id: int | None = None,
    train_shard_paths: Sequence[Path] = (),
    val_shard_paths: Sequence[Path] = (),
    train_slice_ranges: Sequence[tuple[Path, int, int]] = (),
    train_source_paths: Sequence[Path] = (),
    val_source_paths: Sequence[Path] = (),
    chunk_bytes: int = _DEFAULT_CHUNK_BYTES,
    receipt_path: Path | None = None,
) -> dict[str, Any]:
    """Stream uint16 `.bin` shards into ``head.build_and_set_lexical_memory`` with disjointness proofs."""
    if not bool(getattr(head, "use_novel_lexical_mem", False)):
        raise ValueError("CPLM lexical builder requires config.cplm_use_novel_lexical_mem=True")
    if isinstance(max_tokens, bool) or int(max_tokens) < 1:
        raise ValueError(f"cplm_lexical_max_tokens must be >= 1, got {max_tokens!r}")
    if isinstance(min_count, bool) or int(min_count) < 1:
        raise ValueError(f"cplm_lexical_min_count must be >= 1, got {min_count!r}")
    if isinstance(skip_tokens, bool) or int(skip_tokens) < 0:
        raise ValueError(f"cplm_lexical_disjoint_skip_tokens must be >= 0, got {skip_tokens!r}")
    if isinstance(chunk_bytes, bool) or not isinstance(chunk_bytes, int) or chunk_bytes < 2 or chunk_bytes > _MAX_CHUNK_BYTES:
        raise ValueError(f"chunk_bytes must be an int in [2, {_MAX_CHUNK_BYTES}], got {chunk_bytes!r}")
    if bos_token_id is not None and (isinstance(bos_token_id, bool) or not isinstance(bos_token_id, int)):
        raise ValueError(f"bos_token_id must be an int or None, got {bos_token_id!r}")
    eff_chunk_bytes = chunk_bytes & ~1
    eff_max_tokens = int(max_tokens)
    eff_skip_tokens = int(skip_tokens)
    eff_min_count = int(min_count)
    eff_bos = getattr(head, "bos_token_id", None) if bos_token_id is None else bos_token_id

    lex_shards, sibling_val_shards = resolve_lexical_shards(Path(lexical_data_dir))
    shard_meta: list[tuple[Path, str, int, int]] = []  # (path, realpath, size_bytes, total_tokens)
    for sp in lex_shards:
        real_sp = os.path.realpath(str(sp))
        size_b = int(os.path.getsize(real_sp))
        if size_b <= 0:
            raise ValueError(f"CPLM lexical shard is empty: {sp}")
        if (size_b & 1) != 0:
            raise ValueError(f"CPLM lexical shard has odd byte length ({size_b}) for uint16 tokens: {sp}")
        shard_meta.append((sp, real_sp, size_b, size_b // 2))

    # Pre-plan exact [token_start, token_end) slice per shard before reading any tokens.
    planned_slices: list[tuple[Path, str, int, int, int, int]] = []  # (path, real, total_tok, start_tok, end_tok, size_b)
    rem_skip = eff_skip_tokens
    rem_take = eff_max_tokens
    for sp, real_sp, size_b, total_tok in shard_meta:
        if rem_take <= 0:
            break
        if rem_skip >= total_tok:
            rem_skip -= total_tok
            continue
        start_tok = rem_skip
        rem_skip = 0
        take_here = min(rem_take, total_tok - start_tok)
        end_tok = start_tok + take_here
        rem_take -= take_here
        planned_slices.append((sp, real_sp, total_tok, start_tok, end_tok, size_b))

    if not planned_slices:
        total_avail = sum(t for _, _, _, t in shard_meta)
        raise ValueError(
            f"CPLM lexical skip_tokens={eff_skip_tokens:,} leaves 0 tokens across {len(shard_meta)} shard(s) "
            f"(total available={total_avail:,})"
        )

    # Strict validation disjointness: never overlap val path or identical-content val file.
    val_paths_all = [*val_shard_paths, *val_source_paths, *sibling_val_shards]
    val_reals: dict[str, int] = {}
    for vp in val_paths_all:
        vp_real = os.path.realpath(str(vp))
        if os.path.isfile(vp_real):
            val_reals[vp_real] = int(os.path.getsize(vp_real))
        else:
            val_reals[vp_real] = -1
    val_size_to_reals: dict[int, list[str]] = {}
    for vr, vsz in val_reals.items():
        if vsz > 0:
            val_size_to_reals.setdefault(vsz, []).append(vr)
    val_hash_cache: dict[str, str] = {}

    # Strict training disjointness: check both realpath AND size-gated streaming SHA-256 content.
    train_ranges_by_real: dict[str, list[tuple[int, int]]] = {}
    train_reals_all: dict[str, int] = {}
    for tp, t_start, t_end in train_slice_ranges:
        t_real = os.path.realpath(str(tp))
        if int(t_end) < int(t_start) or int(t_start) < 0:
            raise ValueError(f"Invalid train slice range ({t_start}, {t_end}) for {tp}")
        train_ranges_by_real.setdefault(t_real, []).append((int(t_start), int(t_end)))
        train_reals_all[t_real] = int(os.path.getsize(t_real)) if os.path.isfile(t_real) else -1
    train_reals_unbounded: set[str] = set()
    for tp in (*train_shard_paths, *train_source_paths):
        t_real = os.path.realpath(str(tp))
        train_reals_all[t_real] = int(os.path.getsize(t_real)) if os.path.isfile(t_real) else -1
        if t_real not in train_ranges_by_real:
            train_reals_unbounded.add(t_real)
    train_size_to_reals: dict[int, list[str]] = {}
    for tr, tsz in train_reals_all.items():
        if tsz > 0:
            train_size_to_reals.setdefault(tsz, []).append(tr)
    train_hash_cache: dict[str, str] = {}

    same_file_val_checked = 0
    content_hash_val_checked = 0
    same_file_train_checked = 0
    content_hash_train_checked = 0
    for sp, real_sp, total_tok, start_tok, end_tok, size_b in planned_slices:
        lex_file_sha: str | None = None
        if real_sp in val_reals:
            raise ValueError(
                f"CPLM lexical shard overlaps validation file (identical realpath): {sp.name}"
            )
        same_file_val_checked += 1
        matching_val_reals = val_size_to_reals.get(size_b, ())
        if matching_val_reals:
            lex_file_sha = _streaming_file_sha256(Path(real_sp), chunk_bytes=eff_chunk_bytes)
            for vr in matching_val_reals:
                if vr not in val_hash_cache:
                    val_hash_cache[vr] = _streaming_file_sha256(Path(vr), chunk_bytes=eff_chunk_bytes)
                content_hash_val_checked += 1
                if lex_file_sha == val_hash_cache[vr]:
                    raise ValueError(
                        f"CPLM lexical shard {sp.name!r} has identical content (sha256={lex_file_sha[:16]}...) "
                        f"to validation file {Path(vr).name!r}"
                    )
        if real_sp in train_reals_unbounded:
            raise ValueError(
                f"CPLM lexical shard {sp.name!r} shares realpath with unbounded training shard; "
                "use a separate disjoint lexical directory or pass a bounded training slice range."
            )
        if real_sp in train_ranges_by_real:
            for t_start, t_end in train_ranges_by_real[real_sp]:
                same_file_train_checked += 1
                if _intervals_overlap(start_tok, end_tok, t_start, t_end):
                    raise ValueError(
                        f"CPLM lexical token slice [{start_tok}, {end_tok}) overlaps training slice "
                        f"[{t_start}, {t_end}) in {sp.name!r}; increase --cplm-lexical-disjoint-skip-tokens "
                        f"to >= {t_end} or supply a disjoint --cplm-lexical-data-dir."
                    )
        # Also reject renamed/copied duplicates of ANY training shard at a distinct realpath.
        matching_train_reals = [tr for tr in train_size_to_reals.get(size_b, ()) if tr != real_sp]
        if matching_train_reals:
            if lex_file_sha is None:
                lex_file_sha = _streaming_file_sha256(Path(real_sp), chunk_bytes=eff_chunk_bytes)
            for tr in matching_train_reals:
                if tr not in train_hash_cache:
                    train_hash_cache[tr] = _streaming_file_sha256(Path(tr), chunk_bytes=eff_chunk_bytes)
                content_hash_train_checked += 1
                if lex_file_sha == train_hash_cache[tr]:
                    raise ValueError(
                        f"CPLM lexical shard {sp.name!r} has identical content (sha256={lex_file_sha[:16]}...) "
                        f"to training shard {Path(tr).name!r}"
                    )

    slice_receipts: list[dict[str, Any]] = []
    total_tokens_read = 0
    total_bytes_read = 0

    def _iter_token_chunks() -> Iterator[torch.Tensor | None]:
        nonlocal total_tokens_read, total_bytes_read
        for shard_idx, (sp, real_sp, total_tok, start_tok, end_tok, _size_b) in enumerate(planned_slices):
            if shard_idx > 0:
                yield None  # break 1-gram/2-gram carry at shard boundary
            byte_start = start_tok * 2
            byte_end = end_tok * 2
            want_bytes = byte_end - byte_start
            slice_h = hashlib.sha256()
            bytes_here = 0
            toks_here = 0
            with open(real_sp, "rb") as fh:
                fh.seek(byte_start)
                while bytes_here < want_bytes:
                    to_read = min(eff_chunk_bytes, want_bytes - bytes_here)
                    raw = fh.read(to_read)
                    if not raw:
                        break
                    even_len = len(raw) & ~1
                    if even_len <= 0:
                        break
                    chunk_view = memoryview(raw)[:even_len]
                    slice_h.update(chunk_view)
                    arr = np.frombuffer(chunk_view, dtype=np.dtype("<u2"))
                    if arr.size == 0:
                        break
                    bytes_here += even_len
                    toks_here += int(arr.size)
                    yield torch.from_numpy(arr.astype(np.int64))
            total_bytes_read += bytes_here
            total_tokens_read += toks_here
            slice_receipts.append(
                {
                    "filename": sp.name,
                    "total_tokens": total_tok,
                    "token_start": start_tok,
                    "token_end": start_tok + toks_here,
                    "byte_start": byte_start,
                    "byte_end": byte_start + bytes_here,
                    "bytes_read": bytes_here,
                    "tokens_read": toks_here,
                    "slice_sha256": slice_h.hexdigest(),
                }
            )

    build_stats = head.build_and_set_lexical_memory(
        _iter_token_chunks(),
        bos_token_id=eff_bos,
        min_count=eff_min_count,
    )
    if total_tokens_read <= 0:
        raise ValueError(f"CPLM lexical builder read 0 tokens from {lexical_data_dir}")

    # Local-only provenance receipt: records basenames and SHA-256 slice digests without leaking host paths.
    receipt: dict[str, Any] = {
        "schema": "orrery_cplm_lexical_receipt_v1",
        "io_mode": "streaming_rb_no_mmap",
        "chunk_bytes": eff_chunk_bytes,
        "lexical_dir_name": Path(lexical_data_dir).name,
        "max_tokens": eff_max_tokens,
        "skip_tokens": eff_skip_tokens,
        "min_count": eff_min_count,
        "top_k": int(getattr(head, "lexical_top_k", 32)),
        "bos_token_id": eff_bos,
        "total_tokens_read": total_tokens_read,
        "total_bytes_read": total_bytes_read,
        "uni_contexts": int(build_stats["uni_contexts"]),
        "bi_contexts": int(build_stats["bi_contexts"]),
        "stored_entries": int(build_stats["stored_entries"]),
        "slices": slice_receipts,
        "disjointness": {
            "overlap_detected": False,
            "val_files_checked": len(val_reals),
            "val_realpath_checks": same_file_val_checked,
            "val_content_hash_checks": content_hash_val_checked,
            "train_unbounded_files_checked": len(train_reals_unbounded),
            "train_bounded_range_checks": same_file_train_checked,
            "train_content_hash_checks": content_hash_train_checked,
        },
    }
    digest_payload = json.dumps(receipt, sort_keys=True).encode("utf-8")
    receipt["receipt_sha256"] = hashlib.sha256(digest_payload).hexdigest()
    if receipt_path is not None:
        _write_receipt_atomic(Path(receipt_path), receipt)
    return receipt


def sync_dynamic_lexical_buffers(model: Any, state_dict: dict[str, torch.Tensor]) -> None:
    """Re-register dynamic-length `cplm_head.lex_*` buffers to match ``state_dict`` before `load_state_dict`."""
    head = getattr(model, "cplm_head", None)
    if head is None or not bool(getattr(head, "use_novel_lexical_mem", False)):
        return
    if not all(k in state_dict for k in _LEX_BUFFER_KEYS):
        return
    head.set_lexical_memory(
        uni_keys=state_dict["cplm_head.lex_uni_keys"],
        uni_ids=state_dict["cplm_head.lex_uni_ids"],
        uni_cnts=state_dict["cplm_head.lex_uni_cnts"],
        bi_keys=state_dict["cplm_head.lex_bi_keys"],
        bi_ids=state_dict["cplm_head.lex_bi_ids"],
        bi_cnts=state_dict["cplm_head.lex_bi_cnts"],
    )
