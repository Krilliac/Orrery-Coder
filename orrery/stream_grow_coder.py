"""Stream a dense Orrery safetensors checkpoint into a function-preserving sparse model.

The writer implements the documented safetensors header and C-order byte payload
format. Source tensors are read through safe_open.get_slice. Only source/target
parameter metadata and bounded contiguous tensor slabs are resident.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import shutil
import stat
import struct
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open

from orrery.configuration_orrery import OrreryConfig
from orrery.modeling_orrery import OrreryForCausalLM, set_attention_backend
from orrery.release_hygiene import (
    audit_release_json,
    copy_remote_code,
    sanitize_config_dict,
    write_clean_json,
    write_derived_card,
)

DTYPES = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}
SIZES = {"F32": 4, "F16": 2, "BF16": 2}


_FILE_ATTRIBUTE_REPARSE_POINT = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)


def _assert_no_link_or_reparse(path: Path, *, label: str) -> os.stat_result:
    """Reject symlinks and Windows reparse points on ``path`` via ``os.lstat``."""
    try:
        st = os.lstat(path)
    except OSError as exc:
        raise ValueError(f"Cannot inspect {label}: {path} ({exc})") from exc
    if stat.S_ISLNK(st.st_mode) or bool(getattr(st, "st_file_attributes", 0) & _FILE_ATTRIBUTE_REPARSE_POINT):
        raise ValueError(f"Refusing symlink/reparse {label}: {path.name!r}")
    return st


def _validate_plain_local_name(root_base: str, name: str, *, suffix: str | None = None, label: str = "shard") -> str:
    if not isinstance(name, str) or name in ("", ".", "..") or any(ch in name for ch in ("/", "\\", ":", "\x00")):
        raise ValueError(f"Unsafe {label} name: {name!r}")
    if Path(name).name != name:
        raise ValueError(f"Expected a plain local {label} filename: {name!r}")
    if suffix is not None and not name.endswith(suffix):
        raise ValueError(f"Expected a plain local {suffix} {label} filename: {name!r}")
    raw_path = os.path.join(root_base, name)
    root_prefix = root_base if root_base.endswith(os.sep) else (root_base + os.sep)
    raw_abs = os.path.abspath(str(raw_path))
    if not raw_abs.startswith(root_prefix) or not os.path.normcase(raw_abs).startswith(os.path.normcase(root_prefix)):
        raise ValueError(f"Source {label} escapes {root_base}: {name!r}")
    _assert_no_link_or_reparse(Path(raw_abs), label=label)
    file_str = os.path.realpath(raw_abs)
    if (
        not file_str.startswith(root_prefix)
        or not os.path.normcase(file_str).startswith(os.path.normcase(root_prefix))
        or os.path.normcase(os.path.dirname(file_str)) != os.path.normcase(root_base)
    ):
        raise ValueError(f"Source {label} resolves outside {root_base}: {name!r}")
    return file_str


def _assert_no_link_or_reparse_chain(path: Path, *, label: str) -> os.stat_result:
    """Reject symlinks and Windows reparse points on ``path`` and all its ancestor components."""
    raw_str = str(path)
    if "\x00" in raw_str:
        raise ValueError(f"Unsafe NUL byte in {label}: {path!r}")
    seen: set[str] = set()
    parts = path.parts
    if parts:
        acc = parts[0]
        seen.add(acc)
        _assert_no_link_or_reparse(Path(acc), label=label)
        for part in parts[1:]:
            if part in ("", "."):
                continue
            acc = os.path.join(acc, part)
            if acc in seen:
                continue
            seen.add(acc)
            _assert_no_link_or_reparse(Path(acc), label=label)
    return _assert_no_link_or_reparse(path, label=label)


_MAX_INDEX_JSON_BYTES = 16 * 1024 * 1024
_AUX_JSON_FILES = (
    "generation_config.json",
    "tokenizer_build.json",
    "special_tokens_map.json",
    "posttraining.json",
    "training_origin.json",
    "preferences.json",
)
_AUX_RAW_FILES = ("tokenizer.json", "vocab.json", "merges.txt", "chat_template.jinja")


def _stream_copy_and_hash(
    src_file: Path,
    dst_file: Path,
    chunk_bytes: int,
    *,
    label: str,
    max_bytes: int | None = None,
) -> tuple[str, tuple[int, ...]]:
    """Stream-copy ``src_file`` to ``dst_file`` (zero mmap) while hashing copied bytes and verifying fd identity."""
    lstat_before = _assert_no_link_or_reparse(src_file, label=label)
    if not stat.S_ISREG(lstat_before.st_mode):
        raise ValueError(f"Refusing non-regular {label}: {src_file.name!r}")
    if max_bytes is not None and int(lstat_before.st_size) > max_bytes:
        raise ValueError(f"{label} exceeds max size ({max_bytes} bytes): {src_file.name!r}")
    snap_real = os.path.realpath(str(dst_file.parent))
    snap_pfx = snap_real if snap_real.endswith(os.sep) else (snap_real + os.sep)
    dst_real = os.path.realpath(str(dst_file))
    if not dst_real.startswith(snap_pfx) or not os.path.normcase(dst_real).startswith(os.path.normcase(snap_pfx)):
        raise ValueError(f"Snapshot destination escapes {snap_real}: {dst_file!r}")
    open_flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    write_flags = (
        os.O_CREAT
        | os.O_EXCL
        | os.O_WRONLY
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    fd = os.open(str(src_file), open_flags)
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"Refusing non-regular {label}: {src_file.name!r}")
        if max_bytes is not None and int(before.st_size) > max_bytes:
            raise ValueError(f"{label} exceeds max size ({max_bytes} bytes): {src_file.name!r}")
        if (before.st_dev, before.st_ino) != (lstat_before.st_dev, lstat_before.st_ino):
            raise ValueError(f"Source identity changed before copy: {src_file.name!r}")
        fstat_sig = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
        lstat_sig = (lstat_before.st_dev, lstat_before.st_ino, lstat_before.st_size, lstat_before.st_mtime_ns)
        digest = hashlib.sha256()
        copied = 0
        dst_fd = os.open(dst_real, write_flags, 0o600)
        try:
            with os.fdopen(fd, "rb", closefd=False) as source, os.fdopen(dst_fd, "wb") as target:
                dst_fd = -1
                for block in iter(lambda: source.read(chunk_bytes), b""):
                    copied += len(block)
                    if max_bytes is not None and copied > max_bytes:
                        raise ValueError(f"{label} exceeded max size ({max_bytes} bytes) during copy: {src_file.name!r}")
                    target.write(block)
                    digest.update(block)
                target.flush()
                os.fsync(target.fileno())
        finally:
            if dst_fd >= 0:
                os.close(dst_fd)
        after = os.fstat(fd)
        after_fstat_sig = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns)
        if copied != before.st_size or after_fstat_sig != fstat_sig or after.st_nlink != before.st_nlink:
            raise ValueError(f"Source changed during snapshot copy: {src_file.name!r}")
        lstat_after = _assert_no_link_or_reparse(src_file, label=label)
        lstat_after_sig = (lstat_after.st_dev, lstat_after.st_ino, lstat_after.st_size, lstat_after.st_mtime_ns)
        if lstat_after_sig != lstat_sig or lstat_after.st_nlink != before.st_nlink:
            raise ValueError(f"Source path changed during snapshot copy: {src_file.name!r}")
    finally:
        os.close(fd)
    return digest.hexdigest(), (lstat_before.st_dev, lstat_before.st_ino, lstat_before.st_size, lstat_before.st_mtime_ns, lstat_before.st_ctime_ns)


def _copy_source_snapshot(
    src: Path,
    snap_dir: Path,
    chunk_bytes: int,
) -> tuple[list[str], dict[str, str], dict[str, tuple[int, ...]]]:
    """Copy config, optional index, aux metadata, and all selected shards into private ``snap_dir`` with single-pass SHA-256."""
    src_st = _assert_no_link_or_reparse_chain(src, label="source directory")
    if not stat.S_ISDIR(src_st.st_mode):
        raise ValueError(f"Source path is not a directory: {src}")
    src_base = os.path.realpath(str(src))
    hashes: dict[str, str] = {}
    signatures: dict[str, tuple[int, ...]] = {}

    cfg_src = Path(_validate_plain_local_name(src_base, "config.json", label="config"))
    hashes["config.json"], signatures["config.json"] = _stream_copy_and_hash(
        cfg_src, snap_dir / "config.json", chunk_bytes, label="config", max_bytes=_MAX_INDEX_JSON_BYTES
    )

    index_raw = os.path.join(src_base, "model.safetensors.index.json")
    if os.path.lexists(index_raw):
        idx_src = Path(_validate_plain_local_name(src_base, "model.safetensors.index.json", label="index"))
        idx_sha, idx_sig = _stream_copy_and_hash(
            idx_src,
            snap_dir / "model.safetensors.index.json",
            chunk_bytes,
            label="index",
            max_bytes=_MAX_INDEX_JSON_BYTES,
        )
        hashes["model.safetensors.index.json"] = idx_sha
        signatures["model.safetensors.index.json"] = idx_sig
        idx_data = json.loads((snap_dir / "model.safetensors.index.json").read_text(encoding="utf8"))
        mapping = idx_data.get("weight_map")
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError("Invalid safetensors weight map")
        files = sorted(set(mapping.values()))
        for name in files:
            _validate_plain_local_name(src_base, name, suffix=".safetensors", label="shard")
    else:
        single_raw = os.path.join(src_base, "model.safetensors")
        if not os.path.lexists(single_raw):
            raise ValueError("Expected model.safetensors or its standard index")
        files = ["model.safetensors"]

    for name in files:
        shard_src = Path(_validate_plain_local_name(src_base, name, suffix=".safetensors", label="shard"))
        hashes[name], signatures[name] = _stream_copy_and_hash(
            shard_src, snap_dir / name, chunk_bytes, label="shard"
        )
    for aux_name in (*_AUX_JSON_FILES, "tokenizer_config.json", *_AUX_RAW_FILES):
        aux_raw = os.path.join(src_base, aux_name)
        if os.path.lexists(aux_raw):
            aux_src = Path(_validate_plain_local_name(src_base, aux_name, label=aux_name))
            aux_max = _MAX_INDEX_JSON_BYTES if aux_name.endswith(".json") else None
            _stream_copy_and_hash(aux_src, snap_dir / aux_name, chunk_bytes, label=aux_name, max_bytes=aux_max)
    return files, hashes, signatures


def _source_identity(root, files, chunk_bytes):
    root_st = _assert_no_link_or_reparse(Path(root), label="source directory")
    if not stat.S_ISDIR(root_st.st_mode):
        raise ValueError(f"Source path is not a directory: {root}")
    root_base = os.path.realpath(str(root))
    open_flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    hashes, signatures = {}, {}
    for name in ("config.json", *files):
        resolved = _validate_plain_local_name(root_base, name, label="source file")
        lstat_before = _assert_no_link_or_reparse(Path(resolved), label="source file")
        if not stat.S_ISREG(lstat_before.st_mode):
            raise ValueError(f"Refusing non-regular source file: {name!r}")
        fd = os.open(resolved, open_flags)
        try:
            before = os.fstat(fd)
            if not stat.S_ISREG(before.st_mode) or (before.st_dev, before.st_ino) != (lstat_before.st_dev, lstat_before.st_ino):
                raise ValueError(f"Source changed before fingerprinting: {name}")
            fstat_sig = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
            digest = hashlib.sha256()
            read_bytes = 0
            with os.fdopen(fd, "rb", closefd=False) as source:
                for block in iter(lambda: source.read(chunk_bytes), b""):
                    digest.update(block)
                    read_bytes += len(block)
            after = os.fstat(fd)
            after_sig = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns)
            if read_bytes != before.st_size or after_sig != fstat_sig or after.st_nlink != before.st_nlink:
                raise ValueError(f"Source changed during fingerprinting: {name}")
        finally:
            os.close(fd)
        # On Windows Python 3.12, os.fstat().st_ctime_ns reports ChangeTime while os.stat()/os.lstat()
        # reports CreationTime; return lstat's tuple so callers re-checking Path.stat() stay consistent.
        signature = (lstat_before.st_dev, lstat_before.st_ino, lstat_before.st_size, lstat_before.st_mtime_ns, lstat_before.st_ctime_ns)
        hashes[name], signatures[name] = digest.hexdigest(), signature
    return hashes, signatures


def _local_file(root: Path, name: str) -> Path:
    if not isinstance(name, str) or Path(name).name != name or not name.endswith(".safetensors"):
        raise ValueError("Expected a plain local safetensors shard filename")
    file = (root / name).resolve(strict=True)
    if file.parent != root:
        raise ValueError("Source shard resolves outside the model directory")
    return file


def _schema(config):
    with torch.device("meta"):
        model = OrreryForCausalLM(config)
    assert all(t.is_meta for t in model.state_dict().values())
    shapes = {name: tuple(value.shape) for name, value in model.state_dict().items()}
    return shapes, model.parameter_summary()


def _source_tensors(root, stack):
    index = root / "model.safetensors.index.json"
    if index.is_file():
        data = json.loads(index.read_text(encoding="utf8"))
        mapping = data.get("weight_map")
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError("Invalid safetensors weight map")
        files = sorted(set(mapping.values()))
    else:
        if not (root / "model.safetensors").is_file():
            raise ValueError("Expected model.safetensors or its standard index")
        mapping, files = None, ["model.safetensors"]
    tensors = {}
    root_base = os.path.realpath(str(root))
    root_prefix = root_base if root_base.endswith(os.sep) else (root_base + os.sep)
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
    for name in files:
        if not isinstance(name, str) or name in ("", ".", "..") or any(ch in name for ch in ("/", "\\", ":", "\x00")):
            raise ValueError(f"Unsafe shard name: {name!r}")
        raw_path = os.path.join(root_base, name)
        st = os.lstat(raw_path)
        if stat.S_ISLNK(st.st_mode) or bool(getattr(st, "st_file_attributes", 0) & reparse_flag):
            raise ValueError(f"Refusing symlink/reparse shard: {name!r}")
        file_str = os.path.realpath(raw_path)
        if (
            not file_str.startswith(root_prefix)
            or not os.path.normcase(file_str).startswith(os.path.normcase(root_prefix))
            or os.path.normcase(os.path.dirname(file_str)) != os.path.normcase(root_base)
        ):
            raise ValueError(f"Source shard resolves outside {root_base}: {name!r}")
        reader = stack.enter_context(safe_open(file_str, framework="pt", device="cpu", backend="pread"))
        for key in reader.keys():  # noqa: SIM118
            if key in tensors:
                raise ValueError(f"Duplicate source tensor: {key}")
            if mapping is not None and mapping.get(key) != name:
                raise ValueError(f"Source index does not identify tensor shard: {key}")
            view = reader.get_slice(key)
            tensors[key] = (view, tuple(view.get_shape()), view.get_dtype())
    if mapping is not None and set(mapping) != set(tensors):
        raise ValueError("Source index and shard tensor sets differ")
    return tensors, files


def _slabs(shape, max_elements):
    """Yield contiguous C-order slices, including rows wider than the cap."""
    if not shape:
        yield (), ()
        return
    axis = len(shape) - 1
    suffix = 1
    while axis > 0 and suffix * shape[axis] <= max_elements:
        suffix *= shape[axis]
        axis -= 1
    step = max(1, max_elements // suffix)
    prefixes = itertools.product(*(range(n) for n in shape[:axis]))
    for prefix in prefixes:
        for start in range(0, shape[axis], step):
            stop = min(shape[axis], start + step)
            yield (*prefix, slice(start, stop), *(slice(None) for _ in shape[axis+1:])), (stop-start, *shape[axis+1:])


def _expert_row_offset(src_rows: int, dst_rows: int, expert_idx: int, num_experts: int) -> int:
    if dst_rows == src_rows:
        return 0
    if src_rows % dst_rows == 0:
        n_chunks = src_rows // dst_rows
        return (expert_idx % n_chunks) * dst_rows
    span = src_rows - dst_rows
    return (expert_idx * span) // max(1, num_experts - 1) if num_experts > 1 else 0


def _plan(old, new, shapes, source, *, enable_engram: bool = True):
    result, used = [], set()
    for name, shape in shapes.items():
        origin, mode, row_offset = None, None, 0
        if name in source and source[name][1] == shape:
            origin, mode = name, "copy"
        elif name == "lm_head.weight" and old.tie_word_embeddings:
            origin, mode = "model.embed_tokens.weight", "copy"
        elif ".ffn.shared_expert." in name:
            origin, mode = name.replace(".ffn.shared_expert.", ".ffn.ffn."), "copy"
        elif ".ffn.experts." in name:
            left, right = name.split(".ffn.experts.")
            exp_idx_s, suffix = right.split(".", 1)
            exp_idx = int(exp_idx_s)
            origin = f"{left}.ffn.ffn.{suffix}"
            if suffix.startswith("down_proj."):
                mode = "zero"
            else:
                mode = "copy_noise"
                if origin in source and len(shape) == 2 and len(source[origin][1]) == 2 and shape[0] < source[origin][1][0]:
                    row_offset = _expert_row_offset(source[origin][1][0], shape[0], exp_idx, new.num_experts)
        elif name.endswith(".ffn.router.weight"):
            mode = "normal"
        elif name.endswith((".ffn.exp_probs_b", ".ffn.hero_alpha")):
            mode = "zero"
        elif enable_engram and name.startswith("model.engram.") and not old.use_engram and new.use_engram:
            if name in ("model.engram.val_proj.weight", "model.engram.short_conv.conv.bias"):
                mode = "zero"
            elif name.endswith("_norm.weight"):
                mode = "ones"
            elif name == "model.engram.gate_bias":
                mode = "gate_bias"
            elif name == "model.engram.short_conv.conv.weight":
                mode = "conv_uniform"
            elif name in ("model.engram.table.weight", "model.engram.key_proj.weight"):
                mode = "normal"
        if mode is None:
            raise ValueError(f"No supported growth rule accounts for {name}: {shape}")
        if origin is not None:
            if origin not in source:
                raise ValueError(f"Source tensor missing for {name}: {origin}")
            src_shape = source[origin][1]
            if mode == "zero" and ".ffn.experts." in name:
                if not (len(shape) == 2 and len(src_shape) == 2 and shape[0] == src_shape[0] and shape[1] <= src_shape[1]):
                    raise ValueError(f"Source tensor shape does not support {name}: {origin}")
            elif mode == "copy_noise" and ".ffn.experts." in name:
                if not (len(shape) == 2 and len(src_shape) == 2 and shape[1] == src_shape[1] and shape[0] <= src_shape[0]):
                    raise ValueError(f"Source tensor shape does not support {name}: {origin}")
            elif src_shape != shape:
                raise ValueError(f"Source tensor shape does not support {name}: {origin}")
            used.add(origin)
        result.append({"name": name, "shape": shape, "mode": mode, "source": origin, "row_offset": row_offset})
    unused = set(source) - used
    if old.tie_word_embeddings:
        unused.discard("lm_head.weight")
    if unused:
        raise ValueError(f"Growth would drop source tensors: {sorted(unused)[:8]}")
    return result


def _plan_append(old, new, shapes, source):
    result, used = [], set()
    for name, shape in shapes.items():
        origin, mode, row_offset = None, None, 0
        if name in source and source[name][1] == shape:
            origin, mode = name, "copy"
        elif name == "lm_head.weight" and old.tie_word_embeddings:
            origin, mode = "model.embed_tokens.weight", "copy"
        elif name.endswith(".ffn.router.weight") and name in source:
            src_shape = source[name][1]
            if (
                len(src_shape) == 2
                and len(shape) == 2
                and src_shape[0] == old.num_experts
                and shape[0] == new.num_experts
                and src_shape[1] == shape[1]
            ):
                origin, mode = name, "router_append"
        elif name.endswith((".ffn.router_domain_bias.weight", ".ffn.router_logit_bias")) and name in source:
            src_shape = source[name][1]
            if (len(src_shape) == len(shape) and src_shape[0] == old.num_experts
                    and shape[0] == new.num_experts and src_shape[1:] == shape[1:]):
                origin, mode = name, "zero_row_append"
        elif name.endswith(".ffn.exp_probs_b"):
            if name in source:
                src_shape = source[name][1]
                if len(src_shape) == 1 and len(shape) == 1 and src_shape[0] == old.num_experts and shape[0] == new.num_experts:
                    origin, mode = name, "exp_probs_b_append"
            elif getattr(new, "use_aux_loss_free_router", False):
                mode = "zero"
        elif name.endswith(".ffn.hero_alpha"):
            if name in source:
                src_shape = source[name][1]
                if len(src_shape) == 1 and len(shape) == 1 and src_shape[0] == old.num_experts and shape[0] == new.num_experts:
                    origin, mode = name, "exp_probs_b_append"
            elif getattr(new, "use_hero_router", False):
                mode = "zero"
        elif ".ffn.experts." in name:
            left, right = name.split(".ffn.experts.")
            exp_idx_s, suffix = right.split(".", 1)
            exp_idx = int(exp_idx_s)
            if exp_idx >= old.num_experts:
                origin = f"{left}.ffn.shared_expert.{suffix}"
                if origin in source:
                    src_shape = source[origin][1]
                    if suffix.startswith("down_proj."):
                        if len(shape) == 2 and len(src_shape) == 2 and shape[0] == src_shape[0] and shape[1] <= src_shape[1]:
                            mode = "zero"
                    elif len(shape) == 2 and len(src_shape) == 2 and shape[1] == src_shape[1] and shape[0] <= src_shape[0]:
                        mode = "copy_noise"
                        row_offset = _expert_row_offset(src_shape[0], shape[0], exp_idx, new.num_experts)
        if mode is None:
            raise ValueError(f"No supported append rule accounts for {name}: {shape}")
        if origin is not None:
            used.add(origin)
        result.append({"name": name, "shape": shape, "mode": mode, "source": origin, "row_offset": row_offset})
    unused = set(source) - used
    if old.tie_word_embeddings:
        unused.discard("lm_head.weight")
    if unused:
        raise ValueError(f"Expert append would drop source tensors: {sorted(unused)[:8]}")
    return result


def _plan_grow_depth(old, new, shapes, source, *, copied=()):
    """Interleave zero-output identity blocks into a dense or MoE GQA trunk while preserving exact step-0 logits."""
    old_n = old.num_trunk_layers
    new_n = new.num_trunk_layers
    layer_map = {index * new_n // old_n: index for index in range(old_n)}
    result = list(copied)
    used = {item["source"] for item in copied if item["source"] is not None}
    for name, shape in shapes.items():
        origin, mode = None, None
        if name.startswith("model.trunk."):
            _, _, raw_idx, suffix = name.split(".", 3)
            target_idx = int(raw_idx)
            mapped = layer_map.get(target_idx)
            if mapped is not None:
                origin = f"model.trunk.{mapped}.{suffix}"
                if origin in source and source[origin][1] == shape:
                    mode = "copy"
            else:
                if suffix in ("ffn.domain_posterior_proj.weight", "ffn.domain_posterior_proj.bias"):
                    # Frozen fitted predictors remain informative after insertion.
                    # Zero C3 correction/output tensors keep the block neutral.
                    neighbor = min(layer_map, key=lambda index: (abs(index - target_idx), index))
                    origin = f"model.trunk.{layer_map[neighbor]}.{suffix}"
                    if origin in source and source[origin][1] == shape:
                        mode = "copy"
                elif suffix in (
                    "attn_norm.weight",
                    "ffn_norm.weight",
                    "mixer.q_norm.weight",
                    "mixer.k_norm.weight",
                    "mixer.value_lam",
                ):
                    mode = "ones"
                elif suffix in (
                    "mixer.o_proj.weight",
                    "ffn.ffn.down_proj.weight",
                    "ffn.shared_expert.down_proj.weight",
                    "ffn.exp_probs_b",
                    "ffn.hero_alpha",
                    "ffn.router_domain_bias.weight",
                    "ffn.router_logit_bias",
                    "ffn.router_log_temp",
                    "ffn.ordinary_adapter_u.weight",
                ) or (suffix.startswith("ffn.experts.") and suffix.endswith(".down_proj.weight")):
                    mode = "zero"
                elif suffix in (
                    "mixer.q_proj.weight",
                    "mixer.k_proj.weight",
                    "mixer.v_proj.weight",
                    "ffn.ffn.gate_proj.weight",
                    "ffn.ffn.up_proj.weight",
                    "ffn.shared_expert.gate_proj.weight",
                    "ffn.shared_expert.up_proj.weight",
                    "ffn.router.weight",
                    "ffn.ordinary_adapter_v.weight",
                ) or (
                    suffix.startswith("ffn.experts.")
                    and suffix.endswith((".gate_proj.weight", ".up_proj.weight"))
                ):
                    mode = "normal"
        elif name in source and source[name][1] == shape:
            origin, mode = name, "copy"
        elif name == "lm_head.weight" and old.tie_word_embeddings:
            origin, mode = "model.embed_tokens.weight", "copy"
        if mode is None:
            raise ValueError(f"No supported depth-growth rule accounts for {name}: {shape}")
        if origin is not None:
            used.add(origin)
        result.append({"name": name, "shape": shape, "mode": mode, "source": origin, "row_offset": 0})
    unused = set(source) - used
    if old.tie_word_embeddings:
        unused.discard("lm_head.weight")
    if unused:
        raise ValueError(f"Depth growth would drop source tensors: {sorted(unused)[:8]}")
    return result


def _plan_grow_depth_append(old, new, shapes, source):
    """Compose interleaving and append without writing an intermediate checkpoint."""
    layer_map = {index * new.num_trunk_layers // old.num_trunk_layers: index
                 for index in range(old.num_trunk_layers)}
    target_for_source = {value: key for key, value in layer_map.items()}
    remapped, original_names = {}, {}
    for name, value in source.items():
        target_name = name
        if name.startswith("model.trunk."):
            _, _, index, suffix = name.split(".", 3)
            target_name = f"model.trunk.{target_for_source[int(index)]}.{suffix}"
        remapped[target_name] = value
        original_names[target_name] = name
    donor_shapes, inserted_shapes = {}, {}
    for name, shape in shapes.items():
        if name.startswith("model.trunk.") and int(name.split(".", 3)[2]) not in layer_map:
            inserted_shapes[name] = shape
        else:
            donor_shapes[name] = shape
    donors = _plan_append(old, new, donor_shapes, remapped)
    for item in donors:
        if item["source"] is not None:
            item["source"] = original_names[item["source"]]
    # Use the final schema directly for inserted blocks. Every inserted key
    # must match a depth rule, including each of the new experts.
    plan = _plan_grow_depth(old, new, inserted_shapes, source, copied=donors)
    combined = {item["name"]: item for item in plan}
    return [combined[name] for name in shapes]


def _plan_upgrade_mhar(old, new, shapes, source):
    """Broadcast scalar (1,) ResFormer value_lam -> (num_kv_heads,) per-head MHAR verbatim with 0.0 logit diff."""
    result, used = [], set()
    for name, shape in shapes.items():
        origin, mode = None, None
        if name in source and source[name][1] == shape:
            origin, mode = name, "copy"
        elif name == "lm_head.weight" and old.tie_word_embeddings:
            origin, mode = "model.embed_tokens.weight", "copy"
        elif name.endswith(".mixer.value_lam") and name in source:
            src_shape = source[name][1]
            if src_shape == (1,) and shape == (new.num_key_value_heads,):
                origin, mode = name, "broadcast_value_lam"
        if mode is None:
            raise ValueError(f"No supported MHAR upgrade rule accounts for {name}: {shape}")
        if origin is not None:
            used.add(origin)
        result.append({"name": name, "shape": shape, "mode": mode, "source": origin, "row_offset": 0})
    unused = set(source) - used
    if old.tie_word_embeddings:
        unused.discard("lm_head.weight")
    if unused:
        raise ValueError(f"MHAR upgrade would drop source tensors: {sorted(unused)[:8]}")
    return result


def _plan_upgrade_hero_router(old, new, shapes, source):
    """Add zero-initialized FP32 hero_alpha [num_experts] onto every MoE block with 0.0 step-0 logit diff."""
    result, used = [], set()
    for name, shape in shapes.items():
        origin, mode, explicit_dtype = None, None, None
        if name in source and source[name][1] == shape:
            origin, mode = name, "copy"
        elif name == "lm_head.weight" and old.tie_word_embeddings:
            origin, mode = "model.embed_tokens.weight", "copy"
        elif name.endswith(".ffn.hero_alpha") and name not in source and shape == (new.num_experts,):
            mode, explicit_dtype = "zero", "F32"
        if mode is None:
            raise ValueError(f"No supported HERO router upgrade rule accounts for {name}: {shape}")
        if origin is not None:
            used.add(origin)
        item = {"name": name, "shape": shape, "mode": mode, "source": origin, "row_offset": 0}
        if explicit_dtype is not None:
            item["dtype"] = explicit_dtype
        result.append(item)
    unused = set(source) - used
    if old.tie_word_embeddings:
        unused.discard("lm_head.weight")
    if unused:
        raise ValueError(f"HERO router upgrade would drop source tensors: {sorted(unused)[:8]}")
    return result


def _shift_row_selection(selection, row_offset: int):
    if row_offset == 0 or not selection:
        return selection
    first = selection[0]
    if isinstance(first, int):
        return (first + row_offset, *selection[1:])
    start = (first.start or 0) + row_offset
    stop = None if first.stop is None else first.stop + row_offset
    return (slice(start, stop, first.step), *selection[1:])


def _tensor_chunks(item, source, dtype_name, chunk_bytes, seed, noise, initializer_range, stats):
    shape, mode, origin = item["shape"], item["mode"], item["source"]
    item_dtype_name = item.get("dtype") or dtype_name
    row_offset = int(item.get("row_offset", 0))
    generator = torch.Generator(device="cpu")
    digest = hashlib.sha256(f"{seed}:{item['name']}".encode()).digest()
    generator.manual_seed(int.from_bytes(digest[:8], "little") % (2**63))
    dtype, size = DTYPES[item_dtype_name], SIZES[item_dtype_name]
    elem_budget_bytes = max(size, SIZES[source[origin][2]]) if origin is not None else size
    for selection, slab_shape in _slabs(shape, max(1, chunk_bytes // elem_budget_bytes)):
        if mode in ("copy", "copy_noise"):
            src_sel = _shift_row_selection(selection, row_offset) if mode == "copy_noise" else selection
            part = source[origin][0][src_sel]
            if part.dtype != dtype:
                part = part.to(dtype=dtype).contiguous()
            elif mode == "copy_noise" and noise:
                part = part.clone().contiguous()
            else:
                part = part.contiguous()
            if mode == "copy_noise" and noise:
                part.add_(torch.randn(slab_shape, dtype=dtype, generator=generator) * noise)
        elif mode == "exp_probs_b_append":
            old_rows = source[origin][1][0]
            first = selection[0]
            if isinstance(first, int):
                if first < old_rows:
                    part = source[origin][0][selection].to(dtype=dtype).contiguous()
                else:
                    part = torch.zeros(slab_shape, dtype=dtype)
            else:
                r_start = first.start or 0
                r_stop = shape[0] if first.stop is None else first.stop
                if r_stop <= old_rows:
                    part = source[origin][0][selection].to(dtype=dtype).contiguous()
                elif r_start >= old_rows:
                    part = torch.zeros(slab_shape, dtype=dtype)
                else:
                    head = source[origin][0][(slice(r_start, old_rows),)].to(dtype=dtype).contiguous()
                    tail_zeros = torch.zeros((r_stop - old_rows,), dtype=dtype)
                    part = torch.cat([head, tail_zeros], dim=0).contiguous()
        elif mode == "zero_row_append":
            old_rows = source[origin][1][0]
            first = selection[0]
            if isinstance(first, int):
                part = (source[origin][0][selection].to(dtype=dtype).contiguous()
                        if first < old_rows else torch.zeros(slab_shape, dtype=dtype))
            else:
                start = first.start or 0
                stop = shape[0] if first.stop is None else first.stop
                part = torch.zeros(slab_shape, dtype=dtype)
                if start < old_rows:
                    count = min(stop, old_rows) - start
                    prefix = source[origin][0][(slice(start, start + count), *selection[1:])]
                    part[:count].copy_(prefix.to(dtype=dtype))
        elif mode == "router_append":
            old_rows = source[origin][1][0]
            first = selection[0]
            if isinstance(first, int):
                if first < old_rows:
                    part = source[origin][0][selection].to(dtype=dtype).contiguous()
                else:
                    part = torch.randn(slab_shape, dtype=dtype, generator=generator) * noise
            else:
                r_start = first.start or 0
                r_stop = shape[0] if first.stop is None else first.stop
                if r_stop <= old_rows:
                    part = source[origin][0][selection].to(dtype=dtype).contiguous()
                elif r_start >= old_rows:
                    part = torch.randn(slab_shape, dtype=dtype, generator=generator) * noise
                else:
                    tail = selection[1:]
                    head = source[origin][0][(slice(r_start, old_rows), *tail)].to(dtype=dtype).contiguous()
                    new_part = torch.randn((r_stop - old_rows, *slab_shape[1:]), dtype=dtype, generator=generator) * noise
                    part = torch.cat([head, new_part], dim=0).contiguous()
        elif mode == "broadcast_value_lam":
            scalar_val = float(source[origin][0][:].to(dtype=torch.float32).item())
            part = torch.full(slab_shape, scalar_val, dtype=dtype)
        elif mode == "normal":
            part = torch.randn(slab_shape, dtype=dtype, generator=generator) * initializer_range
        elif mode == "conv_uniform":
            bound = 1.0 / math.sqrt(shape[-1])
            part = torch.empty(slab_shape, dtype=dtype).uniform_(-bound, bound, generator=generator)
        else:
            value = {"zero": 0.0, "ones": 1.0, "gate_bias": -1.5}[mode]
            part = torch.full(slab_shape, value, dtype=dtype)
        if part.dtype != dtype or part.numel() * size > chunk_bytes:
            raise ValueError("Tensor slab exceeds the dtype or memory contract")
        if not torch.isfinite(part).all().item():
            raise ValueError(f"Nonfinite source or initialized tensor: {item['name']}")
        stats["max_chunk_bytes"] = max(stats["max_chunk_bytes"], part.numel() * size)
        stats["chunks_written"] += 1
        yield part.reshape(-1).view(torch.uint8).numpy()


def _write_shard(path, items, source, dtype_name, chunk_bytes, seed, noise, config, stats):
    offset, header = 0, {"__metadata__": {"format": "pt"}}
    for item in items:
        item_dt = item.get("dtype") or dtype_name
        length = math.prod(item["shape"]) * SIZES[item_dt]
        header[item["name"]] = {"dtype": item_dt, "shape": list(item["shape"]), "data_offsets": [offset, offset+length]}
        offset += length
    encoded = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf8")
    encoded += b" " * (-len(encoded) % 8)
    with path.open("xb") as output:
        output.write(struct.pack("<Q", len(encoded)))
        output.write(encoded)
        for item in items:
            for slab in _tensor_chunks(item, source, dtype_name, chunk_bytes, seed, noise, config.initializer_range, stats):
                output.write(memoryview(slab))
        output.flush()
        os.fsync(output.fileno())
    if path.stat().st_size != 8 + len(encoded) + offset:
        raise RuntimeError(f"Safetensors payload length mismatch: {path.name}")
    # Re-open the completed header with the official parser before publishing.
    shard_parent_base = os.path.realpath(str(path.parent))
    shard_parent_prefix = shard_parent_base if shard_parent_base.endswith(os.sep) else (shard_parent_base + os.sep)
    shard_name = path.name
    if shard_name in ("", ".", "..") or any(ch in shard_name for ch in ("/", "\\", ":", "\x00")):
        raise ValueError(f"Unsafe output shard name: {shard_name!r}")
    shard_raw = os.path.join(shard_parent_base, shard_name)
    shard_st = os.lstat(shard_raw)
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
    if stat.S_ISLNK(shard_st.st_mode) or bool(getattr(shard_st, "st_file_attributes", 0) & reparse_flag):
        raise ValueError(f"Refusing symlink/reparse output shard: {shard_name!r}")
    shard_str = os.path.realpath(shard_raw)
    if (
        not shard_str.startswith(shard_parent_prefix)
        or not os.path.normcase(shard_str).startswith(os.path.normcase(shard_parent_prefix))
        or os.path.normcase(os.path.dirname(shard_str)) != os.path.normcase(shard_parent_base)
    ):
        raise ValueError(f"Output shard resolves outside {shard_parent_base}: {shard_name!r}")
    with safe_open(shard_str, framework="pt", device="cpu", backend="pread") as reader:
        if set(reader.keys()) != {item["name"] for item in items}:
            raise RuntimeError("Written safetensors header differs from the planned tensor set")
    return offset


_FP32_PRESERVE_SUBSTRINGS = (
    "value_lam",
    "norm",
    "embed_tokens",
    "lm_head",
    "router",
    "domain_posterior",
    "ordinary_adapter",
    "support_tilt",
    "novel_lex_gate",
    "vres_gate",
    "exp_probs_b",
    "hero_alpha",
    "attn_gate",
    "alpha_proj",
    "beta_proj",
    "mtp_heads",
    "loop_cond",
    "smear_gate",
    "unet_skip",
    "value_res_gate",
    "ve_gate",
    "A_log",
    "dt_bias",
    "gate_bias",
    ".bias",
)


def _should_keep_fp32(name: str, shape: tuple[int, ...] | None = None) -> bool:
    if shape is not None and len(shape) != 2:
        return True
    return any(tok in name for tok in _FP32_PRESERVE_SUBSTRINGS)


def _execute_stream_write(
    src: Path,
    dst: Path,
    old: OrreryConfig,
    new: OrreryConfig,
    *,
    plan_fn,
    chunk_bytes: int,
    shard_bytes: int,
    seed: int,
    expert_init_noise: float,
    card_how: str,
    target_dtype: str | None = None,
    extra_receipt: dict | None = None,
):
    old_shapes, old_counts = _schema(old)
    shapes, counts = _schema(new)
    stats = {"max_chunk_bytes": 0, "chunks_written": 0}
    dst.parent.mkdir(parents=True, exist_ok=True)
    snap_tmp = tempfile.TemporaryDirectory(prefix=".orrery-src-snap-", dir=dst.parent)
    try:
        snap_dir = Path(snap_tmp.name)
        snap_files, hashes, _signatures = _copy_source_snapshot(src, snap_dir, chunk_bytes)
        snap_old = OrreryConfig.from_pretrained(snap_dir, local_files_only=True)
        old_d = {k: v for k, v in old.to_dict().items() if k not in ("transformers_version", "_name_or_path", "num_hidden_layers")}
        snap_old_d = {k: v for k, v in snap_old.to_dict().items() if k not in ("transformers_version", "_name_or_path", "num_hidden_layers")}
        if old_d != snap_old_d:
            raise ValueError("Source config.json changed between config load and snapshot capture")
        with ExitStack() as stack:
            source, files = _source_tensors(snap_dir, stack)
            if files != snap_files:
                raise ValueError("Snapshot shard list mismatch after capture")
            expected = set(old_shapes)
            if old.tie_word_embeddings and "lm_head.weight" not in source:
                expected.discard("lm_head.weight")
            if set(source) != expected:
                raise ValueError("Source tensor names differ from the declared Orrery architecture")
            for name, (_, shape, dtype) in source.items():
                if shape != old_shapes[name] or dtype not in DTYPES:
                    raise ValueError(f"Unsupported source tensor shape or dtype: {name}")
            # Preserve per-tensor dtypes (e.g. FP32 ResFormer value_lam inside a BF16 checkpoint);
            # new 2-D projections default to the dominant non-FP32-guarded 2-D weight dtype by element count
            # (falling back to all tensors if none exist), preventing FP32 embed_tokens from overpowering BF16 trunks.
            elems_by_dtype: dict[str, int] = {}
            fallback_elems_by_dtype: dict[str, int] = {}
            for name, (_, shape, dt) in source.items():
                n_el = math.prod(shape)
                fallback_elems_by_dtype[dt] = fallback_elems_by_dtype.get(dt, 0) + n_el
                if not _should_keep_fp32(name, shape):
                    elems_by_dtype[dt] = elems_by_dtype.get(dt, 0) + n_el
            dominant_counts = elems_by_dtype or fallback_elems_by_dtype
            dtype_name = target_dtype if target_dtype is not None else max(sorted(dominant_counts), key=lambda k: dominant_counts[k])
            if target_dtype is not None and target_dtype not in DTYPES:
                raise ValueError(f"Unsupported target_dtype={target_dtype!r} (expected one of {sorted(DTYPES)})")
            items = plan_fn(old, new, shapes, source)
            for item in items:
                origin = item["source"]
                if item.get("dtype") in DTYPES:
                    continue
                if target_dtype is not None:
                    # Keep precision-sensitive tensors (ResFormer value_lam, norms, embeddings, router, control layers,
                    # and non-2D tensors) in FP32 when downcasting 2-D transformer projections to BF16/F16.
                    if _should_keep_fp32(item["name"], item.get("shape")) and target_dtype != "F32":
                        item["dtype"] = source[origin][2] if origin is not None else "F32"
                    else:
                        item["dtype"] = target_dtype
                else:
                    if origin is not None and item["mode"] in ("copy", "copy_noise", "router_append", "exp_probs_b_append", "zero_row_append", "broadcast_value_lam"):
                        item["dtype"] = source[origin][2]
                    elif _should_keep_fp32(item["name"], item.get("shape")):
                        item["dtype"] = "F32"
                    else:
                        item["dtype"] = dtype_name
            tied_aliases = {}
            if new.tie_word_embeddings:
                # HF restores this shared Parameter after loading. Match its standard
                # serialization by storing the vocabulary matrix only once.
                tied_aliases["lm_head.weight"] = "model.embed_tokens.weight"
                if "lm_head.weight" in source:
                    head, embed = source["lm_head.weight"][0], source["model.embed_tokens.weight"][0]
                    head_dt = source["lm_head.weight"][2]
                    embed_dt = source["model.embed_tokens.weight"][2]
                    if head_dt != embed_dt:
                        raise ValueError("Source declares tied embeddings with mismatched head/embed dtypes")
                    for selection, _ in _slabs(shapes["lm_head.weight"], chunk_bytes // SIZES[embed_dt]):
                        if not torch.equal(head[selection], embed[selection]):
                            raise ValueError("Source declares tied embeddings but contains different head weights")
                items = [item for item in items if item["name"] not in tied_aliases]
            shards, current, size = [], [], 0
            for item in items:
                length = math.prod(item["shape"]) * SIZES[item["dtype"]]
                if current and size + length > shard_bytes:
                    shards.append(current)
                    current, size = [], 0
                current.append(item)
                size += length
            if current:
                shards.append(current)
            with tempfile.TemporaryDirectory(prefix=".orrery-grow-", dir=dst.parent) as scratch:
                pending = Path(scratch) / "model"
                pending.mkdir()
                weight_map, total = {}, 0
                for i, group in enumerate(shards, 1):
                    filename = f"model-{i:05d}-of-{len(shards):05d}.safetensors"
                    total += _write_shard(pending/filename, group, source, dtype_name, chunk_bytes,
                                          seed, expert_init_noise, new, stats)
                    weight_map.update({item["name"]: filename for item in group})
                index = {"metadata": {"total_size": total}, "weight_map": weight_map}
                (pending/"model.safetensors.index.json").write_text(json.dumps(index, indent=2)+"\n", encoding="utf8")
                cfg = sanitize_config_dict(new.to_dict())
                cfg["dtype"] = str(DTYPES[dtype_name]).removeprefix("torch.")
                (pending/"config.json").write_text(json.dumps(cfg, indent=2)+"\n", encoding="utf8")
                copy_remote_code(pending)
                for name in _AUX_JSON_FILES:
                    if (snap_dir/name).is_file():
                        write_clean_json(snap_dir/name, pending/name)
                if (snap_dir/"tokenizer_config.json").is_file():
                    write_clean_json(snap_dir/"tokenizer_config.json", pending/"tokenizer_config.json", kind="tokenizer_config")
                for file in _AUX_RAW_FILES:
                    if (snap_dir/file).is_file():
                        shutil.copyfile(snap_dir/file, pending/file)
                write_derived_card(pending/"README.md", how=card_how, config=cfg)
                receipt = {"source": str(src), "source_shards": files, "src_params": old_counts,
                           "dst_params": counts, "dtype": dtype_name, "chunk_limit_bytes": chunk_bytes,
                           "shard_target_bytes": shard_bytes, "seed": seed, "expert_init_noise": expert_init_noise,
                           "source_sha256": hashes, "source_snapshot_isolated": True, "tied_aliases": tied_aliases,
                           "tensor_accounting": [{k: v for k, v in item.items() if k != "shape"} for item in items],
                           **(extra_receipt or {}),
                           **stats}
                (pending/"growth.json").write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf8")
                problems = audit_release_json(pending)
                if problems:
                    raise ValueError(problems)
                pending.rename(dst)
        return receipt
    finally:
        snap_tmp.cleanup()


def stream_grow(src: Path, dst: Path, *, num_experts=5, top_k=2, engram_buckets=1835008,
                engram_dim=512, engram_heads=4, enable_engram=True,
                expert_intermediate_size: int | None = None,
                target_dtype: str | None = None,
                chunk_bytes=8*1024**2, shard_bytes=256*1024**2,
                seed=17, expert_init_noise=1e-3):
    _assert_no_link_or_reparse_chain(Path(src), label="source directory")
    src, dst = Path(src).resolve(strict=True), Path(dst).absolute()
    if dst.exists() or src == dst.resolve():
        raise ValueError("Choose a fresh destination distinct from the source")
    if isinstance(num_experts, bool) or num_experts < 2 or not 1 <= top_k <= num_experts:
        raise ValueError("Expected at least two experts and a valid top-k")
    if enable_engram and (engram_buckets < 1 or engram_dim < 1 or engram_heads < 1 or engram_dim % engram_heads):
        raise ValueError("Invalid Engram bucket, dimension or head configuration")
    if chunk_bytes < 4 or shard_bytes < 4 or not math.isfinite(expert_init_noise) or expert_init_noise < 0:
        raise ValueError("Chunk/shard sizes and initialization noise must be valid")
    if sys.byteorder != "little":
        raise ValueError("This streaming writer requires a little-endian host")
    old = OrreryConfig.from_pretrained(src, local_files_only=True)
    if old.num_experts != 1 or old.use_engram:
        raise ValueError("Streaming growth supports a dense core without an existing expert bank or Engram")
    if expert_intermediate_size is not None and not (1 <= expert_intermediate_size <= old.intermediate_size):
        raise ValueError(
            f"expert_intermediate_size ({expert_intermediate_size}) must be in [1, {old.intermediate_size}]"
        )
    config = old.to_dict()
    for key in ("num_hidden_layers", "transformers_version", "_name_or_path"):
        config.pop(key, None)
    config.update(num_experts=num_experts, num_experts_per_tok=top_k)
    if expert_intermediate_size is not None:
        config["shared_expert_intermediate_size"] = old.intermediate_size
        config["intermediate_size"] = expert_intermediate_size
    if enable_engram:
        config.update(use_engram=True, engram_num_buckets=engram_buckets, engram_dim=engram_dim,
                      engram_num_heads=engram_heads, engram_device="cpu")
    new = OrreryConfig(**config)
    return _execute_stream_write(
        src, dst, old, new,
        plan_fn=lambda o, n, sh, so: _plan(o, n, sh, so, enable_engram=enable_engram),
        chunk_bytes=chunk_bytes, shard_bytes=shard_bytes, seed=seed,
        expert_init_noise=expert_init_noise,
        target_dtype=target_dtype,
        card_how="Stream-grown from a dense coding checkpoint; new experts require training.",
        extra_receipt={
            "mode": "upcycle",
            "enable_engram": bool(enable_engram),
            "expert_intermediate_size": int(new.intermediate_size),
            "shared_expert_intermediate_size": int(new.shared_expert_intermediate_size),
        },
    )


def stream_append_experts(src: Path, dst: Path, *, num_experts: int,
                          chunk_bytes=8*1024**2, shard_bytes=256*1024**2,
                          seed=17, expert_init_noise=1e-3, warm_append=None):
    """Stream-append zero-down-proj experts onto an existing MoE (N -> M, M > N) in bounded RAM."""
    _assert_no_link_or_reparse_chain(Path(src), label="source directory")
    src, dst = Path(src).resolve(strict=True), Path(dst).absolute()
    if dst.exists() or src == dst.resolve():
        raise ValueError("Choose a fresh destination distinct from the source")
    if chunk_bytes < 4 or shard_bytes < 4 or not math.isfinite(expert_init_noise) or expert_init_noise < 0:
        raise ValueError("Chunk/shard sizes and initialization noise must be valid")
    if sys.byteorder != "little":
        raise ValueError("This streaming writer requires a little-endian host")
    old = OrreryConfig.from_pretrained(src, local_files_only=True)
    if old.num_experts <= 1:
        raise ValueError("stream_append_experts requires an existing MoE source (num_experts > 1)")
    if isinstance(num_experts, bool) or num_experts <= old.num_experts:
        raise ValueError(f"num_experts ({num_experts}) must exceed source num_experts ({old.num_experts})")
    config = old.to_dict()
    for key in ("num_hidden_layers", "transformers_version", "_name_or_path"):
        config.pop(key, None)
    config["num_experts"] = num_experts
    if config.get("warm_append_mode") is not None:
        if config.get("warm_append_progress", 0.0) != 1.0:
            raise ValueError("Finish the previous append first")
        for key in ("warm_append_mode", "warm_append_base", "warm_append_progress"):
            config.pop(key, None)
    if warm_append is not None:
        if warm_append not in ("A1", "A2"):
            raise ValueError("Warm append supports A1/A2")
        expert_init_noise = 0.0
        config.update(warm_append_mode=warm_append, warm_append_base=old.num_experts, warm_append_progress=0.0)
    new = OrreryConfig(**config)
    return _execute_stream_write(
        src, dst, old, new,
        plan_fn=_plan_append,
        chunk_bytes=chunk_bytes, shard_bytes=shard_bytes, seed=seed,
        expert_init_noise=expert_init_noise,
        card_how=(
            "Stream-appended new zero-down-proj experts onto an existing MoE; prior experts, shared_expert, "
            "and router[:N] preserved verbatim. Train appended experts (--train-expert-force-route) and "
            "calibrate the router before serving."
        ),
        extra_receipt={
            "mode": "append_experts",
            "source_experts": int(old.num_experts),
            "target_experts": int(new.num_experts),
            "warm_append_base": int(old.num_experts),
            "appended_expert_indices": list(range(old.num_experts, new.num_experts)),
            "expert_intermediate_size": int(new.intermediate_size),
            "shared_expert_intermediate_size": int(new.shared_expert_intermediate_size),
        },
    )


def stream_grow_depth(src: Path, dst: Path, *, num_layers: int,
                      chunk_bytes=8*1024**2, shard_bytes=256*1024**2,
                      seed=17, num_experts: int | None = None,
                      warm_append=None, expert_init_noise=0.0):
    """Stream-interleave zero-output identity blocks into a dense or MoE GQA trunk (L -> L', L' > L) in bounded RAM."""
    _assert_no_link_or_reparse_chain(Path(src), label="source directory")
    src, dst = Path(src).resolve(strict=True), Path(dst).absolute()
    if dst.exists() or src == dst.resolve():
        raise ValueError("Choose a fresh destination distinct from the source")
    if chunk_bytes < 4 or shard_bytes < 4:
        raise ValueError("Chunk/shard sizes must be valid")
    if sys.byteorder != "little":
        raise ValueError("This streaming writer requires a little-endian host")
    old = OrreryConfig.from_pretrained(src, local_files_only=True)
    if (
        old.num_prelude_layers
        or old.num_coda_layers
        or old.num_recursions != 1
        or getattr(old, "use_adaptive_loop", False)
        or getattr(old, "use_boundary_deliberation", False)
        or getattr(old, "unet_skips", False)
        or int(getattr(old, "value_embeds", 0) or 0) > 0
        or getattr(old, "use_value_residual", False)
        or getattr(old, "use_pkm_memory", False)
        or getattr(old, "use_key_ridge_vault", False)
        or getattr(old, "kv_short_conv", 0)
        or getattr(old, "attn_output_gate", False)
        or set(old.trunk_layer_types) != {"gqa"}
    ):
        raise ValueError(
            "stream_grow_depth requires an all-GQA trunk without prelude/coda, loops, skips, PKM, vault, or value_embeds"
        )
    if isinstance(num_layers, bool) or num_layers <= old.num_trunk_layers:
        raise ValueError(f"num_layers ({num_layers}) must exceed source num_trunk_layers ({old.num_trunk_layers})")
    config = old.to_dict()
    for key in ("num_hidden_layers", "transformers_version", "_name_or_path"):
        config.pop(key, None)
    config.update(
        num_trunk_layers=int(num_layers),
        trunk_layer_types=["gqa"] * int(num_layers),
    )
    joint = num_experts is not None
    if joint:
        if getattr(old, "use_hero_router", False):
            raise ValueError("Joint growth cannot preserve cross-layer HERO router logits")
        if (
            old.num_experts <= 1
            or isinstance(num_experts, bool)
            or not isinstance(num_experts, int)
            or num_experts <= old.num_experts
        ):
            raise ValueError("Joint growth requires an existing MoE and a larger expert count")
        if not math.isfinite(expert_init_noise) or expert_init_noise < 0:
            raise ValueError("Initialization noise must be finite and nonnegative")
        config["num_experts"] = int(num_experts)
        if config.get("warm_append_mode") is not None:
            if config.get("warm_append_progress", 0.0) != 1.0:
                raise ValueError("Finish the previous append first")
            for key in ("warm_append_mode", "warm_append_base", "warm_append_progress"):
                config.pop(key, None)
        if warm_append is not None:
            if warm_append not in ("A1", "A2"):
                raise ValueError("Warm append supports A1/A2")
            expert_init_noise = 0.0
            config.update(warm_append_mode=warm_append, warm_append_base=old.num_experts,
                          warm_append_progress=0.0)
    elif warm_append is not None:
        raise ValueError("warm_append requires joint expert append")
    layer_map = {index * int(num_layers) // old.num_trunk_layers: index for index in range(old.num_trunk_layers)}
    inserted = sorted(set(range(int(num_layers))) - set(layer_map))
    config["growth_layer_indices"] = inserted
    new = OrreryConfig(**config)
    append_receipt = {
        "source_experts": int(old.num_experts),
        "target_experts": int(new.num_experts),
        "warm_append_base": int(old.num_experts),
        "appended_expert_indices": list(range(old.num_experts, new.num_experts)),
        "expert_intermediate_size": int(new.intermediate_size),
        "shared_expert_intermediate_size": int(new.shared_expert_intermediate_size),
        "warm_append_mode": warm_append,
    } if joint else {}
    depth_receipt = {"source_layers": int(old.num_trunk_layers), "target_layers": int(num_layers),
                     "source_layer_for_target": {str(k): v for k, v in sorted(layer_map.items())},
                     "inserted_layer_indices": inserted}
    return _execute_stream_write(
        src, dst, old, new,
        plan_fn=_plan_grow_depth_append if joint else _plan_grow_depth,
        chunk_bytes=chunk_bytes, shard_bytes=shard_bytes, seed=seed,
        expert_init_noise=expert_init_noise if joint else 0.0,
        card_how=(
            "Joint depth and expert growth. Use single-process full tuning with --optimizer adamw, "
            "--growth-warmup-steps and --donor-lr-mult. Use --append-ramp-steps for warm append."
            if joint else
            "Stream depth-upcycled with zero-output identity blocks (o_proj=0, down_proj=0, value_lam=1.0); "
            "all existing layers, experts, routers, and ResFormer value_lam preserved bit-identically. "
            "Warm up inserted_layer_indices via --train-layers growth before unfreezing."
        ),
        extra_receipt={
            "mode": "grow_depth_append" if joint else "grow_depth",
            **depth_receipt,
            **append_receipt,
            "depth_growth": depth_receipt,
            **({"expert_append": append_receipt} if joint else {}),
        },
    )


def stream_upgrade_mhar(src: Path, dst: Path, *,
                        chunk_bytes=8*1024**2, shard_bytes=256*1024**2,
                        seed=17):
    """Stream-broadcast scalar (1,) ResFormer value_lam -> per-head (num_kv_heads,) MHAR (arXiv:2607.27230)."""
    _assert_no_link_or_reparse_chain(Path(src), label="source directory")
    src, dst = Path(src).resolve(strict=True), Path(dst).absolute()
    if dst.exists() or src == dst.resolve():
        raise ValueError("Choose a fresh destination distinct from the source")
    if chunk_bytes < 4 or shard_bytes < 4:
        raise ValueError("Chunk/shard sizes must be valid")
    if sys.byteorder != "little":
        raise ValueError("This streaming writer requires a little-endian host")
    old = OrreryConfig.from_pretrained(src, local_files_only=True)
    if not getattr(old, "attn_value_residual", False):
        raise ValueError("stream_upgrade_mhar requires attn_value_residual=True on the source checkpoint")
    if getattr(old, "attn_value_residual_per_head", False):
        raise ValueError("Source checkpoint already has attn_value_residual_per_head=True")
    config = old.to_dict()
    for key in ("num_hidden_layers", "transformers_version", "_name_or_path"):
        config.pop(key, None)
    config["attn_value_residual_per_head"] = True
    new = OrreryConfig(**config)
    return _execute_stream_write(
        src, dst, old, new,
        plan_fn=_plan_upgrade_mhar,
        chunk_bytes=chunk_bytes, shard_bytes=shard_bytes, seed=seed,
        expert_init_noise=0.0,
        card_how=(
            "Stream-upgraded ResFormer scalar value_lam (1,) -> per-head MHAR (num_kv_heads,) verbatim "
            "(0.0 step-0 logit difference)."
        ),
        extra_receipt={
            "mode": "upgrade_mhar",
            "num_kv_heads": int(new.num_key_value_heads),
        },
    )


def _verify_stream_parity(
    src: Path,
    dst: Path,
    *,
    device: str = "cpu",
    atol: float = 0.0,
    rtol: float = 0.0,
) -> dict:
    """Verify reloaded step-0 FP32 logit parity between source and streamed destination checkpoints."""
    src_cfg = OrreryConfig.from_pretrained(src, local_files_only=True)
    dst_cfg = OrreryConfig.from_pretrained(dst, local_files_only=True)
    if int(src_cfg.vocab_size) != int(dst_cfg.vocab_size):
        raise ValueError("Parity check requires matching vocabularies")
    vocab = int(src_cfg.vocab_size)
    max_pos = min(int(src_cfg.max_position_embeddings), int(dst_cfg.max_position_embeddings))
    raw_probes = ((1, 3, 5, 7), (1, 4, 6, 8, 10, 12, 14, 16), (1, 3, 9, 4, 8, 5, 7, 6, 11, 13, 15, 17))
    probes = tuple(tuple(tok % vocab for tok in seq[:max_pos]) for seq in raw_probes)
    target_device = torch.device(device)

    def _eval_one(ckpt_dir: Path) -> list[torch.Tensor]:
        model = OrreryForCausalLM.from_pretrained(
            ckpt_dir, local_files_only=True, dtype=torch.float32, disable_mmap=True
        )
        try:
            if getattr(model.config, "use_engram", False) and model.model.engram is not None:
                from orrery.train_lm import place_model_on_device
                place_model_on_device(model, target_device, "cpu")
            else:
                model.to(target_device)
            model.tie_weights()
            set_attention_backend(model, "math")
            model.eval()
            outs: list[torch.Tensor] = []
            with torch.inference_mode():
                for seq in probes:
                    ids = torch.tensor([seq], dtype=torch.long, device=target_device)
                    logits = model(input_ids=ids, use_cache=False, return_logits=True).logits
                    outs.append(logits.detach().float().cpu().clone())
            return outs
        finally:
            del model

    before = _eval_one(src)
    after = _eval_one(dst)
    max_diff = 0.0
    exact_equal = True
    for left, right in zip(before, after, strict=True):
        if left.shape != right.shape or not (torch.isfinite(left).all() and torch.isfinite(right).all()):
            raise ValueError("Parity check produced incompatible or nonfinite logits")
        diff = float((left - right).abs().max().item())
        max_diff = max(max_diff, diff)
        exact_equal = exact_equal and bool(torch.equal(left, right))
        if not torch.allclose(left, right, atol=atol, rtol=rtol):
            raise ValueError(
                f"Parity verification failed (max_abs_diff={diff:.6g}, atol={atol}, rtol={rtol})"
            )
    return {
        "passed": True,
        "exact_equal": exact_equal,
        "max_abs_diff": max_diff,
        "src_use_hero_router": bool(getattr(src_cfg, "use_hero_router", False)),
        "dst_use_hero_router": bool(getattr(dst_cfg, "use_hero_router", False)),
    }


def stream_upgrade_hero_router(
    src: Path,
    dst: Path,
    *,
    chunk_bytes: int = 8 * 1024**2,
    shard_bytes: int | None = None,
    shard_mib: float | None = None,
    seed: int = 17,
    verify_parity: bool = False,
    parity_device: str = "cpu",
):
    """Stream-add zero-initialized FP32 hero_alpha [num_experts] onto an existing MoE (0.0 step-0 logit diff)."""
    _assert_no_link_or_reparse_chain(Path(src), label="source directory")
    src, dst = Path(src).resolve(strict=True), Path(dst).absolute()
    if dst.exists() or src == dst.resolve():
        raise ValueError("Choose a fresh destination distinct from the source")
    if shard_bytes is None:
        shard_bytes = round((256 if shard_mib is None else shard_mib) * 1024**2)
    elif shard_mib is not None:
        raise ValueError("Specify at most one of shard_bytes or shard_mib")
    if chunk_bytes < 4 or shard_bytes < 4:
        raise ValueError("Chunk/shard sizes must be valid")
    if sys.byteorder != "little":
        raise ValueError("This streaming writer requires a little-endian host")
    old = OrreryConfig.from_pretrained(src, local_files_only=True)
    if int(getattr(old, "num_experts", 1)) <= 1:
        raise ValueError("stream_upgrade_hero_router requires an existing MoE checkpoint (num_experts > 1)")
    if bool(getattr(old, "use_hero_router", False)):
        raise ValueError("Source checkpoint already has use_hero_router=True")
    config = old.to_dict()
    for key in ("num_hidden_layers", "transformers_version", "_name_or_path"):
        config.pop(key, None)
    config["use_hero_router"] = True
    new = OrreryConfig(**config)
    new.use_hero_router = True
    routed_blocks = int(new.num_prelude_layers + new.num_trunk_layers + new.num_coda_layers)
    receipt = _execute_stream_write(
        src,
        dst,
        old,
        new,
        plan_fn=_plan_upgrade_hero_router,
        chunk_bytes=chunk_bytes,
        shard_bytes=shard_bytes,
        seed=seed,
        expert_init_noise=0.0,
        card_how=(
            "Stream-upgraded MoE checkpoint with zero-initialized FP32 hero_alpha [num_experts] "
            "on every MoE block (0.0 step-0 logit difference)."
        ),
        extra_receipt={
            "mode": "hero_router_upgrade",
            "num_experts": int(new.num_experts),
            "routed_blocks": routed_blocks,
        },
    )
    if verify_parity:
        receipt["parity"] = _verify_stream_parity(src, dst, device=parity_device)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--dst", type=Path, required=True)
    parser.add_argument("--num-experts", type=int, default=5)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--append-experts", action="store_true",
                        help="Stream-append zero-down-proj experts onto an existing MoE (N -> M, M > N)")
    parser.add_argument("--grow-depth", type=int, default=None,
                        help="Stream-interleave zero-output identity blocks into a dense or MoE GQA trunk (target layer count)")
    parser.add_argument("--upgrade-mhar", action="store_true",
                        help="Stream-broadcast scalar (1,) ResFormer value_lam -> per-head (num_kv_heads,) MHAR")
    parser.add_argument("--upgrade-hero-router", action="store_true",
                        help="Stream-add zero-initialized FP32 hero_alpha [num_experts] onto an existing MoE")
    parser.add_argument("--verify-parity", action="store_true",
                        help="Verify step-0 CPU FP32 logit parity between --src and --dst after streaming")
    parser.add_argument("--no-engram", action="store_true",
                        help="Upcycle dense -> MoE without attaching Engram (clean glm4moe GGUF export)")
    parser.add_argument("--expert-intermediate-size", type=int, default=None,
                        help="Optional narrower routed expert FFN width when upcycling dense -> MoE")
    parser.add_argument("--dtype", choices=("preserve", "bf16", "f16", "f32"), default="preserve",
                        help="Optional output dtype for 2-D projections (preserves FP32 value_lam, norms, router, embeddings)")
    parser.add_argument("--engram-buckets", type=int, default=1835008)
    parser.add_argument("--engram-dim", type=int, default=512)
    parser.add_argument("--engram-heads", type=int, default=4)
    parser.add_argument("--chunk-mib", type=int, default=8)
    parser.add_argument("--shard-mib", type=int, default=256)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--expert-init-noise", type=float, default=1e-3)
    parser.add_argument("--warm-append", choices=("A1", "A2"), help="Zero-noise append with donor-width initial routing")
    args = parser.parse_args(argv)
    if args.warm_append and not args.append_experts:
        parser.error("--warm-append requires --append-experts")
    selected_modes = (
        int(bool(args.append_experts))
        + int(args.grow_depth is not None and not args.append_experts)
        + int(bool(args.upgrade_mhar))
        + int(bool(args.upgrade_hero_router))
    )
    if selected_modes > 1:
        parser.error("Choose growth (depth and/or append), --upgrade-mhar, or --upgrade-hero-router")
    if args.grow_depth is not None:
        if args.expert_intermediate_size is not None or args.dtype != "preserve":
            parser.error("--expert-intermediate-size and --dtype cannot be used with --grow-depth")
        if args.verify_parity and args.append_experts and args.warm_append is None:
            parser.error("--verify-parity for expert append requires --warm-append")
        result = stream_grow_depth(
            args.src, args.dst, num_layers=args.grow_depth,
            chunk_bytes=args.chunk_mib*1024**2, shard_bytes=args.shard_mib*1024**2,
            seed=args.seed,
            num_experts=args.num_experts if args.append_experts else None,
            warm_append=args.warm_append, expert_init_noise=args.expert_init_noise,
        )
        if args.verify_parity:
            result["parity"] = _verify_stream_parity(args.src, args.dst, device="cpu")
    elif args.upgrade_mhar:
        if args.expert_intermediate_size is not None or args.dtype != "preserve":
            parser.error("--expert-intermediate-size and --dtype cannot be used with --upgrade-mhar")
        result = stream_upgrade_mhar(
            args.src, args.dst,
            chunk_bytes=args.chunk_mib*1024**2, shard_bytes=args.shard_mib*1024**2,
            seed=args.seed,
        )
        if args.verify_parity:
            result["parity"] = _verify_stream_parity(args.src, args.dst, device="cpu")
    elif args.upgrade_hero_router:
        if args.expert_intermediate_size is not None or args.dtype != "preserve":
            parser.error("--expert-intermediate-size and --dtype cannot be used with --upgrade-hero-router")
        result = stream_upgrade_hero_router(
            args.src, args.dst,
            chunk_bytes=args.chunk_mib*1024**2, shard_bytes=args.shard_mib*1024**2,
            seed=args.seed, verify_parity=args.verify_parity,
        )
    elif args.append_experts:
        if args.expert_intermediate_size is not None:
            parser.error("--expert-intermediate-size cannot be used with --append-experts")
        if args.dtype != "preserve":
            parser.error("--dtype cannot be used with --append-experts (preserves source tensor dtypes)")
        if args.verify_parity and args.warm_append is None:
            parser.error("--verify-parity for expert append requires --warm-append")
        result = stream_append_experts(
            args.src, args.dst, num_experts=args.num_experts,
            chunk_bytes=args.chunk_mib*1024**2, shard_bytes=args.shard_mib*1024**2,
            seed=args.seed, warm_append=args.warm_append, expert_init_noise=args.expert_init_noise,
        )
        if args.verify_parity:
            result["parity"] = _verify_stream_parity(args.src, args.dst, device="cpu")
    else:
        dt_map = {"preserve": None, "bf16": "BF16", "f16": "F16", "f32": "F32"}
        result = stream_grow(
            args.src, args.dst, num_experts=args.num_experts, top_k=args.top_k,
            engram_buckets=args.engram_buckets, engram_dim=args.engram_dim,
            engram_heads=args.engram_heads, enable_engram=not args.no_engram,
            expert_intermediate_size=args.expert_intermediate_size,
            target_dtype=dt_map[args.dtype],
            chunk_bytes=args.chunk_mib*1024**2, shard_bytes=args.shard_mib*1024**2,
            seed=args.seed, expert_init_noise=args.expert_init_noise,
        )
        if args.verify_parity:
            atol = 1e-2 if args.dtype in ("bf16", "f16") else 0.0
            rtol = 1e-2 if args.dtype in ("bf16", "f16") else 0.0
            result["parity"] = _verify_stream_parity(args.src, args.dst, device="cpu", atol=atol, rtol=rtol)
    summary = {key: result[key] for key in ("src_params", "dst_params", "max_chunk_bytes", "chunks_written")}
    if "parity" in result:
        summary["parity"] = result["parity"]
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
