"""Zero-sync FlexOlmo / Branch-Train-Mix expert merger (lazy safetensors streaming).

Takes a base Orrery checkpoint (`num_experts > 1`) plus one or more independently
trained expert checkpoints (e.g., Expert 0 trained on Main RTX 5070 Ti, Expert 1
trained on Node1 RX 9060 XT with 0 bytes of cross-node traffic during training) and
assembles them into a single unified Hugging Face safetensors model directory.

Uses `safetensors.safe_open` lazy slicing so ONLY the target `.experts.<idx>.*`
tensors are kept from each branch checkpoint (avoiding instantiating N full models
in RAM — cuts 1.125B merge peak RAM by ~3x and runtime from ~193s to seconds).
Each branch's non-expert tensors are additionally streamed once, one tensor at a time,
and compared against the base: a branch that does not share the base's frozen core is refused.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import argparse
import json
import math
import os
import secrets
import shutil
import struct
from pathlib import Path
from typing import Any, Callable, Iterator

import torch
from safetensors import safe_open
from safetensors.torch import save_file

import sys
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from orrery.release_hygiene import copy_remote_code, sanitize_config_dict, write_clean_json, write_derived_card
from orrery.stream_grow_coder import DTYPES, SIZES, _slabs


def _clean_key(key: str) -> str:
    return key.replace("._orig_mod.", ".").removeprefix("_orig_mod.")


def _stream_checkpoint_tensors(ckpt_dir: Path, keep: Callable[[str], bool]) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield `(clean_key, tensor)` for every tensor whose clean key passes `keep`, one at a time."""
    index_path = ckpt_dir / "model.safetensors.index.json"
    single_st = ckpt_dir / "model.safetensors"
    single_bin = ckpt_dir / "pytorch_model.bin"

    if index_path.is_file():
        idx = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map: dict[str, str] = idx["weight_map"]
        by_shard: dict[str, list[str]] = {}
        for raw_key, shard_name in weight_map.items():
            if keep(_clean_key(raw_key)):
                by_shard.setdefault(shard_name, []).append(raw_key)
        import stat as _stat

        root_base = os.path.realpath(str(ckpt_dir))
        root_prefix = root_base if root_base.endswith(os.sep) else (root_base + os.sep)
        reparse_flag = getattr(_stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
        for shard_name, keys in by_shard.items():
            if not isinstance(shard_name, str) or shard_name in ("", ".", "..") or any(
                ch in shard_name for ch in ("/", "\\", ":", "\x00")
            ):
                raise ValueError(f"Unsafe shard name: {shard_name!r}")
            raw_shard = os.path.join(root_base, shard_name)
            st = os.lstat(raw_shard)
            if _stat.S_ISLNK(st.st_mode) or bool(getattr(st, "st_file_attributes", 0) & reparse_flag):
                raise ValueError(f"Refusing symlink/reparse shard: {shard_name!r}")
            shard_str = os.path.realpath(raw_shard)
            if (
                not shard_str.startswith(root_prefix)
                or not os.path.normcase(shard_str).startswith(os.path.normcase(root_prefix))
                or os.path.normcase(os.path.dirname(shard_str)) != os.path.normcase(root_base)
            ):
                raise ValueError(f"Shard resolves outside {root_base}: {shard_name!r}")
            with safe_open(shard_str, framework="pt", device="cpu", backend="pread") as f:
                for raw_key in keys:
                    yield _clean_key(raw_key), f.get_tensor(raw_key).contiguous()
        return

    if single_st.is_file():
        with safe_open(str(single_st), framework="pt", device="cpu", backend="pread") as f:
            for raw_key in f.keys():
                clean = _clean_key(raw_key)
                if keep(clean):
                    yield clean, f.get_tensor(raw_key).contiguous()
        return

    if single_bin.is_file():
        raw_sd: dict[str, torch.Tensor] = torch.load(single_bin, map_location="cpu", weights_only=True)
        for raw_key, tensor in raw_sd.items():
            clean = _clean_key(raw_key)
            if keep(clean):
                yield clean, tensor.contiguous()
        return

    raise FileNotFoundError(
        f"No model.safetensors, model.safetensors.index.json, or pytorch_model.bin found in {ckpt_dir}"
    )


def _iter_checkpoint_tensors(ckpt_dir: Path, needle: str | None = None) -> dict[str, torch.Tensor]:
    """Read all (or needle-filtered) tensors lazily from safetensors or .bin checkpoints."""
    return dict(_stream_checkpoint_tensors(ckpt_dir, lambda k: needle is None or needle in k))


def _is_expert_key(key: str) -> bool:
    return ".experts." in key


def _check_branch_shares_core(
    base_tensors: dict[str, torch.Tensor],
    expert_idx: int,
    ckpt_dir: Path,
    *,
    tie_word_embeddings: bool = True,
) -> None:
    """Refuse a branch whose non-expert tensors differ from the base checkpoint.

    Branches are trained with everything except their own expert frozen, so router, shared expert,
    attention, embeddings and Engram must be bit-identical to the base. A branch that moved any of
    them trained its expert against a different core, and splicing that expert into the base core
    gives a model nobody trained or evaluated. Reads one branch tensor at a time (host RAM stays at
    the base checkpoint plus one tensor).
    """
    seen: set[str] = set()
    differing: list[str] = []
    for key, tensor in _stream_checkpoint_tensors(ckpt_dir, lambda k: not _is_expert_key(k)):
        seen.add(key)
        base_t = base_tensors.get(key)
        if base_t is None and tie_word_embeddings and key == "lm_head.weight":
            # Tied checkpoints saved via safetensors omit lm_head.weight, whereas .bin/state_dict
            # checkpoints include it pointing at the same values as embed_tokens.weight.
            base_t = base_tensors.get("model.embed_tokens.weight")
        if base_t is None:
            differing.append(f"{key} (absent from base)")
            continue
        if tensor.shape != base_t.shape:
            differing.append(f"{key} (shape {tuple(tensor.shape)} vs base {tuple(base_t.shape)})")
            continue
        same = (
            torch.equal(tensor, base_t)
            if tensor.dtype == base_t.dtype
            # A branch saved in a narrower dtype matches when the base rounds to the same values
            else torch.equal(tensor, base_t.to(dtype=tensor.dtype)) or torch.equal(tensor.to(dtype=base_t.dtype), base_t)
        )
        if not same:
            differing.append(key)
    # A tied `lm_head.weight` may be written by one save path and omitted by another; when
    # embeddings are untied, `lm_head.weight` is an independent core parameter and must match.
    missing = [
        k
        for k in base_tensors
        if not _is_expert_key(k) and k not in seen and not (tie_word_embeddings and k == "lm_head.weight")
    ]
    differing.extend(f"{k} (absent from branch)" for k in missing)
    if differing:
        raise ValueError(
            f"Branch checkpoint {ckpt_dir} for expert {expert_idx} does not share the base checkpoint's "
            f"frozen core: {len(differing)} non-expert tensor(s) differ (first: {differing[:5]}). "
            "Expert branches must be trained from this base with everything but their expert frozen."
        )


def _open_safetensors_views(ckpt_dir: Path, stack: ExitStack) -> dict[str, tuple[Any, tuple[int, ...], str]]:
    """Open lazy safe_open slice views keyed by clean tensor name without loading weights into RAM."""
    index_path = ckpt_dir / "model.safetensors.index.json"
    single_st = ckpt_dir / "model.safetensors"
    if index_path.is_file():
        idx = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map: dict[str, str] = idx["weight_map"]
        files = sorted(set(weight_map.values()))
    elif single_st.is_file():
        weight_map, files = None, ["model.safetensors"]
    else:
        return {}
    import stat as _stat

    root_base = os.path.realpath(str(ckpt_dir))
    root_prefix = root_base if root_base.endswith(os.sep) else (root_base + os.sep)
    reparse_flag = getattr(_stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
    views: dict[str, tuple[Any, tuple[int, ...], str]] = {}
    for shard_name in files:
        if not isinstance(shard_name, str) or shard_name in ("", ".", "..") or any(
            ch in shard_name for ch in ("/", "\\", ":", "\x00")
        ):
            raise ValueError(f"Unsafe shard name: {shard_name!r}")
        raw_shard = os.path.join(root_base, shard_name)
        st = os.lstat(raw_shard)
        if _stat.S_ISLNK(st.st_mode) or bool(getattr(st, "st_file_attributes", 0) & reparse_flag):
            raise ValueError(f"Refusing symlink/reparse shard: {shard_name!r}")
        shard_str = os.path.realpath(raw_shard)
        if (
            not shard_str.startswith(root_prefix)
            or not os.path.normcase(shard_str).startswith(os.path.normcase(root_prefix))
            or os.path.normcase(os.path.dirname(shard_str)) != os.path.normcase(root_base)
        ):
            raise ValueError(f"Shard resolves outside {root_base}: {shard_name!r}")
        reader = stack.enter_context(safe_open(shard_str, framework="pt", device="cpu", backend="pread"))
        for raw_key in reader.keys():
            clean = _clean_key(raw_key)
            if clean in views:
                raise ValueError(f"Duplicate tensor {clean!r} in {ckpt_dir}")
            if weight_map is not None and weight_map.get(raw_key) != shard_name:
                raise ValueError(f"Index mismatch for tensor {raw_key!r} in {ckpt_dir}")
            view = reader.get_slice(raw_key)
            views[clean] = (view, tuple(view.get_shape()), view.get_dtype())
    return views


def _views_equal(
    left_view: Any,
    left_shape: tuple[int, ...],
    left_dtype: str,
    right_view: Any,
    right_shape: tuple[int, ...],
    right_dtype: str,
    chunk_bytes: int,
) -> bool:
    if left_shape != right_shape:
        return False
    elem_bytes = max(SIZES.get(left_dtype, 4), SIZES.get(right_dtype, 4))
    max_elems = max(1, chunk_bytes // elem_bytes)
    for sel, _ in _slabs(left_shape, max_elems):
        a = left_view[sel]
        b = right_view[sel]
        if a.dtype == b.dtype:
            same = torch.equal(a, b)
        else:
            same = torch.equal(b, a.to(dtype=b.dtype)) or torch.equal(b.to(dtype=a.dtype), a)
        if not same:
            return False
    return True


def _write_streaming_safetensors_shard(
    out_file: Path,
    entries: list[tuple[str, tuple[Any, tuple[int, ...], str], str]],
    target_dtype: str | None,
    chunk_bytes: int,
) -> int:
    offset, header = 0, {"__metadata__": {"format": "pt"}}
    resolved: list[tuple[str, Any, tuple[int, ...], str, str]] = []
    for name, (view, shape, src_dtype), out_dt_name in entries:
        if out_dt_name not in DTYPES:
            raise ValueError(f"Unsupported tensor dtype {out_dt_name!r} for {name!r}")
        length = math.prod(shape) * SIZES[out_dt_name]
        header[name] = {"dtype": out_dt_name, "shape": list(shape), "data_offsets": [offset, offset + length]}
        offset += length
        resolved.append((name, view, shape, src_dtype, out_dt_name))
    encoded = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    encoded += b" " * (-len(encoded) % 8)
    with out_file.open("xb") as f:
        f.write(struct.pack("<Q", len(encoded)))
        f.write(encoded)
        for _name, view, shape, _src_dt, out_dt_name in resolved:
            out_torch_dt = DTYPES[out_dt_name]
            out_elem_sz = SIZES[out_dt_name]
            max_elems = max(1, chunk_bytes // out_elem_sz)
            for sel, _ in _slabs(shape, max_elems):
                slab = view[sel]
                if slab.dtype != out_torch_dt:
                    slab = slab.to(dtype=out_torch_dt)
                slab = slab.contiguous()
                f.write(memoryview(slab.reshape(-1).view(torch.uint8).numpy()))
        f.flush()
        os.fsync(f.fileno())
    return offset


@contextmanager
def _new_merge_stage(parent: Path):
    pending = parent / f".orrery-merge-{os.getpid()}-{secrets.token_hex(8)}"
    pending.mkdir(mode=0o700 if os.name == "posix" else 0o777)
    try:
        yield pending
    finally:
        if pending.exists():
            shutil.rmtree(pending)


def _publish_staged_merge(pending: Path, output_dir: Path) -> None:
    """Publish only a complete, flushed merge directory; never fill an existing destination piecemeal."""
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    for artifact in pending.iterdir():
        if artifact.is_file():
            with artifact.open("r+b") as fh:
                os.fsync(fh.fileno())
    if os.name == "posix":
        fd = os.open(pending, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"Output directory appeared during merge: {output_dir}")
    pending.rename(output_dir)


def _check_branch_shares_core_streaming(
    base_views: dict[str, tuple[Any, tuple[int, ...], str]],
    expert_idx: int,
    ckpt_dir: Path,
    *,
    tie_word_embeddings: bool = True,
    chunk_bytes: int = 8 * 1024 * 1024,
) -> None:
    """Streaming equivalent of _check_branch_shares_core (bounded <= chunk_bytes host RAM)."""
    seen: set[str] = set()
    differing: list[str] = []
    with ExitStack() as stack:
        branch_views = _open_safetensors_views(ckpt_dir, stack)
        if not branch_views:
            # Legacy .bin branch checkpoint fallback
            for key, tensor in _stream_checkpoint_tensors(ckpt_dir, lambda k: not _is_expert_key(k)):
                seen.add(key)
                base_entry = base_views.get(key)
                if base_entry is None and tie_word_embeddings and key == "lm_head.weight":
                    base_entry = base_views.get("model.embed_tokens.weight")
                if base_entry is None:
                    differing.append(f"{key} (absent from base)")
                    continue
                bv, bs, bd = base_entry
                if tuple(tensor.shape) != bs:
                    differing.append(f"{key} (shape {tuple(tensor.shape)} vs base {bs})")
                    continue
                t_dt = {torch.float32: "F32", torch.float16: "F16", torch.bfloat16: "BF16"}.get(tensor.dtype, "")
                if not _views_equal(bv, bs, bd, tensor, tuple(tensor.shape), t_dt, chunk_bytes):
                    differing.append(key)
        else:
            for key, (tv, ts, td) in branch_views.items():
                if _is_expert_key(key):
                    continue
                seen.add(key)
                base_entry = base_views.get(key)
                if base_entry is None and tie_word_embeddings and key == "lm_head.weight":
                    base_entry = base_views.get("model.embed_tokens.weight")
                if base_entry is None:
                    differing.append(f"{key} (absent from base)")
                    continue
                bv, bs, bd = base_entry
                if ts != bs:
                    differing.append(f"{key} (shape {ts} vs base {bs})")
                    continue
                if not _views_equal(bv, bs, bd, tv, ts, td, chunk_bytes):
                    differing.append(key)
    missing = [
        k
        for k in base_views
        if not _is_expert_key(k) and k not in seen and not (tie_word_embeddings and k == "lm_head.weight")
    ]
    differing.extend(f"{k} (absent from branch)" for k in missing)
    if differing:
        raise ValueError(
            f"Branch checkpoint {ckpt_dir} for expert {expert_idx} does not share the base checkpoint's "
            f"frozen core: {len(differing)} non-expert tensor(s) differ (first: {differing[:5]}). "
            "Expert branches must be trained from this base with everything but their expert frozen."
        )


def merge_experts(
    base_dir: Path,
    expert_specs: list[tuple[int, Path]],
    output_dir: Path,
    *,
    dtype: str | None = None,
    shard_bytes: int | None = None,
    chunk_bytes: int = 8 * 1024 * 1024,
) -> dict[str, Any]:
    """Lazily splice `experts.<idx>.*` tensors from each specialized checkpoint into base_dir.

    Never instantiates `OrreryForCausalLM` objects; when base and branches are safetensors,
    streams both verification and output shard writing with bounded `chunk_bytes` host RAM
    (safe for 12x1 / 16x1 FlexOlmo MoEs on 31 GB workstations).
    """
    base_dir = Path(base_dir)
    output_dir = Path(output_dir)
    out_resolved = output_dir.resolve()
    if out_resolved == base_dir.resolve():
        raise ValueError(f"output_dir must be different from base_dir (both resolve to {out_resolved})")
    for _, ckpt_dir in expert_specs:
        if out_resolved == Path(ckpt_dir).resolve():
            raise ValueError(f"output_dir must not overwrite branch checkpoint {ckpt_dir}")

    cfg_path = base_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in base checkpoint {base_dir}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    num_experts = int(cfg.get("num_experts", 1))
    if num_experts <= 1:
        raise ValueError(f"Base checkpoint must have num_experts > 1, got {num_experts}")
    tie_word_embeddings = bool(cfg.get("tie_word_embeddings", True))

    seen_indices: set[int] = set()
    for expert_idx, _ in expert_specs:
        if not (0 <= expert_idx < num_experts):
            raise ValueError(f"expert_idx={expert_idx} out of range [0, {num_experts})")
        if expert_idx in seen_indices:
            raise ValueError(f"Duplicate expert_idx={expert_idx} in expert_specs")
        seen_indices.add(expert_idx)

    dt_map = {
        "f32": ("F32", torch.float32, "float32"),
        "fp32": ("F32", torch.float32, "float32"),
        "bf16": ("BF16", torch.bfloat16, "bfloat16"),
        "f16": ("F16", torch.float16, "float16"),
    }
    target_dt_name: str | None = None
    target_dt: torch.dtype | None = None
    cfg_dtype_name: str | None = None
    if dtype is not None:
        if dtype.lower() not in dt_map:
            raise ValueError(f"Unsupported dtype={dtype!r} (expected one of {sorted(dt_map)})")
        target_dt_name, target_dt, cfg_dtype_name = dt_map[dtype.lower()]

    def _finish_metadata(target_dir: Path) -> None:
        copy_remote_code(target_dir)
        out_cfg = sanitize_config_dict(cfg)
        if cfg_dtype_name is not None:
            out_cfg["dtype"] = cfg_dtype_name
            if "torch_dtype" in out_cfg:
                out_cfg["torch_dtype"] = cfg_dtype_name
        (target_dir / "config.json").write_text(json.dumps(out_cfg, indent=2) + "\n", encoding="utf-8")
        for fname in ("generation_config.json", "tokenizer_build.json", "special_tokens_map.json"):
            if (base_dir / fname).exists():
                write_clean_json(base_dir / fname, target_dir / fname)
        if (base_dir / "tokenizer.json").exists():
            shutil.copy2(base_dir / "tokenizer.json", target_dir / "tokenizer.json")
        if (base_dir / "tokenizer_config.json").exists():
            write_clean_json(base_dir / "tokenizer_config.json", target_dir / "tokenizer_config.json", kind="tokenizer_config")
        write_derived_card(
            target_dir / "README.md",
            how=f"Merged from a base checkpoint with {len(expert_specs)} expert(s) by `orrery/merge_experts.py`.",
            config=out_cfg,
        )

    # Bounded-RAM streaming fast path when base checkpoint is safetensors
    with ExitStack() as stack:
        base_views = _open_safetensors_views(base_dir, stack)
        if base_views:
            override_views: dict[str, tuple[Any, tuple[int, ...], str]] = {}
            branch_bin_fallback: dict[str, torch.Tensor] = {}
            replaced_tensors = 0
            for expert_idx, ckpt_dir_raw in expert_specs:
                ckpt_dir = Path(ckpt_dir_raw)
                needle = f".experts.{expert_idx}."
                expected_keys = {k for k in base_views if needle in k}
                b_views = _open_safetensors_views(ckpt_dir, stack)
                if b_views:
                    got_keys = {k for k in b_views if needle in k}
                    if not got_keys:
                        raise ValueError(f"No parameters matching '{needle}' found in {ckpt_dir}")
                    unexpected = sorted(got_keys - set(base_views))
                    if unexpected:
                        raise ValueError(f"Branch checkpoint contains unexpected expert key(s) absent from base: {unexpected[:5]}")
                    missing_exp = sorted(expected_keys - got_keys)
                    if missing_exp:
                        raise ValueError(
                            f"Branch checkpoint {ckpt_dir} for expert {expert_idx} is missing {len(missing_exp)} "
                            f"expected expert tensor(s) (first: {missing_exp[:5]})."
                        )
                    for k in got_keys:
                        bs = base_views[k][1]
                        ts = b_views[k][1]
                        if ts != bs:
                            raise ValueError(f"Shape mismatch for {k!r}: base={bs} vs branch={ts}")
                        override_views[k] = b_views[k]
                    replaced_tensors += len(got_keys)
                else:
                    branch_tensors = _iter_checkpoint_tensors(ckpt_dir, needle=needle)
                    if not branch_tensors:
                        raise ValueError(f"No parameters matching '{needle}' found in {ckpt_dir}")
                    got_keys = set(branch_tensors.keys())
                    unexpected = sorted(got_keys - set(base_views))
                    if unexpected:
                        raise ValueError(f"Branch checkpoint contains unexpected expert key(s) absent from base: {unexpected[:5]}")
                    missing_exp = sorted(expected_keys - got_keys)
                    if missing_exp:
                        raise ValueError(
                            f"Branch checkpoint {ckpt_dir} for expert {expert_idx} is missing {len(missing_exp)} "
                            f"expected expert tensor(s) (first: {missing_exp[:5]})."
                        )
                    for k, tensor in branch_tensors.items():
                        bs = base_views[k][1]
                        if tuple(tensor.shape) != bs:
                            raise ValueError(f"Shape mismatch for {k!r}: base={bs} vs branch={tuple(tensor.shape)}")
                        branch_bin_fallback[k] = tensor
                    replaced_tensors += len(got_keys)

            for expert_idx, ckpt_dir_raw in expert_specs:
                _check_branch_shares_core_streaming(
                    base_views, expert_idx, Path(ckpt_dir_raw),
                    tie_word_embeddings=tie_word_embeddings, chunk_bytes=chunk_bytes,
                )

            plan_entries: list[tuple[str, tuple[Any, tuple[int, ...], str], str]] = []
            for key, base_entry in base_views.items():
                if tie_word_embeddings and key == "lm_head.weight" and "model.embed_tokens.weight" in base_views:
                    continue
                if key in override_views:
                    src_entry = override_views[key]
                    out_dt_name = target_dt_name or base_entry[2]
                    plan_entries.append((key, src_entry, out_dt_name))
                elif key in branch_bin_fallback:
                    tensor = branch_bin_fallback[key]
                    t_dt = {torch.float32: "F32", torch.float16: "F16", torch.bfloat16: "BF16"}.get(tensor.dtype, base_entry[2])
                    out_dt_name = target_dt_name or base_entry[2]
                    plan_entries.append((key, (tensor, tuple(tensor.shape), t_dt), out_dt_name))
                else:
                    out_dt_name = target_dt_name or base_entry[2]
                    plan_entries.append((key, base_entry, out_dt_name))

            shards: list[list[tuple[str, tuple[Any, tuple[int, ...], str], str]]] = []
            if shard_bytes and shard_bytes > 0:
                current: list[tuple[str, tuple[Any, tuple[int, ...], str], str]] = []
                cur_size = 0
                for entry in plan_entries:
                    length = math.prod(entry[1][1]) * SIZES[entry[2]]
                    if current and cur_size + length > shard_bytes:
                        shards.append(current)
                        current, cur_size = [], 0
                    current.append(entry)
                    cur_size += length
                if current:
                    shards.append(current)
            else:
                shards.append(plan_entries)

            output_dir.parent.mkdir(parents=True, exist_ok=True)
            with _new_merge_stage(output_dir.parent) as pending:
                if len(shards) == 1:
                    _write_streaming_safetensors_shard(pending / "model.safetensors", shards[0], target_dt_name, chunk_bytes)
                else:
                    weight_map: dict[str, str] = {}
                    total_bytes = 0
                    for i, group in enumerate(shards, 1):
                        fname = f"model-{i:05d}-of-{len(shards):05d}.safetensors"
                        total_bytes += _write_streaming_safetensors_shard(pending / fname, group, target_dt_name, chunk_bytes)
                        for name, _entry, _dt in group:
                            weight_map[name] = fname
                    (pending / "model.safetensors.index.json").write_text(
                        json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": weight_map}, indent=2) + "\n",
                        encoding="utf-8",
                    )
                _finish_metadata(pending)
                _publish_staged_merge(pending, output_dir)

            return {
                "merged_experts": len(expert_specs),
                "replaced_tensors": replaced_tensors,
                "total_tensors": len(plan_entries),
            }

    # Legacy pytorch_model.bin base fallback
    branch_overrides: dict[str, torch.Tensor] = {}
    branch_keys_by_expert: dict[int, tuple[Path, set[str]]] = {}
    replaced_tensors = 0
    for expert_idx, ckpt_dir in expert_specs:
        needle = f".experts.{expert_idx}."
        branch_tensors = _iter_checkpoint_tensors(Path(ckpt_dir), needle=needle)
        if not branch_tensors:
            raise ValueError(f"No parameters matching '{needle}' found in {ckpt_dir}")
        branch_keys_by_expert[expert_idx] = (Path(ckpt_dir), set(branch_tensors.keys()))
        branch_overrides.update(branch_tensors)
        replaced_tensors += len(branch_tensors)

    base_tensors = _iter_checkpoint_tensors(base_dir, needle=None)
    missing = [k for k in branch_overrides if k not in base_tensors]
    if missing:
        raise ValueError(f"Branch checkpoint contains unexpected expert key(s) absent from base: {missing[:5]}")
    for expert_idx, (ckpt_dir, got_keys) in branch_keys_by_expert.items():
        needle = f".experts.{expert_idx}."
        expected_keys = {k for k in base_tensors if needle in k}
        missing_exp = sorted(expected_keys - got_keys)
        if missing_exp:
            raise ValueError(
                f"Branch checkpoint {ckpt_dir} for expert {expert_idx} is missing {len(missing_exp)} "
                f"expected expert tensor(s) (first: {missing_exp[:5]})."
            )

    for expert_idx, ckpt_dir in expert_specs:
        _check_branch_shares_core(
            base_tensors,
            expert_idx,
            Path(ckpt_dir),
            tie_word_embeddings=tie_word_embeddings,
        )

    for name, tensor in branch_overrides.items():
        base_t = base_tensors[name]
        if tensor.shape != base_t.shape:
            raise ValueError(
                f"Shape mismatch for {name!r}: base={tuple(base_t.shape)} vs branch={tuple(tensor.shape)}"
            )
        base_tensors[name] = tensor.to(dtype=base_t.dtype).contiguous()

    if target_dt is not None:
        base_tensors = {k: v.to(dtype=target_dt).contiguous() for k, v in base_tensors.items()}

    if tie_word_embeddings and "lm_head.weight" in base_tensors and "model.embed_tokens.weight" in base_tensors:
        base_tensors.pop("lm_head.weight")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with _new_merge_stage(output_dir.parent) as pending:
        save_file(base_tensors, str(pending / "model.safetensors"), metadata={"format": "pt"})
        _finish_metadata(pending)
        _publish_staged_merge(pending, output_dir)

    return {
        "merged_experts": len(expert_specs),
        "replaced_tensors": replaced_tensors,
        "total_tensors": len(base_tensors),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="Base HF checkpoint directory")
    parser.add_argument(
        "--expert",
        action="append",
        required=True,
        help="Expert mapping as IDX=PATH (repeatable, e.g. --expert 0=ckpt_code --expert 1=ckpt_sec)",
    )
    parser.add_argument("--out", type=Path, required=True, help="Merged HF output directory")
    parser.add_argument("--dtype", choices=["f32", "bf16", "f16"], default=None, help="Optional cast on save")
    parser.add_argument(
        "--shard-mib",
        type=int,
        default=0,
        help="Shard output safetensors at this MiB target (0 = single model.safetensors; use 512-1024 for 9x1-16x1)",
    )
    parser.add_argument("--chunk-mib", type=int, default=8, help="Streaming slice buffer size in MiB")
    args = parser.parse_args()

    specs: list[tuple[int, Path]] = []
    for item in args.expert:
        idx_s, path_s = item.split("=", 1)
        specs.append((int(idx_s), Path(path_s)))

    shard_bytes = args.shard_mib * 1024 * 1024 if args.shard_mib > 0 else None
    res = merge_experts(
        args.base, specs, args.out, dtype=args.dtype, shard_bytes=shard_bytes, chunk_bytes=args.chunk_mib * 1024 * 1024
    )
    print(f"Merged cleanly into {args.out}: {res}")


if __name__ == "__main__":
    main()
