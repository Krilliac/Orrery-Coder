"""Residual-matched FlexOlmo 3x1 MoE router ridge calibration & expert output scale folding.

Implements Astra 6.3 Breakthrough #1 for post-merge FlexOlmo / Branch-Train-Mix models:
  1. Zero-`mmap` streaming checkpoint loader & writer (raw binary safetensors & uint16 shard I/O,
     safe under Windows 36 GB commit ceilings even alongside live GPU training).
  2. Stratified domain token sampling across specialist families (`E0`, `E1`, `E2`), capturing
     each routed block's post-attention FFN input `x_t` sequentially layer-by-layer so downstream
     layers observe the residual-matched upstream trajectory.
  3. Teacher residual target matching `--train-expert-force-route` (`_force_active_branch_weight`):
       `y_t = (1.0 / top_k) * E_{d_t}(x_t)`
  4. Exact pairwise closed-form top-2 convex mixture `a*_{t,i,j}` over all expert pairs `(i, j)`.
  5. Smoothed log-target ridge linear solve for `W_R`:
       `q_tilde = (1 - eps) * q + (eps / E)`,  `Z = log(q_tilde) - mean_e(log(q_tilde))`
       `ridge = 1e-3 * mean(diag(X^T X))`
     with centered RMS-logit-scale matched router interpolation `beta in [0, 1]`.
  6. Exact box-constrained `[0.75, 1.10]` per-expert output scale solve under the actual
     `glm4moe`-compatible top-k routing weights (`exp_probs_b` shifts selection only), folded
     directly into `expert.down_proj.weight` (`100%` native `glm4moe` GGUF schema, zero new
     inference operators, frozen `shared_expert` and `exp_probs_b` untouched).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import stat
import struct
import sys
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from orrery.configuration_orrery import OrreryConfig
from orrery.data_pipeline import load_manifest, manifest_train_shards
from orrery.modeling_orrery import FlexOlmoMoEFFN, OrreryForCausalLM, _unwrap_block_ffn
from orrery.release_hygiene import audit_release_json, copy_remote_code, scrub_release_files

_ST_DTYPE_MAP: dict[str, torch.dtype] = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "F64": torch.float64,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}
_TORCH_TO_ST_DTYPE: dict[torch.dtype, str] = {v: k for k, v in _ST_DTYPE_MAP.items()}
_ST_ELEM_BYTES: dict[str, int] = {
    "BF16": 2,
    "F16": 2,
    "F32": 4,
    "F64": 8,
    "I64": 8,
    "I32": 4,
    "I16": 2,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
}
_STREAM_CHUNK_BYTES = 16 * 1024 * 1024
RIDGE_RECEIPT_SCHEMA = "orrery-3x1-ridge-router-calibration-v1"


@dataclass(frozen=True)
class DomainBatch:
    """One calibration micro-batch paired with per-token specialist domain indices in `[0, E)`."""

    input_ids: torch.LongTensor  # [B, T]
    domain_ids: torch.LongTensor  # [B, T]
    attention_mask: torch.LongTensor | None = None  # optional [B, T], 1 = valid token


def _is_reparse_point_or_symlink(path: str | Path) -> bool:
    """Return True if ``path`` is a POSIX symlink or Windows reparse point/junction."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return False
    if stat.S_ISLNK(st.st_mode):
        return True
    attrs = getattr(st, "st_file_attributes", 0)
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
    return bool(attrs & reparse_flag)


def _resolve_contained_direct_file(root_dir: Path, filename: Any, *, label: str = "file") -> Path:
    """Resolve a direct child filename inside `root_dir`, rejecting traversal/separators before any stat/open."""
    if not isinstance(filename, str) or not filename:
        raise ValueError(f"Invalid {label} name: {filename!r}")
    if filename in (".", "..") or any(ch in filename for ch in ("/", "\\", ":", "\x00")):
        raise ValueError(f"Unsafe {label} name (path traversal or separator rejected): {filename!r}")
    root_base = os.path.realpath(str(root_dir))
    root_prefix = root_base if root_base.endswith(os.sep) else (root_base + os.sep)
    resolved_str = os.path.realpath(os.path.join(root_base, filename))
    if not resolved_str.startswith(root_prefix) or os.path.dirname(resolved_str) != root_base:
        raise ValueError(f"{label} {filename!r} resolves outside {root_base}")
    return Path(resolved_str)


def _read_safetensors_header_no_mmap(path: Path) -> tuple[dict[str, Any], int]:
    """Read a `.safetensors` JSON header via standard file I/O (zero `mmap`)."""
    with path.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise RuntimeError(f"Truncated safetensors header length in {path}")
        (header_len,) = struct.unpack("<Q", raw_len)
        raw_hdr = fh.read(header_len)
        if len(raw_hdr) != header_len:
            raise RuntimeError(f"Truncated safetensors JSON header in {path}")
    header = json.loads(raw_hdr.decode("utf-8"))
    if not isinstance(header, dict):
        raise RuntimeError(f"Invalid safetensors header in {path}")
    return header, 8 + header_len


def load_safetensors_state_dict_no_mmap(ckpt_dir: Path) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Read all tensors from single or sharded `.safetensors` via `open(..., 'rb')` (zero `mmap`)."""
    if sys.byteorder != "little":
        raise RuntimeError("Little-endian host required for raw safetensors byte reader")
    root = Path(ckpt_dir).resolve(strict=True)
    idx_path = root / "model.safetensors.index.json"
    if idx_path.is_file():
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        shard_names = sorted(set(idx["weight_map"].values()))
    else:
        single = root / "model.safetensors"
        if not single.is_file():
            raise FileNotFoundError(f"Missing model.safetensors or index in {root}")
        shard_names = ["model.safetensors"]

    tensors: dict[str, torch.Tensor] = {}
    st_dtypes: dict[str, str] = {}
    for sname in shard_names:
        sp = _resolve_contained_direct_file(root, sname, label="safetensors shard")
        header, data_start = _read_safetensors_header_no_mmap(sp)
        entries = [(k, info) for k, info in header.items() if k != "__metadata__"]
        entries.sort(key=lambda item: int(item[1]["data_offsets"][0]))
        with sp.open("rb") as fh:
            shard_size = int(os.fstat(fh.fileno()).st_size)
            for k, info in entries:
                st_dt = str(info["dtype"])
                if st_dt not in _ST_DTYPE_MAP:
                    raise ValueError(f"Unsupported safetensors dtype {st_dt!r} for {k} in {sp}")
                shape = tuple(int(d) for d in info["shape"])
                begin, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
                nbytes = end - begin
                expected = math.prod(shape) * _ST_ELEM_BYTES[st_dt]
                if begin < 0 or end < begin or data_start + end > shard_size or nbytes != expected:
                    raise RuntimeError(
                        f"Invalid byte range [{begin}, {end}] for {k} in {sp}: "
                        f"data_start={data_start}, shard_size={shard_size}, expected={expected}"
                    )
                fh.seek(data_start + begin)
                raw = bytearray(nbytes)
                mv = memoryview(raw)
                read_pos = 0
                while read_pos < nbytes:
                    got = fh.readinto(mv[read_pos:])
                    if not got:
                        raise RuntimeError(f"Unexpected EOF reading {k} from {sp}")
                    read_pos += got
                t = (
                    torch.frombuffer(raw, dtype=_ST_DTYPE_MAP[st_dt]).reshape(shape)
                    if nbytes > 0
                    else torch.empty(shape, dtype=_ST_DTYPE_MAP[st_dt])
                )
                tensors[k] = t
                st_dtypes[k] = st_dt
    return tensors, st_dtypes


def load_orrery_checkpoint_no_mmap(
    ckpt_dir: Path,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
    load_health_graft: bool = True,
) -> tuple[OrreryForCausalLM, dict[str, str]]:
    """Instantiate `OrreryForCausalLM` on `meta` and assign checkpoint weights without `mmap`."""
    root = Path(ckpt_dir).resolve(strict=True)
    cfg_dict = json.loads((root / "config.json").read_text(encoding="utf-8"))
    cfg = OrreryConfig.from_dict(cfg_dict)
    state_dict, st_dtypes = load_safetensors_state_dict_no_mmap(root)

    with torch.device("meta"):
        model = OrreryForCausalLM(cfg)
    if getattr(cfg, "tie_word_embeddings", True) and "lm_head.weight" not in state_dict:
        if "model.embed_tokens.weight" in state_dict:
            state_dict["lm_head.weight"] = state_dict["model.embed_tokens.weight"]
    missing, unexpected = model.load_state_dict(state_dict, strict=False, assign=True)
    del state_dict
    # Non-persistent load-tracking buffers are expected to be absent from safetensors.
    real_missing = [
        k for k in missing if not k.endswith(("_expert_load_sum", "_expert_load_tokens", "_expert_load_integral"))
    ]
    if real_missing or unexpected:
        raise RuntimeError(
            f"Checkpoint state_dict mismatch in {root}: missing={real_missing[:5]}, unexpected={unexpected[:5]}"
        )
    if getattr(cfg, "tie_word_embeddings", True):
        model.tie_weights()

    target_dev = torch.device(device)
    # Materialize any non-persistent meta buffers (e.g. `_expert_load_*`) directly on target device.
    for mod in model.modules():
        if isinstance(mod, FlexOlmoMoEFFN) and mod.num_experts > 1:
            if mod._expert_load_sum.is_meta:
                mod._expert_load_sum = torch.zeros(mod.num_experts, device=target_dev, dtype=torch.float32)
            if mod._expert_load_tokens.is_meta:
                mod._expert_load_tokens = torch.zeros((), device=target_dev, dtype=torch.float32)
            if mod._expert_load_integral.is_meta:
                mod._expert_load_integral = torch.zeros(mod.num_experts, device=target_dev, dtype=torch.float32)

    remaining_meta = [
        n for n, t in (*model.named_parameters(), *model.named_buffers()) if t.is_meta
    ]
    if remaining_meta:
        raise RuntimeError(
            f"Unexpected unmaterialized meta tensor(s) after loading {root}: {remaining_meta[:5]}"
        )

    if dtype is not None:
        model = model.to(device=target_dev, dtype=dtype)
    elif target_dev.type != "cpu":
        model = model.to(device=target_dev)
    model.eval()
    root_base = os.path.realpath(str(root))
    root_prefix = root_base if root_base.endswith(os.sep) else (root_base + os.sep)
    health_raw = os.path.join(root_base, "residual_health_graft.pt")
    if _is_reparse_point_or_symlink(health_raw):
        raise ValueError(f"Refusing symlink/reparse residual_health_graft.pt in {root_base}")
    health_resolved = os.path.realpath(health_raw)
    if (
        not health_resolved.startswith(root_prefix)
        or not os.path.normcase(health_resolved).startswith(os.path.normcase(root_prefix))
        or os.path.normcase(os.path.dirname(health_resolved)) != os.path.normcase(root_base)
    ):
        raise ValueError(f"residual_health_graft.pt resolves outside {root_base}")
    if load_health_graft and os.path.isfile(health_resolved):
        from orrery.residual_health_gate import restore_residual_health_checkpoint

        rflags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
        rfd = os.open(health_resolved, rflags)
        try:
            with os.fdopen(rfd, "rb") as fh:
                rfd = -1
                state = torch.load(fh, map_location="cpu", weights_only=True, mmap=False)
        finally:
            if rfd >= 0:
                os.close(rfd)
        object.__setattr__(model, "_residual_health_graft", restore_residual_health_checkpoint(model, state))
    return model, st_dtypes


def _stream_rewrite_calibrated_checkpoint_no_mmap(
    src_dir: Path,
    out_dir: Path,
    updated_tensors: dict[str, torch.Tensor],
    receipt: dict[str, Any],
    *,
    health_graft_state: dict[str, Any] | None = None,
) -> None:
    """Atomically write calibrated checkpoint by rewriting only updated tensors without `mmap`."""
    src_res = Path(os.path.realpath(str(src_dir)))
    out_res = Path(os.path.realpath(str(out_dir)))
    if out_res.parent == out_res:
        raise ValueError(f"Refusing filesystem root as --out: {out_res}")
    src_cmp = os.path.normcase(str(src_res))
    out_cmp = os.path.normcase(str(out_res))
    src_pref = src_cmp if src_cmp.endswith(os.sep) else (src_cmp + os.sep)
    out_pref = out_cmp if out_cmp.endswith(os.sep) else (out_cmp + os.sep)
    if out_cmp == src_cmp or out_cmp.startswith(src_pref) or src_cmp.startswith(out_pref):
        raise ValueError(f"Refusing overlapping calibration --model ({src_res}) and --out ({out_res})")

    idx_path = src_res / "model.safetensors.index.json"
    if idx_path.is_file():
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        shard_names = sorted(set(idx["weight_map"].values()))
    else:
        idx = None
        shard_names = ["model.safetensors"]

    stage_dir = out_res.with_name(f"{out_res.name}.tmp_ridge_{os.getpid()}")
    out_res.parent.mkdir(parents=True, exist_ok=True)
    if stage_dir.exists():
        shutil.rmtree(stage_dir)

    remaining_updates = dict(updated_tensors)
    try:
        stage_dir.mkdir(parents=False, exist_ok=False)
        shard_set = set(shard_names)
        src_base = os.path.realpath(str(src_res))
        src_copy_prefix = src_base if src_base.endswith(os.sep) else (src_base + os.sep)
        stage_base_cp = os.path.realpath(str(stage_dir))
        stage_copy_prefix = stage_base_cp if stage_base_cp.endswith(os.sep) else (stage_base_cp + os.sep)
        for item in src_res.iterdir():
            if item.name in shard_set or item.name in (
                "ridge_router_calibration_receipt.json", "residual_health_graft.pt",
            ):
                continue
            if item.name in (".", "..") or any(ch in item.name for ch in ("/", "\\", ":", "\x00")):
                raise ValueError(f"Unsafe checkpoint entry name: {item.name!r}")
            src_item_raw = os.path.join(src_base, item.name)
            if _is_reparse_point_or_symlink(src_item_raw):
                raise ValueError(f"Refusing symlink/reparse entry in source checkpoint: {item.name!r}")
            src_item_res = os.path.realpath(src_item_raw)
            dst_item_res = os.path.realpath(os.path.join(stage_base_cp, item.name))
            if (
                not src_item_res.startswith(src_copy_prefix)
                or not os.path.normcase(src_item_res).startswith(os.path.normcase(src_copy_prefix))
                or not dst_item_res.startswith(stage_copy_prefix)
                or not os.path.normcase(dst_item_res).startswith(os.path.normcase(stage_copy_prefix))
            ):
                raise ValueError(f"Checkpoint entry escapes directory: {item.name!r}")
            if os.path.isdir(src_item_res):
                os.makedirs(dst_item_res, exist_ok=True)
                for walk_root, dir_names, file_names in os.walk(src_item_res, followlinks=False):
                    walk_root_res = os.path.realpath(walk_root)
                    if (
                        not walk_root_res.startswith(src_copy_prefix)
                        or not os.path.normcase(walk_root_res).startswith(os.path.normcase(src_copy_prefix))
                    ):
                        raise ValueError(f"Checkpoint subdirectory escapes source: {walk_root!r}")
                    rel_dir = os.path.relpath(walk_root_res, src_base)
                    dst_sub_res = os.path.realpath(os.path.join(stage_base_cp, rel_dir))
                    if (
                        not dst_sub_res.startswith(stage_copy_prefix)
                        or not os.path.normcase(dst_sub_res).startswith(os.path.normcase(stage_copy_prefix))
                    ):
                        raise ValueError(f"Checkpoint subdirectory escapes staging dir: {rel_dir!r}")
                    os.makedirs(dst_sub_res, exist_ok=True)
                    kept_dirs: list[str] = []
                    for dname in dir_names:
                        if dname in (".", "..") or any(ch in dname for ch in ("/", "\\", ":", "\x00")):
                            raise ValueError(f"Unsafe checkpoint subdirectory name: {dname!r}")
                        d_raw = os.path.join(walk_root_res, dname)
                        if _is_reparse_point_or_symlink(d_raw):
                            raise ValueError(f"Refusing symlink/reparse subdirectory in source checkpoint: {dname!r}")
                        d_res = os.path.realpath(d_raw)
                        if (
                            not d_res.startswith(src_copy_prefix)
                            or not os.path.normcase(d_res).startswith(os.path.normcase(src_copy_prefix))
                        ):
                            raise ValueError(f"Checkpoint subdirectory escapes source: {dname!r}")
                        kept_dirs.append(dname)
                    dir_names[:] = kept_dirs
                    for fname in file_names:
                        if fname in (".", "..") or any(ch in fname for ch in ("/", "\\", ":", "\x00")):
                            raise ValueError(f"Unsafe checkpoint file name: {fname!r}")
                        f_src_raw = os.path.join(walk_root_res, fname)
                        if _is_reparse_point_or_symlink(f_src_raw):
                            raise ValueError(f"Refusing symlink/reparse file in source checkpoint: {fname!r}")
                        f_src_res = os.path.realpath(f_src_raw)
                        f_dst_res = os.path.realpath(os.path.join(dst_sub_res, fname))
                        if (
                            not f_src_res.startswith(src_copy_prefix)
                            or not os.path.normcase(f_src_res).startswith(os.path.normcase(src_copy_prefix))
                            or not f_dst_res.startswith(stage_copy_prefix)
                            or not os.path.normcase(f_dst_res).startswith(os.path.normcase(stage_copy_prefix))
                        ):
                            raise ValueError(f"Checkpoint file escapes directory: {fname!r}")
                        shutil.copy2(f_src_res, f_dst_res)
            else:
                shutil.copy2(src_item_res, dst_item_res)

        for sname in shard_names:
            src_sp = _resolve_contained_direct_file(src_res, sname, label="safetensors shard")
            dst_sp = _resolve_contained_direct_file(stage_dir, sname, label="staged shard")
            header, data_start = _read_safetensors_header_no_mmap(src_sp)
            entries = [(k, info) for k, info in header.items() if k != "__metadata__"]
            entries.sort(key=lambda item: int(item[1]["data_offsets"][0]))
            if not any(k in remaining_updates for k, _ in entries):
                shutil.copy2(src_sp, dst_sp)
                continue

            new_header: dict[str, Any] = {}
            if "__metadata__" in header:
                new_header["__metadata__"] = header["__metadata__"]
            cursor = 0
            for k, info in entries:
                old_begin, old_end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
                nbytes = old_end - old_begin
                new_header[k] = {
                    "dtype": str(info["dtype"]),
                    "shape": [int(d) for d in info["shape"]],
                    "data_offsets": [cursor, cursor + nbytes],
                }
                cursor += nbytes
            hdr_bytes = json.dumps(new_header, separators=(",", ":")).encode("utf-8")
            pad = (8 - (len(hdr_bytes) % 8)) % 8
            if pad:
                hdr_bytes += b" " * pad

            with src_sp.open("rb") as fin, dst_sp.open("wb") as fout:
                fout.write(struct.pack("<Q", len(hdr_bytes)))
                fout.write(hdr_bytes)
                for k, info in entries:
                    old_begin, old_end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
                    old_nbytes = old_end - old_begin
                    if k in remaining_updates:
                        st_dt = str(info["dtype"])
                        target_dt = _ST_DTYPE_MAP[st_dt]
                        upd = remaining_updates.pop(k).detach().to(device="cpu", dtype=target_dt).contiguous()
                        if list(upd.shape) != [int(d) for d in info["shape"]]:
                            raise RuntimeError(f"Shape mismatch writing calibrated tensor {k}")
                        if not bool(torch.isfinite(upd).all()):
                            raise RuntimeError(f"Non-finite values in calibrated tensor {k} ({st_dt})")
                        flat_u8 = upd.reshape(-1).view(torch.uint8)
                        if int(flat_u8.numel()) != old_nbytes:
                            raise RuntimeError(f"Byte-length mismatch writing calibrated tensor {k}")
                        off = 0
                        while off < old_nbytes:
                            end_off = min(old_nbytes, off + _STREAM_CHUNK_BYTES)
                            fout.write(memoryview(flat_u8[off:end_off].numpy()))
                            off = end_off
                    else:
                        rem = old_nbytes
                        fin.seek(data_start + old_begin)
                        while rem > 0:
                            chunk = fin.read(min(_STREAM_CHUNK_BYTES, rem))
                            if not chunk:
                                raise RuntimeError(f"Unexpected EOF streaming {k} from {src_sp}")
                            fout.write(chunk)
                            rem -= len(chunk)
                fout.flush()
                os.fsync(fout.fileno())

        if remaining_updates:
            raise RuntimeError(
                f"Calibrated tensors not found in source safetensors layout: {sorted(remaining_updates)[:5]}"
            )

        stage_base = os.path.realpath(str(stage_dir))
        stage_prefix = stage_base if stage_base.endswith(os.sep) else (stage_base + os.sep)
        if health_graft_state is not None:
            graft_raw = os.path.join(stage_base, "residual_health_graft.pt")
            if _is_reparse_point_or_symlink(graft_raw):
                raise ValueError("Refusing symlink/reparse residual_health_graft.pt in staging dir")
            graft_resolved = os.path.realpath(graft_raw)
            if (
                not graft_resolved.startswith(stage_prefix)
                or not os.path.normcase(graft_resolved).startswith(os.path.normcase(stage_prefix))
                or os.path.normcase(os.path.dirname(graft_resolved)) != os.path.normcase(stage_base)
            ):
                raise ValueError(f"residual_health_graft.pt resolves outside {stage_base}")
            wflags = (
                os.O_WRONLY | os.O_CREAT | os.O_EXCL
                | getattr(os, "O_BINARY", 0)
                | getattr(os, "O_NOFOLLOW", 0)
            )
            wfd = os.open(graft_resolved, wflags, 0o600)
            try:
                with os.fdopen(wfd, "wb") as fh:
                    wfd = -1
                    torch.save(health_graft_state, fh)
                    fh.flush()
                    os.fsync(fh.fileno())
            finally:
                if wfd >= 0:
                    os.close(wfd)

        copy_remote_code(stage_dir)
        scrub_release_files(stage_dir)
        problems = audit_release_json(stage_dir)
        if problems:
            raise RuntimeError(f"Release hygiene audit failed on calibrated checkpoint: {problems}")
        receipt_raw = os.path.join(stage_base, "ridge_router_calibration_receipt.json")
        if _is_reparse_point_or_symlink(receipt_raw):
            raise ValueError("Refusing symlink/reparse calibration receipt in staging dir")
        receipt_resolved = os.path.realpath(receipt_raw)
        if (
            not receipt_resolved.startswith(stage_prefix)
            or not os.path.normcase(receipt_resolved).startswith(os.path.normcase(stage_prefix))
            or os.path.normcase(os.path.dirname(receipt_resolved)) != os.path.normcase(stage_base)
        ):
            raise ValueError(f"ridge_router_calibration_receipt.json resolves outside {stage_base}")
        r_wflags = (
            os.O_WRONLY | os.O_CREAT | os.O_EXCL
            | getattr(os, "O_BINARY", 0)
            | getattr(os, "O_NOFOLLOW", 0)
        )
        r_wfd = os.open(receipt_resolved, r_wflags, 0o600)
        try:
            with os.fdopen(r_wfd, "w", encoding="utf-8", newline="\n") as rfh:
                r_wfd = -1
                rfh.write(json.dumps(receipt, indent=2) + "\n")
                rfh.flush()
                os.fsync(rfh.fileno())
        finally:
            if r_wfd >= 0:
                os.close(r_wfd)

        if not out_res.exists():
            os.replace(stage_dir, out_res)
        else:
            backup = out_res.with_name(f"{out_res.name}.old_ridge_{os.getpid()}")
            if backup.exists():
                shutil.rmtree(backup)
            os.replace(out_res, backup)
            try:
                os.replace(stage_dir, out_res)
            except BaseException:
                if not out_res.exists() and backup.exists():
                    try:
                        os.replace(backup, out_res)
                    except OSError:
                        pass
                raise
            shutil.rmtree(backup)
    except BaseException:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        raise


@torch.no_grad()
def compute_glm4moe_routing_weights(
    x: torch.Tensor,
    router_weight: torch.Tensor,
    *,
    top_k: int,
    exp_probs_b: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact Orrery / `glm4moe` top-k normalized routing matrix `W` of shape `[N, E]` in float64.

    Matches `modeling_orrery.py:2827-2837` and llama.cpp `glm4moe`:
      - `probs = softmax(W_R x)`
      - `exp_probs_b` shifts top-k index selection ONLY and never alters mixture weights.
    """
    x_f32 = x.float()
    logits_f32 = F.linear(x_f32, router_weight.float())
    probs = F.softmax(logits_f32, dim=-1)
    num_experts = int(router_weight.shape[0])
    if exp_probs_b is not None:
        sel = probs + exp_probs_b.detach().to(device=probs.device, dtype=torch.float32)
        topk_idx = torch.topk(sel, top_k, dim=-1).indices
        topk_vals = torch.gather(probs, dim=-1, index=topk_idx)
    else:
        topk_vals, topk_idx = torch.topk(probs, top_k, dim=-1)
    if top_k > 1:
        topk_vals = topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp(min=1e-9)
    dense_w = torch.zeros((x.shape[0], num_experts), device=x.device, dtype=torch.float64)
    dense_w.scatter_(1, topk_idx, topk_vals.to(torch.float64))
    return dense_w


@torch.no_grad()
def solve_best_top2_convex_mixture(
    expert_residuals: torch.Tensor,
    teacher_target: torch.Tensor,
    *,
    top_k: int = 2,
    domain_ids: torch.Tensor | None = None,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Step A: Exact pairwise closed-form top-2 convex mixture `q_t in [0, 1]^E` (`sum_e q_{t,e} = 1`).

    Args:
        expert_residuals: `[N, E, D]` tensor of `r_{t,e} = E_e(x_t)`.
        teacher_target: `[N, D]` tensor of `y_t = (1 / top_k) * E_{d_t}(x_t)`.
        top_k: `2` (pairwise closed-form convex mixture) or `1` (minimum-distance single expert).
        domain_ids: optional `[N]` domain indices used only for deterministic tie-breaking.
        eps: numerical floor in denominator `||r_{ti} - r_{tj}||^2 + eps`.

    Returns:
        `(targets_q, best_sq_err)` of shapes `([N, E], [N])` in float64.
    """
    r = expert_residuals.to(torch.float64)
    y = teacher_target.to(torch.float64)
    n_tok, num_experts, _dim = r.shape
    if num_experts < 2:
        raise ValueError(f"Residual-matched router calibration requires num_experts >= 2, got {num_experts}")

    if top_k == 1:
        errs = ((r - y.unsqueeze(1)) ** 2).sum(dim=-1)  # [N, E]
        best_idx = errs.argmin(dim=-1)
        q = torch.zeros((n_tok, num_experts), device=r.device, dtype=torch.float64)
        q.scatter_(1, best_idx.unsqueeze(1), 1.0)
        best_err = errs.gather(1, best_idx.unsqueeze(1)).squeeze(1)
        return q, best_err

    if top_k != 2:
        raise ValueError(f"Pairwise closed-form convex mixture requires top_k in (1, 2), got {top_k}")

    best_err = torch.full((n_tok,), float("inf"), device=r.device, dtype=torch.float64)
    best_i = torch.zeros((n_tok,), device=r.device, dtype=torch.long)
    best_j = torch.ones((n_tok,), device=r.device, dtype=torch.long)
    best_a = torch.full((n_tok,), 0.5, device=r.device, dtype=torch.float64)

    for i in range(num_experts):
        r_i = r[:, i, :]
        for j in range(i + 1, num_experts):
            r_j = r[:, j, :]
            diff = r_i - r_j
            denom = (diff * diff).sum(dim=-1) + float(eps)
            a_star = (((y - r_j) * diff).sum(dim=-1) / denom).clamp(0.0, 1.0)
            mix = a_star.unsqueeze(-1) * r_i + (1.0 - a_star).unsqueeze(-1) * r_j
            err = ((mix - y) ** 2).sum(dim=-1)
            if domain_ids is not None:
                # Deterministic micro tie-break favouring pairs containing the token's specialist domain.
                contains_dom = (domain_ids == i) | (domain_ids == j)
                improve = (err < best_err - 1e-15) | ((err <= best_err + 1e-15) & contains_dom)
            else:
                improve = err < best_err
            best_err = torch.where(improve, err, best_err)
            best_i = torch.where(improve, torch.full_like(best_i, i), best_i)
            best_j = torch.where(improve, torch.full_like(best_j, j), best_j)
            best_a = torch.where(improve, a_star, best_a)

    q = torch.zeros((n_tok, num_experts), device=r.device, dtype=torch.float64)
    q.scatter_add_(1, best_i.unsqueeze(1), best_a.unsqueeze(1))
    q.scatter_add_(1, best_j.unsqueeze(1), (1.0 - best_a).unsqueeze(1))
    return q, best_err


@torch.no_grad()
def solve_smoothed_log_target_ridge_router(
    x: torch.Tensor,
    targets_q: torch.Tensor,
    *,
    smoothing: float = 0.02,
    ridge_scale: float = 1e-3,
) -> torch.Tensor:
    """Step B1: Smoothed log-target ridge solve `W_R` (`[E, D]` float64).

    `q_tilde = (1 - smoothing) * q + smoothing / E`
    `Z = log(q_tilde) - mean_e(log(q_tilde))`
    `ridge = ridge_scale * mean(diag(X^T X))`
    """
    if not (0.0 < float(smoothing) < 1.0):
        raise ValueError(f"smoothing must lie in (0, 1), got {smoothing}")
    if float(ridge_scale) <= 0.0 or not math.isfinite(float(ridge_scale)):
        raise ValueError(f"ridge_scale must be finite and > 0, got {ridge_scale}")

    x64 = x.to(torch.float64)
    q64 = targets_q.to(torch.float64)
    num_experts = int(q64.shape[-1])
    q_tilde = q64 * (1.0 - float(smoothing)) + (float(smoothing) / float(num_experts))
    z = q_tilde.clamp_min(1e-15).log()
    z = z - z.mean(dim=-1, keepdim=True)

    gram = x64.T @ x64
    ridge = (float(ridge_scale) * gram.diagonal().mean()).clamp_min(1e-12)
    gram.diagonal().add_(ridge)
    w_fit = torch.linalg.solve(gram, x64.T @ z).T.contiguous()
    if not bool(torch.isfinite(w_fit).all()):
        raise RuntimeError("Non-finite weights produced by router ridge solve")
    return w_fit


@torch.no_grad()
def interpolate_rms_matched_router(
    x: torch.Tensor,
    w_orig: torch.Tensor,
    w_fit: torch.Tensor,
    *,
    beta: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Step B2: Centered RMS-logit-scale matched interpolation between `w_orig` and `w_fit` (`beta in [0, 1]`)."""
    b = float(beta)
    if not math.isfinite(b) or not (0.0 <= b <= 1.0):
        raise ValueError(f"beta must be in [0.0, 1.0], got {beta}")

    x64 = x.to(torch.float64)
    orig64 = w_orig.to(torch.float64)
    fit64 = w_fit.to(torch.float64)

    l_orig = x64 @ orig64.T
    l_orig_c = l_orig - l_orig.mean(dim=-1, keepdim=True)
    rms_orig = float(torch.sqrt((l_orig_c * l_orig_c).mean()).item())

    l_fit = x64 @ fit64.T
    l_fit_c = l_fit - l_fit.mean(dim=-1, keepdim=True)
    rms_fit = float(torch.sqrt((l_fit_c * l_fit_c).mean()).item())

    if b == 0.0:
        return orig64.clone(), {"rms_orig": rms_orig, "rms_fit": rms_fit, "orig_scale_factor": 1.0, "rms_blended": rms_orig}
    if b == 1.0:
        return fit64.clone(), {"rms_orig": rms_orig, "rms_fit": rms_fit, "orig_scale_factor": 0.0, "rms_blended": rms_fit}

    orig_scale = (rms_fit / rms_orig) if (rms_orig > 1e-8 and rms_fit > 1e-12) else 0.0
    w_orig_matched = orig64 * orig_scale
    blended = (1.0 - b) * w_orig_matched + b * fit64

    l_blend = x64 @ blended.T
    l_blend_c = l_blend - l_blend.mean(dim=-1, keepdim=True)
    rms_blend = float(torch.sqrt((l_blend_c * l_blend_c).mean()).item())
    if rms_blend > 1e-8 and rms_fit > 1e-12:
        blended = blended * (rms_fit / rms_blend)
        rms_blend = rms_fit

    return blended.contiguous(), {
        "rms_orig": rms_orig,
        "rms_fit": rms_fit,
        "orig_scale_factor": orig_scale,
        "rms_blended": rms_blend,
    }


@torch.no_grad()
def solve_box_constrained_expert_scales(
    expert_residuals: torch.Tensor,
    routing_weights: torch.Tensor,
    teacher_target: torch.Tensor,
    *,
    scale_min: float = 0.75,
    scale_max: float = 1.10,
    reg_eta_scale: float = 0.01,
    max_iters: int = 200,
) -> torch.Tensor:
    """Step C: Solve `min_{s in [scale_min, scale_max]^E} sum_t ||A_t s - y_t||^2 + eta ||s - 1||^2`.

    Uses exact cyclic coordinate-wise projection on the `E x E` SPD Gram matrix `H + eta I`,
    converging to machine precision (`< 1e-13` KKT residual) in microseconds.
    """
    if not (0.0 < scale_min <= 1.0 <= scale_max):
        raise ValueError(f"Expected 0 < scale_min <= 1.0 <= scale_max, got [{scale_min}, {scale_max}]")
    r = expert_residuals.to(torch.float64)  # [N, E, D]
    w = routing_weights.to(torch.float64)  # [N, E]
    y = teacher_target.to(torch.float64)  # [N, D]
    _n_tok, num_experts, _dim = r.shape

    # A_{t, e, d} = w_{t, e} * r_{t, e, d}
    weighted_r = r * w.unsqueeze(-1)  # [N, E, D]
    flat_wr = weighted_r.permute(1, 0, 2).reshape(num_experts, -1)  # [E, N*D]
    h_mat = flat_wr @ flat_wr.T  # [E, E] = sum_t A_t^T A_t
    g_vec = (weighted_r * y.unsqueeze(1)).sum(dim=(0, 2))  # [E] = sum_t A_t^T y_t

    tr_h = float(torch.trace(h_mat).item())
    eta = max(1e-12, float(reg_eta_scale) * (tr_h / float(num_experts)))
    q_mat = h_mat.clone()
    q_mat.diagonal().add_(eta)
    b_vec = g_vec + eta

    s = torch.ones((num_experts,), device=r.device, dtype=torch.float64).clamp(scale_min, scale_max)
    for _ in range(max_iters):
        max_delta = 0.0
        for e in range(num_experts):
            q_ee = float(q_mat[e, e].item())
            if q_ee <= 0.0:
                continue
            off_diag = float((q_mat[e] @ s).item()) - q_ee * float(s[e].item())
            cand = (float(b_vec[e].item()) - off_diag) / q_ee
            clamped = min(float(scale_max), max(float(scale_min), cand))
            max_delta = max(max_delta, abs(clamped - float(s[e].item())))
            s[e] = clamped
        if max_delta < 1e-14:
            break

    if not bool(torch.isfinite(s).all()):
        raise RuntimeError(f"Non-finite expert output scales: {s.tolist()}")
    return s


@torch.no_grad()
def calibrate_moe_ffn_layer(
    ffn: FlexOlmoMoEFFN,
    x: torch.Tensor,
    domain_ids: torch.Tensor,
    *,
    beta: float = 1.0,
    fit_expert_scales: bool = False,
    scale_min: float = 0.75,
    scale_max: float = 1.10,
    smoothing: float = 0.02,
    ridge_scale: float = 1e-3,
    forced_branch_weight: float | None = None,
    eval_chunk_tokens: int = 2048,
) -> dict[str, Any]:
    """Calibrate one `FlexOlmoMoEFFN` block in-place and return before/after residual error metrics."""
    if ffn.num_experts <= 1:
        raise ValueError("calibrate_moe_ffn_layer requires ffn.num_experts > 1")
    if x.ndim != 2 or domain_ids.ndim != 1 or x.shape[0] != domain_ids.shape[0]:
        raise ValueError(f"Expected x=[N, D] and domain_ids=[N], got {tuple(x.shape)} and {tuple(domain_ids.shape)}")
    n_tok = int(x.shape[0])
    if n_tok < ffn.num_experts:
        raise ValueError(f"Need at least {ffn.num_experts} calibration tokens, got {n_tok}")
    if bool((domain_ids < 0).any() or (domain_ids >= ffn.num_experts).any()):
        raise ValueError(f"domain_ids out of range [0, {ffn.num_experts})")

    dev = ffn.router.weight.device
    x_dev = x.to(device=dev)
    dom_dev = domain_ids.to(device=dev, dtype=torch.long)

    # Evaluate each routed expert on the identical FFN input `x_t` in bounded token chunks.
    num_experts = int(ffn.num_experts)
    dim = int(x_dev.shape[1])
    expert_res = torch.empty((n_tok, num_experts, dim), device="cpu", dtype=torch.float32)
    for start in range(0, n_tok, max(1, int(eval_chunk_tokens))):
        stop = min(n_tok, start + max(1, int(eval_chunk_tokens)))
        x_chunk = x_dev[start:stop]
        for e_idx, expert in enumerate(ffn.experts):
            exp_dtype = expert.down_proj.weight.dtype
            r_chunk = expert(x_chunk.to(dtype=exp_dtype)).detach().to(device="cpu", dtype=torch.float32)
            expert_res[start:stop, e_idx, :] = r_chunk

    x_cpu = x_dev.detach().to(device="cpu")
    dom_cpu = dom_dev.detach().to(device="cpu")
    branch_w = float(forced_branch_weight) if forced_branch_weight is not None else (1.0 / float(ffn.top_k))
    gather_idx = dom_cpu.view(n_tok, 1, 1).expand(n_tok, 1, dim)
    teacher_y = (expert_res.gather(1, gather_idx).squeeze(1).to(torch.float64)) * branch_w  # [N, D]
    y_energy = float((teacher_y * teacher_y).sum().item()) + 1e-12

    orig_router_cpu = ffn.router.weight.detach().to(device="cpu")
    bias_cpu = ffn.exp_probs_b.detach().to(device="cpu") if ffn.exp_probs_b is not None else None

    w_before = compute_glm4moe_routing_weights(
        x_cpu, orig_router_cpu, top_k=ffn.top_k, exp_probs_b=bias_cpu
    )
    pred_before = (expert_res.to(torch.float64) * w_before.unsqueeze(-1)).sum(dim=1)
    mse_before = float(((pred_before - teacher_y) ** 2).mean().item())
    rel_l2_before = math.sqrt(float(((pred_before - teacher_y) ** 2).sum().item()) / y_energy)

    # Step A: Exact pairwise closed-form top-2 convex mixture targets.
    targets_q, oracle_pair_sq_err = solve_best_top2_convex_mixture(
        expert_res, teacher_y, top_k=ffn.top_k, domain_ids=dom_cpu
    )
    oracle_mse = float((oracle_pair_sq_err / float(dim)).mean().item())

    # Step B: Smoothed log-target ridge solve + RMS-matched router interpolation.
    w_fit = solve_smoothed_log_target_ridge_router(
        x_cpu, targets_q, smoothing=smoothing, ridge_scale=ridge_scale
    )
    w_interp, rms_info = interpolate_rms_matched_router(
        x_cpu, orig_router_cpu, w_fit, beta=beta
    )
    router_dtype = ffn.router.weight.dtype
    new_router_cast = w_interp.to(dtype=router_dtype)
    if not bool(torch.isfinite(new_router_cast).all()):
        raise RuntimeError("Non-finite router weights after casting to destination dtype")
    ffn.router.weight.copy_(new_router_cast.to(device=dev))

    w_after_router = compute_glm4moe_routing_weights(
        x_cpu, new_router_cast, top_k=ffn.top_k, exp_probs_b=bias_cpu
    )
    pred_after_router = (expert_res.to(torch.float64) * w_after_router.unsqueeze(-1)).sum(dim=1)
    mse_after_router = float(((pred_after_router - teacher_y) ** 2).mean().item())

    # Step C: Box-constrained [0.75, 1.10] per-expert output scale folded into `expert.down_proj.weight`.
    if fit_expert_scales and float(beta) > 0.0:
        scales = solve_box_constrained_expert_scales(
            expert_res,
            w_after_router,
            teacher_y,
            scale_min=scale_min,
            scale_max=scale_max,
        )
        for e_idx, expert in enumerate(ffn.experts):
            s_val = float(scales[e_idx].item())
            dp_dt = expert.down_proj.weight.dtype
            folded = (expert.down_proj.weight.detach().to(torch.float64) * s_val).to(dtype=dp_dt)
            if not bool(torch.isfinite(folded).all()):
                raise RuntimeError(f"Non-finite down_proj.weight after folding scale {s_val} on expert {e_idx}")
            expert.down_proj.weight.copy_(folded)
    else:
        scales = torch.ones((num_experts,), dtype=torch.float64)

    # Measure true post-cast, post-fold residual error using the actual updated `expert.down_proj.weight`.
    scaled_expert_res = torch.empty_like(expert_res)
    for start in range(0, n_tok, max(1, int(eval_chunk_tokens))):
        stop = min(n_tok, start + max(1, int(eval_chunk_tokens)))
        x_chunk = x_dev[start:stop]
        for e_idx, expert in enumerate(ffn.experts):
            exp_dtype = expert.down_proj.weight.dtype
            scaled_expert_res[start:stop, e_idx, :] = (
                expert(x_chunk.to(dtype=exp_dtype)).detach().to(device="cpu", dtype=torch.float32)
            )
    pred_after_full = (scaled_expert_res.to(torch.float64) * w_after_router.unsqueeze(-1)).sum(dim=1)
    mse_after_full = float(((pred_after_full - teacher_y) ** 2).mean().item())
    rel_l2_after = math.sqrt(float(((pred_after_full - teacher_y) ** 2).sum().item()) / y_energy)

    load_share = (w_after_router > 0).to(torch.float64).mean(dim=0).tolist()
    weight_share = w_after_router.mean(dim=0).tolist()

    return {
        "tokens": n_tok,
        "forced_branch_weight": branch_w,
        "beta": float(beta),
        "mse_before": mse_before,
        "mse_oracle_top2": oracle_mse,
        "mse_after_router": mse_after_router,
        "mse_after_full": mse_after_full,
        "rel_l2_before": rel_l2_before,
        "rel_l2_after": rel_l2_after,
        "expert_scales": [float(s) for s in scales.tolist()],
        "expert_top_k_occupancy": [round(float(v), 6) for v in load_share],
        "expert_mean_gate_weight": [round(float(v), 6) for v in weight_share],
        "rms_logit_stats": rms_info,
    }


@torch.no_grad()
def calibrate_3x1_router_ridge(
    model: OrreryForCausalLM,
    batches: Sequence[DomainBatch],
    *,
    beta: float = 1.0,
    fit_expert_scales: bool = False,
    scale_min: float = 0.75,
    scale_max: float = 1.10,
    smoothing: float = 0.02,
    ridge_scale: float = 1e-3,
    forced_branch_weight: float | None = None,
) -> dict[str, Any]:
    """Calibrate all routed `FlexOlmoMoEFFN` layers of `model` sequentially layer-by-layer."""
    if not batches:
        raise ValueError("batches must be non-empty")
    model.eval()
    inner = model.model
    dev = next(model.parameters()).device
    stack = inner._stack_blocks()
    linear_stack = len(inner.split_blockers()) == 0

    layer_reports: list[dict[str, Any]] = []
    if linear_stack:
        ctxs = []
        hiddens: list[torch.Tensor] = []
        v_firsts: list[torch.Tensor | None] = []
        for b in batches:
            inp = b.input_ids.to(device=dev, dtype=torch.long)
            mask = b.attention_mask.to(device=dev) if b.attention_mask is not None else None
            ctx = inner.prepare_ctx(input_ids=inp, attention_mask=mask)
            h0 = inner.embed(ctx)
            ctxs.append(ctx)
            hiddens.append(h0)
            v_firsts.append(None)

        for layer_idx, block in enumerate(stack):
            ffn = _unwrap_block_ffn(block)
            if ffn is None or ffn.num_experts <= 1:
                for b_idx in range(len(batches)):
                    stage_out = inner.run_blocks(
                        hiddens[b_idx], ctxs[b_idx], layer_range=(layer_idx, layer_idx + 1), v_first=v_firsts[b_idx]
                    )
                    hiddens[b_idx] = stage_out.hidden
                    v_firsts[b_idx] = stage_out.v_first
                continue

            captured_x: list[torch.Tensor] = []
            captured_d: list[torch.Tensor] = []
            for b_idx, b in enumerate(batches):
                box: list[torch.Tensor] = []
                handle = ffn.register_forward_pre_hook(lambda _mod, args, _box=box: _box.append(args[0].detach()))
                try:
                    _ = inner.run_blocks(
                        hiddens[b_idx], ctxs[b_idx], layer_range=(layer_idx, layer_idx + 1), v_first=v_firsts[b_idx]
                    )
                finally:
                    handle.remove()
                if len(box) != 1:
                    raise RuntimeError(f"Expected 1 FFN invocation at layer {layer_idx}, observed {len(box)}")
                x_3d = box[0].reshape(-1, box[0].shape[-1]).to(device="cpu")
                d_1d = b.domain_ids.reshape(-1).to(device="cpu", dtype=torch.long)
                if b.attention_mask is not None:
                    valid = b.attention_mask.reshape(-1).to(device="cpu") != 0
                    x_3d = x_3d[valid]
                    d_1d = d_1d[valid]
                captured_x.append(x_3d)
                captured_d.append(d_1d)

            x_all = torch.cat(captured_x, dim=0)
            d_all = torch.cat(captured_d, dim=0)
            del captured_x, captured_d
            rep = calibrate_moe_ffn_layer(
                ffn,
                x_all,
                d_all,
                beta=beta,
                fit_expert_scales=fit_expert_scales,
                scale_min=scale_min,
                scale_max=scale_max,
                smoothing=smoothing,
                ridge_scale=ridge_scale,
                forced_branch_weight=forced_branch_weight,
            )
            rep["layer_idx"] = layer_idx
            layer_reports.append(rep)

            # Advance hidden states through the newly calibrated layer `layer_idx` for layer `layer_idx + 1`.
            for b_idx in range(len(batches)):
                stage_out = inner.run_blocks(
                    hiddens[b_idx], ctxs[b_idx], layer_range=(layer_idx, layer_idx + 1), v_first=v_firsts[b_idx]
                )
                hiddens[b_idx] = stage_out.hidden
                v_firsts[b_idx] = stage_out.v_first
    else:
        # Non-linear stack fallback (e.g. recursive trunk): calibrate routed blocks sequentially via hooks.
        routed_layers = [
            (idx, ffn)
            for idx, blk in enumerate(stack)
            if (ffn := _unwrap_block_ffn(blk)) is not None and ffn.num_experts > 1
        ]
        for layer_idx, ffn in routed_layers:
            captured_x = []
            captured_d = []
            for b in batches:
                box = []
                handle = ffn.register_forward_pre_hook(lambda _mod, args, _box=box: _box.append(args[0].detach()))
                try:
                    inp = b.input_ids.to(device=dev, dtype=torch.long)
                    mask = b.attention_mask.to(device=dev) if b.attention_mask is not None else None
                    _ = inner(input_ids=inp, attention_mask=mask, use_cache=False)
                finally:
                    handle.remove()
                x_3d = box[-1].reshape(-1, box[-1].shape[-1]).to(device="cpu")
                d_1d = b.domain_ids.reshape(-1).to(device="cpu", dtype=torch.long)
                if b.attention_mask is not None:
                    valid = b.attention_mask.reshape(-1).to(device="cpu") != 0
                    x_3d = x_3d[valid]
                    d_1d = d_1d[valid]
                captured_x.append(x_3d)
                captured_d.append(d_1d)
            rep = calibrate_moe_ffn_layer(
                ffn,
                torch.cat(captured_x, dim=0),
                torch.cat(captured_d, dim=0),
                beta=beta,
                fit_expert_scales=fit_expert_scales,
                scale_min=scale_min,
                scale_max=scale_max,
                smoothing=smoothing,
                ridge_scale=ridge_scale,
                forced_branch_weight=forced_branch_weight,
            )
            rep["layer_idx"] = layer_idx
            layer_reports.append(rep)

    if not layer_reports:
        raise ValueError("Model contains no routed FlexOlmoMoEFFN layers (num_experts > 1)")

    mean_mse_before = sum(r["mse_before"] for r in layer_reports) / len(layer_reports)
    mean_mse_after = sum(r["mse_after_full"] for r in layer_reports) / len(layer_reports)
    mean_rel_before = sum(r["rel_l2_before"] for r in layer_reports) / len(layer_reports)
    mean_rel_after = sum(r["rel_l2_after"] for r in layer_reports) / len(layer_reports)
    return {
        "schema": RIDGE_RECEIPT_SCHEMA,
        "routed_layers_calibrated": len(layer_reports),
        "linear_single_pass_schedule": linear_stack,
        "beta": float(beta),
        "fit_expert_scales": bool(fit_expert_scales),
        "scale_bounds": [float(scale_min), float(scale_max)],
        "mean_mse_before": mean_mse_before,
        "mean_mse_after": mean_mse_after,
        "mse_reduction_ratio": (mean_mse_after / mean_mse_before) if mean_mse_before > 0 else 1.0,
        "mean_rel_l2_before": mean_rel_before,
        "mean_rel_l2_after": mean_rel_after,
        "layers": layer_reports,
    }


def _infer_family_expert_id(entry: dict[str, Any], num_experts: int) -> int:
    for key in ("expert_idx", "expert", "domain_id"):
        if key in entry and entry[key] is not None and not isinstance(entry[key], bool):
            idx = int(entry[key])
            if not (0 <= idx < num_experts):
                raise ValueError(f"Family {entry.get('name')!r} {key}={idx} out of range [0, {num_experts})")
            return idx
    name = str(entry.get("name", "")).lower()
    for e_idx in range(num_experts):
        if name.startswith((f"e{e_idx}_", f"e{e_idx}-", f"expert{e_idx}_", f"expert{e_idx}-")) or name == f"e{e_idx}":
            return e_idx
    if num_experts == 3:
        # In `router_calib_3x1_families.json`, `e0_systems` -> 0, `e1_py_ts_web` -> 1, and all remaining
        # agent/tool/math/SWE/instruct families correspond to `e2_families.json` (Expert 2).
        return 2
    raise ValueError(
        f"Cannot infer specialist expert_idx for family {entry.get('name')!r} with num_experts={num_experts}; "
        "specify explicit 'expert_idx' in families JSON or use --expert-manifest"
    )


def _read_tokens_from_manifest_no_mmap(
    manifest_path: Path,
    num_tokens: int,
    *,
    seed_offset: int = 0,
) -> np.ndarray:
    """Read `num_tokens` contiguous `<u2` tokens from a manifest's train shards via `open('rb')` (zero `mmap`)."""
    m_path = Path(manifest_path).resolve(strict=True)
    manifest = load_manifest(m_path)
    shards = manifest_train_shards(manifest)
    if not shards:
        raise ValueError(f"No train shards listed in {m_path}")

    shard_files: list[tuple[Path, int]] = []
    total_avail = 0
    for s_info in shards:
        fname = s_info.get("file") or s_info.get("filename") or "train.bin"
        sp = _resolve_contained_direct_file(m_path.parent, fname, label="token shard")
        if not sp.is_file():
            raise FileNotFoundError(f"Missing token shard {sp} referenced by {m_path}")
        n_tok = int(sp.stat().st_size // 2)
        if n_tok > 0:
            shard_files.append((sp, n_tok))
            total_avail += n_tok
    if total_avail <= 0:
        raise ValueError(f"Zero tokens available across shards in {m_path}")

    collected: list[np.ndarray] = []
    needed = int(num_tokens)
    cur_pos = int(seed_offset) % total_avail
    while needed > 0:
        acc = 0
        for sp, s_toks in shard_files:
            if cur_pos < acc + s_toks:
                local_off = cur_pos - acc
                take = min(needed, s_toks - local_off)
                with sp.open("rb") as fh:
                    fh.seek(local_off * 2)
                    raw = fh.read(take * 2)
                arr = np.frombuffer(raw, dtype=np.dtype("<u2")).astype(np.int64, copy=True)
                if arr.size == 0:
                    raise RuntimeError(f"Unexpected empty read from {sp} at token offset {local_off}")
                collected.append(arr)
                needed -= int(arr.size)
                cur_pos = (cur_pos + int(arr.size)) % total_avail
                break
            acc += s_toks
    return np.concatenate(collected, axis=0)[:num_tokens]


def sample_stratified_domain_batches_no_mmap(
    *,
    num_experts: int,
    seq_len: int = 512,
    tokens_per_expert: int = 2048,
    families_path: Path | None = None,
    expert_manifests: dict[int, Path] | None = None,
    seed: int = 1337,
) -> list[DomainBatch]:
    """Build stratified calibration `DomainBatch`es with equal token quota per expert and zero `np.memmap`."""
    if seq_len < 8:
        raise ValueError(f"seq_len must be >= 8, got {seq_len}")
    seqs_per_expert = max(1, math.ceil(int(tokens_per_expert) / int(seq_len)))
    aligned_tokens_per_expert = seqs_per_expert * int(seq_len)

    by_expert: dict[int, list[tuple[Path, float]]] = {e: [] for e in range(num_experts)}
    if expert_manifests:
        for e_idx, mp in expert_manifests.items():
            if not (0 <= e_idx < num_experts):
                raise ValueError(f"expert index {e_idx} out of range [0, {num_experts})")
            by_expert[e_idx].append((Path(mp), 1.0))
    if families_path is not None:
        fams = json.loads(Path(families_path).read_text(encoding="utf-8"))
        if not isinstance(fams, list) or not fams:
            raise ValueError(f"Expected non-empty JSON list in {families_path}")
        for entry in fams:
            e_idx = _infer_family_expert_id(entry, num_experts)
            if not expert_manifests or e_idx not in expert_manifests:
                by_expert[e_idx].append((Path(entry["manifest"]), float(entry.get("weight", 1.0))))

    missing_experts = [e for e, items in by_expert.items() if not items]
    if missing_experts:
        raise ValueError(f"Missing calibration data manifests for specialist experts: {missing_experts}")

    batches: list[DomainBatch] = []
    for e_idx in range(num_experts):
        sources = by_expert[e_idx]
        total_w = sum(max(1e-9, w) for _, w in sources)
        expert_chunks: list[np.ndarray] = []
        allocated = 0
        for s_i, (mp, w) in enumerate(sources):
            if s_i == len(sources) - 1:
                quota = aligned_tokens_per_expert - allocated
            else:
                quota = max(1, int(round(aligned_tokens_per_expert * (max(1e-9, w) / total_w))))
                quota = min(quota, aligned_tokens_per_expert - allocated)
            if quota <= 0:
                continue
            h_seed = int(
                hashlib.sha256(f"{seed}:{e_idx}:{s_i}:{mp.name}".encode("utf-8")).hexdigest()[:12],
                16,
            )
            expert_chunks.append(_read_tokens_from_manifest_no_mmap(mp, quota, seed_offset=h_seed))
            allocated += quota
        if allocated < aligned_tokens_per_expert:
            pad_need = aligned_tokens_per_expert - allocated
            expert_chunks.append(_read_tokens_from_manifest_no_mmap(sources[0][0], pad_need, seed_offset=seed + 997))
        flat_tokens = np.concatenate(expert_chunks, axis=0)[:aligned_tokens_per_expert]
        seq_mat = torch.from_numpy(flat_tokens.reshape(seqs_per_expert, seq_len)).to(dtype=torch.long)
        dom_mat = torch.full((seqs_per_expert, seq_len), e_idx, dtype=torch.long)
        for row_i in range(seqs_per_expert):
            batches.append(
                DomainBatch(
                    input_ids=seq_mat[row_i : row_i + 1].contiguous(),
                    domain_ids=dom_mat[row_i : row_i + 1].contiguous(),
                )
            )
    return batches


def _collect_calibrated_state_updates(
    model: OrreryForCausalLM,
    *,
    include_down_proj: bool = False,
) -> dict[str, torch.Tensor]:
    """Extract `router.weight` (and optionally `experts.*.down_proj.weight`) for surgical safetensors rewrite."""
    updates: dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        clean_k = k.replace("._orig_mod.", ".").removeprefix("_orig_mod.")
        if clean_k.endswith(".ffn.router.weight") or (
            include_down_proj and ".ffn.experts." in clean_k and clean_k.endswith(".down_proj.weight")
        ):
            updates[clean_k] = v.detach().to(device="cpu")
    return updates


def calibrate_residual_health(
    model: OrreryForCausalLM,
    batches: Sequence[DomainBatch],
    *,
    seed: int = 1337,
    max_batches: int = 32,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Use deterministic validated domain batches to calibrate an attached health graft."""
    from orrery.residual_health_gate import (
        ResidualHealthConfig,
        ResidualHealthGraft,
        residual_health_checkpoint_state,
    )

    if not 1 <= max_batches <= 256:
        raise ValueError("health calibration max_batches must be in [1, 256]")
    graft = getattr(model, "_residual_health_graft", None)
    if graft is None:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            graft = ResidualHealthGraft(
                ResidualHealthConfig(hidden_size=int(model.config.hidden_size)),
                num_trunk_layers=len(model.model.trunk),
                attach_delta_cell=True,
            )
        parameter = next(model.parameters())
        # Keep calibrated_rms / calibrated_surprise in FP32 regardless of BF16/FP16 model weights.
        graft.to(device=parameter.device)
    device = next(model.parameters()).device
    clean_batches = [batch.input_ids.to(device=device) for batch in batches[:max_batches]]
    calibrated = graft.calibrate_baselines(model, clean_batches)
    state = residual_health_checkpoint_state(graft)
    return {
        "mode": "health-baselines",
        "calibrated_layers": {str(idx): rms for idx, rms in calibrated.items()},
        "calibration_batches": len(clean_batches),
        "runtime_repair_during_measurement": False,
    }, state


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", type=Path, required=True, help="Merged 3x1 HF checkpoint directory")
    ap.add_argument("--out", type=Path, required=True, help="Output calibrated HF checkpoint directory")
    ap.add_argument("--data-families", type=Path, default=None, help="Calibration families JSON (e.g. router_calib_3x1_families.json)")
    ap.add_argument(
        "--expert-manifest",
        action="append",
        default=[],
        help="Explicit `<expert_idx>=<manifest.json>` override (may be passed once per expert)",
    )
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--mode", choices=["router-ridge", "health-baselines"], default="router-ridge")
    ap.add_argument("--health-max-batches", type=int, default=32)
    ap.add_argument("--beta", type=float, default=1.0, help="RMS-matched router interpolation beta in [0, 1]")
    ap.add_argument(
        "--fold-down-scale",
        "--fit-expert-scales",
        dest="fit_expert_scales",
        action="store_true",
        help="Opt-in Step C down_proj box-constrained scale fold (OFF by default: A/B #10-Merge showed +0.0065 BPB "
        "after calibration, 0/3 seeds)",
    )
    ap.add_argument("--no-expert-scales", action="store_true", help="Deprecated no-op alias (scale fold is off by default)")
    ap.add_argument("--scale-min", type=float, default=0.75)
    ap.add_argument("--scale-max", type=float, default=1.10)
    ap.add_argument("--smoothing", type=float, default=0.02)
    ap.add_argument("--ridge-scale", type=float, default=1e-3)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--tokens-per-expert", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--receipt-out", type=Path, default=None)
    args = ap.parse_args(argv)
    if args.mode == "health-baselines" and not 1 <= args.health_max_batches <= 256:
        ap.error("--health-max-batches must be in [1, 256]")

    if args.data_families is None and not args.expert_manifest:
        ap.error("Provide --data-families and/or --expert-manifest <idx>=<manifest.json>")

    exp_manifests: dict[int, Path] = {}
    for spec in args.expert_manifest:
        if "=" not in spec:
            ap.error(f"Invalid --expert-manifest {spec!r}; expected <idx>=<manifest.json>")
        k_str, p_str = spec.split("=", 1)
        exp_manifests[int(k_str)] = Path(p_str)

    model, _st_dtypes = load_orrery_checkpoint_no_mmap(
        args.model, device=args.device, load_health_graft=(args.mode == "health-baselines")
    )
    batches = sample_stratified_domain_batches_no_mmap(
        num_experts=int(model.config.num_experts),
        seq_len=args.seq_len,
        tokens_per_expert=args.tokens_per_expert,
        families_path=args.data_families,
        expert_manifests=exp_manifests or None,
        seed=args.seed,
    )
    health_state = None
    fit_scales = bool(args.fit_expert_scales) and not args.no_expert_scales
    if args.mode == "health-baselines":
        report, health_state = calibrate_residual_health(
            model, batches, seed=args.seed, max_batches=args.health_max_batches,
        )
        updates = {}
    else:
        report = calibrate_3x1_router_ridge(
            model,
            batches,
            beta=args.beta,
            fit_expert_scales=fit_scales,
            scale_min=args.scale_min,
            scale_max=args.scale_max,
            smoothing=args.smoothing,
            ridge_scale=args.ridge_scale,
        )
        updates = _collect_calibrated_state_updates(
            model, include_down_proj=fit_scales and float(args.beta) > 0.0,
        )
        src_base_chk = os.path.realpath(str(args.model))
        src_pref_chk = src_base_chk if src_base_chk.endswith(os.sep) else (src_base_chk + os.sep)
        src_graft_raw = os.path.join(src_base_chk, "residual_health_graft.pt")
        src_graft_res = os.path.realpath(src_graft_raw) if not _is_reparse_point_or_symlink(src_graft_raw) else ""
        if (
            src_graft_res
            and src_graft_res.startswith(src_pref_chk)
            and os.path.normcase(src_graft_res).startswith(os.path.normcase(src_pref_chk))
            and os.path.isfile(src_graft_res)
        ):
            print(
                "WARNING: dropping stale residual_health_graft.pt during --mode router-ridge "
                "because router weights changed; re-run --mode health-baselines on the calibrated checkpoint.",
                file=sys.stderr,
            )
            report["residual_health_graft_dropped"] = True
            report["residual_health_graft_drop_reason"] = "router_weights_changed"
    report["source_model"] = str(Path(args.model).resolve())
    report["output_model"] = str(Path(args.out).resolve())
    report["seq_len"] = int(args.seq_len)
    report["tokens_per_expert"] = int(args.tokens_per_expert)
    report["seed"] = int(args.seed)

    del model
    _stream_rewrite_calibrated_checkpoint_no_mmap(
        args.model, args.out, updates, report, health_graft_state=health_state,
    )

    if args.receipt_out is not None:
        receipt_target = Path(args.receipt_out)
        if (
            receipt_target.name in ("", ".", "..")
            or any(ch in receipt_target.name for ch in ("/", "\\", ":", "\x00"))
            or _is_reparse_point_or_symlink(receipt_target)
        ):
            raise ValueError(f"Refusing unsafe --receipt-out path: {args.receipt_out}")
        receipt_parent_base = os.path.realpath(str(receipt_target.parent))
        receipt_parent_prefix = (
            receipt_parent_base if receipt_parent_base.endswith(os.sep) else (receipt_parent_base + os.sep)
        )
        os.makedirs(receipt_parent_base, exist_ok=True)
        receipt_final = os.path.realpath(os.path.join(receipt_parent_base, receipt_target.name))
        if (
            not receipt_final.startswith(receipt_parent_prefix)
            or not os.path.normcase(receipt_final).startswith(os.path.normcase(receipt_parent_prefix))
            or os.path.normcase(os.path.dirname(receipt_final)) != os.path.normcase(receipt_parent_base)
        ):
            raise ValueError(f"--receipt-out resolves outside {receipt_parent_base}")
        receipt_tmp_name = f".{receipt_target.name}.tmp_{os.getpid()}"
        receipt_tmp_raw = os.path.join(receipt_parent_base, receipt_tmp_name)
        if _is_reparse_point_or_symlink(receipt_tmp_raw):
            raise ValueError(f"Refusing symlink/reparse temp receipt path: {receipt_tmp_name!r}")
        receipt_tmp = os.path.realpath(receipt_tmp_raw)
        if (
            not receipt_tmp.startswith(receipt_parent_prefix)
            or not os.path.normcase(receipt_tmp).startswith(os.path.normcase(receipt_parent_prefix))
            or os.path.normcase(os.path.dirname(receipt_tmp)) != os.path.normcase(receipt_parent_base)
        ):
            raise ValueError(f"Temp receipt resolves outside {receipt_parent_base}")
        t_flags = (
            os.O_WRONLY | os.O_CREAT | os.O_EXCL
            | getattr(os, "O_BINARY", 0)
            | getattr(os, "O_NOFOLLOW", 0)
        )
        t_fd = os.open(receipt_tmp, t_flags, 0o600)
        try:
            with os.fdopen(t_fd, "w", encoding="utf-8", newline="\n") as tfh:
                t_fd = -1
                tfh.write(json.dumps(report, indent=2) + "\n")
                tfh.flush()
                os.fsync(tfh.fileno())
            os.replace(receipt_tmp, receipt_final)
        except BaseException:
            if t_fd >= 0:
                os.close(t_fd)
            try:
                if os.path.exists(receipt_tmp):
                    os.unlink(receipt_tmp)
            except OSError:
                pass
            raise

    if args.mode == "health-baselines":
        print(f"[HEALTH-CALIB] calibrated {len(report['calibrated_layers'])} layers -> {args.out}")
        return 0
    print(
        f"[RIDGE-CALIB] calibrated {report['routed_layers_calibrated']} layers (beta={report['beta']}): "
        f"MSE {report['mean_mse_before']:.6e} -> {report['mean_mse_after']:.6e} "
        f"({report['mse_reduction_ratio']:.4f}x) -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
