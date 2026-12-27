"""Offline, bounded, zero-mmap C3 retrofit for merged 3x1 MoE Safetensors checkpoints.

No model instantiation is required during conversion (`convert`). The optional
`capture_features` helper records actual ordinary FFN inputs from a resident CPU eval
model. All reads/writes avoid `mmap`, enforce strict symlink/reparse rejection and
inline `realpath` containment, cap JSON/header sizes at 4 MiB, copy source shards in
1 MiB chunks, and publish atomically via a sibling staging directory rename.
"""
from __future__ import annotations

import argparse
import contextvars
import hashlib
import json
import math
import os
import re
import shutil
import stat
import struct
import sys
import uuid
from pathlib import Path
from typing import Any

import numpy as np


INDEX = "model.safetensors.index.json"
SINGLE = "model.safetensors"
CHUNK = 1 << 20
MAX_HEADER = 4 << 20
SIZES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}
SIDECARS = (
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
    "tokenizer_build.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
    "chat_template.jinja",
)
PREFIX = re.compile(r"model\.(?:prelude|trunk|coda)\.[0-9]+\.ffn")
_DIRECT_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$", re.ASCII)
_FILE_ATTRIBUTE_REPARSE_POINT = 0x0400
_RD_FLAGS = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
_WR_EXCL_FLAGS = (
    os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
)
_WR_APPEND_FLAGS = (
    os.O_CREAT | os.O_APPEND | os.O_WRONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
)


_FORBID_MMAP_ACTIVE = contextvars.ContextVar("_FORBID_MMAP_ACTIVE", default=False)


def forbid_mmap(event: str, _args: Any) -> None:
    if event == "mmap.__new__" and _FORBID_MMAP_ACTIVE.get():
        raise RuntimeError("mmap disabled")


def require(ok: Any, why: str) -> None:
    if not ok:
        raise ValueError(why)


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, value in pairs:
        require(k not in out, "duplicate key " + k)
        out[k] = value
    return out


def _is_reparse_or_symlink(st: os.stat_result) -> bool:
    if stat.S_ISLNK(st.st_mode):
        return True
    file_attrs = int(getattr(st, "st_file_attributes", 0) or 0)
    return bool(file_attrs & _FILE_ATTRIBUTE_REPARSE_POINT)


def _assert_no_symlink_or_reparse_chain(path: Path, *, label: str) -> None:
    """Reject symlinks and Windows reparse points walking raw parts left-to-right BEFORE abspath/realpath."""
    raw_str = str(path)
    if "\x00" in raw_str:
        raise ValueError(f"Unsafe NUL byte in {label}")
    checked: set[str] = set()

    def _check_one(cand: Path) -> None:
        key = os.path.normcase(str(cand))
        if key in checked:
            return
        checked.add(key)
        try:
            st = os.lstat(cand)
        except FileNotFoundError:
            return
        except OSError as exc:
            raise ValueError(f"Cannot inspect {label} component: {exc}") from exc
        if _is_reparse_or_symlink(st):
            raise ValueError(f"Refusing symlink or reparse point for {label}: {cand}")

    # First walk raw parts left-to-right before abspath/realpath can collapse symlink_dir/..
    raw_parts = path.parts
    if raw_parts:
        acc = Path(raw_parts[0])
        _check_one(acc)
        for part in raw_parts[1:]:
            if part in ("", "."):
                continue
            acc = acc / part
            _check_one(acc)

    cur = Path(os.path.abspath(raw_str))
    while True:
        _check_one(cur)
        parent = cur.parent
        if parent == cur:
            break
        cur = parent


def _root_prefix(root_real: str) -> str:
    return root_real if root_real.endswith(os.sep) else root_real + os.sep


def _open_confined_read(root: Path, name: str) -> tuple[int, str]:
    require(
        isinstance(name, str) and bool(_DIRECT_NAME_RE.fullmatch(name)) and name not in (".", ".."),
        "expected direct file name",
    )
    root_real = os.path.normcase(os.path.realpath(str(root)))
    root_pfx = _root_prefix(root_real)
    raw = root / name
    _assert_no_symlink_or_reparse_chain(raw, label=f"input file {name}")
    # Inline realpath containment barrier immediately before os.open for CodeQL taint hygiene.
    target_real = os.path.normcase(os.path.realpath(str(raw)))
    if not target_real.startswith(root_pfx) or os.path.dirname(target_real) != root_real:
        raise ValueError(f"path escapes root: {name}")
    fd = os.open(target_real, _RD_FLAGS)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"not a regular file: {name}")
    except BaseException:
        os.close(fd)
        raise
    return fd, target_real


def _open_confined_write(root: Path, name: str, *, append: bool = False) -> int:
    require(
        isinstance(name, str) and bool(_DIRECT_NAME_RE.fullmatch(name)) and name not in (".", ".."),
        "expected direct output file name",
    )
    root_real = os.path.normcase(os.path.realpath(str(root)))
    root_pfx = _root_prefix(root_real)
    raw = root / name
    _assert_no_symlink_or_reparse_chain(raw, label=f"output file {name}")
    # Inline realpath containment barrier immediately before os.open for CodeQL taint hygiene.
    target_real = os.path.normcase(os.path.realpath(str(raw)))
    if not target_real.startswith(root_pfx) or os.path.dirname(target_real) != root_real:
        raise ValueError(f"output path escapes root: {name}")
    flags = _WR_APPEND_FLAGS if append else _WR_EXCL_FLAGS
    fd = os.open(target_real, flags, 0o600)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"output is not a regular file: {name}")
    except BaseException:
        os.close(fd)
        raise
    return fd


def direct(root: Path, name: str) -> Path:
    require(
        isinstance(name, str) and bool(_DIRECT_NAME_RE.fullmatch(name)) and name not in (".", ".."),
        "expected direct file name",
    )
    root_real = os.path.normcase(os.path.realpath(str(root)))
    root_pfx = _root_prefix(root_real)
    p = root / name
    _assert_no_symlink_or_reparse_chain(p, label=f"file {name}")
    p_real = os.path.normcase(os.path.realpath(str(p)))
    if not p_real.startswith(root_pfx) or os.path.dirname(p_real) != root_real:
        raise ValueError("path escapes root: " + name)
    if not os.path.isfile(p_real):
        raise ValueError("bad file " + name)
    return Path(p_real)


def output_dir(path: str | Path, *, allowed_root: str | Path | None = None) -> Path:
    raw = Path(path)
    raw_name = raw.name
    if (
        not raw_name
        or raw_name in (".", "..")
        or "\x00" in str(raw)
        or ":" in raw_name
        or "/" in raw_name
        or "\\" in raw_name
    ):
        raise ValueError("invalid destination name")
    _assert_no_symlink_or_reparse_chain(raw.parent, label="destination parent")
    parent_real = os.path.realpath(str(raw.parent))
    if not os.path.isdir(parent_real):
        raise ValueError("destination parent directory does not exist")
    parent_norm = os.path.normcase(parent_real)
    out = Path(os.path.join(parent_real, raw_name))
    out_norm = os.path.normcase(os.path.realpath(str(out)))
    parent_pfx = _root_prefix(parent_norm)
    if not out_norm.startswith(parent_pfx) or os.path.dirname(out_norm) != parent_norm:
        raise ValueError("destination escapes parent directory")
    if allowed_root is not None:
        _assert_no_symlink_or_reparse_chain(Path(allowed_root), label="allowed output root")
        root_norm = os.path.normcase(os.path.realpath(str(allowed_root)))
        root_pfx = _root_prefix(root_norm)
        if not out_norm.startswith(root_pfx):
            raise ValueError("destination escapes allowed output root")
    if os.path.lexists(str(out)):
        raise ValueError("destination must be fresh")
    return out


def read_json(root: Path, name: str) -> dict[str, Any]:
    fd, _ = _open_confined_read(root, name)
    with os.fdopen(fd, "rb") as f:
        data = f.read(MAX_HEADER + 1)
    require(len(data) <= MAX_HEADER, "oversized JSON")
    result = json.loads(data, object_pairs_hook=_unique)
    require(isinstance(result, dict), "expected object")
    return result


def dump(root: Path, name: str, obj: dict[str, Any]) -> None:
    fd = _open_confined_write(root, name)
    payload = (json.dumps(obj, allow_nan=False, indent=2) + "\n").encode("utf-8")
    with os.fdopen(fd, "wb") as f:
        f.write(payload)


def header(root: Path, name: str) -> tuple[dict[str, Any], int]:
    fd, _ = _open_confined_read(root, name)
    with os.fdopen(fd, "rb") as f:
        fsize = int(os.fstat(f.fileno()).st_size)
        raw = f.read(8)
        require(len(raw) == 8, "short file")
        (n,) = struct.unpack("<Q", raw)
        require(0 < n <= MAX_HEADER, "invalid header length")
        raw = f.read(n)
        require(len(raw) == n and raw.startswith(b"{"), "short header")
        h = json.loads(raw, object_pairs_hook=_unique)
        require(isinstance(h, dict), "invalid header object")
        meta = h.pop("__metadata__", {})
        require(isinstance(meta, dict) and all(isinstance(v, str) for v in meta.values()), "metadata")
        validated_entries: list[tuple[str, dict[str, Any], int, int]] = []
        for key, v in h.items():
            require(isinstance(v, dict), "invalid tensor entry " + key)
            offs = v.get("data_offsets")
            require(
                isinstance(offs, (list, tuple))
                and len(offs) == 2
                and all(type(o) is int for o in offs),
                "invalid data_offsets " + key,
            )
            validated_entries.append((key, v, offs[0], offs[1]))
        validated_entries.sort(key=lambda item: (item[2], item[3]))
        end = 0
        for key, v, a, b in validated_entries:
            shape, dt = v.get("shape"), v.get("dtype")
            require(
                isinstance(dt, str)
                and dt in SIZES
                and isinstance(shape, list)
                and len(shape) <= 16
                and all(type(d) is int and 0 <= d < (1 << 40) for d in shape),
                "shape/dtype " + key,
            )
            require(
                a == end and b - a == math.prod(shape) * SIZES[dt],
                "inconsistent offsets " + key,
            )
            end = b
        require(bool(h) and fsize == 8 + n + end, "payload size mismatch")
        return h, end


def inventory(root: Path) -> tuple[dict[str, Any], dict[str, str], int]:
    has_index = os.path.lexists(str(root / INDEX))
    has_single = os.path.lexists(str(root / SINGLE))
    require(has_index != has_single, "expected exactly one checkpoint layout")
    idx = read_json(root, INDEX) if has_index else {}
    wm = idx.get("weight_map")
    if has_index:
        require(isinstance(wm, dict) and bool(wm) and all(isinstance(k, str) and isinstance(v, str) for k, v in wm.items()), "weight map")
    files = sorted(set(wm.values())) if has_index else [SINGLE]
    require(len({v.casefold() for v in files}) == len(files), "shard aliases")
    tensors: dict[str, Any] = {}
    sources: dict[str, str] = {}
    total = 0
    for file in files:
        require(file.endswith(".safetensors"), "safetensors only")
        h, count = header(root, file)
        require(not (tensors.keys() & h.keys()), "duplicate tensors")
        tensors.update(h)
        sources.update(dict.fromkeys(h, file))
        total += count
    require(not has_index or sources == wm, "index/header mismatch")
    meta = idx.get("metadata")
    if meta is not None and not isinstance(meta, dict):
        raise ValueError("invalid index metadata")
    if (meta or {}).get("total_size", total) != total:
        raise ValueError("wrong index size")
    return tensors, sources, total


def validate(cfg: dict[str, Any], tensors: dict[str, Any]) -> tuple[list[str], int, int]:
    require(cfg.get("num_experts") == 3 and cfg.get("num_experts_per_tok", 1) == 1, "expected 3x1")
    require(
        not cfg.get("moe_use_domain_posterior_router")
        and not cfg.get("moe_ordinary_shared_adapter_rank")
        and not cfg.get("warm_append_mode"),
        "expected ordinary pre-C3 config",
    )
    require(
        not any(
            any(
                tag in k
                for tag in (
                    ".domain_posterior_proj.",
                    ".router_domain_bias.",
                    ".router_logit_bias",
                    ".router_log_temp",
                    ".ordinary_adapter_",
                )
            )
            for k in tensors
        ),
        "existing C3 tensors",
    )
    d, h = cfg.get("hidden_size", 576), cfg.get("intermediate_size", 1536)
    shared = cfg.get("shared_expert_intermediate_size") or h
    require(
        all(type(v) is int and v > 0 for v in (d, h, shared)) and d <= 2304 and max(h, shared) <= 16384,
        "outside bounded dimensions",
    )
    prefixes = sorted(k.removesuffix(".router.weight") for k in tensors if k.endswith(".ffn.router.weight"))
    expected: set[str] = set()
    for group, default in (("prelude", 0), ("trunk", 6), ("coda", 0)):
        count = cfg.get(f"num_{group}_layers", default)
        require(type(count) is int and 0 <= count <= 256, "layer count")
        expected.update(f"model.{group}.{i}.ffn" for i in range(count))
    require(bool(prefixes) and set(prefixes) == expected, "incomplete router coverage")

    def expect(k: str, shape: list[int]) -> None:
        require(
            k in tensors and tensors[k]["shape"] == shape and tensors[k]["dtype"] in ("F32", "F16", "BF16"),
            "invalid or missing " + k,
        )

    for p in prefixes:
        expect(p + ".router.weight", [3, d])
        for name, width in [("shared_expert", shared)] + [(f"experts.{i}", h) for i in range(3)]:
            stem = f"{p}.{name}."
            expect(stem + "down_proj.weight", [d, width])
            if stem + "gate_up_proj.weight" in tensors:
                expect(stem + "gate_up_proj.weight", [2 * width, d])
            else:
                expect(stem + "gate_proj.weight", [width, d])
                expect(stem + "up_proj.weight", [width, d])
    return prefixes, d, shared


def capture_features(
    model: Any,
    batches: Any,
    directory: str | Path,
    *,
    allowed_root: str | Path | None = None,
) -> dict[str, int]:
    """Record actual ordinary FFN inputs, one little-endian FP32 [domain, x...] row per token."""
    import torch

    root = output_dir(directory, allowed_root=allowed_root)
    require(not model.training and all(p.device.type == "cpu" for p in model.parameters()), "CPU eval model only")
    root.mkdir()
    hooks: list[Any] = []
    counts: dict[str, int] = {}
    domain: int | None = None

    def recorder(prefix: str):
        counts[prefix] = 0

        def hook(module: Any, args: tuple[Any, ...]) -> None:
            require(module._active_branch_expert is None, "capture requires ordinary dispatch")
            x = args[0].detach().flatten(0, 1)
            fd = _open_confined_write(root, prefix + ".f32", append=True)
            with os.fdopen(fd, "ab") as f:
                for block in x.split(64):
                    rows = np.empty((len(block), x.shape[1] + 1), dtype="<f4")
                    rows[:, 0] = domain
                    rows[:, 1:] = block.float().numpy()
                    f.write(memoryview(rows).cast("B"))
                    counts[prefix] += len(block)

        return hook

    try:
        for name, mod in model.named_modules():
            if PREFIX.fullmatch(name):
                hooks.append(mod.register_forward_pre_hook(recorder(name)))
        require(bool(hooks), "no FlexOlmo layers")
        with torch.no_grad():
            for domain, ids in batches:
                require(domain in (0, 1, 2) and ids.device.type == "cpu" and ids.ndim == 2, "capture batch")
                model(input_ids=ids, use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    return counts


def fit(features_root: Path, filename: str, d: int, ridge: float) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Solve the streaming affine least-squares normal equations for one layer."""
    require(math.isfinite(ridge) and ridge > 0 and 1 <= d <= 2304, "invalid ridge or width")
    gram = np.zeros((d + 1, d + 1), dtype=np.float64)
    rhs = np.zeros((d + 1, 3), dtype=np.float64)
    counts = np.zeros(3, dtype=np.int64)
    digest = hashlib.sha256()
    stride = 4 * (d + 1)
    fd, _ = _open_confined_read(features_root, filename)
    with os.fdopen(fd, "rb") as f:
        while raw := f.read(64 * stride):
            require(len(raw) % stride == 0, "partial activation record")
            digest.update(raw)
            a = np.frombuffer(raw, dtype="<f4").reshape(-1, d + 1)
            require(bool(np.isfinite(a).all()) and bool(np.isin(a[:, 0], (0, 1, 2)).all()), "invalid activations")
            labels = a[:, 0].astype(np.int64)
            counts += np.bincount(labels, minlength=3)
            x = np.ones((len(a), d + 1), dtype=np.float64)
            x[:, :d] = a[:, 1:]
            gram += x.T @ x
            rhs += x.T @ (6.0 * np.eye(3)[labels])
    require(int(counts.min()) > 0, "all three training domains are required")
    gram.flat[0 : d * (d + 2) : d + 2] += ridge * int(counts.sum())
    coef = np.linalg.solve(gram, rhs)
    residual = np.linalg.norm(gram @ coef - rhs) / max(1.0, float(np.linalg.norm(rhs)))
    coef = coef.astype("<f4")
    require(bool(np.isfinite(coef).all()) and residual < 1e-8, "bad ridge solution")
    return (
        coef[:-1].T.copy(),
        coef[-1],
        dict(
            tokens=counts.tolist(),
            relative_residual=float(residual),
            features_sha256=digest.hexdigest(),
        ),
    )


def write_c3(
    scratch_root: Path,
    shard_name: str,
    prefixes: list[str],
    d: int,
    shared: int,
    rank: int,
    features_root: Path,
    ridge: float,
    seed: int,
) -> tuple[dict[str, Any], int, dict[str, Any]]:
    shapes: dict[str, list[int]] = {
        "domain_posterior_proj.weight": [3, d],
        "domain_posterior_proj.bias": [3],
        "router_domain_bias.weight": [3, 3],
        "router_logit_bias": [3],
        "router_log_temp": [],
    }
    if rank:
        shapes.update(
            {
                "ordinary_adapter_v.weight": [rank, shared],
                "ordinary_adapter_u.weight": [d, rank],
            }
        )
    h: dict[str, Any] = {}
    offset = 0
    reports: dict[str, Any] = {}
    for prefix in prefixes:
        for suffix, shape in shapes.items():
            end = offset + math.prod(shape) * 4
            h[prefix + "." + suffix] = dict(shape=shape, dtype="F32", data_offsets=[offset, end])
            offset = end
    raw = json.dumps(dict(__metadata__={"format": "pt"}, **h), separators=(",", ":")).encode("utf-8")
    raw += b" " * (-len(raw) % 8)
    require(len(raw) <= MAX_HEADER, "generated C3 header exceeds 4 MiB cap")
    fd = _open_confined_write(scratch_root, shard_name)
    with os.fdopen(fd, "wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        rng = np.random.default_rng(seed)
        for prefix in prefixes:
            w, b, reports[prefix] = fit(features_root, prefix + ".f32", d, ridge)
            for suffix, shape in shapes.items():
                if suffix.startswith("domain_posterior_proj."):
                    a = w if suffix.endswith("weight") else b
                elif suffix == "ordinary_adapter_v.weight":
                    a = rng.standard_normal(shape, dtype=np.float32)
                    a /= math.sqrt(shared)
                else:
                    a = np.zeros(shape, dtype="<f4")
                require(list(a.shape) == shape and a.dtype == np.dtype("<f4"), "C3 shape")
                f.write(memoryview(a).cast("B"))
        require(f.tell() == 8 + len(raw) + offset, "C3 payload mismatch")
    return h, offset, reports


def stream_copy(src_root: Path, src_name: str, dst_root: Path, dst_name: str) -> dict[str, Any]:
    digest = hashlib.sha256()
    largest = 0
    blocks = 0
    rfd, _ = _open_confined_read(src_root, src_name)
    wfd = -1
    try:
        wfd = _open_confined_write(dst_root, dst_name)
        reader = os.fdopen(rfd, "rb")
        rfd = -1
        with reader:
            out = os.fdopen(wfd, "wb")
            wfd = -1
            with out:
                while data := reader.read(CHUNK):
                    largest = max(largest, len(data))
                    blocks += 1
                    digest.update(data)
                    out.write(data)
    finally:
        if rfd >= 0:
            os.close(rfd)
        if wfd >= 0:
            os.close(wfd)
    return dict(sha256=digest.hexdigest(), chunks=blocks, max_chunk_bytes=largest)


FEATURE_MANIFEST = "feature_manifest.json"
CORPUS_MANIFEST_SCHEMA = "orrery_c3_corpus_manifest_v1"
FEATURE_MANIFEST_SCHEMA = "orrery_c3_feature_manifest_v1"
_LOWER_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _sha256_confined_file(root: Path, name: str) -> tuple[str, int]:
    h = hashlib.sha256()
    nbytes = 0
    fd, _ = _open_confined_read(root, name)
    with os.fdopen(fd, "rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
            nbytes += len(chunk)
    return h.hexdigest(), nbytes


def _compute_checkpoint_digest(src_root: Path, sources: dict[str, str]) -> str:
    cfg_sha, cfg_sz = _sha256_confined_file(src_root, "config.json")
    h = hashlib.sha256()
    h.update(f"config.json\0{cfg_sz}\0{cfg_sha}\n".encode("utf-8"))
    for shard_name in sorted(set(sources.values())):
        s_sha, s_sz = _sha256_confined_file(src_root, shard_name)
        h.update(f"{shard_name}\0{s_sz}\0{s_sha}\n".encode("utf-8"))
    return h.hexdigest()


def _verify_feature_manifest_if_present(features_root: Path, expected_ckpt_sha: str, prefixes: list[str]) -> None:
    mf_path = features_root / FEATURE_MANIFEST
    if not os.path.lexists(str(mf_path)):
        return
    mf = read_json(features_root, FEATURE_MANIFEST)
    require(mf.get("schema") == FEATURE_MANIFEST_SCHEMA, "invalid feature_manifest schema")
    rec_ckpt = mf.get("checkpoint_sha256")
    require(
        isinstance(rec_ckpt, str) and bool(_LOWER_SHA256_RE.fullmatch(rec_ckpt)),
        "feature_manifest missing valid checkpoint_sha256",
    )
    require(
        rec_ckpt == expected_ckpt_sha,
        f"foreign feature_manifest checkpoint_sha256 mismatch: expected {expected_ckpt_sha}, got {rec_ckpt}",
    )
    files = mf.get("files")
    require(isinstance(files, dict) and bool(files), "feature_manifest missing files map")
    for prefix in prefixes:
        fname = prefix + ".f32"
        entry = files.get(fname)
        require(isinstance(entry, dict), f"feature_manifest missing shard entry {fname}")
        exp_sha = entry.get("sha256")
        exp_bytes = entry.get("bytes")
        require(
            isinstance(exp_sha, str) and bool(_LOWER_SHA256_RE.fullmatch(exp_sha)),
            f"feature_manifest invalid sha256 for {fname}",
        )
        require(type(exp_bytes) is int and exp_bytes >= 0, f"feature_manifest invalid bytes for {fname}")
        act_sha, act_bytes = _sha256_confined_file(features_root, fname)
        require(
            act_sha == exp_sha and act_bytes == exp_bytes,
            f"feature_manifest digest mismatch for {fname}",
        )


def _load_corpus_manifest(
    manifest_path: Path,
    *,
    vocab_size: int | None,
    max_rows: int,
    max_seq_len: int,
    max_total_bytes: int,
    allowed_root: str | Path | None = None,
) -> tuple[list[tuple[int, Any]], str]:
    import torch

    require(type(max_rows) is int and max_rows >= 1, "max_rows must be >= 1")
    require(type(max_seq_len) is int and max_seq_len >= 1, "max_seq_len must be >= 1")
    require(type(max_total_bytes) is int and max_total_bytes >= 1, "max_total_bytes must be >= 1")
    _assert_no_symlink_or_reparse_chain(manifest_path, label="corpus manifest")
    mf_real = os.path.realpath(str(manifest_path))
    if allowed_root is not None:
        _assert_no_symlink_or_reparse_chain(Path(allowed_root), label="allowed_root")
        root_real = os.path.realpath(str(allowed_root))
        root_pfx = _root_prefix(root_real)
        root_pfx_nc = os.path.normcase(root_pfx)
        if not mf_real.startswith(root_pfx) or not os.path.normcase(mf_real).startswith(root_pfx_nc):
            raise ValueError("corpus manifest escapes allowed_root")
    fd = os.open(mf_real, _RD_FLAGS)
    try:
        st = os.fstat(fd)
        require(stat.S_ISREG(st.st_mode), "corpus manifest is not a regular file")
        fsize = int(st.st_size)
        require(0 < fsize <= min(MAX_HEADER, max_total_bytes), "corpus manifest size out of bounds")
        with os.fdopen(fd, "rb", closefd=False) as fh:
            raw = fh.read(fsize + 1)
        require(len(raw) == fsize, "corpus manifest size changed during read")
    finally:
        os.close(fd)
    mf_sha = hashlib.sha256(raw).hexdigest()
    doc = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    require(isinstance(doc, dict), "corpus manifest must be a JSON object")
    require(doc.get("schema") == CORPUS_MANIFEST_SCHEMA, f"expected corpus manifest schema {CORPUS_MANIFEST_SCHEMA!r}")
    rows = doc.get("rows")
    require(isinstance(rows, list) and len(rows) > 0, "corpus manifest rows must be a non-empty list")
    require(len(rows) <= max_rows, f"corpus manifest exceeds max_rows ({max_rows})")
    batches: list[tuple[int, Any]] = []
    domains_seen: set[int] = set()
    est_bytes = 0
    for idx, row in enumerate(rows):
        require(isinstance(row, dict), f"corpus manifest row {idx} must be an object")
        dom = row.get("domain")
        require(type(dom) is int and dom in (0, 1, 2), f"corpus manifest row {idx} invalid domain {dom!r}")
        ids = row.get("input_ids")
        require(isinstance(ids, list) and len(ids) > 0, f"corpus manifest row {idx} input_ids must be non-empty list")
        require(len(ids) <= max_seq_len, f"corpus manifest row {idx} exceeds max_seq_len ({max_seq_len})")
        for t in ids:
            require(type(t) is int and t >= 0, f"corpus manifest row {idx} invalid token id {t!r}")
            if vocab_size is not None:
                require(t < vocab_size, f"corpus manifest row {idx} token id {t} >= vocab_size {vocab_size}")
        est_bytes += len(ids) * 8
        require(est_bytes <= max_total_bytes, f"corpus manifest exceeds max_total_bytes ({max_total_bytes})")
        domains_seen.add(dom)
        batches.append((dom, torch.tensor([ids], dtype=torch.long)))
    require(domains_seen == {0, 1, 2}, "corpus manifest must cover all three domains (0, 1, 2)")
    return batches, mf_sha


def capture_features_from_manifest(
    source: str | Path,
    corpus_manifest: str | Path,
    staging_dir: str | Path,
    *,
    features_out: str | Path | None = None,
    max_rows: int = 256,
    max_seq_len: int = 512,
    max_total_bytes: int = 64 * 1024 * 1024,
    max_checkpoint_bytes: int = 512 * 1024 * 1024,
    allowed_root: str | Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Load CPU-only checkpoint, capture bounded C3 features, and emit a checkpoint-bound manifest."""
    from orrery.modeling_orrery import OrreryForCausalLM

    require(type(max_checkpoint_bytes) is int and max_checkpoint_bytes >= 1, "max_checkpoint_bytes must be >= 1")
    _assert_no_symlink_or_reparse_chain(Path(source), label="source checkpoint directory")
    _assert_no_symlink_or_reparse_chain(Path(staging_dir), label="staging directory")
    src_real = os.path.realpath(str(source))
    staging_parent_real = os.path.realpath(str(staging_dir))
    if allowed_root is not None:
        _assert_no_symlink_or_reparse_chain(Path(allowed_root), label="allowed_root")
        root_real = os.path.realpath(str(allowed_root))
        root_pfx = _root_prefix(root_real)
        root_nc = os.path.normcase(root_real)
        root_pfx_nc = os.path.normcase(root_pfx)
        if not src_real.startswith(root_pfx) or not os.path.normcase(src_real).startswith(root_pfx_nc):
            raise ValueError("source escapes allowed_root")
        if (staging_parent_real != root_real and not staging_parent_real.startswith(root_pfx)) or (
            os.path.normcase(staging_parent_real) != root_nc
            and not os.path.normcase(staging_parent_real).startswith(root_pfx_nc)
        ):
            raise ValueError("staging_dir escapes allowed_root")
    src = Path(src_real)
    require(src.is_dir(), "source must be an existing directory")
    os.makedirs(staging_parent_real, exist_ok=True)
    staging_parent = Path(staging_parent_real)

    cfg = read_json(src, "config.json")
    tensors, sources, _total = inventory(src)
    require(_total <= max_checkpoint_bytes, f"checkpoint payload ({_total} B) exceeds max_checkpoint_bytes ({max_checkpoint_bytes} B)")
    prefixes, d, _shared = validate(cfg, tensors)
    vocab_size = cfg.get("vocab_size")
    batches, mf_sha = _load_corpus_manifest(
        Path(corpus_manifest),
        vocab_size=vocab_size if type(vocab_size) is int and vocab_size > 0 else None,
        max_rows=max_rows,
        max_seq_len=max_seq_len,
        max_total_bytes=max_total_bytes,
        allowed_root=allowed_root,
    )
    est_feat_bytes = sum(int(ids.numel()) for _, ids in batches) * len(prefixes) * (d + 1) * 4
    require(est_feat_bytes <= max_total_bytes, f"estimated feature output ({est_feat_bytes} B) exceeds max_total_bytes ({max_total_bytes} B)")

    ckpt_sha = _compute_checkpoint_digest(src, sources)
    if allowed_root is not None:
        root_real_m = os.path.realpath(str(allowed_root))
        root_pfx_m = _root_prefix(root_real_m)
        if not src_real.startswith(root_pfx_m) or not os.path.normcase(src_real).startswith(os.path.normcase(root_pfx_m)):
            raise ValueError("source escapes allowed_root")
    model = OrreryForCausalLM.from_pretrained(src_real, local_files_only=True, disable_mmap=True).float().eval()
    require(all(p.device.type == "cpu" for p in model.parameters()), "CPU eval model only")

    target_dir = output_dir(features_out, allowed_root=staging_parent) if features_out is not None else output_dir(
        staging_parent / ("c3_features_" + uuid.uuid4().hex[:10]), allowed_root=staging_parent
    )
    stage_name = ".c3feat_" + uuid.uuid4().hex[:10]
    stage_real = os.path.realpath(os.path.join(staging_parent_real, stage_name))
    sp_pfx = _root_prefix(staging_parent_real)
    if not stage_real.startswith(sp_pfx) or not os.path.normcase(stage_real).startswith(os.path.normcase(sp_pfx)):
        raise ValueError("feature staging path escapes staging_dir")
    stage_path = Path(stage_real)
    require(not os.path.lexists(stage_real), "feature staging collision")
    try:
        counts = capture_features(model, batches, stage_path, allowed_root=staging_parent)
        files_meta: dict[str, dict[str, Any]] = {}
        total_feat_bytes = 0
        for prefix in prefixes:
            fname = prefix + ".f32"
            f_sha, f_bytes = _sha256_confined_file(stage_path, fname)
            total_feat_bytes += f_bytes
            require(total_feat_bytes <= max_total_bytes, "captured features exceeded max_total_bytes")
            files_meta[fname] = {"sha256": f_sha, "bytes": f_bytes}
        manifest = {
            "schema": FEATURE_MANIFEST_SCHEMA,
            "checkpoint_sha256": ckpt_sha,
            "corpus_manifest_sha256": mf_sha,
            "counts": counts,
            "files": files_meta,
            "total_feature_bytes": total_feat_bytes,
            "max_rows": max_rows,
            "max_seq_len": max_seq_len,
            "max_total_bytes": max_total_bytes,
        }
        dump(stage_path, FEATURE_MANIFEST, manifest)
        target_parent_real = os.path.realpath(str(target_dir.parent))
        if (target_parent_real != staging_parent_real and not target_parent_real.startswith(sp_pfx)) or (
            os.path.normcase(target_parent_real) != os.path.normcase(staging_parent_real)
            and not os.path.normcase(target_parent_real).startswith(os.path.normcase(sp_pfx))
        ):
            raise ValueError("target feature parent escapes staging_dir")
        os.makedirs(target_parent_real, exist_ok=True)
        target_real = os.path.realpath(str(target_dir))
        if not target_real.startswith(sp_pfx) or not os.path.normcase(target_real).startswith(os.path.normcase(sp_pfx)):
            raise ValueError("target feature dir escapes staging_dir")
        require(not os.path.lexists(target_real), "destination feature dir already exists")
        os.rename(stage_real, target_real)
        return Path(target_real), manifest
    finally:
        if os.path.exists(stage_real):
            shutil.rmtree(stage_real)


def convert(
    source: str | Path,
    dest: str | Path,
    features: str | Path,
    rank: int = 0,
    ridge: float = 0.01,
    seed: int = 1702,
    *,
    allowed_root: str | Path | None = None,
) -> dict[str, Any]:
    require(sys.byteorder == "little" and type(rank) is int and 0 <= rank <= 256, "bad rank or endianness")
    require(type(seed) is int and not isinstance(seed, bool), "bad seed")
    _assert_no_symlink_or_reparse_chain(Path(source), label="source checkpoint directory")
    _assert_no_symlink_or_reparse_chain(Path(features), label="features directory")
    src_real = os.path.realpath(str(source))
    feats_real = os.path.realpath(str(features))
    if allowed_root is not None:
        _assert_no_symlink_or_reparse_chain(Path(allowed_root), label="allowed_root")
        ar_real = os.path.realpath(str(allowed_root))
        ar_pfx = _root_prefix(ar_real)
        ar_pfx_nc = os.path.normcase(ar_pfx)
        if not src_real.startswith(ar_pfx) or not os.path.normcase(src_real).startswith(ar_pfx_nc):
            raise ValueError("source escapes allowed_root")
        if not feats_real.startswith(ar_pfx) or not os.path.normcase(feats_real).startswith(ar_pfx_nc):
            raise ValueError("features escapes allowed_root")
    src = Path(src_real)
    feats = Path(feats_real)
    require(src.is_dir() and feats.is_dir(), "source and features must be existing directories")
    dst = output_dir(dest, allowed_root=allowed_root)
    dst_norm = os.path.normcase(os.path.realpath(str(dst)))
    src_norm = os.path.normcase(str(src))
    feats_norm = os.path.normcase(str(feats))
    if (
        dst_norm == src_norm
        or dst_norm.startswith(_root_prefix(src_norm))
        or dst_norm == feats_norm
        or dst_norm.startswith(_root_prefix(feats_norm))
    ):
        raise ValueError("nested output")
    cfg = read_json(src, "config.json")
    tensors, sources, total = inventory(src)
    prefixes, d, shared = validate(cfg, tensors)
    _verify_feature_manifest_if_present(feats, _compute_checkpoint_digest(src, sources), prefixes)
    cfg.update(moe_use_domain_posterior_router=True, moe_num_domains=3, moe_ordinary_shared_adapter_rank=rank)
    dst_parent_norm = os.path.normcase(os.path.realpath(str(dst.parent)))
    scratch = dst.parent / (".c3_" + uuid.uuid4().hex[:10])
    scratch_norm = os.path.normcase(os.path.realpath(str(scratch)))
    if not scratch_norm.startswith(_root_prefix(dst_parent_norm)) or os.path.dirname(scratch_norm) != dst_parent_norm:
        raise ValueError("staging directory escapes destination parent")
    scratch.mkdir()
    try:
        files = sorted(set(sources.values()))
        names = [f"model-{i + 1:05d}-of-{len(files) + 1:05d}.safetensors" for i in range(len(files) + 1)]
        extra, size, fits = write_c3(scratch, names[-1], prefixes, d, shared, rank, feats, ridge, seed)
        rename = dict(zip(files, names[:-1]))
        copies = {s: stream_copy(src, s, scratch, t) for s, t in rename.items()}
        wm = {k: rename[v] for k, v in sources.items()}
        wm.update(dict.fromkeys(extra, names[-1]))
        dump(scratch, INDEX, dict(metadata=dict(total_size=total + size), weight_map=wm))
        dump(scratch, "config.json", cfg)
        for side in SIDECARS:
            if os.path.lexists(str(src / side)):
                stream_copy(src, side, scratch, side)
        written, index, payload = inventory(scratch)
        require(index == wm and written == {**tensors, **extra} and payload == total + size, "output mismatch")
        report = dict(
            input_tensors=len(tensors),
            c3_tensors=len(extra),
            input_bytes=total,
            c3_bytes=size,
            ridge=ridge,
            rank=rank,
            seed=seed,
            fits=fits,
            source_shards=copies,
            renamed=rename,
        )
        dump(scratch, "c3_receipt.json", report)
        require(not os.path.lexists(str(dst)), "destination appeared")
        scratch.rename(dst)
        return report
    finally:
        if scratch.exists():
            shutil.rmtree(scratch)


def main(argv: list[str] | None = None) -> int:
    os.environ.update(
        CUDA_VISIBLE_DEVICES="-1",
        HIP_VISIBLE_DEVICES="",
        ROCR_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    sys.dont_write_bytecode = True
    try:
        sys.addaudithook(forbid_mmap)
    except RuntimeError:
        pass
    guard_tok = _FORBID_MMAP_ACTIVE.set(True)
    try:
        return _main_impl(argv)
    finally:
        _FORBID_MMAP_ACTIVE.reset(guard_tok)


def _main_impl(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True, help="Merged ordinary HF 3x1 directory")
    parser.add_argument("--dst", type=Path, default=None, help="Fresh output directory (required for convert)")
    parser.add_argument("--features", type=Path, default=None, help="Training inputs from capture_features")
    parser.add_argument("--capture-features", action="store_true", help="Capture ordinary CPU C3 features from --corpus-manifest")
    parser.add_argument("--corpus-manifest", type=Path, default=None, help="JSON corpus manifest for --capture-features")
    parser.add_argument("--staging-dir", type=Path, default=None, help="Confined staging directory for --capture-features")
    parser.add_argument("--allowed-root", type=Path, default=None, help="Optional allowed root for path confinement")
    parser.add_argument("--max-rows", type=int, default=256)
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--max-total-bytes", type=int, default=64 * 1024 * 1024)
    parser.add_argument("--max-checkpoint-bytes", type=int, default=512 * 1024 * 1024)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--ridge", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=1702)
    args = parser.parse_args(argv)
    if args.capture_features:
        if args.corpus_manifest is None or args.staging_dir is None or args.allowed_root is None:
            parser.error("--corpus-manifest, --staging-dir, and --allowed-root are required with --capture-features")
        feat_dir, manifest = capture_features_from_manifest(
            args.src,
            args.corpus_manifest,
            args.staging_dir,
            features_out=args.features,
            max_rows=args.max_rows,
            max_seq_len=args.max_seq_len,
            max_total_bytes=args.max_total_bytes,
            max_checkpoint_bytes=args.max_checkpoint_bytes,
            allowed_root=args.allowed_root,
        )
        out_summary: dict[str, Any] = {
            "features_dir": str(feat_dir),
            "checkpoint_sha256": manifest["checkpoint_sha256"],
            "counts": manifest["counts"],
            "total_feature_bytes": manifest["total_feature_bytes"],
        }
        if args.dst is not None:
            receipt = convert(
                args.src,
                args.dst,
                feat_dir,
                args.rank,
                args.ridge,
                args.seed,
                allowed_root=args.allowed_root,
            )
            out_summary["converted"] = {
                k: receipt[k] for k in ("input_tensors", "c3_tensors", "input_bytes", "c3_bytes")
            }
        print(json.dumps(out_summary))
        return 0
    if args.dst is None or args.features is None:
        parser.error("--dst and --features are required for convert mode")
    receipt = convert(
        args.src, args.dst, args.features, args.rank, args.ridge, args.seed, allowed_root=args.allowed_root
    )
    print(json.dumps({k: receipt[k] for k in ("input_tensors", "c3_tensors", "input_bytes", "c3_bytes")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
