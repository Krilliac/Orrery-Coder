"""Zero-mmap Python reference for W2 Had32 scale-calibration & wire packing (PQ2_0 / Q4_0).

Matches Sonder-Inference's ``src/backends/llamacpp/sonder_w2_repack_avx2.h/.c`` specification:
- 32-element Hadamard transform with butterfly strides (8, 16, 1, 2, 4) and binary32
  normalization ``1 / sqrt(32)`` (no sign preconditioner).
- Exhaustive 32-candidate FP16 scale search ``d = c / 16.0`` for ``c = 1..32``,
  FP64 division of transformed binary32 values, round-to-nearest-even (``np.rint``),
  clipping, minimizing FP64 sum of squared reconstruction error (ties broken by smallest ``c``).
- PQ2_0: 128-value blocks (4 Had32s) -> 34 bytes (2 B LE FP16 ``d`` + 32 B 2-bit LE codes,
  reconstructing as ``(code - 1) * d`` for levels ``[-1, 0, 1, 2]``).
- Q4_0: 32-value blocks (1 Had32) -> 18 bytes (2 B LE FP16 ``d`` + 16 B nibbles
  ``out[2+j] = code[j] | (code[j+16] << 4)``, reconstructing as ``(code - 8) * d`` for ``[-8, 7]``).
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import stat
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np

W2_HAD32_ELEMENTS = 32
W2_SCALE_CANDIDATES = 32
W2_PQ2_ELEMENTS = 128
W2_PQ2_BYTES = 34
W2_Q4_ELEMENTS = 32
W2_Q4_BYTES = 18
W2_MAX_ABS = 4096.0
W2_SCALE_STEP = 0.0625  # 1.0 / 16.0 (exact in FP16, FP32, and FP64)
W2_INV_ROOT32 = np.float32(0.1767766952966369)
W2_FIXTURE_SCHEMA = "orrery_w2_repack_fixture_v1"
_W2_FIXTURE_KEYS = frozenset({
    "schema",
    "mode",
    "blocks",
    "elements",
    "bytes_per_block",
    "packed_bytes",
    "input_f32_sha256",
    "packed_sha256",
    "output_bin_name",
    "receipt_sha256",
})

_MAX_FIXTURE_BYTES = 64 * 1024 * 1024
_MAX_RECEIPT_BYTES = 1 * 1024 * 1024
_MAX_NPY_ELEMENTS = 4_194_304  # 16 MiB float32 cap against NPY decompression/temp amplification
_REPARSE_FLAG = int(getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400))
_READ_FLAGS = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)


def _unique_json_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key: {k!r}")
        out[k] = v
    return out


def _strict_json_loads(raw: bytes | str, *, label: str = "JSON") -> Any:
    try:
        return json.loads(
            raw,
            object_pairs_hook=_unique_json_pairs,
            parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-finite JSON constant: {c}")),
        )
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError(f"Malformed {label}: {exc}") from exc


def _load_npy_bounded_f32(raw_npy: bytes) -> np.ndarray:
    """Strictly parse a bounded floating-point `.npy` (v1.0/v2.0/v3.0) via stdlib struct + ast."""
    if len(raw_npy) < 10 or raw_npy[:6] != b"\x93NUMPY":
        raise ValueError("input NPY missing NUMPY magic (ZIP/NPZ payloads are rejected)")
    major, minor = raw_npy[6], raw_npy[7]
    if (major, minor) == (1, 0):
        hdr_len = struct.unpack_from("<H", raw_npy, 8)[0]
        data_off = 10 + hdr_len
        hdr_slice = raw_npy[10:data_off]
        enc = "latin1"
    elif (major, minor) in ((2, 0), (3, 0)):
        if len(raw_npy) < 12:
            raise ValueError("Truncated NPY header length")
        hdr_len = struct.unpack_from("<I", raw_npy, 8)[0]
        data_off = 12 + hdr_len
        hdr_slice = raw_npy[12:data_off]
        enc = "latin1" if major == 2 else "utf-8"
    else:
        raise ValueError(f"Unsupported NPY format version: ({major}, {minor})")
    if not (0 < hdr_len <= 10_000) or data_off > len(raw_npy):
        raise ValueError(f"NPY header size out of bounds: {hdr_len}")
    try:
        hdr_text = hdr_slice.decode(enc)
    except UnicodeDecodeError as exc:
        raise ValueError(f"Invalid NPY header encoding: {exc}") from exc
    if not hdr_text.endswith("\n"):
        raise ValueError("Invalid NPY header terminator")
    try:
        node = ast.parse(hdr_text.strip(), mode="eval").body
        if not isinstance(node, ast.Dict):
            raise ValueError("NPY header must be a dict literal")
        pairs: list[tuple[str, Any]] = []
        for k_node, v_node in zip(node.keys, node.values):
            if k_node is None:
                raise ValueError("NPY header dict must not contain unpacking")
            k = ast.literal_eval(k_node)
            v = ast.literal_eval(v_node)
            if not isinstance(k, str):
                raise ValueError("NPY header keys must be strings")
            pairs.append((k, v))
        spec = _unique_json_pairs(pairs)
    except (SyntaxError, ValueError, TypeError, RecursionError) as exc:
        raise ValueError(f"Malformed NPY header: {exc}") from exc
    if set(spec) != {"descr", "fortran_order", "shape"} or spec["fortran_order"] is not False:
        raise ValueError("input NPY must be C-contiguous with exact keys (descr, fortran_order, shape)")
    descr = spec["descr"]
    allowed_descrs = ("<f4", "=f4", "<f8", "=f8") if sys.byteorder == "little" else ("<f4", "<f8")
    if not isinstance(descr, str) or descr not in allowed_descrs:
        raise ValueError(f"input NPY must use float32/float64 little-endian dtype, got {descr!r}")
    shape = spec["shape"]
    if not isinstance(shape, tuple) or any(type(d) is not int or d < 0 for d in shape):
        raise ValueError(f"Invalid NPY shape: {shape!r}")
    total_elems = 1
    for d in shape:
        total_elems *= d
        if total_elems > _MAX_NPY_ELEMENTS:
            raise ValueError(f"input NPY element count exceeds {_MAX_NPY_ELEMENTS} cap")
    dt = np.dtype(descr)
    expected_bytes = total_elems * dt.itemsize
    if len(raw_npy) - data_off != expected_bytes:
        raise ValueError("input NPY payload byte length mismatch")
    arr = np.frombuffer(raw_npy, dtype=dt, count=total_elems, offset=data_off).reshape(shape)
    return _validate_f32_input(arr, label="input NPY")


def _validate_f32_input(x: Any, *, label: str = "input") -> np.ndarray:
    arr = np.asarray(x)
    if arr.dtype == np.bool_ or np.issubdtype(arr.dtype, np.complexfloating):
        raise ValueError(f"{label} must be a real numeric array, got dtype {arr.dtype}")
    arr32 = np.asarray(arr, dtype=np.float32)
    if arr32.size > 0:
        if not bool(np.all(np.isfinite(arr32))):
            raise ValueError(f"{label} contains non-finite values (NaN or Inf)")
        if float(np.max(np.abs(arr32))) > W2_MAX_ABS:
            raise ValueError(f"{label} exceeds maximum magnitude {W2_MAX_ABS}")
    return arr32


def _fwht8_f32(v: np.ndarray) -> np.ndarray:
    # Stride 1: permute 0xb1 (0<->1, 2<->3, 4<->5, 6<->7), blend 0xaa.
    v0 = v[..., 0::2]
    v1 = v[..., 1::2]
    t1 = np.empty_like(v)
    t1[..., 0::2] = v0 + v1
    t1[..., 1::2] = v0 - v1
    # Stride 2: permute 0x4e (0,1<->2,3; 4,5<->6,7), blend 0xcc.
    p2 = t1[..., (2, 3, 0, 1, 6, 7, 4, 5)]
    t2 = np.empty_like(t1)
    t2[..., (0, 1, 4, 5)] = t1[..., (0, 1, 4, 5)] + p2[..., (0, 1, 4, 5)]
    t2[..., (2, 3, 6, 7)] = p2[..., (2, 3, 6, 7)] - t1[..., (2, 3, 6, 7)]
    # Stride 4: swap halves (4,5,6,7,0,1,2,3), blend 0xf0.
    p4 = t2[..., (4, 5, 6, 7, 0, 1, 2, 3)]
    out = np.empty_like(t2)
    out[..., :4] = t2[..., :4] + p4[..., :4]
    out[..., 4:] = p4[..., 4:] - t2[..., 4:]
    return out


def w2_had32(x: Any) -> np.ndarray:
    """Apply the W2 Had32 transform (strides 8, 16, 1, 2, 4; norm 1/sqrt(32)) in binary32."""
    arr = _validate_f32_input(x, label="w2_had32 input")
    if arr.ndim < 1 or arr.shape[-1] != W2_HAD32_ELEMENTS:
        raise ValueError(
            f"w2_had32 expects last dimension {W2_HAD32_ELEMENTS}, got shape {arr.shape}"
        )
    a = arr[..., 0:8]
    b = arr[..., 8:16]
    c = arr[..., 16:24]
    d = arr[..., 24:32]
    p = a + b
    q = a - b
    r = c + d
    s = c - d
    out = np.empty_like(arr)
    out[..., 0:8] = _fwht8_f32(p + r) * W2_INV_ROOT32
    out[..., 8:16] = _fwht8_f32(q + s) * W2_INV_ROOT32
    out[..., 16:24] = _fwht8_f32(p - r) * W2_INV_ROOT32
    out[..., 24:32] = _fwht8_f32(q - s) * W2_INV_ROOT32
    return out


def _choose_scales_f64(
    transformed_f32: np.ndarray,
    *,
    low: float,
    high: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exhaustive 32-candidate FP16 scale search minimizing FP64 SSE (smallest c breaks ties)."""
    n_blocks, width = transformed_f32.shape
    x64 = transformed_f32.astype(np.float64)
    best_c = np.ones(n_blocks, dtype=np.int32)
    best_err = np.full(n_blocks, np.inf, dtype=np.float64)
    for c in range(1, W2_SCALE_CANDIDATES + 1):
        scale = float(c) * W2_SCALE_STEP
        ratio = x64 / scale
        bounded = np.clip(ratio, low, high)
        q = np.rint(bounded)
        diff = x64 - q * scale
        sq = diff * diff
        lanes = sq.reshape(n_blocks, width // 4, 4).sum(axis=1)
        err = (lanes[:, 0] + lanes[:, 2]) + (lanes[:, 1] + lanes[:, 3])
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_c = np.where(better, c, best_c)
    best_scale = best_c.astype(np.float64) * W2_SCALE_STEP
    return best_c, best_scale


def w2_repack_pq2(x: Any) -> bytes:
    """Pack ``blocks * 128`` finite floats (``|x| <= 4096``) into PQ2_0 wire bytes (``blocks * 34`` B)."""
    arr = _validate_f32_input(x, label="w2_repack_pq2 input")
    flat = np.ascontiguousarray(arr).reshape(-1)
    if flat.size % W2_PQ2_ELEMENTS != 0:
        raise ValueError(
            f"w2_repack_pq2 requires element count divisible by {W2_PQ2_ELEMENTS}, got {flat.size}"
        )
    n_blocks = flat.size // W2_PQ2_ELEMENTS
    if n_blocks == 0:
        return b""
    transformed = w2_had32(flat.reshape(n_blocks, 4, W2_HAD32_ELEMENTS)).reshape(
        n_blocks, W2_PQ2_ELEMENTS
    )
    _best_c, best_scale = _choose_scales_f64(transformed, low=-1.0, high=2.0)
    x64 = transformed.astype(np.float64)
    levels = np.rint(np.clip(x64 / best_scale[:, None], -1.0, 2.0)).astype(np.int32)
    codes = (levels + 1).astype(np.uint8).reshape(n_blocks, 32, 4)
    packed_codes = (
        codes[:, :, 0]
        | (codes[:, :, 1] << np.uint8(2))
        | (codes[:, :, 2] << np.uint8(4))
        | (codes[:, :, 3] << np.uint8(6))
    ).astype(np.uint8)
    out = np.empty((n_blocks, W2_PQ2_BYTES), dtype=np.uint8)
    out[:, :2] = best_scale.astype("<f2").view(np.uint8).reshape(n_blocks, 2)
    out[:, 2:] = packed_codes
    return out.tobytes()


def w2_repack_q4(x: Any) -> bytes:
    """Pack ``blocks * 32`` finite floats (``|x| <= 4096``) into Q4_0 wire bytes (``blocks * 18`` B)."""
    arr = _validate_f32_input(x, label="w2_repack_q4 input")
    flat = np.ascontiguousarray(arr).reshape(-1)
    if flat.size % W2_Q4_ELEMENTS != 0:
        raise ValueError(
            f"w2_repack_q4 requires element count divisible by {W2_Q4_ELEMENTS}, got {flat.size}"
        )
    n_blocks = flat.size // W2_Q4_ELEMENTS
    if n_blocks == 0:
        return b""
    transformed = w2_had32(flat.reshape(n_blocks, W2_Q4_ELEMENTS))
    _best_c, best_scale = _choose_scales_f64(transformed, low=-8.0, high=7.0)
    x64 = transformed.astype(np.float64)
    levels = np.rint(np.clip(x64 / best_scale[:, None], -8.0, 7.0)).astype(np.int32)
    codes = (levels + 8).astype(np.uint8)
    packed_nibbles = (codes[:, :16] | (codes[:, 16:] << np.uint8(4))).astype(np.uint8)
    out = np.empty((n_blocks, W2_Q4_BYTES), dtype=np.uint8)
    out[:, :2] = best_scale.astype("<f2").view(np.uint8).reshape(n_blocks, 2)
    out[:, 2:] = packed_nibbles
    return out.tobytes()


def w2_dequant_pq2(packed: bytes | bytearray | memoryview) -> np.ndarray:
    """Decode PQ2_0 wire bytes back into Had32-domain float32 blocks of shape ``(blocks, 128)``."""
    raw = bytes(packed)
    if len(raw) % W2_PQ2_BYTES != 0:
        raise ValueError(
            f"PQ2_0 packed length must be divisible by {W2_PQ2_BYTES}, got {len(raw)}"
        )
    n_blocks = len(raw) // W2_PQ2_BYTES
    if n_blocks == 0:
        return np.empty((0, W2_PQ2_ELEMENTS), dtype=np.float32)
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, W2_PQ2_BYTES)
    scales = buf[:, :2].copy().view("<f2").reshape(n_blocks).astype(np.float32)
    if not bool(np.all(np.isfinite(scales))):
        raise ValueError("PQ2_0 packed block contains non-finite FP16 scale")
    payload = buf[:, 2:]
    codes = np.empty((n_blocks, 32, 4), dtype=np.int32)
    codes[:, :, 0] = payload & 0x03
    codes[:, :, 1] = (payload >> 2) & 0x03
    codes[:, :, 2] = (payload >> 4) & 0x03
    codes[:, :, 3] = (payload >> 6) & 0x03
    return ((codes.reshape(n_blocks, W2_PQ2_ELEMENTS) - 1).astype(np.float32) * scales[:, None])


def w2_dequant_q4(packed: bytes | bytearray | memoryview) -> np.ndarray:
    """Decode Q4_0 wire bytes back into Had32-domain float32 blocks of shape ``(blocks, 32)``."""
    raw = bytes(packed)
    if len(raw) % W2_Q4_BYTES != 0:
        raise ValueError(
            f"Q4_0 packed length must be divisible by {W2_Q4_BYTES}, got {len(raw)}"
        )
    n_blocks = len(raw) // W2_Q4_BYTES
    if n_blocks == 0:
        return np.empty((0, W2_Q4_ELEMENTS), dtype=np.float32)
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, W2_Q4_BYTES)
    scales = buf[:, :2].copy().view("<f2").reshape(n_blocks).astype(np.float32)
    if not bool(np.all(np.isfinite(scales))):
        raise ValueError("Q4_0 packed block contains non-finite FP16 scale")
    payload = buf[:, 2:]
    codes = np.empty((n_blocks, W2_Q4_ELEMENTS), dtype=np.int32)
    codes[:, :16] = payload & 0x0F
    codes[:, 16:] = (payload >> 4) & 0x0F
    return ((codes - 8).astype(np.float32) * scales[:, None])


def _reanchor_under_root(
    raw_path: Path | str,
    root_real: str,
    root_pfx: str,
    root_nc: str,
    root_pfx_nc: str,
    *,
    label: str,
    allow_root: bool = False,
) -> str:
    """Validate path containment case-insensitively on Windows and re-anchor onto canonical ``root_real``."""
    raw_str = str(raw_path)
    if "\x00" in raw_str:
        raise ValueError(f"NUL byte in {label}")
    if ".." in Path(raw_str).parts:
        raise ValueError(f"Parent traversal '..' not allowed in {label}")
    cand_abs = os.path.abspath(raw_str)
    cand_nc = os.path.normcase(cand_abs)
    if cand_nc == root_nc:
        if not allow_root:
            raise ValueError(f"{label} escapes allowed_root")
        return root_real
    if not cand_nc.startswith(root_pfx_nc):
        raise ValueError(f"{label} escapes allowed_root")
    rel_suffix = cand_abs[len(root_pfx_nc) :].lstrip("\\/")
    if not rel_suffix:
        if not allow_root:
            raise ValueError(f"{label} escapes allowed_root")
        return root_real
    return os.path.join(root_real, rel_suffix)


def _assert_no_symlink_or_reparse(path_str: str, *, root_real: str | None, label: str) -> None:
    if "\x00" in path_str:
        raise ValueError(f"NUL byte in {label}")
    if ".." in Path(path_str).parts:
        raise ValueError(f"Parent traversal '..' not allowed in {label}")
    if root_real is not None:
        root_pfx = root_real if root_real.endswith(os.sep) else root_real + os.sep
        root_nc = os.path.normcase(root_real)
        root_pfx_nc = os.path.normcase(root_pfx)
        cand_cased = _reanchor_under_root(
            path_str, root_real, root_pfx, root_nc, root_pfx_nc, label=label, allow_root=True
        )
        if os.path.lexists(root_real):
            st_r = os.lstat(root_real)
            if stat.S_ISLNK(st_r.st_mode) or (int(getattr(st_r, "st_file_attributes", 0) or 0) & _REPARSE_FLAG):
                raise ValueError(f"Refusing symlink/reparse in {label}")
        rel = os.path.relpath(cand_cased, root_real)
        if rel not in ("", "."):
            cur = root_real
            for part in Path(rel).parts:
                if part == "..":
                    raise ValueError(f"{label} escapes allowed_root")
                if part in ("", "."):
                    continue
                cur = os.path.join(cur, part)
                cur_abs = os.path.abspath(cur)
                if not cur_abs.startswith(root_pfx):
                    raise ValueError(f"{label} escapes allowed_root")
                if os.path.lexists(cur_abs):
                    st = os.lstat(cur_abs)
                    if stat.S_ISLNK(st.st_mode) or (int(getattr(st, "st_file_attributes", 0) or 0) & _REPARSE_FLAG):
                        raise ValueError(f"Refusing symlink/reparse in {label}")
        return
    cand = Path(os.path.abspath(path_str))
    for comp in (*reversed(cand.parents), cand):
        comp_s = str(comp)
        if os.path.lexists(comp_s):
            st = os.lstat(comp_s)
            if stat.S_ISLNK(st.st_mode) or (int(getattr(st, "st_file_attributes", 0) or 0) & _REPARSE_FLAG):
                raise ValueError(f"Refusing symlink/reparse in {label}")


def _resolve_root(allowed_root: Path | str) -> tuple[str, str, str, str]:
    raw = str(allowed_root)
    _assert_no_symlink_or_reparse(raw, root_real=None, label="allowed_root")
    root_real = os.path.realpath(raw)
    if not os.path.isdir(root_real):
        raise ValueError("allowed_root must be an existing directory")
    root_pfx = root_real if root_real.endswith(os.sep) else root_real + os.sep
    return root_real, root_pfx, os.path.normcase(root_real), os.path.normcase(root_pfx)


def _atomic_write_confined(dest: Path | str, payload: bytes, *, allowed_root: Path | str, label: str) -> str:
    root_real, root_pfx, root_nc, root_pfx_nc = _resolve_root(allowed_root)
    dest_cased = _reanchor_under_root(
        dest, root_real, root_pfx, root_nc, root_pfx_nc, label=label, allow_root=False
    )
    _assert_no_symlink_or_reparse(dest_cased, root_real=root_real, label=label)
    dest_real = os.path.realpath(dest_cased)
    if not dest_real.startswith(root_pfx):
        raise ValueError(f"{label} escapes allowed_root")
    if os.path.lexists(dest_real):
        st_d = os.lstat(dest_real)
        if stat.S_ISLNK(st_d.st_mode) or (int(getattr(st_d, "st_file_attributes", 0) or 0) & _REPARSE_FLAG):
            raise ValueError(f"Refusing symlink/reparse {label}")
        if not stat.S_ISREG(st_d.st_mode):
            raise ValueError(f"{label} must be a regular file")
    parent_real = os.path.realpath(os.path.dirname(dest_real))
    if parent_real != root_real:
        if not parent_real.startswith(root_pfx):
            raise ValueError(f"{label} parent escapes allowed_root")
        os.makedirs(parent_real, exist_ok=True)
        stage_dir = parent_real
    else:
        stage_dir = root_real
    tfd, tmp_path = tempfile.mkstemp(prefix=".w2_repack_", suffix=".tmp", dir=stage_dir)
    tmp_real = os.path.realpath(tmp_path)
    if not tmp_real.startswith(root_pfx):
        os.close(tfd)
        raise ValueError(f"temp {label} escapes allowed_root")
    tmp_confined = False
    try:
        st_tfd = os.fstat(tfd)
        if not stat.S_ISREG(st_tfd.st_mode):
            os.close(tfd)
            raise ValueError("temporary file is not a regular file")
        tmp_confined = True
        with os.fdopen(tfd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        st_tmp = os.lstat(tmp_real)
        if stat.S_ISLNK(st_tmp.st_mode) or (int(getattr(st_tmp, "st_file_attributes", 0) or 0) & _REPARSE_FLAG) or not stat.S_ISREG(st_tmp.st_mode):
            raise ValueError(f"temp {label} is not a regular file")
        if os.path.lexists(dest_real):
            st_dst = os.lstat(dest_real)
            if stat.S_ISLNK(st_dst.st_mode) or (int(getattr(st_dst, "st_file_attributes", 0) or 0) & _REPARSE_FLAG) or not stat.S_ISREG(st_dst.st_mode):
                raise ValueError(f"{label} target is not a regular file")
        os.replace(tmp_real, dest_real)
        tmp_confined = False
        return dest_real
    finally:
        if tmp_confined and tmp_real.startswith(root_pfx):
            if os.path.lexists(tmp_real):
                try:
                    st_clean = os.lstat(tmp_real)
                    if (
                        stat.S_ISREG(st_clean.st_mode)
                        and not stat.S_ISLNK(st_clean.st_mode)
                        and not (int(getattr(st_clean, "st_file_attributes", 0) or 0) & _REPARSE_FLAG)
                    ):
                        os.unlink(tmp_real)
                except OSError:
                    pass


def _read_bounded_confined(path: Path | str, *, allowed_root: Path | str, cap_bytes: int, label: str) -> tuple[bytes, str]:
    root_real, root_pfx, root_nc, root_pfx_nc = _resolve_root(allowed_root)
    target_cased = _reanchor_under_root(
        path, root_real, root_pfx, root_nc, root_pfx_nc, label=label, allow_root=False
    )
    _assert_no_symlink_or_reparse(target_cased, root_real=root_real, label=label)
    target_real = os.path.realpath(target_cased)
    if not target_real.startswith(root_pfx):
        raise ValueError(f"{label} escapes allowed_root")
    if not os.path.lexists(target_real):
        raise FileNotFoundError(f"Missing {label}: {os.path.basename(str(path))}")
    st_before = os.lstat(target_real)
    if stat.S_ISLNK(st_before.st_mode) or (int(getattr(st_before, "st_file_attributes", 0) or 0) & _REPARSE_FLAG):
        raise ValueError(f"Refusing symlink/reparse {label}")
    if not stat.S_ISREG(st_before.st_mode):
        raise ValueError(f"{label} must be a regular file")
    fd = os.open(target_real, _READ_FLAGS)
    try:
        st_open = os.fstat(fd)
        if not stat.S_ISREG(st_open.st_mode) or (st_open.st_dev, st_open.st_ino, st_open.st_size) != (
            st_before.st_dev, st_before.st_ino, st_before.st_size
        ):
            raise ValueError(f"{label} changed during open")
        size = int(st_open.st_size)
        if size > cap_bytes:
            raise ValueError(f"{label} exceeds {cap_bytes} byte cap: {size}")
        with os.fdopen(fd, "rb", closefd=False) as fh:
            data = fh.read(size + 1)
        if len(data) != size:
            raise ValueError(f"{label} size changed during read")
        return data, target_real
    finally:
        os.close(fd)


def export_w2_repack_fixture(
    output_bin: Path | str,
    input_array: Any,
    *,
    mode: str,
    allowed_root: Path | str,
    receipt_json: Path | str | None = None,
) -> dict[str, Any]:
    """Pack ``input_array`` as PQ2_0 or Q4_0 and atomically write a confined binary fixture (+ optional receipt)."""
    if mode not in ("pq2", "q4"):
        raise ValueError(f"Unsupported W2 repack mode {mode!r}; expected 'pq2' or 'q4'")
    arr32 = _validate_f32_input(input_array, label="export_w2_repack_fixture input")
    flat = np.ascontiguousarray(arr32).reshape(-1)
    if mode == "pq2":
        packed = w2_repack_pq2(flat)
        elem_per_block = W2_PQ2_ELEMENTS
        bytes_per_block = W2_PQ2_BYTES
    else:
        packed = w2_repack_q4(flat)
        elem_per_block = W2_Q4_ELEMENTS
        bytes_per_block = W2_Q4_BYTES
    n_blocks = flat.size // elem_per_block
    raw_input_bytes = flat.astype("<f4").tobytes()
    if len(packed) > _MAX_FIXTURE_BYTES:
        raise ValueError(f"W2 fixture exceeds {_MAX_FIXTURE_BYTES} byte cap")
    bin_real = _atomic_write_confined(output_bin, packed, allowed_root=allowed_root, label="W2 fixture bin")
    receipt: dict[str, Any] = {
        "schema": W2_FIXTURE_SCHEMA,
        "mode": mode,
        "blocks": int(n_blocks),
        "elements": int(flat.size),
        "bytes_per_block": int(bytes_per_block),
        "packed_bytes": len(packed),
        "input_f32_sha256": hashlib.sha256(raw_input_bytes).hexdigest(),
        "packed_sha256": hashlib.sha256(packed).hexdigest(),
        "output_bin_name": os.path.basename(bin_real),
    }
    canonical = json.dumps(receipt, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    receipt["receipt_sha256"] = hashlib.sha256(canonical).hexdigest()
    if receipt_json is not None:
        _atomic_write_confined(
            receipt_json,
            (json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"),
            allowed_root=allowed_root,
            label="W2 fixture receipt",
        )
    return receipt


def verify_w2_repack_fixture(
    bin_path: Path | str,
    receipt_path: Path | str,
    *,
    allowed_root: Path | str,
) -> dict[str, Any]:
    """Verify a confined W2 repack fixture binary against its JSON receipt (zero mmap)."""
    raw_bin, _bin_real = _read_bounded_confined(
        bin_path, allowed_root=allowed_root, cap_bytes=_MAX_FIXTURE_BYTES, label="W2 fixture bin"
    )
    raw_rec, _rec_real = _read_bounded_confined(
        receipt_path, allowed_root=allowed_root, cap_bytes=_MAX_RECEIPT_BYTES, label="W2 fixture receipt"
    )
    receipt = _strict_json_loads(raw_rec.decode("utf-8"), label="W2 fixture receipt")
    if not isinstance(receipt, dict) or receipt.get("schema") != W2_FIXTURE_SCHEMA:
        raise ValueError("Invalid W2 fixture receipt schema")
    if set(receipt) != _W2_FIXTURE_KEYS:
        raise ValueError("Invalid W2 fixture receipt keys (expected exact 10-key closed schema)")
    rec_sha = receipt.get("receipt_sha256")
    if (
        not isinstance(rec_sha, str)
        or len(rec_sha) != 64
        or any(ch not in "0123456789abcdef" for ch in rec_sha)
    ):
        raise ValueError("W2 fixture receipt_sha256 must be lowercase 64-hex SHA-256")
    body = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    expected_rec_sha = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    if rec_sha != expected_rec_sha:
        raise ValueError("W2 fixture receipt_sha256 mismatch")
    mode = receipt.get("mode")
    if mode not in ("pq2", "q4"):
        raise ValueError(f"Unsupported W2 fixture mode {mode!r}")
    bpb = W2_PQ2_BYTES if mode == "pq2" else W2_Q4_BYTES
    epb = W2_PQ2_ELEMENTS if mode == "pq2" else W2_Q4_ELEMENTS
    blocks = receipt.get("blocks")
    if type(blocks) is not int or blocks < 0 or len(raw_bin) != blocks * bpb:
        raise ValueError("W2 fixture binary byte size does not match blocks * bytes_per_block")
    if receipt.get("bytes_per_block") != bpb or type(receipt.get("bytes_per_block")) is not int:
        raise ValueError("W2 fixture bytes_per_block mismatch")
    if receipt.get("elements") != blocks * epb or type(receipt.get("elements")) is not int:
        raise ValueError("W2 fixture elements mismatch")
    if receipt.get("packed_bytes") != blocks * bpb or type(receipt.get("packed_bytes")) is not int:
        raise ValueError("W2 fixture packed_bytes mismatch")
    in_sha = receipt.get("input_f32_sha256")
    if (
        not isinstance(in_sha, str)
        or len(in_sha) != 64
        or any(ch not in "0123456789abcdef" for ch in in_sha)
    ):
        raise ValueError("W2 fixture input_f32_sha256 must be lowercase 64-hex SHA-256")
    actual_sha = hashlib.sha256(raw_bin).hexdigest()
    if actual_sha != receipt.get("packed_sha256"):
        raise ValueError("W2 fixture packed_sha256 mismatch")
    out_bin_name = receipt.get("output_bin_name")
    if (
        not isinstance(out_bin_name, str)
        or not out_bin_name
        or out_bin_name in (".", "..")
        or "\x00" in out_bin_name
        or "/" in out_bin_name
        or "\\" in out_bin_name
        or os.path.basename(out_bin_name) != out_bin_name
    ):
        raise ValueError("W2 fixture output_bin_name must be a safe basename without directory separators")
    if mode == "pq2":
        _ = w2_dequant_pq2(raw_bin)
    else:
        _ = w2_dequant_q4(raw_bin)
    return {
        "valid": True,
        "schema": W2_FIXTURE_SCHEMA,
        "mode": mode,
        "blocks": blocks,
        "packed_bytes": len(raw_bin),
        "packed_sha256": actual_sha,
        "output_bin_name": out_bin_name,
        "receipt_sha256": rec_sha,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Confined CLI for W2 Had32 PQ2_0 / Q4_0 fixture export and verification (zero mmap)."""
    import sys as _sys

    parser = argparse.ArgumentParser(description="W2 Had32 PQ2_0 / Q4_0 reference packer and fixture tool.")
    grp = parser.add_mutually_exclusive_group(required=True)
    grp.add_argument("--emit-fixture", type=Path, help="Output .bin fixture path")
    grp.add_argument("--verify-fixture", type=Path, help="Input .bin fixture path to verify")
    parser.add_argument("--input-npy", type=Path, default=None, help="Input .npy float array (read without mmap)")
    parser.add_argument("--mode", choices=("pq2", "q4"), default="pq2")
    parser.add_argument("--receipt", type=Path, default=None, help="Receipt JSON path")
    parser.add_argument("--allowed-root", type=Path, required=True, help="Allowed root directory")
    args = parser.parse_args(argv)

    try:
        if args.emit_fixture is not None:
            if args.input_npy is None:
                parser.error("--input-npy is required with --emit-fixture")
            raw_npy, _ = _read_bounded_confined(
                args.input_npy, allowed_root=args.allowed_root, cap_bytes=_MAX_FIXTURE_BYTES, label="input NPY"
            )
            arr = _load_npy_bounded_f32(raw_npy)
            res = export_w2_repack_fixture(
                args.emit_fixture,
                arr,
                mode=args.mode,
                allowed_root=args.allowed_root,
                receipt_json=args.receipt,
            )
        else:
            if args.receipt is None:
                parser.error("--receipt is required with --verify-fixture")
            res = verify_w2_repack_fixture(
                args.verify_fixture,
                args.receipt,
                allowed_root=args.allowed_root,
            )
    except OSError as exc:
        msg = exc.strerror or type(exc).__name__
        target_name = os.path.basename(str(args.emit_fixture or args.verify_fixture or "w2_repack"))
        print(f"error ({target_name}): {msg}", file=_sys.stderr)
        return 2
    except ValueError as exc:
        msg = " ".join(str(exc).splitlines())
        target_name = os.path.basename(str(args.emit_fixture or args.verify_fixture or "w2_repack"))
        print(f"error ({target_name}): {msg}", file=_sys.stderr)
        return 2
    print(json.dumps(res, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
