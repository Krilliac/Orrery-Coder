"""Turnkey zero-mmap `.cplm.safetensors` companion builder and verifier (Wave-24 lane08).

Builds or loads an OCSR14 (`rans_v1` `U8` tensor) lexical archive (+ optional `OCZ1` delta-zlib
verification), reads row-streaming NPY or DEFLATE NPZ base-head summaries under a strict 64 MiB
expansion budget, fits `contextual_richgate_10f_noc3_v1` (112 B) + optional
`contextual_richgate_12f_decl_v1` (160 B) + `cplm_tree2_draft_gate_2x16_v1` (128 B) + optional
`cplm_tree2_budget_controller_v1` (96 B), verifies full-file SHA-256 and header/receipt round-trip
with zero `mmap`, and atomically publishes `.cplm.safetensors` via `os.replace`.
"""
from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import json
import math
import os
import stat
import struct
import tempfile
import zipfile
import zlib
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np

from orrery.cplm_lexical import (
    CONTEXTUAL_RICHGATE_10F_NOC3_SCHEMA,
    CONTEXTUAL_RICHGATE_12F_DECL_SCHEMA,
    CPLM_TREE2_LAZY_PREGATE_SCHEMA,
    MAX_ACTIVATION_ENVELOPE_BYTES,
    OCSR14_DEFAULT_SEP_ID,
    OCSR14_DEFAULT_VOCAB_SIZE,
    TREE2_BUDGET_PARAM_BYTES,
    TREE2_BUDGET_SCHEMA,
    TREE2_DRAFT_GATE_SCHEMA,
    TREE2_DRAFT_PARAM_BYTES,
    TREE2_LAZY_PREGATE_PARAM_BYTES,
    _validate_strict_zip_bytes,
    build_cplm_lex_activation_envelope,
    canonical_subword_stem,
    compile_tree2_lazy_pregate_lookup,
    cplm_novel_lex_gate_in_features,
    decode_mkn_u16,
    decode_ocsr14_rans,
    encode_mkn_u16,
    encode_ocsr14_rans,
    eval_repopack_decl_carry,
    extract_tree2_draft_16f,
    fit_contextual_richgate_10f_noc3,
    fit_tree2_budget_controller,
    fit_tree2_draft_gate,
    fit_tree2_lazy_pregate,
    load_contextual_richgate_6f_from_receipt,
    ocsr14_validate_arrays,
    score_richgate_10f_noc3_context,
    score_tree2_routed_draft,
    validate_richgate_10f_noc3_receipt,
    validate_richgate_12f_decl_receipt,
    validate_tree2_budget_controller_receipt,
    validate_tree2_draft_gate_receipt,
    validate_tree2_lazy_pregate_receipt,
)
from orrery.execution_guard import ExecutionRefused
from orrery.path_confinement import (
    REPARSE_FLAG,
    assert_no_symlink_or_reparse_chain,
    reanchor_under_root,
    resolve_root_dir,
)

MIB = 1 << 20
MAX_FILE_BYTES = 64 * MIB
MAX_EXPANSION_BYTES = 64 * MIB
MAX_HEADER_BYTES = 1 * MIB
READ_CHUNK_BYTES = 1 * MIB
MAX_SUMMARY_ROWS = 8192
MAX_BUILD_TOKENS = 200_000
ARCHIVE_TENSOR_NAME = "cplm_head.lex_rans_v1_blob"
ACTIVATION_META_KEY = "orrery_cplm_lex_receipt_json"
DRAFT_META_KEY = "orrery_cplm_tree2_draft_receipt_json"
BUDGET_META_KEY = "orrery_cplm_tree2_budget_receipt_json"
LAZY_PREGATE_META_KEY = "orrery_cplm_tree2_lazy_pregate_receipt_json"
DECL_META_KEY = "orrery_cplm_contextual_richgate_12f_decl_json"
SUMMARY_NPZ_FIELDS: tuple[str, ...] = (
    "row_token_index",
    "log_z",
    "target_logit",
    "novel_entropy",
    "unseen_mass",
    "top_ids",
    "top_logits",
)
_ST_DTYPES: dict[str, int] = {
    "U8": 1, "I8": 1, "BOOL": 1,
    "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
    "F32": 4, "I32": 4, "U32": 4,
    "F64": 8, "I64": 8, "U64": 8,
}
_NPY_STRUCT_CODE: dict[str, str] = {
    "<f4": "f", "<f8": "d", "<i4": "i", "<i8": "q",
    "<u2": "H", "<u4": "I", "<u8": "Q",
}
_REPARSE_FLAG = REPARSE_FLAG
_READ_FLAGS = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)


def _canonical_bytes(doc: Any) -> bytes:
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _check_sha256_hex(expected: str, *, label: str = "sha256") -> str:
    if (
        not isinstance(expected, str)
        or len(expected) != 64
        or any(ch not in "0123456789abcdef" for ch in expected)
    ):
        raise ValueError(f"{label} must be lowercase 64-hex SHA-256, got {expected!r}")
    return expected


def _f32_exact(value: float) -> float:
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"Non-finite float32 parameter: {value!r}")
    try:
        out = float(struct.unpack("<f", struct.pack("<f", v))[0])
    except OverflowError as exc:
        raise ValueError(f"Float32 overflow: {value!r}") from exc
    if not math.isfinite(out) or (v != 0.0 and out == 0.0):
        raise ValueError(f"Float32 overflow or nonzero underflow: {value!r}")
    return out if out != 0.0 else 0.0


def _sanitize_cli_error(msg: str) -> str:
    """Scrub raw host paths from CLI stderr ValueError messages."""
    import re as _re

    flat = " ".join(str(msg).splitlines())
    return _re.sub(
        r"[A-Za-z]:[\\/][^\s'\"`,;)]*|/(?:home|users|tmp|var|etc|mnt|opt)/[^\s'\"`,;)]*",
        "<path>",
        flat,
        flags=_re.IGNORECASE,
    )


_resolve_root_dir = resolve_root_dir
_reanchor_under_root = reanchor_under_root
_assert_no_symlink_or_reparse_chain = assert_no_symlink_or_reparse_chain


def _confine_path(path: Path | str, *, allowed_root: Path | str | None, label: str, allow_missing: bool = False) -> str:
    p = Path(path)
    if "\x00" in str(p):
        raise ValueError(f"NUL byte in {label}")
    if allowed_root is not None:
        root_real, root_pfx, root_nc, root_pfx_nc = _resolve_root_dir(allowed_root, label="allowed_root")
        cand_cased = _reanchor_under_root(
            p, root_real, root_pfx, root_nc, root_pfx_nc, label=label, allow_root=False
        )
        _assert_no_symlink_or_reparse_chain(Path(cand_cased), label=label, allowed_root=root_real)
        cand_real = os.path.realpath(cand_cased)
        if not cand_real.startswith(root_pfx):
            raise ValueError(f"{label} resolves outside allowed_root")
    else:
        _assert_no_symlink_or_reparse_chain(p, label=label)
        cand_real = os.path.realpath(str(p))
    if not allow_missing and not os.path.lexists(cand_real):
        raise FileNotFoundError(f"Missing {label}")
    if os.path.lexists(cand_real):
        st_l = os.lstat(cand_real)
        if stat.S_ISLNK(st_l.st_mode) or (int(getattr(st_l, "st_file_attributes", 0) or 0) & _REPARSE_FLAG):
            raise ValueError(f"Refusing symlink/reparse {label}")
        if not stat.S_ISREG(st_l.st_mode):
            raise ValueError(f"{label} must be a regular file")
    return cand_real


@contextmanager
def _open_bounded_fd(
    path: Path | str,
    *,
    allowed_root: Path | str | None = None,
    cap_bytes: int = MAX_FILE_BYTES,
    label: str = "input",
) -> Iterator[tuple[int, int]]:
    p = Path(path)
    if "\x00" in str(p):
        raise ValueError(f"NUL byte in {label}")
    eff_root = allowed_root if allowed_root is not None else os.path.dirname(os.path.realpath(str(p)))
    root_real, root_pfx, root_nc, root_pfx_nc = _resolve_root_dir(eff_root, label="allowed_root")
    cand_cased = _reanchor_under_root(
        p, root_real, root_pfx, root_nc, root_pfx_nc, label=label, allow_root=False
    )
    if not cand_cased.startswith(root_pfx):
        raise ValueError(f"{label} escapes allowed_root")
    _assert_no_symlink_or_reparse_chain(Path(cand_cased), label=label, allowed_root=root_real)
    resolved = os.path.realpath(cand_cased)
    if not resolved.startswith(root_pfx):
        raise ValueError(f"{label} resolves outside allowed_root")
    if not os.path.lexists(resolved):
        raise FileNotFoundError(f"Missing {label}")
    st_before = os.lstat(resolved)
    if stat.S_ISLNK(st_before.st_mode) or (int(getattr(st_before, "st_file_attributes", 0) or 0) & _REPARSE_FLAG):
        raise ValueError(f"Refusing symlink/reparse {label}")
    if not stat.S_ISREG(st_before.st_mode):
        raise ValueError(f"{label} must be a regular file")
    fd = os.open(resolved, _READ_FLAGS)
    try:
        st_open = os.fstat(fd)
        if not stat.S_ISREG(st_open.st_mode) or (st_open.st_dev, st_open.st_ino, st_open.st_size) != (
            st_before.st_dev, st_before.st_ino, st_before.st_size
        ):
            raise ValueError(f"{label} changed during open")
        size = int(st_open.st_size)
        if not (0 < size <= cap_bytes):
            raise ValueError(f"{label} size {size} out of bounds (1..{cap_bytes})")
        yield fd, size
        st_after = os.fstat(fd)
        if (st_after.st_dev, st_after.st_ino, st_after.st_size) != (
            st_open.st_dev, st_open.st_ino, st_open.st_size
        ):
            raise ValueError(f"{label} changed during read")
    finally:
        os.close(fd)


def _read_exact_fd(fd: int, count: int) -> bytes:
    buf = bytearray()
    while len(buf) < count:
        chunk = os.read(fd, min(READ_CHUNK_BYTES, count - len(buf)))
        if not chunk:
            raise ValueError("Truncated input read")
        buf.extend(chunk)
    return bytes(buf)


def _hash_fd(fd: int, size: int) -> str:
    os.lseek(fd, 0, os.SEEK_SET)
    digest = hashlib.sha256()
    remaining = size
    while remaining > 0:
        step = min(READ_CHUNK_BYTES, remaining)
        chunk = _read_exact_fd(fd, step)
        digest.update(chunk)
        remaining -= len(chunk)
    os.lseek(fd, 0, os.SEEK_SET)
    return digest.hexdigest()


def _read_verified_bytes(
    path: Path | str,
    expected_sha256: str | None = None,
    *,
    allowed_root: Path | str | None = None,
    cap_bytes: int = MAX_FILE_BYTES,
    label: str = "input",
) -> bytes:
    if expected_sha256 is not None:
        _check_sha256_hex(expected_sha256, label=f"{label}_sha256")
    with _open_bounded_fd(path, allowed_root=allowed_root, cap_bytes=cap_bytes, label=label) as (fd, size):
        data = _read_exact_fd(fd, size)
    if expected_sha256 is not None and _sha256_hex(data) != expected_sha256:
        raise ValueError(f"{label} SHA-256 mismatch")
    return data


def _unique_json_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key: {k!r}")
        out[k] = v
    return out


def _check_json_nesting_depth(raw: bytes | str, max_depth: int = 256) -> None:
    text = raw.decode("utf-8", errors="ignore") if isinstance(raw, (bytes, bytearray)) else raw
    depth = 0
    in_str = False
    escaped = False
    for ch in text:
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{" or ch == "[":
            depth += 1
            if depth > max_depth:
                raise ValueError("JSON nesting limit exceeded")
        elif ch == "}" or ch == "]":
            if depth > 0:
                depth -= 1


def _strict_json_loads(raw: bytes | str) -> Any:
    _check_json_nesting_depth(raw)
    try:
        return json.loads(
            raw,
            object_pairs_hook=_unique_json_pairs,
            parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-finite JSON constant: {c}")),
        )
    except RecursionError as exc:
        raise ValueError("JSON nesting limit exceeded") from exc


def _atomic_write_confined(
    dest_path: Path | str,
    parts: Sequence[bytes],
    *,
    allowed_root: Path | str | None = None,
    before_replace: Any = None,
    label: str = "output",
) -> Any:
    p = Path(dest_path)
    if "\x00" in str(p):
        raise ValueError(f"NUL byte in {label}")
    eff_root = allowed_root if allowed_root is not None else os.path.dirname(os.path.realpath(str(p)))
    root_real, root_pfx, root_nc, root_pfx_nc = _resolve_root_dir(eff_root, label="allowed_root")
    dest_cased = _reanchor_under_root(
        p, root_real, root_pfx, root_nc, root_pfx_nc, label=label, allow_root=False
    )
    if not dest_cased.startswith(root_pfx):
        raise ValueError(f"{label} escapes allowed_root")
    _assert_no_symlink_or_reparse_chain(Path(dest_cased), label=label, allowed_root=root_real)
    dest_real = os.path.realpath(dest_cased)
    if not dest_real.startswith(root_pfx):
        raise ValueError(f"{label} resolves outside allowed_root")
    if os.path.lexists(dest_real):
        st_d = os.lstat(dest_real)
        if stat.S_ISLNK(st_d.st_mode) or (int(getattr(st_d, "st_file_attributes", 0) or 0) & _REPARSE_FLAG):
            raise ValueError(f"Refusing symlink/reparse {label}")
        if not stat.S_ISREG(st_d.st_mode):
            raise ValueError(f"{label} must be a regular file")
    parent_dir = os.path.realpath(os.path.dirname(dest_real))
    if parent_dir != root_real:
        if not parent_dir.startswith(root_pfx):
            raise ValueError(f"{label} parent directory escapes allowed_root")
        os.makedirs(parent_dir, exist_ok=True)
        stage_dir = parent_dir
    else:
        stage_dir = root_real
    tfd, tmp_path = tempfile.mkstemp(prefix=".cplm-turnkey-", suffix=".tmp", dir=stage_dir)
    tmp_real = os.path.realpath(tmp_path)
    if not tmp_real.startswith(root_pfx):
        os.close(tfd)
        raise ValueError(f"Staged temp file escapes allowed_root")
    tmp_confined = False
    try:
        st_tfd = os.fstat(tfd)
        if not stat.S_ISREG(st_tfd.st_mode):
            os.close(tfd)
            raise ValueError(f"Staged temp {label} is not a regular file")
        tmp_confined = True
        try:
            for part in parts:
                mv = memoryview(part)
                while mv:
                    written = os.write(tfd, mv[:READ_CHUNK_BYTES])
                    if written <= 0:
                        raise OSError("Short atomic write")
                    mv = mv[written:]
            os.fsync(tfd)
        finally:
            os.close(tfd)
        res = before_replace(Path(tmp_real)) if before_replace is not None else None
        st_tmp = os.lstat(tmp_real)
        if (
            not stat.S_ISREG(st_tmp.st_mode)
            or stat.S_ISLNK(st_tmp.st_mode)
            or (int(getattr(st_tmp, "st_file_attributes", 0) or 0) & _REPARSE_FLAG)
        ):
            raise ValueError(f"Staged temp {label} is not a regular file")
        if os.path.lexists(dest_real):
            st_dst = os.lstat(dest_real)
            if (
                not stat.S_ISREG(st_dst.st_mode)
                or stat.S_ISLNK(st_dst.st_mode)
                or (int(getattr(st_dst, "st_file_attributes", 0) or 0) & _REPARSE_FLAG)
            ):
                raise ValueError(f"Refusing non-regular or symlink/reparse {label}")
        if not dest_real.startswith(root_pfx):
            raise ValueError(f"{label} resolves outside allowed_root")
        os.replace(tmp_real, dest_real)
        tmp_confined = False
        return res, dest_real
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


def _read_stream_exact(stream: Any, count: int) -> bytes:
    buf = stream.read(count)
    if len(buf) != count:
        raise ValueError("Truncated array stream")
    return buf


class _NpyRowReader:
    """Zero-mmap, row-streaming NPY v1/v2/v3 reader for C-order numeric matrices/vectors."""

    def __init__(self, stream: Any, size: int) -> None:
        self.stream = stream
        if _read_stream_exact(stream, 6) != b"\x93NUMPY":
            raise ValueError("Missing NPY magic")
        ver = _read_stream_exact(stream, 2)
        if ver not in (b"\x01\x00", b"\x02\x00", b"\x03\x00"):
            raise ValueError(f"Unsupported NPY version: {ver!r}")
        width = 2 if ver[0] == 1 else 4
        hdr_len = int.from_bytes(_read_stream_exact(stream, width), "little")
        if not (0 < hdr_len <= 4096):
            raise ValueError(f"NPY header size out of bounds: {hdr_len}")
        hdr = _read_stream_exact(stream, hdr_len)
        if not hdr.endswith(b"\n"):
            raise ValueError("Invalid NPY header terminator")
        node = ast.parse(hdr.decode("utf-8").strip(), mode="eval").body
        if not isinstance(node, ast.Dict):
            raise ValueError("NPY header must be a dict literal")
        spec = _unique_json_pairs(list(zip(map(ast.literal_eval, node.keys), map(ast.literal_eval, node.values))))
        if set(spec) != {"descr", "fortran_order", "shape"} or spec["fortran_order"] is not False:
            raise ValueError("NPY must be C-contiguous with exact keys (descr, fortran_order, shape)")
        dtype = spec["descr"]
        if not isinstance(dtype, str) or dtype not in _NPY_STRUCT_CODE:
            raise ValueError(f"Unsupported NPY dtype: {dtype!r}")
        shape = spec["shape"]
        if (
            not isinstance(shape, tuple)
            or len(shape) not in (1, 2)
            or any(type(v) is not int or not (0 < v <= MAX_BUILD_TOKENS) for v in shape)
        ):
            raise ValueError(f"Invalid NPY shape: {shape!r}")
        self.shape = shape
        self.itemsize = struct.calcsize("<" + _NPY_STRUCT_CODE[dtype])
        cols = shape[1] if len(shape) == 2 else 1
        self.row_bytes = self.itemsize * cols
        self._unpack = struct.Struct("<" + _NPY_STRUCT_CODE[dtype] * cols).unpack
        expected_total = 8 + width + hdr_len + shape[0] * self.row_bytes
        if size != expected_total:
            raise ValueError(f"NPY file size mismatch: got {size}, expected {expected_total}")

    def read_row(self) -> tuple[Any, ...]:
        return self._unpack(_read_stream_exact(self.stream, self.row_bytes))

    def assert_eof(self) -> None:
        if self.stream.read(1):
            raise ValueError("Trailing bytes in NPY stream")


def _require_strict_int_token(val: Any, *, label: str) -> int:
    if isinstance(val, (bool, np.bool_)):
        raise ValueError(f"{label} must not be bool: {val!r}")
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        fv = float(val)
        if not math.isfinite(fv) or not fv.is_integer():
            raise ValueError(f"{label} must be an exact integer, got {val!r}")
        return int(fv)
    raise ValueError(f"{label} must be an integer, got {type(val).__name__}")


def _require_strict_finite_f64(val: Any, *, label: str) -> float:
    if isinstance(val, (bool, np.bool_)):
        raise ValueError(f"{label} must not be bool: {val!r}")
    try:
        fv = float(val)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be a finite float, got {val!r}") from exc
    if not math.isfinite(fv):
        raise ValueError(f"Non-finite summary value for {label}: {val!r}")
    return fv


def _validate_summary_row(
    values: Sequence[float],
    ids: Sequence[Any],
    logits: Sequence[float],
    *,
    start: int,
    tokens: Sequence[int],
    vocab_size: int,
    prev_pos: int,
) -> tuple[int, float, float, float, float, tuple[int, ...], tuple[float, ...]]:
    if isinstance(vocab_size, (bool, np.bool_)) or not isinstance(vocab_size, (int, np.integer)) or int(vocab_size) <= 0:
        raise ValueError(f"vocab_size must be a positive int, got {vocab_size!r}")
    vsz = int(vocab_size)
    pos_raw, log_z_raw, target_logit_raw, entropy_raw, unseen_raw = values
    pos = _require_strict_int_token(pos_raw, label="summary row index")
    if not (max(prev_pos + 1, start + 1) <= pos < start + len(tokens)):
        raise ValueError(f"Summary row index out of order or out of slice: {pos_raw}")
    int_ids = tuple(_require_strict_int_token(x, label="summary top-K token ID") for x in ids)
    if not (2 <= len(int_ids) <= 64) or len(set(int_ids)) != len(int_ids):
        raise ValueError("Invalid summary top-K token IDs")
    if any(x < 0 or x >= vsz for x in int_ids):
        raise ValueError("Summary top-K token ID outside vocabulary")
    log_z = _require_strict_finite_f64(log_z_raw, label="log_z")
    target_logit = _require_strict_finite_f64(target_logit_raw, label="target_logit")
    entropy = _require_strict_finite_f64(entropy_raw, label="entropy")
    unseen = _require_strict_finite_f64(unseen_raw, label="unseen")
    f_logits = tuple(_require_strict_finite_f64(v, label="top_logit") for v in logits)
    if len(f_logits) != len(int_ids):
        raise ValueError("Summary top-K logits length mismatch")
    if any((-f_logits[i], int_ids[i]) > (-f_logits[i + 1], int_ids[i + 1]) for i in range(len(int_ids) - 1)):
        raise ValueError("Summary top-K ordering inconsistent")
    if max(f_logits[0], target_logit) > log_z + 1e-6:
        raise ValueError("Summary log_z inconsistent with logits")
    m_logit = max(f_logits)
    top_lse = m_logit + math.log(math.fsum(math.exp(v - m_logit) for v in f_logits))
    if not math.isfinite(top_lse) or top_lse > log_z + 1e-4:
        raise ValueError(
            f"Summary top-K logsumexp ({top_lse}) exceeds log_z ({log_z}) beyond rounding tolerance"
        )
    y = int(tokens[pos - start])
    if y in int_ids:
        if abs(target_logit - f_logits[int_ids.index(y)]) > 1e-6:
            raise ValueError("Summary target_logit disagrees with top-K entry")
    elif target_logit > f_logits[-1] + 1e-6:
        raise ValueError("Summary target_logit exceeds bottom top-K logit for out-of-shortlist token")
    if not (0.0 <= unseen <= 1.0) or not (0.0 <= entropy <= math.log(vsz) + 1e-6):
        raise ValueError("Summary unseen mass or entropy out of bounds")
    return pos, log_z, target_logit, entropy, unseen, int_ids, f_logits


def iter_base_summary_rows(
    path: Path | str,
    expected_sha256: str | None = None,
    *,
    start: int,
    tokens: Sequence[int],
    vocab_size: int,
    row_limit: int = MAX_SUMMARY_ROWS,
    allowed_root: Path | str | None = None,
) -> Iterator[tuple[int, float, float, float, float, tuple[int, ...], tuple[float, ...]]]:
    """Stream validated base-head summary rows from `.npy` or DEFLATE `.npz` (`<= 64 MiB` expansion budget)."""
    if expected_sha256 is not None:
        _check_sha256_hex(expected_sha256, label="summary_sha256")
    if not (1 <= row_limit <= MAX_SUMMARY_ROWS):
        raise ValueError(f"row_limit must be in [1, {MAX_SUMMARY_ROWS}]")
    with ExitStack() as stack:
        fd, size = stack.enter_context(
            _open_bounded_fd(path, allowed_root=allowed_root, cap_bytes=MAX_FILE_BYTES, label="base summary")
        )
        if expected_sha256 is not None and _hash_fd(fd, size) != expected_sha256:
            raise ValueError("base summary SHA-256 mismatch")
        fh = stack.enter_context(os.fdopen(os.dup(fd), "rb"))
        suffix = Path(path).suffix.lower()
        prev_pos = start
        if suffix == ".npy":
            reader = _NpyRowReader(fh, size)
            if len(reader.shape) != 2 or not (9 <= reader.shape[1] <= 133) or reader.shape[1] % 2 != 1:
                raise ValueError("NPY summary must have shape (N, 5 + 2K) with K in [2, 64]")
            n_rows, width = reader.shape
            if n_rows > row_limit:
                raise ValueError(f"Summary row count {n_rows} exceeds limit {row_limit}")
            k = (width - 5) // 2
            for _ in range(n_rows):
                vals = reader.read_row()
                row = _validate_summary_row(
                    vals[:5], vals[5 : 5 + k], vals[5 + k :],
                    start=start, tokens=tokens, vocab_size=vocab_size, prev_pos=prev_pos,
                )
                prev_pos = row[0]
                yield row
            reader.assert_eof()
            return
        if suffix != ".npz":
            raise ValueError(f"Unsupported base summary suffix {suffix!r}; expected .npy or .npz")
        import io as _io

        fh.seek(0)
        raw_npz = fh.read(MAX_FILE_BYTES + 1)
        if len(raw_npz) > MAX_FILE_BYTES or len(raw_npz) != size:
            raise ValueError("NPZ base summary exceeded cap or changed during read")
        zf = stack.enter_context(zipfile.ZipFile(_io.BytesIO(raw_npz), "r"))
        _validate_strict_zip_bytes(raw_npz, zf, label="base summary")
        entries = zf.infolist()
        if (
            len(entries) != len(SUMMARY_NPZ_FIELDS)
            or {e.filename for e in entries} != {f"{k}.npy" for k in SUMMARY_NPZ_FIELDS}
            or sum(int(e.file_size) for e in entries) > MAX_EXPANSION_BYTES
            or any(
                (e.flag_bits & ~0x80E)
                or e.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                or e.file_size == 0
                for e in entries
            )
        ):
            raise ValueError("Invalid or over-budget NPZ base summary archive")

        # Track actual decompressed bytes across all members <= MAX_EXPANSION_BYTES
        class _BudgetedStream:
            def __init__(self, inner: Any, counter: list[int]) -> None:
                self._inner = inner
                self._counter = counter

            def read(self, n: int = -1) -> bytes:
                chunk = self._inner.read(n)
                self._counter[0] += len(chunk)
                if self._counter[0] > MAX_EXPANSION_BYTES:
                    raise ValueError(f"NPZ decompressed bytes exceed {MAX_EXPANSION_BYTES} B budget")
                return chunk

        expanded_bytes = [0]
        cols = [
            _NpyRowReader(
                _BudgetedStream(stack.enter_context(zf.open(zf.getinfo(f"{name}.npy"), "r")), expanded_bytes),
                int(zf.getinfo(f"{name}.npy").file_size),
            )
            for name in SUMMARY_NPZ_FIELDS
        ]
        n_rows = cols[0].shape[0]
        if (
            n_rows > row_limit
            or any(c.shape != (n_rows,) for c in cols[:5])
            or len(cols[5].shape) != 2
            or cols[5].shape != cols[6].shape
            or cols[5].shape[0] != n_rows
            or not (2 <= cols[5].shape[1] <= 64)
        ):
            raise ValueError("Invalid NPZ column shapes or row count")
        for _ in range(n_rows):
            row = _validate_summary_row(
                tuple(c.read_row()[0] for c in cols[:5]),
                cols[5].read_row(),
                cols[6].read_row(),
                start=start, tokens=tokens, vocab_size=vocab_size, prev_pos=prev_pos,
            )
            prev_pos = row[0]
            yield row
        for c in cols:
            c.assert_eof()


def _safetensors_tensor_nbytes(dtype: str, shape: Sequence[int]) -> int:
    if dtype not in _ST_DTYPES or len(shape) > 8:
        raise ValueError(f"Invalid safetensors dtype/shape: {dtype!r}, {shape!r}")
    if any(type(d) is not int or not (0 <= d <= MAX_FILE_BYTES) for d in shape):
        raise ValueError(f"Invalid safetensors dimension in {shape!r}")
    nbytes = int(math.prod(shape)) * _ST_DTYPES[dtype]
    if nbytes > MAX_FILE_BYTES:
        raise ValueError(f"Tensor exceeds cap: {nbytes} bytes")
    return nbytes


def serialize_safetensors_parts(
    tensors: Mapping[str, tuple[str, tuple[int, ...], bytes]],
    metadata: Mapping[str, str],
) -> list[bytes]:
    if any(not isinstance(k, str) or not isinstance(v, str) for k, v in metadata.items()):
        raise ValueError("safetensors metadata must map strings to strings")
    header: dict[str, Any] = {"__metadata__": dict(metadata)}
    names = sorted(tensors, key=lambda name: (len(tensors[name][2]) != 0, name))
    offset = 0
    for name in names:
        dtype, shape, data = tensors[name]
        if not name.startswith("cplm_head.") or len(data) != _safetensors_tensor_nbytes(dtype, shape):
            raise ValueError(f"Invalid tensor entry {name!r}")
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
    enc = _canonical_bytes(header)
    enc += b" " * (-len(enc) % 8)
    if len(enc) > MAX_HEADER_BYTES or 8 + len(enc) + offset > MAX_FILE_BYTES:
        raise ValueError("safetensors companion exceeds header or file cap")
    return [struct.pack("<Q", len(enc)), enc, *(tensors[n][2] for n in names)]


def read_safetensors_no_mmap(
    path: Path | str,
    *,
    expected_sha256: str | None = None,
    allowed_root: Path | str | None = None,
    load_payload: bool = True,
) -> tuple[dict[str, tuple[str, tuple[int, ...], bytes | None]], dict[str, str], str, int]:
    """Read a `.cplm.safetensors` companion via bounded fd I/O with zero `mmap`."""
    if expected_sha256 is not None:
        _check_sha256_hex(expected_sha256, label="safetensors_sha256")
    with _open_bounded_fd(path, allowed_root=allowed_root, cap_bytes=MAX_FILE_BYTES, label="safetensors") as (fd, size):
        digest = _hash_fd(fd, size)
        if expected_sha256 is not None and digest != expected_sha256:
            raise ValueError("safetensors SHA-256 mismatch")
        (hdr_len,) = struct.unpack("<Q", _read_exact_fd(fd, 8))
        if not (0 < hdr_len <= min(MAX_HEADER_BYTES, size - 8)):
            raise ValueError(f"Invalid safetensors header length: {hdr_len}")
        header = _strict_json_loads(_read_exact_fd(fd, hdr_len))
        if not isinstance(header, dict) or len(header) > 256:
            raise ValueError("Invalid safetensors header object")
        meta = header.pop("__metadata__", {})
        if not isinstance(meta, dict) or any(not isinstance(v, str) for v in meta.values()):
            raise ValueError("Invalid safetensors metadata")
        entries = []
        for name, item in header.items():
            if not name.startswith("cplm_head.") or not isinstance(item, dict) or set(item) != {"dtype", "shape", "data_offsets"}:
                raise ValueError(f"Invalid safetensors tensor metadata for {name!r}")
            offsets = item["data_offsets"]
            if not isinstance(offsets, list) or len(offsets) != 2 or any(type(x) is not int for x in offsets):
                raise ValueError(f"Invalid safetensors offsets for {name!r}")
            begin, end = offsets
            if begin < 0 or end - begin != _safetensors_tensor_nbytes(item["dtype"], item["shape"]):
                raise ValueError(f"safetensors offset/shape mismatch for {name!r}")
            entries.append((begin, end, name, item["dtype"], tuple(item["shape"])))
        tensors: dict[str, tuple[str, tuple[int, ...], bytes | None]] = {}
        cursor = 0
        payload_total = size - hdr_len - 8
        for begin, end, name, dtype, shape in sorted(entries):
            if cursor != begin or end > payload_total:
                raise ValueError("safetensors payload gap/overlap/overflow")
            payload = _read_exact_fd(fd, end - begin) if load_payload else None
            tensors[name] = (dtype, shape, payload)
            cursor = end
        if cursor != payload_total:
            raise ValueError("safetensors contains unreferenced trailing payload bytes")
    _verify_companion_receipt_metadata(meta, tensors=tensors)
    return tensors, meta, digest, size


def _project_mkn_table(
    group: str,
    counts: dict[tuple[int, ...], int],
    lower: dict[tuple[int, ...], int],
    base: Sequence[float],
    vocab_size: int,
    top_k: int,
    discounts: tuple[float, float, float],
) -> dict[str, np.ndarray]:
    grouped: dict[tuple[int, ...], list[tuple[int, int, int]]] = {}
    for key, raw in counts.items():
        ctx, tgt = key[:-1], key[-1]
        grouped.setdefault(ctx, []).append((tgt, raw, lower.get(key, raw)))
    rows: list[tuple[tuple[int, ...], list[tuple[int, int]]]] = []
    for ctx, cands in sorted(grouped.items()):
        total = float(sum(x[2] for x in cands))
        selected = sorted(cands, key=lambda x: (-x[1], x[0]))[:top_k]
        direct = [x[2] - discounts[min(x[2], 3) - 1] for x in selected]
        remainder = total - sum(direct)
        if remainder <= 0.0:
            raise ValueError("Non-positive MKN backoff mass")
        scores = [
            (d + remainder * base[x[0]]) / total if group == "uni" else d / remainder
            for x, d in zip(selected, direct)
        ]
        codes = encode_mkn_u16(np.asarray(scores, dtype="<f4"), group)
        ordered = sorted(zip(selected, codes.tolist()), key=lambda x: (-x[1], x[0][0]))
        rows.append((ctx, [(x[0][0], x[1]) for x in ordered]))
    if not rows:
        raise ValueError(f"OCSR14 requires non-empty {group} lexical table")
    p = f"lex.{group}."
    arrays: dict[str, np.ndarray] = {
        p + "indptr": np.asarray([0] + np.cumsum([len(r[1]) for r in rows]).tolist(), dtype="<u4"),
        p + "ids": np.asarray([t for _, r in rows for t, _ in r], dtype="<u2"),
        p + "log2_weights": np.asarray([w for _, r in rows for _, w in r], dtype="<u2"),
    }
    if group == "uni":
        arrays[p + "keys"] = np.asarray([c[0] for c, _ in rows], dtype="<u2")
    else:
        n_per_prev = np.bincount([c[0] for c, _ in rows], minlength=vocab_size)
        arrays[p + "prev_offsets"] = np.asarray([0] + np.cumsum(n_per_prev).tolist(), dtype="<u4")
        arrays[p + "cur_keys"] = np.asarray([c[1] for c, _ in rows], dtype="<u2")
    return arrays


def build_ocsr14_archive_bytes(
    tokens: Sequence[int],
    tokenizer_vocab: Mapping[str, int],
    tokenizer_sha256: str,
    *,
    vocab_size: int = 32768,
    sep_token_id: int = 15,
    top_k: int = 32,
    discounts: tuple[float, float, float] = (0.5, 1.0, 1.5),
    special_ids: Sequence[int] = (0, 1, 2, 15),
) -> tuple[bytes, dict[str, np.ndarray], dict[str, Any]]:
    """Build a bounded OCSR14 rANS archive and round-trip verify it without `mmap`."""
    from collections import Counter

    tok_sha = _check_sha256_hex(tokenizer_sha256, label="tokenizer_sha256")
    if len(tokens) > MAX_BUILD_TOKENS:
        raise ValueError(f"Token count {len(tokens)} exceeds build budget {MAX_BUILD_TOKENS}")
    uni: Counter[tuple[int, int]] = Counter()
    bi: Counter[tuple[int, int, int]] = Counter()
    skip: Counter[tuple[int, int, int]] = Counter()
    hist: list[int] = []
    for raw in tokens:
        t = int(raw)
        if not (0 <= t < vocab_size):
            raise ValueError(f"Token {t} outside vocabulary [0, {vocab_size})")
        if t != sep_token_id and hist:
            uni[(hist[-1], t)] += 1
            if len(hist) >= 2 and hist[-1] != sep_token_id:
                bi[(hist[-2], hist[-1], t)] += 1
            if len(hist) >= 3 and hist[-1] != sep_token_id and hist[-2] != sep_token_id:
                skip[(hist[-3], hist[-1], t)] += 1
        hist.append(t)
        if len(hist) > 3:
            del hist[0]
    lower: Counter[tuple[int, int]] = Counter()
    for _p, q, t in bi:
        lower[(q, t)] += 1
    base_counts = Counter(t for _q, t in uni)
    base = [(base_counts[t] + 0.5) / (len(uni) + 0.5 * vocab_size) for t in range(vocab_size)]
    arrays: dict[str, np.ndarray] = {}
    for g, cnt, low in (("uni", uni, lower), ("bi", bi, {}), ("skip", skip, {})):
        arrays.update(_project_mkn_table(g, cnt, low, base, vocab_size, top_k, discounts))

    special_set = set(special_ids) | {sep_token_id}
    stem_groups: dict[str, list[int]] = {}
    for surface, tid in tokenizer_vocab.items():
        stem = canonical_subword_stem(surface)
        if stem is not None and 0 <= int(tid) < vocab_size and int(tid) not in special_set:
            stem_groups.setdefault(stem, []).append(int(tid))
    stem_of_tok = np.full(vocab_size, -1, dtype="<i2")
    members: list[int] = []
    indptr = [0]
    for cls_idx, key in enumerate(sorted(stem_groups)):
        row = sorted(set(stem_groups[key]))
        stem_of_tok[row] = cls_idx
        members.extend(row)
        indptr.append(len(members))
    arrays["stem.indptr"] = np.asarray(indptr, dtype="<u2")
    arrays["stem.members_of_stem"] = np.asarray(members, dtype="<u2")
    arrays["stem.stem_of_tok"] = stem_of_tok
    ocsr14_validate_arrays(arrays, vocab_size=vocab_size, sep_token_id=sep_token_id)
    blob = encode_ocsr14_rans(
        arrays, vocab_size=vocab_size, sep_token_id=sep_token_id, tokenizer_sha256=bytes.fromhex(tok_sha)
    )
    restored, info = decode_ocsr14_rans(
        blob, vocab_size=vocab_size, sep_token_id=sep_token_id, expected_tokenizer_sha256=bytes.fromhex(tok_sha)
    )
    if any(not np.array_equal(a, restored[k]) for k, a in arrays.items()):
        raise AssertionError("OCSR14 round-trip mismatch")
    return blob, arrays, info


def encode_and_verify_ocz1(
    arrays: Mapping[str, np.ndarray],
    *,
    vocab_size: int,
    top_k: int,
) -> bytes:
    """Encode OCSR14 CSR rows as OCZ1 delta-zlib and verify round-trip under a 16 MiB cap."""
    csr: dict[str, np.ndarray] = {}
    for group in ("uni", "bi", "skip"):
        p = f"lex.{group}."
        q = f"cplm_head.lex_{group}_"
        if group == "uni":
            keys = arrays[p + "keys"].astype("<u2", copy=True)
        else:
            offsets = arrays[p + "prev_offsets"]
            prev = np.repeat(np.arange(vocab_size, dtype="<u4"), np.diff(offsets))
            keys = (prev << np.uint32(16)) | arrays[p + "cur_keys"].astype("<u4")
        csr[q + "keys"] = keys
        csr[q + "indptr"] = arrays[p + "indptr"].astype("<u4", copy=True)
        csr[q + "ids"] = arrays[p + "ids"].astype("<u2", copy=True)
        csr[q + "cnts"] = arrays[p + "log2_weights"].astype("<u2", copy=True)
    meta = {
        "orrery_cplm_lex_format": "csr_v1",
        "orrery_cplm_lex_score_encoding": "mkn_u16_v1",
        "orrery_cplm_lex_vocab_size": str(vocab_size),
        "orrery_cplm_lexical_top_k": str(top_k),
    }
    chunks: list[bytes] = []
    manifest: dict[str, Any] = {}
    offset = 0
    for key, arr in csr.items():
        suffix = key.rsplit("_", 1)[-1]
        delta = suffix in ("keys", "indptr")
        work = arr.copy()
        if delta and len(arr) > 1:
            work[1:] = arr[1:] - arr[:-1]
        data = work.tobytes()
        manifest[key] = {
            "dtype": "U32" if arr.dtype.itemsize == 4 else "U16",
            "numel": int(len(arr)),
            "enc": "delta" if delta else "raw",
            "offset": offset,
            "nbytes": len(data),
        }
        offset += len(data)
        chunks.append(data)
    raw = b"".join(chunks)
    hdr = _canonical_bytes({
        "schema": "orrery_cplm_lex_csr_delta_zlib_v1",
        "meta": meta,
        "tensors": manifest,
        "raw_nbytes": len(raw),
        "raw_sha256": _sha256_hex(raw),
    })
    blob = b"OCZ1" + struct.pack("<I", len(hdr)) + hdr + zlib.compress(raw, level=6)
    # Round-trip verify with strict expansion ceiling
    hdr_n = struct.unpack_from("<I", blob, 4)[0]
    parsed = _strict_json_loads(blob[8 : 8 + hdr_n])
    raw_n = int(parsed["raw_nbytes"])
    if not (0 < raw_n <= 16 * MIB):
        raise ValueError("OCZ1 expansion exceeds 16 MiB cap")
    dec = zlib.decompressobj()
    restored = dec.decompress(blob[8 + hdr_n :], raw_n + 1)
    if len(restored) != raw_n or not dec.eof or dec.unused_data or _sha256_hex(restored) != parsed["raw_sha256"]:
        raise ValueError("OCZ1 verification failed")
    return blob


def _lookup_row(arrays: Mapping[str, np.ndarray], group: str, prev: int, cur: int, vocab_size: int) -> list[tuple[int, float]]:
    if not (0 <= cur < vocab_size):
        return []
    p = f"lex.{group}."
    keys = arrays[p + ("keys" if group == "uni" else "cur_keys")]
    if group == "uni":
        lo, hi = 0, len(keys)
    elif 0 <= prev < vocab_size:
        po = arrays[p + "prev_offsets"]
        lo, hi = int(po[prev]), int(po[prev + 1])
    else:
        return []
    at = int(np.searchsorted(keys[lo:hi], cur)) + lo
    if at >= hi or int(keys[at]) != cur:
        return []
    ptr = arrays[p + "indptr"]
    s, e = int(ptr[at]), int(ptr[at + 1])
    ids = arrays[p + "ids"][s:e]
    vals = decode_mkn_u16(arrays[p + "log2_weights"][s:e], group)
    return list(zip(map(int, ids.tolist()), map(float, vals.tolist())))


def _tree_maps_from_arrays(arrays: Mapping[str, np.ndarray], vocab_size: int) -> dict[str, dict[Any, list[tuple[int, float]]]]:
    maps: dict[str, dict[Any, list[tuple[int, float]]]] = {"uni": {}, "bi": {}, "skip": {}}
    ukeys = arrays["lex.uni.keys"]
    for cur in ukeys.tolist():
        maps["uni"][int(cur)] = _lookup_row(arrays, "uni", -1, int(cur), vocab_size)
    for g in ("bi", "skip"):
        po = arrays[f"lex.{g}.prev_offsets"]
        ck = arrays[f"lex.{g}.cur_keys"]
        for prev in range(vocab_size):
            a, b = int(po[prev]), int(po[prev + 1])
            for idx in range(a, b):
                cur = int(ck[idx])
                maps[g][(prev, cur)] = _lookup_row(arrays, g, prev, cur, vocab_size)
    return maps


def _lexical_features_10f(
    arrays: Mapping[str, np.ndarray],
    prefix: Sequence[int],
    target: int,
    *,
    vocab_size: int,
    sep_token_id: int = 15,
    beta: float = 0.5,
) -> tuple[float, bool, tuple[float, ...]]:
    h = [int(t) for t in prefix[-32:]]
    if sep_token_id in h:
        h = h[len(h) - h[::-1].index(sep_token_id) - 1 :]
    if not h:
        return 0.0, False, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    seen = set(h)
    rows: dict[str, list[tuple[int, float]]] = {}
    for g, dist in (("uni", 0), ("bi", 1), ("skip", 2)):
        prev = h[-1 - dist] if dist and len(h) > dist else -1
        rows[g] = [(t, w) for t, w in _lookup_row(arrays, g, prev, h[-1], vocab_size) if t not in seen]
    raw_mass = {g: sum(w for _, w in r) for g, r in rows.items()}
    total = raw_mass["bi"] + raw_mass["uni"] + beta * raw_mass["skip"]
    dist_map: dict[int, float] = {}
    if total > 0.0 and math.isfinite(total):
        inv = 1.0 / max(total, 1e-30)
        for g in ("bi", "uni", "skip"):
            for tok, val in rows[g]:
                rw = float(np.float32(beta * val)) if g == "skip" else val
                w = float(np.float32(rw * inv))
                dist_map[tok] = float(np.float32(dist_map.get(tok, 0.0) + w))
    b_mass = float(np.float32(raw_mass["bi"]))
    s_mass = float(np.float32(raw_mass["skip"])) * 0.5
    agree = 0.0
    if b_mass > 0.0 and s_mass > 0.0:
        sk = dict(rows["skip"])
        agree = sum(w * sk.get(t, 0.0) * 0.5 for t, w in rows["bi"]) / (b_mass * s_mass)
    feats = (
        math.log1p(max(dist_map.values(), default=0.0)),
        float(b_mass > 0.0),
        float(s_mass > 0.0),
        float(np.float32(math.log1p(b_mass))),
        float(np.float32(math.log1p(s_mass))),
        float(np.float32(agree)),
    )
    return dist_map.get(int(target), 0.0), bool(dist_map), feats


LAZY_KEY = "orrery_cplm_lazy_tree2_v1_json"
LAZY_NAMES = {"greedy": "cplm_head.lazy_tree2_greedy", "T0.8": "cplm_head.lazy_tree2_t08"}
DECL_TENSOR = "cplm_head.richgate_12f_decl"
COMPANION_KIND_KEY = "cplm_companion_kind"
VALID_COMPANION_MODES = ("archive_only", "deployable")


W2_REPACK_BUNDLE_SCHEMA = "orrery_w2_repack_bundle_link_v1"
W2_REPACK_META_KEY = "orrery_w2_repack_receipt"
W2_REPACK_SHA_META_KEY = "orrery_w2_repack_sha256"
W2_REPACK_FORMATS: tuple[str, ...] = ("pq2_0", "q4_0")
_W2_BUNDLE_KEYS = frozenset({
    "schema",
    "format",
    "blocks",
    "had32_groups",
    "wire_bytes",
    "wire_sha256",
    "sidecar_basename",
})


def _normalize_w2_format(w2_repack_format: str) -> tuple[str, str]:
    if not isinstance(w2_repack_format, str):
        raise ValueError(f"w2_repack_format must be one of {W2_REPACK_FORMATS}, got {type(w2_repack_format).__name__}")
    fmt = w2_repack_format.strip().lower()
    if fmt == "pq2_0":
        return "pq2_0", "pq2"
    if fmt == "q4_0":
        return "q4_0", "q4"
    raise ValueError(f"Unsupported w2_repack_format {w2_repack_format!r}; expected one of {W2_REPACK_FORMATS}")


def _emit_w2_repack_sidecar(
    sidecar_path: Path | str,
    *,
    w2_repack_format: str = "pq2_0",
    w2_repack_input: np.ndarray | Path | str | None = None,
    allowed_root: Path | str,
    seed: int = 17,
) -> tuple[dict[str, Any], str, str, dict[str, Any]]:
    """Pack calibration weights into a confined W2 Had32 sidecar + receipt and build the bundle-link dict."""
    from orrery import w2_repack

    fmt, mode_short = _normalize_w2_format(w2_repack_format)
    if w2_repack_input is None:
        rng = np.random.default_rng(int(seed))
        arr = rng.normal(0.0, 0.35, size=(2, w2_repack.W2_PQ2_ELEMENTS)).astype(np.float32)
    elif isinstance(w2_repack_input, (str, os.PathLike)):
        raw_npy, _npy_real = w2_repack._read_bounded_confined(
            w2_repack_input,
            allowed_root=allowed_root,
            cap_bytes=MAX_FILE_BYTES,
            label="W2 input NPY",
        )
        arr = w2_repack._load_npy_bounded_f32(raw_npy)
    else:
        arr = w2_repack._validate_f32_input(w2_repack_input, label="w2_repack_input")

    sidecar_receipt_path = f"{sidecar_path}.receipt.json"
    fx_receipt = w2_repack.export_w2_repack_fixture(
        sidecar_path,
        arr,
        mode=mode_short,
        allowed_root=allowed_root,
        receipt_json=sidecar_receipt_path,
    )
    blocks = int(fx_receipt["blocks"])
    had32_groups = blocks * 4 if fmt == "pq2_0" else blocks
    sidecar_basename = os.path.basename(str(fx_receipt["output_bin_name"]))
    if not sidecar_basename or sidecar_basename in (".", "..") or "/" in sidecar_basename or "\\" in sidecar_basename:
        raise ValueError("Invalid W2 sidecar basename")
    bundle_link: dict[str, Any] = {
        "schema": W2_REPACK_BUNDLE_SCHEMA,
        "format": fmt,
        "blocks": blocks,
        "had32_groups": had32_groups,
        "wire_bytes": int(fx_receipt["packed_bytes"]),
        "wire_sha256": str(fx_receipt["packed_sha256"]),
        "sidecar_basename": sidecar_basename,
    }
    link_bytes = _canonical_bytes(bundle_link)
    link_sha = _sha256_hex(link_bytes)
    return bundle_link, link_bytes.decode("utf-8"), link_sha, fx_receipt


def _verify_w2_repack_bundle_metadata(meta: Mapping[str, str]) -> dict[str, Any] | None:
    """Validate cross-linked W2 repack receipt metadata strings (fail-closed on orphan/duplicate/tamper)."""
    from orrery import w2_repack

    has_rec = W2_REPACK_META_KEY in meta
    has_sha = W2_REPACK_SHA_META_KEY in meta
    if not has_rec and not has_sha:
        return None
    if has_rec != has_sha:
        missing = W2_REPACK_SHA_META_KEY if has_rec else W2_REPACK_META_KEY
        present = W2_REPACK_META_KEY if has_rec else W2_REPACK_SHA_META_KEY
        raise ValueError(f"Orphan W2 repack metadata key {present!r} missing required {missing!r}")
    raw_rec = meta[W2_REPACK_META_KEY]
    expected_sha = _check_sha256_hex(meta[W2_REPACK_SHA_META_KEY], label=W2_REPACK_SHA_META_KEY)
    doc = _strict_json_loads(raw_rec)
    if not isinstance(doc, dict) or set(doc) != _W2_BUNDLE_KEYS:
        raise ValueError("Invalid orrery_w2_repack_receipt schema keys")
    canonical_str = _canonical_bytes(doc).decode("utf-8")
    if raw_rec != canonical_str:
        raise ValueError("orrery_w2_repack_receipt must be canonical compact JSON")
    if _sha256_hex(canonical_str.encode("utf-8")) != expected_sha:
        raise ValueError("orrery_w2_repack_sha256 mismatch")
    if doc["schema"] != W2_REPACK_BUNDLE_SCHEMA:
        raise ValueError(f"Unsupported W2 repack bundle schema: {doc['schema']!r}")
    fmt = doc["format"]
    if fmt not in W2_REPACK_FORMATS:
        raise ValueError(f"Unsupported W2 repack format: {fmt!r}")
    blocks = doc["blocks"]
    had32_groups = doc["had32_groups"]
    wire_bytes = doc["wire_bytes"]
    if (
        type(blocks) is not int
        or blocks < 0
        or type(had32_groups) is not int
        or type(wire_bytes) is not int
    ):
        raise ValueError("W2 repack blocks, had32_groups, and wire_bytes must be exact integers")
    expected_groups = blocks * 4 if fmt == "pq2_0" else blocks
    if had32_groups != expected_groups:
        raise ValueError(
            f"W2 repack had32_groups mismatch for {fmt}: got {had32_groups}, expected {expected_groups}"
        )
    expected_bytes = blocks * (w2_repack.W2_PQ2_BYTES if fmt == "pq2_0" else w2_repack.W2_Q4_BYTES)
    if wire_bytes != expected_bytes:
        raise ValueError(f"W2 repack wire_bytes mismatch: got {wire_bytes}, expected {expected_bytes}")
    _check_sha256_hex(doc["wire_sha256"], label="wire_sha256")
    basename = doc["sidecar_basename"]
    if (
        not isinstance(basename, str)
        or not basename
        or basename in (".", "..")
        or "\x00" in basename
        or "/" in basename
        or "\\" in basename
        or os.path.basename(basename) != basename
    ):
        raise ValueError("W2 repack sidecar_basename must be a safe basename without directory separators")
    return doc


def _verify_companion_receipt_metadata(
    meta: Mapping[str, str],
    *,
    tensors: Mapping[str, tuple[str, tuple[int, ...], bytes | None]] | None = None,
) -> None:
    """Enforce canonical TREE2 draft/budget/pregate & richgate digests on persisted metadata."""
    _verify_w2_repack_bundle_metadata(meta)
    draft_canon_sha: str | None = None
    budget_canon_sha: str | None = None
    lazy_pregate_canon_sha: str | None = None

    # Reject orphan outer digest keys when their backing receipt JSON is absent.
    for digest_key, receipt_key in (
        ("orrery_cplm_tree2_draft_sha256", DRAFT_META_KEY),
        ("orrery_cplm_tree2_draft_payload_sha256", DRAFT_META_KEY),
        ("orrery_cplm_tree2_budget_sha256", BUDGET_META_KEY),
        ("orrery_cplm_tree2_budget_payload_sha256", BUDGET_META_KEY),
        ("orrery_cplm_tree2_lazy_pregate_sha256", LAZY_PREGATE_META_KEY),
        ("orrery_cplm_tree2_lazy_pregate_payload_sha256", LAZY_PREGATE_META_KEY),
        ("orrery_cplm_richgate_12f_decl_f32_sha256", DECL_META_KEY),
    ):
        if digest_key in meta and receipt_key not in meta:
            raise ValueError(f"Orphan digest metadata key {digest_key!r} missing required {receipt_key!r}")

    if DRAFT_META_KEY in meta:
        draft_doc = validate_tree2_draft_gate_receipt(_strict_json_loads(meta[DRAFT_META_KEY]))
        draft_canon_sha = _sha256_hex(_canonical_bytes(draft_doc))
        if (
            "orrery_cplm_tree2_draft_sha256" in meta
            and meta["orrery_cplm_tree2_draft_sha256"] != draft_canon_sha
        ):
            raise ValueError("Persisted TREE2 draft receipt canonical SHA-256 mismatch")
        if (
            "orrery_cplm_tree2_draft_payload_sha256" in meta
            and meta["orrery_cplm_tree2_draft_payload_sha256"] != draft_doc["payload_sha256"]
        ):
            raise ValueError("Persisted TREE2 draft receipt payload SHA-256 mismatch")

    if BUDGET_META_KEY in meta:
        budget_doc = validate_tree2_budget_controller_receipt(_strict_json_loads(meta[BUDGET_META_KEY]))
        budget_canon_sha = _sha256_hex(_canonical_bytes(budget_doc))
        if (
            "orrery_cplm_tree2_budget_sha256" in meta
            and meta["orrery_cplm_tree2_budget_sha256"] != budget_canon_sha
        ):
            raise ValueError("Persisted TREE2 budget receipt canonical SHA-256 mismatch")
        if (
            "orrery_cplm_tree2_budget_payload_sha256" in meta
            and meta["orrery_cplm_tree2_budget_payload_sha256"] != budget_doc["payload_sha256"]
        ):
            raise ValueError("Persisted TREE2 budget receipt payload SHA-256 mismatch")

    if LAZY_PREGATE_META_KEY in meta:
        lp_doc = validate_tree2_lazy_pregate_receipt(_strict_json_loads(meta[LAZY_PREGATE_META_KEY]))
        lazy_pregate_canon_sha = _sha256_hex(_canonical_bytes(lp_doc))
        if (
            "orrery_cplm_tree2_lazy_pregate_sha256" in meta
            and meta["orrery_cplm_tree2_lazy_pregate_sha256"] != lazy_pregate_canon_sha
        ):
            raise ValueError("Persisted TREE2 lazy pregate receipt canonical SHA-256 mismatch")
        if (
            "orrery_cplm_tree2_lazy_pregate_payload_sha256" in meta
            and meta["orrery_cplm_tree2_lazy_pregate_payload_sha256"] != lp_doc["payload_sha256"]
        ):
            raise ValueError("Persisted TREE2 lazy pregate receipt payload SHA-256 mismatch")

    if DECL_META_KEY in meta:
        decl_doc = validate_richgate_12f_decl_receipt(_strict_json_loads(meta[DECL_META_KEY]))
        if (
            "orrery_cplm_richgate_12f_decl_f32_sha256" in meta
            and meta["orrery_cplm_richgate_12f_decl_f32_sha256"] != decl_doc["payload_sha256"]
        ):
            raise ValueError("Persisted richgate 12f decl receipt payload SHA-256 mismatch")

    if ACTIVATION_META_KEY in meta:
        env = _strict_json_loads(meta[ACTIVATION_META_KEY])
        if not isinstance(env, dict):
            raise ValueError("Persisted activation envelope must be a JSON object")
        if "contextual_richgate_10f_noc3" in env and env["contextual_richgate_10f_noc3"] is not None:
            env_10f_sha = _sha256_hex(_canonical_bytes(env["contextual_richgate_10f_noc3"]))
            if env.get("richgate_10f_noc3_sha256") != env_10f_sha:
                raise ValueError("Persisted activation envelope 10f richgate canonical SHA-256 mismatch")
        if "tree2_draft_gate" in env and env["tree2_draft_gate"] is not None:
            env_draft_doc = validate_tree2_draft_gate_receipt(env["tree2_draft_gate"])
            env_draft_sha = _sha256_hex(_canonical_bytes(env_draft_doc))
            if env.get("tree2_draft_sha256") != env_draft_sha:
                raise ValueError("Persisted activation envelope TREE2 draft canonical SHA-256 mismatch")
            if "orrery_cplm_tree2_draft_sha256" in meta and meta["orrery_cplm_tree2_draft_sha256"] != env_draft_sha:
                raise ValueError("Outer orrery_cplm_tree2_draft_sha256 disagrees with activation envelope")
            if draft_canon_sha is not None and draft_canon_sha != env_draft_sha:
                raise ValueError("Persisted TREE2 draft receipt disagrees with activation envelope")
        if "cplm_tree2_budget_controller" in env and env["cplm_tree2_budget_controller"] is not None:
            if env.get("tree2_budget_controller") is not None:
                raise ValueError("Activation envelope contains conflicting dual TREE2 budget keys")
            env_budget_doc = validate_tree2_budget_controller_receipt(env["cplm_tree2_budget_controller"])
            env_budget_sha = _sha256_hex(_canonical_bytes(env_budget_doc))
            if env.get("tree2_budget_sha256") != env_budget_sha:
                raise ValueError("Persisted activation envelope TREE2 budget canonical SHA-256 mismatch")
            if "orrery_cplm_tree2_budget_sha256" in meta and meta["orrery_cplm_tree2_budget_sha256"] != env_budget_sha:
                raise ValueError("Outer orrery_cplm_tree2_budget_sha256 disagrees with activation envelope")
            if budget_canon_sha is not None and budget_canon_sha != env_budget_sha:
                raise ValueError("Persisted TREE2 budget receipt disagrees with activation envelope")
        if "tree2_lazy_pregate" in env and env["tree2_lazy_pregate"] is not None:
            env_lp_doc = validate_tree2_lazy_pregate_receipt(env["tree2_lazy_pregate"])
            env_lp_sha = _sha256_hex(_canonical_bytes(env_lp_doc))
            if env.get("tree2_lazy_pregate_sha256") != env_lp_sha:
                raise ValueError("Persisted activation envelope TREE2 lazy pregate canonical SHA-256 mismatch")
            if (
                "orrery_cplm_tree2_lazy_pregate_sha256" in meta
                and meta["orrery_cplm_tree2_lazy_pregate_sha256"] != env_lp_sha
            ):
                raise ValueError("Outer orrery_cplm_tree2_lazy_pregate_sha256 disagrees with activation envelope")
            if lazy_pregate_canon_sha is not None and lazy_pregate_canon_sha != env_lp_sha:
                raise ValueError("Persisted TREE2 lazy pregate receipt disagrees with activation envelope")

    kind = meta.get(COMPANION_KIND_KEY)
    if kind is not None and kind not in VALID_COMPANION_MODES:
        raise ValueError(f"Invalid {COMPANION_KIND_KEY}: {kind!r}")
    if kind == "deployable":
        raw_vsz = meta.get("orrery_cplm_lex_vocab_size")
        try:
            vsz = int(raw_vsz) if isinstance(raw_vsz, str) and raw_vsz.isdigit() else 0
        except (TypeError, ValueError):
            vsz = 0
        if vsz <= 0:
            raise ValueError(f"Deployable companion requires positive orrery_cplm_lex_vocab_size, got {raw_vsz!r}")
        if meta.get("orrery_cplm_use_mkn_backoff") != "1":
            raise ValueError("Deployable companion requires orrery_cplm_use_mkn_backoff='1'")
        if meta.get("orrery_cplm_use_dirichlet_backoff") == "1":
            raise ValueError("Deployable companion cannot enable both MKN and Dirichlet backoff")
        if (
            "orrery_cplm_lex_score_encoding" in meta
            and meta["orrery_cplm_lex_score_encoding"] != "mkn_u16_v1"
        ):
            raise ValueError(
                f"Deployable companion score encoding mismatch: {meta['orrery_cplm_lex_score_encoding']!r}"
            )
        expected_gate_in = cplm_novel_lex_gate_in_features(
            use_dirichlet_backoff=meta.get("orrery_cplm_use_dirichlet_backoff") == "1",
            use_mkn_backoff=meta.get("orrery_cplm_use_mkn_backoff") == "1",
            use_skip_bigram=meta.get("orrery_cplm_use_skip_bigram") == "1",
            use_rich_lex_gate=meta.get("orrery_cplm_use_rich_lex_gate") == "1",
        )
        if tensors is not None:
            for req_name in ("cplm_head.novel_lex_gate_proj.weight", "cplm_head.novel_lex_gate_proj.bias"):
                if req_name not in tensors:
                    raise ValueError(f"Deployable companion missing required tensor {req_name!r}")
            w_dt, w_sh, w_raw = tensors["cplm_head.novel_lex_gate_proj.weight"]
            b_dt, b_sh, b_raw = tensors["cplm_head.novel_lex_gate_proj.bias"]
            if w_dt != "F32" or w_sh != (1, expected_gate_in):
                raise ValueError(
                    f"Deployable novel_lex_gate_proj.weight must be F32 (1, {expected_gate_in}), got {w_dt} {w_sh}"
                )
            if b_dt != "F32" or b_sh != (1,):
                raise ValueError(f"Deployable novel_lex_gate_proj.bias must be F32 (1,), got {b_dt} {b_sh}")
            if w_raw is not None:
                if len(w_raw) != _safetensors_tensor_nbytes(w_dt, w_sh) or not bool(
                    np.all(np.isfinite(np.frombuffer(w_raw, dtype="<f4")))
                ):
                    raise ValueError("Deployable novel_lex_gate_proj.weight payload invalid or non-finite")
            if b_raw is not None:
                if len(b_raw) != _safetensors_tensor_nbytes(b_dt, b_sh) or not bool(
                    np.all(np.isfinite(np.frombuffer(b_raw, dtype="<f4")))
                ):
                    raise ValueError("Deployable novel_lex_gate_proj.bias payload invalid or non-finite")


def _validate_deployable_head_contract(
    head_tensors: Mapping[str, tuple[str, tuple[int, ...], bytes]] | None,
    head_metadata: Mapping[str, str] | None,
    vocab_size: int,
) -> None:
    """Validate full deployable serving contract before opening any output file."""
    if isinstance(vocab_size, (bool, np.bool_)) or type(vocab_size) is not int or vocab_size <= 0:
        raise ValueError(f"Deployable companion requires positive int vocab_size, got {vocab_size!r}")
    if not isinstance(head_metadata, Mapping):
        raise ValueError("Deployable companion requires head_metadata with MKN head flags")
    if head_metadata.get("orrery_cplm_use_mkn_backoff") != "1":
        raise ValueError("Deployable companion requires head_metadata['orrery_cplm_use_mkn_backoff'] == '1'")
    if head_metadata.get("orrery_cplm_use_dirichlet_backoff") == "1":
        raise ValueError("Deployable companion cannot set orrery_cplm_use_dirichlet_backoff='1' with MKN encoding")
    if "orrery_cplm_lex_score_encoding" in head_metadata and head_metadata["orrery_cplm_lex_score_encoding"] != "mkn_u16_v1":
        raise ValueError(
            f"Deployable companion score encoding mismatch: {head_metadata['orrery_cplm_lex_score_encoding']!r}"
        )
    if "orrery_cplm_lex_vocab_size" in head_metadata and str(head_metadata["orrery_cplm_lex_vocab_size"]) != str(vocab_size):
        raise ValueError(
            f"Deployable companion head vocab_size {head_metadata['orrery_cplm_lex_vocab_size']!r} != {vocab_size}"
        )
    expected_gate_in = cplm_novel_lex_gate_in_features(
        use_dirichlet_backoff=head_metadata.get("orrery_cplm_use_dirichlet_backoff") == "1",
        use_mkn_backoff=head_metadata.get("orrery_cplm_use_mkn_backoff") == "1",
        use_skip_bigram=head_metadata.get("orrery_cplm_use_skip_bigram") == "1",
        use_rich_lex_gate=head_metadata.get("orrery_cplm_use_rich_lex_gate") == "1",
    )
    if not isinstance(head_tensors, Mapping):
        raise ValueError("Deployable companion requires head_tensors with lexical gate projection tensors")
    for name, entry in head_tensors.items():
        if not isinstance(name, str) or not name.startswith("cplm_head."):
            raise ValueError(f"Deployable head tensor name must start with 'cplm_head.': {name!r}")
        if not isinstance(entry, tuple) or len(entry) != 3:
            raise ValueError(f"Invalid head tensor entry for {name!r}")
        dtype, shape, data = entry
        if not isinstance(data, (bytes, bytearray)) or len(data) != _safetensors_tensor_nbytes(dtype, shape):
            raise ValueError(f"Head tensor byte length/shape mismatch for {name!r}")
        if dtype == "F32":
            arr = np.frombuffer(data, dtype="<f4")
            if not bool(np.all(np.isfinite(arr))):
                raise ValueError(f"Non-finite F32 values in head tensor {name!r}")
    for req_name in ("cplm_head.novel_lex_gate_proj.weight", "cplm_head.novel_lex_gate_proj.bias"):
        if req_name not in head_tensors:
            raise ValueError(f"Deployable companion missing required head tensor {req_name!r}")
    w_dt, w_sh, _ = head_tensors["cplm_head.novel_lex_gate_proj.weight"]
    b_dt, b_sh, _ = head_tensors["cplm_head.novel_lex_gate_proj.bias"]
    if w_dt != "F32" or w_sh != (1, expected_gate_in):
        raise ValueError(
            f"Invalid novel_lex_gate_proj.weight dtype/shape: {w_dt} {w_sh}; expected F32 (1, {expected_gate_in})"
        )
    if b_dt != "F32" or b_sh != (1,):
        raise ValueError(f"Invalid novel_lex_gate_proj.bias dtype/shape: {b_dt} {b_sh}")


def fit_turnkey_decl(l6_gate, features_10f, cue, top, decl_p_y, *, min_positive=64, **base):
    """Fit the residual on a separate cue-enriched matrix, without refitting its 10f base."""
    from orrery.cplm_lexical import build_richgate_12f_decl_features, fit_contextual_richgate_12f_decl

    x = build_richgate_12f_decl_features(features_10f, cue, top)
    y = np.asarray(decl_p_y, dtype=np.float64)
    if (
        type(min_positive) is not int
        or min_positive < 1
        or y.shape != (len(x),)
        or not np.isfinite(y).all()
        or (y < 0).any()
        or (y > x[:, 11]).any()
        or (x[:, 11] > 1).any()
        or not np.isin(x[:, 10], [0.0, 1.0]).all()
    ):
        raise ValueError("invalid declaration observations")
    sizes = base.get("token_bytes")
    eligible = np.ones(len(y), dtype=bool) if sizes is None else np.asarray(sizes) > 0
    if eligible.shape != y.shape or np.count_nonzero(eligible & (x[:, 10] == 1) & (y > 0)) < min_positive:
        raise ValueError("insufficient positive declaration cue labels")
    return fit_contextual_richgate_12f_decl(x, decl_p_y=y, l6_gate=l6_gate, **base)


def lazy_tree2_codes(arrays, vocab_size=32768):
    """Precompute the unmasked lexical concentration lookup once per verified OCSR14 archive."""
    if not 1 <= vocab_size <= 32768:
        raise ValueError("15-bit Lazy TREE2 requires vocabulary <= 32768")
    uni, bi = bytearray(vocab_size), {}
    for group in ("uni", "bi"):
        prefix = "lex." + group + "."
        ptr = arrays[prefix + "indptr"]
        weights = decode_mkn_u16(arrays[prefix + "log2_weights"], group)
        keys = arrays[prefix + ("keys" if group == "uni" else "cur_keys")]
        prev = 0
        for i, cur in enumerate(keys):
            row = weights[ptr[i] : ptr[i + 1]].tolist()
            row_sum = sum(row)
            code = 0 if (not row or row_sum <= 0.0) else (1 + min(9, int(10 * max(row) / row_sum)))
            if group == "uni":
                uni[int(cur)] = code
            else:
                while arrays[prefix + "prev_offsets"][prev + 1] <= i:
                    prev += 1
                bi[(prev << 15) | int(cur)] = code
    return uni, bi


def lazy_tree2_bucket(history, unigram_codes, bigram_codes):
    """Codes 1..10 are top-share deciles, zero means no lexical row."""
    last = history[-1]
    if len(history) == 1:
        return unigram_codes[last]
    code = bigram_codes.get((history[-2] << 15) | last, 0)
    return (11 + code if code else unigram_codes[last]) + (44 if history.count(last) > 1 else 22)


def dispatch_lazy_tree2(history, codes, actions, *, issue_root, full_preview):
    """Return (budget, payload). The preview callback returns its own (budget, payload)."""
    action = actions[lazy_tree2_bucket(history, *codes)]
    if action == 0:
        return 1, None
    if action == 1:
        return 2, issue_root(history)
    if action == 2:
        return full_preview(history)
    raise ValueError("invalid lazy action")


def _survival_table(table):
    a = np.asarray(table)
    if a.shape != (66, 2) or a.dtype != np.dtype("<f4") or not np.isfinite(a).all():
        raise ValueError("expected finite 66 by 2 little-endian float32")
    if (a[:, 1] < 0).any() or (a[:, 0] > 1).any() or (a[:, 1] > a[:, 0]).any():
        raise ValueError("require 0 <= joint <= primary <= 1")
    return a


def fit_lazy_tree2(buckets, primary, child):
    """Fit survival and joint survival from conditional child probabilities."""
    idx = np.asarray(buckets)
    p, c = (np.asarray(x, dtype=np.float64) for x in (primary, child))
    if (
        idx.ndim != 1
        or not len(idx)
        or idx.dtype.kind not in "iu"
        or (idx < 0).any()
        or (idx >= 66).any()
    ):
        raise ValueError("invalid bucket indices")
    if any(
        x.shape != idx.shape or not np.isfinite(x).all() or (x < 0).any() or (x > 1).any()
        for x in (p, c)
    ):
        raise ValueError("invalid probabilities")
    idx = idx.astype(np.int64)
    counts = np.bincount(idx, minlength=66)
    out = [(np.bincount(idx, weights=y, minlength=66) + 4 * y.mean()) / (counts + 4) for y in (p, p * c)]
    return _survival_table(np.column_stack(out).astype("<f4"))


def fit_lazy_tree2_from_json_file(
    json_path: Path | str,
    *,
    allowed_root: Path | str | None = None,
) -> dict[str, Any]:
    """Confined zero-mmap JSON calibration loader that fits Lazy TREE2 survival tables via ``fit_lazy_tree2``."""
    if allowed_root is None:
        raise ValueError("allowed_root is required")
    p = Path(json_path)
    raw_str = str(p)
    if "\x00" in raw_str:
        raise ValueError("NUL byte in lazy-tree2 calibration JSON")
    if ".." in p.parts:
        raise ValueError("Parent traversal '..' not allowed in lazy-tree2 calibration JSON")
    root_real, root_pfx, root_nc, root_pfx_nc = resolve_root_dir(allowed_root, label="allowed_root")
    reanchored_abs = reanchor_under_root(
        p,
        root_real,
        root_pfx,
        root_nc,
        root_pfx_nc,
        label="lazy-tree2 calibration JSON",
        allow_root=False,
    )
    if not reanchored_abs.startswith(root_pfx):
        raise ValueError("lazy-tree2 calibration JSON escapes allowed_root")
    assert_no_symlink_or_reparse_chain(
        Path(reanchored_abs), label="lazy-tree2 calibration JSON", allowed_root=root_real
    )
    resolved = os.path.realpath(reanchored_abs)
    if not resolved.startswith(root_pfx):
        raise ValueError("lazy-tree2 calibration JSON resolves outside allowed_root")
    if not os.path.normcase(resolved).startswith(root_pfx_nc):
        raise ValueError("lazy-tree2 calibration JSON resolves outside allowed_root")

    raw_bytes = _read_verified_bytes(
        resolved,
        allowed_root=root_real,
        cap_bytes=MAX_FILE_BYTES,
        label="lazy-tree2 calibration JSON",
    )
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Invalid UTF-8 in lazy-tree2 calibration JSON: {exc}") from exc
    doc = _strict_json_loads(text)
    if not isinstance(doc, Mapping):
        raise ValueError("lazy-tree2 calibration JSON root must be an object")
    for req_key in ("buckets", "primary", "child"):
        if req_key not in doc:
            raise ValueError(f"lazy-tree2 calibration JSON missing required key {req_key!r}")
    buckets_raw = doc["buckets"]
    primary_raw = doc["primary"]
    child_raw = doc["child"]
    if not isinstance(buckets_raw, list) or not buckets_raw or not all(
        type(v) is int and 0 <= v < 66 for v in buckets_raw
    ):
        raise ValueError("buckets must be a non-empty JSON list of integers in [0, 65]")
    if not isinstance(primary_raw, list) or not primary_raw:
        raise ValueError("primary must be a non-empty JSON list of numbers")
    if not isinstance(child_raw, list) or not child_raw:
        raise ValueError("child must be a non-empty JSON list of numbers")
    primary_vals: list[float] = []
    for v in primary_raw:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError("primary must be a non-empty JSON list of numbers")
        try:
            fv = float(v)
        except OverflowError as exc:
            raise ValueError("non-finite probability") from exc
        if not math.isfinite(fv):
            raise ValueError("non-finite probability")
        primary_vals.append(fv)
    child_vals: list[float] = []
    for v in child_raw:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError("child must be a non-empty JSON list of numbers")
        try:
            fv = float(v)
        except OverflowError as exc:
            raise ValueError("non-finite probability") from exc
        if not math.isfinite(fv):
            raise ValueError("non-finite probability")
        child_vals.append(fv)
    buckets_arr = np.asarray(buckets_raw, dtype=np.int64)
    primary_arr = np.asarray(primary_vals, dtype=np.float64)
    child_arr = np.asarray(child_vals, dtype=np.float64)
    table = fit_lazy_tree2(buckets_arr, primary_arr, child_arr)
    counts = np.bincount(buckets_arr, minlength=66)
    return {
        "schema": "orrery_lazy_tree2_fit_v1",
        "sample_count": int(len(buckets_arr)),
        "bucket_count": 66,
        "nonzero_buckets": int(np.count_nonzero(counts)),
        "counts": [int(c) for c in counts.tolist()],
        "table": [[float(row[0]), float(row[1])] for row in table.tolist()],
    }


_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1


def _require_json_finite_float(val: Any, *, label: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    try:
        fv = float(val)
    except OverflowError as exc:
        raise ValueError(f"non-finite {label}") from exc
    if not math.isfinite(fv):
        raise ValueError(f"non-finite {label}")
    return fv


def _require_json_int64_list(raw: Any, *, label: str) -> list[int]:
    if not isinstance(raw, list):
        raise ValueError(f"{label} must be a JSON list of integers")
    out: list[int] = []
    for v in raw:
        if type(v) is not int or not (_INT64_MIN <= v <= _INT64_MAX):
            raise ValueError(f"{label} must contain int64 integers")
        out.append(v)
    return out


def _require_json_float_list(raw: Any, *, label: str) -> list[float]:
    if not isinstance(raw, list):
        raise ValueError(f"{label} must be a JSON list of numbers")
    return [_require_json_finite_float(v, label=label) for v in raw]


def score_richgate_10f_noc3_from_json_file(
    json_path: Path | str,
    *,
    allowed_root: Path | str | None = None,
) -> dict[str, Any]:
    """Confined zero-mmap JSON context scorer invoking ``score_richgate_10f_noc3_context``."""
    if allowed_root is None:
        raise ValueError("allowed_root is required")
    p = Path(json_path)
    raw_str = str(p)
    if "\x00" in raw_str:
        raise ValueError("NUL byte in richgate-10f context JSON")
    if ".." in p.parts:
        raise ValueError("Parent traversal '..' not allowed in richgate-10f context JSON")
    root_real, root_pfx, root_nc, root_pfx_nc = resolve_root_dir(allowed_root, label="allowed_root")
    reanchored_abs = reanchor_under_root(
        p,
        root_real,
        root_pfx,
        root_nc,
        root_pfx_nc,
        label="richgate-10f context JSON",
        allow_root=False,
    )
    if not reanchored_abs.startswith(root_pfx):
        raise ValueError("richgate-10f context JSON escapes allowed_root")
    assert_no_symlink_or_reparse_chain(
        Path(reanchored_abs), label="richgate-10f context JSON", allowed_root=root_real
    )
    resolved = os.path.realpath(reanchored_abs)
    if not resolved.startswith(root_pfx):
        raise ValueError("richgate-10f context JSON resolves outside allowed_root")
    if not os.path.normcase(resolved).startswith(root_pfx_nc):
        raise ValueError("richgate-10f context JSON resolves outside allowed_root")

    raw_bytes = _read_verified_bytes(
        resolved,
        allowed_root=root_real,
        cap_bytes=MAX_FILE_BYTES,
        label="richgate-10f context JSON",
    )
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Invalid UTF-8 in richgate-10f context JSON: {exc}") from exc
    doc = _strict_json_loads(text)
    if not isinstance(doc, Mapping):
        raise ValueError("richgate-10f context JSON root must be an object")
    for req_key in ("gate", "groups", "context", "target", "base_novel_entropy", "pointer_seen_mass", "base_top1_prob"):
        if req_key not in doc:
            raise ValueError(f"richgate-10f context JSON missing required key {req_key!r}")

    gate_raw = doc["gate"]
    if not isinstance(gate_raw, Mapping):
        raise ValueError("gate must be a JSON object")

    vocab_raw = doc.get("vocab_size", OCSR14_DEFAULT_VOCAB_SIZE)
    if type(vocab_raw) is not int or not (2 <= vocab_raw <= _INT64_MAX):
        raise ValueError("vocab_size must be an integer >= 2")
    vocab_size = int(vocab_raw)

    sep_raw = doc.get("sep_token_id", OCSR14_DEFAULT_SEP_ID)
    if type(sep_raw) is not int or not (0 <= sep_raw < vocab_size):
        raise ValueError("sep_token_id must be an integer in [0, vocab_size)")
    sep_token_id = int(sep_raw)

    scales_raw = doc.get("scales")
    if scales_raw is None:
        scales: tuple[float, float, float] = (1.0, 1.0, 0.5)
    else:
        if not isinstance(scales_raw, list) or len(scales_raw) != 3:
            raise ValueError("scales must be a JSON list of 3 finite numbers")
        s_vals = [_require_json_finite_float(v, label="scales") for v in scales_raw]
        if any(s < 0.0 for s in s_vals):
            raise ValueError("scales must be non-negative finite numbers")
        scales = (s_vals[0], s_vals[1], s_vals[2])

    target_raw = doc["target"]
    if type(target_raw) is not int or not (0 <= target_raw < vocab_size):
        raise ValueError("target must be an integer in [0, vocab_size)")
    target = int(target_raw)

    context_list = _require_json_int64_list(doc["context"], label="context")
    if any(t < 0 or t >= vocab_size for t in context_list):
        raise ValueError("context tokens must be in [0, vocab_size)")

    base_novel_entropy = _require_json_finite_float(doc["base_novel_entropy"], label="base_novel_entropy")
    pointer_seen_mass = _require_json_finite_float(doc["pointer_seen_mass"], label="pointer_seen_mass")
    base_top1_prob = _require_json_finite_float(doc["base_top1_prob"], label="base_top1_prob")

    groups_raw = doc["groups"]
    if not isinstance(groups_raw, Mapping):
        raise ValueError("groups must be a JSON object")
    parsed_groups: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for gname, gval in groups_raw.items():
        if gname not in ("uni", "bi", "skip"):
            raise ValueError(f"unsupported lexical group {gname!r}")
        if not isinstance(gval, list) or len(gval) != 4:
            raise ValueError(f"groups[{gname!r}] must be a 4-element list [keys, ptr, ids, weights]")
        keys_l = _require_json_int64_list(gval[0], label=f"groups[{gname!r}].keys")
        ptr_l = _require_json_int64_list(gval[1], label=f"groups[{gname!r}].ptr")
        ids_l = _require_json_int64_list(gval[2], label=f"groups[{gname!r}].ids")
        w_l = _require_json_float_list(gval[3], label=f"groups[{gname!r}].weights")
        if len(ptr_l) != len(keys_l) + 1:
            raise ValueError(f"groups[{gname!r}].ptr must have length len(keys)+1")
        if len(ids_l) != len(w_l):
            raise ValueError(f"groups[{gname!r}].ids and weights must have equal length")
        keys_arr = np.asarray(keys_l, dtype=np.int64)
        ptr_arr = np.asarray(ptr_l, dtype=np.int64)
        ids_arr = np.asarray(ids_l, dtype=np.int64)
        w_arr = np.asarray(w_l, dtype=np.float64)
        if len(keys_arr) > 0 and int(keys_arr[0]) < 0:
            raise ValueError(f"groups[{gname!r}].keys must be non-negative")
        if len(keys_arr) >= 2 and bool(np.any(keys_arr[1:] <= keys_arr[:-1])):
            raise ValueError(f"groups[{gname!r}].keys must be strictly increasing")
        if len(ptr_arr) >= 2 and bool(np.any(ptr_arr[1:] < ptr_arr[:-1])):
            raise ValueError(f"groups[{gname!r}].ptr must be non-decreasing")
        if int(ptr_arr[0]) != 0 or int(ptr_arr[-1]) != len(ids_arr):
            raise ValueError(f"groups[{gname!r}].ptr bounds must match ids length")
        if len(ids_arr) > 0 and (int(ids_arr.min()) < 0 or int(ids_arr.max()) >= vocab_size):
            raise ValueError(f"groups[{gname!r}].ids must be in [0, vocab_size)")
        if len(w_arr) > 0 and (not bool(np.isfinite(w_arr).all()) or bool(np.any(w_arr < 0.0))):
            raise ValueError(f"groups[{gname!r}].weights must be finite and non-negative")
        parsed_groups[gname] = (keys_arr, ptr_arr, ids_arr, w_arr)

    return score_richgate_10f_noc3_context(
        gate_raw,
        parsed_groups,
        context_list,
        target,
        base_novel_entropy=base_novel_entropy,
        pointer_seen_mass=pointer_seen_mass,
        base_top1_prob=base_top1_prob,
        vocab_size=vocab_size,
        sep_token_id=sep_token_id,
        scales=scales,
    )


def lazy_tree2_actions(table, counts, prices_us, root_us, preview_us):
    """Compile stage one. Byte codes are abstain, primary only and full preview."""
    a = _survival_table(table).astype(np.float64)
    n = np.asarray(counts, dtype=np.float64)
    prices = np.asarray(prices_us, dtype=np.float64)
    if (
        n.shape != (66,)
        or not np.isfinite(n).all()
        or n.min() < 0
        or n.sum() <= 0
        or prices.shape != (4,)
        or not np.isfinite(prices).all()
        or prices[0] <= 0
        or (np.diff(prices) <= 0).any()
        or not all(math.isfinite(x) and x >= 0 for x in (root_us, preview_us))
    ):
        raise ValueError("invalid lazy calibration costs or counts")
    n = n / n.sum()
    gain = prices[0]
    delta = prices[1] - prices[0] + root_us
    for _ in range(16):
        use = a[:, 0] * gain > delta
        gain = (prices[0] + delta * (n @ use)) / (1 + n @ (use * a[:, 0]))
    return bytes(
        0 if p * gain <= delta else 2 if j * gain > prices[3] - prices[1] + preview_us else 1
        for p, j in a
    )


def _embed_lazy(tensors, metadata, tables, counts, declaration):
    if declaration is None or set(tables) != set(LAZY_NAMES):
        raise ValueError("lazy needs both temperatures and the paired declaration gate")
    if any(name in tensors for name in (*LAZY_NAMES.values(), DECL_TENSOR)) or LAZY_KEY in metadata:
        raise ValueError("reserved lazy field collision")
    if (
        not isinstance(counts, (tuple, list))
        or len(counts) != 66
        or any(type(n) is not int or not 0 <= n <= 2**31 - 1 for n in counts)
        or not sum(counts)
    ):
        raise ValueError("bad lazy occupancy")
    raw = base64.b64decode(declaration["payload_b64"], validate=True)
    if len(raw) != 160 or metadata["orrery_cplm_richgate_10f_f32_sha256"] != _sha256_hex(raw[:112]):
        raise ValueError("embedded declaration gate and 10f base differ")
    tensors[DECL_TENSOR] = ("F32", (40,), raw)
    hashes = {DECL_TENSOR: _sha256_hex(raw)}
    for temp, name in LAZY_NAMES.items():
        buf = _survival_table(tables[temp]).tobytes()
        tensors[name] = ("F32", (66, 2), buf)
        hashes[name] = _sha256_hex(buf)
    metadata[LAZY_KEY] = _canonical_bytes(
        dict(
            schema="orrery_lazy_tree2_v1",
            columns=["primary", "joint"],
            counts=counts,
            digests=hashes,
            archive=metadata["orrery_cplm_lex_rans_blob_sha256"],
            draft=metadata["orrery_cplm_tree2_draft_payload_sha256"],
        )
    ).decode()


def unpack_lazy_tree2(tensors, metadata):
    """Use after read_safetensors_no_mmap with trusted expected_sha256 and load_payload=True."""
    _verify_companion_receipt_metadata(metadata, tensors=tensors)
    doc = _strict_json_loads(metadata[LAZY_KEY])
    gate = validate_richgate_12f_decl_receipt(_strict_json_loads(metadata[DECL_META_KEY]))
    draft = validate_tree2_draft_gate_receipt(_strict_json_loads(metadata[DRAFT_META_KEY]))
    if (
        draft["payload_sha256"] != metadata["orrery_cplm_tree2_draft_payload_sha256"]
        or gate["payload_sha256"] != metadata["orrery_cplm_richgate_12f_decl_f32_sha256"]
        or _sha256_hex(tensors[ARCHIVE_TENSOR_NAME][2]) != metadata["orrery_cplm_lex_rans_blob_sha256"]
    ):
        raise ValueError("lazy companion receipt mismatch")
    tables = {}
    for temp, name in LAZY_NAMES.items():
        dtype, shape, raw = tensors[name]
        if dtype != "F32" or shape != (66, 2) or raw is None or len(raw) != 528:
            raise ValueError("invalid survival tensor")
        tables[temp] = _survival_table(np.frombuffer(raw, "<f4").reshape(66, 2))
    expected = {}
    meta = dict(metadata)
    del meta[LAZY_KEY]
    _embed_lazy(expected, meta, tables, doc["counts"], gate)
    if meta[LAZY_KEY] != metadata[LAZY_KEY] or tensors[DECL_TENSOR] != expected[DECL_TENSOR]:
        raise ValueError("lazy table integrity mismatch")
    return tables, doc["counts"]


def build_turnkey_cplm_companion(
    *,
    output_path: Path | str,
    tokenizer_vocab: Mapping[str, int],
    tokenizer_sha256: str,
    train_tokens: Sequence[int],
    features_10f: np.ndarray,
    base_p: np.ndarray,
    base_outside: np.ndarray,
    lex_p_y: np.ndarray,
    lex_active_mass: np.ndarray,
    tree2_features_16f: np.ndarray,
    tree2_labels: np.ndarray,
    base_novel: np.ndarray | None = None,
    token_bytes: np.ndarray | None = None,
    archive_blob: bytes | None = None,
    head_tensors: Mapping[str, tuple[str, tuple[int, ...], bytes]] | None = None,
    head_metadata: Mapping[str, str] | None = None,
    richgate_12f_decl_doc: Mapping[str, Any] | None = None,
    decl_receipt: Mapping[str, Any] | None = None,
    tree2_budget_doc: Mapping[str, Any] | None = None,
    budget_receipt: Mapping[str, Any] | None = None,
    tree2_lazy_pregate_doc: Mapping[str, Any] | None = None,
    lazy_tables: Mapping[str, np.ndarray] | None = None,
    lazy_counts: Sequence[int] | None = None,
    companion_mode: str | None = None,
    require_deployable_head: bool = False,
    write_ocz1_path: Path | str | None = None,
    w2_repack_sidecar_path: Path | str | None = None,
    w2_repack_format: str = "pq2_0",
    w2_repack_input: np.ndarray | Path | str | None = None,
    w2_repack_seed: int = 17,
    allowed_root: Path | str | None = None,
    vocab_size: int = 32768,
    sep_token_id: int = 15,
    top_k: int = 32,
) -> dict[str, Any]:
    """Build, verify round-trip (zero mmap), and atomically publish a self-contained `.cplm.safetensors` companion."""
    if richgate_12f_decl_doc is not None and decl_receipt is not None:
        raise ValueError("Pass only one of richgate_12f_decl_doc or decl_receipt")
    if tree2_budget_doc is not None and budget_receipt is not None:
        raise ValueError("Pass only one of tree2_budget_doc or budget_receipt")
    if richgate_12f_decl_doc is None and decl_receipt is not None:
        richgate_12f_decl_doc = decl_receipt
    if tree2_budget_doc is None and budget_receipt is not None:
        tree2_budget_doc = budget_receipt

    if companion_mode is not None and companion_mode not in VALID_COMPANION_MODES:
        raise ValueError(
            f"Unsupported companion_mode {companion_mode!r}; expected one of {VALID_COMPANION_MODES}"
        )
    if require_deployable_head and companion_mode == "archive_only":
        raise ValueError("Contradictory companion_mode='archive_only' with require_deployable_head=True")
    effective_mode = "deployable" if (require_deployable_head or companion_mode == "deployable") else "archive_only"

    if effective_mode == "deployable":
        _validate_deployable_head_contract(head_tensors, head_metadata, vocab_size)
    if lazy_tables is not None and lazy_counts is None:
        raise ValueError("lazy_tables require lazy_counts")
    if lazy_tables is None and lazy_counts is not None:
        raise ValueError("counts require lazy tables")
    if w2_repack_sidecar_path is not None and allowed_root is None:
        raise ValueError("allowed_root is required when emitting W2 repack sidecar")

    tok_sha = _check_sha256_hex(tokenizer_sha256, label="tokenizer_sha256")
    if archive_blob is None:
        blob, arrays, arch_info = build_ocsr14_archive_bytes(
            train_tokens, tokenizer_vocab, tok_sha,
            vocab_size=vocab_size, sep_token_id=sep_token_id, top_k=top_k,
        )
    else:
        arrays, arch_info = decode_ocsr14_rans(
            archive_blob,
            vocab_size=vocab_size,
            sep_token_id=sep_token_id,
            expected_tokenizer_sha256=bytes.fromhex(tok_sha),
        )
        blob = bytes(archive_blob)

    ocz1_sha: str | None = None
    ocz1_len: int | None = None
    if write_ocz1_path is not None:
        ocz1_blob = encode_and_verify_ocz1(arrays, vocab_size=vocab_size, top_k=top_k)
        _atomic_write_confined(write_ocz1_path, [ocz1_blob], allowed_root=allowed_root, label="OCZ1 archive")
        ocz1_sha = _sha256_hex(ocz1_blob)
        ocz1_len = len(ocz1_blob)

    rg_10f_obj = fit_contextual_richgate_10f_noc3(
        np.asarray(features_10f, dtype=np.float64),
        base_p=np.asarray(base_p, dtype=np.float64),
        base_outside=np.asarray(base_outside, dtype=np.float64),
        lex_p_y=np.asarray(lex_p_y, dtype=np.float64),
        lex_active_mass=np.asarray(lex_active_mass, dtype=np.float64),
        base_novel=None if base_novel is None else np.asarray(base_novel, dtype=np.float64),
        token_bytes=None if token_bytes is None else np.asarray(token_bytes, dtype=np.float64),
    )
    rg_10f_doc = validate_richgate_10f_noc3_receipt(rg_10f_obj.to_receipt_dict())
    # Enforce exact float32 canonicality before digesting
    rg_10f_f32 = struct.pack(
        "<28f",
        *(_f32_exact(v) for v in (*rg_10f_doc["weights"], *rg_10f_doc["feature_mean"], *rg_10f_doc["feature_std"])),
    )
    rg_10f_f32_sha = _sha256_hex(rg_10f_f32)

    t2_draft_doc = validate_tree2_draft_gate_receipt(
        fit_tree2_draft_gate(
            np.asarray(tree2_features_16f, dtype=np.float64),
            np.asarray(tree2_labels, dtype=np.float64),
            target_schema=CONTEXTUAL_RICHGATE_10F_NOC3_SCHEMA,
        )
    )
    validated_budget = (
        validate_tree2_budget_controller_receipt(tree2_budget_doc)
        if tree2_budget_doc is not None
        else None
    )
    validated_lazy_pregate = (
        validate_tree2_lazy_pregate_receipt(tree2_lazy_pregate_doc)
        if tree2_lazy_pregate_doc is not None
        else None
    )
    validated_decl = (
        validate_richgate_12f_decl_receipt(richgate_12f_decl_doc)
        if richgate_12f_decl_doc is not None
        else None
    )

    lex_provenance = {
        "schema": "orrery_cplm_turnkey_provenance_v1",
        "tokenizer_sha256": tok_sha,
        "archive_sha256": _sha256_hex(blob),
        "vocab_size": int(vocab_size),
        "sep_token_id": int(sep_token_id),
        "top_k": int(top_k),
        "richgate_10f_f32_sha256": rg_10f_f32_sha,
    }
    if ocz1_sha is not None:
        lex_provenance["csr_delta_zlib_sha256"] = ocz1_sha
    lex_prov_bytes = _canonical_bytes(lex_provenance)
    lex_prov_sha = _sha256_hex(lex_prov_bytes)

    env_json = build_cplm_lex_activation_envelope(
        lex_prov_sha,
        richgate_10f_noc3_doc=rg_10f_doc,
        tree2_draft_doc=t2_draft_doc,
        tree2_budget_doc=validated_budget,
        tree2_lazy_pregate_doc=validated_lazy_pregate,
    )
    if len(env_json.encode("utf-8")) > MAX_ACTIVATION_ENVELOPE_BYTES:
        raise ValueError("Activation envelope exceeds 8192 B limit")
    env_obj_emitted = _strict_json_loads(env_json)

    _, _, *dims, tok_dig_b, payload_dig_b = struct.unpack_from("<8sI8I32s32s", blob)
    tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = dict(head_tensors or {})
    tensors[ARCHIVE_TENSOR_NAME] = ("U8", (len(blob),), blob)
    metadata: dict[str, str] = dict(head_metadata or {})
    metadata.update({
        COMPANION_KIND_KEY: effective_mode,
        "orrery_cplm_lex_format": "rans_v1",
        "orrery_cplm_lex_score_encoding": "mkn_u16_v1",
        "orrery_cplm_lex_vocab_size": str(vocab_size),
        "orrery_cplm_lexical_top_k": str(top_k),
        "orrery_cplm_lex_rans_blob_sha256": lex_provenance["archive_sha256"],
        "orrery_cplm_lex_rans_tokenizer_sha256": tok_dig_b.hex(),
        "orrery_cplm_lex_rans_payload_sha256": payload_dig_b.hex(),
        "orrery_cplm_lex_rans_raw_bytes": str(sum(int(a.nbytes) for a in arrays.values())),
        "orrery_cplm_lex_receipt_sha256": lex_prov_sha,
        "orrery_cplm_richgate_10f_f32_sha256": rg_10f_f32_sha,
        "orrery_cplm_tree2_draft_sha256": env_obj_emitted["tree2_draft_sha256"],
        "orrery_cplm_tree2_draft_payload_sha256": t2_draft_doc["payload_sha256"],
        ACTIVATION_META_KEY: env_json,
        DRAFT_META_KEY: _canonical_bytes(t2_draft_doc).decode("utf-8"),
        "orrery_cplm_turnkey_provenance_json": lex_prov_bytes.decode("utf-8"),
    })
    for dim_name, dim_val in zip(
        ("bi_rows", "bi_nnz", "skip_rows", "skip_nnz", "uni_rows", "uni_nnz", "morph_classes", "morph_members"),
        dims,
    ):
        metadata[f"orrery_cplm_lex_{dim_name}"] = str(dim_val)
    if validated_budget is not None:
        metadata[BUDGET_META_KEY] = _canonical_bytes(validated_budget).decode("utf-8")
        metadata["orrery_cplm_tree2_budget_sha256"] = env_obj_emitted["tree2_budget_sha256"]
        metadata["orrery_cplm_tree2_budget_payload_sha256"] = validated_budget["payload_sha256"]
    if validated_lazy_pregate is not None:
        metadata[LAZY_PREGATE_META_KEY] = _canonical_bytes(validated_lazy_pregate).decode("utf-8")
        metadata["orrery_cplm_tree2_lazy_pregate_sha256"] = env_obj_emitted["tree2_lazy_pregate_sha256"]
        metadata["orrery_cplm_tree2_lazy_pregate_payload_sha256"] = validated_lazy_pregate["payload_sha256"]
    if validated_decl is not None:
        metadata[DECL_META_KEY] = _canonical_bytes(validated_decl).decode("utf-8")
        metadata["orrery_cplm_richgate_12f_decl_f32_sha256"] = validated_decl["payload_sha256"]

    if lazy_tables is not None:
        _embed_lazy(tensors, metadata, lazy_tables, lazy_counts, validated_decl)
    elif lazy_counts is not None:
        raise ValueError("counts require lazy tables")

    w2_bundle_link: dict[str, Any] | None = None
    w2_link_sha: str | None = None
    w2_cleanup_paths: list[str] = []
    if w2_repack_sidecar_path is not None:
        if allowed_root is None:
            raise ValueError("allowed_root is required when emitting W2 repack sidecar")
        # Validate base companion header/tensors serialize cleanly BEFORE emitting any sidecar.
        _ = serialize_safetensors_parts(tensors, metadata)
        root_real_w2, root_pfx_w2, root_nc_w2, root_pfx_nc_w2 = _resolve_root_dir(
            allowed_root, label="allowed_root"
        )
        w2_sidecar_rec_path = f"{w2_repack_sidecar_path}.receipt.json"
        for p_str in (str(w2_repack_sidecar_path), w2_sidecar_rec_path):
            p_cased = _reanchor_under_root(
                p_str, root_real_w2, root_pfx_w2, root_nc_w2, root_pfx_nc_w2, label="W2 sidecar path", allow_root=False
            )
            _assert_no_symlink_or_reparse_chain(Path(p_cased), label="w2_sidecar", allowed_root=root_real_w2)
            p_real = os.path.realpath(p_cased)
            if not p_real.startswith(root_pfx_w2):
                raise ValueError("W2 sidecar path resolves outside allowed_root")
            if not os.path.lexists(p_real):
                w2_cleanup_paths.append(p_real)
        try:
            w2_bundle_link, w2_link_json, w2_link_sha, _w2_fx_receipt = _emit_w2_repack_sidecar(
                w2_repack_sidecar_path,
                w2_repack_format=w2_repack_format,
                w2_repack_input=w2_repack_input,
                allowed_root=allowed_root,
                seed=w2_repack_seed,
            )
        except Exception:
            for c_path in w2_cleanup_paths:
                if not c_path.startswith(root_pfx_w2):
                    continue
                if os.path.lexists(c_path):
                    try:
                        st_c = os.lstat(c_path)
                        if (
                            stat.S_ISREG(st_c.st_mode)
                            and not stat.S_ISLNK(st_c.st_mode)
                            and not (int(getattr(st_c, "st_file_attributes", 0) or 0) & _REPARSE_FLAG)
                        ):
                            os.unlink(c_path)
                    except OSError:
                        pass
            raise
        metadata[W2_REPACK_META_KEY] = w2_link_json
        metadata[W2_REPACK_SHA_META_KEY] = w2_link_sha

    def _cleanup_new_w2_sidecars() -> None:
        if not w2_cleanup_paths or allowed_root is None:
            return
        try:
            _rr, r_pfx, _r_nc, _r_pfx_nc = _resolve_root_dir(allowed_root, label="allowed_root")
        except ValueError:
            return
        for c_path in w2_cleanup_paths:
            if not c_path.startswith(r_pfx):
                continue
            if os.path.lexists(c_path):
                try:
                    st_c = os.lstat(c_path)
                    if (
                        stat.S_ISREG(st_c.st_mode)
                        and not stat.S_ISLNK(st_c.st_mode)
                        and not (int(getattr(st_c, "st_file_attributes", 0) or 0) & _REPARSE_FLAG)
                    ):
                        os.unlink(c_path)
                except OSError:
                    pass

    try:
        parts = serialize_safetensors_parts(tensors, metadata)
    except Exception:
        _cleanup_new_w2_sidecars()
        raise
    file_hasher = hashlib.sha256()
    for _chunk in parts:
        file_hasher.update(_chunk)
    expected_file_sha = file_hasher.hexdigest()

    def _verify_staged(staged_path: Path) -> tuple[str, int]:
        rd_tensors, rd_meta, rd_sha, rd_size = read_safetensors_no_mmap(
            staged_path, expected_sha256=expected_file_sha, allowed_root=allowed_root, load_payload=True
        )
        if rd_sha != expected_file_sha:
            raise ValueError("Staged companion SHA-256 readback mismatch")
        if rd_tensors[ARCHIVE_TENSOR_NAME][2] != blob:
            raise ValueError("Staged OCSR14 tensor bytes mismatch")
        env_obj = _strict_json_loads(rd_meta[ACTIVATION_META_KEY])
        if _sha256_hex(_canonical_bytes(env_obj["contextual_richgate_10f_noc3"])) != env_obj["richgate_10f_noc3_sha256"]:
            raise ValueError("Staged 10f richgate digest mismatch")
        if _sha256_hex(_canonical_bytes(env_obj["tree2_draft_gate"])) != env_obj["tree2_draft_sha256"]:
            raise ValueError("Staged TREE2 draft gate digest mismatch")
        if rd_meta.get("orrery_cplm_tree2_draft_sha256") != env_obj["tree2_draft_sha256"]:
            raise ValueError("Outer orrery_cplm_tree2_draft_sha256 disagrees with activation envelope")
        if validated_budget is not None:
            if _sha256_hex(_canonical_bytes(env_obj["cplm_tree2_budget_controller"])) != env_obj["tree2_budget_sha256"]:
                raise ValueError("Staged TREE2 budget controller digest mismatch")
            if rd_meta.get("orrery_cplm_tree2_budget_sha256") != env_obj["tree2_budget_sha256"]:
                raise ValueError("Outer orrery_cplm_tree2_budget_sha256 disagrees with activation envelope")
        if validated_lazy_pregate is not None:
            if _sha256_hex(_canonical_bytes(env_obj["tree2_lazy_pregate"])) != env_obj["tree2_lazy_pregate_sha256"]:
                raise ValueError("Staged TREE2 lazy pregate digest mismatch")
            if rd_meta.get("orrery_cplm_tree2_lazy_pregate_sha256") != env_obj["tree2_lazy_pregate_sha256"]:
                raise ValueError("Outer orrery_cplm_tree2_lazy_pregate_sha256 disagrees with activation envelope")
        if lazy_tables is not None:
            unpack_lazy_tree2(rd_tensors, rd_meta)
        if w2_bundle_link is not None:
            verified_w2 = _verify_w2_repack_bundle_metadata(rd_meta)
            if verified_w2 != w2_bundle_link or rd_meta.get(W2_REPACK_SHA_META_KEY) != w2_link_sha:
                raise ValueError("Staged W2 repack bundle link metadata mismatch")
        return rd_sha, rd_size

    try:
        (companion_sha, companion_bytes), dest_real = _atomic_write_confined(
            output_path,
            parts,
            allowed_root=allowed_root,
            before_replace=_verify_staged,
            label="CPLM turnkey companion",
        )
    except Exception:
        _cleanup_new_w2_sidecars()
        raise
    out_doc: dict[str, Any] = {
        "schema": "orrery_cplm_turnkey_result_v1",
        "companion_kind": effective_mode,
        "output_path": dest_real,
        "companion_sha256": companion_sha,
        "companion_bytes": companion_bytes,
        "ocsr14_bytes": len(blob),
        "ocsr14_sha256": lex_provenance["archive_sha256"],
        "ocz1_bytes": ocz1_len,
        "ocz1_sha256": ocz1_sha,
        "richgate_10f_f32_bytes": 112,
        "richgate_10f_f32_sha256": rg_10f_f32_sha,
        "richgate_12f_decl_f32_bytes": 160 if validated_decl is not None else None,
        "richgate_12f_decl_f32_sha256": validated_decl["payload_sha256"] if validated_decl is not None else None,
        "tree2_draft_f32_bytes": TREE2_DRAFT_PARAM_BYTES,
        "tree2_draft_sha256": env_obj_emitted["tree2_draft_sha256"],
        "tree2_draft_payload_sha256": t2_draft_doc["payload_sha256"],
        "tree2_budget_f32_bytes": TREE2_BUDGET_PARAM_BYTES if validated_budget is not None else None,
        "tree2_budget_sha256": env_obj_emitted["tree2_budget_sha256"] if validated_budget is not None else None,
        "tree2_budget_payload_sha256": validated_budget["payload_sha256"] if validated_budget is not None else None,
        "tree2_lazy_pregate_f32_bytes": TREE2_LAZY_PREGATE_PARAM_BYTES if validated_lazy_pregate is not None else None,
        "tree2_lazy_pregate_sha256": env_obj_emitted["tree2_lazy_pregate_sha256"] if validated_lazy_pregate is not None else None,
        "tree2_lazy_pregate_payload_sha256": validated_lazy_pregate["payload_sha256"] if validated_lazy_pregate is not None else None,
        "activation_envelope_bytes": len(env_json.encode("utf-8")),
        "archive_info": {k: v for k, v in arch_info.items() if not isinstance(v, (bytes, bytearray))},
    }
    if w2_bundle_link is not None:
        out_doc["w2_repack_receipt"] = w2_bundle_link
        out_doc["w2_repack_sha256"] = w2_link_sha
    return out_doc


def _read_u16_token_slice(
    path: Path | str,
    expected_sha256: str,
    start: int,
    count: int,
    vocab_size: int,
    *,
    allowed_root: Path | str | None,
    label: str,
) -> list[int]:
    from array import array

    if (
        isinstance(start, bool)
        or isinstance(count, bool)
        or not isinstance(start, int)
        or not isinstance(count, int)
        or start < 0
        or count < 0
    ):
        raise ValueError(f"Invalid slice bounds (start={start!r}, count={count!r}) for {label}")
    raw = _read_verified_bytes(path, expected_sha256, allowed_root=allowed_root, label=label)
    if len(raw) % 2 or 2 * (start + count) > len(raw):
        raise ValueError(f"Invalid uint16 shard slice in {label}")
    arr = array("H")
    arr.frombytes(raw[2 * start : 2 * (start + count)])
    if struct.pack("=H", 1) != b"\x01\x00":
        arr.byteswap()
    if len(arr) != count or (arr and max(arr) >= vocab_size):
        raise ValueError(f"Token outside vocabulary [0, {vocab_size}) in {label}")
    return list(arr)


def build_turnkey_from_config(
    config_path: Path | str,
    *,
    allowed_root: Path | str | None = None,
    w2_repack_sidecar_path: Path | str | None = None,
    w2_repack_format: str | None = None,
    w2_repack_input: np.ndarray | Path | str | None = None,
) -> dict[str, Any]:
    """Run the turnkey `.cplm.safetensors` pipeline from a Wave-24 lane08 JSON config."""
    caller_root_real, _cr_pfx, _cr_nc, _cr_pfx_nc = _resolve_root_dir(
        allowed_root if allowed_root is not None else os.path.dirname(os.path.realpath(str(config_path))),
        label="allowed_root",
    )
    cfg_raw = _read_verified_bytes(
        config_path, allowed_root=caller_root_real, cap_bytes=MAX_HEADER_BYTES, label="turnkey config"
    )
    cfg = _strict_json_loads(cfg_raw)
    if not isinstance(cfg, dict):
        raise ValueError("turnkey config must be a JSON object")
    cfg_root_val = cfg.get("allowed_root")
    if allowed_root is not None:
        if cfg_root_val is not None:
            if not isinstance(cfg_root_val, str) or not cfg_root_val.strip():
                raise ValueError("config allowed_root must be a non-empty string")
            cfg_root_real, _cf_pfx, cfg_root_nc, _cf_pfx_nc = _resolve_root_dir(cfg_root_val, label="config allowed_root")
            cr_pfx = caller_root_real if caller_root_real.endswith(os.sep) else (caller_root_real + os.sep)
            cr_nc = os.path.normcase(caller_root_real)
            cr_pfx_nc = os.path.normcase(cr_pfx)
            if cfg_root_nc != cr_nc and not cfg_root_nc.startswith(cr_pfx_nc):
                raise ValueError("config allowed_root escapes caller allowed_root")
            cfg_root_cased = _reanchor_under_root(
                cfg_root_real, caller_root_real, cr_pfx, cr_nc, cr_pfx_nc, label="config allowed_root", allow_root=True
            )
            if cfg_root_cased != caller_root_real:
                if not cfg_root_cased.startswith(cr_pfx):
                    raise ValueError("config allowed_root escapes caller allowed_root")
            root = cfg_root_cased
        else:
            root = caller_root_real
    elif cfg_root_val is not None:
        if not isinstance(cfg_root_val, str) or not cfg_root_val.strip():
            raise ValueError("config allowed_root must be a non-empty string")
        root, _r_pfx, _r_nc, _r_pfx_nc = _resolve_root_dir(cfg_root_val, label="config allowed_root")
    else:
        root = caller_root_real
    vocab_size = int(cfg.get("vocab_size", 32768))
    sep_id = int(cfg.get("sep_token_id", 15))
    top_k = int(cfg.get("top_k", 32))

    tok_raw = _read_verified_bytes(cfg["tokenizer"], cfg["tokenizer_sha256"], allowed_root=root, cap_bytes=8 * MIB, label="tokenizer")
    tok_json = _strict_json_loads(tok_raw)
    vocab = tok_json["model"]["vocab"]
    def _req_nonneg_int(val: Any, name: str) -> int:
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise ValueError(f"config field {name!r} must be a non-negative integer, got {val!r}")
        return int(val)

    train_tokens = _read_u16_token_slice(
        cfg["train"], cfg["train_sha256"],
        _req_nonneg_int(cfg["train_start"], "train_start"),
        _req_nonneg_int(cfg["train_count"], "train_count"),
        vocab_size, allowed_root=root, label="train shard",
    )
    val_tokens = _read_u16_token_slice(
        cfg["val"], cfg["val_sha256"],
        _req_nonneg_int(cfg["val_start"], "val_start"),
        _req_nonneg_int(cfg["val_count"], "val_count"),
        vocab_size, allowed_root=root, label="val shard",
    )
    if cfg["train_sha256"] == cfg["val_sha256"]:
        raise ValueError("train and val shards must be disjoint")
    archive_blob = None
    if cfg.get("archive"):
        archive_blob = _read_verified_bytes(
            cfg["archive"], cfg["archive_sha256"], allowed_root=root, cap_bytes=16 * MIB, label="archive"
        )
        arrays, _ = decode_ocsr14_rans(
            archive_blob, vocab_size=vocab_size, sep_token_id=sep_id, expected_tokenizer_sha256=bytes.fromhex(cfg["tokenizer_sha256"])
        )
    else:
        archive_blob, arrays, _ = build_ocsr14_archive_bytes(
            train_tokens, vocab, cfg["tokenizer_sha256"], vocab_size=vocab_size, sep_token_id=sep_id, top_k=top_k
        )
    head_tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    head_meta: dict[str, str] = {}
    if cfg.get("head"):
        rd_t, rd_m, _hsha, _hsz = read_safetensors_no_mmap(
            cfg["head"], expected_sha256=cfg["head_sha256"], allowed_root=root, load_payload=True
        )
        for k, (dt, sh, data) in rd_t.items():
            if not k.startswith(("cplm_head.lex_", "cplm_head.morph_")) and data is not None:
                head_tensors[k] = (dt, sh, data)
        head_meta = {k: v for k, v in rd_m.items() if not k.startswith(("orrery_cplm_lex_", "orrery_cplm_tree2_"))}

    tree_maps = _tree_maps_from_arrays(arrays, vocab_size)
    first = int(cfg["val_start"])
    f10_rows: list[list[float]] = []
    bp_rows: list[float] = []
    bo_rows: list[float] = []
    lp_rows: list[float] = []
    la_rows: list[float] = []
    bn_rows: list[float] = []
    t2_feats: list[np.ndarray] = []
    t2_labels: list[tuple[float, float]] = []
    for pos, log_z, logits_y, entropy, unseen, ids, logits in iter_base_summary_rows(
        cfg["summary"], cfg["summary_sha256"], start=first, tokens=val_tokens, vocab_size=vocab_size, allowed_root=root
    ):
        rel = pos - first
        prefix = val_tokens[max(0, rel - 32) : rel]
        if sep_id in prefix:
            prefix = prefix[len(prefix) - prefix[::-1].index(sep_id) :]
        if not prefix:
            continue
        y = val_tokens[rel]
        lex_p, active, lfeats = _lexical_features_10f(arrays, prefix, y, vocab_size=vocab_size, sep_token_id=sep_id)
        f10_rows.append([1.0, entropy, *lfeats[:3], 1.0 - unseen, *lfeats[3:], math.exp(logits[0] - log_z)])
        bp_rows.append(math.exp(logits_y - log_z))
        bo_rows.append(unseen if active else 0.0)
        lp_rows.append(lex_p)
        la_rows.append(1.0 if active else 0.0)
        bn_rows.append(1.0 if y not in prefix else 0.0)
        t_state = extract_tree2_draft_16f(
            prefix,
            uni_successors=tree_maps["uni"],
            bi_successors=tree_maps["bi"],
            skip_successors=tree_maps["skip"],
        )
        t2_feats.append(t_state["features"])
        t2_labels.append((float(t_state["ptr_ids"][0] == ids[0]), float(t_state["lex_ids"][0] == ids[0])))
    tree2_budget_doc = None
    if cfg.get("tree2_budget_receipt"):
        tb_raw = _read_verified_bytes(
            cfg["tree2_budget_receipt"],
            cfg.get("tree2_budget_receipt_sha256"),
            allowed_root=root,
            cap_bytes=MAX_HEADER_BYTES,
            label="tree2_budget_receipt",
        )
        tree2_budget_doc = validate_tree2_budget_controller_receipt(_strict_json_loads(tb_raw))
    tree2_lazy_pregate_doc = None
    if cfg.get("tree2_lazy_pregate_receipt"):
        tlp_raw = _read_verified_bytes(
            cfg["tree2_lazy_pregate_receipt"],
            cfg.get("tree2_lazy_pregate_receipt_sha256"),
            allowed_root=root,
            cap_bytes=MAX_HEADER_BYTES,
            label="tree2_lazy_pregate_receipt",
        )
        tree2_lazy_pregate_doc = validate_tree2_lazy_pregate_receipt(_strict_json_loads(tlp_raw))
    richgate_12f_decl_doc = None
    if cfg.get("richgate_12f_decl"):
        rg12_raw = _read_verified_bytes(
            cfg["richgate_12f_decl"],
            cfg.get("richgate_12f_decl_sha256"),
            allowed_root=root,
            cap_bytes=MAX_HEADER_BYTES,
            label="richgate_12f_decl",
        )
        richgate_12f_decl_doc = validate_richgate_12f_decl_receipt(_strict_json_loads(rg12_raw))
    eff_w2_sidecar = w2_repack_sidecar_path if w2_repack_sidecar_path is not None else cfg.get("w2_repack_sidecar_path")
    eff_w2_format = (
        w2_repack_format
        if w2_repack_format is not None
        else str(cfg.get("w2_repack_format", "pq2_0"))
    )
    eff_w2_input = w2_repack_input if w2_repack_input is not None else cfg.get("w2_repack_input_npy")
    result = build_turnkey_cplm_companion(
        output_path=cfg["output"],
        tokenizer_vocab=vocab,
        tokenizer_sha256=cfg["tokenizer_sha256"],
        train_tokens=train_tokens,
        features_10f=np.asarray(f10_rows, dtype=np.float64),
        base_p=np.asarray(bp_rows, dtype=np.float64),
        base_outside=np.asarray(bo_rows, dtype=np.float64),
        lex_p_y=np.asarray(lp_rows, dtype=np.float64),
        lex_active_mass=np.asarray(la_rows, dtype=np.float64),
        base_novel=np.asarray(bn_rows, dtype=np.float64),
        tree2_features_16f=np.asarray(t2_feats, dtype=np.float64),
        tree2_labels=np.asarray(t2_labels, dtype=np.float64),
        archive_blob=archive_blob,
        head_tensors=head_tensors or None,
        head_metadata=head_meta or None,
        richgate_12f_decl_doc=richgate_12f_decl_doc,
        tree2_budget_doc=tree2_budget_doc,
        tree2_lazy_pregate_doc=tree2_lazy_pregate_doc,
        companion_mode=cfg.get("companion_mode"),
        require_deployable_head=bool(cfg.get("require_deployable_head", False)),
        write_ocz1_path=cfg.get("delta_output"),
        w2_repack_sidecar_path=eff_w2_sidecar,
        w2_repack_format=eff_w2_format,
        w2_repack_input=eff_w2_input,
        allowed_root=root,
        vocab_size=vocab_size,
        sep_token_id=sep_id,
        top_k=top_k,
    )
    if "topopack_build" in cfg and cfg["topopack_build"] is not None:
        from orrery.repo_topopack import build_repo_topopack_from_dir

        tp_cfg = cfg["topopack_build"]
        if not isinstance(tp_cfg, Mapping):
            raise ValueError("config field 'topopack_build' must be a JSON object")
        for req_k in ("input_dir", "manifest_out", "packed_tokens_out"):
            if not isinstance(tp_cfg.get(req_k), str) or not tp_cfg[req_k].strip():
                raise ValueError(f"topopack_build requires non-empty string {req_k!r}")
        result["topopack_build"] = build_repo_topopack_from_dir(
            tp_cfg["input_dir"],
            tp_cfg["manifest_out"],
            tp_cfg["packed_tokens_out"],
            allowed_root=root,
            repo_name=tp_cfg.get("repo_name"),
            file_sep_id=int(tp_cfg.get("file_sep_id", sep_id)),
            capacity=int(tp_cfg.get("capacity", 8192)),
            chunk_target=int(tp_cfg.get("chunk_target", 3900)),
            order_policy=str(tp_cfg.get("order_policy", "causal_v1")),
        )
    if "repopack_windows" in cfg and cfg["repopack_windows"] is not None:
        rp_cfg = cfg["repopack_windows"]
        if isinstance(rp_cfg, (str, os.PathLike)):
            rp_raw = _read_verified_bytes(
                rp_cfg,
                cfg.get("repopack_windows_sha256"),
                allowed_root=root,
                cap_bytes=MAX_HEADER_BYTES,
                label="repopack_windows",
            )
            rp_spec = _strict_json_loads(rp_raw)
        elif isinstance(rp_cfg, Mapping):
            rp_spec = dict(rp_cfg)
        else:
            raise ValueError("config field 'repopack_windows' must be a JSON path or object")
        if not isinstance(rp_spec, Mapping) or not isinstance(rp_spec.get("files"), list):
            raise ValueError("repopack_windows must contain a 'files' list")
        rp_files: list[tuple[str, str]] = []
        for idx, item in enumerate(rp_spec["files"]):
            if not isinstance(item, (list, tuple)) or len(item) != 2 or not all(isinstance(x, str) for x in item):
                raise ValueError(f"repopack_windows files[{idx}] must be [rel_path, text]")
            rp_files.append((item[0], item[1]))
        rp_pieces = rp_spec.get("ring_pieces")
        if rp_pieces is None:
            id_to_piece = [""] * max(1, vocab_size)
            for piece, tid in vocab.items():
                if 0 <= int(tid) < len(id_to_piece):
                    id_to_piece[int(tid)] = str(piece)
            rp_pieces = id_to_piece
        piece_map = {str(p): i for i, p in enumerate(rp_pieces)}
        if isinstance(rp_spec.get("token_map"), Mapping):
            piece_map = {str(k): int(v) for k, v in rp_spec["token_map"].items()}
        if isinstance(rp_spec.get("file_tokens"), Mapping):
            ft_map = {str(k): [int(t) for t in v] for k, v in rp_spec["file_tokens"].items()}
            text_map: dict[str, list[int]] = {}
            for idx, (rel, txt) in enumerate(rp_files):
                toks_entry = ft_map.get(rel)
                if toks_entry is None:
                    toks_entry = ft_map.get(str(idx))
                if toks_entry is not None:
                    if txt in text_map and text_map[txt] != toks_entry:
                        raise ValueError("Conflicting file_tokens for duplicate file text")
                    text_map[txt] = toks_entry

            def _rp_tok_fn(text: str) -> list[int]:
                return list(text_map.get(text, ()))
        else:
            def _rp_tok_fn(text: str) -> list[int]:
                return [piece_map[ch] for ch in text if ch in piece_map]
        result["repopack_decl_carry"] = eval_repopack_decl_carry(
            rp_files,
            _rp_tok_fn,
            ring_pieces=rp_pieces,
            mode=str(rp_spec.get("mode", "carry_repo_pack")),
            capacity=int(rp_spec.get("capacity", 8192)),
            file_sep_id=int(rp_spec.get("file_sep_id", sep_id)),
        )
    return result


def build_golden_deployable_cplm_companion(
    output_path: Path | str,
    *,
    allowed_root: Path | str,
    seed: int = 17,
    dim: int = 64,
    hidden_size: int | None = None,
    vocab_size: int = 32768,
    sep_token_id: int = 15,
    top_k: int = 16,
    use_skip_bigram: bool = True,
    use_rich_lex_gate: bool = True,
    use_subword_morphology: bool = True,
    w2_repack_sidecar_path: Path | str | None = None,
    w2_repack_format: str = "pq2_0",
    w2_repack_input: np.ndarray | Path | str | None = None,
) -> dict[str, Any]:
    """Emit a deterministic, zero-mmap golden ``deployable`` ``.cplm.safetensors`` companion.

    Satisfies Orrery, Sonder-Runtime (``validate_cplm_header``), and Sonder-Inference
    (``CplmSidecar::Load``) simultaneously when ``vocab_size == 32768`` and ``use_skip_bigram=True``.
    Note: ``orrery_cplm_use_dirichlet_backoff`` is forced to ``"0"`` because all three repos reject
    enabling Dirichlet and MKN backoff simultaneously; ``novel_lex_gate_proj.weight`` has shape
    ``(1, cplm_novel_lex_gate_in_features(...))`` (``(1, 21)`` for ``mkn=1, skip=1, rich=1`` and
    ``(1, 14)`` for ``mkn=1, skip=0, rich=0``), while ``morph_gate_proj.weight`` is ``(1, 14)``.
    """
    if isinstance(dim, bool) or type(dim) is not int or dim < 2 or dim > 512 or dim % 2 != 0:
        raise ValueError(f"dim must be an even integer in [2, 512], got {dim!r}")
    eff_hidden = (dim * 2) if hidden_size is None else hidden_size
    if isinstance(eff_hidden, bool) or type(eff_hidden) is not int or eff_hidden <= 0:
        raise ValueError(f"hidden_size must be a positive integer, got {eff_hidden!r}")
    if isinstance(vocab_size, bool) or type(vocab_size) is not int or vocab_size < 32 or vocab_size > 32768:
        raise ValueError(f"vocab_size must be an integer in [32, 32768], got {vocab_size!r}")
    if isinstance(sep_token_id, bool) or type(sep_token_id) is not int or not (0 <= sep_token_id < vocab_size):
        raise ValueError(f"sep_token_id must be in [0, {vocab_size}), got {sep_token_id!r}")
    if isinstance(top_k, bool) or type(top_k) is not int or not (1 <= top_k <= 256):
        raise ValueError(f"top_k must be in [1, 256], got {top_k!r}")

    rng = np.random.default_rng(int(seed))
    tok_vocab: dict[str, int] = {
        "<pad>": 0,
        "<unk>": 1,
        "<bos>": 2,
        "alpha": 3,
        "beta": 4,
        "gamma": 5,
        "delta": 6,
        "def": 7,
        "return": 8,
        "run": 9,
        "running": 10,
        "play": 11,
        "playing": 12,
        "build": 13,
        "building": 14,
        "<|file_sep|>": sep_token_id,
    }
    tok_sha = _sha256_hex(_canonical_bytes({"schema": "orrery-golden-tok-v1", "seed": int(seed), "vocab": tok_vocab}))
    pattern = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, sep_token_id]
    train_tokens = (pattern * 24)

    n_rows = 96
    f10 = rng.normal(0.0, 0.35, size=(n_rows, 10)).astype(np.float64)
    f10[:, 0] = 1.0
    base_p = rng.uniform(0.05, 0.55, size=n_rows)
    base_out = rng.uniform(0.05, 0.35, size=n_rows)
    lex_p = rng.uniform(0.05, 0.65, size=n_rows)
    lex_act = np.ones(n_rows, dtype=np.float64)
    t2_f16 = rng.normal(0.0, 0.35, size=(n_rows, 16)).astype(np.float64)
    t2_f16[:, 0] = 1.0
    t2_labels = rng.integers(0, 2, size=(n_rows, 2)).astype(np.float64)

    # Fit 10f base first so the paired 12f_decl receipt shares the exact 112 B prefix.
    rg_10f_obj = fit_contextual_richgate_10f_noc3(
        f10,
        base_p=base_p,
        base_outside=base_out,
        lex_p_y=lex_p,
        lex_active_mass=lex_act,
    )
    cue = np.ones(n_rows, dtype=np.float64)
    top = rng.uniform(0.5, 0.95, size=n_rows)
    decl_p_y = np.minimum(top, rng.uniform(0.1, 0.8, size=n_rows))
    decl_obj = fit_turnkey_decl(
        rg_10f_obj,
        f10,
        cue,
        top,
        decl_p_y,
        min_positive=16,
        base_p=base_p,
        base_outside=base_out,
        lex_p_y=lex_p,
        lex_active_mass=lex_act,
    )
    decl_doc = validate_richgate_12f_decl_receipt(
        decl_obj.to_receipt_dict() if hasattr(decl_obj, "to_receipt_dict") else decl_obj
    )

    p9 = rng.normal(0.0, 0.25, size=(n_rows, 9)).astype(np.float64)
    p9[:, 0] = 1.0
    s3 = rng.normal(0.0, 0.25, size=(n_rows, 3)).astype(np.float64)
    c9 = rng.normal(0.0, 0.25, size=(n_rows, 9)).astype(np.float64)
    c9[:, 0] = 1.0
    gh = rng.integers(0, 2, size=(n_rows, 3)).astype(np.float64)
    sh = rng.integers(0, 2, size=(n_rows, 3)).astype(np.float64)
    budget_doc = validate_tree2_budget_controller_receipt(
        fit_tree2_budget_controller(
            p9,
            s3,
            c9,
            greedy_hits=gh,
            stochastic_hits=sh,
            target_schema=CONTEXTUAL_RICHGATE_10F_NOC3_SCHEMA,
            greedy_dynamic_opt_in=False,
        )
    )

    buckets = np.arange(n_rows, dtype=np.int64) % 66
    gp = rng.uniform(0.1, 0.9, size=n_rows)
    gj = gp * rng.uniform(0.1, 0.9, size=n_rows)
    sp = rng.uniform(0.1, 0.9, size=n_rows)
    sj = sp * rng.uniform(0.1, 0.9, size=n_rows)
    lazy_pregate_doc = validate_tree2_lazy_pregate_receipt(
        fit_tree2_lazy_pregate(
            buckets,
            np.column_stack([gp, gj]),
            np.column_stack([sp, sj]),
            target_schema=CONTEXTUAL_RICHGATE_10F_NOC3_SCHEMA,
            greedy_fixed_budget=2,
            greedy_dynamic_opt_in=False,
        )
    )

    def _f32_bytes(shape: tuple[int, ...], *, fill: float | None = None, scale: float = 0.02) -> tuple[str, tuple[int, ...], bytes]:
        if fill is not None:
            arr = np.full(shape, fill, dtype="<f4")
        else:
            arr = rng.normal(0.0, scale, size=shape).astype("<f4")
        return ("F32", shape, arr.tobytes())

    gate_in = cplm_novel_lex_gate_in_features(
        use_dirichlet_backoff=False,
        use_mkn_backoff=True,
        use_skip_bigram=use_skip_bigram,
        use_rich_lex_gate=use_rich_lex_gate,
    )
    head_tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {
        # Base symbolic copy head
        "cplm_head.q_sym_proj.weight": _f32_bytes((dim, eff_hidden)),
        "cplm_head.k_sym_proj.weight": _f32_bytes((dim, eff_hidden)),
        "cplm_head.q_sym_norm.weight": _f32_bytes((dim,), fill=1.0),
        "cplm_head.k_sym_norm.weight": _f32_bytes((dim,), fill=1.0),
        "cplm_head.w_copy_sym": _f32_bytes((eff_hidden,)),
        "cplm_head.copy_sym_bias": _f32_bytes((1,), fill=0.0),
        "cplm_head.k_sym_sink": _f32_bytes((dim,)),
        "cplm_head.sink_sym_bias": _f32_bytes((1,), fill=0.0),
        # Induction head
        "cplm_head.q_ind_proj.weight": _f32_bytes((dim, eff_hidden)),
        "cplm_head.k_ind_proj.weight": _f32_bytes((dim, eff_hidden)),
        "cplm_head.q_ind_norm.weight": _f32_bytes((dim,), fill=1.0),
        "cplm_head.k_ind_norm.weight": _f32_bytes((dim,), fill=1.0),
        "cplm_head.w_copy_ind": _f32_bytes((eff_hidden,)),
        "cplm_head.copy_ind_bias": _f32_bytes((1,), fill=0.0),
        "cplm_head.k_ind_sink": _f32_bytes((dim,)),
        "cplm_head.sink_ind_bias": _f32_bytes((1,), fill=0.0),
        "cplm_head.sink_ind_len_scale": _f32_bytes((1,), fill=0.0),
        "cplm_head.ssmax_ind": _f32_bytes((1,), fill=0.0),
        "cplm_head.sfx_weights": _f32_bytes((3,), fill=0.0),
        "cplm_head.raw_recency": _f32_bytes((1,), fill=0.0),
        # Uncertainty gate
        "cplm_head.router_gate_prior": _f32_bytes((10, 2), fill=0.0),
        "cplm_head.router_gate_fc1.weight": _f32_bytes((16, 10)),
        "cplm_head.router_gate_fc1.bias": _f32_bytes((16,), fill=0.0),
        "cplm_head.router_gate_fc2.weight": _f32_bytes((2, 16)),
        # Novel lexical gate
        "cplm_head.novel_lex_gate_proj.weight": _f32_bytes((1, gate_in)),
        "cplm_head.novel_lex_gate_proj.bias": _f32_bytes((1,), fill=-3.89182),
    }
    if use_skip_bigram:
        head_tensors["cplm_head.raw_beta_skip"] = _f32_bytes((1,), fill=0.0)
    if use_subword_morphology:
        head_tensors["cplm_head.morph_gate_proj.weight"] = _f32_bytes((1, 14))
        head_tensors["cplm_head.morph_gate_proj.bias"] = _f32_bytes((1,), fill=-3.5)

    head_meta: dict[str, str] = {
        "orrery_cplm_dim": str(dim),
        "orrery_cplm_vocab_size": str(vocab_size),
        "orrery_cplm_lex_vocab_size": str(vocab_size),
        "orrery_cplm_use_induction": "1",
        "orrery_cplm_use_uncertainty_gate": "1",
        "orrery_cplm_use_novel_lexical_mem": "1",
        "orrery_cplm_use_dirichlet_backoff": "0",
        "orrery_cplm_use_mkn_backoff": "1",
        "orrery_cplm_use_skip_bigram": "1" if use_skip_bigram else "0",
        "orrery_cplm_use_rich_lex_gate": "1" if use_rich_lex_gate else "0",
        "orrery_cplm_use_subword_morphology": "1" if use_subword_morphology else "0",
        "orrery_cplm_lex_format": "rans_v1",
        "orrery_cplm_lex_score_encoding": "mkn_u16_v1",
        "orrery_cplm_lexical_top_k": str(top_k),
        "orrery_bos_token_id": str(sep_token_id),
    }

    res = build_turnkey_cplm_companion(
        output_path=output_path,
        tokenizer_vocab=tok_vocab,
        tokenizer_sha256=tok_sha,
        train_tokens=train_tokens,
        features_10f=f10,
        base_p=base_p,
        base_outside=base_out,
        lex_p_y=lex_p,
        lex_active_mass=lex_act,
        tree2_features_16f=t2_f16,
        tree2_labels=t2_labels,
        head_tensors=head_tensors,
        head_metadata=head_meta,
        richgate_12f_decl_doc=decl_doc,
        tree2_budget_doc=budget_doc,
        tree2_lazy_pregate_doc=lazy_pregate_doc,
        companion_mode="deployable",
        require_deployable_head=True,
        w2_repack_sidecar_path=w2_repack_sidecar_path,
        w2_repack_format=w2_repack_format,
        w2_repack_input=w2_repack_input,
        w2_repack_seed=seed,
        allowed_root=allowed_root,
        vocab_size=vocab_size,
        sep_token_id=sep_token_id,
        top_k=top_k,
    )
    res["novel_lex_gate_in_features"] = gate_in
    res["hidden_size"] = eff_hidden
    res["vocab_size"] = vocab_size
    res["cross_repo_rans_v1_vocab_ok"] = bool(vocab_size == 32768 and use_skip_bigram)
    return res


def _evaluate_lazy_tree2_policy_from_loaded(
    tensors: Mapping[str, tuple[str, tuple[int, ...], bytes | None]],
    meta: Mapping[str, str],
    *,
    temperature_mode: str = "T0.8",
    root_us: float = 0.35,
    preview_us: float = 0.85,
    histories: Sequence[Sequence[int]] | None = None,
) -> dict[str, Any]:
    """Evaluate embedded Lazy TREE2 policy from already-loaded companion tensors and metadata."""
    if not isinstance(temperature_mode, str) or temperature_mode not in LAZY_NAMES:
        raise ValueError(f"Unsupported temperature_mode {temperature_mode!r}; expected one of {tuple(LAZY_NAMES)}")
    if (
        isinstance(root_us, bool)
        or isinstance(preview_us, bool)
        or not isinstance(root_us, (int, float))
        or not isinstance(preview_us, (int, float))
        or not math.isfinite(float(root_us))
        or not math.isfinite(float(preview_us))
        or float(root_us) < 0.0
        or float(preview_us) < 0.0
    ):
        raise ValueError("root_us and preview_us must be finite non-negative numbers")
    if LAZY_KEY not in meta:
        raise ValueError(f"Companion missing required metadata key {LAZY_KEY!r}")
    if BUDGET_META_KEY not in meta:
        raise ValueError(f"Companion missing required metadata key {BUDGET_META_KEY!r}")
    if ARCHIVE_TENSOR_NAME not in tensors:
        raise ValueError(f"Companion missing required tensor {ARCHIVE_TENSOR_NAME!r}")
    a_dt, a_sh, a_raw = tensors[ARCHIVE_TENSOR_NAME]
    if a_dt != "U8" or len(a_sh) != 1 or a_raw is None:
        raise ValueError(f"{ARCHIVE_TENSOR_NAME!r} must be a 1-D U8 tensor")

    tables, counts = unpack_lazy_tree2(tensors, meta)
    budget_doc = validate_tree2_budget_controller_receipt(_strict_json_loads(meta[BUDGET_META_KEY]))
    prices_us = [float(v) for v in budget_doc["price_profile"]]

    vocab_size = int(meta["orrery_cplm_lex_vocab_size"])
    sep_token_id = int(meta.get("orrery_bos_token_id", "15"))
    tok_hex = meta.get("orrery_cplm_lex_rans_tokenizer_sha256")
    arrays, _info = decode_ocsr14_rans(
        a_raw,
        vocab_size=vocab_size,
        sep_token_id=sep_token_id,
        expected_tokenizer_sha256=bytes.fromhex(tok_hex) if tok_hex else None,
    )

    codes = lazy_tree2_codes(arrays, vocab_size=vocab_size)
    actions = lazy_tree2_actions(tables[temperature_mode], counts, prices_us, float(root_us), float(preview_us))

    eval_histories: list[list[int]] = []
    if histories is None:
        uni_keys = arrays.get("lex.uni.keys")
        if uni_keys is not None and len(uni_keys) > 0:
            sample_uni = [int(k) for k in uni_keys[:8].tolist()]
            for tok in sample_uni:
                eval_histories.append([tok])
            if len(sample_uni) >= 2:
                for i in range(len(sample_uni) - 1):
                    eval_histories.append([sample_uni[i], sample_uni[i + 1]])
                    if len(eval_histories) >= 16:
                        break
        if not eval_histories:
            eval_histories = [[0]]
    else:
        if isinstance(histories, (str, bytes)) or not isinstance(histories, Sequence) or not (1 <= len(histories) <= 4096):
            raise ValueError("histories must be a sequence of 1..4096 non-empty token-id sequences")
        for idx, h_raw in enumerate(histories):
            if isinstance(h_raw, (str, bytes)) or not isinstance(h_raw, Sequence) or not (1 <= len(h_raw) <= 512):
                raise ValueError(f"histories[{idx}] must be a non-empty sequence of 1..512 token ids")
            h_clean: list[int] = []
            for tid in h_raw:
                if isinstance(tid, bool) or type(tid) is not int or not (0 <= tid < vocab_size):
                    raise ValueError(f"Invalid token id {tid!r} in histories[{idx}] for vocab_size={vocab_size}")
                h_clean.append(tid)
            eval_histories.append(h_clean)

    ordinary_b1 = 0
    root_b2 = 0
    full_preview = 0
    for h in eval_histories:
        budget, _payload = dispatch_lazy_tree2(
            h,
            codes,
            actions,
            issue_root=lambda hist: ("root_b2", int(hist[-1])),
            full_preview=lambda hist: (4, ("full_preview", int(hist[-1]))),
        )
        if budget == 1:
            ordinary_b1 += 1
        elif budget == 2:
            root_b2 += 1
        else:
            full_preview += 1

    return {
        "schema": "orrery_lazy_tree2_policy_eval_v1",
        "temperature_mode": temperature_mode,
        "vocab_size": vocab_size,
        "prices_us": prices_us,
        "root_us": float(root_us),
        "preview_us": float(preview_us),
        "actions_hex": actions.hex(),
        "actions_sha256": _sha256_hex(actions),
        "bucket_action_counts": {
            "ordinary_b1": int(actions.count(0)),
            "root_b2": int(actions.count(1)),
            "full_preview": int(actions.count(2)),
        },
        "evaluated_histories": len(eval_histories),
        "action_counts": {
            "ordinary_b1": ordinary_b1,
            "root_b2": root_b2,
            "full_preview": full_preview,
        },
    }


def evaluate_turnkey_lazy_tree2_policy(
    companion_path: Path | str,
    *,
    allowed_root: Path | str,
    temperature_mode: str = "T0.8",
    root_us: float = 0.35,
    preview_us: float = 0.85,
    histories: Sequence[Sequence[int]] | None = None,
) -> dict[str, Any]:
    """Evaluate embedded Lazy TREE2 policy over bounded token histories with zero ``mmap``."""
    tensors, meta, _digest, _size = read_safetensors_no_mmap(
        companion_path,
        allowed_root=allowed_root,
        load_payload=True,
    )
    return _evaluate_lazy_tree2_policy_from_loaded(
        tensors,
        meta,
        temperature_mode=temperature_mode,
        root_us=root_us,
        preview_us=preview_us,
        histories=histories,
    )


def verify_deployable_cplm_companion(
    path: Path | str,
    *,
    allowed_root: Path | str | None = None,
    expected_sha256: str | None = None,
    require_all_receipts: bool = False,
    w2_sidecar_path: Path | str | None = None,
    require_w2_bundle: bool = False,
    evaluate_lazy_policy: bool = False,
) -> dict[str, Any]:
    """Read-only zero-mmap validator verifying a ``deployable`` ``.cplm.safetensors`` companion."""
    tensors, meta, digest, size = read_safetensors_no_mmap(
        path,
        expected_sha256=expected_sha256,
        allowed_root=allowed_root,
        load_payload=True,
    )
    if meta.get(COMPANION_KIND_KEY) != "deployable":
        raise ValueError(
            f"Expected {COMPANION_KIND_KEY}='deployable', got {meta.get(COMPANION_KIND_KEY)!r}"
        )
    for req_key, req_val in (
        ("orrery_cplm_use_induction", "1"),
        ("orrery_cplm_use_uncertainty_gate", "1"),
        ("orrery_cplm_use_novel_lexical_mem", "1"),
        ("orrery_cplm_use_mkn_backoff", "1"),
        ("orrery_cplm_lex_format", "rans_v1"),
        ("orrery_cplm_lex_score_encoding", "mkn_u16_v1"),
    ):
        if meta.get(req_key) != req_val:
            raise ValueError(f"Deployable companion requires {req_key}={req_val!r}, got {meta.get(req_key)!r}")
    if meta.get("orrery_cplm_use_dirichlet_backoff") == "1":
        raise ValueError("Deployable companion cannot enable both Dirichlet and MKN backoff")

    vocab_size = int(meta["orrery_cplm_lex_vocab_size"])
    sep_token_id = int(meta.get("orrery_bos_token_id", "15"))
    if ARCHIVE_TENSOR_NAME not in tensors:
        raise ValueError(f"Deployable companion missing {ARCHIVE_TENSOR_NAME!r}")
    a_dt, a_sh, a_raw = tensors[ARCHIVE_TENSOR_NAME]
    if a_dt != "U8" or len(a_sh) != 1 or a_raw is None:
        raise ValueError(f"{ARCHIVE_TENSOR_NAME!r} must be a 1-D U8 tensor")
    if meta.get("orrery_cplm_lex_rans_blob_sha256") != _sha256_hex(a_raw):
        raise ValueError("OCSR14 blob SHA-256 mismatch")
    tok_hex = meta.get("orrery_cplm_lex_rans_tokenizer_sha256")
    arrays, _info = decode_ocsr14_rans(
        a_raw,
        vocab_size=vocab_size,
        sep_token_id=sep_token_id,
        expected_tokenizer_sha256=bytes.fromhex(tok_hex) if tok_hex else None,
    )
    actual_raw_bytes = sum(int(arr.nbytes) for arr in arrays.values())
    if "orrery_cplm_lex_rans_raw_bytes" in meta and int(meta["orrery_cplm_lex_rans_raw_bytes"]) != actual_raw_bytes:
        raise ValueError("orrery_cplm_lex_rans_raw_bytes mismatch")

    expected_gate_in = cplm_novel_lex_gate_in_features(
        use_dirichlet_backoff=meta.get("orrery_cplm_use_dirichlet_backoff") == "1",
        use_mkn_backoff=meta.get("orrery_cplm_use_mkn_backoff") == "1",
        use_skip_bigram=meta.get("orrery_cplm_use_skip_bigram") == "1",
        use_rich_lex_gate=meta.get("orrery_cplm_use_rich_lex_gate") == "1",
    )
    for tname, (dt, sh, raw) in tensors.items():
        if dt == "F32" and raw is not None:
            if not bool(np.all(np.isfinite(np.frombuffer(raw, dtype="<f4")))):
                raise ValueError(f"Non-finite F32 tensor payload in {tname!r}")
    if "cplm_head.novel_lex_gate_proj.weight" not in tensors:
        raise ValueError("Deployable companion missing required tensor 'cplm_head.novel_lex_gate_proj.weight'")
    if "cplm_head.novel_lex_gate_proj.bias" not in tensors:
        raise ValueError("Deployable companion missing required tensor 'cplm_head.novel_lex_gate_proj.bias'")
    w_dt, w_sh, _ = tensors["cplm_head.novel_lex_gate_proj.weight"]
    b_dt, b_sh, _ = tensors["cplm_head.novel_lex_gate_proj.bias"]
    if w_dt != "F32" or w_sh != (1, expected_gate_in) or b_dt != "F32" or b_sh != (1,):
        raise ValueError(f"Invalid novel_lex_gate_proj shape/dtype: weight={w_dt}{w_sh}, bias={b_dt}{b_sh}")
    if meta.get("orrery_cplm_use_subword_morphology") == "1":
        if "cplm_head.morph_gate_proj.weight" not in tensors:
            raise ValueError("Deployable companion with subword morphology missing cplm_head.morph_gate_proj.weight")
        mw_dt, mw_sh, _ = tensors["cplm_head.morph_gate_proj.weight"]
        if mw_dt != "F32" or mw_sh != (1, 14):
            raise ValueError(f"Invalid morph_gate_proj.weight shape/dtype: {mw_dt}{mw_sh}; expected F32 (1, 14)")
        if "cplm_head.morph_gate_proj.bias" not in tensors:
            raise ValueError("Deployable companion with subword morphology missing cplm_head.morph_gate_proj.bias")
        mb_dt, mb_sh, _ = tensors["cplm_head.morph_gate_proj.bias"]
        if mb_dt != "F32" or mb_sh != (1,):
            raise ValueError(f"Invalid morph_gate_proj.bias shape/dtype: {mb_dt}{mb_sh}; expected F32 (1,)")

    env = _strict_json_loads(meta[ACTIVATION_META_KEY]) if ACTIVATION_META_KEY in meta else {}
    if not isinstance(env, Mapping):
        raise ValueError(f"{ACTIVATION_META_KEY} must be a JSON object")
    rg6_gate = load_contextual_richgate_6f_from_receipt(env)
    receipt_schemas: list[str] = []
    if isinstance(env.get("contextual_richgate_10f_noc3"), dict):
        rg10 = validate_richgate_10f_noc3_receipt(env["contextual_richgate_10f_noc3"])
        rg10_f32 = struct.pack(
            "<28f",
            *(_f32_exact(v) for v in (*rg10["weights"], *rg10["feature_mean"], *rg10["feature_std"])),
        )
        if "orrery_cplm_richgate_10f_f32_sha256" in meta and meta["orrery_cplm_richgate_10f_f32_sha256"] != _sha256_hex(rg10_f32):
            raise ValueError("richgate 10f inner payload SHA-256 mismatch")
        receipt_schemas.append(CONTEXTUAL_RICHGATE_10F_NOC3_SCHEMA)
    if DECL_META_KEY in meta:
        decl_doc = validate_richgate_12f_decl_receipt(_strict_json_loads(meta[DECL_META_KEY]))
        decl_raw = base64.b64decode(decl_doc["payload_b64"], validate=True)
        if len(decl_raw) != 160:
            raise ValueError("richgate 12f decl payload must be 160 bytes")
        if "orrery_cplm_richgate_10f_f32_sha256" in meta and _sha256_hex(decl_raw[:112]) != meta["orrery_cplm_richgate_10f_f32_sha256"]:
            raise ValueError("richgate 12f decl base 112 B disagrees with richgate 10f f32 SHA-256")
        receipt_schemas.append(CONTEXTUAL_RICHGATE_12F_DECL_SCHEMA)
    if DRAFT_META_KEY in meta:
        validate_tree2_draft_gate_receipt(_strict_json_loads(meta[DRAFT_META_KEY]))
        receipt_schemas.append(TREE2_DRAFT_GATE_SCHEMA)
    if BUDGET_META_KEY in meta:
        validate_tree2_budget_controller_receipt(_strict_json_loads(meta[BUDGET_META_KEY]))
        receipt_schemas.append(TREE2_BUDGET_SCHEMA)
    if LAZY_PREGATE_META_KEY in meta:
        validate_tree2_lazy_pregate_receipt(_strict_json_loads(meta[LAZY_PREGATE_META_KEY]))
        receipt_schemas.append(CPLM_TREE2_LAZY_PREGATE_SCHEMA)

    if require_all_receipts:
        required_schemas = {
            CONTEXTUAL_RICHGATE_10F_NOC3_SCHEMA,
            CONTEXTUAL_RICHGATE_12F_DECL_SCHEMA,
            TREE2_DRAFT_GATE_SCHEMA,
            TREE2_BUDGET_SCHEMA,
            CPLM_TREE2_LAZY_PREGATE_SCHEMA,
        }
        missing = sorted(required_schemas - set(receipt_schemas))
        if missing:
            raise ValueError(f"Deployable companion missing required receipt schema(s): {missing}")

    w2_doc = _verify_w2_repack_bundle_metadata(meta)
    w2_sidecar_verified = False
    w2_sidecar_receipt_verified = False
    w2_sidecar_receipt_sha256: str | None = None
    if require_w2_bundle and w2_doc is None:
        raise ValueError(
            "W2 bundle verification failed: companion missing orrery_w2_repack_receipt / orrery_w2_repack_sha256 metadata"
        )
    if w2_sidecar_path is not None and w2_doc is None:
        raise ValueError("w2_sidecar_path provided but companion lacks orrery_w2_repack_receipt metadata")
    if w2_doc is not None:
        from orrery import w2_repack

        expected_groups = w2_doc["blocks"] * 4 if w2_doc["format"] == "pq2_0" else w2_doc["blocks"]
        if w2_doc["had32_groups"] != expected_groups:
            raise ValueError(
                f"W2 repack had32_groups mismatch for {w2_doc['format']}: got {w2_doc['had32_groups']}, expected {expected_groups}"
            )
        candidate_sidecar: Path | str | None = w2_sidecar_path
        if candidate_sidecar is None and allowed_root is not None:
            root_real, root_pfx, root_nc, root_pfx_nc = _resolve_root_dir(allowed_root, label="allowed_root")
            comp_dir = os.path.dirname(os.path.realpath(str(path)))
            co_cand = os.path.join(comp_dir, w2_doc["sidecar_basename"])
            co_abs_nc = os.path.normcase(os.path.abspath(co_cand))
            if co_abs_nc.startswith(root_pfx_nc):
                co_cased = _reanchor_under_root(
                    co_cand, root_real, root_pfx, root_nc, root_pfx_nc, label="W2 repack sidecar", allow_root=False
                )
                _assert_no_symlink_or_reparse_chain(Path(co_cased), label="W2 repack sidecar", allowed_root=root_real)
                co_real = os.path.realpath(co_cased)
                if co_real.startswith(root_pfx):
                    if os.path.lexists(co_real):
                        candidate_sidecar = co_real
        if require_w2_bundle and candidate_sidecar is None:
            raise ValueError("Required W2 repack sidecar file missing inside allowed_root")
        if candidate_sidecar is not None:
            w2_raw = _read_verified_bytes(
                candidate_sidecar,
                allowed_root=allowed_root,
                cap_bytes=MAX_FILE_BYTES,
                label="W2 repack sidecar",
            )
            if len(w2_raw) != w2_doc["wire_bytes"]:
                raise ValueError(
                    f"W2 repack sidecar byte length mismatch: got {len(w2_raw)}, expected {w2_doc['wire_bytes']}"
                )
            if _sha256_hex(w2_raw) != w2_doc["wire_sha256"]:
                raise ValueError("W2 repack sidecar SHA-256 mismatch")
            if w2_doc["format"] == "pq2_0":
                _ = w2_repack.w2_dequant_pq2(w2_raw)
            else:
                _ = w2_repack.w2_dequant_q4(w2_raw)
            w2_sidecar_verified = True

            eff_root_val = (
                allowed_root
                if allowed_root is not None
                else os.path.dirname(os.path.realpath(os.path.abspath(str(candidate_sidecar))))
            )
            eff_root_real, eff_root_pfx, eff_root_nc, eff_root_pfx_nc = _resolve_root_dir(
                eff_root_val, label="allowed_root"
            )
            sidecar_rec_raw = f"{candidate_sidecar}.receipt.json"
            if "\x00" in sidecar_rec_raw:
                raise ValueError("NUL byte in W2 repack sidecar receipt")
            if ".." in Path(sidecar_rec_raw).parts:
                raise ValueError("Parent traversal '..' not allowed in W2 repack sidecar receipt")
            rec_cased = _reanchor_under_root(
                sidecar_rec_raw,
                eff_root_real,
                eff_root_pfx,
                eff_root_nc,
                eff_root_pfx_nc,
                label="W2 repack sidecar receipt",
                allow_root=False,
            )
            _assert_no_symlink_or_reparse_chain(
                Path(rec_cased), label="W2 repack sidecar receipt", allowed_root=eff_root_real
            )
            rec_real = os.path.realpath(rec_cased)
            if not rec_real.startswith(eff_root_pfx):
                raise ValueError("W2 repack sidecar receipt resolves outside allowed_root")
            if not os.path.lexists(rec_real):
                if require_w2_bundle:
                    raise ValueError("Required W2 repack sidecar receipt JSON missing inside allowed_root")
            else:
                rec_ver = w2_repack.verify_w2_repack_fixture(
                    candidate_sidecar, rec_real, allowed_root=eff_root_real
                )
                expected_mode = "pq2" if w2_doc["format"] == "pq2_0" else "q4"
                if rec_ver["mode"] != expected_mode:
                    raise ValueError(
                        f"W2 repack sidecar receipt mode mismatch: got {rec_ver['mode']!r}, expected {expected_mode!r}"
                    )
                if rec_ver["blocks"] != w2_doc["blocks"]:
                    raise ValueError(
                        f"W2 repack sidecar receipt blocks mismatch: got {rec_ver['blocks']}, expected {w2_doc['blocks']}"
                    )
                if rec_ver["packed_bytes"] != w2_doc["wire_bytes"]:
                    raise ValueError(
                        f"W2 repack sidecar receipt packed_bytes mismatch: got {rec_ver['packed_bytes']}, expected {w2_doc['wire_bytes']}"
                    )
                if rec_ver["packed_sha256"] != w2_doc["wire_sha256"]:
                    raise ValueError("W2 repack sidecar receipt packed_sha256 mismatch")
                if rec_ver["output_bin_name"] != w2_doc["sidecar_basename"]:
                    raise ValueError(
                        f"W2 repack sidecar receipt output_bin_name mismatch: got {rec_ver['output_bin_name']!r}, expected {w2_doc['sidecar_basename']!r}"
                    )
                w2_sidecar_receipt_verified = True
                w2_sidecar_receipt_sha256 = rec_ver["receipt_sha256"]

    w2_bundle_info: dict[str, Any] | None = None
    if w2_doc is not None:
        w2_bundle_info = {
            "w2_bundle_verified": bool(w2_sidecar_verified),
            "w2_sidecar_receipt_verified": bool(w2_sidecar_receipt_verified),
            "w2_sidecar_receipt_sha256": w2_sidecar_receipt_sha256,
            "w2_format": w2_doc["format"],
            "w2_blocks": w2_doc["blocks"],
            "w2_had32_groups": w2_doc["had32_groups"],
            "w2_wire_bytes": w2_doc["wire_bytes"],
            "w2_wire_sha256": w2_doc["wire_sha256"],
            "w2_receipt_sha256": meta[W2_REPACK_SHA_META_KEY],
            "w2_sidecar_basename": w2_doc["sidecar_basename"],
        }

    out_verify: dict[str, Any] = {
        "valid": True,
        "companion_kind": "deployable",
        "companion_sha256": digest,
        "companion_bytes": size,
        "vocab_size": vocab_size,
        "novel_lex_gate_in_features": expected_gate_in,
        "tensor_count": len(tensors),
        "receipt_schemas": receipt_schemas,
        "contextual_richgate_6f_active": rg6_gate is not None,
        "cross_repo_rans_v1_vocab_ok": bool(vocab_size == 32768 and meta.get("orrery_cplm_use_skip_bigram") == "1"),
        "w2_repack_verified": w2_sidecar_verified,
        "w2_bundle_verified": bool(w2_sidecar_verified),
    }
    if w2_doc is not None:
        out_verify["w2_repack_receipt"] = w2_doc
        out_verify["w2_bundle"] = w2_bundle_info
    if evaluate_lazy_policy:
        out_verify["lazy_tree2_policy_eval"] = _evaluate_lazy_tree2_policy_from_loaded(tensors, meta)
    return out_verify


W2_CPLM_GOLDEN_BUNDLE_SCHEMA = "orrery_w2_cplm_golden_bundle_v1"


def emit_and_verify_golden_w2_cplm_bundle(
    output_dir: Path | str,
    *,
    allowed_root: Path | str,
    w2_repack_format: str = "pq2_0",
    blocks: int = 16,
    seed: int = 17,
) -> dict[str, Any]:
    """Emit and strictly verify a deterministic golden cross-linked W2 + CPLM bundle (zero raw paths)."""
    from orrery import w2_repack

    fmt, _mode_short = _normalize_w2_format(w2_repack_format)
    if isinstance(blocks, bool) or type(blocks) is not int or not (1 <= blocks <= 1024):
        raise ValueError(f"blocks must be an integer in [1, 1024], got {blocks!r}")
    if isinstance(seed, bool) or type(seed) is not int:
        raise ValueError(f"seed must be an integer, got {seed!r}")

    raw_out = str(output_dir)
    if "\x00" in raw_out:
        raise ValueError("NUL byte in output_dir")
    if ".." in Path(raw_out).parts:
        raise ValueError("Parent traversal '..' not allowed in output_dir")
    root_real, root_pfx, root_nc, root_pfx_nc = _resolve_root_dir(allowed_root, label="allowed_root")
    out_cased = _reanchor_under_root(
        raw_out, root_real, root_pfx, root_nc, root_pfx_nc, label="output_dir", allow_root=True
    )
    _assert_no_symlink_or_reparse_chain(Path(out_cased), label="output_dir", allowed_root=root_real)
    out_real = os.path.realpath(out_cased)
    if out_real != root_real:
        if not out_real.startswith(root_pfx):
            raise ValueError("output_dir resolves outside allowed_root")
        os.makedirs(out_real, exist_ok=True)
        st_dir = os.lstat(out_real)
        if stat.S_ISLNK(st_dir.st_mode) or (int(getattr(st_dir, "st_file_attributes", 0) or 0) & _REPARSE_FLAG):
            raise ValueError("Refusing symlink/reparse output_dir")
        if not stat.S_ISDIR(st_dir.st_mode):
            raise ValueError("output_dir must be a directory")

    elems_per_block = w2_repack.W2_PQ2_ELEMENTS if fmt == "pq2_0" else w2_repack.W2_Q4_ELEMENTS
    rng = np.random.default_rng(int(seed))
    calib = rng.normal(0.0, 0.35, size=(blocks, elems_per_block)).astype(np.float32)

    companion_path = Path(out_real) / f"golden_{fmt}.cplm.safetensors"
    sidecar_path = Path(out_real) / f"golden_{fmt}.w2.bin"
    build_golden_deployable_cplm_companion(
        companion_path,
        allowed_root=root_real,
        seed=int(seed),
        dim=64,
        vocab_size=32768,
        sep_token_id=15,
        top_k=16,
        w2_repack_sidecar_path=sidecar_path,
        w2_repack_format=fmt,
        w2_repack_input=calib,
    )
    ver = verify_deployable_cplm_companion(
        companion_path,
        allowed_root=root_real,
        w2_sidecar_path=sidecar_path,
        require_all_receipts=True,
        require_w2_bundle=True,
    )
    w2_b = ver["w2_bundle"]
    return {
        "schema": W2_CPLM_GOLDEN_BUNDLE_SCHEMA,
        "verified": True,
        "seed": int(seed),
        "companion_basename": companion_path.name,
        "companion_bytes": ver["companion_bytes"],
        "companion_sha256": ver["companion_sha256"],
        "w2_sidecar_basename": w2_b["w2_sidecar_basename"],
        "w2_sidecar_receipt_basename": f"{sidecar_path.name}.receipt.json",
        "w2_sidecar_receipt_verified": w2_b["w2_sidecar_receipt_verified"],
        "w2_sidecar_receipt_sha256": w2_b["w2_sidecar_receipt_sha256"],
        "w2_format": w2_b["w2_format"],
        "w2_blocks": w2_b["w2_blocks"],
        "w2_had32_groups": w2_b["w2_had32_groups"],
        "w2_wire_bytes": w2_b["w2_wire_bytes"],
        "w2_wire_sha256": w2_b["w2_wire_sha256"],
        "w2_receipt_sha256": w2_b["w2_receipt_sha256"],
        "receipt_schemas": ver["receipt_schemas"],
        "vocab_size": ver["vocab_size"],
        "cross_repo_rans_v1_vocab_ok": ver["cross_repo_rans_v1_vocab_ok"],
    }


def inspect_checkpoint_rotation_dir(
    run_dir: Path | str,
    *,
    allowed_root: Path | str | None = None,
    keep_last: int = 2,
) -> dict[str, Any]:
    """Read-only confined inspection of rolling checkpoint states via ``CheckpointRotator.rotation_summary``.

    Expects the standard ``CheckpointRotator`` layout ``<root>/runs/<run_id>`` so that
    ``rotator.run_dir`` resolves strictly to ``run_dir`` and ``rotator._suffix`` matches
    ``.pt`` rolling state files (never creates directories, never opens ``.pt`` files, zero ``mmap``).
    """
    if allowed_root is None:
        raise ValueError("allowed_root is required")
    if type(keep_last) is not int or not (1 <= keep_last <= 1024):
        raise ValueError("keep_last must be an integer in [1, 1024]")
    p = Path(run_dir)
    raw_str = str(p)
    if "\x00" in raw_str:
        raise ValueError("NUL byte in checkpoint run_dir")
    if ".." in p.parts:
        raise ValueError("Parent traversal '..' not allowed in checkpoint run_dir")
    root_real, root_pfx, root_nc, root_pfx_nc = resolve_root_dir(allowed_root, label="allowed_root")
    reanchored_abs = reanchor_under_root(
        p,
        root_real,
        root_pfx,
        root_nc,
        root_pfx_nc,
        label="checkpoint run_dir",
        allow_root=False,
    )
    if not reanchored_abs.startswith(root_pfx):
        raise ValueError("checkpoint run_dir escapes allowed_root")
    assert_no_symlink_or_reparse_chain(
        Path(reanchored_abs), label="checkpoint run_dir", allowed_root=root_real
    )
    resolved = os.path.realpath(reanchored_abs)
    if not resolved.startswith(root_pfx):
        raise ValueError("checkpoint run_dir resolves outside allowed_root")
    if not os.path.normcase(resolved).startswith(root_pfx_nc):
        raise ValueError("checkpoint run_dir resolves outside allowed_root")
    if not os.path.isdir(resolved):
        raise ValueError("checkpoint run_dir must be an existing directory")

    from orrery.checkpointing import CheckpointRotator, RUNS_DIRNAME

    resolved_path = Path(resolved)
    if resolved_path.parent == resolved_path or resolved_path.parent.name != RUNS_DIRNAME:
        raise ValueError(
            f"checkpoint run_dir must follow <root>/{RUNS_DIRNAME}/<run_id> layout"
        )
    rot_root = os.path.normpath(str(resolved_path.parent.parent))
    rot_root_nc = os.path.normcase(rot_root)
    if rot_root != root_real and not rot_root.startswith(root_pfx):
        raise ValueError("checkpoint run_dir parent root escapes allowed_root")
    if rot_root_nc != root_nc and not rot_root_nc.startswith(root_pfx_nc):
        raise ValueError("checkpoint run_dir parent root escapes allowed_root")
    with os.scandir(resolved) as it:
        for entry in it:
            if entry.is_symlink():
                raise ValueError("checkpoint run_dir contains a symlink entry")
            st_entry = entry.stat(follow_symlinks=False)
            if int(getattr(st_entry, "st_file_attributes", 0) or 0) & REPARSE_FLAG:
                raise ValueError("checkpoint run_dir contains a reparse point entry")
    rotator = CheckpointRotator(
        resolved_path.parent.parent / "training_state.pt",
        run_id=resolved_path.name,
        keep_last=keep_last,
    )
    rot_dir_real = os.path.realpath(str(rotator.run_dir))
    if not rot_dir_real.startswith(root_pfx):
        raise ValueError("checkpoint run_dir resolves outside allowed_root")
    if not os.path.normcase(rot_dir_real).startswith(root_pfx_nc):
        raise ValueError("checkpoint run_dir resolves outside allowed_root")
    return {
        "schema": "orrery_checkpoint_rotation_inspection_v1",
        **rotator.rotation_summary(),
    }


def inspect_runtime_execution_protocol(
    *,
    probe_live_backend: bool = False,
    adapter: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Read-only summary of backend capabilities, isolation counters, and tool protocol.

    With ``probe_live_backend=False`` (default), inspection is strictly passive and zero-spawn
    even when ``ORRERY_EXEC_ISOLATION`` is set; pass ``probe_live_backend=True`` to query the
    live isolation backend (or supply an explicit ``adapter`` callable).
    """
    from orrery.exec_isolation import isolation_counters, seccomp_policy_summary
    from orrery.execution_guard import inspect_selected_backend_capabilities
    from orrery.tool_protocol import tool_protocol_summary

    if adapter is not None:
        exec_backend = inspect_selected_backend_capabilities(adapter=adapter)
    elif probe_live_backend:
        exec_backend = inspect_selected_backend_capabilities()
    else:
        raw_iso = os.environ.get("ORRERY_EXEC_ISOLATION")
        if raw_iso is None:
            exec_backend = inspect_selected_backend_capabilities()
        else:
            iso_name = raw_iso.strip()
            if not iso_name or iso_name not in ("windows-sandbox", "wsl", "auto"):
                raise ExecutionRefused(
                    "ORRERY_EXEC_ISOLATION names an unsupported isolation backend"
                )
            exec_backend = {
                "configured": True,
                "backend": iso_name,
                "probed": False,
                "capabilities": {"languages": {}, "shells": {}},
            }

    return {
        "schema": "orrery_runtime_execution_protocol_v1",
        "execution_backend": exec_backend,
        "isolation_counters": isolation_counters(),
        "seccomp_policy": seccomp_policy_summary(),
        "tool_protocol": tool_protocol_summary(),
    }


def main(argv: Sequence[str] | None = None) -> int:
    import sys as _sys

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    grp = parser.add_mutually_exclusive_group(required=True)
    grp.add_argument("--config", type=Path, help="Turnkey JSON config path")
    grp.add_argument("--emit-golden-deployable", type=Path, help="Emit a deterministic golden deployable .cplm.safetensors")
    grp.add_argument("--verify-companion", type=Path, help="Verify a deployable .cplm.safetensors companion (zero mmap)")
    grp.add_argument("--verify-w2-bundle", type=Path, help="Strictly verify a cross-linked W2+CPLM bundle (zero mmap)")
    grp.add_argument("--emit-golden-w2-bundle", type=Path, help="Emit and verify a deterministic golden W2+CPLM bundle")
    grp.add_argument(
        "--evaluate-lazy-tree2-policy",
        type=Path,
        help="Evaluate embedded Lazy TREE2 policy from a deployable companion (zero mmap)",
    )
    grp.add_argument(
        "--fit-lazy-tree2-json",
        type=Path,
        help="Fit Lazy TREE2 survival tables from a confined JSON calibration file (zero mmap)",
    )
    grp.add_argument(
        "--score-richgate-10f-json",
        type=Path,
        help="Score a single context with richgate 10f_noc3 from a confined JSON file (zero mmap)",
    )
    grp.add_argument(
        "--inspect-checkpoint-rotation",
        type=Path,
        help="Read-only inspection of rolling checkpoint states in a confined <root>/runs/<run_id> dir (zero .pt opens, zero mmap)",
    )
    grp.add_argument(
        "--inspect-runtime-protocol",
        action="store_true",
        help="Print read-only execution backend capabilities, isolation counters, and tool protocol summary",
    )
    parser.add_argument("--result", type=Path, default=None, help="Optional JSON result output path")
    parser.add_argument("--allowed-root", type=Path, default=None, help="Root confinement directory")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--vocab-size", type=int, default=32768)
    parser.add_argument("--sep-token-id", type=int, default=15)
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("--expected-sha256", type=str, default=None)
    parser.add_argument("--require-all-receipts", action="store_true")
    parser.add_argument("--emit-w2-repack-sidecar", type=Path, default=None, help="Optional output path for confined W2 Had32 .w2.bin sidecar")
    parser.add_argument("--w2-format", choices=("pq2_0", "q4_0"), default=None, help="W2 repack wire format (default: pq2_0, or config w2_repack_format)")
    parser.add_argument("--w2-blocks", type=int, default=16, help="Block count for --emit-golden-w2-bundle (default: 16)")
    parser.add_argument("--w2-input-npy", type=Path, default=None, help="Optional confined float32/float64 .npy calibration weights for W2 repack")
    parser.add_argument("--w2-sidecar", type=Path, default=None, help="Optional W2 sidecar path to verify against companion receipt")
    parser.add_argument("--lazy-temperature-mode", type=str, default="T0.8", help="Temperature mode for --evaluate-lazy-tree2-policy (default: T0.8)")
    parser.add_argument("--lazy-root-us", type=float, default=0.35, help="Root cost (us) for --evaluate-lazy-tree2-policy (default: 0.35)")
    parser.add_argument("--lazy-preview-us", type=float, default=0.85, help="Preview cost (us) for --evaluate-lazy-tree2-policy (default: 0.85)")
    parser.add_argument(
        "--probe-live-backend",
        action="store_true",
        help="Query the live isolation backend with --inspect-runtime-protocol (default: passive zero-spawn)",
    )
    args = parser.parse_args(argv)
    raw_target = str(
        args.emit_golden_deployable
        or args.emit_golden_w2_bundle
        or args.verify_w2_bundle
        or args.verify_companion
        or args.evaluate_lazy_tree2_policy
        or args.fit_lazy_tree2_json
        or args.score_richgate_10f_json
        or args.inspect_checkpoint_rotation
        or ("inspect_runtime_protocol" if args.inspect_runtime_protocol else None)
        or args.config
        or "cplm_turnkey"
    )
    target_label = _sanitize_cli_error(raw_target.replace("\\", "/").rsplit("/", 1)[-1]) or "cplm_turnkey"
    try:
        if args.emit_golden_deployable is not None:
            if args.allowed_root is None:
                parser.error("--allowed-root is required with --emit-golden-deployable")
            result = build_golden_deployable_cplm_companion(
                args.emit_golden_deployable,
                allowed_root=args.allowed_root,
                seed=args.seed,
                dim=args.dim,
                vocab_size=args.vocab_size,
                sep_token_id=args.sep_token_id,
                top_k=args.top_k,
                w2_repack_sidecar_path=args.emit_w2_repack_sidecar,
                w2_repack_format=args.w2_format or "pq2_0",
                w2_repack_input=args.w2_input_npy,
            )
            printed_result = dict(result)
            if "output_path" in printed_result:
                printed_result["output_path"] = os.path.basename(str(printed_result["output_path"]))
        elif args.emit_golden_w2_bundle is not None:
            if args.allowed_root is None:
                parser.error("--allowed-root is required with --emit-golden-w2-bundle")
            result = emit_and_verify_golden_w2_cplm_bundle(
                args.emit_golden_w2_bundle,
                allowed_root=args.allowed_root,
                w2_repack_format=args.w2_format or "pq2_0",
                blocks=args.w2_blocks,
                seed=args.seed,
            )
            printed_result = result
        elif args.verify_w2_bundle is not None:
            if args.allowed_root is None:
                parser.error("--allowed-root is required with --verify-w2-bundle")
            result = verify_deployable_cplm_companion(
                args.verify_w2_bundle,
                allowed_root=args.allowed_root,
                expected_sha256=args.expected_sha256,
                require_all_receipts=bool(args.require_all_receipts),
                w2_sidecar_path=args.w2_sidecar,
                require_w2_bundle=True,
            )
            printed_result = result
        elif args.verify_companion is not None:
            if args.allowed_root is None:
                parser.error("--allowed-root is required with --verify-companion")
            result = verify_deployable_cplm_companion(
                args.verify_companion,
                allowed_root=args.allowed_root,
                expected_sha256=args.expected_sha256,
                require_all_receipts=bool(args.require_all_receipts),
                w2_sidecar_path=args.w2_sidecar,
            )
            printed_result = result
        elif args.evaluate_lazy_tree2_policy is not None:
            if args.allowed_root is None:
                parser.error("--allowed-root is required with --evaluate-lazy-tree2-policy")
            result = evaluate_turnkey_lazy_tree2_policy(
                args.evaluate_lazy_tree2_policy,
                allowed_root=args.allowed_root,
                temperature_mode=args.lazy_temperature_mode,
                root_us=args.lazy_root_us,
                preview_us=args.lazy_preview_us,
            )
            printed_result = result
        elif args.fit_lazy_tree2_json is not None:
            if args.allowed_root is None:
                parser.error("--allowed-root is required with --fit-lazy-tree2-json")
            result = fit_lazy_tree2_from_json_file(
                args.fit_lazy_tree2_json,
                allowed_root=args.allowed_root,
            )
            printed_result = result
        elif args.score_richgate_10f_json is not None:
            if args.allowed_root is None:
                parser.error("--allowed-root is required with --score-richgate-10f-json")
            result = score_richgate_10f_noc3_from_json_file(
                args.score_richgate_10f_json,
                allowed_root=args.allowed_root,
            )
            printed_result = result
        elif args.inspect_checkpoint_rotation is not None:
            if args.allowed_root is None:
                parser.error("--allowed-root is required with --inspect-checkpoint-rotation")
            result = inspect_checkpoint_rotation_dir(
                args.inspect_checkpoint_rotation,
                allowed_root=args.allowed_root,
            )
            printed_result = result
        elif args.inspect_runtime_protocol:
            result = inspect_runtime_execution_protocol(
                probe_live_backend=bool(args.probe_live_backend)
            )
            printed_result = result
        else:
            result = build_turnkey_from_config(
                args.config,
                allowed_root=args.allowed_root,
                w2_repack_sidecar_path=args.emit_w2_repack_sidecar,
                w2_repack_format=args.w2_format,
                w2_repack_input=args.w2_input_npy,
            )
            printed_result = dict(result)
            if "output_path" in printed_result:
                printed_result["output_path"] = os.path.basename(str(printed_result["output_path"]))
        encoded = _canonical_bytes(printed_result) + b"\n"
        if args.result is not None:
            res_root = args.allowed_root if args.allowed_root is not None else os.path.dirname(os.path.realpath(str(args.result)))
            _atomic_write_confined(args.result, [encoded], allowed_root=res_root, label="turnkey result JSON")
    except OSError as exc:
        msg = _sanitize_cli_error(exc.strerror or type(exc).__name__)
        print(f"error ({target_label}): {msg}", file=_sys.stderr)
        return 2
    except (ValueError, OverflowError, RecursionError, ExecutionRefused) as exc:
        print(f"error ({target_label}): {_sanitize_cli_error(str(exc))}", file=_sys.stderr)
        return 2
    print(encoded.decode("utf-8"), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
