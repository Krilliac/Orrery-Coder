"""Streaming zero-mmap, zero-optimizer PyTorch ``.pt`` -> mixed Q4_0/Q8_0 CPU GGUF exporter."""
from __future__ import annotations

import argparse
import builtins
import collections
import io
import json
import os
import pathlib
import pickle
import re
import secrets
import stat
import struct
import sys
import tempfile
import threading
import tomllib
import zipfile
from collections.abc import KeysView
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from transformers import PreTrainedTokenizerFast

from orrery.configuration_orrery import OrreryConfig
from orrery.data_pipeline import compute_tokenizer_sha256
from orrery.export_gguf import (
    GGML_TYPE_F32,
    GGML_TYPE_Q4_0,
    GGML_TYPE_Q8_0,
    LLAMA_FTYPE_MOSTLY_Q4_0,
    export_orrery_to_gguf,
    gguf_tensor_names,
    read_gguf_header,
)
from orrery.path_confinement import (
    REPARSE_FLAG,
    assert_no_symlink_or_reparse_chain,
    reanchor_under_root,
    resolve_root_dir,
)
from orrery.posttrain_code import configure_chat_tokenizer, prompt_token_ids

_STREAM_CHUNK_BYTES = 1 << 20
_COPY_CHUNK_BYTES = 4 * 1024 * 1024
_MAX_DATA_PKL_BYTES = 64 * 1024 * 1024
_MAX_CONFIG_BYTES = 1 << 20
_MAX_CHECKPOINT_SCAN_DIRS = 256
_MAX_CHECKPOINT_SCAN_ENTRIES = 4096
_MAX_METADATA_STR_CHARS = 256
_MAX_HASH_STR_CHARS = 128
_CHECKPOINT_FILENAME_RE = re.compile(r"\Astate\.step(\d+)\.pt\Z")
_SONDER_ALIAS_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")
_FORBIDDEN_ALIAS_SUFFIXES = (".gguf", ".json", ".toml")
_WINDOWS_RESERVED_DEVICE_NAMES = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)

_NO_MMAP_LOCK = threading.Lock()
_NO_MMAP_HOOK_INSTALLED = False
_NO_MMAP_PROCESS_WIDE = False
_NO_MMAP_TLS = threading.local()


def _no_mmap_audit_hook(event: str, _args: tuple[Any, ...]) -> None:
    if event == "mmap.__new__":
        if _NO_MMAP_PROCESS_WIDE or getattr(_NO_MMAP_TLS, "depth", 0) > 0:
            raise RuntimeError("FORBIDDEN: mmap.__new__ attempted during zero-mmap export")


def _ensure_no_mmap_audit_hook() -> None:
    global _NO_MMAP_HOOK_INSTALLED
    if _NO_MMAP_HOOK_INSTALLED:
        return
    with _NO_MMAP_LOCK:
        if not _NO_MMAP_HOOK_INSTALLED:
            sys.addaudithook(_no_mmap_audit_hook)
            _NO_MMAP_HOOK_INSTALLED = True


def install_process_no_mmap_hook() -> None:
    """Install the single audit hook and enforce zero ``mmap.__new__`` process-wide."""
    global _NO_MMAP_PROCESS_WIDE
    _ensure_no_mmap_audit_hook()
    _NO_MMAP_PROCESS_WIDE = True


class ScopedNoMmapGuard:
    """Thread-scoped context manager forbidding ``mmap.__new__`` without poisoning unrelated tests."""

    def __enter__(self) -> ScopedNoMmapGuard:
        _ensure_no_mmap_audit_hook()
        _NO_MMAP_TLS.depth = int(getattr(_NO_MMAP_TLS, "depth", 0)) + 1
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        depth = int(getattr(_NO_MMAP_TLS, "depth", 0))
        _NO_MMAP_TLS.depth = max(0, depth - 1)


@dataclass(frozen=True)
class _LazyStorageRef:
    storage_key: str
    dtype: torch.dtype
    elem_count: int
    location: str


@dataclass(frozen=True)
class _LazyTensorRef:
    storage: _LazyStorageRef
    storage_offset: int
    shape: tuple[int, ...]
    stride: tuple[int, ...]


def _validate_nonneg_int(val: Any, *, label: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ValueError(f"Invalid {label}: expected non-negative int, got {val!r}")
    return val


def _validate_bounded_int(val: Any, *, label: str, min_val: int, max_val: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or not (min_val <= val <= max_val):
        raise ValueError(f"Invalid {label}: expected int in [{min_val}, {max_val}], got {val!r}")
    return val


def _validate_pos_int(val: Any, *, label: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ValueError(f"Invalid {label}: expected positive int, got {val!r}")
    return val


_PROTECTED_INFER_FLAGS = (
    "--backend=",
    "--device=",
    "--gpu-layers=",
    "--no-mmap=",
    "--host=",
    "--port=",
    "--model=",
    "--context-length=",
    "--model-dir=",
)


def _reject_json_constant(const_name: str) -> Any:
    del const_name
    raise ValueError("Non-finite JSON constant in bundle manifest")


def _require_single_arg_value(args_list: list[str], flag: str) -> str:
    indices = [i for i, arg in enumerate(args_list) if arg == flag]
    if len(indices) != 1:
        raise ValueError(f"Invalid sonder_infer_args: expected {flag} exactly once, found {len(indices)}")
    idx = indices[0]
    if idx + 1 >= len(args_list):
        raise ValueError(f"Invalid sonder_infer_args: missing value after {flag}")
    return args_list[idx + 1]


def _validate_sonder_model_alias(alias: str) -> str:
    if not isinstance(alias, str) or not alias or "\x00" in alias:
        raise ValueError("Invalid sonder model alias")
    if "/" in alias or "\\" in alias or ".." in alias or alias.startswith(".") or alias.endswith("."):
        raise ValueError("Invalid sonder model alias")
    if not _SONDER_ALIAS_RE.fullmatch(alias):
        raise ValueError("Invalid sonder model alias")
    if alias.split(".", 1)[0].upper() in _WINDOWS_RESERVED_DEVICE_NAMES:
        raise ValueError("Invalid sonder model alias (reserved device name)")
    if alias.lower().endswith(_FORBIDDEN_ALIAS_SUFFIXES):
        raise ValueError("Invalid sonder model alias suffix")
    return alias


def _validate_storage_key(raw_key: Any) -> str:
    if not isinstance(raw_key, str) or not raw_key or "\x00" in raw_key:
        raise ValueError(f"Invalid storage key in checkpoint metadata: {raw_key!r}")
    if "/" in raw_key or "\\" in raw_key or ".." in Path(raw_key).parts or raw_key in (".", ".."):
        raise ValueError(f"Unsafe storage key in checkpoint metadata: {raw_key!r}")
    return raw_key


def _expected_contiguous_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    if not shape:
        return ()
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]
    return tuple(strides)


def _rebuild_lazy_tensor_v2(
    storage: Any,
    storage_offset: int,
    size: Any,
    stride: Any,
    _requires_grad: bool = False,
    _backward_hooks: Any = None,
    _metadata: Any = None,
) -> _LazyTensorRef:
    if not isinstance(storage, _LazyStorageRef):
        raise pickle.UnpicklingError(f"Unexpected storage object in tensor rebuild: {type(storage).__name__}")
    off = _validate_nonneg_int(storage_offset, label="storage_offset")
    dims = tuple(_validate_nonneg_int(d, label="tensor dimension") for d in size)
    if any(isinstance(s, bool) or not isinstance(s, int) for s in stride):
        raise ValueError(f"Invalid tensor stride entries: {stride!r}")
    strides = tuple(int(s) for s in stride)
    if len(strides) != len(dims):
        raise ValueError(f"Tensor shape {dims} and stride {strides} rank mismatch")
    return _LazyTensorRef(storage=storage, storage_offset=off, shape=dims, stride=strides)


def _rebuild_lazy_tensor(
    storage: Any,
    storage_offset: int,
    size: Any,
    stride: Any,
) -> _LazyTensorRef:
    return _rebuild_lazy_tensor_v2(storage, storage_offset, size, stride)


class _InertStorageSentinel:
    """Non-instantiable sentinel blocking pickle REDUCE calls on ``torch.*Storage``."""

    __slots__ = ()

    def __new__(cls, *_args: Any, **_kwargs: Any) -> Any:
        raise pickle.UnpicklingError(f"Direct instantiation of storage global {cls.__name__} is disallowed")


def _make_storage_sentinel(name: str) -> type:
    return type(name, (_InertStorageSentinel,), {"__slots__": ()})


_SENTINEL_FLOAT_STORAGE = _make_storage_sentinel("FloatStorage")
_SENTINEL_BFLOAT16_STORAGE = _make_storage_sentinel("BFloat16Storage")
_SENTINEL_HALF_STORAGE = _make_storage_sentinel("HalfStorage")
_SENTINEL_LONG_STORAGE = _make_storage_sentinel("LongStorage")
_SENTINEL_INT_STORAGE = _make_storage_sentinel("IntStorage")
_SENTINEL_SHORT_STORAGE = _make_storage_sentinel("ShortStorage")
_SENTINEL_CHAR_STORAGE = _make_storage_sentinel("CharStorage")
_SENTINEL_BYTE_STORAGE = _make_storage_sentinel("ByteStorage")
_SENTINEL_BOOL_STORAGE = _make_storage_sentinel("BoolStorage")

_STORAGE_DTYPE_MAP: dict[Any, torch.dtype] = {
    _SENTINEL_FLOAT_STORAGE: torch.float32,
    _SENTINEL_BFLOAT16_STORAGE: torch.bfloat16,
    _SENTINEL_HALF_STORAGE: torch.float16,
    _SENTINEL_LONG_STORAGE: torch.int64,
    _SENTINEL_INT_STORAGE: torch.int32,
    _SENTINEL_SHORT_STORAGE: torch.int16,
    _SENTINEL_CHAR_STORAGE: torch.int8,
    _SENTINEL_BYTE_STORAGE: torch.uint8,
    _SENTINEL_BOOL_STORAGE: torch.bool,
}

_ALLOWED_PICKLE_GLOBALS: dict[tuple[str, str], Any] = {
    ("torch._utils", "_rebuild_tensor_v2"): _rebuild_lazy_tensor_v2,
    ("torch._utils", "_rebuild_tensor"): _rebuild_lazy_tensor,
    ("torch", "FloatStorage"): _SENTINEL_FLOAT_STORAGE,
    ("torch", "BFloat16Storage"): _SENTINEL_BFLOAT16_STORAGE,
    ("torch", "HalfStorage"): _SENTINEL_HALF_STORAGE,
    ("torch", "LongStorage"): _SENTINEL_LONG_STORAGE,
    ("torch", "IntStorage"): _SENTINEL_INT_STORAGE,
    ("torch", "ShortStorage"): _SENTINEL_SHORT_STORAGE,
    ("torch", "CharStorage"): _SENTINEL_CHAR_STORAGE,
    ("torch", "ByteStorage"): _SENTINEL_BYTE_STORAGE,
    ("torch", "BoolStorage"): _SENTINEL_BOOL_STORAGE,
    ("collections", "OrderedDict"): collections.OrderedDict,
    ("builtins", "dict"): builtins.dict,
    ("builtins", "set"): builtins.set,
    ("builtins", "frozenset"): builtins.frozenset,
    ("builtins", "slice"): builtins.slice,
    ("pathlib", "PosixPath"): pathlib.PosixPath,
    ("pathlib", "WindowsPath"): pathlib.WindowsPath,
}


class _RestrictedMetaUnpickler(pickle.Unpickler):
    """Fail-closed unpickler for PyTorch ZIP ``data.pkl`` metadata with strict global allowlist."""

    def find_class(self, module: str, name: str) -> Any:
        key = (module, name)
        if key not in _ALLOWED_PICKLE_GLOBALS:
            raise pickle.UnpicklingError(f"Disallowed global in checkpoint metadata: {module}.{name}")
        return _ALLOWED_PICKLE_GLOBALS[key]

    def persistent_load(self, saved_id: Any) -> _LazyStorageRef:
        if not isinstance(saved_id, tuple) or len(saved_id) < 5 or saved_id[0] != "storage":
            raise pickle.UnpicklingError(f"Disallowed persistent_load payload in checkpoint: {saved_id!r}")
        storage_type, raw_key, location, raw_elem_count = saved_id[1], saved_id[2], saved_id[3], saved_id[4]
        dtype = _STORAGE_DTYPE_MAP.get(storage_type)
        if dtype is None:
            raise pickle.UnpicklingError(f"Disallowed storage type in checkpoint metadata: {storage_type!r}")
        storage_key = _validate_storage_key(raw_key)
        elem_count = _validate_nonneg_int(raw_elem_count, label="elem_count")
        return _LazyStorageRef(
            storage_key=storage_key,
            dtype=dtype,
            elem_count=elem_count,
            location=str(location),
        )


def _strip_orig_mod(key: str) -> str:
    return ".".join(part for part in key.split(".") if part != "_orig_mod")


def _collect_storage_keys(obj: Any, out: set[str]) -> None:
    if isinstance(obj, _LazyTensorRef):
        out.add(obj.storage.storage_key)
    elif isinstance(obj, dict):
        for val in obj.values():
            _collect_storage_keys(val, out)
    elif isinstance(obj, (list, tuple, set, frozenset)):
        for item in obj:
            _collect_storage_keys(item, out)


def _read_zip_exact(zf: zipfile.ZipFile, entry_name: str, byte_offset: int, need_bytes: int) -> bytearray:
    buf = bytearray(need_bytes)
    mv = memoryview(buf)
    with zf.open(entry_name, "r") as stream:
        remaining_skip = byte_offset
        while remaining_skip > 0:
            chunk = stream.read(min(_STREAM_CHUNK_BYTES, remaining_skip))
            if not chunk:
                raise EOFError(f"Unexpected EOF skipping {entry_name!r} at offset {byte_offset}")
            remaining_skip -= len(chunk)
        written = 0
        while written < need_bytes:
            chunk = stream.read(min(_STREAM_CHUNK_BYTES, need_bytes - written))
            if not chunk:
                raise EOFError(f"Unexpected EOF reading {entry_name!r}: got {written}/{need_bytes} bytes")
            mv[written : written + len(chunk)] = chunk
            written += len(chunk)
    return buf


def _validate_metadata_str(raw: Any, *, label: str, max_chars: int) -> str:
    if raw is None:
        return ""
    if not isinstance(raw, str):
        raise ValueError(f"Checkpoint metadata {label!r} must be a string, got {type(raw).__name__}")
    if len(raw) > max_chars:
        raise ValueError(
            f"Checkpoint metadata {label!r} length ({len(raw)}) exceeds cap ({max_chars})"
        )
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw):
        raise ValueError(f"Checkpoint metadata {label!r} contains forbidden control characters")
    return raw


class StreamingPtZipStore:
    """Zero-mmap lazy ZIP reader for ``model_state_dict`` inside a PyTorch ``.pt`` archive."""

    def __init__(
        self,
        pt_path: Path | str,
        *,
        expected_stat: os.stat_result | None = None,
        root_pfx: str | None = None,
    ):
        self.pt_path = Path(pt_path)
        self._fh: Any = None
        self._zf: zipfile.ZipFile | None = None
        self.file_size_bytes: int = 0
        self._refs: dict[str, _LazyTensorRef] = {}
        self._model_storage_keys: set[str] = set()
        self.optimizer_storage_keys: set[str] = set()
        self.opened_storage_keys: set[str] = set()
        self._prefix = ""

        try:
            raw_pt_str = os.fspath(self.pt_path)
            if root_pfx is not None:
                if not isinstance(root_pfx, str) or not root_pfx:
                    raise ValueError("Invalid root_pfx for checkpoint confinement")
                if "\x00" in raw_pt_str or ".." in self.pt_path.parts:
                    raise ValueError(f"Checkpoint path escapes allowed_root: {self.pt_path.name}")
                pt_str = os.path.abspath(raw_pt_str)
                if not pt_str.startswith(root_pfx):
                    raise ValueError(f"Checkpoint path escapes allowed_root: {self.pt_path.name}")
                seps = (os.sep, os.altsep) if os.altsep else (os.sep,)
                if not root_pfx.endswith(seps) and (
                    len(pt_str) <= len(root_pfx) or pt_str[len(root_pfx)] not in seps
                ):
                    raise ValueError(f"Checkpoint path escapes allowed_root: {self.pt_path.name}")
            else:
                pt_str = raw_pt_str
            st_pre = expected_stat if expected_stat is not None else os.lstat(pt_str)
            if _is_symlink_or_reparse_stat(st_pre):
                raise ValueError(f"Refusing symlink/reparse in checkpoint: {self.pt_path.name}")
            if not stat.S_ISREG(st_pre.st_mode):
                raise ValueError(f"Checkpoint path must be a regular file: {self.pt_path.name}")
            flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
            fd = os.open(pt_str, flags)
            try:
                st_fd = os.fstat(fd)
                if not stat.S_ISREG(st_fd.st_mode):
                    raise ValueError(f"Checkpoint file descriptor is not a regular file: {self.pt_path.name}")
                if (st_pre.st_ino == 0) != (st_fd.st_ino == 0):
                    raise ValueError("Checkpoint file changed during open (TOCTOU detected)")
                if st_pre.st_ino != 0 and st_fd.st_ino != 0:
                    if (st_fd.st_dev, st_fd.st_ino) != (st_pre.st_dev, st_pre.st_ino) or (
                        st_fd.st_size != st_pre.st_size
                    ):
                        raise ValueError("Checkpoint file changed during open (TOCTOU detected)")
                elif st_fd.st_size != st_pre.st_size:
                    raise ValueError("Checkpoint file changed during open (TOCTOU detected)")
                self.file_size_bytes = int(st_fd.st_size)
                self._fh = os.fdopen(fd, "rb")
                fd = -1
            finally:
                if fd >= 0:
                    os.close(fd)
            self._zf = zipfile.ZipFile(self._fh, mode="r")
            names = self._zf.namelist()
            pkl_entries = [n for n in names if n == "data.pkl" or n.endswith("/data.pkl")]
            if len(pkl_entries) != 1:
                raise ValueError(f"Expected exactly 1 data.pkl in {self.pt_path.name}, found {len(pkl_entries)}")
            pkl_name = pkl_entries[0]
            if ".." in Path(pkl_name).parts or pkl_name.startswith(("/", "\\")):
                raise ValueError(f"Unsafe data.pkl entry path in archive: {pkl_name!r}")
            self._prefix = pkl_name[: -len("data.pkl")]
            pkl_info = self._zf.getinfo(pkl_name)
            if pkl_info.file_size > _MAX_DATA_PKL_BYTES:
                raise ValueError(f"Checkpoint data.pkl ({pkl_info.file_size} bytes) exceeds cap ({_MAX_DATA_PKL_BYTES})")
            with self._zf.open(pkl_name, "r") as pf:
                pkl_bytes = pf.read(_MAX_DATA_PKL_BYTES + 1)
            if len(pkl_bytes) > _MAX_DATA_PKL_BYTES:
                raise ValueError("Checkpoint data.pkl exceeded size cap while reading")
            payload = _RestrictedMetaUnpickler(io.BytesIO(pkl_bytes)).load()
            if not isinstance(payload, dict):
                raise ValueError(f"Expected dict root in checkpoint metadata, got {type(payload).__name__}")
            raw_sd = payload.get("model_state_dict")
            if not isinstance(raw_sd, dict) or not raw_sd:
                raise ValueError("Checkpoint is missing a non-empty 'model_state_dict'")
            for raw_k, ref in raw_sd.items():
                if not isinstance(raw_k, str) or not isinstance(ref, _LazyTensorRef):
                    raise ValueError(f"Invalid entry in model_state_dict: {raw_k!r}")
                clean_k = _strip_orig_mod(raw_k)
                if clean_k in self._refs:
                    raise ValueError(f"Duplicate key in model_state_dict after _orig_mod stripping: {clean_k!r}")
                self._refs[clean_k] = ref
                self._model_storage_keys.add(ref.storage.storage_key)

            _collect_storage_keys(payload.get("optimizer_state_dict"), self.optimizer_storage_keys)

            self.step = int(payload.get("step", 0) or 0)
            self.tokens_seen = int(payload.get("tokens_seen", 0) or 0)
            self.tokenizer_sha256 = _validate_metadata_str(
                payload.get("tokenizer_sha256"),
                label="tokenizer_sha256",
                max_chars=_MAX_HASH_STR_CHARS,
            )
            self.manifest_sha256 = _validate_metadata_str(
                payload.get("manifest_sha256"),
                label="manifest_sha256",
                max_chars=_MAX_HASH_STR_CHARS,
            )
            extra = payload.get("extra") if isinstance(payload.get("extra"), dict) else {}
            self.extra: dict[str, Any] = extra
            self.run_id = _validate_metadata_str(
                extra.get("run_id"),
                label="run_id",
                max_chars=_MAX_METADATA_STR_CHARS,
            )
            run_cfg = extra.get("run_config") if isinstance(extra.get("run_config"), dict) else {}
            model_cfg = run_cfg.get("model_config")
            self.model_config: dict[str, Any] | None = dict(model_cfg) if isinstance(model_cfg, dict) else None
            doc_start = extra.get("document_start")
            self.document_start: dict[str, Any] | None = dict(doc_start) if isinstance(doc_start, dict) else None
            loader_sd = payload.get("loader_state_dict")
            if isinstance(loader_sd, dict) and loader_sd.get("doc_shuffle"):
                raw_bos = loader_sd.get("bos_id")
                self.shuffled_start_id: int | None = int(raw_bos) if raw_bos is not None else None
            else:
                self.shuffled_start_id = None
        except BaseException:
            self.close()
            raise

    def __enter__(self) -> StreamingPtZipStore:
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()

    def __contains__(self, key: str) -> bool:
        return key in self._refs

    def keys(self) -> KeysView[str]:
        return self._refs.keys()

    def shape(self, key: str) -> tuple[int, ...]:
        return self._refs[key].shape

    def _entry_for_ref(self, ref: _LazyTensorRef) -> tuple[str, zipfile.ZipInfo, int]:
        if self._zf is None:
            raise RuntimeError("StreamingPtZipStore is already closed")
        sk = ref.storage.storage_key
        if sk in self.optimizer_storage_keys and sk not in self._model_storage_keys:
            raise RuntimeError(f"Refusing to open optimizer storage entry: {sk!r}")
        entry_name = f"{self._prefix}data/{sk}"
        info = self._zf.getinfo(entry_name)
        itemsize = torch.empty((), dtype=ref.storage.dtype).element_size()
        expected_bytes = ref.storage.elem_count * itemsize
        if info.file_size < expected_bytes:
            raise ValueError(
                f"Storage entry {entry_name!r} is truncated: {info.file_size} < {expected_bytes} bytes"
            )
        return entry_name, info, itemsize

    def get(self, key: str) -> torch.Tensor:
        ref = self._refs[key]
        expected_strides = _expected_contiguous_strides(ref.shape)
        for dim, st, exp in zip(ref.shape, ref.stride, expected_strides):
            if dim > 1 and st != exp:
                raise ValueError(f"Non-contiguous tensor {key!r}: shape={ref.shape}, stride={ref.stride}")
        numel = 1
        for d in ref.shape:
            numel *= d
        if ref.storage_offset + numel > ref.storage.elem_count:
            raise ValueError(
                f"Tensor {key!r} exceeds storage bounds: "
                f"{ref.storage_offset} + {numel} > {ref.storage.elem_count}"
            )
        if numel == 0:
            return torch.empty(ref.shape, dtype=ref.storage.dtype)
        entry_name, _info, itemsize = self._entry_for_ref(ref)
        self.opened_storage_keys.add(ref.storage.storage_key)
        buf = _read_zip_exact(self._zf, entry_name, ref.storage_offset * itemsize, numel * itemsize)  # type: ignore[arg-type]
        return torch.frombuffer(buf, dtype=ref.storage.dtype, count=numel).reshape(ref.shape)

    def get_row_slice(self, key: str, start: int, end: int) -> torch.Tensor:
        ref = self._refs[key]
        if len(ref.shape) < 2:
            raise ValueError(f"get_row_slice requires >=2D tensor, got {key!r} shape {ref.shape}")
        if isinstance(start, bool) or isinstance(end, bool) or not (0 <= start <= end <= ref.shape[0]):
            raise ValueError(f"Invalid row slice [{start}:{end}] for {key!r} shape {ref.shape}")
        expected_strides = _expected_contiguous_strides(ref.shape)
        for dim, st, exp in zip(ref.shape[1:], ref.stride[1:], expected_strides[1:]):
            if dim > 1 and st != exp:
                raise ValueError(f"Non-contiguous inner dims for {key!r}: shape={ref.shape}, stride={ref.stride}")
        row_count = end - start
        if (ref.shape[0] > 1 or row_count > 1) and ref.stride[0] != expected_strides[0]:
            raise ValueError(f"Non-contiguous row stride for {key!r}: shape={ref.shape}, stride={ref.stride}")
        row_elems = expected_strides[0]
        slice_elems = row_count * row_elems
        elem_offset = ref.storage_offset + start * row_elems
        if elem_offset + slice_elems > ref.storage.elem_count:
            raise ValueError(
                f"Row slice [{start}:{end}] of {key!r} exceeds storage bounds: "
                f"{elem_offset} + {slice_elems} > {ref.storage.elem_count}"
            )
        out_shape = (row_count,) + ref.shape[1:]
        if slice_elems == 0:
            return torch.empty(out_shape, dtype=ref.storage.dtype)
        entry_name, _info, itemsize = self._entry_for_ref(ref)
        self.opened_storage_keys.add(ref.storage.storage_key)
        buf = _read_zip_exact(self._zf, entry_name, elem_offset * itemsize, slice_elems * itemsize)  # type: ignore[arg-type]
        return torch.frombuffer(buf, dtype=ref.storage.dtype, count=slice_elems).reshape(out_shape)

    def close(self) -> None:
        zf = self._zf
        self._zf = None
        fh = self._fh
        self._fh = None
        try:
            if zf is not None:
                zf.close()
        finally:
            if fh is not None:
                fh.close()
            self._refs.clear()


def _write_bytes_atomic_confined(target_path: str, data: bytes, *, root_pfx: str, label: str) -> None:
    if not target_path.startswith(root_pfx):
        raise ValueError(f"{label} escapes allowed_root")
    target = Path(target_path)
    nonce = f"{os.getpid()}-{secrets.token_hex(4)}"
    tmp_str = os.path.abspath(str(target.with_name(f"{target.name}.{nonce}.tmp")))
    if not tmp_str.startswith(root_pfx):
        raise ValueError(f"{label} temp path escapes allowed_root")
    flags = (
        os.O_CREAT
        | os.O_EXCL
        | os.O_WRONLY
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    fd = os.open(tmp_str, flags, 0o600)
    created_tmp = True
    try:
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError(f"{label} temp target is not a regular file")
            with os.fdopen(fd, "wb") as fh:
                fd = -1
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
        finally:
            if fd >= 0:
                os.close(fd)
        os.replace(tmp_str, target_path)
        created_tmp = False
    except BaseException:
        if created_tmp:
            try:
                os.unlink(tmp_str)
            except OSError:
                pass
        raise


def _write_json_atomic_confined(target_path: str, payload: dict[str, Any], *, root_pfx: str) -> None:
    if not target_path.startswith(root_pfx):
        raise ValueError("Receipt path escapes allowed_root")
    data = (json.dumps(payload, indent=2, allow_nan=False) + "\n").encode("utf-8")
    _write_bytes_atomic_confined(target_path, data, root_pfx=root_pfx, label="JSON artifact")


def _stage_file_hardlink_or_copy_confined(
    src_path: str,
    dst_path: str,
    tmp_name: str,
    *,
    root_pfx: str,
    label: str,
) -> bool:
    if not src_path.startswith(root_pfx):
        raise ValueError(f"{label} source escapes allowed_root")
    if not dst_path.startswith(root_pfx):
        raise ValueError(f"{label} destination escapes allowed_root")
    tmp_str = os.path.abspath(os.path.join(os.path.dirname(dst_path), tmp_name))
    if not tmp_str.startswith(root_pfx):
        raise ValueError(f"{label} temp path escapes allowed_root")
    st_src = os.lstat(src_path)
    if stat.S_ISLNK(st_src.st_mode) or (int(getattr(st_src, "st_file_attributes", 0) or 0) & REPARSE_FLAG):
        raise ValueError(f"Refusing symlink/reparse in {label} source")
    if not stat.S_ISREG(st_src.st_mode):
        raise ValueError(f"{label} source must be a regular file")
    linked = False
    created_tmp = False
    try:
        try:
            os.link(src_path, tmp_str)
            linked = True
            created_tmp = True
        except OSError:
            rd_flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
            wr_flags = (
                os.O_CREAT
                | os.O_EXCL
                | os.O_WRONLY
                | getattr(os, "O_BINARY", 0)
                | getattr(os, "O_NOFOLLOW", 0)
            )
            rfd = os.open(src_path, rd_flags)
            try:
                wfd = os.open(tmp_str, wr_flags, 0o600)
                created_tmp = True
                try:
                    if not stat.S_ISREG(os.fstat(wfd).st_mode):
                        raise ValueError(f"{label} temp target is not a regular file")
                    with os.fdopen(rfd, "rb") as rf:
                        rfd = -1
                        with os.fdopen(wfd, "wb") as wf:
                            wfd = -1
                            while True:
                                chunk = rf.read(_COPY_CHUNK_BYTES)
                                if not chunk:
                                    break
                                wf.write(chunk)
                            wf.flush()
                            os.fsync(wf.fileno())
                finally:
                    if wfd >= 0:
                        os.close(wfd)
            finally:
                if rfd >= 0:
                    os.close(rfd)
        os.replace(tmp_str, dst_path)
        created_tmp = False
    except BaseException:
        if created_tmp:
            try:
                os.unlink(tmp_str)
            except OSError:
                pass
        raise
    return linked


def _render_sonder_cpu_toml(*, infer_port: int, runtime_port: int) -> str:
    return (
        "schema_version = 1\n"
        'profile = "workstation-local"\n'
        "\n"
        "[server]\n"
        'host = "127.0.0.1"\n'
        f"port = {runtime_port}\n"
        "\n"
        "[inference]\n"
        f'url = "http://127.0.0.1:{infer_port}"\n'
        "allow_remote = false\n"
        "\n"
        "[ollama]\n"
        "allow_remote = false\n"
        "workers = []\n"
        "\n"
        "[features]\n"
        "cloud = false\n"
        "npu = false\n"
        "expose_reasoning = true\n"
    )


def stage_sonder_model_dir_bundle(
    gguf_path: Path | str,
    model_dir: Path | str,
    *,
    allowed_root: Path | str,
    alias: str = "orrery",
    step: int = 0,
    tokens_seen: int = 0,
    run_id: str = "",
    tokenizer_sha256: str = "",
    context_length: int = 16384,
    sonder_num_ctx: int | None = None,
    infer_port: int = 11439,
    runtime_port: int = 11435,
) -> dict[str, Any]:
    """Atomically stage a zero-mmap Sonder-Inference ``--model-dir`` bundle and portable TOML config."""
    safe_alias = _validate_sonder_model_alias(alias)
    step_i = _validate_nonneg_int(step, label="step")
    tokens_i = _validate_nonneg_int(tokens_seen, label="tokens_seen")
    ctx_i = _validate_bounded_int(context_length, label="context_length", min_val=1024, max_val=262144)
    eff_num_ctx = min(8192, ctx_i) if sonder_num_ctx is None else sonder_num_ctx
    num_ctx_i = _validate_bounded_int(eff_num_ctx, label="sonder_num_ctx", min_val=512, max_val=ctx_i)
    infer_port_i = _validate_bounded_int(infer_port, label="infer_port", min_val=1, max_val=65535)
    runtime_port_i = _validate_bounded_int(runtime_port, label="runtime_port", min_val=1, max_val=65535)

    root_real, root_pfx, root_nc, root_pfx_nc = resolve_root_dir(allowed_root, label="allowed_root")

    assert_no_symlink_or_reparse_chain(gguf_path, label="gguf_path", allowed_root=root_real)
    resolved_gguf = reanchor_under_root(
        gguf_path, root_real, root_pfx, root_nc, root_pfx_nc, label="gguf_path"
    )
    if not resolved_gguf.startswith(root_pfx):
        raise ValueError("gguf_path escapes allowed_root")

    assert_no_symlink_or_reparse_chain(model_dir, label="model_dir", allowed_root=root_real)
    resolved_model_dir = reanchor_under_root(
        model_dir, root_real, root_pfx, root_nc, root_pfx_nc, label="model_dir"
    )
    if not resolved_model_dir.startswith(root_pfx):
        raise ValueError("model_dir escapes allowed_root")
    model_dir_parent = os.path.dirname(resolved_model_dir)
    if model_dir_parent != root_real and not model_dir_parent.startswith(root_pfx):
        raise ValueError("model_dir parent escapes allowed_root")

    st_in = os.lstat(resolved_gguf)
    if stat.S_ISLNK(st_in.st_mode) or (int(getattr(st_in, "st_file_attributes", 0) or 0) & REPARSE_FLAG):
        raise ValueError("Refusing symlink/reparse in gguf_path")
    if not stat.S_ISREG(st_in.st_mode):
        raise ValueError("gguf_path must be a regular file")

    gguf_target = os.path.abspath(os.path.join(resolved_model_dir, f"{safe_alias}.gguf"))
    alias_target = os.path.abspath(os.path.join(resolved_model_dir, safe_alias))
    manifest_target = os.path.abspath(os.path.join(resolved_model_dir, f"{safe_alias}.sonder_bundle.json"))
    toml_target = os.path.abspath(os.path.join(resolved_model_dir, f"sonder_cpu_{safe_alias}.toml"))
    if not gguf_target.startswith(root_pfx):
        raise ValueError("Bundle GGUF target escapes allowed_root")
    if not alias_target.startswith(root_pfx):
        raise ValueError("Bundle alias target escapes allowed_root")
    if not manifest_target.startswith(root_pfx):
        raise ValueError("Bundle manifest target escapes allowed_root")
    if not toml_target.startswith(root_pfx):
        raise ValueError("Bundle TOML target escapes allowed_root")

    with ScopedNoMmapGuard():
        os.makedirs(resolved_model_dir, exist_ok=True)
        assert_no_symlink_or_reparse_chain(resolved_model_dir, label="model_dir", allowed_root=root_real)
        for lbl, tgt in (
            ("gguf_target", gguf_target),
            ("alias_target", alias_target),
            ("manifest_target", manifest_target),
            ("toml_target", toml_target),
        ):
            assert_no_symlink_or_reparse_chain(tgt, label=lbl, allowed_root=root_real)

        nonce = f"{os.getpid()}.{secrets.token_hex(4)}"
        if os.path.normcase(resolved_gguf) != os.path.normcase(gguf_target):
            _stage_file_hardlink_or_copy_confined(
                resolved_gguf,
                gguf_target,
                f".{safe_alias}.gguf.tmp.{nonce}",
                root_pfx=root_pfx,
                label="bundle_gguf",
            )

        _stage_file_hardlink_or_copy_confined(
            gguf_target,
            alias_target,
            f".{safe_alias}.alias.tmp.{nonce}",
            root_pfx=root_pfx,
            label="bundle_alias",
        )

        st_gguf = os.stat(gguf_target)
        st_alias = os.stat(alias_target)
        hardlinked = bool(
            st_alias.st_dev == st_gguf.st_dev
            and st_alias.st_ino == st_gguf.st_ino
            and st_alias.st_ino != 0
        )

        hdr = read_gguf_header(Path(alias_target))
        if hdr["version"] != 3 or int(hdr["tensor_count"]) <= 0:
            raise RuntimeError(
                f"Bundle GGUF verification failed: version={hdr['version']!r}, tensor_count={hdr['tensor_count']!r}"
            )

        bundle_info: dict[str, Any] = {
            "schema": "orrery_sonder_model_bundle_v1",
            "alias": safe_alias,
            "gguf_filename": f"{safe_alias}.gguf",
            "step": step_i,
            "tokens_seen": tokens_i,
            "run_id": str(run_id or ""),
            "tokenizer_sha256": str(tokenizer_sha256 or ""),
            "file_size_bytes": int(st_alias.st_size),
            "tensor_count": int(hdr["tensor_count"]),
            "recommended_context_length": ctx_i,
            "recommended_sonder_num_ctx": num_ctx_i,
            "hardlinked": hardlinked,
            "sonder_infer_args": [
                "serve",
                "--backend",
                "llamacpp",
                "--device",
                "cpu",
                "--gpu-layers",
                "0",
                "--no-mmap",
                "--context-length",
                str(ctx_i),
                "--enable-fused-q4-cpu-moe-swiglu",
                "--host",
                "127.0.0.1",
                "--port",
                str(infer_port_i),
                "--model",
                safe_alias,
            ],
            "sonder_runtime_env": {
                "SONDER_MODEL_BACKEND": "sonder-inference",
                "SONDER_INFERENCE_BASE_URL": f"http://127.0.0.1:{infer_port_i}",
                "SONDER_INFERENCE_MODEL": safe_alias,
            },
        }
        _write_json_atomic_confined(manifest_target, bundle_info, root_pfx=root_pfx)
        toml_text = _render_sonder_cpu_toml(infer_port=infer_port_i, runtime_port=runtime_port_i)
        _write_bytes_atomic_confined(
            toml_target,
            toml_text.encode("utf-8"),
            root_pfx=root_pfx,
            label="bundle_toml",
        )
        return bundle_info


def _read_confined_regular_text(file_path: str, *, root_pfx: str, label: str) -> str:
    if not file_path.startswith(root_pfx):
        raise ValueError(f"{label} escapes allowed_root")
    try:
        st_l = os.lstat(file_path)
    except FileNotFoundError:
        raise FileNotFoundError(f"Missing {label}") from None
    if stat.S_ISLNK(st_l.st_mode) or (int(getattr(st_l, "st_file_attributes", 0) or 0) & REPARSE_FLAG):
        raise ValueError(f"Refusing symlink/reparse in {label}")
    if not stat.S_ISREG(st_l.st_mode):
        raise ValueError(f"{label} must be a regular file")
    if int(st_l.st_size) > _MAX_CONFIG_BYTES:
        raise ValueError(f"{label} ({st_l.st_size} bytes) exceeds cap ({_MAX_CONFIG_BYTES})")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(file_path, flags)
    try:
        st_f = os.fstat(fd)
        if not stat.S_ISREG(st_f.st_mode):
            raise ValueError(f"{label} must be a regular file")
        if st_l.st_ino != 0 and (st_f.st_dev != st_l.st_dev or st_f.st_ino != st_l.st_ino):
            raise ValueError(f"TOCTOU mismatch while opening {label}")
        if int(st_f.st_size) > _MAX_CONFIG_BYTES:
            raise ValueError(f"{label} ({st_f.st_size} bytes) exceeds cap ({_MAX_CONFIG_BYTES})")
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            raw = fh.read(_MAX_CONFIG_BYTES + 1)
    finally:
        if fd >= 0:
            os.close(fd)
    if len(raw) > _MAX_CONFIG_BYTES:
        raise ValueError(f"{label} exceeded size cap during read")
    return raw.decode("utf-8")


def _lstat_confined_dir(dir_path: str, *, root_pfx: str, label: str) -> os.stat_result:
    if not dir_path.startswith(root_pfx):
        raise ValueError(f"{label} escapes allowed_root")
    try:
        st_l = os.lstat(dir_path)
    except FileNotFoundError:
        raise FileNotFoundError(f"Missing {label}") from None
    if stat.S_ISLNK(st_l.st_mode) or (int(getattr(st_l, "st_file_attributes", 0) or 0) & REPARSE_FLAG):
        raise ValueError(f"Refusing symlink/reparse in {label}")
    if not stat.S_ISDIR(st_l.st_mode):
        raise ValueError(f"{label} must be a directory")
    return st_l


def _lstat_confined_regular_file(file_path: str, *, root_pfx: str, label: str) -> os.stat_result:
    if not file_path.startswith(root_pfx):
        raise ValueError(f"{label} escapes allowed_root")
    try:
        st_l = os.lstat(file_path)
    except FileNotFoundError:
        raise FileNotFoundError(f"Missing bundle file: {label}") from None
    if stat.S_ISLNK(st_l.st_mode) or (int(getattr(st_l, "st_file_attributes", 0) or 0) & REPARSE_FLAG):
        raise ValueError(f"Refusing symlink/reparse in {label}")
    if not stat.S_ISREG(st_l.st_mode):
        raise ValueError(f"{label} must be a regular file")
    return st_l


def _read_gguf_header_checked(
    file_path: str, *, label: str, root_pfx: str
) -> tuple[dict[str, Any], os.stat_result]:
    if not file_path.startswith(root_pfx):
        raise ValueError(f"{label} escapes allowed_root")
    st_l = _lstat_confined_regular_file(file_path, root_pfx=root_pfx, label=label)
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(file_path, flags)
    try:
        st_f = os.fstat(fd)
        if not stat.S_ISREG(st_f.st_mode):
            raise ValueError(f"{label} must be a regular file")
        if st_l.st_ino != 0 and (st_f.st_dev != st_l.st_dev or st_f.st_ino != st_l.st_ino):
            raise ValueError(f"TOCTOU mismatch while opening {label}")
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            try:
                hdr = read_gguf_header(Path(file_path), stream=fh)
            except (struct.error, KeyError, EOFError, ZeroDivisionError, OverflowError, UnicodeDecodeError):
                raise ValueError(f"Corrupt GGUF header in {label}") from None
            return hdr, st_f
    finally:
        if fd >= 0:
            os.close(fd)


def verify_sonder_model_dir_bundle(
    model_dir: Path | str,
    *,
    allowed_root: Path | str,
    alias: str = "orrery",
) -> dict[str, Any]:
    """Read-only zero-mmap integrity & loopback-security validator for a staged Sonder ``--model-dir`` bundle."""
    with ScopedNoMmapGuard():
        safe_alias = _validate_sonder_model_alias(alias)
        root_real, root_pfx, root_nc, root_pfx_nc = resolve_root_dir(allowed_root, label="allowed_root")

        assert_no_symlink_or_reparse_chain(model_dir, label="model_dir", allowed_root=root_real)
        resolved_model_dir = reanchor_under_root(
            model_dir, root_real, root_pfx, root_nc, root_pfx_nc, label="model_dir"
        )
        if not resolved_model_dir.startswith(root_pfx):
            raise ValueError("model_dir escapes allowed_root")
        model_dir_parent = os.path.dirname(resolved_model_dir)
        if model_dir_parent != root_real and not model_dir_parent.startswith(root_pfx):
            raise ValueError("model_dir parent escapes allowed_root")

        try:
            st_dir = os.lstat(resolved_model_dir)
        except FileNotFoundError:
            raise FileNotFoundError("Missing model_dir") from None
        if stat.S_ISLNK(st_dir.st_mode) or (int(getattr(st_dir, "st_file_attributes", 0) or 0) & REPARSE_FLAG):
            raise ValueError("Refusing symlink/reparse in model_dir")
        if not stat.S_ISDIR(st_dir.st_mode):
            raise ValueError("model_dir must be a directory")

        gguf_name = f"{safe_alias}.gguf"
        manifest_name = f"{safe_alias}.sonder_bundle.json"
        toml_name = f"sonder_cpu_{safe_alias}.toml"

        raw_manifest_target = os.path.join(resolved_model_dir, manifest_name)
        assert_no_symlink_or_reparse_chain(raw_manifest_target, label=manifest_name, allowed_root=root_real)
        manifest_target = reanchor_under_root(
            raw_manifest_target, root_real, root_pfx, root_nc, root_pfx_nc, label=manifest_name
        )
        if not manifest_target.startswith(root_pfx):
            raise ValueError(f"{manifest_name} escapes allowed_root")

        raw_gguf_target = os.path.join(resolved_model_dir, gguf_name)
        assert_no_symlink_or_reparse_chain(raw_gguf_target, label=gguf_name, allowed_root=root_real)
        gguf_target = reanchor_under_root(
            raw_gguf_target, root_real, root_pfx, root_nc, root_pfx_nc, label=gguf_name
        )
        if not gguf_target.startswith(root_pfx):
            raise ValueError(f"{gguf_name} escapes allowed_root")

        raw_alias_target = os.path.join(resolved_model_dir, safe_alias)
        assert_no_symlink_or_reparse_chain(raw_alias_target, label=safe_alias, allowed_root=root_real)
        alias_target = reanchor_under_root(
            raw_alias_target, root_real, root_pfx, root_nc, root_pfx_nc, label=safe_alias
        )
        if not alias_target.startswith(root_pfx):
            raise ValueError(f"{safe_alias} escapes allowed_root")

        raw_toml_target = os.path.join(resolved_model_dir, toml_name)
        assert_no_symlink_or_reparse_chain(raw_toml_target, label=toml_name, allowed_root=root_real)
        toml_target = reanchor_under_root(
            raw_toml_target, root_real, root_pfx, root_nc, root_pfx_nc, label=toml_name
        )
        if not toml_target.startswith(root_pfx):
            raise ValueError(f"{toml_name} escapes allowed_root")

        _lstat_confined_regular_file(manifest_target, root_pfx=root_pfx, label=manifest_name)
        st_gguf_l = _lstat_confined_regular_file(gguf_target, root_pfx=root_pfx, label=gguf_name)
        st_alias_l = _lstat_confined_regular_file(alias_target, root_pfx=root_pfx, label=safe_alias)
        _lstat_confined_regular_file(toml_target, root_pfx=root_pfx, label=toml_name)

        # 1. Manifest integrity
        manifest_text = _read_confined_regular_text(manifest_target, root_pfx=root_pfx, label=manifest_name)
        manifest = json.loads(manifest_text, parse_constant=_reject_json_constant)
        if not isinstance(manifest, dict):
            raise ValueError("Bundle manifest must be a JSON object")
        if manifest.get("schema") != "orrery_sonder_model_bundle_v1":
            raise ValueError(f"Invalid manifest schema: {manifest.get('schema')!r}")
        if manifest.get("alias") != safe_alias:
            raise ValueError("Manifest alias mismatch")
        if manifest.get("gguf_filename") != gguf_name:
            raise ValueError("Manifest gguf_filename mismatch")
        if "hardlinked" in manifest and not isinstance(manifest["hardlinked"], bool):
            raise ValueError("Invalid manifest hardlinked: expected bool")
        manifest_hardlinked = bool(manifest.get("hardlinked", False))

        step_i = _validate_nonneg_int(manifest.get("step"), label="step")
        tokens_i = _validate_nonneg_int(manifest.get("tokens_seen"), label="tokens_seen")
        manifest_size = _validate_pos_int(manifest.get("file_size_bytes"), label="file_size_bytes")
        manifest_tensors = _validate_pos_int(manifest.get("tensor_count"), label="tensor_count")
        ctx_i = _validate_bounded_int(
            manifest.get("recommended_context_length"),
            label="recommended_context_length",
            min_val=1024,
            max_val=262144,
        )
        num_ctx_i = _validate_bounded_int(
            manifest.get("recommended_sonder_num_ctx"),
            label="recommended_sonder_num_ctx",
            min_val=512,
            max_val=ctx_i,
        )

        infer_args = manifest.get("sonder_infer_args")
        if not isinstance(infer_args, list) or not infer_args or not all(isinstance(a, str) for a in infer_args):
            raise ValueError("Invalid sonder_infer_args: expected non-empty list of strings")
        if infer_args[0] != "serve":
            raise ValueError("Invalid sonder_infer_args: must start with 'serve'")
        if any(arg.startswith(pfx) for arg in infer_args for pfx in _PROTECTED_INFER_FLAGS):
            raise ValueError("Invalid sonder_infer_args: '='-form override forbidden for protected flag")
        if "--model-dir" in infer_args:
            raise ValueError("Invalid sonder_infer_args: '--model-dir' override forbidden")
        if "--no-mmap" not in infer_args:
            raise ValueError("Invalid sonder_infer_args: missing required '--no-mmap' flag")
        if _require_single_arg_value(infer_args, "--backend") != "llamacpp":
            raise ValueError("Invalid sonder_infer_args: --backend must be 'llamacpp'")
        if _require_single_arg_value(infer_args, "--device") != "cpu":
            raise ValueError("Invalid sonder_infer_args: --device must be 'cpu'")
        if _require_single_arg_value(infer_args, "--gpu-layers") != "0":
            raise ValueError("Invalid sonder_infer_args: --gpu-layers must be '0'")
        if _require_single_arg_value(infer_args, "--host") != "127.0.0.1":
            raise ValueError("Invalid sonder_infer_args: --host must be '127.0.0.1'")
        if _require_single_arg_value(infer_args, "--model") != safe_alias:
            raise ValueError("Invalid sonder_infer_args: --model must match alias")
        if _require_single_arg_value(infer_args, "--context-length") != str(ctx_i):
            raise ValueError("Invalid sonder_infer_args: --context-length must match recommended_context_length")
        port_raw = _require_single_arg_value(infer_args, "--port")
        if not port_raw.isascii() or not port_raw.isdigit() or (len(port_raw) > 1 and port_raw.startswith("0")):
            raise ValueError("Invalid sonder_infer_args --port")
        infer_port_i = _validate_bounded_int(int(port_raw), label="infer_port", min_val=1, max_val=65535)

        runtime_env = manifest.get("sonder_runtime_env")
        if not isinstance(runtime_env, dict):
            raise ValueError("Invalid sonder_runtime_env: expected JSON object")
        expected_infer_url = f"http://127.0.0.1:{infer_port_i}"
        if runtime_env.get("SONDER_MODEL_BACKEND") != "sonder-inference":
            raise ValueError("Invalid sonder_runtime_env: SONDER_MODEL_BACKEND must be 'sonder-inference'")
        if runtime_env.get("SONDER_INFERENCE_MODEL") != safe_alias:
            raise ValueError("Invalid sonder_runtime_env: SONDER_INFERENCE_MODEL must match alias")
        if runtime_env.get("SONDER_INFERENCE_BASE_URL") != expected_infer_url:
            raise ValueError("Invalid sonder_runtime_env: SONDER_INFERENCE_BASE_URL must match loopback infer_port")

        # 2. Dual-GGUF byte-size & header parity (zero mmap, fd-validated TOCTOU guard)
        if int(st_gguf_l.st_size) <= 0 or int(st_alias_l.st_size) <= 0:
            raise ValueError("Bundle GGUF files must be non-empty")
        if int(st_gguf_l.st_size) != int(st_alias_l.st_size):
            raise ValueError(
                f"Bundle GGUF size mismatch: {gguf_name}={st_gguf_l.st_size} != {safe_alias}={st_alias_l.st_size}"
            )
        if int(st_alias_l.st_size) != manifest_size:
            raise ValueError(
                f"Bundle GGUF size mismatch against manifest: disk={st_alias_l.st_size} != manifest={manifest_size}"
            )

        hdr_gguf, st_gguf = _read_gguf_header_checked(gguf_target, label=gguf_name, root_pfx=root_pfx)
        hdr_alias, st_alias = _read_gguf_header_checked(alias_target, label=safe_alias, root_pfx=root_pfx)
        if int(st_gguf.st_size) != manifest_size or int(st_alias.st_size) != manifest_size:
            raise ValueError("Bundle GGUF size changed during verification")
        if hdr_gguf.get("version") != 3 or hdr_alias.get("version") != 3:
            raise ValueError(
                f"Bundle GGUF version must be 3: {gguf_name}={hdr_gguf.get('version')!r}, "
                f"{safe_alias}={hdr_alias.get('version')!r}"
            )
        gguf_tc = int(hdr_gguf.get("tensor_count", 0))
        alias_tc = int(hdr_alias.get("tensor_count", 0))
        if gguf_tc != manifest_tensors or alias_tc != manifest_tensors:
            raise ValueError(
                f"Bundle GGUF tensor_count mismatch: {gguf_name}={gguf_tc}, {safe_alias}={alias_tc}, "
                f"manifest={manifest_tensors}"
            )
        if int(hdr_gguf.get("kv_count", -1)) != int(hdr_alias.get("kv_count", -2)):
            raise ValueError("Bundle GGUF kv_count mismatch between .gguf and extensionless alias")
        if hdr_gguf.get("tensors") != hdr_alias.get("tensors"):
            raise ValueError("Bundle GGUF tensor metadata mismatch between .gguf and extensionless alias")

        actual_hardlinked = bool(
            st_alias.st_dev == st_gguf.st_dev
            and st_alias.st_ino == st_gguf.st_ino
            and st_alias.st_ino != 0
        )

        # 3. TOML parse & loopback security sanity
        toml_text = _read_confined_regular_text(toml_target, root_pfx=root_pfx, label=toml_name)
        parsed = tomllib.loads(toml_text)
        if type(parsed.get("schema_version")) is not int or parsed["schema_version"] != 1:
            raise ValueError(f"Invalid TOML schema_version: {parsed.get('schema_version')!r}")

        server_tbl = parsed.get("server")
        if not isinstance(server_tbl, dict):
            raise ValueError("TOML missing [server] table")
        if server_tbl.get("host") != "127.0.0.1":
            raise ValueError(f"TOML server.host must be loopback '127.0.0.1', got {server_tbl.get('host')!r}")
        runtime_port_i = _validate_bounded_int(
            server_tbl.get("port"), label="server.port", min_val=1, max_val=65535
        )
        if runtime_port_i == infer_port_i:
            raise ValueError(f"TOML server.port ({runtime_port_i}) must differ from infer_port ({infer_port_i})")

        inference_tbl = parsed.get("inference")
        if not isinstance(inference_tbl, dict):
            raise ValueError("TOML missing [inference] table")
        if inference_tbl.get("url") != expected_infer_url:
            raise ValueError("TOML inference.url must match http://127.0.0.1:<infer_port>")
        if inference_tbl.get("allow_remote") is not False:
            raise ValueError("TOML inference.allow_remote must be false")

        ollama_tbl = parsed.get("ollama")
        if not isinstance(ollama_tbl, dict):
            raise ValueError("TOML missing [ollama] table")
        if ollama_tbl.get("allow_remote") is not False:
            raise ValueError("TOML ollama.allow_remote must be false")
        if not isinstance(ollama_tbl.get("workers"), list) or ollama_tbl["workers"] != []:
            raise ValueError("TOML ollama.workers must be an empty list")

        features_tbl = parsed.get("features")
        if not isinstance(features_tbl, dict):
            raise ValueError("TOML missing [features] table")
        if features_tbl.get("cloud") is not False:
            raise ValueError("TOML features.cloud must be false")
        if features_tbl.get("npu") is not False:
            raise ValueError("TOML features.npu must be false")

        return {
            "ok": True,
            "schema": "orrery_sonder_model_bundle_verification_v1",
            "alias": safe_alias,
            "gguf_filename": gguf_name,
            "toml_filename": toml_name,
            "step": step_i,
            "tokens_seen": tokens_i,
            "file_size_bytes": int(st_alias.st_size),
            "tensor_count": alias_tc,
            "kv_count": int(hdr_alias["kv_count"]),
            "recommended_context_length": ctx_i,
            "recommended_sonder_num_ctx": num_ctx_i,
            "infer_port": infer_port_i,
            "runtime_port": runtime_port_i,
            "hardlinked": actual_hardlinked,
            "manifest_hardlinked": manifest_hardlinked,
        }


def _read_confined_config(config_path: str, *, root_pfx: str) -> dict[str, Any]:
    if not config_path.startswith(root_pfx):
        raise ValueError("base_config_path escapes allowed_root")
    try:
        st_l = os.lstat(config_path)
    except FileNotFoundError:
        raise FileNotFoundError("Missing base_config_path") from None
    if stat.S_ISLNK(st_l.st_mode) or (int(getattr(st_l, "st_file_attributes", 0) or 0) & REPARSE_FLAG):
        raise ValueError("Refusing symlink/reparse in base_config_path")
    if not stat.S_ISREG(st_l.st_mode):
        raise ValueError("base_config_path must be a regular file")
    if int(st_l.st_size) > _MAX_CONFIG_BYTES:
        raise ValueError(f"base_config_path ({st_l.st_size} bytes) exceeds cap ({_MAX_CONFIG_BYTES})")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(config_path, flags)
    try:
        st_f = os.fstat(fd)
        if not stat.S_ISREG(st_f.st_mode):
            raise ValueError("base_config_path must be a regular file")
        if st_l.st_ino != 0 and (st_f.st_dev != st_l.st_dev or st_f.st_ino != st_l.st_ino):
            raise ValueError("TOCTOU mismatch while opening base_config_path")
        if int(st_f.st_size) > _MAX_CONFIG_BYTES:
            raise ValueError(f"base_config_path ({st_f.st_size} bytes) exceeds cap ({_MAX_CONFIG_BYTES})")
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            raw = fh.read(_MAX_CONFIG_BYTES + 1)
    finally:
        if fd >= 0:
            os.close(fd)
    if len(raw) > _MAX_CONFIG_BYTES:
        raise ValueError("base_config_path exceeded size cap during read")
    doc = json.loads(raw.decode("utf-8"))
    if not isinstance(doc, dict):
        raise ValueError("base_config_path must contain a JSON object")
    return doc


def _is_symlink_or_reparse_stat(st_obj: os.stat_result) -> bool:
    return stat.S_ISLNK(st_obj.st_mode) or bool(
        int(getattr(st_obj, "st_file_attributes", 0) or 0) & REPARSE_FLAG
    )


def find_latest_checkpoint_metadata(
    run_dir: Path | str,
    *,
    allowed_root: Path | str,
) -> dict[str, Any]:
    """Read-only zero-mmap inspector returning metadata for the latest ``state.step*.pt`` checkpoint."""
    with ScopedNoMmapGuard():
        root_real, root_pfx, root_nc, root_pfx_nc = resolve_root_dir(allowed_root, label="allowed_root")

        assert_no_symlink_or_reparse_chain(run_dir, label="run_dir", allowed_root=root_real)
        resolved_run_dir = reanchor_under_root(
            run_dir, root_real, root_pfx, root_nc, root_pfx_nc, label="run_dir"
        )
        if not resolved_run_dir.startswith(root_pfx):
            raise ValueError("run_dir escapes allowed_root")
        run_dir_parent = os.path.dirname(resolved_run_dir)
        if run_dir_parent != root_real and not run_dir_parent.startswith(root_pfx):
            raise ValueError("run_dir parent escapes allowed_root")
        _lstat_confined_dir(resolved_run_dir, root_pfx=root_pfx, label="run_dir")

        dirs_to_scan: list[str] = [resolved_run_dir]
        seen_dirs: set[str] = {os.path.normcase(resolved_run_dir)}
        dir_entries_cache: dict[str, list[str]] = {}
        scanned_entries = 0

        def _collect_child_dirs(parent_dir: str, *, label_prefix: str) -> None:
            nonlocal scanned_entries
            if not parent_dir.startswith(root_pfx):
                raise ValueError(f"{label_prefix} escapes allowed_root")
            with os.scandir(parent_dir) as it:
                names: list[str] = []
                for entry in it:
                    scanned_entries += 1
                    if scanned_entries > _MAX_CHECKPOINT_SCAN_ENTRIES:
                        raise ValueError(
                            f"Checkpoint scan exceeded entry cap ({_MAX_CHECKPOINT_SCAN_ENTRIES})"
                        )
                    names.append(entry.name)
            sorted_names = sorted(names)
            dir_entries_cache[os.path.normcase(parent_dir)] = sorted_names
            for name in sorted_names:
                if name in (".", "..") or "\x00" in name or "/" in name or "\\" in name:
                    continue
                raw_child = os.path.join(parent_dir, name)
                if not raw_child.startswith(root_pfx):
                    raise ValueError(f"{label_prefix}/{name} escapes allowed_root")
                try:
                    st_pre = os.lstat(raw_child)
                except FileNotFoundError:
                    continue
                if _is_symlink_or_reparse_stat(st_pre) or not stat.S_ISDIR(st_pre.st_mode):
                    continue
                child_label = f"{label_prefix}/{name}"
                assert_no_symlink_or_reparse_chain(raw_child, label=child_label, allowed_root=root_real)
                child_dir = reanchor_under_root(
                    raw_child, root_real, root_pfx, root_nc, root_pfx_nc, label=child_label
                )
                if not child_dir.startswith(root_pfx):
                    raise ValueError(f"{child_label} escapes allowed_root")
                _lstat_confined_dir(child_dir, root_pfx=root_pfx, label=child_label)
                child_nc = os.path.normcase(child_dir)
                if child_nc not in seen_dirs:
                    if len(dirs_to_scan) >= _MAX_CHECKPOINT_SCAN_DIRS:
                        raise ValueError(
                            f"Checkpoint scan exceeded directory cap ({_MAX_CHECKPOINT_SCAN_DIRS})"
                        )
                    seen_dirs.add(child_nc)
                    dirs_to_scan.append(child_dir)

        _collect_child_dirs(resolved_run_dir, label_prefix="run_dir")

        runs_subdir_raw = os.path.join(resolved_run_dir, "runs")
        if runs_subdir_raw.startswith(root_pfx):
            try:
                st_runs_pre = os.lstat(runs_subdir_raw)
            except FileNotFoundError:
                st_runs_pre = None
            if (
                st_runs_pre is not None
                and not _is_symlink_or_reparse_stat(st_runs_pre)
                and stat.S_ISDIR(st_runs_pre.st_mode)
            ):
                assert_no_symlink_or_reparse_chain(runs_subdir_raw, label="run_dir/runs", allowed_root=root_real)
                runs_subdir = reanchor_under_root(
                    runs_subdir_raw, root_real, root_pfx, root_nc, root_pfx_nc, label="run_dir/runs"
                )
                if not runs_subdir.startswith(root_pfx):
                    raise ValueError("run_dir/runs escapes allowed_root")
                _lstat_confined_dir(runs_subdir, root_pfx=root_pfx, label="run_dir/runs")
                _collect_child_dirs(runs_subdir, label_prefix="run_dir/runs")

        candidates: list[tuple[int, int, str, str, os.stat_result]] = []
        for scan_dir in dirs_to_scan:
            if not scan_dir.startswith(root_pfx):
                raise ValueError("Checkpoint scan directory escapes allowed_root")
            _lstat_confined_dir(scan_dir, root_pfx=root_pfx, label="checkpoint_scan_dir")
            cached_names = dir_entries_cache.get(os.path.normcase(scan_dir))
            if cached_names is not None:
                entry_names = cached_names
            else:
                with os.scandir(scan_dir) as it:
                    raw_names: list[str] = []
                    for entry in it:
                        scanned_entries += 1
                        if scanned_entries > _MAX_CHECKPOINT_SCAN_ENTRIES:
                            raise ValueError(
                                f"Checkpoint scan exceeded entry cap ({_MAX_CHECKPOINT_SCAN_ENTRIES})"
                            )
                        raw_names.append(entry.name)
                entry_names = sorted(raw_names)
            for entry_name in entry_names:
                match = _CHECKPOINT_FILENAME_RE.fullmatch(entry_name)
                if match is None:
                    continue
                if "\x00" in entry_name or "/" in entry_name or "\\" in entry_name:
                    continue
                raw_cand = os.path.join(scan_dir, entry_name)
                if not raw_cand.startswith(root_pfx):
                    raise ValueError(f"{entry_name} escapes allowed_root")
                try:
                    st_pre = os.lstat(raw_cand)
                except FileNotFoundError:
                    continue
                if _is_symlink_or_reparse_stat(st_pre) or not stat.S_ISREG(st_pre.st_mode):
                    continue
                assert_no_symlink_or_reparse_chain(raw_cand, label=entry_name, allowed_root=root_real)
                cand_path = reanchor_under_root(
                    raw_cand, root_real, root_pfx, root_nc, root_pfx_nc, label=entry_name
                )
                if not cand_path.startswith(root_pfx):
                    raise ValueError(f"{entry_name} escapes allowed_root")
                st_cand = _lstat_confined_regular_file(cand_path, root_pfx=root_pfx, label=entry_name)
                rel_posix = os.path.relpath(cand_path, resolved_run_dir).replace("\\", "/")
                candidates.append((int(match.group(1)), int(st_cand.st_mtime_ns), rel_posix, cand_path, st_cand))

        if not candidates:
            raise FileNotFoundError("No state.step*.pt checkpoints found in run_dir")

        candidates.sort(key=lambda item: (item[0], item[1], item[2]))
        _step_name, _mtime_ns, latest_rel_posix, latest_pt, st_latest = candidates[-1]
        if not latest_pt.startswith(root_pfx):
            raise ValueError("Latest checkpoint escapes allowed_root")
        assert_no_symlink_or_reparse_chain(latest_pt, label="latest_checkpoint", allowed_root=root_real)
        st_latest = _lstat_confined_regular_file(latest_pt, root_pfx=root_pfx, label="latest_checkpoint")

        with StreamingPtZipStore(latest_pt, expected_stat=st_latest, root_pfx=root_pfx) as pt_store:
            tensor_keys = list(pt_store.keys())
            mapped_gguf_tensor_count: int | None = None
            if isinstance(pt_store.model_config, dict):
                try:
                    cfg_dict = dict(pt_store.model_config)
                    cfg_dict.pop("__recorded__", None)
                    cfg_dict.setdefault("model_type", "orrery")
                    if cfg_dict.get("model_type") != "orrery":
                        raise ValueError("Non-orrery model_config")
                    if not (
                        cfg_dict.get("prelude_layer_types")
                        or cfg_dict.get("trunk_layer_types")
                        or cfg_dict.get("coda_layer_types")
                    ):
                        cfg_dict = OrreryConfig(**cfg_dict).to_dict()
                    mapped_gguf_tensor_count = sum(
                        len(gguf_tensor_names(k, cfg_dict)) for k in tensor_keys
                    )
                except (ValueError, TypeError, KeyError, OverflowError):
                    mapped_gguf_tensor_count = None

            opened_count = len(pt_store.opened_storage_keys)
            if opened_count != 0:
                raise RuntimeError(
                    f"Zero-payload invariant violated: opened {opened_count} storage entries"
                )
            return {
                "ok": True,
                "schema": "orrery_checkpoint_metadata_inspection_v1",
                "checkpoint_filename": Path(latest_pt).name,
                "relative_path": latest_rel_posix,
                "candidate_count": len(candidates),
                "file_size_bytes": int(pt_store.file_size_bytes),
                "step": int(pt_store.step),
                "tokens_seen": int(pt_store.tokens_seen),
                "run_id": pt_store.run_id,
                "tokenizer_sha256": pt_store.tokenizer_sha256,
                "manifest_sha256": pt_store.manifest_sha256,
                "tensor_count": len(tensor_keys),
                "mapped_gguf_tensor_count": mapped_gguf_tensor_count,
                "has_model_config": pt_store.model_config is not None,
                "opened_storage_entries": opened_count,
            }


def export_checkpoint_to_cpu_gguf(
    state_path: Path | str,
    tokenizer_dir: Path | str,
    out_gguf_path: Path | str,
    *,
    allowed_root: Path | str,
    configure_chat: bool = True,
    base_config_path: Path | str | None = None,
    role: str = "chat",
    model_name: str | None = None,
    sonder_model_dir: Path | str | None = None,
    sonder_model_alias: str = "orrery",
    sonder_context_length: int = 16384,
) -> dict[str, Any]:
    """Export a PyTorch ``.pt`` checkpoint directly to a mixed Q4_0/Q8_0 CPU GGUF with zero mmap."""
    root_real, root_pfx, root_nc, root_pfx_nc = resolve_root_dir(allowed_root, label="allowed_root")

    assert_no_symlink_or_reparse_chain(state_path, label="state_path", allowed_root=root_real)
    resolved_state = reanchor_under_root(
        state_path, root_real, root_pfx, root_nc, root_pfx_nc, label="state_path"
    )
    if not resolved_state.startswith(root_pfx):
        raise ValueError("state_path escapes allowed_root")

    assert_no_symlink_or_reparse_chain(tokenizer_dir, label="tokenizer_dir", allowed_root=root_real)
    resolved_tok_dir = reanchor_under_root(
        tokenizer_dir, root_real, root_pfx, root_nc, root_pfx_nc, label="tokenizer_dir"
    )
    if not resolved_tok_dir.startswith(root_pfx):
        raise ValueError("tokenizer_dir escapes allowed_root")

    assert_no_symlink_or_reparse_chain(out_gguf_path, label="out_gguf_path", allowed_root=root_real)
    resolved_out_gguf = reanchor_under_root(
        out_gguf_path, root_real, root_pfx, root_nc, root_pfx_nc, label="out_gguf_path"
    )
    if not resolved_out_gguf.startswith(root_pfx):
        raise ValueError("out_gguf_path escapes allowed_root")
    out_parent = os.path.dirname(resolved_out_gguf)
    if out_parent != root_real and not out_parent.startswith(root_pfx):
        raise ValueError("out_gguf_path parent escapes allowed_root")

    resolved_base_cfg: str | None = None
    if base_config_path is not None:
        assert_no_symlink_or_reparse_chain(base_config_path, label="base_config_path", allowed_root=root_real)
        resolved_base_cfg = reanchor_under_root(
            base_config_path, root_real, root_pfx, root_nc, root_pfx_nc, label="base_config_path"
        )
        if not resolved_base_cfg.startswith(root_pfx):
            raise ValueError("base_config_path escapes allowed_root")

    receipt_path = os.path.abspath(f"{resolved_out_gguf}.receipt.json")
    if not receipt_path.startswith(root_pfx):
        raise ValueError("receipt_path escapes allowed_root")
    assert_no_symlink_or_reparse_chain(receipt_path, label="receipt_path", allowed_root=root_real)

    resolved_sonder_dir: str | None = None
    safe_sonder_alias = "orrery"
    sonder_ctx_i = 16384
    if sonder_model_dir is not None:
        safe_sonder_alias = _validate_sonder_model_alias(sonder_model_alias)
        sonder_ctx_i = _validate_bounded_int(
            sonder_context_length, label="sonder_context_length", min_val=1024, max_val=262144
        )
        assert_no_symlink_or_reparse_chain(sonder_model_dir, label="sonder_model_dir", allowed_root=root_real)
        resolved_sonder_dir = reanchor_under_root(
            sonder_model_dir, root_real, root_pfx, root_nc, root_pfx_nc, label="sonder_model_dir"
        )
        if not resolved_sonder_dir.startswith(root_pfx):
            raise ValueError("sonder_model_dir escapes allowed_root")
        sonder_parent = os.path.dirname(resolved_sonder_dir)
        if sonder_parent != root_real and not sonder_parent.startswith(root_pfx):
            raise ValueError("sonder_model_dir parent escapes allowed_root")

    try:
        st_state = _lstat_confined_regular_file(resolved_state, root_pfx=root_pfx, label="state_path")
    except FileNotFoundError:
        raise FileNotFoundError(f"Checkpoint state file not found: {Path(resolved_state).name}") from None
    if not os.path.isdir(resolved_tok_dir):
        raise FileNotFoundError(f"Tokenizer directory not found: {Path(resolved_tok_dir).name}")

    with ScopedNoMmapGuard(), StreamingPtZipStore(
        resolved_state, expected_stat=st_state, root_pfx=root_pfx
    ) as pt_store:
        tok_sha = compute_tokenizer_sha256(Path(resolved_tok_dir))
        if pt_store.tokenizer_sha256 and tok_sha != pt_store.tokenizer_sha256:
            raise ValueError(
                f"Tokenizer SHA-256 mismatch: checkpoint={pt_store.tokenizer_sha256}, tokenizer={tok_sha}"
            )

        if resolved_base_cfg is not None:
            config = _read_confined_config(resolved_base_cfg, root_pfx=root_pfx)
        elif pt_store.model_config is not None:
            config = dict(pt_store.model_config)
            config.pop("__recorded__", None)
        else:
            raise ValueError(
                "Missing model configuration: provide base_config_path or checkpoint extra.run_config.model_config"
            )

        config.setdefault("model_type", "orrery")
        if config.get("model_type") != "orrery":
            raise ValueError(f"Expected model_type='orrery', got {config.get('model_type')!r}")
        if not (
            config.get("prelude_layer_types")
            or config.get("trunk_layer_types")
            or config.get("coda_layer_types")
        ):
            config = OrreryConfig(**config).to_dict()

        tok = PreTrainedTokenizerFast.from_pretrained(resolved_tok_dir, local_files_only=True)
        chat_smoke_count: int | None = None
        if configure_chat:
            configure_chat_tokenizer(tok, True)
            if tok.bos_token_id is None or tok.eos_token_id is None:
                raise ValueError("Configured chat tokenizer must define bos_token_id and eos_token_id")
            smoke_ids = prompt_token_ids(tok, "ping")
            if not smoke_ids:
                raise RuntimeError("Configured chat tokenizer produced empty prompt_token_ids for smoke prompt")
            chat_smoke_count = len(smoke_ids)
            config["bos_token_id"] = int(tok.bos_token_id)
            config["eos_token_id"] = int(tok.eos_token_id)
            ds = config.get("document_start")
            if isinstance(ds, dict) and ds.get("kind") == "bos" and ds.get("id") != int(tok.bos_token_id):
                config["document_start"] = {**ds, "id": int(tok.bos_token_id)}
        elif pt_store.document_start is not None and "document_start" not in config:
            config["document_start"] = dict(pt_store.document_start)

        if len(tok) != int(config["vocab_size"]):
            raise ValueError(
                f"Tokenizer vocab size ({len(tok)}) does not match config vocab_size ({config['vocab_size']})"
            )

        os.makedirs(out_parent, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out_parent) as stage_str:
            stage_dir = Path(stage_str)
            cfg_out = os.path.abspath(str(stage_dir / "config.json"))
            if not cfg_out.startswith(root_pfx):
                raise ValueError("Staging config.json escapes allowed_root")
            Path(cfg_out).write_text(json.dumps(config, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            tok.save_pretrained(stage_dir)
            export_res = export_orrery_to_gguf(
                stage_dir,
                Path(resolved_out_gguf),
                outtype="q4_q8_cpu",
                model_name=model_name or Path(resolved_state).stem,
                role=role,
                write_modelfile=False,
                tensor_store=pt_store,
                source_step=pt_store.step,
                allowed_root=Path(root_real),
            )

        hdr = read_gguf_header(Path(resolved_out_gguf))
        if hdr["version"] != 3:
            raise RuntimeError(f"GGUF verification failed: expected version 3, got {hdr['version']}")
        if hdr["tensor_count"] != export_res["tensor_count"]:
            raise RuntimeError(
                f"GGUF verification failed: tensor_count {hdr['tensor_count']} != {export_res['tensor_count']}"
            )
        if hdr["metadata"].get("general.file_type") != LLAMA_FTYPE_MOSTLY_Q4_0:
            raise RuntimeError(
                f"GGUF verification failed: general.file_type={hdr['metadata'].get('general.file_type')!r} "
                f"!= {LLAMA_FTYPE_MOSTLY_Q4_0}"
            )
        if hdr["metadata"].get("orrery.training.source_step") != int(pt_store.step):
            raise RuntimeError(
                f"GGUF verification failed: orrery.training.source_step="
                f"{hdr['metadata'].get('orrery.training.source_step')!r} != {int(pt_store.step)}"
            )

        tensors = hdr["tensors"].values()
        q4_count = sum(1 for t in tensors if t["type"] == GGML_TYPE_Q4_0)
        q8_count = sum(1 for t in tensors if t["type"] == GGML_TYPE_Q8_0)
        f32_count = sum(1 for t in tensors if t["type"] == GGML_TYPE_F32)

        receipt: dict[str, Any] = {
            "schema": "orrery_cpu_gguf_export_receipt_v1",
            "state_file": Path(resolved_state).name,
            "tokenizer_dir": Path(resolved_tok_dir).name,
            "output_file": Path(resolved_out_gguf).name,
            "step": int(pt_store.step),
            "tokens_seen": int(pt_store.tokens_seen),
            "run_id": pt_store.run_id,
            "tokenizer_sha256": tok_sha,
            "manifest_sha256": pt_store.manifest_sha256,
            "bos_token_id": int(hdr["metadata"]["tokenizer.ggml.bos_token_id"]),
            "eos_token_id": int(hdr["metadata"]["tokenizer.ggml.eos_token_id"]),
            "tensor_count": int(hdr["tensor_count"]),
            "kv_count": int(hdr["kv_count"]),
            "file_size_bytes": int(export_res["file_size_bytes"]),
            "q4_tensor_count": q4_count,
            "q8_tensor_count": q8_count,
            "f32_tensor_count": f32_count,
            "header_verified": True,
        }
        if chat_smoke_count is not None:
            receipt["chat_template_smoke_token_count"] = int(chat_smoke_count)
        if resolved_sonder_dir is not None:
            bundle_info = stage_sonder_model_dir_bundle(
                Path(resolved_out_gguf),
                Path(resolved_sonder_dir),
                allowed_root=Path(root_real),
                alias=safe_sonder_alias,
                step=int(pt_store.step),
                tokens_seen=int(pt_store.tokens_seen),
                run_id=pt_store.run_id,
                tokenizer_sha256=tok_sha,
                context_length=sonder_ctx_i,
                sonder_num_ctx=min(8192, sonder_ctx_i),
            )
            receipt["sonder_bundle"] = bundle_info
        _write_json_atomic_confined(receipt_path, receipt, root_pfx=root_pfx)
        return receipt


_CLI_PATH_REDACT_RE = re.compile(
    r"(?:(?<![A-Za-z])[A-Za-z]:[\\/][^\s'\"]*|\\\\[^\s'\"]+|(?<![A-Za-z0-9_:/])/(?:[^\s'\"]+))"
)


def _format_sanitized_verify_error(
    exc: BaseException,
    *,
    prefix: str = "Bundle verification failed",
) -> str:
    if isinstance(exc, RecursionError):
        return f"{prefix} (RecursionError): nesting depth exceeded"
    if isinstance(exc, OSError) and not isinstance(exc, FileNotFoundError):
        detail = exc.strerror or "OS error"
        return f"{prefix} ({type(exc).__name__}): {detail}"
    msg = str(exc) or type(exc).__name__
    msg = _CLI_PATH_REDACT_RE.sub("<path>", msg)
    msg = msg.replace("\r", " ").replace("\n", " ").strip()
    return f"{prefix} ({type(exc).__name__}): {msg[:240]}"


def main(argv: list[str] | None = None) -> int:
    install_process_no_mmap_hook()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--state", type=Path, default=None)
    p.add_argument("--tokenizer", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--allowed-root", type=Path, required=True)
    p.add_argument("--base-config", type=Path, default=None)
    p.add_argument("--role", choices=["auto", "chat", "base"], default="chat")
    p.add_argument("--name", type=str, default=None)
    p.add_argument("--no-configure-chat", action="store_true")
    p.add_argument("--write-sonder-model-dir", type=Path, default=None)
    p.add_argument("--verify-sonder-model-dir", type=Path, default=None)
    p.add_argument("--find-latest-checkpoint", type=Path, default=None)
    p.add_argument("--sonder-model-alias", type=str, default="orrery")
    p.add_argument("--sonder-context-length", type=int, default=16384)
    args = p.parse_args(argv)
    if args.verify_sonder_model_dir is not None:
        conflicts = [
            flag
            for flag, val in (
                ("--find-latest-checkpoint", args.find_latest_checkpoint),
                ("--state", args.state),
                ("--tokenizer", args.tokenizer),
                ("--out", args.out),
                ("--base-config", args.base_config),
                ("--write-sonder-model-dir", args.write_sonder_model_dir),
            )
            if val is not None
        ]
        if conflicts:
            p.error(f"--verify-sonder-model-dir cannot be combined with {', '.join(conflicts)}")
        try:
            report = verify_sonder_model_dir_bundle(
                args.verify_sonder_model_dir,
                allowed_root=args.allowed_root,
                alias=args.sonder_model_alias,
            )
            out_json = json.dumps(report, allow_nan=False)
        except (
            ValueError,
            FileNotFoundError,
            RuntimeError,
            OSError,
            tomllib.TOMLDecodeError,
            json.JSONDecodeError,
            RecursionError,
            OverflowError,
        ) as exc:
            print(_format_sanitized_verify_error(exc), file=sys.stderr)
            return 2
        print(out_json)
        return 0
    if args.find_latest_checkpoint is not None:
        conflicts = [
            flag
            for flag, val in (
                ("--verify-sonder-model-dir", args.verify_sonder_model_dir),
                ("--state", args.state),
                ("--tokenizer", args.tokenizer),
                ("--out", args.out),
                ("--base-config", args.base_config),
                ("--write-sonder-model-dir", args.write_sonder_model_dir),
            )
            if val is not None
        ]
        if conflicts:
            p.error(f"--find-latest-checkpoint cannot be combined with {', '.join(conflicts)}")
        try:
            report = find_latest_checkpoint_metadata(
                args.find_latest_checkpoint,
                allowed_root=args.allowed_root,
            )
            out_json = json.dumps(report, allow_nan=False)
        except (
            ValueError,
            FileNotFoundError,
            RuntimeError,
            OSError,
            zipfile.BadZipFile,
            zipfile.LargeZipFile,
            pickle.UnpicklingError,
            struct.error,
            EOFError,
            TypeError,
            KeyError,
            tomllib.TOMLDecodeError,
            json.JSONDecodeError,
            RecursionError,
            OverflowError,
        ) as exc:
            print(
                _format_sanitized_verify_error(exc, prefix="Checkpoint inspection failed"),
                file=sys.stderr,
            )
            return 2
        print(out_json)
        return 0
    missing = [
        flag
        for flag, val in (
            ("--state", args.state),
            ("--tokenizer", args.tokenizer),
            ("--out", args.out),
        )
        if val is None
    ]
    if missing:
        p.error(f"the following arguments are required: {', '.join(missing)}")
    try:
        receipt = export_checkpoint_to_cpu_gguf(
            args.state,
            args.tokenizer,
            args.out,
            allowed_root=args.allowed_root,
            configure_chat=not args.no_configure_chat,
            base_config_path=args.base_config,
            role=args.role,
            model_name=args.name,
            sonder_model_dir=args.write_sonder_model_dir,
            sonder_model_alias=args.sonder_model_alias,
            sonder_context_length=args.sonder_context_length,
        )
        out_json = json.dumps(receipt, allow_nan=False)
    except (
        ValueError,
        FileNotFoundError,
        RuntimeError,
        OSError,
        zipfile.BadZipFile,
        zipfile.LargeZipFile,
        pickle.UnpicklingError,
        struct.error,
        EOFError,
        TypeError,
        KeyError,
        tomllib.TOMLDecodeError,
        json.JSONDecodeError,
        RecursionError,
        OverflowError,
    ) as exc:
        print(
            _format_sanitized_verify_error(exc, prefix="Export failed"),
            file=sys.stderr,
        )
        return 2
    print(out_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
