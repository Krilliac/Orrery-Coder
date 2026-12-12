"""Read checkpoint metadata without reserving a writable view of every stored tensor.

Windows charges copy-on-write mappings against commit even for untouched optimizer data.
The bounded reader uses PyTorch's FakeTensor checkpoint offsets, then reads only requested
tensor values. Returned tensors own their storage. It never changes checkpoint bytes.
"""
from __future__ import annotations

import contextlib
import itertools
import os
from pathlib import Path
import re
import struct
import sys
import threading
from typing import Any, Callable, Iterator
import zipfile

import torch


class CheckpointFormatError(ValueError):
    """The archive or tensor cannot be read with the bounded reader's guarantees."""


def _identity(stream: Any) -> tuple[int, int, int, int, int]:
    st = os.fstat(stream.fileno())
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _storage_records(stream: Any) -> dict[int, int]:
    """Return absolute storage-data offsets and byte lengths from the same open archive."""
    total = os.fstat(stream.fileno()).st_size
    records: dict[int, int] = {}
    with zipfile.ZipFile(stream) as archive:
        members = archive.infolist()
        data = [info for info in members if re.fullmatch(r"[^/]+/data/[0-9]+", info.filename)]
        if not data:
            raise CheckpointFormatError("checkpoint has no uncompressed PyTorch storage records")
        roots = {info.filename.split("/", 1)[0] for info in data}
        if len(roots) != 1:
            raise CheckpointFormatError("checkpoint contains several storage roots")
        order_names = [info for info in members if info.filename == next(iter(roots)) + "/byteorder"]
        if len(order_names) != 1 or order_names[0].file_size > 16:
            raise CheckpointFormatError("checkpoint has no unique, bounded byteorder record")
        if archive.read(order_names[0]).decode("ascii") != sys.byteorder:
            raise CheckpointFormatError("checkpoint byte order differs from this machine")
        for info in data:
            if info.compress_type != zipfile.ZIP_STORED or info.flag_bits & 1:
                raise CheckpointFormatError("compressed or encrypted tensor storage is unsupported")
            stream.seek(info.header_offset)
            header = stream.read(30)
            if len(header) != 30 or header[:4] != b"PK\x03\x04":
                raise CheckpointFormatError("invalid tensor storage local header")
            name_size, extra_size = struct.unpack_from("<HH", header, 26)
            offset = info.header_offset + 30 + name_size + extra_size
            if offset < 0 or info.file_size < 0 or offset + info.file_size > total or offset in records:
                raise CheckpointFormatError("tensor storage extends outside the checkpoint")
            records[offset] = info.file_size
    stream.seek(0)
    return records


@contextlib.contextmanager
def open_state(
    path: str | os.PathLike[str], *, bounded: bool | None = None
) -> Iterator[tuple[dict[str, Any], Callable[[torch.Tensor], torch.Tensor]]]:
    """Yield checkpoint metadata and a function which reads a tensor's values.

    The context owns one read-only file handle. Calls to materialize are serialized and
    are valid only while the context is open. Bounded reads return independent CPU storage
    which remains valid after exit, including aliases and tensor views. The caller owns
    returned values and controls their lifetime. No cache grows as tensors are requested.

    On Windows the default metadata contains FakeTensors. Read their shape and dtype,
    then call materialize before value operations. Other platforms retain the existing
    read-only-use mmap loading path unless bounded=True is explicitly selected.
    """
    use_bounded = os.name == "nt" if bounded is None else bounded
    if not isinstance(use_bounded, bool):
        raise TypeError("bounded must be a bool or None")
    source = Path(path)
    lock = threading.RLock()
    active = True
    if not use_bounded:
        state = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
        if not isinstance(state, dict):
            raise CheckpointFormatError("checkpoint root is not a dictionary")

        def identity(tensor: torch.Tensor) -> torch.Tensor:
            with lock:
                if not active:
                    raise RuntimeError("checkpoint reader is closed")
                if not isinstance(tensor, torch.Tensor):
                    raise TypeError("materialize expects a tensor")
                return tensor

        try:
            yield state, identity
        finally:
            with lock:
                active = False
        return

    from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

    with source.open("rb") as stream:
        original = _identity(stream)
        records = _storage_records(stream)
        try:
            with FakeTensorMode():
                state = torch.load(stream, map_location="cpu", weights_only=True, mmap=False)
        except Exception as exc:
            raise CheckpointFormatError(f"cannot inspect checkpoint metadata: {type(exc).__name__}") from exc
        if not isinstance(state, dict):
            raise CheckpointFormatError("checkpoint root is not a dictionary")
        if _identity(stream) != original:
            raise CheckpointFormatError("checkpoint changed while its metadata was read")
        # A FakeTensor from another reader can have identical offsets. Admit only
        # storages encountered in this checkpoint, including ordinary derived views.
        storages: set[int] = set()
        visited: set[int] = set()

        def register(value: Any) -> None:
            if id(value) in visited:
                return
            visited.add(id(value))
            if isinstance(value, FakeTensor) and value.layout == torch.strided:
                storages.add(value.untyped_storage()._cdata)
            elif isinstance(value, dict):
                for item in value.values():
                    register(item)
            elif isinstance(value, (tuple, list)):
                for item in value:
                    register(item)

        register(state)

        def materialize(tensor: torch.Tensor) -> torch.Tensor:
            """Read dense strided values with memory proportional to the requested tensor.

            Iteration follows storage stride order. Contiguous trailing dimensions are
            read together. A transposed matrix therefore needs one sequential read,
            while stepped views need one read per noncontiguous run. No shared storage
            or writable mapping of the source escapes this function.
            """
            with lock:
                if not active:
                    raise RuntimeError("checkpoint reader is closed")
                if not isinstance(tensor, torch.Tensor):
                    raise TypeError("materialize expects a tensor")
                if not isinstance(tensor, FakeTensor):
                    raise CheckpointFormatError("tensor is not checkpoint metadata from the bounded reader")
                if tensor.layout != torch.strided or tensor.is_quantized or tensor.is_conj() or tensor.is_neg():
                    raise CheckpointFormatError("only unquantized, unconjugated strided tensors are supported")
                shape, strides = tuple(tensor.shape), tuple(tensor.stride())
                if any(type(n) is not int or n < 0 for n in (*shape, *strides)):
                    raise CheckpointFormatError("symbolic or negative tensor dimensions and strides are unsupported")
                storage = tensor.untyped_storage()
                if storage._cdata not in storages:
                    raise CheckpointFormatError("tensor storage belongs to a different checkpoint reader")
                offset = getattr(storage, "_checkpoint_offset", None)
                length = records.get(offset) if type(offset) is int else None
                itemsize = tensor.element_size()
                start = tensor.storage_offset()
                if (length is None or type(start) is not int or start < 0
                        or storage.nbytes() != length or length % itemsize):
                    raise CheckpointFormatError("tensor storage offset or length is invalid")
                if _identity(stream) != original:
                    raise CheckpointFormatError("checkpoint changed since metadata was read")
                count = tensor.numel()
                last = start + sum((n - 1) * stride for n, stride in zip(shape, strides)) if count else start
                if start * itemsize > length or (count and (last + 1) * itemsize > length):
                    raise CheckpointFormatError("tensor view extends outside its stored data")
                if not count:
                    return torch.empty(shape, dtype=tensor.dtype, device="cpu")
                axes = sorted(range(len(shape)), key=lambda axis: strides[axis], reverse=True)
                physical_shape = tuple(shape[axis] for axis in axes)
                physical_strides = tuple(strides[axis] for axis in axes)
                run = 1
                split = len(shape)
                while split and (physical_shape[split - 1] == 1 or physical_strides[split - 1] == run):
                    split -= 1
                    run *= physical_shape[split]
                result = torch.empty(count, dtype=tensor.dtype, device="cpu")
                raw = memoryview(result.view(torch.uint8).numpy())
                written = 0
                for indices in itertools.product(*(range(n) for n in physical_shape[:split])):
                    location = start + sum(i * stride for i, stride in zip(indices, physical_strides))
                    stream.seek(offset + location * itemsize)
                    target = raw[written : written + run * itemsize]
                    done = 0
                    while done < len(target):
                        read = stream.readinto(target[done:])
                        if not read:
                            raise CheckpointFormatError("checkpoint ended inside tensor data")
                        done += read
                    written += len(target)
                if written != count * itemsize or _identity(stream) != original:
                    raise CheckpointFormatError("checkpoint changed while tensor data was read")
                inverse = tuple(axes.index(axis) for axis in range(len(shape)))
                return result.reshape(physical_shape).permute(inverse)

        try:
            yield state, materialize
        finally:
            with lock:
                active = False
