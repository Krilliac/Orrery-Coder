"""Hand a cloud relay's training back to the local Asymmetric DiLoCo coordinator run.

The Stage 1 cloud relay (``orrery-zero/hf_cloud/orrery_cloud_train.py`` driven by ``cloud_relay/`` scripts in the run
directory) continues a local DiLoCo run on one cloud GPU: it starts from an HF export of the local hand-off state
(``cloud_relay/handoff_receipt.json``) and writes ordinary ``train_lm`` training states (``training_state.pt``) whose
``tokens_seen`` counts cloud tokens only. This module turns such a cloud state (or, weights only, a cloud HF export)
into a state the local coordinator resumes with ``--resume-state`` (or ``latest``):

* model weights: the cloud's, byte for byte (an HF export is re-fused, re-tied and cast to the local dtypes);
* global schedule position: ``diloco_coordinator_state.global_tokens_seen = handoff global tokens + cloud tokens``;
* DiLoCo outer state: outer Nesterov momentum zeroed, INT4 pull error feedback cleared, no round anchor (the
  coordinator re-anchors on the loaded weights), version bumped by one so no pre-hand-back delta can apply;
* inner optimizer (Muon/NorMuon + AdamW): the cloud's moments when the optimizer and its parameter grouping are
  identical to the local run's, else a fresh (empty) state;
* data: the local hand-off parent's loader state (the cloud loader read another manifest and is not carried);
* step: ``local hand-off step + cloud step``; ``tokens_seen``: local hand-off tokens + cloud tokens.

It also provides the torch-free pieces ``train_lm`` uses at start-up: ``read_state_header`` (a state file's pickled
metadata without its tensors) and ``cloud_ahead_refusal`` (the guard against resuming a local state that the cloud
relay has already trained past).

Usage (read-only on the run directory unless ``--write-latest``)::

    python -m orrery.handback_cloud_to_local --run-dir <run> --cloud-state <training_state.pt> --out-dir <dir>
    python -m orrery.handback_cloud_to_local --run-dir <run> --cloud-hf-dir <export/hf> --cloud-tokens N --out-dir <dir>

Threading: none; every function is synchronous and keeps no global state. Memory: the cloud state is copied record by
record (the largest record, about 270 MB for the 1B embedding, is the peak), never loaded whole.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import pickle
import re
import secrets
import shutil
import struct
import sys
import warnings
import zipfile
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, BinaryIO, Iterator

HANDBACK_RECEIPT_SCHEMA = "orrery-cloud-to-local-handback-v1"
HANDBACK_STATE_NAME = "milestone-cloud-handback.pt"
HANDBACK_RECEIPT_NAME = "handback_receipt.json"
CLOUD_RELAY_DIRNAME = "cloud_relay"
HANDOFF_RECEIPT_NAME = "handoff_receipt.json"
CHAIN_LOG_NAME = "chain_log.jsonl"


# ----------------------------------------------------------------------------------------------------------------
# Reading a state file's pickle header without loading (or trusting) its tensors
# ----------------------------------------------------------------------------------------------------------------

_STORAGE_DTYPES = {
    "FloatStorage": "float32",
    "DoubleStorage": "float64",
    "HalfStorage": "float16",
    "BFloat16Storage": "bfloat16",
    "LongStorage": "int64",
    "IntStorage": "int32",
    "ShortStorage": "int16",
    "CharStorage": "int8",
    "ByteStorage": "uint8",
    "BoolStorage": "bool",
    "UntypedStorage": "uint8",
}
_DTYPE_BYTES = {
    "float32": 4, "float64": 8, "float16": 2, "bfloat16": 2, "int64": 8, "int32": 4, "int16": 2, "int8": 1,
    "uint8": 1, "bool": 1,
}


# Coordinator state keys not carried through a hand-back (trajectory state of the pre-cloud leg).
_HANDBACK_DROPPED_COORD_KEYS = frozenset(
    {"momentum", "outer_ef", "round_anchor", "main_ps_last", "main_ps_tensor_last", "delta_gate_reject_streak"}
)


class StorageStub:
    """One storage record of a pickled state: its torch storage type name, element count and record key."""

    __slots__ = ("type_name", "numel", "key")

    def __init__(self, type_name: str, numel: int, key: str) -> None:
        self.type_name = type_name
        self.numel = int(numel)
        self.key = key

    @property
    def dtype(self) -> str:
        return _STORAGE_DTYPES.get(self.type_name, self.type_name)

    @property
    def nbytes(self) -> int:
        return self.numel * _DTYPE_BYTES.get(self.dtype, 1)


class TensorStub:
    """Shape, stride, dtype and storage of a tensor in a pickled state, without its data. Immutable by convention."""

    __slots__ = ("storage", "storage_offset", "shape", "stride")

    def __init__(self, storage: StorageStub, storage_offset: int, shape: Any, stride: Any) -> None:
        self.storage = storage
        self.storage_offset = int(storage_offset)
        self.shape = tuple(int(s) for s in shape)
        self.stride = tuple(int(s) for s in stride) if stride is not None else None

    @property
    def dtype(self) -> str:
        return self.storage.dtype

    @property
    def numel(self) -> int:
        return math.prod(self.shape)

    @property
    def nbytes(self) -> int:
        return self.numel * _DTYPE_BYTES.get(self.dtype, 1)

    def __repr__(self) -> str:
        return f"TensorStub({self.dtype}, {list(self.shape)})"


class OpaqueGlobal:
    """Stands in for any pickled global other than the few the header reader understands (never imported)."""

    qualname = "?"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.args = args
        self.kwargs = kwargs
        self.state: Any = None

    def __setstate__(self, state: Any) -> None:
        self.state = state

    def __call__(self, *args: Any, **kwargs: Any) -> "OpaqueGlobal":
        return type(self)(*args, **kwargs)

    def __repr__(self) -> str:
        return f"<{self.qualname}>"


def _rebuild_tensor_stub(storage: Any, storage_offset: int, size: Any, stride: Any = None, *_rest: Any) -> Any:
    if isinstance(storage, StorageStub):
        return TensorStub(storage, int(storage_offset), tuple(size), stride)
    return OpaqueGlobal(storage, storage_offset, size)


def _rebuild_parameter_stub(data: Any, *_rest: Any) -> Any:
    return data


class _HeaderUnpickler(pickle.Unpickler):
    """Unpickles a torch state's ``data.pkl`` with every global replaced by an inert stand-in.

    Security: ``find_class`` never imports or returns anything named by the file except ``collections.OrderedDict``
    (and ``tuple`` for ``torch.Size``);
    every other global becomes an ``OpaqueGlobal`` subclass that only records its arguments, so a crafted file cannot
    run code through this reader. Tensors become ``TensorStub`` (dtype, shape, storage key), with no data read.
    """

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        if (module, name) == ("torch", "Size"):
            return tuple  # a tuple subclass; torch.save writes plain tuples, other writers may not
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return _rebuild_tensor_stub
        if module == "torch._utils" and name == "_rebuild_parameter":
            return _rebuild_parameter_stub
        return type(f"Opaque_{name}", (OpaqueGlobal,), {"qualname": f"{module}.{name}"})

    def persistent_load(self, pid: Any) -> Any:
        if isinstance(pid, tuple) and len(pid) >= 5 and pid[0] == "storage":
            storage_type = pid[1]
            type_name = getattr(storage_type, "qualname", str(storage_type)).rsplit(".", 1)[-1]
            return StorageStub(type_name, int(pid[4]), str(pid[2]))
        return OpaqueGlobal(pid)


def _pickle_stream_from_partial_zip(fh: BinaryIO) -> BinaryIO:
    """Position ``fh`` at the ``data.pkl`` bytes of a torch zip using its first local file header.

    ``torch.save`` writes ``<archive>/data.pkl`` first, stored uncompressed, so the pickle starts right after that
    header and the unpickler stops at its STOP opcode: this works on a truncated (still downloading) file.
    """
    head = fh.read(30)
    if len(head) < 30 or head[:4] != b"PK\x03\x04":
        raise ValueError("not a zip file (no local file header at offset 0)")
    (_sig, _ver, _flags, method, _t, _d, _crc, _csize, _usize, nlen, xlen) = struct.unpack("<IHHHHHIIIHH", head)
    name = fh.read(nlen).decode("utf-8", "replace")
    fh.read(xlen)
    if method != 0:
        raise ValueError(f"first member {name!r} is compressed (method {method}); not a torch state file")
    if not name.endswith("data.pkl"):
        raise ValueError(f"first member is {name!r}, not data.pkl")
    return fh


def read_state_header(path: str | Path, *, allow_partial: bool = False) -> dict[str, Any]:
    """The pickled top-level dict of a ``torch.save`` state file with tensors as ``TensorStub``. Read-only.

    Reads only the ``data.pkl`` member (kilobytes to a few MB), never tensor data, so it is cheap on a 10 GB state.
    ``allow_partial`` reads the member from the first local file header instead of the zip directory, which also
    works on a truncated file. Raises ``ValueError`` (not a torch zip state) or ``OSError``.
    """
    p = Path(path)
    with p.open("rb") as fh:
        if allow_partial:
            obj = _HeaderUnpickler(_pickle_stream_from_partial_zip(fh)).load()
        else:
            try:
                zf = zipfile.ZipFile(fh)
            except zipfile.BadZipFile as exc:
                raise ValueError(f"{p} is not a zip-format torch state ({exc})") from exc
            with zf:
                names = [n for n in zf.namelist() if n.endswith("/data.pkl") or n == "data.pkl"]
                if len(names) != 1:
                    raise ValueError(f"{p} is not a torch zip state (data.pkl members: {names})")
                with zf.open(names[0]) as member:
                    obj = _HeaderUnpickler(io.BufferedReader(member)).load()  # type: ignore[arg-type]
    if not isinstance(obj, dict):
        raise ValueError(f"{p}: expected a dict at the top of the state, got {type(obj).__name__}")
    return obj


def state_schedule_position(header: dict[str, Any]) -> tuple[int, str]:
    """``(global token position, source)`` a resumed run would continue its LR schedule from.

    A DiLoCo coordinator state continues at ``global_tokens_seen`` plus the tokens of its unfinished round; a worker
    state at the global count it last pulled; any other state at its own ``tokens_seen``.
    """
    try:
        extra = header.get("extra") if isinstance(header.get("extra"), dict) else {}
        coord = extra.get("diloco_coordinator_state")
        if isinstance(coord, dict) and "global_tokens_seen" in coord:
            return int(coord["global_tokens_seen"]) + int(extra.get("diloco_round_tokens") or 0), "diloco_coordinator_state"
        wst = extra.get("diloco_worker_state")
        if isinstance(wst, dict) and "global_tokens_seen" in wst:
            return int(wst["global_tokens_seen"]), "diloco_worker_state"
        return int(header.get("tokens_seen") or 0), "tokens_seen"
    except (TypeError, KeyError, ValueError, AttributeError) as exc:  # a malformed header: a refusal, not a crash
        raise ValueError(f"cannot read the schedule position from the state header: {type(exc).__name__}: {exc}") from exc


# ----------------------------------------------------------------------------------------------------------------
# Guard: refuse to resume a local state that the cloud relay has already trained past
# ----------------------------------------------------------------------------------------------------------------


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _cloud_tokens_per_step(relay: Path) -> tuple[int | None, str | None]:
    """Tokens per cloud optimizer step from the relay's run fingerprint (or ``active_relay.json``), if recorded."""
    for rel in ("_chain_meta/latest.json", "_meta_cache/latest.json"):
        p = relay / rel
        try:
            fp = (_read_json(p) or {}).get("run_fingerprint") or {}
            bs, ga, sl = fp.get("batch_size"), fp.get("grad_accum"), fp.get("seq_len")
            if all(isinstance(v, int) and v > 0 for v in (bs, ga, sl)):
                return int(bs) * int(ga) * int(sl), str(p)
        except (OSError, ValueError, AttributeError):
            continue
    p = relay / "active_relay.json"
    try:
        tps = (_read_json(p) or {}).get("tokens_per_step")
        if isinstance(tps, int) and tps > 0:
            return int(tps), str(p)
    except (OSError, ValueError, AttributeError):
        pass
    return None, None


def cloud_relay_evidence(run_dir: str | Path) -> dict[str, Any] | None:
    """What the run directory records about cloud training after the local hand-off, or None without a hand-off.

    Sources (all read-only): ``cloud_relay/handoff_receipt.json`` (required: the hand-off's global tokens and step),
    ``burst_verified`` events in ``cloud_relay/chain_log.jsonl`` (cloud step reached by a verified burst; its global
    tokens are ``handoff + new_step * tokens_per_step``, with tokens per step from the relay's run fingerprint, or
    ``handoff + new_step`` as a lower bound when no fingerprint is recorded) and the mirrored cloud checkpoints'
    ``cloud_relay/checkpoints/*/meta.json`` (``global_tokens``). Raises ``ValueError`` when the hand-off receipt exists
    but cannot be read: the guard must not pass because its evidence is unreadable.
    """
    relay = Path(run_dir) / CLOUD_RELAY_DIRNAME
    receipt_path = relay / HANDOFF_RECEIPT_NAME
    if not receipt_path.is_file():
        return None
    try:
        receipt = _read_json(receipt_path)
        handoff_global = int(receipt["global_tokens"])
        handoff_step = int(receipt["step"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"{receipt_path} exists but cannot be read ({type(exc).__name__}: {exc})") from exc
    tps, tps_source = _cloud_tokens_per_step(relay)
    bursts: list[dict[str, Any]] = []
    bad_lines = 0
    chain_log = relay / CHAIN_LOG_NAME
    if chain_log.is_file():
        for raw in chain_log.read_text(encoding="utf-8", errors="replace").splitlines():
            if not raw.strip():
                continue
            try:
                rec = json.loads(raw)
            except ValueError:
                bad_lines += 1
                continue
            if not isinstance(rec, dict) or rec.get("event") != "burst_verified":
                continue
            try:
                new_step = int(rec.get("new_step"))
            except (TypeError, ValueError):
                bad_lines += 1
                continue
            if new_step <= 0:
                continue
            bursts.append(
                {
                    "burst": rec.get("burst"),
                    "job_id": rec.get("job_id"),
                    "cloud_step": new_step,
                    "global_tokens": handoff_global + new_step * (tps if tps else 1),
                    "global_tokens_exact": tps is not None,
                    "time_utc": rec.get("time_utc"),
                }
            )
    metas: list[dict[str, Any]] = []
    ckpt_root = relay / "checkpoints"
    if ckpt_root.is_dir():
        for meta_path in sorted(ckpt_root.glob("*/meta.json")):
            try:
                meta = _read_json(meta_path)
                g = int(meta["global_tokens"])
            except (OSError, ValueError, KeyError, TypeError):
                continue
            metas.append({"path": str(meta_path), "cloud_step": meta.get("cloud_step"), "global_tokens": g})
    candidates = [(b["global_tokens"], f"chain_log burst {b['burst']} (cloud step {b['cloud_step']})") for b in bursts]
    candidates += [(m["global_tokens"], f"checkpoint meta {m['path']}") for m in metas]
    best = max(candidates, default=(None, None), key=lambda c: c[0] if c[0] is not None else -1)
    return {
        "handoff_receipt": str(receipt_path),
        "handoff_global_tokens": handoff_global,
        "handoff_step": handoff_step,
        "cloud_tokens_per_step": tps,
        "cloud_tokens_per_step_source": tps_source,
        "verified_bursts": bursts,
        "checkpoint_metas": metas,
        "unreadable_chain_log_lines": bad_lines,
        "max_cloud_global_tokens": best[0],
        "max_cloud_source": best[1],
    }


def cloud_ahead_refusal(run_dir: str | Path, resume_global_tokens: int, *, resume_label: str) -> str | None:
    """A refusal message when the cloud relay of ``run_dir`` trained past ``resume_global_tokens``, else None.

    Resuming the local run there would silently drop the cloud's training: hand it back first
    (``python -m orrery.handback_cloud_to_local``) or pass ``--ignore-cloud-ahead`` to accept the loss.
    """
    ev = cloud_relay_evidence(run_dir)
    if ev is None or ev["max_cloud_global_tokens"] is None:
        return None
    cloud_g = int(ev["max_cloud_global_tokens"])
    if cloud_g <= int(resume_global_tokens):
        return None
    return (
        f"Refusing to resume {resume_label} at global token {int(resume_global_tokens):,}: the cloud relay of this run "
        f"has trained to about {cloud_g:,} global tokens ({ev['max_cloud_source']}; hand-off at "
        f"{ev['handoff_global_tokens']:,} tokens, step {ev['handoff_step']}, per {ev['handoff_receipt']}). Resuming "
        f"here would silently discard {cloud_g - int(resume_global_tokens):,} tokens of cloud training. Convert the "
        f"newest cloud state with `python -m orrery.handback_cloud_to_local` and resume from its output, or pass "
        f"--ignore-cloud-ahead to resume here anyway."
    )


# ----------------------------------------------------------------------------------------------------------------
# Writing a torch-loadable state whose tensor records are copied from other state files (constant memory)
# ----------------------------------------------------------------------------------------------------------------


class SourceTensor:
    """A tensor of the output whose storage bytes are copied verbatim from a record of a source torch zip."""

    __slots__ = ("source", "stub")

    def __init__(self, source: "_ZipSource", stub: TensorStub) -> None:
        self.source = source
        self.stub = stub


class _SourceStorage:
    __slots__ = ("source", "stub")

    def __init__(self, source: "_ZipSource", stub: StorageStub) -> None:
        self.source = source
        self.stub = stub


class _ZipSource:
    """Read access to the storage records of one torch zip state. Owns an open ``ZipFile``; call ``close``."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._zf = zipfile.ZipFile(self.path)
        self._records: dict[str, str] = {}
        prefix: str | None = None
        for name in self._zf.namelist():
            if name.endswith("/data.pkl"):
                prefix = name[: -len("data.pkl")]
        if prefix is None:
            raise ValueError(f"{self.path} is not a torch zip state (no data.pkl)")
        for name in self._zf.namelist():
            if name.startswith(prefix + "data/"):
                self._records[name[len(prefix) + len("data/"):]] = name
        byteorder = prefix + "byteorder"
        if byteorder in self._zf.namelist() and self._zf.read(byteorder).decode() != "little":
            raise ValueError(f"{self.path} was written big-endian; only little-endian states are supported")

    def read_record(self, key: str) -> bytes:
        name = self._records.get(key)
        if name is None:
            raise ValueError(f"{self.path} has no storage record data/{key} (truncated or not the expected file)")
        return self._zf.read(name)  # zipfile verifies the member CRC-32 at the end of the read

    def close(self) -> None:
        self._zf.close()


class _OutputPickler(pickle.Pickler):
    """Pickles a state payload the way ``torch.save`` does, mapping each storage to the next numeric record key.

    ``SourceTensor`` becomes ``torch._utils._rebuild_tensor_v2`` over a storage copied from its source zip; real torch
    tensors pickle as usual. Header stand-ins (``TensorStub``, ``OpaqueGlobal``) are refused, so nothing read only as a
    header is ever written as if it were data.
    """

    def __init__(self, file: BinaryIO, plan: "_RecordPlan") -> None:
        super().__init__(file, protocol=2)
        self._plan = plan

    def reducer_override(self, obj: Any) -> Any:
        import torch

        if isinstance(obj, SourceTensor):
            s = obj.stub
            stride = s.stride if s.stride is not None else _contiguous_stride(s.shape)
            return (
                torch._utils._rebuild_tensor_v2,
                (_SourceStorage(obj.source, s.storage), s.storage_offset, tuple(s.shape), stride, False, OrderedDict()),
            )
        if isinstance(obj, (TensorStub, StorageStub, OpaqueGlobal)):
            raise TypeError(f"refusing to write a header-only stand-in {obj!r} into a state file")
        return NotImplemented

    def persistent_id(self, obj: Any) -> Any:
        import torch

        if isinstance(obj, _SourceStorage):
            key = self._plan.key_for(("src", str(obj.source.path), obj.stub.key), obj)
            return ("storage", getattr(torch, obj.stub.type_name), key, "cpu", obj.stub.numel)
        if isinstance(obj, torch.storage.TypedStorage):
            untyped = obj._untyped_storage
            if untyped.device.type != "cpu":
                raise ValueError("the hand-back writer only writes CPU tensors")
            key = self._plan.key_for(("mem", untyped._cdata), untyped)
            return ("storage", getattr(torch, obj._pickle_storage_type()), key, "cpu", obj._size())
        if isinstance(obj, torch.UntypedStorage):
            if obj.device.type != "cpu":
                raise ValueError("the hand-back writer only writes CPU tensors")
            key = self._plan.key_for(("mem", obj._cdata), obj)
            return ("storage", torch.UntypedStorage, key, "cpu", obj.nbytes())
        return None


def _contiguous_stride(shape: tuple[int, ...]) -> tuple[int, ...]:
    stride: list[int] = []
    acc = 1
    for dim in reversed(shape):
        stride.append(acc)
        acc *= max(1, dim)
    return tuple(reversed(stride))


class _RecordPlan:
    """Numeric record keys in first-use order (as ``torch.save``) and what each record's bytes come from."""

    def __init__(self) -> None:
        self._keys: dict[Any, str] = {}
        self.order: list[tuple[str, Any]] = []

    def key_for(self, ident: Any, payload: Any) -> str:
        key = self._keys.get(ident)
        if key is None:
            key = str(len(self._keys))
            self._keys[ident] = key
            self.order.append((key, payload))
        return key


def write_state_file(path: Path, payload: dict[str, Any], *, on_record: Any = None) -> dict[str, Any]:
    """Write ``payload`` as a ``torch.load``-compatible zip at ``path`` (temp file, fsync, atomic rename).

    Record layout follows ``torch.serialization._save`` of the installed torch (``data.pkl``, ``.format_version``,
    ``.storage_alignment`` when this torch writes it, ``byteorder``, then ``data/<key>`` in key order). ``on_record``
    is called as ``on_record(key, source_payload, bytes_or_storage)`` for every storage written (used for checks).
    Returns ``{"records": n, "bytes": size}``.
    """
    import torch
    import torch.serialization as ts

    plan = _RecordPlan()
    buf = io.BytesIO()
    _OutputPickler(buf, plan).dump(payload)
    data_pkl = buf.getvalue()
    tmp = path.with_name(f"{path.name}.{os.getpid()}-{secrets.token_hex(4)}.tmp")
    try:
        with ts._open_zipfile_writer(str(tmp)) as writer:  # the PyTorchFileWriter; end-of-file record on exit
            writer.write_record("data.pkl", data_pkl, len(data_pkl))
            if hasattr(ts, "_get_storage_alignment"):
                writer.write_record(".format_version", "1", len("1"))
                alignment = str(ts._get_storage_alignment())
                writer.write_record(".storage_alignment", alignment, len(alignment))
            writer.write_record("byteorder", sys.byteorder, len(sys.byteorder))
            for key, src in plan.order:
                if isinstance(src, _SourceStorage):
                    data = src.source.read_record(src.stub.key)
                    if len(data) != src.stub.nbytes:
                        raise ValueError(
                            f"{src.source.path} record data/{src.stub.key} holds {len(data)} bytes, "
                            f"expected {src.stub.nbytes} ({src.stub.type_name} x {src.stub.numel})"
                        )
                    if on_record is not None:
                        on_record(key, src, data)
                    writer.write_record(f"data/{key}", data, len(data))
                    del data
                else:
                    storage = src
                    if on_record is not None:
                        on_record(key, src, storage)
                    writer.write_record(f"data/{key}", storage, storage.nbytes())
        with tmp.open("rb+") as f:
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    return {"records": len(plan.order), "bytes": path.stat().st_size}


# ----------------------------------------------------------------------------------------------------------------
# Conversion
# ----------------------------------------------------------------------------------------------------------------


class HandbackError(ValueError):
    """The inputs cannot be handed back as asked (mismatched model, lineage, or unusable files)."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256(path: Path) -> str:
    from orrery.data_pipeline import compute_file_sha256

    return compute_file_sha256(path)


def _iter_tensors(obj: Any) -> Iterator[Any]:
    if isinstance(obj, (TensorStub, SourceTensor)):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _iter_tensors(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _iter_tensors(v)


def _find_opaque(obj: Any, path: str = "") -> list[str]:
    found: list[str] = []
    if isinstance(obj, OpaqueGlobal):
        found.append(f"{path or '<root>'}: {obj.qualname}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            found.extend(_find_opaque(v, f"{path}.{k}" if path else str(k)))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            found.extend(_find_opaque(v, f"{path}[{i}]"))
    return found


def _wrap_source(obj: Any, source: _ZipSource) -> Any:
    """``obj`` with every ``TensorStub`` replaced by a ``SourceTensor`` reading from ``source`` (containers copied)."""
    if isinstance(obj, TensorStub):
        return SourceTensor(source, obj)
    if isinstance(obj, OrderedDict):
        return OrderedDict((k, _wrap_source(v, source)) for k, v in obj.items())
    if isinstance(obj, dict):
        return {k: _wrap_source(v, source) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_wrap_source(v, source) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_wrap_source(v, source) for v in obj)
    return obj


def _tie_groups(model: dict[str, Any]) -> list[tuple[str, ...]]:
    """Names that share one storage record (tied weights such as ``lm_head.weight`` / the embedding), sorted."""
    by_key: dict[str, list[str]] = {}
    for name, t in model.items():
        if isinstance(t, TensorStub):
            by_key.setdefault(t.storage.key, []).append(name)
    return sorted(tuple(sorted(names)) for names in by_key.values() if len(names) > 1)


def find_handoff_parent(run_dir: Path, handoff: dict[str, Any]) -> Path:
    """The local state the cloud relay started from: ``handoff_receipt.state_file`` inside ``runs/*/``.

    Exactly one file of that name whose coordinator global tokens equal the receipt's is accepted.
    """
    name = str(handoff.get("state_file") or "")
    if not name or "/" in name or "\\" in name:
        raise HandbackError(f"hand-off receipt names no plain state file ({name!r}); pass --local-state")
    matches = sorted((run_dir / "runs").glob(f"*/{name}"))
    good = []
    for m in matches:
        try:
            pos, _src = state_schedule_position(read_state_header(m))
        except (OSError, ValueError):
            continue
        if pos == int(handoff["global_tokens"]):
            good.append(m)
    if len(good) != 1:
        raise HandbackError(
            f"expected exactly one {name} under {run_dir / 'runs'} at the hand-off's {int(handoff['global_tokens']):,} "
            f"global tokens, found {len(good)} (of {len(matches)} with that name); pass --local-state"
        )
    return good[0]


def _compare_architecture(local_rc: dict[str, Any], cloud_rc: dict[str, Any]) -> list[str]:
    diffs: list[str] = []
    for section in ("architecture", "model_config"):
        a, b = local_rc.get(section), cloud_rc.get(section)
        if not isinstance(a, dict) or not isinstance(b, dict):
            diffs.append(f"{section}: missing in {'local' if not isinstance(a, dict) else 'cloud'} run_config")
            continue
        for k in sorted(set(a) | set(b)):
            if a.get(k) != b.get(k):
                diffs.append(f"{section}.{k}: local={a.get(k)!r} cloud={b.get(k)!r}")
    if local_rc.get("fused_projections") != cloud_rc.get("fused_projections"):
        diffs.append(
            f"fused_projections: local={local_rc.get('fused_projections')!r} cloud={cloud_rc.get('fused_projections')!r}"
        )
    return diffs


def optimizer_carry_check(
    local_opt: dict[str, Any],
    cloud_opt: dict[str, Any],
    local_model: dict[str, Any] | None = None,
    cloud_model: dict[str, Any] | None = None,
) -> list[str]:
    """Reasons the cloud inner optimizer state cannot be installed as the local one (empty list: it can).

    Optimizer state is keyed by parameter index (``named_parameters`` order), not by name, so the two models must
    list their parameters in the same order: ``local_model`` / ``cloud_model`` (the ``model_state_dict`` headers, in
    saved order) must have identical key lists and identical shapes index by index. A permutation of two same-shape
    parameters would otherwise pass every shape check and silently swap their moments. Also requires the same update
    rule (``optimizer_options``), the same parameter groups (count, ``use_muon``, parameter indices) and, for every
    parameter, the same state entries with the same shapes and dtypes.
    """
    reasons: list[str] = []
    if local_model is not None and cloud_model is not None:
        lk, ck = list(local_model), list(cloud_model)
        if lk != ck:
            first = next((i for i, (a, b) in enumerate(zip(lk, ck)) if a != b), min(len(lk), len(ck)))
            reasons.append(
                f"parameter order differs from index {first}: local {lk[first:first + 2]} cloud {ck[first:first + 2]} "
                "(optimizer state is keyed by index, so the moments would land on the wrong parameters)"
            )
        else:
            for i, k in enumerate(lk):
                a, b = local_model[k], cloud_model[k]
                if getattr(a, "shape", None) != getattr(b, "shape", None):
                    reasons.append(f"parameter {i} ({k}): local shape {getattr(a, 'shape', None)} cloud {getattr(b, 'shape', None)}")
                    break
    lo, co = local_opt.get("optimizer_options"), cloud_opt.get("optimizer_options")
    if lo != co:
        reasons.append(f"optimizer_options differ: local={lo!r} cloud={co!r}")
    lg, cg = local_opt.get("param_groups") or [], cloud_opt.get("param_groups") or []
    if len(lg) != len(cg):
        reasons.append(f"param group count differs: local={len(lg)} cloud={len(cg)}")
    else:
        for i, (a, b) in enumerate(zip(lg, cg)):
            if list(a.get("params") or []) != list(b.get("params") or []):
                reasons.append(f"param group {i} holds different parameter indices")
            if bool(a.get("use_muon")) != bool(b.get("use_muon")):
                reasons.append(f"param group {i} use_muon differs")
    ls, cs = local_opt.get("state") or {}, cloud_opt.get("state") or {}
    if set(ls) != set(cs):
        reasons.append(f"optimizer state covers different parameters (local {len(ls)}, cloud {len(cs)})")
    else:
        for pid in sorted(ls, key=lambda x: (str(type(x)), x)):
            a, b = ls[pid], cs[pid]
            if not isinstance(a, dict) or not isinstance(b, dict) or set(a) != set(b):
                reasons.append(f"parameter {pid}: state entries differ ({sorted(a) if isinstance(a, dict) else a} vs "
                               f"{sorted(b) if isinstance(b, dict) else b})")
                break
            for k in a:
                ta, tb = a[k], b[k]
                if isinstance(ta, TensorStub) != isinstance(tb, TensorStub):
                    reasons.append(f"parameter {pid} {k}: tensor vs non-tensor")
                elif isinstance(ta, TensorStub) and (ta.shape != tb.shape or ta.dtype != tb.dtype):
                    reasons.append(f"parameter {pid} {k}: local {ta.dtype}{list(ta.shape)} cloud {tb.dtype}{list(tb.shape)}")
            if len(reasons) > 8:
                break
    return reasons


def _schedule_summary(run_config: dict[str, Any], position: int) -> dict[str, Any]:
    """The local run's LR schedule at a global token position (same arithmetic as ``train_lm.LRSchedule``)."""
    from orrery.train_lm import make_lr_schedule

    total = int(run_config["total_tokens"])
    tps = int(run_config["batch_size"]) * int(run_config["seq_len"]) * int(run_config["grad_accum"])
    warm = run_config.get("warmup_tokens")
    warm = int(warm) if isinstance(warm, int) else int(run_config["warmup"]) * tps
    sched = make_lr_schedule(
        run_config["schedule"], total, warm, decay_frac=float(run_config["decay_frac"]),
        min_lr_ratio=run_config.get("min_lr_ratio"), unit=tps,
    )
    frac = float(((run_config.get("lowprec_opts") or {}).get("fp8_decay_to_bf16_frac")) or 0.0)
    fp8_start = int(math.floor((1.0 - frac) * total)) if 0.0 < frac < 1.0 else (0 if frac >= 1.0 else None)
    return {
        "kind": sched.kind,
        "total_tokens": sched.total,
        "warmup_tokens": sched.warmup,
        "stable_end_tokens": sched.stable_end,
        "decay_start_tokens": sched.stable_end if sched.kind == "wsd" else None,
        "position_tokens": int(position),
        "lr_mult": float(sched(int(position))),
        "phase": "warmup" if position < sched.warmup else ("decay" if sched.in_decay(int(position)) else "stable"),
        "tokens_remaining": max(0, total - int(position)),
        "fp8_decay_start_tokens": fp8_start,
        "in_decay": bool(sched.in_decay(int(position))),
    }


def _tokens_per_step(rc: dict[str, Any]) -> int | None:
    try:
        return int(rc["batch_size"]) * int(rc["grad_accum"]) * int(rc["seq_len"])
    except (KeyError, TypeError, ValueError):
        return None


def _precision_policy(rc: dict[str, Any], position: int, *, offset: int = 0) -> dict[str, Any]:
    """FP8 / BF16 policy of a run config at ``position`` (run-local tokens); ``offset`` maps run-local to global."""
    lp = dict(rc.get("lowprec_opts") or {})
    fp8 = bool(lp.get("ocp_fp8_linear"))
    frac = float(lp.get("fp8_decay_to_bf16_frac") or 0.0)
    total = int(rc.get("total_tokens") or 0)
    switch = None
    if fp8 and total > 0 and frac > 0.0:
        switch = 0 if frac >= 1.0 else int(math.floor((1.0 - frac) * total))  # = lowprec_training.ocp_fp8_should_decay_tokens
    switched = switch is not None and int(position) >= switch
    recipe = lp.get("ocp_fp8_recipe")
    return {
        "ocp_fp8_linear": fp8,
        "ocp_fp8_recipe": recipe,
        "fp8_decay_to_bf16_frac": frac,
        "fp8_to_bf16_switch_tokens": switch,
        "fp8_to_bf16_switch_global_tokens": None if switch is None else switch + int(offset),
        "mode_at_position": ("bf16 (past the FP8->BF16 decay switch)" if switched else f"fp8 {recipe}") if fp8 else "bf16 (no FP8 linears)",
        "sr_bf16_weights": bool(lp.get("sr_bf16_weights")),
    }


def _lr_origin(rc: dict[str, Any], position: int, *, offset: int = 0, origin: str) -> dict[str, Any] | None:
    """LR schedule of a run config: boundaries in run-local and global tokens, multiplier at ``position``."""
    try:
        sched = _schedule_summary(rc, position)
    except (KeyError, TypeError, ValueError):
        return None
    glob = (lambda v: None if v is None else int(v) + int(offset))
    return {
        "origin": origin,
        "schedule_kind": sched["kind"],
        "target_horizon_tokens": sched["total_tokens"],
        "warmup_tokens": sched["warmup_tokens"],
        "stable_end_tokens": sched["stable_end_tokens"],
        "decay_start_tokens": sched["decay_start_tokens"],
        "global_offset_tokens": int(offset),
        "warmup_end_global_tokens": glob(sched["warmup_tokens"]),
        "decay_start_global_tokens": glob(sched["decay_start_tokens"]),
        "target_horizon_global_tokens": glob(sched["total_tokens"]),
        "position_tokens": int(position),
        "lr_mult_first_resumed_step": sched["lr_mult"],
        "phase_at_position": sched["phase"],
        "peak_lrs": {"muon_lr": rc.get("muon_lr"), "adam_lr": rc.get("adam_lr")},
    }


def _relay_fingerprint(relay: Path) -> dict[str, Any] | None:
    for path in (relay / "_chain_meta" / "latest.json", relay / "_meta_cache" / "latest.json"):
        try:
            fp = _read_json(path).get("run_fingerprint")
        except (OSError, ValueError, AttributeError):
            continue
        if isinstance(fp, dict):
            return fp
    return None


def _source_commit() -> dict[str, Any]:
    """Git commit (and dirty flag) of the code doing the conversion; ``commit`` is None when git cannot tell."""
    import subprocess

    here = str(Path(__file__).resolve().parent)
    try:
        head = subprocess.run(["git", "-C", here, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=20)
        dirty = subprocess.run(["git", "-C", here, "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"commit": None, "error": f"{type(exc).__name__}: {exc}"[:200]}
    if head.returncode != 0:
        return {"commit": None, "error": (head.stderr or "").strip()[:200]}
    return {"commit": head.stdout.strip(), "dirty": bool(dirty.stdout.strip()) if dirty.returncode == 0 else None}


_LOADER_KEYS = ("cursor", "epoch", "epoch_seed", "shard_len", "worker_rank", "world_size", "worker_weights")


def build_phase_records(
    *,
    new_run_id: str,
    parent: dict[str, Any],
    cloud: dict[str, Any],
    handoff: dict[str, Any],
    relay_fingerprint: dict[str, Any] | None,
    reset: dict[str, Any],
    inner_carried: bool,
    new_global: int,
    new_step: int,
    new_tokens_seen: int,
    source_commit: dict[str, Any],
) -> dict[str, Any]:
    """Phase records for local_diloco -> cloud_single -> handback (review F01 / section 12). Pure: no I/O.

    Returns ``{"phase": <the hand-back phase>, "lineage": [local_diloco, cloud_single, handback]}``. Tokens per
    optimizer step are recorded per phase (local and cloud differ: 131,072 vs 262,144 in the 1B run) and never
    assumed equal. Unknown fields stay ``None``; nothing is filled from other metadata.
    """
    p_rc, c_rc = dict(parent.get("run_config") or {}), dict(cloud.get("run_config") or {})
    fp = dict(relay_fingerprint or {})
    local_tps, cloud_tps = _tokens_per_step(p_rc), _tokens_per_step(c_rc)
    if cloud_tps is None and all(fp.get(k) for k in ("batch_size", "grad_accum", "seq_len")):
        cloud_tps = int(fp["batch_size"]) * int(fp["grad_accum"]) * int(fp["seq_len"])
    h_global = int(handoff["global_tokens"])
    c_tokens = int(cloud["tokens_seen"])
    local_phase_id = f"phase-{parent.get('run_id')}-local_diloco"
    cloud_phase_id = f"phase-{cloud.get('run_id') or 'unknown'}-cloud_single"
    handback_phase_id = f"phase-{new_run_id}-handback"
    local_phase = {
        "phase_id": local_phase_id,
        "phase_type": "local_diloco",
        "run_id": parent.get("run_id"),
        "parent": parent.get("parent"),
        "end_checkpoint": {"path": parent.get("path"), "sha256": parent.get("sha256"), "hf_revision": None,
                           "step": parent.get("step")},
        "global_committed_tokens_at_end": int(parent["global_tokens"]),
        "main_tokens_at_end": int(parent["tokens_seen"]),
        "tokens_per_optimizer_step": local_tps,
        "lr_origin": _lr_origin(p_rc, int(parent["global_tokens"]), origin="global-token schedule of the local plan"),
        "precision": _precision_policy(p_rc, int(parent["global_tokens"])),
        "data": {"manifest_sha256": parent.get("manifest_sha256"),
                 "loader_at_end": {k: (parent.get("loader") or {}).get(k) for k in _LOADER_KEYS}},
    }
    cloud_lr = _lr_origin(c_rc, 0, offset=h_global, origin=(
        "the cloud run's own schedule, restarted at cloud token 0 (weights-only start from the hand-off export); "
        "global = hand-off global tokens + cloud tokens")) if c_rc else None
    cloud_phase = {
        "phase_id": cloud_phase_id,
        "phase_type": "cloud_single",
        "run_id": cloud.get("run_id"),
        "parent_phase_id": local_phase_id,
        "parent": cloud.get("parent"),
        "start": {"accepted_parent_global_tokens": h_global, "handoff_step": int(handoff["step"]),
                  "handoff_state_file": handoff.get("state_file"), "init": {k: fp.get(k) for k in ("init_hf_repo", "init_hf_subdir")}},
        "end_checkpoint": {"path": cloud.get("file") or cloud.get("path"), "sha256": cloud.get("sha256"),
                           "hf_repo": cloud.get("hf_repo"), "hf_revision": cloud.get("hf_revision"), "step": int(cloud["step"])},
        "phase_local_tokens": c_tokens,
        "global_committed_tokens_at_end": h_global + c_tokens,
        "optimizer_steps": int(cloud["step"]),
        "tokens_per_optimizer_step": cloud_tps,
        "lr_origin": cloud_lr,
        "precision": _precision_policy(c_rc, c_tokens, offset=h_global) if c_rc else None,
        "data": {"family": fp.get("staging_family"), "manifest_sha256": cloud.get("manifest_sha256") or fp.get("data_manifest_sha256"),
                 "tokens_consumed": c_tokens,
                 "loader_at_end": {k: (cloud.get("loader") or {}).get(k) for k in _LOADER_KEYS} if cloud.get("loader") else None},
    }
    handback_phase = {
        "phase_id": handback_phase_id,
        "phase_type": "handback",
        "run_id": new_run_id,
        "parent_phase_id": cloud_phase_id,
        "parent_checkpoint": {
            "kind": cloud.get("kind"), "path": cloud.get("file") or cloud.get("path"), "sha256": cloud.get("sha256"),
            "hf_repo": cloud.get("hf_repo"), "hf_revision": cloud.get("hf_revision"), "run_id": cloud.get("run_id"),
            "step": int(cloud["step"]),
        },
        "lineage_parent_state": {"path": parent.get("path"), "sha256": parent.get("sha256"), "run_id": parent.get("run_id"),
                                 "step": parent.get("step"), "role": "local hand-off state: run_config, loader, RNG, DiLoCo counters"},
        "source_commit": source_commit,
        "progress": {
            "accepted_parent_global_tokens": h_global,
            "cloud_phase_tokens": c_tokens,
            "phase_local_tokens": 0,
            "global_committed_tokens": int(new_global),
            "tokens_seen": int(new_tokens_seen),
        },
        "step_mapping": {
            "local_tokens_per_optimizer_step": local_tps,
            "cloud_tokens_per_optimizer_step": cloud_tps,
            "handoff_local_step": int(handoff["step"]),
            "cloud_optimizer_steps": int(cloud["step"]),
            "first_resumed_local_step": int(new_step) + 1,
            "rule": "local step = hand-off step + cloud optimizer steps; a step's tokens depend on its phase "
                    "(local and cloud steps are not equal in tokens)",
        },
        "optimizer_policy": {
            "inner": {"policy": "preserve" if inner_carried else "reset", "detail": reset.get("inner_optimizer")},
            "outer_momentum": {"policy": "reset", "detail": reset.get("diloco_outer_momentum")},
            "outer_error_feedback": {"policy": "reset", "detail": reset.get("diloco_outer_ef")},
            "diloco_round_anchor": {"policy": "reset", "detail": reset.get("diloco_round_anchor")},
            "diloco_version": {"policy": "bump", "detail": reset.get("diloco_version")},
            "diloco_counters": {"policy": "preserve", "detail": reset.get("diloco_counters_kept")},
        },
        "lr_origin": _lr_origin(p_rc, int(new_global), origin=(
            "the local plan's global-token schedule, continued at the new global position (no re-warmup unless "
            "train_lm --resume-rewarmup-steps)")),
        "precision": _precision_policy(p_rc, int(new_global)),
        "data": {
            "local_loader_start": {k: (parent.get("loader") or {}).get(k) for k in _LOADER_KEYS},
            "local_manifest_sha256": parent.get("manifest_sha256"),
            "cloud_tokens_consumed": c_tokens,
            "cloud_family": fp.get("staging_family"),
            "cloud_manifest_sha256": cloud.get("manifest_sha256") or fp.get("data_manifest_sha256"),
            "cloud_loader_carried": False,
        },
    }
    return {"phase": handback_phase, "lineage": [local_phase, cloud_phase, handback_phase]}


def _hf_cloud_model_state(
    hf_dir: Path, local_rc: dict[str, Any], local_model: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Model weights of an HF export, fused and tied like the local training model and cast to its dtypes."""
    import torch
    from safetensors import safe_open

    from orrery.modeling_orrery import fuse_projection_state_dict, unfuse_projection_state_dict

    cfg_path, weights = hf_dir / "config.json", hf_dir / "model.safetensors"
    if not cfg_path.is_file() or not weights.is_file():
        raise HandbackError(f"{hf_dir} needs config.json and model.safetensors")
    hf_cfg = _read_json(cfg_path)
    local_mc = dict(local_rc.get("model_config") or {})
    # Export bookkeeping that is not architecture: the export is always unfused bf16 for transformers.
    skip = {"fused_projections", "dtype", "torch_dtype", "architectures", "auto_map", "transformers_version",
            "model_type", "num_hidden_layers", "document_start", "__recorded__"}
    diffs = [
        f"{k}: local={local_mc[k]!r} export={hf_cfg[k]!r}"
        for k in sorted(set(local_mc) & set(hf_cfg))
        if k not in skip and local_mc[k] != hf_cfg[k]
    ]
    missing = sorted(k for k in local_mc if k not in hf_cfg and k not in skip)
    if diffs:
        raise HandbackError(f"{cfg_path} does not describe the local model: {diffs}")
    raw: dict[str, Any] = {}
    with safe_open(str(weights), framework="pt", device="cpu") as f:
        for k in f.keys():
            raw[k] = f.get_tensor(k)
    # Exports are unfused; the training state is fused exactly when the local run trains with --fused-projections.
    local_fused = bool(local_rc.get("fused_projections"))  # (DeltaNet's own qkv_proj exists either way)
    sd = fuse_projection_state_dict(raw, local_mc) if local_fused else unfuse_projection_state_dict(raw, local_mc)
    del raw
    # Tied weights: the local state stores both names over one storage; the export drops the alias.
    storage_of = {k: v.storage.key for k, v in local_model.items() if isinstance(v, TensorStub)}
    tied: list[str] = []
    for k in local_model:
        if k not in sd:
            primary = next((p for p in local_model if p != k and p in sd and storage_of.get(p) == storage_of.get(k)), None)
            if primary is not None:
                sd[k] = sd[primary]
                tied.append(f"{k} -> {primary}")
    if set(sd) != set(local_model):
        raise HandbackError(
            f"{weights} does not hold the local model's parameters: missing {sorted(set(local_model) - set(sd))[:6]}, "
            f"unexpected {sorted(set(sd) - set(local_model))[:6]}"
        )
    cast: dict[str, str] = {}
    out: dict[str, Any] = OrderedDict()
    done: dict[int, Any] = {}
    for k, stub in local_model.items():
        t = sd[k]
        if tuple(t.shape) != stub.shape:
            raise HandbackError(f"{k}: export shape {list(t.shape)} vs local {list(stub.shape)}")
        want = getattr(torch, stub.dtype)
        if id(t) in done:  # keep tied names on one tensor
            out[k] = done[id(t)]
            continue
        if t.dtype != want:
            cast[k] = f"{str(t.dtype).replace('torch.', '')}->{stub.dtype}"
            t2 = t.to(want).contiguous()
        else:
            t2 = t.contiguous()
        done[id(t)] = t2
        out[k] = t2
    info = {"tied": tied, "cast": cast, "config_keys_not_in_export": missing}
    return out, info


def convert(
    *,
    run_dir: Path,
    out_dir: Path,
    cloud_state: Path | None = None,
    cloud_hf_dir: Path | None = None,
    cloud_tokens: int | None = None,
    cloud_step: int | None = None,
    local_state: Path | None = None,
    inner_optimizer: str = "auto",
    run_id: str | None = None,
    write_latest: bool = False,
    hash_sources: bool = True,
    cloud_hf_repo: str | None = None,
    cloud_hf_revision: str | None = None,
) -> dict[str, Any]:
    """Write the hand-back state, its ``run.json`` and ``handback_receipt.json`` into ``out_dir``; return the receipt.

    Read-only on ``run_dir`` unless ``write_latest`` (then ``latest.json`` is backed up and re-pointed, and
    ``out_dir`` must be ``run_dir/runs/<run_id>``). Raises ``HandbackError`` on any mismatch; nothing is left in
    ``out_dir`` but what was fully written.
    """
    import torch

    from orrery.checkpointing import _RUN_ID_RE, LATEST_JSON_NAME, _write_json_atomic, load_state_file, new_run_id
    from orrery.lowprec_training import ocp_fp8_should_decay_tokens

    if (cloud_state is None) == (cloud_hf_dir is None):
        raise HandbackError("pass exactly one of --cloud-state or --cloud-hf-dir")
    if inner_optimizer not in ("auto", "carry", "fresh"):
        raise HandbackError(f"--inner-optimizer must be auto, carry or fresh, got {inner_optimizer!r}")
    run_dir = Path(run_dir)
    relay = run_dir / CLOUD_RELAY_DIRNAME
    handoff_path = relay / HANDOFF_RECEIPT_NAME
    if not handoff_path.is_file():
        raise HandbackError(f"{handoff_path} not found: this run has no cloud hand-off to hand back")
    handoff = _read_json(handoff_path)
    handoff_global = int(handoff["global_tokens"])
    handoff_step = int(handoff["step"])
    run_id = run_id or new_run_id()
    if not _RUN_ID_RE.match(run_id) or run_id in (".", ".."):
        raise HandbackError(f"--run-id may only hold letters, digits, '_', '.' and '-', got {run_id!r}")
    out_dir = Path(out_dir)
    if write_latest:
        expect = (run_dir / "runs" / run_id).resolve()
        if out_dir.resolve() != expect:
            raise HandbackError(f"--write-latest needs --out-dir {expect} (latest.json may only name a state inside the run)")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise HandbackError(f"{out_dir} is not empty")

    # --- local hand-off parent (header only; small records copied from its zip) ---
    parent_path = Path(local_state) if local_state is not None else find_handoff_parent(run_dir, handoff)
    parent = read_state_header(parent_path)
    p_extra = dict(parent.get("extra") or {})
    p_coord = p_extra.get("diloco_coordinator_state")
    if not isinstance(p_coord, dict):
        raise HandbackError(f"{parent_path} is not a DiLoCo coordinator state (no diloco_coordinator_state)")
    p_pos, _ = state_schedule_position(parent)
    if p_pos != handoff_global or int(parent["step"]) != handoff_step:
        raise HandbackError(
            f"{parent_path} (step {parent['step']}, global {p_pos:,}) is not the hand-off state of {handoff_path} "
            f"(step {handoff_step}, global {handoff_global:,})"
        )
    if int(p_extra.get("diloco_round_steps") or 0) != 0:
        raise HandbackError(f"{parent_path} was saved mid-round; the hand-off parent must be a round boundary")
    p_rc = dict(p_extra.get("run_config") or {})
    p_opt = parent.get("optimizer_state_dict") or {}
    p_model = parent.get("model_state_dict") or {}
    opaque = _find_opaque({k: v for k, v in parent.items() if k != "model_state_dict"})
    if opaque:
        raise HandbackError(f"{parent_path} holds objects the hand-back cannot re-write: {opaque[:5]}")

    sources: list[_ZipSource] = []
    try:
        parent_src = _ZipSource(parent_path)
        sources.append(parent_src)
        checks: dict[str, Any] = {}
        cloud_info: dict[str, Any] = {}
        reset: dict[str, Any] = {}

        # --- cloud weights and (maybe) inner optimizer state ---
        if cloud_state is not None:
            cloud = read_state_header(cloud_state)
            c_extra = dict(cloud.get("extra") or {})
            c_rc = dict(c_extra.get("run_config") or {})
            if cloud.get("tokenizer_sha256") != parent.get("tokenizer_sha256"):
                raise HandbackError(
                    f"tokenizer differs: cloud {cloud.get('tokenizer_sha256')} vs local {parent.get('tokenizer_sha256')}"
                )
            if "diloco_coordinator_state" in c_extra or "diloco_worker_state" in c_extra:
                raise HandbackError(f"{cloud_state} is a DiLoCo state, not a single-GPU cloud relay state")
            arch_diffs = _compare_architecture(p_rc, c_rc)
            if arch_diffs:
                raise HandbackError(f"cloud model differs from the local one: {arch_diffs[:8]}")
            c_model = cloud.get("model_state_dict") or {}
            if set(c_model) != set(p_model):
                raise HandbackError(
                    f"model parameter names differ: missing {sorted(set(p_model) - set(c_model))[:6]}, "
                    f"unexpected {sorted(set(c_model) - set(p_model))[:6]}"
                )
            not_tensors = [k for k in p_model if not isinstance(c_model[k], TensorStub) or not isinstance(p_model[k], TensorStub)]
            if not_tensors:
                raise HandbackError(f"model entries that are not plain tensors: {not_tensors[:6]}")
            shape_diffs = [
                f"{k}: local {list(p_model[k].shape)} cloud {list(c_model[k].shape)}"
                for k in p_model if c_model[k].shape != p_model[k].shape
            ]
            if shape_diffs:
                raise HandbackError(f"model parameter shapes differ: {shape_diffs[:6]}")
            dtype_diffs = {k: f"cloud {c_model[k].dtype} local {p_model[k].dtype}" for k in p_model
                           if c_model[k].dtype != p_model[k].dtype}
            tied_local, tied_cloud = _tie_groups(p_model), _tie_groups(c_model)
            if tied_local != tied_cloud:
                raise HandbackError(f"tied parameters differ: local {tied_local} cloud {tied_cloud}")
            c_opaque = _find_opaque({"model_state_dict": c_model, "optimizer_state_dict": cloud.get("optimizer_state_dict")})
            if c_opaque:
                raise HandbackError(f"{cloud_state} holds objects the hand-back cannot re-write: {c_opaque[:5]}")
            cloud_src = _ZipSource(Path(cloud_state))
            sources.append(cloud_src)
            model_out: Any = _wrap_source(c_model, cloud_src)
            c_tokens = int(cloud["tokens_seen"])
            c_step = int(cloud["step"])
            if cloud_tokens is not None and int(cloud_tokens) != c_tokens:
                raise HandbackError(f"--cloud-tokens {cloud_tokens} disagrees with the state's tokens_seen {c_tokens}")
            if cloud_step is not None and int(cloud_step) != c_step:
                raise HandbackError(f"--cloud-step {cloud_step} disagrees with the state's step {c_step}")
            c_opt = cloud.get("optimizer_state_dict") or {}
            carry_reasons = optimizer_carry_check(p_opt, c_opt, p_model, c_model)
            c_loader = cloud.get("loader_state_dict") or {}
            cloud_info = {
                "kind": "training_state",
                "path": str(Path(cloud_state).resolve()),
                "run_id": c_extra.get("run_id"),
                "parent": c_extra.get("parent"),
                "step": c_step,
                "tokens_seen": c_tokens,
                "non_pad_tokens": int(c_extra.get("non_pad_tokens", c_tokens)),
                "tokenizer_sha256": cloud.get("tokenizer_sha256"),
                "manifest_sha256": cloud.get("manifest_sha256"),
                "preset_label": c_rc.get("preset"),
                "geometry": {k: c_rc.get(k) for k in ("batch_size", "grad_accum", "seq_len", "world_size")},
                "schedule": {k: c_rc.get(k) for k in ("schedule", "total_tokens", "warmup", "decay_frac")},
                "lrs": {"muon_lr": c_rc.get("muon_lr"), "adam_lr": c_rc.get("adam_lr")},
                "weight_decay": c_rc.get("weight_decay"),
                "model_dtype_differences": dtype_diffs,
                "last_eval": (c_extra.get("history") or [None])[-1],
                "loader_not_carried": {
                    k: c_loader.get(k)
                    for k in ("cursor", "epoch", "epoch_seed", "shard_len", "num_shard_files", "shard_sha256", "tokens_yielded")
                },
            }
        else:
            assert cloud_hf_dir is not None
            if cloud_tokens is None:
                raise HandbackError("--cloud-hf-dir needs --cloud-tokens (an HF export records no token count)")
            c_tokens = int(cloud_tokens)
            if cloud_step is None:
                tps, _src = _cloud_tokens_per_step(relay)
                if tps is None or c_tokens % tps != 0:
                    raise HandbackError("--cloud-hf-dir needs --cloud-step (no cloud tokens-per-step divides --cloud-tokens)")
                cloud_step = c_tokens // tps
            c_step = int(cloud_step)
            model_out, hf_info = _hf_cloud_model_state(Path(cloud_hf_dir), p_rc, p_model)
            if inner_optimizer == "carry":
                raise HandbackError("--inner-optimizer carry needs --cloud-state (an HF export has no optimizer state)")
            carry_reasons = ["the source is an HF export (weights only): no optimizer state to carry"]
            c_opt = None
            c_rc, c_loader, c_extra = {}, {}, {}
            cloud_info = {
                "kind": "hf_export",
                "path": str(Path(cloud_hf_dir).resolve()),
                "step": c_step,
                "tokens_seen": c_tokens,
                "non_pad_tokens": c_tokens,
                "precision_note": "HF exports are bf16: fp32 master weights (embeddings, norms) were rounded to bf16 "
                                  "by the export and are upcast exactly here; the fp32 low bits are lost",
                **hf_info,
            }
        if c_tokens < 0 or c_step < 0:
            raise HandbackError("cloud tokens and step must be >= 0")

        carry = not carry_reasons and inner_optimizer in ("auto", "carry")
        if inner_optimizer == "carry" and carry_reasons:
            raise HandbackError(f"--inner-optimizer carry: the cloud optimizer state does not fit: {carry_reasons[:5]}")
        if cloud_state is not None and carry_reasons and inner_optimizer == "auto":
            checks["inner_optimizer_carry_refused"] = list(carry_reasons)
            print(f"WARNING: the cloud inner optimizer state is NOT carried (starting fresh): {carry_reasons[:3]}",
                  file=sys.stderr, flush=True)
        opt_out = {k: _wrap_source(v, parent_src) for k, v in p_opt.items() if k != "state"}
        if carry:
            assert c_opt is not None
            opt_out["state"] = _wrap_source(c_opt.get("state") or {}, cloud_src)
            reset["inner_optimizer"] = (
                "carried: the cloud's Muon momentum/NorMuon second moments and AdamW moments (identical optimizer "
                "options, parameter groups and state shapes); group hyperparameters, SR streams and telemetry are the "
                "local run's"
            )
        else:
            opt_out["state"] = {}
            reset["inner_optimizer"] = "fresh (empty: moments start at zero on the first step): " + "; ".join(
                carry_reasons if inner_optimizer != "fresh" else ["--inner-optimizer fresh"]
            )

        # --- DiLoCo coordinator state at the new global position ---
        new_global = handoff_global + c_tokens
        total = int(p_rc["total_tokens"])
        if new_global >= total:
            raise HandbackError(f"hand-back position {new_global:,} is at/after the run's --total-tokens {total:,}")
        frac = float(((p_rc.get("lowprec_opts") or {}).get("fp8_decay_to_bf16_frac")) or 0.0)
        mom_stubs = p_coord.get("momentum") or {}
        max_numel = max((t.numel for t in mom_stubs.values()), default=0)
        mom_dtype = {t.dtype for t in mom_stubs.values()}
        if len(mom_dtype) > 1:
            raise HandbackError(f"coordinator momentum has mixed dtypes {mom_dtype}")
        zero = torch.zeros(max(1, max_numel), dtype=getattr(torch, next(iter(mom_dtype), "bfloat16")))
        momentum = OrderedDict((k, zero[: t.numel].view(t.shape)) for k, t in mom_stubs.items())
        coord_out = {k: _wrap_source(v, parent_src) for k, v in p_coord.items() if k not in _HANDBACK_DROPPED_COORD_KEYS}
        coord_out.update(
            {
                "version": int(p_coord["version"]) + 1,
                "global_tokens_seen": new_global,
                "training_complete": False,
                "fp8_decay_active": bool(frac > 0.0 and ocp_fp8_should_decay_tokens(new_global, total, frac)),
                "momentum": momentum,
                "outer_ef": {},
            }
        )
        reset["diloco_outer_momentum"] = (
            f"zeroed ({len(momentum)} tensors): it averaged pseudo-gradients of the pre-cloud trajectory "
            f"({handoff_global:,} tokens) and would push the cloud weights along an obsolete direction"
        )
        reset["diloco_outer_ef"] = "cleared: the INT4 pull residual belongs to a worker replica of the old weights"
        reset["diloco_round_anchor"] = "none saved: the coordinator re-anchors on the loaded (cloud) weights"
        reset["diloco_delta_gate_reference"] = (
            "cleared: the previous-round Main delta norms belong to the pre-cloud trajectory; the first gated round "
            "measures Main's current delta"
        )
        reset["diloco_version"] = (
            f"{int(p_coord['version'])} -> {int(p_coord['version']) + 1}: no delta computed against the pre-hand-back "
            "weights can be applied; workers cold-join with a full snapshot"
        )
        reset["diloco_counters_kept"] = {
            k: p_coord.get(k) for k in ("sync_rounds", "remote_sync_rounds", "total_inner_steps", "r_ema", "t_n1_ema", "t_prep_ema")
        }
        schedule_now = _schedule_summary(p_rc, new_global)

        new_step = int(parent["step"]) + c_step
        new_tokens = int(parent["tokens_seen"]) + c_tokens
        handback_meta = {
            "schema": HANDBACK_RECEIPT_SCHEMA,
            "run_id": run_id,
            "handoff_step": handoff_step,
            "handoff_global_tokens": handoff_global,
            "cloud_step": c_step,
            "cloud_tokens": c_tokens,
            "global_tokens_seen": new_global,
            "inner_optimizer": "carried" if carry else "fresh",
            "source": cloud_info.get("path"),
        }
        extra_out = {k: _wrap_source(v, parent_src) for k, v in p_extra.items() if k != "diloco_coordinator_state"}
        extra_out.update(
            {
                "non_pad_tokens": int(p_extra.get("non_pad_tokens", parent["tokens_seen"])) + int(cloud_info["non_pad_tokens"]),
                "save_reason": "cloud_handback",
                "run_id": run_id,
                "parent": {"run_id": p_extra.get("run_id"), "step": int(parent["step"]), "file": str(parent_path.resolve())},
                "diloco_coordinator_state": coord_out,
                "diloco_round_tokens": 0,
                "diloco_round_steps": 0,
                "diloco_pre_decay_saved": bool(schedule_now["in_decay"]),
                "cloud_handback": handback_meta,
            }
        )
        extra_out.pop("resume_global_tokens", None)
        extra_out.pop("resume_rewarmup", None)
        payload: dict[str, Any] = {
            "format_version": int(parent.get("format_version", 1)),
            "step": new_step,
            "tokens_seen": new_tokens,
            "tokenizer_sha256": parent["tokenizer_sha256"],
            "manifest_sha256": parent["manifest_sha256"],
            "model_state_dict": model_out,
            "optimizer_state_dict": opt_out,
            "loader_state_dict": _wrap_source(parent.get("loader_state_dict"), parent_src),
            "rng_state": _wrap_source(parent.get("rng_state"), parent_src),
            "extra": extra_out,
        }
        leftover = _find_opaque(payload)
        if leftover:
            raise HandbackError(f"refusing to write objects read only as headers: {leftover[:5]}")
        reset["data_loader"] = (
            "local hand-off parent's loader state (the local stream continues where the local run stopped); the cloud "
            "loader cursor is not carried (it indexes a different manifest)"
        )
        reset["rng"] = "local hand-off parent's RNG state"

        # --- write ---
        nonfinite: list[str] = []
        emb_check: dict[str, Any] = {}
        # Model tensors copied from the cloud zip, by their storage record key there (tied names share one record).
        model_record_names: dict[str, list[str]] = {}
        for name, v in model_out.items():
            if isinstance(v, SourceTensor):
                model_record_names.setdefault(v.stub.storage.key, []).append(name)

        def _check_record(_key: str, src: Any, data: Any) -> None:
            if not (isinstance(src, _SourceStorage) and src.source is not parent_src and src.stub.key in model_record_names):
                return
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)  # frombuffer over read-only bytes: never written to
                flat = torch.frombuffer(memoryview(data), dtype=getattr(torch, src.stub.dtype))
            names = model_record_names[src.stub.key]
            if not bool(torch.isfinite(flat).all()):
                nonfinite.extend(names)
            if "model.embed_tokens.weight" in names:
                stub = model_out["model.embed_tokens.weight"].stub
                emb = flat[stub.storage_offset: stub.storage_offset + stub.numel].view(stub.shape).float()
                emb_check.update(_embedding_centering(emb))
                del emb

        out_dir.mkdir(parents=True, exist_ok=True)
        state_file = out_dir / HANDBACK_STATE_NAME
        if any(isinstance(v, SourceTensor) for v in model_out.values()):
            write_info = write_state_file(state_file, payload, on_record=_check_record)
        else:
            for name, t in model_out.items():
                if not bool(torch.isfinite(t).all()):
                    nonfinite.append(name)
            emb = model_out.get("model.embed_tokens.weight")
            if emb is not None:
                emb_check.update(_embedding_centering(emb.float()))
            write_info = write_state_file(state_file, payload)
        if nonfinite:
            state_file.unlink()
            raise HandbackError(f"cloud weights hold NaN/Inf in {nonfinite[:5]}; nothing written")
        checks["model_finite"] = True
        checks["embedding_mu_centering"] = emb_check

        # --- self-check: the restricted torch reader accepts the file; structure equals the parent's ---
        loaded = load_state_file(state_file, map_location="meta")
        lm, lo = loaded["model_state_dict"], loaded["optimizer_state_dict"]
        if set(lm) != set(p_model) or any(tuple(lm[k].shape) != p_model[k].shape for k in p_model):
            raise HandbackError("self-check: the written model state does not match the local model's names/shapes")
        lc = loaded["extra"]["diloco_coordinator_state"]
        if set(lc["momentum"]) != set(mom_stubs) or int(lc["global_tokens_seen"]) != new_global:
            raise HandbackError("self-check: the written coordinator state is not the one planned")
        if carry and set(lo["state"]) != set(p_opt.get("state") or {}):
            raise HandbackError("self-check: the written optimizer state does not cover the local parameters")
        checks["restricted_reader_meta_load"] = "ok (torch.load weights_only=True, map_location=meta)"
        checks["model_parameters"] = len(lm)
        checks["optimizer_state_entries"] = len(lo["state"])
        del loaded, lm, lo, lc

        out_sha = _sha256(state_file)
        cloud_file = Path(cloud_info["path"]) if cloud_info["kind"] == "training_state" else Path(cloud_info["path"]) / "model.safetensors"
        cloud_info["file"] = str(cloud_file)
        cloud_info["size_bytes"] = cloud_file.stat().st_size
        if hash_sources:
            cloud_info["sha256"] = _sha256(cloud_file)
        p_loader = parent.get("loader_state_dict") or {}
        weights = p_loader.get("worker_weights")
        rank = int(p_loader.get("worker_rank") or 0)
        slice_len = int(p_loader.get("shard_len") or 0)
        if isinstance(weights, list) and 0 <= rank < len(weights) and float(weights[rank]) > 0:
            corpus_est = slice_len / float(weights[rank])
        else:
            corpus_est = slice_len * max(1, int(p_loader.get("world_size") or 1))
        passes = (total / corpus_est) if corpus_est > 0 else None
        receipt: dict[str, Any] = {
            "schema": HANDBACK_RECEIPT_SCHEMA,
            "created_utc": _utc_now(),
            "run_id": run_id,
            "run_dir": str(run_dir.resolve()),
            "sources": {
                "cloud": cloud_info,
                "local_parent": {
                    "path": str(parent_path.resolve()),
                    "run_id": p_extra.get("run_id"),
                    "step": int(parent["step"]),
                    "tokens_seen": int(parent["tokens_seen"]),
                    "global_tokens_seen": p_pos,
                    "size_bytes": parent_path.stat().st_size,
                    **({"sha256": _sha256(parent_path)} if hash_sources else {}),
                },
                "handoff_receipt": {"path": str(handoff_path.resolve()), "sha256": _sha256(handoff_path),
                                    "step": handoff_step, "global_tokens": handoff_global},
            },
            "tokens": {
                "handoff_global_tokens": handoff_global,
                "cloud_tokens": c_tokens,
                "global_tokens_seen": new_global,
                "local_main_tokens_at_handoff": int(parent["tokens_seen"]),
                "tokens_seen": new_tokens,
                "rule": "global_tokens_seen = handoff global + cloud tokens; tokens_seen = local main tokens at the "
                        "hand-off + cloud tokens (the cloud acted as this trajectory's main worker)",
            },
            "step_mapping": {
                "handoff_step": handoff_step,
                "cloud_step": c_step,
                "new_step": new_step,
                "rule": "new_step = local hand-off step + cloud optimizer steps (the relay's own hf_step_<N> naming); "
                        "the next local step is new_step + 1",
            },
            "schedule_at_resume": schedule_now,
            "reset": reset,
            "data": {
                "local_loader": {k: p_loader.get(k)
                                 for k in ("cursor", "epoch", "epoch_seed", "shard_len", "worker_rank", "world_size")},
                "cloud_tokens_consumed": c_tokens,
                "local_corpus_tokens_estimate": int(corpus_est),
                "planned_passes_over_local_corpus": round(passes, 2) if passes is not None else None,
                "repeat_risk": (
                    "The cloud trained on its own staged data family (another manifest and document order; how its documents "
                    "relate to the local corpus is not recorded in the states); the local loader resumes its own slice where the hand-off left it. Documents the "
                    f"cloud already consumed can come up again locally, at most {c_tokens:,} tokens' worth, spread over "
                    "the rest of the run. "
                    + (
                        f"The local plan already makes about {passes:.1f} passes over its corpus (--allow-epochs), so "
                        "this is more repetition of the same kind, not a new failure mode."
                        if passes is not None and passes > 1.0 else
                        "The local plan makes at most one pass over its corpus, so these would be the only repeats."
                    )
                ),
            },
            "output": {
                "state_file": str(state_file.resolve()),
                "sha256": out_sha,
                "size_bytes": write_info["bytes"],
                "records": write_info["records"],
            },
            "checks": checks,
            "resume": {
                "command": f"--resume-state {state_file.resolve()} (or --write-latest, then --resume-state latest)",
                "notes": "Resume the coordinator with its unchanged launch flags. The worker needs nothing: it "
                         "cold-joins and pulls the coordinator's weights and global token count.",
            },
            "latest_json": None,
        }
        if cloud_hf_revision is not None and not re.fullmatch(r"[0-9a-f]{40}", str(cloud_hf_revision)):
            raise HandbackError(f"--cloud-hf-revision must be a 40-hex commit sha, got {cloud_hf_revision!r}")
        phases = build_phase_records(
            new_run_id=run_id,
            parent={
                "run_id": p_extra.get("run_id"), "path": str(parent_path.resolve()), "step": int(parent["step"]),
                "tokens_seen": int(parent["tokens_seen"]), "global_tokens": p_pos, "run_config": p_rc,
                "loader": parent.get("loader_state_dict") or {}, "manifest_sha256": parent.get("manifest_sha256"),
                "sha256": receipt["sources"]["local_parent"].get("sha256"), "parent": p_extra.get("parent"),
            },
            cloud={
                "kind": cloud_info["kind"], "run_id": cloud_info.get("run_id"), "parent": cloud_info.get("parent"),
                "path": cloud_info["path"], "file": cloud_info.get("file"), "step": c_step, "tokens_seen": c_tokens,
                "sha256": cloud_info.get("sha256"), "hf_repo": cloud_hf_repo, "hf_revision": cloud_hf_revision,
                "run_config": c_rc, "loader": c_loader, "manifest_sha256": cloud_info.get("manifest_sha256"),
            },
            handoff={"step": handoff_step, "global_tokens": handoff_global, "state_file": handoff.get("state_file"),
                     "sha256": receipt["sources"]["handoff_receipt"]["sha256"]},
            relay_fingerprint=_relay_fingerprint(relay),
            reset=reset,
            inner_carried=carry,
            new_global=new_global,
            new_step=new_step,
            new_tokens_seen=new_tokens,
            source_commit=_source_commit(),
        )
        receipt["phase"] = phases["phase"]
        receipt["phases"] = phases["lineage"]
        run_json = {
            "layout_version": 1,
            "run_id": run_id,
            "created_utc": receipt["created_utc"],
            "parent": {"run_id": p_extra.get("run_id"), "step": int(parent["step"]), "file": str(parent_path.resolve())},
            "keep_last": None,
            "handback": {k: receipt[k] for k in ("tokens", "step_mapping")} | {"receipt": HANDBACK_RECEIPT_NAME},
            "phase": phases["phase"],
            "phases": phases["lineage"],
        }
        _write_json_atomic(out_dir / "run.json", run_json)
        _write_json_atomic(out_dir / HANDBACK_RECEIPT_NAME, receipt)
        if write_latest:
            receipt["latest_json"] = point_latest(run_dir, state_file, run_id=run_id, step=new_step)
            _write_json_atomic(out_dir / HANDBACK_RECEIPT_NAME, receipt)
        return receipt
    finally:
        for s in sources:
            s.close()


def point_latest(run_dir: str | Path, state_file: str | Path, *, run_id: str, step: int) -> dict[str, Any]:
    """Back up ``<run_dir>/latest.json`` and point it at ``state_file`` (which must lie under ``<run_dir>/runs/``).

    The backup is ``latest.json.pre-handback-<utc>.bak`` next to it; the new pointer is written atomically. Returns
    ``{"path", "backup", "names"}``. Not thread-safe against a trainer writing latest.json at the same time: call it
    only while no trainer runs in ``run_dir``.
    """
    from orrery.checkpointing import LATEST_JSON_NAME, _write_json_atomic

    run_dir = Path(run_dir)
    state_file = Path(state_file)
    try:
        rel_path = state_file.resolve().relative_to((run_dir / "runs").resolve())
    except ValueError:
        raise HandbackError(f"{state_file} is not under {run_dir / 'runs'}; latest.json can only name a state there") from None
    if not state_file.is_file():
        raise HandbackError(f"{state_file} does not exist")
    rel = (Path("runs") / rel_path).as_posix()
    latest = run_dir / LATEST_JSON_NAME
    backup = None
    if latest.is_file():
        backup = run_dir / f"{LATEST_JSON_NAME}.pre-handback-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}.bak"
        if backup.exists():
            raise HandbackError(f"{backup} already exists; not overwriting a latest.json backup")
        shutil.copy2(latest, backup)
    _write_json_atomic(latest, {"run_id": run_id, "step": int(step), "path": rel, "updated_utc": _utc_now(),
                                "handback_receipt": f"{Path(rel).parent.as_posix()}/{HANDBACK_RECEIPT_NAME}"})
    return {"path": str(latest), "backup": str(backup) if backup else None, "names": rel}


def _saved_dtype(value: Any, default: str) -> Any:
    """A dtype as the coordinator records it (``"torch.bfloat16"``) -> what its constructor accepts."""
    import torch

    text = str(value or default)
    if text.startswith("torch."):
        dtype = getattr(torch, text.split(".", 1)[1], None)
        if not isinstance(dtype, torch.dtype):
            raise HandbackError(f"unknown dtype {text!r} in the coordinator state")
        return dtype
    return text


def cpu_resume_check(
    state_file: str | Path,
    *,
    tokenizer_dir: str | Path,
    data_dir: str | Path,
    expect_global_tokens: int | None = None,
) -> dict[str, Any]:
    """Load a coordinator resume state through the trainer's own loaders on CPU, without a training step.

    Builds the model from the state's ``model_config`` (bf16 by default, fp32 where the state holds fp32, so the
    dtypes match the trainer's SR-bf16 layout), applies ``fused_projections``, builds ``HybridMuonAdamW`` from the
    recorded optimizer options, then runs ``checkpointing.load_training_state`` (tokenizer and manifest SHA-256 against
    ``tokenizer_dir`` / ``data_dir/manifest.json``, strict model load, optimizer load) and
    ``AsymmetricDiLoCoCoordinator.load_state_dict`` (every outer-momentum key and shape). The data loader is not
    built (its state is the local parent's, unchanged). Raises ``HandbackError`` on any failure.

    Memory: about the model in its training dtypes (~2.5 GB at 1B) + the loaded state + the coordinator's outer
    momentum and round anchor (~6 GB at 1B): run it while no trainer runs. CPU only; single-threaded caller.
    """
    import torch

    from orrery.checkpointing import load_state_file, load_training_state
    from orrery.configuration_orrery import OrreryConfig
    from orrery.modeling_orrery import OrreryForCausalLM
    from orrery.muon import HybridMuonAdamW
    from orrery.sparseloco import AsymmetricDiLoCoCoordinator
    from orrery.train_lm import make_lr_schedule

    state_file = Path(state_file)
    header = read_state_header(state_file)
    extra = header.get("extra") or {}
    rc = extra.get("run_config") or {}
    coord_state = extra.get("diloco_coordinator_state")
    if not isinstance(rc.get("model_config"), dict):
        raise HandbackError(f"{state_file}: run_config has no model_config")
    if not isinstance(coord_state, dict):
        raise HandbackError(f"{state_file}: not a DiLoCo coordinator state")
    if rc.get("optimizer") != "muon":
        raise HandbackError(f"{state_file}: the check supports the Muon optimizer only (run_config optimizer={rc.get('optimizer')!r})")
    saved_dtypes = {k: v.dtype for k, v in header["model_state_dict"].items() if isinstance(v, TensorStub)}

    previous_default = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        model = OrreryForCausalLM(OrreryConfig(**rc["model_config"]))
    finally:
        torch.set_default_dtype(previous_default)
    if rc.get("fused_projections"):
        model.fuse_projections()
    with torch.no_grad():
        for name, param in model.named_parameters():
            want = getattr(torch, saved_dtypes.get(name, "bfloat16"))
            if param.dtype != want:
                param.data = param.data.to(want)
    model_keys = set(model.state_dict())
    if model_keys != set(saved_dtypes):
        missing, unexpected = sorted(model_keys - set(saved_dtypes)), sorted(set(saved_dtypes) - model_keys)
        raise HandbackError(f"model built from the state's config does not match it: missing {missing[:5]}, unexpected {unexpected[:5]}")

    opt_opts = {k: v for k, v in (rc.get("optim_opts") or {}).items() if k != "z_loss_coef"}
    low = rc.get("lowprec_opts") or {}
    optimizer = HybridMuonAdamW.from_model(
        model,
        adam_lr=float(rc["adam_lr"]),
        muon_lr=float(rc["muon_lr"]),
        weight_decay=float(rc["weight_decay"]),
        engram_lr=rc.get("engram_lr"),
        batched_ns=False,
        compile_ns=False,
        ns_mode=str(rc.get("muon_ns_mode") or "standard"),
        sr_weights=bool(low.get("sr_bf16_weights", False)),
        samuon_rho=float(low.get("samuon_rho", 0.0) or 0.0),
        **opt_opts,
    )
    try:
        resumed = load_training_state(
            state_file, model=model, optimizer=optimizer, loader=None, tokenizer_dir=tokenizer_dir,
            manifest_path=Path(data_dir) / "manifest.json", restore_rng=False,
        )
    except Exception as exc:  # the trainer's loader refused the file: report it as a failed check
        raise HandbackError(f"load_training_state refused {state_file}: {type(exc).__name__}: {exc}") from exc
    n_opt_state = len(optimizer.state_dict().get("state") or {})

    total = int(rc.get("total_tokens") or 0)
    schedule = make_lr_schedule(
        str(rc.get("schedule") or "wsd"), total, int(rc.get("warmup_tokens") or 0),
        decay_frac=float(rc.get("decay_frac") or 0.0), min_lr_ratio=rc.get("min_lr_ratio"),
        unit=int(rc.get("batch_size") or 1) * int(rc.get("grad_accum") or 1) * int(rc.get("seq_len") or 1),
    )
    coord = AsymmetricDiLoCoCoordinator(
        model,
        momentum_dtype=_saved_dtype(coord_state.get("momentum_dtype"), "bf16"),
        ef_dtype=_saved_dtype(coord_state.get("ef_dtype"), "bf16"),
        pull_codec=str(coord_state.get("pull_codec") or "int4_g64"),
        schedule=schedule,
        fp8_decay_to_bf16_frac=float(low.get("fp8_decay_to_bf16_frac") or 0.0),
        total_tokens=total or None,
    )
    full_state: Any = None
    try:
        full_state = load_state_file(state_file, map_location="cpu", mmap=True)
        coord.load_state_dict(full_state["extra"]["diloco_coordinator_state"], model=model)
    except Exception as exc:
        raise HandbackError(f"the DiLoCo coordinator refused the state: {type(exc).__name__}: {exc}") from exc
    finally:
        full_state = None
    position = int(coord.global_tokens_seen)
    if expect_global_tokens is not None and position != int(expect_global_tokens):
        raise HandbackError(f"coordinator position {position} != expected {expect_global_tokens}")
    nonfinite = [n for n, p in model.named_parameters() if not bool(torch.isfinite(p).all())]
    if nonfinite:
        raise HandbackError(f"loaded weights hold NaN/Inf: {nonfinite[:5]}")
    summary = {
        "state_file": str(state_file.resolve()),
        "step": int(resumed["step"]),
        "tokens_seen": int(resumed["tokens_seen"]),
        "global_tokens_seen": position,
        "coordinator_version": int(coord.version),
        "model_parameters": len(saved_dtypes),
        "optimizer_state_entries": n_opt_state,
        "outer_momentum_entries": len(coord.momentum),
        "lr_mult": float(schedule(position)),
        "in_decay": bool(schedule.in_decay(position)),
        "fp8_decay_active": bool(coord.fp8_decay_active),
        "training_complete": bool(coord.training_complete),
        "checks": "tokenizer+manifest sha256, strict model load, optimizer load, coordinator load, finite weights",
    }
    del coord, optimizer, model
    return summary


def _embedding_centering(emb: Any) -> dict[str, Any]:
    """How centred the embedding rows are (``--mu-centering`` keeps the mean row near zero): a check, not a gate."""
    mean_row = emb.mean(dim=0)
    return {
        "mean_row_max_abs": float(mean_row.abs().max()),
        "row_rms": float(emb.pow(2).mean().sqrt()),
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m orrery.handback_cloud_to_local",
        description="Convert a cloud relay training state (or HF export) into a resume state for the local DiLoCo "
                    "coordinator run. Read-only on the run directory unless --write-latest.",
    )
    p.add_argument("--run-dir", type=Path, required=True, help="Local run directory (holds runs/, latest.json, cloud_relay/)")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--cloud-state", type=Path, help="Cloud training_state.pt (weights + inner optimizer)")
    src.add_argument("--cloud-hf-dir", type=Path, help="Cloud HF export dir (model.safetensors + config.json), weights only")
    p.add_argument("--cloud-tokens", type=int, default=None, help="Cloud tokens trained (required with --cloud-hf-dir)")
    p.add_argument("--cloud-step", type=int, default=None, help="Cloud optimizer steps (with --cloud-hf-dir; derived if possible)")
    p.add_argument("--local-state", type=Path, default=None,
                   help="Local hand-off state (default: handoff_receipt.state_file found under runs/*/)")
    p.add_argument("--out-dir", type=Path, required=True, help="New, empty directory for the state, run.json and receipt")
    p.add_argument("--inner-optimizer", choices=("auto", "carry", "fresh"), default="auto",
                   help="auto: carry the cloud Muon/AdamW moments when the optimizer matches exactly, else fresh")
    p.add_argument("--run-id", type=str, default=None, help="Run id recorded in the state (default: a new id)")
    p.add_argument("--write-latest", action="store_true",
                   help="Also back up and re-point <run-dir>/latest.json (needs --out-dir <run-dir>/runs/<run-id>)")
    p.add_argument("--no-source-sha256", action="store_true", help="Skip hashing the (multi-GB) source files")
    p.add_argument("--cloud-hf-repo", default=None, help="HF repo the cloud state was downloaded from (recorded)")
    p.add_argument("--cloud-hf-revision", default=None,
                   help="Immutable HF commit sha the cloud state was downloaded from (recorded in the phase record)")
    return p


def build_check_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m orrery.handback_cloud_to_local check-resume",
        description="Load a coordinator resume state through the trainer's loaders on CPU (no training step).",
    )
    p.add_argument("state", type=Path, help="State file to check (e.g. <out-dir>/milestone-cloud-handback.pt)")
    p.add_argument("--tokenizer-dir", type=Path, required=True, help="The run's --tokenizer-dir")
    p.add_argument("--data-dir", type=Path, required=True, help="The run's --data-dir (holds manifest.json)")
    p.add_argument("--expect-global-tokens", type=int, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["check-resume"]:
        cargs = build_check_parser().parse_args(argv[1:])
        try:
            summary = cpu_resume_check(cargs.state, tokenizer_dir=cargs.tokenizer_dir, data_dir=cargs.data_dir,
                                       expect_global_tokens=cargs.expect_global_tokens)
        except HandbackError as exc:
            print(f"RESUME CHECK FAILED: {exc}", file=sys.stderr, flush=True)
            return 3
        print(json.dumps(summary, indent=2), flush=True)
        return 0
    args = build_parser().parse_args(argv)
    try:
        receipt = convert(
            run_dir=args.run_dir,
            out_dir=args.out_dir,
            cloud_state=args.cloud_state,
            cloud_hf_dir=args.cloud_hf_dir,
            cloud_tokens=args.cloud_tokens,
            cloud_step=args.cloud_step,
            local_state=args.local_state,
            inner_optimizer=args.inner_optimizer,
            run_id=args.run_id,
            write_latest=args.write_latest,
            hash_sources=not args.no_source_sha256,
            cloud_hf_repo=args.cloud_hf_repo,
            cloud_hf_revision=args.cloud_hf_revision,
        )
    except HandbackError as exc:
        print(f"HANDBACK REFUSED: {exc}", file=sys.stderr, flush=True)
        return 2
    print(json.dumps({k: receipt[k] for k in ("run_id", "tokens", "step_mapping", "schedule_at_resume", "output")}, indent=2))
    print(f"Receipt: {Path(args.out_dir) / HANDBACK_RECEIPT_NAME}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
