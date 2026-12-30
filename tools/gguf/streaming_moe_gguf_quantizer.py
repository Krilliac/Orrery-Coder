#!/usr/bin/env python3
"""Single-worker GGUF v3 quantizer for Orrery glm4moe 8/16 experts. CPU NumPy.

Usage: streaming_moe_gguf_quantizer.py --expected-experts 8|16 INPUT OUTPUT TIER
The optional overrides are assertions of the deployment policy. No imatrix,
re-quantization, GPU backends, checkpoint loader or memory-mapped I/O.

Adapted from phase2/quantize_gguf_streaming_nommap.py, 2026-12-28.
TIER: BF16, Q8_0, Q6_K, Q5_K_M, Q4_K_M. This explicit Orrery policy
uses the phase2 block encoders; it is not a claim of identical llama-quantize
optimization. Every conversion owns its temporary output and publishes only
after validation. Functions run synchronously on the calling CPU thread.
"""
from __future__ import annotations

import os
import sys
import threading

sys.dont_write_bytecode = True
os.environ.update(CUDA_VISIBLE_DEVICES="-1", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="",
                  OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  BLIS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
mmap_attempts = 0
_hook_registered = False
_audit_installed = False
_thread_audit = threading.local()


def audit(event, args):
    global mmap_attempts
    if event == "mmap.__new__":
        mmap_attempts += 1
        raise RuntimeError("mmap is prohibited")
    if event == "import" and args[0].split(".")[0] in {"torch", "cupy", "pycuda", "tensorflow", "jax"}:
        raise RuntimeError("GPU-capable libraries are prohibited")


def _dispatch_audit(event, args):
    if _audit_installed or getattr(_thread_audit, "depth", 0) > 0:
        audit(event, args)


def _ensure_audit_hook():
    global _hook_registered
    if not _hook_registered:
        sys.addaudithook(_dispatch_audit)
        _hook_registered = True


def install_audit():
    """Install the irreversible process-wide audit for standalone CLI execution."""
    global _audit_installed
    _ensure_audit_hook()
    _audit_installed = True


if __name__ == "__main__":
    install_audit()

import argparse
from collections import Counter
import ctypes
from dataclasses import dataclass
import json
from math import prod
from pathlib import Path
import re
import stat
import struct
import tempfile

if sys.flags.no_site:
    # The Windows launcher runs -I -B -S. Do not execute sitecustomize or .pth files.
    import sysconfig
    sys.path.append(sysconfig.get_path("platlib"))

import numpy as np

MIB = 1 << 20
CHUNK_VALUES = 256 * 1024  # 1 MiB FP32, 512 KiB BF16. Always whole blocks.
# Canonical enums verified against llama.h and gguf/constants.py in the local
# llama-cpp-upstream source (MOSTLY_* file enums, not GGML tensor type enums).
FILE_TYPES = {"BF16": 32, "Q8_0": 7, "Q6_K": 18, "Q5_K_M": 17, "Q4_K_M": 15}
GGML_QNT_VERSION = 2  # Verified in local upstream ggml/include/ggml.h.
F32, F16, Q8, Q4K, Q5K, Q6K, BF16 = 0, 1, 8, 12, 13, 14, 30
# GGML type -> (name, elements per block, bytes per block)
TYPES = {F32: ("F32", 1, 4), F16: ("F16", 1, 2), BF16: ("BF16", 1, 2),
         Q8: ("Q8_0", 32, 34), Q4K: ("Q4_K", 256, 144),
         Q5K: ("Q5_K", 256, 176), Q6K: ("Q6_K", 256, 210)}
KV_WIDTH = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
KV_STRING, KV_ARRAY = 8, 9
MAX_META = 64 * MIB


def peak_rss_mib():
    if sys.platform == "linux":
        # RUSAGE_SELF.ru_maxrss can retain the pre-exec parent's high-water
        # mark across fork/exec. VmHWM belongs to this executable's address
        # space and still records allocations released before measurement.
        # No current-RSS or zero fallback: missing/invalid evidence must
        # fail closed before publishing an artifact.
        with Path("/proc/self/status").open("rb") as status:
            for line in status:
                if line.startswith(b"VmHWM:"):
                    fields = line[len(b"VmHWM:"):].split()
                    if (len(fields) == 2 and fields[1] == b"kB"
                            and fields[0].isdigit() and int(fields[0]) > 0):
                        return int(fields[0]) / 1024
                    break
        raise RuntimeError("cannot measure Linux peak RSS")
    if os.name != "nt":
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (MIB if sys.platform == "darwin" else 1024)
    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_uint32), ("faults", ctypes.c_uint32),
                    ("peak", ctypes.c_size_t), ("other", ctypes.c_size_t * 7)]
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    get = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
    get.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_uint32]
    if not get(ctypes.c_void_p(-1), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return counters.peak / MIB


def aligned(n):
    return (n + 31) & ~31


def read_exact(src, n):
    if not 0 <= n <= MIB:
        raise ValueError("unbounded read")
    data = src.read(n)
    if len(data) != n:
        raise ValueError("truncated GGUF")
    return data


def read_name(src, limit):
    size, = struct.unpack("<Q", read_exact(src, 8))
    if not 0 < size <= limit:
        raise ValueError("invalid GGUF name length")
    name = read_exact(src, size).decode("utf-8")
    if "\0" in name:
        raise ValueError("NUL in name")
    return name


def pack_name(name):
    data = name.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def relay(src, dst, size):
    if size > MAX_META - src.tell():
        raise ValueError("oversized metadata")
    while size:
        part = min(size, MIB)
        dst.write(read_exact(src, part))
        size -= part


def copy_metadata(src, dst, count, tier):
    """Preserve opaque strings, array order and numeric bit patterns verbatim."""
    fields = {"general.architecture": KV_STRING, "general.file_type": 4, "general.alignment": 4,
              "general.quantization_version": 4,
              "glm4moe.block_count": 4, "glm4moe.expert_count": 4, "glm4moe.expert_used_count": 4,
              "glm4moe.attention.value_residual": 7, "glm4moe.attention.value_residual_per_head": 7,
              "glm4moe.nextn_predict_layers": 4, "split.count": 2}
    seen, info = set(), {}
    for _ in range(count):
        if src.tell() > MAX_META:
            raise ValueError("oversized metadata")
        key = read_name(src, 1024)
        if key in seen:
            raise ValueError("duplicate metadata key")
        seen.add(key)
        tag, = struct.unpack("<I", read_exact(src, 4))
        if tag != fields.get(key, tag):
            raise ValueError(f"wrong metadata type for {key}")
        dst.write(pack_name(key) + struct.pack("<I", tag))
        if key == "general.architecture":
            arch = read_name(src, 64)
            info[key] = arch
            dst.write(pack_name(arch))
        elif tag in KV_WIDTH:
            raw = read_exact(src, KV_WIDTH[tag])
            if key in fields:
                info[key] = int.from_bytes(raw, "little")
            if key == "general.file_type":
                raw = struct.pack("<I", FILE_TYPES[tier])
            if key == "general.quantization_version" and tier != "BF16":
                raw = struct.pack("<I", GGML_QNT_VERSION)
            if tag == 7 and raw[0] > 1:
                raise ValueError("invalid GGUF boolean")
            dst.write(raw)
        else:
            n = 1
            if tag == KV_ARRAY:
                raw = read_exact(src, 12)
                tag, n = struct.unpack("<IQ", raw)
                dst.write(raw)
            if tag == KV_STRING:
                if n > MAX_META // 8:
                    raise ValueError("oversized string array")
                for _ in range(n):
                    length = read_exact(src, 8)
                    dst.write(length)
                    relay(src, dst, struct.unpack("<Q", length)[0])
            elif tag in KV_WIDTH:
                relay(src, dst, n * KV_WIDTH[tag])
            else:
                raise ValueError("unsupported metadata type")
    info["added_quantization_version"] = tier != "BF16" and "general.quantization_version" not in seen
    if info["added_quantization_version"]:
        if count >= 16384:
            raise ValueError("metadata count limit prevents adding quantization_version")
        dst.write(pack_name("general.quantization_version") + struct.pack("<II", 4, GGML_QNT_VERSION))
    if dst.tell() > MAX_META:
        raise ValueError("oversized output metadata")
    if info.get("general.architecture") != "glm4moe":
        raise ValueError("expected glm4moe architecture")
    if info.get("general.file_type") not in (0, 32):
        raise ValueError("expected F32 or BF16 general.file_type")
    if info.get("general.alignment", 32) != 32:
        raise ValueError("expected 32-byte alignment")
    if info.get("split.count", 1) != 1:
        raise ValueError("split GGUF is unsupported")
    if not 1 <= info.get("glm4moe.block_count", 0) <= 4096:
        raise ValueError("invalid or missing block_count")
    if info.get("glm4moe.expert_count") not in (8, 16) or info.get("glm4moe.expert_used_count") != 2:
        raise ValueError("expected explicit eight or sixteen experts and top_k=2")
    if info.get("glm4moe.attention.value_residual_per_head") or info.get("glm4moe.nextn_predict_layers"):
        raise ValueError("expected scalar ResFormer without next-token prediction layers")
    return info


def target_type(name, dims, tier, layers, experts=8):
    """Validate tensor shapes and return the documented mixed precision policy.

    Vectors and routers remain F32. BF16 matrices use BF16; quantized tiers
    retain phase2's first-layer V F16 and K/V Q8 policy. Q6_K uses Q6 for
    remaining matrices. Q5_K_M uses Q5 plus the same selected Q6 down-proj
    and Q6 embedding/output policy as Q4_K_M. Q4_K_M is unchanged.
    """
    if tier not in FILE_TYPES or experts not in (8, 16):
        raise ValueError("unsupported tier or expert count")
    layer = None
    suffix = name
    if name.startswith("blk."):
        match = re.fullmatch(r"blk\.(0|[1-9][0-9]*)\.(.+)", name)
        if not match or (layer := int(match[1])) >= layers:
            raise ValueError(f"bad layer in {name}")
        suffix = match[2]
    if suffix in ("attn_v_residual.weight", "value_lam", "value_lam.weight") and dims != (1,):
        raise ValueError("invalid ResFormer scalar")
    if suffix == "attn_v_residual.weight" and not layer:
        raise ValueError("invalid ResFormer scalar")
    if suffix == "ffn_gate_inp.weight" and (len(dims) != 2 or dims[1] != experts):
        raise ValueError("invalid router shape")
    if suffix == "exp_probs_b.bias" and dims != (experts,):
        raise ValueError("invalid router bias shape")
    if suffix.endswith("_exps.weight") and (len(dims) != 3 or dims[2] != experts):
        raise ValueError("invalid expert stack")
    if (suffix in ("token_embd.weight", "output.weight", "attn_q.weight", "attn_k.weight",
                   "attn_v.weight", "attn_output.weight") or suffix.endswith("_shexp.weight")) and len(dims) != 2:
        raise ValueError(f"invalid matrix rank for {name}")
    if suffix.endswith("_norm.weight") and len(dims) != 1:
        raise ValueError(f"invalid norm rank for {name}")
    if len(dims) == 1 or suffix == "ffn_gate_inp.weight":
        return F32
    if tier == "BF16":
        return BF16
    if name == "blk.0.attn_v.weight":
        return F16
    if tier == "Q8_0" or suffix in ("attn_k.weight", "attn_v.weight"):
        return Q8
    if tier == "Q6_K":
        return Q6K
    if name in ("token_embd.weight", "output.weight"):
        return Q6K
    if suffix == "attn_output.weight":
        return Q5K
    if layer is not None and suffix in ("ffn_down_exps.weight", "ffn_down_shexp.weight"):
        first = layers // 8
        if layer < first or layer >= 7 * layers // 8 or (layer - first) % 3 == 2:
            return Q6K
    return Q5K if tier == "Q5_K_M" else Q4K


@dataclass(frozen=True)
class Tensor:
    """Immutable owned tensor metadata; no borrowed buffers or thread state."""
    name: str
    elements: int
    src_type: int
    dst_type: int
    src_offset: int
    dst_offset: int


def write_header(src, dst, tier, overrides, expected_experts=None):
    header = read_exact(src, 24)
    magic, version, n_tensors, n_kv = struct.unpack("<4sIQQ", header)
    if (magic, version) != (b"GGUF", 3):
        raise ValueError("expected little-endian GGUF v3")
    if not 1 <= n_tensors <= 16384 or not 1 <= n_kv <= 16384:
        raise ValueError("invalid GGUF counts")
    dst.write(header)
    info = copy_metadata(src, dst, n_kv, tier)
    if info["added_quantization_version"]:
        metadata_end = dst.tell()
        dst.seek(16)
        dst.write(struct.pack("<Q", n_kv + 1))
        dst.seek(metadata_end)
    if expected_experts is not None and info["glm4moe.expert_count"] != expected_experts:
        raise ValueError("source expert_count does not match --expected-experts")
    layers = info["glm4moe.block_count"]
    names, tensors = set(), []
    src_end = dst_end = 0
    for _ in range(n_tensors):
        name = read_name(src, 63)
        if name in names:
            raise ValueError(f"duplicate tensor {name}")
        names.add(name)
        rank, = struct.unpack("<I", read_exact(src, 4))
        if rank not in (1, 2, 3):
            raise ValueError("invalid tensor rank")
        shape = read_exact(src, 8 * rank)
        dims = struct.unpack(f"<{rank}Q", shape)
        if not all(0 < d < 2**31 for d in dims) or prod(dims) >= 2**60:
            raise ValueError("invalid tensor dimensions")
        typ, offset = struct.unpack("<IQ", read_exact(src, 12))
        if typ not in (BF16, F32):
            raise ValueError(f"unsupported source tensor type for {name}")
        if offset != aligned(src_end):
            raise ValueError(f"invalid tensor offset for {name}")
        new = target_type(name, dims, tier, layers, info["glm4moe.expert_count"])
        label, block, size = TYPES[new]
        if dims[0] % block:
            raise ValueError(f"{name}: row width {dims[0]} not divisible by {block}")
        if name in overrides and overrides[name] != label:
            raise ValueError(f"override conflicts with protected policy for {name}")
        dst_offset = aligned(dst_end)
        elements = prod(dims)
        tensors.append(Tensor(name, elements, typ, new, offset, dst_offset))
        src_end = offset + elements * TYPES[typ][2]
        dst_end = dst_offset + elements // block * size
        if max(src_end, dst_end) >= 2**63:
            raise ValueError("tensor data size overflow")
        dst.write(pack_name(name) + struct.pack("<I", rank) + shape + struct.pack("<IQ", new, dst_offset))
    if set(overrides) - names:
        raise ValueError("unknown override tensor")
    if info.get("glm4moe.attention.value_residual"):
        if (layers < 2 or "blk.0.attn_v.weight" not in names
                or any(f"blk.{i}.attn_v_residual.weight" not in names for i in range(1, layers))
                or any(n.endswith((".attn_v.bias", ".attn_qkv.bias")) for n in names)):
            raise ValueError("incomplete or unsupported ResFormer inventory")
    src_start = aligned(src.tell())
    dst_start = aligned(dst.tell())
    read_exact(src, src_start - src.tell())
    dst.write(bytes(dst_start - dst.tell()))
    length = os.fstat(src.fileno()).st_size - src_start
    if length not in (src_end, aligned(src_end)):
        raise ValueError("truncated GGUF or unexpected trailing data")
    return tensors, src_start, length, aligned(dst_end), info["glm4moe.expert_count"], dst_start


def scale16(ideal):
    # Avoid division by zero for empty groups. For positive subnormal steps
    # use the smallest representable nonzero FP16, never an infinite inverse.
    return np.where(ideal > 0, np.maximum(ideal, 2.0**-24), 0).astype("<f2")


def ratio(num, den):
    return np.divide(num, den, out=np.zeros_like(num), where=den != 0)


def pack_q8(values):
    x = values.reshape(-1, 32)
    d = scale16(np.abs(x).max(axis=1) / 127)
    q = np.rint(ratio(x, d.astype(np.float32)[:, None])).clip(-127, 127).astype(np.int8)
    out = np.empty((len(x), 34), np.uint8)
    out[:, :2] = d.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out


def pack_affine(values, five):
    """Q4_K/Q5_K: eight affine groups with two shared FP16 scale factors."""
    x = values.reshape(-1, 8, 32)
    levels = 31 if five else 15
    minima = np.maximum(-x.min(axis=2), 0)
    steps = (np.maximum(x.max(axis=2), 0) + minima) / levels
    # One least-squares refinement of each non-constant group's range.
    codes = np.rint(ratio(x + minima[..., None], steps[..., None])).clip(0, levels)
    center = codes.mean(axis=2)
    centered = codes - center[..., None]
    variance = (centered * centered).sum(axis=2)
    slope = ratio((centered * x).sum(axis=2), variance)
    intercept = slope * center - x.mean(axis=2)
    use = (variance > 0) & (slope > 0) & (intercept >= 0)
    steps = np.where(use, slope, steps)
    minima = np.where(use, intercept, minima)
    d = scale16(steps.max(axis=1) / 63)
    dm = scale16(minima.max(axis=1) / 63)
    df, mf = d.astype(np.float32)[:, None], dm.astype(np.float32)[:, None]
    sc = np.rint(ratio(steps, df)).clip(0, 63).astype(np.uint8)
    mn = np.rint(ratio(minima, mf)).clip(0, 63).astype(np.uint8)
    # Refit integer quants using the actual rounded scales as stored.
    q = np.rint(ratio(x + (mf * mn)[..., None], (df * sc)[..., None])).clip(0, levels).astype(np.uint8)
    out = np.empty((len(x), 176 if five else 144), np.uint8)
    out[:, :2] = d.view(np.uint8).reshape(-1, 2)
    out[:, 2:4] = dm.view(np.uint8).reshape(-1, 2)
    out[:, 4:8] = sc[:, :4] | ((sc[:, 4:] >> 4) << 6)
    out[:, 8:12] = mn[:, :4] | ((mn[:, 4:] >> 4) << 6)
    out[:, 12:16] = (sc[:, 4:] & 15) | (mn[:, 4:] << 4)
    if five:
        bits = np.arange(8, dtype=np.uint8)[None, :, None]
        out[:, 16:48] = np.bitwise_or.reduce((q >> 4) << bits, axis=1)
    out[:, -128:] = ((q[:, ::2] & 15) | (q[:, 1::2] << 4)).reshape(-1, 128)
    return out


def pack_q6(values):
    """Q6_K: 16 signed-scale groups, low nibbles plus 2-bit high planes."""
    x = values.reshape(-1, 16, 16)
    steps = np.maximum(-x.min(axis=2) / 32, x.max(axis=2) / 31)
    d = scale16(steps.max(axis=1) / 127)
    df = d.astype(np.float32)[:, None]
    sc = np.rint(ratio(steps, df)).clip(0, 127).astype(np.uint8)
    q = (np.rint(ratio(x, (df * sc)[..., None])).clip(-32, 31) + 32).astype(np.uint8)
    q = q.reshape(-1, 2, 4, 32)
    out = np.empty((len(x), 210), np.uint8)
    out[:, :128] = ((q[:, :, :2] & 15) | (q[:, :, 2:] << 4)).reshape(-1, 128)
    bits = np.array([0, 2, 4, 6], dtype=np.uint8)[None, None, :, None]
    out[:, 128:192] = np.bitwise_or.reduce((q >> 4) << bits, axis=2).reshape(-1, 64)
    out[:, 192:208] = sc
    out[:, 208:] = d.view(np.uint8).reshape(-1, 2)
    return out


def encode(raw, tensor):
    if tensor.src_type == BF16:
        values = (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4")
    else:
        values = np.frombuffer(raw, "<f4")
    if not np.isfinite(values).all():
        raise ValueError(f"nonfinite source in {tensor.name}")
    kind = tensor.dst_type
    if kind == F32:
        return values
    if kind == BF16:
        if tensor.src_type == BF16:
            return np.frombuffer(raw, "<u2")
        # Round finite IEEE F32 to nearest BF16, ties to the even low bit.
        bits = values.view("<u4")
        rounded = ((bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16).astype("<u2")
        if ((rounded & 0x7F80) == 0x7F80).any():
            raise ValueError(f"BF16 overflow in {tensor.name}")
        return rounded
    if kind == F16:
        return values.astype("<f2")
    if kind == Q8:
        return pack_q8(values)
    if kind == Q6K:
        return pack_q6(values)
    return pack_affine(values, kind == Q5K)


def stream(src, dst, tier, overrides, expected_experts=None):
    tensors, src_start, data_size, expected, experts, dst_start = write_header(
        src, dst, tier, overrides, expected_experts)
    chunks = largest = 0
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        for tensor in tensors:
            read_exact(src, src_start + tensor.src_offset - src.tell())
            dst.write(bytes(dst_start + tensor.dst_offset - dst.tell()))
            remaining = tensor.elements
            _, block, size = TYPES[tensor.dst_type]
            while remaining:
                n = min(remaining, CHUNK_VALUES)
                count = n * TYPES[tensor.src_type][2]
                payload = encode(read_exact(src, count), tensor)
                if payload.nbytes != n // block * size or dst.write(memoryview(payload).cast("B")) != payload.nbytes:
                    raise OSError(f"block size or write mismatch for {tensor.name}")
                remaining -= n
                largest = max(largest, count)
                chunks += 1
    read_exact(src, src_start + data_size - src.tell())
    if src.read(1) or aligned(dst.tell() - dst_start) != expected:
        raise ValueError("unexpected final size")
    dst.write(bytes(dst_start + expected - dst.tell()))
    return {"tier": tier, "expert_count": experts, "tensors": len(tensors), "chunks": chunks, "max_read_bytes": largest,
            "data_offset": dst_start, "source_data_offset": src_start, "file_bytes": dst.tell(),
            "types": dict(Counter(TYPES[t.dst_type][0] for t in tensors))}


def quantize(source, output, tier, overrides=None, expected_experts=None):
    """Stream one regular source; own and remove temporary output on failure.

    At most 1 MiB payload reads; metadata capped at 64 MiB, 16384 tensors;
    observed process peak RSS must remain below 250 MiB. No threads spawned.
    """
    _ensure_audit_hook()
    _thread_audit.depth = getattr(_thread_audit, "depth", 0) + 1
    try:
        if tier not in FILE_TYPES:
            raise ValueError("unsupported tier")
        if expected_experts is not None and expected_experts not in (8, 16):
            raise ValueError("expected expert count must be eight or sixteen")
        source, output = Path(source), Path(output)
        if os.path.lexists(output):
            raise FileExistsError("output already exists")
        if not stat.S_ISREG(source.stat().st_mode):
            raise ValueError("input must be a regular file")
        with source.open("rb", buffering=256 * 1024) as src:
            temp = tempfile.NamedTemporaryFile(dir=output.parent, prefix=".gguf-", suffix=".partial",
                                               mode="wb", buffering=256 * 1024, delete=False)
            cleanup = True
            try:
                with temp as dst:
                    before = os.fstat(src.fileno())
                    receipt = stream(src, dst, tier, overrides or {}, expected_experts)
                    dst.flush()
                    os.fsync(dst.fileno())
                    after = os.fstat(src.fileno())
                    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                        raise ValueError("input changed during conversion")
                    if os.fstat(dst.fileno()).st_size != receipt["file_bytes"]:
                        raise OSError("wrong output length")
                peak = peak_rss_mib()
                if peak >= 250 or mmap_attempts:
                    raise RuntimeError("quantizer resource limit violated")
                # No overwrite, even if another writer won the race after lexists().
                if os.name == "nt":
                    os.rename(temp.name, output)
                    cleanup = False
                else:
                    os.link(temp.name, output)
                return dict(receipt, peak_rss_mib=peak, mmap_attempts=mmap_attempts, gpu_vram_mib=0.0)
            finally:
                if cleanup:
                    Path(temp.name).unlink(missing_ok=True)
    finally:
        _thread_audit.depth -= 1


def main():
    install_audit()
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--tensor-type", action="append", default=[], metavar="NAME=TYPE")
    parser.add_argument("--expected-experts", type=int, choices=(8, 16), required=True)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("tier", type=str.upper, choices=FILE_TYPES)
    args = parser.parse_args()
    overrides = {}
    for spec in args.tensor_type:
        name, sep, kind = spec.partition("=")
        if not sep or not name or not kind or name in overrides:
            parser.error("invalid or duplicate --tensor-type")
        overrides[name] = kind.upper()
    try:
        print(json.dumps(quantize(args.input, args.output, args.tier, overrides, args.expected_experts), sort_keys=True))
    except (ValueError, RuntimeError, OSError, ArithmeticError, struct.error) as exc:
        parser.exit(2, f"quantization failed: {exc}\n")


if __name__ == "__main__":
    main()
