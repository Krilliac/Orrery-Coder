"""CPU-only streaming verifier for Orrery expert packages. Requires NumPy.

Read ROOT/expert_K.safetensors or ROOT/eK_wsm_delta/expert_K.safetensors.
Every expert needs an adjacent receipt or a trusted --ledger entry. The default
scope is all 32 slots. With --base-dir, check L2(replacement - indexed base).
Otherwise check L2(payload). See --help for the limits and receipt formats.
"""

import argparse
from collections import defaultdict
from contextlib import ExitStack, contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np


HIDDEN_SIZE = 2048
INTERMEDIATE_SIZE = 5632
TENSOR_COUNT = 60
PARAM_COUNT = 692_060_160
EXPERT_IDS = range(32)
FILENAMES = {f"expert_{i}.safetensors" for i in EXPERT_IDS}
MAX_JSON_BYTES = 1 << 20
CHUNK_BYTES = 1 << 20
SCHEMA = "orrery-expert-integrity-ledger-v1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"duplicate JSON key {key[:120]!r}")
        result[key] = value
    return result


def reject_constant(value):
    raise ValueError(f"invalid JSON constant {value}")


def parse_object(raw):
    obj = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_object,
                     parse_constant=reject_constant)
    require(isinstance(obj, dict), "expected JSON object")
    return obj


@contextmanager
def checked_file(path):
    """Keep one file identity for the scan, including header and payload."""
    require(not path.is_symlink(), f"expected regular file: {path.name}")
    before = path.stat()
    require(stat.S_ISREG(before.st_mode) and not path.is_symlink(),
            f"expected regular file: {path.name}")
    with path.open("rb") as stream:
        def signature(info):
            return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns

        initial = signature(before)
        require(signature(os.fstat(stream.fileno())) == initial, f"{path.name} changed on open")
        yield stream, before.st_size
        require(signature(os.fstat(stream.fileno())) == signature(path.stat()) == initial,
                f"{path.name} changed during verification")


def read_small(path):
    with checked_file(path) as (stream, size):
        require(0 < size <= MAX_JSON_BYTES, f"invalid size of {path.name}")
        return read_exact(stream, size)


def read_exact(stream, size):
    data = stream.read(size)
    require(len(data) == size, f"truncated read: expected {size} bytes, got {len(data)}")
    return data


def read_header(stream, size):
    prefix = read_exact(stream, 8)
    length = int.from_bytes(prefix, "little")
    require(0 < length <= min(MAX_JSON_BYTES, size - 8), "invalid header length")
    raw = read_exact(stream, length)
    require(raw.startswith(b"{") and raw.rstrip(b" ").endswith(b"}"), "invalid header framing")
    tensors = parse_object(raw)
    meta = tensors.pop("__metadata__", {})
    require(isinstance(meta, dict) and all(isinstance(v, str) for v in meta.values()),
            "invalid header metadata")

    # Check the physical partition independently of JSON key order. This also
    # covers unselected spans in a shared base shard, without reading their data.
    spans = []
    for key, spec in tensors.items():
        offsets = spec.get("data_offsets") if isinstance(spec, dict) else None
        require(isinstance(offsets, list) and len(offsets) == 2
                and all(type(n) is int for n in offsets) and 0 <= offsets[0] < offsets[1],
                f"invalid data_offsets for {key[:120]}")
        spans.append((*offsets, key))
    spans.sort()
    cursor = 0
    for start, end, key in spans:
        require(start == cursor, f"gap or overlap at {key[:120]}")
        cursor = end
    require(cursor == size - 8 - length, "tensor extents disagree with file length")
    return prefix + raw, meta, tensors, spans


def expected_shapes(idx):
    return {
        f"model.trunk.{layer}.ffn.experts.{idx}.{proj}_proj.weight":
            [HIDDEN_SIZE, INTERMEDIATE_SIZE] if proj == "down" else [INTERMEDIATE_SIZE, HIDDEN_SIZE]
        for layer in range(20) for proj in ("down", "gate", "up")
    }


def validate_tensor(key, spec, expected):
    require(set(spec) == {"dtype", "shape", "data_offsets"} and spec["dtype"] == "BF16",
            f"expected a BF16 tensor descriptor for {key}")
    shape = spec["shape"]
    require(shape == expected and all(type(n) is int for n in shape), f"wrong shape for {key}")
    count = math.prod(shape)
    start, end = spec["data_offsets"]
    require(end - start == 2 * count, f"wrong BF16 byte length for {key}")
    return count


def validate_layout(idx, meta, tensors, expected):
    require(len(tensors) == TENSOR_COUNT, f"expected 60 tensors, found {len(tensors)}")
    if tensors.keys() != expected.keys():
        raise ValueError(f"wrong tensor layout, missing {min(expected.keys() - tensors.keys())}")
    for key, value in {"expert_idx": str(idx), "tensor_count": str(TENSOR_COUNT),
                       "param_count": str(PARAM_COUNT),
                       "format": "pt", "orrery_delta_schema": "expert-only-v1"}.items():
        require(key not in meta or meta[key] == value, f"wrong metadata {key}")
    params = sum(validate_tensor(k, tensors[k], shape) for k, shape in expected.items())
    require(params == PARAM_COUNT, f"expected {PARAM_COUNT} parameters, found {params}")
    return params


def base_views(stack, base_dir, weight_map, expected):
    """Resolve only the requested keys to checked, seekable base shard spans."""
    groups = defaultdict(list)
    for key in expected:
        shard = weight_map.get(key)
        require(isinstance(shard, str) and re.fullmatch(r"[A-Za-z0-9_.-]+\.safetensors", shard),
                f"missing or invalid base shard for {key}")
        groups[shard].append(key)
    views = {}
    for shard, keys in groups.items():
        stream, size = stack.enter_context(checked_file(base_dir / shard))
        header, _, tensors, _ = read_header(stream, size)
        for key in keys:
            require(key in tensors, f"base shard missing {key}")
            validate_tensor(key, tensors[key], expected[key])
            views[key] = stream, len(header) + tensors[key]["data_offsets"][0]
    return views


def decode_bf16(block, key):
    # Each little-endian word is the high half of an IEEE float32. Widen
    # before subtraction and squaring (even a finite BF16 can overflow FP32).
    bits = np.frombuffer(block, dtype="<u2").astype(np.uint32)
    bits <<= 16
    values = bits.view(np.float32)
    require(np.isfinite(values).all(), f"non-finite BF16 value in {key}")
    return values.astype(np.float64)


def measure(path, idx, base_dir, weight_map):
    with ExitStack() as stack:
        stream, size = stack.enter_context(checked_file(path))
        header, meta, tensors, spans = read_header(stream, size)
        expected = expected_shapes(idx)
        params = validate_layout(idx, meta, tensors, expected)
        base = base_views(stack, base_dir, weight_map, expected) if base_dir else None
        digest = hashlib.sha256(header)
        weights_sq, delta_sq = [], []
        for start, end, key in spans:
            if base:
                reference, offset = base[key]
                reference.seek(offset)
            for pos in range(start, end, CHUNK_BYTES):
                length = min(CHUNK_BYTES, end - pos)
                block = read_exact(stream, length)
                digest.update(block)
                values = decode_bf16(block, key)
                weights_sq.append(float(np.sum(np.square(values))))
                if base:
                    values -= decode_bf16(read_exact(reference, length), f"base {key}")
                    delta_sq.append(float(np.sum(np.square(values))))
        require(not stream.read(1), "unexpected trailing bytes")
    weights_l2 = math.sqrt(math.fsum(weights_sq))
    l2 = math.sqrt(math.fsum(delta_sq)) if base else weights_l2
    return {"size_bytes": size, "tensor_count": len(tensors), "param_count": params,
            "sha256": digest.hexdigest(), "weights_l2": weights_l2, "l2": l2,
            "metadata": {k: meta[k] for k in ("expert_idx", "tensor_count", "format",
                                               "orrery_delta_schema") if k in meta}}


def check_hash(value):
    require(isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{64}", value), "invalid SHA-256")
    return value.lower()


def check_fields(obj, fields):
    for key, expected in fields.items():
        actual = obj.get(key)
        require(type(actual) is type(expected) and actual == expected, f"incorrect receipt {key}")


def receipt_hash(path, row, specialist):
    obj = parse_object(read_small(path))
    idx = row["expert_idx"]
    if specialist:
        check_fields(obj, {"schema": "orrery-moe-8x1-cloud-specialist-receipt-v1",
                           "expert_idx": idx, "verify_append_updates_passed": True})
        obj = obj.get("delta_package")
        require(isinstance(obj, dict), "missing delta_package")
    fields = {key: row[key] for key in ("expert_idx", "tensor_count", "size_bytes")}
    for key, value in {"filename": row["filename"], "param_count": row["param_count"],
                       "schema": "orrery-expert-delta-v1"}.items():
        if specialist or key in obj:
            fields[key] = value
    check_fields(obj, fields)
    return check_hash(obj.get("sha256"))


def check_receipts(path, row, ledger):
    idx = row["expert_idx"]
    sources = {}
    if ledger is not None:
        require(path.name in ledger, "missing SHA-256 ledger entry")
        sources["ledger"] = ledger[path.name]
    for name in (f"SPECIALIST_E{idx}_RECEIPT.json", "delta_receipt.json"):
        receipt = path.with_name(name)
        if receipt.exists() or receipt.is_symlink():
            sources[name] = receipt_hash(receipt, row, name.startswith("SPECIALIST"))
    for receipt in (path.with_suffix(".sha256"), path.with_suffix(".safetensors.sha256")):
        if receipt.exists() or receipt.is_symlink():
            parts = read_small(receipt).decode("ascii").split()
            require(len(parts) == 1 or (len(parts) == 2 and parts[1] in (path.name, "*" + path.name)),
                    f"invalid file binding in {receipt.name}")
            sources[receipt.name] = check_hash(parts[0])
    row["receipts"] = sources
    require(sources, "missing SHA-256 receipt")
    for source, expected in sources.items():
        require(row["sha256"] == expected, f"SHA-256 mismatch against {source}")


def verify_one(args, idx, ledger, weight_map):
    filename = f"expert_{idx}.safetensors"
    row = {"expert_idx": idx, "filename": filename, "errors": []}
    try:
        flat = args.root / filename
        nested = args.root / f"e{idx}_wsm_delta" / filename
        flat_present = flat.exists() or flat.is_symlink()
        nested_present = nested.exists() or nested.is_symlink()
        path = nested if nested_present else flat
        require(path == flat or not flat_present, "ambiguous duplicate package")
        require(nested_present or flat_present, f"missing {filename}")
        require(path.resolve().is_relative_to(args.root.resolve()), "package outside root")
        row["path"] = path.relative_to(args.root).as_posix()
        row.update(measure(path, idx, args.base_dir, weight_map))
        l2 = row["l2"]
        if not (math.isfinite(l2) and l2 > 0 and args.min_l2 <= l2 <= args.max_l2):
            row["errors"].append(f"L2 {l2} must be positive and within [{args.min_l2}, {args.max_l2}]")
        check_receipts(path, row, ledger)
    except (OSError, ValueError, RuntimeError) as exc:
        row["errors"].append(str(exc))
    row["passed"] = not row["errors"]
    return row


def check_inventory(root):
    """Reject additional or misplaced expert files during full-scope audits."""
    for path in root.iterdir():
        if re.fullmatch(r"expert_\d+\.safetensors", path.name):
            require(path.name in FILENAMES, f"unexpected package {path.name}")
        match = re.fullmatch(r"e(\d+)_wsm_delta", path.name)
        if match and path.is_dir():
            require(path.resolve().is_relative_to(root.resolve()), f"directory outside root: {path.name}")
            for child in path.glob("expert_*.safetensors"):
                require(child.name in FILENAMES and child.name == f"expert_{match[1]}.safetensors",
                        f"unexpected package {path.name}/{child.name}")


def verify(args):
    report = {"schema": SCHEMA, "passed": False, "complete": False, "errors": [], "experts": [],
              "l2_kind": "replacement_minus_base" if args.base_dir else "payload",
              "min_l2": args.min_l2, "max_l2": args.max_l2}
    ledger = weight_map = None
    try:
        if args.ledger:
            ledger = parse_object(read_small(args.ledger))
            if ledger.get("schema") == SCHEMA:
                require(ledger.get("passed") is True, "prior ledger did not pass")
                ledger = ledger.get("hashes")
                require(isinstance(ledger, dict), "invalid prior ledger hashes")
            for name, value in ledger.items():
                require(name in FILENAMES, f"unexpected ledger entry {name[:120]}")
                ledger[name] = check_hash(value)
        if args.base_dir:
            weight_map = parse_object(read_small(args.base_dir / "model.safetensors.index.json")).get("weight_map")
            require(isinstance(weight_map, dict), "invalid base weight_map")
            report["base_dir"] = args.base_dir.name or str(args.base_dir)
    except (OSError, ValueError, RecursionError) as exc:
        report["errors"].append(str(exc))
        return report

    if len(args.experts) == len(EXPERT_IDS):
        try:
            check_inventory(args.root)
        except (OSError, ValueError, RuntimeError) as exc:
            report["errors"].append(str(exc))
    rows = [verify_one(args, i, ledger, weight_map) for i in sorted(args.experts)]
    report["experts"] = rows
    report["hashes"] = {r["filename"]: r["sha256"] for r in rows if r["passed"]}
    report["failed_experts"] = [r["expert_idx"] for r in rows if not r["passed"]]
    report["passed"] = not report["errors"] and not report["failed_experts"]
    report["complete"] = report["passed"] and len(rows) == len(EXPERT_IDS)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory with flat or eK_wsm_delta packages")
    parser.add_argument("--experts", type=int, nargs="+", default=EXPERT_IDS,
                        help="space-separated subset of 0..31 (default: all 32)")
    parser.add_argument("--base-dir", type=Path, help="reference with model.safetensors.index.json")
    parser.add_argument("--min-l2", type=float, default=0.0, help="inclusive minimum (zero always fails)")
    parser.add_argument("--max-l2", type=float, default=math.sqrt(PARAM_COUNT),
                        help="inclusive maximum (default: RMS <= 1)")
    parser.add_argument("--ledger", type=Path,
                        help="trusted filename-to-SHA256 JSON or prior passing report. Otherwise use "
                             "SPECIALIST_EK_RECEIPT.json, delta_receipt.json or .sha256 sidecars")
    parser.add_argument("--out", type=Path, help="new JSON report file (default: stdout)")
    args = parser.parse_args(argv)
    if len(set(args.experts)) != len(args.experts) or any(i not in EXPERT_IDS for i in args.experts):
        parser.error("expert indices must be distinct integers in 0..31")
    if not (0 <= args.min_l2 <= args.max_l2 and math.isfinite(args.max_l2) and args.max_l2 > 0):
        parser.error("expected finite 0 <= min-l2 <= max-l2 and max-l2 > 0")
    report = verify(args)
    output = json.dumps(report, indent=2, allow_nan=False)
    if args.out:
        try:
            with args.out.open("x", encoding="utf-8") as stream:
                print(output, file=stream)
        except OSError as exc:
            print(f"cannot write ledger: {exc}", file=sys.stderr)
            return 2
    else:
        print(output)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
