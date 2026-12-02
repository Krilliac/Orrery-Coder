"""Stream a dense Orrery safetensors checkpoint into a function-preserving sparse model.

The writer implements the documented safetensors header and C-order byte payload
format. Source tensors are read through safe_open.get_slice. Only source/target
parameter metadata and bounded contiguous tensor slabs are resident.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile

import torch
from safetensors import safe_open

from orrery.configuration_orrery import OrreryConfig
from orrery.modeling_orrery import OrreryForCausalLM
from orrery.release_hygiene import audit_release_json, sanitize_config_dict, write_clean_json, write_derived_card

DTYPES = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}
SIZES = {"F32": 4, "F16": 2, "BF16": 2}


def _source_identity(root, files, chunk_bytes):
    hashes, signatures = {}, {}
    for name in ("config.json", *files):
        path = root / name
        before = path.stat()
        signature = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for block in iter(lambda: source.read(chunk_bytes), b""):
                digest.update(block)
        after = path.stat()
        if signature != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
            raise ValueError(f"Source changed during fingerprinting: {name}")
        hashes[name], signatures[name] = digest.hexdigest(), signature
    return hashes, signatures


def _local_file(root: Path, name: str) -> Path:
    if not isinstance(name, str) or Path(name).name != name or not name.endswith(".safetensors"):
        raise ValueError("Expected a plain local safetensors shard filename")
    file = (root / name).resolve(strict=True)
    if file.parent != root:
        raise ValueError("Source shard resolves outside the model directory")
    return file


def _schema(config):
    with torch.device("meta"):
        model = OrreryForCausalLM(config)
    assert all(t.is_meta for t in model.state_dict().values())
    return {name: tuple(value.shape) for name, value in model.state_dict().items()}, model.parameter_summary()


def _source_tensors(root, stack):
    index = root / "model.safetensors.index.json"
    if index.is_file():
        data = json.loads(index.read_text(encoding="utf8"))
        mapping = data.get("weight_map")
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError("Invalid safetensors weight map")
        files = sorted(set(mapping.values()))
    else:
        if not (root / "model.safetensors").is_file():
            raise ValueError("Expected model.safetensors or its standard index")
        mapping, files = None, ["model.safetensors"]
    tensors = {}
    for name in files:
        file = _local_file(root, name)
        reader = stack.enter_context(safe_open(file, framework="pt", device="cpu"))
        for key in reader.keys():
            if key in tensors:
                raise ValueError(f"Duplicate source tensor: {key}")
            if mapping is not None and mapping.get(key) != name:
                raise ValueError(f"Source index does not identify tensor shard: {key}")
            view = reader.get_slice(key)
            tensors[key] = (view, tuple(view.get_shape()), view.get_dtype())
    if mapping is not None and set(mapping) != set(tensors):
        raise ValueError("Source index and shard tensor sets differ")
    return tensors, files


def _slabs(shape, max_elements):
    """Yield contiguous C-order slices, including rows wider than the cap."""
    if not shape:
        yield (), ()
        return
    axis = len(shape) - 1
    suffix = 1
    while axis > 0 and suffix * shape[axis] <= max_elements:
        suffix *= shape[axis]
        axis -= 1
    step = max(1, max_elements // suffix)
    prefixes = itertools.product(*(range(n) for n in shape[:axis]))
    for prefix in prefixes:
        for start in range(0, shape[axis], step):
            stop = min(shape[axis], start + step)
            yield (*prefix, slice(start, stop), *(slice(None) for _ in shape[axis+1:])), (stop-start, *shape[axis+1:])


def _plan(old, new, shapes, source):
    result, used = [], set()
    for name, shape in shapes.items():
        origin, mode = None, None
        if name in source and source[name][1] == shape:
            origin, mode = name, "copy"
        elif name == "lm_head.weight" and old.tie_word_embeddings:
            origin, mode = "model.embed_tokens.weight", "copy"
        elif ".ffn.shared_expert." in name:
            origin, mode = name.replace(".ffn.shared_expert.", ".ffn.ffn."), "copy"
        elif ".ffn.experts." in name:
            left, right = name.split(".ffn.experts.")
            suffix = right.split(".", 1)[1]
            origin = f"{left}.ffn.ffn.{suffix}"
            mode = "zero" if suffix.startswith("down_proj.") else "copy_noise"
        elif name.endswith(".ffn.router.weight"):
            mode = "normal"
        elif name.startswith("model.engram.") and not old.use_engram and new.use_engram:
            if name in ("model.engram.val_proj.weight", "model.engram.short_conv.conv.bias"):
                mode = "zero"
            elif name.endswith("_norm.weight"):
                mode = "ones"
            elif name == "model.engram.gate_bias":
                mode = "gate_bias"
            elif name == "model.engram.short_conv.conv.weight":
                mode = "conv_uniform"
            elif name in ("model.engram.table.weight", "model.engram.key_proj.weight"):
                mode = "normal"
        if mode is None:
            raise ValueError(f"No supported growth rule accounts for {name}: {shape}")
        if origin is not None:
            if origin not in source or source[origin][1] != shape:
                raise ValueError(f"Source tensor shape does not support {name}: {origin}")
            used.add(origin)
        result.append({"name": name, "shape": shape, "mode": mode, "source": origin})
    unused = set(source) - used
    if old.tie_word_embeddings:
        unused.discard("lm_head.weight")
    if unused:
        raise ValueError(f"Growth would drop source tensors: {sorted(unused)[:8]}")
    return result


def _tensor_chunks(item, source, dtype_name, chunk_bytes, seed, noise, initializer_range, stats):
    shape, mode, origin = item["shape"], item["mode"], item["source"]
    generator = torch.Generator(device="cpu")
    digest = hashlib.sha256(f"{seed}:{item['name']}".encode("utf8")).digest()
    generator.manual_seed(int.from_bytes(digest[:8], "little") % (2**63))
    dtype, size = DTYPES[dtype_name], SIZES[dtype_name]
    for selection, slab_shape in _slabs(shape, chunk_bytes // size):
        if mode in ("copy", "copy_noise"):
            part = source[origin][0][selection].contiguous()
            if mode == "copy_noise" and noise:
                part = part.clone()
                part.add_(torch.randn(slab_shape, dtype=dtype, generator=generator) * noise)
        elif mode == "normal":
            part = torch.randn(slab_shape, dtype=dtype, generator=generator) * initializer_range
        elif mode == "conv_uniform":
            bound = 1.0 / math.sqrt(shape[-1])
            part = torch.empty(slab_shape, dtype=dtype).uniform_(-bound, bound, generator=generator)
        else:
            value = {"zero": 0.0, "ones": 1.0, "gate_bias": -1.5}[mode]
            part = torch.full(slab_shape, value, dtype=dtype)
        if part.dtype != dtype or part.numel() * size > chunk_bytes:
            raise ValueError("Tensor slab exceeds the dtype or memory contract")
        if not torch.isfinite(part).all().item():
            raise ValueError(f"Nonfinite source or initialized tensor: {item['name']}")
        stats["max_chunk_bytes"] = max(stats["max_chunk_bytes"], part.numel() * size)
        stats["chunks_written"] += 1
        yield part.reshape(-1).view(torch.uint8).numpy()


def _write_shard(path, items, source, dtype_name, chunk_bytes, seed, noise, config, stats):
    offset, header = 0, {"__metadata__": {"format": "pt"}}
    for item in items:
        length = math.prod(item["shape"]) * SIZES[dtype_name]
        header[item["name"]] = {"dtype": dtype_name, "shape": list(item["shape"]), "data_offsets": [offset, offset+length]}
        offset += length
    encoded = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf8")
    encoded += b" " * (-len(encoded) % 8)
    with path.open("xb") as output:
        output.write(struct.pack("<Q", len(encoded)))
        output.write(encoded)
        for item in items:
            for slab in _tensor_chunks(item, source, dtype_name, chunk_bytes, seed, noise, config.initializer_range, stats):
                output.write(memoryview(slab))
        output.flush()
        os.fsync(output.fileno())
    if path.stat().st_size != 8 + len(encoded) + offset:
        raise RuntimeError(f"Safetensors payload length mismatch: {path.name}")
    # Re-open the completed header with the official parser before publishing.
    with safe_open(path, framework="pt", device="cpu") as reader:
        if set(reader.keys()) != {item["name"] for item in items}:
            raise RuntimeError("Written safetensors header differs from the planned tensor set")
    return offset


def stream_grow(src: Path, dst: Path, *, num_experts=5, top_k=2, engram_buckets=1835008,
                engram_dim=512, engram_heads=4, chunk_bytes=8*1024**2, shard_bytes=256*1024**2,
                seed=17, expert_init_noise=1e-3):
    src, dst = Path(src).resolve(strict=True), Path(dst).absolute()
    if dst.exists() or src == dst.resolve():
        raise ValueError("Choose a fresh destination distinct from the source")
    if isinstance(num_experts, bool) or num_experts < 2 or not 1 <= top_k <= num_experts:
        raise ValueError("Expected at least two experts and a valid top-k")
    if engram_buckets < 1 or engram_dim < 1 or engram_heads < 1 or engram_dim % engram_heads:
        raise ValueError("Invalid Engram bucket, dimension or head configuration")
    if chunk_bytes < 4 or shard_bytes < 4 or not math.isfinite(expert_init_noise) or expert_init_noise < 0:
        raise ValueError("Chunk/shard sizes and initialization noise must be valid")
    if sys.byteorder != "little":
        raise ValueError("This streaming writer requires a little-endian host")
    old = OrreryConfig.from_pretrained(src, local_files_only=True)
    if old.num_experts != 1 or old.use_engram:
        raise ValueError("Streaming growth supports a dense core without an existing expert bank or Engram")
    old_shapes, old_counts = _schema(old)
    config = old.to_dict()
    for key in ("num_hidden_layers", "transformers_version", "_name_or_path"):
        config.pop(key, None)
    config.update(num_experts=num_experts, num_experts_per_tok=top_k, use_engram=True,
                  engram_num_buckets=engram_buckets, engram_dim=engram_dim,
                  engram_num_heads=engram_heads, engram_device="cpu")
    new = OrreryConfig(**config)
    shapes, counts = _schema(new)
    stats = {"max_chunk_bytes": 0, "chunks_written": 0}
    with ExitStack() as stack:
        source, files = _source_tensors(src, stack)
        expected = set(old_shapes)
        if old.tie_word_embeddings and "lm_head.weight" not in source:
            expected.discard("lm_head.weight")
        if set(source) != expected:
            raise ValueError("Source tensor names differ from the declared dense Orrery architecture")
        for name, (_, shape, dtype) in source.items():
            if shape != old_shapes[name] or dtype not in DTYPES:
                raise ValueError(f"Unsupported source tensor shape or dtype: {name}")
        types = {value[2] for value in source.values()}
        if len(types) != 1:
            raise ValueError("Streaming growth requires one uniform FP32, FP16 or BF16 weight dtype")
        dtype_name = types.pop()
        items = _plan(old, new, shapes, source)
        tied_aliases = {}
        if new.tie_word_embeddings:
            # HF restores this shared Parameter after loading. Match its standard
            # serialization by storing the vocabulary matrix only once.
            tied_aliases["lm_head.weight"] = "model.embed_tokens.weight"
            if "lm_head.weight" in source:
                head, embed = source["lm_head.weight"][0], source["model.embed_tokens.weight"][0]
                for selection, _ in _slabs(shapes["lm_head.weight"], chunk_bytes // SIZES[dtype_name]):
                    if not torch.equal(head[selection], embed[selection]):
                        raise ValueError("Source declares tied embeddings but contains different head weights")
            items = [item for item in items if item["name"] not in tied_aliases]
        hashes, signatures = _source_identity(src, files, chunk_bytes)
        shards, current, size = [], [], 0
        for item in items:
            length = math.prod(item["shape"]) * SIZES[dtype_name]
            if current and size + length > shard_bytes:
                shards.append(current)
                current, size = [], 0
            current.append(item)
            size += length
        if current:
            shards.append(current)
        dst.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".orrery-grow-", dir=dst.parent) as scratch:
            pending = Path(scratch) / "model"
            pending.mkdir()
            weight_map, total = {}, 0
            for i, group in enumerate(shards, 1):
                filename = f"model-{i:05d}-of-{len(shards):05d}.safetensors"
                total += _write_shard(pending/filename, group, source, dtype_name, chunk_bytes,
                                      seed, expert_init_noise, new, stats)
                weight_map.update({item["name"]: filename for item in group})
            index = {"metadata": {"total_size": total}, "weight_map": weight_map}
            (pending/"model.safetensors.index.json").write_text(json.dumps(index, indent=2)+"\n", encoding="utf8")
            cfg = sanitize_config_dict(new.to_dict())
            cfg["dtype"] = str(DTYPES[dtype_name]).removeprefix("torch.")
            (pending/"config.json").write_text(json.dumps(cfg, indent=2)+"\n", encoding="utf8")
            for name in ("configuration_orrery.py", "modeling_orrery.py"):
                shutil.copy2(Path(__file__).with_name(name), pending/name)
            for name in ("generation_config.json", "tokenizer_build.json", "special_tokens_map.json",
                         "posttraining.json", "training_origin.json", "preferences.json"):
                if (src/name).is_file():
                    write_clean_json(src/name, pending/name)
            if (src/"tokenizer_config.json").is_file():
                write_clean_json(src/"tokenizer_config.json", pending/"tokenizer_config.json", kind="tokenizer_config")
            for file in ("tokenizer.json", "chat_template.jinja"):
                if (src/file).is_file():
                    shutil.copyfile(src/file, pending/file)
            write_derived_card(pending/"README.md", how="Stream-grown from a dense coding checkpoint; new experts require training.",
                               config=cfg)
            receipt = {"source": str(src), "source_shards": files, "src_params": old_counts,
                       "dst_params": counts, "dtype": dtype_name, "chunk_limit_bytes": chunk_bytes,
                       "shard_target_bytes": shard_bytes, "seed": seed, "expert_init_noise": expert_init_noise,
                       "source_sha256": hashes, "tied_aliases": tied_aliases,
                       "tensor_accounting": [{k: v for k, v in item.items() if k != "shape"} for item in items],
                       **stats}
            (pending/"growth.json").write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf8")
            problems = audit_release_json(pending)
            if problems:
                raise ValueError(problems)
            for name, expected in signatures.items():
                current = (src/name).stat()
                if expected != (current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns, current.st_ctime_ns):
                    raise ValueError(f"Source changed while growth was running: {name}")
            pending.rename(dst)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--dst", type=Path, required=True)
    parser.add_argument("--num-experts", type=int, default=5)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--engram-buckets", type=int, default=1835008)
    parser.add_argument("--engram-dim", type=int, default=512)
    parser.add_argument("--engram-heads", type=int, default=4)
    parser.add_argument("--chunk-mib", type=int, default=8)
    parser.add_argument("--shard-mib", type=int, default=256)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--expert-init-noise", type=float, default=1e-3)
    args = parser.parse_args()
    result = stream_grow(args.src, args.dst, num_experts=args.num_experts, top_k=args.top_k,
                         engram_buckets=args.engram_buckets, engram_dim=args.engram_dim,
                         engram_heads=args.engram_heads, chunk_bytes=args.chunk_mib*1024**2,
                         shard_bytes=args.shard_mib*1024**2, seed=args.seed, expert_init_noise=args.expert_init_noise)
    print(json.dumps({key: result[key] for key in ("src_params", "dst_params", "max_chunk_bytes", "chunks_written")}))


if __name__ == "__main__":
    main()
