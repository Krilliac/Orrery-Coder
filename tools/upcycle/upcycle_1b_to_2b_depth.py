"""Expand a dense Orrery trunk on CPU. The output is a fresh, model-only checkpoint.

Put the Orrery-Coder checkout on PYTHONPATH. Input is an Orrery trainer ZIP
(.pt) or a local directory containing config.json and HF safetensors.
No checkpoint code is imported and no file is memory-mapped.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import uuid
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.dont_write_bytecode = True

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch
from safetensors.torch import save

from orrery.configuration_orrery import OrreryConfig
from orrery.export_checkpoint_cpu_gguf import ScopedNoMmapGuard, StreamingPtZipStore
from orrery.modeling_orrery import OrreryForCausalLM, unfuse_projection_state_dict

TensorItems = Iterable[tuple[str, torch.Tensor]]
EMBED = "model.embed_tokens.weight"
HEAD = "lm_head.weight"
OUTPUTS = {"mixer.o_proj.weight", "ffn.ffn.down_proj.weight"}
# The first GQA block supplies V. Only subsequent blocks have these parameters.
MIX_INIT = {
    "mixer.value_lam": 1.0,
    "mixer.vres_gate_norm.weight": 1.0,
    "mixer.vres_gate_proj.weight": 0.0,
    "mixer.vres_gate_proj.bias": 0.0,
}
DTYPES = {"F32": torch.float32, "BF16": torch.bfloat16, "F16": torch.float16}
MAX_HEADER = 16 << 20


def layer_plan(depth: int, target_layers: int) -> list[range]:
    """Each range starts with a retained block followed by its new copies."""
    if type(depth) is not int or depth < 1:
        raise ValueError("Source depth must be a positive integer")
    if type(target_layers) is not int or target_layers <= depth:
        raise ValueError("target_layers must be an integer greater than source depth")
    return [range(i * target_layers // depth, (i + 1) * target_layers // depth)
            for i in range(depth)]


def expanded_config(config: OrreryConfig, target_layers: int) -> OrreryConfig:
    """Keep width, head layout, tying, RoPE, and every other forward setting."""
    depth = config.num_trunk_layers
    layer_plan(depth, target_layers)
    if (config.num_experts != 1 or config.num_recursions != 1
            or config.num_prelude_layers or config.num_coda_layers
            or config.trunk_layer_types != ["gqa"] * depth
            or config.num_hidden_layers != depth):
        raise ValueError("Expected a single-pass, dense GQA trunk without prelude or coda")
    if (config.unet_skips or config.value_embeds or config.use_engram
            or config.has_delta_pillars or config.has_v3_pillars
            or config.use_cplm_head or config.mtp_steps):
        raise ValueError("Unsupported skips, value tables, memory or auxiliary heads")
    data = config.to_dict()
    data.update(num_trunk_layers=target_layers, num_hidden_layers=target_layers,
                trunk_layer_types=["gqa"] * target_layers)
    return OrreryConfig.from_dict(data)


def _schema(config: OrreryConfig) -> dict[str, torch.Tensor]:
    # Let the installed architecture specify exact names, shapes and gate layout.
    # Meta tensors carry no weights, even for the full-size model.
    with torch.device("meta"):
        return dict(OrreryForCausalLM(deepcopy(config)).state_dict())


def _canonical(items: TensorItems, config: OrreryConfig) -> Iterator[tuple[str, torch.Tensor]]:
    for name, value in items:
        if value.device.type != "cpu" or value.dtype not in DTYPES.values():
            raise ValueError(f"Expected CPU FP32, FP16 or BF16 weights for {name}")
        value = value.detach().contiguous()
        if name.endswith((".mixer.qkv_proj.weight", ".gate_up_proj.weight")):
            yield from unfuse_projection_state_dict({name: value}, config).items()
        else:
            yield name, value


def _expand(old: OrreryConfig, new: OrreryConfig, items: TensorItems) -> Iterator[tuple[str, torch.Tensor]]:
    """Consume each source tensor once. Retained tensors are never rescaled."""
    plan = layer_plan(old.num_trunk_layers, new.num_trunk_layers)
    expected = _schema(old)
    pending = _schema(new)
    tied = old.tie_word_embeddings
    if tied:
        del pending[HEAD]  # HF safetensors stores the shared tensor only once.
    signatures = {}
    gate_dtypes = {}
    for name, value in _canonical(items, old):
        spec = expected.pop(name, None)
        if spec is None or spec.shape != value.shape:
            raise ValueError(f"Unexpected, duplicate or misshaped source tensor: {name}")
        if any(not torch.isfinite(part).all() for part in value.view(-1).split(1 << 20)):
            raise ValueError(f"Nonfinite source tensor: {name}")
        if tied and name in (EMBED, HEAD):
            # Compare a redundant head without retaining the entire embedding.
            signatures[name] = (value.dtype, hashlib.sha256(value.view(torch.uint8).numpy()).digest())
            if name == HEAD:
                continue
        if not name.startswith("model.trunk."):
            pending.pop(name)
            yield name, value
            continue

        _, _, index, suffix = name.split(".", 3)
        positions = plan[int(index)]
        if suffix in MIX_INIT:
            gate_dtypes[suffix] = value.dtype
        for j in positions:
            key = f"model.trunk.{j}.{suffix}"
            if j == positions.start:
                result = value
            elif suffix in OUTPUTS:
                result = torch.zeros_like(value)
            elif suffix in MIX_INIT:
                continue  # Initialized below, including copies of the gate-free first block.
            else:
                result = value.clone()
            pending.pop(key)
            yield key, result

    if tied:
        expected.pop(HEAD, None)
        if HEAD in signatures and signatures[HEAD] != signatures.get(EMBED):
            raise ValueError("Tied LM head differs from the embedding")
    if expected:
        raise ValueError(f"Missing source tensors: {sorted(expected)[:4]}")
    inserted = {j for group in plan for j in group[1:]}
    for name, spec in pending.items():
        _, _, index, suffix = name.split(".", 3)
        if int(index) not in inserted or suffix not in MIX_INIT:
            raise ValueError(f"Missing target tensor: {name}")
        # Dynamic gates start at sigmoid(0). Zero o_proj makes the branch
        # exactly silent without saturating or disabling the trainable gate.
        yield name, torch.full(spec.shape, MIX_INIT[suffix], device="cpu",
                               dtype=gate_dtypes.get(suffix, spec.dtype))


def upcycle_state_dict(config: OrreryConfig, state_dict: Mapping[str, torch.Tensor],
                       target_layers: int) -> tuple[OrreryConfig, dict[str, torch.Tensor]]:
    """Return a strict-loadable CPU copy. Use convert_checkpoint for large inputs."""
    new = expanded_config(config, target_layers)
    state = {k: v.clone() for k, v in _expand(config, new, state_dict.items())}
    if new.tie_word_embeddings:
        state[HEAD] = state[EMBED]
    return new, state


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return obj


def _read_json(path: Path) -> dict:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_HEADER:
        raise ValueError(f"Expected a small, local JSON file: {path.name}")
    data = json.loads(path.read_bytes(), object_pairs_hook=_unique)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object: {path.name}")
    return data


def _read_shard(path: Path) -> Iterator[tuple[str, torch.Tensor]]:
    """Read contiguous safetensors payloads using ordinary file I/O only."""
    if path.is_symlink() or not path.is_file() or sys.byteorder != "little":
        raise ValueError("Expected a regular safetensors file on a little-endian host")
    with path.open("rb") as f:
        size = os.fstat(f.fileno()).st_size
        n = int.from_bytes(f.read(8), "little")
        if not 0 < n <= min(MAX_HEADER, size - 8):
            raise ValueError("Invalid safetensors header length")
        header = json.loads(f.read(n), object_pairs_hook=_unique)
        if not isinstance(header, dict):
            raise ValueError("Invalid safetensors header")
        header.pop("__metadata__", None)
        entries = []
        for name, info in header.items():
            dtype = DTYPES.get(info["dtype"])
            shape = info["shape"]
            start, end = info["data_offsets"]
            if (dtype is None or not isinstance(shape, list) or len(shape) > 8
                    or any(type(d) is not int or d < 1 for d in shape)
                    or type(start) is not int or type(end) is not int
                    or end - start != math.prod(shape) * dtype.itemsize):
                raise ValueError(f"Invalid safetensors entry: {name}")
            entries.append((start, end, name, shape, dtype))
        for start, end, name, shape, dtype in sorted(entries):
            if f.tell() != 8 + n + start or 8 + n + end > size:
                raise ValueError(f"Invalid safetensors offsets for {name}")
            buf = bytearray(end - start)
            if f.readinto(buf) != len(buf):
                raise ValueError(f"Truncated tensor: {name}")
            yield name, torch.frombuffer(buf, dtype=dtype).reshape(shape)
        if f.tell() != size:
            raise ValueError("Unreferenced safetensors bytes")


def _hf_items(root: Path) -> Iterator[tuple[str, torch.Tensor]]:
    index = root / "model.safetensors.index.json"
    if not index.exists():
        yield from _read_shard(root / "model.safetensors")
        return
    mapping = _read_json(index).get("weight_map")
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("Missing safetensors weight_map")
    for filename in set(mapping.values()):
        if (not isinstance(filename, str) or not filename.endswith(".safetensors")
                or any(c in filename for c in "/\\:\x00")):
            raise ValueError("Expected a plain local safetensors shard name")
    for filename in sorted(set(mapping.values())):
        for name, tensor in _read_shard(root / filename):
            if mapping.pop(name, None) != filename:
                raise ValueError(f"Shard index mismatch for {name}")
            yield name, tensor
    if mapping:
        raise ValueError("Shard index references missing tensors")


@contextmanager
def _source(src: Path):
    if src.is_dir():
        raw = _read_json(src / "config.json")
        if raw.get("model_type", "orrery") != "orrery":
            raise ValueError("Expected an Orrery config")
        yield OrreryConfig.from_dict(raw), _hf_items(src)
    elif src.suffix == ".pt":
        with StreamingPtZipStore(src) as store:
            raw = dict(store.model_config or {})
            if raw.pop("__recorded__", None) is not True:
                raise ValueError("Missing recorded Orrery training configuration")
            if store.document_start is not None:
                raw["document_start"] = store.document_start
            yield OrreryConfig.from_dict(raw), ((k, store.get(k)) for k in store.keys())
    else:
        raise ValueError("Expected an Orrery training .pt or HF checkpoint directory")


def _write_weights(folder: Path, items: TensorItems, shard_bytes: int) -> int:
    """Shard at tensor boundaries. Only in-memory bytes reach safetensors."""
    group, mapping = {}, {}
    used = total = count = 0

    def flush():
        nonlocal used, count
        count += 1
        filename = f"model-{count:05d}.safetensors"
        (folder / filename).write_bytes(save(group, metadata={"format": "pt"}))
        mapping.update(dict.fromkeys(group, filename))
        group.clear()
        used = 0

    for name, value in items:
        if group and used + value.nbytes > shard_bytes:
            flush()
        group[name] = value
        used += value.nbytes
        total += value.nbytes
    flush()
    if count == 1:
        (folder / "model-00001.safetensors").rename(folder / "model.safetensors")
    else:
        index = {"metadata": {"total_size": total}, "weight_map": mapping}
        (folder / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n", "utf8")
    return total


@contextmanager
def _staging_directory(parent: Path):
    # Inherit the workspace ACL on Windows. A 0700 TemporaryDirectory
    # can deny access to the very sandbox that created it.
    parent_resolved = Path(parent).resolve()
    folder = parent_resolved / f".depth-{uuid.uuid4().hex}"
    folder.mkdir(mode=0o777 if os.name == "nt" else 0o700)
    try:
        yield folder
    finally:
        if folder.exists() and folder.resolve().parent == parent_resolved:
            shutil.rmtree(folder)


def convert_checkpoint(src: Path, dst: Path, target_layers: int, *,
                       shard_bytes: int = 128 << 20) -> dict:
    """Publish a fresh HF weight directory only after validating all inputs."""
    src, dst = Path(src).resolve(strict=True), Path(dst).resolve()
    if dst.exists() or src in dst.parents:
        raise ValueError("Choose a fresh destination outside the source")
    if shard_bytes < 1:
        raise ValueError("shard_bytes must be positive")
    with ScopedNoMmapGuard(), torch.device("cpu"), _source(src) as (old, items):
        new = expanded_config(old, target_layers)
        plan = layer_plan(old.num_trunk_layers, target_layers)
        dst.parent.mkdir(parents=True, exist_ok=True)
        with _staging_directory(dst.parent) as stage:
            total = _write_weights(stage, _expand(old, new, items), shard_bytes)
            report = {
                "source_layers": old.num_trunk_layers, "target_layers": target_layers,
                "original_to_target": [r.start for r in plan],
                "inserted_layers": [j for r in plan for j in r[1:]],
                "weight_bytes": total,
            }
            new.to_json_file(stage / "config.json", use_diff=False)
            (stage / "depth_expansion.json").write_text(json.dumps(report, indent=2) + "\n", "utf8")
            stage.rename(dst)
    return report


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", required=True, type=Path)
    parser.add_argument("--dst", required=True, type=Path)
    parser.add_argument("--target-layers", type=int, required=True, help="Final depth L + K")
    args = parser.parse_args(argv)
    print(json.dumps(convert_checkpoint(args.src, args.dst, args.target_layers)))


if __name__ == "__main__":
    main()
