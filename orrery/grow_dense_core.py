"""Widen a dense GQA Orrery and insert identity blocks while preserving its initial function."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile

import torch
from safetensors.torch import save_file

from orrery.configuration_orrery import OrreryConfig
from orrery.release_hygiene import audit_release_json, sanitize_config_dict, write_derived_card
from orrery.stream_grow_coder import _schema, _source_tensors, _source_identity


def expanded_config(old, width, intermediate, layers):
    if (
        old.num_experts != 1
        or old.use_engram
        or old.num_prelude_layers
        or old.num_coda_layers
        or old.num_recursions != 1
        or old.loop_lora_rank
        or old.mtp_steps
        or old.use_prelude_injection
        or old.use_mor_gating
        or old.use_value_residual
        or old.embed_norm
        or old.kv_short_conv
        or old.attn_output_gate
        or not old.tie_word_embeddings
        or set(old.trunk_layer_types) != {"gqa"}
    ):
        raise ValueError(
            "Width transfer requires a dense, tied, plain GQA trunk with unmodulated residual branches"
        )
    if (
        old.num_attention_heads * old.head_dim != old.hidden_size
        or width < old.hidden_size
        or width % (old.head_dim * old.num_key_value_heads)
        or intermediate < old.intermediate_size
        or layers < old.num_trunk_layers
    ):
        raise ValueError("Choose nondecreasing dimensions and preserve complete query groups per KV head")
    cfg = old.to_dict()
    cfg.update(
        hidden_size=width,
        intermediate_size=intermediate,
        num_trunk_layers=layers,
        num_hidden_layers=layers,
        shared_expert_intermediate_size=intermediate,
        num_attention_heads=width // old.head_dim,
        deltanet_heads=width // old.head_dim,
        trunk_layer_types=["gqa"] * layers,
    )
    return OrreryConfig.from_dict(cfg)


def query_channels(old, new):
    # Query heads are consecutive within each KV group.
    old_group = old.num_attention_heads // old.num_key_value_heads
    new_group = new.num_attention_heads // new.num_key_value_heads
    return torch.cat(
        [
            torch.arange(group * new_group * old.head_dim, (group * new_group + old_group) * old.head_dim)
            for group in range(old.num_key_value_heads)
        ]
    )


def grow_tensor(name, shape, origin, source, old, new, channels, seed):
    scale = math.sqrt(new.hidden_size / old.hidden_size)
    previous = None
    if origin is not None:
        view, _, dtype = source[origin]
        if dtype not in ("F32", "F16", "BF16"):
            raise ValueError(f"Unsupported input weight dtype in {origin}")
        previous = view[:].float()
        if not torch.isfinite(previous).all():
            raise ValueError(f"Nonfinite source tensor {origin}")
    if name.startswith("model.trunk."):
        suffix = name.split(".", 3)[3]
    else:
        suffix = name
    h, i = old.hidden_size, old.intermediate_size

    if suffix == "model.embed_tokens.weight":
        result = torch.zeros(shape, dtype=torch.float32)
        result[:, :h] = previous * scale
    elif suffix == "model.norm.weight":
        # The tied output weights have also been scaled, so compensate twice.
        result = torch.ones(shape, dtype=torch.float32)
        result[:h] = previous / (scale * scale)
    elif suffix in ("model.loop_cond.beta", "model.loop_cond.gamma"):
        result = torch.zeros(shape, dtype=torch.float32)
        result[:, :h] = previous * (scale if suffix.endswith("beta") else 1.0)
    elif suffix in ("attn_norm.weight", "ffn_norm.weight"):
        result = torch.ones(shape, dtype=torch.float32)
        if previous is not None:
            result[:h] = previous / scale
    elif suffix in ("mixer.q_norm.weight", "mixer.k_norm.weight"):
        result = torch.ones(shape, dtype=torch.float32) if previous is None else previous
    elif suffix in ("mixer.o_proj.weight", "ffn.ffn.down_proj.weight"):
        result = torch.zeros(shape, dtype=torch.float32)
        if previous is not None:
            if suffix == "mixer.o_proj.weight":
                result[:h, channels] = previous * scale
            else:
                result[:h, :i] = previous * scale
    elif suffix in (
        "mixer.q_proj.weight",
        "mixer.k_proj.weight",
        "mixer.v_proj.weight",
        "ffn.ffn.gate_proj.weight",
        "ffn.ffn.up_proj.weight",
    ):
        # Incoming weights in new channels start live. Zero output couplings
        # initially silence them, and receive gradient on the first update.
        rng = torch.Generator().manual_seed(
            int.from_bytes(hashlib.sha256(f"{seed}:{name}".encode()).digest()[:8], "little") % (2**63)
        )
        result = torch.empty(shape, dtype=torch.float32).normal_(std=new.initializer_range, generator=rng)
        if previous is not None:
            if suffix == "mixer.q_proj.weight":
                result[channels, :h] = previous
            else:
                result[: previous.shape[0], :h] = previous
    else:
        raise ValueError(f"No dense width transfer rule for {name}")
    return result.contiguous()


def expand(src: Path, dst: Path, *, width, intermediate, layers, seed=91, shard_bytes=256 * 1024**2):
    src, dst = src.resolve(strict=True), dst.resolve()
    if dst.exists() or src == dst or src in dst.parents:
        raise ValueError("Choose a fresh export outside the source")
    if shard_bytes < 1:
        raise ValueError("Shard budget must be positive")
    old = OrreryConfig.from_pretrained(src, local_files_only=True)
    new = expanded_config(old, width, intermediate, layers)
    shapes, counts = _schema(new)
    old_shapes, old_counts = _schema(old)
    layer_map = {index * layers // old.num_trunk_layers: index for index in range(old.num_trunk_layers)}
    channels = query_channels(old, new)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack, tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        pending = Path(tmp) / "export"
        pending.mkdir()
        source, files = _source_tensors(src, stack)
        old_shapes.pop("lm_head.weight")
        if set(source) - {"lm_head.weight"} != set(old_shapes) or any(
            source[n][1] != tuple(shape) for n, shape in old_shapes.items()
        ):
            raise ValueError("Source does not match its declared dense architecture")
        if "lm_head.weight" in source and not torch.equal(
            source["lm_head.weight"][0][:], source["model.embed_tokens.weight"][0][:]
        ):
            raise ValueError("The source embedding and LM head are not tied")
        hashes, stat = _source_identity(src, files, 8 * 1024**2)
        group = {}
        used_bytes = 0
        mapping = {}
        index = 0
        total = 0
        consumed = set()

        def flush():
            nonlocal index, used_bytes
            if not group:
                return
            index += 1
            file = f"model-{index:05d}.safetensors"
            save_file(group, pending / file, metadata={"format": "pt"})
            mapping.update({name: file for name in group})
            group.clear()
            used_bytes = 0

        for name, shape in shapes.items():
            if name == "lm_head.weight":
                continue
            size = math.prod(shape) * 4
            if group and used_bytes + size > shard_bytes:
                flush()
            origin = name
            if name.startswith("model.trunk."):
                _, _, raw_index, suffix = name.split(".", 3)
                mapped = layer_map.get(int(raw_index))
                origin = None if mapped is None else f"model.trunk.{mapped}.{suffix}"
            group[name] = grow_tensor(name, shape, origin, source, old, new, channels, seed)
            if not torch.isfinite(group[name]).all():
                raise ValueError(f"Nonfinite output during transfer: {name}")
            if origin is not None:
                consumed.add(origin)
            used_bytes += size
            total += size
        flush()
        if consumed != set(old_shapes):
            raise ValueError("Transfer omitted source parameters")
        (pending / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": total}, "weight_map": mapping}, indent=2) + "\n",
            encoding="utf8",
        )
        cfg = sanitize_config_dict(new.to_dict())
        cfg["dtype"] = "float32"
        (pending / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf8")
        for file in ("configuration_orrery.py", "modeling_orrery.py"):
            shutil.copy2(Path(__file__).with_name(file), pending / file)
        for file in (
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "chat_template.jinja",
            "generation_config.json",
            "tokenizer_build.json",
        ):
            if (src / file).is_file():
                shutil.copy2(src / file, pending / file)
        write_derived_card(
            pending / "README.md", how="Width/depth transfer from a pretrained dense Orrery core.", config=cfg
        )
        report = {
            "source": str(src),
            "source_hashes": hashes,
            "source_params": old_counts,
            "grown_params": counts,
            "source_layer_for_target": layer_map,
            "residual_scale": math.sqrt(width / old.hidden_size),
            "seed": seed,
            "input_shapes": [old.hidden_size, old.intermediate_size, old.num_trunk_layers],
            "output_shapes": [width, intermediate, layers],
            "output_dtype": "float32",
            "shard_target_bytes": shard_bytes,
        }
        (pending / "width_growth.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
        issues = audit_release_json(pending)
        if issues:
            raise ValueError(issues)
        for file, signature in stat.items():
            now = (src / file).stat()
            if signature != (now.st_dev, now.st_ino, now.st_size, now.st_mtime_ns, now.st_ctime_ns):
                raise ValueError("Source changed during transfer")
        pending.rename(dst)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--dst", type=Path, required=True)
    p.add_argument("--width", type=int, default=1536)
    p.add_argument("--intermediate", type=int, default=4096)
    p.add_argument("--layers", type=int, default=20)
    p.add_argument("--seed", type=int, default=91)
    a = p.parse_args()
    result = expand(a.src, a.dst, width=a.width, intermediate=a.intermediate, layers=a.layers, seed=a.seed)
    print(json.dumps({"source": result["source_params"], "grown": result["grown_params"]}))
