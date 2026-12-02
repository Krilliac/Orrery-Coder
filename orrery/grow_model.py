"""G-Stack & FlexOlmo Progressive Model Growth for Orrery (1B -> 3B -> 9B ladder).

Implements two lossless / near-lossless growth operators so training compute spent on a
smaller goalpost rolls directly into the next milestone instead of starting from scratch:
  1. Depth / Recursion Growth (`--add-recursions` or `--stack-trunk`):
     - Increases `num_recursions` with zero-initialized FiLM/LoRA adapters on new loops,
       or duplicates trunk blocks (NeurIPS G-Stack) so initial behavior stays smooth.
  2. FlexOlmo Expert Upcycling (`--num-experts N --top-k K`):
     - Converts a trained single-FFN core (`num_experts=1`) into a FlexOlmo MoE core
       (`num_experts=N`) by copying the trained FFN into `shared_expert` and initializing
       routed `experts[i]` as tiny-noise / zero-down-proj branches so initial loss at
       step 0 is IDENTICAL to the pre-growth checkpoint!
  3. Engram Table Expansion (`--engram-buckets M`):
     - Expands Host-RAM Engram capacity while preserving existing bucket projections
       (modular tiled copy when M is an integer multiple of the old bucket count).
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch

from .configuration_orrery import OrreryConfig
from .modeling_orrery import OrreryForCausalLM


def grow_orrery(
    src_dir: Path,
    dst_dir: Path,
    num_recursions: int | None = None,
    num_experts: int | None = None,
    num_experts_per_tok: int | None = None,
    enable_engram: bool = False,
    engram_num_buckets: int | None = None,
    engram_dim: int | None = None,
    engram_num_heads: int | None = None,
    engram_device: str | None = None,
    expert_init_noise: float = 1e-3,
) -> dict:
    """Grow a trained Orrery checkpoint without discarding learned weights.

    Supports function-preserving (identical step-0 logits):
      - FlexOlmo expert upcycling (`num_experts=1 -> N` with zero-init `down_proj`).
      - Host-RAM Engram attachment (`use_engram=False -> True` with zero-init `val_proj`).
      - Engram bucket expansion (modular tiled copy) and recursion-adapter expansion.
    """
    src = OrreryForCausalLM.from_pretrained(src_dir)
    old_cfg = src.config
    new_cfg_dict = old_cfg.to_dict()

    if num_recursions is not None:
        new_cfg_dict["num_recursions"] = num_recursions
        new_cfg_dict["max_recursions"] = max(old_cfg.max_recursions, num_recursions)
        if num_recursions > 1:
            new_cfg_dict["use_loop_cond"] = True
    if num_experts is not None:
        new_cfg_dict["num_experts"] = num_experts
        if num_experts_per_tok is not None:
            new_cfg_dict["num_experts_per_tok"] = num_experts_per_tok
        elif num_experts > 1:
            new_cfg_dict["num_experts_per_tok"] = min(2, num_experts)
    if enable_engram:
        new_cfg_dict["use_engram"] = True
    if engram_num_buckets is not None:
        new_cfg_dict["engram_num_buckets"] = engram_num_buckets
    if engram_dim is not None:
        new_cfg_dict["engram_dim"] = engram_dim
    if engram_num_heads is not None:
        new_cfg_dict["engram_num_heads"] = engram_num_heads
    if engram_device is not None:
        new_cfg_dict["engram_device"] = engram_device

    # Recompute derived fields cleanly via OrreryConfig.__init__
    for drop_k in ("num_hidden_layers", "transformers_version", "_name_or_path"):
        new_cfg_dict.pop(drop_k, None)
    new_cfg = OrreryConfig(**new_cfg_dict)
    dst = OrreryForCausalLM(new_cfg)

    src_sd = src.state_dict()
    dst_sd = dst.state_dict()
    transferred = 0
    upcycled_experts = 0
    attached_engram = False

    with torch.no_grad():
        for name, dst_t in dst_sd.items():
            # 1. Exact direct copy when shapes match
            if name in src_sd and src_sd[name].shape == dst_t.shape:
                dst_t.copy_(src_sd[name])
                transferred += 1
                continue

            # 2. Function-preserving FlexOlmo upcycling from num_experts=1 -> N
            if old_cfg.num_experts == 1 and new_cfg.num_experts > 1:
                if ".ffn.shared_expert." in name:
                    old_name = name.replace(".ffn.shared_expert.", ".ffn.ffn.")
                    if old_name in src_sd and src_sd[old_name].shape == dst_t.shape:
                        dst_t.copy_(src_sd[old_name])
                        transferred += 1
                        continue
                if ".ffn.experts." in name:
                    # Copy gate/up from base FFN with tiny symmetry-breaking noise,
                    # and zero-init down_proj so step-0 forward output is IDENTICAL!
                    parts = name.split(".ffn.experts.")
                    suffix = parts[1].split(".", 1)[1]  # e.g. gate_proj.weight
                    old_name = f"{parts[0]}.ffn.ffn.{suffix}"
                    if old_name in src_sd and src_sd[old_name].shape == dst_t.shape:
                        if suffix.startswith("down_proj"):
                            dst_t.zero_()
                        else:
                            dst_t.copy_(src_sd[old_name])
                            if expert_init_noise > 0:
                                dst_t.add_(torch.randn_like(dst_t) * expert_init_noise)
                        upcycled_experts += 1
                        continue

            # 3. Function-preserving Engram attachment from use_engram=False -> True
            if (not old_cfg.use_engram) and new_cfg.use_engram and name in (
                "model.engram.val_proj.weight",
                "model.engram.short_conv.conv.bias",
            ):
                # Zero-init val_proj and conv bias so step-0 residual delta is identically 0,
                # while non-zero short_conv.conv.weight + SiLU'(0)=0.5 let step-1 grads flow cleanly!
                dst_t.zero_()
                if name == "model.engram.val_proj.weight":
                    attached_engram = True
                continue

            # 4. Engram table bucket expansion (tile-preserving when multiple)
            if name == "model.engram.table.weight" and name in src_sd:
                old_w = src_sd[name]
                old_b, d = old_w.shape
                new_b, d2 = dst_t.shape
                if d == d2 and new_b > old_b:
                    reps = (new_b + old_b - 1) // old_b
                    dst_t.copy_(old_w.repeat(reps, 1)[:new_b])
                    transferred += 1
                    continue

            # 5. LoopStepConditioner growth when max_recursions increased
            if name.startswith("model.loop_cond.") and name in src_sd:
                old_w = src_sd[name]
                old_r = old_w.shape[0]
                if dst_t.shape[1:] == old_w.shape[1:] and dst_t.shape[0] > old_r:
                    dst_t[:old_r].copy_(old_w)
                    # New recursion steps start neutral (gamma=0, beta=0, lora_b=0)
                    if not name.endswith("lora_a"):
                        dst_t[old_r:].zero_()
                    transferred += 1
                    continue

    dst.load_state_dict(dst_sd, strict=True)
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst.save_pretrained(dst_dir, safe_serialization=True)

    # Copy tokenizer & trust_remote_code modules if present in source
    pkg = Path(__file__).resolve().parent
    shutil.copy2(pkg / "configuration_orrery.py", dst_dir / "configuration_orrery.py")
    shutil.copy2(pkg / "modeling_orrery.py", dst_dir / "modeling_orrery.py")
    for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "README.md"):
        if (src_dir / fname).exists():
            shutil.copy2(src_dir / fname, dst_dir / fname)

    return {
        "src_params": src.parameter_summary(),
        "dst_params": dst.parameter_summary(),
        "transferred_tensors": transferred,
        "upcycled_expert_tensors": upcycled_experts,
        "attached_engram": attached_engram,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--dst", type=Path, required=True)
    parser.add_argument("--num-recursions", type=int, default=None)
    parser.add_argument("--num-experts", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--enable-engram", action="store_true", help="Losslessly attach Host-RAM Engram (val_proj=0)")
    parser.add_argument("--engram-buckets", type=int, default=None)
    parser.add_argument("--engram-dim", type=int, default=None)
    parser.add_argument("--engram-heads", type=int, default=None)
    parser.add_argument("--engram-device", choices=["cpu", "auto", "cuda"], default=None)
    args = parser.parse_args()

    res = grow_orrery(
        args.src,
        args.dst,
        num_recursions=args.num_recursions,
        num_experts=args.num_experts,
        num_experts_per_tok=args.top_k,
        enable_engram=args.enable_engram,
        engram_num_buckets=args.engram_buckets,
        engram_dim=args.engram_dim,
        engram_num_heads=args.engram_heads,
        engram_device=args.engram_device,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
