"""G-Stack & FlexOlmo Progressive Model Growth for Orrery (1B -> 3B -> 9B ladder).

Implements two lossless / near-lossless growth operators so training compute spent on a
smaller goalpost rolls directly into the next milestone instead of starting from scratch:
  1. Depth / Recursion Growth (`--num-recursions N`):
     - Increases `num_recursions` with zero-initialized FiLM/LoRA adapters on new loops so
       initial behavior stays smooth. (Duplicating trunk blocks, G-Stack style, is not
       implemented.)
  2. FlexOlmo Expert Upcycling (`--num-experts N --top-k K [--expert-intermediate-size F]`):
     - Converts a trained single-FFN core (`num_experts=1`) into a FlexOlmo MoE core
       (`num_experts=N`) by copying the trained FFN into `shared_expert` and initializing
       routed `experts[i]` (full-width or fine-grained narrower width `F <= shared_ff`) as
       tiny-noise / zero-down-proj branches so initial loss at step 0 is IDENTICAL to the
       pre-growth checkpoint!
  3. FlexOlmo Expert Appending (`--num-experts M --append-experts`, `1 < N < M`):
     - Appends `M - N` new zero-down-proj experts onto an existing trained MoE while
       preserving `shared_expert`, existing `experts[0..N-1]`, and trained router rows
       `router.weight[:N]` bit-identically (no retraining of existing experts; run
       `--train-expert` on the new indices followed by router calibration).
  4. Engram Table Expansion (`--engram-buckets M`):
     - Expands Host-RAM Engram capacity by a modular tiled copy. M must be an integer multiple of
       the old bucket count (then every old lookup is reproduced exactly); anything else is refused.

Fail-closed: every tensor of the grown model must be a copy of a source tensor, derived from one,
deliberately zero-initialised, or a listed new-module tensor that zero weights gate at step 0. Any
other tensor (e.g. growing an existing MoE without `--append-experts`, changing `engram_dim`) raises
instead of silently keeping random init. The returned dict lists each class under `accounting`.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from orrery.configuration_orrery import OrreryConfig
from orrery.modeling_orrery import OrreryForCausalLM
from orrery.release_hygiene import copy_remote_code, scrub_release_files, write_clean_json, write_derived_card


def _init_expert_proj_from_source(
    dst_t: torch.Tensor,
    src_w: torch.Tensor,
    expert_idx: int,
    num_experts: int,
    noise: float,
) -> bool:
    """Copy full-width or contiguous fine-grained neuron slice from `src_w` into `dst_t`.

    Returns False if shapes are incompatible so the caller fails closed.
    """
    if dst_t.shape == src_w.shape:
        dst_t.copy_(src_w)
    elif dst_t.ndim == 2 and src_w.ndim == 2 and dst_t.shape[1] == src_w.shape[1] and dst_t.shape[0] < src_w.shape[0]:
        src_rows, dst_rows = src_w.shape[0], dst_t.shape[0]
        if src_rows % dst_rows == 0:
            n_chunks = src_rows // dst_rows
            start = (expert_idx % n_chunks) * dst_rows
        else:
            span = src_rows - dst_rows
            start = (expert_idx * span) // max(1, num_experts - 1) if num_experts > 1 else 0
        dst_t.copy_(src_w[start : start + dst_rows])
    else:
        return False
    if noise > 0:
        dst_t.add_(torch.randn_like(dst_t) * noise)
    return True


def grow_orrery(
    src_dir: Path,
    dst_dir: Path,
    num_recursions: int | None = None,
    num_experts: int | None = None,
    num_experts_per_tok: int | None = None,
    expert_intermediate_size: int | None = None,
    append_experts: bool = False,
    enable_engram: bool = False,
    engram_num_buckets: int | None = None,
    engram_dim: int | None = None,
    engram_num_heads: int | None = None,
    engram_device: str | None = None,
    expert_init_noise: float = 1e-3,
) -> dict:
    """Grow a trained Orrery checkpoint without discarding learned weights.

    Supports:
      - Function-preserving FlexOlmo expert upcycling (`num_experts=1 -> N` with zero-init
        `down_proj`, full-width or fine-grained narrower `expert_intermediate_size <= dense FF`,
        preserving the dense FFN verbatim in `shared_expert` -> identical step-0 logits).
      - Opt-in FlexOlmo expert appending (`append_experts=True`, `1 < N -> M`, preserving
        `shared_expert`, existing `experts[0..N-1]`, and `router.weight[:N]` bit-identically,
        with zero-init `down_proj` on new experts `N..M-1`).
      - Function-preserving Host-RAM Engram attachment (`use_engram=False -> True` with zero-init `val_proj`).
      - Engram bucket expansion (modular tiled copy, integer multiples only) and
        recursion-adapter expansion.

    Raises `ValueError` before writing anything when a destination tensor is not covered by one of
    those rules, when a source tensor would be dropped, on a non-integer-multiple bucket count, or
    on a changed `engram_dim` / `engram_num_heads` of an existing Engram.
    """
    src_dir = Path(src_dir)
    dst_dir = Path(dst_dir)
    if src_dir.resolve() == dst_dir.resolve():
        raise ValueError(f"dst_dir must be different from src_dir (both resolve to {src_dir.resolve()})")

    src = OrreryForCausalLM.from_pretrained(src_dir)
    old_cfg = src.config
    new_cfg_dict = old_cfg.to_dict()

    if append_experts:
        if old_cfg.num_experts <= 1:
            raise ValueError(
                "append_experts=True requires an existing MoE source checkpoint (num_experts > 1); "
                "omit append_experts when upcycling a dense (num_experts=1) checkpoint."
            )
        if num_experts is None or num_experts <= old_cfg.num_experts:
            raise ValueError(
                f"append_experts=True requires num_experts > source num_experts ({old_cfg.num_experts}), "
                f"got {num_experts}."
            )
        if expert_intermediate_size is not None and expert_intermediate_size != old_cfg.intermediate_size:
            raise ValueError(
                f"Cannot change expert intermediate_size while appending experts "
                f"({old_cfg.intermediate_size} -> {expert_intermediate_size})."
            )

    if expert_intermediate_size is not None:
        if expert_intermediate_size <= 0:
            raise ValueError(f"expert_intermediate_size must be positive, got {expert_intermediate_size}.")
        if old_cfg.num_experts == 1:
            if num_experts is None or num_experts <= 1:
                raise ValueError(
                    "expert_intermediate_size requires growing a dense model to num_experts > 1."
                )
            if expert_intermediate_size > old_cfg.intermediate_size:
                raise ValueError(
                    f"expert_intermediate_size ({expert_intermediate_size}) cannot exceed source dense "
                    f"intermediate_size ({old_cfg.intermediate_size})."
                )
        elif expert_intermediate_size != old_cfg.intermediate_size:
            raise ValueError(
                f"Cannot change expert intermediate_size of an existing MoE checkpoint "
                f"({old_cfg.intermediate_size} -> {expert_intermediate_size})."
            )

    if num_recursions is not None:
        new_cfg_dict["num_recursions"] = num_recursions
        new_cfg_dict["max_recursions"] = max(old_cfg.max_recursions, num_recursions)
        if num_recursions > 1:
            new_cfg_dict["use_loop_cond"] = True
    if num_experts is not None:
        new_cfg_dict["num_experts"] = num_experts
        if num_experts_per_tok is not None:
            new_cfg_dict["num_experts_per_tok"] = num_experts_per_tok
        elif old_cfg.num_experts == 1 and num_experts > 1:
            new_cfg_dict["num_experts_per_tok"] = min(2, num_experts)
    if expert_intermediate_size is not None and old_cfg.num_experts == 1 and (num_experts or 1) > 1:
        new_cfg_dict["shared_expert_intermediate_size"] = old_cfg.intermediate_size
        new_cfg_dict["intermediate_size"] = expert_intermediate_size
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

    # An existing Engram can only grow by whole multiples of its bucket count: bucket ids are
    # `hash % num_buckets`, so a tiled table reproduces every old lookup exactly only when the old
    # count divides the new one. Its row width cannot change without retraining the table.
    if old_cfg.use_engram:
        if new_cfg.engram_dim != old_cfg.engram_dim:
            raise ValueError(
                f"Cannot change engram_dim of an existing Engram ({old_cfg.engram_dim} -> {new_cfg.engram_dim}): "
                "the table rows and both projections would have to be re-initialised."
            )
        if new_cfg.engram_num_heads != old_cfg.engram_num_heads:
            raise ValueError(
                f"Cannot change engram_num_heads of an existing Engram "
                f"({old_cfg.engram_num_heads} -> {new_cfg.engram_num_heads}): the hash layout would change."
            )
        old_b, new_b = old_cfg.engram_num_buckets, new_cfg.engram_num_buckets
        if new_b < old_b or new_b % old_b != 0:
            raise ValueError(
                f"engram_num_buckets must be an integer multiple of the existing bucket count "
                f"({old_b} -> {new_b} is not): any other size remaps existing n-grams to unrelated rows."
            )

    dst = OrreryForCausalLM(new_cfg)
    # Preserve the source checkpoint's floating-point weight dtype (e.g. bfloat16) so growing a
    # BF16/FP16 checkpoint does not silently upcast every tensor to FP32 and double its size on disk.
    src_dtype = next((p.dtype for p in src.parameters() if p.is_floating_point()), None)
    if src_dtype is not None and dst.dtype != src_dtype:
        dst = dst.to(dtype=src_dtype)

    src_sd = src.state_dict()
    dst_sd = dst.state_dict()
    upcycling_experts = old_cfg.num_experts == 1 and new_cfg.num_experts > 1
    appending_experts = (
        append_experts and old_cfg.num_experts > 1 and new_cfg.num_experts > old_cfg.num_experts
    )
    attaching_engram = (not old_cfg.use_engram) and new_cfg.use_engram
    adding_loop_cond = src.model.loop_cond is None and dst.model.loop_cond is not None

    # Every destination tensor ends up in exactly one of these lists, or the growth is refused:
    #   copied     - bit-identical copy of the same-named source tensor
    #   upcycled   - derived from source weights (FFN -> shared expert / expert gate+up, tiled Engram
    #                table, recursion adapters extended with neutral rows)
    #   zero_init  - deliberately zero so the grown model reproduces the source logits at step 0
    #   fresh_init - new module weights that cannot affect step-0 logits because a zero_init tensor
    #                (or a zero-weight expert) gates them
    copied: list[str] = []
    upcycled: list[str] = []
    zero_init: list[str] = []
    fresh_init: list[str] = []
    unaccounted: list[str] = []
    used_src: set[str] = set()

    with torch.no_grad():
        for name, dst_t in dst_sd.items():
            # 1. Exact direct copy when shapes match
            if name in src_sd and src_sd[name].shape == dst_t.shape:
                dst_t.copy_(src_sd[name])
                used_src.add(name)
                copied.append(name)
                continue

            # 2. Function-preserving FlexOlmo upcycling from num_experts=1 -> N
            if upcycling_experts:
                if ".ffn.shared_expert." in name:
                    old_name = name.replace(".ffn.shared_expert.", ".ffn.ffn.")
                    if old_name in src_sd and src_sd[old_name].shape == dst_t.shape:
                        dst_t.copy_(src_sd[old_name])
                        used_src.add(old_name)
                        upcycled.append(name)
                        continue
                if ".ffn.experts." in name:
                    # Copy full or fine-grained neuron slice of gate/up from base FFN with tiny
                    # symmetry-breaking noise, and zero-init down_proj so step-0 logits are IDENTICAL!
                    parts = name.split(".ffn.experts.")
                    exp_idx_str, suffix = parts[1].split(".", 1)  # e.g. "0", "gate_proj.weight"
                    exp_idx = int(exp_idx_str)
                    old_name = f"{parts[0]}.ffn.ffn.{suffix}"
                    if old_name in src_sd:
                        src_w = src_sd[old_name]
                        if suffix.startswith("down_proj"):
                            if dst_t.ndim == 2 and src_w.ndim == 2 and dst_t.shape[0] == src_w.shape[0] and dst_t.shape[1] <= src_w.shape[1]:
                                dst_t.zero_()
                                zero_init.append(name)
                                used_src.add(old_name)
                                continue
                        elif _init_expert_proj_from_source(
                            dst_t, src_w, exp_idx, new_cfg.num_experts, expert_init_noise
                        ):
                            upcycled.append(name)
                            used_src.add(old_name)
                            continue
                if name.endswith(".ffn.router.weight") and name not in src_sd:
                    # Random router: at step 0 it only weights experts whose down_proj is zero
                    fresh_init.append(name)
                    continue

            # 2b. Opt-in FlexOlmo expert appending (1 < N -> M, preserving experts[0..N-1] and router[:N])
            if appending_experts:
                if ".ffn.experts." in name:
                    parts = name.split(".ffn.experts.")
                    exp_idx_str, suffix = parts[1].split(".", 1)
                    exp_idx = int(exp_idx_str)
                    if exp_idx >= old_cfg.num_experts:
                        template_name = f"{parts[0]}.ffn.shared_expert.{suffix}"
                        if template_name in src_sd:
                            src_w = src_sd[template_name]
                            if suffix.startswith("down_proj"):
                                if dst_t.ndim == 2 and src_w.ndim == 2 and dst_t.shape[0] == src_w.shape[0] and dst_t.shape[1] <= src_w.shape[1]:
                                    dst_t.zero_()
                                    zero_init.append(name)
                                    used_src.add(template_name)
                                    continue
                            elif _init_expert_proj_from_source(
                                dst_t, src_w, exp_idx, new_cfg.num_experts, expert_init_noise
                            ):
                                upcycled.append(name)
                                used_src.add(template_name)
                                continue
                if name.endswith(".ffn.router.weight") and name in src_sd:
                    src_r = src_sd[name]
                    if (
                        src_r.ndim == 2
                        and dst_t.ndim == 2
                        and src_r.shape[0] == old_cfg.num_experts
                        and dst_t.shape[0] == new_cfg.num_experts
                        and src_r.shape[1] == dst_t.shape[1]
                    ):
                        dst_t[: old_cfg.num_experts].copy_(src_r)
                        dst_t[old_cfg.num_experts :].zero_()
                        if expert_init_noise > 0:
                            dst_t[old_cfg.num_experts :].normal_(mean=0.0, std=expert_init_noise)
                        used_src.add(name)
                        upcycled.append(name)
                        continue

            # 3. Function-preserving Engram attachment from use_engram=False -> True
            if attaching_engram and name.startswith("model.engram."):
                if name in ("model.engram.val_proj.weight", "model.engram.short_conv.conv.bias"):
                    # Zero-init val_proj and conv bias so step-0 residual delta is identically 0,
                    # while non-zero short_conv.conv.weight + SiLU'(0)=0.5 let step-1 grads flow cleanly!
                    dst_t.zero_()
                    zero_init.append(name)
                else:
                    fresh_init.append(name)
                continue

            # 4. Engram table bucket expansion (exact: integer multiple checked above)
            if name == "model.engram.table.weight" and name in src_sd:
                old_w = src_sd[name]
                old_b, d = old_w.shape
                new_b, d2 = dst_t.shape
                if d == d2 and new_b > old_b and new_b % old_b == 0:
                    dst_t.copy_(old_w.repeat(new_b // old_b, 1))
                    used_src.add(name)
                    upcycled.append(name)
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
                    used_src.add(name)
                    upcycled.append(name)
                    continue

            # 6. LoopStepConditioner newly enabled: identity at step 0 (gamma=0, beta=0, lora_b=0)
            if adding_loop_cond and name.startswith("model.loop_cond."):
                if name.endswith("lora_a"):
                    fresh_init.append(name)
                else:
                    dst_t.zero_()
                    zero_init.append(name)
                continue

            unaccounted.append(name)

    if unaccounted:
        raise ValueError(
            f"{len(unaccounted)} destination tensor(s) are not accounted for by any growth rule and would "
            f"keep random init (first: {unaccounted[:5]}). Supported growth: num_experts 1 -> N, "
            "num_experts N -> M with append_experts=True, attaching Engram, integer-multiple Engram "
            "bucket expansion, more recursions."
        )
    unused_src = [n for n in src_sd if n not in used_src]
    if unused_src:
        raise ValueError(
            f"{len(unused_src)} source tensor(s) would be dropped by this growth (first: {unused_src[:5]})."
        )
    attached_engram = attaching_engram and "model.engram.val_proj.weight" in zero_init
    upcycled_experts = sum(1 for n in (*upcycled, *zero_init) if ".ffn.experts." in n)
    transferred = len(copied) + sum(1 for n in upcycled if ".ffn.experts." not in n)

    dst_dir.mkdir(parents=True, exist_ok=True)
    dst.save_pretrained(dst_dir, safe_serialization=True)

    # Copy tokenizer & trust_remote_code modules if present in source
    copy_remote_code(dst_dir)
    scrub_release_files(dst_dir)  # config.json: canonical local auto_map only
    for fname in (
        "generation_config.json",
        "tokenizer_build.json",
        "special_tokens_map.json",
    ):
        if (src_dir / fname).exists():
            write_clean_json(src_dir / fname, dst_dir / fname)
    if (src_dir / "tokenizer.json").exists():
        shutil.copy2(src_dir / "tokenizer.json", dst_dir / "tokenizer.json")
    if (src_dir / "tokenizer_config.json").exists():
        write_clean_json(src_dir / "tokenizer_config.json", dst_dir / "tokenizer_config.json", kind="tokenizer_config")
    # The source README is untrusted text and is not copied; a fresh minimal card describes this checkpoint.
    growth_note = (
        "Appended new zero-down-proj experts onto an existing MoE via `orrery/grow_model.py --append-experts` "
        "(existing experts, shared_expert, and prior router rows preserved verbatim; train new experts and "
        "calibrate the router before serving)."
        if appending_experts
        else "Grown from a source checkpoint by `orrery/grow_model.py` (function-preserving upcycle)."
    )
    write_derived_card(
        dst_dir / "README.md",
        how=growth_note,
        config=dst.config.to_dict(),
    )

    return {
        "src_params": src.parameter_summary(),
        "dst_params": dst.parameter_summary(),
        "transferred_tensors": transferred,
        "upcycled_expert_tensors": upcycled_experts,
        "appended_expert_indices": list(range(old_cfg.num_experts, new_cfg.num_experts)) if appending_experts else [],
        "expert_intermediate_size": int(new_cfg.intermediate_size),
        "shared_expert_intermediate_size": int(new_cfg.shared_expert_intermediate_size),
        "attached_engram": attached_engram,
        "zero_init_tensors": sorted(zero_init),
        "accounting": {
            "copied": copied,
            "upcycled": upcycled,
            "zero_init": zero_init,
            "fresh_init": fresh_init,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--dst", type=Path, required=True)
    parser.add_argument("--num-recursions", type=int, default=None)
    parser.add_argument("--num-experts", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument(
        "--expert-intermediate-size",
        type=int,
        default=None,
        help="Routed expert FFN intermediate size when upcycling dense -> MoE (preserves dense width in shared_expert)",
    )
    parser.add_argument(
        "--append-experts",
        action="store_true",
        help="Append new zero-down-proj experts onto an existing MoE (N -> M, M > N) without altering experts[0..N-1]",
    )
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
        expert_intermediate_size=args.expert_intermediate_size,
        append_experts=args.append_experts,
        enable_engram=args.enable_engram,
        engram_num_buckets=args.engram_buckets,
        engram_dim=args.engram_dim,
        engram_num_heads=args.engram_heads,
        engram_device=args.engram_device,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
