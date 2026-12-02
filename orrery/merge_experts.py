"""Zero-sync FlexOlmo / Branch-Train-Mix expert merger (lazy safetensors streaming).

Takes a base Orrery checkpoint (`num_experts > 1`) plus one or more independently
trained expert checkpoints (e.g., Expert 0 trained on Main RTX 5070 Ti, Expert 1
trained on Node1 RX 9060 XT with 0 bytes of cross-node traffic during training) and
assembles them into a single unified Hugging Face safetensors model directory.

Uses `safetensors.safe_open` lazy slicing so ONLY the target `.experts.<idx>.*`
tensors are kept from each branch checkpoint (avoiding instantiating N full models
in RAM — cuts 1.125B merge peak RAM by ~3x and runtime from ~193s to seconds).
Each branch's non-expert tensors are additionally streamed once, one tensor at a time,
and compared against the base: a branch that does not share the base's frozen core is refused.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Callable, Iterator

import torch
from safetensors import safe_open
from safetensors.torch import save_file

import sys
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from orrery.release_hygiene import sanitize_config_dict, write_clean_json, write_derived_card


def _clean_key(key: str) -> str:
    return key.replace("._orig_mod.", ".").removeprefix("_orig_mod.")


def _stream_checkpoint_tensors(ckpt_dir: Path, keep: Callable[[str], bool]) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield `(clean_key, tensor)` for every tensor whose clean key passes `keep`, one at a time."""
    index_path = ckpt_dir / "model.safetensors.index.json"
    single_st = ckpt_dir / "model.safetensors"
    single_bin = ckpt_dir / "pytorch_model.bin"

    if index_path.is_file():
        idx = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map: dict[str, str] = idx["weight_map"]
        by_shard: dict[str, list[str]] = {}
        for raw_key, shard_name in weight_map.items():
            if keep(_clean_key(raw_key)):
                by_shard.setdefault(shard_name, []).append(raw_key)
        for shard_name, keys in by_shard.items():
            with safe_open(str(ckpt_dir / shard_name), framework="pt", device="cpu") as f:
                for raw_key in keys:
                    yield _clean_key(raw_key), f.get_tensor(raw_key).contiguous()
        return

    if single_st.is_file():
        with safe_open(str(single_st), framework="pt", device="cpu") as f:
            for raw_key in f.keys():
                clean = _clean_key(raw_key)
                if keep(clean):
                    yield clean, f.get_tensor(raw_key).contiguous()
        return

    if single_bin.is_file():
        raw_sd: dict[str, torch.Tensor] = torch.load(single_bin, map_location="cpu", weights_only=True)
        for raw_key, tensor in raw_sd.items():
            clean = _clean_key(raw_key)
            if keep(clean):
                yield clean, tensor.contiguous()
        return

    raise FileNotFoundError(
        f"No model.safetensors, model.safetensors.index.json, or pytorch_model.bin found in {ckpt_dir}"
    )


def _iter_checkpoint_tensors(ckpt_dir: Path, needle: str | None = None) -> dict[str, torch.Tensor]:
    """Read all (or needle-filtered) tensors lazily from safetensors or .bin checkpoints."""
    return dict(_stream_checkpoint_tensors(ckpt_dir, lambda k: needle is None or needle in k))


def _is_expert_key(key: str) -> bool:
    return ".experts." in key


def _check_branch_shares_core(
    base_tensors: dict[str, torch.Tensor],
    expert_idx: int,
    ckpt_dir: Path,
    *,
    tie_word_embeddings: bool = True,
) -> None:
    """Refuse a branch whose non-expert tensors differ from the base checkpoint.

    Branches are trained with everything except their own expert frozen, so router, shared expert,
    attention, embeddings and Engram must be bit-identical to the base. A branch that moved any of
    them trained its expert against a different core, and splicing that expert into the base core
    gives a model nobody trained or evaluated. Reads one branch tensor at a time (host RAM stays at
    the base checkpoint plus one tensor).
    """
    seen: set[str] = set()
    differing: list[str] = []
    for key, tensor in _stream_checkpoint_tensors(ckpt_dir, lambda k: not _is_expert_key(k)):
        seen.add(key)
        base_t = base_tensors.get(key)
        if base_t is None and tie_word_embeddings and key == "lm_head.weight":
            # Tied checkpoints saved via safetensors omit lm_head.weight, whereas .bin/state_dict
            # checkpoints include it pointing at the same values as embed_tokens.weight.
            base_t = base_tensors.get("model.embed_tokens.weight")
        if base_t is None:
            differing.append(f"{key} (absent from base)")
            continue
        if tensor.shape != base_t.shape:
            differing.append(f"{key} (shape {tuple(tensor.shape)} vs base {tuple(base_t.shape)})")
            continue
        same = (
            torch.equal(tensor, base_t)
            if tensor.dtype == base_t.dtype
            # A branch saved in a narrower dtype matches when the base rounds to the same values
            else torch.equal(tensor, base_t.to(dtype=tensor.dtype)) or torch.equal(tensor.to(dtype=base_t.dtype), base_t)
        )
        if not same:
            differing.append(key)
    # A tied `lm_head.weight` may be written by one save path and omitted by another; when
    # embeddings are untied, `lm_head.weight` is an independent core parameter and must match.
    missing = [
        k
        for k in base_tensors
        if not _is_expert_key(k) and k not in seen and not (tie_word_embeddings and k == "lm_head.weight")
    ]
    differing.extend(f"{k} (absent from branch)" for k in missing)
    if differing:
        raise ValueError(
            f"Branch checkpoint {ckpt_dir} for expert {expert_idx} does not share the base checkpoint's "
            f"frozen core: {len(differing)} non-expert tensor(s) differ (first: {differing[:5]}). "
            "Expert branches must be trained from this base with everything but their expert frozen."
        )


def merge_experts(
    base_dir: Path,
    expert_specs: list[tuple[int, Path]],
    output_dir: Path,
    *,
    dtype: str | None = None,
) -> dict[str, Any]:
    """Lazily splice `experts.<idx>.*` tensors from each specialized checkpoint into base_dir.

    Never instantiates `OrreryForCausalLM` objects; reads base tensors once, takes only the
    `.experts.<idx>.*` slices from each branch checkpoint, and streams each branch's non-expert
    tensors once to verify they equal the base (raises `ValueError` otherwise).

    The router is NOT merged or trained here: the merged model keeps the base checkpoint's router,
    so each expert fires on whatever tokens that router sends it, including tokens from domains it
    never saw in its own branch. Measure the merged model's validation loss before relying on it.
    """
    base_dir = Path(base_dir)
    output_dir = Path(output_dir)
    out_resolved = output_dir.resolve()
    if out_resolved == base_dir.resolve():
        raise ValueError(f"output_dir must be different from base_dir (both resolve to {out_resolved})")
    for _, ckpt_dir in expert_specs:
        if out_resolved == Path(ckpt_dir).resolve():
            raise ValueError(f"output_dir must not overwrite branch checkpoint {ckpt_dir}")

    cfg_path = base_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in base checkpoint {base_dir}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    num_experts = int(cfg.get("num_experts", 1))
    if num_experts <= 1:
        raise ValueError(f"Base checkpoint must have num_experts > 1, got {num_experts}")
    tie_word_embeddings = bool(cfg.get("tie_word_embeddings", True))

    seen_indices: set[int] = set()
    for expert_idx, _ in expert_specs:
        if not (0 <= expert_idx < num_experts):
            raise ValueError(f"expert_idx={expert_idx} out of range [0, {num_experts})")
        if expert_idx in seen_indices:
            raise ValueError(f"Duplicate expert_idx={expert_idx} in expert_specs")
        seen_indices.add(expert_idx)

    # Read ONLY target expert slices from each branch first so we know which base keys to skip
    branch_overrides: dict[str, torch.Tensor] = {}
    branch_keys_by_expert: dict[int, tuple[Path, set[str]]] = {}
    replaced_tensors = 0
    for expert_idx, ckpt_dir in expert_specs:
        needle = f".experts.{expert_idx}."
        branch_tensors = _iter_checkpoint_tensors(Path(ckpt_dir), needle=needle)
        if not branch_tensors:
            raise ValueError(f"No parameters matching '{needle}' found in {ckpt_dir}")
        branch_keys_by_expert[expert_idx] = (Path(ckpt_dir), set(branch_tensors.keys()))
        branch_overrides.update(branch_tensors)
        replaced_tensors += len(branch_tensors)

    # Read base checkpoint tensors, skipping keys that will be overwritten by branches
    base_tensors = _iter_checkpoint_tensors(base_dir, needle=None)
    missing = [k for k in branch_overrides if k not in base_tensors]
    if missing:
        raise ValueError(f"Branch checkpoint contains unexpected expert key(s) absent from base: {missing[:5]}")
    for expert_idx, (ckpt_dir, got_keys) in branch_keys_by_expert.items():
        needle = f".experts.{expert_idx}."
        expected_keys = {k for k in base_tensors if needle in k}
        missing_exp = sorted(expected_keys - got_keys)
        if missing_exp:
            raise ValueError(
                f"Branch checkpoint {ckpt_dir} for expert {expert_idx} is missing {len(missing_exp)} "
                f"expected expert tensor(s) (first: {missing_exp[:5]})."
            )

    # Every branch must sit on the same frozen core as the base (checked before anything is written)
    for expert_idx, ckpt_dir in expert_specs:
        _check_branch_shares_core(
            base_tensors,
            expert_idx,
            Path(ckpt_dir),
            tie_word_embeddings=tie_word_embeddings,
        )

    for name, tensor in branch_overrides.items():
        base_t = base_tensors[name]
        if tensor.shape != base_t.shape:
            raise ValueError(
                f"Shape mismatch for {name!r}: base={tuple(base_t.shape)} vs branch={tuple(tensor.shape)}"
            )
        base_tensors[name] = tensor.to(dtype=base_t.dtype).contiguous()

    # Optional output dtype cast (e.g. "bf16" for compact deployment checkpoints)
    cfg_dtype_name: str | None = None
    if dtype is not None:
        dt_map = {
            "f32": (torch.float32, "float32"),
            "fp32": (torch.float32, "float32"),
            "bf16": (torch.bfloat16, "bfloat16"),
            "f16": (torch.float16, "float16"),
        }
        if dtype.lower() not in dt_map:
            raise ValueError(f"Unsupported dtype={dtype!r} (expected one of {sorted(dt_map)})")
        target_dt, cfg_dtype_name = dt_map[dtype.lower()]
        base_tensors = {k: v.to(dtype=target_dt).contiguous() for k, v in base_tensors.items()}

    # If weights are tied, ensure lm_head.weight is not duplicated in safetensors if HF omitted it
    if tie_word_embeddings and "lm_head.weight" in base_tensors and "model.embed_tokens.weight" in base_tensors:
        base_tensors.pop("lm_head.weight")

    output_dir.mkdir(parents=True, exist_ok=True)
    save_file(base_tensors, str(output_dir / "model.safetensors"), metadata={"format": "pt"})

    # Copy config, trust_remote_code modules, tokenizer & metadata files
    pkg = Path(__file__).resolve().parent
    shutil.copy2(pkg / "configuration_orrery.py", output_dir / "configuration_orrery.py")
    shutil.copy2(pkg / "modeling_orrery.py", output_dir / "modeling_orrery.py")
    out_cfg = sanitize_config_dict(cfg)  # canonical local auto_map; the base's remote-code pointers never survive
    if cfg_dtype_name is not None:
        out_cfg["dtype"] = cfg_dtype_name
        if "torch_dtype" in out_cfg:
            out_cfg["torch_dtype"] = cfg_dtype_name
    (output_dir / "config.json").write_text(json.dumps(out_cfg, indent=2) + "\n", encoding="utf-8")
    for fname in (
        "generation_config.json",
        "tokenizer_build.json",
        "special_tokens_map.json",
    ):
        if (base_dir / fname).exists():
            write_clean_json(base_dir / fname, output_dir / fname)
    if (base_dir / "tokenizer.json").exists():
        shutil.copy2(base_dir / "tokenizer.json", output_dir / "tokenizer.json")
    if (base_dir / "tokenizer_config.json").exists():
        write_clean_json(base_dir / "tokenizer_config.json", output_dir / "tokenizer_config.json", kind="tokenizer_config")
    # The base README is untrusted text and is not copied; a fresh minimal card describes this checkpoint.
    write_derived_card(
        output_dir / "README.md",
        how=f"Merged from a base checkpoint with {len(expert_specs)} expert(s) by `orrery/merge_experts.py`.",
        config=out_cfg,
    )

    return {
        "merged_experts": len(expert_specs),
        "replaced_tensors": replaced_tensors,
        "total_tensors": len(base_tensors),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="Base HF checkpoint directory")
    parser.add_argument(
        "--expert",
        action="append",
        required=True,
        help="Expert mapping as IDX=PATH (repeatable, e.g. --expert 0=ckpt_code --expert 1=ckpt_sec)",
    )
    parser.add_argument("--out", type=Path, required=True, help="Merged HF output directory")
    parser.add_argument("--dtype", choices=["f32", "bf16", "f16"], default=None, help="Optional cast on save")
    args = parser.parse_args()

    specs: list[tuple[int, Path]] = []
    for item in args.expert:
        idx_s, path_s = item.split("=", 1)
        specs.append((int(idx_s), Path(path_s)))

    res = merge_experts(args.base, specs, args.out, dtype=args.dtype)
    print(f"Merged cleanly into {args.out}: {res}")


if __name__ == "__main__":
    main()
