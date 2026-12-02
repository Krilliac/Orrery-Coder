"""Zero-sync FlexOlmo / Branch-Train-Mix expert merger.

Takes a base Astra-MCR checkpoint (`num_experts > 1`) plus one or more independently
trained expert checkpoints (e.g., Expert 0 trained on Main RTX 5070 Ti, Expert 1
trained on Node1 RX 9060 XT with 0 bytes of cross-node traffic during training) and
assembles them into a single unified Hugging Face safetensors model directory.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .modeling_astra_mcr import AstraMCRForCausalLM


def merge_experts(
    base_dir: Path,
    expert_specs: list[tuple[int, Path]],
    output_dir: Path,
) -> dict[str, int]:
    """Copy `experts.<idx>.*` tensors from each specialized checkpoint into the base model."""
    base = AstraMCRForCausalLM.from_pretrained(base_dir)
    merged_sd = base.state_dict()
    replaced_tensors = 0

    for expert_idx, ckpt_dir in expert_specs:
        branch = AstraMCRForCausalLM.from_pretrained(ckpt_dir)
        branch_sd = branch.state_dict()
        needle = f".experts.{expert_idx}."
        count = 0
        for name, tensor in branch_sd.items():
            if needle in name:
                merged_sd[name] = tensor.clone()
                count += 1
        if count == 0:
            raise ValueError(f"No parameters matching '{needle}' found in {ckpt_dir}")
        replaced_tensors += count

    base.load_state_dict(merged_sd, strict=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    base.save_pretrained(output_dir, safe_serialization=True)
    return {"merged_experts": len(expert_specs), "replaced_tensors": replaced_tensors}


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
    args = parser.parse_args()

    specs: list[tuple[int, Path]] = []
    for item in args.expert:
        idx_s, path_s = item.split("=", 1)
        specs.append((int(idx_s), Path(path_s)))

    res = merge_experts(args.base, specs, args.out)
    print(f"Merged cleanly into {args.out}: {res}")


if __name__ == "__main__":
    main()
