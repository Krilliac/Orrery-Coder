"""Upload a packaged Orrery Hugging Face directory cleanly to the Hugging Face Hub.

Never runs automatically; requires explicit `--repo-id` and `HF_TOKEN` (or `huggingface-cli login`).

Before uploading, the model card is checked against the checkpoint's own `config.json`: a card whose
tags claim a feature the checkpoint does not have (`engram`, `flexolmo`, `gated-deltanet`) is refused.

Usage:
  python orrery/push_to_hf.py --dir orrery/hf_release/orrery-tiny --repo-id YOUR_USER/orrery-tiny
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

# Feature tags a card may carry only when the checkpoint really has the feature.
CONFIG_FEATURE_TAGS = ("flexolmo", "engram", "gated-deltanet")
# Feature tags that depend on how the checkpoint was trained (recorded in training_metrics.json).
TRAINING_FEATURE_TAGS = ("muon", "sparseloco")
TRANSFORMERS_REQUIREMENT = "transformers>=5.24"


def config_layer_types(config: dict[str, Any]) -> list[str]:
    """All mixer layer types of a checkpoint config (prelude + trunk + coda)."""
    types: list[str] = []
    for key in ("prelude_layer_types", "trunk_layer_types", "coda_layer_types"):
        types.extend(str(t) for t in (config.get(key) or []))
    return types


def card_feature_tags(config: dict[str, Any], optimizer: str | None, sparseloco: bool) -> list[str]:
    """Feature tags that are true for this checkpoint, in a fixed order.

    - ``muon``: trained with the Muon optimizer.
    - ``flexolmo``: more than one FlexOlmo expert in the config.
    - ``engram``: the Engram memory is enabled in the config.
    - ``gated-deltanet``: at least one DeltaNet mixer layer in the config.
    - ``sparseloco``: trained against a SparseLoCo coordinator.
    """
    tags: list[str] = []
    if optimizer == "muon":
        tags.append("muon")
    if int(config.get("num_experts", 1) or 1) > 1:
        tags.append("flexolmo")
    if bool(config.get("use_engram", False)):
        tags.append("engram")
    if "deltanet" in config_layer_types(config):
        tags.append("gated-deltanet")
    if sparseloco:
        tags.append("sparseloco")
    return tags


def read_card_tags(readme_text: str) -> list[str]:
    """Tags listed in the YAML front matter of a model card (empty when there is none)."""
    if not readme_text.startswith("---"):
        return []
    parts = readme_text.split("---", 2)
    if len(parts) < 3:
        return []
    tags: list[str] = []
    in_tags = False
    for line in parts[1].splitlines():
        if line.strip() == "tags:":
            in_tags = True
        elif in_tags and line.lstrip().startswith("- "):
            tags.append(line.lstrip()[2:].strip().strip("'\""))
        elif line.strip() and not line.startswith(" "):
            in_tags = False
    return tags


def check_model_card(release_dir: Path) -> list[str]:
    """Raise ``ValueError`` if the card's tags claim features this checkpoint does not have.

    Config-backed tags are checked against ``config.json``; ``muon`` / ``sparseloco`` are checked against
    ``training_metrics.json`` when that file is present. Returns the card's tags.
    """
    config = json.loads((release_dir / "config.json").read_text(encoding="utf-8"))
    tags = read_card_tags((release_dir / "README.md").read_text(encoding="utf-8"))

    optimizer: str | None = None
    sparseloco = False
    metrics_path = release_dir / "training_metrics.json"
    have_metrics = metrics_path.is_file()
    if have_metrics:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        optimizer = metrics.get("optimizer")
        sparseloco = bool(metrics.get("sparseloco", False))

    allowed = set(card_feature_tags(config, optimizer=optimizer, sparseloco=sparseloco))
    checked = set(CONFIG_FEATURE_TAGS) | (set(TRAINING_FEATURE_TAGS) if have_metrics else set())
    overclaimed = sorted(t for t in tags if t in checked and t not in allowed)
    if overclaimed:
        raise ValueError(
            f"Model card {release_dir / 'README.md'} claims features this checkpoint does not have: "
            f"{overclaimed}. Regenerate the card (train_lm.build_model_card) or remove those tags."
        )
    return tags


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, required=True, help="Packaged HF release directory")
    parser.add_argument("--repo-id", type=str, required=True, help="Target HF Hub repo (user/name)")
    parser.add_argument("--private", action="store_true", help="Create repo as private")
    parser.add_argument("--dry-run", action="store_true", help="Verify files without uploading")
    parser.add_argument("--skip-card-check", action="store_true", help="Upload even if the card tags over-claim")
    args = parser.parse_args()

    required = [
        "config.json",
        "model.safetensors",
        "configuration_orrery.py",
        "modeling_orrery.py",
        "tokenizer.json",
        "README.md",
    ]
    missing = [f for f in required if not (args.dir / f).exists()]
    if missing:
        raise FileNotFoundError(f"Release dir {args.dir} is missing required HF files: {missing}")

    if not args.skip_card_check:
        tags = check_model_card(args.dir)
        print(f"Model card tags match the checkpoint config: {tags}")

    files = sorted(p.name for p in args.dir.iterdir() if p.is_file())
    print(f"Verified HF release folder ({len(files)} files): {files}")
    if args.dry_run:
        print("Dry run complete; nothing uploaded.")
        return

    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    url = api.upload_folder(folder_path=str(args.dir), repo_id=args.repo_id, repo_type="model")
    print(f"Uploaded successfully: {url}")


if __name__ == "__main__":
    main()
