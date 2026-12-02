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

import sys
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from orrery.release_hygiene import audit_release_json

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
    """Tags listed in the YAML front matter of a model card (empty when there is none).

    Supports both block lists (``tags:\n- foo``) and inline YAML sequences (``tags: [foo, bar]``).
    """
    text = readme_text.lstrip("\ufeff")
    if not text.startswith("---"):
        return []
    parts = text.split("---", 2)
    if len(parts) < 3:
        return []
    tags: list[str] = []
    in_tags = False
    for raw_line in parts[1].splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        stripped = line.strip()
        if not stripped:
            continue
        if not line.startswith((" ", "\t")) and stripped.startswith("tags:"):
            rest = stripped[len("tags:") :].strip()
            if rest.startswith("[") and rest.endswith("]"):
                inner = rest[1:-1].strip()
                if inner:
                    tags.extend(item.strip().strip("'\"") for item in inner.split(",") if item.strip().strip("'\""))
                in_tags = False
            else:
                in_tags = True
        elif in_tags and stripped.startswith("- "):
            item = stripped[2:].strip().strip("'\"")
            if item:
                tags.append(item)
        elif not line.startswith((" ", "\t")):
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
    overclaimed = sorted({t.lower() for t in tags if t.lower() in checked and t.lower() not in allowed})
    if overclaimed:
        raise ValueError(
            f"Model card {release_dir / 'README.md'} claims features this checkpoint does not have: "
            f"{overclaimed}. Regenerate the card (train_lm.build_model_card) or remove those tags."
        )
    return tags


def _verify_safetensors_weights(release_dir: Path) -> list[str]:
    """Return missing weight files for either single-file or sharded safetensors checkpoints."""
    single = release_dir / "model.safetensors"
    if single.is_file():
        return []
    index_path = release_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        return ["model.safetensors (or model.safetensors.index.json + shards)"]
    index = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map = index.get("weight_map") if isinstance(index, dict) else None
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"Invalid or empty weight_map in {index_path}")
    shards = sorted({str(fname) for fname in weight_map.values()})
    return [s for s in shards if not (release_dir / s).is_file()]


# Files a packaged release may publish. Nothing else in the folder is uploaded (no training states, logs,
# local exports or stray files); sharded weights are added from the index.
UPLOAD_ALLOWLIST = (
    "config.json",
    "generation_config.json",
    "configuration_orrery.py",
    "modeling_orrery.py",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "README.md",
    "training_metrics.json",
    "model.safetensors",
    "model.safetensors.index.json",
)


def release_upload_files(release_dir: Path) -> list[str]:
    """The exact file names to upload: allowlisted files that exist, plus the shards the weight index names."""
    names = [n for n in UPLOAD_ALLOWLIST if (release_dir / n).is_file()]
    index_path = release_dir / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map") or {}
        for shard in sorted({str(f) for f in weight_map.values()}):
            if Path(shard).name != shard:
                raise ValueError(f"Weight index names a shard outside the release folder: {shard!r}")
            if shard not in names:
                names.append(shard)
    return names


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, required=True, help="Packaged HF release directory")
    parser.add_argument("--repo-id", type=str, required=True, help="Target HF Hub repo (user/name)")
    parser.add_argument("--private", action="store_true", help="Create repo as private")
    parser.add_argument("--dry-run", action="store_true", help="Verify files without uploading")
    parser.add_argument("--skip-card-check", action="store_true", help="Upload even if the card tags over-claim")
    args = parser.parse_args(argv)

    if not args.dir.is_dir():
        raise FileNotFoundError(f"Release directory does not exist: {args.dir}")

    required = [
        "config.json",
        "configuration_orrery.py",
        "modeling_orrery.py",
        "tokenizer.json",
        "README.md",
    ]
    missing = [f for f in required if not (args.dir / f).is_file()]
    missing.extend(_verify_safetensors_weights(args.dir))
    if missing:
        raise FileNotFoundError(f"Release dir {args.dir} is missing required HF files: {missing}")

    problems = audit_release_json(args.dir)
    if problems:
        raise ValueError(
            f"Refusing to upload {args.dir}: remote-code pointers in the release JSON ({'; '.join(problems)}). "
            f"Regenerate the release with train_lm/grow_model/merge_experts, or remove the entries."
        )

    if not args.skip_card_check:
        tags = check_model_card(args.dir)
        print(f"Model card tags match the checkpoint config: {tags}")

    files = release_upload_files(args.dir)
    skipped = sorted(p.name for p in args.dir.iterdir() if p.name not in files)
    print(f"Verified HF release folder. Will upload exactly {len(files)} files: {files}")
    if skipped:
        print(f"Not uploaded (not on the allowlist): {skipped}")
    if args.dry_run:
        print("Dry run complete; nothing uploaded.")
        return

    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    operations = [CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(args.dir / name)) for name in files]
    info = api.create_commit(
        repo_id=args.repo_id,
        repo_type="model",
        operations=operations,
        commit_message="Upload Orrery release files",
    )
    print(f"Uploaded {len(files)} files: {files}")
    print(f"Uploaded successfully: {getattr(info, 'commit_url', info)}")


if __name__ == "__main__":
    main()
