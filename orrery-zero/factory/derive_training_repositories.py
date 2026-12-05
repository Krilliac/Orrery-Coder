"""Derive a legacy shard generation's training provenance without changing its data.

Requires the original split/train JSONL files and tokenizer. Replays the recorded
selection into temporary CPU-only shards, then checks validation and the entire
ordered training token stream against the existing generation. This also resolves
identical path/content documents attributed to different repositories. The only
persistent output is training_repositories.json next to the existing manifest.
No source shard, tokenizer, split file, or manifest is modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Sequence

import build_multilang_shards as builder
from orrery.data_pipeline import compute_file_sha256, verify_manifest
from orrery.dataset_files import validate_language


def _training_stream_sha256(directory: Path, manifest: dict[str, Any]) -> str:
    """Hash the ordered train stream independently of its shard partitioning."""
    digest = hashlib.sha256()
    for shard in manifest["shards"]["train_shards"]:
        with (directory / shard["filename"]).open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def derive_training_repositories(
    data_dir: Path, *, split_dir: Path, tokenizer_dir: Path,
) -> dict[str, Any]:
    """Verify a deterministic replay and atomically write its repository sidecar.

    The caller owns the data directory and must serialize this operation with shard
    publication. Temporary replay files are private to this call and removed on exit.
    Memory use follows the existing CPU shard builder, plus a streamed SHA256 buffer.
    """
    data_dir, split_dir, tokenizer_dir = Path(data_dir), Path(split_dir), Path(tokenizer_dir)
    manifest_path = data_dir / "manifest.json"
    manifest_sha = compute_file_sha256(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    verify_manifest(data_dir, tokenizer_dir=tokenizer_dir)
    split_path = split_dir / builder.SPLIT_MANIFEST_NAME
    split_bytes = split_path.read_bytes()
    if hashlib.sha256(split_bytes).hexdigest() != manifest["split_manifest_sha256"]:
        raise ValueError("split manifest hash does not match the shard generation")
    split = json.loads(split_bytes)
    languages = [validate_language(lang) for lang in split["languages"]]
    split_dir = builder.split_generation_dir(split_dir, split)
    for lang in languages:
        metadata = split["languages"][lang]
        if compute_file_sha256(split_dir / "train" / f"{lang}.jsonl") != metadata["train_sha256"]:
            raise ValueError(f"split train hash does not match for {lang}")
    mix = manifest["mix"]
    with tempfile.TemporaryDirectory(prefix=".derive-training-repos-", dir=data_dir.parent) as temp:
        replay_dir = Path(temp) / "replay"
        replay = builder.run_shards(
            split_dir=split_dir, tokenizer_dir=tokenizer_dir, out_dir=replay_dir,
            seed=mix["seed"], alpha=mix["alpha"], total_tokens=mix["total_tokens_requested"],
            max_repeat=mix["max_repeat"], val_tokens=mix["val_tokens_requested"],
            sample_fraction=mix["sample_fraction"], workers=1, verify_seq_len=16,
        )
        if (replay["shards"]["val"]["sha256"] != manifest["shards"]["val"]["sha256"]
                or replay["doc_counts"] != manifest["doc_counts"]
                or _training_stream_sha256(replay_dir, replay) != _training_stream_sha256(data_dir, manifest)):
            raise ValueError("replayed token stream differs from the existing shards")
    if compute_file_sha256(manifest_path) != manifest_sha:
        raise ValueError("manifest changed during repository derivation")
    result = {
        "training_repositories": replay["training_repositories"],
        "unknown_training_provenance": replay["unknown_training_provenance"],
        "manifest_sha256": manifest_sha,
        "training_shards_sha256": {
            shard["filename"]: shard["sha256"] for shard in manifest["shards"]["train_shards"]
        },
        "split_manifest_sha256": manifest["split_manifest_sha256"],
    }
    # Recheck source hashes before publishing so changed data cannot gain a sidecar.
    verify_manifest(data_dir, tokenizer_dir=tokenizer_dir)
    sidecar = data_dir / "training_repositories.json"
    fd, temporary = tempfile.mkstemp(prefix=".training_repositories-", suffix=".json", dir=data_dir.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write((json.dumps(result, indent=2, sort_keys=True) + "\n").encode("utf-8"))
        os.replace(temporary, sidecar)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    result = derive_training_repositories(
        args.data_dir, split_dir=args.split_dir, tokenizer_dir=args.tokenizer_dir,
    )
    print(f"Wrote {len(result['training_repositories'])} training repositories to {args.data_dir / 'training_repositories.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
