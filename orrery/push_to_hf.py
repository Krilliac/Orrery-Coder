"""Upload a packaged Orrery Hugging Face directory cleanly to the Hugging Face Hub.

Never runs automatically; requires explicit `--repo-id` and `HF_TOKEN` (or `huggingface-cli login`).

Usage:
  python orrery/push_to_hf.py --dir orrery/hf_release/orrery-tiny --repo-id YOUR_USER/orrery-tiny
"""
from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, required=True, help="Packaged HF release directory")
    parser.add_argument("--repo-id", type=str, required=True, help="Target HF Hub repo (user/name)")
    parser.add_argument("--private", action="store_true", help="Create repo as private")
    parser.add_argument("--dry-run", action="store_true", help="Verify files without uploading")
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

    files = sorted(p.name for p in args.dir.iterdir() if p.is_file())
    print(f"Verified HF release folder ({len(files)} files): {files}")
    if args.dry_run:
        print("Dry run complete; nothing uploaded.")
        return

    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    url = api.upload_folder(folder_path=str(args.dir), repo_id=args.repo_id, repo_type="model")
    print(f"Uploaded successfully: {url}")


if __name__ == "__main__":
    main()
