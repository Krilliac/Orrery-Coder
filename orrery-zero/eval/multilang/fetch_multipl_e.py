"""Download nuprl/MultiPL-E HumanEval translations to local JSONL.

Output: ``<WORK>/orrery-zero/eval_data/multipl_e/<lang>.jsonl`` plus ``manifest.json`` holding the
dataset revision sha and the sha256 of every written file. Each row keeps the fields
``name, prompt, tests, stop_tokens, language``.

Usage:  python fetch_multipl_e.py [--langs cpp cs js ...] [--out-dir DIR]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orrery.artifact_paths import resolve_work_root  # noqa: E402
WORK_ROOT = resolve_work_root(REPO_ROOT)
DEFAULT_OUT_DIR = WORK_ROOT / "orrery-zero" / "eval_data" / "multipl_e"
DATASET = "nuprl/MultiPL-E"
DEFAULT_LANGS = ("cpp", "cs", "js", "ts", "rs", "sh", "lua", "java", "go", "php", "rb")
FIELDS = ("name", "prompt", "tests", "stop_tokens", "language")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(langs: list[str], out_dir: Path) -> dict:
    from datasets import load_dataset
    from huggingface_hub import HfApi

    revision = HfApi().dataset_info(DATASET).sha
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict = {"dataset": DATASET, "revision": revision, "files": {}}
    for lang in langs:
        config = f"humaneval-{lang}"
        try:
            ds = load_dataset(DATASET, config, split="test", revision=revision)
        except Exception as exc:  # config may not exist
            manifest["files"][lang] = {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}
            print(f"[{lang}] FAILED: {type(exc).__name__}", file=sys.stderr)
            continue
        path = out_dir / f"{lang}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as f:
            for row in ds:
                rec = {k: row[k] for k in FIELDS}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        manifest["files"][lang] = {"config": config, "problems": len(ds), "sha256": sha256_file(path)}
        print(f"[{lang}] {len(ds)} problems -> {path}")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--langs", nargs="+", default=list(DEFAULT_LANGS))
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args(argv)
    manifest = fetch(args.langs, args.out_dir)
    print(f"revision {manifest['revision']}")
    for lang, info in manifest["files"].items():
        print(f"  {lang}: {info.get('problems', info.get('error'))}")
    return manifest


if __name__ == "__main__":
    main()
