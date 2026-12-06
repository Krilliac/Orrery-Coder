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
import os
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


def _unlink(path: Path) -> None:
    path.unlink(missing_ok=True)


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(text, encoding="utf-8", newline="\n")
        os.replace(tmp, path)
    finally:
        _unlink(tmp)


def _reconcile(out_dir: Path, revision: str, langs: list[str]) -> dict:
    """Keep manifest entries that still describe their file at this revision; delete every other stale language ``*.jsonl``.

    A language that is not being fetched now is retained only when the existing manifest has the same dataset and
    revision and the file's sha256 still matches its entry.  Anything else cannot be traced to a revision and is removed.
    """
    kept: dict = {}
    manifest_path = out_dir / "manifest.json"
    old: dict = {}
    if manifest_path.is_file():
        try:
            old = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            old = {}
    if isinstance(old, dict) and old.get("dataset") == DATASET and old.get("revision") == revision:
        for lang, info in (old.get("files") or {}).items():
            path = out_dir / f"{lang}.jsonl"
            if (lang not in langs and isinstance(info, dict) and info.get("sha256") and path.is_file()
                    and sha256_file(path) == info["sha256"]):
                kept[lang] = info
    # Only files this tool can have written are candidates: the default languages, the requested ones and every language
    # in the old manifest.  Anything else in a shared --out-dir (a completions cache, dumps, the hand suites) is left alone.
    owned = set(DEFAULT_LANGS) | set(langs)
    old_files = old.get("files") if isinstance(old, dict) else None
    if isinstance(old_files, dict):
        owned |= {str(k) for k in old_files}
    for path in out_dir.glob("*.jsonl"):
        if path.stem in owned and path.stem not in kept:
            _unlink(path)
    return kept


def fetch(langs: list[str], out_dir: Path) -> dict:
    from datasets import load_dataset
    from huggingface_hub import HfApi

    revision = HfApi().dataset_info(DATASET).sha
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict = {"dataset": DATASET, "revision": revision, "files": _reconcile(out_dir, revision, langs)}
    try:
        for lang in langs:
            config = f"humaneval-{lang}"
            path = out_dir / f"{lang}.jsonl"
            try:
                ds = load_dataset(DATASET, config, split="test", revision=revision)
                lines = []
                for row in ds:
                    rec = {k: row[k] for k in FIELDS}
                    lines.append(json.dumps(rec, ensure_ascii=False) + "\n")
                tmp = path.with_name(path.name + ".tmp")
                try:
                    with tmp.open("w", encoding="utf-8", newline="\n") as f:
                        f.writelines(lines)
                    digest = sha256_file(tmp)
                    os.replace(tmp, path)
                finally:
                    _unlink(tmp)
            except Exception as exc:  # config may not exist, or a row lacks a field
                _unlink(path)  # never leave a file from an older revision next to an error entry
                manifest["files"][lang] = {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}
                print(f"[{lang}] FAILED: {type(exc).__name__}", file=sys.stderr)
                continue
            manifest["files"][lang] = {"config": config, "problems": len(ds), "sha256": digest}
            print(f"[{lang}] {len(ds)} problems -> {path}")
    finally:
        # Written atomically and also when the loop is interrupted, so the manifest always describes the files on disk.
        _write_atomic(out_dir / "manifest.json", json.dumps(manifest, indent=2) + "\n")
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
