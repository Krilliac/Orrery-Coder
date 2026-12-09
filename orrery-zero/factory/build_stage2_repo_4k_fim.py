"""Build true multi-file 2.5K-4K repository context & repo-level FIM JSONL from clean `split_ml_v4/train`.

Directly exercises Orrery's 4K/8K RoPE ABF context extension (`rope_theta=50000` / `150000`) and native
`<|repo_name|>` (id 14) + `<|fim_prefix|>`/`<|fim_suffix|>`/`<|fim_middle|>` (ids 10/11/12) tokens without
introducing internal `<|file_sep|>` (id 15) tokens that would falsely split `intra_doc_mask=True` attention.

Strictly CPU-only, streams one language JSONL at a time for bounded RAM, zero private data, permissive-only
(`split_ml_v4` train repos strictly disjoint from heldout repos; 24-suite decontamination runs during sharding).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HIP_VISIBLE_DEVICES"] = "-1"

ID_FIM_PREFIX = 10
ID_FIM_SUFFIX = 11
ID_FIM_MIDDLE = 12
ID_REPO_NAME = 14

# Language target budgets (docs) — intentionally lifts systems/C++/CMake/PowerShell/Rust/SQL/TS alongside Python.
LANG_DOC_TARGETS: dict[str, int] = {
    "python": 24000,
    "cpp": 18000,
    "c": 14000,
    "csharp": 12000,
    "rust": 11000,
    "typescript": 11000,
    "javascript": 9000,
    "go": 9000,
    "java": 7000,
    "shell": 7000,
    "powershell": 5500,
    "cmake": 4500,
    "sql": 4500,
    "makefile": 2500,
    "batch": 2000,
    "dockerfile": 2000,
    "yaml": 3000,
    "json": 2000,
    "markdown": 4000,
    "lua": 2000,
    "kotlin": 2500,
    "ruby": 2000,
    "php": 2000,
    "html": 1500,
    "css": 1000,
}

MIN_PACK_CHARS = 5000
MAX_PACK_CHARS = 12200  # ~3.3K tokens: fits cleanly inside seq_len=4096 so repo FIM middle never splits across rows
MAX_FILE_CHARS = 4800
MIN_FILE_CHARS = 180


def _seg(text: str = "", special_id: int | None = None, supervised: bool = True) -> dict[str, Any]:
    out: dict[str, Any] = {"text": text, "supervised": bool(supervised)}
    if special_id is not None:
        out["special_id"] = int(special_id)
    return out


def _clean_code(text: str) -> str:
    """Normalize line endings and trim outer whitespace (literal encoder keeps all content tokens >= 40)."""
    if not text:
        return ""
    return text.replace("\r\n", "\n").strip()


def _dir_prefix(rel_path: str) -> str:
    p = rel_path.replace("\\", "/")
    idx = p.rfind("/")
    return p[:idx] if idx >= 0 else ""


def _build_continuation_doc(repo: str, files: list[tuple[str, str]], lang: str) -> dict[str, Any]:
    """Pack multiple files from one repo into a single 2.5K-4K multi-file document (no internal <|file_sep|>!)."""
    segs: list[dict[str, Any]] = [
        _seg("", ID_REPO_NAME, supervised=False),
        _seg(f"{repo}\n", None, supervised=False),
    ]
    for idx, (path, code) in enumerate(files):
        header = f"\n--- FILE: {path} ---\n" if idx > 0 else f"--- FILE: {path} ---\n"
        # First file sets cross-file context (still supervised for language modeling); all files supervised.
        segs.append(_seg(header + code + "\n", None, supervised=True))
    return {
        "segments": segs,
        "meta": {"source": "repo_4k_continuation", "lang": lang, "num_files": len(files)},
    }


def _build_repo_fim_doc(
    repo: str,
    files: list[tuple[str, str]],
    lang: str,
    rng: random.Random,
) -> dict[str, Any] | None:
    """Build a multi-file repo-level FIM doc: context files + PSM or SPM split on final target file."""
    if len(files) < 2:
        return None
    ctx_files = files[:-1]
    target_path, target_code = files[-1]
    lines = target_code.splitlines(keepends=True)
    if len(lines) < 10:
        return None

    # Pick a clean multi-line middle span (15%-40% of lines, at least 2 lines, <= 24 lines).
    n_lines = len(lines)
    span_len = max(2, min(24, rng.randint(max(2, n_lines // 8), max(3, n_lines // 3))))
    max_start = n_lines - span_len - 1
    if max_start <= 1:
        return None
    start = rng.randint(1, max_start)
    end = start + span_len

    prefix = "".join(lines[:start])
    middle = "".join(lines[start:end])
    suffix = "".join(lines[end:])
    if len(middle.strip()) < 24:
        return None

    segs: list[dict[str, Any]] = [
        _seg("", ID_REPO_NAME, supervised=False),
        _seg(f"{repo}\n", None, supervised=False),
    ]
    for idx, (path, code) in enumerate(ctx_files):
        header = f"\n--- FILE: {path} ---\n" if idx > 0 else f"--- FILE: {path} ---\n"
        segs.append(_seg(header + code + "\n", None, supervised=False))

    use_spm = rng.random() < 0.50
    target_header = f"\n--- FILE: {target_path} ---\n"
    if use_spm:
        # Suffix-Prefix-Middle
        segs.extend([
            _seg("", ID_FIM_PREFIX, supervised=False),
            _seg("", ID_FIM_SUFFIX, supervised=False),
            _seg(suffix, None, supervised=False),
            _seg("", ID_FIM_MIDDLE, supervised=False),
            _seg(target_header + prefix, None, supervised=False),
            _seg(middle, None, supervised=True),
        ])
    else:
        # Prefix-Suffix-Middle
        segs.extend([
            _seg("", ID_FIM_PREFIX, supervised=False),
            _seg(target_header + prefix, None, supervised=False),
            _seg("", ID_FIM_SUFFIX, supervised=False),
            _seg(suffix, None, supervised=False),
            _seg("", ID_FIM_MIDDLE, supervised=False),
            _seg(middle, None, supervised=True),
        ])
    return {
        "segments": segs,
        "meta": {"source": "repo_4k_fim", "lang": lang, "mode": "spm" if use_spm else "psm", "num_files": len(files)},
    }


def _pack_repo_groups(
    repo: str,
    files: list[tuple[str, str]],
    lang: str,
    rng: random.Random,
    fim_prob: float,
) -> list[dict[str, Any]]:
    # Sort files by directory & filename so headers/sources and sibling modules land adjacent.
    ordered = sorted(files, key=lambda x: (_dir_prefix(x[0]), x[0]))
    docs: list[dict[str, Any]] = []
    cur: list[tuple[str, str]] = []
    cur_chars = len(repo) + 16

    def _emit(chunk: list[tuple[str, str]]) -> None:
        if len(chunk) < 2:
            return
        total_c = sum(len(p) + len(c) + 20 for p, c in chunk)
        if total_c < MIN_PACK_CHARS:
            return
        if rng.random() < fim_prob:
            doc = _build_repo_fim_doc(repo, chunk, lang, rng)
            if doc is not None:
                docs.append(doc)
                return
        docs.append(_build_continuation_doc(repo, chunk, lang))

    for path, code in ordered:
        entry_len = len(path) + len(code) + 24
        if cur and (cur_chars + entry_len > MAX_PACK_CHARS or len(cur) >= 8):
            _emit(cur)
            cur = []
            cur_chars = len(repo) + 16
        cur.append((path, code))
        cur_chars += entry_len
    if cur:
        _emit(cur)
    return docs


def build_repo_4k_fim(
    split_train_dir: Path,
    out_path: Path,
    *,
    scale: float = 1.0,
    fim_prob: float = 0.35,
    seed: int = 20261209,
    max_files_per_repo: int = 16,
) -> dict[str, Any]:
    t0 = time.time()
    rng = random.Random(seed)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    per_lang_written: dict[str, int] = {}
    per_lang_fim: dict[str, int] = {}
    total_written = 0
    total_chars = 0

    with out_path.open("w", encoding="utf-8", newline="\n") as out_fh:
        for lang, base_target in LANG_DOC_TARGETS.items():
            target = max(1, int(round(base_target * scale)))
            src_file = split_train_dir / f"{lang}.jsonl"
            if not src_file.is_file():
                continue

            # Stream one language at a time; cap stored files per repo so RAM stays tiny (~150-300 MB).
            repos: dict[str, list[tuple[str, str]]] = defaultdict(list)
            seen_paths: set[tuple[str, str]] = set()
            max_repos_cap = max(target * 4, 8000)

            with src_file.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    repo = str(row.get("repo") or "").strip()
                    path = str(row.get("path") or "").strip()
                    text = _clean_code(str(row.get("text") or ""))
                    if not repo or not path or not (MIN_FILE_CHARS <= len(text) <= MAX_FILE_CHARS):
                        continue
                    if repo not in repos and len(repos) >= max_repos_cap:
                        continue
                    if len(repos[repo]) >= max_files_per_repo:
                        continue
                    key = (repo, path)
                    if key in seen_paths:
                        continue
                    seen_paths.add(key)
                    repos[repo].append((path, text))

            multi_repos = [(r, fs) for r, fs in repos.items() if len(fs) >= 2]
            rng.shuffle(multi_repos)

            written_lang = 0
            fim_lang = 0
            for repo, fs in multi_repos:
                if written_lang >= target:
                    break
                docs = _pack_repo_groups(repo, fs, lang, rng, fim_prob=fim_prob)
                for d in docs:
                    if written_lang >= target:
                        break
                    out_fh.write(json.dumps(d, ensure_ascii=False, separators=(",", ":")) + "\n")
                    written_lang += 1
                    total_written += 1
                    total_chars += sum(len(s.get("text", "")) for s in d["segments"])
                    if d["meta"]["source"] == "repo_4k_fim":
                        fim_lang += 1

            per_lang_written[lang] = written_lang
            per_lang_fim[lang] = fim_lang
            repos.clear()
            seen_paths.clear()
            print(f"[repo_4k_fim] {lang:12s}: written={written_lang:6d} (fim={fim_lang:5d}) total={total_written:,}", flush=True)

    summary = {
        "out_path": str(out_path),
        "total_docs": total_written,
        "total_chars": total_chars,
        "est_tokens": int(total_chars / 3.6),
        "size_bytes": out_path.stat().st_size,
        "wall_seconds": round(time.time() - t0, 2),
        "per_lang_docs": per_lang_written,
        "per_lang_fim": per_lang_fim,
    }
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Build 2.5K-4K multi-file repo context & repo-level FIM JSONL.")
    ap.add_argument(
        "--split-train-dir",
        type=Path,
        required=True,
        help="Path to clean multi-language train JSONL dir (e.g. split_ml_v4/.../train)",
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--fim-prob", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=20261209)
    args = ap.parse_args()
    summary = build_repo_4k_fim(
        args.split_train_dir,
        args.out,
        scale=args.scale,
        fim_prob=args.fim_prob,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
