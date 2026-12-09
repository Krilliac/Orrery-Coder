"""Build a domain-matched, leak-free, 24-suite-decontaminated GGUF imatrix calibration corpus for Orrery 1B.

Replaces generic WikiText calibration with real Orrery 1B runtime token distributions:
  - ChatML v1 `<|im_start|>user/assistant` dialogues & `<think>...</think>` traces
  - Hermes `<tool_call>` / `<tool_response>` JSON schemas & parallel tool calls
  - Multi-file 4K code (`C++`, `Python`, `PowerShell 5.1`, `CMake`, `Rust`, `SQL`, `TypeScript`) & unified diffs
  - Step-by-step math, code execution dry-run traces, and concise general chat
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HIP_VISIBLE_DEVICES"] = "-1"

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for _p in (str(REPO_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import prepare_stage2_annealing as s2  # noqa: E402
from orrery import formats  # noqa: E402

SPECIAL_ID_TO_TEXT = {i: tok for i, tok in enumerate(formats.SPECIAL_TOKENS)}
# Self-safe leak regex aligned with orrery/update_aware_consolidation.py (Windows + Unix home paths & keys).
LEAK_RE = re.compile(
    r"(?i)(?:[a-z]:[\\/]{1,4}users[/\\]{1,4}[^\\/<>%$\x00\s\"']"
    r"|[/\\](?:home|users)[/\\]{1,4}[^\\/<>%$\x00\s\"']{2,}[/\\]"
    r"|/root[/\\]{1,4}[^\\/<>%$\x00\s\"']"
    r"|\bhf_[A-Za-z0-9]{20,}|\bghp_[A-Za-z0-9]{20,}|\bsk-(?:proj-)?[A-Za-z0-9]{20,}"
    r"|\bAKIA[0-9A-Z]{16}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----)"
)


def _render_row_text(row: dict[str, Any]) -> str | None:
    try:
        segs = s2.row_to_segments(row)
    except Exception:
        return None
    parts: list[str] = []
    for seg in segs:
        if seg.special_id is not None:
            parts.append(SPECIAL_ID_TO_TEXT.get(int(seg.special_id), ""))
        elif seg.text:
            parts.append(seg.text)
    rendered = "".join(parts).strip()
    if len(rendered) < 200:
        return None
    if LEAK_RE.search(rendered):
        return None
    return rendered


def build_imatrix_corpus(
    sources: list[tuple[str, Path, int]],
    out_txt: Path,
    eval_paths: list[Path],
    *,
    seed: int = 20261209,
    max_chunk_chars: int = 10000,
) -> dict[str, Any]:
    if not eval_paths:
        raise ValueError("At least one --eval-path is required.")
    if not sources:
        raise ValueError("At least one --source is required.")
    for name, path, quota in sources:
        if not path.is_file():
            raise FileNotFoundError(f"Missing imatrix calibration source {name!r}: {path}")
        if quota < 1:
            raise ValueError(f"Quota for imatrix source {name!r} must be >= 1, got {quota}")
    eval_index = s2.load_eval_fingerprints(eval_paths)
    rng = random.Random(seed)
    chunks: list[str] = []
    per_source: dict[str, int] = {}
    dropped_contaminated = 0

    for name, path, quota in sources:
        pool: list[str] = []
        scan_cap = max(quota * 8, 2000)
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for i, line in enumerate(fh):
                if i >= scan_cap:
                    break
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                txt = _render_row_text(row)
                if txt is None:
                    continue
                # Decontaminate full rendered text BEFORE any truncation!
                if s2.is_contaminated_text(txt, eval_index):
                    dropped_contaminated += 1
                    continue
                if len(txt) > max_chunk_chars:
                    txt = txt[:max_chunk_chars].rstrip()
                pool.append(txt)
        rng.shuffle(pool)
        picked = pool[:quota]
        chunks.extend(picked)
        per_source[name] = len(picked)

    if not chunks:
        raise ValueError("Refusing to write empty imatrix calibration corpus (0 clean chunks collected).")

    rng.shuffle(chunks)
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    # Use plain blank-line separation (no foreign <|endoftext|> marker that tokenizes into 7 literal subwords).
    content = "\n\n".join(chunks) + "\n"
    out_txt.write_text(content, encoding="utf-8", newline="\n")
    return {
        "out_txt": str(out_txt),
        "chunks_written": len(chunks),
        "bytes": out_txt.stat().st_size,
        "est_tokens": int(len(content) / 3.6),
        "dropped_contaminated": dropped_contaminated,
        "sha256": hashlib.sha256(out_txt.read_bytes()).hexdigest(),
        "per_source": per_source,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Orrery 1B domain-matched GGUF imatrix calibration corpus.")
    ap.add_argument("--source", action="append", required=True, help="name=quota=path/to/file.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--eval-path", type=Path, action="append", required=True)
    ap.add_argument("--seed", type=int, default=20261209)
    args = ap.parse_args()

    parsed: list[tuple[str, Path, int]] = []
    for spec in args.source:
        name, q_s, p_s = spec.split("=", 2)
        parsed.append((name.strip(), Path(p_s.strip()), int(q_s)))
    res = build_imatrix_corpus(parsed, args.out, args.eval_path, seed=args.seed)
    print(json.dumps(res, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
