"""Split a held-out JSONL into clean / overlap subsets by verbatim line overlap with the train shards.

For every held-out document, the fraction of its substantive lines (stripped, len >= 8, not pure
punctuation) that occur verbatim in any train document is computed. Documents below the threshold
(default 20%) go to ``heldout_clean.jsonl``; the rest to ``heldout_overlap.jsonl``. A small JSON
summary is written alongside. Existing shards are only read, never modified.

Train text is recovered by decoding the train shards of ``--shards-dir`` (native format-2 uint16,
each document framed ``[BOS ... EOS]``) with the shard set's tokenizer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for _p in (str(REPO_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from orrery.artifact_paths import portable_path, resolve_work_root
from build_pretrain_corpus import line_overlap_fraction, substantive_lines  # noqa: E402

DEFAULT_THRESHOLD = 0.20


def iter_shard_docs(shards_dir: Path, tokenizer: Any, *, decode_batch: int = 256) -> Iterator[str]:
    """Yield decoded train document texts from the format-2 shards listed in ``manifest.json``."""
    manifest = json.loads((Path(shards_dir) / "manifest.json").read_text(encoding="utf-8"))
    bos = int(manifest["bos_token_id"])
    eos = int(manifest["eos_token_id"])
    pending: list[list[int]] = []
    for rec in manifest["shards"]["train_shards"]:
        arr = np.fromfile(Path(shards_dir) / rec["filename"], dtype="<u2")
        starts = np.flatnonzero(arr == bos)
        ends = np.append(starts[1:], arr.size)
        for s, e in zip(starts, ends):
            seg = arr[s + 1 : e]
            if seg.size and int(seg[-1]) == eos:
                seg = seg[:-1]
            pending.append(seg.astype(np.int64).tolist())
            if len(pending) >= decode_batch:
                yield from tokenizer.batch_decode(pending, skip_special_tokens=False)
                pending = []
    if pending:
        yield from tokenizer.batch_decode(pending, skip_special_tokens=False)


def build_train_line_set(texts: Iterable[str]) -> set[str]:
    lines: set[str] = set()
    for t in texts:
        lines.update(substantive_lines(t))
    return lines


def split_heldout(
    heldout_jsonl: Path,
    train_lines: set[str],
    out_dir: Path,
    *,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, Any]:
    """Write heldout_clean.jsonl / heldout_overlap.jsonl / heldout_overlap_summary.json; returns the summary."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {"clean": {"docs": 0, "tokens": 0, "chars": 0}, "overlap": {"docs": 0, "tokens": 0, "chars": 0}}
    fractions: list[float] = []
    by_repo: dict[str, dict[str, int]] = {}
    digest = hashlib.sha256()
    with Path(heldout_jsonl).open("rb") as src, (out_dir / "heldout_clean.jsonl").open(
        "w", encoding="utf-8", newline="\n"
    ) as clean_fh, (out_dir / "heldout_overlap.jsonl").open("w", encoding="utf-8", newline="\n") as overlap_fh:
        for line in src:
            digest.update(line)
            if not line.strip():
                continue
            row = json.loads(line)
            frac = line_overlap_fraction(substantive_lines(str(row.get("text", ""))), train_lines)
            row["train_line_overlap"] = round(frac, 6)
            kind = "overlap" if frac >= threshold else "clean"
            (overlap_fh if kind == "overlap" else clean_fh).write(json.dumps(row, ensure_ascii=False) + "\n")
            c = counts[kind]
            c["docs"] += 1
            c["tokens"] += int(row.get("num_tokens") or 0)
            c["chars"] += len(str(row.get("text", "")))
            fractions.append(frac)
            repo = str(row.get("repo") or row.get("source") or "unknown")
            by_repo.setdefault(repo, {"clean": 0, "overlap": 0})[kind] += 1
    summary = {
        "heldout_jsonl": portable_path(heldout_jsonl, out_dir),
        "heldout_sha256": digest.hexdigest(),
        "threshold": threshold,
        "min_line_chars": 8,
        "train_unique_substantive_lines": len(train_lines),
        "docs_total": len(fractions),
        "clean": counts["clean"],
        "overlap": counts["overlap"],
        "overlap_token_fraction": round(
            counts["overlap"]["tokens"] / max(1, counts["overlap"]["tokens"] + counts["clean"]["tokens"]), 6
        ),
        "mean_overlap_fraction": round(sum(fractions) / max(1, len(fractions)), 6),
        "by_repo": dict(sorted(by_repo.items())),
        "outputs": {
            "clean": "heldout_clean.jsonl",
            "overlap": "heldout_overlap.jsonl",
        },
    }
    (out_dir / "heldout_overlap_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    work = resolve_work_root(REPO_ROOT, outside=REPO_ROOT.parent.parent)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shards-dir", type=Path, default=work / "orrery-zero" / "pretrain_shards")
    ap.add_argument("--heldout-jsonl", type=Path, default=None, help="default: <shards-dir>/heldout_repo_split.jsonl")
    ap.add_argument("--tokenizer-dir", type=Path, default=work / "orrery-zero" / "tokenizer" / "tok32k_code_v2")
    ap.add_argument("--out-dir", type=Path, default=None, help="default: <shards-dir>/../heldout_split (never inside the shard set)")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    args = ap.parse_args(argv)

    from transformers import PreTrainedTokenizerFast

    held = args.heldout_jsonl or args.shards_dir / "heldout_repo_split.jsonl"
    out_dir = args.out_dir or args.shards_dir.parent / "heldout_split"
    if out_dir.resolve() == args.shards_dir.resolve():
        raise SystemExit("--out-dir must differ from --shards-dir (existing shards are never modified)")
    tok = PreTrainedTokenizerFast.from_pretrained(str(args.tokenizer_dir))
    lines = build_train_line_set(iter_shard_docs(args.shards_dir, tok))
    summary = split_heldout(held, lines, out_dir, threshold=args.threshold)
    print(json.dumps({k: v for k, v in summary.items() if k != "by_repo"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
