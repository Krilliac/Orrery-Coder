"""Split a held-out JSONL into clean / overlap subsets by verbatim line overlap with the train shards.

For every held-out document, the fraction of its substantive lines (stripped, len >= 8, not pure
punctuation) that occur verbatim in any train document is computed. Documents below the threshold
(default 20%) go to ``heldout_clean.jsonl``; the rest to ``heldout_overlap.jsonl``. A small JSON
summary is written alongside. Existing shards are only read, never modified.

Train text is recovered by decoding the train shards of ``--shards-dir`` (native format-2 uint16; documents
framed ``[BOS ... EOS]`` or, for multilang shards, ``<|file_sep|>path\\ncode<eos>``) with the shard set's tokenizer.
The shard manifest is verified first, and a run that finds no train documents fails.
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

from orrery.artifact_paths import portable_path
from build_pretrain_corpus import line_overlap_fraction, substantive_lines  # noqa: E402

DEFAULT_THRESHOLD = 0.20


def iter_shard_docs(shards_dir: Path, tokenizer: Any, *, decode_batch: int = 256, unique: bool = False) -> Iterator[str]:
    """Yield decoded train document texts from the shards listed in ``manifest.json``.

    Two framings are understood: multilang file-sep shards (``[<|file_sep|>] path\\ncode <eos>``, no BOS; the
    manifest carries ``file_sep_encoding``) are split on ``eos``, and the leading path line is dropped; legacy
    ``[BOS ... EOS]`` shards are split on ``bos_token_id``. Fail-closed: raises ValueError when no train document
    is found or when a shard yields a different number of documents than its manifest ``raw_docs``.
    With ``unique`` a document whose token sequence was already yielded (mix repeats) is skipped; the union of
    lines, which is all the overlap check uses, is unchanged.
    """
    manifest = json.loads((Path(shards_dir) / "manifest.json").read_text(encoding="utf-8"))
    eos = int(manifest["eos_token_id"])
    file_sep_framing = "file_sep_encoding" in manifest
    sep_id = manifest.get("file_sep_token_id") if manifest.get("file_sep_encoding") == "special-token-id" else None
    bos = None if file_sep_framing else int(manifest["bos_token_id"])
    pending: list[list[int]] = []
    total = 0
    seen: set[bytes] = set()

    def flush(batch: list[list[int]]) -> Iterator[str]:
        for text in tokenizer.batch_decode(batch, skip_special_tokens=False):
            if file_sep_framing:
                text = text.split("\n", 1)[1] if "\n" in text else ""  # drop the path line (and literal file_sep)
            yield text

    for rec in manifest["shards"]["train_shards"]:
        arr = np.fromfile(Path(shards_dir) / rec["filename"], dtype="<u2")
        docs: list[np.ndarray] = []
        if file_sep_framing:
            ends = np.flatnonzero(arr == eos)
            begin = 0
            for e in ends:
                seg = arr[begin:e]  # eos excluded
                if sep_id is not None and seg.size and int(seg[0]) == int(sep_id):
                    seg = seg[1:]
                docs.append(seg)
                begin = int(e) + 1
            if begin != arr.size:
                raise ValueError(f"{rec['filename']}: {arr.size - begin} trailing tokens after the last eos")
        else:
            starts = np.flatnonzero(arr == bos)
            ends = np.append(starts[1:], arr.size)
            for st, en in zip(starts, ends):
                seg = arr[st + 1 : en]
                if seg.size and int(seg[-1]) == eos:
                    seg = seg[:-1]
                docs.append(seg)
        expected = rec.get("raw_docs")
        if expected is not None and len(docs) != int(expected):
            raise ValueError(f"{rec['filename']}: found {len(docs)} documents, manifest says {expected}")
        for seg in docs:
            total += 1
            if unique:
                digest = hashlib.blake2b(seg.tobytes(), digest_size=16).digest()
                if digest in seen:
                    continue
                seen.add(digest)
            pending.append(seg.astype(np.int64).tolist())
            if len(pending) >= decode_batch:
                yield from flush(pending)
                pending = []
    if pending:
        yield from flush(pending)
    if total == 0:
        raise ValueError(f"no train documents found in {shards_dir}: refusing to treat every held-out doc as clean")


def build_train_line_set(texts: Iterable[str], only: set[str] | None = None) -> set[str]:
    """Substantive lines of ``texts``; with ``only``, just those that also occur in ``only`` (bounded memory)."""
    lines: set[str] = set()
    for t in texts:
        found = substantive_lines(t)
        lines.update(found if only is None else (ln for ln in found if ln in only))
    return lines


def heldout_line_set(heldout_jsonl: Path) -> set[str]:
    lines: set[str] = set()
    with Path(heldout_jsonl).open("rb") as src:
        for line in src:
            if line.strip():
                lines.update(substantive_lines(str(json.loads(line).get("text", ""))))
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
        "train_unique_substantive_lines": len(train_lines),  # when built with ``only``: matching held-out lines only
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
    work = REPO_ROOT.parent.parent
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
    from orrery.data_pipeline import verify_manifest

    verify_manifest(args.shards_dir / "manifest.json", args.tokenizer_dir)
    tok = PreTrainedTokenizerFast.from_pretrained(str(args.tokenizer_dir))
    # Only held-out lines can ever match, so keep just those train lines (full-corpus line sets do not fit in memory).
    lines = build_train_line_set(iter_shard_docs(args.shards_dir, tok, unique=True), only=heldout_line_set(held))
    summary = split_heldout(held, lines, out_dir, threshold=args.threshold)
    print(json.dumps({k: v for k, v in summary.items() if k != "by_repo"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
