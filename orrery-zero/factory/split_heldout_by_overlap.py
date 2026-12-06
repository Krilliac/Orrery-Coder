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

from orrery.artifact_paths import portable_path, resolve_work_root
from build_pretrain_corpus import line_overlap_fraction, substantive_lines  # noqa: E402

DEFAULT_THRESHOLD = 0.20
STRICT_THRESHOLD = 0.80


def eval_subset_name(strict_threshold: float) -> str:
    """Filename of the strict-overlap-excluded subset; it names the threshold actually used (``0.8`` -> ``..._ge0.8``)."""
    return f"heldout_eval_excl_ge{float(strict_threshold):g}.jsonl"


EVAL_SUBSET_NAME = eval_subset_name(STRICT_THRESHOLD)  # name for the default threshold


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


def build_train_line_set(texts: Iterable[str], only: set[str] | None = None, stats: dict[str, Any] | None = None) -> set[str]:
    """Substantive lines of ``texts``; with ``only``, just those that also occur in ``only`` (bounded memory).

    ``stats``, when given, is filled with the real scan totals (the returned set is only the held-out-matching
    subset when ``only`` is used): ``docs`` scanned, ``substantive_line_occurrences`` (non-distinct count over all
    scanned docs) and ``scoped_to_heldout_lines``.
    """
    lines: set[str] = set()
    if stats is not None:
        stats.update(docs=0, substantive_line_occurrences=0, scoped_to_heldout_lines=only is not None)
    for t in texts:
        found = substantive_lines(t)
        if stats is not None:
            stats["docs"] += 1
            stats["substantive_line_occurrences"] += len(found)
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
    strict_threshold: float = STRICT_THRESHOLD,
    train_scan: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write heldout_clean.jsonl / heldout_overlap.jsonl / the strict eval subset / heldout_overlap_summary.json.

    ``train_lines`` may be only the train lines that also occur in the held-out set (see ``build_train_line_set``);
    the summary reports its size as ``train_line_set_size`` (not a corpus total) and, when ``train_scan`` (the
    ``stats`` filled by ``build_train_line_set``) is given, the real scan totals under ``train_scan``.
    The strict subset file is named after ``strict_threshold`` (``eval_subset_name``). Returns the summary.
    """
    eval_name = eval_subset_name(strict_threshold)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {"clean": {"docs": 0, "tokens": 0, "chars": 0}, "overlap": {"docs": 0, "tokens": 0, "chars": 0}}
    strict = {"excluded": {"docs": 0, "chars": 0}, "kept": {"docs": 0, "chars": 0}}
    tokens_known = True
    fractions: list[float] = []
    by_repo: dict[str, dict[str, int]] = {}
    digest = hashlib.sha256()
    with Path(heldout_jsonl).open("rb") as src, (out_dir / "heldout_clean.jsonl").open(
        "w", encoding="utf-8", newline="\n"
    ) as clean_fh, (out_dir / "heldout_overlap.jsonl").open("w", encoding="utf-8", newline="\n") as overlap_fh, (
        out_dir / eval_name
    ).open("w", encoding="utf-8", newline="\n") as eval_fh:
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
            if isinstance(row.get("num_tokens"), int):
                c["tokens"] += row["num_tokens"]
            else:
                tokens_known = False
            nchars = len(str(row.get("text", "")))
            c["chars"] += nchars
            if frac >= strict_threshold:
                strict["excluded"]["docs"] += 1
                strict["excluded"]["chars"] += nchars
            else:
                strict["kept"]["docs"] += 1
                strict["kept"]["chars"] += nchars
                eval_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fractions.append(frac)
            repo = str(row.get("repo") or row.get("source") or "unknown")
            by_repo.setdefault(repo, {"clean": 0, "overlap": 0})[kind] += 1
    if not tokens_known:  # held-out rows without num_tokens: report tokens as unmeasured, never as 0
        for c in counts.values():
            c["tokens"] = None
    chars_total = counts["overlap"]["chars"] + counts["clean"]["chars"]
    summary = {
        "heldout_jsonl": portable_path(heldout_jsonl, out_dir),
        "heldout_sha256": digest.hexdigest(),
        "threshold": threshold,
        "min_line_chars": 8,
        "train_line_set_size": len(train_lines),  # distinct lines in the set used; with ``only`` just held-out-matching ones
        "train_line_set_scope": (
            "unspecified" if train_scan is None
            else "heldout-matching-lines-only" if train_scan.get("scoped_to_heldout_lines") else "all-train-lines"
        ),
        "train_scan": train_scan,
        "docs_total": len(fractions),
        "clean": counts["clean"],
        "overlap": counts["overlap"],
        "overlap_token_fraction": round(
            counts["overlap"]["tokens"] / max(1, counts["overlap"]["tokens"] + counts["clean"]["tokens"]), 6
        ) if tokens_known else None,
        "overlap_char_fraction": round(counts["overlap"]["chars"] / max(1, chars_total), 6),
        "strict_threshold": strict_threshold,
        "strict": strict,
        "note": (
            f"heldout_clean.jsonl / heldout_overlap.jsonl use a {threshold:.0%} verbatim-line threshold that boilerplate "
            f"(imports, licences, config lines) easily crosses: it is NOT a contamination signal. {eval_name} drops "
            f"only docs with >= {strict_threshold:.0%} of their lines in train."
        ),
        "mean_overlap_fraction": round(sum(fractions) / max(1, len(fractions)), 6),
        "by_repo": dict(sorted(by_repo.items())),
        "outputs": {
            "clean": "heldout_clean.jsonl",
            "overlap": "heldout_overlap.jsonl",
            "eval_subset_excluding_strict_overlap": eval_name,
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
    ap.add_argument("--strict-threshold", type=float, default=STRICT_THRESHOLD)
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
    scan: dict[str, Any] = {}
    lines = build_train_line_set(iter_shard_docs(args.shards_dir, tok, unique=True), only=heldout_line_set(held), stats=scan)
    summary = split_heldout(held, lines, out_dir, threshold=args.threshold, strict_threshold=args.strict_threshold,
                            train_scan=scan)
    print(json.dumps({k: v for k, v in summary.items() if k != "by_repo"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
