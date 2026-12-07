"""False-positive probe for the English decontamination tier (read-only on the training shards; CPU only).

Builds one ``DeconSuite`` per English eval set from the exported ``<root>/<set>/problems.jsonl`` files and runs a capped,
strided sample of a training ``<lang>.jsonl`` file through each, reporting per set and tier the number of documents that
hit and example hits.  Intended for a human to look at the examples: a hit is a candidate contamination, not a verdict.

    python -m v5.english_decon_probe --evalsets-root <root> --train-file <markdown.jsonl> --max-docs 60000 --out report.json
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Iterator, Optional

FACTORY = Path(__file__).resolve().parent.parent
if str(FACTORY) not in sys.path:
    sys.path.insert(0, str(FACTORY))

from import_external import decon  # noqa: E402
from import_external.decon import ENGLISH_EVAL_SETS, DeconSuite  # noqa: E402


def build_suites(evalsets_root: Path, workdir: Path) -> dict[str, DeconSuite]:
    """One suite per English set (a registry of one entry each, coverage requirement replaced by an empty one)."""
    suites: dict[str, DeconSuite] = {}
    saved = decon.required_eval_keys
    decon.required_eval_keys = lambda: frozenset()  # type: ignore[assignment]
    try:
        for name in ENGLISH_EVAL_SETS:
            reg = workdir / f"{name}.registry.json"
            reg.write_text(json.dumps({"roots": {"evalsets": {"env": "ORRERY_PUBLIC_EVAL_ROOT"}}, "entries": [
                {"id": f"evalsets:{name}/problems.jsonl", "path": f"{name}/problems.jsonl", "root": "evalsets",
                 "kind": "jsonl", "lang": "english"}]}), encoding="utf-8")
            import os
            os.environ["ORRERY_PUBLIC_EVAL_ROOT"] = str(evalsets_root)
            suites[name] = DeconSuite.from_freeze(decon.freeze_evals(reg), reg, with_base=False, require_token_ast=False)
    finally:
        decon.required_eval_keys = saved  # type: ignore[assignment]
    return suites


class _Doc:
    lang = None
    path = ""
    repo = ""
    tags: tuple = ()
    upstream: dict = {}

    def __init__(self, text: str):
        self.text = text


def matched_span(suite: DeconSuite, ws: list[str]) -> Optional[tuple[str, str]]:
    """(tier, normalised matched words) for the first English-tier hit, mirroring ``DeconSuite._english_check``."""
    if suite.english_exact and len(ws) >= decon.ENGLISH_MIN_WORDS:
        for i in range(len(ws) - decon.ENGLISH_MIN_WORDS + 1):
            for c in suite.english_exact.get(tuple(ws[i:i + decon.ENGLISH_MIN_WORDS]), ()):
                if tuple(ws[i:i + len(c)]) == c:
                    return "english_exact", " ".join(c)
    if suite.english_ngrams8 and len(ws) >= decon.ENGLISH_NGRAM:
        for i in range(len(ws) - decon.ENGLISH_NGRAM + 1):
            win = ws[i:i + decon.ENGLISH_NGRAM]
            if decon._english_hash(win) in suite.english_ngrams8:
                return "english_8gram", " ".join(win)
    return None


def iter_sample(path: Path, max_docs: int, stride: int, max_bytes: int) -> Iterator[tuple[int, dict[str, Any]]]:
    seen = 0
    read = 0
    taken = 0
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            read += len(line)
            if read > max_bytes:
                return
            seen += 1
            if seen % stride:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if isinstance(rec, dict) and isinstance(rec.get("text"), str):
                taken += 1
                yield seen, rec
                if taken >= max_docs:
                    return


def probe(evalsets_root: Path, train_file: Path, max_docs: int, stride: int, max_bytes: int, examples: int = 10) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        suites = build_suites(evalsets_root, Path(td))
    stats = {n: {"english_exact": 0, "english_8gram": 0, "13gram": 0, "docs_any": 0} for n in suites}
    ex: list[dict[str, Any]] = []
    top: collections.Counter = collections.Counter()   # (tier, matched words) -> documents, to spot generic phrases
    docs = 0
    words = 0
    union = 0
    for lineno, rec in iter_sample(train_file, max_docs, stride, max_bytes):
        docs += 1
        text = rec["text"]
        words += len(text.split())
        hit_any = False
        ws = decon.english_words(text)
        grams = decon.ngram_hashes(text)
        for name, suite in suites.items():
            tier = None
            m = matched_span(suite, ws)
            if m:
                tier = m[0]
            elif suite.ngrams13 and not suite.ngrams13.isdisjoint(grams):
                tier = "13gram"
            if tier:
                hit_any = True
                stats[name][tier] += 1
                stats[name]["docs_any"] += 1
                if m:
                    top[(name, m[0], m[1][:120])] += 1
                if len(ex) < examples and tier != "13gram":
                    ex.append({"set": name, "tier": tier, "line": lineno, "repo": rec.get("repo"), "path": rec.get("path"),
                               "matched": m[1][:200] if m else ""})
        union += hit_any
    return {"train_file": train_file.name, "docs_sampled": docs, "words_sampled": words, "stride": stride,
            "docs_with_any_hit": union, "fp_rate_any": (union / docs) if docs else None, "per_set": stats, "examples": ex,
            "top_matches": [{"set": k[0], "tier": k[1], "matched": k[2], "docs": n} for k, n in top.most_common(40)],
            "thresholds": {"ngram": decon.ENGLISH_NGRAM, "min_words": decon.ENGLISH_MIN_WORDS,
                           "min_content_exact": decon.ENGLISH_MIN_CONTENT_EXACT,
                           "min_content_ngram": decon.ENGLISH_MIN_CONTENT_NGRAM}}


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--evalsets-root", type=Path, required=True)
    ap.add_argument("--train-file", type=Path, required=True)
    ap.add_argument("--max-docs", type=int, default=60000)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--max-bytes", type=int, default=1 << 30)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    rep = probe(a.evalsets_root, a.train_file, a.max_docs, a.stride, a.max_bytes)
    a.out.write_text(json.dumps(rep, indent=2, ensure_ascii=True), encoding="utf-8")
    print(json.dumps({k: v for k, v in rep.items() if k != "examples"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
