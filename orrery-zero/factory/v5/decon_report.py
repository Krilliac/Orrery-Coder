"""Retro eval-decontamination report: which scored eval items share a 13-gram with the training text.

Normalisation and n are those of ``import_external/decon.py`` (``ngram_hashes``): word tokens ``\\w+`` (Unicode),
case-folded, n = 13, grams joined with one space and hashed with blake2b (8 bytes). Every reported hit is verified
against that exact definition. A vectorised 64-bit rolling hash over word ids is only a prefilter, so the train side
stays fast: words outside the eval vocabulary get id 0 and can never be part of a match.

Eval side: every eval item (one JSON record / list element) contributes the 13-grams of every string field, tagged
``prompt`` / ``solution`` / ``tests`` / ``other`` by field name; grams never span two fields. Train side: JSONL files
(``{"text": ...}``) are streamed line by line in batches of about ``BATCH_WORDS`` words, so memory is constant and does
not depend on the file size. Read-only on all inputs.

Per eval set: items with any hit, items with at least half their grams hit ("strong"), items with a hit gram that
occurs in at most ``rare_docfreq`` train docs and is not a number table ("rare": boilerplate hits are common, and
runs of digits such as test-vector lists match unrelated data files),
hit counts, up to 5 examples, and the share of train docs / bytes / tokens that the hit docs represent.

Ownership: ``EvalIndex`` is immutable after ``build_index`` and shared read-only; each worker process owns its
``FileScan`` accumulators and returns plain dicts. No threads.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from itertools import repeat
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional, Sequence

import numpy as np

N = 13
BATCH_WORDS = 1_500_000
NUMERIC_WORDS = 10  # a gram with this many all-digit words (of 13) is a number table, not shared prose or code
TAG_PROMPT, TAG_SOLUTION, TAG_TESTS, TAG_OTHER = 1, 2, 4, 8
TAG_NAMES = {TAG_PROMPT: "prompt", TAG_SOLUTION: "solution", TAG_TESTS: "tests", TAG_OTHER: "other"}
_WORDS = re.compile(r"\w+", re.UNICODE)  # identical to decon._WORDS (a test asserts the equivalence)
_MULT = np.uint64(0x9E3779B97F4A7C15)
_ID_KEYS = ("task_id", "id", "name", "question_id", "problem_id", "title", "slug", "prompt_id", "case_id")
_LIST_KEYS = ("items", "tasks", "problems", "suite", "prompts", "examples", "rows", "data", "cases", "questions")
_TEST_RE = re.compile(r"test|assert|check|hidden|public|verify", re.I)
_SOL_RE = re.compile(r"solution|canonical|gold|completion|reference|answer|steps|code|expected|oracle|fix|command|cmd|bash", re.I)
_PROMPT_RE = re.compile(r"prompt|text|question|instruction|context|description|title|query|files|task|input|message|content", re.I)


# --------------------------------------------------------------------------- normalisation

def words_of(text: str) -> list[str]:
    """Case-folded ``\\w+`` words, the same sequence ``decon.ngram_hashes`` builds. ASCII text takes the cheap path
    (``lower`` equals ``casefold`` there); anything else is case-folded per word exactly as decon does."""
    if text.isascii():
        return _WORDS.findall(text.lower())
    return [w.casefold() for w in _WORDS.findall(text)]


def gram_hash(ws: Sequence[str]) -> int:
    """blake2b-8 of the space-joined gram: the value ``decon.ngram_hashes`` stores."""
    return int.from_bytes(hashlib.blake2b(" ".join(ws).encode("utf-8", "surrogatepass"), digest_size=8).digest(), "big")


def window_hashes(ids: np.ndarray) -> np.ndarray:
    """Rolling polynomial hash of every N-window of ``ids`` (uint64, wraps). Length ``max(0, len(ids) - N + 1)``."""
    n = len(ids) - N + 1
    if n <= 0:
        return np.zeros(0, dtype=np.uint64)
    a = ids.astype(np.uint64, copy=False)
    h = a[0:n].copy()
    for k in range(1, N):
        h *= _MULT
        h += a[k:k + n]
    return h


def classify_key(key: str) -> int:
    if _TEST_RE.search(key):
        return TAG_TESTS
    if _SOL_RE.search(key):
        return TAG_SOLUTION
    if _PROMPT_RE.search(key):
        return TAG_PROMPT
    return TAG_OTHER


# --------------------------------------------------------------------------- eval side

@dataclass(frozen=True)
class EvalItem:
    set_name: str
    source: str
    item_id: str
    n_grams: int


@dataclass
class EvalIndex:
    items: list[EvalItem]
    vocab: dict[str, int]
    poly_sorted: np.ndarray
    gram_map: dict[int, tuple[tuple[int, int], ...]]  # blake gram hash -> ((item index, tag bit), ...)

    def sets_of_items(self) -> dict[str, list[int]]:
        out: dict[str, list[int]] = {}
        for i, it in enumerate(self.items):
            out.setdefault(it.set_name, []).append(i)
        return out


def _walk(v: Any, key: str = "") -> Iterator[tuple[str, str]]:
    """(field name, string) for every string in a JSON value; the field name is the nearest dict key."""
    if isinstance(v, str):
        yield key, v
    elif isinstance(v, dict):
        for k, x in v.items():
            yield from _walk(x, str(k))
    elif isinstance(v, list):
        for x in v:
            yield from _walk(x, key)


def _pick_id(rec: Any, fallback: str) -> str:
    if isinstance(rec, dict):
        for k in _ID_KEYS:
            v = rec.get(k)
            if isinstance(v, (str, int)) and str(v).strip():
                return str(v)
    return fallback


def iter_eval_records(path: Path) -> Iterator[tuple[str, Any]]:
    """(item id, record) pairs from a .jsonl file, a JSON list, a JSON dict holding a list of records, or one object."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    stripped = text.lstrip()
    if Path(path).suffix == ".jsonl" or (stripped[:1] == "{" and "\n{" in stripped):
        for no, line in enumerate(text.splitlines(), 1):
            line = line.strip()
            if line:
                rec = json.loads(line)
                yield _pick_id(rec, f"line{no}"), rec
        return
    val = json.loads(text)
    recs: Optional[list[Any]] = None
    if isinstance(val, list):
        recs = val
    elif isinstance(val, dict):
        for k in _LIST_KEYS:
            if isinstance(val.get(k), list) and val[k] and all(isinstance(x, (dict, str)) for x in val[k]):
                recs = val[k]
                break
    if recs is None:
        yield _pick_id(val, "root"), val
    else:
        for i, rec in enumerate(recs):
            yield _pick_id(rec, f"idx{i}"), rec


def build_index(groups: Iterable[tuple[str, str, Iterable[tuple[str, Any]]]]) -> EvalIndex:
    """``groups``: (set name, source label, (item id, record) iterable). Items with fewer than N words have no grams."""
    raw: list[tuple[int, list[tuple[int, list[str]]]]] = []
    items: list[EvalItem] = []
    vocab: dict[str, int] = {}
    for set_name, source, recs in groups:
        for item_id, rec in recs:
            fields = []
            for key, s in _walk(rec):
                ws = words_of(s)
                if len(ws) >= N:
                    fields.append((classify_key(key), ws))
            items.append(EvalItem(set_name, source, item_id, 0))
            raw.append((len(items) - 1, fields))
            for _, ws in fields:
                for w in ws:
                    if w not in vocab:
                        vocab[w] = len(vocab) + 1
    gram_map: dict[int, list[tuple[int, int]]] = {}
    poly: list[np.ndarray] = []
    per_item: dict[int, set[int]] = {}
    for idx, fields in raw:
        for tag, ws in fields:
            ids = np.fromiter(map(vocab.__getitem__, ws), dtype=np.uint32, count=len(ws))
            poly.append(window_hashes(ids))
            for i in range(len(ws) - N + 1):
                g = gram_hash(ws[i:i + N])
                per_item.setdefault(idx, set()).add(g)
                lst = gram_map.setdefault(g, [])
                if (idx, tag) not in lst:
                    lst.append((idx, tag))
    items = [EvalItem(it.set_name, it.source, it.item_id, len(per_item.get(i, ()))) for i, it in enumerate(items)]
    allp = np.unique(np.concatenate(poly)) if poly else np.zeros(0, dtype=np.uint64)
    return EvalIndex(items, vocab, allp, {g: tuple(v) for g, v in gram_map.items()})


# --------------------------------------------------------------------------- train side

class FileScan:
    """Accumulates hit statistics for one stream of documents. Batches documents to ~BATCH_WORDS words, then runs the
    vectorised prefilter once per batch. ``token_counter(text) -> int`` is optional."""

    def __init__(self, index: EvalIndex, token_counter: Optional[Callable[[str], int]] = None,
                 token_sample_every: int = 0) -> None:
        self.ix = index
        self.token_counter = token_counter
        self.token_sample_every = token_sample_every
        self.docs = 0
        self.bytes = 0
        self.sampled_bytes = 0
        self.sampled_tokens = 0
        self.gram_docfreq: Counter[int] = Counter()
        self.item_grams: dict[int, set[int]] = {}
        self.item_tags: dict[int, int] = {}
        self.item_windows: Counter[int] = Counter()
        self.gram_examples: dict[int, list[str]] = {}
        self.numeric_grams: set[int] = set()
        self.set_docs: Counter[str] = Counter()
        self.set_bytes: Counter[str] = Counter()
        self.set_tokens: Counter[str] = Counter()
        self.union_docs = 0
        self.union_bytes = 0
        self.union_tokens = 0
        self._batch: list[tuple[str, str, int]] = []   # (locator, text, byte length)
        self._arrays: list[np.ndarray] = []
        self._nwords = 0
        self._get = index.vocab.get

    def feed(self, locator: str, text: str) -> None:
        nbytes = len(text) if text.isascii() else len(text.encode("utf-8", "surrogatepass"))
        self.docs += 1
        self.bytes += nbytes
        if self.token_counter is not None and self.token_sample_every and self.docs % self.token_sample_every == 0:
            self.sampled_bytes += nbytes
            self.sampled_tokens += self.token_counter(text)
        ws = words_of(text)
        arr = np.fromiter(map(self._get, ws, repeat(0)), dtype=np.uint32, count=len(ws))
        self._batch.append((locator, text, nbytes))
        self._arrays.append(arr)
        self._nwords += len(ws) + 1
        if self._nwords >= BATCH_WORDS:
            self.flush()

    def flush(self) -> None:
        if not self._batch:
            return
        arrays = self._arrays
        starts = np.zeros(len(arrays) + 1, dtype=np.int64)
        np.cumsum([len(a) + 1 for a in arrays], out=starts[1:])
        ids = np.zeros(int(starts[-1]), dtype=np.uint32)
        for a, s in zip(arrays, starts):
            ids[s:s + len(a)] = a
        n = len(ids) - N + 1
        ps = self.ix.poly_sorted
        if n > 0 and len(ps):
            h = window_hashes(ids)
            bad = np.concatenate(([0], np.cumsum(ids == 0, dtype=np.int64)))
            ok = (bad[N:N + n] - bad[:n]) == 0
            pos = np.nonzero(ok)[0]
            hv = h[pos]
            j = np.searchsorted(ps, hv)
            j[j >= len(ps)] = len(ps) - 1
            cand = pos[ps[j] == hv]
            if len(cand):
                self._verify(cand, starts)
        self._batch.clear()
        self._arrays = []
        self._nwords = 0

    def _verify(self, cand: np.ndarray, starts: np.ndarray) -> None:
        docs_of = np.searchsorted(starts, cand, side="right") - 1
        by_doc: dict[int, list[int]] = {}
        for p, d in zip(cand.tolist(), docs_of.tolist()):
            by_doc.setdefault(d, []).append(p - int(starts[d]))
        for d, offs in by_doc.items():
            locator, text, nbytes = self._batch[d]
            ws = words_of(text)
            hit_grams: dict[int, int] = {}
            for o in offs:
                g = gram_hash(ws[o:o + N])
                if g in self.ix.gram_map:
                    hit_grams[g] = hit_grams.get(g, 0) + 1
                    if sum(w.isdigit() for w in ws[o:o + N]) >= NUMERIC_WORDS:
                        self.numeric_grams.add(g)
            if not hit_grams:
                continue
            sets_hit: set[str] = set()
            for g, c in hit_grams.items():
                self.gram_docfreq[g] += 1
                for item_idx, tag in self.ix.gram_map[g]:
                    sets_hit.add(self.ix.items[item_idx].set_name)
                    self.item_grams.setdefault(item_idx, set()).add(g)
                    self.item_tags[item_idx] = self.item_tags.get(item_idx, 0) | tag
                    self.item_windows[item_idx] += c
            for g in hit_grams:
                ex = self.gram_examples.setdefault(g, [])
                if len(ex) < 2:
                    ex.append(locator)
            toks = self.token_counter(text) if self.token_counter is not None else 0
            for s in sets_hit:
                self.set_docs[s] += 1
                self.set_bytes[s] += nbytes
                self.set_tokens[s] += toks
            self.union_docs += 1
            self.union_bytes += nbytes
            self.union_tokens += toks

    def result(self) -> dict[str, Any]:
        self.flush()
        return {"docs": self.docs, "bytes": self.bytes, "sampled_bytes": self.sampled_bytes,
                "sampled_tokens": self.sampled_tokens, "gram_docfreq": dict(self.gram_docfreq),
                "item_grams": {k: sorted(v) for k, v in self.item_grams.items()},
                "item_tags": dict(self.item_tags), "item_windows": dict(self.item_windows), "gram_examples": self.gram_examples, "numeric_grams": sorted(self.numeric_grams),
                "set_docs": dict(self.set_docs), "set_bytes": dict(self.set_bytes), "set_tokens": dict(self.set_tokens),
                "union_docs": self.union_docs, "union_bytes": self.union_bytes, "union_tokens": self.union_tokens}


def iter_train_docs(path: Path, sample_every: int = 1, limit: int = 0) -> Iterator[tuple[str, str]]:
    """(locator, text) per JSONL line, one line in memory at a time. ``sample_every`` k keeps line numbers divisible by k;
    ``limit`` > 0 stops after that many lines."""
    name = Path(path).stem
    with open(path, "r", encoding="utf-8", errors="replace", newline="") as fh:
        for no, line in enumerate(fh, 1):
            if limit and no > limit:
                return
            if sample_every > 1 and no % sample_every:
                continue
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            text = rec.get("text") if isinstance(rec, dict) else None
            if not isinstance(text, str) or not text:
                continue
            yield f"{name}:L{no}|{rec.get('repo') or ''}|{rec.get('path') or ''}", text


# --------------------------------------------------------------------------- multiprocessing driver

_W: dict[str, Any] = {}


def _init_worker(index: EvalIndex, opts: dict[str, Any]) -> None:
    _W["index"] = index
    _W["opts"] = opts
    tj = opts.get("tokenizer_json")
    if tj:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(tj)
        _W["count"] = lambda text: len(tok.encode(text, add_special_tokens=False).ids)
    else:
        _W["count"] = None


def _log(path: Optional[str], msg: str) -> None:
    if path:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(f"{time.strftime('%H:%M:%S')} {msg}\n")


def scan_file(path_str: str) -> tuple[str, dict[str, Any], float]:
    opts = _W["opts"]
    path = Path(path_str)
    t0 = time.time()
    scan = FileScan(_W["index"], token_counter=_W["count"], token_sample_every=opts["token_sample_every"])
    _log(opts.get("progress_log"), f"start {path.name}")
    for no, (loc, text) in enumerate(iter_train_docs(path, opts["sample_every"], opts["limit_docs"]), 1):
        scan.feed(loc, text)
        if no % 200_000 == 0:
            _log(opts.get("progress_log"), f"{path.name}: {no} docs, {scan.union_docs} contaminated, {time.time() - t0:.0f}s")
    res = scan.result()
    _log(opts.get("progress_log"), f"done {path.name}: {res['docs']} docs, {res['union_docs']} contaminated, {time.time() - t0:.0f}s")
    return path.stem, res, time.time() - t0


def merge_results(parts: Sequence[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {k: 0 for k in ("docs", "bytes", "sampled_bytes", "sampled_tokens", "union_docs", "union_bytes", "union_tokens")}
    for k in ("gram_docfreq", "item_windows", "set_docs", "set_bytes", "set_tokens"):
        out[k] = Counter()
    out["item_grams"], out["item_tags"], out["gram_examples"] = {}, {}, {}
    out["numeric_grams"] = set()
    for p in parts:
        for k in ("docs", "bytes", "sampled_bytes", "sampled_tokens", "union_docs", "union_bytes", "union_tokens"):
            out[k] += p[k]
        for k in ("gram_docfreq", "item_windows", "set_docs", "set_bytes", "set_tokens"):
            out[k].update(p[k])
        out["numeric_grams"].update(p["numeric_grams"])
        for i, gs in p["item_grams"].items():
            out["item_grams"].setdefault(i, set()).update(gs)
        for i, t in p["item_tags"].items():
            out["item_tags"][i] = out["item_tags"].get(i, 0) | t
        for g, ex in p["gram_examples"].items():
            lst = out["gram_examples"].setdefault(g, [])
            lst.extend(ex[: max(0, 2 - len(lst))])
    return out


def summarise(index: EvalIndex, merged: dict[str, Any], rare_docfreq: int, sample_every: int,
              token_total: Optional[int], parts: Optional[dict[str, dict[str, Any]]] = None,
              repeat_by_file: Optional[dict[str, float]] = None) -> dict[str, Any]:
    """``token_total``: tokens of the packed shards (they repeat small languages, so it is not the unique-text token
    count). Fractions use the unique-text estimate (hit tokens are counted once per doc); ``parts`` + ``repeat_by_file``
    (per-language shard repeat factor) add the shard-exposure view: hit tokens weighted by how often the shards repeat
    that language's docs, over ``token_total``."""
    est_tokens = None
    if merged["sampled_bytes"]:
        est_tokens = int(merged["bytes"] * merged["sampled_tokens"] / merged["sampled_bytes"])
    denom = est_tokens or token_total
    exposure: dict[str, float] = {}
    if parts and repeat_by_file and token_total and sample_every <= 1:
        for stem, part in parts.items():
            w = repeat_by_file.get(stem, 1.0)
            exposure["__union__"] = exposure.get("__union__", 0.0) + w * part["union_tokens"]
            for sname, tk in part["set_tokens"].items():
                exposure[sname] = exposure.get(sname, 0.0) + w * tk
    sets: dict[str, Any] = {}
    for name, idxs in index.sets_of_items().items():
        indexable = [i for i in idxs if index.items[i].n_grams > 0]
        hit = [i for i in indexable if merged["item_grams"].get(i)]
        strong = [i for i in hit if len(merged["item_grams"][i]) * 2 >= index.items[i].n_grams]
        def _is_rare(g: int) -> bool:
            return merged["gram_docfreq"].get(g, 0) <= rare_docfreq and g not in merged["numeric_grams"]

        rare = [i for i in hit if any(_is_rare(g) for g in merged["item_grams"][i])]
        by_tag: Counter[str] = Counter()
        for i in hit:
            for bit, tn in TAG_NAMES.items():
                if merged["item_tags"].get(i, 0) & bit:
                    by_tag[tn] += 1
        def _rare_count(i: int) -> int:
            return sum(1 for g in merged["item_grams"][i] if _is_rare(g))

        ranked = sorted(hit, key=lambda i: (-_rare_count(i), -len(merged["item_grams"][i]), i))[:5]
        ex = []
        for i in ranked:
            rg = min(merged["item_grams"][i], key=lambda g: (g in merged["numeric_grams"], merged["gram_docfreq"].get(g, 0), g))
            ex.append({"eval_item": f"{index.items[i].source}::{index.items[i].item_id}", "hit_grams": len(merged["item_grams"][i]),
                       "rare_grams": _rare_count(i), "item_grams": index.items[i].n_grams,
                       "rarest_gram_train_docs": merged["gram_docfreq"].get(rg, 0),
                       "train_doc": (merged["gram_examples"].get(rg) or [""])[0]})
        sd, sb, st = merged["set_docs"].get(name, 0), merged["set_bytes"].get(name, 0), merged["set_tokens"].get(name, 0)
        sets[name] = {
            "items": len(idxs), "indexable_items": len(indexable), "items_any_hit": len(hit),
            "items_strong_hit": len(strong), "items_rare_hit": len(rare),
            "rate_any": (len(hit) / len(indexable)) if indexable else None,
            "rate_strong": (len(strong) / len(indexable)) if indexable else None,
            "rate_rare": (len(rare) / len(indexable)) if indexable else None,
            "hit_windows": int(sum(merged["item_windows"].get(i, 0) for i in hit)),
            "hit_distinct_grams": len({g for i in hit for g in merged["item_grams"][i]}),
            "items_hit_by_field": dict(by_tag), "examples": ex,
            "train_docs_hit": sd, "train_docs_hit_frac": sd / merged["docs"] if merged["docs"] else None,
            "train_bytes_hit_frac": sb / merged["bytes"] if merged["bytes"] else None,
            "train_tokens_hit": st, "train_tokens_hit_frac": (st / denom) if denom else None,
            "shard_exposure_tokens_hit": exposure.get(name) if exposure else None,
            "shard_exposure_frac": (exposure.get(name, 0.0) / token_total) if exposure else None,
        }
    return {"sets": sets,
            "union": {"docs_hit": merged["union_docs"],
                      "docs_hit_frac": merged["union_docs"] / merged["docs"] if merged["docs"] else None,
                      "bytes_hit_frac": merged["union_bytes"] / merged["bytes"] if merged["bytes"] else None,
                      "tokens_hit": merged["union_tokens"],
                      "tokens_hit_frac": (merged["union_tokens"] / denom) if denom else None,
                      "shard_exposure_tokens_hit": exposure.get("__union__") if exposure else None,
                      "shard_exposure_frac": (exposure.get("__union__", 0.0) / token_total) if exposure else None},
            "train": {"docs_scanned": merged["docs"], "bytes_scanned": merged["bytes"], "sample_every": sample_every,
                      "tokens_estimated": est_tokens, "tokens_manifest_total": token_total, "tokens_denominator": denom}}


# --------------------------------------------------------------------------- eval set discovery

# (set name, root, relative path). Roots: repo = worktree root, scratch = the coder scratch tree, work = the checkout that
# holds orrery-zero/eval_cache. Source: orrery/wasi_factory.default_required_eval_files() plus the multilang suites.
_EVAL_TABLE: tuple[tuple[str, str, str], ...] = (
    ("mbpp", "scratch", "data/raw/mbpp.jsonl"),
    ("mbpp", "scratch", "eval/mbpp/official-test.json"),
    ("mbpp", "scratch", "eval/mbpp/prompts50.jsonl"),
    ("mbpp", "scratch", "eval/foundation-03/mbpp/development/suite.json"),
    ("mbpp", "scratch", "eval/foundation-03/mbpp/final/suite.json"),
    ("mbpp", "work", "orrery-zero/eval_cache/mbpp_sanitized_test.jsonl"),
    ("humaneval", "scratch", "data/raw/humaneval.jsonl"),
    ("humaneval", "scratch", "eval/foundation-03/humaneval/final/suite.json"),
    ("bash_suite", "repo", "orrery-zero/eval/multilang/bash_suite.jsonl"),
    ("powershell_suite", "repo", "orrery-zero/eval/multilang/powershell_suite.jsonl"),
    ("multilang_checks_cpp_dotnet", "scratch", "eval/multilang-checks/prompts.jsonl"),
    ("multilang_checks_cpp_dotnet", "scratch", "eval/multilang-checks/gold-completions.jsonl"),
    ("foundation03_workspace", "scratch", "eval/foundation-03/workspace/suite.json"),
    ("foundation03_provider_unseen", "scratch", "eval/foundation-03/provider-unseen/suite.json"),
    ("foundation03_visible_debug", "scratch", "eval/foundation-03/visible-debug-03/protocol.json"),
    ("foundation03_audits", "scratch", "eval/foundation-03/prior-id-audit.jsonl"),
    ("foundation03_audits", "scratch", "eval/foundation-03/reference-exclusion-audit.jsonl"),
    ("round11_final", "repo", "orrery-round11/evaluation/final/coding.jsonl"),
    ("round11_final", "repo", "orrery-round11/evaluation/final/questions.jsonl"),
    ("round11_confirmation", "repo", "orrery-round11/evaluation/confirmation/final/coding.jsonl"),
    ("round11_confirmation", "repo", "orrery-round11/evaluation/confirmation/final/questions.jsonl"),
    ("round11_r08_cpu_baseline", "repo", "orrery-round11/evaluation/r08-cpu-baseline/coding.json"),
    ("round11_r08_cpu_baseline", "repo", "orrery-round11/evaluation/r08-cpu-baseline/questions.json"),
    ("round12_fresh", "repo", "orrery-round12/evaluation/r12-fresh/final/coding.jsonl"),
    ("round12_fresh", "repo", "orrery-round12/evaluation/r12-fresh/final/multiturn.jsonl"),
    ("round12_fresh", "repo", "orrery-round12/evaluation/r12-fresh/final/synthesis.jsonl"),
    ("round12_fresh", "repo", "orrery-round12/evaluation/r12-fresh/final/questions.jsonl"),
    ("coding_holdout", "repo", "orrery/coding_holdout.json"),
    ("dev_prompt_sets", "scratch", "eval/base-dev.jsonl"),
    ("dev_prompt_sets", "scratch", "eval/dev-prompts.jsonl"),
    ("dev_prompt_sets", "scratch", "eval/final-prompts.jsonl"),
    ("dev_prompt_sets", "scratch", "eval/sft-control-dev.jsonl"),
    ("dev_prompt_sets", "scratch", "eval/code-dev-experience/dev.jsonl"),
    ("dev_prompt_sets", "scratch", "eval/code-dev-incumbent/dev.jsonl"),
    ("dev_prompt_sets", "scratch", "eval/code-dev-repair-best/dev.jsonl"),
    ("dev_prompt_sets", "scratch", "eval/code-dev-repair-last/dev.jsonl"),
    ("dev_prompt_sets", "scratch", "eval/code-dev-sparse/dev.jsonl"),
    ("dev_prompt_sets", "scratch", "eval/development-dpo/dev.jsonl"),
    ("dev_prompt_sets", "scratch", "eval/development-sft/dev.jsonl"),
    ("continuation02", "scratch", "eval/continuation-02/development/prompts.jsonl"),
    ("continuation02", "scratch", "eval/continuation-02/exclusion-audit.jsonl"),
    ("continuation02", "scratch", "eval/continuation-02/final/prompts.jsonl"),
)
PUBLIC_SETS = ("humaneval", "humaneval_plus", "mbpp", "mbpp_plus", "multipl_e", "apps", "codecontests", "livecodebench",
               "ds1000", "cruxeval", "bfcl", "tau2", "mcp_universe", "nl2sh_alfa", "intercode", "nl2bash", "shio")
# English sets (E5b), scanned with the same 13-gram method; items under 13 words are not indexable here (the gate's English
# tier in import_external.decon covers them).
ENGLISH_SETS = ("hellaswag", "arc_easy", "arc_challenge", "piqa", "winogrande", "lambada", "boolq")


def _tool_bench_records(repo_root: Path) -> list[tuple[str, Any]]:
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from orrery import tool_bench
    return [(t.id, {"prompt": t.prompt, "files": dict(t.sandbox_files), "public_tests": list(t.public_tests),
                    "hidden_tests": list(t._hidden_tests), "edits": [list(e) for e in t._edits]})
            for t in tool_bench.tasks()]


def _tooluse_records(repo_root: Path, per_family: int) -> list[tuple[str, Any]]:
    for p in (repo_root, repo_root / "orrery-zero"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from tooluse import eval_tooluse as E
    return [(f"{t.family}-{t.seed}", {"prompt": t.prompt, "files": dict(t.files),
                                      "steps": {k: list(v) for k, v in t.steps.items()}})
            for t in E.heldout_tasks(per_family)]


def _verify_public_evalsets(found: Sequence[tuple[str, Path]], public_manifest: Optional[Path] = None) -> None:
    """Cross-check every ``evalsets/<name>/problems.jsonl`` file against the committed public manifest and the
    export root's ``manifest.json`` (same check ``decon.freeze_evals`` / ``verify_freeze`` run)."""
    if not found:
        return
    factory_dir = str(Path(__file__).resolve().parent.parent)
    if factory_dir not in sys.path:
        sys.path.insert(0, factory_dir)
    from import_external import decon
    items = [
        ({"id": f"{decon.PUBLIC_EVAL_ROOT}:{name}/problems.jsonl",
          "root": decon.PUBLIC_EVAL_ROOT,
          "path": f"{name}/problems.jsonl",
          "sha256": decon._sha256_file(p)}, p)
        for name, p in found
    ]
    decon._check_public_manifest(items, public_manifest)


def collect_eval_groups(repo_root: Path, scratch_root: Optional[Path], work_root: Optional[Path], evalsets_root: Optional[Path],
                        tooluse_per_family: int, extra: Sequence[tuple[str, Path]] = (),
                        public_manifest: Optional[Path] = None,
                        ) -> tuple[list[tuple[str, str, list[tuple[str, Any]]]], list[str]]:
    roots = {"repo": repo_root, "scratch": scratch_root, "work": work_root}
    groups: list[tuple[str, str, list[tuple[str, Any]]]] = []
    missing: list[str] = []
    for set_name, root, rel in _EVAL_TABLE:
        base = roots[root]
        p = base / rel if base is not None else None
        if p is None or not p.is_file():
            missing.append(f"{set_name}: {root}:{rel}")
            continue
        groups.append((set_name, f"{root}:{rel}", list(iter_eval_records(p))))
    found_public: list[tuple[str, Path]] = []
    for name in PUBLIC_SETS + ENGLISH_SETS:
        p = evalsets_root / name / "problems.jsonl" if evalsets_root is not None else None
        if p is not None and p.is_file():
            found_public.append((name, p))
        else:
            missing.append(f"public_{name}: evalsets:{name}/problems.jsonl (registered in eval_registry.json, no local export)")
    _verify_public_evalsets(found_public, public_manifest=public_manifest)
    for name, p in found_public:
        groups.append((f"public_{name}", f"evalsets:{name}", list(iter_eval_records(p))))
    for name, p in extra:
        groups.append((name, str(p), list(iter_eval_records(p))))
    for label, fn in (("tool_bench", lambda: _tool_bench_records(repo_root)),
                      ("tooluse_heldout", lambda: _tooluse_records(repo_root, tooluse_per_family))):
        try:
            groups.append((label, label, fn()))
        except Exception as exc:  # reported in the output, never silent
            missing.append(f"{label}: import/generation failed ({type(exc).__name__}: {exc})")
    return groups, missing


# --------------------------------------------------------------------------- report

def _pct(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{100 * x:.4f}%"


def to_markdown(report: dict[str, Any]) -> str:
    L: list[str] = []
    meta = report["meta"]
    mode = "FULL scan" if meta["sample_every"] <= 1 else f"uniform sample, every {meta['sample_every']}-th doc"
    L.append("# V4 eval-decontamination retro report")
    L.append("")
    L.append(f"Generated {meta['generated']}. Train data: `{meta['train_dir_name']}` ({meta['languages']} language files). "
             f"Mode: {mode}. Runtime {meta['runtime_s']:.0f}s on {meta['workers']} workers.")
    L.append("")
    L.append("Method: word-level 13-grams, `\\w+` case-folded, blake2b-8 of the joined gram (decon.ngram_hashes definition); "
             "eval text = every string field (prompt, solution, tests) of every item. 'any' = at least one 13-gram shared "
             "with a train doc; 'strong' = at least half of the item's 13-grams shared; 'rare' = a shared gram that occurs in "
             f"at most {meta['rare_docfreq']} train docs and is not a number table (>= {NUMERIC_WORDS} of 13 words all digits). Rates are over indexable items (>= 13 words).")
    t = report["train"]
    L.append("")
    L.append(f"Scanned {t['docs_scanned']:,} docs, {t['bytes_scanned']:,} bytes. Unique-text token denominator {t['tokens_denominator']} "
             f"(estimated from a tokenised 1-in-N doc sample; packed-shard manifest total {t['tokens_manifest_total']} includes repeats of small languages).")
    L.append("")
    L.append("| eval set | indexable/items | any hit | rate | strong | rare | train docs hit | % docs | % bytes | % tokens (unique text) | % of shard tokens (exposure-weighted) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for name, s in sorted(report["sets"].items()):
        rate = "n/a" if s["rate_any"] is None else f"{100 * s['rate_any']:.1f}%"
        L.append(f"| {name} | {s['indexable_items']}/{s['items']} | {s['items_any_hit']} | {rate} | {s['items_strong_hit']} | "
                 f"{s['items_rare_hit']} | {s['train_docs_hit']} | {_pct(s['train_docs_hit_frac'])} | "
                 f"{_pct(s['train_bytes_hit_frac'])} | {_pct(s['train_tokens_hit_frac'])} | {_pct(s['shard_exposure_frac'])} |")
    u = report["union"]
    L.append("")
    L.append(f"All sets together: {u['docs_hit']} train docs hit ({_pct(u['docs_hit_frac'])} of docs, "
             f"{_pct(u['bytes_hit_frac'])} of bytes, {_pct(u['tokens_hit_frac'])} of unique-text tokens; "
             f"{_pct(u['shard_exposure_frac'])} of the packed-shard tokens once per-language repeat is applied).")
    L.append("")
    L.append("## Examples (up to 5 per set; eval item -> train doc locator `file:Lline|repo|path`)")
    for name, s in sorted(report["sets"].items()):
        if not s["examples"]:
            continue
        L.append("")
        L.append(f"### {name}  (hit windows {s['hit_windows']}, distinct grams {s['hit_distinct_grams']}, "
                 f"items hit by field {s['items_hit_by_field']})")
        for e in s["examples"]:
            L.append(f"- `{e['eval_item']}` ({e['hit_grams']}/{e['item_grams']} grams, {e['rare_grams']} rare; rarest gram in {e['rarest_gram_train_docs']} docs) -> `{e['train_doc']}` (doc of the rarest hit gram)")
    L.append("")
    L.append("## Eval sets not found / not loaded")
    L.extend([f"- {m}" for m in report["missing_eval_sets"]] or ["- none"])
    L.append("")
    L.append("## Per language file")
    L.append("| file | docs | contaminated docs | seconds |")
    L.append("|---|---|---|---|")
    for lang, d in sorted(report["per_file"].items()):
        L.append(f"| {lang} | {d['docs']:,} | {d['contaminated_docs']:,} | {d['seconds']:.0f} |")
    return "\n".join(L) + "\n"


def run(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.time()
    repo_root = Path(args.repo_root).resolve()
    groups, missing = collect_eval_groups(
        repo_root, Path(args.scratch_root) if args.scratch_root else None, Path(args.work_root) if args.work_root else None,
        Path(args.evalsets_root) if args.evalsets_root else None, args.tooluse_per_family,
        [(a.split("=", 1)[0], Path(a.split("=", 1)[1])) for a in args.extra_eval],
        public_manifest=Path(args.public_manifest) if getattr(args, "public_manifest", None) else None)
    index = build_index(groups)
    train_dir = Path(args.train_dir)
    files = sorted(train_dir.glob("*.jsonl"))
    if args.languages:
        want = set(args.languages)
        files = [f for f in files if f.stem in want]
    if not files:
        raise SystemExit(f"no .jsonl files to scan in {train_dir}")
    files.sort(key=lambda f: -f.stat().st_size)  # largest first: shortest makespan
    token_total = None
    repeat_by_file: dict[str, float] = {}
    if args.shard_manifest:
        man = json.loads(Path(args.shard_manifest).read_text(encoding="utf-8"))
        token_total = int(man["token_counts"]["train"])
        for lang, pl in (man.get("mix", {}).get("per_language") or {}).items():
            if pl.get("tokens_available"):
                repeat_by_file[lang] = float(pl["actual_train_tokens"]) / float(pl["tokens_available"])
    opts = {"sample_every": args.sample_every, "limit_docs": args.limit_docs, "progress_log": args.progress_log,
            "tokenizer_json": args.tokenizer_json, "token_sample_every": args.token_sample_every if args.tokenizer_json else 0}
    _log(args.progress_log, f"index: {len(index.items)} items, {len(index.gram_map)} grams, vocab {len(index.vocab)}; {len(files)} files")
    parts: dict[str, dict[str, Any]] = {}
    secs: dict[str, float] = {}
    with mp.get_context("spawn").Pool(min(args.workers, len(files)), initializer=_init_worker, initargs=(index, opts)) as pool:
        for stem, res, dt in pool.imap_unordered(scan_file, [str(f) for f in files]):
            parts[stem] = res
            secs[stem] = dt
    rep = summarise(index, merge_results(list(parts.values())), args.rare_docfreq, args.sample_every, token_total, parts, repeat_by_file)
    rep["shard_repeat_by_file"] = repeat_by_file
    rep["meta"] = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "train_dir_name": train_dir.parent.name + "/" + train_dir.name,
                   "languages": len(files), "sample_every": args.sample_every, "workers": args.workers,
                   "runtime_s": time.time() - t0, "rare_docfreq": args.rare_docfreq, "n": N,
                   "eval_items": len(index.items), "eval_grams": len(index.gram_map)}
    rep["missing_eval_sets"] = missing
    rep["per_file"] = {k: {"docs": parts[k]["docs"], "seconds": secs[k], "contaminated_docs": parts[k]["union_docs"]} for k in parts}
    return rep


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--train-dir", required=True, help="directory of <lang>.jsonl train split files (read only)")
    ap.add_argument("--repo-root", required=True, help="repository root holding orrery/, orrery-round11/, orrery-zero/")
    ap.add_argument("--scratch-root", default=None, help="coder scratch root (the directory holding eval/ and data/)")
    ap.add_argument("--work-root", default=None, help="checkout holding orrery-zero/eval_cache/mbpp_sanitized_test.jsonl")
    ap.add_argument("--evalsets-root", default=None, help="root of <set>/problems.jsonl public eval exports")
    ap.add_argument("--public-manifest", default=None, help="committed public_eval_manifest.json to cross-check evalsets against (default: import_external/config/public_eval_manifest.json)")
    ap.add_argument("--extra-eval", action="append", default=[], metavar="NAME=PATH")
    ap.add_argument("--languages", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--sample-every", type=int, default=1)
    ap.add_argument("--limit-docs", type=int, default=0, help="smoke test: only the first N lines of each file")
    ap.add_argument("--rare-docfreq", type=int, default=50)
    ap.add_argument("--tooluse-per-family", type=int, default=20)
    ap.add_argument("--tokenizer-json", default=None)
    ap.add_argument("--token-sample-every", type=int, default=500)
    ap.add_argument("--shard-manifest", default=None, help="shard manifest.json with token_counts.train")
    ap.add_argument("--progress-log", default=None)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", required=True)
    args = ap.parse_args(argv)
    if args.workers < 1 or args.workers > 8:
        ap.error("--workers must be 1..8")
    rep = run(args)
    Path(args.out_json).write_text(json.dumps(rep, indent=1, sort_keys=True, default=str), encoding="utf-8")
    Path(args.out_md).write_text(to_markdown(rep), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
