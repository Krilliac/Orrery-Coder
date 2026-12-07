"""C2-1: v4 corpus gate audit (report only).

Reads the v4 train split and reports, per language:

(a) near-duplicates that survive the line rule: MinHash clusters (128 permutations, 16 bands x 8 rows,
    ``import_external.minhash``) over the train documents; one document per cluster is kept (most stars, then lowest
    sha1) and the rest are counted as remaining near-dups, as a share of documents and of bytes;
(b) for the documents the line rule removed (replayed from the raw corpus with the split builder's own code), the
    share that has a MinHash partner among the documents the same replay KEPT (the docs that passed the line rule;
    this is the replay's kept set, not the train + held-out split files) and the share that has none;
(c) parse-failure rate by documents and by lexical tokens, for languages that have a parser (``parsing``).

It prints which of the proposed C2 decision rules fire. Nothing here executes corpus code: documents are only tokenised
and handed to the parsers in ``import_external.parsing`` (Python ``ast``, strict JSON, tree-sitter incl. PowerShell via
tree-sitter-pwsh; the pwsh worker is never used here), none of which run the text.

Stars: the v4 split strips the ``<gh_stars>`` metadata line, so train rows carry no star count. A ``stars`` field is
used when a row has one (fixtures do); otherwise every document counts as 0 stars and the keeper is the lowest sha1.

Sampling: ``--sample-rate r`` keeps the documents whose sha1 hashes below ``r``. Cluster partners are then also thinned
by about ``r``, so (a) from a sample is biased LOW; a rule that fires on a sample fires on the corpus, a rule that does
not fire is reported ``undecided``. Languages in ``--removal-langs`` are read in full (rate 1.0) so (b) is valid.
``--removal-langs`` defaults to every language that has a raw file when the run is full (``--sample-rate`` 1.0 or
absent) and to ``DEFAULT_REMOVAL_LANGS`` when sampling. The report lists every language without (b) (no raw file, or the
line rule removed nothing) and rule 2 is printed as "not evaluated" for them.

Memory is bounded: one language at a time per worker, documents streamed, only (n, 128) uint32 signatures and small
per-document scalars held, a fresh MinHasher per language and a capped token memo. ``--workers N`` runs one language
per task in a spawn process pool; results are merged sorted by language so the JSON (timing keys aside) does not depend
on N. Peak working set per task is printed.

Full run (placeholders, no real paths):
    python audit_v4_corpus_gates.py --raw-dir <RAW_DIR> --split-dir <SPLIT_DIR> --shard-manifest <SHARD_MANIFEST> --out <OUT_DIR> --workers 4
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import multiprocessing as mp
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

import numpy as np

HERE = Path(__file__).resolve().parent
for _p in (str(HERE), str(HERE.parents[1])):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from import_external.minhash import (  # noqa: E402
    BANDS, NUM_PERM, ROWS, _TOKEN, LSHBandIndex, MinHasher, best_match, cluster_pairs,
)
from import_external.parsing import ParserRegistry  # noqa: E402

DEFAULT_THRESHOLD = 0.75          # confirmed near-dup: estimated Jaccard (same as gate 16)
REBUILD_BYTES_SHARE = 0.01        # rule 1: remaining near-dup bytes over train bytes
REBUILD_BYTES_SHARE_REPEATED = 0.03   # rule 1b: same, in a language with effective_repeat > 1
NO_PARTNER_SHARE = 0.30           # rule 2: share of line-rule removals with no MinHash partner
LINE_RULE_THRESHOLD = 0.8         # v4 split manifest params.near_dup_threshold
MEMO_LIMIT = 1_000_000            # MinHasher token memo is cleared above this many entries
DEFAULT_REMOVAL_LANGS = ("css", "lua", "makefile", "batch", "dockerfile", "cmake")


class AuditError(RuntimeError):
    """A condition that makes the report untrustworthy (for example a parser that parsed nothing)."""


@dataclass
class Doc:
    text: str
    sha1: str = ""
    stars: int = 0


def peak_rss_bytes() -> int:
    """Peak resident set of this process (Windows: PeakWorkingSetSize; elsewhere ru_maxrss). 0 when unknown."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        ps = ctypes.WinDLL("psapi", use_last_error=True)
        ps.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        if ps.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return int(pmc.PeakWorkingSetSize)
        return 0
    try:
        import resource
        v = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return v if sys.platform == "darwin" else v * 1024
    except (ImportError, ValueError):
        return 0


def in_sample(doc: Doc, rate: float) -> bool:
    if rate >= 1.0:
        return True
    key = doc.sha1 or hashlib.sha1(doc.text.encode("utf-8", "surrogatepass")).hexdigest()
    return int(key[:8], 16) < int(rate * (1 << 32))


def iter_docs(path: Path) -> Iterator[Doc]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            stars = row.get("stars")
            yield Doc(row.get("text") or "", str(row.get("sha1") or ""), int(stars) if isinstance(stars, int) else 0)


def bound_memo(hasher: MinHasher) -> None:
    """The token memo only grows; clear it above MEMO_LIMIT entries so a long language cannot grow it without bound."""
    if len(hasher._memo) > MEMO_LIMIT:
        hasher._memo.clear()


def token_count(text: str) -> int:
    return len(_TOKEN.findall(text))


def _keep_key(d: tuple[int, str]) -> tuple[int, str]:
    return (-d[0], d[1])


def analyse_docs(lang: str, docs: Iterable[Doc], parser: Any, hasher: MinHasher, threshold: float = DEFAULT_THRESHOLD,
                 *, keep_signatures: bool = False) -> dict[str, Any]:
    """(a) and (c) for one language over a stream of documents. ``keep_signatures`` also returns the (n,128) array
    under ``_signatures`` (not JSON-serialisable; the caller pops it)."""
    sigs: list[np.ndarray] = []
    nbytes: list[int] = []
    sha1s: list[str] = []
    stars: list[int] = []
    parse_checked = parse_fail = 0
    tokens_total = tokens_fail = 0
    bytes_fail = 0
    errors: dict[str, int] = {}
    for d in docs:
        nb = len(d.text.encode("utf-8", "surrogatepass"))
        bound_memo(hasher)
        sigs.append(hasher.signature(d.text))
        nbytes.append(nb)
        sha1s.append(d.sha1)
        stars.append(d.stars)
        if parser is not None:
            nt = token_count(d.text)
            parse_checked += 1
            tokens_total += nt
            err = parser.check(d.text)
            if err is not None:
                parse_fail += 1
                tokens_fail += nt
                bytes_fail += nb
                errors[err] = errors.get(err, 0) + 1
    n = len(sigs)
    total_bytes = sum(nbytes)
    out: dict[str, Any] = {"lang": lang, "docs": n, "bytes": total_bytes}
    arr = np.vstack(sigs) if sigs else np.zeros((0, NUM_PERM), dtype=np.uint32)

    stats: dict[str, int] = {}
    clusters = cluster_pairs(arr, threshold, stats) if n >= 2 else []
    dup_docs = dup_bytes = 0
    for cl in clusters:
        keeper = min(cl, key=lambda i: _keep_key((stars[i], sha1s[i])))
        for i in cl:
            if i != keeper:
                dup_docs += 1
                dup_bytes += nbytes[i]
    seen: dict[str, int] = {}
    exact_docs = exact_bytes = 0
    for i, s in enumerate(sha1s):
        if not s:
            continue
        if s in seen:
            exact_docs += 1
            exact_bytes += nbytes[i]
        else:
            seen[s] = i
    out["near_dup"] = {
        "threshold": threshold, "clusters": len(clusters), "largest_cluster": max((len(c) for c in clusters), default=0),
        "remaining_docs": dup_docs, "remaining_bytes": dup_bytes,
        "docs_share": dup_docs / n if n else 0.0, "bytes_share": dup_bytes / total_bytes if total_bytes else 0.0,
        "exact_dup_docs_by_sha1": exact_docs, "exact_dup_bytes_by_sha1": exact_bytes, "lsh": stats,
    }
    if parser is None:
        out["parse"] = None
    else:
        out["parse"] = {
            "parser": getattr(parser, "name", type(parser).__name__), "checked": parse_checked,
            "parsed_ok": parse_checked - parse_fail, "failed": parse_fail,
            "fail_rate_docs": parse_fail / parse_checked if parse_checked else 0.0,
            "tokens": tokens_total, "failed_tokens": tokens_fail,
            "fail_rate_tokens": tokens_fail / tokens_total if tokens_total else 0.0,
            "failed_bytes": bytes_fail, "errors": dict(sorted(errors.items(), key=lambda kv: -kv[1])[:10]),
        }
        if parse_checked - parse_fail == 0:
            raise AuditError(f"{lang}: 0 parsed docs (checked {parse_checked}, failed {parse_fail}) with parser "
                             f"{out['parse']['parser']}: the parser is broken or the language is empty")
    if keep_signatures:
        out["_signatures"] = arr
    return out


def partner_stats(removed: Iterable[tuple[Any, int]], index_sigs: np.ndarray, hasher: MinHasher,
                  threshold: float = DEFAULT_THRESHOLD) -> dict[str, Any]:
    """(b): for each removed (text or precomputed signature, nbytes), is there a document in ``index_sigs`` with
    estimated Jaccard >= threshold?"""
    index = LSHBandIndex.build(index_sigs)
    docs = bytes_ = with_p = with_p_bytes = 0
    for text, nb in removed:
        docs += 1
        bytes_ += nb
        if len(index_sigs):
            sig = text if isinstance(text, np.ndarray) else hasher.signature(text)
            _i, j = best_match(sig, index, index_sigs)
            if j >= threshold:
                with_p += 1
                with_p_bytes += nb
    return {
        "removed_docs": docs, "removed_bytes": bytes_, "with_partner_docs": with_p, "with_partner_bytes": with_p_bytes,
        "no_partner_docs": docs - with_p, "no_partner_share": (docs - with_p) / docs if docs else 0.0,
        "no_partner_bytes_share": (bytes_ - with_p_bytes) / bytes_ if bytes_ else 0.0,
        "index_docs": int(len(index_sigs)), "lsh": index.truncation_report(),
    }


def iter_line_rule(raw_path: Path, threshold: float = LINE_RULE_THRESHOLD) -> Iterator[tuple[str, int, bool]]:
    """Replays the split builder's line rule (``build_multilang_shards.split_language``, same helpers, file order) over
    a raw language file and yields (text, utf-8 bytes, removed) for every document that reaches the rule."""
    import hashlib as _h
    from build_multilang_shards import _HashSet64, _MALWARE_RE, _line_hash, strip_metadata_line  # noqa: PLC0415
    from build_pretrain_corpus import substantive_lines  # noqa: PLC0415
    seen = _HashSet64()
    seen_trivial: set[bytes] = set()
    with raw_path.open("rb") as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            row = json.loads(raw)
            text, _stripped = strip_metadata_line(row.get("text") or "")
            try:
                nbytes = len(text.encode("utf-8"))
            except UnicodeEncodeError:
                continue
            if not text.strip() or _MALWARE_RE.search(text):
                continue
            hs = [_line_hash(ln) for ln in substantive_lines(text)]
            if hs:
                is_dup = sum(1 for h in hs if h in seen) / len(hs) >= threshold
            else:
                digest = _h.blake2b(text.encode("utf-8"), digest_size=16).digest()
                is_dup = digest in seen_trivial
                seen_trivial.add(digest)
            if is_dup:
                yield text, nbytes, True
                continue
            seen.update(hs)
            yield text, nbytes, False


def iter_line_rule_removals(raw_path: Path, threshold: float = LINE_RULE_THRESHOLD) -> Iterator[tuple[str, int]]:
    """(text, utf-8 bytes) of each document the line rule removes."""
    for text, nbytes, removed in iter_line_rule(raw_path, threshold):
        if removed:
            yield text, nbytes


def replay_partner_stats(raw_path: Path, hasher: MinHasher, threshold: float = DEFAULT_THRESHOLD) -> dict[str, Any]:
    """(b) against the replay's own kept set: signatures of kept docs form the index, removed docs are looked up in it."""
    kept: list[np.ndarray] = []
    removed: list[tuple[np.ndarray, int]] = []
    for text, nbytes, was_removed in iter_line_rule(raw_path):
        bound_memo(hasher)
        sig = hasher.signature(text)
        if was_removed:
            removed.append((sig, nbytes))
        else:
            kept.append(sig)
    index_sigs = np.vstack(kept) if kept else np.zeros((0, NUM_PERM), np.uint32)
    del kept
    stats = partner_stats(removed, index_sigs, hasher, threshold)
    stats["index"] = "line-rule replay kept set"
    return stats


def effective_repeats(shard_manifest: Path) -> dict[str, float]:
    if not shard_manifest.is_file():
        return {}
    m = json.loads(shard_manifest.read_text(encoding="utf-8"))
    per = (m.get("mix") or {}).get("per_language") or {}
    out = {k: float(v["effective_repeat"]) for k, v in per.items() if isinstance(v, dict) and "effective_repeat" in v}
    del m
    return out


def decide(results: list[dict[str, Any]], repeats: dict[str, float], sampled: bool) -> dict[str, Any]:
    """The proposed C2 rules. ``sampled`` languages carry a downward-biased (a), so only a firing is decisive."""
    tot_bytes = sum(r["bytes"] for r in results)
    tot_dup = sum(r["near_dup"]["remaining_bytes"] for r in results)
    share = tot_dup / tot_bytes if tot_bytes else 0.0
    any_sampled = any(r.get("sampled") for r in results)
    fired_langs = [r["lang"] for r in results
                   if repeats.get(r["lang"], 0.0) > 1.0 and r["near_dup"]["bytes_share"] > REBUILD_BYTES_SHARE_REPEATED]
    fires = share > REBUILD_BYTES_SHARE or bool(fired_langs)
    rule1 = {"rule": "rebuild if remaining near-dup bytes > 1% of train bytes, or > 3% in a language with effective_repeat > 1",
             "overall_bytes_share": share, "languages_over_3pct_with_repeat_gt_1": fired_langs,
             "status": "FIRES" if fires else ("undecided (sample biases (a) low)" if any_sampled else "does not fire")}
    minhash_only = [{"lang": r["lang"], "no_partner_share": r["removals"]["no_partner_share"]}
                    for r in results if r.get("removals") and r["removals"]["removed_docs"]
                    and r["removals"]["no_partner_share"] > NO_PARTNER_SHARE]
    checked = [r["lang"] for r in results if r.get("removals") and r["removals"]["removed_docs"]]
    unevaluated = [r["lang"] for r in results if r["lang"] not in checked]
    rule2 = {"rule": "language goes MinHash-only if > 30% of its line-rule removals have no MinHash partner",
             "languages_checked": checked, "not_evaluated_for": unevaluated, "fires_for": minhash_only,
             "status": "FIRES" if minhash_only else ("does not fire for the checked languages" if checked else "not evaluated (no removal data)")}
    headroom = []
    for r in results:
        p = r.get("parse")
        if not p:
            continue
        rep = repeats.get(r["lang"])
        room = max(0.0, 1.0 - rep) if rep is not None else None
        headroom.append({"lang": r["lang"], "effective_repeat": rep, "headroom": room,
                         "fail_rate_tokens": p["fail_rate_tokens"], "fail_rate_docs": p["fail_rate_docs"],
                         "enforce_within_headroom": (room is not None and p["fail_rate_tokens"] <= room)})
    rule3 = {"rule": "enforce parse only where the token failure rate fits (1 - effective_repeat) headroom", "per_language": headroom,
             "enforceable": [h["lang"] for h in headroom if h["enforce_within_headroom"]],
             "not_enforceable": [h["lang"] for h in headroom if not h["enforce_within_headroom"]]}
    return {"rule1_rebuild": rule1, "rule2_minhash_only": rule2, "rule3_parse_headroom": rule3, "sampled": sampled}


def _pct(x: float) -> str:
    return f"{100 * x:.2f}%"


def render_markdown(report: dict[str, Any]) -> str:
    L = [f"# C2-1 v4 gate audit ({report['mode']})", "",
         f"- split: `{report['split_dir']}`, MinHash {NUM_PERM} perm {BANDS}x{ROWS}, confirm J >= {report['threshold']}",
         f"- sample rate: {report['sample_rate']} (languages read in full: {', '.join(report['full_read_langs']) or 'none'})",
         f"- wall: {report['wall_seconds']:.0f} s, peak RSS: {report['peak_rss_bytes'] / 2**30:.2f} GiB", "",
         "| lang | docs | MB | dup docs | dup docs % | dup bytes % | exact(sha1) | removed | no-partner % | parser | parse fail docs % | parse fail tokens % |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|"]
    for r in report["languages"]:
        nd, rm, p = r["near_dup"], r.get("removals"), r.get("parse")
        L.append(f"| {r['lang']}{'*' if r.get('sampled') else ''} | {r['docs']} | {r['bytes'] / 1e6:.1f} | {nd['remaining_docs']} | "
                 f"{_pct(nd['docs_share'])} | {_pct(nd['bytes_share'])} | {nd['exact_dup_docs_by_sha1']} | "
                 f"{rm['removed_docs'] if rm else '-'} | {_pct(rm['no_partner_share']) if rm and rm['removed_docs'] else '-'} | "
                 f"{p['parser'] if p else 'none'} | {_pct(p['fail_rate_docs']) if p else '-'} | {_pct(p['fail_rate_tokens']) if p else '-'} |")
    L += ["", "(b) index = the line-rule replay's kept set (docs that passed the line rule), not train + held-out.",
          "", "`*` = sampled (near-dup shares are biased low).", "", "## Decision rules"]
    d = report["decisions"]
    L += [f"- Rule 1 (rebuild): **{d['rule1_rebuild']['status']}**; overall dup bytes {_pct(d['rule1_rebuild']['overall_bytes_share'])}; "
          f"languages over 3% with repeat > 1: {d['rule1_rebuild']['languages_over_3pct_with_repeat_gt_1'] or 'none'}",
          f"- Rule 2 (MinHash-only): **{d['rule2_minhash_only']['status']}**; fires for {d['rule2_minhash_only']['fires_for'] or 'none'}; "
          f"not evaluated (no removals data, (b) absent) for: {', '.join(d['rule2_minhash_only']['not_evaluated_for']) or 'none'}",
          f"- Rule 3 (parse headroom): enforceable {d['rule3_parse_headroom']['enforceable'] or 'none'}; "
          f"not enforceable {d['rule3_parse_headroom']['not_enforceable'] or 'none'}"]
    if report["errors"]:
        L += ["", "## Errors", *[f"- {e}" for e in report["errors"]]]
    return "\n".join(L) + "\n"


def find_generation(split_dir: Path) -> Path:
    gens = sorted(p for p in split_dir.glob("gen-*") if (p / "train").is_dir())
    if not gens:
        raise AuditError(f"no gen-*/train under {split_dir}")
    return gens[-1]


_REGISTRIES: dict[bool, ParserRegistry] = {}


def _registry(need_powershell: bool = False) -> ParserRegistry:
    """Tree-sitter parsers for every language whose wheel is installed. PowerShell is checked by tree-sitter-pwsh, which
    never loads anything; it is required (``ParserUnavailable`` naming the package, never a silent skip) whenever
    PowerShell is audited. The pwsh worker is never built here: it resolves attacker-chosen names while parsing."""
    reg = _REGISTRIES.get(need_powershell)
    if reg is None:
        reg = ParserRegistry().with_tree_sitter(require=("powershell",) if need_powershell else ())
        _REGISTRIES[need_powershell] = reg
    return reg


def audit_language(task: dict[str, Any]) -> dict[str, Any]:
    """One language, one task (runs in the parent for --workers 1, in a spawned worker otherwise). Returns plain data."""
    lang = task["lang"]
    tl = time.time()
    hasher = MinHasher()
    rate = 1.0 if task["full"] else task["sample_rate"]
    errors: list[str] = []
    try:
        docs = (d for d in iter_docs(Path(task["train"])) if in_sample(d, rate))
        r = analyse_docs(lang, docs, _registry(lang == "powershell").get(lang), hasher, task["threshold"])
    except AuditError as e:
        return {"lang": lang, "result": None, "errors": [str(e)], "seconds": round(time.time() - tl, 1), "peak": peak_rss_bytes(),
                "line": f"ERROR {e}"}
    r["sampled"] = not task["full"]
    if task["want_b"]:
        raw = Path(task["raw"])
        if raw.is_file():
            hasher = MinHasher()
            r["removals"] = replay_partner_stats(raw, hasher, task["threshold"])
        elif task["require_b"]:
            errors.append(f"{lang}: raw file {raw} not found, (b) not computed")
    seconds = round(time.time() - tl, 1)
    peak = peak_rss_bytes()
    nd, p = r["near_dup"], r["parse"]
    line = (f"{lang:11s} docs={r['docs']:8d} dup={_pct(nd['bytes_share'])} "
            f"parse_fail_tok={_pct(p['fail_rate_tokens']) if p else 'n/a'} "
            f"removed={r['removals']['removed_docs'] if r.get('removals') else '-'} {seconds}s "
            f"worker_peak={peak / 2**30:.2f}GiB pid={os.getpid()}")
    return {"lang": lang, "result": r, "errors": errors, "seconds": seconds, "peak": peak, "line": line}


def run(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.time()
    gen = find_generation(Path(args.split_dir))
    repeats = effective_repeats(Path(args.shard_manifest))
    sampled = args.sample_rate < 1.0
    langs = sorted(args.langs or [p.stem for p in (gen / "train").glob("*.jsonl")])
    raw_dir = Path(args.raw_dir)
    if args.removal_langs is not None:
        removal_langs = set(args.removal_langs)
        explicit = True
    elif sampled:
        removal_langs = set(DEFAULT_REMOVAL_LANGS)
        explicit = False
    else:
        removal_langs = {l for l in langs if (raw_dir / f"{l}.jsonl").is_file()}
        explicit = False
    tasks = [{"lang": l, "train": str(gen / "train" / f"{l}.jsonl"), "raw": str(raw_dir / f"{l}.jsonl"),
              "full": l in removal_langs or not sampled, "want_b": l in removal_langs,
              "require_b": explicit and l in removal_langs, "sample_rate": args.sample_rate, "threshold": args.threshold}
             for l in langs]
    outs: list[dict[str, Any]] = []
    if args.workers <= 1:
        for t in tasks:
            o = audit_language(t)
            print(o["line"], flush=True)
            outs.append(o)
    else:
        with cf.ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as ex:
            for fut in cf.as_completed([ex.submit(audit_language, t) for t in tasks]):
                o = fut.result()
                print(o["line"], flush=True)
                outs.append(o)
    outs.sort(key=lambda o: o["lang"])
    results = [o["result"] for o in outs if o["result"] is not None]
    errors = [e for o in outs for e in o["errors"]]
    no_b = [r["lang"] for r in results if not (r.get("removals") and r["removals"]["removed_docs"])]
    report = {
        "mode": "sample" if sampled else "full", "split_dir": str(gen), "sample_rate": args.sample_rate,
        "threshold": args.threshold, "full_read_langs": sorted(removal_langs & set(langs)) if sampled else langs,
        "removal_langs": sorted(removal_langs & set(langs)), "langs_without_removal_data": no_b, "workers": args.workers,
        "languages": results, "decisions": decide(results, repeats, sampled), "errors": errors,
        "timing": {"per_language_seconds": {o["lang"]: o["seconds"] for o in outs},
                   "per_language_worker_peak_bytes": {o["lang"]: o["peak"] for o in outs}},
        "wall_seconds": time.time() - t0,
        "peak_rss_bytes": max([peak_rss_bytes()] + [o["peak"] for o in outs]),
        "notes": ["train rows carry no star count (metadata line stripped); keeper = lowest sha1",
                  "(a) is biased low on sampled languages" if sampled else "full read",
                  "(b) index = line-rule replay kept set"],
    }
    return report


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split-dir", default=os.environ.get("ORRERY_SPLIT_DIR"))
    ap.add_argument("--raw-dir", default=os.environ.get("ORRERY_RAW_DIR"))
    ap.add_argument("--shard-manifest", default=os.environ.get("ORRERY_SHARD_MANIFEST"))
    ap.add_argument("--out", default=os.environ.get("ORRERY_AUDIT_OUT"))
    ap.add_argument("--workers", type=int, default=1, help="languages processed in parallel (spawn process pool)")
    ap.add_argument("--sample-rate", type=float, default=1.0)
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    ap.add_argument("--langs", nargs="*", default=None)
    ap.add_argument("--removal-langs", nargs="*", default=None,
                    help="default: every language with a raw file in full mode, DEFAULT_REMOVAL_LANGS when sampling")
    ap.add_argument("--tag", default=None, help="report file stem (default report-sample / report-full)")
    args = ap.parse_args(argv)
    for flag, val in (("--split-dir", args.split_dir), ("--raw-dir", args.raw_dir),
                      ("--shard-manifest", args.shard_manifest), ("--out", args.out)):
        if not val:
            ap.error(f"{flag} is required (or its ORRERY_* environment variable)")
    if args.workers < 1:
        ap.error("--workers must be >= 1")
    if not 0.0 < args.sample_rate <= 1.0:
        ap.error("--sample-rate must be in (0, 1]")
    report = run(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = args.tag or f"report-{report['mode']}"
    (out / f"{stem}.json").write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    (out / f"{stem}.md").write_text(render_markdown(report), encoding="utf-8")
    print(render_markdown(report))
    return 2 if report["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
