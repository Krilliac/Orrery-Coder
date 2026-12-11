"""Local prototype driver for the compiled-pairs family (Windows side; compilers run in WSL through ``farm.py``).

    python prototype.py --scratch <dir> [--n-c 40 --n-cpp 10 --n-rust 20]

Stages: select units from the corpus (permissive rows only, static filter, 13-gram decon, dedup) -> write ``units.jsonl`` ->
``wsl python3 farm.py`` (sandboxed compile only) -> build pair and fix documents -> ``report.json``. Output goes to ``--scratch``
and is never committed. CPU only; the tokenizer is the only heavy import.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from compiled_pairs import docbuilder as docs  # noqa: E402
from compiled_pairs import noise, units  # noqa: E402

DATA_ROOT = os.environ.get("ORRERY_DATA_DIR")  # the directory that holds pretrain_shards_ml_v4/, tok32k_ml_v2/, evalsets/
def _newest(pattern: str) -> Optional[Path]:
    hits = sorted(Path(DATA_ROOT).glob(pattern)) if DATA_ROOT else []
    return hits[-1] if hits else None


DEFAULT_CORPUS = _newest("split_ml_v4/gen-*/train")  # TRAIN-side raw rows: c.jsonl, cpp.jsonl, rust.jsonl
DEFAULT_HELDOUT_REPOS = _newest("import_state_v4*/v4idx/heldout_repos.json")
PROTOTYPE_SPLIT = "prototype_train"  # never "train": docbuilder.to_shard_segments refuses it
DEFAULT_TOKENIZER = Path(DATA_ROOT) / "tok32k_ml_v2" if DATA_ROOT else None
DEFAULT_EVALSETS = Path(DATA_ROOT) / "evalsets" if DATA_ROOT else None
DECON_SETS = ("humaneval", "mbpp", "cruxeval", "multipl_e")  # prototype subset; the real freeze has all 24 suites
WSL_DISTRO = os.environ.get("ORRERY_WSL_DISTRO")  # None: the default WSL distribution


# ----------------------------------------------------------------------------- selection


def read_rows(path: Path) -> Iterable[dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        for ln in fh:
            if ln.strip():
                yield json.loads(ln)


def build_decon_index(evalsets: Path, names: Iterable[str]) -> set[int]:
    from import_external import decon  # type: ignore
    hashes: set[int] = set()
    for name in names:
        p = evalsets / name / "problems.jsonl"
        if not p.is_file():
            continue
        for val in decon._iter_json_values(p):
            for _k, s in decon._walk_strings(val):
                hashes |= decon.ngram_hashes(s)
    return hashes


def decon_hit(text: str, index: set[int]) -> bool:
    from import_external import decon  # type: ignore
    return not index.isdisjoint(decon.ngram_hashes(text))


def load_heldout_repos(path: Path) -> frozenset[str]:
    """Canonical names of every held-out repository (the v4 split's list). Fails closed on a missing or empty list."""
    from import_external import dedup  # type: ignore
    if not path.is_file():
        raise SystemExit(f"held-out repository list not found: {path} (refusing to select without it)")
    repos = json.loads(path.read_text(encoding="utf-8")).get("repos") or []
    if not repos:
        raise SystemExit(f"{path} lists no repositories: refusing to select without a held-out list")
    return frozenset(c for c in (dedup.canon_repo(r) for r in repos) if c)


def reservoir(rows: Iterable[dict[str, Any]], accept: Callable[[dict[str, Any]], bool], k: int, rng: random.Random) -> list[dict[str, Any]]:
    """Uniform sample of ``k`` accepted rows from a stream, in constant memory."""
    keep: list[dict[str, Any]] = []
    seen = 0
    for r in rows:
        if not accept(r):
            continue
        seen += 1
        if len(keep) < k:
            keep.append(r)
        else:
            j = rng.randrange(seen)
            if j < k:
                keep[j] = r
    return keep


def select_units(corpus: Path, n_c: int, n_cpp: int, n_rust: int, seed: int, index: set[int], heldout: frozenset[str],
                 max_bytes: int = 9000, min_bytes: int = 400) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Seeded sample of statically acceptable units from TRAIN-side rows (``corpus`` holds ``c.jsonl``, ``cpp.jsonl``,
    ``rust.jsonl``), never from a held-out repository. Returns (units, selection stats)."""
    from import_external import dedup  # type: ignore
    stats: dict[str, Any] = {"scanned": Counter(), "static_reject": Counter(), "decon_blocked": 0, "dup": 0, "non_permissive": 0,
                             "heldout_repo_skipped": 0}
    seen = docs.Deduper()
    picked: list[dict[str, Any]] = []
    rng = random.Random(seed)

    def cheap(lang: str) -> Callable[[dict[str, Any]], bool]:
        def ok(r: dict[str, Any]) -> bool:
            if units.language_of(r.get("path", "")) != lang:
                return False
            stats["scanned"][lang] += 1
            if r.get("license") != "permissive":
                stats["non_permissive"] += 1
                return False
            if dedup.canon_repo(r.get("repo")) in heldout:
                stats["heldout_repo_skipped"] += 1
                return False
            n = len(r["text"].encode("utf-8"))
            if not (min_bytes <= n <= max_bytes):
                stats["static_reject"][f"{lang}:size"] += 1
                return False
            why = units.reject_reason(r["text"], lang)
            if why:
                stats["static_reject"][f"{lang}:{why}"] += 1
                return False
            return True
        return ok

    for lang, fname, want in (("c", "c.jsonl", n_c), ("cpp", "cpp.jsonl", n_cpp), ("rust", "rust.jsonl", n_rust)):
        path = corpus / fname
        if not path.is_file() or want <= 0:
            continue
        cand = reservoir(read_rows(path), cheap(lang), max(want * 6, 50), rng)
        got = 0
        for r in cand:
            if got >= want:
                break
            if decon_hit(r["text"], index):
                stats["decon_blocked"] += 1
                continue
            if not seen.add(docs.source_key(r["text"])):
                stats["dup"] += 1
                continue
            picked.append({"id": f"{lang}-{got:03d}", "lang": lang, "text": r["text"], "repo": r["repo"], "path": r["path"],
                           "sha1": r.get("sha1"), "license": r.get("license"), "source": r.get("source")})
            got += 1
    stats["scanned"] = dict(stats["scanned"])
    stats["static_reject"] = dict(stats["static_reject"])
    return picked, stats


# ----------------------------------------------------------------------------- farm


def wsl_path(p: Path) -> str:
    p = p.resolve()
    drive = p.drive.rstrip(":").lower()
    return "/mnt/" + drive + "/" + "/".join(p.parts[1:]).replace("\\", "/")


def run_farm(units_path: Path, results_path: Path, workers: int = 1, timeout: int = 3000) -> None:
    cmd = ["wsl", *(["-d", WSL_DISTRO] if WSL_DISTRO else []), "--", "python3", wsl_path(HERE / "farm.py"), "--in", wsl_path(units_path), "--out",
           wsl_path(results_path), "--workers", str(workers)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, errors="replace")
    sys.stderr.write(r.stderr.replace("\x00", "")[-2000:])
    if r.returncode != 0:
        raise SystemExit(f"farm failed rc={r.returncode}")


# ----------------------------------------------------------------------------- documents


def make_token_counter(tokenizer_dir: Path) -> Callable[[str], int]:
    from tokenizers import Tokenizer  # type: ignore
    return literal_counter(Tokenizer.from_file(str(tokenizer_dir / "tokenizer.json")))


def literal_counter(tok: Any) -> Callable[[str], int]:
    """Counts exactly as the trainer encodes document text (``orrery.document_prompts.encode_literal_batch``): special-token
    strings inside a document are data and are tokenised as bytes (``encode_special_tokens = True``), not matched."""
    if not hasattr(tok, "encode_special_tokens"):
        raise TypeError("tokenizer backend lacks encode_special_tokens: refusing to count with special-token matching on")
    tok.encode_special_tokens = True

    def count(text: str) -> int:
        return len(tok.encode(text, add_special_tokens=False).ids)
    return count


def _h(*parts: str) -> int:
    return int.from_bytes(hashlib.sha1("|".join(parts).encode()).digest()[:4], "big")


def cleaned_variants(res: dict[str, Any]) -> list[dict[str, str]]:
    out = []
    for v in res["variants"]:
        if not v.get("ok"):
            continue
        asm = noise.clean_asm(v["asm"], arch=v["arch"], demangle_map=v.get("demangle") or None)
        if noise.instruction_count(asm) < 3:
            continue
        out.append({"arch": v["arch"], "compiler": v["compiler"], "opt": v["opt"], "asm": asm, "raw_lines": v["asm"].count("\n"),
                    "clean_lines": asm.count("\n")})
    return out


def _pick(vs: list[dict[str, str]], *want: tuple[str, str, str]) -> list[dict[str, str]]:
    idx = {(v["arch"], v["compiler"], v["opt"]): v for v in vs}
    return [idx[w] for w in want if w in idx]


def build_documents(results: Iterable[dict[str, Any]], count_tokens: Callable[[str], int], seed: int = 0) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    out: list[dict[str, Any]] = []
    st: dict[str, Any] = {"asm_dups_dropped": 0, "pair_docs_over_budget": 0, "fix_docs_over_budget": 0, "fix_dup": 0, "fix_not_error": 0,
                          "fix_too_many_errors": 0, "mutation_candidates": Counter(), "mutation_validated": Counter(),
                          "mutation_compiled_anyway": Counter(), "raw_asm_lines": 0, "clean_asm_lines": 0, "dropped_doc_error": Counter()}
    fix_seen = docs.Deduper()
    for res in results:
        if res.get("reject"):
            continue
        row = {k: res.get(k) for k in ("repo", "path", "sha1", "license", "source")}
        lang = res["lang"]
        src = res["_text"]
        vs = cleaned_variants(res)
        uniq, seen_bodies = [], set()
        for v in vs:  # identical assembly in two variants teaches nothing the second time
            k = docs.body_key(v["asm"])
            if k in seen_bodies:
                st["asm_dups_dropped"] += 1
                continue
            seen_bodies.add(k)
            uniq.append(v)
            st["raw_asm_lines"] += v["raw_lines"]
            st["clean_asm_lines"] += v["clean_lines"]
        if lang == "rust":
            groups = [("source_to_asm", _pick(uniq, ("x86_64", "rustc", "O0"), ("x86_64", "rustc", "O2"), ("x86_64", "rustc", "Os")))]
            rev = _pick(uniq, ("x86_64", "rustc", "O2")) or _pick(uniq, ("x86_64", "rustc", "O0"))
        else:
            groups = [("source_to_asm", _pick(uniq, ("x86_64", "gcc", "O0"), ("x86_64", "gcc", "O2"), ("x86_64", "gcc", "Os"))),
                      ("source_to_asm", _pick(uniq, ("x86_64", "clang", "O2"), ("aarch64", "clang", "O2"), ("aarch64", "clang", "Os"),
                                              ("aarch64", "clang", "O0")))]
            rev = _pick(uniq, ("aarch64", "clang", "O2")) or _pick(uniq, ("x86_64", "gcc", "O2"))
        groups.append(("asm_to_source", rev[:1]))
        for direction, vlist in groups:
            if not vlist:
                continue
            try:
                d = docs.build_pair_doc(row, src, vlist, lang=lang, count_tokens=count_tokens, direction=direction, split=PROTOTYPE_SPLIT)
            except docs.DocError as exc:  # host path / secret / forged header: the whole document is dropped
                st["dropped_doc_error"][str(exc).split(": ", 1)[-1][:40]] += 1
                continue
            if d is None:
                st["pair_docs_over_budget"] += 1
                continue
            out.append(d)
        for m in res["mutations"]:
            st["mutation_candidates"][m["kind"]] += 1
            st["mutation_compiled_anyway"][m["kind"]] += bool(m["compiled_anyway"] and not m["diags"])
            diags = {c: d for c, d in m["diags"].items() if noise.error_count(d) >= 1}
            if not diags:
                st["fix_not_error"] += 1
                continue
            comp = sorted(diags, key=lambda c: _h(res["id"], m["kind"], c))[0]
            if noise.error_count(diags[comp]) > 3:
                st["fix_too_many_errors"] += 1
                continue
            if not fix_seen.add(docs.source_key(src) + "|" + m["kind"] + "|" + str(m["line"])):
                st["fix_dup"] += 1
                continue
            st["mutation_validated"][m["kind"]] += 1
            try:
                d = docs.build_fix_doc(row, src, m["text"], diags[comp], compiler=comp, lang=lang, mutation_kind=m["kind"],
                                       mutation_line=m["line"], count_tokens=count_tokens, split=PROTOTYPE_SPLIT)
            except docs.DocError as exc:
                st["dropped_doc_error"][str(exc).split(": ", 1)[-1][:40]] += 1
                continue
            if d is None:
                st["fix_docs_over_budget"] += 1
                continue
            out.append(d)
    for k in ("mutation_candidates", "mutation_validated", "mutation_compiled_anyway", "dropped_doc_error"):
        st[k] = dict(st[k])
    return out, st


def summarize(results: Iterable[dict[str, Any]], documents: list[dict[str, Any]], dstats: dict[str, Any], sel: dict[str, Any]) -> dict[str, Any]:
    comp = Counter()
    per_unit = Counter()
    attempts = Counter()
    for r in results:
        if r.get("reject", "") and str(r["reject"]).startswith("static"):
            continue
        attempts[r["lang"]] += 1
        ok = sum(1 for v in r["variants"] if v["ok"])
        for v in r["variants"]:
            comp[(r["lang"], v["compiler"], v["arch"], "ok" if v["ok"] else "fail")] += 1
        per_unit[r["lang"]] += bool(ok)
    toks: dict[str, list[int]] = {}
    for d in documents:
        key = d["meta"]["kind"] + ("/" + d["meta"]["direction"] if d["meta"]["kind"] == "pair" else "")
        toks.setdefault(key, []).append(d["meta"]["tokens"])
    allv_ok = sum(v for k, v in comp.items() if k[3] == "ok")
    allv = sum(comp.values())
    return {
        "selection": sel,
        "units_compiled": dict(attempts), "units_with_at_least_one_variant": dict(per_unit),
        "variant_compiles": {"ok": allv_ok, "total": allv, "rate": round(allv_ok / allv, 4) if allv else None},
        "variants_by_lang_compiler_arch": {"|".join(k[:3]) + ":" + k[3]: v for k, v in sorted(comp.items())},
        "documents": {"total": len(documents), **{k: len(v) for k, v in toks.items()}},
        "avg_tokens": {k: round(sum(v) / len(v), 1) for k, v in toks.items()},
        "max_tokens": {k: max(v) for k, v in toks.items()},
        "all_docs_avg_tokens": round(sum(sum(v) for v in toks.values()) / max(1, sum(len(v) for v in toks.values())), 1),
        "build": dstats,
        "asm_noise_reduction_lines": [dstats["raw_asm_lines"], dstats["clean_asm_lines"]],
    }


def pick_examples(documents: list[dict[str, Any]], limit_chars: int = 1800) -> list[dict[str, Any]]:
    wanted = [("pair", "source_to_asm", "c"), ("pair", "source_to_asm", "rust"), ("fix", None, None)]
    out = []
    for kind, direction, lang in wanted:
        for d in documents:
            m = d["meta"]
            if m["kind"] == kind and (direction is None or m.get("direction") == direction) and (lang is None or m["lang"] == lang):
                text = "".join("<|repo_name|>" if s.get("special_id") == 14 else s["text"] for s in d["segments"])
                out.append({"meta": {k: m[k] for k in m if k in ("kind", "lang", "direction", "variants", "compiler", "mutation", "tokens", "src_repo", "src_license")},
                            "text": text[:limit_chars] + ("\n[...truncated for the report...]" if len(text) > limit_chars else "")})
                break
    return out


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", type=Path, required=True)
    ap.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS, required=DEFAULT_CORPUS is None)
    ap.add_argument("--heldout-repos", type=Path, default=DEFAULT_HELDOUT_REPOS, required=DEFAULT_HELDOUT_REPOS is None)
    ap.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER, required=DEFAULT_TOKENIZER is None)
    ap.add_argument("--evalsets", type=Path, default=DEFAULT_EVALSETS, required=DEFAULT_EVALSETS is None)
    ap.add_argument("--n-c", type=int, default=40)
    ap.add_argument("--n-cpp", type=int, default=10)
    ap.add_argument("--n-rust", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--skip-farm", action="store_true", help="reuse an existing results.jsonl")
    a = ap.parse_args(argv)
    if a.n_c + a.n_cpp > 50 or a.n_rust > 20:
        raise SystemExit("prototype cap: at most 50 C/C++ files and 20 Rust files")
    a.scratch.mkdir(parents=True, exist_ok=True)
    units_path, results_path = a.scratch / "units.jsonl", a.scratch / "results.jsonl"
    index = build_decon_index(a.evalsets, DECON_SETS)
    heldout = load_heldout_repos(a.heldout_repos)
    sel_units, sel = select_units(a.corpus, a.n_c, a.n_cpp, a.n_rust, a.seed, index, heldout)
    sel["heldout_repos_excluded"] = len(heldout)
    sel["decon_index_ngrams"] = len(index)
    sel["decon_sets"] = list(DECON_SETS)
    sel["selected"] = Counter(u["lang"] for u in sel_units)
    sel["selected"] = dict(sel["selected"])
    units_path.write_text("".join(json.dumps(u, ensure_ascii=False) + "\n" for u in sel_units), encoding="utf-8")
    if not a.skip_farm:
        run_farm(units_path, results_path, a.workers)
    text_by_id = {u["id"]: u["text"] for u in sel_units}

    def stream_results() -> Iterable[dict[str, Any]]:
        """results.jsonl one row at a time (it holds every variant's assembly): read twice, never held whole."""
        for r in read_rows(results_path):
            r["_text"] = text_by_id[r["id"]]
            yield r
    count = make_token_counter(a.tokenizer)
    documents, dstats = build_documents(stream_results(), count, a.seed)
    # the same blocked_hits proof the other families carry: every emitted document, re-checked as a whole. A document that hits
    # (generated assembly can: a run of `.zero`/`.long` lines matched an eval 13-gram) is DROPPED, then the proof is recomputed.
    kept = [d for d in documents if not decon_hit("".join(s["text"] for s in d["segments"]), index)]
    dstats["decon_dropped_documents"] = len(documents) - len(kept)
    documents = kept
    blocked = sum(decon_hit("".join(s["text"] for s in d["segments"]), index) for d in documents)
    with open(a.scratch / "documents.jsonl", "w", encoding="utf-8") as fh:
        for d in documents:
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")
    rep = summarize(stream_results(), documents, dstats, sel)
    rep["blocked_hits"] = blocked
    rep["examples"] = pick_examples(documents)
    (a.scratch / "report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in rep.items() if k != "examples"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
