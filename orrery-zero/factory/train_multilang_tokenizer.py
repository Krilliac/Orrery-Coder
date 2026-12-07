"""Train Orrery's multi-language ByteLevel-BPE tokenizer(s) and choose 32k vs 48k vocab by measurement.

Pipeline (CPU only, text only):
  1. Streamed, seeded-random, temperature-balanced sample from ``<split>/train/<lang>.jsonl``: per-language budget
     proportional to ``train_bytes ** alpha`` (floor ``--min-lang-bytes``, capped at what exists). Rows are
     visited in file order with a per-row skip probability (rows are not parsed when skipped) and a language stops
     once its budget is filled, so repo-ordered files are sampled across their whole length, not from the head.
  2. Each document is exactly what the shard builder encodes: StarCoder metadata line stripped
     (``build_multilang_shards.strip_metadata_line``) and ``formats.build_file_document(path, code)`` with the
     leading ``<|file_sep|>`` removed. In shards that marker is the single special id 15 and the rest is encoded
     literally, so only ``{path}\\n{code}`` takes part in BPE training (same treatment ``code_tokenizer`` gives
     special markers in its v1 templates, ``_split_at_specials``). The v1 format / tool templates from
     ``orrery.code_tokenizer._structural_tool_templates`` are appended.
  3. One tokenizer per ``--vocab-sizes`` via ``code_tokenizer.train_code_tokenizer`` into
     ``--out-root/tok{N//1024}k_ml_v1`` (``--pretokenizer gpt2``) or ``..._v2`` (``--pretokenizer llama3``, default).
  4. Per-language held-out measurement (bytes/token, chars/token, whitespace share) and, only if already in the
     local HF cache, the ``Qwen/Qwen2.5-Coder-0.5B`` reference tokenizer (never downloaded).
  5. Decision: the larger vocab wins iff the median per-language gain in bytes/token exceeds ``--min-median-gain``.
  6. Per-tokenizer acceptance checks, then ``MULTILANG-TOKENIZER-REPORT.json`` + ``.md``.

Ownership: all state is local to ``run``; documents are plain ``list[str]`` shared read-only between the trainings.
Thread affinity: single threaded here (the ``tokenizers`` trainer uses its own rayon pool).
Memory: ~sample-bytes of Python strings (a few x that in the BPE trainer's word counts).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
for _p in (str(REPO_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from orrery.artifact_paths import portable_path, resolve_work_root  # noqa: E402
import build_multilang_shards as _bms  # noqa: E402
from orrery import code_tokenizer as _ct  # noqa: E402
from orrery import formats  # noqa: E402
from orrery.data_pipeline import compute_file_sha256  # noqa: E402
from orrery.dataset_files import validate_language  # noqa: E402
from orrery.train_lm import tokenizer_missing_byte_symbols  # noqa: E402

WORK_DEFAULT = resolve_work_root(REPO_ROOT, outside=REPO_ROOT.parent.parent)  # folder containing ``publish-orrery``

REPORT_NAME = "MULTILANG-TOKENIZER-REPORT.json"
TOKENIZER_MANIFEST_NAME = "tokenizer_manifest.json"
REFERENCE_MODEL = "Qwen/Qwen2.5-Coder-0.5B"
DEFAULT_SAMPLE_BYTES = 300_000_000
DEFAULT_ALPHA = 0.3
DEFAULT_MIN_LANG_BYTES = 4_000_000
DEFAULT_EVAL_BYTES = 2_000_000
DEFAULT_MIN_MEDIAN_GAIN = 0.06
DEFAULT_MAX_DOC_BYTES = 200_000
DEFAULT_VOCAB_SIZES = (32768, 49152)
OVERSAMPLE = 1.1  # keep-probability headroom so a language fills its budget before its file ends
ROUND_TRIP_DOCS_PER_LANG = 300


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def tokenizer_name(vocab_size: int, pretokenizer: str = "gpt2") -> str:
    """``tok32k_ml_v1`` for the gpt2 pre-tokenizer, ``tok32k_ml_v2`` for llama3."""
    version = {"gpt2": 1, "llama3": 2}[pretokenizer]
    return f"tok{vocab_size // 1024}k_ml_v{version}"


# ---------------------------------------------------------------------------------------------------------------
# budgets and sampling
# ---------------------------------------------------------------------------------------------------------------
def plan_language_budgets(
    train_bytes: dict[str, int], sample_bytes: int, alpha: float, min_lang_bytes: int
) -> dict[str, int]:
    """Per-language sample budget: share of ``sample_bytes`` ~ bytes**alpha, then clamp to [min(floor, bytes), bytes].

    The floor lifts small languages (so PowerShell/batch/cmake get real merges) and may push the total slightly above
    ``sample_bytes``; the cap never asks for more bytes than a language has.
    """
    if sample_bytes <= 0 or not train_bytes:
        raise ValueError("sample_bytes must be positive and at least one language is required")
    weights = {lang: (max(int(b), 0) ** alpha) for lang, b in train_bytes.items()}
    total_w = sum(weights.values())
    out: dict[str, int] = {}
    for lang, b in train_bytes.items():
        b = max(int(b), 0)
        share = int(sample_bytes * weights[lang] / total_w) if total_w > 0 else 0
        out[lang] = min(b, max(share, min(int(min_lang_bytes), b)))
    return out


def _lang_seed(seed: int, lang: str, salt: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}:{salt}:{lang}".encode()).digest()[:8], "little")


def prepare_document(row: dict[str, Any], max_doc_bytes: int) -> tuple[str | None, int, str]:
    """Row -> (``{path}\\n{code}`` or ``None``, utf8 bytes of the code, reason).

    ``reason`` is ``ok``, ``empty``, ``unencodable``, ``oversized`` or ``ok_metadata_prefix`` (accepted, but the
    text still starts with a StarCoder metadata marker; split rows are already stripped and the shard builder
    encodes ``row["text"]`` as-is, so nothing is stripped here and the count is reported instead).
    """
    code = row.get("text") or ""
    if not code.strip():
        return None, 0, "empty"
    try:
        nbytes = len(code.encode("utf-8"))
    except UnicodeEncodeError:
        return None, 0, "unencodable"
    if nbytes > max_doc_bytes:
        return None, nbytes, "oversized"
    doc = formats.build_file_document(str(row.get("path") or ""), code)
    reason = "ok_metadata_prefix" if code.startswith(_bms.META_PREFIXES) else "ok"
    return doc[len(formats.FILE_SEP):], nbytes, reason


def sample_language(
    path: Path, budget: int, total_bytes: int, *, seed: int, lang: str, salt: str, max_doc_bytes: int,
    on_accept: Callable[[dict[str, Any]], None] | None = None,
    row_filter: Callable[[dict[str, Any]], bool] | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """Stream ``path`` keeping rows with a seeded probability until ``budget`` code bytes are collected.

    Pass 1 uses keep-probability ``1.1 * budget / total_bytes``. Rows rejected as oversized/empty shrink the yield
    (SQL/HTML/CSS lose a lot), so up to three top-up passes revisit the file (fresh seeded draws, rows already
    taken or rejected are skipped without parsing) with a probability sized from the remaining need and the
    bytes still believed available, and a final pass takes every remaining row. Stops when the budget is met
    or the file is exhausted; ``underfilled`` is set when less than 97% of the budget was reached.

    ``on_accept`` (optional) is called with the parsed row of every accepted document, in the order of the
    returned list (the v5 tokenizer sampler counts licence labels with it); it does not change the sample.

    ``row_filter`` (optional, default None: no filtering) is called with each parsed row before it is prepared; a
    row it returns False for is skipped and counted in ``rejected_filtered``, so the budget fills with rows it
    accepts. It is the hook for a row-level licence filter; nothing passes one yet.
    """
    docs: list[str] = []
    seen_rows: set[int] = set()
    nbytes = 0
    counts = {"rows_visited": 0, "rejected_empty": 0, "rejected_unencodable": 0, "rejected_oversized": 0,
              "oversized_bytes": 0, "metadata_prefixed_rows": 0}
    not_covered = 1.0  # probability a given row has not yet been drawn in any pass
    passes = 0
    while True:
        need = budget - nbytes
        if need <= 0:
            break
        covered = 1.0 - not_covered
        est_reject = counts["oversized_bytes"] / covered if covered > 0 else 0.0
        avail = max(need, total_bytes - nbytes - est_reject)
        last = passes >= 3
        p = 1.0 if (last or total_bytes <= budget) else min(1.0, OVERSAMPLE * need / avail)
        rng = random.Random(_lang_seed(seed, lang, f"{salt}:{passes}"))
        passes += 1
        with path.open("rb") as fh:
            for idx, line in enumerate(fh):
                if idx in seen_rows:
                    continue
                if p < 1.0 and rng.random() >= p:
                    continue
                line = line.strip()
                if not line:
                    continue
                seen_rows.add(idx)
                counts["rows_visited"] += 1
                row = json.loads(line)
                if row_filter is not None and not row_filter(row):
                    counts["rejected_filtered"] = counts.get("rejected_filtered", 0) + 1
                    continue
                doc, nb, reason = prepare_document(row, max_doc_bytes)
                if doc is None:
                    if reason == "oversized":
                        counts["rejected_oversized"] += 1
                        counts["oversized_bytes"] += nb
                    elif reason == "unencodable":
                        counts["rejected_unencodable"] += 1
                    else:
                        counts["rejected_empty"] += 1
                    continue
                counts["metadata_prefixed_rows"] += int(reason == "ok_metadata_prefix")
                docs.append(doc)
                if on_accept is not None:
                    on_accept(row)
                nbytes += nb
                if nbytes >= budget:
                    break
        not_covered *= 1.0 - p
        if p >= 1.0:
            break  # every row not yet seen was visited in this pass
    visited_bytes = nbytes + counts["oversized_bytes"]
    stats = {"docs": len(docs), "bytes": nbytes, "passes": passes, **counts,
             "oversized_byte_share": (counts["oversized_bytes"] / visited_bytes) if visited_bytes else 0.0,
             "underfilled": bool(nbytes < 0.97 * budget)}
    return docs, stats


def _split_snapshot(split_dir: Path) -> tuple[Path, dict[str, Any]]:
    manifest_path = split_dir / _bms.SPLIT_MANIFEST_NAME
    if not manifest_path.is_file():
        return split_dir, {}
    manifest = json.loads(manifest_path.read_bytes())
    return _bms.split_generation_dir(split_dir, manifest), manifest


def train_language_bytes(split_dir: Path, languages: Sequence[str]) -> dict[str, int]:
    """Per-language train bytes from ``split_manifest.json`` (falls back to the file size when absent)."""
    split_dir, manifest = _split_snapshot(split_dir)
    langs_meta = manifest.get("languages", {})
    out: dict[str, int] = {}
    for lang in languages:
        validate_language(lang)
        meta = langs_meta.get(lang) or {}
        out[lang] = int(meta.get("train_bytes") or (split_dir / "train" / f"{lang}.jsonl").stat().st_size)
    return out


def discover_languages(split_dir: Path) -> list[str]:
    manifest_path = split_dir / _bms.SPLIT_MANIFEST_NAME
    if manifest_path.is_file():
        langs = sorted(validate_language(lang) for lang in json.loads(manifest_path.read_bytes()).get("languages", {}))
        if langs:
            return langs
    return sorted(p.stem for p in (split_dir / "train").glob("*.jsonl"))


def build_training_sample(
    split_dir: Path, languages: Sequence[str], *, sample_bytes: int, alpha: float, min_lang_bytes: int,
    seed: int, max_doc_bytes: int,
) -> tuple[list[str], dict[str, Any]]:
    split_dir, _ = _split_snapshot(split_dir)
    train_bytes = train_language_bytes(split_dir, languages)
    budgets = plan_language_budgets(train_bytes, sample_bytes, alpha, min_lang_bytes)
    docs: list[str] = []
    per_lang: dict[str, Any] = {}
    for lang in languages:
        t0 = time.time()
        got, st = sample_language(
            split_dir / "train" / f"{lang}.jsonl", budgets[lang], train_bytes[lang],
            seed=seed, lang=lang, salt="train", max_doc_bytes=max_doc_bytes,
        )
        docs.extend(got)
        per_lang[lang] = {"train_bytes": train_bytes[lang], "budget_bytes": budgets[lang],
                          "sampled_bytes": st["bytes"], "sampled_docs": st["docs"],
                          **{k: st[k] for k in ("passes", "rows_visited", "rejected_empty", "rejected_unencodable",
                                                "rejected_oversized",
                                                "oversized_bytes", "oversized_byte_share", "metadata_prefixed_rows",
                                                "underfilled")}}
        log(f"[sample] {lang}: {st['bytes']:,}/{budgets[lang]:,} B in {st['docs']:,} docs, {st['passes']} pass(es) "
            f"({time.time() - t0:.1f}s)")
        if st["underfilled"]:
            log(f"[sample] WARNING {lang}: underfilled, {st['bytes']:,} < 97% of budget {budgets[lang]:,} "
                f"(oversized share {st['oversized_byte_share']:.1%})")
    templates = _ct._structural_tool_templates()
    template_bytes = sum(len(t.encode("utf-8")) for t in templates)
    docs.extend(templates)
    random.Random(seed).shuffle(docs)
    report = {
        "alpha": alpha, "sample_bytes_target": sample_bytes, "min_lang_bytes": min_lang_bytes,
        "max_doc_bytes": max_doc_bytes, "seed": seed, "per_language": per_lang,
        "templates": {"docs": len(templates), "bytes": template_bytes},
        "scope": f"training and held-out measurement cover documents <= max_doc_bytes ({max_doc_bytes}); the "
                 "per-language oversized_byte_share is the share of visited bytes excluded by that cap",
        "total_docs": len(docs),
        "total_code_bytes": sum(v["sampled_bytes"] for v in per_lang.values()) + template_bytes,
    }
    return docs, report


def load_eval_texts(split_dir: Path, languages: Sequence[str], eval_bytes: int, seed: int,
                    max_doc_bytes: int) -> dict[str, dict[str, Any]]:
    """Per-language held-out texts (same header/strip treatment) with their code byte counts."""
    split_dir, _ = _split_snapshot(split_dir)
    out: dict[str, dict[str, Any]] = {}
    for lang in languages:
        validate_language(lang)
        path = split_dir / "heldout" / f"{lang}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(f"no held-out data for language {lang!r}: {path} is missing")
        docs, st = sample_language(path, eval_bytes, path.stat().st_size, seed=seed, lang=lang, salt="heldout",
                                   max_doc_bytes=max_doc_bytes)
        if not docs:
            raise ValueError(f"held-out file for language {lang!r} yields 0 usable documents: {path}")
        out[lang] = {"texts": docs, "bytes": st["bytes"], "oversized_byte_share": st["oversized_byte_share"]}
        log(f"[eval-sample] {lang}: {st['bytes']:,} B in {st['docs']:,} docs")
    return out


# ---------------------------------------------------------------------------------------------------------------
# measurement and decision
# ---------------------------------------------------------------------------------------------------------------
def measure_language(raw_tok: Any, texts: list[str]) -> dict[str, Any]:
    """bytes/token, chars/token, whitespace share. Specials in text are literal (as the shard builder encodes)."""
    stats = _ct.measure_whitespace_and_density(raw_tok, texts)
    nbytes = sum(len(t.encode("utf-8")) for t in texts)
    toks = stats["tokens"]
    return {"docs": stats["files"], "bytes": nbytes, "chars": stats["chars"], "tokens": toks,
            "bytes_per_token": (nbytes / toks) if toks else 0.0, "chars_per_token": stats["chars_per_token"],
            "whitespace_share": stats["whitespace_share"]}


def measure_tokenizer(tokenizer_json: Path, eval_texts: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    from tokenizers import Tokenizer

    raw = Tokenizer.from_file(str(tokenizer_json))
    raw.encode_special_tokens = True  # literal, like encode_literal_batch
    return {lang: measure_language(raw, d["texts"]) for lang, d in eval_texts.items() if d["texts"]}


def load_reference_tokenizer(model: str = REFERENCE_MODEL) -> Path | None:
    """Local-cache-only lookup of the reference ``tokenizer.json``; ``None`` on any failure (never downloads)."""
    try:
        import huggingface_hub

        return Path(huggingface_hub.hf_hub_download(model, "tokenizer.json", local_files_only=True))
    except Exception:  # noqa: BLE001 - any cache miss / offline / missing package means "no reference"
        return None


def decide_vocab(per_language_bpt: dict[str, dict[str, float]], small: str, large: str,
                 min_median_gain: float) -> dict[str, Any]:
    """Pick ``large`` iff the median per-language gain bytes_per_token(large)/bytes_per_token(small) - 1 > threshold."""
    gains: dict[str, float] = {}
    missing = [lang for lang, by_tok in per_language_bpt.items()
               if not (by_tok.get(small, 0.0) > 0 and by_tok.get(large, 0.0) > 0)]
    if missing or not per_language_bpt:
        raise ValueError(f"languages without a positive bytes/token for both tokenizers: {missing or 'all (none given)'}")
    for lang, by_tok in per_language_bpt.items():
        gains[lang] = by_tok[large] / by_tok[small] - 1.0
    median = float(statistics.median(gains.values()))
    chosen = large if median > min_median_gain else small
    return {"chosen": chosen, "median_gain": median, "min_median_gain": min_median_gain,
            "rule": f"choose {large} iff median over languages of bytes_per_token({large})/bytes_per_token({small})-1 "
                    f"> {min_median_gain}",
            "small": small, "large": large, "per_language_gain": gains}


# ---------------------------------------------------------------------------------------------------------------
# checks
# ---------------------------------------------------------------------------------------------------------------
def check_tokenizer(out_dir: Path, fast: Any, eval_texts: dict[str, dict[str, Any]], seed: int,
                    round_trip_cases: int, pretokenizer: str = "gpt2") -> dict[str, Any]:
    """All acceptance checks; raises ``RuntimeError`` on any failure."""
    checks: dict[str, Any] = {}
    specials = _ct.build_special_tokens(_ct.CODE_NUM_SPECIAL_TOKENS)
    vocab = fast.get_vocab()
    bad = [(i, s, vocab.get(s)) for i, s in enumerate(specials) if vocab.get(s) != i]
    if bad:
        raise RuntimeError(f"special tokens not at ids 0..{len(specials) - 1}: {bad[:5]}")
    checks["specials_ids_0_39"] = True

    missing = tokenizer_missing_byte_symbols(fast)
    if missing:
        raise RuntimeError(f"tokenizer lacks {len(missing)} byte symbols")
    checks["byte_symbols_present"] = 256

    ordinary = fast.encode("def f(): pass", add_special_tokens=False)
    if fast.encode("def f(): pass", add_special_tokens=True) != ordinary:
        raise RuntimeError("file_sep tokenizer must not add an automatic <bos>")
    checks["bos_post_processor"] = False

    pool: list[str] = []
    crlf = 0
    for d in eval_texts.values():
        pool.extend(d["texts"][:ROUND_TRIP_DOCS_PER_LANG])
    crlf = sum(1 for t in pool if "\r\n" in t)
    round_trip = _ct.verify_round_trip(fast, pool, num_cases=round_trip_cases, seed=seed)
    # verify_round_trip raises on any mismatch; this guards against a result that reports failures instead.
    if round_trip.get("failed", 0) > 0 or round_trip.get("passed", 0) != round_trip.get("checked", -1):
        raise RuntimeError(f"round-trip failed: {round_trip}")
    checks["round_trip"] = {**round_trip, "pool_docs": len(pool), "pool_crlf_docs": crlf,
                            "pool_non_ascii_docs": sum(1 for t in pool if not t.isascii())}

    shard_tok = _bms.load_tokenizer(out_dir)
    sep_id = _bms.file_sep_token_id(shard_tok)
    if sep_id != formats.SPECIAL_TOKENS.index(formats.FILE_SEP):
        raise RuntimeError(f"{formats.FILE_SEP} id is {sep_id}")
    path = "src/dir/main.ps1"
    code = ("Write-Host 'hi'\r\n\tif ($x) { 1 }\r\n"
            f"{formats.FILE_SEP}{formats.EOS}{formats.IM_START}{formats.TOOL_RESPONSE_OPEN}\n")
    arr = _bms.encode_documents(shard_tok, [(path, code)], sep_id)[0].tolist()
    if arr[0] != sep_id or arr[-1] != formats.EOS_ID or sep_id in arr[1:-1]:
        raise RuntimeError(f"shard-style encoding of a file document is wrong: {arr[:4]}...{arr[-2:]}")
    if min(arr[1:-1]) < _ct.CODE_NUM_SPECIAL_TOKENS:
        raise RuntimeError("special-token look-alikes inside code were encoded as special ids (literal encoding broke)")
    if shard_tok.decode(arr[1:-1], skip_special_tokens=False) != f"{path}\n{code}":
        raise RuntimeError("shard-style document body does not round-trip")
    if shard_tok.encode(formats.FILE_SEP + "x", add_special_tokens=False)[0] != sep_id:
        raise RuntimeError(f"{formats.FILE_SEP} does not encode to a single id")
    checks["file_sep_single_id"] = sep_id
    checks["no_special_ids_in_body"] = True

    from orrery.export_gguf import _require_gpt2_bytelevel_components

    expected_pre = {"gpt2": "gpt-2", "llama3": "llama-bpe"}[pretokenizer]
    tok_data = json.loads((out_dir / "tokenizer.json").read_text(encoding="utf-8"))
    got_pre = _require_gpt2_bytelevel_components(tok_data)
    if got_pre != expected_pre:
        raise RuntimeError(f"GGUF pre-tokenizer name is {got_pre!r}, expected {expected_pre!r}")
    checks["gguf_pre"] = got_pre
    return checks


# ---------------------------------------------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------------------------------------------
def render_markdown(report: dict[str, Any]) -> str:
    dec = report["decision"]
    names = report["vocab_names"]
    ref = report.get("reference")
    head = ["language"] + [f"{n} B/tok" for n in names] + (["gain"] if dec else []) + ["qwen ref B/tok"]
    lines = [f"# Multi-language tokenizer report", "",
             f"Chosen: **{dec['chosen']}** (median gain {dec['median_gain']:+.4f}, threshold {dec['min_median_gain']})"
             if dec else f"Chosen: **{report['chosen']}**", "",
             "| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    for lang in report["languages"]:
        row = [lang]
        for n in names:
            m = report["tokenizers"][n]["per_language"].get(lang)
            row.append(f"{m['bytes_per_token']:.3f}" if m else "-")
        if dec:
            g = dec["per_language_gain"].get(lang)
            row.append(f"{g:+.2%}" if g is not None else "-")
        r = ref["per_language"].get(lang) if ref else None
        row.append(f"{r['bytes_per_token']:.3f}" if r else "-")
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------------------------------------------
def _sibling(path: Path, suffix: str) -> Path:
    return path.with_name(path.name + suffix)


def _recover_replace(out_dir: Path) -> None:
    """Undo a ``_replace_dir`` interrupted between moving the old tokenizer aside and installing the new one."""
    backup = _sibling(out_dir, ".bak")
    if backup.exists():
        if out_dir.exists():
            shutil.rmtree(backup)
        else:
            backup.rename(out_dir)


def _replace_dir(work_dir: Path, out_dir: Path) -> None:
    """Install ``work_dir`` as ``out_dir``; the previous ``out_dir`` is kept as ``.bak`` until the swap succeeded."""
    backup = _sibling(out_dir, ".bak")
    if backup.exists():
        shutil.rmtree(backup)
    had_old = out_dir.exists()
    if had_old:
        out_dir.rename(backup)
    try:
        work_dir.rename(out_dir)
    except BaseException:
        if had_old and not out_dir.exists():
            backup.rename(out_dir)
        raise
    if had_old:
        shutil.rmtree(backup, ignore_errors=True)


def run(args: argparse.Namespace) -> dict[str, Any]:
    split_dir, _ = _split_snapshot(Path(args.split_dir))
    out_root = Path(args.out_root)
    vocab_sizes = sorted({int(v) for v in args.vocab_sizes})
    if not vocab_sizes:
        raise ValueError("--vocab-sizes is empty")
    languages = [validate_language(x) for x in args.langs.split(",") if x] if args.langs else discover_languages(split_dir)
    pretok = args.pretokenizer
    out_dirs = {v: out_root / tokenizer_name(v, pretok) for v in vocab_sizes}
    if len({d.name for d in out_dirs.values()}) != len(out_dirs):
        raise ValueError("vocab sizes map to duplicate tokenizer names")
    for d in out_dirs.values():
        if d.exists() and not args.force:
            raise FileExistsError(f"{d} exists; pass --force to overwrite")
    report_path = Path(args.report) if args.report else out_root / REPORT_NAME

    t0 = time.time()
    docs, sample_report = build_training_sample(
        split_dir, languages, sample_bytes=args.sample_bytes, alpha=args.alpha, min_lang_bytes=args.min_lang_bytes,
        seed=args.seed, max_doc_bytes=args.max_doc_bytes)
    eval_texts = load_eval_texts(split_dir, languages, args.eval_bytes_per_lang, args.seed, args.max_doc_bytes)

    ref_path = load_reference_tokenizer(REFERENCE_MODEL)
    reference: dict[str, Any] | None = None
    if ref_path is not None:
        reference = {"model": REFERENCE_MODEL, "tokenizer_json": portable_path(ref_path, out_root),
                     "per_language": measure_tokenizer(ref_path, eval_texts)}
    else:
        log(f"[reference] {REFERENCE_MODEL} not in local HF cache; reference = null")

    tokenizers: dict[str, Any] = {}
    for v in vocab_sizes:
        out_dir = out_dirs[v]
        # Train, check and write the manifest into a sibling directory; an existing (possibly SHA-pinned) tokenizer
        # is only replaced after every check passed, and a failure or Ctrl-C removes only the sibling.
        work_dir = _sibling(out_dir, ".tmp")
        _recover_replace(out_dir)
        shutil.rmtree(work_dir, ignore_errors=True)
        log(f"[train] {out_dir.name} vocab={v} pretokenizer={pretok} on {len(docs):,} docs")
        t1 = time.time()
        try:
            fast = _ct.train_code_tokenizer(work_dir, docs, vocab_size=v, pretokenizer=pretok)
            # These newly built tokenizers serve file_sep-opened shards. Persist the format
            # so train_lm can distinguish them from old tokenizers missing their BOS processor.
            fast.backend_tokenizer.post_processor = None
            fast.init_kwargs["document_format"] = "<|file_sep|>{path}\n{code}<eos>"
            fast.save_pretrained(work_dir)
            log(f"[train] {out_dir.name} done in {time.time() - t1:.0f}s; running checks")
            per_lang = measure_tokenizer(work_dir / "tokenizer.json", eval_texts)
            checks = check_tokenizer(work_dir, fast, eval_texts, args.seed, args.round_trip_cases, pretok)
        except BaseException:
            shutil.rmtree(work_dir, ignore_errors=True)  # no partial dir: a rerun does not need --force
            raise
        bpts = [m["bytes_per_token"] for m in per_lang.values()]
        tot_b = sum(m["bytes"] for m in per_lang.values())
        tot_t = sum(m["tokens"] for m in per_lang.values())
        entry = {
            "name": out_dir.name, "dir": portable_path(out_dir, out_root), "pretokenizer": pretok, "vocab_size": len(fast),
            "tokenizer_json_sha256": compute_file_sha256(work_dir / "tokenizer.json"),
            "mean_bytes_per_token": statistics.fmean(bpts) if bpts else 0.0,
            "pooled_bytes_per_token": (tot_b / tot_t) if tot_t else 0.0,
            "per_language": per_lang, "checks": checks,
        }
        tokenizers[out_dir.name] = entry
        manifest = {"schema_version": 1, "tokenizer_name": out_dir.name, "pretokenizer": pretok, "vocab_size": entry["vocab_size"],
                    "tokenizer_json_sha256": entry["tokenizer_json_sha256"],
                    "special_tokens": _ct.build_special_tokens(_ct.CODE_NUM_SPECIAL_TOKENS),
                    "sample_report": sample_report, "checks": checks,
                    "mean_bytes_per_token": entry["mean_bytes_per_token"]}
        try:
            (work_dir / TOKENIZER_MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            _replace_dir(work_dir, out_dir)
        except BaseException:
            shutil.rmtree(work_dir, ignore_errors=True)
            raise

    names = [tokenizer_name(v, pretok) for v in vocab_sizes]
    decision: dict[str, Any] | None = None
    if len(names) >= 2:
        small, large = names[0], names[-1]
        bpt = {lang: {n: tokenizers[n]["per_language"][lang]["bytes_per_token"]
                      for n in (small, large) if lang in tokenizers[n]["per_language"]}
               for lang in languages}
        decision = decide_vocab(bpt, small, large, args.min_median_gain)
        chosen = decision["chosen"]
    else:
        chosen = names[0]
    report = {
        "schema_version": 1, "created_unix": int(time.time()), "wall_seconds": round(time.time() - t0, 1),
        "split_dir": portable_path(split_dir, out_root), "languages": languages, "vocab_names": names,
        "pretokenizer": pretok,
        "params": {"vocab_sizes": vocab_sizes, "eval_bytes_per_lang": args.eval_bytes_per_lang,
                   "round_trip_cases": args.round_trip_cases},
        "sample": sample_report, "tokenizers": tokenizers, "reference": reference,
        "decision": decision, "chosen": chosen,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report_path.with_suffix(".md").write_text(render_markdown(report), encoding="utf-8")
    log(f"[done] chosen={chosen}; report {report_path}")
    return report


def summarize(report: dict[str, Any]) -> dict[str, Any]:
    dec = report["decision"]
    return {
        "chosen": report["chosen"],
        "median_gain": dec["median_gain"] if dec else None,
        "mean_bytes_per_token": {n: t["mean_bytes_per_token"] for n, t in report["tokenizers"].items()},
        "round_trip": {n: {k: t["checks"]["round_trip"][k] for k in ("checked", "passed", "failed")}
                       for n, t in report["tokenizers"].items()},
        "reference": None if report["reference"] is None else report["reference"]["model"],
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the Orrery multi-language BPE tokenizer(s); choose 32k vs 48k.")
    p.add_argument("--split-dir", type=Path, default=WORK_DEFAULT / "orrery-zero" / "corpus_ml" / "split")
    p.add_argument("--out-root", type=Path, default=WORK_DEFAULT / "orrery-zero" / "tokenizer")
    p.add_argument("--report", type=Path, default=None, help=f"default: <out-root>/{REPORT_NAME}")
    p.add_argument("--langs", type=str, default="", help="comma list; default: all languages in the split manifest")
    p.add_argument("--vocab-sizes", type=int, nargs="+", default=list(DEFAULT_VOCAB_SIZES))
    p.add_argument("--sample-bytes", type=int, default=DEFAULT_SAMPLE_BYTES)
    p.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    p.add_argument("--min-lang-bytes", type=int, default=DEFAULT_MIN_LANG_BYTES)
    p.add_argument("--eval-bytes-per-lang", type=int, default=DEFAULT_EVAL_BYTES)
    p.add_argument("--min-median-gain", type=float, default=DEFAULT_MIN_MEDIAN_GAIN)
    p.add_argument("--pretokenizer", choices=("gpt2", "llama3"), default="llama3",
                   help="gpt2 -> tok{N}k_ml_v1 (ggml.pre gpt-2); llama3 -> tok{N}k_ml_v2 (ggml.pre llama-bpe)")
    p.add_argument("--max-doc-bytes", type=int, default=DEFAULT_MAX_DOC_BYTES,
                   help="documents with more code bytes than this are skipped (train sample and held-out)")
    p.add_argument("--round-trip-cases", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--force", action="store_true", help="overwrite existing tokenizer directories")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.round_trip_cases < 10_000:
        raise SystemExit("--round-trip-cases must be >= 10000")
    report = run(args)
    print(json.dumps(summarize(report), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
