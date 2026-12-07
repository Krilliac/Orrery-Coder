"""Compare ``tok32k_mix_v3`` with ``tok32k_ml_v2r1`` on every family's held-out slice (lane V5-E).

For each tokenizer and each family of the sample's ``eval/<family>.jsonl`` (every document, encoded literally as the
shard writer does: ``encode_literal_batch``, no special tokens added or recognised):

* fertility: UTF-8 bytes / token and chars / token; tokens per document (mean, median);
* byte-exact round trip: ``decode(encode(x)) == x`` for every document (failures counted, first examples kept);
* byte-length table: ``bpb.check_byte_length_table`` on its standard texts, plus, for every held-out document, the sum
  of ``bpb.build_byte_length_table`` over its ids equals its UTF-8 length;
* under-trained tokens: a histogram of every id over the whole held-out encode; ordinary ids (>= 40) seen zero times,
  and ids seen at most ``max(1, floor(tokens * per_million / 1e6))`` times, with examples (id, byte-level token,
  decoded text);
* special tokens: ``added_tokens`` (id, content, flags), the special-token keys of ``tokenizer_config.json`` and
  "no automatic <bos>" compared between the two tokenizers (and against the v2r1 template file when given).

Output: ``TOKENIZER-V3-REPORT.json`` and ``TOKENIZER-V3-REPORT.md`` in ``--out-dir``. Exit 0 when the candidate passes
every check (round trip on all documents, byte-length table, specials equal), 1 otherwise (the report is written either
way). Memory: one batch of documents and ids at a time plus one int64 histogram per tokenizer and the per-document
token counts. Thread affinity: single Python thread; ``--threads`` caps the ``tokenizers`` pool.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence

_FACTORY = Path(__file__).resolve().parent.parent
_REPO = _FACTORY.parent.parent
for _p in (str(_FACTORY), str(_REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from v5 import tok_sample as ts  # noqa: E402

SCHEMA = "orrery-tokenizer-v3-report-v1"
REPORT_NAME = "TOKENIZER-V3-REPORT"
NUM_SPECIAL = 40
BATCH_DOCS = 256
DEFAULT_PER_MILLION = 0.1
DEFAULT_MAX_EXAMPLES = 40
MAX_FAIL_EXAMPLES = 5
SPECIAL_CONFIG_KEYS = ("add_bos_token", "bos_token", "eos_token", "pad_token", "unk_token")


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def load_tokenizer(tokenizer_dir: Path) -> Any:
    from transformers import PreTrainedTokenizerFast
    return PreTrainedTokenizerFast.from_pretrained(str(tokenizer_dir), local_files_only=True)


def special_table(tokenizer_dir: Path) -> dict[str, Any]:
    tok = json.loads((Path(tokenizer_dir) / "tokenizer.json").read_text(encoding="utf-8"))
    cfg = json.loads((Path(tokenizer_dir) / "tokenizer_config.json").read_text(encoding="utf-8"))
    return {"added_tokens": tok.get("added_tokens") or [],
            "config": {k: cfg.get(k) for k in SPECIAL_CONFIG_KEYS},
            "post_processor": tok.get("post_processor")}


def compare_specials(candidate: dict[str, Any], reference: dict[str, Any]) -> dict[str, Any]:
    """Equality of the special-token tables; ``mismatches`` lists every difference."""
    mismatches: list[str] = []
    cand = {t["id"]: t for t in candidate["added_tokens"]}
    ref = {t["id"]: t for t in reference["added_tokens"]}
    for tid in sorted(set(cand) | set(ref)):
        if cand.get(tid) != ref.get(tid):
            mismatches.append(f"id {tid}: candidate {cand.get(tid)}, reference {ref.get(tid)}")
    for key in SPECIAL_CONFIG_KEYS:
        if candidate["config"].get(key) != reference["config"].get(key):
            mismatches.append(f"tokenizer_config.{key}: candidate {candidate['config'].get(key)!r}, "
                              f"reference {reference['config'].get(key)!r}")
    if candidate.get("post_processor") != reference.get("post_processor"):
        mismatches.append("post_processor differs")
    return {"equal": not mismatches, "mismatches": mismatches[:50], "count": len(candidate["added_tokens"]),
            "ids": {t["content"]: t["id"] for t in candidate["added_tokens"]}}


def adds_bos(tok: Any) -> bool:
    return tok.encode("hello world", add_special_tokens=True) != tok.encode("hello world", add_special_tokens=False)


def _batches(path: Path, size: int = BATCH_DOCS) -> Iterator[list[str]]:
    batch: list[str] = []
    for text in ts.iter_sample_texts(path):
        batch.append(text)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


def measure(tok: Any, sample_dir: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    """Every metric that needs the encodings, for one tokenizer."""
    import numpy as np
    from orrery import bpb
    from orrery.document_prompts import encode_literal_batch

    table_t = bpb.build_byte_length_table(tok)
    table = table_t.numpy()
    try:
        bpb.check_byte_length_table(tok, table_t)
        table_check: dict[str, Any] = {"passed": True, "error": None}
    except ValueError as exc:
        table_check = {"passed": False, "error": str(exc)[:500]}
    size = max(len(tok), len(table))
    hist = np.zeros(size, dtype=np.int64)
    backend = tok.backend_tokenizer
    per_family: dict[str, Any] = {}
    rt = {"docs": 0, "passed": 0, "failed": 0, "examples": []}
    bt = {"docs": 0, "mismatches": 0, "examples": []}
    for fam in sorted(manifest["families"]):
        info = manifest["families"][fam]["files"]["eval"]
        if not info["sha256"]:
            continue
        docs = nbytes = chars = tokens = 0
        lengths: list[int] = []
        for texts in _batches(ts.manifest_file(sample_dir, fam, "eval", info)):
            ids_list = encode_literal_batch(tok, texts)
            decoded = backend.decode_batch(ids_list, skip_special_tokens=False)
            flat = [i for ids in ids_list for i in ids]
            if flat:  # one histogram update per batch (ids are always < len(tok) <= size)
                hist += np.bincount(np.asarray(flat, dtype=np.int64), minlength=size)[:size]
            for text, ids, back in zip(texts, ids_list, decoded):
                b = len(text.encode("utf-8"))
                n = len(ids)
                docs += 1
                nbytes += b
                chars += len(text)
                tokens += n
                lengths.append(n)
                arr = np.asarray(ids, dtype=np.int64)
                rt["docs"] += 1
                if back == text:
                    rt["passed"] += 1
                else:
                    rt["failed"] += 1
                    if len(rt["examples"]) < MAX_FAIL_EXAMPLES:
                        at = next((i for i, (x, y) in enumerate(zip(text, back)) if x != y), min(len(text), len(back)))
                        rt["examples"].append({"family": fam, "first_diff_char": at,
                                               "expected": text[max(0, at - 40):at + 40],
                                               "decoded": back[max(0, at - 40):at + 40]})
                bt["docs"] += 1
                got = int(table[arr].sum()) if n else 0
                if got != b:
                    bt["mismatches"] += 1
                    if len(bt["examples"]) < MAX_FAIL_EXAMPLES:
                        bt["examples"].append({"family": fam, "table_bytes": got, "utf8_bytes": b})
        per_family[fam] = {
            "docs": docs, "bytes": nbytes, "chars": chars, "tokens": tokens,
            "bytes_per_token": nbytes / tokens if tokens else 0.0,
            "chars_per_token": chars / tokens if tokens else 0.0,
            "tokens_per_doc_mean": tokens / docs if docs else 0.0,
            "tokens_per_doc_median": float(statistics.median(lengths)) if lengths else 0.0,
        }
    tot_b = sum(v["bytes"] for v in per_family.values())
    tot_t = sum(v["tokens"] for v in per_family.values())
    return {"byte_length_table_check": table_check, "byte_table_doc_check": bt, "round_trip": rt,
            "per_family": per_family, "histogram": hist,
            "pooled": {"bytes": tot_b, "tokens": tot_t, "bytes_per_token": tot_b / tot_t if tot_t else 0.0,
                       "mean_family_bytes_per_token":
                           statistics.fmean(v["bytes_per_token"] for v in per_family.values()) if per_family else 0.0}}


def under_trained(tok: Any, hist: Any, per_million: float, max_examples: int) -> dict[str, Any]:
    """Ordinary ids (>= 40) never or almost never produced by the held-out encode.

    Counts cover every ordinary id; they are also split into the 256 single-byte alphabet symbols (a byte that never
    occurs in UTF-8 text, such as 0xC0 or 0xF5-0xFF, is never produced and is expected) and merged tokens (the
    under-trained candidates proper). ``zero_examples`` / ``near_zero_examples`` list merged tokens."""
    import numpy as np

    total = int(hist.sum())
    threshold = max(1, int(total * per_million / 1e6))
    backend = tok.backend_tokenizer
    ordinary = np.arange(NUM_SPECIAL, len(hist))
    counts = hist[NUM_SPECIAL:]
    is_byte = np.array([len(backend.id_to_token(int(i)) or "") == 1 for i in ordinary], dtype=bool)
    zero_m, near_m = (counts == 0), (counts > 0) & (counts <= threshold)

    def ex(ids: Any) -> list[dict[str, Any]]:
        out = []
        for tid in ids[:max_examples].tolist():
            out.append({"id": int(tid), "token": backend.id_to_token(int(tid)),
                        "decoded": backend.decode([int(tid)], skip_special_tokens=False), "count": int(hist[tid])})
        return out

    n_zero, n_near = int(zero_m.sum()), int(near_m.sum())
    return {"held_out_tokens": total, "ordinary_vocab": int(len(ordinary)), "near_zero_max_count": threshold,
            "near_zero_rule": f"count <= max(1, floor(held_out_tokens * {per_million} / 1e6))",
            "zero_count": n_zero, "near_zero_count": n_near, "zero_or_near_zero_count": n_zero + n_near,
            "zero_share_of_ordinary_vocab": float(n_zero / len(ordinary)) if len(ordinary) else 0.0,
            "byte_symbols": int(is_byte.sum()), "zero_byte_symbols": int((zero_m & is_byte).sum()),
            "merged_tokens": int((~is_byte).sum()), "zero_merged": int((zero_m & ~is_byte).sum()),
            "near_zero_merged": int((near_m & ~is_byte).sum()),
            "zero_examples": ex(ordinary[zero_m & ~is_byte]), "near_zero_examples": ex(ordinary[near_m & ~is_byte]),
            "zero_byte_examples": ex(ordinary[zero_m & is_byte])}


def build_report(sample_dir: Path, candidate_dir: Path, baseline_dir: Path, *, per_million: float = DEFAULT_PER_MILLION,
                 max_examples: int = DEFAULT_MAX_EXAMPLES, template_path: Optional[Path] = None) -> dict[str, Any]:
    manifest, manifest_sha = ts.load_manifest(sample_dir)
    ts.verify_sample_files(sample_dir, manifest, splits=("eval",))
    root = Path(sample_dir)
    out: dict[str, Any] = {"schema": SCHEMA, "sample_manifest_sha256": manifest_sha,
                           "families": sorted(f for f in manifest["families"]
                                              if manifest["families"][f]["files"]["eval"]["sha256"]),
                           "eval_slices": {f: {k: e[k] for k in ("eval_bytes", "eval_chars", "eval_docs",
                                                                  "eval_underfilled")}
                                           for f, e in sorted(manifest["families"].items())},
                           "params": {"near_zero_per_million": per_million, "max_examples": max_examples,
                                      "encoding": "encode_literal_batch (no specials added or recognised)"},
                           "tokenizers": {}}
    labels = {"candidate": Path(candidate_dir).name, "baseline": Path(baseline_dir).name}
    if labels["candidate"] == labels["baseline"]:
        labels = {"candidate": labels["candidate"] + " (candidate)", "baseline": labels["baseline"] + " (baseline)"}
    out["labels"] = labels
    for role, d in (("candidate", candidate_dir), ("baseline", baseline_dir)):
        log(f"[report] measuring {labels[role]}")
        tok = load_tokenizer(Path(d))
        m = measure(tok, root, manifest)
        hist = m.pop("histogram")
        out["tokenizers"][labels[role]] = {
            "role": role, "dir": ts.portable_path(Path(d), root),
            "tokenizer_json_sha256": ts.file_sha256(Path(d) / "tokenizer.json"), "vocab_size": len(tok),
            "adds_bos": adds_bos(tok), **m, "under_trained": under_trained(tok, hist, per_million, max_examples)}
    cand, base = (out["tokenizers"][labels[r]] for r in ("candidate", "baseline"))
    specials = {"vs_baseline": compare_specials(special_table(Path(candidate_dir)), special_table(Path(baseline_dir)))}
    if template_path is not None:
        tpl = json.loads(Path(template_path).read_text(encoding="utf-8"))
        ref = {"added_tokens": tpl["added_tokens"], "config": tpl["tokenizer_config"],
               "post_processor": tpl.get("post_processor")}
        specials["vs_template"] = compare_specials(special_table(Path(candidate_dir)), ref)
    out["specials"] = specials
    out["comparison"] = {
        fam: {"candidate_bytes_per_token": cand["per_family"][fam]["bytes_per_token"],
              "baseline_bytes_per_token": base["per_family"][fam]["bytes_per_token"],
              "gain": (cand["per_family"][fam]["bytes_per_token"] / base["per_family"][fam]["bytes_per_token"] - 1.0)
              if base["per_family"][fam]["bytes_per_token"] else None,
              "candidate_tokens_per_doc": cand["per_family"][fam]["tokens_per_doc_mean"],
              "baseline_tokens_per_doc": base["per_family"][fam]["tokens_per_doc_mean"]}
        for fam in out["families"]}
    checks = {
        "round_trip_all_docs": cand["round_trip"]["failed"] == 0 and cand["round_trip"]["docs"] > 0,
        "byte_length_table": cand["byte_length_table_check"]["passed"] and cand["byte_table_doc_check"]["mismatches"] == 0,
        "specials_equal_baseline": specials["vs_baseline"]["equal"],
        "specials_equal_template": specials.get("vs_template", {"equal": True})["equal"],
        "no_auto_bos": not cand["adds_bos"],
    }
    out["checks"] = checks
    out["passed"] = all(checks.values())
    return out


def render_markdown(r: dict[str, Any]) -> str:
    c_lab, b_lab = r["labels"]["candidate"], r["labels"]["baseline"]
    cand, base = r["tokenizers"][c_lab], r["tokenizers"][b_lab]
    lines = [f"# Tokenizer report: {c_lab} vs {b_lab}", "",
             f"Sample manifest sha256 `{r['sample_manifest_sha256']}`. Encoding: {r['params']['encoding']}.", "",
             f"Overall: **{'PASS' if r['passed'] else 'FAIL'}** "
             + ", ".join(f"{k}={'ok' if v else 'FAIL'}" for k, v in r["checks"].items()), "",
             "## Fertility on the held-out slices (UTF-8 bytes per token; higher is better)", "",
             f"| family | eval docs | eval MB | {b_lab} B/tok | {c_lab} B/tok | gain | {b_lab} tok/doc | "
             f"{c_lab} tok/doc |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for fam in r["families"]:
        cmp_ = r["comparison"][fam]
        ev = r["eval_slices"][fam]
        gain = f"{cmp_['gain']:+.1%}" if cmp_["gain"] is not None else "-"
        lines.append(f"| {fam} | {ev['eval_docs']:,} | {ev['eval_bytes'] / 1e6:.2f} | "
                     f"{cmp_['baseline_bytes_per_token']:.3f} | {cmp_['candidate_bytes_per_token']:.3f} | {gain} | "
                     f"{cmp_['baseline_tokens_per_doc']:.0f} | {cmp_['candidate_tokens_per_doc']:.0f} |")
    lines.append(f"| pooled | | | {base['pooled']['bytes_per_token']:.3f} | {cand['pooled']['bytes_per_token']:.3f} | "
                 f"{cand['pooled']['bytes_per_token'] / base['pooled']['bytes_per_token'] - 1.0:+.1%} | | |"
                 if base["pooled"]["bytes_per_token"] else "| pooled | | | - | - | - | | |")
    lines += ["", "## Checks", "", "| check | " + " | ".join((b_lab, c_lab)) + " |", "|---|---|---|"]

    def both(fn: Any) -> str:
        return " | ".join(fn(t) for t in (base, cand))

    lines.append("| round trip (all held-out docs) | " + both(
        lambda t: f"{t['round_trip']['passed']:,}/{t['round_trip']['docs']:,}") + " |")
    lines.append("| check_byte_length_table | " + both(
        lambda t: "pass" if t["byte_length_table_check"]["passed"] else "FAIL") + " |")
    lines.append("| byte table sum == UTF-8 bytes (per doc) | " + both(
        lambda t: f"{t['byte_table_doc_check']['docs'] - t['byte_table_doc_check']['mismatches']:,}/"
                  f"{t['byte_table_doc_check']['docs']:,}") + " |")
    lines.append("| automatic <bos> | " + both(lambda t: "yes" if t["adds_bos"] else "no") + " |")
    lines.append("| vocab size | " + both(lambda t: f"{t['vocab_size']:,}") + " |")
    sp = r["specials"]["vs_baseline"]
    lines += ["", f"Special tokens vs {b_lab}: **{'identical' if sp['equal'] else 'DIFFERENT'}** "
                  f"({sp['count']} added tokens)."]
    if "vs_template" in r["specials"]:
        lines.append(f"Special tokens vs the v2r1 template file: "
                     f"**{'identical' if r['specials']['vs_template']['equal'] else 'DIFFERENT'}**.")
    for m in sp["mismatches"][:10]:
        lines.append(f"- {m}")
    lines += ["", "## Under-trained token check (held-out frequency)", ""]
    for lab, t in ((b_lab, base), (c_lab, cand)):
        u = t["under_trained"]
        lines.append(f"- {lab}: {u['held_out_tokens']:,} held-out tokens; ordinary ids never seen: "
                     f"{u['zero_count']:,} ({u['zero_share_of_ordinary_vocab']:.1%} of {u['ordinary_vocab']:,}; "
                     f"{u['zero_merged']:,} merged tokens + {u['zero_byte_symbols']} byte symbols); "
                     f"merged tokens seen 1..{u['near_zero_max_count']} times: {u['near_zero_merged']:,}")
    u = cand["under_trained"]
    if u["zero_examples"]:
        lines += ["", f"{c_lab} merged tokens never seen (id: decoded):", ""]
        lines.append(", ".join(f"{e['id']}: {json.dumps(e['decoded'], ensure_ascii=True)}"
                               for e in u["zero_examples"][:20]))
    if cand["round_trip"]["examples"]:
        lines += ["", "Round-trip failures (first examples):", ""]
        for e in cand["round_trip"]["examples"]:
            lines.append(f"- {e['family']} at char {e['first_diff_char']}: expected "
                         f"{json.dumps(e['expected'], ensure_ascii=True)}, got {json.dumps(e['decoded'], ensure_ascii=True)}")
    return "\n".join(lines) + "\n"


def write_report(report: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jpath, mpath = out_dir / f"{REPORT_NAME}.json", out_dir / f"{REPORT_NAME}.md"
    jpath.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8", newline="\n")
    mpath.write_text(render_markdown(report), encoding="utf-8", newline="\n")
    return jpath, mpath


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    root = os.environ.get("ORRERY_DATA_ROOT")
    p = argparse.ArgumentParser(description="Compare tok32k_mix_v3 with tok32k_ml_v2r1 on the held-out slices.")
    p.add_argument("--sample-dir", type=Path, required=True)
    p.add_argument("--tokenizer-dir", type=Path, default=Path(root) / "tok32k_mix_v3" if root else None)
    p.add_argument("--baseline-dir", type=Path, default=Path(root) / "tok32k_ml_v2r1" if root else None)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--template", type=Path, default=Path(__file__).resolve().parent / "config" / "tok32k_ml_v2r1_specials.json")
    p.add_argument("--near-zero-per-million", type=float, default=DEFAULT_PER_MILLION)
    p.add_argument("--max-examples", type=int, default=DEFAULT_MAX_EXAMPLES)
    p.add_argument("--threads", type=int, default=None, help="cap the tokenizers thread pool (RAYON_NUM_THREADS)")
    a = p.parse_args(argv)
    if a.tokenizer_dir is None or a.baseline_dir is None:
        p.error("--tokenizer-dir and --baseline-dir are required when ORRERY_DATA_ROOT is not set")
    return a


def main(argv: Optional[Sequence[str]] = None) -> int:
    a = _parse_args(argv)
    if a.threads:
        os.environ["RAYON_NUM_THREADS"] = str(a.threads)
    try:
        report = build_report(a.sample_dir, a.tokenizer_dir, a.baseline_dir, per_million=a.near_zero_per_million,
                              max_examples=a.max_examples, template_path=a.template)
    except ts.SampleError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    jpath, mpath = write_report(report, a.out_dir)
    print(json.dumps({"passed": report["passed"], "checks": report["checks"], "json": str(jpath), "md": str(mpath),
                      "comparison": report["comparison"]}, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
