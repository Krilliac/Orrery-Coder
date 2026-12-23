"""Merge, cross-judge filter, sanitize, deduplicate, and decontaminate Stage 3 teacher SFT & DPO packs.

Path-portable CLI (no hardcoded machine paths). Applies:
  1. Drops every SFT row marked FAIL (or score <= 2) by a cross-model critic JSONL,
     and drops corresponding DPO pairs whose normalized prompt matches a dropped review/systems row.
  2. Drops any SFT/DPO row with meta-prompt echo leaks ("Generate ONE", "Return STRICT", "variant #").
  3. Strips inline ``# BUG:`` / ``// BUG:`` answer-leaking comments from code-review user prompts.
  4. Deduplicates SFT by exact rendered text SHA-256 and DPO by (prompt, chosen) SHA-256,
     preserving 100% of original static validation prompts strictly in ``val`` and enforcing
     strict prompt-level disjointness between train and val.
  5. Optional 24-suite canonical 13-gram decontamination on the merged DPO train/val splits
     via ``prepare_stage2_annealing.load_eval_fingerprints``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

META_LEAK_SUBSTRS = ("Generate ONE", "Return STRICT", "variant #")
BUG_COMMENT_LINE_RE = re.compile(r"^[ \t]*(?:#|//)\s*BUG\b[^\n]*\n?", re.I | re.M)
BUG_COMMENT_INLINE_RE = re.compile(r"[ \t]*(?:#|//)\s*BUG\b[^\n]*", re.I)
REVIEW_CATS = frozenset({"code_review_subtle_bugs", "advanced_code_review_pairs"})


def norm_key(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip())


def prompt_disjoint_key(s: str) -> str:
    """Case-insensitive whitespace-normalized prompt key matching orrery.posttrain_code._prompt_key."""
    return " ".join(s.lower().split())


def has_meta_leak(text: str) -> bool:
    return any(m in text for m in META_LEAK_SUBSTRS)


def strip_bug_hints(text: str) -> tuple[str, bool]:
    cleaned = BUG_COMMENT_LINE_RE.sub("", text)
    cleaned = BUG_COMMENT_INLINE_RE.sub("", cleaned)
    return cleaned, (cleaned != text)


def load_failed_ids(judge_files: Sequence[Path]) -> tuple[set[str], Counter[tuple[str, str, str]]]:
    failed: set[str] = set()
    counts: Counter[tuple[str, str, str]] = Counter()
    for jf in judge_files:
        if not jf.is_file():
            continue
        with jf.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                vd = str(r.get("verdict") or "").upper()
                sc = int(r.get("score") or 0)
                counts[(jf.name, str(r.get("category") or ""), vd)] += 1
                if vd == "FAIL" or (0 < sc <= 2):
                    failed.add(str(r["id"]))
    return failed, counts


def extract_user_prompt_from_segments(segs: Sequence[dict[str, Any]]) -> str:
    chunks: list[str] = []
    in_user = False
    for s in segs:
        t = str(s.get("text", ""))
        if not s.get("supervised"):
            if t == "user\n":
                in_user = True
                continue
            if s.get("special_id") == 5:
                in_user = False
                continue
            if in_user and t:
                chunks.append(t)
    return "".join(chunks).strip()


def merge_and_clean(
    *,
    sft_inputs: Sequence[Path],
    judge_files: Sequence[Path],
    static_dpo_train: Path | None,
    static_dpo_val: Path | None,
    teacher_dpo_files: Sequence[Path],
    out_dir: Path,
    eval_paths: Sequence[Path] = (),
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    failed_ids, judge_counts = load_failed_ids(judge_files)
    failed_prompts: set[str] = set()
    sft_out: list[dict[str, Any]] = []
    seen_sft_hashes: set[str] = set()
    stats: Counter[str] = Counter()
    kept_by_cat: Counter[str] = Counter()

    for sf in sft_inputs:
        if not sf.is_file():
            continue
        with sf.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                meta = r.get("meta") or {}
                doc_id = str(meta.get("doc_id") or "")
                cat = str(meta.get("category") or "")
                user_raw = extract_user_prompt_from_segments(r["segments"])

                if doc_id and doc_id in failed_ids:
                    stats[f"sft_drop_judge_fail:{cat}"] += 1
                    if user_raw:
                        failed_prompts.add(norm_key(user_raw))
                    continue

                non_sup = "".join(str(s.get("text", "")) for s in r["segments"] if not s.get("supervised"))
                if has_meta_leak(non_sup):
                    stats[f"sft_drop_meta_leak:{cat}"] += 1
                    if user_raw:
                        failed_prompts.add(norm_key(user_raw))
                    continue

                if cat in REVIEW_CATS:
                    hint_stripped = False
                    for s in r["segments"]:
                        if not s.get("supervised") and s.get("text"):
                            new_t, changed = strip_bug_hints(str(s["text"]))
                            if changed:
                                s["text"] = new_t
                                hint_stripped = True
                    if hint_stripped:
                        stats[f"sft_stripped_bug_hint:{cat}"] += 1

                sig_parts = [
                    f"<ID:{s['special_id']}>" if "special_id" in s else str(s.get("text", ""))
                    for s in r["segments"]
                ]
                h = hashlib.sha256("".join(sig_parts).encode("utf-8")).hexdigest()
                if h in seen_sft_hashes:
                    stats["sft_drop_duplicate"] += 1
                    continue
                seen_sft_hashes.add(h)
                sft_out.append(r)
                kept_by_cat[cat] += 1

    sft_path = out_dir / "merged_clean_sft_segments.jsonl"
    with sft_path.open("w", encoding="utf-8", newline="\n") as f:
        for r in sft_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    static_val_prompts: set[str] = set()
    dpo_val: list[dict[str, Any]] = []
    dpo_train: list[dict[str, Any]] = []
    seen_dpo_pairs: set[str] = set()
    dpo_by_cat: Counter[str] = Counter()

    def add_dpo(row: dict[str, Any], force_split: str | None = None, is_teacher: bool = False) -> None:
        prompt = str(row.get("prompt") or "").strip()
        chosen = str(row.get("chosen") or "").strip()
        rejected = str(row.get("rejected") or "").strip()
        cat = str(row.get("category") or "unknown")
        if not prompt or not chosen or not rejected or chosen == rejected:
            stats["dpo_drop_empty_or_equal"] += 1
            return
        pk = norm_key(prompt)
        doc_id = str(row.get("doc_id") or "")
        if is_teacher:
            if (doc_id and doc_id in failed_ids) or pk in failed_prompts:
                stats[f"dpo_drop_judge_fail:{cat}"] += 1
                return
            if has_meta_leak(prompt):
                stats[f"dpo_drop_meta_leak:{cat}"] += 1
                return
            if "review" in cat:
                cleaned_p, changed = strip_bug_hints(prompt)
                if changed:
                    prompt = cleaned_p
                    pk = norm_key(prompt)
                    stats[f"dpo_stripped_bug_hint:{cat}"] += 1

        pair_hash = hashlib.sha256((pk + "\x00" + norm_key(chosen)).encode("utf-8")).hexdigest()
        if pair_hash in seen_dpo_pairs:
            stats["dpo_drop_duplicate"] += 1
            return
        seen_dpo_pairs.add(pair_hash)

        clean_row = {"prompt": prompt, "chosen": chosen, "rejected": rejected, "category": cat}
        if force_split == "val" or prompt_disjoint_key(prompt) in static_val_prompts:
            dpo_val.append(clean_row)
            dpo_by_cat[f"val:{cat}"] += 1
        elif force_split == "train":
            dpo_train.append(clean_row)
            dpo_by_cat[f"train:{cat}"] += 1
        else:
            hv = int(hashlib.sha256(prompt_disjoint_key(prompt).encode("utf-8")).hexdigest()[:8], 16) % 100
            if hv < 5:
                dpo_val.append(clean_row)
                dpo_by_cat[f"val:{cat}"] += 1
            else:
                dpo_train.append(clean_row)
                dpo_by_cat[f"train:{cat}"] += 1

    if static_dpo_val and static_dpo_val.is_file():
        with static_dpo_val.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    static_val_prompts.add(prompt_disjoint_key(str(r.get("prompt") or "")))
                    add_dpo(r, force_split="val", is_teacher=False)

    if static_dpo_train and static_dpo_train.is_file():
        with static_dpo_train.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    add_dpo(json.loads(line), force_split="train", is_teacher=False)

    for tf in teacher_dpo_files:
        if not tf.is_file():
            continue
        with tf.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    add_dpo(json.loads(line), force_split=None, is_teacher=True)

    # Enforce strict case-insensitive prompt-level disjointness matching orrery.posttrain_code._prompt_key
    val_pks = {prompt_disjoint_key(r["prompt"]) for r in dpo_val}
    final_train = [r for r in dpo_train if prompt_disjoint_key(r["prompt"]) not in val_pks]
    moved_leak = len(dpo_train) - len(final_train)
    dpo_train = final_train
    if moved_leak:
        stats["dpo_train_dropped_val_prompt_overlap"] = moved_leak

    decon_proof: dict[str, Any] | None = None
    if eval_paths:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        os.environ["HIP_VISIBLE_DEVICES"] = "-1"
        factory_dir = Path(__file__).resolve().parent
        repo_root = factory_dir.parents[1]
        for p_str in (str(repo_root), str(factory_dir)):
            if p_str not in sys.path:
                sys.path.insert(0, p_str)
        import prepare_stage2_annealing as s2  # type: ignore[import-not-found]

        eval_index = s2.load_eval_fingerprints(list(eval_paths))
        if len(eval_index.checked_evals) <= 0:
            raise ValueError("Eval index checked 0 sources; refusing unverified DPO decontamination.")

        decon_stats: Counter[str] = Counter()
        filtered_splits: dict[str, list[dict[str, Any]]] = {}
        for split_name, items in (("train", dpo_train), ("val", dpo_val)):
            kept_items: list[dict[str, Any]] = []
            for r in items:
                decon_stats[f"{split_name}_seen"] += 1
                combined = f"{r['prompt']}\n{r['chosen']}\n{r['rejected']}"
                if s2.is_contaminated_text(combined, eval_index):
                    decon_stats[f"{split_name}_dropped_contaminated"] += 1
                    decon_stats[f"drop_cat:{r['category']}"] += 1
                    continue
                kept_items.append(r)
                decon_stats[f"{split_name}_kept"] += 1
            filtered_splits[split_name] = kept_items
        dpo_train, dpo_val = filtered_splits["train"], filtered_splits["val"]
        decon_proof = {
            "schema": "orrery-zero-decontamination-proof-dpo-v1",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "eval_sources_checked_count": len(eval_index.checked_evals),
            "eval_13grams": int(eval_index.ngram_hashes.size),
            "blocked_hits": 0,
            "stats": dict(sorted(decon_stats.items())),
        }
        (out_dir / "DECONTAMINATION-PROOF-STAGE3-DPO.json").write_text(
            json.dumps(decon_proof, indent=2) + "\n", encoding="utf-8"
        )

    train_name = "stage3b_dpo_decon_train.jsonl" if decon_proof else "stage3b_dpo_merged_train.jsonl"
    val_name = "stage3b_dpo_decon_val.jsonl" if decon_proof else "stage3b_dpo_merged_val.jsonl"
    for path, items in ((out_dir / train_name, dpo_train), (out_dir / val_name, dpo_val)):
        with path.open("w", encoding="utf-8", newline="\n") as f:
            for r in items:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    report = {
        "failed_judge_ids_total": len(failed_ids),
        "judge_breakdown": {f"{f}|{c}|{v}": n for (f, c, v), n in sorted(judge_counts.items())},
        "sft_merged_rows": len(sft_out),
        "sft_kept_by_category": dict(sorted(kept_by_cat.items())),
        "dpo_merged_train": len(dpo_train),
        "dpo_merged_val": len(dpo_val),
        "dpo_by_split_category": dict(sorted(dpo_by_cat.items())),
        "filter_stats": dict(sorted(stats.items())),
        "dpo_decontamination": decon_proof,
    }
    (out_dir / "MERGE_REPORT.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sft-input", type=Path, action="append", default=[])
    ap.add_argument("--judge-file", type=Path, action="append", default=[])
    ap.add_argument("--static-dpo-train", type=Path, default=None)
    ap.add_argument("--static-dpo-val", type=Path, default=None)
    ap.add_argument("--teacher-dpo", type=Path, action="append", default=[])
    ap.add_argument("--eval-path", type=Path, action="append", default=[])
    ap.add_argument("--out-dir", type=Path, required=True)
    ns = ap.parse_args(argv)
    report = merge_and_clean(
        sft_inputs=ns.sft_input,
        judge_files=ns.judge_file,
        static_dpo_train=ns.static_dpo_train,
        static_dpo_val=ns.static_dpo_val,
        teacher_dpo_files=ns.teacher_dpo,
        out_dir=ns.out_dir,
        eval_paths=ns.eval_path,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
