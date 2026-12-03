"""Prepare compact SHA-256 verified Job A dataset for Node1 RX 9060 XT (CPU-only)."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import difflib
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]
REPO = WORK / "publish-orrery" / "repository"
ROUND11 = WORK / "orrery-round11"
STEP1536 = ROUND11 / "full-training" / "step-1536"

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from orrery.posttrain_code import configure_chat_tokenizer, encode_conversation
from orrery.tool_protocol import parse_action, wire
from transformers import PreTrainedTokenizerFast


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _json_char_spans(raw: str, base_offset: int) -> tuple[list[tuple[int, int]], int]:
    spans: list[tuple[int, int]] = []
    cur = base_offset
    for ch in raw:
        frag = json.dumps(ch, ensure_ascii=False)[1:-1].replace("<", "\\u003c").replace(">", "\\u003e")
        spans.append((cur, cur + len(frag)))
        cur += len(frag)
    return spans, cur


def _extract_read_source(messages: list[dict]) -> str | None:
    for msg in reversed(messages):
        if msg.get("role") != "tool":
            continue
        try:
            obs = json.loads(msg["content"])
        except (ValueError, TypeError):
            continue
        if obs.get("tool") == "read" and obs.get("ok") and isinstance(obs.get("stdout"), str):
            return obs["stdout"]
    return None


def _pick_wrong_anchor(source: str | None, old_str: str, new_str: str) -> str | None:
    if not source:
        return None
    lines = source.splitlines(keepends=True)
    candidates = [ln for ln in lines if ln not in old_str and old_str not in ln and ln.strip()]
    if not candidates:
        candidates = [ln for ln in lines if ln != old_str and ln.strip()]
    if not candidates:
        return None
    preferred = [ln for ln in candidates if any(kw in ln for kw in ("return ", "def ", "=", "if ", "for ", "while ", "elif "))]
    pool = preferred if preferred else candidates
    idx = int(hashlib.sha256(old_str.encode("utf8")).hexdigest()[:8], 16) % len(pool)
    choice = pool[idx]
    if choice == new_str and len(pool) > 1:
        choice = pool[(idx + 1) % len(pool)]
    return choice


def compute_token_weights(response: str, stage: str, tok, answer_len: int, tail_len: int) -> list[float]:
    weights = [1.0] * (answer_len + tail_len)
    action = parse_action(response)
    tool = action["tool"]
    args = action["args"]
    enc = tok(response, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    if len(offsets) != answer_len:
        raise ValueError("Tokenizer offset mapping length mismatch")

    if tool == "edit":
        old_str = args["old"]
        new_str = args["new"]
        old_lit = json.dumps(old_str, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e")
        new_lit = json.dumps(new_str, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e")
        old_key = '"old":' + old_lit
        new_key = '"new":' + new_lit
        oi = response.index(old_key) + len('"old":') + 1
        oe = oi + len(old_lit) - 2
        ni = response.index(new_key) + len('"new":') + 1
        ne = ni + len(new_lit) - 2
        new_spans, calc_ne = _json_char_spans(new_str, ni)
        if calc_ne != ne:
            raise ValueError("JSON span mismatch for new edit literal")

        sm = difflib.SequenceMatcher(a=old_str, b=new_str, autojunk=False)
        div_ranges: list[tuple[int, int]] = []
        for tag, _i1, _i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                continue
            if j1 < j2:
                div_ranges.append((new_spans[j1][0], new_spans[j2 - 1][1]))
            elif new_spans:
                idx = min(j1, len(new_spans) - 1)
                lo = new_spans[max(0, idx - 1)][0]
                hi = new_spans[idx][1]
                div_ranges.append((lo, hi))
            else:
                div_ranges.append((ni, ne))

        for ti, (ts, te) in enumerate(offsets):
            if any(ts < re and te > rs for rs, re in div_ranges):
                weights[ti] = 8.0
            elif ts < oe and te > oi:
                weights[ti] = 2.0
    elif tool == "final" and stage in ("answer", "direct", "abstain"):
        ans_str = str(args["answer"])
        ans_lit = json.dumps(ans_str, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e")
        ans_key = '"answer":' + ans_lit
        if ans_key in response:
            ai = response.index(ans_key) + len('"answer":') + 1
            ae = ai + len(ans_lit) - 2
            for ti, (ts, te) in enumerate(offsets):
                if ts < ae and te > ai:
                    weights[ti] = 2.0
    return weights


def _diff_span(pos_target: list[int], neg_target: list[int]) -> tuple[int, int, int, list[int], list[int]]:
    first_d = None
    for i, (g, b) in enumerate(zip(pos_target, neg_target)):
        if g != b:
            first_d = i
            break
    if first_d is None:
        raise ValueError("Identical positive and negative target sequences")
    sm = difflib.SequenceMatcher(a=pos_target, b=neg_target, autojunk=False)
    pos_idx: list[int] = []
    neg_idx: list[int] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        pos_idx.extend(range(i1, i2))
        neg_idx.extend(range(j1, j2))
    if not pos_idx:
        pos_idx = [min(first_d, len(pos_target) - 1)]
    if not neg_idx:
        neg_idx = [min(first_d, len(neg_target) - 1)]
    return first_d, pos_target[first_d], neg_target[first_d], pos_idx, neg_idx


def build_hard_negatives(row: dict, prefix: list[int], pos_target: list[int], tail: list[int], tok, max_length: int) -> list[dict]:
    stage = row["stage"]
    action = parse_action(row["response"])
    tool = action["tool"]
    args = action["args"]
    alts: list[tuple[str, str]] = []

    if stage == "code" and tool == "edit":
        old_s, new_s = args["old"], args["new"]
        if old_s != new_s:
            alts.append(("noop_copy", wire({"tool": "edit", "args": {**args, "new": old_s}})))
        source = row.get("source") or _extract_read_source(row["messages"])
        wrong_old = _pick_wrong_anchor(source, old_s, new_s)
        if wrong_old is not None:
            wrong_new = new_s if wrong_old != new_s else wrong_old + "\n"
            alts.append(("wrong_anchor", wire({"tool": "edit", "args": {"path": args["path"], "old": wrong_old, "new": wrong_new}})))
        alts.append(("wrong_tool", wire({"tool": "final", "args": {"answer": "Already correct.", "confidence": "high", "status": "complete"}})))
    elif stage == "working" and tool == "final":
        source = row.get("source") or _extract_read_source(row["messages"])
        line = None
        if source:
            lines = [ln for ln in source.splitlines(keepends=True) if ln.strip()]
            if lines:
                line = lines[min(len(lines) - 1, 1)]
        if line is None:
            line = "x"
        alts.append(("wrong_tool", wire({"tool": "edit", "args": {"path": row.get("path", "solution.py"), "old": line, "new": line}})))
    elif tool == "docs":
        alts.append(("bad_schema", wire({"tool": "docs", "args": {**args, "confidence": "high", "status": "complete"}})))
        alts.append(("wrong_tool", wire({"tool": "final", "args": {"answer": "unknown", "confidence": "low", "status": "blocked"}})))
    elif stage == "answer":
        alts.append(("wrong_abstain", wire({"tool": "final", "args": {"answer": "unknown", "confidence": "low", "status": "blocked"}})))
    elif stage == "abstain":
        alts.append(("wrong_answer", wire({"tool": "final", "args": {"answer": "0", "confidence": "high", "status": "complete"}})))
    elif stage == "direct":
        alts.append(("wrong_docs", wire({"tool": "docs", "args": {"query": row.get("request", "answer")}})))

    built = []
    for kind, neg_resp in alts:
        neg_ans = tok.encode(neg_resp, add_special_tokens=False)
        neg_target = neg_ans + tail
        if len(prefix) + len(neg_target) > max_length or neg_target == pos_target:
            continue
        first_d, good_tok, bad_tok, pos_div, neg_div = _diff_span(pos_target, neg_target)
        built.append({
            "kind": kind,
            "input_ids": prefix + neg_target,
            "answer_start": len(prefix),
            "first_d": first_d,
            "good_tok": good_tok,
            "bad_tok": bad_tok,
            "pos_div": pos_div,
            "neg_div": neg_div,
        })
    return built


def encode_file(path: Path, tok, max_length: int, source_tag: str, include_prompt_prefix: bool = False) -> tuple[list[dict], dict]:
    tail = [tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id]
    rows = []
    skipped = Counter()
    with path.open(encoding="utf8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("stage") == "code":
                act = parse_action(row["response"])
                if act["tool"] == "edit" and act["args"]["old"] == act["args"]["new"]:
                    skipped["noop"] += 1
                    continue
            item = encode_conversation(tok, row["messages"], row["response"], max_length, tool_mode=True)
            if item is None:
                skipped["too_long"] += 1
                continue
            first = next(i for i, x in enumerate(item["labels"]) if x != -100)
            prefix = item["input_ids"][:first]
            pos_target = item["input_ids"][first:]
            answer_len = len(pos_target) - len(tail)
            weights = compute_token_weights(row["response"], row["stage"], tok, answer_len, len(tail))
            negs = build_hard_negatives(row, prefix, pos_target, tail, tok, max_length)
            rec = {
                "id": row["id"],
                "source_tag": source_tag,
                "stage": row["stage"],
                "family": row.get("family"),
                "input_ids": item["input_ids"],
                "answer_start": first,
                "target_tokens": item["target_tokens"],
                "weights": weights,
                "negatives": negs,
            }
            if include_prompt_prefix:
                rec["prompt_ids"] = prefix
                rec["gold_response"] = row["response"]
            rows.append(rec)
    return rows, {"kept": len(rows), "skipped": dict(skipped), "stages": dict(Counter(r["stage"] for r in rows))}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE / "job_a_data.json")
    p.add_argument("--max-length", type=int, default=1280)
    args = p.parse_args()

    tok = configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(STEP1536, local_files_only=True), True)
    paired_train_p = ROUND11 / "refinement" / "corpus" / "train.jsonl"
    paired_dev_p = ROUND11 / "refinement" / "corpus" / "dev.jsonl"
    adm_train_p = ROUND11 / "quality" / "admitted" / "train.jsonl"
    adm_dev_p = ROUND11 / "quality" / "admitted" / "dev-sft.jsonl"

    paired_meta = json.loads((ROUND11 / "refinement" / "corpus" / "RESULT.json").read_text(encoding="utf8"))
    if sha256_file(paired_train_p) != paired_meta["train_sha256"] or sha256_file(paired_dev_p) != paired_meta["dev_sha256"]:
        raise ValueError("Round-11 paired corpus SHA mismatch")

    paired_train, pt_stats = encode_file(paired_train_p, tok, args.max_length, "r11_paired_train")
    adm_train, at_stats = encode_file(adm_train_p, tok, args.max_length, "r11_admitted_train")

    # Optional Round-12 corpus if @corpus-architect already froze it cleanly.
    r12_corpus_frozen = WORK / "orrery-round12" / "corpus" / "CORPUS-FROZEN.json"
    r12_train = []
    r12_stats = None
    r12_sha = None
    if r12_corpus_frozen.is_file():
        r12_train_p = WORK / "orrery-round12" / "corpus" / "train.jsonl"
        if r12_train_p.is_file():
            r12_sha = sha256_file(r12_train_p)
            r12_train, r12_stats = encode_file(r12_train_p, tok, args.max_length, "r12_corpus_train")

    # Held-out sets (strictly family/prompt disjoint from training!)
    paired_dev, pd_stats = encode_file(paired_dev_p, tok, args.max_length, "r11_paired_dev", include_prompt_prefix=True)
    adm_dev, ad_stats = encode_file(adm_dev_p, tok, args.max_length, "r11_admitted_dev", include_prompt_prefix=True)

    train_fams = {r["family"] for r in paired_train if r["family"]}
    dev_fams = {r["family"] for r in paired_dev if r["family"]}
    if train_fams & dev_fams:
        raise ValueError("Family overlap between paired train and dev")

    # Keep held-out compact & deterministic: all 72 paired_dev rows + all adm_dev rows
    receipt_1536 = json.loads((STEP1536 / "continued-training.json").read_text(encoding="utf8"))

    payload = {
        "schema": "orrery-r12-node1-job-a-v1",
        "max_length": args.max_length,
        "step1536_shards": receipt_1536["shards"],
        "sources": {
            "r11_paired_train_sha256": sha256_file(paired_train_p),
            "r11_paired_dev_sha256": sha256_file(paired_dev_p),
            "r11_admitted_train_sha256": sha256_file(adm_train_p),
            "r11_admitted_dev_sha256": sha256_file(adm_dev_p),
            "r12_train_sha256": r12_sha,
        },
        "stats": {
            "paired_train": pt_stats,
            "admitted_train": at_stats,
            "r12_train": r12_stats,
            "paired_dev": pd_stats,
            "admitted_dev": ad_stats,
        },
        "train_paired": paired_train,
        "train_admitted": adm_train,
        "train_r12": r12_train,
        "heldout_paired": paired_dev,
        "heldout_admitted": adm_dev,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, separators=(",", ":"), ensure_ascii=False), encoding="utf8")
    summary = {
        "out": str(args.out),
        "bytes": args.out.stat().st_size,
        "sha256": sha256_file(args.out),
        "stats": payload["stats"],
    }
    (HERE / "job_a_data_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
