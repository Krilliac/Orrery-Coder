"""Prepare deterministic frozen Job C 4-way architecture ablation dataset (CPU-only)."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import sys

os.environ.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")

HERE = Path(__file__).resolve().parent
NODE1 = HERE.parent
WORK = NODE1.parents[1]
REPO = WORK / "publish-orrery" / "repository"
ROUND11 = WORK / "orrery-round11"
STEP1536 = ROUND11 / "full-training" / "step-1536"
CORPUS_DIR = WORK / "orrery-round12" / "corpus"
ALL_AROUND_DIR = WORK / "orrery-round12" / "branches" / "all_around_corpus"

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from orrery.posttrain_code import configure_chat_tokenizer, encode_conversation, encode_pair
from orrery.tool_protocol import parse_action, wire
from transformers import PreTrainedTokenizerFast


def sha256_file(path: Path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _frozen_sha(manifest: dict, filename: str) -> str | None:
    files = manifest.get("files")
    if isinstance(files, dict):
        entry = files.get(filename)
        if isinstance(entry, dict) and "sha256" in entry:
            return str(entry["sha256"])
        if isinstance(entry, str):
            return entry
    return manifest.get(f"{filename.removesuffix('.jsonl')}_sha256")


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
    preferred = [ln for ln in candidates if any(k in ln for k in ("return ", "def ", "=", "if ", "for ", "while ", "elif "))]
    pool = preferred if preferred else candidates
    idx = int(hashlib.sha256(old_str.encode("utf8")).hexdigest()[:8], 16) % len(pool)
    choice = pool[idx]
    if choice == new_str and len(pool) > 1:
        choice = pool[(idx + 1) % len(pool)]
    return choice


def _first_diff(pos_target: list[int], neg_target: list[int]) -> tuple[int, int, int] | None:
    for i, (g, b) in enumerate(zip(pos_target, neg_target)):
        if g != b:
            return i, g, b
    return None


def compute_aa_weights(response: str, stage: str, target_format: str, tok, answer_len: int, tail_len: int) -> list[float]:
    weights = [1.0] * (answer_len + tail_len)
    if target_format != "tool":
        if stage == "assisted_qa":
            for ti in range(answer_len):
                weights[ti] = 2.0
        return weights
    action = parse_action(response)
    tool = action["tool"]
    args = action["args"]
    offsets = tok(response, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    if tool == "final":
        ans_str = str(args["answer"])
        ans_lit = json.dumps(ans_str, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e")
        ans_key = '"answer":' + ans_lit
        if ans_key in response:
            ai = response.index(ans_key) + len('"answer":') + 1
            ae = ai + len(ans_lit) - 2
            for ti, (ts, te) in enumerate(offsets):
                if ts < ae and te > ai:
                    weights[ti] = 2.0
    elif tool == "docs":
        q_str = str(args["query"])
        q_lit = json.dumps(q_str, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e")
        q_key = '"query":' + q_lit
        if q_key in response:
            qi = response.index(q_key) + len('"query":') + 1
            qe = qi + len(q_lit) - 2
            for ti, (ts, te) in enumerate(offsets):
                if ts < qe and te > qi:
                    weights[ti] = 2.0
    return weights


def build_aa_negatives(row: dict, pos_target: list[int], tail: list[int], tok, max_neg_len: int) -> list[dict]:
    built = []
    target_format = row.get("target_format", "tool")
    if target_format == "chat":
        snippet = row["response"].strip().splitlines()[0][:64] or "answer"
        leak_resp = wire({"tool": "final", "args": {"answer": snippet, "confidence": "high", "status": "complete"}})
        neg_ids = tok.encode(leak_resp, add_special_tokens=False) + tail
        diff = _first_diff(pos_target, neg_ids)
        if diff is not None and len(neg_ids) <= max_neg_len:
            built.append({
                "kind": "json_leak",
                "first_d": diff[0],
                "good_tok": diff[1],
                "bad_tok": diff[2],
                "bad_response_ids": neg_ids,
            })
        return built

    stage = row.get("stage", "")
    action = parse_action(row["response"])
    tool = action["tool"]
    args = action["args"]
    alts: list[tuple[str, str]] = []
    if tool == "edit":
        old_s, new_s = args["old"], args["new"]
        if old_s != new_s:
            alts.append(("noop_copy", wire({"tool": "edit", "args": {**args, "new": old_s}})))
        source = _extract_read_source(row.get("messages", []))
        wrong_old = _pick_wrong_anchor(source, old_s, new_s)
        if wrong_old is not None:
            wrong_new = new_s if wrong_old != new_s else wrong_old + "\n"
            alts.append(("wrong_anchor", wire({"tool": "edit", "args": {"path": args["path"], "old": wrong_old, "new": wrong_new}})))
    elif stage in ("working", "final") and tool == "final":
        alts.append(("wrong_tool", wire({"tool": "edit", "args": {"path": "src/main.py", "old": "return None\n", "new": "return None\n"}})))
    elif tool == "docs":
        alts.append(("bad_schema", wire({"tool": "docs", "args": {**args, "confidence": "high", "status": "complete"}})))
        alts.append(("wrong_tool", wire({"tool": "final", "args": {"answer": "unknown", "confidence": "low", "status": "blocked"}})))
    elif stage == "answer":
        alts.append(("wrong_abstain", wire({"tool": "final", "args": {"answer": "unknown", "confidence": "low", "status": "blocked"}})))
    elif stage == "abstain":
        alts.append(("wrong_answer", wire({"tool": "final", "args": {"answer": "0", "confidence": "high", "status": "complete"}})))

    for kind, neg_resp in alts[:2]:
        neg_ids = tok.encode(neg_resp, add_special_tokens=False) + tail
        diff = _first_diff(pos_target, neg_ids)
        if diff is not None and len(neg_ids) <= max_neg_len:
            built.append({
                "kind": kind,
                "first_d": diff[0],
                "good_tok": diff[1],
                "bad_tok": diff[2],
                "bad_response_ids": neg_ids,
            })
    return built


def encode_r12_file(path: Path, tok, max_length: int, split_tag: str, include_prompt: bool) -> list[dict]:
    tail = [tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id]
    rows: list[dict] = []
    with path.open(encoding="utf8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            item = encode_conversation(tok, row["messages"], row["response"], max_length, tool_mode=True)
            if item is None:
                raise ValueError(f"Row {row['id']} exceeded max_length={max_length}")
            first = next(i for i, x in enumerate(item["labels"]) if x != -100)
            pos_target = item["input_ids"][first:]
            tm = row["trainer_meta"]
            weights = [float(w) for w in tm["token_weights"]]
            if len(weights) != len(pos_target):
                raise ValueError(f"Weight length mismatch for {row['id']}")

            # Select up to 2 diverse, highest-value hard negatives (preferring noop_copy + wrong_anchor/bogus).
            priority = {
                "noop_copy": 0,
                "bogus_noop_edit": 1,
                "bogus_mutated_edit": 2,
                "wrong_line_anchor_0": 3,
                "premature_final": 4,
                "contaminated_docs_args": 5,
                "false_abstention": 6,
                "hallucinated_answer": 7,
                "unnecessary_docs_lookup": 8,
            }
            raw_negs = sorted(
                row.get("hard_negatives") or [],
                key=lambda h: (priority.get(h.get("kind", ""), 99), h.get("first_diff_pos", 0)),
            )
            negs = []
            for h in raw_negs[:2]:
                bad_ids = list(h["bad_response_ids"])
                if first + len(bad_ids) > max_length:
                    continue
                negs.append({
                    "kind": str(h["kind"]),
                    "first_d": int(h["first_diff_pos"]),
                    "good_tok": int(h["good_token_id"]),
                    "bad_tok": int(h["bad_token_id"]),
                    "bad_response_ids": bad_ids,
                })

            rec = {
                "id": row["id"],
                "source": split_tag,
                "category": row.get("category", row["stage"]),
                "stage": row["stage"],
                "target_format": row.get("target_format", "tool"),
                "action_tool": row.get("action_tool"),
                "family": row.get("family"),
                "input_ids": item["input_ids"],
                "answer_start": first,
                "target_tokens": len(pos_target),
                "weights": weights,
                "diverging_token_indices": [int(i) for i in (tm.get("diverging_token_indices") or [])],
                "old_token_indices": [int(i) for i in (tm.get("old_token_indices") or [])],
                "new_token_indices": [int(i) for i in (tm.get("new_token_indices") or [])],
                "mc_label": 1.0,
                "negatives": negs,
            }
            if include_prompt:
                rec["prompt_ids"] = item["input_ids"][:first]
                rec["old_line"] = row.get("old_line")
                rec["new_line"] = row.get("new_line")
                rec["gold_response"] = row["response"]
            rows.append(rec)
    return rows


def encode_aa_file(path: Path, tok, max_length: int, split_tag: str, include_prompt: bool) -> list[dict]:
    tail = [tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id]
    rows: list[dict] = []
    with path.open(encoding="utf8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            fmt = row.get("target_format", "chat")
            is_tool = fmt == "tool"
            if "messages" in row:
                item = encode_conversation(tok, row["messages"], row["response"], max_length, tool_mode=is_tool)
            else:
                item = encode_pair(tok, row["prompt"], row["response"], max_length, tool_mode=is_tool)
            if item is None:
                raise ValueError(f"All-around row {row['id']} exceeded max_length={max_length}")
            first = next(i for i, x in enumerate(item["labels"]) if x != -100)
            pos_target = item["input_ids"][first:]
            answer_len = len(pos_target) - len(tail)
            stage = row.get("stage", row.get("category", "unknown"))
            weights = compute_aa_weights(row["response"], stage, fmt, tok, answer_len, len(tail))
            negs = build_aa_negatives(row, pos_target, tail, tok, max_length - first)
            rec = {
                "id": row["id"],
                "source": split_tag,
                "category": row.get("category", stage),
                "stage": stage,
                "target_format": fmt,
                "action_tool": parse_action(row["response"])["tool"] if is_tool else None,
                "family": row.get("family"),
                "input_ids": item["input_ids"],
                "answer_start": first,
                "target_tokens": len(pos_target),
                "weights": weights,
                "diverging_token_indices": [],
                "old_token_indices": [],
                "new_token_indices": [],
                "mc_label": 1.0,
                "negatives": negs,
            }
            if include_prompt:
                rec["prompt_ids"] = item["input_ids"][:first]
                rec["gold_response"] = row["response"]
            rows.append(rec)
    return rows


def build_schedule(train_rows: list[dict], steps: int, seed: int, grad_accum: int, batch_size: int) -> list[list[list[int]]]:
    """Deterministic 300-step microbatch index schedule shared verbatim by all 4 ablation arms."""
    rng = random.Random(seed)
    idx_by_bucket: dict[str, list[int]] = {
        "r12_single_edit": [],
        "r12_single_final": [],
        "r12_mt_edit": [],
        "r12_mt_other": [],
        "r12_qa": [],
        "aa_code": [],
        "aa_assisted": [],
        "aa_curious": [],
    }
    for i, r in enumerate(train_rows):
        src = r["source"]
        st = r["stage"]
        cat = r["category"]
        if src == "r12_train":
            if st == "single_edit":
                idx_by_bucket["r12_single_edit"].append(i)
            elif st == "single_final":
                idx_by_bucket["r12_single_final"].append(i)
            elif st in ("mt_edit1", "mt_edit2"):
                idx_by_bucket["r12_mt_edit"].append(i)
            elif st.startswith("mt_"):
                idx_by_bucket["r12_mt_other"].append(i)
            else:
                idx_by_bucket["r12_qa"].append(i)
        else:
            if cat == "python_synthesis" or cat.startswith("multilang_"):
                idx_by_bucket["aa_code"].append(i)
            elif cat in ("assisted_plain_qa", "plain_coding_qa"):
                idx_by_bucket["aa_assisted"].append(i)
            else:
                idx_by_bucket["aa_curious"].append(i)

    for k, v in idx_by_bucket.items():
        if not v:
            raise ValueError(f"Empty training bucket {k}")

    bucket_names = ["r12_single", "r12_mt", "r12_qa", "aa_code", "aa_assisted", "aa_curious"]
    bucket_weights = [32, 24, 14, 14, 8, 8]

    schedule: list[list[list[int]]] = []
    for _ in range(steps):
        step_batches: list[list[int]] = []
        for _ in range(grad_accum):
            b = rng.choices(bucket_names, weights=bucket_weights)[0]
            if b == "r12_single":
                choices = [rng.choice(idx_by_bucket["r12_single_edit"])]
                if batch_size > 1:
                    choices.append(
                        rng.choice(idx_by_bucket["r12_single_final"] if rng.random() < 0.35 else idx_by_bucket["r12_single_edit"])
                    )
            elif b == "r12_mt":
                choices = [rng.choice(idx_by_bucket["r12_mt_edit"])]
                if batch_size > 1:
                    choices.append(
                        rng.choice(idx_by_bucket["r12_mt_other"] if rng.random() < 0.55 else idx_by_bucket["r12_mt_edit"])
                    )
            elif b == "r12_qa":
                choices = [rng.choice(idx_by_bucket["r12_qa"]) for _ in range(batch_size)]
            elif b == "aa_code":
                choices = [rng.choice(idx_by_bucket["aa_code"]) for _ in range(batch_size)]
            elif b == "aa_assisted":
                choices = [rng.choice(idx_by_bucket["aa_assisted"]) for _ in range(batch_size)]
            else:
                choices = [rng.choice(idx_by_bucket["aa_curious"]) for _ in range(batch_size)]
            step_batches.append(choices)
        schedule.append(step_batches)
    return schedule


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE / "job_c_data.json")
    p.add_argument("--max-length", type=int, default=1536)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--seed", type=int, default=120203)
    args = p.parse_args()

    corpus_frozen = json.loads((CORPUS_DIR / "CORPUS-FROZEN.json").read_text(encoding="utf8"))
    aa_frozen = json.loads((ALL_AROUND_DIR / "ALL-AROUND-FROZEN.json").read_text(encoding="utf8"))

    r12_train_p = CORPUS_DIR / "train.jsonl"
    r12_dev_p = CORPUS_DIR / "dev.jsonl"
    aa_train_p = ALL_AROUND_DIR / "all_around_train.jsonl"
    aa_dev_p = ALL_AROUND_DIR / "all_around_dev.jsonl"

    for path, manifest in [
        (r12_train_p, corpus_frozen),
        (r12_dev_p, corpus_frozen),
        (aa_train_p, aa_frozen),
        (aa_dev_p, aa_frozen),
    ]:
        exp = _frozen_sha(manifest, path.name)
        if exp and sha256_file(path) != exp:
            raise ValueError(f"Frozen manifest SHA mismatch for {path}")

    tok = configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(STEP1536, local_files_only=True), True)

    r12_train = encode_r12_file(r12_train_p, tok, args.max_length, "r12_train", include_prompt=False)
    aa_train = encode_aa_file(aa_train_p, tok, args.max_length, "aa_train", include_prompt=False)
    train_rows = r12_train + aa_train

    r12_dev = encode_r12_file(r12_dev_p, tok, args.max_length, "r12_dev", include_prompt=True)
    aa_dev = encode_aa_file(aa_dev_p, tok, args.max_length, "aa_dev", include_prompt=True)
    dev_rows = r12_dev + aa_dev

    train_ids = {r["id"] for r in train_rows}
    dev_ids = {r["id"] for r in dev_rows}
    if train_ids & dev_ids:
        raise ValueError(f"ID overlap between train and dev: {sorted(train_ids & dev_ids)[:5]}")

    train_fams = {r["family"] for r in train_rows if r.get("family")}
    dev_fams = {r["family"] for r in dev_rows if r.get("family")}
    if train_fams & dev_fams:
        raise ValueError(f"Family overlap between train and dev: {sorted(train_fams & dev_fams)[:5]}")

    schedule = build_schedule(train_rows, args.steps, args.seed, args.grad_accum, args.batch_size)

    # Compact deterministic held-out greedy generation subset (24 single_edit + 8 mt_edit + 12 working_control = 44 prompts).
    edit_single_idx = [i for i, r in enumerate(dev_rows) if r["source"] == "r12_dev" and r["stage"] == "single_edit"]
    edit_mt_idx = [i for i, r in enumerate(dev_rows) if r["source"] == "r12_dev" and r["stage"] in ("mt_edit1", "mt_edit2")]
    work_idx = [i for i, r in enumerate(dev_rows) if r["source"] == "r12_dev" and r["stage"] == "single_final"]

    step_single = max(1, len(edit_single_idx) // 24)
    gen_edit_indices = (edit_single_idx[::step_single][:24] + edit_mt_idx[:8])
    gen_working_indices = work_idx[:12]

    sched_buckets = Counter()
    for step_b in schedule:
        for mb in step_b:
            for idx in mb:
                sched_buckets[(train_rows[idx]["source"], train_rows[idx]["stage"])] += 1

    payload = {
        "schema": "orrery-r12-node1-job-c-ablation-v1",
        "max_length": args.max_length,
        "steps": args.steps,
        "grad_accum": args.grad_accum,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "vocab_size": tok.vocab_size,
        "pad_token_id": tok.pad_token_id,
        "eos_token_id": tok.eos_token_id,
        "im_end_token_id": tok.convert_tokens_to_ids("<|im_end|>"),
        "manifests": {
            "corpus_frozen_sha256": sha256_file(CORPUS_DIR / "CORPUS-FROZEN.json"),
            "all_around_frozen_sha256": sha256_file(ALL_AROUND_DIR / "ALL-AROUND-FROZEN.json"),
            "r12_train_sha256": sha256_file(r12_train_p),
            "r12_dev_sha256": sha256_file(r12_dev_p),
            "aa_train_sha256": sha256_file(aa_train_p),
            "aa_dev_sha256": sha256_file(aa_dev_p),
        },
        "counts": {
            "train_total": len(train_rows),
            "train_r12": len(r12_train),
            "train_aa": len(aa_train),
            "dev_total": len(dev_rows),
            "dev_r12": len(r12_dev),
            "dev_aa": len(aa_dev),
            "gen_edit_prompts": len(gen_edit_indices),
            "gen_working_prompts": len(gen_working_indices),
        },
        "train_rows": train_rows,
        "dev_rows": dev_rows,
        "schedule": schedule,
        "gen_edit_indices": gen_edit_indices,
        "gen_working_indices": gen_working_indices,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, separators=(",", ":"), ensure_ascii=False), encoding="utf8")
    summary = {
        "out": str(args.out),
        "bytes": args.out.stat().st_size,
        "sha256": sha256_file(args.out),
        "counts": payload["counts"],
        "schedule_stage_mix": {f"{k[0]}:{k[1]}": v for k, v in sorted(sched_buckets.items())},
    }
    (HERE / "job_c_data_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
