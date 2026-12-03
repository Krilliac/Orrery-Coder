"""Prepare compact tokenized train/heldout data for Job B ~2B growth verification (CPU-only)."""
from __future__ import annotations

import argparse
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

from orrery.posttrain_code import configure_chat_tokenizer, conversation_token_ids, encode_conversation
from transformers import PreTrainedTokenizerFast

# Exact 8 parity prompts from orrery-round11/growth/parity.py
PARITY_TEXTS = (
    "Write a function that preserves the first occurrence of each input color.",
    "Why does a generator stop producing items after exhaustion?",
    "def center(values):\n    ordered = sorted(values)\n    return ordered[",
    "Find the configured palette width in the project documentation.",
    "What does the verified status of a source tell us about its revision?",
    "A Python function should keep repeated values. Its test received fewer values than expected.",
    "class Rectangle:\n    def area(self):\n        return self.width",
    "Describe the difference between an empty tuple and an empty list.",
)


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def encode_split(path: Path, tok, max_len: int) -> list[dict]:
    rows = []
    with path.open(encoding="utf8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            item = encode_conversation(tok, r["messages"], r["response"], max_len, tool_mode=True)
            if item is None:
                continue
            first = next(i for i, x in enumerate(item["labels"]) if x != -100)
            rows.append({
                "id": r["id"],
                "family": r["family"],
                "stage": r["stage"],
                "input_ids": item["input_ids"],
                "answer_start": first,
                "target_tokens": item["target_tokens"],
            })
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE / "job_b_data.json")
    p.add_argument("--max-length", type=int, default=1152)
    args = p.parse_args()

    tok = configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(STEP1536, local_files_only=True), True)
    parity_prompts = []
    for i, text in enumerate(PARITY_TEXTS):
        msgs = [{"role": "system", "content": "You are Orrery, a coding assistant."}, {"role": "user", "content": text}]
        parity_prompts.append({
            "index": i,
            "greedy_8": i in (0, 2, 4, 6),
            "input_ids": conversation_token_ids(tok, msgs, True),
        })

    train_p = ROUND11 / "refinement" / "corpus" / "train.jsonl"
    dev_p = ROUND11 / "refinement" / "corpus" / "dev.jsonl"
    train_rows = encode_split(train_p, tok, args.max_length)
    dev_rows = encode_split(dev_p, tok, args.max_length)

    train_fams = {r["family"] for r in train_rows}
    dev_fams = {r["family"] for r in dev_rows}
    if train_fams & dev_fams:
        raise ValueError("Family overlap between train and heldout")

    # Deterministic balanced subset: prioritize code repair rows alongside working controls
    code_train = sorted([r for r in train_rows if r["stage"] == "code"], key=lambda r: hashlib.sha256(("jobB-train:" + r["id"]).encode()).hexdigest())
    work_train = sorted([r for r in train_rows if r["stage"] == "working"], key=lambda r: hashlib.sha256(("jobB-train:" + r["id"]).encode()).hexdigest())
    chosen_train = []
    for c, w in zip(code_train[:96], work_train[:64]):
        chosen_train.append(c)
        chosen_train.append(w)
    chosen_train.extend(code_train[len(work_train[:64]) : 96])

    heldout = sorted(dev_rows, key=lambda r: hashlib.sha256(("jobB-dev:" + r["id"]).encode()).hexdigest())[:24]
    receipt_1536 = json.loads((STEP1536 / "continued-training.json").read_text(encoding="utf8"))

    payload = {
        "schema": "orrery-r12-node1-job-b-v1",
        "max_length": args.max_length,
        "step1536_shards": receipt_1536["shards"],
        "train_source_sha256": sha256_file(train_p),
        "dev_source_sha256": sha256_file(dev_p),
        "parity_prompts": parity_prompts,
        "parity_prompt_sha256": hashlib.sha256(json.dumps([x["input_ids"] for x in parity_prompts]).encode()).hexdigest(),
        "train": chosen_train,
        "heldout": heldout,
    }
    args.out.write_text(json.dumps(payload, separators=(",", ":"), ensure_ascii=False), encoding="utf8")
    summary = {
        "out": str(args.out),
        "bytes": args.out.stat().st_size,
        "sha256": sha256_file(args.out),
        "train_rows": len(chosen_train),
        "heldout_rows": len(heldout),
        "parity_prompts": len(parity_prompts),
    }
    (HERE / "job_b_data_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
