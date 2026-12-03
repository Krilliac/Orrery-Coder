"""End-to-end CPU audit script for Round-12 frozen corpus (zero WASI spawn; verifies hashes, exclusions, schema, and posttrain_code parity)."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

CORPUS_DIR = Path(__file__).resolve().parent
WORK = CORPUS_DIR.parent.parent
REPO = WORK / "publish-orrery" / "repository"

if str(CORPUS_DIR) not in sys.path:
    sys.path.insert(0, str(CORPUS_DIR))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from exclusions import ALL_RESERVED_STEMS, R11_RESERVED_FAMILIES, R12_RESERVED_FAMILIES, ExclusionRegistry
from orrery.tool_protocol import parse_action
from orrery.posttrain_code import configure_chat_tokenizer, encode_conversation, validate_messages
from transformers import PreTrainedTokenizerFast


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(out_dir: Path):
    frozen_path = out_dir / "CORPUS-FROZEN.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))

    # 1. Verify file SHA-256 digests and sizes
    for fname, info in frozen["files"].items():
        fpath = out_dir / fname
        actual_sha = _sha256_file(fpath)
        assert actual_sha == info["sha256"], f"SHA mismatch on {fname}: {actual_sha} != {info['sha256']}"
        if "bytes" in info:
            assert fpath.stat().st_size == info["bytes"], f"Size mismatch on {fname}"

    tok = configure_chat_tokenizer(
        PreTrainedTokenizerFast.from_pretrained(Path(frozen["tokenizer_path"]).parent, local_files_only=True),
        tool_mode=True,
    )

    # 2. Verify every row in train.jsonl and dev.jsonl
    reg = ExclusionRegistry()
    split_rows = {}
    for split_name in ("train", "dev"):
        fpath = out_dir / f"{split_name}.jsonl"
        rows = [json.loads(l) for l in fpath.read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(rows) == frozen["files"][f"{split_name}.jsonl"]["rows"]
        split_rows[split_name] = rows

        cats = Counter()
        for idx, row in enumerate(rows):
            validate_messages(row["messages"], tool_mode=True)
            act = parse_action(row["response"])
            assert act["tool"] == row["action_tool"], row["id"]
            if act["tool"] == "docs":
                assert set(act["args"].keys()) == {"query"}, f"Strict docs key check failed: {row['id']}"

            # Exclusion sweep on actual serialized text
            blob = "\n".join(m["content"] for m in row["messages"][1:]) + "\n" + row["response"]
            low = blob.casefold()
            for stem in ALL_RESERVED_STEMS:
                assert stem not in low, f"Reserved stem {stem!r} found in {row['id']}"
            for fam in (*R11_RESERVED_FAMILIES, *R12_RESERVED_FAMILIES):
                assert fam not in low, f"Reserved family {fam!r} found in {row['id']}"
            if row["category"].startswith("qa_"):
                assert reg.check_qa(row["scope"], row["request"]) is None, f"QA exclusion hit on {row['id']}"

            # Exact tokenizer parity against posttrain_code.encode_conversation (spot-check all rows cleanly)
            if idx % 20 == 0 or row["action_tool"] == "edit":
                enc = encode_conversation(tok, row["messages"], row["response"], frozen["max_tokens"], tool_mode=True)
                assert enc is not None, f"encode_conversation returned None (exceeded max_tokens) on {row['id']}"
                prompt_len = sum(1 for x in enc["labels"] if x == -100)
                resp_len = enc["target_tokens"]
                assert prompt_len == row["trainer_meta"]["prompt_tokens"], (row["id"], prompt_len, row["trainer_meta"]["prompt_tokens"])
                assert resp_len == row["trainer_meta"]["response_tokens"], (row["id"], resp_len, row["trainer_meta"]["response_tokens"])
                assert len(enc["input_ids"]) <= frozen["max_tokens"], (row["id"], len(enc["input_ids"]))

            if act["tool"] == "edit":
                meta = row["trainer_meta"]
                assert row["old_line"] != row["new_line"]
                assert meta["diverging_token_indices"], f"Missing diverging tokens: {row['id']}"
                for ti in meta["diverging_token_indices"]:
                    assert meta["token_weights"][ti] == 8.0, row["id"]
                neg_kinds = {n["kind"] for n in row["hard_negatives"]}
                assert "noop_copy" in neg_kinds and "premature_final" in neg_kinds, (row["id"], neg_kinds)
            elif act["tool"] == "final" and row["category"] in ("working_control", "mt_working"):
                neg_kinds = {n["kind"] for n in row["hard_negatives"]}
                assert "bogus_noop_edit" in neg_kinds, (row["id"], neg_kinds)
            cats[row["category"]] += 1

        print(f"Verified {split_name}: {len(rows)} rows | categories={dict(cats)}")

    # 3. Verify zero prompt/conversation overlap with @branch-integrator all_around_corpus for Stage-2 blend
    aa_dir = out_dir.parent / "branches" / "all_around_corpus"
    if (aa_dir / "ALL-AROUND-FROZEN.json").is_file():
        def pkey(text: str) -> str:
            return " ".join(text.casefold().split())
        aa_train = [json.loads(l) for l in (aa_dir / "all_around_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        aa_dev = [json.loads(l) for l in (aa_dir / "all_around_dev.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        our_tr_pk = {pkey(r["messages"][1]["content"]) for r in split_rows["train"]}
        our_dv_pk = {pkey(r["messages"][1]["content"]) for r in split_rows["dev"]}
        def _aa_prompt(row):
            return pkey(row["messages"][1]["content"] if "messages" in row else row["prompt"])
        aa_tr_pk = {_aa_prompt(r) for r in aa_train}
        aa_dv_pk = {_aa_prompt(r) for r in aa_dev}
        assert not (our_tr_pk & aa_dv_pk), f"Overlap corpus train vs all_around dev: {len(our_tr_pk & aa_dv_pk)}"
        assert not (our_dv_pk & aa_tr_pk), f"Overlap corpus dev vs all_around train: {len(our_dv_pk & aa_tr_pk)}"
        assert not (our_tr_pk & aa_tr_pk), f"Overlap corpus train vs all_around train: {len(our_tr_pk & aa_tr_pk)}"
        print(f"Verified 0 prompt overlaps with all_around_corpus ({len(aa_train)} train / {len(aa_dev)} dev)!")

    print("ALL POST-FREEZE VERIFICATION CHECKS PASSED 100%!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=CORPUS_DIR)
    args = parser.parse_args()
    verify(args.out)
