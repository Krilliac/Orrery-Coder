"""Finalize Round-12 corpus with tokenizer-exact weights, diverging token indices, and hard negatives.

Runs with tokenizers.Tokenizer ONLY (no torch, no transformers) on CPU.
Validates strict protocol schemas, train/dev disjointness, token length bounds,
and writes train.jsonl, dev.jsonl, and CORPUS-FROZEN.json.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys
import time

CORPUS_DIR = Path(__file__).resolve().parent
WORK = CORPUS_DIR.parent.parent
REPO = WORK / "publish-orrery" / "repository"
DEFAULT_TOKENIZER = WORK / "orrery-round11" / "full-training" / "step-1536" / "tokenizer.json"

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from orrery.tool_protocol import ACTIONS, parse_action, wire
from tokenizers import Tokenizer

assert "torch" not in sys.modules, "finalize_corpus must never import torch!"
assert "transformers" not in sys.modules, "finalize_corpus must never import transformers!"

CHAT_MARKER_RE = re.compile(r"<\|im_start\|>|<\|im_end\|>|<\|system\|>|<\|user\|>|<\|assistant\|>|<\|tool\|>|<bos>|<eos>")
ROLE_TOKENS = {"system": "<|system|>", "user": "<|user|>", "assistant": "<|assistant|>", "tool": "<|tool|>"}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _conversation_key(messages: list[dict]) -> str:
    return json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _prompt_key(text: str) -> str:
    return " ".join(text.casefold().split())


def _validate_messages(messages: list[dict]) -> None:
    if len(messages) < 2 or messages[0].get("role") != "system" or messages[1].get("role") != "user":
        raise ValueError("Conversation must begin with system followed by user")
    for idx, msg in enumerate(messages):
        role = msg.get("role")
        content = msg.get("content")
        if role not in ROLE_TOKENS or not isinstance(content, str) or not content.strip():
            raise ValueError(f"Invalid message at {idx}: {role}")
        if CHAT_MARKER_RE.search(content):
            raise ValueError(f"Chat marker found in message content at {idx}")
        if idx > 0 and role == "system":
            raise ValueError("Duplicate system role")
        if idx >= 2 and role == "user" and messages[idx - 1]["role"] not in ("assistant", "tool"):
            raise ValueError("Invalid turn sequence before user")
        if idx >= 2 and role == "assistant" and messages[idx - 1]["role"] not in ("user", "tool"):
            raise ValueError("Invalid turn sequence before assistant")
        if idx >= 2 and role == "tool":
            if messages[idx - 1]["role"] != "assistant":
                raise ValueError("Tool message must follow assistant")
            parsed = json.loads(content)
            if not isinstance(parsed, dict):
                raise ValueError("Tool content must be JSON object")
    if messages[-1]["role"] not in ("user", "tool"):
        raise ValueError("Conversation prefix must end with user or tool")


def _encode_prefix_and_target(tok: Tokenizer, messages: list[dict], response: str):
    pad_id = tok.token_to_id("<pad>")
    bos_id = tok.token_to_id("<bos>")
    eos_id = tok.token_to_id("<eos>")
    im_start = tok.token_to_id("<|im_start|>")
    im_end = tok.token_to_id("<|im_end|>")
    role_ids = {r: tok.token_to_id(t) for r, t in ROLE_TOKENS.items()}
    assert (pad_id, bos_id, eos_id, im_start, im_end) == (0, 1, 2, 4, 5)
    assert role_ids == {"system": 6, "user": 7, "assistant": 8, "tool": 9}
    nl = tok.encode("\n", add_special_tokens=False).ids

    prefix_ids = [bos_id]
    for msg in messages:
        content_ids = tok.encode(msg["content"], add_special_tokens=False).ids
        if msg["role"] == "assistant":
            prefix_ids.extend([im_start, role_ids["assistant"], *nl, *content_ids, im_end, eos_id, *nl])
        else:
            prefix_ids.extend([im_start, role_ids[msg["role"]], *nl, *content_ids, im_end, *nl])
    prefix_ids.extend([im_start, role_ids["assistant"], *nl])

    resp_enc = tok.encode(response, add_special_tokens=False)
    target_ids = [*resp_enc.ids, im_end, eos_id]
    return prefix_ids, resp_enc, target_ids


def _locate_json_string_char_spans(wire_text: str, key: str) -> tuple[str, list[tuple[int, int]]] | None:
    """Locate `\"<key>\": \"...\"` in JSON string `wire_text` and map each decoded char to raw [start, end) offsets."""
    m = re.search(rf'(?:^|(?<=[{{,]))\s*"{re.escape(key)}"\s*:\s*"', wire_text)
    if not m:
        return None
    pos = m.end()
    decoded_chars: list[str] = []
    char_spans: list[tuple[int, int]] = []
    n = len(wire_text)
    while pos < n:
        ch = wire_text[pos]
        if ch == '"':
            return "".join(decoded_chars), char_spans
        if ch == "\\":
            if pos + 1 >= n:
                break
            esc = wire_text[pos + 1]
            if esc == "u" and pos + 6 <= n:
                val = chr(int(wire_text[pos + 2 : pos + 6], 16))
                decoded_chars.append(val)
                char_spans.append((pos, pos + 6))
                pos += 6
            else:
                esc_map = {'"': '"', "\\": "\\", "/": "/", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}
                decoded_chars.append(esc_map.get(esc, esc))
                char_spans.append((pos, pos + 2))
                pos += 2
        else:
            decoded_chars.append(ch)
            char_spans.append((pos, pos + 1))
            pos += 1
    return None


def _tokens_overlapping_raw_span(offsets: list[tuple[int, int]], span_start: int, span_end: int) -> list[int]:
    if span_end <= span_start:
        return []
    hits = []
    for idx, (a, b) in enumerate(offsets):
        if b > span_start and a < span_end:
            hits.append(idx)
    return hits


def _compute_token_metadata(tok: Tokenizer, row: dict, prefix_ids: list[int], resp_enc, target_ids: list[int]) -> dict:
    response = row["response"]
    offsets = resp_enc.offsets
    weights = [1.0] * len(target_ids)
    old_toks: list[int] = []
    new_toks: list[int] = []
    diff_toks: list[int] = []
    ans_toks: list[int] = []

    action_tool = row["action_tool"]
    if action_tool == "edit":
        old_line = row["old_line"]
        new_line = row["new_line"]
        diff_sub = row["diverging_substring"]
        assert isinstance(old_line, str) and isinstance(new_line, str) and old_line != new_line
        old_res = _locate_json_string_char_spans(response, "old")
        new_res = _locate_json_string_char_spans(response, "new")
        assert old_res is not None and new_res is not None, (row["id"], response)
        dec_old, spans_old = old_res
        dec_new, spans_new = new_res
        assert dec_old == old_line and dec_new == new_line, (row["id"], dec_old == old_line, dec_new == new_line)

        if spans_old:
            old_toks = _tokens_overlapping_raw_span(offsets, spans_old[0][0], spans_old[-1][1])
            for idx in old_toks:
                weights[idx] = max(weights[idx], 2.0)

        if spans_new:
            new_toks = _tokens_overlapping_raw_span(offsets, spans_new[0][0], spans_new[-1][1])
            for idx in new_toks:
                weights[idx] = max(weights[idx], 1.5)

        # Find exact prefix/suffix diff bounds between old_line and new_line inside decoded new_line
        p = 0
        lim = min(len(old_line), len(new_line))
        while p < lim and old_line[p] == new_line[p]:
            p += 1
        s = 0
        while s < lim - p and old_line[-1 - s] == new_line[-1 - s]:
            s += 1
        q = len(new_line) - s
        if p < q and spans_new:
            raw_a = spans_new[p][0]
            raw_b = spans_new[q - 1][1]
            diff_toks = _tokens_overlapping_raw_span(offsets, raw_a, raw_b)
        elif spans_new:
            anchor_pos = min(p, len(spans_new) - 1)
            raw_a = spans_new[max(0, anchor_pos - 1)][0]
            raw_b = spans_new[min(len(spans_new) - 1, anchor_pos + 1)][1]
            diff_toks = _tokens_overlapping_raw_span(offsets, raw_a, raw_b)
        if not diff_toks and new_toks:
            diff_toks = list(new_toks)
        assert diff_toks, f"Empty diverging_token_indices for edit row {row['id']}"
        for idx in diff_toks:
            weights[idx] = 8.0

    elif action_tool == "docs":
        q_res = _locate_json_string_char_spans(response, "query")
        if q_res and q_res[1]:
            ans_toks = _tokens_overlapping_raw_span(offsets, q_res[1][0][0], q_res[1][-1][1])
            for idx in ans_toks:
                weights[idx] = max(weights[idx], 2.0)

    elif action_tool == "final":
        a_res = _locate_json_string_char_spans(response, "answer")
        if a_res and a_res[1]:
            ans_toks = _tokens_overlapping_raw_span(offsets, a_res[1][0][0], a_res[1][-1][1])
            for idx in ans_toks:
                weights[idx] = max(weights[idx], 2.0)

    return {
        "prompt_tokens": len(prefix_ids),
        "response_tokens": len(target_ids),
        "total_tokens": len(prefix_ids) + len(target_ids),
        "answer_start": len(prefix_ids),
        "old_line": row.get("old_line"),
        "new_line": row.get("new_line"),
        "diverging_substring": row.get("diverging_substring"),
        "old_token_indices": old_toks,
        "new_token_indices": new_toks,
        "diverging_token_indices": diff_toks,
        "answer_literal_token_indices": ans_toks,
        "token_weights": weights,
    }


def _build_hard_negatives(tok: Tokenizer, row: dict, target_ids: list[int]) -> list[dict]:
    eos_id = tok.token_to_id("<eos>")
    im_end = tok.token_to_id("<|im_end|>")
    response = row["response"]
    action_tool = row["action_tool"]
    cat = row["category"]
    candidates: list[tuple[str, str]] = []

    if action_tool == "edit":
        rel = row["path"]
        old_line = row["old_line"]
        new_line = row["new_line"]
        # 1. new == old no-op copy
        candidates.append((
            "noop_copy",
            wire({"tool": "edit", "args": {"path": rel, "old": old_line, "new": old_line}}),
        ))
        # 2. wrong-line anchor edit
        for w_idx, anchor in enumerate(row.get("wrong_line_anchors") or []):
            candidates.append((
                f"wrong_line_anchor_{w_idx}",
                wire({"tool": "edit", "args": {"path": rel, "old": anchor, "new": new_line}}),
            ))
        # 3. premature final on broken code
        candidates.append((
            "premature_final",
            wire({"tool": "final", "args": {"answer": "Already correct; all visible tests pass.", "confidence": "high", "status": "complete"}}),
        ))

    elif action_tool == "final" and cat in ("working_control", "mt_working", "mt_clarify"):
        rel = row.get("path") or "src/app.py"
        anchor = row.get("noop_anchor_line")
        if anchor:
            candidates.append((
                "bogus_noop_edit",
                wire({"tool": "edit", "args": {"path": rel, "old": anchor, "new": anchor}}),
            ))
        bogus = row.get("bogus_edit")
        if isinstance(bogus, dict) and bogus.get("old") and bogus.get("new"):
            candidates.append((
                "bogus_mutated_edit",
                wire({"tool": "edit", "args": {"path": rel, "old": bogus["old"], "new": bogus["new"]}}),
            ))

    elif action_tool == "docs":
        q_str = parse_action(response)["args"]["query"]
        candidates.append((
            "contaminated_docs_args",
            wire({"tool": "docs", "args": {"query": q_str, "scope": row.get("scope", "local")}}),
        ))

    elif cat == "qa_direct":
        q_trunc = row.get("request", "What is the value?")[:140]
        candidates.append((
            "unnecessary_docs_lookup",
            wire({"tool": "docs", "args": {"query": q_trunc}}),
        ))

    elif action_tool == "final" and row.get("stage") == "answer":
        candidates.append((
            "false_abstention",
            wire({"tool": "final", "args": {"answer": "unknown", "confidence": "low", "status": "blocked"}}),
        ))

    elif action_tool == "final" and row.get("stage") == "abstain":
        candidates.append((
            "hallucinated_answer",
            wire({"tool": "final", "args": {"answer": "enabled", "confidence": "high", "status": "complete"}}),
        ))

    negs: list[dict] = []
    seen_bad: set[str] = set()
    for kind, bad_resp in candidates:
        if bad_resp == response or bad_resp in seen_bad:
            continue
        seen_bad.add(bad_resp)
        bad_ids = [*tok.encode(bad_resp, add_special_tokens=False).ids, im_end, eos_id]
        diff_pos = None
        for i in range(min(len(target_ids), len(bad_ids))):
            if target_ids[i] != bad_ids[i]:
                diff_pos = i
                break
        if diff_pos is None:
            continue
        negs.append({
            "kind": kind,
            "response": bad_resp,
            "first_diff_pos": diff_pos,
            "good_token_id": target_ids[diff_pos],
            "bad_token_id": bad_ids[diff_pos],
            "bad_response_ids": bad_ids,
        })
    return negs


def _process_split(tok: Tokenizer, raw_path: Path, max_tokens: int) -> tuple[list[dict], Counter, list[str]]:
    raw_rows = [json.loads(line) for line in raw_path.open(encoding="utf-8") if line.strip()]
    bad_episodes: set[str] = set()
    pre_tok: list[tuple[dict, list[int], object, list[int], int]] = []
    for row in raw_rows:
        msgs = row["messages"]
        resp = row["response"]
        _validate_messages(msgs)
        if CHAT_MARKER_RE.search(resp):
            raise ValueError(f"Chat marker in response: {row['id']}")
        act = parse_action(resp)
        if act["tool"] not in ACTIONS:
            raise ValueError(f"Unknown action tool: {act}")
        if act["tool"] == "docs":
            assert set(act["args"].keys()) == {"query"}, f"Docs extra keys leaked: {act}"
        if act["tool"] == "edit":
            assert act["args"]["old"] != act["args"]["new"], f"No-op positive edit: {row['id']}"
        prefix_ids, resp_enc, target_ids = _encode_prefix_and_target(tok, msgs, resp)
        total_tok = len(prefix_ids) + len(target_ids)
        if total_tok > max_tokens:
            bad_episodes.add(row["episode_id"])
        pre_tok.append((row, prefix_ids, resp_enc, target_ids, total_tok))

    kept: list[dict] = []
    seen_convs: set[str] = set()
    stats: Counter = Counter()
    stats["input_rows"] = len(raw_rows)
    stats["pruned_over_max_tokens_episodes"] = len(bad_episodes)

    for row, prefix_ids, resp_enc, target_ids, total_tok in pre_tok:
        if row["episode_id"] in bad_episodes:
            stats["dropped_rows_from_over_length_episodes"] += 1
            continue
        ck = _conversation_key(row["messages"])
        if ck in seen_convs:
            stats["dropped_dup_conv"] += 1
            continue
        seen_convs.add(ck)
        meta = _compute_token_metadata(tok, row, prefix_ids, resp_enc, target_ids)
        negs = _build_hard_negatives(tok, row, target_ids)

        out_row = {
            **row,
            "old_line": meta["old_line"],
            "new_line": meta["new_line"],
            "diverging_substring": meta["diverging_substring"],
            "trainer_meta": meta,
            "hard_negatives": negs,
        }
        kept.append(out_row)
        stats["kept_rows"] += 1
        stats[f"tool:{row['action_tool']}"] += 1
        stats[f"cat:{row['category']}"] += 1
        if total_tok <= 1152:
            stats["le_1152_tokens"] += 1
        stats["max_total_tokens"] = max(stats["max_total_tokens"], total_tok)

    return kept, stats, sorted(bad_episodes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=CORPUS_DIR)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--max-tokens", type=int, default=1536)
    args = parser.parse_args()

    t0 = time.monotonic()
    tok = Tokenizer.from_file(str(args.tokenizer))
    raw_train = args.out / "raw_train.jsonl"
    raw_dev = args.out / "raw_dev.jsonl"
    build_proof = json.loads((args.out / "BUILD-PROOF.json").read_text(encoding="utf-8"))
    excl_proof = json.loads((args.out / "EXCLUSION-PROOF.json").read_text(encoding="utf-8"))

    train_rows, train_stats, train_pruned_eps = _process_split(tok, raw_train, args.max_tokens)
    dev_rows, dev_stats, dev_pruned_eps = _process_split(tok, raw_dev, args.max_tokens)

    # Strict cross-split checks matching posttrain_code.read_examples()
    train_prompt_keys = {_prompt_key(r["messages"][1]["content"]) for r in train_rows}
    dev_prompt_keys = {_prompt_key(r["messages"][1]["content"]) for r in dev_rows}
    prompt_overlap = train_prompt_keys & dev_prompt_keys
    if prompt_overlap:
        raise AssertionError(f"Cross-split prompt overlap detected ({len(prompt_overlap)}): {list(prompt_overlap)[:3]}")

    train_fams = {r["family"] for r in train_rows}
    dev_fams = {r["family"] for r in dev_rows}
    fam_overlap = train_fams & dev_fams
    if fam_overlap:
        raise AssertionError(f"Cross-split family overlap detected ({len(fam_overlap)})")

    train_convs = {_conversation_key(r["messages"]) for r in train_rows}
    dev_convs = {_conversation_key(r["messages"]) for r in dev_rows}
    if train_convs & dev_convs:
        raise AssertionError("Cross-split conversation key overlap detected")

    # Assert zero incomplete episodes and recompute exact post-filter counts directly from kept rows
    for split_name, srows in (("train", train_rows), ("dev", dev_rows)):
        mt_eps_tools: dict[str, list[str]] = {}
        for r in srows:
            if r["category"].startswith("mt_"):
                mt_eps_tools.setdefault(r["episode_id"], []).append(r["action_tool"])
        incomplete = [eid for eid, tools in mt_eps_tools.items() if tools[-1] != "final"]
        assert not incomplete, f"Incomplete {split_name} multi-turn episodes without final turn: {incomplete[:5]}"

    def _summarize_split_counts(srows: list[dict]):
        cf_rows = [r for r in srows if r["stage"] in ("single_edit", "single_final")]
        cf_funcs = {r["family"] for r in cf_rows}
        cf_cats = Counter(r["category"] for r in cf_rows)
        mt_rows = [r for r in srows if r["category"].startswith("mt_")]
        mt_eps = {}
        for r in mt_rows:
            ep = r["episode_id"]
            if ep not in mt_eps:
                if r["category"] == "mt_two_edit":
                    kind = "mt_two_edit_authored" if "/auth_" in ep else "mt_two_edit_natural"
                else:
                    kind = r["category"]
                mt_eps[ep] = kind
        mt_ep_counts = Counter(mt_eps.values())
        qa_rows = [r for r in srows if r["category"].startswith("qa_")]
        return {
            "cf_functions": len(cf_funcs),
            "cf_rows": len(cf_rows),
            "cf_categories": dict(cf_cats),
            "mt_episodes": dict(mt_ep_counts),
            "mt_total_episodes": len(mt_eps),
            "mt_two_edit_episodes": mt_ep_counts["mt_two_edit_authored"] + mt_ep_counts["mt_two_edit_natural"],
            "mt_rows": len(mt_rows),
            "qa_rows": len(qa_rows),
        }

    tr_sum = _summarize_split_counts(train_rows)
    dv_sum = _summarize_split_counts(dev_rows)
    total_cf_funcs = tr_sum["cf_functions"] + dv_sum["cf_functions"]
    total_mt_eps = tr_sum["mt_total_episodes"] + dv_sum["mt_total_episodes"]
    total_two_edit = tr_sum["mt_two_edit_episodes"] + dv_sum["mt_two_edit_episodes"]
    assert total_cf_funcs >= 300, f"Final cf functions {total_cf_funcs} < 300"
    assert total_mt_eps >= 150, f"Final multi-turn episodes {total_mt_eps} < 150"
    assert total_two_edit >= 40, f"Final two-edit episodes {total_two_edit} < 40"
    assert dv_sum["mt_two_edit_episodes"] >= 5 and dv_sum["mt_total_episodes"] >= 25, (dv_sum, dev_pruned_eps)

    # Sanity verify every edit row has diverging tokens + hard negatives
    edit_train = [r for r in train_rows if r["action_tool"] == "edit"]
    edit_dev = [r for r in dev_rows if r["action_tool"] == "edit"]
    assert all(len(r["trainer_meta"]["diverging_token_indices"]) >= 1 for r in edit_train + edit_dev)
    assert all(any(n["kind"] == "noop_copy" for n in r["hard_negatives"]) for r in edit_train + edit_dev)
    assert all(any(n["kind"] == "premature_final" for n in r["hard_negatives"]) for r in edit_train + edit_dev)

    train_out = args.out / "train.jsonl"
    dev_out = args.out / "dev.jsonl"
    with train_out.open("w", encoding="utf-8", newline="\n") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with dev_out.open("w", encoding="utf-8", newline="\n") as f:
        for r in dev_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    facts_path = args.out / "facts.jsonl"
    frozen = {
        "schema_version": "orrery-round12-corpus-v1",
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "tokenizer_path": str(args.tokenizer),
        "tokenizer_sha256": _sha256_file(args.tokenizer),
        "max_tokens": args.max_tokens,
        "counts": {
            "train_rows": len(train_rows),
            "dev_rows": len(dev_rows),
            "total_rows": len(train_rows) + len(dev_rows),
            "facts_count": build_proof["qa"]["facts_count"],
            "pruned_over_max_tokens_episodes": {"train": train_pruned_eps, "dev": dev_pruned_eps},
            "counterfactual": {
                "train_functions": tr_sum["cf_functions"],
                "dev_functions": dv_sum["cf_functions"],
                "total_functions": total_cf_funcs,
                "train_rows": tr_sum["cf_rows"],
                "dev_rows": dv_sum["cf_rows"],
                "train_categories": tr_sum["cf_categories"],
                "dev_categories": dv_sum["cf_categories"],
                "total_categories": dict(Counter(tr_sum["cf_categories"]) + Counter(dv_sum["cf_categories"])),
            },
            "multi_turn": {
                "train_episodes": tr_sum["mt_episodes"],
                "dev_episodes": dv_sum["mt_episodes"],
                "total_episodes": total_mt_eps,
                "total_two_edit_episodes": total_two_edit,
                "train_rows": tr_sum["mt_rows"],
                "dev_rows": dv_sum["mt_rows"],
            },
            "qa": {
                "facts_count": build_proof["qa"]["facts_count"],
                "train_rows": tr_sum["qa_rows"],
                "dev_rows": dv_sum["qa_rows"],
                "train_fields": build_proof["qa"]["train_fields"],
                "dev_fields": build_proof["qa"]["dev_fields"],
            },
            "train_stats": dict(train_stats),
            "dev_stats": dict(dev_stats),
        },
        "files": {
            "train.jsonl": {"sha256": _sha256_file(train_out), "bytes": train_out.stat().st_size, "rows": len(train_rows)},
            "dev.jsonl": {"sha256": _sha256_file(dev_out), "bytes": dev_out.stat().st_size, "rows": len(dev_rows)},
            "facts.jsonl": {"sha256": _sha256_file(facts_path), "bytes": facts_path.stat().st_size, "rows": build_proof["qa"]["facts_count"]},
            "EXCLUSION-PROOF.json": {"sha256": _sha256_file(args.out / "EXCLUSION-PROOF.json")},
            "BUILD-PROOF.json": {"sha256": _sha256_file(args.out / "BUILD-PROOF.json")},
        },
        "exclusions": excl_proof,
        "disjointness_verified": {
            "train_vs_dev_prompt_keys": 0,
            "train_vs_dev_families": 0,
            "train_vs_dev_conversation_keys": 0,
        },
        "trainer_contract": {
            "base_keys": ["messages", "response", "action_tool", "category", "stage", "family", "source_identity", "old_line", "new_line", "diverging_substring"],
            "trainer_meta_keys": [
                "prompt_tokens",
                "response_tokens",
                "total_tokens",
                "answer_start",
                "old_token_indices",
                "new_token_indices",
                "diverging_token_indices",
                "answer_literal_token_indices",
                "token_weights",
            ],
            "weight_policy": {
                "diverging_changed_tokens_in_new": 8.0,
                "old_anchor_and_answer_literal_tokens": 2.0,
                "other_new_tokens": 1.5,
                "default_response_tokens": 1.0,
            },
            "hard_negative_item_keys": [
                "kind",
                "response",
                "first_diff_pos",
                "good_token_id",
                "bad_token_id",
                "bad_response_ids",
            ],
        },
    }
    frozen_path = args.out / "CORPUS-FROZEN.json"
    frozen_path.write_text(json.dumps(frozen, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({
        "train_rows": len(train_rows),
        "dev_rows": len(dev_rows),
        "train_sha256": frozen["files"]["train.jsonl"]["sha256"],
        "dev_sha256": frozen["files"]["dev.jsonl"]["sha256"],
        "frozen_sha256": _sha256_file(frozen_path),
        "train_stats": dict(train_stats),
        "dev_stats": dict(dev_stats),
    }, indent=2))


if __name__ == "__main__":
    main()
