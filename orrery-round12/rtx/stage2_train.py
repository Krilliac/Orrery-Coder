"""Stage-2 Rank-32 LoRA post-training on Round-12 counterfactual, multi-turn, QA, and All-Around corpora."""
from __future__ import annotations

import argparse
from array import array
from collections import Counter, defaultdict
import difflib
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import sys
import time

os.environ.update(
    OMP_NUM_THREADS="2",
    MKL_NUM_THREADS="2",
    HF_HUB_OFFLINE="1",
    TOKENIZERS_PARALLELISM="false",
)

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]
REPO = WORK / "publish-orrery" / "repository"
ROUND11 = WORK / "orrery-round11"
CORPUS_DIR = WORK / "orrery-round12" / "corpus"
ALL_AROUND_DIR = WORK / "orrery-round12" / "branches" / "all_around_corpus"
WASM_SITE = Path(r"D:\CodexScratch\orrery-coder-20261201\eval\wasm\runtime-env\Lib\site-packages")
WASM_RUNTIME = Path(r"D:\CodexScratch\orrery-coder-20261201\eval\wasm\runtime")

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(WASM_SITE) not in sys.path:
    sys.path.append(str(WASM_SITE))

from orrery.eval_coder import source_from_completion
from orrery.tool_protocol import parse_action, wire

TARGET_PROJECTIONS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
    os.replace(tmp, path)


def file_sha256(path: Path) -> str:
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
    preferred = [
        ln for ln in candidates
        if any(kw in ln for kw in ("return ", "def ", "=", "if ", "for ", "while ", "elif "))
    ]
    pool = preferred if preferred else candidates
    idx = int(hashlib.sha256(old_str.encode("utf8")).hexdigest()[:8], 16) % len(pool)
    choice = pool[idx]
    if choice == new_str and len(pool) > 1:
        choice = pool[(idx + 1) % len(pool)]
    return choice


def compute_token_weights(
    response: str,
    stage: str,
    target_format: str,
    tok,
    answer_len: int,
    tail_len: int,
) -> list[float]:
    weights = [1.0] * (answer_len + tail_len)
    if target_format != "tool":
        if stage == "assisted_qa":
            for ti in range(answer_len):
                weights[ti] = 2.0
        return weights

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
                div_ranges.append((new_spans[max(0, idx - 1)][0], new_spans[idx][1]))
            else:
                div_ranges.append((ni, ne))

        for ti, (ts, te) in enumerate(offsets):
            if any(ts < re and te > rs for rs, re in div_ranges):
                weights[ti] = 8.0
            elif ts < oe and te > oi:
                weights[ti] = 2.0
    elif tool == "final" and stage in ("answer", "direct", "abstain", "mt_final", "mt_clarify"):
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


def _first_diff(pos_target: list[int], neg_target: list[int]) -> tuple[int, int, int] | None:
    for i, (g, b) in enumerate(zip(pos_target, neg_target)):
        if g != b:
            return i, pos_target[i], neg_target[i]
    return None


def build_hard_negatives(
    row: dict,
    pos_target: list[int],
    tail: list[int],
    tok,
) -> list[dict]:
    built = []
    target_format = row.get("target_format", "tool")

    # 1. Use precomputed hard_negatives when supplied (orrery-round12/corpus).
    if isinstance(row.get("hard_negatives"), list) and row["hard_negatives"]:
        for hn in row["hard_negatives"]:
            neg_resp = hn.get("response")
            if not isinstance(neg_resp, str) or not neg_resp:
                continue
            neg_target = tok.encode(neg_resp, add_special_tokens=False) + tail
            diff = _first_diff(pos_target, neg_target)
            if diff is None:
                continue
            first_d, good_tok, bad_tok = diff
            built.append({
                "kind": str(hn.get("kind", "precomputed")),
                "first_d": first_d,
                "good_tok": good_tok,
                "bad_tok": bad_tok,
            })
        return built

    # 2. For plain chat rows (all_around), prevent JSON tool-envelope leakage!
    if target_format == "chat":
        snippet = row["response"].strip().splitlines()[0][:64] or "answer"
        leak_resp = wire({"tool": "final", "args": {"answer": snippet, "confidence": "high", "status": "complete"}})
        neg_target = tok.encode(leak_resp, add_special_tokens=False) + tail
        diff = _first_diff(pos_target, neg_target)
        if diff is not None:
            built.append({
                "kind": "json_leak",
                "first_d": diff[0],
                "good_tok": diff[1],
                "bad_tok": diff[2],
            })
        return built

    # 3. Tool-mode fallback (e.g., all_around curious_calibrated or R11 replay).
    stage = row.get("stage", "")
    action = parse_action(row["response"])
    tool = action["tool"]
    args = action["args"]
    alts: list[tuple[str, str]] = []

    if tool == "edit":
        old_s, new_s = args["old"], args["new"]
        if old_s != new_s:
            alts.append(("noop_copy", wire({"tool": "edit", "args": {**args, "new": old_s}})))
        source = row.get("source") or _extract_read_source(row.get("messages", []))
        wrong_old = _pick_wrong_anchor(source, old_s, new_s)
        if wrong_old is not None:
            wrong_new = new_s if wrong_old != new_s else wrong_old + "\n"
            alts.append(("wrong_anchor", wire({"tool": "edit", "args": {"path": args["path"], "old": wrong_old, "new": wrong_new}})))
        alts.append(("wrong_tool", wire({"tool": "final", "args": {"answer": "Already correct.", "confidence": "high", "status": "complete"}})))
    elif stage in ("working", "single_final") and tool == "final":
        source = row.get("source") or _extract_read_source(row.get("messages", []))
        line = None
        if source:
            lines = [ln for ln in source.splitlines(keepends=True) if ln.strip()]
            if lines:
                line = lines[min(len(lines) - 1, 1)]
        alts.append(("wrong_tool", wire({"tool": "edit", "args": {"path": row.get("path", "solution.py"), "old": line or "x", "new": line or "x"}})))
    elif tool == "docs":
        alts.append(("bad_schema", wire({"tool": "docs", "args": {**args, "confidence": "high", "status": "complete"}})))
        alts.append(("wrong_tool", wire({"tool": "final", "args": {"answer": "unknown", "confidence": "low", "status": "blocked"}})))
    elif stage == "answer":
        alts.append(("wrong_abstain", wire({"tool": "final", "args": {"answer": "unknown", "confidence": "low", "status": "blocked"}})))
    elif stage == "abstain" and str(args.get("answer", "")) == "unknown":
        alts.append(("wrong_answer", wire({"tool": "final", "args": {"answer": "0", "confidence": "high", "status": "complete"}})))
    elif stage == "direct":
        alts.append(("wrong_docs", wire({"tool": "docs", "args": {"query": row.get("request", "answer")}})))

    for kind, neg_resp in alts:
        neg_target = tok.encode(neg_resp, add_special_tokens=False) + tail
        diff = _first_diff(pos_target, neg_target)
        if diff is not None:
            built.append({
                "kind": kind,
                "first_d": diff[0],
                "good_tok": diff[1],
                "bad_tok": diff[2],
            })
    return built


def load_examples(path: Path, tok, max_length: int, source_tag: str) -> list[dict]:
    from orrery.posttrain_code import encode_conversation, encode_pair

    tail = [tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id]
    result = []
    skipped_len = 0
    skipped_noop = 0
    with path.open(encoding="utf8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            fmt = row.get("target_format", "tool")
            is_tool = fmt == "tool"
            if is_tool:
                act = parse_action(row["response"])
                if act["tool"] == "edit" and act["args"]["old"] == act["args"]["new"]:
                    skipped_noop += 1
                    continue
            if "messages" in row:
                item = encode_conversation(tok, row["messages"], row["response"], max_length, tool_mode=is_tool)
            else:
                item = encode_pair(tok, row["prompt"], row["response"], max_length, tool_mode=is_tool)
            if item is None:
                skipped_len += 1
                continue
            first = next(i for i, x in enumerate(item["labels"]) if x != -100)
            pos_target = item["input_ids"][first:]
            answer_len = len(pos_target) - len(tail)
            stage = row.get("stage", row.get("category", "unknown"))
            tm_weights = (row.get("trainer_meta") or {}).get("token_weights")
            if isinstance(tm_weights, list) and len(tm_weights) == len(pos_target):
                weights = [float(w) for w in tm_weights]
                if fmt == "tool" and row.get("action_tool") == "docs":
                    q_w = compute_token_weights(row["response"], stage, fmt, tok, answer_len, len(tail))
                    weights = [max(a, b) for a, b in zip(weights, q_w)]
            else:
                weights = compute_token_weights(row["response"], stage, fmt, tok, answer_len, len(tail))
            negs = build_hard_negatives(row, pos_target, tail, tok)
            result.append({
                "id": row["id"],
                "source_tag": source_tag,
                "category": row.get("category", stage),
                "stage": stage,
                "target_format": fmt,
                "family": row.get("family"),
                "input_ids": array("I", item["input_ids"]),
                "answer_start": first,
                "target_tokens": item["target_tokens"],
                "weights": weights,
                "negatives": negs,
                "raw_row": row if source_tag in ("r12_dev", "aa_dev") else None,
            })
    print(json.dumps({
        "loaded": str(path.relative_to(WORK)),
        "kept": len(result),
        "skipped_len": skipped_len,
        "skipped_noop": skipped_noop,
        "stages": dict(Counter(r["stage"] for r in result)),
    }), flush=True)
    return result


def evaluate_all_around_dev(
    net,
    tok,
    aa_dev_items: list[dict],
    aa_dev_rows: list[dict],
    *,
    synth_limit: int = 24,
    max_synth_tokens: int = 512,
    device: str = "cuda",
) -> dict:
    import torch
    import torch.nn.functional as F
    from orrery.wasm_python_eval import WasmPythonJudge

    net.eval()
    cap = float(net.config.logit_softcap)

    def ce_cat(cat_set: set[str]) -> float:
        sub = [r for r in aa_dev_items if r["category"] in cat_set]
        if not sub:
            return 0.0
        vals = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            for r in sub:
                ids = torch.tensor([list(r["input_ids"])], dtype=torch.long, device=device)
                first = r["answer_start"]
                h = net.model(input_ids=ids, use_cache=False).last_hidden_state[0, first - 1:-1]
                logits = cap * torch.tanh(F.linear(h, net.lm_head.weight).float() / cap)
                vals.append(float(F.cross_entropy(logits, ids[0, first:])))
        return round(sum(vals) / len(vals), 4)

    stop = [tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")]
    synth_rows = [r for r in aa_dev_rows if r["category"] == "python_synthesis"]
    if synth_limit < len(synth_rows):
        # Prefer shorter-reference synthesis tasks during training checkpoints so eval stays bounded.
        synth_rows = sorted(synth_rows, key=lambda r: len(r["response"]))[:synth_limit]
    assist_rows = [r for r in aa_dev_rows if r["category"] == "assisted_plain_qa"]

    @torch.no_grad()
    def gen_chat(messages: list[dict], max_new_tokens: int = 384) -> str:
        ids_list = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False)
        ids = torch.tensor([ids_list], device=device)
        net.eval()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            reply = net.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                eos_token_id=stop,
                pad_token_id=tok.pad_token_id,
            )
        return tok.decode(reply[0, len(ids_list):], skip_special_tokens=True).strip()

    synth_passed = 0
    synth_leaks = 0
    judge = WasmPythonJudge(WASM_RUNTIME, seconds=1, fuel=3_000_000_000, memory_mib=192, output_bytes=1600)
    try:
        for row in synth_rows:
            raw = gen_chat([{"role": "user", "content": row["prompt"]}], max_new_tokens=max_synth_tokens)
            if '{"tool"' in raw or '"tool":' in raw:
                synth_leaks += 1
            try:
                src = source_from_completion(raw)
                res = judge.check(src, row["tests"])
                if res.get("passed") is True:
                    synth_passed += 1
            except Exception:
                pass
    finally:
        judge.close()

    assist_exact = 0
    assist_leaks = 0
    for row in assist_rows:
        raw = gen_chat(row["messages"], max_new_tokens=48)
        if '{"tool"' in raw or '"tool":' in raw:
            assist_leaks += 1
        if raw.strip() == row["response"].strip():
            assist_exact += 1

    return {
        "aa_synth_ce": ce_cat({"python_synthesis"}),
        "aa_assisted_ce": ce_cat({"assisted_plain_qa"}),
        "aa_multilang_ce": ce_cat({"multilang_cpp", "multilang_csharp", "multilang_bash", "multilang_powershell"}),
        "aa_curious_ce": ce_cat({"curious_calibrated"}),
        "aa_synth_passed": synth_passed,
        "aa_synth_total": len(synth_rows),
        "aa_synth_json_leaks": synth_leaks,
        "aa_assisted_exact": assist_exact,
        "aa_assisted_total": len(assist_rows),
        "aa_assisted_json_leaks": assist_leaks,
    }


def evaluate_r12_dev_subset(
    net,
    tok,
    r12_dev_items: list[dict],
    *,
    edit_limit: int = 16,
    work_limit: int = 8,
    mt_limit: int = 12,
    device: str = "cuda",
) -> dict:
    import torch
    import torch.nn.functional as F

    net.eval()
    cap = float(net.config.logit_softcap)
    stop = [tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")]

    def ce_on(stage_filter: set[str], limit: int = 32) -> float:
        sub = [r for r in r12_dev_items if r["stage"] in stage_filter][:limit]
        if not sub:
            return 0.0
        vals = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            for r in sub:
                ids = torch.tensor([list(r["input_ids"])], dtype=torch.long, device=device)
                first = r["answer_start"]
                h = net.model(input_ids=ids, use_cache=False).last_hidden_state[0, first - 1:-1]
                logits = cap * torch.tanh(F.linear(h, net.lm_head.weight).float() / cap)
                vals.append(float(F.cross_entropy(logits, ids[0, first:])))
        return round(sum(vals) / len(vals), 4)

    edit_rows = [r for r in r12_dev_items if r["stage"] == "single_edit"][:edit_limit]
    work_rows = [r for r in r12_dev_items if r["stage"] == "single_final"][:work_limit]
    mt_rows = [r for r in r12_dev_items if r["stage"] in ("mt_edit1", "mt_edit2")][:mt_limit]

    @torch.no_grad()
    def greedy(messages: list[dict]) -> str:
        prefix = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False)
        ids = torch.tensor([prefix], device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            reply = net.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                max_new_tokens=192,
                do_sample=False,
                use_cache=True,
                eos_token_id=stop,
                pad_token_id=tok.pad_token_id,
            )
        return tok.decode(reply[0, len(prefix):], skip_special_tokens=True).strip()

    edit_changed = 0
    edit_noop = 0
    edit_exact_old = 0
    edit_exact_match = 0
    for r in edit_rows:
        raw_r = r["raw_row"]
        out = greedy(raw_r["messages"])
        try:
            act = parse_action(out)
            if act["tool"] == "edit":
                if act["args"].get("old") == raw_r.get("old_line"):
                    edit_exact_old += 1
                    if act["args"].get("new") == raw_r.get("new_line"):
                        edit_exact_match += 1
                if act["args"].get("old") != act["args"].get("new"):
                    edit_changed += 1
                else:
                    edit_noop += 1
        except ValueError:
            pass

    mt_changed = 0
    mt_noop = 0
    mt_exact_match = 0
    for r in mt_rows:
        raw_r = r["raw_row"]
        out = greedy(raw_r["messages"])
        try:
            act = parse_action(out)
            if act["tool"] == "edit":
                if act["args"].get("old") == raw_r.get("old_line") and act["args"].get("new") == raw_r.get("new_line"):
                    mt_exact_match += 1
                if act["args"].get("old") != act["args"].get("new"):
                    mt_changed += 1
                else:
                    mt_noop += 1
        except ValueError:
            pass

    work_ok = 0
    for r in work_rows:
        out = greedy(r["raw_row"]["messages"])
        try:
            act = parse_action(out)
            if act["tool"] == "final" and act["args"].get("status", "complete") == "complete":
                work_ok += 1
        except ValueError:
            pass

    return {
        "r12_single_edit_ce": ce_on({"single_edit"}, 40),
        "r12_mt_edit_ce": ce_on({"mt_edit1", "mt_edit2"}, 32),
        "r12_qa_ce": ce_on({"docs", "answer", "direct", "abstain"}, 40),
        "r12_single_edit_changed": edit_changed,
        "r12_single_edit_noop": edit_noop,
        "r12_single_edit_exact_old": edit_exact_old,
        "r12_single_edit_exact_match": edit_exact_match,
        "r12_single_edit_total": len(edit_rows),
        "r12_mt_edit_changed": mt_changed,
        "r12_mt_edit_noop": mt_noop,
        "r12_mt_edit_exact_match": mt_exact_match,
        "r12_mt_edit_total": len(mt_rows),
        "r12_working_ok": work_ok,
        "r12_working_total": len(work_rows),
    }


def evaluate_dev_suite(
    net,
    tok,
    actor,
    dev_mod,
    paired_mod,
    r12_dev_items: list[dict],
    aa_dev_items: list[dict],
    aa_dev_rows: list[dict],
    cached_r11: dict | None = None,
    *,
    fast: bool = False,
) -> dict:
    if cached_r11 is not None:
        first = cached_r11["ordinary"]
        second = cached_r11["paired"]
    else:
        first = dev_mod.balanced_development(actor)
        second = paired_mod.assess(actor)
    if fast:
        r12_m = evaluate_r12_dev_subset(net, tok, r12_dev_items, edit_limit=8, work_limit=4, mt_limit=8)
        aa_m = evaluate_all_around_dev(net, tok, aa_dev_items, aa_dev_rows, synth_limit=8, max_synth_tokens=280)
    else:
        r12_m = evaluate_r12_dev_subset(net, tok, r12_dev_items, edit_limit=16, work_limit=8, mt_limit=12)
        aa_m = evaluate_all_around_dev(net, tok, aa_dev_items, aa_dev_rows, synth_limit=24, max_synth_tokens=512)
    metrics = {
        "grounded": first["metrics"]["grounded"],
        "abstained": first["metrics"]["abstained"],
        "direct": first["metrics"]["direct"],
        "ordinary_repairs": first["metrics"]["repaired"],
        "ordinary_working": first["metrics"]["working"],
        "paired_repairs": second["metrics"]["repairs"],
        "paired_working": second["metrics"]["working"],
        "paired_complete": second["metrics"]["fully_solved_families"],
        **r12_m,
        **aa_m,
    }
    return {"metrics": metrics, "ordinary": first, "paired": second}


def selection_key(m: dict) -> tuple:
    working_ok = int(m["ordinary_working"] == 2 and m["paired_working"] == 8 and m["r12_working_ok"] == m["r12_working_total"])
    qa_ok = int(m["grounded"] == 8 and m["abstained"] == 2 and m["direct"] == 2)
    repairs = m["ordinary_repairs"] + m["paired_repairs"]
    exact_r12 = m["r12_single_edit_exact_match"] + m["r12_mt_edit_exact_match"]
    return (
        working_ok,
        qa_ok,
        repairs + exact_r12 + m["aa_synth_passed"] + m["aa_assisted_exact"],
        m["r12_single_edit_changed"] + m["r12_mt_edit_changed"] - m["r12_single_edit_noop"] - m["r12_mt_edit_noop"],
        -m["aa_synth_json_leaks"] - m["aa_assisted_json_leaks"],
        -m["r12_single_edit_ce"] - m["r12_mt_edit_ce"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=ROUND11 / "full-training" / "step-1536")
    p.add_argument("--init-adapter", type=Path, default=None)
    p.add_argument("--init-scale", type=float, default=1.0)
    p.add_argument("--out", type=Path, default=HERE / "stage2")
    p.add_argument("--steps", type=int, default=576)
    p.add_argument("--minutes", type=float, default=19.2)
    p.add_argument("--lr", type=float, default=2.0e-5)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--beta", type=float, default=0.35)
    p.add_argument("--margin", type=float, default=1.5)
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--eval-every", type=int, default=288)
    p.add_argument("--seed", type=int, default=120202)
    p.add_argument("--skip-r11-baseline-eval", action="store_true")
    args = p.parse_args()

    if not 2 <= args.steps <= 2048 or not 1.0 <= args.minutes <= 20.0:
        raise ValueError("Stage-2 bounds exceeded")

    # Verify frozen corpus & all-around manifests upfront.
    corpus_frozen = json.loads((CORPUS_DIR / "CORPUS-FROZEN.json").read_text(encoding="utf8"))
    aa_frozen = json.loads((ALL_AROUND_DIR / "ALL-AROUND-FROZEN.json").read_text(encoding="utf8"))

    r12_train_path = CORPUS_DIR / "train.jsonl"
    r12_dev_path = CORPUS_DIR / "dev.jsonl"
    aa_train_path = ALL_AROUND_DIR / "all_around_train.jsonl"
    aa_dev_path = ALL_AROUND_DIR / "all_around_dev.jsonl"

    def _frozen_sha(manifest: dict, filename: str) -> str | None:
        if "files" in manifest and isinstance(manifest["files"], dict):
            entry = manifest["files"].get(filename)
            if isinstance(entry, dict) and "sha256" in entry:
                return entry["sha256"]
            if isinstance(entry, str):
                return entry
        return manifest.get(f"{filename.removesuffix('.jsonl')}_sha256")

    for path, manifest in [
        (r12_train_path, corpus_frozen),
        (r12_dev_path, corpus_frozen),
        (aa_train_path, aa_frozen),
        (aa_dev_path, aa_frozen),
    ]:
        expected = _frozen_sha(manifest, path.name)
        if expected and file_sha256(path) != expected:
            raise ValueError(f"Frozen SHA mismatch for {path}")

    args.out.mkdir(parents=True, exist_ok=True)
    save_json(args.out / "config_run.json", {
        "model": str(args.model.resolve()),
        "init_adapter": str(args.init_adapter.resolve()) if args.init_adapter else None,
        "init_scale": args.init_scale,
        "steps": args.steps,
        "minutes": args.minutes,
        "lr": args.lr,
        "grad_accum": args.grad_accum,
        "rank": args.rank,
        "beta": args.beta,
        "margin": args.margin,
        "max_length": args.max_length,
        "eval_every": args.eval_every,
        "seed": args.seed,
        "corpus_frozen_sha256": file_sha256(CORPUS_DIR / "CORPUS-FROZEN.json"),
        "all_around_frozen_sha256": file_sha256(ALL_AROUND_DIR / "ALL-AROUND-FROZEN.json"),
    })

    import torch
    from torch.nn import functional as F
    from torch.utils.checkpoint import checkpoint
    from safetensors.torch import load_file, save_file
    from transformers import PreTrainedTokenizerFast
    from orrery.modeling_orrery import OrreryForCausalLM, set_attention_backend
    from orrery.posttrain_code import collate_examples, configure_chat_tokenizer
    from orrery.sparse_lowrank import LowRankDownProjection

    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    rng = random.Random(args.seed)

    tok = configure_chat_tokenizer(
        PreTrainedTokenizerFast.from_pretrained(args.model, local_files_only=True),
        True,
    )

    r12_train = load_examples(r12_train_path, tok, args.max_length, "r12_train")
    r12_dev = load_examples(r12_dev_path, tok, args.max_length, "r12_dev")
    aa_train = load_examples(aa_train_path, tok, args.max_length, "aa_train")
    aa_dev_items = load_examples(aa_dev_path, tok, args.max_length, "aa_dev")
    aa_dev_raw = [json.loads(l) for l in aa_dev_path.read_text(encoding="utf8").splitlines() if l.strip()]
    r11_paired = load_examples(ROUND11 / "refinement" / "corpus" / "train.jsonl", tok, args.max_length, "r11_paired")
    r11_admitted = load_examples(ROUND11 / "quality" / "admitted" / "train.jsonl", tok, args.max_length, "r11_admitted")

    # Build stratified pools.
    r12_single_edit = [r for r in r12_train if r["stage"] == "single_edit"]
    r12_single_final = [r for r in r12_train if r["stage"] == "single_final"]
    r12_mt_edit = [r for r in r12_train if r["stage"] in ("mt_edit1", "mt_edit2")]
    r12_mt_other = [r for r in r12_train if r["stage"].startswith("mt_") and r["stage"] not in ("mt_edit1", "mt_edit2")]
    r12_qa_main = [r for r in r12_train if r["stage"] in ("docs", "answer")]
    r12_qa_edge = [r for r in r12_train if r["stage"] in ("direct", "abstain")]

    aa_code = [r for r in aa_train if r["category"] == "python_synthesis" or r["category"].startswith("multilang_")]
    aa_assisted = [r for r in aa_train if r["category"] in ("assisted_plain_qa", "plain_coding_qa")]
    aa_used_ids = {r["id"] for r in aa_code} | {r["id"] for r in aa_assisted}
    aa_curious = [r for r in aa_train if r["id"] not in aa_used_ids]
    r11_pool_code = [r for r in r11_paired + r11_admitted if r["stage"] in ("code", "working")]
    r11_pool_qa = [r for r in r11_admitted if r["stage"] not in ("code", "working")]

    net = OrreryForCausalLM.from_pretrained(args.model, dtype=torch.float32, local_files_only=True).to("cuda")
    net.tie_weights()

    # Optionally fold Stage-1 adapter cleanly into base weights before attaching fresh Stage-2 Rank-32 LoRA.
    if args.init_adapter is not None:
        init_sd = load_file(str(args.init_adapter), device="cuda")
        with torch.no_grad():
            for name, mod in net.named_modules():
                if isinstance(mod, torch.nn.Linear):
                    ak, bk = name + ".lora_A", name + ".lora_B"
                    if ak in init_sd and bk in init_sd:
                        mod.weight.add_((init_sd[bk].float() @ init_sd[ak].float()) * float(args.init_scale))
        print(json.dumps({"folded_init_adapter": str(args.init_adapter), "init_scale": args.init_scale}), flush=True)

    net.requires_grad_(False)
    set_attention_backend(net, "cudnn")

    wrapped = 0
    for name, layer in list(net.named_modules()):
        if name.startswith("model.trunk.") and name.rsplit(".", 1)[-1] in TARGET_PROJECTIONS and isinstance(layer, torch.nn.Linear):
            owner, leaf = name.rsplit(".", 1)
            setattr(net.get_submodule(owner), leaf, LowRankDownProjection(layer, args.rank))
            wrapped += 1
    params = {n: param for n, param in net.named_parameters() if param.requires_grad}
    if wrapped != 140 or len(params) != 280:
        raise ValueError(f"Adapter count mismatch: {wrapped}/{len(params)}")
    net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    dev_mod = load_module("r12_stage2_assess", ROUND11 / "growth" / "assess.py")
    paired_mod = load_module("r12_stage2_paired", ROUND11 / "refinement" / "paired_eval.py")
    actor = dev_mod.actor_for(net, tok, "cuda")

    # Measure baseline dev suite across R11 + R12 + All-Around (fast mode) before training!
    started = time.monotonic()
    cached_r11 = None
    if args.skip_r11_baseline_eval and args.init_adapter is None and (ROUND11 / "device-comparison" / "workstation.json").is_file():
        cached_r11 = json.loads((ROUND11 / "device-comparison" / "workstation.json").read_text(encoding="utf8"))
    baseline = evaluate_dev_suite(net, tok, actor, dev_mod, paired_mod, r12_dev, aa_dev_items, aa_dev_raw, cached_r11=cached_r11, fast=True)
    save_json(args.out / "before.json", baseline)
    baseline_m = baseline["metrics"]
    print(json.dumps({"stage": "baseline", "cached_r11": cached_r11 is not None, "metrics": baseline_m, "elapsed_s": round(time.monotonic() - started, 1)}), flush=True)

    def _weighted_head_ce(hidden_chunk, lm_weight, target_chunk, weight_chunk, cap: float):
        logits = F.linear(hidden_chunk, lm_weight).float()
        if cap > 0:
            logits = cap * torch.tanh(logits / cap)
        nll = F.cross_entropy(logits, target_chunk, reduction="none")
        return (nll * weight_chunk).sum()

    def compute_microbatch_loss(rows: list[dict]):
        batch = collate_examples(rows, tok.pad_token_id, torch.device("cuda"), causal_right_padding=True)
        device = batch["input_ids"].device
        cap = float(net.config.logit_softcap)
        ce_losses = []
        margin_losses = []
        deltas = defaultdict(list)

        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            hidden = net.model(input_ids=batch["input_ids"], attention_mask=None, use_cache=False).last_hidden_state
            lm_w = net.lm_head.weight

            for i, row in enumerate(rows):
                first = row["answer_start"]
                end = len(row["input_ids"])
                states = hidden[i, first - 1:end - 1]
                targets = batch["input_ids"][i, first:end]
                w_tensor = torch.tensor(row["weights"], dtype=torch.float32, device=device)

                total_w_nll = states.new_zeros((), dtype=torch.float32)
                for pos in range(0, len(targets), 64):
                    total_w_nll = total_w_nll + checkpoint(
                        _weighted_head_ce,
                        states[pos:pos + 64],
                        lm_w,
                        targets[pos:pos + 64],
                        w_tensor[pos:pos + 64],
                        cap,
                        use_reentrant=False,
                    )
                ce_losses.append(total_w_nll / float(len(targets)))

                negs = row["negatives"]
                if negs:
                    row_pens = []
                    for nd in negs:
                        d_pos = first + nd["first_d"] - 1
                        tok_logits = F.linear(hidden[i, d_pos], lm_w[[nd["good_tok"], nd["bad_tok"]]]).float()
                        if cap > 0:
                            tok_logits = cap * torch.tanh(tok_logits / cap)
                        tok_margin = tok_logits[0] - tok_logits[1]
                        row_pens.append(args.beta * F.relu(args.margin - tok_margin))
                        deltas[nd["kind"]].append(float(tok_margin.detach()))
                    margin_losses.append(torch.stack(row_pens).mean())

        ce_mean = torch.stack(ce_losses).mean()
        margin_mean = torch.stack(margin_losses).mean() if margin_losses else ce_mean.new_zeros(())
        return ce_mean + margin_mean, float(ce_mean.detach()), float(margin_mean.detach()), deltas

    def sample_microbatch() -> tuple[str, list[dict]]:
        bucket = rng.choices(
            ["r12_single", "r12_mt", "r12_qa", "aa_code", "aa_assisted", "aa_curious", "r11_replay"],
            weights=[26, 20, 8, 12, 10, 6, 18],
        )[0]
        if bucket == "r12_single":
            rows = [rng.choice(r12_single_edit), rng.choice(r12_single_edit), rng.choice(r12_single_final if rng.random() < 0.75 else r12_single_edit)]
        elif bucket == "r12_mt":
            rows = [rng.choice(r12_mt_edit), rng.choice(r12_mt_edit if rng.random() < 0.6 else r12_mt_other), rng.choice(r12_mt_other)]
        elif bucket == "r12_qa":
            rows = [rng.choice(r12_qa_main), rng.choice(r12_qa_main), rng.choice(r12_qa_edge)]
        elif bucket == "aa_code":
            rows = [rng.choice(aa_code), rng.choice(aa_code), rng.choice(aa_code)]
        elif bucket == "aa_assisted":
            rows = [rng.choice(aa_assisted), rng.choice(aa_assisted), rng.choice(aa_assisted)]
        elif bucket == "aa_curious":
            rows = [rng.choice(aa_curious), rng.choice(aa_curious), rng.choice(aa_curious)]
        else:
            rows = [rng.choice(r11_pool_code), rng.choice(r11_pool_code), rng.choice(r11_pool_qa)]

        while len(rows) > 1 and len(rows) * max(len(r["input_ids"]) for r in rows) > 4800:
            rows.pop()
        return bucket, rows

    opt = torch.optim.AdamW(params.values(), lr=args.lr, weight_decay=0.05, fused=True)
    eval_steps = set(range(args.eval_every, args.steps + 1, args.eval_every))
    eval_steps.add(args.steps)

    best_adapter: Path | None = None
    best_metrics: dict | None = None
    best_key = None
    log = []
    seen = Counter()
    total_input = 0
    total_target = 0
    recent_ce = []
    recent_marg = []
    recent_deltas = defaultdict(list)

    torch.cuda.reset_peak_memory_stats()

    for step in range(1, args.steps + 1):
        net.train()
        warmup = min(24, max(4, args.steps // 16))
        lr_mult = min(1.0, step / warmup) * (0.15 + 0.85 * (1.0 + math.cos(math.pi * step / args.steps)) / 2.0)
        opt.param_groups[0]["lr"] = args.lr * lr_mult

        opt.zero_grad(set_to_none=True)
        s_ce = 0.0
        s_marg = 0.0
        for _ in range(args.grad_accum):
            bucket, rows = sample_microbatch()
            loss, c_val, m_val, d_map = compute_microbatch_loss(rows)
            (loss / args.grad_accum).backward()
            s_ce += c_val / args.grad_accum
            s_marg += m_val / args.grad_accum
            total_input += sum(len(r["input_ids"]) for r in rows)
            total_target += sum(r["target_tokens"] for r in rows)
            seen[bucket] += len(rows)
            for k, vals in d_map.items():
                recent_deltas[k].extend(vals)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0, error_if_nonfinite=True))
        opt.step()

        recent_ce.append(s_ce)
        recent_marg.append(s_marg)

        if step == 1 or step % 32 == 0:
            print(json.dumps({
                "step": step,
                "lr": round(opt.param_groups[0]["lr"], 8),
                "ce": round(sum(recent_ce) / len(recent_ce), 4),
                "margin_loss": round(sum(recent_marg) / len(recent_marg), 4),
                "grad_norm": round(grad_norm, 3),
                "mean_deltas": {k: round(sum(v) / len(v), 3) for k, v in recent_deltas.items() if v},
                "elapsed_s": round(time.monotonic() - started, 1),
                "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            }), flush=True)
            recent_ce.clear()
            recent_marg.clear()
            recent_deltas.clear()

        # Reserve ~240s for final comprehensive dev evaluation inside args.minutes!
        time_limit_hit = (time.monotonic() - started) >= max(60.0, args.minutes * 60.0 - 240.0)
        if step in eval_steps or time_limit_hit:
            opt.zero_grad(set_to_none=True)
            target = args.out / f"step-{step}-rank{args.rank}.safetensors"
            save_file({n: p.detach().cpu().contiguous() for n, p in params.items()}, str(target), metadata={"format": "pt"})
            checked = evaluate_dev_suite(net, tok, actor, dev_mod, paired_mod, r12_dev, aa_dev_items, aa_dev_raw, fast=True)
            m = checked["metrics"]
            save_json(args.out / f"development-{step}.json", checked)
            k = selection_key(m)
            if best_key is None or k > best_key:
                best_key = k
                best_adapter = target
                best_metrics = m
            entry = {
                "step": step,
                "metrics": m,
                "adapter": str(target.resolve()),
                "adapter_sha256": file_sha256(target),
                "is_best": best_adapter == target,
                "elapsed_s": round(time.monotonic() - started, 1),
            }
            log.append(entry)
            print(json.dumps({"eval": entry}), flush=True)
            if time_limit_hit or step == args.steps:
                break

    result = {
        "complete": True,
        "stage": "stage2_rank32_posttrain",
        "initial": str(args.model.resolve()),
        "init_adapter": str(args.init_adapter.resolve()) if args.init_adapter else None,
        "init_scale": args.init_scale,
        "rank": args.rank,
        "adapter_tensors": len(params),
        "trainable_parameters": sum(p.numel() for p in params.values()),
        "selected_adapter": str(best_adapter.resolve()) if best_adapter else None,
        "selected_sha256": file_sha256(best_adapter) if best_adapter else None,
        "starting_dev": baseline_m,
        "selected_dev": best_metrics or baseline_m,
        "checkpoints": log,
        "steps": step,
        "requested_steps": args.steps,
        "input_tokens": total_input,
        "supervised_tokens": total_target,
        "samples": dict(seen),
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "peak_vram_bytes": int(torch.cuda.max_memory_allocated()),
        "gpu": torch.cuda.get_device_name(),
    }
    save_json(args.out / "STAGE2-RESULT.json", result)
    print(json.dumps({"stage2_complete": True, "selected_dev": result["selected_dev"], "selected_adapter": result["selected_adapter"]}), flush=True)


if __name__ == "__main__":
    main()
