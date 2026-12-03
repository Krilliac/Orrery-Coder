"""Phase-2 Trainer: Losslessly upgrade selected 1B checkpoint to Orrery-Delta-1B and train on RTX 5070 Ti."""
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
import shutil
import sys
import time

os.environ.update(
    OMP_NUM_THREADS="2",
    MKL_NUM_THREADS="2",
    HF_HUB_OFFLINE="1",
    TOKENIZERS_PARALLELISM="false",
)

HERE = Path(__file__).resolve().parent
PKG_PARENT = HERE / "package"
WORK = HERE.parents[1]
REPO = WORK / "publish-orrery" / "repository"
ROUND11 = WORK / "orrery-round11"
CORPUS_DIR = WORK / "orrery-round12" / "corpus"
ALL_AROUND_DIR = WORK / "orrery-round12" / "branches" / "all_around_corpus"
RTX_SELECTION = WORK / "orrery-round12" / "rtx" / "SELECTION.json"
WASM_SITE = Path(r"D:\CodexScratch\orrery-coder-20261201\eval\wasm\runtime-env\Lib\site-packages")
WASM_RUNTIME = Path(r"D:\CodexScratch\orrery-coder-20261201\eval\wasm\runtime")

# Use our isolated staged repo copy if present, else overlay package onto sys.path cleanly without modifying REPO.
STAGED_REPO = HERE / "_staged_repo"
if STAGED_REPO.is_dir():
    if str(STAGED_REPO) not in sys.path:
        sys.path.insert(0, str(STAGED_REPO))
if str(REPO) not in sys.path:
    sys.path.append(str(REPO))
if str(WASM_SITE) not in sys.path:
    sys.path.append(str(WASM_SITE))

from orrery.eval_coder import source_from_completion  # noqa: E402
from orrery.tool_protocol import parse_action, wire  # noqa: E402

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


def checkpoint_composite_sha256(directory: Path) -> str:
    files = [directory / name for name in ("config.json", "tokenizer.json", "tokenizer_config.json")]
    files += sorted(directory.glob("*.safetensors"))
    for extra in ("delta_core.py", "configuration_orrery.py", "modeling_orrery.py"):
        if (directory / extra).is_file():
            files.append(directory / extra)
    digest = hashlib.sha256()
    for file in files:
        digest.update(file.name.encode("utf8"))
        with file.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def resolve_base_checkpoint(explicit_model: Path | None) -> tuple[Path, dict]:
    if explicit_model is not None:
        return explicit_model, {"source": "explicit_cli"}
    if RTX_SELECTION.is_file():
        sel = json.loads(RTX_SELECTION.read_text(encoding="utf8"))
        for key in ("selected_checkpoint", "checkpoint", "path", "selected_model", "model"):
            val = sel.get(key)
            if isinstance(val, str) and Path(val).is_dir():
                return Path(val), {"source": str(RTX_SELECTION), "selection": sel}
        cand = RTX_SELECTION.parent / "selected-1b"
        if cand.is_dir():
            return cand, {"source": str(RTX_SELECTION), "selection": sel}
    fallback = ROUND11 / "full-training" / "step-1536"
    return fallback, {"source": "fallback_step_1536"}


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


def compute_token_weights_and_div(
    response: str,
    stage: str,
    target_format: str,
    tok,
    answer_len: int,
    tail_len: int,
) -> tuple[list[float], list[int]]:
    weights = [1.0] * (answer_len + tail_len)
    div_indices: list[int] = []
    if target_format != "tool":
        if stage == "assisted_qa":
            for ti in range(answer_len):
                weights[ti] = 4.0
        return weights, div_indices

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
                div_indices.append(ti)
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
    return weights, div_indices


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
                "bad_response_ids": neg_target,
            })
        return built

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
                "bad_response_ids": neg_target,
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
                "bad_response_ids": neg_target,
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
            tm = row.get("trainer_meta") or {}
            tm_weights = tm.get("token_weights")
            if isinstance(tm_weights, list) and len(tm_weights) == len(pos_target):
                weights = [float(w) for w in tm_weights]
                div_indices = [int(i) for i in (tm.get("diverging_token_indices") or []) if 0 <= int(i) < len(pos_target)]
                if fmt == "tool" and row.get("action_tool") == "docs":
                    q_w, _ = compute_token_weights_and_div(row["response"], stage, fmt, tok, answer_len, len(tail))
                    weights = [max(a, b) for a, b in zip(weights, q_w)]
            else:
                weights, div_indices = compute_token_weights_and_div(
                    row["response"], stage, fmt, tok, answer_len, len(tail)
                )
            negs = build_hard_negatives(row, pos_target, tail, tok)
            wasi_verified = bool(
                row.get("wasi_verified")
                or (row.get("wasi_proof") or {}).get("reference_passed")
                or stage in ("single_edit", "single_final", "mt_edit1", "mt_edit2", "mt_final", "code", "working")
            )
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
                "div_indices": div_indices,
                "negatives": negs,
                "wasi_verified": wasi_verified,
                "raw_row": row if source_tag in ("r12_dev", "aa_dev") else None,
            })
    print(json.dumps({
        "loaded": str(path.relative_to(WORK)),
        "kept": len(result),
        "skipped_len": skipped_len,
        "skipped_noop": skipped_noop,
    }), flush=True)
    return result


def make_actor(net, tok, device: str, *, k: int = 1):
    from contextlib import nullcontext
    import torch
    from orrery.posttrain_code import conversation_token_ids

    stop = [tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")]

    @torch.no_grad()
    def actor(messages):
        prefix = conversation_token_ids(tok, messages, True)
        if len(prefix) + 240 > 2048:
            raise ValueError("Model context exceeded during matched evaluation")
        ids = torch.tensor([prefix], device=device)
        net.eval()
        with torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext():
            if k <= 1:
                reply = net.generate(
                    input_ids=ids,
                    attention_mask=torch.ones_like(ids),
                    max_new_tokens=240,
                    do_sample=False,
                    use_cache=True,
                    eos_token_id=stop,
                    pad_token_id=tok.pad_token_id,
                )
            else:
                reply = net.generate_with_mental_compiler(
                    input_ids=ids,
                    attention_mask=torch.ones_like(ids),
                    k=k,
                    max_new_tokens=240,
                    temperature=0.65,
                    top_p=0.9,
                    use_cache=True,
                    eos_token_id=stop,
                    pad_token_id=tok.pad_token_id,
                    seed=120202,
                )
        return tok.decode(reply[0, len(prefix) :], skip_special_tokens=True).strip()

    return actor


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

    def ce_cat(cat_set: set[str]) -> float:
        sub = [r for r in aa_dev_items if r["category"] in cat_set]
        if not sub:
            return 0.0
        vals = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            for r in sub:
                ids = torch.tensor([list(r["input_ids"])], dtype=torch.long, device=device)
                first = r["answer_start"]
                labels = ids.clone()
                labels[:, :first] = -100
                out = net(input_ids=ids, labels=labels, return_pure_ce=True, use_cache=False)
                vals.append(float(out.ce_loss.item()))
        return round(sum(vals) / len(vals), 4)

    stop = [tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")]
    synth_rows = [r for r in aa_dev_rows if r["category"] == "python_synthesis"]
    if synth_limit < len(synth_rows):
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
        return tok.decode(reply[0, len(ids_list) :], skip_special_tokens=True).strip()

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
    k: int = 1,
    device: str = "cuda",
) -> dict:
    import torch

    net.eval()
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
                labels = ids.clone()
                labels[:, :first] = -100
                out = net(input_ids=ids, labels=labels, return_pure_ce=True, use_cache=False)
                vals.append(float(out.ce_loss.item()))
        return round(sum(vals) / len(vals), 4)

    edit_rows = [r for r in r12_dev_items if r["stage"] == "single_edit"][:edit_limit]
    work_rows = [r for r in r12_dev_items if r["stage"] == "single_final"][:work_limit]
    mt_rows = [r for r in r12_dev_items if r["stage"] in ("mt_edit1", "mt_edit2")][:mt_limit]

    @torch.no_grad()
    def gen_reply(messages: list[dict]) -> str:
        prefix = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False)
        ids = torch.tensor([prefix], device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if k <= 1:
                reply = net.generate(
                    input_ids=ids,
                    attention_mask=torch.ones_like(ids),
                    max_new_tokens=192,
                    do_sample=False,
                    use_cache=True,
                    eos_token_id=stop,
                    pad_token_id=tok.pad_token_id,
                )
            else:
                reply = net.generate_with_mental_compiler(
                    input_ids=ids,
                    attention_mask=torch.ones_like(ids),
                    k=k,
                    max_new_tokens=192,
                    temperature=0.65,
                    top_p=0.9,
                    use_cache=True,
                    eos_token_id=stop,
                    pad_token_id=tok.pad_token_id,
                    seed=120202,
                )
        return tok.decode(reply[0, len(prefix) :], skip_special_tokens=True).strip()

    edit_changed = 0
    edit_noop = 0
    edit_exact_old = 0
    edit_exact_match = 0
    for r in edit_rows:
        raw_r = r["raw_row"]
        out = gen_reply(raw_r["messages"])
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
        out = gen_reply(raw_r["messages"])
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
        out = gen_reply(r["raw_row"]["messages"])
        try:
            act = parse_action(out)
            if act["tool"] == "final" and act["args"].get("status", "complete") == "complete":
                work_ok += 1
        except ValueError:
            pass

    # Measure MentalCompilerHead calibration on dev positive vs noop_copy/wrong_anchor pairs
    mc_pos_scores: list[float] = []
    mc_neg_scores: list[float] = []
    if getattr(net, "mental_compiler_head", None) is not None:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            for r in edit_rows[:8]:
                pos_ids = torch.tensor([list(r["input_ids"])], dtype=torch.long, device=device)
                out_p = net(input_ids=pos_ids, use_cache=False, return_logits=False)
                if out_p.mental_compiler_scores is not None:
                    first = r["answer_start"]
                    mc_pos_scores.append(float(out_p.mental_compiler_scores[0, first - 1 : -1, 0].float().mean().item()))
                negs = [n for n in r["negatives"] if n.get("bad_response_ids")]
                if negs:
                    bad_ids_list = list(r["input_ids"])[: r["answer_start"]] + negs[0]["bad_response_ids"]
                    if len(bad_ids_list) <= 2048:
                        neg_ids = torch.tensor([bad_ids_list], dtype=torch.long, device=device)
                        out_n = net(input_ids=neg_ids, use_cache=False, return_logits=False)
                        if out_n.mental_compiler_scores is not None:
                            first = r["answer_start"]
                            mc_neg_scores.append(
                                float(out_n.mental_compiler_scores[0, first - 1 : -1, 0].float().mean().item())
                            )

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
        "mc_pos_mean": round(sum(mc_pos_scores) / len(mc_pos_scores), 4) if mc_pos_scores else None,
        "mc_neg_mean": round(sum(mc_neg_scores) / len(mc_neg_scores), 4) if mc_neg_scores else None,
    }


def evaluate_dev_suite(
    net,
    tok,
    dev_mod,
    paired_mod,
    r12_dev_items: list[dict],
    aa_dev_items: list[dict],
    aa_dev_rows: list[dict],
    *,
    fast: bool = False,
    k: int = 1,
    device: str = "cuda",
    cached_aa: dict | None = None,
) -> dict:
    actor = make_actor(net, tok, device, k=k)
    first = dev_mod.balanced_development(actor)
    second = paired_mod.assess(actor)
    if fast:
        r12_m = evaluate_r12_dev_subset(net, tok, r12_dev_items, edit_limit=8, work_limit=4, mt_limit=8, k=k, device=device)
        aa_m = cached_aa if cached_aa is not None else evaluate_all_around_dev(
            net, tok, aa_dev_items, aa_dev_rows, synth_limit=8, max_synth_tokens=280, device=device
        )
    else:
        r12_m = evaluate_r12_dev_subset(net, tok, r12_dev_items, edit_limit=16, work_limit=8, mt_limit=12, k=k, device=device)
        aa_m = cached_aa if cached_aa is not None else evaluate_all_around_dev(
            net, tok, aa_dev_items, aa_dev_rows, synth_limit=24, max_synth_tokens=512, device=device
        )
    metrics = {
        "k": k,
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


def verify_step0_parity(base_net, delta_net, tok, device: str) -> dict:
    import torch

    prompts = [
        tok.apply_chat_template([{"role": "user", "content": "def add(a, b): return a + b"}], tokenize=True, add_generation_prompt=True, return_dict=False),
        tok.apply_chat_template([{"role": "user", "content": "Inspect solution.py and fix off-by-one."}], tokenize=True, add_generation_prompt=True, return_dict=False),
    ]
    max_logit_diff = 0.0
    base_net.eval()
    delta_net.eval()
    for p_ids in prompts:
        t_ids = torch.tensor([p_ids], dtype=torch.long, device=device)
        with torch.no_grad():
            lb = base_net(input_ids=t_ids, use_cache=False).logits
            ld = delta_net(input_ids=t_ids, use_cache=False).logits
            max_logit_diff = max(max_logit_diff, float((lb - ld).abs().max().item()))

    p0 = torch.tensor([prompts[0]], dtype=torch.long, device=device)
    with torch.no_grad():
        gb = base_net.generate(input_ids=p0, max_new_tokens=32, do_sample=False, use_cache=True, eos_token_id=None, pad_token_id=tok.pad_token_id)
        gd = delta_net.generate(input_ids=p0, max_new_tokens=32, do_sample=False, use_cache=True, eos_token_id=None, pad_token_id=tok.pad_token_id)
    tok_matches = int((gb[0, p0.shape[1] :] == gd[0, p0.shape[1] :]).sum().item())
    if max_logit_diff != 0.0 or tok_matches != 32:
        raise RuntimeError(f"Step-0 parity failed: max_logit_diff={max_logit_diff}, greedy_matches={tok_matches}/32")
    return {"max_logit_diff": max_logit_diff, "greedy_token_matches": tok_matches, "greedy_total_tokens": 32}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=None)
    p.add_argument("--out", type=Path, default=HERE / "run_1b")
    p.add_argument("--export-dir", type=Path, default=HERE / "orrery-delta-1b")
    p.add_argument("--steps", type=int, default=256)
    p.add_argument("--minutes", type=float, default=18.8)
    p.add_argument("--lr", type=float, default=1.6e-5)
    p.add_argument("--delta-lr", type=float, default=2.5e-4)
    p.add_argument("--pkm-lr", type=float, default=4.0e-4)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--beta", type=float, default=0.30)
    p.add_argument("--margin", type=float, default=1.5)
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--eval-every", type=int, default=64)
    p.add_argument("--seed", type=int, default=120301)
    p.add_argument("--skip-baseline-eval", action="store_true")
    args = p.parse_args()

    if not 4 <= args.steps <= 2048 or not 1.0 <= args.minutes <= 20.0:
        raise ValueError("Phase-2 bounds exceeded")

    base_dir, sel_info = resolve_base_checkpoint(args.model)
    corpus_frozen = json.loads((CORPUS_DIR / "CORPUS-FROZEN.json").read_text(encoding="utf8"))
    aa_frozen = json.loads((ALL_AROUND_DIR / "ALL-AROUND-FROZEN.json").read_text(encoding="utf8"))

    r12_train_path = CORPUS_DIR / "train.jsonl"
    r12_dev_path = CORPUS_DIR / "dev.jsonl"
    aa_train_path = ALL_AROUND_DIR / "all_around_train.jsonl"
    aa_dev_path = ALL_AROUND_DIR / "all_around_dev.jsonl"

    args.out.mkdir(parents=True, exist_ok=True)
    save_json(args.out / "config_run.json", {
        "base_checkpoint": str(base_dir.resolve()),
        "selection_info": sel_info,
        "steps": args.steps,
        "minutes": args.minutes,
        "lr": args.lr,
        "delta_lr": args.delta_lr,
        "pkm_lr": args.pkm_lr,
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
    from transformers import PreTrainedTokenizerFast
    from orrery.delta_core import upgrade_model_to_orrery_delta
    from orrery.modeling_orrery import OrreryForCausalLM, _delta_aux_terms_from_chunk, set_attention_backend
    from orrery.posttrain_code import collate_examples, configure_chat_tokenizer
    from orrery.release_hygiene import audit_release_json, scrub_release_files
    from orrery.sparse_lowrank import LowRankDownProjection

    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    rng = random.Random(args.seed)

    tok = configure_chat_tokenizer(
        PreTrainedTokenizerFast.from_pretrained(base_dir, local_files_only=True),
        True,
    )

    r12_train = load_examples(r12_train_path, tok, args.max_length, "r12_train")
    r12_dev = load_examples(r12_dev_path, tok, args.max_length, "r12_dev")
    aa_train = load_examples(aa_train_path, tok, args.max_length, "aa_train")
    aa_dev_items = load_examples(aa_dev_path, tok, args.max_length, "aa_dev")
    aa_dev_raw = [json.loads(l) for l in aa_dev_path.read_text(encoding="utf8").splitlines() if l.strip()]
    r11_paired = load_examples(ROUND11 / "refinement" / "corpus" / "train.jsonl", tok, args.max_length, "r11_paired")
    r11_admitted = load_examples(ROUND11 / "quality" / "admitted" / "train.jsonl", tok, args.max_length, "r11_admitted")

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

    base_net = OrreryForCausalLM.from_pretrained(base_dir, dtype=torch.float32, local_files_only=True)
    base_net.tie_weights()
    # Measure base outputs on CPU/GPU before upgrading so we never hold two 1B models in VRAM simultaneously.
    base_net_gpu = base_net.to("cuda")
    set_attention_backend(base_net_gpu, "auto")
    prompts = [
        tok.apply_chat_template([{"role": "user", "content": "def add(a, b): return a + b"}], tokenize=True, add_generation_prompt=True, return_dict=False),
        tok.apply_chat_template([{"role": "user", "content": "Inspect solution.py and fix off-by-one."}], tokenize=True, add_generation_prompt=True, return_dict=False),
    ]
    base_net_gpu.eval()
    base_logits_ref = []
    with torch.no_grad():
        for p_ids in prompts:
            t_ids = torch.tensor([p_ids], dtype=torch.long, device="cuda")
            base_logits_ref.append(base_net_gpu(input_ids=t_ids, use_cache=False).logits.cpu())
        p0_gpu = torch.tensor([prompts[0]], dtype=torch.long, device="cuda")
        base_gen_ref = base_net_gpu.generate(
            input_ids=p0_gpu, max_new_tokens=32, do_sample=False, use_cache=True, eos_token_id=None, pad_token_id=tok.pad_token_id
        ).cpu()

    base_net_cpu = base_net_gpu.to("cpu")
    del base_net_gpu
    torch.cuda.empty_cache()

    net = upgrade_model_to_orrery_delta(
        base_net_cpu,
        use_adaptive_loop=True,
        adaptive_loop_range=(6, 14),
        adaptive_max_passes=2,
        adaptive_msg_rank=64,
        adaptive_threshold=0.5,
        use_delta_head=True,
        delta_rank=64,
        use_pkm_memory=True,
        pkm_subkeys=256,
        pkm_top_k=8,
        pkm_dim=128,
        pkm_device="cpu",
        use_mental_compiler=True,
        mental_compiler_hidden_dim=256,
    )
    del base_net_cpu
    net = net.to("cuda")
    net.tie_weights()
    set_attention_backend(net, "auto")

    net.eval()
    max_logit_diff = 0.0
    with torch.no_grad():
        for p_ids, ref_l in zip(prompts, base_logits_ref):
            t_ids = torch.tensor([p_ids], dtype=torch.long, device="cuda")
            ld = net(input_ids=t_ids, use_cache=False).logits.cpu()
            max_logit_diff = max(max_logit_diff, float((ref_l - ld).abs().max().item()))
        p0_gpu = torch.tensor([prompts[0]], dtype=torch.long, device="cuda")
        gd = net.generate(
            input_ids=p0_gpu, max_new_tokens=32, do_sample=False, use_cache=True, eos_token_id=None, pad_token_id=tok.pad_token_id
        ).cpu()
    tok_matches = int((base_gen_ref[0, len(prompts[0]) :] == gd[0, len(prompts[0]) :]).sum().item())
    if max_logit_diff != 0.0 or tok_matches != 32:
        raise RuntimeError(f"Step-0 parity failed: max_logit_diff={max_logit_diff}, greedy_matches={tok_matches}/32")
    parity = {"max_logit_diff": max_logit_diff, "greedy_token_matches": tok_matches, "greedy_total_tokens": 32}
    print(json.dumps({"step0_parity": parity}), flush=True)
    del base_logits_ref, base_gen_ref
    torch.cuda.empty_cache()

    net.requires_grad_(False)
    wrapped = 0
    for name, layer in list(net.named_modules()):
        if name.startswith("model.trunk.") and name.rsplit(".", 1)[-1] in TARGET_PROJECTIONS and isinstance(layer, torch.nn.Linear):
            owner, leaf = name.rsplit(".", 1)
            setattr(net.get_submodule(owner), leaf, LowRankDownProjection(layer, args.rank))
            wrapped += 1
    if wrapped != 140:
        raise ValueError(f"Expected 140 Rank-{args.rank} trunk projections, wrapped {wrapped}")

    # Enable gradients on LoRA trunk adapters AND all 4 Orrery-Delta pillars!
    delta_gpu_params: list[torch.nn.Parameter] = []
    pkm_cpu_params: list[torch.nn.Parameter] = []
    lora_params: list[torch.nn.Parameter] = []
    for name, param in net.named_parameters():
        if name.endswith((".lora_A", ".lora_B")):
            param.requires_grad_(True)
            lora_params.append(param)
        elif any(k in name for k in ("adaptive_loop.", "delta_head.", "mental_compiler_head.", "model.pkm.")):
            param.requires_grad_(True)
            if param.device.type == "cpu":
                pkm_cpu_params.append(param)
            else:
                delta_gpu_params.append(param)

    print(json.dumps({
        "lora_tensors": len(lora_params),
        "lora_params": sum(p.numel() for p in lora_params),
        "delta_gpu_params": sum(p.numel() for p in delta_gpu_params),
        "pkm_cpu_params": sum(p.numel() for p in pkm_cpu_params),
    }), flush=True)

    net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    dev_mod = load_module("delta_assess", ROUND11 / "growth" / "assess.py")
    paired_mod = load_module("delta_paired", ROUND11 / "refinement" / "paired_eval.py")

    started = time.monotonic()
    if args.skip_baseline_eval and "selection" in sel_info and "selected_dev_metrics" in sel_info["selection"]:
        r12_base = evaluate_r12_dev_subset(net, tok, r12_dev, edit_limit=8, work_limit=4, mt_limit=8, k=1)
        baseline_k1 = {"metrics": {**sel_info["selection"]["selected_dev_metrics"], "mc_pos_mean": r12_base.get("mc_pos_mean"), "mc_neg_mean": r12_base.get("mc_neg_mean")}}
    else:
        baseline_k1 = evaluate_dev_suite(net, tok, dev_mod, paired_mod, r12_dev, aa_dev_items, aa_dev_raw, fast=True, k=1)
    save_json(args.out / "before.json", baseline_k1)
    print(json.dumps({"stage": "baseline_k1", "metrics": baseline_k1["metrics"], "elapsed_s": round(time.monotonic() - started, 1)}), flush=True)

    def compute_microbatch_loss(rows: list[dict], neg_sample_row: dict | None = None):
        batch = collate_examples(rows, tok.pad_token_id, torch.device("cuda"), causal_right_padding=True)
        device = batch["input_ids"].device
        cap = float(net.config.logit_softcap)

        ce_losses = []
        margin_losses = []
        surprise_losses = []
        copy_losses = []
        mut_losses = []
        mc_losses = []
        deltas = defaultdict(list)

        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            m_out = net.model(input_ids=batch["input_ids"], attention_mask=None, use_cache=False, return_dict=True)
            hidden = m_out.last_hidden_state
            s_logits = m_out.surprise_logits
            mc_logits, _ = net.mental_compiler_head(hidden)
            lm_w = net.lm_head.weight
            h_norm, k_all, ids_all, kv_mask, _ = net.delta_head.prepare_copy_context(hidden, batch["input_ids"], use_cache=False)

            for i, row in enumerate(rows):
                first = row["answer_start"]
                end = len(row["input_ids"])
                w_tensor = torch.tensor(row["weights"], dtype=torch.float32, device=device)
                div_mask_row = torch.zeros(end - first, dtype=torch.bool, device=device)
                for d_i in row["div_indices"]:
                    if 0 <= d_i < end - first:
                        div_mask_row[d_i] = True
                has_explicit_div = row["stage"] in ("single_edit", "mt_edit1", "mt_edit2")

                k_i = k_all[i : i + 1, :end]
                ids_i = ids_all[i : i + 1, :end]
                kvm_i = kv_mask[i : i + 1, :end]

                total_w_nll = hidden.new_zeros((), dtype=torch.float32)
                row_s_sum = hidden.new_zeros((), dtype=torch.float32)
                row_copy_sum = hidden.new_zeros((), dtype=torch.float32)
                row_copy_cnt = hidden.new_zeros((), dtype=torch.float32)
                row_mut_sum = hidden.new_zeros((), dtype=torch.float32)
                row_mut_cnt = hidden.new_zeros((), dtype=torch.float32)

                for pos in range(0, end - first, 64):
                    p_end = min(pos + 64, end - first)
                    abs_start = first - 1 + pos
                    abs_end = first - 1 + p_end
                    q_abs_c = torch.arange(abs_start, abs_end, device=device, dtype=torch.long)
                    y_c = batch["input_ids"][i : i + 1, first + pos : first + p_end]
                    w_c = w_tensor[pos:p_end]
                    div_c = div_mask_row[pos:p_end].unsqueeze(0) if has_explicit_div else None
                    s_c = s_logits[i : i + 1, abs_start:abs_end, 0]

                    def _chunk(hc, hnc, yc, wc, qac, kc, ic, mc, sc, dc):
                        logits_c, al_c, _, attn_c, _, vm_c = net.delta_head.forward_logits(
                            hc, hnc, lm_w, q_abs_positions=qac, k_all=kc, ids_all=ic, kv_mask=mc, softcap=cap
                        )
                        nll = F.cross_entropy(logits_c[0].float(), yc[0], reduction="none")
                        w_sum = (nll * wc).sum()
                        s_tgt = (nll.detach() / 3.0).clamp(0.0, 1.0)
                        if dc is not None:
                            s_tgt = torch.maximum(s_tgt, dc[0].to(torch.float32))
                        s_bce = F.binary_cross_entropy_with_logits(sc[0].float(), s_tgt, reduction="sum")
                        cs, cc, ms, mcnt = _delta_aux_terms_from_chunk(yc, al_c, attn_c, vm_c, ic, dc)
                        return w_sum, s_bce, cs, cc.detach(), ms, mcnt.detach()

                    ws, sb, cs, cc, ms, mcnt = checkpoint(
                        _chunk,
                        hidden[i : i + 1, abs_start:abs_end],
                        h_norm[i : i + 1, abs_start:abs_end],
                        y_c,
                        w_c,
                        q_abs_c,
                        k_i,
                        ids_i,
                        kvm_i,
                        s_c,
                        div_c,
                        use_reentrant=False,
                    )
                    total_w_nll = total_w_nll + ws
                    row_s_sum = row_s_sum + sb
                    row_copy_sum = row_copy_sum + cs
                    row_copy_cnt = row_copy_cnt + cc
                    row_mut_sum = row_mut_sum + ms
                    row_mut_cnt = row_mut_cnt + mcnt

                t_len = float(end - first)
                ce_losses.append(total_w_nll / t_len)
                surprise_losses.append(row_s_sum / t_len)
                if float(row_copy_cnt.item()) > 0.0:
                    copy_losses.append(row_copy_sum / row_copy_cnt.clamp(min=1.0))
                mut_losses.append(row_mut_sum / row_mut_cnt.clamp(min=1.0))

                mc_target_val = 1.0 if row["wasi_verified"] else 0.9
                mc_slice = mc_logits[i, first - 1 : end - 1, 0].float()
                mc_losses.append(
                    F.binary_cross_entropy_with_logits(
                        mc_slice, torch.full_like(mc_slice, mc_target_val), reduction="mean"
                    )
                )

                for nd in row["negatives"]:
                    d_pos = first + nd["first_d"] - 1
                    q_abs_d = torch.tensor([d_pos], device=device, dtype=torch.long)
                    tok_logits, _, _, _, _, _ = net.delta_head.forward_logits(
                        hidden[i : i + 1, d_pos : d_pos + 1],
                        h_norm[i : i + 1, d_pos : d_pos + 1],
                        lm_w,
                        q_abs_positions=q_abs_d,
                        k_all=k_i,
                        ids_all=ids_i,
                        kv_mask=kvm_i,
                        softcap=cap,
                    )
                    pair_l = tok_logits[0, 0, [nd["good_tok"], nd["bad_tok"]]].float()
                    tok_margin = pair_l[0] - pair_l[1]
                    margin_losses.append(args.beta * F.relu(args.margin - tok_margin))
                    deltas[nd["kind"]].append(float(tok_margin.detach()))

            # Negative WASI outcome supervision for MentalCompilerHead (noop_copy / wrong_anchor / json_leak -> 0.0)
            if neg_sample_row is not None and neg_sample_row["negatives"]:
                nd = rng.choice(neg_sample_row["negatives"])
                if nd.get("bad_response_ids"):
                    first_n = neg_sample_row["answer_start"]
                    neg_seq = list(neg_sample_row["input_ids"])[:first_n] + list(nd["bad_response_ids"])
                    if len(neg_seq) <= args.max_length:
                        n_ids = torch.tensor([neg_seq], dtype=torch.long, device=device)
                        with torch.no_grad():
                            n_h = net.model(input_ids=n_ids, use_cache=False, return_dict=True).last_hidden_state.detach()
                        n_mc_logits, _ = net.mental_compiler_head(n_h)
                        n_slice = n_mc_logits[0, first_n - 1 : len(neg_seq) - 1, 0].float()
                        mc_losses.append(
                            F.binary_cross_entropy_with_logits(
                                n_slice, torch.zeros_like(n_slice), reduction="mean"
                            )
                        )

        ce_mean = torch.stack(ce_losses).mean()
        marg_mean = torch.stack(margin_losses).mean() if margin_losses else ce_mean.new_zeros(())
        s_mean = torch.stack(surprise_losses).mean()
        c_mean = torch.stack(copy_losses).mean() if copy_losses else ce_mean.new_zeros(())
        m_mean = torch.stack(mut_losses).mean()
        o_mean = net.delta_head.subspace_orthogonality_loss()
        mc_mean = torch.stack(mc_losses).mean()

        total = (
            ce_mean
            + marg_mean
            + 0.08 * s_mean
            + 0.06 * c_mean
            + 0.12 * m_mean
            + 0.01 * o_mean
            + 0.15 * mc_mean
        )
        return total, {
            "ce": float(ce_mean.detach()),
            "margin": float(marg_mean.detach()),
            "surprise": float(s_mean.detach()),
            "mut": float(m_mean.detach()),
            "mc": float(mc_mean.detach()),
        }, deltas

    def sample_microbatch() -> tuple[str, list[dict], dict | None]:
        bucket = rng.choices(
            ["r12_single", "r12_mt", "r12_qa", "aa_code", "aa_assisted", "aa_curious", "r11_replay"],
            weights=[24, 18, 8, 13, 12, 5, 20],
        )[0]
        if bucket == "r12_single":
            rows = [rng.choice(r12_single_edit), rng.choice(r12_single_edit), rng.choice(r12_single_final if rng.random() < 0.75 else r12_single_edit)]
        elif bucket == "r12_mt":
            rows = [rng.choice(r12_mt_edit), rng.choice(r12_mt_edit if rng.random() < 0.6 else r12_mt_other), rng.choice(r12_mt_other)]
        elif bucket == "r12_qa":
            rows = [rng.choice(r12_qa_main), rng.choice(r12_qa_main), rng.choice(r12_qa_edge)]
        elif bucket == "aa_code":
            rows = [rng.choice(aa_code), rng.choice(aa_code)]
        elif bucket == "aa_assisted":
            rows = [rng.choice(aa_assisted), rng.choice(aa_assisted)]
        elif bucket == "aa_curious":
            rows = [rng.choice(aa_curious), rng.choice(aa_curious)]
        else:
            rows = [rng.choice(r11_pool_code), rng.choice(r11_pool_code), rng.choice(r11_pool_qa)]

        while len(rows) > 1 and len(rows) * max(len(r["input_ids"]) for r in rows) > 4096:
            rows.pop()
        neg_row = next((r for r in rows if r["negatives"]), None)
        return bucket, rows, neg_row

    opt_gpu = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": args.lr, "weight_decay": 0.05},
            {"params": delta_gpu_params, "lr": args.delta_lr, "weight_decay": 0.01},
        ],
        fused=True,
    )
    opt_cpu = torch.optim.AdamW(pkm_cpu_params, lr=args.pkm_lr, weight_decay=0.0) if pkm_cpu_params else None

    eval_steps = set(range(args.eval_every, args.steps + 1, args.eval_every))
    eval_steps.add(args.steps)
    best_snapshot = args.out / "best_weights"
    best_metrics = None
    best_key = None
    log = []
    seen = Counter()
    recent_stats = defaultdict(list)
    recent_deltas = defaultdict(list)

    torch.cuda.reset_peak_memory_stats()

    for step in range(1, args.steps + 1):
        net.train()
        warmup = min(24, max(4, args.steps // 16))
        lr_mult = min(1.0, step / warmup) * (0.15 + 0.85 * (1.0 + math.cos(math.pi * step / args.steps)) / 2.0)
        opt_gpu.param_groups[0]["lr"] = args.lr * lr_mult
        opt_gpu.param_groups[1]["lr"] = args.delta_lr * lr_mult
        if opt_cpu is not None:
            opt_cpu.param_groups[0]["lr"] = args.pkm_lr * lr_mult

        opt_gpu.zero_grad(set_to_none=True)
        if opt_cpu is not None:
            opt_cpu.zero_grad(set_to_none=True)

        for micro_i in range(args.grad_accum):
            bucket, rows, neg_row = sample_microbatch()
            loss, stats, d_map = compute_microbatch_loss(rows, neg_sample_row=(neg_row if micro_i == 0 and rng.random() < 0.4 else None))
            (loss / args.grad_accum).backward()
            seen[bucket] += len(rows)
            for k_s, v_s in stats.items():
                recent_stats[k_s].append(v_s)
            for k_d, vals in d_map.items():
                recent_deltas[k_d].extend(vals)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(lora_params + delta_gpu_params, 1.0, error_if_nonfinite=True))
        if pkm_cpu_params:
            torch.nn.utils.clip_grad_norm_(pkm_cpu_params, 1.0, error_if_nonfinite=True)
        opt_gpu.step()
        if opt_cpu is not None:
            opt_cpu.step()

        if step == 1 or step % 32 == 0:
            print(json.dumps({
                "step": step,
                "lr": round(opt_gpu.param_groups[0]["lr"], 8),
                "stats": {k: round(sum(v) / len(v), 4) for k, v in recent_stats.items() if v},
                "mean_deltas": {k: round(sum(v) / len(v), 3) for k, v in recent_deltas.items() if v},
                "grad_norm": round(grad_norm, 3),
                "elapsed_s": round(time.monotonic() - started, 1),
                "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            }), flush=True)
            recent_stats.clear()
            recent_deltas.clear()

        time_limit_hit = (time.monotonic() - started) >= max(60.0, args.minutes * 60.0 - 420.0)
        if step in eval_steps or time_limit_hit:
            opt_gpu.zero_grad(set_to_none=True)
            if opt_cpu is not None:
                opt_cpu.zero_grad(set_to_none=True)
            checked = evaluate_dev_suite(net, tok, dev_mod, paired_mod, r12_dev, aa_dev_items, aa_dev_raw, fast=True, k=1)
            m = checked["metrics"]
            save_json(args.out / f"development-{step}.json", checked)
            k_score = selection_key(m)
            is_best = best_key is None or k_score > best_key
            if is_best:
                best_key = k_score
                best_metrics = m
                # Save trainable state dict cleanly on CPU for winning step
                from safetensors.torch import save as _st_save_best
                best_snapshot.parent.mkdir(parents=True, exist_ok=True)
                train_sd = {n: p.detach().cpu().contiguous() for n, p in net.named_parameters() if p.requires_grad}
                _tmp_best = str(args.out / "best-trainable.safetensors.tmp")
                Path(_tmp_best).write_bytes(_st_save_best(train_sd, metadata={"format": "pt"}))
                os.replace(_tmp_best, str(args.out / "best-trainable.safetensors"))
            entry = {
                "step": step,
                "metrics": m,
                "is_best": is_best,
                "elapsed_s": round(time.monotonic() - started, 1),
            }
            log.append(entry)
            print(json.dumps({"eval": entry}), flush=True)
            if time_limit_hit or step == args.steps:
                break

    # Restore best trainable weights, fold Rank-32 LoRA cleanly into native nn.Linear weights, and export standalone checkpoint!
    best_file = args.out / "best-trainable.safetensors"
    if best_file.is_file():
        from safetensors.torch import load_file
        best_sd = load_file(str(best_file), device="cpu")
        with torch.no_grad():
            for n, p in net.named_parameters():
                if n in best_sd:
                    p.copy_(best_sd[n].to(device=p.device, dtype=p.dtype))

    with torch.no_grad():
        for name, mod in list(net.named_modules()):
            if isinstance(mod, LowRankDownProjection):
                owner, leaf = name.rsplit(".", 1)
                merged_w = mod.weight.data + (mod.lora_B.data.to(mod.weight.dtype) @ mod.lora_A.data.to(mod.weight.dtype)) * float(mod.scale)
                lin = torch.nn.Linear(mod.in_features, mod.out_features, bias=(mod.bias is not None), device=mod.weight.device, dtype=mod.weight.dtype)
                lin.weight.copy_(merged_w)
                if mod.bias is not None:
                    lin.bias.copy_(mod.bias.data)
                setattr(net.get_submodule(owner), leaf, lin)

    net.eval()
    net.tie_weights()

    # Full dev evaluation on exported folded model: BOTH K=1 greedy AND K=4 Mental Compiler lookahead!
    final_k1 = evaluate_dev_suite(net, tok, dev_mod, paired_mod, r12_dev, aa_dev_items, aa_dev_raw, fast=False, k=1)
    aa_cached_keys = ("aa_synth_ce", "aa_assisted_ce", "aa_multilang_ce", "aa_curious_ce", "aa_synth_passed", "aa_synth_total", "aa_synth_json_leaks", "aa_assisted_exact", "aa_assisted_total", "aa_assisted_json_leaks")
    aa_cached = {k_aa: final_k1["metrics"][k_aa] for k_aa in aa_cached_keys}
    final_k4 = evaluate_dev_suite(net, tok, dev_mod, paired_mod, r12_dev, aa_dev_items, aa_dev_raw, fast=False, k=4, cached_aa=aa_cached)
    save_json(args.out / "final_dev_k1.json", final_k1)
    save_json(args.out / "final_dev_k4.json", final_k4)
    peak_vram_bytes = int(torch.cuda.max_memory_allocated())

    del opt_gpu, opt_cpu, lora_params, delta_gpu_params, pkm_cpu_params
    import gc
    gc.collect()
    torch.cuda.empty_cache()

    export_dir = args.export_dir
    if export_dir.exists():
        shutil.rmtree(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    net_cpu = net.to("cpu")
    del net
    gc.collect()
    torch.cuda.empty_cache()
    net_cpu.tie_weights()
    import transformers.modeling_utils as _tmu
    from safetensors.torch import save as _st_save

    _orig_safe_save = _tmu.safe_save_file

    def _fast_safe_save(tensors, filename, metadata=None):
        blob = _st_save({k: v.contiguous() for k, v in tensors.items()}, metadata=metadata)
        tmp_f = f"{filename}.tmp"
        with open(tmp_f, "wb") as handle:
            handle.write(blob)
        os.replace(tmp_f, filename)

    _tmu.safe_save_file = _fast_safe_save
    try:
        net_cpu.save_pretrained(export_dir, safe_serialization=True, max_shard_size="200MB")
    finally:
        _tmu.safe_save_file = _orig_safe_save
    tok.save_pretrained(export_dir)
    for fname in ("generation_config.json", "chat_template.jinja"):
        src_f = base_dir / fname
        if src_f.is_file() and not (export_dir / fname).exists():
            shutil.copy2(src_f, export_dir / fname)
    scrub_release_files(export_dir)
    problems = audit_release_json(export_dir)
    if problems:
        raise ValueError(f"Release hygiene audit failed: {problems}")

    # Quick trust_remote_code reload verification on CPU (compute ref logits + summary before freeing net_cpu)
    param_summary = net_cpu.parameter_summary()
    probe_ids = torch.tensor([[1, 9, 14, 21, 5]], dtype=torch.long)
    with torch.no_grad():
        cpu_ref_logits = net_cpu(input_ids=probe_ids).logits.detach().clone()
    del net_cpu
    gc.collect()

    from transformers import AutoModelForCausalLM
    reloaded = AutoModelForCausalLM.from_pretrained(export_dir, trust_remote_code=True, local_files_only=True).eval()
    with torch.no_grad():
        max_reload_diff = float((cpu_ref_logits - reloaded(input_ids=probe_ids).logits).abs().max().item())
    del reloaded
    gc.collect()
    if max_reload_diff > 1e-4:
        raise RuntimeError(f"Exported trust_remote_code reload drifted: {max_reload_diff}")

    sel_payload = {
        "complete": True,
        "architecture": "Orrery-Delta-1B",
        "selected_checkpoint": str(export_dir.resolve()),
        "base_checkpoint": str(base_dir.resolve()),
        "composite_sha256": checkpoint_composite_sha256(export_dir),
        "parameter_summary": param_summary,
        "step0_parity": parity,
        "trust_remote_code_reload_diff": max_reload_diff,
        "steps_trained": step,
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "peak_vram_bytes": peak_vram_bytes,
        "baseline_k1_metrics": baseline_k1["metrics"],
        "final_k1_metrics": final_k1["metrics"],
        "final_k4_metrics": final_k4["metrics"],
        "samples": dict(seen),
        "checkpoints": log,
    }
    save_json(HERE / "DELTA-SELECTION.json", sel_payload)
    print(json.dumps({
        "delta_complete": True,
        "export_dir": str(export_dir),
        "k1": final_k1["metrics"],
        "k4": final_k4["metrics"],
        "reload_diff": max_reload_diff,
    }), flush=True)


if __name__ == "__main__":
    main()
