"""Stage-1 Rank-32 LoRA post-training on RTX 5070 Ti with 8x diverging-token weighting and counterfactual margin."""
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
WASM_SITE = Path(r"D:\CodexScratch\orrery-coder-20261201\eval\wasm\runtime-env\Lib\site-packages")

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(WASM_SITE) not in sys.path:
    sys.path.append(str(WASM_SITE))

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


def _extract_read_source(messages: list[dict], path: str) -> str | None:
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
    # Deterministic selection based on old_str digest so it stays stable across runs.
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


def build_hard_negatives(
    row: dict,
    prefix: list[int],
    pos_target: list[int],
    tail: list[int],
    tok,
    max_length: int,
) -> list[dict]:
    stage = row["stage"]
    action = parse_action(row["response"])
    tool = action["tool"]
    args = action["args"]
    alts: list[tuple[str, str]] = []

    if stage == "code" and tool == "edit":
        old_s, new_s = args["old"], args["new"]
        if old_s != new_s:
            alts.append(("noop_copy", wire({"tool": "edit", "args": {**args, "new": old_s}})))
        source = row.get("source") or _extract_read_source(row["messages"], args["path"])
        wrong_old = _pick_wrong_anchor(source, old_s, new_s)
        if wrong_old is not None:
            wrong_new = new_s if wrong_old != new_s else wrong_old + "\n"
            alts.append(("wrong_anchor", wire({"tool": "edit", "args": {"path": args["path"], "old": wrong_old, "new": wrong_new}})))
        alts.append(("wrong_tool", wire({"tool": "final", "args": {"answer": "Already correct.", "confidence": "high", "status": "complete"}})))
    elif stage == "working" and tool == "final":
        source = row.get("source") or _extract_read_source(row["messages"], "solution.py")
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
        if len(prefix) + len(neg_target) > max_length:
            continue
        if neg_target == pos_target:
            continue
        first_d, good_tok, bad_tok, pos_div, neg_div = _diff_span(pos_target, neg_target)
        built.append({
            "kind": kind,
            "input_ids": array("I", prefix + neg_target),
            "answer_start": len(prefix),
            "first_d": first_d,
            "good_tok": good_tok,
            "bad_tok": bad_tok,
            "pos_div": pos_div,
            "neg_div": neg_div,
        })
    return built


def load_examples(path: Path, tok, max_length: int, source_tag: str) -> list[dict]:
    from orrery.posttrain_code import encode_conversation

    tail = [tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id]
    result = []
    skipped_len = 0
    skipped_noop = 0
    with path.open(encoding="utf8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("stage") == "code":
                act = parse_action(row["response"])
                if act["tool"] == "edit" and act["args"]["old"] == act["args"]["new"]:
                    skipped_noop += 1
                    continue
            item = encode_conversation(tok, row["messages"], row["response"], max_length, tool_mode=True)
            if item is None:
                skipped_len += 1
                continue
            first = next(i for i, x in enumerate(item["labels"]) if x != -100)
            prefix = item["input_ids"][:first]
            pos_target = item["input_ids"][first:]
            answer_len = len(pos_target) - len(tail)
            weights = compute_token_weights(row["response"], row["stage"], tok, answer_len, len(tail))
            negs = build_hard_negatives(row, prefix, pos_target, tail, tok, max_length)
            result.append({
                "id": row["id"],
                "source_tag": source_tag,
                "stage": row["stage"],
                "family": row.get("family"),
                "input_ids": array("I", item["input_ids"]),
                "answer_start": first,
                "target_tokens": item["target_tokens"],
                "weights": weights,
                "negatives": negs,
            })
    print(json.dumps({
        "loaded": str(path.relative_to(WORK)),
        "kept": len(result),
        "skipped_len": skipped_len,
        "skipped_noop": skipped_noop,
        "stages": dict(Counter(r["stage"] for r in result)),
    }), flush=True)
    return result


def evaluate_dev(actor, dev_mod, paired_mod) -> dict:
    first = dev_mod.balanced_development(actor)
    second = paired_mod.assess(actor)
    metrics = {
        "grounded": first["metrics"]["grounded"],
        "abstained": first["metrics"]["abstained"],
        "direct": first["metrics"]["direct"],
        "ordinary_repairs": first["metrics"]["repaired"],
        "ordinary_working": first["metrics"]["working"],
        "paired_repairs": second["metrics"]["repairs"],
        "paired_working": second["metrics"]["working"],
        "paired_complete": second["metrics"]["fully_solved_families"],
    }
    return {"metrics": metrics, "ordinary": first, "paired": second}


def is_pareto_improvement(cand: dict, base: dict) -> bool:
    return all(cand[k] >= base[k] for k in base) and any(cand[k] > base[k] for k in base)


def score_key(m: dict) -> tuple:
    grounded = m["grounded"] / 8.0
    repairs = (m["ordinary_repairs"] + m["paired_repairs"]) / 21.0
    working_ok = int(m["ordinary_working"] == 2 and m["paired_working"] == 8)
    qa_ok = int(m["grounded"] == 8 and m["abstained"] == 2 and m["direct"] == 2)
    return (
        working_ok,
        qa_ok,
        min(grounded, repairs),
        m["ordinary_repairs"] + m["paired_repairs"],
        m["paired_complete"],
        sum(m.values()),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=ROUND11 / "full-training" / "step-1536")
    p.add_argument("--out", type=Path, default=HERE / "stage1")
    p.add_argument("--steps", type=int, default=320)
    p.add_argument("--minutes", type=float, default=13.5)
    p.add_argument("--lr", type=float, default=1.5e-5)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--beta", type=float, default=0.35)
    p.add_argument("--margin", type=float, default=1.5)
    p.add_argument("--max-length", type=int, default=1536)
    p.add_argument("--eval-every", type=int, default=160)
    p.add_argument("--seed", type=int, default=120102)
    p.add_argument("--skip-baseline-eval", action="store_true")
    args = p.parse_args()

    if not 2 <= args.steps <= 1024 or not 1 <= args.grad_accum <= 8 or not 1.0 <= args.minutes <= 14.0:
        raise ValueError("Stage-1 bounds exceeded")

    args.out.mkdir(parents=True, exist_ok=True)
    save_json(args.out / "config_run.json", {
        "model": str(args.model.resolve()),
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
        "target_projections": list(TARGET_PROJECTIONS),
    })

    import torch
    from torch.nn import functional as F
    from torch.utils.checkpoint import checkpoint
    from safetensors.torch import save_file
    from transformers import PreTrainedTokenizerFast
    from orrery.modeling_orrery import OrreryForCausalLM, set_attention_backend
    from orrery.posttrain_code import collate_examples, configure_chat_tokenizer
    from orrery.sparse_lowrank import LowRankDownProjection

    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    rng = random.Random(args.seed)

    sft_path = ROUND11 / "quality" / "admitted" / "train.jsonl"
    paired_path = ROUND11 / "refinement" / "corpus" / "train.jsonl"
    paired_meta = json.loads((ROUND11 / "refinement" / "corpus" / "RESULT.json").read_text(encoding="utf8"))
    if file_sha256(paired_path) != paired_meta["train_sha256"]:
        raise ValueError("Round-11 paired corpus SHA mismatch")

    tok = configure_chat_tokenizer(
        PreTrainedTokenizerFast.from_pretrained(args.model, local_files_only=True),
        True,
    )

    paired_rows = load_examples(paired_path, tok, args.max_length, "paired")
    admitted_rows = load_examples(sft_path, tok, args.max_length, "admitted")

    paired_dev_rows = load_examples(ROUND11 / "refinement" / "corpus" / "dev.jsonl", tok, args.max_length, "paired_dev")
    dev_code_probe = [r for r in paired_dev_rows if r["stage"] == "code"][:16]
    train_code_probe = [r for r in paired_rows if r["stage"] == "code"][:16]

    by_fam = defaultdict(list)
    for r in paired_rows:
        by_fam[r["family"]].append(r)
    paired_triples = [v for v in by_fam.values() if len(v) == 3]
    paired_code = [r for r in paired_rows if r["stage"] == "code"]
    paired_work = [r for r in paired_rows if r["stage"] == "working"]

    adm_code = [r for r in admitted_rows if r["stage"] == "code"]
    adm_work = [r for r in admitted_rows if r["stage"] == "working"]
    qa_main = [r for r in admitted_rows if r["stage"] in ("docs", "answer")]
    qa_edge = [r for r in admitted_rows if r["stage"] in ("direct", "abstain")]

    net = OrreryForCausalLM.from_pretrained(args.model, dtype=torch.float32, local_files_only=True).to("cuda")
    net.tie_weights()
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
        raise ValueError(f"Expected 140 wrapped projections / 280 adapter tensors, got {wrapped}/{len(params)}")
    trainable_params = sum(param.numel() for param in params.values())
    net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    dev_mod = load_module("r12_stage1_assess", ROUND11 / "growth" / "assess.py")
    paired_mod = load_module("r12_stage1_paired", ROUND11 / "refinement" / "paired_eval.py")
    actor = dev_mod.actor_for(net, tok, "cuda")

    if args.skip_baseline_eval and (ROUND11 / "device-comparison" / "workstation.json").is_file():
        baseline = json.loads((ROUND11 / "device-comparison" / "workstation.json").read_text(encoding="utf8"))
        baseline_source = "cached_r11_workstation"
    else:
        baseline = evaluate_dev(actor, dev_mod, paired_mod)
        baseline_source = "fresh_eval"
    save_json(args.out / "before.json", baseline)
    baseline_counts = baseline["metrics"]
    print(json.dumps({"stage": "baseline", "source": baseline_source, "metrics": baseline_counts}), flush=True)

    def _weighted_head_ce(hidden_chunk, lm_weight, target_chunk, weight_chunk, cap: float):
        logits = F.linear(hidden_chunk, lm_weight).float()
        if cap > 0:
            logits = cap * torch.tanh(logits / cap)
        nll = F.cross_entropy(logits, target_chunk, reduction="none")
        return (nll * weight_chunk).sum()

    def _span_logprob_sum(hidden_span, lm_weight, target_span, cap: float):
        logits = F.linear(hidden_span, lm_weight).float()
        if cap > 0:
            logits = cap * torch.tanh(logits / cap)
        return -F.cross_entropy(logits, target_span, reduction="sum")

    @torch.no_grad()
    def measure_code_ce(probe_rows: list[dict]) -> float:
        was_train = net.training
        net.eval()
        cap = float(net.config.logit_softcap)
        nlls = []
        for r in probe_rows:
            ids = torch.tensor([list(r["input_ids"])], dtype=torch.long, device="cuda")
            first = r["answer_start"]
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                h = net.model(input_ids=ids, use_cache=False).last_hidden_state[0, first - 1:-1]
                logits = F.linear(h, net.lm_head.weight).float()
                if cap > 0:
                    logits = cap * torch.tanh(logits / cap)
                nlls.append(float(F.cross_entropy(logits, ids[0, first:])))
        net.train(was_train)
        return round(sum(nlls) / max(1, len(nlls)), 4)

    def compute_step_loss(pos_rows: list[dict], step_idx: int):
        # Build attached hard negatives for sequence/divergence-span scoring.
        neg_entries = []  # (pos_idx, neg_dict)
        for pi, row in enumerate(pos_rows):
            negs = row["negatives"]
            if not negs:
                continue
            if row["stage"] == "code":
                # Always attach noop_copy when present, plus rotate wrong_anchor / wrong_tool.
                noop = next((n for n in negs if n["kind"] == "noop_copy"), None)
                others = [n for n in negs if n["kind"] != "noop_copy"]
                if noop is not None:
                    neg_entries.append((pi, noop))
                if others:
                    neg_entries.append((pi, others[(step_idx + pi) % len(others)]))
            else:
                neg_entries.append((pi, negs[(step_idx + pi) % len(negs)]))

        # Bound total batch sequence tokens cleanly inside VRAM/speed budget.
        all_rows = list(pos_rows) + [ne[1] for ne in neg_entries]
        while len(neg_entries) > len(pos_rows) and len(all_rows) * max(len(r["input_ids"]) for r in all_rows) > 9600:
            drop_idx = next((idx for idx in range(len(neg_entries) - 1, -1, -1) if neg_entries[idx][1]["kind"] != "noop_copy"), len(neg_entries) - 1)
            neg_entries.pop(drop_idx)
            all_rows = list(pos_rows) + [ne[1] for ne in neg_entries]

        batch = collate_examples(all_rows, tok.pad_token_id, torch.device("cuda"), causal_right_padding=True)
        device = batch["input_ids"].device
        cap = float(net.config.logit_softcap)
        ce_losses = []
        margin_losses = []
        stats = {"noop_copy": [], "wrong_anchor": [], "wrong_tool": [], "qa_neg": []}

        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            hidden = net.model(input_ids=batch["input_ids"], attention_mask=None, use_cache=False).last_hidden_state
            lm_w = net.lm_head.weight

            attached_map = defaultdict(list)
            for neg_offset, (pi, nd) in enumerate(neg_entries):
                attached_map[pi].append((len(pos_rows) + neg_offset, nd))

            for pi, row in enumerate(pos_rows):
                first = row["answer_start"]
                end = len(row["input_ids"])
                states = hidden[pi, first - 1:end - 1]
                targets = batch["input_ids"][pi, first:end]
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
                # Normalize by target length so unchanged copy tokens keep full 1.0x CE anchor.
                ce_losses.append(total_w_nll / float(len(targets)))

                attached_kinds = set()
                for neg_batch_idx, nd in attached_map[pi]:
                    attached_kinds.add(nd["kind"])
                    # 1. Exact first-divergence token margin (FP32 softcapped logits).
                    d_pos = first + nd["first_d"] - 1
                    tok_logits = F.linear(hidden[pi, d_pos], lm_w[[nd["good_tok"], nd["bad_tok"]]]).float()
                    if cap > 0:
                        tok_logits = cap * torch.tanh(tok_logits / cap)
                    tok_margin = tok_logits[0] - tok_logits[1]

                    # 2. Exact diverging-span mean log-prob difference (zero length bias).
                    p_idx = torch.tensor(nd["pos_div"], dtype=torch.long, device=device)
                    p_states = hidden[pi, first - 1 + p_idx]
                    p_targets = batch["input_ids"][pi, first + p_idx]
                    pos_span_lp = checkpoint(_span_logprob_sum, p_states, lm_w, p_targets, cap, use_reentrant=False) / len(nd["pos_div"])

                    n_first = nd["answer_start"]
                    n_idx = torch.tensor(nd["neg_div"], dtype=torch.long, device=device)
                    n_states = hidden[neg_batch_idx, n_first - 1 + n_idx]
                    n_targets = batch["input_ids"][neg_batch_idx, n_first + n_idx]
                    neg_span_lp = checkpoint(_span_logprob_sum, n_states, lm_w, n_targets, cap, use_reentrant=False) / len(nd["neg_div"])

                    delta = 0.5 * (pos_span_lp - neg_span_lp) + 0.5 * tok_margin
                    # Hinged penalty stops pushing once margin is cleanly met (prevents Python CE collapse).
                    pen = args.beta * F.relu(args.margin - delta)
                    margin_losses.append(pen)

                    bucket = nd["kind"] if nd["kind"] in stats else "qa_neg"
                    stats[bucket].append(float(delta.detach()))

                # Also enforce first-divergence token margin on any unattached hard negatives of row pi.
                for nd in row["negatives"]:
                    if nd["kind"] in attached_kinds:
                        continue
                    d_pos = first + nd["first_d"] - 1
                    tok_logits = F.linear(hidden[pi, d_pos], lm_w[[nd["good_tok"], nd["bad_tok"]]]).float()
                    if cap > 0:
                        tok_logits = cap * torch.tanh(tok_logits / cap)
                    tok_margin = tok_logits[0] - tok_logits[1]
                    margin_losses.append(0.5 * args.beta * F.relu(args.margin - tok_margin))

        ce_mean = torch.stack(ce_losses).mean()
        margin_mean = torch.stack(margin_losses).mean() if margin_losses else ce_mean.new_zeros(())
        return ce_mean + margin_mean, float(ce_mean.detach()), float(margin_mean.detach()), stats

    opt = torch.optim.AdamW(params.values(), lr=args.lr, weight_decay=0.05, fused=True)
    eval_steps = set(range(args.eval_every, args.steps + 1, args.eval_every))
    eval_steps.add(args.steps)

    started = time.monotonic()
    best_adapter: Path | None = None
    best_pareto_metrics: dict | None = None
    best_any_adapter: Path | None = None
    best_any_metrics: dict | None = None
    log = []
    seen = Counter()
    total_input_tokens = 0
    total_target_tokens = 0
    recent_ce = []
    recent_marg = []
    recent_deltas = defaultdict(list)

    print(json.dumps({
        "probe_baseline": {
            "train_code_ce": measure_code_ce(train_code_probe),
            "dev_code_ce": measure_code_ce(dev_code_probe),
        }
    }), flush=True)

    torch.cuda.reset_peak_memory_stats()

    def sample_batch():
        group = rng.choices(["paired", "admitted_code", "qa"], weights=[50, 30, 20])[0]
        if group == "paired":
            if paired_triples and rng.random() < 0.85:
                pos_rows = list(rng.choice(paired_triples))
                rng.shuffle(pos_rows)
            else:
                pos_rows = [rng.choice(paired_code), rng.choice(paired_code), rng.choice(paired_work)]
        elif group == "admitted_code":
            pos_rows = [rng.choice(adm_code), rng.choice(adm_code), rng.choice(adm_work)]
        else:
            pos_rows = [rng.choice(qa_main), rng.choice(qa_main), rng.choice(qa_edge)]

        while len(pos_rows) > 1 and len(pos_rows) * max(len(r["input_ids"]) for r in pos_rows) > 4608:
            pos_rows.pop()
        return group, pos_rows

    for step in range(1, args.steps + 1):
        net.train()
        warmup = min(20, max(4, args.steps // 16))
        lr_mult = min(1.0, step / warmup) * (0.15 + 0.85 * (1.0 + math.cos(math.pi * step / args.steps)) / 2.0)
        opt.param_groups[0]["lr"] = args.lr * lr_mult

        opt.zero_grad(set_to_none=True)
        step_ce = 0.0
        step_marg = 0.0
        for micro in range(args.grad_accum):
            group, pos_rows = sample_batch()
            loss, ce_val, marg_val, dstats = compute_step_loss(pos_rows, step * args.grad_accum + micro)
            (loss / args.grad_accum).backward()
            step_ce += ce_val / args.grad_accum
            step_marg += marg_val / args.grad_accum
            total_input_tokens += sum(len(r["input_ids"]) for r in pos_rows)
            total_target_tokens += sum(r["target_tokens"] for r in pos_rows)
            seen[group] += len(pos_rows)
            for k, vals in dstats.items():
                recent_deltas[k].extend(vals)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0, error_if_nonfinite=True))
        opt.step()

        recent_ce.append(step_ce)
        recent_marg.append(step_marg)

        if step == 1 or step % 32 == 0:
            probe = {}
            if step % 64 == 0:
                probe = {
                    "train_code_ce": measure_code_ce(train_code_probe),
                    "dev_code_ce": measure_code_ce(dev_code_probe),
                }
            summary_row = {
                "step": step,
                "lr": round(opt.param_groups[0]["lr"], 8),
                "ce": round(sum(recent_ce) / len(recent_ce), 4),
                "margin_loss": round(sum(recent_marg) / len(recent_marg), 4),
                "grad_norm": round(grad_norm, 3),
                "mean_deltas": {k: round(sum(v) / len(v), 3) for k, v in recent_deltas.items() if v},
                **probe,
                "elapsed_s": round(time.monotonic() - started, 1),
                "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            }
            print(json.dumps(summary_row), flush=True)
            recent_ce.clear()
            recent_marg.clear()
            recent_deltas.clear()

        # Reserve ~75s for final dev evaluation before args.minutes expires.
        time_limit_hit = (time.monotonic() - started) >= max(30.0, args.minutes * 60.0 - 75.0)
        if step in eval_steps or time_limit_hit:
            opt.zero_grad(set_to_none=True)
            target = args.out / f"step-{step}-rank{args.rank}.safetensors"
            save_file({n: p.detach().cpu().contiguous() for n, p in params.items()}, str(target), metadata={"format": "pt"})
            checked = evaluate_dev(actor, dev_mod, paired_mod)
            m = checked["metrics"]
            save_json(args.out / f"development-{step}.json", checked)
            pareto = is_pareto_improvement(m, baseline_counts)
            if pareto and (best_pareto_metrics is None or score_key(m) > score_key(best_pareto_metrics)):
                best_adapter = target
                best_pareto_metrics = m
            if best_any_metrics is None or score_key(m) > score_key(best_any_metrics):
                best_any_adapter = target
                best_any_metrics = m
            entry = {
                "step": step,
                "metrics": m,
                "train_code_ce": measure_code_ce(train_code_probe),
                "dev_code_ce": measure_code_ce(dev_code_probe),
                "adapter": str(target.resolve()),
                "adapter_sha256": file_sha256(target),
                "pareto_improvement": pareto,
                "elapsed_s": round(time.monotonic() - started, 1),
            }
            log.append(entry)
            print(json.dumps({"eval": entry}), flush=True)
            if time_limit_hit or step == args.steps:
                break

    selected_adapter = best_adapter or best_any_adapter
    selected_metrics = best_pareto_metrics or best_any_metrics or baseline_counts
    result = {
        "complete": True,
        "stage": "stage1_rank32_posttrain",
        "initial": str(args.model.resolve()),
        "initial_receipt_sha256": file_sha256(args.model / "continued-training.json"),
        "rank": args.rank,
        "target_projections": list(TARGET_PROJECTIONS),
        "adapter_tensors": len(params),
        "trainable_parameters": trainable_params,
        "pareto_selected": best_adapter is not None,
        "selected_adapter": str(selected_adapter.resolve()) if selected_adapter else None,
        "selected_sha256": file_sha256(selected_adapter) if selected_adapter else None,
        "starting_dev": baseline_counts,
        "selected_dev": selected_metrics,
        "checkpoints": log,
        "steps": step,
        "requested_steps": args.steps,
        "input_tokens": total_input_tokens,
        "supervised_tokens": total_target_tokens,
        "samples": dict(seen),
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "peak_vram_bytes": int(torch.cuda.max_memory_allocated()),
        "gpu": torch.cuda.get_device_name(),
    }
    save_json(args.out / "STAGE1-RESULT.json", result)
    print(json.dumps({"stage1_complete": True, "pareto_selected": result["pareto_selected"], "selected_dev": selected_metrics, "selected_adapter": result["selected_adapter"]}), flush=True)


if __name__ == "__main__":
    main()
