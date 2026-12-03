"""Job A worker on Node1 RX 9060 XT: Rank-32 repair-weighted LoRA with B=1 ROCm-safe microbatching."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
import traceback

os.environ.update(
    HIP_VISIBLE_DEVICES="1",
    OMP_NUM_THREADS="2",
    MKL_NUM_THREADS="2",
    OPENBLAS_NUM_THREADS="2",
    HF_HUB_OFFLINE="1",
    TOKENIZERS_PARALLELISM="false",
)

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

TARGET_PROJECTIONS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def sha256_file(path: Path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf8")
    os.replace(tmp, path)


class LowRankAdapter(nn.Module):
    """Matches orrery.sparse_lowrank.LowRankDownProjection exactly (alpha == rank -> scale=1.0)."""

    def __init__(self, base: nn.Linear, rank: int):
        super().__init__()
        self.in_features, self.out_features = base.in_features, base.out_features
        self.weight, self.bias = base.weight, base.bias
        self.lora_A = nn.Parameter(torch.empty(rank, self.in_features, device=base.weight.device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, rank, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.rank = rank
        self.scale = 1.0

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        base = F.linear(value, self.weight, self.bias)
        delta = F.linear(F.linear(value, self.lora_A.to(value.dtype)), self.lora_B.to(value.dtype))
        return base + delta.to(base.dtype) * self.scale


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


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=192)
    p.add_argument("--limit-seconds", type=int, default=660)
    p.add_argument("--lr", type=float, default=1.5e-5)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--beta", type=float, default=0.25)
    p.add_argument("--margin", type=float, default=1.5)
    p.add_argument("--eval-every", type=int, default=64)
    p.add_argument("--seed", type=int, default=120201)
    args = p.parse_args()

    if args.out.exists():
        raise FileExistsError(args.out)
    if not 1 <= args.steps <= 384 or not 60 <= args.limit_seconds <= 720:
        raise ValueError("Job A bounded steps/time exceeded")
    args.out.mkdir(parents=True)

    started_wall = time.monotonic()
    started_utc = datetime.now(timezone.utc).isoformat()
    receipt = {
        "completed": False,
        "started_utc": started_utc,
        "role": "node1-rx9060xt-job-a-repair-lora",
    }

    try:
        if shutil.disk_usage(args.out).free < 2 * 1024**3:
            raise RuntimeError("Insufficient disk space on Node1")
        torch.set_num_threads(2)
        torch.manual_seed(args.seed)
        rng = random.Random(args.seed)

        if "9060 XT" not in torch.cuda.get_device_name(0):
            raise RuntimeError(f"Unexpected GPU: {torch.cuda.get_device_name(0)}")
        free_b, total_b = torch.cuda.mem_get_info()
        if free_b < 12 * 1024**3:
            raise RuntimeError(f"Insufficient free VRAM: {free_b}")

        data = json.loads(args.data.read_text(encoding="utf8"))
        for shard_name, expected_sha in data["step1536_shards"].items():
            actual_sha = sha256_file(args.model / shard_name)
            if actual_sha != expected_sha:
                raise ValueError(f"step-1536 shard SHA mismatch for {shard_name}: {actual_sha} != {expected_sha}")

        tok = PreTrainedTokenizerFast.from_pretrained(args.model, local_files_only=True)
        stop_ids = [tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")]
        pad_id = tok.pad_token_id

        net = AutoModelForCausalLM.from_pretrained(
            args.model, local_files_only=True, trust_remote_code=True, dtype=torch.float32
        ).to("cuda")
        net.tie_weights()
        net.requires_grad_(False)
        runtime = importlib.import_module(net.__class__.__module__)
        attn_blocks = runtime.set_attention_backend(net, "auto")
        if sum(x.numel() for x in net.parameters()) != 1009856512:
            raise RuntimeError("Base model parameter count mismatch")

        wrapped = 0
        for name, layer in list(net.named_modules()):
            if name.startswith("model.trunk.") and name.rsplit(".", 1)[-1] in TARGET_PROJECTIONS and isinstance(layer, nn.Linear):
                owner, leaf = name.rsplit(".", 1)
                setattr(net.get_submodule(owner), leaf, LowRankAdapter(layer, args.rank))
                wrapped += 1
        params = {n: param for n, param in net.named_parameters() if param.requires_grad}
        if wrapped != 140 or len(params) != 280:
            raise RuntimeError(f"Expected 140 wrapped projections / 280 tensors, got {wrapped}/{len(params)}")
        trainable_params = sum(x.numel() for x in params.values())
        net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        paired_train = data["train_paired"]
        adm_train = data["train_admitted"]
        r12_train = data.get("train_r12") or []
        by_fam = defaultdict(list)
        for r in paired_train:
            by_fam[r["family"]].append(r)
        paired_triples = [v for v in by_fam.values() if len(v) == 3]
        paired_code = [r for r in paired_train if r["stage"] == "code"]
        paired_work = [r for r in paired_train if r["stage"] == "working"]

        adm_code = [r for r in adm_train if r["stage"] == "code"]
        adm_work = [r for r in adm_train if r["stage"] == "working"]
        qa_main = [r for r in adm_train if r["stage"] in ("docs", "answer")]
        qa_edge = [r for r in adm_train if r["stage"] in ("direct", "abstain")]

        r12_code = [r for r in r12_train if r["stage"] == "code"]
        r12_work = [r for r in r12_train if r["stage"] == "working"]

        heldout_paired = data["heldout_paired"]
        heldout_adm = data["heldout_admitted"]

        def snapshot() -> dict[str, torch.Tensor]:
            return {n: p.detach().cpu().contiguous().clone() for n, p in params.items()}

        def restore(state: dict[str, torch.Tensor]) -> None:
            with torch.no_grad():
                for n, p in params.items():
                    p.copy_(state[n])

        @torch.no_grad()
        def eval_heldout() -> dict:
            net.eval()
            cap = float(net.config.logit_softcap)
            lm_w = net.lm_head.weight

            def score_subset(rows: list[dict]) -> dict:
                if not rows:
                    return {"examples": 0, "tokens": 0, "ce": 0.0, "weighted_ce": 0.0}
                tot_nll = 0.0
                tot_tok = 0
                tot_wnll = 0.0
                tot_w = 0.0
                noop_margins = []
                with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    for r in rows:
                        ids = torch.tensor([r["input_ids"]], device="cuda", dtype=torch.long)
                        hidden = net.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).last_hidden_state
                        first = r["answer_start"]
                        end = len(r["input_ids"])
                        states = hidden[0, first - 1 : end - 1]
                        targets = ids[0, first:end]
                        logits = F.linear(states, lm_w).float()
                        if cap > 0:
                            logits = cap * torch.tanh(logits / cap)
                        nll = F.cross_entropy(logits, targets, reduction="none")
                        w = torch.tensor(r["weights"], dtype=torch.float32, device="cuda")
                        tot_nll += float(nll.sum())
                        tot_tok += int(len(targets))
                        tot_wnll += float((nll * w).sum())
                        tot_w += float(w.sum())
                        for nd in r.get("negatives", []):
                            if nd["kind"] == "noop_copy":
                                d_pos = first + nd["first_d"] - 1
                                tl = F.linear(hidden[0, d_pos], lm_w[[nd["good_tok"], nd["bad_tok"]]]).float()
                                if cap > 0:
                                    tl = cap * torch.tanh(tl / cap)
                                noop_margins.append(float(tl[0] - tl[1]))
                out = {
                    "examples": len(rows),
                    "tokens": tot_tok,
                    "ce": tot_nll / max(1, tot_tok),
                    "weighted_ce": tot_wnll / max(1.0, tot_w),
                }
                if noop_margins:
                    out["mean_noop_margin"] = sum(noop_margins) / len(noop_margins)
                    out["noop_margin_positive_rate"] = sum(m > 0 for m in noop_margins) / len(noop_margins)
                return out

            p_repair = [r for r in heldout_paired if r["stage"] == "code"]
            p_work = [r for r in heldout_paired if r["stage"] == "working"]
            a_repair = [r for r in heldout_adm if r["stage"] == "code"]
            a_work = [r for r in heldout_adm if r["stage"] == "working"]
            a_qa = [r for r in heldout_adm if r["stage"] not in ("code", "working")]
            return {
                "paired_repair": score_subset(p_repair),
                "paired_working": score_subset(p_work),
                "admitted_repair": score_subset(a_repair),
                "admitted_working": score_subset(a_work),
                "admitted_qa": score_subset(a_qa),
            }

        @torch.no_grad()
        def eval_greedy_actions(rows: list[dict], max_new_tokens: int = 96) -> list[dict]:
            net.eval()
            results = []
            for r in rows:
                prefix = r["prompt_ids"]
                ids = torch.tensor([prefix], device="cuda", dtype=torch.long)
                with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    reply = net.generate(
                        input_ids=ids,
                        attention_mask=torch.ones_like(ids),
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        use_cache=True,
                        eos_token_id=stop_ids,
                        pad_token_id=pad_id,
                    )
                text = tok.decode(reply[0, len(prefix) :], skip_special_tokens=True).strip()
                valid_json = False
                tool = None
                changed_edit = False
                completed_final = False
                try:
                    act = json.loads(text)
                    if isinstance(act, dict) and isinstance(act.get("tool"), str) and isinstance(act.get("args"), dict):
                        valid_json = True
                        tool = act["tool"]
                        a_args = act["args"]
                        if tool == "edit":
                            changed_edit = (
                                isinstance(a_args.get("old"), str)
                                and isinstance(a_args.get("new"), str)
                                and a_args["old"] != a_args["new"]
                            )
                        elif tool == "final":
                            completed_final = a_args.get("status", "complete") == "complete"
                except (ValueError, TypeError):
                    pass
                results.append({
                    "id": r["id"],
                    "family": r.get("family"),
                    "stage": r["stage"],
                    "valid_json": valid_json,
                    "tool": tool,
                    "changed_edit": changed_edit,
                    "completed_final": completed_final,
                    "raw": text,
                })
            return results

        def backward_single_row(row: dict, scale: float, step_idx: int) -> tuple[float, float, dict]:
            """B=1 ROCm-safe forward/backward with 8x changed-span weighting + counterfactual margins."""
            device = torch.device("cuda")
            cap = float(net.config.logit_softcap)
            lm_w = net.lm_head.weight
            stats = defaultdict(list)

            ids = torch.tensor([row["input_ids"]], device=device, dtype=torch.long)
            mask = torch.ones_like(ids)
            first = row["answer_start"]
            end = len(row["input_ids"])

            # Attach at most ONE sequence-level negative at B=1: always noop_copy on code rows, else rotating neg.
            negs = row["negatives"]
            seq_neg = None
            if negs:
                if row["stage"] == "code":
                    seq_neg = next((n for n in negs if n["kind"] == "noop_copy"), negs[step_idx % len(negs)])
                else:
                    seq_neg = negs[step_idx % len(negs)]

            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                hidden = net.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
                states = hidden[0, first - 1 : end - 1]
                targets = ids[0, first:end]
                w_tensor = torch.tensor(row["weights"], dtype=torch.float32, device=device)

                tot_wnll = states.new_zeros((), dtype=torch.float32)
                for pos in range(0, len(targets), 64):
                    tot_wnll = tot_wnll + checkpoint(
                        _weighted_head_ce,
                        states[pos : pos + 64],
                        lm_w,
                        targets[pos : pos + 64],
                        w_tensor[pos : pos + 64],
                        cap,
                        use_reentrant=False,
                    )
                ce_loss = tot_wnll / w_tensor.sum().clamp(min=1.0)

                marg_terms = []
                for nd in negs:
                    d_pos = first + nd["first_d"] - 1
                    tok_logits = F.linear(hidden[0, d_pos], lm_w[[nd["good_tok"], nd["bad_tok"]]]).float()
                    if cap > 0:
                        tok_logits = cap * torch.tanh(tok_logits / cap)
                    tok_margin = tok_logits[0] - tok_logits[1]
                    if seq_neg is not None and nd is seq_neg:
                        p_idx = torch.tensor(nd["pos_div"], dtype=torch.long, device=device)
                        p_states = hidden[0, first - 1 + p_idx]
                        p_targets = ids[0, first + p_idx]
                        pos_span_lp = checkpoint(_span_logprob_sum, p_states, lm_w, p_targets, cap, use_reentrant=False) / len(nd["pos_div"])
                        stats[nd["kind"]].append(float(tok_margin.detach()))
                        # Save scalar value; neg forward happens sequentially after freeing pos hidden if needed,
                        # or here sequentially at B=1 (~250 MB total activations for 2 B=1 forwards).
                        neg_ids = torch.tensor([nd["input_ids"]], device=device, dtype=torch.long)
                        neg_hidden = net.model(input_ids=neg_ids, attention_mask=torch.ones_like(neg_ids), use_cache=False).last_hidden_state
                        n_first = nd["answer_start"]
                        n_idx = torch.tensor(nd["neg_div"], dtype=torch.long, device=device)
                        n_states = neg_hidden[0, n_first - 1 + n_idx]
                        n_targets = neg_ids[0, n_first + n_idx]
                        neg_span_lp = checkpoint(_span_logprob_sum, n_states, lm_w, n_targets, cap, use_reentrant=False) / len(nd["neg_div"])
                        delta = 0.5 * (pos_span_lp - neg_span_lp) + 0.5 * tok_margin
                        marg_terms.append(args.beta * F.softplus(args.margin - delta))
                        stats[nd["kind"] + "_seq"].append(float(delta.detach()))
                    else:
                        marg_terms.append(0.5 * args.beta * F.softplus(args.margin - tok_margin))
                        stats[nd["kind"]].append(float(tok_margin.detach()))

                marg_loss = torch.stack(marg_terms).mean() if marg_terms else ce_loss.new_zeros(())
                total = (ce_loss + marg_loss) * scale

            total.backward()
            return float(ce_loss.detach()), float(marg_loss.detach()), stats

        baseline_ce = eval_heldout()
        print(json.dumps({"stage": "baseline", "heldout": baseline_ce}), flush=True)

        # Compact fast greedy action check: 8 paired_eval repair cases (1/family) + 4 working controls + 4 admitted code/working = 16 rows (~30s)
        paired_fams = sorted({r["family"] for r in heldout_paired if r.get("family")}, key=lambda f: hashlib.sha256(("paired-dev-v1" + f).encode()).digest())[:8]
        action_eval_rows = []
        for f in paired_fams:
            fam_rows = [r for r in heldout_paired if r.get("family") == f]
            rep_one = next((r for r in fam_rows if r["stage"] == "code"), None)
            if rep_one is not None:
                action_eval_rows.append(rep_one)
        wrk_rows = [r for r in heldout_paired if r.get("family") in set(paired_fams) and r["stage"] == "working"][:4]
        action_eval_rows.extend(wrk_rows)
        action_eval_rows.extend([r for r in heldout_adm if r["stage"] in ("code", "working")][:6])

        baseline_actions = eval_greedy_actions(action_eval_rows)

        opt = torch.optim.AdamW(params.values(), lr=args.lr, weight_decay=0.01, foreach=False)
        eval_steps = set(range(args.eval_every, args.steps + 1, args.eval_every))
        eval_steps.add(args.steps)

        best_state = snapshot()
        best_step = 0
        best_ce = baseline_ce
        best_score = (0, -baseline_ce["paired_repair"]["weighted_ce"], -baseline_ce["paired_repair"]["ce"])

        history = []
        seen = Counter()
        total_input_tokens = 0
        total_target_tokens = 0
        step_records = []
        recent_ce, recent_marg = [], []
        recent_deltas = defaultdict(list)

        torch.cuda.reset_peak_memory_stats()
        actual_steps = 0

        for step in range(1, args.steps + 1):
            if (time.monotonic() - started_wall) >= max(60.0, args.limit_seconds - 100.0):
                break
            net.train()
            if r12_code and r12_work:
                group = rng.choices(["paired", "r12", "admitted_code", "qa"], weights=[45, 15, 20, 20])[0]
            else:
                group = rng.choices(["paired", "admitted_code", "qa"], weights=[55, 25, 20])[0]

            if group == "paired":
                if paired_triples and rng.random() < 0.85:
                    pos_rows = list(rng.choice(paired_triples))
                    rng.shuffle(pos_rows)
                    pos_rows = pos_rows[:2]  # 1 repair + 1 working or 2 repairs per step at B=1
                else:
                    pos_rows = [rng.choice(paired_code), rng.choice(paired_work)]
            elif group == "r12":
                pos_rows = [rng.choice(r12_code), rng.choice(r12_work)]
            elif group == "admitted_code":
                pos_rows = [rng.choice(adm_code), rng.choice(adm_work)]
            else:
                pos_rows = [rng.choice(qa_main), rng.choice(qa_edge)]

            warmup = min(16, max(4, args.steps // 16))
            lr_mult = min(1.0, step / warmup) * (0.20 + 0.80 * (1.0 + math.cos(math.pi * step / args.steps)) / 2.0)
            opt.param_groups[0]["lr"] = args.lr * lr_mult

            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            t0 = time.perf_counter()

            ce_sum = 0.0
            marg_sum = 0.0
            scale = 1.0 / len(pos_rows)
            for r in pos_rows:
                c_v, m_v, dstats = backward_single_row(r, scale, step)
                ce_sum += c_v * scale
                marg_sum += m_v * scale
                for k, vals in dstats.items():
                    recent_deltas[k].extend(vals)
                total_input_tokens += len(r["input_ids"])
                total_target_tokens += r["target_tokens"]

            gnorm = float(torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0, foreach=False, error_if_nonfinite=True))
            if not math.isfinite(ce_sum) or not math.isfinite(marg_sum):
                raise RuntimeError(f"Non-finite loss at step {step}")
            opt.step()
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0

            actual_steps = step
            seen[group] += len(pos_rows)
            recent_ce.append(ce_sum)
            recent_marg.append(marg_sum)
            step_records.append({"step": step, "ce": ce_sum, "margin_loss": marg_sum, "grad_norm": gnorm, "seconds": dt})

            if step <= 2 or step % 16 == 0:
                print(json.dumps({
                    "stage": "train",
                    "step": step,
                    "seconds": round(dt, 3),
                    "ce": round(sum(recent_ce) / len(recent_ce), 4),
                    "margin_loss": round(sum(recent_marg) / len(recent_marg), 4),
                    "grad_norm": round(gnorm, 3),
                    "mean_deltas": {k: round(sum(v) / len(v), 3) for k, v in recent_deltas.items() if v},
                    "elapsed_s": round(time.monotonic() - started_wall, 1),
                    "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                }), flush=True)
                recent_ce.clear()
                recent_marg.clear()
                recent_deltas.clear()

            if step in eval_steps or (time.monotonic() - started_wall) >= max(60.0, args.limit_seconds - 100.0):
                opt.zero_grad(set_to_none=True)
                cur = eval_heldout()
                repair_improved = (
                    cur["paired_repair"]["ce"] < baseline_ce["paired_repair"]["ce"]
                    and cur["paired_repair"]["weighted_ce"] < baseline_ce["paired_repair"]["weighted_ce"]
                )
                working_clean = (
                    cur["paired_working"]["ce"] <= max(0.02, baseline_ce["paired_working"]["ce"] + 0.015)
                    and cur["admitted_working"]["ce"] <= max(0.02, baseline_ce["admitted_working"]["ce"] + 0.015)
                )
                qa_clean = cur["admitted_qa"]["ce"] <= baseline_ce["admitted_qa"]["ce"] + 0.025
                if repair_improved and working_clean and qa_clean:
                    cand_key = (1, -cur["paired_repair"]["weighted_ce"], -cur["paired_repair"]["ce"])
                    if cand_key > best_score:
                        best_score = cand_key
                        best_state = snapshot()
                        best_step = step
                        best_ce = cur
                history.append({
                    "step": step,
                    "heldout": cur,
                    "repair_improved": repair_improved,
                    "working_clean": working_clean,
                    "qa_clean": qa_clean,
                })
                print(json.dumps({
                    "stage": "eval",
                    "step": step,
                    "repair_improved": repair_improved,
                    "paired_repair": cur["paired_repair"],
                    "admitted_repair": cur["admitted_repair"],
                    "paired_working": cur["paired_working"],
                    "admitted_qa": cur["admitted_qa"],
                }), flush=True)

        restore(best_state)
        final_actions = eval_greedy_actions(action_eval_rows)

        delta_path = args.out / "delta.safetensors"
        save_file(best_state, str(delta_path), metadata={"format": "pt"})
        delta_sha = sha256_file(delta_path)

        def action_summary(acts: list[dict]) -> dict:
            rep = [a for a in acts if a["stage"] == "code"]
            wrk = [a for a in acts if a["stage"] == "working"]
            return {
                "repair_total": len(rep),
                "repair_valid_json": sum(a["valid_json"] for a in rep),
                "repair_changed_edits": sum(a["changed_edit"] for a in rep),
                "repair_noop_edits": sum(a["tool"] == "edit" and not a["changed_edit"] for a in rep),
                "repair_premature_final": sum(a["tool"] == "final" for a in rep),
                "working_total": len(wrk),
                "working_completed_final": sum(a["completed_final"] for a in wrk),
                "working_bogus_edits": sum(a["tool"] == "edit" for a in wrk),
            }

        base_act_sum = action_summary(baseline_actions)
        final_act_sum = action_summary(final_actions)

        opt_secs = sum(r["seconds"] for r in step_records)
        manifest = {
            "schema": "orrery-r12-lora-delta-v1",
            "base_checkpoint": "step-1536",
            "base_shards_sha256": data["step1536_shards"],
            "rank": args.rank,
            "scale": 1.0,
            "target_projections": list(TARGET_PROJECTIONS),
            "adapter_tensors": len(best_state),
            "trainable_parameters": trainable_params,
            "file": "delta.safetensors",
            "delta_sha256": delta_sha,
            "delta_bytes": delta_path.stat().st_size,
            "apply_rule": "W_updated = W_step1536 + lora_B @ lora_A (scale=1.0); 80/20 blend = 0.8*W_rtx + 0.2*(W_step1536 + lora_B @ lora_A)",
            "selected_step": best_step,
            "data_sha256": sha256_file(args.data),
        }
        save_json(args.out / "manifest.json", manifest)
        save_json(args.out / "heldout_actions.json", {
            "baseline_summary": base_act_sum,
            "selected_summary": final_act_sum,
            "baseline_actions": baseline_actions,
            "selected_actions": final_actions,
        })
        save_json(args.out / "metrics.json", {
            "baseline_heldout": baseline_ce,
            "selected_heldout": best_ce,
            "baseline_actions": base_act_sum,
            "selected_actions": final_act_sum,
            "history": history,
        })

        receipt.update(
            completed=True,
            selected_step=best_step,
            actual_steps=actual_steps,
            trainable_parameters=trainable_params,
            adapter_tensors=len(best_state),
            rank=args.rank,
            delta_sha256=delta_sha,
            delta_bytes=delta_path.stat().st_size,
            data_sha256=manifest["data_sha256"],
            baseline_heldout=baseline_ce,
            selected_heldout=best_ce,
            baseline_actions_summary=base_act_sum,
            selected_actions_summary=final_act_sum,
            input_tokens=total_input_tokens,
            supervised_tokens=total_target_tokens,
            samples=dict(seen),
            optimizer_seconds=opt_secs,
            tokens_per_second=total_input_tokens / max(1e-6, opt_secs),
            peak_allocated_bytes=int(torch.cuda.max_memory_allocated()),
            peak_reserved_bytes=int(torch.cuda.max_memory_reserved()),
            device=torch.cuda.get_device_name(0),
            torch=torch.__version__,
            hip=torch.version.hip,
            attention_blocks=attn_blocks,
            ended_utc=datetime.now(timezone.utc).isoformat(),
            worker_seconds=time.monotonic() - started_wall,
        )
    except Exception as exc:
        receipt.update(
            error_type=type(exc).__name__,
            error=str(exc),
            traceback=traceback.format_exc()[-4000:],
            ended_utc=datetime.now(timezone.utc).isoformat(),
            worker_seconds=time.monotonic() - started_wall,
        )
        print(traceback.format_exc(), flush=True)
    finally:
        save_json(args.out / "receipt.json", receipt)
        print(json.dumps({k: v for k, v in receipt.items() if k != "traceback"}), flush=True)


if __name__ == "__main__":
    main()
