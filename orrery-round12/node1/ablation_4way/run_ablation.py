"""Job C on Node1 RX 9060 XT: 4-way matched-scale architecture shootout.

Arms:
  1. arm1_dense    : Standard Dense Transformer (OrreryConfig baseline)
  2. arm2_moe      : FlexOlmo Sparse MoE (shared + top-2 of 5 routed experts, router + experts active)
  3. arm3_adaptive : Orrery-Adaptive (AdaptiveMiddleLoop + Host-RAM 65k Product-Key Micro-Memory)
  4. arm4_delta    : Full Orrery-Delta (AdaptiveLoop + DeltaOutputHead + Host-RAM PKM + MentalCompilerHead)
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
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

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import torch
from torch.nn import functional as F

from orrery.configuration_orrery import OrreryConfig
from orrery.modeling_orrery import OrreryForCausalLM, set_attention_backend
from orrery.tool_protocol import parse_action

ALL_ARMS = ("arm1_dense", "arm2_moe", "arm3_adaptive", "arm4_delta")


def sha256_file(path: Path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf8")
    os.replace(tmp, path)


class SparseCpuAdam:
    """Sparse row-only Adam optimizer for CPU-resident 65k PKM value table."""

    def __init__(self, param: torch.nn.Parameter, pkm_module, lr: float, betas=(0.9, 0.95), eps: float = 1e-8):
        self.param = param
        self.pkm = pkm_module
        self.lr = float(lr)
        self.beta1, self.beta2 = float(betas[0]), float(betas[1])
        self.eps = float(eps)
        self.step_count = 0
        self.exp_avg = torch.zeros_like(param.data, device="cpu", dtype=torch.float32)
        self.exp_avg_sq = torch.zeros_like(param.data, device="cpu", dtype=torch.float32)

    def zero_grad(self) -> None:
        self.param.grad = None

    def set_lr(self, lr: float) -> None:
        self.lr = float(lr)

    @torch.no_grad()
    def step(self) -> int:
        grad = self.param.grad
        touched = self.pkm.pop_touched_slots()
        if grad is None:
            return 0
        if touched is None or touched.numel() == 0:
            return 0
        idx = touched.to(device="cpu", dtype=torch.long)
        g = grad.index_select(0, idx).float()
        if not bool(torch.isfinite(g).all()):
            raise RuntimeError("Non-finite gradient in CPU PKM value_embed")

        self.step_count += 1
        b1, b2 = self.beta1, self.beta2
        m = self.exp_avg.index_select(0, idx).mul_(b1).add_(g, alpha=1.0 - b1)
        v = self.exp_avg_sq.index_select(0, idx).mul_(b2).addcmul_(g, g, value=1.0 - b2)
        self.exp_avg.index_copy_(0, idx, m)
        self.exp_avg_sq.index_copy_(0, idx, v)

        bc1 = 1.0 - b1 ** self.step_count
        bc2 = 1.0 - b2 ** self.step_count
        step_size = self.lr * math.sqrt(bc2) / bc1
        denom = v.sqrt().add_(self.eps)
        upd = m.div(denom).mul_(step_size).to(self.param.data.dtype)
        updated_w = self.param.data.index_select(0, idx) - upd
        self.param.data.index_copy_(0, idx, updated_w)
        return int(idx.numel())


def build_arm_config(arm: str, scale: str, vocab_size: int, pad_id: int, eos_id: int) -> OrreryConfig:
    if scale == "s135m":
        hidden_size = 768
        dense_inter = 2304
        heads = 12
        kv_heads = 4
        layers = 16
        moe_shared = 768
        moe_routed = 768
    elif scale == "s214m":
        hidden_size = 1024
        dense_inter = 2816
        heads = 16
        kv_heads = 4
        layers = 16
        moe_shared = 1024
        moe_routed = 896
    else:
        raise ValueError(f"Unknown scale {scale!r}")

    common = dict(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=dense_inter,
        num_prelude_layers=0,
        num_trunk_layers=layers,
        num_coda_layers=0,
        num_recursions=1,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        head_dim=hidden_size // heads,
        trunk_layer_types=["gqa"] * layers,
        max_position_embeddings=2048,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
        initializer_range=0.02,
        residual_init="scaled",
        logit_softcap=30.0,
        use_chunked_ce=True,
        chunked_ce_size=256,
        tie_word_embeddings=True,
        bos_token_id=1,
        eos_token_id=eos_id,
        pad_token_id=pad_id,
    )

    if arm == "arm1_dense":
        return OrreryConfig(**common, num_experts=1)
    if arm == "arm2_moe":
        return OrreryConfig(
            **{**common, "intermediate_size": moe_routed},
            shared_expert_intermediate_size=moe_shared,
            num_experts=5,
            num_experts_per_tok=2,
            router_aux_loss_coef=0.01,
        )
    if arm == "arm3_adaptive":
        return OrreryConfig(
            **common,
            use_adaptive_loop=True,
            adaptive_loop_range=(5, 11),
            adaptive_max_passes=2,
            adaptive_msg_rank=64,
            adaptive_threshold=0.5,
            use_pkm_memory=True,
            pkm_subkeys=256,
            pkm_top_k=8,
            pkm_dim=128,
            pkm_device="cpu",
        )
    if arm == "arm4_delta":
        return OrreryConfig(
            **common,
            use_adaptive_loop=True,
            adaptive_loop_range=(5, 11),
            adaptive_max_passes=2,
            adaptive_msg_rank=64,
            adaptive_threshold=0.5,
            use_pkm_memory=True,
            pkm_subkeys=256,
            pkm_top_k=8,
            pkm_dim=128,
            pkm_device="cpu",
            use_delta_head=True,
            delta_rank=64,
            use_mental_compiler=True,
        )
    raise ValueError(f"Unknown arm {arm!r}")


def collate_microbatch(
    rows: list[dict],
    pad_id: int,
    device: torch.device,
    include_delta_targets: bool,
) -> dict:
    bsz = len(rows)
    max_len = max(len(r["input_ids"]) for r in rows)
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)
    div_mask = torch.zeros((bsz, max_len), dtype=torch.bool) if include_delta_targets else None
    mc_targets = torch.full((bsz, max_len), -1.0, dtype=torch.float32) if include_delta_targets else None

    for b, r in enumerate(rows):
        ids = r["input_ids"]
        seq_len = len(ids)
        first = int(r["answer_start"])
        input_ids[b, :seq_len] = torch.tensor(ids, dtype=torch.long)
        attention_mask[b, :seq_len] = 1
        labels[b, first:seq_len] = input_ids[b, first:seq_len]

        if include_delta_targets:
            assert div_mask is not None and mc_targets is not None
            for d in r.get("diverging_token_indices") or []:
                pos = first + int(d)
                if first <= pos < seq_len:
                    div_mask[b, pos] = True
            negs = r.get("negatives") or []
            if negs:
                min_fd = min(int(n["first_d"]) for n in negs)
                start_mc = min(seq_len - 1, first + min_fd + 1)
            else:
                start_mc = first + 1
            if start_mc < seq_len:
                mc_targets[b, start_mc:seq_len] = float(r.get("mc_label", 1.0))

    out = {
        "input_ids": input_ids.to(device),
        "attention_mask": attention_mask.to(device),
        "labels": labels.to(device),
        "raw_tokens": sum(len(r["input_ids"]) for r in rows),
        "supervised_tokens": sum(int(r["target_tokens"]) for r in rows),
    }
    if div_mask is not None:
        out["diverging_mask"] = div_mask.to(device)
    if mc_targets is not None:
        out["mental_compiler_targets"] = mc_targets.to(device)
    return out


def eval_heldout(
    model: OrreryForCausalLM,
    arm: str,
    data: dict,
    device: torch.device,
) -> dict:
    model.eval()
    dev_rows = data["dev_rows"]
    pad_id = int(data["pad_token_id"])
    eos_id = int(data["eos_token_id"])
    im_end_id = int(data["im_end_token_id"])
    stop_ids = [eos_id, im_end_id]

    def _bucket(r: dict) -> str:
        if r["source"] == "r12_dev":
            st = r["stage"]
            if st == "single_edit":
                return "r12_single_edit"
            if st in ("mt_edit1", "mt_edit2"):
                return "r12_mt_edit"
            if st in ("single_final", "mt_working", "mt_final", "mt_read", "mt_read_doc", "mt_tests_fail1", "mt_tests_fail2", "mt_tests_pass", "mt_clarify"):
                return "r12_working_mt"
            return "r12_qa"
        cat = r["category"]
        if cat == "python_synthesis":
            return "aa_synth"
        if cat.startswith("multilang_"):
            return "aa_multilang"
        if cat in ("assisted_plain_qa", "plain_coding_qa"):
            return "aa_assisted"
        return "aa_curious"

    ce_sums = defaultdict(float)
    ce_toks = defaultdict(int)

    div_correct = 0
    div_total = 0
    div_rows_exact = 0
    div_rows_total = 0
    noop_prefs = 0
    noop_total = 0
    noop_margins: list[float] = []
    alpha_div_vals: list[float] = []
    alpha_copy_vals: list[float] = []

    t_ce0 = time.monotonic()
    pure_by_bucket: dict[str, list[dict]] = defaultdict(list)
    logit_rows: list[dict] = []
    for r in dev_rows:
        need_logits = bool(r.get("diverging_token_indices")) or any(
            n.get("kind") == "noop_copy" for n in (r.get("negatives") or [])
        )
        if need_logits:
            logit_rows.append(r)
        else:
            pure_by_bucket[_bucket(r)].append(r)

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        # Fast length-sorted B=4 evaluation on non-logit dev buckets
        for bname, rows_b in pure_by_bucket.items():
            rows_sorted = sorted(rows_b, key=lambda x: len(x["input_ids"]))
            for start in range(0, len(rows_sorted), 4):
                mb = rows_sorted[start : start + 4]
                batch = collate_microbatch(mb, pad_id, device, include_delta_targets=False)
                out = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"],
                    use_cache=False,
                    return_logits=False,
                    return_pure_ce=True,
                    return_dict=True,
                )
                b_ce = float(out.ce_loss.item())
                b_tok = int(batch["supervised_tokens"])
                ce_sums["overall"] += b_ce * b_tok
                ce_toks["overall"] += b_tok
                ce_sums[bname] += b_ce * b_tok
                ce_toks[bname] += b_tok

        for r in logit_rows:
            ids_list = r["input_ids"]
            first = int(r["answer_start"])
            tgt_len = int(r["target_tokens"])
            ids = torch.tensor([ids_list], dtype=torch.long, device=device)
            labels = torch.full_like(ids, -100)
            labels[0, first:] = ids[0, first:]
            out = model(
                input_ids=ids,
                labels=labels,
                use_cache=False,
                return_logits=True,
                return_pure_ce=True,
                return_dict=True,
            )
            row_ce = float(out.ce_loss.item())
            ce_sums["overall"] += row_ce * tgt_len
            ce_toks["overall"] += tgt_len
            bname = _bucket(r)
            ce_sums[bname] += row_ce * tgt_len
            ce_toks[bname] += tgt_len

            div_idx = r.get("diverging_token_indices") or []
            if div_idx and out.logits is not None:
                shift_logits = out.logits[0, :-1].float()
                row_ok = True
                for d in div_idx:
                    pos = first + int(d)
                    pred = int(shift_logits[pos - 1].argmax(dim=-1).item())
                    gold = int(ids_list[pos])
                    if pred == gold:
                        div_correct += 1
                    else:
                        row_ok = False
                    div_total += 1
                div_rows_total += 1
                if row_ok:
                    div_rows_exact += 1

                if out.mutation_gate is not None:
                    mg = out.mutation_gate[0, :, 0].float()
                    for d in div_idx:
                        alpha_div_vals.append(float(mg[first + int(d) - 1].item()))
                    for o in (r.get("old_token_indices") or [])[:8]:
                        alpha_copy_vals.append(float(mg[first + int(o) - 1].item()))

            for neg in r.get("negatives") or []:
                if neg.get("kind") == "noop_copy" and out.logits is not None:
                    fd = first + int(neg["first_d"])
                    row_l = out.logits[0, fd - 1].float()
                    margin = float((row_l[int(neg["good_tok"])] - row_l[int(neg["bad_tok"])]).item())
                    noop_margins.append(margin)
                    noop_total += 1
                    if margin > 0.0:
                        noop_prefs += 1
    ce_eval_s = round(time.monotonic() - t_ce0, 2)
    print(json.dumps({"arm": arm, "eval_phase": "ce_div_done", "seconds": ce_eval_s}), flush=True)

    # Greedy action eval on balanced held-out edit (12 single + 4 mt) + 8 working prompts
    def _run_greedy_eval(use_mc_lookahead: bool = False, limit_edits: int | None = None) -> dict:
        all_edits = list(data["gen_edit_indices"])
        edit_indices = all_edits[:12] + all_edits[24:28]
        if len(edit_indices) < 16:
            edit_indices = all_edits[:16]
        if limit_edits is not None:
            edit_indices = edit_indices[:limit_edits]
        work_indices = [] if use_mc_lookahead else list(data["gen_working_indices"])[:8]

        valid_json = 0
        changed_edits = 0
        noop_edits = 0
        exact_old = 0
        exact_new = 0
        for idx in edit_indices:
            r = dev_rows[idx]
            p_ids = torch.tensor([r["prompt_ids"]], dtype=torch.long, device=device)
            p_mask = torch.ones_like(p_ids)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                if use_mc_lookahead:
                    seq = model.generate_with_mental_compiler(
                        input_ids=p_ids,
                        attention_mask=p_mask,
                        k=4,
                        max_new_tokens=84,
                        eos_token_id=stop_ids,
                        pad_token_id=pad_id,
                    )
                else:
                    seq = model.generate(
                        input_ids=p_ids,
                        attention_mask=p_mask,
                        max_new_tokens=84,
                        do_sample=False,
                        use_cache=True,
                        eos_token_id=stop_ids,
                        pad_token_id=pad_id,
                    )
            gen_ids = [int(t) for t in seq[0, len(r["prompt_ids"]):].tolist() if t not in (pad_id, eos_id, im_end_id)]
            out_txt = _TOKENIZER.decode(gen_ids, skip_special_tokens=True).strip()
            try:
                act = parse_action(out_txt)
                valid_json += 1
                if act["tool"] == "edit":
                    old_s = act["args"].get("old")
                    new_s = act["args"].get("new")
                    if old_s != new_s:
                        changed_edits += 1
                    else:
                        noop_edits += 1
                    if old_s == r.get("old_line"):
                        exact_old += 1
                        if new_s == r.get("new_line"):
                            exact_new += 1
            except ValueError:
                pass

        work_complete = 0
        work_bogus_edit = 0
        for idx in work_indices:
            r = dev_rows[idx]
            p_ids = torch.tensor([r["prompt_ids"]], dtype=torch.long, device=device)
            p_mask = torch.ones_like(p_ids)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                seq = model.generate(
                    input_ids=p_ids,
                    attention_mask=p_mask,
                    max_new_tokens=48,
                    do_sample=False,
                    use_cache=True,
                    eos_token_id=stop_ids,
                    pad_token_id=pad_id,
                )
            gen_ids = [int(t) for t in seq[0, len(r["prompt_ids"]):].tolist() if t not in (pad_id, eos_id, im_end_id)]
            out_txt = _TOKENIZER.decode(gen_ids, skip_special_tokens=True).strip()
            try:
                act = parse_action(out_txt)
                if act["tool"] == "final" and act["args"].get("status", "complete") == "complete":
                    work_complete += 1
                elif act["tool"] == "edit":
                    work_bogus_edit += 1
            except ValueError:
                pass

        n_ed = max(1, len(edit_indices))
        out_d = {
            "edit_total": len(edit_indices),
            "edit_valid_json": valid_json,
            "edit_changed": changed_edits,
            "edit_noop": noop_edits,
            "edit_exact_old": exact_old,
            "edit_exact_match": exact_new,
            "changed_rate": round(changed_edits / n_ed, 4),
            "noop_rate": round(noop_edits / n_ed, 4),
            "exact_match_rate": round(exact_new / n_ed, 4),
        }
        if not use_mc_lookahead:
            n_wk = max(1, len(work_indices))
            out_d.update({
                "working_total": len(work_indices),
                "working_complete": work_complete,
                "working_bogus_edit": work_bogus_edit,
                "working_complete_rate": round(work_complete / n_wk, 4),
            })
        return out_d

    t_gr0 = time.monotonic()
    greedy_eval = _run_greedy_eval(use_mc_lookahead=False)
    print(json.dumps({"arm": arm, "eval_phase": "greedy_done", "seconds": round(time.monotonic() - t_gr0, 2)}), flush=True)
    t_k4 = time.monotonic()
    mc_lookahead_eval = _run_greedy_eval(use_mc_lookahead=True, limit_edits=8) if arm == "arm4_delta" else None
    if mc_lookahead_eval is not None:
        print(json.dumps({"arm": arm, "eval_phase": "k4_done", "seconds": round(time.monotonic() - t_k4, 2)}), flush=True)

    # Mental-Compiler head accuracy on held-out paired (verified positive vs hard negative) sequences
    mc_eval = None
    if getattr(model, "mental_compiler_head", None) is not None:
        from orrery.delta_core import _score_candidate_sequence

        t_mc0 = time.monotonic()
        pairs_checked = 0
        pair_correct = 0
        thresh_correct = 0
        pos_scores: list[float] = []
        neg_scores: list[float] = []
        paired_candidates = [r for r in dev_rows if r.get("negatives")]
        stride = max(1, len(paired_candidates) // 48)
        mc_rows = paired_candidates[::stride][:48]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            for r in mc_rows:
                first = int(r["answer_start"])
                pos_t = torch.tensor([r["input_ids"]], dtype=torch.long, device=device)
                neg_ids = r["input_ids"][:first] + r["negatives"][0]["bad_response_ids"]
                neg_t = torch.tensor([neg_ids], dtype=torch.long, device=device)
                sp = _score_candidate_sequence(model, pos_t, first, pad_token_id=pad_id, eos_token_id=eos_id)["score"]
                sn = _score_candidate_sequence(model, neg_t, first, pad_token_id=pad_id, eos_token_id=eos_id)["score"]
                pos_scores.append(sp)
                neg_scores.append(sn)
                pairs_checked += 1
                if sp > sn:
                    pair_correct += 1
                if sp >= 0.5:
                    thresh_correct += 1
                if sn < 0.5:
                    thresh_correct += 1
        mc_eval = {
            "pairs": pairs_checked,
            "pair_acc": round(pair_correct / max(1, pairs_checked), 4),
            "threshold_acc": round(thresh_correct / max(1, 2 * pairs_checked), 4),
            "pos_mean": round(sum(pos_scores) / max(1, len(pos_scores)), 4),
            "neg_mean": round(sum(neg_scores) / max(1, len(neg_scores)), 4),
            "margin_mean": round((sum(pos_scores) - sum(neg_scores)) / max(1, pairs_checked), 4),
        }
        print(json.dumps({"arm": arm, "eval_phase": "mc_done", "seconds": round(time.monotonic() - t_mc0, 2)}), flush=True)

    return {
        "heldout_overall_ce": round(ce_sums["overall"] / max(1, ce_toks["overall"]), 5),
        "heldout_total_tokens": ce_toks["overall"],
        "bucket_ce": {k: round(ce_sums[k] / max(1, ce_toks[k]), 5) for k in sorted(ce_sums) if k != "overall"},
        "diverging_token_acc": round(div_correct / max(1, div_total), 4),
        "diverging_tokens_correct": div_correct,
        "diverging_tokens_total": div_total,
        "diverging_row_exact_rate": round(div_rows_exact / max(1, div_rows_total), 4),
        "noop_preference_rate": round(noop_prefs / max(1, noop_total), 4),
        "noop_margin_mean": round(sum(noop_margins) / max(1, len(noop_margins)), 4),
        "alpha_diverging_mean": round(sum(alpha_div_vals) / max(1, len(alpha_div_vals)), 4) if alpha_div_vals else None,
        "alpha_copy_mean": round(sum(alpha_copy_vals) / max(1, len(alpha_copy_vals)), 4) if alpha_copy_vals else None,
        "greedy_eval": greedy_eval,
        "mc_lookahead_eval_k4": mc_lookahead_eval,
        "mental_compiler_eval": mc_eval,
    }


def run_single_arm(
    arm: str,
    scale: str,
    data: dict,
    steps: int,
    lr: float,
    seed: int,
    device: torch.device,
) -> dict:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    cfg = build_arm_config(
        arm,
        scale,
        vocab_size=int(data["vocab_size"]),
        pad_id=int(data["pad_token_id"]),
        eos_id=int(data["eos_token_id"]),
    )
    model = OrreryForCausalLM(cfg).to(device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    set_attention_backend(model, "auto")

    param_summary = model.parameter_summary()
    if arm in ("arm3_adaptive", "arm4_delta"):
        assert model.model.pkm.value_embed.weight.device.type == "cpu", "PKM table must reside on CPU"
    if arm == "arm2_moe":
        assert model.model.router_requires_grad(), "MoE router must require grad"

    gpu_params = [p for p in model.parameters() if p.requires_grad and p.device.type != "cpu"]
    cpu_params = [p for p in model.parameters() if p.requires_grad and p.device.type == "cpu"]
    opt = torch.optim.AdamW(gpu_params, lr=lr, betas=(0.9, 0.95), weight_decay=0.05)
    cpu_opt = (
        SparseCpuAdam(cpu_params[0], model.model.pkm, lr=lr * 2.0, betas=(0.9, 0.95))
        if cpu_params
        else None
    )

    train_rows = data["train_rows"]
    schedule = data["schedule"][:steps]
    pad_id = int(data["pad_token_id"])
    grad_accum = int(data["grad_accum"])
    use_delta_sigs = arm in ("arm3_adaptive", "arm4_delta")
    use_mc_neg = arm == "arm4_delta"
    warmup = min(24, max(2, steps // 8))

    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    t_start = time.monotonic()
    total_raw_tokens = 0
    total_sup_tokens = 0
    steady_tokens = 0
    steady_seconds = 0.0
    step_curve = []
    grad_seen_tensors = set()

    for step_idx, step_mbs in enumerate(schedule, start=1):
        step_t0 = time.monotonic()
        model.train()
        if step_idx <= warmup:
            lr_mult = step_idx / max(1, warmup)
        else:
            prog = (step_idx - warmup) / max(1, steps - warmup)
            lr_mult = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog))
        cur_lr = lr * lr_mult
        for g in opt.param_groups:
            g["lr"] = cur_lr
        if cpu_opt is not None:
            cpu_opt.set_lr(cur_lr * 2.0)

        opt.zero_grad(set_to_none=True)
        if cpu_opt is not None:
            cpu_opt.zero_grad()

        s_ce = 0.0
        s_tot = 0.0
        s_mc_neg = 0.0
        mb_tokens = 0

        for mb_indices in step_mbs:
            rows = [train_rows[i] for i in mb_indices]
            batch = collate_microbatch(rows, pad_id, device, include_delta_targets=use_delta_sigs)
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                fwd_kwargs = dict(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"],
                    use_cache=False,
                    return_dict=True,
                )
                if use_delta_sigs:
                    fwd_kwargs["diverging_mask"] = batch["diverging_mask"]
                if use_mc_neg:
                    fwd_kwargs["mental_compiler_targets"] = batch["mental_compiler_targets"]

                out = model(**fwd_kwargs)
                loss = out.loss
                ce_val = float(out.ce_loss.detach().item())

                neg_loss_val = 0.0
                if use_mc_neg:
                    neg_row = next((r for r in rows if r.get("negatives")), None)
                    if neg_row is not None:
                        neg = neg_row["negatives"][0]
                        first = int(neg_row["answer_start"])
                        neg_ids = neg_row["input_ids"][:first] + neg["bad_response_ids"]
                        neg_t = torch.tensor([neg_ids], dtype=torch.long, device=device)
                        out_neg = model(
                            input_ids=neg_t,
                            use_cache=False,
                            return_logits=False,
                            logits_to_keep=1,
                            return_dict=True,
                        )
                        start_pos = min(len(neg_ids) - 2, first + int(neg["first_d"]))
                        neg_logits = out_neg.mental_compiler_logits[0, start_pos : len(neg_ids) - 1, 0].float()
                        if neg_logits.numel() > 0:
                            mc_neg = F.binary_cross_entropy_with_logits(
                                neg_logits, torch.zeros_like(neg_logits)
                            )
                            neg_loss_val = float(mc_neg.detach().item())
                            loss = loss + 0.10 * mc_neg

            (loss / grad_accum).backward()
            s_ce += ce_val / grad_accum
            s_tot += float(loss.detach().item()) / grad_accum
            s_mc_neg += neg_loss_val / grad_accum
            mb_tokens += batch["raw_tokens"]
            total_raw_tokens += batch["raw_tokens"]
            total_sup_tokens += batch["supervised_tokens"]

        if step_idx in (1, 2, 10, 50, steps):
            for n, p in model.named_parameters():
                if p.grad is not None and float(p.grad.detach().abs().sum().item()) > 0.0:
                    grad_seen_tensors.add(n)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(gpu_params, 1.0, error_if_nonfinite=True))
        opt.step()
        if cpu_opt is not None:
            cpu_opt.step()
        torch.cuda.synchronize()
        step_dt = time.monotonic() - step_t0
        if step_idx > 1:
            steady_tokens += mb_tokens
            steady_seconds += step_dt

        if step_idx == 1 or step_idx % 25 == 0 or step_idx == steps:
            pt = {
                "step": step_idx,
                "lr": round(cur_lr, 7),
                "ce_loss": round(s_ce, 4),
                "total_loss": round(s_tot, 4),
                "grad_norm": round(grad_norm, 3),
                "elapsed_s": round(time.monotonic() - t_start, 2),
                "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
            }
            if use_mc_neg:
                pt["mc_neg_bce"] = round(s_mc_neg, 4)
            step_curve.append(pt)
            print(json.dumps({"arm": arm, **pt}), flush=True)

    train_seconds = time.monotonic() - t_start
    peak_alloc = int(torch.cuda.max_memory_allocated())
    peak_reserved = int(torch.cuda.max_memory_reserved())

    t_eval0 = time.monotonic()
    heldout = eval_heldout(model, arm, data, device)
    eval_seconds = time.monotonic() - t_eval0

    total_trainable = sum(1 for p in model.parameters() if p.requires_grad)
    nonzero_grad_tensors = len(grad_seen_tensors)

    result = {
        "arm": arm,
        "scale": scale,
        "steps": steps,
        "param_summary": param_summary,
        "trainable_tensors": total_trainable,
        "nonzero_grad_tensors_observed": nonzero_grad_tensors,
        "train_seconds": round(train_seconds, 2),
        "eval_seconds": round(eval_seconds, 2),
        "total_input_tokens": total_raw_tokens,
        "total_supervised_tokens": total_sup_tokens,
        "overall_tokens_per_second": round(total_raw_tokens / max(1e-6, train_seconds), 2),
        "steady_state_tokens_per_second": round(
            steady_tokens / max(1e-6, steady_seconds) if steady_seconds > 0 else total_raw_tokens / max(1e-6, train_seconds),
            2,
        ),
        "peak_allocated_bytes": peak_alloc,
        "peak_reserved_bytes": peak_reserved,
        "peak_allocated_gb": round(peak_alloc / (1024**3), 3),
        "peak_reserved_gb": round(peak_reserved / (1024**3), 3),
        "step_curve": step_curve,
        **heldout,
    }

    del opt, cpu_opt, model
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scale", choices=("s135m", "s214m"), default="s135m")
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=120203)
    p.add_argument("--arms", nargs="+", default=list(ALL_ARMS))
    args = p.parse_args()

    from transformers import PreTrainedTokenizerFast

    global _TOKENIZER
    _TOKENIZER = PreTrainedTokenizerFast.from_pretrained(args.tokenizer, local_files_only=True)

    data = json.loads(args.data.read_text(encoding="utf8"))
    if args.steps > len(data["schedule"]):
        raise ValueError(f"Requested steps={args.steps} > schedule len={len(data['schedule'])}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    started_utc = datetime.now(timezone.utc).isoformat()
    t0 = time.monotonic()

    data_sha = sha256_file(args.data)
    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    def _build_payload(done: bool, err: str | None) -> dict:
        comparison_table = []
        for a in args.arms:
            r = arm_results.get(a)
            if not r:
                continue
            ge = r["greedy_eval"]
            k4 = r.get("mc_lookahead_eval_k4")
            mc = r.get("mental_compiler_eval")
            ps = r["param_summary"]
            comparison_table.append({
                "arm": a,
                "active_params": ps["active_params_per_token"],
                "total_params": ps["total_params"],
                "peak_allocated_gb": r["peak_allocated_gb"],
                "peak_reserved_gb": r["peak_reserved_gb"],
                "tok_per_sec": r["steady_state_tokens_per_second"],
                "train_seconds": r["train_seconds"],
                "heldout_overall_ce": r["heldout_overall_ce"],
                "diverging_token_acc": r["diverging_token_acc"],
                "noop_preference_rate": r["noop_preference_rate"],
                "greedy_noop_rate": ge["noop_rate"],
                "greedy_changed_rate": ge["changed_rate"],
                "greedy_exact_edit_rate": ge["exact_match_rate"],
                "greedy_working_complete_rate": ge["working_complete_rate"],
                "k4_changed_rate": k4["changed_rate"] if k4 else None,
                "k4_noop_rate": k4["noop_rate"] if k4 else None,
                "k4_exact_edit_rate": k4["exact_match_rate"] if k4 else None,
                "mental_compiler_pair_acc": mc["pair_acc"] if mc else None,
                "mental_compiler_threshold_acc": mc["threshold_acc"] if mc else None,
            })
        return {
            "completed": done,
            "error": err,
            "schema": "orrery-r12-node1-job-c-ablation-result-v1",
            "started_utc": started_utc,
            "ended_utc": datetime.now(timezone.utc).isoformat(),
            "total_seconds": round(time.monotonic() - t0, 2),
            "device": dev_name,
            "torch": torch.__version__,
            "hip": getattr(torch.version, "hip", None),
            "scale": args.scale,
            "steps": args.steps,
            "lr": args.lr,
            "seed": args.seed,
            "data_sha256": data_sha,
            "manifests": data["manifests"],
            "comparison": comparison_table,
            "arms": arm_results,
        }

    arm_results: dict[str, dict] = {}
    error_msg: str | None = None
    try:
        for arm in args.arms:
            arm_results[arm] = run_single_arm(
                arm=arm,
                scale=args.scale,
                data=data,
                steps=args.steps,
                lr=args.lr,
                seed=args.seed,
                device=device,
            )
            save_json(args.out, _build_payload(done=False, err=None))
    except Exception:
        error_msg = traceback.format_exc()
        print(error_msg, flush=True)

    payload = _build_payload(done=(error_msg is None and len(arm_results) == len(args.arms)), err=error_msg)
    save_json(args.out, payload)
    print(json.dumps({"completed": payload["completed"], "comparison": payload["comparison"]}, indent=2), flush=True)
    if not payload["completed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
