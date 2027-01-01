"""Optional DPO or reference-free SimPO on local coding preferences, with optional SFT NLL retention anchor."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from array import array
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import PreTrainedTokenizerFast

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from orrery.checkpointing import (
    _default_mmap,
    capture_rng_state,
    extract_clean_model_state_dict,
    extract_router_pi_integrals,
    find_non_finite_tensors,
    load_router_pi_integrals,
    load_state_file,
    restore_rng_state,
)
from orrery.configuration_orrery import OrreryConfig
from orrery.dpo_batch_planner import PLANNER_MODES as DPO_PLANNER_MODES, plan_pairs_for_mode
from orrery.modeling_orrery import OrreryForCausalLM, set_attention_backend, unwrap_compiled_model
from orrery.posttrain_code import (
    _atomic_torch_save,
    _autocast,
    _forbidden_markers,
    _prompt_key,
    _unpacked_chat_fwd_kwargs,
    best_blob_path,
    collate_examples,
    compile_posttrain_blocks,
    configure_chat_tokenizer,
    encode_pair,
    export_model,
    write_best_blob,
)
from orrery.sparse_adapters import (
    configure_cplm_head,
    configure_shared_expert,
    configure_sparse_expert_outputs,
    load_sparse_parameter_state,
    promote_trainable_to_fp32,
    restore_param_dtypes,
    sparse_parameter_state,
    sparse_parameters_finite,
)


def checkpoint_fingerprint(directory: Path) -> str:
    """Bind the reference to local config, tokenizer and weight contents."""
    files = [directory / name for name in ("config.json", "tokenizer.json", "tokenizer_config.json")]
    files += sorted(directory.glob("*.safetensors"))
    if not files[-1].suffix == ".safetensors":
        raise ValueError(f"No safetensors weights found in {directory}")
    digest = hashlib.sha256()
    for file in files:
        digest.update(file.name.encode("utf8"))
        with file.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def check_prompt_disjoint(train_keys, val_keys):
    """Train and validation must not share a prompt; fail loudly instead of silently keeping the overlap."""
    if train_keys & val_keys:
        raise ValueError("Preference train and validation prompts overlap")


def _pair_key(record):
    norm = lambda text: " ".join(text.split())
    return hashlib.sha256(json.dumps([norm(record[k]) for k in ("prompt", "chosen", "rejected")]).encode("utf8")).hexdigest()


def read_preferences(path, tokenizer, max_length, limit, max_pairs_per_prompt=1, allow_agent_markers=False):
    """Read preference pairs. Up to `max_pairs_per_prompt` distinct (chosen, rejected) pairs are kept per prompt
    (file order); exact duplicate pairs and pairs beyond that count are dropped as duplicates. Default 1 keeps
    the original one-pair-per-prompt behaviour."""
    if max_pairs_per_prompt < 1:
        raise ValueError("max_pairs_per_prompt must be positive")
    rows, keys = [], set()
    per_prompt, seen_pairs = {}, set()
    counts = {"read": 0, "duplicate": 0, "too_long": 0, "beyond_limit": 0}
    digest = hashlib.sha256()
    reserved = _forbidden_markers(tokenizer, False, allow_agent_markers=allow_agent_markers)
    with Path(path).open("rb") as handle:
        for line_number, line in enumerate(handle, 1):
            digest.update(line)
            if not line.strip():
                continue
            counts["read"] += 1
            record = json.loads(line)
            if not isinstance(record, dict) or not all(isinstance(record.get(k), str) and record[k].strip() for k in ("prompt", "chosen", "rejected")):
                raise ValueError(f"{path}:{line_number} needs prompt, chosen and rejected strings")
            if record["chosen"].strip() == record["rejected"].strip():
                raise ValueError(f"{path}:{line_number} has identical preference answers")
            if any(token in record[k] for k in ("prompt", "chosen", "rejected") for token in reserved):
                raise ValueError(f"{path}:{line_number} contains a reserved chat marker")
            key = _prompt_key(record["prompt"])
            pair = _pair_key(record)
            if pair in seen_pairs or per_prompt.get(key, 0) >= max_pairs_per_prompt:
                counts["duplicate"] += 1
                continue
            keys.add(key)
            if len(rows) >= limit:
                counts["beyond_limit"] += 1
                continue
            answers = [
                encode_pair(tokenizer, record["prompt"], record[k], max_length, allow_agent_markers=allow_agent_markers)
                for k in ("chosen", "rejected")
            ]
            if any(answer is None for answer in answers):
                counts["too_long"] += 1
                continue
            seen_pairs.add(pair)
            per_prompt[key] = per_prompt.get(key, 0) + 1
            compact = [
                {"input_ids": array("I", row["input_ids"]), "target_tokens": row["target_tokens"],
                     "answer_start": len(row["input_ids"]) - row["target_tokens"]}
                for row in answers
            ]
            rows.append({"chosen": compact[0], "rejected": compact[1]})
    if not rows:
        raise ValueError(f"No complete usable preference pairs in {path}")
    counts["used"] = len(rows)
    return rows, keys, digest.hexdigest(), counts


def _head_logprob(hidden, weight, targets, softcap):
    logits = F.linear(hidden, weight)
    if softcap > 0:
        logits = softcap * torch.tanh(logits / softcap)
    return -F.cross_entropy(logits.float(), targets, reduction="sum")


def _head_logprob_tokens(hidden, weight, targets, softcap):
    logits = F.linear(hidden, weight)
    if softcap > 0:
        logits = softcap * torch.tanh(logits / softcap)
    return -F.cross_entropy(logits.float(), targets, reduction="none")


def sequence_logprobs(
    model,
    batch,
    chunk_size=128,
    *,
    return_aux_loss: bool = False,
    return_lengths: bool = False,
    causal_right_padding: bool = False,
):
    """Sum shifted assistant-token log probabilities without prompt or padding targets."""
    raw_model = model
    while hasattr(raw_model, "_orig_mod"):
        raw_model = raw_model._orig_mod
    extra_fwd_kw = _unpacked_chat_fwd_kwargs(raw_model)
    if causal_right_padding and "attention_mask" in batch:
        extra_fwd_kw = {**extra_fwd_kw, "causal_right_padding": True}
    outputs = model.model(
        input_ids=batch["input_ids"],
        attention_mask=batch.get("attention_mask"),
        use_cache=False,
        return_dict=True,
        **extra_fwd_kw,
    )
    hidden = outputs.last_hidden_state[:, :-1]
    targets = batch["labels"][:, 1:]
    softcap = float(getattr(raw_model.config, "logit_softcap", 0.0))
    keep_mask = targets != -100
    counts_list = keep_mask.sum(dim=1).tolist()
    if any(c == 0 for c in counts_list):
        raise ValueError("Every preference answer needs at least one supervised token")
    step_chunk = max(1, int(chunk_size))
    if getattr(raw_model, "cplm_head", None) is not None:
        use_ckpt = torch.is_grad_enabled() and (
            outputs.last_hidden_state.requires_grad
            or raw_model.lm_head.weight.requires_grad
            or any(p.requires_grad for p in raw_model.cplm_head.parameters())
        )
        per_tok_nll, _, _ = raw_model.cplm_head.forward_nll(
            outputs.last_hidden_state,
            batch["input_ids"],
            targets,
            raw_model.lm_head.weight,
            attention_mask=batch.get("attention_mask"),
            bos_token_id=getattr(raw_model.config, "bos_token_id", None),
            softcap=softcap,
            chunk_size=step_chunk,
            use_chunked=use_ckpt,
        )
        stacked = (-per_tok_nll * keep_mask.to(per_tok_nll.dtype)).sum(dim=1)
    else:
        flat_keep = keep_mask.reshape(-1)
        all_states = hidden.reshape(-1, hidden.shape[-1])[flat_keep]
        all_labels = targets.reshape(-1)[flat_keep]
        use_ckpt = torch.is_grad_enabled() and (all_states.requires_grad or raw_model.lm_head.weight.requires_grad)
        token_chunks = []
        for start in range(0, all_states.shape[0], step_chunk):
            x = all_states[start : start + step_chunk]
            y = all_labels[start : start + step_chunk]
            if use_ckpt:
                val = checkpoint(_head_logprob_tokens, x, raw_model.lm_head.weight, y, softcap, use_reentrant=False)
            else:
                val = _head_logprob_tokens(x, raw_model.lm_head.weight, y, softcap)
            token_chunks.append(val)
        all_token_lp = token_chunks[0] if len(token_chunks) == 1 else torch.cat(token_chunks, dim=0)
        stacked = torch.stack([seg.sum() for seg in torch.split(all_token_lp, counts_list)])
    len_tensor = (
        torch.tensor([float(c) for c in counts_list], device=stacked.device, dtype=torch.float32)
        if return_lengths
        else None
    )
    if return_aux_loss and return_lengths:
        return stacked, len_tensor, getattr(outputs, "aux_loss", None)
    if return_aux_loss:
        return stacked, getattr(outputs, "aux_loss", None)
    if return_lengths:
        return stacked, len_tensor
    return stacked


def preference_loss(
    chosen,
    rejected,
    reference_chosen=None,
    reference_rejected=None,
    beta: float = 0.1,
    *,
    loss_type: str = "dpo",
    chosen_lengths: torch.Tensor | None = None,
    rejected_lengths: torch.Tensor | None = None,
    simpo_gamma: float = 0.5,
):
    if loss_type == "simpo":
        return simpo_loss(
            chosen,
            rejected,
            chosen_lengths,
            rejected_lengths,
            beta=beta,
            gamma=simpo_gamma,
        )
    if loss_type != "dpo":
        raise ValueError(f"Unsupported preference loss_type={loss_type!r}")
    if reference_chosen is None or reference_rejected is None:
        raise ValueError("DPO requires reference_chosen and reference_rejected")
    margin = beta * ((chosen - rejected) - (reference_chosen - reference_rejected))
    return -F.logsigmoid(margin), margin


def simpo_loss(chosen, rejected, chosen_lengths, rejected_lengths, beta: float, gamma: float = 0.5):
    """Reference-free length-normalized SimPO preference loss (arXiv:2405.14734)."""
    if chosen_lengths is None or rejected_lengths is None:
        raise ValueError("SimPO requires chosen_lengths and rejected_lengths")
    chosen_avg = chosen / chosen_lengths.to(device=chosen.device, dtype=torch.float32).clamp(min=1.0)
    rejected_avg = rejected / rejected_lengths.to(device=rejected.device, dtype=torch.float32).clamp(min=1.0)
    margin = beta * (chosen_avg - rejected_avg) - gamma
    return -F.logsigmoid(margin), margin


def score_pairs(
    model,
    tokenizer,
    rows,
    device,
    chunk_size,
    *,
    return_aux_loss: bool = False,
    return_lengths: bool = False,
    pair_pack_max_tokens: int = 0,
):
    raw_m = model
    while hasattr(raw_m, "_orig_mod"):
        raw_m = raw_m._orig_mod
    c_examples = [row["chosen"] for row in rows]
    r_examples = [row["rejected"] for row in rows]
    if pair_pack_max_tokens > 0 and not return_aux_loss and rows:
        no_dropout = (
            float(getattr(raw_m.config, "resid_dropout", 0.0)) == 0.0
            and float(getattr(raw_m.config, "embed_dropout", 0.0)) == 0.0
        )
        max_w = math.ceil(max(len(ex["input_ids"]) for ex in (*c_examples, *r_examples)) / 8) * 8
        if no_dropout and (2 * len(rows) * max_w <= pair_pack_max_tokens):
            n_rows = len(rows)
            batch = collate_examples(c_examples + r_examples, tokenizer.pad_token_id, device)
            with _autocast(device):
                if return_lengths:
                    scores, lengths = sequence_logprobs(
                        model, batch, chunk_size, return_lengths=True, causal_right_padding=True
                    )
                    return scores[:n_rows], scores[n_rows:], lengths[:n_rows], lengths[n_rows:]
                scores = sequence_logprobs(model, batch, chunk_size, causal_right_padding=True)
                return [scores[:n_rows], scores[n_rows:]]

    result = []
    lengths = []
    aux_terms = []
    for examples in (c_examples, r_examples):
        batch = collate_examples(examples, tokenizer.pad_token_id, device)
        with _autocast(device):
            if return_aux_loss and return_lengths:
                score, length, aux = sequence_logprobs(
                    model, batch, chunk_size, return_aux_loss=True, return_lengths=True, causal_right_padding=True
                )
                result.append(score)
                lengths.append(length)
                if aux is not None:
                    aux_terms.append(aux)
            elif return_aux_loss:
                score, aux = sequence_logprobs(
                    model, batch, chunk_size, return_aux_loss=True, causal_right_padding=True
                )
                result.append(score)
                if aux is not None:
                    aux_terms.append(aux)
            elif return_lengths:
                score, length = sequence_logprobs(
                    model, batch, chunk_size, return_lengths=True, causal_right_padding=True
                )
                result.append(score)
                lengths.append(length)
            else:
                result.append(sequence_logprobs(model, batch, chunk_size, causal_right_padding=True))
    aux_loss = sum(aux_terms) / len(aux_terms) if aux_terms else None
    if return_aux_loss and return_lengths:
        return result[0], result[1], lengths[0], lengths[1], aux_loss
    if return_aux_loss:
        return result[0], result[1], aux_loss
    if return_lengths:
        return result[0], result[1], lengths[0], lengths[1]
    return result


def plan_update_pair_groups(
    groups: list[list[dict]],
    planner_mode: str,
    token_cap: int,
    *,
    max_pairs: int = 16,
    max_length: int = 8192,
    pad_multiple: int = 8,
) -> list[tuple[list[dict], bool]]:
    """Partition one logical optimizer update's pairs using ``planner_mode``.

    Returns ``(sub_batch_rows, split_sides)`` tuples preserving 100% of the exact
    pair membership inside the optimizer step. When ``planner_mode == 'legacy'``,
    returns ``[(g, False) for g in groups]`` unchanged.
    """
    mode_norm = str(planner_mode).strip().lower()
    if mode_norm == "legacy":
        return [(g, False) for g in groups]
    if mode_norm not in DPO_PLANNER_MODES:
        raise ValueError(f"Unsupported --dpo-batch-planner={planner_mode!r}; expected one of {DPO_PLANNER_MODES}")
    flat_rows = [row for g in groups for row in g]
    if not flat_rows:
        return []
    pair_lens = [(len(row["chosen"]["input_ids"]), len(row["rejected"]["input_ids"])) for row in flat_rows]
    batches = plan_pairs_for_mode(
        pair_lens,
        mode_norm,
        token_cap,
        max_pairs=max_pairs,
        max_length=max_length,
        pad_multiple=pad_multiple,
        allow_split_fallback=True,
    )
    return [([flat_rows[i] for i in batch.indices], batch.split_sides) for batch in batches]


@torch.no_grad()
def _score_pairs_no_grad_sorted(
    model,
    tokenizer,
    rows,
    device,
    chunk_size: int,
    *,
    max_batch_tokens: int,
    max_batch_seqs: int = 16,
    return_lengths: bool = False,
    planner_mode: str = "legacy",
):
    """Score (chosen, rejected) pairs under no_grad by length-sorting sequences or exact DP pair fusion."""
    n_pairs = len(rows)
    if n_pairs == 0:
        empty = torch.empty((0,), dtype=torch.float32, device=device)
        return (empty, empty, empty, empty) if return_lengths else (empty, empty)

    eff_token_cap = max(8, int(max_batch_tokens))
    eff_seq_cap = max(1, int(max_batch_seqs))
    eval_chunk = max(int(chunk_size), 512)
    mode_norm = str(planner_mode).strip().lower()
    if mode_norm != "legacy":
        pair_lens = [(len(r["chosen"]["input_ids"]), len(r["rejected"]["input_ids"])) for r in rows]
        max_len = max(math.ceil(max(c, r) / 8) * 8 for c, r in pair_lens)
        planned = plan_pairs_for_mode(
            pair_lens,
            mode_norm,
            eff_token_cap,
            max_pairs=max(1, eff_seq_cap // 2),
            max_length=max_len,
            pad_multiple=8,
            allow_split_fallback=True,
        )
        all_scores = torch.empty((2 * n_pairs,), dtype=torch.float32, device=device)
        all_lengths = torch.empty((2 * n_pairs,), dtype=torch.float32, device=device) if return_lengths else None
        for batch in planned:
            sub_rows = [rows[i] for i in batch.indices]
            idx_c = torch.tensor([2 * i for i in batch.indices], dtype=torch.long, device=device)
            idx_r = torch.tensor([2 * i + 1 for i in batch.indices], dtype=torch.long, device=device)
            pack_cap = 0 if batch.split_sides else eff_token_cap
            if return_lengths:
                sc_c, sc_r, ln_c, ln_r = score_pairs(
                    model, tokenizer, sub_rows, device, eval_chunk, return_lengths=True, pair_pack_max_tokens=pack_cap
                )
                all_scores.index_copy_(0, idx_c, sc_c)
                all_scores.index_copy_(0, idx_r, sc_r)
                assert all_lengths is not None
                all_lengths.index_copy_(0, idx_c, ln_c)
                all_lengths.index_copy_(0, idx_r, ln_r)
            else:
                sc_c, sc_r = score_pairs(
                    model, tokenizer, sub_rows, device, eval_chunk, pair_pack_max_tokens=pack_cap
                )
                all_scores.index_copy_(0, idx_c, sc_c)
                all_scores.index_copy_(0, idx_r, sc_r)
        pairs_sc = all_scores.view(n_pairs, 2)
        if return_lengths:
            assert all_lengths is not None
            pairs_ln = all_lengths.view(n_pairs, 2)
            return pairs_sc[:, 0], pairs_sc[:, 1], pairs_ln[:, 0], pairs_ln[:, 1]
        return pairs_sc[:, 0], pairs_sc[:, 1]

    flat_items = []
    for idx, row in enumerate(rows):
        for side_off, side in enumerate(("chosen", "rejected")):
            ex = row[side]
            seq_len = len(ex["input_ids"])
            pad_w = math.ceil(seq_len / 8) * 8
            flat_items.append((pad_w, seq_len, 2 * idx + side_off, ex))
    flat_items.sort(key=lambda item: (item[0], item[1], item[2]))

    all_scores = torch.empty((2 * n_pairs,), dtype=torch.float32, device=device)
    all_lengths = torch.empty((2 * n_pairs,), dtype=torch.float32, device=device) if return_lengths else None

    pos = 0
    total_seqs = len(flat_items)
    while pos < total_seqs:
        end = pos + 1
        while end < total_seqs and (end - pos) < eff_seq_cap:
            next_w = flat_items[end][0]
            if (end - pos + 1) * next_w > eff_token_cap:
                break
            end += 1
        group = flat_items[pos:end]
        pos = end
        orig_indices = torch.tensor([g[2] for g in group], dtype=torch.long, device=device)
        batch = collate_examples([g[3] for g in group], tokenizer.pad_token_id, device)
        with _autocast(device):
            if return_lengths:
                sc, ln = sequence_logprobs(
                    model, batch, eval_chunk, return_lengths=True, causal_right_padding=True
                )
                all_scores.index_copy_(0, orig_indices, sc)
                assert all_lengths is not None
                all_lengths.index_copy_(0, orig_indices, ln)
            else:
                sc = sequence_logprobs(model, batch, eval_chunk, causal_right_padding=True)
                all_scores.index_copy_(0, orig_indices, sc)

    pairs_sc = all_scores.view(n_pairs, 2)
    if return_lengths:
        assert all_lengths is not None
        pairs_ln = all_lengths.view(n_pairs, 2)
        return pairs_sc[:, 0], pairs_sc[:, 1], pairs_ln[:, 0], pairs_ln[:, 1]
    return pairs_sc[:, 0], pairs_sc[:, 1]


@torch.no_grad()
def evaluate_preferences(
    model,
    tokenizer,
    rows,
    device,
    batch_size,
    beta,
    chunk_size,
    *,
    loss_type: str = "dpo",
    simpo_gamma: float = 0.5,
    sft_nll_coef: float = 0.0,
    max_batch_tokens: int | None = None,
    planner_mode: str = "legacy",
):
    was_training = model.training
    try:
        model.eval()
        if not rows:
            raise ValueError("Preference validation requires at least one pair")
        max_row_w = max(
            (
                math.ceil(max(len(r["chosen"]["input_ids"]), len(r["rejected"]["input_ids"])) / 8) * 8
                for r in rows
            ),
            default=8,
        )
        token_budget = (
            int(max_batch_tokens)
            if max_batch_tokens is not None
            else max(int(batch_size) * max_row_w, min(8192, 4 * max_row_w))
        )
        seq_cap = max(int(batch_size) * 2, 16)
        chosen, rejected, chosen_len, rejected_len = _score_pairs_no_grad_sorted(
            model,
            tokenizer,
            rows,
            device,
            chunk_size,
            max_batch_tokens=token_budget,
            max_batch_seqs=seq_cap,
            return_lengths=True,
            planner_mode=planner_mode,
        )
        if loss_type == "simpo":
            pref_losses, margin = preference_loss(
                chosen,
                rejected,
                beta=beta,
                loss_type="simpo",
                chosen_lengths=chosen_len,
                rejected_lengths=rejected_len,
                simpo_gamma=simpo_gamma,
            )
        else:
            refs = torch.tensor([row["reference"] for row in rows], dtype=torch.float32, device=device).reshape(len(rows), 2)
            pref_losses, margin = preference_loss(chosen, rejected, refs[:, 0], refs[:, 1], beta)
        chosen_nll = -chosen / chosen_len
        losses = pref_losses + sft_nll_coef * chosen_nll if sft_nll_coef > 0.0 else pref_losses
        totals = torch.stack(
            [
                losses.sum(),
                (margin > 0).sum().to(torch.float32),
                margin.sum(),
                (chosen - rejected).sum(),
                pref_losses.sum(),
                chosen_nll.sum(),
            ]
        )
    finally:
        model.train(was_training)
    result = (totals / len(rows)).cpu().tolist()
    if not all(math.isfinite(value) for value in result):
        raise ValueError("Preference validation produced nonfinite metrics")
    return {
        "loss": result[0],
        "preference_loss": result[4],
        "chosen_nll": result[5],
        "sft_nll_loss": float(sft_nll_coef) * result[5],
        "accuracy": result[1],
        "reward_margin": result[2],
        "policy_logprob_margin": result[3],
        "pairs": len(rows),
        "loss_type": loss_type,
        "simpo_gamma": float(simpo_gamma),
        "sft_nll_coef": float(sft_nll_coef),
    }


def materialize_preference_schedule(
    num_train: int,
    *,
    seed: int,
    steps: int,
    grad_accum: int,
    batch_size: int,
) -> tuple[list[list[list[int]]], list[int]]:
    """Materialize the exact deterministic `(step -> microbatch -> pair_indices)` schedule and sorted unique indices."""
    n = int(num_train)
    n_steps = int(steps)
    n_accum = int(grad_accum)
    bsz = int(batch_size)
    if n <= 0 or n_steps <= 0 or n_accum <= 0 or bsz <= 0:
        return [], []
    epoch = 0
    cursor = 0
    order = list(range(n))
    random.Random(int(seed) + epoch).shuffle(order)
    step_groups: list[list[list[int]]] = []
    seen: set[int] = set()
    for _ in range(n_steps):
        groups: list[list[int]] = []
        for _ in range(n_accum):
            if cursor >= n:
                cursor, epoch = 0, epoch + 1
                order = list(range(n))
                random.Random(int(seed) + epoch).shuffle(order)
            selected_idx = order[cursor : cursor + bsz]
            cursor += len(selected_idx)
            groups.append(selected_idx)
            seen.update(selected_idx)
        step_groups.append(groups)
    return step_groups, sorted(seen)


def scheduled_lr(step: int, steps: int, base_lr: float, warmup: int, schedule: str = "constant", min_ratio: float = 0.1) -> float:
    """Compute optimizer LR for zero-indexed ``step`` under ``constant`` (warmup-only) or ``cosine`` decay."""
    if warmup > 0 and step < warmup:
        return base_lr * ((step + 1) / warmup)
    if schedule == "cosine":
        decay_steps = max(1, steps - warmup)
        progress = min(1.0, max(0.0, (step - warmup) / decay_steps))
        return base_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress)))
    return base_lr


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "train", "validation", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--reference", type=Path, help="Frozen SFT checkpoint; defaults to --model")
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--max-records", type=int, default=10000)
    p.add_argument("--max-pairs-per-prompt", type=int, default=1,
                   help="Distinct pairs kept per prompt (default 1). Use the builder's --max-pairs-per-task for stage3c_to_dpo_pairs output.")
    p.add_argument("--max-validation-examples", type=int, default=128)
    p.add_argument("--head-chunk-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=5e-7)
    p.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant",
                   help="LR schedule after linear warmup (default constant; cosine decays to 10%% of --lr).")
    p.add_argument("--allow-agent-markers", action="store_true",
                   help="Allow Orrery agent/coding content markers (<tool_call>, <tool_response>, <think>, <|file_sep|>, FIM) in DPO pairs while still banning turn-forging/reserved tokens.")
    p.add_argument("--tune", choices=("full", "shared-expert", "shared-expert-outputs", "sparse-expert-outputs", "cplm-head"), default="full",
                   help="Parameter scope to optimize. 'shared-expert-outputs' / 'shared-expert' (SEAL) or 'cplm-head' freeze routed specialist experts and keep frozen weights in native checkpoint dtype (BF16) while optimizing trainable weights in FP32 to fit 3B+ MoE in 16 GB VRAM without BF16 RTN update erasure.")
    p.add_argument("--use-cplm-uncertainty-gate", action="store_true",
                   help="Attach or upgrade policy CPLM pointer head with Wave-7 10-feature stop-grad uncertainty + match-margin mixture gate.")
    p.add_argument("--use-cplm-support-tilt", action="store_true",
                   help="Attach or upgrade policy CPLM pointer head with 12-feature zero-init active-support log-odds partition tilt (+13 params).")
    p.add_argument("--loss-type", choices=("dpo", "simpo"), default="dpo",
                   help="Preference objective: 'dpo' (frozen SFT reference) or 'simpo' (reference-free length-normalized average logprob margin, arXiv:2405.14734).")
    p.add_argument("--simpo-gamma", type=float, default=0.5,
                   help="Target reward margin gamma >= 0 for --loss-type simpo (default 0.5).")
    p.add_argument("--sft-nll-coef", type=float, default=0.0,
                   help="Optional SFT retention anchor weight >= 0 adding sft_nll_coef * (-chosen_logprob / chosen_len).mean() to DPO/SimPO.")
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--attn-backend", choices=("auto", "cudnn", "efficient", "math"), default="cudnn")
    p.add_argument("--compile", action="store_true",
                   help="Compile transformer blocks and routed MoE experts with dynamic shapes on CUDA.")
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--fused-projections", action="store_true",
                   help="Pack GQA q/k/v into qkv_proj and SwiGLU gate/up into gate_up_proj during reference scoring and training, unfusing cleanly on export.")
    p.add_argument("--dpo-batch-planner", choices=DPO_PLANNER_MODES, default="legacy",
                   help="Update-preserving DPO pair-fusion batch planner: 'legacy' (default) or exact monotone-queue DP ('exact_passes', 'exact_padding', 'exact_attention').")
    p.add_argument("--dpo-batch-token-cap", type=int, default=16384,
                   help="Per-call fused token cap (2 * pairs * aligned_width) for --dpo-batch-planner (default 16384).")
    p.add_argument("--use-aux-loss-free-router", action="store_true",
                   help="Enable DeepSeek-V3 / GLM-4.5 aux-loss-free router bias balancing (`exp_probs_b`)")
    p.add_argument("--router-bias-update-speed", type=float, default=None,
                   help="Step size for aux-loss-free router bias updates (implies --use-aux-loss-free-router)")
    p.add_argument("--router-bias-mode", choices=("sign", "pi"), default=None,
                   help="Feedback controller for aux-loss-free MoE router bias updates ('sign' or 'pi'; implies --use-aux-loss-free-router)")
    p.add_argument("--router-aux-loss-coef", type=float, default=None,
                   help="Override router_aux_loss_coef on the loaded MoE model (e.g. 0.0 with --use-aux-loss-free-router)")
    p.add_argument("--policy-dtype", choices=("float32", "bfloat16", "auto"), default="float32",
                   help="Dtype used to load full-tune policy weights (and the DPO reference). "
                        "Default float32 keeps existing fp32 master-weight AdamW training. "
                        "bfloat16, and auto when the checkpoint is bf16, keeps weights in bf16. "
                        "Pair with --bf16-update stochastic so 5e-7-scale AdamW steps survive bf16 rounding.")
    p.add_argument("--bf16-update", choices=("plain", "stochastic"), default="plain",
                   help="Write-back mode for bf16 policy weights. Unused for fp32. "
                        "plain (default) keeps AdamW moments in fp32 and writes bf16 weights with round-to-nearest, "
                        "so updates near 5e-7 are mostly lost (bf16 has ~3 decimal digits). "
                        "stochastic uses unbiased stochastic rounding via the repo SR-BF16 store, so those small "
                        "steps move the weights in expectation; each write is noisier and resume must keep this flag.")
    p.add_argument("--resume", type=Path)
    p.add_argument("--stop-after-step", type=int)
    return p


def policy_load_dtype_kwargs(policy_dtype: str, *, sparse_tuning: bool, device: torch.device) -> dict[str, Any]:
    """Resolve from_pretrained dtype kwargs. Default float32 preserves sparse-CUDA native loads."""
    if policy_dtype == "float32":
        return {"dtype": "auto"} if (sparse_tuning and device.type == "cuda") else {"dtype": torch.float32}
    if policy_dtype == "bfloat16":
        return {"dtype": torch.bfloat16}
    if policy_dtype == "auto":
        return {"dtype": "auto"}
    raise ValueError(f"Unsupported --policy-dtype {policy_dtype!r}")


def trainable_uses_bf16(params) -> bool:
    return any(param.dtype == torch.bfloat16 for param in params)


@torch.no_grad()
def bf16_adamw_step_(optimizer: torch.optim.AdamW, *, stochastic: bool, generator: torch.Generator | None = None) -> None:
    """AdamW step for bf16 weights: fp32 moments and update math, then plain RTN or stochastic write-back."""
    from orrery.muon import store_state_

    for group in optimizer.param_groups:
        lr = float(group["lr"])
        beta1, beta2 = group["betas"]
        eps = float(group["eps"])
        weight_decay = float(group["weight_decay"])
        for param in group["params"]:
            if param.grad is None:
                continue
            if param.dtype not in (torch.bfloat16, torch.float32):
                raise ValueError(f"bf16_adamw_step_ does not support parameter dtype {param.dtype}")
            grad = param.grad.detach()
            if grad.is_sparse:
                raise ValueError("bf16 AdamW updates do not support sparse gradients")
            state = optimizer.state[param]
            if not state:
                state["step"] = torch.tensor(0.0, dtype=torch.float32)
                state["exp_avg"] = torch.zeros_like(param, dtype=torch.float32, memory_format=torch.preserve_format)
                state["exp_avg_sq"] = torch.zeros_like(param, dtype=torch.float32, memory_format=torch.preserve_format)
            if state["exp_avg"].dtype != torch.float32:
                state["exp_avg"] = state["exp_avg"].float()
            if state["exp_avg_sq"].dtype != torch.float32:
                state["exp_avg_sq"] = state["exp_avg_sq"].float()
            state["step"] = state["step"] + 1
            step = float(state["step"])
            exp_avg = state["exp_avg"]
            exp_avg_sq = state["exp_avg_sq"]
            grad32 = grad.float()
            updated = param.detach().float()
            if weight_decay != 0.0:
                updated.mul_(1.0 - lr * weight_decay)
            exp_avg.mul_(beta1).add_(grad32, alpha=1.0 - beta1)
            exp_avg_sq.mul_(beta2).addcmul_(grad32, grad32, value=1.0 - beta2)
            bias_correction1 = 1.0 - beta1 ** step
            bias_correction2 = 1.0 - beta2 ** step
            denom = exp_avg_sq.sqrt().div_(math.sqrt(bias_correction2)).add_(eps)
            updated.addcdiv_(exp_avg, denom, value=-(lr / bias_correction1))
            if param.dtype == torch.float32:
                param.data.copy_(updated)
            elif stochastic:
                dest = param.data if param.data.is_contiguous() else param.data.contiguous()
                store_state_(dest, updated, generator)
                if dest is not param.data:
                    param.data.copy_(dest)
            else:
                param.data.copy_(updated.to(dtype=torch.bfloat16))


def restore_bf16_adamw_fp32_state_(optimizer: torch.optim.AdamW, saved_optimizer: dict[str, Any]) -> None:
    """AdamW.load_state_dict casts moments to the bf16 parameter dtype; put the saved fp32 moments back."""
    saved_state = saved_optimizer["state"]
    for group, saved_group in zip(optimizer.param_groups, saved_optimizer["param_groups"], strict=True):
        for param, param_id in zip(group["params"], saved_group["params"], strict=True):
            src = saved_state.get(param_id)
            if not src:
                continue
            dst = optimizer.state[param]
            for key in ("exp_avg", "exp_avg_sq"):
                if key in src:
                    dst[key] = src[key].detach().to(device=param.device, dtype=torch.float32).clone()
            if "step" in src:
                step = src["step"]
                dst["step"] = step.detach().clone() if torch.is_tensor(step) else step


def main(argv=None):
    args = build_parser().parse_args(argv)
    for key in ("steps", "batch_size", "grad_accum", "max_length", "max_records", "max_pairs_per_prompt", "max_validation_examples", "head_chunk_size", "eval_every", "save_every", "log_every"):
        if getattr(args, key) < 1:
            raise ValueError(f"--{key.replace('_', '-')} must be positive")
    if args.max_length % 8 or args.warmup < 0 or not math.isfinite(args.lr) or args.lr <= 0 or not math.isfinite(args.beta) or args.beta <= 0:
        raise ValueError("Invalid maximum length, warmup, learning rate or beta")
    if not math.isfinite(args.simpo_gamma) or args.simpo_gamma < 0.0:
        raise ValueError("--simpo-gamma must be finite and non-negative")
    if not math.isfinite(args.sft_nll_coef) or args.sft_nll_coef < 0.0:
        raise ValueError("--sft-nll-coef must be finite and non-negative")
    if args.dpo_batch_token_cap < 8:
        raise ValueError("--dpo-batch-token-cap must be >= 8")
    if args.router_bias_update_speed is not None and (
        not math.isfinite(args.router_bias_update_speed) or args.router_bias_update_speed < 0.0
    ):
        raise ValueError("--router-bias-update-speed must be finite and non-negative")
    if args.router_aux_loss_coef is not None and (
        not math.isfinite(args.router_aux_loss_coef) or args.router_aux_loss_coef < 0.0
    ):
        raise ValueError("--router-aux-loss-coef must be finite and non-negative")
    if args.loss_type == "simpo" and args.reference is not None:
        raise ValueError("--reference cannot be used with --loss-type simpo (SimPO is reference-free)")
    if args.stop_after_step is not None and not 0 < args.stop_after_step <= args.steps:
        raise ValueError("--stop-after-step must be inside the planned run")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    if args.compile and device.type != "cuda":
        raise ValueError("--compile requires CUDA")
    if args.out.exists() and any(args.out.iterdir()) and args.resume is None:
        raise ValueError("--out contains files; resume or select an empty directory")
    args.out.mkdir(parents=True, exist_ok=True)
    is_simpo = args.loss_type == "simpo"
    tokenizer = configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(args.model, local_files_only=True))
    tokenizer_state = tokenizer.backend_tokenizer.to_str()
    reference_path = None if is_simpo else (args.reference or args.model)
    if not is_simpo:
        reference_tokenizer = configure_chat_tokenizer(
            PreTrainedTokenizerFast.from_pretrained(reference_path, local_files_only=True)
        )
        if reference_tokenizer.backend_tokenizer.to_str() != tokenizer_state:
            raise ValueError("Policy and reference tokenizers must have identical vocabularies and tokenization rules")
    train, train_keys, train_sha, train_counts = read_preferences(
        args.train, tokenizer, args.max_length, args.max_records, args.max_pairs_per_prompt,
        allow_agent_markers=args.allow_agent_markers,
    )
    validation, val_keys, val_sha, val_counts = read_preferences(
        args.validation, tokenizer, args.max_length, min(args.max_records, args.max_validation_examples), args.max_pairs_per_prompt,
        allow_agent_markers=args.allow_agent_markers,
    )
    check_prompt_disjoint(train_keys, val_keys)
    config = {
        key: value
        for key, value in vars(args).items()
        if key not in (
            "model", "reference", "train", "validation", "out", "resume", "stop_after_step",
            "max_pairs_per_prompt", "allow_agent_markers", "lr_schedule", "tune",
            "loss_type", "simpo_gamma", "sft_nll_coef", "compile",
            "fused_projections", "use_aux_loss_free_router", "router_bias_update_speed",
            "router_bias_mode", "router_aux_loss_coef", "use_cplm_uncertainty_gate", "use_cplm_support_tilt",
            "dpo_batch_planner", "dpo_batch_token_cap", "policy_dtype", "bf16_update",
        )
    }
    if args.dpo_batch_planner != "legacy":  # absent at the default so older checkpoints still resume
        config["dpo_batch_planner"] = args.dpo_batch_planner
        config["dpo_batch_token_cap"] = args.dpo_batch_token_cap
    if args.use_cplm_uncertainty_gate:
        config["use_cplm_uncertainty_gate"] = True
    if getattr(args, "use_cplm_support_tilt", False):
        config["use_cplm_support_tilt"] = True
    if args.compile:
        config["compile"] = True
    if args.max_pairs_per_prompt != 1:  # absent at the default so older checkpoints still resume
        config["max_pairs_per_prompt"] = args.max_pairs_per_prompt
    if args.allow_agent_markers:  # absent at the default so older checkpoints still resume
        config["allow_agent_markers"] = True
    if args.lr_schedule != "constant":  # absent at the default so older checkpoints still resume
        config["lr_schedule"] = args.lr_schedule
    if args.tune != "full":  # absent at the default so older checkpoints still resume
        config["tune"] = args.tune
    if args.policy_dtype != "float32":  # absent at the default so older checkpoints still resume
        config["policy_dtype"] = args.policy_dtype
    if args.bf16_update != "plain":  # absent at the default so older checkpoints still resume
        config["bf16_update"] = args.bf16_update
    if args.loss_type != "dpo":  # absent at the default so older checkpoints still resume
        config["loss_type"] = args.loss_type
    if is_simpo or args.simpo_gamma != 0.5:
        config["simpo_gamma"] = args.simpo_gamma
    if args.sft_nll_coef != 0.0:
        config["sft_nll_coef"] = args.sft_nll_coef
    if args.fused_projections:
        config["fused_projections"] = True
    wants_alf = bool(
        args.use_aux_loss_free_router
        or args.router_bias_update_speed is not None
        or args.router_bias_mode is not None
    )
    if wants_alf:
        config["use_aux_loss_free_router"] = True
    if args.router_bias_update_speed is not None:
        config["router_bias_update_speed"] = args.router_bias_update_speed
    if args.router_bias_mode is not None:
        config["router_bias_mode"] = args.router_bias_mode
    if args.router_aux_loss_coef is not None:
        config["router_aux_loss_coef"] = args.router_aux_loss_coef
    sparse_tuning = args.tune != "full"
    policy_cfg = OrreryConfig.from_pretrained(args.model, local_files_only=True)
    if policy_cfg.use_engram or policy_cfg.max_position_embeddings < args.max_length:
        raise ValueError("Preference training requires a non-Engram policy with sufficient context")
    if policy_cfg.vocab_size != len(tokenizer):
        raise ValueError("Policy vocabulary and tokenizer differ")
    if (wants_alf or args.router_aux_loss_coef is not None) and policy_cfg.num_experts <= 1:
        raise ValueError("Aux-loss-free router options require a model with routed experts")
    if sparse_tuning:
        if args.tune != "cplm-head" and policy_cfg.num_experts <= 1:
            raise ValueError(f"--tune {args.tune} requires a model with routed experts")
        if args.tune == "cplm-head" and not (
            getattr(policy_cfg, "use_cplm_head", False)
            or getattr(args, "use_cplm_uncertainty_gate", False)
            or getattr(args, "use_cplm_support_tilt", False)
        ):
            raise ValueError("--tune cplm-head requires a checkpoint with use_cplm_head=True (or --use-cplm-uncertainty-gate / --use-cplm-support-tilt)")
        if args.tune == "sparse-expert-outputs":
            use_alf_cfg = bool(getattr(policy_cfg, "use_aux_loss_free_router", False)) or wants_alf
            coef_cfg = (
                float(args.router_aux_loss_coef)
                if args.router_aux_loss_coef is not None
                else float(getattr(policy_cfg, "router_aux_loss_coef", 0.0))
            )
            if not use_alf_cfg and (not math.isfinite(coef_cfg) or coef_cfg <= 0.0):
                raise ValueError(
                    "Sparse router tuning requires a positive finite router auxiliary loss coefficient "
                    "(or use_aux_loss_free_router=True)"
                )
            if use_alf_cfg and (not math.isfinite(coef_cfg) or coef_cfg < 0.0):
                raise ValueError("router_aux_loss_coef must be finite and non-negative")
    use_mmap = _default_mmap()

    def _apply_router_opts(m: OrreryForCausalLM) -> None:
        if wants_alf:
            m.enable_aux_loss_free_router(
                speed=args.router_bias_update_speed,
                router_aux_loss_coef=args.router_aux_loss_coef,
                mode=args.router_bias_mode,
            )
        elif args.router_aux_loss_coef is not None:
            coef = float(args.router_aux_loss_coef)
            m.config.router_aux_loss_coef = coef
            for mod in m.modules():
                if hasattr(mod, "router_aux_loss_coef"):
                    mod.router_aux_loss_coef = coef
    load_dtype_kwargs = policy_load_dtype_kwargs(
        args.policy_dtype, sparse_tuning=sparse_tuning, device=device
    )
    source_sha = checkpoint_fingerprint(args.model)
    if is_simpo:
        reference_sha = None
    else:
        reference_sha = source_sha if reference_path.resolve() == args.model.resolve() else checkpoint_fingerprint(reference_path)
    config.update(model_sha256=source_sha, reference_sha256=reference_sha,
                  train_sha256=train_sha, validation_sha256=val_sha, chat_template=tokenizer.chat_template,
                  tokenizer_sha256=hashlib.sha256(tokenizer_state.encode("utf8")).hexdigest())
    if is_simpo:
        for rows in (train, validation):
            for row in rows:
                row["reference"] = (0.0, 0.0)
    else:
        _, scheduled_train_indices = materialize_preference_schedule(
            len(train),
            seed=args.seed,
            steps=args.steps,
            grad_accum=args.grad_accum,
            batch_size=args.batch_size,
        )
        score_path = args.out / "reference_scores.pt"
        if args.resume:
            cached = load_state_file(score_path, mmap=use_mmap)
            if cached["config"] != config or len(cached["train"]) != len(train) or len(cached["validation"]) != len(validation):
                raise ValueError("Reference scores do not match the source checkpoints, data or run configuration")
            train_scores, val_scores = cached["train"], cached["validation"]
            for req_idx in scheduled_train_indices:
                pair_val = train_scores[req_idx]
                if (
                    pair_val is None
                    or len(pair_val) != 2
                    or not all(math.isfinite(float(v)) for v in pair_val)
                ):
                    raise ValueError(f"Cached reference scores missing scheduled training pair index {req_idx}")
        else:
            reference = OrreryForCausalLM.from_pretrained(reference_path, local_files_only=True, **load_dtype_kwargs).to(device).eval()
            if reference.config.use_engram or reference.config.max_position_embeddings < args.max_length:
                raise ValueError("Preference training requires a non-Engram reference with sufficient context")
            if args.fused_projections:
                reference.fuse_projections()
            reference.requires_grad_(False)
            set_attention_backend(reference, args.attn_backend)
            if args.compile:
                compile_posttrain_blocks(reference)
            ref_token_budget = (
                int(args.dpo_batch_token_cap)
                if args.dpo_batch_planner != "legacy"
                else max(int(args.max_length), int(args.batch_size) * int(args.max_length))
            )
            ref_seq_cap = max(int(args.batch_size) * 2, 16)
            def precompute(rows):
                c_all, r_all = _score_pairs_no_grad_sorted(
                    reference,
                    tokenizer,
                    rows,
                    device,
                    args.head_chunk_size,
                    max_batch_tokens=ref_token_budget,
                    max_batch_seqs=ref_seq_cap,
                    planner_mode=args.dpo_batch_planner,
                )
                values = torch.stack([c_all, r_all], dim=1).cpu().tolist()
                if not all(math.isfinite(value) for pair in values for value in pair):
                    raise ValueError("Frozen reference scores are nonfinite")
                return values
            scheduled_rows = [train[idx] for idx in scheduled_train_indices]
            scheduled_scores = precompute(scheduled_rows)
            train_scores = [None] * len(train)
            for idx, sc_pair in zip(scheduled_train_indices, scheduled_scores, strict=True):
                train_scores[idx] = sc_pair
            val_scores = precompute(validation)
            _atomic_torch_save(
                {
                    "config": config,
                    "train": train_scores,
                    "scheduled_train_indices": scheduled_train_indices,
                    "validation": val_scores,
                },
                score_path,
            )
            del reference
            if device.type == "cuda":
                torch.cuda.empty_cache()
        for idx in scheduled_train_indices:
            train[idx]["reference"] = train_scores[idx]
        for row, values in zip(validation, val_scores, strict=True):
            row["reference"] = values
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    policy = OrreryForCausalLM.from_pretrained(args.model, local_files_only=True, **load_dtype_kwargs).to(device)
    if getattr(args, "use_cplm_uncertainty_gate", False) or getattr(args, "use_cplm_support_tilt", False):
        policy.enable_cplm_head(
            use_induction=True,
            use_uncertainty_gate=True,
            use_support_tilt=True if getattr(args, "use_cplm_support_tilt", False) else None,
        )
    if policy.config.use_engram or policy.config.max_position_embeddings < args.max_length:
        raise ValueError("Preference training requires a non-Engram policy with sufficient context")
    if policy.config.vocab_size != len(tokenizer):
        raise ValueError("Policy vocabulary and tokenizer differ")
    _apply_router_opts(policy)
    if args.fused_projections:
        policy.fuse_projections()
    policy.tie_weights()
    policy.reset_aux_loss_free_router_accumulators()
    tuning_counts = None
    promoted_dtypes: dict[str, torch.dtype] = {}
    if args.tune == "shared-expert":
        tuning_counts = configure_shared_expert(policy, outputs_only=False)
    elif args.tune == "shared-expert-outputs":
        tuning_counts = configure_shared_expert(policy, outputs_only=True)
    elif args.tune == "sparse-expert-outputs":
        tuning_counts = configure_sparse_expert_outputs(policy)
    elif args.tune == "cplm-head":
        tuning_counts = configure_cplm_head(policy)
    if sparse_tuning and device.type == "cuda":
        promoted_dtypes = promote_trainable_to_fp32(policy)
    set_attention_backend(policy, args.attn_backend)
    if args.grad_checkpoint:
        policy.gradient_checkpointing_enable()
    trainable = [param for param in policy.parameters() if param.requires_grad]
    use_bf16_update = trainable_uses_bf16(trainable)
    if args.bf16_update == "stochastic" and not use_bf16_update:
        raise ValueError("--bf16-update stochastic requires bfloat16 policy weights")
    optimizer = torch.optim.AdamW(
        trainable,
        lr=args.lr,
        weight_decay=0.0,
        fused=device.type == "cuda" and not use_bf16_update,
        foreach=False,
    )
    sr_generator = None
    if use_bf16_update and args.bf16_update == "stochastic":
        sr_generator = torch.Generator(device=device)
        sr_generator.manual_seed(int(args.seed))
    step, epoch, cursor, best_step, best_loss = 0, 0, 0, 0, math.inf
    state_path, best_path = args.out / "state.pt", args.out / "best_weights.pt"
    best_reference = None
    best_pi_integrals: dict[str, torch.Tensor] | None = None
    legacy_weights = resume_weights = resume_pi_integrals = None
    if args.resume:
        saved = load_state_file(args.resume, mmap=use_mmap)
        if saved["config"] != config:
            raise ValueError("Preference resume configuration or input fingerprints changed")
        if sparse_tuning:
            if saved.get("model_state_kind") != args.tune:
                raise ValueError("Sparse preference tuning requires a checkpoint from the same --tune mode")
            load_sparse_parameter_state(policy, saved["model"])
        else:
            policy.load_state_dict(saved["model"], strict=True)
            load_router_pi_integrals(policy, saved.get("router_pi_integrals"))
        optimizer.load_state_dict(saved["optimizer"])
        if use_bf16_update:
            restore_bf16_adamw_fp32_state_(optimizer, saved["optimizer"])
        if sr_generator is not None and saved.get("bf16_sr_generator") is not None:
            sr_generator.set_state(saved["bf16_sr_generator"])
        step, epoch, cursor = saved["step"], saved["epoch"], saved["cursor"]
        best_step, best_loss = saved["best_step"], saved["best_loss"]
        best_reference = saved.get("best_reference")
        best_pi_integrals = saved.get("best_router_pi_integrals")
        if best_reference is not None:
            best_path = best_blob_path(args.out, best_reference)
        else:
            if not best_path.is_file():
                raise ValueError("Legacy resume needs best_weights.pt in --out")
            legacy_weights = load_state_file(best_path, mmap=use_mmap)
            resume_weights = saved["model"]
            resume_pi_integrals = saved.get("router_pi_integrals")
        restore_rng_state(saved["rng"])
        del saved
    def log(record):
        with (args.out / "metrics.jsonl").open("a", encoding="utf8") as handle:
            handle.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
    eval_token_budget = (
        int(args.dpo_batch_token_cap)
        if args.dpo_batch_planner != "legacy"
        else max(int(args.max_length), int(args.batch_size) * int(args.max_length))
    )
    train_pair_pack_tokens = (
        int(args.dpo_batch_token_cap)
        if args.dpo_batch_planner != "legacy"
        else int(args.batch_size) * int(args.max_length)
    )
    def validate():
        nonlocal best_loss, best_step, best_reference, best_path, best_pi_integrals
        result = evaluate_preferences(
            policy,
            tokenizer,
            validation,
            device,
            args.batch_size,
            args.beta,
            args.head_chunk_size,
            loss_type=args.loss_type,
            simpo_gamma=args.simpo_gamma,
            sft_nll_coef=args.sft_nll_coef,
            max_batch_tokens=eval_token_budget,
            planner_mode=args.dpo_batch_planner,
        )
        if result["loss"] < best_loss:
            finite = sparse_parameters_finite(policy) if sparse_tuning else not find_non_finite_tensors(policy)
            if not finite:
                raise ValueError("Refusing to save nonfinite preference weights")
            best_loss, best_step = result["loss"], step
            blob = sparse_parameter_state(policy) if sparse_tuning else extract_clean_model_state_dict(policy)
            if not sparse_tuning:
                best_pi_integrals = extract_router_pi_integrals(policy) or None
            best_reference = write_best_blob(blob, args.out, step)
            best_path = best_blob_path(args.out, best_reference)
        planner_stats: dict[str, Any] = {"planner_mode": str(args.dpo_batch_planner)}
        if str(args.dpo_batch_planner).strip().lower() != "legacy":
            from orrery.dpo_batch_planner import summarize_plan

            _val_lens = [(len(r["chosen"]["input_ids"]), len(r["rejected"]["input_ids"])) for r in validation]
            _val_max_len = max(math.ceil(max(c, r) / 8) * 8 for c, r in _val_lens)
            _val_seq_cap = max(int(args.batch_size) * 2, 16)
            _val_plan = plan_pairs_for_mode(
                _val_lens,
                args.dpo_batch_planner,
                max(8, int(eval_token_budget)),
                max_pairs=max(1, _val_seq_cap // 2),
                max_length=_val_max_len,
                pad_multiple=8,
                allow_split_fallback=True,
            )
            _val_sum = summarize_plan(_val_lens, _val_plan, max(8, int(eval_token_budget)), pad_multiple=8)
            planner_stats.update(
                passes=_val_sum["model_forward_backward_traversals"],
                padded_tokens=_val_sum["padded_token_slots"],
                split_pairs=_val_sum["separate_side_fallbacks"],
            )
        log(dict(event="validation", step=step, **result, **planner_stats))
        return result
    def save():
        finite = sparse_parameters_finite(policy) if sparse_tuning else not find_non_finite_tensors(policy)
        if not finite:
            raise ValueError("Refusing to checkpoint nonfinite policy weights")
        weights = sparse_parameter_state(policy) if sparse_tuning else extract_clean_model_state_dict(policy)
        payload = {"config": config, "model": weights,
                       "optimizer": optimizer.state_dict(), "step": step, "epoch": epoch, "cursor": cursor,
                       "best_step": best_step, "best_loss": best_loss, "best_reference": best_reference,
                       "rng": capture_rng_state()}
        if sr_generator is not None:
            payload["bf16_sr_generator"] = sr_generator.get_state()
        if sparse_tuning:
            payload["model_state_kind"] = args.tune
        else:
            pi_integrals = extract_router_pi_integrals(policy)
            if pi_integrals:
                payload["router_pi_integrals"] = pi_integrals
            if best_pi_integrals:
                payload["best_router_pi_integrals"] = best_pi_integrals
        _atomic_torch_save(payload, state_path)
    if legacy_weights is not None:
        rng = capture_rng_state()
        try:
            if sparse_tuning:
                load_sparse_parameter_state(policy, legacy_weights)
            else:
                policy.load_state_dict(legacy_weights, strict=True)
            checked = evaluate_preferences(
                policy,
                tokenizer,
                validation,
                device,
                args.batch_size,
                args.beta,
                args.head_chunk_size,
                loss_type=args.loss_type,
                simpo_gamma=args.simpo_gamma,
                sft_nll_coef=args.sft_nll_coef,
                max_batch_tokens=eval_token_budget,
                planner_mode=args.dpo_batch_planner,
            )
            if not math.isclose(checked["loss"], best_loss, rel_tol=1e-5, abs_tol=1e-4):
                raise ValueError("Legacy preference weights do not reproduce the checkpoint's best loss")
            best_reference = write_best_blob(legacy_weights, args.out, best_step)
            best_path = best_blob_path(args.out, best_reference)
        finally:
            if sparse_tuning:
                load_sparse_parameter_state(policy, resume_weights)
            else:
                policy.load_state_dict(resume_weights, strict=True)
                load_router_pi_integrals(policy, resume_pi_integrals)
            restore_rng_state(rng)
        del legacy_weights, resume_weights, resume_pi_integrals
        save()
    if args.compile:
        compile_posttrain_blocks(policy)
    initial = validate() if step == 0 else None
    policy.train()
    order = list(range(len(train)))
    random.Random(args.seed + epoch).shuffle(order)
    def next_rows():
        nonlocal cursor, epoch, order
        if cursor >= len(train):
            cursor, epoch = 0, epoch + 1
            order = list(range(len(train)))
            random.Random(args.seed + epoch).shuffle(order)
        selected = [train[i] for i in order[cursor:cursor + args.batch_size]]
        cursor += len(selected)
        return selected
    use_router_aux_loss = (
        policy.model.router_requires_grad()
        and float(getattr(policy.config, "router_aux_loss_coef", 0.0)) > 0.0
    )
    need_lengths = is_simpo or (args.sft_nll_coef > 0.0)
    policy.reset_aux_loss_free_router_accumulators()
    while step < args.steps:
        groups = [next_rows() for _ in range(args.grad_accum)]
        count = sum(map(len, groups))
        optimizer.zero_grad(set_to_none=True)
        lr_now = scheduled_lr(step, args.steps, args.lr, args.warmup, args.lr_schedule)
        for group in optimizer.param_groups:
            group["lr"] = lr_now
        total_loss = torch.zeros((), device=device)
        total_pref = torch.zeros((), device=device)
        total_sft = torch.zeros((), device=device)
        total_aux = torch.zeros((), device=device)
        total_margin = torch.zeros((), device=device)
        planned_groups = plan_update_pair_groups(
            groups,
            args.dpo_batch_planner,
            train_pair_pack_tokens,
            max_pairs=max(1, args.batch_size * args.grad_accum, 16),
            max_length=int(math.ceil(args.max_length / 8) * 8),
            pad_multiple=8,
        )
        for selected, split_sides in planned_groups:
            eff_pack_cap = 0 if (split_sides or use_router_aux_loss) else train_pair_pack_tokens
            if use_router_aux_loss and need_lengths:
                chosen, rejected, chosen_len, rejected_len, aux_loss = score_pairs(
                    policy,
                    tokenizer,
                    selected,
                    device,
                    args.head_chunk_size,
                    return_aux_loss=True,
                    return_lengths=True,
                )
            elif use_router_aux_loss:
                chosen, rejected, aux_loss = score_pairs(
                    policy, tokenizer, selected, device, args.head_chunk_size, return_aux_loss=True
                )
                chosen_len = rejected_len = None
            elif need_lengths:
                chosen, rejected, chosen_len, rejected_len = score_pairs(
                    policy,
                    tokenizer,
                    selected,
                    device,
                    args.head_chunk_size,
                    return_lengths=True,
                    pair_pack_max_tokens=eff_pack_cap,
                )
                aux_loss = None
            else:
                chosen, rejected = score_pairs(
                    policy,
                    tokenizer,
                    selected,
                    device,
                    args.head_chunk_size,
                    pair_pack_max_tokens=eff_pack_cap,
                )
                chosen_len = rejected_len = None
                aux_loss = None
            if is_simpo:
                losses, margin = preference_loss(
                    chosen,
                    rejected,
                    beta=args.beta,
                    loss_type="simpo",
                    chosen_lengths=chosen_len,
                    rejected_lengths=rejected_len,
                    simpo_gamma=args.simpo_gamma,
                )
            else:
                refs = torch.tensor([row["reference"] for row in selected], device=device)
                losses, margin = preference_loss(chosen, rejected, refs[:, 0], refs[:, 1], args.beta)
            pref_loss = losses.sum() / count
            if args.sft_nll_coef > 0.0:
                sft_loss = args.sft_nll_coef * ((-chosen / chosen_len).sum() / count)
                obj_loss = pref_loss + sft_loss
                total_sft += sft_loss.detach()
            else:
                obj_loss = pref_loss
            if aux_loss is not None:
                aux_weighted = aux_loss.float() * (len(selected) / count)
                loss = obj_loss + aux_weighted
                total_aux += aux_weighted.detach()
            else:
                loss = obj_loss
            loss.backward()
            total_loss += obj_loss.detach()
            total_pref += pref_loss.detach()
            total_margin += margin.detach().sum() / count
        norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        loss_value, pref_value, sft_value, aux_value, margin_value, norm_value = torch.stack(
            [total_loss, total_pref, total_sft, total_aux, total_margin, norm.float()]
        ).cpu().tolist()
        if not all(math.isfinite(value) for value in (loss_value, pref_value, sft_value, aux_value, margin_value, norm_value)):
            policy.reset_aux_loss_free_router_accumulators()
            raise ValueError(f"Nonfinite preference loss or gradient at step {step + 1}; weights were not updated")
        if use_bf16_update:
            bf16_adamw_step_(optimizer, stochastic=args.bf16_update == "stochastic", generator=sr_generator)
        else:
            optimizer.step()
        if getattr(policy.config, "use_aux_loss_free_router", False):
            if policy.model.router_requires_grad():
                policy.update_aux_loss_free_router_biases()
            else:
                policy.reset_aux_loss_free_router_accumulators()
        step += 1
        stop = args.stop_after_step is not None and step >= args.stop_after_step
        if step % args.log_every == 0 or step == args.steps or stop:
            log(
                {
                    "event": "train",
                    "step": step,
                    "loss": loss_value,
                    "preference_loss": pref_value,
                    "sft_nll_loss": sft_value,
                    "reward_margin": margin_value,
                    "pairs": count,
                    "loss_type": args.loss_type,
                    "simpo_gamma": args.simpo_gamma,
                    "sft_nll_coef": args.sft_nll_coef,
                }
            )
        if step % args.eval_every == 0 or step == args.steps or stop:
            validate()
        if step % args.save_every == 0 or step % args.eval_every == 0 or step == args.steps or stop:
            save()
        if stop and step < args.steps:
            return {
                "step": step,
                "stopped": True,
                "state": str(state_path),
                "best_preference_loss": best_loss,
                "loss_type": args.loss_type,
                "simpo_gamma": args.simpo_gamma,
                "sft_nll_coef": args.sft_nll_coef,
            }
    metadata = {
        "method": "SimPO" if is_simpo else "DPO",
        "loss_type": args.loss_type,
        "simpo_gamma": args.simpo_gamma,
        "sft_nll_coef": args.sft_nll_coef,
        "step": step,
        "best_step": best_step,
        "best_preference_loss": best_loss,
        "initial": initial,
        "config": config,
        "train_counts": train_counts,
        "validation_counts": val_counts,
        "evaluation": "Preference metrics require separate downstream coding evaluation",
    }
    policy = unwrap_compiled_model(policy)
    if sparse_tuning:
        metadata.update(tune=args.tune, trainable_parameters=tuning_counts)
    if promoted_dtypes:
        restore_param_dtypes(policy, promoted_dtypes)
    if args.fused_projections:
        policy.unfuse_projections()
    export_model(policy, tokenizer, args.out / "last", metadata, lexical_receipt_sources=(args.out, args.model))
    if args.fused_projections:
        policy.fuse_projections()
    if sparse_tuning:
        if promoted_dtypes:
            promote_trainable_to_fp32(policy)
        load_sparse_parameter_state(policy, load_state_file(best_path, mmap=use_mmap))
        if promoted_dtypes:
            restore_param_dtypes(policy, promoted_dtypes)
    else:
        policy.load_state_dict(load_state_file(best_path, mmap=use_mmap), strict=True)
        load_router_pi_integrals(policy, best_pi_integrals)
    if args.fused_projections:
        policy.unfuse_projections()
    export_model(policy, tokenizer, args.out / "best", metadata, lexical_receipt_sources=(args.out, args.model))
    log({"event": "complete", "step": step, "best_step": best_step, "export": str(args.out / "best")})
    return metadata


if __name__ == "__main__":
    main()
