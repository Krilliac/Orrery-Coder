"""Optional DPO on local coding preferences, scored against a fixed frozen SFT reference."""
from __future__ import annotations

import argparse
from array import array
import hashlib
import json
import math
from pathlib import Path
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import PreTrainedTokenizerFast

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from orrery.checkpointing import capture_rng_state, extract_clean_model_state_dict, find_non_finite_tensors, load_state_file, restore_rng_state
from orrery.configuration_orrery import OrreryConfig
from orrery.modeling_orrery import OrreryForCausalLM, set_attention_backend
from orrery.posttrain_code import _atomic_torch_save, _forbidden_markers, _autocast, _prompt_key, best_blob_path, collate_examples, configure_chat_tokenizer, encode_pair, export_model, write_best_blob
from orrery.sparse_adapters import (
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
    counts = dict(read=0, duplicate=0, too_long=0, beyond_limit=0)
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
            seen_pairs.add(pair)
            per_prompt[key] = per_prompt.get(key, 0) + 1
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
            compact = [
                dict(input_ids=array("I", row["input_ids"]), target_tokens=row["target_tokens"],
                     answer_start=len(row["input_ids"]) - row["target_tokens"])
                for row in answers
            ]
            rows.append(dict(chosen=compact[0], rejected=compact[1]))
    if not rows:
        raise ValueError(f"No complete usable preference pairs in {path}")
    counts["used"] = len(rows)
    return rows, keys, digest.hexdigest(), counts


def _head_logprob(hidden, weight, targets, softcap):
    logits = F.linear(hidden, weight)
    if softcap > 0:
        logits = softcap * torch.tanh(logits / softcap)
    return -F.cross_entropy(logits.float(), targets, reduction="sum")


def sequence_logprobs(model, batch, chunk_size=128, *, return_aux_loss: bool = False):
    """Sum shifted assistant-token log probabilities without prompt or padding targets."""
    outputs = model.model(
        input_ids=batch["input_ids"], attention_mask=batch.get("attention_mask"),
        use_cache=False, return_dict=True,
    )
    hidden = outputs.last_hidden_state
    targets = batch["labels"][:, 1:]
    hidden = hidden[:, :-1]
    softcap = float(getattr(model.config, "logit_softcap", 0.0))
    scores = []
    for i in range(hidden.shape[0]):
        keep = targets[i] != -100
        states, labels = hidden[i][keep], targets[i][keep]
        if not states.shape[0]:
            raise ValueError("Every preference answer needs at least one supervised token")
        total = hidden.new_zeros((), dtype=torch.float32)
        for start in range(0, states.shape[0], chunk_size):
            x, y = states[start:start + chunk_size], labels[start:start + chunk_size]
            if torch.is_grad_enabled() and (x.requires_grad or model.lm_head.weight.requires_grad):
                value = checkpoint(_head_logprob, x, model.lm_head.weight, y, softcap, use_reentrant=False)
            else:
                value = _head_logprob(x, model.lm_head.weight, y, softcap)
            total = total + value
        scores.append(total)
    stacked = torch.stack(scores)
    if return_aux_loss:
        return stacked, getattr(outputs, "aux_loss", None)
    return stacked


def preference_loss(chosen, rejected, reference_chosen, reference_rejected, beta):
    margin = beta * ((chosen - rejected) - (reference_chosen - reference_rejected))
    return -F.logsigmoid(margin), margin


def score_pairs(model, tokenizer, rows, device, chunk_size, *, return_aux_loss: bool = False):
    result = []
    aux_terms = []
    for side in ("chosen", "rejected"):
        batch = collate_examples([row[side] for row in rows], tokenizer.pad_token_id, device)
        with _autocast(device):
            if return_aux_loss:
                score, aux = sequence_logprobs(model, batch, chunk_size, return_aux_loss=True)
                result.append(score)
                if aux is not None:
                    aux_terms.append(aux)
            else:
                result.append(sequence_logprobs(model, batch, chunk_size))
    if return_aux_loss:
        aux_loss = sum(aux_terms) / len(aux_terms) if aux_terms else None
        return result[0], result[1], aux_loss
    return result


@torch.no_grad()
def evaluate_preferences(model, tokenizer, rows, device, batch_size, beta, chunk_size):
    was_training = model.training
    model.eval()
    totals = torch.zeros(4, device=device)
    for start in range(0, len(rows), batch_size):
        selected = rows[start:start + batch_size]
        chosen, rejected = score_pairs(model, tokenizer, selected, device, chunk_size)
        refs = torch.tensor([row["reference"] for row in selected], device=device)
        losses, margin = preference_loss(chosen, rejected, refs[:, 0], refs[:, 1], beta)
        totals += torch.stack([losses.sum(), (margin > 0).sum(), margin.sum(), (chosen - rejected).sum()])
    if was_training:
        model.train()
    result = (totals / len(rows)).cpu().tolist()
    if not all(math.isfinite(value) for value in result):
        raise ValueError("Preference validation produced nonfinite metrics")
    return dict(loss=result[0], accuracy=result[1], reward_margin=result[2], policy_logprob_margin=result[3], pairs=len(rows))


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
    p.add_argument("--tune", choices=("full", "shared-expert", "shared-expert-outputs", "sparse-expert-outputs"), default="full",
                   help="Parameter scope to optimize. 'shared-expert-outputs' / 'shared-expert' (SEAL) freeze routed specialist experts and keep frozen weights in native checkpoint dtype (BF16) while optimizing trainable weights in FP32 to fit 3B+ MoE in 16 GB VRAM without BF16 RTN update erasure.")
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--attn-backend", choices=("auto", "cudnn", "efficient", "math"), default="cudnn")
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--resume", type=Path)
    p.add_argument("--stop-after-step", type=int)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    for key in ("steps", "batch_size", "grad_accum", "max_length", "max_records", "max_pairs_per_prompt", "max_validation_examples", "head_chunk_size", "eval_every", "save_every", "log_every"):
        if getattr(args, key) < 1:
            raise ValueError(f"--{key.replace('_', '-')} must be positive")
    if args.max_length % 8 or args.warmup < 0 or not math.isfinite(args.lr) or args.lr <= 0 or not math.isfinite(args.beta) or args.beta <= 0:
        raise ValueError("Invalid maximum length, warmup, learning rate or beta")
    if args.stop_after_step is not None and not 0 < args.stop_after_step <= args.steps:
        raise ValueError("--stop-after-step must be inside the planned run")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    if args.out.exists() and any(args.out.iterdir()) and args.resume is None:
        raise ValueError("--out contains files; resume or select an empty directory")
    args.out.mkdir(parents=True, exist_ok=True)
    reference_path = args.reference or args.model
    tokenizer = configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(args.model, local_files_only=True))
    reference_tokenizer = configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(reference_path, local_files_only=True))
    tokenizer_state = tokenizer.backend_tokenizer.to_str()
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
    config = {key: value for key, value in vars(args).items() if key not in ("model", "reference", "train", "validation", "out", "resume", "stop_after_step", "max_pairs_per_prompt", "allow_agent_markers", "lr_schedule", "tune")}
    if args.max_pairs_per_prompt != 1:  # absent at the default so older checkpoints still resume
        config["max_pairs_per_prompt"] = args.max_pairs_per_prompt
    if args.allow_agent_markers:  # absent at the default so older checkpoints still resume
        config["allow_agent_markers"] = True
    if args.lr_schedule != "constant":  # absent at the default so older checkpoints still resume
        config["lr_schedule"] = args.lr_schedule
    if args.tune != "full":  # absent at the default so older checkpoints still resume
        config["tune"] = args.tune
    sparse_tuning = args.tune != "full"
    policy_cfg = OrreryConfig.from_pretrained(args.model, local_files_only=True)
    if policy_cfg.use_engram or policy_cfg.max_position_embeddings < args.max_length:
        raise ValueError("Preference training requires a non-Engram policy with sufficient context")
    if policy_cfg.vocab_size != len(tokenizer):
        raise ValueError("Policy vocabulary and tokenizer differ")
    if sparse_tuning:
        if policy_cfg.num_experts <= 1:
            raise ValueError(f"--tune {args.tune} requires a model with routed experts")
        if args.tune == "sparse-expert-outputs":
            use_alf_cfg = bool(getattr(policy_cfg, "use_aux_loss_free_router", False))
            coef_cfg = float(getattr(policy_cfg, "router_aux_loss_coef", 0.0))
            if not use_alf_cfg and (not math.isfinite(coef_cfg) or coef_cfg <= 0.0):
                raise ValueError(
                    "Sparse router tuning requires a positive finite router auxiliary loss coefficient "
                    "(or use_aux_loss_free_router=True)"
                )
            if use_alf_cfg and (not math.isfinite(coef_cfg) or coef_cfg < 0.0):
                raise ValueError("router_aux_loss_coef must be finite and non-negative")
    load_dtype_kwargs = {"dtype": "auto"} if (sparse_tuning and device.type == "cuda") else {"dtype": torch.float32}
    source_sha = checkpoint_fingerprint(args.model)
    reference_sha = source_sha if reference_path.resolve() == args.model.resolve() else checkpoint_fingerprint(reference_path)
    config.update(model_sha256=source_sha, reference_sha256=reference_sha,
                  train_sha256=train_sha, validation_sha256=val_sha, chat_template=tokenizer.chat_template,
                  tokenizer_sha256=hashlib.sha256(tokenizer_state.encode("utf8")).hexdigest())
    score_path = args.out / "reference_scores.pt"
    if args.resume:
        cached = load_state_file(score_path, mmap=True)
        if cached["config"] != config or len(cached["train"]) != len(train) or len(cached["validation"]) != len(validation):
            raise ValueError("Reference scores do not match the source checkpoints, data or run configuration")
        train_scores, val_scores = cached["train"], cached["validation"]
    else:
        reference = OrreryForCausalLM.from_pretrained(reference_path, local_files_only=True, **load_dtype_kwargs).to(device).eval()
        if reference.config.use_engram or reference.config.max_position_embeddings < args.max_length:
            raise ValueError("Preference training requires a non-Engram reference with sufficient context")
        reference.requires_grad_(False)
        set_attention_backend(reference, args.attn_backend)
        def precompute(rows):
            scores = []
            with torch.no_grad():
                for start in range(0, len(rows), args.batch_size):
                    selected = rows[start:start + args.batch_size]
                    c, r = score_pairs(reference, tokenizer, selected, device, args.head_chunk_size)
                    values = torch.stack([c, r], dim=1).cpu().tolist()
                    if not all(math.isfinite(value) for pair in values for value in pair):
                        raise ValueError("Frozen reference scores are nonfinite")
                    scores.extend(values)
            return scores
        train_scores, val_scores = precompute(train), precompute(validation)
        _atomic_torch_save(dict(config=config, train=train_scores, validation=val_scores), score_path)
        del reference
        if device.type == "cuda":
            torch.cuda.empty_cache()
    for rows, scores in ((train, train_scores), (validation, val_scores)):
        for row, values in zip(rows, scores, strict=True):
            row["reference"] = values
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    policy = OrreryForCausalLM.from_pretrained(args.model, local_files_only=True, **load_dtype_kwargs).to(device)
    if policy.config.use_engram or policy.config.max_position_embeddings < args.max_length:
        raise ValueError("Preference training requires a non-Engram policy with sufficient context")
    if policy.config.vocab_size != len(tokenizer):
        raise ValueError("Policy vocabulary and tokenizer differ")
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
    if sparse_tuning and device.type == "cuda":
        promoted_dtypes = promote_trainable_to_fp32(policy)
    set_attention_backend(policy, args.attn_backend)
    if args.grad_checkpoint:
        policy.gradient_checkpointing_enable()
    trainable = [param for param in policy.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0, fused=device.type == "cuda", foreach=False)
    step, epoch, cursor, best_step, best_loss = 0, 0, 0, 0, math.inf
    state_path, best_path = args.out / "state.pt", args.out / "best_weights.pt"
    best_reference = None
    legacy_weights = resume_weights = None
    if args.resume:
        saved = load_state_file(args.resume, mmap=True)
        if saved["config"] != config:
            raise ValueError("Preference resume configuration or input fingerprints changed")
        if sparse_tuning:
            if saved.get("model_state_kind") != args.tune:
                raise ValueError("Sparse preference tuning requires a checkpoint from the same --tune mode")
            load_sparse_parameter_state(policy, saved["model"])
        else:
            policy.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        step, epoch, cursor = saved["step"], saved["epoch"], saved["cursor"]
        best_step, best_loss = saved["best_step"], saved["best_loss"]
        best_reference = saved.get("best_reference")
        if best_reference is not None:
            best_path = best_blob_path(args.out, best_reference)
        else:
            if not best_path.is_file():
                raise ValueError("Legacy resume needs best_weights.pt in --out")
            legacy_weights = load_state_file(best_path, mmap=True)
            resume_weights = saved["model"]
        restore_rng_state(saved["rng"])
        del saved
    def log(record):
        with (args.out / "metrics.jsonl").open("a", encoding="utf8") as handle:
            handle.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
    def validate():
        nonlocal best_loss, best_step, best_reference, best_path
        result = evaluate_preferences(policy, tokenizer, validation, device, args.batch_size, args.beta, args.head_chunk_size)
        if result["loss"] < best_loss:
            finite = sparse_parameters_finite(policy) if sparse_tuning else not find_non_finite_tensors(policy)
            if not finite:
                raise ValueError("Refusing to save nonfinite preference weights")
            best_loss, best_step = result["loss"], step
            blob = sparse_parameter_state(policy) if sparse_tuning else extract_clean_model_state_dict(policy)
            best_reference = write_best_blob(blob, args.out, step)
            best_path = best_blob_path(args.out, best_reference)
        log(dict(event="validation", step=step, **result))
        return result
    def save():
        finite = sparse_parameters_finite(policy) if sparse_tuning else not find_non_finite_tensors(policy)
        if not finite:
            raise ValueError("Refusing to checkpoint nonfinite policy weights")
        weights = sparse_parameter_state(policy) if sparse_tuning else extract_clean_model_state_dict(policy)
        payload = dict(config=config, model=weights,
                       optimizer=optimizer.state_dict(), step=step, epoch=epoch, cursor=cursor,
                       best_step=best_step, best_loss=best_loss, best_reference=best_reference,
                       rng=capture_rng_state())
        if sparse_tuning:
            payload["model_state_kind"] = args.tune
        _atomic_torch_save(payload, state_path)
    if legacy_weights is not None:
        rng = capture_rng_state()
        try:
            if sparse_tuning:
                load_sparse_parameter_state(policy, legacy_weights)
            else:
                policy.load_state_dict(legacy_weights, strict=True)
            checked = evaluate_preferences(policy, tokenizer, validation, device, args.batch_size, args.beta, args.head_chunk_size)
            if not math.isclose(checked["loss"], best_loss, rel_tol=1e-5, abs_tol=1e-4):
                raise ValueError("Legacy preference weights do not reproduce the checkpoint's best loss")
            best_reference = write_best_blob(legacy_weights, args.out, best_step)
            best_path = best_blob_path(args.out, best_reference)
        finally:
            if sparse_tuning:
                load_sparse_parameter_state(policy, resume_weights)
            else:
                policy.load_state_dict(resume_weights, strict=True)
            restore_rng_state(rng)
        del legacy_weights, resume_weights
        save()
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
    policy.reset_aux_loss_free_router_accumulators()
    while step < args.steps:
        groups = [next_rows() for _ in range(args.grad_accum)]
        count = sum(map(len, groups))
        optimizer.zero_grad(set_to_none=True)
        lr_now = scheduled_lr(step, args.steps, args.lr, args.warmup, args.lr_schedule)
        for group in optimizer.param_groups:
            group["lr"] = lr_now
        total_loss = torch.zeros((), device=device)
        total_aux = torch.zeros((), device=device)
        total_margin = torch.zeros((), device=device)
        for selected in groups:
            if use_router_aux_loss:
                chosen, rejected, aux_loss = score_pairs(
                    policy, tokenizer, selected, device, args.head_chunk_size, return_aux_loss=True
                )
            else:
                chosen, rejected = score_pairs(policy, tokenizer, selected, device, args.head_chunk_size)
                aux_loss = None
            refs = torch.tensor([row["reference"] for row in selected], device=device)
            losses, margin = preference_loss(chosen, rejected, refs[:, 0], refs[:, 1], args.beta)
            dpo_loss = losses.sum() / count
            if aux_loss is not None:
                aux_weighted = aux_loss.float() * (len(selected) / count)
                loss = dpo_loss + aux_weighted
                total_aux += aux_weighted.detach()
            else:
                loss = dpo_loss
            loss.backward()
            total_loss += dpo_loss.detach()
            total_margin += margin.detach().sum() / count
        norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        loss_value, aux_value, margin_value, norm_value = torch.stack(
            [total_loss, total_aux, total_margin, norm.float()]
        ).cpu().tolist()
        if not all(math.isfinite(value) for value in (loss_value, aux_value, margin_value, norm_value)):
            policy.reset_aux_loss_free_router_accumulators()
            raise ValueError(f"Nonfinite preference loss or gradient at step {step + 1}; weights were not updated")
        optimizer.step()
        if getattr(policy.config, "use_aux_loss_free_router", False):
            if policy.model.router_requires_grad():
                policy.update_aux_loss_free_router_biases()
            else:
                policy.reset_aux_loss_free_router_accumulators()
        step += 1
        stop = args.stop_after_step is not None and step >= args.stop_after_step
        if step % args.log_every == 0 or step == args.steps or stop:
            log(dict(event="train", step=step, loss=loss_value, reward_margin=margin_value, pairs=count))
        if step % args.eval_every == 0 or step == args.steps or stop:
            validate()
        if step % args.save_every == 0 or step % args.eval_every == 0 or step == args.steps or stop:
            save()
        if stop and step < args.steps:
            return dict(step=step, stopped=True, state=str(state_path), best_preference_loss=best_loss)
    metadata = dict(method="DPO", step=step, best_step=best_step, best_preference_loss=best_loss,
                    initial=initial, config=config, train_counts=train_counts, validation_counts=val_counts,
                    evaluation="Preference metrics require separate downstream coding evaluation")
    if sparse_tuning:
        metadata.update(tune=args.tune, trainable_parameters=tuning_counts)
    if promoted_dtypes:
        restore_param_dtypes(policy, promoted_dtypes)
    export_model(policy, tokenizer, args.out / "last", metadata)
    if sparse_tuning:
        if promoted_dtypes:
            promote_trainable_to_fp32(policy)
        load_sparse_parameter_state(policy, load_state_file(best_path, mmap=True))
        if promoted_dtypes:
            restore_param_dtypes(policy, promoted_dtypes)
    else:
        policy.load_state_dict(load_state_file(best_path, mmap=True), strict=True)
    export_model(policy, tokenizer, args.out / "best", metadata)
    log(dict(event="complete", step=step, best_step=best_step, export=str(args.out / "best")))
    return metadata


if __name__ == "__main__":
    main()
