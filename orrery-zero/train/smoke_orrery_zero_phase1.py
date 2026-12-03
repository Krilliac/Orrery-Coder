"""Orrery-Zero Phase-1 end-to-end 3:1 hybrid smoke training & verification on RTX 5070 Ti."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import orrery.fused_deltanet as fused_deltanet_mod
from orrery.configuration_orrery import OrreryConfig
from orrery.fused_deltanet import fused_deltanet_backend
from orrery.hf_pro_stream import publish_factory_dataset_to_hf
from orrery.modeling_orrery import (
    GatedDeltaNetAttention,
    OrreryForCausalLM,
    set_attention_backend,
    set_deltanet_backend,
)
from orrery.posttrain_code import collate_examples, configure_chat_tokenizer, encode_conversation
from orrery.push_to_hf import card_feature_tags, check_model_card
from orrery.release_hygiene import audit_release_json, scrub_release_files
from orrery.train_lm import build_model_card
from orrery.v3_core import build_v3_hybrid_layer_types, compute_line_critic_loss

DEFAULT_WORK = REPO_ROOT.parent.parent
DEFAULT_DATA_DIR = DEFAULT_WORK / "orrery-zero" / "data"
DEFAULT_CKPT_DIR = DEFAULT_WORK / "orrery-zero" / "checkpoints" / "smoke-hybrid"
DEFAULT_TOKENIZER_DIR = DEFAULT_WORK / "orrery-round12" / "rtx" / "selected-1b"
DEFAULT_RECEIPT_PATH = Path(__file__).resolve().with_name("SMOKE-PHASE1-RECEIPT.json")


def _load_jsonl_sample(path: Path, limit: int, predicate=None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if predicate is not None and not predicate(row):
                continue
            rows.append(row)
            if len(rows) >= limit:
                break
    return rows


def _encode_rows(
    tok,
    rows: list[dict[str, Any]],
    *,
    max_length: int,
    limit: int,
) -> list[dict[str, Any]]:
    encoded: list[dict[str, Any]] = []
    for row in rows:
        item = encode_conversation(
            tok,
            row["messages"],
            row["response"],
            max_length=max_length,
            truncate_response=False,
            tool_mode=True,
        )
        if item is None:
            continue
        ids = list(item["input_ids"])
        target_tokens = int(item["target_tokens"])
        answer_start = len(ids) - target_tokens
        encoded.append(
            {
                "input_ids": ids,
                "answer_start": answer_start,
                "target_tokens": target_tokens,
                "row": row,
            }
        )
        if len(encoded) >= limit:
            break
    return encoded


def _locate_substring_token_span(tok, ids: list[int], answer_start: int, substring: str | None) -> list[int]:
    """Locate response token indices overlapping `substring` inside decoded response tokens."""
    if not substring:
        return []
    resp_ids = ids[answer_start:]
    if not resp_ids:
        return []
    piece_texts = [tok.decode([tid], skip_special_tokens=False) for tid in resp_ids]
    joined = "".join(piece_texts)
    idx = joined.find(substring)
    if idx < 0:
        idx = joined.find(substring.strip())
    if idx < 0:
        return []
    span_end = idx + len(substring if joined.find(substring) >= 0 else substring.strip())
    hits: list[int] = []
    cursor = 0
    for offset, piece in enumerate(piece_texts):
        next_cursor = cursor + len(piece)
        if next_cursor > idx and cursor < span_end:
            hits.append(answer_start + offset)
        cursor = next_cursor
    return hits


def _build_diverging_mask(tok, examples: list[dict[str, Any]], width: int, device: torch.device) -> torch.Tensor:
    mask = torch.zeros((len(examples), width), dtype=torch.bool, device=device)
    for b_idx, ex in enumerate(examples):
        row = ex["row"]
        answer_start = int(ex["answer_start"])
        n = len(ex["input_ids"])
        hits = _locate_substring_token_span(tok, ex["input_ids"], answer_start, row.get("diverging"))
        if not hits:
            hits = _locate_substring_token_span(tok, ex["input_ids"], answer_start, row.get("new_line"))
        if hits:
            mask[b_idx, hits] = True
        else:
            mask[b_idx, answer_start:n] = True
    return mask


def _find_fault_token_pos(tok, ex: dict[str, Any]) -> int | None:
    row = ex["row"]
    hits = _locate_substring_token_span(tok, ex["input_ids"], int(ex["answer_start"]), row.get("fault_fragment"))
    if not hits:
        hits = _locate_substring_token_span(tok, ex["input_ids"], int(ex["answer_start"]), row.get("diverging"))
    if hits:
        return int(hits[len(hits) // 2])
    return max(int(ex["answer_start"]), len(ex["input_ids"]) - 4)


def _collate_sft(examples: list[dict[str, Any]], pad_id: int, device: torch.device) -> dict[str, torch.Tensor]:
    batch = collate_examples(examples, pad_id=pad_id, device=device, causal_right_padding=False, padding_multiple=8)
    return batch


def _evaluate_dev(
    model: OrreryForCausalLM,
    tok,
    mt_dev: list[dict[str, Any]],
    se_dev: list[dict[str, Any]],
    critic_dev: list[dict[str, Any]],
    device: torch.device,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    amp_ctx = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else contextlib.nullcontext()
    with torch.no_grad():
        mt_losses = []
        for i in range(0, len(mt_dev), 4):
            batch = _collate_sft(mt_dev[i : i + 4], tok.pad_token_id, device)
            with amp_ctx:
                loss = model(**batch, use_cache=False, return_pure_ce=True).loss
            mt_losses.append(float(loss.detach().cpu()))

        se_losses = []
        for i in range(0, len(se_dev), 4):
            sub = se_dev[i : i + 4]
            batch = _collate_sft(sub, tok.pad_token_id, device)
            div = _build_diverging_mask(tok, sub, batch["input_ids"].shape[1], device)
            with amp_ctx:
                loss = model(**batch, diverging_mask=div, use_cache=False).loss
            se_losses.append(float(loss.detach().cpu()))

        critic_losses = []
        for ex in critic_dev:
            ids = torch.tensor([ex["input_ids"]], dtype=torch.long, device=device)
            am = torch.ones_like(ids)
            row = ex["row"]
            with amp_ctx:
                hs = model.model(input_ids=ids, attention_mask=am, use_cache=False).last_hidden_state
            closs = compute_line_critic_loss(
                model.mental_compiler_head,
                hs,
                int(ex["answer_start"]),
                passed=float(row.get("passed", 0.0)),
                fault_token_pos=_find_fault_token_pos(tok, ex) if float(row.get("passed", 0.0)) < 0.5 else None,
                is_noop=bool(row.get("is_noop", False)),
            )
            critic_losses.append(float(closs.detach().cpu()))

    if was_training:
        model.train()

    mt_mean = sum(mt_losses) / len(mt_losses)
    se_mean = sum(se_losses) / len(se_losses)
    critic_mean = sum(critic_losses) / len(critic_losses)
    return {
        "mt_ce_loss": mt_mean,
        "se_total_loss": se_mean,
        "critic_loss": critic_mean,
        "combined_loss": mt_mean + se_mean + critic_mean,
    }


def _parameter_group_coverage(named_params: list[tuple[str, torch.nn.Parameter]], nonzero_names: set[str]) -> dict[str, Any]:
    buckets: dict[str, list[str]] = {
        "embed_tokens": [],
        "deltanet_blocks": [],
        "gqa_blocks": [],
        "loop_cond": [],
        "adaptive_loop": [],
        "pkm_and_vault": [],
        "span_delta_head": [],
        "line_critic_head": [],
        "mtp_heads": [],
        "final_norm": [],
        "other": [],
    }
    for name, p in named_params:
        if not p.requires_grad:
            continue
        if name.startswith("model.embed_tokens"):
            buckets["embed_tokens"].append(name)
        elif name.startswith("model.trunk."):
            parts = name.split(".")
            blk_idx = int(parts[2])
            if blk_idx % 4 == 3:
                buckets["gqa_blocks"].append(name)
            else:
                buckets["deltanet_blocks"].append(name)
        elif name.startswith("model.loop_cond."):
            buckets["loop_cond"].append(name)
        elif name.startswith("model.adaptive_loop."):
            buckets["adaptive_loop"].append(name)
        elif name.startswith("model.pkm."):
            buckets["pkm_and_vault"].append(name)
        elif name.startswith("delta_head."):
            buckets["span_delta_head"].append(name)
        elif name.startswith("mental_compiler_head."):
            buckets["line_critic_head"].append(name)
        elif name.startswith("mtp_heads."):
            buckets["mtp_heads"].append(name)
        elif name.startswith("model.norm."):
            buckets["final_norm"].append(name)
        else:
            buckets["other"].append(name)

    report: dict[str, Any] = {}
    for bucket, names in buckets.items():
        if bucket == "other" and not names:
            continue
        hit = [n for n in names if n in nonzero_names]
        missing = [n for n in names if n not in nonzero_names]
        assert len(names) > 0, f"Empty parameter bucket: {bucket}"
        assert len(missing) == 0, f"Parameters with zero gradient across all steps in {bucket}: {missing}"
        report[bucket] = {"total": len(names), "nonzero": len(hit), "missing": missing}
    return report


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("RTX 5070 Ti CUDA device is required for smoke_orrery_zero_phase1.py")

    random.seed(1203)
    torch.manual_seed(1203)
    torch.cuda.manual_seed_all(1203)

    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    backend_name = fused_deltanet_backend(device)
    assert backend_name == "triton", f"Expected Triton fused_deltanet backend on RTX 5070 Ti, got {backend_name!r}"

    data_dir = DEFAULT_DATA_DIR
    ckpt_dir = DEFAULT_CKPT_DIR
    tok_dir = DEFAULT_TOKENIZER_DIR
    receipt_path = DEFAULT_RECEIPT_PATH

    tok = AutoTokenizer.from_pretrained(str(tok_dir))
    configure_chat_tokenizer(tok)
    nl_ids = sorted({int(tid) for _, tid in tok.get_vocab().items() if "\n" in tok.decode([tid])} | set(tok.encode("\n", add_special_tokens=False)))
    assert nl_ids, "Failed to resolve newline boundary token IDs"

    # Build pure random-init from-scratch 3:1 Orrery-Zero hybrid config (all v3 pillars active)
    trunk_layers = 8
    layer_types = build_v3_hybrid_layer_types(trunk_layers, ratio=3)
    assert layer_types == ["deltanet", "deltanet", "deltanet", "gqa", "deltanet", "deltanet", "deltanet", "gqa"], layer_types

    cfg = OrreryConfig(
        vocab_size=len(tok),
        hidden_size=512,
        intermediate_size=1536,
        num_prelude_layers=0,
        num_trunk_layers=trunk_layers,
        num_coda_layers=0,
        num_recursions=1,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=64,
        deltanet_heads=8,
        deltanet_head_dim=64,
        deltanet_conv_kernel=4,
        deltanet_chunk_size=64,
        trunk_layer_types=layer_types,
        max_position_embeddings=2048,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
        logit_softcap=30.0,
        mtp_steps=2,
        mtp_loss_weight=0.3,
        use_span_delta=True,
        use_boundary_deliberation=True,
        deliberation_boundary_ids=nl_ids,
        use_line_critic=True,
        use_key_ridge_vault=True,
        use_pkm_memory=True,
        pkm_device="cpu",
        tie_word_embeddings=True,
        bos_token_id=int(tok.bos_token_id),
        eos_token_id=int(tok.eos_token_id),
        pad_token_id=int(tok.pad_token_id),
    )

    model = OrreryForCausalLM(cfg).to(device)
    model.model.pkm.place_table_on_cpu()
    set_deltanet_backend(model, "auto")
    model.train()

    # Verify every DeltaNet block is GatedDeltaNetAttention with fused backend active on CUDA
    deltanet_modules = [
        mod
        for mod in model.modules()
        if isinstance(mod, GatedDeltaNetAttention)
    ]
    assert len(deltanet_modules) == 6, len(deltanet_modules)
    deltanet_resolved = [getattr(mod, "deltanet_backend", None) for mod in deltanet_modules]
    assert all(b in ("auto", "orrery_fused") for b in deltanet_resolved), deltanet_resolved

    # Count live step-0 calls to fused_chunkwise_gated_deltanet to prove kernel dispatch, then restore
    _orig_fused = fused_deltanet_mod.fused_chunkwise_gated_deltanet
    fused_call_counter = {"count": 0}

    def _counting_fused(*args, **kwargs):
        fused_call_counter["count"] += 1
        return _orig_fused(*args, **kwargs)

    fused_deltanet_mod.fused_chunkwise_gated_deltanet = _counting_fused

    # Load and encode WASI-verified bug-fix datasets
    mt_train_raw = _load_jsonl_sample(data_dir / "sft" / "mt_train.jsonl", 600)
    mt_dev_raw = _load_jsonl_sample(data_dir / "sft" / "mt_dev.jsonl", 80)
    se_train_raw = _load_jsonl_sample(data_dir / "sft" / "se_train.jsonl", 500, predicate=lambda r: r.get("stage") == "single_edit")
    se_dev_raw = _load_jsonl_sample(data_dir / "sft" / "se_dev.jsonl", 60, predicate=lambda r: r.get("stage") == "single_edit")
    critic_pos_raw = _load_jsonl_sample(data_dir / "critic" / "critic_train.jsonl", 200, predicate=lambda r: float(r.get("passed", 0.0)) >= 0.5)
    critic_neg_raw = _load_jsonl_sample(data_dir / "critic" / "critic_train.jsonl", 250, predicate=lambda r: float(r.get("passed", 0.0)) < 0.5)
    critic_dev_raw = _load_jsonl_sample(data_dir / "critic" / "critic_dev.jsonl", 80)

    mt_train = _encode_rows(tok, mt_train_raw, max_length=1024, limit=180)
    mt_dev = _encode_rows(tok, mt_dev_raw, max_length=1024, limit=16)
    se_train = _encode_rows(tok, se_train_raw, max_length=1280, limit=160)
    se_dev = _encode_rows(tok, se_dev_raw, max_length=1280, limit=12)
    critic_pos = _encode_rows(tok, critic_pos_raw, max_length=1280, limit=90)
    critic_neg = _encode_rows(tok, critic_neg_raw, max_length=1280, limit=90)
    critic_dev = _encode_rows(tok, critic_dev_raw, max_length=1280, limit=16)

    assert len(mt_train) >= 60 and len(se_train) >= 60, (len(mt_train), len(se_train))
    assert len(critic_pos) >= 30 and len(critic_neg) >= 30, (len(critic_pos), len(critic_neg))
    assert len(mt_dev) >= 8 and len(se_dev) >= 8 and len(critic_dev) >= 12

    boundary_set = set(nl_ids)
    boundary_hits_in_data = sum(1 for ex in (mt_train[:60] + se_train[:60]) if any(t in boundary_set for t in ex["input_ids"]))
    assert boundary_hits_in_data > 0, "Expected newline boundary tokens inside encoded WASI training rows"

    random.shuffle(mt_train)
    random.shuffle(se_train)
    random.shuffle(critic_pos)
    random.shuffle(critic_neg)

    pre_dev = _evaluate_dev(model, tok, mt_dev, se_dev, critic_dev, device)

    gpu_params = [p for p in model.parameters() if p.requires_grad and p.device.type != "cpu"]
    cpu_params = [p for p in model.parameters() if p.requires_grad and p.device.type == "cpu"]
    gpu_opt = torch.optim.AdamW(gpu_params, lr=4e-4, weight_decay=0.01)
    cpu_opt = torch.optim.AdamW(cpu_params, lr=8e-4, weight_decay=0.0) if cpu_params else None

    torch.cuda.reset_peak_memory_stats(device)
    train_start = time.perf_counter()

    steps = 60
    train_losses: list[float] = []
    ever_nonzero_grads: set[str] = set()
    nonfinite_grad_names: set[str] = set()
    total_tokens_seen = 0
    vault_writes = 0
    named_params = list(model.named_parameters())
    amp_ctx = torch.autocast("cuda", dtype=torch.bfloat16)

    for step in range(steps):
        gpu_opt.zero_grad(set_to_none=True)
        if cpu_opt is not None:
            cpu_opt.zero_grad(set_to_none=True)
        model.model.pkm._touched_slot_chunks.clear()

        mt_sub = [mt_train[(step * 2 + k) % len(mt_train)] for k in range(2)]
        se_sub = [se_train[(step * 2 + k) % len(se_train)] for k in range(2)]
        c_pos = critic_pos[step % len(critic_pos)]
        c_neg = critic_neg[step % len(critic_neg)]

        mt_batch = _collate_sft(mt_sub, tok.pad_token_id, device)
        with amp_ctx:
            mt_out = model(**mt_batch, use_cache=False)
            mt_loss = mt_out.loss
        (mt_loss / 3.0).backward()

        se_batch = _collate_sft(se_sub, tok.pad_token_id, device)
        div_mask = _build_diverging_mask(tok, se_sub, se_batch["input_ids"].shape[1], device)
        with amp_ctx:
            se_out = model(**se_batch, diverging_mask=div_mask, use_cache=False)
            se_loss = se_out.loss
        (se_loss / 3.0).backward()

        c_losses: list[torch.Tensor] = []
        for idx_pair, cex in enumerate((c_pos, c_neg)):
            ids = torch.tensor([cex["input_ids"]], dtype=torch.long, device=device)
            am = torch.ones_like(ids)
            crow = cex["row"]
            with amp_ctx:
                hs = model.model(input_ids=ids, attention_mask=am, use_cache=False).last_hidden_state
            passed_val = float(crow.get("passed", 0.0))
            fault_pos = _find_fault_token_pos(tok, cex) if passed_val < 0.5 else None
            closs = compute_line_critic_loss(
                model.mental_compiler_head,
                hs,
                int(cex["answer_start"]),
                passed=passed_val,
                fault_token_pos=fault_pos,
                is_noop=bool(crow.get("is_noop", False)),
            )
            c_losses.append(closs)
            # Store one real failing trajectory signature in KeyRidgeEpisodicVault at step 4
            # so KeyRidge retrieval + vault_scale parameters are exercised end-to-end.
            if step == 4 and idx_pair == 1 and vault_writes == 0:
                key_pos = max(0, int(cex["answer_start"]) - 1)
                val_pos = min(hs.shape[1] - 1, int(fault_pos if fault_pos is not None else cex["answer_start"]))
                receipt_digest = hashlib.sha256(f"{crow.get('workspace_id')}::{crow.get('wasi_output', '')}".encode("utf-8")).hexdigest()
                model.model.pkm.episodic_vault.write(
                    hidden_key=hs[0, key_pos, :],
                    value_vec=hs[0, val_pos, :] - hs[0, key_pos, :],
                    receipt_sha256=receipt_digest,
                    meta={"workspace_id": crow.get("workspace_id"), "negative_kind": crow.get("negative_kind")},
                )
                vault_writes += 1

        critic_loss = 0.5 * (c_losses[0] + c_losses[1])
        (critic_loss / 3.0).backward()

        step_loss = float(mt_loss.detach().cpu() + se_loss.detach().cpu() + critic_loss.detach().cpu()) / 3.0
        if not math.isfinite(step_loss):
            raise RuntimeError(f"Non-finite training loss at step {step}: {step_loss}")
        train_losses.append(step_loss)

        for name, param in named_params:
            if not param.requires_grad or param.grad is None:
                continue
            g = param.grad.detach()
            if not torch.isfinite(g).all():
                nonfinite_grad_names.add(name)
            elif float(g.abs().max().item()) > 0.0:
                ever_nonzero_grads.add(name)

        assert not nonfinite_grad_names, f"Non-finite gradients detected at step {step}: {sorted(nonfinite_grad_names)}"

        torch.nn.utils.clip_grad_norm_(gpu_params, 1.0)
        gpu_opt.step()
        if cpu_opt is not None:
            torch.nn.utils.clip_grad_norm_(cpu_params, 1.0)
            cpu_opt.step()

        if step == 0:
            fused_deltanet_mod.fused_chunkwise_gated_deltanet = _orig_fused
            assert fused_call_counter["count"] > 0, "fused_chunkwise_gated_deltanet did not execute during step 0!"

        total_tokens_seen += int(mt_batch["input_ids"].numel() + se_batch["input_ids"].numel() + len(c_pos["input_ids"]) + len(c_neg["input_ids"]))

    torch.cuda.synchronize(device)
    wall_seconds = time.perf_counter() - train_start
    peak_alloc_mb = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2)
    peak_res_mb = round(torch.cuda.max_memory_reserved(device) / (1024 * 1024), 2)

    grad_coverage = _parameter_group_coverage(named_params, ever_nonzero_grads)
    post_dev = _evaluate_dev(model, tok, mt_dev, se_dev, critic_dev, device)

    early_train = sum(train_losses[:5]) / 5.0
    late_train = sum(train_losses[-5:]) / 5.0
    assert late_train < early_train, f"Expected decreasing train loss, got early={early_train:.4f}, late={late_train:.4f}"
    assert post_dev["mt_ce_loss"] < pre_dev["mt_ce_loss"], (pre_dev, post_dev)
    assert post_dev["se_total_loss"] < pre_dev["se_total_loss"], (pre_dev, post_dev)
    assert post_dev["critic_loss"] < pre_dev["critic_loss"], (pre_dev, post_dev)
    assert post_dev["combined_loss"] < pre_dev["combined_loss"], (pre_dev, post_dev)

    # Save CPU FP32 checkpoint outside REPO and verify exact 0.0 reload logit parity + 24/24 greedy match
    model.eval().cpu().float()
    model.model.pkm.place_table_on_cpu()
    set_attention_backend(model, "auto")
    set_deltanet_backend(model, "auto")
    model.tie_weights()

    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    total_params = sum(p.numel() for p in model.parameters())
    pkm_table_params = sum(p.numel() for p in model.model.pkm.value_embed.parameters()) if model.model.pkm is not None else 0
    p_sum = {
        "total_params": int(total_params),
        "core_vram_params": int(total_params - pkm_table_params),
        "pkm_table_params": int(pkm_table_params),
        "effective_depth_layers": int(trunk_layers),
    }
    tok.save_pretrained(str(ckpt_dir))
    model.save_pretrained(str(ckpt_dir), safe_serialization=True)
    shutil.copy2(REPO_ROOT / "LICENSE", ckpt_dir / "LICENSE")

    prompt_ids_list = mt_dev[0]["input_ids"][: min(48, int(mt_dev[0]["answer_start"]))]
    prompt_ids = torch.tensor([prompt_ids_list], dtype=torch.long, device="cpu")
    prompt_mask = torch.ones_like(prompt_ids)
    with torch.no_grad():
        ref_logits = model(input_ids=prompt_ids, attention_mask=prompt_mask, use_cache=False).logits
        ref_gen = model.generate(
            input_ids=prompt_ids,
            attention_mask=prompt_mask,
            min_new_tokens=24,
            max_new_tokens=24,
            do_sample=False,
            use_cache=True,
        )

    reloaded = AutoModelForCausalLM.from_pretrained(str(ckpt_dir), trust_remote_code=True).eval()
    with torch.no_grad():
        reload_logits = reloaded(input_ids=prompt_ids, attention_mask=prompt_mask, use_cache=False).logits
        reload_gen = reloaded.generate(
            input_ids=prompt_ids,
            attention_mask=prompt_mask,
            min_new_tokens=24,
            max_new_tokens=24,
            do_sample=False,
            use_cache=True,
        )

    max_abs_logit_diff = float((ref_logits - reload_logits).abs().max().item())
    ref_new = ref_gen[0, prompt_ids.shape[1] :].tolist()
    reload_new = reload_gen[0, prompt_ids.shape[1] :].tolist()
    greedy_match = sum(1 for a, b in zip(ref_new, reload_new) if a == b)
    assert len(ref_new) == 24 and len(reload_new) == 24, (len(ref_new), len(reload_new))
    assert max_abs_logit_diff == 0.0, f"Expected exact 0.0 reload logit diff, got {max_abs_logit_diff}"
    assert greedy_match == 24, f"Expected 24/24 greedy match, got {greedy_match}/24"

    # Also verify reloaded model runs on RTX 5070 Ti CUDA with fused_deltanet active
    reloaded_cuda = reloaded.to(device)
    reloaded_cuda.model.pkm.place_table_on_cpu()
    set_deltanet_backend(reloaded_cuda, "auto")
    with torch.no_grad():
        cuda_gen = reloaded_cuda.generate(
            input_ids=prompt_ids.to(device),
            attention_mask=prompt_mask.to(device),
            min_new_tokens=24,
            max_new_tokens=24,
            do_sample=False,
            use_cache=True,
        )
    assert cuda_gen.shape[1] == prompt_ids.shape[1] + 24

    sample_text = tok.decode(ref_new, skip_special_tokens=False)
    sample_prompt = tok.decode(prompt_ids_list[:24], skip_special_tokens=False)
    cfg_dict = model.config.to_dict()
    metrics_payload = {
        "preset": "orrery-zero-smoke-hybrid",
        "optimizer": "adamw",
        "sparseloco": False,
        "schedule": "constant",
        "device": gpu_name,
        "param_summary": p_sum,
        "unique_layers": trunk_layers,
        "num_recursions": 1,
        "peak_vram_allocated_mb": peak_alloc_mb,
        "peak_vram_reserved_mb": peak_res_mb,
        "gpu_optimizer_state_mb": round(sum(p.numel() * 8 for p in gpu_params) / (1024 * 1024), 2),
        "tokens_seen": total_tokens_seen,
        "steps_completed": steps,
        "wall_seconds": round(wall_seconds, 2),
        "tokens_per_sec": round(total_tokens_seen / max(wall_seconds, 1e-6), 2),
        "warm_tokens_per_sec": round(total_tokens_seen / max(wall_seconds, 1e-6), 2),
        "final_val": {
            "val_loss": round(post_dev["mt_ce_loss"], 4),
            "val_ppl": round(math.exp(min(20.0, post_dev["mt_ce_loss"])), 2),
            "val_tokens": sum(int(ex["target_tokens"]) for ex in mt_dev),
        },
        "dataset": "orrery-zero-wasi-smoke",
    }
    (ckpt_dir / "training_metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    card = build_model_card(metrics_payload, cfg_dict, [{"prompt": sample_prompt, "generation": sample_text}])
    (ckpt_dir / "README.md").write_text(card, encoding="utf-8")

    # Scrub & validate release hygiene before HF Pro dry-run checks
    scrub_report = scrub_release_files(ckpt_dir)
    release_findings = audit_release_json(ckpt_dir)
    card_tags = check_model_card(ckpt_dir)
    expected_tags = card_feature_tags(cfg_dict, optimizer="adamw", sparseloco=False)
    assert not release_findings, f"Release hygiene issues in smoke-hybrid: {release_findings}"
    assert set(expected_tags).issubset(set(card_tags)), (expected_tags, card_tags)

    bundled_files = sorted(p.name for p in ckpt_dir.iterdir() if p.is_file())
    for required_code in ("fused_deltanet.py", "fused_deltanet_hip.py", "delta_core.py", "v3_core.py", "configuration_orrery.py", "modeling_orrery.py", "episodic_vault.pt"):
        assert required_code in bundled_files, f"Missing bundled artifact {required_code} in {bundled_files}"

    push_proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "orrery" / "push_to_hf.py"),
            "--dir",
            str(ckpt_dir),
            "--repo-id",
            "orrery-test/orrery-zero-smoke",
            "--dry-run",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )

    proof_path = REPO_ROOT / "orrery-zero" / "factory" / "DECONTAMINATION-PROOF-ZERO.json"
    manifest_path = REPO_ROOT / "orrery-zero" / "factory" / "FACTORY-MANIFEST.json"
    ds_dry_run = publish_factory_dataset_to_hf(
        data_dir,
        "orrery-test/orrery-zero-data",
        proof_path=proof_path,
        manifest_path=manifest_path,
        private=True,
        dry_run=True,
    )
    assert ds_dry_run["dry_run"] is True and ds_dry_run["uploaded"] is False
    assert ds_dry_run["blocked_hits"] == 0

    receipt = {
        "schema": "orrery-zero-phase1-smoke-receipt-v1",
        "device": gpu_name,
        "fused_deltanet_backend": backend_name,
        "deltanet_blocks_resolved": deltanet_resolved,
        "step_0_fused_deltanet_calls": fused_call_counter["count"],
        "random_init_from_scratch": True,
        "config": {
            "trunk_layers": trunk_layers,
            "trunk_layer_types": layer_types,
            "hidden_size": cfg.hidden_size,
            "intermediate_size": cfg.intermediate_size,
            "num_attention_heads": cfg.num_attention_heads,
            "num_key_value_heads": cfg.num_key_value_heads,
            "head_dim": cfg.head_dim,
            "deltanet_heads": cfg.deltanet_heads,
            "deltanet_head_dim": cfg.deltanet_head_dim,
            "deltanet_chunk_size": cfg.deltanet_chunk_size,
            "mtp_steps": cfg.mtp_steps,
            "logit_softcap": cfg.logit_softcap,
            "use_span_delta": cfg.use_span_delta,
            "use_boundary_deliberation": cfg.use_boundary_deliberation,
            "deliberation_boundary_ids": nl_ids,
            "use_line_critic": cfg.use_line_critic,
            "use_key_ridge_vault": cfg.use_key_ridge_vault,
            "pkm_device": cfg.pkm_device,
            "vocab_size": cfg.vocab_size,
        },
        "param_summary": p_sum,
        "steps": steps,
        "tokens_seen": total_tokens_seen,
        "wall_seconds": round(wall_seconds, 2),
        "tokens_per_sec": round(total_tokens_seen / max(wall_seconds, 1e-6), 2),
        "peak_vram_allocated_mb": peak_alloc_mb,
        "peak_vram_reserved_mb": peak_res_mb,
        "boundary_hits_in_sample": boundary_hits_in_data,
        "key_ridge_vault_writes": vault_writes,
        "train_loss": {
            "step_0": round(train_losses[0], 6),
            "step_59": round(train_losses[-1], 6),
            "early_avg_5": round(early_train, 6),
            "late_avg_5": round(late_train, 6),
        },
        "dev_loss": {
            "pre": {k: round(v, 6) for k, v in pre_dev.items()},
            "post": {k: round(v, 6) for k, v in post_dev.items()},
        },
        "gradient_audit": {
            "nonfinite_grad_count": len(nonfinite_grad_names),
            "total_nonzero_grad_params": len(ever_nonzero_grads),
            "buckets": grad_coverage,
        },
        "checkpoint": {
            "dir": str(ckpt_dir),
            "bundled_files": bundled_files,
            "scrub_report": scrub_report,
            "audit_release_json_findings": release_findings,
            "model_card_tags": card_tags,
            "cpu_fp32_reload_max_abs_logit_diff": max_abs_logit_diff,
            "greedy_24_match": f"{greedy_match}/24",
            "cuda_reloaded_gen_len": int(cuda_gen.shape[1] - prompt_ids.shape[1]),
        },
        "hf_pro_dry_run": {
            "push_to_hf_returncode": int(push_proc.returncode),
            "push_to_hf_stdout": push_proc.stdout.strip(),
            "dataset_dry_run_repo_id": ds_dry_run["repo_id"],
            "dataset_dry_run_blocked_hits": ds_dry_run["blocked_hits"],
            "dataset_dry_run_files_count": len(ds_dry_run["files"]),
            "dataset_dry_run_total_bytes": ds_dry_run["total_bytes"],
        },
    }
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
