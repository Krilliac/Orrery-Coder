"""Wave-8B Orrery-Coder Core Memory/Speed Optimizations, Correctness & Security Hardening, and Support-Tilt Tests.

Covers:
  - Priority 1: Selective BF16 loading & pre-transfer SR-BF16 conversion for `--tune sparse-expert-outputs`
  - Priority 2: Scheduled-only DPO reference pair scoring (`materialize_preference_schedule`, 0.0 diff on consumed pairs)
  - Priority 3 & 8: Zero-D2H-sync CPLM tiling, checkpointed tile-to-NLL training graph, and O(1) amortized cached decode
  - O5: Single-token labelled cached forward CPLM/backbone cache synchronization
  - O6: Historical padding validity persistence in `OrreryCache` across incremental masks, crop, repeat, reorder, reset
  - O7 & O14: Neural Map `(name, size, mtime_ns, ...)` re-export reload/cache invalidation & pointer-dominated `first_top1`
  - O8: Unified Engram masked-token history & conv sliding window across multi-token and single-token cached calls
  - O9: Split-dimension narrow-KV FP8 exclusion guard on fused `qkv_proj`
  - O11: Finite `set_unigram_log_prior` guard, train-shard unigram population in `train_lm.py`, and resume preservation
  - O12: Post-cast (`fp16`/`bf16`) finiteness validation in `average_checkpoints`
  - O13: Grouped log-space copy+generation combination in `CPLMPointerHead.forward_log_probs` (zero FP32 underflow)
  - O15: Eager SR-BF16 `0x7f7f0000` max-finite saturation in `orrery.muon.store_state_` matching Triton
  - Daybreak #8: `export_gguf.py` `weight_map` shard path traversal / drive / symlink containment
  - Daybreak #9: `label_survey_server.py` loopback `Host` header DNS-rebinding protection (`403`)
  - Breakthrough #2 & #3: Opt-in `cplm_use_support_tilt` (+13 params) & `cplm_use_novel_lexical_mem` simplex, NLL/gather
    forward+gradient parity, `<|file_sep|>` cross-doc isolation, causality, B2 repeat-token invariance, and GGUF sidecar

Enforces 0.0 MiB GPU VRAM visibility before importing torch.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""

import ast
import copy
import http.client
import importlib.util
import inspect
import json
import math
from pathlib import Path
import sys
import threading
import time
from typing import Any

import numpy as np
import pytest
from safetensors.torch import load_file, save_file
import torch
import torch.nn as nn
import torch.nn.functional as F

from orrery.average_checkpoints import AverageError, average_checkpoints
from orrery.configuration_orrery import OrreryConfig
from orrery.export_gguf import _CheckpointTensorStore, export_orrery_to_gguf
from orrery.lowprec_training import (
    apply_sr_bf16_weights,
    is_ocp_fp8_eligible_linear,
    sr_bf16_memory_report,
    verify_fp32_guards,
)
from orrery.modeling_orrery import CPLMPointerHead, OrreryCache, OrreryForCausalLM
from orrery.muon import store_state_
import orrery.posttrain_preferences as dpo_mod
from orrery.sparse_adapters import configure_sparse_expert_outputs
from orrery.tests.test_posttrain_code import fixture_model
from orrery.tests.tokenizer_fixture import tiny_tokenizer_dir
import orrery.train_lm as train_lm_mod


REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, rel_path: str) -> Any:
    full_path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, full_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _tiny_moe_cfg(**overrides: Any) -> OrreryConfig:
    kw: dict[str, Any] = dict(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=64,
        shared_expert_intermediate_size=64,
        num_prelude_layers=0,
        num_trunk_layers=2,
        num_coda_layers=0,
        trunk_layer_types=["gqa", "gqa"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_experts=3,
        num_experts_per_tok=2,
        use_aux_loss_free_router=True,
        router_bias_update_speed=0.001,
        router_aux_loss_coef=0.0,
        num_recursions=1,
        use_loop_cond=False,
        use_engram=False,
        attn_value_residual=True,
        intra_doc_mask=True,
        logit_softcap=0.0,
        use_chunked_ce=True,
        chunked_ce_size=16,
        max_position_embeddings=512,
        rope_theta=10000.0,
        tie_word_embeddings=True,
        bos_token_id=15,
        eos_token_id=2,
        pad_token_id=0,
    )
    kw.update(overrides)
    return OrreryConfig(**kw)


def _write_synthetic_shard_dir(
    data_dir: Path, tok_dir: Path, rows: np.ndarray, *, vocab_size: int = 512, doc_start_id: int = 1
) -> None:
    import hashlib

    data_dir.mkdir(parents=True, exist_ok=True)
    raw_u16 = np.asarray(rows, dtype=np.dtype("<u2")).ravel()
    train_bin = data_dir / "train.bin"
    val_bin = data_dir / "val.bin"
    train_bytes = raw_u16.tobytes()
    val_bytes = raw_u16[: min(len(raw_u16), 2048)].tobytes()
    train_bin.write_bytes(train_bytes)
    val_bin.write_bytes(val_bytes)
    del vocab_size, doc_start_id  # carried by the tokenizer / data itself; kept for call-site readability
    n_val = len(val_bytes) // 2
    manifest = {
        "format_version": 1,
        "dataset": f"unit-wave8b-{data_dir.name}",
        "tokenizer_json_sha256": hashlib.sha256((tok_dir / "tokenizer.json").read_bytes()).hexdigest(),
        "doc_ranges": {"tokenizer_skip": [0, 1], "val": [1, 10], "train": [10, 100]},
        "token_counts": {"val": int(n_val), "train": int(raw_u16.size)},
        "shards": {
            "val": {
                "filename": "val.bin",
                "num_tokens": int(n_val),
                "num_bytes": len(val_bytes),
                "sha256": hashlib.sha256(val_bytes).hexdigest(),
            },
            "train": {
                "filename": "train.bin",
                "num_tokens": int(raw_u16.size),
                "num_bytes": len(train_bytes),
                "sha256": hashlib.sha256(train_bytes).hexdigest(),
            },
        },
    }
    (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def test_zero_gpu_visibility_enforced() -> None:
    assert not torch.cuda.is_available(), "Tests must run strictly on CPU with 0.0 MiB GPU visibility"


def test_priority1_sparse_expert_outputs_selective_bf16_load_and_pretransfer_conversion(tmp_path: Path) -> None:
    torch.manual_seed(8101)
    cfg = _tiny_moe_cfg(
        vocab_size=512,
        hidden_size=256,
        intermediate_size=512,
        shared_expert_intermediate_size=512,
        num_trunk_layers=4,
        trunk_layer_types=["gqa"] * 4,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=32,
        num_experts=3,
        num_experts_per_tok=2,
    )
    src_model = OrreryForCausalLM(cfg).float()
    apply_sr_bf16_weights(src_model, include_embeddings=False)
    ckpt_dir = tmp_path / "bf16_moe_ckpt"
    src_model.save_pretrained(ckpt_dir, safe_serialization=True)

    # Baseline FP32 load path (what sparse-expert-outputs previously fell through to)
    fp32_loaded = OrreryForCausalLM.from_pretrained(ckpt_dir, dtype=torch.float32)
    if any(p.is_floating_point() and p.dtype != torch.float32 for p in fp32_loaded.parameters()):
        fp32_loaded = fp32_loaded.to(dtype=torch.float32)
    fp32_rep = sr_bf16_memory_report(fp32_loaded)

    # New selective BF16 load + pre-transfer conversion path for sparse-expert-outputs
    sel_loaded = train_lm_mod._load_moe_branch_preserve_inactive_dtype(
        ckpt_dir, None, preserve_bf16_2d=True
    )
    sel_load_rep = sr_bf16_memory_report(sel_loaded)
    configure_sparse_expert_outputs(sel_loaded)
    pre_transfer_rep = apply_sr_bf16_weights(sel_loaded, include_embeddings=False)
    guards = verify_fp32_guards(sel_loaded, include_embeddings=False)

    assert guards["fp32_guards_ok"] is True
    assert sel_load_rep["bf16_param_bytes"] > 0
    assert sel_load_rep["total_param_bytes"] < fp32_rep["total_param_bytes"]
    saved_pct = 100.0 * (1.0 - sel_load_rep["total_param_bytes"] / fp32_rep["total_param_bytes"])
    assert saved_pct > 45.0, f"Expected >45% load memory reduction on MoE 2-D weights, got {saved_pct:.2f}%"
    assert pre_transfer_rep["fp32_guards_ok"] is True
    assert pre_transfer_rep["total_param_bytes"] == sel_load_rep["total_param_bytes"]


def test_priority2_posttrain_preferences_scheduled_only_reference_scoring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.manual_seed(8102)
    source, _ = fixture_model(tmp_path)
    train_file = tmp_path / "dpo_pool_40.jsonl"
    val_file = tmp_path / "dpo_val_4.jsonl"
    n_pool = 40
    n_val = 4
    train_file.write_text(
        "\n".join(
            json.dumps(
                {
                    "prompt": f"Implement function task_{i}",
                    "chosen": f"def task_{i}(x):\n    return x + {i}",
                    "rejected": f"def task_{i}(x):\n    return 0",
                }
            )
            for i in range(n_pool)
        )
        + "\n",
        encoding="utf-8",
    )
    val_file.write_text(
        "\n".join(
            json.dumps(
                {
                    "prompt": f"Validate function val_{j}",
                    "chosen": f"def val_{j}(y):\n    return y * 2",
                    "rejected": "pass",
                }
            )
            for j in range(n_val)
        )
        + "\n",
        encoding="utf-8",
    )

    step_groups, unique_idx = dpo_mod.materialize_preference_schedule(
        n_pool, seed=42, steps=2, grad_accum=2, batch_size=2
    )
    assert len(step_groups) == 2 and len(unique_idx) == 8  # 80% reduction vs scoring all 40!

    scored_row_counts: list[int] = []
    orig_score_fn = dpo_mod._score_pairs_no_grad_sorted

    def _spy_score_pairs(*args: Any, **kwargs: Any) -> Any:
        rows_arg = args[2]
        scored_row_counts.append(len(rows_arg))
        return orig_score_fn(*args, **kwargs)

    monkeypatch.setattr(dpo_mod, "_score_pairs_no_grad_sorted", _spy_score_pairs)

    out_sched = tmp_path / "dpo_sched"
    common = [
        "--model", str(source),
        "--train", str(train_file),
        "--validation", str(val_file),
        "--steps", "2",
        "--batch-size", "2",
        "--grad-accum", "2",
        "--max-length", "128",
        "--head-chunk-size", "16",
        "--warmup", "0",
        "--eval-every", "1",
        "--save-every", "1",
        "--log-every", "1",
        "--seed", "42",
        "--device", "cpu",
        "--attn-backend", "auto",
    ]
    dpo_mod.main(common + ["--out", str(out_sched), "--stop-after-step", "1"])
    # First call: precompute(scheduled_rows=8); second call: precompute(validation=4); further calls: eval
    assert scored_row_counts[0] == 8, f"Expected only 8 scheduled train pairs scored, got {scored_row_counts[0]}"
    assert scored_row_counts[1] == n_val

    ref_payload = torch.load(out_sched / "reference_scores.pt", map_location="cpu", weights_only=True)
    assert ref_payload["scheduled_train_indices"] == unique_idx
    assert sum(1 for entry in ref_payload["train"] if entry is not None) == 8

    # Compare consumed reference scores against single-pair exact FP32 scoring -> 0.0 difference
    ref_model = OrreryForCausalLM.from_pretrained(source, local_files_only=True, dtype=torch.float32).eval()
    from transformers import PreTrainedTokenizerFast
    from orrery.posttrain_code import configure_chat_tokenizer

    tok = configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(source, local_files_only=True))
    parsed_train, _, _, _ = dpo_mod.read_preferences(train_file, tok, 128, 10000)
    exact_rows = [parsed_train[idx] for idx in unique_idx]
    c_exact, r_exact = orig_score_fn(
        ref_model, tok, exact_rows, torch.device("cpu"), 16, max_batch_tokens=256, max_batch_seqs=16
    )
    exact_pairs = torch.stack([c_exact, r_exact], dim=1).tolist()
    for idx, exp_pair in zip(unique_idx, exact_pairs, strict=True):
        got_pair = ref_payload["train"][idx]
        assert got_pair == exp_pair, f"Reference log-prob mismatch at pair {idx}: {got_pair} vs {exp_pair}"

    # Verify resume succeeds cleanly with the sparse reference cache
    resumed = dpo_mod.main(common + ["--out", str(out_sched), "--resume", str(out_sched / "state.pt")])
    assert resumed["step"] == 2


def test_priority3_and_8_cplm_zero_d2h_sync_checkpointed_tile_nll_and_o1_decode_buffers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(8103)
    cfg = _tiny_moe_cfg(
        vocab_size=256,
        use_cplm_head=True,
        cplm_dim=32,
        cplm_use_induction=True,
        cplm_use_pmi_prior=True,
        cplm_use_uncertainty_gate=True,
        cplm_query_tile_size=16,
    )
    model = OrreryForCausalLM(cfg).float()
    assert model.cplm_head is not None
    head = model.cplm_head
    head.set_unigram_log_prior(torch.linspace(-0.5, 0.5, cfg.vocab_size))

    seq = torch.randint(3, cfg.vocab_size, (2, 385), dtype=torch.long)
    seq[:, 0] = 15
    seq[:, 192] = 15
    targets = seq[:, 1:].contiguous()
    h0 = (torch.randn(2, 385, cfg.hidden_size) * 0.4).requires_grad_(True)

    # 1. Prove ZERO `.item()` D2H synchronizations during forward_nll and forward_log_probs
    def _forbid_item(self_t: torch.Tensor) -> Any:
        raise AssertionError(f"Forbidden D2H Tensor.item() sync invoked on shape={tuple(self_t.shape)}")

    monkeypatch.setattr(torch.Tensor, "item", _forbid_item)
    nll_chk, _, _ = head.forward_nll(
        h0, seq, targets, model.lm_head.weight, bos_token_id=15, use_chunked=True
    )
    with torch.no_grad():
        lp_chk, _ = head.forward_log_probs(
            h0.detach(), seq, model.lm_head.weight, logits_to_keep=4, bos_token_id=15
        )
    monkeypatch.undo()
    assert nll_chk.shape == (2, 384) and lp_chk.shape == (2, 4, cfg.vocab_size)

    # 2. Measure saved-tensor bytes in autograd graph: checkpointed tiles (`use_chunked=True`) vs uncheckpointed (`use_chunked=False`)
    def _measure_saved_bytes_and_grads(use_chunked_flag: bool) -> tuple[int, torch.Tensor, dict[str, torch.Tensor]]:
        m_copy = copy.deepcopy(model)
        assert m_copy.cplm_head is not None
        h_in = h0.detach().clone().requires_grad_(True)
        saved_ptrs: dict[int, int] = {}

        def _pack(t: torch.Tensor) -> torch.Tensor:
            if t.is_floating_point() and not isinstance(t, nn.Parameter):
                saved_ptrs[t.data_ptr()] = int(t.numel() * t.element_size())
            return t

        def _unpack(t: torch.Tensor) -> torch.Tensor:
            return t

        with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
            out_nll, _, _ = m_copy.cplm_head.forward_nll(
                h_in, seq, targets, m_copy.lm_head.weight, bos_token_id=15, use_chunked=use_chunked_flag
            )
            loss = out_nll.mean()
        peak_saved_before_bwd = sum(saved_ptrs.values())
        loss.backward()
        assert h_in.grad is not None
        p_grads = {
            k: p.grad.detach().clone()
            for k, p in m_copy.named_parameters()
            if p.grad is not None
        }
        return peak_saved_before_bwd, h_in.grad.detach().clone(), p_grads

    saved_ckpt, h_grad_ckpt, p_grads_ckpt = _measure_saved_bytes_and_grads(True)
    saved_no_ckpt, h_grad_ref, p_grads_ref = _measure_saved_bytes_and_grads(False)

    assert saved_ckpt < saved_no_ckpt * 0.45, (
        f"Expected >55% reduction in retained CPLM tile saved-tensor bytes: ckpt={saved_ckpt} vs unckpt={saved_no_ckpt}"
    )
    assert float((h_grad_ckpt - h_grad_ref).abs().max().item()) < 1e-6
    for pname, g_ref in p_grads_ref.items():
        g_ck = p_grads_ckpt[pname]
        assert float((g_ck - g_ref).abs().max().item()) < 1e-6, f"Gradient drift on {pname}"

    # 3. Incremental cached decode parity + geometric O(log T) buffer growth across `<|file_sep|>`, crop, repeat, reorder
    model.eval()
    dec_seq = torch.randint(3, cfg.vocab_size, (2, 96), dtype=torch.long)
    dec_seq[:, 0] = 15
    dec_seq[0, 31] = 15
    dec_seq[1, 52] = 15
    dec_mask = torch.ones_like(dec_seq)
    dec_mask[0, :3] = 0  # left-padded row 0

    with torch.no_grad():
        full_out = model(input_ids=dec_seq, attention_mask=dec_mask, use_cache=False, packed_doc_mask=False).logits
        cache = OrreryCache()
        step_outs = [
            model(
                input_ids=dec_seq[:, :8],
                attention_mask=dec_mask[:, :8],
                past_key_values=cache,
                use_cache=True,
                packed_doc_mask=False,
            ).logits
        ]
        k_sym_storage_ptrs: set[int] = set()
        for t in range(8, dec_seq.shape[1]):
            res_t = model(
                input_ids=dec_seq[:, t : t + 1],
                attention_mask=dec_mask[:, t : t + 1],
                past_key_values=cache,
                use_cache=True,
                packed_doc_mask=False,
            )
            step_outs.append(res_t.logits)
            assert cache.cplm_k_sym is not None
            k_sym_storage_ptrs.add(cache.cplm_k_sym.untyped_storage().data_ptr())
        inc_out = torch.cat(step_outs, dim=1)
        assert float((full_out[:, 3:] - inc_out[:, 3:]).abs().max().item()) < 1e-4
        # Geometric x1.5 growth from 8 -> 96 tokens allocates <= 4 distinct storages instead of 88 torch.cat copies!
        assert len(k_sym_storage_ptrs) <= 4, f"Expected geometric O(log T) reallocs, got {len(k_sym_storage_ptrs)}"

        # Test crop -> continue decode parity
        cache.crop(40)
        after_crop = model(
            input_ids=dec_seq[:, 40:41],
            attention_mask=dec_mask[:, 40:41],
            past_key_values=cache,
            use_cache=True,
            packed_doc_mask=False,
        ).logits
        assert float((after_crop - full_out[:, 40:41]).abs().max().item()) < 1e-4


def test_o5_single_token_labelled_cached_forward_keeps_cplm_and_backbone_synchronized() -> None:
    torch.manual_seed(8105)
    cfg = _tiny_moe_cfg(
        use_cplm_head=True,
        cplm_dim=32,
        cplm_use_induction=True,
        cplm_use_uncertainty_gate=True,
        intra_doc_mask=False,
    )
    model = OrreryForCausalLM(cfg).float().eval()
    seq = torch.tensor([[15, 31, 32, 33, 31, 32, 33]], dtype=torch.long)

    with torch.no_grad():
        full_logits = model(input_ids=seq, use_cache=False).logits
        cache = OrreryCache()
        # 1. Prefill first 4 tokens
        _ = model(input_ids=seq[:, :4], past_key_values=cache, use_cache=True)
        assert cache.get_seq_length(0) == 4 and cache.cplm_ids is not None and cache.cplm_ids.shape[1] == 4

        # 2. Single-token labelled cached forward (`T == 1`, `labels is not None`, `return_logits` not True)
        mid_out = model(
            input_ids=seq[:, 4:5],
            labels=seq[:, 4:5],
            past_key_values=cache,
            use_cache=True,
        )
        assert mid_out.loss is not None and float(mid_out.loss.item()) == 0.0
        assert cache._seen_tokens == 5
        assert cache.get_seq_length(0) == 5
        assert cache.cplm_ids.shape[1] == 5, f"CPLM ids desynchronized: {cache.cplm_ids.shape[1]} != 5"
        assert cache.cplm_k_sym is not None and cache.cplm_k_sym.shape[1] == 5
        assert cache.cplm_k_ind is not None and cache.cplm_k_ind.shape[1] == 5

        # 3. Decode remaining tokens and compare with full uncached forward
        tail1 = model(input_ids=seq[:, 5:6], past_key_values=cache, use_cache=True).logits
        tail2 = model(input_ids=seq[:, 6:7], past_key_values=cache, use_cache=True).logits
        assert float((tail1 - full_logits[:, 5:6]).abs().max().item()) < 1e-5
        assert float((tail2 - full_logits[:, 6:7]).abs().max().item()) < 1e-5


def test_o6_incremental_mask_preserves_left_padded_kv_validity_across_cache_ops() -> None:
    torch.manual_seed(8106)
    cfg = _tiny_moe_cfg(
        use_cplm_head=True,
        cplm_dim=32,
        cplm_use_induction=True,
        cplm_use_uncertainty_gate=True,
        intra_doc_mask=False,
    )
    model = OrreryForCausalLM(cfg).float().eval()
    # Left-padded row 0 (`[0, 0, 1, 1]`), unpadded row 1 (`[1, 1, 1, 1]`)
    # Put non-zero garbage tokens in padded slots `[99, 98]` so resurrecting padded keys changes attention sharply!
    prefill_ids = torch.tensor([[99, 98, 15, 42], [15, 50, 51, 52]], dtype=torch.long)
    prefill_mask = torch.tensor([[0, 0, 1, 1], [1, 1, 1, 1]], dtype=torch.long)
    step1_ids = torch.tensor([[43], [50]], dtype=torch.long)
    step1_inc_mask = torch.tensor([[1], [1]], dtype=torch.long)
    step2_ids = torch.tensor([[42], [51]], dtype=torch.long)
    step2_inc_mask = torch.tensor([[1], [1]], dtype=torch.long)

    full_ids = torch.cat([prefill_ids, step1_ids, step2_ids], dim=1)
    full_mask = torch.cat([prefill_mask, step1_inc_mask, step2_inc_mask], dim=1)
    unpadded_row0 = torch.tensor([[15, 42, 43, 42]], dtype=torch.long)

    with torch.no_grad():
        ref_full = model(input_ids=full_ids, attention_mask=full_mask, use_cache=False).logits
        ref_unpad0 = model(input_ids=unpadded_row0, use_cache=False).logits

        cache = OrreryCache()
        _ = model(input_ids=prefill_ids, attention_mask=prefill_mask, past_key_values=cache, use_cache=True)
        assert cache.kv_valid_mask is not None
        assert cache.kv_valid_mask.tolist() == [[False, False, True, True], [True, True, True, True]]

        # Decode step 1 with abbreviated `[B, 1]` mask `[[1], [1]]`
        out1 = model(input_ids=step1_ids, attention_mask=step1_inc_mask, past_key_values=cache, use_cache=True).logits
        assert cache.kv_valid_mask.tolist() == [[False, False, True, True, True], [True, True, True, True, True]]
        assert float((out1 - ref_full[:, 4:5]).abs().max().item()) < 1e-5
        assert float((out1[0] - ref_unpad0[0, 2:3]).abs().max().item()) < 1e-5

        # Decode step 2 omitting attention_mask (`None`) -> still preserves historical padding validity!
        out2 = model(input_ids=step2_ids, past_key_values=cache, use_cache=True).logits
        assert float((out2 - ref_full[:, 5:6]).abs().max().item()) < 1e-5
        assert float((out2[0] - ref_unpad0[0, 3:4]).abs().max().item()) < 1e-5

        # Verify crop, batch_repeat_interleave, reorder_cache, and reset preserve/clear kv_valid_mask
        cache.crop(5)
        assert cache.kv_valid_mask.shape == (2, 5)
        cache.batch_repeat_interleave(2)
        assert cache.kv_valid_mask.shape == (4, 5)
        cache.reorder_cache(torch.LongTensor([2, 0]))
        assert cache.kv_valid_mask.shape == (2, 5)
        assert cache.kv_valid_mask[0].tolist() == [True, True, True, True, True]
        assert cache.kv_valid_mask[1].tolist() == [False, False, True, True, True]
        cache.reset()
        assert cache.kv_valid_mask is None


def test_o8_engram_unified_masked_token_history_across_chunk_splits() -> None:
    torch.manual_seed(8108)
    cfg = _tiny_moe_cfg(
        use_engram=True,
        engram_num_buckets=512,
        engram_dim=32,
        engram_num_heads=4,
        engram_conv_kernel=4,
        engram_device="cpu",
        intra_doc_mask=False,
    )
    model = OrreryForCausalLM(cfg).float().eval()
    assert model.model.engram is not None
    engram = model.model.engram
    with torch.no_grad():
        engram.gate_bias.fill_(2.0)
        engram.short_conv.conv.weight.fill_(0.6)

    # Sequence `[A, masked, B, C]` where middle token is masked (`[1, 0, 1, 1]`)
    ids = torch.tensor([[21, 99, 22, 23]], dtype=torch.long)
    mask = torch.tensor([[1, 0, 1, 1]], dtype=torch.long)
    h = torch.randn(1, 4, cfg.hidden_size)

    with torch.no_grad():
        c_full = OrreryCache()
        out_full = engram(ids, h, cache=c_full, use_cache=True, attention_mask=mask)

        # Three/four single-token cached calls
        c_step = OrreryCache()
        step_outs = [
            engram(ids[:, i : i + 1], h[:, i : i + 1], cache=c_step, use_cache=True, attention_mask=mask[:, i : i + 1])
            for i in range(4)
        ]
        out_step = torch.cat(step_outs, dim=1)

        # Mixed 2-token + 2-token cached calls
        c_half = OrreryCache()
        out_half = torch.cat(
            [
                engram(ids[:, :2], h[:, :2], cache=c_half, use_cache=True, attention_mask=mask[:, :2]),
                engram(ids[:, 2:], h[:, 2:], cache=c_half, use_cache=True, attention_mask=mask[:, 2:]),
            ],
            dim=1,
        )

    assert float((out_full - out_step).abs().max().item()) < 1e-6
    assert float((out_full - out_half).abs().max().item()) < 1e-6
    assert c_full.engram_last_tokens is not None and c_step.engram_last_tokens is not None
    assert torch.equal(c_full.engram_last_tokens, c_step.engram_last_tokens)
    assert torch.equal(c_full.engram_last_tokens, torch.tensor([[22, 23]], dtype=torch.long))
    assert c_full.engram_conv_state is not None and c_step.engram_conv_state is not None
    # Conv state holds projected FP32 activations (|v| ~ 1e-3); a T=4 vs T=1 matmul differs only by FP32 rounding
    # (~7e-10).  The masked-history bug this guards against shifts whole rows (error ~1e-3), so 1e-8 is decisive.
    assert float((c_full.engram_conv_state - c_step.engram_conv_state).abs().max().item()) < 1e-8

    # Verify autograd flows cleanly across the masked token from B's conv output back to A's hidden state!
    h_grad = h.clone().requires_grad_(True)
    out_g = engram(ids, h_grad, attention_mask=mask)
    out_g[:, 2, :].square().sum().backward()
    assert h_grad.grad is not None
    assert float(h_grad.grad[:, 0, :].abs().sum().item()) > 0.0
    assert float(h_grad.grad[:, 1, :].abs().max().item()) == 0.0


def test_o9_narrow_kv_fp8_guard_checks_fused_qkv_split_dimensions() -> None:
    # Narrow KV: Q=2048, K=256, V=256 -> fused qkv_proj has out_features=2560 >= 1024, but split K/V=256 < 1024!
    cfg_narrow = _tiny_moe_cfg(
        hidden_size=2048,
        intermediate_size=2048,
        shared_expert_intermediate_size=2048,
        num_trunk_layers=1,
        trunk_layer_types=["gqa"],
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=128,
        num_experts=1,
        num_experts_per_tok=1,
        use_aux_loss_free_router=False,
    )
    with torch.device("meta"):
        m_narrow = OrreryForCausalLM(cfg_narrow)
    m_narrow.fuse_projections()
    qkv_narrow = m_narrow.model.trunk[0].mixer.qkv_proj
    assert qkv_narrow.out_features == 2560
    assert is_ocp_fp8_eligible_linear(qkv_narrow, "model.trunk.0.mixer.qkv_proj", skip_narrow_kv=False) is True
    assert is_ocp_fp8_eligible_linear(qkv_narrow, "model.trunk.0.mixer.qkv_proj", skip_narrow_kv=True) is False

    # Wide KV: Q=2048, K=1024, V=1024 -> all split dimensions >= 1024 -> remains eligible!
    cfg_wide = _tiny_moe_cfg(
        hidden_size=2048,
        intermediate_size=2048,
        shared_expert_intermediate_size=2048,
        num_trunk_layers=1,
        trunk_layer_types=["gqa"],
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=128,
        num_experts=1,
        num_experts_per_tok=1,
        use_aux_loss_free_router=False,
    )
    with torch.device("meta"):
        m_wide = OrreryForCausalLM(cfg_wide)
    m_wide.fuse_projections()
    qkv_wide = m_wide.model.trunk[0].mixer.qkv_proj
    assert is_ocp_fp8_eligible_linear(qkv_wide, "model.trunk.0.mixer.qkv_proj", skip_narrow_kv=True) is True


def test_o11_cplm_pmi_prior_rejects_nonfinite_populates_from_shards_and_preserves_on_resume(
    tmp_path: Path,
) -> None:
    cfg = _tiny_moe_cfg(use_cplm_head=True, cplm_dim=16, cplm_use_pmi_prior=True)
    head = CPLMPointerHead(cfg).float()

    for bad_val in (float("-inf"), float("inf"), float("nan")):
        bad = torch.zeros(cfg.vocab_size)
        bad[7] = bad_val
        with pytest.raises(ValueError, match="non-finite"):
            head.set_unigram_log_prior(bad)

    # Zero-count tokens are Laplace-smoothed cleanly without -inf
    counts = torch.zeros(cfg.vocab_size)
    counts[42] = 500.0
    head.set_unigram_counts(counts, smoothing=1.0)
    assert torch.isfinite(head.unigram_log_prior).all()
    assert float(head.unigram_log_prior[42].item()) > float(head.unigram_log_prior[0].item())

    # End-to-end train_lm.py: fresh `--use-cplm-head --use-cplm-pmi-prior` populates unigram_log_prior from train.bin!
    tok_dir = tiny_tokenizer_dir()
    shard_dir = tmp_path / "shards"
    rng = np.random.default_rng(11)
    tokens = rng.integers(20, 120, size=(64, 64), dtype=np.uint16)
    tokens[:, 0] = 1
    tokens[:, 1:16] = 77  # make token 77 heavily dominant in the shard
    _write_synthetic_shard_dir(shard_dir, tok_dir, tokens, vocab_size=512, doc_start_id=1)

    out_fresh = tmp_path / "run_fresh_pmi"
    train_lm_mod.main(
        [
            "--preset", "tiny",
            "--hidden-size", "64",
            "--intermediate-size", "128",
            "--num-attention-heads", "4",
            "--num-key-value-heads", "2",
            "--trunk-layers", "2",
            "--prelude-layers", "0",
            "--coda-layers", "0",
            "--trunk-types", "gqa,gqa",
            "--engram-mode", "off",
            "--intra-doc-mask",
            "--use-cplm-head",
            "--cplm-dim", "16",
            "--use-cplm-pmi-prior",
            "--use-cplm-uncertainty-gate",
            "--data-dir", str(shard_dir),
            "--tokenizer-dir", str(tok_dir),
            "--allow-legacy-tokenizer",
            "--seq-len", "32",
            "--batch-size", "1",
            "--grad-accum", "1",
            "--steps", "1",
            "--eval-every", "10",
            "--save-every-minutes", "0",
            "--device", "cpu",
            "--out", str(out_fresh),
            "--release-name", "rel",
        ]
    )
    saved_fresh = OrreryForCausalLM.from_pretrained(out_fresh / "rel", local_files_only=True)
    assert saved_fresh.cplm_head is not None and saved_fresh.cplm_head.use_pmi_prior
    fresh_prior = saved_fresh.cplm_head.unigram_log_prior.detach().clone()
    assert bool((fresh_prior != 0.0).any().item())
    assert int(fresh_prior.argmax().item()) == 77

    # Resume that checkpoint onto a DIFFERENT shard distribution and upgrade `--use-cplm-support-tilt` WITHOUT
    # passing `--use-cplm-pmi-prior` -> existing checkpoint PMI prior must be preserved intact!
    shard_dir2 = tmp_path / "shards2"
    tokens2 = rng.integers(20, 120, size=(64, 64), dtype=np.uint16)
    tokens2[:, 0] = 1
    tokens2[:, 1:16] = 99
    # --resume uses the release's own tokenizer.json, so the new shard manifest must hash that file.
    _write_synthetic_shard_dir(shard_dir2, out_fresh / "rel", tokens2, vocab_size=512, doc_start_id=1)
    out_res = tmp_path / "run_resumed_pmi"
    train_lm_mod.main(
        [
            "--resume", str(out_fresh / "rel"),
            "--tokenizer-dir", str(out_fresh / "rel"),
            "--use-cplm-support-tilt",
            "--tune", "cplm-head",
            "--data-dir", str(shard_dir2),
            "--seq-len", "32",
            "--batch-size", "1",
            "--grad-accum", "1",
            "--steps", "1",
            "--eval-every", "10",
            "--save-every-minutes", "0",
            "--device", "cpu",
            "--out", str(out_res),
            "--release-name", "rel",
        ]
    )
    saved_res = OrreryForCausalLM.from_pretrained(out_res / "rel", local_files_only=True)
    assert saved_res.cplm_head is not None
    assert saved_res.cplm_head.use_pmi_prior is True
    assert saved_res.cplm_head.use_support_tilt is True
    torch.testing.assert_close(saved_res.cplm_head.unigram_log_prior, fresh_prior, atol=1e-6, rtol=0.0)


def test_o12_average_checkpoints_catches_post_cast_fp16_overflow(tmp_path: Path) -> None:
    tok_dir = tiny_tokenizer_dir()
    cfg = _tiny_moe_cfg(vocab_size=512, num_experts=1, num_experts_per_tok=1, use_aux_loss_free_router=False)
    ck0, ck1 = tmp_path / "ck0", tmp_path / "ck1"
    for idx, val, d in ((0, 0.0, ck0), (1, 60000.0, ck1)):
        m = OrreryForCausalLM(cfg).to(torch.float16)
        with torch.no_grad():
            for p in m.parameters():
                p.zero_()
            m.model.trunk[0].mixer.o_proj.weight[0, 0] = torch.tensor(val, dtype=torch.float16)
        m.save_pretrained(d, safe_serialization=True)
        for f in tok_dir.iterdir():
            if f.is_file():
                (d / f.name).write_bytes(f.read_bytes())

    # Extrapolation [-0.25, 1.25] on [0, 60000] = 75000.0 (finite in FP64, overflows FP16 max 65504 to +inf!)
    with pytest.raises(AverageError, match="overflowed to non finite"):
        average_checkpoints([ck0, ck1], tmp_path / "out_overflow", mode="extra-merge", extrapolate_alpha=0.25)


def test_o13_cplm_forward_log_probs_extreme_negative_copy_logspace_no_underflow() -> None:
    torch.manual_seed(8113)
    cfg = _tiny_moe_cfg(
        vocab_size=64,
        use_cplm_head=True,
        cplm_dim=16,
        cplm_use_induction=True,
        cplm_use_uncertainty_gate=True,
    )
    head = CPLMPointerHead(cfg).float()
    with torch.no_grad():
        # Force base-LM logits to make token 10 have log_p_lm ~ 0 and token 25 have log_p_lm = -150.0,
        # while pointer copy gate has log_w_sym = -110.0 pointing deterministically at token 25!
        head.w_copy_sym.zero_()
        head.w_copy_ind.zero_()
        head.router_gate_prior.zero_()
        head.router_gate_fc1.weight.zero_()
        head.router_gate_fc1.bias.zero_()
        head.router_gate_fc2.weight.zero_()
        head.copy_sym_bias.fill_(-110.0)
        head.copy_ind_bias.fill_(-200.0)
        head.sink_sym_bias.fill_(-50.0)

    lm_w = torch.zeros((64, cfg.hidden_size), dtype=torch.float32)
    lm_w[10, 0] = 150.0  # lse_c ~ 150.0, so token 25 (logit 0) has base log_p = -150.0
    h = torch.zeros((1, 3, cfg.hidden_size), dtype=torch.float32)
    h[0, :, 0] = 1.0
    ids = torch.tensor([[25, 25, 10]], dtype=torch.long)

    with torch.no_grad():
        lp, _ = head.forward_log_probs(h, ids, lm_w, bos_token_id=15)
        nll, _, _ = head.forward_nll(h, ids, torch.tensor([[25, 25]], dtype=torch.long), lm_w, bos_token_id=15)

    # Without O13 log-space scatter, exp(-110) == 0.0f in FP32 so lp[0, 1, 25] collapsed to -150.0!
    got_lp_25 = float(lp[0, 1, 25].item())
    got_nll_25 = -float(nll[0, 1].item())
    assert got_lp_25 > -115.0, f"Copy log-mass underflowed in FP32 exp(): got {got_lp_25} (expected ~-110)"
    assert abs(got_lp_25 - got_nll_25) < 1e-4, f"forward_log_probs ({got_lp_25}) != -forward_nll ({got_nll_25})"

    # Competing two-token +150.0 / +149.5 logit spikes: verify zero FP32 cancellation error!
    lm_w_comp = torch.zeros((64, cfg.hidden_size), dtype=torch.float32)
    lm_w_comp[10, 0] = 150.0
    lm_w_comp[11, 0] = 149.5
    with torch.no_grad():
        lp_c, _ = head.forward_log_probs(h, ids, lm_w_comp, bos_token_id=15)
        nll_c, _, _ = head.forward_nll(h, ids, torch.tensor([[10, 11]], dtype=torch.long), lm_w_comp, bos_token_id=15)
    simplex_err = float((lp_c.exp().sum(dim=-1) - 1.0).abs().max().item())
    nll_gather_err = float(
        (nll_c - (-lp_c[:, :-1, :].gather(-1, torch.tensor([[[10], [11]]], dtype=torch.long)).squeeze(-1))).abs().max().item()
    )
    assert simplex_err < 2e-6, f"Competing +150/+149.5 simplex err too high: {simplex_err}"
    assert nll_gather_err < 1e-6, f"Competing +150/+149.5 nll vs gather err too high: {nll_gather_err}"


def test_o15_muon_sr_bf16_saturates_at_max_finite_bf16_matching_triton() -> None:
    def _bits_to_f32(patterns: list[int]) -> torch.Tensor:
        signed = [p - (1 << 32) if p >= (1 << 31) else p for p in patterns]
        return torch.tensor(signed, dtype=torch.int32).view(torch.float32)

    # Repeat 0x7F7FFFFF and 0xFF7FFFFF 2048 times so high noise values (>= 1) are guaranteed to occur
    src = _bits_to_f32([0x7F7FFFFF, 0xFF7FFFFF] * 2048)
    dst = torch.empty_like(src, dtype=torch.bfloat16)
    gen = torch.Generator().manual_seed(2026)
    store_state_(dst, src, gen)

    assert torch.isfinite(dst).all(), "Eager SR-BF16 overflowed finite float32 near 0x7f7fffff to +/-inf!"
    max_bf16 = float(torch.finfo(torch.bfloat16).max)
    assert torch.all(dst[0::2].float() == max_bf16)
    assert torch.all(dst[1::2].float() == -max_bf16)

    # Non-finite NaN and +/-inf inputs still pass through untouched
    nf_src = _bits_to_f32([0x7F800000, 0xFF800000, 0x7FC00001, 0x7F800001])
    nf_dst = torch.empty_like(nf_src, dtype=torch.bfloat16)
    store_state_(nf_dst, nf_src, gen)
    assert torch.isinf(nf_dst[0]) and nf_dst[0] > 0
    assert torch.isinf(nf_dst[1]) and nf_dst[1] < 0
    assert torch.isnan(nf_dst[2]) and torch.isnan(nf_dst[3])


def test_o7_and_o14_neural_map_reexport_identity_and_pointer_dominated_first_top1(tmp_path: Path) -> None:
    inf_mod = _load_module("nm_inference_w8b", "orrery-zero/ops/neural_map/inference.py")
    from tokenizers import Tokenizer, models, pre_tokenizers

    # 1. O14: pointer-dominated final prediction never leads any trunk residual stream -> first_top1 == -1 (None in JSON)
    rank_matrix = np.array([[4, 0], [3, 0], [2, 0]], dtype=np.int32)
    first, stable = inf_mod.first_top1(rank_matrix)
    assert first.tolist() == [-1, 0] and stable.tolist() == [-1, 0]

    vocab = {f"t{i}": i for i in range(64)}
    vocab["<|file_sep|>"] = 5
    del vocab["t5"]
    tok = Tokenizer(models.WordLevel(vocab, unk_token="t3"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.add_special_tokens(["<|file_sep|>"])

    cfg = _tiny_moe_cfg(
        vocab_size=64,
        bos_token_id=5,
        num_experts=1,
        num_experts_per_tok=1,
        use_aux_loss_free_router=False,
        use_cplm_head=True,
        cplm_dim=16,
        cplm_use_induction=True,
        cplm_use_uncertainty_gate=True,
    )
    m1 = OrreryForCausalLM(cfg).float().eval()
    with torch.no_grad():
        # Make trunk strongly prefer token 12 everywhere, while CPLM symbol pointer strongly copies token 20!
        m1.lm_head.weight.zero_()
        for blk in m1.model.trunk:
            blk.mixer.o_proj.weight.zero_()
            blk.ffn.ffn.down_proj.weight.zero_()
        m1.model.embed_tokens.weight.zero_()
        m1.model.embed_tokens.weight[:, 0] = 1.0
        m1.lm_head.weight[12, 0] = 8.0  # trunk top-1 is ALWAYS token 12!
        assert m1.cplm_head is not None
        m1.cplm_head.copy_sym_bias.fill_(12.0)  # pointer gate ~ 1.0!
        m1.cplm_head.sink_sym_bias.fill_(-12.0)
        m1.cplm_head.copy_ind_bias.fill_(-12.0)

    exports_dir = tmp_path / "exports"
    hf_dir = exports_dir / "same-name" / "hf"
    hf_dir.mkdir(parents=True)
    m1.save_pretrained(str(hf_dir))
    tok.save(str(hf_dir / "tokenizer.json"))

    eng = inf_mod.PromptEngine(exports_dir, precision="fp32", idle_unload_s=0)
    meta1 = eng.run("same-name", "<|file_sep|> t20 t20", max_new_tokens=0)
    # Position 2 (history <|file_sep|>, t20, t20): copy mass on t20 strictly dominates the BOS/file_sep slot.
    info_pos1 = eng.token_info(meta1["run_id"], 2)
    # Trunk top-1 at every stream is token 12, while final CPLM output is copied token 20!
    assert all(st["top"][0]["id"] == 12 for st in info_pos1["lens"])
    assert info_pos1["final"]["id"] == 20
    assert info_pos1["final"]["first_top1_stream"] is None
    assert info_pos1["final"]["stable_top1_stream"] is None
    assert info_pos1["final"]["cplm_override"] is True

    # 2. O7: Re-export under the EXACT SAME checkpoint name (`same-name`), changing weights & nanosecond mtime
    m2 = copy.deepcopy(m1)
    with torch.no_grad():
        assert m2.cplm_head is not None
        m2.cplm_head.copy_sym_bias.fill_(-20.0)  # disable pointer -> trunk token 12 now wins!
    m2.save_pretrained(str(hf_dir))
    w_file = hf_dir / "model.safetensors"
    st_now = w_file.stat()
    # Bump mtime by +1000 nanoseconds WITHIN THE SAME UTC SECOND to prove sub-second mtime_ns reload!
    same_sec_ns = (st_now.st_mtime_ns // 1_000_000_000) * 1_000_000_000 + ((st_now.st_mtime_ns % 1_000_000_000) + 1000) % 1_000_000_000
    if same_sec_ns == st_now.st_mtime_ns:
        same_sec_ns += 1000
    os.utime(w_file, ns=(st_now.st_atime_ns, same_sec_ns))

    meta2 = eng.run("same-name", "<|file_sep|> t20 t20", max_new_tokens=0)
    info2 = eng.token_info(meta2["run_id"], 2)
    assert info2["final"]["id"] == 12, "PromptEngine reused stale in-memory model after sub-second re-export!"
    eng.unload()


def test_daybreak_8_export_gguf_rejects_weight_map_path_traversal_and_escaping_symlinks(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "ckpt"
    outside_dir = tmp_path / "outside"
    sub_dir = ckpt_dir / "sub"
    ckpt_dir.mkdir()
    outside_dir.mkdir()
    sub_dir.mkdir()

    dummy_st = {"model.norm.weight": torch.ones(16)}
    save_file(dummy_st, str(outside_dir / "secret.safetensors"))
    save_file(dummy_st, str(sub_dir / "nested.safetensors"))
    save_file(dummy_st, str(ckpt_dir / "good.safetensors"))

    bad_names = [
        "../outside/secret.safetensors",
        "..\\outside\\secret.safetensors",
        str((outside_dir / "secret.safetensors").resolve()),
        "sub/nested.safetensors",
        "sub\\nested.safetensors",
        "good.safetensors:ads",
        "",
    ]
    for bad_shard in bad_names:
        (ckpt_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": {"model.norm.weight": bad_shard}}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError):
            _CheckpointTensorStore(ckpt_dir)

    # Test symlink escaping outside ckpt_dir if OS permits symlink creation
    esc_link = ckpt_dir / "escaped.safetensors"
    symlink_ok = False
    try:
        esc_link.symlink_to(outside_dir / "secret.safetensors")
        symlink_ok = True
    except OSError:
        symlink_ok = False
    if symlink_ok:
        (ckpt_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": {"model.norm.weight": "escaped.safetensors"}}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match=r"outside checkpoint root|Refusing symlink/reparse shard"):
            _CheckpointTensorStore(ckpt_dir)
        esc_link.unlink()

    # Valid direct shard inside ckpt_dir succeeds cleanly
    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {"model.norm.weight": "good.safetensors"}}),
        encoding="utf-8",
    )
    store = _CheckpointTensorStore(ckpt_dir)
    try:
        assert "model.norm.weight" in store
    finally:
        store.close()


def test_daybreak_9_label_survey_server_enforces_loopback_host_allowlist(tmp_path: Path) -> None:
    lss = _load_module("label_survey_server_w8b", "orrery-zero/ops/neural_map/tools/label_survey_server.py")
    app_dir = tmp_path / "app"
    snap_dir = tmp_path / "snap"
    vendor_dir = tmp_path / "vendor"
    overlays_dir = tmp_path / "overlays"
    for d in (app_dir, snap_dir, vendor_dir, overlays_dir):
        d.mkdir()
    (app_dir / "index.html").write_text("<!doctype html><title>ok</title>", encoding="utf-8")
    entries = [{"id": "s1", "step": 10, "global_tokens": 1024}]

    srv = lss.ThreadingHTTPServer(
        ("127.0.0.1", 0),
        lss.make_handler(app_dir, snap_dir, vendor_dir, overlays_dir, entries),
    )
    port = int(srv.server_address[1])
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        for good_host in (f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}", "127.0.0.1", "LOCALHOST"):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.putrequest("GET", "/api/snapshots", skip_host=True)
            conn.putheader("Host", good_host)
            conn.endheaders()
            resp = conn.getresponse()
            _ = resp.read()
            conn.close()
            assert resp.status == 200, f"Expected 200 for allowed loopback Host={good_host!r}, got {resp.status}"

        for evil_host in (
            f"rebind.attacker.example:{port}",
            "rebind.attacker.example",
            f"127.0.0.1.attacker.example:{port}",
            f"localhost.attacker.example:{port}",
            f"127.0.0.1:{port + 1}",
            "",
        ):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.putrequest("GET", "/api/snapshots", skip_host=True)
            conn.putheader("Host", evil_host)
            conn.endheaders()
            resp = conn.getresponse()
            _ = resp.read()
            conn.close()
            assert resp.status == 403, f"Expected 403 for DNS-rebinding Host={evil_host!r}, got {resp.status}"

        # Duplicate Host headers must also fail closed with 403
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.putrequest("GET", "/api/snapshots", skip_host=True)
        conn.putheader("Host", f"127.0.0.1:{port}")
        conn.putheader("Host", f"evil.example:{port}")
        conn.endheaders()
        resp = conn.getresponse()
        _ = resp.read()
        conn.close()
        assert resp.status == 403
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=3)


def test_breakthrough_2_and_3_cplm_support_tilt_and_novel_lexical_mem_gates_and_gguf_sidecar(
    tmp_path: Path,
) -> None:
    # 1. Fail-closed AST gate: CPLMPointerHead never uses a post-mixture vocabulary log_softmax
    src_code = inspect.getsource(CPLMPointerHead)
    tree = ast.parse(src_code)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "log_softmax":
            # Only allowed on 2/3-way gate stack or `[sc, sk]` pointer key+sink scores, NEVER on `lp_*` or `logits_c`
            arg_src = ast.unparse(node.args[0]) if node.args else ""
            assert "logits_c" not in arg_src and "lp_" not in arg_src, f"Forbidden vocab log_softmax: {arg_src}"

    # 2. Exact +13 parameter count & step-0 exact 0.0 identity vs baseline W1
    torch.manual_seed(8116)
    cfg_w1 = _tiny_moe_cfg(
        vocab_size=512,
        use_cplm_head=True,
        cplm_dim=32,
        cplm_use_induction=True,
        cplm_use_pmi_prior=True,
        cplm_use_uncertainty_gate=True,
        cplm_query_tile_size=6,
        logit_softcap=0.0,
    )
    torch.manual_seed(8116)
    m_w1 = OrreryForCausalLM(cfg_w1).float().eval()

    cfg_b1 = _tiny_moe_cfg(
        **{
            **cfg_w1.to_dict(),
            "cplm_use_support_tilt": True,
        }
    )
    torch.manual_seed(8116)
    m_b1 = OrreryForCausalLM(cfg_b1).float().eval()

    w1_params = sum(p.numel() for p in m_w1.parameters())
    b1_params = sum(p.numel() for p in m_b1.parameters())
    assert b1_params - w1_params == 13, f"Expected +13 params for cplm_use_support_tilt, got +{b1_params - w1_params}"

    b_start = 9
    seq = torch.tensor(
        [[15, 20, 21, 22, 20, 21, 23, 24, 2, 15, 50, 51, 52, 50, 51, 55, 50, 51, 56]],
        dtype=torch.long,
    )
    with torch.no_grad():
        lp_w1 = m_w1(input_ids=seq, packed_doc_mask=True).logits
        lp_b1_zero = m_b1(input_ids=seq, packed_doc_mask=True).logits
        assert float((lp_w1 - lp_b1_zero).abs().max().item()) == 0.0, "Zero-init support tilt drifted from W1 at step 0!"

    # 3. B2 fixed-weight repeated-token invariance (`cplm_use_support_tilt=False, cplm_use_novel_lexical_mem=True`)
    cfg_b2 = _tiny_moe_cfg(
        **{
            **cfg_w1.to_dict(),
            "cplm_use_support_tilt": False,
            "cplm_use_novel_lexical_mem": True,
            "cplm_lexical_top_k": 8,
        }
    )
    torch.manual_seed(8116)
    m_b2 = OrreryForCausalLM(cfg_b2).float().eval()
    assert m_b2.cplm_head is not None
    train_corpus = torch.tensor(
        [[15, 50, 51, 55, 50, 51, 55, 50, 51, 56, 50, 51, 56, 15, 20, 21, 90, 20, 21, 90]],
        dtype=torch.long,
    )
    lex_stats = m_b2.cplm_head.build_and_set_lexical_memory(train_corpus, bos_token_id=15, min_count=2)
    assert lex_stats["stored_entries"] > 0
    with torch.no_grad():
        assert m_b2.cplm_head.novel_lex_gate_proj is not None
        m_b2.cplm_head.novel_lex_gate_proj.bias.fill_(2.5)  # make lexical memory strongly active!
        lp_b2 = m_b2(input_ids=seq, packed_doc_mask=True).logits
        # Simplex sum == 1.0
        assert float((lp_b2.exp().sum(dim=-1) - 1.0).abs().max().item()) < 2e-6
        # At every position t inside Doc B (t >= b_start), every already-seen token v in S_t must have 0.0 diff vs W1!
        for t in range(b_start, seq.shape[1]):
            seen_ids = sorted(set(seq[0, b_start : t + 1].tolist()))
            rep_diff = float((lp_b2[0, t, seen_ids] - lp_w1[0, t, seen_ids]).abs().max().item())
            assert rep_diff == 0.0, f"B2 lexical memory altered repeated-token probability at t={t}: diff={rep_diff}"

    # 4. B3 (`cplm_use_support_tilt=True` + `cplm_use_novel_lexical_mem=True`) with active non-zero weights:
    #    simplex < 2e-6 (including +/-200 spikes), fast NLL vs full gather forward+backward parity < 1e-5,
    #    `<|file_sep|>` cross-doc isolation == 0.0, 1-step future causality == 0.0, and GGUF sidecar export!
    cfg_b3 = _tiny_moe_cfg(
        **{
            **cfg_w1.to_dict(),
            "cplm_use_support_tilt": True,
            "cplm_use_novel_lexical_mem": True,
            "cplm_lexical_top_k": 8,
        }
    )
    m_b3 = OrreryForCausalLM(cfg_b3).float().eval()
    assert m_b3.cplm_head is not None
    head_b3 = m_b3.cplm_head
    head_b3.set_unigram_log_prior(torch.linspace(-0.7, 0.7, cfg_b3.vocab_size))
    head_b3.build_and_set_lexical_memory(train_corpus, bos_token_id=15, min_count=2)
    with torch.no_grad():
        assert head_b3.support_tilt_proj is not None and head_b3.novel_lex_gate_proj is not None
        head_b3.support_tilt_proj.weight.normal_(0.0, 0.4)
        head_b3.support_tilt_proj.bias.fill_(0.45)
        head_b3.novel_lex_gate_proj.weight.normal_(0.0, 0.35)
        head_b3.novel_lex_gate_proj.bias.fill_(2.0)
        # Include +/-200 logit spike stress on token 77
        head_b3.lm_delta_bias[77] = 180.0
        head_b3.lm_delta_bias[78] = -180.0

    with torch.no_grad():
        lp_b3 = m_b3(input_ids=seq, packed_doc_mask=True).logits
        simplex_err = float((lp_b3.exp().sum(dim=-1) - 1.0).abs().max().item())
        assert simplex_err < 2e-6, f"B3 simplex error exceeded 2e-6 under +/-180 spike: {simplex_err}"

        # `<|file_sep|>` cross-doc isolation == 0.0 on CPLMPointerHead (and < 1e-5 end-to-end)
        h_trunk = m_b3.model(input_ids=seq, packed_doc_mask=True).last_hidden_state
        seq_mut_doc0 = seq.clone()
        seq_mut_doc0[0, 1:b_start] = torch.tensor([50, 51, 55, 50, 51, 56, 77, 2])
        h_mut_doc0 = h_trunk.clone()
        h_mut_doc0[:, :b_start, :] = torch.randn_like(h_mut_doc0[:, :b_start, :]) * 4.0
        lp_h1, g_h1 = head_b3.forward_log_probs(h_trunk, seq, m_b3.lm_head.weight, bos_token_id=15)
        lp_h2, g_h2 = head_b3.forward_log_probs(h_mut_doc0, seq_mut_doc0, m_b3.lm_head.weight, bos_token_id=15)
        assert float((lp_h1[:, b_start:] - lp_h2[:, b_start:]).abs().max().item()) == 0.0
        assert float((g_h1[:, b_start:] - g_h2[:, b_start:]).abs().max().item()) == 0.0

        # 1-step future causality == 0.0 on CPLMPointerHead
        seq_fut = seq.clone()
        seq_fut[0, 15:] = torch.tensor([91, 92, 93, 94])
        h_fut = h_trunk.clone()
        h_fut[:, 15:, :] = torch.randn_like(h_fut[:, 15:, :]) * 4.0
        lp_fut, _ = head_b3.forward_log_probs(h_fut, seq_fut, m_b3.lm_head.weight, bos_token_id=15)
        assert float((lp_h1[:, :15] - lp_fut[:, :15]).abs().max().item()) == 0.0

    # Fast target-NLL vs full `[B, T, V]` gather-NLL forward + backward gradient parity!
    head_b3.lm_delta_bias.data.clamp_(-5.0, 5.0)
    m_b3_ref = copy.deepcopy(m_b3)
    assert m_b3_ref.cplm_head is not None
    shift_y = seq[:, 1:].contiguous()

    h_fast = h_trunk.detach().clone().requires_grad_(True)
    h_ref = h_trunk.detach().clone().requires_grad_(True)
    nll_fast, z_fast, g_fast = head_b3.forward_nll(
        h_fast, seq, shift_y, m_b3.lm_head.weight, bos_token_id=15, chunk_size=5, compute_z_loss=True
    )
    lp_full_ref, g_full_ref = m_b3_ref.cplm_head.forward_log_probs(
        h_ref, seq, m_b3_ref.lm_head.weight, bos_token_id=15
    )
    nll_gather_ref = -lp_full_ref[:, :-1, :].gather(-1, shift_y.unsqueeze(-1)).squeeze(-1)
    assert float((nll_fast - nll_gather_ref).abs().max().item()) < 1e-5
    assert float((g_fast - g_full_ref[:, :-1]).abs().max().item()) < 1e-5
    assert z_fast is not None and torch.isfinite(z_fast)

    nll_fast.mean().backward()
    nll_gather_ref.mean().backward()
    assert h_fast.grad is not None and h_ref.grad is not None
    assert float((h_fast.grad - h_ref.grad).abs().max().item()) < 1e-5
    assert m_b3.lm_head.weight.grad is not None and m_b3_ref.lm_head.weight.grad is not None
    assert float((m_b3.lm_head.weight.grad - m_b3_ref.lm_head.weight.grad).abs().max().item()) < 1e-5
    for pname, p_fast in head_b3.named_parameters():
        p_ref = dict(m_b3_ref.cplm_head.named_parameters())[pname]
        if p_ref.grad is not None:
            assert p_fast.grad is not None
            assert float((p_fast.grad - p_ref.grad).abs().max().item()) < 1e-5, f"Grad mismatch on {pname}"
    assert float(head_b3.support_tilt_proj.weight.grad.abs().sum().item()) > 0.0
    assert float(head_b3.novel_lex_gate_proj.weight.grad.abs().sum().item()) > 0.0

    # 5. Export to GGUF + `.gguf.cplm.safetensors` sidecar and verify metadata & tensors
    tok_dir = tiny_tokenizer_dir()
    ckpt_b3 = tmp_path / "ckpt_b3"
    m_b3.zero_grad(set_to_none=True)
    m_b3.save_pretrained(ckpt_b3, safe_serialization=True)
    for f in tok_dir.iterdir():
        if f.is_file():
            (ckpt_b3 / f.name).write_bytes(f.read_bytes())
    # Align exported checkpoint config.bos_token_id with tiny_tokenizer_dir()'s <bos> (id=1) per Rank 8 single-BOS guard.
    _b3_cfg_p = ckpt_b3 / "config.json"
    _b3_cfg = json.loads(_b3_cfg_p.read_text(encoding="utf-8"))
    _b3_cfg["bos_token_id"] = 1
    _b3_cfg_p.write_text(json.dumps(_b3_cfg, indent=2) + "\n", encoding="utf-8")
    gguf_out = tmp_path / "b3.gguf"
    exp_res = export_orrery_to_gguf(ckpt_b3, gguf_out, outtype="f32", write_modelfile=False)
    sidecar = Path(str(gguf_out) + ".cplm.safetensors")
    assert gguf_out.is_file() and sidecar.is_file()
    assert exp_res["cplm_sidecar_tensors"] > 0
    from safetensors import safe_open

    with safe_open(str(sidecar), framework="pt", device="cpu") as sf:
        meta = sf.metadata()
        assert meta["orrery_cplm_use_support_tilt"] == "1"
        assert meta["orrery_cplm_use_novel_lexical_mem"] == "1"
        assert meta["orrery_cplm_lexical_top_k"] == str(cfg_b3.cplm_lexical_top_k)
        assert "cplm_head.support_tilt_proj.weight" in sf.keys()
        assert "cplm_head.novel_lex_gate_proj.weight" in sf.keys()
        assert "cplm_head.lex_bi_keys" in sf.keys()


def test_round2_reviewer_and_codeql_fixes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. BLOCKING #1 & #2: selective-BF16 load with populated variable-length lex_* buffers AND
    #    enable_cplm_head rebuild preserving populated lex_* buffers.
    torch.manual_seed(8201)
    cfg = _tiny_moe_cfg(
        vocab_size=512,
        bos_token_id=1,
        use_cplm_head=True,
        cplm_dim=16,
        cplm_use_induction=True,
        cplm_use_uncertainty_gate=True,
        cplm_use_novel_lexical_mem=True,
        cplm_lexical_top_k=4,
    )
    m_lex = OrreryForCausalLM(cfg).float()
    assert m_lex.cplm_head is not None
    toks = torch.tensor([[15, 21, 22, 23, 21, 22, 23, 21, 22, 24]], dtype=torch.long)
    m_lex.cplm_head.build_and_set_lexical_memory(toks, bos_token_id=15, min_count=1)
    uni_k_ref = m_lex.cplm_head.lex_uni_keys.detach().clone()
    bi_k_ref = m_lex.cplm_head.lex_bi_keys.detach().clone()
    assert uni_k_ref.numel() > 0 and bi_k_ref.numel() > 0

    tok_dir = tiny_tokenizer_dir()
    ckpt_lex = tmp_path / "ckpt_lex_bf16"
    m_lex.save_pretrained(ckpt_lex, safe_serialization=True)
    for f in tok_dir.iterdir():
        if f.is_file():
            (ckpt_lex / f.name).write_bytes(f.read_bytes())

    reloaded = train_lm_mod._load_moe_branch_preserve_inactive_dtype(ckpt_lex, None, preserve_bf16_2d=True)
    assert reloaded.cplm_head is not None
    assert torch.equal(reloaded.cplm_head.lex_uni_keys, uni_k_ref)
    assert torch.equal(reloaded.cplm_head.lex_bi_keys, bi_k_ref)

    # Corrupted inconsistent uni row count must fail closed during selective-BF16 load
    bad_ckpt = tmp_path / "ckpt_lex_bad_rows"
    bad_ckpt.mkdir()
    for f in ckpt_lex.iterdir():
        if f.is_file():
            (bad_ckpt / f.name).write_bytes(f.read_bytes())
    sd_bad = load_file(str(bad_ckpt / "model.safetensors"))
    sd_bad["cplm_head.lex_uni_ids"] = sd_bad["cplm_head.lex_uni_ids"][:1].contiguous()
    save_file(sd_bad, str(bad_ckpt / "model.safetensors"), metadata={"format": "pt"})
    with pytest.raises(ValueError, match="Inconsistent row count"):
        train_lm_mod._load_moe_branch_preserve_inactive_dtype(bad_ckpt, None, preserve_bf16_2d=True)

    # BLOCKING #2: rebuilding CPLM head (enabling support tilt) preserves populated lex_* buffers
    rebuilt = reloaded.enable_cplm_head(use_support_tilt=True)
    assert rebuilt.use_support_tilt is True and rebuilt.use_novel_lexical_mem is True
    assert torch.equal(rebuilt.lex_uni_keys, uni_k_ref)
    assert torch.equal(rebuilt.lex_bi_keys, bi_k_ref)

    # Zero-mmap from_pretrained proof: BF16 populated-lex checkpoint loads with ZERO safe_open calls & preserves BF16 dtype
    bf16_lex_dir = tmp_path / "ckpt_lex_bf16_auto"
    m_bf16_lex = copy.deepcopy(m_lex).to(torch.bfloat16)
    m_bf16_lex.save_pretrained(bf16_lex_dir, safe_serialization=True)
    for f in tok_dir.iterdir():
        if f.is_file():
            (bf16_lex_dir / f.name).write_bytes(f.read_bytes())
    import safetensors as _st_mod

    orig_safe_open = _st_mod.safe_open

    def _forbid_mmap(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("mmap forbidden")

    monkeypatch.setattr(_st_mod, "safe_open", _forbid_mmap)
    try:
        loaded_auto = OrreryForCausalLM.from_pretrained(bf16_lex_dir, local_files_only=True, dtype="auto")
    finally:
        monkeypatch.setattr(_st_mod, "safe_open", orig_safe_open)
    assert loaded_auto.model.embed_tokens.weight.dtype == torch.bfloat16
    assert loaded_auto.cplm_head is not None
    assert loaded_auto.cplm_head.lex_uni_cnts.dtype == torch.float32
    assert torch.equal(loaded_auto.cplm_head.lex_uni_keys, uni_k_ref)
    assert torch.equal(loaded_auto.cplm_head.lex_bi_keys, bi_k_ref)
    # Explicit dtype=torch.bfloat16 must still keep lex_*_cnts in FP32!
    loaded_bf16 = OrreryForCausalLM.from_pretrained(bf16_lex_dir, local_files_only=True, dtype=torch.bfloat16)
    assert loaded_bf16.cplm_head is not None
    assert loaded_bf16.cplm_head.lex_uni_cnts.dtype == torch.float32
    assert loaded_bf16.cplm_head.lex_bi_cnts.dtype == torch.float32

    # 2. BLOCKING #3: export_gguf fails closed when required support_tilt or lex_* sidecar tensors are missing/empty
    bad_tilt_ckpt = tmp_path / "ckpt_missing_tilt"
    bad_tilt_ckpt.mkdir()
    reloaded.save_pretrained(bad_tilt_ckpt, safe_serialization=True)
    for f in tok_dir.iterdir():
        if f.is_file():
            (bad_tilt_ckpt / f.name).write_bytes(f.read_bytes())
    sd_tilt = load_file(str(bad_tilt_ckpt / "model.safetensors"))
    sd_tilt.pop("cplm_head.support_tilt_proj.weight", None)
    save_file(sd_tilt, str(bad_tilt_ckpt / "model.safetensors"), metadata={"format": "pt"})
    with pytest.raises(ValueError, match="missing required sidecar tensor"):
        export_orrery_to_gguf(bad_tilt_ckpt, tmp_path / "bad_tilt.gguf", outtype="f32", write_modelfile=False)

    empty_lex_ckpt = tmp_path / "ckpt_empty_lex"
    empty_lex_ckpt.mkdir()
    m_empty = OrreryForCausalLM(cfg).float()
    m_empty.save_pretrained(empty_lex_ckpt, safe_serialization=True)
    for f in tok_dir.iterdir():
        if f.is_file():
            (empty_lex_ckpt / f.name).write_bytes(f.read_bytes())
    with pytest.raises(ValueError, match="all lexical tables are empty"):
        export_orrery_to_gguf(empty_lex_ckpt, tmp_path / "empty_lex.gguf", outtype="f32", write_modelfile=False)

    # 3. BLOCKING #4: train_lm.main(argv=None) reads sys.argv[1:] for explicit --cplm-dim
    shard_dir = tmp_path / "shards_argv"
    rng = np.random.default_rng(8204)
    tokens = rng.integers(20, 120, size=(32, 64), dtype=np.uint16)
    tokens[:, 0] = 1
    _write_synthetic_shard_dir(shard_dir, tok_dir, tokens, vocab_size=512, doc_start_id=1)
    out_argv = tmp_path / "run_argv_none"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_lm.py",
            "--resume", str(ckpt_lex),
            "--tokenizer-dir", str(tok_dir),
            "--use-cplm-head",
            "--cplm-dim", "32",
            "--tune", "cplm-head",
            "--data-dir", str(shard_dir),
            "--seq-len", "32",
            "--batch-size", "1",
            "--grad-accum", "1",
            "--steps", "1",
            "--eval-every", "10",
            "--save-every-minutes", "0",
            "--device", "cpu",
            "--out", str(out_argv),
            "--release-name", "rel",
        ],
    )
    train_lm_mod.main(None)
    upgraded = OrreryForCausalLM.from_pretrained(out_argv / "rel", local_files_only=True)
    assert upgraded.cplm_head is not None and upgraded.cplm_head.copy_dim == 32

    # 4. IMPORTANT: unpadded decode keeps _kv_has_pad=False; seq_len==1 fast path matches multi-token segmentation
    m_dec = OrreryForCausalLM(_tiny_moe_cfg(use_cplm_head=True, cplm_dim=16, cplm_use_induction=True, intra_doc_mask=False)).float().eval()
    seq = torch.tensor([[15, 20, 21, 15, 22, 23]], dtype=torch.long)
    with torch.no_grad():
        c_unpad = OrreryCache()
        _ = m_dec(input_ids=seq[:, :3], past_key_values=c_unpad, use_cache=True)
        assert c_unpad._kv_has_pad is False
        for t in range(3, 6):
            _ = m_dec(input_ids=seq[:, t : t + 1], past_key_values=c_unpad, use_cache=True)
            assert c_unpad._kv_has_pad is False
        c_full = OrreryCache()
        _ = m_dec(input_ids=seq, past_key_values=c_full, use_cache=True)
        assert torch.equal(c_unpad.cplm_doc_ids, c_full.cplm_doc_ids)
        assert torch.equal(c_unpad.cplm_doc_pos, c_full.cplm_doc_pos)

        c_pad = OrreryCache()
        _ = m_dec(
            input_ids=seq[:, :3],
            attention_mask=torch.tensor([[0, 1, 1]], dtype=torch.long),
            past_key_values=c_pad,
            use_cache=True,
        )
        assert c_pad._kv_has_pad is True
        c_pad.reset()
        assert c_pad._kv_has_pad is False

    # 5. CodeQL py/path-injection: label_survey_server.file() rejects symlink escaping directory & train_lm rejects ../ shard
    lss = _load_module("label_survey_server_r2", "orrery-zero/ops/neural_map/tools/label_survey_server.py")
    app_d, snap_d, ven_d, ov_d = tmp_path / "app", tmp_path / "snap", tmp_path / "ven", tmp_path / "ov"
    for d in (app_d, snap_d, ven_d, ov_d):
        d.mkdir()
    (app_d / "index.html").write_text("<html>ok</html>", encoding="utf-8")
    outside_f = tmp_path / "secret.json"
    outside_f.write_text('{"secret":1}', encoding="utf-8")
    srv = lss.ThreadingHTTPServer(("127.0.0.1", 0), lss.make_handler(app_d, snap_d, ven_d, ov_d, []))
    port = int(srv.server_address[1])
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        try:
            (snap_d / "esc.json").symlink_to(outside_f)
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", "/api/snapshot/esc.json")
            resp = conn.getresponse()
            _ = resp.read()
            conn.close()
            assert resp.status == 404
        except OSError:
            pass  # Windows without symlink privilege; covered by os.path.realpath containment check
    finally:
        srv.shutdown()
        srv.server_close()

    # Manifest traversal rejected before file open in train_lm
    bad_shard_dir = tmp_path / "bad_shards"
    bad_shard_dir.mkdir()
    (tmp_path / "outside.bin").write_bytes((b"\x01\x00") * 64)
    _write_synthetic_shard_dir(bad_shard_dir, tok_dir, tokens, vocab_size=512, doc_start_id=1)
    m_path = bad_shard_dir / "manifest.json"
    mj = json.loads(m_path.read_text(encoding="utf-8"))
    mj["shards"]["train"]["filename"] = "../outside.bin"
    m_path.write_text(json.dumps(mj), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsafe|escapes|outside|Invalid|filename"):
        train_lm_mod.main(
            [
                "--preset", "tiny",
                "--hidden-size", "64",
                "--intermediate-size", "128",
                "--num-attention-heads", "4",
                "--num-key-value-heads", "2",
                "--trunk-layers", "2",
                "--prelude-layers", "0",
                "--coda-layers", "0",
                "--trunk-types", "gqa,gqa",
                "--engram-mode", "off",
                "--intra-doc-mask",
                "--use-cplm-head",
                "--cplm-dim", "16",
                "--use-cplm-pmi-prior",
                "--data-dir", str(bad_shard_dir),
                "--tokenizer-dir", str(tok_dir),
                "--allow-legacy-tokenizer",
                "--seq-len", "32",
                "--batch-size", "1",
                "--grad-accum", "1",
                "--steps", "1",
                "--device", "cpu",
                "--out", str(tmp_path / "run_bad_shard"),
            ]
        )
