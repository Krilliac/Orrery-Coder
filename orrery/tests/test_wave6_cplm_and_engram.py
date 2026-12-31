"""Wave-6/7 production unit, RED/GREEN isolation, caching, sidecar GGUF, and viewer tests.

Enforces 0.0 MiB GPU VRAM visibility before importing torch so running this suite
never touches live CUDA / ROCm training GPUs.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""

import copy
import importlib.util
import json
import math
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest
from safetensors import safe_open
from safetensors.torch import load_file
import torch
import torch.nn as nn
import torch.nn.functional as F

from orrery.average_checkpoints import make_weights
from orrery.configuration_orrery import OrreryConfig
from orrery.export_gguf import (
    check_exportable_config,
    export_orrery_to_gguf,
    gguf_tensor_names,
    read_gguf_header,
    validate_gguf_exportable,
)
from orrery.low_precision import is_fast_engine_eligible
from orrery.modeling_orrery import CPLMPointerHead, OrreryCache, OrreryForCausalLM, _fast_chunk_top2
from orrery.muon import HybridMuonAdamW
from orrery.posttrain_code import build_parser as build_posttrain_code_parser
from orrery.posttrain_preferences import (
    build_parser as build_posttrain_pref_parser,
    sequence_logprobs,
)
from orrery.sparse_adapters import (
    configure_cplm_head,
    load_sparse_parameter_state,
    promote_trainable_to_fp32,
    restore_param_dtypes,
    sparse_parameter_state,
)
from orrery.tests.tokenizer_fixture import tiny_tokenizer_dir
from orrery.train_lm import build_arg_parser as build_train_lm_parser


def _tiny_moe_cfg(**overrides) -> OrreryConfig:
    kw = dict(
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
        chunked_ce_size=11,
        max_position_embeddings=256,
        rope_theta=10000.0,
        tie_word_embeddings=True,
        bos_token_id=15,
        eos_token_id=2,
        pad_token_id=0,
    )
    kw.update(overrides)
    return OrreryConfig(**kw)


def test_engram_intra_doc_mask_isolation_zero_diff_zero_grad_and_red_sabotage() -> None:
    torch.manual_seed(1234)
    cfg = _tiny_moe_cfg(
        use_engram=True,
        engram_num_buckets=512,
        engram_dim=32,
        engram_num_heads=4,
        engram_conv_kernel=4,
        engram_device="cpu",
        intra_doc_mask=True,
        bos_token_id=15,
    )
    model = OrreryForCausalLM(cfg).float().eval()

    # Make conv taps and gate strongly active so any cross-doc conv/hash leak is huge.
    with torch.no_grad():
        assert model.model.engram is not None
        model.model.engram.gate_bias.fill_(2.0)
        model.model.engram.short_conv.conv.weight.fill_(0.75)

    doc_a1 = torch.tensor([[15, 21, 22, 23, 24, 25]], dtype=torch.long)
    doc_a2 = torch.tensor([[15, 91, 92, 93, 94, 95]], dtype=torch.long)
    doc_b = torch.tensor([[15, 41, 42, 43, 44, 45, 46]], dtype=torch.long)
    b_start = doc_a1.shape[1]

    packed1 = torch.cat([doc_a1, doc_b], dim=1)
    packed2 = torch.cat([doc_a2, doc_b], dim=1)
    doc_pos = torch.tensor([[0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6]], dtype=torch.long)

    # 1. Exact 0.0 forward diff & exact 0.0 backward gradient on EngramConditionalMemory + CausalDepthwiseConv1d
    emb_shared_b = model.model.embed_tokens(doc_b).detach()
    emb1 = torch.cat([model.model.embed_tokens(doc_a1).detach(), emb_shared_b], dim=1).requires_grad_(True)
    emb2 = torch.cat([model.model.embed_tokens(doc_a2).detach(), emb_shared_b.clone()], dim=1).requires_grad_(True)
    eng_out1 = model.model.engram(packed1, emb1, doc_positions=doc_pos)
    eng_out2 = model.model.engram(packed2, emb2, doc_positions=doc_pos)
    exact_eng_diff = float((eng_out1[:, b_start:] - eng_out2[:, b_start:]).abs().max().item())
    assert exact_eng_diff == 0.0, f"Engram + CausalDepthwiseConv1d leaked across <|file_sep|>: diff={exact_eng_diff}"

    doc1_eng_loss = eng_out1[:, b_start:].square().sum()
    doc1_eng_loss.backward()
    assert emb1.grad is not None
    assert float(emb1.grad[:, :b_start].abs().max().item()) == 0.0, (
        f"Doc 1 Engram loss leaked non-zero gradient into Doc 0: {emb1.grad[:, :b_start]}"
    )
    assert float(emb1.grad[:, b_start:].abs().sum().item()) > 0.0

    # Also verify full end-to-end OrreryForCausalLM forward + backward isolation (0.0 grad on Doc 0 inputs_embeds)
    with torch.no_grad():
        out1 = model(input_ids=packed1, packed_doc_mask=True)
        out2 = model(input_ids=packed2, packed_doc_mask=True)
        out_b_alone = model(input_ids=doc_b, packed_doc_mask=True)

    max_cross_doc_diff = float((out1.logits[:, b_start:] - out2.logits[:, b_start:]).abs().max().item())
    assert max_cross_doc_diff < 1e-5, f"Full model Engram leaked across <|file_sep|>: diff={max_cross_doc_diff}"
    max_standalone_diff = float((out1.logits[:, b_start:] - out_b_alone.logits).abs().max().item())
    assert max_standalone_diff < 1e-5, f"Packed Doc B != standalone Doc B: diff={max_standalone_diff}"

    # End-to-end dense model exact 0.0 diff & exact 0.0 gradient on Doc 0 from Doc 1 loss
    dense_eng = OrreryForCausalLM(
        _tiny_moe_cfg(
            num_experts=1,
            num_experts_per_tok=1,
            use_aux_loss_free_router=False,
            use_engram=True,
            engram_num_buckets=512,
            engram_dim=32,
            engram_num_heads=4,
            engram_conv_kernel=4,
            engram_device="cpu",
            intra_doc_mask=True,
            bos_token_id=15,
        )
    ).float().eval()
    with torch.no_grad():
        assert dense_eng.model.engram is not None
        dense_eng.model.engram.gate_bias.fill_(2.0)
        dense_eng.model.engram.short_conv.conv.weight.fill_(0.75)
    in_emb = dense_eng.model.embed_tokens(packed1).detach().requires_grad_(True)
    labels_doc1_only = packed1.clone()
    labels_doc1_only[:, : b_start + 1] = -100
    e2e_loss1 = dense_eng(
        input_ids=packed1, inputs_embeds=in_emb, labels=labels_doc1_only, packed_doc_mask=True
    ).loss
    assert e2e_loss1 is not None
    e2e_loss1.backward()
    assert in_emb.grad is not None
    assert float(in_emb.grad[:, :b_start].abs().max().item()) == 0.0, (
        f"End-to-end Doc 1 loss leaked gradient into Doc 0 embeddings: {in_emb.grad[:, :b_start].abs().max().item()}"
    )
    assert float(in_emb.grad[:, b_start:].abs().sum().item()) > 0.0

    # RED sabotage proof: omit doc_positions on Engram -> Doc A tokens leak across <|file_sep|> into Doc B!
    with torch.no_grad():
        sab1 = model.model.engram(packed1, model.model.embed_tokens(packed1), doc_positions=None)
        sab2 = model.model.engram(packed2, model.model.embed_tokens(packed2), doc_positions=None)
        sab_leak = float((sab1[:, b_start:] - sab2[:, b_start:]).abs().max().item())
    assert sab_leak > 1e-3, f"RED sabotage check failed to detect cross-doc Engram leak: {sab_leak}"


@pytest.mark.parametrize(
    "use_induction,use_pmi,use_uncert_gate",
    [
        (False, False, False),
        (False, True, False),
        (True, False, False),
        (True, True, False),
        (True, False, True),
        (True, True, True),
    ],
)
def test_cplm_pointer_head_simplex_tiling_zero_diff_zero_grad_and_causality(
    use_induction: bool, use_pmi: bool, use_uncert_gate: bool
) -> None:
    torch.manual_seed(2026)
    cfg = _tiny_moe_cfg(
        use_cplm_head=True,
        cplm_dim=32,
        cplm_use_induction=use_induction,
        cplm_use_pmi_prior=use_pmi,
        cplm_use_uncertainty_gate=use_uncert_gate,
        cplm_query_tile_size=64,
        logit_softcap=15.0,
    )
    model = OrreryForCausalLM(cfg).float().eval()
    assert not is_fast_engine_eligible(model)
    assert model.cplm_head is not None
    if use_pmi:
        model.cplm_head.set_unigram_log_prior(torch.linspace(-1.0, 1.0, cfg.vocab_size))
    if use_uncert_gate:
        assert model.cplm_head.router_gate_fc2 is not None
        # Activate nonlinear fc2 residual too so every parameter of the 228-param Wave-7 gate is exercised!
        with torch.no_grad():
            model.cplm_head.router_gate_fc2.weight.normal_(0.0, 0.08)

    # Packed 2-doc sequence: Doc B starts at index 10 with `<|file_sep|>` = 15
    b_start = 10
    seq1 = torch.tensor(
        [[15, 30, 31, 32, 30, 31, 32, 33, 34, 2,
          15, 70, 71, 72, 70, 71, 72, 75, 70, 71, 78, 2]],
        dtype=torch.long,
    )
    # Mutate Doc A with Doc B's exact 3-gram induction sequences `[70, 71, 72]`
    seq2 = seq1.clone()
    seq2[0, 1:b_start] = torch.tensor([70, 71, 72, 70, 71, 72, 70, 71, 78])

    # Mutate future tokens inside Doc B (indices >= 18)
    seq_fut = seq1.clone()
    seq_fut[0, 18:] = torch.tensor([111, 112, 113, 114])

    with torch.no_grad():
        out_lp = model(input_ids=seq1, packed_doc_mask=True)
        probs = out_lp.logits.exp()
        sum_err = float((probs.sum(dim=-1) - 1.0).abs().max().item())
        assert sum_err < 1e-5, f"CPLM mixture probabilities failed simplex < 1e-5: err={sum_err}"
        assert out_lp.cplm_copy_gate is not None
        assert out_lp.cplm_copy_gate.shape == seq1.shape
        assert bool(((out_lp.cplm_copy_gate >= 0.0) & (out_lp.cplm_copy_gate <= 1.0)).all())

        # Also verify left-padded attention_mask produces finite simplex < 1e-5 with zero NaNs
        pad_seq = torch.cat([torch.zeros((1, 3), dtype=torch.long), seq1], dim=1)
        pad_mask = torch.cat([torch.zeros((1, 3), dtype=torch.long), torch.ones_like(seq1)], dim=1)
        h_pad = model.model(input_ids=pad_seq, attention_mask=pad_mask, packed_doc_mask=False).last_hidden_state
        lp_pad, g_pad = model.cplm_head.forward_log_probs(
            h_pad, pad_seq, model.lm_head.weight, attention_mask=pad_mask, bos_token_id=cfg.bos_token_id
        )
        assert torch.isfinite(lp_pad).all() and torch.isfinite(g_pad).all()
        assert float((lp_pad.exp().sum(dim=-1) - 1.0).abs().max().item()) < 1e-5

        # Fast NLL path (`return_logits=False`) vs full log-prob gather (`return_logits=True`) with -100 masks
        labels = seq1.clone()
        labels[0, 3] = -100
        labels[0, b_start] = -100
        out_fast = model(input_ids=seq1, labels=labels, return_logits=False, packed_doc_mask=True)
        out_full = model(input_ids=seq1, labels=labels, return_logits=True, packed_doc_mask=True)
        assert float((out_fast.ce_loss - out_full.ce_loss).abs().item()) < 1e-5

        # Query-tiling parity (`cplm_query_tile_size=4`) for BOTH per-token forward_nll and forward_log_probs
        h_fixed = model.model(input_ids=seq1, packed_doc_mask=True).last_hidden_state
        shift_targets = seq1[:, 1:].contiguous()
        full_lp_untiled, _ = model.cplm_head.forward_log_probs(
            h_fixed, seq1, model.lm_head.weight, bos_token_id=cfg.bos_token_id, softcap=cfg.logit_softcap
        )
        gathered_nll = -full_lp_untiled[:, :-1, :].gather(-1, shift_targets.unsqueeze(-1)).squeeze(-1)

        model.cplm_head.query_tile_size = 4
        tiled_nll, _, _ = model.cplm_head.forward_nll(
            h_fixed,
            seq1,
            shift_targets,
            model.lm_head.weight,
            bos_token_id=cfg.bos_token_id,
            softcap=cfg.logit_softcap,
            chunk_size=5,
        )
        tiled_lp, _ = model.cplm_head.forward_log_probs(
            h_fixed, seq1, model.lm_head.weight, bos_token_id=cfg.bos_token_id, softcap=cfg.logit_softcap
        )
        out_tiled = model(input_ids=seq1, labels=labels, return_logits=False, packed_doc_mask=True)
        model.cplm_head.query_tile_size = 64

        assert float((tiled_nll - gathered_nll).abs().max().item()) < 1e-5, (
            f"Tiled forward_nll (tile=4) diverged from full forward_log_probs NLL: "
            f"{(tiled_nll - gathered_nll).abs().max().item()}"
        )
        assert float((tiled_lp - full_lp_untiled).abs().max().item()) < 1e-5
        assert float((out_tiled.ce_loss - out_full.ce_loss).abs().item()) < 1e-5

        # Exact `0.0` CPLMPointerHead cross-doc diff when Doc 0 hidden states & tokens are mutated
        h_mut_doc0 = h_fixed.clone()
        h_mut_doc0[:, :b_start, :] = torch.randn_like(h_mut_doc0[:, :b_start, :]) * 3.0
        lp1_head, g1_head = model.cplm_head.forward_log_probs(
            h_fixed, seq1, model.lm_head.weight, bos_token_id=cfg.bos_token_id, softcap=cfg.logit_softcap
        )
        lp2_head, g2_head = model.cplm_head.forward_log_probs(
            h_mut_doc0, seq2, model.lm_head.weight, bos_token_id=cfg.bos_token_id, softcap=cfg.logit_softcap
        )
        assert float((lp1_head[:, b_start:] - lp2_head[:, b_start:]).abs().max().item()) == 0.0
        assert float((g1_head[:, b_start:] - g2_head[:, b_start:]).abs().max().item()) == 0.0

        nll1_head, _, _ = model.cplm_head.forward_nll(
            h_fixed, seq1, seq1[:, 1:], model.lm_head.weight, bos_token_id=cfg.bos_token_id, softcap=cfg.logit_softcap
        )
        nll2_head, _, _ = model.cplm_head.forward_nll(
            h_mut_doc0, seq2, seq2[:, 1:], model.lm_head.weight, bos_token_id=cfg.bos_token_id, softcap=cfg.logit_softcap
        )
        assert float((nll1_head[:, b_start:] - nll2_head[:, b_start:]).abs().max().item()) == 0.0

        # End-to-end `<|file_sep|>` packed-doc isolation on Doc B (`positions >= 10`)
        out_mut_a = model(input_ids=seq2, packed_doc_mask=True)
        doc_b_diff = float((out_lp.logits[:, b_start:] - out_mut_a.logits[:, b_start:]).abs().max().item())
        assert doc_b_diff < 1e-5, f"CPLM leaked across <|file_sep|>: diff={doc_b_diff}"

        # Strict causality inside Doc B (`positions <= 17` unaffected by mutating `18..21`)
        out_fut = model(input_ids=seq_fut, packed_doc_mask=True)
        causal_diff = float((out_lp.logits[:, :18] - out_fut.logits[:, :18]).abs().max().item())
        assert causal_diff < 1e-5, f"CPLM leaked future tokens: diff={causal_diff}"

        # RED sabotage proof: erase `<|file_sep|>` at position 10 -> Doc A's `[70, 71, 72]` immediately leaks!
        sab1 = seq1.clone(); sab1[0, b_start] = 55
        sab2 = seq2.clone(); sab2[0, b_start] = 55
        out_sab1 = model(input_ids=sab1, packed_doc_mask=True)
        out_sab2 = model(input_ids=sab2, packed_doc_mask=True)
        sab_diff = float((out_sab1.logits[:, b_start:] - out_sab2.logits[:, b_start:]).abs().max().item())
        assert sab_diff > 1e-2, f"RED sabotage failed to trigger cross-doc copy leak: {sab_diff}"

    # Exact `0.0` backward gradient on Doc 0 from Doc 1 loss (both CPLMPointerHead and full OrreryForCausalLM)
    h_grad_in = h_fixed.detach().clone().requires_grad_(True)
    doc1_shift_labels = seq1[:, 1:].clone()
    doc1_shift_labels[:, :b_start] = -100
    model.cplm_head.query_tile_size = 4
    per_tok_doc1, _, _ = model.cplm_head.forward_nll(
        h_grad_in,
        seq1,
        doc1_shift_labels,
        model.lm_head.weight,
        bos_token_id=cfg.bos_token_id,
        softcap=cfg.logit_softcap,
        chunk_size=6,
        use_chunked=True,
    )
    model.cplm_head.query_tile_size = 64
    per_tok_doc1.sum().backward()
    assert h_grad_in.grad is not None
    assert float(h_grad_in.grad[:, :b_start].abs().max().item()) == 0.0, (
        f"CPLMPointerHead leaked gradient from Doc 1 loss into Doc 0 hidden states: "
        f"{h_grad_in.grad[:, :b_start].abs().max().item()}"
    )
    assert float(h_grad_in.grad[:, b_start:-1].abs().sum().item()) > 0.0

    in_emb_e2e = model.model.embed_tokens(seq1).detach().clone().requires_grad_(True)
    labels_doc1_e2e = seq1.clone()
    labels_doc1_e2e[:, : b_start + 1] = -100
    e2e_out = model(input_ids=seq1, inputs_embeds=in_emb_e2e, labels=labels_doc1_e2e, packed_doc_mask=True)
    assert e2e_out.loss is not None
    e2e_out.loss.backward()
    assert in_emb_e2e.grad is not None
    assert float(in_emb_e2e.grad[:, :b_start].abs().max().item()) == 0.0, (
        f"Full OrreryForCausalLM CPLM leaked gradient from Doc 1 loss into Doc 0 embeddings: "
        f"{in_emb_e2e.grad[:, :b_start].abs().max().item()}"
    )
    assert float(in_emb_e2e.grad[:, b_start:-1].abs().sum().item()) > 0.0


@pytest.mark.parametrize(
    "use_induction,use_uncert_gate",
    [(False, False), (True, False), (True, True)],
)
def test_cplm_orrery_cache_incremental_decode_and_crop_parity(
    use_induction: bool, use_uncert_gate: bool
) -> None:
    torch.manual_seed(4242)
    # Single-doc / causal incremental generation regime (`intra_doc_mask=False`, `<|file_sep|>` still isolates pointer!)
    cfg = _tiny_moe_cfg(
        intra_doc_mask=False,
        use_cplm_head=True,
        cplm_dim=32,
        cplm_use_induction=use_induction,
        cplm_use_uncertainty_gate=use_uncert_gate,
        cplm_query_tile_size=4,
    )
    model = OrreryForCausalLM(cfg).float().eval()
    if use_uncert_gate:
        assert model.cplm_head is not None and model.cplm_head.router_gate_fc2 is not None
        with torch.no_grad():
            model.cplm_head.router_gate_fc2.weight.normal_(0.0, 0.08)

    # Includes exact 2-gram and 3-gram intra-doc repeats on BOTH sides of `<|file_sep|>` (`15`)
    # so prev1/prev2 tracking from `cache.cplm_ids` and `has_multigram` in `phi` are actively verified!
    full_seq = torch.tensor([[15, 40, 41, 42, 40, 41, 42, 15, 80, 81, 82, 80, 81, 82, 83]], dtype=torch.long)
    with torch.no_grad():
        ref_out = model(input_ids=full_seq, use_cache=False)
        ref_logits = ref_out.logits
        ref_gates = ref_out.cplm_copy_gate
        assert ref_gates is not None

        # 1. Pure token-by-token decode from token 0 (`idx=0..T-1`) across `<|file_sep|>` boundary
        cache_tok = OrreryCache()
        tok_by_tok_logits = []
        tok_by_tok_gates = []
        for idx in range(full_seq.shape[1]):
            st_out = model(input_ids=full_seq[:, idx : idx + 1], past_key_values=cache_tok, use_cache=True)
            tok_by_tok_logits.append(st_out.logits)
            assert st_out.cplm_copy_gate is not None
            tok_by_tok_gates.append(st_out.cplm_copy_gate)
        tok_cat = torch.cat(tok_by_tok_logits, dim=1)
        gate_cat = torch.cat(tok_by_tok_gates, dim=1)
        tok_err = float((ref_logits - tok_cat).abs().max().item())
        gate_err = float((ref_gates - gate_cat).abs().max().item())
        assert tok_err < 1e-4, f"Token-by-token OrreryCache CPLM decode diverged: err={tok_err}"
        assert gate_err < 1e-4, f"Token-by-token OrreryCache cplm_copy_gate diverged: err={gate_err}"

        # 2. Prefill first 5 tokens, then decode 1 token at a time across `<|file_sep|>`!
        cache = OrreryCache()
        pre_out = model(input_ids=full_seq[:, :5], past_key_values=cache, use_cache=True)
        step_logits = [pre_out.logits]
        for idx in range(5, full_seq.shape[1]):
            st_out = model(input_ids=full_seq[:, idx : idx + 1], past_key_values=cache, use_cache=True)
            step_logits.append(st_out.logits)
        cat_logits = torch.cat(step_logits, dim=1)
        max_cache_err = float((ref_logits - cat_logits).abs().max().item())
        assert max_cache_err < 1e-4, f"Cached incremental CPLM decode diverged from full forward: err={max_cache_err}"

        # 3. Crop cache back to 10 tokens and replay token 10..13 (inside 3-gram induction match!)
        cache.crop(10)
        for idx in range(10, 13):
            replay = model(input_ids=full_seq[:, idx : idx + 1], past_key_values=cache, use_cache=True).logits
            crop_err = float((replay - ref_logits[:, idx : idx + 1]).abs().max().item())
            assert crop_err < 1e-4, f"Cropped OrreryCache CPLM replay diverged at {idx}: err={crop_err}"

        # 4. Greedy `model.generate` cached == uncached parity
        prompt = torch.tensor([[15, 51, 52, 53, 51, 52]], dtype=torch.long)
        gen_cached = model.generate(prompt, max_new_tokens=5, do_sample=False, use_cache=True)
        gen_uncached = model.generate(prompt, max_new_tokens=5, do_sample=False, use_cache=False)
        assert torch.equal(gen_cached, gen_uncached)


def test_dynamic_value_residual_exact_zero_step0_parity_and_gradients() -> None:
    cfg_static = _tiny_moe_cfg(attn_value_residual=True, attn_value_residual_dynamic=False)
    cfg_dyn = _tiny_moe_cfg(attn_value_residual=True, attn_value_residual_dynamic=True)

    torch.manual_seed(9001)
    m_static = OrreryForCausalLM(cfg_static).float().eval()
    torch.manual_seed(9001)
    m_dyn = OrreryForCausalLM(cfg_dyn).float().eval()
    assert not is_fast_engine_eligible(m_dyn)

    xb = torch.tensor([[15, 10, 11, 12, 15, 20, 21, 22]], dtype=torch.long)
    with torch.no_grad():
        o_static = m_static(input_ids=xb, labels=xb, return_logits=True, packed_doc_mask=True)
        o_dyn = m_dyn(input_ids=xb, labels=xb, return_logits=True, packed_doc_mask=True)
    assert float((o_static.logits - o_dyn.logits).abs().max().item()) == 0.0
    assert float((o_static.ce_loss - o_dyn.ce_loss).abs().item()) == 0.0

    m_dyn.train()
    loss = m_dyn(input_ids=xb, labels=xb, packed_doc_mask=True).loss
    assert loss is not None
    loss.backward()
    dyn_proj = m_dyn.model.trunk[1].mixer.vres_gate_proj
    assert dyn_proj is not None and dyn_proj.weight.grad is not None and dyn_proj.bias is not None
    assert dyn_proj.bias.grad is not None
    assert float(dyn_proj.weight.grad.abs().sum().item()) > 0.0
    assert float(dyn_proj.bias.grad.abs().sum().item()) > 0.0


@pytest.mark.parametrize("use_uncert_gate", [False, True])
def test_tune_cplm_head_freezes_base_100_percent_mixed_bf16_and_preference_logprobs(
    use_uncert_gate: bool,
) -> None:
    torch.manual_seed(31337)
    base_cfg = _tiny_moe_cfg(use_cplm_head=False)
    model = OrreryForCausalLM(base_cfg).float()

    # Attach CPLM pointer head in-place onto pretrained base model
    model.enable_cplm_head(
        cplm_dim=32,
        use_induction=True,
        use_pmi_prior=True,
        use_uncertainty_gate=use_uncert_gate,
    )
    assert model.cplm_head is not None
    assert model.cplm_head.use_uncertainty_gate is use_uncert_gate
    model.cplm_head.set_unigram_log_prior(torch.linspace(-0.5, 0.5, base_cfg.vocab_size))

    counts = configure_cplm_head(model)
    assert counts["trainable"] == sum(p.numel() for p in model.cplm_head.parameters())
    assert counts["routers"] == 0 and counts["expert_outputs"] == 0
    if use_uncert_gate:
        assert model.cplm_head.router_gate_prior is not None
        assert model.cplm_head.router_gate_fc1 is not None
        assert model.cplm_head.router_gate_fc2 is not None
        gate_extra = (
            model.cplm_head.router_gate_prior.numel()
            + sum(p.numel() for p in model.cplm_head.router_gate_fc1.parameters())
            + sum(p.numel() for p in model.cplm_head.router_gate_fc2.parameters())
        )
        assert gate_extra == 228

    frozen_snapshot = {
        name: p.detach().clone()
        for name, p in model.named_parameters()
        if not name.startswith("cplm_head.")
    }
    assert len(frozen_snapshot) > 0

    xb = torch.tensor(
        [[15, 31, 32, 33, 31, 32, 33, 31, 32, 33, 2],
         [15, 61, 62, 63, 61, 62, 63, 61, 62, 63, 2]],
        dtype=torch.long,
    )
    opt = HybridMuonAdamW.from_model(
        model, adam_lr=3e-3, muon_lr=5e-3, weight_decay=0.02, normuon=True, muon_gs=True, ns_coeffs="polar_express"
    )
    model.train()
    losses = []
    for _ in range(4):
        opt.zero_grad(set_to_none=True)
        out = model(input_ids=xb, labels=xb, packed_doc_mask=True)
        assert out.loss is not None
        losses.append(float(out.loss.item()))
        out.loss.backward()
        if use_uncert_gate:
            assert model.cplm_head.router_gate_prior is not None and model.cplm_head.router_gate_prior.grad is not None
            assert model.cplm_head.router_gate_fc2 is not None and model.cplm_head.router_gate_fc2.weight.grad is not None
        opt.step()

    assert losses[-1] < losses[0], f"CPLM-head tuning failed to reduce loss: {losses}"
    for name, before in frozen_snapshot.items():
        after = dict(model.named_parameters())[name]
        assert float((after - before).abs().max().item()) == 0.0, f"Frozen base weight {name} mutated!"

    # Sparse adapter checkpoint state round-trip (includes unigram_log_prior buffer + router_gate_* params)
    sp_state = sparse_parameter_state(model)
    assert any(k.startswith("cplm_head.") for k in sp_state)
    assert "cplm_head.unigram_log_prior" in sp_state
    if use_uncert_gate:
        for gk in (
            "cplm_head.router_gate_prior",
            "cplm_head.router_gate_fc1.weight",
            "cplm_head.router_gate_fc1.bias",
            "cplm_head.router_gate_fc2.weight",
        ):
            assert gk in sp_state
    clone_model = copy.deepcopy(model)
    with torch.no_grad():
        assert clone_model.cplm_head is not None
        clone_model.cplm_head.copy_sym_bias.add_(5.0)
    load_sparse_parameter_state(clone_model, sp_state)
    assert torch.allclose(clone_model.cplm_head.copy_sym_bias, model.cplm_head.copy_sym_bias)

    # Preference scoring (`sequence_logprobs`) exactness & gradient routing
    pref_labels = xb.clone()
    pref_labels[:, :4] = -100
    batch = {"input_ids": xb, "labels": pref_labels, "attention_mask": torch.ones_like(xb)}
    opt.zero_grad(set_to_none=True)
    seq_lp = sequence_logprobs(model, batch, chunk_size=5)
    assert seq_lp.shape == (2,) and torch.isfinite(seq_lp).all()
    (-seq_lp.mean()).backward()
    assert model.cplm_head.q_sym_proj.weight.grad is not None

    # Mixed-dtype BF16 frozen trunk + FP32 promoted cplm_head without autocast, AND pure BF16 eval after restore
    bf16_model = copy.deepcopy(model).bfloat16()
    configure_cplm_head(bf16_model)
    orig_dtypes = promote_trainable_to_fp32(bf16_model)
    mixed_out = bf16_model(input_ids=xb, labels=xb, packed_doc_mask=True)
    assert mixed_out.loss is not None and torch.isfinite(mixed_out.loss)
    mixed_out.loss.backward()
    restore_param_dtypes(bf16_model, orig_dtypes)
    bf16_model.eval()
    with torch.no_grad():
        bf16_eval_lp = bf16_model(input_ids=xb, packed_doc_mask=True).logits
        assert torch.isfinite(bf16_eval_lp).all()


def test_uncertainty_gate_config_validation_and_cli_flags() -> None:
    with pytest.raises(ValueError, match="requires use_cplm_head=True"):
        _tiny_moe_cfg(use_cplm_head=False, cplm_use_uncertainty_gate=True)
    with pytest.raises(ValueError, match="requires cplm_use_induction=True"):
        _tiny_moe_cfg(use_cplm_head=True, cplm_use_induction=False, cplm_use_uncertainty_gate=True)

    # Verify CLI flag `--use-cplm-uncertainty-gate` across train_lm, posttrain_code, and posttrain_preferences
    lm_args = build_train_lm_parser().parse_args(["--use-cplm-head", "--use-cplm-uncertainty-gate"])
    assert lm_args.use_cplm_head is True and lm_args.use_cplm_uncertainty_gate is True

    sft_args = build_posttrain_code_parser().parse_args(
        [
            "--model", "m",
            "--train", "t.jsonl",
            "--validation", "v.jsonl",
            "--out", "o",
            "--steps", "10",
            "--use-cplm-head",
            "--use-cplm-uncertainty-gate",
            "--tune", "cplm-head",
        ]
    )
    assert sft_args.use_cplm_uncertainty_gate is True and sft_args.tune == "cplm-head"

    pref_args = build_posttrain_pref_parser().parse_args(
        [
            "--model", "m",
            "--train", "t.jsonl",
            "--validation", "v.jsonl",
            "--out", "o",
            "--steps", "10",
            "--use-cplm-uncertainty-gate",
            "--tune", "cplm-head",
        ]
    )
    assert pref_args.use_cplm_uncertainty_gate is True and pref_args.tune == "cplm-head"


@pytest.mark.parametrize("use_uncert_gate", [False, True])
def test_export_gguf_keeps_pure_glm4moe_writes_cplm_sidecar_and_refuses_dynamic_vres(
    tmp_path: Path, use_uncert_gate: bool
) -> None:
    tok_dir = tiny_tokenizer_dir()
    tok_json = tok_dir / "tokenizer.json"
    vocab_map = json.loads(tok_json.read_text(encoding="utf-8"))["model"]["vocab"]
    vocab_size = len(vocab_map)
    bos_id = int(vocab_map.get("<|file_sep|>", 1))

    cfg = _tiny_moe_cfg(
        vocab_size=vocab_size,
        bos_token_id=bos_id,
        use_cplm_head=True,
        cplm_dim=32,
        cplm_use_induction=True,
        cplm_use_pmi_prior=True,
        cplm_use_uncertainty_gate=use_uncert_gate,
    )
    model = OrreryForCausalLM(cfg).float().eval()
    assert model.cplm_head is not None
    model.cplm_head.set_unigram_log_prior(torch.linspace(-0.25, 0.25, cfg.vocab_size))

    ckpt_dir = tmp_path / f"ckpt_u{int(use_uncert_gate)}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt_dir, safe_serialization=True)
    for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        src = tok_dir / fname
        if src.is_file():
            shutil.copy2(src, ckpt_dir / fname)

    cfg_dict = cfg.to_dict()
    for pname, _ in model.named_parameters():
        mapped = gguf_tensor_names(pname, cfg_dict)
        if pname.startswith("cplm_head."):
            assert mapped == ()

    # Stock Qwen3 without sidecar flag refuses use_cplm_head=True cleanly
    with pytest.raises(ValueError, match="use_cplm_head=True"):
        check_exportable_config(cfg_dict, allow_attn_value_residual=True, allow_cplm_sidecar=False)

    gguf_out = tmp_path / f"orrery_3x1_pure_u{int(use_uncert_gate)}.gguf"
    info = export_orrery_to_gguf(ckpt_dir, gguf_out, outtype="f32", write_modelfile=False)
    assert info["architecture"] == "glm4moe"
    assert info["cplm_sidecar_path"] is not None
    assert info["cplm_sidecar_tensors"] > 0

    hdr = read_gguf_header(gguf_out)
    assert hdr["metadata"]["general.architecture"] == "glm4moe"
    assert not any("cplm" in tname or "router_gate" in tname for tname in hdr["tensors"]), (
        "Base GGUF must remain 100% pure glm4moe!"
    )
    assert not any("cplm" in kname for kname in hdr["metadata"]), "Base GGUF metadata must remain 100% pure glm4moe!"

    sidecar_path = Path(info["cplm_sidecar_path"])
    assert sidecar_path == tmp_path / f"orrery_3x1_pure_u{int(use_uncert_gate)}.gguf.cplm.safetensors"
    assert sidecar_path.is_file()
    sidecar_sd = load_file(str(sidecar_path))
    with safe_open(str(sidecar_path), framework="pt", device="cpu") as sf:
        sidecar_meta = sf.metadata() or {}
    assert sidecar_meta.get("orrery_cplm_use_uncertainty_gate") == ("1" if use_uncert_gate else "0")

    if use_uncert_gate:
        for req_k in (
            "cplm_head.router_gate_prior",
            "cplm_head.router_gate_fc1.weight",
            "cplm_head.router_gate_fc1.bias",
            "cplm_head.router_gate_fc2.weight",
        ):
            assert req_k in sidecar_sd

    orig_sd = model.state_dict()
    for k, v in orig_sd.items():
        if k.startswith("cplm_head."):
            assert k in sidecar_sd
            assert torch.allclose(v.cpu(), sidecar_sd[k].cpu())

    if not use_uncert_gate:
        # Refuses attn_value_residual_dynamic=True cleanly in both validate_gguf_exportable and export_orrery_to_gguf
        dyn_cfg = _tiny_moe_cfg(
            vocab_size=vocab_size,
            bos_token_id=bos_id,
            attn_value_residual=True,
            attn_value_residual_dynamic=True,
        )
        with pytest.raises(ValueError, match="attn_value_residual_dynamic=True"):
            validate_gguf_exportable(dyn_cfg)

        dyn_ckpt_dir = tmp_path / "dyn_ckpt"
        dyn_ckpt_dir.mkdir(parents=True, exist_ok=True)
        OrreryForCausalLM(dyn_cfg).float().eval().save_pretrained(dyn_ckpt_dir, safe_serialization=True)
        for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
            src = tok_dir / fname
            if src.is_file():
                shutil.copy2(src, dyn_ckpt_dir / fname)
        with pytest.raises(ValueError, match="attn_value_residual_dynamic=True"):
            export_orrery_to_gguf(dyn_ckpt_dir, tmp_path / "refused_dyn.gguf", outtype="f32", write_modelfile=False)


def test_wsm_cosine_weights_and_neural_cathedral_cplm_trace_and_residual_flow(tmp_path: Path) -> None:
    from tokenizers import Tokenizer, models, pre_tokenizers

    w = make_weights(4, "wsm-cosine", None, None)
    assert len(w) == 4
    assert abs(sum(w) - 1.0) < 1e-9
    # Middle steepest-descent cosine checkpoints outweigh start/tail and sum to 1.0
    assert w[1] > w[0] and w[2] > w[3] and all(wi > 0.0 for wi in w)

    # Neural Cathedral trace() & PromptEngine.token_info() residual_flow check (with & without cplm_head)
    inf_path = Path(__file__).resolve().parents[2] / "orrery-zero" / "ops" / "neural_map" / "inference.py"
    mod_name = "neural_map_inf_wave6"
    spec = importlib.util.spec_from_file_location(mod_name, str(inf_path))
    assert spec is not None and spec.loader is not None
    inf_mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = inf_mod
    spec.loader.exec_module(inf_mod)

    dense_plain = OrreryForCausalLM(
        _tiny_moe_cfg(
            vocab_size=64,
            bos_token_id=5,
            num_experts=1,
            num_experts_per_tok=1,
            use_aux_loss_free_router=False,
            use_cplm_head=False,
        )
    ).float().eval()
    dense_cplm = OrreryForCausalLM(
        _tiny_moe_cfg(
            vocab_size=64,
            bos_token_id=5,
            num_experts=1,
            num_experts_per_tok=1,
            use_aux_loss_free_router=False,
            use_cplm_head=True,
            cplm_dim=16,
            cplm_use_uncertainty_gate=True,
        )
    ).float().eval()

    ids = torch.tensor([5, 20, 21, 22, 20, 21], dtype=torch.long)
    tr_plain = inf_mod.trace(dense_plain, ids)
    assert tr_plain.cplm_copy_gate is None

    tr_cplm = inf_mod.trace(dense_cplm, ids)
    assert isinstance(tr_cplm.cplm_copy_gate, np.ndarray)
    assert tr_cplm.cplm_copy_gate.shape == (6,)
    assert bool(np.isfinite(tr_cplm.cplm_copy_gate).all())
    assert bool(((tr_cplm.cplm_copy_gate >= 0.0) & (tr_cplm.cplm_copy_gate <= 1.0)).all())

    # Also verify PromptEngine.token_info() omits cplm_copy_gate from residual_flow when use_cplm_head=False
    # and populates it when use_cplm_head=True!
    vocab = {f"t{i}": i for i in range(64)}
    vocab["<|file_sep|>"] = 5
    del vocab["t5"]
    tok = Tokenizer(models.WordLevel(vocab, unk_token="t3"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.add_special_tokens(["<|file_sep|>"])

    exports_root = tmp_path / "cathedral_exports"
    for ck_name, m_obj in (("plain-0.01B", dense_plain), ("cplm-0.01B", dense_cplm)):
        hf_dir = exports_root / ck_name / "hf"
        hf_dir.mkdir(parents=True)
        m_obj.save_pretrained(str(hf_dir))
        tok.save(str(hf_dir / "tokenizer.json"))
        (exports_root / ck_name / "stage_receipt.json").write_text(
            json.dumps({"global_tokens": 1000, "step": 1, "safetensors_sha256": "cd" * 32}),
            encoding="utf-8",
        )

    eng = inf_mod.PromptEngine(exports_root, precision="fp32", idle_unload_s=0)
    prompt = "<|file_sep|> t20 t21 t22 t20 t21"

    meta_plain = eng.run("plain-0.01B", prompt, max_new_tokens=0)
    info_plain = eng.token_info(meta_plain["run_id"], 4)
    assert "cplm_copy_gate" not in info_plain["residual_flow"]

    meta_cplm = eng.run("cplm-0.01B", prompt, max_new_tokens=0)
    info_cplm = eng.token_info(meta_cplm["run_id"], 4)
    assert "cplm_copy_gate" in info_cplm["residual_flow"]
    assert info_cplm["residual_flow"]["cplm_copy_gate"] == pytest.approx(float(tr_cplm.cplm_copy_gate[4]), abs=1e-5)
    eng.unload()


@pytest.mark.parametrize(
    "softcap,use_pmi,use_uncert_gate,vocab_size,vocab_chunk",
    [
        (0.0, False, False, 300, 64),
        (30.0, True, False, 512, 256),
        (0.0, False, True, 512, 256),
        (30.0, True, True, 512, 256),
        (30.0, True, True, 300, 64),
    ],
)
def test_wave8_l2_vocab_chunked_forward_nll_and_phi_exact_parity_and_gradients(
    softcap: float,
    use_pmi: bool,
    use_uncert_gate: bool,
    vocab_size: int,
    vocab_chunk: int,
) -> None:
    """Verify <1e-5 parity between L2-chunked non-materializing forward_nll and full materializing reference."""
    torch.manual_seed(8008)
    cfg = _tiny_moe_cfg(
        vocab_size=vocab_size,
        logit_softcap=softcap,
        use_cplm_head=True,
        cplm_dim=32,
        cplm_use_induction=True,
        cplm_use_pmi_prior=use_pmi,
        cplm_use_uncertainty_gate=use_uncert_gate,
        cplm_query_tile_size=8,
    )
    model = OrreryForCausalLM(cfg).float()
    assert model.cplm_head is not None
    head = model.cplm_head
    head.vocab_chunk_size = vocab_chunk
    if use_pmi:
        head.set_unigram_log_prior(torch.linspace(-1.2, 0.9, vocab_size))
    if use_uncert_gate and head.router_gate_fc2 is not None:
        with torch.no_grad():
            head.router_gate_fc2.weight.normal_(0.0, 0.12)

    # Multi-doc sequence with `<|file_sep|>` (15), exact 1/2/3-gram repeats, left padding, and masked prompt tile
    xb = torch.tensor(
        [
            [0, 0, 15, 21, 22, 23, 21, 22, 23, 15, 44, 45, 46, 44, 45, 46, 47],
            [15, 71, 72, 73, 71, 72, 73, 74, 15, 90, 91, 92, 90, 91, 92, 93, 2],
        ],
        dtype=torch.long,
    )
    attn_mask = torch.ones_like(xb)
    attn_mask[0, :2] = 0
    shift_labels = xb[:, 1:].contiguous()
    # Mask first 6 target positions (-100) so token-tile 0 is completely masked when chunk_size=4
    masked_labels = shift_labels.clone()
    masked_labels[:, :6] = -100

    h_base = torch.randn(2, xb.shape[1], cfg.hidden_size, dtype=torch.float32) * 0.8
    h_fast = h_base.clone().requires_grad_(True)
    h_ref = h_base.clone().requires_grad_(True)

    ref_model = copy.deepcopy(model)
    assert ref_model.cplm_head is not None
    ref_head = ref_model.cplm_head

    # 1. Non-materializing L2-vocab-chunked forward_nll (`chunk_size=4` exercises skipped -100 prompt tiles!)
    nll_fast, z_fast, gate_fast = head.forward_nll(
        h_fast,
        xb,
        masked_labels,
        model.lm_head.weight,
        attention_mask=attn_mask,
        bos_token_id=15,
        softcap=softcap,
        chunk_size=4,
        use_chunked=True,
        compute_z_loss=True,
    )
    assert z_fast is not None

    # 2. Full-vocab materializing reference (`forward_log_probs` gather + materialized z-loss & phi)
    lp_all_ref, gate_all_ref = ref_head.forward_log_probs(
        h_ref,
        xb,
        ref_model.lm_head.weight,
        attention_mask=attn_mask,
        bos_token_id=15,
        softcap=softcap,
    )
    lp_shift_ref = lp_all_ref[:, :-1, :]
    safe_tgt = masked_labels.clamp(min=0)
    nll_ref_raw = -lp_shift_ref.gather(-1, safe_tgt.unsqueeze(-1)).squeeze(-1)
    valid_mask = masked_labels != -100
    nll_ref = torch.where(valid_mask, nll_ref_raw, torch.zeros_like(nll_ref_raw))

    w_eff_ref = (
        ref_model.lm_head.weight - ref_model.lm_head.weight.mean(dim=0, keepdim=True)
        if use_pmi
        else ref_model.lm_head.weight
    )
    lg_full_ref = torch.matmul(h_ref[:, :-1, :], w_eff_ref.t())
    if softcap > 0.0:
        lg_full_ref = softcap * torch.tanh(lg_full_ref / softcap)
    if use_pmi:
        lg_full_ref = (
            lg_full_ref
            + ref_head.prior_scale * ref_head.unigram_log_prior
            + ref_head.lm_delta_bias
        )
    lse_full_ref = torch.logsumexp(lg_full_ref, dim=-1)
    z_ref = (lse_full_ref.square() * valid_mask.float()).sum() / valid_mask.sum().clamp(min=1)

    max_nll_diff = float((nll_fast - nll_ref).abs().max().item())
    max_z_diff = float((z_fast - z_ref).abs().item())
    max_gate_diff = float((gate_fast - gate_all_ref[:, :-1]).abs().max().item())
    assert max_nll_diff < 1e-5, f"L2-chunked forward_nll diverged from full gather: {max_nll_diff}"
    assert max_z_diff < 1e-5, f"L2-chunked z_loss diverged from full reference: {max_z_diff}"
    assert max_gate_diff < 1e-5, f"L2-chunked copy_gate diverged from full reference: {max_gate_diff}"

    # 3. Explicit `phi` uncertainty-feature parity across normal logits, +/-200 spikes, ties, and -inf entries
    if use_uncert_gate:
        _, _, phi_lm_fast = head._chunked_lse_and_target_logp(
            h_fast[:, :-1, :].detach(),
            model.lm_head.weight.detach(),
            masked_labels,
            chunk_size=5,
            softcap=softcap,
        )
        assert phi_lm_fast is not None
        ln_v = math.log(max(2, vocab_size))
        lp_m = lg_full_ref.detach() - lse_full_ref.detach().unsqueeze(-1)
        p_m = torch.exp(lp_m)
        ent_m = torch.where(p_m > 0.0, -p_m * lp_m, torch.zeros_like(p_m)).sum(dim=-1) / ln_v - 0.50
        t2_m = torch.topk(lg_full_ref.detach(), k=2, dim=-1).values
        u1_m = -(t2_m[..., 0] - lse_full_ref.detach()) / ln_v - 0.40
        amb_m = 0.50 - torch.tanh((t2_m[..., 0] - t2_m[..., 1]).clamp_min(0.0) * 0.35)
        phi_lm_ref = torch.stack([ent_m, u1_m, amb_m], dim=-1)
        phi_diff = float((phi_lm_fast - phi_lm_ref).abs().max().item())
        assert phi_diff < 1e-5, f"L2-chunked phi uncertainty features diverged: {phi_diff}"

        extreme_lg = torch.randn(6, vocab_size, dtype=torch.float32) * 40.0
        extreme_lg[0, 3] = 200.0
        extreme_lg[1, :] = -200.0
        extreme_lg[1, 7] = 200.0
        extreme_lg[2, : vocab_size // 2] = float("-inf")
        extreme_lg[3, :] = 17.5  # exact global tie across sub-blocks
        extreme_lg[4, 10] = 88.0
        extreme_lg[4, 11] = 88.0  # exact intra-block tie
        extreme_lg[5, :-1] = float("-inf")
        ext_lse_ref = torch.logsumexp(extreme_lg, dim=-1)
        ext_lp = extreme_lg - ext_lse_ref.unsqueeze(-1)
        ext_p = torch.exp(ext_lp)
        ext_ent = torch.where(ext_p > 0.0, -ext_p * ext_lp, torch.zeros_like(ext_p)).sum(dim=-1) / ln_v - 0.50
        ext_t2 = torch.topk(extreme_lg, k=2, dim=-1).values
        ext_ref = torch.stack(
            [
                ext_ent,
                -(ext_t2[:, 0] - ext_lse_ref) / ln_v - 0.40,
                0.50 - torch.tanh((ext_t2[:, 0] - ext_t2[:, 1]).clamp_min(0.0) * 0.35),
            ],
            dim=-1,
        )
        ext_lse_fast, ext_fast = head._vocab_chunked_logits_stats(extreme_lg)
        assert torch.isfinite(ext_fast).all()
        assert float((ext_lse_fast - ext_lse_ref).abs().max().item()) < 1e-5
        assert float((ext_fast - ext_ref).abs().max().item()) < 1e-5

    # 4. Exact backward gradient parity on h, lm_head.weight, prior_scale, lm_delta_bias, and router_gate_*
    loss_fast = nll_fast.sum() / valid_mask.sum() + 1e-3 * z_fast
    loss_ref = nll_ref.sum() / valid_mask.sum() + 1e-3 * z_ref
    loss_fast.backward()
    loss_ref.backward()

    assert h_fast.grad is not None and h_ref.grad is not None
    assert float((h_fast.grad - h_ref.grad).abs().max().item()) < 1e-5
    assert model.lm_head.weight.grad is not None and ref_model.lm_head.weight.grad is not None
    assert float((model.lm_head.weight.grad - ref_model.lm_head.weight.grad).abs().max().item()) < 1e-5
    for pname, p_fast in head.named_parameters():
        p_ref = dict(ref_head.named_parameters())[pname]
        if p_ref.grad is not None:
            assert p_fast.grad is not None, f"Missing grad on {pname}"
            g_err = float((p_fast.grad - p_ref.grad).abs().max().item())
            assert g_err < 1e-5, f"Grad mismatch on {pname}: {g_err}"

    # 5. CPU BF16 autocast + OrreryCache incremental decode parity under softcap + PMI + uncertainty_gate
    # Multithreaded CPU bf16 reductions are not bit-stable across the chunked and materialized paths.
    # Pin one thread for this parity check so a real path mismatch still fails the original tolerances.
    model.eval()
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.no_grad():
            with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                ac_nll_only = model(input_ids=xb, labels=xb, return_logits=False, packed_doc_mask=True)
                ac_with_lg = model(input_ids=xb, labels=xb, return_logits=True, packed_doc_mask=True)
            assert ac_nll_only.ce_loss is not None and ac_with_lg.ce_loss is not None
            assert float((ac_nll_only.ce_loss - ac_with_lg.ce_loss).abs().item()) < 1e-5

            # Pure-BF16 non-autocast parity (< 1e-6) between non-materializing forward_nll and base_lm_logits
            bf16_m = copy.deepcopy(model).bfloat16().eval()
            bf16_nll_only = bf16_m(input_ids=xb, labels=xb, return_logits=False, packed_doc_mask=True)
            bf16_with_lg = bf16_m(input_ids=xb, labels=xb, return_logits=True, packed_doc_mask=True)
            assert bf16_nll_only.ce_loss is not None and bf16_with_lg.ce_loss is not None
            assert float((bf16_nll_only.ce_loss - bf16_with_lg.ce_loss).abs().item()) < 1e-6

            seq_dec = torch.tensor([[15, 25, 26, 27, 25, 26, 15, 60, 61, 60, 61]], dtype=torch.long)
            full_dec = model(input_ids=seq_dec, use_cache=False).logits
            cache_dec = OrreryCache()
            pieces = [model(input_ids=seq_dec[:, :4], past_key_values=cache_dec, use_cache=True).logits]
            for ti in range(4, seq_dec.shape[1]):
                pieces.append(model(input_ids=seq_dec[:, ti : ti + 1], past_key_values=cache_dec, use_cache=True).logits)
            cat_dec = torch.cat(pieces, dim=1)
            assert float((full_dec - cat_dec).abs().max().item()) < 1e-4
    finally:
        torch.set_num_threads(previous_threads)


def test_wave8_non_materializing_forward_nll_zero_btv_allocation_bound() -> None:
    """Prove via ATen dispatch interception that forward_nll+backward allocates ZERO [B, T, 32768] tensors."""
    from torch.utils._python_dispatch import TorchDispatchMode

    class _MaxAllocTracker(TorchDispatchMode):
        def __init__(self, vocab_dim: int) -> None:
            super().__init__()
            self.vocab_dim = vocab_dim
            self.max_temp_bytes = 0
            self.btv_allocs: list[tuple[int, ...]] = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
            out = func(*args, **(kwargs or {}))
            tensors = out if isinstance(out, (tuple, list)) else (out,)
            for t in tensors:
                if isinstance(t, torch.Tensor):
                    shp = tuple(int(s) for s in t.shape)
                    # Exclude `[V, D]` weight casts (`ndim == 2 and shp[0] == V and shp[1] <= 256`);
                    # catch ANY token-by-vocab `[N, V]` or `[B, T, V]` tensor (`shp[-1] == V and numel > V * 8`).
                    if len(shp) >= 2 and shp[-1] == self.vocab_dim and t.numel() > self.vocab_dim * 8:
                        self.btv_allocs.append(shp)
                    if len(shp) >= 2 and shp[0] != self.vocab_dim:
                        self.max_temp_bytes = max(self.max_temp_bytes, int(t.numel() * t.element_size()))
            return out

    torch.manual_seed(20261225)
    vocab_size = 32768
    bsz, seq_len, dim = 4, 129, 64
    cfg = _tiny_moe_cfg(
        vocab_size=vocab_size,
        hidden_size=dim,
        intermediate_size=64,
        shared_expert_intermediate_size=64,
        head_dim=16,
        logit_softcap=30.0,
        use_cplm_head=True,
        cplm_dim=32,
        cplm_use_induction=True,
        cplm_use_pmi_prior=True,
        cplm_use_uncertainty_gate=True,
    )
    head = CPLMPointerHead(cfg).float()
    head.set_unigram_log_prior(torch.linspace(-0.5, 0.5, vocab_size))
    lm_w = nn.Parameter(torch.randn(vocab_size, dim, dtype=torch.float32) * 0.02)
    xb = torch.randint(0, vocab_size, (bsz, seq_len), dtype=torch.long)
    xb[:, 0] = 15
    xb[:, 64] = 15
    shift_y = xb[:, 1:].contiguous()
    h = (torch.randn(bsz, seq_len, dim, dtype=torch.float32) * 0.5).requires_grad_(True)

    full_btv_bytes = bsz * (seq_len - 1) * vocab_size * 4  # 64 MiB for single [4, 128, 32768] FP32 tensor
    with _MaxAllocTracker(vocab_dim=vocab_size) as tracker:
        tok_nll, _, _ = head.forward_nll(
            h,
            xb,
            shift_y,
            lm_w,
            bos_token_id=15,
            softcap=30.0,
            chunk_size=256,
            use_chunked=True,
        )
        tok_nll.mean().backward()

    assert tracker.btv_allocs == [], f"forward_nll materialized full-vocab tensor(s): {tracker.btv_allocs}"
    # Scratch buffers are capped at `[min(N, 512), 4096]` FP32 = 8 MiB (<< 64 MiB full [B, T, V])
    assert tracker.max_temp_bytes <= 8 * 1024 * 1024, (
        f"Temporary tensor exceeded 8 MiB L2-chunk cap: {tracker.max_temp_bytes} bytes (full BTV={full_btv_bytes})"
    )


def test_wave8_vc1_tail_chunk_4097_and_chunk1_exact_materialized_oracle_parity() -> None:
    """Regression test for vc==1 tail chunks (e.g. vocab_size=4097, vocab_chunk=4096) against materialized topk(k=2)."""
    # 1. Direct view-aliasing & c2==-inf unit check on vc==1 and vc==0
    x1 = torch.tensor([[12.0], [-3.5]], dtype=torch.float32)
    c1, c2 = _fast_chunk_top2(x1)
    x1.sub_(c1.unsqueeze(-1))
    assert torch.equal(c1, torch.tensor([12.0, -3.5], dtype=torch.float32)), f"vc==1 c1 aliased x1: {c1}"
    assert torch.equal(c2, torch.tensor([float("-inf"), float("-inf")], dtype=torch.float32)), f"vc==1 c2 != -inf: {c2}"
    x0 = torch.empty((2, 0), dtype=torch.float32)
    z1, z2 = _fast_chunk_top2(x0)
    assert z1.shape == (2,) and z2.shape == (2,) and torch.all(z1 == float("-inf")) and torch.all(z2 == float("-inf"))

    # 2. End-to-end vocab_size=4097 (vocab_chunk_size=4096 -> 1-element tail chunk at index 4096)
    #    PLUS pathological vocab_chunk_size=1 on vocab_size=17 (every column is a vc==1 chunk),
    #    checked against an explicit materialized F.linear + softcap*tanh + logsumexp + torch.topk(k=2) oracle.
    for vocab_size, vocab_chunk, tail_mode in (
        (4097, 4096, "argmax"),
        (4097, 4096, "runner_up"),
        (17, 1, "all_vc1"),
    ):
        torch.manual_seed(12345)
        cfg = _tiny_moe_cfg(
            vocab_size=vocab_size,
            logit_softcap=30.0,
            use_cplm_head=True,
            cplm_dim=32,
            cplm_use_induction=True,
            cplm_use_pmi_prior=True,
            cplm_use_uncertainty_gate=True,
            cplm_query_tile_size=8,
        )
        m = OrreryForCausalLM(cfg).float()
        assert m.cplm_head is not None
        head = m.cplm_head
        head.vocab_chunk_size = vocab_chunk
        head.set_unigram_log_prior(torch.linspace(-0.8, 0.8, vocab_size))
        with torch.no_grad():
            assert head.router_gate_fc2 is not None
            head.router_gate_fc2.weight.normal_(0.0, 0.2)
            if tail_mode == "argmax":
                # Tail element 4096 is global argmax across all rows
                head.lm_delta_bias[vocab_size - 1] = 25.0
            elif tail_mode == "runner_up":
                # Element 10 is global argmax (+30), tail element 4096 is global runner-up (+22)
                head.lm_delta_bias[10] = 30.0
                head.lm_delta_bias[vocab_size - 1] = 22.0
            else:
                head.lm_delta_bias.normal_(0.0, 3.0)

        ids = torch.randint(3, vocab_size, (2, 12), dtype=torch.long)
        ids[0, 0] = 15
        ids[1, 0] = 15
        ids[0, 5] = vocab_size - 1  # include tail token in input & target!
        ids[1, 9] = vocab_size - 1
        tgt = ids[:, 1:].contiguous()

        with torch.no_grad():
            h_trunk = m.model(input_ids=ids, use_cache=False, packed_doc_mask=True).last_hidden_state.detach()

        h_fast = h_trunk.clone().requires_grad_(True)
        lse_fast, lp_fast, phi_fast = head._chunked_lse_and_target_logp(
            h_fast[:, :-1, :], m.lm_head.weight, tgt, chunk_size=5, softcap=30.0
        )
        assert phi_fast is not None

        # Explicit materialized full-vocab oracle (never calls _fast_chunk_top2 or _vocab_chunked_logits_stats)
        h_ref = h_trunk.clone().requires_grad_(True)
        w_ref = m.lm_head.weight.detach().clone().requires_grad_(True)
        ps_ref = head.prior_scale.detach().clone().requires_grad_(True)
        db_ref = head.lm_delta_bias.detach().clone().requires_grad_(True)

        w_eff = w_ref - w_ref.mean(dim=0, keepdim=True)
        full_lg = F.linear(h_ref[:, :-1, :], w_eff)
        full_lg = 30.0 * torch.tanh(full_lg / 30.0) + ps_ref * head.unigram_log_prior + db_ref
        lse_oracle = torch.logsumexp(full_lg, dim=-1)
        lp_oracle = full_lg.gather(-1, tgt.unsqueeze(-1)).squeeze(-1) - lse_oracle

        with torch.no_grad():
            ln_v = math.log(max(2, vocab_size))
            lp_d = full_lg.detach() - lse_oracle.detach().unsqueeze(-1)
            p_d = torch.exp(lp_d)
            ent_d = torch.where(p_d > 0.0, -p_d * lp_d, torch.zeros_like(p_d)).sum(dim=-1) / ln_v - 0.50
            t2_d = torch.topk(full_lg.detach(), k=2, dim=-1).values
            u1_d = -(t2_d[..., 0] - lse_oracle.detach()) / ln_v - 0.40
            amb_d = 0.50 - torch.tanh((t2_d[..., 0] - t2_d[..., 1]).clamp_min(0.0) * 0.35)
            phi_oracle = torch.stack([ent_d, u1_d, amb_d], dim=-1)

        assert float((lse_fast - lse_oracle).abs().max().item()) < 1e-5, f"{tail_mode} lse diverged"
        assert float((lp_fast - lp_oracle).abs().max().item()) < 1e-5, f"{tail_mode} lp_target diverged"
        for col in range(3):
            col_err = float((phi_fast[..., col] - phi_oracle[..., col]).abs().max().item())
            assert col_err < 1e-5, f"{tail_mode} phi col {col} diverged: {col_err}"

        # Also verify _vocab_chunked_logits_stats / forward_log_probs and forward_nll match the materialized oracle
        with torch.no_grad():
            lse_vcs, phi_vcs = head._vocab_chunked_logits_stats(full_lg.detach())
            assert float((lse_vcs - lse_oracle.detach()).abs().max().item()) < 1e-5
            assert float((phi_vcs - phi_oracle).abs().max().item()) < 1e-5

        m.zero_grad(set_to_none=True)
        h_nll_fast = h_trunk.clone().requires_grad_(True)
        nll_fast, _, gate_fast = head.forward_nll(
            h_nll_fast, ids, tgt, m.lm_head.weight, bos_token_id=15, softcap=30.0, chunk_size=5
        )
        (nll_fast.mean()).backward()

        # Build independent oracle NLL using lse_oracle, lp_oracle, and phi_oracle
        state_orc = head._prepare_pointer_state(h_ref, ids, bos_token_id=15)
        t_attn_orc = head._tile_pointer_attention(
            state_orc,
            torch.arange(0, tgt.shape[1], device=ids.device, dtype=torch.long),
            slice(0, tgt.shape[1]),
        )
        lw_lm0, lw_sym, lw_ind = head._tile_mixture_gate_logs(
            h_ref[:, :-1, :], lse_oracle, phi_oracle, t_attn_orc["ptr_gate_feats"]
        )
        inp_k = t_attn_orc["inp_k"]
        match_sym = (inp_k.unsqueeze(1) == tgt.unsqueeze(2)) & t_attn_orc["valid_sym"]
        has_sym = match_sym.any(dim=-1)
        mla_sym = t_attn_orc["la_sym"].masked_fill(~match_sym, float("-inf"))
        sym_term = torch.where(
            has_sym,
            lw_sym + torch.logsumexp(torch.where(has_sym.unsqueeze(-1), mla_sym, torch.zeros_like(mla_sym)), dim=-1),
            torch.full_like(t_attn_orc["ls_sym"], float("-inf")),
        )
        nxt_k = t_attn_orc["nxt_k"]
        match_ind = (nxt_k.unsqueeze(1) == tgt.unsqueeze(2)) & t_attn_orc["valid_ind"]
        has_ind = match_ind.any(dim=-1)
        mla_ind = t_attn_orc["la_ind"].masked_fill(~match_ind, float("-inf"))
        ind_term = torch.where(
            has_ind,
            lw_ind + torch.logsumexp(torch.where(has_ind.unsqueeze(-1), mla_ind, torch.zeros_like(mla_ind)), dim=-1),
            torch.full_like(t_attn_orc["ls_ind"], float("-inf")),
        )
        log_w_gen = torch.logsumexp(
            torch.stack([lw_lm0, lw_sym + t_attn_orc["ls_sym"], lw_ind + t_attn_orc["ls_ind"]], dim=-1), dim=-1
        )
        gen_term = log_w_gen + lp_oracle
        lp_mix_orc = torch.where(has_sym, torch.logaddexp(gen_term, sym_term), gen_term)
        lp_mix_orc = torch.where(has_ind, torch.logaddexp(lp_mix_orc, ind_term), lp_mix_orc)
        nll_oracle = -lp_mix_orc
        (nll_oracle.mean()).backward()

        assert float((nll_fast - nll_oracle).abs().max().item()) < 1e-5, f"{tail_mode} forward_nll diverged vs oracle"
        with torch.no_grad():
            lp_full_probs, gate_full = head.forward_log_probs(
                h_trunk, ids, m.lm_head.weight, bos_token_id=15, softcap=30.0
            )
            nll_from_probs = -lp_full_probs[:, :-1, :].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            assert float((nll_from_probs - nll_oracle).abs().max().item()) < 1e-5
            assert float((gate_fast - gate_full[:, :-1]).abs().max().item()) < 1e-5

        assert h_nll_fast.grad is not None and h_ref.grad is not None
        assert float((h_nll_fast.grad - h_ref.grad).abs().max().item()) < 1e-5
        assert m.lm_head.weight.grad is not None and w_ref.grad is not None
        assert float((m.lm_head.weight.grad - w_ref.grad).abs().max().item()) < 1e-5
        assert head.prior_scale.grad is not None and ps_ref.grad is not None
        assert float((head.prior_scale.grad - ps_ref.grad).abs().item()) < 1e-5
        assert head.lm_delta_bias.grad is not None and db_ref.grad is not None
        assert float((head.lm_delta_bias.grad - db_ref.grad).abs().max().item()) < 1e-5
