"""Wave-14B tests: S3 differential donor-LR, selective block/attn-only checkpointing, and Wave-14 lane08 contract fixes.

CPU-only, zero GPU VRAM, zero mmap, zero hardcoded user paths or drive letters.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from unittest import mock

import pytest
import torch
from safetensors.torch import save_file

from orrery import export_gguf, train_lm
from orrery.configuration_orrery import OrreryConfig
from orrery.cplm_lexical import (
    LEX_FORMAT_DENSE_V1,
    SCORE_ENCODING_MKN_U16,
    SCORE_ENCODING_RAW,
    _validate_dense_lexical_tables,
    decode_lexical_tables_csr,
    encode_lexical_tables_csr,
    load_cplm_lexical_sidecar,
)
from orrery.modeling_orrery import OrreryForCausalLM, parse_layer_range_spec
from orrery.muon import HybridMuonAdamW, build_fused_adamw_with_sparse_engram


def _tiny_gqa_moe_cfg(
    *,
    num_trunk_layers: int = 6,
    num_experts: int = 4,
    top_k: int = 1,
    hidden_size: int = 64,
    vocab_size: int = 128,
    use_cplm_head: bool = False,
    **extra,
) -> OrreryConfig:
    return OrreryConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_prelude_layers=0,
        num_trunk_layers=num_trunk_layers,
        num_coda_layers=0,
        num_recursions=1,
        trunk_layer_types=["gqa"] * num_trunk_layers,
        num_experts=num_experts,
        num_experts_per_tok=top_k,
        use_engram=False,
        use_loop_cond=False,
        logit_softcap=0.0,
        max_position_embeddings=64,
        tie_word_embeddings=True,
        resid_dropout=0.0,
        embed_dropout=0.0,
        use_cplm_head=use_cplm_head,
        **extra,
    )


def _base_train_args(*extra_cli: str):
    parser = train_lm.build_arg_parser()
    return parser.parse_args(list(extra_cli))


# ---------------------------------------------------------------------------
# 1. Wave-15 lane01 S3 differential donor-LR schedule
# ---------------------------------------------------------------------------


def test_s3_cli_validation_rejects_invalid_args() -> None:
    for bad_cli in (
        ("--donor-lr-mult", "0.0"),
        ("--donor-lr-mult", "-0.5"),
        ("--donor-lr-mult", "1.5"),
        ("--donor-lr-mult", "nan"),
        ("--donor-lr-mult", "inf"),
        ("--growth-warmup-steps", "-1"),
        ("--donor-lr-mult", "0.35", "--train-expert", "1", "--train-expert-force-route"),
        ("--growth-warmup-steps", "5", "--tune", "cplm-head"),
        ("--growth-warmup-steps", "5", "--world-size", "2"),
    ):
        args = _base_train_args(*bad_cli)
        with pytest.raises(ValueError):
            train_lm._validate_run_args(args)

    ok_args = _base_train_args("--donor-lr-mult", "0.35", "--growth-warmup-steps", "10")
    train_lm._validate_run_args(ok_args)
    assert ok_args.donor_lr_mult == pytest.approx(0.35)
    assert ok_args.growth_warmup_steps == 10


def test_s3_resolve_growth_layer_indices_sources(tmp_path: Path) -> None:
    cfg = _tiny_gqa_moe_cfg(num_trunk_layers=4, num_experts=1)
    model = OrreryForCausalLM(cfg)

    with pytest.raises(ValueError, match="requires growth layer indices"):
        train_lm.resolve_growth_layer_indices(model)

    # explicit --train-layers
    assert train_lm.resolve_growth_layer_indices(model, train_layers_arg="1,3") == [1, 3]

    # growth.json under resume_dir
    resume_dir = tmp_path / "grown"
    resume_dir.mkdir()
    (resume_dir / "growth.json").write_text(json.dumps({"inserted_layer_indices": [0, 2]}), encoding="utf-8")
    assert train_lm.resolve_growth_layer_indices(model, resume_dir=resume_dir) == [0, 2]

    # config.growth_layer_indices takes precedence
    model.config.growth_layer_indices = [1, 2]
    assert train_lm.resolve_growth_layer_indices(model, resume_dir=resume_dir) == [1, 2]


@pytest.mark.parametrize("optimizer_kind", ["muon", "adamw"])
def test_s3_donor_lr_mult_step0_and_warmup_transition(optimizer_kind: str) -> None:
    torch.manual_seed(17)
    cfg = _tiny_gqa_moe_cfg(num_trunk_layers=4, num_experts=1, hidden_size=64, vocab_size=64)
    model = OrreryForCausalLM(cfg)
    model.config.growth_layer_indices = [1, 3]

    growth_ids, donor_ids = train_lm.classify_growth_donor_params(model, [1, 3])
    assert growth_ids and donor_ids
    assert growth_ids.isdisjoint(donor_ids)
    # Tied embedding weight must be classified strictly as donor.
    assert id(model.model.embed_tokens.weight) in donor_ids
    assert id(model.lm_head.weight) in donor_ids

    adam_lr = 1e-3
    muon_lr = 4e-3
    donor_mult = 0.35

    def _build_opt(*, donor_param_ids=None, donor_lr_mult=1.0):
        if optimizer_kind == "muon":
            return HybridMuonAdamW.from_model(
                model,
                adam_lr=adam_lr,
                muon_lr=muon_lr,
                weight_decay=0.05,
                batched_ns=False,
                donor_lr_mult=donor_lr_mult,
                donor_param_ids=donor_param_ids,
            )
        return build_fused_adamw_with_sparse_engram(
            model,
            lr=adam_lr,
            weight_decay=0.05,
            fused=False,
            donor_lr_mult=donor_lr_mult,
            donor_param_ids=donor_param_ids,
        )

    # Case A: W = 0 -> differential LR active from step 0
    opt0 = _build_opt(donor_param_ids=donor_ids, donor_lr_mult=donor_mult)
    for g in opt0.param_groups:
        assert "is_donor" in g
        base = muon_lr if g.get("use_muon", False) else adam_lr
        expected = base * donor_mult if g["is_donor"] else base
        assert g["lr"] == pytest.approx(expected)
        for p in g["params"]:
            assert (id(p) in donor_ids) == g["is_donor"]

    # Case B: W = 2 -> donor frozen for steps 0, 1; unfrozen at step 2 with preserved growth state
    model_w = OrreryForCausalLM(cfg)
    _, d_ids = train_lm.classify_growth_donor_params(model_w, [1, 3])
    frozen_donor = train_lm.freeze_donor_params_for_growth_warmup(model_w, d_ids)
    assert len(frozen_donor) == len(d_ids)

    def _build_opt_w(*, donor_param_ids=None, donor_lr_mult=1.0):
        if optimizer_kind == "muon":
            return HybridMuonAdamW.from_model(
                model_w,
                adam_lr=adam_lr,
                muon_lr=muon_lr,
                weight_decay=0.05,
                batched_ns=False,
                donor_lr_mult=donor_lr_mult,
                donor_param_ids=donor_param_ids,
            )
        return build_fused_adamw_with_sparse_engram(
            model_w,
            lr=adam_lr,
            weight_decay=0.05,
            fused=False,
            donor_lr_mult=donor_lr_mult,
            donor_param_ids=donor_param_ids,
        )

    donor_snap_before = [p.detach().clone() for p in frozen_donor]
    growth_sample = model_w.model.trunk[1].mixer.o_proj.weight
    growth_snap_before = growth_sample.detach().clone()

    opt_w = _build_opt_w()
    x = torch.randint(0, 64, (2, 8))
    for _step in range(2):
        opt_w.zero_grad(set_to_none=True)
        loss = model_w(input_ids=x, labels=x).loss
        loss.backward()
        for p in frozen_donor:
            assert p.grad is None
        opt_w.step()

    # Donor weights untouched; growth weights moved.
    for p, snap in zip(frozen_donor, donor_snap_before):
        assert torch.equal(p, snap)
    assert not torch.equal(growth_sample, growth_snap_before)

    # Snapshot growth optimizer buffer before unfreeze transition
    if optimizer_kind == "muon":
        growth_state_before = {k: v.clone() if torch.is_tensor(v) else v for k, v in opt_w.state[growth_sample].items()}
    else:
        growth_state_before = {
            k: v.clone() if torch.is_tensor(v) else v for k, v in opt_w.core_optimizer.state[growth_sample].items()
        }
    assert growth_state_before

    opt_post, base_lrs, _base_wds, clip_params, _clip_ids, restored = train_lm.unfreeze_donor_and_rebuild_optimizer(
        model_w,
        opt_w,
        frozen_donor_params=frozen_donor,
        donor_param_ids=d_ids,
        donor_lr_mult=donor_mult,
        build_optimizer_fn=_build_opt_w,
    )
    assert restored >= 1
    assert all(p.requires_grad for p in frozen_donor)
    assert len(clip_params) > len(growth_ids)
    # Growth state preserved identically
    post_state_store = opt_post.state if optimizer_kind == "muon" else opt_post.core_optimizer.state
    for k, v in growth_state_before.items():
        if torch.is_tensor(v):
            assert torch.equal(post_state_store[growth_sample][k], v)
        else:
            assert post_state_store[growth_sample][k] == v
    # Donor state is fresh (not yet populated before step 2)
    assert frozen_donor[0] not in post_state_store or not post_state_store[frozen_donor[0]]

    # Check exact LR ratios (including cosine scale preservation via base_lrs * mult)
    cos_mult = 0.6
    for g, blr in zip(opt_post.param_groups, base_lrs):
        g["lr"] = blr * cos_mult
        base = muon_lr if g.get("use_muon", False) else adam_lr
        expected = base * (donor_mult if g["is_donor"] else 1.0) * cos_mult
        assert g["lr"] == pytest.approx(expected)

    # Step 2 updates both donor and growth
    donor_snap_mid = [p.detach().clone() for p in frozen_donor]
    opt_post.zero_grad(set_to_none=True)
    loss2 = model_w(input_ids=x, labels=x).loss
    loss2.backward()
    opt_post.step()
    assert any(not torch.equal(p, snap) for p, snap in zip(frozen_donor, donor_snap_mid))


# ---------------------------------------------------------------------------
# 2. Wave-15B lane08 selective block & attention-only activation checkpointing
# ---------------------------------------------------------------------------


def test_selective_checkpoint_range_parser_and_cli_validation() -> None:
    assert parse_layer_range_spec("1-14") == list(range(1, 15))
    assert parse_layer_range_spec("0, 2, 4-6") == [0, 2, 4, 5, 6]
    assert parse_layer_range_spec("3") == [3]

    for bad in ("", "   ", "-1", "1-", "5-2", "1-2-3", "1-3,2", "0,0", "1,a", "１"):
        with pytest.raises(ValueError):
            parse_layer_range_spec(bad)

    for bad_cli in (
        ("--grad-checkpoint-layers", "1-2"),  # missing --grad-checkpoint
        ("--grad-checkpoint", "--grad-checkpoint-every", "2", "--grad-checkpoint-layers", "1-2"),
        ("--grad-checkpoint", "--grad-checkpoint-mode", "sac", "--grad-checkpoint-attn-layers", "3-4"),
        ("--grad-checkpoint", "--grad-checkpoint-layers", "1-3", "--grad-checkpoint-attn-layers", "3-4"),
        ("--grad-checkpoint", "--grad-checkpoint-attn-layers", "2-4", "--grad-checkpoint-ffn-layers", "4-5"),
        ("--grad-checkpoint", "--grad-checkpoint-layers", "5-2"),
    ):
        args = _base_train_args(*bad_cli)
        with pytest.raises(ValueError):
            train_lm._validate_run_args(args)

    ok = _base_train_args(
        "--grad-checkpoint",
        "--grad-checkpoint-layers",
        "1-2",
        "--grad-checkpoint-attn-layers",
        "3-4",
        "--grad-checkpoint-ffn-layers",
        "5",
    )
    train_lm._validate_run_args(ok)
    receipt = train_lm._fit_receipt(ok, None)
    assert receipt["grad_checkpoint_layers"] == "1-2"
    assert receipt["grad_checkpoint_attn_layers"] == "3-4"
    assert receipt["grad_checkpoint_ffn_layers"] == "5"


def test_selective_checkpoint_exact_fp32_parity_and_recompute_counts() -> None:
    torch.manual_seed(23)
    cfg = _tiny_gqa_moe_cfg(num_trunk_layers=6, num_experts=4, top_k=1, hidden_size=32, vocab_size=64)
    base_model = OrreryForCausalLM(cfg).float()
    base_model.freeze_for_expert(1, train_router=False, offload_inactive_experts=True, force_active=True)

    ckpt_model = OrreryForCausalLM(cfg).float()
    ckpt_model.load_state_dict(base_model.state_dict())
    ckpt_model.freeze_for_expert(1, train_router=False, offload_inactive_experts=True, force_active=True)
    ckpt_model.activation_checkpointing_enable()
    plan = train_lm.apply_explicit_selective_checkpoint(
        ckpt_model,
        full_layers="1-2",
        attn_layers="3-4",
        ffn_layers="5",
    )
    assert plan == ["none", "full_block", "full_block", "attn_only", "attn_only", "ffn_only"]

    x = torch.randint(0, 64, (2, 10))
    base_loss = base_model(input_ids=x, labels=x).loss
    base_loss.backward()

    # Instrument mixer & ffn calls during forward+backward on ckpt_model to verify selective recomputation.
    mixer_calls = [0] * 6
    ffn_calls = [0] * 6
    hooks = []
    for i, blk in enumerate(ckpt_model.model.trunk):
        def _mk_hook(arr, idx):
            def _h(_m, _inp):
                arr[idx] += 1
            return _h
        hooks.append(blk.mixer.register_forward_pre_hook(_mk_hook(mixer_calls, i)))
        hooks.append(blk.ffn.register_forward_pre_hook(_mk_hook(ffn_calls, i)))
    try:
        ckpt_loss = ckpt_model(input_ids=x, labels=x).loss
        ckpt_loss.backward()
    finally:
        for h in hooks:
            h.remove()

    # Exact FP32 loss and gradient parity (0.000000 diff).
    assert float((ckpt_loss - base_loss).abs().item()) == 0.0
    max_grad_diff = 0.0
    for (n1, p1), (n2, p2) in zip(base_model.named_parameters(), ckpt_model.named_parameters()):
        assert n1 == n2
        assert (p1.grad is None) == (p2.grad is None)
        if p1.grad is not None:
            diff = float((p1.grad - p2.grad).abs().max().item())
            if diff > max_grad_diff:
                max_grad_diff = diff
    assert max_grad_diff == 0.0

    # Re-entry verification: 1 = forward only, 2 = forward + backward recompute.
    assert mixer_calls == [1, 2, 2, 2, 2, 1]
    assert ffn_calls == [1, 2, 2, 1, 1, 2]


def test_selective_checkpoint_rejects_overlap_and_bad_index() -> None:
    cfg = _tiny_gqa_moe_cfg(num_trunk_layers=4, num_experts=1)
    model = OrreryForCausalLM(cfg)
    model.activation_checkpointing_enable()
    with pytest.raises(ValueError, match="mutually exclusive"):
        train_lm.apply_explicit_selective_checkpoint(model, full_layers="0-1", attn_layers="1-2")
    with pytest.raises(ValueError, match="out of range"):
        train_lm.apply_explicit_selective_checkpoint(model, attn_layers="4")


# ---------------------------------------------------------------------------
# 3. Wave-14 lane08 cross-repo contract fixes & R2 hardening
# ---------------------------------------------------------------------------


def _sample_csr_tables(*, score_encoding: str = SCORE_ENCODING_RAW, vocab_size: int = 32, top_k: int = 4):
    uni_keys = torch.tensor([1, 2], dtype=torch.int64)
    uni_ids = torch.tensor([[3, 4, vocab_size, vocab_size], [5, vocab_size, vocab_size, vocab_size]], dtype=torch.int32)
    bi_keys = torch.tensor([(1 << 32) | 2], dtype=torch.int64)
    bi_ids = torch.tensor([[6, vocab_size, vocab_size, vocab_size]], dtype=torch.int32)
    if score_encoding == SCORE_ENCODING_MKN_U16:
        uni_cnts = torch.tensor([[0.5, 0.25, 0.0, 0.0], [0.125, 0.0, 0.0, 0.0]], dtype=torch.float32)
        bi_cnts = torch.tensor([[0.25, 0.0, 0.0, 0.0]], dtype=torch.float32)
    else:
        uni_cnts = torch.tensor([[10.0, 2.0, 0.0, 0.0], [7.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
        bi_cnts = torch.tensor([[4.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    return encode_lexical_tables_csr(
        uni_keys=uni_keys,
        uni_ids=uni_ids,
        uni_cnts=uni_cnts,
        bi_keys=bi_keys,
        bi_ids=bi_ids,
        bi_cnts=bi_cnts,
        vocab_size=vocab_size,
        top_k=top_k,
        score_encoding=score_encoding,
    )


def test_lane08_ranks_7_13_14_25_csr_metadata_validation() -> None:
    # encode_lexical_tables_csr with mkn_u16_v1 emits orrery_cplm_use_mkn_backoff="1"
    mkn_t, mkn_m = _sample_csr_tables(score_encoding=SCORE_ENCODING_MKN_U16)
    assert mkn_m["orrery_cplm_use_mkn_backoff"] == "1"
    decode_lexical_tables_csr(mkn_t, mkn_m, expected_vocab_size=32, expected_top_k=4)

    # Rank 7 / 13 / 14: dirichlet + mkn mutual exclusion & mkn_flag <-> mkn_u16_v1 equivalence
    bad_dual = dict(mkn_m, orrery_cplm_use_dirichlet_backoff="1")
    with pytest.raises(ValueError, match="mutually exclusive"):
        decode_lexical_tables_csr(mkn_t, bad_dual)

    bad_missing_flag = {k: v for k, v in mkn_m.items() if k != "orrery_cplm_use_mkn_backoff"}
    with pytest.raises(ValueError, match="orrery_cplm_use_mkn_backoff"):
        decode_lexical_tables_csr(mkn_t, bad_missing_flag)

    bad_mkn_zero = dict(mkn_m, orrery_cplm_use_mkn_backoff="0")
    with pytest.raises(ValueError, match="orrery_cplm_use_mkn_backoff"):
        decode_lexical_tables_csr(mkn_t, bad_mkn_zero)

    raw_t, raw_m = _sample_csr_tables(score_encoding=SCORE_ENCODING_RAW)
    bad_mkn_as_raw = dict(raw_m, orrery_cplm_use_mkn_backoff="1")
    with pytest.raises(ValueError, match="score_encoding"):
        decode_lexical_tables_csr(raw_t, bad_mkn_as_raw)

    # Rank 25: negative tokens_read & min_count <= 0 rejected; tokens_read=0, min_count=1 accepted
    ok_prov = dict(raw_m, orrery_cplm_lex_tokens_read="0", orrery_cplm_lex_min_count="1")
    decode_lexical_tables_csr(raw_t, ok_prov)
    for bad_key, bad_val in (
        ("orrery_cplm_lex_tokens_read", "-1"),
        ("orrery_cplm_lex_tokens_read", "abc"),
        ("orrery_cplm_lex_min_count", "0"),
        ("orrery_cplm_lex_min_count", "-3"),
    ):
        with pytest.raises(ValueError):
            decode_lexical_tables_csr(raw_t, dict(raw_m, **{bad_key: bad_val}))


def test_lane08_ranks_2_3_dense_v1_rejects_mkn_skip_morph(tmp_path: Path) -> None:
    vocab_size = 32
    dense_t = {
        "cplm_head.lex_uni_keys": torch.tensor([1], dtype=torch.int64),
        "cplm_head.lex_uni_ids": torch.tensor([[2, vocab_size]], dtype=torch.int32),
        "cplm_head.lex_uni_cnts": torch.tensor([[5.0, 0.0]], dtype=torch.float32),
        "cplm_head.lex_bi_keys": torch.empty(0, dtype=torch.int64),
        "cplm_head.lex_bi_ids": torch.empty((0, 2), dtype=torch.int32),
        "cplm_head.lex_bi_cnts": torch.empty((0, 2), dtype=torch.float32),
    }
    base_meta = {
        "orrery_cplm_lex_format": LEX_FORMAT_DENSE_V1,
        "orrery_cplm_use_novel_lexical_mem": "1",
        "orrery_cplm_lex_vocab_size": str(vocab_size),
        "orrery_cplm_lexical_top_k": "2",
        "orrery_cplm_lex_score_encoding": SCORE_ENCODING_RAW,
    }
    _validate_dense_lexical_tables(dense_t, base_meta)
    for extra in (
        {"orrery_cplm_use_mkn_backoff": "1", "orrery_cplm_lex_score_encoding": SCORE_ENCODING_MKN_U16},
        {"orrery_cplm_use_skip_bigram": "1"},
        {"orrery_cplm_use_subword_morphology": "1"},
    ):
        with pytest.raises(ValueError, match="dense_v1"):
            _validate_dense_lexical_tables(dense_t, dict(base_meta, **extra))

    # Also through load_cplm_lexical_sidecar
    sidecar = tmp_path / "dense_bad.gguf.cplm.safetensors"
    save_file(dense_t, str(sidecar), metadata=dict(base_meta, orrery_cplm_use_mkn_backoff="1", orrery_cplm_lex_score_encoding=SCORE_ENCODING_MKN_U16))
    with pytest.raises(ValueError, match="dense_v1"):
        load_cplm_lexical_sidecar(sidecar, allowed_root=tmp_path)

    # Also through export_gguf.export_orrery_to_gguf
    for bad_flag in (
        {"cplm_use_mkn_backoff": True},
        {"cplm_use_skip_bigram": True},
        {"cplm_use_subword_morphology": True},
    ):
        ckpt_dir = tmp_path / ("ckpt_" + "_".join(bad_flag.keys()))
        ckpt_dir.mkdir()
        _write_minimal_tokenizer(ckpt_dir, vocab_size=32)
        cfg = _tiny_gqa_moe_cfg(
            num_trunk_layers=2,
            num_experts=1,
            hidden_size=32,
            vocab_size=32,
            use_cplm_head=True,
            cplm_use_induction=True,
            cplm_use_uncertainty_gate=True,
            cplm_use_novel_lexical_mem=True,
            cplm_lexical_top_k=4,
            **bad_flag,
        )
        m = OrreryForCausalLM(cfg)
        if bad_flag.get("cplm_use_subword_morphology"):
            assert m.cplm_head is not None
            stems = torch.full((32,), -1, dtype=torch.int16)
            stems[3] = 0
            stems[4] = 0
            m.cplm_head.morph_stem_of_tok = stems
            m.cplm_head.morph_indptr = torch.tensor([0, 2], dtype=torch.uint16)
            m.cplm_head.morph_members = torch.tensor([3, 4], dtype=torch.uint16)
        m.save_pretrained(str(ckpt_dir), safe_serialization=True)
        out_gguf = ckpt_dir / "out.gguf"
        with pytest.raises(ValueError, match="dense_v1"):
            export_gguf.export_orrery_to_gguf(
                ckpt_dir, out_gguf, outtype="f32", write_modelfile=False, cplm_lex_format="dense_v1"
            )


def _write_minimal_tokenizer(out_dir: Path, vocab_size: int = 32) -> None:
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2}
    for i in range(3, vocab_size):
        vocab[f"t{i}"] = i
    tok_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {"id": 0, "content": "<pad>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": 1, "content": "<s>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": 2, "content": "</s>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        ],
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True},
        "post_processor": None,
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
    }
    (out_dir / "tokenizer.json").write_text(json.dumps(tok_json), encoding="utf-8")
    (out_dir / "tokenizer_config.json").write_text(
        json.dumps({"bos_token": "<s>", "eos_token": "</s>", "pad_token": "<pad>"}),
        encoding="utf-8",
    )


def test_windows_mixed_case_weight_map_unloaded_inactive_experts(tmp_path: Path) -> None:
    torch.manual_seed(31)
    cfg = _tiny_gqa_moe_cfg(num_trunk_layers=2, num_experts=4, top_k=1, hidden_size=32, vocab_size=64)
    model = OrreryForCausalLM(cfg).float()
    # Drop tied lm_head.weight when writing safetensors shards (standard HF tied-weight layout).
    sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items() if k != "lm_head.weight"}

    ckpt_dir = tmp_path / "sharded_mixed_case"
    ckpt_dir.mkdir()
    keys = sorted(sd.keys())
    mid = len(keys) // 2
    s1_name = "Model-00001-of-00002.safetensors"
    s2_name = "Model-00002-of-00002.safetensors"
    s1 = {k: sd[k] for k in keys[:mid]}
    s2 = {k: sd[k] for k in keys[mid:]}
    save_file(s1, str(ckpt_dir / s1_name), metadata={"format": "pt"})
    save_file(s2, str(ckpt_dir / s2_name), metadata={"format": "pt"})
    wm = {k: (s1_name if k in s1 else s2_name) for k in keys}
    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": wm}, indent=2),
        encoding="utf-8",
    )
    cfg.save_pretrained(str(ckpt_dir))

    loaded = OrreryForCausalLM.from_pretrained(str(ckpt_dir), active_routed_expert_only=2)
    loaded_sd = loaded.state_dict()
    for k, ref in sd.items():
        if ".ffn.experts." in k and ".ffn.experts.2." not in k:
            assert loaded_sd[k].untyped_storage().device.type == "meta"
        else:
            assert loaded_sd[k].untyped_storage().device.type == "cpu", f"Skipped key {k}"
            assert torch.equal(loaded_sd[k], ref), f"Mismatch for {k}"


def test_export_gguf_backup_unlinked_after_keep_unquantized_replace(tmp_path: Path) -> None:
    src = Path(export_gguf.__file__).read_text(encoding="utf-8")
    keep_pos = src.index("if quantize and keep_unquantized and tmp_base_gguf.exists():")
    unlink_pos = src.index("backup_gguf.unlink()")
    assert keep_pos < unlink_pos, "backup_gguf.unlink() must run AFTER keep_unquantized os.replace()"

    # Verify rollback also works if keep_unquantized os.replace fails:
    ckpt_dir = tmp_path / "ckpt_rollback"
    ckpt_dir.mkdir()
    _write_minimal_tokenizer(ckpt_dir, vocab_size=32)
    cfg = _tiny_gqa_moe_cfg(num_trunk_layers=2, num_experts=1, hidden_size=32, vocab_size=32, use_cplm_head=True)
    m = OrreryForCausalLM(cfg)
    m.save_pretrained(str(ckpt_dir), safe_serialization=True)
    out_q = tmp_path / "out_q.gguf"
    old_bytes = b"OLD_GGUF_SENTINEL"
    out_q.write_bytes(old_bytes)

    real_replace = os.replace
    real_which = export_gguf.shutil.which

    def _fake_quant_run(cmd, *a, **kw):
        # Write fake quantized output to the output argument of llama-quantize.
        Path(cmd[-2]).write_bytes(b"NEW_QUANT")
        return mock.Mock(returncode=0, stdout="", stderr="")

    def _fail_keep_unquant(src_p, dst_p):
        if Path(dst_p).name == "out_q.f16.tmp.gguf":
            raise OSError("simulated keep_unquantized failure")
        return real_replace(src_p, dst_p)

    with (
        mock.patch.object(export_gguf.shutil, "which", side_effect=lambda name: "llama-quantize" if name == "llama-quantize" else real_which(name)),
        mock.patch.object(export_gguf.subprocess, "run", side_effect=_fake_quant_run),
        mock.patch.object(export_gguf.os, "replace", side_effect=_fail_keep_unquant),
    ):
        with pytest.raises(OSError, match="simulated keep_unquantized failure"):
            export_gguf.export_orrery_to_gguf(
                ckpt_dir,
                out_q,
                outtype="f16",
                write_modelfile=False,
                quantize="Q4_K_M",
                keep_unquantized=True,
                cplm_lex_format="dense_v1",
            )

    assert out_q.read_bytes() == old_bytes
    assert not list(tmp_path.glob("*.bak"))


# ---------------------------------------------------------------------------
# 4. Wave-14B R2 review regression tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_name,warmup_w,saved_step,donor_mult,explicit_unfrozen",
    [
        ("mid_warmup", 4, 2, 0.35, False),
        ("at_w_pre_unfreeze", 3, 3, 0.35, False),
        ("at_w_post_unfreeze", 3, 3, 0.35, True),
        ("post_w_mult_035_legacy_fallback", 2, 5, 0.35, None),
        ("post_w_mult_100", 2, 5, 1.0, True),
    ],
)
def test_s3_save_and_resume_identical_flags(
    tmp_path: Path,
    case_name: str,
    warmup_w: int,
    saved_step: int,
    donor_mult: float,
    explicit_unfrozen: bool | None,
) -> None:
    from orrery.checkpointing import load_training_state, save_training_state

    torch.manual_seed(42)
    cfg = _tiny_gqa_moe_cfg(num_trunk_layers=4, num_experts=1, hidden_size=32, vocab_size=32)
    cfg.growth_layer_indices = [1, 3]
    run_dir = tmp_path / f"s3_{case_name}"
    run_dir.mkdir()
    _write_minimal_tokenizer(run_dir, vocab_size=32)
    manifest_p = run_dir / "manifest.json"
    tok_sha = __import__("orrery.checkpointing", fromlist=["compute_tokenizer_sha256"]).compute_tokenizer_sha256(run_dir)
    manifest_p.write_text(json.dumps({"tokenizer_sha256": tok_sha}), encoding="utf-8")

    # Build source model/optimizer matching exact pre/post unfreeze state.
    src_model = OrreryForCausalLM(cfg).float()
    _, donor_ids = train_lm.classify_growth_donor_params(src_model, [1, 3])
    is_post = bool(explicit_unfrozen) if explicit_unfrozen is not None else (saved_step > warmup_w)
    if not is_post:
        train_lm.freeze_donor_params_for_growth_warmup(src_model, donor_ids)
        src_opt = HybridMuonAdamW.from_model(src_model, adam_lr=1e-3, muon_lr=4e-3, batched_ns=False)
    else:
        src_opt = HybridMuonAdamW.from_model(
            src_model,
            adam_lr=1e-3,
            muon_lr=4e-3,
            batched_ns=False,
            donor_lr_mult=donor_mult,
            donor_param_ids=donor_ids if donor_mult < 1.0 else None,
        )
    # Run one step so optimizer state tensors are populated.
    x = torch.randint(0, 32, (2, 6))
    src_opt.zero_grad(set_to_none=True)
    src_model(input_ids=x, labels=x).loss.backward()
    src_opt.step()

    extra: dict[str, object] = {}
    if explicit_unfrozen is not None:
        extra["s3_donor_unfrozen"] = explicit_unfrozen
    ckpt_path = run_dir / "state.pt"
    save_training_state(
        ckpt_path,
        step=saved_step,
        tokens_seen=saved_step * 12,
        model=src_model,
        optimizer=src_opt,
        loader=None,
        tokenizer_dir=run_dir,
        manifest_path=manifest_p,
        extra=extra,
    )

    # Resume with IDENTICAL warmup_w and donor_mult using peek_s3_resume_unfrozen.
    resumed_unfrozen = train_lm.peek_s3_resume_unfrozen(ckpt_path, growth_warmup_steps=warmup_w)
    assert resumed_unfrozen is is_post

    dst_model = OrreryForCausalLM(cfg).float()
    _, dst_donor_ids = train_lm.classify_growth_donor_params(dst_model, [1, 3])
    frozen_list: list[torch.nn.Parameter] = []
    if not resumed_unfrozen:
        frozen_list = train_lm.freeze_donor_params_for_growth_warmup(dst_model, dst_donor_ids)
        dst_opt = HybridMuonAdamW.from_model(dst_model, adam_lr=1e-3, muon_lr=4e-3, batched_ns=False)
    else:
        dst_opt = HybridMuonAdamW.from_model(
            dst_model,
            adam_lr=1e-3,
            muon_lr=4e-3,
            batched_ns=False,
            donor_lr_mult=donor_mult,
            donor_param_ids=dst_donor_ids if donor_mult < 1.0 else None,
        )
    resumed = load_training_state(
        ckpt_path,
        model=dst_model,
        optimizer=dst_opt,
        loader=None,
        tokenizer_dir=run_dir,
        manifest_path=manifest_p,
        restore_rng=False,
    )
    assert resumed["step"] == saved_step

    if case_name == "at_w_pre_unfreeze":
        # Immediate transition at step == W unfreezes donor and keeps growth states.
        dst_opt._sr_triton_counter = 77
        new_opt, _, _, _, _, restored = train_lm.unfreeze_donor_and_rebuild_optimizer(
            dst_model,
            dst_opt,
            frozen_donor_params=frozen_list,
            donor_param_ids=dst_donor_ids,
            donor_lr_mult=donor_mult,
            build_optimizer_fn=lambda *, donor_param_ids, donor_lr_mult: HybridMuonAdamW.from_model(
                dst_model,
                adam_lr=1e-3,
                muon_lr=4e-3,
                batched_ns=False,
                donor_lr_mult=donor_lr_mult,
                donor_param_ids=donor_param_ids,
            ),
        )
        assert restored >= 1
        assert getattr(new_opt, "_sr_triton_counter", None) == 77
        assert all(p.requires_grad for p in dst_model.parameters())


def test_r2_range_caps_growth_json_guards_instance_dict_and_strict_mkn_flag(tmp_path: Path) -> None:
    # 1. Range/index DoS caps
    for huge in ("0-999999999", "1" * 5000, "4097", "10-4097"):
        with pytest.raises(ValueError):
            parse_layer_range_spec(huge)
    cfg = _tiny_gqa_moe_cfg(num_trunk_layers=2, num_experts=1)
    m_a = OrreryForCausalLM(cfg)
    with pytest.raises(ValueError, match="invalid layer index"):
        train_lm.resolve_growth_layer_indices(m_a, train_layers_arg="1234567")

    # 2. growth.json size & non-dict root guards
    bad_dir = tmp_path / "bad_growth"
    bad_dir.mkdir()
    (bad_dir / "growth.json").write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        train_lm.resolve_growth_layer_indices(m_a, resume_dir=bad_dir)
    (bad_dir / "growth.json").write_bytes(b" " * (16 * 1024 * 1024 + 1))
    with pytest.raises(ValueError, match="16 MiB"):
        train_lm.resolve_growth_layer_indices(m_a, resume_dir=bad_dir)

    # 3. checkpoint_partial_layers is an instance dict & _run_block unwraps _orig_mod
    m_b = OrreryForCausalLM(cfg)
    assert m_a.model.checkpoint_partial_layers is not m_b.model.checkpoint_partial_layers
    m_a.activation_checkpointing_enable()
    train_lm.apply_explicit_selective_checkpoint(m_a, attn_layers="0")
    assert m_b.model.checkpoint_partial_layers == {}

    class _FakeCompiledBlock(torch.nn.Module):
        def __init__(self, inner_blk):
            super().__init__()
            self._orig_mod = inner_blk

        def forward(self, *a, **kw):
            return self._orig_mod(*a, **kw)

    orig_blk0 = m_a.model.trunk[0]
    m_a.model.trunk[0] = _FakeCompiledBlock(orig_blk0)
    pre_calls = [0]
    h = orig_blk0.mixer.register_forward_pre_hook(lambda _m, _i: pre_calls.__setitem__(0, pre_calls[0] + 1))
    try:
        x = torch.randint(0, cfg.vocab_size, (2, 6))
        m_a(input_ids=x, labels=x).loss.backward()
    finally:
        h.remove()
    assert pre_calls[0] == 2

    # 4. Strict binary orrery_cplm_use_mkn_backoff & bounded repr truncation
    raw_t, raw_m = _sample_csr_tables(score_encoding=SCORE_ENCODING_RAW)
    for bad_flag in ("true", "2", "yes"):
        with pytest.raises(ValueError, match="expected '0' or '1'"):
            decode_lexical_tables_csr(raw_t, dict(raw_m, orrery_cplm_use_mkn_backoff=bad_flag))
    with pytest.raises(ValueError) as exc_info:
        decode_lexical_tables_csr(raw_t, dict(raw_m, orrery_cplm_use_mkn_backoff="x" * 200))
    assert len(str(exc_info.value)) < 200

