"""Tests for SEAL shared-expert DPO/SFT tuning, posttrain_code --allow-agent-markers, and silent-expert-death diagnostics."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from orrery import formats, posttrain_code, posttrain_preferences, verify_coder_growth
from orrery.configuration_orrery import OrreryConfig
from orrery.modeling_orrery import OrreryForCausalLM
from orrery.sparse_adapters import (
    configure_shared_expert,
    load_sparse_parameter_state,
    promote_trainable_to_fp32,
    restore_param_dtypes,
    sparse_parameter_state,
)


def _make_tiny_tokenizer(path: Path) -> PreTrainedTokenizerFast:
    raw = Tokenizer(models.BPE(unk_token=formats.UNK))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    raw.train_from_iterator(
        [
            "Write a function that adds two numbers. def add(a, b): return a + b",
            "Fix the bug and run tests. plan step check result ok error bad",
        ],
        trainers.BpeTrainer(
            vocab_size=340,
            special_tokens=list(formats.SPECIAL_TOKENS),
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        ),
    )
    hf_tok = PreTrainedTokenizerFast(
        tokenizer_object=raw,
        bos_token=formats.BOS,
        eos_token=formats.EOS,
        pad_token=formats.PAD,
        unk_token=formats.UNK,
    )
    hf_tok.save_pretrained(path)
    return hf_tok


def _make_tiny_moe(
    path: Path,
    *,
    num_experts: int = 3,
    dtype: torch.dtype = torch.float32,
    use_aux_loss_free_router: bool | None = None,
    router_aux_loss_coef: float = 0.0,
) -> OrreryForCausalLM:
    path.mkdir(parents=True, exist_ok=True)
    hf_tok = _make_tiny_tokenizer(path)
    use_alf = (num_experts > 1) if use_aux_loss_free_router is None else use_aux_loss_free_router
    cfg = OrreryConfig(
        vocab_size=len(hf_tok),
        hidden_size=32,
        intermediate_size=64,
        num_prelude_layers=1,
        num_trunk_layers=2,
        num_coda_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        num_experts=num_experts,
        num_experts_per_tok=2 if num_experts > 1 else 1,
        use_engram=False,
        num_recursions=1,
        router_aux_loss_coef=router_aux_loss_coef,
        use_aux_loss_free_router=use_alf,
        tie_word_embeddings=True,
    )
    torch.manual_seed(123)
    model = OrreryForCausalLM(cfg).to(dtype=dtype)
    model.save_pretrained(path, safe_serialization=True)
    return model


def test_configure_shared_expert_scope_and_fp32_promotion(tmp_path: Path):
    ckpt = tmp_path / "moe_bf16"
    _make_tiny_moe(ckpt, num_experts=3, dtype=torch.bfloat16)
    model = OrreryForCausalLM.from_pretrained(ckpt, local_files_only=True, torch_dtype="auto")

    counts_out = configure_shared_expert(model, outputs_only=True)
    trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
    assert len(trainable_names) == 4  # 1 prelude + 2 trunk + 1 coda
    assert all(n.endswith(".ffn.shared_expert.down_proj.weight") for n in trainable_names)
    assert all(".ffn.experts." not in n and ".router." not in n for n in trainable_names)
    assert counts_out["outputs_only"] == 1
    assert counts_out["trainable"] > 0 and counts_out["frozen"] > counts_out["trainable"]

    orig = promote_trainable_to_fp32(model)
    assert set(orig.keys()) == trainable_names
    for name, param in model.named_parameters():
        if name in trainable_names:
            assert param.dtype == torch.float32
        else:
            assert param.dtype == torch.bfloat16

    restore_param_dtypes(model, orig)
    for name, param in model.named_parameters():
        if name in trainable_names:
            assert param.dtype == torch.bfloat16

    counts_full = configure_shared_expert(model, outputs_only=False)
    full_names = {n for n, p in model.named_parameters() if p.requires_grad}
    assert len(full_names) == 12  # gate_proj, up_proj, down_proj across 4 layers
    assert counts_full["outputs_only"] == 0
    assert counts_full["trainable"] == 3 * counts_out["trainable"]


def test_configure_shared_expert_rejects_dense(tmp_path: Path):
    ckpt = tmp_path / "dense"
    _make_tiny_moe(ckpt, num_experts=1)
    model = OrreryForCausalLM.from_pretrained(ckpt, local_files_only=True)
    with pytest.raises(ValueError, match="routed experts"):
        configure_shared_expert(model, outputs_only=True)


def test_posttrain_preferences_shared_expert_outputs_resume_and_isolation(tmp_path: Path):
    base = tmp_path / "moe_base"
    _make_tiny_moe(base, num_experts=3, dtype=torch.float32)

    train_jsonl = tmp_path / "dpo_train.jsonl"
    val_jsonl = tmp_path / "dpo_val.jsonl"
    train_rows = [
        {"prompt": "write add function", "chosen": "<think> plan step </think> def add return x", "rejected": "bad error"},
        {"prompt": "fix bug test", "chosen": "<think> check step </think> fix result ok", "rejected": "no bad"},
    ]
    val_rows = [
        {"prompt": "hello world check", "chosen": "<think> plan </think> answer ok", "rejected": "error no"},
    ]
    train_jsonl.write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")
    val_jsonl.write_text("\n".join(json.dumps(r) for r in val_rows) + "\n", encoding="utf-8")

    out = tmp_path / "dpo_out"
    # Step 1 with stop-after-step
    res1 = posttrain_preferences.main([
        "--model", str(base),
        "--train", str(train_jsonl),
        "--validation", str(val_jsonl),
        "--out", str(out),
        "--tune", "shared-expert-outputs",
        "--allow-agent-markers",
        "--steps", "2",
        "--stop-after-step", "1",
        "--batch-size", "1",
        "--grad-accum", "2",
        "--max-length", "128",
        "--lr", "1e-3",
        "--warmup", "0",
        "--eval-every", "1",
        "--save-every", "1",
        "--log-every", "1",
        "--device", "cpu",
        "--attn-backend", "math",
    ])
    assert res1["stopped"] is True
    assert res1["step"] == 1
    saved_state = torch.load(out / "state.pt", map_location="cpu", weights_only=False)
    assert saved_state["model_state_kind"] == "shared-expert-outputs"
    assert len(saved_state["model"]) == 4

    # Resume to completion
    res2 = posttrain_preferences.main([
        "--model", str(base),
        "--train", str(train_jsonl),
        "--validation", str(val_jsonl),
        "--out", str(out),
        "--resume", str(out / "state.pt"),
        "--tune", "shared-expert-outputs",
        "--allow-agent-markers",
        "--steps", "2",
        "--batch-size", "1",
        "--grad-accum", "2",
        "--max-length", "128",
        "--lr", "1e-3",
        "--warmup", "0",
        "--eval-every", "1",
        "--save-every", "1",
        "--log-every", "1",
        "--device", "cpu",
        "--attn-backend", "math",
    ])
    assert res2["step"] == 2
    assert res2["tune"] == "shared-expert-outputs"

    # Verify ONLY shared_expert.down_proj changed; routed experts, routers, and trunk are bit-identical!
    m_base = OrreryForCausalLM.from_pretrained(base, local_files_only=True)
    m_last = OrreryForCausalLM.from_pretrained(out / "last", local_files_only=True)
    moved = []
    for (n0, p0), (n1, p1) in zip(m_base.named_parameters(), m_last.named_parameters(), strict=True):
        assert n0 == n1
        if n0.endswith(".ffn.shared_expert.down_proj.weight"):
            assert not torch.equal(p0, p1), f"Expected trainable tensor {n0} to move"
            moved.append(n0)
        else:
            assert torch.equal(p0, p1), f"Frozen tensor {n0} unexpectedly mutated!"
    assert len(moved) == 4


def test_posttrain_code_allow_agent_markers_and_shared_expert(tmp_path: Path):
    base = tmp_path / "moe_base"
    _make_tiny_moe(base, num_experts=3, dtype=torch.float32)

    train_jsonl = tmp_path / "sft_train.jsonl"
    val_jsonl = tmp_path / "sft_val.jsonl"
    train_jsonl.write_text(
        json.dumps({"prompt": "write add function", "response": "<think> plan step </think> def add return x"}) + "\n",
        encoding="utf-8",
    )
    val_jsonl.write_text(
        json.dumps({"prompt": "fix bug test", "response": "<think> check </think> fix ok"}) + "\n",
        encoding="utf-8",
    )

    # Without --allow-agent-markers, <think> MUST still be rejected!
    with pytest.raises(ValueError, match="reserved chat marker"):
        posttrain_code.main([
            "--model", str(base), "--train", str(train_jsonl), "--validation", str(val_jsonl),
            "--out", str(tmp_path / "sft_reject"), "--steps", "1", "--batch-size", "1", "--grad-accum", "1",
            "--max-length", "128", "--device", "cpu", "--attn-backend", "math",
        ])

    out = tmp_path / "sft_ok"
    res = posttrain_code.main([
        "--model", str(base), "--train", str(train_jsonl), "--validation", str(val_jsonl),
        "--out", str(out), "--tune", "shared-expert-outputs", "--allow-agent-markers",
        "--steps", "1", "--batch-size", "1", "--grad-accum", "1", "--max-length", "128",
        "--lr", "1e-3", "--warmup", "0", "--eval-every", "1", "--save-every", "1", "--log-every", "1",
        "--device", "cpu", "--attn-backend", "math",
    ])
    assert res["step"] == 1
    assert res["run_config"]["allow_agent_markers"] is True
    m_base = OrreryForCausalLM.from_pretrained(base, local_files_only=True)
    m_last = OrreryForCausalLM.from_pretrained(out / "last", local_files_only=True)
    for (n0, p0), (_, p1) in zip(m_base.named_parameters(), m_last.named_parameters(), strict=True):
        if n0.endswith(".ffn.shared_expert.down_proj.weight"):
            assert not torch.equal(p0, p1)
        else:
            assert torch.equal(p0, p1)


def test_verify_append_updates_silent_expert_death_audit(tmp_path: Path):
    grown = tmp_path / "grown"
    trained = tmp_path / "trained"
    _make_tiny_moe(grown, num_experts=3, dtype=torch.float32)
    m = OrreryForCausalLM.from_pretrained(grown, local_files_only=True)
    with torch.no_grad():
        # Leave prelude.0 (L0) expert 0 unchanged (simulated silent death!), perturb trunk + coda expert 0
        m.model.trunk[0].ffn.experts[0].down_proj.weight.add_(0.05)
        m.model.trunk[1].ffn.experts[0].down_proj.weight.add_(0.10)
        m.model.coda[0].ffn.experts[0].down_proj.weight.add_(0.20)
    m.save_pretrained(trained, safe_serialization=True)

    report = verify_coder_growth.verify_append_updates(grown, trained, expert_indices=[0], router_trained=False)
    assert report["passed"] is True
    norms = report["expert_down_proj_norms_by_expert"]["0"]
    assert [r["name"] for r in norms] == [
        "model.prelude.0.ffn.experts.0.down_proj.weight",
        "model.trunk.0.ffn.experts.0.down_proj.weight",
        "model.trunk.1.ffn.experts.0.down_proj.weight",
        "model.coda.0.ffn.experts.0.down_proj.weight",
    ]
    audit = report["silent_expert_death_audit"]["0"]
    assert audit["layers"] == 4
    assert audit["zero_delta_layers"] == 1
    assert audit["min_delta_frob"] == 0.0
    assert audit["early_layers_mean_delta_frob"] == 0.0
    assert audit["late_layers_mean_delta_frob"] > 0.0
    assert audit["early_to_late_ratio"] == 0.0


def test_bf16_promote_export_best_roundtrip_and_missing_key_error(tmp_path: Path):
    ckpt = tmp_path / "moe_bf16"
    _make_tiny_moe(ckpt, num_experts=3, dtype=torch.bfloat16)
    tok = posttrain_code.configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(ckpt, local_files_only=True))
    model = OrreryForCausalLM.from_pretrained(ckpt, local_files_only=True, torch_dtype="auto")
    configure_shared_expert(model, outputs_only=True)
    orig = promote_trainable_to_fp32(model)

    # Save best FP32 sparse state, mutate to "last", then mimic export last -> reload best -> export best
    best_blob = sparse_parameter_state(model)
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.add_(0.25)
    restore_param_dtypes(model, orig)
    posttrain_code.export_model(model, tok, tmp_path / "last", {"step": 2})

    promote_trainable_to_fp32(model)
    load_sparse_parameter_state(model, best_blob)
    restore_param_dtypes(model, orig)
    posttrain_code.export_model(model, tok, tmp_path / "best", {"step": 1})

    m_last = OrreryForCausalLM.from_pretrained(tmp_path / "last", local_files_only=True, torch_dtype="auto")
    m_best = OrreryForCausalLM.from_pretrained(tmp_path / "best", local_files_only=True, torch_dtype="auto")
    for (n, pl), (_, pb) in zip(m_last.named_parameters(), m_best.named_parameters(), strict=True):
        assert pl.dtype == torch.bfloat16 and pb.dtype == torch.bfloat16
        if n.endswith(".ffn.shared_expert.down_proj.weight"):
            assert not torch.equal(pl, pb)
        else:
            assert torch.equal(pl, pb)

    with pytest.raises(KeyError, match="not found on model"):
        restore_param_dtypes(model, {"does.not.exist.weight": torch.bfloat16})


def test_posttrain_preferences_sparse_expert_outputs_alf_and_aux_loss(tmp_path: Path):
    train_jsonl = tmp_path / "dpo_train.jsonl"
    val_jsonl = tmp_path / "dpo_val.jsonl"
    train_jsonl.write_text(
        json.dumps({"prompt": "write add function", "chosen": "def add return x", "rejected": "bad error"}) + "\n",
        encoding="utf-8",
    )
    val_jsonl.write_text(
        json.dumps({"prompt": "fix bug test", "chosen": "fix result ok", "rejected": "error no"}) + "\n",
        encoding="utf-8",
    )

    # Dense checkpoint must fail fast before reference scoring
    dense = tmp_path / "dense"
    _make_tiny_moe(dense, num_experts=1)
    with pytest.raises(ValueError, match="routed experts"):
        posttrain_preferences.main([
            "--model", str(dense), "--train", str(train_jsonl), "--validation", str(val_jsonl),
            "--out", str(tmp_path / "dense_fail"), "--tune", "sparse-expert-outputs",
            "--steps", "1", "--batch-size", "1", "--grad-accum", "1", "--max-length", "128",
            "--device", "cpu", "--attn-backend", "math",
        ])
    assert not (tmp_path / "dense_fail" / "reference_scores.pt").exists()

    # Non-ALF MoE with router_aux_loss_coef == 0 must fail fast before reference scoring
    zero_aux = tmp_path / "zero_aux_moe"
    _make_tiny_moe(zero_aux, num_experts=3, use_aux_loss_free_router=False, router_aux_loss_coef=0.0)
    with pytest.raises(ValueError, match="auxiliary loss coefficient"):
        posttrain_preferences.main([
            "--model", str(zero_aux), "--train", str(train_jsonl), "--validation", str(val_jsonl),
            "--out", str(tmp_path / "zero_aux_fail"), "--tune", "sparse-expert-outputs",
            "--steps", "1", "--batch-size", "1", "--grad-accum", "1", "--max-length", "128",
            "--device", "cpu", "--attn-backend", "math",
        ])
    assert not (tmp_path / "zero_aux_fail" / "reference_scores.pt").exists()

    # ALF MoE: exp_probs_b MUST move deterministically, persist in state.pt, and 1+1 resume matches 2-step uninterrupted
    alf_base = tmp_path / "alf_moe"
    _make_tiny_moe(alf_base, num_experts=3, use_aux_loss_free_router=True, router_aux_loss_coef=0.0)
    alf_direct = tmp_path / "alf_direct"
    posttrain_preferences.main([
        "--model", str(alf_base), "--train", str(train_jsonl), "--validation", str(val_jsonl),
        "--out", str(alf_direct), "--tune", "sparse-expert-outputs",
        "--steps", "2", "--batch-size", "1", "--grad-accum", "1",
        "--max-length", "128", "--lr", "1e-3", "--warmup", "0", "--eval-every", "1",
        "--save-every", "1", "--log-every", "1", "--device", "cpu", "--attn-backend", "math",
    ])

    alf_out = tmp_path / "alf_out"
    posttrain_preferences.main([
        "--model", str(alf_base), "--train", str(train_jsonl), "--validation", str(val_jsonl),
        "--out", str(alf_out), "--tune", "sparse-expert-outputs",
        "--steps", "2", "--stop-after-step", "1", "--batch-size", "1", "--grad-accum", "1",
        "--max-length", "128", "--lr", "1e-3", "--warmup", "0", "--eval-every", "1",
        "--save-every", "1", "--log-every", "1", "--device", "cpu", "--attn-backend", "math",
    ])
    st = torch.load(alf_out / "state.pt", map_location="cpu", weights_only=False)
    exp_b_keys = [k for k in st["model"] if k.endswith(".ffn.exp_probs_b")]
    assert len(exp_b_keys) == 4
    assert any(st["model"][k].abs().sum().item() > 0.0 for k in exp_b_keys)

    res = posttrain_preferences.main([
        "--model", str(alf_base), "--train", str(train_jsonl), "--validation", str(val_jsonl),
        "--out", str(alf_out), "--resume", str(alf_out / "state.pt"), "--tune", "sparse-expert-outputs",
        "--steps", "2", "--batch-size", "1", "--grad-accum", "1", "--max-length", "128",
        "--lr", "1e-3", "--warmup", "0", "--eval-every", "1", "--save-every", "1", "--log-every", "1",
        "--device", "cpu", "--attn-backend", "math",
    ])
    assert res["step"] == 2
    m_direct = OrreryForCausalLM.from_pretrained(alf_direct / "last", local_files_only=True)
    m_last = OrreryForCausalLM.from_pretrained(alf_out / "last", local_files_only=True)
    assert any(buf.abs().sum().item() > 0.0 for name, buf in m_last.named_buffers() if name.endswith(".ffn.exp_probs_b"))
    for (n0, b0), (_, b1) in zip(m_direct.named_buffers(), m_last.named_buffers(), strict=True):
        if n0.endswith(".ffn.exp_probs_b"):
            assert torch.allclose(b0, b1, atol=1e-6), f"Resume mismatch on {n0}: {b0} vs {b1}"
    for (n0, p0), (_, p1) in zip(m_direct.named_parameters(), m_last.named_parameters(), strict=True):
        assert torch.allclose(p0, p1, atol=1e-6), f"Resume mismatch on {n0}"

    # Aux-loss MoE (non-ALF, router_aux_loss_coef > 0): prove aux_loss genuinely drives router gradients in DPO
    aux_low = tmp_path / "aux_low"
    aux_high = tmp_path / "aux_high"
    _make_tiny_moe(aux_low, num_experts=3, use_aux_loss_free_router=False, router_aux_loss_coef=0.01)
    _make_tiny_moe(aux_high, num_experts=3, use_aux_loss_free_router=False, router_aux_loss_coef=10.0)
    out_low = tmp_path / "aux_out_low"
    out_high = tmp_path / "aux_out_high"
    for ckpt, out_d in ((aux_low, out_low), (aux_high, out_high)):
        res_aux = posttrain_preferences.main([
            "--model", str(ckpt), "--train", str(train_jsonl), "--validation", str(val_jsonl),
            "--out", str(out_d), "--tune", "sparse-expert-outputs",
            "--steps", "1", "--batch-size", "1", "--grad-accum", "1", "--max-length", "128",
            "--lr", "1e-2", "--warmup", "0", "--eval-every", "1", "--save-every", "1", "--log-every", "1",
            "--device", "cpu", "--attn-backend", "math",
        ])
        assert res_aux["step"] == 1
    m_low = OrreryForCausalLM.from_pretrained(out_low / "last", local_files_only=True)
    m_high = OrreryForCausalLM.from_pretrained(out_high / "last", local_files_only=True)
    router_diffs = [
        (p1 - p0).abs().max().item()
        for (n, p0), (_, p1) in zip(m_low.named_parameters(), m_high.named_parameters(), strict=True)
        if n.endswith(".ffn.router.weight")
    ]
    assert len(router_diffs) == 4 and all(d > 1e-4 for d in router_diffs), (
        f"Expected router_aux_loss_coef=0.01 vs 10.0 to diverge on every router, got {router_diffs}"
    )


def test_posttrain_preferences_bf16_cpu_uses_fp32_and_updates_at_5e7(tmp_path: Path):
    base = tmp_path / "moe_bf16"
    _make_tiny_moe(base, num_experts=3, dtype=torch.bfloat16)
    train_jsonl = tmp_path / "dpo_train.jsonl"
    val_jsonl = tmp_path / "dpo_val.jsonl"
    train_jsonl.write_text(
        json.dumps({"prompt": "write add function", "chosen": "def add return x", "rejected": "bad error"}) + "\n",
        encoding="utf-8",
    )
    val_jsonl.write_text(
        json.dumps({"prompt": "fix bug test", "chosen": "fix result ok", "rejected": "error no"}) + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "dpo_bf16_cpu"
    res = posttrain_preferences.main([
        "--model", str(base), "--train", str(train_jsonl), "--validation", str(val_jsonl),
        "--out", str(out), "--tune", "shared-expert-outputs",
        "--steps", "2", "--batch-size", "1", "--grad-accum", "1", "--max-length", "128",
        "--lr", "5e-7", "--warmup", "0", "--eval-every", "1", "--save-every", "1", "--log-every", "1",
        "--device", "cpu", "--attn-backend", "math",
    ])
    assert res["step"] == 2
    st = torch.load(out / "state.pt", map_location="cpu", weights_only=False)
    assert all(t.dtype == torch.float32 for t in st["model"].values())
    m_base = OrreryForCausalLM.from_pretrained(base, local_files_only=True, dtype=torch.float32)
    m_last = OrreryForCausalLM.from_pretrained(out / "last", local_files_only=True, dtype=torch.float32)
    diffs = [
        (p1 - p0).abs().max().item()
        for (n, p0), (_, p1) in zip(m_base.named_parameters(), m_last.named_parameters(), strict=True)
        if n.endswith(".ffn.shared_expert.down_proj.weight")
    ]
    assert any(d > 0.0 for d in diffs), f"Expected FP32 updates at lr=5e-7 to survive, got max diffs {diffs}"


def test_posttrain_preferences_full_shared_expert_and_legacy_resume(tmp_path: Path):
    base = tmp_path / "moe_base"
    _make_tiny_moe(base, num_experts=3, dtype=torch.float32)
    train_jsonl = tmp_path / "dpo_train.jsonl"
    val_jsonl = tmp_path / "dpo_val.jsonl"
    train_jsonl.write_text(
        json.dumps({"prompt": "write add function", "chosen": "def add return x", "rejected": "bad error"}) + "\n",
        encoding="utf-8",
    )
    val_jsonl.write_text(
        json.dumps({"prompt": "fix bug test", "chosen": "fix result ok", "rejected": "error no"}) + "\n",
        encoding="utf-8",
    )

    # Full shared-expert (all 12 gate/up/down tensors)
    out_sh = tmp_path / "dpo_shared_full"
    posttrain_preferences.main([
        "--model", str(base), "--train", str(train_jsonl), "--validation", str(val_jsonl),
        "--out", str(out_sh), "--tune", "shared-expert",
        "--steps", "1", "--batch-size", "1", "--grad-accum", "1", "--max-length", "128",
        "--lr", "1e-3", "--warmup", "0", "--eval-every", "1", "--save-every", "1", "--log-every", "1",
        "--device", "cpu", "--attn-backend", "math",
    ])
    m_base = OrreryForCausalLM.from_pretrained(base, local_files_only=True)
    m_last = OrreryForCausalLM.from_pretrained(out_sh / "last", local_files_only=True)
    moved = [
        n for (n, p0), (_, p1) in zip(m_base.named_parameters(), m_last.named_parameters(), strict=True)
        if not torch.equal(p0, p1)
    ]
    assert len(moved) == 12
    assert all(".ffn.shared_expert." in n for n in moved)

    # Default --tune full omits "tune" from config (legacy checkpoint compatibility) and rejects mismatched resume
    out_full = tmp_path / "dpo_full"
    posttrain_preferences.main([
        "--model", str(base), "--train", str(train_jsonl), "--validation", str(val_jsonl),
        "--out", str(out_full), "--steps", "2", "--stop-after-step", "1",
        "--batch-size", "1", "--grad-accum", "1", "--max-length", "128",
        "--lr", "1e-3", "--warmup", "0", "--eval-every", "1", "--save-every", "1", "--log-every", "1",
        "--device", "cpu", "--attn-backend", "math",
    ])
    st_full = torch.load(out_full / "state.pt", map_location="cpu", weights_only=False)
    assert "tune" not in st_full["config"]
    with pytest.raises(ValueError, match="do not match|changed"):
        posttrain_preferences.main([
            "--model", str(base), "--train", str(train_jsonl), "--validation", str(val_jsonl),
            "--out", str(out_full), "--resume", str(out_full / "state.pt"), "--tune", "shared-expert-outputs",
            "--steps", "2", "--batch-size", "1", "--grad-accum", "1", "--max-length", "128",
            "--lr", "1e-3", "--warmup", "0", "--eval-every", "1", "--save-every", "1", "--log-every", "1",
            "--device", "cpu", "--attn-backend", "math",
        ])


def test_posttrain_code_whole_dialogue_agent_markers_objective_and_legacy_resume(tmp_path: Path):
    base = tmp_path / "moe_base"
    _make_tiny_moe(base, num_experts=3, dtype=torch.float32)
    tok = posttrain_code.configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(base, local_files_only=True))

    # Whole-dialogue tool row containing <|file_sep|> in user prompt
    wd_path = tmp_path / "wd.jsonl"
    wd_row = {
        "whole_dialogue": True,
        "target_format": "tool",
        "messages": [
            {"role": "system", "content": posttrain_code.tool_protocol.TOOL_SYSTEM_HERMES},
            {"role": "user", "content": f"{formats.FILE_SEP}a.py\nwrite add function"},
            {"role": "assistant", "content": '<tool_call>\n{"name": "read", "arguments": {"path": "a.py"}}\n</tool_call>'},
            {"role": "tool", "content": json.dumps({"tool": "read", "ok": True, "text": "def add(a, b): return a + b"})},
        ],
        "supervised": [2],
        "response": '<tool_call>\n{"name": "final", "arguments": {"answer": "Fixed add function ok", "confidence": "high"}}\n</tool_call>',
    }
    wd_path.write_text(json.dumps(wd_row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="reserved chat marker"):
        posttrain_code.read_examples(wd_path, tok, 4096, 10, False, tool_mode=True, whole_dialogue=True, allow_agent_markers=False)
    items, _, _, counts = posttrain_code.read_examples(
        wd_path, tok, 4096, 10, False, tool_mode=True, whole_dialogue=True, allow_agent_markers=True
    )
    assert counts["used"] == 1 and len(items) == 1 and len(items[0]["spans"]) == 2

    # Shared-expert SFT records pure CE objective (no router load balance)
    train_jsonl = tmp_path / "sft_train.jsonl"
    val_jsonl = tmp_path / "sft_val.jsonl"
    train_jsonl.write_text(json.dumps({"prompt": "write add function", "response": "def add return x"}) + "\n", encoding="utf-8")
    val_jsonl.write_text(json.dumps({"prompt": "fix bug test", "response": "fix ok"}) + "\n", encoding="utf-8")

    out_sh = tmp_path / "sft_shared"
    res_sh = posttrain_code.main([
        "--model", str(base), "--train", str(train_jsonl), "--validation", str(val_jsonl),
        "--out", str(out_sh), "--tune", "shared-expert", "--steps", "1",
        "--batch-size", "1", "--grad-accum", "1", "--max-length", "128",
        "--lr", "1e-3", "--warmup", "0", "--eval-every", "1", "--save-every", "1", "--log-every", "1",
        "--device", "cpu", "--attn-backend", "math",
    ])
    assert res_sh["run_config"]["objective"] == "assistant_token_cross_entropy"
    assert "allow_agent_markers" not in res_sh["run_config"]

    # Legacy resume compatibility: default run omits allow_agent_markers; toggling it on resume is rejected
    out_leg = tmp_path / "sft_leg"
    posttrain_code.main([
        "--model", str(base), "--train", str(train_jsonl), "--validation", str(val_jsonl),
        "--out", str(out_leg), "--steps", "2", "--stop-after-step", "1",
        "--batch-size", "1", "--grad-accum", "1", "--max-length", "128",
        "--lr", "1e-3", "--warmup", "0", "--eval-every", "1", "--save-every", "1", "--log-every", "1",
        "--device", "cpu", "--attn-backend", "math",
    ])
    st = torch.load(out_leg / "state.pt", map_location="cpu", weights_only=False)
    assert "allow_agent_markers" not in st["run_config"]
    with pytest.raises(ValueError, match="Resume configuration"):
        posttrain_code.main([
            "--model", str(base), "--train", str(train_jsonl), "--validation", str(val_jsonl),
            "--out", str(out_leg), "--resume", str(out_leg / "state.pt"), "--allow-agent-markers",
            "--steps", "2", "--batch-size", "1", "--grad-accum", "1", "--max-length", "128",
            "--lr", "1e-3", "--warmup", "0", "--eval-every", "1", "--save-every", "1", "--log-every", "1",
            "--device", "cpu", "--attn-backend", "math",
        ])


def test_verify_append_updates_tiny_delta_multidigit_sort_and_nonfinite(tmp_path: Path):
    # Multi-digit trunk layer sort order: trunk.2 < trunk.10 < coda.0
    names = [
        "model.coda.0.ffn.experts.0.down_proj.weight",
        "model.trunk.10.ffn.experts.0.down_proj.weight",
        "model.trunk.2.ffn.experts.0.down_proj.weight",
        "model.prelude.0.ffn.experts.0.down_proj.weight",
    ]
    assert sorted(names, key=verify_coder_growth._layer_sort_key) == [
        "model.prelude.0.ffn.experts.0.down_proj.weight",
        "model.trunk.2.ffn.experts.0.down_proj.weight",
        "model.trunk.10.ffn.experts.0.down_proj.weight",
        "model.coda.0.ffn.experts.0.down_proj.weight",
    ]

    # Sub-5e-7 nonzero perturbation MUST NOT be miscounted as zero_delta_layers
    grown = tmp_path / "grown"
    tiny = tmp_path / "tiny"
    _make_tiny_moe(grown, num_experts=3, dtype=torch.float32)
    m = OrreryForCausalLM.from_pretrained(grown, local_files_only=True)
    with torch.no_grad():
        for layer in (*m.model.prelude, *m.model.trunk, *m.model.coda):
            layer.ffn.experts[0].down_proj.weight[0, 0].add_(2e-7)
    m.save_pretrained(tiny, safe_serialization=True)
    rep_tiny = verify_coder_growth.verify_append_updates(grown, tiny, expert_indices=[0], router_trained=False)
    assert rep_tiny["passed"] is True
    audit = rep_tiny["silent_expert_death_audit"]["0"]
    assert audit["zero_delta_layers"] == 0
    assert audit["min_delta_frob"] > 0.0
    assert audit["early_to_late_ratio"] == pytest.approx(1.0, rel=1e-2)

    # Nonfinite value in target down_proj fails verification cleanly
    nan_dir = tmp_path / "nan_trained"
    m_nan = OrreryForCausalLM.from_pretrained(grown, local_files_only=True)
    with torch.no_grad():
        m_nan.model.trunk[0].ffn.experts[0].down_proj.weight[0, 0] = float("nan")
    m_nan.save_pretrained(nan_dir, safe_serialization=True)
    rep_nan = verify_coder_growth.verify_append_updates(grown, nan_dir, expert_indices=[0], router_trained=False)
    assert rep_nan["passed"] is False
    assert any(not f.get("finite", True) for f in rep_nan["failures"])


def test_from_pretrained_zeros_nonpersistent_alf_accumulators_and_orig_mod_restore(tmp_path: Path):
    # Regression for transformers 5.x meta/to_empty() leaving garbage/NaN/BF16 in _expert_load_* buffers
    bf16_ckpt = tmp_path / "moe_bf16_alf"
    _make_tiny_moe(bf16_ckpt, num_experts=3, dtype=torch.bfloat16, use_aux_loss_free_router=True)
    for _ in range(4):
        loaded = OrreryForCausalLM.from_pretrained(bf16_ckpt, local_files_only=True, dtype="auto")
        for mod in loaded.modules():
            if hasattr(mod, "_expert_load_sum") and mod.num_experts > 1:
                assert mod._expert_load_sum.dtype == torch.float32
                assert mod._expert_load_tokens.dtype == torch.float32
                assert torch.equal(mod._expert_load_sum, torch.zeros_like(mod._expert_load_sum))
                assert float(mod._expert_load_tokens.item()) == 0.0

    # Dirty accumulators (including NaN) must be zeroed by configure_shared_expert
    for mod in loaded.modules():
        if hasattr(mod, "_expert_load_sum") and mod.num_experts > 1:
            mod._expert_load_sum.fill_(float("nan"))
            mod._expert_load_tokens.fill_(float("inf"))
    configure_shared_expert(loaded, outputs_only=True)
    for mod in loaded.modules():
        if hasattr(mod, "_expert_load_sum") and mod.num_experts > 1:
            assert torch.equal(mod._expert_load_sum, torch.zeros_like(mod._expert_load_sum))
            assert float(mod._expert_load_tokens.item()) == 0.0

    # _orig_mod wrapper key normalization in promote_trainable_to_fp32 / restore_param_dtypes
    class _FakeOrigMod(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self._orig_mod = inner

    wrapped = _FakeOrigMod(loaded)
    orig = promote_trainable_to_fp32(wrapped)
    assert all("_orig_mod" not in k for k in orig)
    assert all(p.dtype == torch.float32 for p in wrapped.parameters() if p.requires_grad)
    restore_param_dtypes(wrapped, orig)
    assert all(p.dtype == torch.bfloat16 for p in wrapped.parameters() if p.requires_grad)


def test_posttrain_preferences_legacy_best_weights_sparse_resume(tmp_path: Path):
    base = tmp_path / "moe_base"
    _make_tiny_moe(base, num_experts=3, dtype=torch.float32)
    train_jsonl = tmp_path / "dpo_train.jsonl"
    val_jsonl = tmp_path / "dpo_val.jsonl"
    train_jsonl.write_text(
        json.dumps({"prompt": "write add function", "chosen": "def add return x", "rejected": "bad error"}) + "\n",
        encoding="utf-8",
    )
    val_jsonl.write_text(
        json.dumps({"prompt": "fix bug test", "chosen": "fix result ok", "rejected": "error no"}) + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "dpo_leg_sparse"
    posttrain_preferences.main([
        "--model", str(base), "--train", str(train_jsonl), "--validation", str(val_jsonl),
        "--out", str(out), "--tune", "shared-expert-outputs",
        "--steps", "2", "--stop-after-step", "1", "--batch-size", "1", "--grad-accum", "1",
        "--max-length", "128", "--lr", "1e-3", "--warmup", "0", "--eval-every", "1",
        "--save-every", "1", "--log-every", "1", "--device", "cpu", "--attn-backend", "math",
    ])
    # Rewrite state.pt into legacy format (best_reference=None + sibling best_weights.pt)
    st = torch.load(out / "state.pt", map_location="cpu", weights_only=False)
    best_blob = torch.load(posttrain_code.best_blob_path(out, st["best_reference"]), map_location="cpu", weights_only=False)
    torch.save(best_blob, out / "best_weights.pt")
    st["best_reference"] = None
    torch.save(st, out / "state.pt")

    res = posttrain_preferences.main([
        "--model", str(base), "--train", str(train_jsonl), "--validation", str(val_jsonl),
        "--out", str(out), "--resume", str(out / "state.pt"), "--tune", "shared-expert-outputs",
        "--steps", "2", "--batch-size", "1", "--grad-accum", "1", "--max-length", "128",
        "--lr", "1e-3", "--warmup", "0", "--eval-every", "1", "--save-every", "1", "--log-every", "1",
        "--device", "cpu", "--attn-backend", "math",
    ])
    assert res["step"] == 2
    assert (out / "best" / "config.json").is_file()
