"""CPU unit tests for SimPO + SFT-NLL preference post-training, MoE --compute-microbatch SFT,
GGUF MoE router F32 quantization + HERO fail-closed guards, and HERO router streaming upgrade.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from orrery import formats, posttrain_code, posttrain_preferences, stream_grow_coder
from orrery.configuration_orrery import OrreryConfig
from orrery.export_gguf import (
    check_exportable_config,
    export_orrery_to_gguf,
    moe_quantize_tensor_types,
    validate_gguf_exportable,
)
from orrery.modeling_orrery import OrreryForCausalLM, set_attention_backend
from orrery.sparse_adapters import (
    configure_sparse_expert_outputs,
    load_sparse_parameter_state,
    sparse_parameter_state,
)


def _make_tiny_tokenizer(path: Path) -> PreTrainedTokenizerFast:
    path.mkdir(parents=True, exist_ok=True)
    raw = Tokenizer(models.BPE(unk_token=formats.UNK))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    raw.decoder = decoders.ByteLevel()
    raw.train_from_iterator(
        [
            "Write a function that adds two numbers. def add(a, b): return a + b",
            "Fix the bug and run tests. plan step check result ok error bad return zero",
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


def _make_tiny_moe_ckpt(
    path: Path,
    *,
    num_experts: int = 3,
    top_k: int = 2,
    num_prelude_layers: int = 1,
    num_trunk_layers: int = 2,
    num_coda_layers: int = 1,
    dtype: torch.dtype = torch.float32,
    use_aux_loss_free_router: bool = True,
    router_aux_loss_coef: float = 0.0,
    attn_value_residual: bool = False,
    use_hero_router: bool = False,
    seed: int = 123,
) -> tuple[OrreryForCausalLM, PreTrainedTokenizerFast]:
    tok = _make_tiny_tokenizer(path)
    cfg = OrreryConfig(
        vocab_size=len(tok),
        hidden_size=32,
        intermediate_size=64,
        shared_expert_intermediate_size=64,
        num_prelude_layers=num_prelude_layers,
        num_trunk_layers=num_trunk_layers,
        num_coda_layers=num_coda_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        num_experts=num_experts,
        num_experts_per_tok=top_k if num_experts > 1 else 1,
        use_engram=False,
        use_loop_cond=False,
        num_recursions=1,
        max_recursions=1,
        logit_softcap=0.0,
        use_chunked_ce=False,
        router_aux_loss_coef=router_aux_loss_coef,
        use_aux_loss_free_router=use_aux_loss_free_router if num_experts > 1 else False,
        attn_value_residual=attn_value_residual,
        use_hero_router=use_hero_router,
        tie_word_embeddings=True,
    )
    torch.manual_seed(seed)
    model = OrreryForCausalLM(cfg).to(dtype=dtype)
    if dtype != torch.float32:
        # Preserve FP32 router/value_lam/hero_alpha invariants on mixed-precision checkpoints.
        for name, param in model.named_parameters():
            if any(k in name for k in ("router", "value_lam", "hero_alpha")):
                param.data = param.data.float()
    model.save_pretrained(path, safe_serialization=True)
    return model, tok


def _collect_safetensor_info(ckpt: Path) -> dict[str, tuple[tuple[int, ...], str, torch.Tensor]]:
    idx_file = ckpt / "model.safetensors.index.json"
    if idx_file.is_file():
        shards = sorted(set(json.loads(idx_file.read_text(encoding="utf-8"))["weight_map"].values()))
    else:
        shards = ["model.safetensors"]
    out: dict[str, tuple[tuple[int, ...], str, torch.Tensor]] = {}
    for shard in shards:
        with safe_open(str(ckpt / shard), framework="pt", device="cpu") as reader:
            for key in reader.keys():  # noqa: SIM118
                sl = reader.get_slice(key)
                out[key] = (tuple(sl.get_shape()), sl.get_dtype(), reader.get_tensor(key))
    return out


# ---------------------------------------------------------------------------
# 1. SimPO Reference-Free Loss + SFT NLL Anchor (posttrain_preferences.py)
# ---------------------------------------------------------------------------


def test_simpo_loss_math_lengths_and_sft_nll_gradient_flow(tmp_path: Path):
    chosen = torch.tensor([-6.0, -12.0], dtype=torch.float32, requires_grad=True)
    rejected = torch.tensor([-9.0, -8.0], dtype=torch.float32, requires_grad=True)
    len_c = torch.tensor([3.0, 6.0], dtype=torch.float32)  # avg: [-2.0, -2.0]
    len_r = torch.tensor([3.0, 2.0], dtype=torch.float32)  # avg: [-3.0, -4.0]
    beta = 2.0
    gamma = 0.5

    losses, margin = posttrain_preferences.simpo_loss(chosen, rejected, len_c, len_r, beta=beta, gamma=gamma)
    expected_margin = beta * ((chosen.detach() / len_c) - (rejected.detach() / len_r)) - gamma
    expected_losses = -F.logsigmoid(expected_margin)
    torch.testing.assert_close(margin, expected_margin, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(losses, expected_losses, atol=1e-6, rtol=1e-6)

    # Backward compatibility of 5-arg DPO preference_loss
    dpo_losses, dpo_margin = posttrain_preferences.preference_loss(
        chosen, rejected, chosen.detach(), rejected.detach(), 0.1
    )
    assert torch.equal(dpo_margin, torch.zeros(2))
    torch.testing.assert_close(dpo_losses, torch.full((2,), float(torch.log(torch.tensor(2.0)))))

    # Verify SFT NLL anchor gradient flow on chosen logprobs only
    sft_coef = 0.25
    chosen_a = chosen.detach().clone().requires_grad_(True)
    rejected_a = rejected.detach().clone().requires_grad_(True)
    l_base, _ = posttrain_preferences.preference_loss(
        chosen_a, rejected_a, beta=beta, loss_type="simpo",
        chosen_lengths=len_c, rejected_lengths=len_r, simpo_gamma=gamma,
    )
    l_base.mean().backward()

    chosen_b = chosen.detach().clone().requires_grad_(True)
    rejected_b = rejected.detach().clone().requires_grad_(True)
    l_anchored, _ = posttrain_preferences.preference_loss(
        chosen_b, rejected_b, beta=beta, loss_type="simpo",
        chosen_lengths=len_c, rejected_lengths=len_r, simpo_gamma=gamma,
    )
    anchor = sft_coef * (-chosen_b / len_c).mean()
    (l_anchored.mean() + anchor).backward()

    # SFT NLL = -chosen / len_c -> d(anchor)/d(chosen_i) = -sft_coef / (B * len_c_i) < 0 (pushes chosen logprob UP)
    expected_extra_grad = -sft_coef / (chosen.numel() * len_c)
    torch.testing.assert_close(chosen_b.grad - chosen_a.grad, expected_extra_grad, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(rejected_b.grad, rejected_a.grad, atol=1e-6, rtol=1e-6)

    # Verify sequence_logprobs backward compatibility and return_lengths=True
    ckpt = tmp_path / "dense_tok"
    model, tok = _make_tiny_moe_ckpt(ckpt, num_experts=1)
    tok = posttrain_code.configure_chat_tokenizer(tok)
    rows = [
        posttrain_code.encode_pair(tok, "write add", "def add(a, b): return a + b", 128),
        posttrain_code.encode_pair(tok, "fix bug", "return 0", 128),
    ]
    batch = posttrain_code.collate_examples(rows, tok.pad_token_id, torch.device("cpu"))
    scores_only = posttrain_preferences.sequence_logprobs(model, batch, chunk_size=4)
    scores_with_len, lengths = posttrain_preferences.sequence_logprobs(
        model, batch, chunk_size=4, return_lengths=True
    )
    torch.testing.assert_close(scores_only, scores_with_len, atol=0.0, rtol=0.0)
    assert lengths.dtype == torch.float32
    assert (lengths >= 1.0).all()
    assert lengths.tolist() == [float(rows[0]["target_tokens"]), float(rows[1]["target_tokens"])]


def test_posttrain_preferences_simpo_skips_ref_model_and_runs_e2e_with_sft_anchor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    torch.set_num_threads(1)
    base = tmp_path / "moe_base"
    _make_tiny_moe_ckpt(base, num_experts=3, top_k=2, dtype=torch.float32)

    train_jsonl = tmp_path / "pref_train.jsonl"
    val_jsonl = tmp_path / "pref_val.jsonl"
    train_rows = [
        {"prompt": "write add function", "chosen": "def add(a, b): return a + b", "rejected": "bad error"},
        {"prompt": "fix bug test", "chosen": "check result ok return 0", "rejected": "error bad"},
    ]
    val_rows = [
        {"prompt": "plan step check", "chosen": "plan step result ok", "rejected": "bad"},
    ]
    train_jsonl.write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")
    val_jsonl.write_text("\n".join(json.dumps(r) for r in val_rows) + "\n", encoding="utf-8")

    # Reject invalid CLI flags cleanly
    for bad_flags, match in (
        (["--loss-type", "simpo", "--simpo-gamma", "-0.1"], "--simpo-gamma"),
        (["--loss-type", "simpo", "--sft-nll-coef", "-0.01"], "--sft-nll-coef"),
        (["--loss-type", "simpo", "--reference", str(base)], "--reference"),
    ):
        with pytest.raises(ValueError, match=match):
            posttrain_preferences.main([
                "--model", str(base), "--train", str(train_jsonl), "--validation", str(val_jsonl),
                "--out", str(tmp_path / "bad_out"), "--steps", "1", "--batch-size", "1", "--grad-accum", "1",
                "--max-length", "128", "--device", "cpu", "--attn-backend", "math", *bad_flags,
            ])

    # Spy on OrreryForCausalLM.from_pretrained to prove SimPO loads ONLY the policy model (zero ref_model copy!)
    orig_from_pretrained = OrreryForCausalLM.from_pretrained
    pretrained_loads: list[str] = []

    def spy_from_pretrained(cls_or_path, *args, **kwargs):
        pretrained_loads.append(str(cls_or_path))
        return orig_from_pretrained(cls_or_path, *args, **kwargs)

    monkeypatch.setattr(posttrain_preferences.OrreryForCausalLM, "from_pretrained", spy_from_pretrained)

    simpo_out = tmp_path / "simpo_out"
    stopped = posttrain_preferences.main([
        "--model", str(base),
        "--train", str(train_jsonl),
        "--validation", str(val_jsonl),
        "--out", str(simpo_out),
        "--loss-type", "simpo",
        "--simpo-gamma", "0.4",
        "--sft-nll-coef", "0.05",
        "--beta", "2.0",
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
    assert stopped["stopped"] is True
    assert stopped["loss_type"] == "simpo"
    assert len(pretrained_loads) == 1, f"SimPO must not load ref_model; saw loads: {pretrained_loads}"
    assert not (simpo_out / "reference_scores.pt").exists()

    # Resume SimPO run to completion (still no reference_scores.pt)
    pretrained_loads.clear()
    simpo_meta = posttrain_preferences.main([
        "--model", str(base),
        "--train", str(train_jsonl),
        "--validation", str(val_jsonl),
        "--out", str(simpo_out),
        "--resume", str(simpo_out / "state.pt"),
        "--loss-type", "simpo",
        "--simpo-gamma", "0.4",
        "--sft-nll-coef", "0.05",
        "--beta", "2.0",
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
    assert len(pretrained_loads) == 1
    assert not (simpo_out / "reference_scores.pt").exists()
    assert simpo_meta["method"] == "SimPO"
    assert simpo_meta["loss_type"] == "simpo"
    assert simpo_meta["simpo_gamma"] == pytest.approx(0.4)
    assert simpo_meta["sft_nll_coef"] == pytest.approx(0.05)

    metrics = [
        json.loads(line)
        for line in (simpo_out / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    val_events = [m for m in metrics if m["event"] == "validation"]
    train_events = [m for m in metrics if m["event"] == "train"]
    assert val_events and train_events
    for ev in (*val_events, *train_events):
        assert ev["loss_type"] == "simpo"
        assert ev["simpo_gamma"] == pytest.approx(0.4)
        assert ev["sft_nll_coef"] == pytest.approx(0.05)
        assert ev["sft_nll_loss"] > 0.0

    saved_summary = json.loads((simpo_out / "best" / "posttraining.json").read_text(encoding="utf-8"))
    assert saved_summary["loss_type"] == "simpo"
    assert saved_summary["simpo_gamma"] == pytest.approx(0.4)
    assert saved_summary["sft_nll_coef"] == pytest.approx(0.05)

    # End-to-end DPO run with --sft-nll-coef also loads ref_model once and records fields
    pretrained_loads.clear()
    dpo_out = tmp_path / "dpo_out"
    dpo_meta = posttrain_preferences.main([
        "--model", str(base),
        "--train", str(train_jsonl),
        "--validation", str(val_jsonl),
        "--out", str(dpo_out),
        "--loss-type", "dpo",
        "--sft-nll-coef", "0.05",
        "--steps", "1",
        "--batch-size", "1",
        "--grad-accum", "1",
        "--max-length", "128",
        "--lr", "1e-3",
        "--warmup", "0",
        "--eval-every", "1",
        "--save-every", "1",
        "--log-every", "1",
        "--device", "cpu",
        "--attn-backend", "math",
    ])
    assert len(pretrained_loads) == 2  # ref_model + policy
    assert (dpo_out / "reference_scores.pt").is_file()
    assert dpo_meta["method"] == "DPO"
    assert dpo_meta["loss_type"] == "dpo"
    assert dpo_meta["sft_nll_coef"] == pytest.approx(0.05)


# ---------------------------------------------------------------------------
# 2. MoE --compute-microbatch Gradient Parity & Aux/ALF Support (posttrain_code.py)
# ---------------------------------------------------------------------------


def test_posttrain_code_moe_compute_microbatch_matches_full_batch_gradients(tmp_path: Path):
    torch.set_num_threads(1)
    ckpt = tmp_path / "moe_alf"
    base_model, tok = _make_tiny_moe_ckpt(
        ckpt, num_experts=3, top_k=2, use_aux_loss_free_router=True, router_aux_loss_coef=0.0, seed=314
    )
    set_attention_backend(base_model, "math")
    base_model.train()
    full_model = copy.deepcopy(base_model)
    chunk_model = copy.deepcopy(base_model)

    # Deliberately skew prompt vs target token lengths so unweighted chunk means would fail badly!
    rows = [
        {"input_ids": torch.randint(4, len(tok), (45,)).tolist(), "target_tokens": 3, "answer_start": 42},
        {"input_ids": torch.randint(4, len(tok), (18,)).tolist(), "target_tokens": 14, "answer_start": 4},
        {"input_ids": torch.randint(4, len(tok), (31,)).tolist(), "target_tokens": 22, "answer_start": 9},
        {"input_ids": torch.randint(4, len(tok), (13,)).tolist(), "target_tokens": 2, "answer_start": 11},
        {"input_ids": torch.randint(4, len(tok), (52,)).tolist(), "target_tokens": 37, "answer_start": 15},
    ]
    full_model.reset_aux_loss_free_router_accumulators()
    chunk_model.reset_aux_loss_free_router_accumulators()

    loss_full, in_full, sup_full = posttrain_code.run_sft_microbatches(
        full_model, [rows], tok.pad_token_id, torch.device("cpu"), causal_right_padding=False, padding_multiple=8
    )
    grouped = posttrain_code.group_update_examples([rows[:3], rows[3:]], physical_size=2)
    assert len(grouped) == 3 and all(len(c) <= 2 for c in grouped)
    loss_chunk, in_chunk, sup_chunk = posttrain_code.run_sft_microbatches(
        chunk_model, grouped, tok.pad_token_id, torch.device("cpu"), causal_right_padding=False, padding_multiple=16
    )

    assert in_full == in_chunk == sum(len(r["input_ids"]) for r in rows)
    assert sup_full == sup_chunk == sum(r["target_tokens"] for r in rows)
    torch.testing.assert_close(loss_chunk, loss_full, atol=1e-5, rtol=1e-5)

    for (name, p_full), (_, p_chunk) in zip(
        full_model.named_parameters(), chunk_model.named_parameters(), strict=True
    ):
        assert (p_full.grad is None) == (p_chunk.grad is None), name
        if p_full.grad is not None:
            assert torch.allclose(p_chunk.grad, p_full.grad, rtol=1e-4, atol=1e-5), (
                f"Gradient mismatch on {name}: max_diff={(p_chunk.grad - p_full.grad).abs().max().item()}"
            )

    # ALF _expert_load_sum and _expert_load_tokens across sub-chunks must match full-batch identically!
    for b_full, b_chunk in zip(
        (*full_model.model.prelude, *full_model.model.trunk, *full_model.model.coda),
        (*chunk_model.model.prelude, *chunk_model.model.trunk, *chunk_model.model.coda),
        strict=True,
    ):
        torch.testing.assert_close(b_chunk.ffn._expert_load_sum, b_full.ffn._expert_load_sum, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(
            b_chunk.ffn._expert_load_tokens, b_full.ffn._expert_load_tokens, atol=0.0, rtol=0.0
        )

    full_model.update_aux_loss_free_router_biases()
    chunk_model.update_aux_loss_free_router_biases()
    for (n0, buf0), (_, buf1) in zip(full_model.named_buffers(), chunk_model.named_buffers(), strict=True):
        if n0.endswith(".ffn.exp_probs_b"):
            torch.testing.assert_close(buf1, buf0, atol=0.0, rtol=0.0)


def test_posttrain_code_moe_compute_microbatch_aux_loss_scaling_and_cli_tunes(tmp_path: Path):
    torch.set_num_threads(1)
    # Test router_aux_loss_coef > 0 under --tune full: verify aux_loss is included and token-weighted by input tokens!
    aux_ckpt = tmp_path / "moe_aux"
    aux_model, tok = _make_tiny_moe_ckpt(
        aux_ckpt,
        num_experts=3,
        top_k=2,
        use_aux_loss_free_router=False,
        router_aux_loss_coef=2.5,
        seed=271,
    )
    set_attention_backend(aux_model, "math")
    # Set uniform zero router weights so f_i == top_k/num_experts on every chunk, isolating exact 1/N_total aux scaling
    # even when prompt/target token ratios differ wildly across sub-chunks!
    with torch.no_grad():
        for blk in (*aux_model.model.prelude, *aux_model.model.trunk, *aux_model.model.coda):
            blk.ffn.router.weight.zero_()
    # Perturb one router column slightly without changing uniform top-k tie-break order? Even simpler: check both
    # nonzero router_aux_loss_coef gradient presence on router.weight AND exact chunk vs full-batch parity!
    rows = [
        {"input_ids": torch.randint(4, len(tok), (36,)).tolist(), "target_tokens": 3, "answer_start": 33},
        {"input_ids": torch.randint(4, len(tok), (16,)).tolist(), "target_tokens": 13, "answer_start": 3},
    ]
    m_full = copy.deepcopy(aux_model).train()
    m_split = copy.deepcopy(aux_model).train()
    l_full, _, _ = posttrain_code.run_sft_microbatches(m_full, [rows], tok.pad_token_id, torch.device("cpu"))
    l_split, _, _ = posttrain_code.run_sft_microbatches(
        m_split, [[rows[0]], [rows[1]]], tok.pad_token_id, torch.device("cpu")
    )
    torch.testing.assert_close(l_split, l_full, atol=1e-5, rtol=1e-5)
    for (name, p0), (_, p1) in zip(m_full.named_parameters(), m_split.named_parameters(), strict=True):
        if p0.grad is not None:
            assert torch.allclose(p1.grad, p0.grad, rtol=1e-4, atol=1e-5), name

    # Compare router_aux_loss_coef=0.0 vs 5.0 under --tune full to prove aux_loss actively drives router gradients
    m_no_aux, _ = _make_tiny_moe_ckpt(
        tmp_path / "moe_zero_aux", num_experts=3, top_k=2, use_aux_loss_free_router=False, router_aux_loss_coef=0.0, seed=99
    )
    m_hi_aux = copy.deepcopy(m_no_aux)
    m_hi_aux.config.router_aux_loss_coef = 5.0
    for blk in (*m_hi_aux.model.prelude, *m_hi_aux.model.trunk, *m_hi_aux.model.coda):
        blk.ffn.router_aux_loss_coef = 5.0
    set_attention_backend(m_no_aux, "math")
    set_attention_backend(m_hi_aux, "math")
    m_no_aux.train()
    m_hi_aux.train()
    posttrain_code.run_sft_microbatches(m_no_aux, [[rows[0]], [rows[1]]], tok.pad_token_id, torch.device("cpu"))
    posttrain_code.run_sft_microbatches(m_hi_aux, [[rows[0]], [rows[1]]], tok.pad_token_id, torch.device("cpu"))
    router_grad_diffs = [
        (p1.grad - p0.grad).abs().max().item()
        for (n, p0), (_, p1) in zip(m_no_aux.named_parameters(), m_hi_aux.named_parameters(), strict=True)
        if n.endswith(".ffn.router.weight")
    ]
    assert len(router_grad_diffs) == 4 and all(d > 1e-4 for d in router_grad_diffs)

    # End-to-end posttrain_code CLI with --compute-microbatch across MoE --tune modes
    train_jsonl = tmp_path / "sft_train.jsonl"
    val_jsonl = tmp_path / "sft_val.jsonl"
    train_jsonl.write_text(
        "\n".join(
            json.dumps({"prompt": f"write add function {i}", "response": "def add(a, b): return a + b"})
            for i in range(4)
        ) + "\n",
        encoding="utf-8",
    )
    val_jsonl.write_text(
        json.dumps({"prompt": "fix bug check", "response": "return 0"}) + "\n",
        encoding="utf-8",
    )
    for tune_mode in ("full", "shared-expert-outputs", "sparse-expert-outputs"):
        out_dir = tmp_path / f"sft_{tune_mode}"
        res = posttrain_code.main([
            "--model", str(aux_ckpt),
            "--train", str(train_jsonl),
            "--validation", str(val_jsonl),
            "--out", str(out_dir),
            "--tune", tune_mode,
            "--steps", "1",
            "--batch-size", "2",
            "--grad-accum", "2",
            "--compute-microbatch", "1",
            "--max-length", "128",
            "--lr", "1e-3",
            "--warmup", "0",
            "--eval-every", "1",
            "--save-every", "1",
            "--log-every", "1",
            "--device", "cpu",
            "--attn-backend", "math",
        ])
        assert res["step"] == 1


# ---------------------------------------------------------------------------
# 3. GGUF MoE Router F32 Quantize Override + HERO Router Blocker (export_gguf.py)
# ---------------------------------------------------------------------------


def test_export_gguf_moe_router_f32_overrides_and_hero_router_blocker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # Direct helper checks
    assert moe_quantize_tensor_types(num_experts=1, num_layers=4, quantize="Q4_K_M") == []
    assert moe_quantize_tensor_types(num_experts=4, num_layers=3, quantize=None) == []
    assert moe_quantize_tensor_types(num_experts=4, num_layers=3, quantize="  ") == []
    assert moe_quantize_tensor_types(num_experts=4, num_layers=3, quantize="f32") == []
    assert moe_quantize_tensor_types(num_experts=4, num_layers=3, quantize="F32") == []
    assert moe_quantize_tensor_types(num_experts=4, num_layers=3, quantize="Q4_K_M") == [
        ("blk.0.ffn_gate_inp.weight", "f32"),
        ("blk.1.ffn_gate_inp.weight", "f32"),
        ("blk.2.ffn_gate_inp.weight", "f32"),
    ]

    # Verify q_cmd merges both resformer_quantize_tensor_types and moe_quantize_tensor_types
    moe_ckpt = tmp_path / "moe_resformer"
    moe_model, _ = _make_tiny_moe_ckpt(
        moe_ckpt,
        num_experts=3,
        top_k=2,
        num_prelude_layers=0,
        num_trunk_layers=3,
        num_coda_layers=0,
        attn_value_residual=True,
    )
    with torch.no_grad():
        moe_model.model.trunk[1].mixer.value_lam.fill_(0.8)
        moe_model.model.trunk[2].mixer.value_lam.fill_(-1.9)
    moe_model.save_pretrained(moe_ckpt, safe_serialization=True)

    fake_qbin = tmp_path / "llama-quantize"
    fake_qbin.write_bytes(b"FAKE")
    captured_cmd: list[str] = []

    def fake_run(cmd, **kwargs):
        captured_cmd.extend(cmd)
        Path(cmd[-2]).write_bytes(b"GGUF_QUANTIZED")
        return type("Proc", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    import orrery.export_gguf as eg

    monkeypatch.setattr(eg.subprocess, "run", fake_run)
    info = export_orrery_to_gguf(
        moe_ckpt,
        tmp_path / "moe_q4.gguf",
        outtype="bf16",
        quantize="Q4_K_M",
        quantize_bin=fake_qbin,
        protect_value_residual=True,
        write_modelfile=False,
    )
    assert "blk.0.attn_v.weight=f16" in captured_cmd
    assert "blk.2.attn_v.weight=q8_0" in captured_cmd
    for il in range(3):
        assert f"blk.{il}.ffn_gate_inp.weight=f32" in captured_cmd
    assert info["moe_router_protected_tensors"] == [
        [f"blk.{il}.ffn_gate_inp.weight", "f32"] for il in range(3)
    ]

    # validate_gguf_exportable & check_exportable_config & export_orrery_to_gguf refuse use_hero_router=True
    hero_msg = r"use_hero_router=True \(HERO cross-layer router fusion has no standard GGUF/llama\.cpp representation\)"
    with pytest.raises(ValueError, match=hero_msg):
        validate_gguf_exportable({"num_experts": 3, "num_experts_per_tok": 2, "use_hero_router": True})
    with pytest.raises(ValueError, match=hero_msg):
        check_exportable_config({"num_experts": 3, "num_experts_per_tok": 2, "use_hero_router": True})

    hero_ckpt = tmp_path / "hero_ckpt"
    hero_model, _ = _make_tiny_moe_ckpt(
        hero_ckpt, num_experts=3, top_k=2, num_prelude_layers=0, num_trunk_layers=2, num_coda_layers=0,
        use_hero_router=True,
    )
    with pytest.raises(ValueError, match=hero_msg):
        validate_gguf_exportable(hero_model.config)
    with pytest.raises(ValueError, match=hero_msg):
        export_orrery_to_gguf(hero_ckpt, tmp_path / "hero_refused.gguf", write_modelfile=False)
    assert not (tmp_path / "hero_refused.gguf").exists()


# ---------------------------------------------------------------------------
# 4. HERO Router Streaming Upgrade & sparse_adapters hero_alpha Unfreezing
# ---------------------------------------------------------------------------


def test_stream_upgrade_hero_router_and_sparse_expert_outputs_hero_alpha(tmp_path: Path):
    torch.set_num_threads(1)
    # Mixed BF16 2-D weights + FP32 router MoE with prelude (1) + trunk (2) + coda (1) = 4 routed blocks
    src_moe = tmp_path / "src_moe_bf16"
    _make_tiny_moe_ckpt(
        src_moe,
        num_experts=3,
        top_k=2,
        num_prelude_layers=1,
        num_trunk_layers=2,
        num_coda_layers=1,
        dtype=torch.bfloat16,
        use_aux_loss_free_router=True,
        router_aux_loss_coef=0.0,
        use_hero_router=False,
        seed=515,
    )
    src_tensors = _collect_safetensor_info(src_moe)
    assert not any(k.endswith(".ffn.hero_alpha") for k in src_tensors)
    assert src_tensors["model.trunk.0.mixer.q_proj.weight"][1] == "BF16"

    # Dense checkpoint must be rejected by stream_upgrade_hero_router
    dense_ckpt = tmp_path / "dense_src"
    _make_tiny_moe_ckpt(dense_ckpt, num_experts=1)
    with pytest.raises(ValueError, match="num_experts > 1"):
        stream_grow_coder.stream_upgrade_hero_router(dense_ckpt, tmp_path / "dense_hero_bad")

    # Upgrade via Python API with shard_mib + verify_parity=True
    dst_hero = tmp_path / "dst_hero_api"
    receipt = stream_grow_coder.stream_upgrade_hero_router(
        src_moe, dst_hero, shard_mib=1, verify_parity=True
    )
    assert receipt["mode"] == "hero_router_upgrade"
    assert receipt["parity"]["passed"] is True
    assert receipt["parity"]["exact_equal"] is True
    assert receipt["parity"]["max_abs_diff"] == 0.0

    cfg_json = json.loads((dst_hero / "config.json").read_text(encoding="utf-8"))
    assert cfg_json["use_hero_router"] is True
    growth_json = json.loads((dst_hero / "growth.json").read_text(encoding="utf-8"))
    assert growth_json["mode"] == "hero_router_upgrade"

    dst_tensors = _collect_safetensor_info(dst_hero)
    expected_hero_keys = {
        "model.prelude.0.ffn.hero_alpha",
        "model.trunk.0.ffn.hero_alpha",
        "model.trunk.1.ffn.hero_alpha",
        "model.coda.0.ffn.hero_alpha",
    }
    assert expected_hero_keys <= set(dst_tensors)
    for h_key in expected_hero_keys:
        shape, dt_str, tensor = dst_tensors[h_key]
        assert shape == (3,)
        assert dt_str == "F32"
        assert tensor.dtype == torch.float32
        assert torch.equal(tensor, torch.zeros(3, dtype=torch.float32))

    # Every pre-existing tensor must remain bit-identical in both dtype and payload!
    for key, (src_shape, src_dt, src_val) in src_tensors.items():
        dst_shape, dst_dt, dst_val = dst_tensors[key]
        assert dst_shape == src_shape and dst_dt == src_dt
        assert torch.equal(dst_val, src_val), f"Pre-existing tensor mutated during stream upgrade: {key}"

    # Re-upgrading an already-upgraded HERO checkpoint fails closed
    with pytest.raises(ValueError, match="use_hero_router=True"):
        stream_grow_coder.stream_upgrade_hero_router(dst_hero, tmp_path / "double_upgrade")

    # Also exercise CLI entrypoint (--upgrade-hero-router --verify-parity)
    dst_cli = tmp_path / "dst_hero_cli"
    stream_grow_coder.main([
        "--src", str(src_moe),
        "--dst", str(dst_cli),
        "--upgrade-hero-router",
        "--verify-parity",
        "--shard-mib", "1",
    ])
    assert json.loads((dst_cli / "growth.json").read_text(encoding="utf-8"))["mode"] == "hero_router_upgrade"

    # Load upgraded HERO MoE and verify configure_sparse_expert_outputs unfreezes hero_alpha & includes param count
    hero_loaded = OrreryForCausalLM.from_pretrained(dst_hero, local_files_only=True, dtype=torch.float32)
    counts = configure_sparse_expert_outputs(hero_loaded)
    assert counts["routed_blocks"] == 4
    assert counts["hero_alpha"] == 4 * 3
    assert counts["trainable"] == counts["expert_outputs"] + counts["routers"] + counts["hero_alpha"]
    assert counts["trainable"] + counts["frozen"] == counts["total"]

    trainable_names = {name for name, p in hero_loaded.named_parameters() if p.requires_grad}
    assert expected_hero_keys <= trainable_names

    # Verify sparse_parameter_state / load_sparse_parameter_state round-trips hero_alpha and gradients flow!
    snap = sparse_parameter_state(hero_loaded)
    assert expected_hero_keys <= set(snap)
    load_sparse_parameter_state(hero_loaded, snap)

    set_attention_backend(hero_loaded, "math")
    hero_loaded.train()
    ids = torch.tensor([[2, 7, 13, 19, 23, 5]], dtype=torch.long)
    out = hero_loaded(input_ids=ids, labels=ids, use_cache=False)
    out.loss.backward()
    # Blocks after layer 0 receive prev_router_logits and must get nonzero gradient on hero_alpha
    later_hero_grads = [
        hero_loaded.get_parameter(k).grad.abs().sum().item()
        for k in ("model.trunk.0.ffn.hero_alpha", "model.trunk.1.ffn.hero_alpha", "model.coda.0.ffn.hero_alpha")
    ]
    assert all(g > 0.0 for g in later_hero_grads), f"Expected nonzero hero_alpha gradients, got {later_hero_grads}"
