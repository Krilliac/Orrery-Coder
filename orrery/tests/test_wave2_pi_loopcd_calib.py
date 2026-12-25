"""CPU unit tests for Wave 2 upgrades:
1. Non-Stationary PI Feedback-Control MoE Router Bias (arXiv:2611.09252)
2. Post-Merge Fast Router-Only Calibration (`--tune routers-only`, arXiv:2603.02217 + arXiv:2609.32821)
3. `LoopCD` Training-Free Contrastive Decoding Across Recurrent Passes (arXiv:2610.02185)
4. `Extra-Merge` Rank-1 Trajectory Extrapolation (arXiv:2605.26484)
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from orrery import formats, posttrain_code, train_lm
from orrery.average_checkpoints import (
    AverageError,
    average_checkpoints,
    main as average_checkpoints_main,
    make_weights,
)
from orrery.checkpointing import (
    NonFiniteStateError,
    ResumeMismatchError,
    find_non_finite_tensors,
    load_state_file,
)
from orrery.configuration_orrery import OrreryConfig, validate_core_v2_config
from orrery.modeling_orrery import FlexOlmoMoEFFN, OrreryForCausalLM
from orrery.sparse_adapters import (
    configure_routers_only,
    load_sparse_parameter_state,
    promote_trainable_to_fp32,
    restore_param_dtypes,
    sparse_parameter_state,
)
from orrery.tests.tokenizer_fixture import TINY_VOCAB_SIZE, tiny_tokenizer_dir

TOK_DIR = tiny_tokenizer_dir()


def _moe_cfg(
    *,
    vocab_size: int = TINY_VOCAB_SIZE,
    hidden_size: int = 32,
    intermediate_size: int = 64,
    num_prelude_layers: int = 0,
    num_trunk_layers: int = 2,
    num_coda_layers: int = 0,
    num_recursions: int = 1,
    num_experts: int = 4,
    num_experts_per_tok: int = 2,
    router_aux_loss_coef: float = 0.01,
    use_aux_loss_free_router: bool = False,
    router_bias_update_speed: float = 0.01,
    router_bias_mode: str = "sign",
    use_hero_router: bool = False,
    use_engram: bool = False,
    use_value_residual: bool = False,
    attn_value_residual: bool = False,
    logit_softcap: float = 0.0,
) -> OrreryConfig:
    return OrreryConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        shared_expert_intermediate_size=intermediate_size,
        num_prelude_layers=num_prelude_layers,
        num_trunk_layers=num_trunk_layers,
        num_coda_layers=num_coda_layers,
        num_recursions=num_recursions,
        max_recursions=max(4, num_recursions),
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=hidden_size // 4,
        prelude_layer_types=["gqa"] * num_prelude_layers,
        trunk_layer_types=["gqa"] * num_trunk_layers,
        coda_layer_types=["gqa"] * num_coda_layers,
        use_loop_cond=(num_recursions > 1),
        use_prelude_injection=(num_recursions > 1 and num_prelude_layers > 0),
        use_mor_gating=(num_recursions > 1),
        use_engram=use_engram,
        engram_num_buckets=64,
        engram_dim=16,
        engram_num_heads=4,
        engram_device="cpu",
        num_experts=num_experts,
        num_experts_per_tok=num_experts_per_tok,
        router_aux_loss_coef=router_aux_loss_coef,
        use_aux_loss_free_router=use_aux_loss_free_router,
        router_bias_update_speed=router_bias_update_speed,
        router_bias_mode=router_bias_mode,
        use_hero_router=use_hero_router,
        use_value_residual=use_value_residual,
        attn_value_residual=attn_value_residual,
        logit_softcap=logit_softcap,
        use_chunked_ce=False,
        max_position_embeddings=128,
    )


def _build_tiny_shards(root: Path, *, seed: int = 19, n_train: int = 1024, n_val: int = 256) -> Path:
    data_dir = root / "shards"
    data_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        src_p = TOK_DIR / fname
        if src_p.is_file():
            shutil.copy2(src_p, data_dir / fname)
    tok_bytes = (data_dir / "tokenizer.json").read_bytes()
    tok_sha = hashlib.sha256(tok_bytes).hexdigest()
    vocab = len(json.loads(tok_bytes.decode("utf-8"))["model"]["vocab"])
    rng = np.random.default_rng(seed)
    tr = rng.integers(4, vocab, size=n_train, dtype=np.uint16)
    va = rng.integers(4, vocab, size=n_val, dtype=np.uint16)
    tr_path = data_dir / "train_0000.bin"
    va_path = data_dir / "val.bin"
    tr.tofile(tr_path)
    va.tofile(va_path)
    manifest = {
        "complete": True,
        "format_version": 2,
        "dtype": "uint16",
        "vocab_size": vocab,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "tokenizer_dir": ".",
        "tokenizer_json_sha256": tok_sha,
        "doc_ranges": {"tokenizer_skip": [0, 0], "val": [0, 16], "train": [16, 144]},
        "doc_counts": {"val": 16, "train": 128},
        "target_train_tokens": int(n_train),
        "token_counts": {"train": int(n_train), "val": int(n_val)},
        "shards": {
            "train_shards": [
                {
                    "filename": tr_path.name,
                    "doc_range": [16, 144],
                    "num_tokens": int(n_train),
                    "num_bytes": int(tr_path.stat().st_size),
                    "sha256": hashlib.sha256(tr_path.read_bytes()).hexdigest(),
                }
            ],
            "val": {
                "filename": va_path.name,
                "num_tokens": int(n_val),
                "num_bytes": int(va_path.stat().st_size),
                "sha256": hashlib.sha256(va_path.read_bytes()).hexdigest(),
            },
        },
    }
    (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return data_dir


def _make_sft_moe_checkpoint(
    path: Path,
    *,
    dtype: torch.dtype = torch.float32,
    use_hero_router: bool = False,
    use_aux_loss_free_router: bool = True,
) -> tuple[Path, PreTrainedTokenizerFast]:
    path.mkdir(parents=True, exist_ok=True)
    raw = Tokenizer(models.BPE(unk_token=formats.UNK))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    raw.train_from_iterator(
        [
            "Write a function that adds two numbers. def add(a, b): return a + b",
            "Multiply values cleanly. def mul(x, y): return x * y",
        ],
        trainers.BpeTrainer(
            vocab_size=320,
            special_tokens=list(formats.SPECIAL_TOKENS),
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        ),
    )
    tok = PreTrainedTokenizerFast(
        tokenizer_object=raw,
        bos_token=formats.BOS,
        eos_token=formats.EOS,
        pad_token=formats.PAD,
        unk_token=formats.UNK,
    )
    tok.save_pretrained(path)
    cfg = _moe_cfg(
        vocab_size=len(tok),
        num_prelude_layers=1,
        num_trunk_layers=2,
        num_coda_layers=1,
        num_experts=3,
        num_experts_per_tok=2,
        router_aux_loss_coef=0.01,
        use_aux_loss_free_router=use_aux_loss_free_router,
        router_bias_mode="pi",
        use_hero_router=use_hero_router,
    )
    torch.manual_seed(51)
    model = OrreryForCausalLM(cfg).to(dtype=dtype)
    model.save_pretrained(path, safe_serialization=True)
    return path, tok


# --------------------------------------------------------------------------------------------------------------
# 1. Non-Stationary PI Feedback-Control MoE Router Bias (arXiv:2611.09252)
# --------------------------------------------------------------------------------------------------------------
def test_pi_router_bias_config_lifecycle_chatter_damping_and_convergence(tmp_path: Path) -> None:
    assert OrreryConfig().router_bias_mode == "sign"
    assert OrreryConfig.minimal_pretrain_core().router_bias_mode == "sign"
    assert OrreryConfig(router_bias_mode="pi").router_bias_mode == "pi"

    for bad_mode in ("pid", "", 123, True):
        with pytest.raises(ValueError, match="router_bias_mode"):
            OrreryConfig(router_bias_mode=bad_mode)  # type: ignore[arg-type]

    cfg_mut = OrreryConfig()
    cfg_mut.router_bias_mode = "invalid"
    with pytest.raises(ValueError, match="router_bias_mode"):
        validate_core_v2_config(cfg_mut)

    # Non-persistent FP32 _expert_load_integral buffer + from_pretrained(dtype=bf16) zeroing & FP32 guard
    pi_cfg = _moe_cfg(
        num_experts=4,
        num_experts_per_tok=2,
        use_aux_loss_free_router=True,
        router_bias_update_speed=0.02,
        router_bias_mode="pi",
    )
    model = OrreryForCausalLM(pi_cfg).float()
    ffn0 = model.model.trunk[0].ffn
    assert ffn0._expert_load_integral.dtype == torch.float32
    assert ffn0._expert_load_integral.shape == (4,)
    assert not any("_expert_load_integral" in k for k in model.state_dict())

    ffn0._expert_load_integral.fill_(2.5)
    ffn0.reset_expert_load_stats_()
    assert torch.count_nonzero(ffn0._expert_load_integral).item() == 0

    ckpt_dir = tmp_path / "pi_bf16_ckpt"
    model.to(torch.bfloat16).save_pretrained(ckpt_dir, safe_serialization=True)
    reloaded = OrreryForCausalLM.from_pretrained(ckpt_dir, local_files_only=True, dtype=torch.bfloat16)
    for blk in reloaded.model.trunk:
        assert blk.ffn._expert_load_integral.dtype == torch.float32
        assert torch.count_nonzero(blk.ffn._expert_load_integral).item() == 0
        assert blk.ffn.router_bias_mode == "pi"

    # enable_aux_loss_free_router(speed=..., mode=...) on both FlexOlmoMoEFFN and OrreryForCausalLM
    m_toggle = OrreryForCausalLM(_moe_cfg(num_experts=4, use_aux_loss_free_router=False)).float()
    assert m_toggle.enable_aux_loss_free_router(speed=0.015, mode="pi") == 2
    assert m_toggle.config.router_bias_mode == "pi"
    assert m_toggle.model.trunk[0].ffn.router_bias_mode == "pi"
    m_toggle.model.trunk[0].ffn.enable_aux_loss_free_router(speed=0.01, mode="sign")
    assert m_toggle.model.trunk[0].ffn.router_bias_mode == "sign"
    with pytest.raises(ValueError, match="router_bias_mode"):
        m_toggle.enable_aux_loss_free_router(mode="bad")

    # (A) Near-equilibrium chattering test: small +/- 0.002 load jitter around uniform 0.25
    speed = 0.02
    sign_ffn = FlexOlmoMoEFFN(
        _moe_cfg(num_experts=4, use_aux_loss_free_router=True, router_bias_update_speed=speed, router_bias_mode="sign")
    )
    pi_ffn = FlexOlmoMoEFFN(
        _moe_cfg(num_experts=4, use_aux_loss_free_router=True, router_bias_update_speed=speed, router_bias_mode="pi")
    )
    sign_step_norms: list[float] = []
    pi_step_norms: list[float] = []
    for step_idx in range(16):
        eps = 0.002 if step_idx % 2 == 0 else -0.002
        loads = torch.tensor([0.25 + eps, 0.25 - eps, 0.25 + eps, 0.25 - eps], dtype=torch.float32) * 1000.0
        tok_cnt = torch.tensor(1000.0, dtype=torch.float32)

        prev_s = sign_ffn.exp_probs_b.clone()
        assert sign_ffn.update_router_bias_(load_sum=loads, load_tokens=tok_cnt) is True
        sign_step_norms.append(float((sign_ffn.exp_probs_b - prev_s).abs().max().item()))

        prev_p = pi_ffn.exp_probs_b.clone()
        assert pi_ffn.update_router_bias_(load_sum=loads, load_tokens=tok_cnt) is True
        pi_step_norms.append(float((pi_ffn.exp_probs_b - prev_p).abs().max().item()))

    # Sign bang-bang chatters at full `speed` every step; PI damps equilibrium jitter by > 90x!
    assert min(sign_step_norms) == pytest.approx(speed, rel=1e-5)
    assert max(pi_step_norms) < 0.015 * speed

    # (B) Severe imbalance convergence test (8 experts: expert 0 initially hogging ~65% traffic):
    # Closed-loop softmax + exp_probs_b top-1 dispatch over 2048 deterministic token logits.
    n_exp = 8
    gen = torch.Generator().manual_seed(404)
    base_probs = torch.softmax(
        torch.randn(2048, n_exp, generator=gen) * 1.0
        + torch.tensor([1.8, 0.0, -0.1, -0.2, -0.3, -0.4, -0.4, -0.4]),
        dim=-1,
    )

    def _steps_to_balance(mode: str) -> tuple[int, FlexOlmoMoEFFN]:
        ctrl = FlexOlmoMoEFFN(
            _moe_cfg(
                num_experts=n_exp,
                num_experts_per_tok=1,
                use_aux_loss_free_router=True,
                router_bias_update_speed=0.015,
                router_bias_mode=mode,
            )
        )
        target = 1.0 / n_exp
        for s in range(1, 80):
            top1 = (base_probs + ctrl.exp_probs_b).argmax(dim=-1)
            load_sum = torch.bincount(top1, minlength=n_exp).to(torch.float32)
            f_i = load_sum / float(base_probs.shape[0])
            if float((f_i - target).abs().max().item()) <= 0.03:
                return s, ctrl
            ctrl.update_router_bias_(load_sum=load_sum, load_tokens=torch.tensor(float(base_probs.shape[0])))
        return 80, ctrl

    steps_sign, _ = _steps_to_balance("sign")
    steps_pi, pi_ctrl = _steps_to_balance("pi")
    assert steps_pi < 40 and steps_pi < steps_sign, (
        f"Expected PI ({steps_pi}) to converge faster than sign ({steps_sign})"
    )
    assert float(pi_ctrl._expert_load_integral.abs().max().item()) <= 5.0
    assert abs(float(pi_ctrl.exp_probs_b.mean().item())) < 1e-6


def test_train_lm_router_bias_mode_cli_and_routers_only_calibration(tmp_path: Path) -> None:
    data_dir = _build_tiny_shards(tmp_path)
    base_ckpt = tmp_path / "base_moe"
    shutil.copytree(TOK_DIR, base_ckpt)
    base_model = OrreryForCausalLM(
        _moe_cfg(
            num_trunk_layers=2,
            num_experts=4,
            num_experts_per_tok=2,
            use_aux_loss_free_router=False,
            use_hero_router=True,
        )
    ).float()
    base_model.save_pretrained(base_ckpt, safe_serialization=True)

    out_dir = tmp_path / "pi_routers_only_run"
    metrics = train_lm.main([
        "--device", "cpu",
        "--resume", str(base_ckpt),
        "--tune", "routers-only",
        "--use-aux-loss-free-router",
        "--router-bias-mode", "pi",
        "--router-bias-update-speed", "0.02",
        "--router-aux-loss-coef", "0.0",
        "--data-dir", str(data_dir),
        "--out", str(out_dir),
        "--release-name", "cal_rel",
        "--seq-len", "32",
        "--batch-size", "2",
        "--grad-accum", "1",
        "--steps", "3",
        "--warmup", "1",
        "--adam-lr", "1e-2",
        "--val-tokens", "64",
        "--skip-init-eval",
        "--skip-samples",
        "--save-every-minutes", "0",
        "--allow-epochs",
    ])
    assert metrics["steps_completed"] == 3
    rel_dir = out_dir / "cal_rel"
    saved_cfg = json.loads((rel_dir / "config.json").read_text(encoding="utf-8"))
    assert saved_cfg["router_bias_mode"] == "pi"
    assert saved_cfg["use_aux_loss_free_router"] is True

    cal_model = OrreryForCausalLM.from_pretrained(rel_dir, local_files_only=True, dtype=torch.float32)
    base_sd = base_model.state_dict()
    cal_sd = cal_model.state_dict()
    router_changed = False
    bias_nonzero = False
    for k, v_base in base_sd.items():
        v_cal = cal_sd[k]
        if ".router." in k or k.endswith(".hero_alpha"):
            if not torch.equal(v_base, v_cal):
                router_changed = True
        else:
            assert torch.equal(v_base, v_cal), f"Frozen non-router parameter mutated under --tune routers-only: {k}"
    for k, v_cal in cal_sd.items():
        if k.endswith(".exp_probs_b"):
            assert v_cal.dtype == torch.float32
            if float(v_cal.abs().max().item()) > 0.0:
                bias_nonzero = True
    assert router_changed is True
    assert bias_nonzero is True


# --------------------------------------------------------------------------------------------------------------
# 2. Post-Merge Fast Router-Only Calibration (`configure_routers_only` + `posttrain_code --tune routers-only`)
# --------------------------------------------------------------------------------------------------------------
def test_configure_routers_only_counts_and_posttrain_code_e2e(tmp_path: Path) -> None:
    dense = OrreryForCausalLM(_moe_cfg(num_experts=1)).float()
    with pytest.raises(ValueError, match="routers-only"):
        configure_routers_only(dense)

    for use_hero in (False, True):
        m = OrreryForCausalLM(
            _moe_cfg(
                num_prelude_layers=1,
                num_trunk_layers=2,
                num_coda_layers=1,
                num_experts=4,
                num_experts_per_tok=2,
                use_hero_router=use_hero,
                use_engram=True,
            )
        ).float()
        # Simulate prior single-expert branch state and verify configure_routers_only clears it cleanly
        m.freeze_for_expert(1, train_router=False, offload_inactive_experts=True, force_active=True)
        counts = configure_routers_only(m)
        total_params = sum(p.numel() for p in m.parameters())
        expected_routers = 4 * (4 * m.config.hidden_size)  # 4 blocks * (4 experts * hidden_size)
        expected_hero = (4 * 4) if use_hero else 0
        assert counts == {
            "trainable": expected_routers + expected_hero,
            "frozen": total_params - (expected_routers + expected_hero),
            "total": total_params,
            "routers": expected_routers,
            "hero_alpha": expected_hero,
            "expert_outputs": 0,
            "routed_blocks": 4,
        }
        assert counts["trainable"] + counts["frozen"] == counts["total"]
        for mod in m.modules():
            if isinstance(mod, FlexOlmoMoEFFN):
                assert mod._active_branch_expert is None
                assert mod._force_active_branch_weight is None
        trainable_names = {n for n, p in m.named_parameters() if p.requires_grad}
        assert all(".router." in n or n.endswith(".hero_alpha") for n in trainable_names)

    # BF16 checkpoint + promote_trainable_to_fp32 + mixed-dtype forward/backward + restore_param_dtypes
    bf16_ckpt, _ = _make_sft_moe_checkpoint(tmp_path / "moe_bf16", dtype=torch.bfloat16, use_hero_router=True)
    m_bf16 = OrreryForCausalLM.from_pretrained(bf16_ckpt, local_files_only=True, dtype=torch.bfloat16)
    c_bf16 = configure_routers_only(m_bf16)
    assert c_bf16["expert_outputs"] == 0 and c_bf16["hero_alpha"] == 4 * 3
    orig_dtypes = promote_trainable_to_fp32(m_bf16)
    # Routers were stored in BF16 (promoted to FP32); hero_alpha was restored as FP32 by from_pretrained
    for name, p in m_bf16.named_parameters():
        if p.requires_grad:
            assert p.dtype == torch.float32, name
        else:
            assert p.dtype == torch.bfloat16, name
    ids = torch.randint(4, m_bf16.config.vocab_size, (2, 16))
    out = m_bf16(input_ids=ids, labels=ids)
    out.loss.backward()
    restore_param_dtypes(m_bf16, orig_dtypes)
    for name, dt in orig_dtypes.items():
        assert dict(m_bf16.named_parameters())[name].dtype == dt

    # posttrain_code --tune routers-only end-to-end + mid-run resume + exact frozen-base invariance
    sft_src, _ = _make_sft_moe_checkpoint(tmp_path / "moe_sft_src", dtype=torch.float32, use_hero_router=True)
    train_p = tmp_path / "sft_train.jsonl"
    val_p = tmp_path / "sft_val.jsonl"
    train_p.write_text(
        "\n".join(
            json.dumps({"prompt": f"Add {i} values", "response": "def add(a, b):\n    return a + b"})
            for i in range(6)
        )
        + "\n",
        encoding="utf-8",
    )
    val_p.write_text(
        json.dumps({"prompt": "Multiply two values", "response": "def mul(x, y):\n    return x * y"}) + "\n",
        encoding="utf-8",
    )
    common = [
        "--model", str(sft_src),
        "--train", str(train_p),
        "--validation", str(val_p),
        "--tune", "routers-only",
        "--use-aux-loss-free-router",
        "--router-bias-update-speed", "0.02",
        "--steps", "4",
        "--device", "cpu",
        "--attn-backend", "auto",
        "--batch-size", "2",
        "--grad-accum", "1",
        "--max-length", "128",
        "--lr", "0.01",
        "--warmup", "0",
        "--eval-every", "2",
        "--save-every", "2",
    ]
    full_out = tmp_path / "post_full"
    res_out = tmp_path / "post_resumed"
    posttrain_code.main([*common, "--out", str(full_out)])
    posttrain_code.main([*common, "--out", str(res_out), "--stop-after-step", "2"])

    saved_state = load_state_file(res_out / "state.pt", mmap=True)
    assert saved_state["model_state_kind"] == "routers-only"
    assert all(
        ".router." in k
        or k.endswith(".hero_alpha")
        or k.endswith(".exp_probs_b")
        or k.endswith("._expert_load_integral")
        for k in saved_state["model"]
    )
    assert not any(".experts." in k or ".shared_expert." in k for k in saved_state["model"])

    posttrain_code.main([*common, "--out", str(res_out), "--resume", str(res_out / "state.pt")])
    exported_full = OrreryForCausalLM.from_pretrained(full_out / "last", local_files_only=True)
    exported_res = OrreryForCausalLM.from_pretrained(res_out / "last", local_files_only=True)
    initial_src = OrreryForCausalLM.from_pretrained(sft_src, local_files_only=True)

    sparse_sd = sparse_parameter_state(exported_full)
    load_sparse_parameter_state(exported_full, sparse_sd)

    for k, val in exported_full.state_dict().items():
        torch.testing.assert_close(val, exported_res.state_dict()[k], atol=0.0, rtol=0.0)
        if ".router." not in k and not k.endswith(".hero_alpha") and not k.endswith(".exp_probs_b"):
            assert torch.equal(val, initial_src.state_dict()[k]), f"Base weight mutated in posttrain_code: {k}"


# --------------------------------------------------------------------------------------------------------------
# 3. `LoopCD` Training-Free Contrastive Decoding Across Recurrent Passes (arXiv:2610.02185)
# --------------------------------------------------------------------------------------------------------------
def test_loopcd_single_forward_tap_parity_and_apc_masking(monkeypatch) -> None:
    torch.manual_seed(303)
    rec_cfg = _moe_cfg(
        num_prelude_layers=1,
        num_trunk_layers=2,
        num_coda_layers=1,
        num_recursions=4,
        num_experts=3,
        num_experts_per_tok=2,
        use_hero_router=True,
        use_value_residual=True,
        attn_value_residual=True,
        logit_softcap=30.0,
    )
    model = OrreryForCausalLM(rec_cfg).float().eval()
    # Give loop conditioner, value_res_gate, hero_alpha, and lm_head realistic trained scale so passes differ & APC masks tail!
    with torch.no_grad():
        model.model.loop_cond.gamma.copy_(torch.randn_like(model.model.loop_cond.gamma) * 0.25)
        model.model.loop_cond.beta.copy_(torch.randn_like(model.model.loop_cond.beta) * 0.15)
        model.model.value_res_gate.copy_(torch.randn_like(model.model.value_res_gate) * 0.2)
        model.lm_head.weight.mul_(12.0)
        for blk in (*model.model.prelude, *model.model.trunk, *model.model.coda):
            blk.ffn.hero_alpha.copy_(torch.linspace(-0.2, 0.3, rec_cfg.num_experts))

    ids = torch.randint(4, rec_cfg.vocab_size, (2, 14), generator=torch.Generator().manual_seed(71))

    # Validation checks
    for bad_kw, err_pat in (
        ({"num_recursions": 1, "early_recursion": 1}, "num_recursions >= 2"),
        ({"num_recursions": 3, "early_recursion": 0}, "early_recursion"),
        ({"num_recursions": 3, "early_recursion": 3}, "early_recursion"),
        ({"num_recursions": 3, "early_recursion": True}, "early_recursion"),
        ({"alpha": -0.1}, "alpha"),
        ({"plausibility_tau": 0.0}, "plausibility_tau"),
        ({"plausibility_tau": 1.5}, "plausibility_tau"),
    ):
        with pytest.raises(ValueError, match=err_pat):
            model.loop_contrastive_logits(ids, **bad_kw)  # type: ignore[arg-type]

    # Reference standalone forwards at num_recursions=2 (early) and num_recursions=4 (final)
    with torch.no_grad():
        ref_early = model(input_ids=ids, num_recursions=2, logits_to_keep=0).logits.float()
        ref_final = model(input_ids=ids, num_recursions=4, logits_to_keep=0).logits.float()
        assert float((ref_final - ref_early).abs().max().item()) > 1e-2

    # Spy on prelude[0], trunk[0], and coda[0] to prove ONE single 4-pass trunk execution (not 2 + 4 = 6)!
    call_counts = {"prelude": 0, "trunk": 0, "coda": 0}
    orig_p = model.model.prelude[0].forward
    orig_t = model.model.trunk[0].forward
    orig_c = model.model.coda[0].forward

    def _spy_p(*a, **kw):
        call_counts["prelude"] += 1
        return orig_p(*a, **kw)

    def _spy_t(*a, **kw):
        call_counts["trunk"] += 1
        return orig_t(*a, **kw)

    def _spy_c(*a, **kw):
        call_counts["coda"] += 1
        return orig_c(*a, **kw)

    monkeypatch.setattr(model.model.prelude[0], "forward", _spy_p)
    monkeypatch.setattr(model.model.trunk[0], "forward", _spy_t)
    monkeypatch.setattr(model.model.coda[0], "forward", _spy_c)

    with torch.no_grad():
        cd_last = model.loop_contrastive_logits(
            ids,
            alpha=0.6,
            plausibility_tau=0.15,
            early_recursion=2,
            num_recursions=4,
            logits_to_keep=1,
        )
    assert call_counts["prelude"] == 1
    assert call_counts["trunk"] == 4  # Single 4-pass trunk loop!
    assert call_counts["coda"] == 2  # Early branch coda + final branch coda
    assert cd_last.shape == (2, 1, rec_cfg.vocab_size)
    assert cd_last.dtype == torch.float32

    # Compare against exact APC + CD formula from standalone 2-pass and 4-pass logits
    lf_last = ref_final[:, -1:, :]
    le_last = ref_early[:, -1:, :]
    cutoff = math.log(0.15) + lf_last.max(dim=-1, keepdim=True).values
    expected_cd = ((1.0 + 0.6) * lf_last - 0.6 * le_last).masked_fill(
        lf_last < cutoff, torch.finfo(torch.float32).min
    )
    torch.testing.assert_close(cd_last, expected_cd, rtol=1e-6, atol=1e-6)
    assert bool((lf_last < cutoff).any().item()) is True
    assert bool((cd_last[lf_last < cutoff] == torch.finfo(torch.float32).min).all().item()) is True

    # alpha=0.0, plausibility_tau -> 0 matches logits_final on all plausible tokens across full sequence (logits_to_keep=0)
    with torch.no_grad():
        cd_zero_alpha = model.loop_contrastive_logits(
            ids,
            alpha=0.0,
            plausibility_tau=1e-30,
            early_recursion=1,
            num_recursions=4,
            logits_to_keep=0,
        )
    torch.testing.assert_close(cd_zero_alpha, ref_final, rtol=1e-6, atol=1e-6)

    # plausibility_tau=1.0 masks every token strictly below the greedy argmax
    with torch.no_grad():
        cd_greedy_apc = model.loop_contrastive_logits(
            ids,
            alpha=0.75,
            plausibility_tau=1.0,
            early_recursion=1,
            num_recursions=4,
            logits_to_keep=3,
        )
    assert cd_greedy_apc.shape == (2, 3, rec_cfg.vocab_size)
    assert torch.equal(cd_greedy_apc.argmax(dim=-1), ref_final[:, -3:, :].argmax(dim=-1))


# --------------------------------------------------------------------------------------------------------------
# 4. `Extra-Merge` Rank-1 Trajectory Extrapolation (arXiv:2605.26484) & Seam Wrapper Guard
# --------------------------------------------------------------------------------------------------------------
def test_extra_merge_rank1_trajectory_extrapolation_and_cli(tmp_path: Path) -> None:
    # Even N=4, alpha=0.5 -> early k=2: [-0.25, -0.25], late 2: [0.75, 0.75]
    w4 = make_weights(4, "extra-merge", None, None, extrapolate_alpha=0.5)
    assert w4 == pytest.approx([-0.25, -0.25, 0.75, 0.75])
    assert math.isclose(sum(w4), 1.0, rel_tol=1e-12, abs_tol=1e-12)

    # Odd N=3, alpha=0.25 -> early k=1: [-0.25], late 2: [0.625, 0.625]
    w3 = make_weights(3, "extra-merge", None, None, extrapolate_alpha=0.25)
    assert w3 == pytest.approx([-0.25, 0.625, 0.625])
    assert math.isclose(sum(w3), 1.0, rel_tol=1e-12, abs_tol=1e-12)

    # Negative weights rejected by default (even if mode == "extra-merge" with explicit weights),
    # accepted with allow_negative=True, sum <= 0 always rejected with accurate message.
    with pytest.raises(AverageError):
        make_weights(2, "uniform", None, [-0.5, 1.5], allow_negative=False)
    with pytest.raises(AverageError):
        make_weights(2, "extra-merge", None, [-0.25, 1.25], allow_negative=False)
    assert make_weights(2, "uniform", None, [-1.0, 3.0], allow_negative=True) == pytest.approx([-0.5, 1.5])
    with pytest.raises(AverageError, match="strictly positive"):
        make_weights(2, "uniform", None, [1.0, -1.0], allow_negative=True)
    with pytest.raises(AverageError):
        make_weights(2, "extra-merge", None, None, extrapolate_alpha=-0.1)

    # Safetensors checkpoints along a linear descent trajectory W(t) = W0 + t * V for t in {0, 1, 2, 3}:
    # W_early = (W(0) + W(1))/2 = W0 + 0.5*V; W_late = (W(2) + W(3))/2 = W0 + 2.5*V.
    # W_extra(alpha=0.25) = W_late + 0.25 * (W_late - W_early) = W0 + (2.5 + 0.25 * 2.0) * V = W0 + 3.0 * V == W(3)!
    cfg = {"model_type": "orrery", "hidden_size": 8, "num_hidden_layers": 2}
    w0 = torch.linspace(-1.0, 2.0, 16, dtype=torch.float32).reshape(4, 4)
    vel = torch.linspace(0.5, -0.5, 16, dtype=torch.float32).reshape(4, 4)
    bf16_tensors: list[torch.Tensor] = []
    dirs: list[Path] = []
    for t_step in range(4):
        d = tmp_path / f"ckpt_{t_step}"
        d.mkdir()
        w_bf16 = (w0 + float(t_step) * vel).to(torch.bfloat16)
        bf16_tensors.append(w_bf16)
        save_file(
            {
                "model.layers.0.weight": w0 + float(t_step) * vel,
                "model.layers.0.bf16_weight": w_bf16,
                "model.step_counter": torch.tensor([100], dtype=torch.int64),
            },
            str(d / "model.safetensors"),
            metadata={"format": "pt"},
        )
        (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        (d / "tokenizer.json").write_text("TOK_JSON", encoding="utf-8")
        dirs.append(d)

    out_extra = tmp_path / "out_extra"
    receipt = average_checkpoints(dirs, out_extra, mode="extra-merge", extrapolate_alpha=0.25)
    assert receipt["mode"] == "extra-merge"
    assert receipt["extrapolate_alpha"] == 0.25
    assert [inp["weight"] for inp in receipt["inputs"]] == pytest.approx([-0.125, -0.125, 0.625, 0.625])

    merged = load_file(str(out_extra / "model.safetensors"))
    torch.testing.assert_close(merged["model.layers.0.weight"], w0 + 3.0 * vel, rtol=1e-6, atol=1e-6)
    assert merged["model.layers.0.bf16_weight"].dtype == torch.bfloat16
    want_bf16 = (
        -0.125 * bf16_tensors[0].to(torch.float64)
        - 0.125 * bf16_tensors[1].to(torch.float64)
        + 0.625 * bf16_tensors[2].to(torch.float64)
        + 0.625 * bf16_tensors[3].to(torch.float64)
    ).to(torch.bfloat16)
    assert torch.equal(merged["model.layers.0.bf16_weight"], want_bf16)
    assert merged["model.step_counter"].tolist() == [100]

    # CLI test for --mode extra-merge --extrapolate-alpha 0.5 (W0 + (2.5 + 0.5 * 2.0) * V = W0 + 3.5 * V)
    out_cli = tmp_path / "out_cli_extra"
    rc = average_checkpoints_main([
        "--inputs", *[str(d) for d in dirs],
        "--out", str(out_cli),
        "--mode", "extra-merge",
        "--extrapolate-alpha", "0.5",
    ])
    assert rc == 0
    merged_cli = load_file(str(out_cli / "model.safetensors"))
    torch.testing.assert_close(merged_cli["model.layers.0.weight"], w0 + 3.5 * vel, rtol=1e-6, atol=1e-6)

    # CLI refuses --weights combined with --mode extra-merge, and refuses negative --weights without --allow-negative-weights
    assert average_checkpoints_main([
        "--inputs", str(dirs[0]), str(dirs[1]),
        "--out", str(tmp_path / "out_extra_with_weights"),
        "--mode", "extra-merge",
        "--weights", "0.5", "0.5",
    ]) == 2
    assert average_checkpoints_main([
        "--inputs", str(dirs[0]), str(dirs[1]),
        "--out", str(tmp_path / "out_neg_refused"),
        "--weights", "-0.25", "1.25",
    ]) == 2
    out_neg_ok = tmp_path / "out_neg_ok"
    assert average_checkpoints_main([
        "--inputs", str(dirs[0]), str(dirs[1]),
        "--out", str(out_neg_ok),
        "--weights", "-0.25", "1.25",
        "--allow-negative-weights",
    ]) == 0
    merged_neg = load_file(str(out_neg_ok / "model.safetensors"))
    torch.testing.assert_close(merged_neg["model.layers.0.weight"], w0 + 1.25 * vel, rtol=1e-6, atol=1e-6)


def test_custom_wrapper_and_seam_blocks_without_ffn_under_checkpointing() -> None:
    """Regression guard for PR #41 seam wrappers (`Wrapper` / `SeamBlock` lacking `.ffn`) under checkpointing."""
    m = OrreryForCausalLM(_moe_cfg(num_trunk_layers=2, num_experts=1)).float().train()

    class _SeamBlock(torch.nn.Module):
        def __init__(self, hidden: int):
            super().__init__()
            self.proj = torch.nn.Linear(hidden, hidden, bias=False)

        def forward(self, hidden_states, **_kwargs):
            return hidden_states + 0.01 * self.proj(hidden_states), None

    class _CompileWrapper(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module):
            super().__init__()
            self._orig_mod = inner

        def forward(self, *a, **kw):
            return self._orig_mod(*a, **kw)

    m.model.trunk[0] = _CompileWrapper(m.model.trunk[0])
    m.model.trunk[1] = _SeamBlock(m.config.hidden_size)
    if hasattr(m, "activation_checkpointing_enable"):
        m.activation_checkpointing_enable()
    else:
        m.gradient_checkpointing_enable()
    assert m.model.router_requires_grad() is False
    assert "use_hero_router" not in m.model.split_blockers()
    ids = torch.randint(4, m.config.vocab_size, (2, 8))
    out = m(input_ids=ids, labels=ids)
    out.loss.backward()
    assert m.model.trunk[1].proj.weight.grad is not None


# --------------------------------------------------------------------------------------------------------------
# 5. Reviewer Regressions: PI Integral Resume Parity (`train_lm` & `posttrain_code --tune full`),
#    Bilateral `validate_resume_config`, and `capture_recursion` with `unet_skips` + `value_embeds`
# --------------------------------------------------------------------------------------------------------------
def test_pi_integral_resume_parity_train_lm_and_posttrain_full(tmp_path: Path) -> None:
    from orrery.checkpointing import save_training_state
    from orrery.tests.test_run_survivability import _interrupt_at

    torch.set_num_threads(1)
    data_dir = _build_tiny_shards(tmp_path)
    base_ckpt = tmp_path / "moe_pi_base"
    shutil.copytree(TOK_DIR, base_ckpt)
    base_m = OrreryForCausalLM(
        _moe_cfg(
            num_trunk_layers=2,
            num_experts=4,
            num_experts_per_tok=2,
            use_aux_loss_free_router=False,
            router_aux_loss_coef=0.0,
        )
    ).float()
    base_m.save_pretrained(base_ckpt, safe_serialization=True)

    # Verify find_non_finite_tensors / save_training_state rejects NaN in _expert_load_integral
    poison_m = OrreryForCausalLM.from_pretrained(base_ckpt, local_files_only=True, dtype=torch.float32)
    poison_m.enable_aux_loss_free_router(speed=0.02, mode="pi")
    poison_m.model.trunk[0].ffn._expert_load_integral[0] = float("nan")
    assert any("_expert_load_integral" in k for k in find_non_finite_tensors(poison_m))
    with pytest.raises(NonFiniteStateError):
        save_training_state(
            tmp_path / "poison_state.pt",
            model=poison_m,
            optimizer=None,
            step=1,
            tokens_seen=32,
            loader=None,
            tokenizer_dir=data_dir,
            manifest_path=data_dir / "manifest.json",
        )

    # (A) train_lm.py --router-bias-mode pi: 2+2-step resume vs uninterrupted 4-step run
    def _tlm_args(out_d: Path, rel: str) -> list[str]:
        return [
            "--device", "cpu",
            "--resume", str(base_ckpt),
            "--router-bias-mode", "pi",
            "--router-bias-update-speed", "0.025",
            "--router-aux-loss-coef", "0.0",
            "--data-dir", str(data_dir),
            "--out", str(out_d),
            "--release-name", rel,
            "--seq-len", "32",
            "--batch-size", "2",
            "--grad-accum", "1",
            "--steps", "4",
            "--warmup", "1",
            "--adam-lr", "5e-3",
            "--muon-lr", "5e-3",
            "--val-tokens", "64",
            "--skip-init-eval",
            "--skip-samples",
            "--save-state-every", "1",
            "--save-every-minutes", "0",
            "--allow-epochs",
        ]

    tlm_full = tmp_path / "tlm_pi_full"
    tlm_res = tmp_path / "tlm_pi_res"
    train_lm.main(_tlm_args(tlm_full, "rel_full"))
    with pytest.MonkeyPatch.context() as mp:
        _interrupt_at(mp, 3)  # interrupt on step 3 forward after step 2 saved
        with pytest.raises(KeyboardInterrupt):
            train_lm.main(_tlm_args(tlm_res, "rel_res"))

    saved_tlm = load_state_file(tlm_res / "training_state.pt")
    assert "router_pi_integrals" in saved_tlm and len(saved_tlm["router_pi_integrals"]) == 2
    assert any(float(v.abs().max().item()) > 0.0 for v in saved_tlm["router_pi_integrals"].values())

    m_res = train_lm.main([*_tlm_args(tlm_res, "rel_res"), "--resume-state", "latest"])
    assert m_res["resumed_from_step"] == 2 and m_res["steps_completed"] == 4

    tlm_m_full = OrreryForCausalLM.from_pretrained(tlm_full / "rel_full", local_files_only=True, dtype=torch.float32)
    tlm_m_res = OrreryForCausalLM.from_pretrained(tlm_res / "rel_res", local_files_only=True, dtype=torch.float32)
    assert not any("_expert_load_integral" in k for k in tlm_m_res.state_dict())
    for k, v_f in tlm_m_full.state_dict().items():
        v_r = tlm_m_res.state_dict()[k]
        max_diff = float((v_f - v_r).abs().max().item())
        if k.endswith(".exp_probs_b"):
            assert max_diff == 0.0, f"{k} drifted on resume: {max_diff}"
        else:
            assert max_diff < 1e-7, f"{k} drifted on resume: {max_diff}"

    # (B) posttrain_code.py --tune full --router-bias-mode pi: 2+2-step resume vs uninterrupted 4-step run
    sft_src, _ = _make_sft_moe_checkpoint(
        tmp_path / "moe_sft_full_pi", dtype=torch.float32, use_aux_loss_free_router=False
    )
    train_p = tmp_path / "pt_train.jsonl"
    val_p = tmp_path / "pt_val.jsonl"
    train_p.write_text(
        "\n".join(
            json.dumps({"prompt": f"Compute sum {i}", "response": "def add(a, b):\n    return a + b"})
            for i in range(6)
        )
        + "\n",
        encoding="utf-8",
    )
    val_p.write_text(
        json.dumps({"prompt": "Compute product", "response": "def mul(x, y):\n    return x * y"}) + "\n",
        encoding="utf-8",
    )
    pt_common = [
        "--model", str(sft_src),
        "--train", str(train_p),
        "--validation", str(val_p),
        "--tune", "full",
        "--router-bias-mode", "pi",
        "--router-bias-update-speed", "0.025",
        "--steps", "4",
        "--device", "cpu",
        "--attn-backend", "auto",
        "--batch-size", "2",
        "--grad-accum", "1",
        "--max-length", "128",
        "--lr", "0.005",
        "--warmup", "0",
        "--eval-every", "2",
        "--save-every", "2",
    ]
    pt_full = tmp_path / "pt_pi_full"
    pt_res = tmp_path / "pt_pi_res"
    posttrain_code.main([*pt_common, "--out", str(pt_full)])
    posttrain_code.main([*pt_common, "--out", str(pt_res), "--stop-after-step", "2"])

    pt_state = load_state_file(pt_res / "state.pt")
    assert "router_pi_integrals" in pt_state and len(pt_state["router_pi_integrals"]) == 4
    assert any(float(v.abs().max().item()) > 0.0 for v in pt_state["router_pi_integrals"].values())

    posttrain_code.main([*pt_common, "--out", str(pt_res), "--resume", str(pt_res / "state.pt")])
    pt_m_full = OrreryForCausalLM.from_pretrained(pt_full / "last", local_files_only=True, dtype=torch.float32)
    pt_m_res = OrreryForCausalLM.from_pretrained(pt_res / "last", local_files_only=True, dtype=torch.float32)
    assert not any("_expert_load_integral" in k for k in pt_m_res.state_dict())
    for k, v_f in pt_m_full.state_dict().items():
        v_r = pt_m_res.state_dict()[k]
        assert float((v_f - v_r).abs().max().item()) == 0.0, f"posttrain_code --tune full drift on {k}"


def test_bilateral_resume_config_validation_for_tune_and_router_bias_mode(tmp_path: Path) -> None:
    from orrery.tests.test_run_survivability import _interrupt_at

    data_dir = _build_tiny_shards(tmp_path)
    base_ckpt = tmp_path / "moe_resume_guard_base"
    shutil.copytree(TOK_DIR, base_ckpt)
    OrreryForCausalLM(
        _moe_cfg(num_trunk_layers=2, num_experts=3, num_experts_per_tok=1, use_aux_loss_free_router=True)
    ).float().save_pretrained(base_ckpt, safe_serialization=True)

    def _base_cli(out_d: Path) -> list[str]:
        return [
            "--device", "cpu",
            "--resume", str(base_ckpt),
            "--data-dir", str(data_dir),
            "--out", str(out_d),
            "--seq-len", "32",
            "--batch-size", "2",
            "--grad-accum", "1",
            "--steps", "2",
            "--warmup", "1",
            "--val-tokens", "64",
            "--skip-init-eval",
            "--skip-samples",
            "--save-state-every", "1",
            "--save-every-minutes", "0",
            "--allow-epochs",
        ]

    # 1) Saved with --tune routers-only -> resume with --tune full MUST raise ResumeMismatchError
    run_ro = tmp_path / "run_ro"
    with pytest.MonkeyPatch.context() as mp:
        _interrupt_at(mp, 2)
        with pytest.raises(KeyboardInterrupt):
            train_lm.main([*_base_cli(run_ro), "--tune", "routers-only"])
    with pytest.raises(ResumeMismatchError, match="tune"):
        train_lm.main([*_base_cli(run_ro), "--tune", "full", "--resume-state", "latest"])

    # 2) Saved with --tune full -> resume with --tune routers-only MUST raise ResumeMismatchError
    run_full = tmp_path / "run_full"
    with pytest.MonkeyPatch.context() as mp:
        _interrupt_at(mp, 2)
        with pytest.raises(KeyboardInterrupt):
            train_lm.main([*_base_cli(run_full), "--tune", "full"])
    with pytest.raises(ResumeMismatchError, match="tune"):
        train_lm.main([*_base_cli(run_full), "--tune", "routers-only", "--resume-state", "latest"])

    # 3) Pre-Wave-2 state (strip "router_bias_mode" from saved model_config) -> resume with --router-bias-mode pi refused!
    legacy_state_path = tmp_path / "legacy_pre_wave2.pt"
    raw_state = load_state_file(run_full / "training_state.pt")
    raw_state["extra"]["run_config"]["model_config"].pop("router_bias_mode", None)
    raw_state["extra"]["run_config"].pop("tune", None)
    raw_state.pop("router_pi_integrals", None)
    torch.save(raw_state, legacy_state_path)

    with pytest.raises(ResumeMismatchError, match="router_bias_mode"):
        train_lm.main([
            *_base_cli(run_full),
            "--router-bias-mode", "pi",
            "--resume-state", str(legacy_state_path),
        ])

    # Resuming the same pre-Wave-2 state with default "sign" + "--tune full" succeeds cleanly
    done = train_lm.main([*_base_cli(run_full), "--resume-state", str(legacy_state_path)])
    assert done["resumed_from_step"] == 1 and done["steps_completed"] == 2


def test_capture_recursion_matches_last_hidden_state_with_unet_skips_and_value_embeds() -> None:
    torch.manual_seed(909)
    cfg = OrreryConfig(
        vocab_size=TINY_VOCAB_SIZE,
        hidden_size=32,
        intermediate_size=64,
        num_prelude_layers=1,
        num_trunk_layers=2,
        num_coda_layers=1,
        num_recursions=1,
        max_recursions=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        prelude_layer_types=["gqa"],
        trunk_layer_types=["gqa", "gqa"],
        coda_layer_types=["gqa"],
        use_loop_cond=False,
        unet_skips=True,
        value_embeds=1,
        logit_softcap=0.0,
        use_chunked_ce=False,
        max_position_embeddings=64,
    )
    model = OrreryForCausalLM(cfg).float().eval()
    # Activate non-zero U-Net skip gates and value-embed gate on coda[0] so skipping either causes a large diff!
    with torch.no_grad():
        model.model.unet_skip_gates.gate.copy_(torch.tensor([0.45, -0.35], dtype=torch.float32))
        for blk in (*model.model.prelude, *model.model.trunk, *model.model.coda):
            if blk.mixer.ve_gate is not None:
                blk.mixer.ve_gate.fill_(0.5)

    ids = torch.randint(4, TINY_VOCAB_SIZE, (2, 12), generator=torch.Generator().manual_seed(17))
    with torch.no_grad():
        out = model.model(input_ids=ids, capture_recursion=1)
    assert out.captured_hidden is not None
    assert float((out.captured_hidden - out.last_hidden_state).abs().max().item()) == 0.0

