"""Regression and parity tests for Wave 5:
1. MXFP8 ``cache_weights_mode`` ('both' | 'fwd' | 'bwd') directional buffer caching & 2x VRAM cap density.
2. ``packed_doc_mask=False`` on single-conversation multi-file ``<|file_sep|>`` SFT & DPO/SimPO batches.
3. Length-sorted ``_score_pairs_no_grad_sorted`` and fused ``[chosen, rejected]`` ``score_pairs`` exact parity.
4. Dynamic 20-layer MoE ``compile_posttrain_blocks`` without Dynamo ``recompile_limit`` thrash or ``_orig_mod`` leaks.
"""
from __future__ import annotations

from array import array
import copy
import json
import logging
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch._dynamo
import torch.nn as nn

import orrery.lowprec_training as lp
from orrery.configuration_orrery import OrreryConfig
from orrery.lowprec_training import OrreryFP8Linear, convert_to_ocp_fp8_linear
from orrery.modeling_orrery import OrreryForCausalLM
from orrery.posttrain_code import (
    collate_examples,
    compile_posttrain_blocks,
    configure_chat_tokenizer,
    evaluate as evaluate_sft,
    main as sft_main,
    run_sft_microbatches,
)
from orrery.posttrain_preferences import (
    _score_pairs_no_grad_sorted,
    evaluate_preferences,
    main as pref_main,
    score_pairs,
    sequence_logprobs,
)
from orrery.tests.test_posttrain_code import fixture_model


def test_mxfp8_cache_weights_modes_fwd_bwd_both_and_cap_density(monkeypatch):
    calls = {"dual": 0, "row": 0, "col": 0}

    def fake_row(t: torch.Tensor):
        calls["row"] += 1
        q = t.to(torch.float32)
        s = torch.ones((t.shape[0], max(1, t.shape[1] // 32)), dtype=torch.uint8, device=t.device)
        return q, s

    def fake_col(t: torch.Tensor):
        calls["col"] += 1
        # Column-blocked weight layout mirrors _OcpMXFP8LinearFn: dx = dy @ wc_q.t() where wc_q is [in_features, out_features]
        # or dyc_q @ xc_q.t(): _OcpMXFP8LinearFn calls _call_mxfp8_scaled_mm(dyr_q, wc_q.t()) and (dyc_q, xc_q.t()).
        q = t.t().contiguous().to(torch.float32)
        s = torch.ones((q.shape[0], max(1, q.shape[1] // 32)), dtype=torch.uint8, device=t.device)
        return q, s

    def fake_dual(t: torch.Tensor):
        calls["dual"] += 1
        rq, rs = t.to(torch.float32), torch.ones((t.shape[0], max(1, t.shape[1] // 32)), dtype=torch.uint8, device=t.device)
        cq = t.t().contiguous().to(torch.float32)
        cs = torch.ones((cq.shape[0], max(1, cq.shape[1] // 32)), dtype=torch.uint8, device=t.device)
        return rq, rs, cq, cs

    def fake_scaled_mm(a: torch.Tensor, b: torch.Tensor, *, scale_a, scale_b, out_dtype=torch.bfloat16):
        return (a.float() @ b.float()).to(out_dtype)

    monkeypatch.setattr(lp, "_TRITON_MXFP8_AVAILABLE", True)
    monkeypatch.setattr(lp, "_is_blackwell_cuda", lambda dev: True)
    monkeypatch.setattr(lp, "_can_use_hardware_mxfp8", lambda x, w: True)
    monkeypatch.setattr(lp, "_call_mxfp8_scaled_mm", fake_scaled_mm)
    fake_ns = SimpleNamespace(
        mxfp8_quant_dual_blocked=fake_dual,
        mxfp8_quant_row_blocked=fake_row,
        mxfp8_quant_col_blocked=fake_col,
    )
    monkeypatch.setattr(torch.ops, "orrery", fake_ns, raising=False)

    # 1. fwd-only caches row buffers only and reuses them across 3 GA microbatches while quantizing col in backward.
    mod_fwd = OrreryFP8Linear(64, 64, bias=False, recipe="mxfp8", cache_fp8_weights=True, cache_weights_mode="fwd")
    assert mod_fwd._buffers["_fp8_wq_row_buf"] is not None and mod_fwd._buffers["_fp8_ws_row_buf"] is not None
    assert mod_fwd._buffers["_fp8_wq_col_buf"] is None and mod_fwd._buffers["_fp8_ws_col_buf"] is None
    assert "cache_weights_mode='fwd'" in mod_fwd.extra_repr()
    calls.update(dual=0, row=0, col=0)
    for _ in range(3):
        x = torch.randn(32, 64, requires_grad=True)
        y = mod_fwd(x)
        y.sum().backward()
    # 3 activation duals (x) + 3 grad_output duals (dy) = 6 duals; weight row = 0 (cached!), weight col = 3 (uncached!)
    assert calls["row"] == 0 and calls["col"] == 3 and calls["dual"] == 6

    # 2. Dynamic mode switch fwd -> bwd drops row buffers and populates col buffers immediately.
    mod_fwd.cache_weights_mode = "bwd"
    assert mod_fwd._buffers["_fp8_wq_row_buf"] is None and mod_fwd._buffers["_fp8_ws_row_buf"] is None
    assert mod_fwd._buffers["_fp8_wq_col_buf"] is not None and mod_fwd._buffers["_fp8_ws_col_buf"] is not None
    calls.update(dual=0, row=0, col=0)
    for _ in range(3):
        x = torch.randn(32, 64, requires_grad=True)
        y = mod_fwd(x)
        y.sum().backward()
    # Weight row = 3 (uncached), weight col = 0 (cached!)
    assert calls["row"] == 3 and calls["col"] == 0 and calls["dual"] == 6

    with pytest.raises(ValueError, match="cache_weights_mode"):
        mod_fwd.cache_weights_mode = "invalid"

    # Switching recipe mxfp8 -> tensorwise enables cache_weight_scales and populates directional tensorwise buffers.
    mod_fwd.fp8_recipe = "tensorwise"
    assert mod_fwd.cache_weight_scales is True
    assert mod_fwd._buffers["_fp8_sw_buf"] is not None
    assert mod_fwd._buffers["_fp8_wtq_buf"] is not None and mod_fwd._buffers["_fp8_wq_buf"] is None

    meta_mod = OrreryFP8Linear(
        64, 64, bias=False, recipe="tensorwise", cache_fp8_weights=True, cache_weights_mode="fwd", device="meta"
    )
    assert meta_mod._buffers["_fp8_wq_buf"] is not None and meta_mod._buffers["_fp8_wtq_buf"] is None
    meta_mod.cache_weights_mode = "bwd"
    assert meta_mod._buffers["_fp8_wq_buf"] is None and meta_mod._buffers["_fp8_wtq_buf"] is not None

    # 3. Under an identical byte budget, fwd and bwd cache 2x as many mxfp8 modules as both.
    class SixBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([nn.Linear(256, 256, bias=False) for _ in range(6)])

    # Each 256x256 matrix has 65,536 elems: 'both' = 135,168 B/mod, 'fwd'/'bwd' = 67,584 B/mod.
    # Cap = 275,000 B -> fits 2 modules in 'both', 4 modules in 'fwd' and 'bwd'.
    cap_bytes = 275_000
    m_both, m_f, m_b = SixBlock(), SixBlock(), SixBlock()
    convert_to_ocp_fp8_linear(
        m_both, recipe="mxfp8", min_dim=64, cache_fp8_weights=True, cache_weights_mode="both",
        cache_fp8_weights_max_bytes=cap_bytes,
    )
    convert_to_ocp_fp8_linear(
        m_f, recipe="mxfp8", min_dim=64, cache_fp8_weights=True, cache_weights_mode="fwd",
        cache_fp8_weights_max_bytes=cap_bytes,
    )
    convert_to_ocp_fp8_linear(
        m_b, recipe="mxfp8", min_dim=64, cache_fp8_weights=True, cache_weights_mode="bwd",
        cache_fp8_weights_max_bytes=cap_bytes,
    )
    n_both = sum(1 for m in m_both.modules() if isinstance(m, OrreryFP8Linear) and m.cache_fp8_weights)
    n_fwd = sum(1 for m in m_f.modules() if isinstance(m, OrreryFP8Linear) and m.cache_fp8_weights)
    n_bwd = sum(1 for m in m_b.modules() if isinstance(m, OrreryFP8Linear) and m.cache_fp8_weights)
    assert n_both == 2 and n_fwd == 4 and n_bwd == 4


def test_intra_doc_mask_multifile_file_sep_zero_train_eval_drift():
    torch.manual_seed(11)
    cfg = OrreryConfig.minimal_pretrain_core(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_trunk_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        intra_doc_mask=True,
        attn_value_residual=True,
        bos_token_id=15,
        pad_token_id=0,
    )
    model = OrreryForCausalLM(cfg).to(torch.float32)

    # Single multi-file conversation containing <|file_sep|> (token 15 == bos_token_id) in prompt & response.
    seq_a = [20, 21, 15, 30, 31, 15, 40, 41, 50, 51, 15, 60, 61, 2]
    seq_b = [99, 88, 15, 30, 31, 15, 40, 41, 50, 51, 15, 60, 61, 2]  # differs ONLY before first <|file_sep|>
    ex_a = {"input_ids": array("I", seq_a), "target_tokens": 6, "answer_start": 8}
    ex_b = {"input_ids": array("I", seq_b), "target_tokens": 6, "answer_start": 8}

    batch_a = collate_examples([ex_a], 0, torch.device("cpu"))
    batch_b = collate_examples([ex_b], 0, torch.device("cpu"))

    model.eval()
    with torch.no_grad():
        lp_eval_a = sequence_logprobs(model, batch_a).item()
    model.train()
    with torch.no_grad():
        lp_train_a = sequence_logprobs(model, batch_a).item()
        lp_train_b = sequence_logprobs(model, batch_b).item()

    # Exact train/eval parity (0 step-0 DPO margin drift) AND cross-<|file_sep|> prompt visibility in train() mode!
    assert lp_train_a == pytest.approx(lp_eval_a, abs=1e-6, rel=1e-6)
    assert abs(lp_train_a - lp_train_b) > 1e-4, "Assistant tokens after <|file_sep|> must attend to early prompt tokens"

    # Same guarantee on posttrain_code SFT train vs eval.
    class _Tok:
        pad_token_id = 0

    sft_eval = evaluate_sft(model, [ex_a], 1, _Tok(), torch.device("cpu"))
    model.train()
    model.zero_grad(set_to_none=True)
    sft_train_loss, _, _ = run_sft_microbatches(model, [[ex_a]], 0, torch.device("cpu"))
    assert sft_train_loss.item() == pytest.approx(sft_eval, abs=1e-6, rel=1e-6)


def test_preference_sorted_batched_no_grad_and_fused_pair_exact_parity():
    torch.manual_seed(23)
    cfg = OrreryConfig.minimal_pretrain_core(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_trunk_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=3,
        num_experts_per_tok=2,
        shared_expert_intermediate_size=128,
        use_aux_loss_free_router=True,
        router_bias_mode="pi",
        router_aux_loss_coef=0.0,
        logit_softcap=30.0,
        intra_doc_mask=True,
        bos_token_id=15,
        pad_token_id=0,
    )
    model_a = OrreryForCausalLM(cfg).to(torch.float32)
    model_b = copy.deepcopy(model_a)

    class _Tok:
        pad_token_id = 0

    tok = _Tok()
    rng = torch.Generator().manual_seed(101)
    rows = []
    for i in range(15):
        p_len = 6 + (i * 7) % 45
        c_len = 4 + (i * 11) % 38
        r_len = 3 + (i * 13) % 52
        p_ids = torch.randint(3, 250, (p_len,), generator=rng).tolist()
        c_ids = p_ids + torch.randint(3, 250, (c_len,), generator=rng).tolist() + [2]
        r_ids = p_ids + torch.randint(3, 250, (r_len,), generator=rng).tolist() + [2]
        rows.append(
            {
                "chosen": {"input_ids": array("I", c_ids), "target_tokens": c_len + 1, "answer_start": p_len},
                "rejected": {"input_ids": array("I", r_ids), "target_tokens": r_len + 1, "answer_start": p_len},
                "reference": (-12.0, -14.0),
            }
        )

    # 1. _score_pairs_no_grad_sorted batches multiple lengths in far fewer forward passes with exact score parity.
    model_a.eval()
    fwd_calls = 0
    orig_fwd = model_a.model.forward

    def counted_fwd(*a, **kw):
        nonlocal fwd_calls
        fwd_calls += 1
        return orig_fwd(*a, **kw)

    with torch.no_grad():
        ref_c, ref_r, ref_cl, ref_rl = [], [], [], []
        for row in rows:
            c1, r1, cl1, rl1 = score_pairs(
                model_a, tok, [row], torch.device("cpu"), 16, return_lengths=True, pair_pack_max_tokens=0
            )
            ref_c.append(c1[0])
            ref_r.append(r1[0])
            ref_cl.append(cl1[0])
            ref_rl.append(rl1[0])
        ref_c_t, ref_r_t = torch.stack(ref_c), torch.stack(ref_r)
        ref_cl_t, ref_rl_t = torch.stack(ref_cl), torch.stack(ref_rl)

    with patch.object(model_a.model, "forward", side_effect=counted_fwd):
        bat_c, bat_r, bat_cl, bat_rl = _score_pairs_no_grad_sorted(
            model_a, tok, rows, torch.device("cpu"), 16, max_batch_tokens=384, max_batch_seqs=8, return_lengths=True
        )
    assert fwd_calls <= 10, f"Expected length-sorted packing to cut 30 B=1 forwards to <=10, got {fwd_calls}"
    torch.testing.assert_close(bat_c, ref_c_t, atol=1e-5, rtol=1e-6)
    torch.testing.assert_close(bat_r, ref_r_t, atol=1e-5, rtol=1e-6)
    torch.testing.assert_close(bat_cl, ref_cl_t, atol=0, rtol=0)
    torch.testing.assert_close(bat_rl, ref_rl_t, atol=0, rtol=0)

    ev_small = evaluate_preferences(model_a, tok, rows, torch.device("cpu"), 1, 0.1, 16, max_batch_tokens=128)
    ev_large = evaluate_preferences(model_a, tok, rows, torch.device("cpu"), 1, 0.1, 16, max_batch_tokens=1024)
    for k in ("loss", "preference_loss", "chosen_nll", "accuracy", "reward_margin", "policy_logprob_margin"):
        assert ev_small[k] == pytest.approx(ev_large[k], abs=1e-5, rel=1e-6)

    # Empty validation rows or exceptions inside evaluate_preferences raise ValueError AND restore model.training!
    model_a.train()
    with pytest.raises(ValueError, match="at least one pair"):
        evaluate_preferences(model_a, tok, [], torch.device("cpu"), 1, 0.1, 16)
    assert model_a.training is True

    # 2. Fused [chosen, rejected] training pass matches unfused forward+backward gradients & ALF router load stats.
    model_a.train()
    model_b.train()
    model_a.reset_aux_loss_free_router_accumulators()
    model_b.reset_aux_loss_free_router_accumulators()
    # Cap = 160 -> fuses short pairs into 1 call and splits long pairs (>80 padded width) into 2 calls.
    fused_calls = 0
    orig_fwd_a = model_a.model.forward

    def counted_train_fwd(*a, **kw):
        nonlocal fused_calls
        fused_calls += 1
        return orig_fwd_a(*a, **kw)

    with patch.object(model_a.model, "forward", side_effect=counted_train_fwd):
        for row in rows[:6]:
            ca, ra, cla, rla = score_pairs(
                model_a, tok, [row], torch.device("cpu"), 16, return_lengths=True, pair_pack_max_tokens=160
            )
            ((ca - ra) / cla).sum().backward()
    for row in rows[:6]:
        cb, rb, clb, rlb = score_pairs(
            model_b, tok, [row], torch.device("cpu"), 16, return_lengths=True, pair_pack_max_tokens=0
        )
        ((cb - rb) / clb).sum().backward()

    assert 6 <= fused_calls < 12, f"Expected hybrid fused+fallback call count in [6, 11], got {fused_calls}"
    for (na, pa), (nb, pb) in zip(model_a.named_parameters(), model_b.named_parameters(), strict=True):
        assert na == nb
        if pa.grad is not None:
            torch.testing.assert_close(pa.grad, pb.grad, atol=2e-5, rtol=2e-5)
    for ma, mb in zip(model_a.modules(), model_b.modules(), strict=True):
        if hasattr(ma, "_expert_load_sum"):
            torch.testing.assert_close(ma._expert_load_sum, mb._expert_load_sum, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(ma._expert_load_tokens, mb._expert_load_tokens, atol=0, rtol=0)


def test_compile_posttrain_blocks_20layer_moe_no_recompile_thrash_and_clean_export(tmp_path):
    torch._dynamo.reset()
    torch._dynamo.config.recompile_limit = 8
    hits: list[str] = []

    class _Handler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            msg = record.getMessage()
            if "recompile_limit" in msg or "cache_size_limit" in msg:
                hits.append(msg.splitlines()[0])

    dyn_logger = logging.getLogger("torch._dynamo")
    handler = _Handler()
    dyn_logger.addHandler(handler)
    try:
        dense_src, tok = fixture_model(tmp_path)
        dense_cfg = OrreryConfig.from_pretrained(dense_src, local_files_only=True)
        moe_cfg = OrreryConfig(
            **{
                **dense_cfg.to_dict(),
                "num_trunk_layers": 10,
                "trunk_layer_types": ["gqa"] * 10,
                "num_experts": 3,
                "num_experts_per_tok": 2,
                "shared_expert_intermediate_size": dense_cfg.intermediate_size,
                "use_aux_loss_free_router": True,
                "router_bias_mode": "pi",
                "router_aux_loss_coef": 0.0,
                "intra_doc_mask": True,
                "bos_token_id": 15,
            }
        )
        torch.manual_seed(31)
        moe_model = OrreryForCausalLM(moe_cfg)
        moe_src = tmp_path / "moe10_src"
        moe_model.save_pretrained(moe_src, safe_serialization=True)
        tok.save_pretrained(moe_src)

        orig_compile = torch.compile

        def aot_compile(mod, *a, **kw):
            kw.setdefault("backend", "aot_eager")
            return orig_compile(mod, *a, **kw)

        with patch("torch.compile", side_effect=aot_compile):
            n_blk = compile_posttrain_blocks(moe_model)
            assert n_blk == 10
            assert torch._dynamo.config.recompile_limit >= 68
            for width in (16, 24, 40, 56):
                ids = torch.randint(3, len(tok), (2, width))
                msk = torch.ones_like(ids)
                msk[1, -4:] = 0
                lbl = ids.clone()
                lbl[:, :4] = -100
                lbl[msk == 0] = -100
                moe_model.train()
                loss = sequence_logprobs(moe_model, {"input_ids": ids, "labels": lbl, "attention_mask": msk}).sum()
                loss.backward()
                moe_model.zero_grad(set_to_none=True)
                moe_model.eval()
                with torch.no_grad():
                    _ = sequence_logprobs(moe_model, {"input_ids": ids, "labels": lbl, "attention_mask": msk})
            assert not hits, f"Unexpected Dynamo recompile_limit hits: {hits}"

            # Also verify E2E posttrain_preferences & posttrain_code export cleanly with compiled blocks (no _orig_mod).
            pref_train = tmp_path / "p_train.jsonl"
            pref_val = tmp_path / "p_val.jsonl"
            pref_train.write_text(
                "\n".join(
                    json.dumps({"prompt": f"Task {i} " + ("x " * (3 * i)), "chosen": "return 1", "rejected": "return 0"})
                    for i in range(4)
                )
                + "\n",
                encoding="utf8",
            )
            pref_val.write_text(
                json.dumps({"prompt": "Val task", "chosen": "return 1", "rejected": "return 0"}) + "\n",
                encoding="utf8",
            )
            pref_out = tmp_path / "pref_compiled_out"
            with pytest.raises(ValueError, match="--compile requires CUDA"):
                pref_main(
                    [
                        "--model", str(moe_src), "--train", str(pref_train), "--validation", str(pref_val),
                        "--out", str(pref_out), "--steps", "1", "--device", "cpu", "--compile",
                    ]
                )

            # Exercise full E2E pref_main (--tune full + --fused-projections + resume) with compiled blocks/experts active
            # at the exact post-resume stage where ``if args.compile: compile_posttrain_blocks(policy)`` runs!
            orig_eval_pref = evaluate_preferences

            def compile_then_eval(model, *a, **kw):
                compile_posttrain_blocks(model)
                return orig_eval_pref(model, *a, **kw)

            with patch("orrery.posttrain_preferences.evaluate_preferences", side_effect=compile_then_eval):
                pref_common = [
                    "--model", str(moe_src), "--train", str(pref_train), "--validation", str(pref_val),
                    "--out", str(pref_out), "--steps", "2", "--device", "cpu", "--attn-backend", "auto",
                    "--batch-size", "1", "--grad-accum", "2", "--max-length", "128",
                    "--tune", "full", "--fused-projections", "--use-aux-loss-free-router", "--router-bias-mode", "pi",
                    "--eval-every", "1", "--save-every", "1", "--log-every", "1", "--lr", "0.0005",
                ]
                pref_main(pref_common + ["--stop-after-step", "1"])
                pref_main(pref_common + ["--resume", str(pref_out / "state.pt")])

            for sub in ("best", "last"):
                exp_pref = OrreryForCausalLM.from_pretrained(pref_out / sub, local_files_only=True)
                sd_pref = exp_pref.state_dict()
                assert not any("_orig_mod" in k for k in sd_pref)
                assert not any(k.endswith(".gate_up_proj.weight") or k.endswith(".qkv_proj.weight") for k in sd_pref)
            sft_train = tmp_path / "s_train.jsonl"
            sft_val = tmp_path / "s_val.jsonl"
            sft_train.write_text(
                "\n".join(json.dumps({"prompt": f"SFT {i}", "response": "return 1"}) for i in range(3)) + "\n",
                encoding="utf8",
            )
            sft_val.write_text(json.dumps({"prompt": "SFT val", "response": "return 1"}) + "\n", encoding="utf8")
            sft_out = tmp_path / "sft_out"
            orig_eval_sft = evaluate_sft
            orig_run_sft = run_sft_microbatches
            saw_compiled_during_sft_step = []

            def compile_then_eval_sft(model, *a, **kw):
                compile_posttrain_blocks(model)
                return orig_eval_sft(model, *a, **kw)

            def checked_run_sft(model, *a, **kw):
                # In the first 2-step process, evaluate() at step 0 compiled the model once; step 2 proves step 1 +
                # evaluate() + save_state() kept live blocks compiled! On the resumed process (where step==2 skips
                # step-0 initial validation), compile once before step 3 just as ``if args.compile:`` does at startup.
                if len(saw_compiled_during_sft_step) == 2 and not hasattr(model.model.trunk[0], "_orig_mod"):
                    compile_posttrain_blocks(model)
                saw_compiled_during_sft_step.append(hasattr(model.model.trunk[0], "_orig_mod"))
                return orig_run_sft(model, *a, **kw)

            with (
                patch("orrery.posttrain_code.evaluate", side_effect=compile_then_eval_sft),
                patch("orrery.posttrain_code.run_sft_microbatches", side_effect=checked_run_sft),
            ):
                sft_common = [
                    "--model", str(moe_src), "--train", str(sft_train), "--validation", str(sft_val),
                    "--out", str(sft_out), "--steps", "3", "--device", "cpu", "--attn-backend", "auto",
                    "--batch-size", "1", "--grad-accum", "1", "--max-length", "128",
                    "--tune", "shared-expert-outputs", "--use-aux-loss-free-router", "--router-bias-mode", "pi",
                    "--eval-every", "1", "--save-every", "1", "--log-every", "1",
                ]
                sft_main(sft_common + ["--stop-after-step", "2"])
                sft_main(sft_common + ["--resume", str(sft_out / "state.pt")])

            assert saw_compiled_during_sft_step == [True, True, True], (
                f"Expected compiled blocks to stay wrapped across SFT steps/saves/resumes, got {saw_compiled_during_sft_step}"
            )
            for sub in ("best", "last"):
                exported = OrreryForCausalLM.from_pretrained(sft_out / sub, local_files_only=True)
                assert not any("_orig_mod" in k for k in exported.state_dict())
    finally:
        dyn_logger.removeHandler(handler)
        torch._dynamo.reset()
