"""Tier-B low-precision training tests (S3):
  1. Pure SR-BF16 weights + grads (--sr-bf16-weights) with FP32 guards (RMSNorm/QK-Norm/RoPE/value_lam/embed/CE)
  2. Compiled OCP FP8 linear (--ocp-fp8-linear, e4m3fn + e5m2 via torch._scaled_mm, NEVER fnuz) + late BF16 decay
  3. SAMuon-lite (--samuon-rho) + Cautious WD (--cautious-wd) with exact checkpoint/resume persistence
  4. Strict opt-in defaults: lazy import + 0 ULP default parity + resume mismatch protection.
"""
from __future__ import annotations

import ast
import copy
import json
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import orrery.checkpointing as checkpointing
from orrery import train_lm
from orrery.configuration_orrery import OrreryConfig
from orrery.modeling_orrery import OrreryForCausalLM, RMSNorm, RotaryEmbedding
from orrery.muon import HybridMuonAdamW
from orrery.tests.test_training_fixes import _load_state, run_env  # noqa: F401


def _mini_cfg(**overrides) -> OrreryConfig:
    base = dict(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=96,
        num_prelude_layers=1,
        num_trunk_layers=2,
        num_coda_layers=1,
        num_recursions=1,
        prelude_layer_types=["gqa"],
        trunk_layer_types=["deltanet", "gqa"],
        coda_layer_types=["gqa"],
        num_attention_heads=4,
        num_key_value_heads=2,
        use_loop_cond=False,
        logit_softcap=0.0,
        max_position_embeddings=64,
        tie_word_embeddings=True,
        use_chunked_ce=False,
        attn_value_residual=True,
    )
    base.update(overrides)
    return OrreryConfig(**base)


def _mini_model(seed: int = 0, **overrides) -> OrreryForCausalLM:
    torch.manual_seed(seed)
    return OrreryForCausalLM(_mini_cfg(**overrides)).float()


# --------------------------------------------------------------------------------------------------------------
# Pillar 1: Pure SR-BF16 Weights + FP32 Guards
# --------------------------------------------------------------------------------------------------------------
def test_sr_bf16_conversion_dtypes_vram_and_fp32_guards():
    import orrery.lowprec_training as lp

    model = _mini_model(seed=7)
    before_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    report = lp.apply_sr_bf16_weights(model)

    assert report["converted_modules"] > 0
    assert report["converted_params"] > 0
    assert report["fp32_guards_ok"] is True
    assert report["saved_bytes"] == report["bf16_param_bytes"]
    after_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    assert before_bytes - after_bytes == report["saved_bytes"]
    assert after_bytes < before_bytes

    # Every eligible 2D hidden Linear weight is bfloat16; guarded layers stay fp32.
    bf16_names = []
    for name, mod in model.named_modules():
        if isinstance(mod, RMSNorm):
            assert mod.weight.dtype == torch.float32, f"RMSNorm {name} must stay fp32"
        if isinstance(mod, RotaryEmbedding):
            mod(past_len=0, seq_len=8, device=torch.device("cpu"))
            assert mod._cos_cache is not None and mod._cos_cache.dtype == torch.float32
            assert mod._sin_cache is not None and mod._sin_cache.dtype == torch.float32
        if lp.is_sr_bf16_eligible_linear(name, mod):
            assert mod.weight.dtype == torch.bfloat16, f"Eligible linear {name} must be bf16"
            bf16_names.append(name)
    assert len(bf16_names) == report["converted_modules"]

    # Embeddings, lm_head, value_lam, alpha_proj, beta_proj remain fp32 by default.
    assert model.model.embed_tokens.weight.dtype == torch.float32
    assert model.lm_head.weight.dtype == torch.float32
    value_lams = [p for n, p in model.named_parameters() if n.endswith("value_lam")]
    assert value_lams and all(p.dtype == torch.float32 for p in value_lams)
    for n, p in model.named_parameters():
        if any(tag in n for tag in ("alpha_proj", "beta_proj", "router", "attn_gate")):
            assert p.dtype == torch.float32, f"Guarded control param {n} must stay fp32"

    # Guard check must fail closed if a guarded parameter is tampered with to bf16.
    first_lam = value_lams[0]
    first_lam.data = first_lam.data.to(torch.bfloat16)
    with pytest.raises(RuntimeError, match="FP32 guard"):
        lp.verify_fp32_guards(model)


def test_sr_bf16_upcasts_bf16_hf_resume_guarded_layers_to_fp32():
    """Simulates loading a BF16 HF export via --resume and enabling --sr-bf16-weights."""
    import orrery.lowprec_training as lp

    model = _mini_model(seed=13).to(dtype=torch.bfloat16)
    assert all(p.dtype == torch.bfloat16 for p in model.parameters() if p.is_floating_point())

    report = lp.apply_sr_bf16_weights(model)
    assert report["fp32_guards_ok"] is True
    assert report["converted_modules"] > 0
    for name, mod in model.named_modules():
        if isinstance(mod, RMSNorm):
            assert mod.weight.dtype == torch.float32, f"RMSNorm {name} was not restored to fp32"
        if lp.is_sr_bf16_eligible_linear(name, mod):
            assert mod.weight.dtype == torch.bfloat16
    assert model.model.embed_tokens.weight.dtype == torch.float32
    assert model.lm_head.weight.dtype == torch.float32
    value_lams = [p for n, p in model.named_parameters() if n.endswith("value_lam")]
    assert value_lams and all(p.dtype == torch.float32 for p in value_lams)


def test_sr_bf16_weight_update_is_unbiased_below_half_ulp():
    import orrery.lowprec_training as lp

    # At 1.0, bf16 spacing downward is 2^-8 = 0.00390625; step = 2^-11 is 1/8 ULP (round-to-nearest stagnates at 0).
    n = 200_000
    step_delta = 2.0 ** -11
    w_rtn = torch.ones(n, dtype=torch.bfloat16)
    delta = torch.full((n,), step_delta, dtype=torch.float32)
    w_rtn.add_(delta.to(torch.bfloat16), alpha=-1.0)
    assert torch.equal(w_rtn, torch.ones(n, dtype=torch.bfloat16)), "sanity: RTN stagnates below 0.5 ULP"

    w_sr = torch.ones(n, dtype=torch.bfloat16)
    gen = torch.Generator().manual_seed(1234)
    lp.sr_weight_update_(w_sr, delta, lr=1.0, weight_decay=0.0, cautious_wd=False, generator=gen)
    unique_vals = set(w_sr.float().unique().tolist())
    assert unique_vals == {1.0 - 2.0 ** -8, 1.0}
    mean_move = (w_sr.float() - 1.0).mean().item()
    assert abs(mean_move - (-step_delta)) < 5e-5, (mean_move, -step_delta)

    # NaN / Inf safety
    special = torch.tensor([1.0, -2.0, float("inf"), -float("inf"), float("nan")], dtype=torch.bfloat16)
    lp.sr_weight_update_(special, torch.zeros(5), lr=0.1, weight_decay=0.0, generator=gen)
    assert torch.isposinf(special[2]) and torch.isneginf(special[3]) and torch.isnan(special[4])


@pytest.mark.parametrize("batched_ns", [False, True])
def test_sr_bf16_hybrid_muon_batched_unbatched_and_resume_bit_exact(batched_ns):
    import orrery.lowprec_training as lp

    def _run(steps: int, split_at: int | None = None):
        m = _mini_model(seed=19)
        lp.apply_sr_bf16_weights(m)
        opt = HybridMuonAdamW.from_model(
            m, adam_lr=2e-3, muon_lr=8e-3, weight_decay=0.05,
            batched_ns=batched_ns, cautious_wd=True, sr_weights=True,
        )
        for step in range(steps):
            if split_at is not None and step == split_at:
                sd_m = copy.deepcopy(m.state_dict())
                sd_o = copy.deepcopy(opt.state_dict())
                assert "sr_generator_states" in sd_o
                m2 = _mini_model(seed=999)
                lp.apply_sr_bf16_weights(m2)
                m2.load_state_dict(sd_m)
                opt2 = HybridMuonAdamW.from_model(
                    m2, adam_lr=2e-3, muon_lr=8e-3, weight_decay=0.05,
                    batched_ns=batched_ns, cautious_wd=True, sr_weights=True,
                )
                opt2.load_state_dict(sd_o)
                m, opt = m2, opt2
            g = torch.Generator().manual_seed(500 + step)
            x = torch.randint(3, 120, (2, 16), generator=g)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                loss = m(input_ids=x, labels=x).loss
            assert torch.isfinite(loss)
            loss.backward()
            opt.step()
        return m, opt

    m_full, o_full = _run(4, split_at=None)
    m_res, o_res = _run(4, split_at=2)
    for (n, p1), (_, p2) in zip(m_full.named_parameters(), m_res.named_parameters()):
        assert p1.dtype == p2.dtype and torch.equal(p1, p2), f"resume drift in {n}"
    assert "sr_generator_states" in o_full.state_dict()
    assert o_full.state_dict()["optimizer_options"]["sr_weights"] is True


# --------------------------------------------------------------------------------------------------------------
# Pillar 2: Compiled OCP FP8 Linear + Late BF16 Decay (NEVER fnuz)
# --------------------------------------------------------------------------------------------------------------
def test_ocp_fp8_dtypes_never_use_fnuz():
    import orrery.lowprec_training as lp

    assert lp.OCP_FP8_FWD_DTYPE is torch.float8_e4m3fn
    assert lp.OCP_FP8_BWD_DTYPE is torch.float8_e5m2
    for forbidden_name in ("float8_e4m3fnuz", "float8_e5m2fnuz"):
        if hasattr(torch, forbidden_name):
            forbidden = getattr(torch, forbidden_name)
            assert lp.OCP_FP8_FWD_DTYPE is not forbidden
            assert lp.OCP_FP8_BWD_DTYPE is not forbidden
            with pytest.raises(ValueError, match="fnuz"):
                lp.assert_ocp_fp8_dtype(forbidden)


@pytest.mark.parametrize("recipe", ["rowwise", "tensorwise"])
def test_ocp_fp8_linear_scaled_mm_contract_rowwise_and_tensorwise(recipe, monkeypatch):
    import orrery.lowprec_training as lp

    calls: list[dict] = []

    def _fake_scaled_mm(a, b, scale_a, scale_b, out_dtype):
        # Verify exact hardware tensor-core layout: a row-major (M, K), b column-major (K, N).
        assert a.ndim == 2 and b.ndim == 2
        assert a.is_contiguous()
        assert b.stride(0) == 1 and b.stride(1) == b.shape[0], f"b must be column-major, got stride {b.stride()}"
        assert scale_a.dtype == torch.float32 and scale_b.dtype == torch.float32
        calls.append({
            "a_dtype": a.dtype,
            "b_dtype": b.dtype,
            "a_shape": tuple(a.shape),
            "b_shape": tuple(b.shape),
            "scale_a_shape": tuple(scale_a.shape),
            "scale_b_shape": tuple(scale_b.shape),
            "out_dtype": out_dtype,
        })
        out = (a.float() * scale_a) @ (b.float() * scale_b)
        return out.to(out_dtype)

    monkeypatch.setattr(lp, "_can_use_hardware_fp8", lambda x, w: True)
    monkeypatch.setattr(lp, "_call_scaled_mm", _fake_scaled_mm)

    torch.manual_seed(42)
    ref = nn.Linear(32, 48, bias=True).float()
    fp8 = lp.OrreryFP8Linear.from_linear(copy.deepcopy(ref), recipe=recipe)

    x_ref = torch.randn(2, 16, 32, requires_grad=True)
    x_fp8 = x_ref.detach().clone().requires_grad_(True)

    y_ref = ref(x_ref)
    y_fp8 = fp8(x_fp8)
    g_out = torch.randn_like(y_ref)
    y_ref.backward(g_out)
    y_fp8.backward(g_out)

    assert len(calls) == 3  # forward, dx, dw
    # Forward: e4m3fn @ e4m3fn
    assert calls[0]["a_dtype"] is torch.float8_e4m3fn
    assert calls[0]["b_dtype"] is torch.float8_e4m3fn
    # Backward dx & dw: grad_output in e5m2, weight/input in e4m3fn
    assert calls[1]["a_dtype"] is torch.float8_e5m2
    assert calls[1]["b_dtype"] is torch.float8_e4m3fn
    assert calls[2]["a_dtype"] is torch.float8_e5m2
    assert calls[2]["b_dtype"] is torch.float8_e4m3fn

    if recipe == "rowwise":
        assert calls[0]["scale_a_shape"] == (32, 1) and calls[0]["scale_b_shape"] == (1, 48)
        assert calls[1]["scale_a_shape"] == (32, 1) and calls[1]["scale_b_shape"] == (1, 32)
        assert calls[2]["scale_a_shape"] == (48, 1) and calls[2]["scale_b_shape"] == (1, 32)
    else:
        for c in calls:
            assert c["scale_a_shape"] == () and c["scale_b_shape"] == ()

    # Numerical fidelity against FP32 reference (FP8 quantization error is ~2-6% relative)
    assert torch.isfinite(y_fp8).all()
    assert torch.isfinite(x_fp8.grad).all() and torch.isfinite(fp8.weight.grad).all()
    assert torch.isfinite(fp8.bias.grad).all()
    assert (y_fp8.float() - y_ref).norm() / y_ref.norm() < 0.08
    assert (x_fp8.grad.float() - x_ref.grad).norm() / x_ref.grad.norm() < 0.12
    assert (fp8.weight.grad.float() - ref.weight.grad).norm() / ref.weight.grad.norm() < 0.12


def test_ocp_fp8_linear_cpu_bf16_fallback_and_plain_switch():
    import orrery.lowprec_training as lp

    torch.manual_seed(5)
    base = nn.Linear(32, 48, bias=False)
    mod = lp.OrreryFP8Linear.from_linear(base, recipe="rowwise")
    assert mod.weight is base.weight  # zero weight copy

    x = torch.randn(2, 8, 32, requires_grad=True)
    y = mod(x)
    assert torch.isfinite(y).all()
    y.sum().backward()
    assert mod.weight.grad is not None and torch.isfinite(mod.weight.grad).all()

    # Toggle back to plain linear (late BF16 decay) without rebuilding parameter objects.
    mod.fp8_enabled = False
    x2 = torch.randn(2, 8, 32, requires_grad=True)
    y2 = mod(x2)
    assert torch.allclose(y2, F.linear(x2, mod.weight), atol=1e-6)

    # Works cleanly with torch.compile (aot_eager on CPU) both before and after BF16 decay switch.
    mod.fp8_enabled = True
    compiled = torch.compile(mod, backend="aot_eager")
    yc1 = compiled(torch.randn(2, 8, 32))
    assert torch.isfinite(yc1).all()
    mod.fp8_enabled = False
    yc2 = compiled(torch.randn(2, 8, 32))
    assert torch.isfinite(yc2).all()


def test_convert_to_ocp_fp8_linear_filter_and_plain_linear_forward():
    import orrery.lowprec_training as lp

    model = _mini_model(seed=11)
    n_conv = lp.convert_to_ocp_fp8_linear(model, recipe="rowwise", min_dim=16)
    assert n_conv > 0
    assert not isinstance(model.lm_head, lp.OrreryFP8Linear)
    for fqn, mod in model.named_modules():
        if any(bad in fqn for bad in ("lm_head", "mtp_heads", "router", "alpha_proj", "beta_proj", "attn_gate")):
            assert not isinstance(mod, lp.OrreryFP8Linear), f"{fqn} must not be FP8"

    fp8_mods = [m for m in model.modules() if isinstance(m, lp.OrreryFP8Linear)]
    assert len(fp8_mods) == n_conv
    assert all(m.fp8_enabled for m in fp8_mods)

    with train_lm.plain_linear_forward(model) as n_plain:
        assert n_plain == n_conv
        assert all(not m.fp8_enabled for m in fp8_mods)
    assert all(m.fp8_enabled for m in fp8_mods)


def test_ocp_fp8_decay_schedule_boundary():
    import orrery.lowprec_training as lp

    assert not lp.ocp_fp8_should_decay(99, 100, 0.0)
    assert lp.ocp_fp8_should_decay(0, 100, 1.0)
    # Final 15% of 100 steps => steps 85..99 (0-indexed) decay to BF16.
    assert not lp.ocp_fp8_should_decay(84, 100, 0.15)
    assert lp.ocp_fp8_should_decay(85, 100, 0.15)
    assert lp.ocp_fp8_should_decay(99, 100, 0.15)


# --------------------------------------------------------------------------------------------------------------
# Pillar 3: SAMuon-lite (--samuon-rho) + Cautious WD (--cautious-wd)
# --------------------------------------------------------------------------------------------------------------
def test_samuon_lite_rank1_spectral_head_boost_and_norm_preservation():
    import orrery.lowprec_training as lp
    from orrery.muon import newton_schulz_5

    torch.manual_seed(3)
    u_true = F.normalize(torch.randn(32), dim=0)
    v_true = F.normalize(torch.randn(48), dim=0)
    # Matrix with a strong top singular mode + isotropic bulk
    m_pre = 25.0 * torch.outer(u_true, v_true) + 0.5 * torch.randn(32, 48)
    orth = newton_schulz_5(m_pre, steps=5).float()

    # rho=0.0 is an exact identity
    v0 = torch.full((48,), 1.0 / math.sqrt(48))
    out0 = lp.samuon_lite_apply_(m_pre, orth.clone(), v0.clone(), rho=0.0)
    assert torch.equal(out0, orth)

    # rho=0.25 boosts alignment with (u_true, v_true) and preserves Frobenius norm
    v_buf = torch.full((48,), 1.0 / math.sqrt(48))
    out = orth.clone()
    for _ in range(3):
        out = lp.samuon_lite_apply_(m_pre, orth.clone(), v_buf, rho=0.25)
    assert abs(torch.dot(v_buf, v_true).item()) > 0.98
    proj_before = abs((u_true @ orth @ v_true).item())
    proj_after = abs((u_true @ out @ v_true).item())
    assert proj_after > proj_before * 1.15
    assert math.isclose(out.norm().item(), orth.norm().item(), rel_tol=1e-4)

    # Zero matrix must stay finite
    z_out = lp.samuon_lite_apply_(torch.zeros(16, 16), torch.zeros(16, 16), torch.ones(16) / 4.0, rho=0.2)
    assert torch.isfinite(z_out).all()


@pytest.mark.parametrize("batched_ns", [False, True])
def test_samuon_lite_optimizer_step_and_checkpoint_resume_bit_exact(batched_ns):
    def _run(steps: int, rho: float, split_at: int | None = None):
        m = _mini_model(seed=23)
        opt = HybridMuonAdamW.from_model(
            m, adam_lr=2e-3, muon_lr=8e-3, weight_decay=0.05,
            batched_ns=batched_ns, cautious_wd=True, samuon_rho=rho,
        )
        for step in range(steps):
            if split_at is not None and step == split_at:
                sd_m = copy.deepcopy(m.state_dict())
                sd_o = copy.deepcopy(opt.state_dict())
                m2 = _mini_model(seed=888)
                m2.load_state_dict(sd_m)
                opt2 = HybridMuonAdamW.from_model(
                    m2, adam_lr=2e-3, muon_lr=8e-3, weight_decay=0.05,
                    batched_ns=batched_ns, cautious_wd=True, samuon_rho=rho,
                )
                opt2.load_state_dict(sd_o)
                m, opt = m2, opt2
            g = torch.Generator().manual_seed(700 + step)
            x = torch.randint(3, 120, (2, 16), generator=g)
            opt.zero_grad(set_to_none=True)
            loss = m(input_ids=x, labels=x).loss
            loss.backward()
            opt.step()
        return m, opt

    m_full, o_full = _run(4, rho=0.15, split_at=None)
    m_res, o_res = _run(4, rho=0.15, split_at=2)
    m_off, o_off = _run(4, rho=0.0, split_at=None)

    # samuon_v persisted on all Muon params when rho > 0, absent when rho == 0
    muon_params_on = [p for g in o_full.param_groups if g.get("use_muon") for p in g["params"]]
    assert muon_params_on and all("samuon_v" in o_full.state[p] for p in muon_params_on)
    muon_params_off = [p for g in o_off.param_groups if g.get("use_muon") for p in g["params"]]
    assert all("samuon_v" not in o_off.state[p] for p in muon_params_off)

    # Bit-exact resume
    for (n, p1), (_, p2) in zip(m_full.named_parameters(), m_res.named_parameters()):
        assert torch.equal(p1, p2), f"SAMuon resume drift in {n}"
    for p1, p2 in zip(muon_params_on, [p for g in o_res.param_groups if g.get("use_muon") for p in g["params"]]):
        assert torch.equal(o_full.state[p1]["samuon_v"], o_res.state[p2]["samuon_v"])

    # rho=0.15 actually changes weights vs rho=0.0
    diffs = sum(1 for (_, a), (_, b) in zip(m_full.named_parameters(), m_off.named_parameters()) if not torch.equal(a, b))
    assert diffs > 0


# --------------------------------------------------------------------------------------------------------------
# CLI Validation, Lazy Import Guard, 0-ULP Default Parity, and E2E train_lm Integration
# --------------------------------------------------------------------------------------------------------------
def test_cli_defaults_and_validation():
    parser = train_lm.build_arg_parser()
    defaults = parser.parse_args([])
    assert train_lm.lowprec_opts_from_args(defaults) == {
        "sr_bf16_weights": False,
        "sr_bf16_include_embeddings": False,
        "ocp_fp8_linear": False,
        "ocp_fp8_recipe": "rowwise",
        "fp8_decay_to_bf16_frac": 0.0,
        "samuon_rho": 0.0,
    }

    bad_argvs = [
        ["--fp8", "--ocp-fp8-linear"],
        ["--fp8-decay-to-bf16-frac", "0.2"],
        ["--ocp-fp8-linear", "--fp8-decay-to-bf16-frac", "-0.1"],
        ["--ocp-fp8-linear", "--fp8-decay-to-bf16-frac", "1.5"],
        ["--ocp-fp8-linear", "--fp8-decay-to-bf16-frac", "nan"],
        ["--samuon-rho", "-0.1"],
        ["--samuon-rho", "1.0"],
        ["--samuon-rho", "nan"],
        ["--optimizer", "adamw", "--samuon-rho", "0.1"],
        ["--optimizer", "adamw", "--sr-bf16-weights"],
        ["--sr-bf16-include-embeddings"],
    ]
    for argv in bad_argvs:
        args = parser.parse_args(argv)
        with pytest.raises(ValueError, match="Invalid arguments"):
            train_lm._validate_run_args(args)


def test_train_lm_does_not_top_level_import_lowprec_and_default_is_0_ulp(run_env, monkeypatch):
    # Top-level import check (ZeroGPU bench stages only ORRERY_MODULES)
    tree = ast.parse(Path(train_lm.__file__).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module and "lowprec_training" in node.module:
            raise AssertionError("train_lm must lazy-import orrery.lowprec_training only when Tier-B flags are enabled")
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "lowprec_training" not in alias.name

    base = ("--optimizer", "muon", "--total-tokens", "320", "--steps", "2", "--save-state-every", "0")
    train_lm.main(run_env["argv"](*base))
    sd1 = _load_state(run_env["out"] / "training_state.pt")["model_state_dict"]

    # Poison every lowprec_training entry point: default run must never touch them and stay 0-ULP bit-identical.
    import orrery.lowprec_training as lp

    def _boom(*a, **k):
        raise AssertionError("lowprec_training must not be called when all Tier-B flags are off")

    for fn_name in ("apply_sr_bf16_weights", "convert_to_ocp_fp8_linear", "samuon_lite_apply_"):
        monkeypatch.setattr(lp, fn_name, _boom)

    out2 = run_env["tmp"] / "out_default_2"
    train_lm.main(run_env["argv"](*base, "--out", str(out2)))
    sd2 = _load_state(out2 / "training_state.pt")["model_state_dict"]
    assert sd1.keys() == sd2.keys()
    for k in sd1:
        assert sd1[k].dtype == sd2[k].dtype and torch.equal(sd1[k], sd2[k]), k


def test_train_lm_tier_b_e2e_cpu_with_fp8_decay_and_resume(run_env, monkeypatch):
    import orrery.lowprec_training as lp

    # Allow micro preset (hidden_size=64) to exercise OCP FP8 conversion end-to-end on CPU.
    monkeypatch.setattr(lp, "DEFAULT_OCP_FP8_MIN_DIM", 16)

    tier_b_flags = (
        "--optimizer", "muon",
        "--sr-bf16-weights",
        "--ocp-fp8-linear",
        "--fp8-decay-to-bf16-frac", "0.5",
        "--samuon-rho", "0.1",
        "--cautious-wd",
        "--save-state-every", "0",
    )

    # Full 4-step run: steps 1-2 in FP8, steps 3-4 decay to plain BF16.
    metrics = train_lm.main(run_env["argv"](*tier_b_flags, "--steps", "4"))
    assert metrics["steps_completed"] == 4
    assert math.isfinite(metrics["final_val"]["val_loss"])

    payload = _load_state(run_env["out"] / "training_state.pt")
    run_cfg = payload["extra"]["run_config"]
    assert run_cfg["lowprec_opts"] == {
        "sr_bf16_weights": True,
        "sr_bf16_include_embeddings": False,
        "ocp_fp8_linear": True,
        "ocp_fp8_recipe": "rowwise",
        "fp8_decay_to_bf16_frac": 0.5,
        "samuon_rho": 0.1,
    }
    # Check SR-BF16 saved weights include bf16 hidden linears and fp32 norms/embeddings
    msd = payload["model_state_dict"]
    assert msd["model.embed_tokens.weight"].dtype == torch.float32
    assert any(t.dtype == torch.bfloat16 for k, t in msd.items() if k.endswith(".weight") and "proj" in k)

    # Check FP8->BF16 decay event recorded in metrics.jsonl at step 3
    events = [
        json.loads(line)
        for line in (run_env["out"] / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    decay_events = [e for e in events if e.get("event") == "ocp_fp8_decay_to_bf16"]
    assert len(decay_events) == 1 and decay_events[0]["step"] == 3

    # Save at step 2, resume to step 4 -> succeeds and records decay at step 3.
    out_split = run_env["tmp"] / "out_split"
    train_lm.main(run_env["argv"](*tier_b_flags, "--steps", "2", "--out", str(out_split)))
    state_p = out_split / "training_state.pt"
    res = train_lm.main(
        run_env["argv"](*tier_b_flags, "--steps", "4", "--out", str(out_split), "--resume-state", str(state_p), "--allow-resume-mismatch")
    )
    assert res["resumed_from_step"] == 2 and res["steps_completed"] == 4

    # Resume refuses a changed lowprec_opts flag by name.
    with pytest.raises(checkpointing.ResumeMismatchError, match="lowprec_opts.samuon_rho"):
        train_lm.main(
            run_env["argv"](
                "--optimizer", "muon", "--sr-bf16-weights", "--ocp-fp8-linear",
                "--fp8-decay-to-bf16-frac", "0.5", "--samuon-rho", "0.2",
                "--cautious-wd", "--save-state-every", "0", "--steps", "2",
                "--out", str(out_split), "--resume-state", str(state_p),
            )
        )

    # Legacy checkpoint lacking lowprec_opts resumes cleanly with default Tier-B flags off.
    out_leg = run_env["tmp"] / "out_legacy"
    base_args = ("--optimizer", "muon", "--steps", "2", "--save-state-every", "0", "--out", str(out_leg))
    train_lm.main(run_env["argv"](*base_args))
    leg_payload = _load_state(out_leg / "training_state.pt")
    leg_payload["extra"]["run_config"].pop("lowprec_opts", None)
    leg_path = out_leg / "legacy_state.pt"
    torch.save(leg_payload, leg_path)
    res_leg = train_lm.main(run_env["argv"](*base_args, "--resume-state", str(leg_path)))
    assert res_leg["resumed_from_step"] == 2
