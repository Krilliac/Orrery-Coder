"""CPU-only tests for Layer B Forward-Pass Residual Health & Contradiction Gate.

Verifies:
  1. Sentinel layer resolution (20-layer Orrery 1B -> L10/L15/L19) and fail-closed config validation.
  2. Exact 0.0 step-0 warm-start diff (`ZeroInitLinear`), exact `forward` == `forward_step` streaming
     parity (`< 1e-5`), strict causality, and finite autograd across all gate parameters.
  3. Runtime outlier clamping: healthy tokens bit-for-bit untouched (`0.0`), RMS norm blow-up
     clamped without polluting baseline EMA, single-channel kurtosis spike caught & clamped,
     finite extreme FP32/BF16 overflow spikes (`1e12`, `1e20`) never producing `NaN`, upstream
     non-sentinel `h_in` blow-up clamping, and NaN/Inf fail-safe recovery.
  4. Repetition-loop detection & hidden-state subspace orthogonalization: breaks looping attractor
     while preserving orthogonal semantic features, never triggers on near-zero `1e-5` repeats,
     and never pushes escaping deltas (`dot(delta, attractor) < 0`) back into the loop.
  5. Real `OrreryForCausalLM` warm-start graft (`ResidualHealthGraft` + `UpdateAwareDeltaCell`):
     exact `0.0` step-0 logit diff in FP32 AND BF16, calibrated clean-token `0.0` no-op under
     `runtime_repair=True`, NaN on first sentinel layer shielded from poisoning `UpdateAwareDeltaCell`
     or downstream healthy tokens, real contradiction surprise spike triggering FFN refinement ONLY
     on contradicted tokens, live outlier clamping, `use_adaptive_loop=True` compatibility,
     detached non-streaming state (no autograd leak), and clean hook detachment.
  6. `generate_with_health_repair`: `-inf` masked `logit_entropy_nats`, fail-closed arg validation,
     streaming flag restoration in `finally`, breaks periodic `helloworlds-`-style token loops via
     latent backtracking + looping-subspace penalty, ignores prompt-only repeats, and runs
     end-to-end on real grafted `OrreryForCausalLM`.
"""
from __future__ import annotations

import math
import os
from types import SimpleNamespace

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HIP_VISIBLE_DEVICES"] = "-1"

import pytest
import torch
import torch.nn as nn

from orrery.configuration_orrery import OrreryConfig
from orrery.modeling_orrery import OrreryForCausalLM
from orrery.residual_health_gate import (
    ResidualHealthConfig,
    ResidualHealthGate,
    ResidualHealthGraft,
    compute_rms_and_excess_kurtosis,
    detect_periodic_token_loop,
    generate_with_health_repair,
    logit_entropy_nats,
    resolve_sentinel_layers,
)


def _make_tiny_orrery(
    num_layers: int = 4,
    hidden_size: int = 64,
    vocab_size: int = 128,
    *,
    use_adaptive_loop: bool = False,
) -> OrreryForCausalLM:
    torch.manual_seed(1234)
    extra = (
        {"use_adaptive_loop": True, "adaptive_loop_range": [1, 3], "adaptive_max_passes": 2, "adaptive_threshold": 0.5}
        if use_adaptive_loop
        else {}
    )
    cfg = OrreryConfig.minimal_pretrain_core(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_trunk_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        **extra,
    )
    model = OrreryForCausalLM(cfg)
    model.eval()
    return model


def test_resolve_sentinel_layers_and_config_validation() -> None:
    assert resolve_sentinel_layers(20) == (10, 15, 19)
    assert resolve_sentinel_layers(4) == (2, 3)
    assert resolve_sentinel_layers(4, explicit=(1, 2, -1)) == (1, 2, 3)
    assert resolve_sentinel_layers(20, explicit=(19, 10, 15, 10)) == (10, 15, 19)

    with pytest.raises(ValueError, match="empty"):
        resolve_sentinel_layers(20, explicit=())
    with pytest.raises(ValueError, match="out of bounds"):
        resolve_sentinel_layers(4, explicit=(4,))
    with pytest.raises(ValueError, match="norm_spike_ratio"):
        ResidualHealthConfig(hidden_size=32, norm_spike_ratio=1.0)
    with pytest.raises(ValueError, match="kurtosis_threshold"):
        ResidualHealthConfig(hidden_size=32, kurtosis_threshold=0.0)
    with pytest.raises(ValueError, match="norm_spike_ratio"):
        ResidualHealthConfig(hidden_size=32, norm_spike_ratio=float("nan"))
    with pytest.raises(ValueError, match="loop_damp_strength"):
        ResidualHealthConfig(hidden_size=32, loop_damp_strength=1.5)
    with pytest.raises(ValueError, match="eps"):
        ResidualHealthConfig(hidden_size=32, eps=0.0)
    with pytest.raises(ValueError, match="contradiction_threshold"):
        ResidualHealthConfig(hidden_size=32, contradiction_threshold=1.0)

    # Empty sequence & mismatched h_in shape fail closed
    gate = ResidualHealthGate(ResidualHealthConfig(hidden_size=32))
    with pytest.raises(ValueError, match="T must be >= 1"):
        gate(torch.zeros(1, 0, 32))
    with pytest.raises(ValueError, match="h_in shape"):
        gate(torch.zeros(1, 4, 32), torch.zeros(1, 3, 32))


def test_step0_lossless_streaming_parity_causality_and_autograd() -> None:
    torch.manual_seed(7)
    cfg = ResidualHealthConfig(hidden_size=32, gate_rank=16, runtime_repair=False)
    gate = ResidualHealthGate(cfg)
    h_in = torch.randn(2, 10, 32)
    h_out = h_in + 0.3 * torch.randn(2, 10, 32)
    surprise = torch.rand(2, 10, 4) * 3.0

    # 1. Exact 0.0 step-0 warm-start diff via ZeroInitLinear
    out0 = gate(h_out, h_in, surprise_norm=surprise)
    assert torch.equal(out0, h_out), f"Expected exact 0.0 diff at init, got {(out0 - h_out).abs().max().item()}"

    # Enable non-zero learned projection to test streaming parity, causality, and gradients
    with torch.no_grad():
        gate.repair_up.weight.normal_(std=0.05)

    # 2. Exact streaming forward_step == full-sequence forward parity (both runtime_repair False & True)
    for do_rep in (False, True):
        full = gate(
            h_out,
            h_in,
            surprise_norm=surprise,
            runtime_repair=do_rep,
            return_state=True,
            return_telemetry=True,
        )
        st = None
        step_outs = []
        step_rms = []
        step_cos = []
        for t in range(h_out.shape[1]):
            ot, st, tel = gate.forward_step(
                h_out[:, t],
                h_in[:, t],
                st,
                surprise_norm=surprise[:, t],
                runtime_repair=do_rep,
            )
            step_outs.append(ot)
            step_rms.append(tel["rms"])
            step_cos.append(tel["loop_cosine"])
        assert torch.allclose(full["output"], torch.stack(step_outs, dim=1), atol=1e-5)
        assert torch.allclose(full["telemetry"].rms, torch.stack(step_rms, dim=1), atol=1e-5)
        assert torch.allclose(full["telemetry"].loop_cosine, torch.stack(step_cos, dim=1), atol=1e-5)
        assert torch.allclose(full["state"].baseline_rms, st.baseline_rms, atol=1e-5)
        assert torch.allclose(full["state"].baseline_surprise, st.baseline_surprise, atol=1e-5)
        assert torch.equal(full["state"].consec_loop, st.consec_loop)

    # 3. Strict causality: mutating future tokens t >= 5 causes EXACT 0.0 change on t < 5
    h_out_mut = h_out.clone()
    h_out_mut[:, 5:, :] += 25.0
    for do_rep in (False, True):
        o1 = gate(h_out, h_in, surprise_norm=surprise, runtime_repair=do_rep)
        o2 = gate(h_out_mut, h_in, surprise_norm=surprise, runtime_repair=do_rep)
        assert torch.equal(o1[:, :5, :], o2[:, :5, :])
        assert (o1[:, 5:, :] - o2[:, 5:, :]).abs().max().item() > 1e-3

    # 4. Finite autograd across input and ALL trainable parameters
    h_req = h_out.clone().requires_grad_(True)
    loss = gate(h_req, h_in, surprise_norm=surprise, runtime_repair=False).pow(2).mean()
    loss.backward()
    assert h_req.grad is not None and torch.isfinite(h_req.grad).all()
    for name, param in gate.named_parameters():
        assert param.grad is not None, f"Missing grad on {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite grad on {name}"


def test_outlier_clamping_rms_kurtosis_overflow_upstream_and_nan() -> None:
    torch.manual_seed(11)
    d = 128
    cfg = ResidualHealthConfig(
        hidden_size=d,
        gate_rank=16,
        norm_spike_ratio=4.0,
        kurtosis_threshold=25.0,
        channel_clip_sigma=5.0,
        init_baseline_rms=1.0,
        runtime_repair=True,
    )
    gate = ResidualHealthGate(cfg)

    h_in = torch.randn(1, 8, d) * 0.9
    h_out = h_in + torch.randn(1, 8, d) * 0.3

    # A. Healthy tokens are bit-for-bit untouched (0.0 diff) even with runtime_repair=True
    clean_res = gate(h_out, h_in, return_telemetry=True)
    assert not bool(clean_res["telemetry"].outlier_triggered.any())
    assert not bool(clean_res["telemetry"].repair_applied.any())
    assert torch.equal(clean_res["output"], h_out)

    # B. Inject full-vector RMS blow-up, single-channel kurtosis spike, second RMS blow-up, and NaN/+Inf
    h_corrupt = h_out.clone()
    h_corrupt[0, 2, :] = h_in[0, 2, :] + torch.randn(d) * 40.0
    h_corrupt[0, 4, 7] += 32.0
    h_corrupt[0, 5, :] = h_in[0, 5, :] + torch.randn(d) * 35.0
    h_corrupt[0, 6, 3] = float("nan")
    h_corrupt[0, 6, 11] = float("inf")

    res = gate(h_corrupt, h_in, return_telemetry=True)
    tel = res["telemetry"]
    out = res["output"].detach()

    for t_ok in (0, 1, 3, 7):
        assert not bool(tel.repair_applied[0, t_ok])
        assert torch.equal(out[0, t_ok], h_corrupt[0, t_ok])

    assert bool(tel.outlier_triggered[0, 2]) and bool(tel.outlier_triggered[0, 5])
    rms_after, kurt_after, nf_after = compute_rms_and_excess_kurtosis(out)
    assert float(rms_after[0, 2]) < 4.5
    assert float(rms_after[0, 5]) < 4.5

    assert float(tel.norm_ratio[0, 4]) < 4.0
    assert float(tel.excess_kurtosis[0, 4]) > 25.0
    assert bool(tel.outlier_triggered[0, 4])
    assert float(out[0, 4, 7].abs()) < 8.0
    assert float(kurt_after[0, 4]) < float(tel.excess_kurtosis[0, 4]) * 0.25

    assert bool(tel.nonfinite_triggered[0, 6])
    assert not bool(nf_after[0, 6])
    assert torch.isfinite(out).all()

    # C. Extreme finite FP32 & BF16 spikes (1e12, 1e20) must NEVER overflow kurtosis into NaN!
    for dtype in (torch.float32, torch.bfloat16):
        for mag in (1e12, 1e20):
            x_in = torch.randn(1, 4, d, dtype=dtype) * 0.5
            x_hi = x_in.clone()
            x_hi[0, 2, 0] = mag
            # Step-0 lossless mode (runtime_repair=False) preserves finite exact identity
            out_step0 = gate(x_hi, x_in, runtime_repair=False)
            assert torch.isfinite(out_step0).all()
            assert torch.equal(out_step0, x_hi)
            # Runtime repair mode clamps 1e12/1e20 spike cleanly without NaN
            r_hi = gate(x_hi, x_in, runtime_repair=True, return_telemetry=True)
            assert torch.isfinite(r_hi["telemetry"].excess_kurtosis).all()
            assert bool(r_hi["telemetry"].outlier_triggered[0, 2])
            assert torch.isfinite(r_hi["output"]).all()
            assert float(r_hi["output"].detach().float()[0, 2].abs().max()) < 20.0

    # D. NaN inside surprise_norm must NEVER poison gate output
    surp_nan = torch.tensor([[0.1, float("nan"), 0.2, 0.3]])
    out_sn = gate(h_out[:, :4], h_in[:, :4], surprise_norm=surp_nan, runtime_repair=True)
    assert torch.isfinite(out_sn).all()

    # E. Upstream finite blow-up already inside h_in is bounded too
    h_in_up = h_in[:, :4].clone()
    h_in_up[0, 2] = h_in_up[0, 2] * 50.0
    h_out_up = h_in_up.clone()
    r_up = gate(h_out_up, h_in_up, runtime_repair=True, return_telemetry=True)
    assert bool(r_up["telemetry"].outlier_triggered[0, 2])
    rms_up, _, _ = compute_rms_and_excess_kurtosis(r_up["output"].detach())
    assert float(rms_up[0, 2]) < 5.0


def test_repetition_loop_orthogonalization_near_zero_and_escaping_delta() -> None:
    torch.manual_seed(23)
    d = 64
    cfg = ResidualHealthConfig(
        hidden_size=d,
        gate_rank=16,
        loop_window=8,
        loop_cos_threshold=0.92,
        loop_min_consecutive=3,
        loop_damp_strength=0.75,
        runtime_repair=True,
    )
    gate = ResidualHealthGate(cfg)

    raw_u = torch.randn(d)
    u = raw_u / raw_u.norm()
    raw_v = torch.randn(d)
    raw_v = raw_v - torch.dot(raw_v, u) * u
    v = raw_v / raw_v.norm()

    scale = d ** 0.5
    h_in = torch.randn(1, 8, d) * 0.5
    h_out = h_in + torch.randn(1, 8, d) * 0.2
    for t in (2, 3, 4):
        h_in[0, t] = u * (0.5 * scale)
        h_out[0, t] = u * (1.0 * scale)
    h_in[0, 5] = u * (0.5 * scale)
    h_out[0, 5] = h_in[0, 5] + (0.5 * scale) * u + (0.2 * scale) * v
    # t=6: escaping delta with NEGATIVE projection along attractor u (-0.15*u + 0.1*v) must NOT be pushed back!
    h_in[0, 6] = u * (1.0 * scale)
    h_out[0, 6] = h_in[0, 6] - (0.15 * scale) * u + (0.1 * scale) * v

    res = gate(h_out, h_in, return_telemetry=True)
    tel = res["telemetry"]
    out = res["output"].detach()

    assert not bool(tel.outlier_triggered[0, 5])
    assert not bool(tel.loop_triggered[0, 3])
    assert not bool(tel.loop_triggered[0, 4])
    assert bool(tel.loop_triggered[0, 5]) and bool(tel.repair_applied[0, 5])

    repaired_delta = out[0, 5] - h_in[0, 5]
    proj_u = float(torch.dot(repaired_delta, u).item())
    proj_v = float(torch.dot(repaired_delta, v).item())
    assert abs(proj_u - (0.25 * 0.5 * scale)) < 1e-4
    assert abs(proj_v - (0.2 * scale)) < 1e-4

    # On t=6, escaping delta (dot < 0) stays completely untouched (cos does NOT increase toward attractor!)
    assert bool(tel.loop_triggered[0, 6])
    assert torch.allclose(out[0, 6], h_out[0, 6], atol=1e-5)

    # Near-zero repeating vectors (1e-5 magnitude, true RMS << 1e-4) must NEVER false-trigger loop_triggered!
    tiny_vec = torch.zeros(1, 6, d)
    tiny_vec[:, :, 0] = 1e-5
    r_tiny = gate(tiny_vec, tiny_vec, return_telemetry=True)
    assert not bool(r_tiny["telemetry"].loop_triggered.any())


def test_real_orrery_graft_step0_calibrated_noop_contradiction_nan_and_adaptive_loop() -> None:
    model = _make_tiny_orrery(num_layers=4, hidden_size=64, vocab_size=128)
    ids = torch.tensor([[5, 17, 42, 11, 29, 8, 63, 19]], dtype=torch.long)

    # 1. Exact 0.0 step-0 warm-start logit diff on real OrreryForCausalLM (FP32)
    with torch.no_grad():
        base_logits = model(input_ids=ids, use_cache=False).logits.clone()

    cfg = ResidualHealthConfig(
        hidden_size=64,
        gate_rank=16,
        layer_indices=(1, 2, 3),
        norm_spike_ratio=3.0,
        kurtosis_threshold=25.0,
        contradiction_threshold=2.5,
        runtime_repair=False,
        max_refinement_passes=1,
    )
    graft = ResidualHealthGraft(cfg, num_trunk_layers=4, attach_delta_cell=True, delta_cell_heads=4, delta_cell_head_dim=8)
    graft.attach(model)
    with torch.no_grad():
        graft_logits = model(input_ids=ids, use_cache=False).logits.clone()
    assert torch.equal(base_logits, graft_logits)
    assert set(graft.last_telemetry.keys()) == {1, 2, 3}
    assert graft._last_surprise is not None and graft._last_surprise.shape == (1, 8, 4)

    # Verify non-streaming training forward does NOT retain autograd graph on graft._delta_state / _last_surprise
    graft.set_streaming(False)
    out_tr = model(input_ids=ids, use_cache=False)
    assert out_tr.logits.requires_grad
    assert graft._delta_state is not None and not graft._delta_state.matrix.requires_grad
    assert graft._last_surprise is not None and not graft._last_surprise.requires_grad

    # 2. Exact 0.0 step-0 warm-start logit diff when base model is BF16 and graft stays FP32!
    graft.detach()
    model_bf16 = _make_tiny_orrery(num_layers=4, hidden_size=64, vocab_size=128).to(torch.bfloat16)
    with torch.no_grad():
        base_bf16 = model_bf16(input_ids=ids, use_cache=False).logits.clone()
    graft.attach(model_bf16)
    with torch.no_grad():
        graft_bf16 = model_bf16(input_ids=ids, use_cache=False).logits.clone()
    assert torch.equal(base_bf16, graft_bf16)
    graft.detach()

    # 3. Calibrate healthy RMS + surprise baselines: clean inputs under runtime_repair=True MUST be exact 0.0 no-op!
    calibrated = graft.calibrate_baselines(model, [ids])
    assert set(calibrated.keys()) == {1, 2, 3}
    graft.attach(model)
    graft.set_runtime_repair(True)
    graft.reset_streaming_state()
    with torch.no_grad():
        clean_rep_logits = model(input_ids=ids, use_cache=False).logits.clone()
    assert torch.equal(base_logits, clean_rep_logits), (
        f"Expected exact 0.0 diff on clean inputs with calibrated runtime_repair=True, "
        f"got {(base_logits - clean_rep_logits).abs().max().item()}"
    )
    assert graft.refinement_passes_executed == 0
    assert not any(graft.any_fault_triggered().values())
    graft.detach()

    # 4. NaN injected on FIRST sentinel layer (trunk[1]) must NOT poison UpdateAwareDeltaCell or t=4..7!
    def _nan_first(_mod: nn.Module, _inp: tuple, out: tuple):
        h = out[0].clone()
        h[0, 3, 2] = float("nan")
        return (h, *out[1:])

    h_nan = model.model.trunk[1].register_forward_hook(_nan_first)
    try:
        graft.attach(model)
        graft.set_runtime_repair(True)
        graft.reset_streaming_state()
        with torch.no_grad():
            nan_repaired = model(input_ids=ids, use_cache=False).logits.clone()
        assert torch.isfinite(nan_repaired).all(), "NaN at trunk[1] leaked into logits!"
        assert graft._delta_state is not None and torch.isfinite(graft._delta_state.matrix).all()
        assert bool(graft.last_telemetry[1].nonfinite_triggered[0, 3])
        # Pre-fault tokens t=0..2 stay bit-for-bit identical to clean base logits!
        assert torch.equal(nan_repaired[0, :3], base_logits[0, :3])
    finally:
        graft.detach()
        h_nan.remove()

    # 5. Real contradiction spike from UpdateAwareDeltaCell triggers contradiction_triggered & refinement ONLY on token 4!
    orig_dc_fwd = graft.delta_cell.forward

    def _contradiction_dc_fwd(x, state=None, *, return_state=False, return_telemetry=False):
        res = orig_dc_fwd(x, state=state, return_state=return_state, return_telemetry=return_telemetry)
        if isinstance(res, dict) and "surprise_norm" in res:
            res = dict(res)
            sn = res["surprise_norm"].clone()
            sn[0, 4, :] = 50.0  # strong belief contradiction on token 4 only
            res["surprise_norm"] = sn
        return res

    graft.delta_cell.forward = _contradiction_dc_fwd  # type: ignore[method-assign]
    try:
        graft.attach(model)
        graft.set_runtime_repair(True)
        graft.reset_streaming_state()
        with torch.no_grad():
            contra_logits = model(input_ids=ids, use_cache=False).logits.clone()
        flags_c = graft.any_fault_triggered()
        assert flags_c["contradiction"] is True
        assert flags_c["outlier"] is False
        assert flags_c["needs_refinement"] is True
        assert graft.refinement_passes_executed == 3  # 1 pass per sentinel layer (1, 2, 3) on token 4 only
        # Tokens before contradiction (t=0..3) are strictly untouched (exact 0.0 diff)!
        assert torch.equal(contra_logits[0, :4], base_logits[0, :4])
        # Contradicted token t=4 actually received FFN refinement!
        assert (contra_logits[0, 4] - base_logits[0, 4]).abs().max().item() > 1e-5
    finally:
        graft.delta_cell.forward = orig_dc_fwd  # type: ignore[method-assign]
        graft.detach()

    # 6. Inject severe quantization blow-up at layer 2 and verify >=2x error reduction + refinement
    def _fault_injector(_mod: nn.Module, _inp: tuple, out: tuple):
        h = out[0].clone()
        h[0, 5, :] = h[0, 5, :] + 120.0
        return (h, *out[1:])

    inj_handle = model.model.trunk[2].register_forward_hook(_fault_injector)
    try:
        with torch.no_grad():
            corrupted_logits = model(input_ids=ids, use_cache=False).logits.clone()
        graft.attach(model)
        graft.set_runtime_repair(True)
        graft.reset_streaming_state()
        with torch.no_grad():
            repaired_logits = model(input_ids=ids, use_cache=False).logits.clone()

        flags = graft.any_fault_triggered()
        assert flags["outlier"] is True and flags["needs_refinement"] is True
        assert graft.refinement_passes_executed >= 1
        assert torch.isfinite(repaired_logits).all()
        assert torch.equal(repaired_logits[0, :5], base_logits[0, :5])
        err_corrupt = float((corrupted_logits[0, 5] - base_logits[0, 5]).abs().max().item())
        err_repaired = float((repaired_logits[0, 5] - base_logits[0, 5]).abs().max().item())
        assert err_repaired < err_corrupt * 0.5
    finally:
        graft.detach()
        inj_handle.remove()

    # 6b. Strict causality & use_cache=True streaming parity during FFN refinement when refine_rms > base_cap!
    with torch.no_grad():
        graft.refinement_proj.weight.normal_(std=2.0)

    def _causal_fault_probe(_mod: nn.Module, _inp: tuple, out: tuple):
        h = out[0].clone()
        # Trigger outlier at t=2; optionally perturb future healthy token t=6 (2.2x < 3.0x)
        if h.shape[1] > 2 and getattr(_causal_fault_probe, "inject_t2", False):
            h[0, 2, :] = h[0, 2, :] + 10.0
        if h.shape[1] > 6 and getattr(_causal_fault_probe, "shift_t6", False):
            h[0, 6, :] = h[0, 6, :] * 2.2
        return (h, *out[1:])

    _causal_fault_probe.inject_t2 = True  # type: ignore[attr-defined]
    _causal_fault_probe.shift_t6 = False  # type: ignore[attr-defined]
    h_cp = model.model.trunk[2].register_forward_hook(_causal_fault_probe)
    try:
        graft.attach(model)
        graft.set_runtime_repair(True)
        graft.set_streaming(False)
        graft.reset_streaming_state()
        with torch.no_grad():
            full_base = model(input_ids=ids, use_cache=False).logits.clone()

        # Future healthy shift at t=6 MUST produce EXACT 0.0 change at earlier refined token t=2!
        _causal_fault_probe.shift_t6 = True  # type: ignore[attr-defined]
        graft.reset_streaming_state()
        with torch.no_grad():
            full_shifted = model(input_ids=ids, use_cache=False).logits.clone()
        assert torch.equal(full_base[0, :6], full_shifted[0, :6]), (
            f"Causality leak into t<6 during FFN refinement: {(full_base[0, :6] - full_shifted[0, :6]).abs().max().item()}"
        )

        # Streaming use_cache=True prefill(:3) + incremental decode must match full_base to < 1e-5!
        _causal_fault_probe.shift_t6 = False  # type: ignore[attr-defined]
        graft.set_streaming(True)
        graft.reset_streaming_state()
        with torch.no_grad():
            pre_out = model(input_ids=ids[:, :3], use_cache=True)
            past = pre_out.past_key_values
            assert torch.allclose(pre_out.logits[0, :3], full_base[0, :3], atol=1e-5)
            _causal_fault_probe.inject_t2 = False  # type: ignore[attr-defined]
            for pos in range(3, ids.shape[1]):
                step_out = model(input_ids=ids[:, pos : pos + 1], past_key_values=past, use_cache=True)
                past = step_out.past_key_values
                assert torch.allclose(step_out.logits[0, 0], full_base[0, pos], atol=1e-5)
    finally:
        graft.set_streaming(False)
        graft.detach()
        h_cp.remove()
        graft.refinement_proj.reset_parameters()

    # 7. Clean detachment leaves model bit-for-bit identical to base
    assert len(graft._handles) == 0
    with torch.no_grad():
        after_detach = model(input_ids=ids, use_cache=False).logits.clone()
    assert torch.equal(base_logits, after_detach)

    # 8. Compatibility with use_adaptive_loop=True (sparse packed middle passes T_act != T)
    model_al = _make_tiny_orrery(num_layers=4, hidden_size=64, vocab_size=128, use_adaptive_loop=True)
    graft_al = ResidualHealthGraft(cfg, num_trunk_layers=4, attach_delta_cell=True, delta_cell_heads=4, delta_cell_head_dim=8)
    graft_al.attach(model_al)
    try:
        with torch.no_grad():
            out_al = model_al(input_ids=ids, use_cache=False)
        assert torch.isfinite(out_al.logits).all()
    finally:
        graft_al.detach()


def test_generate_with_health_repair_breaks_helloworlds_periodic_loop() -> None:
    # -inf masked vocab entropy must equal ln(2), NOT 0.0!
    ent_masked = logit_entropy_nats(torch.tensor([0.0, 0.0, float("-inf")]))
    assert abs(ent_masked - math.log(2.0)) < 1e-5

    assert detect_periodic_token_loop([1, 2, 10, 11, 12, 10, 11, 12, 10, 11, 12]) == (3, [10, 11, 12])
    assert detect_periodic_token_loop([1, 2, 10, 11, 12, 10, 11, 12]) is None

    class _StuckLoopLM(nn.Module):
        def __init__(self, vocab_size: int = 32) -> None:
            super().__init__()
            self.vocab_size = vocab_size

        def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
            bsz, t = input_ids.shape
            logits = torch.full((bsz, t, self.vocab_size), -2.0)
            last = int(input_ids[0, -1].item())
            if last == 10:
                logits[0, -1, 11] = 10.0
                logits[0, -1, 20] = 6.5
            elif last == 11:
                logits[0, -1, 12] = 10.0
                logits[0, -1, 20] = 6.5
            elif last == 20:
                logits[0, -1, 21] = 10.0
            elif last == 21:
                logits[0, -1, 2] = 10.0
            else:
                logits[0, -1, 10] = 10.0
                logits[0, -1, 20] = 6.5
            return SimpleNamespace(logits=logits)

    loop_lm = _StuckLoopLM()
    prompt = torch.tensor([[1, 7, 7, 7, 7, 3]], dtype=torch.long)

    # Fail-closed argument validation
    with pytest.raises(ValueError, match="max_backtracks"):
        generate_with_health_repair(loop_lm, prompt, max_new_tokens=5, max_backtracks=-1)
    with pytest.raises(ValueError, match="input_ids"):
        generate_with_health_repair(loop_lm, torch.zeros(1, 0, dtype=torch.long), max_new_tokens=5)

    stuck = generate_with_health_repair(loop_lm, prompt, max_new_tokens=15, eos_token_id=2, max_backtracks=0)
    assert stuck.generated_ids == [10, 11, 12] * 5
    assert stuck.backtrack_events == []

    repaired = generate_with_health_repair(
        loop_lm,
        prompt,
        max_new_tokens=20,
        eos_token_id=2,
        min_loop_repeats=3,
        backtrack_tokens=6,
        backtrack_penalty=6.0,
        recovery_steps=6,
        max_backtracks=3,
    )
    assert len(repaired.backtrack_events) == 1
    assert repaired.backtrack_events[0]["reason"] == "token_loop"
    assert repaired.backtrack_events[0]["penalized_tokens"] == [10, 11, 12]
    assert repaired.generated_ids[-3:] == [20, 21, 2]
    assert detect_periodic_token_loop(repaired.generated_ids) is None

    # End-to-end on real OrreryForCausalLM + verify graft._streaming is restored in finally
    real_model = _make_tiny_orrery(num_layers=4, hidden_size=64, vocab_size=128)
    cfg = ResidualHealthConfig(hidden_size=64, gate_rank=16, layer_indices=(1, 2, 3), runtime_repair=True)
    graft = ResidualHealthGraft(cfg, num_trunk_layers=4, attach_delta_cell=True, delta_cell_heads=4, delta_cell_head_dim=8)
    graft.attach(real_model)
    graft.set_streaming(True)
    try:
        res_real = generate_with_health_repair(
            real_model,
            torch.tensor([[4, 12, 19, 7]], dtype=torch.long),
            graft=graft,
            max_new_tokens=8,
            eos_token_id=2,
            max_backtracks=2,
        )
        assert 1 <= len(res_real.generated_ids) <= 8
        assert graft._streaming is True
    finally:
        graft.detach()
