"""CPU-only tests for the DiLoCo coordinator delta-norm gate.

The reference is Main's own per-step delta norm (previous round, or Main's current delta on the first round after a
coordinator start); there is no warmup and no EMA. Non-finite remote norms always reject.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch

from orrery import sparseloco as sl, train_lm
from orrery.tests.test_asymmetric_diloco import _TinyTiedModel

STEPS = 20  # Main and remote use equal step counts, so the per-step ratio rho equals d1 / d0 for constant-fill deltas.
MAIN_TOK, R_TOK = 2000, 2000
PROJ, NORM = "proj.weight", "norm"  # 4096-element (eligible) and 64-element (below the per-tensor minimum) tensors


def _model(seed: int = 1) -> _TinyTiedModel:
    # vocab=8192 makes the embedding dominate the global norm, so scaling the 4096-element proj leaves rho moderate.
    return _TinyTiedModel(d=64, vocab=8192, seed=seed)


def _coord(model: torch.nn.Module, **kw: Any) -> sl.AsymmetricDiLoCoCoordinator:
    base: dict[str, Any] = dict(outer_lr=1.0, outer_momentum=0.5, momentum_dtype="fp32", pull_codec="fp32_exact")
    base.update(kw)
    return sl.AsymmetricDiLoCoCoordinator(model, **base)


def _displace(model: torch.nn.Module, coord: sl.AsymmetricDiLoCoCoordinator, d0: float) -> None:
    with torch.no_grad():
        for k, p in sl.canonical_state_dict(model).items():
            if k in coord.weights and p.is_floating_point():
                p.copy_(coord.weights[k] - d0)


def _n_elems(coord: sl.AsymmetricDiLoCoCoordinator) -> int:
    return sum(v.numel() for v in coord.weights.values() if v.is_floating_point())


def _fp32_push(coord, d1: float, tensor_scales: dict[str, float] | None = None):
    t = {k: torch.full_like(v, d1 * (tensor_scales or {}).get(k, 1.0)) for k, v in coord.weights.items()}
    return (t, {"codec": "fp32_exact", "wire_bytes": 1})


def _int4_push(coord, d1: float):
    return sl.pack_int4_delta({k: torch.full_like(v, d1) for k, v in coord.weights.items()})


def _round(coord, model, d0, push=None, r_steps=STEPS, main_steps=STEPS):
    _displace(model, coord, d0)
    if callable(push):  # built after the displacement, from the actual Main delta
        push = push(coord, model)
    if push is None:
        rec = coord.step_round(model, main_tokens=MAIN_TOK, main_steps=main_steps)
    else:
        rec = coord.step_round(
            model, main_tokens=MAIN_TOK, main_steps=main_steps, remote_push=push,
            remote_tokens=R_TOK, remote_steps=r_steps, remote_worker_id="n1",
        )
    # Requirement 8: Main's delta norm is reported (finite) on every round.
    assert math.isfinite(rec["main_delta_norm"]) and math.isfinite(rec["main_delta_norm_per_step"])
    assert rec["main_delta_norm_per_step"] == pytest.approx(rec["main_delta_norm"] / main_steps)
    return rec


def _assert_same_state(ca, cb, *, check_counters: bool = True) -> None:
    for k in ca.weights:
        assert torch.equal(ca.weights[k], cb.weights[k]), k
        assert torch.equal(ca.momentum[k], cb.momentum[k]), k
    assert set(ca.outer_ef) == set(cb.outer_ef)
    for k in ca.outer_ef:
        assert torch.equal(ca.outer_ef[k], cb.outer_ef[k]), k
    if check_counters:
        assert ca.r_ema == cb.r_ema
        assert ca.global_tokens_seen == cb.global_tokens_seen
        assert ca.remote_sync_rounds == cb.remote_sync_rounds
        assert ca.total_inner_steps == cb.total_inner_steps


def _public(rec: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in rec.items() if not k.startswith("_")}


def test_normal_push_accepted_rho_one_and_ref_source():
    model = _model()
    coord = _coord(model)
    r1 = _round(coord, model, 0.02, _fp32_push(coord, 0.02))
    assert r1["remote_participated"] is True and "remote_skipped_reason" not in r1
    assert r1["remote_delta_ref_source"] == "current_main"
    assert r1["remote_delta_norm_ratio"] == pytest.approx(1.0, rel=5e-3)
    assert r1["remote_delta_norm_per_step"] == pytest.approx(r1["main_delta_norm_per_step"], rel=5e-3)
    assert r1["remote_delta_worst_tensor_rel_ratio"] == pytest.approx(1.0, rel=5e-3)
    assert "remote_delta_nonfinite_tensor" not in r1
    assert r1["remote_delta_norm_s"] >= 0.0
    assert r1["main_delta_norm"] == pytest.approx(0.02 * math.sqrt(_n_elems(coord)), rel=5e-3)
    r2 = _round(coord, model, 0.02, _fp32_push(coord, 0.02))
    assert r2["remote_participated"] is True
    assert r2["remote_delta_ref_source"] == "previous_round"
    assert r2["remote_delta_norm_ratio"] == pytest.approx(1.0, rel=5e-3)
    assert coord.remote_sync_rounds == 2
    json.dumps(_public(r2), allow_nan=False)


@pytest.mark.parametrize("pull_codec", ["fp32_exact", "int4_g64"])
@pytest.mark.parametrize(("scale", "expected_rho"), [(10.0, 10.0), (0.1, 0.1)])
def test_outlier_rejected_equals_solo_and_main_reference_still_updates(pull_codec, scale, expected_rho):
    m_a, m_b = _model(2), _model(2)
    ca, cb = _coord(m_a, pull_codec=pull_codec), _coord(m_b, pull_codec=pull_codec)
    _round(ca, m_a, 0.02, _fp32_push(ca, 0.02))
    _round(cb, m_b, 0.02, _fp32_push(cb, 0.02))
    assert ca._main_ps_last == cb._main_ps_last
    # Round 2 changes Main's delta (0.03) so the reference update is observable.
    rec = _round(ca, m_a, 0.03, _fp32_push(ca, 0.02 * scale))
    solo = _round(cb, m_b, 0.03)
    assert rec["remote_participated"] is False
    assert rec["remote_skipped_reason"] == "delta_norm_outlier"
    assert rec["remote_skipped_steps"] == STEPS and rec["remote_skipped_tokens"] == R_TOK
    assert "remote_min_steps_required" not in rec
    assert rec["remote_delta_ref_source"] == "previous_round"
    # rho is relative to the PREVIOUS round's Main norm (0.02), not this round's 0.03.
    assert rec["remote_delta_norm_ratio"] == pytest.approx(expected_rho, rel=5e-3)
    assert rec["weight_main"] == solo["weight_main"] == 1.0 and rec["weight_remote"] == 0.0
    _assert_same_state(ca, cb)
    assert ca.remote_sync_rounds == 1
    assert ca._main_ps_last == cb._main_ps_last == pytest.approx(0.03 * math.sqrt(_n_elems(ca)) / STEPS, rel=5e-3)
    assert ca._main_ps_last > 0.02 * math.sqrt(_n_elems(ca)) / STEPS


def test_no_self_lock_a_main_ramp_while_worker_absent_then_normal_push_accepted():
    model = _model(3)
    coord = _coord(model, delta_norm_gate=2.0)  # tight gate: a frozen/stale reference (0.01) would reject 0.05 (rho 5)
    for d0 in (0.01, 0.02, 0.03, 0.04, 0.05):
        rec = _round(coord, model, d0)
        assert "remote_delta_norm" not in rec
    rec = _round(coord, model, 0.05, _fp32_push(coord, 0.05))
    assert rec["remote_participated"] is True
    assert rec["remote_delta_ref_source"] == "previous_round"
    assert rec["remote_delta_norm_ratio"] == pytest.approx(1.0, rel=5e-3)


def test_no_self_lock_b_garbled_first_push_rejected_then_healthy_accepted():
    model = _model(4)
    coord = _coord(model)
    bad = _round(coord, model, 0.02, _fp32_push(coord, 1.0))  # 50x Main's delta
    assert bad["remote_participated"] is False
    assert bad["remote_skipped_reason"] == "delta_norm_outlier"
    assert bad["remote_delta_ref_source"] == "current_main"
    assert bad["remote_delta_norm_ratio"] == pytest.approx(50.0, rel=5e-3)
    assert coord.remote_sync_rounds == 0
    for _ in range(3):
        ok = _round(coord, model, 0.02, _fp32_push(coord, 0.02))
        assert ok["remote_participated"] is True
        assert ok["remote_delta_ref_source"] == "previous_round"
    assert coord.remote_sync_rounds == 3


def test_no_self_lock_c_decaying_main_with_tracking_remote_never_rejected():
    model = _model(5)
    coord = _coord(model, delta_norm_gate=2.0)
    d0 = 0.05
    prev = d0
    for i in range(20):
        # The remote ran against the previous (slightly larger) round's scale: lag of one decay step (rho ~ 1.11).
        rec = _round(coord, model, d0, _fp32_push(coord, prev))
        assert rec["remote_participated"] is True, f"round {i} rejected: {rec.get('remote_skipped_reason')}"
        prev = d0
        d0 *= 0.9
    assert coord.remote_sync_rounds == 20


def test_per_tensor_outlier_rejected_with_gate_and_only_logged_without():
    m_a, m_b = _model(6), _model(6)
    ca = _coord(m_a, delta_norm_tensor_gate=8.0)
    cb = _coord(m_b, delta_norm_tensor_gate=0.0)
    _round(ca, m_a, 0.02, _fp32_push(ca, 0.02))
    _round(cb, m_b, 0.02, _fp32_push(cb, 0.02))
    rej = _round(ca, m_a, 0.02, _fp32_push(ca, 0.02, {PROJ: 20.0}))
    acc = _round(cb, m_b, 0.02, _fp32_push(cb, 0.02, {PROJ: 20.0}))
    rho = rej["remote_delta_norm_ratio"]
    assert 1.0 < rho < 8.0  # precondition: the global gate cannot be what fires
    assert rho == pytest.approx(math.sqrt((_n_elems(ca) - 4096 + 400 * 4096) / _n_elems(ca)), rel=5e-3)
    assert rej["remote_participated"] is False
    assert rej["remote_skipped_reason"] == "delta_norm_tensor_outlier"
    assert rej["remote_delta_worst_tensor"] == PROJ
    # The per-tensor ratio is relative to the global rho (20x / rho ~ 10), which is > the tensor gate of 8.
    assert rej["remote_delta_worst_tensor_rel_ratio"] == pytest.approx(20.0 / rho, rel=5e-3)
    assert rej["remote_delta_worst_tensor_rel_ratio"] > 8.0
    assert acc["remote_participated"] is True and "remote_skipped_reason" not in acc
    assert acc["remote_delta_worst_tensor"] == PROJ
    assert acc["remote_delta_worst_tensor_rel_ratio"] == pytest.approx(20.0 / rho, rel=5e-3)


def test_tensors_below_min_numel_are_never_flagged():
    model = _model(7)
    coord = _coord(model, delta_norm_tensor_gate=2.0)
    _round(coord, model, 0.02, _fp32_push(coord, 0.02))
    assert coord.weights[NORM].numel() < sl._DELTA_NORM_TENSOR_MIN_NUMEL == 4096
    rec = _round(coord, model, 0.02, _fp32_push(coord, 0.02, {NORM: 50.0, "value_lam": 500.0}))
    assert rec["remote_delta_norm_ratio"] < 8.0
    assert rec["remote_participated"] is True
    assert rec["remote_delta_worst_tensor"] not in (NORM, "value_lam")


def test_nonfinite_int4_decode_rejected_even_with_gates_off_and_no_state_mutated():
    m_a, m_b = _model(8), _model(8)
    kw = dict(pull_codec="int4_g64", delta_norm_gate=0, delta_norm_tensor_gate=0)
    ca, cb = _coord(m_a, **kw), _coord(m_b, **kw)
    _round(ca, m_a, 0.02, _int4_push(ca, 0.02))
    _round(cb, m_b, 0.02, _int4_push(cb, 0.02))
    tensors, meta = _int4_push(ca, 0.02)
    # Finite bf16 scales (pass bundle validation) whose product with a +-7 nibble overflows fp32 to inf.
    tensors["int4_scales"] = torch.full_like(tensors["int4_scales"], 3.0e38)
    assert torch.isfinite(tensors["int4_scales"]).all()
    rec = _round(ca, m_a, 0.02, (tensors, meta))
    solo = _round(cb, m_b, 0.02)
    assert rec["remote_participated"] is False
    assert rec["remote_skipped_reason"] == "delta_nonfinite"
    assert rec["remote_delta_nonfinite_tensor"] in ca.weights
    assert "remote_min_steps_required" not in rec
    assert rec["remote_delta_norm_ratio"] is None and rec["remote_delta_worst_tensor_rel_ratio"] is None
    _assert_same_state(ca, cb)
    assert rec["weight_main"] == solo["weight_main"] == 1.0
    json.dumps(_public(rec), allow_nan=False)
    # The coordinator recovers: the next healthy push is accepted.
    ok = _round(ca, m_a, 0.02, _int4_push(ca, 0.02))
    assert ok["remote_participated"] is True
    json.dumps(_public(ok), allow_nan=False)


def test_nonfinite_push_does_not_report_a_fabricated_zero_norm():
    # A non-finite decode aborts the pre-pass before a norm exists; the record must say "unknown" (None), not 0.0.
    model = _model(8)
    coord = _coord(model, delta_norm_gate=0, delta_norm_tensor_gate=0)
    tensors, meta = _int4_push(coord, 0.02)
    tensors["int4_scales"] = torch.full_like(tensors["int4_scales"], 3.0e38)
    rec = _round(coord, model, 0.02, (tensors, meta))
    assert rec["remote_skipped_reason"] == "delta_nonfinite"
    assert rec["remote_delta_norm"] is None
    assert rec["remote_delta_norm_per_step"] is None


def test_too_few_steps_takes_precedence_and_skips_the_prepass():
    model = _model(9)
    coord = _coord(model)
    rec = _round(coord, model, 0.02, _fp32_push(coord, 1.0), r_steps=2)  # also a 50x outlier, but too few steps first
    assert rec["remote_skipped_reason"] == "too_few_steps"
    assert rec["remote_min_steps_required"] == 5  # max(4, ceil(0.25 * 20))
    assert rec["remote_skipped_steps"] == 2
    assert not [k for k in rec if k.startswith("remote_delta_")]
    assert coord._main_ps_last is not None  # Main's reference is still recorded on a skipped round
    rej = _round(coord, model, 0.02, _fp32_push(coord, 1.0))
    assert rej["remote_skipped_reason"] == "delta_norm_outlier"
    assert "remote_min_steps_required" not in rej
    assert "remote_delta_norm_ratio" in rej


def test_live_int4_codec_accept_then_reject_equals_too_few_steps_skip_bitwise():
    # Live configuration: dense int4 push codec, int4_g64 pull codec.
    m_a, m_b = _model(10), _model(10)
    ca, cb = _coord(m_a, pull_codec="int4_g64"), _coord(m_b, pull_codec="int4_g64")
    acc_a = _round(ca, m_a, 0.02, _int4_push(ca, 0.02))
    acc_b = _round(cb, m_b, 0.02, _int4_push(cb, 0.02))
    assert acc_a["remote_participated"] is True and acc_b["remote_participated"] is True
    assert acc_a["remote_delta_norm_ratio"] == pytest.approx(1.0, abs=0.05)
    assert ca.remote_sync_rounds == 1 and ca.r_ema > 0.0
    rej = _round(ca, m_a, 0.03, _int4_push(ca, 0.2))  # 10x / 0.02 reference
    few = _round(cb, m_b, 0.03, _int4_push(cb, 0.2), r_steps=2)
    assert rej["remote_skipped_reason"] == "delta_norm_outlier"
    assert few["remote_skipped_reason"] == "too_few_steps"
    assert rej["remote_delta_norm_ratio"] == pytest.approx(10.0, rel=0.05)
    assert rej["remote_participated"] is few["remote_participated"] is False
    _assert_same_state(ca, cb)
    assert ca.remote_sync_rounds == cb.remote_sync_rounds == 1
    assert "_pull_bundle" in rej and "_pull_bundle" in few  # a live peer still gets its pull


def _scaled_main_delta_push(factor: float):
    """Remote push equal to `factor` x Main's actual (current) delta, built after the displacement (power-of-two
    factors scale fp32 values and norms exactly)."""

    def build(coord, model):
        sd = sl.canonical_state_dict(model)
        t = {k: (v - sd[k].detach().float().cpu()) * factor for k, v in coord.weights.items()}
        return (t, {"codec": "fp32_exact", "wire_bytes": 1})

    return build


M_STEPS, R8 = 25, 8  # live-run-like mismatch; required = max(4, ceil(0.25 * 25)) = 7 <= 8, so too_few_steps does not fire


@pytest.mark.parametrize("codec", ["fp32_exact", "int4_g64"])
def test_mismatched_steps_rho_uses_remote_steps_and_previous_main_steps(codec):
    model = _model(12)
    coord = _coord(model, pull_codec=codec)
    mk = (lambda c, m: _fp32_push(c, 0.02)) if codec == "fp32_exact" else (lambda c, m: _int4_push(c, 0.02))
    tol = 5e-3 if codec == "fp32_exact" else 0.03
    r1 = _round(coord, model, 0.02, mk, r_steps=R8, main_steps=M_STEPS)
    assert r1["remote_participated"] is True and r1["remote_delta_ref_source"] == "current_main"
    assert r1["remote_delta_norm_per_step"] == pytest.approx(r1["remote_delta_norm"] / R8)
    assert r1["remote_delta_norm_ratio"] == pytest.approx(
        (r1["remote_delta_norm"] / R8) / (r1["main_delta_norm"] / M_STEPS), rel=1e-6
    )
    assert r1["remote_delta_norm_ratio"] == pytest.approx(M_STEPS / R8, rel=tol)  # equal totals, 25 vs 8 steps
    r2 = _round(coord, model, 0.04, mk, r_steps=R8, main_steps=M_STEPS)  # Main changes; ref is round 1's per-step norm
    assert r2["remote_delta_ref_source"] == "previous_round"
    assert r2["remote_delta_norm_ratio"] == pytest.approx(
        (r2["remote_delta_norm"] / R8) / (r1["main_delta_norm"] / M_STEPS), rel=1e-6
    )
    assert r2["remote_delta_norm_ratio"] == pytest.approx(M_STEPS / R8, rel=tol)
    assert r2["remote_participated"] is True


@pytest.mark.parametrize(
    ("factor", "r_steps", "accepted"),
    [
        (3.0, 8, False),   # 3 * 25/8 = 9.4 > 8
        (3.0, 25, True),   # same total delta, rho = 3
        (0.1, 8, True),    # 0.1 * 25/8 = 0.31 >= 1/8
        (0.1, 25, False),  # same total delta, rho = 0.1 < 1/8
    ],
)
def test_accept_reject_decision_flips_with_remote_steps(factor, r_steps, accepted):
    model = _model(13)
    coord = _coord(model)
    rec = _round(coord, model, 0.02, _scaled_main_delta_push(factor), r_steps=r_steps, main_steps=M_STEPS)
    assert rec["remote_delta_norm_ratio"] == pytest.approx(factor * M_STEPS / r_steps, rel=5e-3)
    assert rec["remote_participated"] is accepted
    if not accepted:
        assert rec["remote_skipped_reason"] == "delta_norm_outlier"


def test_reject_streak_counts_consecutive_gate_rejections_and_resets():
    model = _model(14)
    coord = _coord(model)
    streaks = [
        _round(coord, model, 0.02, _fp32_push(coord, 1.0))["remote_delta_gate_reject_streak"] for _ in range(3)
    ]
    assert streaks == [1, 2, 3]
    ok = _round(coord, model, 0.02, _fp32_push(coord, 0.02))
    assert ok["remote_participated"] is True and ok["remote_delta_gate_reject_streak"] == 0
    again = _round(coord, model, 0.02, _fp32_push(coord, 1.0))
    assert again["remote_delta_gate_reject_streak"] == 1
    # too_few_steps never reaches the pre-pass: no streak key, no remote_delta_* keys.
    few = _round(coord, model, 0.02, _fp32_push(coord, 1.0), r_steps=2)
    assert few["remote_skipped_reason"] == "too_few_steps"
    assert "remote_delta_gate_reject_streak" not in few
    # A solo round (no push) has none either.
    assert "remote_delta_gate_reject_streak" not in _round(coord, model, 0.02)


@pytest.mark.parametrize(("factor", "accepted"), [(2.0, True), (2.01, False), (0.5, True), (0.49, False)])
def test_gate_boundary_is_strict(factor, accepted):
    model = _model(15)
    coord = _coord(model, delta_norm_gate=2.0)
    rec = _round(coord, model, 0.0625, _scaled_main_delta_push(factor))  # equal steps: rho == factor
    if factor in (2.0, 0.5):
        assert rec["remote_delta_norm_ratio"] == factor  # exactly on the gate (power-of-two scaling is exact)
    assert rec["remote_participated"] is accepted
    if not accepted:
        assert rec["remote_skipped_reason"] == "delta_norm_outlier"


def test_main_delta_norm_values_on_solo_and_remote_rounds():
    model = _model(11)
    coord = _coord(model)
    n = _n_elems(coord)
    solo = _round(coord, model, 0.02)
    with_remote = _round(coord, model, 0.04, _fp32_push(coord, 0.04))
    assert solo["main_delta_norm"] == pytest.approx(0.02 * math.sqrt(n), rel=5e-3)
    assert solo["main_delta_norm_per_step"] == pytest.approx(0.02 * math.sqrt(n) / STEPS, rel=5e-3)
    assert with_remote["main_delta_norm"] == pytest.approx(0.04 * math.sqrt(n), rel=5e-3)
    assert "remote_delta_norm" not in solo
    # Solo round recorded the reference, so the next remote round uses previous_round (0.02), giving rho 2.
    assert with_remote["remote_delta_ref_source"] == "previous_round"
    assert with_remote["remote_delta_norm_ratio"] == pytest.approx(2.0, rel=5e-3)


@pytest.mark.parametrize(
    "kw",
    [
        {"delta_norm_gate": 0.5},
        {"delta_norm_gate": float("nan")},
        {"delta_norm_gate": float("inf")},
        {"delta_norm_tensor_gate": -1},
        {"delta_norm_tensor_gate": float("nan")},
    ],
)
def test_constructor_rejects_bad_values(kw):
    with pytest.raises(ValueError):
        _coord(_TinyTiedModel(seed=8), **kw)


@pytest.mark.parametrize("kw", [{"delta_norm_gate": 0}, {"delta_norm_gate": 1.0}, {"delta_norm_tensor_gate": 1.0}])
def test_constructor_accepts_boundary_values(kw):
    coord = _coord(_TinyTiedModel(seed=8), **kw)
    for k, v in kw.items():
        assert getattr(coord, k) == v


def _validate(tmp_path: Path, *extra: str) -> None:
    args = train_lm.build_arg_parser().parse_args(
        ["--diloco-role", "coordinator", "--data-dir", str(tmp_path), "--worker-rank", "0", *extra]
    )
    train_lm._validate_run_args(args)


def test_cli_defaults_and_parse():
    parser = train_lm.build_arg_parser()
    a = parser.parse_args([])
    assert (a.diloco_delta_norm_gate, a.diloco_delta_norm_tensor_gate) == (8.0, 0.0)
    b = parser.parse_args(["--diloco-delta-norm-gate", "2.5", "--diloco-delta-norm-tensor-gate", "3"])
    assert (b.diloco_delta_norm_gate, b.diloco_delta_norm_tensor_gate) == (2.5, 3.0)


def test_cli_defaults_pass_validation(tmp_path):
    _validate(tmp_path)


@pytest.mark.parametrize(
    ("flag", "value"),
    [
        ("--diloco-delta-norm-gate", "0.5"),
        ("--diloco-delta-norm-gate", "nan"),
        ("--diloco-delta-norm-gate", "inf"),
        ("--diloco-delta-norm-tensor-gate", "-1"),
        ("--diloco-delta-norm-tensor-gate", "0.99"),
    ],
)
def test_cli_rejects_bad_values(tmp_path, flag, value):
    with pytest.raises(ValueError, match=flag):
        _validate(tmp_path, f"{flag}={value}")


@pytest.mark.parametrize(
    ("flag", "value"),
    [("--diloco-delta-norm-gate", "0"), ("--diloco-delta-norm-gate", "1"), ("--diloco-delta-norm-tensor-gate", "0")],
)
def test_cli_accepts_boundary_values(tmp_path, flag, value):
    _validate(tmp_path, f"{flag}={value}")


def _resumed_remote_round_source(state: dict[str, Any]) -> str:
    model = _model()
    coord = _coord(model)
    coord.load_state_dict(state, model)
    return _round(coord, model, 0.02, _fp32_push(coord, 0.02))["remote_delta_ref_source"]


def test_gate_reference_survives_state_dict_and_old_format_falls_back():
    model = _model()
    coord = _coord(model)
    _round(coord, model, 0.02, _fp32_push(coord, 0.02))
    _round(coord, model, 0.02, _fp32_push(coord, 0.02))
    assert coord._main_ps_last is not None and coord._main_ps_tensor_last
    state = coord.state_dict(include_round_anchor=True)
    with coord.checkpoint_state(include_round_anchor=True) as borrowed:
        assert borrowed["main_ps_last"] == state["main_ps_last"]
        assert borrowed["main_ps_tensor_last"] == state["main_ps_tensor_last"]
        assert borrowed["delta_gate_reject_streak"] == state["delta_gate_reject_streak"]
    assert isinstance(state["main_ps_last"], float)
    assert all(isinstance(v, float) for v in state["main_ps_tensor_last"].values())

    restored = _coord(_model())
    restored.load_state_dict(state)
    assert restored._main_ps_last == coord._main_ps_last
    assert restored._main_ps_tensor_last == coord._main_ps_tensor_last
    assert restored._delta_gate_reject_streak == coord._delta_gate_reject_streak
    assert _resumed_remote_round_source(state) == "previous_round"

    old = {k: v for k, v in state.items()
           if k not in ("main_ps_last", "main_ps_tensor_last", "delta_gate_reject_streak")}
    legacy = _coord(_model())
    legacy.load_state_dict(old)
    assert legacy._main_ps_last is None and legacy._main_ps_tensor_last == {}
    assert legacy._delta_gate_reject_streak == 0
    assert _resumed_remote_round_source(old) == "current_main"


def test_reset_global_position_clears_gate_reference():
    model = _model()
    coord = _coord(model)
    _round(coord, model, 0.02, _fp32_push(coord, 0.02))
    assert coord._main_ps_last is not None
    coord.reset_global_position(0)
    assert coord._main_ps_last is None and coord._main_ps_tensor_last == {}
    assert coord._delta_gate_reject_streak == 0
    assert _round(coord, model, 0.02, _fp32_push(coord, 0.02))["remote_delta_ref_source"] == "current_main"


def test_load_state_dict_sanitizes_invalid_gate_reference():
    model = _model()
    coord = _coord(model)
    _round(coord, model, 0.02, _fp32_push(coord, 0.02))
    state = coord.state_dict(include_round_anchor=True)
    good = next(iter(state["main_ps_tensor_last"]))
    for bad in (float("nan"), float("inf"), -1.0):
        s = {**state, "main_ps_last": bad, "delta_gate_reject_streak": -3,
             "main_ps_tensor_last": {good: 0.5, "nan": float("nan"), "inf": float("inf"), "zero": 0.0, "neg": -2.0}}
        fresh = _coord(_model())
        fresh.load_state_dict(s)
        assert fresh._main_ps_last is None
        assert fresh._main_ps_tensor_last == {good: 0.5, "zero": 0.0}
        assert fresh._delta_gate_reject_streak == 0
    # 0.0 is a legitimate live value (Main did not move): it must round-trip unchanged so resume stays exact.
    fresh = _coord(_model())
    fresh.load_state_dict({**state, "main_ps_last": 0.0})
    assert fresh._main_ps_last == 0.0


def test_int4_bundle_norms_matches_unpack_and_masks_tail():
    from orrery.sparseloco import _int4_bundle_norms, iter_unpack_int4_delta, pack_int4_delta

    gen = torch.Generator().manual_seed(7)
    template = {
        "exact": torch.zeros(16, 64, dtype=torch.float32),
        "tail": torch.zeros(7, 19, dtype=torch.float32),  # 133 elems -> non-multiple of 64
        "small": torch.zeros(32, dtype=torch.float32),
    }
    delta = {k: torch.randn(v.shape, generator=gen, dtype=torch.float32) * 0.1 for k, v in template.items()}
    tensors, meta = pack_int4_delta(delta, group_size=64, small_threshold=64)

    # Compare fused norms against full unpack + vector_norm.
    got, bad = _int4_bundle_norms(tensors, meta, template)
    assert bad is None
    for k, nv in iter_unpack_int4_delta(tensors, meta, template):
        ref = float(torch.linalg.vector_norm(nv).item())
        assert got[k][1] == nv.numel()
        assert got[k][0] == pytest.approx(ref, rel=1e-5, abs=1e-7)

    # Inject non-zero tail padding nibbles beyond numel=133 (last group has 133..191).
    tail_entry = next(e for e in meta["layout"] if e["name"] == "tail")
    p_end = tail_entry["p_off"] + tail_entry["p_len"]
    corrupted = {**tensors, "int4_packed": tensors["int4_packed"].clone()}
    corrupted["int4_packed"][p_end - 1] = 0xEE  # max valid biased nibble 14 in both halves
    got_tail, bad_tail = _int4_bundle_norms(corrupted, meta, template)
    assert bad_tail is None
    assert got_tail["tail"][0] == pytest.approx(got["tail"][0], rel=1e-6, abs=1e-8)


def test_int4_bundle_norms_fails_closed_on_bad_values():
    from orrery.sparseloco import _int4_bundle_norms, pack_int4_delta

    template = {"w": torch.zeros(8, 64), "s": torch.zeros(8)}
    delta = {"w": torch.randn(8, 64) * 0.1, "s": torch.randn(8) * 0.1}
    tensors, meta = pack_int4_delta(delta, group_size=64, small_threshold=16)

    for bad_val in (float("nan"), float("inf")):
        bad_scales = tensors["int4_scales"].clone()
        bad_scales[0] = bad_val
        _, nk = _int4_bundle_norms({**tensors, "int4_scales": bad_scales}, meta, template)
        assert nk == "w"
        bad_small = tensors["small_fp32"].clone()
        bad_small[0] = bad_val
        _, nk2 = _int4_bundle_norms({**tensors, "small_fp32": bad_small}, meta, template)
        assert nk2 == "s"

    bad_packed = tensors["int4_packed"].clone()
    bad_packed[0] = 0xFF  # nibble 15 > 14
    with pytest.raises(ValueError, match="nibble"):
        _int4_bundle_norms({**tensors, "int4_packed": bad_packed}, meta, template)
