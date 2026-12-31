"""Per-family overfitting control: patience, wrap caps, best weights, resume, and receipts.

CPU-only. Tiny synthetic families and the train_lm micro preset; no real SFT data or checkpoints.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import orrery.train_lm as train_lm  # noqa: E402
from orrery.checkpointing import load_state_file  # noqa: E402
from orrery.family_mix import FamilyMember, MixedFamilyLoader, parse_family_specs  # noqa: E402
from orrery.family_overfit import (  # noqa: E402
    BestCheckpointTracker,
    FamilyOverfitController,
    parse_family_weight_map,
    selection_metric,
)
from orrery.tests.test_family_mix import (  # noqa: E402
    NEED,
    TOK,
    _families_arg,
    _loader,
    _second_family,
    _write_family,
)
from orrery.tests.test_training_fixes import run_env  # noqa: E402,F401


def test_parse_max_wraps_and_rejects_bad_values(tmp_path):
    spec = parse_family_specs([{"name": "a", "manifest": str(tmp_path / "a" / "manifest.json"), "weight": 1, "max_wraps": 2}])
    assert spec[0].max_wraps == 2
    with pytest.raises(ValueError, match="max_wraps"):
        parse_family_specs([{"name": "a", "manifest": str(tmp_path / "a" / "manifest.json"), "weight": 1, "max_wraps": -1}])
    with pytest.raises(ValueError, match="max_wraps"):
        parse_family_specs([{"name": "a", "manifest": str(tmp_path / "a" / "manifest.json"), "weight": 1, "max_wraps": 1.5}])


def test_cli_defaults_leave_overfit_control_off():
    args = train_lm.build_arg_parser().parse_args(["--data-dir", "d"])
    assert args.family_overfit_patience == 0
    assert args.save_best_weights is False
    assert args.best_checkpoint_metric == "combined"
    problems = train_lm._loader_feature_problems(
        train_lm.build_arg_parser().parse_args(["--data-dir", "d", "--family-overfit-patience", "2"])
    )
    assert any("--data-families" in m for m in problems)


def test_controller_triggers_after_patience_and_resets_on_improvement():
    ctl = FamilyOverfitController(patience=2, action="drop")
    assert ctl.observe(0, {"small": {"val_loss": 1.20}}) == []
    assert ctl.observe(10, {"small": {"val_loss": 1.10}}) == []  # new best
    assert ctl.families["small"].best_val == pytest.approx(1.10)
    assert ctl.observe(20, {"small": {"val_loss": 1.15}}) == []
    fired = ctl.observe(30, {"small": {"val_loss": 1.18}})
    assert len(fired) == 1 and fired[0]["family"] == "small" and fired[0]["action"] == "drop"
    assert ctl.families["small"].triggered is True
    # a later rise does not fire twice
    assert ctl.observe(40, {"small": {"val_loss": 1.30}}) == []


def test_controller_no_trigger_when_val_keeps_falling_or_patience_is_off():
    off = FamilyOverfitController(patience=0, action="stop")
    assert off.observe(0, {"a": {"val_loss": 2.0}}) == []
    assert off.observe(1, {"a": {"val_loss": 3.0}}) == []
    ctl = FamilyOverfitController(patience=2, action="cap")
    assert ctl.observe(0, {"a": {"val_loss": 1.5}}) == []
    assert ctl.observe(1, {"a": {"val_loss": 1.4}}) == []
    assert ctl.observe(2, {"a": {"val_loss": 1.3}}) == []
    assert ctl.families["a"].triggered is False
    assert ctl.families["a"].bad_evals == 0


def test_controller_state_round_trip_and_skips_replayed_eval():
    ctl = FamilyOverfitController(patience=2, action="downweight", downweight=0.5)
    ctl.observe(0, {"a": {"val_loss": 1.0}})
    ctl.observe(5, {"a": {"val_loss": 1.2}})
    restored = FamilyOverfitController(patience=2, action="downweight", downweight=0.5)
    restored.load_state_dict(ctl.state_dict())
    assert restored.families["a"].bad_evals == 1
    assert restored.observe(5, {"a": {"val_loss": 1.4}}) == []  # resume init eval of the same step
    fired = restored.observe(6, {"a": {"val_loss": 1.3}})
    assert fired and fired[0]["action"] == "downweight"


def test_best_checkpoint_metrics():
    val = {
        "val_loss": 1.25,
        "family_val_loss": {"a": {"val_loss": 1.0}, "b": {"val_loss": 2.0}},
    }
    assert selection_metric(val, metric="combined") == pytest.approx(1.25)
    assert selection_metric(val, metric="family_weighted") == pytest.approx(1.5)
    weights = parse_family_weight_map('{"a": 3, "b": 1}', ["a", "b"])
    assert selection_metric(val, metric="family_weighted", family_weights=weights) == pytest.approx(1.25)
    tracker = BestCheckpointTracker(enabled=True, metric="combined")
    assert tracker.consider(0, val)[0] is True
    worse = dict(val, val_loss=1.40)
    assert tracker.consider(1, worse)[0] is False
    better = dict(val, val_loss=1.10)
    assert tracker.consider(2, better)[0] is True
    assert tracker.best_step == 2


def test_max_wraps_drops_family_and_restores_live_mix(tmp_path):
    a = tmp_path / "a.bin"
    b = tmp_path / "b.bin"
    _write_family(a, 0, NEED * 8)
    _write_family(b, 1, NEED * 2)  # wraps quickly
    mixed = MixedFamilyLoader(
        [
            FamilyMember("alpha", _loader(a, allow_epochs=True), 1.0, TOK, max_wraps=None),
            FamilyMember("beta", _loader(b, allow_epochs=True), 1.0, TOK, max_wraps=0),
        ],
        seed=0,
        exhaustion="wrap",
    )
    try:
        for _ in range(40):
            mixed.next_batch("cpu")
            if mixed.live_weights()["beta"] == 0.0:
                break
        assert mixed.live_weights()["beta"] == 0.0
        assert mixed.live_weights()["alpha"] > 0.0
        state = mixed.state_dict()
        restored = MixedFamilyLoader(
            [
                FamilyMember("alpha", _loader(a, allow_epochs=True), 1.0, TOK, max_wraps=None),
                FamilyMember("beta", _loader(b, allow_epochs=True), 1.0, TOK, max_wraps=0),
            ],
            seed=0,
            exhaustion="wrap",
        )
        try:
            restored.load_state_dict(state)
            assert restored.live_weights()["beta"] == 0.0
            assert restored.call_index == mixed.call_index
        finally:
            restored.close()
    finally:
        mixed.close()


def _inject_family_losses(monkeypatch, schedule):
    """Replace per-family val with a step-indexed schedule: {step: {family: loss}} plus a default."""
    orig = train_lm.evaluate_val_families
    seen = {"step_guess": 0}

    def wrapped(model, groups, device, **kw):
        res = orig(model, groups, device, **kw)
        step = seen["step_guess"]
        seen["step_guess"] += 1
        losses = schedule(step)
        per = dict(res["family_val_loss"])
        for name, loss in losses.items():
            row = dict(per[name])
            row["val_loss"] = float(loss)
            per[name] = row
        res = dict(res)
        res["family_val_loss"] = per
        wsum = sum(w for _n, w, _b in groups)
        res["val_loss"] = round(sum(w * losses.get(n, per[n]["val_loss"]) for n, w, _b in groups) / wsum, 4)
        return res

    monkeypatch.setattr(train_lm, "evaluate_val_families", wrapped)
    return seen


def test_train_lm_overfit_drop_records_receipt_and_changes_live_mix(run_env, monkeypatch):
    second = _second_family(run_env)

    def schedule(step):
        # init eval is step 0 of the injector; later evals rise on beta only
        beta = 1.20 if step == 0 else 1.20 + 0.05 * step
        return {"alpha": 1.50 - 0.05 * step, "beta": beta}

    _inject_family_losses(monkeypatch, schedule)
    argv = _families_arg(run_env, second) + [
        "--steps", "4",
        "--eval-every", "1",
        "--family-overfit-patience", "2",
        "--family-overfit-action", "drop",
        "--save-best-weights",
        "--save-state-every", "1",
    ]
    metrics = train_lm.main(argv)
    assert metrics["family_overfit"]["enabled"] is True
    assert metrics["family_overfit"]["families"]["beta"]["triggered"] is True
    assert metrics["family_overfit"]["families"]["alpha"]["triggered"] is False
    assert metrics["family_overfit"]["events"]
    assert metrics["best_checkpoint"]["enabled"] is True
    assert (run_env["out"] / "best_weights" / "best.json").is_file()
    assert (run_env["out"] / "best_weights" / "config.json").is_file()
    state = load_state_file(run_env["out"] / "training_state.pt")
    assert "family_overfit" in state["extra"]
    assert state["loader_state_dict"]["weights"][1] == 0.0
    # validation contract still uses the original mix weights
    assert state["loader_state_dict"]["spec_weights"][1] > 0
    fams = state["extra"]["run_config"]["data_order"]["families"]
    assert fams[1]["weight"] > 0
    logs = [json.loads(line) for line in (run_env["out"] / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert any(row.get("event") == "family_overfit" for row in logs)


def test_train_lm_overfit_no_trigger_when_family_val_falls(run_env, monkeypatch):
    second = _second_family(run_env)

    def schedule(step):
        return {"alpha": 1.5 - 0.02 * step, "beta": 1.4 - 0.02 * step}

    _inject_family_losses(monkeypatch, schedule)
    metrics = train_lm.main(
        _families_arg(run_env, second)
        + ["--steps", "3", "--eval-every", "1", "--family-overfit-patience", "2", "--save-state-every", "0"]
    )
    assert metrics["family_overfit"]["families"]["beta"]["triggered"] is False
    assert metrics["stopped_by_family_overfit"] is False
    state = load_state_file(run_env["out"] / "training_state.pt")
    assert state["loader_state_dict"]["weights"] == state["loader_state_dict"]["spec_weights"]


def test_train_lm_overfit_resume_keeps_patience_and_live_weights(run_env, monkeypatch):
    second = _second_family(run_env)

    def schedule(step):
        beta = 1.10 if step == 0 else 1.10 + 0.04 * step
        return {"alpha": 1.3, "beta": beta}

    _inject_family_losses(monkeypatch, schedule)
    first = train_lm.main(
        _families_arg(run_env, second)
        + [
            "--steps", "2",
            "--eval-every", "1",
            "--family-overfit-patience", "3",
            "--family-overfit-action", "downweight",
            "--save-state-every", "1",
        ]
    )
    assert first["family_overfit"]["families"]["beta"]["triggered"] is False
    assert first["family_overfit"]["families"]["beta"]["bad_evals"] >= 1
    state_file = str(run_env["out"] / "training_state.pt")
    resumed = train_lm.main(
        _families_arg(run_env, second)
        + [
            "--steps", "5",
            "--eval-every", "1",
            "--family-overfit-patience", "3",
            "--family-overfit-action", "downweight",
            "--save-state-every", "1",
            "--allow-resume-mismatch",
            "--resume-state", state_file,
        ]
    )
    assert resumed["steps_completed"] == 5
    assert resumed["family_overfit"]["families"]["beta"]["triggered"] is True
    live = load_state_file(run_env["out"] / "training_state.pt")["loader_state_dict"]["weights"]
    spec = load_state_file(run_env["out"] / "training_state.pt")["loader_state_dict"]["spec_weights"]
    assert live[1] < spec[1]


def test_train_lm_default_receipt_omits_overfit_fields(run_env):
    second = _second_family(run_env)
    metrics = train_lm.main(_families_arg(run_env, second) + ["--steps", "1", "--save-state-every", "0"])
    assert "family_overfit" not in metrics
    assert "best_checkpoint" not in metrics


def test_train_lm_max_wraps_requires_wrap_and_is_recorded(run_env):
    second = _second_family(run_env)
    spec = [
        {"name": "alpha", "manifest": str(run_env["data"]), "weight": 1, "max_wraps": 1},
        {"name": "beta", "manifest": str(second / "manifest.json"), "weight": 1, "max_wraps": 0},
    ]
    argv = run_env["argv"]("--data-families", json.dumps(spec))
    i = argv.index("--data-dir")
    del argv[i : i + 2]
    with pytest.raises(ValueError, match="max_wraps"):
        train_lm.main(argv + ["--steps", "2"])
    metrics = train_lm.main(argv + ["--steps", "8", "--family-exhaustion", "wrap", "--save-state-every", "0", "--new-run"])
    assert metrics["family_overfit"]["enabled"] is False
    recorded = load_state_file(run_env["out"] / "training_state.pt")["extra"]["run_config"]["data_order"]["families"]
    assert recorded[0]["max_wraps"] == 1 and recorded[1]["max_wraps"] == 0


def test_help_lists_overfit_flags():
    help_text = train_lm.build_arg_parser().format_help()
    for flag in (
        "--family-overfit-patience",
        "--family-overfit-action",
        "--family-overfit-downweight",
        "--save-best-weights",
        "--best-checkpoint-metric",
        "max_wraps",
    ):
        assert flag in help_text
