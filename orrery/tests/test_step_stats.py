"""CPU regressions for the optional combined host transfer of step statistics."""
import torch

from orrery import train_lm
from orrery.tests import test_training_fixes as fixtures
from orrery.tests.test_training_fixes import run_env


def test_combined_step_stats_preserve_weights_and_losses(run_env, monkeypatch):
    original_item = torch.Tensor.item
    main_item_calls = {"count": 0}

    def counted_item(value, *args, **kwargs):
        import sys
        if sys._getframe(1).f_code in (train_lm.main.__code__, train_lm._main_body.__code__):
            main_item_calls["count"] += 1
        return original_item(value, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "item", counted_item)
    common = ("--steps", "3", "--grad-accum", "2", "--save-state-every", "1")
    baseline = train_lm.main(run_env["argv"](*common))
    baseline_calls = main_item_calls["count"]
    reference = fixtures._load_state(run_env["out"] / "training_state.pt")
    main_item_calls["count"] = 0
    candidate_out = run_env["tmp"] / "candidate"
    candidate = train_lm.main(run_env["argv"](*common, "--combine-step-stats", "--out", str(candidate_out)))
    actual = fixtures._load_state(candidate_out / "training_state.pt")
    assert baseline_calls == 3
    assert main_item_calls["count"] == 0
    assert candidate["combined_step_stats"] is True
    assert candidate["tokens_seen"] == baseline["tokens_seen"]
    assert candidate["final_val"]["val_loss"] == baseline["final_val"]["val_loss"]
    for left, right in zip(baseline["history"], candidate["history"], strict=True):
        assert left.get("train_loss") == right.get("train_loss")
        assert left.get("train_ce_loss") == right.get("train_ce_loss")
    for name, value in reference["model_state_dict"].items():
        torch.testing.assert_close(actual["model_state_dict"][name], value, rtol=0, atol=0)


def test_combined_step_stats_keep_nonfinite_gradient_guard(run_env, monkeypatch):
    original_argv = run_env["argv"]
    run_env["argv"] = lambda *extra: original_argv("--combine-step-stats", *extra)
    fixtures.test_non_finite_gradient_aborts_before_optimizer_step(run_env, monkeypatch)
