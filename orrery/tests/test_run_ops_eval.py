"""--skip-init-eval and --eval-batch-size (run-operations lane): CPU, micro model."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import orrery.train_lm as train_lm  # noqa: E402
from orrery.tests.test_training_fixes import _load_state, _read_jsonl, run_env  # noqa: E402,F401  (run_env is a fixture)


# ---------------------------------------------------------------- --skip-init-eval
def test_skip_init_eval_has_no_initial_val_and_completes(run_env):
    metrics = train_lm.main(run_env["argv"]("--steps", "4", "--eval-every", "2", "--save-state-every", "0", "--skip-init-eval"))
    assert metrics["steps_completed"] == 4
    assert metrics["initial_val"] is None
    steps = [h["step"] for h in metrics["history"]]
    assert steps == [2, 4], "the first evaluation is the first --eval-every boundary, not step 0"
    assert all("val_loss" in h for h in metrics["history"])
    assert metrics["final_val"]["step"] == 4 and math.isfinite(metrics["final_val"]["val_loss"])
    events = _read_jsonl(run_env["out"] / "metrics.jsonl")
    start = [e for e in events if e["event"] == "run_start"][-1]
    assert start["skip_init_eval"] is True and "val_loss" not in start
    state = _load_state(run_env["out"] / "training_state.pt")
    assert state["extra"]["run_config"]["skip_init_eval"] is True


def test_default_still_runs_the_initial_eval(run_env):
    metrics = train_lm.main(run_env["argv"]("--steps", "2", "--save-state-every", "0"))
    assert metrics["initial_val"] is not None and metrics["history"][0]["step"] == 0


def test_skip_init_eval_without_any_scheduled_eval_still_reports_a_final_val(run_env):
    # --eval-every 0 (the fixture default): no periodic eval, so the end-of-run pass supplies the only measurement.
    metrics = train_lm.main(run_env["argv"]("--steps", "3", "--save-state-every", "0", "--skip-init-eval"))
    assert metrics["initial_val"] is None
    assert [h["step"] for h in metrics["history"]] == [3]
    assert metrics["final_val"]["step"] == 3


def test_skip_init_eval_zero_update_resume_measures_the_final_val(run_env):
    train_lm.main(run_env["argv"]("--steps", "3", "--save-state-every", "0"))
    state_path = run_env["out"] / "training_state.pt"
    metrics = train_lm.main(
        run_env["argv"]("--steps", "3", "--save-state-every", "0", "--resume-state", str(state_path), "--skip-init-eval")
    )
    assert metrics["steps_completed"] == 3 and metrics["initial_val"] is None
    assert metrics["final_val"]["step"] == 3 and "val_loss" in metrics["final_val"]


def test_skip_init_eval_and_eval_batch_size_are_resume_free():
    assert "skip_init_eval" in train_lm.RESUME_FREE_POLICY_KEYS
    assert "eval_batch_size" in train_lm.RESUME_FREE_POLICY_KEYS


def test_skip_init_eval_may_change_on_resume_without_the_mismatch_escape_hatch(run_env, monkeypatch):
    from orrery.tests.test_run_survivability import _interrupt_at

    _interrupt_at(monkeypatch, 3)
    with pytest.raises(KeyboardInterrupt):
        train_lm.main(run_env["argv"]("--steps", "4", "--save-state-every", "1"))
    metrics = train_lm.main(
        run_env["argv"](
            "--steps", "4", "--save-state-every", "1", "--resume-state", str(run_env["out"] / "training_state.pt"),
            "--skip-init-eval", "--eval-batch-size", "3",
        )
    )
    assert metrics["steps_completed"] == 4


# ---------------------------------------------------------------- --eval-batch-size
def test_eval_batch_size_is_refused_below_one(run_env):
    for bad in ("0", "-2"):
        with pytest.raises(ValueError, match="--eval-batch-size must be >= 1"):
            train_lm.main(run_env["argv"]("--steps", "1", "--eval-batch-size", bad))


def test_val_loss_is_identical_for_eval_batch_size_1_and_4(run_env):
    results = {}
    for ebs in ("1", "4", "3"):  # 3 leaves a smaller last batch
        out = run_env["tmp"] / f"out_ebs{ebs}"
        m = train_lm.main(
            run_env["argv"]("--steps", "1", "--save-state-every", "0", "--val-tokens", "320", "--out", str(out), "--eval-batch-size", ebs)
        )
        results[ebs] = m["initial_val"]
        assert _load_state(out / "training_state.pt")["extra"]["run_config"]["eval_batch_size"] == int(ebs)
    base = train_lm.main(
        run_env["argv"]("--steps", "1", "--save-state-every", "0", "--val-tokens", "320", "--out", str(run_env["tmp"] / "out_base"))
    )["initial_val"]
    assert results["1"]["val_tokens"] == results["4"]["val_tokens"] == results["3"]["val_tokens"] == base["val_tokens"]
    assert results["1"]["val_batches"] != results["4"]["val_batches"], "the grouping really differed"
    for key in ("1", "4", "3"):
        assert results[key]["val_loss"] == pytest.approx(base["val_loss"], abs=2e-4)
    assert results["1"]["val_loss"] == pytest.approx(results["4"]["val_loss"], abs=2e-4)


class _Out:
    def __init__(self, ce):
        self.ce_loss = ce
        self.loss = ce


class _StubLM(nn.Module):
    """CE = mean over the scored targets of a token-dependent value, so a wrong weighting changes the total."""

    def __init__(self):
        super().__init__()
        self.p = nn.Parameter(torch.zeros(1))
        self.config = SimpleNamespace(intra_doc_mask=False)

    def forward(self, input_ids, labels=None, return_pure_ce=False, **kw):
        return _Out(((input_ids[:, 1:] % 7).float() + self.p).mean())


def test_evaluate_val_is_a_token_weighted_mean_under_any_regrouping():
    torch.manual_seed(0)
    rows = torch.randint(0, 100, (11, 9))
    model = _StubLM()
    whole = train_lm.evaluate_val(model, [rows], torch.device("cpu"), with_raw=True)
    exact = float((rows[:, 1:] % 7).float().mean())
    assert whole["_raw_val_loss"] == pytest.approx(exact, rel=1e-6)
    for size in (1, 2, 4, 5, 11, 20):
        grouped = train_lm.regroup_val_batches([rows[:6], rows[6:]], size)
        assert torch.equal(torch.cat(grouped), rows), "same rows, same order"
        got = train_lm.evaluate_val(model, grouped, torch.device("cpu"), with_raw=True)
        assert got["val_tokens"] == whole["val_tokens"]
        assert got["_raw_val_loss"] == pytest.approx(exact, rel=1e-6)
