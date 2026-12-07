"""CPU regressions for --prune-parent-states / --no-sweep-orphans (E6 lane C)."""
from __future__ import annotations

import pytest

import orrery.train_lm as train_lm
from orrery.tests.test_run_survivability import _interrupt_at
from orrery.tests.test_training_fixes import _load_state, run_env  # noqa: F401 - fixture

ARGS = ("--steps", "4", "--save-state-every", "1", "--milestone-every", "2", "--save-every-minutes", "0")


def _run_dirs(out):
    return sorted(p for p in (out / "runs").iterdir() if p.is_dir())


def _parent_then_resume(run_env, monkeypatch, *extra):
    _interrupt_at(monkeypatch, 3)
    with pytest.raises(KeyboardInterrupt):
        train_lm.main(run_env["argv"](*ARGS))
    (parent,) = _run_dirs(run_env["out"])
    rolling = sorted(p.name for p in parent.glob("state.step*.pt"))
    others = sorted(p.name for p in parent.iterdir() if p.name not in rolling)
    assert rolling, "the parent run must hold rolling states"
    assert "run.json" in others
    metrics = train_lm.main(run_env["argv"](*ARGS, "--resume-state", str(run_env["out"] / "training_state.pt"), *extra))
    assert metrics["steps_completed"] == 4
    (child,) = [d for d in _run_dirs(run_env["out"]) if d != parent]
    return parent, child, rolling, others


def test_prune_parent_states_removes_only_the_parents_rolling_states(run_env, monkeypatch):
    parent, child, rolling, others = _parent_then_resume(run_env, monkeypatch, "--prune-parent-states", "1")
    assert not list(parent.glob("state.step*.pt")), "the parent's rolling states are pruned"
    assert sorted(p.name for p in parent.iterdir()) == others, "milestones and run.json stay"
    assert list(child.glob("state.step*.pt")), "this run's own states stay"
    cfg = _load_state(run_env["out"] / "training_state.pt")["extra"]["run_config"]
    assert cfg["prune_parent_states"] == 1 and cfg["sweep_orphans"] is True


def test_default_prunes_nothing(run_env, monkeypatch):
    parent, child, rolling, others = _parent_then_resume(run_env, monkeypatch)
    assert sorted(p.name for p in parent.glob("state.step*.pt")) == rolling
    assert _load_state(run_env["out"] / "training_state.pt")["extra"]["run_config"]["prune_parent_states"] is None


def test_prune_flag_must_be_at_least_one_and_no_sweep_orphans_is_recorded(run_env):
    with pytest.raises(ValueError, match="--prune-parent-states"):
        train_lm.main(run_env["argv"]("--steps", "2", "--prune-parent-states", "0"))
    train_lm.main(run_env["argv"]("--steps", "2", "--no-sweep-orphans", "--save-state-every", "2"))
    assert _load_state(run_env["out"] / "training_state.pt")["extra"]["run_config"]["sweep_orphans"] is False
