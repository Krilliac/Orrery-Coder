"""CPU regressions for --prune-parent-states / --no-sweep-orphans (E6 lane C)."""
from __future__ import annotations

import os
import subprocess
import sys

import pytest

import orrery.train_lm as train_lm
from orrery.checkpointing import _pid_alive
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


_NO_MILESTONE = ("--save-state-every", "1", "--milestone-every", "100", "--save-every-minutes", "0")


def _interrupted_parent(run_env, monkeypatch):
    """A parent run killed at step 3 (rolling states of steps 1 and 2 on disk); returns its run directory."""
    _interrupt_at(monkeypatch, 3)
    with pytest.raises(KeyboardInterrupt):
        train_lm.main(run_env["argv"]("--steps", "3", *_NO_MILESTONE))
    (parent,) = _run_dirs(run_env["out"])
    assert sorted(p.name for p in parent.glob("state.step*.pt")) == ["state.step000000001.pt", "state.step000000002.pt"]
    return parent


def _resume(run_env, *extra):
    return train_lm.main(run_env["argv"]("--steps", "3", *_NO_MILESTONE, "--resume-state", str(run_env["out"] / "training_state.pt"), *extra))


def _dead_pid() -> int:
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    assert not _pid_alive(proc.pid)  # the same test checkpointing.py applies before it sweeps a temp file
    return proc.pid


def _plant_orphan(run_env):
    """An old temp file of a dead writer, named like checkpointing.py's own (``<state file>.<pid>-<8 hex>.tmp``)."""
    orphan = run_env["out"] / f"training_state.pt.{_dead_pid()}-deadbeef.tmp"
    orphan.write_bytes(b"half-written")
    os.utime(orphan, (1_000_000_000, 1_000_000_000))  # far before this process started
    return orphan


def test_orphan_tmp_is_swept_by_default(run_env, monkeypatch):
    _interrupted_parent(run_env, monkeypatch)
    orphan = _plant_orphan(run_env)
    _resume(run_env)
    assert not orphan.exists()


def test_no_sweep_orphans_keeps_the_orphan_tmp(run_env, monkeypatch):
    _interrupted_parent(run_env, monkeypatch)
    orphan = _plant_orphan(run_env)
    _resume(run_env, "--no-sweep-orphans")
    assert orphan.exists() and orphan.read_bytes() == b"half-written"


def test_prune_parent_states_k2_keeps_the_chains_second_newest_state(run_env, monkeypatch):
    parent = _interrupted_parent(run_env, monkeypatch)
    metrics = _resume(run_env, "--prune-parent-states", "2", "--keep-last", "1")  # this run keeps one state
    assert metrics["steps_completed"] == 3
    (child,) = [d for d in _run_dirs(run_env["out"]) if d != parent]
    assert [p.name for p in child.glob("state.step*.pt")] == ["state.step000000003.pt"]
    # chain newest-first: child step 3, parent step 2, parent step 1 -> K=2 keeps the chain's second-newest (the parent's newest)
    assert [p.name for p in parent.glob("state.step*.pt")] == ["state.step000000002.pt"]
    assert (parent / "run.json").is_file()


def test_resume_logs_the_prune_parent_states_change(run_env, monkeypatch, capsys):
    _interrupted_parent(run_env, monkeypatch)
    capsys.readouterr()
    _resume(run_env, "--prune-parent-states", "1")
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("Resume: prune_parent_states")]
    assert lines == ["Resume: prune_parent_states None -> 1 (applies from here)"]
