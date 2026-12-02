"""Regression tests for the resume / release-metric review fixes (A8, A17, A19, A23, A24, D7)."""
from __future__ import annotations

import json
import math
import shutil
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
from orrery.data_pipeline import compute_tokenizer_sha256, compute_tokenizer_sidecars_sha256  # noqa: E402
from orrery.tests.test_training_fixes import (  # noqa: E402,F401  (run_env is a fixture)
    _load_state,
    _patch_training_forward,
    _read_jsonl,
    run_env,
)


def _crash_at(monkeypatch, forward_call: int):
    """Make the ``forward_call``-th training forward raise; returns the counter to disarm it afterwards."""

    def hook(n, out):
        if n == forward_call:
            raise RuntimeError("simulated mid-run stop")
        return out

    return _patch_training_forward(monkeypatch, hook)


def _decays(state: dict) -> list[float]:
    """Weight decay of every optimizer group of a saved state, in group order (the dual optimizer nests them)."""
    found: list[float] = []

    def walk(node):
        if isinstance(node, dict):
            for g in node.get("param_groups", []):
                found.append(g["weight_decay"])
            for v in node.values():
                if isinstance(v, dict):
                    walk(v)

    walk(state["optimizer_state_dict"])
    return found


# --------------------------------------------------------------------------------------
# A8: an approved weight-decay change is applied, not just logged
# --------------------------------------------------------------------------------------
def test_weight_decay_change_on_resume_is_applied(run_env, monkeypatch):
    counter = _crash_at(monkeypatch, 4)
    with pytest.raises(RuntimeError, match="simulated mid-run stop"):
        train_lm.main(run_env["argv"]("--steps", "6", "--weight-decay", "0.1", "--save-state-every", "0"))
    state_path = run_env["out"] / "training_state.pt"
    saved = _decays(_load_state(state_path))
    assert set(saved) == {0.1, 0.0}, "decayed and no-decay groups both exist"

    counter["n"] = 100
    metrics = train_lm.main(
        run_env["argv"](
            "--steps", "6", "--weight-decay", "0.02", "--save-state-every", "0",
            "--resume-state", str(state_path), "--allow-resume-mismatch",
        )
    )
    assert metrics["steps_completed"] == 6
    final = _load_state(state_path)
    assert final["extra"]["run_config"]["weight_decay"] == 0.02
    # decayed groups take the new value; embeddings/norms stay at 0.0 (not "every group = CLI value")
    assert _decays(final) == [0.02 if d == 0.1 else 0.0 for d in saved]


# --------------------------------------------------------------------------------------
# A17: warmup stays at its originally planned token budget
# --------------------------------------------------------------------------------------
def test_warmup_tokens_stay_anchored_when_batch_geometry_changes_on_resume(run_env, monkeypatch):
    counter = _crash_at(monkeypatch, 3)  # two 32-token steps done: 64 tokens, in the middle of the warmup
    with pytest.raises(RuntimeError, match="simulated mid-run stop"):
        train_lm.main(run_env["argv"]("--total-tokens", "320", "--warmup", "4", "--save-state-every", "0"))
    state_path = run_env["out"] / "training_state.pt"
    saved = _load_state(state_path)
    assert saved["tokens_seen"] == 64
    assert saved["extra"]["run_config"]["warmup_tokens"] == 4 * 32

    counter["n"] = 100
    train_lm.main(
        run_env["argv"](
            "--total-tokens", "320", "--warmup", "4", "--batch-size", "4", "--save-state-every", "0",
            "--resume-state", str(state_path), "--allow-resume-mismatch",
        )
    )
    first_resumed = next(
        r for r in _read_jsonl(run_env["out"] / "metrics.jsonl") if r["event"] == "train" and r["step"] == 3
    )
    # 128-token warmup: the update starting at token 64 (64 tokens per step now) ends exactly at the budget.
    # Recomputed from the new geometry (4 * 64 = 256 tokens) it would be 0.5.
    assert first_resumed["lr_mult"] == pytest.approx(1.0)
    final_cfg = _load_state(state_path)["extra"]["run_config"]
    assert final_cfg["warmup_tokens"] == 4 * 32, "a further resume must keep the original budget"


def test_explicit_warmup_change_on_resume_applies_with_the_current_geometry(run_env, monkeypatch):
    counter = _crash_at(monkeypatch, 3)
    with pytest.raises(RuntimeError, match="simulated mid-run stop"):
        train_lm.main(run_env["argv"]("--total-tokens", "320", "--warmup", "4", "--save-state-every", "0"))
    state_path = run_env["out"] / "training_state.pt"
    counter["n"] = 100
    train_lm.main(
        run_env["argv"](
            "--total-tokens", "320", "--warmup", "8", "--batch-size", "4", "--save-state-every", "0",
            "--resume-state", str(state_path), "--allow-resume-mismatch",
        )
    )
    first_resumed = next(
        r for r in _read_jsonl(run_env["out"] / "metrics.jsonl") if r["event"] == "train" and r["step"] == 3
    )
    # 8 warmup steps x 64 tokens = 512 tokens: (64 + 64) / 512. The anchored 128 tokens would give 1.0.
    assert first_resumed["lr_mult"] == pytest.approx(0.25)
    assert _load_state(state_path)["extra"]["run_config"]["warmup_tokens"] == 8 * 64


def test_old_state_without_warmup_record_derives_the_anchor_from_its_own_geometry(run_env, monkeypatch, tmp_path):
    counter = _crash_at(monkeypatch, 3)
    with pytest.raises(RuntimeError):
        train_lm.main(run_env["argv"]("--total-tokens", "320", "--warmup", "4", "--save-state-every", "0"))
    state_path = run_env["out"] / "training_state.pt"
    old = _load_state(state_path)
    del old["extra"]["run_config"]["warmup_tokens"]
    old_path = tmp_path / "old_state.pt"
    torch.save(old, old_path)

    counter["n"] = 100
    train_lm.main(
        run_env["argv"](
            "--total-tokens", "320", "--warmup", "4", "--batch-size", "4", "--save-state-every", "0",
            "--resume-state", str(old_path), "--allow-resume-mismatch",
        )
    )
    first_resumed = next(
        r for r in _read_jsonl(run_env["out"] / "metrics.jsonl") if r["event"] == "train" and r["step"] == 3
    )
    assert first_resumed["lr_mult"] == pytest.approx(1.0)


# --------------------------------------------------------------------------------------
# A19: release metrics describe the artifact
# --------------------------------------------------------------------------------------
class _Float8Linear(nn.Linear):
    """Stands in for torchao's Float8Linear: an nn.Linear subclass whose forward is not the plain matmul."""

    def forward(self, x):
        return super().forward(x) + 1000.0


_Float8Linear.__name__ = "Float8Linear"


def test_plain_linear_forward_switches_and_restores_float8_layers():
    model = nn.Sequential(nn.Linear(4, 4), _Float8Linear(4, 4))
    x = torch.randn(2, 4)
    live = model(x)
    with train_lm.plain_linear_forward(model) as switched:
        assert switched == 1
        plain = model(x)
    assert not torch.allclose(live, plain)
    assert torch.allclose(model[1].forward(x), model[1].forward(x))
    assert torch.allclose(model(x), live), "the live forward must be back after the block"
    assert "forward" not in model[1].__dict__
    with pytest.raises(RuntimeError, match="boom"):
        with train_lm.plain_linear_forward(model):
            raise RuntimeError("boom")
    assert "forward" not in model[1].__dict__, "restored even when the block raises"
    with train_lm.plain_linear_forward(nn.Linear(2, 2)) as none_switched:
        assert none_switched == 0


def test_final_val_after_zero_update_resume_is_measured_at_the_resumed_step(run_env, monkeypatch):
    counter = _crash_at(monkeypatch, 4)  # three steps done; the saved history still ends at step 0
    with pytest.raises(RuntimeError, match="simulated mid-run stop"):
        train_lm.main(run_env["argv"]("--steps", "6", "--save-state-every", "0"))
    state_path = run_env["out"] / "training_state.pt"
    assert _load_state(state_path)["step"] == 3

    counter["n"] = 100
    metrics = train_lm.main(
        run_env["argv"](
            "--steps", "3", "--save-state-every", "0", "--resume-state", str(state_path), "--allow-resume-mismatch"
        )
    )
    assert metrics["steps_completed"] == 3 and metrics["resumed_from_step"] == 3
    assert metrics["final_val"]["step"] == 3
    assert metrics["history"][-1]["step"] == 3
    assert metrics["final_val_linear"] == "plain"
    # Measured at the resumed step in the same mode as the initial validation: reused, not measured twice.
    assert metrics["final_val"]["val_loss"] == metrics["initial_val"]["val_loss"]
    run_end = [r for r in _read_jsonl(run_env["out"] / "metrics.jsonl") if r["event"] == "run_end"][-1]
    assert run_end["final_val_linear"] == "plain" and run_end["val_loss"] == metrics["final_val"]["val_loss"]


def test_zero_update_resume_of_a_final_state_reports_this_runs_validation(run_env):
    # The parent's last history entry is at the resumed step but was measured with other val settings.
    train_lm.main(run_env["argv"]("--steps", "3", "--save-state-every", "0", "--val-tokens", "64"))
    state_path = run_env["out"] / "training_state.pt"
    metrics = train_lm.main(
        run_env["argv"]("--steps", "3", "--save-state-every", "0", "--val-tokens", "320", "--resume-state", str(state_path))
    )
    assert metrics["steps_completed"] == 3 and metrics["resumed_from_step"] == 3
    assert metrics["final_val"]["val_tokens"] == metrics["initial_val"]["val_tokens"]
    assert metrics["final_val"]["val_loss"] == metrics["initial_val"]["val_loss"]
    run_end = [r for r in _read_jsonl(run_env["out"] / "metrics.jsonl") if r["event"] == "run_end"][-1]
    assert run_end["val_tokens"] == metrics["initial_val"]["val_tokens"]


def test_warmup_multiplier_never_exceeds_one():
    sched = train_lm.make_lr_schedule("wsd", 10_000, 128, decay_frac=0.1, min_lr_ratio=0.0, unit=256)
    assert sched(64) == 1.0


# --------------------------------------------------------------------------------------
# A23: documented convention (no schedule change)
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("unit", [1, 10])
def test_wsd_reaches_floor_at_the_position_after_the_last_update(unit):
    steps = 100
    sched = train_lm.make_lr_schedule("wsd", steps * unit, 0, decay_frac=0.1, min_lr_ratio=0.0, unit=unit)
    last_update_pos = (steps - 1) * unit
    assert sched(steps * unit) == 0.0
    # the last update runs one decay step above the floor, never at exactly 0 (that update would be wasted)
    assert sched(last_update_pos) == pytest.approx(1.0 / 10.0)
    assert sched(last_update_pos) > 0.0
    assert "STARTS at" in (train_lm.LRSchedule.__doc__ or "")


# --------------------------------------------------------------------------------------
# A24: validation counts scored positions
# --------------------------------------------------------------------------------------
class _ConstantCE(nn.Module):
    """Returns a fixed mean CE per sequence length, like the model's mean over its shifted targets."""

    def __init__(self, by_len: dict[int, float]) -> None:
        super().__init__()
        self.by_len = by_len

    def forward(self, input_ids, labels=None, return_pure_ce=False):
        return SimpleNamespace(ce_loss=torch.tensor(self.by_len[input_ids.shape[-1]]), loss=None)


def test_evaluate_val_counts_and_weights_scored_positions():
    batches = [torch.zeros(1, 3, dtype=torch.long), torch.zeros(1, 11, dtype=torch.long)]
    res = train_lm.evaluate_val(_ConstantCE({3: 1.0, 11: 2.0}), batches, torch.device("cpu"))
    assert res["val_tokens"] == 2 + 10
    assert res["val_loss"] == pytest.approx((2 * 1.0 + 10 * 2.0) / 12, abs=1e-4)
    full = torch.zeros(8, 1024, dtype=torch.long)
    one = train_lm.evaluate_val(_ConstantCE({1024: 3.0}), [full], torch.device("cpu"))
    assert one["val_tokens"] == 8 * 1023


# --------------------------------------------------------------------------------------
# D7: tokenizer sidecars are part of the resume identity
# --------------------------------------------------------------------------------------
def test_sidecar_hash_covers_sidecars_but_not_tokenizer_json(run_env, tmp_path):
    tok = tmp_path / "tok_copy"
    shutil.copytree(run_env["tok"], tok)
    base = compute_tokenizer_sidecars_sha256(tok)
    json_sha = compute_tokenizer_sha256(tok)
    assert compute_tokenizer_sidecars_sha256(tok / "tokenizer.json") == base, "a file path resolves to its directory"
    (tok / "tokenizer_build.json").write_text('{"docs_consumed": 5}\n', encoding="utf-8")
    added = compute_tokenizer_sidecars_sha256(tok)
    assert added != base
    (tok / "tokenizer_build.json").write_text('{"docs_consumed": 1}\n', encoding="utf-8")
    edited = compute_tokenizer_sidecars_sha256(tok)
    assert edited != added
    special = tok / "special_tokens_map.json"
    special.write_text(json.dumps({"eos_token": "<other>"}), encoding="utf-8")
    assert compute_tokenizer_sidecars_sha256(tok) != edited
    assert compute_tokenizer_sha256(tok) == json_sha, "tokenizer.json itself never changed"


def test_resume_refuses_a_changed_or_unrecorded_sidecar_hash_unless_allowed(run_env, monkeypatch, tmp_path):
    counter = _crash_at(monkeypatch, 4)
    with pytest.raises(RuntimeError, match="simulated mid-run stop"):
        train_lm.main(run_env["argv"]("--steps", "6", "--save-state-every", "0"))
    state_path = run_env["out"] / "training_state.pt"
    state = _load_state(state_path)
    assert state["extra"]["run_config"]["tokenizer_sidecars_sha256"] == compute_tokenizer_sidecars_sha256(run_env["tok"])
    counter["n"] = 100

    # A state written before the sidecars were hashed (the key is absent): a visible, overridable mismatch.
    old = dict(state)
    old["extra"] = dict(state["extra"])
    old["extra"]["run_config"] = {
        k: v for k, v in state["extra"]["run_config"].items() if k != "tokenizer_sidecars_sha256"
    }
    old_path = tmp_path / "old_state.pt"
    torch.save(old, old_path)
    resume = ("--steps", "6", "--save-state-every", "0", "--resume-state", str(old_path))
    with pytest.raises(ValueError, match="tokenizer_sidecars_sha256"):
        train_lm.main(run_env["argv"](*resume))
    assert train_lm.main(run_env["argv"](*resume, "--allow-resume-mismatch"))["steps_completed"] == 6

    # A sidecar edited after the state was written is refused by name too.
    (run_env["tok"] / "tokenizer_build.json").write_text('{"docs_consumed": 0}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="tokenizer_sidecars_sha256"):
        train_lm.main(run_env["argv"]("--steps", "6", "--save-state-every", "0", "--resume-state", str(state_path)))
