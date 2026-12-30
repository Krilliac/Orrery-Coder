"""CPU-only contract tests for acceptance math and the tiny draft-head trainer.

All tensors here are ordinary Python lists; no weights, GPU APIs, or external
checkpoints are used. Numerical oracles are hand-derived probability examples.
"""

import json
import math
import os
from pathlib import Path
import subprocess
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.speculative.orrery_mtp_speculative import (
    DraftHead,
    ILLUSTRATIVE_PROFILES,
    LatencyProfile,
    estimate_speedup,
    expected_tokens_per_iteration,
    greedy_acceptance_stats,
    main,
    sampled_acceptance_probability,
    simulate_cycles,
    train_draft_head,
)


def profile(**changes):
    values = dict(
        hardware="synthetic CPU timing oracle",
        model="tiny reference",
        target_token_ms=10.0,
        draft_token_ms=0.5,
        verify_base_ms=10.0,
        verify_per_position_ms=0.2,
        overhead_ms=0.4,
    )
    values.update(changes)
    return LatencyProfile(**values)


@pytest.mark.parametrize(
    "rates,expected",
    [([], 1.0), ([0.0], 1.0), ([1.0], 2.0), ([1.0] * 4, 5.0),
     ([0.8, 0.5, 0.25], 2.3), ([0.0, 1.0, 1.0], 1.0)],
)
def test_expected_tokens_counts_only_contiguous_accepted_prefix(rates, expected):
    # E[accepted prefix + correction/bonus] = 1 + a1 + a1*a2 + ...
    assert expected_tokens_per_iteration(rates) == pytest.approx(expected)


@pytest.mark.parametrize("rates", [[-0.01], [1.01], [float("nan")], [float("inf")]])
def test_rejects_invalid_conditional_acceptance(rates):
    with pytest.raises(ValueError):
        expected_tokens_per_iteration(rates)


def test_latency_includes_all_drafting_verification_and_control_costs():
    result = estimate_speedup(profile(), [0.8, 0.5, 0.25])
    # Three drafts; four verification positions, including bonus/correction.
    expected_ms = 3 * 0.5 + 10.0 + 4 * 0.2 + 0.4
    assert result.iteration_ms == pytest.approx(expected_ms)
    assert result.expected_tokens == pytest.approx(2.3)
    assert result.speedup == pytest.approx(2.3 * 10.0 / expected_ms)


def test_no_drafts_is_ordinary_decode_without_speculation_overhead():
    result = estimate_speedup(profile(), [])
    assert result.expected_tokens == 1.0
    assert result.iteration_ms == 10.0
    assert result.speedup == 1.0


def test_one_draft_with_overhead_cannot_claim_twofold_speedup():
    assert estimate_speedup(profile(), [1.0]).speedup < 2.0


def test_expensive_drafting_can_be_slower_than_baseline():
    assert estimate_speedup(profile(draft_token_ms=100.0), [1.0] * 4).speedup < 1.0


def test_rejection_replay_cost_applies_only_to_rejected_cycles():
    ordinary = profile()
    replay = profile(rejection_replay_ms=7.0)
    for rates, rejected in [([0.0, 1.0], 20), ([1.0, 1.0], 0)]:
        simulation = simulate_cycles(rates, cycles=20, seed=19)
        assert simulation.rejected_cycles == rejected
        expected = estimate_speedup(ordinary, rates)
        penalized = estimate_speedup(replay, rates)
        assert penalized.iteration_ms == pytest.approx(expected.iteration_ms + 7.0 * rejected / 20)
        assert simulation.speedup(replay) == pytest.approx(penalized.speedup)
    assert estimate_speedup(replay, []).speedup == 1.0


def test_rejection_replay_weights_expected_and_observed_rejections():
    rates = [0.8, 0.5]
    ordinary = profile()
    replay = profile(rejection_replay_ms=7.0)
    # Full-prefix success probability is 0.8*0.5=0.4; replay occurs 60%.
    base_ms = estimate_speedup(ordinary, rates).iteration_ms
    assert estimate_speedup(replay, rates).iteration_ms == pytest.approx(base_ms + 0.6 * 7.0)
    simulation = simulate_cycles(rates, cycles=1000, seed=19)
    expected_total_ms = 1000 * base_ms + simulation.rejected_cycles * 7.0
    assert simulation.speedup(replay) == pytest.approx(simulation.total_tokens * 10.0 / expected_total_ms)


@pytest.mark.parametrize(
    "field,value",
    [("target_token_ms", 0.0), ("target_token_ms", float("inf")),
     ("draft_token_ms", -1.0), ("verify_base_ms", -1.0),
     ("verify_per_position_ms", float("nan")), ("overhead_ms", -1.0),
     ("rejection_replay_ms", -1.0)],
)
def test_latency_profile_rejects_nonfinite_or_negative_times(field, value):
    with pytest.raises(ValueError):
        profile(**{field: value})


def test_illustrative_profiles_cover_both_requested_devices_and_models():
    profiles = tuple(ILLUSTRATIVE_PROFILES)
    assert len(profiles) == 4
    assert len({p.hardware for p in profiles}) == 2
    assert {p.model for p in profiles} == {"Orrery-MoE-8x1B", "Orrery-MoE-16x1B"}
    assert len({(p.hardware, p.model) for p in profiles}) == 4
    assert any("5070" in p.hardware for p in profiles)
    assert any("9060" in p.hardware for p in profiles)


def test_simulation_full_acceptance_has_bonus_and_full_draft_cost():
    result = simulate_cycles([1.0, 1.0, 1.0], cycles=25, seed=13)
    assert result.cycles == 25
    assert result.total_tokens == 100
    assert result.accepted_drafts == 75
    assert result.drafted_tokens == 75
    assert result.checked_drafts == 75
    assert result.conditional_acceptance_rates == pytest.approx([1.0] * 3)
    assert result.speedup(profile()) == pytest.approx(estimate_speedup(profile(), [1.0] * 3).speedup)


def test_rejection_discards_tail_but_still_pays_all_drafts():
    result = simulate_cycles([0.0, 1.0, 1.0], cycles=25, seed=13)
    assert result.total_tokens == 25
    assert result.accepted_drafts == 0
    assert result.drafted_tokens == 75
    assert result.checked_drafts == 25
    assert list(result.conditional_acceptance_rates) == [0.0, None, None]


def test_simulation_without_drafts_is_exact_baseline():
    result = simulate_cycles([], cycles=25, seed=13)
    assert result.total_tokens == 25
    assert result.accepted_drafts == result.drafted_tokens == result.checked_drafts == 0
    assert list(result.conditional_acceptance_rates) == []
    assert result.speedup(profile()) == 1.0


def test_simulation_is_reproducible_and_matches_analytic_expectation():
    rates = [0.8, 0.5, 0.25]
    first = simulate_cycles(rates, cycles=30000, seed=412)
    second = simulate_cycles(rates, cycles=30000, seed=412)
    assert first == second
    assert first.total_tokens == first.cycles + first.accepted_drafts
    assert first.drafted_tokens == first.cycles * len(rates)
    assert first.accepted_drafts <= first.checked_drafts <= first.drafted_tokens
    assert first.total_tokens / first.cycles == pytest.approx(2.3, abs=0.025)
    assert first.conditional_acceptance_rates == pytest.approx(rates, abs=0.025)


@pytest.mark.parametrize("cycles", [0, -1, 1.5])
def test_simulation_rejects_invalid_cycle_count(cycles):
    with pytest.raises(ValueError):
        simulate_cycles([0.5], cycles=cycles, seed=0)


@pytest.mark.parametrize(
    "target,draft,expected",
    [([0.2, 0.8], [0.2, 0.8], 1.0),
     ([1.0, 0.0], [0.0, 1.0], 0.0),
     ([0.6, 0.4], [0.2, 0.8], 0.6),
     ([0.0, 0.25, 0.75], [0.5, 0.5, 0.0], 0.25)],
)
def test_sampled_acceptance_is_one_minus_total_variation(target, draft, expected):
    assert sampled_acceptance_probability(target, draft) == pytest.approx(expected)


def test_sampled_acceptance_normalizes_vectors_within_sum_tolerance():
    slightly_short = [0.5, 0.4999995]
    assert sampled_acceptance_probability(slightly_short, slightly_short) == pytest.approx(1.0, rel=0, abs=1e-12)
    # Normalized vectors are exactly the reference distributions [.6,.4]/[.2,.8].
    target = [0.6 * 0.9999995, 0.4 * 0.9999995]
    draft = [0.2 * 1.0000005, 0.8 * 1.0000005]
    assert sampled_acceptance_probability(target, draft) == pytest.approx(0.6, rel=0, abs=1e-12)


@pytest.mark.parametrize(
    "target,draft",
    [([], []), ([1.0], [0.5, 0.5]), ([0.6, 0.6], [0.5, 0.5]),
     ([-0.1, 1.1], [0.5, 0.5]), ([float("nan"), 0.0], [0.5, 0.5])],
)
def test_sampled_acceptance_rejects_invalid_probability_vectors(target, draft):
    with pytest.raises(ValueError):
        sampled_acceptance_probability(target, draft)


def test_draft_initialization_and_probabilities_are_seeded_and_normalized():
    first = DraftHead.initialize(feature_size=2, vocab_size=3, steps=2, seed=9)
    second = DraftHead.initialize(feature_size=2, vocab_size=3, steps=2, seed=9)
    probabilities = first.predict_proba([0.25, -0.75], step=1)
    assert probabilities == second.predict_proba([0.25, -0.75], step=1)
    assert len(probabilities) == 3
    assert all(math.isfinite(p) and 0 <= p <= 1 for p in probabilities)
    assert sum(probabilities) == pytest.approx(1.0)
    assert first.predict_token([0.25, -0.75], step=1) == max(range(3), key=probabilities.__getitem__)


@pytest.mark.parametrize("features,step", [([], 0), ([1.0], 0), ([float("inf"), 0.0], 0), ([0.0, 0.0], -1), ([0.0, 0.0], 2)])
def test_draft_prediction_rejects_wrong_features_or_head(features, step):
    head = DraftHead.initialize(feature_size=2, vocab_size=3, steps=2, seed=0)
    with pytest.raises(ValueError):
        head.predict_proba(features, step=step)


def test_draft_prediction_rejects_overflow_from_finite_inputs():
    head = DraftHead(
        feature_size=1, vocab_size=2, steps=1,
        weights=[[[2.0], [1.0]]], biases=[[0.0, 0.0]],
    )
    with pytest.raises(ValueError):
        head.predict_proba([1e308], step=0)


def test_training_learns_each_offset_on_separable_data():
    features = [[-2.0], [-1.0], [1.0], [2.0]]
    targets = [[0, 1], [0, 1], [1, 0], [1, 0]]
    head, report = train_draft_head(
        features, targets, vocab_size=2, epochs=150, learning_rate=0.3, seed=4,
    )
    assert report.final_loss < report.initial_loss * 0.2
    assert [[head.predict_token(row, step=s) for s in range(2)] for row in features] == targets
    stats = greedy_acceptance_stats(head, features, targets)
    assert list(stats.reached_counts) == [4, 4]
    assert list(stats.accepted_counts) == [4, 4]
    assert list(stats.conditional_rates) == [1.0, 1.0]


def test_greedy_acceptance_uses_reached_prefix_not_unconditional_accuracy():
    head = DraftHead.initialize(feature_size=1, vocab_size=2, steps=2, seed=3)
    features = [[-1.0], [1.0], [2.0], [3.0]]
    predictions = [[head.predict_token(row, step=s) for s in range(2)] for row in features]
    targets = [row[:] for row in predictions]
    targets[1][0] = 1 - targets[1][0]
    targets[2][1] = 1 - targets[2][1]
    stats = greedy_acceptance_stats(head, features, targets)
    assert list(stats.reached_counts) == [4, 3]
    assert list(stats.accepted_counts) == [3, 2]
    assert list(stats.conditional_rates) == pytest.approx([0.75, 2 / 3])


def test_greedy_acceptance_marks_unreached_heads_as_undefined():
    head = DraftHead.initialize(feature_size=1, vocab_size=2, steps=2, seed=3)
    features = [[-1.0], [1.0]]
    targets = [[1 - head.predict_token(row, step=0), 0] for row in features]
    stats = greedy_acceptance_stats(head, features, targets)
    assert list(stats.reached_counts) == [2, 0]
    assert list(stats.accepted_counts) == [0, 0]
    assert list(stats.conditional_rates) == [0.0, None]


def test_training_learns_bias_with_zero_features():
    head, report = train_draft_head(
        [[0.0], [0.0]], [[1], [1]], vocab_size=2,
        epochs=40, learning_rate=0.3, l2=0.01, seed=2,
    )
    assert head.predict_token([0.0], step=0) == 1
    assert report.final_loss < report.initial_loss


@pytest.mark.parametrize(
    "features,targets,changes",
    [([], [], {}), ([[1.0], [2.0]], [[0]], {}),
     ([[1.0], [2.0, 3.0]], [[0], [1]], {}),
     ([[1.0]], [[0, 1], [1]], {}), ([[1.0]], [[2]], {}),
     ([[1.0]], [[0.5]], {}), ([[float("nan")]], [[0]], {}),
     ([[1.0]], [[0]], {"epochs": 0}),
     ([[1.0]], [[0]], {"learning_rate": 0.0}),
     ([[1.0]], [[0]], {"l2": -0.1})],
)
def test_training_rejects_invalid_shapes_labels_and_hyperparameters(features, targets, changes):
    args = dict(vocab_size=2, epochs=3, learning_rate=0.1)
    args.update(changes)
    with pytest.raises(ValueError):
        train_draft_head(features, targets, **args)


def test_cli_train_writes_external_tmp_output_and_rejects_linked_dir(tmp_path, capsys):
    rows_file = tmp_path / "rows.jsonl"
    rows_file.write_text(
        '{"features": [-1.0], "targets": [0, 1]}\n{"features": [1.0], "targets": [1, 0]}\n',
        encoding="utf-8",
    )
    out_file = tmp_path / "nested" / "head.json"
    assert main(["train", "--data", str(rows_file), "--vocab-size", "2", "--epochs", "10", "--output", str(out_file)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["output"] == str(out_file)
    restored = DraftHead.from_dict(json.loads(out_file.read_text(encoding="utf-8")))
    assert (restored.feature_size, restored.vocab_size, restored.steps) == (1, 2, 2)

    target_dir = tmp_path / "real_dir"
    target_dir.mkdir()
    linked_dir = tmp_path / "linked_dir"
    if os.name == "nt":
        proc = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(linked_dir), str(target_dir)],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            pytest.skip(f"directory junctions unavailable: {proc.stderr.strip()}")
    else:
        try:
            os.symlink(target_dir, linked_dir, target_is_directory=True)
        except OSError as exc:
            pytest.skip(f"directory symlinks unavailable: {type(exc).__name__}")
    with pytest.raises(SystemExit) as exc_info:
        main(["train", "--data", str(rows_file), "--vocab-size", "2", "--epochs", "2", "--output", str(linked_dir / "head.json")])
    assert exc_info.value.code == 2

    linked_rows = linked_dir / "rows.jsonl"
    (target_dir / "rows.jsonl").write_text(rows_file.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(SystemExit) as exc_data:
        main(["train", "--data", str(linked_rows), "--vocab-size", "2", "--epochs", "2"])
    assert exc_data.value.code == 2


@pytest.mark.parametrize(
    "raw_prefix",
    [
        "\\" * 2 + "example-host\\share\\",
        "//example-host/share/",
        "\\/example-host\\share\\",
        "/\\example-host/share/",
        "\\" * 2 + "?\\UNC\\example-host\\share\\",
        "\\" * 2 + ".\\PIPE\\",
        "\\??\\UNC\\example-host\\share\\",
    ],
)
def test_cli_train_lexically_rejects_unc_and_device_paths_without_fs_probes(tmp_path, monkeypatch, raw_prefix):
    rows_file = tmp_path / "rows.jsonl"
    rows_file.write_text('{"features": [-1.0], "targets": [0]}\n', encoding="utf-8")

    with monkeypatch.context() as mp:
        for attr in ("is_symlink", "lstat", "stat", "mkdir", "open"):
            mp.setattr(Path, attr, lambda *a, **k: pytest.fail(f"unexpected Path.{attr} probe"))
        if hasattr(Path, "is_junction"):
            mp.setattr(Path, "is_junction", lambda *a, **k: pytest.fail("unexpected Path.is_junction probe"))
        with pytest.raises(SystemExit) as exc_in:
            main(["train", "--data", raw_prefix + "rows.jsonl", "--vocab-size", "2", "--epochs", "1"])
        assert exc_in.value.code == 2
        with pytest.raises(SystemExit) as exc_out:
            main([
                "train", "--data", str(rows_file), "--vocab-size", "2", "--epochs", "1",
                "--output", raw_prefix + "head.json",
            ])
        assert exc_out.value.code == 2

