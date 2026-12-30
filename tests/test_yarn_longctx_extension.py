"""CPU-only YaRN reference checks and synthetic NIAH fixture checks.

Frequency expectations follow the truncated correction range and linear ramp in
https://github.com/huggingface/transformers/blob/main/src/transformers/modeling_rope_utils.py
(`_compute_yarn_parameters`). GGUF key names follow Keys.Rope in
https://github.com/ggml-org/llama.cpp/blob/master/gguf-py/gguf/constants.py.
These tests do not load a checkpoint or establish trained model quality.
"""

from dataclasses import FrozenInstanceError
import math
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.longctx.yarn_longctx_extension import (
    YarnConfig,
    evaluate_niah,
    make_needle_case,
    oracle_retrieve,
)


def test_default_configuration_and_correction_boundaries():
    config = YarnConfig()
    assert config.original_context_length == 16384
    assert config.target_context_length == 65536
    assert config.head_dim == 128
    assert config.factor == 4.0
    # Raw bounds are 30.5774414818834 and 54.6598411350019.
    assert config.correction_bounds() == (30, 55)


@pytest.mark.parametrize("target,factor", [(32768, 2.0), (65536, 4.0), (131072, 8.0)])
@pytest.mark.parametrize("pair", [0, 30, 31, 42, 55, 63])
def test_frequency_ramp_at_independent_piecewise_golden_points(target, factor, pair):
    frequencies = YarnConfig(target_context_length=target).inverse_frequencies()
    original = 10000.0 ** (-pair / 64.0)
    # Independent piecewise form: high frequencies unchanged, low frequencies
    # fully interpolated, and a 25-pair transition between the two regimes.
    if pair <= 30:
        expected = original
    elif pair >= 55:
        expected = original / factor
    else:
        interpolation = (pair - 30) / 25.0
        expected = original * (1.0 - interpolation + interpolation / factor)
    assert len(frequencies) == 64
    assert frequencies[pair] == pytest.approx(expected, rel=2e-14, abs=0.0)


def test_entire_frequency_vector_is_positive_ordered_and_within_scaling_limits():
    frequencies = YarnConfig().inverse_frequencies()
    assert all(math.isfinite(value) and value > 0.0 for value in frequencies)
    assert all(left > right for left, right in zip(frequencies, frequencies[1:]))
    for pair, value in enumerate(frequencies):
        original = 10000.0 ** (-pair / 64.0)
        assert original / 4.0 <= value <= original


def test_factor_one_preserves_plain_rope_and_attention_scale():
    config = YarnConfig(target_context_length=16384)
    assert config.factor == 1.0
    assert config.inverse_frequencies() == pytest.approx(
        tuple(10000.0 ** (-pair / 64.0) for pair in range(64)), rel=2e-14
    )
    assert config.magnitude_scale() == 1.0
    assert config.attention_scale_for_unit_rope() == pytest.approx(1.0 / math.sqrt(128))


@pytest.mark.parametrize("target", [32768, 65536, 131072])
def test_mscale_changes_attention_logits_by_square_of_rotary_amplitude(target):
    config = YarnConfig(target_context_length=target)
    magnitude = 1.0 + 0.1 * math.log(target / 16384)
    assert config.magnitude_scale() == pytest.approx(magnitude, rel=1e-15)
    # Both Q and K receive the amplitude. The softmax logit multiplier is m^2,
    # and must not be confused with m or with the reciprocal temperature.
    assert config.attention_scale_for_unit_rope() == pytest.approx(
        magnitude * magnitude / math.sqrt(128), rel=1e-15
    )


def test_mscale_coefficient_zero_disables_magnitude_scaling_only():
    config = YarnConfig(mscale_coeff=0.0)
    assert config.magnitude_scale() == 1.0
    assert config.attention_scale_for_unit_rope() == pytest.approx(1 / math.sqrt(128))
    assert config.inverse_frequencies()[63] == pytest.approx(10000 ** (-63 / 64) / 4)


def test_nondefault_head_dimension_and_theta_are_used():
    config = YarnConfig(head_dim=64, rope_theta=100000.0)
    frequencies = config.inverse_frequencies()
    assert len(frequencies) == 32
    assert frequencies[0] == 1.0
    assert config.attention_scale_for_unit_rope() == pytest.approx(
        (1 + 0.1 * math.log(4)) ** 2 / 8
    )
    assert frequencies != YarnConfig(head_dim=64).inverse_frequencies()


def test_untruncated_correction_boundaries_preserve_fractional_dimensions():
    low, high = YarnConfig(truncate=False).correction_bounds()
    assert low == pytest.approx(30.5774414818834, rel=1e-14)
    assert high == pytest.approx(54.6598411350019, rel=1e-14)


def test_configuration_is_immutable():
    with pytest.raises(FrozenInstanceError):
        YarnConfig().target_context_length = 131072


@pytest.mark.parametrize(
    "override",
    [
        {"head_dim": 0},
        {"head_dim": 127},
        {"original_context_length": 0},
        {"target_context_length": 8192},
        {"rope_theta": 1.0},
        {"rope_theta": 0.0},
        {"rope_theta": math.inf},
        {"rope_theta": math.nan},
        {"beta_fast": 0.0},
        {"beta_slow": 0.0},
        {"beta_fast": 1.0, "beta_slow": 2.0},
        {"beta_fast": 1.0, "beta_slow": 1.0},
        {"beta_fast": math.inf},
        {"mscale_coeff": -1.0},
        {"mscale_coeff": math.nan},
    ],
)
def test_invalid_configuration_is_rejected(override):
    with pytest.raises((ValueError, TypeError)):
        YarnConfig(**override)


def test_hf_scaling_dictionary_contains_explicit_original_context_and_amplitude():
    assert YarnConfig().rope_scaling_dict() == {
        "rope_type": "yarn",
        "factor": 4.0,
        "original_max_position_embeddings": 16384,
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "attention_factor": 1 + 0.1 * math.log(4),
        "truncate": True,
    }


@pytest.mark.parametrize("arch", ["glm4moe", "qwen3"])
def test_exact_gguf_metadata_keys_and_values(arch):
    config = YarnConfig()
    assert config.gguf_scaling_metadata(arch) == {
        f"{arch}.rope.scaling.type": "yarn",
        f"{arch}.rope.scaling.factor": 4.0,
        f"{arch}.rope.scaling.original_context_length": 16384,
        f"{arch}.rope.scaling.finetuned": False,
        f"{arch}.rope.scaling.yarn_truncate": True,
        f"{arch}.rope.scaling.yarn_ext_factor": 1.0,
        f"{arch}.rope.scaling.yarn_attn_factor": 1 + 0.1 * math.log(4),
        f"{arch}.rope.scaling.yarn_beta_fast": 32.0,
        f"{arch}.rope.scaling.yarn_beta_slow": 1.0,
    }


def test_gguf_default_architecture_matches_existing_moe_exporter():
    assert YarnConfig().gguf_scaling_metadata() == YarnConfig().gguf_scaling_metadata("glm4moe")


def test_gguf_preserves_finetuning_status_and_128k_factor():
    metadata = YarnConfig(target_context_length=131072, finetuned=True).gguf_scaling_metadata()
    assert metadata["glm4moe.rope.scaling.factor"] == 8.0
    assert metadata["glm4moe.rope.scaling.original_context_length"] == 16384
    assert metadata["glm4moe.rope.scaling.finetuned"] is True


@pytest.mark.parametrize("coefficient", [0.0, 0.5, 2.0])
def test_gguf_rejects_mscale_coefficients_runtime_cannot_preserve(coefficient):
    # The reference configurator supports custom math, but the current GGUF
    # runtime recomputes default YaRN mscale. Export must refuse that mismatch.
    with pytest.raises(ValueError):
        YarnConfig(mscale_coeff=coefficient).gguf_scaling_metadata()


@pytest.mark.parametrize("arch", ["", "bad.name", "bad/name", "has space"])
def test_invalid_gguf_architecture_is_rejected(arch):
    with pytest.raises((ValueError, TypeError)):
        YarnConfig().gguf_scaling_metadata(arch)


@pytest.mark.parametrize("length", [32768, 65536])
@pytest.mark.parametrize("depth", [0.0, 0.1, 0.5, 0.9, 1.0])
def test_niah_has_exact_context_length_and_retrievable_needle_at_depth(length, depth):
    case = make_needle_case(length, depth, seed=17)
    assert case.context_length == length
    assert case.depth == depth
    assert len(case.tokens) == length
    assert case.needle_position == round(depth * (length - 6))
    assert case.tokens[case.needle_position + 1] == case.key_token
    assert case.tokens[case.needle_position + 2] == case.answer_token
    assert case.tokens[-1] == case.key_token
    assert case.needle_position + 4 <= length - 2
    assert oracle_retrieve(case.tokens) == case.answer_token


def test_niah_generation_is_deterministic_and_seed_changes_haystack():
    first = make_needle_case(32768, 0.5, seed=7)
    assert first == make_needle_case(32768, 0.5, seed=7)
    assert first.tokens != make_needle_case(32768, 0.5, seed=8).tokens


@pytest.mark.parametrize("length,depth", [(5, 0.5), (0, 0.5), (32, -0.1), (32, 1.1), (32, math.nan)])
def test_invalid_niah_fixture_is_rejected(length, depth):
    with pytest.raises((ValueError, TypeError)):
        make_needle_case(length, depth)


def test_smallest_niah_context_contains_complete_needle_and_query():
    case = make_needle_case(6, 1.0)
    assert case.needle_position == 0
    assert len(case.tokens) == 6
    assert oracle_retrieve(case.tokens) == case.answer_token


def test_oracle_reads_context_instead_of_case_answer_field():
    case = make_needle_case(32768, 0.5)
    changed_tokens = list(case.tokens)
    changed_tokens[case.needle_position + 2] = case.answer_token + 1
    assert oracle_retrieve(tuple(changed_tokens)) == case.answer_token + 1


def test_default_32k_64k_evaluation_grid_reports_all_synthetic_oracle_results():
    results = evaluate_niah(YarnConfig(), oracle_retrieve)
    assert len(results) == 6
    assert {(result.context_length, result.depth) for result in results} == {
        (length, depth) for length in (32768, 65536) for depth in (0.1, 0.5, 0.9)
    }
    assert all(result.correct and result.actual == result.expected for result in results)


def test_default_niah_grid_uses_distinct_answers_and_defeats_constant_predictor():
    oracle_results = evaluate_niah(YarnConfig(), oracle_retrieve)
    assert len({result.expected for result in oracle_results}) == len(oracle_results)
    assert [result.expected for result in oracle_results] != list(
        range(200, 200 + len(oracle_results))
    )
    constant_answer = oracle_results[0].expected
    constant_results = evaluate_niah(YarnConfig(), lambda tokens: constant_answer)
    assert [result.expected for result in constant_results] == [
        result.expected for result in oracle_results
    ]
    assert sum(result.correct for result in constant_results) == 1


def test_evaluation_predictor_receives_only_token_ids_without_answer_annotations():
    observed = []

    def predict(tokens):
        assert type(tokens) is tuple
        assert all(type(token) is int for token in tokens)
        assert not hasattr(tokens, "answer_token")
        assert not hasattr(tokens, "needle_position")
        observed.append(len(tokens))
        return oracle_retrieve(tokens)

    results = evaluate_niah(YarnConfig(), predict, depths=(0.5,))
    assert observed == [32768, 65536]
    assert all(result.correct for result in results)


def test_evaluation_records_wrong_predictions_as_failures():
    results = evaluate_niah(YarnConfig(), lambda case: -1, depths=(0.5,))
    assert len(results) == 2
    assert all(result.actual == -1 and result.correct is False for result in results)


def test_evaluation_records_missing_predictions_as_failures():
    results = evaluate_niah(YarnConfig(), lambda case: None, context_lengths=(32768,), depths=(0.5,))
    assert len(results) == 1
    assert results[0].actual is None
    assert results[0].correct is False


def test_evaluation_rejects_context_beyond_configured_target():
    with pytest.raises(ValueError):
        evaluate_niah(YarnConfig(), oracle_retrieve, context_lengths=(131072,))


def test_128k_extension_supports_explicit_128k_synthetic_case():
    results = evaluate_niah(
        YarnConfig(target_context_length=131072),
        oracle_retrieve,
        context_lengths=(131072,),
        depths=(1.0,),
    )
    assert len(results) == 1
    assert results[0].context_length == 131072
    assert results[0].correct is True
