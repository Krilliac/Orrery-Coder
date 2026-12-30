"""CPU-only mathematical and integration checks for adaptive router ablations.

The probability examples below are explicit distributions, not captured model
outputs. Expected costs follow three bias-free SwiGLU matrices, counting each
multiply/add pair as two FLOPs. No model/checkpoint files are used.
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""

import math
import json
from pathlib import Path
import sys

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.router import adaptive_routing_ablation as harness
from tools.router.adaptive_routing_ablation import (
    calibration_metrics,
    fit_temperature,
    route_fixed,
    route_top_p,
    run_ablation,
    summarize_route,
    synthetic_calibration_case,
)


def logits_for(probabilities):
    return torch.tensor(probabilities, dtype=torch.float32, device="cpu").log()


@pytest.fixture
def lane_path(tmp_path: Path) -> Path:
    """Isolated temporary directory for CLI and JSON score roundtrip checks."""
    return tmp_path


@pytest.mark.parametrize("experts", [8, 16])
@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_fixed_k_selects_exact_prefix_and_source_weight_convention(experts, k):
    logits = torch.arange(experts, dtype=torch.float32).repeat(3, 1)
    decision = route_fixed(logits, k)
    expected = torch.zeros_like(logits, dtype=torch.bool)
    expected[:, -k:] = True
    assert torch.equal(decision.selected, expected)
    assert decision.k_per_token.tolist() == [k] * 3
    assert decision.selected.device.type == "cpu"
    assert torch.all(decision.weights[~expected] == 0)
    if k == 1:
        torch.testing.assert_close(decision.weights[expected], decision.probs[expected])
    else:
        torch.testing.assert_close(decision.weights.sum(-1), torch.ones(3))
        original = decision.probs * expected
        torch.testing.assert_close(decision.weights, original / original.sum(-1, keepdim=True))


@pytest.mark.parametrize("p,expected", [(0.75, [1, 3, 4]), (0.85, [2, 4, 4]), (0.90, [2, 4, 4])])
def test_top_p_smallest_cumulative_prefix_and_cap(p, expected):
    logits = logits_for([
        [.80, .12, .03, .02, .01, .01, .005, .005],
        [.40, .20, .16, .10, .05, .04, .03, .02],
        [.125] * 8,
    ])
    decision = route_top_p(logits, p, min_k=1, max_k=4)
    assert decision.k_per_token.tolist() == expected
    assert decision.selected.sum(-1).tolist() == expected
    assert torch.all(decision.weights[~decision.selected] == 0)
    for row, k in enumerate(expected):
        ordered = decision.probs[row].sort(descending=True).values
        if k < 4:
            assert ordered[:k].sum() >= p - 1e-6
        if k > 1:
            assert ordered[:k - 1].sum() < p + 1e-6
            assert decision.weights[row].sum().item() == pytest.approx(1.0)
        else:
            torch.testing.assert_close(decision.weights[row].sum(), ordered[0])


def test_top_p_threshold_crossing_equality_does_not_add_an_expert():
    decision = route_top_p(logits_for([[.5, .25, .125, .125]]), .75)
    assert decision.k_per_token.tolist() == [2]


def test_top_p_minimum_and_maximum_are_hard_bounds():
    logits = logits_for([[.94, .02, .02, .02], [.25, .25, .25, .25]])
    decision = route_top_p(logits, .90, min_k=2, max_k=3)
    assert decision.k_per_token.tolist() == [2, 3]


def test_tied_probabilities_use_stable_low_index_order():
    logits = torch.zeros((2, 8))
    expected = torch.tensor([[True, True, True, False, False, False, False, False]] * 2)
    assert torch.equal(route_fixed(logits, 3).selected, expected)
    assert torch.equal(route_top_p(logits, .30, max_k=4).selected, expected)


@pytest.mark.parametrize("bad_logits", [
    torch.empty((0, 8)),
    torch.empty((2, 0)),
    torch.zeros(8),
    torch.zeros((1, 2, 8)),
    torch.tensor([[float("nan"), 0.0]]),
    torch.tensor([[float("inf"), 0.0]]),
])
def test_router_rejects_empty_nonmatrix_and_nonfinite_inputs(bad_logits):
    with pytest.raises((ValueError, TypeError)):
        route_fixed(bad_logits, 1)
    with pytest.raises((ValueError, TypeError)):
        route_top_p(bad_logits, .85)


@pytest.mark.parametrize("k", [0, -1, 5, 1.5, True])
def test_fixed_k_rejects_invalid_k(k):
    with pytest.raises((ValueError, TypeError)):
        route_fixed(torch.zeros((2, 4)), k)


@pytest.mark.parametrize("kwargs", [
    {"p": 0.0}, {"p": 1.1}, {"p": float("nan")},
    {"p": .85, "min_k": 0}, {"p": .85, "min_k": 3, "max_k": 2},
    {"p": .85, "max_k": 5}, {"p": .85, "min_k": 1.5},
])
def test_top_p_rejects_invalid_threshold_or_bounds(kwargs):
    with pytest.raises((ValueError, TypeError)):
        route_top_p(torch.zeros((2, 4)), **kwargs)


def test_uniform_assignment_entropy_and_aux_balance_reference():
    logits = torch.eye(4) * 4.0
    summary = summarize_route(route_fixed(logits, 1))
    assert summary["assignment_counts"] == [1, 1, 1, 1]
    assert summary["assignment_shares"] == pytest.approx([.25] * 4)
    assert summary["assignment_entropy_bits"] == pytest.approx(2.0)
    assert summary["assignment_entropy_normalized"] == pytest.approx(1.0)
    assert summary["load_balance_cv"] == pytest.approx(0.0)
    assert summary["aux_balance_proxy"] == pytest.approx(1.0)


def test_collapsed_assignment_entropy_and_cv_reference():
    logits = torch.tensor([[8., 0., 0., 0.]]).repeat(5, 1)
    decision = route_fixed(logits, 1)
    summary = summarize_route(decision)
    assert summary["assignment_counts"] == [5, 0, 0, 0]
    assert summary["assignment_entropy_bits"] == pytest.approx(0.0)
    assert summary["assignment_entropy_normalized"] == pytest.approx(0.0)
    assert summary["load_balance_cv"] == pytest.approx(math.sqrt(3))
    assert summary["aux_balance_proxy"] == pytest.approx(4 * decision.probs[0, 0].item())


def test_dynamic_dispatch_frequency_normalizes_each_token_before_averaging():
    logits = logits_for([[.94, .02, .02, .02], [.40, .30, .20, .10]])
    summary = summarize_route(route_top_p(logits, .75))
    assert summary["total_assignments"] == 4
    assert summary["assignment_counts"] == [2, 1, 1, 0]
    assert summary["assignment_shares"] == pytest.approx([.5, .25, .25, 0])
    assert summary["token_normalized_dispatch_frequency"] == pytest.approx([2 / 3, 1 / 6, 1 / 6, 0])
    assert summary["mean_k"] == pytest.approx(2.0)


def test_swiglu_cost_accounting_counts_routed_and_always_active_shared_ffn():
    decision = route_fixed(torch.tensor([[4., 3., 2., 1.]]).repeat(3, 1), 2)
    summary = summarize_route(decision, hidden_size=5, intermediate_size=7,
                              shared_intermediate_size=3, bytes_per_weight=2)
    cost = summary["cost"]
    # 3 tokens x 2 assignments x (three 5x7 projections x 2 FLOPs).
    assert cost["routed_ffn_flops"] == 1260
    assert cost["shared_ffn_flops"] == 270
    assert cost["total_ffn_flops"] == 1530
    assert cost["routed_weight_bytes"] == 1260
    assert cost["shared_weight_bytes"] == 270
    assert cost["total_weight_bytes"] == 1530


@pytest.mark.parametrize("experts", [8, 16])
def test_default_1b_expert_dimensions_are_analytic_costs_without_expert_allocation(experts):
    # Only a 2xE router tensor is allocated. The 1B expert is arithmetic metadata.
    logits = torch.arange(experts, dtype=torch.float32).repeat(2, 1)
    summary = summarize_route(route_fixed(logits, 2))
    expert_parameters = 3 * 8192 * 40960
    shared_parameters = 3 * 8192 * 10240
    assert expert_parameters == 1_006_632_960
    assert summary["num_experts"] == experts
    assert summary["total_assignments"] == 4
    assert summary["cost"]["routed_ffn_flops"] == 4 * 2 * expert_parameters
    assert summary["cost"]["routed_weight_bytes"] == 4 * 2 * expert_parameters
    assert summary["cost"]["shared_ffn_flops"] == 2 * 2 * shared_parameters
    assert summary["cost"]["total_ffn_flops"] == 8 * expert_parameters + 4 * shared_parameters


def test_cap_below_threshold_is_reported_without_claiming_threshold_met():
    summary = summarize_route(route_top_p(torch.zeros((5, 8)), .90))
    assert summary["mean_k"] == pytest.approx(4)
    assert summary["mean_selected_probability_mass"] == pytest.approx(.5)
    assert summary["capped_below_threshold_tokens"] == 5
    assert summary["threshold_met_fraction"] == pytest.approx(0)


@pytest.fixture
def _assert_device_mode_stack_unchanged():
    # get_default_device() reports CPU even when no DeviceContext exists.
    # set_default_device(previous_cpu) is therefore not an exact restoration:
    # it installs a TorchFunctionMode that can outlive the test and re-enter
    # later Tensor.item/tolist instrumentation. Keep this assertion on the mode
    # stack itself rather than just comparing default devices.
    modes_before = torch.overrides._get_current_function_mode_stack()
    yield
    assert torch.overrides._get_current_function_mode_stack() == modes_before


@pytest.mark.parametrize("policy", ["fixed_one", "fixed_two", "top_p"])
def test_router_summary_uses_cpu_when_global_default_device_is_meta(
    policy, _assert_device_mode_stack_unchanged
):
    logits = logits_for([[.80, .12, .03, .02, .01, .01, .005, .005], [.125] * 8])
    route = {"fixed_one": lambda: route_fixed(logits, 1),
             "fixed_two": lambda: route_fixed(logits, 2),
             "top_p": lambda: route_top_p(logits, .85)}[policy]
    expected = summarize_route(route())
    with torch.device("meta"):
        assert torch.empty(0).device.type == "meta"
        decision = route()
        for tensor in (decision.probs, decision.selected, decision.weights, decision.k_per_token):
            assert tensor.device.type == "cpu"
        assert summarize_route(decision) == expected


def test_synthetic_calibration_pipeline_uses_cpu_under_meta_default_device(
    _assert_device_mode_stack_unchanged,
):
    expected = run_ablation(8, 32, 71)
    with torch.device("meta"):
        assert torch.empty(0).device.type == "meta"
        logits, labels = synthetic_calibration_case(8, 32, 71)
        assert logits.device.type == labels.device.type == "cpu"
        assert run_ablation(8, 32, 71) == expected


def test_calibration_metrics_match_hand_computed_probability_example():
    probs = [[.8, .2], [.6, .4], [.1, .9], [.3, .7]]
    labels = torch.tensor([0, 1, 1, 0], dtype=torch.long)
    metrics = calibration_metrics(logits_for(probs), labels, bins=2)
    assert metrics["accuracy"] == pytest.approx(.5)
    assert metrics["mean_confidence"] == pytest.approx(.75)
    assert metrics["ece"] == pytest.approx(.25)
    assert metrics["nll"] == pytest.approx(-sum(map(math.log, [.8, .4, .9, .3])) / 4)
    assert metrics["brier"] == pytest.approx(.45)


def test_temperature_fit_selects_best_candidate_and_reduces_overconfidence_nll():
    logits = torch.tensor([[8., 0.]]).repeat(8, 1)
    labels = torch.tensor([0, 1] * 4, dtype=torch.long)
    temperature = fit_temperature(logits, labels, candidates=[1., 2., 4.])
    assert temperature == pytest.approx(4.)
    before = calibration_metrics(logits, labels)
    after = calibration_metrics(logits / temperature, labels)
    assert after["nll"] < before["nll"]
    assert after["ece"] < before["ece"]


@pytest.mark.parametrize("labels", [torch.tensor([0]), torch.tensor([0, 4]), torch.tensor([-1, 0])])
def test_calibration_rejects_label_shape_or_range_mismatch(labels):
    with pytest.raises((ValueError, TypeError)):
        calibration_metrics(torch.zeros((2, 4)), labels)


@pytest.mark.parametrize("experts", [8, 16])
def test_synthetic_cases_are_reproducible_cpu_calibration_inputs(experts):
    logits, labels = synthetic_calibration_case(experts, 128, 123)
    repeated_logits, repeated_labels = synthetic_calibration_case(experts, 128, 123)
    assert logits.shape == (128, experts)
    assert labels.shape == (128,)
    assert logits.device.type == labels.device.type == "cpu"
    assert labels.dtype == torch.long
    assert labels.min() >= 0 and labels.max() < experts
    assert torch.isfinite(logits).all()
    assert torch.equal(logits, repeated_logits)
    assert torch.equal(labels, repeated_labels)


@pytest.mark.parametrize("experts", [8, 16])
def test_full_synthetic_ablation_has_seven_policies_and_conserves_assignments(experts):
    result = run_ablation(experts, 128, 123)
    assert result["num_experts"] == experts
    assert result["calibration_tokens"] + result["evaluation_tokens"] == 128
    assert result["calibration_tokens"] > 0 and result["evaluation_tokens"] > 0
    assert math.isfinite(result["temperature"]) and result["temperature"] > 0
    for state in ["policies", "uncalibrated_policies"]:
        rows = result[state]
        assert len(rows) == 7
        assert len({row["name"] for row in rows}) == 7
        for row in rows:
            assert len(row["assignment_counts"]) == experts
            assert sum(row["assignment_counts"]) == row["total_assignments"]
            assert row["mean_k"] == pytest.approx(row["total_assignments"] / row["tokens"])
            assert 1 <= row["mean_k"] <= 4
            assert 0 <= row["assignment_entropy_normalized"] <= 1 + 1e-6
            assert row["cost"]["total_ffn_flops"] == row["cost"]["routed_ffn_flops"] + row["cost"]["shared_ffn_flops"]
            assert 0 < row["ratios_vs_fixed_k4"]["total_ffn_flops"] <= 1


def test_json_score_cli_roundtrip_reports_heldout_ablation(lane_path):
    logits, labels = synthetic_calibration_case(8, 32, 51)
    source = lane_path / ".test_router_scores.json"
    output = lane_path / ".test_router_report.json"
    source.write_text(json.dumps({"cases": [{"name": "exported_scores",
                      "logits": logits.tolist(), "labels": labels.tolist()}]}), encoding="utf-8")
    assert harness.main(["--input-json", str(source), "--output", str(output)]) == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["device"] == "cpu"
    assert report["synthetic_only"] is False
    assert report["input_kind"] == "json_router_scores"
    assert len(report["cases"]) == 1
    case = report["cases"][0]
    assert case["label"] == "exported_scores"
    assert case["calibration_tokens"] == case["evaluation_tokens"] == 16
    assert len(case["policies"]) == len(case["uncalibrated_policies"]) == 7


@pytest.mark.parametrize("case_update", [
    {"logits": [[0., 1., 2., 3.]] * 3, "labels": [0, 1, 2]},
    {"logits": [[0., 1., 2.]] * 4},
    {"logits": [[0., 1., 2., 3.], [0., 1.], [0., 1., 2., 3.], [0., 1., 2., 3.]]},
    {"logits": [[True, 1., 2., 3.]] * 4},
    {"logits": [["0", 1., 2., 3.]] * 4},
    {"logits": [[float("nan"), 1., 2., 3.]] * 4},
    {"labels": [0., 1., 2., 3.]},
    {"labels": [True, 1, 2, 3]},
    {"labels": [-1, 1, 2, 3]},
    {"labels": [0, 1, 2, 4]},
    {"labels": [0, 1]},
])
def test_json_input_rejects_malformed_router_scores(lane_path, case_update):
    case = {"name": "invalid", "logits": [[0., 1., 2., 3.]] * 4, "labels": [0, 1, 2, 3]}
    case.update(case_update)
    source = lane_path / ".test_router_invalid_scores.json"
    source.write_text(json.dumps({"cases": [case]}), encoding="utf-8")
    with pytest.raises(ValueError):
        harness._json_cases(source, 5, 7, 3, 2)


@pytest.mark.parametrize("document", [{}, {"cases": []}, {"cases": [None]}, {"cases": [{"name": "missing"}]}])
def test_json_input_rejects_missing_or_empty_case_schema(lane_path, document):
    source = lane_path / ".test_router_schema.json"
    source.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError):
        harness._json_cases(source, 5, 7, 3, 2)


@pytest.mark.parametrize("suffix", [".pt", ".safetensors", ".gguf"])
def test_weight_file_suffix_is_rejected_before_any_file_access(monkeypatch, suffix):
    def forbidden_access(*args, **kwargs):
        raise AssertionError("file access occurred before suffix rejection")
    monkeypatch.setattr(Path, "stat", forbidden_access)
    monkeypatch.setattr(Path, "open", forbidden_access)
    with pytest.raises(ValueError, match="json"):
        harness._json_cases(Path("does_not_exist" + suffix), 5, 7, 3, 2)


@pytest.mark.parametrize("unc_path", [
    r"\/192.0.2.1\share\scores.json",
    r"/\192.0.2.1/share/scores.json",
    r"\\192.0.2.1\share\scores.json",
    r"//192.0.2.1/share/scores.json",
])
@pytest.mark.parametrize("flag", ["--output", "--input-json"])
def test_mixed_slash_unc_paths_rejected_lexically_without_network_probe(monkeypatch, capsys, unc_path, flag):
    def forbidden_fs(*_args, **_kwargs):
        raise AssertionError("UNC path must be rejected lexically before any filesystem/SMB syscall")

    for attr in ("resolve", "stat", "exists", "is_dir", "open"):
        monkeypatch.setattr(Path, attr, forbidden_fs)

    with pytest.raises(ValueError, match="local file path"):
        harness._json_cases(unc_path, 5, 7, 3, 2)

    cli_args = [flag, unc_path] if flag == "--output" else ["--input-json", unc_path, "--output", "local_out.json"]
    with pytest.raises(SystemExit) as exc:
        harness.main(cli_args)
    assert exc.value.code == 2
    assert "local file path" in capsys.readouterr().err.lower()


def test_main_restores_torch_num_threads_after_success_and_error(lane_path):
    original = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        output = lane_path / "restored_threads_report.json"
        assert harness.main(["--tokens", "16", "--threads", "1", "--output", str(output)]) == 0
        assert torch.get_num_threads() == 2
        with pytest.raises(SystemExit):
            harness.main(["--tokens", "16", "--threads", "1", "--output", str(lane_path)])
        assert torch.get_num_threads() == 2
    finally:
        torch.set_num_threads(original)
