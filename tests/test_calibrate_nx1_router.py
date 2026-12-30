"""Synthetic CPU checks for the N-expert initializer and discrete bias controller.

No checkpoint files, model implementations, CUDA APIs, or external data are used.
The bias/weight separation and sign rule follow DeepSeek-V3 section 2.1.2;
the PI rule follows Orrery's existing update_router_bias_ implementation.
"""

import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.router.calibrate_nx1_router import AuxLossFreeBalancer, fit_balanced_ridge_router


@pytest.fixture(scope="module", autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def domain_features(n, wide=False):
    """Linearly separable specialist domains, with deliberately singular columns."""
    labels = torch.arange(n, dtype=torch.long).repeat_interleave(4)
    x = torch.nn.functional.one_hot(labels, num_classes=n).to(torch.float64)
    if wide:
        x = torch.cat((x, torch.zeros((len(labels), 5 * n), dtype=x.dtype)), dim=1)
    return x, labels


@pytest.mark.parametrize("n", [8, 16, 32])
@pytest.mark.parametrize("wide", [False, True], ids=["primal", "dual"])
def test_ridge_preserves_specialists_and_balances_targets(n, wide):
    x, labels = domain_features(n, wide)
    original = x.clone()
    result = fit_balanced_ridge_router(x, labels, n)
    assert result.weight.shape == (n, x.shape[1])
    assert result.weight.dtype == torch.float32
    assert result.weight.device.type == "cpu"
    assert result.targets.dtype == torch.float64
    assert result.targets.shape == (len(x), n)
    assert torch.isfinite(result.weight).all()
    assert torch.isfinite(result.targets).all()
    assert (result.targets >= 0).all()
    torch.testing.assert_close(result.targets.sum(1), torch.ones(len(x), dtype=torch.float64), atol=1e-8, rtol=0)
    torch.testing.assert_close(result.targets.sum(0), torch.full((n,), len(x) / n, dtype=torch.float64), atol=1e-8, rtol=0)
    torch.testing.assert_close(result.targets[torch.arange(len(x)), labels], torch.full((len(x),), 0.7, dtype=torch.float64), atol=1e-12, rtol=0)
    assert result.marginal_error <= 1e-8
    assert 1 <= result.sinkhorn_iterations <= 1000
    assert result.used_dual is wide
    assert result.ridge_lambda > 0
    prediction = (x.float() @ result.weight.T).argmax(1)
    assert torch.equal(prediction, labels)
    assert (torch.bincount(prediction, minlength=n) > 0).all()
    # A separate point per domain confirms orientation outside repeated fit rows.
    held_out = x[::4].clone() * 0.9
    held_out[:, :n] += 0.01
    assert torch.equal((held_out.float() @ result.weight.T).argmax(1), torch.arange(n))
    torch.testing.assert_close(x, original)


@pytest.mark.parametrize("wide", [False, True])
def test_ridge_matches_direct_regularized_normal_equations(wide):
    x, labels = domain_features(8, wide)
    result = fit_balanced_ridge_router(x, labels, 8, smoothing=0.05, ridge_scale=0.03)
    z = torch.log(0.95 * result.targets + 0.05 / 8)
    z -= z.mean(1, keepdim=True)
    expected_lambda = 0.03 * x.square().sum().item() / x.shape[1]
    gram = x.T @ x + expected_lambda * torch.eye(x.shape[1], dtype=torch.float64)
    expected = torch.linalg.solve(gram, x.T @ z).T.float()
    assert result.ridge_lambda == pytest.approx(expected_lambda)
    torch.testing.assert_close(result.weight, expected, atol=2e-6, rtol=2e-6)


def test_ridge_feature_rescaling_keeps_logits_fixed():
    x, labels = domain_features(8)
    first = fit_balanced_ridge_router(x, labels, 8)
    scaled = fit_balanced_ridge_router(10 * x, labels, 8)
    torch.testing.assert_close(first.weight, 10 * scaled.weight)
    torch.testing.assert_close(first.targets, scaled.targets)


@pytest.mark.parametrize("kwargs", [
    {"smoothing": 0}, {"smoothing": 1}, {"smoothing": float("nan")},
    {"ridge_scale": 0}, {"ridge_scale": -1}, {"ridge_scale": float("inf")},
    {"primary_mass": 0}, {"primary_mass": 1},
    {"max_iterations": 0}, {"tolerance": 0}, {"similarity_scale": float("nan")},
])
def test_ridge_rejects_invalid_hyperparameters(kwargs):
    x, labels = domain_features(8)
    with pytest.raises((ValueError, TypeError)):
        fit_balanced_ridge_router(x, labels, 8, **kwargs)


@pytest.mark.parametrize("case", [
    "missing_expert", "unequal_counts", "one_row_each", "float_labels",
    "negative_label", "high_label", "label_shape", "nan", "inf", "empty", "rank_one",
])
def test_ridge_rejects_invalid_calibration_data(case):
    x, labels = domain_features(8)
    if case == "missing_expert":
        labels[labels == 7] = 6
    elif case == "unequal_counts":
        labels[0] = 1
    elif case == "one_row_each":
        x, labels = x[::4], labels[::4]
    elif case == "float_labels":
        labels = labels.float()
    elif case == "negative_label":
        labels[0] = -1
    elif case == "high_label":
        labels[0] = 8
    elif case == "label_shape":
        labels = labels[:, None]
    elif case in ("nan", "inf"):
        x[0, 0] = float(case)
    elif case == "empty":
        x, labels = x[:0], labels[:0]
    elif case == "rank_one":
        x = x.flatten()
    with pytest.raises((ValueError, TypeError)):
        fit_balanced_ridge_router(x, labels, 8)


@pytest.mark.parametrize("n", [0, 3, 7, 64])
def test_ridge_rejects_incompatible_expert_count_and_labels(n):
    x, labels = domain_features(8)
    with pytest.raises((ValueError, TypeError)):
        fit_balanced_ridge_router(x, labels, n)


def test_general_initializer_also_supports_three_experts():
    x, labels = domain_features(3)
    result = fit_balanced_ridge_router(x, labels, 3)
    assert result.weight.shape == (3, 3)
    assert torch.equal((x.float() @ result.weight.T).argmax(1), labels)


@pytest.mark.parametrize("n", [8, 16, 32])
def test_noisy_nonorthogonal_features_require_iterative_sinkhorn_balance(n):
    generator = torch.Generator(device="cpu").manual_seed(77310 + n)
    labels = torch.arange(n, dtype=torch.long).repeat_interleave(4)
    features = torch.nn.functional.one_hot(labels, num_classes=n).double()
    features += 0.35 * torch.randn(features.shape, generator=generator, dtype=torch.float64)
    result = fit_balanced_ridge_router(features, labels, n)
    assert result.sinkhorn_iterations > 1
    assert result.marginal_error < 1e-8
    torch.testing.assert_close(result.targets.sum(1), torch.ones(len(labels), dtype=torch.float64), atol=1e-8, rtol=0)
    torch.testing.assert_close(result.targets.sum(0), torch.full((n,), len(labels) / n, dtype=torch.float64), atol=1e-8, rtol=0)
    assert torch.isfinite(result.weight).all()


@pytest.mark.parametrize("scale", [1000.0, 5000.0])
def test_large_similarity_scale_avoids_exp_overflow_and_converges(scale):
    x, labels = domain_features(16)
    # Add cyclic neighbour coupling so off-diagonal similarities are positive (~0.45 * scale >> 709.78).
    coupled = x + 0.5 * torch.roll(x, shifts=1, dims=1)
    result = fit_balanced_ridge_router(coupled, labels, 16, similarity_scale=scale)
    assert torch.isfinite(result.targets).all()
    assert torch.isfinite(result.weight).all()
    assert result.marginal_error < 1e-8
    torch.testing.assert_close(result.targets.sum(1), torch.ones(len(labels), dtype=torch.float64), atol=1e-8, rtol=0)
    torch.testing.assert_close(result.targets.sum(0), torch.full((16,), len(labels) / 16, dtype=torch.float64), atol=1e-8, rtol=0)


def test_large_finite_float32_affinities_keep_normalized_weights():
    balancer = AuxLossFreeBalancer(8, top_k=2)
    scores = torch.full((2, 8), 1e38, dtype=torch.float32)
    scores[:, 0] = 3e38
    scores[:, 1] = 2e38
    indices, weights = balancer.route(scores, observe=False)
    selected64 = scores.gather(1, indices).double()
    expected = (selected64 / selected64.sum(1, keepdim=True)).float()
    assert torch.isfinite(weights).all()
    torch.testing.assert_close(weights.sum(1), torch.ones(2))
    torch.testing.assert_close(weights, expected)


def test_balancer_buffers_stay_cpu_under_non_cpu_default_device():
    # Meta allocates no GPU memory and exercises a non-CPU default device.
    with torch.device("meta"):
        balancer = AuxLossFreeBalancer(8)
    for buffer in (balancer.bias, balancer.integral, balancer.load_sum):
        assert buffer.device.type == "cpu"
        assert torch.count_nonzero(buffer) == 0
    balancer.observe(torch.tensor([[0, 1]], dtype=torch.long, device="cpu"))
    assert balancer.step()
    assert balancer.bias.device.type == "cpu"


def test_bias_changes_selection_but_weights_and_gradients_use_raw_affinity():
    scores = torch.tensor([[0.8, 0.6, 0.4, 0.2, 0.1, 0.09, 0.08, 0.07]], requires_grad=True)
    balancer = AuxLossFreeBalancer(8, top_k=2)
    balancer.bias[2] = 1.0
    balancer.bias[3] = 1.0
    indices, weights = balancer.route(scores, observe=False)
    assert set(indices[0].tolist()) == {2, 3}
    selected = scores.gather(1, indices)
    torch.testing.assert_close(weights, selected / selected.sum(1, keepdim=True))
    loss = (weights * torch.tensor([[1.0, 3.0]])).sum()
    actual_gradient = torch.autograd.grad(loss, scores, retain_graph=True)[0]
    expected_loss = ((selected / selected.sum(1, keepdim=True)) * torch.tensor([[1.0, 3.0]])).sum()
    expected_gradient = torch.autograd.grad(expected_loss, scores)[0]
    torch.testing.assert_close(actual_gradient, expected_gradient)
    assert actual_gradient.abs().sum() > 0
    assert torch.count_nonzero(actual_gradient) == 2
    assert not balancer.bias.requires_grad
    assert balancer.token_count == 0


@pytest.mark.parametrize("n", [8, 16, 32])
def test_masked_microbatch_accumulation_conserves_route_mass(n):
    balancer = AuxLossFreeBalancer(n, top_k=2)
    scores = torch.arange(1, n + 1, dtype=torch.float32).repeat(5, 1)
    mask = torch.tensor([True, False, True, True, False])
    indices, _ = balancer.route(scores, valid_mask=mask)
    balancer.observe(indices[:2])
    assert balancer.token_count == 5
    # load_sum uses one token of mass, divided across its K assignments.
    assert balancer.load_sum.sum().item() == pytest.approx(5.0)
    expected_counts = torch.bincount(torch.cat((indices[mask].flatten(), indices[:2].flatten())), minlength=n)
    torch.testing.assert_close(balancer.load_fractions(), expected_counts.double() / 10)
    assert balancer.step()
    assert balancer.token_count == 0
    assert balancer.load_sum.count_nonzero() == 0
    previous = balancer.bias.clone()
    assert not balancer.step()
    torch.testing.assert_close(balancer.bias, previous)


@pytest.mark.parametrize("mode", ["sign", "pi"])
def test_bias_update_corrects_overloaded_experts_and_recenters(mode):
    balancer = AuxLossFreeBalancer(8, top_k=2, update_speed=0.01, mode=mode)
    balancer.observe(torch.tensor([[0, 1]]).repeat(16, 1))
    assert balancer.step()
    assert (balancer.bias[:2] < 0).all()
    assert (balancer.bias[2:] > 0).all()
    assert balancer.bias.mean().item() == pytest.approx(0, abs=2e-9)
    if mode == "sign":
        torch.testing.assert_close(balancer.bias[:2], torch.full((2,), -0.015))
        torch.testing.assert_close(balancer.bias[2:], torch.full((6,), 0.005))
    else:
        torch.testing.assert_close(balancer.integral, torch.tensor([-3.0, -3.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]))


def test_uniform_load_has_no_bias_update():
    balancer = AuxLossFreeBalancer(8, top_k=2, mode="sign")
    first = torch.arange(8)
    indices = torch.stack((first, (first + 1) % 8), dim=1)
    balancer.observe(indices)
    torch.testing.assert_close(balancer.load_fractions(), torch.full((8,), 1 / 8, dtype=torch.float64))
    assert balancer.step()
    assert balancer.bias.count_nonzero() == 0


def test_empty_mask_adds_no_load_or_bias_change():
    balancer = AuxLossFreeBalancer(8)
    balancer.route(torch.ones((4, 8)), valid_mask=torch.zeros(4, dtype=torch.bool))
    assert balancer.token_count == 0
    assert balancer.load_sum.count_nonzero() == 0
    assert not balancer.step()


@pytest.mark.parametrize("n", [8, 16, 32])
@pytest.mark.parametrize("mode", ["sign", "pi"])
def test_feedback_recovers_from_collapsed_routes_over_time(n, mode):
    # Every token initially selects the same two experts; slight variation avoids
    # relying on unspecified torch.topk ordering for equal scores.
    generator = torch.Generator().manual_seed(20261228 + n)
    scores = 0.1 + 0.04 * torch.rand((64, n), generator=generator)
    scores[:, 0] += 0.12
    scores[:, 1] += 0.10
    balancer = AuxLossFreeBalancer(n, top_k=2, update_speed=0.0005, mode=mode)
    initial_indices, _ = balancer.route(scores, observe=False)
    initial_counts = torch.bincount(initial_indices.flatten(), minlength=n).double()
    assert torch.count_nonzero(initial_counts) == 2
    aggregate = torch.zeros(n, dtype=torch.float64)
    for iteration in range(1000):
        indices, weights = balancer.route(scores)
        torch.testing.assert_close(weights.sum(1), torch.ones(64), atol=2e-6, rtol=0)
        if iteration >= 500:
            aggregate += torch.bincount(indices.flatten(), minlength=n)
        assert balancer.step()
    fractions = aggregate / aggregate.sum()
    assert (aggregate > 0).all(), "feedback left a permanently dead expert"
    cv = fractions.std(unbiased=False) / fractions.mean()
    initial_cv = initial_counts.std(unbiased=False) / initial_counts.mean()
    assert cv < 0.15
    assert cv < initial_cv / 5
    assert fractions.max() < 1.5 / n
    assert fractions.min() > 0.5 / n
    assert torch.isfinite(balancer.bias).all()


@pytest.mark.parametrize("kwargs", [
    {"num_experts": 1}, {"num_experts": 8, "top_k": 0},
    {"num_experts": 8, "top_k": 9}, {"num_experts": 8, "update_speed": 0},
    {"num_experts": 8, "update_speed": float("nan")}, {"num_experts": 8, "mode": "bad"},
])
def test_balancer_rejects_invalid_configuration(kwargs):
    with pytest.raises((ValueError, TypeError)):
        AuxLossFreeBalancer(**kwargs)


@pytest.mark.parametrize("case", ["negative", "nan", "wrong_width", "wrong_rank", "bad_mask"])
def test_balancer_rejects_invalid_affinities(case):
    balancer = AuxLossFreeBalancer(8)
    scores = torch.ones((4, 8))
    kwargs = {}
    if case == "negative":
        scores[0, 0] = -1
    elif case == "nan":
        scores[0, 0] = float("nan")
    elif case == "wrong_width":
        scores = scores[:, :7]
    elif case == "wrong_rank":
        scores = scores.flatten()
    elif case == "bad_mask":
        kwargs["valid_mask"] = torch.ones(3, dtype=torch.bool)
    with pytest.raises((ValueError, TypeError)):
        balancer.route(scores, **kwargs)
    assert balancer.token_count == 0


@pytest.mark.parametrize("indices", [
    torch.tensor([[0, 8]]), torch.tensor([[-1, 0]]),
    torch.tensor([[0, 0]]), torch.tensor([[0.0, 1.0]]), torch.tensor([[0]]),
])
def test_balancer_rejects_invalid_observations(indices):
    balancer = AuxLossFreeBalancer(8)
    with pytest.raises((ValueError, TypeError)):
        balancer.observe(indices)
    assert balancer.token_count == 0


@pytest.mark.parametrize("top_k", [1, 8])
def test_top_k_boundaries_keep_normalized_weights_and_conserve_mass(top_k):
    balancer = AuxLossFreeBalancer(8, top_k=top_k, mode="sign")
    scores = torch.arange(1, 9, dtype=torch.float32).repeat(3, 1)
    indices, weights = balancer.route(scores)
    assert indices.shape == weights.shape == (3, top_k)
    torch.testing.assert_close(weights.sum(1), torch.ones(3))
    assert balancer.load_sum.sum().item() == pytest.approx(3)
    assert balancer.token_count == 3
    if top_k == 8:
        torch.testing.assert_close(balancer.load_fractions(), torch.full((8,), 1 / 8, dtype=torch.float64))
        assert balancer.step()
        assert balancer.bias.count_nonzero() == 0
