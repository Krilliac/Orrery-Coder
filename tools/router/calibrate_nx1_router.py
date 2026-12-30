"""CPU-only N-expert ridge router initializer and auxiliary-loss-free balancer.

This module operates on captured router activations, not model checkpoints.  It
extends the balanced second-choice ridge fit used by the 8-expert phase-2 run to
arbitrary expert counts (including 8, 16, and 32).  Bias updates mirror the
selection-only routing bias in Orrery: the bias chooses experts, while mixture
weights come from the original, unshifted affinities.

Use a representative, equally sized set of labelled activations for every
expert.  Apply the resulting ``weight`` to a router with shape [N, hidden_dim].
The balancer's ``step`` belongs at an accepted optimizer-step boundary, after
all routed batches for that step have called ``route(..., observe=True)``.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

# Set before importing torch, even when this module is used from a new process.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import torch


@dataclass(frozen=True)
class RidgeRouterFit:
    """In-memory fit and checks; ``weight`` is [experts, hidden_dim]."""

    weight: torch.Tensor
    targets: torch.Tensor
    ridge_lambda: float
    sinkhorn_iterations: int
    marginal_error: float
    used_dual: bool


def _positive_finite(value: float, name: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return result


def _expert_count(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 2:
        raise ValueError("num_experts must be an integer >= 2")
    return value


@torch.no_grad()
def fit_balanced_ridge_router(
    features: torch.Tensor,
    labels: torch.Tensor,
    num_experts: int,
    *,
    smoothing: float = 0.02,
    ridge_scale: float = 0.02,
    primary_mass: float = 0.70,
    similarity_scale: float = 4.0,
    max_iterations: int = 1000,
    tolerance: float = 1e-8,
) -> RidgeRouterFit:
    """Fit a weight-only router to balanced top-2 teacher probabilities.

    ``features`` has shape [rows, hidden_dim], and ``labels`` contains the
    fixed primary expert for each row.  Labels must contain the same number of
    rows for every expert, at least two each.  A Sinkhorn projection balances
    the off-diagonal secondary mass, so every expert gets equal target mass.
    Smoothed log targets are centered per row and fit with Tikhonov ridge.  The
    smaller of the primal and dual linear systems is solved in float64.

    This is a weight initializer; it does not read or write model weight files.
    """
    n = _expert_count(num_experts)
    if not isinstance(features, torch.Tensor) or not isinstance(labels, torch.Tensor):
        raise TypeError("features and labels must be torch tensors")
    if features.device.type != "cpu" or labels.device.type != "cpu":
        raise ValueError("features and labels must be on CPU")
    if features.ndim != 2 or not torch.is_floating_point(features):
        raise ValueError("features must be a floating [rows, hidden_dim] tensor")
    rows, width = features.shape
    if rows == 0 or width == 0 or labels.shape != (rows,):
        raise ValueError("nonempty features and one label per row are required")
    if labels.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise ValueError("labels must have integer dtype")
    if not bool(torch.isfinite(features).all()):
        raise ValueError("features must be finite")
    if bool(((labels < 0) | (labels >= n)).any()):
        raise ValueError("labels must lie in [0, num_experts)")
    counts = torch.bincount(labels.to(torch.int64), minlength=n)
    if int(counts.min()) < 2 or int(counts.min()) != int(counts.max()):
        raise ValueError("supply equal numbers of rows per expert, at least two")
    if not (0.0 < float(smoothing) < 1.0) or not math.isfinite(float(smoothing)):
        raise ValueError("smoothing must lie in (0, 1)")
    ridge_scale = _positive_finite(ridge_scale, "ridge_scale")
    if not (0.0 < float(primary_mass) < 1.0) or not math.isfinite(float(primary_mass)):
        raise ValueError("primary_mass must lie in (0, 1)")
    if not math.isfinite(float(similarity_scale)) or float(similarity_scale) < 0.0:
        raise ValueError("similarity_scale must be finite and nonnegative")
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer")
    tolerance = _positive_finite(tolerance, "tolerance")

    x = features.to(torch.float64)
    energy = x.square().sum()
    ridge_lambda = float(ridge_scale * energy / width)
    if not math.isfinite(ridge_lambda) or ridge_lambda <= 0.0:
        raise ValueError("features have zero or nonfinite energy")

    label_ids = labels.to(torch.int64)
    centers = torch.stack([x[label_ids == expert].mean(dim=0) for expert in range(n)])
    x_unit = x / x.norm(dim=1, keepdim=True).clamp_min(1e-12)
    center_unit = centers / centers.norm(dim=1, keepdim=True).clamp_min(1e-12)
    scores = float(similarity_scale) * (x_unit @ center_unit.T)
    scores.scatter_(1, label_ids[:, None], -math.inf)
    row_max = scores.max(dim=1, keepdim=True).values
    kernel = torch.exp(scores - row_max)
    kernel.scatter_(1, label_ids[:, None], 0.0)
    target_column = rows / n
    marginal_error = math.inf
    for iteration in range(1, max_iterations + 1):
        row_sum = kernel.sum(dim=1, keepdim=True)
        if bool((row_sum <= 0.0).any()):
            raise ValueError("balanced second-choice projection did not converge")
        kernel /= row_sum
        col_sum = kernel.sum(dim=0, keepdim=True)
        if bool((col_sum <= 0.0).any()):
            raise ValueError("balanced second-choice projection did not converge")
        kernel *= target_column / col_sum
        marginal_error = max(
            float((kernel.sum(dim=1) - 1.0).abs().max()),
            float((kernel.sum(dim=0) - target_column).abs().max()),
        )
        if marginal_error < tolerance:
            break
    else:
        raise ValueError("balanced second-choice projection did not converge")

    targets = (1.0 - float(primary_mass)) * kernel
    targets.scatter_(1, label_ids[:, None], float(primary_mass))
    target_error = max(
        float((targets.sum(dim=1) - 1.0).abs().max()),
        float((targets.sum(dim=0) - target_column).abs().max()),
    )
    if target_error >= tolerance:
        raise RuntimeError("balanced target marginal check failed")

    smoothed = (1.0 - float(smoothing)) * targets + float(smoothing) / n
    log_targets = smoothed.log()
    log_targets -= log_targets.mean(dim=1, keepdim=True)
    used_dual = rows < width
    if used_dual:
        gram = x @ x.T
        gram.diagonal().add_(ridge_lambda)
        solution = x.T @ torch.linalg.solve(gram, log_targets)
    else:
        gram = x.T @ x
        gram.diagonal().add_(ridge_lambda)
        solution = torch.linalg.solve(gram, x.T @ log_targets)
    weight = solution.T.to(torch.float32).contiguous()
    if not bool(torch.isfinite(weight).all()):
        raise RuntimeError("ridge produced nonfinite router weights")
    return RidgeRouterFit(weight, targets, ridge_lambda, iteration, target_error, used_dual)


class AuxLossFreeBalancer:
    """CPU top-k routing with bias feedback and no load-balancing gradient loss.

    Feed nonnegative affinities such as ``softmax(logits)`` or ``sigmoid(logits)``
    into ``route``.  Added bias selects the experts.  Normalized mixture weights
    come only from the original affinities, so their gradient remains available
    for the main task loss.  ``step`` uses normalized dispatch counts over all
    observed top-k slots.  Repeated feedback can correct batch-level collapse;
    no finite-step or per-sequence balance is guaranteed.

    ``mode='sign'`` uses the DeepSeek-V3 direction rule.  ``mode='pi'`` matches
    the bounded proportional-integral variant selected by Orrery phase 2.
    """

    def __init__(
        self,
        num_experts: int,
        top_k: int = 2,
        update_speed: float = 0.0005,
        mode: str = "pi",
    ) -> None:
        self.num_experts = _expert_count(num_experts)
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= num_experts:
            raise ValueError("top_k must be an integer in [1, num_experts]")
        self.top_k = top_k
        self.update_speed = _positive_finite(update_speed, "update_speed")
        if mode not in ("sign", "pi"):
            raise ValueError("mode must be 'sign' or 'pi'")
        self.mode = mode
        self.bias = torch.zeros(num_experts, dtype=torch.float32, device="cpu")
        self.integral = torch.zeros(num_experts, dtype=torch.float32, device="cpu")
        self.load_sum = torch.zeros(num_experts, dtype=torch.float64, device="cpu")
        self.token_count = 0

    def route(
        self,
        affinities: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        *,
        observe: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return top-k indices and normalized *unbiased* selected weights."""
        if not isinstance(affinities, torch.Tensor) or affinities.device.type != "cpu":
            raise ValueError("affinities must be a CPU tensor")
        if affinities.ndim != 2 or affinities.shape[1] != self.num_experts:
            raise ValueError("affinities must have shape [tokens, num_experts]")
        if affinities.shape[0] == 0 or not torch.is_floating_point(affinities):
            raise ValueError("affinities must be a nonempty floating tensor")
        if not bool(torch.isfinite(affinities).all()) or bool((affinities < 0).any()):
            raise ValueError("affinities must be finite and nonnegative")
        work_dtype = torch.float64 if affinities.dtype == torch.float64 else torch.float32
        selected = affinities.to(work_dtype) + self.bias.to(work_dtype)
        indices = selected.topk(self.top_k, dim=-1).indices
        raw = affinities.gather(dim=1, index=indices).to(work_dtype)
        maxima = raw.max(dim=1, keepdim=True).values
        if bool((maxima <= 0).any()):
            raise ValueError("each selected route must have positive raw affinity")
        scaled = raw / maxima
        weights = scaled / scaled.sum(dim=1, keepdim=True)
        if observe:
            self.observe(indices, valid_mask=valid_mask)
        return indices, weights

    @torch.no_grad()
    def observe(self, indices: torch.Tensor, valid_mask: torch.Tensor | None = None) -> None:
        """Accumulate dispatch load; masked padding tokens do not count."""
        if not isinstance(indices, torch.Tensor) or indices.device.type != "cpu":
            raise ValueError("indices must be a CPU tensor")
        if indices.ndim != 2 or indices.shape[1] != self.top_k:
            raise ValueError("indices must have shape [tokens, top_k]")
        if indices.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            raise ValueError("indices must have integer dtype")
        if bool(((indices < 0) | (indices >= self.num_experts)).any()):
            raise ValueError("indices must lie in [0, num_experts)")
        if self.top_k > 1:
            ordered = indices.sort(dim=1).values
            if bool((ordered[:, 1:] == ordered[:, :-1]).any()):
                raise ValueError("each token must use distinct top-k experts")
        if valid_mask is not None:
            if (
                not isinstance(valid_mask, torch.Tensor)
                or valid_mask.device.type != "cpu"
                or valid_mask.dtype != torch.bool
                or valid_mask.shape != (indices.shape[0],)
            ):
                raise ValueError("valid_mask must be a CPU boolean [tokens] tensor")
            indices = indices[valid_mask]
        count = int(indices.shape[0])
        if count:
            dispatches = torch.bincount(indices.reshape(-1).to(torch.int64), minlength=self.num_experts)
            self.load_sum.add_(dispatches.to(torch.float64) / self.top_k)
            self.token_count += count

    def load_fractions(self) -> torch.Tensor:
        """Return current per-expert dispatch frequency, summing to one."""
        if self.token_count == 0:
            raise ValueError("no observed tokens")
        return self.load_sum / self.token_count

    @torch.no_grad()
    def step(self) -> bool:
        """Update bias once per accepted optimizer step; return False if empty."""
        if self.token_count == 0:
            return False
        fractions = self.load_fractions().to(torch.float32)
        target = 1.0 / self.num_experts
        if self.mode == "sign":
            delta = self.update_speed * torch.sign(target - fractions)
        else:
            error = (target - fractions) / target
            self.integral.mul_(0.9).add_(error).clamp_(-5.0, 5.0)
            delta = (self.update_speed * (error + 0.25 * self.integral)).clamp(
                -2.0 * self.update_speed, 2.0 * self.update_speed
            )
            delta -= delta.mean()
        self.bias.add_(delta)
        self.bias.sub_(self.bias.mean())
        self.load_sum.zero_()
        self.token_count = 0
        return True
