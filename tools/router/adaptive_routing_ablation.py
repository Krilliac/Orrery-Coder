"""CPU-only Phase II router calibration and adaptive routing ablation.

Inputs are deterministic synthetic router scores or exported JSON scores.
No checkpoint, corpus, expert matrix, or accelerator is read or constructed.
Default dimensions describe approximately 1B parameters per analytical SwiGLU
expert (3 * 8192 * 40960 parameters), for 8x1B and 16x1B synthetic scenarios.
These scenarios do not claim an instantiated or evaluated language model. FLOPs count linear MACs as
two operations; bandwidth figures are analytical weight traffic estimates.

Routing follows Orrery's ordinary unbiased router path: FP32 softmax, raw
selected probability for realized k=1, and renormalization for realized k>1.
Ties use stable expert-index order for repeatable CPU experiments. Adaptive
top-p takes the smallest sorted prefix reaching p, clamped to min_k/max_k.
"""

from __future__ import annotations

import os

# Set these before importing torch, even when imported as a library.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path, PureWindowsPath
from typing import Any, Sequence

import torch
import torch.nn.functional as F


DEFAULT_HIDDEN_SIZE = 8192
DEFAULT_INTERMEDIATE_SIZE = 40960
DEFAULT_SHARED_INTERMEDIATE_SIZE = 10240


@dataclass(frozen=True)
class RouteDecision:
    """Own CPU result tensors; inputs are detached, never modified in place.

    Functions have no thread affinity. Each operation allocates O(tokens*experts)
    CPU storage; no model-sized parameters or global random state are used.
    """

    probs: torch.Tensor
    selected: torch.Tensor
    weights: torch.Tensor
    k_per_token: torch.Tensor
    policy: str = "fixed"
    threshold: float | None = None
    requested_max_k: int | None = None

    @property
    def selected_probability_mass(self) -> torch.Tensor:
        return (self.probs * self.selected).sum(dim=1)


def _positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _finite_number(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _validate_logits(logits: torch.Tensor) -> torch.Tensor:
    if not isinstance(logits, torch.Tensor):
        raise ValueError("logits must be a torch.Tensor")
    if logits.device.type != "cpu":
        raise ValueError("logits must already be on CPU")
    if logits.ndim != 2 or min(logits.shape) < 1:
        raise ValueError("logits must have nonempty shape [tokens, experts]")
    if not logits.is_floating_point():
        raise ValueError("logits must have a floating dtype")
    # Cloning protects the returned decision from later caller mutation.
    result = logits.detach().to(dtype=torch.float32).clone()
    if not torch.isfinite(result).all().item():
        raise ValueError("logits must be finite in FP32")
    return result


def _validate_labels(labels: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    if not isinstance(labels, torch.Tensor) or labels.device.type != "cpu":
        raise ValueError("labels must already be a CPU tensor")
    if labels.ndim != 1 or labels.shape[0] != logits.shape[0]:
        raise ValueError("labels must have shape [tokens]")
    if labels.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise ValueError("labels must have an integer dtype")
    if ((labels < 0) | (labels >= logits.shape[1])).any().item():
        raise ValueError("labels must be valid expert indices")
    return labels.detach().to(dtype=torch.int64)


def _make_decision(probs: torch.Tensor, counts: torch.Tensor, policy: str,
                   threshold: float | None = None, max_k: int | None = None) -> RouteDecision:
    indices = torch.argsort(probs, dim=1, descending=True, stable=True)
    sorted_selected = torch.arange(probs.shape[1], device="cpu")[None, :] < counts[:, None]
    selected = torch.zeros_like(probs, dtype=torch.bool)
    selected.scatter_(1, indices, sorted_selected)
    raw_weights = probs * selected
    mass = raw_weights.sum(dim=1, keepdim=True)
    weights = torch.where(counts[:, None] > 1, raw_weights / mass.clamp_min(1e-9), raw_weights)
    return RouteDecision(probs, selected, weights, counts, policy, threshold, max_k)


def route_fixed(logits: torch.Tensor, k: int) -> RouteDecision:
    """Return deterministic top-k decisions without modifying caller tensors."""
    values = _validate_logits(logits)
    _positive_int(k, "k")
    if k > values.shape[1]:
        raise ValueError("k cannot exceed the number of experts")
    probs = F.softmax(values, dim=1)
    counts = torch.full((values.shape[0],), k, dtype=torch.int64, device="cpu")
    return _make_decision(probs, counts, "fixed", max_k=k)


def route_top_p(logits: torch.Tensor, p: float, min_k: int = 1, max_k: int = 4) -> RouteDecision:
    """Select a minimum prefix reaching p; expose any max-k mass shortfall."""
    values = _validate_logits(logits)
    threshold = _finite_number(p, "p")
    if not 0 < threshold <= 1:
        raise ValueError("p must satisfy 0 < p <= 1")
    _positive_int(min_k, "min_k")
    _positive_int(max_k, "max_k")
    if not min_k <= max_k <= values.shape[1]:
        raise ValueError("require min_k <= max_k <= number of experts")
    probs = F.softmax(values, dim=1)
    sorted_probs = torch.sort(probs, dim=1, descending=True, stable=True).values
    cumulative = sorted_probs.cumsum(dim=1)
    counts = ((cumulative < threshold).sum(dim=1) + 1).clamp(min=min_k, max=max_k)
    return _make_decision(probs, counts, "top_p", threshold, max_k)


def calibration_metrics(logits: torch.Tensor, labels: torch.Tensor, bins: int = 10) -> dict[str, float]:
    """Multiclass NLL/Brier and equal-width top-label confidence ECE."""
    values = _validate_logits(logits)
    targets = _validate_labels(labels, values)
    _positive_int(bins, "bins")
    probs = F.softmax(values, dim=1)
    confidence, predictions = probs.max(dim=1)
    correct = (predictions == targets).float()
    bin_ids = (confidence * bins).to(torch.int64).clamp(max=bins - 1)
    ece = 0.0
    for bin_id in range(bins):
        included = bin_ids == bin_id
        count = included.sum().item()
        if count:
            gap = abs(confidence[included].mean().item() - correct[included].mean().item())
            ece += count / values.shape[0] * gap
    target_probs = F.one_hot(targets, num_classes=values.shape[1]).float()
    return {
        "ece": float(ece),
        "nll": F.cross_entropy(values, targets).item(),
        "brier": ((probs - target_probs).square().sum(dim=1)).mean().item(),
        "accuracy": correct.mean().item(),
        "mean_confidence": confidence.mean().item(),
    }


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor,
                    candidates: Sequence[float] | None = None) -> float:
    """Fit a scalar temperature by finite CPU grid search on calibration data.

    The default grid covers [0.25, 4], explicitly includes 1 and 2, and uses NLL.
    Caller-provided candidates are respected exactly after validation.
    """
    values = _validate_logits(logits)
    targets = _validate_labels(labels, values)
    grid = list(candidates) if candidates is not None else (
        [math.exp(math.log(0.25) + index * math.log(16) / 80) for index in range(81)] + [1.0, 2.0]
    )
    if not grid:
        raise ValueError("temperature candidates cannot be empty")
    grid = sorted(set(_finite_number(candidate, "temperature") for candidate in grid))
    if any(candidate <= 0 for candidate in grid):
        raise ValueError("temperature candidates must be positive")
    return min(grid, key=lambda temperature: F.cross_entropy(values / temperature, targets).item())


def synthetic_calibration_case(num_experts: int, n_tokens: int, seed: int,
                               logit_scale: float = 2.0,
                               expert0_bias: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample labels from latent probabilities, then miscalibrate observed logits.

    A positive expert0_bias is a deliberate router error absent from the label
    distribution. A scalar temperature cannot generally undo that bias.
    """
    _positive_int(num_experts, "num_experts")
    _positive_int(n_tokens, "n_tokens")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    scale = _finite_number(logit_scale, "logit_scale")
    bias = _finite_number(expert0_bias, "expert0_bias")
    if scale <= 0:
        raise ValueError("logit_scale must be positive")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    latent_logits = torch.randn(n_tokens, num_experts, generator=generator, device="cpu")
    labels = torch.multinomial(F.softmax(latent_logits, dim=1), 1, generator=generator).squeeze(1)
    observed = latent_logits * scale
    observed[:, 0] += bias
    if not torch.isfinite(observed).all().item():
        raise ValueError("synthetic parameters overflowed FP32")
    return observed, labels


def summarize_route(decision: RouteDecision, hidden_size: int = DEFAULT_HIDDEN_SIZE,
                    intermediate_size: int = DEFAULT_INTERMEDIATE_SIZE,
                    shared_intermediate_size: int = DEFAULT_SHARED_INTERMEDIATE_SIZE,
                    bytes_per_weight: int = 2) -> dict[str, Any]:
    """Compute load metrics and analytical active SwiGLU work from CPU decisions.

    Weight traffic is a no-reuse estimate per expert invocation. Also report the
    batch-unique weight footprint, which allows perfect within-batch reuse.
    Neither number is a hardware bandwidth measurement. Activation traffic,
    router projection, attention, elementwise operations, and training are excluded.
    """
    for name, value in (("hidden_size", hidden_size), ("intermediate_size", intermediate_size),
                        ("shared_intermediate_size", shared_intermediate_size),
                        ("bytes_per_weight", bytes_per_weight)):
        _positive_int(value, name)
    if not isinstance(decision, RouteDecision):
        raise ValueError("decision must be a RouteDecision")
    probs = decision.probs
    if probs.device.type != "cpu" or decision.selected.device.type != "cpu":
        raise ValueError("route decisions must be on CPU")
    n_tokens, n_experts = probs.shape
    counts = decision.selected.sum(dim=0).to(torch.float64)
    assignments = int(counts.sum().item())
    shares = counts / assignments
    nonzero = shares > 0
    entropy = -(shares[nonzero] * shares[nonzero].log2()).sum().item()
    normalized_entropy = entropy / math.log2(n_experts) if n_experts > 1 else 1.0
    frequency = (decision.selected.to(torch.float64) / decision.k_per_token[:, None]).mean(dim=0)
    mean_probs = probs.to(torch.float64).mean(dim=0)
    routed_parameters = 3 * hidden_size * intermediate_size
    shared_parameters = 3 * hidden_size * shared_intermediate_size
    cost = {
        "routed_expert_parameters": routed_parameters,
        "shared_expert_parameters": shared_parameters,
        "routed_ffn_flops": 2 * routed_parameters * assignments,
        "shared_ffn_flops": 2 * shared_parameters * n_tokens,
        "routed_weight_bytes": routed_parameters * bytes_per_weight * assignments,
        "shared_weight_bytes": shared_parameters * bytes_per_weight * n_tokens,
        "batch_unique_routed_weight_bytes": routed_parameters * bytes_per_weight * int(nonzero.sum().item()),
        "batch_unique_shared_weight_bytes": shared_parameters * bytes_per_weight,
    }
    cost["total_ffn_flops"] = cost["routed_ffn_flops"] + cost["shared_ffn_flops"]
    cost["total_weight_bytes"] = cost["routed_weight_bytes"] + cost["shared_weight_bytes"]
    for key in ("routed_ffn_flops", "shared_ffn_flops", "total_ffn_flops",
                "routed_weight_bytes", "shared_weight_bytes", "total_weight_bytes"):
        cost[f"{key}_per_token"] = cost[key] / n_tokens
    mass = decision.selected_probability_mass
    below = mass + 1e-7 < decision.threshold if decision.threshold is not None else torch.zeros(n_tokens, dtype=torch.bool, device="cpu")
    capped = below & (decision.k_per_token == decision.requested_max_k) if decision.threshold is not None else below
    return {
        "tokens": n_tokens,
        "num_experts": n_experts,
        "total_assignments": assignments,
        "assignment_counts": [int(value) for value in counts.tolist()],
        "assignment_shares": shares.tolist(),
        "assignment_entropy_bits": entropy,
        "assignment_entropy_normalized": normalized_entropy,
        "load_balance_cv": shares.std(unbiased=False).item() * n_experts,
        "token_normalized_dispatch_frequency": frequency.tolist(),
        "router_probability_mean": mean_probs.tolist(),
        "aux_balance_proxy": n_experts * (frequency * mean_probs).sum().item(),
        "mean_selected_probability_mass": mass.mean().item(),
        "k_histogram": {str(k): int((decision.k_per_token == k).sum().item())
                        for k in range(1, n_experts + 1)},
        "mean_k": decision.k_per_token.float().mean().item(),
        "min_k": int(decision.k_per_token.min().item()),
        "max_k": int(decision.k_per_token.max().item()),
        "capped_below_threshold_tokens": int(capped.sum().item()),
        "threshold_met_fraction": 1.0 - below.float().mean().item() if decision.threshold is not None else None,
        "cost": cost,
    }


def _policy_rows(logits: torch.Tensor, state: str, hidden_size: int, intermediate_size: int,
                 shared_intermediate_size: int, bytes_per_weight: int) -> list[dict[str, Any]]:
    decisions = [(f"fixed_top_k_{k}", route_fixed(logits, k)) for k in (1, 2, 3, 4)]
    decisions += [(f"top_p_{p:.2f}", route_top_p(logits, p)) for p in (0.75, 0.85, 0.90)]
    rows = []
    for name, decision in decisions:
        row = summarize_route(decision, hidden_size, intermediate_size, shared_intermediate_size, bytes_per_weight)
        row.update(name=name, temperature_state=state, threshold=decision.threshold)
        rows.append(row)
    baseline = rows[3]["cost"]
    for row in rows:
        row["ratios_vs_fixed_k4"] = {
            key: row["cost"][key] / baseline[key] for key in
            ("routed_ffn_flops", "total_ffn_flops", "routed_weight_bytes", "total_weight_bytes")
        }
    return rows


def evaluate_router_case(logits: torch.Tensor, labels: torch.Tensor, name: str,
                         hidden_size: int = DEFAULT_HIDDEN_SIZE,
                         intermediate_size: int = DEFAULT_INTERMEDIATE_SIZE,
                         shared_intermediate_size: int = DEFAULT_SHARED_INTERMEDIATE_SIZE,
                         bytes_per_weight: int = 2) -> dict[str, Any]:
    """Fit the first half and evaluate the second half of ordered CPU scores.

    JSON export callers must arrange representative, disjoint calibration and
    evaluation halves. Exported logits are never interpreted as model weights.
    """
    logits = _validate_logits(logits)
    labels = _validate_labels(labels, logits)
    n_tokens, num_experts = logits.shape
    if not isinstance(name, str) or not name.strip():
        raise ValueError("case name must be a nonempty string")
    if num_experts < 4 or n_tokens < 4:
        raise ValueError("ablation needs at least four experts and four tokens")
    split = n_tokens // 2
    temperature = fit_temperature(logits[:split], labels[:split])
    heldout_logits, heldout_labels = logits[split:], labels[split:]
    calibrated = heldout_logits / temperature
    return {
        "num_experts": num_experts,
        "label": name,
        "total_tokens": n_tokens,
        "calibration_tokens": split,
        "evaluation_tokens": n_tokens - split,
        "temperature": temperature,
        "calibration": {
            "before": calibration_metrics(heldout_logits, heldout_labels),
            "after": calibration_metrics(calibrated, heldout_labels),
        },
        "policies": _policy_rows(calibrated, "calibrated", hidden_size, intermediate_size,
                                  shared_intermediate_size, bytes_per_weight),
        "uncalibrated_policies": _policy_rows(heldout_logits, "uncalibrated", hidden_size, intermediate_size,
                                               shared_intermediate_size, bytes_per_weight),
    }


def run_ablation(num_experts: int, n_tokens: int, seed: int, expert0_bias: float = 0.0,
                 hidden_size: int = DEFAULT_HIDDEN_SIZE,
                 intermediate_size: int = DEFAULT_INTERMEDIATE_SIZE,
                 shared_intermediate_size: int = DEFAULT_SHARED_INTERMEDIATE_SIZE,
                 bytes_per_weight: int = 2, logit_scale: float = 2.0) -> dict[str, Any]:
    """Generate synthetic scores, then use the shared heldout evaluation path."""
    logits, labels = synthetic_calibration_case(num_experts, n_tokens, seed, logit_scale, expert0_bias)
    result = evaluate_router_case(logits, labels, f"{num_experts}expert_synthetic", hidden_size,
                                  intermediate_size, shared_intermediate_size, bytes_per_weight)
    result.update(profile="balanced" if expert0_bias == 0 else "expert0_biased", seed=seed,
                  expert0_bias=expert0_bias, logit_scale=logit_scale,
                  routed_expert_parameters=3 * hidden_size * intermediate_size)
    return result


def _is_unc_path(raw: str) -> bool:
    return (
        raw.replace("/", "\\").startswith("\\\\")
        or raw.lstrip().replace("/", "\\").startswith("\\\\")
        or PureWindowsPath(raw).drive.startswith("\\\\")
    )


def _validate_local_path(value: str | Path, label: str) -> Path:
    raw = str(value)
    if not raw.strip() or any(ord(c) < 32 for c in raw):
        raise ValueError(f"{label} must be a valid local file path")
    if _is_unc_path(raw) or "://" in raw:
        raise ValueError(f"{label} must be a local file path, not a UNC or URI path")
    return Path(raw)


def _json_cases(path: Path | str, hidden_size: int, intermediate_size: int,
                shared_intermediate_size: int, bytes_per_weight: int) -> list[dict[str, Any]]:
    path = _validate_local_path(path, "router score input")
    if path.suffix.lower() != ".json":
        raise ValueError("router score input must use a .json suffix")
    if path.stat().st_size > 64 * 1024 * 1024:
        raise ValueError("router score input exceeds the 64 MiB safety limit")
    with path.open("r", encoding="utf-8") as stream:
        document = json.load(stream)
    if not isinstance(document, dict) or not isinstance(document.get("cases"), list) or not document["cases"]:
        raise ValueError("JSON must be an object with a nonempty cases list")
    results = []
    for entry in document["cases"]:
        if not isinstance(entry, dict) or not all(key in entry for key in ("name", "logits", "labels")):
            raise ValueError("every JSON case requires name, logits and labels")
        rows, labels = entry["logits"], entry["labels"]
        if not isinstance(rows, list) or not rows or not all(isinstance(row, list) and row for row in rows):
            raise ValueError("JSON logits must be a nonempty rectangular numeric matrix")
        width = len(rows[0])
        if not all(len(row) == width and all(type(value) in (int, float) for value in row) for row in rows):
            raise ValueError("JSON logits must be a rectangular numeric matrix")
        if not isinstance(labels, list) or not all(type(label) is int for label in labels):
            raise ValueError("JSON labels must be a list of integer expert indices")
        try:
            logits_tensor = torch.tensor(rows, dtype=torch.float32, device="cpu")
            labels_tensor = torch.tensor(labels, dtype=torch.int64, device="cpu")
        except (TypeError, RuntimeError, OverflowError) as exc:
            raise ValueError(f"invalid JSON router values: {exc}") from exc
        result = evaluate_router_case(logits_tensor, labels_tensor, entry["name"], hidden_size,
                                       intermediate_size, shared_intermediate_size, bytes_per_weight)
        result["profile"] = "json_score_export"
        results.append(result)
    return results


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokens", type=int, default=4096, help="total synthetic tokens per case; half used to fit temperature")
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--threads", type=int, default=1, help="bounded CPU thread count")
    parser.add_argument("--hidden-size", type=int, default=DEFAULT_HIDDEN_SIZE)
    parser.add_argument("--intermediate-size", type=int, default=DEFAULT_INTERMEDIATE_SIZE)
    parser.add_argument("--shared-intermediate-size", type=int, default=DEFAULT_SHARED_INTERMEDIATE_SIZE)
    parser.add_argument("--bytes-per-weight", type=int, default=2)
    parser.add_argument("--input-json", type=str, help='optional score export: {"cases":[{"name":"case", "logits":[[...]], "labels":[...]}]}')
    parser.add_argument("--output", type=str, default="adaptive_routing_results.json")
    args = parser.parse_args(argv)
    prev_threads = torch.get_num_threads()
    try:
        _positive_int(args.threads, "threads")
        output_cand = _validate_local_path(args.output, "output path")
        input_cand = _validate_local_path(args.input_json, "router score input") if args.input_json is not None else None
        torch.set_num_threads(args.threads)
        cases = _json_cases(input_cand, args.hidden_size, args.intermediate_size,
                             args.shared_intermediate_size, args.bytes_per_weight) if input_cand is not None else [
                 run_ablation(experts, args.tokens, args.seed + experts, bias,
                               args.hidden_size, args.intermediate_size, args.shared_intermediate_size,
                               args.bytes_per_weight)
                 for experts in (8, 16) for bias in (0.0, 3.0)]
        report = {
            "schema": "orrery.phase2.adaptive_routing_ablation.v1",
            "device": "cpu",
            "torch_version": str(torch.__version__),
            "synthetic_only": args.input_json is None,
            "input_kind": "json_router_scores" if args.input_json else "deterministic_synthetic",
            "description": "Router-score calibration and analytical active SwiGLU costs; no language-model quality claims.",
            "routing_convention": "FP32 softmax; stable index-order ties; raw weight at k=1, selected weights normalized at k>1",
            "adaptive_convention": "smallest cumulative-mass prefix reaching p, clamped to [1,4]; capped shortfalls are reported",
            "calibration_convention": "temperature minimizes first-half NLL; heldout second half supplies every metric and policy comparison",
            "cost_convention": "6*H*I FLOPs and 3*H*I*bytes_per_weight bytes per expert invocation; one shared expert per token",
            "cost_exclusions": ["attention", "router projection", "elementwise SwiGLU", "activation traffic", "training/backward", "cache and kernel effects"],
            "weight_traffic_convention": "per-invocation no-reuse estimate; batch-unique footprint separately assumes perfect within-batch weight reuse",
            "dimensions": {"hidden_size": args.hidden_size, "intermediate_size": args.intermediate_size,
                           "shared_intermediate_size": args.shared_intermediate_size, "bytes_per_weight": args.bytes_per_weight},
            "cases": cases,
        }
        output = output_cand.resolve()
        if _is_unc_path(str(output)):
            raise ValueError("output path must be a local file path, not a UNC or URI path")
        if output.exists() and output.is_dir():
            raise ValueError("output path must name a file, not a directory")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    finally:
        torch.set_num_threads(prev_threads)
    print(f"Wrote {len(cases)} CPU router ablation cases to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
