"""CPU-only reference model for MTP draft acceptance and decode latency.

This module does not load a model or run a GPU. The hardware profiles below are
illustrative inputs, not measurements. ``simulate_cycles`` models conditional
acceptance of an already drafted block; it does not generate model tokens.

For a block of K drafts, a rejection emits the accepted prefix plus one target
correction. Accepting all K emits the drafts plus one target bonus token. Thus
every cycle emits one more token than its accepted prefix. A multi-draft target
verifier is assumed for K > 1; the current Orrery decoder verifies one draft
per target call, so those scenarios describe a proposed extension.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path, PureWindowsPath
import random
from typing import Sequence


def _real(value: float, name: str, *, positive: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if (positive and value <= 0) or (not positive and value < 0):
        bound = "positive" if positive else "nonnegative"
        raise ValueError(f"{name} must be {bound}")


def _nonnegative_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


def _is_unc_or_device_path(raw: str) -> bool:
    trimmed = raw.lstrip()
    norm = trimmed.replace("/", "\\")
    return (
        norm.startswith(("\\\\", "\\??\\"))
        or PureWindowsPath(trimmed).drive.startswith("\\\\")
    )


def _check_safe_path(path: Path, label: str) -> None:
    raw = os.fspath(path)
    if _is_unc_or_device_path(raw):
        raise ValueError(f"{label} must not use a UNC or device-namespace path")
    abs_raw = os.path.abspath(raw)
    if _is_unc_or_device_path(abs_raw):
        raise ValueError(f"{label} must not use a UNC or device-namespace path")
    abs_path = Path(abs_raw)
    for candidate in (path, *path.parents, abs_path, *abs_path.parents):
        if candidate.is_symlink() or (hasattr(candidate, "is_junction") and candidate.is_junction()):
            raise ValueError(f"{label} must not traverse a symlink or junction")


def _rates(acceptance_rates: Sequence[float]) -> tuple[float, ...]:
    try:
        rates = tuple(acceptance_rates)
    except TypeError as exc:
        raise ValueError("acceptance_rates must be a sequence") from exc
    for index, rate in enumerate(rates):
        _real(rate, f"acceptance_rates[{index}]")
        if rate > 1:
            raise ValueError("acceptance rates must be at most 1")
    return rates


@dataclass(frozen=True)
class LatencyProfile:
    """Latency inputs in milliseconds for one model and one device.

    ``verify_base_ms + positions * verify_per_position_ms`` is the cost of a
    target verification pass over ``positions`` token locations. The extra
    location covers the correction or bonus distribution. Drafting K tokens is
    sequential. A rejected block may need an extra cache replay, represented
    by ``rejection_replay_ms``. The baseline cost is ``target_token_ms`` per
    output token.
    """

    hardware: str
    model: str
    target_token_ms: float
    draft_token_ms: float
    verify_base_ms: float
    verify_per_position_ms: float
    overhead_ms: float = 0.0
    rejection_replay_ms: float = 0.0

    def __post_init__(self) -> None:
        if not self.hardware or not self.model:
            raise ValueError("hardware and model names are required")
        _real(self.target_token_ms, "target_token_ms", positive=True)
        _real(self.draft_token_ms, "draft_token_ms")
        _real(self.verify_base_ms, "verify_base_ms")
        _real(self.verify_per_position_ms, "verify_per_position_ms")
        _real(self.overhead_ms, "overhead_ms")
        _real(self.rejection_replay_ms, "rejection_replay_ms")
        if self.verify_base_ms + 2 * self.verify_per_position_ms <= 0:
            raise ValueError("target verification must have a positive cost")

    def iteration_ms(self, draft_tokens: int) -> float:
        _nonnegative_int(draft_tokens, "draft_tokens")
        if draft_tokens == 0:
            return self.target_token_ms
        return (
            draft_tokens * self.draft_token_ms
            + self.verify_base_ms
            + (draft_tokens + 1) * self.verify_per_position_ms
            + self.overhead_ms
        )


# Scenario inputs chosen to show the conditions for a 2x-3x estimate at five
# drafts and 0.85 conditional acceptance. They assume crop-capable caches, so
# rejection replay is zero. None is a measured hardware latency.
ILLUSTRATIVE_PROFILES: tuple[LatencyProfile, ...] = (
    LatencyProfile("RTX 5070 Ti", "Orrery-MoE-8x1B", 8.0, 0.50, 8.0, 0.50, 0.20),
    LatencyProfile("RTX 5070 Ti", "Orrery-MoE-16x1B", 11.0, 0.65, 11.0, 0.65, 0.25),
    LatencyProfile("RX 9060 XT", "Orrery-MoE-8x1B", 11.0, 0.90, 11.0, 0.80, 0.35),
    LatencyProfile("RX 9060 XT", "Orrery-MoE-16x1B", 15.0, 1.10, 15.0, 1.00, 0.50),
)


def expected_tokens_per_iteration(acceptance_rates: Sequence[float]) -> float:
    """Return 1 + sum of accepted-prefix probabilities.

    Each rate is conditional on all earlier drafts having been accepted.
    Empty rates represent ordinary one-token target decoding.
    """

    total = 1.0
    prefix = 1.0
    for rate in _rates(acceptance_rates):
        prefix *= rate
        total += prefix
    return total


@dataclass(frozen=True)
class SpeedupEstimate:
    draft_tokens: int
    expected_tokens: float
    iteration_ms: float
    baseline_tokens_per_s: float
    speculative_tokens_per_s: float
    speedup: float


def estimate_speedup(
    profile: LatencyProfile, acceptance_rates: Sequence[float]
) -> SpeedupEstimate:
    """Estimate throughput from conditional acceptance and supplied costs."""

    rates = _rates(acceptance_rates)
    expected = expected_tokens_per_iteration(rates)
    cost = profile.iteration_ms(len(rates))
    if rates:
        cost += (1.0 - math.prod(rates)) * profile.rejection_replay_ms
    baseline = 1000.0 / profile.target_token_ms
    speculative = 1000.0 * expected / cost
    return SpeedupEstimate(len(rates), expected, cost, baseline, speculative, speculative / baseline)


@dataclass(frozen=True)
class SimulationResult:
    cycles: int
    total_tokens: int
    accepted_drafts: int
    drafted_tokens: int
    checked_drafts: int
    rejected_cycles: int
    conditional_acceptance_rates: tuple[float | None, ...]

    def speedup(self, profile: LatencyProfile) -> float:
        if self.cycles <= 0:
            raise ValueError("cycles must be positive")
        if self.drafted_tokens % self.cycles:
            raise ValueError("drafted_tokens must be divisible by cycles")
        drafts_per_cycle = self.drafted_tokens // self.cycles
        baseline_ms = self.total_tokens * profile.target_token_ms
        speculative_ms = (
            self.cycles * profile.iteration_ms(drafts_per_cycle)
            + self.rejected_cycles * profile.rejection_replay_ms
        )
        return baseline_ms / speculative_ms


def simulate_cycles(
    acceptance_rates: Sequence[float], cycles: int, seed: int = 0
) -> SimulationResult:
    """Monte Carlo prefix acceptance under independent conditional rates.

    All K drafts are paid for each cycle, even when verification rejects early.
    An unreached position has no empirical conditional rate and is ``None``.
    """

    rates = _rates(acceptance_rates)
    _nonnegative_int(cycles, "cycles")
    if cycles == 0:
        raise ValueError("cycles must be positive")
    rng = random.Random(seed)
    reached = [0] * len(rates)
    accepted = [0] * len(rates)
    total_accepted = 0
    rejected_cycles = 0
    for _ in range(cycles):
        for index, rate in enumerate(rates):
            reached[index] += 1
            if rng.random() >= rate:
                rejected_cycles += 1
                break
            accepted[index] += 1
            total_accepted += 1
    conditional = tuple(a / r if r else None for a, r in zip(accepted, reached))
    return SimulationResult(
        cycles=cycles,
        total_tokens=cycles + total_accepted,
        accepted_drafts=total_accepted,
        drafted_tokens=cycles * len(rates),
        checked_drafts=sum(reached),
        rejected_cycles=rejected_cycles,
        conditional_acceptance_rates=conditional,
    )


def _probabilities(values: Sequence[float], name: str) -> tuple[float, ...]:
    try:
        result = tuple(values)
    except TypeError as exc:
        raise ValueError(f"{name} must be a sequence") from exc
    if not result:
        raise ValueError(f"{name} must not be empty")
    for index, value in enumerate(result):
        _real(value, f"{name}[{index}]")
    total = sum(result)
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError(f"{name} must sum to 1")
    return tuple(value / total for value in result)


def sampled_acceptance_probability(
    target_probs: Sequence[float], draft_probs: Sequence[float]
) -> float:
    """One-step exact-sampling acceptance: sum_v min(p_target(v), q_draft(v)).

    This is 1 - total-variation distance. It is distinct from Orrery's current
    greedy argmax-match acceptance rule.
    """

    target = _probabilities(target_probs, "target_probs")
    draft = _probabilities(draft_probs, "draft_probs")
    if len(target) != len(draft):
        raise ValueError("target and draft distributions must have equal vocabulary sizes")
    return min(1.0, sum(min(p, q) for p, q in zip(target, draft)))


@dataclass
class DraftHead:
    """Small independent linear softmax heads for future token offsets.

    Each training row supplies one base hidden vector and one target token per
    future offset. This is a CPU reference surrogate, not Orrery's shared-LM-
    head RMSNorm/SwiGLU MTP module or a checkpoint-compatible implementation.
    """

    feature_size: int
    vocab_size: int
    steps: int
    weights: list[list[list[float]]]
    biases: list[list[float]]

    def __post_init__(self) -> None:
        for name, size in (("feature_size", self.feature_size), ("vocab_size", self.vocab_size), ("steps", self.steps)):
            _nonnegative_int(size, name)
            if size == 0:
                raise ValueError(f"{name} must be positive")
        if len(self.weights) != self.steps or len(self.biases) != self.steps:
            raise ValueError("head step dimensions do not match")
        for step in range(self.steps):
            if len(self.weights[step]) != self.vocab_size or len(self.biases[step]) != self.vocab_size:
                raise ValueError("head vocabulary dimensions do not match")
            for token in range(self.vocab_size):
                if len(self.weights[step][token]) != self.feature_size:
                    raise ValueError("head feature dimensions do not match")
                for weight in self.weights[step][token]:
                    if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight):
                        raise ValueError("head weights must be finite")
                bias = self.biases[step][token]
                if isinstance(bias, bool) or not isinstance(bias, (int, float)) or not math.isfinite(bias):
                    raise ValueError("head biases must be finite")

    @classmethod
    def initialize(
        cls, feature_size: int, vocab_size: int, steps: int, seed: int = 0
    ) -> DraftHead:
        for name, size in (("feature_size", feature_size), ("vocab_size", vocab_size), ("steps", steps)):
            _nonnegative_int(size, name)
            if size == 0:
                raise ValueError(f"{name} must be positive")
        rng = random.Random(seed)
        weights = [
            [[rng.uniform(-0.01, 0.01) for _ in range(feature_size)] for _ in range(vocab_size)]
            for _ in range(steps)
        ]
        biases = [[0.0] * vocab_size for _ in range(steps)]
        return cls(feature_size, vocab_size, steps, weights, biases)

    def _feature(self, features: Sequence[float]) -> tuple[float, ...]:
        try:
            feature = tuple(features)
        except TypeError as exc:
            raise ValueError("features must be a sequence") from exc
        if len(feature) != self.feature_size:
            raise ValueError("feature vector has the wrong size")
        for index, value in enumerate(feature):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"features[{index}] must be finite")
        return feature

    def predict_proba(self, features: Sequence[float], step: int) -> tuple[float, ...]:
        if isinstance(step, bool) or not isinstance(step, int) or not 0 <= step < self.steps:
            raise ValueError("step is out of range")
        feature = self._feature(features)
        logits = [
            self.biases[step][token]
            + sum(weight * value for weight, value in zip(self.weights[step][token], feature))
            for token in range(self.vocab_size)
        ]
        if not all(math.isfinite(value) for value in logits):
            raise ValueError("draft logits overflowed; rescale features or weights")
        largest = max(logits)
        exponents = [math.exp(value - largest) for value in logits]
        total = sum(exponents)
        return tuple(value / total for value in exponents)

    def predict_token(self, features: Sequence[float], step: int) -> int:
        probs = self.predict_proba(features, step)
        return max(range(self.vocab_size), key=probs.__getitem__)

    def to_dict(self) -> dict:
        return {"schema_version": 1, "feature_size": self.feature_size, "vocab_size": self.vocab_size,
                "steps": self.steps, "weights": self.weights, "biases": self.biases}

    @classmethod
    def from_dict(cls, data: dict) -> DraftHead:
        if data.get("schema_version") != 1:
            raise ValueError("unsupported draft-head schema")
        return cls(data["feature_size"], data["vocab_size"], data["steps"], data["weights"], data["biases"])


@dataclass(frozen=True)
class TrainingReport:
    initial_loss: float
    final_loss: float
    initial_accuracy: float
    final_accuracy: float
    epochs: int


def _training_rows(
    features: Sequence[Sequence[float]], targets: Sequence[Sequence[int]], vocab_size: int
) -> tuple[tuple[tuple[float, ...], ...], tuple[tuple[int, ...], ...]]:
    _nonnegative_int(vocab_size, "vocab_size")
    if vocab_size == 0:
        raise ValueError("vocab_size must be positive")
    try:
        feature_rows = tuple(tuple(row) for row in features)
        target_rows = tuple(tuple(row) for row in targets)
    except TypeError as exc:
        raise ValueError("features and targets must be row sequences") from exc
    if not feature_rows or len(feature_rows) != len(target_rows):
        raise ValueError("features and targets need the same nonzero row count")
    feature_size = len(feature_rows[0])
    steps = len(target_rows[0])
    if feature_size == 0 or steps == 0:
        raise ValueError("features and targets need nonzero widths")
    for feature, target in zip(feature_rows, target_rows):
        if len(feature) != feature_size or len(target) != steps:
            raise ValueError("training rows must have consistent widths")
        for value in feature:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError("features must contain finite numbers")
        for token in target:
            if isinstance(token, bool) or not isinstance(token, int) or not 0 <= token < vocab_size:
                raise ValueError("targets must contain in-range integer token IDs")
    return feature_rows, target_rows


def _metrics(
    head: DraftHead, features: tuple[tuple[float, ...], ...], targets: tuple[tuple[int, ...], ...]
) -> tuple[float, float]:
    loss = 0.0
    correct = 0
    count = len(features) * head.steps
    for feature, target in zip(features, targets):
        for step, token in enumerate(target):
            probs = head.predict_proba(feature, step)
            loss -= math.log(max(probs[token], 1e-300))
            correct += max(range(head.vocab_size), key=probs.__getitem__) == token
    return loss / count, correct / count


def train_draft_head(
    features: Sequence[Sequence[float]],
    targets: Sequence[Sequence[int]],
    vocab_size: int,
    epochs: int = 100,
    learning_rate: float = 0.1,
    l2: float = 0.0,
    seed: int = 0,
) -> tuple[DraftHead, TrainingReport]:
    """Full-batch CPU SGD on teacher-forced future token IDs.

    This small reference trainer uses cross entropy and L2 weight decay. It is
    intended for toy or compressed feature matrices, not a production 1B model.
    """

    _nonnegative_int(epochs, "epochs")
    if epochs == 0:
        raise ValueError("epochs must be positive")
    _real(learning_rate, "learning_rate", positive=True)
    _real(l2, "l2")
    feature_rows, target_rows = _training_rows(features, targets, vocab_size)
    head = DraftHead.initialize(len(feature_rows[0]), vocab_size, len(target_rows[0]), seed)
    initial_loss, initial_accuracy = _metrics(head, feature_rows, target_rows)
    scale = 1.0 / (len(feature_rows) * head.steps)
    for _ in range(epochs):
        grad_w = [[[0.0] * head.feature_size for _ in range(head.vocab_size)] for _ in range(head.steps)]
        grad_b = [[0.0] * head.vocab_size for _ in range(head.steps)]
        for feature, target in zip(feature_rows, target_rows):
            for step, correct_token in enumerate(target):
                probs = head.predict_proba(feature, step)
                for token in range(head.vocab_size):
                    error = probs[token] - (1.0 if token == correct_token else 0.0)
                    grad_b[step][token] += error
                    for index, value in enumerate(feature):
                        grad_w[step][token][index] += error * value
        for step in range(head.steps):
            for token in range(head.vocab_size):
                head.biases[step][token] -= learning_rate * scale * grad_b[step][token]
                for index in range(head.feature_size):
                    current = head.weights[step][token][index]
                    head.weights[step][token][index] = current - learning_rate * (
                        scale * grad_w[step][token][index] + l2 * current
                    )
        # A large user-supplied learning rate can diverge despite stable softmax.
        if not all(
            math.isfinite(value)
            for step_weights in head.weights
            for token_weights in step_weights
            for value in token_weights
        ) or not all(math.isfinite(value) for step_biases in head.biases for value in step_biases):
            raise ValueError("training diverged; lower learning_rate or rescale features")
    final_loss, final_accuracy = _metrics(head, feature_rows, target_rows)
    return head, TrainingReport(initial_loss, final_loss, initial_accuracy, final_accuracy, epochs)


@dataclass(frozen=True)
class GreedyAcceptanceStats:
    conditional_rates: tuple[float | None, ...]
    reached_counts: tuple[int, ...]
    accepted_counts: tuple[int, ...]


def greedy_acceptance_stats(
    head: DraftHead, features: Sequence[Sequence[float]], targets: Sequence[Sequence[int]]
) -> GreedyAcceptanceStats:
    """Measure prefix argmax matches on labeled rows, as the greedy path does.

    Rows from training give in-sample rates. For a useful speed estimate, pass a
    held-out set whose hidden vectors represent actual decode contexts.
    """

    feature_rows, target_rows = _training_rows(features, targets, head.vocab_size)
    if len(feature_rows[0]) != head.feature_size or len(target_rows[0]) != head.steps:
        raise ValueError("data widths do not match head")
    reached = [0] * head.steps
    accepted = [0] * head.steps
    for feature, target in zip(feature_rows, target_rows):
        for step, token in enumerate(target):
            reached[step] += 1
            if head.predict_token(feature, step) != token:
                break
            accepted[step] += 1
    rates = tuple(a / r if r else None for a, r in zip(accepted, reached))
    return GreedyAcceptanceStats(rates, tuple(reached), tuple(accepted))


def _read_jsonl(path: Path, max_rows: int) -> tuple[list[list[float]], list[list[int]]]:
    if path.suffix.lower() != ".jsonl":
        raise ValueError("training input must be .jsonl")
    _check_safe_path(path, "training input")
    features: list[list[float]] = []
    targets: list[list[int]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            if len(features) >= max_rows:
                raise ValueError(f"training input exceeds max_rows={max_rows}")
            row = json.loads(line)
            if not isinstance(row, dict) or "features" not in row or "targets" not in row:
                raise ValueError(f"line {line_number} needs features and targets")
            features.append(row["features"])
            targets.append(row["targets"])
    return features, targets


def _parse_acceptance(raw: str, draft_tokens: int) -> tuple[float, ...]:
    if draft_tokens == 0:
        return ()
    parts = [part.strip() for part in raw.split(",")]
    values = tuple(float(part) for part in parts)
    if len(values) == 1:
        values *= draft_tokens
    if len(values) != draft_tokens:
        raise ValueError("acceptance must be one rate or one per draft position")
    return _rates(values)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    simulate = commands.add_parser("simulate", help="estimate speedup from latency and acceptance assumptions")
    simulate.add_argument("--draft-tokens", type=int, default=5)
    simulate.add_argument("--acceptance", default="0.85", help="one conditional rate or K comma-separated rates")
    simulate.add_argument("--cycles", type=int, default=0, help="optional Monte Carlo cycles")
    simulate.add_argument("--seed", type=int, default=0)
    simulate.add_argument("--hardware", help="filter the illustrative profile names")
    simulate.add_argument("--model", help="filter the illustrative model names")
    train = commands.add_parser("train", help="fit a small CPU draft head from JSONL rows")
    train.add_argument("--data", type=Path, required=True, help="JSONL rows with features and targets arrays")
    train.add_argument("--vocab-size", type=int, required=True)
    train.add_argument("--epochs", type=int, default=100)
    train.add_argument("--learning-rate", type=float, default=0.1)
    train.add_argument("--l2", type=float, default=0.0)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--max-rows", type=int, default=10000)
    train.add_argument("--output", type=Path, help="optional draft-head JSON output")
    args = parser.parse_args(argv)
    try:
        if args.command == "simulate":
            _nonnegative_int(args.draft_tokens, "draft_tokens")
            _nonnegative_int(args.cycles, "cycles")
            rates = _parse_acceptance(args.acceptance, args.draft_tokens)
            profiles = [profile for profile in ILLUSTRATIVE_PROFILES
                        if (args.hardware is None or args.hardware == profile.hardware)
                        and (args.model is None or args.model == profile.model)]
            if not profiles:
                raise ValueError("no illustrative profile matched")
            result = simulate_cycles(rates, args.cycles, args.seed) if args.cycles else None
            output = {"kind": "illustrative_model_only", "acceptance_rates": rates,
                      "profiles": [{**asdict(profile), **asdict(estimate_speedup(profile, rates)),
                                    **({"simulated_speedup": result.speedup(profile)} if result else {})}
                                   for profile in profiles]}
            if result:
                output["simulation"] = asdict(result)
        else:
            _nonnegative_int(args.max_rows, "max_rows")
            if args.max_rows == 0:
                raise ValueError("max_rows must be positive")
            if args.output:
                if args.output.suffix.lower() != ".json":
                    raise ValueError("draft-head output must be .json")
                _check_safe_path(args.output, "draft-head output")
            features, targets = _read_jsonl(args.data, args.max_rows)
            head, report = train_draft_head(features, targets, args.vocab_size, args.epochs,
                                            args.learning_rate, args.l2, args.seed)
            stats = greedy_acceptance_stats(head, features, targets)
            output = {"kind": "cpu_reference_training", "training_set_only": True,
                      "report": asdict(report), "greedy_acceptance": asdict(stats)}
            if args.output:
                _check_safe_path(args.output, "draft-head output")
                args.output.parent.mkdir(parents=True, exist_ok=True)
                _check_safe_path(args.output, "draft-head output")
                args.output.write_text(json.dumps(head.to_dict()), encoding="utf-8")
                output["output"] = str(args.output)
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
