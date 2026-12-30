"""CPU-only YaRN reference configuration and synthetic needle retrieval checks.

This module uses only Python's standard library. It neither loads a model nor
opens weight files. Its numeric reference uses Python float (binary64), rather
than emulating a particular tensor kernel's FP32 rounding.

The inspected Orrery RotaryEmbedding currently consumes only head_dim,
max_position_embeddings and rope_theta. The dictionaries below are integration
proposals: adding them to today's Orrery config does not activate YaRN.

Reference formulas and key names, checked 2026-12-28:
https://github.com/huggingface/transformers/blob/main/src/transformers/modeling_rope_utils.py
https://github.com/ggml-org/llama.cpp/blob/master/gguf-py/gguf/constants.py

All data classes own immutable scalar values/tuples and have no thread affinity.
Functions allocate returned tuples/lists and do not mutate caller data. Needle
generation and retrieval are O(context_length); there is no quadratic attention
allocation, device dispatch, memory mapping, or C/C++ undefined behavior.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from numbers import Real
import random
from typing import Callable, Iterable, Sequence


def _integer(name: str, value: int, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _finite(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite real number")


@dataclass(frozen=True)
class YarnConfig:
    """Immutable full-head, NeoX-layout YaRN configuration owned by the caller.

    The original context must be the actual training context. The 16k default is
    the requested extension scenario; it is not inferred from a checkpoint.
    ``mscale_coeff`` is the coefficient in 1 + 0.1 * coefficient * ln(factor).
    It is distinct from the resulting RoPE amplitude ``magnitude_scale()``.
    """

    original_context_length: int = 16384
    target_context_length: int = 65536
    head_dim: int = 128
    rope_theta: float = 10000.0
    beta_fast: float = 32.0
    beta_slow: float = 1.0
    mscale_coeff: float = 1.0
    finetuned: bool = False
    truncate: bool = True

    def __post_init__(self) -> None:
        _integer("original_context_length", self.original_context_length, 1)
        _integer("target_context_length", self.target_context_length, 1)
        _integer("head_dim", self.head_dim, 2)
        if self.target_context_length < self.original_context_length:
            raise ValueError("target_context_length must be >= original_context_length")
        if self.head_dim % 2:
            raise ValueError("head_dim must be even for full-head RoPE")
        for name in ("rope_theta", "beta_fast", "beta_slow", "mscale_coeff"):
            _finite(name, getattr(self, name))
        if self.rope_theta <= 1:
            raise ValueError("rope_theta must be > 1")
        if not self.beta_fast > self.beta_slow > 0:
            raise ValueError("beta_fast must be > beta_slow > 0")
        if self.mscale_coeff < 0:
            raise ValueError("mscale_coeff must be >= 0")
        if not isinstance(self.finetuned, bool) or not isinstance(self.truncate, bool):
            raise ValueError("finetuned and truncate must be bool values")

    @property
    def factor(self) -> float:
        """Context extension ratio; independent of the current input length."""
        return self.target_context_length / self.original_context_length

    def correction_bounds(self) -> tuple[float, float]:
        """Return HF-style correction indices (not physical channel indices).

        Match the reference's asymmetric clamps: low >= 0, high <= head_dim-1.
        The ramp itself is evaluated over head_dim/2 frequency pairs. Keeping
        those two dimensions distinct prevents the common factor-of-two error.
        """
        def correction_dim(rotations: float) -> float:
            return self.head_dim * math.log(
                self.original_context_length / (rotations * 2 * math.pi)
            ) / (2 * math.log(self.rope_theta))

        low = correction_dim(self.beta_fast)
        high = correction_dim(self.beta_slow)
        if self.truncate:
            low, high = math.floor(low), math.ceil(high)
        return max(low, 0), min(high, self.head_dim - 1)

    def inverse_frequencies(self) -> tuple[float, ...]:
        """Allocate binary64 YaRN inverse frequencies in frequency-pair order.

        Fast frequencies retain the original base; slow frequencies are divided
        by factor. Intermediate pairs blend these with a clipped linear ramp.
        The 0.001 equal-bound adjustment follows the reference implementation.
        """
        low, high = self.correction_bounds()
        if low == high:
            high += 0.001
        result = []
        for pair in range(self.head_dim // 2):
            original = self.rope_theta ** (-2 * pair / self.head_dim)
            ramp = min(1.0, max(0.0, (pair - low) / (high - low)))
            extrapolation = 1.0 - ramp
            result.append(
                original / self.factor * (1.0 - extrapolation)
                + original * extrapolation
            )
        return tuple(result)

    def magnitude_scale(self) -> float:
        """Amplitude applied once to each of the RoPE cos and sin tables."""
        return 1.0 if self.factor <= 1 else 1.0 + 0.1 * self.mscale_coeff * math.log(self.factor)

    def attention_scale_for_unit_rope(self) -> float:
        """SDPA scale when RoPE cos/sin have unit amplitude: m**2/sqrt(d).

        For full-head RoPE, multiplying both Q and K via their rotary tables by
        m multiplies their dot product by m**2. This scale is an ALTERNATIVE to
        scaling the tables. Using both would incorrectly apply m**4. The
        corresponding softmax temperature relative to baseline is 1/m**2.
        """
        return self.magnitude_scale() ** 2 / math.sqrt(self.head_dim)

    def rope_scaling_dict(self) -> dict[str, str | int | float | bool]:
        """Allocate HF-style metadata; current Orrery does not consume it."""
        return {
            "rope_type": "yarn",
            "factor": self.factor,
            "original_max_position_embeddings": self.original_context_length,
            "beta_fast": float(self.beta_fast),
            "beta_slow": float(self.beta_slow),
            "attention_factor": self.magnitude_scale(),
            "truncate": self.truncate,
        }

    def gguf_scaling_metadata(self, arch: str = "glm4moe") -> dict[str, str | int | float | bool]:
        """Allocate proposed GGUF scaling keys, without writing a GGUF file.

        Key names follow gguf-py's Keys.Rope. yarn_ext_factor is the frequency
        blend strength (1), NOT the context extension ratio. yarn_attn_factor is
        the final desired RoPE amplitude, NOT its square or the log coefficient.
        The checked llama.cpp YaRN path recomputes default mscale and ignores
        custom yarn_attn_factor amplitudes. Export therefore rejects nondefault
        mscale_coeff rather than suggest that a custom temperature will survive
        conversion. These keys alone do not prove runtime parity. Today's Orrery exporter
        does not write this scaling mapping. The default glm4moe matches the
        inspected Orrery MoE exporter; pass qwen3 for its dense export branch.
        """
        if not isinstance(arch, str) or not arch or not all(
            ch.isascii() and (ch.isalnum() or ch == "_") for ch in arch
        ):
            raise ValueError("arch must be a nonempty ASCII alphanumeric/underscore name")
        if self.mscale_coeff != 1.0:
            raise ValueError("GGUF export requires mscale_coeff=1.0; the checked runtime recomputes default mscale")
        prefix = f"{arch}.rope.scaling."
        return {
            prefix + "type": "yarn",
            prefix + "factor": self.factor,
            prefix + "original_context_length": self.original_context_length,
            prefix + "finetuned": self.finetuned,
            prefix + "yarn_truncate": self.truncate,
            prefix + "yarn_ext_factor": 1.0,
            prefix + "yarn_attn_factor": self.magnitude_scale(),
            prefix + "yarn_beta_fast": float(self.beta_fast),
            prefix + "yarn_beta_slow": float(self.beta_slow),
        }


NEEDLE_START = 1
NEEDLE_END = 2
QUERY = 3


@dataclass(frozen=True)
class NeedleCase:
    """Owned immutable synthetic token sequence and its scoring annotations.

    Token counts refer to these synthetic integer IDs, not a real tokenizer.
    Annotations include ground truth for scoring and reporting. The evaluator
    passes only tokens to predictors, keeping these annotations out of inference.
    """

    context_length: int
    depth: float
    needle_position: int
    key_token: int
    answer_token: int
    tokens: tuple[int, ...]


def make_needle_case(
    context_length: int,
    depth: float,
    seed: int = 0,
    *,
    answer_token: int | None = None,
) -> NeedleCase:
    """Allocate exactly context_length synthetic IDs with one planted record.

    Depth is the fraction of the available insertion range, whose endpoints
    include the first position and the final position before the two-ID query.
    A local Random instance avoids shared global random state and thread affinity.
    An optional answer override lets a grid guarantee distinct target tokens.
    Overrides are synthetic IDs >= 200; marker framing keeps records unique
    even when an overridden answer is also present among the filler IDs.
    """
    _integer("context_length", context_length, 6)
    _finite("depth", depth)
    if not 0 <= depth <= 1:
        raise ValueError("depth must lie in [0, 1]")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if answer_token is not None:
        _integer("answer_token", answer_token, 200)
    rng = random.Random(seed)
    key = rng.randrange(10, 200)
    sampled_answer = rng.randrange(200, 1000)
    answer = sampled_answer if answer_token is None else answer_token
    tokens = [rng.randrange(1000, 10000) for _ in range(context_length - 6)]
    position = round(depth * (context_length - 6))
    tokens[position:position] = [NEEDLE_START, key, answer, NEEDLE_END]
    tokens.extend((QUERY, key))
    return NeedleCase(context_length, float(depth), position, key, answer, tuple(tokens))


def oracle_retrieve(tokens: Sequence[int]) -> int | None:
    """Scan tokens for the queried record without consulting answer/position.

    This is an indexing oracle, not neural inference. It allocates no context
    copy and returns None when the query or a matching complete record is absent.
    """
    if len(tokens) < 6 or tokens[-2] != QUERY:
        return None
    key = tokens[-1]
    for index in range(len(tokens) - 5):
        if tokens[index] == NEEDLE_START and tokens[index + 1] == key and tokens[index + 3] == NEEDLE_END:
            return tokens[index + 2]
    return None


@dataclass(frozen=True)
class NeedleResult:
    """Owned immutable per-case exact-match result with no thread affinity."""

    context_length: int
    depth: float
    needle_position: int
    expected: int
    actual: int | None
    correct: bool


def evaluate_niah(
    config: YarnConfig,
    predictor: Callable[[tuple[int, ...]], int | None],
    context_lengths: Iterable[int] = (32768, 65536),
    depths: Iterable[float] = (0.1, 0.5, 0.9),
    seed: int = 0,
) -> list[NeedleResult]:
    """Allocate result rows while constructing at most one case at a time.

    The predictor receives only synthetic token IDs, with no ground-truth or
    planted-position annotations. The caller owns predictor execution and its
    CPU-only contract. Exceptions propagate, preventing failed execution from
    appearing as a passing result.
    YaRN config bounds case lengths; the oracle does not exercise RoPE itself.
    Grid ordinal offsets each local seed. Answers are sampled without replacement
    from a wide synthetic-ID range using a separate local seeded generator, so
    neither a constant answer nor callback ordinal identifies the target token.
    """
    lengths = tuple(context_lengths)
    fractions = tuple(depths)
    if not lengths or not fractions:
        raise ValueError("context_lengths and depths must both be nonempty")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    for length in lengths:
        _integer("context length", length, 6)
        if length > config.target_context_length:
            raise ValueError("evaluation length exceeds target_context_length")
    for depth in fractions:
        _finite("depth", depth)
        if not 0 <= depth <= 1:
            raise ValueError("depth must lie in [0, 1]")
    answers = random.Random(seed).sample(range(200, 2**31), len(lengths) * len(fractions))
    results = []
    for length in lengths:
        for depth in fractions:
            ordinal = len(results)
            case = make_needle_case(length, depth, seed + ordinal, answer_token=answers[ordinal])
            actual = predictor(case.tokens)
            if actual is not None and (isinstance(actual, bool) or not isinstance(actual, int)):
                raise ValueError("predictor must return an integer token or None")
            results.append(NeedleResult(
                length, float(depth), case.needle_position, case.answer_token,
                actual, actual == case.answer_token,
            ))
    return results


def main(argv: list[str] | None = None) -> int:
    """Run a bounded synthetic oracle check and emit JSON to stdout only."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-context", type=int, choices=(65536, 131072), default=65536)
    parser.add_argument("--lengths", type=int, nargs="+", default=(32768, 65536))
    parser.add_argument("--depths", type=float, nargs="+", default=(0.1, 0.5, 0.9))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    try:
        config = YarnConfig(target_context_length=args.target_context)
        rows = evaluate_niah(config, oracle_retrieve, args.lengths, args.depths, args.seed)
    except ValueError as exc:
        parser.error(str(exc))
    passed = sum(row.correct for row in rows)
    print(json.dumps({
        "mode": "synthetic_oracle",
        "model_inference_performed": False,
        "note": "Synthetic retrieval self-check; no model quality or runtime parity is established.",
        "config": asdict(config),
        "factor": config.factor,
        "correction_bounds": config.correction_bounds(),
        "magnitude_scale": config.magnitude_scale(),
        "attention_scale_for_unit_rope": config.attention_scale_for_unit_rope(),
        "rope_scaling": config.rope_scaling_dict(),
        "gguf_scaling_metadata": config.gguf_scaling_metadata(),
        "results": [asdict(row) for row in rows],
        "passed": passed,
        "total": len(rows),
    }, indent=2, allow_nan=False))
    return 0 if passed == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
