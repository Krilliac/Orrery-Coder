"""Exact monotone-queue / convex-hull DP planner for DPO preference pair fusion.

Partitions preference pairs ``(chosen_len, rejected_len)`` into width-aligned fused
batches ``2 * b * width <= token_cap`` (with ``len(batch) <= max_pairs``) minimizing
``sum(2 * b * width**power + pass_cost)`` with exact integer arithmetic and zero
floating-point drift.

Call once per logical optimizer update window (``grad_accum`` pairs) to preserve
exact shuffled update membership while cutting forward/backward passes, padding
waste, and dense attention FLOPs.
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from operator import index
from typing import Any, Iterable, Sequence

PLANNER_MODES: tuple[str, ...] = (
    "legacy",
    "exact_passes",
    "exact_padding",
    "exact_attention",
)


def _integer(value: int, name: str, minimum: int = 1) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, got bool")
    val = index(value)  # supports numpy integer scalars without fixed-width overflow
    if val < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {val}")
    return val


@dataclass(frozen=True, slots=True)
class Batch:
    """One planned preference pair batch.

    When ``split_sides`` is ``False``, gather chosen in ``indices`` order followed
    by rejected in the same order for a single ``(2 * len(indices), width)`` call.
    When ``split_sides`` is ``True``, ``len(indices) == 1`` and the oversized pair
    must run chosen and rejected in separate forward passes.
    """

    indices: tuple[int, ...]
    width: int
    split_sides: bool = False

    @property
    def tokens(self) -> int:
        factor = 1 if self.split_sides else 2
        return factor * len(self.indices) * self.width


def padded(length: int, multiple: int = 8) -> int:
    """Round a positive token length up to a positive multiple."""
    length_i = _integer(length, "length", minimum=1)
    multiple_i = _integer(multiple, "multiple", minimum=1)
    return ((length_i - 1) // multiple_i + 1) * multiple_i


def _optimal_cuts(
    widths: Sequence[int],
    cap: int,
    max_pairs: int,
    power: int,
    penalty: int,
    scale: int,
) -> list[tuple[int, int]]:
    """Prefix DP with a monotone staircase lower envelope. ``widths`` are 1-indexed."""
    n = len(widths) - 1
    step = [scale * 2 * (w ** power) for w in widths]
    # last[i] is the farthest endpoint j for a feasible transition [i, j) from prefix i.
    last: list[int] = []
    r = 0
    for i in range(n):
        while r < n and (r - i) < max_pairs and 2 * (r + 1 - i) * widths[r + 1] <= cap:
            r += 1
        last.append(r)

    costs = [0] * (n + 1)
    parent = [0] * (n + 1)
    hull: deque[tuple[int, int]] = deque()  # (predecessor, first endpoint it owns)

    def wins(i: int, k: int, j: int) -> bool:
        # Exact integer comparison; equal costs prefer the newer predecessor.
        return costs[i] - costs[k] <= (i - k) * step[j]

    for i in range(n):
        j = i + 1
        while len(hull) >= 2 and hull[1][1] <= j:
            hull.popleft()
        if hull and last[hull[0][0]] < j:
            hull.popleft()
        start = j
        while hull:
            k, first = hull[-1]
            lo, hi = max(j, first), last[k]
            if wins(i, k, lo):
                hull.pop()
                continue
            hi += 1
            while lo + 1 < hi:
                mid = (lo + hi) // 2
                if wins(i, k, mid):
                    hi = mid
                else:
                    lo = mid
            start = hi
            break
        if start <= last[i]:
            hull.append((i, start))
        k = parent[j] = hull[0][0]
        costs[j] = costs[k] + (j - k) * step[j] + penalty

    cuts: list[tuple[int, int]] = []
    cur = n
    while cur:
        cuts.append((parent[cur], cur))
        cur = parent[cur]
    cuts.reverse()
    return cuts


def plan_fused(
    pairs: Iterable[tuple[int, int]],
    token_cap: int,
    *,
    max_pairs: int | None = None,
    max_length: int = 8192,
    pad_multiple: int = 8,
    power: int = 1,
    pass_cost: int = 0,
    minimize_passes: bool = False,
    allow_split_fallback: bool = False,
) -> list[Batch]:
    """Compute an exact optimal partition for ``sum(2 * b * width**power + pass_cost)``.

    Args:
        pairs: Iterable of ``(chosen_len, rejected_len)`` positive token lengths.
        token_cap: Maximum ``rows * aligned_width`` tokens in one model call.
        max_pairs: Maximum number of pairs fused into one batch (defaults to ``token_cap // 2``).
        max_length: Maximum aligned length of either side of a pair.
        pad_multiple: Width alignment multiple (default ``8``).
        power: ``1`` minimizes padded token slots, ``2`` minimizes dense attention cells.
        pass_cost: Non-negative additive penalty per batch call (in ``width**power`` units).
        minimize_passes: When ``True``, minimize batch count first and use cost as tiebreak.
        allow_split_fallback: When ``True``, single pairs with ``max(c, r) <= max_length``
            whose aligned ``2 * w > token_cap`` (but ``w <= token_cap``) emit a singleton
            ``Batch((i,), w, split_sides=True)`` instead of raising ``ValueError``.
    """
    cap = _integer(token_cap, "token_cap", minimum=1)
    limit = _integer(max_length, "max_length", minimum=1)
    multiple = _integer(pad_multiple, "pad_multiple", minimum=1)
    cost = _integer(pass_cost, "pass_cost", minimum=0)
    power_i = _integer(power, "power", minimum=1)
    if power_i not in (1, 2):
        raise ValueError(f"power must be 1 or 2, got {power_i}")
    if not isinstance(minimize_passes, bool):
        raise TypeError("minimize_passes must be a bool")
    if not isinstance(allow_split_fallback, bool):
        raise TypeError("allow_split_fallback must be a bool")

    bound = cap // 2 if max_pairs is None else _integer(max_pairs, "max_pairs", minimum=1)
    buckets: dict[int, list[int]] = defaultdict(list)
    split_batches: list[Batch] = []

    for i, (c_raw, r_raw) in enumerate(pairs):
        c_len = _integer(c_raw, "chosen length", minimum=1)
        r_len = _integer(r_raw, "rejected length", minimum=1)
        w = padded(max(c_len, r_len), multiple)
        if w > limit:
            raise ValueError(f"pair {i} exceeds max_length {limit} (aligned width {w})")
        if 2 * w > cap:
            if allow_split_fallback and w <= cap:
                split_batches.append(Batch((i,), w, split_sides=True))
                continue
            raise ValueError(f"pair {i} cannot fit alone (aligned width {w}, token_cap {cap})")
        buckets[w].append(i)

    if not buckets:
        return split_batches

    keys = sorted(buckets)
    if not cost and not minimize_passes:
        # Exact closed form for pure padding / pure attention DP with fewest-calls tiebreak.
        result: list[Batch] = []
        for w in keys:
            ids = buckets[w]
            b = min(bound, cap // (2 * w))
            for start in range(0, len(ids), b):
                result.append(Batch(tuple(ids[start : start + b]), w, split_sides=False))
        return result + split_batches

    ids = [idx for w in keys for idx in buckets[w]]
    widths = [0] + [w for w in keys for _ in buckets[w]]
    n = len(ids)
    if minimize_passes:
        penalty = 2 * n * (keys[-1] ** power_i) + 1
        scale = 1
    else:
        # Encode (primary_cost, passes) into a single exact integer by scaling the primary term.
        penalty = cost * (n + 1) + 1
        scale = n + 1

    cuts = _optimal_cuts(widths, cap, bound, power_i, penalty, scale=scale)
    fused = [Batch(tuple(ids[i:j]), widths[j], split_sides=False) for i, j in cuts]
    return fused + split_batches


def plan_pairs_for_mode(
    pairs: Iterable[tuple[int, int]],
    mode: str,
    token_cap: int,
    *,
    max_pairs: int = 16,
    max_length: int = 8192,
    pad_multiple: int = 8,
    allow_split_fallback: bool = True,
) -> list[Batch]:
    """Dispatch ``plan_fused`` using one of the supported CLI planner modes."""
    mode_norm = str(mode).strip().lower()
    if mode_norm == "exact_passes":
        return plan_fused(
            pairs,
            token_cap,
            max_pairs=max_pairs,
            max_length=max_length,
            pad_multiple=pad_multiple,
            power=1,
            minimize_passes=True,
            allow_split_fallback=allow_split_fallback,
        )
    if mode_norm == "exact_padding":
        return plan_fused(
            pairs,
            token_cap,
            max_pairs=max_pairs,
            max_length=max_length,
            pad_multiple=pad_multiple,
            power=1,
            minimize_passes=False,
            allow_split_fallback=allow_split_fallback,
        )
    if mode_norm == "exact_attention":
        return plan_fused(
            pairs,
            token_cap,
            max_pairs=max_pairs,
            max_length=max_length,
            pad_multiple=pad_multiple,
            power=2,
            minimize_passes=True,
            allow_split_fallback=allow_split_fallback,
        )
    raise ValueError(
        f"Unsupported DPO batch planner mode {mode!r}; expected one of {('exact_passes', 'exact_padding', 'exact_attention')}"
    )


def summarize_plan(
    pairs: Sequence[tuple[int, int]],
    batches: Sequence[Batch],
    token_cap: int,
    *,
    pad_multiple: int = 8,
) -> dict[str, Any]:
    """Compute exact pass, padding, attention-cell, and cap-compliance statistics for a plan."""
    cap = _integer(token_cap, "token_cap", minimum=1)
    multiple = _integer(pad_multiple, "pad_multiple", minimum=1)
    n = len(pairs)
    covered = bytearray(n)
    slots = 0
    cells = 0
    triangle = 0
    peak = 0
    split_calls = 0
    cap_violations = 0
    histogram: Counter[int] = Counter()

    for batch in batches:
        ids = batch.indices
        b = len(ids)
        if b <= 0:
            raise ValueError("Empty batch in plan")
        for idx in ids:
            if idx < 0 or idx >= n or covered[idx]:
                raise ValueError(f"Invalid or duplicate pair index {idx}")
            covered[idx] = 1
        histogram[b] += 1
        if batch.split_sides:
            if b != 1:
                raise ValueError("split_sides batch must contain exactly one pair")
            split_calls += 1
            c_len, r_len = pairs[ids[0]]
            shapes = [(1, padded(c_len, multiple)), (1, padded(r_len, multiple))]
        else:
            expected_w = padded(max(max(pairs[i]) for i in ids), multiple)
            if batch.width != expected_w:
                raise ValueError(f"Batch width {batch.width} != expected {expected_w}")
            shapes = [(2 * b, batch.width)]
        for rows, width in shapes:
            slots += rows * width
            cells += rows * (width ** 2)
            triangle += rows * width * (width + 1) // 2
            peak = max(peak, rows * width)
            if rows * width > cap:
                cap_violations += 1

    if not all(covered):
        raise ValueError("Plan does not cover every pair exactly once")

    useful = sum(c + r for c, r in pairs)
    true_cells = sum(c * c + r * r for c, r in pairs)
    wasted = slots - useful
    return {
        "pairs": n,
        "batch_size_histogram": dict(sorted(histogram.items())),
        "pair_groups_backward_calls": len(batches),
        "separate_side_fallbacks": split_calls,
        "model_forward_backward_traversals": len(batches) + split_calls,
        "padded_token_slots": slots,
        "useful_tokens": useful,
        "wasted_tokens": wasted,
        "wasted_pct": round(100.0 * wasted / slots, 6) if slots else 0.0,
        "attention_l2_cells": cells,
        "wasted_l2_cells": cells - true_cells,
        "causal_triangle_cells": triangle,
        "dense_qk_av_forward_backward_flops_per_layer_per_hidden_dim": 12 * cells,
        "peak_tensor_tokens": peak,
        "cap_violations": cap_violations,
    }
