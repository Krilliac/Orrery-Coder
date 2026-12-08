"""C13-B: seeded exact-answer arithmetic probes in code framing, for the quantized-release gate.

Each item is a prompt such as ``assert 347 + 589 == `` whose exact completion is ``936``. Operations are add, sub and
mul over operands of 2-6 digits (sub can be negative: the expected text then starts with ``-``). The default set is 300
items, 100 per operation, drawn from ``random.Random(seed)`` so a given seed always yields the same items and the same
ids (the paired comparison between arms keys on the id).

Scoring is exact match on the first integer the completion starts with (leading spaces allowed). Anything after the
integer is ignored only when it cannot extend the number: ``9361`` is wrong for ``936``, ``936\\n`` and ``936)`` are right.

The module never executes anything: it builds prompts and compares strings.
"""
from __future__ import annotations

import random
import re
from typing import Any, Sequence

OPS = ("+", "-", "*")
MIN_DIGITS, MAX_DIGITS = 2, 6
DEFAULT_ITEMS = 300
STOPS = ("\n",)
_LEADING_INT = re.compile(r"^ *(-?\d+)(?!\d|\.\d)")


def _operand(rng: random.Random, digits: int) -> int:
    return rng.randint(10 ** (digits - 1), 10**digits - 1)


def build_items(seed: int = 0, n: int = DEFAULT_ITEMS) -> list[dict[str, Any]]:
    """``n`` distinct items, spread evenly over the operations (the first ``n % 3`` operations get one extra)."""
    if n < 1:
        raise ValueError("n must be >= 1")
    rng = random.Random(int(seed))
    quota = {op: n // len(OPS) + (1 if i < n % len(OPS) else 0) for i, op in enumerate(OPS)}
    items: list[dict[str, Any]] = []
    seen: set[tuple[int, str, int]] = set()
    for op in OPS:
        made = 0
        while made < quota[op]:
            a = _operand(rng, rng.randint(MIN_DIGITS, MAX_DIGITS))
            b = _operand(rng, rng.randint(MIN_DIGITS, MAX_DIGITS))
            if (a, op, b) in seen:
                continue
            seen.add((a, op, b))
            answer = a + b if op == "+" else a - b if op == "-" else a * b
            items.append(
                {
                    "id": f"arith_{len(items):04d}",
                    "op": op,
                    "a": a,
                    "b": b,
                    "prompt": f"assert {a} {op} {b} == ",
                    "answer": str(answer),
                }
            )
            made += 1
    return items


def extract_answer(completion: str) -> str | None:
    """The integer text the completion starts with, or None. A number glued to more digits is one (wrong) number."""
    m = _LEADING_INT.match(completion)
    return m.group(1) if m else None


def is_correct(item: dict[str, Any], completion: str) -> bool:
    return extract_answer(completion) == item["answer"]


def score(items: Sequence[dict[str, Any]], completions: Sequence[str]) -> dict[str, bool]:
    """``{item id: correct}`` for ``completions`` aligned with ``items``."""
    if len(items) != len(completions):
        raise ValueError(f"{len(items)} items but {len(completions)} completions")
    return {it["id"]: is_correct(it, c) for it, c in zip(items, completions)}


def exact_match_rate(results: dict[str, bool]) -> float:
    return sum(results.values()) / len(results) if results else 0.0
