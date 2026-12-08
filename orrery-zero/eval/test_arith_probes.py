"""C13-B: arithmetic probes are seeded, exact and balanced (pure Python)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import arith_probes as A  # noqa: E402


def test_default_set_is_300_balanced_distinct_and_seeded():
    items = A.build_items(0)
    assert len(items) == 300 == A.DEFAULT_ITEMS
    assert [sum(1 for i in items if i["op"] == op) for op in A.OPS] == [100, 100, 100]
    assert len({i["id"] for i in items}) == 300 and len({(i["a"], i["op"], i["b"]) for i in items}) == 300
    assert A.build_items(0) == items and A.build_items(1) != items


def test_prompts_are_code_framed_answers_exact_and_digits_in_range():
    for it in A.build_items(3, 60):
        assert it["prompt"] == f"assert {it['a']} {it['op']} {it['b']} == "
        assert it["answer"] == str(eval(f"{it['a']} {it['op']} {it['b']}"))  # noqa: S307 - literal ints built above
        assert A.MIN_DIGITS <= len(str(it["a"])) <= A.MAX_DIGITS and A.MIN_DIGITS <= len(str(it["b"])) <= A.MAX_DIGITS
    assert any(i["answer"].startswith("-") for i in A.build_items(0))  # subtraction goes negative sometimes
    assert {len(str(i["a"])) for i in A.build_items(0)} == {2, 3, 4, 5, 6}


def test_uneven_n_gets_the_remainder_on_the_first_ops():
    items = A.build_items(0, 10)
    assert [sum(1 for i in items if i["op"] == op) for op in A.OPS] == [4, 3, 3]
    with pytest.raises(ValueError):
        A.build_items(0, 0)


@pytest.mark.parametrize(
    "completion,ok",
    [("936", True), ("936\n", True), (" 936", True), ("936)", True), ("936\nassert x", True),
     ("9361", False), ("93", False), ("936.5", False), ("-936", False), ("x936", False), ("", False), ("nine", False)],
)
def test_exact_match_scoring(completion, ok):
    assert A.is_correct({"answer": "936"}, completion) is ok


def test_negative_answers_and_score_alignment():
    items = [{"id": "a", "answer": "-5"}, {"id": "b", "answer": "7"}]
    assert A.score(items, ["-5\n", "8"]) == {"a": True, "b": False}
    assert A.exact_match_rate({"a": True, "b": False}) == 0.5 and A.exact_match_rate({}) == 0.0
    with pytest.raises(ValueError):
        A.score(items, ["-5"])
