"""Static corpus regressions without compiling or executing source references."""
from __future__ import annotations

import copy
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from orrery.prepare_multilang_instructions import balanced_code, grouped_split, screen_row


def sample(language, code, index=1):
    fence = chr(96) * 3
    return {
        "lang": language, "raw_index": index, "index": index, "seed": f"seed_function_{index}",
        "problem": "Write a function that doubles each integer in an input array and returns the resulting array.",
        "solution": f"{fence}{language}\n{code}\n{fence}\nThe calculation doubles every input value.",
    }


def test_target_language_is_derived_from_answer_fence():
    rows = [
        sample("cpp", "#include <vector>\nstd::vector<int> twice(std::vector<int> xs) { for (int& x : xs) x *= 2; return xs; }"),
        sample("csharp", "class Numbers { public static int Twice(int x) { return x * 2; } }"),
        sample("typescript", "function twice(x: number): number { return x * 2; }"),
        sample("javascript", "const twice = x => x * 2;"),
        sample("python", "def twice(x):\n    return x * 2"),
    ]
    for row in rows:
        result, reason = screen_row(row, set())
        assert reason == "accepted"
        assert result["language"] == row["lang"]


def test_io_header_and_dynamic_code_are_filtered():
    inputs = [
        sample("cpp", "#include <fstream>\nint twice(int x) { return x * 2; }"),
        sample("csharp", 'class X { public string Read() { return File.ReadAllText("x"); } }'),
        sample("javascript", 'function run(x) { return eval(x); }'),
        sample("javascript", 'function run(x) { return new Function(x); }'),
    ]
    for row in inputs:
        result, _ = screen_row(row, set())
        assert result is None


def test_explicit_prompt_language_must_match_answer():
    row = sample("cpp", "int twice(int x) { return x * 2; }")
    row["problem"] = "Write a Python function that doubles each integer in an input list and returns the resulting list."
    assert screen_row(row, set()) == (None, "prompt_answer_language_mismatch")


def test_source_ids_include_language_when_dataset_indices_repeat():
    row = sample("typescript", "function twice(x: number): number { return x * 2; }")
    first, _ = screen_row(row, set())
    row["lang"] = "javascript"
    second, _ = screen_row(row, set())
    assert first["id"] != second["id"]


def test_brackets_inside_strings_and_comments_are_ignored():
    assert balanced_code('function x() { return "[not a bracket"; /* ) */ }')
    assert not balanced_code("function x() { return [1, 2; }")


def test_duplicate_prompt_group_cannot_cross_splits():
    a, _ = screen_row(sample("python", "def a(x):\n    return x * 2", 1), set())
    b, _ = screen_row(sample("python", "def b(x):\n    return x + x", 2), set())
    train, dev, grouping = grouped_split(copy.deepcopy([a, b]), 0.1, 1337)
    assert grouping["connected_source_groups"] == 1
    assert grouping["duplicate_prompt_or_code"] == 1
    assert len(train) + len(dev) == 1
