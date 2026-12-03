"""Regression checks for the code-SFT data filters and grouped split."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from orrery.prepare_coding_data import benchmark_ngrams, inspect_example, split_examples


def row(index=1, seed=None, prompt=None, response=None):
    return {
        "id": index,
        "sha1": seed or f"{index:040x}",
        "instruction": prompt or "Write a Python function that returns the input number doubled.",
        "response": response or "Multiply by two and return the result.\n```python\ndef twice(number):\n    return number * 2\n```",
    }


def test_valid_python_and_source_identity_are_preserved():
    value = row()
    example, reason = inspect_example(value, set())
    assert reason == "accepted"
    assert example["prompt"] == value["instruction"]
    assert example["response"] == value["response"]
    assert example["source"]["seed_sha1"] == value["sha1"]


def test_benchmark_reference_words_exclude_training_response(tmp_path):
    reference = " ".join(f"unique_token_{index}" for index in range(20))
    path = tmp_path / "benchmark.jsonl"
    path.write_text(json.dumps({"prompt": reference}) + "\n", encoding="utf8")
    example, reason = inspect_example(row(response=row()["response"] + "\n" + reference), benchmark_ngrams([path]))
    assert example is None
    assert reason == "benchmark_15_word_overlap"


def test_scope_and_syntax_filters():
    cases = [
        (row(response="Use this code.\n```python\nimport requests\ndef fetch(url):\n    return requests.get(url)\n```"), "external_or_io_import"),
        (row(response="Use this code.\n```python\ndef doubled(n):\nreturn n * 2\n```"), "python_syntax"),
        (row(prompt="Solve this official HumanEval programming benchmark question."), "benchmark_name"),
        (row(seed="not-a-sha1"), "missing_seed_identity"),
    ]
    for source, expected in cases:
        example, reason = inspect_example(source, set())
        assert example is None and reason == expected


def test_groups_join_seed_numeric_prompt_and_identical_solution():
    rows = [
        row(1, seed="a" * 40),
        row(2, seed="a" * 40, prompt="Write a Python function computing the product of two numbers."),
        row(3, prompt="Write a Python function with numeric variant number 20."),
        row(4, prompt="Write a Python function with numeric variant number 30."),
    ]
    records = [inspect_example(source, set())[0] for source in rows]
    train, dev, info = split_examples(copy.deepcopy(records), 0.2, 1337)
    assert info["groups"] == 1
    assert len(train) + len(dev) == 1
    assert info["duplicate_prompt_or_solution"] == 3
    train2, dev2, info2 = split_examples(copy.deepcopy(records), 0.2, 1337)
    assert (train, dev, info) == (train2, dev2, info2)
