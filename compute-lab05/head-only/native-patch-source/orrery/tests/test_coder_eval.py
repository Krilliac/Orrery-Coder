"""Functional and bounded-language checks for the local coding evaluator."""
from pathlib import Path
import json

import pytest

from orrery.eval_coder import (
    Interpreter, ResourceLimit, UnsupportedCode, load_tasks, main, score_one,
)


@pytest.mark.parametrize("task", load_tasks(), ids=lambda task: task["id"])
def test_heldout_reference_passes_all_independent_cases(task):
    result = score_one(task, task["reference"])
    assert result["status"] == "passed", result
    assert result["passed_tests"] == len(task["tests"])


def test_holdout_does_not_give_partial_credit_for_wrong_edge_case():
    task = next(task for task in load_tasks() if task["entry_point"] == "run_lengths")
    result = score_one(task, "def run_lengths(text):\n    return []")
    assert result["status"] == "failed"
    assert result["passed_tests"] == 1


def test_missing_entrypoint_is_a_failed_answer():
    task = load_tasks()[0]
    result = score_one(task, "def unrelated(value):\n    return value")
    assert result["status"] == "failed"
    assert result["detail"] == "NameError"


def test_import_is_explicitly_unsupported():
    with pytest.raises(UnsupportedCode, match="Import"):
        Interpreter("import math\n\ndef square(x):\n    return x*x")


def test_functions_do_not_need_python_execution(monkeypatch):
    import builtins
    monkeypatch.setattr(builtins, "eval", lambda *args, **kwargs: pytest.fail("eval used"))
    monkeypatch.setattr(builtins, "exec", lambda *args, **kwargs: pytest.fail("exec used"))
    result = Interpreter("def result(values):\n    return [n*n for n in values if n>0]").function("result", [[-1, 0, 2, 3]])
    assert result == [4, 9]


def test_bounded_iteration():
    program = Interpreter("def result():\n    while True:\n        pass", max_ops=30)
    with pytest.raises(ResourceLimit):
        program.function("result", [])


def test_range_budget_is_checked_before_materializing():
    program = Interpreter("def result():\n    return list(range(5000))")
    with pytest.raises(ResourceLimit, match="range_length"):
        program.function("result", [])


def test_sequence_budget_is_checked_before_multiplication():
    program = Interpreter("def result():\n    return [0]*5000")
    with pytest.raises(ResourceLimit, match="sequence_multiply"):
        program.function("result", [])


def test_integer_budget():
    program = Interpreter("def result():\n    return 2**5000")
    with pytest.raises(ResourceLimit):
        program.function("result", [])


def test_mutating_comprehension_scope_does_not_leak():
    program = Interpreter("def result():\n    x=4\n    values=[x for x in range(3)]\n    return [x,values]")
    assert program.function("result", []) == [4, [0, 1, 2]]


def test_recursive_function_has_depth_budget():
    program = Interpreter("def result(value):\n    return result(value+1)")
    with pytest.raises(ResourceLimit, match="call_depth"):
        program.function("result", [0])


def test_prompts_export_has_no_reference_or_hidden_tests(tmp_path):
    path = tmp_path / "prompts.jsonl"
    main(["--split", "dev", "--export-prompts", str(path)])
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 8
    assert all(set(row) == {"id", "prompt", "entry_point"} for row in rows)
    assert all(row["id"].startswith("dev-") for row in rows)


def test_missing_completions_count_in_denominator(tmp_path):
    path = tmp_path / "completions.jsonl"
    path.write_text("", encoding="utf-8")
    main(["--split", "dev", "--completions", str(path), "--out", str(tmp_path / "results")])
    summary = json.loads((tmp_path / "results" / "summary.json").read_text())
    assert summary["tasks"] == 8 and summary["passed"] == 0 and summary["pass_at_1"] == 0


def test_duplicate_completion_id_is_refused(tmp_path):
    path = tmp_path / "completions.jsonl"
    row = json.dumps({"id": "dev-01", "completion": "def sum_squares(x):\n    return 0"})
    path.write_text(row + "\n" + row + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        main(["--split", "dev", "--completions", str(path)])


def test_markdown_python_code_is_accepted():
    task = load_tasks()[0]
    answer = "Here is the function.\n" + chr(96)*3 + "python\n" + task["reference"] + "\n" + chr(96)*3
    assert score_one(task, answer)["status"] == "passed"
