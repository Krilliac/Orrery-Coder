"""Functional and bounded-language checks for the local coding evaluator."""
from pathlib import Path
import json

import pytest

from orrery.eval_coder import (
    Interpreter, ResourceLimit, UnsupportedCode, WallTimeLimit, load_tasks, main, score_one,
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


def test_missing_completions_are_refused_by_default(tmp_path):
    path = tmp_path / "completions.jsonl"
    path.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="no completion"):
        main(["--split", "dev", "--completions", str(path), "--out", str(tmp_path / "results")])
    assert not (tmp_path / "results").exists()


def test_allowed_missing_completions_are_reported_and_count_in_denominator(tmp_path):
    path = tmp_path / "completions.jsonl"
    dev = [task for task in load_tasks() if task["split"] == "dev"]
    path.write_text(json.dumps({"id": dev[0]["id"], "completion": dev[0]["reference"]}) + "\n", encoding="utf-8")
    main(["--split", "dev", "--completions", str(path), "--allow-missing", "--out", str(tmp_path / "results")])
    summary = json.loads((tmp_path / "results" / "summary.json").read_text())
    assert summary["tasks"] == 8 and summary["passed"] == 1 and summary["pass_at_1"] == 1 / 8
    assert summary["missing"] == 7
    rows = [json.loads(line) for line in (tmp_path / "results" / "results.jsonl").read_text().splitlines()]
    assert sum(r["status"] == "missing" and r["detail"] == "missing_completion" for r in rows) == 7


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


TASK = {"id": "t", "entry_point": "f", "tests": [{"args": [[3, 1, 2]], "expected": 1}]}


@pytest.mark.parametrize("source", [
    "def f(d):\n    m = {1: 1}\n    for k in m:\n        m[k + 1] = 0\n    return 0",
    "def f(d):\n    s = {1}\n    for k in s:\n        s.add(k + 1)\n    return 0",
])
def test_runtime_error_from_candidate_code_is_a_failed_answer_not_an_abort(source):
    result = score_one(TASK, source)
    assert result["status"] == "failed" and result["detail"] == "RuntimeError"


def test_float_infinity_sentinel_passes_a_min_tracking_solution():
    source = ("def f(values):\n    best = float('inf')\n    for v in values:\n"
              "        if v < best:\n            best = v\n    return best")
    assert score_one(TASK, source)["status"] == "passed"
    assert Interpreter("def f():\n    return float('-inf')").function("f", []) == float("-inf")


def test_nan_is_still_rejected():
    result = score_one(TASK, "def f(values):\n    return float('inf') - float('inf')")
    assert result["status"] == "resource_limit" and result["detail"] == "nonfinite_number"


def test_wall_clock_is_a_separate_timeout_status_not_the_op_budget():
    # Deterministic: a negative wall budget fires on the first tick regardless of host speed.
    with pytest.raises(WallTimeLimit):
        Interpreter("def f():\n    return 1", seconds=-1.0).function("f", [])
    with pytest.raises(ResourceLimit, match="operation_or_time_budget") as caught:
        Interpreter("def f():\n    return 1", max_ops=0, seconds=-1.0).function("f", [])
    assert not isinstance(caught.value, WallTimeLimit)


def test_score_one_reports_wall_time_as_timeout(monkeypatch):
    import orrery.eval_coder as ec

    monkeypatch.setattr(ec.Interpreter.__init__, "__defaults__", (200_000, -1.0))
    result = score_one(TASK, "def f(values):\n    return 1")
    assert result["status"] == "timeout" and result["detail"] == "wall_time"


def test_op_budget_alone_decides_resource_limit_and_default_wall_is_generous():
    from orrery.eval_coder import WALL_SAFETY_SECONDS

    assert WALL_SAFETY_SECONDS >= 10.0
    result = score_one(TASK, "def f(values):\n    while True:\n        pass")
    assert result["status"] == "resource_limit" and result["detail"] == "operation_or_time_budget"
