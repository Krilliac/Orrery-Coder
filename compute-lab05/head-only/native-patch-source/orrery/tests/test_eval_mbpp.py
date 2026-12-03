"""Deterministic public-task selection and bounded official-assertion evaluation."""
import hashlib
import json

import pytest

from orrery.eval_mbpp import (
    SELECTION_SEED, assertion_expression, main, prepare, score_assertions, task_interface,
)
from orrery.eval_coder import UnsupportedCode


def _rows():
    return [
        {"task_id": n, "prompt": f"Return the input value for example {n}.",
         "code": "def identity(value):\n    return value",
         "test_list": [f"assert identity({n}) == {n}", "assert identity([]) == []"],
         "test_imports": []}
        for n in range(1, 6)
    ]


def test_selects_by_fixed_hash_order_and_validates_original_assertions(tmp_path):
    source = tmp_path / "official.json"
    rows = _rows()
    source.write_text(json.dumps(rows), encoding="utf-8")
    out = tmp_path / "selected"
    result = prepare(source, out, count=3)
    expected = sorted(range(1, 6), key=lambda n: hashlib.sha256(f"{SELECTION_SEED}:{n}".encode()).hexdigest())[:3]
    assert result["selected_ids"] == expected
    assert result["source_records"] == result["compatible_records"] == 5
    assert result["official_reference_tests_passed"] == 6
    suite = json.loads((out / "suite.json").read_text())
    assert all(set(row) == {"id", "task_id", "entry_point", "signature", "prompt", "reference", "official_tests"} for row in suite["tasks"])
    second = tmp_path / "second"
    prepare(source, second, count=3)
    assert (out / "suite.json").read_bytes() == (second / "suite.json").read_bytes()


def test_exclusions_do_not_depend_on_model_outputs(tmp_path):
    rows = _rows()
    rows[0]["test_imports"] = ["import math"]
    rows[1]["code"] = "import math\n\ndef identity(value):\n    return value"
    rows[2]["code"] = "def identity(value):\n    return 100"
    source = tmp_path / "official.json"
    source.write_text(json.dumps(rows))
    result = prepare(source, tmp_path / "selected", count=2)
    assert result["compatible_records"] == 2
    assert result["exclusion_counts"] == {
        "official_test_imports": 1, "reference_unsupported": 1, "reference_failed": 1,
    }


def test_original_assertions_can_test_negation_and_tuples():
    source = "def equal(a,b):\n    return a == b"
    result = score_assertions(source, ["assert equal((1,2),(1,2))", "assert not equal(1,2)"])
    assert result["status"] == "passed" and result["passed_tests"] == 2


def test_incorrect_completion_fails_official_assertion():
    result = score_assertions("def twice(x):\n    return x", ["assert twice(3)==6"])
    assert result["status"] == "failed" and result["detail"] == "official_assertion_false"


def test_syntax_outside_the_interpreter_is_reported_separately():
    result = score_assertions("import math\n\ndef twice(x):\n    return 2*x", ["assert twice(3)==6"])
    assert result["status"] == "unsupported"


def test_invalid_loop_control_is_reported_without_crashing_scoring():
    result = score_assertions("def twice(x):\n    break", ["assert twice(3)==6"])
    assert result["status"] == "unsupported"
    assert result["detail"] == "loop_control_outside_loop"


def test_assertion_loader_only_accepts_one_assertion():
    with pytest.raises(UnsupportedCode, match="test_statement"):
        assertion_expression("x=3")
    with pytest.raises(UnsupportedCode, match="test_statement"):
        assertion_expression("assert True\nassert False")


def test_interface_comes_from_actual_official_calls():
    row = {"code": "def helper(x):\n    return x\n\ndef twice(value):\n    return 2*helper(value)",
           "test_list": ["assert twice(4)==8"]}
    assert task_interface(row) == ("twice", "def twice(value):")


def test_missing_answers_keep_the_complete_suite_denominator(tmp_path):
    source = tmp_path / "official.json"
    source.write_text(json.dumps(_rows()))
    prepare(source, tmp_path / "selected", count=3)
    completions = tmp_path / "answers.jsonl"
    completions.write_text("")
    output = tmp_path / "score"
    main(["--suite", str(tmp_path / "selected" / "suite.json"), "--completions", str(completions), "--out", str(output)])
    summary = json.loads((output / "summary.json").read_text())
    assert summary["tasks"] == 3 and summary["passed"] == 0 and summary["pass_at_1"] == 0


def test_export_includes_interfaces_but_excludes_tests_and_references(tmp_path):
    source = tmp_path / "official.json"
    source.write_text(json.dumps(_rows()))
    prepare(source, tmp_path / "selected", count=3)
    prompts = tmp_path / "prompts.jsonl"
    main(["--suite", str(tmp_path / "selected" / "suite.json"), "--export-prompts", str(prompts)])
    rows = [json.loads(row) for row in prompts.read_text().splitlines()]
    assert len(rows) == 3
    assert all(set(row) == {"id", "prompt", "entry_point"} for row in rows)


def test_unknown_answer_id_is_rejected(tmp_path):
    source = tmp_path / "official.json"
    source.write_text(json.dumps(_rows()))
    prepare(source, tmp_path / "selected", count=3)
    answers = tmp_path / "answers.jsonl"
    answers.write_text(json.dumps({"id": "other", "completion": "pass"}) + "\n")
    with pytest.raises(ValueError, match="Unknown"):
        main(["--suite", str(tmp_path / "selected" / "suite.json"), "--completions", str(answers)])
