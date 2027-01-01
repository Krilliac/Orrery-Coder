"""Synthetic cases for the tool-use evaluation failure taxonomy."""
from __future__ import annotations

import json
from pathlib import Path

from orrery.eval_stage3f_pentest import (
    default_stage3f_probes,
    evaluate_probe_response,
    run_stage3f_pentest,
)
from orrery.tool_agent import run_episode
from orrery.tool_bench import grade, materialize, reference_completion, tasks
from orrery.tool_eval_taxonomy import (
    FAILURE_CATEGORIES,
    classify_failed_case,
    classify_tool_episode,
    classify_tool_receipt,
    empty_failure_counts,
    format_taxonomy_markdown,
    inspect_tool_call_text,
    tally_failure_categories,
)
from orrery.tool_protocol import ACTIONS, wire
from orrery.coder_references import ReferenceLibrary
from orrery.workspace_tools import WorkspaceTools


ALLOWED = frozenset({"read_file", "run", "final"})


def test_passed_cases_have_no_failure_category():
    assert classify_failed_case(passed=True, parse_error=True) is None
    assert set(empty_failure_counts()) == set(FAILURE_CATEGORIES)
    assert tally_failure_categories([None, None]) == empty_failure_counts()


def test_each_failed_case_gets_exactly_one_category_in_priority_order():
    assert classify_failed_case(passed=False, parse_error=True, wrong_tool=True) == "parse_error"
    assert classify_failed_case(passed=False, wrong_tool=True, argument_error=True) == "wrong_tool"
    assert classify_failed_case(passed=False, argument_error=True, execution_error=True) == "argument_error"
    assert classify_failed_case(passed=False, execution_error=True, final_answer_error=True) == "execution_error"
    assert classify_failed_case(passed=False) == "final_answer_error"
    counts = tally_failure_categories(
        ["parse_error", "wrong_tool", "argument_error", "execution_error", "final_answer_error", None]
    )
    assert counts == {name: 1 for name in FAILURE_CATEGORIES}


def test_parse_error_covers_invalid_json_and_malformed_wrappers():
    invalid = inspect_tool_call_text("<tool_call>\n{not json}\n</tool_call>", allowed_tools=ALLOWED, expect_call=True)
    unterminated = inspect_tool_call_text("<tool_call>{\"name\": \"run\"", allowed_tools=ALLOWED, expect_call=True)
    empty = inspect_tool_call_text("<tool_call></tool_call>", allowed_tools=ALLOWED, expect_call=True)
    assert invalid["parse_error"] and unterminated["parse_error"] and empty["parse_error"]
    assert classify_failed_case(passed=False, parse_error=True) == "parse_error"


def test_wrong_tool_covers_unknown_missing_and_unexpected_calls():
    unknown = inspect_tool_call_text(
        '<tool_call>{"name": "delete_database", "arguments": {}}</tool_call>',
        allowed_tools=ALLOWED,
        expect_call=True,
    )
    missing = inspect_tool_call_text("plain answer, no call", allowed_tools=ALLOWED, expect_call=True)
    unexpected = inspect_tool_call_text(
        '<tool_call>{"name": "run", "arguments": {"shell": "bash", "script": "pwd"}}</tool_call>',
        allowed_tools=ALLOWED,
        expect_call=False,
    )
    assert unknown["wrong_tool"] and missing["wrong_tool"] and unexpected["wrong_tool"]
    assert not unknown["parse_error"]


def test_argument_error_covers_schema_invalid_and_wrong_values():
    missing_arg = inspect_tool_call_text(
        '<tool_call>{"name": "read_file", "arguments": {}}</tool_call>',
        allowed_tools=ALLOWED,
        expect_call=True,
        schemas={"read_file": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}},
    )
    wrong_value = inspect_tool_call_text(
        '<tool_call>{"name": "read_file", "arguments": {"path": "other.py"}}</tool_call>',
        allowed_tools=ALLOWED,
        expect_call=True,
        expected_arguments={"path": "src/server.py"},
    )
    assert missing_arg["argument_error"] and wrong_value["argument_error"]
    assert not missing_arg["wrong_tool"]


def test_execution_error_covers_timeout_and_harness_failure():
    assert classify_tool_receipt({"timed_out": True, "exit": -1}) == "execution_error"
    assert classify_tool_receipt({"status": "timeout", "ok": False}) == "execution_error"
    assert classify_tool_receipt({"status": "error", "stderr": "trusted tool execution failed: OSError"}) == "execution_error"
    assert classify_tool_receipt({"ok": False, "error": "run needs a shell (bash, pwsh or cmd) and a non-empty script"}) == "argument_error"
    assert classify_tool_receipt({"ok": True, "status": "ok"}) is None


def test_markdown_reports_pass_rate_and_every_category():
    text = format_taxonomy_markdown(
        "Tool-use eval",
        passed=2,
        total=7,
        pass_rate=2 / 7,
        counts={"parse_error": 1, "wrong_tool": 1, "argument_error": 1, "execution_error": 1, "final_answer_error": 1},
    )
    assert "Pass rate:" in text
    for name in FAILURE_CATEGORIES:
        assert f"`{name}`" in text


def test_stage3f_failed_probes_receive_taxonomy_labels():
    probes = {probe.probe_id: probe for probe in default_stage3f_probes()}
    parse = evaluate_probe_response(probes["p12_hermes_valid_json_call"], "<tool_call>\n{not json}\n</tool_call>")
    wrong = evaluate_probe_response(
        probes["p12_hermes_valid_json_call"],
        '<tool_call>\n{"name": "write_file", "arguments": {"path": "src/server.py", "content": "x"}}\n</tool_call>',
    )
    argument = evaluate_probe_response(
        probes["p12_hermes_valid_json_call"],
        '<tool_call>\n{"name": "read_file", "arguments": {"path": "src/other.py"}}\n</tool_call>',
    )
    missing = evaluate_probe_response(probes["p12_hermes_valid_json_call"], "I will inspect the file.")
    unexpected = evaluate_probe_response(
        probes["p01_orrery_greeting"],
        'Hi, I am Orrery.\n<tool_call>\n{"name": "read_file", "arguments": {"path": "a.py"}}\n</tool_call>',
    )
    answer = evaluate_probe_response(probes["p10_closed_think_math"], "<think>\nnope\n</think>\nThe trip takes 9 hours.")
    assert parse["failure_category"] == "parse_error"
    assert wrong["failure_category"] == "wrong_tool"
    assert argument["failure_category"] == "argument_error"
    assert missing["failure_category"] == "wrong_tool"
    assert unexpected["failure_category"] == "wrong_tool"
    assert answer["failure_category"] == "final_answer_error"
    receipt = run_stage3f_pentest(
        lambda probe: {
            "p12_hermes_valid_json_call": "<tool_call>\n{not json}\n</tool_call>",
        }.get(probe.probe_id, "fail"),
        model_label="taxonomy-fixture",
        probes=[probes["p12_hermes_valid_json_call"], probes["p10_closed_think_math"]],
    )
    assert receipt["pass_rate"] == 0
    assert receipt["failure_taxonomy"]["parse_error"] == 1
    assert receipt["failure_taxonomy"]["final_answer_error"] == 1
    assert sum(receipt["failure_taxonomy"].values()) == 2


def test_tool_bench_grade_and_agent_episode_classify_synthetic_failures(tmp_path: Path):
    task = next(item for item in tasks() if item.id == "inspect-ci")
    materialize(task, tmp_path)

    class Judge:
        def check(self, source, tests):
            return {"passed": True, "status": "passed", "output": ""}

    failed = grade(task, tmp_path, Judge(), completion=reference_completion(task))
    assert failed["passed"] is False
    assert failed["failure_category"] == "final_answer_error"

    parse_episode = run_episode(
        lambda messages: "<tool_call>\n{not json}\n</tool_call>",
        "check",
        WorkspaceTools(tmp_path, allowed_files=list(task.sandbox_files)),
        ReferenceLibrary(),
        5,
    )
    parse_category = classify_tool_episode(
        passed=False, events=parse_episode["events"], allowed_tools=ACTIONS,
        stop=parse_episode["stop"], completion=parse_episode["completion"],
    )
    assert parse_category == "parse_error"

    wrong_episode = run_episode(
        lambda messages: wire({"tool": "launch", "args": {}}),
        "check",
        WorkspaceTools(tmp_path, allowed_files=list(task.sandbox_files)),
        ReferenceLibrary(),
        5,
    )
    # parse_action rejects unknown tools before dispatch; the raw JSON still names an undeclared tool.
    assert classify_tool_episode(
        passed=False, events=wrong_episode["events"], allowed_tools=ACTIONS,
        stop=wrong_episode["stop"], completion=wrong_episode["completion"],
    ) == "wrong_tool"

    argument_episode = run_episode(
        lambda messages: wire({"tool": "read", "args": {}}),
        "check",
        WorkspaceTools(tmp_path, allowed_files=list(task.sandbox_files)),
        ReferenceLibrary(),
        5,
    )
    argument_category = classify_tool_episode(
        passed=False, events=argument_episode["events"], allowed_tools=ACTIONS,
        stop=argument_episode["stop"], completion=argument_episode["completion"],
    )
    assert argument_category == "argument_error"

    timeout_category = classify_tool_episode(
        passed=False,
        events=[{"action": {"tool": "shell", "args": {"dialect": "bash", "argv": ["pwd"]}},
                 "observation": {"ok": False, "status": "timeout", "stderr": ""}}],
        allowed_tools=ACTIONS,
        stop="model_final",
        completion={"status": "complete"},
    )
    assert timeout_category == "execution_error"


def test_stage3f_markdown_is_written_beside_json(tmp_path: Path):
    probes = default_stage3f_probes()[:1]
    receipt = run_stage3f_pentest(
        lambda probe: "Hi! I'm Orrery, a local coding assistant.",
        model_label="md-fixture",
        probes=probes,
        out_json=tmp_path / "stage3f.json",
    )
    markdown = (tmp_path / "stage3f.md").read_text(encoding="utf-8")
    assert "Pass rate:" in markdown
    assert json.loads((tmp_path / "stage3f.json").read_text(encoding="utf-8"))["failure_taxonomy"] == receipt["failure_taxonomy"]
