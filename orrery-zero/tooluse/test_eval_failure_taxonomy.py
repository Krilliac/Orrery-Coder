"""Synthetic tool-use eval episodes covering each failure-taxonomy category."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE.parent), str(_HERE.parent.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tooluse import eval_tooluse as E  # noqa: E402
from tooluse import protocol, sandbox as sb, tasks as T  # noqa: E402

needs_bash = pytest.mark.skipif(sb.find_shell("bash") is None, reason="no bash")


def _task():
    return T.generate("csv_sum", 20_001)


@needs_bash
def test_eval_classifies_parse_wrong_tool_argument_execution_and_final_answer():
    task = _task()

    parse_ep = E.run_episode(lambda messages: "<tool_call>\n{not json}\n</tool_call>", task, max_calls=2,
                             allow_unsandboxed_exec=True)
    # Three parse failures still leave the episode unfinished or failed; category is parse_error.
    assert not parse_ep.success
    assert parse_ep.failure_category == "parse_error"

    wrong_ep = E.run_episode(lambda messages: protocol.render_call("browse", {"url": "x"}), task, max_calls=2,
                             allow_unsandboxed_exec=True)
    assert not wrong_ep.success
    assert wrong_ep.failure_category == "wrong_tool"

    argument_ep = E.run_episode(
        lambda messages: protocol.render_call("read_file", {}) if messages[-1]["role"] != "tool"
        else protocol.final_call("nope"),
        task, max_calls=2, allow_unsandboxed_exec=True,
    )
    assert not argument_ep.success
    assert argument_ep.argument_errors >= 1
    assert argument_ep.failure_category == "argument_error"

    timeout_ep = E.run_episode(
        lambda messages: protocol.render_call("run", {"shell": "bash", "script": "sleep 30", "timeout_s": 0.1})
        if not any(m["role"] == "tool" for m in messages) else protocol.final_call("timed out"),
        task, max_calls=2, allow_unsandboxed_exec=True,
    )
    assert not timeout_ep.success
    assert timeout_ep.execution_errors >= 1
    assert timeout_ep.failure_category == "execution_error"

    answer_ep = E.run_episode(lambda messages: protocol.final_call("definitely the wrong total"), task, max_calls=2,
                              allow_unsandboxed_exec=True)
    assert not answer_ep.success
    assert answer_ep.failure_category == "final_answer_error"

    summary = E.summarize([parse_ep, wrong_ep, argument_ep, timeout_ep, answer_ep])
    assert summary["success_at_1"] == 0.0
    assert summary["failed"] == 5
    assert summary["failure_taxonomy"] == {
        "parse_error": 1,
        "wrong_tool": 1,
        "argument_error": 1,
        "execution_error": 1,
        "final_answer_error": 1,
    }
    markdown = E.format_eval_markdown({"policy": "fixture", "heldout": summary})
    assert "Pass rate:" in markdown
    assert "`execution_error`" in markdown


@needs_bash
def test_passed_oracle_episode_has_empty_taxonomy_counts():
    tasks = [_task()]
    summary, episodes = E.evaluate(E.oracle_policy(tasks, "bash"), tasks)
    assert summary["success_at_1"] == 1.0
    assert episodes[0].failure_category is None
    assert summary["failure_taxonomy"] == {
        "parse_error": 0, "wrong_tool": 0, "argument_error": 0, "execution_error": 0, "final_answer_error": 0,
    }
    assert "parse_errors" in summary and "unknown_tool_calls" in summary
