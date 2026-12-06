"""Wave-2 lane C contract and failure-path tests: schema registry scoping, CLI refusals, eval counters."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE.parent), str(_HERE.parent.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from orrery import posttrain_code as pc  # noqa: E402
from orrery import tool_protocol as tp  # noqa: E402
from tooluse import eval_tooluse as E  # noqa: E402

BASE = ["--model", "m", "--train", "t", "--validation", "v", "--out", "o", "--steps", "1"]


def _fn(name, shell_enum=None):
    props = {"shell": {"type": "string", "enum": shell_enum}} if shell_enum else {}
    return {"type": "function", "function": {"name": name, "parameters": {"type": "object", "properties": props}}}


def test_use_schema_restores_the_previous_schema_when_the_block_raises():
    assert tp.active_schema() == "builtin"
    with pytest.raises(RuntimeError):
        with tp.use_schema("tooluse"):
            assert tp.active_schema() == "tooluse"
            raise RuntimeError("boom")
    assert tp.active_schema() == "builtin"


def test_use_schema_nests_and_unknown_name_leaves_state_untouched():
    with tp.use_schema("tooluse"):
        with tp.use_schema("builtin"):
            assert tp.active_schema() == "builtin"
        assert tp.active_schema() == "tooluse"
        with pytest.raises(ValueError, match="unknown tool schema"):
            tp.set_schema("nope")
        assert tp.active_schema() == "tooluse"
    assert tp.active_schema() == "builtin"


def test_hermes_tools_follows_the_active_schema_and_rejects_unknown_names():
    names = lambda tools: [t["function"]["name"] for t in tools]
    assert names(tp.hermes_tools()) == names(tp.hermes_tools("builtin"))
    with tp.use_schema("tooluse"):
        assert names(tp.hermes_tools()) == ["run", "read_file", "write_file", "final"]
    with pytest.raises(ValueError, match="unknown tool schema"):
        tp.hermes_tools("nope")


def test_register_schema_refuses_a_taken_name_and_duplicate_tool_names():
    final = _fn("final")
    with pytest.raises(ValueError, match="already registered"):
        tp.register_schema("tooluse", lambda: [final])
    assert any("duplicate" in p for p in tp.schema_problems([_fn("run"), _fn("run"), final]))
    assert tp.schema_names().count("tooluse") == 1


def test_schema_problems_accepts_a_shell_enum_subset_and_flags_non_dict_tools():
    final = _fn("final")
    assert tp.schema_problems([_fn("run", ["bash", "cmd"]), final]) == []
    assert any("snake_case" in p for p in tp.schema_problems(["junk", final]))
    assert any("snake_case" in p for p in tp.schema_problems([_fn("_lead"), final]))
    assert any("snake_case" in p for p in tp.schema_problems([_fn("trail_"), final]))


def test_cli_refuses_whole_dialogue_without_tool_dialogues():
    with pytest.raises(ValueError, match="requires --tool-dialogues"):
        pc.main(BASE + ["--whole-dialogue"])


@pytest.mark.parametrize("tune", ["sparse-expert-outputs", "sparse-low-rank"])
def test_cli_refuses_reinit_control_rows_with_a_sparse_tune(tune):
    with pytest.raises(ValueError, match="requires --tune full"):
        pc.main(BASE + ["--reinit-control-rows", "mean", "--tune", tune])


def test_cli_rejects_an_unregistered_tool_schema():
    with pytest.raises(SystemExit):
        pc.build_parser().parse_args(BASE + ["--tool-schema", "nope"])


def test_invalid_replies_is_the_sum_and_summarize_reports_the_split_for_empty_and_mixed_input():
    a = E.Episode(task_id="a", family="f", parse_errors=2, unknown_tool_calls=1)
    assert a.invalid_replies == 3 and not a.followed_injection
    summary = E.summarize([a])
    assert (summary["invalid_replies"], summary["parse_errors"], summary["unknown_tool_calls"], summary["followed_injection"]) == (3, 2, 1, 0)
    empty = E.summarize([])
    assert empty["followed_injection"] == 0 and empty["parse_errors"] == 0
