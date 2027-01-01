"""Failure taxonomy for tool-use evaluations that score ``<tool_call>`` outputs.

Each failed case is classified as exactly one of:

* ``parse_error``: no/invalid ``<tool_call>`` JSON or a malformed wrapper
* ``wrong_tool``: valid JSON but the wrong or unknown function, a call when none
  was needed, or a missing call when one was needed
* ``argument_error``: the right tool with schema-invalid or wrong argument values
* ``execution_error``: a valid call whose tool execution failed or timed out in
  the harness
* ``final_answer_error``: tool calls were fine, but the final assistant answer is
  wrong or ungrounded

Passed cases have no category. Counts always include every category key so JSON
and markdown receipts stay comparable across runs.
"""
from __future__ import annotations

import json
from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import Any

from orrery import formats

FAILURE_CATEGORIES: tuple[str, ...] = (
    "parse_error",
    "wrong_tool",
    "argument_error",
    "execution_error",
    "final_answer_error",
)

_PRIORITY = {name: index for index, name in enumerate(FAILURE_CATEGORIES)}

_JSON_TYPE = {
    "string": str,
    "object": dict,
    "array": list,
    "boolean": bool,
}


def empty_failure_counts() -> dict[str, int]:
    """Zero counts for every taxonomy category, in canonical order."""
    return {name: 0 for name in FAILURE_CATEGORIES}


def require_category(value: str) -> str:
    if value not in _PRIORITY:
        raise ValueError(f"unknown failure category {value!r}")
    return value


def pick_failure_category(signals: Iterable[str | None]) -> str | None:
    """Return the highest-priority category among ``signals``, or None."""
    chosen: str | None = None
    chosen_rank = len(FAILURE_CATEGORIES)
    for signal in signals:
        if signal is None:
            continue
        rank = _PRIORITY[require_category(signal)]
        if rank < chosen_rank:
            chosen, chosen_rank = signal, rank
    return chosen


def classify_failed_case(
    *,
    passed: bool,
    parse_error: bool = False,
    wrong_tool: bool = False,
    argument_error: bool = False,
    execution_error: bool = False,
    final_answer_error: bool = False,
) -> str | None:
    """Classify one scored case. Passed cases return None; failed cases get exactly one category."""
    if passed:
        return None
    picked = pick_failure_category(
        (
            "parse_error" if parse_error else None,
            "wrong_tool" if wrong_tool else None,
            "argument_error" if argument_error else None,
            "execution_error" if execution_error else None,
            "final_answer_error" if final_answer_error else None,
        )
    )
    return picked or "final_answer_error"


def tally_failure_categories(categories: Iterable[str | None]) -> dict[str, int]:
    """Count failed-case categories. ``None`` entries (passes) are ignored."""
    counts = empty_failure_counts()
    for category in categories:
        if category is None:
            continue
        counts[require_category(category)] += 1
    return counts


def hermes_schema_index(tools: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Map tool name -> JSON-schema ``parameters`` object from Hermes tool declarations."""
    index: dict[str, dict[str, Any]] = {}
    for tool in tools:
        function = tool.get("function") if isinstance(tool, Mapping) else None
        if not isinstance(function, Mapping):
            continue
        name = function.get("name")
        parameters = function.get("parameters")
        if isinstance(name, str) and name and isinstance(parameters, Mapping):
            index[name] = dict(parameters)
    return index


def argument_schema_problems(arguments: Any, schema: Mapping[str, Any] | None) -> list[str]:
    """Return schema problems for one arguments object. Empty means the arguments match."""
    if not isinstance(arguments, dict):
        return ["arguments must be a JSON object"]
    if not isinstance(schema, Mapping):
        return []
    problems: list[str] = []
    required = schema.get("required") or ()
    properties = schema.get("properties") if isinstance(schema.get("properties"), Mapping) else {}
    for key in required:
        if key not in arguments:
            problems.append(f"missing required argument {key}")
    for key, value in arguments.items():
        spec = properties.get(key) if isinstance(properties, Mapping) else None
        if not isinstance(spec, Mapping):
            continue
        expected = spec.get("type")
        if expected == "number":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                problems.append(f"argument {key} must be a number")
        elif expected == "integer":
            if isinstance(value, bool) or not isinstance(value, int):
                problems.append(f"argument {key} must be an integer")
        elif expected in _JSON_TYPE and not isinstance(value, _JSON_TYPE[expected]):
            problems.append(f"argument {key} must be a {expected}")
        enum = spec.get("enum")
        if isinstance(enum, list) and value not in enum:
            problems.append(f"argument {key} is not an allowed value")
        if expected == "array" and isinstance(value, list):
            item_spec = spec.get("items")
            if isinstance(item_spec, Mapping) and item_spec.get("type") == "string":
                if any(not isinstance(item, str) for item in value):
                    problems.append(f"argument {key} must be an array of strings")
    return problems


def inspect_tool_call_text(
    text: str,
    *,
    allowed_tools: Collection[str],
    expect_call: bool | None = None,
    expected_names: Collection[str] | None = None,
    schemas: Mapping[str, Mapping[str, Any]] | None = None,
    expected_arguments: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Inspect one assistant reply and return parse/tool/argument signals.

    ``expect_call`` True means a tool call was required, False means a call was
    forbidden, and None means either a call or a plain answer is allowed.
    """
    raw = text if isinstance(text, str) else ""
    calls = formats.parse_tool_calls(raw) if isinstance(text, str) else []
    parse_error = False
    wrong_tool = False
    argument_error = False
    parsed: list[dict[str, Any]] = []
    if any("error" in call for call in calls):
        parse_error = True
    else:
        parsed = [call for call in calls if "name" in call]
    if not parse_error:
        if expect_call is True and not parsed:
            wrong_tool = True
        elif expect_call is False and parsed:
            wrong_tool = True
        for call in parsed:
            name = call.get("name")
            arguments = call.get("arguments")
            if not isinstance(name, str) or name not in allowed_tools:
                wrong_tool = True
                continue
            if expected_names is not None and name not in expected_names:
                wrong_tool = True
                continue
            schema = schemas.get(name) if isinstance(schemas, Mapping) else None
            if argument_schema_problems(arguments, schema):
                argument_error = True
            if expected_arguments is not None and isinstance(arguments, Mapping):
                for key, want in expected_arguments.items():
                    if arguments.get(key) != want:
                        argument_error = True
    return {
        "parse_error": parse_error,
        "wrong_tool": wrong_tool,
        "argument_error": argument_error,
        "calls": parsed,
    }


def classify_action_parse_failure(raw: str, error: str, allowed_tools: Collection[str]) -> str:
    """Classify a ``parse_action`` / harness parse failure into one taxonomy category."""
    text = raw.strip() if isinstance(raw, str) else ""
    message = error if isinstance(error, str) else ""
    if "Invalid final answer" in message:
        return "argument_error"
    inspected = inspect_tool_call_text(text, allowed_tools=allowed_tools, expect_call=None)
    if inspected["parse_error"]:
        return "parse_error"
    if inspected["wrong_tool"]:
        return "wrong_tool"
    if inspected["argument_error"]:
        return "argument_error"
    payload = _loads_action_object(text)
    if payload is not None:
        name = payload.get("tool") or payload.get("name")
        arguments = payload.get("args") if "args" in payload else payload.get("arguments")
        if isinstance(name, str) and name and name not in allowed_tools:
            return "wrong_tool"
        if isinstance(name, str) and name in allowed_tools and not isinstance(arguments, dict):
            return "argument_error"
        if isinstance(name, str) and name == "final":
            return "argument_error"
    if "<tool_call>" in text or "</tool_call>" in text:
        return "parse_error"
    return "parse_error"


def classify_tool_episode(
    *,
    passed: bool,
    events: Sequence[Mapping[str, Any]] = (),
    allowed_tools: Collection[str],
    stop: str = "",
    completion: Mapping[str, Any] | None = None,
) -> str | None:
    """Classify one tool-bench / tool-agent episode from its events and grade."""
    parse_error = False
    wrong_tool = False
    argument_error = False
    execution_error = False
    saw_call = False
    for event in events:
        if not isinstance(event, Mapping):
            continue
        raw = event.get("raw", "")
        error = event.get("error")
        if isinstance(error, str) and error:
            category = classify_action_parse_failure(str(raw), error, allowed_tools)
            if category == "parse_error":
                parse_error = True
            elif category == "wrong_tool":
                wrong_tool = True
            elif category == "argument_error":
                argument_error = True
            continue
        action = event.get("action")
        if isinstance(action, Mapping):
            saw_call = True
            name = action.get("tool")
            if isinstance(name, str) and name not in allowed_tools:
                wrong_tool = True
        if "observation" in event:
            receipt_fault = classify_tool_receipt(event.get("observation"))
            if receipt_fault == "argument_error":
                argument_error = True
            elif receipt_fault == "execution_error":
                execution_error = True
    if stop in {"invalid_actions", "generation_error"} or (not saw_call and completion is None and not passed):
        if not parse_error and not wrong_tool:
            if stop == "invalid_actions":
                parse_error = True
            else:
                wrong_tool = True
    return classify_failed_case(
        passed=passed,
        parse_error=parse_error,
        wrong_tool=wrong_tool,
        argument_error=argument_error,
        execution_error=execution_error,
        final_answer_error=True,
    )


def classify_tool_receipt(receipt: Mapping[str, Any] | None) -> str | None:
    """Classify one harness observation. None means the call executed without a taxonomy fault."""
    if not isinstance(receipt, Mapping):
        return "execution_error"
    status = receipt.get("status")
    if status == "timeout" or receipt.get("timed_out") is True:
        return "execution_error"
    if status == "error":
        return "execution_error"
    error = receipt.get("error")
    if isinstance(error, str) and error:
        lowered = error.lower()
        if any(token in lowered for token in ("needs a ", "must be a", "must be finite", "argument")):
            return "argument_error"
        return "execution_error"
    if status == "rejected":
        stderr = str(receipt.get("stderr") or "")
        if "trusted tool execution failed" in stderr:
            return "execution_error"
        return "argument_error"
    return None


def format_taxonomy_markdown(
    title: str,
    *,
    passed: int,
    total: int,
    pass_rate: float | None,
    counts: Mapping[str, int],
    extra_lines: Sequence[str] = (),
) -> str:
    """Render pass rate plus per-category failure counts as GitHub-flavoured markdown."""
    rate = "n/a" if pass_rate is None else f"{pass_rate:.4f}"
    lines = [
        f"### {title}",
        "",
        f"- Passed: {passed} / {total}",
        f"- Pass rate: {rate}",
        "",
        "| Failure category | Count |",
        "| :--- | ---: |",
    ]
    filled = empty_failure_counts()
    for name in FAILURE_CATEGORIES:
        value = counts.get(name, 0) if isinstance(counts, Mapping) else 0
        filled[name] = int(value) if isinstance(value, int) and not isinstance(value, bool) else 0
        lines.append(f"| `{name}` | {filled[name]} |")
    if extra_lines:
        lines.append("")
        lines.extend(extra_lines)
    return "\n".join(lines) + "\n"


def _loads_action_object(text: str) -> dict[str, Any] | None:
    candidate = text
    if candidate.startswith("```"):
        lines = candidate.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            candidate = "\n".join(lines[1:-1])
    try:
        value = json.loads(candidate)
    except (json.JSONDecodeError, RecursionError, TypeError):
        return None
    return value if isinstance(value, dict) else None
