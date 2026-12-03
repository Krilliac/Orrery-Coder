"""Opt-in, receipt-only repair of one malformed model edit per episode.

This helper has no filesystem access, test oracle or dispatch capability. It
returns a validated literal edit for the existing WorkspaceTools boundary.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re

from orrery.eval_coder import ResourceLimit, source_from_completion
from orrery.tool_protocol import observation_content, parse_action, wire


MAX_SOURCE = 2300
MAX_PROMPT = 6200
_PREFIX = re.compile(r'^\s*\{\s*"tool"\s*:\s*"edit"\s*,\s*"args"\s*:\s*\{\s*"path"\s*:\s*')


def _path(value):
    if not isinstance(value, str):
        return None
    value = value.replace("\\", "/")
    parts = value.split("/")
    if not value.endswith(".py") or any(not p or p.startswith(".") or ":" in p for p in parts):
        return None
    return value


def attempted_path(raw):
    if not isinstance(raw, str) or len(raw) > 8192:
        return None
    try:
        json.loads(raw)
        return None  # Valid JSON with bad protocol fields gets normal rejection.
    except (ValueError, RecursionError):
        pass
    if any(len(re.findall('"' + key + r'"\s*:', raw)) != 1 for key in ("tool", "args", "path")):
        return None
    match = _PREFIX.match(raw)
    if not match:
        return None
    try:
        value, end = json.JSONDecoder().raw_decode(raw, match.end())
    except ValueError:
        return None
    if not raw[end:].lstrip().startswith(","):
        return None
    return _path(value)


def _function(source):
    if not isinstance(source, str) or not source.strip() or len(source) > MAX_SOURCE:
        raise ValueError("source must be complete and within the recovery bound")
    tree = ast.parse(source)
    if len(list(ast.walk(tree))) > 512 or len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError("recovery supports exactly one top-level ordinary function")
    fn = tree.body[0]
    if fn.decorator_list:
        raise ValueError("decorated functions are outside recovery")
    return fn


def _signature(fn):
    return (fn.name, ast.dump(fn.args, include_attributes=False),
            ast.dump(fn.returns, include_attributes=False) if fn.returns is not None else None,
            fn.type_comment, tuple(ast.dump(x, include_attributes=False) for x in getattr(fn, "type_params", ())))


def _patch(before, after):
    if before == after:
        raise ValueError("coding proposal did not change the observed function")
    start = 0
    while start < min(len(before), len(after)) and before[start] == after[start]:
        start += 1
    suffix = 0
    while suffix < min(len(before), len(after)) - start and before[-1-suffix] == after[-1-suffix]:
        suffix += 1
    end, new_end = len(before) - suffix, len(after) - suffix
    while not before[start:end] or before.count(before[start:end]) != 1:
        if start:
            start = before.rfind("\n", 0, max(0, start - 1)) + 1
        elif end < len(before):
            extended = before.find("\n", end)
            extended = len(before) if extended < 0 else extended + 1
            new_end += extended - end
            end = extended
        else:
            raise ValueError("no unique literal patch")
    return before[start:end], after[start:new_end]


def recover_literal_edit(raw, diagnostic, goal, events, propose):
    """Return provenance plus an optional action, using observed evidence only."""
    report = {"attempted": False, "action": None, "kind": "optional-same-model-literal-edit-recovery",
              "original_raw": raw, "original_diagnostic": str(diagnostic)[:300]}
    path = attempted_path(raw)
    if path is None or not callable(propose):
        return dict(report, reason="no unambiguous malformed edit or no coding generator")
    if not isinstance(goal, str) or not goal.strip() or len(goal) > 1200:
        return dict(report, reason="goal exceeds the strict recovery prompt bound")
    observed = None
    observed_at = -1
    for index, event in enumerate(events):
        call = event.get("action", {})
        args = call.get("args", {})
        receipt = event.get("observation", {})
        if call.get("tool") == "edit" and _path(args.get("path")) == path and receipt.get("ok"):
            observed, observed_at = None, -1
        argv = args.get("argv", [])
        read_path = args.get("path") if call.get("tool") == "read" else None
        if call.get("tool") == "shell" and isinstance(argv, list) and len(argv) == 2 and argv[0] in ("cat", "Get-Content"):
            read_path = argv[1]
        if _path(read_path) == path and receipt.get("ok"):
            projected = json.loads(observation_content(receipt))
            if not projected.get("truncated"):
                observed = projected.get("stdout")
                observed_at = index
    failure = next((event["observation"] for event in reversed(events[observed_at+1:])
                    if event.get("action", {}).get("tool") == "tests" and
                    event.get("observation", {}).get("returncode") == 1 and
                    event.get("observation", {}).get("status") == "failed"), None)
    if observed is None or failure is None:
        return dict(report, reason="requires a complete current source read followed by earned failing tests")
    try:
        original_fn = _function(observed)
    except (ValueError, SyntaxError, RecursionError) as exc:
        return dict(report, reason=str(exc)[:200])
    visible = json.loads(observation_content(failure))
    diagnostics = {key: visible.get(key) for key in ("status", "returncode", "stdout", "stderr")}
    for key in ("stdout", "stderr"):
        if isinstance(diagnostics[key], str):
            diagnostics[key] = diagnostics[key][-900:]
    text = ("User goal:\n" + goal + "\n\nVerbatim complete source from an earned file-read receipt:\n" + observed +
            "\n\nActual visible failing-test receipt (bounded):\n" + json.dumps(diagnostics, ensure_ascii=False) +
            "\nReturn exactly the corrected complete Python function, preserving its entire signature. "
            "No new top-level helpers, imports, decorators or explanatory text.")
    if len(text) > MAX_PROMPT:
        return dict(report, reason="source-bearing recovery prompt exceeds its strict bound")
    messages = [{"role": "system", "content": "Repair the supplied ordinary Python function using only the user goal and visible evidence. Return code only."},
                {"role": "user", "content": text}]
    report.update(attempted=True, observed_path=path, observed_source=observed,
                  observed_source_sha256=hashlib.sha256(observed.encode()).hexdigest(), visible_failure=diagnostics,
                  generation_messages=messages)
    try:
        generated = propose(messages)
        report["generation"] = generated[:8192] if isinstance(generated, str) else repr(type(generated))
        candidate = source_from_completion(generated)
        replacement_fn = _function(candidate)
        if _signature(original_fn) != _signature(replacement_fn):
            raise ValueError("coding proposal changed the function signature")
        old, new = _patch(observed, candidate)
        action = {"tool": "edit", "args": {"path": path, "old": old, "new": new}}
        parse_action(wire(action))
        if observed.replace(old, new, 1) != candidate:
            raise ValueError("constructed patch did not reproduce the coding proposal")
        report.update(action=action, constructed_action=wire(action), candidate_source=candidate,
                      candidate_sha256=hashlib.sha256(candidate.encode()).hexdigest(), reason="validated same-signature coding proposal")
    except (ValueError, RuntimeError, OSError, SyntaxError, RecursionError, ResourceLimit) as exc:
        report["reason"] = f"coding recovery rejected: {type(exc).__name__}: {str(exc)[:200]}"
    return report
