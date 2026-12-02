"""Optional, bounded observations for user-visible literal equality assertions.

Host code parses ASTs only. Candidate invocation, comparison and representation
run exclusively through the supplied pinned WASI judge. Diagnostic results never
replace the original test verdict.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
import hashlib
import json
import secrets


MAX_DIAGNOSTICS = 2
MAX_ASSERTION_CHARS = 4096
MAX_LITERAL_NODES = 128
MAX_LITERAL_DEPTH = 6
MAX_REPR_CHARS = 256


@dataclass(frozen=True)
class LiteralComparison:
    function: str
    arguments: tuple[str, ...]
    keywords: tuple[tuple[str, str], ...]
    expected: str


def _literal(node, depth=0, *, hashable=False):
    if depth > MAX_LITERAL_DEPTH:
        return False
    if isinstance(node, ast.Constant):
        value = node.value
        if type(value) in (str, bytes):
            return len(value) <= 512
        if type(value) is int:
            return value.bit_length() <= 1024
        return value is None or type(value) in (bool, float)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return isinstance(node.operand, ast.Constant) and type(node.operand.value) in (int, float) and _literal(node.operand, depth + 1)
    if isinstance(node, ast.Tuple):
        return len(node.elts) <= 16 and all(_literal(item, depth + 1, hashable=hashable) for item in node.elts)
    if not hashable and isinstance(node, (ast.List, ast.Set)):
        return len(node.elts) <= 16 and all(_literal(item, depth + 1, hashable=isinstance(node, ast.Set)) for item in node.elts)
    if not hashable and isinstance(node, ast.Dict):
        return len(node.keys) <= 16 and all(key is not None and _literal(key, depth + 1, hashable=True)
            and _literal(value, depth + 1) for key, value in zip(node.keys, node.values, strict=True))
    return False


def parse_literal_comparison(test):
    """Return a narrow literal call comparison, or None, without evaluating it."""
    if not isinstance(test, str) or not 0 < len(test) <= MAX_ASSERTION_CHARS:
        return None
    try:
        tree = ast.parse(test)
    except (SyntaxError, ValueError, RecursionError):
        return None
    if len(list(ast.walk(tree))) > MAX_LITERAL_NODES or len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assert):
        return None
    assertion = tree.body[0]
    comparison = assertion.test
    if (assertion.msg is not None or not isinstance(comparison, ast.Compare) or len(comparison.ops) != 1
            or not isinstance(comparison.ops[0], ast.Eq) or not isinstance(comparison.left, ast.Call)):
        return None
    call = comparison.left
    if (not isinstance(call.func, ast.Name) or call.func.id.startswith("__") or len(call.args) > 8
            or len(call.keywords) > 8 or not all(_literal(arg) for arg in call.args)
            or len({key.arg for key in call.keywords}) != len(call.keywords)
            or not all(key.arg is not None and not key.arg.startswith("__") and _literal(key.value) for key in call.keywords)
            or not _literal(comparison.comparators[0])):
        return None
    return LiteralComparison(call.func.id, tuple(ast.unparse(arg) for arg in call.args),
        tuple((key.arg, ast.unparse(key.value)) for key in call.keywords), ast.unparse(comparison.comparators[0]))


# All helper/builtin/output references are captured before executing user source
# in its separate namespace. Repr is never applied to user-defined objects.
_GUEST = r'''
import sys as _vd_sys
from json.encoder import encode_basestring_ascii as _vd_quote
_vd_write = _vd_sys.stdout.write
_vd_flush = _vd_sys.stdout.flush
_vd_type, _vd_len, _vd_id, _vd_repr = type, len, id, repr
_vd_int, _vd_str, _vd_bytes = int, str, bytes
_vd_list, _vd_tuple, _vd_dict = list, tuple, dict
_vd_set, _vd_frozen = set, frozenset
_vd_float, _vd_bool, _vd_none = float, bool, type(None)
_vd_exec, _vd_compile, _vd_exc = exec, compile, BaseException
_vd_callable = callable
_vd_prefix = __PREFIX__

def _vd_render(value, depth=0, seen=None, budget=None):
    if seen is None: seen = _vd_set()
    if budget is None: budget = [64]
    budget[0] -= 1
    if budget[0] < 0 or depth > 4: return ('...', False, True)
    kind = _vd_type(value)
    if kind is _vd_none or kind is _vd_bool or kind is _vd_float:
        return (_vd_repr(value), True, False)
    if kind is _vd_int:
        bits = _vd_int.bit_length(value)
        return (_vd_repr(value) if bits <= 512 else '<int: '+_vd_str(bits)+' bits>', True, bits > 512)
    if kind is _vd_str or kind is _vd_bytes:
        shortened = _vd_len(value) > 80
        text = _vd_repr(value[:80]) + ('...' if shortened else '')
        if _vd_len(text) > 256: text, shortened = text[:253]+'...', True
        return (text, True, shortened)
    if (kind is not _vd_list and kind is not _vd_tuple and kind is not _vd_dict
            and kind is not _vd_set and kind is not _vd_frozen):
        return ('<unsupported value>', False, False)
    identity = _vd_id(value)
    if identity in seen: return ('<cycle>', False, True)
    _vd_set.add(seen, identity)
    length = _vd_len(value)
    safe, truncated, parts, index = length <= 16, length > 6, [], 0
    if kind is _vd_dict:
        iterator = _vd_dict.items(value)
        for key, item in iterator:
            if index >= 16: break
            left, ls, lt = _vd_render(key, depth+1, seen, budget)
            right, rs, rt = _vd_render(item, depth+1, seen, budget)
            safe = safe and ls and rs
            truncated = truncated or lt or rt
            if index < 6: parts.append(left+': '+right)
            index += 1
        opening, closing = '{', '}'
    else:
        for item in value:
            if index >= 16: break
            text, supported, cut = _vd_render(item, depth+1, seen, budget)
            safe = safe and supported
            truncated = truncated or cut
            if index < 6: parts.append(text)
            index += 1
        if kind is _vd_list: opening, closing = '[', ']'
        elif kind is _vd_tuple: opening, closing = '(', ')'
        elif kind is _vd_frozen and length == 0: opening, closing = 'frozenset(', ')'
        elif kind is _vd_frozen: opening, closing = 'frozenset({', '})'
        elif length == 0: opening, closing = 'set(', ')'
        else: opening, closing = '{', '}'
    if length > 6: parts.append('...')
    if kind is _vd_tuple and length == 1: parts[0] += ','
    _vd_set.remove(seen, identity)
    rendered = opening+', '.join(parts)+closing
    if _vd_len(rendered) > 256: rendered, truncated = rendered[:253]+'...', True
    return (rendered, safe, truncated)

def _vd_emit(status, actual, expected, equal, actual_safe, actual_cut, expected_safe, expected_cut, invocations):
    boolean = lambda value: 'true' if value else 'false'
    payload = ('{"status":'+_vd_quote(status)+',"actual":'+_vd_quote(actual)+',"expected":'+_vd_quote(expected)+
        ',"equal":'+('null' if equal is None else boolean(equal))+
        ',"actual_supported":'+boolean(actual_safe)+',"actual_truncated":'+boolean(actual_cut)+
        ',"expected_supported":'+boolean(expected_safe)+',"expected_truncated":'+boolean(expected_cut)+
        ',"invocations":'+_vd_str(invocations)+'}')
    _vd_write('\n'+_vd_prefix+payload+'\n')
    _vd_flush()

_vd_expected = __EXPECTED__
_vd_expected_text, _vd_es, _vd_et = _vd_render(_vd_expected)
_vd_namespace = {'__name__':'__candidate__'}
_vd_status, _vd_actual_text, _vd_equal, _vd_as, _vd_at, _vd_invocations = 'source_raised', '', None, False, False, 0
try:
    for _vd_import in __IMPORTS__:
        _vd_exec(_vd_compile(_vd_import, '<visible-import>', 'exec'), _vd_namespace)
    _vd_exec(_vd_compile(__SOURCE__, '<candidate>', 'exec'), _vd_namespace)
    _vd_function = _vd_namespace.get(__FUNCTION__)
    if not _vd_callable(_vd_function):
        _vd_status = 'function_missing'
    else:
        _vd_status, _vd_invocations = 'call_raised', 1
        _vd_actual = _vd_function(*__ARGS__, **__KEYWORDS__)
        _vd_actual_text, _vd_as, _vd_at = _vd_render(_vd_actual)
        if _vd_as and _vd_es: _vd_equal = _vd_actual == _vd_expected
        _vd_status = 'observed'
except _vd_exc:
    pass
_vd_emit(_vd_status, _vd_actual_text, _vd_expected_text, _vd_equal, _vd_as, _vd_at, _vd_es, _vd_et, _vd_invocations)
'''


def diagnostic_program(source, imports, comparison, prefix):
    args = "(" + ",".join(comparison.arguments) + ("," if comparison.arguments else "") + ")"
    keywords = "{" + ",".join(repr(key) + ":" + value for key, value in comparison.keywords) + "}"
    replacements = {"__PREFIX__": repr(prefix), "__EXPECTED__": comparison.expected,
        "__IMPORTS__": repr(list(imports)), "__SOURCE__": repr(source),
        "__FUNCTION__": repr(comparison.function), "__ARGS__": args, "__KEYWORDS__": keywords}
    # Split/join one pass avoids replacing marker-like user strings after insertion.
    import re
    return re.sub("|".join(re.escape(key) for key in replacements), lambda match: replacements[match[0]], _GUEST)


def _decode(output, prefix):
    if not isinstance(output, str):
        raise ValueError("No diagnostic output")
    matches = [line[len(prefix):] for line in output.splitlines() if line.startswith(prefix)]
    if len(matches) != 1 or len(matches[0]) > 4096:
        raise ValueError("Missing, duplicate or oversized diagnostic record")
    value = json.loads(matches[0])
    fields={"status","actual","expected","equal","actual_supported","actual_truncated","expected_supported","expected_truncated","invocations"}
    if (not isinstance(value, dict) or set(value)!=fields or value.get("status") not in ("observed", "source_raised", "call_raised", "function_missing")
            or type(value.get("invocations")) is not int or value["invocations"] not in (0, 1)
            or not all(isinstance(value.get(key), str) and len(value[key]) <= MAX_REPR_CHARS for key in ("actual", "expected"))
            or not all(type(value.get(key)) is bool for key in ("actual_supported", "actual_truncated", "expected_supported", "expected_truncated"))
            or (value.get("equal") is not None and type(value["equal"]) is not bool)
            or (value.get("equal") is not None and not (value["actual_supported"] and value["expected_supported"]))):
        raise ValueError("Invalid diagnostic record")
    expected_invocations = 1 if value["status"] in ("observed", "call_raised") else 0
    if value["invocations"] != expected_invocations:
        raise ValueError("Diagnostic status and invocation count disagree")
    return value


def explain_failures(judge, source, visible_tests, *, imports=(), limit=MAX_DIAGNOSTICS):
    """Observe at most two eligible visible assertions in isolated guest calls."""
    if type(limit) is not int or not 0 <= limit <= MAX_DIAGNOSTICS:
        raise ValueError("Diagnostic limit must be between zero and two")
    if (not isinstance(source, str) or len(source)>32768 or not isinstance(visible_tests, (list, tuple)) or len(visible_tests) > 64
            or not isinstance(imports,(list,tuple)) or len(imports)>32
            or any(not isinstance(item,str) or len(item)>32768 for item in imports)):
        raise ValueError("Expected bounded source and explicit visible tests")
    checks, skipped, calls = [], [], 0
    for index, test in enumerate(visible_tests):
        if calls >= limit:
            break
        comparison = parse_literal_comparison(test)
        if comparison is None:
            skipped.append({"test_index": index, "reason": "unsupported_or_unbounded_assertion"})
            continue
        prefix = "ORRERY_VISIBLE_DIAGNOSTIC_" + secrets.token_hex(16) + ":"
        program = diagnostic_program(source, imports, comparison, prefix)
        if len(program) > 32768:
            skipped.append({"test_index": index, "reason": "diagnostic_source_limit"})
            continue
        record = {"test_index": index, "assertion_sha256": hashlib.sha256(test.encode("utf-8", errors="surrogatepass")).hexdigest(),
                  "function": comparison.function, "status": "unavailable"}
        calls += 1
        try:
            result = judge.check(program, ["assert True"], ())
            record["judge_result"] = result
            if not isinstance(result, dict) or result.get("status") != "passed" or result.get("passed") is not True:
                record["reason"] = result.get("status", "invalid_receipt") if isinstance(result, dict) else "invalid_receipt"
            else:
                record.update(_decode(result.get("output"), prefix))
        except (TimeoutError, OSError, RuntimeError, ValueError) as exc:
            record["reason"] = "diagnostic_error:" + type(exc).__name__
        checks.append(record)
    return {"calls": calls, "limit": limit, "checks": checks, "skipped": skipped,
            "scope": "Isolated re-execution of explicit visible literal comparisons only; original WASI verdict unchanged"}


def concise_feedback(diagnostics):
    """Render only observed values; diagnostic success never means suite success."""
    lines = []
    for check in diagnostics.get("checks", []):
        if check.get("status") != "observed":
            continue
        relation = "different" if check["equal"] is False else "equal" if check["equal"] is True else "comparison unavailable"
        lines.append(f"Visible check {check['test_index'] + 1}, isolated WASI observation ({relation}): "
                     f"actual={check['actual']}; expected={check['expected']}.")
    if not lines:
        return ""
    return "\nAdditional visible diagnostics; the original test verdict remains authoritative:\n" + "\n".join(lines)
