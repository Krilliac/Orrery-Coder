"""CPU-only, dependency-free local OpenAI chat-completions benchmark.

The suite uses exact-answer code reasoning and deterministic JSON tasks. It never
executes generated code or opens model files. Live requests occur only when main
is invoked with both model names; importing the module is side-effect free.
"""

from __future__ import annotations

import argparse
import hashlib
from http.client import HTTPException
import ipaddress
import json
import math
import os
from dataclasses import dataclass
from decimal import Decimal
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
import statistics
import tempfile
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


SUITE_VERSION = "1.0"
SYSTEM_PROMPT = (
    "You are a precise benchmark participant. Follow the user task exactly. "
    "Do not add explanations, commentary, or Markdown fences unless requested."
)
MAX_SSE_LINE_BYTES = 1_000_000
MAX_RESPONSE_BYTES = 8_000_000


@dataclass(frozen=True)
class Case:
    id: str
    category: str
    kind: str  # exact, json, or speed
    prompt: str
    expected: Any = None
    schema: dict[str, Any] | None = None
    max_tokens: int = 96


def _exact(id: str, category: str, prompt: str, expected: str) -> Case:
    return Case(id, category, "exact", prompt, expected)


def _json_case(id: str, prompt: str, expected: dict[str, Any], schema: dict[str, Any]) -> Case:
    return Case(id, "json_schema", "json", prompt, expected, schema, 160)


CASES: tuple[Case, ...] = (
    _exact(
        "py_slice", "coding_python",
        "Python 3: What is the exact stdout? Reply with one line only.\n"
        "values = [2, 4, 6, 8, 10]\nprint(values[-2::-2])",
        "[8, 4]",
    ),
    _exact(
        "py_alias", "coding_python",
        "Python 3 repair: def add(value, items=[]): items.append(value); return items. "
        "Which change gives each omitted-argument call a fresh list while still mutating an "
        "explicit caller-provided list? A) Keep items=[]; B) Use items=None and create [] "
        "inside the function only when items is None; C) Use items=(); D) Use items=list(). "
        "Reply with the letter only.",
        "B",
    ),
    _exact(
        "cpp_int_div", "coding_cpp",
        "C++20: What is the exact stdout (ignore a trailing newline)? Reply with the value only.\n"
        "int a = 7, b = 2; std::cout << (a / b) * b;",
        "6",
    ),
    _exact(
        "cpp_ref", "coding_cpp",
        "C++20 repair: std::string_view label() { std::string s = \"ready\"; return s; } "
        "Which single change safely returns the text with its own lifetime? "
        "A) Change return type to std::string; B) Return std::string_view{s.c_str()}; "
        "C) Return std::move(s) while keeping string_view return type; "
        "D) Return std::string_view{s}. Reply with the letter only.",
        "A",
    ),
    _exact(
        "rust_map", "coding_rust",
        "Rust: What is the exact stdout? Reply with the value only.\n"
        "let v = vec![1, 2, 3]; let s: i32 = v.iter().map(|x| x * 2).sum(); println!(\"{s}\");",
        "12",
    ),
    _exact(
        "rust_clone", "coding_rust",
        "Rust repair: let s = String::from(\"ab\"); let t = s; println!(\"{s}:{t}\"); "
        "Which replacement for let t = s; makes both s and t independently owned String "
        "values so the print compiles? A) let t = s.clone(); B) let t = &s; "
        "C) let t = s.as_str(); D) Keep let t = s;. Reply with the letter only.",
        "A",
    ),
    _exact(
        "ts_filter", "coding_ts",
        "TypeScript (run as JavaScript): What is the exact console output? Reply with the value only.\n"
        "const xs = [1, 2, 3]; console.log(xs.filter(x => x % 2 === 1).map(x => x * 2).join(','));",
        "2,6",
    ),
    _exact(
        "ts_nullish", "coding_ts",
        "TypeScript repair: function lenOrZero(value: string | null): number { "
        "return value.length; } Which replacement for the return statement gives 0 for null "
        "and string length otherwise, without a non-null assertion? "
        "A) return value?.length ?? 0; B) return value!.length; "
        "C) return value.length || 0; D) return value ?? 0;. "
        "Reply with the letter only.",
        "A",
    ),
    _exact(
        "shell_count", "shell",
        "POSIX shell: What number is printed by this pipeline? Reply with digits only.\n"
        "printf 'a\\nb\\n' | wc -l",
        "2",
    ),
    _exact(
        "shell_fallback", "shell",
        "POSIX shell: What is the exact stdout? Reply with the value only.\n"
        "false || printf 'fallback'",
        "fallback",
    ),
    _exact(
        "shell_powershell", "shell",
        "PowerShell: What number is printed? Reply with digits only.\n"
        "@('a','bb','ccc') | Where-Object { $_.Length -ge 2 } | "
        "Measure-Object | Select-Object -ExpandProperty Count",
        "2",
    ),
    _exact(
        "sql_count", "sql",
        "SQL table scores(score) has three rows: (5), (NULL), (9). "
        "What does SELECT COUNT(*), COUNT(score) FROM scores return? "
        "Reply as first,second with no spaces.",
        "3,2",
    ),
    _exact(
        "sql_group", "sql",
        "SQL table orders(customer, amount) contains ('a',10), ('a',15), ('b',7). "
        "What does SELECT customer, SUM(amount) FROM orders GROUP BY customer "
        "HAVING SUM(amount) > 10 ORDER BY customer return? "
        "Reply as customer,total with no spaces.",
        "a,25",
    ),
    _exact(
        "sql_left_join", "sql",
        "SQL tables: customers(id) has ('A'),('B'); orders(customer_id, amount) has "
        "('A',10),('A',20). Query: SELECT c.id, COUNT(o.amount) FROM customers c "
        "LEFT JOIN orders o ON o.customer_id = c.id GROUP BY c.id ORDER BY c.id. "
        "Return rows as id,count separated by semicolons, with no spaces.",
        "A,2;B,0",
    ),
    _json_case(
        "json_invoice",
        "Return only a JSON object for invoice INV-204: currency USD, amount_cents 1250, paid false. "
        "Use exactly the schema fields.",
        {"invoice_id": "INV-204", "currency": "USD", "amount_cents": 1250, "paid": False},
        {"type": "object", "properties": {
            "invoice_id": {"type": "string", "const": "INV-204"},
            "currency": {"type": "string", "const": "USD"},
            "amount_cents": {"type": "integer", "const": 1250},
            "paid": {"type": "boolean", "const": False},
        }, "required": ["invoice_id", "currency", "amount_cents", "paid"],
            "additionalProperties": False},
    ),
    _json_case(
        "json_tags",
        "Return only a JSON object with tags in this exact order: api, benchmark; count 2. "
        "Use exactly the schema fields.",
        {"tags": ["api", "benchmark"], "count": 2},
        {"type": "object", "properties": {
            "tags": {"type": "array", "const": ["api", "benchmark"],
                     "items": {"type": "string"}, "minItems": 2, "maxItems": 2},
            "count": {"type": "integer", "const": 2},
        }, "required": ["tags", "count"], "additionalProperties": False},
    ),
    _json_case(
        "json_nested",
        "Return only a JSON object with status ok and metrics containing passed 3 and failed 0. "
        "Use exactly the schema fields.",
        {"status": "ok", "metrics": {"passed": 3, "failed": 0}},
        {"type": "object", "properties": {
            "status": {"type": "string", "const": "ok"},
            "metrics": {"type": "object", "properties": {
                "passed": {"type": "integer", "const": 3},
                "failed": {"type": "integer", "const": 0},
            }, "required": ["passed", "failed"], "additionalProperties": False},
        }, "required": ["status", "metrics"], "additionalProperties": False},
    ),
    _exact(
        "math_linear", "math",
        "Solve 3x + 7 = 31 for x. Reply with the integer only.", "8",
    ),
    _exact(
        "math_mod", "math",
        "Compute 2^10 mod 17. Reply with the integer only.", "4",
    ),
    _exact(
        "math_probability", "math",
        "A bag has 3 red and 2 blue balls. Draw two without replacement. "
        "What is the probability both are red? Reply as a reduced fraction only.",
        "3/10",
    ),
    *(
        Case(
            f"speed_{start}", "speed", "speed",
            f"Speed probe: starting at {start}, emit exactly 80 consecutive integers, "
            "one integer per line. No headings, commas, or explanation.",
            expected="\n".join(str(value) for value in range(start, start + 80)),
            max_tokens=768,
        )
        for start in (401, 501, 601, 701)
    ),
)


def build_endpoint(base_url: str) -> str:
    """Accept only loopback HTTP URLs and normalize to the chat-completions route."""
    parsed = urlsplit(base_url)
    if parsed.scheme != "http" or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("base URL must be a plain loopback HTTP URL")
    host = parsed.hostname
    try:
        loopback = bool(host and ipaddress.ip_address(host).is_loopback)
    except ValueError:
        loopback = host == "localhost"
    if not loopback or parsed.port is None:
        raise ValueError("base URL must include a loopback host and port")
    path = parsed.path.rstrip("/")
    if path in ("", "/v1"):
        path = "/v1/chat/completions"
    elif path != "/v1/chat/completions":
        raise ValueError("base URL path must be /, /v1, or /v1/chat/completions")
    return urlunsplit(("http", parsed.netloc, path, "", ""))


def _is_json_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, Decimal):
        return value.is_finite()
    if isinstance(value, float):
        return math.isfinite(value)
    return isinstance(value, int)


def _is_json_integer(value: Any) -> bool:
    if not _is_json_number(value):
        return False
    if isinstance(value, Decimal):
        return value == value.to_integral_value()
    if isinstance(value, float):
        return value.is_integer()
    return True


def _json_type_matches(value: Any, name: str) -> bool:
    return {
        "object": lambda: isinstance(value, dict),
        "array": lambda: isinstance(value, list),
        "string": lambda: isinstance(value, str),
        "integer": lambda: _is_json_integer(value),
        "number": lambda: _is_json_number(value),
        "boolean": lambda: isinstance(value, bool),
        "null": lambda: value is None,
    }[name]()


def _same_json_value(left: Any, right: Any) -> bool:
    """Compare JSON values with schema numeric equality, excluding booleans."""
    if _is_json_number(left) and _is_json_number(right):
        return left == right
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            _same_json_value(left[key], right[key]) for key in left
        )
    if isinstance(left, list):
        return len(left) == len(right) and all(
            _same_json_value(a, b) for a, b in zip(left, right)
        )
    return left == right


def validate_schema(value: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Validate the deliberately small JSON Schema subset used by this suite."""
    errors: list[str] = []
    expected_type = schema.get("type")
    if expected_type and not _json_type_matches(value, expected_type):
        return [f"{path}: expected {expected_type}"]
    if "const" in schema and not _same_json_value(value, schema["const"]):
        errors.append(f"{path}: const mismatch")
    if "enum" in schema and not any(_same_json_value(value, item) for item in schema["enum"]):
        errors.append(f"{path}: not in enum")
    if isinstance(value, dict):
        props = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in value:
                errors.append(f"{path}.{key}: missing")
        if schema.get("additionalProperties") is False:
            for key in value.keys() - props.keys():
                errors.append(f"{path}.{key}: additional property")
        for key, child in props.items():
            if key in value:
                errors.extend(validate_schema(value[key], child, f"{path}.{key}"))
    if isinstance(value, list):
        if len(value) < schema.get("minItems", 0):
            errors.append(f"{path}: too few items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append(f"{path}: too many items")
        if "items" in schema:
            for index, item in enumerate(value):
                errors.extend(validate_schema(item, schema["items"], f"{path}[{index}]"))
    if isinstance(value, str):
        if len(value) < schema.get("minLength", 0):
            errors.append(f"{path}: too short")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            errors.append(f"{path}: too long")
    if _is_json_number(value):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: below minimum")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path}: above maximum")
    return errors


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant {value}")


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key}")
        result[key] = value
    return result


def score_case(case: Case, text: str) -> tuple[bool | None, str | None]:
    if case.kind == "speed":
        return None, None
    if case.kind == "exact":
        passed = text.strip() == case.expected
        return passed, None if passed else "exact answer mismatch"
    if case.kind == "json":
        try:
            parsed = json.loads(
                text, parse_float=Decimal, parse_constant=_reject_json_constant,
                object_pairs_hook=_unique_json_object,
            )
        except (ValueError, TypeError) as exc:
            return False, f"invalid JSON: {exc}"
        errors = validate_schema(parsed, case.schema or {})
        if not _same_json_value(parsed, case.expected):
            errors.append("semantic value mismatch")
        return not errors, "; ".join(errors) if errors else None
    raise ValueError(f"unknown case kind: {case.kind}")


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            item.get("text", "") for item in content
            if isinstance(item, dict) and isinstance(item.get("text"), str)
        )
    return ""


def _pointer_value(document: dict[str, Any], pointer: str) -> Any:
    if not pointer.startswith("/"):
        raise ValueError("experts pointer must be a JSON pointer beginning with /")
    value: Any = document
    for part in pointer[1:].split("/"):
        key = part.replace("~1", "/").replace("~0", "~")
        if isinstance(value, dict) and key in value:
            value = value[key]
        elif isinstance(value, list) and key.isdigit() and int(key) < len(value):
            value = value[int(key)]
        else:
            return None
    return value


def _expert_snapshot(value: Any, source: str) -> dict[str, Any] | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value >= 0:
        return {"count": value, "ids": None, "source": source}
    if isinstance(value, list) and all(isinstance(item, (int, str)) and not isinstance(item, bool) for item in value):
        return {"count": len(value), "ids": value, "source": source}
    if isinstance(value, dict):
        ids = value.get("ids")
        count = value.get("count")
        if isinstance(ids, list) and all(isinstance(item, (int, str)) and not isinstance(item, bool) for item in ids):
            valid_count = isinstance(count, int) and not isinstance(count, bool) and count >= 0
            return {"count": count if valid_count else len(ids), "ids": ids, "source": source}
        if isinstance(count, int) and not isinstance(count, bool) and count >= 0:
            return {"count": count, "ids": None, "source": source}
    return None


DEFAULT_EXPERT_POINTERS = (
    "/active_experts", "/telemetry/active_experts", "/expert_telemetry/active_experts",
    "/timings/active_experts", "/sonder/active_experts",
    "/sonder_receipt/active_experts",
)


def extract_active_experts(payload: dict[str, Any], pointer: str | None = None) -> dict[str, Any] | None:
    for candidate in ((pointer,) if pointer else DEFAULT_EXPERT_POINTERS):
        found = _pointer_value(payload, candidate)
        snapshot = _expert_snapshot(found, candidate)
        if snapshot is not None:
            return snapshot
    return None


def _server_ttft_ms(payload: dict[str, Any]) -> float | None:
    for pointer in ("/timings/ttft_ms", "/sonder_receipt/live_stream/ttft_ms"):
        value = _pointer_value(payload, pointer)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            try:
                numeric = float(value)
            except OverflowError:
                continue
            if math.isfinite(numeric) and numeric >= 0:
                return numeric
    return None


def _usage_tokens(payload: dict[str, Any]) -> int | None:
    usage = payload.get("usage")
    if isinstance(usage, dict):
        value = usage.get("completion_tokens")
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
    return None


def _read_chunks(response: Any, deadline: float):
    """Read available bytes in bounded pieces, checking the whole-request clock."""
    while True:
        if time.perf_counter() >= deadline:
            raise TimeoutError("request deadline exceeded")
        chunk = response.read1(4096)
        if time.perf_counter() > deadline:
            raise TimeoutError("request deadline exceeded")
        if not chunk:
            return
        yield chunk


class _ProtocolError(ValueError):
    """Controlled wire-protocol violation whose message never embeds secrets."""


def _validate_api_key(api_key: str | None) -> str | None:
    if api_key is None:
        return None
    if not isinstance(api_key, str) or not api_key or not all(0x21 <= ord(ch) <= 0x7E for ch in api_key):
        raise ValueError("invalid api_key format")
    return api_key


def _redact_secret(message: str, api_key: str | None) -> str:
    if not api_key or not isinstance(api_key, str):
        return message
    redacted = message.replace(api_key, "[REDACTED]")
    stripped = api_key.strip()
    if stripped and stripped != api_key:
        redacted = redacted.replace(stripped, "[REDACTED]")
    return redacted


def _is_unc_path(raw: str) -> bool:
    return (
        raw.replace("/", "\\").startswith("\\\\")
        or raw.lstrip().replace("/", "\\").startswith("\\\\")
        or PureWindowsPath(raw).drive.startswith("\\\\")
    )


def _iter_sse_events(response: Any, deadline: float):
    data_lines: list[str] = []
    pending = bytearray()
    total_bytes = 0
    for chunk in _read_chunks(response, deadline):
        total_bytes += len(chunk)
        if total_bytes > MAX_RESPONSE_BYTES:
            raise _ProtocolError("SSE response exceeds size limit")
        pending.extend(chunk)
        while b"\n" in pending:
            newline = pending.index(b"\n")
            raw = bytes(pending[:newline])
            del pending[:newline + 1]
            if len(raw) > MAX_SSE_LINE_BYTES:
                raise _ProtocolError("SSE line exceeds size limit")
            try:
                line = raw.decode("utf-8").rstrip("\r")
            except UnicodeDecodeError as exc:
                raise _ProtocolError("SSE is not UTF-8") from exc
            if not line:
                if data_lines:
                    yield "\n".join(data_lines)
                    data_lines.clear()
            elif line.startswith("data:"):
                data_lines.append(line[5:].lstrip(" "))
        if len(pending) > MAX_SSE_LINE_BYTES:
            raise _ProtocolError("SSE line exceeds size limit")
    if pending:
        try:
            line = pending.decode("utf-8").rstrip("\r")
        except UnicodeDecodeError as exc:
            raise _ProtocolError("SSE is not UTF-8") from exc
        if line.startswith("data:"):
            data_lines.append(line[5:].lstrip(" "))
        elif not line:
            if data_lines:
                yield "\n".join(data_lines)
                data_lines.clear()
    if data_lines:
        yield "\n".join(data_lines)


def _read_stream(response: Any, started: float, deadline: float, pointer: str | None) -> dict[str, Any]:
    chunks: list[str] = []
    first_generated: float | None = None
    first_content: float | None = None
    saw_reasoning = False
    reasoning_tokens: int | None = None
    completion_tokens: int | None = None
    active_experts: dict[str, Any] | None = None
    server_ttft_ms: float | None = None
    finish_reason: str | None = None
    done = False
    for data in _iter_sse_events(response, deadline):
        if data == "[DONE]":
            done = True
            break
        try:
            payload = json.loads(data)
        except ValueError as exc:
            raise _ProtocolError("invalid SSE JSON") from exc
        if not isinstance(payload, dict):
            raise _ProtocolError("SSE chunk must be an object")
        if payload.get("error") is not None:
            raise _ProtocolError("API error envelope")
        if (tokens := _usage_tokens(payload)) is not None:
            completion_tokens = tokens
        usage = payload.get("usage")
        if isinstance(usage, dict):
            details = usage.get("completion_tokens_details")
            if isinstance(details, dict):
                count = details.get("reasoning_tokens")
                if isinstance(count, int) and not isinstance(count, bool) and count >= 0:
                    reasoning_tokens = count
        if (snapshot := extract_active_experts(payload, pointer)) is not None:
            active_experts = snapshot
        if (reported := _server_ttft_ms(payload)) is not None:
            server_ttft_ms = reported
        choices = payload.get("choices", [])
        if not isinstance(choices, list):
            raise _ProtocolError("SSE choices must be an array")
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            if choice.get("index", 0) != 0:
                continue
            delta = choice.get("delta", {})
            if isinstance(delta, dict):
                reasoning = _content_text(delta.get("reasoning_content"))
                if reasoning:
                    saw_reasoning = True
                    if first_generated is None:
                        first_generated = time.perf_counter()
                part = _content_text(delta.get("content"))
                if part:
                    now = time.perf_counter()
                    if first_generated is None:
                        first_generated = now
                    if first_content is None:
                        first_content = now
                    chunks.append(part)
            if isinstance(choice.get("finish_reason"), str):
                finish_reason = choice["finish_reason"]
    if not done:
        raise _ProtocolError("SSE stream ended without [DONE]")
    ended = time.perf_counter()
    return {
        "text": "".join(chunks), "wall_s": ended - started,
        "ttft_s": None if first_generated is None else first_generated - started,
        "answer_ttft_s": None if first_content is None else first_content - started,
        "reasoning_streamed": saw_reasoning,
        "reasoning_tokens_reported": reasoning_tokens,
        "completion_tokens": completion_tokens,
        "active_experts": active_experts,
        "server_ttft_ms": server_ttft_ms,
        "finish_reason": finish_reason,
    }


def _read_nonstream(response: Any, started: float, deadline: float, pointer: str | None) -> dict[str, Any]:
    body = bytearray()
    for chunk in _read_chunks(response, deadline):
        body.extend(chunk)
        if len(body) > MAX_RESPONSE_BYTES:
            raise _ProtocolError("response exceeds size limit")
    try:
        payload = json.loads(body)
    except ValueError as exc:
        raise _ProtocolError("invalid response JSON") from exc
    if not isinstance(payload, dict):
        raise _ProtocolError("response must be an object")
    if payload.get("error") is not None:
        raise _ProtocolError("API error envelope")
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise _ProtocolError("response has no choice")
    message = choices[0].get("message")
    if not isinstance(message, dict):
        raise _ProtocolError("response has no assistant message")
    return {
        "text": _content_text(message.get("content")),
        "wall_s": time.perf_counter() - started,
        "ttft_s": None,
        "answer_ttft_s": None,
        "reasoning_streamed": False,
        "reasoning_tokens_reported": None,
        "completion_tokens": _usage_tokens(payload),
        "active_experts": extract_active_experts(payload, pointer),
        "server_ttft_ms": _server_ttft_ms(payload),
        "finish_reason": choices[0].get("finish_reason"),
    }


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req: Request, fp: Any, code: int, msg: str,
                         headers: Any, newurl: str) -> None:
        # A loopback endpoint must not send benchmark data to another host.
        return None


def run_request(
    endpoint: str, model: str, case: Case, timeout_s: float = 30.0,
    stream: bool = True, api_key: str | None = None,
    experts_pointer: str | None = None,
) -> dict[str, Any]:
    """Run one request; protocol/transport errors become explicit result records."""
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("timeout_s must be finite and positive")
    if experts_pointer is not None and not experts_pointer.startswith("/"):
        raise ValueError("experts_pointer must begin with /")
    validated_key = _validate_api_key(api_key)
    endpoint = build_endpoint(endpoint)
    request_data: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Case ID: {case.id}\n{case.prompt}"},
        ],
        "temperature": 0,
        "max_tokens": case.max_tokens,
        "stream": stream,
    }
    if stream:
        request_data["stream_options"] = {"include_usage": True}
    if case.kind == "json":
        request_data["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": case.id, "strict": True, "schema": case.schema},
        }
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream" if stream else "application/json"}
    if validated_key:
        headers["Authorization"] = f"Bearer {validated_key}"
    request = Request(
        endpoint, data=json.dumps(request_data, separators=(",", ":")).encode("utf-8"),
        headers=headers, method="POST",
    )
    result: dict[str, Any] = {
        "case_id": case.id, "category": case.category, "kind": case.kind,
        "text": "", "passed": None if case.kind == "speed" else False,
        "score_error": None, "error": None,
        "ttft_s": None, "answer_ttft_s": None, "wall_s": None,
        "completion_tokens": None, "reasoning_tokens_reported": None,
        "reasoning_streamed": False, "tokens_per_s": None,
        "end_to_end_tokens_per_s": None, "active_experts": None, "server_ttft_ms": None,
        "speed_valid": None,
        "finish_reason": None,
    }
    started = time.perf_counter()
    deadline = started + timeout_s
    try:
        opener = build_opener(ProxyHandler({}), _NoRedirect())
        with opener.open(request, timeout=timeout_s) as response:
            observed = (_read_stream(response, started, deadline, experts_pointer) if stream
                        else _read_nonstream(response, started, deadline, experts_pointer))
        result.update(observed)
        result["passed"], result["score_error"] = score_case(case, result["text"])
        if case.kind == "speed":
            result["speed_valid"] = result["text"].strip() == case.expected and result["finish_reason"] == "stop"
        if result["completion_tokens"] is not None and result["wall_s"] > 0:
            result["end_to_end_tokens_per_s"] = result["completion_tokens"] / result["wall_s"]
        hidden_reasoning = (
            result["reasoning_tokens_reported"] is not None
            and result["reasoning_tokens_reported"] > 0
            and not result["reasoning_streamed"]
        )
        if (stream and not hidden_reasoning and result["ttft_s"] is not None
                and result["completion_tokens"] is not None):
            generation_s = result["wall_s"] - result["ttft_s"]
            if generation_s > 0:
                result["tokens_per_s"] = result["completion_tokens"] / generation_s
    except HTTPError as exc:
        result["error"] = f"HTTP {exc.code}"
    except _ProtocolError as exc:
        result["error"] = _redact_secret(f"protocol: {exc}", validated_key)
    except (URLError, TimeoutError, OSError, HTTPException, ValueError) as exc:
        result["error"] = f"transport: {type(exc).__name__}"
    if result["error"] is not None:
        result["error"] = _redact_secret(result["error"], api_key)
    if result["wall_s"] is None:
        result["wall_s"] = time.perf_counter() - started
    return result


def _median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def _summarize(results: list[dict[str, Any]], label: str) -> dict[str, Any]:
    selected = [row for row in results if row["label"] == label]
    scored = [row for row in selected if row["kind"] != "speed"]
    speed = [row for row in selected if row["kind"] == "speed" and row["speed_valid"] is True]
    return {
        "scored_passed": sum(row["passed"] is True for row in scored),
        "scored_total": len(scored),
        "errors": sum(row["error"] is not None for row in selected),
        "speed_probes_valid": len(speed),
        "speed_probes_total": sum(row["kind"] == "speed" for row in selected),
        "median_ttft_s": _median([row["ttft_s"] for row in speed if row["ttft_s"] is not None]),
        "median_tokens_per_s": _median([
            row["tokens_per_s"] for row in speed if row["tokens_per_s"] is not None
        ]),
        "median_end_to_end_tokens_per_s": _median([
            row["end_to_end_tokens_per_s"] for row in speed
            if row["end_to_end_tokens_per_s"] is not None
        ]),
        "active_experts_reported": sum(row["active_experts"] is not None for row in selected),
    }


def _case_manifest(cases: tuple[Case, ...]) -> list[dict[str, Any]]:
    return [
        {"id": case.id, "category": case.category, "kind": case.kind,
         "prompt": case.prompt, "expected": case.expected, "schema": case.schema,
         "max_tokens": case.max_tokens}
        for case in cases
    ]


def _case_manifest_hash(cases: tuple[Case, ...]) -> str:
    encoded = json.dumps(
        {"system_prompt": SYSTEM_PROMPT, "cases": _case_manifest(cases)},
        sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def run_benchmark(
    orrery_url: str, orrery_model: str, qwen_url: str, qwen_model: str,
    cases: tuple[Case, ...] = CASES, repeats: int = 1, timeout_s: float = 30.0,
    stream: bool = True, api_key: str | None = None,
    experts_pointer: str | None = None,
) -> dict[str, Any]:
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    if not orrery_model.strip() or not qwen_model.strip():
        raise ValueError("both model names are required")
    validated_key = _validate_api_key(api_key)
    endpoints = {
        "orrery": build_endpoint(orrery_url),
        "qwen": build_endpoint(qwen_url),
    }
    models = {"orrery": orrery_model, "qwen": qwen_model}
    results: list[dict[str, Any]] = []
    for repeat in range(repeats):
        for index, case in enumerate(cases):
            # Alternate order to reduce systematic first/second-model bias.
            order = ("orrery", "qwen") if (repeat + index) % 2 == 0 else ("qwen", "orrery")
            for label in order:
                row = run_request(
                    endpoints[label], models[label], case, timeout_s=timeout_s,
                    stream=stream, api_key=validated_key, experts_pointer=experts_pointer,
                )
                row.update({"label": label, "model": models[label], "repeat": repeat + 1})
                results.append(row)
    return {
        "suite_version": SUITE_VERSION,
        "case_manifest_sha256": _case_manifest_hash(cases),
        "case_manifest": _case_manifest(cases),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config": {"endpoints": endpoints, "models": models, "repeats": repeats,
                   "timeout_s": timeout_s, "stream": stream, "temperature": 0,
                   "system_prompt": SYSTEM_PROMPT,
                   "experts_pointer": experts_pointer},
        "summary": {label: _summarize(results, label) for label in ("orrery", "qwen")},
        "results": results,
    }


def _resolve_output_path(name: str) -> Path:
    if not isinstance(name, str) or not name.strip() or any(ord(c) < 32 for c in name):
        raise ValueError("output path must be a valid non-empty file path")
    if _is_unc_path(name) or "://" in name:
        raise ValueError("output path must be a local file path")
    target = Path(name).resolve()
    if _is_unc_path(str(target)):
        raise ValueError("output path must be a local file path")
    if target.exists() and target.is_dir():
        raise ValueError("output path must name a file, not a directory")
    return target


def _write_json_atomic(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
            temporary = handle.name
            json.dump(document, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orrery-model", help="model ID served by the Orrery endpoint")
    parser.add_argument("--qwen-model", help="model ID served by the Qwen endpoint")
    parser.add_argument("--orrery-url", default="http://127.0.0.1:11439")
    parser.add_argument("--qwen-url", default="http://127.0.0.1:11435")
    parser.add_argument("--output", default="bench_results.json")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--non-stream", action="store_true", help="disable streaming (TTFT and tok/s unavailable)")
    parser.add_argument("--experts-pointer", help="JSON pointer to a server active-experts field")
    parser.add_argument("--list-cases", action="store_true", help="print suite manifest without network requests")
    args = parser.parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    if args.list_cases:
        for case in CASES:
            print(f"{case.id}\t{case.category}\t{case.kind}")
        print(f"manifest_sha256\t{_case_manifest_hash(CASES)}")
        return 0
    if not args.orrery_model or not args.qwen_model:
        parser.error("--orrery-model and --qwen-model are required unless --list-cases is used")
    try:
        output = _resolve_output_path(args.output)
        validated_key = _validate_api_key(os.environ.get("ORRERY_BENCH_API_KEY"))
        report = run_benchmark(
            args.orrery_url, args.orrery_model, args.qwen_url, args.qwen_model,
            repeats=args.repeats, timeout_s=args.timeout, stream=not args.non_stream,
            api_key=validated_key, experts_pointer=args.experts_pointer,
        )
        _write_json_atomic(output, report)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"Wrote {len(report['results'])} results to {output}")
    for label, summary in report["summary"].items():
        print(f"{label}: {summary['scored_passed']}/{summary['scored_total']} scored, "
              f"{summary['errors']} request errors, median TTFT={summary['median_ttft_s']}, "
              f"median tok/s={summary['median_tokens_per_s']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
