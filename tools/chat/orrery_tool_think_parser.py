"""Parse a single Orrery v1 assistant completion. No model or template imports.

Pass the decoded assistant suffix, with the XML markers intact. Recovery keeps
valid *sibling* calls for inspection. Use strict=True before considering any
calls for dispatch, then check authorization and the tool's argument schema.
This module never executes a tool. Do not log private reasoning or raw spans.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Collection
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypedDict

CHAT_TEMPLATE_PATH = Path(__file__).resolve().with_name("orrery_moe_chat.jinja")
MAX_TEXT_CHARS = 4 * 1024 * 1024
MAX_CALL_BYTES = 256 * 1024
MAX_CALLS = 64
MAX_JSON_DEPTH = 64
MAX_JSON_VALUES = 16_384
MAX_BLOCKS = 256

_HEADER = "<|im_start|>assistant\n"
_TURN = re.compile(r"<\|im_(?:end|start)\|>|<eos>|<bos>")
_TAG = re.compile(r"</?(?:think|tool_call)>")
_THINK = re.compile(r"</?think>")
_CALL_TOKEN = re.compile(r'["\\]|</?(?:think|tool_call)>')
_NAME = re.compile(r"[A-Za-z0-9_.-]{1,128}")


class ToolCall(TypedDict):
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class Issue:
    """Half-open character offsets into the original text, excluding any stop."""

    code: str
    start: int
    end: int
    message: str


class ParseError(ValueError):
    """Strict-mode failure. Diagnostics deliberately exclude the raw payload."""

    def __init__(self, errors: list[Issue]):
        self.errors = tuple(errors)
        first = errors[0]
        super().__init__(f"{first.code} at character {first.start}: {first.message}")


@dataclass
class AssistantTurn:
    content: str = ""
    reasoning_blocks: list[str] = field(default_factory=list, repr=False)
    tool_calls: list[ToolCall] = field(default_factory=list)
    errors: list[Issue] = field(default_factory=list)

    @property
    def reasoning_content(self) -> str | None:
        return "\n".join(self.reasoning_blocks) if self.reasoning_blocks else None

    def to_message(self, *, string_arguments: bool = False) -> dict[str, Any]:
        """Build template history, optionally encoding arguments for OpenAI clients."""
        if self.errors:
            raise ParseError(self.errors)
        message: dict[str, Any] = {"role": "assistant", "content": self.content}
        if self.reasoning_blocks:
            message["reasoning_content"] = self.reasoning_content
        if self.tool_calls:
            calls = []
            for call in self.tool_calls:
                arguments = call["arguments"]
                fn = {
                    "name": call["name"],
                    "arguments": json.dumps(arguments, ensure_ascii=False, allow_nan=False)
                    if string_arguments
                    else arguments,
                }
                calls.append({"type": "function", "function": fn})
            message["tool_calls"] = calls
        return message


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate key")
        result[key] = value
    return result


def _finite(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("non-finite number")
    return value


def _load(raw: str) -> Any:
    """Bound decoded JSON and reject lossy extensions of the JSON data model."""
    try:
        value = json.loads(raw, object_pairs_hook=_unique, parse_float=_finite, parse_constant=_finite)
        stack = [(value, 0)]
        count = 0
        while stack:
            item, depth = stack.pop()
            count += 1
            if depth > MAX_JSON_DEPTH or count > MAX_JSON_VALUES:
                raise ValueError("JSON limits exceeded")
            if isinstance(item, dict):
                for key, child in item.items():
                    key.encode("utf-8")
                    stack.append((child, depth + 1))
            elif isinstance(item, list):
                stack.extend((child, depth + 1) for child in item)
            elif isinstance(item, str):
                # Reject isolated surrogates, including JSON escapes.
                item.encode("utf-8")
    except (ValueError, OverflowError, RecursionError):
        raise ValueError("Invalid JSON or JSON limits exceeded") from None
    return value


def parse_tool_call_json(raw: str) -> ToolCall:
    """Validate one unwrapped Hermes object, including JSON-encoded arguments."""
    if not isinstance(raw, str):
        raise TypeError("Expected JSON text")
    if len(raw) > MAX_CALL_BYTES or len(raw.encode("utf-8", "surrogatepass")) > MAX_CALL_BYTES:
        raise ValueError("Tool payload exceeds the byte limit")
    obj = _load(raw)
    if not isinstance(obj, dict) or obj.keys() != {"name", "arguments"}:
        raise ValueError("Expected exactly name and arguments")
    name, arguments = obj["name"], obj["arguments"]
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise ValueError("Invalid tool name")
    if isinstance(arguments, str):
        arguments = _load(arguments)
    if isinstance(arguments, dict):
        return {"name": name, "arguments": arguments}
    raise ValueError("Expected an arguments object")


def _think_end(text: str, start: int, limit: int) -> tuple[int, bool]:
    """Treat all tool markup within reasoning as inert, even on a nested error."""
    depth = 1
    nested = False
    for token in _THINK.finditer(text, start, limit):
        if token[0] == "<think>":
            depth += 1
            nested = True
        else:
            depth -= 1
            if not depth:
                return token.end(), nested
    return -1, nested


def _call_end(text: str, start: int, limit: int) -> tuple[int, bool]:
    """Find an unquoted close without mistaking a JSON string for framing.

    Consume nested frames as one invalid unit. If a broken string or a crossed
    reasoning boundary makes the next frame ambiguous, quarantine the suffix.
    """
    depth = 1
    nested = quoted = False
    escaped_at = -1
    for token in _CALL_TOKEN.finditer(text, start, limit):
        if token.start() == escaped_at:
            continue
        tag = token[0]
        if tag == '"':
            quoted = not quoted
        elif quoted:
            if tag == "\\":
                escaped_at = token.end()
        elif tag == "<tool_call>":
            depth += 1
            nested = True
        elif tag == "</tool_call>":
            depth -= 1
            if not depth:
                return token.end(), nested
        elif tag != "\\":
            return -1, nested
    return -1, nested


def _parse(text: str, allowed: frozenset[str] | None) -> AssistantTurn:
    turn = AssistantTurn()
    if len(text) > MAX_TEXT_CHARS:
        turn.errors.append(Issue("too_long", 0, len(text), "Completion exceeds the character limit"))
        return turn
    pos = len(_HEADER) if text.startswith(_HEADER) else 0
    stop = _TURN.search(text, pos)
    limit = stop.start() if stop else len(text)
    visible: list[str] = []
    blocks = calls = 0
    while match := _TAG.search(text, pos, limit):
        tag, start, body = match[0], match.start(), match.end()
        chunk = text[pos:start]
        blocks += 1
        if blocks > MAX_BLOCKS:
            visible.append(chunk)
            turn.errors.append(Issue("too_many_blocks", start, limit, "Too many control blocks"))
            break
        if tag.startswith("</"):
            turn.errors.append(Issue("unexpected_close", start, body, "Unmatched closing tag"))
            if tag == "</think>":
                # A missing opening tag could mean the whole prefix was private.
                visible.clear()
                turn.tool_calls.clear()
            else:
                visible.append(chunk)
            pos = body
            continue
        thinking = tag == "<think>"
        # Discard only the template's separator, preserving indentation in prose.
        visible.append(chunk if thinking else chunk.removesuffix("\n"))
        end, nested = (_think_end if thinking else _call_end)(text, body, limit)
        if end < 0:
            code = "unclosed_think" if thinking else "unclosed_tool_call"
            turn.errors.append(Issue(code, start, limit, "Missing or ambiguous closing tag"))
            break
        pos = end
        if nested:
            turn.errors.append(Issue("nested_block", start, end, "Nested control block"))
            continue
        if thinking:
            reasoning = text[body : end - len("</think>")]
            turn.reasoning_blocks.append(reasoning.removeprefix("\n").removesuffix("\n"))
            if text.startswith("\n", pos):
                pos += 1
            continue
        calls += 1
        if calls > MAX_CALLS:
            turn.errors.append(Issue("too_many_calls", start, limit, "Too many tool calls"))
            break
        try:
            call = parse_tool_call_json(text[body : end - len("</tool_call>")])
        except ValueError as exc:
            turn.errors.append(Issue("invalid_tool_call", start, end, str(exc)))
            continue
        if allowed is not None and call["name"] not in allowed:
            turn.errors.append(Issue("unknown_tool", start, end, "Tool is not in the allowlist"))
            continue
        turn.tool_calls.append(call)
    else:
        visible.append(text[pos:limit])
    if stop and stop[0] not in ("<|im_end|>", "<eos>"):
        turn.errors.append(
            Issue("unexpected_turn", stop.start(), stop.end(), "Unexpected turn boundary")
        )
    turn.content = "".join(visible)
    return turn


def parse_assistant(
    text: str, *, strict: bool = False, allowed_tools: Collection[str] | None = None
) -> AssistantTurn:
    """Split one turn into public content, private reasoning, calls and issues.

    Exact tags are protocol markers, even in examples. Send only assistant text.
    A complete bad frame is skipped. Ambiguous framing stops recovery. By default
    errors are returned with source spans. strict=True raises on any issue.
    An empty allowed_tools collection explicitly permits no calls.
    """
    if not isinstance(text, str):
        raise TypeError("Expected assistant text")
    if isinstance(allowed_tools, (str, bytes)):
        raise TypeError("Expected a collection of tool names")
    allowed = None if allowed_tools is None else frozenset(allowed_tools)
    turn = _parse(text, allowed)
    if strict and turn.errors:
        raise ParseError(turn.errors)
    return turn
