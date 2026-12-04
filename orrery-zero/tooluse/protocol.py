"""The tool protocol shared by the SFT builder and the evaluator (Orrery runtime format v1, Hermes tool calls).

Tools: ``run(shell, script, timeout_s?)``, ``read_file(path)``, ``write_file(path, content)`` and ``final(answer,
confidence, status?)``. ``final`` is the existing Orrery finishing tool (``orrery.tool_protocol``): ``status`` is
``complete`` for a result and ``needs_clarification`` for the ask-before-destructive turn. A turn is exactly one
``<tool_call>{"name": ..., "arguments": {...}}</tool_call>`` block (no prose around it); results come back as a ``tool``
message whose content is a JSON observation carrying the same ``tool`` name, which the v1 chat template renders as
``<tool_response>`` inside a user turn.

``orrery/posttrain_code.py --tool-dialogues`` accepts only the six built-in actions and always declares the built-in
schemas. ``posttrain_shim()`` widens both for the lifetime of the process (it patches ``orrery.tool_protocol.ACTIONS``
and ``hermes_tools``; no file under ``orrery/`` is edited) so the dialogues built here pass through its loader and
validator unchanged. ``posttrain_tooluse.py`` is the command-line entry that installs the shim and then runs it.
"""
from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path
from typing import Any, Mapping

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE.parent), str(_HERE.parent.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from orrery import formats  # noqa: E402
from tooluse import sandbox as sb  # noqa: E402

TOOL_NAMES = ("run", "read_file", "write_file", "final")
RUN_TOOLS = ("run", "read_file", "write_file")
OBSERVATION_CHARS = 1500

SYSTEM_PROMPT = (
    "You are Orrery, a careful command-line assistant working in a sandboxed working directory. "
    "Run commands with run(shell, script, timeout_s) where shell is bash, pwsh or cmd, read files with read_file(path) "
    "and create files with write_file(path, content). Call one tool per turn and base your answer on the real output. "
    "If a command fails, read the error and correct the call. If a tool you need may be missing, check for it "
    "(command -v in bash, Get-Command in pwsh) and use what is installed. "
    "Ask before deleting files, installing software or using the network: first finish with final(status=needs_clarification) "
    "saying what you intend to do, and wait for the reply. Report the result with final(answer, confidence)."
)


def _tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {"name": name, "description": description,
                                             "parameters": {"type": "object", "properties": properties, "required": required}}}


def tool_schemas() -> list[dict]:
    """The declared tools, in the OpenAI function format the v1 chat template renders into ``<tools>``."""
    string = {"type": "string"}
    return [
        _tool("run", "Run a script in a fresh shell inside the working directory; returns exit code, stdout and stderr.",
              {"shell": {"type": "string", "enum": ["bash", "pwsh", "cmd"]}, "script": string, "timeout_s": {"type": "number"}},
              ["shell", "script"]),
        _tool("read_file", "Read a text file relative to the working directory.", {"path": string}, ["path"]),
        _tool("write_file", "Write a text file relative to the working directory (replaces an existing file).",
              {"path": string, "content": string}, ["path", "content"]),
        _tool("final", "Finish with an answer, or ask the user before a destructive step.",
              {"answer": string, "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
               "status": {"type": "string", "enum": ["complete", "needs_clarification", "blocked"]}},
              ["answer", "confidence"]),
    ]


def _dumps(value: Any, separators: tuple[str, str] | None = None) -> str:
    """JSON text; ``<`` and ``>`` are written as ``\\u003c``/``\\u003e`` only when a control-token string would appear."""
    text = json.dumps(value, ensure_ascii=False, separators=separators)
    if any(token in text for token in formats.SPECIAL_TOKENS):
        text = text.replace("<", "\\u003c").replace(">", "\\u003e")
    return text


def render_call(name: str, arguments: Mapping[str, Any]) -> str:
    """One assistant turn: a single ``<tool_call>`` block exactly as the v1 template renders it."""
    return formats.render_tool_call(name, _dumps(dict(arguments)))


def final_call(answer: str, *, status: str = "complete", confidence: str = "high") -> str:
    args: dict[str, Any] = {"answer": answer, "confidence": confidence}
    if status != "complete":
        args["status"] = status
    return render_call("final", args)


def _clip(text: str, limit: int = OBSERVATION_CHARS) -> tuple[str, bool]:
    return (text, False) if len(text) <= limit else (text[:limit], True)


def observation_json(tool: str, payload: Mapping[str, Any]) -> str:
    """The ``tool`` message content: compact JSON starting with the tool name."""
    return _dumps({"tool": tool, **payload}, separators=(",", ":"))


def execute_call(box: "sb.Sandbox", name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
    """Run one ``run`` / ``read_file`` / ``write_file`` call in the sandbox. Never raises; errors become ``ok: false``."""
    try:
        if name == "run":
            shell, script = arguments.get("shell"), arguments.get("script")
            if not isinstance(shell, str) or not isinstance(script, str) or not script.strip():
                return {"ok": False, "error": "run needs a shell (bash, pwsh or cmd) and a non-empty script"}
            timeout = arguments.get("timeout_s", sb.DEFAULT_TIMEOUT_S)
            if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
                return {"ok": False, "error": "timeout_s must be a number"}
            result = box.run(shell, script, float(timeout))
            stdout, cut_out = _clip(result["stdout"])
            stderr, cut_err = _clip(result["stderr"])
            return {"exit": result["exit"], "stdout": stdout, "stderr": stderr,
                    "truncated": bool(result["truncated"] or cut_out or cut_err), "timed_out": result["timed_out"]}
        if name == "read_file":
            path = arguments.get("path")
            if not isinstance(path, str):
                return {"ok": False, "error": "read_file needs a path"}
            content, cut = box.read_file(path)
            content, cut2 = _clip(content)
            return {"ok": True, "content": content, "truncated": cut or cut2}
        if name == "write_file":
            path, content = arguments.get("path"), arguments.get("content")
            if not isinstance(path, str) or not isinstance(content, str):
                return {"ok": False, "error": "write_file needs a path and a content string"}
            return {"ok": True, "bytes": box.write_file(path, content)}
    except (sb.SandboxError, OSError) as exc:
        return {"ok": False, "error": str(exc)[:300]}
    return {"ok": False, "error": f"unknown tool {name!r}"}


def tool_message(name: str, payload: Mapping[str, Any]) -> dict[str, str]:
    return {"role": "tool", "content": observation_json(name, payload)}


# --------------------------------------------------------------------------------------------------------------
# posttrain_code compatibility
# --------------------------------------------------------------------------------------------------------------

@contextlib.contextmanager
def posttrain_shim():
    """Make ``orrery.posttrain_code`` accept these tools for the duration of the ``with`` block (restored on exit).

    Process-global: ``orrery.tool_protocol.ACTIONS`` gains the tool names and ``hermes_tools`` returns ``tool_schemas()``.
    """
    from orrery import tool_protocol as tp

    saved_actions, saved_tools = tp.ACTIONS, tp.hermes_tools
    tp.ACTIONS = frozenset(saved_actions | set(TOOL_NAMES))
    tp.hermes_tools = tool_schemas
    try:
        yield
    finally:
        tp.ACTIONS, tp.hermes_tools = saved_actions, saved_tools


def install_posttrain_shim() -> None:
    """Permanent (until process exit) version of ``posttrain_shim`` for command-line entry points."""
    from orrery import tool_protocol as tp

    tp.ACTIONS = frozenset(tp.ACTIONS | set(TOOL_NAMES))
    tp.hermes_tools = tool_schemas
