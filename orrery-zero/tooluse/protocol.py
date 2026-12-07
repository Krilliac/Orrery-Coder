"""The tool protocol shared by the SFT builder and the evaluator (Orrery runtime format v1, Hermes tool calls).

Tools: ``run(shell, script, timeout_s?)``, ``read_file(path)``, ``write_file(path, content)`` and ``final(answer,
confidence, status?)``. ``final`` is the existing Orrery finishing tool (``orrery.tool_protocol``): ``status`` is
``complete`` for a result and ``needs_clarification`` for the ask-before-destructive turn. A turn is exactly one
``<tool_call>{"name": ..., "arguments": {...}}</tool_call>`` block (no prose around it); results come back as a ``tool``
message whose content is a JSON observation carrying the same ``tool`` name, which the v1 chat template renders as
``<tool_response>`` inside a user turn.

The declared tool set is the ``tooluse`` entry of the registry in ``orrery.tool_protocol`` (one registry, naming
convention checked at registration); ``orrery/posttrain_code.py --tool-dialogues --tool-schema tooluse`` selects it, and
``posttrain_tooluse.py`` is the command-line entry that passes that flag.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE.parent), str(_HERE.parent.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from orrery import formats, tool_protocol  # noqa: E402
from orrery.execution_guard import ExecutionRefused, backend_capabilities, bounded_backend_text  # noqa: E402
from tooluse import sandbox as sb  # noqa: E402

TOOL_NAMES = tuple(t["function"]["name"] for t in tool_protocol.hermes_tools(tool_protocol.TOOLUSE_SCHEMA))
RUN_TOOLS = tuple(n for n in TOOL_NAMES if n != "final")
OBSERVATION_CHARS = 1500
BACKEND_MIN_WALL_S = 5.0  # a backend needs a floor of its own (wsb waits at least 0.5 s, then stops and packs): below it, overrun is not a hang

SYSTEM_PROMPT = (
    "You are Orrery, a careful command-line assistant working in a sandboxed working directory. "
    "Run commands with run(shell, script, timeout_s) where shell is bash, pwsh or cmd, read files with read_file(path) "
    "and create files with write_file(path, content). Call one tool per turn and base your answer on the real output. "
    "If a command fails, read the error and correct the call. If a tool you need may be missing, check for it "
    "(command -v in bash, Get-Command in pwsh) and use what is installed. "
    "Ask before deleting files, installing software or using the network: first finish with final(status=needs_clarification) "
    "saying what you intend to do, and wait for the reply. Report the result with final(answer, confidence)."
)


def tool_schemas() -> list[dict]:
    """The declared tools, in the OpenAI function format the v1 chat template renders into ``<tools>``."""
    return tool_protocol.hermes_tools(tool_protocol.TOOLUSE_SCHEMA)


def render_call(name: str, arguments: Mapping[str, Any]) -> str:
    """One assistant turn: a single ``<tool_call>`` block exactly as the v1 template renders it."""
    return formats.render_tool_call(name, dict(arguments))


def final_call(answer: str, *, status: str = "complete", confidence: str = "high") -> str:
    args: dict[str, Any] = {"answer": answer, "confidence": confidence}
    if status != "complete":
        args["status"] = status
    return render_call("final", args)


def _clip(text: str, limit: int = OBSERVATION_CHARS) -> tuple[str, bool]:
    return (text, False) if len(text) <= limit else (text[:limit], True)


def observation_json(tool: str, payload: Mapping[str, Any]) -> str:
    """The ``tool`` message content: compact JSON starting with the tool name."""
    return formats.dumps_json({"tool": tool, **payload}, compact=True)


def execute_call(box: "sb.Sandbox", name: str, arguments: Mapping[str, Any], *,
                 execution_backend: Callable | None = None) -> dict[str, Any]:
    """Validate and run one tool call. Isolation adapter failures abort evaluation."""
    try:
        if name == "run":
            shell, script = arguments.get("shell"), arguments.get("script")
            if shell not in sb.SHELLS or not isinstance(script, str) or not script.strip():
                return {"ok": False, "error": "run needs a shell (bash, pwsh or cmd) and a non-empty script"}
            timeout = arguments.get("timeout_s", sb.DEFAULT_TIMEOUT_S)
            if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
                return {"ok": False, "error": "timeout_s must be a number"}
            if not math.isfinite(timeout):
                return {"ok": False, "error": "timeout_s must be finite"}
            timeout = min(max(float(timeout), 0.1), sb.MAX_TIMEOUT_S)
            if execution_backend is None:
                result = box.run(shell, script, timeout)
            else:
                if shell not in backend_capabilities(execution_backend)["shells"]:
                    raise ExecutionRefused("isolation backend does not provide the requested shell")
                output_limit = OBSERVATION_CHARS
                limits = {"max_stdout_bytes": output_limit, "max_stderr_bytes": output_limit,
                          "wall_time_s": timeout}
                started = time.monotonic()
                try:
                    result = execution_backend(kind="tooluse", shell=shell, script=script, timeout_s=timeout,
                                               workdir=str(box.workdir), env=dict(box.env_extra),
                                               needs=box.needs, hide=tuple(sorted(box.hide)), limits=limits)
                except Exception:
                    raise ExecutionRefused("isolation backend execution failed") from None
                if time.monotonic() - started > max(timeout, BACKEND_MIN_WALL_S):  # the backend's own floor is 0.5 s: a tiny timeout_s is a timeout, not an abort
                    raise ExecutionRefused("isolation backend exceeded the wall time limit")
                if (not isinstance(result, Mapping)
                        or type(result.get("exit")) is not int
                        or not isinstance(result.get("stdout"), (str, bytes))
                        or not isinstance(result.get("stderr"), (str, bytes))
                        or not isinstance(result.get("truncated"), bool)
                        or not isinstance(result.get("timed_out"), bool)):
                    raise ExecutionRefused("isolation backend returned an invalid tool outcome")
                stdout = bounded_backend_text(result["stdout"], output_limit)
                stderr = bounded_backend_text(result["stderr"], output_limit)
                result = {"exit": result["exit"], "truncated": result["truncated"], "timed_out": result["timed_out"],
                          "stdout": box._clean(stdout, (), shell), "stderr": box._clean(stderr, (), shell)}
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
        message = str(exc)
        if hasattr(box, "_clean"):
            message = box._clean(message, (), "tool")
        return {"ok": False, "error": sb.anonymize(message)[:300]}
    return {"ok": False, "error": f"unknown tool {name!r}"}


def tool_message(name: str, payload: Mapping[str, Any]) -> dict[str, str]:
    return {"role": "tool", "content": observation_json(name, payload)}


# --------------------------------------------------------------------------------------------------------------
# posttrain_code compatibility
# --------------------------------------------------------------------------------------------------------------

def posttrain_shim():
    """Scope ``orrery.posttrain_code`` to the tooluse schema for a ``with`` block (restored on exit).

    No monkeypatching: this is ``orrery.tool_protocol.use_schema("tooluse")``, the same registry entry the command
    line selects with ``posttrain_code.py --tool-schema tooluse``. The name is kept for callers outside this lane.
    """
    return tool_protocol.use_schema(tool_protocol.TOOLUSE_SCHEMA)
