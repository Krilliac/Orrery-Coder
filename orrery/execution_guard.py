"""Explicit permission boundary for native execution of generated code.

Resource containment does not isolate files, credentials or the network. An
isolation backend must implement execution itself before it can be registered.
"""
from __future__ import annotations

import logging
import os
import sys
from collections.abc import Mapping
from typing import Any, Callable


class ExecutionRefused(RuntimeError):
    pass


ISOLATION_BACKENDS: dict[str, Callable] = {}


def _lazy_backend(name: str) -> Callable:
    """Adapter that imports ``orrery.exec_isolation`` on first use, so merely importing this guard stays cheap and
    a missing or misconfigured backend refuses at call time (never falls back to native execution)."""
    def adapter(**request):
        from orrery.exec_isolation import backend_for
        try:
            return backend_for(name)(**request)
        except ExecutionRefused as exc:
            # Callers may replace the message with a generic one; keep the reason (no job content) in the log.
            logging.getLogger("orrery.exec_isolation").error("%s refused: %s", name, exc)
            raise

    def warm_up() -> None:
        from orrery.exec_isolation import backend_for
        getattr(backend_for(name), "warm_up", lambda: None)()

    adapter.warm_up = warm_up  # type: ignore[attr-defined]
    adapter.__name__ = "isolation_" + name.replace("-", "_")
    return adapter


# Registered isolation backends (disposable Windows Sandbox VM, dedicated WSL distro, per-job choice between them).
for _name in ("windows-sandbox", "wsl", "auto"):
    ISOLATION_BACKENDS[_name] = _lazy_backend(_name)


def selected_execution_backend() -> Callable | None:
    """Resolve an explicit selection, including refusing an explicitly empty value."""
    selection = os.environ.get("ORRERY_EXEC_ISOLATION")
    if selection is None:
        return None
    backend = selection.strip()
    if not backend:
        raise ExecutionRefused("ORRERY_EXEC_ISOLATION is set but empty")
    adapter = ISOLATION_BACKENDS.get(backend)
    if not callable(adapter):
        raise ExecutionRefused("ORRERY_EXEC_ISOLATION names an unsupported isolation backend")
    return adapter


def backend_capabilities(adapter: Callable) -> dict[str, dict[str, str]]:
    """Ask the adapter for available languages/toolchain versions and shells.

    ``adapter(kind="capabilities")`` returns ``{"languages": {"cpp": "clang 18"},
    "shells": {"bash": "bash 5"}}``. Missing entries mean unavailable. Discovery
    runs trusted adapter code and must neither execute a sample nor consult host
    toolchains as a fallback.

    Execution requests retain their caller-specific fields and carry ``limits``
    with ``max_stdout_bytes``, ``max_stderr_bytes`` and ``wall_time_s``. Adapters
    must enforce these while collecting output and terminate the guest at the
    wall deadline. Hosts accept output fields as raw ``bytes`` (preferred) or
    legacy ``str``. They check raw byte lengths before decoding, and reject
    oversized/late results before cleaning, copying or judging their contents.
    For tool use the host sends the task's explicit environment overrides,
    required tools (`needs`) and hidden tools (`hide`). The adapter supplies a
    private guest profile and PATH and applies these constraints there.
    For multilang execution, each ``ProcOutcome`` carries a boolean ``truncated``
    flag that must be ``True`` whenever captured stdout was truncated or dropped
    to fit ``max_stdout_bytes``; any truncated run outcome fails host judging
    even if the completion token appears as the final returned line.
    The adapter owns transport/deserialization bounds because allocating its
    return value happens before the host can inspect it.
    Pass/fail judging remains in the host.
    """
    try:
        result = adapter(kind="capabilities")
    except Exception:
        raise ExecutionRefused("isolation backend capability discovery failed") from None
    if not isinstance(result, Mapping):
        raise ExecutionRefused("isolation backend returned invalid capabilities")
    capabilities = {}
    for category in ("languages", "shells"):
        entries = result.get(category)
        if not isinstance(entries, Mapping) or len(entries) > 64:
            raise ExecutionRefused("isolation backend returned invalid capabilities")
        validated = {}
        for name, version in entries.items():
            if type(name) is not str or not name or len(name) > 32:
                raise ExecutionRefused("isolation backend returned invalid capabilities")
            validated[name] = bounded_backend_text(version, 512)
        capabilities[category] = validated
    return capabilities


def bounded_backend_text(value: object, max_bytes: int) -> str:
    """Check raw bytes before decoding, and legacy strings before copying."""
    if type(value) is bytes:
        if len(value) > max_bytes:
            raise ExecutionRefused("isolation backend exceeded an output byte limit")
        return value.decode("utf-8", errors="replace")
    if type(value) is not str:
        raise ExecutionRefused("isolation backend returned an invalid output string")
    if len(value) > max_bytes or len(value.encode("utf-8", errors="replace")) > max_bytes:
        raise ExecutionRefused("isolation backend exceeded an output byte limit")
    return value


def inspect_selected_backend_capabilities(adapter: Callable | None = None) -> dict[str, Any]:
    """Return validated capability discovery for the explicit or selected isolation backend.

    When ``adapter`` is ``None``, resolves ``selected_execution_backend()`` without invoking
    any GPU or host toolchain fallback.
    """
    resolved = selected_execution_backend() if adapter is None else adapter
    if resolved is None:
        return {"configured": False, "capabilities": {"languages": {}, "shells": {}}}
    if not callable(resolved):
        raise ExecutionRefused("isolation backend adapter is not callable")
    return {
        "configured": True,
        "capabilities": backend_capabilities(resolved),
    }


def require_execution_permission(allow_unsandboxed_exec: bool = False) -> Callable | None:
    """Return the selected trusted adapter, or None for explicitly enabled native execution.

    Adapters receive a ``kind`` keyword (tooluse or multilang) and execution
    parameters. Each caller validates adapter output before using it.
    """
    adapter = selected_execution_backend()
    if adapter is not None:
        return adapter  # an isolation backend is selected: nothing runs natively, so no "native privileges" warning
    if allow_unsandboxed_exec:
        print("WARNING: --allow-unsandboxed-exec permits generated code to run with the owner's native privileges.",
              file=sys.stderr)
    if not allow_unsandboxed_exec:
        raise ExecutionRefused("generated code execution requires --allow-unsandboxed-exec")
