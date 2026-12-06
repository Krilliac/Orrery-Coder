"""Isolation backends for model-generated code (see ``orrery/execution_guard.py`` for the gate).

``ORRERY_EXEC_ISOLATION`` = ``windows-sandbox`` (disposable Hyper-V VM, primary), ``wsl`` (dedicated locked-down WSL2
distro, secondary) or ``auto``. The adapters are registered lazily by ``execution_guard`` so importing the guard never
imports this package. Operator notes: ``orrery-zero/exec_isolation/README.md``.
"""
from __future__ import annotations

from orrery.execution_guard import ExecutionRefused


def backend_for(name: str):
    """Return the adapter callable for a backend name (imports the heavy modules on first use)."""
    if name == "windows-sandbox":
        from . import auto, wsb  # noqa: F401 - auto wires the ``warm_up`` hooks
        return wsb.windows_sandbox_backend
    if name == "wsl":
        from . import auto, wsl  # noqa: F401
        return wsl.wsl_backend
    if name == "auto":
        from . import auto
        return auto.auto_backend
    raise ExecutionRefused("unknown isolation backend")


def isolation_counters() -> dict:
    """Run counters of the isolation sessions that exist in this process (never creates one, never imports a backend that was not used):
    ``{"windows-sandbox": {...}, "wsl": {...}}`` from each session's ``summary()``; empty when no backend was used. For run reports."""
    import sys
    out: dict = {}
    for key, module_name in (("windows-sandbox", "orrery.exec_isolation.wsb"), ("wsl", "orrery.exec_isolation.wsl")):
        module = sys.modules.get(module_name)
        session = getattr(module, "_SESSION", None) if module is not None else None
        if session is not None:
            out[key] = session.summary()
    return out
