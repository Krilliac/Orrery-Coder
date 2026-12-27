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


def seccomp_policy_summary(arch: str | None = None) -> dict:
    """Read-only summary of unconditionally denied seccomp syscalls (pure stdlib, zero spawn)."""
    from .guest import seccomp

    target = seccomp.machine_arch() if arch is None else arch
    canonical = {"amd64": "x86_64", "arm64": "aarch64"}.get(target, target)
    if canonical not in seccomp.ARCHES:
        if arch is not None:
            raise ValueError(f"Unsupported seccomp architecture: {arch!r}")
        canonical = "x86_64"
    actions = seccomp.denied_actions(canonical)
    return {
        "arch": canonical,
        "denied_syscall_count": len(actions),
        "enosys_syscalls": sorted(name for name, (_nr, err) in actions.items() if err == seccomp.ENOSYS),
    }
