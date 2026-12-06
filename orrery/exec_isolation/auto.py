"""``ORRERY_EXEC_ISOLATION=auto``: pick a backend per job, never fall back to native execution.

* Jobs that need Windows go to windows-sandbox, or are refused when it is unavailable: every tool-use task (its ground
  truth was generated with Windows shells, Git Bash path spellings and ``C:/sandbox``) and the ``ps1`` and ``cs`` languages.
* Every other multilang job goes to wsl when the distro's self-checks pass, otherwise it is refused (windows-sandbox is
  deliberately not used as a quiet substitute: its toolchains, paths and timings differ, so results would be
  incomparable).
"""
from __future__ import annotations

from orrery.execution_guard import ExecutionRefused
from . import langspec, wsb, wsl


def _safe(call):
    try:
        return call(), None
    except ExecutionRefused as exc:
        return None, str(exc)


def auto_backend(**request):
    kind = request.get("kind")
    if kind == "capabilities":
        windows, windows_error = _safe(lambda: wsb.get_session().capabilities())
        linux, linux_error = _safe(lambda: wsl.get_session().capabilities())
        languages: dict[str, str] = {}
        if windows:
            languages.update({k: v for k, v in windows["languages"].items() if k in langspec.NEEDS_WINDOWS_LANGS})
        if linux:
            languages.update({k: v for k, v in linux["languages"].items() if k not in langspec.NEEDS_WINDOWS_LANGS})
        shells = dict(windows["shells"]) if windows else {}
        if not languages and not shells:
            raise ExecutionRefused("auto isolation: neither windows-sandbox (%s) nor wsl (%s) is usable"
                                   % (windows_error, linux_error))
        return {"languages": languages, "shells": shells}
    if kind == "tooluse":
        return wsb.windows_sandbox_backend(**request)
    if kind == "multilang":
        if request.get("lang") in langspec.NEEDS_WINDOWS_LANGS:
            return wsb.windows_sandbox_backend(**request)
        return wsl.wsl_backend(**request)
    raise ExecutionRefused("unsupported request kind for auto isolation")


def _warm() -> None:
    auto_backend(kind="capabilities")


auto_backend.warm_up = _warm  # type: ignore[attr-defined]
wsb.windows_sandbox_backend.warm_up = lambda: wsb.get_session().ensure_ready()  # type: ignore[attr-defined]
wsl.wsl_backend.warm_up = lambda: wsl.get_session().ensure_ready()  # type: ignore[attr-defined]
