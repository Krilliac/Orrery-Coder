"""``ORRERY_EXEC_ISOLATION=auto``: pick a backend per job, never fall back to native execution.

* Jobs that need Windows go to windows-sandbox, or are refused when it is unavailable: every tool-use task (its ground
  truth was generated with Windows shells, Git Bash path spellings and ``C:/sandbox``) and the ``ps1`` and ``cs`` languages.
* Every other multilang job goes to wsl when the distro's self-checks pass, otherwise it is refused (windows-sandbox is
  deliberately not used as a quiet substitute: its toolchains, paths and timings differ, so results would be
  incomparable).
"""
from __future__ import annotations

import logging

from orrery.execution_guard import ExecutionRefused
from . import langspec, wsb, wsl


def _safe(call):
    """One backend's capability probe. ANY failure of it (not only a refusal) leaves that backend out of the answer: an unexpected error
    while probing Windows Sandbox must not abort a job that only needs the distro, or the other way round."""
    try:
        return call(), None
    except ExecutionRefused as exc:
        return None, str(exc)
    except Exception as exc:
        logging.getLogger("orrery.exec_isolation").warning("auto isolation: a backend capability probe failed unexpectedly", exc_info=True)
        return None, "unexpected %s while probing" % type(exc).__name__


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


def _warm(kind: str | None = None, lang: str | None = None) -> None:
    """Prepare the backend that will run the job, before the caller's wall clock starts. With the job's ``kind`` (and ``lang``) only that
    backend is booted or restarted (tool-use and ``ps1``/``cs`` -> windows-sandbox, every other multilang job -> wsl); a failure there is
    the job's refusal. Without them (the zero-argument call callers make today) both backends are probed through ``capabilities``."""
    if kind == "tooluse" or (kind == "multilang" and lang in langspec.NEEDS_WINDOWS_LANGS):
        wsb.get_session().ensure_ready()
    elif kind == "multilang":
        wsl.get_session().ensure_ready()
    else:
        auto_backend(kind="capabilities")


auto_backend.warm_up = _warm  # type: ignore[attr-defined]
wsb.windows_sandbox_backend.warm_up = lambda: wsb.get_session().ensure_ready()  # type: ignore[attr-defined]
wsl.wsl_backend.warm_up = lambda: wsl.get_session().ensure_ready()  # type: ignore[attr-defined]
