"""Guest-side job engine shared by the Windows Sandbox runner, the WSL runner and the unit-test fake layers.

``run_job`` is given a trusted job spec (written by the host), the job's input bundle and an *executor* (the only
part that starts processes, so tests substitute a scripted one). It never trusts the content of the bundle or of the
files a job produces beyond the limits in the spec. Stdlib only.
"""
from __future__ import annotations

import base64
import hashlib
import os
import time
from dataclasses import dataclass, field

try:
    from . import bundle
except ImportError:  # run as a top-level script inside the guest
    import bundle  # type: ignore[no-redef]

PROTO = 1
MAX_STEPS = 8
MAX_ARGV = 64
MAX_ARG_BYTES = 40000


@dataclass
class StepOutcome:
    exit: int | None
    timed_out: bool = False
    truncated: bool = False
    stdout: bytes = b""
    stderr: bytes = b""
    seconds: float = 0.0
    launch_error: str | None = None


class SpecError(ValueError):
    pass


class NotQuiet(Exception):
    """The job's user still has running processes after the bounded kill loop, so its work tree must not be read back."""


def close_idle_streams(streams, readers) -> list[bool]:
    """Close each stream whose drain thread has finished; return which ones were left open. ``BufferedReader.close()`` takes the lock that
    a blocked ``read1()`` holds, so closing a stream a live reader is still waiting on would hang the runner until the pipe's other end
    closes (a process outside the job object can hold it)."""
    left_open = []
    for stream, reader in zip(streams, readers):
        if reader.is_alive():
            left_open.append(True)
            continue
        left_open.append(False)
        try:
            stream.close()
        except OSError:
            pass
    return left_open


NOT_QUIET = "job-not-quiet"  # the error text of the result the runner then returns; the host fails that sample as untrusted


def _check_spec(spec: dict) -> None:
    if not isinstance(spec, dict) or spec.get("proto") != PROTO:
        raise SpecError("bad spec")
    steps = spec.get("steps")
    if not isinstance(steps, list) or not 1 <= len(steps) <= MAX_STEPS:
        raise SpecError("bad steps")
    for step in steps:
        argv = step.get("argv")
        if (not isinstance(argv, list) or not 1 <= len(argv) <= MAX_ARGV
                or not all(isinstance(a, str) and "\x00" not in a and len(a.encode("utf-8")) <= MAX_ARG_BYTES for a in argv)):
            raise SpecError("bad argv")
        timeout = step.get("timeout_s")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0 < timeout <= 3600:
            raise SpecError("bad timeout")
        if step.get("label") not in ("compile", "run", "main"):
            raise SpecError("bad label")
    for key in ("max_stdout_bytes", "max_stderr_bytes"):
        value = spec.get("limits", {}).get(key)
        if type(value) is not int or not 1 <= value <= 4 << 20:
            raise SpecError("bad limits")


def _expand(text: str, tokens: dict[str, str]) -> str:
    """Expand a LEADING ``{token}`` only, so a script that happens to contain braces is never rewritten."""
    for key, value in tokens.items():
        marker = "{" + key + "}"
        if text.startswith(marker):
            return value + text[len(marker):]
    return text


def run_job(spec: dict, in_bundle: bytes | None, sandbox_root: str, executor, *, sep: str, pathsep: str = os.pathsep,
            tokens: dict[str, str],
            passthrough_env: dict[str, str], bundle_limits: bundle.Limits = bundle.Limits(),
            mirror=None, after_steps=None) -> tuple[dict, bytes | None]:
    """Run one job. Returns ``(result_dict, out_bundle_or_None)``; the result dict is the guest -> host JSON body.
    ``after_steps()`` (e.g. kill every process the job's user still owns) runs after the last step and BEFORE the work tree is
    read back, so nothing the job left running can change the files while they are packed. It raises ``NotQuiet`` when it cannot
    make the job quiet; nothing is packed then."""
    _check_spec(spec)
    root = sandbox_root
    work, home, tmp, scripts = (os.path.join(root, d) for d in ("work", "home", "tmp", "scripts"))
    if os.path.isdir(root):
        try:
            bundle.clear_dir(root)
        except (OSError, RecursionError):  # a previous job left something the runner cannot remove: this VM is not clean, the sample is not trusted
            raise NotQuiet("the previous job's files could not be removed") from None
    os.makedirs(root, exist_ok=True)
    if in_bundle is not None:
        bundle.write_entries(bundle.parse_bundle(in_bundle, bundle_limits), root)
    for d in (work, home, tmp, scripts):
        os.makedirs(d, exist_ok=True)
    for extra in spec.get("extra_files", []):
        rel = extra.get("path")
        if not bundle.valid_relpath(rel, bundle_limits):
            raise SpecError("bad extra file")
        target = os.path.join(root, *rel.split("/"))
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "wb") as handle:
            handle.write(base64.b64decode(extra["b64"], validate=True))
    adopt = getattr(executor, "adopt_inputs", None)
    if adopt is not None:  # NTFS charges quota to the file OWNER: what the job may write must be owned by the job's user
        adopt()

    path_dirs = [_expand(p, tokens) for p in spec.get("path", [])]
    hide = {h.lower() for h in spec.get("hide", [])}
    if hide and mirror is not None:
        path_dirs = [mirror(d, hide, i) for i, d in enumerate(path_dirs)]
    env = dict(passthrough_env)
    env.update({_expand(k, tokens): _expand(v, tokens) for k, v in spec.get("env", {}).items()})
    env["PATH"] = pathsep.join(path_dirs)

    limits = spec["limits"]
    scrub = [s for s in spec.get("scrub", []) if isinstance(s, str) and s]
    replacement = spec.get("scrub_with", "")
    normalize = bool(spec.get("normalize_crlf"))
    outcomes: list[dict] = []
    previous_ok = True
    for step in spec["steps"]:
        if step.get("requires_ok") and not previous_ok:
            outcomes.append({"label": step["label"], "skipped": True, "exit": None, "timed_out": False,
                             "truncated": False, "stdout_b64": "", "stderr_b64": "", "seconds": 0.0,
                             "launch_error": None})
            continue
        started = time.monotonic()
        argv = [_expand(step["argv"][0], tokens)] + list(step["argv"][1:])
        step_env = dict(env)
        step_env.update({k: _expand(v, tokens) for k, v in step.get("env", {}).items()})
        cwd = os.path.join(root, *step.get("cwd", "work").split("/"))
        outcome = executor.run(argv, cwd, step_env, float(step["timeout_s"]), limits["max_stdout_bytes"],
                               limits["max_stderr_bytes"], bool(spec.get("tail")))
        outcome.seconds = outcome.seconds or (time.monotonic() - started)
        out, err = outcome.stdout, outcome.stderr
        if scrub:
            for needle in scrub:
                raw = needle.encode("utf-8")
                out, err = out.replace(raw, replacement.encode("utf-8")), err.replace(raw, replacement.encode("utf-8"))
        if normalize:
            out, err = out.replace(b"\r\n", b"\n"), err.replace(b"\r\n", b"\n")
        previous_ok = outcome.exit == 0 and not outcome.timed_out and outcome.launch_error is None
        outcomes.append({
            "label": step["label"], "skipped": False, "exit": outcome.exit, "timed_out": bool(outcome.timed_out),
            "truncated": bool(outcome.truncated), "stdout_b64": base64.b64encode(out).decode("ascii"),
            "stderr_b64": base64.b64encode(err).decode("ascii"), "seconds": round(float(outcome.seconds), 3),
            "launch_error": outcome.launch_error[:200] if outcome.launch_error else None,
        })
    if after_steps is not None:
        after_steps()
    out_bundle, dropped, overflow = None, 0, False
    if spec.get("return_tree"):
        try:
            out_bundle, dropped = bundle.pack_roots(root, ("work", "home", "tmp"), bundle_limits, on_link="skip")
        except (bundle.BundleError, OSError):
            overflow = True
    result = {
        "proto": PROTO, "job": spec["job"], "status": "ok", "error": "",
        "steps": outcomes, "dirty": False, "dirty_reasons": [],
        "bundle": {"present": out_bundle is not None, "overflow": overflow, "dropped": min(dropped, 1 << 20),
                   "size": len(out_bundle) if out_bundle else 0,
                   "sha256": hashlib.sha256(out_bundle).hexdigest() if out_bundle else ""},
    }
    return result, out_bundle


def error_result(job: str, message: str) -> dict:
    return {"proto": PROTO, "job": job, "status": "error", "error": message[:200], "steps": [], "dirty": True,
            "dirty_reasons": ["guest-error"], "bundle": {"present": False, "overflow": False, "dropped": 0, "size": 0,
                                                         "sha256": ""}}
