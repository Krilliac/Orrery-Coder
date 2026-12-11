"""Unattended cloud->local hand-back after the HF Cloud Relay chain ends (fail-closed).

Steps, each of which stops the wrapper on any doubt (nothing later runs after a failed step):

  1. wait   until ``cloud_relay/chain_log.jsonl`` shows the chain finished cleanly: after the last executed
            ``launching_burst`` there is a ``job_terminal`` COMPLETED and a ``burst_verified`` (step progress) for that
            burst, then ``chain_complete`` or ``budget_complete``, no ``abort`` / ``launch_failed`` /
            ``resume_abort``; no chain supervisor process (``chain_relay_bursts.py``, ``resume_chain_after_burst.py``,
            ``launch_cloud_burst.py``) is alive; and HF ``inspect_job`` reports that burst's job COMPLETED.
  2. fetch  the checkpoint repo's current commit sha, then from that one immutable revision its ``latest.json`` (repo
            and namespace from ``cloud_relay/active_relay.json``); check its step equals the verified step, then download ``state/step_NNNNNN/training_state.pt`` and check its
            size and SHA-256 against the pointer. ``huggingface_hub`` uses the stored login; the token is never read
            or printed here.
  3. convert with ``python -m orrery.handback_cloud_to_local`` into a NEW directory (``runs/<new run id>`` in a real
            run), checking the state's ``run_id`` and ``tokens_seen == step x tokens_per_step`` first.
  4. check  ``python -m orrery.handback_cloud_to_local check-resume`` with the coordinator's own Python and repository
            (``$Py`` / ``$Repo`` / ``$Data`` / ``$Tok`` read from ``launch_coordinator.ps1``): tokenizer and manifest
            SHA-256, strict model load, optimizer load, DiLoCo coordinator load, finite weights, expected position.
            Then the trainer itself with the coordinator's exact launch arguments (the ``$childArgs`` of
            ``launch_coordinator.ps1``, its ``$env:`` settings) plus ``--resume-state <new state> --resume-check-only``:
            the cloud-ahead guard and the run_config comparison (``_check_resume``) run before latest.json moves.
            The hand-back parent state is hard-linked into the new run directory as ``milestone-handback-parent...``
            so ``--prune-parent-states`` cannot delete the last pre-cloud local state.
  5. point  (not with ``--dry-run``) after checking that no trainer or supervisor runs for the run directory, that
            ``latest.json`` did not change while the wrapper ran, that the cloud-ahead guard passes and that disk space
            is left: back up ``latest.json`` and point it at the new state.
  6. launch (not with ``--dry-run``) ``launch_coordinator.ps1`` (detached, output appended to
            ``coordinator_live.log``), wait until ``metrics.jsonl`` shows it resumed past the hand-back step, then
            the Node1 worker. Default (``--node1-launch print``): print the exact command and exit 8. Opt-in
            ``--node1-launch cim``: a read-only SSH probe, then ``Invoke-CimMethod Win32_Process Create`` on Node1 so
            the worker is created by WMI outside the SSH session's job object (it survives the session; nothing
            persistent is installed), output appended to a log in Node1's ``$Out``; confirmed by a ``diloco_sync``
            with ``remote_participated`` in ``metrics.jsonl`` within ``--node1-confirm-minutes``, else exit 8.

Every step is logged as one JSON line to ``<run_dir>/handback_after_relay.jsonl`` (``--events-log``).

Exit codes: 0 done (or dry run passed), 2 refused / chain not clean, 3 wait timed out, 4 download or pointer check
failed, 5 conversion failed, 6 resume check failed, 7 coordinator launch failed or unconfirmed, 8 coordinator launched
but the Node1 worker must be started by hand (command printed), 9 the cloud inner optimizer could not be carried.

Threading: single-threaded; it starts detached processes (coordinator, SSH) and never stops or signals any process.
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

EXIT_OK, EXIT_REFUSED, EXIT_TIMEOUT, EXIT_FETCH, EXIT_CONVERT, EXIT_CHECK, EXIT_LAUNCH, EXIT_NODE1_MANUAL = 0, 2, 3, 4, 5, 6, 7, 8
EXIT_OPTIMIZER_NOT_CARRIED = 9
NODE1_MARKER = "orrery-handback-node1-worker"  # plain text in the created command line, found by the probe
CHAIN_PROCESS_MARKERS = ("chain_relay_bursts.py", "resume_chain_after_burst.py", "launch_cloud_burst.py")
TRAINER_PROCESS_MARKERS = ("orrery.train_lm", "orrery.supervise_train", "launch_coordinator")
CHAIN_FAILURE_EVENTS = ("abort", "launch_failed", "resume_abort")
CHAIN_DONE_EVENTS = ("chain_complete", "budget_complete")
TERMINAL_JOB_STAGES = ("COMPLETED", "ERROR", "CANCELED", "CANCELLED", "FAILED", "TIMEOUT", "DELETED")
DEFAULT_EVENTS_LOG = "handback_after_relay.jsonl"


class Refused(Exception):
    """A step failed closed; ``code`` is the wrapper's exit code."""

    def __init__(self, code: int, reason: str, **fields: Any) -> None:
        super().__init__(reason)
        self.code = code
        self.reason = reason
        self.fields = fields


class EventLog:
    """Appends one JSON object per line (``time_utc`` + fields) and echoes it. Owned by the single wrapper thread."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def __call__(self, event: str, **fields: Any) -> None:
        rec = {"time_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "event": event, **fields}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")
        print(f"[handback] {json.dumps(rec, default=str)}", flush=True)


# ------------------------------------------------------------------------------------------------------------------
# Seams (tests replace these): processes, Hugging Face, subprocesses, SSH, clock
# ------------------------------------------------------------------------------------------------------------------


# The CIM query takes ~15 s on a loaded desktop and once took over 60 s (2026-12-10: one slow query stopped the whole
# unattended wait). A slow or failed query is retried; only repeated failures refuse.
PROCESS_QUERY_TIMEOUT_SECONDS = 180
PROCESS_QUERY_ATTEMPTS = 3
PROCESS_QUERY_RETRY_SECONDS = 20.0


def describe_error(exc: BaseException) -> str:
    """Type first, so a long message cut to 200 characters still says what failed (a timeout, a parse error, ...)."""
    return f"{type(exc).__name__}: {exc}"[:300]


def list_processes_retrying(log: "EventLog | None" = None) -> list[dict[str, Any]]:
    """``list_processes`` with ``PROCESS_QUERY_ATTEMPTS`` tries; raises the last error when every try fails."""
    last: BaseException | None = None
    for attempt in range(1, PROCESS_QUERY_ATTEMPTS + 1):
        try:
            return list_processes()
        except Exception as exc:
            last = exc
            if log is not None:
                log("process_query_retry", attempt=attempt, of=PROCESS_QUERY_ATTEMPTS, error=describe_error(exc))
            if attempt < PROCESS_QUERY_ATTEMPTS:
                sleep(PROCESS_QUERY_RETRY_SECONDS)
    assert last is not None
    raise last


def list_processes() -> list[dict[str, Any]]:
    """``[{"pid", "command_line"}]`` of every process (read-only CIM query). Raises on failure: callers fail closed."""
    ps = (
        "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine } | "
        "Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress"
    )
    # UTF-8 out of PowerShell, and a non-strict parse: a command line may hold raw control characters
    # (seen live: one process's command line made the strict parser stop the whole hand-back).
    ps = "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; " + ps
    r = subprocess.run(["powershell.exe", "-NoProfile", "-Command", ps], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=PROCESS_QUERY_TIMEOUT_SECONDS)
    if r.returncode != 0:
        raise RuntimeError(f"process query failed (rc={r.returncode}): {(r.stderr or '')[-200:]}")
    parsed = json.loads(r.stdout or "[]", strict=False)
    if isinstance(parsed, dict):
        parsed = [parsed]
    return [{"pid": int(p.get("ProcessId") or 0), "command_line": str(p.get("CommandLine") or "")} for p in parsed]


def hf_api() -> Any:
    from huggingface_hub import HfApi

    return HfApi()


def hf_download(repo_id: str, filename: str, local_dir: Path, *, revision: str, force: bool = False) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=repo_id, repo_type="model", filename=filename, local_dir=str(local_dir),
                                revision=revision, force_download=force))


def run_logged(cmd: list[str], *, env: dict[str, str], log_path: Path, timeout: float) -> int:
    """Run ``cmd`` to completion with stdout+stderr appended to ``log_path``; return its exit code."""
    with log_path.open("a", encoding="utf-8", errors="replace") as fh:
        fh.write(f"\n=== {dt.datetime.now(dt.timezone.utc).isoformat()} {cmd[:4]} ...\n")
        fh.flush()
        return subprocess.run(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT, timeout=timeout, check=False).returncode


CREATE_NEW_PROCESS_GROUP = 0x00000200
CREATE_NO_WINDOW = 0x08000000
# Never DETACHED_PROCESS (0x8) here: a console host such as powershell.exe started with no console at all exits
# immediately with rc 0 without running its script. CREATE_NO_WINDOW gives it a hidden console instead.
DETACHED_CREATIONFLAGS = CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW


def launch_detached(cmd: list[str], *, cwd: Path, log_path: Path) -> Any:
    """Start ``cmd`` detached (Windows: own process group, no console), output appended to ``log_path``."""
    flags = DETACHED_CREATIONFLAGS if sys.platform == "win32" else 0
    with log_path.open("a", encoding="utf-8", errors="replace") as fh:
        return subprocess.Popen(cmd, cwd=str(cwd), creationflags=flags, stdout=fh, stderr=subprocess.STDOUT)


def ssh_base(host: str, *extra_opts: str) -> list[str]:
    """``ssh <options> <host>``: key auth only, known host only. Extra ``-o`` options go before the host."""
    return ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=10", *extra_opts, host]


def ssh_run(host: str, ps_script: str, *, timeout: float = 60.0) -> tuple[int, str]:
    enc = base64.b64encode(ps_script.encode("utf-16-le")).decode("ascii")
    r = subprocess.run([*ssh_base(host), f"powershell -NoProfile -EncodedCommand {enc}"], capture_output=True,
                       text=True, timeout=timeout)
    return r.returncode, r.stdout or ""


def ssh_stdin(host: str, ps_script: str, *, timeout: float = 120.0) -> tuple[int, str]:
    """Run a one-line PowerShell script on ``host`` read from stdin (no command-line length limit)."""
    r = subprocess.run([*ssh_base(host), "powershell -NoProfile -NonInteractive -Command -"], input=ps_script + "\n",
                       capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout or ""


def run_trainer_check(cmd: list[str], *, env: dict[str, str], log_path: Path, timeout: float) -> int:
    """The trainer's ``--resume-check-only`` run (a seam of its own: tests run it in-process)."""
    return run_logged(cmd, env=env, log_path=log_path, timeout=timeout)


def sleep(seconds: float) -> None:
    time.sleep(seconds)


# ------------------------------------------------------------------------------------------------------------------
# Pure helpers
# ------------------------------------------------------------------------------------------------------------------


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def chain_status(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Classify the chain log: ``{"state": "running" | "done" | "failed", ...}``.

    ``done`` needs, after the last executed ``launching_burst``: a ``job_terminal`` COMPLETED and a ``burst_verified``
    with ``new_step > prev_step`` for that burst, then a ``chain_complete`` / ``budget_complete``. Any failure event
    after that launch, a non-COMPLETED terminal stage or no step progress is ``failed``.
    """
    launches = [i for i, r in enumerate(rows) if r.get("event") == "launching_burst" and r.get("execute")]
    if not launches:
        return {"state": "failed", "reason": "no executed launching_burst in chain_log.jsonl"}
    start = launches[-1]
    burst = rows[start].get("burst")
    tail = rows[start + 1:]
    for r in tail:
        if r.get("event") in CHAIN_FAILURE_EVENTS:
            return {"state": "failed", "reason": f"chain logged {r.get('event')}: {r.get('reason') or r.get('tail') or ''}"[:300],
                    "burst": burst}
    submitted = [r for r in tail if r.get("event") == "job_submitted" and r.get("burst") == burst]
    terminal = [r for r in tail if r.get("event") == "job_terminal" and r.get("burst") == burst]
    verified = [r for r in tail if r.get("event") == "burst_verified" and r.get("burst") == burst]
    done = [r for r in tail if r.get("event") in CHAIN_DONE_EVENTS]
    if terminal and str(terminal[-1].get("stage", "")).upper() != "COMPLETED":
        return {"state": "failed", "reason": f"burst {burst} job ended {terminal[-1].get('stage')}", "burst": burst}
    if verified:
        v = verified[-1]
        if int(v.get("new_step") or 0) <= int(v.get("prev_step") or 0):
            return {"state": "failed", "reason": f"burst {burst} made no step progress", "burst": burst}
    if not (submitted and terminal and verified and done):
        return {"state": "running", "burst": burst, "have": {"job_submitted": bool(submitted), "job_terminal": bool(terminal),
                                                             "burst_verified": bool(verified), "done": bool(done)}}
    job_id = str(verified[-1].get("job_id") or submitted[-1].get("job_id") or "")
    if not job_id or (submitted[-1].get("job_id") and submitted[-1].get("job_id") != job_id):
        return {"state": "failed", "reason": f"burst {burst}: job ids disagree between job_submitted and burst_verified"}
    return {"state": "done", "burst": burst, "job_id": job_id, "new_step": int(verified[-1]["new_step"]),
            "prev_step": int(verified[-1].get("prev_step") or 0), "done_event": done[-1].get("event")}


_PS1_ASSIGN = re.compile(r"^\s*\$(\w+)\s*=\s*'([^']*)'\s*$", re.MULTILINE)


def ps1_vars(path: Path) -> dict[str, str]:
    """Single-quoted ``$Name = '...'`` assignments of a launch script (no expansion, no execution)."""
    return {m.group(1): m.group(2) for m in _PS1_ASSIGN.finditer(path.read_text(encoding="utf-8-sig"))}


_PS1_ENV = re.compile(r"^\s*\$env:(\w+)\s*=\s*'([^']*)'\s*$", re.MULTILINE)
_PS1_ITEM = re.compile(r"'([^']*)'|\$(\w+)")


def ps1_env(path: Path) -> dict[str, str]:
    """Single-quoted ``$env:NAME = '...'`` assignments of a launch script."""
    return {m.group(1): m.group(2) for m in _PS1_ENV.finditer(path.read_text(encoding="utf-8-sig"))}


def _strip_ps1_comment(line: str) -> str:
    """``line`` without a ``#`` comment that starts outside single quotes."""
    quoted = False
    for i, ch in enumerate(line):
        if ch == "'":
            quoted = not quoted
        elif ch == "#" and not quoted:
            return line[:i]
    return line


def _split_ps1_items(text: str) -> list[str]:
    """Split an ``@( ... )`` body on commas and newlines outside single quotes (``''`` is an escaped quote)."""
    items, cur, quoted = [], [], False
    for ch in text:
        if ch == "'":
            quoted = not quoted
            cur.append(ch)
        elif ch in ",\n" and not quoted:
            items.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if quoted:
        raise ValueError("unterminated single-quoted string in $childArgs")
    items.append("".join(cur).strip())
    return [i for i in items if i]


_PS1_SQ_ITEM = re.compile(r"^'((?:[^']|'')*)'$")
_PS1_VAR_ITEM = re.compile(r"^\$([A-Za-z_]\w*)$")


def ps1_child_args(path: Path) -> list[str]:
    """The ``train_lm`` arguments of ``launch_coordinator.ps1``: the ``$childArgs = @( ... )`` items after
    ``'orrery.train_lm'``, ``$Var`` references resolved from the script's single-quoted assignments.

    Fails loudly (``ValueError``) on anything it cannot resolve exactly: a missing block, a second assignment or a
    ``$childArgs +=``, and any item that is not a single-quoted string or a ``$Name`` the script assigns with a
    single-quoted string (double-quoted strings, bare words, ``$env:`` references, expressions)."""
    text = path.read_text(encoding="utf-8-sig")
    assigns = re.findall(r"^\s*\$childArgs\s*(\+?=)", text, re.MULTILINE | re.IGNORECASE)
    if assigns != ["="]:
        raise ValueError(f"{path}: expected exactly one '$childArgs = @(' assignment, found {assigns}")
    if re.search(r"\$childArgs\s*\+=", text, re.IGNORECASE):
        raise ValueError(f"{path}: $childArgs is appended to later ($childArgs +=)")
    m = re.search(r"^\s*\$childArgs\s*=\s*@\((.*?)^\s*\)\s*$", text, re.MULTILINE | re.DOTALL)
    if m is None:
        raise ValueError(f"{path}: no $childArgs = @( ... ) block")
    body = "\n".join(_strip_ps1_comment(line) for line in m.group(1).splitlines())
    vars_ = ps1_vars(path)
    items: list[str] = []
    for tok in _split_ps1_items(body):
        sq = _PS1_SQ_ITEM.match(tok)
        var = _PS1_VAR_ITEM.match(tok)
        if sq:
            items.append(sq.group(1).replace("''", "'"))
        elif var and var.group(1) in vars_:
            items.append(vars_[var.group(1)])
        else:
            raise ValueError(f"{path}: cannot resolve $childArgs item {tok!r} (only single-quoted strings and "
                             "$Vars assigned a single-quoted string are accepted)")
    if "orrery.train_lm" not in items:
        raise ValueError(f"{path}: $childArgs does not run orrery.train_lm")
    return items[items.index("orrery.train_lm") + 1:]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(16 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def matching_processes(procs: list[dict[str, Any]], markers: tuple[str, ...], *, also: str | None = None) -> list[dict[str, Any]]:
    me = os.getpid()
    out = []
    for p in procs:
        cl = p.get("command_line") or ""
        if p.get("pid") == me or "handback_after_relay" in cl:
            continue
        low = cl.lower().replace("\\", "/")
        if any(m.lower() in low for m in markers) and (also is None or also.lower().replace("\\", "/") in low):
            out.append(p)
    return out


def strip_ps1(text: str) -> str:
    """The script without the BOM, blank lines and whole-line comments (keeps the encoded command short)."""
    lines = [ln.rstrip() for ln in text.lstrip("﻿").splitlines()]
    return "\n".join(ln for ln in lines if ln.strip() and not ln.lstrip().startswith("#")) + "\n"


# ------------------------------------------------------------------------------------------------------------------
# Steps
# ------------------------------------------------------------------------------------------------------------------


def wait_for_chain(args: argparse.Namespace, relay: Path, log: EventLog) -> dict[str, Any]:
    deadline = time.monotonic() + float(args.max_wait_hours) * 3600.0
    last_state = None
    gone_since: float | None = None
    query_failures = 0
    while True:
        status = chain_status(read_jsonl(relay / "chain_log.jsonl"))
        try:
            chain_procs = matching_processes(list_processes_retrying(log), CHAIN_PROCESS_MARKERS)
            query_failures = 0
        except Exception as exc:
            # Cannot tell whether the chain still runs. While waiting, that only means "not yet": nothing is touched
            # until a later query succeeds. Refuse (fail closed) only after repeated failed polls.
            query_failures += 1
            if query_failures >= int(args.process_query_failures):
                raise Refused(EXIT_REFUSED, "process_query_failed", error=describe_error(exc),
                              failed_polls=query_failures) from exc
            if time.monotonic() > deadline:
                raise Refused(EXIT_TIMEOUT, "wait_timeout", max_wait_hours=args.max_wait_hours, chain=status)
            sleep(float(args.poll_seconds))
            continue
        key = (status["state"], status.get("burst"), bool(chain_procs))
        if key != last_state:
            log("chain_status", **status, chain_processes=[p["pid"] for p in chain_procs])
            last_state = key
        if status["state"] == "failed":
            raise Refused(EXIT_REFUSED, "chain_not_clean", chain=status)
        if status["state"] == "done" and not chain_procs:
            return status
        if status["state"] == "running" and not chain_procs:
            gone_since = gone_since if gone_since is not None else time.monotonic()
            if time.monotonic() - gone_since > float(args.chain_gone_grace_minutes) * 60.0:
                raise Refused(EXIT_REFUSED, "chain_process_gone_without_terminal_event", chain=status)
        else:
            gone_since = None
        if time.monotonic() > deadline:
            raise Refused(EXIT_TIMEOUT, "wait_timeout", max_wait_hours=args.max_wait_hours, chain=status)
        sleep(float(args.poll_seconds))


def confirm_job(status: dict[str, Any], namespace: str, log: EventLog) -> None:
    try:
        info = hf_api().inspect_job(job_id=status["job_id"], namespace=namespace)
    except Exception as exc:
        raise Refused(EXIT_REFUSED, "inspect_job_failed", job_id=status["job_id"], error=str(exc)[:200]) from exc
    stage = str(getattr(getattr(info, "status", None), "stage", None) or "UNKNOWN").upper()
    log("job_confirmed", job_id=status["job_id"], stage=stage)
    if stage != "COMPLETED":
        raise Refused(EXIT_REFUSED, "job_not_completed", job_id=status["job_id"], stage=stage)


def fetch_state(args: argparse.Namespace, status: dict[str, Any], repo: str, download_dir: Path, log: EventLog) -> tuple[Path, dict[str, Any]]:
    # One immutable revision for the pointer and the state it names (a later upload cannot mix the two).
    try:
        revision = str(hf_api().model_info(repo).sha or "")
    except Exception as exc:
        raise Refused(EXIT_FETCH, "revision_lookup_failed", error=str(exc)[:200]) from exc
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise Refused(EXIT_FETCH, "revision_not_a_commit_sha", revision=revision[:80])
    try:
        pointer_path = hf_download(repo, "latest.json", download_dir / "_pointer", revision=revision, force=True)
        pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise Refused(EXIT_FETCH, "pointer_download_failed", error=str(exc)[:200]) from exc
    pointer["_revision"] = revision
    step = int(pointer.get("step") or -1)
    rel = str(pointer.get("path") or "")
    log("pointer", step=step, path=rel, run_id=pointer.get("run_id"), sha256=pointer.get("sha256"),
        size_bytes=pointer.get("size_bytes"), revision=revision)
    if step != status["new_step"]:
        raise Refused(EXIT_FETCH, "pointer_step_mismatch", pointer_step=step, verified_step=status["new_step"])
    if not re.fullmatch(r"state/step_\d{6,}/training_state\.pt", rel):
        raise Refused(EXIT_FETCH, "pointer_path_unexpected", path=rel)
    sha, size = str(pointer.get("sha256") or ""), int(pointer.get("size_bytes") or 0)
    if not re.fullmatch(r"[0-9a-f]{64}", sha) or size <= 0:
        raise Refused(EXIT_FETCH, "pointer_without_sha256_or_size")
    free = shutil.disk_usage(download_dir if download_dir.exists() else download_dir.parent).free
    need = size + int(args.min_free_gb * 1024**3)
    if free < need:
        raise Refused(EXIT_FETCH, "not_enough_disk_for_download", free_bytes=free, need_bytes=need)
    log("download_start", path=rel, size_bytes=size)
    try:
        local = hf_download(repo, rel, download_dir, revision=revision)
    except Exception as exc:
        raise Refused(EXIT_FETCH, "state_download_failed", error=str(exc)[:200]) from exc
    got_size = local.stat().st_size
    if got_size != size:
        raise Refused(EXIT_FETCH, "state_size_mismatch", expected=size, got=got_size)
    got_sha = sha256_file(local)
    if got_sha != sha:
        raise Refused(EXIT_FETCH, "state_sha256_mismatch", expected=sha, got=got_sha)
    log("download_verified", file=str(local), sha256=got_sha, size_bytes=got_size)
    return local, pointer


def check_cloud_header(local: Path, pointer: dict[str, Any], tokens_per_step: int, log: EventLog) -> dict[str, Any]:
    from orrery import handback_cloud_to_local as hb

    try:
        header = hb.read_state_header(local)
    except Exception as exc:
        raise Refused(EXIT_CONVERT, "cloud_state_unreadable", error=str(exc)[:200]) from exc
    c_step, c_tokens = int(header.get("step") or -1), int(header.get("tokens_seen") or -1)
    c_run = (header.get("extra") or {}).get("run_id")
    log("cloud_state", step=c_step, tokens_seen=c_tokens, run_id=c_run)
    if c_step != int(pointer["step"]):
        raise Refused(EXIT_CONVERT, "cloud_state_step_mismatch", state_step=c_step, pointer_step=pointer["step"])
    if pointer.get("run_id") and c_run != pointer.get("run_id"):
        raise Refused(EXIT_CONVERT, "cloud_state_run_id_mismatch", state_run_id=c_run, pointer_run_id=pointer.get("run_id"))
    if tokens_per_step > 0 and c_tokens != c_step * tokens_per_step:
        raise Refused(EXIT_CONVERT, "cloud_tokens_not_step_x_tokens_per_step", tokens_seen=c_tokens, step=c_step,
                      tokens_per_step=tokens_per_step)
    return {"step": c_step, "tokens_seen": c_tokens, "run_id": c_run}


def subprocess_env(pythonpath: Path) -> dict[str, str]:
    env = dict(os.environ)
    env.update({"PYTHONPATH": str(pythonpath), "CUDA_VISIBLE_DEVICES": "-1", "HIP_VISIBLE_DEVICES": "-1",
                "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"})
    return env


def refuse_if_trainer_running(run_dir: Path) -> None:
    """Refuse while a trainer, supervisor or coordinator launcher for ``run_dir`` runs (or the supervisor lock's pid
    is alive). Fails closed when the process list cannot be read."""
    try:
        procs = list_processes_retrying()
    except Exception as exc:
        raise Refused(EXIT_REFUSED, "process_query_failed", error=describe_error(exc)) from exc
    busy = matching_processes(procs, TRAINER_PROCESS_MARKERS, also=str(run_dir))
    lock = run_dir / "supervisor.lock"
    if lock.is_file():
        try:
            lock_pid = int(lock.read_text(encoding="utf-8").strip() or 0)
        except (OSError, ValueError):
            lock_pid = 0
        busy += [p for p in procs if lock_pid and p["pid"] == lock_pid and p not in busy]
    if busy:
        raise Refused(EXIT_REFUSED, "trainer_or_supervisor_running", pids=[p["pid"] for p in busy])


def preflight_launch(run_dir: Path, latest_sha_at_start: str | None, new_global: int, args: argparse.Namespace, log: EventLog) -> None:
    from orrery import handback_cloud_to_local as hb

    refuse_if_trainer_running(run_dir)
    latest = run_dir / "latest.json"
    now_sha = sha256_file(latest) if latest.is_file() else None
    if now_sha != latest_sha_at_start:
        raise Refused(EXIT_REFUSED, "latest_json_changed_while_waiting", at_start=latest_sha_at_start, now=now_sha)
    try:
        refusal = hb.cloud_ahead_refusal(run_dir, new_global, resume_label="the hand-back state")
    except ValueError as exc:
        raise Refused(EXIT_REFUSED, "cloud_relay_records_unreadable", error=str(exc)[:200]) from exc
    if refusal:
        raise Refused(EXIT_REFUSED, "cloud_ahead_of_handback", message=refusal[:400])
    free = shutil.disk_usage(run_dir).free
    if free < int(args.min_free_gb * 1024**3):
        raise Refused(EXIT_REFUSED, "not_enough_disk_for_training", free_bytes=free)
    log("preflight_ok", latest_sha256=now_sha, free_bytes=free)


def confirm_coordinator(proc: Any, metrics: Path, offset: int, new_step: int, new_global: int, args: argparse.Namespace, log: EventLog) -> dict[str, Any]:
    deadline = time.monotonic() + float(args.confirm_minutes) * 60.0
    while True:
        rows: list[dict[str, Any]] = []
        if metrics.is_file():
            with metrics.open("rb") as fh:
                fh.seek(offset)
                for line in fh.read().decode("utf-8", "replace").splitlines():
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(row, dict):
                        rows.append(row)
        for row in rows:
            if row.get("event") == "train" and int(row.get("step") or 0) > new_step:
                return {"step": row.get("step"), "lr_mult": row.get("lr_mult"), "loss": row.get("loss")}
            if row.get("event") == "resume_schedule" and int(row.get("position") or -1) != new_global:
                raise Refused(EXIT_LAUNCH, "coordinator_resumed_at_wrong_position", position=row.get("position"), expected=new_global)
        rc = proc.poll()
        if rc is not None:
            raise Refused(EXIT_LAUNCH, "coordinator_launcher_exited", rc=rc)
        if time.monotonic() > deadline:
            raise Refused(EXIT_LAUNCH, "coordinator_unconfirmed", confirm_minutes=args.confirm_minutes)
        sleep(min(30.0, float(args.poll_seconds)))


def node1_commands(run_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    """The Node1 worker launch: the command to run by hand, and (for ``--node1-launch cim``) the CIM create line."""
    script = run_dir / "launch_node1_worker.ps1"
    if not script.is_file():
        return {"error": f"{script} not found"}
    vars_ = ps1_vars(script)
    out: dict[str, Any] = {"script": str(script), "vars": vars_}
    if args.node1_remote_script:
        out["on_node1"] = f'powershell.exe -NoProfile -File "{args.node1_remote_script}"'
        body = f"& '{args.node1_remote_script.replace(chr(39), chr(39) * 2)}'"
    else:
        out["on_node1"] = f"powershell.exe -NoProfile -File <the copy of {script.name} on Node1>  (reference copy: {script})"
        body = "& {\n" + strip_ps1(script.read_text(encoding="utf-8-sig")) + "}"
    remote_out = vars_.get("Out")
    if remote_out:
        stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        log_path = remote_out.rstrip("/\\") + f"/worker_handback_{stamp}.log"
        out["remote_log"] = log_path
        inner = body + f" *>> '{log_path.replace(chr(39), chr(39) * 2)}'"
        enc = base64.b64encode(inner.encode("utf-16-le")).decode("ascii")
        # cmd.exe stays the worker loop's parent while it runs, so its command line carries the marker for the probe.
        out["create_command_line"] = (f"cmd.exe /d /c title {NODE1_MARKER} & "
                                      f"powershell.exe -NoProfile -NonInteractive -EncodedCommand {enc}")
    if args.node1_ssh_host:
        out["from_this_pc"] = f"ssh {args.node1_ssh_host}  then:  {out['on_node1']}"
    return out


def node1_probe(cmds: dict[str, Any], args: argparse.Namespace, log: EventLog) -> str | None:
    """None when the worker can be created over SSH + CIM, else the reason it cannot (read-only probe)."""
    if args.node1_launch != "cim":
        return "--node1-launch print (the default): start the worker by hand"
    if not args.node1_ssh_host:
        return "--node1-launch cim needs --node1-ssh-host (or ORRERY_NODE1_SSH_HOST)"
    if "error" in cmds:
        return cmds["error"]
    if not cmds.get("create_command_line"):
        return "launch_node1_worker.ps1 assigns no $Out (where the worker log would go)"
    if len(cmds["create_command_line"]) > 8000:
        return f"worker command line is {len(cmds['create_command_line'])} characters (cmd.exe limit 8,191); pass --node1-remote-script"
    v = cmds["vars"]
    paths = [p for p in (v.get("Py"), v.get("Code"), v.get("Out"), args.node1_remote_script) if p]
    if not (v.get("Py") and v.get("Code")):
        return "launch_node1_worker.ps1 names no $Py / $Code"
    quoted = ",".join("'" + p.replace("'", "''") + "'" for p in paths)
    probe = (
        f"$paths = @({quoted}); $missing = @($paths | Where-Object {{ -not (Test-Path -LiteralPath $_) }}); "
        "$w = @(Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match "
        f"'orrery\\.train_lm|launch_node1_worker|launch_worker\\.ps1|{NODE1_MARKER}' }}); "
        "@{ missing = $missing; trainers = $w.Count } | ConvertTo-Json -Compress"
    )
    try:
        rc, out = ssh_run(args.node1_ssh_host, probe, timeout=60.0)
        res = json.loads(out.strip().splitlines()[-1]) if out.strip() else {}
    except Exception as exc:
        return f"SSH probe failed: {str(exc)[:160]}"
    log("node1_probe", rc=rc, result=res)
    if rc != 0:
        return f"SSH probe exited {rc}"
    if res.get("missing"):
        return f"missing on Node1: {res.get('missing')}"
    if int(res.get("trainers") or 0) > 0:
        return f"{res.get('trainers')} orrery.train_lm process(es) already running on Node1"
    return None


def node1_create(cmds: dict[str, Any], args: argparse.Namespace, log: EventLog) -> tuple[str | None, int | None]:
    """Create the worker on Node1 through WMI (outside the SSH session): ``(None, pid)`` on success, else
    ``(reason, pid or None)``."""
    cl = cmds["create_command_line"].replace("'", "''")
    cwd = cmds["vars"]["Code"].replace("'", "''")
    script = (
        f"$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{{CommandLine='{cl}'; "
        f"CurrentDirectory='{cwd}'}}; @{{ rv = [int]$r.ReturnValue; pid = [int]$r.ProcessId }} | ConvertTo-Json -Compress"
    )
    try:
        rc, out = ssh_stdin(args.node1_ssh_host, script, timeout=120.0)
        res = json.loads(out.strip().splitlines()[-1]) if out.strip() else {}
    except Exception as exc:
        return f"CIM create over SSH failed: {str(exc)[:160]}", None
    log("node1_create", rc=rc, result=res, remote_log=cmds.get("remote_log"))
    pid = int(res.get("pid") or 0) or None
    if rc != 0 or int(res.get("rv", -1)) != 0 or pid is None:
        return f"Win32_Process.Create did not start the worker (ssh rc={rc}, result={res})", pid
    return None, pid


def confirm_worker(metrics: Path, offset: int, args: argparse.Namespace) -> dict[str, Any] | None:
    """The first ``diloco_sync`` with ``remote_participated`` appended after ``offset``, or None at the deadline."""
    deadline = time.monotonic() + float(args.node1_confirm_minutes) * 60.0
    while True:
        if metrics.is_file():
            with metrics.open("rb") as fh:
                fh.seek(offset)
                for line in fh.read().decode("utf-8", "replace").splitlines():
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(row, dict) and row.get("event") == "diloco_sync" and row.get("remote_participated"):
                        return {"step": row.get("step"), "remote_worker_id": row.get("remote_worker_id"),
                                "remote_tokens": row.get("remote_tokens")}
        if time.monotonic() > deadline:
            return None
        sleep(min(30.0, float(args.poll_seconds)))


def protect_parent_state(receipt: dict[str, Any], out_dir: Path, log: EventLog) -> Path:
    """Hard-link the local hand-back parent state into ``out_dir`` under a ``milestone-`` name (never pruned)."""
    parent = Path(receipt["sources"]["local_parent"]["path"])
    step = int(receipt["sources"]["local_parent"]["step"])
    link = out_dir / f"milestone-handback-parent-step{step:09d}.pt"
    try:
        if not link.exists():
            os.link(parent, link)
        same = os.path.samefile(parent, link)
        nlink = os.stat(link).st_nlink
    except OSError as exc:
        raise Refused(EXIT_REFUSED, "cannot_protect_parent_state", parent=str(parent), link=str(link),
                      error=str(exc)[:200]) from exc
    if not same:
        raise Refused(EXIT_REFUSED, "parent_link_is_another_file", link=str(link))
    log("parent_state_protected", parent=str(parent), link=str(link), links=nlink)
    return link


# ------------------------------------------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    p.add_argument("--run-dir", type=Path, default=os.environ.get("ORRERY_RUN_DIR"),
                   help="Local run directory (default: $ORRERY_RUN_DIR)")
    p.add_argument("--dry-run", action="store_true",
                   help="Wait, download, convert and check, but do not touch latest.json and launch nothing")
    p.add_argument("--checkpoint-repo", default=None, help="Cloud checkpoint repo (default: active_relay.json checkpoint_repo)")
    p.add_argument("--hf-namespace", default=None, help="HF Jobs namespace (default: active_relay.json hf_namespace)")
    p.add_argument("--download-dir", type=Path, default=None, help="Default: <run-dir>/cloud_relay/handback_download")
    p.add_argument("--dry-run-out-root", type=Path, default=None,
                   help="Where --dry-run writes the converted state (default: <run-dir>/handback_dryrun)")
    p.add_argument("--events-log", type=Path, default=None, help=f"Default: <run-dir>/{DEFAULT_EVENTS_LOG}")
    p.add_argument("--poll-seconds", type=float, default=60.0)
    p.add_argument("--process-query-failures", type=int, default=10,
                   help="refuse only after this many consecutive polls whose process query failed every retry")
    p.add_argument("--max-wait-hours", type=float, default=18.0, help="Stop condition for the wait (exit 3)")
    p.add_argument("--chain-gone-grace-minutes", type=float, default=15.0,
                   help="Refuse when no chain process runs and the log shows no terminal event for this long")
    p.add_argument("--confirm-minutes", type=float, default=45.0,
                   help="How long to wait for the coordinator's first resumed train step in metrics.jsonl")
    p.add_argument("--min-free-gb", type=float, default=20.0)
    p.add_argument("--convert-timeout-minutes", type=float, default=60.0)
    p.add_argument("--check-timeout-minutes", type=float, default=30.0)
    p.add_argument("--trainer-check-timeout-minutes", type=float, default=30.0)
    p.add_argument("--accept-lr-changes", action="store_true",
                   help="Continue when the trainer's resume check reports changed learning rates (default: refuse)")
    p.add_argument("--node1-launch", choices=("print", "cim"), default="print",
                   help="print (default): print the worker command and exit 8 after the coordinator is up. cim: create "
                        "the worker on Node1 over SSH with Invoke-CimMethod Win32_Process Create (survives the SSH "
                        "session) and confirm it joined a sync round")
    p.add_argument("--node1-ssh-host", default=os.environ.get("ORRERY_NODE1_SSH_HOST") or None,
                   help="SSH host alias of Node1 (default: $ORRERY_NODE1_SSH_HOST); used by --node1-launch cim")
    p.add_argument("--node1-remote-script", default=None,
                   help="Path of launch_node1_worker.ps1 on Node1 (default: the run directory's copy, sent inline)")
    p.add_argument("--node1-confirm-minutes", type=float, default=20.0,
                   help="--node1-launch cim: how long to wait for a sync round the worker took part in")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.run_dir is None:
        print("--run-dir (or ORRERY_RUN_DIR) is required", file=sys.stderr)
        return EXIT_REFUSED
    run_dir = Path(args.run_dir).resolve()
    relay = run_dir / "cloud_relay"
    log = EventLog(Path(args.events_log) if args.events_log else run_dir / DEFAULT_EVENTS_LOG)
    log("start", run_dir=str(run_dir), dry_run=bool(args.dry_run), pid=os.getpid())
    try:
        return _run(args, run_dir, relay, log)
    except Refused as exc:
        log("refused", code=exc.code, reason=exc.reason, **exc.fields)
        print(f"HANDBACK STOPPED ({exc.code}): {exc.reason} {json.dumps(exc.fields, default=str)[:600]}", file=sys.stderr, flush=True)
        return exc.code
    except Exception as exc:  # anything unexpected is a stop, never a fall-through
        log("refused", code=EXIT_REFUSED, reason="unexpected_error", error=f"{type(exc).__name__}: {str(exc)[:300]}")
        print(f"HANDBACK STOPPED: unexpected {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return EXIT_REFUSED


def _run(args: argparse.Namespace, run_dir: Path, relay: Path, log: EventLog) -> int:
    from orrery.checkpointing import new_run_id, resolve_resume_target

    from orrery import handback_cloud_to_local as hb

    for need in (relay / "handoff_receipt.json", relay / "active_relay.json", run_dir / "launch_coordinator.ps1"):
        if not need.is_file():
            raise Refused(EXIT_REFUSED, "missing_file", path=str(need))
    active = json.loads((relay / "active_relay.json").read_text(encoding="utf-8"))
    repo = args.checkpoint_repo or str(active.get("checkpoint_repo") or "")
    namespace = args.hf_namespace or str(active.get("hf_namespace") or "")
    tps = int(active.get("tokens_per_step") or 0)
    if not repo or not namespace:
        raise Refused(EXIT_REFUSED, "checkpoint_repo_or_namespace_unknown")
    coord = ps1_vars(run_dir / "launch_coordinator.ps1")
    missing = [k for k in ("Py", "Repo", "Data", "Tok", "OutDir") if not coord.get(k)]
    if missing:
        raise Refused(EXIT_REFUSED, "launch_coordinator_vars_unparsed", missing=missing)
    if Path(coord["OutDir"]).resolve() != run_dir:
        raise Refused(EXIT_REFUSED, "launch_coordinator_out_dir_is_another_run", out_dir=coord["OutDir"])
    coord_repo = Path(coord["Repo"])
    coord_has_handback = (coord_repo / "orrery" / "handback_cloud_to_local.py").is_file() and (
        "--ignore-cloud-ahead" in (coord_repo / "orrery" / "train_lm.py").read_text(encoding="utf-8", errors="replace")
        if (coord_repo / "orrery" / "train_lm.py").is_file() else False)
    latest = run_dir / "latest.json"
    latest_sha_at_start = sha256_file(latest) if latest.is_file() else None
    log("config", checkpoint_repo=repo, namespace=namespace, tokens_per_step=tps, coordinator_repo=str(coord_repo),
        coordinator_repo_has_handback=coord_has_handback, latest_sha256=latest_sha_at_start)
    if not coord_has_handback and not args.dry_run:
        raise Refused(EXIT_REFUSED, "coordinator_repo_lacks_handback",
                      hint=f"{coord_repo} (launch_coordinator.ps1 $Repo) does not have the hand-back branch merged")

    # 1. wait
    status = wait_for_chain(args, relay, log)
    confirm_job(status, namespace, log)

    # 2. fetch
    download_dir = Path(args.download_dir) if args.download_dir else relay / "handback_download"
    download_dir.mkdir(parents=True, exist_ok=True)
    local, pointer = fetch_state(args, status, repo, download_dir, log)
    cloud = check_cloud_header(local, pointer, tps, log)

    # 3. convert
    run_id = new_run_id()
    out_root = (Path(args.dry_run_out_root) if args.dry_run_out_root else run_dir / "handback_dryrun") if args.dry_run else run_dir / "runs"
    out_dir = out_root / run_id
    if out_dir.exists():
        raise Refused(EXIT_CONVERT, "out_dir_exists", out_dir=str(out_dir))
    py = coord["Py"]
    tool_log = run_dir / "handback_after_relay.tools.log"
    convert_cmd = [py, "-u", "-m", "orrery.handback_cloud_to_local", "--run-dir", str(run_dir), "--cloud-state", str(local),
                   "--out-dir", str(out_dir), "--run-id", run_id, "--cloud-hf-repo", repo,
                   "--cloud-hf-revision", str(pointer["_revision"]), "--inner-optimizer", "carry"]
    log("convert_start", out_dir=str(out_dir), run_id=run_id, inner_optimizer="carry")
    convert_log_offset = tool_log.stat().st_size if tool_log.is_file() else 0
    rc = run_logged(convert_cmd, env=subprocess_env(REPO_ROOT), log_path=tool_log, timeout=args.convert_timeout_minutes * 60)
    receipt_path = out_dir / hb.HANDBACK_RECEIPT_NAME
    state_file = out_dir / hb.HANDBACK_STATE_NAME
    if rc != 0 or not receipt_path.is_file() or not state_file.is_file():
        with tool_log.open("rb") as fh:
            fh.seek(convert_log_offset)
            convert_tail = fh.read().decode("utf-8", "replace")
        if "--inner-optimizer carry" in convert_tail:
            raise Refused(EXIT_OPTIMIZER_NOT_CARRIED, "inner_optimizer_not_carried", log=str(tool_log),
                          detail=convert_tail.strip().splitlines()[-1][:400] if convert_tail.strip() else None)
        raise Refused(EXIT_CONVERT, "convert_failed", rc=rc, log=str(tool_log))
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if not str(receipt["reset"]["inner_optimizer"]).startswith("carried"):
        raise Refused(EXIT_OPTIMIZER_NOT_CARRIED, "inner_optimizer_not_carried", detail=receipt["reset"]["inner_optimizer"][:400])
    new_global = int(receipt["tokens"]["global_tokens_seen"])
    new_step = int(receipt["step_mapping"]["new_step"])
    if int(receipt["tokens"]["cloud_tokens"]) != cloud["tokens_seen"]:
        raise Refused(EXIT_CONVERT, "receipt_cloud_tokens_mismatch")
    if (receipt.get("phase") or {}).get("parent_checkpoint", {}).get("hf_revision") != pointer["_revision"]:
        raise Refused(EXIT_CONVERT, "receipt_phase_without_revision")
    log("convert_ok", state_file=str(state_file), global_tokens_seen=new_global, new_step=new_step,
        phase_id=receipt["phase"]["phase_id"],
        inner_optimizer=receipt["reset"]["inner_optimizer"][:120], output_sha256=receipt["output"]["sha256"],
        size_bytes=receipt["output"]["size_bytes"], schedule=receipt["schedule_at_resume"])

    # 4. check (with the coordinator's own code when it has the tool; a dry run before the merge uses this repo's)
    check_repo = coord_repo if coord_has_handback else REPO_ROOT
    check_cmd = [py, "-u", "-m", "orrery.handback_cloud_to_local", "check-resume", str(state_file), "--tokenizer-dir",
                 coord["Tok"], "--data-dir", coord["Data"], "--expect-global-tokens", str(new_global)]
    log("check_start", code_repo=str(check_repo))
    rc = run_logged(check_cmd, env=subprocess_env(check_repo), log_path=tool_log, timeout=args.check_timeout_minutes * 60)
    if rc != 0:
        raise Refused(EXIT_CHECK, "resume_check_failed", rc=rc, log=str(tool_log))
    log("check_ok", code_repo=str(check_repo))

    # 4b. the trainer's own resume checks with the coordinator's exact launch arguments
    try:
        child = ps1_child_args(run_dir / "launch_coordinator.ps1")
    except ValueError as exc:
        raise Refused(EXIT_CHECK, "launch_coordinator_args_unparsed", error=str(exc)[:200]) from exc
    if "--resume-state" in child or "--resume-check-only" in child:
        raise Refused(EXIT_CHECK, "launch_coordinator_args_already_resume")
    trainer_cmd = [py, "-u", "-m", "orrery.train_lm", *child, "--resume-state", str(state_file), "--resume-check-only"]
    trainer_env = dict(os.environ)
    trainer_env.update(ps1_env(run_dir / "launch_coordinator.ps1"))
    trainer_env.update({"PYTHONPATH": str(check_repo), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1"})
    refuse_if_trainer_running(run_dir)  # the check takes the GPU the coordinator would use
    log("trainer_check_start", code_repo=str(check_repo), args=len(child))
    log_offset = tool_log.stat().st_size if tool_log.is_file() else 0
    rc = run_trainer_check(trainer_cmd, env=trainer_env, log_path=tool_log, timeout=args.trainer_check_timeout_minutes * 60)
    with tool_log.open("rb") as fh:
        fh.seek(log_offset)
        tail = fh.read().decode("utf-8", "replace")
    if rc != 0 or "RESUME_CHECK_OK" not in tail:
        raise Refused(EXIT_CHECK, "trainer_resume_check_failed", rc=rc, log=str(tool_log),
                      last_lines=tail.strip().splitlines()[-3:])
    ok_line = next(ln for ln in reversed(tail.splitlines()) if "RESUME_CHECK_OK" in ln)
    try:
        ok = json.loads(ok_line.split("RESUME_CHECK_OK", 1)[1].strip())
    except ValueError as exc:
        raise Refused(EXIT_CHECK, "trainer_resume_check_unparsed", line=ok_line[:300]) from exc
    lr_changes = list(ok.get("resume_lr_changes") or [])
    if lr_changes and not args.accept_lr_changes:
        raise Refused(EXIT_CHECK, "resume_lr_changes", changes=lr_changes,
                      hint="the launch arguments change a learning rate against the state; pass --accept-lr-changes to allow")
    log("trainer_check_ok", step=ok.get("step"), resume_lr_changes=lr_changes)
    protect_parent_state(receipt, out_dir, log)

    cmds = node1_commands(run_dir, args)
    coordinator_cmd = ["powershell.exe", "-NoProfile", "-File", str(run_dir / "launch_coordinator.ps1")]
    if args.dry_run:
        preflight_problems: list[str] = []
        try:
            preflight_launch(run_dir, latest_sha_at_start, new_global, args, log)
        except Refused as exc:
            preflight_problems.append(f"{exc.reason}: {exc.fields}")
        if not coord_has_handback:
            preflight_problems.append(f"coordinator_repo_lacks_handback: {coord_repo}")
        node1_reason = node1_probe(cmds, args, log)
        log("dry_run_complete", would_point_latest_to=str(Path("runs") / run_id / hb.HANDBACK_STATE_NAME),
            note="a real run converts again into runs/<new id>", would_launch=" ".join(coordinator_cmd),
            node1=cmds.get("from_this_pc") or cmds.get("on_node1"), node1_launchable=node1_reason is None,
            node1_reason=node1_reason, preflight_problems=preflight_problems)
        return EXIT_REFUSED if preflight_problems else EXIT_OK

    # 5. point latest.json
    preflight_launch(run_dir, latest_sha_at_start, new_global, args, log)
    info = hb.point_latest(run_dir, state_file, run_id=run_id, step=new_step)
    receipt["latest_json"] = info
    from orrery.checkpointing import _write_json_atomic

    _write_json_atomic(receipt_path, receipt)
    resolved = resolve_resume_target("latest", run_dir / "training_state.pt")
    if resolved.resolve() != state_file.resolve():
        raise Refused(EXIT_REFUSED, "latest_json_does_not_resolve_to_the_new_state", resolved=str(resolved))
    log("latest_pointed", **info)

    # 6. launch coordinator, then Node1
    metrics = run_dir / "metrics.jsonl"
    offset = metrics.stat().st_size if metrics.is_file() else 0
    proc = launch_detached(coordinator_cmd, cwd=run_dir, log_path=run_dir / "coordinator_live.log")
    log("coordinator_launched", pid=getattr(proc, "pid", None), cmd=" ".join(coordinator_cmd))
    first = confirm_coordinator(proc, metrics, offset, new_step, new_global, args, log)
    log("coordinator_confirmed", **first)
    reason = node1_probe(cmds, args, log)
    if reason is None:
        w_offset = metrics.stat().st_size if metrics.is_file() else 0
        reason, node1_pid = node1_create(cmds, args, log)
        if reason is None:
            joined = confirm_worker(metrics, w_offset, args)
            if joined is None:
                reason = (f"worker created on Node1 as PID {node1_pid} (cmd.exe running the worker loop; it may still "
                          f"be running) but no sync round with it within {args.node1_confirm_minutes} min; see "
                          f"{cmds.get('remote_log')} on Node1 before starting another")
            else:
                log("node1_confirmed", **joined)
                log("done", run_id=run_id, global_tokens_seen=new_global, new_step=new_step)
                return EXIT_OK
    log("node1_manual", reason=reason, on_node1=cmds.get("on_node1"), from_this_pc=cmds.get("from_this_pc"))
    print(f"\nCoordinator is training. Start the Node1 worker by hand ({reason}):\n  {cmds.get('on_node1')}\n", flush=True)
    return EXIT_NODE1_MANUAL


if __name__ == "__main__":
    raise SystemExit(main())
