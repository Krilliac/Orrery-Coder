#!/usr/bin/env python
"""Restart supervisor for a long ``orrery.train_lm`` run.

Runs the training command given after ``--`` as a child process and, when it ends abnormally, starts it again.
Standard library only (no torch import); no path or drive is assumed.

    python -m orrery.supervise_train [options] -- python -m orrery.train_lm --out RUN_DIR ... (the usual arguments)

The run's out dir is read from the child's ``--out`` (or give ``--out-dir``). Do not put ``--resume`` (an HF
checkpoint) in the command.

Lineage is train_lm's decision, never the supervisor's. Every launch passes ``--resume-state latest``: train_lm resumes
the state its ``latest.json`` names, or refuses (exit 78) when there is nothing it can identify; it never starts fresh
from a stored command. The supervisor reads no state file and keeps nothing on disk about earlier launches. The child
command must not contain ``--resume-state`` or ``--new-run`` (nor an abbreviation train_lm would accept), and the
watched path flags (``--out``, ``--state-path``, ``--metrics-jsonl``, ``--wall-deadline-file``) must be spelt in full
and given at most once: the supervisor refuses any other form with exit 2. The only other launches are one-shots, given
on the command line of an interactive supervisor:
  --start-fresh     the first launch runs the command as given (a new run; train_lm's own refusal of a new run into a
                    state directory that already holds states applies, exit 78);
  --start-from X    the first launch adds ``--resume-state X`` (a state file or run directory: a rollback in the same
                    out dir, or a new out dir seeded from another run's state). ``auto``, ``latest`` and an empty value
                    are refused (exit 2).
A one-shot is applied to at most one child per supervisor lifetime. It is confirmed when ``<state dir>/latest.json``
names the run id the child logged in its ``run_start`` event (true right after that run's first state save); from
then on restarts use ``--resume-state latest``. If the one-shot child ends with a code that would be restarted before
it is confirmed, the supervisor stops with exit 77 instead (restarting with ``latest`` could continue another
trajectory). To repeat it, run the supervisor again with the same option (after ``--start-fresh``, first remove the
dead run's directory under ``runs/`` or use a new ``--out``); to continue what ``latest.json`` names, run it without the
option. Stay until the ``oneshot_confirmed`` event (shorten the wait with the child's ``--save-state-every N``).

Before a resume launch (every launch except a one-shot's first) the out dir and the state directory (the child's
``--state-path`` directory, else the out dir) must exist; a missing one (a drive not mounted yet) is polled every 10 s
for up to ``--mount-wait-seconds`` (default 600), then the supervisor stops with exit 74. Nothing is created in that
mode: not the out dir, not the state directory, not the log directory. A one-shot creates the out dir and the log
directory.

Exit codes:
    0        the child finished normally and its own ``run_end`` event (in the metrics log, new lines only) has no stop
             flags: done.
    2        usage: bad supervisor arguments, a forbidden child flag, or the child's own argparse refusal (exit 2).
    70       restart cap: ``--max-restarts`` (default 6) restarts within any rolling 24 h.
    71       disk floor: before a restart the free space on the state directory's drive must be at least
             ``--min-free-gb`` (default: twice the size of the newest state file there).
    72 / 73  another supervisor holds ``supervisor.lock`` in the out dir / the lock file could not be opened or locked.
             The lock is an operating-system lock (a byte-range lock on Windows, flock elsewhere) held for the
             supervisor's lifetime and released by the OS however the process dies; the pid inside is for the message.
    74       the out dir or state directory did not appear within the mount wait, could not be created for a one-shot,
             or vanished before locking or at the disk check.
    75       stopped early: the child exited 0 but its run_end says stopped_by_signal or stopped_by_clock (an operator's
             stop or a deliberate time box is not fought), or the child's ``--wall-deadline-file`` holds an epoch that
             has already passed (the child would stop at once). Remove or rewrite that file, then run it again.
    76       the child exited 0 without a readable run_end event: not verified as done.
    77       a one-shot launch ended before latest.json named its run (see above); nothing was restarted.
    78       the trainer refused the lineage (train_lm's LINEAGE_REFUSED_EXIT_CODE: nothing resumable, an unusable
             latest.json, or a new run next to existing states): passed through, not retried.
    87       the toks-collapse guard (``--toks-collapse-exit``): a person has to look at the machine first.
    130      the supervisor was interrupted.
Any other child code (a crash, OOM kill, nonfinite abort, a signal death) is restarted after an exponential backoff of
30 s, 60 s, 120 s ... capped at 15 min (``--backoff-initial`` / ``--backoff-max``); the streak resets after a child ran
for ``--healthy-seconds`` (default 1 h) before failing. A child that exits 1 because of a refused-but-not-argparse
argument (many checks raise ValueError) is indistinguishable from a crash, so it burns restarts until the cap.

Ctrl+C, Ctrl+Break or SIGTERM to the supervisor forwards a graceful stop to the child (CTRL_BREAK_EVENT on Windows,
SIGTERM elsewhere; train_lm saves a state on both), waits up to ``--grace-seconds`` (default 600) for it to finish,
then terminates it and exits 130 WITHOUT restarting. The child is started in its own process group on Windows so the
console's Ctrl+C reaches only the supervisor, which then forwards it once. If the forward fails (a supervisor
without a console, e.g. a hidden scheduled task), that is logged (``graceful_signal_failed``) and the child is
terminated at once instead of waiting out the grace period; the graceful stop for such a run is the operator writing a
past epoch (for example ``1``) into the file named by the child's ``--wall-deadline-file``: train_lm then saves and
ends at the next step boundary, and the supervisor exits 75. On Windows the child also lives in a job object that kills
it when the supervisor dies for any reason, so no orphan trainer keeps the GPU.

The child's stderr is passed through and its last 20 lines are copied into the ``child_exit`` event when it exits
non-zero. Every event is appended as one JSON line to ``<out dir>.supervisor.jsonl`` (next to the out dir), or to
``--log``; a log write that fails (full disk, missing directory) is reported on the console and does not stop the run.
Events: supervisor_start, state_dir_wait, state_dir_present, child_start, child_exit, oneshot_confirmed,
restart_scheduled, stop_requested, graceful_signal_failed, grace_expired, done, stopped, give_up.

Reboot resume (Task Scheduler at logon) is the owner's choice and nothing here creates a task. ``schtasks /Create``
without /XML cannot lift Task Scheduler's default 72 h run limit and has no working directory, so generate a task
definition with ``orrery/supervise_task_xml.py`` (ExecutionTimeLimit PT0S, WorkingDirectory = the repo root, one
instance at a time, logon trigger) and register that:

    python -m orrery.supervise_task_xml --output TASK.xml -- PYTHON -m orrery.train_lm --out RUN_DIR ...
    schtasks /Create /TN "OrreryTrain1B" /XML TASK.xml
    (or, in PowerShell: Register-ScheduledTask -TaskName OrreryTrain1B -Xml (Get-Content TASK.xml -Raw))

Remove it with ``schtasks /Delete /TN "OrreryTrain1B" /F``. The task always resumes with ``--resume-state latest`` and
never starts a run: start the run interactively with ``--start-fresh`` first. After an exit 77, disable the task until
the one-shot is repeated or abandoned (a reboot would otherwise resume what latest.json names). The task runs only at
logon, and a supervisor that itself crashes is not restarted until the next logon (the XML has no RestartOnFailure:
the supervisor's deliberate stops, 87, 70, 71, 75 and the like, would be relaunched too).
"""
from __future__ import annotations

import argparse
import collections
import datetime as _dt
import errno
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from time import time as _wall_time
from pathlib import Path
from typing import Callable, Sequence

EXIT_DONE = 0
EXIT_USAGE = 2
EXIT_RESTART_CAP = 70
EXIT_DISK_LOW = 71
EXIT_LOCKED = 72
EXIT_LOCK_ERROR = 73
EXIT_STATE_DIR_MISSING = 74
EXIT_STOPPED_EARLY = 75
EXIT_UNVERIFIED_DONE = 76
EXIT_ONESHOT_UNCONFIRMED = 77
EXIT_LINEAGE_REFUSED = 78  # copy of train_lm.LINEAGE_REFUSED_EXIT_CODE (torch-free; a test pins the two together)
EXIT_TOKS_COLLAPSE = 87
EXIT_INTERRUPTED = 130

WINDOW_SECONDS = 24 * 3600.0
DEFAULT_BACKOFF_INITIAL = 30.0
DEFAULT_BACKOFF_MAX = 900.0
DEFAULT_MAX_RESTARTS = 6
DEFAULT_GRACE_SECONDS = 600.0
DEFAULT_HEALTHY_SECONDS = 3600.0
DEFAULT_MOUNT_WAIT_SECONDS = 600.0
MOUNT_POLL_SECONDS = 10.0
ONESHOT_POLL_EVERY = 10  # child-wait iterations of 0.5 s between one-shot confirmation checks (~5 s)
STATE_TAIL_LINES = 20
LOCK_NAME = "supervisor.lock"
LATEST_JSON_NAME = "latest.json"  # copy of orrery.checkpointing.LATEST_JSON_NAME (torch-free)

# Child flags that decide lineage; the supervisor adds ``--resume-state latest`` itself. train_lm's argparse accepts
# unique prefixes, so an abbreviation as short as the shortest unique one counts too (``--resume`` itself is the
# separate HF-checkpoint flag and stays allowed).
_LINEAGE_FLAGS = (("--resume-state", len("--resume-s")), ("--new-run", len("--ne")))
# Child flags whose values the supervisor reads (out dir, state path, metrics log, deadline file). train_lm's argparse
# accepts unique prefixes and last-wins repeats, while the supervisor reads only the full spelling once: refusing
# abbreviated or repeated forms guarantees both sides watch the same paths.
_WATCHED_FLAGS = (
    ("--out", len("--ou")),
    ("--state-path", len("--sta")),
    ("--metrics-jsonl", len("--me")),
    ("--wall-deadline-file", len("--wall-deadline-f")),
)
_WATCHED_FLAG_MINLEN = dict(_WATCHED_FLAGS)
FORBIDDEN_FLAGS_MESSAGE = (
    "the supervisor adds `--resume-state latest` itself; use `--start-fresh` or `--start-from X` for the first launch; "
    "for a new run next to old states use a new `--out`"
)
WATCHED_FLAGS_MESSAGE = (
    "spell --out, --state-path, --metrics-jsonl and --wall-deadline-file in full and pass each at most once "
    "so the supervisor watches the same paths as train_lm"
)
ONESHOT_UNCONFIRMED_REASON = (
    "the one-shot launch ended before latest.json named its run; restarting with --resume-state latest could continue a "
    "different trajectory, so nothing was restarted. To repeat it, run the supervisor again with the same one-shot "
    "option (after --start-fresh, first remove the dead run's directory under runs/ or use a new --out). To continue "
    "what latest.json names, run it without the option."
)


def backoff_delay(streak: int, initial: float = DEFAULT_BACKOFF_INITIAL, maximum: float = DEFAULT_BACKOFF_MAX) -> float:
    """Delay before restart number ``streak`` (0-based) of the current failure streak: initial * 2**streak, capped."""
    return float(min(maximum, initial * (2 ** min(max(0, streak), 60))))


def _match_watched_flag(tok: str) -> tuple[str, bool] | None:
    """If ``tok`` sets a watched flag (full spelling or unique prefix), return ``(canonical_flag, is_abbreviated)``."""
    name = tok.split("=", 1)[0]
    if not name.startswith("--"):
        return None
    for flag, shortest in _WATCHED_FLAGS:
        if name == flag:
            return flag, False
        if len(name) >= shortest and flag.startswith(name):
            return flag, True
    return None


def watched_flag_errors(cmd: Sequence[str]) -> list[str]:
    """Problems with watched child flags (``--out``, ``--state-path``, ``--metrics-jsonl``, ``--wall-deadline-file``):
    any unique-prefix abbreviation train_lm would accept, or any flag given more than once. Empty when unambiguous."""
    abbreviated: list[str] = []
    counts: dict[str, int] = {}
    for tok in cmd:
        hit = _match_watched_flag(tok)
        if hit is None:
            continue
        flag, is_abbrev = hit
        counts[flag] = counts.get(flag, 0) + 1
        if is_abbrev:
            abbreviated.append(f"{tok} (abbreviates {flag})")
    errors = list(abbreviated)
    for flag, _shortest in _WATCHED_FLAGS:
        if counts.get(flag, 0) > 1:
            errors.append(f"{flag} (repeated {counts[flag]} times)")
    return errors


def _flag_value(cmd: Sequence[str], flag: str) -> str | None:
    shortest = _WATCHED_FLAG_MINLEN.get(flag)
    values: list[str | None] = []
    for i, tok in enumerate(cmd):
        name = tok.split("=", 1)[0]
        if name == flag:
            if "=" in tok:
                values.append(tok.split("=", 1)[1])
            elif i + 1 < len(cmd):
                values.append(cmd[i + 1])
            else:
                values.append(None)
        elif shortest is not None and name.startswith("--") and len(name) >= shortest and flag.startswith(name):
            raise ValueError(f"abbreviated child flag {tok!r} matches {flag}; {WATCHED_FLAGS_MESSAGE}")
    if len(values) > 1:
        raise ValueError(f"repeated child flag {flag} ({len(values)} times); {WATCHED_FLAGS_MESSAGE}")
    return values[0] if values else None


def out_dir_from_command(cmd: Sequence[str]) -> Path | None:
    """The value of ``--out`` (``--out X`` or ``--out=X``) in a train_lm command, or None.

    Raises ``ValueError`` if ``--out`` is abbreviated or repeated.
    """
    given = _flag_value(cmd, "--out")
    return Path(given) if given is not None else None


def state_path_from_command(cmd: Sequence[str], out_dir: Path) -> Path:
    """The child's ``--state-path`` when given, else ``<out dir>/training_state.pt`` (train_lm's default)."""
    given = _flag_value(cmd, "--state-path")
    return Path(given) if given is not None else out_dir / "training_state.pt"


def metrics_path_from_command(cmd: Sequence[str], out_dir: Path) -> Path:
    given = _flag_value(cmd, "--metrics-jsonl")
    return Path(given) if given is not None else out_dir / "metrics.jsonl"


def forbidden_child_flags(cmd: Sequence[str]) -> list[str]:
    """The tokens of ``cmd`` that would set ``--resume-state`` or ``--new-run`` (any value, ``=`` form, or a prefix
    train_lm's argparse would expand to one of them). Empty: the command leaves lineage to the supervisor."""
    found: list[str] = []
    for tok in cmd:
        name = tok.split("=", 1)[0]
        if not name.startswith("--"):
            continue
        if any(len(name) >= shortest and flag.startswith(name) for flag, shortest in _LINEAGE_FLAGS):
            found.append(tok)
    return found


def latest_run_id(root: Path) -> str | None:
    """run_id in ``<root>/latest.json`` when it is a dict with a non-empty str run_id and a non-empty str path; else
    None. Never raises; follows no path."""
    try:
        loaded = json.loads((Path(root) / LATEST_JSON_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None
    if not isinstance(loaded, dict):
        return None
    run_id, named = loaded.get("run_id"), loaded.get("path")
    if isinstance(run_id, str) and run_id and isinstance(named, str) and named:
        return run_id
    return None


def deadline_file_passed(cmd: Sequence[str], now: float) -> tuple[Path, float] | None:
    """(file, epoch) when the child's ``--wall-deadline-file`` holds an epoch that is not in the future."""
    given = _flag_value(cmd, "--wall-deadline-file")
    if given is None:
        return None
    try:
        raw = Path(given).read_text(encoding="utf-8").strip()
    except (OSError, ValueError):
        return None
    try:
        if raw.startswith("{"):
            obj = json.loads(raw)
            val = obj.get("stop_before_epoch") if isinstance(obj, dict) else None
            epoch = float(val)
        else:
            epoch = float(raw)
    except (TypeError, ValueError):
        return None
    if epoch != epoch or epoch in (float("inf"), float("-inf")):
        return None
    return (Path(given), epoch) if epoch <= now else None


def latest_state_size(root: Path, state_name: str = "training_state.pt") -> int:
    """Bytes of the most recently written state file under ``root`` (0 when there is none)."""
    best: tuple[float, int] | None = None
    if not root.is_dir():
        return 0
    plain = Path(state_name)
    patterns = (plain.name, f"{plain.stem}.*{plain.suffix}", "state.step*.pt", "state.*.pt")
    for pattern in patterns:
        for p in list(root.glob(pattern)) + list(root.glob(f"runs/*/{pattern}")):
            try:
                st = p.stat()
            except OSError:
                continue
            if best is None or st.st_mtime > best[0]:
                best = (st.st_mtime, st.st_size)
    return best[1] if best is not None else 0


def last_run_end(metrics_path: Path, offset: int) -> dict | None:
    """The last ``run_end`` record written to ``metrics_path`` after byte ``offset`` (None: none, or unreadable)."""
    return last_event(metrics_path, offset, "run_end")


def last_event(metrics_path: Path, offset: int, name: str) -> dict | None:
    """The last ``name`` record written to ``metrics_path`` after byte ``offset`` (None: none, or unreadable)."""
    try:
        with metrics_path.open("rb") as fh:
            fh.seek(offset)
            data = fh.read()
    except OSError:
        return None
    found = None
    for raw in data.splitlines():
        try:
            rec = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            continue
        if isinstance(rec, dict) and rec.get("event") == name:
            found = rec
    return found


def _file_size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _is_dir(path: Path) -> bool:
    try:
        return path.is_dir()
    except (OSError, ValueError):
        return False


def free_bytes(path: Path) -> int:
    """Free bytes on the drive holding ``path`` (its nearest existing parent when it does not exist yet)."""
    probe = path.resolve() if path.exists() else path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return int(shutil.disk_usage(probe).free)


def _sleep(stop: threading.Event, seconds: float) -> bool:
    """Wait ``seconds`` or until a stop is requested; True when the stop fired. Tests replace this."""
    return stop.wait(seconds)


def _spawn(cmd: Sequence[str]) -> subprocess.Popen:
    kwargs: dict = {"stderr": subprocess.PIPE}
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    return subprocess.Popen(list(cmd), **kwargs)


class KillOnCloseJob:
    """Windows job object with KILL_ON_JOB_CLOSE: every process assigned to it dies when the supervisor does.

    A no-op elsewhere (``available`` False). ``close()`` kills whatever is still inside."""

    def __init__(self) -> None:
        self.available = False
        self._handle = None
        if os.name != "nt":
            return
        try:
            import ctypes
            from ctypes import wintypes

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)

            class BASIC(ctypes.Structure):
                _fields_ = [
                    ("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD),
                ]

            class IOC(ctypes.Structure):
                _fields_ = [(n, ctypes.c_uint64) for n in (
                    "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                    "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

            class EXT(ctypes.Structure):
                _fields_ = [
                    ("BasicLimitInformation", BASIC),
                    ("IoInfo", IOC),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t),
                ]

            k32.CreateJobObjectW.restype = wintypes.HANDLE
            k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
            k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
            k32.OpenProcess.restype = wintypes.HANDLE
            k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
            k32.CloseHandle.argtypes = [wintypes.HANDLE]
            handle = k32.CreateJobObjectW(None, None)
            if not handle:
                return
            info = EXT()
            info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if not k32.SetInformationJobObject(handle, 9, ctypes.byref(info), ctypes.sizeof(info)):  # ExtendedLimit
                k32.CloseHandle(handle)
                return
            self._k32, self._handle, self.available = k32, handle, True
        except Exception:  # noqa: BLE001 - no job object: the supervisor still works, only orphan cleanup is lost
            self.available = False

    def add(self, pid: int) -> bool:
        if not self.available:
            return False
        proc = self._k32.OpenProcess(0x0100 | 0x0001, False, pid)  # PROCESS_SET_QUOTA | PROCESS_TERMINATE
        if not proc:
            return False
        try:
            return bool(self._k32.AssignProcessToJobObject(self._handle, proc))
        finally:
            self._k32.CloseHandle(proc)

    def close(self) -> None:
        if self._handle:
            self._k32.CloseHandle(self._handle)
            self._handle = None
            self.available = False


class RunLock:
    """An exclusive operating-system lock on ``path`` for the life of the process (or until ``release``).

    Windows: ``msvcrt.locking`` on one byte far past the text (so the pid text stays readable by others); elsewhere
    ``fcntl.flock``. The OS drops the lock when the process dies, however it dies, so there is no stale-lock
    detection and nothing to unlink. The pid inside is for the refusal message only."""

    LOCK_OFFSET = 1 << 20

    def __init__(self, path: Path, *, create_parent: bool = True) -> None:
        self.path = path
        self.create_parent = bool(create_parent)
        self._fd: int | None = None

    def acquire(self) -> int | None:
        """None when acquired; else the pid written by the current holder (0 when unreadable). OSError: not openable."""
        if self.create_parent:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self.path), os.O_RDWR | os.O_CREAT)  # non-inheritable by default (PEP 446)
        try:
            if os.name == "nt":
                import msvcrt

                os.lseek(fd, self.LOCK_OFFSET, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                os.lseek(fd, 0, os.SEEK_SET)
            else:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            held_codes = {errno.EACCES, errno.EAGAIN, getattr(errno, "EWOULDBLOCK", errno.EAGAIN),
                          getattr(errno, "EDEADLK", errno.EAGAIN), getattr(errno, "EDEADLOCK", errno.EAGAIN)}
            if exc.errno not in held_codes and getattr(exc, "winerror", None) not in (32, 33):
                os.close(fd)
                raise  # the filesystem cannot lock (or another failure): not "someone else holds it"
            holder = 0
            try:
                os.lseek(fd, 0, os.SEEK_SET)
                holder = int(os.read(fd, 32).decode("ascii", errors="ignore").strip() or 0)
            except (OSError, ValueError):
                pass
            os.close(fd)
            return holder
        self._fd = fd
        try:  # diagnostics only: the lock is held whether or not the pid text can be written
            os.ftruncate(fd, 0)
            os.write(fd, str(os.getpid()).encode("ascii"))
        except OSError:
            pass
        return None

    def release(self) -> None:
        if self._fd is None:
            return
        fd, self._fd = self._fd, None
        try:
            if os.name == "nt":
                import msvcrt

                os.lseek(fd, self.LOCK_OFFSET, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
        os.close(fd)


def _send_graceful(proc: subprocess.Popen) -> str | None:
    """Ask the child to save and stop. None on success, else the reason it could not be delivered."""
    try:
        if os.name == "nt":
            os.kill(proc.pid, signal.CTRL_BREAK_EVENT)  # type: ignore[attr-defined]
        else:
            proc.send_signal(signal.SIGTERM)
    except (OSError, ValueError) as exc:
        return f"{type(exc).__name__}: {exc}"
    return None


class Supervisor:
    """Runs one training command until it is done or must not be restarted (see the module docstring).

    Owns the child process, the out dir's ``supervisor.lock`` and (on Windows) the job object for its lifetime. Not
    thread-safe: ``run()`` is called once from one thread; only ``stop`` (a ``threading.Event``) may be set from
    another thread or a signal handler. One-shot state (``_oneshot``, ``_oneshot_run_id``) lives in memory only."""

    def __init__(
        self,
        cmd: Sequence[str],
        out_dir: Path,
        log_path: Path,
        *,
        max_restarts: int = DEFAULT_MAX_RESTARTS,
        backoff_initial: float = DEFAULT_BACKOFF_INITIAL,
        backoff_max: float = DEFAULT_BACKOFF_MAX,
        min_free_bytes: int | None = None,
        grace_seconds: float = DEFAULT_GRACE_SECONDS,
        healthy_seconds: float = DEFAULT_HEALTHY_SECONDS,
        spawn: Callable[[Sequence[str]], subprocess.Popen] | None = None,
        state_path: Path | None = None,
        metrics_path: Path | None = None,
        use_job_object: bool = True,
        start_fresh: bool = False,
        start_from: str | None = None,
        mount_wait_seconds: float = DEFAULT_MOUNT_WAIT_SECONDS,
    ) -> None:
        if start_fresh and start_from is not None:
            raise ValueError("start_fresh and start_from are mutually exclusive")
        if start_from is not None and (not start_from.strip() or start_from.strip() in ("auto", "latest")):
            raise ValueError(f"start_from must name a state file or run directory, not {start_from!r}")
        if not mount_wait_seconds >= 0:
            raise ValueError(f"mount_wait_seconds must be >= 0, not {mount_wait_seconds!r}")
        self.cmd = list(cmd)
        self.out_dir = out_dir
        self.log_path = log_path
        self.max_restarts = max_restarts
        self.backoff_initial = backoff_initial
        self.backoff_max = backoff_max
        self.min_free_bytes = min_free_bytes
        self.grace_seconds = grace_seconds
        self.healthy_seconds = healthy_seconds
        self._spawn = spawn if spawn is not None else _spawn
        self.start_fresh = bool(start_fresh)
        self.start_from = start_from
        self.mount_wait_seconds = float(mount_wait_seconds)
        bad_watched = watched_flag_errors(self.cmd)
        if state_path is not None:
            self.state_path = state_path
        elif bad_watched:
            self.state_path = out_dir / "training_state.pt"
        else:
            self.state_path = state_path_from_command(self.cmd, out_dir)
        if metrics_path is not None:
            self.metrics_path = metrics_path
        elif bad_watched:
            self.metrics_path = out_dir / "metrics.jsonl"
        else:
            self.metrics_path = metrics_path_from_command(self.cmd, out_dir)
        self.lock_path = out_dir / LOCK_NAME
        self._lock = RunLock(self.lock_path, create_parent=self.oneshot_mode)
        self.use_job_object = use_job_object
        self.job: KillOnCloseJob | None = None
        self._oneshot: str | None = None  # "start-fresh" / "start-from" while the one-shot child is unconfirmed
        self._oneshot_run_id: str | None = None
        self._metrics_offset = 0
        self.stop = threading.Event()
        self.restart_times: collections.deque[float] = collections.deque()
        self.stderr_tail: collections.deque[str] = collections.deque(maxlen=STATE_TAIL_LINES)

    @property
    def oneshot_mode(self) -> bool:
        return self.start_fresh or self.start_from is not None

    def launch_argv(self, attempt: int) -> list[str]:
        """The command of launch number ``attempt`` (1-based). The only lineage rule: reads no file, keeps no memory
        across lifetimes, inspects no directory."""
        if attempt == 1 and self.start_from is not None:
            return [*self.cmd, "--resume-state", self.start_from]
        if attempt == 1 and self.start_fresh:
            return list(self.cmd)
        return [*self.cmd, "--resume-state", "latest"]

    # -- logging -----------------------------------------------------------------------------------------------
    def log(self, event: str, **fields) -> None:
        rec = {"ts": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"), "event": event, **fields}
        try:  # never creates the log directory: in resume mode nothing may be created next to an unmounted run
            with self.log_path.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(rec, sort_keys=True) + "\n")
        except OSError as exc:  # a full disk must not take the trainer's supervisor down
            print(f"[supervisor] WARNING: could not write {self.log_path}: {exc}", flush=True)
        try:
            print(f"[supervisor] {event} {json.dumps(fields, sort_keys=True)}", flush=True)
        except OSError:
            pass

    # -- directories -------------------------------------------------------------------------------------------
    def _wait_for_dirs(self) -> int | None:
        """None once the out dir and the state directory exist; else, after ``mount_wait_seconds``, the exit code
        (74; 130 when a stop is requested while waiting). Creates nothing."""
        start = time.monotonic()
        announced = False
        while True:
            missing = [str(p) for p in (self.out_dir, self.state_path.parent) if not _is_dir(p)]
            if not missing:
                if announced:
                    self.log("state_dir_present", waited_seconds=round(time.monotonic() - start, 1))
                return None
            waited = time.monotonic() - start
            if waited >= self.mount_wait_seconds:
                self.log(
                    "stopped",
                    reason=f"{', '.join(missing)} did not appear within {self.mount_wait_seconds:g} s (drive not "
                    "mounted, or the run was moved). Nothing was started and nothing was created.",
                )
                return EXIT_STATE_DIR_MISSING
            if not announced:
                self.log("state_dir_wait", missing=missing, max_seconds=self.mount_wait_seconds)
                announced = True
            if _sleep(self.stop, min(MOUNT_POLL_SECONDS, self.mount_wait_seconds - waited)):
                self.log("stopped", reason="supervisor interrupted while waiting for the state directory")
                return EXIT_INTERRUPTED

    # -- one child ---------------------------------------------------------------------------------------------
    def _tee_stderr(self, proc: subprocess.Popen) -> threading.Thread | None:
        stream = getattr(proc, "stderr", None)
        if stream is None:
            return None
        tail = self.stderr_tail

        def pump() -> None:
            try:
                for raw in iter(stream.readline, b""):
                    text = raw.decode("utf-8", errors="replace")
                    tail.append(text.rstrip("\r\n"))
                    try:
                        sys.stderr.write(text)
                        sys.stderr.flush()
                    except (OSError, ValueError):
                        pass
            except (OSError, ValueError):
                pass

        thread = threading.Thread(target=pump, name="child-stderr", daemon=True)
        thread.start()
        return thread

    def _run_child(self, cmd: Sequence[str]) -> tuple[int, bool]:
        """Run one child to its end. Returns (exit code, True when a stop was requested while it ran)."""
        self.stderr_tail.clear()
        proc = self._spawn(cmd)
        in_job = self.job.add(proc.pid) if self.job is not None else False
        self.log("child_start", pid=proc.pid, argv=list(cmd), in_job_object=in_job)
        tee = self._tee_stderr(proc)
        stop_forwarded = False
        deadline = 0.0
        killed = False
        waits = 0
        while True:
            try:
                code = int(proc.wait(timeout=0.5))
                if tee is not None:
                    tee.join(timeout=5)
                self._poll_oneshot()
                if getattr(proc, "stderr", None) is not None:
                    try:
                        proc.stderr.close()
                    except OSError:
                        pass
                return code, self.stop.is_set()
            except subprocess.TimeoutExpired:
                waits += 1
                if waits % ONESHOT_POLL_EVERY == 0:
                    self._poll_oneshot()
            if self.stop.is_set():
                now = time.monotonic()
                if not stop_forwarded:
                    stop_forwarded = True
                    deadline = now + self.grace_seconds
                    self.log("stop_requested", pid=proc.pid, grace_seconds=self.grace_seconds)
                    failure = _send_graceful(proc)
                    if failure is not None and proc.poll() is None:
                        # No console to break into (a hidden scheduled task): waiting out the grace would be pointless.
                        self.log("graceful_signal_failed", pid=proc.pid, error=failure)
                        deadline = now
                elif now >= deadline and not killed:
                    killed = True
                    self.log("grace_expired", pid=proc.pid)
                    proc.terminate()
                    deadline = now + 30.0
                elif now >= deadline and killed:
                    proc.kill()

    def _poll_oneshot(self) -> None:
        """Confirm the unconfirmed one-shot once latest.json names the run id its child logged in run_start."""
        if self._oneshot is None:
            return
        if self._oneshot_run_id is None:
            rec = last_event(self.metrics_path, self._metrics_offset, "run_start")
            rid = rec.get("run_id") if rec else None
            if not isinstance(rid, str) or not rid:
                return
            self._oneshot_run_id = rid
        if latest_run_id(self.state_path.parent) == self._oneshot_run_id:
            self.log("oneshot_confirmed", mode=self._oneshot, run_id=self._oneshot_run_id)
            self._oneshot = None

    # -- main loop ---------------------------------------------------------------------------------------------
    def run(self) -> int:
        bad = forbidden_child_flags(self.cmd)
        if bad:
            self.log("stopped", reason=f"the child command contains {' '.join(bad)}: {FORBIDDEN_FLAGS_MESSAGE}", forbidden=bad)
            return EXIT_USAGE
        bad_watched = watched_flag_errors(self.cmd)
        if bad_watched:
            self.log(
                "stopped",
                reason=f"the child command has ambiguous watched flags ({', '.join(bad_watched)}): {WATCHED_FLAGS_MESSAGE}",
                ambiguous_flags=bad_watched,
            )
            return EXIT_USAGE
        if self.oneshot_mode:
            try:
                self.out_dir.mkdir(parents=True, exist_ok=True)
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                self.log("stopped", reason=f"cannot create the out dir {self.out_dir} or the log directory: {exc}")
                return EXIT_STATE_DIR_MISSING
        else:
            rc = self._wait_for_dirs()
            if rc is not None:
                return rc
        try:
            holder = self._lock.acquire()
        except OSError as exc:
            if not self.oneshot_mode and not _is_dir(self.out_dir):
                self.log(
                    "stopped",
                    reason=f"the out dir {self.out_dir} disappeared before the lock could be acquired ({exc}). "
                    "Nothing was started and nothing was created.",
                    lock=str(self.lock_path),
                )
                return EXIT_STATE_DIR_MISSING
            self.log("stopped", reason=f"cannot open or lock {self.lock_path}: {exc}", lock=str(self.lock_path))
            return EXIT_LOCK_ERROR
        if holder is not None:
            who = f"pid {holder}" if holder else "pid unknown"
            self.log("stopped", reason=f"another supervisor ({who}) holds {self.lock_path}", lock=str(self.lock_path))
            return EXIT_LOCKED
        if self.use_job_object:
            self.job = KillOnCloseJob()
        try:
            return self._loop()
        finally:
            if self.job is not None:
                self.job.close()
            self._lock.release()

    def _loop(self) -> int:
        mode = "start-from" if self.start_from is not None else ("start-fresh" if self.start_fresh else "resume")
        self.log("supervisor_start", argv=self.cmd, out_dir=str(self.out_dir), max_restarts=self.max_restarts,
                 mode=mode, start_from=self.start_from)
        streak = 0
        attempt = 0
        while True:
            attempt += 1
            passed = deadline_file_passed(self.cmd, _wall_time())
            if passed is not None:
                self.log(
                    "stopped",
                    reason=f"{passed[0]} holds the epoch {passed[1]:g}, which has already passed: the child would stop at "
                    "once. Remove or rewrite the deadline file, then launch again",
                )
                return EXIT_STOPPED_EARLY
            oneshot_launch = attempt == 1 and self.oneshot_mode
            if not oneshot_launch:
                rc = self._wait_for_dirs()
                if rc is not None:
                    return rc
            cmd = self.launch_argv(attempt)
            if oneshot_launch:
                self._oneshot = "start-from" if self.start_from is not None else "start-fresh"
                self._oneshot_run_id = None
            metrics_offset = _file_size(self.metrics_path)
            self._metrics_offset = metrics_offset
            started = time.monotonic()
            code, stopped = self._run_child(cmd)
            ran = time.monotonic() - started
            exit_fields = {"attempt": attempt, "code": code, "runtime_seconds": round(ran, 1)}
            if code != 0:
                exit_fields["stderr_tail"] = list(self.stderr_tail)
            self.log("child_exit", **exit_fields)
            if stopped:
                self.log("stopped", reason="supervisor interrupted", child_code=code)
                return EXIT_INTERRUPTED
            if code == EXIT_DONE:
                end = last_run_end(self.metrics_path, metrics_offset)
                if end is None:
                    self.log("stopped", reason=f"child exited 0 but {self.metrics_path} has no run_end event from this run: not verified as done", child_code=code)
                    return EXIT_UNVERIFIED_DONE
                if end.get("stopped_by_signal") or end.get("stopped_by_clock"):
                    self.log(
                        "stopped",
                        reason="child exited 0 but stopped early (not finished): run it again to continue",
                        stopped_by_signal=end.get("stopped_by_signal"),
                        stopped_by_clock=end.get("stopped_by_clock"),
                        final_state_saved=end.get("final_state_saved"),
                        step=end.get("step"),
                        child_code=code,
                    )
                    return EXIT_STOPPED_EARLY
                self.log("done", attempts=attempt, step=end.get("step"))
                return EXIT_DONE
            if code == EXIT_TOKS_COLLAPSE:
                self.log("stopped", reason="toks-collapse guard exit (87): needs a person, not restarted", child_code=code)
                return EXIT_TOKS_COLLAPSE
            if code == EXIT_USAGE:
                self.log("stopped", reason="child refused its arguments (exit 2): not restarted", child_code=code)
                return EXIT_USAGE
            if code == EXIT_LINEAGE_REFUSED:
                self.log(
                    "stopped",
                    reason="the trainer refused the lineage (exit 78): nothing it can identify to resume, or a new run "
                    "next to existing states. Not restarted; see the stderr tail",
                    child_code=code,
                    stderr_tail=list(self.stderr_tail),
                )
                return EXIT_LINEAGE_REFUSED
            if self._oneshot is not None:
                self.log(
                    "stopped",
                    reason=ONESHOT_UNCONFIRMED_REASON,
                    mode=self._oneshot,
                    start_from=self.start_from,
                    child_code=code,
                    child_run_id=self._oneshot_run_id,
                    latest_names_run=latest_run_id(self.state_path.parent),
                    stderr_tail=list(self.stderr_tail),
                )
                return EXIT_ONESHOT_UNCONFIRMED

            if ran >= self.healthy_seconds:
                streak = 0
            now = time.monotonic()
            while self.restart_times and now - self.restart_times[0] >= WINDOW_SECONDS:
                self.restart_times.popleft()
            if len(self.restart_times) >= self.max_restarts:
                self.log(
                    "give_up",
                    reason=f"restart cap reached: {len(self.restart_times)} restarts in the last 24 h (max {self.max_restarts})",
                    child_code=code,
                )
                return EXIT_RESTART_CAP

            rc = self._wait_for_dirs()
            if rc is not None:
                return rc
            state_root = self.state_path.parent
            try:
                need = (
                    self.min_free_bytes
                    if self.min_free_bytes is not None
                    else 2 * latest_state_size(state_root, self.state_path.name)
                )
                free = free_bytes(state_root)
            except OSError as exc:
                self.log("stopped", reason=f"cannot check the free space on {state_root} (drive gone?): {exc}", child_code=code)
                return EXIT_STATE_DIR_MISSING
            if free < need:
                self.log(
                    "give_up",
                    reason=f"free disk {free} bytes is below the {need} bytes needed to restart (state files are large)",
                    free_bytes=free,
                    needed_bytes=need,
                    child_code=code,
                )
                return EXIT_DISK_LOW

            delay = backoff_delay(streak, self.backoff_initial, self.backoff_max)
            self.log("restart_scheduled", delay_seconds=delay, streak=streak, restarts_in_window=len(self.restart_times) + 1, child_code=code)
            if _sleep(self.stop, delay):
                self.log("stopped", reason="supervisor interrupted during backoff", child_code=code)
                return EXIT_INTERRUPTED
            streak += 1
            self.restart_times.append(time.monotonic())

    # -- signals -----------------------------------------------------------------------------------------------
    def install_signal_handlers(self) -> None:
        def handler(signum, frame):  # noqa: ARG001 - the main loop forwards; the handler only flags
            self.stop.set()

        for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
            num = getattr(signal, name, None)
            if num is not None:
                try:
                    signal.signal(num, handler)
                except (ValueError, OSError):
                    pass


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Restart supervisor for orrery.train_lm. Put the child command after '--'.",
        epilog="See the module docstring for the exit-code policy and a schtasks command.",
        allow_abbrev=False,
    )
    p.add_argument("--out-dir", type=Path, default=None, help="The run's out dir (default: --out of the child command)")
    p.add_argument("--log", type=Path, default=None, help="Supervisor log (default: <out dir>.supervisor.jsonl)")
    p.add_argument("--max-restarts", type=int, default=DEFAULT_MAX_RESTARTS, help="Restarts allowed per rolling 24 h")
    p.add_argument("--backoff-initial", type=float, default=DEFAULT_BACKOFF_INITIAL, help="First backoff in seconds")
    p.add_argument("--backoff-max", type=float, default=DEFAULT_BACKOFF_MAX, help="Backoff cap in seconds")
    p.add_argument("--min-free-gb", type=float, default=None, help="Free GiB required to restart (default: 2x the newest state file)")
    p.add_argument("--grace-seconds", type=float, default=DEFAULT_GRACE_SECONDS, help="How long a stopped child may take to save")
    p.add_argument("--healthy-seconds", type=float, default=DEFAULT_HEALTHY_SECONDS, help="A child that ran this long resets the backoff streak")
    p.add_argument(
        "--mount-wait-seconds", type=float, default=DEFAULT_MOUNT_WAIT_SECONDS,
        help="How long to wait for the out dir and the state directory before a resume launch (default 600)",
    )
    oneshot = p.add_mutually_exclusive_group()
    oneshot.add_argument(
        "--start-fresh", action="store_true",
        help="One-shot: the first launch runs the command as given (a new run); restarts resume once confirmed",
    )
    oneshot.add_argument(
        "--start-from", default=None, metavar="X",
        help="One-shot: the first launch adds --resume-state X (a state file or run directory; not auto/latest)",
    )
    p.add_argument("child", nargs=argparse.REMAINDER, help="'--' then the training command")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    child = list(args.child)
    if child and child[0] == "--":
        child = child[1:]
    if not child:
        parser.error("give the training command after '--'")
    if args.max_restarts < 0 or args.backoff_initial <= 0 or args.backoff_max < args.backoff_initial or args.grace_seconds < 0:
        parser.error("--max-restarts >= 0, 0 < --backoff-initial <= --backoff-max and --grace-seconds >= 0 are required")
    if not args.mount_wait_seconds >= 0:
        parser.error("--mount-wait-seconds must be >= 0")
    if args.start_from is not None and (not args.start_from.strip() or args.start_from.strip() in ("auto", "latest")):
        parser.error(f"--start-from must name a state file or run directory, not {args.start_from!r} (a resume of "
                     "what latest.json names is the default; run without --start-from)")
    bad = forbidden_child_flags(child)
    if bad:
        parser.error(f"the child command contains {' '.join(bad)}: {FORBIDDEN_FLAGS_MESSAGE}")
    bad_watched = watched_flag_errors(child)
    if bad_watched:
        parser.error(
            f"the child command has ambiguous watched flags ({', '.join(bad_watched)}): {WATCHED_FLAGS_MESSAGE}"
        )
    out_dir = args.out_dir if args.out_dir is not None else out_dir_from_command(child)
    if out_dir is None:
        parser.error("cannot find the run's out dir: pass --out-dir or put --out in the child command")
    log_path = args.log if args.log is not None else out_dir.parent / f"{out_dir.name}.supervisor.jsonl"
    sup = Supervisor(
        child,
        out_dir,
        log_path,
        max_restarts=args.max_restarts,
        backoff_initial=args.backoff_initial,
        backoff_max=args.backoff_max,
        min_free_bytes=None if args.min_free_gb is None else int(args.min_free_gb * (1024 ** 3)),
        grace_seconds=args.grace_seconds,
        healthy_seconds=args.healthy_seconds,
        state_path=state_path_from_command(child, out_dir),
        metrics_path=metrics_path_from_command(child, out_dir),
        start_fresh=args.start_fresh,
        start_from=args.start_from,
        mount_wait_seconds=args.mount_wait_seconds,
    )
    sup.install_signal_handlers()
    return sup.run()


if __name__ == "__main__":
    sys.exit(main())
