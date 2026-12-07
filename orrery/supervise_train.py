#!/usr/bin/env python
"""Restart supervisor for a long ``orrery.train_lm`` run.

Runs the training command given after ``--`` as a child process and, when it ends abnormally, starts it again with
``--resume-state auto`` (train_lm resumes from the newest state under the run's out dir, or starts fresh when there is
none yet). Standard library only; no path or drive is assumed.

    python -m orrery.supervise_train [options] -- python -m orrery.train_lm --out RUN_DIR ... (the usual arguments)

The run's out dir is read from the child's ``--out`` (or give ``--out-dir``). Do not put ``--resume`` (an HF
checkpoint) in the command; any ``--resume-state`` it carries is replaced by ``auto`` on a restart (the first launch
runs the command exactly as given).

Exit-code policy (the child's code decides):
    0        the child finished its process normally. The supervisor then reads the child's own ``run_end`` event in
             the metrics log (new lines only) to tell "done" from "stopped early":
               - run_end present, no stop flags: done, the supervisor exits 0.
               - run_end says stopped_by_signal or stopped_by_clock (someone stopped the trainer, or --max-seconds /
                 a wall deadline ended it): the work is NOT finished. The supervisor does not restart (an
                 operator's stop or a deliberate time box must not be fought) and exits 75. Run it again to continue.
               - run_end missing or unreadable: not verified as done; the supervisor exits 76 and does not restart.
    87       the toks-collapse guard (``--toks-collapse-exit``): NOT restarted, because a person has to look at the
             machine first. The supervisor stops and exits 87.
    2        refused arguments / usage error: not restarted (a restart would be refused the same way). Exits 2.
    other    a crash, OOM kill, nonfinite abort, a signal death: restarted after an exponential backoff of 30 s, 60 s,
             120 s ... capped at 15 min (``--backoff-initial`` / ``--backoff-max``). The streak resets after a child
             ran for ``--healthy-seconds`` (default 1 h) before failing.
Restarts are capped at ``--max-restarts`` (default 6) within any rolling 24 h; when the cap is hit the supervisor
stops with a message and exits 70. Before each restart the free space on the state directory's drive must be at
least ``--min-free-gb`` (default: twice the size of the newest state file there; ``--state-path`` of the child
command is honoured); below it the supervisor stops and exits 71. A second supervisor on the same out dir is
refused with exit 72 (``supervisor.lock`` holds the pid; a lock of a dead pid is replaced). A child that exits 1 because
of a refused-but-not-argparse argument (many checks raise ValueError) is indistinguishable from a crash, so it burns
restarts until the cap stops it.

Every launch, the first included, runs the command with ``--resume-state auto`` (any ``--resume-state`` in it is
replaced): into an out dir that holds states it resumes, into an empty one it starts fresh. ``--new-run`` is removed
from the command whenever the out dir already holds state files, so a stored command can never silently start a
new trajectory from step 0 after a reboot or restart (the event ``new_run_stripped`` is logged).

Ctrl+C, Ctrl+Break or SIGTERM to the supervisor forwards a graceful stop to the child (CTRL_BREAK_EVENT on Windows,
SIGTERM elsewhere; train_lm saves a state on both), waits up to ``--grace-seconds`` (default 600) for it to finish,
then terminates it and exits 130 WITHOUT restarting. The child is started in its own process group on Windows so the
console's Ctrl+C reaches only the supervisor, which then forwards it once. On Windows the child also lives in a job
object that kills it when the supervisor dies for any reason, so no orphan trainer keeps the GPU.

The child's stderr is passed through and its last 20 lines are copied into the ``child_exit`` log event when it exits
non-zero. Every event is appended as one JSON line to ``<out dir>.supervisor.jsonl`` (next to the out dir, so a fresh
out dir is not touched), or to ``--log``; a log write that fails (full disk) is reported on the console and does not
stop the run. Events: supervisor_start, child_start, child_exit, restart_scheduled, stop_requested, done, stopped,
give_up.

Reboot resume (Task Scheduler at logon) is the owner's choice and nothing here creates a task. ``schtasks /Create``
without /XML cannot lift Task Scheduler's default 72 h run limit and has no working directory, so generate a task
definition with ``orrery/supervise_task_xml.py`` (ExecutionTimeLimit PT0S, WorkingDirectory = the repo root, one
instance at a time, logon trigger, ``--resume-state auto`` in the command) and register that:

    python -m orrery.supervise_task_xml --output TASK.xml -- PYTHON -m orrery.train_lm --out RUN_DIR ...
    schtasks /Create /TN "OrreryTrain1B" /XML TASK.xml
    (or, in PowerShell: Register-ScheduledTask -TaskName OrreryTrain1B -Xml (Get-Content TASK.xml -Raw))

Remove it with ``schtasks /Delete /TN "OrreryTrain1B" /F``. A logon start then continues the run from its last state
(or starts it fresh when none exists), because every launch resumes with ``--resume-state auto``.
"""
from __future__ import annotations

import argparse
import collections
import datetime as _dt
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Sequence

EXIT_DONE = 0
EXIT_USAGE = 2
EXIT_TOKS_COLLAPSE = 87
EXIT_RESTART_CAP = 70
EXIT_DISK_LOW = 71
EXIT_LOCKED = 72
EXIT_STOPPED_EARLY = 75
EXIT_UNVERIFIED_DONE = 76
EXIT_INTERRUPTED = 130

NO_RESTART_CODES = {EXIT_DONE, EXIT_USAGE, EXIT_TOKS_COLLAPSE}
WINDOW_SECONDS = 24 * 3600.0
DEFAULT_BACKOFF_INITIAL = 30.0
DEFAULT_BACKOFF_MAX = 900.0
DEFAULT_MAX_RESTARTS = 6
DEFAULT_GRACE_SECONDS = 600.0
DEFAULT_HEALTHY_SECONDS = 3600.0
STATE_TAIL_LINES = 20
LOCK_NAME = "supervisor.lock"


def backoff_delay(streak: int, initial: float = DEFAULT_BACKOFF_INITIAL, maximum: float = DEFAULT_BACKOFF_MAX) -> float:
    """Delay before restart number ``streak`` (0-based) of the current failure streak: initial * 2**streak, capped."""
    return float(min(maximum, initial * (2 ** min(max(0, streak), 60))))


def out_dir_from_command(cmd: Sequence[str]) -> Path | None:
    """The value of ``--out`` (``--out X`` or ``--out=X``) in a train_lm command, or None."""
    for i, tok in enumerate(cmd):
        if tok == "--out" and i + 1 < len(cmd):
            return Path(cmd[i + 1])
        if tok.startswith("--out="):
            return Path(tok[len("--out="):])
    return None


def _flag_value(cmd: Sequence[str], flag: str) -> str | None:
    for i, tok in enumerate(cmd):
        if tok == flag and i + 1 < len(cmd):
            return cmd[i + 1]
        if tok.startswith(flag + "="):
            return tok[len(flag) + 1:]
    return None


def state_path_from_command(cmd: Sequence[str], out_dir: Path) -> Path:
    """The child's ``--state-path`` when given, else ``<out dir>/training_state.pt`` (train_lm's default)."""
    given = _flag_value(cmd, "--state-path")
    return Path(given) if given is not None else out_dir / "training_state.pt"


def metrics_path_from_command(cmd: Sequence[str], out_dir: Path) -> Path:
    given = _flag_value(cmd, "--metrics-jsonl")
    return Path(given) if given is not None else out_dir / "metrics.jsonl"


def restart_command(cmd: Sequence[str]) -> list[str]:
    """``cmd`` with any ``--resume-state`` removed and ``--resume-state auto`` appended."""
    out: list[str] = []
    skip = False
    for tok in cmd:
        if skip:
            skip = False
            continue
        if tok == "--resume-state":
            skip = True
            continue
        if tok.startswith("--resume-state="):
            continue
        out.append(tok)
    return [*out, "--resume-state", "auto"]


def has_state_artifacts(state_path: Path) -> bool:
    """Whether the state directory already holds training states (train_lm's own definition; imported lazily)."""
    from orrery.checkpointing import existing_state_artifacts

    return bool(existing_state_artifacts(state_path))


def launch_command(cmd: Sequence[str], state_path: Path) -> tuple[list[str], bool]:
    """The command for one launch: ``--resume-state auto``, and no ``--new-run`` when states already exist.

    Returns (command, new_run_stripped)."""
    out = restart_command(cmd)
    stripped = False
    if "--new-run" in out and has_state_artifacts(state_path):
        out = [t for t in out if t != "--new-run"]
        stripped = True
    return out, stripped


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
        if isinstance(rec, dict) and rec.get("event") == "run_end":
            found = rec
    return found


def _file_size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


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


def acquire_lock(lock_path: Path) -> int | None:
    """Create ``lock_path`` holding this pid. Returns None when acquired, else the pid of the live holder.

    A lock whose pid is not running is replaced. Stdlib plus checkpointing's pid-liveness probe."""
    from orrery.checkpointing import _pid_alive

    lock_path.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(3):
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                holder = int(lock_path.read_text(encoding="utf-8").strip())
            except (OSError, ValueError):
                holder = 0
            if holder > 0 and holder != os.getpid() and _pid_alive(holder):
                return holder
            try:
                lock_path.unlink()
            except OSError:
                pass
            continue
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(str(os.getpid()))
        return None
    return -1


def release_lock(lock_path: Path) -> None:
    try:
        if lock_path.read_text(encoding="utf-8").strip() == str(os.getpid()):
            lock_path.unlink()
    except OSError:
        pass


def _send_graceful(proc: subprocess.Popen) -> None:
    try:
        if os.name == "nt":
            os.kill(proc.pid, signal.CTRL_BREAK_EVENT)  # type: ignore[attr-defined]
        else:
            proc.send_signal(signal.SIGTERM)
    except (OSError, ValueError):
        pass  # already gone


class Supervisor:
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
    ) -> None:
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
        self.state_path = state_path if state_path is not None else state_path_from_command(self.cmd, out_dir)
        self.metrics_path = metrics_path if metrics_path is not None else metrics_path_from_command(self.cmd, out_dir)
        self.lock_path = out_dir / LOCK_NAME
        self.use_job_object = use_job_object
        self.job: KillOnCloseJob | None = None
        self.stop = threading.Event()
        self.restart_times: collections.deque[float] = collections.deque()
        self.stderr_tail: collections.deque[str] = collections.deque(maxlen=STATE_TAIL_LINES)

    # -- logging -----------------------------------------------------------------------------------------------
    def log(self, event: str, **fields) -> None:
        rec = {"ts": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"), "event": event, **fields}
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(rec, sort_keys=True) + "\n")
        except OSError as exc:  # a full disk must not take the trainer's supervisor down
            print(f"[supervisor] WARNING: could not write {self.log_path}: {exc}", flush=True)
        try:
            print(f"[supervisor] {event} {json.dumps(fields, sort_keys=True)}", flush=True)
        except OSError:
            pass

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
        while True:
            try:
                code = int(proc.wait(timeout=0.5))
                if tee is not None:
                    tee.join(timeout=5)
                return code, self.stop.is_set()
            except subprocess.TimeoutExpired:
                pass
            if self.stop.is_set():
                now = time.monotonic()
                if not stop_forwarded:
                    stop_forwarded = True
                    deadline = now + self.grace_seconds
                    self.log("stop_requested", pid=proc.pid, grace_seconds=self.grace_seconds)
                    _send_graceful(proc)
                elif now >= deadline and not killed:
                    killed = True
                    self.log("grace_expired", pid=proc.pid)
                    proc.terminate()
                    deadline = now + 30.0
                elif now >= deadline and killed:
                    proc.kill()

    # -- main loop ---------------------------------------------------------------------------------------------
    def run(self) -> int:
        holder = acquire_lock(self.lock_path)
        if holder is not None:
            self.log("stopped", reason=f"another supervisor (pid {holder}) holds {self.lock_path}", lock=str(self.lock_path))
            return EXIT_LOCKED
        if self.use_job_object:
            self.job = KillOnCloseJob()
        try:
            return self._loop()
        finally:
            if self.job is not None:
                self.job.close()
            release_lock(self.lock_path)

    def _loop(self) -> int:
        self.log("supervisor_start", argv=self.cmd, out_dir=str(self.out_dir), max_restarts=self.max_restarts)
        streak = 0
        attempt = 0
        while True:
            attempt += 1
            cmd, stripped = launch_command(self.cmd, self.state_path)
            if stripped:
                self.log("new_run_stripped", reason="the state directory already holds training states; --new-run removed")
            metrics_offset = _file_size(self.metrics_path)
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

            state_root = self.state_path.parent
            need = (
                self.min_free_bytes
                if self.min_free_bytes is not None
                else 2 * latest_state_size(state_root, self.state_path.name)
            )
            free = free_bytes(state_root)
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
    )
    p.add_argument("--out-dir", type=Path, default=None, help="The run's out dir (default: --out of the child command)")
    p.add_argument("--log", type=Path, default=None, help="Supervisor log (default: <out dir>.supervisor.jsonl)")
    p.add_argument("--max-restarts", type=int, default=DEFAULT_MAX_RESTARTS, help="Restarts allowed per rolling 24 h")
    p.add_argument("--backoff-initial", type=float, default=DEFAULT_BACKOFF_INITIAL, help="First backoff in seconds")
    p.add_argument("--backoff-max", type=float, default=DEFAULT_BACKOFF_MAX, help="Backoff cap in seconds")
    p.add_argument("--min-free-gb", type=float, default=None, help="Free GiB required to restart (default: 2x the newest state file)")
    p.add_argument("--grace-seconds", type=float, default=DEFAULT_GRACE_SECONDS, help="How long a stopped child may take to save")
    p.add_argument("--healthy-seconds", type=float, default=DEFAULT_HEALTHY_SECONDS, help="A child that ran this long resets the backoff streak")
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
    )
    sup.install_signal_handlers()
    return sup.run()


if __name__ == "__main__":
    sys.exit(main())
