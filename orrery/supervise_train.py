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
    0        finished: the supervisor stops and exits 0.
    87       the toks-collapse guard (``--toks-collapse-exit``): NOT restarted, because a person has to look at the
             machine first. The supervisor stops and exits 87.
    2        refused arguments / usage error: not restarted (a restart would be refused the same way). Exits 2.
    other    a crash, OOM kill, nonfinite abort, a signal death: restarted after an exponential backoff of 30 s, 60 s,
             120 s ... capped at 15 min (``--backoff-initial`` / ``--backoff-max``). The streak resets after a child
             ran for ``--healthy-seconds`` (default 1 h) before failing.
Restarts are capped at ``--max-restarts`` (default 6) within any rolling 24 h; when the cap is hit the supervisor
stops with a message and exits 70. Before each restart the free space on the out dir's drive must be at least
``--min-free-gb`` (default: twice the size of the newest state file found under the out dir); below it the supervisor
stops and exits 71. A child that exits 1 because of a refused-but-not-argparse argument (many checks raise
ValueError) is indistinguishable from a crash, so it burns restarts until the cap stops it.

Ctrl+C, Ctrl+Break or SIGTERM to the supervisor forwards a graceful stop to the child (CTRL_BREAK_EVENT on Windows,
SIGTERM elsewhere; train_lm saves a state on both), waits up to ``--grace-seconds`` (default 600) for it to finish,
then terminates it and exits 130 WITHOUT restarting. The child is started in its own process group on Windows so the
console's Ctrl+C reaches only the supervisor, which then forwards it once.

Every event is appended as one JSON line to ``<out dir>.supervisor.jsonl`` (next to the out dir, so a fresh out dir is
not touched), or to ``--log``: supervisor_start, child_start, child_exit, restart_scheduled, stop_requested, done,
stopped (collapse / usage), give_up.

Reboot resume (Task Scheduler at logon) is the owner's choice and nothing here creates a task. A command the owner
could run once from an elevated or normal prompt (replace PYTHON and RUN_DIR with full paths; the quotes inside /TR are escaped):

    schtasks /Create /TN "OrreryTrain1B" /SC ONLOGON /RL LIMITED /F /TR "\\"PYTHON\\" -m orrery.supervise_train --max-restarts 6 -- \\"PYTHON\\" -m orrery.train_lm --out RUN_DIR ..."

Remove it with ``schtasks /Delete /TN "OrreryTrain1B" /F``. Because the supervisor always resumes with
``--resume-state auto``, a logon start continues the run from its last state, or starts it fresh when none exists.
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
EXIT_INTERRUPTED = 130

NO_RESTART_CODES = {EXIT_DONE, EXIT_USAGE, EXIT_TOKS_COLLAPSE}
WINDOW_SECONDS = 24 * 3600.0
DEFAULT_BACKOFF_INITIAL = 30.0
DEFAULT_BACKOFF_MAX = 900.0
DEFAULT_MAX_RESTARTS = 6
DEFAULT_GRACE_SECONDS = 600.0
DEFAULT_HEALTHY_SECONDS = 3600.0
STATE_NAME_PATTERNS = ("training_state.pt", "state.step*.pt", "state.*.pt")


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


def latest_state_size(out_dir: Path) -> int:
    """Bytes of the most recently written state file under ``out_dir`` (0 when there is none)."""
    best: tuple[float, int] | None = None
    if not out_dir.is_dir():
        return 0
    for pattern in STATE_NAME_PATTERNS:
        for p in list(out_dir.glob(pattern)) + list(out_dir.glob(f"runs/*/{pattern}")):
            try:
                st = p.stat()
            except OSError:
                continue
            if best is None or st.st_mtime > best[0]:
                best = (st.st_mtime, st.st_size)
    return best[1] if best is not None else 0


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
    kwargs: dict = {}
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    return subprocess.Popen(list(cmd), **kwargs)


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
        self.stop = threading.Event()
        self.restart_times: collections.deque[float] = collections.deque()

    # -- logging -----------------------------------------------------------------------------------------------
    def log(self, event: str, **fields) -> None:
        rec = {"ts": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"), "event": event, **fields}
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")
        print(f"[supervisor] {event} {json.dumps(fields, sort_keys=True)}", flush=True)

    # -- one child ---------------------------------------------------------------------------------------------
    def _run_child(self, cmd: Sequence[str]) -> tuple[int, bool]:
        """Run one child to its end. Returns (exit code, True when a stop was requested while it ran)."""
        proc = self._spawn(cmd)
        self.log("child_start", pid=proc.pid, argv=list(cmd))
        stop_forwarded = False
        deadline = 0.0
        killed = False
        while True:
            try:
                return int(proc.wait(timeout=0.5)), self.stop.is_set()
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
        self.log("supervisor_start", argv=self.cmd, out_dir=str(self.out_dir), max_restarts=self.max_restarts)
        cmd = list(self.cmd)
        streak = 0
        attempt = 0
        while True:
            attempt += 1
            started = time.monotonic()
            code, stopped = self._run_child(cmd)
            ran = time.monotonic() - started
            self.log("child_exit", attempt=attempt, code=code, runtime_seconds=round(ran, 1))
            if stopped:
                self.log("stopped", reason="supervisor interrupted", child_code=code)
                return EXIT_INTERRUPTED
            if code == EXIT_DONE:
                self.log("done", attempts=attempt)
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

            need = self.min_free_bytes if self.min_free_bytes is not None else 2 * latest_state_size(self.out_dir)
            free = free_bytes(self.out_dir)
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
            cmd = restart_command(self.cmd)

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
    )
    sup.install_signal_handlers()
    return sup.run()


if __name__ == "__main__":
    sys.exit(main())
