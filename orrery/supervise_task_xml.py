#!/usr/bin/env python
"""Write a Windows Task Scheduler definition that keeps ``orrery.supervise_train`` running across logons.

This only PRINTS or WRITES the XML; it never creates or registers a task. Why XML and not a bare
``schtasks /Create /TR``: that form cannot lift Task Scheduler's default 72 h ExecutionTimeLimit (a 45-day run would
be killed on day 3) and has no working directory (``python -m orrery...`` would start in System32 and fail with
"No module named orrery"). The generated task has:

  - ExecutionTimeLimit PT0S (no limit), MultipleInstancesPolicy IgnoreNew (one supervisor at a time),
    no stop on battery, StartWhenAvailable;
  - a logon trigger for ONE user (default: the current user, DOMAIN\\NAME from the environment; ``--any-user`` drops
    the restriction); the task runs only at logon, and a supervisor that crashes is not restarted until the next
    logon (no RestartOnFailure: the supervisor's deliberate stops, such as 87 or 75, would be relaunched too);
  - Priority 5 (normal; 7 is below-normal and would starve the trainer during builds);
  - one action: PYTHON -m orrery.supervise_train [options] -- <your train command, stored verbatim>, with
    WorkingDirectory set to the repository root (the folder that contains the ``orrery`` package; override with
    ``--working-dir``).

The task always resumes: the supervisor adds ``--resume-state latest`` to every launch, so a logon start continues what
the run's ``latest.json`` names and never starts a run (with nothing to resume, train_lm refuses and the supervisor exits
78). The train command must therefore not contain ``--resume-state`` or ``--new-run``, and the supervisor options must
not contain the one-shots ``--start-fresh`` / ``--start-from``: both are refused (exit 2). Start the run first,
interactively, with ``python -m orrery.supervise_train --start-fresh -- <train command>``; after a rollback with
``--start-from X``, wait for the supervisor's ``oneshot_confirmed`` event before relying on the task.

Usage (PowerShell or cmd), then register it yourself if you want it:

    python -m orrery.supervise_task_xml --output TASK.xml --max-restarts 6 -- PYTHON -m orrery.train_lm --out RUN_DIR ...
    schtasks /Create /TN "OrreryTrain1B" /XML TASK.xml
    Register-ScheduledTask -TaskName OrreryTrain1B -Xml (Get-Content TASK.xml -Raw)      # the PowerShell form

Without ``--output`` the XML goes to stdout. The file is UTF-16 (what Task Scheduler writes and reads).
Delete the task with ``schtasks /Delete /TN "OrreryTrain1B" /F``. Standard library only.
"""
from __future__ import annotations

import argparse
import getpass
import os
import subprocess
import sys
from pathlib import Path
from typing import Sequence
from xml.sax.saxutils import escape

from orrery.supervise_train import (
    FORBIDDEN_FLAGS_MESSAGE,
    WATCHED_FLAGS_MESSAGE,
    forbidden_child_flags,
    watched_flag_errors,
)

NAMESPACE = "http://schemas.microsoft.com/windows/2004/02/mit/task"


def task_command(train_cmd: Sequence[str]) -> list[str]:
    """The stored train command, unchanged. ValueError when it sets ``--resume-state`` or ``--new-run``, or abbreviates
    or repeats a watched path flag (the supervisor adds ``--resume-state latest`` itself, so a logon start can only
    continue a run)."""
    bad = forbidden_child_flags(train_cmd)
    if bad:
        raise ValueError(f"the train command contains {' '.join(bad)}: {FORBIDDEN_FLAGS_MESSAGE}")
    bad_watched = watched_flag_errors(train_cmd)
    if bad_watched:
        raise ValueError(
            f"the train command has ambiguous watched flags ({', '.join(bad_watched)}): {WATCHED_FLAGS_MESSAGE}"
        )
    return list(train_cmd)


def build_task_xml(
    train_cmd: Sequence[str],
    *,
    python: str,
    working_dir: str,
    supervisor_args: Sequence[str] = (),
    user: str | None = None,
    description: str = "Orrery training run under orrery.supervise_train (always resumes with --resume-state latest; never starts a run)",
) -> str:
    if not train_cmd:
        raise ValueError("give the training command after '--'")
    oneshots = [a for a in supervisor_args if a.startswith("--start")]
    if oneshots:
        raise ValueError(
            f"supervisor options {' '.join(oneshots)} are one-shots for an interactive start; a logon task must only "
            "resume (start the run with `python -m orrery.supervise_train --start-fresh -- ...` first)"
        )
    arguments = subprocess.list2cmdline(
        ["-m", "orrery.supervise_train", *supervisor_args, "--", *task_command(train_cmd)]
    )
    user_xml = f"<UserId>{escape(user)}</UserId>" if user else ""
    return (
        '<?xml version="1.0" encoding="UTF-16"?>\n'
        f'<Task version="1.2" xmlns="{NAMESPACE}">\n'
        f"  <RegistrationInfo><Description>{escape(description)}</Description></RegistrationInfo>\n"
        f"  <Triggers><LogonTrigger><Enabled>true</Enabled>{user_xml}</LogonTrigger></Triggers>\n"
        '  <Principals><Principal id="Author"><LogonType>InteractiveToken</LogonType>'
        "<RunLevel>LeastPrivilege</RunLevel></Principal></Principals>\n"
        "  <Settings>\n"
        "    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>\n"
        "    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>\n"
        "    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>\n"
        "    <AllowHardTerminate>true</AllowHardTerminate>\n"
        "    <StartWhenAvailable>true</StartWhenAvailable>\n"
        "    <RunOnlyIfNetworkAvailable>false</RunOnlyIfNetworkAvailable>\n"
        "    <AllowStartOnDemand>true</AllowStartOnDemand>\n"
        "    <Enabled>true</Enabled>\n"
        "    <Hidden>false</Hidden>\n"
        "    <RunOnlyIfIdle>false</RunOnlyIfIdle>\n"
        "    <WakeToRun>false</WakeToRun>\n"
        "    <ExecutionTimeLimit>PT0S</ExecutionTimeLimit>\n"
        "    <Priority>5</Priority>\n"
        "  </Settings>\n"
        '  <Actions Context="Author">\n'
        "    <Exec>\n"
        f"      <Command>{escape(python)}</Command>\n"
        f"      <Arguments>{escape(arguments)}</Arguments>\n"
        f"      <WorkingDirectory>{escape(working_dir)}</WorkingDirectory>\n"
        "    </Exec>\n"
        "  </Actions>\n"
        "</Task>\n"
    )


def current_user() -> str:
    """``DOMAIN\\NAME`` of the user running this script (the environment's USERDOMAIN/USERNAME, else getpass)."""
    name = os.environ.get("USERNAME") or getpass.getuser()
    domain = os.environ.get("USERDOMAIN")
    return f"{domain}\\{name}" if domain else name


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Print or write a Task Scheduler XML for orrery.supervise_train.")
    p.add_argument("--output", type=Path, default=None, help="Write the XML here (UTF-16); default: print it")
    p.add_argument("--python", default=sys.executable, help="Python executable the task runs (default: this one)")
    p.add_argument("--working-dir", default=str(Path(__file__).resolve().parents[1]), help="Default: the repository root")
    p.add_argument("--user", default=None, help="Logon trigger for this user (default: the current user, DOMAIN\\NAME)")
    p.add_argument("--any-user", action="store_true", help="Trigger at any user's logon")
    p.add_argument("--max-restarts", type=int, default=None)
    p.add_argument("--supervisor-arg", action="append", default=[], help="Extra supervise_train argument (repeatable)")
    p.add_argument("child", nargs=argparse.REMAINDER, help="'--' then the training command")
    args = p.parse_args(argv)
    child = list(args.child)
    if child and child[0] == "--":
        child = child[1:]
    if not child:
        p.error("give the training command after '--'")
    sup_args = list(args.supervisor_arg)
    if args.max_restarts is not None:
        sup_args = ["--max-restarts", str(args.max_restarts), *sup_args]
    try:
        xml = build_task_xml(child, python=args.python, working_dir=args.working_dir, supervisor_args=sup_args, user=None if args.any_user else (args.user or current_user()))
    except ValueError as exc:
        p.error(str(exc))
    if args.output is not None:
        args.output.write_bytes(xml.encode("utf-16"))  # BOM + UTF-16LE, as Task Scheduler expects
    else:
        sys.stdout.write(xml)
    return 0


if __name__ == "__main__":
    sys.exit(main())
