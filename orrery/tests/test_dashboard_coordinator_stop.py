"""select_coordinator_pids must pick only this run's trainer processes, never viewers or relays."""
from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
OPS_ROOT = REPO_ROOT / "orrery-zero" / "ops"

RUN = r"D:\OrreryRuns\orrery-1b-optb-stage1-2gpu"
OTHER = r"D:\OrreryRuns\orrery-300m-other"
PY = r"C:\venv\Scripts\python.exe"
SELF_PID = 4000

PROCS: list[tuple[int, str, str]] = [
    (100, "powershell.exe", rf'powershell.exe -NoProfile -File "{RUN}\launch_coordinator.ps1"'),
    (101, "python.exe", rf"{PY} -m orrery.train_lm --run-dir {RUN} --max-steps 100000"),
    (SELF_PID, "python.exe", rf"{PY} orrery-zero\ops\dashboard\server.py --run-dir {RUN}"),
    (200, "python.exe", rf"{PY} {RUN}\neural_map\server.py --run-dir {RUN}"),
    (201, "python.exe", rf"{PY} orrery-zero\ops\dashboard\server.py --run-dir {RUN} --port 8765"),
    (202, "python.exe", rf"{PY} orrery-zero\ops\relay_watch.py --run-dir {RUN}"),
    (203, "python.exe", rf"{PY} {RUN}\cloud_relay\chain_relay_bursts.py"),
    (204, "python.exe", rf"{PY} {RUN}\cloud_relay\resume_chain_after_burst.py"),
    (205, "python.exe", rf"{PY} -m pytest -q orrery/tests -k {RUN.split(chr(92))[-1]}"),
    (206, "python.exe", rf"{PY} orrery-zero\ops\checkpoint_pipeline.py --run-dir {RUN}"),
    (207, "python.exe", rf"{PY} -m orrery.train_lm --run-dir {OTHER} --max-steps 10"),
    (208, "powershell.exe", rf'powershell.exe -File "{OTHER}\launch_coordinator.ps1"'),
    (209, "notepad.exe", rf"notepad.exe {RUN}\launch_coordinator.ps1"),
]


def _load():
    spec = importlib.util.spec_from_file_location("ops_dashboard_server_stop", str(OPS_ROOT / "dashboard" / "server.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ops_dashboard_server_stop"] = mod
    spec.loader.exec_module(mod)
    return mod


def _old_pids(procs: list[tuple[int, str, str]]) -> list[int]:
    """The previous hard-coded PowerShell filter, reproduced in Python for the RED comparison."""
    return [
        pid for pid, name, cmd in procs
        if re.search("python|powershell", name)
        and re.search("orrery-1b-optb-stage1-2gpu|launch_coordinator", cmd)
        and not re.search("orrery-dashboard", cmd)
    ]


def test_selects_only_this_runs_coordinator_and_trainer() -> None:
    mod = _load()
    assert mod.select_coordinator_pids(PROCS, Path(RUN), SELF_PID) == [100, 101]


def test_slash_style_and_case_insensitive() -> None:
    mod = _load()
    procs = [(1, "python.exe", "python -m orrery.train_lm --run-dir d:/orreryruns/ORRERY-1b-optb-stage1-2gpu")]
    assert mod.select_coordinator_pids(procs, Path(RUN), 9) == [1]
    assert mod.select_coordinator_pids(procs, Path(OTHER), 9) == []


def test_never_selects_self_pid() -> None:
    mod = _load()
    procs = [(SELF_PID, "python.exe", rf"{PY} -m orrery.train_lm --run-dir {RUN}")]
    assert mod.select_coordinator_pids(procs, Path(RUN), SELF_PID) == []


def test_old_filter_would_have_killed_the_viewers() -> None:
    """RED evidence: the removed regex selected the Command Center, Neural Map, relay and supervisor."""
    old = set(_old_pids(PROCS))
    assert {SELF_PID, 200, 202, 203, 204, 205, 206} <= old
    assert 208 in old  # a different run's launcher
