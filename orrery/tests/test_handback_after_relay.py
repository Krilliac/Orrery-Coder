"""orrery-zero/ops/handback_after_relay.py: the unattended cloud->local hand-back wrapper, on fixture run directories.

CPU only, micro model. Hugging Face, the process list, SSH and process launches are replaced by fakes; the converter
and the CPU resume check run for real as subprocesses. Nothing outside pytest's tmp directories is written.
"""
from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from orrery import handback_cloud_to_local as hb
from orrery.tests.test_cloud_handback import _micro_preset, _relay_dir, world  # noqa: F401  (fixtures)

REPO_ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("ops_handback_after_relay", REPO_ROOT / "orrery-zero" / "ops" / "handback_after_relay.py")
assert _spec is not None and _spec.loader is not None
har = importlib.util.module_from_spec(_spec)
sys.modules["ops_handback_after_relay"] = har
_spec.loader.exec_module(har)

JOB = "job-burst-2"
REVISION = "0123456789abcdef0123456789abcdef01234567"


def _done_chain() -> list[dict[str, Any]]:
    return [
        {"event": "launching_burst", "burst": 1, "prev_step": 0, "execute": True},
        {"event": "job_submitted", "burst": 1, "job_id": "job-burst-1"},
        {"event": "job_terminal", "burst": 1, "job_id": "job-burst-1", "stage": "COMPLETED"},
        {"event": "burst_verified", "burst": 1, "job_id": "job-burst-1", "prev_step": 0, "new_step": 3},
        {"event": "launching_burst", "burst": 2, "prev_step": 3, "execute": True},
        {"event": "job_submitted", "burst": 2, "job_id": JOB},
        {"event": "job_terminal", "burst": 2, "job_id": JOB, "stage": "COMPLETED"},
        {"event": "burst_verified", "burst": 2, "job_id": JOB, "prev_step": 3, "new_step": 6},
        {"event": "chain_complete", "end_burst": 2},
    ]


def _run_dir(world: dict[str, Any], name: str, *, chain: list[dict[str, Any]] | None = None, coord_repo: Path = REPO_ROOT,
             data_dir: Path | None = None, extra_child: tuple[str, ...] = ()) -> Path:
    run = _relay_dir(world, name, chain=_done_chain() if chain is None else chain)
    relay = run / "cloud_relay"
    (relay / "active_relay.json").write_text(json.dumps({
        "checkpoint_repo": "test-owner/test-ckpt", "hf_namespace": "test-owner", "tokens_per_step": 64,
        "job_id": JOB, "burst_index": 2,
    }), encoding="utf-8")
    child = world["coord_argv"](run, *extra_child)
    items = ",\n".join(f"    '{a}'" for a in child)
    (run / "launch_coordinator.ps1").write_text(
        "\ufeff# fixture\n$ErrorActionPreference = 'Stop'\n"
        f"$Py     = '{sys.executable}'\n$Repo   = '{coord_repo}'\n$Data   = '{data_dir or world['data_local']}'\n"
        f"$Tok    = '{world['tok']}'\n$OutDir = '{run}'\n$env:CUDA_VISIBLE_DEVICES = '-1'\n"
        f"$childArgs = @(\n    '--',\n    $Py, '-u', '-m', 'orrery.train_lm',\n{items}\n)\n", encoding="utf-8")
    (run / "launch_node1_worker.ps1").write_text(
        "# Node1 worker fixture\n$Py   = 'C:\\node1\\python.exe'\n$Code = 'C:\\node1\\code'\n$Out  = 'C:/node1/out'\n"
        "Set-Location -LiteralPath $Code\n& $Py -u -m orrery.train_lm --diloco-role worker\n", encoding="utf-8")
    return run


class _FakeProc:
    def __init__(self, cmd: list[str], on_start: Any = None) -> None:
        self.cmd = cmd
        self.pid = 4242
        if on_start is not None:
            on_start(cmd)

    def poll(self) -> None:
        return None


@pytest.fixture
def fakes(world, monkeypatch):
    """Fake HF (pointer + state), an empty process list, no sleeping; records launches."""
    cloud = world["cloud_state"]
    header = hb.read_state_header(cloud)
    state = {
        "pointer": {"step": 6, "path": "state/step_000006/training_state.pt", "sha256": har.sha256_file(cloud),
                    "size_bytes": cloud.stat().st_size, "run_id": header["extra"]["run_id"]},
        "stage": "COMPLETED",
        "processes": [],
        "launched": [],
        "ssh_probe": None,
        "corrupt_download": False,
        "revision": REVISION,
        "cim_scripts": [],
        "cim_result": {"rv": 0, "pid": 4711},
        "worker_joins": True,
        "trainer_cmds": [],
        "probe_scripts": [],
        "run": None,
        "cloud": cloud,
    }

    def use_cloud(path):
        h = hb.read_state_header(path)
        state["cloud"] = path
        state["pointer"].update(sha256=har.sha256_file(path), size_bytes=path.stat().st_size, run_id=h["extra"]["run_id"],
                                step=int(h["step"]), path=f"state/step_{int(h['step']):06d}/training_state.pt")

    state["use_cloud"] = use_cloud

    def hf_download(repo_id, filename, local_dir, *, revision, force=False):
        assert repo_id == "test-owner/test-ckpt" and revision == REVISION
        dest = Path(local_dir) / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        if filename == "latest.json":
            dest.write_text(json.dumps(state["pointer"]), encoding="utf-8")
        else:
            shutil.copyfile(state["cloud"], dest)
            if state["corrupt_download"]:
                with dest.open("r+b") as fh:
                    fh.seek(100)
                    fh.write(b"\x00\x01\x02")
        return dest

    def inspect_job(job_id, namespace):
        assert (job_id, namespace) == (JOB, "test-owner")
        return SimpleNamespace(status=SimpleNamespace(stage=state["stage"]))

    def launch_detached(cmd, *, cwd, log_path):
        state["launched"].append(list(cmd))
        if cmd[0].lower().startswith("powershell") and cmd[-1].endswith("launch_coordinator.ps1"):
            receipt = json.loads(next(Path(cwd, "runs").glob(f"*/{hb.HANDBACK_RECEIPT_NAME}")).read_text(encoding="utf-8"))
            with Path(cwd, "metrics.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"event": "resume_schedule", "position": receipt["tokens"]["global_tokens_seen"]}) + "\n")
                fh.write(json.dumps({"event": "train", "step": receipt["step_mapping"]["new_step"] + 1, "lr_mult": 0.8}) + "\n")
        return _FakeProc(cmd)

    def ssh_run(host, script, *, timeout=60.0):
        if state["ssh_probe"] is None:
            raise AssertionError("unexpected SSH call")
        state["probe_scripts"].append(script)
        return 0, json.dumps(state["ssh_probe"])

    def ssh_stdin(host, script, *, timeout=120.0):
        state["cim_scripts"].append(script)
        result = state["cim_result"]
        if result.get("rv") == 0 and state["worker_joins"]:
            run = state["run"]
            with (run / "metrics.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"event": "diloco_sync", "step": 99, "remote_participated": True,
                                     "remote_worker_id": "node1", "remote_tokens": 64}) + "\n")
        return 0, json.dumps(result)

    def run_trainer_check(cmd, *, env, log_path, timeout):
        """In process (the micro preset is patched here, not in a subprocess); the same arguments train_lm gets."""
        from orrery import train_lm

        state["trainer_cmds"].append(list(cmd))
        assert env["PYTHONPATH"] and env["CUDA_VISIBLE_DEVICES"] == "-1"
        with Path(log_path).open("a", encoding="utf-8") as fh:
            try:
                out = train_lm.main(cmd[cmd.index("orrery.train_lm") + 1:])
            except Exception as exc:  # a refused resume: like a non-zero exit
                fh.write(f"{type(exc).__name__}: {exc}\n")
                return 1
            fh.write(f"RESUME_CHECK_OK {json.dumps(out)}\n")
        return 0

    monkeypatch.setattr(har, "hf_download", hf_download)
    monkeypatch.setattr(har, "hf_api", lambda: SimpleNamespace(
        inspect_job=inspect_job, model_info=lambda repo_id: SimpleNamespace(sha=state["revision"])))
    monkeypatch.setattr(har, "list_processes", lambda: list(state["processes"]))
    monkeypatch.setattr(har, "launch_detached", launch_detached)
    monkeypatch.setattr(har, "ssh_run", ssh_run)
    monkeypatch.setattr(har, "ssh_stdin", ssh_stdin)
    monkeypatch.setattr(har, "run_trainer_check", run_trainer_check)
    monkeypatch.setattr(har, "sleep", lambda s: None)
    return state


def _events(run: Path) -> list[dict[str, Any]]:
    return har.read_jsonl(run / har.DEFAULT_EVENTS_LOG)


def _names(run: Path) -> list[str]:
    return [e["event"] for e in _events(run)]


# ----------------------------------------------------------------------------------------------------------------


def test_chain_status_classifies_the_chain_log():
    assert har.chain_status(_done_chain())["state"] == "done"
    done = har.chain_status(_done_chain())
    assert (done["burst"], done["job_id"], done["new_step"]) == (2, JOB, 6)
    assert har.chain_status(_done_chain()[:-1])["state"] == "running"  # verified, chain not finished
    assert har.chain_status(_done_chain()[:6])["state"] == "running"
    budget = _done_chain()[:-1] + [{"event": "budget_complete", "burst": 3}]
    assert har.chain_status(budget)["state"] == "done"
    assert har.chain_status(_done_chain() + [{"event": "abort", "reason": "x"}])["state"] == "failed"
    failed = _done_chain()[:6] + [{"event": "job_terminal", "burst": 2, "stage": "ERROR"}]
    assert har.chain_status(failed)["state"] == "failed"
    stuck = _done_chain()[:7] + [{"event": "burst_verified", "burst": 2, "job_id": JOB, "prev_step": 3, "new_step": 3}]
    assert har.chain_status(stuck)["state"] == "failed"
    assert har.chain_status([])["state"] == "failed"
    # Only the last executed launch counts: an earlier burst's verification does not finish a later burst.
    relaunched = _done_chain() + [{"event": "launching_burst", "burst": 3, "prev_step": 6, "execute": True}]
    assert har.chain_status(relaunched)["state"] == "running"


def test_ps1_vars_reads_single_quoted_assignments_only(tmp_path):
    p = tmp_path / "x.ps1"
    p.write_text("\ufeff$Py = 'C:\\py.exe'\n$Repo   = 'D:\\r'\n$X = \"no\"\n$env:Y = '1'\n", encoding="utf-8")
    assert har.ps1_vars(p) == {"Py": "C:\\py.exe", "Repo": "D:\\r"}


def test_dry_run_converts_and_checks_but_touches_neither_latest_nor_processes(world, fakes, tmp_path):
    run = _run_dir(world, "har_dry")
    latest_before = (run / "latest.json").read_bytes()
    rc = har.main(["--run-dir", str(run), "--dry-run", "--dry-run-out-root", str(tmp_path / "dry")])
    names = _names(run)
    assert rc == har.EXIT_OK, _events(run)[-1]
    for step in ("chain_status", "job_confirmed", "pointer", "download_verified", "cloud_state", "convert_ok", "check_ok",
                 "preflight_ok", "dry_run_complete"):
        assert step in names, step
    assert (run / "latest.json").read_bytes() == latest_before and not list(run.glob("latest.json.pre-handback-*"))
    assert fakes["launched"] == []
    final = _events(run)[-1]
    assert final["node1_launchable"] is False and "--node1-launch print" in final["node1_reason"]
    assert "trainer_check_ok" in names and "parent_state_protected" in names
    assert fakes["trainer_cmds"][0][-3:-1] == ["--resume-state", str(next((tmp_path / "dry").glob(f"*/{hb.HANDBACK_STATE_NAME}")))]
    out = next((tmp_path / "dry").glob(f"*/{hb.HANDBACK_STATE_NAME}"))
    receipt = json.loads((out.parent / hb.HANDBACK_RECEIPT_NAME).read_text(encoding="utf-8"))
    assert receipt["tokens"]["global_tokens_seen"] == world["parent_global"] + 6 * 64
    parent = receipt["phase"]["parent_checkpoint"]
    assert (parent["hf_repo"], parent["hf_revision"], parent["step"]) == ("test-owner/test-ckpt", REVISION, 6)
    assert parent["sha256"] == fakes["pointer"]["sha256"]


def test_fails_closed_when_the_repo_revision_is_not_a_commit(world, fakes):
    run = _run_dir(world, "har_rev")
    fakes["revision"] = "main"
    assert har.main(["--run-dir", str(run)]) == har.EXIT_FETCH
    assert _events(run)[-1]["reason"] == "revision_not_a_commit_sha"


def test_real_run_points_latest_launches_the_coordinator_and_prints_the_node1_command(world, fakes):
    run = _run_dir(world, "har_real")
    latest_before = (run / "latest.json").read_text(encoding="utf-8")
    rc = har.main(["--run-dir", str(run)])
    assert rc == har.EXIT_NODE1_MANUAL, _events(run)[-1]
    names = _names(run)
    assert names.index("check_ok") < names.index("latest_pointed") < names.index("coordinator_launched") < names.index("node1_manual")
    from orrery.checkpointing import resolve_resume_target

    target = resolve_resume_target("latest", run / "training_state.pt")
    assert target.name == hb.HANDBACK_STATE_NAME and target.parent.parent == run / "runs"
    backup = next(run.glob("latest.json.pre-handback-*"))
    assert backup.read_text(encoding="utf-8") == latest_before
    assert fakes["launched"] == [["powershell.exe", "-NoProfile", "-File", str(run / "launch_coordinator.ps1")]]
    assert json.loads((target.parent / hb.HANDBACK_RECEIPT_NAME).read_text(encoding="utf-8"))["latest_json"]["backup"] == str(backup)
    import os

    link = target.parent / "milestone-handback-parent-step000000004.pt"
    parent = next((run / "runs").glob("*/state.step000000004.pt"))
    assert os.path.samefile(link, parent) and os.stat(parent).st_nlink >= 2
    assert names.index("trainer_check_ok") < names.index("parent_state_protected") < names.index("latest_pointed")


def test_real_run_creates_the_node1_worker_through_cim_and_waits_for_it_to_join(world, fakes):
    run = _run_dir(world, "har_cim")
    fakes["ssh_probe"] = {"missing": [], "trainers": 0}
    fakes["run"] = run
    rc = har.main(["--run-dir", str(run), "--node1-launch", "cim", "--node1-ssh-host", "node1-test"])
    assert rc == har.EXIT_OK, _events(run)[-1]
    assert _names(run)[-3:] == ["node1_create", "node1_confirmed", "done"]
    script = fakes["cim_scripts"][0]
    assert "Invoke-CimMethod -ClassName Win32_Process -MethodName Create" in script and "CurrentDirectory='C:\\node1\\code'" in script
    assert all(c[0] != "ssh" for c in fakes["launched"])  # nothing tied to a local SSH session
    assert har.NODE1_MARKER in script  # the created command line carries the marker the probe looks for
    probe = fakes["probe_scripts"][0]
    assert har.NODE1_MARKER in probe and "launch_node1_worker" in probe and "orrery\\.train_lm" in probe


def test_cim_failures_fall_back_to_the_printed_command(world, fakes):
    run = _run_dir(world, "har_cim_fail")
    fakes["ssh_probe"] = {"missing": [], "trainers": 0}
    fakes["run"] = run
    fakes["cim_result"] = {"rv": 2, "pid": 0}
    assert har.main(["--run-dir", str(run), "--node1-launch", "cim", "--node1-ssh-host", "node1-test"]) == har.EXIT_NODE1_MANUAL
    assert "Win32_Process.Create did not start" in _events(run)[-1]["reason"]
    run2 = _run_dir(world, "har_cim_nojoin")
    fakes["cim_result"] = {"rv": 0, "pid": 7}
    fakes["worker_joins"] = False
    fakes["run"] = run2
    assert har.main(["--run-dir", str(run2), "--node1-launch", "cim", "--node1-ssh-host", "node1-test",
                     "--node1-confirm-minutes", "0"]) == har.EXIT_NODE1_MANUAL
    assert "no sync round" in _events(run2)[-1]["reason"] and "PID 7" in _events(run2)[-1]["reason"]


def test_a_node1_worker_already_running_is_not_launched_twice(world, fakes):
    run = _run_dir(world, "har_ssh_busy")
    fakes["ssh_probe"] = {"missing": [], "trainers": 1}
    assert har.main(["--run-dir", str(run), "--node1-launch", "cim", "--node1-ssh-host", "node1-test"]) == har.EXIT_NODE1_MANUAL
    assert fakes["cim_scripts"] == []


def test_fails_closed_when_the_launch_arguments_do_not_match_the_state(world, fakes):
    run = _run_dir(world, "har_args", extra_child=("--seed", "99"))
    latest_before = (run / "latest.json").read_bytes()
    assert har.main(["--run-dir", str(run)]) == har.EXIT_CHECK
    assert _events(run)[-1]["reason"] == "trainer_resume_check_failed"
    assert (run / "latest.json").read_bytes() == latest_before and fakes["launched"] == []
    assert not list((run / "runs").glob("*/milestone-handback-parent-*"))


def test_fails_closed_on_a_corrupt_download(world, fakes):
    run = _run_dir(world, "har_sha")
    fakes["corrupt_download"] = True
    latest_before = (run / "latest.json").read_bytes()
    assert har.main(["--run-dir", str(run)]) == har.EXIT_FETCH
    assert _events(run)[-1]["reason"] == "state_sha256_mismatch"
    assert (run / "latest.json").read_bytes() == latest_before and fakes["launched"] == []


def test_fails_closed_when_the_pointer_is_not_the_verified_step(world, fakes):
    run = _run_dir(world, "har_ptr")
    fakes["pointer"]["step"] = 7
    assert har.main(["--run-dir", str(run)]) == har.EXIT_FETCH
    assert _events(run)[-1]["reason"] == "pointer_step_mismatch"


def test_fails_closed_when_the_resume_check_fails(world, fakes):
    run = _run_dir(world, "har_check", data_dir=world["root"] / "cloudfam")  # another manifest: the trainer refuses
    latest_before = (run / "latest.json").read_bytes()
    assert har.main(["--run-dir", str(run)]) == har.EXIT_CHECK
    assert (run / "latest.json").read_bytes() == latest_before and fakes["launched"] == []
    assert "RESUME CHECK FAILED" in (run / "handback_after_relay.tools.log").read_text(encoding="utf-8")


def test_fails_closed_on_a_chain_abort_or_a_failed_job(world, fakes):
    run = _run_dir(world, "har_abort", chain=_done_chain()[:6] + [{"event": "abort", "burst": 2, "reason": "too_many_poll_errors"}])
    assert har.main(["--run-dir", str(run)]) == har.EXIT_REFUSED
    assert _events(run)[-1]["reason"] == "chain_not_clean"
    run2 = _run_dir(world, "har_job")
    fakes["stage"] = "ERROR"
    assert har.main(["--run-dir", str(run2)]) == har.EXIT_REFUSED
    assert _events(run2)[-1]["reason"] == "job_not_completed"
    assert not list((run2 / "cloud_relay").glob("handback_download/state/*"))


def test_waits_for_the_chain_process_to_exit(world, fakes, monkeypatch):
    run = _run_dir(world, "har_wait")
    calls = {"n": 0}

    def procs():
        calls["n"] += 1
        return [{"pid": 77, "command_line": "python chain_relay_bursts.py --start-burst 2"}] if calls["n"] < 3 else []

    monkeypatch.setattr(har, "list_processes", procs)
    assert har.main(["--run-dir", str(run), "--dry-run", "--dry-run-out-root", str(run / "dry")]) == har.EXIT_OK
    assert calls["n"] >= 3


def test_wait_times_out_and_a_vanished_chain_is_refused(world, fakes, monkeypatch):
    run = _run_dir(world, "har_timeout", chain=_done_chain()[:6])
    monkeypatch.setattr(har, "list_processes", lambda: [{"pid": 77, "command_line": "python resume_chain_after_burst.py"}])
    assert har.main(["--run-dir", str(run), "--max-wait-hours", "0"]) == har.EXIT_TIMEOUT
    run2 = _run_dir(world, "har_gone", chain=_done_chain()[:6])
    monkeypatch.setattr(har, "list_processes", lambda: [])
    assert har.main(["--run-dir", str(run2), "--chain-gone-grace-minutes", "0"]) == har.EXIT_REFUSED
    assert _events(run2)[-1]["reason"] == "chain_process_gone_without_terminal_event"


def test_real_run_refuses_while_a_trainer_runs_for_the_run_dir(world, fakes, monkeypatch):
    run = _run_dir(world, "har_busy")
    calls = {"n": 0}

    def procs():
        calls["n"] += 1  # the first call is the chain wait; the trainer shows up before latest.json is touched
        return [] if calls["n"] == 1 else [{"pid": 99, "command_line": f"python -m orrery.supervise_train --out-dir {run}"}]

    monkeypatch.setattr(har, "list_processes", procs)
    latest_before = (run / "latest.json").read_bytes()
    assert har.main(["--run-dir", str(run)]) == har.EXIT_REFUSED
    assert _events(run)[-1]["reason"] == "trainer_or_supervisor_running"
    assert (run / "latest.json").read_bytes() == latest_before and fakes["launched"] == []
    assert fakes["trainer_cmds"] == []  # refused before the GPU resume check, not only before latest.json


def test_real_run_refuses_when_the_coordinator_repo_lacks_the_handback_code(world, fakes, tmp_path):
    old_repo = tmp_path / "old_repo"
    (old_repo / "orrery").mkdir(parents=True)
    (old_repo / "orrery" / "train_lm.py").write_text("# an older trainer\n", encoding="utf-8")
    run = _run_dir(world, "har_oldrepo", coord_repo=old_repo)
    assert har.main(["--run-dir", str(run)]) == har.EXIT_REFUSED
    assert _events(run)[-1]["reason"] == "coordinator_repo_lacks_handback"
    assert "download_start" not in _names(run)


def test_refuses_unless_the_inner_optimizer_is_carried(world, fakes):
    run = _run_dir(world, "har_nocarry")
    fakes["use_cloud"](world["cloud_state_plain"])  # optimizer options differ: the converter cannot carry
    latest_before = (run / "latest.json").read_bytes()
    assert har.main(["--run-dir", str(run)]) == har.EXIT_OPTIMIZER_NOT_CARRIED
    assert _events(run)[-1]["reason"] == "inner_optimizer_not_carried"
    assert (run / "latest.json").read_bytes() == latest_before and fakes["trainer_cmds"] == []


def test_refuses_lr_changes_unless_accepted(world, fakes):
    run = _run_dir(world, "har_lr", extra_child=("--muon-lr", "0.05"))
    latest_before = (run / "latest.json").read_bytes()
    assert har.main(["--run-dir", str(run)]) == har.EXIT_CHECK
    ev = _events(run)[-1]
    assert ev["reason"] == "resume_lr_changes" and "muon_lr" in ev["changes"][0]
    assert (run / "latest.json").read_bytes() == latest_before
    run2 = _run_dir(world, "har_lr_ok", extra_child=("--muon-lr", "0.05"))
    assert har.main(["--run-dir", str(run2), "--accept-lr-changes"]) == har.EXIT_NODE1_MANUAL
    assert next(e for e in _events(run2) if e["event"] == "trainer_check_ok")["resume_lr_changes"]


def _ps1(tmp_path, body, extra=""):
    p = tmp_path / "launch_coordinator.ps1"
    p.write_text("\ufeff$Py = 'C:\\py.exe'\n$Data = 'D:/data'\n" + extra
                 + "$childArgs = @(\n    '--',\n    $Py, '-u', '-m', 'orrery.train_lm',\n" + body + "\n)\n", encoding="utf-8")
    return p


def test_ps1_child_args_resolves_only_what_it_can_read_exactly(tmp_path):
    ok = _ps1(tmp_path, "    '--data-dir', $Data,  # trailing comment\n    # a comment line\n    '--note', 'it''s #1'")
    assert har.ps1_child_args(ok) == ["--data-dir", "D:/data", "--note", "it's #1"]
    for body in ('    "--data-dir", $Data', "    --data-dir", "    '--x', $env:FOO", "    '--x', $Unknown",
                 "    '--x', ($Data + '/a')", "    '--x', 'unterminated"):
        with pytest.raises(ValueError):
            har.ps1_child_args(_ps1(tmp_path, body))
    for extra_after in ("$childArgs += @('--seed', '1')\n", "$childArgs = @('--seed', '1')\n"):
        p = _ps1(tmp_path, "    '--a'")
        p.write_text(p.read_text(encoding="utf-8-sig") + extra_after, encoding="utf-8")
        with pytest.raises(ValueError):
            har.ps1_child_args(p)


def test_process_query_tolerates_control_characters_in_command_lines(monkeypatch: pytest.MonkeyPatch) -> None:
    """A live run stopped at its first check: one process's command line held a raw control character and the
    strict JSON parse refused the whole process list (``process_query_failed``)."""
    out = json.dumps([{"ProcessId": 7, "CommandLine": "python -u chain_relay_bursts.py --execute"},
                      {"ProcessId": 9, "CommandLine": "tool.exe --arg MARK"}]).replace("MARK", "a\tb\x01c")
    assert "\x01" in out

    def fake_run(cmd: list[str], **kw: Any) -> SimpleNamespace:
        assert kw.get("encoding") == "utf-8"
        return SimpleNamespace(returncode=0, stdout=out, stderr="")

    monkeypatch.setattr(har.subprocess, "run", fake_run)
    procs = har.list_processes()
    assert [p["pid"] for p in procs] == [7, 9]
    assert procs[1]["command_line"] == "tool.exe --arg a\tb\x01c"


def test_a_slow_process_query_while_waiting_is_retried_not_fatal(world, fakes, monkeypatch):
    """Live 2026-12-10 20:01Z: one CIM query took over 60 s under load and the unattended wait stopped with
    ``process_query_failed`` four hours before the relay ended. A failed poll while waiting must only mean "not yet"."""
    run = _run_dir(world, "har_slow_query")
    calls = {"n": 0}

    def procs():
        calls["n"] += 1
        if calls["n"] <= 7:  # two whole polls fail every retry, then one try of the third
            raise har.subprocess.TimeoutExpired(cmd=["powershell.exe"], timeout=180)
        return []

    monkeypatch.setattr(har, "list_processes", procs)
    assert har.main(["--run-dir", str(run), "--dry-run", "--dry-run-out-root", str(run / "dry")]) == har.EXIT_OK
    retries = [e for e in _events(run) if e["event"] == "process_query_retry"]
    assert len(retries) == 7 and retries[0]["error"].startswith("TimeoutExpired")


def test_a_process_query_that_keeps_failing_still_refuses(world, fakes, monkeypatch):
    run = _run_dir(world, "har_dead_query")

    def procs():
        raise har.subprocess.TimeoutExpired(cmd=["powershell.exe"], timeout=180)

    monkeypatch.setattr(har, "list_processes", procs)
    latest_before = (run / "latest.json").read_bytes()
    assert har.main(["--run-dir", str(run), "--process-query-failures", "3"]) == har.EXIT_REFUSED
    last = _events(run)[-1]
    assert last["reason"] == "process_query_failed" and last["failed_polls"] == 3
    assert last["error"].startswith("TimeoutExpired")
    assert (run / "latest.json").read_bytes() == latest_before and fakes["launched"] == []


def test_the_trainer_check_retries_a_failed_process_query(world, fakes, monkeypatch):
    run = _run_dir(world, "har_trainer_retry")
    calls = {"n": 0}

    def procs():
        calls["n"] += 1
        if calls["n"] == 2:  # the first call is the chain wait; the trainer check's first try fails once
            raise RuntimeError("process query failed (rc=1): transient")
        return []

    monkeypatch.setattr(har, "list_processes", procs)
    assert har.main(["--run-dir", str(run), "--dry-run", "--dry-run-out-root", str(run / "dry")]) == har.EXIT_OK


def test_detached_creationflags_use_no_window_not_detached_process():
    assert har.DETACHED_CREATIONFLAGS == har.CREATE_NEW_PROCESS_GROUP | har.CREATE_NO_WINDOW
    assert har.DETACHED_CREATIONFLAGS & 0x08000000
    assert not har.DETACHED_CREATIONFLAGS & 0x00000008  # DETACHED_PROCESS makes powershell.exe exit rc 0 unrun


def test_launch_detached_passes_the_flags_on_win32(monkeypatch, tmp_path):
    seen: dict[str, Any] = {}
    monkeypatch.setattr(har.sys, "platform", "win32")
    monkeypatch.setattr(har.subprocess, "Popen", lambda cmd, **kw: seen.update(kw) or "proc")
    assert har.launch_detached(["x"], cwd=tmp_path, log_path=tmp_path / "l.log") == "proc"
    assert seen["creationflags"] & 0x08000000 and not seen["creationflags"] & 0x00000008


@pytest.mark.skipif(sys.platform != "win32", reason="Windows console-host launch behaviour")
def test_launch_detached_really_runs_a_powershell_script(tmp_path):
    ps1 = tmp_path / "marker.ps1"
    ps1.write_text("Write-Output 'MARKER_LINE_OK'\n", encoding="utf-8")
    log = tmp_path / "out.log"
    proc = har.launch_detached(["powershell.exe", "-NoProfile", "-File", str(ps1)], cwd=tmp_path, log_path=log)
    assert proc.wait(timeout=60) == 0
    assert "MARKER_LINE_OK" in log.read_text(encoding="utf-8", errors="replace")
