"""Windows Sandbox backend with a fake VM layer: job round trip, timeout, oversized output, hostile results, links in the
exchange folder, startup refusal, host lock contention, batching. No hypervisor, no shell and no model code runs."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from orrery.exec_isolation import config, wire, wsb  # noqa: E402
from orrery.exec_isolation.guest import bundle, jobcore  # noqa: E402
from orrery.execution_guard import ExecutionRefused  # noqa: E402
from orrery.tests.exec_isolation_fakes import (fake_home,  # noqa: F401,E402
                                               FakeVmDriver, ScriptedExecutor, echo_token_script, make_sandbox_root,  # noqa: E402
                                               make_toolchains, multilang_request, patient, tooluse_request, wsb_config)
from orrery.tests.test_exec_isolation_core import _try_link, raw_entry  # noqa: E402


pytestmark = pytest.mark.usefixtures("fake_home")


# A request that is EXPECTED to succeed gets a generous real-time budget: under heavy disk load (copying a large tree in the background) the fake
# guest needs seconds, and a 5 s budget turned the success path into a timeout (a flaky test_tooluse_round_trip_stores_the_returned_tree).
# Tests that expect the host to give up pass small explicit budgets (or use patient()/virtual_clock()).
SUCCESS_BUDGET_S = 120.0


@pytest.fixture
def make_session(tmp_path):
    sessions = []

    def factory(*, executor=None, cfg_overrides=None, **driver_kw):
        driver = FakeVmDriver(tmp_path, executor or ScriptedExecutor(echo_token_script), **driver_kw)
        session = wsb.WsbSession(wsb_config(tmp_path, **(cfg_overrides or {})), driver, poll_s=0.001, liveness_s=0.05)
        sessions.append(session)
        return session, driver

    yield factory
    for session in sessions:
        session.close()


def only_exchange_dirs(tmp_path):
    return sorted(p.name for p in (tmp_path / "xroot").iterdir() if p.name.startswith("orrery_wsb_") and not p.name.endswith(".lock"))


def is_untrusted(outcomes) -> bool:
    compile_outcome, run_outcome = outcomes
    return compile_outcome is not None and compile_outcome.launch_error == "untrusted_result" and run_outcome is None


def run_py(session, **kw):
    compile_outcome, run_outcome = wsb.run_multilang(session, multilang_request("py", **kw))
    return compile_outcome, run_outcome


# ------------------------------------------------------------------------------------------------ round trips
def test_multilang_round_trip_and_default_is_a_fresh_vm_per_job(make_session, tmp_path):
    session, driver = make_session()
    compile_outcome, run_outcome = run_py(session)
    assert compile_outcome is None and run_outcome.returncode == 0 and run_outcome.timed_out is False
    assert run_outcome.stdout.startswith(b"ORRERY_COMPLETE_") and run_outcome.truncated is False
    run_py(session)
    session.ensure_ready()
    assert len(driver.configs) == 3 and session.restarts == 2  # B1(a): the default never reuses a VM for another job


def test_trusted_batching_reuses_the_vm_and_leaves_job_dirs_alone(make_session, tmp_path):
    session, driver = make_session(cfg_overrides={"trusted_input_batching": True})
    run_py(session)
    run_py(session)
    assert len(driver.configs) == 1 and len(session.boots) == 1 and session.boots[0] >= 0  # one VM served both jobs
    batch = next(p for p in (tmp_path / "xroot").glob("orrery_wsb_*") if p.is_dir())
    assert len(os.listdir(batch / "exchange" / "jobs")) == 2  # B2: nothing under a running VM's exchange is deleted
    _, outcome = run_py(session, source="ok")
    assert outcome.returncode == 0 and len(driver.configs) == 1


def test_compile_step_failure_skips_the_run_step(make_session):
    def script(argv, cwd, env, timeout):
        return jobcore.StepOutcome(1, stderr=b"error: expected ;") if "-o" in argv else jobcore.StepOutcome(0, stdout=b"ran")
    session, _ = make_session(executor=ScriptedExecutor(script))
    compile_outcome, run_outcome = wsb.run_multilang(session, multilang_request("cpp", source="int main(){}"))
    assert compile_outcome.returncode == 1 and b"expected" in compile_outcome.stderr and run_outcome is None


def test_tooluse_round_trip_stores_the_returned_tree(make_session, tmp_path):
    def script(argv, cwd, env, timeout):
        Path(cwd, "made.txt").write_text("made in the guest")
        Path(cwd, "..", "home", "dot").write_text("home state")
        return jobcore.StepOutcome(0, stdout=b"hi\r\n", stderr=b"")
    session, _ = make_session(executor=ScriptedExecutor(script))
    root = make_sandbox_root(tmp_path, {"input.txt": "from the host"})
    outcome = wsb.run_tooluse(session, tooluse_request(root, timeout_s=SUCCESS_BUDGET_S))
    assert outcome == {"exit": 0, "stdout": b"hi\n", "stderr": b"", "truncated": False, "timed_out": False}
    assert (root / "work" / "made.txt").read_text() == "from the host".replace("from the host", "made in the guest")
    assert (root / "work" / "input.txt").read_text() == "from the host" and (root / "home" / "dot").read_text() == "home state"
    assert sorted(p.name for p in root.iterdir()) == ["home", "tmp", "work"]  # no staging leftovers


def test_tooluse_sees_the_documented_guest_layout(make_session, tmp_path):
    executor = ScriptedExecutor()
    session, _ = make_session(executor=executor)
    root = make_sandbox_root(tmp_path)
    wsb.run_tooluse(session, tooluse_request(root, "bash", "pwd", hide=("jq",), timeout_s=SUCCESS_BUDGET_S))
    call = executor.calls[0]
    assert call["cwd"].replace("\\", "/").endswith("/work") and call["env"]["HOME"].endswith("home")
    assert call["env"]["PATH"].startswith("C:\\toolchains\\git\\usr\\bin") and call["argv"][0].endswith("bash.exe")


def test_tooluse_rejects_workdirs_that_are_not_sandbox_roots(make_session, tmp_path):
    session, _ = make_session()
    stray = tmp_path / "somewhere" / "work"
    stray.mkdir(parents=True)
    for bad in (stray, tmp_path / "orrery_tu_nowork"):
        with pytest.raises(ExecutionRefused):
            wsb.run_tooluse(session, tooluse_request(Path(bad).parent, workdir=str(bad)))


# ------------------------------------------------------------------------------------------------ timeouts, batches
def test_timeout_is_reported_and_the_vm_is_replaced(make_session, tmp_path):
    def script(argv, cwd, env, timeout):
        return jobcore.StepOutcome(None, timed_out=True, stdout=b"partial") if b"loop" in Path(cwd, "main.py").read_bytes() \
            else jobcore.StepOutcome(0, stdout=b"fine")
    session, driver = make_session(executor=ScriptedExecutor(script))
    _, outcome = run_py(session, source="loop")
    assert outcome.timed_out is True and outcome.returncode is None
    _, outcome = run_py(session, source="ok")  # the VM stays usable (a fresh one serves this job)
    assert outcome.returncode == 0 and len(driver.configs) == 2 and session.restarts == 1


def test_batch_limit_restarts_with_a_fresh_exchange(make_session, tmp_path):
    session, driver = make_session(cfg_overrides={"max_batch_jobs": 2, "trusted_input_batching": True})
    for _ in range(3):
        run_py(session)
    session.ensure_ready()
    first = driver.configs[0]
    assert len(driver.configs) == 2 and driver.configs[1] != first
    names = only_exchange_dirs(tmp_path)
    assert len(names) == 1  # the first batch's exchange folder was deleted when its VM was replaced


def test_dirty_guest_forces_a_restart(make_session):
    executor = ScriptedExecutor()
    executor.script = lambda argv, cwd, env, timeout: (executor.dirty.append("leftover-process:evil.exe"), jobcore.StepOutcome(0))[1]
    session, driver = make_session(executor=executor)
    run_py(session)
    session.ensure_ready()
    assert len(driver.configs) == 2


def test_untrusted_default_restarts_after_every_job(make_session):
    session, driver = make_session()
    run_py(session)
    run_py(session)
    session.ensure_ready()
    assert len(driver.configs) == 3


class FastClock:
    def __init__(self):
        self.now = 0.0

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.now += max(seconds, 0.01) * 50
        import time
        time.sleep(0.0002)


def test_a_silent_guest_counts_as_a_timeout_and_never_hangs_the_host(make_session):
    session, driver = make_session(hang=True)
    session.ensure_ready()
    fast = FastClock()
    session._clock, session._sleep = fast.clock, fast.sleep
    _, outcome = run_py(session, timeout=0.5, compile_timeout=0.5)
    assert outcome.timed_out is True and session._needs_restart
    driver.hang = False
    import time
    session._clock, session._sleep = time.monotonic, time.sleep
    _, outcome = run_py(session)
    assert outcome.returncode == 0 and len(driver.configs) == 2


# ------------------------------------------------------------------------------------------------ hostile guests
def rewrite_result(mutator):
    def tamper(host: Path, clone: Path):
        path = clone / "result.json"
        data = json.loads(path.read_text())
        mutator(data)
        path.write_text(json.dumps(data))
    return tamper


@pytest.mark.parametrize("mutator", [
    lambda d: d["steps"][0].update(stdout_b64=base64.b64encode(b"x" * 10 ** 6).decode()),    # oversized output
    lambda d: d["steps"][0].update(exit=True),
    lambda d: d.update(job="0" * 32),
    lambda d: d.update(unexpected="field"),
    lambda d: d["steps"].append(dict(d["steps"][0])),
    lambda d: d["bundle"].update(present=True, size=5, sha256="0" * 64),                     # bundle that was never requested
])
def test_malicious_result_json_is_refused_and_the_vm_replaced(make_session, mutator):
    session, driver = make_session(tamper=rewrite_result(mutator))
    patient(session)  # the host gives up only after the guest has published: a loaded machine cannot turn "untrusted" into "timed out"
    assert is_untrusted(run_py(session, timeout=0.2, compile_timeout=0.2))  # the sample fails, flagged; nothing is raised and nothing is passed
    driver.tamper = None
    run_py(session)
    assert len(driver.configs) == 2


def test_raw_garbage_and_duplicate_keys_are_refused(make_session):
    for payload in (b"\xff\xfe\x00", b'{"proto": 1, "proto": 1}', b"x" * (2 << 20)):
        session, driver = make_session(tamper=lambda host, clone, payload=payload: (clone / "result.json").write_bytes(payload))
        patient(session)  # see test_malicious_result_json_is_refused_and_the_vm_replaced
        assert is_untrusted(run_py(session, timeout=0.2, compile_timeout=0.2))
        session.close()


def test_unexpected_files_in_the_job_directory_are_refused(make_session):
    session, _ = make_session(tamper=lambda host, clone: (host / "payload.exe").write_bytes(b"MZ"))
    patient(session)
    assert is_untrusted(run_py(session, timeout=0.2, compile_timeout=0.2))


def test_symlink_or_junction_instead_of_result_is_refused(make_session, tmp_path):
    """The link points at a VALID, correctly authenticated result, so only the link check can refuse it."""
    probe_target = tmp_path / "probe_target"
    probe_target.write_text("{}")
    try:
        os.symlink(probe_target, tmp_path / "probe")
    except (OSError, NotImplementedError):
        pytest.skip("cannot create a file symlink on this host")

    def tamper(host: Path, clone: Path):
        os.symlink(clone / "result.json", host / "result.json")  # a link to a good result instead of the file itself
    session, _ = make_session(tamper=tamper)
    patient(session)
    assert is_untrusted(run_py(session, timeout=0.2, compile_timeout=0.2))


def test_replaced_jobs_directory_is_refused(tmp_path):
    real, target = tmp_path / "real", tmp_path / "homes" / "elsewhere"
    real.mkdir()
    target.mkdir()
    wire.check_real_dir(str(real))
    link = tmp_path / "jobs"
    if not _try_link(link, target):
        pytest.skip("cannot create a directory link on this host")
    with pytest.raises(wire.UntrustedData):
        wire.check_real_dir(str(link))


def test_bundle_with_escaping_names_is_never_applied(make_session, tmp_path):
    escape = raw_entry(b"work/../../../escaped.txt", b"pwned")

    def tamper(host: Path, clone: Path):
        (clone / "out.bundle").write_bytes(escape)
        data = json.loads((clone / "result.json").read_text())
        data["bundle"] = {"present": True, "overflow": False, "dropped": 0, "size": len(escape),
                          "sha256": hashlib.sha256(escape).hexdigest()}
        (clone / "result.json").write_text(json.dumps(data))
    session, _ = make_session(tamper=tamper)
    root = make_sandbox_root(tmp_path, {"keep.txt": "keep"})
    outcome = wsb.run_tooluse(session, tooluse_request(root))
    assert outcome["exit"] == -1 and b"untrusted_result" in outcome["stderr"] and not outcome["timed_out"]
    assert (root / "work" / "keep.txt").read_text() == "keep" and not (tmp_path / "escaped.txt").exists()


def test_failed_write_back_rolls_the_host_tree_back(tmp_path, monkeypatch):
    root = make_sandbox_root(tmp_path, {"old.txt": "old"})
    entries = bundle.parse_bundle(bundle.serialize([bundle.Entry(bundle.KIND_DIR, "work"), bundle.Entry(bundle.KIND_FILE, "work/new.txt", b"n"),
                                                    bundle.Entry(bundle.KIND_DIR, "home")]))
    real, calls = os.rename, {"n": 0}

    def flaky(src, dst):
        calls["n"] += 1
        if 3 <= calls["n"] <= 7:
            raise OSError("simulated sharing violation")
        return real(src, dst)
    monkeypatch.setattr(wire.os, "rename", flaky)
    monkeypatch.setattr(wire.time, "sleep", lambda s: None)
    with pytest.raises(ExecutionRefused):
        wire.apply_tree(root, entries)
    assert (root / "work" / "old.txt").read_text() == "old" and sorted(p.name for p in root.iterdir()) == ["home", "tmp", "work"]


# ------------------------------------------------------------------------------------------------ startup refusal, lock
def test_vm_that_cannot_start_refuses_and_leaves_nothing_behind(make_session, tmp_path, monkeypatch):
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("a process was started natively"))
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("a process was run natively"))
    session, driver = make_session(fail_start=True)
    with pytest.raises(ExecutionRefused):
        wsb.run_multilang(session, multilang_request("py"))
    assert only_exchange_dirs(tmp_path) == [] and not driver.running


def test_adapter_never_falls_back_when_the_session_cannot_start(make_session, tmp_path, monkeypatch):
    session, _ = make_session(fail_start=True)
    wsb.set_session(session)
    try:
        for request in (multilang_request("py"), tooluse_request(make_sandbox_root(tmp_path))):
            with pytest.raises(ExecutionRefused):
                wsb.windows_sandbox_backend(**request)
    finally:
        wsb.set_session(None)


def test_guest_that_never_announces_itself_is_refused(make_session, tmp_path):
    session, driver = make_session(ready=False, cfg_overrides={"boot_timeout_s": 0.3})
    with pytest.raises(ExecutionRefused, match="did not become ready"):
        session.ensure_ready()
    assert driver.stops == 1 and only_exchange_dirs(tmp_path) == []


def test_symlinked_ready_file_is_refused(make_session, tmp_path):
    try:
        os.symlink(tmp_path / "x", tmp_path / "probe")
    except (OSError, NotImplementedError):
        pytest.skip("cannot create a file symlink on this host")
    (tmp_path / "ready_target.json").write_text(json.dumps({"proto": 1, "runner": "windows", "pid": 1}))

    class LinkingDriver(FakeVmDriver):
        def start(self, xml, wsb_file, timeout):
            handle = super().start(xml, wsb_file, timeout)
            os.symlink(tmp_path / "ready_target.json", self.guest.dir / "ready.json")
            return handle
    driver = LinkingDriver(tmp_path, ready=False)
    session = wsb.WsbSession(wsb_config(tmp_path), driver, poll_s=0.001)
    try:
        with pytest.raises(wire.UntrustedData):
            session.ensure_ready()
    finally:
        session.close()


def test_another_running_sandbox_is_never_touched(make_session, tmp_path):
    session, driver = make_session(external=["aaaaaaaa-0000-0000-0000-000000000009"])
    with pytest.raises(ExecutionRefused, match="already running"):
        session.ensure_ready()
    assert driver.configs == [] and driver.stops == 0


def test_missing_python_toolchain_or_driver_refuses(make_session, tmp_path, monkeypatch):
    tools = {k: v for k, v in make_toolchains(tmp_path).items() if k != "python"}
    session, _ = make_session(cfg_overrides={"toolchains": tools})
    with pytest.raises(ExecutionRefused, match="python"):
        session.ensure_ready()
    monkeypatch.setattr(wsb, "_find_exe", lambda name: None)
    with pytest.raises(ExecutionRefused, match="not available"):
        wsb.select_driver(wsb_config(tmp_path))


@pytest.mark.parametrize("where", ["anchor", "home", "temp", "repo"])
def test_dangerous_mappings_are_refused(tmp_path, where):
    path = {"anchor": Path(tmp_path.anchor), "home": Path.home(), "temp": Path(os.path.dirname(str(tmp_path))),
            "repo": ROOT}[where]
    with pytest.raises(ExecutionRefused):
        wsb.check_mapping_path(path, [Path.home(), tmp_path, ROOT])


def test_mapping_path_must_be_a_plain_real_directory(tmp_path):
    with pytest.raises(ExecutionRefused):
        wsb.check_mapping_path(tmp_path / "missing", [])
    with pytest.raises(ExecutionRefused):
        wsb.check_mapping_path(Path("relative/dir"), [])
    assert wsb.check_mapping_path(tmp_path, []) == tmp_path.resolve()


def test_host_lock_contention(tmp_path):
    first, second = wsb.HostLock(tmp_path / "l"), wsb.HostLock(tmp_path / "l")
    first.acquire(0.1)
    with pytest.raises(ExecutionRefused, match="host lock"):
        second.acquire(0.2)
    first.release()
    second.acquire(0.2)
    second.release()


def test_two_sessions_cannot_hold_a_vm_at_once(make_session, tmp_path):
    first, _ = make_session()
    first.ensure_ready()
    other_driver = FakeVmDriver(tmp_path)
    second = wsb.WsbSession(wsb_config(tmp_path, lock_timeout_s=0.2), other_driver, poll_s=0.001)
    with pytest.raises(ExecutionRefused, match="host lock"):
        second.ensure_ready()
    assert other_driver.configs == []
    first.close()
    third = wsb.WsbSession(wsb_config(tmp_path), FakeVmDriver(tmp_path), poll_s=0.001)
    try:
        third.ensure_ready()
    finally:
        third.close()


def test_close_stops_the_vm_deletes_the_exchange_and_releases_the_lock(make_session, tmp_path):
    session, driver = make_session()
    run_py(session)
    session.close()
    assert not driver.running and only_exchange_dirs(tmp_path) == []
    lock = wsb.HostLock(tmp_path / "xroot" / "orrery_wsb_host.lock")
    lock.acquire(0.2)
    lock.release()


# ------------------------------------------------------------------------------------------------ configuration of the VM
def test_wsb_configuration_is_locked_down(make_session, tmp_path):
    session, driver = make_session()
    session.ensure_ready()
    tree = ET.fromstring(driver.configs[0])
    text = lambda tag: tree.findtext(tag)  # noqa: E731
    assert [text(t) for t in ("Networking", "VGpu", "AudioInput", "VideoInput", "PrinterRedirection", "ClipboardRedirection")] == ["Disable"] * 6
    assert text("ProtectedClient") == "Enable" and text("MemoryInMB") == str(session.cfg.memory_mb)
    folders = [(m.findtext("HostFolder"), m.findtext("SandboxFolder"), m.findtext("ReadOnly")) for m in tree.iter("MappedFolder")]
    writable = [f for f in folders if f[2] != "true"]
    assert len(writable) == 1 and writable[0][1] == config.GUEST_EXCHANGE and "exchange" in Path(writable[0][0]).parts
    expected_guest = {config.GUEST_RUNNER_DIR, config.GUEST_EXCHANGE} | {f"C:\\toolchains\\{n}" for n in session.cfg.toolchains}
    assert {f[1] for f in folders} == expected_guest
    assert all(Path(f[0]).resolve() != Path.home().resolve() for f in folders)
    assert "win_runner.py" in tree.findtext("LogonCommand/Command") and config.GUEST_EXCHANGE in tree.findtext("LogonCommand/Command")


def test_fresh_exchange_per_batch(make_session):
    session, driver = make_session(cfg_overrides={"max_batch_jobs": 1})
    run_py(session)
    run_py(session)
    session.ensure_ready()

    def exchange_of(xml):
        return ET.fromstring(xml).findtext(".//MappedFolder[SandboxFolder='C:\\exchange']/HostFolder")
    assert exchange_of(driver.configs[0]) != exchange_of(driver.configs[1])
    assert not Path(exchange_of(driver.configs[0])).exists()


def test_capabilities_come_from_the_configuration_only(make_session):
    session, _ = make_session()
    caps = wsb.windows_sandbox_backend.__wrapped__ if hasattr(wsb.windows_sandbox_backend, "__wrapped__") else None
    wsb.set_session(session)
    try:
        value = wsb.windows_sandbox_backend(kind="capabilities")
    finally:
        wsb.set_session(None)
    assert {"py", "cpp", "sh", "ps1", "cs"} <= set(value["languages"]) and set(value["shells"]) == {"cmd", "bash", "pwsh"}
    assert caps is None
