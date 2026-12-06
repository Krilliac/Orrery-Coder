"""The backends driven through the real host code (``run_program`` judging and ``protocol.execute_call`` cleaning) with the
fake VM / WSL layers. Proves the adapter contract (outcome type, limits, wall time, token judging) end to end without any
native execution."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
for extra in (ROOT, ROOT / "orrery-zero", ROOT / "orrery-zero" / "eval" / "multilang"):
    sys.path.insert(0, str(extra))

import executors as ex  # noqa: E402
from orrery import execution_guard as guard  # noqa: E402
from orrery.exec_isolation import wsb, wsl  # noqa: E402
from orrery.exec_isolation.guest import jobcore  # noqa: E402
from orrery.tests.exec_isolation_fakes import (fake_home,  # noqa: F401,E402
                                               FakeVmDriver, FakeWslTransport, ScriptedExecutor, echo_token_script,  # noqa: E402
                                               wsb_config, wsl_config)
from tooluse import protocol  # noqa: E402
from tooluse import sandbox as sb  # noqa: E402

pytestmark = pytest.mark.usefixtures("fake_home")


@pytest.fixture(autouse=True)
def pinned_exec_config(monkeypatch, tmp_path_factory):
    """``ex.run_program`` reads ``trusted_input_batching`` from the exec config when no VM session is live: never the machine's."""
    monkeypatch.setenv("ORRERY_EXEC_CONFIG", str(tmp_path_factory.getbasetemp() / "no-such-exec-isolation.json"))


@pytest.fixture(autouse=True)
def private_wsl_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(wsl, "_lock_dir", lambda: tmp_path)  # one lock file per test: sessions here are not closed in order


@pytest.fixture
def vm(tmp_path, monkeypatch):
    """Select windows-sandbox through the real registry with a fake driver; fail on any native process start."""
    monkeypatch.setenv("ORRERY_EXEC_ISOLATION", "windows-sandbox")
    monkeypatch.setattr(ex, "run_process", lambda *a, **k: pytest.fail("native run_process"))
    monkeypatch.setattr(ex, "spawn_contained", lambda *a, **k: pytest.fail("native spawn"))
    executor = ScriptedExecutor(echo_token_script)
    session = wsb.WsbSession(wsb_config(tmp_path), FakeVmDriver(tmp_path, executor), poll_s=0.001)
    wsb.set_session(session)
    yield session, executor
    wsb.set_session(None)
    session.close()


def test_run_program_passes_only_with_the_completion_token(vm):
    session, executor = vm
    result = ex.run_program("py", "x = 1\n")
    assert result.passed and result.status == ex.STATUS_PASS and session.boots  # the VM was warmed before the clock started
    executor.script = lambda argv, cwd, env, timeout: jobcore.StepOutcome(0, stdout=b"no token here\n")
    forged = ex.run_program("py", "x = 1\n")
    assert not forged.passed and forged.status == ex.STATUS_FAIL


def test_run_program_maps_timeouts_and_truncation(vm):
    session, executor = vm
    executor.script = lambda argv, cwd, env, timeout: jobcore.StepOutcome(None, timed_out=True)
    assert ex.run_program("py", "x = 1\n").status == ex.STATUS_TIMEOUT
    executor.script = lambda argv, cwd, env, timeout: jobcore.StepOutcome(0, stdout=b"y" * 100000)
    assert ex.run_program("py", "x = 1\n", output_tail=500).status == ex.STATUS_FAIL


def test_run_program_compile_error_is_reported_with_its_stderr(vm):
    session, executor = vm
    executor.script = lambda argv, cwd, env, timeout: jobcore.StepOutcome(1, stderr=b"main.cpp:1: error: expected ';'")
    result = ex.run_program("cpp", "int main() {}\n")
    assert result.status == ex.STATUS_COMPILE_ERROR and "expected" in result.stderr_tail


def test_toolchains_come_from_the_backend_not_the_host(vm):
    status = ex.execution_toolchains()
    assert status["py"].available and status["cpp"].available and status["py"].exe is None


def test_tooluse_call_runs_in_the_guest_and_the_host_cleans_the_output(vm, tmp_path):
    session, executor = vm
    executor.script = lambda argv, cwd, env, timeout: (Path(cwd, "report.txt").write_text("made in the vm"),
                                                       jobcore.StepOutcome(0, stdout=b"C:\\sandbox\\work\r\nok\r\n"))[1]
    adapter = guard.require_execution_permission(False)
    with sb.Sandbox(files={"in.txt": "input"}, root=tmp_path) as box:
        payload = protocol.execute_call(box, "run", {"shell": "bash", "script": "pwd; ls"}, execution_backend=adapter)
        assert payload["exit"] == 0 and payload["stdout"] == "C:\\sandbox\\work\nok\n" and not payload["timed_out"]
        assert box.exists("report.txt") and box.read_file("report.txt")[0] == "made in the vm" and box.exists("in.txt")


def test_tooluse_refuses_shells_the_backend_does_not_provide(tmp_path, monkeypatch):
    monkeypatch.setenv("ORRERY_EXEC_ISOLATION", "wsl")
    session = wsl.WslSession(wsl_config(), FakeWslTransport(tmp_path))
    wsl.set_session(session)
    try:
        adapter = guard.require_execution_permission(False)
        with sb.Sandbox(root=tmp_path) as box:
            for shell in ("cmd", "pwsh"):
                with pytest.raises(guard.ExecutionRefused, match="shell"):
                    protocol.execute_call(box, "run", {"shell": shell, "script": "echo x"}, execution_backend=adapter)
            assert protocol.execute_call(box, "run", {"shell": "bash", "script": "echo x"}, execution_backend=adapter)["exit"] == 0
    finally:
        wsl.set_session(None)


def test_wsl_runs_linux_languages_and_refuses_the_rest(tmp_path, monkeypatch):
    monkeypatch.setenv("ORRERY_EXEC_ISOLATION", "wsl")
    monkeypatch.setattr(ex, "run_process", lambda *a, **k: pytest.fail("native run_process"))
    session = wsl.WslSession(wsl_config(), FakeWslTransport(tmp_path, ScriptedExecutor(echo_token_script)))
    wsl.set_session(session)
    try:
        assert ex.run_program("sh", "true\n").passed
        with pytest.raises(guard.ExecutionRefused, match="needs windows-sandbox"):
            ex.run_program("ps1", "Write-Output 1\n")
    finally:
        wsl.set_session(None)


def test_auto_sends_each_job_to_the_backend_it_needs(tmp_path, monkeypatch):
    monkeypatch.setenv("ORRERY_EXEC_ISOLATION", "auto")
    monkeypatch.setattr(ex, "run_process", lambda *a, **k: pytest.fail("native run_process"))
    vm_executor, wsl_executor = ScriptedExecutor(echo_token_script), ScriptedExecutor(echo_token_script)
    wsb_session = wsb.WsbSession(wsb_config(tmp_path), FakeVmDriver(tmp_path, vm_executor), poll_s=0.001)
    wsl_session = wsl.WslSession(wsl_config(), FakeWslTransport(tmp_path, wsl_executor))
    wsb.set_session(wsb_session)
    wsl.set_session(wsl_session)
    try:
        assert ex.run_program("sh", "true\n").passed and len(wsl_executor.calls) == 1 and not vm_executor.calls
        assert ex.run_program("ps1", "Write-Output 1\n").passed and len(vm_executor.calls) == 1
        assert set(ex.execution_toolchains()) >= {"sh", "ps1"} and ex.execution_toolchains()["ps1"].available
    finally:
        wsb.set_session(None)
        wsl.set_session(None)
        wsb_session.close()
