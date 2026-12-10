"""Benign regression fixtures for native execution hardening."""
from __future__ import annotations

import io
import contextlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "orrery-zero"))
sys.path.insert(0, str(ROOT / "orrery-zero/eval/multilang"))
from tooluse import sandbox as sb, protocol
from tooluse import eval_tooluse as ev
import executors as ex
from orrery import process_containment as pc
from orrery.execution_guard import ExecutionRefused, require_execution_permission


def test_failed_job_assignment_never_resumes(monkeypatch):
    events = []
    proc = SimpleNamespace(pid=1, _handle=1, stdout=io.BytesIO(), stderr=io.BytesIO(),
                           kill=lambda: events.append("kill"), wait=lambda **kw: 0)
    monkeypatch.setattr(sb, "IS_WINDOWS", True)
    monkeypatch.setattr(sb.subprocess, "Popen", lambda *a, **k: proc)
    monkeypatch.setattr(sb, "_assign_job", lambda *a, **k: (None, "fixture refusal"))
    monkeypatch.setattr(sb, "_resume_process", lambda *a: events.append("resume"))
    with pytest.raises((sb.SandboxError, OSError), match="contain"):
        sb._spawn(["benign-fixture"], {})
    assert events and set(events) == {"kill"}


def test_write_file_caps_single_and_total_bytes(monkeypatch, tmp_path):
    monkeypatch.setattr(sb, "MAX_WRITE_FILE_BYTES", 4, raising=False)
    monkeypatch.setattr(sb, "MAX_WORK_WRITE_BYTES", 6, raising=False)
    with sb.Sandbox(root=tmp_path) as box:
        with pytest.raises(sb.SandboxError, match="limit"):
            box.write_file("large.txt", "12345")
        box.write_file("a.txt", "1234")
        with pytest.raises(sb.SandboxError, match="limit"):
            box.write_file("b.txt", "123")
        assert not box.exists("large.txt") and not box.exists("b.txt")


def test_policy_error_is_anonymized(monkeypatch):
    monkeypatch.setattr(sb, "_host_user", lambda: "fixtureowner")
    private_path = "/".join(("C:", "Users", "fixtureowner", "private"))
    box = SimpleNamespace(read_file=lambda *a: (_ for _ in ()).throw(OSError(private_path)))
    result = protocol.execute_call(box, "read_file", {"path": "file.txt"})
    assert "fixtureowner" not in result["error"]


def test_model_executor_refuses_before_launch(monkeypatch):
    tc = {"py": ex.Toolchain(True, "fixture", "fixture", {})}
    monkeypatch.setattr(ex, "detect_toolchains", lambda: tc)
    monkeypatch.setitem(ex._EXECUTORS, "py", lambda *a: pytest.fail("execution reached"))
    with pytest.raises(RuntimeError, match="allow-unsandboxed-exec"):
        ex.run_program("py", "print('benign')")


def test_policy_run_refuses_before_execute_call(monkeypatch):
    box = SimpleNamespace(listing=lambda: [])
    task = SimpleNamespace(id="fixture", family="fixture", prompt="fixture",
                           sandbox=lambda: contextlib.nullcontext(box))
    monkeypatch.setattr(ev.protocol, "execute_call", lambda *a: pytest.fail("execution reached"))
    policy = lambda messages: protocol.render_call("run", {"shell": "bash", "script": "echo benign"})
    with pytest.raises(RuntimeError, match="allow-unsandboxed-exec"):
        ev.run_episode(policy, task)


def test_profile_environment_is_redirected():
    source = {"PATH": "tools", "USERPROFILE": "private", "APPDATA": "private", "LOCALAPPDATA": "private",
              "USERNAME": "owner", "COMPUTERNAME": "host", "HOME": "private", "USER": "owner"}
    env = ex.scrub_env(source, tmp_dir="fixture-temp")
    assert not any(value in {"private", "owner", "host"} for value in env.values())
    assert env["HOME"] == "fixture-temp" and env["USERPROFILE"] == "fixture-temp"


def test_exit_zero_requires_completion_token_as_final_line():
    outcome = ex.ProcOutcome(0, "ordinary output\n", "", False, 0, None)
    assert not ex._finish(None, outcome, 0).passed
    token = ex._COMPLETION_TOKEN.set("fixture-token")
    try:
        assert ex._finish(None, outcome._replace(stdout="ordinary\nfixture-token\n"), 0).passed
        assert not ex._finish(None, outcome._replace(stdout="fixture-token\nlater\n"), 0).passed
        assert not ex._finish(None, outcome._replace(returncode=1, stdout="fixture-token\n"), 0).passed
    finally:
        ex._COMPLETION_TOKEN.reset(token)


def test_go_build_is_offline_and_readonly(monkeypatch, tmp_path):
    captured = {}
    def fake(compile_argv, run_argv, work, env, *args):
        captured.update(argv=compile_argv, env=env)
        return ex.ExecResult(False, "fail", "", "", 0)
    monkeypatch.setattr(ex, "_compile_then_run", fake)
    def fake_run(argv, work, env, *args):
        captured.update(argv=argv, env=env)
        return ex.ExecResult(False, "fail", "", "", 0)
    monkeypatch.setattr(ex, "_run_only", fake_run)
    ex._exec_go("package sample\n", str(tmp_path), {"go": ex.Toolchain(True, "fixture", "go", {})}, 1, 1, 100)
    assert "-mod=readonly" in captured["argv"]
    assert captured["env"]["GOPROXY"] == "off" and captured["env"]["GOFLAGS"] == "-mod=readonly"


@pytest.mark.skipif(sys.platform != "win32", reason="Win32 Job Object / CreateProcess launch shape: ctypes.wintypes and subprocess.CREATE_NO_WINDOW exist only on Windows")
def test_job_has_memory_process_and_cpu_limits(monkeypatch):
    captured = {}
    def set_limits(job, kind, pointer, size):
        info = pointer._obj
        captured.update(flags=info.BasicLimitInformation.LimitFlags,
                        processes=info.BasicLimitInformation.ActiveProcessLimit,
                        cpu=info.BasicLimitInformation.PerJobUserTimeLimit,
                        memory=info.JobMemoryLimit)
        return True
    kernel = SimpleNamespace(CreateJobObjectW=lambda *a: 1, SetInformationJobObject=set_limits,
                             AssignProcessToJobObject=lambda *a: True, CloseHandle=lambda *a: None)
    monkeypatch.setitem(sb._assign_job.__globals__, "_kernel32", lambda: kernel)
    sb._assign_job(SimpleNamespace(_handle=1))
    assert captured["flags"] & 0x200 and captured["memory"] > 0
    assert captured["flags"] & 0x8 and 0 < captured["processes"] <= 32
    assert captured["flags"] & 0x4 and captured["cpu"] > 0


@pytest.mark.skipif(sys.platform != "win32", reason="Win32 Job Object / CreateProcess launch shape: ctypes.wintypes and subprocess.CREATE_NO_WINDOW exist only on Windows")
def test_shared_windows_launch_assigns_before_resume(monkeypatch):
    events = []
    proc = SimpleNamespace(pid=1, _handle=1, stdout=None, stderr=None, kill=lambda: events.append("kill"))
    monkeypatch.setattr(pc, "IS_WINDOWS", True)
    def popen(*a, **kw):
        assert kw["creationflags"] & pc._CREATE_SUSPENDED
        events.append("suspended")
        return proc
    monkeypatch.setattr(pc.subprocess, "Popen", popen)
    def assign(*a):
        events.append("assign")
        return 1, ""
    monkeypatch.setattr(pc, "_assign_job", assign)
    monkeypatch.setattr(pc, "_resume_process", lambda *a: events.append("resume"))
    pc.spawn_contained(["fixture"], {}, timeout=1)
    assert events == ["suspended", "assign", "resume"]


def test_posix_launch_uses_isolated_bootstrap_in_new_session(monkeypatch):
    captured = {}
    def popen(argv, **kwargs):
        captured.update(argv=argv, kwargs=kwargs)
        return SimpleNamespace(pid=1)
    monkeypatch.setattr(pc, "IS_WINDOWS", False)
    monkeypatch.setattr(pc.subprocess, "Popen", popen)
    original_env = {"PATH": "fixture-tools"}
    pc.spawn_contained(["fixture", "arg"], {"cwd": "fixture-work", "env": original_env}, timeout=1)
    argv = captured["argv"]
    assert argv[:4] == [sys.executable, "-I", "-S", "-B"]
    assert Path(argv[4]).name == "_posix_exec_limits.py"
    assert argv[-2:] == ["fixture", "arg"]
    assert captured["kwargs"]["start_new_session"] is True
    assert "preexec_fn" not in captured["kwargs"] and captured["kwargs"]["env"] is original_env


def test_execution_opt_in_warns_and_unknown_backend_refuses(monkeypatch, capsys):
    monkeypatch.delenv("ORRERY_EXEC_ISOLATION", raising=False)
    require_execution_permission(True)
    assert "WARNING" in capsys.readouterr().err
    monkeypatch.setenv("ORRERY_EXEC_ISOLATION", "unknown")
    with pytest.raises(ExecutionRefused, match="unsupported"):
        require_execution_permission(True)


def test_php_harness_prints_real_newline_and_enables_assertions(monkeypatch, tmp_path):
    source = ex.append_completion_token("php", "<?php assert(1 == 1); ?>", "fixture-token")
    assert source.endswith('echo "fixture-token\\n";\n')
    assert "?>" not in source
    captured = {}
    def fake(argv, *args):
        captured["argv"] = argv
    monkeypatch.setattr(ex, "_run_only", fake)
    ex._exec_php(source, str(tmp_path), {"php": ex.Toolchain(True, "fixture", "php", {})}, 1, 1, 100)
    assert "zend.assertions=1" in captured["argv"] and "assert.exception=1" in captured["argv"]


def test_go_completion_wrapper_is_unique():
    source = ex.append_completion_token("go", "package sample\n", "fixture-token")
    assert source.count("func TestMain(") == 1
    assert source.index("m.Run()") < source.index('orreryfmt.Println("fixture-token")')
    with pytest.raises(ValueError, match="TestMain"):
        ex.append_completion_token("go", source, "another-token")


def test_setup_failure_hides_temp_root_and_account(monkeypatch, tmp_path):
    monkeypatch.setattr(sb, "_host_user", lambda: "fixtureowner")
    monkeypatch.setattr(sb, "_toolchain_roots", lambda: ())
    with sb.Sandbox(root=tmp_path) as box:
        private = "/".join(("C:", "Users", "fixtureowner", "private"))
        failure = SimpleNamespace(returncode=1, stderr=f"{box.root}/file {private}".encode())
        monkeypatch.setattr(sb.subprocess, "run", lambda *a, **k: failure)
        with pytest.raises(sb.SandboxError) as caught:
            box._setup_step({"argv": ["fixture"]})
        assert str(box.root) not in str(caught.value) and "fixtureowner" not in str(caught.value)


def test_benign_early_exit_does_not_pass():
    result = ex.run_program("py", "raise SystemExit(0)\n", allow_unsandboxed_exec=True)
    assert not result.passed and result.status == "fail"


def test_registered_backend_runs_tooluse_without_native_launch(monkeypatch, tmp_path):
    from orrery import execution_guard as guard
    received = []
    def backend(**request):
        if request["kind"] == "capabilities":
            return {"languages": {}, "shells": {"bash": "fixture"}}
        received.append(request)
        private = "/".join(("C:", "Users", "fixtureowner", "file"))
        return {"exit": 0, "stdout": private, "stderr": "", "timed_out": False, "truncated": False}
    monkeypatch.setenv("ORRERY_EXEC_ISOLATION", "fixture")
    monkeypatch.setitem(guard.ISOLATION_BACKENDS, "fixture", backend)
    monkeypatch.setattr(sb, "_host_user", lambda: "fixtureowner")
    box = SimpleNamespace(workdir=tmp_path, listing=lambda: [], env_extra={}, needs=(), hide=(),
                          _clean=lambda text, *a: sb.anonymize(text),
                          run=lambda *a, **k: pytest.fail("native execution reached"))
    task = SimpleNamespace(id="fixture", family="fixture", prompt="fixture",
                           sandbox=lambda: contextlib.nullcontext(box), verify=lambda *a: (True, ""))
    replies = iter((protocol.render_call("run", {"shell": "bash", "script": "echo benign"}),
                    protocol.final_call("done")))
    episode = ev.run_episode(lambda messages: next(replies), task, keep_transcript=True)
    assert episode.success and received[0]["kind"] == "tooluse"
    assert received[0]["script"] == "echo benign"
    assert "fixtureowner" not in episode.transcript[-2]["content"]


def test_registered_backend_uses_host_nonce_judging_without_native_launch(monkeypatch):
    from orrery import execution_guard as guard
    import re
    calls = []
    def backend(**request):
        calls.append(request)
        token = re.search(r"ORRERY_COMPLETE_[0-9a-f]+", request["source"])[0]
        stdout = token + "\n" if len(calls) == 1 else "ordinary output\n"
        return None, ex.ProcOutcome(0, stdout, "", False, 0, None)
    monkeypatch.setenv("ORRERY_EXEC_ISOLATION", "fixture")
    monkeypatch.setitem(guard.ISOLATION_BACKENDS, "fixture", backend)
    monkeypatch.setattr(ex, "detect_toolchains", lambda: pytest.fail("native discovery reached"))
    monkeypatch.setitem(ex._EXECUTORS, "py", lambda *a: pytest.fail("native execution reached"))
    assert ex.run_program("py", "assert 1 == 1\n").passed
    assert not ex.run_program("py", "assert 1 == 1\n").passed
    assert calls[0]["kind"] == "multilang"
    monkeypatch.setitem(guard.ISOLATION_BACKENDS, "fixture", lambda **request: (None, None))
    with pytest.raises(ExecutionRefused, match="outcome"):
        ex.run_program("py", "assert 1 == 1\n")
    def failed_backend(**request):
        raise OSError("fixture failure")
    monkeypatch.setitem(guard.ISOLATION_BACKENDS, "fixture", failed_backend)
    with pytest.raises(ExecutionRefused, match="backend execution failed"):
        ex.run_program("py", "assert 1 == 1\n")
