"""Benign adapter fixtures for the execution boundary contract."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "orrery-zero"))
sys.path.insert(0, str(ROOT / "orrery-zero/eval/multilang"))
from orrery import execution_guard as guard
from tooluse import protocol
from tooluse import sandbox as sb
from tooluse import eval_tooluse
import executors as ex
import run_multilang_eval as rme


def _supports_bash(execute):
    def backend(**request):
        if request["kind"] == "capabilities":
            return {"languages": {}, "shells": {"bash": "fixture bash"}}
        return execute(**request)
    return backend


def test_guest_shell_works_without_host_discovery(monkeypatch, tmp_path):
    def adapter(**request):
        if request["kind"] == "capabilities":
            return {"languages": {}, "shells": {"pwsh": "fixture pwsh"}}
        assert request["env"] == {"FIXTURE_KEY": "sample"}
        assert request["needs"] == ("git",)
        assert request["hide"] == ("jq",)
        return {"exit": 0, "stdout": b"done", "stderr": b"", "timed_out": False, "truncated": False}

    with sb.Sandbox(root=tmp_path, needs=("git",), hide=("jq",), env={"FIXTURE_KEY": "sample"}) as box:
        monkeypatch.setattr(box, "build_env", lambda *args: pytest.fail("host shell discovery reached"))
        assert protocol.execute_call(box, "run", {"shell": "pwsh", "script": "echo fixture"},
                                     execution_backend=adapter)["stdout"] == "done"
        with pytest.raises(guard.ExecutionRefused, match="shell"):
            protocol.execute_call(box, "run", {"shell": "bash", "script": "echo fixture"},
                                  execution_backend=adapter)


@pytest.mark.parametrize("run_limit,compile_limit", [(float("nan"), 1), (1, float("inf")), (0, 1), (1e308, 1e308)])
def test_backend_requires_finite_positive_deadline(monkeypatch, run_limit, compile_limit):
    monkeypatch.setenv("ORRERY_EXEC_ISOLATION", "fixture")
    monkeypatch.setitem(guard.ISOLATION_BACKENDS, "fixture", lambda **kw: pytest.fail("invalid deadline dispatched"))
    with pytest.raises(ValueError, match="timeout"):
        ex.run_program("py", "assert True", timeout=run_limit, compile_timeout=compile_limit)


@pytest.mark.parametrize("selection", ["", " \t\n"])
@pytest.mark.parametrize("allow", [False, True])
def test_explicit_empty_isolation_refuses(monkeypatch, selection, allow):
    monkeypatch.setenv("ORRERY_EXEC_ISOLATION", selection)
    with pytest.raises(guard.ExecutionRefused, match="empty"):
        guard.require_execution_permission(allow)


def test_invalid_selection_refuses_oracle_before_task_setup(monkeypatch):
    monkeypatch.setenv("ORRERY_EXEC_ISOLATION", "  ")
    task = SimpleNamespace(id="fixture", prompt="fixture", family="fixture",
                           sandbox=lambda: pytest.fail("task setup reached"))
    oracle = eval_tooluse.oracle_policy([task])
    with pytest.raises(guard.ExecutionRefused, match="empty"):
        eval_tooluse.run_episode(oracle, task)


def test_oracle_default_shell_uses_guest_capabilities(monkeypatch):
    monkeypatch.setenv("ORRERY_EXEC_ISOLATION", "fixture")
    monkeypatch.setitem(guard.ISOLATION_BACKENDS, "fixture", lambda **kw: {
        "languages": {}, "shells": {"pwsh": "fixture pwsh"},
    })
    task = eval_tooluse.T.generate("csv_sum", 1)
    monkeypatch.setattr(task, "shells", lambda: pytest.fail("host shell discovery reached"))
    oracle = eval_tooluse.oracle_policy([task])
    messages = [{"role": "system", "content": ""}, {"role": "user", "content": task.prompt}]
    call = eval_tooluse.formats.parse_tool_calls(oracle(messages))[0]
    assert call["arguments"]["shell"] == "pwsh"


def test_backend_toolchain_discovery_drives_eval(monkeypatch, tmp_path):
    calls = []
    def adapter(**request):
        calls.append(request)
        if request["kind"] == "capabilities":
            return {"languages": {"py": "fixture Python"}, "shells": {"bash": "fixture Bash"}}
        token = re.search(r"ORRERY_COMPLETE_[0-9a-f]+", request["source"])[0]
        return None, ex.ProcOutcome(0, token + "\n", "", False, 0, None)
    monkeypatch.setenv("ORRERY_EXEC_ISOLATION", "fixture")
    monkeypatch.setitem(guard.ISOLATION_BACKENDS, "fixture", adapter)
    monkeypatch.setattr(ex, "detect_toolchains", lambda: pytest.fail("host discovery reached"))
    (tmp_path / "py.jsonl").write_text(json.dumps({"name": "fixture", "prompt": "", "tests": "assert True"}) + "\n")
    result = rme.evaluate_language("py", data_dir=tmp_path, limit=None, n=1, tool_timeout=1,
                                  compile_timeout=2, workers=1, completions_for=lambda *a: [""],
                                  only_names=None, ks=(1,), dump=None)
    assert result["pass_at_1"] == 1 and result["toolchain"] == "fixture Python"
    assert calls[-1]["limits"] == {"max_stdout_bytes": ex.DEFAULT_OUTPUT_TAIL,
                                  "max_stderr_bytes": ex.DEFAULT_OUTPUT_TAIL, "wall_time_s": 3.0}


def test_backend_discovery_drives_main_and_self_check(monkeypatch, tmp_path):
    def adapter(**request):
        assert request["kind"] == "capabilities"
        return {"languages": {}, "shells": {}}
    monkeypatch.setenv("ORRERY_EXEC_ISOLATION", "fixture")
    monkeypatch.setitem(guard.ISOLATION_BACKENDS, "fixture", adapter)
    monkeypatch.setattr(ex, "detect_toolchains", lambda: pytest.fail("host discovery reached"))
    with pytest.raises(SystemExit, match="1"):
        rme.main(["--self-check", "--out", str(tmp_path / "report.json")])
    report = json.loads((tmp_path / "report.json").read_text())
    assert not any(row["available"] for row in report["toolchains"].values())


def test_tooluse_backend_receives_limits_and_oversize_refuses_before_clean(monkeypatch, tmp_path):
    seen = []
    @_supports_bash
    def adapter(**request):
        seen.append(request)
        return {"exit": 0, "stdout": "x" * 5000, "stderr": "", "truncated": False, "timed_out": False}
    box = SimpleNamespace(workdir=tmp_path, env_extra={}, needs=(), hide=(),
                          _clean=lambda *a: pytest.fail("oversized output was materialized for cleaning"))
    with pytest.raises(guard.ExecutionRefused, match="limit"):
        protocol.execute_call(box, "run", {"shell": "bash", "script": "echo fixture", "timeout_s": 2},
                              execution_backend=adapter)
    assert seen[0]["limits"] == {"max_stdout_bytes": protocol.OBSERVATION_CHARS,
                                "max_stderr_bytes": protocol.OBSERVATION_CHARS, "wall_time_s": 2.0}


def test_multilang_backend_rejects_oversized_and_late_results(monkeypatch):
    def adapter(**request):
        return None, ex.ProcOutcome(0, "x" * 5000, "", False, 0, None)
    monkeypatch.setenv("ORRERY_EXEC_ISOLATION", "fixture")
    monkeypatch.setitem(guard.ISOLATION_BACKENDS, "fixture", adapter)
    with pytest.raises(guard.ExecutionRefused, match="limit"):
        ex.run_program("py", "assert True")
    ticks = iter((0.0, 10.0, 10.0))
    monkeypatch.setattr(ex.time, "monotonic", lambda: next(ticks))
    monkeypatch.setitem(guard.ISOLATION_BACKENDS, "fixture", lambda **r: (None, ex.ProcOutcome(0, "", "", False, 0, None)))
    with pytest.raises(guard.ExecutionRefused, match="wall"):
        ex.run_program("py", "assert True", timeout=1, compile_timeout=1)


def test_raw_byte_results_are_bounded_before_host_decoding(monkeypatch, tmp_path):
    @_supports_bash
    def tool_adapter(**request):
        return {"exit": 0, "stdout": b"fixture\n", "stderr": b"", "truncated": False, "timed_out": False}
    box = SimpleNamespace(workdir=tmp_path, env_extra={}, needs=(), hide=(), _clean=lambda text, *a: text)
    assert protocol.execute_call(box, "run", {"shell": "bash", "script": "echo fixture"},
                                 execution_backend=tool_adapter)["stdout"] == "fixture\n"
    def language_adapter(**request):
        token = re.search(r"ORRERY_COMPLETE_[0-9a-f]+", request["source"])[0]
        return None, ex.ProcOutcome(0, (token + "\n").encode(), b"", False, 0, None)
    monkeypatch.setenv("ORRERY_EXEC_ISOLATION", "fixture")
    monkeypatch.setitem(guard.ISOLATION_BACKENDS, "fixture", language_adapter)
    assert ex.run_program("py", "assert True").passed
    with pytest.raises(guard.ExecutionRefused, match="limit"):
        guard.bounded_backend_text(b"x" * 5000, 100)


def test_adapter_cannot_raise_host_output_limits(monkeypatch, tmp_path):
    @_supports_bash
    def tool_adapter(**request):
        request["limits"]["max_stdout_bytes"] = 10000
        return {"exit": 0, "stdout": "x" * 5000, "stderr": "", "truncated": False, "timed_out": False}
    box = SimpleNamespace(workdir=tmp_path, env_extra={}, needs=(), hide=(), _clean=lambda text, *a: text)
    with pytest.raises(guard.ExecutionRefused, match="limit"):
        protocol.execute_call(box, "run", {"shell": "bash", "script": "echo fixture"},
                              execution_backend=tool_adapter)
    def language_adapter(**request):
        request["limits"]["max_stdout_bytes"] = 10000
        return None, ex.ProcOutcome(0, "x" * 5000, "", False, 0, None)
    monkeypatch.setenv("ORRERY_EXEC_ISOLATION", "fixture")
    monkeypatch.setitem(guard.ISOLATION_BACKENDS, "fixture", language_adapter)
    with pytest.raises(guard.ExecutionRefused, match="limit"):
        ex.run_program("py", "assert True")


def test_adapter_cannot_raise_host_wall_limit(monkeypatch):
    def language_adapter(**request):
        request["limits"]["wall_time_s"] = 10000
        return None, ex.ProcOutcome(0, "", "", False, 0, None)
    monkeypatch.setenv("ORRERY_EXEC_ISOLATION", "fixture")
    monkeypatch.setitem(guard.ISOLATION_BACKENDS, "fixture", language_adapter)
    ticks = iter((0.0, 10.0, 10.0))
    monkeypatch.setattr(ex.time, "monotonic", lambda: next(ticks))
    with pytest.raises(guard.ExecutionRefused, match="wall"):
        ex.run_program("py", "assert True", timeout=1, compile_timeout=1)


def test_multilang_truncated_stdout_fails_judging_even_with_token(monkeypatch):
    """S2: a backend reporting truncated stdout must fail judging even if the completion token is the last line."""
    def truncated_adapter(**request):
        token = re.search(r"ORRERY_COMPLETE_[0-9a-f]+", request["source"])[0]
        return None, ex.ProcOutcome(0, (token + "\n").encode(), b"", False, 0.0, None, truncated=True)

    monkeypatch.setenv("ORRERY_EXEC_ISOLATION", "fixture")
    monkeypatch.setitem(guard.ISOLATION_BACKENDS, "fixture", truncated_adapter)
    result = ex.run_program("py", "assert True")
    assert not result.passed and result.status == ex.STATUS_FAIL


@pytest.mark.parametrize("bad_truncated", [1, "false", None])
def test_multilang_backend_rejects_non_bool_truncated(monkeypatch, bad_truncated):
    def bad_adapter(**request):
        token = re.search(r"ORRERY_COMPLETE_[0-9a-f]+", request["source"])[0]
        return None, ex.ProcOutcome(0, token + "\n", "", False, 0.0, None, truncated=bad_truncated)

    monkeypatch.setenv("ORRERY_EXEC_ISOLATION", "fixture")
    monkeypatch.setitem(guard.ISOLATION_BACKENDS, "fixture", bad_adapter)
    with pytest.raises(guard.ExecutionRefused, match="invalid process outcomes"):
        ex.run_program("py", "assert True")


def test_multilang_native_truncated_stdout_fails_judging():
    """S2: native run_process sets truncated=True when stdout exceeds tail and fails judging."""
    result = ex.run_program("py", "print('x' * 5000)\n", output_tail=200, allow_unsandboxed_exec=True)
    assert not result.passed and result.status == ex.STATUS_FAIL
