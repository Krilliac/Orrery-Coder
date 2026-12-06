"""Audit lane ``exec`` (2026-12-06): regression tests for the findings fixed in the isolation host/guest modules.

Each test names the audit finding it pins. Everything runs on hand-written fixtures and fakes; no model-written code is executed."""
from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from orrery.exec_isolation import auto, langspec, mapping, wire, wsb  # noqa: E402
from orrery.exec_isolation.guest import bundle, linux_runner  # noqa: E402
from orrery.execution_guard import ExecutionRefused  # noqa: E402
from orrery.tests.exec_isolation_fakes import (fake_home, make_sandbox_root, multilang_request,  # noqa: F401,E402
                                               wsb_config)
from orrery.tests.test_exec_isolation_core import entries_bytes  # noqa: E402
from orrery.tests.test_exec_isolation_wsb import FastClock, make_session, run_py  # noqa: F401,E402

pytestmark = pytest.mark.usefixtures("fake_home")
JOB = "j" * 32


# ------------------------------------------------------------------------------------------------ #36 / #37 / #27 capability probe
def _fake_host(monkeypatch, present: dict[str, int], seen: list | None = None):
    """``present``: absolute executable path -> exit code of its version command. Nothing else exists on the fake host."""
    def which(cmd, path=None):
        return cmd if cmd in present else None

    def run(argv, **kwargs):
        if seen is not None:
            seen.append(argv[0])
        return types.SimpleNamespace(returncode=present[argv[0]], stdout="", stderr="tool 1.2.3\nsecond line\n")
    monkeypatch.setattr(linux_runner.shutil, "which", which)
    monkeypatch.setattr(linux_runner.subprocess, "run", run)


def test_a_toolchain_that_exits_nonzero_is_not_provisioned(monkeypatch):  # audit #36
    _fake_host(monkeypatch, {"/usr/bin/javac": 1, "/usr/bin/java": 0, "/usr/bin/python3": 0})
    languages = linux_runner.capabilities()["languages"]
    assert "java" not in languages
    assert languages["py"] == "tool 1.2.3"  # a version printed on stderr by a tool that exits 0 still counts


def test_java_needs_both_javac_and_java(monkeypatch):  # audit #36
    _fake_host(monkeypatch, {"/usr/bin/javac": 0, "/usr/bin/java": 1})
    assert "java" not in linux_runner.capabilities()["languages"]
    _fake_host(monkeypatch, {"/usr/bin/javac": 0, "/usr/bin/java": 0})
    assert "java" in linux_runner.capabilities()["languages"]


def test_a_tool_outside_usr_bin_is_not_advertised(monkeypatch):  # audit #37 / #27
    """go and node under /usr/local/bin, lua only as lua5.4: the job would exec /usr/bin/<tool>, so none of them is provisioned."""
    _fake_host(monkeypatch, {"/usr/local/bin/go": 0, "/usr/local/bin/node": 0, "/usr/bin/lua5.4": 0, "/usr/bin/bash": 0})
    caps = linux_runner.capabilities()
    assert set(caps["languages"]) == {"sh"} and "bash" in caps["shells"]


def test_every_executable_the_linux_plan_runs_is_one_the_probe_checked(monkeypatch):  # audit #37 / #27 (guard)
    probed = {argv[0] for cmds in linux_runner.LANG_BINARIES.values() for argv in cmds}
    probed |= {argv[0] for cmds in linux_runner.LANG_ALSO.values() for argv in cmds}
    caps = {"languages": {lang: "x" for lang in langspec.LINUX_LANGS}}
    for lang in sorted(langspec.LINUX_LANGS):
        plan = langspec.linux_multilang(multilang_request(lang, source="x"), JOB, caps, {})
        for step in plan.steps:
            exe = step["argv"][0]
            if exe.startswith("/usr/"):
                assert exe in probed, (lang, exe)
    tooluse = langspec.linux_tooluse(dict(shell="bash", script="x", timeout_s=5.0,
                                          limits={"max_stdout_bytes": 100, "max_stderr_bytes": 100, "wall_time_s": 5.0}), JOB, caps, {})
    assert tooluse.steps[0]["argv"][0] in probed


# ------------------------------------------------------------------------------------------------ #61 RLIMIT_CPU
def test_cpu_rlimit_is_a_loose_backstop_scaled_by_cores(monkeypatch):  # audit #61
    calls = {}
    fake = types.SimpleNamespace(RLIMIT_CPU="cpu", RLIMIT_AS="as", RLIMIT_NPROC="nproc", RLIMIT_FSIZE="fsize", RLIMIT_NOFILE="nofile",
                                 RLIMIT_CORE="core", setrlimit=lambda which, value: calls.__setitem__(which, value))
    monkeypatch.setitem(sys.modules, "resource", fake)
    monkeypatch.setattr(os, "setsid", lambda: None, raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 16)
    linux_runner.BwrapExecutor("/job", {})._limits(3.0)()
    soft, hard = calls["cpu"]
    assert soft == hard == 3 * 16 + 10  # a 16-thread JVM can burn 48 CPU seconds inside the 3 wall seconds it was given
    monkeypatch.setattr(os, "cpu_count", lambda: None)
    linux_runner.BwrapExecutor("/job", {})._limits(3.0)()
    assert calls["cpu"] == (13, 13)


# ------------------------------------------------------------------------------------------------ #49 apply_tree rollback
def _swap_fixture(tmp_path):
    root = make_sandbox_root(tmp_path, {"old.txt": "old"})
    (root / "home" / "keep.txt").write_text("home")
    entries = bundle.parse_bundle(entries_bytes((bundle.KIND_DIR, "work", b""), (bundle.KIND_FILE, "work/new.txt", b"new"),
                                                (bundle.KIND_DIR, "home", b"")))
    return root, entries


def _failing_rename(monkeypatch, root: Path, *, fail_dst_of: str, also_fail_restore: bool = False):
    real = os.rename

    def rename(src, dst, *args, **kwargs):
        src, dst = Path(src), Path(dst)
        if src.parent.name.startswith(".stage_") and dst == root / fail_dst_of:
            raise PermissionError(13, "sharing violation", str(dst))
        if also_fail_restore and src.parent.name.startswith(".old_") and dst == root / fail_dst_of:
            raise PermissionError(13, "sharing violation", str(dst))
        return real(src, dst, *args, **kwargs)
    monkeypatch.setattr(os, "rename", rename)
    monkeypatch.setattr(wire.time, "sleep", lambda seconds: None)


def test_a_half_swapped_directory_is_restored_not_deleted_with_the_trash(tmp_path, monkeypatch):  # audit #49
    root, entries = _swap_fixture(tmp_path)
    _failing_rename(monkeypatch, root, fail_dst_of="home")
    with pytest.raises(ExecutionRefused):
        wire.apply_tree(root, entries)
    monkeypatch.undo()
    assert (root / "home" / "keep.txt").read_text() == "home"  # the old home/ came back although its own swap never completed
    assert (root / "work" / "old.txt").read_text() == "old" and not (root / "work" / "new.txt").exists()  # work/ was swapped, then rolled back
    assert sorted(p.name for p in root.iterdir()) == ["home", "tmp", "work"]


def test_trash_is_kept_when_an_old_tree_cannot_be_put_back(tmp_path, monkeypatch):  # audit #49
    root, entries = _swap_fixture(tmp_path)
    _failing_rename(monkeypatch, root, fail_dst_of="home", also_fail_restore=True)
    with pytest.raises(ExecutionRefused):
        wire.apply_tree(root, entries)
    monkeypatch.undo()
    trash = [p for p in root.iterdir() if p.name.startswith(".old_")]
    assert len(trash) == 1 and (trash[0] / "home" / "keep.txt").read_text() == "home"  # the only copy of the previous home/ survives
    assert not [p for p in root.iterdir() if p.name.startswith(".stage_")]


# ------------------------------------------------------------------------------------------------ #57 / #117 liveness and infra failures
def test_one_failed_wsb_list_does_not_abort_the_sample(make_session):  # audit #57
    session, driver = make_session(hang=True)
    session.ensure_ready()
    real, state = driver.list_running, {"calls": 0}

    def flaky():
        state["calls"] += 1
        if state["calls"] == 1:
            raise ExecutionRefused("wsb list timed out")
        return real()
    driver.list_running = flaky
    fast = FastClock()
    session._clock, session._sleep = fast.clock, fast.sleep
    _, outcome = run_py(session, timeout=20.0, compile_timeout=20.0)
    assert state["calls"] > 1 and outcome.timed_out is True  # the guest was silent; the hiccup itself changed nothing
    assert session.summary()["vm_lost_samples"] == 0 and session.summary()["unresponsive_samples"] == 1


def test_a_persistently_failing_wsb_list_fails_only_that_sample_as_infrastructure(make_session):  # audit #57 / #117
    session, driver = make_session(hang=True)
    session.ensure_ready()

    real = driver.list_running

    def broken():
        raise ExecutionRefused("wsb list exited non-zero")
    driver.list_running = broken
    fast = FastClock()
    session._clock, session._sleep = fast.clock, fast.sleep
    compile_outcome, outcome = run_py(session, timeout=20.0, compile_timeout=20.0)
    assert compile_outcome.launch_error == "guest_unresponsive" and compile_outcome.timed_out is False and outcome is None
    assert session.summary()["vm_lost_samples"] == 1 and session.summary()["unresponsive_samples"] == 1
    assert session._needs_restart
    driver.list_running = real  # the replacement VM's own checks must work again


def test_a_vanished_vm_is_an_infrastructure_failure_not_a_candidate_timeout(make_session, tmp_path):  # audit #117
    session, driver = make_session(hang=True)
    session.ensure_ready()
    driver.running = False  # the VM is gone while the guest never answers
    fast = FastClock()
    session._clock, session._sleep = fast.clock, fast.sleep
    compile_outcome, outcome = run_py(session, timeout=20.0, compile_timeout=20.0)
    assert compile_outcome.launch_error == wsb.INFRA_FLAG and compile_outcome.timed_out is False and outcome is None
    summary = session.summary()
    assert summary["vm_lost_samples"] == 1 and summary["unresponsive_samples"] == 1
    # tool-use maps it the same way: an exit of -1 with the flag, never timed_out
    from orrery.tests.exec_isolation_fakes import tooluse_request
    root = make_sandbox_root(tmp_path, {"a.txt": "a"})
    session.ensure_ready()
    driver.running = False
    fast = FastClock()
    session._clock, session._sleep = fast.clock, fast.sleep
    out = wsb.run_tooluse(session, tooluse_request(root, timeout_s=20.0))
    assert out["exit"] == -1 and out["timed_out"] is False and wsb.INFRA_FLAG.encode() in out["stderr"]


def test_a_silent_guest_with_a_live_vm_stays_a_counted_timeout(make_session):  # audit #117
    session, driver = make_session(hang=True)
    session.ensure_ready()
    fast = FastClock()
    session._clock, session._sleep = fast.clock, fast.sleep
    _, outcome = run_py(session, timeout=20.0, compile_timeout=20.0)
    assert outcome.timed_out is True and session.summary()["unresponsive_samples"] == 1 and session.summary()["vm_lost_samples"] == 0


def test_untrusted_multilang_results_are_counted(make_session, monkeypatch):  # audit #117
    session, _driver = make_session()
    monkeypatch.setattr(session, "execute", lambda build, in_bundle_for, wall_s=None: (wire.UNTRUSTED, None, None))
    for _ in range(2):
        wsb.run_multilang(session, multilang_request("py"))
    assert session.summary()["untrusted_multilang_samples"] == 2


def test_close_logs_the_untrusted_multilang_count(make_session, monkeypatch, caplog):  # audit #117
    import logging
    session, _driver = make_session()
    monkeypatch.setattr(session, "execute", lambda build, in_bundle_for, wall_s=None: (wire.UNTRUSTED, None, None))
    wsb.run_multilang(session, multilang_request("py"))
    with caplog.at_level(logging.WARNING, logger="orrery.exec_isolation"):
        session.close()
    assert any("1 multilang sample(s) failed as untrusted" in r.getMessage() for r in caplog.records)


# ------------------------------------------------------------------------------------------------ #58 run timeout
@pytest.mark.parametrize("lang", ["py", "cpp"])
def test_run_step_keeps_its_requested_timeout_when_the_wall_budget_has_room(tmp_path, lang):  # audit #58
    request = multilang_request(lang, source="x", timeout=2.0, compile_timeout=10.0)
    request["limits"]["wall_time_s"] = 40.0
    caps = {"languages": {lang: "x"}}
    for plan in (langspec.linux_multilang(request, JOB, caps, {}), langspec.win_multilang(wsb_config(tmp_path), request, JOB)):
        assert plan.steps[-1]["label"] == "run" and plan.steps[-1]["timeout_s"] == 2.0  # was 0.1 s


def test_a_short_run_after_a_compile_step_keeps_most_of_its_timeout(tmp_path):  # audit #58 (the shape the real caller builds)
    request = multilang_request("cpp", source="x", timeout=2.0, compile_timeout=10.0)
    assert request["limits"]["wall_time_s"] == 12.0  # executors.py sends wall = timeout + compile_timeout
    caps = {"languages": {"cpp": "x"}}
    for plan in (langspec.linux_multilang(request, JOB, caps, {}), langspec.win_multilang(wsb_config(tmp_path), request, JOB)):
        run_t = plan.steps[-1]["timeout_s"]
        assert 1.5 <= run_t < 2.0  # was 0.1 s: wall - margin - compile limit = 0


def test_run_step_is_shortened_in_proportion_when_the_wall_budget_is_short(tmp_path):  # audit #58
    request = multilang_request("cpp", source="x", timeout=30.0, compile_timeout=10.0)
    request["limits"]["wall_time_s"] = 20.0
    plan = langspec.linux_multilang(request, JOB, {"languages": {"cpp": "x"}}, {})
    assert plan.steps[1]["timeout_s"] == pytest.approx(30.0 * (20.0 - langspec.margin(20.0)) / 40.0)  # 13.5 s of the requested 30 s
    request["limits"]["wall_time_s"] = 0.1  # a hopeless budget still floors at 0.1 s
    plan = langspec.linux_multilang(request, JOB, {"languages": {"cpp": "x"}}, {})
    assert plan.steps[1]["timeout_s"] == 0.1
    assert langspec.run_timeout(5.0, 100.0, 0.0) == 5.0  # nothing to compile: the full timeout when it fits


# ------------------------------------------------------------------------------------------------ #1 result JSON cap
def test_output_limits_whose_result_cannot_fit_the_transfer_cap_are_refused():  # audit #1
    request = {"limits": {"max_stdout_bytes": 4 << 20, "max_stderr_bytes": 4 << 20, "wall_time_s": 10.0}}
    with pytest.raises(ExecutionRefused, match="too large"):
        langspec._limits(request)
    request["limits"].update(max_stdout_bytes=4000, max_stderr_bytes=4000)
    assert langspec._limits(request)[:2] == (4000, 4000)


def test_the_largest_accepted_limit_really_fits_the_result_cap():  # audit #1 (guard: build the worst-case JSON, do not trust the formula)
    low, high = 1, 4 << 20
    while low < high:  # largest equal out == err the planner accepts
        mid = (low + high + 1) // 2
        try:
            langspec._limits({"limits": {"max_stdout_bytes": mid, "max_stderr_bytes": mid, "wall_time_s": 10.0}})
            low = mid
        except ExecutionRefused:
            high = mid - 1
    chunk = base64.b64encode(b"\xff" * low).decode("ascii")
    step = {"label": "compile", "skipped": False, "exit": 0, "timed_out": False, "truncated": False, "stdout_b64": chunk, "stderr_b64": chunk,
            "seconds": 1.5, "launch_error": None}
    result = {"proto": 1, "job": JOB, "status": "ok", "error": "", "steps": [dict(step) for _ in range(langspec.MAX_JOB_STEPS)], "dirty": False,
              "dirty_reasons": ["x" * 100] * 8, "bundle": {"present": False, "overflow": False, "dropped": 0, "size": 0, "sha256": ""}}
    assert len(json.dumps(result)) <= wire.MAX_RESULT_JSON


# ------------------------------------------------------------------------------------------------ #60 git config credentials
def _tree(tmp_path, rel: str, text: str) -> Path:
    root = tmp_path / "toolchain"
    target = root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text)
    return root


@pytest.mark.parametrize("rel", [".git/config", "etc/.gitconfig", "etc/gitconfig", ".gitmodules", "sub/.git/modules/x/config"])
def test_a_credentialed_remote_url_in_a_git_config_is_refused(tmp_path, rel):  # audit #60
    root = _tree(tmp_path, rel, '[remote "origin"]\n\turl = https://ghp_abc123@github.com/o/r.git\n')
    with pytest.raises(ExecutionRefused, match="git config"):
        mapping._scan(root)


@pytest.mark.parametrize("rel", ["foo.git/config", "pkg/mod/cache/vcs/0123abcd/config"])
def test_a_bare_repository_config_is_scanned_too(tmp_path, rel):  # audit #60
    root = _tree(tmp_path, rel, '[remote "origin"]\n\turl = https://ghp_abc123@github.com/o/r.git\n')
    (root / rel).parent.joinpath("objects").mkdir()
    (root / rel).parent.joinpath("HEAD").write_text("ref: refs/heads/main\n")
    with pytest.raises(ExecutionRefused, match="git config"):
        mapping._scan(root)


@pytest.mark.parametrize("header", ["AUTHORIZATION: basic eC1hY2Nlc3MtdG9rZW46Z2hzX2FiYw==", "Authorization: bearer ghs_abc"])
def test_an_authorization_extraheader_in_a_git_config_is_refused(tmp_path, header):  # audit #60 (what actions/checkout writes)
    root = _tree(tmp_path, ".git/config", '[http "https://github.com/"]\n\textraheader = %s\n' % header)
    with pytest.raises(ExecutionRefused, match="git config"):
        mapping._scan(root)


def test_a_non_credential_extraheader_passes(tmp_path):  # audit #60
    mapping._scan(_tree(tmp_path, ".git/config", '[http]\n\textraheader = X-Trace: 1\n'))


def test_git_configs_without_credentials_pass(tmp_path):  # audit #60
    root = _tree(tmp_path, ".git/config", '[remote "origin"]\n\turl = https://github.com/o/r.git\n[remote "ssh"]\n\turl = ssh://git@github.com/o/r.git\n')
    mapping._scan(root)
    plain = _tree(tmp_path / "other", "etc/config", "url = https://user@example.com/x\n")  # an unrelated file named config is not a git config
    mapping._scan(plain)


# ------------------------------------------------------------------------------------------------ #5 auto warm-up
def test_a_surprise_error_in_one_probe_does_not_hide_the_other_backend(monkeypatch):  # audit #5
    from orrery.exec_isolation import wsl

    def boom():
        raise RuntimeError("driver exploded")
    linux = types.SimpleNamespace(capabilities=lambda: {"languages": {"py": "3"}, "shells": {}}, ensure_ready=lambda: None)
    monkeypatch.setattr(wsb, "get_session", boom)
    monkeypatch.setattr(wsl, "get_session", lambda: linux)
    assert auto.auto_backend(kind="capabilities")["languages"] == {"py": "3"}


def test_an_unexpected_probe_failure_is_logged(monkeypatch, caplog):  # audit #5 (a broken backend must be diagnosable)
    import logging

    def boom():
        raise RuntimeError("driver exploded")
    monkeypatch.setattr(wsb, "get_session", boom)
    with caplog.at_level(logging.WARNING, logger="orrery.exec_isolation"):
        assert auto._safe(lambda: wsb.get_session().capabilities())[0] is None
    assert any("driver exploded" in (r.exc_text or "") or r.exc_info for r in caplog.records)


def test_execution_guard_calls_warm_up_without_a_job_so_both_backends_are_probed(monkeypatch):  # audit #5 (pins the DEFERRED half)
    """The only production caller (``execution_guard``'s adapter) passes no kind/lang, so ``warm_up()`` still probes both backends. Per-job routing
    in ``auto._warm(kind, lang)`` is dormant until that adapter forwards the request; this test fails when it does, to be replaced."""
    from orrery.exec_isolation import wsl
    from orrery.execution_guard import ISOLATION_BACKENDS
    calls = []
    caps = lambda name: (lambda: calls.append(name) or {"languages": {"py": "3"}, "shells": {}})  # noqa: E731
    monkeypatch.setattr(wsb, "get_session", lambda: types.SimpleNamespace(capabilities=caps("wsb"), ensure_ready=lambda: calls.append("wsb-ready")))
    monkeypatch.setattr(wsl, "get_session", lambda: types.SimpleNamespace(capabilities=caps("wsl"), ensure_ready=lambda: calls.append("wsl-ready")))
    ISOLATION_BACKENDS["auto"].warm_up()
    assert sorted(calls) == ["wsb", "wsl"]


def test_warm_up_prepares_only_the_backend_the_job_uses(monkeypatch):  # audit #5
    from orrery.exec_isolation import wsl
    ready = []
    make = lambda name: types.SimpleNamespace(ensure_ready=lambda: ready.append(name),  # noqa: E731
                                              capabilities=lambda: ready.append(name + "-caps") or {"languages": {}, "shells": {}})
    monkeypatch.setattr(wsb, "get_session", lambda: make("wsb"))
    monkeypatch.setattr(wsl, "get_session", lambda: make("wsl"))
    auto._warm("multilang", "py")
    auto._warm("multilang", "ps1")
    auto._warm("tooluse")
    assert ready == ["wsl", "wsb", "wsb"]
    ready.clear()
    with pytest.raises(ExecutionRefused):
        auto._warm()  # no job given: both are probed through capabilities (and neither offers anything here)
    assert sorted(ready) == ["wsb-caps", "wsl-caps"]
