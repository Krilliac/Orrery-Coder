"""WSL backend with a fake WSL layer: verification of the locked-down distro, job round trip over the framed stream,
hostile reply frames, timeouts, refusal of Windows-only work. No wsl.exe, no distro and no model code is involved."""
from __future__ import annotations

import hashlib
import io
import json
import struct
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from orrery.exec_isolation import config, wire, wsl  # noqa: E402
from orrery.exec_isolation.guest import jobcore, linux_runner  # noqa: E402
from orrery.execution_guard import ExecutionRefused  # noqa: E402
from orrery.tests.exec_isolation_fakes import (FakeWslTransport, ScriptedExecutor, echo_token_script, make_sandbox_root,  # noqa: E402
                                               multilang_request, tooluse_request, wsl_config)


@pytest.fixture
def make_session(tmp_path, monkeypatch):
    monkeypatch.setattr(wsl, "_lock_dir", lambda: tmp_path)
    sessions = []

    def factory(*, executor=None, cfg=None, **transport_kw):
        for old in sessions:  # one process, one distro lock: the previous session of this test lets go of it
            old.close()
        transport = FakeWslTransport(tmp_path, executor or ScriptedExecutor(echo_token_script), **transport_kw)
        session = wsl.WslSession(cfg or wsl_config(), transport)
        sessions.append(session)
        wsl.set_session(session)
        return session, transport
    yield factory
    wsl.set_session(None)
    for session in sessions:
        session.close()


# ------------------------------------------------------------------------------------------------ verification
def test_capabilities_come_from_the_verified_distro(make_session):
    session, transport = make_session()
    caps = wsl.wsl_backend(kind="capabilities")
    assert set(caps["shells"]) == {"bash"} and {"py", "sh", "cpp"} <= set(caps["languages"]) and "ps1" not in caps["languages"]
    assert session.verifications == 1
    wsl.wsl_backend(kind="capabilities")
    assert session.verifications == 1  # verified once per batch, not per call


@pytest.mark.parametrize("check", sorted(wsl.EXPECTED_CHECKS))
def test_every_failed_self_check_refuses(make_session, check):
    checks = {k: True for k in wsl.EXPECTED_CHECKS}
    checks[check] = False
    make_session(checks=checks)
    with pytest.raises(ExecutionRefused, match=check):
        wsl.wsl_backend(kind="capabilities")


def test_selfcheck_with_missing_or_extra_checks_refuses(make_session):
    make_session(checks={"no_mnt_c": True})
    with pytest.raises(ExecutionRefused, match="self-check"):
        wsl.wsl_backend(kind="capabilities")


@pytest.mark.parametrize("distros,message", [
    ([("Ubuntu-24.04", True, 2)], "does not exist"),
    ([("orrery-exec", True, 2)], "default"),
    ([("orrery-exec", False, 1)], "WSL2"),
])
def test_wrong_distro_state_refuses(make_session, distros, message):
    make_session(distros=distros)
    with pytest.raises(ExecutionRefused, match=message):
        wsl.wsl_backend(kind="capabilities")


@pytest.mark.parametrize("name", ["Ubuntu-24.04", "Ubuntu", "debian", "docker-desktop"])
def test_the_owners_everyday_distro_is_never_used(make_session, name):
    make_session(cfg=wsl_config(distro=name), distros=[(name, False, 2)])
    with pytest.raises(ExecutionRefused, match="dedicated"):
        wsl.wsl_backend(kind="capabilities")


def test_pinned_runner_hash_is_compared_with_what_the_host_sends(make_session):
    make_session(cfg=wsl_config(runner_sha256="f" * 64))
    with pytest.raises(ExecutionRefused, match="pinned version"):
        wsl.wsl_backend(kind="capabilities")
    make_session(cfg=wsl_config(runner_sha256=wsl.runner_sha256()))
    assert wsl.wsl_backend(kind="capabilities")["shells"]


def test_garbage_capabilities_refuse(make_session):
    make_session(capabilities={"languages": [], "shells": {}, "extra": 1})
    with pytest.raises(ExecutionRefused, match="invalid capabilities"):
        wsl.wsl_backend(kind="capabilities")


# ------------------------------------------------------------------------------------------------ jobs
def test_multilang_round_trip_over_the_stream(make_session, monkeypatch):
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("native process"))
    session, transport = make_session()
    compile_outcome, run_outcome = wsl.wsl_backend(**multilang_request("py"))
    assert compile_outcome is None and run_outcome.returncode == 0 and run_outcome.stdout.startswith(b"ORRERY_COMPLETE_")
    assert transport.calls[-1][-1] == "--run"


def test_compiled_language_has_a_compile_and_a_run_step(make_session):
    executor = ScriptedExecutor(lambda a, c, e, t: jobcore.StepOutcome(0, stdout=b"built" if "-o" in a else b"ran"))
    make_session(executor=executor)
    compile_outcome, run_outcome = wsl.wsl_backend(**multilang_request("cpp", source="int main(){}"))
    assert compile_outcome.stdout == b"built" and run_outcome.stdout == b"ran"
    assert executor.calls[0]["argv"][0] == "/usr/bin/g++" and executor.calls[1]["argv"] == ["/sandbox/work/main"]


def test_tooluse_round_trip_returns_the_tree_and_uses_posix_layout(make_session, tmp_path):
    def script(argv, cwd, env, timeout):
        Path(cwd, "out.txt").write_text("written in the distro")
        return jobcore.StepOutcome(3, stdout=b"hello\n", stderr=b"warn")
    executor = ScriptedExecutor(script)
    make_session(executor=executor)
    root = make_sandbox_root(tmp_path, {"in.txt": "host file"})
    result = wsl.wsl_backend(**tooluse_request(root, "bash", "echo hello", needs=("git",)))
    assert result == {"exit": 3, "stdout": b"hello\n", "stderr": b"warn", "truncated": False, "timed_out": False}
    assert (root / "work" / "out.txt").read_text() == "written in the distro" and (root / "work" / "in.txt").exists()
    call = executor.calls[0]
    assert call["argv"][:3] == ["/usr/bin/bash", "--noprofile", "--norc"] and call["env"]["HOME"] == "/sandbox/home"
    assert call["env"]["PATH"] == "/usr/local/bin:/usr/bin:/bin"


def test_the_request_stream_contains_no_host_paths(make_session, tmp_path):
    seen = []
    session, transport = make_session()
    original = transport.call
    transport.call = lambda args, stdin, *a: (seen.append(stdin), original(args, stdin, *a))[1]
    root = make_sandbox_root(tmp_path)
    wsl.wsl_backend(**tooluse_request(root))
    assert seen and all(str(tmp_path).encode() not in blob for blob in seen)
    assert seen[-1][len(wsl.runner_blob()):].startswith(linux_runner.REQUEST_MAGIC)


@pytest.mark.parametrize("request_", [
    tooluse_request(Path("."), "cmd"), tooluse_request(Path("."), "pwsh"),
    tooluse_request(Path("."), "bash", needs=("csharp",)), multilang_request("ps1"), multilang_request("cs"),
])
def test_windows_only_work_is_refused_not_run(make_session, tmp_path, request_):
    make_session()
    if request_["kind"] == "tooluse":
        request_["workdir"] = str(make_sandbox_root(tmp_path) / "work")
    with pytest.raises(ExecutionRefused, match="needs windows-sandbox"):
        wsl.wsl_backend(**request_)


def test_language_missing_from_the_distro_is_refused(make_session):
    make_session()
    with pytest.raises(ExecutionRefused, match="not provisioned"):
        wsl.wsl_backend(**multilang_request("rb"))


def test_timeout_terminates_the_distro_and_verifies_again(make_session):
    session, transport = make_session(hang=True)
    _, outcome = wsl.wsl_backend(**multilang_request("py"))
    assert outcome.timed_out is True and outcome.returncode is None
    transport.hang = False
    _, outcome = wsl.wsl_backend(**multilang_request("py"))
    assert outcome.returncode == 0 and session.verifications == 2 and transport.terminations >= 1


def test_batch_limit_triggers_termination_and_reverification(make_session):
    session, transport = make_session(cfg=wsl_config(max_batch_jobs=2))
    for _ in range(3):
        wsl.wsl_backend(**multilang_request("py"))
    assert session.verifications == 2 and transport.terminations == 2  # one when the new session starts, one at the batch limit


def test_dirty_result_triggers_reverification(make_session):
    executor = ScriptedExecutor()
    executor.script = lambda a, c, e, t: (executor.dirty.append("process-survived-kill"), jobcore.StepOutcome(0))[1]
    session, _ = make_session(executor=executor)
    wsl.wsl_backend(**multilang_request("py"))
    wsl.wsl_backend(**multilang_request("py"))
    assert session.verifications == 2


# ------------------------------------------------------------------------------------------------ hostile replies
def frame(spec, result, bundle=b"", *, nonce=None, corrupt=None):
    body = json.dumps(result).encode()
    digest = hashlib.sha256(body + bundle).digest()
    data = (nonce or spec["nonce"]).encode() + struct.pack("<IQ", len(body), len(bundle)) + body + bundle + digest
    return corrupt(data) if corrupt else data


def valid_result(spec):
    steps = [{"label": s["label"], "skipped": False, "exit": 0, "timed_out": False, "truncated": False, "stdout_b64": "",
              "stderr_b64": "", "seconds": 0.1, "launch_error": None} for s in spec["steps"]]
    return {"proto": 1, "job": spec["job"], "status": "ok", "error": "", "steps": steps, "dirty": False, "dirty_reasons": [],
            "bundle": {"present": False, "overflow": False, "dropped": 0, "size": 0, "sha256": ""}}


def forged(mutator):
    return lambda reply, spec: mutator(spec)


@pytest.mark.parametrize("name,mutator", [
    ("empty", lambda spec: b""),
    ("no nonce", lambda spec: b"just noise"),
    ("wrong nonce", lambda spec: frame(spec, valid_result(spec), nonce="0" * 32)),
    ("duplicate frame", lambda spec: frame(spec, valid_result(spec)) * 2),
    ("bad checksum", lambda spec: frame(spec, valid_result(spec), corrupt=lambda d: d[:-1] + bytes([d[-1] ^ 1]))),
    ("truncated", lambda spec: frame(spec, valid_result(spec), corrupt=lambda d: d[:-20])),
    ("trailing bytes", lambda spec: frame(spec, valid_result(spec), corrupt=lambda d: d + b"x")),
    ("huge declared json", lambda spec: spec["nonce"].encode() + struct.pack("<IQ", 2 ** 31, 0) + b"x" * 40),
    ("huge declared bundle", lambda spec: spec["nonce"].encode() + struct.pack("<IQ", 2, 2 ** 40) + b"{}" + b"x" * 40),
    ("other job", lambda spec: frame(spec, {**valid_result(spec), "job": "0" * 32})),
    ("surprise bundle", lambda spec: frame(spec, valid_result(spec), b"ORB1\x00\x00\x00\x00")),
])
def test_hostile_reply_frames_are_refused(make_session, name, mutator):
    session, transport = make_session(reply_mutator=forged(mutator))
    compile_outcome, run_outcome = wsl.wsl_backend(**multilang_request("py"))  # the sample fails; the run goes on
    assert compile_outcome.launch_error == "untrusted_result" and run_outcome is None
    assert session._verified_jobs is None  # the distro is verified again before the next job


def test_a_reply_cannot_smuggle_files_outside_the_sandbox_tree(make_session, tmp_path):
    from orrery.exec_isolation.guest import bundle
    escape = bundle.serialize([bundle.Entry(bundle.KIND_FILE, "scripts/evil.sh", b"x")])

    def mutate(spec):
        result = valid_result(spec)
        result["bundle"] = {"present": True, "overflow": False, "dropped": 0, "size": len(escape), "sha256": hashlib.sha256(escape).hexdigest()}
        return frame(spec, result, escape)
    make_session(reply_mutator=forged(mutate))
    root = make_sandbox_root(tmp_path, {"keep.txt": "k"})
    outcome = wsl.wsl_backend(**tooluse_request(root))
    assert outcome["exit"] == -1 and b"untrusted_result" in outcome["stderr"]
    assert (root / "work" / "keep.txt").exists()


# ------------------------------------------------------------------------------------------------ the real transport (fake Popen)
class FakePopen:
    instances = []

    def __init__(self, argv, **kw):
        self.argv, self.kw = argv, kw
        self.stdin = io.BytesIO()
        self.stdin.close = lambda: None
        self.stdout = io.BufferedReader(io.BytesIO(FakePopen.output))
        self.returncode, self.killed = 0, False
        FakePopen.instances.append(self)

    def wait(self, timeout=None):
        return 0

    def kill(self):
        self.killed = True


def test_transport_builds_the_expected_command_line(monkeypatch):
    FakePopen.instances, FakePopen.output = [], b"abc"
    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    result = wsl.WslTransport(wsl_config()).call(["/usr/bin/python3", "x"], b"in", 5, 100)
    proc = FakePopen.instances[0]
    assert proc.argv == ["wsl.exe", "-d", "orrery-exec", "--user", "orrery", "--exec", "/usr/bin/python3", "x"]
    assert result.stdout == b"abc" and not result.overflow and proc.stdin.getvalue() == b"in"


def test_transport_caps_stdout(monkeypatch):
    FakePopen.instances, FakePopen.output = [], b"x" * 5000
    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    result = wsl.WslTransport(wsl_config()).call(["a"], b"", 5, 100)
    assert result.overflow and FakePopen.instances[0].killed


def test_distro_listing_parses_utf16_output(monkeypatch):
    text = "  NAME            STATE           VERSION\r\n* Ubuntu-24.04    Stopped         2\r\n  orrery-exec     Running         2\r\n"
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, text.encode("utf-16-le"), b""))
    assert wsl.WslTransport(wsl_config()).distros() == [("Ubuntu-24.04", True, 2), ("orrery-exec", False, 2)]


# ------------------------------------------------------------------------------------------------ the in-distro runner
def test_runner_request_parsing_is_strict():
    good = linux_runner.REQUEST_MAGIC + struct.pack("<IQ", 2, 0) + b"{}"
    assert linux_runner.read_request(io.BytesIO(good)) == ({}, b"")
    for bad in (b"", b"XXXXXXXX" + struct.pack("<IQ", 2, 0) + b"{}", linux_runner.REQUEST_MAGIC + struct.pack("<IQ", 2 ** 31, 0),
                linux_runner.REQUEST_MAGIC + struct.pack("<IQ", 10, 0) + b"{}", linux_runner.REQUEST_MAGIC + struct.pack("<IQ", 2, 0) + b"[]"):
        with pytest.raises((jobcore.SpecError, ValueError)):
            linux_runner.read_request(io.BytesIO(bad))


def test_runner_bubblewrap_command_is_locked_down():
    runner = linux_runner.BwrapExecutor("/dev/shm/orrery-x", {})
    cmd = runner.command(["/usr/bin/true"], {"A": "1"}, "/sandbox/work")
    assert cmd[0] == "/usr/bin/bwrap" and "--unshare-all" in cmd and "--die-with-parent" in cmd and "--clearenv" in cmd
    assert cmd[cmd.index("--cap-drop") + 1] == "ALL" and cmd[-2:] == ["--", "/usr/bin/true"][-2:]
    binds = [cmd[i + 1] for i, a in enumerate(cmd) if a == "--ro-bind-try"]
    assert "/usr" in binds and not any(b in ("/", "/mnt", "/home", "/root") for b in binds)
    assert cmd[cmd.index("--bind") + 1:cmd.index("--bind") + 3] == ["/dev/shm/orrery-x", "/sandbox"]  # the only writable bind
    assert cmd.count("--bind") == 1 and "--share-net" not in cmd


def test_runner_masks_the_wsl_driver_store_when_it_exists(monkeypatch):
    monkeypatch.setattr(linux_runner.os.path, "isdir", lambda p: p == "/usr/lib/wsl")
    cmd = linux_runner.BwrapExecutor("/dev/shm/orrery-x", {}).command(["/usr/bin/true"], {}, "/sandbox/work")
    assert cmd[cmd.index("--tmpfs") + 1] == "/usr/lib/wsl" and cmd.index("--tmpfs") > cmd.index("--ro-bind-try")
