"""Fake VM / WSL layers for the isolation-backend unit tests. Nothing here starts a VM, WSL, a shell or any model code:
the 'guest' is the real protocol code (``guest.exchange`` / ``guest.linux_runner.handle``) driven with a scripted executor."""
from __future__ import annotations

import html
import io
import json
import os
import re
import shutil
import struct
import threading
import time
from collections import namedtuple
from pathlib import Path

import pytest

from orrery.exec_isolation import config, mapping, wire
from orrery.exec_isolation.config import Toolchain, WsbConfig, WslConfig
from orrery.exec_isolation.guest import exchange, jobcore, linux_runner
from orrery.execution_guard import ExecutionRefused

ProcOutcome = namedtuple("ProcOutcome", "returncode stdout stderr timed_out seconds launch_error truncated",
                         defaults=(False,))
TOKEN = re.compile(rb"ORRERY_COMPLETE_[0-9a-f]+")
GUEST_SYSTEMROOT = "C:\\Windows"
VM_ID = "00000000-0000-0000-0000-000000000001"


GUEST_ERRORS: list[str] = []  # tracebacks of exceptions a FakeGuest hit while handling a job (checked when the fake_home fixture ends)


@pytest.fixture
def fake_home(tmp_path, monkeypatch):
    """The profile the mapping allowlist sees: a scratch directory, so fixtures under the real temp dir (which lives in
    the real profile) are not refused by the profile allowlist. Tests of that allowlist pass their own ``home``."""
    home = tmp_path / "homes" / "fake_profile"
    home.mkdir(parents=True)
    monkeypatch.setattr(mapping, "_home", lambda: home)
    from orrery.exec_isolation import wsb  # fixtures live under the real temp dir, which toolchains may not be inside in real use
    monkeypatch.setattr(wsb.WsbSession, "_forbidden_inside", lambda self: [])
    GUEST_ERRORS.clear()
    yield home
    if GUEST_ERRORS:  # a fake guest thread died inside a job (e.g. a copytree sharing violation): without this the host only sees a timeout
        errors = list(GUEST_ERRORS)
        GUEST_ERRORS.clear()
        pytest.fail("the fake guest raised while handling a job:\n" + "\n".join(errors))


class ScriptedExecutor:
    """Stands in for the process spawner. ``script(argv, cwd, env, timeout)`` returns a ``StepOutcome``."""

    def __init__(self, script=None) -> None:
        self.script = script or (lambda argv, cwd, env, timeout: jobcore.StepOutcome(0, stdout=b"ok\n"))
        self.calls: list[dict] = []
        self.dirty: list[str] = []

    def run(self, argv, cwd, env, timeout, max_out, max_err, tail):
        self.calls.append({"argv": list(argv), "cwd": cwd, "env": dict(env), "timeout": timeout, "tail": tail})
        outcome = self.script(argv, cwd, env, timeout)
        outcome.truncated = outcome.truncated or len(outcome.stdout) > max_out or len(outcome.stderr) > max_err
        outcome.stdout, outcome.stderr = outcome.stdout[-max_out:] if tail else outcome.stdout[:max_out], outcome.stderr[:max_err]
        return outcome


def echo_token_script(argv, cwd, env, timeout):
    """Multilang fixture: 'runs' the program by printing the completion token found in its source file."""
    for path in sorted(Path(cwd).glob("main*")) + sorted(Path(cwd).glob("Main*")) + sorted(Path(cwd).glob("Program*")):
        match = TOKEN.search(path.read_bytes())
        if match:
            return jobcore.StepOutcome(0, stdout=match.group(0) + b"\n")
    return jobcore.StepOutcome(0, stdout=b"")


def make_toolchains(base: Path, names=None) -> dict[str, Toolchain]:
    tools = {}
    for name, exes in config.TOOLCHAIN_EXES.items():
        if names is not None and name not in names:
            continue
        root = base / "tc" / name
        root.mkdir(parents=True, exist_ok=True)
        for rel in exes.values():
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"")
        tools[name] = Toolchain(name, root, dict(exes), {}, "net8.0" if name == "dotnet" else None, f"fixture {name} 1.0")
    return tools


def wsb_config(base: Path, **overrides) -> WsbConfig:
    xroot = base / "xroot"
    xroot.mkdir(exist_ok=True)
    values = dict(exchange_root=xroot, toolchains=make_toolchains(base), boot_timeout_s=120.0, lock_timeout_s=0.3,  # generous: the fake guest thread can be slow to start on a loaded disk; tests that expect "never ready" pass a small one
                  max_batch_jobs=25)
    values.update(overrides)
    return WsbConfig(**values)


def _replace(src: Path, dst: Path) -> None:
    """os.replace that waits out the host reading the destination (Windows refuses to replace an open file; under load the
    host's poll can hold it for a moment, and a dead fake guest would look like an unresponsive VM)."""
    for _ in range(500):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            time.sleep(0.01)
    os.replace(src, dst)


def patient(session) -> None:
    """Deterministic waiting for tests that expect the host to give up (hostile or invalid results). The session's clock only
    moves while a job is in flight, and only after the fake guest has published everything it is going to publish for it, so
    a loaded machine can never let a deadline pass before the guest has answered (the old tests raced a 0.5 s budget).
    Without a job in flight the clock is frozen and sleeping is a short real sleep."""
    state = {"now": 1000.0}

    def in_flight() -> bool | None:
        """None: no job exists; True: a job the guest has not finished; False: every job is finished."""
        guest, exchange_dir = getattr(session.driver, "guest", None), session._exchange
        if guest is None or exchange_dir is None:
            return None
        try:
            names = os.listdir(exchange_dir / "jobs")
        except OSError:
            return None
        if not names:
            return None
        return any(name not in guest.finished for name in names)

    def sleep(seconds: float) -> None:
        end = time.monotonic() + 30
        while in_flight() and time.monotonic() < end:
            time.sleep(0.002)
        time.sleep(0.001)
        if in_flight() is not None:
            state["now"] += 1.0

    session._clock = lambda: state["now"]
    session._sleep = sleep


def virtual_clock(session) -> dict:
    """An injected clock for a guest that never answers. Time moves only while a job directory exists (by exactly the amount
    the host asked to sleep, with no real waiting) and is frozen otherwise, so boot and locking behave as usual and a
    deadline is crossed after a fixed number of polls however loaded the machine is. Returns the state: ``state["job_time"]``
    is the virtual time spent waiting with a job in flight."""
    state = {"now": 1000.0, "job_time": 0.0}

    def job_exists() -> bool:
        exchange_dir = session._exchange
        if exchange_dir is None:
            return False
        try:
            return bool(os.listdir(exchange_dir / "jobs"))
        except OSError:
            return False

    def sleep(seconds: float) -> None:
        time.sleep(0.001)
        if job_exists():
            state["now"] += seconds
            state["job_time"] += seconds

    session._clock = lambda: state["now"]
    session._sleep = sleep
    return state


class FakeGuest(threading.Thread):
    """The in-VM runner loop with a scripted executor. ``tamper(job_dir)`` runs after each job (a hostile guest)."""

    def __init__(self, exchange_dir: Path, sandbox_root: Path, executor, *, ready=True, hang=False, tamper=None,
                 net_problems=(), keep_key=False, bad_proof=False, refuse_reason=None, early=None, sign=True, job_user=True) -> None:
        super().__init__(daemon=True)
        self.dir, self.root, self.executor, self.ready, self.hang, self.tamper = exchange_dir, sandbox_root, executor, ready, hang, tamper
        self.net_problems, self.keep_key, self.bad_proof, self.refuse_reason, self.early = list(net_problems), keep_key, bad_proof, refuse_reason, early
        self.sign = sign
        self.job_user = job_user
        self.key: bytes | None = None
        self.halt = threading.Event()
        self.done: set[str] = set()
        self.finished: set[str] = set()  # jobs whose result files are all published (the test clock waits for these)

    def run(self) -> None:
        key_path = str(self.dir / "boot.key")
        if self.keep_key:
            self.key = exchange.read_capped(key_path, 64)
        else:
            self.key = exchange.take_key(key_path)
        nonce = (exchange.read_capped(str(self.dir / "boot.nonce"), 64) or b"").decode("ascii", "replace")
        if self.refuse_reason:
            exchange.atomic_write(str(self.dir / "refused.json"), json.dumps({"reason": self.refuse_reason}).encode())
            return
        if self.ready:
            proof = exchange.ready_proof(b"x" * 32 if self.bad_proof else (self.key or b""), nonce)
            exchange.atomic_write(str(self.dir / "ready.json"), json.dumps(
                {"proto": 1, "runner": "windows", "pid": 4242, "net_problems": self.net_problems, "key_proof": proof,
                 "job_user": self.job_user}).encode())
        while not self.halt.is_set() and not (self.dir / "stop").exists():
            if not self.hang:
                for path in exchange.pending_jobs(str(self.dir / "jobs"), self.done):
                    self.done.add(Path(path).name)
                    self.handle(Path(path))
            time.sleep(0.002)

    def handle(self, host: Path) -> None:
        """Run the job in a private clone, let a hostile ``tamper(host_job_dir, clone)`` edit it, then publish: the
        result becomes visible to the host only at the very end, exactly like the real runner's atomic rename."""
        try:
            self._handle(host)
        except Exception:  # never let the thread die silently: the host would only see GuestUnresponsive
            import traceback
            GUEST_ERRORS.append(host.name + ": " + traceback.format_exc())
        finally:
            self.finished.add(host.name)

    def _handle(self, host: Path) -> None:
        clone = self.dir.parent / "guest_private" / host.name
        shutil.copytree(host, clone)
        if self.early:  # a hostile job writing into the host-visible directory while it is still running
            self.early(host)
        exchange.process_job(str(clone), self.executor, sandbox_root=str(self.root), tokens={"SystemRoot": GUEST_SYSTEMROOT},
                             passthrough={"SystemRoot": GUEST_SYSTEMROOT}, settle_s=0, key=self.key)
        if self.tamper:
            self.tamper(host, clone)
            if self.sign and self.key and (clone / "result.json").exists():  # an authentic-but-hostile runner output
                (clone / "result.mac").write_bytes(exchange.result_mac(self.key, host.name, (clone / "result.json").read_bytes()))
        if (clone / "out.bundle").exists():
            shutil.copyfile(clone / "out.bundle", host / "out.bundle")
        if self.early or not os.path.lexists(host / "result.json"):
            shutil.copyfile(clone / "result.json", host / "result.json.tmp")
            _replace(host / "result.json.tmp", host / "result.json")
        if (clone / "result.mac").exists() and (self.early or not os.path.lexists(host / "result.mac")):
            shutil.copyfile(clone / "result.mac", host / "result.mac.tmp")
            _replace(host / "result.mac.tmp", host / "result.mac")


class FakeVmDriver:
    """Implements the driver interface of ``wsb.WsbSession`` without a hypervisor."""
    name = "fake"
    networking_value = "Disable"
    runs_runner_itself = True
    runner_is_system = True  # the host refuses drivers that do not say so (safe default False)
    lists_instance_ids = True

    def __init__(self, tmp: Path, executor=None, *, fail_start=False, external=(), ready=True, hang=False, tamper=None,
                 **guest_options) -> None:
        self.tmp, self.executor = tmp, executor or ScriptedExecutor()
        self.fail_start, self.external, self.ready, self.hang, self.tamper = fail_start, list(external), ready, hang, tamper
        self.guest_options = guest_options
        self.guest: FakeGuest | None = None
        self.running = False
        self.configs: list[str] = []
        self.stops = 0

    def list_running(self) -> list[str]:
        return list(self.external) + ([VM_ID] if self.running else [])

    def start(self, xml: str, wsb_file: Path, timeout: float) -> str:
        self.configs.append(xml)
        if self.fail_start:
            raise ExecutionRefused("wsb start failed or did not report exactly one sandbox id")
        host = re.search(r"<HostFolder>([^<]*)</HostFolder><SandboxFolder>C:\\exchange</SandboxFolder>", xml)
        assert host, "exchange mapping missing from the VM configuration"
        self.guest = FakeGuest(Path(html.unescape(host.group(1))), self.tmp / f"guest{len(self.configs)}", self.executor,
                               ready=self.ready, hang=self.hang, tamper=self.tamper, **self.guest_options)
        self.guest.start()
        self.running = True
        return VM_ID

    def stop(self, handle: str, timeout: float = 60) -> None:
        self.stops += 1
        if self.guest:
            self.guest.halt.set()
            self.guest.join(timeout=5)
        self.running = False


# ------------------------------------------------------------------------------------------------ WSL
class FakeJobQuota:
    """Stands in for ``linux_runner.PrivateTmpfs`` on a test host (no namespace, no mount). Records what ``handle`` asked for; the real
    class is only ever used inside the guest. ``fail_mount`` / ``stay_mounted`` drive the refusal and cleanup paths."""
    made: list["FakeJobQuota"] = []

    def __init__(self, path: str, size_bytes: int, inodes: int = 65536, *, fail_mount: bool = False,
                 stay_mounted: bool = False) -> None:
        self.path, self.size_bytes, self.inodes = path, size_bytes, inodes
        self.fail_mount, self.stay_mounted = fail_mount, stay_mounted
        self.mounted = self.cleaned = False
        FakeJobQuota.made.append(self)

    def mount(self) -> None:
        if self.fail_mount:
            raise linux_runner.QuotaUnavailable("cannot mount the job filesystem: Operation not permitted")
        self.mounted = True

    def cleanup(self) -> bool:
        self.cleaned = True
        if not self.stay_mounted:
            self.mounted = False
        return self.mounted


class FakeWslTransport:
    """Implements ``WslTransport``: runs ``linux_runner.handle`` in process with a scripted executor."""

    def __init__(self, tmp: Path, executor=None, *, distros=None, checks=None, lxss=0, capabilities=None,
                 reply_mutator=None, hang=False) -> None:
        self.tmp, self.executor = tmp, executor or ScriptedExecutor()
        self.distro_list = distros if distros is not None else [("orrery-exec", False, 2), ("Ubuntu-24.04", True, 2)]
        self.checks = checks if checks is not None else {k: True for k in __import__("orrery.exec_isolation.wsl", fromlist=["x"]).EXPECTED_CHECKS}
        self.lxss = lxss
        self.stdins: list[bytes] = []
        self.caps = capabilities if capabilities is not None else {
            "languages": {"py": "Python 3.12", "sh": "GNU bash 5.2", "cpp": "g++ 13", "c": "gcc 13", "js": "v22.6.0"},
            "shells": {"bash": "GNU bash 5.2"}}
        self.reply_mutator, self.hang = reply_mutator, hang
        self.calls: list[list[str]] = []
        self.terminations = 0

    def distros(self):
        return list(self.distro_list)

    def terminate(self) -> None:
        self.terminations += 1

    def lxss_flags(self):
        return self.lxss

    def call(self, args, stdin, timeout, max_stdout):
        from orrery.exec_isolation import wsl
        self.calls.append(list(args))
        mode = args[-1]
        self.stdins.append(stdin)
        assert args[:4] == [wsl.PYTHON, "-I", "-B", "-c"] and args[4] == wsl.BOOTSTRAP, "the runner is always bootstrapped from the host"
        assert stdin.startswith(wsl.runner_blob()), "the host must send its own runner sources first"
        stdin = stdin[len(wsl.runner_blob()):]
        ok = lambda data: wsl.TransportResult(0, data)  # noqa: E731
        if mode == "--selfcheck":
            return ok(json.dumps({"checks": self.checks, "ok": all(self.checks.values())}).encode() + b"\n")
        if mode == "--capabilities":
            return ok(json.dumps(self.caps).encode() + b"\n")
        assert mode == "--run"
        if self.hang:
            return wsl.TransportResult(None, b"", timed_out=True)
        stream = io.BytesIO(stdin)
        spec, data = linux_runner.read_request(stream)
        out = io.BytesIO()
        linux_runner.handle(spec, data, out, executor_factory=lambda root, limits: self.executor,
                            job_parent=str(self.tmp), quota_factory=FakeJobQuota)
        reply = b"banner from wsl.exe\n" + out.getvalue()
        if self.reply_mutator:
            reply = self.reply_mutator(reply, spec)
        return wsl.TransportResult(0, reply)


def wsl_config(**overrides) -> WslConfig:
    values = dict(distro="orrery-exec", max_batch_jobs=50, lock_timeout_s=0.3)
    values.update(overrides)
    return WslConfig(**values)


def make_sandbox_root(base: Path, files=None) -> Path:
    """A host tool-use sandbox root shaped like ``Sandbox``: ``orrery_tu_x/{work,home,tmp}``."""
    root = base / "orrery_tu_fixture1"
    for name in ("work", "home", "tmp"):
        (root / name).mkdir(parents=True, exist_ok=True)
    for rel, text in (files or {}).items():
        target = root / "work" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(text if isinstance(text, bytes) else text.encode())
    return root


def tooluse_request(root: Path, shell="bash", script="echo hi", timeout_s=5.0, **extra) -> dict:
    request = dict(kind="tooluse", shell=shell, script=script, timeout_s=timeout_s, workdir=str(root / "work"), env={},
                   needs=(), hide=(), limits={"max_stdout_bytes": 1500, "max_stderr_bytes": 1500, "wall_time_s": timeout_s})
    request.update(extra)
    return request


def multilang_request(lang="py", source=None, timeout=5.0, compile_timeout=10.0, **extra) -> dict:
    token = "ORRERY_COMPLETE_" + "ab" * 12
    source = source if source is not None else f"print({token!r})\n"
    request = dict(kind="multilang", lang=lang, source=source, workdir="ignored", env={}, timeout=timeout,
                   compile_timeout=compile_timeout, output_tail=4000, outcome_type=ProcOutcome,
                   limits={"max_stdout_bytes": 4000, "max_stderr_bytes": 4000, "wall_time_s": timeout + compile_timeout})
    request.update(extra)
    return request
