"""WSL backend (``ORRERY_EXEC_ISOLATION=wsl``): a dedicated, locked-down distro, no shared file system.

Each job is one ``wsl.exe -d <distro> --user orrery --exec python3 -B -c <loader> --run`` call: the host first sends the
runner sources (nothing is installed in the distro, so the host knows exactly which code ran), then the job (spec JSON +
input bundle) on stdin, one framed reply (nonce, result JSON, optional bundle, sha256) comes back
on stdout and is treated as untrusted exactly like a Windows Sandbox result. The runner puts every step under bubblewrap
(see ``guest/linux_runner.py``). Anything that needs cmd, Windows PowerShell or MSVC is refused with "needs
windows-sandbox"; nothing ever runs natively and the owner's everyday distro is never used.
"""
from __future__ import annotations

import atexit
import hashlib
import json
import logging
import os
import re
import secrets
import struct
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable

from orrery.execution_guard import ExecutionRefused
from . import langspec, wire
from .config import RUNNER_SOURCE_DIR, WslConfig, load_config
from .guest.linux_runner import BOOTSTRAP, RUNNER_FILES, REQUEST_MAGIC
from .wsb import HostLock, finish_tooluse, proc_outcomes, tree_root, untrusted_tooluse

LINUX_USER = "orrery"
PYTHON = "/usr/bin/python3"
EXPECTED_CHECKS = frozenset({"no_wsl_interop_binfmt", "no_mnt_c", "no_windows_drive_mounts", "cmd_exe_not_runnable",
                             "cmd_exe_not_on_path", "wsl_conf_locked_down", "not_root", "no_sudo_group", "bwrap_works",
                             "bwrap_hardening_flags", "seccomp_blocks_vsock", "no_nested_userns", "io_uring_denied",
                             "io_uring_sysctl", "job_quota", "read_only_root"})
# WSL_DISTRIBUTION_FLAGS: ENABLE_INTEROP | APPEND_NT_PATH | ENABLE_DRIVE_MOUNTING
LXSS_UNSAFE_FLAGS = 0x1 | 0x2 | 0x4
LXSS_KEY = r"Software\Microsoft\Windows\CurrentVersion\Lxss"
_ENV_KEEP = ("SystemRoot", "SystemDrive", "windir", "USERPROFILE", "LOCALAPPDATA", "APPDATA", "TEMP", "TMP", "USERNAME", "COMPUTERNAME")


def minimal_env() -> dict[str, str]:
    """Environment for wsl.exe: the few variables it needs, never WSLENV, tokens or anything else from this process."""
    env = {k: os.environ[k] for k in _ENV_KEEP if k in os.environ}
    root = os.environ.get("SystemRoot", "")
    env["PATH"] = os.path.join(root, "System32") if root else ""
    return env
_OWNER_DISTRO = re.compile(r"(?i)^(ubuntu|debian|kali|opensuse|fedora|alpine|arch)[-._0-9a-z]*$")
MAX_REPLY = 2 * wire.MAX_RESULT_JSON + wire.MAX_BUNDLE_FILE + 4096
NONCE_LEN = 32


class TransportResult:
    def __init__(self, returncode: int | None, stdout: bytes, timed_out: bool = False, overflow: bool = False) -> None:
        self.returncode, self.stdout, self.timed_out, self.overflow = returncode, stdout, timed_out, overflow


class WslTransport:
    """The only code that starts ``wsl.exe``. Tests replace it with a fake that never touches WSL."""

    def __init__(self, cfg: WslConfig) -> None:
        self.cfg = cfg

    def call(self, args: list[str], stdin: bytes, timeout: float, max_stdout: int) -> TransportResult:
        argv = [self.cfg.wsl_exe, "-d", self.cfg.distro, "--user", LINUX_USER, "--exec", *args]
        try:
            proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                    env=minimal_env())
        except OSError:
            raise ExecutionRefused("wsl.exe could not be started") from None
        chunks: list[bytes] = []
        state = {"total": 0, "overflow": False}

        def reader() -> None:
            try:
                while True:
                    block = proc.stdout.read1(65536)
                    if not block:
                        return
                    state["total"] += len(block)
                    if state["total"] > max_stdout:
                        state["overflow"] = True
                        proc.kill()
                        return
                    chunks.append(block)
            except (OSError, ValueError):
                return

        def writer() -> None:
            try:
                proc.stdin.write(stdin)
                proc.stdin.close()
            except (OSError, ValueError):
                pass

        threads = [threading.Thread(target=reader, daemon=True), threading.Thread(target=writer, daemon=True)]
        for t in threads:
            t.start()
        timed_out = False
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            proc.kill()
            self.terminate()
        for t in threads:
            t.join(timeout=10)
        return TransportResult(None if timed_out else proc.returncode, b"".join(chunks), timed_out, state["overflow"])

    def distros(self) -> list[tuple[str, bool, int]]:
        try:
            done = subprocess.run([self.cfg.wsl_exe, "-l", "-v"], capture_output=True, timeout=30, stdin=subprocess.DEVNULL,
                                  env=minimal_env())
        except (OSError, subprocess.SubprocessError):
            raise ExecutionRefused("wsl.exe could not list distributions") from None
        raw = done.stdout[:65536]
        text = raw.decode("utf-16-le", "replace") if b"\x00" in raw else raw.decode("utf-8", "replace")
        found = []
        for line in text.replace("\x00", "").splitlines()[1:]:
            parts = line.replace("\ufeff", "").split()
            if not parts:
                continue
            default = parts[0] == "*"
            if default:
                parts = parts[1:]
            if len(parts) >= 3 and parts[2].isdigit():
                found.append((parts[0], default, int(parts[2])))
        return found

    def terminate(self) -> None:
        try:
            subprocess.run([self.cfg.wsl_exe, "--terminate", self.cfg.distro], capture_output=True, timeout=30,
                           stdin=subprocess.DEVNULL, env=minimal_env())
        except (OSError, subprocess.SubprocessError):
            pass


    def lxss_flags(self) -> int | None:
        """The host-side (registry) flags of the dedicated distro; unlike anything the distro prints, a compromised distro
        cannot spoof them. None when they cannot be read."""
        try:
            import winreg
        except ImportError:
            return None
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, LXSS_KEY) as root:
                index = 0
                while True:
                    try:
                        sub = winreg.EnumKey(root, index)
                    except OSError:
                        return None
                    index += 1
                    with winreg.OpenKey(root, sub) as key:
                        try:
                            name = winreg.QueryValueEx(key, "DistributionName")[0]
                            if name == self.cfg.distro:
                                value, kind = winreg.QueryValueEx(key, "Flags")
                                return value if kind == winreg.REG_DWORD else None
                        except OSError:
                            continue
        except OSError:
            return None


def runner_blob() -> bytes:
    """The runner sources exactly as the host will send them: ``u32 length + bytes`` for each of RUNNER_FILES."""
    out = bytearray()
    for name in RUNNER_FILES:
        data = (RUNNER_SOURCE_DIR / name).read_bytes()
        out += struct.pack("<I", len(data)) + data
    return bytes(out)


def runner_sha256() -> str:
    """sha256 over the files the host sends (this is what ``runner_sha256`` in the config pins)."""
    digest = hashlib.sha256()
    for name in RUNNER_FILES:
        digest.update(hashlib.sha256((RUNNER_SOURCE_DIR / name).read_bytes()).digest())
    return digest.hexdigest()


def _last_json_line(data: bytes) -> object:
    for line in reversed(data.decode("utf-8", "replace").splitlines()):
        line = line.strip()
        if line.startswith("{"):
            return wire.parse_json(line.encode("utf-8"))
    raise ExecutionRefused("the wsl distro returned no JSON")


def _lock_dir() -> Path:
    return Path(tempfile.gettempdir())


class WslSession:
    def __init__(self, cfg: WslConfig, transport) -> None:
        self.cfg, self.transport = cfg, transport
        self._state = threading.RLock()
        self._verified_jobs: int | None = None  # None = verification required
        self._terminate_first = False  # a suspicious job ran: restart the distro before verifying it again
        self._identity_ok = False  # whether the LAST verify() got past every identity check: close() terminates only a distro known to be ours
        self._never_started = True  # a new session restarts the distro before its first verification (a previous process may have died mid-job)
        self.untrusted_tooluse_samples = 0  # tool-use calls that failed as untrusted: counted, logged at close, never an abort
        self.close_errors: list[str] = []  # a terminate that failed at close: recorded, the next session restarts the distro anyway
        self._capabilities: dict = {"languages": {}, "shells": {}}
        self.verifications = 0
        self._host_lock: HostLock | None = None
        self._closed = False
        atexit.register(self.close)

    def _take_host_lock(self) -> None:
        """Only one process at a time may use the dedicated distro (a second one could interleave with a verification)."""
        if self._host_lock is None:
            self._host_lock = HostLock(_lock_dir() / f"orrery_wsl_{self.cfg.distro}.lock")
        self._host_lock.acquire(self.cfg.lock_timeout_s)

    def summary(self) -> dict:
        return {"verifications": self.verifications, "untrusted_tooluse_samples": self.untrusted_tooluse_samples}

    def close(self) -> None:
        with self._state:
            if self._closed:  # idempotent: the atexit hook runs it again for every session a test or caller already closed
                return
            self._closed = True
            atexit.unregister(self.close)  # closed explicitly: the exit hook has nothing left to do
            if self.untrusted_tooluse_samples:
                logging.getLogger("orrery.exec_isolation").warning(
                    "wsl: %d tool-use call(s) failed as untrusted (the tree could not be sent, or the guest's result was refused)",
                    self.untrusted_tooluse_samples)
            if self._terminate_first and not self._identity_ok:
                # A restart is owed, but the last verification did not get past the identity checks, so this may not be the dedicated
                # distro: it is not terminated. Said out loud; the next session restarts the distro before its first verification anyway.
                logging.getLogger(__name__).warning(
                    "wsl: a distro restart was owed at close but skipped (the last verification did not pass the identity checks); "
                    "the next session restarts it first")
            if self._terminate_first and self._identity_ok:  # a suspicious job ran and the distro was never restarted: do it now
                self._terminate_first = False
                try:
                    self.transport.terminate()
                except Exception as exc:
                    self._terminate_first = True  # still owed
                    self.close_errors.append("terminate-failed: " + type(exc).__name__)
                    logging.getLogger(__name__).warning("the wsl distro could not be terminated at close (%s); the next session restarts it first",
                                                        type(exc).__name__)
            if self._host_lock is not None:
                self._host_lock.release()

    # -- verification (every batch start) -------------------------------------------------------------------
    def verify(self) -> None:
        cfg = self.cfg
        if self._closed:
            raise ExecutionRefused("the wsl session is closed")
        self._identity_ok = False  # set again only when every identity check below has passed
        self._take_host_lock()
        if _OWNER_DISTRO.match(cfg.distro) or cfg.distro.lower().startswith("docker"):
            raise ExecutionRefused("the wsl backend must use a dedicated distro, not a general-purpose one")
        listing = {name: (default, version) for name, default, version in self.transport.distros()}
        if cfg.distro not in listing:
            raise ExecutionRefused(f"wsl distro {cfg.distro!r} does not exist; run provision_wsl.ps1")
        default, version = listing[cfg.distro]
        if default or version != 2:
            raise ExecutionRefused("the dedicated wsl distro must be WSL2 and must not be the default distro")
        flags = self.transport.lxss_flags()
        if flags is None:
            raise ExecutionRefused("the registry flags of the wsl distro could not be read; refusing")
        if flags & LXSS_UNSAFE_FLAGS:
            raise ExecutionRefused("the wsl distro still has interop, append-PATH or drive mounting enabled in its "
                                   "registry flags; re-run provision_wsl.ps1")
        local = runner_sha256()
        if cfg.runner_sha256 and cfg.runner_sha256 != local:
            raise ExecutionRefused("the runner sources on this host are not the pinned version (runner_sha256)")
        self._identity_ok = True  # the name, default flag, WSL2, registry flags and runner hash all passed: this IS the dedicated distro
        if self._verified_jobs is not None or self._terminate_first or self._never_started:
            # Restart the distro so the new verification starts from a clean namespace. Only here: after the host lock is ours (no other
            # process's job is killed) and after EVERY identity check (a general-purpose or misconfigured distro is never terminated).
            self.transport.terminate()
            self._terminate_first = False
            self._never_started = False
        check = _last_json_line(self._plain("--selfcheck"))
        if (not isinstance(check, dict) or check.get("ok") is not True or not isinstance(check.get("checks"), dict)
                or set(check["checks"]) != EXPECTED_CHECKS or not all(v is True for v in check["checks"].values())):
            failed = sorted(k for k, v in (check.get("checks") or {}).items() if v is not True) if isinstance(check, dict) \
                and isinstance(check.get("checks"), dict) else ["selfcheck"]
            raise ExecutionRefused("wsl isolation self-check failed: " + ", ".join(failed)[:200])
        caps = _last_json_line(self._plain("--capabilities"))
        if not isinstance(caps, dict) or set(caps) != {"languages", "shells"}:
            raise ExecutionRefused("the wsl distro returned invalid capabilities")
        self._capabilities = {k: {str(n): str(v)[:200] for n, v in caps[k].items()} for k in ("languages", "shells")
                              if isinstance(caps[k], dict)}
        self._verified_jobs = 0
        self.verifications += 1

    @staticmethod
    def _argv(mode: str) -> list[str]:
        return [PYTHON, "-I", "-B", "-c", BOOTSTRAP, mode]

    def _plain(self, mode: str) -> bytes:
        result = self.transport.call(self._argv(mode), runner_blob(), 120, 1 << 20)
        if result.timed_out or result.overflow or result.returncode != 0:
            raise ExecutionRefused("the wsl distro did not answer its self-check")
        return result.stdout

    def ensure_ready(self) -> None:
        with self._state:
            if self._verified_jobs is None or self._verified_jobs >= self.cfg.max_batch_jobs:
                self.verify()

    def capabilities(self) -> dict:
        with self._state:
            self.ensure_ready()
            return {k: dict(v) for k, v in self._capabilities.items()}

    # -- jobs ------------------------------------------------------------------------------------------------------
    def execute(self, build: Callable[[str, dict], langspec.Plan], payload_for: Callable[[], bytes | None],
                wall_s: float | None = None) -> tuple[wire.JobResult | None, bytes | None]:
        with self._state:
            self.ensure_ready()
            job = secrets.token_hex(16)
            nonce = secrets.token_hex(NONCE_LEN // 2)
            plan = build(job, self._capabilities)
            plan.spec["nonce"] = nonce
            body = json.dumps(plan.spec).encode("utf-8")
            payload = payload_for() or b""
            if len(body) > wire.MAX_RESULT_JSON or len(payload) > wire.MAX_BUNDLE_FILE:
                raise ExecutionRefused("job is too large for the wsl transport")
            request = runner_blob() + REQUEST_MAGIC + struct.pack("<IQ", len(body), len(payload)) + body + payload
            budget = sum(s["timeout_s"] for s in plan.steps) + 20 * len(plan.steps) + 30
            if wall_s is not None:  # overrunning the caller's wall budget fails this sample as a timeout (distro restarted)
                budget = min(budget, max(0.5, wall_s - 0.5))
            try:
                reply = self.transport.call(self._argv("--run"), request, budget, MAX_REPLY)
            except BaseException:
                self._verified_jobs, self._terminate_first = None, True
                raise
            self._verified_jobs = (self._verified_jobs or 0) + 1
            if reply.timed_out:
                self._verified_jobs, self._terminate_first = None, True
                return None, None
            if reply.overflow or reply.returncode != 0:  # a hostile job's output fails that sample, not the run
                self._verified_jobs, self._terminate_first = None, True
                return wire.UNTRUSTED, None
            try:
                result, out = self._parse_reply(reply.stdout, nonce, job, plan)
            except wire.UntrustedData:
                self._verified_jobs, self._terminate_first = None, True  # suspicious distro: terminate and verify before reuse
                return wire.UNTRUSTED, None
            if result.dirty or result.status != "ok" or any(s.timed_out for s in result.steps):
                self._verified_jobs, self._terminate_first = None, True  # a clean namespace is not proof of a clean distro
            return result, out

    @staticmethod
    def _parse_reply(data: bytes, nonce: str, job: str, plan: langspec.Plan) -> tuple[wire.JobResult, bytes | None]:
        marker = nonce.encode("ascii")
        if data.count(marker) != 1:
            raise wire.UntrustedData("the wsl reply frame is missing or ambiguous")
        body = data[data.index(marker) + len(marker):]
        if len(body) < 12 + 32:
            raise wire.UntrustedData("the wsl reply frame is truncated")
        json_len, bundle_len = struct.unpack("<IQ", body[:12])
        if json_len > wire.MAX_RESULT_JSON or bundle_len > wire.MAX_BUNDLE_FILE or len(body) != 12 + json_len + bundle_len + 32:
            raise wire.UntrustedData("the wsl reply frame has an invalid length")
        raw, extra, digest = body[12:12 + json_len], body[12 + json_len:12 + json_len + bundle_len], body[-32:]
        if hashlib.sha256(raw + extra).digest() != digest:
            raise wire.UntrustedData("the wsl reply frame failed its checksum")
        limits = plan.spec["limits"]
        result = wire.validate_result(raw, job=job, steps=plan.steps, max_stdout=limits["max_stdout_bytes"],
                                      max_stderr=limits["max_stderr_bytes"])
        if result.bundle_present != bool(bundle_len) or (bundle_len and not plan.return_tree) or bundle_len != result.bundle_size:
            raise wire.UntrustedData("the wsl reply bundle does not match its description")
        return result, (extra if bundle_len else None)


_SESSION: WslSession | None = None
_SESSION_LOCK = threading.Lock()


def get_session() -> WslSession:
    global _SESSION
    with _SESSION_LOCK:
        if _SESSION is None:
            cfg = load_config().wsl
            _SESSION = WslSession(cfg, WslTransport(cfg))
        return _SESSION


def set_session(session: WslSession | None) -> None:
    global _SESSION
    with _SESSION_LOCK:
        _SESSION = session


def wsl_backend(**request):
    """Registered adapter for ``ORRERY_EXEC_ISOLATION=wsl``."""
    kind = request.get("kind")
    session = get_session()
    if kind == "capabilities":
        return session.capabilities()
    rlimits = dict(session.cfg.rlimits)
    if kind == "tooluse":
        root = tree_root(request.get("workdir"))
        try:
            payload = wire.pack_sandbox_tree(root)
        except wire.UntrustedData:  # the model's own files cannot be sent: that sample fails as untrusted, the run goes on
            return untrusted_tooluse(session)
        result, out = session.execute(lambda job, caps: langspec.linux_tooluse(request, job, caps, rlimits), lambda: payload,
                                      request["limits"].get("wall_time_s"))
        if result is None:
            return {"exit": -1, "stdout": b"", "stderr": b"", "truncated": False, "timed_out": True}
        if result is wire.UNTRUSTED:
            return untrusted_tooluse(session)
        return finish_tooluse(root, result, out, request["limits"]["max_stderr_bytes"], session)
    if kind == "multilang":
        outcome_type = request.get("outcome_type")
        if outcome_type is None:
            raise ExecutionRefused("multilang request does not carry its outcome type")
        result, _out = session.execute(lambda job, caps: langspec.linux_multilang(request, job, caps, rlimits), lambda: None,
                                     request["limits"].get("wall_time_s"))
        return proc_outcomes(result, outcome_type)
    raise ExecutionRefused("unsupported request kind for wsl")
