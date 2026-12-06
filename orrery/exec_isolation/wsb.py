"""Windows Sandbox backend (``ORRERY_EXEC_ISOLATION=windows-sandbox``).

Host side: a host-wide lock, one disposable VM reused for a batch of jobs, an exchange folder as the only read-write
mapping, and a strict reader for everything the guest returns. Guest side: ``guest/win_runner.py``. Any setup problem
raises ``ExecutionRefused``; there is no native fallback anywhere in this module.

Threading: all session state is guarded by one RLock; jobs are serial (Windows Sandbox allows a single instance per
host). A background thread may restart the VM between batches; the next job waits for it.
"""
from __future__ import annotations

import atexit
import logging
import hmac
import json
import os
import re
import secrets
import shutil
import stat
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable
from xml.sax.saxutils import escape

from orrery.execution_guard import ExecutionRefused
from . import langspec, wire
from .config import (GUEST_EXCHANGE, GUEST_RUNNER_DIR, GUEST_TOOLCHAINS, RUNNER_SOURCE_DIR, ExecConfig, WsbConfig,
                     load_config)
from . import config
from .guest import bundle
from .mapping import check_mapping_path

_GUID = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
_BAD_XML_CHARS = re.compile(r"[\x00-\x1f<>\"|?*]")
MAX_READY_BYTES = 4096
SANDBOX_PROCESSES = frozenset({"windowssandbox.exe", "windowssandboxclient.exe", "windowssandboxserver.exe",
                               "windowssandboxremotesession.exe", "windowssandboxcontainer.exe", "vmmemwindowssandbox"})
_STOPPED_STATES = frozenset({"stopped", "terminated", "exited", "closed", "shutdown", "off"})


def parse_raw_list(text: str) -> list[str] | None:
    """Running sandbox ids from ``wsb list --raw`` JSON; None when the output is not the expected shape (caller falls back)."""
    try:
        value = json.loads(text.strip().splitlines()[-1] if text.strip() and not text.strip().startswith(("[", "{")) else text)
    except ValueError:
        return None
    if isinstance(value, dict):
        value = next((value[k] for k in ("Sandboxes", "sandboxes", "Items", "items") if isinstance(value.get(k), list)), None)
    if not isinstance(value, list):
        return None
    running = []
    for item in value:
        if not isinstance(item, dict):
            return None
        ident = next((str(item[k]) for k in ("Id", "id", "ID") if k in item), "")
        state = next((str(item[k]) for k in ("State", "state", "Status", "status") if k in item), "")
        if not _GUID.fullmatch(ident):
            return None
        if state.strip().lower() not in _STOPPED_STATES:
            running.append(ident)
    return sorted(set(running))


class GuestUnresponsive(Exception):
    """The guest produced no result before the deadline (treated as a timeout of the job, VM is replaced). ``vm_lost`` = the liveness check
    found the VM gone (or the listing tool failing repeatedly): that is host trouble and is reported as an infrastructure failure."""

    def __init__(self, *args, vm_lost: bool = False) -> None:
        super().__init__(*args)
        self.vm_lost = vm_lost


LIVENESS_FAILURES = 3  # consecutive failed ``wsb list`` calls (timeout, no start, non-zero exit) that count as the VM being gone


class _InfraFailure:
    """Sentinel result: the VM died or the host could not even list it while this job ran. The sample is reported with ``launch_error``
    ``guest_unresponsive`` (never as a candidate timeout) and counted in ``vm_lost_samples``; the run goes on on a fresh VM."""

    def __repr__(self) -> str:
        return "INFRA_FAILURE"


INFRA_FAILURE = _InfraFailure()
INFRA_FLAG = "guest_unresponsive"


# ------------------------------------------------------------------------------------------------ host-wide lock
class HostLock:
    """Cross-process exclusive lock on a file. Held for as long as this process owns the one Windows Sandbox instance."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._fd: int | None = None

    @property
    def held(self) -> bool:
        return self._fd is not None

    def acquire(self, timeout: float, sleep: Callable[[float], None] = time.sleep) -> None:
        if self._fd is not None:
            return
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0), 0o600)
        deadline = time.monotonic() + timeout
        try:
            if os.fstat(fd).st_size == 0:
                os.write(fd, b"L")
            while True:
                try:
                    self._try(fd)
                    self._fd = fd
                    return
                except OSError:
                    if time.monotonic() >= deadline:
                        raise ExecutionRefused("another process holds the isolation host lock (the one Windows Sandbox or the dedicated WSL distro)") from None
                    sleep(0.1)
        except BaseException:
            if self._fd is None:
                os.close(fd)
            raise

    @staticmethod
    def _try(fd: int) -> None:
        if os.name == "nt":
            import msvcrt
            os.lseek(fd, 0, 0)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def release(self) -> None:
        fd, self._fd = self._fd, None
        if fd is None:
            return
        try:
            if os.name == "nt":
                import msvcrt
                os.lseek(fd, 0, 0)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
        finally:
            os.close(fd)


# ------------------------------------------------------------------------------------------------ VM drivers
def _find_exe(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    root = os.environ.get("SystemRoot")
    if root:
        candidate = Path(root) / "System32" / name
        if candidate.is_file():
            return str(candidate)
    return None


class WsbCliDriver:
    """``wsb`` command line (Windows 11 24H2+). The output formats are parsed defensively: an id is any GUID in the output.

    UNVERIFIED on this host (no wsb available when written): the exact ``start`` output and whether ``--config`` takes
    the XML text (``cli_config_mode='xml'``, default) or a file path (``'file'``)."""

    name = "wsb-cli"
    runs_runner_itself = False  # the runner is started with ``wsb exec -r System`` (see start_runner), not a LogonCommand
    runner_is_system = True
    lists_instance_ids = True

    def __init__(self, exe: str, config_mode: str = "xml", networking_value: str = "Disabled", disable_value: str = "Disabled",
                 element_values: dict | None = None) -> None:
        self.exe, self.config_mode, self.networking_value = exe, config_mode, networking_value
        self.disable_value, self.element_values = disable_value, dict(element_values or {})
        self._runner: subprocess.Popen | None = None
        self.start_unconfirmed = False

    def xml_values(self) -> dict:
        """The spelling of every "off" element for this driver (one verified spelling, overridable per element)."""
        values = {element: self.disable_value for element in config.XML_OFF_ELEMENTS}
        values["Networking"] = self.networking_value
        values.update(self.element_values)
        return values

    def start_runner(self, handle: str, command: str) -> None:
        """Start the in-VM runner as System (not the logon user). UNVERIFIED on this host: needs a running sandbox."""
        try:
            self._runner = subprocess.Popen([self.exe, "exec", "--id", handle, "-r", "System", "-c", command],
                                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError:
            raise ExecutionRefused("wsb exec could not be started") from None

    def _run(self, args: list[str], timeout: float) -> tuple[int, str]:
        try:
            done = subprocess.run([self.exe, *args], capture_output=True, timeout=timeout, stdin=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError):
            raise ExecutionRefused("the wsb command failed to run") from None
        text = (done.stdout + b"\n" + done.stderr)[:65536].decode("utf-8", "replace")
        return done.returncode, text

    @classmethod
    def probe(cls, config_mode: str, networking_value: str = "Disabled", disable_value: str = "Disabled",
              element_values: dict | None = None) -> "WsbCliDriver | None":
        exe = _find_exe("wsb.exe")
        if exe is None:
            return None
        driver = cls(exe, config_mode, networking_value, disable_value, element_values)
        try:
            code, text = driver._run(["--help"], 20)
        except ExecutionRefused:
            return None
        return driver if code == 0 and "start" in text.lower() and "stop" in text.lower() else None

    def list_running(self) -> list[str]:
        """Ids of sandboxes that are not explicitly stopped. ``wsb list --raw`` gives JSON; if that is unavailable or does not
        look as expected, every GUID in the plain ``list`` output counts as running (the safe direction)."""
        code, text = self._run(["list", "--raw"], 30)
        if code == 0:
            parsed = parse_raw_list(text)
            if parsed is not None:
                return parsed
        code, text = self._run(["list"], 30)
        if code != 0:
            raise ExecutionRefused("wsb list failed; cannot confirm that no other sandbox is running")
        return sorted(set(_GUID.findall(text)))

    def start(self, xml: str, wsb_file: Path, timeout: float) -> str:
        config = xml if self.config_mode == "xml" else str(wsb_file)
        before = set(self.list_running())  # sandboxes that exist before ours (the owner may have opened one by hand)
        code, text = self._run(["start", "--config", config], timeout)
        ids = _GUID.findall(text)
        if code != 0 or len(set(ids)) != 1:
            foreign = self._stop_ours_after_unclear_start(before)
            raise ExecutionRefused("wsb start failed or did not report exactly one sandbox id"
                                   + ("; a sandbox may still be running (session marked stuck)" if self.start_unconfirmed else "")
                                   + ("; a sandbox that was already running was left alone, close it yourself" if foreign else ""))
        return ids[0]

    def _stop_ours_after_unclear_start(self, before: set[str]) -> bool:
        """A sandbox may have been launched even though no single id came back: stop the sandboxes that were not there before
        ``start`` (never one the owner opened by hand). If that cannot be confirmed, the session is stuck. Returns True when a
        pre-existing sandbox was left running."""
        try:
            for handle in self.list_running():
                if handle not in before:
                    self.stop(handle)
            now = set(self.list_running())
            self.start_unconfirmed = bool(now - before)
            return bool(now & before)
        except ExecutionRefused:
            self.start_unconfirmed = True
            return False

    def stop(self, handle: str, timeout: float = 60) -> None:
        try:
            self._run(["stop", "--id", handle], timeout)
        except ExecutionRefused:
            pass
        runner, self._runner = self._runner, None
        if runner is not None and runner.poll() is None:
            runner.terminate()


class LegacyDriver:
    """``WindowsSandbox.exe <file>.wsb``. It cannot list other instances, so the session relies on the host lock plus the
    runner handshake: if another instance was already open our LogonCommand never runs and startup is refused."""

    name = "windowssandbox-exe"
    runs_runner_itself = True  # LogonCommand in the .wsb starts the runner (as the sandbox's logon user, not System)
    runner_is_system = False  # that user (WDAGUtilityAccount) is an administrator without SeAssignPrimaryTokenPrivilege
    lists_instance_ids = False  # list_running() names host processes, never the "legacy-client" handle
    networking_value = "Disable"

    def __init__(self, exe: str, process_lister: Callable[[], "set[str] | None"] | None = None, *, grace_s: float = 3.0,
                 hcs_lister: Callable[[], "str | None"] | None = None, clock: Callable[[], float] = time.monotonic) -> None:
        self.exe = exe
        self._proc: subprocess.Popen | None = None
        self._lister = process_lister or self._tasklist
        self._hcs = hcs_lister or self._hcsdiag
        self._grace, self._clock = grace_s, clock
        self._last_seen: float | None = None

    @staticmethod
    def _hcsdiag() -> "str | None":
        """Output of ``hcsdiag list`` (compute systems), or None when there is no usable answer: the tool is absent, fails, or
        is run without the privileges it needs (unelevated it exits 27, "insufficient privileges"). None means NO INFORMATION,
        and the process-table heuristic alone decides; it is never read as "a sandbox is running"."""
        exe = _find_exe("hcsdiag.exe")
        if exe is None:
            return None
        try:
            done = subprocess.run([exe, "list"], capture_output=True, timeout=30, stdin=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.decode("utf-8", "replace") if done.returncode == 0 else None

    @staticmethod
    def _tasklist() -> "set[str] | None":
        """Lower-case image names of all host processes, or None when they cannot be listed."""
        exe = _find_exe("tasklist.exe")
        if exe is None:
            return None
        try:
            done = subprocess.run([exe, "/FO", "CSV", "/NH"], capture_output=True, timeout=30, stdin=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError):
            return None
        if done.returncode != 0:
            return None
        names = set()
        for line in done.stdout.decode("utf-8", "replace").splitlines():
            if line.startswith('"') and '","' in line:
                names.add(line[1:].split('","', 1)[0].lower())
        return names or None

    @classmethod
    def probe(cls) -> "LegacyDriver | None":
        exe = _find_exe("WindowsSandbox.exe")
        return cls(exe) if exe else None

    def list_running(self) -> list[str]:
        """Windows Sandbox host processes that are alive. The launcher exiting is NOT the guest dying, so this asks the
        host's process table; when the table cannot be read it answers "something is running" (fail closed)."""
        names = self._lister()
        if names is None:
            return ["unknown-process-state"]
        found = sorted(n for n in names if n in SANDBOX_PROCESSES)
        hcs = self._hcs()  # a compute system owned by the sandbox service also counts when the process names look clean
        if hcs is not None and "sandbox" in hcs.lower():
            found.append("hcs-compute-system")
        now = self._clock()
        if found:
            self._last_seen = now
            return found
        if self._last_seen is not None and now - self._last_seen < self._grace:
            return ["recently-seen"]  # heuristic grace period: process tables lag the VM teardown
        return []

    def start(self, xml: str, wsb_file: Path, timeout: float) -> str:
        try:
            self._proc = subprocess.Popen([self.exe, str(wsb_file)], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                          stderr=subprocess.DEVNULL)
        except OSError:
            raise ExecutionRefused("WindowsSandbox.exe could not be started") from None
        return "legacy-client"

    def stop(self, handle: str, timeout: float = 60) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            proc.wait(timeout=timeout)  # the guest shuts itself down after the stop marker
        except subprocess.TimeoutExpired:
            proc.terminate()
        # whether the VM is really gone is decided by list_running() (process table), never by this launcher exiting


def select_driver(cfg: WsbConfig) -> object:
    driver = (WsbCliDriver.probe(cfg.cli_config_mode, cfg.cli_networking_value, cfg.cli_disable_value, cfg.cli_element_values)
              or LegacyDriver.probe())
    if driver is None:
        raise ExecutionRefused("Windows Sandbox is not available (neither wsb.exe nor WindowsSandbox.exe was found); "
                               "enable the optional feature Containers-DisposableClientVM and reboot")
    return driver


# ------------------------------------------------------------------------------------------------ configuration
def runner_command(cfg: WsbConfig) -> str:
    """Command line of the in-VM runner (LogonCommand for the legacy driver, ``wsb exec -r System`` for the CLI)."""
    python = cfg.toolchains["python"].guest_exe("python")
    return f'"{python}" -B "{GUEST_RUNNER_DIR}\\win_runner.py" "{GUEST_EXCHANGE}"' + ("" if cfg.job_user else " --no-job-user")


def build_wsb_xml(cfg: WsbConfig, exchange_host: Path, tool_paths: dict[str, Path], *, networking: str = "Disable",
                  logon_command: bool = True, values: dict | None = None) -> str:
    """``values`` maps each "off" element (VGpu, Networking, AudioInput, ...) to the spelling the driver verified; elements not
    given use ``Disable`` (the .wsb schema), Networking uses ``networking``."""
    off = {element: "Disable" for element in config.XML_OFF_ELEMENTS}
    off["Networking"] = networking
    off.update(values or {})
    folders = [(RUNNER_SOURCE_DIR, GUEST_RUNNER_DIR, True)]
    folders += [(path, f"{GUEST_TOOLCHAINS}\\{name}", True) for name, path in sorted(tool_paths.items())]
    folders.append((exchange_host, GUEST_EXCHANGE, False))
    mapped = "".join(
        f"<MappedFolder><HostFolder>{escape(str(host))}</HostFolder><SandboxFolder>{escape(guest)}</SandboxFolder>"
        f"<ReadOnly>{'true' if readonly else 'false'}</ReadOnly></MappedFolder>" for host, guest, readonly in folders)
    command = runner_command(cfg)
    return (f"<Configuration><VGpu>{off['VGpu']}</VGpu><Networking>{off['Networking']}</Networking>"
            f"<AudioInput>{off['AudioInput']}</AudioInput><VideoInput>{off['VideoInput']}</VideoInput>"
            f"<PrinterRedirection>{off['PrinterRedirection']}</PrinterRedirection>"
            f"<ClipboardRedirection>{off['ClipboardRedirection']}</ClipboardRedirection><ProtectedClient>Enable</ProtectedClient>"
            f"<MemoryInMB>{cfg.memory_mb}</MemoryInMB><MappedFolders>{mapped}</MappedFolders>"
            + (f"<LogonCommand><Command>{escape(command)}</Command></LogonCommand>" if logon_command else "")
            + "</Configuration>")


def sandbox_disk_volume() -> Path | None:
    """A directory on the volume that holds the Windows Sandbox's disk, or None when it cannot be found. UNVERIFIED: the sandbox's
    differencing disk lives under ``%ProgramData%\\Microsoft\\Windows\\Containers`` on the system volume (documented, not
    observed on this host), so the best available stand-in is the ProgramData directory itself."""
    base = os.environ.get("ProgramData")
    if not base:
        return None
    path = Path(base)
    return path if path.is_dir() else None


# ------------------------------------------------------------------------------------------------ session
class WsbSession:
    def __init__(self, cfg: WsbConfig, driver, *, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep, poll_s: float = 0.05, liveness_s: float = 2.0) -> None:
        self.cfg, self.driver, self._clock, self._sleep, self._poll, self._liveness = cfg, driver, clock, sleep, poll_s, liveness_s
        self._state = threading.RLock()
        self._host_lock: HostLock | None = None
        self._handle: str | None = None
        self._base: Path | None = None
        self._exchange: Path | None = None
        self._jobs_run = 0
        self._needs_restart = False
        self._key = b""
        self._nonce = ""
        self._restart_thread: threading.Thread | None = None
        self._restart_error: ExecutionRefused | None = None
        self._stuck = False
        self._list_failures = 0
        self._counter_lock = threading.Lock()
        self.boots: list[float] = []
        self.restarts = 0
        self.untrusted_tooluse_samples = 0  # tool-use calls that failed as untrusted (unpackable tree, hostile result): counted, never an abort
        self.not_quiet_samples = 0  # jobs that could not be stopped: failed as untrusted, VM replaced (counted, never an abort)
        self.untrusted_multilang_samples = 0  # multilang jobs whose guest result was refused (flagged untrusted_result): counted, never an abort
        self.unresponsive_samples = 0  # jobs the guest never answered (deadline passed or the VM vanished): host trouble, counted apart from the model
        self.vm_lost_samples = 0  # the subset of those where the liveness check found the VM gone: reported as an infrastructure failure
        self._warned_disk = False
        self._closed = False
        atexit.register(self.close)

    # -- life cycle -------------------------------------------------------------------------------------------
    def _forbidden_roots(self) -> list[Path]:
        roots = [Path.home(), self.cfg.exchange_root, Path(tempfile.gettempdir()), Path(__file__).resolve().parents[2]]
        return [r for r in roots if r.exists()]

    def _forbidden_inside(self) -> list[Path]:
        """Folders that no mapped toolchain may lie INSIDE (the profile has its own allowlist, which lets AppData/Local/Programs/<tool>
        through): the exchange folder, the temp folder and this repository."""
        roots = [self.cfg.exchange_root, Path(tempfile.gettempdir()), Path(__file__).resolve().parents[2]]
        return [r for r in roots if r.exists()]

    def _start(self) -> None:
        cfg = self.cfg
        if self._stuck:
            raise ExecutionRefused("a previous Windows Sandbox could not be confirmed stopped; refusing to start another")
        if "python" not in cfg.toolchains:
            raise ExecutionRefused("windows-sandbox needs the 'python' toolchain mapped (it runs the in-VM runner)")
        if cfg.job_user and not getattr(self.driver, "runner_is_system", False):
            raise ExecutionRefused("the legacy WindowsSandbox.exe driver starts the runner as an administrator that cannot start "
                                   "processes as another user, so jobs would run as that administrator; install wsb.exe "
                                   "(Windows 11 24H2 or later) or set windows_sandbox.job_user to false explicitly")
        forbidden = self._forbidden_roots()
        inside = self._forbidden_inside()
        tools = {name: check_mapping_path(tc.host_path, forbidden, forbidden_inside=inside) for name, tc in cfg.toolchains.items()}
        if not (RUNNER_SOURCE_DIR / "win_runner.py").is_file():
            raise ExecutionRefused("the in-VM runner is missing")
        root = cfg.exchange_root
        if not root.is_dir() or bundle.is_link_like(os.lstat(root)):
            raise ExecutionRefused("exchange_root is not a real directory")
        if self._host_lock is None:
            self._host_lock = HostLock(root / "orrery_wsb_host.lock")
        self._host_lock.acquire(cfg.lock_timeout_s, self._sleep)
        if self.driver.list_running():
            raise ExecutionRefused("a Windows Sandbox instance is already running; close it first (only one can run per host)")
        base = Path(tempfile.mkdtemp(prefix="orrery_wsb_", dir=root))
        exchange = base / "exchange"
        try:
            os.mkdir(exchange)
            os.mkdir(exchange / "jobs")
            # Per-boot secret: the runner reads and deletes boot.key before it signals ready, and MACs every result with it.
            self._key, self._nonce = secrets.token_bytes(32), secrets.token_hex(16)
            self._write_new(exchange / "boot.key", self._key)
            self._write_new(exchange / "boot.nonce", self._nonce.encode("ascii"))
            runs_itself = getattr(self.driver, "runs_runner_itself", True)
            xml = build_wsb_xml(cfg, exchange.resolve(), tools, networking=getattr(self.driver, "networking_value", "Disable"),
                                logon_command=runs_itself, values=getattr(self.driver, "xml_values", lambda: None)())
            wsb_file = base / "vm.wsb"
            wsb_file.write_text(xml, encoding="utf-8")
            began = self._clock()
            self._base, self._exchange = base, exchange
            self._handle = self.driver.start(xml, wsb_file, cfg.boot_timeout_s)
            if not runs_itself:
                self.driver.start_runner(self._handle, runner_command(cfg))
            self._wait_ready(began)
            self.boots.append(self._clock() - began)
        except BaseException:
            if getattr(self.driver, "start_unconfirmed", False):
                self._stuck = True  # a sandbox may be running that we hold no id for: never start another
            self._teardown()
            if not self._stuck and self._host_lock is not None:
                self._host_lock.release()  # nothing is running: let another process have the one sandbox slot
            raise
        self._jobs_run = 0
        self._needs_restart = False

    def _wait_ready(self, began: float) -> None:
        ready = self._exchange / "ready.json"  # type: ignore[operator]
        deadline = began + self.cfg.boot_timeout_s
        refused = self._exchange / "refused.json"  # type: ignore[operator]
        while True:
            if os.path.lexists(refused):
                data = wire.parse_json(wire.read_untrusted_file(str(refused), MAX_READY_BYTES))
                reason = data.get("reason") if isinstance(data, dict) else None
                raise ExecutionRefused("the in-VM runner refused to start: " + (reason[:200] if type(reason) is str else "unknown"))
            if os.path.lexists(ready):
                data = wire.parse_json(wire.read_untrusted_file(str(ready), MAX_READY_BYTES))
                if not isinstance(data, dict) or data.get("proto") != 1 or data.get("runner") != "windows" or type(data.get("pid")) is not int \
                        or set(data) != {"proto", "runner", "pid", "net_problems", "key_proof", "job_user"}:
                    raise ExecutionRefused("the in-VM runner announced itself incorrectly")
                if self.cfg.job_user and data["job_user"] is not True:
                    raise ExecutionRefused("the in-VM runner does not confine jobs to a per-job user; refusing")
                if data["net_problems"] != []:
                    raise ExecutionRefused("the sandbox is not network-isolated; refusing to use it")
                proof = data["key_proof"]
                if type(proof) is not str or not hmac.compare_digest(proof, wire.ready_proof(self._key, self._nonce)):
                    raise ExecutionRefused("the in-VM runner did not prove that it holds the boot key")
                if os.path.lexists(self._exchange / "boot.key"):  # type: ignore[operator]
                    raise ExecutionRefused("the in-VM runner left the boot key in the exchange")
                return
            if self._clock() >= deadline:
                raise ExecutionRefused("the Windows Sandbox did not become ready in time (is another sandbox window open?)")
            self._sleep(self._poll)

    def _teardown(self) -> None:
        """Stop the VM and delete the exchange. The host lock stays held unless the VM is confirmed gone."""
        handle, base = self._handle, self._base
        self._handle = None
        if self._exchange is not None:
            try:
                fd = os.open(self._exchange / "stop", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                os.close(fd)
            except OSError:
                pass
        if handle is not None:
            self.driver.stop(handle)
        deadline = self._clock() + 60
        while self.driver.list_running():  # host-side process/instance query, never the launcher's exit status
            if self._clock() >= deadline:
                self._stuck = True
                return  # keep the exchange and the lock: we cannot prove the guest is gone
            self._sleep(0.25)
        self._exchange = None
        self._base = None
        self._key = b""
        if base is not None:
            wire.safe_rmtree(base)  # only here: the VM is confirmed stopped, so the guest cannot race the deletion

    def summary(self) -> dict:
        """Counters for the run report. Read under the counter lock, so the snapshot never straddles ``count_untrusted_multilang``."""
        with self._counter_lock:
            return {"boots": len(self.boots), "restarts": self.restarts, "not_quiet_samples": self.not_quiet_samples,
                    "untrusted_tooluse_samples": self.untrusted_tooluse_samples,
                    "untrusted_multilang_samples": self.untrusted_multilang_samples,
                    "unresponsive_samples": self.unresponsive_samples, "vm_lost_samples": self.vm_lost_samples}

    def close(self) -> None:
        with self._state:
            if self._closed:
                return
            self._closed = True
            if self.not_quiet_samples:
                logging.getLogger("orrery.exec_isolation").warning(
                    "windows-sandbox: %d sample(s) could not be stopped inside the guest and failed as untrusted_result (the VM was "
                    "replaced each time)", self.not_quiet_samples)
            if self.untrusted_tooluse_samples:
                logging.getLogger("orrery.exec_isolation").warning(
                    "windows-sandbox: %d tool-use call(s) failed as untrusted (the tree could not be sent, or the guest's result was refused)",
                    self.untrusted_tooluse_samples)
            with self._counter_lock:
                untrusted_multilang = self.untrusted_multilang_samples
            if untrusted_multilang:
                logging.getLogger("orrery.exec_isolation").warning(
                    "windows-sandbox: %d multilang sample(s) failed as untrusted (the guest's result was refused)", untrusted_multilang)
            if self.unresponsive_samples:
                logging.getLogger("orrery.exec_isolation").warning(
                    "windows-sandbox: %d sample(s) got no answer from the guest (%d of them because the VM was gone); they are host trouble, "
                    "not model results", self.unresponsive_samples, self.vm_lost_samples)
            thread = self._restart_thread
        if thread is not None:
            thread.join(timeout=120)  # outside the state lock: the thread needs it to notice that we are closed
        with self._state:
            self._teardown()
            if self._host_lock is not None and not self._stuck:
                self._host_lock.release()

    def count_untrusted_multilang(self) -> None:
        """Count one multilang job that failed as untrusted. Its own small lock, NOT ``_state``: the background restart that the same job
        scheduled holds ``_state`` for the whole restart, and the caller must not wait for it."""
        with self._counter_lock:
            self.untrusted_multilang_samples += 1

    def _restart_now(self) -> None:
        self.restarts += 1
        self._teardown()
        self._start()

    def _background_restart(self) -> None:
        with self._state:
            if not self._needs_restart or self._closed:
                return
            try:
                self._restart_now()
            except ExecutionRefused as exc:
                self._restart_error = exc

    def ensure_ready(self) -> None:
        with self._state:
            if self._closed:
                raise ExecutionRefused("the windows-sandbox session is closed")
            thread = self._restart_thread
        if thread is not None:
            thread.join()
        with self._state:
            self._restart_thread = None
            if self._restart_error is not None:
                error, self._restart_error = self._restart_error, None
                raise error
            self._ready_locked()

    def _ready_locked(self) -> None:
        if self._closed:
            raise ExecutionRefused("the windows-sandbox session is closed")
        if self._handle is None:
            self._start()
        elif self._needs_restart:
            self._restart_now()

    def capabilities(self) -> dict:
        self.ensure_ready()
        return langspec.win_capabilities(self.cfg)

    # -- jobs --------------------------------------------------------------------------------------------------
    def execute(self, build: Callable[[str], langspec.Plan], in_bundle_for: Callable[[langspec.Plan], bytes | None],
                wall_s: float | None = None) -> tuple[wire.JobResult | None, bytes | None, langspec.Plan]:
        """Run one job. Returns ``(result, out_bundle, plan)``; ``result`` is None when the guest never answered."""
        self.ensure_ready()  # may wait for a background restart, so it must not run under the state lock
        with self._state:
            self._ready_locked()
            exchange = self._exchange
            assert exchange is not None
            if shutil.disk_usage(exchange).free < self.cfg.min_free_mb << 20:  # the exchange is on the host's disk
                raise ExecutionRefused("not enough free disk space on the exchange volume; free space or lower min_free_mb")
            vhd = sandbox_disk_volume()
            if vhd is None and not self._warned_disk:
                self._warned_disk = True
                logging.getLogger("orrery.exec_isolation").warning(
                    "windows-sandbox: the volume that holds the Windows Sandbox disk could not be found (ProgramData is not set or "
                    "missing), so only the exchange volume's free space is checked")
            if vhd is not None and shutil.disk_usage(vhd).free < self.cfg.min_free_mb << 20:  # the VM's own disk grows on the host too
                raise ExecutionRefused("not enough free disk space on the volume that holds the Windows Sandbox disk; free space or "
                                       "lower min_free_mb")
            job = secrets.token_hex(16)
            plan = build(job)
            jobs = exchange / "jobs"
            wire.check_real_dir(str(jobs))
            job_dir = jobs / job
            os.mkdir(job_dir)
            try:  # nothing under the exchange is ever deleted while the VM runs: job dirs stay until teardown
                payload = in_bundle_for(plan)
                if payload is not None:
                    self._write_new(job_dir / "in.bundle", payload)
                self._write_new(job_dir / "spec.json.tmp", json.dumps(plan.spec).encode("utf-8"))
                os.replace(job_dir / "spec.json.tmp", job_dir / "spec.json")
                budget = sum(s["timeout_s"] for s in plan.steps) + 25 * len(plan.steps) + 30
                if wall_s is not None:  # a sample that overruns the caller's wall budget fails as a timeout, never aborts the eval
                    budget = min(budget, max(0.5, wall_s - 0.5))
                try:
                    result, out = self._await(job, job_dir, plan, budget)
                except GuestUnresponsive as gone:
                    self.unresponsive_samples += 1
                    self._needs_restart = True
                    self._schedule_restart()
                    if gone.vm_lost:  # the VM vanished: an infrastructure failure, not a run timeout of the candidate
                        self.vm_lost_samples += 1
                        return INFRA_FAILURE, None, plan
                    return None, None, plan
                except wire.UntrustedData:  # hostile output of THIS job: it fails, the run goes on on a fresh VM
                    self._needs_restart = True
                    self._schedule_restart()
                    return wire.UNTRUSTED, None, plan
                if result.status == "error" and result.error == "job-not-quiet":  # the runner could not stop the job: its tree is not returned
                    self.not_quiet_samples += 1
                    self._needs_restart = True
                    self._schedule_restart()
                    return wire.UNTRUSTED, None, plan
            except BaseException as exc:
                self._needs_restart = True
                if not isinstance(exc, KeyboardInterrupt):  # an interrupt must not start a VM behind the user's back
                    self._schedule_restart()
                raise
            self._jobs_run += 1
            if (result.dirty or result.status != "ok" or any(s.timed_out for s in result.steps)
                    or self._jobs_run >= self.cfg.max_batch_jobs or not self.cfg.trusted_input_batching):
                self._needs_restart = True
                self._schedule_restart()
            return result, out, plan

    @staticmethod
    def _write_new(path: Path, data: bytes) -> None:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)

    def _schedule_restart(self) -> None:
        if self._restart_thread is None or not self._restart_thread.is_alive():
            self._restart_thread = threading.Thread(target=self._background_restart, daemon=True)
            self._restart_thread.start()

    def _await(self, job: str, job_dir: Path, plan: langspec.Plan, budget: float) -> tuple[wire.JobResult, bytes | None]:
        """Wait for the runner's authenticated result. A missing, invalid or unexpected file or MAC is not an error by itself:
        a hostile job can write those first, so keep polling until the runner's valid ``result.mac`` arrives or the deadline
        passes. Raises GuestUnresponsive (nothing valid ever existed) or UntrustedData (something existed, nothing valid)."""
        mac_path = job_dir / "result.mac"
        self._list_failures = 0
        deadline = self._clock() + budget
        next_check = self._clock() + self._liveness
        saw_invalid = False
        while True:
            if os.path.lexists(mac_path):
                try:
                    return self._accept(job, job_dir, plan)
                except _NotYet:
                    saw_invalid = True
            now = self._clock()
            if now >= deadline:
                if saw_invalid:
                    raise wire.UntrustedData("the guest never produced an authenticated result for this job")
                raise GuestUnresponsive()
            if now >= next_check:
                next_check = now + self._liveness
                if self._handle is not None and not self._probe_alive():
                    raise GuestUnresponsive(vm_lost=True)
            self._sleep(self._poll)

    def _probe_alive(self) -> bool:
        """The liveness check, tolerant of the listing tool itself failing: one ``wsb list`` that times out or exits non-zero says nothing
        about the VM, so it is retried (``LIVENESS_FAILURES`` in a row, counted across polls, count as the VM being gone). A result that
        was already accepted never depends on this; only an answer that has not arrived yet does."""
        try:
            alive = self._guest_alive()
        except ExecutionRefused:
            self._list_failures += 1
            return self._list_failures < LIVENESS_FAILURES
        self._list_failures = 0
        return alive

    def _guest_alive(self) -> bool:
        """Is the VM still there? Drivers that list instance ids are asked for ours; the legacy driver only lists host
        processes, so for it any listed process means the sandbox is alive."""
        running = self.driver.list_running()
        return self._handle in running if getattr(self.driver, "lists_instance_ids", False) else bool(running)

    def _accept(self, job: str, job_dir: Path, plan: langspec.Plan) -> tuple[wire.JobResult, bytes | None]:
        try:
            wire.check_job_dir(str(job_dir))
            raw = wire.read_untrusted_file(str(job_dir / "result.json"), wire.MAX_RESULT_JSON)
            mac = wire.read_untrusted_file(str(job_dir / "result.mac"), 32)
        except wire.UntrustedData:
            raise _NotYet() from None
        except OSError:
            raise _NotYet() from None
        if len(mac) != 32 or not hmac.compare_digest(mac, wire.result_mac(self._key, job, raw)):
            raise _NotYet()
        # Authenticated by the runner: anything wrong from here on is final for this sample.
        limits = plan.spec["limits"]
        result = wire.validate_result(raw, job=job, steps=plan.steps, max_stdout=limits["max_stdout_bytes"],
                                      max_stderr=limits["max_stderr_bytes"])
        out = None
        if result.bundle_present:
            if not plan.return_tree:
                raise wire.UntrustedData("guest returned a bundle that was not requested")
            out = wire.read_untrusted_file(str(job_dir / "out.bundle"), result.bundle_size)
        elif os.path.lexists(job_dir / "out.bundle"):
            raise wire.UntrustedData("guest left an undeclared bundle")
        return result, out


class _NotYet(Exception):
    """The result files are not (yet) a valid, authenticated result."""


# ------------------------------------------------------------------------------------------------ adapter
_SESSION: WsbSession | None = None
_SESSION_LOCK = threading.Lock()


def get_session() -> WsbSession:
    global _SESSION
    with _SESSION_LOCK:
        if _SESSION is None:
            cfg = load_config().wsb
            _SESSION = WsbSession(cfg, select_driver(cfg))
        return _SESSION


def set_session(session: WsbSession | None) -> None:
    """Install (or clear) the process-wide session; used by tests and by callers that build their own driver."""
    global _SESSION
    with _SESSION_LOCK:
        _SESSION = session


def tree_root(workdir: object) -> Path:
    """The host Sandbox root for a ``workdir``; refuses anything that is not a ``.../orrery_tu_*/work`` real directory."""
    path = Path(str(workdir))
    root = path.parent
    if path.name != "work" or not root.name.startswith("orrery_tu_") or not path.is_dir() or not root.is_dir():
        raise ExecutionRefused("tool-use work directory is not a sandbox work directory")
    for item in (path, root):
        if bundle.is_link_like(os.lstat(item)):
            raise ExecutionRefused("tool-use work directory is a link")
    return root


def run_tooluse(session: WsbSession, request: dict) -> dict:
    root = tree_root(request.get("workdir"))
    try:
        payload = wire.pack_sandbox_tree(root)
    except wire.UntrustedData:  # the model's own files cannot be sent: that sample fails as untrusted, the run goes on
        return untrusted_tooluse(session)
    result, out, _plan = session.execute(lambda job: langspec.win_tooluse(session.cfg, request, job), lambda plan: payload,
                                         request["limits"].get("wall_time_s"))
    if result is None:
        return {"exit": -1, "stdout": b"", "stderr": b"", "truncated": False, "timed_out": True}
    if result is wire.UNTRUSTED:
        return untrusted_tooluse(session)
    if result is INFRA_FAILURE:
        return {"exit": -1, "stdout": b"", "stderr": b"[sandbox: " + INFRA_FLAG.encode() + b"]", "truncated": False, "timed_out": False}
    return finish_tooluse(root, result, out, request["limits"]["max_stderr_bytes"], session)


def untrusted_tooluse(session=None) -> dict:
    """The outcome of a tool-use call that failed as untrusted; counted on ``session`` (wsb and wsl sessions both keep the counter)."""
    if session is not None and hasattr(session, "untrusted_tooluse_samples"):
        lock = getattr(session, "_state", None)  # the session's own lock: concurrent callers must not lose a count
        if lock is not None:
            with lock:
                session.untrusted_tooluse_samples += 1
        else:
            session.untrusted_tooluse_samples += 1
    return {"exit": -1, "stdout": b"", "stderr": b"[sandbox: " + wire.UNTRUSTED_FLAG.encode() + b"]", "truncated": False,
            "timed_out": False}


def finish_tooluse(root: Path, result: wire.JobResult, out: bytes | None, max_stderr: int, session=None) -> dict:
    """Store the returned tree on the host and build the tool outcome. Shared with the wsl backend."""
    if result.status != "ok" or len(result.steps) != 1:
        raise ExecutionRefused("the guest could not run the job")
    step = result.steps[0]
    stderr = step.stderr
    truncated = step.truncated
    if out is not None:
        try:
            wire.apply_tree(root, wire.verify_bundle_bytes(out, result))
        except wire.UntrustedData:
            return untrusted_tooluse(session)
    if result.bundle_overflow or result.bundle_dropped:
        note = (b"\n[sandbox: some files could not be returned and were dropped]" if result.bundle_dropped else
                b"\n[sandbox: the work directory exceeded the transfer limit; its changes were discarded]")
        stderr, truncated = stderr[:max(0, max_stderr - len(note))] + note, True
    return {"exit": -1 if step.exit is None else step.exit, "stdout": step.stdout, "stderr": stderr,
            "truncated": truncated, "timed_out": step.timed_out}


def proc_outcomes(result: wire.JobResult | None, outcome_type) -> tuple:
    """Map a guest result to executors' ``(compile_outcome, run_outcome)`` pair."""
    if result is None:
        return None, outcome_type(None, b"", b"", True, 0.0, None, False)
    if result is INFRA_FAILURE:  # host trouble, never a pass and never a candidate timeout; the eval keeps going
        return outcome_type(None, b"", b"", False, 0.0, INFRA_FLAG, False), None
    if result is wire.UNTRUSTED:  # flagged, never a pass; the eval keeps going
        return outcome_type(None, b"", b"", False, 0.0, wire.UNTRUSTED_FLAG, False), None
    if result.status != "ok":
        raise ExecutionRefused("the guest could not run the job")

    def convert(step: wire.StepResult):
        return outcome_type(step.exit, step.stdout, step.stderr, step.timed_out, step.seconds, step.launch_error, step.truncated)

    compiles = [s for s in result.steps if s.label == "compile" and not s.skipped]
    runs = [s for s in result.steps if s.label == "run" and not s.skipped]
    failed = [s for s in compiles if s.exit != 0 or s.timed_out or s.launch_error]
    compile_step = failed[0] if failed else (compiles[-1] if compiles else None)
    return (convert(compile_step) if compile_step else None, convert(runs[0]) if runs else None)


def run_multilang(session: WsbSession, request: dict) -> tuple:
    outcome_type = request.get("outcome_type")
    if outcome_type is None:
        raise ExecutionRefused("multilang request does not carry its outcome type")
    result, _out, _plan = session.execute(lambda job: langspec.win_multilang(session.cfg, request, job), lambda plan: None,
                                          request["limits"].get("wall_time_s"))
    if result is wire.UNTRUSTED:
        session.count_untrusted_multilang()
    return proc_outcomes(result, outcome_type)


def windows_sandbox_backend(**request):
    """Registered adapter for ``ORRERY_EXEC_ISOLATION=windows-sandbox``."""
    kind = request.get("kind")
    session = get_session()
    if kind == "capabilities":
        return session.capabilities()
    if kind == "tooluse":
        return run_tooluse(session, request)
    if kind == "multilang":
        return run_multilang(session, request)
    raise ExecutionRefused("unsupported request kind for windows-sandbox")
