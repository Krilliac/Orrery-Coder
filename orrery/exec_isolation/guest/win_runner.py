"""In-VM job runner for the Windows Sandbox backend. Mapped read-only into the guest and started by LogonCommand:

    <mapped python> C:\\orrery_guest\\win_runner.py C:\\exchange

Protocol (exchange folder is the only channel; the host creates one job directory at a time):
  ready.json                   written once the runner is polling
  jobs/<32 hex>/in.bundle      optional input tree (work/ contents)
  jobs/<32 hex>/spec.json      trusted job spec; written last (atomic rename), so its presence means "go"
  jobs/<32 hex>/out.bundle     optional returned work tree
  jobs/<32 hex>/result.json    result (atomic rename), written after the job's process tree was killed
  stop                         the runner shuts the VM down
Each job runs in a freshly emptied ``C:\\sandbox`` on the guest's local disk (never inside the mapped folder), in a
kill-on-close Windows job object with active-process and memory ceilings. Stdlib only. Windows only.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from ctypes import wintypes

try:
    from . import exchange, jobcore, winuser
except ImportError:  # run as a script inside the VM
    import exchange  # type: ignore[no-redef]
    import jobcore  # type: ignore[no-redef]
    import winuser  # type: ignore[no-redef]

SANDBOX_ROOT = r"C:\sandbox"
MIRROR_ROOT = r"C:\orrery_mirrors"
RUNNER_DIR = r"C:\orrery_guest"
JOB_QUOTA_BYTES = 2 << 30  # NTFS quota per job user on the guest's system volume
_PASSTHROUGH = ("SystemRoot", "windir", "SystemDrive", "COMSPEC", "PATHEXT", "PROCESSOR_ARCHITECTURE",
                "NUMBER_OF_PROCESSORS", "OS", "ProgramFiles", "ProgramFiles(x86)", "ProgramW6432", "CommonProgramFiles",
                "ProgramData", "ALLUSERSPROFILE")

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
ntdll = ctypes.WinDLL("ntdll")


class _IoCounters(ctypes.Structure):
    _fields_ = [(n, ctypes.c_ulonglong) for n in ("r", "w", "o", "rb", "wb", "ob")]


class _Basic(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong),
                ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]


class _Extended(ctypes.Structure):
    _fields_ = [("Basic", _Basic), ("Io", _IoCounters), ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t)]


class _ProcessEntry(ctypes.Structure):
    _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("th32ProcessID", wintypes.DWORD),
                ("th32DefaultHeapID", ctypes.c_size_t), ("th32ModuleID", wintypes.DWORD),
                ("cntThreads", wintypes.DWORD), ("th32ParentProcessID", wintypes.DWORD),
                ("pcPriClassBase", ctypes.c_long), ("dwFlags", wintypes.DWORD), ("szExeFile", ctypes.c_wchar * 260)]


k32.CreateJobObjectW.restype = wintypes.HANDLE
k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
k32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
k32.TerminateJobObject.restype = wintypes.BOOL
k32.QueryInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p]
k32.QueryInformationJobObject.restype = wintypes.BOOL
k32.CloseHandle.argtypes = [wintypes.HANDLE]
k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
k32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
k32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_ProcessEntry)]
k32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_ProcessEntry)]
ntdll.NtResumeProcess.argtypes = [wintypes.HANDLE]


def snapshot_processes() -> dict[int, str]:
    handle = k32.CreateToolhelp32Snapshot(2, 0)
    found: dict[int, str] = {}
    if handle in (None, wintypes.HANDLE(-1).value):
        return found
    try:
        entry = _ProcessEntry()
        entry.dwSize = ctypes.sizeof(entry)
        ok = k32.Process32FirstW(handle, ctypes.byref(entry))
        while ok:
            found[int(entry.th32ProcessID)] = entry.szExeFile
            ok = k32.Process32NextW(handle, ctypes.byref(entry))
    finally:
        k32.CloseHandle(handle)
    return found


def _drain(stream, limit: int, tail: bool, sink: dict) -> None:
    buf = bytearray()
    total = 0
    try:
        while True:
            chunk = stream.read1(65536)
            if not chunk:
                break
            total += len(chunk)
            if tail:
                buf += chunk
                if len(buf) > 2 * limit:
                    del buf[:len(buf) - limit]
            elif len(buf) < limit:
                buf += chunk[:limit - len(buf)]
    except (OSError, ValueError):
        pass
    finally:
        sink["data"] = bytes(buf[-limit:] if tail else buf)
        sink["total"] = total


class _Accounting(ctypes.Structure):
    """JOBOBJECT_BASIC_ACCOUNTING_INFORMATION"""
    _fields_ = [("TotalUserTime", ctypes.c_longlong), ("TotalKernelTime", ctypes.c_longlong), ("ThisPeriodTotalUserTime", ctypes.c_longlong),
                ("ThisPeriodTotalKernelTime", ctypes.c_longlong), ("TotalPageFaultCount", wintypes.DWORD), ("TotalProcesses", wintypes.DWORD),
                ("ActiveProcesses", wintypes.DWORD), ("TotalTerminatedProcesses", wintypes.DWORD)]


def _active_processes(job) -> int | None:
    """ActiveProcesses of the job object; None when it cannot be queried."""
    info = _Accounting()
    if not k32.QueryInformationJobObject(job, 1, ctypes.byref(info), ctypes.sizeof(info), None):  # JobObjectBasicAccountingInformation
        return None
    return int(info.ActiveProcesses)


class WindowsExecutor:
    """Runs one step inside a fresh job object. ``dirty`` collects reasons the VM should not be reused."""

    def __init__(self, job_memory_mb: int = 2048, max_processes: int = 256, manager=None) -> None:
        self.job_memory_mb = job_memory_mb
        self.max_processes = max_processes
        self.dirty: list[str] = []
        self.manager = manager  # winuser.JobUserManager: every job runs as a fresh unprivileged user; None = as the runner
        self._user = None

    def prepare(self) -> None:
        """Called by the exchange loop before a job: create the job's unprivileged user. Raises (the job is refused)."""
        if self.manager is not None:
            os.makedirs(SANDBOX_ROOT, exist_ok=True)
            self._user = self.manager.create()

    def adopt_inputs(self) -> None:
        """After the input files are written and before the first step: make the job user the owner of everything under its work
        paths, so the per-job disk quota (charged to the owner) covers files the job appends to. The owner of every entry is read back;
        a failure raises (the job is refused)."""
        if self._user is not None:
            self.manager.adopt(self._user)

    def quiesce(self) -> None:
        """After the last step and before the work tree is read back: delete the job user's tasks and kill its processes until none
        are left. Raises NotQuiet when they cannot be stopped (the tree is then not returned)."""
        if self._user is not None:
            problems = self.manager.quiesce(self._user)
            self.dirty.extend(problems)
            if "not-quiet" in problems:
                raise jobcore.NotQuiet()

    def finish(self) -> None:
        user, self._user = self._user, None
        if user is not None:
            self.dirty.extend(self.manager.destroy(user))

    def _new_job(self):
        job = k32.CreateJobObjectW(None, None)
        if not job:
            raise OSError("CreateJobObject failed")
        info = _Extended()
        info.Basic.LimitFlags = 0x8 | 0x200 | 0x2000  # active process, job memory, kill on close
        info.Basic.ActiveProcessLimit = self.max_processes
        info.JobMemoryLimit = self.job_memory_mb << 20
        if not k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
            k32.CloseHandle(job)
            raise OSError("SetInformationJobObject failed")
        return job

    def _end_job(self, job, wait_s: float = 3.0) -> list[str]:
        """Terminate the job object, then ask it how many processes are still active BEFORE closing the handle (closing it is the last
        thing that could still kill them). Returns the reasons the VM is not clean: a failed terminate, a count that cannot be read, or
        processes still active after ``wait_s``."""
        problems: list[str] = []
        if not k32.TerminateJobObject(job, 1):
            problems.append("terminate-job-failed")
        deadline = time.monotonic() + wait_s
        while True:
            active = _active_processes(job)
            if active == 0:
                break
            if time.monotonic() >= deadline:
                problems.append("job-processes-active" if active else "job-accounting-unreadable")
                break
            time.sleep(0.05)
        k32.CloseHandle(job)
        return problems

    def run(self, argv, cwd, env, timeout, max_out, max_err, tail) -> jobcore.StepOutcome:
        started = time.monotonic()
        try:
            job = self._new_job()
        except OSError as exc:
            return jobcore.StepOutcome(None, launch_error="OSError: job object unavailable", seconds=0.0)
        proc = None
        try:
            if self._user is not None:
                proc = self.manager.api.spawn(self._user.token, argv, cwd, env)  # suspended, under the job user's token
            else:
                proc = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, creationflags=0x4 | 0x8000000 | 0x200)  # suspended
            if not k32.AssignProcessToJobObject(job, int(proc._handle)):  # noqa: SLF001
                proc.kill()
                raise OSError("assign failed")
            ntdll.NtResumeProcess(int(proc._handle))  # noqa: SLF001
        except (OSError, ValueError, winuser.JobUserError) as exc:
            if proc is not None:
                proc.kill()
            k32.CloseHandle(job)
            return jobcore.StepOutcome(None, launch_error=type(exc).__name__ + ": process launch refused",
                                       seconds=time.monotonic() - started)
        sinks = ({}, {})
        readers = [threading.Thread(target=_drain, args=(proc.stdout, max_out, tail, sinks[0]), daemon=True),
                   threading.Thread(target=_drain, args=(proc.stderr, max_err, tail, sinks[1]), daemon=True)]
        for reader in readers:
            reader.start()
        timed_out = False
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
        self.dirty.extend(self._end_job(job))  # always: nothing may outlive its step
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.dirty.append("process-survived-kill")
        for reader in readers:
            reader.join(timeout=5)
            if reader.is_alive():
                self.dirty.append("output-pipe-held-open")
        jobcore.close_idle_streams((proc.stdout, proc.stderr), readers)
        if timed_out:
            self.dirty.append("timeout")
        if hasattr(proc, "close"):
            proc.close()
        out = sinks[0].get("data", b"")
        err = sinks[1].get("data", b"")
        truncated = sinks[0].get("total", 0) > max_out
        return jobcore.StepOutcome(None if timed_out else proc.returncode, timed_out,
                                   truncated or sinks[1].get("total", 0) > max_err, out, err,
                                   time.monotonic() - started)


def mirror_without(directory: str, hidden: set[str], index: int, root: str) -> str:
    """Copy of ``directory`` (files only) minus the hidden tool names, made fresh for ONE job under ``root`` (a private,
    random per-job directory that the runner deletes afterwards). There is deliberately no cache shared between jobs:
    a job could poison it for the next one."""
    try:
        entries = [e for e in os.scandir(directory)]
    except OSError:
        return directory
    pathext = {e.lower() for e in os.environ.get("PATHEXT", ".EXE;.CMD;.BAT").split(";")}

    def is_hidden(name: str) -> bool:
        low = name.lower()
        stem, dot, ext = low.rpartition(".")
        return low in hidden or (bool(dot) and "." + ext in pathext and stem in hidden)

    if not any(is_hidden(e.name) for e in entries):
        return directory
    if len(entries) > 3000:
        raise OSError("directory too large to mirror")
    target = os.path.join(root, f"m{index}")
    os.makedirs(target, exist_ok=True)
    for entry in entries:
        if entry.is_file() and not is_hidden(entry.name):
            shutil.copy2(entry.path, os.path.join(target, entry.name))
    return target


def process_job(job_dir: str, executor, key: bytes | None = None) -> None:
    mirror_dir = os.path.join(MIRROR_ROOT, os.urandom(8).hex())  # per job, random, removed below
    try:
        exchange.process_job(
            job_dir, executor, sandbox_root=SANDBOX_ROOT, tokens={"SystemRoot": os.environ.get("SystemRoot", r"C:\Windows")},
            passthrough={k: os.environ[k] for k in _PASSTHROUGH if k in os.environ},
            mirror=lambda d, h, i: mirror_without(d, h, i, mirror_dir), snapshot=snapshot_processes, key=key)
    finally:
        shutil.rmtree(mirror_dir, ignore_errors=True)


def _command_output(name: str, args: list[str]) -> str | None:
    exe = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", name)
    if name == "powershell.exe":
        exe = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "WindowsPowerShell", "v1.0", name)
    try:
        done = subprocess.run([exe, *args], capture_output=True, timeout=30, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.decode("utf-8", "replace") if done.returncode == 0 else None


def network_problems() -> list[str]:
    base = ["-NoProfile", "-NonInteractive", "-Command"]
    return exchange.network_problems(_command_output("powershell.exe", base + [exchange.ADDRESS_COMMAND]),
                                     _command_output("powershell.exe", base + [exchange.ROUTE_COMMAND]))


def build_manager(exchange_dir: str):
    """The per-job user manager, with a preflight that PROVES the confinement instead of assuming it. A throw-away user is
    created, and in CHILD PROCESSES under its token (the path a job takes): ``whoami /groups`` must show no administrator or
    high integrity; the mapped python must start (toolchain readable, desktop usable); and creating a file in the exchange folder and
    in its jobs folder, and reading, opening for write, renaming and deleting a host-created file in it (boot.nonce) must each fail
    with ACCESS_DENIED (mapped-folder DACLs may not be enforced). The runner folder is a read-only mapping of repository source and is
    not protected. The user is deleted again. Returns
    (manager, None) or (None, reason): the runner then refuses to start instead of running jobs as itself."""
    try:
        api = winuser.Win32UserApi()
        manager = winuser.JobUserManager(api, work_paths=[SANDBOX_ROOT], protected_paths=[exchange_dir],
                                         quota_bytes=JOB_QUOTA_BYTES)
        os.makedirs(SANDBOX_ROOT, exist_ok=True)
        user = manager.create()
        problems: list[str] = []
        try:
            executor = WindowsExecutor(manager=manager)
            executor._user = user  # noqa: SLF001 - the preflight runs under the same spawn path as a job (output read on threads)
            env = {"SystemRoot": os.environ.get("SystemRoot", r"C:\Windows")}
            system32 = os.path.join(env["SystemRoot"], "System32")
            def run(argv):
                return executor.run(argv, SANDBOX_ROOT, env, 30.0, 65536, 65536, False)
            problems += manager.process_problems(user, run, whoami=os.path.join(system32, "whoami.exe"), python=sys.executable)
            nonce = os.path.join(exchange_dir, "boot.nonce")  # created by the host, so it carries the host's ACL, not ours
            problems += manager.access_problems(user, run, python=sys.executable, probes=[
                ("exchange", "create", exchange_dir), ("jobs", "create", os.path.join(exchange_dir, "jobs")),
                ("nonce-read", "read", nonce), ("nonce-write", "write", nonce), ("nonce-rename", "rename", nonce),
                ("nonce-delete", "delete", nonce), ("exchange-list", "list", exchange_dir),
                ("jobs-list", "list", os.path.join(exchange_dir, "jobs"))])
            problems += executor.dirty
        except Exception:
            problems.append("preflight")
        problems += manager.destroy(user)
        if problems:
            return None, "the per-job user preflight failed: " + ",".join(problems)[:150]
        return manager, None
    except Exception as exc:
        return None, "per-job users are unavailable: " + type(exc).__name__


def refuse(exchange_dir: str, reason: str) -> int:
    exchange.atomic_write(os.path.join(exchange_dir, "refused.json"), json.dumps({"reason": reason}).encode())
    return 3


def main(argv: list[str]) -> int:
    exchange_dir = argv[1] if len(argv) > 1 else r"C:\exchange"
    jobs = os.path.join(exchange_dir, "jobs")
    done: set[str] = set()
    key = exchange.take_key(os.path.join(exchange_dir, "boot.key"))
    if key is None:
        return refuse(exchange_dir, "the per-boot key was not delivered")
    nonce = os.path.join(exchange_dir, "boot.nonce")
    nonce_value = (exchange.read_capped(nonce, 64) or b"").decode("ascii", "replace")
    problems = network_problems()
    if problems:  # fail closed: the host also checks, but a runner that sees a network never says "ready"
        return refuse(exchange_dir, "network is not isolated: " + ", ".join(problems)[:200])
    manager = None
    if "--no-job-user" not in argv:  # the default; a config flag turns it off explicitly, never a failure
        manager, why = build_manager(exchange_dir)
        if manager is None:
            return refuse(exchange_dir, why or "per-job users are unavailable")
    if manager is not None:  # best-effort SeDebugPrivilege (lets the quiesce check read every process owner): record whether it was granted
        exchange.atomic_write(os.path.join(exchange_dir, "runner.log"),
                              f"debug_privilege={bool(getattr(manager.api, 'debug_privilege', False))}\n".encode("ascii"))
    executor = WindowsExecutor(manager=manager)
    exchange.atomic_write(os.path.join(exchange_dir, "ready.json"), json.dumps({
        "proto": jobcore.PROTO, "runner": "windows", "pid": os.getpid(), "net_problems": [], "job_user": manager is not None,
        "key_proof": exchange.ready_proof(key, nonce_value)}).encode())
    while True:
        if os.path.isfile(os.path.join(exchange_dir, "stop")):
            subprocess.run(["shutdown", "/s", "/t", "0"], check=False)
            return 0
        for path in exchange.pending_jobs(jobs, done):
            done.add(os.path.basename(path))
            process_job(path, executor, key)
        time.sleep(0.05)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
