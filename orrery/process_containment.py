"""Bounded process-tree execution for trusted native tools.

This enforces resource limits and process lifetime, without filesystem/network isolation.
"""
from __future__ import annotations

import functools
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

IS_WINDOWS = os.name == "nt"
JOB_MEMORY_BYTES = 2 << 30
# POSIX managed runtimes (.NET CoreCLR, PowerShell) reserve far more virtual memory than 2 GiB at start-up, so a 2 GiB
# RLIMIT_AS kills them before the sample runs.  They are therefore never started by this module: they run only in a
# root-owned transient systemd unit started by the sample launcher (orrery-zero/ops/gcp/orrery_sample_launcher.py), whose
# limits (MemoryMax 2 GiB incl. shared memory, MemorySwapMax 0, TasksMax, LimitAS 12 GiB, LimitDATA 2 GiB, ...) the sample
# cannot touch.  Measured smallest RLIMIT_AS on Linux CI: pwsh 3.6-4.0 GiB, dotnet run 7.5 GiB, dotnet build 8.3 GiB.
MANAGED_RUNTIME_MEMORY_BYTES = 12 << 30
JOB_ACTIVE_PROCESSES = 32
JOB_CPU_SECONDS = 120


class SandboxError(OSError):
    pass


class _ProcessGroup:
    """Own a Windows job or signal the original POSIX process group.

    Windows assignment happens while the child is suspended. Failure prevents resume.
    POSIX descendants can leave the original group and escape its cleanup.
    """

    def __init__(self, proc: subprocess.Popen):
        self.proc = proc
        self.job = None
        self.job_error = ""
        if IS_WINDOWS:
            self.job, self.job_error = _assign_job(proc)

    @property
    def contained(self) -> bool:
        """Whether a Windows job is assigned or the original POSIX group is available."""
        return (not IS_WINDOWS) or self.job is not None

    def kill(self) -> None:
        try:
            if IS_WINDOWS:
                if self.job is not None:
                    _kernel32().TerminateJobObject(self.job, 1)
                else:
                    self.proc.kill()  # uncontained suspended children must never be resumed
            else:
                import signal
                os.killpg(self.proc.pid, signal.SIGKILL)
        except (OSError, subprocess.SubprocessError, ProcessLookupError):
            pass
        try:
            self.proc.kill()
        except OSError:
            pass

    def close(self) -> None:
        """Kill stragglers (a script that left a background process behind) and release the job handle."""
        self.kill()
        job = self.job
        self.job = None
        if job is not None:
            _kernel32().CloseHandle(job)


if IS_WINDOWS:
    import ctypes as _ctypes
    from ctypes import wintypes as _wintypes

    class _ThreadEntry(_ctypes.Structure):  # THREADENTRY32; one module-level type so every thread shares the prototypes
        _fields_ = [("dwSize", _wintypes.DWORD), ("cntUsage", _wintypes.DWORD), ("th32ThreadID", _wintypes.DWORD),
                    ("th32OwnerProcessID", _wintypes.DWORD), ("tpBasePri", _wintypes.LONG), ("tpDeltaPri", _wintypes.LONG),
                    ("dwFlags", _wintypes.DWORD)]

    class _JobBasicLimitInformation(_ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", _ctypes.c_int64), ("PerJobUserTimeLimit", _ctypes.c_int64),
                    ("LimitFlags", _wintypes.DWORD), ("MinimumWorkingSetSize", _ctypes.c_size_t),
                    ("MaximumWorkingSetSize", _ctypes.c_size_t), ("ActiveProcessLimit", _wintypes.DWORD),
                    ("Affinity", _ctypes.c_size_t), ("PriorityClass", _wintypes.DWORD), ("SchedulingClass", _wintypes.DWORD)]

    class _JobExtendedLimitInformation(_ctypes.Structure):
        _fields_ = [("BasicLimitInformation", _JobBasicLimitInformation), ("IoInfo", _ctypes.c_uint64 * 6),
                    ("ProcessMemoryLimit", _ctypes.c_size_t), ("JobMemoryLimit", _ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", _ctypes.c_size_t), ("PeakJobMemoryUsed", _ctypes.c_size_t)]


_KERNEL32_LOCK = threading.Lock()
_NTDLL_LOCK = threading.Lock()


@functools.lru_cache(maxsize=None)
def _kernel32_unlocked():
    return _load_kernel32()


def _kernel32():
    """kernel32 with every prototype set exactly once (``build_sft`` runs sandboxes from several threads)."""
    with _KERNEL32_LOCK:
        return _kernel32_unlocked()


@functools.lru_cache(maxsize=None)
def _ntdll_unlocked():
    import ctypes
    from ctypes import wintypes

    lib = ctypes.WinDLL("ntdll")
    lib.NtResumeProcess.argtypes = [wintypes.HANDLE]
    lib.NtResumeProcess.restype = ctypes.c_long
    return lib


def _ntdll():
    """ntdll with NtResumeProcess prototype set exactly once."""
    with _NTDLL_LOCK:
        return _ntdll_unlocked()


def _load_kernel32():
    import ctypes
    from ctypes import wintypes

    lib = ctypes.WinDLL("kernel32", use_last_error=True)
    lib.CreateJobObjectW.restype = wintypes.HANDLE
    lib.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    lib.SetInformationJobObject.restype = wintypes.BOOL
    lib.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    lib.AssignProcessToJobObject.restype = wintypes.BOOL
    lib.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    lib.TerminateJobObject.restype = wintypes.BOOL
    lib.TerminateJobObject.argtypes = [wintypes.HANDLE, ctypes.c_uint]
    lib.CloseHandle.restype = wintypes.BOOL
    lib.CloseHandle.argtypes = [wintypes.HANDLE]
    lib.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    lib.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    lib.Thread32First.restype = wintypes.BOOL
    lib.Thread32First.argtypes = [wintypes.HANDLE, ctypes.POINTER(_ThreadEntry)]
    lib.Thread32Next.restype = wintypes.BOOL
    lib.Thread32Next.argtypes = [wintypes.HANDLE, ctypes.POINTER(_ThreadEntry)]
    lib.OpenThread.restype = wintypes.HANDLE
    lib.OpenThread.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    lib.ResumeThread.restype = wintypes.DWORD
    lib.ResumeThread.argtypes = [wintypes.HANDLE]
    lib.GetShortPathNameW.restype = wintypes.DWORD
    lib.GetShortPathNameW.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD]
    return lib


_CREATE_SUSPENDED = 0x00000004


def _resume_process(pid: int, handle: int | None = None) -> None:
    """Resume a process created with CREATE_SUSPENDED. ``NtResumeProcess`` (ntdll, one call) when available; otherwise
    the documented route: enumerate the system's threads with Toolhelp32 and ``ResumeThread`` the ones owned by ``pid``."""
    import ctypes

    if handle is not None:
        try:
            if _ntdll().NtResumeProcess(handle) == 0:
                return
        except (OSError, AttributeError):
            pass
    lib = _kernel32()
    snapshot = lib.CreateToolhelp32Snapshot(0x4, 0)  # TH32CS_SNAPTHREAD
    if snapshot is None or snapshot == ctypes.c_void_p(-1).value:
        raise OSError("CreateToolhelp32Snapshot failed")
    resumed = 0
    try:
        entry = _ThreadEntry()
        entry.dwSize = ctypes.sizeof(entry)
        more = lib.Thread32First(snapshot, ctypes.byref(entry))
        while more:
            if entry.th32OwnerProcessID == pid:
                thread = lib.OpenThread(0x0002, False, entry.th32ThreadID)  # THREAD_SUSPEND_RESUME
                if thread:
                    try:
                        if lib.ResumeThread(thread) != 0xFFFFFFFF:
                            resumed += 1
                    finally:
                        lib.CloseHandle(thread)
            more = lib.Thread32Next(snapshot, ctypes.byref(entry))
    finally:
        lib.CloseHandle(snapshot)
    if resumed == 0:
        raise OSError(f"could not resume process {pid}")


def _spawn(argv: list[str], kwargs: dict) -> tuple[subprocess.Popen, "_ProcessGroup"]:
    """Start ``argv`` already inside its kill group. Windows: created suspended, put in a job object, then resumed, so
    no descendant can exist outside the job. POSIX starts a new process group;
    descendants that leave it escape group cleanup.
    """
    if not IS_WINDOWS:
        kwargs = dict(kwargs)
        kwargs["start_new_session"] = True
        # The fresh trusted interpreter sets limits before exec. Avoid preexec_fn,
        # which can deadlock after fork when evaluator worker threads hold locks.
        bootstrap = str(Path(__file__).with_name("_posix_exec_limits.py"))
        limited_argv = [sys.executable, "-I", "-S", "-B", bootstrap, str(JOB_MEMORY_BYTES),
                        str(JOB_ACTIVE_PROCESSES), str(JOB_CPU_SECONDS), *argv]
        proc = subprocess.Popen(limited_argv, **kwargs)
        return proc, _ProcessGroup(proc)
    kwargs = dict(kwargs)
    kwargs["creationflags"] = kwargs.get("creationflags", 0) | _CREATE_SUSPENDED | subprocess.CREATE_NO_WINDOW
    proc = subprocess.Popen(argv, **kwargs)
    group = None
    try:
        group = _ProcessGroup(proc)
        if not group.contained:
            raise SandboxError("process containment unavailable")
        _resume_process(proc.pid, int(proc._handle))  # noqa: SLF001 - Popen exposes no public handle
    except BaseException:
        try:
            proc.kill()
            proc.wait(timeout=10)
        finally:
            if group is not None:
                group.close()
            for stream in (proc.stdout, proc.stderr):
                if stream is not None:
                    stream.close()
        raise
    return proc, group


def _assign_job(proc: subprocess.Popen):
    """``(job, "")`` for a kill-on-close job object holding ``proc``, or ``(None, reason)`` when Windows refuses it
    three times (e.g. a parent job that forbids nesting)."""
    import ctypes

    lib = _kernel32()
    error = "unknown"
    for attempt in range(3):
        job = None
        try:
            job = lib.CreateJobObjectW(None, None)
            if not job:
                error = f"CreateJobObjectW failed ({ctypes.get_last_error()})"
                continue
            info = _JobExtendedLimitInformation()
            # KILL_ON_JOB_CLOSE | JOB_MEMORY | ACTIVE_PROCESS | JOB_TIME
            info.BasicLimitInformation.LimitFlags = 0x2000 | 0x200 | 0x8 | 0x4
            info.BasicLimitInformation.ActiveProcessLimit = JOB_ACTIVE_PROCESSES
            info.BasicLimitInformation.PerJobUserTimeLimit = JOB_CPU_SECONDS * 10_000_000
            info.JobMemoryLimit = JOB_MEMORY_BYTES
            if not lib.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
                error = f"SetInformationJobObject failed ({ctypes.get_last_error()})"
            elif not lib.AssignProcessToJobObject(job, int(proc._handle)):  # noqa: SLF001 - Popen exposes no public handle
                error = f"AssignProcessToJobObject failed ({ctypes.get_last_error()})"
            else:
                assigned_job = job
                job = None  # transfer handle ownership to the caller
                return assigned_job, ""
        except (OSError, AttributeError, ValueError) as exc:
            error = f"{type(exc).__name__}: {exc}"
        finally:
            if job:
                lib.CloseHandle(job)
        time.sleep(0.05)
    return None, error


def capture_bounded(proc, group, *, timeout: float, limit: int = 64 << 10) -> tuple[bytes, bytes]:
    """Drain both binary pipes while retaining at most ``limit`` bytes per stream.

    This owns process cleanup before constructing or starting any reader thread.
    """
    buffers = [bytearray(), bytearray()]
    started = []

    def drain(stream, buffer):
        try:
            while chunk := stream.read(8192):
                buffer.extend(chunk[:max(0, limit - len(buffer))])
        except (OSError, ValueError):
            pass
        finally:
            stream.close()

    try:
        for stream, buffer in zip((proc.stdout, proc.stderr), buffers):
            reader = threading.Thread(target=drain, args=(stream, buffer), daemon=True)
            reader.start()
            started.append(reader)
        proc.wait(timeout=timeout)
    finally:
        group.close()
        try:
            proc.wait(timeout=10)
        except Exception:
            pass
        for reader in started:
            reader.join(timeout=3)
        for index, stream in enumerate((proc.stdout, proc.stderr)):
            if index < len(started) and started[index].is_alive():
                continue  # the reader owns its pipe until its read completes
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
    return bytes(buffers[0]), bytes(buffers[1])



def spawn_contained(argv, kwargs, *, timeout, memory_bytes=JOB_MEMORY_BYTES,
                    active_processes=JOB_ACTIVE_PROCESSES):
    """Create a contained child before it can execute. Caller enforces wall timeout.

    Windows jobs enforce aggregate memory, CPU and process ceilings. POSIX uses
    per-process AS/CPU/file-size limits plus original-process-group cleanup, and preserves
    the real user's inherited NPROC limit (see _posix_exec_limits.py).
    Caller-supplied limits currently must equal these ceilings.
    """
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be positive and finite")
    if memory_bytes != JOB_MEMORY_BYTES or active_processes != JOB_ACTIVE_PROCESSES:
        raise ValueError("custom process limits are not supported")
    return _spawn(argv, kwargs)


# --- sample launcher client (POSIX) ---------------------------------------------------------------------------------------
# One root service per label listens on a unix socket that only that label's evaluator uid can open (SO_PEERCRED is checked
# server-side).  A request is a fixed schema: argv, ``src`` (a scratch directory under the label's scratch parent, an environment
# and a timeout.  The launcher chooses the user, the limits and every unit property; the caller cannot.
LAUNCHER_ENV = "ORRERY_SAMPLE_SOCKET"
SCRATCH_ENV = "ORRERY_SAMPLE_SCRATCH"


class LauncherUnavailable(OSError):
    pass


def launcher_unavailable_reason() -> str:
    """Empty when a launcher socket and a scratch parent are configured and present; otherwise why not."""
    if IS_WINDOWS:
        return "managed runtimes use the Windows job limit, not the launcher"
    sock, scratch = os.environ.get(LAUNCHER_ENV), os.environ.get(SCRATCH_ENV)
    if not sock or not scratch:
        return f"{LAUNCHER_ENV} / {SCRATCH_ENV} are not set"
    if not os.path.exists(sock):
        return f"launcher socket {sock} does not exist"
    if not os.path.isdir(scratch):
        return f"scratch parent {scratch} does not exist"
    return ""


def sample_scratch(prefix: str) -> Optional[str]:
    """A fresh 0700 per-launch directory inside the label's scratch parent, or ``None`` when no launcher is configured."""
    if launcher_unavailable_reason():
        return None
    import tempfile
    return tempfile.mkdtemp(prefix=prefix, dir=os.environ[SCRATCH_ENV])


def launcher_run(argv, cwd, env, timeout, tail):
    """Run ``argv`` as the label's sample user in its own root-owned transient unit.  Returns the launcher's JSON reply
    (returncode, stdout, stderr, timed_out, oom_killed, error); ``cwd`` is copied into the unit and the results copied back.  Raises LauncherUnavailable (fail closed)."""
    import json
    import socket
    reason = launcher_unavailable_reason()
    if reason:
        raise LauncherUnavailable(reason)
    request = json.dumps({"argv": list(argv), "src": os.path.abspath(cwd), "env": dict(env), "timeout": float(timeout),
                          "tail": int(tail)}).encode() + b"\n"
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
            conn.settimeout(timeout + 60)
            conn.connect(os.environ[LAUNCHER_ENV])
            conn.sendall(request)
            buf = b""
            while not buf.endswith(b"\n"):
                chunk = conn.recv(1 << 16)
                if not chunk:
                    break
                buf += chunk
        reply = json.loads(buf)
    except (OSError, ValueError) as exc:
        raise LauncherUnavailable(f"launcher request failed: {exc}") from exc
    if reply.get("error"):
        raise LauncherUnavailable(f"launcher refused: {reply['error']}")
    return reply
