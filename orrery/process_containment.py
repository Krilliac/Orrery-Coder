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
import uuid
from typing import NamedTuple, Optional

IS_WINDOWS = os.name == "nt"
JOB_MEMORY_BYTES = 2 << 30
# POSIX only: RLIMIT_AS ceiling for managed runtimes (.NET CoreCLR, PowerShell).  Their GC reserves a large virtual
# range up front, which a 2 GiB address-space cap refuses (``GC heap initialization failed with error 0x8007000E``).
# RLIMIT_AS is therefore raised to this value, and RLIMIT_DATA is set to JOB_MEMORY_BYTES next to it.  What is bounded:
# PRIVATE memory (brk and private writable mappings: heap, stacks) is bounded at 2 GiB per process by RLIMIT_DATA, which
# the kernel enforces and children inherit.  SHARED mappings (MAP_SHARED anonymous, memfd, shmem) are NOT counted by
# RLIMIT_DATA: they are bounded only by RLIMIT_AS, i.e. 12 GiB per process.  Both limits are per process, not an
# aggregate across the process tree, so with several workers the total can be a multiple of these values.  There is no
# filesystem or network isolation.  Windows keeps the 2 GiB job limit and ignores this value.
# Measured on Linux with dotnet 8.0.428 / pwsh 7.6.10 (managed-runtime-linux workflow): the smallest RLIMIT_AS that works is
# 4.0 GiB (pwsh), 7.5 GiB (dotnet run) and 8.3 GiB (dotnet build); 12 GiB leaves about 1.45x headroom over the largest.
MANAGED_RUNTIME_MEMORY_BYTES = 12 << 30
_ALLOWED_MEMORY_BYTES = (JOB_MEMORY_BYTES, MANAGED_RUNTIME_MEMORY_BYTES)
JOB_ACTIVE_PROCESSES = 32
JOB_CPU_SECONDS = 120


class SandboxError(OSError):
    pass


# --- cgroup v2 bound for managed runtimes (POSIX) ---------------------------------------------------------------------
# Owner decision 2026-12-12: RLIMIT_DATA does not count shared / shmem mappings, so every managed-runtime launch also runs
# in its own cgroup with memory.max = JOB_MEMORY_BYTES (private + shared + page cache charged to it), memory.swap.max = 0
# and pids.max = _CGROUP_PIDS (tasks, threads included): a bound on the whole process tree.  RLIMIT_DATA / RLIMIT_AS stay as defence in
# depth.  The cgroup is created under a subtree this process owns (a systemd unit with Delegate=yes, or a delegated slice);
# The sample runs as the same uid and could rewrite its own limit files, so the bootstrap applies a Landlock ruleset that
# denies all writes beneath /sys (see _posix_exec_limits.py); no Landlock -> no cgroup grant.  No systemd-run --user path: the QB VM sandbox has no user manager (empty /run, no D-Bus).  If that is unavailable the
# launch FAILS CLOSED: the raised RLIMIT_AS is not granted, so dotnet / pwsh cannot start (an infra_error, suite invalid).
_CGROUP_MEMORY_BYTES = JOB_MEMORY_BYTES
# pids.max counts tasks (threads included), not processes: dotnet build runs dozens of threads, so this is a fork-bomb bound
_CGROUP_PIDS = 512
_CGROUP_FS = "/sys/fs/cgroup"


class CgroupSupport(NamedTuple):
    available: bool
    reason: str
    base: Optional[str] = None
    run_as: Optional[tuple] = None  # (uid, gid) of the separate sample identity


_CGROUP_LOCK = threading.Lock()
_CGROUP_SUPPORT: Optional[CgroupSupport] = None
_CGROUP_WARNED = False


def _write(path: str, text: str) -> None:
    with open(path, "w") as fh:
        fh.write(text)


def _sample_identity(status_file: str = "/proc/self/status") -> tuple:
    """``((uid, gid) or None, reason)``: the separate sample identity from ORRERY_SAMPLE_UID / ORRERY_SAMPLE_GID, usable only
    if this process holds CAP_SETUID and CAP_SETGID (the unit grants them; they are dropped again in the bootstrap)."""
    try:
        uid, gid = int(os.environ["ORRERY_SAMPLE_UID"]), int(os.environ["ORRERY_SAMPLE_GID"])
    except (KeyError, ValueError):
        return None, "no separate sample uid (ORRERY_SAMPLE_UID / ORRERY_SAMPLE_GID)"
    if uid in (0, getattr(os, "getuid", lambda: -1)()) or gid == 0:
        return None, "the sample uid must be unprivileged and differ from the evaluator's"
    try:
        eff = next(int(ln.split()[1], 16) for ln in open(status_file) if ln.startswith("CapEff:"))
    except (OSError, StopIteration, ValueError):
        return None, "cannot read this process's capabilities"
    if not (eff >> 7) & 1 or not (eff >> 6) & 1:
        return None, "this process lacks CAP_SETUID/CAP_SETGID (AmbientCapabilities of the unit)"
    return (uid, gid), ""


def _detect_cgroup(fs: str = _CGROUP_FS, self_cgroup: str = "/proc/self/cgroup",
                   status_file: str = "/proc/self/status") -> CgroupSupport:
    """cgroup v2 with a delegated, writable subtree for this process, memory controller usable.  Moves this process
    (all threads) into a leaf ``orrery-evaluator`` child so the parent may enable controllers for per-launch children."""
    try:
        if not os.path.isfile(os.path.join(fs, "cgroup.controllers")):
            return CgroupSupport(False, "cgroup v2 is not mounted")
        rel = next((ln.split(":", 2)[2].strip() for ln in open(self_cgroup).read().splitlines() if ln.startswith("0::")), None)
        if rel is None:
            return CgroupSupport(False, "no cgroup v2 entry in /proc/self/cgroup")
        base = os.path.normpath(fs + rel)
        for name in ("cgroup.procs", "cgroup.subtree_control"):
            if not os.access(os.path.join(base, name), os.W_OK):
                return CgroupSupport(False, f"{base} is not delegated to this user ({name} not writable)")
        have = open(os.path.join(base, "cgroup.controllers")).read().split()
        if "memory" not in have:
            return CgroupSupport(False, f"memory controller not delegated at {base} (have: {' '.join(have) or 'none'})")
        ident, why = _sample_identity(status_file)
        if ident is None:  # same-uid samples could rewrite their own limits (or clone3 into another cgroup): no grant
            return CgroupSupport(False, "cgroup bound not trustworthy: " + why)
        from orrery import _posix_exec_limits as _px
        if _px.landlock_abi() < 1:  # without it the sample (same uid) could rewrite its own limits: no cgroup grant
            return CgroupSupport(False, "Landlock is unavailable, so the job cgroup's limit files could not be protected from the sample")
        leaf = os.path.join(base, "orrery-evaluator")
        os.makedirs(leaf, exist_ok=True)
        # no-internal-process rule: a cgroup with controllers enabled for its children may hold no processes itself, so this
        # process and every other member of the delegated cgroup (e.g. the shell that started us) move into the leaf first
        members = [ln for ln in open(os.path.join(base, "cgroup.procs")).read().split() if ln.isdigit()]
        for pid in dict.fromkeys(members + [str(os.getpid())]):
            try:
                _write(os.path.join(leaf, "cgroup.procs"), pid)
            except OSError:
                if pid == str(os.getpid()):
                    raise
        enable = "+memory" + (" +pids" if "pids" in have else "")
        _write(os.path.join(base, "cgroup.subtree_control"), enable)
        return CgroupSupport(True, "cgroup v2 delegated" + ("" if "pids" in have else " (no pids controller)"), base, ident)
    except OSError as exc:
        return CgroupSupport(False, f"cgroup setup failed: {exc}")


def cgroup_support() -> CgroupSupport:
    """Detected once per process and cached."""
    global _CGROUP_SUPPORT
    with _CGROUP_LOCK:
        if _CGROUP_SUPPORT is None:
            _CGROUP_SUPPORT = _detect_cgroup()
        return _CGROUP_SUPPORT


def share_with_sample(path, *, write: bool) -> None:
    """Give the separate sample uid (same group as the evaluator) access to ``path``: group read (and write) on the tree, and
    group traverse on every parent directory the evaluator owns.  No-op without a cgroup grant; best effort per entry."""
    support = cgroup_support()
    if not support.available or support.run_as is None or not hasattr(os, "getuid"):
        return
    path = os.path.abspath(path)
    add_dir, add_file = (0o070, 0o060) if write else (0o050, 0o040)

    def bump(p, bits):
        try:
            os.chmod(p, (os.stat(p).st_mode & 0o7777) | bits)
        except OSError:
            pass
    for root, dirs, files in os.walk(path):
        bump(root, add_dir)
        for f in files:
            if not os.path.islink(os.path.join(root, f)):
                bump(os.path.join(root, f), add_file | (0o010 if os.stat(os.path.join(root, f)).st_mode & 0o100 else 0))
    parent = os.path.dirname(path)
    while parent and parent != os.path.dirname(parent):
        try:
            if os.stat(parent).st_uid != os.getuid():
                break
        except OSError:
            break
        bump(parent, 0o010)
        parent = os.path.dirname(parent)


def _remove_cgroup(path: str) -> None:  # separate so tests can substitute a plain directory
    os.rmdir(path)


class _JobCgroup:
    """One cgroup per launch: limits are written before the child is attached."""

    def __init__(self, base: str, memory_bytes: int, pids: int):
        self.path = os.path.join(base, "orrery-job-" + uuid.uuid4().hex[:12])
        os.mkdir(self.path)
        try:
            _write(os.path.join(self.path, "memory.max"), str(memory_bytes))
            # swap.max / pids.max files are absent when swap accounting / the pids controller is off (open() then fails ENOENT
            # on a real cgroup); memory.max, the bound that matters here, is mandatory.
            for name, value in (("memory.swap.max", "0"), ("pids.max", str(pids))):
                try:
                    _write(os.path.join(self.path, name), value)
                except FileNotFoundError:
                    pass
            try:
                _write(os.path.join(self.path, "memory.oom.group"), "1")  # one OOM kill takes the whole tree
            except OSError:
                pass
        except OSError:
            self.remove()
            raise

    @property
    def procs(self) -> str:
        return os.path.join(self.path, "cgroup.procs")

    def oom_kills(self) -> int:
        try:
            for line in open(os.path.join(self.path, "memory.events")).read().splitlines():
                if line.startswith("oom_kill "):
                    return int(line.split()[1])
        except (OSError, ValueError):
            pass
        return 0

    def kill_all(self) -> None:
        try:
            _write(os.path.join(self.path, "cgroup.kill"), "1")
        except OSError:
            pass

    def remove(self) -> None:
        for _ in range(40):
            try:
                _remove_cgroup(self.path)
                return
            except FileNotFoundError:
                return
            except OSError:
                self.kill_all()
                time.sleep(0.05)


class _ProcessGroup:
    """Own a Windows job or signal the original POSIX process group.

    Windows assignment happens while the child is suspended. Failure prevents resume.
    POSIX descendants can leave the original group and escape its cleanup.
    """

    cgroup: Optional["_JobCgroup"] = None  # class defaults: tests build instances without __init__
    oom_killed = False

    def __init__(self, proc: subprocess.Popen):
        self.proc = proc
        self.job = None
        self.job_error = ""
        self.cgroup: Optional["_JobCgroup"] = None
        self.oom_killed = False
        if IS_WINDOWS:
            self.job, self.job_error = _assign_job(proc)

    @property
    def contained(self) -> bool:
        """Whether a Windows job is assigned or the original POSIX group is available."""
        return (not IS_WINDOWS) or self.job is not None

    def kill(self) -> None:
        if self.cgroup is not None:  # the sample runs as another uid: signals from here would be EPERM, cgroup.kill is not
            self.cgroup.kill_all()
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
        cg, self.cgroup = self.cgroup, None
        if cg is not None:
            cg.kill_all()
            self.oom_killed = cg.oom_kills() > 0
            cg.remove()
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


def _spawn(argv: list[str], kwargs: dict, memory_bytes: int = JOB_MEMORY_BYTES) -> tuple[subprocess.Popen, "_ProcessGroup"]:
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
        cgroup = None
        if memory_bytes != JOB_MEMORY_BYTES:
            # Raised address space is only granted together with the cgroup memory bound; otherwise fail closed.
            support = cgroup_support()
            try:
                if not support.available:
                    raise OSError(support.reason)
                cgroup = _JobCgroup(support.base, _CGROUP_MEMORY_BYTES, _CGROUP_PIDS)
                if kwargs.get("cwd"):
                    share_with_sample(kwargs["cwd"], write=True)  # the sample runs as another uid in this directory
            except OSError as exc:
                global _CGROUP_WARNED
                if not _CGROUP_WARNED:
                    _CGROUP_WARNED = True
                    print(f"orrery: no cgroup memory bound ({exc}); managed runtimes keep the 2 GiB RLIMIT_AS and will "
                          "not start", file=sys.stderr)
                memory_bytes = JOB_MEMORY_BYTES
        limited_argv = [sys.executable, "-I", "-S", "-B", bootstrap, str(memory_bytes),
                        str(JOB_ACTIVE_PROCESSES), str(JOB_CPU_SECONDS),
                        *(["--cgroup-procs", cgroup.procs, "--run-as", "%d:%d" % support.run_as] if cgroup is not None else []),
                        *(["--data-bytes", str(JOB_MEMORY_BYTES)] if memory_bytes != JOB_MEMORY_BYTES else []), *argv]
        try:
            proc = subprocess.Popen(limited_argv, **kwargs)
        except BaseException:
            if cgroup is not None:
                cgroup.remove()
            raise
        group = _ProcessGroup(proc)
        group.cgroup = cgroup
        return proc, group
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
    Caller-supplied limits must be one of the fixed ceilings (``MANAGED_RUNTIME_MEMORY_BYTES`` is POSIX-only).
    """
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be positive and finite")
    if memory_bytes not in _ALLOWED_MEMORY_BYTES or active_processes != JOB_ACTIVE_PROCESSES:
        raise ValueError("custom process limits are not supported")
    return _spawn(argv, kwargs, memory_bytes)
