"""Job runner inside the dedicated ``orrery-exec`` WSL distro (Linux only). Sent by the host on every call; nothing is installed in the distro.

    python3 -B -c <loader> --selfcheck | --capabilities | --run     (sources are sent by the host on stdin, see BOOTSTRAP)

``--run`` reads ONE request from stdin (``ORRIN001`` | u32 json length | u64 bundle length | json | bundle), runs the
spec's steps each under bubblewrap (no network, fresh PID/IPC/UTS/user namespaces, read-only system binds, a private
job directory bound at /sandbox, rlimits, wall-clock kill of the whole session) and writes ONE reply to stdout:
``nonce`` | u32 json length | u64 bundle length | json | bundle | sha256(json + bundle). The nonce comes from the
host's spec and is never given to the job. Nothing else may be written to stdout. Stdlib only.
"""
from __future__ import annotations

import configparser
import glob
import hashlib
import json
import errno
import os
import shutil
import signal
import stat
import struct
import subprocess
import sys
import threading
import time

try:
    from . import bundle, jobcore, seccomp
except ImportError:  # run as a script inside the distro
    import bundle  # type: ignore[no-redef]
    import jobcore  # type: ignore[no-redef]
    import seccomp  # type: ignore[no-redef]

REQUEST_MAGIC = b"ORRIN001"
MAX_JSON = 1 << 20
MAX_BUNDLE = 48 << 20
# Holds the job MOUNT POINTS (on the distro's disk). Each job's tree is a size- and inode-capped tmpfs mounted over its directory in a
# private namespace (PrivateTmpfs): RAM of the shared WSL2 VM, but never more than max_tree_mb of it; never the uncapped /dev/shm.
JOB_PARENT = "/var/tmp/orrery-jobs"
BWRAP = "/usr/bin/bwrap"
SANDBOX = "/sandbox"
RO_BINDS = ("/usr", "/etc/alternatives", "/etc/ld.so.cache", "/etc/passwd", "/etc/group", "/etc/nsswitch.conf",
            "/etc/localtime", "/etc/java-17-openjdk", "/etc/java-21-openjdk", "/etc/ssl", "/etc/php", "/etc/lua")
# The probe runs EXACTLY the absolute paths ``langspec.linux_multilang`` puts in its argv (/usr/bin/<tool>), never a PATH lookup or a
# versioned name: a language is advertised only when the very executable the job will exec exists and exits 0 (audit #37/#27).
LANG_BINARIES = {
    "cpp": (("/usr/bin/g++", "--version"),), "c": (("/usr/bin/gcc", "--version"),), "rs": (("/usr/bin/rustc", "--version"),),
    "js": (("/usr/bin/node", "--version"),), "sh": (("/usr/bin/bash", "--version"),), "py": (("/usr/bin/python3", "--version"),),
    "lua": (("/usr/bin/lua", "-v"),), "php": (("/usr/bin/php", "--version"),), "rb": (("/usr/bin/ruby", "--version"),),
    "java": (("/usr/bin/javac", "-version"),), "go": (("/usr/bin/go", "version"),),
}
# Further executables a language's job runs besides the one probed above; every one must also work for the language to be advertised.
LANG_ALSO = {"java": (("/usr/bin/java", "-version"),)}
MASKED_DIRS = ("/usr/lib/wsl",)
RUNNER_FILES = ("seccomp.py", "bundle.py", "jobcore.py", "linux_runner.py")  # bootstrap order; the host sends exactly these
# The only code that exists in the distro for this backend is this loader: it reads RUNNER_FILES from stdin (u32 length +
# source each, the host's own copy), registers them as modules and runs linux_runner.main. Nothing is installed in the
# distro, so there is no installed runner a tampered distro could swap, and the host's sha256 is of what it sent.
BOOTSTRAP = (
    "import sys,types\n"
    "s=sys.stdin.buffer\n"
    "def r(n):\n"
    " b=b''\n"
    " while(len(b)<n):\n"
    "  c=s.read(n-len(b))\n"
    "  if not c: sys.exit(97)\n"
    "  b+=c\n"
    " return b\n"
    "for n in ('seccomp','bundle','jobcore','linux_runner'):\n"
    " m=types.ModuleType(n); m.__file__=n+'.py'; sys.modules[n]=m\n"
    " exec(compile(r(int.from_bytes(r(4),'little')),n+'.py','exec'),m.__dict__)\n"
    "sys.exit(sys.modules['linux_runner'].main(['linux_runner']+sys.argv[1:]))\n")
TMPFS_MB = 64
DEFAULT_RLIMITS = {"as_mb": 8192, "nproc": 512, "fsize_mb": 64, "nofile": 512, "max_tree_mb": 256, "tmpfs_mb": TMPFS_MB}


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


def seccomp_pipe() -> int:
    """A read fd holding the seccomp filter for ``bwrap --seccomp`` (the filter is a few hundred bytes: it fits the pipe)."""
    program = seccomp.build_filter()
    read_fd, write_fd = os.pipe()
    try:
        os.write(write_fd, program)
    except BaseException:
        os.close(read_fd)
        raise
    finally:
        os.close(write_fd)
    return read_fd


TMPFS_INODES = 65536  # inode cap of the job filesystem: a flood of empty files (no bytes, so no size) stops here; kernel memory for 64k inodes is bounded
PROBE_TREE_BYTES = 8 << 20  # job filesystem of the self-check probes (they write next to nothing)
CLONE_NEWNS = 0x00020000
CLONE_NEWUSER = 0x10000000
MS_NOSUID = 2
MS_NODEV = 4
MS_REC = 0x4000
MS_PRIVATE = 1 << 18
MNT_DETACH = 2


class QuotaUnavailable(OSError):
    """The size-capped job filesystem could not be set up: the job is refused, never run on an unbounded directory."""


def _libc():
    """libc with the prototypes of the three calls used here (``mount`` takes an ``unsigned long`` flags argument: an untyped ctypes call
    would pass a C int, which the x86-64 ABI does not widen)."""
    import ctypes
    libc = ctypes.CDLL(None, use_errno=True)
    libc.unshare.argtypes, libc.unshare.restype = [ctypes.c_int], ctypes.c_int
    libc.mount.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_ulong, ctypes.c_char_p]
    libc.mount.restype = ctypes.c_int
    libc.umount2.argtypes, libc.umount2.restype = [ctypes.c_char_p, ctypes.c_int], ctypes.c_int
    return libc


def _errno_text() -> str:
    import ctypes
    return os.strerror(ctypes.get_errno())


def _write_proc(path: str, text: str) -> None:
    """One write(2) call: the kernel accepts a uid_map/gid_map only as a single write."""
    data = text.encode("ascii")
    fd = os.open(path, os.O_WRONLY)
    try:
        if os.write(fd, data) != len(data):
            raise OSError(errno.EIO, "short write", path)
    finally:
        os.close(fd)


class PrivateTmpfs:
    """The job's writable tree: a tmpfs capped at ``size_bytes`` and ``inodes`` that only this runner process (and the bwrap job under it)
    can see. The KERNEL enforces the quota: a write past the size, or a file past the inode cap, fails with ENOSPC inside the job, whatever
    the job does with names, parents, renames, hard links or files it unlinked while keeping them open (their pages stay charged to the
    filesystem until the last descriptor closes). Nothing is walked to enforce it.

    Privilege: the runner is the unprivileged ``orrery`` user (no sudo), so it cannot ``mount`` in the distro's namespace. ``mount`` makes a
    private user + mount namespace for this process (``unshare(CLONE_NEWUSER | CLONE_NEWNS)``, its uid and gid mapped to themselves: no new
    identity, and its capabilities exist only inside that namespace; they are dropped at the ``execve`` of bwrap because the mapped uid is not
    0) and mounts the tmpfs over the job directory there. The same kernel facility (an unprivileged user namespace mounting a sized tmpfs) is
    what bwrap's own ``--size --tmpfs`` already needs. The mount exists only in this namespace, so it vanishes with the runner on every exit
    path (normal, timeout, kill), and its pages are RAM of the WSL2 VM bounded by ``size_bytes``.

    Thread affinity: the kernel refuses ``unshare(CLONE_NEWUSER)`` in a multi-threaded process, so ``mount`` runs on the main thread before any
    worker thread exists (it checks). The process stays in the new namespaces for the rest of its life: one ``mount`` per process.
    Ownership: created, mounted and cleaned up by ``handle`` (cleanup in ``finally``); not shared across threads."""

    def __init__(self, path: str, size_bytes: int, inodes: int = TMPFS_INODES) -> None:
        self.path = path
        self.size_bytes = int(size_bytes)
        self.inodes = int(inodes)
        self.mounted = False
        if self.size_bytes <= 0 or self.inodes <= 0:
            raise QuotaUnavailable("the job filesystem needs a positive size and inode cap")  # tmpfs reads size=0 as "no limit"

    def mount(self) -> None:
        if threading.active_count() != 1:
            raise QuotaUnavailable("the job filesystem must be mounted before any thread starts")
        libc = _libc()
        uid, gid = os.geteuid(), os.getegid()
        if libc.unshare(CLONE_NEWUSER | CLONE_NEWNS) != 0:
            raise QuotaUnavailable("cannot create a private mount namespace: " + _errno_text())
        try:
            _write_proc("/proc/self/setgroups", "deny")  # required before an unprivileged gid_map
            _write_proc("/proc/self/uid_map", f"{uid} {uid} 1\n")
            _write_proc("/proc/self/gid_map", f"{gid} {gid} 1\n")
        except OSError as exc:
            raise QuotaUnavailable("cannot map the private namespace: " + str(exc.strerror or exc.errno)) from None
        if libc.mount(None, b"/", None, MS_REC | MS_PRIVATE, None) != 0:
            raise QuotaUnavailable("cannot make the mounts private: " + _errno_text())
        options = f"size={self.size_bytes},nr_inodes={self.inodes},mode=0700,uid={uid},gid={gid}".encode("ascii")
        if libc.mount(b"orrery-job", os.fsencode(self.path), b"tmpfs", MS_NOSUID | MS_NODEV, options) != 0:
            raise QuotaUnavailable("cannot mount the job filesystem: " + _errno_text())
        self.mounted = True

    def cleanup(self) -> bool:
        """Unmount. True = it is still mounted (the caller marks the result dirty). The namespace dies with the process anyway."""
        if not self.mounted:
            return False
        if _libc().umount2(os.fsencode(self.path), MNT_DETACH) == 0:
            self.mounted = False
        return self.mounted


def _job_fs(job_root: str):
    try:
        return os.statvfs(job_root)
    except (OSError, AttributeError):  # AttributeError: not a POSIX host (the fake-layer tests)
        return None


def _quota_hit(job_root: str) -> bool:
    """The kernel's own accounting of the job filesystem: no free block or no free inode left, i.e. the job is getting ENOSPC. Names and
    renames cannot change these counters, so this is the verdict; there is no tree walk and no miss rule."""
    info = _job_fs(job_root)
    return info is not None and (info.f_bavail == 0 or info.f_favail == 0)


def _quota_note(job_root: str) -> bytes:
    """The over-quota line appended to the step's stderr, with the filesystem's own figures (not a walk, which a job could race)."""
    info = _job_fs(job_root)
    if info is None:
        return b"\n[orrery] job filesystem full: over quota\n"
    used = (info.f_blocks - info.f_bfree) * info.f_frsize
    files = info.f_files - info.f_ffree
    return (f"\n[orrery] job filesystem full ({used} of {info.f_blocks * info.f_frsize} bytes, {files} of {info.f_files} files): "
            "over quota\n").encode("ascii")


def _kill_session(sid: int) -> None:
    for _ in range(3):
        found = False
        for stat_path in glob.glob("/proc/[0-9]*/stat"):
            try:
                with open(stat_path, "rb") as handle:
                    fields = handle.read().rsplit(b")", 1)[1].split()
                if int(fields[3]) == sid:
                    os.kill(int(stat_path.split("/")[2]), signal.SIGKILL)
                    found = True
            except (OSError, IndexError, ValueError):
                continue
        if not found:
            return
        time.sleep(0.05)


class BwrapExecutor:
    def __init__(self, job_root: str, rlimits: dict) -> None:
        self.job_root = job_root
        self.rlimits = {**DEFAULT_RLIMITS, **rlimits}
        self.dirty: list[str] = []

    def _limits(self, timeout: float):
        import resource  # Linux only; imported here so the module also loads on a Windows test host
        r = self.rlimits
        # RLIMIT_CPU sums the CPU seconds of every thread, so a multithreaded JVM, node or rustc can burn ``timeout`` x cores CPU seconds
        # inside ``timeout`` wall seconds. The wall-clock kill in ``run`` is the deadline; this is only a loose backstop for a runaway
        # that somehow escapes it, so it scales with the core count (audit #61) instead of equalling the wall budget.
        cpu_s = int(timeout * max(os.cpu_count() or 1, 1)) + 10

        def apply() -> None:
            os.setsid()
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
            resource.setrlimit(resource.RLIMIT_AS, (r["as_mb"] << 20, r["as_mb"] << 20))
            resource.setrlimit(resource.RLIMIT_NPROC, (r["nproc"], r["nproc"]))
            resource.setrlimit(resource.RLIMIT_FSIZE, (r["fsize_mb"] << 20, r["fsize_mb"] << 20))
            resource.setrlimit(resource.RLIMIT_NOFILE, (r["nofile"], r["nofile"]))
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        return apply

    def command(self, argv: list[str], env: dict[str, str], cwd: str, seccomp_fd: int | None = None) -> list[str]:
        tmpfs_bytes = str(int(self.rlimits["tmpfs_mb"]) << 20)
        cmd = [BWRAP, "--unshare-all", "--disable-userns", "--die-with-parent", "--new-session", "--cap-drop", "ALL",
               "--clearenv",
               "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
               "--symlink", "usr/sbin", "/sbin"]
        for path in RO_BINDS:
            cmd += ["--ro-bind-try", path, path]
        # WSL itself mounts the Windows driver store under /usr/lib/wsl even with automount disabled: hide it from jobs.
        masks = [masked for masked in MASKED_DIRS if os.path.isdir(masked)]
        for masked in masks:
            cmd += ["--tmpfs", masked]
        if seccomp_fd is not None:
            cmd += ["--seccomp", str(seccomp_fd)]
        # /tmp and /dev/shm are RAM: size-limited so a job cannot fill the distro's memory through them.
        cmd += ["--proc", "/proc", "--dev", "/dev", "--size", tmpfs_bytes, "--tmpfs", "/tmp", "--size", tmpfs_bytes,
                "--tmpfs", "/dev/shm", "--bind", self.job_root, SANDBOX]
        # bwrap's own root, its /dev and the masks are tmpfs mounts WITHOUT a size cap that the job's uid owns (bubblewrap 0.9.0 source):
        # read-only, after every other mount, so a job can write only to the capped job filesystem (/sandbox) and the sized /tmp and
        # /dev/shm. --remount-ro is not recursive: the mounts below these paths keep their own flags. The self-check probes this.
        for path in ("/", "/dev", *masks):
            cmd += ["--remount-ro", path]
        cmd += ["--chdir", cwd]
        for key, value in env.items():
            cmd += ["--setenv", key, value]
        return cmd + ["--"] + argv

    def run(self, argv, cwd, env, timeout, max_out, max_err, tail) -> jobcore.StepOutcome:
        """One step under bwrap. Over quota = the job filesystem was full (no free block or no free inode) at a 50 ms poll or when the step
        ended; the session is killed at once then. A job that hits ENOSPC and frees the space again between two polls is not reported: the
        kernel refused the write, so it never held more than the cap. Thread affinity: called on the main thread; starts two pipe readers
        and the watcher, which only reads ``statvfs`` and kills the session."""
        started = time.monotonic()
        sandbox_cwd = SANDBOX + cwd[len(self.job_root):].replace(os.sep, "/")
        try:
            read_fd = seccomp_pipe()
        except (OSError, ValueError) as exc:
            return jobcore.StepOutcome(None, launch_error=type(exc).__name__ + ": seccomp filter unavailable",
                                       seconds=time.monotonic() - started)
        try:
            proc = subprocess.Popen(self.command(argv, env, sandbox_cwd, read_fd), stdin=subprocess.DEVNULL,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, env={}, pass_fds=(read_fd,),
                                    preexec_fn=self._limits(timeout))
        except (OSError, ValueError) as exc:
            return jobcore.StepOutcome(None, launch_error=type(exc).__name__ + ": process launch refused",
                                       seconds=time.monotonic() - started)
        finally:
            os.close(read_fd)
        sinks = ({}, {})
        readers = [threading.Thread(target=_drain, args=(proc.stdout, max_out, tail, sinks[0]), daemon=True),
                   threading.Thread(target=_drain, args=(proc.stderr, max_err, tail, sinks[1]), daemon=True)]
        for reader in readers:
            reader.start()
        over_quota = threading.Event()
        stop = threading.Event()

        def watch() -> None:
            while not stop.wait(0.05):
                if _quota_hit(self.job_root):
                    over_quota.set()
                    _kill_session(proc.pid)
                    return
        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        timed_out = False
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
        stop.set()
        if _quota_hit(self.job_root):  # a job that filled the filesystem and exited before the next poll
            over_quota.set()
        _kill_session(proc.pid)  # bwrap's session: the whole namespace goes
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.dirty.append("process-survived-kill")
        for reader in readers:
            reader.join(timeout=5)
            if reader.is_alive():
                self.dirty.append("output-pipe-held-open")
        jobcore.close_idle_streams((proc.stdout, proc.stderr), readers)
        code = None if timed_out else proc.returncode
        err = sinks[1].get("data", b"")
        if over_quota.is_set():
            note = _quota_note(self.job_root)
            err = (err + note)[-max_err:] if tail else (err if len(err) >= max_err else (err + note)[:max_err])
        return jobcore.StepOutcome(code, timed_out,
                                   sinks[0].get("total", 0) > max_out or sinks[1].get("total", 0) > max_err or over_quota.is_set(),
                                   sinks[0].get("data", b""), err, time.monotonic() - started)


def mirror_without(directory: str, hidden: set[str], index: int, job_root: str) -> str:
    """A directory of symlinks to ``directory`` entries minus hidden names, inside the job tree (``/sandbox/...``)."""
    sandbox_dir = directory
    try:
        entries = os.listdir(directory)
    except OSError:
        return directory
    if not any(name.lower() in hidden for name in entries):
        return directory
    target = os.path.join(job_root, "mirrors", f"path{index}")
    os.makedirs(target, exist_ok=True)
    for name in entries:
        if name.lower() not in hidden:
            os.symlink(os.path.join(sandbox_dir, name), os.path.join(target, name))
    return SANDBOX + "/mirrors/" + f"path{index}"


def read_request(stream) -> tuple[dict, bytes]:
    head = stream.read(len(REQUEST_MAGIC) + 12)
    if len(head) != len(REQUEST_MAGIC) + 12 or head[:8] != REQUEST_MAGIC:
        raise jobcore.SpecError("bad request")
    json_len, bundle_len = struct.unpack("<IQ", head[8:])
    if json_len > MAX_JSON or bundle_len > MAX_BUNDLE:
        raise jobcore.SpecError("request too large")
    body = stream.read(json_len)
    data = stream.read(bundle_len) if bundle_len else b""
    if len(body) != json_len or len(data) != bundle_len:
        raise jobcore.SpecError("truncated request")
    spec = json.loads(body)
    if not isinstance(spec, dict):
        raise jobcore.SpecError("bad spec")
    return spec, data


def write_reply(out, nonce: bytes, result: dict, out_bundle: bytes | None) -> None:
    body = json.dumps(result).encode("utf-8")
    data = out_bundle or b""
    out.write(nonce + struct.pack("<IQ", len(body), len(data)) + body + data + hashlib.sha256(body + data).digest())
    out.flush()


STALE_JOB_S = 1800.0  # a job root older than this belongs to a runner that died: nothing legitimate runs that long


def _is_posix() -> bool:
    return os.name == "posix"  # the guest is Linux; the permission bits mean nothing on a Windows host running the fakes


def ensure_job_parent(job_parent: str, *, now: float | None = None) -> None:
    """Create the job parent (mode 0700) or verify the one that exists: a real directory (no link), ours, and not writable by group or
    other (``makedirs(exist_ok=True)`` accepts whatever is already there, including a directory another user prepared). Job roots a
    crashed runner left behind (older than ``STALE_JOB_S``) are removed, so they cannot fill the disk over many runs."""
    os.makedirs(job_parent, mode=0o700, exist_ok=True)
    info = os.lstat(job_parent)
    if not stat.S_ISDIR(info.st_mode):
        raise OSError("the job parent is not a directory")
    if _is_posix():
        if info.st_uid != os.geteuid():
            raise OSError("the job parent is not owned by the runner")
        if info.st_mode & 0o022:
            raise OSError("the job parent is writable by group or other")
    cutoff = (time.time() if now is None else now) - STALE_JOB_S
    for name in os.listdir(job_parent):
        path = os.path.join(job_parent, name)
        try:
            entry = os.lstat(path)
            if name.startswith("orrery-") and stat.S_ISDIR(entry.st_mode) and entry.st_mtime < cutoff:
                _remove_job_root(path)
        except OSError:
            continue


def handle(spec: dict, in_bundle: bytes, stdout, *, executor_factory=None, job_parent: str = JOB_PARENT, quota_factory=None) -> None:
    nonce = str(spec.get("nonce", "")).encode("ascii", "replace")
    job = str(spec.get("job", ""))
    if len(nonce) != 32:
        return
    ensure_job_parent(job_parent)
    job_root = os.path.join(job_parent, "orrery-" + os.urandom(8).hex())
    os.mkdir(job_root, 0o700)
    quota = None
    still_mounted = False
    try:
        rlimits = spec.get("rlimits", {}) if isinstance(spec.get("rlimits"), dict) else {}
        limit = int({**DEFAULT_RLIMITS, **rlimits}["max_tree_mb"]) << 20
        quota = (quota_factory or PrivateTmpfs)(job_root, limit)
        # From here on the kernel enforces the tree quota (size and inodes). Mounted BEFORE the inputs are written and before any thread
        # starts; a mount that fails raises, so the job is refused (error result), never run on the unbounded disk directory.
        quota.mount()
        factory = executor_factory or BwrapExecutor
        executor = factory(job_root, rlimits)
        result, out_bundle = jobcore.run_job(
            spec, in_bundle or None, job_root, executor, sep="/", pathsep=":", tokens={}, passthrough_env={},
            mirror=lambda d, h, i: mirror_without(d, h, i, job_root))
        result["dirty"] = bool(executor.dirty)
        result["dirty_reasons"] = sorted(set(executor.dirty))[:8]
    except Exception as exc:
        result, out_bundle = jobcore.error_result(job, type(exc).__name__), None
    finally:
        if quota is not None:
            try:
                still_mounted = quota.cleanup()
            except Exception:
                still_mounted = True
        leftover = _remove_job_root(job_root) if not still_mounted else True
    if leftover:  # unreadable or undeletable files a job left behind: the distro is not clean, so verify it again
        reason = "job-filesystem-still-mounted" if still_mounted else "leftover-job-files"
        result["dirty"] = True
        result["dirty_reasons"] = sorted(set(result.get("dirty_reasons", [])) | {reason})[:8]
    write_reply(stdout, nonce, result, out_bundle)


def _remove_job_root(job_root: str) -> bool:
    """Delete the job directory, first restoring owner permissions on everything a job made unreadable. True = something
    is still there afterwards (the caller marks the result dirty)."""
    try:
        os.chmod(job_root, 0o700)  # BEFORE the walk: a 0000 job root cannot even be listed
    except OSError:
        pass
    for base, dirs, files in os.walk(job_root):
        for name in dirs + files:
            try:
                if not os.path.islink(os.path.join(base, name)):
                    os.chmod(os.path.join(base, name), 0o700)
            except OSError:
                pass
    try:
        os.chmod(job_root, 0o700)
    except OSError:
        pass
    shutil.rmtree(job_root, ignore_errors=True)
    return os.path.lexists(job_root)


def _version(commands) -> str | None:
    for argv in commands:
        exe = shutil.which(argv[0], path="/usr/local/bin:/usr/bin")
        if exe is None:
            continue
        try:
            done = subprocess.run([exe, *argv[1:]], capture_output=True, text=True, timeout=20, env={}, stdin=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError):
            continue
        if done.returncode != 0:  # present but broken (e.g. javac behind a dead alternatives link): not provisioned
            continue
        lines = (done.stdout.strip() or done.stderr.strip()).splitlines()
        return lines[0].strip()[:200] if lines else "unknown"
    return None


def capabilities() -> dict:
    languages = {lang: v for lang, cmds in LANG_BINARIES.items()
                 if (v := _version(cmds)) and all(_version((also,)) for also in LANG_ALSO.get(lang, ()))}
    node = languages.get("js", "")
    parts = node.lstrip("v").split(".")
    try:
        if (int(parts[0]), int(parts[1])) >= (22, 6):
            languages["ts"] = "node " + node
    except (ValueError, IndexError):
        pass
    shells = {}
    if (v := _version((("/usr/bin/bash", "--version"),))):
        shells["bash"] = v
    return {"languages": languages, "shells": shells}


# Run AS A JOB (under bwrap, in a 1 MiB / 64-inode job filesystem): a 4 MiB write and a flood of empty files must both end in ENOSPC.
QUOTA_PROBE = (
    "import errno,os,sys\n"
    "def full(fn):\n"
    " try:\n  fn()\n"
    " except OSError as exc:\n  return exc.errno in (errno.ENOSPC,errno.EDQUOT)\n"
    " return False\n"
    "def big():\n"
    " with open('/sandbox/big','wb') as out:\n"
    "  for _ in range(64):\n   out.write(b'x'*65536)\n"
    "def many():\n"
    " for i in range(1000):\n  open('/sandbox/f%d'%i,'wb').close()\n"
    "a=full(big)\n"
    "os.unlink('/sandbox/big')\n"
    "sys.exit(0 if a and full(many) else 1)\n")
QUOTA_PROBE_BYTES = 1 << 20
QUOTA_PROBE_INODES = 64
# Run AS A JOB: bwrap's root, /dev and the masks refuse a new file; /sandbox, /tmp and /dev/shm take one.
READ_ONLY_PROBE = (
    "import os,sys\n"
    "bad=[]\n"
    "for p in ('/orrery-probe','/dev/orrery-probe','/usr/lib/wsl/orrery-probe'):\n"
    " if p.startswith('/usr/lib/wsl') and not os.path.isdir('/usr/lib/wsl'):\n  continue\n"
    " try:\n  open(p,'wb').close()\n  bad.append(p)\n"
    " except OSError:\n  pass\n"
    "for p in ('/sandbox/ok','/tmp/ok','/dev/shm/ok'):\n"
    " try:\n  open(p,'wb').close()\n"
    " except OSError:\n  bad.append(p)\n"
    "sys.exit(1 if bad else 0)\n")


def _in_job_namespace(job_root: str, size_bytes: int, inodes: int, work) -> bool:
    """Run ``work()`` (returns True for a pass) in a forked child that first mounts the job filesystem over ``job_root`` exactly as ``handle``
    does, so the probes see the namespace and the bwrap nesting real jobs get. The child always leaves through ``os._exit``. The caller is
    single-threaded (the self-check), so the fork is safe."""
    pid = os.fork()
    if pid == 0:
        code = 1
        try:
            PrivateTmpfs(job_root, size_bytes, inodes).mount()
            code = 0 if work() else 1
        except BaseException:
            code = 1
        finally:
            os._exit(code)
    _, status = os.waitpid(pid, 0)
    return os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0


def selfcheck() -> dict:
    checks: dict[str, bool] = {}
    binfmt = glob.glob("/proc/sys/fs/binfmt_misc/*")
    checks["no_wsl_interop_binfmt"] = not any("WSL" in os.path.basename(p) for p in binfmt)
    checks["no_mnt_c"] = not os.path.exists("/mnt/c") and not glob.glob("/mnt/[a-z]")
    drive_mounts = False
    try:
        with open("/proc/mounts", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                source, mountpoint, fstype = (line.split() + ["", "", ""])[:3]
                if (fstype == "drvfs" or (len(source) >= 2 and source[1] == ":")) and not mountpoint.startswith(("/usr/lib/wsl", "/mnt/wslg")):
                    drive_mounts = True
    except OSError:
        drive_mounts = True
    checks["no_windows_drive_mounts"] = not drive_mounts
    try:
        subprocess.run(["/mnt/c/Windows/System32/cmd.exe", "/c", "exit"], capture_output=True, timeout=10,
                       stdin=subprocess.DEVNULL, env={})
        checks["cmd_exe_not_runnable"] = False
    except OSError:
        checks["cmd_exe_not_runnable"] = True
    except subprocess.SubprocessError:
        checks["cmd_exe_not_runnable"] = False
    checks["cmd_exe_not_on_path"] = shutil.which("cmd.exe", path=os.environ.get("PATH", "")) is None
    conf = configparser.ConfigParser()
    try:
        conf.read("/etc/wsl.conf")
        checks["wsl_conf_locked_down"] = (
            conf.get("interop", "enabled", fallback="true").lower() == "false"
            and conf.get("interop", "appendWindowsPath", fallback="true").lower() == "false"
            and conf.get("automount", "enabled", fallback="true").lower() == "false"
            and conf.get("automount", "mountFsTab", fallback="true").lower() == "false")
    except configparser.Error:
        checks["wsl_conf_locked_down"] = False
    checks["not_root"] = os.geteuid() != 0
    try:
        groups = {g for g in subprocess.run(["/usr/bin/id", "-Gn"], capture_output=True, text=True, env={}).stdout.split()}
    except OSError:
        groups = {"unknown"}
    checks["no_sudo_group"] = not (groups & {"sudo", "admin", "wheel", "root", "docker"})
    try:
        probe = subprocess.run([BWRAP, "--unshare-all", "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
                                "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64", "--proc", "/proc",
                                "--dev", "/dev", "--", "/usr/bin/true"], capture_output=True, timeout=20, env={},
                               stdin=subprocess.DEVNULL)
        checks["bwrap_works"] = probe.returncode == 0
    except (OSError, subprocess.SubprocessError):
        checks["bwrap_works"] = False
    # the kernel-enforced tree quota, from inside a job: refused (ENOSPC) at its size and at its inode cap
    checks["job_quota"] = _hardened_probe(QUOTA_PROBE, size_bytes=QUOTA_PROBE_BYTES, inodes=QUOTA_PROBE_INODES)
    checks["read_only_root"] = _hardened_probe(READ_ONLY_PROBE)
    probes = {
        "seccomp_blocks_vsock": "import socket,sys\ntry:\n socket.socket(40,socket.SOCK_STREAM)\nexcept OSError:\n sys.exit(0)\nsys.exit(1)\n",
        "io_uring_denied": ("import ctypes,sys\nlibc=ctypes.CDLL(None,use_errno=True)\n"
                            "r=libc.syscall(425,1,ctypes.create_string_buffer(120))\n"
                            "sys.exit(0 if r==-1 and ctypes.get_errno()==38 else 1)\n"),
        "no_nested_userns": "import ctypes,sys\nsys.exit(1 if ctypes.CDLL(None,use_errno=True).unshare(0x10000000)==0 else 0)\n",
    }
    for name, code in probes.items():
        checks[name] = _hardened_probe(code)
    try:  # defence in depth outside the job filter: the kernel itself refuses io_uring (kernel.io_uring_disabled=2)
        with open("/proc/sys/kernel/io_uring_disabled", encoding="ascii") as handle:
            checks["io_uring_sysctl"] = handle.read().strip() == "2"
    except OSError:
        checks["io_uring_sysctl"] = False
    checks["bwrap_hardening_flags"] = _hardened_probe("pass\n")
    return {"checks": checks, "ok": all(checks.values())}


def _hardened_probe(code: str, *, size_bytes: int = PROBE_TREE_BYTES, inodes: int = TMPFS_INODES) -> bool:
    """Run ``python3 -c code`` exactly as a job runs: in the runner's private namespace over a size-capped job filesystem, under the very
    command line jobs use (seccomp filter, --disable-userns, sized tmpfs, read-only root). True only when it exits 0. A kernel that refuses
    the job filesystem, or a bwrap that does not understand --seccomp/--disable-userns/--size/--remount-ro, fails here, which makes the
    batch refuse to start."""
    job_root = os.path.join(JOB_PARENT, "orrery-probe-" + os.urandom(6).hex())

    def work() -> bool:
        fd = seccomp_pipe()
        try:
            cmd = BwrapExecutor(job_root, {}).command(["/usr/bin/python3", "-B", "-c", code], {}, SANDBOX, fd)
            done = subprocess.run(cmd, capture_output=True, timeout=30, env={}, stdin=subprocess.DEVNULL, pass_fds=(fd,))
        finally:
            os.close(fd)
        return done.returncode == 0
    try:
        ensure_job_parent(JOB_PARENT)
        os.mkdir(job_root, 0o700)
        return _in_job_namespace(job_root, size_bytes, inodes, work)
    except (OSError, ValueError, subprocess.SubprocessError):
        return False
    finally:
        shutil.rmtree(job_root, ignore_errors=True)


def main(argv: list[str]) -> int:
    mode = argv[1] if len(argv) > 1 else "--run"
    if mode == "--selfcheck":
        sys.stdout.write(json.dumps(selfcheck()) + "\n")
        return 0
    if mode == "--capabilities":
        sys.stdout.write(json.dumps(capabilities()) + "\n")
        return 0
    if mode == "--run":
        try:
            spec, data = read_request(sys.stdin.buffer)
        except (jobcore.SpecError, ValueError, OSError):
            return 2
        handle(spec, data, sys.stdout.buffer)
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
