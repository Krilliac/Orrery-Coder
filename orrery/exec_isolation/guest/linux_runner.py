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
# On the distro's disk, not /dev/shm: /dev/shm is RAM of the shared WSL2 VM and has no size cap of its own. The per-job tree quota below still applies.
JOB_PARENT = "/var/tmp/orrery-jobs"
BWRAP = "/usr/bin/bwrap"
SANDBOX = "/sandbox"
RO_BINDS = ("/usr", "/etc/alternatives", "/etc/ld.so.cache", "/etc/passwd", "/etc/group", "/etc/nsswitch.conf",
            "/etc/localtime", "/etc/java-17-openjdk", "/etc/java-21-openjdk", "/etc/ssl", "/etc/php", "/etc/lua")
LANG_BINARIES = {
    "cpp": (("g++", "--version"),), "c": (("gcc", "--version"),), "rs": (("rustc", "--version"),),
    "js": (("node", "--version"),), "sh": (("bash", "--version"),), "py": (("python3", "--version"),),
    "lua": (("lua5.4", "-v"), ("lua", "-v")), "php": (("php", "--version"),), "rb": (("ruby", "--version"),),
    "java": (("javac", "-version"),), "go": (("go", "version"),),
}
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


UNREADABLE_TREE = 1 << 60  # what _tree_bytes reports when it cannot look into the tree: over any quota


MAX_CONSECUTIVE_MISSES = 3  # polls in a row in which a DIRECTORY vanished under the same parent even after a re-walk


def _scan(path: str) -> tuple[int, list[str], list[str]]:
    """One walk: (bytes, parents of directories that vanished mid-walk, other problems). A FILE that vanished between the listing and the
    look (a compiler's or the interpreter's temp file, which TMPDIR makes common) counts for nothing and is not a miss: the files a
    job could hide that way are caught by the disk-free backstop (``_space_drained``). A directory that cannot be listed (ENOENT) is a
    miss, recorded by its parent."""
    total = 0
    vanished: list[str] = []
    unreadable: list[str] = []

    def walk_error(error: OSError) -> None:
        if error.errno == errno.ENOENT:
            vanished.append(os.path.dirname(error.filename) if error.filename else path)
        else:
            unreadable.append(str(error))

    for base, _dirs, files in os.walk(path, onerror=walk_error):
        for name in files:
            try:
                total += os.lstat(os.path.join(base, name)).st_size
            except FileNotFoundError:
                continue
            except OSError:
                unreadable.append(name)
    return total, vanished, unreadable


def _tree_bytes(path: str, misses: dict[str, int] | None = None) -> int:
    """Bytes under ``path``. A directory (or file) that cannot be read counts as over quota: a job that makes a directory it cannot
    list (mode 0300) must not hide what is in it from the watcher. A file that vanished mid-walk counts for nothing. A DIRECTORY that
    vanished mid-walk (renamed away by a job, or removed) is walked for again once, at once: a rename within the tree is then counted
    under its new name. If the second walk loses a directory again, that is a miss, keyed by the parent directory (the stable part;
    a job rotating the names cannot dodge it), and ``misses`` carries the count between the watcher's polls: the same parent losing a
    directory in ``MAX_CONSECUTIVE_MISSES`` polls in a row is over quota."""
    total, vanished, unreadable = _scan(path)
    if vanished:
        total, vanished, unreadable = _scan(path)  # the re-walk: a directory renamed within the tree shows up under its new name now
    if misses is not None:
        keys = {os.path.relpath(parent, path) for parent in vanished}
        for key in list(misses):
            if key not in keys:
                del misses[key]  # it did not vanish this time: the run of misses is over
        for key in keys:
            misses[key] = misses.get(key, 0) + 1
            if misses[key] >= MAX_CONSECUTIVE_MISSES:
                unreadable.append(key)
    return UNREADABLE_TREE if unreadable else total


def _space_drained(free_at_start: int | None, free_now: int | None, limit: int) -> bool:
    """More than twice the tree quota gone from the disk: space held by files unlinked while still open (the walk cannot see them)."""
    return free_at_start is not None and free_now is not None and free_at_start - free_now > 2 * limit


def _quota_exceeded(job_root: str, limit: int, free_at_start: int | None, free_now: int | None,
                    misses: dict[str, int] | None = None) -> bool:
    """The watcher's verdict: the tree walk is over ``limit`` (or cannot be read), or the disk lost more than twice the limit."""
    # space held by files a job unlinked while keeping them open is not in the walk, but it is gone from the disk
    return _space_drained(free_at_start, free_now, limit) or _tree_bytes(job_root, misses) > limit


def _free_bytes(path: str) -> int | None:
    try:
        stat = os.statvfs(path)
    except (OSError, AttributeError):
        return None
    return stat.f_bavail * stat.f_frsize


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

        def apply() -> None:
            os.setsid()
            resource.setrlimit(resource.RLIMIT_CPU, (int(timeout) + 2, int(timeout) + 2))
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
        for masked in MASKED_DIRS:
            if os.path.isdir(masked):
                cmd += ["--tmpfs", masked]
        if seccomp_fd is not None:
            cmd += ["--seccomp", str(seccomp_fd)]
        # /tmp and /dev/shm are RAM: size-limited so a job cannot fill the distro's memory through them.
        cmd += ["--proc", "/proc", "--dev", "/dev", "--size", tmpfs_bytes, "--tmpfs", "/tmp", "--size", tmpfs_bytes,
                "--tmpfs", "/dev/shm", "--bind", self.job_root, SANDBOX, "--chdir", cwd]
        for key, value in env.items():
            cmd += ["--setenv", key, value]
        return cmd + ["--"] + argv

    def run(self, argv, cwd, env, timeout, max_out, max_err, tail) -> jobcore.StepOutcome:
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
            limit = self.rlimits["max_tree_mb"] << 20
            free_at_start = _free_bytes(self.job_root)
            misses: dict[str, int] = {}
            while not stop.wait(0.2):
                if _quota_exceeded(self.job_root, limit, free_at_start, _free_bytes(self.job_root), misses):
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
        return jobcore.StepOutcome(code, timed_out,
                                   sinks[0].get("total", 0) > max_out or sinks[1].get("total", 0) > max_err or over_quota.is_set(),
                                   sinks[0].get("data", b""), sinks[1].get("data", b""), time.monotonic() - started)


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


def handle(spec: dict, in_bundle: bytes, stdout, *, executor_factory=None, job_parent: str = JOB_PARENT) -> None:
    nonce = str(spec.get("nonce", "")).encode("ascii", "replace")
    job = str(spec.get("job", ""))
    if len(nonce) != 32:
        return
    ensure_job_parent(job_parent)
    job_root = os.path.join(job_parent, "orrery-" + os.urandom(8).hex())
    os.mkdir(job_root, 0o700)
    try:
        factory = executor_factory or BwrapExecutor
        executor = factory(job_root, spec.get("rlimits", {}) if isinstance(spec.get("rlimits"), dict) else {})
        result, out_bundle = jobcore.run_job(
            spec, in_bundle or None, job_root, executor, sep="/", pathsep=":", tokens={}, passthrough_env={},
            mirror=lambda d, h, i: mirror_without(d, h, i, job_root))
        result["dirty"] = bool(executor.dirty)
        result["dirty_reasons"] = sorted(set(executor.dirty))[:8]
    except Exception as exc:
        result, out_bundle = jobcore.error_result(job, type(exc).__name__), None
    finally:
        leftover = _remove_job_root(job_root)
    if leftover:  # unreadable or undeletable files a job left behind: the distro is not clean, so verify it again
        result["dirty"] = True
        result["dirty_reasons"] = sorted(set(result.get("dirty_reasons", [])) | {"leftover-job-files"})[:8]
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
        lines = (done.stdout.strip() or done.stderr.strip()).splitlines()
        return lines[0].strip()[:200] if lines else "unknown"
    return None


def capabilities() -> dict:
    languages = {lang: v for lang, cmds in LANG_BINARIES.items() if (v := _version(cmds))}
    node = languages.get("js", "")
    parts = node.lstrip("v").split(".")
    try:
        if (int(parts[0]), int(parts[1])) >= (22, 6):
            languages["ts"] = "node " + node
    except (ValueError, IndexError):
        pass
    shells = {}
    if (v := _version((("bash", "--version"),))):
        shells["bash"] = v
    return {"languages": languages, "shells": shells}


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


def _hardened_probe(code: str) -> bool:
    """Run ``python3 -c code`` under the very command line jobs use (seccomp filter, --disable-userns, sized tmpfs);
    True only when it exits 0. A bwrap that does not understand --seccomp/--disable-userns/--size fails here, which makes
    the batch refuse to start."""
    job_root = os.path.join(JOB_PARENT, "orrery-probe-" + os.urandom(6).hex())
    try:
        ensure_job_parent(JOB_PARENT)
        os.mkdir(job_root, 0o700)
        executor = BwrapExecutor(job_root, {})
        try:
            fd = seccomp_pipe()
        except (OSError, ValueError):
            return False
        try:
            cmd = executor.command(["/usr/bin/python3", "-B", "-c", code], {}, SANDBOX, fd)
            done = subprocess.run(cmd, capture_output=True, timeout=30, env={}, stdin=subprocess.DEVNULL, pass_fds=(fd,))
        finally:
            os.close(fd)
        return done.returncode == 0
    except (OSError, subprocess.SubprocessError):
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
