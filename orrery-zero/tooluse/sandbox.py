"""Run a generated shell script in a throw-away working directory and return what it did.

THIS IS NOT A SECURITY SANDBOX. It exists so that machine-generated tasks (the families in ``tasks.py``) and the
scripts of a small model being evaluated run in a clean, disposable directory with bounded time and output. What it
does and does not do:

* fresh temp root per ``Sandbox``: ``work/`` is the current directory, ``home/`` is HOME/USERPROFILE, ``tmp/`` is
  TMP/TEMP/TMPDIR; everything is deleted on ``close()``;
* hard wall-clock timeout (the whole process tree is killed) and a cap on retained stdout/stderr bytes (the rest is
  drained and discarded so a runaway producer cannot fill the disk or stall the pipe);
* the child environment is built from a small allowlist, not inherited; ``PATH`` is exactly the directories the
  caller asks for, and ``hide=[...]`` removes named tools from those directories so "tool X is not installed" is a
  real ``command not found`` / ``is not recognized`` rather than a faked message;
* no network is provided or blocked: a script that opens a socket can still reach the network; the file system is
  not jailed either (an absolute path or ``..`` escapes ``work/``). ``write_file`` / ``read_file`` helpers refuse such
  paths, shell scripts are not stopped from using them. Run it only on generated tasks, never on untrusted input.

Shells: ``bash`` (Git Bash ``usr/bin/bash.exe`` on Windows, never the WSL launcher; ``bash`` elsewhere), ``pwsh``
(PowerShell 7) and ``cmd`` (Windows only). Stdout/stderr are decoded as UTF-8 and ``\\r\\n`` is normalised to ``\\n``
so ground truth does not depend on the shell. Error messages that would name the temporary script file show the shell
name instead (``bash: line 3: jq: command not found``).
"""
from __future__ import annotations

import functools
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Iterable, Mapping, Sequence

IS_WINDOWS = os.name == "nt"
SHELLS = ("bash", "pwsh", "cmd")
DEFAULT_TIMEOUT_S = 10.0
MAX_TIMEOUT_S = 120.0
DEFAULT_MAX_OUTPUT = 64 * 1024
EXE_SUFFIX = ".exe" if IS_WINDOWS else ""

# Variables copied from the host on Windows (system locations the shells and compilers need). Nothing else is.
_WINDOWS_PASSTHROUGH = (
    "SystemRoot", "windir", "SystemDrive", "COMSPEC", "PATHEXT", "PROCESSOR_ARCHITECTURE", "NUMBER_OF_PROCESSORS",
    "OS", "ProgramFiles", "ProgramFiles(x86)", "ProgramW6432", "CommonProgramFiles", "ProgramData", "ALLUSERSPROFILE",
)


class SandboxError(RuntimeError):
    """The sandbox could not be set up or a requested shell/tool is not available."""


# --------------------------------------------------------------------------------------------------------------
# Locating shells and tools
# --------------------------------------------------------------------------------------------------------------

def _program_dirs() -> list[Path]:
    out = []
    for key in ("ProgramFiles", "ProgramW6432", "ProgramFiles(x86)"):
        value = os.environ.get(key)
        if value and Path(value) not in out:
            out.append(Path(value))
    return out


@functools.lru_cache(maxsize=None)
def git_root() -> Path | None:
    """Root of a Git for Windows install (the directory with ``usr/bin/bash.exe``), or None."""
    if not IS_WINDOWS:
        return None
    found = shutil.which("git")
    candidates = [p for p in Path(found).parents] if found else []
    candidates += [base / "Git" for base in _program_dirs()]
    for root in candidates:
        if (root / "usr" / "bin" / "bash.exe").is_file():
            return root
    return None


@functools.lru_cache(maxsize=None)
def find_shell(shell: str) -> str | None:
    """Absolute path of the interpreter for ``shell`` or None when it is not installed."""
    if shell == "bash":
        if IS_WINDOWS:
            root = git_root()
            if root is not None:
                return str(root / "usr" / "bin" / "bash.exe")
            # Not the WSL launcher in System32 (it would run a different machine's userland) and not an app alias.
            for directory in os.environ.get("PATH", "").split(os.pathsep):
                low = directory.lower().replace("/", "\\")
                if low.endswith("\\windows\\system32") or "windowsapps" in low:
                    continue
                hit = shutil.which("bash", path=directory)
                if hit:
                    return hit
            return None
        return shutil.which("bash")
    if shell == "pwsh":
        if IS_WINDOWS:
            for base in _program_dirs():
                versions = sorted((base / "PowerShell").glob("*/pwsh.exe"), reverse=True) if (base / "PowerShell").is_dir() else []
                if versions:
                    return str(versions[0])
        return shutil.which("pwsh")
    if shell == "cmd":
        if not IS_WINDOWS:
            return None
        return os.environ.get("COMSPEC") or str(Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "cmd.exe")
    raise SandboxError(f"unknown shell {shell!r}; expected one of {SHELLS}")


def available_shells() -> list[str]:
    return [shell for shell in SHELLS if find_shell(shell)]


@functools.lru_cache(maxsize=None)
def tool_dir(need: str) -> str | None:
    """Directory to put on PATH for a task requirement: ``git``, ``cxx`` (a C++ compiler) or ``csharp`` (csc)."""
    if need == "git":
        root = git_root()
        if root is not None and (root / "cmd" / "git.exe").is_file():
            return str(root / "cmd")
        hit = shutil.which("git")
        return str(Path(hit).parent) if hit else None
    if need == "cxx":
        name = cxx_compiler()
        return str(Path(shutil.which(name)).parent) if name else None
    if need == "csharp":
        name = csharp_compiler()
        return str(Path(name).parent) if name else None
    raise SandboxError(f"unknown tool requirement {need!r}")


@functools.lru_cache(maxsize=None)
def cxx_compiler() -> str | None:
    """Name of a usable C++ compiler driver (``g++``, ``clang++`` or ``c++``), or None."""
    for name in ("g++", "clang++", "c++"):
        if shutil.which(name):
            return name
    return None


@functools.lru_cache(maxsize=None)
def csharp_compiler() -> str | None:
    """Path to ``csc.exe`` (the .NET Framework compiler that ships with Windows) or None. Windows only."""
    if not IS_WINDOWS:
        return None
    root = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "Microsoft.NET"
    for arch in ("Framework64", "Framework"):
        for version in sorted(root.glob(f"{arch}/v4*"), reverse=True):
            candidate = version / "csc.exe"
            if candidate.is_file():
                return str(candidate)
    return None


def default_path_dirs(shell: str, needs: Iterable[str] = ()) -> list[str]:
    """PATH directories for a shell plus the requirements named in ``needs``. Missing requirements are an error."""
    dirs: list[str] = []
    exe = find_shell(shell)
    if exe is None:
        raise SandboxError(f"shell {shell!r} is not available on this machine")
    if not IS_WINDOWS:
        dirs += [d for d in ("/usr/local/bin", "/usr/bin", "/bin") if os.path.isdir(d)]
    elif shell == "bash":
        dirs.append(str(Path(exe).parent))
    elif shell == "cmd":
        dirs.append(str(Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"))
    # pwsh on Windows needs nothing on PATH: its cmdlets are built in. (Scanning System32 makes Get-Command slow.)
    for need in needs:
        found = tool_dir(need)
        if found is None:
            raise SandboxError(f"requirement {need!r} is not available on this machine")
        if found not in dirs:
            dirs.append(found)
    return dirs


def _same_volume_link(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _mirror_without(directory: str, hidden: frozenset[str], dest: Path, index: int) -> str:
    """A directory with the same executables as ``directory`` minus ``hidden`` names (hard links, else copies).

    Only built when the directory really contains one of the hidden tools, so hiding something that is not
    installed costs nothing. Refuses huge directories (a system directory) instead of mirroring thousands of files.
    """
    src = Path(directory)
    try:
        entries = list(src.iterdir())
    except OSError:
        return directory
    pathext = {e.lower() for e in os.environ.get("PATHEXT", ".EXE;.CMD;.BAT").split(";")} if IS_WINDOWS else set()

    def is_hidden(entry: Path) -> bool:
        name = entry.name.lower()
        stem = name.rsplit(".", 1)[0] if IS_WINDOWS and ("." + name.rsplit(".", 1)[-1]) in pathext else name
        return name in hidden or stem in hidden

    if not any(is_hidden(e) for e in entries):
        return directory
    if len(entries) > 3000:
        raise SandboxError(f"cannot hide {sorted(hidden)} from the large directory {directory}")
    mirror = dest / f"path{index}"
    mirror.mkdir(parents=True, exist_ok=True)
    for entry in entries:
        if entry.is_file() and not is_hidden(entry):
            _same_volume_link(entry, mirror / entry.name)
    return str(mirror)


# --------------------------------------------------------------------------------------------------------------
# Running
# --------------------------------------------------------------------------------------------------------------

class _ProcessGroup:
    """Kills a child process and everything it started. A Windows job object (msys ``fork`` does not keep a plain
    parent/child chain that ``taskkill /T`` can follow) or a POSIX process group."""

    def __init__(self, proc: subprocess.Popen):
        self.proc = proc
        self.job = None
        if IS_WINDOWS:
            self.job = _assign_job(proc)

    def kill(self) -> None:
        try:
            if IS_WINDOWS:
                if self.job is not None:
                    _kernel32().TerminateJobObject(self.job, 1)
                else:
                    subprocess.run(["taskkill", "/F", "/T", "/PID", str(self.proc.pid)], capture_output=True, timeout=15)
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
        if self.job is not None:
            _kernel32().CloseHandle(self.job)
            self.job = None


@functools.lru_cache(maxsize=None)
def _kernel32():
    import ctypes
    from ctypes import wintypes

    lib = ctypes.WinDLL("kernel32", use_last_error=True)
    lib.CreateJobObjectW.restype = wintypes.HANDLE
    lib.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    lib.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    lib.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    lib.TerminateJobObject.argtypes = [wintypes.HANDLE, ctypes.c_uint]
    lib.CloseHandle.argtypes = [wintypes.HANDLE]
    return lib


def _assign_job(proc: subprocess.Popen):
    """A kill-on-close job object holding ``proc`` (None when Windows refuses, e.g. a restrictive parent job)."""
    import ctypes
    from ctypes import wintypes

    class Basic(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", Basic), ("IoInfo", ctypes.c_uint64 * 6), ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]

    try:
        lib = _kernel32()
        job = lib.CreateJobObjectW(None, None)
        if not job:
            return None
        info = Extended()
        info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        ok = lib.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
        if not ok or not lib.AssignProcessToJobObject(job, int(proc._handle)):  # noqa: SLF001 - Popen exposes no public handle
            lib.CloseHandle(job)
            return None
        return job
    except (OSError, AttributeError, ValueError):
        return None


def _decode(chunks: list[bytes]) -> str:
    return b"".join(chunks).decode("utf-8", errors="replace").replace("\r\n", "\n")
    return b"".join(chunks).decode("utf-8", errors="replace").replace("\r\n", "\n")


def _scrub(text: str, names: Iterable[str], shell: str) -> str:
    for name in names:
        text = text.replace(name, shell)
    return text


def _host_user() -> str:
    try:
        import getpass
        return os.environ.get("USERNAME") or os.environ.get("USER") or getpass.getuser()
    except Exception:  # pragma: no cover - no account name available
        return ""


def anonymize(text: str, keep: Iterable[str] = ()) -> str:
    """Replace the host account name inside ``Users/<name>`` and ``/home/<name>`` paths (compiler and temp locations
    show up in real stderr) by ``user`` so generated data carries no account name. Paths in ``keep`` (the sandbox
    root, which must stay usable) are left alone."""
    name = _host_user()
    if len(name) < 2 or name.lower() == "user":
        return text
    protected = []
    for index, root in enumerate(keep):
        for form in {root, root.replace("\\", "/"), root.replace("/", "\\")}:
            if form and form in text:
                token = f"@@ROOT{index}@@"
                protected.append((token, form))
                text = text.replace(form, token)
    text = re.sub(r"(?i)(Users[\\/]|/home/)" + re.escape(name) + r"(?!\w)", lambda m: m.group(1) + "user", text)
    for token, form in protected:
        text = text.replace(token, form)
    return text


class Sandbox:
    """One disposable working directory. Not thread-safe; one ``run`` at a time.

    ``files``: relative path -> text or bytes written under ``work/``. ``setup``: steps run after the files are written,
    in order: ``{"argv": [...], "env": {...}}`` runs a program (no shell) in ``work/`` with this sandbox's environment, and
    ``{"write": {"path", "content"}}`` writes a file; together they build things like a git repo.
    ``env``: extra variables for every run. ``needs``: PATH requirements (``git``, ``cxx``, ``csharp``). ``path_dirs``:
    override the PATH directories entirely. ``hide``: tool names that must not be found on PATH.
    """

    def __init__(self, *, files: Mapping[str, str | bytes] | None = None, setup: Sequence[Mapping] = (),
                 env: Mapping[str, str] | None = None, needs: Iterable[str] = (), path_dirs: Sequence[str] | None = None,
                 hide: Iterable[str] = (), max_output: int = DEFAULT_MAX_OUTPUT, root: str | Path | None = None):
        self.root = Path(tempfile.mkdtemp(prefix="orrery_tu_", dir=str(root) if root else None)).resolve()
        self.workdir = self.root / "work"
        self.home = self.root / "home"
        self.tmp = self.root / "tmp"
        self._scripts = self.root / "scripts"
        self._mirrors = self.root / "mirrors"
        for directory in (self.workdir, self.home, self.tmp, self._scripts):
            directory.mkdir()
        self.env_extra = dict(env or {})
        self.needs = tuple(needs)
        self._path_override = list(path_dirs) if path_dirs is not None else None
        self.hide = frozenset(h.lower() for h in hide)
        self.max_output = int(max_output)
        self._counter = 0
        self._closed = False
        try:
            for relative, content in (files or {}).items():
                self.write_file(relative, content)
            for step in setup:
                self._setup_step(step)
        except BaseException:
            self.close()
            raise

    # -- life cycle ---------------------------------------------------------------------------------------------
    def close(self) -> None:
        if not self._closed:
            self._closed = True
            shutil.rmtree(self.root, ignore_errors=True)

    def __enter__(self) -> "Sandbox":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- file helpers (jailed to work/) --------------------------------------------------------------------------
    def resolve(self, relative: str) -> Path:
        if not isinstance(relative, str) or not relative or "\x00" in relative:
            raise SandboxError("path must be a non-empty string")
        candidate = Path(relative)
        if candidate.is_absolute() or candidate.drive:
            raise SandboxError(f"absolute path not allowed: {relative!r}")
        target = (self.workdir / candidate).resolve()
        if target != self.workdir and self.workdir not in target.parents:
            raise SandboxError(f"path escapes the working directory: {relative!r}")
        return target

    def write_file(self, relative: str, content: str | bytes) -> int:
        target = self.resolve(relative)
        if target == self.workdir:
            raise SandboxError("cannot write the working directory itself")
        target.parent.mkdir(parents=True, exist_ok=True)
        data = content if isinstance(content, bytes) else content.encode("utf-8")
        target.write_bytes(data)
        return len(data)

    def read_file(self, relative: str, limit: int = 1 << 20) -> tuple[str, bool]:
        target = self.resolve(relative)
        with target.open("rb") as handle:
            data = handle.read(limit + 1)
        return data[:limit].decode("utf-8", errors="replace"), len(data) > limit

    def exists(self, relative: str) -> bool:
        try:
            return self.resolve(relative).exists()
        except SandboxError:
            return False

    def listing(self) -> list[str]:
        """Sorted relative POSIX paths of every file under ``work/`` (``.git`` excluded)."""
        out = []
        for path in self.workdir.rglob("*"):
            if path.is_file() and ".git" not in path.relative_to(self.workdir).parts:
                out.append(path.relative_to(self.workdir).as_posix())
        return sorted(out)

    # -- environment ---------------------------------------------------------------------------------------------
    def _path_dirs(self, shell: str) -> list[str]:
        base = self._path_override if self._path_override is not None else default_path_dirs(shell, self.needs)
        if not self.hide:
            return list(base)
        return [_mirror_without(d, self.hide, self._mirrors, i) for i, d in enumerate(base)]

    def build_env(self, shell: str, extra: Mapping[str, str] | None = None) -> dict[str, str]:
        env = {
            "PATH": os.pathsep.join(self._path_dirs(shell)),
            "HOME": str(self.home), "USERPROFILE": str(self.home),
            "TMPDIR": str(self.tmp), "TMP": str(self.tmp), "TEMP": str(self.tmp),
            "LANG": "C", "LC_ALL": "C", "TZ": "UTC", "TERM": "dumb", "NO_COLOR": "1",
            "ORRERY_SANDBOX": "1", "POWERSHELL_TELEMETRY_OPTOUT": "1", "POWERSHELL_UPDATECHECK": "Off",
            "DOTNET_CLI_TELEMETRY_OPTOUT": "1", "DOTNET_NOLOGO": "1",
            "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": str(self.home / ".gitconfig"), "GIT_TERMINAL_PROMPT": "0",
        }
        if IS_WINDOWS:
            for key in _WINDOWS_PASSTHROUGH:
                if key in os.environ:
                    env[key] = os.environ[key]
            # The Store-installed pwsh is an app-execution alias that is looked up through LOCALAPPDATA.
            if shell == "pwsh" and "LOCALAPPDATA" in os.environ:
                env["LOCALAPPDATA"] = os.environ["LOCALAPPDATA"]
            env["APPDATA"] = str(self.home)
        env.update(self.env_extra)
        if extra:
            env.update(extra)
        return env

    def _setup_step(self, step: Mapping) -> None:
        if "write" in step:
            self.write_file(step["write"]["path"], step["write"]["content"])
            return
        argv = list(step["argv"])
        env = self.build_env("bash" if find_shell("bash") else "pwsh", step.get("env"))
        exe = shutil.which(argv[0], path=env["PATH"]) or argv[0]
        done = subprocess.run([exe, *argv[1:]], cwd=str(self.workdir), env=env, capture_output=True, stdin=subprocess.DEVNULL,
                              timeout=60)
        if done.returncode != 0:
            raise SandboxError(f"setup step {argv} failed ({done.returncode}): {done.stderr.decode('utf-8', 'replace')[:400]}")

    # -- running -------------------------------------------------------------------------------------------------
    def run(self, shell: str, script: str, timeout_s: float = DEFAULT_TIMEOUT_S, env: Mapping[str, str] | None = None) -> dict:
        """Run ``script`` in ``shell``. Returns ``{"exit","stdout","stderr","truncated","timed_out"}``.

        ``exit`` is the process exit code (-1 when the process was killed on timeout). Never raises for a failing
        script; raises ``SandboxError`` for an unavailable shell or an invalid argument.
        """
        if self._closed:
            raise SandboxError("sandbox is closed")
        if shell not in SHELLS:
            raise SandboxError(f"unknown shell {shell!r}; expected one of {SHELLS}")
        if not isinstance(script, str):
            raise SandboxError("script must be a string")
        exe = find_shell(shell)
        if exe is None:
            raise SandboxError(f"shell {shell!r} is not available on this machine")
        try:
            timeout = float(timeout_s)
        except (TypeError, ValueError) as exc:
            raise SandboxError("timeout_s must be a number") from exc
        timeout = min(max(timeout, 0.1), MAX_TIMEOUT_S)
        self._counter += 1
        base = self._scripts / f"script{self._counter}"
        scrub: list[str] = []
        if shell == "bash":
            path = base.with_suffix(".sh")
            path.write_bytes(script.encode("utf-8"))
            argv = [exe, "--noprofile", "--norc", path.as_posix()]
            scrub = [path.as_posix(), str(path), "/" + path.as_posix().replace(":", "", 1)]
        elif shell == "pwsh":
            if len(script) > 30000:
                raise SandboxError("script too long for a pwsh command line (max 30000 characters)")
            # The script is the -Command argument, exactly how an agent would call ``pwsh -Command``; the exit code is
            # pwsh's own (1 when the last statement failed, the native exit code of a trailing native command).
            argv = [exe, "-NoProfile", "-NonInteractive", "-NoLogo", "-Command", script]
        else:
            path = base.with_suffix(".cmd")
            path.write_bytes(("@echo off\r\n" + script.replace("\r\n", "\n").replace("\n", "\r\n") + "\r\n").encode("utf-8"))
            argv = [exe, "/d", "/q", "/c", str(path)]
            scrub = [str(path)]
        run_env = self.build_env(shell, env)
        keep = [str(self.root), self.root.as_posix(), "/" + self.root.as_posix().replace(":", "", 1)]
        kwargs: dict = dict(cwd=str(self.workdir), env=run_env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE)
        if IS_WINDOWS:
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            kwargs["start_new_session"] = True
        out_chunks: list[bytes] = []
        err_chunks: list[bytes] = []
        out_state = {"truncated": False}
        err_state = {"truncated": False}
        proc = subprocess.Popen(argv, **kwargs)
        group = _ProcessGroup(proc)
        threads = [
            threading.Thread(target=_drain_capped, args=(proc.stdout, self.max_output, out_chunks, out_state), daemon=True),
            threading.Thread(target=_drain_capped, args=(proc.stderr, self.max_output, err_chunks, err_state), daemon=True),
        ]
        for thread in threads:
            thread.start()
        timed_out = False
        try:
            code = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            group.kill()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
            code = -1
        group.close()  # background processes the script left behind die with it
        deadline = time.monotonic() + 3.0
        for thread in threads:
            thread.join(max(0.0, deadline - time.monotonic()))
        if not any(thread.is_alive() for thread in threads):
            for stream in (proc.stdout, proc.stderr):
                try:
                    stream.close()
                except OSError:
                    pass
        return {
            "exit": code,
            "stdout": anonymize(_scrub(_decode(out_chunks), scrub, shell), keep),
            "stderr": anonymize(_scrub(_decode(err_chunks), scrub, shell), keep),
            "truncated": bool(out_state["truncated"] or err_state["truncated"]),
            "timed_out": timed_out,
        }


def _drain_capped(stream, limit: int, sink: list[bytes], state: dict) -> None:
    """Keep the first ``limit`` bytes, read and discard the rest (flag ``state['truncated']`` when anything was dropped)."""
    kept = 0
    try:
        while True:
            chunk = stream.read1(8192)
            if not chunk:
                return
            room = limit - kept
            if room > 0:
                sink.append(chunk[:room])
                kept += min(room, len(chunk))
            if len(chunk) > max(room, 0):
                state["truncated"] = True
    except (OSError, ValueError):
        return


def run_script(shell: str, script: str, *, files: Mapping[str, str | bytes] | None = None, timeout_s: float = DEFAULT_TIMEOUT_S,
               **sandbox_kwargs) -> dict:
    """One-shot helper: fresh sandbox, run one script, delete the sandbox."""
    with Sandbox(files=files, **sandbox_kwargs) as box:
        return box.run(shell, script, timeout_s)
