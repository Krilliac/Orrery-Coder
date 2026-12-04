"""Compile-and-run executors for the multi-language code eval.

NOT A SECURITY SANDBOX.  Generated code is untrusted, and these helpers only reduce accidental damage:
  * every sample runs in its own fresh temp directory (cwd = that directory, TEMP/TMP point at it),
  * the child environment is rebuilt from a small allowlist and any variable whose name contains
    TOKEN, KEY, SECRET or PASSWORD is dropped (so an inherited HF token never reaches a sample),
  * a hard wall-clock timeout kills the whole process tree (Windows: Job Object with
    KILL_ON_JOB_CLOSE, ``taskkill /T /F`` fallback; POSIX: process group),
  * captured stdout/stderr are bounded to a tail so a runaway printer cannot exhaust memory.
There is NO filesystem, network, user-account or memory isolation: a sample can still read files the
user can read, open sockets and write outside its temp dir.  Run the eval only on a machine/account
where that is acceptable (a throwaway VM or restricted user is the right place for a real security
boundary).

C# strategy: one restored console-project template is cached under a per-user dir (%LOCALAPPDATA%/orrery/multilang) (``dotnet restore``
once per process, on first use).  Each sample copies the template (csproj + obj/), swaps in Program.cs,
runs ``dotnet build --no-restore`` (compile phase, so compile errors are separable) and then runs the
resulting dll with ``dotnet app.dll``.  Build servers/node reuse are disabled so no daemon outlives the
job object.

Public API: ``run_program(lang, source, ...) -> ExecResult``, ``detect_toolchains()``, ``LANGS``.
Status values: pass, fail, compile_error, timeout, skipped_toolchain.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable, NamedTuple, Optional

DEFAULT_RUN_TIMEOUT = 15.0
DEFAULT_COMPILE_TIMEOUT = 60.0
DEFAULT_OUTPUT_TAIL = 4000

STATUS_PASS = "pass"
STATUS_FAIL = "fail"
STATUS_COMPILE_ERROR = "compile_error"
STATUS_TIMEOUT = "timeout"
STATUS_SKIPPED = "skipped_toolchain"

IS_WINDOWS = os.name == "nt"

ALIASES = {
    "cpp": "cpp", "c++": "cpp", "c": "c",
    "cs": "cs", "csharp": "cs", "c#": "cs",
    "js": "js", "javascript": "js", "node": "js",
    "ts": "ts", "typescript": "ts",
    "rs": "rs", "rust": "rs",
    "sh": "sh", "shell": "sh", "bash": "sh",
    "ps1": "ps1", "powershell": "ps1", "pwsh": "ps1",
    "lua": "lua", "py": "py", "python": "py",
    "java": "java", "go": "go", "php": "php", "rb": "rb", "ruby": "rb",
}
LANGS = ("cpp", "c", "cs", "js", "ts", "rs", "sh", "ps1", "lua", "py", "java", "go", "php", "rb")


def normalize_lang(name: str) -> str:
    key = name.strip().lower()
    if key not in ALIASES:
        raise ValueError(f"unknown language {name!r}; known: {sorted(set(ALIASES))}")
    return ALIASES[key]


class ExecResult(NamedTuple):
    passed: bool
    status: str
    stdout_tail: str
    stderr_tail: str
    seconds: float


# --------------------------------------------------------------------------------------------------
# Environment scrubbing
# --------------------------------------------------------------------------------------------------
_SECRET_RE = re.compile(r"TOKEN|KEY|SECRET|PASSWORD", re.IGNORECASE)

_BASE_ENV_ALLOW = ("PATH", "SystemRoot", "SYSTEMROOT", "SystemDrive", "windir", "WINDIR", "COMSPEC", "PATHEXT",
                   "TEMP", "TMP", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE", "OS", "LANG", "LC_ALL")
# Extra variables that specific toolchains need to start (profile dirs, Program Files for vswhere, ...).
_WIN_TOOLCHAIN_ENV_ALLOW = (
    "USERPROFILE", "HOMEDRIVE", "HOMEPATH", "APPDATA", "LOCALAPPDATA", "ProgramFiles", "ProgramFiles(x86)",
    "ProgramW6432", "ProgramData", "CommonProgramFiles", "CommonProgramFiles(x86)", "CommonProgramW6432",
    "ALLUSERSPROFILE", "PUBLIC", "RUSTUP_HOME", "CARGO_HOME", "DOTNET_ROOT", "PSModulePath", "USERNAME",
    "COMPUTERNAME", "USERDOMAIN",
)
_POSIX_TOOLCHAIN_ENV_ALLOW = ("HOME", "USER", "LOGNAME", "SHELL", "RUSTUP_HOME", "CARGO_HOME", "DOTNET_ROOT")


def scrub_env(source_env: Optional[dict] = None, *, tmp_dir: Optional[str] = None,
              extra_allow: tuple = (), extra_set: Optional[dict] = None, path_prepend: tuple = ()) -> dict:
    """Return a minimal child environment built from an allowlist, with secret-looking names removed."""
    src = dict(os.environ if source_env is None else source_env)
    # Windows env names are case-insensitive; match case-insensitively.
    lowered = {k.lower(): (k, v) for k, v in src.items()}
    allow = _BASE_ENV_ALLOW + (_WIN_TOOLCHAIN_ENV_ALLOW if IS_WINDOWS else _POSIX_TOOLCHAIN_ENV_ALLOW) + tuple(extra_allow)
    out: dict = {}
    for name in allow:
        hit = lowered.get(name.lower())
        if hit is None:
            continue
        real, value = hit
        if _SECRET_RE.search(real):
            continue
        out[real] = value
    if extra_set:
        for k, v in extra_set.items():
            if not _SECRET_RE.search(k):
                out[k] = v
    if tmp_dir is not None:
        out["TEMP"] = tmp_dir
        out["TMP"] = tmp_dir
        out["TMPDIR"] = tmp_dir
    if path_prepend:
        path_key = next((k for k in out if k.lower() == "path"), "PATH")
        out[path_key] = os.pathsep.join(list(path_prepend) + ([out[path_key]] if out.get(path_key) else []))
    return out


# --------------------------------------------------------------------------------------------------
# Process-tree-safe subprocess runner
# --------------------------------------------------------------------------------------------------
class _JobObject:
    """Windows Job Object with KILL_ON_JOB_CLOSE; terminating it kills every descendant."""

    def __init__(self) -> None:
        import ctypes
        from ctypes import wintypes

        self._ct = ctypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._k32 = k32

        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [(n, ctypes.c_ulonglong) for n in (
                "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

        class BASIC(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                        ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                        ("SchedulingClass", wintypes.DWORD)]

        class EXTENDED(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", BASIC), ("IoInfo", IO_COUNTERS),
                        ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k32.SetInformationJobObject.restype = wintypes.BOOL
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        k32.AssignProcessToJobObject.restype = wintypes.BOOL
        k32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
        k32.TerminateJobObject.restype = wintypes.BOOL
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]

        self.handle = k32.CreateJobObjectW(None, None)
        if not self.handle:
            raise OSError("CreateJobObjectW failed")
        info = EXTENDED()
        info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not k32.SetInformationJobObject(self.handle, 9, ctypes.byref(info), ctypes.sizeof(info)):
            k32.CloseHandle(self.handle)
            raise OSError("SetInformationJobObject failed")

    def assign(self, pid: int) -> bool:
        # PROCESS_SET_QUOTA | PROCESS_TERMINATE
        h = self._k32.OpenProcess(0x0100 | 0x0001, False, pid)
        if not h:
            return False
        try:
            return bool(self._k32.AssignProcessToJobObject(self.handle, h))
        finally:
            self._k32.CloseHandle(h)

    def terminate(self) -> None:
        if self.handle:
            self._k32.TerminateJobObject(self.handle, 1)

    def close(self) -> None:
        if self.handle:
            self._k32.CloseHandle(self.handle)  # KILL_ON_JOB_CLOSE kills anything left
            self.handle = None


def _taskkill_tree(pid: int) -> None:
    try:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, timeout=20, check=False)
    except Exception:
        pass


class _TailReader(threading.Thread):
    """Drain a pipe, keeping only the last ``limit`` bytes."""

    def __init__(self, stream, limit: int) -> None:
        super().__init__(daemon=True)
        self._stream = stream
        self._limit = limit
        self._buf = bytearray()
        self.total = 0

    def run(self) -> None:
        try:
            while True:
                chunk = self._stream.read(65536)
                if not chunk:
                    break
                self.total += len(chunk)
                self._buf += chunk
                if len(self._buf) > 2 * self._limit:
                    del self._buf[: len(self._buf) - self._limit]
        except Exception:
            pass

    def text(self) -> str:
        data = bytes(self._buf[-self._limit:])
        s = data.decode("utf-8", errors="replace")
        if self.total > len(data):
            s = f"[...truncated {self.total - len(data)} bytes...]\n" + s
        return s


class ProcOutcome(NamedTuple):
    returncode: Optional[int]
    stdout: str
    stderr: str
    timed_out: bool
    seconds: float
    launch_error: Optional[str]


def run_process(argv: list, *, cwd: str, env: dict, timeout: float, tail: int = DEFAULT_OUTPUT_TAIL) -> ProcOutcome:
    """Run ``argv`` with a wall timeout, killing the whole process tree on timeout."""
    kwargs: dict = {}
    if IS_WINDOWS:
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    else:
        kwargs["start_new_session"] = True
    t0 = time.monotonic()
    job = None
    try:
        proc = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, **kwargs)
    except (OSError, ValueError) as exc:
        return ProcOutcome(None, "", "", False, time.monotonic() - t0, f"{type(exc).__name__}: {exc}")
    job_ok = False
    if IS_WINDOWS:
        try:
            job = _JobObject()
            job_ok = job.assign(proc.pid)
        except Exception:
            job = None
    out_r, err_r = _TailReader(proc.stdout, tail), _TailReader(proc.stderr, tail)
    out_r.start()
    err_r.start()
    timed_out = False
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
    finally:
        # Always tear down descendants (also after a normal exit: a sample may leave background children).
        if IS_WINDOWS:
            if job is not None and job_ok:
                job.terminate()
            if timed_out or not job_ok:
                _taskkill_tree(proc.pid)
        else:
            import signal
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                pass
        if timed_out:
            try:
                proc.kill()
            except OSError:
                pass
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
        if job is not None:
            job.close()
        out_r.join(timeout=5)
        err_r.join(timeout=5)
        for s in (proc.stdout, proc.stderr):
            try:
                s.close()
            except Exception:
                pass
    return ProcOutcome(proc.returncode if not timed_out else None, out_r.text(), err_r.text(), timed_out,
                       time.monotonic() - t0, None)


# --------------------------------------------------------------------------------------------------
# Toolchain discovery
# --------------------------------------------------------------------------------------------------
class Toolchain(NamedTuple):
    available: bool
    version: str          # version string or reason it is unavailable
    exe: Optional[str]    # primary executable path
    extra: dict


def _probe(argv: list, timeout: float = 30.0) -> str:
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL,
                           env=scrub_env(extra_allow=("DOTNET_CLI_HOME",)))
    except Exception as exc:
        return f"probe failed: {type(exc).__name__}"
    text = (r.stdout.strip() or r.stderr.strip()).splitlines()
    return text[0].strip() if text else f"rc={r.returncode}"


def find_git_bash() -> Optional[str]:
    """Locate Git for Windows bash.exe (never WSL's System32 bash)."""
    if not IS_WINDOWS:
        return shutil.which("bash")
    roots = [os.environ.get("ProgramFiles"), os.environ.get("ProgramW6432"), os.environ.get("ProgramFiles(x86)"),
             os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs")]
    for root in roots:
        if not root:
            continue
        for rel in (("Git", "bin", "bash.exe"), ("Git", "usr", "bin", "bash.exe")):
            cand = Path(root, *rel)
            if cand.is_file():
                return str(cand)
    return None


def _node_version_tuple(text: str) -> tuple:
    m = re.search(r"v?(\d+)\.(\d+)\.(\d+)", text)
    return tuple(int(x) for x in m.groups()) if m else (0, 0, 0)


_TOOLCHAIN_CACHE: Optional[dict] = None
_TOOLCHAIN_LOCK = threading.Lock()


def detect_toolchains(refresh: bool = False) -> dict:
    """Probe every language's toolchain once; returns ``{lang: Toolchain}``."""
    global _TOOLCHAIN_CACHE
    with _TOOLCHAIN_LOCK:
        if _TOOLCHAIN_CACHE is not None and not refresh:
            return _TOOLCHAIN_CACHE
        tc: dict = {}

        def simple(lang: str, exe_names: tuple, ver_args: list, **extra) -> None:
            for name in exe_names:
                exe = shutil.which(name)
                if exe:
                    tc[lang] = Toolchain(True, _probe([exe] + ver_args), exe, dict(extra))
                    return
            tc[lang] = Toolchain(False, f"toolchain missing ({'/'.join(exe_names)} not on PATH)", None, {})

        simple("cpp", ("g++",), ["--version"])
        simple("c", ("gcc",), ["--version"])
        simple("rs", ("rustc",), ["--version"])
        simple("js", ("node",), ["--version"])
        simple("py", (), [])  # replaced below
        tc["py"] = Toolchain(True, "Python " + sys.version.split()[0], sys.executable, {})
        simple("lua", ("lua", "lua5.4", "lua54", "lua5.3", "luajit"), ["-v"])
        simple("php", ("php",), ["--version"])
        simple("rb", ("ruby",), ["--version"])
        simple("go", ("go",), ["version"])
        javac, java = shutil.which("javac"), shutil.which("java")
        if javac and java:
            tc["java"] = Toolchain(True, _probe([javac, "-version"]), javac, {"java": java})
        else:
            tc["java"] = Toolchain(False, "toolchain missing (javac/java not on PATH)", None, {})
        simple("ps1", ("pwsh",), ["--version"])
        # dotnet
        dn = shutil.which("dotnet")
        if dn:
            ver = _probe([dn, "--version"])
            m = re.match(r"(\d+)\.", ver)
            tc["cs"] = Toolchain(bool(m), ver if m else f"dotnet unusable: {ver}", dn,
                                 {"tfm": f"net{m.group(1)}.0" if m else None})
        else:
            tc["cs"] = Toolchain(False, "toolchain missing (dotnet not on PATH)", None, {})
        # typescript through node's built-in type stripping
        node = tc["js"]
        if node.available and _node_version_tuple(node.version) >= (22, 6, 0):
            tc["ts"] = Toolchain(True, f"node {node.version} (--experimental-strip-types)", node.exe, {})
        elif node.available:
            tc["ts"] = Toolchain(False, f"node {node.version} < 22.6: no type stripping", None, {})
        else:
            tc["ts"] = Toolchain(False, "toolchain missing (node)", None, {})
        # Git Bash
        gb = find_git_bash()
        if gb:
            tc["sh"] = Toolchain(True, _probe([gb, "--version"]), gb, {})
        else:
            tc["sh"] = Toolchain(False, "toolchain missing (Git Bash bash.exe not found under Program Files\\Git)", None, {})
        _TOOLCHAIN_CACHE = tc
        return tc


# --------------------------------------------------------------------------------------------------
# C# template cache
# --------------------------------------------------------------------------------------------------
_CS_LOCK = threading.Lock()
_CS_TEMPLATE: Optional[Path] = None
_CS_TEMPLATE_ERR: Optional[str] = None

_CSPROJ = """<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <OutputType>Exe</OutputType>
    <TargetFramework>{tfm}</TargetFramework>
    <Nullable>disable</Nullable>
    <ImplicitUsings>disable</ImplicitUsings>
    <UseAppHost>false</UseAppHost>
    <InvariantGlobalization>true</InvariantGlobalization>
    <AssemblyName>app</AssemblyName>
    <EnableDefaultCompileItems>true</EnableDefaultCompileItems>
    <TreatWarningsAsErrors>false</TreatWarningsAsErrors>
    <NoWarn>$(NoWarn);CS0168;CS0219;CS8981;CS1998;CS0162;CS0105</NoWarn>
  </PropertyGroup>
</Project>
"""


def _dotnet_env(tmp_dir: Optional[str]) -> dict:
    return scrub_env(tmp_dir=tmp_dir, extra_set={
        "DOTNET_CLI_TELEMETRY_OPTOUT": "1", "DOTNET_NOLOGO": "1", "DOTNET_SKIP_FIRST_TIME_EXPERIENCE": "1",
        "DOTNET_CLI_USE_MSBUILD_SERVER": "0", "MSBUILDDISABLENODEREUSE": "1", "DOTNET_GENERATE_ASPNET_CERTIFICATE": "false",
        "DOTNET_MULTILEVEL_LOOKUP": "0",
    })


_EMPTY_PROJECT = "<Project />\n"
_TEMPLATE_OWN_NAMES = frozenset({"app.csproj", "Program.cs", "obj", "bin", "Directory.Build.props",
                                 "Directory.Build.targets"})


def cs_template_dir(tfm: str) -> Path:
    """Per-user (not shared-temp) location of the C# template."""
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".cache")
    return Path(base) / "orrery" / "multilang" / f"cs_template_{tfm}"


def prepare_template_dir(d: Path, tfm: str) -> None:
    """Make ``d`` contain exactly the files this module writes.

    If the directory exists and holds anything we did not create, the whole tree is removed first.  obj/
    and bin/ are always rebuilt (restore regenerates them), and the csproj plus empty Directory.Build.*
    files are always rewritten so pre-seeded MSBuild imports cannot survive.
    """
    if d.exists():
        foreign = d.is_symlink() or not d.is_dir() or any(e.name not in _TEMPLATE_OWN_NAMES for e in d.iterdir())
        if foreign:
            if d.is_symlink() or d.is_file():
                d.unlink()
            else:
                shutil.rmtree(d)
    d.mkdir(parents=True, exist_ok=True)
    for sub in ("obj", "bin"):
        shutil.rmtree(d / sub, ignore_errors=True)
    (d / "app.csproj").write_text(_CSPROJ.format(tfm=tfm), encoding="utf-8")
    (d / "Program.cs").write_text("class P { static void Main() {} }\n", encoding="utf-8")
    (d / "Directory.Build.props").write_text(_EMPTY_PROJECT, encoding="utf-8")
    (d / "Directory.Build.targets").write_text(_EMPTY_PROJECT, encoding="utf-8")


def ensure_cs_template() -> tuple:
    """Restore the C# template once; returns (path or None, error or None)."""
    global _CS_TEMPLATE, _CS_TEMPLATE_ERR
    with _CS_LOCK:
        if _CS_TEMPLATE is not None or _CS_TEMPLATE_ERR is not None:
            return _CS_TEMPLATE, _CS_TEMPLATE_ERR
        tc = detect_toolchains()["cs"]
        if not tc.available:
            _CS_TEMPLATE_ERR = tc.version
            return None, _CS_TEMPLATE_ERR
        d = cs_template_dir(tc.extra["tfm"])
        try:
            prepare_template_dir(d, tc.extra["tfm"])
        except OSError as exc:
            _CS_TEMPLATE_ERR = f"cannot prepare template dir {d}: {exc}"
            return None, _CS_TEMPLATE_ERR
        out = run_process([tc.exe, "restore", "app.csproj", "-nologo"], cwd=str(d), env=_dotnet_env(None),
                          timeout=300)
        if out.returncode != 0 or not (d / "obj" / "project.assets.json").is_file():
            _CS_TEMPLATE_ERR = f"dotnet restore failed: {out.stderr[-300:] or out.stdout[-300:] or out.launch_error}"
            return None, _CS_TEMPLATE_ERR
        (d / "Program.cs").unlink()
        _CS_TEMPLATE = d
        return d, None


# --------------------------------------------------------------------------------------------------
# Per-language executors
# --------------------------------------------------------------------------------------------------
def _write(path: Path, text: str) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def _finish(compile_out: Optional[ProcOutcome], run_out: Optional[ProcOutcome], total_start: float) -> ExecResult:
    secs = time.monotonic() - total_start
    if compile_out is not None:
        if compile_out.launch_error:
            return ExecResult(False, STATUS_COMPILE_ERROR, "", compile_out.launch_error, secs)
        if compile_out.timed_out:
            return ExecResult(False, STATUS_TIMEOUT, compile_out.stdout, "[compile timeout] " + compile_out.stderr, secs)
        if compile_out.returncode != 0:
            return ExecResult(False, STATUS_COMPILE_ERROR, compile_out.stdout, compile_out.stderr, secs)
    assert run_out is not None
    if run_out.launch_error:
        return ExecResult(False, STATUS_FAIL, "", run_out.launch_error, secs)
    if run_out.timed_out:
        return ExecResult(False, STATUS_TIMEOUT, run_out.stdout, run_out.stderr, secs)
    ok = run_out.returncode == 0
    return ExecResult(ok, STATUS_PASS if ok else STATUS_FAIL, run_out.stdout, run_out.stderr, secs)


def _compile_then_run(compile_argv: list, run_argv: list, work: str, env: dict, run_timeout: float,
                      compile_timeout: float, tail: int) -> ExecResult:
    t0 = time.monotonic()
    c = run_process(compile_argv, cwd=work, env=env, timeout=compile_timeout, tail=tail)
    if c.launch_error or c.timed_out or c.returncode != 0:
        return _finish(c, None, t0)
    r = run_process(run_argv, cwd=work, env=env, timeout=run_timeout, tail=tail)
    return _finish(c, r, t0)


def _run_only(argv: list, work: str, env: dict, run_timeout: float, tail: int) -> ExecResult:
    t0 = time.monotonic()
    r = run_process(argv, cwd=work, env=env, timeout=run_timeout, tail=tail)
    return _finish(None, r, t0)


def _exe(work: str, stem: str) -> str:
    return os.path.join(work, stem + (".exe" if IS_WINDOWS else ""))


def _mingw_path_prepend(exe: Optional[str]) -> tuple:
    return (str(Path(exe).parent),) if exe else ()


def _exec_cpp(src, work, tc, rt, ct, tail):
    f = Path(work, "main.cpp"); _write(f, src)
    env = scrub_env(tmp_dir=work, path_prepend=_mingw_path_prepend(tc["cpp"].exe))
    out = _exe(work, "main")
    return _compile_then_run([tc["cpp"].exe, "-std=c++17", "-O0", "-o", out, str(f)], [out], work, env, rt, ct, tail)


def _exec_c(src, work, tc, rt, ct, tail):
    f = Path(work, "main.c"); _write(f, src)
    env = scrub_env(tmp_dir=work, path_prepend=_mingw_path_prepend(tc["c"].exe))
    out = _exe(work, "main")
    return _compile_then_run([tc["c"].exe, "-std=c11", "-O0", "-o", out, str(f), "-lm"], [out], work, env, rt, ct, tail)


def _exec_rs(src, work, tc, rt, ct, tail):
    f = Path(work, "main.rs"); _write(f, src)
    env = scrub_env(tmp_dir=work)
    out = _exe(work, "main")
    return _compile_then_run([tc["rs"].exe, "--edition", "2021", "-A", "warnings", "-o", out, str(f)], [out],
                             work, env, rt, ct, tail)


def _exec_js(src, work, tc, rt, ct, tail):
    f = Path(work, "main.js"); _write(f, src)
    return _run_only([tc["js"].exe, str(f)], work, scrub_env(tmp_dir=work), rt, tail)


def _exec_ts(src, work, tc, rt, ct, tail):
    f = Path(work, "main.ts"); _write(f, src)
    return _run_only([tc["ts"].exe, "--experimental-strip-types", "--no-warnings", str(f)], work,
                     scrub_env(tmp_dir=work), rt, tail)


def _exec_py(src, work, tc, rt, ct, tail):
    f = Path(work, "main.py"); _write(f, src)
    return _run_only([tc["py"].exe, "-I", "-B", str(f)], work, scrub_env(tmp_dir=work), rt, tail)


def _exec_lua(src, work, tc, rt, ct, tail):
    f = Path(work, "main.lua"); _write(f, src)
    return _run_only([tc["lua"].exe, str(f)], work, scrub_env(tmp_dir=work), rt, tail)


def _exec_sh(src, work, tc, rt, ct, tail):
    f = Path(work, "main.sh"); _write(f, src)
    bash = tc["sh"].exe
    prepend = ()
    if IS_WINDOWS:
        git_root = Path(bash).parent.parent
        if git_root.name.lower() == "usr":
            git_root = git_root.parent
        prepend = (str(git_root / "usr" / "bin"), str(git_root / "bin"))
    env = scrub_env(tmp_dir=work, path_prepend=prepend, extra_allow=("HOME",),
                    extra_set={"HOME": work, "MSYS2_ARG_CONV_EXCL": "*"} if IS_WINDOWS else None)
    return _run_only([bash, "main.sh"], work, env, rt, tail)


def _exec_ps1(src, work, tc, rt, ct, tail):
    f = Path(work, "main.ps1")
    with open(f, "w", encoding="utf-8-sig", newline="\r\n") as fh:  # BOM so non-ASCII literals parse as UTF-8
        fh.write(src)
    env = scrub_env(tmp_dir=work, extra_set={"POWERSHELL_TELEMETRY_OPTOUT": "1", "DOTNET_CLI_TELEMETRY_OPTOUT": "1",
                                             "POWERSHELL_UPDATECHECK": "Off"})
    return _run_only([tc["ps1"].exe, "-NoProfile", "-NonInteractive", "-File", str(f)], work, env, rt, tail)


def _exec_php(src, work, tc, rt, ct, tail):
    f = Path(work, "main.php"); _write(f, src)
    return _run_only([tc["php"].exe, str(f)], work, scrub_env(tmp_dir=work), rt, tail)


def _exec_rb(src, work, tc, rt, ct, tail):
    f = Path(work, "main.rb"); _write(f, src)
    return _run_only([tc["rb"].exe, str(f)], work, scrub_env(tmp_dir=work), rt, tail)


def _exec_java(src, work, tc, rt, ct, tail):
    f = Path(work, "Main.java"); _write(f, src)
    env = scrub_env(tmp_dir=work)
    return _compile_then_run([tc["java"].exe, "Main.java"], [tc["java"].extra["java"], "-ea", "-cp", work, "Main"],
                             work, env, rt, ct, tail)


def _exec_go(src, work, tc, rt, ct, tail):
    _write(Path(work, "go.mod"), "module sample\n\ngo 1.20\n")
    _write(Path(work, "main_test.go"), src)
    env = scrub_env(tmp_dir=work, extra_set={"GOFLAGS": "-mod=mod", "GOCACHE": os.path.join(work, ".gocache")})
    return _run_only([tc["go"].exe, "test", "./..."], work, env, rt + ct, tail)


def _exec_cs(src, work, tc, rt, ct, tail):
    template, err = ensure_cs_template()
    if template is None:
        return ExecResult(False, STATUS_SKIPPED, "", err or "dotnet template unavailable", 0.0)
    shutil.copy2(template / "app.csproj", Path(work, "app.csproj"))
    shutil.copytree(template / "obj", Path(work, "obj"))
    _write(Path(work, "Directory.Build.props"), _EMPTY_PROJECT)
    _write(Path(work, "Directory.Build.targets"), _EMPTY_PROJECT)
    _write(Path(work, "Program.cs"), src)
    env = _dotnet_env(work)
    dn = tc["cs"].exe
    build = [dn, "build", "app.csproj", "--no-restore", "-c", "Debug", "-nologo", "-v", "q", "-nodeReuse:false",
             "-p:UseSharedCompilation=false", "-o", os.path.join(work, "out")]
    return _compile_then_run(build, [dn, os.path.join(work, "out", "app.dll")], work, env, rt, ct, tail)


_EXECUTORS: dict = {
    "cpp": _exec_cpp, "c": _exec_c, "cs": _exec_cs, "js": _exec_js, "ts": _exec_ts, "rs": _exec_rs,
    "sh": _exec_sh, "ps1": _exec_ps1, "lua": _exec_lua, "py": _exec_py, "java": _exec_java, "go": _exec_go,
    "php": _exec_php, "rb": _exec_rb,
}


def toolchain_status(lang: str) -> Toolchain:
    return detect_toolchains()[normalize_lang(lang)]


def run_program(lang: str, source: str, *, timeout: float = DEFAULT_RUN_TIMEOUT,
                compile_timeout: float = DEFAULT_COMPILE_TIMEOUT, output_tail: int = DEFAULT_OUTPUT_TAIL) -> ExecResult:
    """Compile (if needed) and run ``source``; returns ``ExecResult(passed, status, stdout_tail, stderr_tail, seconds)``."""
    lang = normalize_lang(lang)
    tc = detect_toolchains()
    if not tc[lang].available:
        return ExecResult(False, STATUS_SKIPPED, "", tc[lang].version, 0.0)
    work = tempfile.mkdtemp(prefix=f"orrery_ml_{lang}_")
    try:
        return _EXECUTORS[lang](source, work, tc, timeout, compile_timeout, output_tail)
    finally:
        shutil.rmtree(work, ignore_errors=True)
        if os.path.isdir(work):  # a straggler may still hold a handle; retry once
            time.sleep(0.5)
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    for name, t in detect_toolchains().items():
        print(f"{name:5s} {'OK ' if t.available else 'MISS'} {t.version}")
