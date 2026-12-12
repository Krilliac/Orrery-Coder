"""Compile-and-run executors for the multi-language code eval.

NOT A SECURITY SANDBOX.  Generated code is untrusted, and these helpers only reduce accidental damage:
  * every sample runs in its own fresh temp directory (cwd = that directory, TEMP/TMP point at it),
  * the child environment is rebuilt from a small allowlist and any variable whose name contains
    TOKEN, KEY, SECRET or PASSWORD is dropped (so an inherited HF token never reaches a sample),
  * a wall-clock timeout kills the Windows Job Object (assignment before resume,
    CPU/memory/process limits) or signals the original POSIX process group with
    per-process resource limits; POSIX descendants can leave that group,
  * captured stdout/stderr are bounded to a tail so a runaway printer cannot exhaust memory.
There is NO filesystem, network, user-account or memory isolation: a sample can still read files the
user can read, open sockets and write outside its temp dir.  Run the eval only on a machine/account
where that is acceptable (a throwaway VM or restricted user is the right place for a real security
boundary).

ISOLATED EXECUTION: with ORRERY_EXEC_ISOLATION=windows-sandbox (disposable Hyper-V VM), wsl (dedicated locked-down
WSL2 distro) or auto, ``run_program`` hands the sample to ``orrery.exec_isolation`` instead of running it here: no
network, no host files, read-only toolchains, results parsed as untrusted data.  The adapter receives
``outcome_type=ProcOutcome`` so it can return the ``(compile, run)`` pair this module judges.  Use ``--workers 1``:
one VM serves one job at a time.  See orrery-zero/exec_isolation/README.md.

C# strategy: one restored console-project template is cached under a per-user dir (%LOCALAPPDATA%/orrery/multilang) (``dotnet restore``
once per process, on first use).  Each sample copies the template (csproj + obj/), swaps in Program.cs,
runs ``dotnet build --no-restore`` (compile phase, so compile errors are separable) and then runs the
resulting dll with ``dotnet app.dll``.  Build servers/node reuse are disabled so no daemon outlives the
job object.

Public API: ``run_program(lang, source, ...) -> ExecResult``, ``detect_toolchains()``, ``LANGS``.
Status values: pass, fail, compile_error, timeout, skipped_toolchain, infra_error.  ``infra_error`` means the harness
could not launch the job (process launch refused, isolation backend failure); it is never a model result and reports
must keep it out of every rate.

Java: MultiPL-E Java programs declare a non-public ``class Problem`` and import ``org.javatuples``.  The class holding
``main`` is detected and the sample is written to ``<Class>.java``; the javatuples jar comes from
``ORRERY_JAVATUPLES_JAR`` (or ``<cache>/orrery/multilang/javatuples-1.2.jar``) and must hash to the Maven Central
javatuples-1.2 digest (``JAVATUPLES_SHA256``) unless ``ORRERY_JAVATUPLES_SHA256`` names another pin; without a matching
jar Java is reported as unavailable (never scored).  The full digest is recorded in the toolchain version string.
"""
from __future__ import annotations

import hashlib
import math
import os
import contextvars
import secrets
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable, NamedTuple, Optional

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from orrery.execution_guard import (ExecutionRefused, require_execution_permission, selected_execution_backend,
                                    backend_capabilities, bounded_backend_text)
from orrery.artifact_paths import redacted_tail
from orrery.process_containment import (IS_WINDOWS as _PC_WINDOWS, LauncherUnavailable, MANAGED_RUNTIME_MEMORY_BYTES, launcher_run,
                                        sample_scratch,
                                        spawn_contained)
_SUITE_FAIL_MARKER = "FAIL: expected"
_COMPLETION_TOKEN = contextvars.ContextVar("orrery_completion_token", default=None)

DEFAULT_RUN_TIMEOUT = 15.0
DEFAULT_COMPILE_TIMEOUT = 60.0
DEFAULT_OUTPUT_TAIL = 4000

STATUS_PASS = "pass"
STATUS_FAIL = "fail"
STATUS_COMPILE_ERROR = "compile_error"
STATUS_TIMEOUT = "timeout"
STATUS_SKIPPED = "skipped_toolchain"
STATUS_INFRA_ERROR = "infra_error"
MEMORY_LIMIT_REASON = "[memory_limit] the sample unit's memory bound (2 GiB, incl. shared memory) killed the process tree\n"

# Allowance for VM start/exchange/parse overhead around an isolation-backend call, on top of timeout + compile_timeout.
_BACKEND_OVERHEAD_S = 5.0


class ConfigurationRefused(ExecutionRefused):
    """A refusal that no retry can change: execution not permitted, or untrusted input with VM reuse enabled."""


class BackendWallExceeded(ExecutionRefused):
    """The backend returned after the wall limit plus its overhead allowance.

    The sample used its whole budget, so callers that score samples (``run_multilang_eval.run_sample``) grade it as a
    timeout, a model failure.  It is never a pass: ``run_program`` raises before judging any output.
    """

    def __init__(self, message: str, seconds: float = 0.0) -> None:
        super().__init__(message)
        self.seconds = seconds


# A fresh GOCACHE rebuilds the standard library inside the compile phase, so Go never gets less than this.
_GO_MIN_COMPILE_TIMEOUT = 180.0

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
    "ProgramFiles", "ProgramFiles(x86)",
    "ProgramW6432", "ProgramData", "CommonProgramFiles", "CommonProgramFiles(x86)", "CommonProgramW6432",
    "ALLUSERSPROFILE", "PUBLIC", "RUSTUP_HOME", "CARGO_HOME", "DOTNET_ROOT", "PSModulePath",
)
_POSIX_TOOLCHAIN_ENV_ALLOW = ("SHELL", "RUSTUP_HOME", "CARGO_HOME", "DOTNET_ROOT")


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
        for name in ("HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA"):
            out[name] = tmp_dir
    if path_prepend:
        path_key = next((k for k in out if k.lower() == "path"), "PATH")
        out[path_key] = os.pathsep.join(list(path_prepend) + ([out[path_key]] if out.get(path_key) else []))
    return out


# --------------------------------------------------------------------------------------------------
# Process-tree-safe subprocess runner
# --------------------------------------------------------------------------------------------------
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
        finally:
            self._stream.close()

    @property
    def truncated(self) -> bool:
        return self.total > self._limit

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
    truncated: bool = False
    oom_killed: bool = False  # the cgroup memory bound killed the tree (POSIX managed runtimes)


def run_process(argv: list, *, cwd: str, env: dict, timeout: float, tail: int = DEFAULT_OUTPUT_TAIL,
                managed_runtime: bool = False) -> ProcOutcome:
    """Run with a wall timeout, then close the Windows job or original POSIX group.

    POSIX descendants that leave the group escape its cleanup.

    ``managed_runtime`` (dotnet, pwsh): on POSIX the program runs ONLY through the sample launcher, in its own root-owned
    transient systemd unit as the label's unprivileged sample user (MemoryMax 2 GiB incl. shared memory, swap 0, TasksMax,
    LimitAS 12 GiB because CoreCLR reserves more than 2 GiB of address space, LimitDATA 2 GiB, no network, read-only system,
    only ``cwd`` writable); without a launcher nothing is run and the result is an infrastructure error.  Windows keeps the
    2 GiB job limit.  Limits are per launch, not aggregated across workers.
    """
    t0 = time.monotonic()
    if managed_runtime and not _PC_WINDOWS:
        # POSIX managed runtimes only ever run in a root-owned transient unit made by the sample launcher (own cgroup, own
        # unprivileged uid, limits the sample cannot write).  No launcher: fail closed, nothing runs.
        try:
            reply = launcher_run(argv, cwd, env, timeout, tail)
        except LauncherUnavailable as exc:
            return ProcOutcome(126, "", f"orrery: sample launcher unavailable, not running the program (fail closed): {exc}\n",
                               False, time.monotonic() - t0, None, False, False)
        return ProcOutcome(None if reply["timed_out"] else reply["returncode"], reply["stdout"], reply["stderr"],
                           bool(reply["timed_out"]), time.monotonic() - t0, None, False, bool(reply["oom_killed"]))
    try:
        proc, group = spawn_contained(argv, dict(cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                              stdout=subprocess.PIPE, stderr=subprocess.PIPE), timeout=timeout)
    except (OSError, ValueError) as exc:
        return ProcOutcome(None, "", "", False, time.monotonic() - t0, type(exc).__name__ + ": process launch refused")
    readers = []
    timed_out = False
    try:
        out_r, err_r = _TailReader(proc.stdout, tail), _TailReader(proc.stderr, tail)
        for reader in (out_r, err_r):
            reader.start()
            readers.append(reader)
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
    finally:
        group.close()  # kill job members / original group after normal exit too
        try:
            proc.wait(timeout=10)
        except Exception:
            pass
        for reader in readers:
            reader.join(timeout=5)
        for index, s in enumerate((proc.stdout, proc.stderr)):
            if index < len(readers) and readers[index].is_alive():
                continue  # the reader closes its pipe when its read completes
            try:
                s.close()
            except Exception:
                pass
    return ProcOutcome(proc.returncode if not timed_out else None, out_r.text(), err_r.text(), timed_out,
                       time.monotonic() - t0, None, bool(getattr(out_r, "truncated", False)),
                       bool(getattr(group, "oom_killed", False)))


# --------------------------------------------------------------------------------------------------
# Toolchain discovery
# --------------------------------------------------------------------------------------------------
class Toolchain(NamedTuple):
    available: bool
    version: str          # version string or reason it is unavailable
    exe: Optional[str]    # primary executable path
    extra: dict


_PROBE_FAILED = "probe failed"
_WASM_FLAG = "--disable-wasm-trap-handler"


def _node_flags(tc_entry) -> list:
    """Extra node argv. ``--disable-wasm-trap-handler`` only switches wasm bounds checks from guard-region reservations
    to explicit checks so wasm still starts under the RLIMIT_AS cap; it widens no limit and no sandbox boundary."""
    return [_WASM_FLAG] if tc_entry.extra.get("wasm_flag") else []


# luarocks installs are found through these; the scrubbed HOME hides the per-user tree, so a user-level luaunit is only
# reachable when the trusted host environment names it here.
_LUA_ENV_ALLOW = ("LUA_PATH", "LUA_CPATH", "LUA_PATH_5_4", "LUA_CPATH_5_4", "LUA_PATH_5_3", "LUA_CPATH_5_3")


def _probe(argv: list, timeout: float = 30.0, extra_allow: tuple = ()) -> str:
    """First line of the tool's version output; failures (launch error or non-zero exit) start with ``probe failed``."""
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL,
                           env=scrub_env(extra_allow=("DOTNET_CLI_HOME",) + tuple(extra_allow)))
    except Exception as exc:
        return f"{_PROBE_FAILED}: {type(exc).__name__}"
    text = (r.stdout.strip() or r.stderr.strip()).splitlines()
    line = text[0].strip() if text else f"rc={r.returncode}"
    if r.returncode != 0:
        return f"{_PROBE_FAILED}: rc={r.returncode}: {line}"
    return line


def _probe_checked(argv: list, timeout: float = 30.0) -> tuple:
    """``(ok, text)`` wrapper over ``_probe`` (looked up at call time so tests can replace ``_probe``)."""
    text = _probe(argv, timeout)
    return not text.startswith(_PROBE_FAILED), text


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


def _cache_base() -> str:
    return os.environ.get("ORRERY_MULTILANG_CACHE_DIR") or os.environ.get("LOCALAPPDATA") or str(Path.home() / ".cache")


# sha256 of org.javatuples:javatuples:1.2 from Maven Central (its published .sha1 is 507312ac4b601204a72a83380badbca82683dd36).
JAVATUPLES_SHA256 = "2eda5b19d9820e1cc2f69fcd01639a715a673c11f8507e3d1ed593cf765d5e0a"


def find_javatuples_jar() -> tuple:
    """Locate the javatuples jar MultiPL-E Java programs import; returns ``(path or None, sha256, error)``.

    Trusted discovery only: ``ORRERY_JAVATUPLES_JAR`` or ``<cache>/orrery/multilang/javatuples-1.2.jar``.  The jar must
    match the pin: ``ORRERY_JAVATUPLES_SHA256`` when set, otherwise the shipped ``JAVATUPLES_SHA256`` (the
    org.javatuples:javatuples:1.2 artifact on Maven Central, whose published SHA-1 507312ac4b601204a72a83380badbca82683dd36
    it matches).  The digest is always returned so reports can record which jar scored the run.
    """
    explicit = os.environ.get("ORRERY_JAVATUPLES_JAR")
    path = Path(explicit) if explicit else Path(_cache_base()) / "orrery" / "multilang" / "javatuples-1.2.jar"
    if not path.is_file():
        return None, "", f"javatuples jar missing (set ORRERY_JAVATUPLES_JAR; looked at {path})"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    env_pin = os.environ.get("ORRERY_JAVATUPLES_SHA256", "").strip().lower()
    pin = env_pin or JAVATUPLES_SHA256
    if pin != digest:
        source = "ORRERY_JAVATUPLES_SHA256" if env_pin else "the shipped javatuples-1.2 sha256"
        return None, digest, f"javatuples jar sha256 {digest[:12]} does not match {source}"
    return str(path.resolve()), digest, ""


def java_main_class(source: str) -> str:
    """Name of the class that declares ``main`` (MultiPL-E uses a non-public ``class Problem``)."""
    if re.search(r"\bclass\s+Problem\b", source):
        return "Problem"
    m = re.search(r"static\s+void\s+main\s*\(", source)
    if m:
        classes = re.findall(r"\bclass\s+([A-Za-z_]\w*)", source[:m.start()])
        if classes:
            return classes[-1]
    return "Problem"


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
                    ok, text = _probe_checked([exe] + ver_args)
                    # A toolchain that is found but cannot even print its version must not be scored as the model's.
                    tc[lang] = Toolchain(ok, text, exe if ok else None, dict(extra) if ok else {})
                    return
            tc[lang] = Toolchain(False, f"toolchain missing ({'/'.join(exe_names)} not on PATH)", None, {})

        simple("cpp", ("g++",), ["--version"])
        simple("c", ("gcc",), ["--version"])
        simple("rs", ("rustc",), ["--version"])
        # rustup's proxy consults the user's profile. Resolve the actual compiler
        # during trusted discovery so generated programs can receive a fresh HOME.
        rustup = shutil.which("rustup")
        if rustup and tc["rs"].available:
            reason = ""
            try:
                resolved = subprocess.run([rustup, "which", "rustc"], capture_output=True, text=True,
                                          timeout=15, stdin=subprocess.DEVNULL, check=False, env=scrub_env())
                compiler = resolved.stdout.strip()
                if resolved.returncode == 0 and compiler and Path(compiler).is_file():
                    tc["rs"] = Toolchain(True, tc["rs"].version, compiler, {})
                else:
                    reason = f"rc={resolved.returncode}"
            except (OSError, subprocess.SubprocessError) as exc:
                reason = type(exc).__name__
            if reason:
                # The rustup proxy cannot find a toolchain under the per-sample HOME, so keeping it would turn every
                # Rust sample into a compile_error.  A rustc that is NOT the proxy (different directory) is still fine.
                same_dir = (os.path.normcase(os.path.dirname(os.path.abspath(tc["rs"].exe)))
                            == os.path.normcase(os.path.dirname(os.path.abspath(rustup))))
                if same_dir:
                    tc["rs"] = Toolchain(False, f"rustup could not resolve rustc: {reason}", None, {})
        simple("js", ("node",), ["--version"])
        # V8 reserves ~8-10 GiB of virtual address space per wasm memory for trap-handler bounds checks, which the POSIX
        # RLIMIT_AS cap refuses (amaro, node's type stripper, is wasm).  Probe once whether this node takes the flag.
        if tc["js"].available:
            wasm_ok, _ = _probe_checked([tc["js"].exe, _WASM_FLAG, "-e", "0"])
            if wasm_ok:
                tc["js"] = Toolchain(True, tc["js"].version + f" ({_WASM_FLAG})", tc["js"].exe, {"wasm_flag": True})
        simple("py", (), [])  # replaced below
        tc["py"] = Toolchain(True, "Python " + sys.version.split()[0], sys.executable, {})
        simple("lua", ("lua", "lua5.4", "lua54", "lua5.3", "luajit"), ["-v"])
        if tc["lua"].available:
            # MultiPL-E Lua tests start with require('luaunit'): without it every sample would fail as "module not found".
            unit = _probe([tc["lua"].exe, "-e", "require('luaunit')"], extra_allow=_LUA_ENV_ALLOW)
            if unit.startswith(_PROBE_FAILED):
                tc["lua"] = Toolchain(False, f"luaunit module not loadable ({unit})", None, {})
        simple("php", ("php",), ["--version"])
        simple("rb", ("ruby",), ["--version"])
        simple("go", ("go",), ["version"])
        javac, java = shutil.which("javac"), shutil.which("java")
        if javac and java:
            ok, text = _probe_checked([javac, "-version"])
            jar, jar_sha, jar_err = find_javatuples_jar() if ok else (None, "", "")
            if not ok:
                tc["java"] = Toolchain(False, text, None, {})
            elif jar is None:
                tc["java"] = Toolchain(False, f"{text}; {jar_err}", None, {})
            else:
                tc["java"] = Toolchain(True, f"{text} (javatuples sha256 {jar_sha})", javac,
                                       {"java": java, "jar": jar, "jar_sha256": jar_sha})
        else:
            tc["java"] = Toolchain(False, "toolchain missing (javac/java not on PATH)", None, {})
        simple("ps1", ("pwsh",), ["--version"])
        # dotnet
        dn = shutil.which("dotnet")
        if dn:
            probe_ok, ver = _probe_checked([dn, "--version"])
            m = re.match(r"(\d+)\.", ver) if probe_ok else None
            tc["cs"] = Toolchain(bool(m), ver if m else f"dotnet unusable: {ver}", dn,
                                 {"tfm": f"net{m.group(1)}.0" if m else None})
        else:
            tc["cs"] = Toolchain(False, "toolchain missing (dotnet not on PATH)", None, {})
        # typescript through node's built-in type stripping
        node = tc["js"]
        if node.available and _node_version_tuple(node.version) >= (22, 6, 0):
            tc["ts"] = Toolchain(True, f"node {node.version} (--experimental-strip-types)", node.exe, dict(node.extra))
        elif node.available:
            tc["ts"] = Toolchain(False, f"node {node.version} < 22.6: no type stripping", None, {})
        else:
            tc["ts"] = Toolchain(False, "toolchain missing (node)", None, {})
        # Git Bash
        gb = find_git_bash()
        if gb:
            sh_ok, sh_text = _probe_checked([gb, "--version"])
            tc["sh"] = Toolchain(sh_ok, sh_text, gb if sh_ok else None, {})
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
    <!-- no restore may ever reach for the network (samples have none): NuGet's vulnerability audit does, and fails the restore on
         the Ubuntu source-built SDK (qb1212b); an explicit empty local source covers any other lookup on any SDK version -->
    <NuGetAudit>false</NuGetAudit>
    <RestoreSources>$(MSBuildThisFileDirectory)nuget-empty</RestoreSources>
    <RestoreIgnoreFailedSources>true</RestoreIgnoreFailedSources>
  </PropertyGroup>
</Project>
"""


# CoreCLR's default GC reserves a 256 GiB virtual range at start-up; under the POSIX RLIMIT_AS cap that is refused
# ("GC heap initialization failed with error 0x8007000E") and every dotnet / pwsh process dies before running a line.
# A hard heap limit of 1 GiB shrinks the reservation to a few times the limit and bounds the GC heap; concurrent GC is
# off so no background GC thread is created.  The values are hex, as the DOTNET_ GC settings require.  The variables are
# not POSIX-specific: they also apply to dotnet / pwsh on Windows, where the 2 GiB job limit is the memory bound.
# (DOTNET_GCgen0size was dropped: it is not a documented .NET 8 setting and is ignored by the regions GC.)
# The memory bound is the sample unit's MemoryMax (2 GiB, shared memory included), not this heap limit (managed code can raise it).
_MANAGED_GC_ENV = {"DOTNET_GCHeapHardLimit": "0x40000000", "DOTNET_gcConcurrent": "0"}

# Text a dotnet / pwsh start-up crash writes to stderr.  The sample's own stderr can contain the same text, so a match is
# only a TRIGGER: it never decides the outcome.  The decision is a probe of the same runtime running harness-written code
# (``_runtime_probe``); only when the probe fails too is the sample's result an infrastructure error.  stdout is never
# scanned.
_RUNTIME_BOOTSTRAP_MARKERS = (
    "GC heap initialization failed", "Failed to create CoreCLR", "Failed to load the dll from",
    "Microsoft.PowerShell.UnmanagedPSEntry.Start", "Microsoft.PowerShell.ManagedPSEntry.Main",
    "Microsoft.PowerShell.ConsoleHost.ParseCommandLine", "Cannot create a thread pool", "sample launcher unavailable",
)


def _runtime_crash_trigger(res: ExecResult) -> bool:
    if res.status not in (STATUS_FAIL, STATUS_COMPILE_ERROR) or res.passed:
        return False
    err = res.stderr_tail or ""
    return any(m in err for m in _RUNTIME_BOOTSTRAP_MARKERS) or err.strip() == "Out of memory."


_PROBE_LOCK = threading.Lock()
_PROBE_CACHE: dict = {}
_PROBE_HELLO_CS = 'class P { static void Main() { System.Console.WriteLine("probe-ok"); } }\n'


def _probe_cs(tc: Toolchain, tail: int) -> tuple:
    """Build and run a harness-written hello-world app with the same runtime, limits and environment as a sample."""
    template, err = ensure_cs_template()
    if template is None:
        return False, err or "dotnet template unavailable"
    work = sample_scratch("orrery-probe-cs-") or tempfile.mkdtemp(prefix="orrery-probe-cs-")
    try:
        shutil.copy2(template / "app.csproj", Path(work, "app.csproj"))
        shutil.copytree(template / "obj", Path(work, "obj"))
        _write(Path(work, "Directory.Build.props"), _EMPTY_PROJECT)
        _write(Path(work, "Directory.Build.targets"), _EMPTY_PROJECT)
        _write(Path(work, "Program.cs"), _PROBE_HELLO_CS)
        env, dn = _dotnet_env(work), tc.exe
        b = run_process([dn, "build", "app.csproj", "--no-restore", "-c", "Debug", "-nologo", "-v", "q", "-nodeReuse:false",
                         "-p:UseSharedCompilation=false", "-o", os.path.join(work, "out")], cwd=work, env=env,
                        timeout=120, tail=tail, managed_runtime=True)
        if b.launch_error or b.timed_out or b.returncode != 0:
            return False, b.launch_error or ("probe build timed out" if b.timed_out else (b.stderr or b.stdout))
        r = run_process([dn, os.path.join(work, "out", "app.dll")], cwd=work, env=env, timeout=60, tail=tail,
                        managed_runtime=True)
        ok = not r.launch_error and not r.timed_out and r.returncode == 0
        return ok, "" if ok else (r.launch_error or ("probe run timed out" if r.timed_out else r.stderr))
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _probe_ps1(tc: Toolchain, tail: int) -> tuple:
    work = sample_scratch("orrery-probe-ps1-") or tempfile.mkdtemp(prefix="orrery-probe-ps1-")
    try:
        r = run_process([tc.exe, "-NoProfile", "-NonInteractive", "-Command", "exit 0"], cwd=work, env=_ps1_env(work),
                        timeout=60, tail=tail, managed_runtime=True)
        ok = not r.launch_error and not r.timed_out and r.returncode == 0
        return ok, "" if ok else (r.launch_error or ("probe timed out" if r.timed_out else r.stderr))
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _runtime_probe(runtime: str, tc: Toolchain, tail: int = DEFAULT_OUTPUT_TAIL) -> tuple:
    """``(ok, stderr)`` of a trivial harness-written program of this runtime; cached per runtime and limit set."""
    key = (runtime, tc.exe, MANAGED_RUNTIME_MEMORY_BYTES, tuple(sorted(_MANAGED_GC_ENV.items())))
    with _PROBE_LOCK:
        hit = _PROBE_CACHE.get(key)
        # A success stays cached for the process; a failure is retried after the cooldown, so one transient failure
        # (memory pressure, a slow disk) cannot mark every later marker-bearing sample an infra_error for the whole eval.
        if hit is None or (not hit[0] and time.monotonic() >= hit[2]):
            ok, err = (_probe_cs if runtime == "dotnet" else _probe_ps1)(tc, tail)
            hit = _PROBE_CACHE[key] = (ok, err, time.monotonic() + _CS_ERROR_COOLDOWN_S)
        return hit[0], hit[1]


def _as_infra_if_runtime_crash(res: ExecResult, runtime: str, tc: Toolchain) -> ExecResult:
    """A dotnet / pwsh start-up crash is an infrastructure error, never a model failure or a "missing toolchain".

    A marker in the sample's stderr only triggers a probe; the sample's text is not evidence.  Probe fine -> the sample's
    own result stands.  Probe failed -> infra_error carrying the PROBE's stderr.
    """
    if not _runtime_crash_trigger(res):
        return res
    ok, probe_err = _runtime_probe(runtime, tc)
    if ok:
        return res
    return ExecResult(False, STATUS_INFRA_ERROR, "", f"[{runtime} runtime failed to start; probe stderr] {probe_err}", res.seconds)


def _dotnet_env(tmp_dir: Optional[str]) -> dict:
    return scrub_env(tmp_dir=tmp_dir, extra_set={
        "DOTNET_CLI_TELEMETRY_OPTOUT": "1", "DOTNET_NOLOGO": "1", "DOTNET_SKIP_FIRST_TIME_EXPERIENCE": "1",
        "DOTNET_CLI_USE_MSBUILD_SERVER": "0", "MSBUILDDISABLENODEREUSE": "1", "DOTNET_GENERATE_ASPNET_CERTIFICATE": "false",
        "DOTNET_MULTILEVEL_LOOKUP": "0",
        **_MANAGED_GC_ENV,
    })


_EMPTY_PROJECT = "<Project />\n"
_TEMPLATE_OWN_NAMES = frozenset({"app.csproj", "Program.cs", "obj", "bin", "nuget-empty", "Directory.Build.props",
                                 "Directory.Build.targets"})


def cs_template_dir(tfm: str) -> Path:
    """Per-user (not shared-temp) location of the C# template."""
    base = os.environ.get("ORRERY_MULTILANG_CACHE_DIR") or os.environ.get("LOCALAPPDATA") or str(Path.home() / ".cache")
    return Path(base) / "orrery" / "multilang" / f"cs_template_{tfm}"


def _is_junction(p: Path) -> bool:
    """Directory junctions are distinct from symlinks on Windows, including on Python before 3.12."""
    if os.name != "nt":
        return False
    import stat
    try:
        return bool(p.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT) and not p.is_symlink()
    except FileNotFoundError:
        return False


def _remove_without_following(p: Path) -> None:
    if p.is_symlink():
        p.unlink()
    elif _is_junction(p):
        p.rmdir()
    elif p.is_dir():
        shutil.rmtree(p)
    elif p.exists():
        p.unlink()


def prepare_template_dir(d: Path, tfm: str) -> None:
    """Restore starts with fresh project files and an empty local package source.

    Replace linked roots and foreign trees. Unlink even recognized files before writing them so another
    name for an old file cannot observe an in-place rewrite. Preserve an existing scratch directory's mode.
    """
    if d.is_symlink() or _is_junction(d) or (d.exists() and (
            not d.is_dir() or any(e.name not in _TEMPLATE_OWN_NAMES for e in d.iterdir()))):
        _remove_without_following(d)
    d.mkdir(parents=True, exist_ok=True)
    for child in list(d.iterdir()):
        _remove_without_following(child)
    (d / "app.csproj").write_text(_CSPROJ.format(tfm=tfm), encoding="utf-8")
    (d / "Program.cs").write_text("class P { static void Main() {} }\n", encoding="utf-8")
    (d / "nuget-empty").mkdir()  # the empty local restore source named by the csproj
    (d / "Directory.Build.props").write_text(_EMPTY_PROJECT, encoding="utf-8")
    (d / "Directory.Build.targets").write_text(_EMPTY_PROJECT, encoding="utf-8")


_CS_RESTORE_ATTEMPTS = 3
_CS_RESTORE_BACKOFF_S = 2.0
_CS_ERROR_COOLDOWN_S = 60.0
_CS_ERR_RETRY_AT: Optional[float] = None  # monotonic time after which a transient restore failure is retried


def ensure_cs_template() -> tuple:
    """Restore the C# template once; returns (path or None, error or None).

    The module-wide ``_CS_LOCK`` is held for the whole restore (up to ``_CS_RESTORE_ATTEMPTS`` x 300 s plus backoff), and
    again after every cooldown, so every C# worker waits behind it; that is accepted because a concurrent restore of the
    same template directory would corrupt it.

    A missing toolchain is cached for the life of the process.  A failed restore is retried (``_CS_RESTORE_ATTEMPTS``
    tries with backoff) and, if it still fails, re-attempted by a later call once ``_CS_ERROR_COOLDOWN_S`` has passed,
    so one transient failure cannot skip every C# sample of a long eval.
    """
    global _CS_TEMPLATE, _CS_TEMPLATE_ERR, _CS_ERR_RETRY_AT
    with _CS_LOCK:
        if _CS_TEMPLATE is not None:
            return _CS_TEMPLATE, None
        if _CS_TEMPLATE_ERR is not None and (_CS_ERR_RETRY_AT is None or time.monotonic() < _CS_ERR_RETRY_AT):
            return None, _CS_TEMPLATE_ERR
        tc = detect_toolchains()["cs"]
        if not tc.available:
            _CS_TEMPLATE_ERR, _CS_ERR_RETRY_AT = tc.version, None
            return None, _CS_TEMPLATE_ERR
        d = cs_template_dir(tc.extra["tfm"])
        err = ""
        for attempt in range(max(1, _CS_RESTORE_ATTEMPTS)):
            if attempt:
                time.sleep(_CS_RESTORE_BACKOFF_S * attempt)
            # POSIX: the restore too runs through the launcher, so it works in a fresh scratch directory and the result is
            # copied into the evaluator-private template afterwards; elsewhere it works in the template directory itself
            w = Path(sample_scratch("orrery-restore-") or d)
            try:
                prepare_template_dir(w, tc.extra["tfm"])
            except OSError as exc:
                err = f"cannot prepare template dir {w}: {exc}"
                continue
            out = run_process([tc.exe, "restore", "app.csproj", "-nologo"], cwd=str(w), env=_dotnet_env(str(w)),
                              timeout=300, managed_runtime=True)
            if out.returncode == 0 and (w / "obj" / "project.assets.json").is_file():
                (w / "Program.cs").unlink()
                if w != d:
                    shutil.rmtree(d, ignore_errors=True)
                    shutil.copytree(w, d)
                    shutil.rmtree(w, ignore_errors=True)
                _CS_TEMPLATE, _CS_TEMPLATE_ERR, _CS_ERR_RETRY_AT = d, None, None
                return d, None
            # redacted before it is cut, so a cut cannot start inside a path (artifact_paths.redacted_tail)
            detail = (redacted_tail(out.stderr, 300, REPO_ROOT) or redacted_tail(out.stdout, 300, REPO_ROOT)
                      or redacted_tail(out.launch_error, 300, REPO_ROOT))
            if os.environ.get("ORRERY_CI_RAW_DIAG") == "1" and os.environ.get("GITHUB_ACTIONS") == "true":
                # CI only (set by the workflow): the redaction hides the cause; the raw part is still redacted before it is cut
                detail = (f"{detail} | RAW rc={out.returncode} stderr={redacted_tail(out.stderr, 1500, REPO_ROOT)!r} "
                          f"stdout={redacted_tail(out.stdout, 500, REPO_ROOT)!r}")
            err = f"dotnet restore failed: {detail}"
        _CS_TEMPLATE_ERR = err
        _CS_ERR_RETRY_AT = time.monotonic() + _CS_ERROR_COOLDOWN_S
        return None, err


# --------------------------------------------------------------------------------------------------
# Per-language executors
# --------------------------------------------------------------------------------------------------
def _write(path: Path, text: str) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def _launch_failure(out: ProcOutcome, secs: float) -> ExecResult:
    """Grade a ``launch_error`` outcome.

    The isolation backend's per-sample hostile-output sentinel (``wire.UNTRUSTED_FLAG``: forged, unauthenticated or
    malformed guest result, or a job that could not be stopped) is caused by the sample, so it is a failure that stays in
    the rate and out of the infrastructure streak.  Every other launch error means the harness could not start the job.
    """
    from orrery.exec_isolation import wire
    if out.launch_error == wire.UNTRUSTED_FLAG:
        return ExecResult(False, STATUS_FAIL, "", f"[sandbox: {wire.UNTRUSTED_FLAG}]", secs)
    return ExecResult(False, STATUS_INFRA_ERROR, "", out.launch_error, secs)


def _finish(compile_out: Optional[ProcOutcome], run_out: Optional[ProcOutcome], total_start: float) -> ExecResult:
    secs = time.monotonic() - total_start
    if compile_out is not None:
        if compile_out.launch_error:
            return _launch_failure(compile_out, secs)
        if compile_out.timed_out:
            return ExecResult(False, STATUS_TIMEOUT, compile_out.stdout, "[compile timeout] " + compile_out.stderr, secs)
        if compile_out.oom_killed:  # the sample's build exceeded its memory allowance: its failure, not the harness's
            return ExecResult(False, STATUS_FAIL, compile_out.stdout, MEMORY_LIMIT_REASON + compile_out.stderr, secs)
        if compile_out.returncode != 0:
            return ExecResult(False, STATUS_COMPILE_ERROR, compile_out.stdout, compile_out.stderr, secs)
    if run_out is None:
        raise ValueError("missing execution outcome")
    if run_out.launch_error:
        return _launch_failure(run_out, secs)
    if run_out.oom_killed:
        return ExecResult(False, STATUS_FAIL, run_out.stdout, MEMORY_LIMIT_REASON + run_out.stderr, secs)
    if run_out.timed_out:
        return ExecResult(False, STATUS_TIMEOUT, run_out.stdout, run_out.stderr, secs)
    if run_out.truncated:
        return ExecResult(False, STATUS_FAIL, run_out.stdout, run_out.stderr, secs)
    token = _COMPLETION_TOKEN.get()
    lines = run_out.stdout.splitlines()
    ok = run_out.returncode == 0 and token is not None and bool(lines) and lines[-1] == token
    # the PowerShell suite's Assert-Equal writes this marker before it exits; if the exit ever did not end the script the
    # appended completion token would still print, so the marker alone fails the run (a sample can only use it to fail itself)
    if ok and _SUITE_FAIL_MARKER in run_out.stderr:
        ok = False
    return ExecResult(ok, STATUS_PASS if ok else STATUS_FAIL, run_out.stdout, run_out.stderr, secs)


def _compile_then_run(compile_argv: list, run_argv: list, work: str, env: dict, run_timeout: float,
                      compile_timeout: float, tail: int, managed_runtime: bool = False) -> ExecResult:
    t0 = time.monotonic()
    c = run_process(compile_argv, cwd=work, env=env, timeout=compile_timeout, tail=tail, managed_runtime=managed_runtime)
    if c.launch_error or c.timed_out or c.returncode != 0:
        return _finish(c, None, t0)
    r = run_process(run_argv, cwd=work, env=env, timeout=run_timeout, tail=tail, managed_runtime=managed_runtime)
    return _finish(c, r, t0)


def _run_only(argv: list, work: str, env: dict, run_timeout: float, tail: int, managed_runtime: bool = False) -> ExecResult:
    t0 = time.monotonic()
    r = run_process(argv, cwd=work, env=env, timeout=run_timeout, tail=tail, managed_runtime=managed_runtime)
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
    return _run_only([tc["js"].exe, *_node_flags(tc["js"]), str(f)], work, scrub_env(tmp_dir=work), rt, tail)


def _exec_ts(src, work, tc, rt, ct, tail):
    f = Path(work, "main.ts"); _write(f, src)
    return _run_only([tc["ts"].exe, *_node_flags(tc["ts"]), "--experimental-strip-types", "--no-warnings", str(f)], work,
                     scrub_env(tmp_dir=work), rt, tail)


def _exec_py(src, work, tc, rt, ct, tail):
    f = Path(work, "main.py"); _write(f, src)
    return _run_only([tc["py"].exe, "-I", "-B", str(f)], work, scrub_env(tmp_dir=work), rt, tail)


def _exec_lua(src, work, tc, rt, ct, tail):
    f = Path(work, "main.lua"); _write(f, src)
    return _run_only([tc["lua"].exe, str(f)], work, scrub_env(tmp_dir=work, extra_allow=_LUA_ENV_ALLOW), rt, tail)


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


def _ps1_env(work: str) -> dict:
    return scrub_env(tmp_dir=work, extra_set={"POWERSHELL_TELEMETRY_OPTOUT": "1", "DOTNET_CLI_TELEMETRY_OPTOUT": "1",
                                             "POWERSHELL_UPDATECHECK": "Off", **_MANAGED_GC_ENV})


_PWSH_CRASH_BANNER = "An error has occurred that was not properly handled"


def is_pwsh_crash_banner_fail(res: "ExecResult") -> bool:
    """A scored fail whose stderr carried pwsh's crash banner: informational only (it is still the sample's fail)."""
    return res.status == STATUS_FAIL and _PWSH_CRASH_BANNER in (res.stderr_tail or "")


def _exec_ps1(src, work, tc, rt, ct, tail):
    f = Path(work, "main.ps1")
    with open(f, "w", encoding="utf-8-sig", newline="\r\n") as fh:  # BOM so non-ASCII literals parse as UTF-8
        fh.write(src)
    argv = [tc["ps1"].exe, "-NoProfile", "-NonInteractive", "-File", str(f)]
    # ONE attempt only: a sample can print the crash banner itself, so re-running on the banner would hand a nondeterministic
    # sample extra tries (pass@k amplification) and extra wall-clock budget.  A real pwsh crash prints no completion token, so
    # it is judged a fail unless the harness-written probe shows the runtime itself is broken (then infra_error).
    res = _run_only(argv, work, _ps1_env(work), rt, tail, managed_runtime=True)
    if not res.passed and _PWSH_CRASH_BANNER in (res.stdout_tail or "") + (res.stderr_tail or ""):
        # pwsh itself sometimes dies with this banner and exits 0 (CI run 150506440985).  No completion token was printed, so
        # it can never pass; a sample can print the banner too, so the text alone is no evidence of an infrastructure fault:
        # the harness-written probe decides, as for the other runtime-crash markers.
        ok, probe_err = _runtime_probe("pwsh", tc["ps1"])
        if not ok:
            return ExecResult(False, STATUS_INFRA_ERROR, "", f"[pwsh runtime failed; probe stderr] {probe_err}", res.seconds)
    return _as_infra_if_runtime_crash(res, "pwsh", tc["ps1"])


def _exec_php(src, work, tc, rt, ct, tail):
    f = Path(work, "main.php"); _write(f, src)
    return _run_only([tc["php"].exe, "-d", "zend.assertions=1", "-d", "assert.exception=1", str(f)],
                     work, scrub_env(tmp_dir=work), rt, tail)


def _exec_rb(src, work, tc, rt, ct, tail):
    f = Path(work, "main.rb"); _write(f, src)
    return _run_only([tc["rb"].exe, str(f)], work, scrub_env(tmp_dir=work), rt, tail)


def _exec_java(src, work, tc, rt, ct, tail):
    cls = java_main_class(src)
    f = Path(work, cls + ".java"); _write(f, src)
    env = scrub_env(tmp_dir=work)
    jar = tc["java"].extra["jar"]
    return _compile_then_run([tc["java"].exe, "-cp", jar, f.name],
                             [tc["java"].extra["java"], "-ea", "-cp", work + os.pathsep + jar, cls],
                             work, env, rt, ct, tail)


def _exec_go(src, work, tc, rt, ct, tail):
    _write(Path(work, "go.mod"), "module sample\n\ngo 1.20\n")
    _write(Path(work, "main_test.go"), src)
    env = scrub_env(tmp_dir=work, extra_set={"GOFLAGS": "-mod=readonly", "GOPROXY": "off", "GOSUMDB": "off", "GOTOOLCHAIN": "local", "GOCACHE": os.path.join(work, ".gocache"), "GOPATH": os.path.join(work, ".gopath")})
    out = _exe(work, "tests")
    # The empty per-sample GOCACHE rebuilds the standard library inside the compile phase.
    return _compile_then_run([tc["go"].exe, "test", "-mod=readonly", "-c", "-o", out, "."], [out],
                             work, env, rt, max(ct, _GO_MIN_COMPILE_TIMEOUT), tail)


def _exec_cs(src, work, tc, rt, ct, tail):
    template, err = ensure_cs_template()
    if template is None:
        reason = err or "dotnet template unavailable"
        # Only an absent toolchain is "skipped".  A present dotnet whose restore failed (e.g. the runtime cannot start
        # under the address-space cap) is a harness fault, reported as such.
        if reason.startswith(("dotnet restore failed", "cannot prepare template dir")):
            return ExecResult(False, STATUS_INFRA_ERROR, "", reason, 0.0)
        return ExecResult(False, STATUS_SKIPPED, "", reason, 0.0)
    shutil.copy2(template / "app.csproj", Path(work, "app.csproj"))
    shutil.copytree(template / "obj", Path(work, "obj"))
    _write(Path(work, "Directory.Build.props"), _EMPTY_PROJECT)
    _write(Path(work, "Directory.Build.targets"), _EMPTY_PROJECT)
    _write(Path(work, "Program.cs"), src)
    env = _dotnet_env(work)
    dn = tc["cs"].exe
    build = [dn, "build", "app.csproj", "--no-restore", "-c", "Debug", "-nologo", "-v", "q", "-nodeReuse:false",
             "-p:UseSharedCompilation=false", "-o", os.path.join(work, "out")]
    return _as_infra_if_runtime_crash(
        _compile_then_run(build, [dn, os.path.join(work, "out", "app.dll")], work, env, rt, ct, tail,
                          managed_runtime=True), "dotnet", tc["cs"])


_EXECUTORS: dict = {
    "cpp": _exec_cpp, "c": _exec_c, "cs": _exec_cs, "js": _exec_js, "ts": _exec_ts, "rs": _exec_rs,
    "sh": _exec_sh, "ps1": _exec_ps1, "lua": _exec_lua, "py": _exec_py, "java": _exec_java, "go": _exec_go,
    "php": _exec_php, "rb": _exec_rb,
}


def toolchain_status(lang: str, *, allow_unsandboxed_exec: bool = False) -> Toolchain:
    return execution_toolchains(allow_unsandboxed_exec=allow_unsandboxed_exec)[normalize_lang(lang)]


def execution_toolchains(*, allow_unsandboxed_exec: bool = False) -> dict[str, Toolchain]:
    """Discover toolchains in the selected execution environment. With no isolation backend, the host's compilers are probed (they are
    SPAWNED) only when the caller has the explicit unsandboxed permission; otherwise every language is reported as not probed."""
    adapter = selected_execution_backend()
    if adapter is None:
        if not allow_unsandboxed_exec:
            return {lang: Toolchain(False, "not probed: no isolation backend is selected and unsandboxed execution is not allowed", None, {})
                    for lang in LANGS}
        return detect_toolchains()
    languages = backend_capabilities(adapter)["languages"]
    out = {lang: Toolchain(lang in languages, languages.get(lang, "backend toolchain unavailable"), None, {})
           for lang in LANGS}
    # The backend guest harness runs Java as class Main with no classpath, which cannot host MultiPL-E rows (class Problem,
    # org.javatuples).  Scoring them would report a silent ~0% model result, so Java is unavailable until the backend
    # (orrery/exec_isolation/langspec.py) carries the class detection and the pinned javatuples jar.
    out["java"] = Toolchain(False, "isolation backend Java harness lacks Problem class/javatuples support", None, {})
    return out


_LUA_UNIT_EXIT_RE = re.compile(r"os\.exit\(\s*(?P<run>lu\.LuaUnit\.run\(\s*\))\s*\)\s*;?\s*$")
_RUBY_TEST_UNIT_RE = re.compile(r"""^\s*require\s*\(?\s*['"]test/unit['"]""", re.MULTILINE)


def append_completion_token(lang: str, source: str, token: str) -> str:
    """Print a fresh marker only after the trusted appended assertions complete.

    The marker is part of the program the sample itself runs, so sample code can read it (for example its own
    script file) and forge a pass, in every execution mode: an isolation backend hides the marker from the host
    process only, not from the sandboxed program.  This detects early termination and accidental output, not an
    adversarial candidate.

    Lua (luaunit) and Ruby (test/unit) test files end in ``os.exit(...)`` or run at process exit, so a plain
    trailing print would never be the last output line; those endings are rewritten to print the marker only
    when the framework reports success.
    """
    if lang == "php" and source.rstrip().endswith("?>"):
        source = source.rstrip()[:-2]
    statements = {
        "py": f"print({token!r})", "js": f"console.log('{token}');",
        "ts": f"console.log('{token}');", "lua": f"print('{token}')",
        "sh": f"printf '%s\\n' '{token}'", "ps1": f"[Console]::WriteLine('{token}')",
        "rb": f"puts '{token}'", "php": f'echo "{token}\\n";',
    }
    if lang == "lua":
        wrapped, count = _LUA_UNIT_EXIT_RE.subn(
            lambda m: (f"local __orrery_rc = {m['run']}; if __orrery_rc == 0 then print('{token}') end; "
                       "os.exit(__orrery_rc)\n"), source, count=1)
        if count:
            return wrapped
    if lang == "rb" and _RUBY_TEST_UNIT_RE.search(source):
        # test/unit would run its own summary at exit, after any marker printed here: run it explicitly instead.
        return (source + "\nTest::Unit::AutoRunner.need_auto_run = false\n"
                "__orrery_ok = Test::Unit::AutoRunner.run\n"
                f"puts '{token}' if __orrery_ok\n"
                "exit(__orrery_ok ? 0 : 1)\n")
    if lang in statements:
        # set -e preserves the last shell assertion's failure instead of masking it.
        prefix = "set -e\n" if lang == "sh" else ""
        return prefix + source + "\n" + statements[lang] + "\n"
    if lang == "go":
        # testing.M.Run prints its own summary before returning. This final marker
        # is emitted by TestMain after the entire test set has returned successfully.
        imports = '\nimport orreryfmt "fmt"\nimport orreryos "os"\nimport orrerytesting "testing"\n'
        source, count = re.subn(r"(?m)^(package\s+\w+[^\n]*\n)", lambda m: m[1] + imports, source, count=1)
        if count != 1 or re.search(r"\bfunc\s+TestMain\s*\(", source):
            raise ValueError("Go harness requires a package and no existing TestMain")
        return source + f'\nfunc TestMain(m *orrerytesting.M) {{ code := m.Run(); if code == 0 {{ orreryfmt.Println("{token}") }}; orreryos.Exit(code) }}\n'
    statement = {"cpp": f'std::puts("{token}");', "c": f'puts("{token}");',
                 "rs": f'println!("{token}");', "java": f'System.out.println("{token}");',
                 "cs": f'System.Console.WriteLine("{token}");'}[lang]
    if lang == "cpp":
        source = "#include <cstdio>\n" + source
    elif lang == "c":
        source = "#include <stdio.h>\n" + source
    # MultiPL-E main is the final function (Java/C# additionally close its class).
    closing = r"(\}\s*\}\s*)$" if lang in {"java", "cs"} else r"(\}\s*)$"
    match = re.search(closing, source)
    if match is None:
        # Preserve syntax errors so the compiler reports them as compile_error.
        return source
    before, after = source[:match.start()], source[match.start():]
    # A normal main return is replaced at the end, after all preceding assertions.
    before = re.sub(r"\breturn\s+0\s*;\s*$", "", before)
    return before + "\n" + statement + "\n" + after


_REUSE_CACHE: dict = {}


def _live_session_reuses_vm() -> Optional[bool]:
    """``trusted_input_batching`` of the live Windows Sandbox session, or None when no session exists yet.

    The session caches the config it was built with, and ``set_session`` can install any config, so the session is the
    authority on whether it reuses VMs; the file on disk is only the fallback before the first session.  (The WSL
    session has no VM-reuse option.)  The module is looked up in ``sys.modules`` so nothing heavy is imported.
    """
    wsb = sys.modules.get("orrery.exec_isolation.wsb")
    session = getattr(wsb, "_SESSION", None)
    if session is None:
        return None
    flag = getattr(getattr(session, "cfg", None), "trusted_input_batching", None)
    return None if flag is None else bool(flag)


def _config_reuses_vm() -> bool:
    """The on-disk isolation config's ``trusted_input_batching``, re-parsed only when the file changes."""
    from orrery.exec_isolation.config import config_path, load_config
    path = config_path()
    try:
        st = os.stat(path)
        stamp = (str(path), st.st_mtime_ns, st.st_size)
    except OSError:
        stamp = (str(path), None, None)
    if _REUSE_CACHE.get("stamp") != stamp:
        try:
            _REUSE_CACHE["value"] = bool(load_config(path).wsb.trusted_input_batching)
        except ExecutionRefused:
            _REUSE_CACHE["value"] = False  # no readable config: the backend itself refuses the job
        _REUSE_CACHE["stamp"] = stamp
    return _REUSE_CACHE["value"]


def _backend_reuses_vm() -> bool:
    """True when the backend that will run the job lets a VM serve several jobs (``trusted_input_batching``)."""
    live = _live_session_reuses_vm()
    return live if live is not None else _config_reuses_vm()


def run_program(lang: str, source: str, *, timeout: float = DEFAULT_RUN_TIMEOUT,
                compile_timeout: float = DEFAULT_COMPILE_TIMEOUT, output_tail: int = DEFAULT_OUTPUT_TAIL,
                allow_unsandboxed_exec: bool = False, trusted_input: bool = False) -> ExecResult:
    """Compile (if needed) and run ``source``; returns ``ExecResult(passed, status, stdout_tail, stderr_tail, seconds)``.

    ``trusted_input`` declares that ``source`` is canonical / negative-control text written by the repo, never model
    output and never an external completions file (those are model input too).  With an isolation backend whose config
    enables VM reuse (``trusted_input_batching``), untrusted input is refused: a job in a reused VM can tamper with later
    jobs.  Refusals that no retry can change raise ``ConfigurationRefused``; a backend that overruns the wall limit
    raises ``BackendWallExceeded``.
    """
    try:
        execution_backend = require_execution_permission(allow_unsandboxed_exec)
    except ExecutionRefused as exc:
        raise ConfigurationRefused(str(exc)) from None
    if execution_backend is not None and not trusted_input and _backend_reuses_vm():
        raise ConfigurationRefused("exec isolation: trusted_input_batching is enabled, so only trusted input may run; "
                               "model-generated samples need a fresh VM per job")
    if timeout <= 0 or compile_timeout <= 0 or not math.isfinite(timeout + compile_timeout):
        raise ValueError("run and compile timeouts must have a finite, positive wall budget")
    lang = normalize_lang(lang)
    tc = None
    if execution_backend is None:
        tc = detect_toolchains()
        if not tc[lang].available:
            return ExecResult(False, STATUS_SKIPPED, "", tc[lang].version, 0.0)
    token = "ORRERY_COMPLETE_" + secrets.token_hex(24)
    # Retain a preceding byte even with CRLF so truncation cannot synthesize a line boundary.
    output_tail = max(output_tail, len(token) + 3)
    source = append_completion_token(lang, source, token)
    work = (sample_scratch(f"orrery_ml_{lang}_") if lang in ("cs", "ps1") else None) or tempfile.mkdtemp(prefix=f"orrery_ml_{lang}_")
    context_token = _COMPLETION_TOKEN.set(token)
    try:
        if execution_backend is not None:
            warm_up = getattr(execution_backend, "warm_up", None)
            if callable(warm_up):  # boot or restart a VM before the wall clock starts, never inside a sample's budget
                try:
                    warm_up()
                except ExecutionRefused:
                    raise
                except Exception:
                    raise ExecutionRefused("isolation backend could not be prepared") from None
            started = time.monotonic()
            output_limit = output_tail
            wall_limit = float(timeout + compile_timeout)
            limits = {"max_stdout_bytes": output_limit, "max_stderr_bytes": output_limit,
                      "wall_time_s": wall_limit}
            try:
                outcomes = execution_backend(kind="multilang", lang=lang, source=source, workdir=work,
                                             env=scrub_env(tmp_dir=work), timeout=timeout,
                                             compile_timeout=compile_timeout, output_tail=output_tail, limits=limits,
                                             outcome_type=ProcOutcome)
            except ExecutionRefused:
                raise  # carries the backend's own reason, e.g. "language 'ps1' needs windows-sandbox"
            except Exception:
                raise ExecutionRefused("isolation backend execution failed") from None
            elapsed = time.monotonic() - started
            if elapsed > wall_limit + _BACKEND_OVERHEAD_S:
                raise BackendWallExceeded("isolation backend exceeded the wall time limit", elapsed)
            if not isinstance(outcomes, tuple) or len(outcomes) != 2:
                raise ExecutionRefused("isolation backend returned invalid process outcomes")
            normalized_outcomes = []
            for outcome in outcomes:
                if outcome is not None and (not isinstance(outcome, ProcOutcome)
                                            or not isinstance(outcome.stdout, (str, bytes))
                                            or not isinstance(outcome.stderr, (str, bytes))
                                            or (outcome.returncode is not None and type(outcome.returncode) is not int)
                                            or type(outcome.timed_out) is not bool
                                            or type(outcome.truncated) is not bool
                                            or (outcome.launch_error is not None and not isinstance(outcome.launch_error, (str, bytes)))):
                    raise ExecutionRefused("isolation backend returned invalid process outcomes")
                if outcome is not None:
                    outcome = outcome._replace(
                        stdout=bounded_backend_text(outcome.stdout, output_limit),
                        stderr=bounded_backend_text(outcome.stderr, output_limit),
                        launch_error=None if outcome.launch_error is None else bounded_backend_text(outcome.launch_error, output_limit))
                normalized_outcomes.append(outcome)
            outcomes = tuple(normalized_outcomes)
            if outcomes == (None, None):
                raise ExecutionRefused("isolation backend returned no process outcome")
            if outcomes[1] is None and not (outcomes[0].launch_error or outcomes[0].timed_out
                                             or outcomes[0].returncode != 0):
                raise ExecutionRefused("isolation backend returned no execution outcome")
            return _finish(outcomes[0], outcomes[1], started)
        return _EXECUTORS[lang](source, work, tc, timeout, compile_timeout, output_tail)
    finally:
        _COMPLETION_TOKEN.reset(context_token)
        shutil.rmtree(work, ignore_errors=True)
        if os.path.isdir(work):  # a straggler may still hold a handle; retry once
            time.sleep(0.5)
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    for name, t in detect_toolchains().items():
        print(f"{name:5s} {'OK ' if t.available else 'MISS'} {t.version}")
