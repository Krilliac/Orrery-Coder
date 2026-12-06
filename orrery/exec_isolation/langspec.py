"""Turns an adapter request (``kind='tooluse'`` or ``'multilang'``) into a guest job spec for the Windows or Linux guest.

The command lines mirror the native ones in ``tooluse/sandbox.py`` and ``eval/multilang/executors.py`` so that results are
comparable with the natively generated ground truth. The host's own environment, paths and PATH are never forwarded:
the guest environment is rebuilt from the mapped toolchains. Anything the guest cannot run raises ``ExecutionRefused``
with a message naming the backend that could ("needs windows-sandbox"); nothing is ever run natively.
"""
from __future__ import annotations

import base64
import math
import re
from dataclasses import dataclass, field

from orrery.execution_guard import ExecutionRefused
from .config import GUEST_SANDBOX, Toolchain, WsbConfig
from .wire import MAX_RESULT_JSON

SHELLS = ("bash", "pwsh", "cmd")
NEEDS_WINDOWS_LANGS = frozenset({"ps1", "cs"})
WIN_LANG_REQUIREMENTS: dict[str, tuple[tuple[str, str], ...]] = {
    "cpp": (("mingw", "g++"),), "c": (("mingw", "gcc"),), "rs": (("rust", "rustc"),), "js": (("node", "node"),),
    "ts": (("node", "node"),), "py": (("python", "python"),), "sh": (("git", "bash"),), "ps1": (("pwsh", "pwsh"),),
    "lua": (("lua", "lua"),), "php": (("php", "php"),), "rb": (("ruby", "ruby"),),
    "java": (("java", "javac"), ("java", "java")), "go": (("go", "go"),), "cs": (("dotnet", "dotnet"),),
}
LINUX_LANGS = frozenset({"cpp", "c", "rs", "js", "ts", "sh", "lua", "py", "php", "rb", "java", "go"})
_CSPROJ = """<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <OutputType>Exe</OutputType>
    <TargetFramework>{tfm}</TargetFramework>
    <Nullable>disable</Nullable>
    <ImplicitUsings>disable</ImplicitUsings>
    <UseAppHost>false</UseAppHost>
    <InvariantGlobalization>true</InvariantGlobalization>
    <AssemblyName>app</AssemblyName>
    <TreatWarningsAsErrors>false</TreatWarningsAsErrors>
    <NoWarn>$(NoWarn);CS0168;CS0219;CS8981;CS1998;CS0162;CS0105</NoWarn>
  </PropertyGroup>
</Project>
"""
_EMPTY_PROJECT = "<Project />\n"
MAX_TIMEOUT = 3600.0
# A guest's result.json carries every step's stdout and stderr as base64 (4/3 of the bytes), and the host refuses a result larger than
# ``MAX_RESULT_JSON``. The most steps a job has is 3 (dotnet restore, build, run); 4 leaves room. The output limits are therefore bounded so that
# the worst case still fits, instead of letting a large limit turn into a refused (untrusted) result of an honest program. Ceiling: an equal
# stdout and stderr limit above 91962 bytes (about 92 KB) is refused for the whole eval (``_limits`` raises), it does not fail one sample.
# The defaults (4000 / 1500 bytes in the executors and the protocol) are far below it.
MAX_JOB_STEPS = 4
RESULT_JSON_OVERHEAD = 64 << 10  # keys, labels, exit codes, error text


def result_json_bound(out: int, err: int) -> int:
    """Upper bound of the result JSON of a job whose every step may print ``out`` stdout and ``err`` stderr bytes."""
    return MAX_JOB_STEPS * ((4 * (out + err) + 2) // 3 + 2 * 8 + 512) + RESULT_JSON_OVERHEAD


@dataclass
class Plan:
    """A guest job spec plus what the host needs to interpret the answer."""
    spec: dict
    steps: list[dict]
    send_tree: bool
    return_tree: bool
    wall_s: float


def _limits(request: dict) -> tuple[int, int, float]:
    limits = request.get("limits")
    if not isinstance(limits, dict):
        raise ExecutionRefused("request has no limits")
    out, err, wall = limits.get("max_stdout_bytes"), limits.get("max_stderr_bytes"), limits.get("wall_time_s")
    if type(out) is not int or type(err) is not int or not 1 <= out <= 4 << 20 or not 1 <= err <= 4 << 20:
        raise ExecutionRefused("request output limits are invalid")
    if result_json_bound(out, err) > MAX_RESULT_JSON:
        raise ExecutionRefused("request output limits are too large for the result transfer cap (%d bytes of base64 JSON)" % MAX_RESULT_JSON)
    if isinstance(wall, bool) or not isinstance(wall, (int, float)) or not math.isfinite(wall) or not 0 < wall <= MAX_TIMEOUT:
        raise ExecutionRefused("request wall limit is invalid")
    return out, err, float(wall)


def _positive(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 < value <= MAX_TIMEOUT:
        raise ExecutionRefused(f"{name} must be a finite positive number")
    return float(value)


def margin(total_s: float) -> float:
    """Time reserved inside the host's wall budget for transfer, polling and the kill of the guest process tree. The host
    refuses an adapter that overruns ``wall_time_s``, so the guest's own deadline must end earlier."""
    return min(2.0, 0.25 * total_s)


def run_timeout(run_t: float, wall: float, compile_total: float) -> float:
    """The run step's guest deadline: the requested ``run_t``, shortened only as far as the host's wall budget needs. The wall budget has
    to cover the compile steps, the run step and ``margin(wall)``. When it has room the run keeps ``run_t``. When it does not, the shortfall
    is shared in proportion: the run gets ``run_t * (wall - margin) / (compile_total + run_t)``. (Subtracting the margin from ``run_t``
    itself turned a 2 s run in a 40 s budget into 0.1 s, and subtracting the compile steps' full LIMITS from the budget gave a compiled
    job whose caller sets ``wall = timeout + compile_timeout`` exactly 0.1 s however long ``timeout`` was.)

    Known limit: a compile that really uses its whole timeout, followed by a run that uses its whole (shortened) timeout, can still
    overrun ``wall - margin``; the adapter's own wall deadline then fails that sample as a timeout. A compile normally ends far below
    its limit, which is why the limit is not reserved in full."""
    available = wall - margin(wall)
    if compile_total + run_t <= available:
        return run_t
    return max(0.1, run_t * available / (compile_total + run_t))


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _str_env(env: object) -> dict[str, str]:
    if not isinstance(env, dict) or not all(type(k) is str and type(v) is str and k and "\x00" not in k + v and "=" not in k
                                            for k, v in env.items()) or len(env) > 64:
        raise ExecutionRefused("request environment is invalid")
    return dict(env)


# ------------------------------------------------------------------------------------------------ Windows guest
def win(*parts: str) -> str:
    return GUEST_SANDBOX + "".join("\\" + p for p in parts)


def win_tc(cfg: WsbConfig, name: str) -> Toolchain:
    tc = cfg.toolchains.get(name)
    if tc is None or not tc.host_path.is_dir():
        raise ExecutionRefused(f"toolchain {name!r} is not configured for windows-sandbox")
    return tc


def win_dir(cfg: WsbConfig, name: str, sub: str = "") -> str:
    root = win_tc(cfg, name).guest_root()
    return root + ("\\" + sub.replace("/", "\\") if sub else "")


def win_capabilities(cfg: WsbConfig) -> dict:
    languages: dict[str, str] = {}
    for lang, requirements in WIN_LANG_REQUIREMENTS.items():
        ok = True
        for name, key in requirements:
            tc = cfg.toolchains.get(name)
            ok = ok and tc is not None and tc.host_path.is_dir() and key in tc.exes and tc.host_exe_exists(key)
        tc_dotnet = cfg.toolchains.get("dotnet")
        if lang == "cs" and (tc_dotnet is None or not tc_dotnet.tfm):
            ok = False
        if ok:
            tc = cfg.toolchains[requirements[0][0]]
            languages[lang] = (tc.version or f"mapped toolchain {tc.name}")[:200]
    shells = {"cmd": "Windows cmd (guest)"}
    for shell, (name, key) in {"bash": ("git", "bash"), "pwsh": ("pwsh", "pwsh")}.items():
        tc = cfg.toolchains.get(name)
        if tc is not None and tc.host_path.is_dir() and tc.host_exe_exists(key):
            shells[shell] = (tc.version or f"mapped toolchain {name}")[:200]
    return {"languages": languages, "shells": shells}


def _win_system_path() -> list[str]:
    return ["{SystemRoot}\\System32", "{SystemRoot}"]


def _win_toolchain_env(cfg: WsbConfig, names: list[str]) -> dict[str, str]:
    env: dict[str, str] = {}
    for name in names:
        tc = cfg.toolchains.get(name)
        if tc is not None:
            root = tc.guest_root()
            env.update({k: v.replace("{root}", root) for k, v in tc.env.items()})
    return env


def win_tooluse(cfg: WsbConfig, request: dict, job: str) -> Plan:
    shell, script = request.get("shell"), request.get("script")
    if shell not in SHELLS or not isinstance(script, str):
        raise ExecutionRefused("tool-use request has an invalid shell or script")
    timeout = _positive(request.get("timeout_s"), "timeout_s")
    out, err, _wall = _limits(request)
    extra_env = _str_env(request.get("env", {}))
    needs, hide = tuple(request.get("needs", ())), tuple(request.get("hide", ()))
    if not all(isinstance(n, str) for n in needs + hide):
        raise ExecutionRefused("tool-use needs/hide are invalid")
    path: list[str] = []
    files: list[dict] = []
    scripts = win("scripts", "script1")
    scrub: list[str] = []
    if shell == "bash":
        bash = win_tc(cfg, "git").guest_exe("bash")
        path.append(bash.rsplit("\\", 1)[0])
        files.append({"path": "scripts/script1.sh", "b64": _b64(script.encode("utf-8"))})
        posix = (scripts + ".sh").replace("\\", "/")
        scrub = [posix, scripts + ".sh", "/" + posix[0].lower() + posix[2:]]
        argv = [bash, "--noprofile", "--norc", posix]
    elif shell == "pwsh":
        if len(script) > 30000:
            raise ExecutionRefused("script too long for a pwsh command line (max 30000 characters)")
        argv = [win_tc(cfg, "pwsh").guest_exe("pwsh"), "-NoProfile", "-NonInteractive", "-NoLogo", "-Command", script]
    else:
        files.append({"path": "scripts/script1.cmd",
                      "b64": _b64(("@echo off\r\n" + script.replace("\r\n", "\n").replace("\n", "\r\n") + "\r\n").encode("utf-8"))})
        path.append("{SystemRoot}\\System32")
        scrub = [scripts + ".cmd"]
        argv = ["{SystemRoot}\\System32\\cmd.exe", "/d", "/q", "/c", scripts + ".cmd"]
    for need in needs:
        if need == "git":
            path.append(win_dir(cfg, "git", "cmd"))
        elif need == "cxx":
            path.append(win_dir(cfg, "mingw", "bin"))
        elif need == "csharp":
            path.append("{SystemRoot}\\Microsoft.NET\\Framework64\\v4.0.30319")
        else:
            raise ExecutionRefused(f"tool requirement {need!r} is unknown")
    home, tmp = win("home"), win("tmp")
    env = {"HOME": home, "USERPROFILE": home, "TMPDIR": tmp, "TMP": tmp, "TEMP": tmp, "LANG": "C", "LC_ALL": "C", "TZ": "UTC",
           "TERM": "dumb", "NO_COLOR": "1", "ORRERY_SANDBOX": "1", "POWERSHELL_TELEMETRY_OPTOUT": "1",
           "POWERSHELL_UPDATECHECK": "Off", "DOTNET_CLI_TELEMETRY_OPTOUT": "1", "DOTNET_NOLOGO": "1",
           "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": win("home", ".gitconfig"), "GIT_TERMINAL_PROMPT": "0",
           "APPDATA": home, "LOCALAPPDATA": home}
    env.update(extra_env)
    steps = [{"label": "main", "argv": argv, "cwd": "work", "timeout_s": max(0.1, timeout - margin(timeout))}]
    spec = {"proto": 1, "job": job, "kind": "tooluse", "steps": steps, "path": path, "env": env, "hide": list(hide),
            "extra_files": files, "scrub": scrub, "scrub_with": shell, "normalize_crlf": True, "tail": False,
            "return_tree": True, "limits": {"max_stdout_bytes": out, "max_stderr_bytes": err}}
    return Plan(spec, steps, True, True, timeout)


def win_multilang(cfg: WsbConfig, request: dict, job: str) -> Plan:
    lang = request.get("lang")
    source = request.get("source")
    if lang not in WIN_LANG_REQUIREMENTS or not isinstance(source, str):
        raise ExecutionRefused("multilang request has an invalid language or source")
    run_t, compile_t = _positive(request.get("timeout"), "timeout"), _positive(request.get("compile_timeout"), "compile_timeout")
    out, err, wall = _limits(request)
    for name, key in WIN_LANG_REQUIREMENTS[lang]:
        tc = win_tc(cfg, name)
        if key not in tc.exes or not tc.host_exe_exists(key):
            raise ExecutionRefused(f"language {lang!r} needs {name}:{key}, which is not mapped")
    G = win("work")
    mingw_bin = (lambda: win_dir(cfg, "mingw", "bin"))
    text_files: dict[str, bytes] = {}
    path: list[str] = []
    used = [WIN_LANG_REQUIREMENTS[lang][0][0]]
    env_extra: dict[str, str] = {}
    compile_steps: list[list[str]] = []
    compile_timeouts: list[float] = []
    run_argv: list[str]
    src_bytes = source.encode("utf-8")
    if lang == "cpp":
        text_files["main.cpp"] = src_bytes
        gpp = win_tc(cfg, "mingw").guest_exe("g++")
        path.append(mingw_bin())
        compile_steps = [[gpp, "-std=c++17", "-O0", "-o", G + "\\main.exe", G + "\\main.cpp"]]
        run_argv = [G + "\\main.exe"]
    elif lang == "c":
        text_files["main.c"] = src_bytes
        path.append(mingw_bin())
        compile_steps = [[win_tc(cfg, "mingw").guest_exe("gcc"), "-std=c11", "-O0", "-o", G + "\\main.exe", G + "\\main.c", "-lm"]]
        run_argv = [G + "\\main.exe"]
    elif lang == "rs":
        text_files["main.rs"] = src_bytes
        path.append(win_dir(cfg, "rust", "bin"))
        for optional in ("mingw", "msvc", "winsdk"):
            if optional in cfg.toolchains and cfg.toolchains[optional].host_path.is_dir():
                used.append(optional)
                if optional == "mingw":
                    path.append(mingw_bin())
        compile_steps = [[win_tc(cfg, "rust").guest_exe("rustc"), "--edition", "2021", "-A", "warnings", "-o",
                          G + "\\main.exe", G + "\\main.rs"]]
        run_argv = [G + "\\main.exe"]
    elif lang in ("js", "ts"):
        text_files["main." + lang] = src_bytes
        node = win_tc(cfg, "node")
        path.append(node.guest_root())
        run_argv = [node.guest_exe("node")] + (["--experimental-strip-types", "--no-warnings"] if lang == "ts" else []) + [G + "\\main." + lang]
    elif lang == "py":
        text_files["main.py"] = src_bytes
        python = win_tc(cfg, "python")
        run_argv = [python.guest_exe("python"), "-I", "-B", G + "\\main.py"]
    elif lang == "lua":
        text_files["main.lua"] = src_bytes
        run_argv = [win_tc(cfg, "lua").guest_exe("lua"), G + "\\main.lua"]
    elif lang == "sh":
        text_files["main.sh"] = src_bytes
        git = win_tc(cfg, "git")
        path += [win_dir(cfg, "git", "usr/bin"), win_dir(cfg, "git", "bin")]
        env_extra = {"HOME": G, "MSYS2_ARG_CONV_EXCL": "*"}
        run_argv = [git.guest_exe("bash"), "main.sh"]
    elif lang == "ps1":
        text_files["main.ps1"] = b"\xef\xbb\xbf" + source.replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8")
        run_argv = [win_tc(cfg, "pwsh").guest_exe("pwsh"), "-NoProfile", "-NonInteractive", "-File", G + "\\main.ps1"]
        env_extra = {"POWERSHELL_TELEMETRY_OPTOUT": "1", "DOTNET_CLI_TELEMETRY_OPTOUT": "1", "POWERSHELL_UPDATECHECK": "Off"}
    elif lang == "php":
        text_files["main.php"] = src_bytes
        run_argv = [win_tc(cfg, "php").guest_exe("php"), "-d", "zend.assertions=1", "-d", "assert.exception=1", G + "\\main.php"]
    elif lang == "rb":
        text_files["main.rb"] = src_bytes
        run_argv = [win_tc(cfg, "ruby").guest_exe("ruby"), G + "\\main.rb"]
    elif lang == "java":
        text_files["Main.java"] = src_bytes
        java = win_tc(cfg, "java")
        compile_steps = [[java.guest_exe("javac"), "Main.java"]]
        run_argv = [java.guest_exe("java"), "-ea", "-cp", G, "Main"]
    elif lang == "go":
        text_files["go.mod"] = b"module sample\n\ngo 1.20\n"
        text_files["main_test.go"] = src_bytes
        go = win_tc(cfg, "go")
        path.append(win_dir(cfg, "go", "bin"))
        env_extra = {"GOFLAGS": "-mod=readonly", "GOPROXY": "off", "GOSUMDB": "off", "GOTOOLCHAIN": "local",
                     "GOCACHE": G + "\\.gocache", "GOPATH": G + "\\.gopath"}
        compile_steps = [[go.guest_exe("go"), "test", "-mod=readonly", "-c", "-o", G + "\\tests.exe", "."]]
        run_argv = [G + "\\tests.exe"]
    else:  # cs
        dotnet = win_tc(cfg, "dotnet")
        if not dotnet.tfm:
            raise ExecutionRefused("dotnet toolchain needs a tfm (for example net8.0) in the configuration")
        text_files.update({"app.csproj": _CSPROJ.format(tfm=dotnet.tfm).encode(), "Program.cs": src_bytes,
                           "Directory.Build.props": _EMPTY_PROJECT.encode(), "Directory.Build.targets": _EMPTY_PROJECT.encode()})
        path.append(dotnet.guest_root())
        env_extra = {"DOTNET_CLI_TELEMETRY_OPTOUT": "1", "DOTNET_NOLOGO": "1", "DOTNET_SKIP_FIRST_TIME_EXPERIENCE": "1",
                     "DOTNET_CLI_USE_MSBUILD_SERVER": "0", "MSBUILDDISABLENODEREUSE": "1",
                     "DOTNET_GENERATE_ASPNET_CERTIFICATE": "false", "DOTNET_MULTILEVEL_LOOKUP": "0",
                     "DOTNET_CLI_HOME": G, "NUGET_PACKAGES": G + "\\.nuget", "DOTNET_ROOT": dotnet.guest_root()}
        exe = dotnet.guest_exe("dotnet")
        restore_t = min(30.0, compile_t / 2)
        compile_timeouts = [restore_t, compile_t - restore_t]
        compile_steps = [[exe, "restore", "app.csproj", "-nologo"],
                         [exe, "build", "app.csproj", "--no-restore", "-c", "Debug", "-nologo", "-v", "q", "-nodeReuse:false",
                          "-p:UseSharedCompilation=false", "-o", G + "\\out"]]
        run_argv = [exe, G + "\\out\\app.dll"]
    if lang in ("py", "lua", "php", "rb", "ps1", "java"):
        path.append(win_tc(cfg, WIN_LANG_REQUIREMENTS[lang][0][0]).guest_root())
        if lang in ("java", "rb"):
            path.append(win_dir(cfg, WIN_LANG_REQUIREMENTS[lang][0][0], "bin"))
    path += _win_system_path()
    env = {"TEMP": G, "TMP": G, "TMPDIR": G, "HOME": G, "USERPROFILE": G, "APPDATA": G, "LOCALAPPDATA": G}
    env.update(_win_toolchain_env(cfg, used))
    env.update(env_extra)
    steps: list[dict] = []
    for index, argv in enumerate(compile_steps):
        limit = compile_timeouts[index] if compile_timeouts else compile_t
        steps.append({"label": "compile", "argv": argv, "cwd": "work", "timeout_s": limit, "requires_ok": index > 0})
    steps.append({"label": "run", "argv": run_argv, "cwd": "work", "timeout_s": run_timeout(run_t, wall, sum(s["timeout_s"] for s in steps)),
                  "requires_ok": bool(compile_steps)})
    files = [{"path": "work/" + name, "b64": _b64(data)} for name, data in text_files.items()]
    spec = {"proto": 1, "job": job, "kind": "multilang", "steps": steps, "path": path, "env": env, "hide": [],
            "extra_files": files, "scrub": [], "scrub_with": "", "normalize_crlf": False, "tail": True,
            "return_tree": False, "limits": {"max_stdout_bytes": out, "max_stderr_bytes": err}}
    return Plan(spec, steps, False, False, wall)


# ------------------------------------------------------------------------------------------------ Linux guest
LX = "/sandbox"
LINUX_PATH = ["/usr/local/bin", "/usr/bin", "/bin"]


def linux_tooluse(request: dict, job: str, capabilities: dict, rlimits: dict) -> Plan:
    shell, script = request.get("shell"), request.get("script")
    if shell in ("pwsh", "cmd"):
        raise ExecutionRefused(f"shell {shell!r} needs windows-sandbox")
    if shell != "bash" or not isinstance(script, str):
        raise ExecutionRefused("tool-use request has an invalid shell or script")
    timeout = _positive(request.get("timeout_s"), "timeout_s")
    out, err, _wall = _limits(request)
    needs, hide = tuple(request.get("needs", ())), tuple(request.get("hide", ()))
    for need in needs:
        if need == "csharp":
            raise ExecutionRefused("the 'csharp' requirement needs windows-sandbox")
        if need == "cxx" and "cpp" not in capabilities.get("languages", {}):
            raise ExecutionRefused("the 'cxx' requirement is not provisioned in the wsl distro")
        if need not in ("git", "cxx"):
            raise ExecutionRefused(f"tool requirement {need!r} is unknown")
    env = {"HOME": LX + "/home", "TMPDIR": LX + "/tmp", "TMP": LX + "/tmp", "TEMP": LX + "/tmp", "LANG": "C", "LC_ALL": "C",
           "TZ": "UTC", "TERM": "dumb", "NO_COLOR": "1", "ORRERY_SANDBOX": "1", "GIT_CONFIG_NOSYSTEM": "1",
           "GIT_CONFIG_GLOBAL": LX + "/home/.gitconfig", "GIT_TERMINAL_PROMPT": "0"}
    env.update(_str_env(request.get("env", {})))
    steps = [{"label": "main", "argv": ["/usr/bin/bash", "--noprofile", "--norc", LX + "/scripts/script1.sh"], "cwd": "work",
              "timeout_s": max(0.1, timeout - margin(timeout))}]
    spec = {"proto": 1, "job": job, "kind": "tooluse", "steps": steps, "path": list(LINUX_PATH), "env": env,
            "hide": list(hide), "extra_files": [{"path": "scripts/script1.sh", "b64": _b64(script.encode("utf-8"))}],
            "scrub": [LX + "/scripts/script1.sh"], "scrub_with": "bash", "normalize_crlf": True, "tail": False,
            "return_tree": True, "limits": {"max_stdout_bytes": out, "max_stderr_bytes": err}, "rlimits": rlimits}
    return Plan(spec, steps, True, True, timeout)


def linux_multilang(request: dict, job: str, capabilities: dict, rlimits: dict) -> Plan:
    lang, source = request.get("lang"), request.get("source")
    if lang in NEEDS_WINDOWS_LANGS:
        raise ExecutionRefused(f"language {lang!r} needs windows-sandbox")
    if lang not in LINUX_LANGS or not isinstance(source, str):
        raise ExecutionRefused("multilang request has an invalid language or source")
    if lang not in capabilities.get("languages", {}):
        raise ExecutionRefused(f"language {lang!r} is not provisioned in the wsl distro")
    run_t, compile_t = _positive(request.get("timeout"), "timeout"), _positive(request.get("compile_timeout"), "compile_timeout")
    out, err, wall = _limits(request)
    G = LX + "/work"
    text: dict[str, bytes] = {}
    compile_argv: list[str] | None = None
    env_extra: dict[str, str] = {}
    src = source.encode("utf-8")
    if lang == "cpp":
        text["main.cpp"] = src
        compile_argv = ["/usr/bin/g++", "-std=c++17", "-O0", "-o", G + "/main", G + "/main.cpp"]
        run_argv = [G + "/main"]
    elif lang == "c":
        text["main.c"] = src
        compile_argv = ["/usr/bin/gcc", "-std=c11", "-O0", "-o", G + "/main", G + "/main.c", "-lm"]
        run_argv = [G + "/main"]
    elif lang == "rs":
        text["main.rs"] = src
        compile_argv = ["/usr/bin/rustc", "--edition", "2021", "-A", "warnings", "-o", G + "/main", G + "/main.rs"]
        run_argv = [G + "/main"]
    elif lang in ("js", "ts"):
        text["main." + lang] = src
        run_argv = ["/usr/bin/node"] + (["--experimental-strip-types", "--no-warnings"] if lang == "ts" else []) + [G + "/main." + lang]
    elif lang == "py":
        text["main.py"] = src
        run_argv = ["/usr/bin/python3", "-I", "-B", G + "/main.py"]
    elif lang == "lua":
        text["main.lua"] = src
        run_argv = ["/usr/bin/lua", G + "/main.lua"]
    elif lang == "sh":
        text["main.sh"] = src
        env_extra = {"HOME": G}
        run_argv = ["/usr/bin/bash", "main.sh"]
    elif lang == "php":
        text["main.php"] = src
        run_argv = ["/usr/bin/php", "-d", "zend.assertions=1", "-d", "assert.exception=1", G + "/main.php"]
    elif lang == "rb":
        text["main.rb"] = src
        run_argv = ["/usr/bin/ruby", G + "/main.rb"]
    elif lang == "java":
        text["Main.java"] = src
        compile_argv = ["/usr/bin/javac", "Main.java"]
        run_argv = ["/usr/bin/java", "-ea", "-cp", G, "Main"]
    else:  # go
        text["go.mod"] = b"module sample\n\ngo 1.20\n"
        text["main_test.go"] = src
        env_extra = {"GOFLAGS": "-mod=readonly", "GOPROXY": "off", "GOSUMDB": "off", "GOTOOLCHAIN": "local",
                     "GOCACHE": G + "/.gocache", "GOPATH": G + "/.gopath"}
        compile_argv = ["/usr/bin/go", "test", "-mod=readonly", "-c", "-o", G + "/tests", "."]
        run_argv = [G + "/tests"]
    env = {"TMPDIR": LX + "/tmp", "TMP": LX + "/tmp", "TEMP": LX + "/tmp", "HOME": LX + "/home", "LANG": "C", "LC_ALL": "C"}
    env.update(env_extra)
    steps: list[dict] = []
    if compile_argv:
        steps.append({"label": "compile", "argv": compile_argv, "cwd": "work", "timeout_s": compile_t, "requires_ok": False})
    steps.append({"label": "run", "argv": run_argv, "cwd": "work", "timeout_s": run_timeout(run_t, wall, sum(s["timeout_s"] for s in steps)),
                  "requires_ok": bool(compile_argv)})
    spec = {"proto": 1, "job": job, "kind": "multilang", "steps": steps, "path": list(LINUX_PATH), "env": env, "hide": [],
            "extra_files": [{"path": "work/" + n, "b64": _b64(d)} for n, d in text.items()], "scrub": [], "scrub_with": "",
            "normalize_crlf": False, "tail": True, "return_tree": False,
            "limits": {"max_stdout_bytes": out, "max_stderr_bytes": err}, "rlimits": rlimits}
    return Plan(spec, steps, False, False, wall)
