"""Backend configuration: where the host toolchains live (they are mapped read-only into the VM), VM sizing and the WSL
distro name. Host paths are NEVER hardcoded in code: they come from a JSON file (``ORRERY_EXEC_CONFIG`` or
``orrery-zero/exec_isolation/exec_isolation.json``). ``write_template`` generates the file to fill in.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from orrery.execution_guard import ExecutionRefused

CONFIG_ENV = "ORRERY_EXEC_CONFIG"
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "orrery-zero" / "exec_isolation" / "exec_isolation.json"
TEMPLATE_PATH = REPO_ROOT / "orrery-zero" / "exec_isolation" / "exec_isolation.template.json"

GUEST_TOOLCHAINS = "C:\\toolchains"
GUEST_RUNNER_DIR = "C:\\orrery_guest"
MAX_WSB_BATCH_JOBS = 200  # each reused-VM job leaves one deny entry for its deleted user on the exchange folder (64 KiB ACL limit)
GUEST_EXCHANGE = "C:\\exchange"
GUEST_SANDBOX = "C:\\sandbox"
RUNNER_SOURCE_DIR = Path(__file__).resolve().parent / "guest"

# Default executable locations relative to a toolchain's host root (and therefore its guest root).
TOOLCHAIN_EXES: dict[str, dict[str, str]] = {
    "python": {"python": "python.exe"},
    "git": {"bash": "usr/bin/bash.exe"},
    "node": {"node": "node.exe"},
    "pwsh": {"pwsh": "pwsh.exe"},
    "go": {"go": "bin/go.exe"},
    "rust": {"rustc": "bin/rustc.exe"},
    "java": {"javac": "bin/javac.exe", "java": "bin/java.exe"},
    "dotnet": {"dotnet": "dotnet.exe"},
    "mingw": {"g++": "bin/g++.exe", "gcc": "bin/gcc.exe"},
    "lua": {"lua": "lua.exe"},
    "php": {"php": "php.exe"},
    "ruby": {"ruby": "bin/ruby.exe"},
    "msvc": {},
    "winsdk": {},
}
_ALLOWED_TOOLCHAIN_KEYS = {"host_path", "exes", "env", "tfm", "version"}
_ALLOWED_WSB_KEYS = {"memory_mb", "boot_timeout_s", "lock_timeout_s", "max_batch_jobs", "exchange_root", "toolchains",
                     "cli_config_mode", "job_memory_mb", "max_processes", "trusted_input_batching", "cli_networking_value", "cli_disable_value",
                     "cli_element_values", "job_user", "min_free_mb"}
_ALLOWED_WSL_KEYS = {"distro", "max_batch_jobs", "wsl_exe", "rlimits", "runner_sha256", "lock_timeout_s"}


@dataclass(frozen=True)
class Toolchain:
    name: str
    host_path: Path
    exes: dict[str, str]
    env: dict[str, str]
    tfm: str | None
    version: str

    def guest_root(self) -> str:
        return f"{GUEST_TOOLCHAINS}\\{self.name}"

    def guest_exe(self, key: str) -> str:
        return self.guest_root() + "\\" + self.exes[key].replace("/", "\\")

    def host_exe_exists(self, key: str) -> bool:
        return (self.host_path / self.exes[key]).is_file()


@dataclass(frozen=True)
class WsbConfig:
    memory_mb: int = 4096
    boot_timeout_s: float = 180.0
    lock_timeout_s: float = 600.0
    max_batch_jobs: int = 25
    # Default: a fresh VM for EVERY job. A VM may be reused for up to ``max_batch_jobs`` jobs only when this is True, which
    # states that every job in the batch comes from trusted input (oracle / ground-truth runs). A job inside a reused VM can
    # tamper with later jobs (see README "Threat model"), so model- or policy-produced code must never run batched.
    trusted_input_batching: bool = False
    cli_networking_value: str = "Disabled"  # wsb CLI spelling; the .wsb XML schema spells it "Disable"
    cli_disable_value: str = "Disabled"  # spelling of every other "off" element under the CLI driver (VGpu, clipboard, ...)
    cli_element_values: dict = field(default_factory=dict)  # per-element override of the two settings above
    job_user: bool = True  # every job runs as a fresh unprivileged local user; False only for debugging, never for models
    min_free_mb: int = 2048  # the exchange volume must have this much free space before every job
    exchange_root: Path = field(default_factory=lambda: Path(tempfile.gettempdir()))
    cli_config_mode: str = "xml"
    job_memory_mb: int = 2048
    max_processes: int = 256
    toolchains: dict[str, Toolchain] = field(default_factory=dict)


@dataclass(frozen=True)
class WslConfig:
    distro: str = "orrery-exec"
    max_batch_jobs: int = 50
    wsl_exe: str = "wsl.exe"
    lock_timeout_s: float = 600.0
    runner_sha256: str = ""
    rlimits: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class ExecConfig:
    wsb: WsbConfig
    wsl: WslConfig
    source: Path | None = None


def _int(value, name: str, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ExecutionRefused(f"exec isolation config: {name} must be an integer in [{low}, {high}]")
    return value


def _num(value, name: str, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise ExecutionRefused(f"exec isolation config: {name} must be a number in [{low}, {high}]")
    return float(value)


def _bool(value, name: str) -> bool:
    if type(value) is not bool:
        raise ExecutionRefused(f"exec isolation config: {name} must be true or false")
    return value


def _networking(value) -> str:
    if value not in ("Disabled", "Disable"):
        raise ExecutionRefused("exec isolation config: cli_networking_value must be 'Disabled' or 'Disable'")
    return value


_EXE_BAD = re.compile(r"[\x00-\x1f\"'`<>|&;%^$*?(){}\[\]!,]")


def check_exe_override(value: str, name: str) -> str:
    """A toolchain executable override must be a plain relative path inside the toolchain root."""
    parts = value.replace("\\", "/").split("/")
    if (not value or value != value.strip() or _EXE_BAD.search(value) or value.startswith(("/", "\\")) or ":" in value
            or any(p in ("", ".", "..") or p.endswith((".", " ")) for p in parts)):
        raise ExecutionRefused(f"exec isolation config: exes override {name!r} must be a plain relative path without "
                               "'..', quotes or shell metacharacters")
    return value


XML_OFF_ELEMENTS = ("VGpu", "Networking", "AudioInput", "VideoInput", "PrinterRedirection", "ClipboardRedirection")


def _element_values(value) -> dict:
    if not isinstance(value, dict) or set(value) - set(XML_OFF_ELEMENTS) or not all(v in ("Disabled", "Disable") for v in value.values()):
        raise ExecutionRefused("exec isolation config: cli_element_values must map known .wsb elements to 'Disabled' or 'Disable'")
    return dict(value)


def _str_map(value, name: str) -> dict[str, str]:
    if not isinstance(value, dict) or not all(type(k) is str and type(v) is str for k, v in value.items()):
        raise ExecutionRefused(f"exec isolation config: {name} must map strings to strings")
    return dict(value)


def parse_config(data: object, source: Path | None = None) -> ExecConfig:
    if not isinstance(data, dict) or data.get("version") != 1 or set(data) - {"version", "windows_sandbox", "wsl", "_notes"}:
        raise ExecutionRefused("exec isolation config: unsupported structure or version")
    raw_wsb = data.get("windows_sandbox", {})
    raw_wsl = data.get("wsl", {})
    if not isinstance(raw_wsb, dict) or not isinstance(raw_wsl, dict) or set(raw_wsb) - _ALLOWED_WSB_KEYS \
            or set(raw_wsl) - _ALLOWED_WSL_KEYS:
        raise ExecutionRefused("exec isolation config: unknown or malformed section")
    toolchains: dict[str, Toolchain] = {}
    raw_tools = raw_wsb.get("toolchains", {})
    if not isinstance(raw_tools, dict):
        raise ExecutionRefused("exec isolation config: toolchains must be an object")
    for name, entry in raw_tools.items():
        if name not in TOOLCHAIN_EXES or not isinstance(entry, dict) or set(entry) - _ALLOWED_TOOLCHAIN_KEYS:
            raise ExecutionRefused(f"exec isolation config: unknown toolchain or key for {name!r}")
        host_path = entry.get("host_path", "")
        if type(host_path) is not str:
            raise ExecutionRefused(f"exec isolation config: host_path of {name} must be a string")
        if not host_path.strip():
            continue  # template entry left blank: the toolchain is simply not mapped
        exes = dict(TOOLCHAIN_EXES[name])
        overrides = _str_map(entry.get("exes", {}), f"{name}.exes")
        for exe_key, exe_value in overrides.items():
            check_exe_override(exe_value, f"{name}.{exe_key}")
        exes.update(overrides)
        tfm = entry.get("tfm")
        if tfm is not None and (type(tfm) is not str or not tfm.startswith("net")):
            raise ExecutionRefused("exec isolation config: tfm must look like 'net8.0'")
        toolchains[name] = Toolchain(name, Path(host_path), exes, _str_map(entry.get("env", {}), f"{name}.env"), tfm,
                                     str(entry.get("version", "")))
    mode = raw_wsb.get("cli_config_mode", "xml")
    if mode not in ("xml", "file"):
        raise ExecutionRefused("exec isolation config: cli_config_mode must be 'xml' or 'file'")
    exchange_root = raw_wsb.get("exchange_root", "")
    if type(exchange_root) is not str:
        raise ExecutionRefused("exec isolation config: exchange_root must be a string")
    wsb = WsbConfig(
        memory_mb=_int(raw_wsb.get("memory_mb", 4096), "memory_mb", 1024, 65536),
        boot_timeout_s=_num(raw_wsb.get("boot_timeout_s", 180), "boot_timeout_s", 5, 1800),
        lock_timeout_s=_num(raw_wsb.get("lock_timeout_s", 600), "lock_timeout_s", 0, 86400),
        max_batch_jobs=_int(raw_wsb.get("max_batch_jobs", 25), "max_batch_jobs", 1, MAX_WSB_BATCH_JOBS),
        trusted_input_batching=_bool(raw_wsb.get("trusted_input_batching", False), "trusted_input_batching"),
        cli_networking_value=_networking(raw_wsb.get("cli_networking_value", "Disabled")),
        cli_disable_value=_networking(raw_wsb.get("cli_disable_value", "Disabled")),
        cli_element_values=_element_values(raw_wsb.get("cli_element_values", {})),
        job_user=_bool(raw_wsb.get("job_user", True), "job_user"),
        min_free_mb=_int(raw_wsb.get("min_free_mb", 2048), "min_free_mb", 0, 10_000_000),
        exchange_root=Path(exchange_root) if exchange_root.strip() else Path(tempfile.gettempdir()),
        cli_config_mode=mode,
        job_memory_mb=_int(raw_wsb.get("job_memory_mb", 2048), "job_memory_mb", 128, 65536),
        max_processes=_int(raw_wsb.get("max_processes", 256), "max_processes", 8, 4096),
        toolchains=toolchains)
    distro = raw_wsl.get("distro", "orrery-exec")
    wsl_exe = raw_wsl.get("wsl_exe", "wsl.exe")
    if type(distro) is not str or not distro.replace("-", "").replace("_", "").replace(".", "").isalnum() or type(wsl_exe) is not str:
        raise ExecutionRefused("exec isolation config: invalid wsl distro or executable name")
    rlimits = raw_wsl.get("rlimits", {})
    if not isinstance(rlimits, dict) or not all(type(k) is str and type(v) is int and 0 < v < 1 << 20 for k, v in rlimits.items()):
        raise ExecutionRefused("exec isolation config: wsl rlimits must map names to positive integers")
    sha = raw_wsl.get("runner_sha256", "")
    if type(sha) is not str or (sha and len(sha) != 64):
        raise ExecutionRefused("exec isolation config: runner_sha256 must be empty or 64 hex characters")
    wsl = WslConfig(distro=distro, max_batch_jobs=_int(raw_wsl.get("max_batch_jobs", 50), "wsl.max_batch_jobs", 1, 100000),
                    wsl_exe=wsl_exe, lock_timeout_s=_num(raw_wsl.get("lock_timeout_s", 600), "wsl.lock_timeout_s", 0, 86400),
                    runner_sha256=sha.lower(), rlimits=dict(rlimits))
    return ExecConfig(wsb, wsl, source)


def config_path() -> Path:
    override = os.environ.get(CONFIG_ENV)
    return Path(override) if override else DEFAULT_CONFIG


def load_config(path: Path | None = None) -> ExecConfig:
    target = path or config_path()
    try:
        with open(target, "rb") as handle:
            raw = handle.read(1 << 20)
        data = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError):
        raise ExecutionRefused(
            "exec isolation: no readable configuration; copy orrery-zero/exec_isolation/exec_isolation.template.json to "
            "exec_isolation.json (or set ORRERY_EXEC_CONFIG) and fill in the toolchain host paths") from None
    return parse_config(data, target)


def template_dict() -> dict:
    tools = {name: {"host_path": "", **({"tfm": "net8.0"} if name == "dotnet" else {}), "env": {}} for name in TOOLCHAIN_EXES}
    return {
        "version": 1,
        "_notes": ["Fill host_path with the directory that is the root of each installed toolchain (the folder that "
                   "contains the paths listed in orrery/exec_isolation/config.py TOOLCHAIN_EXES). Leave blank to "
                   "leave a toolchain unmapped: the languages that need it are then unavailable.",
                   "Paths are mapped READ-ONLY at C:\\toolchains\\<name> in the VM. env values may use {root} for the "
                   "toolchain's guest root, e.g. RUSTUP_HOME or LIB/INCLUDE for MSVC.",
                   "The file is machine specific and must not be committed."],
        "windows_sandbox": {"memory_mb": 4096, "boot_timeout_s": 180, "lock_timeout_s": 600, "max_batch_jobs": 25,
                            "trusted_input_batching": False, "cli_networking_value": "Disabled", "cli_disable_value": "Disabled",
                            "cli_element_values": {}, "job_user": True, "min_free_mb": 2048, "exchange_root": "", "cli_config_mode": "xml",
                            "job_memory_mb": 2048, "max_processes": 256, "toolchains": tools},
        "wsl": {"distro": "orrery-exec", "max_batch_jobs": 50, "wsl_exe": "wsl.exe", "runner_sha256": "", "rlimits": {}},
    }


def write_template(path: Path = TEMPLATE_PATH) -> Path:
    path.write_text(json.dumps(template_dict(), indent=2) + "\n", encoding="utf-8")
    return path
