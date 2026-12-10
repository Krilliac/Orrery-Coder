"""Small, literal workspace operations for an untrusted coding-model action.

The host owns the session directory and must not let other processes mutate it
concurrently. This is an action allowlist, not an OS sandbox. Project code is
never executed here: a host-supplied trusted test runner owns that boundary.
Shell inspection runs on an ephemeral copy containing only declared files.

Accepted native-execution exception: ``_shell`` spawns a pinned host interpreter (powershell, bash or
sh) via plain ``subprocess.run`` without the execution guard. Model text never becomes interpreter
code: ``_inspection`` maps the action onto four read-only verbs (pwd, ls, cat, grep -F) with
validated declared-file paths, and the interpreter runs fixed scripts with an empty environment on a
staged copy under a wall-clock timeout. Any other argv is rejected before a process is created.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
import subprocess
import tempfile
import threading
from collections.abc import Callable, Iterable, Mapping
from typing import Any


_SOURCE_SUFFIXES = {".py", ".txt", ".md", ".json", ".toml", ".yaml", ".yml", ".c", ".h", ".cpp", ".hpp", ".rs", ".js", ".ts", ".tsx", ".jsx", ".css", ".html"}
_BASH_INSPECT = '''set -f
case "$1" in
pwd) builtin pwd -P ;;
list) /usr/bin/ls -1 -- "$2" ;;
read) /usr/bin/cat -- "$2" ;;
grep) /usr/bin/grep -nF -- "$2" "$3" ;;
*) exit 64 ;;
esac
'''
_POWERSHELL_INSPECT = r'''$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$q = Microsoft.PowerShell.Utility\ConvertFrom-Json -InputObject $env:ORRERY_INSPECT_REQUEST
switch ($q.op) {
 'pwd' { [Console]::WriteLine((Microsoft.PowerShell.Management\Get-Location).Path) }
 'list' { foreach ($n in (Microsoft.PowerShell.Management\Get-ChildItem -LiteralPath $q.path -Name)) { [Console]::WriteLine($n) } }
 'read' { [Console]::Write((Microsoft.PowerShell.Management\Get-Content -LiteralPath $q.path -Raw -Encoding UTF8)) }
 'grep' {
   $found = $false
   foreach ($m in (Microsoft.PowerShell.Utility\Select-String -LiteralPath $q.path -Pattern $q.pattern -SimpleMatch -CaseSensitive -Encoding UTF8)) {
     $found = $true
     [Console]::WriteLine(('{0}:{1}' -f $m.LineNumber, $m.Line))
   }
   if (-not $found) { exit 1 }
 }
 default { exit 64 }
}
'''


class WorkspaceToolError(ValueError):
    """A rejected action; the model receives a bounded error observation."""


class WorkspaceTools:
    """Execute the fixed shell/read/edit/tests protocol in one host-owned root.

    ``allowed_files`` should be explicitly supplied by the task owner. If omitted,
    existing visible source/text files are captured once, bounded by ``max_files``.
    The trusted ``test_runner(root)`` must return a mapping with an integer
    ``returncode`` and optional ``stdout``/``stderr``. It is responsible for its
    own execution isolation and deadlines. No action can replace that runner.
    """

    def __init__(self, root: str | Path, *, allowed_files: Iterable[str] | None = None,
                 test_runner: Callable[[Path], Mapping[str, Any]] | None = None,
                 max_file_bytes: int = 262144, max_output_bytes: int = 16384,
                 max_files: int = 128, timeout_seconds: float = 10):
        original = Path(root).absolute()
        self._check_components(original)
        if not original.is_dir() or original == Path(original.anchor):
            raise WorkspaceToolError("root must be an existing session directory")
        self.root = original.resolve(strict=True)
        self.max_file_bytes = self._positive(max_file_bytes)
        self.max_output_bytes = self._positive(max_output_bytes)
        self.max_files = self._positive(max_files)
        self.timeout_seconds = float(timeout_seconds)
        if not 0 < self.timeout_seconds <= 60:
            raise WorkspaceToolError("timeout must be between zero and 60 seconds")
        self.test_runner = test_runner
        self._lock = threading.RLock()
        names = self._discover() if allowed_files is None else list(allowed_files)
        if len(names) > self.max_files:
            raise WorkspaceToolError("too many declared files")
        self.allowed_files = frozenset(self._relative(name) for name in names)
        for name in self.allowed_files:
            self._read_bytes(name)

    @staticmethod
    def _positive(value: int) -> int:
        if type(value) is not int or value < 1:
            raise WorkspaceToolError("limits must be positive integers")
        return value

    @staticmethod
    def _check_components(path: Path) -> None:
        for component in reversed((path, *path.parents)):
            info = component.lstat()
            if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
                raise WorkspaceToolError("links and reparse points are not allowed")

    @staticmethod
    def _relative(value: str, *, directory: bool = False) -> str:
        if not isinstance(value, str) or not value or len(value) > 512:
            raise WorkspaceToolError("path must be a bounded relative string")
        value = value.replace("\\", "/")
        if directory and value == ".":
            return value
        parts = value.split("/")
        if any(not p or p in {".", ".."} or p.startswith(".") or p.endswith((".", " "))
               or ":" in p or any(ord(c) < 32 for c in p) for p in parts):
            raise WorkspaceToolError("only visible, relative workspace paths are allowed")
        if PurePosixPath(value).is_absolute():
            raise WorkspaceToolError("absolute paths are not allowed")
        reserved = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(10)), *(f"LPT{i}" for i in range(10))}
        if any(p.split(".")[0].upper() in reserved for p in parts):
            raise WorkspaceToolError("device paths are not allowed")
        return "/".join(parts)

    def _discover(self) -> list[str]:
        names = []
        visited = 0
        for folder, dirs, files in os.walk(self.root, followlinks=False):
            visited += len(dirs) + len(files) + 1
            if visited > self.max_files * 16:
                raise WorkspaceToolError("source tree is too large; declare an explicit file allowlist")
            dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d != "__pycache__")
            self._check_components(Path(folder))
            for name in sorted(files):
                path = Path(folder) / name
                if name.startswith(".") or path.suffix.lower() not in _SOURCE_SUFFIXES:
                    continue
                names.append(path.relative_to(self.root).as_posix())
                if len(names) > self.max_files:
                    raise WorkspaceToolError("too many source files; declare an explicit file allowlist")
        return names

    def _path(self, name: str) -> Path:
        name = self._relative(name)
        if name not in self.allowed_files:
            raise WorkspaceToolError("file is not declared for this session")
        path = self.root.joinpath(*name.split("/"))
        self._check_components(path)
        for component in (path, *path.relative_to(self.root).parents):
            candidate = component if component.is_absolute() else self.root / component
            if getattr(candidate.lstat(), "st_file_attributes", 0) & 0x2:
                raise WorkspaceToolError("hidden workspace files are not allowed")
        if not path.resolve(strict=True).is_relative_to(self.root):
            raise WorkspaceToolError("path is outside session root")
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise WorkspaceToolError("only regular, singly linked files are allowed")
        return path

    def _read_bytes(self, name: str) -> bytes:
        path = self._path(name)
        with path.open("rb") as stream:
            info = os.fstat(stream.fileno())
            current = path.stat()
            if info.st_nlink != 1 or (info.st_dev, info.st_ino) != (current.st_dev, current.st_ino):
                raise WorkspaceToolError("file identity changed")
            data = stream.read(self.max_file_bytes + 1)
        if len(data) > self.max_file_bytes:
            raise WorkspaceToolError("file exceeds session size limit")
        data.decode("utf-8")
        return data

    def _bounded(self, value: str) -> tuple[str, bool]:
        raw = value.encode("utf-8", errors="replace")
        return raw[:self.max_output_bytes].decode("utf-8", errors="ignore"), len(raw) > self.max_output_bytes

    def _receipt(self, tool: str, *, returncode: int | None = None, stdout: str = "",
                 stderr: str = "", changes: list | None = None, status: str | None = None) -> dict:
        stdout, out_cut = self._bounded(stdout)
        stderr, err_cut = self._bounded(stderr)
        return {"tool": tool, "ok": returncode == 0, "status": status or ("ok" if returncode == 0 else "failed"),
                "returncode": returncode, "stdout": stdout, "stderr": stderr,
                "truncated": out_cut or err_cut, "changes": changes or []}

    def run(self, action: dict) -> dict:
        """Return an observation for every action, including validation failures."""
        tool = action.get("tool", "unknown") if isinstance(action, dict) else "unknown"
        try:
            with self._lock:
                if not isinstance(action, dict) or set(action) != {"tool", "args"}:
                    raise WorkspaceToolError("action must contain exactly tool and args")
                args = action["args"]
                if not isinstance(tool, str) or not isinstance(args, dict):
                    raise WorkspaceToolError("invalid action types")
                if tool == "read" and set(args) == {"path"}:
                    return self._receipt(tool, returncode=0, stdout=self._read_bytes(args["path"]).decode("utf-8"))
                if tool == "edit" and set(args) == {"path", "old", "new"}:
                    return self._edit(args)
                if tool == "shell" and set(args) == {"dialect", "argv"}:
                    return self._shell(args)
                if tool == "tests" and not args:
                    return self._tests()
                raise WorkspaceToolError("unsupported tool or argument shape")
        except (WorkspaceToolError, OSError, UnicodeError, TypeError) as exc:
            return self._receipt(str(tool)[:40], stderr=str(exc), status="rejected")
        except Exception as exc:
            return self._receipt(str(tool)[:40], stderr="trusted tool execution failed: " + type(exc).__name__, status="error")

    def _edit(self, args: dict) -> dict:
        name = self._relative(args["path"])
        old, new = args["old"], args["new"]
        if not isinstance(old, str) or not isinstance(new, str) or not old:
            raise WorkspaceToolError("edit requires nonempty literal old text and string new text")
        if len(old.encode("utf-8")) > self.max_file_bytes or len(new.encode("utf-8")) > self.max_file_bytes:
            raise WorkspaceToolError("edit text exceeds session size limit")
        before = self._read_bytes(name)
        text = before.decode("utf-8")
        if text.count(old) != 1:
            raise WorkspaceToolError("old text must match exactly once")
        after = text.replace(old, new, 1).encode("utf-8")
        if len(after) > self.max_file_bytes:
            raise WorkspaceToolError("edited file exceeds session size limit")
        path = self._path(name)
        mode = stat.S_IMODE(path.stat().st_mode)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".orrery-edit-", delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(after)
                stream.flush()
                os.fsync(stream.fileno())
            os.chmod(temporary, mode)
            if self._read_bytes(name) != before:
                raise WorkspaceToolError("file changed during edit")
            os.replace(temporary, self._path(name))
            temporary = None
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return self._receipt("edit", returncode=0, changes=[{"path": name,
                             "before_sha256": hashlib.sha256(before).hexdigest(),
                             "after_sha256": hashlib.sha256(after).hexdigest(), "bytes": len(after)}])

    def _inspection(self, dialect: str, argv: list) -> dict:
        if not isinstance(argv, list) or not 1 <= len(argv) <= 4 or any(not isinstance(a, str) for a in argv):
            raise WorkspaceToolError("shell argv must be a short string array")
        names = {"powershell": ("Get-Location", "Get-ChildItem", "Get-Content", "Select-String", "-SimpleMatch"),
                 "bash": ("pwd", "ls", "cat", "grep", "-F"), "sh": ("pwd", "ls", "cat", "grep", "-F")}
        if dialect not in names:
            raise WorkspaceToolError("unsupported shell dialect")
        pwd, listing, read, grep, fixed = names[dialect]
        if argv == [pwd]:
            return {"op": "pwd"}
        if argv[0] == listing and len(argv) in {1, 2}:
            folder = self._relative(argv[1], directory=True) if len(argv) == 2 else "."
            if folder != "." and not any(f.startswith(folder + "/") for f in self.allowed_files):
                raise WorkspaceToolError("directory has no declared files")
            return {"op": "list", "path": folder}
        if argv[0] == read and len(argv) == 2:
            path = self._relative(argv[1])
            self._read_bytes(path)
            return {"op": "read", "path": path}
        flags = {fixed, "-Fn"} if dialect in {"bash", "sh"} else {fixed}
        if argv[0] == grep and len(argv) == 4 and argv[1] in flags:
            if not argv[2] or len(argv[2].encode("utf-8")) > 1024 or any(c in argv[2] for c in "\x00\r\n"):
                raise WorkspaceToolError("search requires a short single-line literal")
            path = self._relative(argv[3])
            self._read_bytes(path)
            return {"op": "grep", "path": path, "pattern": argv[2]}
        raise WorkspaceToolError("unsupported inspection command; use the declared literal grammar")

    @staticmethod
    def _interpreter(dialect: str) -> Path:
        if os.name == "nt":
            paths = {"bash": Path("C:/Program Files/Git/bin/bash.exe"),
                     "sh": Path("C:/Program Files/Git/usr/bin/sh.exe"),
                     "powershell": Path("C:/Windows/System32/WindowsPowerShell/v1.0/powershell.exe")}
        else:
            paths = {"bash": Path("/bin/bash"), "sh": Path("/bin/sh")}
        executable = paths.get(dialect)
        if executable is None or not executable.is_file():
            raise WorkspaceToolError("requested pinned interpreter is unavailable")
        return executable

    def _shell(self, args: dict) -> dict:
        dialect = args["dialect"]
        if not isinstance(dialect, str):
            raise WorkspaceToolError("dialect must be a string")
        request = self._inspection(dialect, args["argv"])
        executable = self._interpreter(dialect)
        # Nothing from the parent environment (profiles, BASH_ENV, Python hooks,
        # credentials, alternate PATHs) is inherited by the subprocess.
        env = {"PATH": "C:/Windows/System32" if os.name == "nt" else "/usr/bin:/bin", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8"}
        if os.name == "nt":
            env.update(SystemRoot="C:/Windows", WINDIR="C:/Windows",
                       PSModulePath="C:/Windows/System32/WindowsPowerShell/v1.0/Modules")
        with tempfile.TemporaryDirectory(prefix="orrery-inspect-") as temporary:
            stage = Path(temporary)
            for name in sorted(self.allowed_files):
                target = stage.joinpath(*name.split("/"))
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(self._read_bytes(name))
            env.update(HOME=str(stage), USERPROFILE=str(stage), TMP=str(stage), TEMP=str(stage), TMPDIR=str(stage))
            if dialect == "powershell":
                env["ORRERY_INSPECT_REQUEST"] = json.dumps(request, ensure_ascii=True)
                script = base64.b64encode(_POWERSHELL_INSPECT.encode("utf-16-le")).decode("ascii")
                command = [str(executable), "-NoLogo", "-NoProfile", "-NonInteractive", "-EncodedCommand", script]
            else:
                # --noprofile/--norc are bash options: a POSIX sh (dash on Linux) refuses them. The environment is already empty.
                startup = ["--noprofile", "--norc"] if dialect == "bash" else []
                command = [str(executable), *startup, "-c", _BASH_INSPECT, "orrery-inspect", request["op"]]
                if request["op"] == "grep":
                    command.extend([request["pattern"], request["path"]])
                elif request["op"] in {"list", "read"}:
                    command.append(request["path"])
            # Regular files avoid unbounded communicate() pipe buffers. Input
            # and output are each bounded by the declared source-file budget.
            with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
                try:
                    process = subprocess.run(command, cwd=stage, env=env, stdin=subprocess.DEVNULL,
                                             stdout=out, stderr=err, timeout=self.timeout_seconds, check=False)
                    code, status = process.returncode, None
                except subprocess.TimeoutExpired:
                    code, status = None, "timeout"
                out.seek(0)
                err.seek(0)
                stdout = out.read(self.max_output_bytes + 1).decode("utf-8", errors="replace")
                stderr = err.read(self.max_output_bytes + 1).decode("utf-8", errors="replace")
            receipt = self._receipt("shell", returncode=code, stdout=stdout, stderr=stderr, status=status)
            receipt.update(dialect=dialect, interpreter=str(executable), snapshot=True)
            return receipt

    def _tests(self) -> dict:
        if self.test_runner is None:
            raise WorkspaceToolError("no trusted test runner was declared")
        for name in self.allowed_files:
            self._read_bytes(name)
        result = self.test_runner(self.root)
        if not isinstance(result, Mapping) or type(result.get("returncode")) is not int:
            raise WorkspaceToolError("trusted test runner must report an integer returncode")
        if not isinstance(result.get("stdout", ""), str) or not isinstance(result.get("stderr", ""), str):
            raise WorkspaceToolError("trusted test runner output must be text")
        return self._receipt("tests", returncode=result["returncode"], stdout=result.get("stdout", ""), stderr=result.get("stderr", ""))
