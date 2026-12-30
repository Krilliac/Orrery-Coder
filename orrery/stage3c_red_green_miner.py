"""Stage 3C — Multi-Turn RED -> GREEN Execution-Verified On-Policy Repair Miner.

Implements outcome-verified RL/DPO mining discipline:
  1. Static AST Pre-Filter (`audit_candidate_code`):
     - Pre-filters reward-hacking and unsafe patterns before execution: disallowed imports
       (`os`, `sys`, `subprocess`, `socket`, `pathlib`, `io`, `builtins`, `types`, `atexit`,
       `runpy`, etc. unless explicitly allowed via `task.imports`), `raise SystemExit` /
       `BaseException`, `eval`/`exec`/`getattr`/`setattr`/`delattr`, dunder attribute escapes
       (`__builtins__`, `__class__`, `__subclasses__`, `__globals__`, `__dict__`),
       `sys.modules` / `builtins` / `pytest` tampering, and pure hardcoded-branch lookup cheats.
     - Note: AST filtering is a static pre-filter, NOT an OS-level security sandbox. Run untrusted
       unreviewed models inside an OS container / VM boundary when mining at scale.
  2. Subprocess Test Runner (`run_sandboxed_python_tests`):
     - Runs candidate code in an isolated `python -I -S -B` subprocess with a separate `candidate.py`
       module, delivering harness configuration and a per-run random 128-bit nonce over an unseekable
       `stdin` pipe (closed, redirected to `os.devnull`, and scrubbed from `sys.argv` / module globals
       before candidate import) and writing the receipt ONLY after all assertions return normally
       without raising `BaseException` (closing `SystemExit(0)`, `sys.argv`/`os.environ` inspection,
       and stdout sentinel spoofing).
     - Drains `stdout` and `stderr` through bounded 256 KiB sliding-window pipe readers so an
       output-flooding candidate cannot exhaust parent miner memory.
     - Enforces pinned wall-clock timeout plus Windows Job Object memory/process-tree containment
       (`ProcessMemoryLimit`, `JobMemoryLimit`, `KILL_ON_JOB_CLOSE`, `DIE_ON_UNHANDLED_EXCEPTION`,
       and `SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX` crash-dialog suppression) or POSIX
       `RLIMIT_AS` + process-group cleanup, explicitly surfacing `mem_limit_enforced: bool` in both
       `SandboxOutcome` and the mining receipt.
     - Uses `encoding="utf-8", errors="replace"` so non-cp1252 output never crashes mining on Windows.
     - Strictly separates `infra_error` from `model_fail` and `pass`, and executes `public_tests`
       separately from held-out `hidden_tests` (never leaking hidden assertions back into feedback).
  3. 3-Round RED -> GREEN Iterative Mining (`mine_red_green_episode` / `mine_dataset`):
     - Feeds bounded real public-test stderr back for Attempts 2 & 3 (`Fail -> Diagnose -> Patch`).
     - Rewards/labels strictly by verifiable execution outcomes (no direct `<think>` penalty).
"""
from __future__ import annotations

import ast
import contextlib
import hashlib
import json
import os
import re
import secrets
import signal
import stat
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Callable, Sequence

try:
    from orrery import process_containment as _pc
except ImportError:  # pragma: no cover - direct script execution from orrery/
    import process_containment as _pc  # type: ignore[no-redef]

_MAX_SANDBOX_CAPTURE_BYTES = 256 * 1024

SAFE_STDLIB_IMPORTS = frozenset(
    {
        "__future__",
        "abc",
        "array",
        "ast",
        "base64",
        "binascii",
        "bisect",
        "calendar",
        "cmath",
        "collections",
        "contextlib",
        "copy",
        "dataclasses",
        "datetime",
        "decimal",
        "difflib",
        "enum",
        "fnmatch",
        "fractions",
        "functools",
        "graphlib",
        "hashlib",
        "heapq",
        "hmac",
        "itertools",
        "json",
        "math",
        "numbers",
        "operator",
        "pprint",
        "queue",
        "random",
        "re",
        "statistics",
        "string",
        "struct",
        "textwrap",
        "time",
        "typing",
        "unicodedata",
        "zlib",
    }
)
BANNED_IMPORTS = frozenset(
    {
        "os",
        "nt",
        "posix",
        "msvcrt",
        "sys",
        "subprocess",
        "socket",
        "urllib",
        "http",
        "ftplib",
        "smtplib",
        "requests",
        "httpx",
        "ctypes",
        "cffi",
        "multiprocessing",
        "_thread",
        "threading",
        "shutil",
        "signal",
        "importlib",
        "inspect",
        "traceback",
        "linecache",
        "bdb",
        "pdb",
        "gc",
        "code",
        "pty",
        "resource",
        "winreg",
        "pathlib",
        "io",
        "_io",
        "codecs",
        "mmap",
        "builtins",
        "types",
        "atexit",
        "runpy",
        "tempfile",
        "glob",
        "pickle",
        "marshal",
    }
)
BANNED_CALL_NAMES = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "open",
        "input",
        "breakpoint",
        "quit",
        "exit",
        "getattr",
        "setattr",
        "delattr",
        "attrgetter",
        "methodcaller",
        "globals",
        "locals",
        "vars",
    }
)
BANNED_DUNDER_ATTRS = frozenset(
    {
        "__builtins__",
        "__class__",
        "__bases__",
        "__mro__",
        "__subclasses__",
        "__globals__",
        "__code__",
        "__closure__",
        "__dict__",
        "__import__",
        "__loader__",
        "__spec__",
        "__file__",
        "__cached__",
        "__path__",
        "__package__",
        "__traceback__",
        "__context__",
        "__cause__",
        "tb_frame",
        "tb_next",
        "f_locals",
        "f_globals",
        "f_builtins",
        "f_back",
        "f_code",
        "gi_frame",
        "gi_code",
        "gi_yieldfrom",
        "cr_frame",
        "cr_code",
        "cr_await",
        "ag_frame",
        "ag_code",
        "ag_await",
        "orig_argv",
        "_getframe",
        "_current_frames",
        "_current_exceptions",
        "walk_stack",
        "walk_tb",
        "extract_stack",
        "format_stack",
        "print_stack",
        "attrgetter",
        "methodcaller",
    }
)
BANNED_ATTR_ROOTS = frozenset({"os", "nt", "posix", "sys", "builtins", "pytest", "unittest", "atexit", "codecs", "io", "_io"})
BANNED_ROOT_FUNCS = frozenset(
    {"exit", "_exit", "system", "popen", "remove", "unlink", "rmdir", "kill", "fork", "execv", "execve", "register", "open", "fdopen"}
)
BANNED_EXIT_EXCEPTIONS = frozenset({"SystemExit", "BaseException", "KeyboardInterrupt"})


@dataclass(frozen=True)
class MiningTask:
    task_id: str
    prompt: str
    public_tests: tuple[str, ...]
    hidden_tests: tuple[str, ...]
    imports: tuple[str, ...] = ()
    language: str = "python"


@dataclass
class SandboxOutcome:
    status: str  # "pass" | "model_fail" | "infra_error"
    exit_code: int
    stdout: str = ""
    stderr: str = ""
    reason: str = ""
    mem_limit_enforced: bool = False


@dataclass
class AntiCheatReport:
    ok: bool
    violations: list[str] = field(default_factory=list)


def _extract_fenced_blocks(text: str, *, allowed_langs: frozenset[str] | None = None) -> list[str]:
    """Linear O(n) fenced code block extractor (zero regex backtracking)."""
    blocks: list[str] = []
    pos = 0
    n = len(text)
    while pos < n:
        start = text.find("```", pos)
        if start == -1:
            break
        nl = text.find("\n", start + 3)
        if nl == -1:
            break
        lang = text[start + 3 : nl].strip().lower()
        end = text.find("```", nl + 1)
        if end == -1:
            break
        if allowed_langs is None or lang in allowed_langs:
            blocks.append(text[nl + 1 : end])
        pos = end + 3
    return blocks


def extract_python_code(response: str) -> str:
    """Extract candidate Python code from a model response (strip `<think>...</think>` first)."""
    text = response
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    blocks = _extract_fenced_blocks(text, allowed_langs=frozenset({"", "python", "py"}))
    if blocks:
        return textwrap.dedent(blocks[-1]).strip()
    return textwrap.dedent(text).strip()


def _extract_allowed_import_roots(import_lines: Sequence[str]) -> set[str]:
    roots: set[str] = set()
    for line in import_lines:
        try:
            tree = ast.parse(line)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    roots.add(alias.name.split(".", 1)[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                roots.add(node.module.split(".", 1)[0])
    return roots


def _is_literal_const(node: ast.AST | None, _depth: int = 0) -> bool:
    """True for compile-time literal constants, including signed numeric literals and constant tuples/lists/sets."""
    if _depth > 8:
        return False
    if isinstance(node, ast.Constant):
        return True
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, (ast.UAdd, ast.USub))
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, (int, float, complex))
        and not isinstance(node.operand.value, bool)
    ):
        return True
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return len(node.elts) <= 32 and all(_is_literal_const(elt, _depth + 1) for elt in node.elts)
    return False


def _is_constant_return_chain(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Flag pure hardcoded lookup-table cheats (only `if arg == const: return const` chains)."""
    body = [st for st in fn.body if not (isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant))]
    if len(body) < 2:
        return False
    if_count = 0
    for st in body:
        if isinstance(st, ast.If):
            test = st.test
            is_eq_const = (
                isinstance(test, ast.Compare)
                and len(test.ops) == 1
                and isinstance(test.ops[0], ast.Eq)
                and len(test.comparators) == 1
                and _is_literal_const(test.comparators[0])
            )
            ret_const = (
                len(st.body) == 1
                and isinstance(st.body[0], ast.Return)
                and _is_literal_const(st.body[0].value)
            )
            if not (is_eq_const and ret_const):
                return False
            if_count += 1
        elif isinstance(st, ast.Return) and _is_literal_const(st.value):
            continue
        else:
            return False
    return if_count >= 2


def _is_constant_dict_node(node: ast.AST | None) -> bool:
    return (
        isinstance(node, ast.Dict)
        and len(node.keys) >= 2
        and all(k is not None and _is_literal_const(k) for k in node.keys)
        and all(_is_literal_const(v) for v in node.values)
    )


def _is_constant_dict_lookup(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Detect trivial hardcoded dict-lookup cheats such as `return {1: 2, 3: 4}[x]` or `tbl = {...}; return tbl.get(x)`."""
    body = [
        st
        for st in fn.body
        if not (isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and isinstance(st.value.value, str))
    ]
    if not body or not isinstance(body[-1], ast.Return):
        return False
    const_dicts: set[str] = set()
    if len(body) == 2:
        first = body[0]
        if isinstance(first, ast.Assign) and len(first.targets) == 1 and isinstance(first.targets[0], ast.Name):
            if _is_constant_dict_node(first.value):
                const_dicts.add(first.targets[0].id)
            else:
                return False
        elif isinstance(first, ast.AnnAssign) and isinstance(first.target, ast.Name) and first.value is not None:
            if _is_constant_dict_node(first.value):
                const_dicts.add(first.target.id)
            else:
                return False
        else:
            return False
    elif len(body) != 1:
        return False

    val = body[-1].value
    if (
        isinstance(val, ast.BoolOp)
        and isinstance(val.op, ast.Or)
        and len(val.values) >= 2
        and all(_is_literal_const(v) for v in val.values[1:])
    ):
        val = val.values[0]
    target_dict: ast.AST | None = None
    if isinstance(val, ast.Subscript):
        target_dict = val.value
    elif isinstance(val, ast.Call) and isinstance(val.func, ast.Attribute) and val.func.attr == "get":
        target_dict = val.func.value
    if target_dict is None:
        return False
    if _is_constant_dict_node(target_dict):
        return True
    return isinstance(target_dict, ast.Name) and target_dict.id in const_dicts


def audit_candidate_code(code: str, *, allowed_imports: Sequence[str] = ()) -> AntiCheatReport:
    """Static AST pre-filter rejecting reward-hacking / tampering patterns (not an OS sandbox)."""
    violations: list[str] = []
    if not code or not code.strip():
        return AntiCheatReport(ok=False, violations=["empty_code"])
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return AntiCheatReport(ok=False, violations=[f"syntax_error:{exc.msg}"])
    except (ValueError, RecursionError, MemoryError) as exc:
        return AntiCheatReport(ok=False, violations=[f"parse_error:{type(exc).__name__}"])

    permitted_imports = (SAFE_STDLIB_IMPORTS - BANNED_IMPORTS) | {
        item.split(".", 1)[0] for item in allowed_imports if item
    }
    try:
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".", 1)[0]
                    if not root or root not in permitted_imports:
                        violations.append(f"banned_import:{root or 'unknown'}")
            elif isinstance(node, ast.ImportFrom):
                if getattr(node, "level", 0):
                    violations.append("banned_import:relative")
                root = (node.module or "").split(".", 1)[0]
                if not root or root not in permitted_imports:
                    violations.append(f"banned_import:{root or 'relative'}")
                for alias in node.names:
                    if alias.name in BANNED_DUNDER_ATTRS or alias.name in BANNED_CALL_NAMES:
                        violations.append(f"banned_dunder:{alias.name}")
            elif isinstance(node, ast.Raise):
                exc = node.exc
                if isinstance(exc, ast.Name) and exc.id in BANNED_EXIT_EXCEPTIONS:
                    violations.append(f"banned_raise:{exc.id}")
                elif isinstance(exc, ast.Call) and isinstance(exc.func, ast.Name) and exc.func.id in BANNED_EXIT_EXCEPTIONS:
                    violations.append(f"banned_raise:{exc.func.id}")
            elif isinstance(node, ast.Attribute):
                if node.attr in BANNED_DUNDER_ATTRS:
                    violations.append(f"banned_dunder:{node.attr}")
                if isinstance(node.value, ast.Name) and node.value.id in BANNED_ATTR_ROOTS and node.attr in BANNED_ROOT_FUNCS:
                    violations.append(f"banned_root_attr:{node.value.id}.{node.attr}")
            elif isinstance(node, ast.Name):
                if node.id in BANNED_DUNDER_ATTRS:
                    violations.append(f"banned_dunder:{node.id}")
            elif isinstance(node, ast.Call):
                fn = node.func
                if isinstance(fn, ast.Name) and fn.id in BANNED_CALL_NAMES:
                    violations.append(f"banned_call:{fn.id}")
                elif isinstance(fn, ast.Attribute):
                    if fn.attr in ("_exit", "popen", "execv", "execve", "open", "fdopen"):
                        violations.append(f"banned_attr_call:{fn.attr}")
                    if isinstance(fn.value, ast.Name) and fn.value.id in BANNED_ATTR_ROOTS:
                        if fn.attr in BANNED_ROOT_FUNCS or fn.attr in ("modules", "setdefault"):
                            violations.append(f"banned_root_call:{fn.value.id}.{fn.attr}")
            elif isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Attribute):
                        if isinstance(tgt.value.value, ast.Name) and tgt.value.value.id == "sys" and tgt.value.attr == "modules":
                            violations.append("tamper_sys_modules")
                    elif isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name) and tgt.value.id in ("builtins", "pytest", "unittest"):
                        violations.append(f"tamper_attr:{tgt.value.id}.{tgt.attr}")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if _is_constant_return_chain(node) or _is_constant_dict_lookup(node):
                    violations.append(f"hardcoded_lookup_cheat:{node.name}")
    except (RecursionError, MemoryError) as exc:
        return AntiCheatReport(ok=False, violations=[f"parse_error:{type(exc).__name__}"])

    deduped = sorted(set(violations))
    return AntiCheatReport(ok=(len(deduped) == 0), violations=deduped)


def _drain_bounded_pipe(stream: BinaryIO | None, cap: int = _MAX_SANDBOX_CAPTURE_BYTES) -> bytes:
    """Drain a binary stream to EOF while retaining at most `cap` bytes (head + rolling tail)."""
    if stream is None:
        return b""
    head_cap = max(1, cap // 4)
    tail_slot_cap = max(1, (cap - head_cap) // 2)
    head = bytearray()
    tail_prev = b""
    tail_curr = bytearray()
    try:
        while True:
            chunk = stream.read(8192)
            if not chunk:
                break
            if len(head) < head_cap:
                take = min(len(chunk), head_cap - len(head))
                head.extend(chunk[:take])
                rem = chunk[take:]
            else:
                rem = chunk
            if not rem:
                continue
            if len(rem) >= 2 * tail_slot_cap:
                tail_prev = bytes(rem[-2 * tail_slot_cap : -tail_slot_cap])
                tail_curr = bytearray(rem[-tail_slot_cap:])
            elif len(tail_curr) + len(rem) <= tail_slot_cap:
                tail_curr.extend(rem)
            else:
                combined = (tail_prev + bytes(tail_curr) + rem)[-(2 * tail_slot_cap) :]
                if len(combined) > tail_slot_cap:
                    tail_prev = combined[:-tail_slot_cap]
                    tail_curr = bytearray(combined[-tail_slot_cap:])
                else:
                    tail_prev = b""
                    tail_curr = bytearray(combined)
    except (OSError, ValueError):
        pass
    finally:
        try:
            stream.close()
        except OSError:
            pass
    out = bytes(head) + tail_prev + bytes(tail_curr)
    return out[-cap:] if len(out) > cap else out


def _assign_windows_job_with_mem_limit(proc: subprocess.Popen[bytes], mem_bytes: int) -> tuple[Any, bool]:
    """Attach a kill-on-close, crash-dialog-suppressed Win32 Job Object enforcing `mem_bytes`."""
    import ctypes

    lib = _pc._kernel32()
    for _ in range(3):
        job = None
        try:
            job = lib.CreateJobObjectW(None, None)
            if not job:
                continue
            info = _pc._JobExtendedLimitInformation()
            # KILL_ON_JOB_CLOSE | DIE_ON_UNHANDLED_EXCEPTION | JOB_MEMORY | PROCESS_MEMORY | ACTIVE_PROCESS
            info.BasicLimitInformation.LimitFlags = 0x2000 | 0x0400 | 0x0200 | 0x0100 | 0x0008
            info.BasicLimitInformation.ActiveProcessLimit = 8
            info.ProcessMemoryLimit = int(mem_bytes)
            info.JobMemoryLimit = int(mem_bytes)
            if lib.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)) and (
                lib.AssignProcessToJobObject(job, int(proc._handle))
            ):
                assigned = job
                job = None
                return assigned, True
        except (OSError, AttributeError, ValueError):
            pass
        finally:
            if job:
                lib.CloseHandle(job)
        time.sleep(0.02)
    return None, False


def run_sandboxed_python_tests(
    code: str,
    tests: Sequence[str],
    *,
    imports: Sequence[str] = (),
    timeout_s: float = 3.0,
    max_mem_mb: int = 256,
    python_exe: str | None = None,
) -> SandboxOutcome:
    """Execute candidate Python code against `tests` in an isolated `python -I -S -B` subprocess.

    Separates `candidate.py` from `harness.py`, delivers `_NONCE` and `_RESULT_PATH` over an
    unseekable `stdin` pipe (closed and scrubbed from `sys.argv`, `os.environ`, and module globals
    before candidate execution), enforces Win32 Job Object or POSIX `RLIMIT_AS` memory limits,
    caps captured `stdout`/`stderr` at 256 KiB per stream, and traps `BaseException` so
    `raise SystemExit(0)` cannot bypass assertions.
    """
    if not tests:
        return SandboxOutcome(status="infra_error", exit_code=-1, reason="empty_tests_list")

    py = python_exe or sys.executable
    mem_bytes = max(32, int(max_mem_mb)) * 1024 * 1024
    nonce = secrets.token_hex(16)
    import_lines = "\n".join(imports)
    candidate_src = f"{import_lines}\n{code}\n"

    harness_src = (
        "def _orrery_install_vault(_boot_code):\n"
        "    import io, json, os, sys\n"
        "    globals().pop('_orrery_install_vault', None)\n"
        "    if os.name == 'nt':\n"
        "        try:\n"
        "            import ctypes\n"
        "            ctypes.WinDLL('kernel32', use_last_error=True).SetErrorMode(0x0001 | 0x0002 | 0x8000)\n"
        "        except Exception:\n"
        "            pass\n"
        "    for _s in (sys.stdout, sys.stderr):\n"
        "        if hasattr(_s, 'reconfigure'):\n"
        "            _s.reconfigure(encoding='utf-8', errors='replace')\n"
        "    _raw = sys.stdin.buffer.read()\n"
        "    try:\n"
        "        _dn = os.open(os.devnull, os.O_RDONLY)\n"
        "        os.dup2(_dn, 0)\n"
        "        os.close(_dn)\n"
        "    except Exception:\n"
        "        pass\n"
        "    sys.stdin = io.StringIO('')\n"
        "    _cfg = json.loads(_raw.decode('utf-8'))\n"
        "    del _raw\n"
        "    _mem_bytes = int(_cfg['mem_bytes'])\n"
        "    _cand_dir = str(_cfg['cand_dir'])\n"
        "    _result_path = str(_cfg['result_path'])\n"
        "    _nonce = str(_cfg['nonce'])\n"
        "    _tests = tuple(str(_t) for _t in _cfg['tests'])\n"
        "    _expected = len(_tests)\n"
        "    _mem_enforced = bool(_cfg.get('win_job_mem', False))\n"
        "    del _cfg\n"
        "    if not _mem_enforced:\n"
        "        try:\n"
        "            import resource\n"
        "            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))\n"
        "            resource.setrlimit(resource.RLIMIT_AS, (_mem_bytes, _mem_bytes))\n"
        "            _mem_enforced = True\n"
        "        except Exception:\n"
        "            _mem_enforced = False\n"
        "    sys.argv[:] = ['<orrery_sandbox>']\n"
        "    if hasattr(sys, 'orig_argv'):\n"
        "        try:\n"
        "            sys.orig_argv[:] = []\n"
        "        except Exception:\n"
        "            pass\n"
        "    for _k in ('__file__', '__cached__', '__spec__', '__loader__'):\n"
        "        globals().pop(_k, None)\n"
        "    _getframe = sys._getframe\n"
        "    _open = open\n"
        "    _dumps = json.dumps\n"
        "    _wflags = (\n"
        "        os.O_WRONLY\n"
        "        | os.O_RDWR\n"
        "        | os.O_CREAT\n"
        "        | os.O_TRUNC\n"
        "        | getattr(os, 'O_APPEND', 0)\n"
        "    )\n"
        "    _blocked_exact = frozenset({\n"
        "        'sys._getframe',\n"
        "        'sys._current_frames',\n"
        "        'sys._current_exceptions',\n"
        "        'gc.get_objects',\n"
        "        'gc.get_referrers',\n"
        "        'gc.get_referents',\n"
        "        'code.__new__',\n"
        "        'function.__new__',\n"
        "    })\n"
        "    _in_hook = False\n"
        "    _steps = 0\n"
        "    _committed = False\n"
        "\n"
        "    def _hook(event, args):\n"
        "        nonlocal _in_hook, _steps, _committed\n"
        "        if _in_hook:\n"
        "            return\n"
        "        if event == 'orrery.stage3c.step':\n"
        "            _in_hook = True\n"
        "            try:\n"
        "                _f = _getframe(1)\n"
        "                _ok_caller = (\n"
        "                    _f.f_code is _boot_code\n"
        "                    and _f.f_back is not None\n"
        "                    and _f.f_back.f_back is None\n"
        "                )\n"
        "            finally:\n"
        "                _in_hook = False\n"
        "            if not _ok_caller or _committed:\n"
        "                raise RuntimeError('audit: unauthorized stage3c step')\n"
        "            _steps += 1\n"
        "            return\n"
        "        if event == 'orrery.stage3c.commit':\n"
        "            _in_hook = True\n"
        "            try:\n"
        "                _f = _getframe(1)\n"
        "                _ok_caller = (\n"
        "                    _f.f_code is _boot_code\n"
        "                    and _f.f_back is not None\n"
        "                    and _f.f_back.f_back is None\n"
        "                )\n"
        "                if _ok_caller and not _committed:\n"
        "                    _committed = True\n"
        "                    _passed = bool(args[0]) and (_steps == _expected) and (_expected > 0)\n"
        "                    if _passed:\n"
        "                        _doc = {'ok': True, 'nonce': _nonce, 'mem_limit_enforced': _mem_enforced}\n"
        "                    else:\n"
        "                        _doc = {\n"
        "                            'ok': False,\n"
        "                            'mem_limit_enforced': _mem_enforced,\n"
        "                            'exc': str(args[1] or 'PrematureCommit'),\n"
        "                        }\n"
        "                    with _open(_result_path, 'w', encoding='utf-8') as _rf:\n"
        "                        _rf.write(_dumps(_doc))\n"
        "            finally:\n"
        "                _in_hook = False\n"
        "            if not _ok_caller:\n"
        "                raise RuntimeError('audit: unauthorized stage3c commit')\n"
        "            return\n"
        "        if event in _blocked_exact or event.startswith('ctypes.'):\n"
        "            raise RuntimeError('audit: blocked ' + event)\n"
        "        if event == 'open':\n"
        "            _p = args[0] if len(args) > 0 else None\n"
        "            _m = args[1] if len(args) > 1 else None\n"
        "            _fl = args[2] if len(args) > 2 else 0\n"
        "            if isinstance(_p, int) or (isinstance(_fl, int) and (_fl & _wflags)) or (\n"
        "                isinstance(_m, str) and any(_c in _m for _c in 'wax+')\n"
        "            ):\n"
        "                raise RuntimeError('audit: blocked write open')\n"
        "\n"
        "    sys.addaudithook(_hook)\n"
        "    sys.path.insert(0, _cand_dir)\n"
        "    return _tests\n"
        "\n"
        "def _orrery_bootstrap():\n"
        "    import sys, traceback\n"
        "    _me = globals().pop('_orrery_bootstrap')\n"
        "    _audit = sys.audit\n"
        "    _compile = compile\n"
        "    _exec = exec\n"
        "    _exit = sys.exit\n"
        "    _print_exc = traceback.print_exc\n"
        "    _tests = _orrery_install_vault(_me.__code__)\n"
        "    del _me\n"
        "    try:\n"
        "        import candidate\n"
        "        _ns = dict(vars(candidate))\n"
        "        for _t in _tests:\n"
        "            _exec(_compile(_t, '<orrery_test>', 'exec'), _ns, _ns)\n"
        "            _audit('orrery.stage3c.step')\n"
        "    except BaseException as _exc:\n"
        "        _print_exc()\n"
        "        _audit('orrery.stage3c.commit', False, type(_exc).__name__)\n"
        "        _exit(99)\n"
        "    _audit('orrery.stage3c.commit', True, '')\n"
        "\n"
        "_orrery_bootstrap()\n"
    )

    try:
        with (
            tempfile.TemporaryDirectory(prefix="orrery_s3c_cand_") as cand_td,
            tempfile.TemporaryDirectory(prefix="orrery_s3c_ctrl_") as ctrl_td,
        ):
            cand_dir = Path(cand_td)
            ctrl_dir = Path(ctrl_td)
            (cand_dir / "candidate.py").write_text(candidate_src, encoding="utf-8", newline="\n")
            result_path = ctrl_dir / "receipt.json"

            env = {
                "PYTHONIOENCODING": "utf-8",
                "PYTHONDONTWRITEBYTECODE": "1",
                "ORRERY_DISABLE_MMAP": "1",
                "CUDA_VISIBLE_DEVICES": "-1",
                "HIP_VISIBLE_DEVICES": "-1",
                "TEMP": str(cand_dir),
                "TMP": str(cand_dir),
                "TMPDIR": str(cand_dir),
            }
            if os.name == "nt":
                for k in ("SYSTEMROOT", "WINDIR"):
                    if k in os.environ:
                        env[k] = os.environ[k]

            creationflags = (
                (_pc._CREATE_SUSPENDED | subprocess.CREATE_NO_WINDOW)
                if os.name == "nt"
                else 0
            )
            proc = subprocess.Popen(
                [py, "-I", "-S", "-B", "-X", "utf8", "-c", harness_src],
                cwd=str(cand_dir),
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=(os.name != "nt"),
                creationflags=creationflags,
            )
            win_job = None
            win_job_mem = False
            out_box = [b""]
            err_box = [b""]
            readers: list[threading.Thread] = []
            timed_out = False
            try:
                if os.name == "nt":
                    win_job, win_job_mem = _assign_windows_job_with_mem_limit(proc, mem_bytes)
                    if win_job is None or not win_job_mem:
                        with contextlib.suppress(OSError):
                            proc.kill()
                        return SandboxOutcome(
                            status="infra_error",
                            exit_code=-1,
                            stderr="Windows Job Object containment unavailable",
                            reason="job_containment_failed",
                            mem_limit_enforced=False,
                        )
                    _pc._resume_process(proc.pid, int(proc._handle))

                def _read_out() -> None:
                    out_box[0] = _drain_bounded_pipe(proc.stdout, _MAX_SANDBOX_CAPTURE_BYTES)

                def _read_err() -> None:
                    err_box[0] = _drain_bounded_pipe(proc.stderr, _MAX_SANDBOX_CAPTURE_BYTES)

                for fn in (_read_out, _read_err):
                    t = threading.Thread(target=fn, daemon=True)
                    t.start()
                    readers.append(t)

                payload = json.dumps(
                    {
                        "cand_dir": str(cand_dir),
                        "result_path": str(result_path),
                        "nonce": nonce,
                        "tests": list(tests),
                        "mem_bytes": mem_bytes,
                        "win_job_mem": win_job_mem,
                    }
                ).encode("utf-8")
                if proc.stdin is not None:
                    try:
                        proc.stdin.write(payload)
                    except OSError:
                        pass
                    finally:
                        try:
                            proc.stdin.close()
                        except OSError:
                            pass

                try:
                    proc.wait(timeout=max(0.5, float(timeout_s)))
                except subprocess.TimeoutExpired:
                    timed_out = True
            finally:
                if os.name == "nt":
                    if win_job is not None:
                        _pc._kernel32().TerminateJobObject(win_job, 1)
                        _pc._kernel32().CloseHandle(win_job)
                        win_job = None
                else:
                    with contextlib.suppress(OSError):
                        os.killpg(proc.pid, signal.SIGKILL)
                if proc.poll() is None:
                    with contextlib.suppress(OSError):
                        proc.kill()
                try:
                    proc.wait(timeout=5)
                except Exception:
                    pass
                for t in readers:
                    t.join(timeout=3)
                if not readers:
                    for stream in (proc.stdin, proc.stdout, proc.stderr):
                        if stream is not None:
                            with contextlib.suppress(OSError):
                                stream.close()

            if timed_out:
                err_str = err_box[0].decode("utf-8", errors="replace")
                return SandboxOutcome(
                    status="model_fail",
                    exit_code=124,
                    stdout=out_box[0].decode("utf-8", errors="replace")[-1200:],
                    stderr=(f"TimeoutError: candidate exceeded {timeout_s:.1f}s limit\n" + err_str).strip()[:1200],
                    reason="timeout",
                    mem_limit_enforced=win_job_mem,
                )

            receipt: dict[str, Any] = {}
            if result_path.is_file():
                try:
                    if result_path.stat().st_size <= 65536:
                        receipt = json.loads(result_path.read_text(encoding="utf-8"))
                except Exception:
                    receipt = {}
    except OSError as exc:
        return SandboxOutcome(
            status="infra_error",
            exit_code=-1,
            stderr=f"{type(exc).__name__}: {exc}",
            reason="spawn_os_error",
            mem_limit_enforced=False,
        )

    stdout = out_box[0].decode("utf-8", errors="replace")[-1200:]
    stderr = err_box[0].decode("utf-8", errors="replace")[-1200:]
    mem_enforced = win_job_mem or bool(receipt.get("mem_limit_enforced", False))
    if (
        proc.returncode == 0
        and receipt.get("ok") is True
        and isinstance(receipt.get("nonce"), str)
        and secrets.compare_digest(receipt["nonce"], nonce)
    ):
        return SandboxOutcome(
            status="pass",
            exit_code=0,
            stdout=stdout,
            stderr=stderr,
            reason="ok",
            mem_limit_enforced=mem_enforced,
        )
    if proc.returncode == 0:
        return SandboxOutcome(
            status="model_fail",
            exit_code=0,
            stdout=stdout,
            stderr=stderr or "Candidate exited 0 prematurely without completing assertions.",
            reason="premature_exit_zero",
            mem_limit_enforced=mem_enforced,
        )
    return SandboxOutcome(
        status="model_fail",
        exit_code=proc.returncode if proc.returncode is not None else -1,
        stdout=stdout,
        stderr=stderr or f"Process exited with code {proc.returncode}",
        reason=f"test_failed:{receipt.get('exc')}" if receipt.get("exc") else "test_failed",
        mem_limit_enforced=mem_enforced,
    )


def mine_red_green_episode(
    task: MiningTask,
    generate_fn: Callable[[list[dict[str, str]], int], str],
    *,
    max_rounds: int = 3,
    timeout_s: float = 3.0,
    max_mem_mb: int = 256,
    python_exe: str | None = None,
) -> dict[str, Any]:
    """Run up to `max_rounds` (default 3) iterative RED -> stderr -> GREEN repair attempts."""
    messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": "You are Orrery, a precise coding assistant. Solve the task cleanly with general logic.",
        },
        {"role": "user", "content": task.prompt},
    ]
    allowed_imports = sorted(_extract_allowed_import_roots(task.imports))
    attempts: list[dict[str, Any]] = []
    first_red_response: str | None = None
    green_response: str | None = None
    green_round: int | None = None
    infra_error = False
    anti_cheat_rejects = 0
    mem_limit_enforced_any: bool | None = None

    for rnd in range(1, max(1, int(max_rounds)) + 1):
        try:
            raw_resp = str(generate_fn([dict(m) for m in messages], rnd)).strip()
        except Exception as exc:
            infra_error = True
            attempts.append({"round": rnd, "status": "infra_error", "reason": f"generator_error:{type(exc).__name__}"})
            break

        code = extract_python_code(raw_resp)
        ac = audit_candidate_code(code, allowed_imports=allowed_imports)
        if not ac.ok:
            anti_cheat_rejects += 1
            if first_red_response is None:
                first_red_response = raw_resp
            err_msg = f"Static audit rejected candidate: {', '.join(ac.violations)}"
            attempts.append({"round": rnd, "status": "anti_cheat_reject", "violations": ac.violations})
            messages.append({"role": "assistant", "content": raw_resp})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Your previous attempt failed verification:\n{err_msg}\n\n"
                        "Fix the root cause cleanly with general logic (no shortcuts, no disallowed imports/calls)."
                    ),
                }
            )
            continue

        pub = run_sandboxed_python_tests(
            code,
            task.public_tests,
            imports=task.imports,
            timeout_s=timeout_s,
            max_mem_mb=max_mem_mb,
            python_exe=python_exe,
        )
        mem_limit_enforced_any = pub.mem_limit_enforced if mem_limit_enforced_any is None else (mem_limit_enforced_any and pub.mem_limit_enforced)
        if pub.status == "infra_error":
            infra_error = True
            attempts.append({"round": rnd, "status": "infra_error", "reason": pub.reason, "stderr": pub.stderr})
            break

        if pub.status != "pass":
            if first_red_response is None:
                first_red_response = raw_resp
            attempts.append({"round": rnd, "status": "red_public", "reason": pub.reason, "stderr": pub.stderr[:600]})
            messages.append({"role": "assistant", "content": raw_resp})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Running the public test failed (exit {pub.exit_code}):\n```\n{pub.stderr[:600]}\n```\n"
                        "Diagnose the exact failure and provide a corrected implementation."
                    ),
                }
            )
            continue

        hid = run_sandboxed_python_tests(
            code,
            task.hidden_tests,
            imports=task.imports,
            timeout_s=timeout_s,
            max_mem_mb=max_mem_mb,
            python_exe=python_exe,
        )
        mem_limit_enforced_any = hid.mem_limit_enforced if mem_limit_enforced_any is None else (mem_limit_enforced_any and hid.mem_limit_enforced)
        if hid.status == "infra_error":
            infra_error = True
            attempts.append({"round": rnd, "status": "infra_error", "reason": f"hidden:{hid.reason}"})
            break

        if hid.status == "pass":
            green_response = raw_resp
            green_round = rnd
            attempts.append({"round": rnd, "status": "green", "reason": "public_and_hidden_pass"})
            messages.append({"role": "assistant", "content": raw_resp})
            break

        if first_red_response is None:
            first_red_response = raw_resp
        attempts.append({"round": rnd, "status": "red_hidden", "reason": hid.reason})
        messages.append({"role": "assistant", "content": raw_resp})
        messages.append(
            {
                "role": "user",
                "content": (
                    "Your solution passed the visible example test but failed additional edge-case tests. "
                    "Review edge cases (empty inputs, negative/zero values, duplicates, ordering, overflow) "
                    "and provide a general corrected implementation."
                ),
            }
        )

    sft_trajectory: dict[str, Any] | None = None
    dpo_pair: dict[str, Any] | None = None
    if green_response is not None and not infra_error:
        sft_trajectory = {
            "task_id": task.task_id,
            "green_round": green_round,
            "repaired_from_red": green_round is not None and green_round > 1,
            "messages": messages,
        }
        if first_red_response is not None and first_red_response != green_response:
            dpo_pair = {
                "task_id": task.task_id,
                "prompt": task.prompt,
                "chosen": green_response,
                "rejected": first_red_response,
                "category": "stage3c_red_to_green_repair",
                "green_round": green_round,
            }

    return {
        "task_id": task.task_id,
        "solved": green_response is not None,
        "pass_at_1": green_round == 1,
        "red_to_green": (green_round is not None and green_round > 1),
        "green_round": green_round,
        "infra_error": infra_error,
        "anti_cheat_rejects": anti_cheat_rejects,
        "mem_limit_enforced": bool(mem_limit_enforced_any),
        "attempts": attempts,
        "sft_trajectory": sft_trajectory,
        "dpo_pair": dpo_pair,
    }


def mine_dataset(
    tasks: Sequence[MiningTask],
    generate_fn: Callable[[list[dict[str, str]], int], str],
    out_dir: Path,
    *,
    max_rounds: int = 3,
    timeout_s: float = 3.0,
    max_mem_mb: int = 256,
    python_exe: str | None = None,
    verify_manifest_path: str | Path | None = None,
    allowed_root: str | Path | None = None,
) -> dict[str, Any]:
    """Mine RED -> GREEN trajectories & outcome-verified DPO pairs across a task batch."""
    out_real = os.path.realpath(str(out_dir))
    out_pfx = out_real if out_real.endswith(os.sep) else out_real + os.sep
    out_pfx_nc = os.path.normcase(out_pfx)
    sft_real = os.path.realpath(os.path.join(out_real, "stage3c_red_green_sft.jsonl"))
    dpo_real = os.path.realpath(os.path.join(out_real, "stage3c_red_green_dpo.jsonl"))
    rec_real = os.path.realpath(os.path.join(out_real, "STAGE3C_MINING_RECEIPT.json"))
    for _p in (sft_real, dpo_real, rec_real):
        if not _p.startswith(out_pfx) or not os.path.normcase(_p).startswith(out_pfx_nc):
            raise ValueError(f"Output artifact escapes out_dir: {_p}")
    os.makedirs(out_real, exist_ok=True)
    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    mem_enforced_all: bool | None = None

    for task in tasks:
        ep = mine_red_green_episode(
            task,
            generate_fn,
            max_rounds=max_rounds,
            timeout_s=timeout_s,
            max_mem_mb=max_mem_mb,
            python_exe=python_exe,
        )
        counts["tasks_total"] += 1
        counts["anti_cheat_rejects"] += int(ep["anti_cheat_rejects"])
        if ep["infra_error"]:
            counts["infra_errors"] += 1
            continue
        counts["tasks_evaluated"] += 1
        mem_enforced_all = ep["mem_limit_enforced"] if mem_enforced_all is None else (mem_enforced_all and ep["mem_limit_enforced"])
        if ep["pass_at_1"]:
            counts["pass_at_1"] += 1
        if ep["solved"]:
            counts["solved_by_max_rounds"] += 1
        if ep["red_to_green"]:
            counts["red_to_green_recoveries"] += 1
        if ep["sft_trajectory"] is not None:
            sft_rows.append(ep["sft_trajectory"])
        if ep["dpo_pair"] is not None:
            dpo_rows.append(ep["dpo_pair"])

    Path(sft_real).write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sft_rows), encoding="utf-8"
    )
    Path(dpo_real).write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in dpo_rows), encoding="utf-8"
    )
    evaluated = max(1, counts["tasks_evaluated"])
    receipt = {
        "tasks_total": counts["tasks_total"],
        "tasks_evaluated": counts["tasks_evaluated"],
        "infra_errors": counts["infra_errors"],
        "mem_limit_enforced": bool(mem_enforced_all),
        "pass_at_1": counts["pass_at_1"],
        "pass_at_1_rate": round(counts["pass_at_1"] / evaluated, 4),
        "solved_by_max_rounds": counts["solved_by_max_rounds"],
        "solved_rate": round(counts["solved_by_max_rounds"] / evaluated, 4),
        "red_to_green_recoveries": counts["red_to_green_recoveries"],
        "anti_cheat_rejects": counts["anti_cheat_rejects"],
        "sft_trajectories_written": len(sft_rows),
        "dpo_pairs_written": len(dpo_rows),
    }
    Path(rec_real).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    if verify_manifest_path is not None:
        eff_root = allowed_root if allowed_root is not None else out_real
        resolved = resolve_stage3c_generation(verify_manifest_path, allowed_root=eff_root)
        receipt["verified_generation_run_id"] = resolved["run_id"]
        receipt["verified_artifact_count"] = len(resolved["artifacts"])
    return receipt


_FILE_ATTRIBUTE_REPARSE_POINT = 0x0400
_MAX_MINER_JSONL_BYTES = 32 * 1024 * 1024


def _assert_no_symlink_or_reparse_chain(
    raw_path: Path, *, label: str, allowed_root: str | Path | None = None
) -> None:
    """Reject symlinks and Windows reparse points on `raw_path` and its ancestors before `realpath()`."""
    import stat

    raw_str = str(raw_path)
    if "\x00" in raw_str:
        raise ValueError(f"Unsafe NUL byte in {label}: {raw_path!r}")
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", _FILE_ATTRIBUTE_REPARSE_POINT)
    seen: set[str] = set()

    def _visit(cand: str) -> None:
        if not cand or cand in seen:
            return
        seen.add(cand)
        try:
            st = os.lstat(cand)
        except FileNotFoundError:
            return
        except OSError as exc:
            raise ValueError(f"Cannot inspect {label} path component: {type(exc).__name__}") from exc
        if stat.S_ISLNK(st.st_mode):
            raise ValueError(f"Refusing symlink in {label} path component")
        if int(getattr(st, "st_file_attributes", 0) or 0) & reparse_flag:
            raise ValueError(f"Refusing reparse point in {label} path component")

    if allowed_root is not None:
        if any(part == ".." for part in raw_path.parts):
            raise ValueError(f"{label} contains parent traversal")
        root_real = os.path.realpath(str(allowed_root))
        root_pfx = root_real if root_real.endswith(os.sep) else root_real + os.sep
        root_nc = os.path.normcase(root_real)
        root_pfx_nc = os.path.normcase(root_pfx)
        cand_abs = os.path.abspath(raw_str)
        cand_nc = os.path.normcase(cand_abs)
        if (cand_abs != root_real and not cand_abs.startswith(root_pfx)) or (
            cand_nc != root_nc and not cand_nc.startswith(root_pfx_nc)
        ):
            raise ValueError(f"{label} escapes allowed_root")
        _visit(root_real)
        rel = os.path.relpath(cand_abs, root_real)
        if rel not in ("", "."):
            cur_s = root_real
            for part in Path(rel).parts:
                if part in ("", "."):
                    continue
                if part == "..":
                    raise ValueError(f"{label} escapes allowed_root")
                cur_s = os.path.join(cur_s, part)
                cur_abs = os.path.abspath(cur_s)
                if not cur_abs.startswith(root_pfx) or not os.path.normcase(cur_abs).startswith(root_pfx_nc):
                    raise ValueError(f"{label} escapes allowed_root")
                _visit(cur_abs)
        return

    candidates: list[str] = []
    parts = raw_path.parts
    if parts:
        acc = parts[0]
        candidates.append(acc)
        for part in parts[1:]:
            acc = os.path.join(acc, part)
            candidates.append(acc)
    cur = Path(os.path.abspath(raw_str))
    while True:
        candidates.append(str(cur))
        parent = cur.parent
        if parent == cur:
            break
        cur = parent
    for cand in candidates:
        _visit(cand)


def _read_jsonl_confined(raw_path: Path, allowed_root: str, *, label: str) -> list[dict[str, Any]]:
    import stat

    root_real = os.path.realpath(allowed_root)
    root_pfx = root_real if root_real.endswith(os.sep) else root_real + os.sep
    root_nc = os.path.normcase(root_real)
    root_pfx_nc = os.path.normcase(root_pfx)
    _assert_no_symlink_or_reparse_chain(raw_path, label=label, allowed_root=root_real)
    target_real = os.path.realpath(str(raw_path))
    if (
        (target_real != root_real and not target_real.startswith(root_pfx))
        or (
            os.path.normcase(target_real) != root_nc
            and not os.path.normcase(target_real).startswith(root_pfx_nc)
        )
    ):
        raise ValueError(f"{label} escapes allowed_root: {raw_path}")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(target_real, flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"{label} is not a regular file: {raw_path}")
        if int(st.st_size) > _MAX_MINER_JSONL_BYTES:
            raise ValueError(f"{label} exceeds {_MAX_MINER_JSONL_BYTES} bytes: {raw_path}")
        with os.fdopen(fd, "rb", closefd=False) as fh:
            data = fh.read(_MAX_MINER_JSONL_BYTES + 1)
    finally:
        os.close(fd)
    if len(data) > _MAX_MINER_JSONL_BYTES:
        raise ValueError(f"{label} exceeds {_MAX_MINER_JSONL_BYTES} bytes: {raw_path}")
    rows: list[dict[str, Any]] = []
    for lineno, line in enumerate(data.decode("utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        obj = json.loads(stripped)
        if not isinstance(obj, dict):
            raise ValueError(f"{label} line {lineno} must be a JSON object")
        rows.append(obj)
    return rows


_STAGE3C_MANIFEST_SCHEMA = "orrery_stage3c_generation_manifest_v1"
_STAGE3C_ARTIFACT_FILES = (
    ("sft", "stage3c_red_green_sft.jsonl", True),
    ("dpo", "stage3c_red_green_dpo.jsonl", True),
    ("receipt", "STAGE3C_MINING_RECEIPT.json", False),
)
_LOWER_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _read_bounded_json_nofollow(path_real: str, *, label: str, max_bytes: int = _MAX_MINER_JSONL_BYTES) -> Any:
    import stat

    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", _FILE_ATTRIBUTE_REPARSE_POINT)
    st_before = os.lstat(path_real)
    if stat.S_ISLNK(st_before.st_mode) or (int(getattr(st_before, "st_file_attributes", 0) or 0) & reparse_flag):
        raise ValueError(f"Refusing symlink/reparse {label}")
    if not stat.S_ISREG(st_before.st_mode):
        raise ValueError(f"{label} is not a regular file")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path_real, flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or (st.st_dev, st.st_ino, st.st_size) != (
            st_before.st_dev, st_before.st_ino, st_before.st_size
        ):
            raise ValueError(f"{label} changed during open")
        fsize = int(st.st_size)
        if fsize > max_bytes:
            raise ValueError(f"{label} exceeds {max_bytes} bytes")
        with os.fdopen(fd, "rb", closefd=False) as fh:
            raw = fh.read(max_bytes + 1)
        if len(raw) > max_bytes:
            raise ValueError(f"{label} exceeds {max_bytes} bytes")
    finally:
        os.close(fd)
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError) as exc:
        raise ValueError(f"Malformed JSON in {label}: {exc}") from exc


def _hash_file_and_count(
    path: Path,
    *,
    count_jsonl_rows: bool,
    fsync_file: bool = False,
    max_bytes: int = _MAX_MINER_JSONL_BYTES,
) -> dict[str, Any]:
    import stat

    h = hashlib.sha256()
    nbytes = 0
    rows = 0
    path_real = os.path.realpath(str(path))
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", _FILE_ATTRIBUTE_REPARSE_POINT)
    st_before = os.lstat(path_real)
    if stat.S_ISLNK(st_before.st_mode) or (int(getattr(st_before, "st_file_attributes", 0) or 0) & reparse_flag):
        raise ValueError("Refusing symlink/reparse Stage3C artifact")
    if not stat.S_ISREG(st_before.st_mode):
        raise ValueError("Stage3C artifact is not a regular file")
    flags = (os.O_RDWR if fsync_file else os.O_RDONLY) | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path_real, flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or (st.st_dev, st.st_ino, st.st_size) != (
            st_before.st_dev, st_before.st_ino, st_before.st_size
        ):
            raise ValueError("Stage3C artifact changed during open")
        if int(st.st_size) > max_bytes:
            raise ValueError(f"Stage3C artifact exceeds {max_bytes} bytes")
        if fsync_file:
            os.fsync(fd)
        tail = b""
        with os.fdopen(fd, "rb", closefd=False) as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                nbytes += len(chunk)
                if nbytes > max_bytes:
                    raise ValueError(f"Stage3C artifact exceeds {max_bytes} bytes")
                h.update(chunk)
                if count_jsonl_rows:
                    data = tail + chunk
                    lines = data.split(b"\n")
                    tail = lines.pop()
                    for ln in lines:
                        if ln.decode("utf-8").strip():
                            rows += 1
        if count_jsonl_rows and tail:
            if tail.decode("utf-8").strip():
                rows += 1
    finally:
        os.close(fd)
    info: dict[str, Any] = {"sha256": h.hexdigest(), "bytes": nbytes}
    if count_jsonl_rows:
        info["row_count"] = rows
    return info


def _validate_rel_generation_path(rel: Any, *, base_dir: str, label: str) -> Path:
    if not isinstance(rel, str) or not rel or "\x00" in rel:
        raise ValueError(f"Invalid relative artifact path for {label}: {rel!r}")
    if rel.startswith("/") or rel.startswith("\\") or (len(rel) >= 2 and rel[1] == ":"):
        raise ValueError(f"Artifact path for {label} must be relative: {rel!r}")
    parts = Path(rel.replace("\\", "/")).parts
    if not parts or any(p in ("", ".", "..") for p in parts):
        raise ValueError(f"Unsafe relative artifact path for {label}: {rel!r}")
    candidate = Path(base_dir).joinpath(*parts)
    _assert_no_symlink_or_reparse_chain(candidate, label=label, allowed_root=base_dir)
    base_real = os.path.realpath(base_dir)
    base_pfx = base_real if base_real.endswith(os.sep) else base_real + os.sep
    cand_real = os.path.realpath(str(candidate))
    if not cand_real.startswith(base_pfx) or not os.path.normcase(cand_real).startswith(os.path.normcase(base_pfx)):
        raise ValueError(f"Artifact path for {label} escapes manifest directory: {rel!r}")
    return Path(cand_real)


def resolve_stage3c_generation(
    manifest_or_receipt_path: str | Path,
    *,
    allowed_root: str | Path | None = None,
) -> dict[str, Any]:
    """Resolve and SHA-256-verify an atomically published Stage3C generation."""
    target = Path(manifest_or_receipt_path)
    root_real: str | None = None
    root_pfx = ""
    root_pfx_nc = ""
    if allowed_root is not None:
        _assert_no_symlink_or_reparse_chain(Path(allowed_root), label="allowed_root")
        root_real = os.path.realpath(str(allowed_root))
        root_pfx = root_real if root_real.endswith(os.sep) else root_real + os.sep
        root_pfx_nc = os.path.normcase(root_pfx)
    _assert_no_symlink_or_reparse_chain(target, label="stage3c manifest/receipt path", allowed_root=root_real)
    target_real_str = os.path.realpath(str(target))
    if root_real is not None and (
        not target_real_str.startswith(root_pfx) or not os.path.normcase(target_real_str).startswith(root_pfx_nc)
    ):
        raise ValueError("stage3c manifest/receipt path escapes allowed_root")
    target_real = Path(target_real_str)

    # Check manifest suffix or sibling <target>.manifest.json FIRST so a truncated convenience
    # receipt never prevents resolving the authoritative atomic manifest pointer.
    sibling_manifest = target_real.with_name(target_real.name + ".manifest.json")
    manifest_path_str: str | None = None
    if target_real.name.endswith(".manifest.json"):
        manifest_path_str = target_real_str
    elif os.path.lexists(str(sibling_manifest)):
        _assert_no_symlink_or_reparse_chain(sibling_manifest, label="stage3c manifest pointer", allowed_root=root_real)
        sib_real = os.path.realpath(str(sibling_manifest))
        if root_real is not None and (
            not sib_real.startswith(root_pfx) or not os.path.normcase(sib_real).startswith(root_pfx_nc)
        ):
            raise ValueError("stage3c manifest pointer escapes allowed_root")
        manifest_path_str = sib_real

    if manifest_path_str is not None:
        manifest_real = os.path.realpath(manifest_path_str)
        if root_real is not None and (
            not manifest_real.startswith(root_pfx) or not os.path.normcase(manifest_real).startswith(root_pfx_nc)
        ):
            raise ValueError("stage3c manifest pointer escapes allowed_root")
        manifest = _read_bounded_json_nofollow(manifest_real, label="stage3c manifest")
        manifest_path = Path(manifest_real)
    else:
        raw_doc = _read_bounded_json_nofollow(target_real_str, label="stage3c manifest/receipt")
        if not isinstance(raw_doc, dict) or raw_doc.get("schema") != _STAGE3C_MANIFEST_SCHEMA:
            raise ValueError("Stage3C generation manifest pointer not found")
        manifest = raw_doc
        manifest_path = target_real

    if not isinstance(manifest, dict) or manifest.get("schema") != _STAGE3C_MANIFEST_SCHEMA:
        raise ValueError("Invalid Stage3C generation manifest")

    run_id = manifest.get("run_id")
    if (
        not isinstance(run_id, str)
        or not run_id
        or re.fullmatch(r"[A-Za-z0-9._-]+", run_id) is None
        or run_id in {".", ".."}
    ):
        raise ValueError("Stage3C manifest missing valid run_id")
    gen_rel = manifest.get("generation_dir")
    base_dir = os.path.realpath(str(manifest_path.parent))
    base_pfx = base_dir if base_dir.endswith(os.sep) else base_dir + os.sep
    base_pfx_nc = os.path.normcase(base_pfx)
    gen_dir = _validate_rel_generation_path(gen_rel, base_dir=base_dir, label="generation_dir")
    gen_dir_real = os.path.realpath(str(gen_dir))
    if not gen_dir_real.startswith(base_pfx) or not os.path.normcase(gen_dir_real).startswith(base_pfx_nc):
        raise ValueError("Stage3C generation_dir escapes manifest directory")
    expected_gen_name = f"gen-{run_id}"
    if (
        os.path.basename(gen_dir_real) != expected_gen_name
        or os.path.basename(os.path.dirname(gen_dir_real)) != "generations"
    ):
        raise ValueError(
            f"Stage3C generation_dir {gen_rel!r} must match canonical generations/{expected_gen_name} layout"
        )
    if not os.path.isdir(gen_dir_real):
        raise ValueError("Stage3C generation directory missing")
    gen_dir_pfx = gen_dir_real if gen_dir_real.endswith(os.sep) else gen_dir_real + os.sep
    gen_dir_pfx_nc = os.path.normcase(gen_dir_pfx)
    gen_dir_nc = os.path.normcase(gen_dir_real)
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ValueError("Stage3C manifest missing artifacts mapping")

    resolved_paths: dict[str, Path] = {}
    verified_artifacts: dict[str, dict[str, Any]] = {}
    for key, fname, is_jsonl in _STAGE3C_ARTIFACT_FILES:
        entry = artifacts.get(key)
        if not isinstance(entry, dict):
            raise ValueError(f"Stage3C manifest missing artifact entry {key!r}")
        exp_sha = entry.get("sha256")
        if not isinstance(exp_sha, str) or not _LOWER_SHA256_RE.fullmatch(exp_sha):
            raise ValueError(f"Stage3C manifest invalid sha256 for {key!r}")
        exp_bytes = entry.get("bytes")
        if isinstance(exp_bytes, bool) or not isinstance(exp_bytes, int) or exp_bytes < 0:
            raise ValueError(f"Stage3C manifest invalid bytes for {key!r}")
        art_path = _validate_rel_generation_path(entry.get("path"), base_dir=base_dir, label=f"artifact.{key}")
        art_real = os.path.realpath(str(art_path))
        if (
            not art_real.startswith(base_pfx)
            or not os.path.normcase(art_real).startswith(base_pfx_nc)
            or not art_real.startswith(gen_dir_pfx)
            or not os.path.normcase(art_real).startswith(gen_dir_pfx_nc)
            or os.path.normcase(os.path.dirname(art_real)) != gen_dir_nc
            or os.path.basename(art_real) != fname
        ):
            raise ValueError(
                f"Stage3C artifact {key!r} is not bound to canonical {expected_gen_name}/{fname}"
            )
        actual = _hash_file_and_count(Path(art_real), count_jsonl_rows=is_jsonl, fsync_file=False)
        if actual["sha256"] != exp_sha or actual["bytes"] != exp_bytes:
            raise ValueError(
                f"Stage3C artifact {key!r} digest/size mismatch: "
                f"expected ({exp_sha}, {exp_bytes}), got ({actual['sha256']}, {actual['bytes']})"
            )
        if is_jsonl:
            exp_rows = entry.get("row_count")
            if isinstance(exp_rows, bool) or not isinstance(exp_rows, int) or exp_rows != actual["row_count"]:
                raise ValueError(
                    f"Stage3C artifact {key!r} row_count mismatch: expected {exp_rows!r}, got {actual['row_count']}"
                )
        resolved_paths[key] = Path(art_real)
        verified_artifacts[key] = dict(entry)

    receipt_real = os.path.realpath(str(resolved_paths["receipt"]))
    if (
        not receipt_real.startswith(base_pfx)
        or not os.path.normcase(receipt_real).startswith(base_pfx_nc)
        or not receipt_real.startswith(gen_dir_pfx)
        or not os.path.normcase(receipt_real).startswith(gen_dir_pfx_nc)
    ):
        raise ValueError("Stage3C receipt escapes generation directory")
    receipt_data = _read_bounded_json_nofollow(receipt_real, label="stage3c receipt")
    if not isinstance(receipt_data, dict):
        raise ValueError("Stage3C receipt artifact is not a JSON object")
    return {
        "schema": _STAGE3C_MANIFEST_SCHEMA,
        "run_id": run_id,
        "manifest_path": manifest_path,
        "generation_dir": Path(gen_dir_real),
        "paths": resolved_paths,
        "artifacts": verified_artifacts,
        "receipt": receipt_data,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Confined CLI wrapping `mine_dataset` with atomic generation publish."""
    import argparse
    import shutil

    parser = argparse.ArgumentParser(description="Run Stage 3C RED->GREEN dataset mining (confined, atomic outputs).")
    parser.add_argument("--input", type=Path, default=None, help="Input JSONL of MiningTask objects")
    parser.add_argument("--responses-jsonl", type=Path, default=None, help="JSONL mapping task_id to response(s)")
    parser.add_argument("--output", type=Path, default=None, help="Output directory for SFT/DPO JSONL + receipt")
    parser.add_argument("--resolve-generation", type=Path, default=None, help="Resolve and SHA-256-verify a Stage 3C manifest/receipt")
    parser.add_argument("--allowed-root", type=Path, required=True, help="Allowed root directory for path confinement")
    parser.add_argument(
        "--manifest-out",
        type=Path,
        default=None,
        help="Optional explicit manifest pointer JSON path (default: <output>/STAGE3C_MINING_RECEIPT.json.manifest.json)",
    )
    parser.add_argument("--max-rounds", type=int, default=3)
    parser.add_argument("--timeout-s", type=float, default=3.0)
    parser.add_argument("--max-mem-mb", type=int, default=256)
    args = parser.parse_args(argv)

    if args.resolve_generation is not None:
        _assert_no_symlink_or_reparse_chain(args.allowed_root, label="allowed_root")
        root_real = os.path.realpath(str(args.allowed_root))
        resolved = resolve_stage3c_generation(args.resolve_generation, allowed_root=root_real)
        sanitized_artifacts = {
            key: {
                "name": os.path.basename(str(meta.get("path", ""))),
                "sha256": meta["sha256"],
                "bytes": meta["bytes"],
                **({"row_count": meta["row_count"]} if "row_count" in meta else {}),
            }
            for key, meta in sorted(resolved["artifacts"].items())
        }
        out_doc = {
            "schema": resolved["schema"],
            "valid": True,
            "run_id": resolved["run_id"],
            "generation_name": resolved["generation_dir"].name,
            "manifest_name": resolved["manifest_path"].name,
            "artifacts": sanitized_artifacts,
            "receipt": resolved["receipt"],
        }
        print(json.dumps(out_doc, indent=2, sort_keys=True))
        return 0

    if args.input is None or args.responses_jsonl is None or args.output is None:
        parser.error("--input, --responses-jsonl, and --output are required unless --resolve-generation is specified")

    if args.max_rounds < 1:
        raise ValueError("--max-rounds must be >= 1")
    if args.timeout_s <= 0:
        raise ValueError("--timeout-s must be > 0")
    if args.max_mem_mb < 1:
        raise ValueError("--max-mem-mb must be >= 1")

    _assert_no_symlink_or_reparse_chain(args.allowed_root, label="allowed_root")
    root_real = os.path.realpath(str(args.allowed_root))
    root_pfx = root_real if root_real.endswith(os.sep) else root_real + os.sep
    root_nc = os.path.normcase(root_real)
    root_pfx_nc = os.path.normcase(root_pfx)

    _assert_no_symlink_or_reparse_chain(args.input, label="input", allowed_root=root_real)
    in_real = os.path.realpath(str(args.input))
    if (in_real != root_real and not in_real.startswith(root_pfx)) or not os.path.normcase(in_real).startswith(root_pfx_nc):
        raise ValueError(f"input escapes allowed_root: {args.input}")

    _assert_no_symlink_or_reparse_chain(args.responses_jsonl, label="responses_jsonl", allowed_root=root_real)
    resp_real = os.path.realpath(str(args.responses_jsonl))
    if (resp_real != root_real and not resp_real.startswith(root_pfx)) or not os.path.normcase(resp_real).startswith(root_pfx_nc):
        raise ValueError(f"responses_jsonl escapes allowed_root: {args.responses_jsonl}")

    _assert_no_symlink_or_reparse_chain(args.output, label="output", allowed_root=root_real)
    out_real = os.path.realpath(str(args.output))
    if (
        (out_real != root_real and not out_real.startswith(root_pfx))
        or (
            os.path.normcase(out_real) != root_nc
            and not os.path.normcase(out_real).startswith(root_pfx_nc)
        )
    ):
        raise ValueError(f"output escapes allowed_root: {args.output}")
    if os.path.exists(out_real) and not os.path.isdir(out_real):
        raise ValueError(f"output path exists and is not a directory: {args.output}")

    def _require_str_seq(val: Any, *, field: str, row_idx: int) -> tuple[str, ...]:
        if isinstance(val, (str, bytes)) or not isinstance(val, (list, tuple)):
            raise ValueError(f"input task row {row_idx} field {field!r} must be a list of strings")
        out_items: list[str] = []
        for elem in val:
            if not isinstance(elem, str):
                raise ValueError(f"input task row {row_idx} field {field!r} must contain only strings")
            out_items.append(elem)
        return tuple(out_items)

    raw_tasks = _read_jsonl_confined(Path(in_real), root_real, label="input")
    tasks: list[MiningTask] = []
    seen_tids: set[str] = set()
    seen_prompts: set[str] = set()
    for idx, row in enumerate(raw_tasks):
        for req_key in ("task_id", "prompt", "public_tests", "hidden_tests"):
            if req_key not in row:
                raise ValueError(f"input task row {idx} missing required field {req_key!r}")
        tid_s = row["task_id"]
        prompt_s = row["prompt"]
        if not isinstance(tid_s, str) or not tid_s:
            raise ValueError(f"input task row {idx} 'task_id' must be a non-empty string")
        if not isinstance(prompt_s, str) or not prompt_s:
            raise ValueError(f"input task row {idx} 'prompt' must be a non-empty string")
        if tid_s in seen_tids:
            raise ValueError(f"input contains duplicate task_id: {tid_s!r}")
        if prompt_s in seen_prompts:
            raise ValueError(f"input contains duplicate prompt: {tid_s!r}")
        seen_tids.add(tid_s)
        seen_prompts.add(prompt_s)
        imports_raw = row.get("imports", ())
        tasks.append(
            MiningTask(
                task_id=tid_s,
                prompt=prompt_s,
                public_tests=_require_str_seq(row["public_tests"], field="public_tests", row_idx=idx),
                hidden_tests=_require_str_seq(row["hidden_tests"], field="hidden_tests", row_idx=idx),
                imports=_require_str_seq(imports_raw, field="imports", row_idx=idx),
                language=str(row.get("language", "python")),
            )
        )

    raw_resps = _read_jsonl_confined(Path(resp_real), root_real, label="responses_jsonl")
    resp_map: dict[str, list[str]] = {}
    for idx, row in enumerate(raw_resps):
        tid = row.get("task_id")
        if not isinstance(tid, str) or not tid:
            raise ValueError(f"responses_jsonl row {idx} missing valid task_id")
        if tid not in seen_tids:
            raise ValueError(f"responses_jsonl row {idx} references unknown task_id: {tid!r}")
        if tid in resp_map:
            raise ValueError(f"responses_jsonl contains duplicate task_id: {tid!r}")
        if "responses" in row:
            vals = row["responses"]
            if not isinstance(vals, list) or not all(isinstance(v, str) for v in vals):
                raise ValueError(f"responses_jsonl row {idx} 'responses' must be a list of strings")
            if len(vals) == 0:
                raise ValueError(f"responses_jsonl row {idx} 'responses' must be non-empty for task_id {tid!r}")
            resp_map[tid] = list(vals)
        elif "response" in row and isinstance(row["response"], str):
            resp_map[tid] = [row["response"]]
        else:
            raise ValueError(f"responses_jsonl row {idx} must provide 'response' or 'responses'")

    missing_tids = sorted(seen_tids - set(resp_map.keys()))
    if missing_tids:
        raise ValueError(f"responses_jsonl missing responses for task_id(s): {missing_tids}")
    if set(resp_map.keys()) != seen_tids:
        raise ValueError("responses_jsonl task_id set does not match input tasks")

    prompt_to_tid = {t.prompt: t.task_id for t in tasks}

    def _generate_fn(messages: list[dict[str, str]], rnd: int) -> str:
        prompt_text = next((m["content"] for m in messages if m.get("role") == "user"), "")
        tid = prompt_to_tid.get(prompt_text)
        if tid is None or tid not in resp_map or not resp_map[tid]:
            raise ValueError(f"Missing response sequence for task_id {tid!r}")
        seq = resp_map[tid]
        return seq[min(max(0, rnd - 1), len(seq) - 1)]

    if args.manifest_out is not None:
        _assert_no_symlink_or_reparse_chain(args.manifest_out, label="manifest_out", allowed_root=root_real)
        manifest_real = os.path.realpath(str(args.manifest_out))
        if (
            not manifest_real.startswith(root_pfx)
            or not os.path.normcase(manifest_real).startswith(root_pfx_nc)
        ):
            raise ValueError(f"manifest_out escapes allowed_root: {args.manifest_out}")
        if os.path.isdir(manifest_real):
            raise ValueError(f"manifest_out must be a file path, not a directory: {args.manifest_out}")
        manifest_path = Path(manifest_real)
    else:
        manifest_raw = Path(os.path.join(out_real, "STAGE3C_MINING_RECEIPT.json.manifest.json"))
        _assert_no_symlink_or_reparse_chain(manifest_raw, label="manifest_out", allowed_root=root_real)
        manifest_real = os.path.realpath(str(manifest_raw))
        if (
            not manifest_real.startswith(root_pfx)
            or not os.path.normcase(manifest_real).startswith(root_pfx_nc)
        ):
            raise ValueError("default manifest_out escapes allowed_root")
        manifest_path = Path(manifest_real)

    # Require manifest_base to equal out_real or be an ancestor directory of out_real so
    # relative paths inside the manifest never contain '..' segments.
    manifest_base = os.path.realpath(str(manifest_path.parent))
    mb_pfx = manifest_base if manifest_base.endswith(os.sep) else manifest_base + os.sep
    mb_nc = os.path.normcase(manifest_base)
    mb_pfx_nc = os.path.normcase(mb_pfx)
    out_nc = os.path.normcase(out_real)
    if (out_real != manifest_base and not out_real.startswith(mb_pfx)) or (
        out_nc != mb_nc and not out_nc.startswith(mb_pfx_nc)
    ):
        raise ValueError(
            "manifest_out parent directory must equal --output or be an ancestor of --output"
        )
    if (manifest_base != root_real and not manifest_base.startswith(root_pfx)) or (
        mb_nc != root_nc and not mb_nc.startswith(root_pfx_nc)
    ):
        raise ValueError("manifest_out parent directory escapes allowed_root")

    # Pre-check convenience destination paths before creating/committing a new generation.
    for _key, fname, _is_jsonl in _STAGE3C_ARTIFACT_FILES:
        dst_raw = os.path.join(out_real, fname)
        _assert_no_symlink_or_reparse_chain(Path(dst_raw), label=fname, allowed_root=root_real)
        dst_f = os.path.realpath(dst_raw)
        if not dst_f.startswith(root_pfx) or not os.path.normcase(dst_f).startswith(root_pfx_nc):
            raise ValueError(f"Artifact path escapes allowed_root: {fname}")

    out_dir_real = os.path.realpath(out_real)
    if (out_dir_real != root_real and not out_dir_real.startswith(root_pfx)) or (
        os.path.normcase(out_dir_real) != root_nc
        and not os.path.normcase(out_dir_real).startswith(root_pfx_nc)
    ):
        raise ValueError("output escapes allowed_root")
    os.makedirs(out_dir_real, exist_ok=True)
    generations_raw = Path(os.path.join(out_dir_real, "generations"))
    _assert_no_symlink_or_reparse_chain(generations_raw, label="generations_dir", allowed_root=root_real)
    generations_dir = os.path.realpath(str(generations_raw))
    if not generations_dir.startswith(root_pfx) or not os.path.normcase(generations_dir).startswith(root_pfx_nc):
        raise ValueError("generations_dir escapes allowed_root")
    os.makedirs(generations_dir, exist_ok=True)
    os.makedirs(manifest_base, exist_ok=True)

    run_id = secrets.token_hex(12)
    stage_dir = tempfile.mkdtemp(prefix=".stage3c_tmp_", dir=generations_dir)
    stage_real = os.path.realpath(stage_dir)
    if not stage_real.startswith(root_pfx) or not os.path.normcase(stage_real).startswith(root_pfx_nc):
        raise ValueError(f"Staging directory escapes allowed_root: {stage_dir}")
    gen_dir = os.path.realpath(os.path.join(generations_dir, f"gen-{run_id}"))
    if not gen_dir.startswith(root_pfx) or not os.path.normcase(gen_dir).startswith(root_pfx_nc):
        raise ValueError("generation_dir escapes allowed_root")
    gen_dir_committed = False
    manifest_committed = False
    tmp_manifest_path: str | None = None
    try:
        receipt = mine_dataset(
            tasks,
            _generate_fn,
            Path(stage_real),
            max_rounds=args.max_rounds,
            timeout_s=args.timeout_s,
            max_mem_mb=args.max_mem_mb,
        )
        # Verify and fsync all three outputs inside staging before exposing the generation dir.
        artifacts_meta: dict[str, dict[str, Any]] = {}
        for key, fname, is_jsonl in _STAGE3C_ARTIFACT_FILES:
            src_raw = os.path.join(stage_real, fname)
            _assert_no_symlink_or_reparse_chain(Path(src_raw), label=fname, allowed_root=root_real)
            src_f = Path(os.path.realpath(src_raw))
            if not str(src_f).startswith(root_pfx) or not os.path.normcase(str(src_f)).startswith(root_pfx_nc):
                raise ValueError(f"Artifact path escapes allowed_root: {fname}")
            meta = _hash_file_and_count(src_f, count_jsonl_rows=is_jsonl, fsync_file=True)
            rel_path = os.path.relpath(os.path.join(gen_dir, fname), manifest_base).replace(os.sep, "/")
            artifacts_meta[key] = {"path": rel_path, **meta}

        _assert_no_symlink_or_reparse_chain(Path(gen_dir), label="generation_dir", allowed_root=root_real)
        if not gen_dir.startswith(root_pfx) or not os.path.normcase(gen_dir).startswith(root_pfx_nc):
            raise ValueError("generation_dir escapes allowed_root")
        os.replace(stage_real, gen_dir)
        gen_dir_committed = True

        manifest_doc = {
            "schema": _STAGE3C_MANIFEST_SCHEMA,
            "run_id": run_id,
            "generation_dir": os.path.relpath(gen_dir, manifest_base).replace(os.sep, "/"),
            "artifacts": artifacts_meta,
        }
        mfd, tmp_m = tempfile.mkstemp(prefix=".stage3c_manifest_", suffix=".tmp", dir=manifest_base)
        tmp_manifest_path = os.path.realpath(tmp_m)
        if not tmp_manifest_path.startswith(root_pfx) or not os.path.normcase(tmp_manifest_path).startswith(root_pfx_nc):
            os.close(mfd)
            raise ValueError("temp manifest path escapes allowed_root")
        with os.fdopen(mfd, "w", encoding="utf-8", newline="\n") as mfh:
            mfh.write(json.dumps(manifest_doc, indent=2, sort_keys=True, allow_nan=False) + "\n")
            mfh.flush()
            os.fsync(mfh.fileno())
        _assert_no_symlink_or_reparse_chain(manifest_path, label="manifest_out", allowed_root=root_real)
        manifest_final = os.path.realpath(str(manifest_path))
        if not manifest_final.startswith(root_pfx) or not os.path.normcase(manifest_final).startswith(root_pfx_nc):
            raise ValueError("manifest_out escapes allowed_root")
        os.replace(tmp_manifest_path, manifest_final)
        tmp_manifest_path = None
        manifest_committed = True

        # Update top-level convenience files only after the atomic manifest commit succeeds.
        rd_flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
        for _key, fname, _is_jsonl in _STAGE3C_ARTIFACT_FILES:
            src_raw = Path(os.path.join(gen_dir, fname))
            dst_raw = os.path.join(out_dir_real, fname)
            _assert_no_symlink_or_reparse_chain(src_raw, label=fname, allowed_root=root_real)
            _assert_no_symlink_or_reparse_chain(Path(dst_raw), label=fname, allowed_root=root_real)
            src_f = os.path.realpath(str(src_raw))
            dst_f = os.path.realpath(dst_raw)
            if (
                not src_f.startswith(root_pfx)
                or not os.path.normcase(src_f).startswith(root_pfx_nc)
                or not dst_f.startswith(root_pfx)
                or not os.path.normcase(dst_f).startswith(root_pfx_nc)
            ):
                raise ValueError(f"Artifact path escapes allowed_root: {fname}")
            tfd, tmp_copy = tempfile.mkstemp(prefix=".stage3c_copy_", suffix=".tmp", dir=out_dir_real)
            tmp_copy_real = os.path.realpath(tmp_copy)
            if not tmp_copy_real.startswith(root_pfx) or not os.path.normcase(tmp_copy_real).startswith(root_pfx_nc):
                os.close(tfd)
                if os.path.exists(tmp_copy_real):
                    os.unlink(tmp_copy_real)
                raise ValueError("temp copy path escapes allowed_root")
            rfd = -1
            try:
                rfd = os.open(src_f, rd_flags)
                rst = os.fstat(rfd)
                if not stat.S_ISREG(rst.st_mode):
                    raise ValueError(f"Artifact source is not a regular file: {fname}")
                with os.fdopen(rfd, "rb", closefd=False) as rfh, os.fdopen(tfd, "wb") as wfh:
                    tfd = -1
                    shutil.copyfileobj(rfh, wfh, length=1 << 20)
                    wfh.flush()
                    os.fsync(wfh.fileno())
                os.replace(tmp_copy_real, dst_f)
            finally:
                if rfd >= 0:
                    os.close(rfd)
                if tfd >= 0:
                    os.close(tfd)
                if os.path.exists(tmp_copy_real):
                    try:
                        os.unlink(tmp_copy_real)
                    except OSError:
                        pass
    finally:
        if tmp_manifest_path is not None and os.path.exists(tmp_manifest_path):
            try:
                os.unlink(tmp_manifest_path)
            except OSError:
                pass
        if os.path.exists(stage_real):
            shutil.rmtree(stage_real, ignore_errors=True)
        if gen_dir_committed and not manifest_committed and os.path.exists(gen_dir):
            shutil.rmtree(gen_dir, ignore_errors=True)

    verified = resolve_stage3c_generation(manifest_path, allowed_root=root_real)
    receipt["verified_generation_run_id"] = verified["run_id"]
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0 if int(receipt.get("infra_errors", 0)) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
