"""One-sample held-out Python pass@1 promotion-gate runner (HumanEval(+), MBPP(+)).

Use trusted local benchmark files. Grading runs each candidate in a fresh isolated
``python -I -S -B`` subprocess with ``CUDA_VISIBLE_DEVICES=-1``, temporary scratch
directories under ``tempfile`` (never inside the repository tree), wall-clock
supervisor timeouts, Windows Job Object memory/process containment with crash-dialog
suppression (``SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX``), POSIX ``RLIMIT_AS``
and process-group termination, and Python audit-hook accident guards.

Isolation note: worker processes provide resource quotas and accidental-side-effect
guards, NOT a kernel/VM security boundary against hostile native code. Run untrusted
checkpoints inside a disposable restricted OS container or VM sandbox.
"""

from __future__ import annotations

import argparse
import ast
import builtins
import functools
import gzip
import hashlib
import http.client
import io
import json
import keyword
import math
import ntpath
import os
import re
import secrets
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
from collections import Counter
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass
from pathlib import Path, PureWindowsPath
from urllib.parse import urlsplit

DEFAULT_URL = "http://127.0.0.1:11439/v1"
MAX_RESPONSE = 2 * 1024 * 1024
BENCHMARKS = ("humaneval", "humaneval+", "mbpp", "mbpp+")

_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_DRIVE_REL_RE = re.compile(r"^[A-Za-z]:(?![\\/])")
_DRIVE_ABS_RE = re.compile(r"^[A-Za-z]:[\\/]")
_REPARSE_FLAG = int(getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400))
_CREATE_SUSPENDED = 0x00000004
_SEM_NO_CRASH_DIALOGS = 0x0001 | 0x0002 | 0x8000
_WIN32_RESERVED_DEVICES = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        "CONIN$",
        "CONOUT$",
        "CLOCK$",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
        "COM\xb9",
        "COM\xb2",
        "COM\xb3",
        "LPT\xb9",
        "LPT\xb2",
        "LPT\xb3",
    }
)


def _redact_secret(message: str, *secrets_to_scrub: str | None) -> str:
    redacted = message
    for item in secrets_to_scrub:
        if not item or not isinstance(item, str):
            continue
        candidates = [item, json.dumps(item)[1:-1]]
        trimmed = item.strip()
        if trimmed and trimmed != item:
            candidates.extend((trimmed, json.dumps(trimmed)[1:-1]))
        for token in candidates:
            if token:
                redacted = redacted.replace(token, "[REDACTED]")
    return redacted


def _is_unc_path(raw: str) -> bool:
    stripped = raw.lstrip()
    return (
        raw.replace("/", "\\").startswith("\\\\")
        or stripped.replace("/", "\\").startswith("\\\\")
        or PureWindowsPath(raw).drive.startswith("\\\\")
        or PureWindowsPath(stripped).drive.startswith("\\\\")
    )


def _assert_lexical_local_path(candidate: str, *, label: str) -> None:
    """Reject UNC, Win32 device namespaces, drive-relative paths, NTFS ADS, and reserved device stems."""
    for variant in (candidate, candidate.lstrip(), candidate.strip()):
        norm = variant.replace("/", "\\")
        if norm.startswith(("\\\\", "\\??\\")) or PureWindowsPath(variant).drive.startswith("\\\\"):
            raise ValueError(f"{label} must be a local non-UNC file path")
        if _DRIVE_REL_RE.match(variant):
            raise ValueError(f"{label} must not be a drive-relative path")
        if ":" in variant and (not _DRIVE_ABS_RE.match(variant) or ":" in variant[2:]):
            raise ValueError(f"{label} must not contain NTFS alternate data streams or device colons")

    raw_segments = [seg for seg in re.split(r"[\\/]+", candidate) if seg]
    win_parts = list(PureWindowsPath(candidate).parts)
    for idx, comp in enumerate((*raw_segments, *win_parts)):
        if comp in (".", "..") or (idx == 0 and re.fullmatch(r"[A-Za-z]:[\\/]?", comp)):
            continue
        if re.fullmatch(r"[A-Za-z]:[\\/]?", comp):
            continue
        stem = comp.split(".", 1)[0].rstrip(" .").upper()
        trimmed = comp.rstrip(" .").upper()
        if stem in _WIN32_RESERVED_DEVICES or trimmed in _WIN32_RESERVED_DEVICES:
            raise ValueError(f"{label} must not reference a reserved Windows device name")


def _check_component_not_symlink_or_reparse(path_str: str, *, label: str) -> None:
    try:
        st = os.lstat(path_str)
    except FileNotFoundError:
        return
    except OSError as exc:
        raise ValueError(f"cannot inspect {label}") from exc
    if stat.S_ISLNK(st.st_mode) or (int(getattr(st, "st_file_attributes", 0) or 0) & _REPARSE_FLAG):
        raise ValueError(f"{label} must not traverse a symlink or reparse point")


def _validate_local_file_path(path: Path | str, *, label: str, must_exist: bool) -> Path:
    """Reject UNC/device paths, ADS, reserved Win32 names, symlinks, and junctions before use."""
    if not isinstance(path, (Path, str)):
        raise TypeError(f"invalid {label}")
    raw = str(path)
    if not raw or not raw.strip() or any(ord(c) < 32 for c in raw):
        raise ValueError(f"{label} must be a valid non-empty local file path")
    if "://" in raw:
        raise ValueError(f"{label} must be a local non-UNC file path")

    # Pure-lexical checks run BEFORE any os.lstat / os.path.realpath filesystem probe.
    _assert_lexical_local_path(raw, label=label)
    nt_abs = ntpath.abspath(raw)
    _assert_lexical_local_path(nt_abs, label=label)

    p_raw = Path(raw)
    if not p_raw.is_absolute():
        parts = p_raw.parts
        if parts:
            acc = parts[0]
            _check_component_not_symlink_or_reparse(acc, label=label)
            for part in parts[1:]:
                acc = os.path.join(acc, part)
                _check_component_not_symlink_or_reparse(acc, label=label)

    abs_cand = Path(os.path.abspath(raw))
    _assert_lexical_local_path(str(abs_cand), label=label)
    for comp in (*reversed(abs_cand.parents), abs_cand):
        _check_component_not_symlink_or_reparse(str(comp), label=label)

    resolved = Path(os.path.realpath(str(abs_cand)))
    _assert_lexical_local_path(str(resolved), label=label)
    _check_component_not_symlink_or_reparse(str(resolved), label=label)

    if must_exist:
        try:
            st = os.lstat(str(resolved))
        except FileNotFoundError as exc:
            raise ValueError(f"{label} does not exist") from exc
        except OSError as exc:
            raise ValueError(f"cannot open {label}") from exc
        if stat.S_ISLNK(st.st_mode) or (int(getattr(st, "st_file_attributes", 0) or 0) & _REPARSE_FLAG):
            raise ValueError(f"{label} must not traverse a symlink or reparse point")
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"{label} must name a regular file")
    elif os.path.lexists(str(resolved)):
        st = os.lstat(str(resolved))
        if stat.S_ISLNK(st.st_mode) or (int(getattr(st, "st_file_attributes", 0) or 0) & _REPARSE_FLAG):
            raise ValueError(f"{label} must not traverse a symlink or reparse point")
        if stat.S_ISDIR(st.st_mode):
            raise ValueError(f"{label} must name a file, not a directory")
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"{label} must name a regular file")
    return resolved


def _resolve_api_key_from_env(api_key_env: str | None) -> tuple[str | None, str | None]:
    """Validate `--api-key-env` as an env-var identifier and sanitize the bearer token."""
    if api_key_env is None:
        return None, None
    if not isinstance(api_key_env, str) or not _ENV_NAME_RE.fullmatch(api_key_env):
        # Never echo `api_key_env` in case the caller mistakenly passed a raw secret value.
        raise ValueError("--api-key-env must be a valid environment variable name (e.g. OPENAI_API_KEY)")
    raw_secret = os.environ.get(api_key_env)
    if raw_secret is None:
        return None, None
    cleaned = raw_secret.strip()
    if not cleaned:
        return None, raw_secret
    if any(ord(c) <= 32 or ord(c) >= 127 for c in cleaned):
        raise ValueError("configured API key environment variable contains invalid header characters")
    return cleaned, raw_secret


def extract_code(answer: str) -> str:
    """Choose one block, preferring explicitly marked Python over plain fences."""
    plain = None
    lines = answer.splitlines(keepends=True)
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        if not line.startswith(("```", "~~~")):
            continue
        marker = line[:3]
        lang = line[3:].strip().lower()
        start = i
        while i < len(lines) and not lines[i].strip().startswith(marker):
            i += 1
        block = "".join(lines[start:i])
        i += 1
        if lang in ("python", "py", "python3"):
            return textwrap.dedent(block).strip("\r\n")
        if not lang and plain is None:
            plain = block
    if plain is None and not any(s.lstrip().startswith(("```", "~~~")) for s in lines):
        plain = answer
    return textwrap.dedent(plain or "").strip("\r\n")


def endpoint_url(value: str) -> str:
    if "://" not in value:
        value = "http://" + value
    url = urlsplit(value)
    if (
        url.scheme not in ("http", "https")
        or not url.hostname
        or url.username is not None
        or url.query
        or url.fragment
        or url.port == 0
    ):
        raise ValueError("use an HTTP(S) base URL or completions URL without credentials/query")
    path = url.path.rstrip("/") or "/v1"
    if not path.endswith("/completions"):
        path += "/chat/completions"
    return url._replace(path=path).geturl()


def query(endpoint, prompt, *, model, max_tokens, request_timeout, key):
    """One POST, no redirects or retries. Never propagate a response body or bearer key in errors."""
    clean_key: str | None = None
    if key is not None:
        if not isinstance(key, str):
            raise TypeError("invalid authorization credential")
        stripped = key.strip()
        if stripped:
            if any(ord(c) <= 32 or ord(c) >= 127 for c in stripped):
                raise ValueError("invalid authorization credential")
            clean_key = stripped

    url = urlsplit(endpoint)
    chat = url.path.endswith("/chat/completions")
    instruction = "Return only a complete Python solution including the function definition."
    body = {"model": model, "temperature": 0, "n": 1, "stream": False, "max_tokens": max_tokens}
    if chat:
        body["messages"] = [{"role": "user", "content": instruction + "\n\n" + prompt}]
    else:
        body["prompt"] = instruction + "\n\n" + prompt
    headers = {"Content-Type": "application/json"}
    if clean_key:
        headers["Authorization"] = "Bearer " + clean_key
    connection = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    client = connection(url.hostname, url.port, timeout=request_timeout)
    try:
        client.request("POST", url.path, json.dumps(body).encode("utf-8"), headers)
        with client.getresponse() as response:
            if response.status != 200:
                raise ValueError("HTTP failure")
            content = response.read(MAX_RESPONSE + 1)
            if len(content) > MAX_RESPONSE:
                raise ValueError("oversize response")
        # JSON parsers may accept deep arrays or reject them with RecursionError
        # depending on the interpreter/platform. Validate the completion envelope
        # explicitly so malformed responses fail alike without exposing payloads.
        try:
            payload = json.loads(content)
        except (ValueError, UnicodeError, RecursionError):
            raise ValueError("invalid completion response") from None
        choices = payload.get("choices") if isinstance(payload, dict) else None
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise ValueError("invalid completion response")
        choice = choices[0]
        if chat:
            message = choice.get("message")
            answer = message.get("content") if isinstance(message, dict) else None
        else:
            answer = choice.get("text")
        if not isinstance(answer, str):
            raise ValueError("invalid completion response")
        return answer
    except TimeoutError:
        raise TimeoutError("request timed out") from None
    except TypeError as exc:
        raise TypeError(_redact_secret(str(exc), key, clean_key)) from None
    except (
        ValueError,
        KeyError,
        IndexError,
        UnicodeError,
        RecursionError,
        http.client.HTTPException,
    ) as exc:
        msg = _redact_secret(str(exc), key, clean_key)
        raise ValueError(msg or "HTTP failure") from None
    except OSError as exc:
        raise OSError(_redact_secret(str(exc), key, clean_key)) from None
    finally:
        client.close()


@dataclass
class Task:
    benchmark: str
    task_id: str
    prompt: str
    entry_point: str
    signature: str
    setup: str
    checks: list[str]
    test_format: str
    vectors: dict | None = None

    def public_prompt(self):
        if self.signature:
            return self.prompt.rstrip() + "\n\nRequired interface: " + self.signature
        return self.prompt

    @property
    def execution_only(self):
        # EvalPlus's exceptional Mbpp/164 oracle checks only that calls finish.
        # Restrict it to the identified native task and flag it in the report.
        return (
            self.vectors is not None
            and self.benchmark.startswith("mbpp")
            and self.task_id.lower() == "mbpp/164"
            and self.entry_point == "are_equivalent"
        )


def source(value, field):
    if isinstance(value, list) and all(isinstance(line, str) for line in value):
        value = "\n".join(value)
    if not isinstance(value, str):
        raise TypeError(f"invalid {field}")
    return value


def mbpp_interface(row, entry):
    """Expose just the tested interface, never the implementation or examples."""
    code = row.get("code", "")
    checks = source(row.get("test_list") or "", "test_list")
    calls = [
        node.func.id
        for node in ast.walk(ast.parse(checks))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    ]
    defs = {}
    if code and isinstance(code, str):
        try:
            defs = {fn.name: fn for fn in ast.parse(code).body if isinstance(fn, ast.FunctionDef)}
        except SyntaxError:
            pass  # Some exports have broken references and valid executable tests.
    if not entry:
        entry = next((name for name in calls if name in defs), "")
        if not entry and len(defs) == 1:
            entry = next(iter(defs))
        if not entry:
            entry = next((name for name in calls if name not in vars(builtins)), "")
    if entry in defs:
        return entry, f"def {entry}({ast.unparse(defs[entry].args)}):"
    return entry, row.get("signature") or entry


def prepare_task(row, benchmark):
    if not isinstance(row, dict):
        raise TypeError("each task must be a JSON object")
    task_id = row.get("task_id", row.get("id"))
    if type(task_id) not in (str, int) or not str(task_id).strip():
        raise ValueError("missing task_id")
    prompt = row.get("prompt") or row.get("text")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(f"{task_id}: missing prompt or text")
    plus = benchmark.endswith("+")
    mbpp = benchmark.startswith("mbpp")
    entry = row.get("entry_point", "")
    signature = ""
    if not isinstance(entry, str):
        raise TypeError(f"{task_id}: invalid entry_point")
    if mbpp:
        entry, signature = mbpp_interface(row, entry)
    if not entry.isidentifier() or keyword.iskeyword(entry) or not isinstance(signature, str):
        raise ValueError(f"{task_id}: provide a valid entry_point")
    setup = "\n".join(source(row.get(k) or "", k) for k in ("test_imports", "test_setup_code"))
    task = Task(benchmark, str(task_id), prompt, entry, signature, setup, [], "")
    if "base_input" in row or "plus_input" in row:
        keys = ["base_input", "plus_input"] if plus else ["base_input"]
        groups = [row.get(k) for k in keys]
        if any(
            not isinstance(g, list) or not g or not all(isinstance(a, list) for a in g)
            for g in groups
        ):
            raise ValueError(f"{task_id}: expected nonempty argument lists for {keys}")
        ref = row.get("canonical_solution") or row.get("code")
        atol = row.get("atol", 0)
        if (
            not isinstance(ref, str)
            or not ref.strip()
            or type(atol) not in (int, float)
            or not math.isfinite(atol)
            or atol < 0
        ):
            raise ValueError(f"{task_id}: invalid reference or atol")
        task.vectors = {"reference": ref, "groups": groups, "atol": atol}
        task.test_format = "+".join(keys)
        return task
    # EvalPlus MBPP exports carry a complete harness in test. Their test_list
    # contains the original examples and is not the Plus oracle.
    base = (
        "test_list" if mbpp and row.get("test_list") and not (plus and row.get("test")) else "test"
    )
    if base not in row and "official_tests" in row:
        base = "official_tests"
    fields = [base]
    if plus:
        extra = next((k for k in ("plus_test", "test_plus", "plus_test_list") if k in row), None)
        if extra:
            fields.append(extra)
        elif base != "test":
            raise ValueError(f"{task_id}: missing Plus tests")
    for field_name in fields:
        check = source(row.get(field_name, ""), field_name)
        if not check.strip():
            raise ValueError(f"{task_id}: missing {field_name}")
        task.checks.append(check)
    task.test_format = "+".join(fields)
    return task


def load_tasks(path: Path, benchmark: str, limit=None):
    safe_path = _validate_local_file_path(path, label="data path", must_exist=True)
    open_flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(safe_path), open_flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError("data path must name a regular file")
        raw_stream = os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise

    with raw_stream:
        is_gz = safe_path.suffix.lower() == ".gz"
        plain = safe_path.with_suffix("") if is_gz else safe_path
        byte_reader = gzip.GzipFile(fileobj=raw_stream, mode="rb") if is_gz else raw_stream
        with byte_reader:
            data = io.TextIOWrapper(byte_reader, encoding="utf-8-sig")
            if plain.suffix.lower() == ".json":
                rows = json.load(data)
                if isinstance(rows, dict):
                    rows = rows.get("tasks", [rows])
                if not isinstance(rows, list):
                    raise ValueError("expected a JSON array or a tasks object")
            else:
                rows = [json.loads(line) for line in data if line.strip()]
            tasks, seen = [], set()
            for row in rows:
                task = prepare_task(row, benchmark)
                if task.task_id in seen:
                    raise ValueError(f"duplicate task_id {task.task_id}")
                seen.add(task.task_id)
                tasks.append(task)
                if limit is not None and len(tasks) == limit:
                    break
    if not tasks:
        raise ValueError("empty dataset")
    return tasks


# --- Parent-side Win32 Job Object containment for venv + worker trees -----
_WIN32_LOCK = threading.Lock()

if os.name == "nt":
    import ctypes as _ctypes
    from ctypes import wintypes as _wintypes

    class _ThreadEntry(_ctypes.Structure):
        _fields_ = [
            ("dwSize", _wintypes.DWORD),
            ("cntUsage", _wintypes.DWORD),
            ("th32ThreadID", _wintypes.DWORD),
            ("th32OwnerProcessID", _wintypes.DWORD),
            ("tpBasePri", _wintypes.LONG),
            ("tpDeltaPri", _wintypes.LONG),
            ("dwFlags", _wintypes.DWORD),
        ]

    class _ParentBasicLimits(_ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", _ctypes.c_int64),
            ("PerJobUserTimeLimit", _ctypes.c_int64),
            ("LimitFlags", _wintypes.DWORD),
            ("MinimumWorkingSetSize", _ctypes.c_size_t),
            ("MaximumWorkingSetSize", _ctypes.c_size_t),
            ("ActiveProcessLimit", _wintypes.DWORD),
            ("Affinity", _ctypes.c_size_t),
            ("PriorityClass", _wintypes.DWORD),
            ("SchedulingClass", _wintypes.DWORD),
        ]

    class _ParentExtendedLimits(_ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _ParentBasicLimits),
            ("IoInfo", _ctypes.c_uint64 * 6),
            ("ProcessMemoryLimit", _ctypes.c_size_t),
            ("JobMemoryLimit", _ctypes.c_size_t),
            ("PeakProcessMemoryUsed", _ctypes.c_size_t),
            ("PeakJobMemoryUsed", _ctypes.c_size_t),
        ]


@functools.lru_cache(maxsize=1)
def _load_win32():
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.SetErrorMode.argtypes = [wintypes.UINT]
    k32.SetErrorMode.restype = wintypes.UINT
    k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k32.SetInformationJobObject.restype = wintypes.BOOL
    k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    k32.AssignProcessToJobObject.restype = wintypes.BOOL
    k32.TerminateJobObject.argtypes = [wintypes.HANDLE, ctypes.c_uint]
    k32.TerminateJobObject.restype = wintypes.BOOL
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL
    k32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    k32.Thread32First.argtypes = [wintypes.HANDLE, ctypes.POINTER(_ThreadEntry)]
    k32.Thread32First.restype = wintypes.BOOL
    k32.Thread32Next.argtypes = [wintypes.HANDLE, ctypes.POINTER(_ThreadEntry)]
    k32.Thread32Next.restype = wintypes.BOOL
    k32.OpenThread.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.OpenThread.restype = wintypes.HANDLE
    k32.ResumeThread.argtypes = [wintypes.HANDLE]
    k32.ResumeThread.restype = wintypes.DWORD

    ntdll = ctypes.WinDLL("ntdll")
    ntdll.NtResumeProcess.argtypes = [wintypes.HANDLE]
    ntdll.NtResumeProcess.restype = ctypes.c_long
    return k32, ntdll


def _win32():
    with _WIN32_LOCK:
        return _load_win32()


def _assign_parent_job(proc: subprocess.Popen, memory_bytes: int):
    import ctypes

    handle = getattr(proc, "_handle", None)
    if handle is None:
        return None
    k32, _ = _win32()
    for _ in range(3):
        job = None
        try:
            job = k32.CreateJobObjectW(None, None)
            if not job:
                continue
            limits = _ParentExtendedLimits()
            # KILL_ON_JOB_CLOSE | DIE_ON_UNHANDLED_EXCEPTION | JOB_MEMORY | PROCESS_MEMORY | ACTIVE_PROCESS
            limits.BasicLimitInformation.LimitFlags = 0x2000 | 0x0400 | 0x0200 | 0x0100 | 0x0008
            limits.BasicLimitInformation.ActiveProcessLimit = 8
            limits.ProcessMemoryLimit = int(memory_bytes)
            limits.JobMemoryLimit = int(memory_bytes)
            if k32.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits)) and (
                k32.AssignProcessToJobObject(job, int(handle))
            ):
                assigned = job
                job = None
                return assigned
        except (OSError, AttributeError, ValueError):
            pass
        finally:
            if job:
                k32.CloseHandle(job)
        time.sleep(0.02)
    return None


def _resume_suspended(pid: int, handle: int) -> None:
    import ctypes

    k32, ntdll = _win32()
    with suppress(OSError, AttributeError):
        if ntdll.NtResumeProcess(handle) == 0:
            return
    snap = k32.CreateToolhelp32Snapshot(0x4, 0)
    if snap is None or snap == ctypes.c_void_p(-1).value:
        raise OSError("CreateToolhelp32Snapshot failed")
    resumed = 0
    try:
        entry = _ThreadEntry()
        entry.dwSize = ctypes.sizeof(entry)
        more = k32.Thread32First(snap, ctypes.byref(entry))
        while more:
            if entry.th32OwnerProcessID == pid:
                th = k32.OpenThread(0x0002, False, entry.th32ThreadID)
                if th:
                    try:
                        if k32.ResumeThread(th) != 0xFFFFFFFF:
                            resumed += 1
                    finally:
                        k32.CloseHandle(th)
            more = k32.Thread32Next(snap, ctypes.byref(entry))
    finally:
        k32.CloseHandle(snap)
    if resumed == 0:
        raise OSError(f"could not resume worker {pid}")


# Everything below that compiles or runs a solution, test or reference lives
# in the disposable worker, never in the endpoint client.
class GuardError(PermissionError):
    pass


def windows_limits(memory):
    """A non-inheritable, single-process job. The OS closes it on worker exit."""
    import ctypes as c
    from ctypes import wintypes as w

    kernel, _ = _win32()
    kernel.SetErrorMode(_SEM_NO_CRASH_DIALOGS)  # no critical-error or crash dialogs
    job = kernel.CreateJobObjectW(None, None)
    limits = _ParentExtendedLimits()
    limits.BasicLimitInformation.LimitFlags = 0x0008 | 0x0100 | 0x0400 | 0x2000
    limits.BasicLimitInformation.ActiveProcessLimit = 1
    limits.ProcessMemoryLimit = memory
    if (
        not job
        or not kernel.SetInformationJobObject(job, 9, c.byref(limits), c.sizeof(limits))
        or not kernel.AssignProcessToJobObject(job, w.HANDLE(-1))
    ):
        if job:
            kernel.CloseHandle(job)
        raise c.WinError(c.get_last_error())


def worker_limits(memory_mb):
    memory = memory_mb * 1024**2
    if os.name == "nt":
        windows_limits(memory)
    else:
        import resource

        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        resource.setrlimit(resource.RLIMIT_AS, (memory, memory))


def install_guard(
    *,
    nonce: str | None = None,
    verdict_path: str | None = None,
    worker_code: object | None = None,
):
    """Reduce accidental side effects and vault the post-grade authenticated verdict commit."""
    roots = tuple(os.path.normcase(os.path.abspath(p)) + os.sep for p in sys.path if p)
    blocked = (
        "socket.",
        "subprocess.",
        "ctypes.",
        "winreg.",
        "os.spawn",
        "os.exec",
        "os.system",
        "os.fork",
        "os.startfile",
        "os.kill",
        "os.posix_spawn",
        "os.remove",
        "os.rename",
        "os.mkdir",
        "os.rmdir",
        "os.chdir",
        "os.link",
        "os.symlink",
        "os.truncate",
        "os.chmod",
        "os.putenv",
        "os.unsetenv",
    )
    blocked_exact = frozenset(
        {
            "sys._getframe",
            "sys._current_frames",
            "sys._current_exceptions",
            "gc.get_objects",
            "gc.get_referrers",
            "gc.get_referents",
            "code.__new__",
            "function.__new__",
        }
    )
    os_open = os.open
    os_write = os.write
    os_close = os.close
    getframe = sys._getframe
    verdict_flags = (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_EXCL
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    in_hook = False
    committed = False

    def audit(event, args):
        nonlocal in_hook, committed
        if in_hook:
            return
        if event == "orrery.pass1.commit":
            if nonce is None or verdict_path is None or worker_code is None:
                raise GuardError(event)
            in_hook = True
            try:
                frame = getframe(1)
                ok_caller = (
                    frame.f_code is worker_code
                    and frame.f_back is not None
                    and frame.f_back.f_back is None
                )
                if ok_caller and not committed:
                    verdict_val = (
                        args[0]
                        if args and isinstance(args[0], str) and args[0] in VERDICTS
                        else "worker_error"
                    )
                    committed = True
                    fd = os_open(verdict_path, verdict_flags, 0o600)
                    try:
                        os_write(fd, f"{nonce}:{verdict_val}".encode("ascii"))
                    finally:
                        os_close(fd)
            finally:
                in_hook = False
            if not ok_caller:
                raise GuardError(event)
            return
        if event in blocked_exact or event.startswith(blocked):
            raise GuardError(event)
        if event == "import":
            module = args[0].split(".")[0]
            if (
                module not in sys.stdlib_module_names
                and module != "numpy"
                or module in {"tkinter", "_tkinter", "turtle", "webbrowser", "ctypes"}
            ):
                raise GuardError("import")
        if event == "open":
            path, _, flags = args
            if isinstance(path, int) or flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC):
                raise GuardError("write")
            full = os.path.normcase(os.path.abspath(os.fsdecode(path)))
            if not full.startswith(roots) or full.lower().endswith((".pt", ".safetensors", ".gguf")):
                raise GuardError("read")

    sys.addaudithook(audit)


def program(prompt, entry, code):
    """Accept full programs and HumanEval-style bodies, preserving prompt imports."""
    code = textwrap.dedent(code).strip("\r\n")
    try:
        tree = ast.parse(prompt.rstrip() + "\n    pass\n")
    except SyntaxError:
        return code  # e.g. a natural-language MBPP description
    target = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == entry), None)
    if not target:
        return code
    try:
        body = ast.parse(code).body
    except SyntaxError:
        return code  # let compile report it
    # Only returns outside function/class definitions identify a completion.
    # A complete but incorrectly named function must stay incorrectly named.
    pending = list(body)
    while pending:
        node = pending.pop()
        if isinstance(node, ast.Return):
            return prompt.rstrip() + "\n" + textwrap.indent(code, "    ") + "\n"
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            pending.extend(ast.iter_child_nodes(node))
    prefix = "".join(prompt.splitlines(keepends=True)[: target.lineno - 1])
    if code.startswith((prefix, "from __future__ import ")):
        return code
    return prefix + code


def harness(source_text):
    """Compile checks and instrument asserts so an uncalled suite cannot pass."""
    tree = ast.parse(source_text, "<tests>")
    defines_check = any(isinstance(n, ast.FunctionDef) and n.name == "check" for n in tree.body)
    top = [
        n
        for n in tree.body
        if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    ]
    calls_check = any(
        isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "check"
        for stmt in top
        for n in ast.walk(stmt)
    )
    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            # Preserve truth testing, evaluation order and the assertion message.
            marker = ast.Call(ast.Name("_pass1_assert", ast.Load()), [node.test], [])
            node.test = ast.copy_location(ast.fix_missing_locations(marker), node.test)
    return compile(tree, "<tests>", "exec", dont_inherit=True), defines_check and not calls_check


def mbpp_args(task_id, args):
    """Restore types lost in native MbppPlus JSON (EvalPlus data/mbpp.py)."""
    if not task_id.lower().startswith("mbpp/") or not task_id[5:].isdigit():
        return args
    i = int(task_id[5:])
    if i in {
        2,
        116,
        132,
        143,
        222,
        261,
        273,
        394,
        399,
        421,
        424,
        429,
        470,
        560,
        579,
        596,
        616,
        630,
        726,
        740,
        744,
        809,
    }:
        return list(map(tuple, args))
    if i in {63, 64, 70, 94, 120, 237, 272, 299, 400, 409, 417, 438, 473, 614, 780}:
        return [list(map(tuple, arg)) for arg in args]
    if i in {75, 413, 444, 753}:
        return [list(map(tuple, args[0])), args[1]]
    if i in {106, 750}:
        return [args[0], tuple(args[1])]
    if i in {250, 405, 446, 617, 720, 763, 808, 307}:
        return [tuple(args[0]), *args[1:]]
    if i in {259, 401, 445}:
        return [tuple(map(tuple, arg)) for arg in args]
    if i in {580, 615, 791, 278}:

        def freeze(a):
            return tuple(map(freeze, a)) if isinstance(a, list) else a

        return freeze(args)
    if i == 115:
        return [[set(x) if x else {} for x in args[0]]]
    if i == 124:
        return [float(args[0]), complex(args[1])]
    if i == 252:
        return [complex(args[0])]
    if i == 722:
        return [{k: tuple(v) for k, v in args[0].items()}, *args[1:]]
    return args


def matches(task, args, actual, expected):
    name = task.entry_point
    atol = task.vectors["atol"]
    if task.benchmark.startswith("mbpp"):
        if task.execution_only:
            return True
        if name == "sum_div" and actual == 0:
            return True
        if name == "surface_Area":
            edge, height = args
            alternate = round(edge**2 + 2 * edge * math.hypot(edge / 2, height))
            if abs(actual - alternate) <= atol:
                return True
        if name == "digit_distance_nums":
            a, b = map(str, args)
            width = max(len(a), len(b))
            alternate = sum(abs(int(x) - int(y)) for x, y in zip(a.zfill(width), b.zfill(width)))
            if actual == alternate:
                return True
        if name in {
            "similar_elements",
            "find_char_long",
            "common_in_nested_lists",
            "extract_singly",
            "larg_nnum",
            "intersection_array",
            "find_dissimilar",
            "Diff",
        }:
            return set(actual) == set(expected)
        if name in {"check_str", "text_match_three", "text_starta_endb"}:
            return (actual if isinstance(actual, bool) else actual is not None) == (
                expected is not None
            )
    elif name == "find_zero":
        return abs(sum(c * actual**i for i, c in enumerate(args[0]))) <= atol
    np = sys.modules.get("numpy")
    if np is not None and (isinstance(actual, np.ndarray) or isinstance(expected, np.ndarray)):
        if type(actual) is not type(expected) or actual.shape != expected.shape:
            return False
        if np.array_equal(actual, expected):
            return True
        if expected.dtype.kind not in "fciu" or actual.dtype.kind not in "fciu":
            return False
        tolerance = atol or (1e-6 if expected.dtype.kind in "fc" else 0)
        return bool(tolerance) and np.allclose(actual, expected, atol=tolerance, rtol=1e-7)
    if actual == expected:
        return True
    if not atol and (
        isinstance(expected, float)
        or isinstance(expected, (list, tuple))
        and expected
        and all(isinstance(x, float) for x in expected)
    ):
        atol = 1e-6

    def close(a, b):
        if type(a) is not type(b):
            return False
        if isinstance(b, (list, tuple)):
            return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
        return (
            isinstance(b, (int, float)) and math.isfinite(b) and abs(a - b) <= atol + 1e-7 * abs(b)
        )

    return bool(atol) and close(actual, expected)


def _execute(unit, namespace):
    if not (sys.flags.isolated and sys.flags.no_site and not sys.flags.optimize):
        raise RuntimeError("grading requires a dedicated isolated interpreter with asserts enabled")
    exec(unit, namespace)  # noqa: S102 - only called in the resource-limited child


def _grade(task, code):
    from copy import deepcopy

    phase = "harness"
    try:
        checks = [harness(block) for block in task.checks]
        setup = compile(task.setup, "<setup>", "exec", dont_inherit=True)
        namespace = {"__name__": "solution"}
        _execute(setup, namespace)
        original = namespace.get(task.entry_point)
        if task.vectors:
            reference = program(task.prompt, task.entry_point, task.vectors["reference"])
            gold = {"__name__": "reference"}
            _execute(setup, gold)
            _execute(compile(reference, "<reference>", "exec", dont_inherit=True), gold)
            oracle = gold[task.entry_point]
        phase = "candidate"
        candidate = program(task.prompt, task.entry_point, code)
        _execute(compile(candidate, "<candidate>", "exec", dont_inherit=True), namespace)
        fn = namespace.get(task.entry_point)
        if not callable(fn) or fn is original:
            return "missing_entry_point"

        def record_assert(value):
            nonlocal reached
            reached = True
            return value

        phase = "tests"
        for block, auto_call in checks:
            reached = False
            scope = dict(namespace, candidate=fn, __name__="__main__", _pass1_assert=record_assert)
            _execute(block, scope)
            if auto_call:
                scope["check"](fn)
            if not reached:
                return "harness_error"
        if task.vectors:
            for group in task.vectors["groups"]:
                for args in group:
                    phase = "harness"
                    if task.benchmark.startswith("mbpp"):
                        args = mbpp_args(task.task_id, args)
                    expected = oracle(*deepcopy(args))
                    phase = "tests"
                    if not matches(task, args, fn(*deepcopy(args)), expected):
                        return "assertion_error"
        return "passed"
    except GuardError:
        return "guard_error"
    except MemoryError:
        return "resource_limit"
    except BaseException as exc:  # noqa: BLE001 - classify even SystemExit in the worker
        if phase == "harness":
            return "harness_error"
        if isinstance(exc, SyntaxError):
            return "syntax_error"
        if isinstance(exc, AssertionError):
            return "assertion_error"
        return "runtime_error"


def _prepare_worker_session(worker_code) -> tuple[Task | None, str, str]:
    verdict_path = os.path.abspath("verdict")
    raw_bytes = Path("input.json").read_bytes()
    Path("input.json").unlink()
    data = json.loads(raw_bytes)
    del raw_bytes
    nonce = str(data.pop("nonce"))
    worker_limits(data["memory_mb"])
    task = Task(**data["task"])
    code = str(data["code"])
    lib_dirs = list(data["library_dirs"])
    del data
    # -S omits site customizations. Only expose the installed NumPy
    # dependency when the problem or solution needs it.
    material = [*task.checks, task.setup, task.prompt, code]
    if task.vectors:
        material.append(task.vectors["reference"])
    if any("numpy" in s for s in material):
        sys.path.extend(lib_dirs)
        try:
            import numpy  # noqa: F401
        except ImportError:
            install_guard(nonce=nonce, verdict_path=verdict_path, worker_code=worker_code)
            del nonce
            return None, "", "dependency_error"
    install_guard(nonce=nonce, verdict_path=verdict_path, worker_code=worker_code)
    del nonce
    return task, code, ""


def worker():
    if os.name == "nt":
        with suppress(OSError):
            _win32()[0].SetErrorMode(_SEM_NO_CRASH_DIALOGS)
    if not Path.cwd().name.startswith(".pass1-"):
        raise SystemExit(2)
    me = globals().pop("worker", None)
    prep = globals().pop("_prepare_worker_session")
    wcode = me.__code__ if me is not None else None
    del me
    audit_fn = sys.audit
    try:
        task, code, early_verdict = prep(wcode)
    except (OSError, ValueError, KeyError, TypeError, MemoryError):
        return
    finally:
        del prep, wcode
    if early_verdict:
        audit_fn("orrery.pass1.commit", early_verdict)
        return
    if task is None:
        audit_fn("orrery.pass1.commit", "worker_error")
        return
    verdict = _grade(task, code)
    audit_fn("orrery.pass1.commit", verdict)


VERDICTS = {
    "passed",
    "missing_entry_point",
    "assertion_error",
    "syntax_error",
    "runtime_error",
    "resource_limit",
    "guard_error",
    "harness_error",
    "worker_error",
    "dependency_error",
}


@contextmanager
def work_directory(base_dir: Path | str | None = None):
    """Create a disposable `.pass1-*` scratch directory under `tempfile` (never `tools/rsi/`)."""
    parent = str(base_dir) if base_dir is not None else None
    root = Path(tempfile.mkdtemp(prefix=".pass1-", dir=parent))
    try:
        yield root
    finally:
        for attempt in range(5):
            try:
                shutil.rmtree(root)
                break
            except FileNotFoundError:
                break
            except OSError:
                if attempt == 4:
                    shutil.rmtree(root, ignore_errors=True)
                else:
                    time.sleep(0.02)


def run_candidate(task, code, *, timeout=5.0, memory_mb=512, work_root: Path | None = None):
    """Enforce wall time and process-tree cleanup in the supervisor, independent of candidate behavior."""
    import sysconfig

    if not code.strip():
        return "empty_response"
    nonce = secrets.token_hex(16)
    payload = {
        "task": asdict(task),
        "code": code,
        "memory_mb": memory_mb,
        "nonce": nonce,
        "library_dirs": sorted({sysconfig.get_path(p) for p in ("purelib", "platlib")}),
    }
    script = Path(__file__).resolve()
    mem_bytes = max(32, int(memory_mb)) * 1024**2
    with work_directory(work_root) as root:
        temp = str(root)
        (root / "input.json").write_text(json.dumps(payload), encoding="utf-8")
        env = {k: os.environ[k] for k in ("SystemRoot", "WINDIR") if k in os.environ}
        env.update(
            CUDA_VISIBLE_DEVICES="-1",
            HIP_VISIBLE_DEVICES="-1",
            PYTHONDONTWRITEBYTECODE="1",
            ORRERY_DISABLE_MMAP="1",
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            HOME=temp,
            USERPROFILE=temp,
            TMP=temp,
            TEMP=temp,
            TMPDIR=temp,
        )
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if os.name == "nt":
            creationflags |= _CREATE_SUSPENDED
        proc = subprocess.Popen(
            [sys.executable, "-I", "-S", "-B", "-X", "utf8", str(script), "--_worker"],
            cwd=temp,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=(os.name != "nt"),
            creationflags=creationflags,
        )
        parent_job = None
        try:
            if os.name == "nt":
                parent_job = _assign_parent_job(proc, mem_bytes)
                if parent_job is None:
                    with suppress(OSError):
                        proc.kill()
                    return "worker_error"
                _resume_suspended(proc.pid, int(proc._handle))
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            return "timeout"
        finally:
            if os.name == "nt" and parent_job is not None:
                k32, _ = _win32()
                k32.TerminateJobObject(parent_job, 1)
                k32.CloseHandle(parent_job)
                parent_job = None
            elif os.name != "nt":
                with suppress(OSError):
                    os.killpg(proc.pid, signal.SIGKILL)
            if proc.poll() is None:
                with suppress(OSError):
                    proc.kill()
            with suppress(OSError, subprocess.SubprocessError):
                proc.wait(timeout=5)
        verdict = root / "verdict"
        if proc.returncode or not verdict.is_file() or verdict.stat().st_size > 80:
            return "worker_error"
        raw_verdict = verdict.read_bytes().decode("ascii", "replace")
        got_nonce, sep, value = raw_verdict.partition(":")
        if sep != ":" or not secrets.compare_digest(got_nonce, nonce) or value not in VERDICTS:
            return "worker_error"
        return value


def evaluate(tasks, args, *, resolved_key: str | None = None):
    results = []
    failures = Counter()
    digest = hashlib.sha256()
    key = resolved_key
    if key is None and getattr(args, "api_key_env", None):
        key, _ = _resolve_api_key_from_env(args.api_key_env)
    for task in tasks:
        digest.update(json.dumps(asdict(task), sort_keys=True).encode("utf-8") + b"\n")
        start = time.monotonic()
        try:
            answer = query(
                args.base_url,
                task.public_prompt(),
                model=args.model,
                max_tokens=args.max_tokens,
                request_timeout=args.request_timeout,
                key=key,
            )
        except TimeoutError:
            category = "request_timeout"
        except (
            OSError,
            ValueError,
            TypeError,
            IndexError,
            KeyError,
            RecursionError,
            http.client.HTTPException,
        ):
            category = "api_error"
        else:
            try:
                category = run_candidate(
                    task, extract_code(answer), timeout=args.timeout, memory_mb=args.memory_mb
                )
            except OSError:
                category = "worker_error"
        passed = category == "passed"
        if not passed:
            failures[category] += 1
        results.append(
            {
                "task_id": task.task_id,
                "passed": passed,
                "category": category,
                "test_format": task.test_format,
                "elapsed_s": round(time.monotonic() - start, 4),
            }
        )
        if task.execution_only:
            results[-1]["comparison"] = "execution_only"
    total = len(results)
    passed_count = total - sum(failures.values())
    return {
        "benchmark": args.benchmark,
        "model": args.model,
        "total": total,
        "passed": passed_count,
        "pass@1": passed_count / total,
        "error_categories": dict(failures),
        "results": results,
        "tasks_sha256": digest.hexdigest(),
        "settings": {
            "temperature": 0,
            "n": 1,
            "max_tokens": args.max_tokens,
            "timeout_s": args.timeout,
            "request_timeout_s": args.request_timeout,
            "memory_mb": args.memory_mb,
            "python": sys.version.split()[0],
            "api": "chat" if args.base_url.endswith("/chat/completions") else "completions",
        },
    }


def write_report(output, report, *, scrub_secret: str | None = None):
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if scrub_secret:
        text = _redact_secret(text, scrub_secret)
    if not output:
        sys.stdout.write(text)
        return
    safe_output = _validate_local_file_path(output, label="output path", must_exist=False)
    safe_output.parent.mkdir(parents=True, exist_ok=True)
    safe_output = _validate_local_file_path(output, label="output path", must_exist=False)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=safe_output.parent, encoding="utf-8", delete=False
    ) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(text)
            stream.close()
            _check_component_not_symlink_or_reparse(str(safe_output), label="output path")
            tmp.replace(safe_output)
        finally:
            tmp.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark",
        required=True,
        choices=BENCHMARKS,
        type=lambda s: s.lower().replace("_plus", "+").replace("plus", "+"),
    )
    parser.add_argument("--data", required=True, type=Path, help="trusted JSON, JSONL, or .gz file")
    parser.add_argument("--model", required=True, help="model ID advertised by the server")
    parser.add_argument(
        "--base-url",
        "--endpoint",
        default=DEFAULT_URL,
        help=f"base URL or full completions URL (default {DEFAULT_URL})",
    )
    parser.add_argument(
        "--api-key-env", help="optional name of environment variable holding bearer key"
    )
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument(
        "--request-timeout", type=float, default=60, help="HTTP socket timeout in seconds"
    )
    parser.add_argument("--timeout", type=float, default=5, help="wall seconds per grading process")
    parser.add_argument("--memory-mb", type=int, default=512, help="worker memory limit in MiB")
    parser.add_argument("--limit", type=int, help="evaluate the first N rows")
    parser.add_argument("--output", type=Path, help="write JSON here (default stdout)")
    args = parser.parse_args(argv)
    raw_secret: str | None = None
    try:
        resolved_key, raw_secret = _resolve_api_key_from_env(args.api_key_env)
        if not all(math.isfinite(x) and x > 0 for x in (args.timeout, args.request_timeout)):
            raise ValueError("timeouts must be finite and positive")
        if (
            args.limit is not None
            and args.limit <= 0
            or args.max_tokens <= 0
            or not 1 <= args.memory_mb <= 2**30
            or not args.model.strip()
        ):
            raise ValueError("use a model ID and positive limits")
        args.base_url = endpoint_url(args.base_url)
        safe_data = _validate_local_file_path(args.data, label="data path", must_exist=True)
        if args.output:
            safe_out = _validate_local_file_path(args.output, label="output path", must_exist=False)
            if safe_out in (safe_data, Path(__file__).resolve()):
                raise ValueError("output must differ from input and runner")
        tasks = load_tasks(args.data, args.benchmark, args.limit)
        report = evaluate(tasks, args, resolved_key=resolved_key)
        write_report(args.output, report, scrub_secret=raw_secret)
    except (OSError, TypeError, ValueError, SyntaxError, OverflowError) as exc:
        bad_arg_secret = (
            args.api_key_env
            if isinstance(args.api_key_env, str) and not _ENV_NAME_RE.fullmatch(args.api_key_env)
            else None
        )
        parser.error(_redact_secret(str(exc), raw_secret, bad_arg_secret))
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--_worker"]:
        worker()
    else:
        raise SystemExit(main())
