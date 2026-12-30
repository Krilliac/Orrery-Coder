"""CPU-only, stdlib RLVR scoring for one Orrery-MoE prompt group at a time.

Use ``score_group(MathTask(...), completions)`` or ``score_group(CodeTask(...), ...)``.
No checkpoint, tokenizer, tensor library, or model is needed.

Reward-Execution Isolation Boundary (``ISOLATION_BOUNDARY``):
- ``CodeTask`` / ``code_reward`` evaluates untrusted model rollouts strictly inside a
  restricted pure-stdlib AST subset interpreter (``_Interpreter``) running in a fresh
  ``python -I -S -B`` worker subprocess with ``CUDA_VISIBLE_DEVICES=-1``,
  ``HIP_VISIBLE_DEVICES=-1``, ``PYTHONDONTWRITEBYTECODE=1``, and ``ORRERY_DISABLE_MMAP=1``.
- Submitted source is NEVER compiled to Python bytecode or passed to ``exec``/``eval``,
  and has zero language surface for ``import``, attribute access (``.`` / dunders),
  reflection, callbacks, file I/O, or network sockets.
- Process containment enforces wall-clock timeouts, bounded 64 KiB stdout/stderr pipe
  draining, temporary scratch directories under ``tempfile`` (never inside the source
  tree), Windows Job Object memory/process-tree quotas with crash-dialog suppression
  (``SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX`` + ``DIE_ON_UNHANDLED_EXCEPTION``),
  and POSIX ``RLIMIT_AS`` / ``RLIMIT_CORE`` + process-group ``SIGKILL`` cleanup.
- Arbitrary general-purpose CPython execution is intentionally outside this boundary and
  must use an external OS container / VM execution backend.
"""

from __future__ import annotations

import ast
import functools
import io
import json
import logging
import math
import operator
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, BinaryIO

_LOG = logging.getLogger(__name__)
_MAX_RESPONSE = 65_536
_OPEN, _CLOSE = "<think>", "</think>"

ISOLATION_BOUNDARY = "restricted_ast_subprocess_job"
DEFAULT_WORKER_MAX_MEMORY_MB = 256
_MAX_WORKER_CAPTURE_BYTES = 64 * 1024
_CREATE_SUSPENDED = 0x00000004
_SEM_NO_CRASH_DIALOGS = 0x0001 | 0x0002 | 0x8000


def _finite(value: float, name: str, *, minimum: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise TypeError(f"{name} must be numeric")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is out of range") from exc
    if not math.isfinite(number) or number < minimum:
        raise ValueError(f"invalid {name}")
    return number


def _validate_memory_mb(max_memory_mb: int) -> int:
    if type(max_memory_mb) is not int or not 32 <= max_memory_mb <= 4096:
        raise ValueError("max_memory_mb must be an integer in [32, 4096]")
    return max_memory_mb


@dataclass(frozen=True)
class FormatResult:
    valid: bool
    answer: str = field(default="", repr=False)
    length_penalty: float = 0.0
    repeated: bool = False

    @property
    def score(self) -> float:
        return 1.0 - self.length_penalty if self.valid and not self.repeated else 0.0


def _looping(text: str, n: int) -> bool:
    # Detect both word loops and long, unspaced runs. Ignore isolated idioms.
    words = re.findall(r"\w+|[^\w\s]", text.casefold())
    if any(len(word) >= 32 and len({word[i : i + 4] for i in range(len(word) - 3)}) <= 4 for word in words):
        return True
    count = len(words) - n + 1
    if count < 2 * n:
        return False
    grams = Counter(tuple(words[i : i + n]) for i in range(count))
    return max(grams.values()) >= 3 and 2 * len(grams) <= count


def verify_format(
    completion: str,
    *,
    max_chars: int = 4096,
    ngram_size: int = 4,
    include_reasoning: bool = True,
) -> FormatResult:
    """Check a single leading thought and a final answer. Never return the thought.

    The linear overrun penalty saturates at twice the soft character budget.
    Set include_reasoning=False for answer-only shaping. A hard input bound
    applies to the entire response in either mode.
    """
    if type(max_chars) is not int or max_chars < 1:
        raise ValueError("max_chars must be a positive integer")
    if type(ngram_size) is not int or not 1 <= ngram_size <= 16:
        raise ValueError("ngram_size must be in [1, 16]")
    if not isinstance(completion, str) or len(completion) > _MAX_RESPONSE:
        return FormatResult(False)
    text = completion.strip()
    if text.endswith("<|im_end|>"):
        text = text.removesuffix("<|im_end|>").rstrip()
    if not text.startswith(_OPEN) or any(
        token in text for token in ("<|im_start|>", "<|im_end|>", "<bos>", "<eos>")
    ):
        return FormatResult(False)
    if text.count(_OPEN) != 1 or text.count(_CLOSE) != 1:
        return FormatResult(False)
    thought, _, answer = text[len(_OPEN) :].partition(_CLOSE)
    answer = answer.strip()
    if not thought.strip() or not answer:
        return FormatResult(False)
    length = len(text if include_reasoning else answer)
    penalty = min(1.0, max(0, length - max_chars) / max_chars)
    repeated = _looping(answer, ngram_size) or (include_reasoning and _looping(thought, ngram_size))
    return FormatResult(True, answer, penalty, repeated)


# --- Exact arithmetic -----------------------------------------------------
# A polynomial is a sparse map from sorted variable factors to rational
# coefficients. No submitted expression is passed to eval or a CAS parser.
_Number = int | float | Fraction | str
_Poly = dict[tuple[str, ...], Fraction]
_TOKEN = re.compile(
    r"\s*([0-9]+(?:\.[0-9]*)?(?:[eE][+-]?[0-9]+)?|\.[0-9]+(?:[eE][+-]?[0-9]+)?"
    r"|[A-Za-z]+|\\(?:d?frac|sqrt|pi)|\*\*|[()+*/^{}-])"
)


def _put(poly: _Poly, key: tuple[str, ...], coefficient: Fraction) -> None:
    if len(key) > 32 or max(coefficient.numerator.bit_length(), coefficient.denominator.bit_length()) > 4096:
        raise ValueError("algebra limit exceeded")
    if coefficient:
        poly[key] = coefficient
        if len(poly) > 128:
            raise ValueError("too many terms")
    else:
        poly.pop(key, None)


def _constant(value: Fraction) -> _Poly:
    out: _Poly = {}
    _put(out, (), value)
    return out


def _scalar(poly: _Poly) -> Fraction:
    if poly.keys() - {()}:
        raise ValueError("expected a scalar")
    return poly.get((), Fraction(0))


def _mul(left: _Poly, right: _Poly) -> _Poly:
    result: _Poly = {}
    for a, x in left.items():
        for b, y in right.items():
            key = tuple(sorted(a + b))
            _put(result, key, result.get(key, 0) + x * y)
    return result


def _combine(left: _Poly, op: str, right: _Poly) -> _Poly:
    if op in ("+", "-"):
        result = left.copy()
        for key, coefficient in right.items():
            _put(result, key, result.get(key, 0) + (coefficient if op == "+" else -coefficient))
        return result
    if op == "*":
        return _mul(left, right)
    if op == "/":
        return _mul(left, _constant(1 / _scalar(right)))
    power = _scalar(right)
    if power.denominator != 1 or abs(power) > 16 or (not left and not power):
        raise ValueError("unsupported exponent")
    if power < 0:
        return _constant(_scalar(left) ** int(power))
    result = _constant(Fraction(1))
    for _ in range(int(power)):
        result = _mul(result, left)
    return result


class _Expression:
    """Bounded arithmetic parser. Decimal literals retain their exact spelling."""

    def __init__(self, text: str):
        self.tokens: list[str] = []
        self.pos = 0
        self.decimal = False
        at = 0
        while at < len(text):
            match = _TOKEN.match(text, at)
            if not match or len(self.tokens) >= 128:
                raise ValueError("invalid expression")
            token = match[1]
            if token.isalpha() and len(token) > 1 and token not in ("pi", "sqrt"):
                raise ValueError("unsupported symbol")
            if (
                self.tokens
                and self.tokens[-1][0] in ".0123456789"
                and (token.isalpha() or token in ("(", r"\pi"))
            ):
                if token in ("e", "E"):
                    raise ValueError("incomplete scientific notation")
                self.tokens.append("*")  # 2x, 2(x+1)
            self.tokens.append(token)
            at = match.end()
        self.tokens.append("")

    def take(self, expected: str | None = None) -> str:
        token = self.tokens[self.pos]
        if not token or (expected is not None and token != expected):
            raise ValueError("unexpected token")
        self.pos += 1
        return token

    def group(self, opening: str) -> _Poly:
        self.take(opening)
        result = self.parse()
        self.take(")" if opening == "(" else "}")
        return result

    def parse(self, precedence: int = 0) -> _Poly:
        token = self.take()
        if token in ("+", "-"):
            left = self.parse(3)
            if token == "-":
                left = {k: -v for k, v in left.items()}
        elif token == "(":
            left = self.parse()
            self.take(")")
        elif token in (r"\frac", r"\dfrac"):
            left = _combine(self.group("{"), "/", self.group("{"))
        elif token in (r"\sqrt", "sqrt"):
            value = _scalar(self.group("{" if token.startswith("\\") else "("))
            root = Fraction(math.isqrt(value.numerator), math.isqrt(value.denominator))
            if root * root != value:
                raise ValueError("non-rational square root")
            left = _constant(root)
        elif token.isalpha() or token == r"\pi":
            left = {(token.lstrip("\\"),): Fraction(1)}
        elif token[0] in ".0123456789":
            if len(token) > 256 or abs(int(token.lower().partition("e")[2] or 0)) > 256:
                raise ValueError("number too large")
            self.decimal |= "." in token or "e" in token.lower()
            left = _constant(Fraction(token))
        else:
            raise ValueError("invalid factor")

        while True:
            op = self.tokens[self.pos]
            level = {"+": 1, "-": 1, "*": 2, "/": 2, "^": 3, "**": 3}.get(op, -1)
            if level < precedence:
                return left
            self.take()
            if level == 3 and self.tokens[self.pos] == "{":
                right = self.group("{")
            else:
                right = self.parse(level if level == 3 else level + 1)
            left = _combine(left, op, right)


def _math_value(value: _Number) -> tuple[_Poly, bool]:
    if type(value) in (int, Fraction):
        return _constant(Fraction(value)), False
    if type(value) is float and math.isfinite(value):
        return _constant(Fraction(str(value))), True
    if not isinstance(value, str) or len(value) > 4096:
        raise ValueError("invalid answer")
    text = re.sub(r"^(?:(?:final )?answer:|the answer is\s+)\s*", "", value.strip(), flags=re.IGNORECASE)
    if text.endswith(("}.", "$.", r"\).", r"\].")):
        text = text[:-1]
    for start, end in (("$$", "$$"), ("$", "$"), (r"\(", r"\)"), (r"\[", r"\]")):
        if text.startswith(start) and text.endswith(end):
            text = text[len(start) : -len(end)].strip()
            break
    if text.startswith(r"\boxed{") and text.endswith("}"):
        text = text[7:-1].strip()
    expression = _Expression(text)
    poly = expression.parse()
    if expression.tokens[expression.pos]:
        raise ValueError("trailing input")
    return poly, expression.decimal


def _equal_math(
    candidate: tuple[_Poly, bool], target: tuple[_Poly, bool], abs_tol: float, rel_tol: float
) -> bool:
    left, right = candidate[0], target[0]
    if left == right:
        return True
    if not (candidate[1] or target[1]) or (left.keys() | right.keys()) - {()}:
        return False
    a, b = _scalar(left), _scalar(right)
    return abs(a - b) <= max(Fraction(str(abs_tol)), Fraction(str(rel_tol)) * max(abs(a), abs(b)))


def verify_math(answer: _Number, expected: _Number, *, abs_tol: float = 1e-9, rel_tol: float = 1e-9) -> bool:
    """Compare rationals and polynomials exactly. Tolerate inexact scalar notation only."""
    abs_tol = _finite(abs_tol, "abs_tol")
    rel_tol = _finite(rel_tol, "rel_tol")
    try:
        return _equal_math(_math_value(answer), _math_value(expected), abs_tol, rel_tol)
    except (ArithmeticError, ValueError):
        return False


# --- Code verifier --------------------------------------------------------
# This is a small language interpreter, not Python with a filtered globals
# dictionary. Only data values cross the evaluation boundary. Imports, object
# access, callbacks, I/O and host function lookup are not language features.
_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_COMPARE = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}
_UNARY = {ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Not: operator.not_}
_BUILTINS = {
    "abs": abs,
    "min": min,
    "max": max,
    "sum": sum,
    "len": len,
    "range": range,
    "all": all,
    "any": any,
    "sorted": sorted,
    "round": round,
}
_FORBIDDEN_HOST_CALLS = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "open",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "input",
        "breakpoint",
    }
)
_ALLOWED = (
    ast.Module,
    ast.FunctionDef,
    ast.arguments,
    ast.arg,
    ast.Return,
    ast.If,
    ast.For,
    ast.While,
    ast.Pass,
    ast.Assign,
    ast.AugAssign,
    ast.Expr,
    ast.Assert,
    ast.Load,
    ast.Store,
    ast.Name,
    ast.Call,
    ast.Constant,
    ast.List,
    ast.Tuple,
    ast.Subscript,
    ast.Slice,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.And,
    ast.Or,
    ast.IfExp,
    ast.Compare,
    *_BINARY,
    *_COMPARE,
    *_UNARY,
)
_MAX_CODE = 16_384
_MAX_ITEMS = 4096
_FAILED, _REJECTED, _BAD_TESTS = 10, 11, 12


class _Unsupported(Exception):
    pass


def _bounded(value):
    """Keep data flat and bound allocations, including sequence repetition."""
    kind = type(value)
    if kind is int:
        ok = value.bit_length() <= 2048
    elif kind is float:
        ok = math.isfinite(value)
    elif kind in (str, range):
        ok = len(value) <= _MAX_ITEMS
    elif kind in (list, tuple):
        ok = len(value) <= _MAX_ITEMS and all(type(x) in (int, float, bool, str, type(None)) for x in value)
    else:
        ok = value is None or kind is bool
    if not ok:
        raise _Unsupported
    return value


def _binary(op, a, b):
    if op is ast.Pow and (type(b) is not int or abs(b) > 64):
        raise _Unsupported
    if op is ast.Mod and type(a) is str:
        raise _Unsupported
    if op is ast.Mult:
        for data, n in ((a, b), (b, a)):
            if type(data) in (str, tuple, list) and (type(n) is not int or len(data) * abs(n) > _MAX_ITEMS):
                raise _Unsupported
    return _bounded(_BINARY[op](a, b))


def _parse_suite(source: str, *, tests: bool) -> list[ast.stmt]:
    root = ast.parse(source)
    if not root.body or not all(
        isinstance(stmt, ast.Assert if tests else ast.FunctionDef) for stmt in root.body
    ):
        raise _Unsupported
    for i, node in enumerate(ast.walk(root)):
        if i >= 2048 or not isinstance(node, _ALLOWED):
            raise _Unsupported
        if isinstance(node, ast.Constant):
            _bounded(node.value)
        if isinstance(node, ast.Call) and (
            not isinstance(node.func, ast.Name)
            or node.keywords
            or node.func.id in _FORBIDDEN_HOST_CALLS
        ):
            raise _Unsupported
        if isinstance(node, ast.Expr) and not (
            isinstance(node.value, ast.Constant) and type(node.value.value) is str
        ):
            raise _Unsupported
        if isinstance(node, ast.FunctionDef):
            args = node.args
            names = [arg.arg for arg in args.args]
            if (
                node not in root.body
                or node.decorator_list
                or args.vararg
                or args.kwarg
                or args.kwonlyargs
                or args.posonlyargs
                or args.defaults
                or len(names) != len(set(names))
                or node.name in _BUILTINS
            ):
                raise _Unsupported
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.For)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if len(targets) != 1 or not isinstance(targets[0], ast.Name):
                raise _Unsupported
        if isinstance(node, ast.Assert) and not tests:
            raise _Unsupported
    return root.body


class _Return(Exception):
    def __init__(self, value):
        self.value = value


class _Interpreter:
    def __init__(self, functions):
        self.functions = {f.name: f for f in functions}
        if len(self.functions) != len(functions):
            raise _Unsupported
        self.calls = 0

    def call(self, name, args):
        if name in _BUILTINS:
            return _bounded(_BUILTINS[name](*args))
        function = self.functions[name]
        params = [arg.arg for arg in function.args.args]
        local = dict(zip(params, args, strict=True))
        self.calls += 1
        try:
            self.block(function.body, local)
        except _Return as result:
            return result.value
        return None

    def expr(self, node, local):
        def read(child):
            return self.expr(child, local)

        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return local[node.id]
        if isinstance(node, ast.Call):
            if node.func.id in local:
                raise _Unsupported
            return self.call(node.func.id, [read(arg) for arg in node.args])
        if isinstance(node, ast.BinOp):
            return _binary(type(node.op), read(node.left), read(node.right))
        if isinstance(node, ast.UnaryOp):
            return _bounded(_UNARY[type(node.op)](read(node.operand)))
        if isinstance(node, ast.Compare):
            left = read(node.left)
            for op, child in zip(node.ops, node.comparators, strict=True):
                right = read(child)
                if not _COMPARE[type(op)](left, right):
                    return False
                left = right
            return True
        if isinstance(node, ast.BoolOp):
            for child in node.values:
                value = read(child)
                if bool(value) == isinstance(node.op, ast.Or):
                    break
            return value
        if isinstance(node, ast.IfExp):
            return read(node.body if read(node.test) else node.orelse)
        if isinstance(node, (ast.List, ast.Tuple)):
            items = [read(item) for item in node.elts]
            return _bounded(items if isinstance(node, ast.List) else tuple(items))
        if isinstance(node, ast.Subscript):
            data = read(node.value)
            idx = node.slice
            if isinstance(idx, ast.Slice):
                key = slice(*(read(x) if x is not None else None for x in (idx.lower, idx.upper, idx.step)))
            else:
                key = read(idx)
            return _bounded(data[key])
        raise _Unsupported

    def block(self, body, local):
        for stmt in body:
            if isinstance(stmt, ast.Return):
                raise _Return(None if stmt.value is None else self.expr(stmt.value, local))
            elif isinstance(stmt, ast.Assign):
                local[stmt.targets[0].id] = self.expr(stmt.value, local)
            elif isinstance(stmt, ast.AugAssign):
                key = stmt.target.id
                left, right = local[key], self.expr(stmt.value, local)
                op = type(stmt.op)
                if type(left) is list and op in (ast.Add, ast.Mult):
                    # Check the new value before mutating any aliases.
                    left[:] = _binary(op, left, list(right) if op is ast.Add else right)
                else:
                    local[key] = _binary(op, left, right)
            elif isinstance(stmt, ast.If):
                self.block(stmt.body if self.expr(stmt.test, local) else stmt.orelse, local)
            elif isinstance(stmt, ast.While):
                while self.expr(stmt.test, local):
                    self.block(stmt.body, local)
                self.block(stmt.orelse, local)
            elif isinstance(stmt, ast.For):
                for item in self.expr(stmt.iter, local):
                    local[stmt.target.id] = item
                    self.block(stmt.body, local)
                self.block(stmt.orelse, local)
            elif not isinstance(stmt, (ast.Pass, ast.Expr)):
                raise _Unsupported


# --- Win32 Job Object & bounded pipe containment --------------------------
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

    class _JobBasicLimits(_ctypes.Structure):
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

    class _JobExtendedLimits(_ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JobBasicLimits),
            ("IoInfo", _ctypes.c_uint64 * 6),
            ("ProcessMemoryLimit", _ctypes.c_size_t),
            ("JobMemoryLimit", _ctypes.c_size_t),
            ("PeakProcessMemoryUsed", _ctypes.c_size_t),
            ("PeakJobMemoryUsed", _ctypes.c_size_t),
        ]


@functools.lru_cache(maxsize=1)
def _load_win32_apis():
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


def _win32_apis():
    with _WIN32_LOCK:
        return _load_win32_apis()


def _suppress_windows_crash_dialogs() -> None:
    if os.name == "nt":
        with suppress(OSError):
            k32, _ = _win32_apis()
            k32.SetErrorMode(_SEM_NO_CRASH_DIALOGS)


def _resume_windows_child(pid: int, handle: int) -> None:
    import ctypes

    k32, ntdll = _win32_apis()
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
        raise OSError(f"could not resume suspended worker {pid}")


def _assign_windows_worker_job(child: subprocess.Popen[bytes], mem_bytes: int) -> tuple[Any, bool]:
    """Attach a kill-on-close, crash-dialog-suppressed Win32 Job Object enforcing `mem_bytes`."""
    import ctypes

    handle = getattr(child, "_handle", None)
    if handle is None:
        return None, False
    k32, _ = _win32_apis()
    for _ in range(3):
        job = None
        try:
            job = k32.CreateJobObjectW(None, None)
            if not job:
                continue
            limits = _JobExtendedLimits()
            # KILL_ON_JOB_CLOSE | DIE_ON_UNHANDLED_EXCEPTION | JOB_MEMORY | PROCESS_MEMORY | ACTIVE_PROCESS
            limits.BasicLimitInformation.LimitFlags = 0x2000 | 0x0400 | 0x0200 | 0x0100 | 0x0008
            limits.BasicLimitInformation.ActiveProcessLimit = 8
            limits.ProcessMemoryLimit = int(mem_bytes)
            limits.JobMemoryLimit = int(mem_bytes)
            if k32.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits)) and (
                k32.AssignProcessToJobObject(job, int(handle))
            ):
                assigned = job
                job = None
                return assigned, True
        except (OSError, AttributeError, ValueError):
            pass
        finally:
            if job:
                k32.CloseHandle(job)
        time.sleep(0.02)
    return None, False


def _drain_pipe_bounded(stream: BinaryIO | None, cap: int = _MAX_WORKER_CAPTURE_BYTES) -> bytes:
    """Drain a binary pipe to EOF while retaining at most `cap` bytes in memory."""
    if stream is None:
        return b""
    buf = bytearray()
    try:
        while True:
            chunk = stream.read(8192)
            if not chunk:
                break
            rem = cap - len(buf)
            if rem > 0:
                buf.extend(chunk[:rem])
    except (OSError, ValueError):
        pass
    finally:
        with suppress(OSError):
            stream.close()
    return bytes(buf)


@contextmanager
def _worker_scratch_dir():
    """Create an isolated temporary directory under `tempfile` (never inside `tools/rsi/`)."""
    root = Path(tempfile.mkdtemp(prefix="orrery_rlvr_"))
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


def _apply_worker_limits(max_memory_mb: int) -> None:
    _suppress_windows_crash_dialogs()
    mem_bytes = max(32, int(max_memory_mb)) * 1024 * 1024
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        k32, _ = _win32_apis()
        job = k32.CreateJobObjectW(None, None)
        if job:
            limits = _JobExtendedLimits()
            limits.BasicLimitInformation.LimitFlags = 0x2000 | 0x0400 | 0x0100 | 0x0008
            limits.BasicLimitInformation.ActiveProcessLimit = 1
            limits.ProcessMemoryLimit = mem_bytes
            if not (
                k32.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits))
                and k32.AssignProcessToJobObject(job, wintypes.HANDLE(-1))
            ):
                k32.CloseHandle(job)
    else:
        with suppress(ImportError, OSError, ValueError):
            import resource

            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
            resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))


def _worker() -> int:
    _suppress_windows_crash_dialogs()
    try:
        payload = json.load(sys.stdin)
    except (OSError, ValueError, TypeError, RecursionError):
        return _REJECTED
    with suppress(OSError):
        devnull_fd = os.open(os.devnull, os.O_RDONLY)
        os.dup2(devnull_fd, 0)
        os.close(devnull_fd)
    sys.stdin = io.StringIO("")
    if not isinstance(payload, list) or len(payload) not in (2, 3, 4):
        return _REJECTED
    source, tests = payload[0], payload[1]
    max_memory_mb = (
        int(payload[2])
        if len(payload) >= 3 and type(payload[2]) is int
        else DEFAULT_WORKER_MAX_MEMORY_MB
    )
    nonce = payload[3] if len(payload) == 4 and isinstance(payload[3], str) else ""
    if not isinstance(source, str) or not isinstance(tests, str):
        return _REJECTED
    _apply_worker_limits(max_memory_mb)
    try:
        assertions = _parse_suite(tests, tests=True)
    except (SyntaxError, ValueError, RecursionError, MemoryError, _Unsupported):
        return _BAD_TESTS
    try:
        vm = _Interpreter(_parse_suite(source, tests=False))
        for assertion in assertions:
            before = vm.calls
            passed = vm.expr(assertion.test, {})
            if vm.calls == before:
                return _BAD_TESTS
            if not passed:
                return _FAILED
    except (_Unsupported, SyntaxError):
        return _REJECTED
    except (ArithmeticError, LookupError, TypeError, ValueError, RecursionError, MemoryError):
        return _FAILED
    if nonce:
        with suppress(OSError):
            sys.stdout.write(json.dumps({"ok": True, "nonce": nonce}, ensure_ascii=True) + "\n")
            sys.stdout.flush()
    return 0


@dataclass(frozen=True)
class CodeResult:
    status: str
    exit_code: int | None
    mem_limit_enforced: bool = False

    @property
    def reward(self) -> float:
        return float(self.status == "pass" and self.exit_code == 0)


def code_reward(
    source: str,
    tests: str,
    *,
    timeout_s: float = 2.0,
    max_memory_mb: int = DEFAULT_WORKER_MAX_MEMORY_MB,
) -> CodeResult:
    """Grade a function submission against trusted, nonempty top-level assertions.

    Only an isolated restricted-AST interpreter exit of zero earns credit. There is no
    native Python ``exec`` fallback. Stdout and stderr pipes are drained with a 64 KiB
    cap, and Windows workers run inside a memory-capped, dialog-suppressed Job Object.
    """
    timeout_s = _finite(timeout_s, "timeout_s")
    if not 0 < timeout_s <= 60:
        raise ValueError("timeout_s must be in (0, 60]")
    max_memory_mb = _validate_memory_mb(max_memory_mb)
    if not isinstance(tests, str) or not tests.strip() or len(tests) > _MAX_CODE:
        return CodeResult("invalid_tests", None)
    if not isinstance(source, str) or not source.strip() or len(source) > _MAX_CODE:
        return CodeResult("rejected", None)

    script = Path(__file__).resolve()
    mem_bytes = max_memory_mb * 1024 * 1024
    nonce = secrets.token_hex(16)
    argv = [sys.executable, "-I", "-S", "-B", str(script), "--code-worker"]
    deadline = time.monotonic() + timeout_s
    posix_rlimit_available = False
    if os.name != "nt":
        with suppress(ImportError):
            import resource as _res  # noqa: F401

            posix_rlimit_available = True

    with _worker_scratch_dir() as scratch:
        scratch_str = str(scratch)
        env = {
            "CUDA_VISIBLE_DEVICES": "-1",
            "HIP_VISIBLE_DEVICES": "-1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "ORRERY_DISABLE_MMAP": "1",
            "TEMP": scratch_str,
            "TMP": scratch_str,
            "TMPDIR": scratch_str,
        }
        if os.name == "nt":
            for key in ("SystemRoot", "WINDIR"):
                if key in os.environ:
                    env[key] = os.environ[key]

        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if os.name == "nt":
            creationflags |= _CREATE_SUSPENDED

        out_box = [b""]
        with tempfile.TemporaryFile(dir=scratch) as payload:
            payload.write(
                json.dumps([source, tests, max_memory_mb, nonce], ensure_ascii=True).encode("ascii")
            )
            payload.seek(0)
            child = subprocess.Popen(
                argv,
                cwd=scratch,
                env=env,
                stdin=payload,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                close_fds=True,
                start_new_session=(os.name != "nt"),
                creationflags=creationflags,
            )
            win_job = None
            mem_enforced = posix_rlimit_available
            readers: list[threading.Thread] = []
            timed_out = False
            try:
                if os.name == "nt":
                    win_job, mem_enforced = _assign_windows_worker_job(child, mem_bytes)
                    if win_job is None or not mem_enforced:
                        with suppress(OSError):
                            child.kill()
                        return CodeResult("worker_error", None, False)
                    _resume_windows_child(child.pid, int(child._handle))

                def _read_stdout() -> None:
                    out_box[0] = _drain_pipe_bounded(child.stdout, _MAX_WORKER_CAPTURE_BYTES)

                def _read_stderr() -> None:
                    _drain_pipe_bounded(child.stderr, _MAX_WORKER_CAPTURE_BYTES)

                for target_fn in (_read_stdout, _read_stderr):
                    reader = threading.Thread(target=target_fn, daemon=True)
                    reader.start()
                    readers.append(reader)

                try:
                    exit_code = child.wait(timeout=max(0.0, deadline - time.monotonic()))
                    if time.monotonic() > deadline:
                        timed_out = True
                except subprocess.TimeoutExpired:
                    timed_out = True
            finally:
                if os.name == "nt" and win_job is not None:
                    k32, _ = _win32_apis()
                    k32.TerminateJobObject(win_job, 1)
                    k32.CloseHandle(win_job)
                    win_job = None
                elif os.name != "nt":
                    with suppress(OSError):
                        os.killpg(child.pid, signal.SIGKILL)
                if child.poll() is None:
                    with suppress(OSError):
                        child.kill()
                with suppress(OSError, subprocess.SubprocessError):
                    child.wait(timeout=5)
                for reader in readers:
                    reader.join(timeout=2)
                if not readers:
                    for stream in (child.stdout, child.stderr):
                        if stream is not None:
                            with suppress(OSError):
                                stream.close()

            if timed_out:
                return CodeResult("timeout", None, mem_enforced)

    if exit_code == 0:
        verified_pass = False
        try:
            receipt = json.loads(out_box[0].decode("utf-8", errors="replace").strip())
            verified_pass = (
                isinstance(receipt, dict)
                and receipt.get("ok") is True
                and isinstance(receipt.get("nonce"), str)
                and secrets.compare_digest(receipt["nonce"], nonce)
            )
        except (ValueError, TypeError, RecursionError):
            verified_pass = False
        return CodeResult("pass" if verified_pass else "worker_error", 0, mem_enforced)

    statuses = {_FAILED: "fail", _REJECTED: "rejected", _BAD_TESTS: "invalid_tests"}
    return CodeResult(statuses.get(exit_code, "worker_error"), exit_code, mem_enforced)


# --- Group-relative statistics ------------------------------------------
_Tokens = Sequence[Sequence[float]]


@dataclass(frozen=True)
class GroupStats:
    advantages: tuple[float, ...]
    mean_reward: float
    std_reward: float
    zero_variance: bool
    kl_by_completion: tuple[float, ...] | None
    mean_kl: float | None
    kl_penalty: float | None


def _require_sequence(values: Sequence, label: str) -> None:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)) or not values:
        raise ValueError(f"{label} must be a nonempty sequence")


def _sampled_kl(policy: Sequence[float], reference: Sequence[float]) -> float:
    _require_sequence(policy, "policy token logprobs")
    _require_sequence(reference, "reference token logprobs")
    if len(policy) != len(reference):
        raise ValueError("token counts differ")

    def term(p: float, q: float) -> float:
        p = _finite(p, "policy logprob", minimum=-math.inf)
        q = _finite(q, "reference logprob", minimum=-math.inf)
        if p > 0 or q > 0:
            raise ValueError("logprobs must be nonpositive")
        delta = q - p
        return math.expm1(delta) - delta

    try:
        return math.fsum(term(p, q) / len(policy) for p, q in zip(policy, reference, strict=True))
    except OverflowError as exc:
        raise ValueError("KL estimate exceeds float range") from exc


def grpo_advantages(
    rewards: Sequence[float],
    *,
    logprobs: _Tokens | None = None,
    ref_logprobs: _Tokens | None = None,
    beta: float = 0.04,
    epsilon: float = 1e-8,
) -> GroupStats:
    """Normalize within one prompt group using population standard deviation.

    Give aligned, unpadded completion-token log probabilities for sampled KL.
    KL is a separate loss diagnostic, never subtracted from rewards here.
    """
    _require_sequence(rewards, "rewards")
    beta = _finite(beta, "beta")
    epsilon = _finite(epsilon, "epsilon")
    values = tuple(_finite(r, "reward", minimum=-math.inf) for r in rewards)
    n = len(values)
    # Shift before scaling to preserve small differences on a large baseline.
    # A midrange anchor also keeps opposite-sign finite extremes in range.
    anchor = min(values) / 2 + max(values) / 2
    offsets = [v - anchor for v in values]
    scale = max(map(abs, offsets)) or 1.0
    scaled = [v / scale for v in offsets]
    center = math.fsum(scaled) / n
    deviations = [v - center for v in scaled]
    sigma = math.sqrt(math.fsum(d * d for d in deviations) / n)
    std = sigma * scale
    mean = anchor + center * scale
    guarded = std <= epsilon
    advantages = (0.0,) * n if guarded else tuple(d / sigma for d in deviations)

    per_completion = mean_kl = penalty = None
    if logprobs is not None or ref_logprobs is not None:
        _require_sequence(logprobs, "logprobs")
        _require_sequence(ref_logprobs, "ref_logprobs")
        if len(logprobs) != n or len(ref_logprobs) != n:
            raise ValueError("need one logprob row per reward")
        per_completion = tuple(_sampled_kl(p, q) for p, q in zip(logprobs, ref_logprobs, strict=True))
        mean_kl = math.fsum(k / n for k in per_completion)
        penalty = _finite(beta * mean_kl, "KL penalty")
    _LOG.info(
        "GRPO n=%d mean_reward=%g std_reward=%g zero_variance=%s mean_kl=%s beta=%g kl_penalty=%s",
        n,
        mean,
        std,
        guarded,
        mean_kl,
        beta,
        penalty,
    )
    return GroupStats(advantages, mean, std, guarded, per_completion, mean_kl, penalty)


# --- Curriculum and end-to-end reward ------------------------------------
@dataclass(frozen=True)
class Stage:
    name: str
    group_size: int
    max_chars: int
    timeout_s: float


def curriculum_stage(model: str, step: int) -> Stage:
    """Illustrative rollout budgets, not measured model limits. Step is optimizer step."""
    if type(step) is not int or step < 0:
        raise ValueError("step must be a nonnegative integer")
    sizes = {"Orrery-MoE-8x1B": 4, "Orrery-MoE-16x1B": 2}
    if model not in sizes:
        raise ValueError(f"unsupported model: {model!r}")
    if step < 1000:
        return Stage("foundation", sizes[model], 2048, 2.0)
    return Stage("extended", 2 * sizes[model], 8192, 4.0)


@dataclass(frozen=True)
class MathTask:
    expected: _Number = field(repr=False)
    abs_tol: float = 1e-9
    rel_tol: float = 1e-9


@dataclass(frozen=True)
class CodeTask:
    """Restricted-AST verifiable code task executed inside an isolated worker subprocess."""

    tests: str = field(repr=False)
    max_memory_mb: int = DEFAULT_WORKER_MAX_MEMORY_MB


@dataclass(frozen=True)
class Score:
    reward: float
    status: str
    length_penalty: float
    repeated: bool
    exit_code: int | None = None


@dataclass(frozen=True)
class GroupResult:
    model: str
    stage: Stage
    scores: tuple[Score, ...]
    grpo: GroupStats


def _source(answer: str) -> str:
    if not answer.startswith("~~~") and not answer.startswith("```"):
        return answer
    first, _, body = answer.partition("\n")
    fence = first[:3]
    if first[3:].strip().lower() not in ("", "python", "py"):
        return ""
    content, _, last = body.rpartition("\n")
    return content if last == fence and fence not in content else ""


def score_group(
    task: MathTask | CodeTask,
    completions: Sequence[str],
    *,
    model: str = "Orrery-MoE-8x1B",
    step: int = 0,
    include_reasoning: bool = False,
    logprobs: _Tokens | None = None,
    ref_logprobs: _Tokens | None = None,
    beta: float = 0.04,
    epsilon: float = 1e-8,
) -> GroupResult:
    """Verify one prompt's rollouts. No format-only reward or cross-prompt normalization.

    By default only the final answer is length/repetition shaped. Group size
    is a scheduling hint so callers can also evaluate partial groups.
    """
    stage = curriculum_stage(model, step)
    _require_sequence(completions, "completions")
    if isinstance(task, MathTask):
        try:
            target = _math_value(task.expected)
        except (ArithmeticError, ValueError) as exc:
            raise ValueError("invalid math reference") from exc
        abs_tol = _finite(task.abs_tol, "abs_tol")
        rel_tol = _finite(task.rel_tol, "rel_tol")
    elif isinstance(task, CodeTask):
        _validate_memory_mb(task.max_memory_mb)
    else:
        raise TypeError("expected a MathTask or CodeTask")

    def score(completion: str) -> Score:
        fmt = verify_format(completion, max_chars=stage.max_chars, include_reasoning=include_reasoning)
        if not fmt.valid:
            return Score(0.0, "invalid_format", 0.0, False)
        if fmt.score == 0:
            return Score(0.0, "repeated" if fmt.repeated else "overlength", fmt.length_penalty, fmt.repeated)
        if isinstance(task, MathTask):
            try:
                correct = _equal_math(_math_value(fmt.answer), target, abs_tol, rel_tol)
            except (ValueError, ArithmeticError):
                correct = False
            return Score(
                fmt.score if correct else 0.0, "pass" if correct else "fail", fmt.length_penalty, False
            )
        result = code_reward(
            _source(fmt.answer),
            task.tests,
            timeout_s=stage.timeout_s,
            max_memory_mb=task.max_memory_mb,
        )
        if result.status == "invalid_tests":
            raise ValueError("invalid code task assertions")
        if result.status == "worker_error":
            raise RuntimeError(f"code worker exited unexpectedly ({result.exit_code})")
        return Score(fmt.score * result.reward, result.status, fmt.length_penalty, False, result.exit_code)

    scores = tuple(score(completion) for completion in completions)
    stats = grpo_advantages(
        [s.reward for s in scores], logprobs=logprobs, ref_logprobs=ref_logprobs, beta=beta, epsilon=epsilon
    )
    return GroupResult(model, stage, scores, stats)


if __name__ == "__main__":
    if sys.argv[1:] != ["--code-worker"]:
        raise SystemExit("Import score_group to grade a prompt group.")
    raise SystemExit(_worker())
