"""Parse/syntax gate. Host-safe and offline: Python ``ast``, strict JSON, tree-sitter grammars when installed.

Nothing here executes or imports the checked code. Compiler front-ends (javac, tsc, clang -fsyntax-only, ...)
are NOT run in stage 1; see ``FrontEndChecker``.
"""
from __future__ import annotations

import ast
import hashlib
import importlib
import atexit
import base64
import json
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import warnings
from typing import Any, Callable, Iterable, Optional, Protocol

from .framework import Gate, GateResult, Row, RunContext

_TREE_SITTER_MODULES: dict[str, tuple[str, str]] = {
    "python": ("tree_sitter_python", "language"), "c": ("tree_sitter_c", "language"),
    "cpp": ("tree_sitter_cpp", "language"), "csharp": ("tree_sitter_c_sharp", "language"),
    "java": ("tree_sitter_java", "language"), "javascript": ("tree_sitter_javascript", "language"),
    "typescript": ("tree_sitter_typescript", "language_typescript"), "go": ("tree_sitter_go", "language"),
    "rust": ("tree_sitter_rust", "language"), "shell": ("tree_sitter_bash", "language"),
    "php": ("tree_sitter_php", "language_php"), "ruby": ("tree_sitter_ruby", "language"),
    "lua": ("tree_sitter_lua", "language"), "css": ("tree_sitter_css", "language"),
    "html": ("tree_sitter_html", "language"), "yaml": ("tree_sitter_yaml", "language"),
    "kotlin": ("tree_sitter_kotlin", "language"), "sql": ("tree_sitter_sql", "language"),
}


class Parser(Protocol):
    name: str

    def check(self, text: str) -> Optional[str]:
        """None when the text parses cleanly, else a reason (``syntax_error`` / ``parse_timeout``)."""


class AstHashingParser(Protocol):
    """Optional capability used by the decontamination token-AST tier. A parser that cannot provide it must not be
    asked: the tier raises instead of silently matching nothing."""
    name: str

    def function_ast_hashes(self, text: str, min_tokens: int = 30) -> set[int]:
        """Identifier-renamed hashes of every function body with at least ``min_tokens`` tokens."""

    def rename_identifiers(self, text: str, prefix: str = "renamed_") -> str:
        """``text`` with every identifier replaced by a distinct fresh one (same syntax tree shape)."""


_FUNC_TYPES = frozenset({"function_definition", "function_declaration", "method_declaration", "function_item",
                         "method_definition", "local_function_statement", "constructor_declaration"})
_ID_TYPES = frozenset({"identifier", "type_identifier", "field_identifier", "property_identifier",
                       "namespace_identifier", "variable_name", "name"})


class PythonAstParser:
    name = "python-ast"

    def __init__(self) -> None:
        self._fv = min((3, 12), sys.version_info[:2])
        self.name = f"python-ast-{self._fv[0]}.{self._fv[1]}"

    def check(self, text: str) -> Optional[str]:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ast.parse(text, feature_version=self._fv)
        except (SyntaxError, ValueError, RecursionError, MemoryError, OverflowError):
            return "syntax_error"
        return None


class JsonParser:
    name = "json-strict"

    @staticmethod
    def _no_constants(name: str) -> Any:
        raise ValueError(f"non-standard JSON constant {name}")

    def check(self, text: str) -> Optional[str]:
        try:
            json.loads(text, parse_constant=self._no_constants)
        except (ValueError, RecursionError):
            return "syntax_error"
        return None


class TreeSitterParser:
    """Zero ERROR and zero MISSING nodes (``root_node.has_error``). The deadline is checked between 64 KiB reads."""

    def __init__(self, lang: str, language_obj: Any, timeout_s: float = 10.0):
        import tree_sitter
        self.name = f"tree-sitter-{lang}"
        self._parser = tree_sitter.Parser(language_obj)
        self._timeout = timeout_s

    def _tree(self, text: str):
        data = text.encode("utf-8", "surrogatepass")
        deadline = time.monotonic() + self._timeout
        state = {"timed_out": False}

        def reader(offset: int, _point: Any) -> bytes:
            if time.monotonic() > deadline:
                state["timed_out"] = True
                return b""
            return data[offset:offset + 65536]

        return self._parser.parse(reader), state, data

    def check(self, text: str) -> Optional[str]:
        tree, state, _ = self._tree(text)
        if state["timed_out"]:
            return "parse_timeout"
        return "syntax_error" if tree.root_node.has_error else None

    def function_ast_hashes(self, text: str, min_tokens: int = 30) -> set[int]:
        """Hashes of function bodies (identifiers -> ID, comments dropped, >= ``min_tokens`` tokens)."""
        tree, state, data = self._tree(text)
        if state["timed_out"]:
            return set()
        out: set[int] = set()
        stack = [tree.root_node]
        while stack:
            n = stack.pop()
            if n.type in _FUNC_TYPES:
                toks: list[str] = []
                inner = [n]
                while inner:
                    m = inner.pop()
                    if "comment" in m.type:
                        continue
                    if not m.children:
                        toks.append("ID" if m.type in _ID_TYPES else data[m.start_byte:m.end_byte].decode("utf-8", "replace"))
                    else:
                        inner.extend(reversed(m.children))
                if len(toks) >= min_tokens:
                    out.add(int.from_bytes(hashlib.blake2b(" ".join(toks).encode("utf-8"), digest_size=8).digest(), "big"))
            stack.extend(n.children)
        return out

    def rename_identifiers(self, text: str, prefix: str = "renamed_") -> str:
        tree, state, data = self._tree(text)
        if state["timed_out"]:
            return text
        spans: list[tuple[int, int]] = []
        stack = [tree.root_node]
        while stack:
            n = stack.pop()
            if not n.children:
                if n.type in _ID_TYPES:
                    spans.append((n.start_byte, n.end_byte))
            else:
                stack.extend(n.children)
        spans.sort()
        out = bytearray()
        pos = 0
        for k, (sb, eb) in enumerate(spans):
            out += data[pos:sb] + f"{prefix}{k}".encode()
            pos = eb
        out += data[pos:]
        return out.decode("utf-8", "replace")

    def comment_spans(self, text: str) -> list[tuple[int, int]]:
        tree, state, data = self._tree(text)
        if state["timed_out"]:
            return []
        found: list[tuple[int, int]] = []
        stack = [tree.root_node]
        while stack:
            n = stack.pop()
            if "comment" in n.type:
                found.append((n.start_byte, n.end_byte))
            else:
                stack.extend(n.children)
        found.sort()
        out: list[tuple[int, int]] = []
        pos_b = pos_c = 0
        for sb, eb in found:
            pos_c += len(data[pos_b:sb].decode("utf-8", "surrogatepass"))
            start_c = pos_c
            pos_c += len(data[sb:eb].decode("utf-8", "surrogatepass"))
            pos_b = eb
            out.append((start_c, pos_c))
        return out


# ``using module`` / ``using assembly`` ask the parser to resolve (load) what they name; they are commented out before
# the text reaches pwsh so nothing named by the checked code is ever loaded.
_PS_LOADING_USING = re.compile(r"(?i)\busing(\s+)(module|assembly)\b")


class PowerShellUnavailable(RuntimeError):
    """No usable ``pwsh`` (PowerShell 7+). Callers must refuse (``require``) or tag, never treat it as "parses"."""


# One request per line on stdin: "<id> <base64(utf-8 text)>". One JSON line back per request. The text is only handed
# to Parser.ParseInput (builds the AST and the error list); nothing is invoked, dot-sourced or imported.
_PWSH_WORKER = r"""
$ErrorActionPreference = 'Stop'
$utf8 = New-Object System.Text.UTF8Encoding($false)
[Console]::InputEncoding = $utf8
[Console]::OutputEncoding = $utf8
$in = [Console]::In
$out = [Console]::Out
# Parse results that depend on what this host has installed (modules, types, DSC resources), not on the script text.
$ignored = @('ModuleNotFoundDuringParse', 'TypeNotFound', 'ResourceNotDefined')
$probe = $null; $perr = $null
$null = [System.Management.Automation.Language.Parser]::ParseInput('1', [ref]$probe, [ref]$perr)
$out.WriteLine('{"ready":true}'); $out.Flush()
while ($true) {
    $line = $in.ReadLine()
    if ($null -eq $line) { break }
    $sp = $line.IndexOf(' ')
    $id = $line.Substring(0, $sp)
    try {
        $text = $utf8.GetString([Convert]::FromBase64String($line.Substring($sp + 1)))
        $tokens = $null; $errs = $null
        $null = [System.Management.Automation.Language.Parser]::ParseInput($text, [ref]$tokens, [ref]$errs)
        $n = 0
        foreach ($e in $errs) { if ($ignored -notcontains $e.ErrorId) { $n++ } }
        $res = '{"id":' + $id + ',"errors":' + $n + '}'
    } catch {
        $res = '{"id":' + $id + ',"fault":true}'
    }
    $out.WriteLine($res); $out.Flush()
}
"""


class PowerShellParser:
    """PowerShell syntax check through one long-lived ``pwsh`` worker (``Parser.ParseInput``; parse only, never run).

    Ownership: owns the child process and a reader thread; ``close()`` (also ``atexit``) kills the child. A call to
    ``check`` is serialised by a lock. A timed-out or dead worker is killed and restarted for the next document.
    Constructor raises :class:`PowerShellUnavailable` when ``pwsh`` is absent or fails its start-up handshake.
    """

    def __init__(self, timeout_s: float = 10.0, pwsh: Optional[str] = None, startup_timeout_s: float = 60.0):
        exe = pwsh if pwsh is not None else shutil.which("pwsh")
        if not exe:
            raise PowerShellUnavailable("pwsh (PowerShell 7+) not found on PATH")
        self._exe = exe
        self._timeout = timeout_s
        self._startup_timeout = startup_timeout_s
        self.name = "powershell-parser"
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._q: "queue.Queue[Optional[bytes]]" = queue.Queue()
        self._next_id = 0
        self.restarts = 0
        self._start()
        atexit.register(self.close)

    def _start(self) -> None:
        encoded = base64.b64encode(_PWSH_WORKER.encode("utf-16-le")).decode("ascii")
        try:
            proc = subprocess.Popen(
                [self._exe, "-NoLogo", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        except OSError as exc:
            raise PowerShellUnavailable(f"cannot start {self._exe}: {exc}") from exc
        q: "queue.Queue[Optional[bytes]]" = queue.Queue()

        def pump() -> None:
            assert proc.stdout is not None
            for raw in iter(proc.stdout.readline, b""):
                q.put(raw)
            q.put(None)

        threading.Thread(target=pump, daemon=True).start()
        self._proc, self._q = proc, q
        try:
            line = q.get(timeout=self._startup_timeout)
            ok = line is not None and json.loads(line).get("ready") is True
        except (queue.Empty, ValueError):
            ok = False
        if not ok:
            self._kill()
            raise PowerShellUnavailable(f"{self._exe} did not complete the parser handshake")

    def _kill(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        # Only after the child is dead: closing stdout while the reader thread is blocked in readline can hang on Windows.
        for stream in (proc.stdin, proc.stdout):
            try:
                if stream is not None:
                    stream.close()
            except OSError:
                pass

    def close(self) -> None:
        with self._lock:
            self._kill()

    def __enter__(self) -> "PowerShellParser":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def _ask(self, text: str) -> tuple[Optional[dict], bool]:
        """One round trip -> (reply, timed_out). reply is None when the worker died, stalled or answered garbage; the
        worker is then killed and the next call starts a fresh one."""
        if self._proc is None:
            self._start()
            self.restarts += 1
        self._next_id += 1
        rid = self._next_id
        if text.startswith("\ufeff"):
            text = text[1:]
        text = _PS_LOADING_USING.sub(r"#using\1\2", text)
        payload = base64.b64encode(text.encode("utf-8", "surrogatepass")).decode("ascii")
        try:
            assert self._proc is not None and self._proc.stdin is not None
            self._proc.stdin.write(f"{rid} {payload}\n".encode("ascii"))
            self._proc.stdin.flush()
            line = self._q.get(timeout=self._timeout)
        except queue.Empty:
            self._kill()
            return None, True
        except (OSError, ValueError):
            self._kill()
            return None, False
        if line is None:
            self._kill()
            return None, False
        try:
            reply = json.loads(line)
        except ValueError:
            self._kill()
            return None, False
        if not isinstance(reply, dict) or reply.get("id") != rid:
            self._kill()
            return None, False
        return reply, False

    def check(self, text: str) -> Optional[str]:
        """None = parses with zero errors. A timeout is final; a dead worker is restarted once and the document retried."""
        with self._lock:
            for _attempt in (0, 1):
                reply, timed_out = self._ask(text)
                if timed_out:
                    return "parse_timeout"
                if reply is not None:
                    if reply.get("fault"):
                        return "parser_crash"
                    return None if reply.get("errors") == 0 else "syntax_error"
            return "parser_crash"


class ParserRegistry:
    """Language -> parser. ``with_tree_sitter`` adds a grammar per language whose wheel is installed."""

    def __init__(self) -> None:
        self._parsers: dict[str, Parser] = {"python": PythonAstParser(), "json": JsonParser()}

    def register(self, lang: str, parser: Parser) -> None:
        self._parsers[lang] = parser

    def get(self, lang: str) -> Optional[Parser]:
        return self._parsers.get(lang)

    def available(self) -> list[str]:
        return sorted(self._parsers)

    def with_tree_sitter(self, langs: Iterable[str] = tuple(_TREE_SITTER_MODULES)) -> "ParserRegistry":
        try:
            import tree_sitter
        except ImportError:
            return self
        for lang in langs:
            if lang in self._parsers and lang in ("python", "json"):
                continue
            mod_name, attr = _TREE_SITTER_MODULES.get(lang, (None, None))  # type: ignore[assignment]
            if not mod_name:
                continue
            try:
                mod = importlib.import_module(mod_name)
                self._parsers[lang] = TreeSitterParser(lang, tree_sitter.Language(getattr(mod, attr)()))
            except (ImportError, AttributeError, TypeError, ValueError):
                continue
        return self

    def with_powershell(self, *, required: bool = False, timeout_s: float = 10.0) -> "ParserRegistry":
        """Registers the pwsh-backed ``powershell`` parser. Without pwsh nothing is registered (so ``require`` drops
        with ``parser_unavailable`` and ``calibrate`` says ``tag_only``); ``required=True`` raises instead."""
        try:
            self._parsers["powershell"] = PowerShellParser(timeout_s=timeout_s)
        except PowerShellUnavailable:
            if required:
                raise
        return self

    def comment_spans(self, lang: str, text: str) -> Optional[list[tuple[int, int]]]:
        p = self._parsers.get(lang)
        if p is not None and hasattr(p, "comment_spans"):
            return p.comment_spans(text)  # type: ignore[union-attr]
        return None


class FrontEndChecker(Protocol):
    """Compiler front-ends (javac, tsc, clang -fsyntax-only, bash -n, php -l, ruby -c).

    Disabled in stage 1 (audit 2.4): they would run only through ``orrery.exec_isolation.backend_for(...)``
    ("windows-sandbox" or "wsl"), never on the dev host and never in the CI-runner WSL distro.
    """
    enabled: bool

    def check(self, lang: str, text: str) -> Optional[str]: ...


def calibrate(samples: dict[str, list[str]], registry: ParserRegistry, *, max_failure_rate: float = 0.02) -> dict[str, Any]:
    """Parse a (v4) sample per language. ``require`` only where the failure rate is < ``max_failure_rate``."""
    policy: dict[str, str] = {}
    rates: dict[str, Any] = {}
    for lang, texts in sorted(samples.items()):
        parser = registry.get(lang)
        if parser is None:
            policy[lang] = "tag_only"
            rates[lang] = {"parser": None, "n": len(texts), "failures": None, "rate": None}
            continue
        fails = sum(1 for t in texts if parser.check(t) is not None)
        rate = fails / len(texts) if texts else 1.0
        policy[lang] = "require" if texts and rate < max_failure_rate else "tag_only"
        rates[lang] = {"parser": parser.name, "n": len(texts), "failures": fails, "rate": round(rate, 5)}
    return {"parse": policy, "rates": rates, "max_failure_rate": max_failure_rate}


class ParseGate(Gate):
    """Gate 13."""
    id = "parse"

    def __init__(self, policy: dict[str, str], default: str = "tag_only"):
        self.policy = dict(policy)
        self.default = default

    def check(self, row: Row, ctx: RunContext) -> GateResult:
        if row.text is None:
            return self.skip("no_text")
        lang = row.lang or ""
        mode = (ctx.spec.parse_overrides.get(lang) if ctx.spec is not None else None) \
            or self.policy.get(lang) or self.default
        if mode == "not_applicable":
            return self.keep(parser=None, mode=mode)
        reg: Optional[ParserRegistry] = ctx.parsers
        parser = reg.get(lang) if reg is not None else None
        if parser is None:
            if mode == "require":
                return self.drop("parser_unavailable", lang=lang)
            row.tags.add("parser_unavailable")
            return self.keep(parser=None, mode=mode)
        err = parser.check(row.text)
        if err is None:
            return self.keep(parser=parser.name, mode=mode)
        if mode == "require":
            return self.drop(err, parser=parser.name)
        row.tags.add(f"parse:{err}")
        return self.keep(parser=parser.name, mode=mode, parse_error=err)
