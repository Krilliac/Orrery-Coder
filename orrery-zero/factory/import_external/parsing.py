"""Parse/syntax gate. Host-safe and offline: Python ``ast``, strict JSON, tree-sitter grammars when installed.

Nothing here executes or imports the checked code. Compiler front-ends (javac, tsc, clang -fsyntax-only, ...)
are NOT run in stage 1; see ``FrontEndChecker``.
"""
from __future__ import annotations

import ast
import hashlib
import importlib
import json
import sys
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
