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
import bisect
import collections
import json
import logging
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
import warnings
from typing import Any, Callable, Iterable, Optional, Protocol

from .framework import Gate, GateResult, Row, RunContext

_LOG = logging.getLogger(__name__)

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
    # PowerShell (default gate, 2026-12-07): a pure parser, so unlike the pwsh worker it can never resolve or load a module
    # or assembly named by an untrusted document. PyPI tree-sitter-pwsh 0.38.1 (MIT, upstream wharflab/tree-sitter-powershell).
    "powershell": ("tree_sitter_pwsh", "language"),
}


class ParserUnavailable(RuntimeError):
    """A parser the caller required cannot be built (missing grammar wheel / tree-sitter). Fail closed: the PowerShell
    syntax check must never be skipped silently."""


_PWSH_PLACEHOLDER = re.compile(r"\$<([A-Za-z_][A-Za-z0-9_]*)>")


def normalise_powershell_placeholders(text: str) -> str:
    """``$<PASSWORD>`` -> ``$PASSWORD``. The corpus carries redaction placeholders of that shape; they are legal pwsh variable
    names but the tree-sitter grammar rejects the ``<``. Only the text handed to the parser is rewritten (never stored text).
    Measured on 5000 v4 docs: false refusals vs pwsh 461 -> 433 of 4593 (10.04% -> 9.43%); false accepts 32 -> 33 of 103
    (the one extra doc has a real pwsh error elsewhere, previously masked by its placeholder). ``<name>`` without ``$``
    is deliberately left alone (it is pwsh's reserved ``<`` operator)."""
    return _PWSH_PLACEHOLDER.sub(lambda m: "$" + m.group(1), text)


# Language -> text rewrite applied to the parser input of ``check`` only (offsets of the other methods stay valid).
_CHECK_NORMALISERS: dict[str, Callable[[str], str]] = {"powershell": normalise_powershell_placeholders}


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
                         "method_definition", "local_function_statement", "constructor_declaration",
                         "function_statement", "method", "singleton_method"})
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
        self._normalise = _CHECK_NORMALISERS.get(lang)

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
        if self._normalise is not None:
            text = self._normalise(text)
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


# --- PowerShell load-directive pre-scan --------------------------------------------------------------------------------
# RETIRED AS A GATE FOR UNTRUSTED INPUT (2026-12-07). The text layers below (pre-scan, type-literal scan, backstop) are a
# best-effort filter in front of the pwsh worker, NOT a complete guard: four security reviews (F157-F162) each found
# resolve bypasses. Open classes, all of which make Parser.ParseInput resolve an attacker-chosen assembly or module name
# that the layers miss: a type literal after a static-member access (``$x::[a,X]``); a newline inside a nested bracket;
# ``[a[[],X]``; a backslash in generic arguments. Do not treat a document that passes these layers as safe to hand to
# pwsh. The default PowerShell syntax gate is tree-sitter-pwsh (loads nothing); ``PowerShellParser`` /
# ``ParserRegistry.with_powershell`` require ``trusted_input=True`` and may only see text the operator wrote.
# Parser.ParseInput resolves what some constructs name while it parses: ``using module X`` looks X up (PSModulePath, or
# X as a path), ``using assembly X`` loads X, and ``Import-DscResource -ModuleName X`` inside a ``configuration`` block
# looks X up. A UNC or relative X in crawled text would make this host open it (SMB/NTLM credential leak, code load).
# A document that contains such a directive is refused before any of its text reaches pwsh; it is never rewritten.
#
# The scan strips comments and string data the way the pwsh 7 tokenizer does (rules checked against pwsh 7.7
# Parser.ParseInput on harmless local inputs, see tests/test_powershell_parser.py). Where pwsh's reading depends on
# argument vs expression mode, which this scan does not track, it refuses the document instead of guessing:
# ``#``, ``<#``, ``@'``/``@"`` and ``${`` are trusted as comment / here-string / braced-variable starts only at a
# certain token start (start of text, whitespace, newline, ``;,(){}|&``, after a comment or after a continuation that
# was itself at a token start); elsewhere they are refused unless both readings provably agree (``@'`` whose quoted-part
# reading ends on the same quote, ``$(`` whose inside holds no quote, comment, backtick or ``${``). Unterminated
# strings, here-strings, comments, ``${...}`` and ``$(...)`` are refused too (fail closed; the nesting-depth cap and the
# per-here-string alternative reading are bounded, the latter without a second recursion). Documents that contain none
# of the words every directive needs (``_PS_CANDIDATES``), and no ``[`` whose type literal the scan would refuse
# anywhere in the raw text (``_PS_TYPE_REFUSAL``), are not tokenized at all: no refusal of the scan could matter for
# them. Constructs that switch pwsh's tokenizer into a raw mode are refused outright: ``--%``
# anywhere and a ``:label`` followed directly by a quote or opener. A type literal with an assembly part
# (``[name, Assembly]``, also inside generic arguments) is refused: ParseInput resolves that assembly with no parse error,
# and pwsh's own resolve handler probes the file system with the name before anything else sees it.
#
# A context-free scan can still misread a mode switch, so it is not the only guarantee: every document it passes must
# also pass ``_PS_BACKSTOP``, plain-text rules that look at comments and strings too (directive text inside data is
# refused as well; that costs a little recall, measured on the v4 train split).
_PS_SQ = frozenset("'\u2018\u2019\u201a\u201b")             # pwsh accepts these as single quotes
_PS_DQ = frozenset('"\u201c\u201d\u201e')                   # ... and these as double quotes
_PS_TERMINATORS = frozenset(";,(){}|&")                    # always end a token, in every tokenizer mode
_PS_HEADER_WS = frozenset(" \t\u00a0")                     # allowed between @' / @" and the newline
_PS_WS = frozenset(" \t\f\v\u0085")                        # plus every Zs/Zl/Zp character (pwsh whitespace)
_PS_CODE_SPECIAL = re.compile("[\\s'\"\u2018-\u201e#<@$`;,(){}|&:\\[]")
# A ``:label`` token takes the one character after its name raw (a quote there opens nothing) and goes on as a bare word.
_PS_LABEL_OPENER = re.compile(":\\w+['\"\u2018-\u201e#<@$`]")
# Type literals (``_ps_type_literal_end``): pwsh resolves an assembly part (``[name, Assembly]``) while it parses.
_PS_TYPE_HEAD = re.compile(r"\[\s*")                       # pwsh allows newlines and comments before the name
_PS_TYPE_NAME_START = re.compile(r"[^\W\d]")
_PS_TYPE_DELIM = re.compile("[^\\w.+]")
_PS_TYPE_SCAN_LIMIT = 256
_PS_TYPE_MAX_DEPTH = 8
# Every ``[`` that ``_ps_type_literal_end`` does not dismiss at its head: a name head, or a comment / backtick it refuses.
# Unbounded on purpose (no cap shorter than the scan's). Linear: each ``\s*`` run belongs to one ``[``.
_PS_TYPE_GATE = re.compile(r"\[\s*(?:[^\W\d]|[#<`])")
_PS_TYPE_FLAT_HEAD = re.compile(r"\[[ \t]*")               # leading blanks that stay on the bracket's line
# Fast path of the scan, matched before the scan limit: the name, at most 7 more ``[`` each right after a name (argument
# brackets: depth stays within _PS_TYPE_MAX_DEPTH) and each followed by a name, then blanks and a char the loop stops at
# with -1. The loop meets nothing it refuses on that path (no comma, ``]``, backtick, ``#`` or ``<``), so it would
# return -1 too (or earlier, at a newline or a blank pwsh does not skip).
_PS_TYPE_QUICK_END = re.compile("[\\w.+]*(?:\\[\\s*[^\\W\\d][\\w.+]*){0,7}\\s*[^\\w.+\\s\\[\\],`#<]")
_PS_SQ_NEXT = re.compile("['\u2018-\u201b]")
_PS_SQ_FOOTER = re.compile("[\r\n]['\u2018-\u201b]@")
_PS_DQ_SPECIAL = re.compile('[`$"\u201c-\u201e\r\n]')
_PS_PARENS = re.compile(r"[()]")
_PS_EOL = re.compile(r"[\r\n]")
_PS_SUBEXPR_UNSAFE = re.compile("['\"\u2018-\u201e#`]")
_PS_BRACED_VAR_END = re.compile(r"[`}]")
_PS_MAX_DEPTH = 32
# Words every load directive contains; a document without any of them (after removing backticks) cannot hold one.
_PS_CANDIDATES = ("using", "dscresource", "configuration", "requires")
# Over-approximate case folding: pwsh keywords are ASCII, but dotless i / long s and the dash variants are folded too.
_PS_FOLD = {0x131: "i", 0x17F: "s", 0x2013: "-", 0x2014: "-", 0x2015: "-"}
_PS_DIRECTIVES = (
    # Every ``using`` statement kind is refused, ``using namespace`` included (not shown never to load anything).
    # Only a word character before the keyword makes it part of another token: ``$x--using``, ``${a}using``,
    # ``$?using`` and ``@$using`` all reach pwsh's parser as the keyword (checked).
    ("using", re.compile(r"(?<!\w)using\s*(?:module|assembly|namespace|type|command)")),
    ("import-dscresource", re.compile(r"import-dscresource")),
    # The name run is bounded so a run of ``configuration`` words cannot make this quadratic; a longer run is refused
    # (``{257}``) instead of skipped. ``\s*`` runs and ``\([^()]*\)`` stop at the next non-blank / paren: linear.
    ("configuration", re.compile(r"(?<!\w)configuration(?!\w)\s*"
                                 r"(?:[^\s{}()=;,|&]{257}|(?:\([^()]*\)|[^\s{}()=;,|&]{1,256})?\s*\{)")),
)
_PS_REQUIRES_HEAD = re.compile(r"\s*requires")
_PS_REQUIRES_LOAD = re.compile(r"-\s*[ma]")                # -Modules / -Assembly (pwsh accepts prefixes)
_PS_BLOCK_OPEN = re.compile("<#")
_PS_BLOCK_CLOSE = re.compile("#>")
_PS_NON_BLANK_RUN = re.compile(r"\S+")


class _PsNonBlank:
    """Number of non-whitespace characters of ``v`` between two offsets: O(n) to build, O(log n) per ``count``.
    Immutable after construction."""

    def __init__(self, v: str):
        self._starts: list[int] = []
        self._ends: list[int] = []
        self._before: list[int] = []                     # non-blank chars in the runs before run k
        total = 0
        for m in _PS_NON_BLANK_RUN.finditer(v):
            self._starts.append(m.start())
            self._ends.append(m.end())
            self._before.append(total)
            total += m.end() - m.start()

    def _upto(self, p: int) -> int:
        k = bisect.bisect_right(self._starts, p) - 1
        if k < 0:
            return 0
        return self._before[k] + min(p, self._ends[k]) - self._starts[k]

    def count(self, a: int, b: int) -> int:
        return self._upto(b) - self._upto(a)


class _PsCountedChars:
    """``count(a, b)``: the characters in ``[a, b)`` that are neither whitespace nor inside a possible block comment
    that opens at or after ``a``. "Possible block comment": every ``<#`` up to the first ``#>`` after it, whether or not
    pwsh reads that ``<#`` as an opener. Every real comment between ``a`` and ``b`` is such a span (it starts at a real
    ``<#`` after ``a`` and ends at the first ``#>`` after that), so a ``<#`` in a string or a line comment, before or
    after ``a``, cannot make a real comment count; and text inside a comment that opened before ``a`` (``a`` itself in a
    comment) still counts. Spans: ends never decrease as starts grow, so the union of the spans that open at or after
    ``a`` is the global union (``_blanked``) from the first such opener on; only the part of the global span that holds
    ``a`` and lies before that opener is counted from the raw text. O(n log n) to build, O(log n) per ``count``.
    Immutable after construction; built per call (not shared between threads)."""

    def __init__(self, v: str):
        closes = [m.start() for m in _PS_BLOCK_CLOSE.finditer(v)]
        self._openers = [m.start() for m in _PS_BLOCK_OPEN.finditer(v)]
        spans: list[list[int]] = []
        for s in self._openers:
            k = bisect.bisect_left(closes, s + 2)
            e = closes[k] + 2 if k < len(closes) else len(v)
            if spans and s <= spans[-1][1]:
                spans[-1][1] = max(spans[-1][1], e)
            else:
                spans.append([s, e])
        self._span_starts = [sp[0] for sp in spans]
        self._span_ends = [sp[1] for sp in spans]
        self._raw = _PsNonBlank(v)
        if spans:
            parts: list[str] = []
            pos = 0
            for s, e in spans:
                parts.append(v[pos:s])
                parts.append(" " * (e - s))
                pos = e
            parts.append(v[pos:])
            self._blanked = _PsNonBlank("".join(parts))
        else:
            self._blanked = self._raw

    def count(self, a: int, b: int) -> int:
        g = bisect.bisect_right(self._span_starts, a) - 1
        if g < 0 or not (self._span_starts[g] < a < self._span_ends[g]):
            return self._blanked.count(a, b)
        j = bisect.bisect_left(self._openers, a)
        x = min(self._openers[j] if j < len(self._openers) else b, self._span_ends[g], b)
        return self._raw.count(a, x) + (self._blanked.count(x, b) if x < b else 0)


class _PsNear:
    """``search(v)`` is truthy when a match of ``first`` is followed by the start of a match of ``second`` with at most
    ``gap`` counted characters between them (:class:`_PsCountedChars`: whitespace and anything that may be a block
    comment opened after ``first`` do not count, so neither padding nor a long comment pushes ``second`` out of reach,
    and no ``<#`` elsewhere in the text can change that). The nearest ``second`` after each ``first`` has the smallest
    count (the count only grows with ``b``), so one bisect per
    ``first`` suffices: O(n log n) even when ``first`` repeats (``"using " * n``). Immutable; thread-safe."""

    def __init__(self, first: str, second: str, gap: int):
        self._first = re.compile(first)
        self._second = re.compile(second)
        self._gap = gap

    def search(self, v: str) -> bool:
        starts = [m.start() for m in self._second.finditer(v)]
        if not starts:
            return False
        ends = [m.end() for m in self._first.finditer(v)]
        if not ends:
            return False
        counted = _PsCountedChars(v)
        for a in ends:
            k = bisect.bisect_left(starts, a)
            if k < len(starts) and counted.count(a, starts[k]) <= self._gap:
                return True
        return False


def _ps_index_before(text: str, i: int) -> bool:
    """True when the ``[`` at ``i`` directly follows a variable (``$x[``, ``$env:x[``, ``$$[``, ``$?[``, ``$^[``) or a
    quote (``'s'[``, ``"$x"[``): pwsh then reads an index, never a type literal (pwsh 7.7, checked). Anything else
    before it may end a keyword or a statement, so the ``[`` may start a type literal: a word (``static[``,
    ``hidden[``, ``-as[``), ``)`` (``while(1)[``, ``if(1)[``, ``function f()[``), ``]`` (``[int][``,
    ``[Parameter()][``), ``}`` (``if(1){}[``), ``+`` (``$x++[``). Linear over a document: the back scan only crosses
    the word run that ends at ``i``."""
    if i == 0:
        return False
    p = text[i - 1]
    if p in _PS_SQ or p in _PS_DQ:
        return True
    if p in "$?^" and i >= 2 and text[i - 2] == "$":
        return True
    k = i - 1
    while k >= 0 and (text[k] == ":" or text[k] == "_" or text[k].isalnum()):
        k -= 1
    return k < i - 1 and k >= 0 and text[k] == "$"


class _PsTypeAssembly:
    """``search(v)``: some ``[`` in ``v`` (not after a variable or a quote) starts what :func:`_ps_type_literal_end`
    refuses: an assembly part, a comment or backtick inside the brackets, nesting too deep or a literal past the scan
    limit. Run on the raw backstop views, strings and comments included; nothing is stripped first, so no ``<#`` or
    ``#`` elsewhere can hide one.

    ``skip_closed=False`` reads every ``[``, also those inside a literal that closes: a superset of the tokenizing
    layer's type refusals on the same text (that layer reads the same ``[`` positions or fewer, with the same reader),
    so it is that layer's gate (``_PS_TYPE_REFUSAL``). ``skip_closed=True`` (the backstop rule) skips the inside of a
    closed literal like the tokenizing layer does (``Dictionary[string, int]`` inside ``[...]`` is argument syntax), but
    only when nothing but spaces and tabs precede its name: a ``[`` at the end of a line comment would otherwise swallow
    the code on the next line (``# [<newline>static[a, X]]``). Past the head, a closed literal holds no quote,
    newline or ``#``, so it cannot run from data into code.

    Linear: a character is reached only by the scans of the brackets open at it (at most ``_PS_TYPE_MAX_DEPTH + 1``),
    each scan stops within ``_PS_TYPE_SCAN_LIMIT`` chars past its leading whitespace, and a leading-whitespace run
    belongs to one ``[``. Immutable; thread-safe."""

    # A comment inside a type literal is refused, never stripped, so the comment-stripped view only adds refusals that
    # pwsh does not make (it also joins lines: ``[a<newline>, b]`` is no type literal): not matched there.
    stripped_view = False

    def __init__(self, skip_closed: bool):
        self._skip_closed = skip_closed

    def search(self, v: str) -> bool:
        m = _PS_TYPE_GATE.search(v)                       # skips every [ the reader dismisses at its head
        while m is not None:
            i = m.start()
            nxt = i + 1
            if not _ps_index_before(v, i):
                try:
                    end = _ps_type_literal_end(v, i)
                except _PsRefusal:
                    return True
                if end > 0 and self._skip_closed and _PS_TYPE_FLAT_HEAD.match(v, i).end() == m.end() - 1:
                    nxt = end
            m = _PS_TYPE_GATE.search(v, nxt)
        return False


_PS_TYPE_REFUSAL = _PsTypeAssembly(skip_closed=False)


# Text-level backstop, run on every document the scan above passes: comments and strings are NOT stripped, so it does
# not depend on reading pwsh's tokenizer modes right. Matched on NFKC + casefolded text with backticks removed (once with
# line continuations as a space, once with them removed; see _ps_backstop_views). Each entry: (reason, rule, matcher),
# where a matcher is anything with ``search(view)``.
_PS_BACKSTOP = (
    # Not after a word char. Probed token classes (pwsh 7.7): a word char before it gives one Identifier/Generic token
    # (``xusing``, ``_using``, ``1using``, ``1kbusing``, ``0x1using``; superscript, circled, fullwidth and Arabic-Indic
    # chars too), never the keyword. ``$x--using``, ``${a}using``, ``$?using`` and ``@$using`` do give the keyword and still
    # match (no word char before). Backtick removal hides no keyword: ``x`using`` and ``x`<newline>using`` are one Generic
    # token for pwsh, and a continuation after a separator is a space in the first view. NFKC and ``_PS_FOLD`` turn no
    # pwsh separator or terminator into a word char.
    # The window counts no whitespace and nothing that may be a block comment (:class:`_PsCountedChars`).
    ("load_directive", "using", _PsNear(r"(?<!\w)using", r"\b(?:module|assembly)\b", 256)),
    ("load_directive", "requires", _PsNear(r"requires", r"-(?:module|assembly|pssnapin)", 64)),
    ("load_directive", "import_dscresource", re.compile(r"import-dscresource")),
    # Not after a word char, ``$``, ``.`` or a single ``-``, but again after ``--``. Probed token classes (pwsh 7.7):
    # ``-configuration`` is a Parameter (also ``$x -configuration``, ``1-configuration``, ``[int]-configuration``),
    # ``$a.configuration`` an Identifier and ``x.configuration`` a Generic, ``$configuration`` a Variable, a word char
    # before it an Identifier/Generic (``xconfiguration``, ``1configuration``). After ``--`` it IS the keyword and defines
    # a configuration (``$x--configuration``, ``--configuration``, ``1--configuration``), hence ``(?<=--)``; en/em dashes
    # are already ``-`` here (``_PS_FOLD``). ``$x++configuration`` / ``$?configuration`` are the keyword too and match
    # (``+``/``?`` are not excluded). Backticks: ``-`configuration``, ``.`configuration``, ``$`configuration`` and
    # ``x`configuration`` are Generic tokens for pwsh; ``-`<newline>configuration`` IS the keyword and matches in the
    # first view, where the continuation is a space.
    # Also again after ``$$``, ``@$`` and ``..`` (``$$configuration``, ``@$configuration``, ``1..configuration`` are the
    # keyword: ``$$`` and ``@$`` end a variable / splat token, ``..`` is the range operator).
    # The name run is bounded (a run of ``--configuration`` / ``$$configuration`` / ``..configuration`` would otherwise
    # make it quadratic); a longer run is refused (``{257}``) instead of skipped.
    ("load_directive", "configuration",
     re.compile(r"(?:(?<![\w$.-])|(?<=--)|(?<=\$\$)|(?<=@\$)|(?<=\.\.))configuration(?!\w)"
                r"\s*(?:[^\s{}()=;,|&]{257}|(?:\([^()]*\)|[^\s{}()=;,|&]{1,256})\s*\{)")),
    # A type literal with an assembly part: ``[name, Assembly]``, ``[name[args], Assembly]``, ``[[a, X]]`` inside
    # generic arguments, ``class C { static[a, X]$p }``; also a comment inside the brackets (pwsh skips it:
    # ``[a <#c#>, X]``, ``[#c<newline>a, X]``), a name past the scan limit and nesting past the depth limit. The same
    # reader as the tokenizing layer, on the raw views (see :class:`_PsTypeAssembly`).
    ("load_directive", "type_assembly", _PsTypeAssembly(skip_closed=True)),
    ("prescan_untokenizable", "stop_parsing", re.compile(r"--%")),
)
_PS_WS_RUN = re.compile(r"\s+")


class _PsRefusal(Exception):
    def __init__(self, reason: str, detail: str):
        super().__init__(detail)
        self.reason = reason
        self.detail = detail


def _ps_ambiguous(what: str) -> _PsRefusal:
    return _PsRefusal("prescan_untokenizable", f"ambiguous: {what}")


def _ps_untokenizable(what: str) -> _PsRefusal:
    return _PsRefusal("prescan_untokenizable", what)


def _ps_is_ws(c: str) -> bool:
    return c in _PS_WS or unicodedata.category(c) in ("Zs", "Zl", "Zp")


def _ps_char(text: str, k: int) -> str:
    return text[k] if k < len(text) else ""


def _ps_type_literal_end(text: str, i: int) -> int:
    """``i`` is on a ``[`` that does not follow a variable or a quote (the caller checks :func:`_ps_index_before`).
    Returns -1 when pwsh does not read it as a type literal (it is then an ordinary character), else the index after the
    literal's closing ``]``. Raises a refusal when the literal has an assembly part: ``Parser.ParseInput`` asks the
    assembly loader for that name while it parses, with no parse error (pwsh 7.7), and pwsh's own resolve handler
    probes the file system with it first.

    The head may follow any whitespace, newlines included (``[<newline>a, X]`` resolves X). A comma directly inside a
    bracket that starts a type (the outer one, or a generic argument written ``[[a, X]]``) is an assembly separator;
    inside a bracket that follows a type name (``Dictionary[string, int]``, ``int[,]``) it separates arguments. This scan
    reads a head that is not a letter or ``_`` (``[1,2]``, ``[$i,$j]``, ``['a','b']``) and a newline or other character
    outside type-name syntax after the head (``[Parameter(Mandatory, Position=0)]``) as "not a type literal" at every
    bracket depth. That is NOT what pwsh does everywhere: a newline inside a NESTED bracket, a backslash in generic
    arguments and ``[a[[],X]`` still resolve ``X`` in pwsh 7.7, and the scan misses them (open bypass classes, see the
    note above the pre-scan). Fail closed: a comment
    opener (``#`` or ``<#``) anywhere inside, head included (pwsh skips block comments there and reads ``#`` after a
    name as part of it: ``[a <#c#>, X]``, ``[#c<newline>a, X]`` and ``[a#b, X]`` all resolve), a backtick other than a
    generic arity (``List`1``), nesting deeper than ``_PS_TYPE_MAX_DEPTH`` and a literal longer than
    ``_PS_TYPE_SCAN_LIMIT`` chars (leading whitespace included) are refused, never skipped.
    Cost: one scan never passes ``_PS_TYPE_SCAN_LIMIT`` chars past the leading-whitespace run. The number of scans a
    single character can take part in is NOT proven to be bounded by ``_PS_TYPE_MAX_DEPTH + 1`` (a scan that returns -1
    early leaves the inner brackets to be rescanned by the caller), so linear cost is not guaranteed for adversarial
    nesting."""
    k = _PS_TYPE_HEAD.match(text, i).end()                # always matches: text[i] == "["
    c = _ps_char(text, k)
    if c in ("#", "`") or (c == "<" and _ps_char(text, k + 1) == "#"):
        raise _ps_ambiguous("comment or backtick in a type name")
    if not c or _PS_TYPE_NAME_START.match(c) is None:
        return -1
    if k - i >= _PS_TYPE_SCAN_LIMIT:
        raise _ps_ambiguous("type name longer than the scan limit")
    limit = min(len(text), i + _PS_TYPE_SCAN_LIMIT)
    if _PS_TYPE_QUICK_END.match(text, k, limit) is not None:
        return -1                                         # same as the loop's first step: a name, then a stop char
    kinds = ["T"]                                         # T: comma = assembly separator, A: comma = argument separator
    after_name = False                                    # the last non-blank char ends a type name or an inner ]
    while True:
        m = _PS_TYPE_DELIM.search(text, k, limit)
        if m is None:
            if limit < len(text):
                raise _ps_ambiguous("type name longer than the scan limit")
            return -1                                     # text ends inside the literal: a parse error, no lookup
        if m.start() > k:
            after_name = True
        c = m.group()
        k = m.end()
        if c == "[":
            kinds.append("A" if after_name else "T")
            if len(kinds) > _PS_TYPE_MAX_DEPTH:
                raise _ps_ambiguous("type name nested too deep")
            after_name = False
        elif c == "]":
            kinds.pop()
            if not kinds:
                return k
            after_name = True
        elif c == ",":
            if kinds[-1] == "T":
                raise _ps_ambiguous("assembly part in a type name")
            after_name = False
        elif c == "`":
            if not _ps_char(text, k).isdigit():
                raise _ps_ambiguous("backtick in a type name")
            k += 1
            after_name = True
        elif c == "#" or (c == "<" and _ps_char(text, k) == "#"):
            raise _ps_ambiguous("comment or backtick in a type name")
        elif c in "\r\n" or not _ps_is_ws(c):
            return -1


def _ps_braced_var_end(text: str, i: int) -> int:
    """``i`` is just after ``${``; returns the index after the closing ``}`` (a backtick escapes the next char)."""
    while True:
        m = _PS_BRACED_VAR_END.search(text, i)
        if m is None:
            raise _ps_untokenizable("unterminated ${...}")
        if m.group() == "`":
            i = m.end() + 1
            continue
        return m.end()


def _ps_sq_end(text: str, i: int) -> int:
    """``i`` is just after the opening quote; any two adjacent single-quote characters are an escaped quote."""
    while True:
        m = _PS_SQ_NEXT.search(text, i)
        if m is None:
            raise _ps_untokenizable("unterminated single-quoted string")
        if _ps_char(text, m.end()) in _PS_SQ:
            i = m.end() + 1
            continue
        return m.end()


def _ps_subexpr_close(text: str, i: int) -> int:
    """pwsh finds the end of ``$(`` inside a string (and inside a bare-word token) by counting ``(`` and ``)`` only,
    ignoring quotes, comments and backticks; it then parses the inside on its own. Returns the index of the ``)``."""
    depth = 1
    for m in _PS_PARENS.finditer(text, i):
        depth += 1 if m.group() == "(" else -1
        if depth == 0:
            return m.start()
    raise _ps_untokenizable("unterminated $( in a string")


def _ps_dq_end(text: str, i: int, here: bool, depth: int, out: list[str], requires: list[str],
               scan_inner: bool = True) -> int:
    """Body of a double-quoted string (``here``: of an ``@"`` here-string, with ``i`` on the header newline). The code
    of every ``$(...)`` is scanned recursively; everything else is data. Returns the index after the terminator.
    ``scan_inner=False`` only walks over each ``$(...)`` (found by paren counting, which fixes the end offset without
    reading the inside) so a caller that wants the end offset alone does not recurse a second time: scanning both
    readings of every nested ``@"`` was exponential in the nesting depth."""
    while True:
        m = _PS_DQ_SPECIAL.search(text, i)
        if m is None:
            raise _ps_untokenizable("unterminated here-string" if here else "unterminated double-quoted string")
        j = m.start()
        c = text[j]
        if c == "`":
            if j + 1 >= len(text):
                raise _ps_untokenizable("backtick at end of text")
            i = j + 2
        elif c == "$":
            nxt = _ps_char(text, j + 1)
            if nxt == "(":
                close = _ps_subexpr_close(text, j + 2)
                if scan_inner:
                    out.append("$(")
                    _ps_scan_code(text[j + 2:close], depth + 1, out, requires)
                    out.append(")")
                i = close + 1
            elif nxt == "{":
                i = _ps_braced_var_end(text, j + 2)
            elif nxt in ("$", "?", "^"):                   # $$ $? $^: a following { or ( is plain text
                i = j + 2
            else:
                i = j + 1
        elif here:
            if c in "\r\n" and _ps_char(text, j + 1) in _PS_DQ and _ps_char(text, j + 2) == "@":
                return j + 3
            i = j + 1
        elif c in _PS_DQ:
            if _ps_char(text, j + 1) in _PS_DQ:
                i = j + 2
            else:
                return j + 1
        else:
            i = j + 1


def _ps_here_string_end(text: str, i: int, depth: int, out: list[str], requires: list[str]) -> int:
    """``i`` is on the ``@`` of ``@'`` / ``@"``. Returns the index after the footer (newline, quote, ``@``)."""
    quote = text[i + 1]
    k = i + 2
    while k < len(text) and text[k] in _PS_HEADER_WS:
        k += 1
    if _ps_char(text, k) not in ("\r", "\n"):
        raise _ps_untokenizable("characters after a here-string header")
    if quote in _PS_SQ:
        m = _PS_SQ_FOOTER.search(text, k)
        if m is None:
            raise _ps_untokenizable("unterminated here-string")
        out.append("''")
        return m.end()
    out.append('"')
    end = _ps_dq_end(text, k, True, depth, out, requires)
    out.append('"')
    return end


def _ps_scan_code(text: str, depth: int, out: list[str], requires: list[str]) -> None:
    """Appends ``text`` to ``out`` with comments removed, string data blanked, continuations joined and escapes
    resolved. Records ``#requires`` comments that name modules or assemblies in ``requires``."""
    if depth > _PS_MAX_DEPTH:
        raise _ps_untokenizable("nesting too deep")
    n = len(text)
    i = 0
    token_start = True
    var_end = -1                                           # index just after the last ${...} variable
    while i < n:
        m = _PS_CODE_SPECIAL.search(text, i)
        if m is None:
            out.append(text[i:])
            return
        j = m.start()
        if j > i:
            out.append(text[i:j])
            token_start = False
            i = j
        c = text[i]
        nxt = _ps_char(text, i + 1)
        if c in "\r\n":
            out.append(c)
            token_start = True
            i += 1
        elif c.isspace():
            if _ps_is_ws(c):
                out.append(" ")
                token_start = True
            else:                                          # \x1c-\x1f: part of a token for pwsh
                out.append(c)
                token_start = False
            i += 1
        elif c in _PS_TERMINATORS:
            out.append(c)
            token_start = True
            i += 1
        elif c == "#":
            if not token_start:
                raise _ps_ambiguous("'#' inside a token")
            eol = _PS_EOL.search(text, i + 1)              # a line comment ends only at \r or \n
            e = eol.start() if eol is not None else n
            body = text[i + 1:e].translate(_PS_FOLD).lower()
            if _PS_REQUIRES_HEAD.match(body) and _PS_REQUIRES_LOAD.search(body):
                requires.append(text[i:e])
            i = e
        elif c == "<" and nxt == "#":
            if not token_start:
                raise _ps_ambiguous("'<#' inside a token")
            e = text.find("#>", i + 2)                     # block comments do not nest: the first #> ends it
            if e < 0:
                raise _ps_untokenizable("unterminated block comment")
            out.append("\n" if ("\n" in text[i:e] or "\r" in text[i:e]) else " ")
            i = e + 2
            token_start = True
        elif c == "@" and (nxt in _PS_SQ or nxt in _PS_DQ):
            end = _ps_here_string_end(text, i, depth, out, requires)
            if not token_start:
                # Inside a bare-word token ``@`` is a plain character and the quote opens an ordinary quoted part.
                # Accept only when that reading ends on the same quote (the footer's), so both see the same data.
                scratch: list[str] = []
                try:
                    alt = (_ps_sq_end(text, i + 2) if nxt in _PS_SQ
                           else _ps_dq_end(text, i + 2, False, depth, scratch, [], scan_inner=False))
                except _PsRefusal:
                    alt = -1
                if alt != end - 1:
                    raise _ps_ambiguous("here-string header inside a token")
            i = end
            token_start = False
        elif c in _PS_SQ:
            i = _ps_sq_end(text, i + 1)
            out.append("''")
            token_start = False
        elif c in _PS_DQ:
            out.append('"')
            i = _ps_dq_end(text, i + 1, False, depth, out, requires)
            out.append('"')
            token_start = False
        elif c == "$" and nxt in ("$", "?", "^"):           # $$ $? $^: the next { or ( starts a new token
            out.append(" ")                                # a variable token: nothing to match in it
            i += 2
            token_start = False
        elif c == "$" and nxt == "{":
            # ``${`` is a braced variable only where the ``$`` starts a variable: not in ``-p${`` (parameter token)
            # or ``@${`` (splat); this scan cannot tell those from ``x${a}`` inside a bare word.
            if not token_start:
                raise _ps_ambiguous("'${' inside a token")
            i = _ps_braced_var_end(text, i + 2)
            var_end = i
            out.append(" ")                                # a variable token: nothing to match in it
            token_start = False
        elif c == "$" and nxt == "(" and not token_start:
            # In a bare-word token pwsh ends ``$(`` by counting parens only; in an expression by real tokens. Both
            # agree when the inside holds nothing that could hide a paren (no quote, comment, backtick or ``${``).
            close = _ps_subexpr_close(text, i + 2)
            inner = text[i + 2:close]
            if _PS_SUBEXPR_UNSAFE.search(inner) or "${" in inner:
                raise _ps_ambiguous("'$(' inside a token")
            out.append("$(")
            _ps_scan_code(inner, depth + 1, out, requires)
            out.append(")")
            i = close + 1
            token_start = False
        elif c == ":":
            # Checked at every ``:``, not only at a token start: in expression mode ``-p:a'`` splits into ``-p`` and the
            # label ``:a'`` (pwsh 7.7), while in argument mode ``-p:`` is one parameter token.
            if _PS_LABEL_OPENER.match(text, i):
                raise _ps_ambiguous("quote or opener right after a :label")
            out.append(c)
            token_start = False
            i += 1
        elif c == "[":
            # An index after a variable or a string; anything else may start a type literal (``static[a, X]``).
            index = i == var_end or _ps_index_before(text, i)
            end = -1 if index else _ps_type_literal_end(text, i)      # raises on an assembly part
            if end < 0:
                out.append(c)
                i += 1
            else:                                          # a whole type literal: inner brackets are not re-checked
                out.append(text[i:end].replace("`", ""))
                i = end
            token_start = False
        elif c == "`":
            if nxt == "":
                raise _ps_untokenizable("backtick at end of text")
            if nxt in "\r\n":                              # line continuation: whitespace, keeps token_start
                i += 3 if (nxt == "\r" and _ps_char(text, i + 2) == "\n") else 2
                out.append(" ")
            else:                                          # escaped char: kept, so Import`-DscResource still matches
                out.append(nxt)
                i += 2
                token_start = False
        else:                                              # '<', '@', '$' that start nothing special
            out.append(c)
            token_start = False
            i += 1


def _ps_without_block_comments(t: str) -> str:
    """``t`` with every ``<#...#>`` replaced by a space (an unclosed one runs to the end). Linear: plain ``find``."""
    parts: list[str] = []
    pos = 0
    while True:
        s = t.find("<#", pos)
        if s < 0:
            parts.append(t[pos:])
            return " ".join(parts)
        parts.append(t[pos:s])
        e = t.find("#>", s + 2)
        if e < 0:
            return " ".join(parts)
        pos = e + 2


def _ps_backstop_views(text: str) -> list[str]:
    """``text`` as the backstop matches it: NFKC, casefolded, ``_PS_FOLD`` applied, backticks removed. A line
    continuation is replaced by a space in the first view and removed in the second (only made when there is one). The
    last view is the first with ``<#...#>`` removed (naively: the first ``#>`` after each ``<#``) and whitespace runs
    collapsed to one space. A ``<#`` inside a string can steer that removal, so no rule depends on the last view alone
    for a load: ``using`` / ``requires`` already skip whitespace and comments in the other views (:class:`_PsNear`), a
    comment inside a type literal is itself refused (:class:`_PsTypeAssembly`), and the DSC lookup needs
    ``Import-DscResource``, one token in every view; the last view only adds refusals (``configuration <#c#> C { }``)."""
    t = unicodedata.normalize("NFKC", text).casefold().translate(_PS_FOLD)
    views = [t.replace("`\r\n", " ").replace("`\n", " ").replace("`\r", " ").replace("`", "")]
    if "`\n" in t or "`\r" in t:
        views.append(t.replace("`\r\n", "").replace("`\n", "").replace("`\r", "").replace("`", ""))
    views.append(_PS_WS_RUN.sub(" ", _ps_without_block_comments(views[0])))
    return views


def _ps_backstop(text: str) -> Optional[tuple[str, str]]:
    """The first ``_PS_BACKSTOP`` rule that matches ``text`` as ``(reason, "prescan_backstop_<rule>")``, else None.
    Pure; thread-safe. Strings and comments count: directive text inside data is refused too."""
    views = _ps_backstop_views(text)
    for reason, rule, rx in _PS_BACKSTOP:
        if any(rx.search(v) for v in _ps_rule_views(rx, views)):
            return reason, f"prescan_backstop_{rule}"
    return None


def _ps_rule_views(rx: Any, views: list[str]) -> list[str]:
    """The views a ``_PS_BACKSTOP`` matcher runs on: all of them, or all but the comment-stripped last one when the
    matcher sets ``stripped_view = False``."""
    return views if getattr(rx, "stripped_view", True) else views[:-1]


def prescan_powershell(text: str) -> Optional[tuple[str, str]]:
    """None when ``text`` holds no construct that makes pwsh's parser load or look up anything, else
    ``(reason, detail)`` with reason ``load_directive`` or ``prescan_untokenizable``. Pure; thread-safe.

    Two layers, and a document must pass both: the tokenizing scan (:func:`_ps_lexer_prescan`, which skips documents
    without a candidate word) and then, for every document that scan passes, the text-level :func:`_ps_backstop`."""
    refused = _ps_lexer_prescan(text)
    if refused is not None:
        return refused
    return _ps_backstop(text)


def _ps_lexer_prescan(text: str) -> Optional[tuple[str, str]]:
    """The tokenizing layer of :func:`prescan_powershell`: comments and string data stripped the way pwsh does."""
    probe = text.replace("`\r\n", "").replace("`\n", "").replace("`\r", "").replace("`", "")
    probe = probe.translate(_PS_FOLD).lower()
    if not any(w in probe for w in _PS_CANDIDATES) and not _PS_TYPE_REFUSAL.search(text):
        return None                                        # no directive word and no type literal the scan refuses
    if "--%" in probe:
        # After --% pwsh reads the rest of the line raw (to a newline or |): a quote or comment opener there opens nothing.
        return "prescan_untokenizable", "ambiguous: --% stop-parsing token"
    out: list[str] = []
    requires: list[str] = []
    try:
        _ps_scan_code(text, 0, out, requires)
    except _PsRefusal as r:
        return r.reason, r.detail
    except RecursionError:
        return "prescan_untokenizable", "nesting too deep"
    if requires:
        return "load_directive", "#requires"
    norm = "".join(out).translate(_PS_FOLD).lower()
    for name, rx in _PS_DIRECTIVES:
        if rx.search(norm):
            return "load_directive", name
    return None


class PowerShellUnavailable(RuntimeError):
    """No usable ``pwsh`` (PowerShell 7+). Callers must refuse (``require``) or tag, never treat it as "parses"."""


# One request per line on stdin: "<id> <base64(utf-8 text)>". One JSON line back per request. The text is only handed
# to Parser.ParseInput (builds the AST and the error list); nothing is invoked, dot-sourced or imported.
# Defence in depth behind ``prescan_powershell``: module lookups see only an empty directory (the process cwd is another
# empty directory), the worker calls no cmdlet (so nothing is auto-loaded), and any parse error that reports a module,
# assembly or DSC resource lookup comes back as ``load`` so the document is refused, never accepted.
# ParseInput also resolves type names WITHOUT reporting an error (``[a, SomeAssembly]`` asks the loader for
# SomeAssembly; ``[Some.Namespace.Type]`` can load a framework assembly or raise a resolve event). The worker therefore
# hooks AssemblyLoadContext.Default.Resolving, AppDomain.AssemblyResolve and AppDomain.AssemblyLoad (the resolve handlers
# return $null, so they never satisfy a request) and compares the loaded-assembly count around each parse: any event or
# new assembly is reported as ``load``. The caller then refuses the document and restarts the worker, so one document's
# loads never change the verdict on the next (the verdict is always "what a fresh worker does with this text").
_PWSH_WORKER = r"""
$ErrorActionPreference = 'Stop'
if (-not $env:ORRERY_PWSH_EMPTY_MODULES) { exit 3 }
$env:PSModulePath = $env:ORRERY_PWSH_EMPTY_MODULES
$utf8 = [System.Text.UTF8Encoding]::new($false)
[Console]::InputEncoding = $utf8
[Console]::OutputEncoding = $utf8
$in = [Console]::In
$out = [Console]::Out
$global:OrreryHits = [System.Collections.Generic.List[string]]::new()
$onResolving = [System.Func[System.Runtime.Loader.AssemblyLoadContext, System.Reflection.AssemblyName, System.Reflection.Assembly]]{
    param($context, $name) $global:OrreryHits.Add('AssemblyResolving'); return $null }
[System.Runtime.Loader.AssemblyLoadContext]::Default.add_Resolving($onResolving)
$onResolve = [System.ResolveEventHandler]{ param($sender, $info) $global:OrreryHits.Add('AssemblyResolve'); return $null }
[AppDomain]::CurrentDomain.add_AssemblyResolve($onResolve)
$onLoad = [System.AssemblyLoadEventHandler]{ param($sender, $info) $global:OrreryHits.Add('AssemblyLoad') }
[AppDomain]::CurrentDomain.add_AssemblyLoad($onLoad)
# TypeNotFound depends on what this host has loaded, not on the script text.
$ignored = @('TypeNotFound')
# ModuleNotFoundDuringParse, ErrorLoadingAssembly, CannotLoadAssembly*, DscResourcesNotFoundDuringParsing, ...
$loadRx = 'Module|Assembly|Dsc|Resource|DataFile'                 # case-sensitive: ErrorIds are PascalCase
function Get-OrreryVerdict([string]$text) {
    $tokens = $null; $errs = $null
    $before = [AppDomain]::CurrentDomain.GetAssemblies().Length
    $global:OrreryHits.Clear()
    $null = [System.Management.Automation.Language.Parser]::ParseInput($text, [ref]$tokens, [ref]$errs)
    $hits = $global:OrreryHits.ToArray()
    $after = [AppDomain]::CurrentDomain.GetAssemblies().Length
    $n = 0
    $load = @()
    foreach ($h in $hits) { if ($load -notcontains $h) { $load += $h } }
    if ($after -ne $before) { $load += 'AssemblyListChanged' }
    foreach ($e in $errs) {
        $eid = [string]$e.ErrorId
        if ($eid -cmatch $loadRx) { $load += $(if ($eid -match '^[A-Za-z0-9_.]+$') { $eid } else { 'Other' }) }
        elseif ($ignored -notcontains $eid) { $n++ }
    }
    $res = ',"errors":' + $n
    if ($load.Count -gt 0) { $res += ',"load":"' + ($load -join ',') + '"' }
    return $res
}
# Preload the runtime's trusted platform assemblies (the list ships with pwsh itself; ~290 assemblies, ~2 s): ParseInput
# loads one of them whenever a document names a framework type (``[Net.WebClient]``), and that load would otherwise be
# reported for about 5% of crawled documents. After this, a newly loaded assembly can only come from outside that list.
foreach ($tpaPath in ([string][System.AppContext]::GetData('TRUSTED_PLATFORM_ASSEMBLIES')).Split([System.IO.Path]::PathSeparator)) {
    try {
        $tpaName = [System.Reflection.AssemblyName]::new([System.IO.Path]::GetFileNameWithoutExtension($tpaPath))
        $null = [System.Runtime.Loader.AssemblyLoadContext]::Default.LoadFromAssemblyName($tpaName)
    } catch { }
}
# Warm-up: run every code path of Get-OrreryVerdict (and the parser on common constructs) many times, so assemblies the
# engine itself loads on first use (or when it compiles a hot script block) are loaded before the first real document.
$warm = @(
    "param([string]`$a)`nclass W { [int]`$x; [void] M([string]`$s) { } }`nenum E { A }`n" +
    "function f { [CmdletBinding()] param([Parameter(Mandatory)][string]`$p) }`n" +
    "`$h = @{ a = 1 }; `$l = [System.Collections.Generic.List[int]]::new(); 'x' -f 1; `"`$(1) `${a}`"`n" +
    "`$s = @'`nx`n'@`n# c`n<# c #>`nswitch (1) { 1 { } }; try { } catch { } finally { }`n",
    "function f {", "[a,]", "1")
for ($k = 0; $k -lt 40; $k++) { foreach ($w in $warm) { $null = Get-OrreryVerdict $w } }
$out.WriteLine('{"ready":true}'); $out.Flush()
while ($true) {
    $line = $in.ReadLine()
    if ($null -eq $line) { break }
    $sp = $line.IndexOf(' ')
    $id = $line.Substring(0, $sp)
    try {
        $text = $utf8.GetString([Convert]::FromBase64String($line.Substring($sp + 1)))
        $res = '{"id":' + $id + (Get-OrreryVerdict $text) + '}'
    } catch {
        $res = '{"id":' + $id + ',"fault":true}'
    }
    $out.WriteLine($res); $out.Flush()
}
"""


def _pwsh_worker_env(root: str, exe: str) -> dict[str, str]:
    """A scrubbed environment for the worker: nothing inherited but what the OS loader needs; home, temp and the module
    path point into ``root`` (a fresh private temp directory), and pwsh telemetry / update checks are off."""
    home = os.path.join(root, "home")
    tmp = os.path.join(root, "tmp")
    modules = os.path.join(root, "modules")
    env = {"PSModulePath": modules, "ORRERY_PWSH_EMPTY_MODULES": modules,
           "POWERSHELL_TELEMETRY_OPTOUT": "1", "POWERSHELL_UPDATECHECK": "Off",
           "DOTNET_CLI_TELEMETRY_OPTOUT": "1", "DOTNET_NOLOGO": "1",
           "HOME": home, "TEMP": tmp, "TMP": tmp, "TMPDIR": tmp}
    path = [os.path.dirname(exe)]
    if os.name == "nt":
        for key in ("SystemRoot", "SystemDrive", "windir", "PATHEXT", "PROCESSOR_ARCHITECTURE", "NUMBER_OF_PROCESSORS",
                    "OS"):
            value = os.environ.get(key)
            if value:
                env[key] = value
        env.update(USERPROFILE=home, APPDATA=os.path.join(home, "AppData", "Roaming"),
                   LOCALAPPDATA=os.path.join(home, "AppData", "Local"))
        if env.get("SystemRoot"):
            path.append(os.path.join(env["SystemRoot"], "System32"))
    else:
        for key in ("LANG", "LC_ALL", "LC_CTYPE"):
            value = os.environ.get(key)
            if value:
                env[key] = value
        env.update(XDG_CONFIG_HOME=os.path.join(home, ".config"), XDG_CACHE_HOME=os.path.join(home, ".cache"),
                   XDG_DATA_HOME=os.path.join(home, ".local", "share"))
        path += ["/usr/bin", "/bin"]
    env["PATH"] = os.pathsep.join(p for p in path if p)
    return env


_WORKER_EXIT_WAIT_S = 30.0


def _remove_worker_root(root: str, proc: Optional[subprocess.Popen]) -> None:
    """Removes the worker's temp directory. If that fails (on Windows a child still alive holds its cwd), waits up to
    ``_WORKER_EXIT_WAIT_S`` for ``proc`` to exit and retries once; a second failure is logged, not raised."""
    try:
        shutil.rmtree(root)
        return
    except FileNotFoundError:
        return
    except OSError:
        pass
    if proc is not None and proc.poll() is None:
        try:
            proc.wait(timeout=_WORKER_EXIT_WAIT_S)
        except subprocess.TimeoutExpired:
            pass
    try:
        shutil.rmtree(root)
    except FileNotFoundError:
        return
    except OSError as exc:
        _LOG.warning("could not remove pwsh worker temp directory %s: %s", root, exc)


class PowerShellTrustError(ValueError):
    """The pwsh worker was requested without ``trusted_input=True``."""


class PowerShellParser:
    """PowerShell syntax check through one long-lived ``pwsh`` worker (``Parser.ParseInput``; parse only, never run).

    NEVER give it crawled or third-party text. ``Parser.ParseInput`` resolves attacker-chosen assembly and module names
    (relative paths included) while it parses, before any check of ours can stop it, and the text layers below
    (:func:`prescan_powershell`) are a best-effort filter with known open bypasses, not a guard (four failed security
    reviews, F157-F162). The constructor therefore refuses to build without an explicit ``trusted_input=True``, which
    asserts that every document handed to ``check`` was written by the operator (fixtures, own scripts). The corpus gate
    for PowerShell is the tree-sitter-pwsh parser (:class:`TreeSitterParser`), which loads nothing.

    Every document first goes through :func:`prescan_powershell`; one that holds a module/assembly load directive, that
    the pre-scan cannot tokenize with confidence, or whose text (strings and comments included) spells a directive for
    the text backstop, is refused and never reaches pwsh. The worker runs with
    ``-NoProfile -NonInteractive``, a scrubbed environment (:func:`_pwsh_worker_env`), an empty module path and an empty
    private cwd; a parse error that reports a load attempt anyway is a refusal too (``load_directive``).

    Ownership: owns the child process, a reader thread and the worker's temp directory (removed when the child is
    killed); ``close()`` (also ``atexit``) kills the child. ``check`` is serialised by a lock (the pre-scan runs outside
    it). A timed-out or dead worker is killed and restarted for the next document. ``refusals`` counts refused documents
    by detail. Constructor raises :class:`PowerShellUnavailable` when ``pwsh`` is absent or fails its start-up handshake.
    """

    def __init__(self, timeout_s: float = 10.0, pwsh: Optional[str] = None, startup_timeout_s: float = 60.0,
                 *, trusted_input: bool = False):
        if trusted_input is not True:
            raise PowerShellTrustError(
                "PowerShellParser runs real pwsh Parser.ParseInput, which resolves attacker-chosen assembly and module names "
                "(relative paths included) before any of our checks can stop it; it must never see crawled or third-party "
                "text. Pass trusted_input=True only for text the operator wrote. The corpus PowerShell gate is "
                "tree-sitter-pwsh (ParserRegistry().with_tree_sitter()).")
        exe = pwsh if pwsh is not None else shutil.which("pwsh")
        if not exe:
            raise PowerShellUnavailable("pwsh (PowerShell 7+) not found on PATH")
        self._exe = exe
        self._timeout = timeout_s
        self._startup_timeout = startup_timeout_s
        self.name = "powershell-parser"
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._root: Optional[str] = None
        self._q: "queue.Queue[Optional[bytes]]" = queue.Queue()
        self._next_id = 0
        self.restarts = 0
        self.refusals: "collections.Counter[str]" = collections.Counter()
        self._start()
        atexit.register(self.close)

    def _start(self) -> None:
        encoded = base64.b64encode(_PWSH_WORKER.encode("utf-16-le")).decode("ascii")
        root = tempfile.mkdtemp(prefix="orrery-pwsh-")
        cwd = os.path.join(root, "cwd")
        try:
            for sub in ("cwd", "modules", "home", "tmp"):
                os.mkdir(os.path.join(root, sub))
            proc = subprocess.Popen(
                [self._exe, "-NoLogo", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0,
                cwd=cwd, env=_pwsh_worker_env(root, self._exe))
        except OSError as exc:
            _remove_worker_root(root, None)
            raise PowerShellUnavailable(f"cannot start {self._exe}: {exc}") from exc
        except BaseException:
            _remove_worker_root(root, None)
            raise
        self._root = root
        self._proc = proc
        q: "queue.Queue[Optional[bytes]]" = queue.Queue()

        def pump() -> None:
            assert proc.stdout is not None
            for raw in iter(proc.stdout.readline, b""):
                q.put(raw)
            q.put(None)

        try:
            threading.Thread(target=pump, daemon=True).start()
            self._q = q
            line = q.get(timeout=self._startup_timeout)
            hello = json.loads(line) if line is not None else None
            ok = isinstance(hello, dict) and hello.get("ready") is True
        except (queue.Empty, ValueError):
            ok = False
        except BaseException:
            self._kill()
            raise
        if not ok:
            self._kill()
            raise PowerShellUnavailable(f"{self._exe} did not complete the parser handshake")

    def _kill(self) -> None:
        proc, self._proc = self._proc, None
        root, self._root = self._root, None
        if proc is None:
            if root is not None:
                _remove_worker_root(root, None)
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
        if root is not None:
            _remove_worker_root(root, proc)

    def close(self) -> None:
        with self._lock:
            self._kill()

    def __enter__(self) -> "PowerShellParser":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def _ask(self, text: str) -> tuple[Optional[dict], bool]:
        """One round trip -> (reply, timed_out). reply is None when the worker died, stalled or answered garbage; the
        worker is then killed and the next call starts a fresh one. ``text`` must already have passed the pre-scan."""
        if self._proc is None:
            self._start()
            self.restarts += 1
        self._next_id += 1
        rid = self._next_id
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
        """None = parses with zero errors. ``load_directive`` / ``prescan_untokenizable`` = refused (see class doc).
        A timeout is final; a dead worker is restarted once and the document retried. A worker that reports a load is
        killed after the reply (the next document gets a fresh one)."""
        if text.startswith("\ufeff"):
            text = text[1:]
        refused = prescan_powershell(text)
        with self._lock:
            if refused is not None:
                self.refusals[refused[1]] += 1
                return refused[0]
            for _attempt in (0, 1):
                reply, timed_out = self._ask(text)
                if timed_out:
                    return "parse_timeout"
                if reply is not None:
                    if reply.get("fault"):
                        # The worker caught an exception mid-parse: its state is unknown, so restart it too.
                        self._kill()
                        return "parser_crash"
                    if reply.get("load"):
                        # The parse may have loaded something into the worker: restart it before the next document.
                        self.refusals[f"worker:{reply['load']}"] += 1
                        self._kill()
                        return "load_directive"
                    return None if reply.get("errors") == 0 else "syntax_error"
            return "parser_crash"


class TieredPowerShellParser:
    """Tree-sitter first, then the pwsh worker only on documents tree-sitter accepted. A tree-sitter refusal is final, so
    the pwsh worker never sees a document the pure parser already refused. The token-AST / comment capabilities are
    tree-sitter's and are delegated to it."""

    def __init__(self, tree_sitter_parser: "TreeSitterParser", worker: "PowerShellParser"):
        self.tree_sitter = tree_sitter_parser
        self.worker = worker
        self.name = f"{tree_sitter_parser.name}+{worker.name}"

    def replace_tree_sitter(self, tree_sitter_parser: "TreeSitterParser") -> None:
        """Swaps only the tree-sitter half; the pwsh worker (and its process) is untouched."""
        self.tree_sitter = tree_sitter_parser
        self.name = f"{tree_sitter_parser.name}+{self.worker.name}"

    def check(self, text: str) -> Optional[str]:
        verdict = self.tree_sitter.check(text)
        if verdict is not None:
            return verdict
        return self.worker.check(text)

    def function_ast_hashes(self, text: str, min_tokens: int = 30) -> set[int]:
        return self.tree_sitter.function_ast_hashes(text, min_tokens)

    def rename_identifiers(self, text: str, prefix: str = "renamed_") -> str:
        return self.tree_sitter.rename_identifiers(text, prefix)

    def comment_spans(self, text: str) -> list[tuple[int, int]]:
        return self.tree_sitter.comment_spans(text)

    def close(self) -> None:
        self.worker.close()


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

    def with_tree_sitter(self, langs: Optional[Iterable[str]] = None, *, require: Iterable[str] = ()) -> "ParserRegistry":
        """Adds a grammar per language whose wheel is installed (``langs=None``: every language in the map, including
        ``powershell`` via tree-sitter-pwsh). A language in ``require`` that cannot be loaded raises ``ParserUnavailable``
        naming the package (fail closed) instead of being skipped. If a pwsh worker was registered earlier, it is kept as
        the second opinion behind the new tree-sitter PowerShell parser (see ``TieredPowerShellParser``)."""
        required = set(require)
        wanted = list(_TREE_SITTER_MODULES if langs is None else langs)
        try:
            import tree_sitter
        except ImportError:
            if required:
                pkgs = sorted({_TREE_SITTER_MODULES[l][0].replace("_", "-") for l in required if l in _TREE_SITTER_MODULES})
                raise ParserUnavailable(f"the PyPI package tree-sitter is not importable, so the parsers required for "
                                        f"{sorted(required)} cannot load (they also need {', '.join(pkgs) or 'a grammar package'})") from None
            return self
        for lang in wanted:
            if lang in self._parsers and lang in ("python", "json"):
                continue
            mod_name, attr = _TREE_SITTER_MODULES.get(lang, (None, None))  # type: ignore[assignment]
            if not mod_name:
                if lang in required:
                    raise ParserUnavailable(f"no tree-sitter grammar is mapped for required language {lang!r}")
                continue
            try:
                mod = importlib.import_module(mod_name)
                ts_parser = TreeSitterParser(lang, tree_sitter.Language(getattr(mod, attr)()))
            except (ImportError, AttributeError, TypeError, ValueError) as exc:
                if lang in required:
                    pkg = mod_name.replace("_", "-")
                    raise ParserUnavailable(
                        f"the {lang} syntax check needs the PyPI package {pkg} (module {mod_name}), which failed to load: {exc}"
                    ) from exc
                continue
            existing = self._parsers.get(lang)
            if isinstance(existing, PowerShellParser):
                self._parsers[lang] = TieredPowerShellParser(ts_parser, existing)
            elif isinstance(existing, TieredPowerShellParser):
                existing.replace_tree_sitter(ts_parser)  # keep the tier and its worker; upgrade only the tree-sitter half
            else:
                self._parsers[lang] = ts_parser
        for lang in required:
            have = self._parsers.get(lang)
            if lang == "powershell":
                # Only tree-sitter satisfies a required PowerShell check, never the pwsh worker alone.
                if not isinstance(have, (TreeSitterParser, TieredPowerShellParser)):
                    raise ParserUnavailable("required language 'powershell' has no tree-sitter parser (the pwsh worker "
                                            "alone does not satisfy it; it needs the PyPI package tree-sitter-pwsh)")
            elif have is None:
                raise ParserUnavailable(f"required language {lang!r} has no parser (not requested from with_tree_sitter)")
        return self

    def with_powershell(self, *, trusted_input: bool = False, required: bool = False,
                        timeout_s: float = 10.0) -> "ParserRegistry":
        """Opt-in pwsh worker, only for text the operator wrote: pwsh ``Parser.ParseInput`` resolves attacker-chosen
        assembly and module names (relative paths included) before any of our checks can stop it, so it must never see
        crawled or third-party text. ``trusted_input=True`` is required (``PowerShellTrustError`` otherwise); no
        production caller passes it. It is NOT part of the default registry. Order when both are registered, in either call order: the
        tree-sitter PowerShell parser runs first and the pwsh worker only sees documents tree-sitter accepted. With no
        tree-sitter PowerShell parser the pwsh worker stands alone. Without pwsh nothing is registered (``require`` then
        drops with ``parser_unavailable`` and ``calibrate`` says ``tag_only``); ``required=True`` raises instead."""
        try:
            worker = PowerShellParser(timeout_s=timeout_s, trusted_input=trusted_input)
        except PowerShellUnavailable:
            if required:
                raise
            return self
        existing = self._parsers.get("powershell")
        if isinstance(existing, TreeSitterParser):
            self._parsers["powershell"] = TieredPowerShellParser(existing, worker)
        else:
            self._parsers["powershell"] = worker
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
