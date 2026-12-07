"""Licence policy, SPDX expression parser, row-level and file-level licence gates.

No model, no ScanCode: classification is table and regex driven. Every regex uses bounded quantifiers or
linear-time constructs, so a scan is linear in the input (tested on a 1 MB adversarial input).
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

from .framework import Gate, GateResult, Row, RunContext, Verdict
from .langscope import _FAMILY as _COMMENT_FAMILY
from .langscope import canonical_from_label, comment_spans

HERE = Path(__file__).resolve().parent
LICENCE_DATA = HERE / "licence_data"

PER_FILE_TOKENS = frozenset({"stack-v2-per-file", "stack-v3-per-file", "odc-by+per-file", "refinecode-per-file"})
ALLOWED_CLASSES = frozenset({"permissive", "attribution", "no_license"})
BLOCKED_CLASSES = frozenset({"copyleft", "restricted_no_training", "restricted_other"})
# least to most restrictive (``_rank``: OR takes the least, AND the most restrictive class)
_ORDER = ["permissive", "attribution", "no_license", "unknown", "copyleft", "restricted_other", "restricted_no_training"]


class SourceBlocked(Exception):
    """A dataset-level licence or terms problem; maps to exit code 3."""


# --------------------------------------------------------------------------- SPDX ids and expressions

def _norm_id(raw: str) -> str:
    s = raw.strip().lower().replace("_", "-") if raw.strip().lower() != "no_license" else "no_license"
    if s.endswith("+") and len(s) > 1:
        s = s[:-1] + "-or-later"
    for suffix in ("-or-later", "-only"):
        if s.endswith(suffix):
            s = s[: -len(suffix)]
    return s


@dataclass
class _Node:
    op: str  # "id", "and", "or"
    value: str = ""
    kids: list["_Node"] = field(default_factory=list)
    exception: str = ""  # the ``WITH <exception>`` of an id node ("" when there is none)


_TOKEN = re.compile(r"\(|\)|[A-Za-z0-9.+_:\-]{1,128}")


def parse_spdx_expression(expr: str) -> _Node:
    """AND/OR/WITH and parentheses. Raises ValueError on malformed input (callers treat that as unknown). The
    exception of ``<id> WITH <exception>`` is kept on the id node (``_Node.exception``) and classified by
    ``LicencePolicy``: it is never dropped."""
    toks = _TOKEN.findall(expr)
    if not toks or len(toks) > 64:
        raise ValueError("empty or oversized SPDX expression")
    pos = 0

    def peek() -> Optional[str]:
        return toks[pos] if pos < len(toks) else None

    def atom() -> _Node:
        nonlocal pos
        t = peek()
        if t is None:
            raise ValueError("unexpected end")
        if t == "(":
            pos += 1
            n = or_expr()
            if peek() != ")":
                raise ValueError("missing )")
            pos += 1
            return n
        if t == ")" or t.upper() in ("AND", "OR", "WITH"):
            raise ValueError(f"unexpected {t}")
        pos += 1
        node = _Node("id", t)
        if peek() is not None and peek().upper() == "WITH":  # type: ignore[union-attr]
            pos += 1
            exc = peek()
            if exc is None or exc in ("(", ")") or exc.upper() in ("AND", "OR", "WITH"):
                raise ValueError("WITH without exception")
            node.exception = exc
            pos += 1
        return node

    def and_expr() -> _Node:
        nonlocal pos
        kids = [atom()]
        while peek() is not None and peek().upper() == "AND":  # type: ignore[union-attr]
            pos += 1
            kids.append(atom())
        return kids[0] if len(kids) == 1 else _Node("and", kids=kids)

    def or_expr() -> _Node:
        nonlocal pos
        kids = [and_expr()]
        while peek() is not None and peek().upper() == "OR":  # type: ignore[union-attr]
            pos += 1
            kids.append(and_expr())
        return kids[0] if len(kids) == 1 else _Node("or", kids=kids)

    node = or_expr()
    if pos != len(toks):
        raise ValueError("trailing tokens")
    return node


def _ids_of(node: _Node) -> list[str]:
    if node.op == "id":
        return [node.value]
    out: list[str] = []
    for k in node.kids:
        out.extend(_ids_of(k))
    return out


# --------------------------------------------------------------------------- policy

_NON_ALNUM = re.compile(r"[^a-z0-9]")
# Applied to the alphanumeric-only lower-case form of an id, so "GPL v2+", "AGPLv3", "gnu-gpl" all reduce to one spelling.
_LOOSE_COPYLEFT = re.compile(
    r"(?:(?:gnu)?[al]?gpl|mpl|eupl|osl|epl|cddl|cpl|rpl|gfdl|sspl|odbl)(?:v?\d[0-9a-z]{0,12})?"
    r"|cecill[0-9a-z]{0,6}")
_LOOSE_CC_SA = re.compile(r"ccbysa[0-9a-z]{0,8}")
_LOOSE_CC_NC_ND = re.compile(r"ccby(?:nc|nd)[0-9a-z]{0,10}")
_EXPR_NOISE = frozenset({"gnu", "license", "licence", "licensed", "the", "version", "only", "later", "general", "public"})
_OR_LATER = re.compile(r"[ \t]{1,4}(?:or|and)[ \t]{1,4}(?:any[ \t]{1,4})?(?:later|newer)(?:[ \t]{1,4}version)?[ \t]{0,4}$", re.IGNORECASE)
_VERSION_TOKEN = re.compile(r"v?\d+(?:\.\d+){0,3}\+?")


class LicencePolicy:
    def __init__(self, classes_path: Path | None = None, *, copyleft_disjunction: str = "drop"):
        if copyleft_disjunction not in ("drop", "allow_if_permissive_option"):
            raise ValueError("copyleft_disjunction must be 'drop' or 'allow_if_permissive_option'")
        data = json.loads((classes_path or LICENCE_DATA / "spdx_classes.json").read_text(encoding="utf-8"))
        self.exact: dict[str, str] = dict(data["exact"])
        self.prefix: list[tuple[str, str]] = [(p, c) for p, c in data["prefix"]]
        marks = data.get("restricted_markers", {})
        self._marker_no_training: tuple[str, ...] = tuple(marks.get("restricted_no_training", ()))
        self._marker_other: tuple[str, ...] = tuple(marks.get("restricted_other", ()))
        self._marker_tokens: frozenset[str] = frozenset(marks.get("restricted_tokens", ()))
        self.benign_exceptions: frozenset[str] = frozenset(data.get("with_exceptions_benign", ()))
        self.copyleft_disjunction = copyleft_disjunction
        from . import reuse  # seed permissive ids with the fetcher's allow list
        for lid in reuse.fm.ALLOWED_LICENSES:
            self.exact.setdefault(lid, "permissive")

    @classmethod
    def from_config(cls, path: Path) -> "LicencePolicy":
        cfg = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(copyleft_disjunction=cfg.get("copyleft_disjunction", "drop"))

    def classify_id(self, raw: str) -> str:
        key = _norm_id(raw)
        if key in self.exact:
            return self.exact[key]
        full = raw.strip().lower()
        if full in self.exact:
            return self.exact[full]
        marked = self._restricted_marker(key)
        if marked is not None:
            return marked
        for pre, cls in self.prefix:
            if key.startswith(pre) or full.startswith(pre):
                return cls
        return self.classify_loose(raw)

    def _restricted_marker(self, key: str) -> Optional[str]:
        """The restricted class of an id (already ``_norm_id``-ed and not listed exactly) that carries a no-training,
        non-commercial, no-military/nuclear or Commons Clause marker, else None. Looks at the whole id, so a restriction
        appended to a permissive id (``BSD-3-Clause-NonCommercial``, ``CC-BY-4.0-NC``) still drops it."""
        compact = _NON_ALNUM.sub("", key)
        if any(m in compact for m in self._marker_no_training):
            return "restricted_no_training"
        if any(m in compact for m in self._marker_other):
            return "restricted_other"
        if self._marker_tokens.intersection(t for t in re.split(r"[^a-z0-9]+", key) if t):
            return "restricted_other"
        return None

    def classify_exception(self, raw: str) -> str:
        """Class of the exception of ``<id> WITH <exception>``: ``permissive`` for a known benign exception (one that
        only adds permissions: LLVM-exception, Classpath-exception-2.0, GCC/Autoconf/Bison/Font exceptions, ...), a
        restricted class for Commons Clause / no-AI / non-commercial terms, else ``unknown``."""
        key = raw.strip().lower().replace("_", "-")
        listed = self.exact.get(key)
        if listed in ("restricted_no_training", "restricted_other"):
            return listed
        marked = self._restricted_marker(key)
        if marked is not None:
            return marked
        if key in self.benign_exceptions:
            return "permissive"
        return "unknown"

    @staticmethod
    def classify_loose(raw: str) -> str:
        """Non-canonical spellings (``GPL``, ``GPLv2``, ``AGPLv3``, ``LGPL``, ``MPL``, ``CC BY-SA`` ...) on the
        alphanumeric-only form. Returns a copyleft/restricted class or ``unknown``; never a permissive class."""
        compact = _NON_ALNUM.sub("", raw.lower())
        if not compact:
            return "unknown"
        if _LOOSE_COPYLEFT.fullmatch(compact) or _LOOSE_CC_SA.fullmatch(compact):
            return "copyleft"
        if _LOOSE_CC_NC_ND.fullmatch(compact):
            return "restricted_other"
        return "unknown"

    def leaf_class(self, node: _Node) -> str:
        """Class of an id node: its licence id and, for ``<id> WITH <exception>``, the exception; the more restrictive
        of the two decides (a benign exception leaves the licence class unchanged)."""
        base = self.classify_id(node.value)
        if not node.exception:
            return base
        exc = self.classify_exception(node.exception)
        if exc == "permissive":
            return base
        return _ORDER[max(_ORDER.index(base), _ORDER.index(exc))]

    def _leaf_classes(self, node: _Node) -> list[str]:
        if node.op == "id":
            return [self.leaf_class(node)]
        out: list[str] = []
        for k in node.kids:
            out.extend(self._leaf_classes(k))
        return out

    def _rank(self, node: _Node) -> str:
        """Best-case class of an expression: OR picks the best alternative, AND the worst component."""
        if node.op == "id":
            return self.leaf_class(node)
        ranks = [self._rank(k) for k in node.kids]
        idx = [_ORDER.index(r) for r in ranks]
        return _ORDER[min(idx)] if node.op == "or" else _ORDER[max(idx)]

    def classify_expression(self, expr: str) -> tuple[str, list[str]]:
        """-> (class, ids). For a malformed expression the class is 'unknown'."""
        expr = expr.strip()
        if expr.lower() in PER_FILE_TOKENS:
            return "per_file", [expr.lower()]
        try:
            node = parse_spdx_expression(expr)
        except ValueError:
            return "unknown", []
        return self._rank(node), _ids_of(node)

    def evaluate_file_expression(self, expr: str) -> tuple[Optional[str], list[str]]:
        """-> (reason or None, ids) for an SPDX-License-Identifier expression found in a file.

        Reasons: ``copyleft_spdx``, ``copyleft_disjunction``, ``restricted_spdx``, ``no_training_terms`` (all drops) and
        ``unknown_spdx`` (the file declares a licence this policy cannot classify: the caller quarantines it, it never
        passes). A malformed expression is read token by token, so ``GPL v2 or later`` still drops.
        """
        expr = _OR_LATER.sub("+", expr)
        try:
            node = parse_spdx_expression(expr)
        except ValueError:
            return self._evaluate_malformed(expr)
        ids = _ids_of(node)
        classes = self._leaf_classes(node)
        if "restricted_no_training" in classes:
            return "no_training_terms", ids
        if "copyleft" not in classes:
            if any(c in BLOCKED_CLASSES for c in classes) and self._rank(node) in BLOCKED_CLASSES:
                return "restricted_spdx", ids
            if self._rank(node) == "unknown":
                return "unknown_spdx", ids
            return None, ids
        best = self._rank(node)
        if best == "copyleft":
            return "copyleft_spdx", ids
        if best in ("restricted_other", "restricted_no_training"):
            return "restricted_spdx", ids
        # a copyleft id appears, but another alternative is allowed (disjunction)
        if self.copyleft_disjunction == "drop":
            return "copyleft_disjunction", ids
        if best == "unknown":
            return "unknown_spdx", ids
        return None, ids

    def _evaluate_malformed(self, expr: str) -> tuple[Optional[str], list[str]]:
        toks = [t for t in _TOKEN.findall(expr) if t not in ("(", ")") and t.upper() not in ("AND", "OR", "WITH")]
        toks = [t for t in toks if t.lower() not in _EXPR_NOISE and not _VERSION_TOKEN.fullmatch(t.lower())]
        classes = [self.classify_id(t) for t in toks]
        if self.classify_loose(expr) == "copyleft":
            classes.append("copyleft")
        if "restricted_no_training" in classes:
            return "no_training_terms", toks
        if "copyleft" in classes:
            return "copyleft_spdx", toks
        if any(c in ("restricted_other",) for c in classes):
            return "restricted_spdx", toks
        if not toks or any(c == "unknown" for c in classes):
            return "unknown_spdx", toks
        return None, toks

    def check_dataset(self, expr: str) -> str:
        """Dataset-level preflight. Returns the class; raises SourceBlocked for copyleft/restricted/unknown."""
        cls, _ids = self.classify_expression(expr)
        if cls == "per_file" or cls in ALLOWED_CLASSES:
            return cls
        if cls == "copyleft":
            raise SourceBlocked(f"dataset licence {expr!r} is copyleft/share-alike (owner decision 3)")
        if cls in ("restricted_no_training", "restricted_other"):
            raise SourceBlocked(f"dataset licence {expr!r} is restricted ({cls})")
        raise SourceBlocked(f"dataset licence {expr!r} is unresolved")


# --------------------------------------------------------------------------- file level

def _words(w: str) -> str:
    return r"\s{1,8}".join(w.split())


_HEADER_PATTERNS: tuple[tuple[str, "re.Pattern[str]"], ...] = tuple(
    (name, re.compile(rx, re.IGNORECASE)) for name, rx in (
        ("gnu_gpl", r"gnu\s{1,8}(?:lesser\s{1,8}|library\s{1,8}|affero\s{1,8})?general\s{1,8}public\s{1,8}licen[cs]e"),
        ("gpl_version_clause", _words("either version") + r"\s{1,8}[23](?:\.\d)?\s{1,8}" + _words("of the licen") + r"[cs]e"),
        ("gnu_org_licenses", r"gnu\.org/licenses"),
        ("mpl", r"mozilla\s{1,8}public\s{1,8}licen[cs]e|mozilla\.org/mpl"),
        ("eupl", r"european\s{1,8}union\s{1,8}public\s{1,8}licen[cs]e"),
        ("osl", r"open\s{1,8}software\s{1,8}licen[cs]e"),
        ("cc_by_sa", r"creative\s{1,8}commons\s{1,8}attribution[\s\-]{1,4}sharealike|creativecommons\.org/licenses/by-sa"
                     r"|\bcc[\s\-]{1,3}by[\s\-]{1,3}sa\b"),
        ("epl", r"eclipse\s{1,8}public\s{1,8}licen[cs]e"),
        ("cddl", r"common\s{1,8}development\s{1,8}and\s{1,8}distribution\s{1,8}licen[cs]e"),
        ("cecill", r"\bcecill(?:-[a-z0-9.]{1,4})?\b"),
        ("ms_rl", r"microsoft\s{1,8}reciprocal\s{1,8}licen[cs]e"),
        ("odbl", r"open\s{1,8}database\s{1,8}licen[cs]e"),
        ("gfdl", r"gnu\s{1,8}free\s{1,8}documentation\s{1,8}licen[cs]e"),
    ))
# Licence classes the owner decisions do not cover (CC BY-NC / BY-ND) are excluded by default (fail closed).
_RESTRICTED_PATTERNS: tuple[tuple[str, "re.Pattern[str]"], ...] = tuple(
    (name, re.compile(rx, re.IGNORECASE)) for name, rx in (
        ("cc_by_nc_nd", r"\bcc[\s\-]{1,3}by[\s\-]{1,3}n[cd]\b|creativecommons\.org/licenses/by-n[cd]"
                        r"|creative\s{1,8}commons\s{1,8}attribution[\s\-]{1,4}(?:non[\s\-]?commercial|no[\s\-]?deriv)"),
    ))
# A match that is itself the object of a compatibility remark ("GPL-compatible", "compatible with the GPL", "non-GPL",
# "not GPL") is not copyleft. The exemption looks only at the words immediately around the match, never at the whole
# line: a real statement such as "under the GNU General Public License v3 (compatible with Apache)" must still drop.
_COMPAT_BEFORE = re.compile(
    r"(?:compatib\w{0,8}[ \t]{1,4}(?:with|to|under)[ \t]{1,4}(?:the[ \t]{1,4}|a[ \t]{1,4})?(?:gnu[ \t]{1,4})?"
    r"|\bnon[ \t\-]{0,2}|\bnot[ \t]{1,4}(?:a[ \t]{1,4}|under[ \t]{1,4}the[ \t]{1,4})?)$", re.IGNORECASE)
_COMPAT_AFTER = re.compile(r"^(?:[ \t\-]{0,2}compatib|[ \t]?-[ \t]?free\b)", re.IGNORECASE)
# Value-level remark inside a ``License: X`` value: the whole value is the remark.
_COMPAT = re.compile(r"compatib|\bnon[\s\-]?gpl\b|\bgpl[\s\-]?free\b|\bnot\s{1,4}(?:a\s{1,4})?gpl", re.IGNORECASE)
# ``@license X`` docblock tags and ``License: X`` comment keys (PHP/WordPress/Drupal style headers).
_LICENSE_KV = re.compile(
    r"^[ \t]{0,20}(?:/\*{1,3}|\*|//{1,2}|#{1,3}|--|;{1,2}|<!--|\"\"\"|''')?[ \t]{0,4}"
    r"(?:@licen[cs]e[ \t]{0,3}:?|licen[cs]e[ \t]{0,3}:)[ \t]{1,4}([^\r\n]{1,100})", re.IGNORECASE | re.MULTILINE)
# Machine-readable declarations: JSON/TOML/YAML keys (``"license": "GPL-3.0"``, ``"licenses": ["MIT", "GPL-2.0"]``),
# assignments (``__license__ = 'GPL'``, ``setup(license='GPL-3.0')``, gemspec ``s.license = ...``, Cargo ``license = ...``).
# The key must stand alone (``sublicense``/``license_file`` do not match); every quoted value is classified separately.
_LICENSE_DECL = re.compile(
    r"""(?<![A-Za-z0-9])(?:__)?licen[cs]e(?P<pl>s)?(?:__)?(?P<q>["'])?[ \t]{0,8}(?::|=>|:=|=)[ \t\r\n]{0,12}"""
    r"""(?:\[[ \t\r\n]{0,12})?(?:\{[ \t\r\n]{0,12}["']?(?:type|name|spdx|id|text)["']?[ \t]{0,8}(?::|=)[ \t]{0,8})?"""
    r"""(?P<vals>(?:["'][^"'\r\n]{1,100}["'](?![ \t]{0,8}:)(?:[ \t\r\n]{0,12},[ \t\r\n]{0,12})?){1,8})""", re.IGNORECASE)
_QUOTED = re.compile(r"""["']([^"'\r\n]{1,100})["']""")
# XML: <license>GPL-3.0</license>, <licenses><license><name>GNU ...</name>
_LICENSE_XML = re.compile(r"<licen[cs]es?>[ \t\r\n]{0,8}(?:<name>[ \t]{0,4})?([^<\r\n]{1,100})<", re.IGNORECASE)
_KV_TAIL = re.compile(r"(?:\*/|-->|\"\"\"|''')[\s\S]{0,8}$")
# Lines that may precede the licence comment without being code: tags, package/module lines, encoding cookies.
_PREAMBLE = re.compile(
    r"(?:package\s{1,4}[\w.]{1,200};?|module\s{1,4}[\w.]{1,200}[^\n]{0,40}|namespace\s{1,4}[\w\\]{1,200};?"
    r"|\#\s{0,4}-\*-[^\n]{0,80}-\*-|\#[^\n]{0,40}coding[:=][^\n]{0,40}|[\"']use strict[\"'];?|//\s{0,4}\+build[^\n]{0,80}"
    r"|//go:build[^\n]{0,80}|@file:[^\n]{0,100}|declare\(strict_types=1\);?)")
_PHP_OPEN = re.compile(r"<\?(?:php|=)?[ \t]{0,4}", re.IGNORECASE)
_BARE_TOKEN = re.compile(r"\b(?:A|L)?GPL(?:v?[23](?:\.[01])?)?\+?(?![A-Za-z0-9])|\bMPL(?:-?[12]\.[01])?\b|\bEUPL(?:-?1\.[0-2])?\b",
                         re.IGNORECASE)
# Short forms that are ordinary words when lower-case (cpl, epl, osl) are matched in capitals only.
_BARE_TOKEN_CS = re.compile(r"\b(?:EPL|OSL|CDDL|CPL|GFDL|SSPL|ODbL|MS-RL|CeCILL(?:-[A-C0-9.]{1,4})?)(?:-?[0-9](?:\.[0-9])?)?(?![A-Za-z0-9])")
_SPDX_LINE = re.compile(r"SPDX-License-Identifier[ \t]{0,4}:[ \t]{0,4}([^\r\n]{1,300})", re.IGNORECASE)
_SPDX_TAIL = re.compile(r"(?:\*/|-->|\"\"\"|'''|#}|\*\))\s{0,8}$")
_NO_TRAIN = tuple(re.compile(rx, re.IGNORECASE) for rx in (
    r"\bnot\s{1,8}(?:be\s{1,8})?used\s{1,8}(?:to|for)\s{1,8}(?:train|training)\b",
    r"\bmay\s{1,8}not\s{1,8}be\s{1,8}used\s{1,8}(?:to|for)\s{1,8}train",
    r"\b(?:machine\s{1,8}learning|ai|a\.i\.)\s{1,8}training\s{1,8}(?:is\s{1,8})?(?:strictly\s{1,8})?(?:prohibited|not\s{1,8}permitted|forbidden)",
    r"\b(?:no|do\s{1,4}not\s{1,8}use\s{1,8}for)\s{1,4}ai\s{1,8}training\b",
    r"\bnoai\b",
    r"\btext\s{1,8}and\s{1,8}data\s{1,8}mining\b[^\n]{0,80}\breserv",
    r"\btdm[\s\-]{1,3}reservation\b",
))
_PERMISSIVE_HEADERS = (
    ("Apache-2.0", re.compile(r"licensed\s{1,8}under\s{1,8}the\s{1,8}apache\s{1,8}licen[cs]e,?\s{1,8}version\s{1,8}2\.0", re.I)),
    ("MIT", re.compile(r"permission\s{1,8}is\s{1,8}hereby\s{1,8}granted,?\s{1,8}free\s{1,8}of\s{1,8}charge", re.I)),
    ("BSD", re.compile(r"redistribution\s{1,8}and\s{1,8}use\s{1,8}in\s{1,8}source\s{1,8}and\s{1,8}binary\s{1,8}forms", re.I)),
)
# Line-comment starts for the body scan of a language with no known comment syntax (no block tracking there). A lone
# ``*`` is never a comment start: outside a real ``/* ... */`` comment it is code (``*mpl = 0;``, ``*GPL, rest = parts``).
_BODY_COMMENT_START = ("//", "#", "/*", "--", "<!--", "rem ")
# The body scan (comment lines after the leading block) is stricter than the leading-block scan: tokens in capitals only
# (``mpl``/``gpl`` are ordinary identifiers in commented-out code), and each hit needs a version on or right after the
# token or a licence context word on the line.
_BARE_TOKEN_BODY = re.compile(_BARE_TOKEN.pattern)
_BODY_VERSION_AFTER = re.compile(r"[ \t]{0,2}(?:-|v|version[ \t]{1,2})?[ \t]{0,2}[0-9]", re.IGNORECASE)
_BODY_CONTEXT = re.compile(r"\b(?:licen[cs]e[ds]?|released|under)\b", re.IGNORECASE)
_COMMENT_START = ("//", "#", "/*", "*", "--", "<!--", ";", "rem ", "'", "\"\"\"", "'''", "%")


def _body_comment_lines(text: str, lang: Optional[str], parsers: Any = None) -> list[str]:
    """The comment lines the body bare-token scan searches, using the comment syntax of ``lang`` only.

    A language with a known comment syntax (Python, or a key in ``langscope._FAMILY``) goes through
    ``langscope.comment_spans``: the parser registry's grammar when one is loaded (tree-sitter knows strings), else
    the lexical scanner, which uses only that language's own line/block markers and skips delimiters inside simple
    quoted strings. So ``glob("**/*.py")`` or ``"/api/*"`` never opens a block comment, and Python/shell/Ruby have
    no ``/* */`` at all. An empty grammar result is re-checked lexically (a tree-sitter timeout also returns no
    spans). Python docstrings are not comments here (only ``#`` spans are kept). Any other language (unknown,
    Markdown, JSON): whole lines that start with a line-comment marker, with no block tracking.

    Pure function; allocates one string per comment line.
    """
    key = canonical_from_label(lang) if lang else None
    if key is not None and (key == "python" or key in _COMMENT_FAMILY):
        spans = comment_spans(key, text, parsers)
        if not spans and parsers is not None:
            spans = comment_spans(key, text, None)
        out: list[str] = []
        for a, b in spans:
            chunk = text[a:b]
            if key == "python" and not chunk.lstrip().startswith("#"):
                continue
            out.extend(chunk.split("\n"))
        return out
    return [line for line in text.split("\n") if line.lstrip().lower().startswith(_BODY_COMMENT_START)]


def leading_comment_block(text: str, max_lines: int = 60) -> str:
    """The first contiguous comment region (at most ``max_lines`` lines), after blanks and a shebang."""
    out: list[str] = []
    started = False
    in_block = False
    for i, line in enumerate(text.split("\n", max_lines + 16)[: max_lines + 16]):
        s = line.strip()
        if not started:
            m = _PHP_OPEN.match(s)
            if m:  # "<?php /** License: ..." keeps the rest of the line
                line = s = s[m.end():].strip()
            if not s or (i == 0 and s.startswith("#!")) or _PREAMBLE.fullmatch(s):
                continue
            started = True
        if in_block:
            out.append(line)
            if "*/" in s or "-->" in s or s.endswith('"""') or s.endswith("'''"):
                in_block = False
        elif s.lower().startswith(_COMMENT_START):
            out.append(line)
            if (s.startswith("/*") and "*/" not in s) or (s.startswith("<!--") and "-->" not in s) or \
                    (s[:3] in ('"""', "'''") and s.count(s[:3]) == 1):
                in_block = True
        elif not s:
            if out:
                break
        else:
            break
        if len(out) >= max_lines:
            break
    return "\n".join(out)


_WORD = re.compile(r"[a-z0-9]+")


def _shingles(text: str, n: int = 8) -> set[int]:
    words = _WORD.findall(text.casefold())
    if len(words) < n:
        return set()
    return {hash(tuple(words[i:i + n])) for i in range(len(words) - n + 1)}


def load_pinned_texts(directory: Path | None = None) -> dict[str, set[int]]:
    """Shingle sets of the shipped licence texts; refuses a file whose sha256 differs from SOURCE.json."""
    base = directory or LICENCE_DATA
    meta = json.loads((base / "SOURCE.json").read_text(encoding="utf-8"))
    out: dict[str, set[int]] = {}
    for name, info in meta["files"].items():
        raw = (base / "texts" / name).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(raw).hexdigest() != info["sha256"]:
            raise ValueError(f"licence text {name} does not match its pinned sha256")
        out[info["spdx"]] = _shingles(raw.decode("utf-8"))
    return out


@dataclass
class FileLicence:
    spdx_ids: list[str] = field(default_factory=list)
    copyleft_hits: list[str] = field(default_factory=list)
    no_training_hits: list[str] = field(default_factory=list)
    notice_required: bool = False
    permissive_ids: list[str] = field(default_factory=list)
    drop_reason: Optional[str] = None
    unknown_spdx: list[str] = field(default_factory=list)
    quarantine_reason: Optional[str] = None


class FileLicenceScanner:
    """Scans raw text for licence evidence. Thread-safe after construction (read-only state)."""

    CONTAINMENT = 0.5

    def __init__(self, policy: LicencePolicy, texts: Optional[dict[str, set[int]]] = None):
        self.policy = policy
        self.texts = texts if texts is not None else load_pinned_texts()

    def _line_is_compat(self, text: str, start: int, end: int) -> bool:
        """True when the match is itself the object of a compatibility remark (see ``_COMPAT_BEFORE``)."""
        before = text[max(0, start - 48):start]
        after = text[end:end + 16]
        return _COMPAT_BEFORE.search(before) is not None or _COMPAT_AFTER.match(after) is not None

    def _kv_values(self, text: str) -> Iterable[str]:
        for m in _LICENSE_KV.finditer(text):
            yield _KV_TAIL.sub("", m.group(1)).strip(" \t*#/")
        for m in _LICENSE_DECL.finditer(text):
            # a plural bare name (``LICENSES = ['MIT', 'GPL']``) is a licence picker in code, not a declaration; the
            # plural counts only as a quoted key (``"licenses": [...]``) or an attribute (``spec.licenses = [...]``)
            if m.group("pl") and not m.group("q") and (m.start() == 0 or text[m.start() - 1] != "."):
                continue
            for q in _QUOTED.finditer(m.group("vals")):
                yield q.group(1).strip()
        for m in _LICENSE_XML.finditer(text):
            yield m.group(1).strip()

    def _kv_reason(self, text: str) -> Optional[tuple[str, str]]:
        """``@license X`` / ``License: X`` comment keys and machine-readable declarations (JSON/TOML/YAML keys,
        ``license = ...`` assignments, XML elements): each value is classified through the policy (compatibility
        remarks skipped)."""
        for value in self._kv_values(text):
            if not value or _COMPAT.search(value):
                continue
            reason, _ids = self.policy.evaluate_file_expression(value)
            if reason in ("copyleft_spdx", "copyleft_disjunction", "restricted_spdx", "no_training_terms"):
                return ("copyleft_header" if reason == "copyleft_spdx" else reason), value[:80]
        return None

    def scan(self, text: str, lang: Optional[str] = None, parsers: Any = None) -> FileLicence:
        """``lang`` selects the comment syntax of the body bare-token scan (see ``_body_comment_lines``); ``parsers``
        is an optional ``ParserRegistry`` whose grammars locate comments exactly.

        Body-scan recall trade-off: a bare token in a comment after the leading block drops the file only when it is
        in capitals and carries a version (``GPL-3.0``, ``GPLv2``, ``GPL version 3``) or a licence context word on
        its line (``licensed``, ``released``, ``under``). A capital token with no version or context in a body
        comment (``# see GPL``) no longer drops; the leading-comment-block scan still catches such tokens in a
        leading header, and SPDX lines, header phrases, licence keys and embedded licence text are scanned everywhere.
        """
        res = FileLicence()
        # 1. SPDX identifier lines. A drop reason wins; an id the policy cannot classify quarantines the file.
        for m in _SPDX_LINE.finditer(text):
            expr = _SPDX_TAIL.sub("", m.group(1).strip()).strip(" *#/")
            reason, ids = self.policy.evaluate_file_expression(expr)
            res.spdx_ids.extend(ids)
            if reason == "unknown_spdx":
                res.unknown_spdx.append(expr[:80])
            elif reason is not None:
                res.copyleft_hits.append(f"spdx:{expr[:80]}")
                res.drop_reason = res.drop_reason or reason
            else:
                for i in ids:
                    if self.policy.classify_id(i) in ("permissive", "attribution"):
                        res.permissive_ids.append(i)
        if res.drop_reason:
            return res
        # 2. header phrases over the whole file. An SPDX line is only removed from the text before the header and
        # token scans when every id on every SPDX line was classified: an unclassified line stays visible to them.
        if res.spdx_ids and not res.unknown_spdx:
            text = _SPDX_LINE.sub("", text)
        for name, rx in _HEADER_PATTERNS:
            for m in rx.finditer(text):
                if not self._line_is_compat(text, m.start(), m.end()):
                    res.copyleft_hits.append(f"header:{name}")
                    break
        if res.copyleft_hits:
            res.drop_reason = "copyleft_header"
            return res
        for name, rx in _RESTRICTED_PATTERNS:
            if rx.search(text):
                res.copyleft_hits.append(f"restricted:{name}")
                res.drop_reason = "restricted_licence"
                return res
        kv = self._kv_reason(text)
        if kv is not None:
            res.copyleft_hits.append(f"key:{kv[1]}")
            res.drop_reason = kv[0]
            return res
        # bare tokens: anywhere in the leading comment block (after any tag/package/encoding preamble), and on any
        # comment line of the rest of the file (a footer such as "# Licensed under GPLv3"). Code lines and string
        # literals (licence pickers, constants) are not searched, and compatibility remarks are skipped.
        lead = leading_comment_block(text)
        if lead:
            for rx in (_BARE_TOKEN, _BARE_TOKEN_CS):
                for m in rx.finditer(lead):
                    if not self._line_is_compat(lead, m.start(), m.end()):
                        res.copyleft_hits.append(f"leading:{m.group(0)}")
                        res.drop_reason = "copyleft_header"
                        return res
        for line in _body_comment_lines(text, lang, parsers):
            context = _BODY_CONTEXT.search(line) is not None
            for rx in (_BARE_TOKEN_BODY, _BARE_TOKEN_CS):
                for m in rx.finditer(line):
                    if not (context or any(ch.isdigit() for ch in m.group(0)) or _BODY_VERSION_AFTER.match(line, m.end())):
                        continue
                    if not self._line_is_compat(line, m.start(), m.end()):
                        res.copyleft_hits.append(f"body:{m.group(0)}")
                        res.drop_reason = "copyleft_header"
                        return res
        # 3. embedded licence text by 8-word shingle containment
        if self.texts and len(text) >= 200:
            fs = _shingles(text)
            if fs:
                for spdx, ls in self.texts.items():
                    if ls and len(ls & fs) / len(ls) >= self.CONTAINMENT:
                        res.copyleft_hits.append(f"text:{spdx}")
                        res.drop_reason = "copyleft_text"
                        return res
        # 4. explicit no-training terms
        for rx in _NO_TRAIN:
            m = rx.search(text)
            if m:
                res.no_training_hits.append(m.group(0)[:80])
        if res.no_training_hits:
            res.drop_reason = "no_training_terms"
            return res
        # 5. permissive notices
        for name, rx in _PERMISSIVE_HEADERS:
            if rx.search(text):
                res.permissive_ids.append(name)
        res.permissive_ids = sorted(set(res.permissive_ids))
        res.notice_required = bool(res.permissive_ids)
        if res.unknown_spdx:
            res.quarantine_reason = "licence_unknown_spdx"
        return res


class NoTrainingScanner:
    """Dataset-level: scans licence/terms text for explicit no-training terms."""

    @staticmethod
    def hits(text: str) -> list[str]:
        out: list[str] = []
        for rx in _NO_TRAIN:
            m = rx.search(text)
            if m:
                out.append(m.group(0)[:80])
        return out


# --------------------------------------------------------------------------- gates

class RowLicenceGate(Gate):
    """Gate 4: dataset metadata (``license_type`` / ``detected_licenses``).

    Every detected id is read as an SPDX expression (``LicencePolicy.evaluate_file_expression``): a compound id such as
    ``BSD-3-Clause AND GPL-3.0`` drops, ``MIT WITH <unknown exception>`` quarantines, ``MIT OR Apache-2.0`` is
    permissive. A row with no ids and no recognised ``license_type`` label carries no licence evidence and is
    quarantined, never kept."""
    id = "row_licence"

    _LABELS = ("permissive", "no_license", "attribution", "per_file")

    def check(self, row: Row, ctx: RunContext) -> GateResult:
        policy: LicencePolicy = ctx.licence_policy
        meta = row.licence_meta if isinstance(row.licence_meta, dict) else {}
        raw_ids: Any = meta.get("detected_licenses") or []
        if isinstance(raw_ids, str):
            raw_ids = [raw_ids]
        if not isinstance(raw_ids, (list, tuple)):
            return self.quarantine("licence_unknown", ids=[str(raw_ids)[:80]])
        ids = [str(i) for i in raw_ids]
        unknown: list[str] = []
        for i in ids:
            reason, _toks = policy.evaluate_file_expression(i)
            if reason in ("copyleft_spdx", "copyleft_disjunction"):
                return self.drop("copyleft_id", id=i)
            if reason in ("restricted_spdx", "no_training_terms"):
                return self.drop("restricted_id", id=i)
            if reason is not None:
                unknown.append(i)
        label = meta.get("license_type")
        if isinstance(label, str):
            lab = label.strip().lower()
            if lab in ("copyleft", "weak_copyleft", "strong_copyleft"):
                return self.drop("copyleft_id", id=lab)
            if lab not in self._LABELS and lab != "":
                return self.quarantine("licence_unknown", label=lab)
        else:
            lab = ""
        if unknown:
            return self.quarantine("licence_unknown", ids=unknown)
        if not ids and lab not in self._LABELS:
            return self.quarantine("licence_missing")
        if any(policy.classify_expression(i)[0] in ("permissive", "attribution") for i in ids):
            row.licence_meta["notice_required"] = True  # MIT/BSD/Apache/CC-BY terms require the notice to travel
        return self.keep(label=label, ids=ids)


class FileLicenceGate(Gate):
    """Gate 10: ``FileLicenceScanner`` on the raw text. Writes ``row.licence_meta['file_scan']``."""
    id = "file_licence"

    def __init__(self, scanner: FileLicenceScanner, *, extra_drop_markers: tuple[tuple[str, str], ...] = ()):
        self.scanner = scanner
        self.extra = tuple((re.compile(rx, re.IGNORECASE), reason) for rx, reason in extra_drop_markers)

    def check(self, row: Row, ctx: RunContext) -> GateResult:
        if row.text is None:
            return self.skip("no_text")
        for rx, reason in self.extra:
            if rx.search(row.text):
                return self.drop(reason)
        scan = self.scanner.scan(row.text, row.lang, ctx.parsers)
        row.licence_meta["file_scan"] = {
            "spdx_ids": scan.spdx_ids, "copyleft_hits": scan.copyleft_hits,
            "no_training_hits": scan.no_training_hits, "permissive_ids": scan.permissive_ids,
            "unknown_spdx": scan.unknown_spdx}
        # the row-level licence gate may already have required a notice (permissive id in the dataset metadata)
        row.licence_meta["notice_required"] = bool(scan.notice_required) or bool(row.licence_meta.get("notice_required"))
        if scan.drop_reason:
            return self.drop(scan.drop_reason, hits=(scan.copyleft_hits or scan.no_training_hits)[:3])
        if scan.quarantine_reason:
            return self.quarantine(scan.quarantine_reason, spdx=scan.unknown_spdx[:3])
        return self.keep(notice_required=row.licence_meta["notice_required"])
