"""Licence policy, SPDX expression parser, row-level and file-level licence gates.

No model, no ScanCode: classification is table and regex driven. Every regex uses bounded quantifiers or
linear-time constructs, so a scan is linear in the input (tested on a 1 MB adversarial input).
"""
from __future__ import annotations

import functools
import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, NamedTuple, Optional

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
_IDX = {c: i for i, c in enumerate(_ORDER)}  # class -> rank, built once
_NOTICE_CLASSES = frozenset({"permissive", "attribution"})  # ids of these classes never name a copyleft family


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
# Any character of a normalised expression that is not a token character, whitespace or a parenthesis: the expression
# is malformed (it is never read as if the character were not there).
_EXPR_BAD_CHAR = re.compile(r"[^A-Za-z0-9.+_:\-()\s]")


@functools.lru_cache(maxsize=2)
def _cf_table(rep: str) -> dict[int, Optional[str]]:
    """``str.translate`` table mapping every Unicode format character (category Cf, from this interpreter's
    ``unicodedata``) to ``rep`` (``""`` deletes). Built once per process and per ``rep`` (one pass over all code
    points, a fraction of a second); never mutated afterwards, so safe to share across threads."""
    return {cp: (rep or None) for cp in range(0x110000) if unicodedata.category(chr(cp)) == "Cf"}


# Format characters an SPDX expression may carry and lose silently: zero-width space/non-joiner/joiner, word joiner,
# bidi marks (LRM, RLM, ALM), embeddings/overrides and isolates, BOM, soft hyphen. Any other Cf makes it malformed.
_CF_TOLERATED = frozenset({0x00AD, 0x061C, 0x200B, 0x200C, 0x200D, 0x200E, 0x200F, *range(0x202A, 0x202F), 0x2060,
                           *range(0x2066, 0x206A), 0xFEFF})


@functools.lru_cache(maxsize=1)
def _refused_cf() -> frozenset[int]:
    """Every Cf code point outside ``_CF_TOLERATED``. Built once per process; immutable."""
    return frozenset(_cf_table("")) - _CF_TOLERATED


def _replace_cf(text: str, rep: str) -> str:
    """``text`` with every Unicode format character (Cf: zero-width space/joiners, BOM, soft hyphen ...) replaced by
    ``rep``. An ASCII text holds no Cf character and is returned as is; otherwise one C-level ``str.translate`` pass."""
    return text if text.isascii() else text.translate(_cf_table(rep))


def _nfkc_views(text: str) -> tuple[str, ...]:
    """The forms a licence pattern is matched on: the text itself and, when it holds any non-ASCII character, its NFKC
    form with format characters removed (``G<ZWSP>NU`` -> ``GNU``) and with them read as a space (``GNU<ZWSP>General``
    -> ``GNU General``). Fullwidth and mathematical letters fold to ASCII under NFKC. Pure; allocates up to three
    copies of a non-ASCII text, none for an ASCII one."""
    if text.isascii():
        return (text,)
    nfkc = unicodedata.normalize("NFKC", text)
    out = [text]
    for v in (_replace_cf(nfkc, ""), _replace_cf(nfkc, " ")):
        if v not in out:
            out.append(v)
    return tuple(out)


def normalise_expression(expr: str) -> str:
    """NFKC with format characters removed, as ``licence_v5._prenormalise`` does (fullwidth ``MIT NC`` -> ASCII
    ``MIT NC``)."""
    if expr.isascii():
        return expr
    return _replace_cf(unicodedata.normalize("NFKC", expr), "")


def parse_spdx_expression(expr: str) -> _Node:
    """AND/OR/WITH and parentheses. Raises ValueError on malformed input (callers treat that as unknown). The
    exception of ``<id> WITH <exception>`` is kept on the id node (``_Node.exception``) and classified by
    ``LicencePolicy``: it is never dropped. The expression is NFKC-normalised and stripped of format characters
    first (``normalise_expression``); any character left that is not a token character, whitespace or a parenthesis
    (a CJK, Cyrillic or accented letter, ``/``, ``,``, a control character) makes it malformed. Only the format
    characters of ``_CF_TOLERATED`` (zero-width spaces/joiners, bidi marks/embeddings/isolates, BOM, soft hyphen) are
    removed; any other one (a tag character U+E0000-E007F, an invisible operator) makes it malformed instead of being
    silently deleted."""
    if not expr.isascii() and not _refused_cf().isdisjoint(map(ord, expr)):
        raise ValueError("format character outside the tolerated set")
    expr = normalise_expression(expr)
    if _EXPR_BAD_CHAR.search(expr):
        raise ValueError("character outside the SPDX expression syntax")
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
_OPERATORS = ("AND", "OR", "WITH")
_OR_ADMITTED = frozenset({"permissive", "attribution"})  # classes an OR may elect (see ``LicencePolicy._rank``)
# The reference prefix of a LicenseRef (``LicenseRef-``, ``DocumentRef-x:LicenseRef-``, ScanCode's
# ``LicenseRef-scancode-``), lower-cased; ``copyleft_family`` judges the part after it.
_REF_HEAD = re.compile(r"(?:documentref-[^:\s]{0,128}:)?licenseref-(?:scancode-)?")
_ID_SEPARATORS = re.compile(r"[-_.]+")
_ROW_ID_MAX = 512  # RowLicenceGate: a longer detected_licenses entry is quarantined unread
_EXPR_MAX = 4096  # LicencePolicy.evaluate_expression: a longer expression is unknown_spdx unread
_DROP_REASONS = frozenset({"copyleft_spdx", "copyleft_disjunction", "restricted_spdx", "no_training_terms"})


class ExpressionEvaluation(NamedTuple):
    """Result of ``LicencePolicy.evaluate_expression``: an immutable tuple; its ``ids`` list is a fresh list owned by
    the caller."""
    reason: Optional[str]  # drop/quarantine reason, None when the expression is admitted
    ids: list[str]  # licence ids (or, for a malformed expression, the tokens read)
    well_formed: bool  # the expression parsed as SPDX syntax
    notice: bool  # admitted and some licence in it is permissive or attribution (its notice must travel)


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
        loose = self.classify_loose(raw)
        if loose != "unknown":
            return loose
        # a LicenseRef naming a copyleft licence (LicenseRef-GPL-3.0, LicenseRef-scancode-agpl-3.0-plus) or an id
        # spelling out a copyleft licence name (LicenseRef-GNU-General-Public-License) is copyleft, never just unknown
        return "copyleft" if self.copyleft_family(raw) else "unknown"

    def copyleft_family(self, raw: str) -> bool:
        """True when an id names a copyleft licence family, whatever restriction marker it also carries: an exactly
        listed or prefix-matched copyleft id, a loose spelling (``GPLv3``) or a licence header phrase with ``-``, ``_``
        and ``.`` read as spaces. A ``LicenseRef-`` / ``DocumentRef-x:LicenseRef-`` reference (and a ScanCode
        ``LicenseRef-scancode-`` one) is judged on the part after that prefix. Pure."""
        full = raw.strip().lower()
        m = _REF_HEAD.match(full)
        stem = full[m.end():] if m else full
        key = _norm_id(stem) if stem else ""
        if self.exact.get(key) == "copyleft" or self.exact.get(stem) == "copyleft":
            return True
        if any(cls == "copyleft" and (key.startswith(pre) or stem.startswith(pre)) for pre, cls in self.prefix):
            return True
        if self.classify_loose(stem) == "copyleft":
            return True
        spaced = _ID_SEPARATORS.sub(" ", stem)
        return any(rx.search(spaced) for _name, rx in _HEADER_PATTERNS)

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
        return _ORDER[max(_IDX[base], _IDX[exc])]

    def _leaf_classes(self, node: _Node) -> list[str]:
        if node.op == "id":
            return [self.leaf_class(node)]
        out: list[str] = []
        for k in node.kids:
            out.extend(self._leaf_classes(k))
        return out

    def _rank(self, node: _Node, skip_copyleft: bool = True) -> str:
        """Class of an expression. AND takes the worst component. OR elects its least restrictive alternative ONLY
        when every alternative classifies into an admitted class (``permissive`` or ``attribution``; a WITH exception
        other than a benign one already makes the leaf worse than that) or, with ``skip_copyleft``, is exactly
        ``copyleft`` (such an alternative is skipped, never elected; ``_reason`` then reports ``copyleft_disjunction``
        and the file or row is dropped under either ``copyleft_disjunction`` setting). Any other
        alternative (``no_license``, ``unknown`` such as ``Proprietary``, ``JSON``, ``BUSL-1.1`` or any LicenseRef of
        unknown class, or a restricted one such as CC-BY-NC or ``GPL-3.0-NC``) elects nothing: the OR takes its worst
        class, at least ``unknown``. At least as strict as ``licence_v5`` for OR (which also refuses ``MIT OR JSON``,
        ``BUSL-1.1``, ``Elastic-2.0``, ``NONE``, ``OFL-1.1``)."""
        if node.op == "id":
            return self.leaf_class(node)
        ranks = [self._rank(k, skip_copyleft) for k in node.kids]
        idx = [_IDX[r] for r in ranks]
        if node.op == "and":
            if len(ranks) > 1 and "no_license" in ranks:  # "MIT AND NONE": NONE grants nothing, so it is unresolved
                return _ORDER[max(idx + [_IDX["unknown"]])]
            return _ORDER[max(idx)]
        admitted = [i for i, r in zip(idx, ranks) if r in _OR_ADMITTED]
        if admitted and all(r in _OR_ADMITTED or (skip_copyleft and r == "copyleft") for r in ranks):
            return _ORDER[min(admitted)]
        return _ORDER[max(idx + [_IDX["unknown"]])]

    def classify_expression(self, expr: str) -> tuple[str, list[str]]:
        """-> (class, ids). For a malformed expression the class is 'unknown'. An OR never elects past a copyleft
        or restricted alternative, whatever ``copyleft_disjunction`` says: ``MIT OR GPL-3.0`` is copyleft, as the file
        and row gates drop it."""
        expr = expr.strip()
        if expr.lower() in PER_FILE_TOKENS:
            return "per_file", [expr.lower()]
        try:
            node = parse_spdx_expression(expr)
        except ValueError:
            return "unknown", []
        return self._rank(node, skip_copyleft=False), _ids_of(node)

    def evaluate_file_expression(self, expr: str) -> tuple[Optional[str], list[str]]:
        """-> (reason or None, ids) for an SPDX-License-Identifier expression found in a file.

        Reasons: ``copyleft_spdx``, ``copyleft_disjunction``, ``restricted_spdx``, ``no_training_terms`` (all drops) and
        ``unknown_spdx`` (the file declares a licence this policy cannot classify: the caller quarantines it, it never
        passes). A malformed expression is read token by token, so ``GPL v2 or later`` still drops, and is never
        admitted (at best ``unknown_spdx``). See ``evaluate_expression``.
        """
        ev = self.evaluate_expression(expr)
        return ev.reason, ev.ids

    def evaluate_expression(self, expr: str) -> ExpressionEvaluation:
        """``evaluate_file_expression`` with the detail a caller needs to admit a row: whether the expression parsed
        and whether an admitted expression carries a permissive or attribution licence (its notice must travel; for
        ``AND`` that is any component, for an elected ``OR`` any alternative, so the notice is never lost). Licence
        header phrases (``GNU General Public License``, ``Mozilla Public License`` ...) anywhere in the expression
        text, read through NFKC with format characters removed or as spaces, drop it as copyleft. The expression is
        parsed with format characters removed (``M<ZWSP>IT`` is ``MIT``); when reading them as spaces instead gives a
        drop (``MIT<ZWSP>OR<ZWSP>GPL-3.0``), that drop wins. An expression longer than ``_EXPR_MAX`` characters is
        ``unknown_spdx`` unread (an SPDX expression of at most 64 tokens never needs that much; the file scanner passes
        at most 300). Pure; linear in the length of the expression."""
        if len(expr) > _EXPR_MAX:
            return ExpressionEvaluation("unknown_spdx", [], False, False)
        ev = self._evaluate_parsed(expr)
        if ev.reason not in _DROP_REASONS and not expr.isascii():
            spaced = _replace_cf(unicodedata.normalize("NFKC", expr), " ")
            if spaced != normalise_expression(expr):
                alt = self._evaluate_parsed(spaced)
                if alt.reason in _DROP_REASONS:
                    return alt
        return ev

    def _evaluate_parsed(self, expr: str) -> ExpressionEvaluation:
        expr = _OR_LATER.sub("+", expr)
        header = _header_hit(expr)
        try:
            node = parse_spdx_expression(expr)
        except ValueError:
            reason, toks = self._evaluate_malformed(expr, header)
            return ExpressionEvaluation(reason, toks, False, False)
        ids = _ids_of(node)
        classes = self._leaf_classes(node)
        if header is not None and "copyleft" not in classes:
            return ExpressionEvaluation("copyleft_spdx", ids, True, False)
        reason = self._reason(node, classes)
        notice = reason is None and any(c in ("permissive", "attribution") for c in classes)
        return ExpressionEvaluation(reason, ids, True, notice)

    def _reason(self, node: _Node, classes: list[str]) -> Optional[str]:
        """Drop/quarantine reason of a parsed expression whose leaf classes are ``classes``, or None (admitted). An id
        of a copyleft family counts as copyleft here even when a restriction marker made its class restricted
        (``GPL-3.0-NC``); its restricted class still decides first, so it drops as ``restricted_spdx``."""
        if "restricted_no_training" in classes:
            return "no_training_terms"
        best = self._rank(node)
        # copyleft_family is run only for an id whose class is not already permissive or attribution
        copyleft = "copyleft" in classes or any(
            c not in _NOTICE_CLASSES and self.copyleft_family(i) for i, c in zip(_ids_of(node), classes))
        if not copyleft:
            if any(c in BLOCKED_CLASSES for c in classes) and best in BLOCKED_CLASSES:
                return "restricted_spdx"
            if best == "unknown":
                return "unknown_spdx"
            return None
        if best == "copyleft":
            return "copyleft_spdx"
        if best in ("restricted_other", "restricted_no_training"):
            return "restricted_spdx"
        # a copyleft id appears, but another alternative is allowed (disjunction): it is never elected past, under
        # either ``copyleft_disjunction`` value: ``allow_if_permissive_option`` no longer changes admission and stays
        # only for config compatibility
        return "copyleft_disjunction"

    def _evaluate_malformed(self, expr: str, header: Optional[str]) -> tuple[str, list[str]]:
        """Reason for an expression that does not parse: read token by token (after NFKC and format-character removal)
        for drop evidence only. It is never admitted: without a drop reason it is ``unknown_spdx`` (quarantine), so
        noise words (``MIT and the GNU General Public License``), characters outside the syntax (a CJK or accented
        letter) and missing operators can never turn into an allow."""
        norm = normalise_expression(expr)
        words = [t for t in _TOKEN.findall(norm) if t not in ("(", ")") and t.upper() not in _OPERATORS]
        classes = [self.classify_id(t) for t in words]
        if header is not None or self.classify_loose(norm) == "copyleft":
            classes.append("copyleft")
        toks = [t for t in words if t.lower() not in _EXPR_NOISE and not _VERSION_TOKEN.fullmatch(t.lower())]
        if "restricted_no_training" in classes:
            return "no_training_terms", toks
        if "copyleft" in classes:
            return "copyleft_spdx", toks
        if "restricted_other" in classes:
            return "restricted_spdx", toks
        return "unknown_spdx", toks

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


def _header_hit(text: str) -> Optional[str]:
    """Name of the first ``_HEADER_PATTERNS`` entry found in any ``_nfkc_views`` form of a licence expression, else
    None. No compatibility exemption: an expression that names a copyleft licence is copyleft evidence."""
    views = _nfkc_views(text)
    for name, rx in _HEADER_PATTERNS:
        if any(rx.search(v) for v in views):
            return name
    return None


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
# ``@license X`` docblock tags and ``License: X`` comment keys (PHP/WordPress/Drupal style headers). The value is read up
# to ``_KV_VALUE_MAX`` characters; a line the cap cut is ``uncertain`` (the file quarantines, see ``_kv_collect``).
_KV_VALUE_MAX = 100
_LICENSE_KV = re.compile(
    r"^[ \t]{0,20}(?:/\*{1,3}|\*|//{1,2}|#{1,3}|--|;{1,2}|<!--|\"\"\"|''')?[ \t]{0,4}"
    r"(?:@licen[cs]e[ \t]{0,3}:?|licen[cs]e[ \t]{0,3}:)[ \t]{1,4}"
    rf"([^\r\n]{{1,{_KV_VALUE_MAX}}})", re.IGNORECASE | re.MULTILINE)
# Machine-readable declarations: JSON/TOML/YAML keys (``"license": "GPL-3.0"``, ``"licenses": ["MIT", "GPL-2.0"]``),
# assignments (``__license__ = 'GPL'``, ``setup(license='GPL-3.0')``, gemspec ``s.license = ...``, Cargo ``license = ...``).
# The key must stand alone (``sublicense``/``license_file`` do not match). ``_LICENSE_DECL`` matches the key and the
# opening of the value; ``_read_decl_values`` then reads every quoted value of the list or object array by hand, so no
# count or length cap silently drops the tail (a cut is ``uncertain``).
_LICENSE_DECL = re.compile(
    r"""(?<![A-Za-z0-9])(?:__)?licen[cs]e(?P<pl>s)?(?:__)?(?P<q>["'])?[ \t]{0,8}(?::|=>|:=|=)[ \t\r\n]{0,12}"""
    r"""(?P<open>\[[ \t\r\n]{0,12})?""", re.IGNORECASE)
_DECL_OBJ_KEY = re.compile(r"""["']?(?:type|name|spdx|id|text|license)["']?[ \t]{0,8}(?::|=>|=)[ \t]{0,8}["']([^"'\r\n]*)["']""",
                           re.IGNORECASE)
_DECL_VALUE_MAX = 1000   # characters of one quoted declaration value read
_DECL_LIST_MAX = 64      # values (or objects) of one declaration list read
_DECL_OBJ_MAX = 1000     # characters of one ``{...}`` list element read
_XML_READ_MAX = 2000     # characters after ``<license>`` read
_JSON_MAX = 1 << 20      # json documents above this size are not parsed (a licence key in one is uncertain)
_YAML_BLOCK_LINES = 200
_YAML_KEY = re.compile(r"""^([ \t]*)(?:-[ \t]+)*["']?licen[cs]es?["']?[ \t]*:(?:[ \t]+(.*))?$""", re.IGNORECASE)
_LICENSE_KEY_ANY = re.compile(r"""licen[cs]es?["']?[ \t]{0,8}[:=]""", re.IGNORECASE)
_LICENSE_JSON_KEY = re.compile(r"""^licen[cs]es?$""", re.IGNORECASE)
_JSON_VALUE_KEYS = frozenset(("type", "name", "spdx", "id", "text", "license"))
_XML_OPEN = re.compile(r"<licen[cs]es?>", re.IGNORECASE)
_XML_VALUE = re.compile(r"\s*(?:<name>\s*)?(?:<!\[CDATA\[)?([^<\]]*)", re.IGNORECASE)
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
_SPDX_LINE_MAX = 300  # characters of an SPDX line read (the pattern below); see ``FileLicenceScanner.scan``
_SPDX_LINE = re.compile(rf"SPDX-License-Identifier[ \t]{{0,4}}:[ \t]{{0,4}}([^\r\n]{{1,{_SPDX_LINE_MAX}}})", re.IGNORECASE)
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

    @staticmethod
    def _read_decl_values(text: str, pos: int, opened: bool, bad: list[str]) -> list[str]:
        """Quoted values after a declaration key (``_LICENSE_DECL`` ended at ``pos``): a single value, or with
        ``opened`` every element of a ``[...]`` list (quoted strings, or ``{type: ..}`` objects whose type/name/spdx/id/
        text values are read). A value or object longer than its cap, a list longer than ``_DECL_LIST_MAX``, and a list
        that does not close after its last element append to ``bad`` (the value was never fully read)."""
        out: list[str] = []
        n = len(text)
        i = pos
        count = 0
        while True:
            while i < n and text[i] in " \t\r\n":
                i += 1
            if i >= n:
                break
            ch = text[i]
            if count >= _DECL_LIST_MAX:
                bad.append("list_too_long")
                break
            if ch in "\"'":
                j = i + 1
                lim = min(n, i + 1 + _DECL_VALUE_MAX)
                while j < lim and text[j] not in "\"'\r\n":
                    j += 1
                if j >= lim:
                    if j < n and text[j] not in "\"'\r\n":
                        bad.append("value_too_long")
                    break
                if text[j] in "\r\n":
                    break
                k = j + 1
                while k < n and text[k] in " \t":
                    k += 1
                if k < n and text[k] == ":":  # a quoted key, not a value
                    break
                out.append(text[i + 1:j].strip())
                count += 1
                i = j + 1
            elif ch == "{" and (opened or count == 0):
                end = text.find("}", i, i + _DECL_OBJ_MAX)
                if end < 0:
                    bad.append("object_too_long")
                    break
                found = [m.group(1).strip() for m in _DECL_OBJ_KEY.finditer(text, i, end)]
                if not found:
                    break
                out.extend(found)
                count += 1
                i = end + 1
            else:
                break
            if not opened:
                break
            while i < n and text[i] in " \t\r\n":
                i += 1
            if i < n and text[i] == ",":
                i += 1
                continue
            if i < n and text[i] != "]":
                bad.append("list_not_closed")
            break
        return out

    @staticmethod
    def _yaml_values(text: str, bad: list[str]) -> list[str]:
        """Values under ``license:`` / ``licenses:`` keys of a YAML document: a scalar, a flow list ``[a, b]`` (it may
        span lines), or a block list (``- item``, ``- type: X``, ``- {type: X}``) / nested mapping. Line based, no YAML
        library. Anything it cannot read (a block scalar ``|``/``>``, an unclosed flow list, a block longer than
        ``_YAML_BLOCK_LINES`` lines) appends to ``bad``."""
        out: list[str] = []
        lines = text.split("\n")

        def clean(v: str) -> str:
            v = re.sub(r"[ \t]+#.*$", "", v.strip()).strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
                v = v[1:-1]
            return v.strip()

        def flow(body: str, idx: int) -> None:
            buf = body
            j = idx
            while "]" not in buf and j + 1 < len(lines) and j - idx < _YAML_BLOCK_LINES:
                j += 1
                buf += " " + lines[j]
            if "]" not in buf:
                bad.append("yaml_flow_unclosed")
                return
            if "{" in buf:
                out.extend(clean(m.group(1)) for m in re.finditer(
                    r"(?:type|name|spdx|id|text|license)[ \t]*:[ \t]*([^,}\]]+)", buf, re.I))
                return
            items = buf[:buf.index("]")].split(",")
            if len(items) > _DECL_LIST_MAX:
                bad.append("yaml_list_too_long")
            out.extend(clean(x) for x in items[:_DECL_LIST_MAX] if clean(x))

        for idx, line in enumerate(lines):
            m = _YAML_KEY.match(line.rstrip("\r"))
            if not m:
                continue
            indent = len(m.group(1).expandtabs(8))
            rest = clean(m.group(2) or "") if (m.group(2) or "").strip()[:1] not in ("[", "{") else (m.group(2) or "").strip()
            if rest.startswith("["):
                flow(rest[1:], idx)
            elif rest.startswith("{"):
                out.extend(clean(x.group(1)) for x in re.finditer(
                    r"(?:type|name|spdx|id|text|license)[ \t]*:[ \t]*([^,}]+)", rest, re.I))
            elif rest in ("|", ">", "|-", ">-", "|+", ">+"):
                bad.append("yaml_block_scalar")
            elif rest:
                out.append(rest)
            else:
                taken = 0
                for j in range(idx + 1, len(lines)):
                    ln = lines[j].rstrip("\r")
                    if not ln.strip() or ln.lstrip().startswith("#"):
                        continue
                    ind = len(ln) - len(ln.lstrip())
                    body = ln.strip()
                    if ind < indent or (ind == indent and not body.startswith("-")):
                        break
                    taken += 1
                    if taken > _YAML_BLOCK_LINES:
                        bad.append("yaml_block_too_long")
                        break
                    if body.startswith("-"):
                        body = body[1:].strip()
                    km = re.match(r"(?:type|name|spdx|id|text|license)[ \t]*:[ \t]*(.*)$", body, re.I)
                    if km:
                        body = km.group(1)
                    elif re.match(r"[A-Za-z_][\w\-]*[ \t]*:([ \t]|$)", body):
                        continue  # another key of the same mapping (url, file ...)
                    if body.startswith("{"):
                        out.extend(clean(x.group(1)) for x in re.finditer(
                            r"(?:type|name|spdx|id|text|license)[ \t]*:[ \t]*([^,}]+)", body, re.I))
                    elif body.startswith("["):
                        flow(body[1:], j)
                    elif clean(body):
                        out.append(clean(body))
        return out

    @staticmethod
    def _json_values(text: str, bad: list[str]) -> Optional[list[str]]:
        """Every string under a ``license`` / ``licenses`` key of a JSON document, walking every list element and
        object (``type``/``name``/``spdx``/``id``/``text``/``license`` values), duplicate keys included. ``None`` when
        the document is too large or does not parse (the caller falls back to the regex path)."""
        if len(text) > _JSON_MAX:
            return None

        class _Pairs(list):
            pass

        try:
            doc = json.loads(text, object_pairs_hook=_Pairs)
        except (ValueError, RecursionError):
            return None
        out: list[str] = []

        def under(node: Any, depth: int) -> None:
            if depth > 200:
                bad.append("json_too_deep")
            elif isinstance(node, str):
                out.append(node.strip())
            elif isinstance(node, _Pairs):
                for k, v in node:
                    if k.lower() in _JSON_VALUE_KEYS or _LICENSE_JSON_KEY.match(k):
                        under(v, depth + 1)
            elif isinstance(node, list):
                for v in node:
                    under(v, depth + 1)

        def walk(node: Any, depth: int) -> None:
            if depth > 200:
                bad.append("json_too_deep")
            elif isinstance(node, _Pairs):
                for k, v in node:
                    if _LICENSE_JSON_KEY.match(k):
                        under(v, depth + 1)
                    walk(v, depth + 1)
            elif isinstance(node, list):
                for v in node:
                    walk(v, depth + 1)

        walk(doc, 0)
        return out

    def _kv_collect(self, text: str, lang: Optional[str]) -> tuple[list[str], list[str]]:
        """Every licence value declared by a comment key, declaration, manifest field or XML element, and the list of
        reasons a declaration was found but not fully read (value cut by a cap, list not closed, a JSON/YAML document
        that cannot be read). A non-empty second list quarantines the file unless a drop is found in what was read."""
        values: list[str] = []
        bad: list[str] = []
        label = (lang or "").strip().lower()
        for m in _LICENSE_KV.finditer(text):
            raw = m.group(1)
            if label in ("yaml", "yml") and raw.lstrip()[:1] in ("[", "{", "|", ">"):
                continue  # a YAML list / mapping / block scalar value: ``_yaml_values`` reads it
            if len(raw) == _KV_VALUE_MAX and m.end() < len(text) and text[m.end()] not in "\r\n":
                bad.append("kv_value_cut")  # the cap cut the line: the rest was never read
            values.append(_KV_TAIL.sub("", raw).strip(" \t*#/"))
        json_vals = self._json_values(text, bad) if label in ("json", "jsonc") else None
        json_ok = json_vals is not None
        if json_ok:
            values.extend(json_vals)
        elif label in ("json", "jsonc") and _LICENSE_KEY_ANY.search(text):
            bad.append("json_unreadable")
        decl_bad: list[str] = []
        for m in _LICENSE_DECL.finditer(text):
            # a plural bare name (``LICENSES = ['MIT', 'GPL']``) is a licence picker in code, not a declaration; the
            # plural counts only as a quoted key (``"licenses": [...]``) or an attribute (``spec.licenses = [...]``)
            if m.group("pl") and not m.group("q") and (m.start() == 0 or text[m.start() - 1] != "."):
                continue
            values.extend(self._read_decl_values(text, m.end(), bool(m.group("open")), decl_bad))
        if not json_ok:
            bad.extend(decl_bad)  # a parsed JSON document was read in full: the hand reader is only extra drop evidence
        if label in ("yaml", "yml"):
            values.extend(self._yaml_values(text, bad))
        for m in _XML_OPEN.finditer(text):
            rest = text[m.end():m.end() + _XML_READ_MAX]
            vm = _XML_VALUE.match(rest)
            if vm is None:
                continue
            if vm.end() >= len(rest) and len(rest) == _XML_READ_MAX:
                bad.append("xml_value_cut")
            values.append(vm.group(1).strip())
        return values, bad

    def _kv_reason(self, text: str, lang: Optional[str] = None) -> tuple[Optional[tuple[str, str]], list[str]]:
        """``@license X`` / ``License: X`` comment keys and machine-readable declarations (JSON/YAML/TOML keys,
        ``license = ...`` assignments, XML elements): each value is classified through the policy (compatibility
        remarks skipped). Returns ``(drop, uncertain)``: ``drop`` is ``(reason, value)`` for the first copyleft or
        restricted value, ``uncertain`` the reasons a declaration was not fully read (see ``_kv_collect``). A value the
        policy cannot classify quarantines (``unknown_value``); a file with no licence key at all is allowed."""
        values, bad = self._kv_collect(text, lang)
        for value in values:
            if not value or _COMPAT.search(value):
                continue
            reason, _ids = self.policy.evaluate_file_expression(value)
            if reason in ("copyleft_spdx", "copyleft_disjunction", "restricted_spdx", "no_training_terms"):
                return (("copyleft_header" if reason == "copyleft_spdx" else reason), value[:80]), bad
            if reason == "unknown_spdx" and not bad:
                bad = ["unknown_value"]  # a declared licence the policy cannot classify is never admitted
        return None, bad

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
            if (reason is None and len(m.group(1)) == _SPDX_LINE_MAX
                    and m.end() < len(text) and text[m.end()] not in ("\r", "\n")):
                # the cap cut the line: the text past it was never read, so an admitted reading cannot stand (a drop
                # reason found in the part that was read still wins)
                reason = "unknown_spdx"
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
        # Phrases are matched on the text and, for a non-ASCII text, on its NFKC forms with format characters removed
        # or read as spaces, so fullwidth letters or a zero-width space inside "GNU General Public License" still hit.
        views = _nfkc_views(text)
        for name, rx in _HEADER_PATTERNS:
            if any(not self._line_is_compat(v, m.start(), m.end()) for v in views for m in rx.finditer(v)):
                res.copyleft_hits.append(f"header:{name}")
        if res.copyleft_hits:
            res.drop_reason = "copyleft_header"
            return res
        for name, rx in _RESTRICTED_PATTERNS:
            if any(rx.search(v) for v in views):
                res.copyleft_hits.append(f"restricted:{name}")
                res.drop_reason = "restricted_licence"
                return res
        kv, kv_bad = self._kv_reason(text, lang)
        if kv_bad:
            # a licence key was found but its value was cut by a cap or cannot be read: never admitted (a drop found in
            # the part that was read, above, or by a later scan, still wins)
            res.unknown_spdx.append("key:" + ",".join(sorted(set(kv_bad)))[:80])
        if kv is not None:
            res.copyleft_hits.append(f"key:{kv[1]}")
            res.drop_reason = kv[0]
            return res
        # bare tokens: anywhere in the leading comment block (after any tag/package/encoding preamble), and on any
        # comment line of the rest of the file (a footer such as "# Licensed under GPLv3"). Code lines and string
        # literals (licence pickers, constants) are not searched, and compatibility remarks are skipped.
        # Both token scans also read the NFKC views of the comment text (a fullwidth "GPL v3", "GPL<ZWSP>v3"); the
        # comment lines themselves are found on the original text, so the grammar/lexer runs once.
        lead = leading_comment_block(text)
        if lead:
            for view in _nfkc_views(lead):
                for rx in (_BARE_TOKEN, _BARE_TOKEN_CS):
                    for m in rx.finditer(view):
                        if not self._line_is_compat(view, m.start(), m.end()):
                            res.copyleft_hits.append(f"leading:{m.group(0)}")
                            res.drop_reason = "copyleft_header"
                            return res
        for raw_line in _body_comment_lines(text, lang, parsers):
            for line in _nfkc_views(raw_line):
                context = _BODY_CONTEXT.search(line) is not None
                for rx in (_BARE_TOKEN_BODY, _BARE_TOKEN_CS):
                    for m in rx.finditer(line):
                        if not (context or any(ch.isdigit() for ch in m.group(0))
                                or _BODY_VERSION_AFTER.match(line, m.end())):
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
        # 4. explicit no-training terms (on the NFKC views too: a fullwidth "No AI training")
        for rx in _NO_TRAIN:
            for view in views:
                m = rx.search(view)
                if m:
                    res.no_training_hits.append(m.group(0)[:80])
                    break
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
        views = _nfkc_views(text)
        for rx in _NO_TRAIN:
            for view in views:
                m = rx.search(view)
                if m:
                    out.append(m.group(0)[:80])
                    break
        return out


# --------------------------------------------------------------------------- gates

class RowLicenceGate(Gate):
    """Gate 4: dataset metadata (``license_type`` / ``detected_licenses``).

    Every detected id is read as an SPDX expression (``LicencePolicy.evaluate_expression``): a compound id such as
    ``BSD-3-Clause AND GPL-3.0`` drops, ``MIT WITH <unknown exception>`` quarantines, ``MIT OR Apache-2.0`` is
    permissive. Only a well-formed SPDX expression is ever admitted: one that does not parse (``MIT License``,
    ``MIT/Apache-2.0``, ``MIT, CC-BY-4.0``, a fullwidth ``MIT NC`` after NFKC) drops on drop evidence and is otherwise
    quarantined, and so is an id longer than ``_ROW_ID_MAX`` (512) characters. A row with no ids and no recognised
    ``license_type`` label carries no licence evidence and is quarantined, never kept. A kept row whose admitted
    expressions (or ``license_type`` label) include a permissive or attribution licence gets ``notice_required``,
    taken from the same evaluation that admitted it."""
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
        ids = [i if isinstance(i, str) else str(i) for i in raw_ids]
        unknown: list[str] = []
        notice = False
        for raw_i, i in zip(raw_ids, ids):
            if not isinstance(raw_i, str) or not i.strip():  # None / a number is no licence id ("None" is not SPDX NONE)
                unknown.append(i[:80])
                continue
            if len(i) > _ROW_ID_MAX:  # never parsed: an over-long id is not a licence id
                unknown.append(i[:80])
                continue
            ev = policy.evaluate_expression(i)
            if ev.reason in ("copyleft_spdx", "copyleft_disjunction"):
                return self.drop("copyleft_id", id=i)
            if ev.reason in ("restricted_spdx", "no_training_terms"):
                return self.drop("restricted_id", id=i)
            if ev.reason is not None or not ev.well_formed:
                unknown.append(i)
            else:
                notice = notice or ev.notice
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
        if notice or lab in ("permissive", "attribution"):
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
