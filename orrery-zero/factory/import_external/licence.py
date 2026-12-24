"""Licence policy, SPDX expression parser, row-level and file-level licence gates.

No model, no ScanCode: classification is table and regex driven. Every regex uses bounded quantifiers or
linear-time constructs, so a scan is linear in the input (tested on a 1 MB adversarial input).
"""
from __future__ import annotations

import bisect
import functools
import hashlib
import html
import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, NamedTuple, Optional

from .framework import Gate, GateResult, Row, RunContext, Verdict
from .extra_langs import NEW_LANGS as _NEW_LANGS_T
from .langscope import _FAMILY as _COMMENT_FAMILY
from .langscope import _scan_comments, canonical_from_label, comment_spans

HERE = Path(__file__).resolve().parent
LICENCE_DATA = HERE / "licence_data"

PER_FILE_TOKENS = frozenset({"stack-v2-per-file", "stack-v3-per-file", "odc-by+per-file", "refinecode-per-file",
                            "docs-per-repo"})  # docs-per-repo: official docs repos, one SPDX id per repo in the source config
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
                     r"|\bcc[\s\-]{1,3}by[\s\-]{1,3}sa\b|creative\s{1,8}commons\s{1,8}by[\s\-]{1,3}sa\b"),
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
                        r"|creative\s{1,8}commons\s{1,8}(?:attribution[\s\-]{1,4})?(?:non[\s\-]?commercial|no[\s\-]?deriv)"
                        r"|creative\s{1,8}commons\s{1,8}by[\s\-]{1,3}n[cd]\b"),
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
_EMPH = r"(?:\*{1,3}|__?)"   # markdown emphasis around a key (``**License:**``, ``__License__:``)
_LICENSE_KV = re.compile(
    r"^[ \t]{0,20}(?P<mark>/\*[*!]{0,2}|\*|//[/!]?|#{1,3}|--|;{1,2}|<!--|\"\"\"|''')?[ \t]{0,4}(?:[-+][ \t]{1,3})?" + _EMPH + "?"
    r"(?:@licen[cs]e[ \t]{0,3}:?[ \t]{1,4}|(?:package)?licen[cs]e(?:[-_ ]?(?:expression|identifier|declared|concluded|info[-_ ]?(?:in[-_ ]?file|from[-_ ]?files?)))?"
    + _EMPH + "?(?::(?!:)" + _EMPH + r"?[ \t]{0,4}|[ \t]{1,3}:(?!:)" + _EMPH + r"?[ \t]{1,4}))"
    rf"(?P<val>[^\r\n]{{1,{_KV_VALUE_MAX}}})", re.IGNORECASE | re.MULTILINE)
# ``@license X`` anywhere in a line (``/*! foo v1 | @license MIT */``); the value ends at a comment closer.
_AT_LICENSE = re.compile(rf"(?<![\w@.])@licen[cs]e(?:[ \t]{{0,3}}:)?[ \t]{{1,4}}(?P<val>[^\r\n]{{1,{_KV_VALUE_MAX}}})", re.IGNORECASE)
_COMMENT_END = re.compile(r"\*/|--!?>")
# Mid-line ``License: X`` inside a code comment banner (``/*! foo v1.0, License: Proprietary */``,
# ``/*! foo v1.0 | License: GPL-3.0 */``); only accepted when preceded by an active comment opener on the same line.
_BANNER_LICENSE = re.compile(
    r"(?:[,|;.()]|(?<![A-Za-z0-9_])[-\u2013\u2014])[ \t]{0,4}(?<![A-Za-z0-9_])licen[cs]e[ \t]{0,3}:(?!:)[ \t]{0,4}"
    rf"(?P<val>[^\r\n]{{1,{_KV_VALUE_MAX}}})", re.IGNORECASE)
# ``License: X`` in prose (markdown, html, text): after a sentence end or a table pipe (``Some text. License: MIT``,
# ``| License | MIT |``); the value ends at the sentence end or the next pipe.
_LICENSE_KV_PROSE = tuple(re.compile(rx, re.IGNORECASE) for rx in (
    r"(?:[.!?;>)]|\|)[ \t]{1,4}" + _EMPH + r"?licen[cs]e" + _EMPH + r"?:" + _EMPH + rf"?[ \t]{{1,4}}(?P<val>[^\r\n]{{1,{_KV_VALUE_MAX}}})",
    r"\|[ \t]{0,4}" + _EMPH + r"?licen[cs]e" + _EMPH + rf"?[ \t]{{0,4}}\|[ \t]{{1,4}}(?P<val>[^|\r\n]{{1,{_KV_VALUE_MAX}}})"))
_PROSE_CUT = re.compile(r"[ \t]\|")
# A bare ``license: str`` / ``License: Optional[String]`` line in code (a field or type annotation, no comment marker)
# declares nothing; it is read for drop evidence only.
_KV_ANNOTATION = re.compile(
    r"[&*?]?(?:optional|option|union|list|vec|array|str|string|bytes|any|object|none|null|nil|int|bool|boolean|unknown|"
    r"text|varchar|char)\b(?:[\[<(].*)?(?:[ \t]*(?:=.*|;|,))?[ \t]*$", re.IGNORECASE)
_NEW_LANGS = frozenset(_NEW_LANGS_T)  # assembly, hlsl, glsl, cuda, wgsl, xml, toml: keys, not dataset labels
_CODE_LANGS = frozenset((
    "python", "py", "typescript", "ts", "tsx", "javascript", "js", "jsx", "rust", "rs", "go", "c", "cpp", "c++", "java",
    "kotlin", "csharp", "c#", "php", "ruby", "rb", "lua", "swift", "scala", "dart", "haskell", "sql", "shell", "bash",
    "powershell", "css", "html"))
# Machine-readable declarations: JSON/TOML/YAML keys (``"license": "GPL-3.0"``, ``"licenses": ["MIT", "GPL-2.0"]``),
# assignments (``__license__ = 'GPL'``, ``setup(license='GPL-3.0')``, gemspec ``s.license = ...``, Cargo ``license = ...``,
# Makefile ``LIBFOO_LICENSE = GPL-2.0+``, ini ``license = GPL-3.0``). The key must stand alone (``sublicense`` /
# ``license_file`` do not match). ``_DECL_KEY`` matches the key and its operator; ``_DeclReader`` then reads the value by
# hand (strings in every common quoting, lists, tuples, objects, ``%w[]``, Lua long strings, bare values). A value that
# is found but cannot be fully read (a cut by a cap, an unclosed list, an unknown object shape, text after the value) is
# ``uncertain`` and quarantines.
_DECL_KEY = re.compile(
    r"""(?:(?<![A-Za-z0-9])|(?<![Ss]ub)(?<=[a-z])(?=(?-i:Licen[cs]e)))(?:__)?licen[cs]e(?P<pl>s)?"""
    r"""(?P<sfx>[-_]?(?:expression|identifier|name|type|spdx|id|text)(?![A-Za-z0-9]))?"""
    r"""(?P<lf>-file(?![A-Za-z0-9]))?"""
    r"""(?P<dot>(?P<q1>["'])?[ \t]*\.[ \t]*["']?(?:text|file|expression|spdx|id|name|type)(?![A-Za-z0-9]))?"""
    r"""(?:__)?(?P<q>["'])?(?P<gap>[ \t\r\n]*)"""
    r"""(?P<op>::=|:=|\?=|\+=|=>|=(?![=~])|:(?!:))?""", re.IGNORECASE)
_TOML_KEY_PREFIX = re.compile(r"""^[ \t]*(?:["']?[A-Za-z0-9_\-]{1,40}["']?[ \t]*\.[ \t]*){0,6}$""")
_TYPE_ANN_ASSIGN = re.compile(
    r"(?:readonly[ \t]+)?(?:&[ \t]*(?:'[a-z_]+[ \t]+)?)?[&*?]?(?:(?:typing|builtins)\.)?(?:optional|option|union|list|"
    r"vec|array|str|string|bytes|any|object|final|classvar|literal|readonly|text|varchar|char)\b"
    r"(?:[ \t]*[\[<(][^=\r\n]{0,120}[\]>\)])?(?:[ \t]*\|[ \t]*[A-Za-z_][\w.\[\]]{0,40}){0,4}[ \t]*=(?!=)",
    re.IGNORECASE,
)
_DECL_VALUE_MAX = 1000   # characters of one quoted declaration value read
_DECL_LIST_MAX = 64      # values (or objects) of one declaration list read
_DECL_OBJ_MAX = 1000     # characters of one ``{...}`` element read
_DECL_DEPTH_MAX = 8      # nesting of lists/objects read
_GAP_MAX = 4096          # whitespace characters read between a key, its operator and its value
_XML_READ_MAX = 2000     # characters after ``<license>`` read
_JSON_MAX = 1 << 20      # json documents above this size are not parsed (a licence key in one is uncertain)
_YAML_BLOCK_LINES = 200
# Keys a licence object may carry its identifier in, keys that carry a url, keys that declare nothing (Cargo inheritance);
# compared lower-case with ``-`` and ``_`` removed (``_ckey``)
_ID_KEYS = frozenset((
    "type", "name", "spdx", "id", "text", "license", "licence", "key", "spdxid", "expression", "identifier", "value",
    "shortname", "spdxlicenseidentifier", "spdxexpression", "licensetype", "licensename", "licenseid", "licensekey",
    "licenseexpression", "licenseidentifier", "licencetype", "licencename", "licenceid", "spdxlicense"))
_URL_KEYS = frozenset(("url", "urls", "uri", "href", "link", "licenseurl", "licenceurl", "licenseuri", "licenselink"))
_COMMENT_KEYS = frozenset(("comment", "comments"))
_INHERIT_KEYS = frozenset(("workspace",))
_FILE_KEYS = frozenset(("file", "licensefile", "licencefile"))
_YAML_ID = (r"(?:type|name|spdx|id|text|license|licence|key|spdx[-_]?id|expression|identifier|value|short[-_]?name"
            r"|licen[cs]e[-_]?(?:type|name|id|key|expression|identifier))")
_YAML_KEY = re.compile(r"""^([ \t]*)((?:[-?][ \t]+)*)["']?licen[cs]es?["']?[ \t]*:(?:[ \t]+(.*))?$""", re.IGNORECASE)
_YAML_QKEY = re.compile(r"""^([ \t]*)(?:-[ \t]+)*\?[ \t]+["']?licen[cs]es?["']?[ \t]*$""", re.IGNORECASE)
_YAML_COLON = re.compile(r"^[ \t]*:(?:[ \t]+(.*))?$")
_YAML_CHILD_ID = re.compile(_YAML_ID + r"""["']?[ \t]*:[ \t]*(.*)$""", re.IGNORECASE)
_YAML_CHILD_URL = re.compile(r"""(?:licen[cs]e[-_]?)?(?:url|uri|href|link)["']?[ \t]*:[ \t]*(.*)$""", re.IGNORECASE)
_YAML_CHILD_FILE = re.compile(r"""(?:licen[cs]e[-_]?)?file["']?[ \t]*:[ \t]*(.*)$""", re.IGNORECASE)
_YAML_OTHER_KEY = re.compile(r"""["']?[A-Za-z_][\w\-.]*["']?[ \t]*:(?:[ \t]|$)""")
_YAML_MAP = re.compile(r"\{[^{}]*\}")
_YAML_MAP_ID = re.compile(r"(?:^|[{,])[ \t]*[\"']?" + _YAML_ID + r"""[\"']?[ \t]*:[ \t]*([^,}]+)""", re.IGNORECASE)
_YAML_MAP_URL = re.compile(r"""(?:^|[{,])[ \t]*["']?(?:licen[cs]e[-_]?)?(?:url|uri|href|link)["']?[ \t]*:[ \t]*([^,}]+)""", re.IGNORECASE)
_YAML_MAP_FILE = re.compile(r"""(?:^|[{,])[ \t]*["']?(?:licen[cs]e[-_]?)?file["']?[ \t]*:[ \t]*([^,}]+)""", re.IGNORECASE)
_LICENSE_KEY_ANY = re.compile(r"""licen[cs]es?["']?[ \t\r\n]{0,64}(?::|=)""", re.IGNORECASE)
_LICENSE_JSON_KEY = re.compile(r"""^licen[cs]es?$""", re.IGNORECASE)
_XML_OPEN = re.compile(
    r"""<(?:[A-Za-z_][\w.\-]{0,40}:)?licen[cs]e(?P<pl>s)?(?=[\s/>])"""
    r"""(?P<attrs>(?:[ \t\r\n]+[\w:.\-]{1,40}[ \t]*=[ \t]*(?:"[^"]{0,300}"|'[^']{0,300}'))*[ \t\r\n]*/?)>""", re.IGNORECASE)
_XML_CLOSE = re.compile(r"</(?:[A-Za-z_][\w.\-]{0,40}:)?licen[cs]e(?P<pl>s)?[ \t\r\n]*>", re.IGNORECASE)
_XML_ATTR_ALL = re.compile(r"""(?:^|\s)(?P<k>[\w:.\-]{1,40})[ \t]*=[ \t]*(?:"(?P<a>[^"]*)"|'(?P<b>[^']*)')""")
_XML_ATTR_ID_KEYS = frozenset((
    "spdx", "spdx-id", "spdx_id", "spdxid", "id", "name", "value", "key", "expression", "identifier", "type"))
_XML_ATTR_URL_KEYS = frozenset(("url", "uri", "href", "link", "rdf:resource", "xlink:href"))
_XML_TYPE_KINDS = frozenset(("expression", "file", "text", "url", "uri", "string"))  # ``type=`` values that are no licence id
_XML_LANG_TAG = re.compile(r"^[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8}){0,2}$")
_XML_VER_NUM = re.compile(r"^\d+(?:\.\d+){0,3}$")
_XML_NS_URI = re.compile(r"^(?:https?://[A-Za-z0-9.\-]{1,80}(?:/[A-Za-z0-9._~:/?#\[\]@!$&'()*+,;=%\-]{0,240})?|urn:[A-Za-z0-9._~:@!$&'()*+,;=%\-]{1,200})$",
                         re.IGNORECASE)
_XML_PLURAL_TEXT = re.compile(r"[ \t\r\n]*([^<\s][^<]{0,%d})" % _XML_READ_MAX)
_XML_COMMENT = re.compile(r"<!--(.*?)-->", re.DOTALL)
_XML_COMMENT_RESTRICT = re.compile(
    r"\b(?:proprietary|confidential|internal|personal|commercial|non[\s\-]?commercial|evaluation|academic|educational"
    r"|research|private|restrict\w*|unauthori[sz]ed|prohibit\w*|forbid\w*|(?:re)?distribut\w*|modif\w*|deriv\w*"
    r"|sublicen[cs]\w*|royalt\w*|subscri\w*|patent\w*|trademark\w*|revoc\w*|terminat\w*|all\s+rights\s+reserved"
    r"|do\s+not|not\s+for|no\s+ai|train\w*|commons\s+clause|unlicensed|paid|only)\b", re.IGNORECASE)
_XML_CHILD = re.compile(r"<(?:[\w.\-]{1,40}:)?([\w.\-]{1,40})(?=[\s/>])[^>]{0,500}?(?:/>|>(.*?)</(?:[\w.\-]{1,40}:)?\1[ \t\r\n]*>)",
                        re.DOTALL)
_XML_TAGS = re.compile(r"<[^>]{0,500}>")
# ``<meta name="license" content="X">`` (html) and the MSBuild / nuspec properties ``<PackageLicenseExpression>X</...>``
_META_TAG = re.compile(r"<meta\b([^<>]{1,600})>", re.IGNORECASE)
_LINK_TAG = re.compile(r"<(link|a)\b([^<>]{1,600})>", re.IGNORECASE)
_META_ATTR = re.compile(r"""([\w:.\-]{1,40})[ \t\r\n]*=[ \t\r\n]*(?:"([^"]*)"|'([^']*)'|([^\s"'>]+))""")
_META_NAMES = frozenset(("license", "licence", "dc.license", "dcterms.license", "dc.licence", "dcterms.licence"))
_HTML_INLINE_TAG = r"(?:b|strong|em|i|span|p|li|div|small|label|h[1-6])"
_HTML_INLINE_KV = re.compile(
    rf"<{_HTML_INLINE_TAG}\b[^<>]{{0,120}}>[ \t]*licen[cs]e"
    rf"(?:[ \t]*:[ \t]*</{_HTML_INLINE_TAG}[ \t]*>[ \t]*(?:\r?\n[ \t]*)?|[ \t]*</{_HTML_INLINE_TAG}[ \t]*>[ \t]*:[ \t]*(?:\r?\n[ \t]*)?)"
    rf"(?P<val>[^\r\n]{{1,{_KV_VALUE_MAX}}})",
    re.IGNORECASE,
)
_HTML_BLOCK_KV = re.compile(
    rf"<{_HTML_INLINE_TAG}\b[^<>]{{0,120}}>[ \t]*(?:\r?\n[ \t]*)?licen[cs]e[ \t]*:[ \t]*(?:\r?\n[ \t]*)?(?P<val>[^\r\n]{{1,{_KV_VALUE_MAX}}})",
    re.IGNORECASE,
)
_HTML_BLOCK_CUT = re.compile(
    r"</(?:p|li|div|td|th|dd|dt|tr|h[1-6]|section|article|footer|header|aside)\b|<br\b",
    re.IGNORECASE,
)
_HTML_A_CLOSE = re.compile(r"</a[ \t]*>", re.IGNORECASE)
_HTML_CELL_OPEN = re.compile(
    r"<(?P<tag>td|th|dt)\b[^<>]{0,120}>[ \t\r\n]*(?:<(?:b|strong|em|i|span|p|label)\b[^<>]{0,80}>[ \t\r\n]*)?"
    r"licen[cs]e[ \t]*:?[ \t]*(?:</(?:b|strong|em|i|span|p|label)[ \t]*>[ \t]*:?[ \t]*)?[ \t\r\n]*</(?P=tag)[ \t]*>"
    r"[ \t\r\n]*<(?P<vtag>td|dd)\b[^<>]{0,120}>",
    re.IGNORECASE,
)
_HTML_CELL_CLOSE = {
    "td": re.compile(r"</td[ \t]*>", re.IGNORECASE),
    "dd": re.compile(r"</dd[ \t]*>", re.IGNORECASE),
}
_MSBUILD_OPEN = re.compile(
    r"<(?:[A-Za-z_][\w.\-]{0,40}:)?(?P<tag>PackageLicenseExpression|PackageLicenseFile|PackageLicenseUrl|licenseUrl)(?P<attrs>(?:\s[^<>]{0,200})?/?)>",
    re.IGNORECASE,
)
_MSBUILD_CLOSE = {
    t: re.compile(rf"</(?:[A-Za-z_][\w.\-]{{0,40}}:)?{t}[ \t]*>", re.IGNORECASE)
    for t in ("packagelicenseexpression", "packagelicensefile", "packagelicenseurl", "licenseurl")
}
_XML_ID_TAGS = frozenset(("name", "id", "spdx", "spdxid", "spdx-id", "identifier", "expression", "value", "key", "type", "text"))
_XML_URL_TAGS = frozenset(("url", "uri", "link", "href"))
_XML_COMMENT_TAGS = frozenset(("comment", "comments"))
_KV_TAIL = re.compile(r"(?:\*/|-->|\"\"\"|''')[\s\S]{0,8}$")
_U_ESCAPE = re.compile(r"\\u([0-9a-fA-F]{4})")
_TOML_LIC_TABLE = re.compile(
    r"""^[ \t]*\[{1,2}[ \t]*(?:["']?[\w\-]{1,40}["']?[ \t]*\.[ \t]*){0,6}["']?licen[cs]es?["']?[ \t]*\]{1,2}[ \t]*(?:#[^\r\n]*)?$""",
    re.IGNORECASE | re.MULTILINE,
)
_TABLE_LINE = re.compile(r"""[ \t]*["']?([\w\-.]{1,60})["']?[ \t]*(?:=|:)[ \t]*""")
_INI_SECTION = re.compile(r"^\[[A-Za-z0-9_.:\- ]{1,64}\][ \t]*$", re.MULTILINE)
# Declaration files: a bare (unquoted) ``license = X`` at the start of a line is the value; elsewhere a bare word after a
# key is an expression (a variable, a type) and is read for drop evidence only.
_DECLARATIVE = frozenset(("makefile", "make", "ini", "cfg", "conf", "properties", "toml", "cmake", "gradle", "spec", "env"))
_GRADLE_LANGS = frozenset(("gradle", "groovy", "kotlin", "kt", "kts"))
_NOOP_LANGS = frozenset(("cmake", "gradle", "groovy", "kotlin", "kt", "kts", "ruby", "rb"))  # ``set(LICENSE "GPL")``, ``license "MIT"``: no operator
_BARE_LINE_PREFIX = re.compile(r"[ \t]*(?:export[ \t]+|override[ \t]+|set[ \t]*\([ \t]*)?[\w.\-$()@]*")
_SIGNATURE = re.compile(r"\b(?:def|function|func|fn|fun|lambda|sub|proc|method)\b[^\n]*$")
# Sites read as drop evidence only: a key inside a comment line or a string literal, an unquoted key in prose
_COMMENT_LEAD = ("#", "//", "/*", "*", "--", ";", "<!--", "'''", '"""', "%", "rem ", "::")
_PROSE_LANGS = frozenset(("markdown", "md", "mdx", "html", "htm", "text", "txt", "rst", "tex", "latex", "asciidoc", "adoc"))
_NULLISH = frozenset(("none", "null", "nil", "undefined", "false", "true", "~", "nan", "nothing"))
_STR_PREFIX = re.compile(r"[rRbBuUfF]{1,2}(?=[\"'])")
_STR_DQ = re.compile(r'(?:[^"\\\r\n]|\\[^\r\n]){0,%d}"' % _DECL_VALUE_MAX)
_STR_SQ = re.compile(r"(?:[^'\\\r\n]|\\[^\r\n]){0,%d}'" % _DECL_VALUE_MAX)
_STR_BT = re.compile(r"(?:[^`\\]|\\.){0,%d}`" % _DECL_VALUE_MAX, re.DOTALL)
_LUA_OPEN = re.compile(r"\[(=*)\[")
_PCT_OPEN = re.compile(r"%([wWiIqQ]?)([\[({<|!/])")
_BARE_TOKEN_RE = re.compile(r"""[^\s,;\]\)\}\[\{\(\"'`#<>]{1,200}""")
_OBJ_KEY = re.compile(r""":?[\w\-.$@]{1,100}""")
_OBJ_OP = re.compile(r"=>|:=|=|:")
_TAIL_OK = re.compile(r"[ \t]*(?:\r?$|[,;)\]}:>" + "\\\\" + r"]|/>|#|//|/\*|--|<|\.freeze\b|[A-Za-z_][\w:\-]*[ \t]*=(?!=))", re.MULTILINE)
_SKIP_SILENT = frozenset("-|>&*#,;)]}<")
_RB_COMBINATOR = re.compile(r"(?:any_of|all_of)[ \t]*:[ \t]*")  # Homebrew ``license any_of: [...]``
_HREF = re.compile(r"""href[ \t]*=[ \t]*["']([^"']{1,300})""", re.IGNORECASE)
_TYPED_OPEN = re.compile(r"[A-Za-z_][\w.*]{0,60}[ \t]*\{")  # the type of a typed list literal
_KT_COLL = re.compile(
    r"(?:(?:mutable|immutable)?(?:list|set|array)Of(?:NotNull)?|Arrays\.asList|List\.of|Set\.of)[ \t]*\(",
    re.IGNORECASE,
)
_URI_WRAP = re.compile(r"(?:uri|url)[ \t]*\(", re.IGNORECASE)
_SKIP_STOP = re.compile(r"""["'`\[\](){},;\n]""")
_PATHLIKE = re.compile(r"[/$\\]|\.(?:txt|md|rst|html?)$|^(?:LICEN[CS]E|COPYING|COPYRIGHT)S?$", re.IGNORECASE)
# Markdown README prose: ``## License`` sections and ``licensed/released/distributed under X`` sentences.
_MD_LIC_HEADING = re.compile(
    r"^[ \t]{0,3}#{1,6}[ \t]+licen[cs](?:e|ing)(?:[ \t]+(?:information|terms|(?:and|&)[ \t]+copyright))?[ \t]*#*[ \t]*$",
    re.IGNORECASE,
)
_MD_SETEXT_LIC = re.compile(r"^[ \t]{0,3}licen[cs](?:e|ing)[ \t]*$", re.IGNORECASE)
_MD_SETEXT_UNDER = re.compile(r"^[ \t]{0,3}(?:={3,}|-{3,})[ \t]*$")
_MD_ANY_HEADING = re.compile(r"^[ \t]{0,3}#{1,6}[ \t]+\S")
_MD_FENCE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})(.*)$")
_MD_BADGE = re.compile(r"\[!\[([^\]]{0,200})\]\(([^)\r\n]{0,300})\)\]\(([^)\r\n]{0,300})\)")
_MD_LINK = re.compile(r"!?\[([^\]]{0,200})\]\(([^)\r\n]{0,300})\)")
_MD_GRANT_SENT = re.compile(
    r"^(?:this[ \t]+(?:project|package|library|repository|repo|software|code|module|tool|program|crate|plugin|"
    r"extension|framework|application|app|work|file|template|theme|site|sdk|cli|api|service|driver|widget|"
    r"component|gem|bundle|book|documentation|docs)[ \t]+is[ \t]+|"
    r"the[ \t]+(?:code|software|project|library|source[ \t]+code|contents?)[ \t]+(?:is|are)[ \t]+|"
    r"all[ \t]+(?:code|files|source[ \t]+code)[ \t]+(?:is|are)[ \t]+)?"
    r"(?:dual[- ]?)?(?:licen[cs]ed|released|distributed|made[ \t]+available|available|provided)[ \t]+under[ \t]+"
    r"(?:the[ \t]+(?:terms[ \t]+of[ \t]+(?:the[ \t]+)?)?|either[ \t]+(?:of[ \t]+)?)?"
    r"(?P<val>(?:[^.\r\n]|\.(?!\s|$)){1,180})(?:\.(?P<tail>.*)|$)",
    re.IGNORECASE | re.DOTALL,
)
_MD_PROSE_GRANT = re.compile(
    r"(?P<subj>\bthis[ \t]+(?:project|package|library|repository|repo|software|code|module|tool|program|crate|plugin|"
    r"extension|framework|application|app|work)[ \t]+is[ \t]+)?"
    r"(?:dual[- ]?)?(?:licen[cs]ed|released|distributed)[ \t]+under[ \t]+"
    r"(?:the[ \t]+(?:terms[ \t]+of[ \t]+(?:the[ \t]+)?)?|either[ \t]+(?:of[ \t]+)?)?"
    r"(?P<val>(?:[^.\r\n!;?]|(?<=<)!(?=--)|\.(?!\s|$)){1,140})",
    re.IGNORECASE,
)
_MD_NEG_BEFORE = re.compile(r"\b(?:not|non|never)[ \t\-]{1,4}$", re.IGNORECASE)
_MD_TAIL_POINTER = re.compile(
    r"^(?:please[ \t]+)?see[ \t]+(?:the[ \t]+)?(?:file[ \t]+)?(?:licen[cs]e|copying)(?:\.(?:md|txt|rst))?(?:[ \t]+file)?"
    r"(?:[ \t]+in[ \t]+(?:the[ \t]+)?(?:project|repo(?:sitory)?|solution)(?:[ \t]+root)?)?"
    r"(?:[ \t]+for[ \t]+(?:full[ \t]+|more[ \t]+)?(?:licen[cs]e[ \t]+|licen[cs]ing[ \t]+)?(?:information|details))?\.?$",
    re.IGNORECASE,
)
_MD_INLINE_POINTER = re.compile(
    r"(?:[ \t]*[-\u2013\u2014,][ \t]*|[ \t]+)(?:please[ \t]+)?see[ \t]+(?:the[ \t]+)?(?:file[ \t]+)?(?:licen[cs]e|copying)"
    r"(?:\.(?:md|txt|rst))?(?:[ \t]+file)?(?:[ \t]+for[ \t]+(?:full[ \t]+|more[ \t]+)?(?:licen[cs]e[ \t]+|licen[cs]ing[ \t]+)?"
    r"(?:information|details))?\.?$",
    re.IGNORECASE,
)
_MD_GRANT_TRAIL = re.compile(r"[ \t]+at[ \t]+your[ \t]+option$", re.IGNORECASE)
_MD_REF_DEF = re.compile(
    r"^[ \t]{0,3}\[[^\]\r\n]{1,80}\]:[ \t]*<?(?P<url>(?:https?://|\.\.?/|/)[^\s<>]{1,300})>?"
    r"(?:[ \t]+[\"'(\u201c](?P<title>[^\"')\r\n]{0,120})[\"')\u201d])?[ \t]*$",
    re.IGNORECASE,
)
_MD_SECTION_MAX_LINES = 60
_MD_SECTION_MAX_CHARS = 4000


def _ckey(key: str) -> str:
    """Object key compared by ``_ID_KEYS`` / ``_URL_KEYS``: lower-case, ``-`` and ``_`` removed."""
    return key.lower().replace("-", "").replace("_", "")


_PAIRS = {"(": ")", "[": "]", "{": "}", "<": ">"}


# Residual risk of the declaration scanner (import-gate-1.5.3), kept as adversarial-only: a deliberate evader can still
# KEEP a file whose licence is declared by
#   - a key or value assembled at run time ("lic" + "ense", getattr, ``license = LICENSE_TEXT`` defined elsewhere,
#     ``license=lookup("x")``): a bare word after a key in code is read for drop evidence only;
#   - an escape other than \uXXXX in a key (\x6c, HTML entities, percent-encoding), or a homoglyph key (fullwidth letters:
#     the NFKC views cover the header phrases and SPDX lines, not the key regexes);
#   - a licence kept in another file (``{file = "LICENSE"}`` quarantines, a bare ``LICENSE`` file name does not);
#   - a def whose parameter list starts on an earlier line than the key (``def f(`` newline ``license='x')``): read as a
#     declaration, so an unknown default quarantines (never a false KEEP);
#   - keys with other suffixes (``licenseType``, ``license_key``; read: ``-expression``, ``-identifier``, ``_name``, ``_type``,
#     ``_spdx``, ``_id``, TOML ``license.text`` and ``license-file``), a ``License:`` in the middle of a prose sentence
#     (read after a sentence end or a table pipe only);
#   - prose that states a licence without a key, a header phrase or an SPDX line ("this project is MIT"): the header,
#     shingle and bare-token scans are the only cover there.
# A bare ``BSD`` is read as ``BSD-3-Clause`` and a bare ``Apache`` as ``Apache-2.0``: an assumption that a bare name is the
# plain licence (the policy also lists ``BSD-3-Clause-No-Military-License`` / ``-No-Nuclear-License`` as restricted_other and
# ``BSD-Protection`` as copyleft; those need their full id). ``SEE LICENSE IN <file>`` and ``@license React`` stay unknown.
class _DeclReader:
    """Reads the value after a licence key (``_DECL_KEY`` ended at ``pos``) by hand. State: one reader per scan, owned by
    the calling thread; ``hard`` collects values that must classify (an unknown one quarantines), ``soft`` values that
    are only drop evidence (a bare word after a key in code, a url next to a licence name, a parameter default);
    ``bad`` collects the reasons a value was found but not fully read. No recursion deeper than ``_DECL_DEPTH_MAX``;
    every scan advances; allocates only the strings it reads."""

    def __init__(self, text: str, lang: str, bad: list[str]):
        self.s = text
        self.n = len(text)
        self.lang = lang
        self.hard: list[str] = []
        self.soft: list[str] = []
        self.bad = bad
        self.out = self.hard          # target of the values of the current site
        self.bare_hard = False        # bare values of this site are declarations (Makefile/ini line)
        self.kind = ""                # what the last ``value`` call read ("str", "seq", "obj", "bare")

    def skip_ws(self, i: int, nl: bool = True, comments: bool = False) -> int:
        s, n = self.s, self.n
        start = i
        chars = " \t\r\n" if nl else " \t"
        while i < n:
            if s[i] in chars:
                i += 1
            elif comments and (s[i] == "#" or s.startswith("//", i)):
                e = s.find("\n", i)
                i = n if e < 0 else e
            else:
                break
            if i - start > _GAP_MAX:
                self.bad.append("gap_too_long")
                return n
        return i

    def string_at(self, i: int) -> Optional[tuple[Optional[str], int]]:
        """``(content, end)`` of the string literal starting at ``i`` (python prefixes, triple quotes, backticks), ``None``
        when there is none. ``content`` is ``None`` when the literal is unterminated (a quote closed by the other quote
        char, a newline, or longer than the cap): ``bad`` gets a reason and the rest of the line is read as drop
        evidence only."""
        s, n = self.s, self.n
        j = i
        pm = _STR_PREFIX.match(s, i)
        if pm:
            j = pm.end()
        if j >= n or s[j] not in "\"'`":
            return None
        q = s[j]
        if q != "`" and s.startswith(q * 3, j):
            e = s.find(q * 3, j + 3, j + 3 + _DECL_VALUE_MAX + 3)
            if e < 0:
                return self._blob(j + 3)
            return s[j + 3:e].strip(), e + 3
        rx = _STR_DQ if q == '"' else _STR_SQ if q == "'" else _STR_BT
        m = rx.match(s, j + 1)
        if m is None and q == "`":
            return self._blob(j + 1)
        if m is None:
            self.bad.append("string_unterminated")
            eol = s.find("\n", j + 1, j + 1 + _DECL_VALUE_MAX)
            end = j + 1 + _DECL_VALUE_MAX if eol < 0 else eol
            self.soft.append(s[j + 1:end])
            return None, min(n, end)
        return s[j + 1:m.end() - 1].strip(), m.end()

    def _blob(self, start: int) -> tuple[None, int]:
        """A triple-quoted, backtick or long-bracket literal with no closing delimiter within ``_DECL_VALUE_MAX``
        characters. Longer text over several lines is a licence text or documentation blob: its first
        ``_DECL_VALUE_MAX`` characters are drop evidence only (the header, shingle and phrase scans read the text itself).
        One line is a value that was cut by the cap: ``bad``."""
        stop = min(self.n, start + _DECL_VALUE_MAX)
        chunk = self.s[start:stop]
        self.soft.append(chunk)
        if "\n" not in chunk.strip():
            self.bad.append("value_too_long")
        return None, stop

    def _concat(self, content: str, j: int, nl: bool) -> tuple[str, int]:
        """Adjacent string literals (``"MIT" " AND GPL"``) and ``+`` concatenations join into one value."""
        while True:
            k = self.skip_ws(j, nl)
            if k < self.n and self.s[k] == "+":
                k2 = self.skip_ws(k + 1, True)
                nxt = self.string_at(k2)
                if nxt is None or nxt[0] is None:
                    self.bad.append("value_continues")
                    return content, j
                content, j = content + nxt[0], nxt[1]
                continue
            nxt = self.string_at(k) if k < self.n else None
            if nxt is None or nxt[0] is None:
                return content, j
            content, j = content + nxt[0], nxt[1]

    def _close_of(self, i: int, opener: str, closer: str) -> int:
        """Index of the delimiter that closes the literal opened before ``i`` (nesting of the same pair counted), or -1
        within the value cap."""
        s = self.s
        if opener == closer:
            return s.find(closer, i, i + _DECL_VALUE_MAX + 1)
        depth = 1
        lim = min(self.n, i + _DECL_VALUE_MAX + 1)
        while i < lim:
            c = s[i]
            if c == opener:
                depth += 1
            elif c == closer:
                depth -= 1
                if depth == 0:
                    return i
            i += 1
        return -1

    def value(self, i: int, depth: int, nl: bool, flow: bool) -> Optional[int]:
        """Reads one value at ``i`` (after whitespace); returns the position after it, or ``None`` when nothing readable
        starts there (nothing is appended and no reason is added; the caller decides)."""
        s, n = self.s, self.n
        if depth > _DECL_DEPTH_MAX:
            self.bad.append("decl_too_deep")
            return None
        i = self.skip_ws(i, nl)
        if i >= n:
            return None
        c = s[i]
        got = self.string_at(i)
        if got is not None:
            content, j = got
            if content is None:
                self.kind = "none"
                return j
            content, j = self._concat(content, j, nl and depth > 0)
            self.out.append(content)
            self.kind = "str"
            return j
        if c == "[" and (self.lang == "lua" or s.startswith("[=", i)):
            lm = _LUA_OPEN.match(s, i)
            if lm:
                close = "]" + lm.group(1) + "]"
                e = s.find(close, lm.end(), lm.end() + _DECL_VALUE_MAX + 1)
                if e < 0:
                    self.kind = "none"
                    return self._blob(lm.end())[1]
                self.out.append(s[lm.end():e].strip())
                self.kind = "str"
                return e + len(close)
        if c == "%":
            pm = _PCT_OPEN.match(s, i)
            if pm:
                opener = pm.group(2)
                e = self._close_of(pm.end(), opener, _PAIRS.get(opener, opener))
                if e < 0:
                    self.bad.append("string_unterminated")
                    return min(n, pm.end() + _DECL_VALUE_MAX)
                body = s[pm.end():e]
                if pm.group(1).lower() in ("w", "i"):
                    self.out.extend(body.split())
                else:
                    self.out.append(body.strip())
                self.kind = "str"
                return e + 1
        if c == "<":  # ``license: <GPL-3.0>`` is read as drop evidence; ``License:</td>`` is markup
            e = s.find(">", i + 1, i + 201)
            if e > 0 and s[i + 1:i + 2].isalnum() and "\n" not in s[i:e]:
                self.soft.append(s[i + 1:e].strip())
            return None
        if c in "[(":
            end = self._seq(i + 1, ")" if c == "(" else "]", depth + 1)
            tm = _TYPED_OPEN.match(s, end) if c == "[" and s.startswith("[]", i) else None
            if tm:  # Go ``[]string{"MIT", "GPL-2.0"}``
                end = self._seq(tm.end(), "}", depth + 1)
            self.kind = "seq"
            return end
        if c == "{":
            end = self._obj(i + 1, depth + 1)
            self.kind = "obj"
            return end
        if self.lang in _GRADLE_LANGS or self.lang == "java":
            km = _KT_COLL.match(s, i)
            if km:
                end = self._seq(km.end(), ")", depth + 1)
                self.kind = "seq"
                return end
        return self._bare(i, flow)

    def _seq(self, i: int, closer: str, depth: int) -> int:
        s, n = self.s, self.n
        count = 0
        while True:
            i = self.skip_ws(i, True, True)
            if i >= n:
                self.bad.append("list_not_closed")
                return n
            if s[i] == closer:
                return i + 1
            if count >= _DECL_LIST_MAX:
                self.bad.append("list_too_long")
                return n
            j = self.value(i, depth, True, True)
            if j is None:
                self.bad.append("list_element_unreadable")
                return n
            count += 1
            was_bare = self.kind == "bare"
            i = self.skip_ws(j, True, True)
            if i < n and s[i] == ",":
                i += 1
            elif i < n and s[i] == closer:
                return i + 1
            elif was_bare:
                return n  # a bare word followed by more code (a comprehension, a call, a cast): an expression, not a list
            else:
                self.bad.append("list_not_closed")
                return n

    def _skip_expr(self, i: int) -> int:
        """Position of the top-level ``,`` / closer after the expression at ``i`` (strings and nested pairs skipped)."""
        s, n = self.s, self.n
        lim = min(n, i + _DECL_OBJ_MAX)
        d = 0
        while i < lim:
            m = _SKIP_STOP.search(s, i, lim)
            if m is None:
                i = lim
                break
            i = m.start()
            c = s[i]
            if c in "\"'`":
                got = self.string_at(i)
                if got is None or got[0] is None:
                    return n
                i = got[1]
                continue
            if c in "[({":
                d += 1
            elif c in "])}":
                if d == 0:
                    return i
                d -= 1
            elif c in ",;" and d == 0:
                return i
            elif c == "\n" and d == 0 and self.lang in _GRADLE_LANGS:
                return i  # a Gradle statement ends at its line
            i += 1
        if lim < n:
            self.bad.append("object_too_long")
            return n
        return i

    def _obj(self, i: int, depth: int) -> int:
        """``{...}``: values of the id-bearing keys are read; an object with none of them (and no url) is an unknown
        shape and is never read as empty. ``{}`` and ``{workspace = true}`` declare nothing."""
        s, n = self.s, self.n
        lim = i + _DECL_OBJ_MAX
        ids = 0
        other = 0
        inherit = 0
        urls: list[str] = []
        while True:
            i = self.skip_ws(i, True, True)
            while i < n and s[i] in ",;":
                i = self.skip_ws(i + 1, True, True)
            if i >= n or i > lim:
                self.bad.append("object_too_long" if i > lim else "object_not_closed")
                return n
            if s[i] == "}":
                break
            got = self.string_at(i)
            if got is not None:
                if got[0] is None:
                    return n
                key, i = got[0], got[1]
            else:
                km = _OBJ_KEY.match(s, i)
                if km is None:
                    self.bad.append("object_unreadable")
                    return n
                key, i = km.group(0), km.end()
                if key.endswith(".set") and self.lang in _GRADLE_LANGS:
                    key, i = key[:-4], i - 4  # Kotlin DSL ``name.set("MIT")``: the key is ``name``
            i = self.skip_ws(i, True)
            paren = False
            if self.lang in _GRADLE_LANGS and s.startswith(".set", i):
                # Kotlin DSL ``name.set("MIT")``
                k = self.skip_ws(i + 4, False)
                if k >= n or s[k] != "(":
                    self.bad.append("object_unreadable")
                    return n
                i = self.skip_ws(k + 1, True)
                paren = True
            elif self.lang in _GRADLE_LANGS and s[i:i + 1] in ("'", '"'):
                pass  # Groovy ``name 'MIT'``: no operator
            else:
                om = _OBJ_OP.match(s, i)
                if om is None:
                    self.bad.append("object_unreadable")
                    return n
                i = self.skip_ws(om.end(), True)
            kl = _ckey(key.lstrip(":"))
            is_id = kl in _ID_KEYS or _LICENSE_JSON_KEY.match(kl) is not None
            is_comment = kl in _COMMENT_KEYS
            is_file = kl in _FILE_KEYS
            if is_id or is_comment:
                j = self.value(i, depth, True, True)
                if j is None:
                    self.bad.append("object_unreadable")
                    return n
                if is_id:
                    ids += 1
                i = j
            elif is_file:
                saved, self.out = self.out, self.soft
                j = self.value(i, depth, True, True)
                self.out = saved
                if self.lang == "toml":
                    self.bad.append("license_file_pointer")
                other += 1
                if j is None:
                    if self.lang == "toml" or (paren and s.find(")", i, min(n, i + _DECL_OBJ_MAX)) < 0):
                        self.bad.append("object_unreadable")
                        return n
                    i = self._skip_expr(i)
                else:
                    i = j
            elif kl in _URL_KEYS:
                saved, self.out = self.out, urls
                um = _URI_WRAP.match(s, i) if self.lang in _GRADLE_LANGS else None
                if um:
                    j = self.value(um.end(), depth, True, True)
                    if j is not None:
                        k2 = self.skip_ws(j, True)
                        j = k2 + 1 if k2 < n and s[k2] == ")" else None
                else:
                    j = self.value(i, depth, True, True)
                self.out = saved
                i = self._skip_expr(i) if j is None else j
            else:
                inherit += 1 if kl in _INHERIT_KEYS else 0
                other += 1
                if paren and s.find(")", i, min(n, i + _DECL_OBJ_MAX)) < 0:
                    self.bad.append("object_unreadable")
                    return n
                i = self._skip_expr(i)
            if paren:
                k = self.skip_ws(i, True)
                if k >= n or s[k] != ")":
                    if is_id or is_comment:
                        # an unread call/expression inside ``name.set(...)`` or ``comments.set(...)`` fails closed
                        self.soft.append(s[i:min(n, i + 300)])
                        self.bad.append("object_unreadable")
                        return n
                    if s.find(")", i, min(n, i + _DECL_OBJ_MAX)) < 0:
                        self.bad.append("object_unreadable")
                        return n
                    k = self._skip_expr(i)
                if k >= n or s[k] != ")":
                    self.bad.append("object_unreadable")
                    return n
                i = k + 1
        if ids:
            self.soft.extend(urls)
        elif urls:
            self.out.extend(urls)
        elif not other and not ids:
            pass  # {} declares nothing
        elif inherit != other:
            self.bad.append("unknown_object_shape")
        return i + 1

    def _bare(self, i: int, flow: bool) -> Optional[int]:
        s, n = self.s, self.n
        if self.bare_hard and not flow:
            e = s.find("\n", i)
            e = n if e < 0 else e
            raw = s[i:e].rstrip("\r")
            cm = _TRAIL_COMMENT.search(raw)  # linear: one pass, no backtracking over the whitespace run
            if cm:
                raw = raw[:cm.start()]
            raw = raw.strip().rstrip(",;").strip()
            if len(raw) > _DECL_VALUE_MAX:
                self.bad.append("value_too_long")
                return e
            self.kind = "bare"
            if raw and raw.lower() not in _NULLISH:
                self.out.append(raw)
            return e
        m = _BARE_TOKEN_RE.match(s, i)
        if m is None:
            return None
        tok = m.group(0)
        self.kind = "bare"
        if tok.lower() not in _NULLISH:
            (self.out if self.bare_hard else self.soft).append(tok)
        return m.end()

    def table(self, pos: int) -> None:
        """Body of a TOML ``[project.license]`` / ``[[licenses]]`` table that starts at ``pos``: the id-bearing keys are
        read, urls are drop evidence, a table with neither is an unknown shape (``_obj`` rules)."""
        s, n = self.s, self.n
        end = s.find("\n[", pos)
        end = n if end < 0 else end
        if end - pos > _DECL_OBJ_MAX * 4:
            self.bad.append("object_too_long")
            end = pos + _DECL_OBJ_MAX * 4
        ids = other = inherit = 0
        urls: list[str] = []
        off = pos
        for line in s[pos:end].split("\n"):
            lm = _TABLE_LINE.match(line)
            start = off
            off += len(line) + 1
            if lm is None:
                if line.strip() and not line.lstrip().startswith("#"):
                    self.bad.append("object_unreadable")
                continue
            kl = _ckey(lm.group(1))
            vstart = start + lm.end()
            if kl in _ID_KEYS or kl in _COMMENT_KEYS:
                if self.value(vstart, 0, False, False) is None:
                    self.bad.append("object_unreadable")
                if kl in _ID_KEYS:
                    ids += 1
            elif kl in _FILE_KEYS:
                saved, self.out = self.out, self.soft
                j = self.value(vstart, 0, False, False)
                self.out = saved
                self.bad.append("license_file_pointer")
                if j is None:
                    self.bad.append("object_unreadable")
                other += 1
            elif kl in _URL_KEYS:
                saved, self.out = self.out, urls
                self.value(vstart, 0, False, False)
                self.out = saved
            else:
                other += 1
                inherit += 1 if kl in _INHERIT_KEYS else 0
        if ids:
            self.soft.extend(urls)
        elif urls:
            self.out.extend(urls)
        elif other and inherit != other:
            self.bad.append("unknown_object_shape")

    def tail_ok(self, pos: int) -> bool:
        """The rest of the line after a complete value is empty, a separator, a comment or the next attribute."""
        return pos >= self.n or _TAIL_OK.match(self.s, pos) is not None

    def site(self, pos: int, op: Optional[str], soft_site: bool, bare_hard: bool, flow: bool,
             noop: bool = False) -> None:
        """Reads the value of one licence key whose operator ended at ``pos`` (``noop``: the key has no operator,
        ``set(LICENSE "GPL")``; its path-like strings are drop evidence only)."""
        s, n = self.s, self.n
        saved_bad = self.bad
        if soft_site:
            self.bad = []
        self.out = self.soft if soft_site else self.hard
        self.bare_hard = bare_hard and not soft_site
        try:
            j = self.skip_ws(pos, not self.bare_hard)
            if j >= n or (self.bare_hard and s[j] in "\r\n"):
                return  # nothing after the key on its line (a Makefile ``LICENSE =`` is empty)
            if op == ":" and "\n" in s[pos:j] and s[j] not in "\"'`[{(%":
                return  # a YAML block under the key: ``_yaml_values`` reads it
            if op == ":" and not soft_site and (self.lang in _CODE_LANGS or not self.lang):
                tm = _TYPE_ANN_ASSIGN.match(s, j)
                if tm:  # typed assignment: ``LICENSE_ID: str = "GPL-3.0"``, ``const licenseType: string = "..."``
                    j = self.skip_ws(tm.end(), True)
                    if j >= n:
                        return
            if noop and self.lang in ("ruby", "rb"):
                cm = _RB_COMBINATOR.match(s, j)
                if cm:
                    j = self.skip_ws(cm.end(), True)
            mark = len(self.out)
            end = self.value(j, 0, False, flow)
            if noop and not soft_site:
                for idx in range(mark, len(self.hard)):
                    if _PATHLIKE.search(self.hard[idx]):
                        self.soft.append(self.hard[idx])
                        self.hard[idx] = ""
            if end is None:
                if s[j] not in _SKIP_SILENT:
                    self.bad.append("licence_key_unreadable")
                return
            if (self.kind in ("str", "seq", "obj") and len(self.out) > mark
                    and not self.tail_ok(end)):
                self.bad.append("value_continues")
        finally:
            self.bad = saved_bad
            self.out = self.hard


_URL_RE = re.compile(r"(?:https?:)?//(?:www\.)?([a-z0-9.\-]{1,80})/([^\s\"'<>)]{0,300})", re.IGNORECASE)
_URL_EXT = re.compile(r"(?:\.html?|\.php|\.txt|\.md|\.shtml)$")
_NAME_TABLE: dict[str, str] = {}
for _spdx, _names in (
    ("MIT", ("mit", "expat", "mit expat", "mit x11", "x11")),
    ("Apache-2.0", ("apache", "apache20", "apache 20", "apache 2.0", "apache 2", "apache2", "apache2.0", "asl 2.0", "asl2", "apache 2.0 apache 2", "alv2",
                    "apache license 2.0", "apache.org licenses license 2.0")),
    ("BSD-3-Clause", ("bsd", "bsd 3c", "bsd 3 clause", "bsd 3", "bsd3", "bsd3clause", "new bsd", "modified bsd", "revised bsd",
                      "3 clause bsd", "bsd new")),
    ("BSD-2-Clause", ("bsd 2c", "bsd 2 clause", "bsd 2", "bsd2", "bsd2clause", "simplified bsd", "freebsd", "2 clause bsd", "bsd simplified")),
    ("BSD-4-Clause", ("bsd 4 clause", "bsd 4", "original bsd", "4 clause bsd")),
    ("ISC", ("isc",)), ("Unlicense", ("unlicense", "the unlicense")), ("Zlib", ("zlib", "zlib libpng")), ("libpng-2.0", ("libpng",)), ("Artistic-2.0", ("artistic 2.0", "artistic2", "artistic 2")),
    ("PSF-2.0", ("psf", "python", "python software foundation", "psf 2.0")), ("BSL-1.0", ("boost", "bsl 1.0", "boost 1.0")),
    ("CC0-1.0", ("cc0", "cc0 1.0", "cc0 1.0 universal", "cc zero")), ("WTFPL", ("wtfpl",)), ("0BSD", ("0bsd",)),
):
    for _nm in _names:
        _NAME_TABLE[_nm] = _spdx
_NAME_DROP = frozenset(("the", "license", "licence", "licensed", "licenses", "software", "version", "ver", "v", "open", "source"))
_OPEN_SOURCE_SLUGS = {"bsd-license": "BSD-3-Clause", "mit-license": "MIT", "apache2.0": "Apache-2.0", "apache-2.0": "Apache-2.0",
                      "bsd-3-clause": "BSD-3-Clause", "bsd-2-clause": "BSD-2-Clause", "mit": "MIT", "isc": "ISC",
                      "zlib": "Zlib", "bsl-1.0": "BSL-1.0", "unlicense": "Unlicense", "psf-2.0": "PSF-2.0"}
_TRAIL_COMMENT = re.compile(r"[ \t](?:#|//)")
_HASH_COMMENT = re.compile(r"[ \t]#")
_PAREN = re.compile(r"[ \t]*\([^()]{0,200}\)")
_PAREN_OK = frozenset(("expat", "the license", "license", "c", "tm", "r"))
# clarifications that name the licence again and restrict nothing: a clause count (``BSD License (3-clause)``), a version
# (``(v2)``, ``(2.0+)``, ``(or later)``), a bare pointer to the licence file (``(see the file LICENSE or <url>)``)
_PAREN_OK_RX = re.compile(
    r"\d[- ]?clause(?: bsd)?|v?\d{1,3}(?:\.\d{1,3}){0,2}\+?|version \d{1,3}(?:\.\d{1,3}){0,2}|or later|only"
    r"|(?:see |in |per )?(?:the )?(?:file )?(?:licen[cs]e|copying)(?:\.(?:md|txt|rst))?(?: file)?",
    re.IGNORECASE)
# a pointer to the licence file with a url (``(see the file LICENSE or http://...)``): the url must name the same licence
_PAREN_PTR_URL = re.compile(
    r"(?:see |in |per )?(?:the )?(?:file )?(?:licen[cs]e|copying)(?:\.(?:md|txt|rst))?(?: file)? or (https?://\S{1,200})",
    re.IGNORECASE)
_NAME_SPLIT = re.compile(r"(\s+(?:and|or|with)\s+|\s*[/&]\s*)", re.IGNORECASE)
_CANON_TEXTS = {
    "mit": (
        "Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated "
        "documentation files (the \"Software\"), to deal in the Software without restriction, including without limitation "
        "the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and "
        "to permit persons to whom the Software is furnished to do so, subject to the following conditions: The above "
        "copyright notice and this permission notice shall be included in all copies or substantial portions of the "
        "Software. THE SOFTWARE IS PROVIDED \"AS IS\", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT "
        "LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT "
        "SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION "
        "OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER "
        "DEALINGS IN THE SOFTWARE."),
    "apache-2.0": (
        "Licensed under the Apache License, Version 2.0 (the \"License\"); you may not use this file except in compliance "
        "with the License. You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0 Unless "
        "required by applicable law or agreed to in writing, software distributed under the License is distributed on an "
        "\"AS IS\" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the "
        "specific language governing permissions and limitations under the License."),
}
_CANON_SHINGLES: dict[str, set[int]] = {}
_BODY_MARK = re.compile(r"^[ \t]*(?:///?|\*+/?|/\*+|#+|--|;+|<!--|-->)?[ \t]?")
_BODY_POINTER = re.compile(
    r"see (?:the )?(?:file )?(?:licen[cs]e|copying)(?:\.(?:md|txt|rst))?(?: file)?(?: in (?:the )?(?:project|repo(?:sitory)?|solution)"
    r"(?: root)?)?(?: for (?:full |more )?(?:licen[cs]e |licen[cs]ing )?(?:information|details))?\.?", re.IGNORECASE)
_CR_LEAD = re.compile(
    r"^(?:"
    r"spdx-filecopyrighttext:[ \t]{1,4}(?:(?:copyright(?::|[ \t]{0,4}(?:\(c\)|\u00a9))?|\u00a9)[ \t]{0,4})?"
    r"|copyright(?::|[ \t]{0,4}(?:\(c\)|\u00a9))?[ \t]{1,4}"
    r"|\u00a9[ \t]{0,4}"
    r"|(?P<bare_c>\(c\))[ \t]{1,4}"
    r")",
    re.IGNORECASE,
)
_CR_YEAR_RANGE = r"(?:19|20)\d{2}(?:[ \t]{0,2}[-\u2013][ \t]{0,2}(?:(?:19|20)\d{2}|present))?"
_CR_YEARS = re.compile(
    rf"^{_CR_YEAR_RANGE}(?:[ \t]{{0,2}},[ \t]{{0,2}}{_CR_YEAR_RANGE}){{0,6}}(?:[ \t]{{0,2}},)?(?:[ \t]{{1,4}}by)?(?=[ \t]|$)",
    re.IGNORECASE,
)
_CR_ALL_RIGHTS = re.compile(
    r"(?:[ \t]{0,2}(?:\.|[-\u2013]|,)[ \t]{0,4}|[ \t]{1,4})all[ \t]{1,4}rights[ \t]{1,4}reserved\.?$",
    re.IGNORECASE,
)
_CR_EMAIL = re.compile(r"[ \t]{1,4}<[A-Za-z0-9._%+\-]{1,64}@[A-Za-z0-9.\-]{1,64}\.[A-Za-z]{2,16}>$")
_CR_HOLDER_CHARS = re.compile(r"^[A-Za-z0-9.,'&\-\u2019 \t]+$")
_CR_SENTENCE_DOT = re.compile(r"[A-Za-z]{2,}\.[ \t]")
_CR_DASH_SEP = re.compile(r"[ \t][-\u2013\u2014]{1,3}[ \t]|--")
_CR_HOLDER_WORD = re.compile(r"[a-z0-9]+")
_CR_HOLDER_LOWER_OK = frozenset((
    "and", "of", "the", "van", "von", "de", "del", "da", "di", "la", "le", "du", "et", "al",
    "contributors", "authors", "developers", "maintainers", "team", "project",
    "inc", "llc", "ltd", "corp", "co", "gmbh", "plc", "sa", "bv", "nv", "ag",
))
_CR_HOLDER_BLOCKED = frozenset((
    "internal", "internally", "personal", "personally", "noncommercial", "nonfree", "unfree", "closed", "secret",
    "nda", "embargo", "ban", "banned", "deny", "denies", "denied", "refuse", "refuses", "refused", "disallow",
    "disallows", "disallowed", "waive", "waives", "waived", "waiver", "disclaim", "disclaims", "disclaimed",
    "liable", "damage", "damages", "comply", "compliance", "bound", "bind", "binding", "grant", "grants", "granted",
    "granting", "resell", "resale", "sell", "sells", "selling", "sold", "sale", "sales", "lease", "rent", "lend",
    "loan", "export", "import", "republish", "copy", "copying", "scrape", "scraping", "crawl", "train", "training",
    "mining", "tdm", "fee", "fees", "paid", "pay", "payment", "charge", "cost", "price", "purchase", "buy", "trial",
    "demo", "shareware", "freeware", "sourceavailable", "commons", "clause", "available", "profit", "nonprofit",
    "military", "nuclear", "weapon", "weapons", "ethical", "hippocratic", "harm", "evil", "sharealike", "noderivs",
    "copyleft", "gpl", "lgpl", "agpl", "mpl", "eupl", "epl", "cddl", "sspl", "busl", "bsl", "elastic", "gnu",
    "domain", "copyright", "rights", "reserved", "notice", "terms", "condition", "conditions", "agreement",
    "contract", "policy", "rule", "rules", "except", "unless", "subject", "without", "instead", "however",
    "provided", "where", "when", "if", "while", "until", "before", "after", "under", "above", "below", "herein",
    "hereof", "hereby", "thereof", "therein", "pursuant", "bearing", "limit", "limits", "limitation", "limitations",
    "sole", "solely", "strict", "strictly", "express", "expressly", "written", "prior", "consent", "approval",
    "purpose", "purposes", "medium", "verbatim", "unchanged", "usage", "use", "used", "uses", "using", "user",
    "users", "please", "see", "read", "visit", "contact", "http", "https", "www",
    "only", "not", "no", "non", "never", "neither", "nor", "must", "shall", "may", "might", "cannot", "can",
    "could", "do", "does", "did", "done", "will", "would", "should", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "for", "to",
))
_CR_HOLDER_BLOCKED_STEM = re.compile(
    r"^(?:forbid|prohibit|restrict|sublicen|licen|unlicen|requir|royalt|subscri|patent|trademark|transfer|assign"
    r"|revoc|terminat|retain|govern|redistribut|distribut|modif|unmodif|deriv|commerc|propriet|confident|unauthori"
    r"|authori|permi|evaluat|educat|academ|privat|exclusiv|illegal|unlawful|indemnif|warrant|liabilit|infring"
    r"|violat|breach|penalt|lawsuit|litigat|arbitrat|jurisdict|statut|obligat|disclos|reproduc|attribut)",
)
_TITLE_MIT = re.compile(r"(?:the[ \t]+)?mit[ \t]+licen[cs]e(?:[ \t]*\(mit\))?\.?", re.IGNORECASE)
_TITLE_APACHE2 = re.compile(r"(?:the[ \t]+)?apache[ \t]+licen[cs]e,?[ \t]+(?:version[ \t]+)?2\.0\.?", re.IGNORECASE)


def _has_refused_cf(text: str) -> bool:
    return not text.isascii() and not _refused_cf().isdisjoint(map(ord, text))


def _has_any_cf(text: str) -> bool:
    return not text.isascii() and any(unicodedata.category(ch) == "Cf" for ch in text)


def _has_non_ascii_letter(text: str) -> bool:
    """True when ``text`` (after NFKC, so fullwidth ASCII and NBSP keep their earlier handling) contains any non-ASCII
    Unicode letter (category ``L*`` outside ASCII: CJK, Cyrillic, Greek, Arabic, accented letters, ...)."""
    if text.isascii():
        return False
    norm = unicodedata.normalize("NFKC", text)
    if norm.isascii():
        return False
    return any(ord(ch) > 127 and unicodedata.category(ch).startswith("L") for ch in norm)


def _is_strict_copyright(ln: str) -> bool:
    """True only when ``ln`` matches a strict copyright notice: ``Copyright`` / ``©`` / ``(c) <year>`` /
    ``SPDX-FileCopyrightText:`` + optional years/ranges + short proper-noun holder name + optional
    ``All rights reserved.`` and nothing else. Any trailing sentence, clause, or restriction wording fails and is
    classified."""
    m = _CR_LEAD.match(ln)
    if m is None:
        return False
    rest = ln[m.end():].strip()
    if not rest:
        return False
    ym = _CR_YEARS.match(rest)
    if ym:
        rest = rest[ym.end():].strip()
    elif m.group("bare_c"):
        return False
    if not rest:
        return False
    rest = _CR_ALL_RIGHTS.sub("", rest).strip()
    if not rest:
        return False
    rest = _CR_EMAIL.sub("", rest).strip()
    if not rest:
        return False
    if rest.endswith("."):
        rest = rest[:-1].strip()
    if not rest or len(rest) > 80 or ".." in rest or _CR_DASH_SEP.search(rest) is not None:
        return False
    if _CR_HOLDER_CHARS.fullmatch(rest) is None or _CR_SENTENCE_DOT.search(rest) is not None:
        return False
    words = _CR_HOLDER_WORD.findall(rest.lower())
    if not words or len(words) > 8 or not any(ch.isalpha() for ch in rest):
        return False
    if any(w in _CR_HOLDER_BLOCKED or _CR_HOLDER_BLOCKED_STEM.match(w) is not None for w in words):
        return False
    tokens = rest.split()
    if len(tokens) >= 2:
        for tok in tokens:
            if tok == "&":
                continue
            core = tok.strip(".,'&\u2019-")
            if not core:
                continue
            if not (any(ch.isupper() or ch.isdigit() for ch in core) or core.lower() in _CR_HOLDER_LOWER_OK):
                return False
    return True


def _is_body_title(ln: str, named: set[str]) -> bool:
    return (("mit" in named and _TITLE_MIT.fullmatch(ln) is not None)
            or ("apache-2.0" in named and _TITLE_APACHE2.fullmatch(ln) is not None))


def _body_is_named_text(body: str, ids: list[str]) -> bool:
    """True when the body of a ``<license id=...>`` element has no text at all, is a bare pointer to the licence file
    (``See LICENSE.md in the project root``), or is only the standard text of a licence the element names (every 8-word
    run of the body occurs in the canonical text, and the body covers most of it; strict leading copyright and title
    lines without format characters are ignored). A body made only of skipped lines, or containing any non-ASCII letter
    or refused format character, or any restriction appended to the text, is never recognised."""
    if _has_refused_cf(body) or _has_non_ascii_letter(body):
        return False
    named = {(_name_id(v) or v).strip().lower() for v in ids}
    saw_text = False
    lines: list[str] = []
    for raw_ln in body.split("\n"):
        raw_cf = _has_any_cf(raw_ln)
        ln = normalise_expression(raw_ln) if not raw_ln.isascii() else raw_ln
        ln = _BODY_MARK.sub("", ln, count=1).strip()
        if not ln:
            continue
        saw_text = True
        if not lines and not raw_cf and (_is_strict_copyright(ln) or _is_body_title(ln, named)):
            continue
        lines.append(ln)
    if not lines:
        return not saw_text
    joined = " ".join(lines)
    if _BODY_POINTER.fullmatch(joined):
        return True
    if len(joined) < 40:
        return False
    got = _shingles(joined)
    if not got:
        return False
    for key, canon in _CANON_TEXTS.items():
        if key not in named:
            continue
        ref = _CANON_SHINGLES.get(key)
        if ref is None:
            ref = _CANON_SHINGLES[key] = _shingles(canon)
        if got <= ref and len(got) >= 0.9 * len(ref):
            return True
    return False


def _name_id(part: str) -> Optional[str]:
    """SPDX id of a common licence name (``MIT License``, ``Apache Software License, Version 2.0``, ``BSD 3-Clause``);
    ``None`` for anything else. Pure; exact table hits only, so an unknown name stays unknown."""
    if not part.isascii():
        if _has_refused_cf(part) or _has_non_ascii_letter(part):
            return None
        part = normalise_expression(part)
    low = re.sub(r"\bv(?=\d)", "", part.lower())
    words = [w for w in re.sub(r"[^a-z0-9.]+", " ", low).split() if w not in _NAME_DROP]
    return _NAME_TABLE.get(" ".join(words).strip("."))


def _url_id(value: str) -> Optional[str]:
    """SPDX-ish id named by a well-known licence url (``https://opensource.org/licenses/MIT``,
    ``http://www.apache.org/licenses/LICENSE-2.0``, ``https://www.gnu.org/licenses/gpl-3.0.html``), else ``None``."""
    m = _URL_RE.fullmatch(value.strip().strip("<>").strip())
    if m is None:
        return None
    host, path = m.group(1).lower(), _URL_EXT.sub("", m.group(2).strip("/").lower())
    parts = [p for p in path.split("/") if p]
    if host == "opensource.org" and len(parts) == 2 and parts[0] in ("licenses", "license"):
        return _OPEN_SOURCE_SLUGS.get(parts[1], _name_id(parts[1]) or parts[1])
    if host == "apache.org" and parts[:2] == ["licenses", "license-2.0"]:
        return "Apache-2.0"
    if host == "spdx.org" and len(parts) == 2 and parts[0] == "licenses":
        return parts[1]
    if host == "choosealicense.com" and len(parts) == 2 and parts[0] == "licenses":
        return parts[1]
    if host == "gnu.org" and parts and parts[0] == "licenses":
        slug = [p for p in parts[1:] if p != "old-licenses"]
        return slug[0] if len(slug) == 1 else None
    if host == "creativecommons.org" and parts[:1] == ["licenses"] and len(parts) in (2, 3):
        return "CC-" + "-".join(parts[1:]).upper() if len(parts) == 3 else None
    if host == "creativecommons.org" and parts[:2] == ["publicdomain", "zero"]:
        return "CC0-1.0"
    if host == "unlicense.org":
        return "Unlicense"
    if host == "wtfpl.net":
        return "WTFPL"
    return None


def normalise_licence_value(value: str) -> Optional[str]:
    """A common-name or url spelling of a declared licence read as an SPDX expression, or ``None`` when ``value`` has no
    such reading. Used only after the value failed to classify (``unknown_spdx``), and its result is classified by the
    same policy, so a copyleft name still drops. ``MIT/Apache-2.0`` is ``MIT OR Apache-2.0``. The one generous mapping
    is an explicit assumption: a bare ``BSD`` is the plain ``BSD-3-Clause`` (the policy also lists restricted or
    copyleft BSD-family ids such as ``BSD-3-Clause-No-Military-License`` and ``BSD-Protection``, which are never
    reached from a bare name), and a bare ``Apache`` is ``Apache-2.0``; ``BSD style`` / ``BSD-like`` stay unknown.
    ``SEE LICENSE IN <file>``, ``@license React`` and any value with an unrecognised parenthetical remark are not
    names and stay unknown."""
    raw_s = value.strip()
    if not raw_s.isascii():
        if _has_refused_cf(raw_s) or _has_non_ascii_letter(raw_s):
            return None
        raw_norm = normalise_expression(raw_s).strip()
    else:
        raw_norm = raw_s
    v = raw_norm.strip("<>").strip()
    u = _url_id(v)
    if u is not None:
        return u
    if len(v) > 300:
        return None
    # a parenthetical is dropped only when it is a known licence url or name (``(Expat)``, ``(MIT)``,
    # ``(https://www.apache.org/licenses/LICENSE-2.0)``) or on a small allow-list (``(the "License")``); any other remark
    # (``(with Commons Clause)``, ``(personal use only)``, ``(modified)``) may restrict the licence: the value stays unknown
    restricted = False
    named: list[str] = []  # ids the parentheticals name: each must be the id of the outer value

    def _paren(mo: "re.Match[str]") -> str:
        nonlocal restricted
        inner = re.sub(r"[\"'\u201c\u201d]", "", mo.group(0).strip()[1:-1]).strip()
        if inner.lower() in _PAREN_OK or _PAREN_OK_RX.fullmatch(inner.rstrip(" .")) is not None:
            return ""
        pm = _PAREN_PTR_URL.fullmatch(inner.rstrip(" ."))
        pid = _url_id(pm.group(1)) if pm else (_url_id(inner) or _name_id(inner))
        if pid is None:
            restricted = True
        else:
            named.append(pid)
        return ""

    bare = _PAREN.sub(_paren, v).strip(" \t,;.")
    if restricted or "(" in bare or ")" in bare:
        return None
    if named:
        outer = {(_name_id(p) or p.strip()).lower() for p in _NAME_SPLIT.split(bare)[::2]}
        if any(pid.lower() not in outer for pid in named):
            return None  # a parenthetical that names another licence is not a restatement of the first
    if "://" in bare or not bare or bare.lower() in _NULLISH:
        return None  # ``none (public domain)`` is not read as the id ``NONE``
    pieces = _NAME_SPLIT.split(bare)
    out: list[str] = []
    for idx, p in enumerate(pieces):
        if idx % 2:
            sep = p.strip().lower()
            out.append(" OR " if sep == "/" else " AND " if sep in ("and", "&") else " WITH " if sep == "with" else " OR ")
        else:
            out.append(_name_id(p) or p.strip())
    joined = "".join(out).strip()
    return joined if joined and joined != raw_s and joined != raw_norm else None


def _extract_html_kv(val: str, soft: list[str]) -> str:
    """For a ``License: <a href="...">...</a>`` value: use ``hrefs[0]`` only when no refused format characters,
    non-ASCII letters or embedded HTML comments appear and the stripped visible text is empty or restates the href's
    licence; otherwise return the visible text (and keep recognised hrefs as drop evidence) so trailing restrictions
    or commented terms are never dropped."""
    hrefs = [h for h in _HREF.findall(val) if _url_id(h) is not None]
    if "<!--" in val:
        comments = [(html.unescape(c) if "&" in c else c).strip() for c in _XML_COMMENT.findall(val)]
        comments = [c for c in comments if c]
        stripped = _XML_COMMENT.sub(" ", val)
        unclosed = "<!--" in stripped
        if comments or unclosed:
            soft.extend(hrefs)
            soft.extend(comments)
            return " ; ".join(comments) if comments else "xml_comment_unclosed"
        val = stripped
    raw_plain = _XML_TAGS.sub(" ", val).strip(" \t*#/")
    plain = html.unescape(raw_plain) if "&" in raw_plain else raw_plain
    if not hrefs:
        return plain or val
    if _has_refused_cf(val) or _has_non_ascii_letter(val) or _has_refused_cf(plain) or _has_non_ascii_letter(plain):
        soft.extend(hrefs)
        return plain or val
    if not plain:
        return hrefs[0]
    href_id = (_url_id(hrefs[0]) or "").lower()
    plain_norm = normalise_licence_value(plain)
    plain_id = (plain_norm or plain).strip().lower()
    if plain_id == href_id or (_name_id(plain) or "").lower() == href_id:
        soft.extend(hrefs[1:])
        return hrefs[0]
    soft.extend(hrefs)
    return plain


def _extract_html_markup_val(seg: str, soft: list[str]) -> str:
    """Extract the licence value from an HTML fragment (inline label tail or table/dl cell): strips non-link HTML tags
    (so empty form inputs like ``<input name="license"/>`` declare nothing), preserves unknown ``href`` targets when
    visible text is empty, and delegates recognised licence links to ``_extract_html_kv``."""
    if "<" not in seg or ">" not in seg:
        return (html.unescape(seg) if "&" in seg else seg).strip(" \t*#/")
    all_hrefs = _HREF.findall(seg)
    if all_hrefs:
        if any(_url_id(h) is not None for h in all_hrefs):
            return _extract_html_kv(seg, soft)
        raw_plain = _XML_TAGS.sub(" ", seg).strip(" \t*#/")
        plain = (html.unescape(raw_plain) if "&" in raw_plain else raw_plain).strip(" \t*#/")
        return plain or all_hrefs[0]
    raw_plain = _XML_TAGS.sub(" ", seg).strip(" \t*#/")
    return (html.unescape(raw_plain) if "&" in raw_plain else raw_plain).strip(" \t*#/")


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
    if key is None and lang and lang.strip().lower() in _NEW_LANGS:
        key = lang.strip().lower()  # the new languages' own comment syntax (assembly ``;`` and ``@``), never the generic fallback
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


def leading_comment_block(text: str, max_lines: int = 60, lang: Optional[str] = None) -> str:
    """The first contiguous comment region (at most ``max_lines`` lines), after blanks and a shebang. ``lang`` assembly
    also opens a comment with ``@`` (ARM GAS)."""
    starts = _COMMENT_START + ("@",) if (lang or "").strip().lower() == "assembly" else _COMMENT_START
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
        elif s.lower().startswith(starts):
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
    def _yaml_values(text: str, bad: list[str], scalars: bool, soft: list[str]) -> list[str]:
        """Values under ``license:`` / ``licenses:`` keys of a YAML document, wherever it sits (a ``.yaml`` file, markdown
        front matter, a fenced block, a heredoc): a scalar (hard only when ``scalars``, else drop evidence in ``soft``:
        outside YAML ``"license": "MIT",`` is code), a flow list ``[a, b]`` or flow mapping (they may span lines), a
        block list (``- item``, ``- type: X``, ``- {type: X}``), a nested mapping (``spdx-id:`` / ``key:`` / ``name:``
        children; a mapping with none of them and no url is an unknown shape) and ``? license`` / ``: value`` pairs.
        Line based, no YAML library; indentation counts a tab as eight columns. Anything it cannot read (a block scalar
        ``|``/``>``, an unclosed flow collection, a block longer than ``_YAML_BLOCK_LINES`` lines) appends to ``bad``."""
        out: list[str] = []
        lines = text.split("\n")
        n_lines = len(lines)

        def clean(v: str) -> str:
            v = v.strip()
            hm = _HASH_COMMENT.search(v)
            if hm:
                v = v[:hm.start()]
            v = v.strip().rstrip(",").strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
                v = v[1:-1]
            return v.strip()

        prefix_counts: dict[str, list[int]] = {}

        def prefix(ch: str) -> list[int]:
            if ch not in prefix_counts:
                acc = [0]
                for ln in lines:
                    acc.append(acc[-1] + ln.count(ch))
                prefix_counts[ch] = acc
            return prefix_counts[ch]

        def gather(body: str, idx: int, opener: str, closer: str) -> Optional[str]:
            """``body`` plus the following lines (at most ``_YAML_BLOCK_LINES``) up to the line that closes the collection,
            or ``None``. A window with no closing character at all is refused in O(1) from prefix counts, so a document of
            unclosed ``license: [`` lines stays linear."""
            need = 1 if opener == "[" else 0
            closes = body.count(closer)
            opens = body.count(opener)
            pc = prefix(closer)
            last = min(n_lines - 1, idx + _YAML_BLOCK_LINES)
            if closes == 0 and pc[last + 1] - pc[idx + 1] == 0:
                return None
            parts = [body]
            j = idx
            while closes < opens + need and j + 1 < n_lines and j - idx < _YAML_BLOCK_LINES:
                j += 1
                parts.append(lines[j])
                closes += lines[j].count(closer)
                opens += lines[j].count(opener)
            return " ".join(parts) if closes >= opens + need else None

        def map_values(mp: str) -> None:
            ids = [clean(x) for x in _YAML_MAP_ID.findall(mp)]
            urls = [clean(x) for x in _YAML_MAP_URL.findall(mp)]
            files = [clean(x) for x in _YAML_MAP_FILE.findall(mp)]
            if files:
                soft.extend(f for f in files if f)
            if ids:
                out.extend(ids)
                soft.extend(urls)
            elif urls:
                out.extend(urls)
            elif mp.strip("{} \t"):
                bad.append("yaml_unknown_object")

        def flow_seq(body: str, idx: int) -> None:
            buf = gather(body, idx, "[", "]")
            if buf is None:
                bad.append("yaml_flow_unclosed")
                return
            maps = _YAML_MAP.findall(buf)
            rest = _YAML_MAP.sub("", buf)
            if "]" not in rest:
                bad.append("yaml_flow_unclosed")
                return
            rest = rest[:rest.index("]")]
            if "{" in rest or "}" in rest:
                bad.append("yaml_flow_unreadable")
            for mp in maps:
                map_values(mp)
            items = rest.split(",")
            if len(items) > _DECL_LIST_MAX:
                bad.append("yaml_list_too_long")
            out.extend(clean(x) for x in items[:_DECL_LIST_MAX] if clean(x))

        def flow_mapping(body: str, idx: int) -> None:
            buf = gather(body, idx, "{", "}")
            if buf is None:
                bad.append("yaml_flow_unclosed")
                return
            if "{" in _YAML_MAP.sub("", buf) or "}" in _YAML_MAP.sub("", buf):
                bad.append("yaml_flow_unreadable")
            for mp in _YAML_MAP.findall(buf):
                map_values(mp)

        for idx, line in enumerate(lines):
            ln = line.rstrip("\r")
            qm = _YAML_QKEY.match(ln)
            if qm:
                indent = len(qm.group(1).expandtabs(8))
                k = idx + 1
                while k < n_lines and not lines[k].strip():
                    k += 1
                cm = _YAML_COLON.match(lines[k].rstrip("\r")) if k < n_lines else None
                if cm is None:
                    bad.append("yaml_complex_key")
                    continue
                rest, at = (cm.group(1) or "").strip(), k
            else:
                m = _YAML_KEY.match(ln)
                if not m:
                    continue
                indent = len((m.group(1) + m.group(2)).expandtabs(8))
                rest, at = (m.group(3) or "").strip(), idx
            if rest.startswith(("[", "{")) and not scalars:
                continue  # outside YAML a ``license: [..]`` / ``{..}`` value is code or prose: the declaration reader has it
            if rest.startswith("["):
                flow_seq(rest[1:], at)
            elif rest.startswith("{"):
                flow_mapping(rest, at)
            elif re.fullmatch(r"[|>][+\-0-9]*", rest):
                bad.append("yaml_block_scalar")
            elif rest and not rest.startswith("#"):
                if clean(rest).lower() not in _NULLISH:
                    (out if scalars else soft).append(clean(rest))
            else:
                taken = 0
                first_ind = -1
                ids = 0
                other = 0
                urls: list[str] = []

                def flush() -> None:
                    if other and not ids:
                        if urls:
                            out.extend(urls)
                        elif scalars:  # outside YAML the lines under a ``License:`` heading are prose
                            bad.append("yaml_unknown_object")
                    elif ids:
                        soft.extend(urls)

                for j in range(at + 1, n_lines):
                    ln2 = lines[j].rstrip("\r")
                    body = ln2.strip()
                    if not body or body.startswith("#"):
                        continue
                    ind = len(ln2[:len(ln2) - len(ln2.lstrip())].expandtabs(8))
                    is_item = body == "-" or body.startswith(("- ", "-\t"))
                    if ind < indent or (ind == indent and not is_item) or body in ("---", "...") or body.startswith("--- "):
                        break
                    taken += 1
                    if taken > _YAML_BLOCK_LINES:
                        if scalars:
                            bad.append("yaml_block_too_long")
                        break
                    if first_ind < 0:
                        first_ind = ind
                    if is_item:
                        if ind <= first_ind:
                            flush()
                            ids, other, urls = 0, 0, []
                        body = body[1:].strip()
                    km = _YAML_CHILD_ID.match(body)
                    if km:
                        ids += 1
                        v = km.group(1).strip()
                        if v.startswith("["):
                            flow_seq(v[1:], j)
                        elif v.startswith("{"):
                            flow_mapping(v, j)
                        elif re.fullmatch(r"[|>][+\-0-9]*", v):
                            bad.append("yaml_block_scalar")
                        elif clean(v):
                            out.append(clean(v))
                        continue
                    um = _YAML_CHILD_URL.match(body)
                    if um:
                        other += 1
                        urls.append(clean(um.group(1)))
                    elif (fm := _YAML_CHILD_FILE.match(body)) is not None:
                        other += 1
                        fv = clean(fm.group(1))
                        if fv:
                            soft.append(fv)
                    elif _YAML_OTHER_KEY.match(body):
                        other += 1
                    elif body.startswith("{") and scalars:
                        flow_mapping(body, j)
                    elif body.startswith("[") and scalars:
                        flow_seq(body[1:], j)
                    elif clean(body):
                        (out if scalars or is_item else soft).append(clean(body))
                flush()
        return out

    @staticmethod
    def _json_values(text: str, bad: list[str], soft: list[str], has_key: bool) -> Optional[list[str]]:
        """Every string under a ``license`` / ``licenses`` key of a JSON document, walking every list element and object
        (``_ID_KEYS`` values, so ``{"key": "gpl-3.0"}`` and ``{"expression": ...}`` are read; urls are drop evidence unless
        they are all the object holds), duplicate keys included. An object with none of those keys, or a number, is not a
        licence name and appends to ``bad``. ``None`` when the document is too large or does not parse (the caller falls
        back to the regex path). A document nested deeper than 200 levels appends to ``bad`` only when it holds a licence
        key (``has_key``)."""
        if len(text) > _JSON_MAX:
            return None

        class _Pairs(list):
            pass

        try:
            doc = json.loads(text, object_pairs_hook=_Pairs)
        except (ValueError, RecursionError):
            return None
        out: list[str] = []

        def strings(node: Any) -> list[str]:
            if isinstance(node, str):
                return [node.strip()]
            if isinstance(node, list) and not isinstance(node, _Pairs):
                return [s for v in node for s in strings(v)]
            return []

        def under(node: Any, depth: int) -> None:
            if depth > 200:
                if has_key:
                    bad.append("json_too_deep")
            elif isinstance(node, str):
                out.append(node.strip())
            elif node is None or isinstance(node, bool):
                pass
            elif isinstance(node, (int, float)):
                bad.append("json_non_string")
            elif isinstance(node, _Pairs):
                ids = other = 0
                urls: list[str] = []
                for k, v in node:
                    kl = _ckey(k)
                    if kl in _ID_KEYS or _LICENSE_JSON_KEY.match(k):
                        ids += 1
                        under(v, depth + 1)
                    elif kl in _URL_KEYS:
                        urls.extend(strings(v))
                    elif kl in _FILE_KEYS:
                        soft.extend(strings(v))
                        other += 1
                    elif kl not in _INHERIT_KEYS:
                        other += 1
                if ids:
                    soft.extend(urls)
                elif urls:
                    out.extend(urls)
                elif other:
                    bad.append("json_unknown_object")
            elif isinstance(node, list):
                for v in node:
                    under(v, depth + 1)

        def walk(node: Any, depth: int) -> None:
            if depth > 200:
                if has_key:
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

    @staticmethod
    def _xml_values(text: str, bad: list[str], soft: list[str]) -> list[str]:
        """Values of XML ``<license>`` elements (any namespace prefix, comments and CDATA inside, ``<name>`` / ``<url>``
        children in any order, ``type="expression"`` text, id attributes). A ``<licenses>`` container is read through its
        ``<license>`` children. An element that does not close within ``_XML_READ_MAX`` characters, or whose children
        include no name and no url, appends to ``bad``. Unknown attributes and XML comments carrying restrictions are
        classified rather than ignored."""
        out: list[str] = []
        open_it = _XML_OPEN.finditer(text)
        m = next(open_it, None)
        if m is None:
            return out
        close_it = (c for c in _XML_CLOSE.finditer(text) if not c.group("pl"))
        next_close = next(close_it, None)
        n = len(text)
        while m is not None:
            nxt_m = next(open_it, None)
            attrs = m.group("attrs") or ""
            plural = bool(m.group("pl"))
            attr_vals: list[str] = []  # the licence ids the element names in attributes (``<license type="MIT">``)
            attr_urls: list[str] = []
            for am in _XML_ATTR_ALL.finditer(attrs):
                k = am.group("k").lower()
                raw_v = am.group("a") if am.group("a") is not None else am.group("b")
                val = (html.unescape(raw_v) if "&" in raw_v else raw_v).strip()
                if not val:
                    continue
                if not plural and k in _XML_ATTR_ID_KEYS:
                    if not (k == "type" and val.lower() in _XML_TYPE_KINDS):
                        out.append(val)
                        attr_vals.append(val)
                elif not plural and k in _XML_ATTR_URL_KEYS and _URL_RE.fullmatch(val) and not _has_non_ascii_letter(val):
                    attr_urls.append(val)
                elif (k == "xmlns" or k.startswith("xmlns:")) and _XML_NS_URI.fullmatch(val):
                    continue
                elif k in ("xml:lang", "lang") and _XML_LANG_TAG.fullmatch(val):
                    continue
                elif not plural and k == "version" and _XML_VER_NUM.fullmatch(val):
                    continue
                else:
                    out.append(val)
            if attrs.rstrip().endswith("/"):
                if attr_urls:
                    (soft if attr_vals else out).extend(attr_urls)
                m = nxt_m
                continue
            if plural:
                tm = _XML_PLURAL_TEXT.match(text, m.end())
                if tm:
                    raw_t = tm.group(1)
                    out.append((html.unescape(raw_t) if "&" in raw_t else raw_t).strip())
                m = nxt_m
                continue
            while next_close is not None and next_close.start() < m.end():
                next_close = next(close_it, None)
            cm = next_close if (next_close is not None and next_close.end() <= m.end() + _XML_READ_MAX + 20) else None
            if cm is None:
                bad.append("xml_value_cut")
                if attr_urls:
                    (soft if attr_vals else out).extend(attr_urls)
                if attr_vals:
                    # an unclosed element in a comment (``/// <license name="MIT">`` then the text): the comment lines
                    # that follow (up to the next ``<license`` tag or ``_XML_READ_MAX``) are its body; if the read hits
                    # another ``<license`` tag or the cap before the comment/line ends, quarantine as ``xml_comment_cut``
                    nxt_start = nxt_m.start() if nxt_m is not None else n
                    limit = min(m.end() + _XML_READ_MAX, nxt_start)
                    stopped = False
                    has_nl = False
                    if limit > m.end():
                        chunk = text[m.end():limit]
                        first, has_nl, rest = chunk.partition("\n")
                        lines = [first] if first.strip() else []
                        if has_nl:
                            for ln in rest.split("\n"):
                                if not ln.lstrip().startswith(_COMMENT_LEAD):
                                    stopped = True
                                    break
                                lines.append(ln)
                        if lines:
                            raw_tail = "\n".join(lines)
                            tail = (html.unescape(raw_tail) if "&" in raw_tail else raw_tail).strip()
                            if tail and not _body_is_named_text(tail, attr_vals):
                                out.append(tail)
                    if not stopped and (
                        (nxt_m is not None and limit == nxt_start)
                        or (limit == m.end() + _XML_READ_MAX and limit < n and (
                            not has_nl
                            or text[limit] != "\n"
                            or text[limit + 1:limit + 17].lstrip().startswith(_COMMENT_LEAD)
                        ))
                    ):
                        out.append("xml_comment_cut")
                m = nxt_m
                continue
            raw_body = text[m.end():cm.start()]
            has_comment = "<!--" in raw_body
            comments = [
                (html.unescape(c) if "&" in c else c).strip()
                for c in (_XML_COMMENT.findall(raw_body) if has_comment else ())
                if c.strip()
            ]
            comments = [c for c in comments if c]
            body = _XML_COMMENT.sub("", raw_body) if has_comment else raw_body
            if "<!--" in body:
                bad.append("xml_comment_unclosed")
                out.append(body[body.index("<!--"):].strip())
            body = body.replace("<![CDATA[", "").replace("]]>", "")
            ids: list[str] = []
            urls: list[str] = list(attr_urls)
            comment_tags: list[str] = []
            other = 0
            other_texts: list[str] = []
            for c in _XML_CHILD.finditer(body):
                tag = c.group(1).lower()
                raw_in = _XML_TAGS.sub("", c.group(2) or "")
                inner = (html.unescape(raw_in) if "&" in raw_in else raw_in).strip()
                if tag in _XML_ID_TAGS:
                    ids.append(inner)
                elif tag in _XML_URL_TAGS:
                    urls.append(inner)
                elif tag in _XML_COMMENT_TAGS:
                    if inner:
                        comment_tags.append(inner)
                else:
                    other += 1
                    if inner:
                        other_texts.append(inner)
            raw_left = _XML_TAGS.sub("", _XML_CHILD.sub("", body))
            leftover = (html.unescape(raw_left) if "&" in raw_left else raw_left).strip()
            if leftover:
                # the text of an element is a declaration: it is classified and quarantined when unknown, with or without an
                # id attribute (``<license id="MIT">Personal use only.</license>``). It is drop evidence only when it is
                # recognised as the standard text (or a bare pointer to the licence file) of the licence the element names.
                (soft if attr_vals and _body_is_named_text(leftover, attr_vals) else out).append(leftover)
            ref_ids = ids or attr_vals
            for ct in comment_tags:
                (soft if ref_ids and _body_is_named_text(ct, ref_ids) else out).append(ct)
            if comments:
                if attr_vals or (not ids and not urls):
                    out.extend(comments)
                else:
                    for c in _XML_CHILD.finditer(raw_body):
                        if c.group(1).lower() in (_XML_ID_TAGS | _XML_COMMENT_TAGS) and "<!--" in (c.group(2) or ""):
                            for ic in _XML_COMMENT.findall(c.group(2) or ""):
                                ic = (html.unescape(ic) if "&" in ic else ic).strip()
                                if ic:
                                    out.append(ic)
                    for cm_txt in comments:
                        if (_has_refused_cf(cm_txt) or _has_non_ascii_letter(cm_txt)
                                or any(_XML_COMMENT_RESTRICT.search(v) is not None for v in _nfkc_views(cm_txt))):
                            out.append(cm_txt)
                        else:
                            soft.append(cm_txt)
            if ids:
                out.extend(ids)
                soft.extend(urls)
            elif urls:
                out.extend(urls)
            elif other:
                bad.append("xml_unknown_shape")
                if attr_vals and other_texts:
                    out.extend(other_texts)
            m = nxt_m
        return out

    @staticmethod
    def _markup_values(text: str, values: list[str], soft: list[str], bad: list[str]) -> None:
        """HTML ``<meta name="license" ...>``, ``<link|a rel="license" href=...>``, ``<b>License:</b> X``, table/dl
        cells (``<td>License:</td><td>X</td>``), and MSBuild / NuSpec properties (``<PackageLicenseExpression>``,
        ``<PackageLicenseFile>``, ``<PackageLicenseUrl>``, ``<licenseUrl>``)."""
        for tm in _META_TAG.finditer(text):
            attrs = {a.group(1).lower(): html.unescape(a.group(2) or a.group(3) or a.group(4) or "")
                     for a in _META_ATTR.finditer(tm.group(1))}
            names = {attrs.get(k, "").strip().lower() for k in ("name", "itemprop", "property")}
            content = attrs.get("content", "").strip()
            if content and names & _META_NAMES and content.lower() not in _NULLISH:
                values.append(content)
        for lm in _LINK_TAG.finditer(text):
            attrs = {a.group(1).lower(): html.unescape(a.group(2) or a.group(3) or a.group(4) or "")
                     for a in _META_ATTR.finditer(lm.group(2))}
            rel_tokens = set(attrs.get("rel", "").lower().split())
            if not (rel_tokens & _META_NAMES):
                continue
            href = attrs.get("href", "").strip()
            href_id = (_url_id(href) or "").lower() if href else ""
            if href and href.lower() not in _NULLISH:
                values.append(href)
            title = attrs.get("title", "").strip()
            if title and title.lower() not in _NULLISH:
                if (_has_refused_cf(title) or _has_non_ascii_letter(title) or not href_id
                        or ((normalise_licence_value(title) or title).strip().lower() != href_id
                            and (_name_id(title) or "").lower() != href_id)):
                    values.append(title)
            if lm.group(1).lower() == "a":
                close_m = _HTML_A_CLOSE.search(text, lm.end(), lm.end() + 250)
                if close_m is None:
                    soft.append(text[lm.end():lm.end() + 250])
                    values.append("html_link_cut")
                elif close_m.start() > lm.end():
                    raw_seg = text[lm.end():close_m.start()]
                    if "<!--" in raw_seg:
                        for c in _XML_COMMENT.findall(raw_seg):
                            c = (html.unescape(c) if "&" in c else c).strip()
                            if c:
                                values.append(c)
                        raw_seg = _XML_COMMENT.sub(" ", raw_seg)
                        if "<!--" in raw_seg:
                            values.append("xml_comment_unclosed")
                    raw_in = _XML_TAGS.sub(" ", raw_seg).strip()
                    inner = (html.unescape(raw_in) if "&" in raw_in else raw_in).strip()
                    if inner and inner.lower() not in _NULLISH:
                        if (_has_refused_cf(inner) or _has_non_ascii_letter(inner) or not href_id
                                or ((normalise_licence_value(inner) or inner).strip().lower() != href_id
                                    and (_name_id(inner) or "").lower() != href_id)):
                            values.append(inner)
        for rx in (_HTML_INLINE_KV, _HTML_BLOCK_KV):
            for hm in rx.finditer(text):
                raw = hm.group("val")
                cut_m = _HTML_BLOCK_CUT.search(raw)
                seg = raw[:cut_m.start()] if cut_m else raw
                if not cut_m and len(raw) == _KV_VALUE_MAX and hm.end() < len(text) and text[hm.end()] not in "\r\n":
                    bad.append("kv_value_cut")
                if "<!--" in seg:
                    for c in _XML_COMMENT.findall(seg):
                        c = (html.unescape(c) if "&" in c else c).strip()
                        if c:
                            values.append(c)
                    seg = _XML_COMMENT.sub(" ", seg)
                    if "<!--" in seg:
                        values.append("xml_comment_unclosed")
                val = _extract_html_markup_val(seg, soft)
                if val and val.lower() not in _NULLISH:
                    values.append(val)
        for cm_open in _HTML_CELL_OPEN.finditer(text):
            vtag = cm_open.group("vtag").lower()
            cl = _HTML_CELL_CLOSE[vtag].search(text, cm_open.end(), cm_open.end() + 600)
            if cl is None:
                soft.append(text[cm_open.end():cm_open.end() + 400])
                values.append("html_cell_cut")
                continue
            seg = text[cm_open.end():cl.start()]
            if "<!--" in seg:
                for c in _XML_COMMENT.findall(seg):
                    c = (html.unescape(c) if "&" in c else c).strip()
                    if c:
                        values.append(c)
                seg = _XML_COMMENT.sub(" ", seg)
                if "<!--" in seg:
                    values.append("xml_comment_unclosed")
            val = _extract_html_markup_val(seg, soft)
            if val and val.lower() not in _NULLISH:
                values.append(val)
        for mm in _MSBUILD_OPEN.finditer(text):
            tag = mm.group("tag").lower()
            attrs_s = mm.group("attrs") or ""
            for am in _XML_ATTR_ALL.finditer(attrs_s):
                ak = am.group("k").lower()
                av = (am.group("a") if am.group("a") is not None else am.group("b")).strip()
                if av and ak != "condition" and not (ak == "xmlns" or ak.startswith("xmlns:")):
                    av = html.unescape(av) if "&" in av else av
                    if tag == "packagelicensefile":
                        soft.append(av)
                        values.append("package_license_file")
                    else:
                        values.append(av)
            if attrs_s.rstrip().endswith("/"):
                continue
            cl = _MSBUILD_CLOSE[tag].search(text, mm.end(), mm.end() + _XML_READ_MAX)
            if cl is None:
                soft.append(text[mm.end():mm.end() + 400])
                values.append("msbuild_value_cut")
                continue
            raw_inner = text[mm.end():cl.start()]
            if "<!--" in raw_inner:
                for c in _XML_COMMENT.findall(raw_inner):
                    c = (html.unescape(c) if "&" in c else c).strip()
                    if c:
                        values.append(c)
                inner = _XML_COMMENT.sub("", raw_inner)
                if "<!--" in inner:
                    values.append("xml_comment_unclosed")
            else:
                inner = raw_inner
            inner = inner.replace("<![CDATA[", "").replace("]]>", "")
            if "<" in inner and ">" in inner:
                inner = _XML_TAGS.sub(" ", inner)
            val = (html.unescape(inner) if "&" in inner else inner).strip()
            if tag == "packagelicensefile":
                if val:
                    soft.append(val)
                    values.append("package_license_file")
            elif val:
                values.append(val)

    def _markdown_prose_values(self, text: str, values: list[str], soft: list[str], allow_h1: bool = True) -> None:
        """Markdown/prose ``## License`` (and Setext ``License\\n===``) sections plus ``licensed/released/distributed
        under X`` grant statements. Sections fail closed: unless the section body is empty, canonical MIT/Apache-2.0
        text, a classified permissive licence name, or a strict grant sentence naming a classified permissive licence
        (plus optional bare pointer), it quarantines (or drops on copyleft/restricted evidence)."""
        lines = text.split("\n")
        n_lines = len(lines)

        def clean_md(raw: str) -> str:
            def _rep_badge(mo: "re.Match[str]") -> str:
                alt, _img, url = mo.group(1).strip(), mo.group(2).strip(), mo.group(3).strip()
                if url and _url_id(url) is not None:
                    soft.append(url)
                if alt:
                    alt = re.sub(r"^licen[cs]e[ \t]*:[ \t]*", "", alt, flags=re.IGNORECASE).strip()
                return alt or url

            def _rep_link(mo: "re.Match[str]") -> str:
                lbl, url = mo.group(1).strip(), mo.group(2).strip()
                if url and _url_id(url) is not None:
                    soft.append(url)
                return lbl or url

            s = _MD_BADGE.sub(_rep_badge, raw)
            s = _MD_LINK.sub(_rep_link, s)
            if "<" in s and ">" in s:
                s = _XML_TAGS.sub(" ", s)
            s = s.replace("**", "").replace("__", "").replace("`", "")
            return html.unescape(s) if "&" in s else s

        def strip_grant_val(v: str) -> str:
            v = _MD_INLINE_POINTER.sub("", v.strip(" \t*_,;:")).strip(" \t*_,;:")
            v = _MD_GRANT_TRAIL.sub("", v).strip(" \t*_,;:")
            return v

        def fence_open(ln: str) -> Optional[tuple[str, int]]:
            fm = _MD_FENCE.match(ln)
            if fm is None:
                return None
            ticks, rest = fm.group(1), fm.group(2)
            if ticks[0] == "`" and "`" in rest:
                return None
            return ticks[0], len(ticks)

        def is_fence_close(ln: str, fence: tuple[str, int]) -> bool:
            ch, flen = fence
            fm = _MD_FENCE.match(ln)
            return fm is not None and fm.group(1)[0] == ch and len(fm.group(1)) >= flen and not fm.group(2).strip()

        def scan_section(sec_lines: list[str], truncated: bool) -> None:
            # Drop evidence first: bare copyleft tokens across all original section lines (including comments and ref-defs)
            full_raw = "\n".join(sec_lines)
            if full_raw.strip():
                for view in _nfkc_views(full_raw):
                    for rx in (_BARE_TOKEN, _BARE_TOKEN_CS):
                        for bm in rx.finditer(view):
                            if not self._line_is_compat(view, bm.start(), bm.end()):
                                soft.append(bm.group(0))
            # Strip trailing Markdown reference-link definitions (``[ref]: https://...``), keeping URLs for drop
            # evidence and failing closed if the section contains only reference-link definitions
            kept_lines: list[str] = []
            ref_defs: list[str] = []
            for raw_ln in sec_lines:
                rm = _MD_REF_DEF.match(raw_ln)
                if rm:
                    url = rm.group("url")
                    title = (rm.group("title") or "").strip()
                    ref_defs.append(url)
                    if title:
                        ref_defs.append(title)
                    if _url_id(url) is not None:
                        soft.append(url)
                    if (not title or (not _has_refused_cf(title) and not _has_non_ascii_letter(title)
                                      and not any(_XML_COMMENT_RESTRICT.search(v) for v in _nfkc_views(title)))):
                        continue
                kept_lines.append(raw_ln)
            sec_raw = "\n".join(kept_lines).strip()
            if "<!--" in sec_raw:
                for c in _XML_COMMENT.findall(sec_raw):
                    c = (html.unescape(c) if "&" in c else c).strip()
                    if c:
                        values.append(c)
                sec_raw = _XML_COMMENT.sub(" ", sec_raw).strip()
                if "<!--" in sec_raw:
                    values.append("xml_comment_unclosed")
            if not sec_raw:
                if truncated:
                    values.append("md_license_section_cut")
                elif ref_defs:
                    values.extend(ref_defs)
                return
            cleaned = clean_md(sec_raw).strip()
            if _has_refused_cf(sec_raw) or _has_non_ascii_letter(sec_raw) or _has_refused_cf(cleaned) or _has_non_ascii_letter(cleaned):
                values.append(cleaned[:200] or sec_raw[:200])
                return
            if truncated:
                values.append("md_license_section_cut")
                return
            # Check canonical standard text (with strict leading copyright/title lines) — NOT bare pointers alone
            norm_lines: list[str] = []
            for raw_ln in cleaned.split("\n"):
                raw_cf = _has_any_cf(raw_ln)
                ln = normalise_expression(raw_ln) if not raw_ln.isascii() else raw_ln
                ln = ln.strip()
                if not ln:
                    continue
                if not norm_lines and not raw_cf and (
                        _is_strict_copyright(ln) or _is_body_title(ln, set(_CANON_TEXTS))):
                    continue
                norm_lines.append(ln)
            if not norm_lines:
                values.append(cleaned[:200] or sec_raw[:200])
                return
            joined = " ".join(norm_lines)
            if len(joined) >= 40:
                got = _shingles(joined)
                if got:
                    for key, canon in _CANON_TEXTS.items():
                        ref = _CANON_SHINGLES.get(key)
                        if ref is None:
                            ref = _CANON_SHINGLES[key] = _shingles(canon)
                        if got <= ref and len(got) >= 0.9 * len(ref):
                            return
            cand = re.sub(r"^licen[cs]e[ \t]*:[ \t]*", "", joined, flags=re.IGNORECASE).strip(" \t.")
            if cand and self._value_reason(cand) is None:
                return
            gm = _MD_GRANT_SENT.match(joined)
            if gm:
                val = strip_grant_val(gm.group("val"))
                tail = (gm.group("tail") or "").strip()
                if val and self._value_reason(val) is None:
                    if not tail or _MD_TAIL_POINTER.fullmatch(tail) is not None:
                        return
                    values.append(tail[:200])
                    return
                if val:
                    values.append(val)
                    if tail:
                        soft.append(tail[:200])
                    return
            values.append(joined[:200])

        outer_fence: Optional[tuple[str, int]] = None
        idx = 0
        non_fence_chunks: list[str] = []
        while idx < n_lines:
            ln = lines[idx].rstrip("\r")
            if outer_fence is not None:
                if is_fence_close(ln, outer_fence):
                    outer_fence = None
                idx += 1
                continue
            fm = fence_open(ln)
            if fm is not None:
                outer_fence = fm
                idx += 1
                continue
            hm = _MD_LIC_HEADING.match(ln)
            is_heading = hm is not None and (allow_h1 or ln.lstrip().startswith("##"))
            is_setext = (not is_heading and _MD_SETEXT_LIC.match(ln) is not None
                         and idx + 1 < n_lines and _MD_SETEXT_UNDER.match(lines[idx + 1].rstrip("\r")) is not None)
            if is_heading or is_setext:
                idx += 2 if is_setext else 1
                sec_lines: list[str] = []
                chars = 0
                truncated = False
                sec_fence: Optional[tuple[str, int]] = None
                while idx < n_lines:
                    sln = lines[idx].rstrip("\r")
                    if sec_fence is not None:
                        if is_fence_close(sln, sec_fence):
                            sec_fence = None
                            idx += 1
                            continue
                    else:
                        sfm = fence_open(sln)
                        if sfm is not None:
                            sec_fence = sfm
                            idx += 1
                            continue
                        if _MD_ANY_HEADING.match(sln):
                            break
                        if (sln.strip() and idx + 1 < n_lines
                                and _MD_SETEXT_UNDER.match(lines[idx + 1].rstrip("\r")) is not None):
                            break
                    if len(sec_lines) >= _MD_SECTION_MAX_LINES or chars + len(sln) > _MD_SECTION_MAX_CHARS:
                        truncated = True
                        break
                    sec_lines.append(sln)
                    chars += len(sln) + 1
                    idx += 1
                if sec_fence is not None:
                    outer_fence = sec_fence
                scan_section(sec_lines, truncated)
                continue
            non_fence_chunks.append(ln)
            idx += 1
        prose = "\n".join(non_fence_chunks)
        for gm in _MD_PROSE_GRANT.finditer(prose):
            before = prose[max(0, gm.start() - 24):gm.start()]
            if _MD_NEG_BEFORE.search(before):
                continue
            raw_val = gm.group("val")
            line_start = gm.start() == 0 or prose[gm.start() - 1] == "\n" or (
                before.rstrip(" \t").endswith("\n") or (len(before) == gm.start() and before.strip() == ""))
            hard_grant = bool(gm.group("subj") or line_start)
            if "<!--" in raw_val:
                if "-->" not in raw_val[raw_val.rfind("<!--"):]:
                    cl_idx = prose.find("-->", gm.end(), gm.end() + 400)
                    if cl_idx >= 0:
                        raw_val = prose[gm.start("val"):cl_idx + 3]
                for c in _XML_COMMENT.findall(raw_val):
                    c = (html.unescape(c) if "&" in c else c).strip()
                    if c:
                        (values if hard_grant else soft).append(c)
                        for view in _nfkc_views(c):
                            for rx in (_BARE_TOKEN, _BARE_TOKEN_CS):
                                for bm in rx.finditer(view):
                                    if not self._line_is_compat(view, bm.start(), bm.end()):
                                        soft.append(bm.group(0))
                raw_val = _XML_COMMENT.sub(" ", raw_val)
                if "<!--" in raw_val and hard_grant:
                    values.append("xml_comment_unclosed")
            val = strip_grant_val(clean_md(raw_val))
            if not val or val.lower() in _NULLISH:
                continue
            if hard_grant:
                values.append(val)
            else:
                soft.append(val)

    def _kv_collect(self, text: str, lang: Optional[str]) -> tuple[list[str], list[str], list[str]]:
        """``(values, soft, bad)``: every licence value declared by a comment key, declaration, manifest field or XML
        element (``values``: each must classify), the values that are only drop evidence (``soft``: a url beside a licence
        name, a bare word after a key in code, a ``def f(license='x')`` default, a ``license: str`` annotation) and the
        reasons a declaration was found but not fully read (value cut by a cap, list or object not closed or of an unknown
        shape, text after the value, a JSON/YAML document that cannot be read). A non-empty ``bad`` quarantines the file
        unless a drop is found in what was read. ``\\uXXXX`` escapes are decoded first (``"\\u006cicense"`` is a key)."""
        values: list[str] = []
        soft: list[str] = []
        bad: list[str] = []
        label = (lang or "").strip().lower()
        is_yaml = label in ("yaml", "yml")
        dtext = _U_ESCAPE.sub(lambda mo: chr(int(mo.group(1), 16)), text) if "\\u" in text else text
        for m in _LICENSE_KV.finditer(text):
            raw = m.group("val")
            if is_yaml and raw.lstrip()[:1] in ("[", "{", "|", ">"):
                continue  # a YAML list / mapping / block scalar value: ``_yaml_values`` reads it
            if len(raw) == _KV_VALUE_MAX and m.end() < len(text) and text[m.end()] not in "\r\n":
                bad.append("kv_value_cut")  # the cap cut the line: the rest was never read
            val = _KV_TAIL.sub("", raw).strip(" \t*#/")
            if "<" in val and ">" in val:  # ``License: <a href="https://opensource.org/licenses/MIT">MIT</a>``
                val = _extract_html_kv(val, soft)
            if val.lower() in _NULLISH:
                continue
            if m.group("mark") is None and label in _CODE_LANGS and _KV_ANNOTATION.match(val):
                soft.append(val)
            else:
                values.append(val)
        if "@" in text:
            for m in _AT_LICENSE.finditer(text):
                val = _COMMENT_END.split(m.group("val"), 1)[0].strip(" \t*#/")
                if "<" in val and ">" in val:
                    val = _extract_html_kv(val, soft)
                if len(m.group("val")) == _KV_VALUE_MAX and m.end() < len(text) and text[m.end()] not in "\r\n":
                    bad.append("kv_value_cut")
                if val and val.lower() not in _NULLISH:
                    values.append(val)
        if label in _PROSE_LANGS or not label:
            for rx in _LICENSE_KV_PROSE:
                for m in rx.finditer(text):
                    raw = m.group("val")
                    if len(raw) == _KV_VALUE_MAX and m.end() < len(text) and text[m.end()] not in "\r\n":
                        bad.append("kv_value_cut")
                    val = _PROSE_CUT.split(raw, 1)[0].strip(" \t*_#/")
                    if val and val.lower() not in _NULLISH:
                        values.append(val)
            self._markdown_prose_values(text, values, soft, allow_h1=label in _PROSE_LANGS)
        if label in _CODE_LANGS or label in _NEW_LANGS or not label:
            banner_spans: Optional[tuple[list[int], list[int]]] = None
            for m in _BANNER_LICENSE.finditer(text):
                nl = text.rfind("\n", max(0, m.start() - 300), m.start())
                before = text[nl + 1:m.start()]
                bstrip = before.lstrip()
                in_comment = False
                if bstrip.startswith("/*"):
                    in_comment = "*/" not in bstrip[2:]
                elif bstrip.startswith("<!--"):
                    in_comment = "-->" not in bstrip[4:]
                elif bstrip.startswith(_COMMENT_LEAD) or (label == "assembly" and bstrip.startswith("@")):
                    in_comment = True
                if not in_comment:
                    for opener in ("//", "/*", "<!--"):
                        oidx = before.rfind(opener)
                        if oidx >= 0:
                            prefix = before[:oidx]
                            if prefix.count('"') % 2 == 0 and prefix.count("'") % 2 == 0:
                                if (opener != "/*" or "*/" not in before[oidx + 2:]) and (
                                        opener != "<!--" or "-->" not in before[oidx + 4:]):
                                    in_comment = True
                                    break
                if not in_comment:
                    if banner_spans is None:
                        canon = canonical_from_label(label) if label else None
                        if canon is None and label in _NEW_LANGS:
                            canon = label
                        if canon is not None and canon in _COMMENT_FAMILY:
                            raw_spans = comment_spans(canon, text, None)
                            if canon == "python":
                                raw_spans = [(a, b) for a, b in raw_spans if text[a:a + 1] == "#"]
                            elif canon == "html" and "/*" in text and "*/" in text:
                                css_spans = [
                                    sp for sp in _scan_comments(text, {"line": (), "block": (("/*", "*/"),), "quotes": ""})
                                    if sp[1] >= sp[0] + 4 and text[sp[1] - 2:sp[1]] == "*/"
                                ]
                                if css_spans:
                                    raw_spans = raw_spans + css_spans
                        elif not label or label in ("jsx", "tsx", "rs", "kts", "swift", "scala", "dart", "groovy", "gradle"):
                            raw_spans = _scan_comments(
                                text, {"line": ("//", "#"), "block": (("/*", "*/"), ("<!--", "-->")), "quotes": "\"'"}
                            )
                        elif label == "haskell":
                            raw_spans = _scan_comments(text, {"line": ("--",), "block": (("{-", "-}"),), "quotes": "\""})
                        else:
                            raw_spans = []
                        if len(raw_spans) > 1:
                            raw_spans.sort()
                            merged_spans: list[tuple[int, int]] = [raw_spans[0]]
                            for sa, sb in raw_spans[1:]:
                                if sa <= merged_spans[-1][1]:
                                    if sb > merged_spans[-1][1]:
                                        merged_spans[-1] = (merged_spans[-1][0], sb)
                                else:
                                    merged_spans.append((sa, sb))
                            raw_spans = merged_spans
                        banner_spans = ([sa for sa, _ in raw_spans], [sb for _, sb in raw_spans])
                    sp_starts, sp_ends = banner_spans
                    if sp_starts:
                        bi = bisect.bisect_right(sp_starts, m.start()) - 1
                        if bi >= 0 and m.start() < sp_ends[bi]:
                            in_comment = True
                if not in_comment:
                    continue
                raw = m.group("val")
                end_m = _COMMENT_END.search(raw)
                seg = raw[:end_m.start()] if end_m else raw
                if (not end_m and len(raw) == _KV_VALUE_MAX and m.end() < len(text)
                        and text[m.end()] not in "\r\n"):
                    bad.append("kv_value_cut")
                parts = _PROSE_CUT.split(seg, 1)
                val = parts[0].strip(" \t*#/")
                if m.group(0).startswith("(") and val.endswith(")") and val.count(")") > val.count("("):
                    val = val[:-1].strip(" \t*#/")
                if len(parts) == 2:
                    after_pipe = parts[1].strip(" \t*#/")
                    if after_pipe:
                        soft.append(after_pipe)
                        if (_has_refused_cf(after_pipe) or _has_non_ascii_letter(after_pipe)
                                or any(_XML_COMMENT_RESTRICT.search(v) for v in _nfkc_views(after_pipe))):
                            values.append(after_pipe)
                if "<" in val and ">" in val:
                    val = _extract_html_kv(val, soft)
                if val and val.lower() not in _NULLISH:
                    values.append(val)
        has_key = _LICENSE_KEY_ANY.search(dtext) is not None
        json_ok = False
        if label in ("json", "jsonc"):
            json_vals = self._json_values(text, bad, soft, has_key)
            json_ok = json_vals is not None
            if json_ok:
                values.extend(json_vals)
            elif has_key:
                bad.append("json_unreadable")
        decl_bad: list[str] = []
        reader = _DeclReader(dtext, label, decl_bad)
        for m in _TOML_LIC_TABLE.finditer(dtext):
            reader.table(m.end())
        declarative = label in _DECLARATIVE or (not label and _INI_SECTION.search(dtext) is not None)
        for m in _DECL_KEY.finditer(dtext):
            op = m.group("op")
            noop = op is None
            if noop:
                # ``set(LICENSE "GPL")`` (cmake, upper-case key) and ``license { name = 'GPL' }`` (gradle): no operator
                nxt = dtext[m.end():m.end() + 1]
                key_text = m.group(0).strip()
                if not (label in _NOOP_LANGS and (m.group("gap") or (label in _GRADLE_LANGS and nxt == "{"))
                        and not m.group("q") and not m.group("pl") and not m.group("sfx") and not m.group("lf")
                        and not m.group("dot") and nxt not in ("", "\n", "\r")
                        and (key_text.startswith("LICENSE") if label == "cmake" else
                             key_text == "license" and (nxt == "{" if label in _GRADLE_LANGS else nxt in "\"':a"))):
                    continue
            if m.group("dot") and label != "toml":
                continue  # ``license.text = ...`` / ``license.file = ...`` are TOML dotted keys; elsewhere attribute access
            if m.group("lf") and (label != "toml" or op != "="):
                continue  # Cargo ``license-file = "..."`` only (``license_files`` / ``license-files`` are not read)
            # a plural bare name (``LICENSES = ['MIT', 'GPL']``) is a licence picker in code, not a declaration; the
            # plural counts only as a quoted key (``"licenses": [...]``) or an attribute (``spec.licenses = [...]``)
            if m.group("pl") and not m.group("q") and (m.start() == 0 or dtext[m.start() - 1] != "."):
                continue
            spdx_tag_const = (
                m.group("sfx") is not None
                and m.group("sfx").lstrip("-_").lower() == "identifier"
                and dtext[max(0, m.start() - 5):m.start()].lower() == "spdx_"
                and dtext[m.end():m.end() + 48].lstrip(" \t\"'").lower().startswith("spdx-license-identifier")
            )
            lo = max(0, m.start() - 200)  # the text before the key on its line, at most 200 characters
            nl = dtext.rfind("\n", lo, m.start())
            before = dtext[nl + 1:m.start()] if nl >= 0 else dtext[lo:m.start()]
            at_line_start = nl >= 0 or lo == 0
            if noop and (before.lstrip().startswith(("#", "//", "*", "/*"))
                         or (label in ("ruby", "rb") and before.strip() != "")):
                continue  # a comment line, or ruby ``license`` not at the start of its line: not a declaration
            in_flow = before.rstrip(" \t\"'")[-1:] in ("{", ",")
            quoted = m.group("q") is not None or m.group("q1") is not None
            head = before[:-1] if quoted and before[-1:] in "\"'" else before  # without the key's own opening quote
            soft_site = (spdx_tag_const                                              # SPDX_LICENSE_IDENTIFIER tag name
                         or _SIGNATURE.search(before) is not None                    # def f(license='x')
                         or head.lstrip().startswith(_COMMENT_LEAD)                  # a comment line
                         or head.count('"') % 2 == 1 or head.count("'") % 2 == 1    # inside a string literal
                         or (label in _PROSE_LANGS and not quoted))                  # prose that names the key
            dot_field = re.sub(r"[^a-z]", "", m.group("dot").lower()) if m.group("dot") else ""
            if m.group("lf") or dot_field == "file":
                if not soft_site and op == "=" and _TOML_KEY_PREFIX.fullmatch(head) is not None:
                    bad.append("license_file_pointer")  # the licence is in another file: never read here, never admitted
                    reader.site(m.end(), op, True, False, in_flow, noop)  # still read RHS for copyleft drop evidence
                continue
            reader.site(m.end(), op, soft_site,
                        (declarative and not is_yaml and at_line_start and _BARE_LINE_PREFIX.fullmatch(before) is not None)
                        or (is_yaml and in_flow),
                        in_flow, noop)
        if json_ok:
            soft.extend(reader.hard)  # a parsed JSON document was read in full: the hand reader is only extra drop evidence
        else:
            values.extend(reader.hard)
            bad.extend(decl_bad)
        soft.extend(reader.soft)
        if not json_ok:  # a parsed JSON document was read in full; YAML key lines of it carry nothing more
            values.extend(self._yaml_values(dtext, bad, is_yaml, soft))
        if "<" in dtext:
            self._markup_values(dtext, values, soft, bad)
            xml_bad: list[str] = []
            values.extend(self._xml_values(dtext, xml_bad, soft))
            if label not in _CODE_LANGS:  # XML held in a string of code is read for drop evidence only
                bad.extend(xml_bad)
        return values, soft, bad

    def _value_reason(self, value: str) -> Optional[str]:
        """Policy reason of one declared value; a value that does not classify is read once more as a common licence
        name or url (``normalise_licence_value``) and the reading of that decides."""
        reason, _ids = self.policy.evaluate_file_expression(value)
        if reason == "unknown_spdx":
            norm = normalise_licence_value(value)
            if norm is not None:
                alt, _ids = self.policy.evaluate_file_expression(norm)
                if alt != "unknown_spdx":
                    return alt
        return reason

    def _kv_reason(self, text: str, lang: Optional[str] = None) -> tuple[Optional[tuple[str, str]], list[str]]:
        """``@license X`` / ``License: X`` comment keys and machine-readable declarations (JSON/YAML/TOML keys,
        ``license = ...`` assignments, XML elements): each value is classified through the policy (compatibility
        remarks skipped). Returns ``(drop, uncertain)``: ``drop`` is ``(reason, value)`` for the first copyleft or
        restricted value, ``uncertain`` the reasons a declaration was not fully read (see ``_kv_collect``). A value the
        policy cannot classify, even as a common name or url, quarantines (``unknown_value``); a file with no licence key
        at all is allowed."""
        values, soft, bad = self._kv_collect(text, lang)
        for value in dict.fromkeys(soft):
            if not value or _COMPAT.search(value):
                continue
            reason = self._value_reason(value)
            if reason in _DROP_REASONS:
                return (("copyleft_header" if reason == "copyleft_spdx" else reason), value[:80]), bad
        for value in dict.fromkeys(values):
            if not value or (_COMPAT.search(value) and not _has_non_ascii_letter(value) and not _has_refused_cf(value)):
                continue
            reason = self._value_reason(value)
            if reason in _DROP_REASONS:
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
        lead = leading_comment_block(text, lang=lang)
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
        allow = getattr(ctx.spec, "licence_allow", None)
        if allow is not None:  # per-source narrowing (never widening): applied after every global check above passed
            not_allowed = [i for i in ids if policy.classify_expression(i)[0] not in allow]
            if not_allowed:
                return self.drop("licence_not_allowed", ids=[i[:80] for i in not_allowed[:3]])
            if lab and lab not in allow:
                return self.drop("licence_not_allowed", label=lab)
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
