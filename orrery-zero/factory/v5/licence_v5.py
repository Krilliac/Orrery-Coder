"""v5 licence classes and string normaliser.

Separate from ``import_external/config/licence_policy.json`` on purpose: the shared v4 policy treats CC-BY-SA and
GFDL as ``copyleft`` (drop) and the v4 tests pin that. v5 adds the class ``share_alike_text`` (CC-BY-SA-*, GFDL) for
prose documents only; the same strings on *code* stay ``copyleft``. GPL-family and other copyleft stay drop for both.

Classes and decisions (``config/licence_policy_v5.json``):
  public_domain (CC0, PD, PDM, PDDL)        allow
  attribution (CC-BY, ODC-By)               allow, attribution kept (url/source_url and a source id required)
  permissive (the SPDX ids in ``permissive_ids``)  allow, notice kept
  share_alike_text (CC-BY-SA, GFDL; prose)  allow, attribution kept (url/source_url and a source id required)
  copyleft (GPL family, MPL, ODbL, ... and share-alike strings on code)  drop
  restricted_nc_nd (any NC or ND, "commercial", "no sale", Commons Clause)  drop
  unknown / empty                           quarantine

Parsing, in order:
  0. The string is percent-decoded, NFKC-normalised and stripped of format characters (zero-width spaces). A string
     that still contains a non-ASCII letter (a homoglyph such as Cyrillic "С") is ``unknown``.
  1. Known long names (``long_names`` in the JSON) are replaced by short ids before anything is split, so a name
     such as "Public Domain Dedication and License" is not cut at its "and".
  2. The string is parsed as an SPDX-style expression: ``AND`` (also "," and ";") takes the most restrictive class
     for the keep/drop decision and carries the obligations of EVERY term (the union of their classes, so "MIT AND
     CC-BY-4.0" needs the CC-BY attribution fields); ``OR`` elects the least restrictive alternative and carries only
     its obligations; parentheses group; an unbalanced expression is ``unknown``.
  3. Per term, before anything is stripped: "commercial", "no sale"/"not for sale", "Commons Clause" and "no
     derivatives" make the term ``restricted_nc_nd``. ``<licence> WITH <exception>`` keeps the licence class only
     when the exception is on the ``with_exceptions_allowed`` list (SPDX exceptions that add permissions); an
     exception carrying "nc", "nd", "sale" or "clause" is ``restricted_nc_nd``; any other exception is ``unknown``.
  4. A Creative Commons licence URL (creativecommons.org/licenses/<code>/<version>, /publicdomain/zero|mark; ``_``
     read as ``-``) is classified from the URL; any text around it that carries licence words (for example
     "Creative Commons - Attribution Share-Alike -", the Common Pile form, or a "?x=nc" query) is classified too and
     the more restrictive reading wins.
  5. Classes are anchored: permissive only for an exact SPDX id from ``permissive_ids`` (after the long-name step);
     CC-BY only as ``cc-by[-<version>]`` or ``cc-by-sa[-<version>]`` with nothing else (jurisdiction ports and IGO
     forms are ``unknown``); extra words make a term ``unknown``.
NC/ND count only as whole tokens (or as the ``cc-by-nc``/``cc-by-nd`` forms), never as a substring of a word such as
"and". Public domain needs a full-term match ("not public domain" is unknown).

Pure functions; the policy object and its derived rules are immutable after load and safe to share across threads.
"""
from __future__ import annotations

import functools
import hashlib
import json
import re
import unicodedata
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, NamedTuple, Optional

CONFIG_DIR = Path(__file__).resolve().parent / "config"
SCHEMA = "orrery-licence-policy-v5"
NORMALIZER_VERSION = "4"
KINDS = ("text", "code")

# least restrictive -> most restrictive
_ORDER = ["public_domain", "attribution", "permissive", "share_alike_text", "unknown", "copyleft", "restricted_nc_nd"]

_NON_ALNUM = re.compile(r"[^a-z0-9]")
_PD = re.compile(r"cc0\d*|cczero\d*|ccpdm\d*|pdm\d*|pddl\d*|pd|publicdomain(?:mark|dedication)?\d*|nocopyright|"
                 r"unlicense|ccpublicdomain(?:mark|dedication)?\d*|usgovernmentworks?|usgov")
_COPYLEFT = re.compile(r"(?:gnu)?[al]?gpl.*|gnu.*|mpl.*|epl.*|eupl.*|osl.*|cddl.*|cpl.*|rpl.*|sspl.*|odbl.*|"
                       r"odcodbl.*|cecill.*|copyleft.*")
_GFDL = re.compile(r"(?:gnu)?gfdl.*|gnufreedocumentation.*|fdl\d.*")
_LATER = re.compile(r"\b(?:or|and)\s+(?:any\s+)?(?:later|newer)(?:\s+version)?\b|-or-later\b|-only\b")
_PHRASES = [  # longhand -> the short forms the classifier knows
    (re.compile(r"creative\s*commons"), "cc"),
    (re.compile(r"non[\s-]?commercial"), "nc"),
    (re.compile(r"no[\s-]?deriv(?:ative)?s?|non[\s-]?derivative(?:s)?"), "nd"),
    (re.compile(r"share[\s-]?alike"), "sa"),
    (re.compile(r"attribution"), "by"),
    (re.compile(r"\b(?:international|unported|universal|license|licence|version|dedication)\b"), " "),
]
_TOKEN = re.compile(r"\(|\)|[^\s()]+")
_WITH = re.compile(r"\s+with\s+")
# Restrictive markers checked on the compact (alphanumeric-only) form of every term, before WITH is stripped.
_RESTRICT_COMPACT = ("commercial", "nosale", "notforsale", "commonsclause", "noderiv")
# Extra restrictive tokens inside a WITH exception ("clause" would also hit BSD-3-Clause, so only there).
_RESTRICT_EXC_TOKENS = frozenset({"nc", "nd", "sale", "clause"})
_CC_URL = re.compile(r"(?:https?://)?(?:www\.)?creativecommons\.org/(licenses|publicdomain)/([a-z0-9+_-]+)"
                     r"(?:/(\d+(?:\.\d+)?))?/?(?:(?:legalcode|deed)(?:\.[a-z]{2}(?:[-_][a-z]{2,4})?)?/?)?")
_URL_REST_SEP = re.compile(r"[\s\-‐-―:|/?=&#]+")


class LicenceDecision(NamedTuple):
    cls: str  # most restrictive class of the elected terms: decides keep/drop/quarantine
    decision: str  # allow | drop | quarantine
    attribution_required: bool  # the class or any obligation class requires attribution
    canonical: str  # the raw string, stripped
    elected: str = ""  # normalised elected term(s); for OR the alternative chosen
    obligations: tuple[str, ...] = ()  # classes of every elected term (AND carries all of them)


class LicenceParse(NamedTuple):
    cls: str
    elected: str
    obligations: tuple[str, ...]


class _Rules(NamedTuple):
    exceptions: frozenset[str]  # compact forms of allowed WITH exceptions
    permissive: frozenset[str]  # compact forms of permissive SPDX ids
    long_map: Mapping[str, str]  # normalised long name -> short id (read-only after construction)
    long_rx: Optional["re.Pattern[str]"]


def _compact(s: str) -> str:
    return _NON_ALNUM.sub("", s.lower())


def _rules_from(raw: Mapping[str, Any]) -> _Rules:
    exc = frozenset(_compact(x) for x in raw.get("with_exceptions_allowed", []))
    perm = frozenset(_compact(x) for x in raw.get("permissive_ids", []))
    long_map = {" ".join(k.lower().split()): str(v).lower() for k, v in raw.get("long_names", {}).items()}
    rx = None
    if long_map:
        alts = "|".join(re.escape(k) for k in sorted(long_map, key=len, reverse=True))
        rx = re.compile(r"(?<![a-z0-9])(?:" + alts + r")(?![a-z0-9])")
    return _Rules(exc, perm, long_map, rx)


@functools.lru_cache(maxsize=1)
def _default_rules() -> _Rules:
    return _rules_from(json.loads((CONFIG_DIR / "licence_policy_v5.json").read_text(encoding="utf-8")))


def _worst(a: str, b: str) -> str:
    return a if _ORDER.index(a) >= _ORDER.index(b) else b


def _cc_url_term(m: "re.Match[str]") -> str:
    kind, code, ver = m.group(1), m.group(2).replace("_", "-").strip("-"), m.group(3) or ""
    if kind == "publicdomain":
        return {"zero": "cc0", "mark": "pdm"}.get(code, "unknown-cc-url")
    return f"cc-{code}-{ver}" if ver else f"cc-{code}"


def _phrased(s: str) -> str:
    for rx, rep in _PHRASES:
        s = rx.sub(rep, s)
    return s


def _classify_term(term: str, kind: str, rules: _Rules) -> str:
    s = term.lower().strip()
    if any(m in _compact(s) for m in _RESTRICT_COMPACT):
        return "restricted_nc_nd"
    parts_with = _WITH.split(s, maxsplit=1)
    if len(parts_with) == 2:
        lic, exc = parts_with
        if _RESTRICT_EXC_TOKENS.intersection(x for x in re.split(r"[^a-z0-9]+", exc) if x):
            return "restricted_nc_nd"
        if _compact(exc) not in rules.exceptions:
            return "unknown"
        s = lic.strip()
    urls = list(_CC_URL.finditer(s))
    if urls:
        out = "public_domain"
        for m in urls:
            out = _worst(out, _classify_term(_cc_url_term(m), kind, rules))
        rest = _URL_REST_SEP.sub(" ", _CC_URL.sub(" ", s)).strip()
        if _compact(_phrased(rest)) not in ("", "cc"):  # text that carries licence words: the stricter reading wins
            out = _worst(out, _classify_term(rest, kind, rules))
        return out
    s = _phrased(s)
    parts = [x for x in re.split(r"[^a-z0-9]+", s) if x]
    c = _NON_ALNUM.sub("", s)
    if not c:
        return "unknown"
    if "nc" in parts or "nd" in parts:
        return "restricted_nc_nd"
    if c.startswith("ccby"):
        rem = re.sub(r"\d", "", c[4:])
        if re.match(r"(?:sa)?n[cd]", rem):
            return "restricted_nc_nd"
        if rem == "sa":
            return "share_alike_text" if kind == "text" else "copyleft"
        if rem == "":
            return "attribution"
        return "unknown"  # jurisdiction ports, IGO and anything else after cc-by
    if _GFDL.fullmatch(c):
        return "share_alike_text" if kind == "text" else "copyleft"
    if re.fullmatch(r"odcby\d*|openstreetmapodcby.*", c):
        return "attribution"
    if _PD.fullmatch(c):
        return "public_domain"
    if c in rules.permissive:
        return "permissive"
    if _COPYLEFT.fullmatch(c):
        return "copyleft"
    return "unknown"


def _prenormalise(raw: str) -> Optional[str]:
    """Percent-decode, NFKC, drop format characters. None when a non-ASCII letter remains (homoglyph risk)."""
    s = unicodedata.normalize("NFKC", urllib.parse.unquote(raw))
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Cf")
    if any(ch.isalpha() and ord(ch) > 0x7F for ch in s):
        return None
    return s


def _parse(raw: str, kind: str, rules: _Rules) -> LicenceParse:
    s = " ".join(raw.lower().split())
    if rules.long_rx is not None:
        s = rules.long_rx.sub(lambda m: rules.long_map[m.group(0)], s)
    s = _LATER.sub(" ", s).replace(",", " and ").replace(";", " and ")
    toks = _TOKEN.findall(s)
    pos = 0

    def term() -> Optional[LicenceParse]:
        nonlocal pos
        words: list[str] = []
        while pos < len(toks) and toks[pos] not in ("(", ")", "and", "or"):
            words.append(toks[pos])
            pos += 1
        if not words:
            return None
        t = " ".join(words)
        c = _classify_term(t, kind, rules)
        return LicenceParse(c, t, (c,))

    def atom() -> LicenceParse:
        nonlocal pos
        if pos < len(toks) and toks[pos] == "(":
            pos += 1
            v = expr()
            if pos >= len(toks) or toks[pos] != ")":
                raise ValueError("unbalanced")
            pos += 1
            return v
        v = term()
        if v is None:
            raise ValueError("empty term")
        return v

    def and_expr() -> LicenceParse:
        nonlocal pos
        v = atom()
        while pos < len(toks) and toks[pos] == "and":
            pos += 1
            b = atom()
            obligations = tuple(sorted(set(v.obligations) | set(b.obligations), key=_ORDER.index))
            v = LicenceParse(_worst(v.cls, b.cls), f"{v.elected} and {b.elected}", obligations)
        return v

    def expr() -> LicenceParse:
        nonlocal pos
        v = and_expr()
        while pos < len(toks) and toks[pos] == "or":
            pos += 1
            b = and_expr()
            if _ORDER.index(b.cls) < _ORDER.index(v.cls):
                v = b
        return v

    out = expr()
    if pos != len(toks):
        raise ValueError("trailing tokens")
    return out


def parse_licence(raw: Optional[str], kind: str = "text", *, rules: Optional[_Rules] = None) -> LicenceParse:
    """Class, elected term(s) and obligation classes of a licence string. ``kind`` is ``text`` or ``code``; ``rules``
    defaults to the shipped ``config/licence_policy_v5.json``."""
    if kind not in KINDS:
        raise ValueError("kind must be 'text' or 'code'")
    unknown = LicenceParse("unknown", "", ("unknown",))
    if not raw or not str(raw).strip():
        return unknown
    s = _prenormalise(str(raw))
    if s is None or not s.strip():
        return unknown
    try:
        return _parse(s, kind, rules if rules is not None else _default_rules())
    except (ValueError, IndexError):
        return unknown


def normalize_licence(raw: Optional[str], kind: str = "text") -> str:
    """Map a licence string (HF card / Common Pile style) to a v5 class. ``kind`` is ``text`` or ``code``."""
    return parse_licence(raw, kind).cls


@dataclass(frozen=True)
class LicencePolicyV5:
    raw: Mapping[str, Any]
    _rules: _Rules = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_rules", _rules_from(self.raw))

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "LicencePolicyV5":
        data = json.loads(Path(path or CONFIG_DIR / "licence_policy_v5.json").read_text(encoding="utf-8"))
        if data.get("schema") != SCHEMA:
            raise ValueError(f"unexpected licence policy schema {data.get('schema')!r}")
        return cls(data)

    def decide(self, raw: Optional[str], kind: str = "text") -> LicenceDecision:
        parsed = parse_licence(raw, kind, rules=self._rules)
        classes = self.raw["classes"]
        entry = classes[parsed.cls]
        attribution = bool(entry["attribution_required"]) or (entry["decision"] == "allow" and any(
            bool(classes[c]["attribution_required"]) for c in parsed.obligations))
        return LicenceDecision(parsed.cls, entry["decision"], attribution, str(raw or "").strip(), parsed.elected,
                               parsed.obligations)

    def required_groups(self, cls_: str) -> list[list[str]]:
        """Each group needs at least one of its fields present on the row."""
        return [list(g) for g in self.raw["classes"][cls_].get("require_groups", [])]

    def required_groups_for(self, d: LicenceDecision) -> list[list[str]]:
        """Union of the field groups of the decision's class and every obligation class (AND carries all terms)."""
        out: list[list[str]] = []
        for c in (d.cls, *d.obligations):
            for g in self.required_groups(c):
                if g not in out:
                    out.append(g)
        return out

    def sha256(self) -> str:
        blob = json.dumps([NORMALIZER_VERSION, self.raw], sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()
