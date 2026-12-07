"""v5 licence classes and string normaliser.

Separate from ``import_external/config/licence_policy.json`` on purpose: the shared v4 policy treats CC-BY-SA and
GFDL as ``copyleft`` (drop) and the v4 tests pin that. v5 adds the class ``share_alike_text`` (CC-BY-SA-*, GFDL) for
prose documents only; the same strings on *code* stay ``copyleft``. GPL-family and other copyleft stay drop for both.

Classes and decisions (``config/licence_policy_v5.json``):
  public_domain (CC0, PD, PDM, PDDL)        allow
  attribution (CC-BY, ODC-By-1.0)           allow, attribution kept (url/source_url and a source id required)
  permissive (the SPDX ids in ``permissive_ids``)  allow, notice kept
  share_alike_text (CC-BY-SA, GFDL-1.x; prose)  allow, attribution kept (url/source_url and a source id required)
  copyleft (GPL family, MPL, ODbL, ... and share-alike strings on code)  drop
  restricted_nc_nd (any NC or ND, "commercial", "no sale", Commons Clause)  drop
  unknown / empty                           quarantine

Parsing, in order:
  0. The string is percent-decoded, NFKC-normalised and stripped of format characters (zero-width spaces). A string
     that still contains a non-ASCII letter (a homoglyph such as Cyrillic "С") is ``unknown``; so is a term that still
     holds any other non-ASCII character once the restrictive checks of step 3 have run (a symbol inside "MIT", or
     "M" + combining acute U+0301 + "IT").
  1. Known long names (``long_names`` in the JSON) are replaced by short ids before anything is split, so a name
     such as "Public Domain Dedication and License" is not cut at its "and". ``term_aliases`` map a whole term,
     compared after separator folding, to an id (the Hugging Face tags ``gfdl`` -> GFDL-1.3 and ``odc-by`` ->
     ODC-By-1.0); unlike long names they never match inside a longer term, so "gfdl proprietary" stays unknown.
  2. The string is parsed as an SPDX-style expression: ``AND`` (also "," and ";") takes the most restrictive class
     for the keep/drop decision and carries the obligations of EVERY term (the union of their classes, so "MIT AND
     CC-BY-4.0" needs the CC-BY attribution fields); ``OR`` elects the least restrictive alternative and carries only
     its obligations; parentheses group; an unbalanced expression, or one nested deeper than 64 parentheses, is
     ``unknown``.
  3. Per term, before anything is stripped: "commercial", "no sale"/"not for sale", "Commons Clause" and "no
     derivatives" make the term ``restricted_nc_nd``. ``<licence> WITH <exception>`` keeps the licence class only
     when the exception is on the ``with_exceptions_allowed`` list (SPDX exceptions that add permissions); an
     exception carrying "nc", "nd", "sale" or "clause" is ``restricted_nc_nd``; any other exception is ``unknown``.
  4. A Creative Commons licence URL (creativecommons.org/licenses/<code>/<version>, /publicdomain/zero|mark; ``_``
     read as ``-``) is classified from the URL; any text around it that carries licence words (for example
     "Creative Commons - Attribution Share-Alike -", the Common Pile form, or a "?x=nc" query) is classified too and
     the more restrictive reading wins. A ``deed.xx`` / ``legalcode.xx`` suffix is accepted only for an ISO 639-1
     language code (optionally ``-``/``_`` and a region or script); ``nc``, ``nd`` and ``sa`` (also as the region) and
     any other code make the URL ``unknown``.
  5. Classes are anchored. Every allow class is a full match (``re.fullmatch``) on the term with runs of separators
     folded to one ``-`` (so "M.I.T." and "m i t" are not "mit"): permissive only for an exact id from
     ``permissive_ids`` (after the long-name step); CC-BY only as ``cc-by[-sa][-<version>]`` with a real version
     (1.0, 2.0, 2.5, 3.0, 4.0); GFDL only as the SPDX ids GFDL-1.1/1.2/1.3 with an optional ``-only``,
     ``-or-later``, ``-invariants-only|-or-later`` or ``-no-invariants-only|-or-later`` (or their exact long names
     from ``long_names``); ODC-By only as ``ODC-By-1.0`` (or its long name); public domain only as the listed forms
     with version 1.0 where one exists. Copyleft is a full match on versioned family ids. Any extra word makes a term
     ``unknown``: jurisdiction ports, IGO forms, bare "GFDL" and bare "ODC-By" included.
NC/ND count only as whole tokens (or as the ``cc-by-nc``/``cc-by-nd`` forms), never as a substring of a word such as
"and". The restrictive markers (step 3, NC/ND) are deliberately unanchored: matching more there only drops more.

``LicencePolicyV5`` refuses a policy whose ``schema`` or ``normalizer_version`` differs from this module, or that has
an unknown key (top level, class names, class entries). ``decide`` never raises for a licence string: any failure in
parsing yields ``unknown`` (quarantine), so one bad string cannot abort an ingest.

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
NORMALIZER_VERSION = "5"
KINDS = ("text", "code")

# least restrictive -> most restrictive
_ORDER = ["public_domain", "attribution", "permissive", "share_alike_text", "unknown", "copyleft", "restricted_nc_nd"]

_MAX_DEPTH = 64  # parenthesis nesting limit of a licence expression (deeper is unknown)
_NON_ALNUM = re.compile(r"[^a-z0-9]")
_SEP_RUN = re.compile(r"[^a-z0-9.]+")
# Allow classes: full matches on the separator-folded form (``_folded``). No pattern ends in an open ``.*``.
_PD = re.compile(r"cc0(?:-1\.0)?|cc-?zero(?:-1\.0)?|(?:cc-?)?pdm(?:-1\.0)?|pddl(?:-1\.0)?|pd"
                 r"|(?:cc-?)?public-?domain(?:-?mark(?:-1\.0)?|-?dedication)?|no-?copyright|unlicense"
                 r"|us-?government-?works?|us-?gov")
_CCBY = re.compile(r"cc-?by(-?sa)?(?:-(?:1\.0|2\.0|2\.5|3\.0|4\.0))?")
_GFDL = re.compile(r"gfdl-1\.[123](?:-(?:no-)?invariants-(?:only|or-later))?")
_ODCBY = re.compile(r"odc-by-1\.0")
# Copyleft (drop): full match on the compact form, versioned family ids only.
_COPYLEFT = re.compile(r"(?:gnu)?[al]?gpl(?:v?[123][01]?)?|gnu(?:lesser|library|affero)?generalpublic(?:v?[123][01]?)?"
                       r"|mpl(?:v?[12][01]?)?(?:nocopyleftexception)?|epl(?:v?[12]0?)?|eupl(?:v?1[012]?)?"
                       r"|osl(?:v?[123][01]?)?|cddl(?:v?1[01]?)?|cpl(?:v?10?)?|rpl(?:v?1[15]?)?|sspl(?:v?10?)?"
                       r"|(?:odc)?odbl(?:v?10?)?|cecill(?:v?[12][01]?|b|c)?|copyleft")
# "-only"/"-or-later" are dropped (GPL-2.0-only is GPL-2.0), except after "invariants", where they are part of the
# GFDL id (GFDL-1.3-invariants-only).
_LATER = re.compile(r"\b(?:or|and)\s+(?:any\s+)?(?:later|newer)(?:\s+version)?\b"
                    r"|(?<!invariants)-or-later\b|(?<!invariants)-only\b")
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
                     r"(?:/(\d+(?:\.\d+)?))?/?(?:(?:legalcode|deed)(?:\.([a-z]{2})(?:[-_]([a-z]{2,4}))?)?/?)?")
# ISO 639-1 codes (all 183 two-letter codes of the Library of Congress ISO 639-2 table, fetched 2026-12-06).
_ISO_639_1 = frozenset(
    "aa ab ae af ak am an ar as av ay az ba be bg bi bm bn bo br bs ca ce ch co cr cs cu cv cy da de dv dz ee el en "
    "eo es et eu fa ff fi fj fo fr fy ga gd gl gn gu gv ha he hi ho hr ht hu hy hz ia id ie ig ii ik io is it iu ja jv "
    "ka kg ki kj kk kl km kn ko kr ks ku kv kw ky la lb lg li ln lo lt lu lv mg mh mi mk ml mn mr ms mt my na nb nd ne "
    "ng nl nn no nr nv ny oc oj om or os pa pi pl ps pt qu rm rn ro ru rw sa sc sd se sg si sk sl sm sn so sq sr ss st "
    "su sv sw ta te tg th ti tk tl tn to tr ts tt tw ty ug uk ur uz ve vi vo wa wo xh yi yo za zh zu".split())
# Deed/legalcode suffixes read as licence elements, never as a language (nd and sa are also ISO 639-1 codes).
_CC_SUFFIX_DENY = frozenset({"nc", "nd", "sa"})
_POLICY_KEYS = frozenset({"classes", "long_names", "normalizer_version", "permissive_ids", "schema", "term_aliases",
                          "with_exceptions_allowed"})
_CLASS_KEYS = frozenset({"attribution_required", "decision", "require_groups"})
_DECISIONS = frozenset({"allow", "drop", "quarantine"})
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
    exceptions: frozenset[str]  # separator-folded forms of allowed WITH exceptions
    permissive: frozenset[str]  # separator-folded forms of permissive SPDX ids
    long_map: Mapping[str, str]  # normalised long name -> short id (read-only after construction)
    long_rx: Optional["re.Pattern[str]"]
    aliases: Mapping[str, str]  # folded whole term -> folded id (exact match only; read-only after construction)


def _compact(s: str) -> str:
    return _NON_ALNUM.sub("", s.lower())


def _folded(s: str) -> str:
    """Lower case, every run of characters other than [a-z0-9.] folded to one ``-``, edge ``-``/``.`` stripped.
    Letters stay apart ("m i t" -> "m-i-t", "M.I.T." -> "m.i.t"), so only real ids match."""
    return _SEP_RUN.sub("-", s.lower()).strip("-.")


def _rules_from(raw: Mapping[str, Any]) -> _Rules:
    exc = frozenset(_folded(x) for x in raw.get("with_exceptions_allowed", []))
    perm = frozenset(_folded(x) for x in raw.get("permissive_ids", []))
    long_map = {" ".join(k.lower().split()): str(v).lower() for k, v in raw.get("long_names", {}).items()}
    rx = None
    if long_map:
        alts = "|".join(re.escape(k) for k in sorted(long_map, key=len, reverse=True))
        rx = re.compile(r"(?<![a-z0-9])(?:" + alts + r")(?![a-z0-9])")
    aliases = {_folded(k): _folded(str(v)) for k, v in raw.get("term_aliases", {}).items()}
    return _Rules(exc, perm, long_map, rx, aliases)


@functools.lru_cache(maxsize=1)
def _default_rules() -> _Rules:
    return _rules_from(json.loads((CONFIG_DIR / "licence_policy_v5.json").read_text(encoding="utf-8")))


def _worst(a: str, b: str) -> str:
    return a if _ORDER.index(a) >= _ORDER.index(b) else b


def _cc_url_term(m: "re.Match[str]") -> Optional[str]:
    """The licence term a CC URL names, or None when the URL is not a known form (unknown public-domain tool, or a
    deed/legalcode suffix that is not an ISO 639-1 language)."""
    kind, code, ver = m.group(1), m.group(2).replace("_", "-").strip("-"), m.group(3) or ""
    lang, region = m.group(4), m.group(5)
    if lang is not None and (lang not in _ISO_639_1 or lang in _CC_SUFFIX_DENY):
        return None
    if region is not None and region in _CC_SUFFIX_DENY:
        return None
    if kind == "publicdomain":
        return {"zero": "cc0", "mark": "pdm"}.get(code)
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
        if not exc.isascii() or _folded(exc) not in rules.exceptions:
            return "unknown"
        s = lic.strip()
    urls = list(_CC_URL.finditer(s))
    if urls:
        out = "public_domain"
        for m in urls:
            url_term = _cc_url_term(m)
            out = _worst(out, "unknown" if url_term is None else _classify_term(url_term, kind, rules))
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
    if c.startswith("ccby") and re.match(r"(?:sa)?n[cd]", re.sub(r"\d", "", c[4:])):
        return "restricted_nc_nd"  # CC-BYNC, ccbyncnd, cc-by-sa-nc (prefix match on purpose: restrictive side)
    if not s.isascii():
        return "unknown"  # a non-ASCII character left after NFKC (combining mark, symbol, Unicode dash)
    f = _folded(s)
    f = rules.aliases.get(f, f)  # exact whole-term aliases (Hugging Face tags such as "gfdl"); never a substring
    m = _CCBY.fullmatch(f)
    if m:
        if m.group(1):
            return "share_alike_text" if kind == "text" else "copyleft"
        return "attribution"
    if c.startswith("ccby"):
        return "unknown"  # jurisdiction ports, IGO, unknown versions and anything else after cc-by
    if _GFDL.fullmatch(f):
        return "share_alike_text" if kind == "text" else "copyleft"
    if _ODCBY.fullmatch(f):
        return "attribution"
    if _PD.fullmatch(f):
        return "public_domain"
    if f in rules.permissive:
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
    depth = 0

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
        nonlocal pos, depth
        if pos < len(toks) and toks[pos] == "(":
            depth += 1
            if depth > _MAX_DEPTH:
                raise ValueError("nesting too deep")
            pos += 1
            v = expr()
            if pos >= len(toks) or toks[pos] != ")":
                raise ValueError("unbalanced")
            pos += 1
            depth -= 1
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
    except (ValueError, IndexError, RecursionError):  # malformed or too deeply nested: unknown, never an exception
        return unknown


def normalize_licence(raw: Optional[str], kind: str = "text") -> str:
    """Map a licence string (HF card / Common Pile style) to a v5 class. ``kind`` is ``text`` or ``code``."""
    return parse_licence(raw, kind).cls


def _validate_policy(raw: Any) -> None:
    """Strict policy check: schema, normalizer version, no unknown key anywhere, every class present and well formed.
    Raises ValueError naming the offending key."""
    if not isinstance(raw, Mapping):
        raise ValueError("licence policy must be a JSON object")
    for k in raw:
        if k not in _POLICY_KEYS:
            raise ValueError(f"unknown licence policy key {k!r}")
    if raw.get("schema") != SCHEMA:
        raise ValueError(f"unexpected licence policy schema {raw.get('schema')!r}")
    if raw.get("normalizer_version") != NORMALIZER_VERSION:
        raise ValueError(f"licence policy normalizer_version {raw.get('normalizer_version')!r} does not match "
                         f"NORMALIZER_VERSION {NORMALIZER_VERSION!r}")
    classes = raw.get("classes")
    if not isinstance(classes, Mapping):
        raise ValueError("licence policy key 'classes' must be an object")
    aliases = raw.get("term_aliases", {})
    if not isinstance(aliases, Mapping) or not all(isinstance(k, str) and isinstance(v, str)
                                                     for k, v in aliases.items()):
        raise ValueError("licence policy key 'term_aliases' must map strings to strings")
    for name in classes:
        if name not in _ORDER:
            raise ValueError(f"unknown licence policy class {name!r}")
    for name in _ORDER:
        entry = classes.get(name)
        if not isinstance(entry, Mapping):
            raise ValueError(f"licence policy class {name!r} is missing")
        for k in entry:
            if k not in _CLASS_KEYS:
                raise ValueError(f"unknown key {k!r} in licence policy class {name!r}")
        if entry.get("decision") not in _DECISIONS:
            raise ValueError(f"licence policy class {name!r} has decision {entry.get('decision')!r}")
        if "attribution_required" not in entry:
            raise ValueError(f"licence policy class {name!r} lacks 'attribution_required'")


@dataclass(frozen=True)
class LicencePolicyV5:
    """Immutable after construction (``raw`` must not be mutated by callers); validated on construction, so a direct
    ``LicencePolicyV5(raw)`` is held to the same rules as ``load``. Thread-safe to share."""
    raw: Mapping[str, Any]
    _rules: _Rules = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        _validate_policy(self.raw)
        object.__setattr__(self, "_rules", _rules_from(self.raw))

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "LicencePolicyV5":
        return cls(json.loads(Path(path or CONFIG_DIR / "licence_policy_v5.json").read_text(encoding="utf-8")))

    def decide(self, raw: Optional[str], kind: str = "text") -> LicenceDecision:
        """Decision for one licence string. ``kind`` must be ``text`` or ``code`` (ValueError otherwise: a caller bug).
        Never raises for the string itself: any failure while parsing it gives ``unknown`` (quarantine)."""
        if kind not in KINDS:
            raise ValueError("kind must be 'text' or 'code'")
        try:
            canonical = str(raw or "").strip()
            parsed = parse_licence(raw, kind, rules=self._rules)
        except Exception:  # noqa: BLE001 - one bad string must not abort an ingest; it is quarantined instead
            canonical, parsed = "", LicenceParse("unknown", "", ("unknown",))
        classes = self.raw["classes"]
        entry = classes[parsed.cls]
        attribution = bool(entry["attribution_required"]) or (entry["decision"] == "allow" and any(
            bool(classes[c]["attribution_required"]) for c in parsed.obligations))
        return LicenceDecision(parsed.cls, entry["decision"], attribution, canonical, parsed.elected,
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
