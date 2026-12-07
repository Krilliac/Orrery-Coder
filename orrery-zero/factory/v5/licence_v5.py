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
     such as "Public Domain Dedication and License" is not cut at its "and". "or later" / "and later" / "or any
     later version" are glued to the term before them as ``-or-later`` (so the "or" is not read as OR).
  2. The string is parsed as an SPDX-style expression. "," and ";" are LIST separators with the lowest precedence:
     each listed item is parsed on its own (with its own AND/OR) and every item must be acceptable, so a list is an
     AND across the items ("GPL-3.0; MIT or Apache-2.0" is GPL-3.0 AND (MIT OR Apache-2.0), which drops). ``AND``
     takes the most restrictive class for the keep/drop decision and carries the obligations of EVERY term (the
     union of their classes, so "MIT AND CC-BY-4.0" needs the CC-BY attribution fields); ``OR`` elects the least
     restrictive alternative and carries only its obligations, but ONLY when EVERY alternative is a recognised
     licence id (a known SPDX id or CC URL, optionally with an allowed WITH exception, or a well-formed SPDX
     ``LicenseRef-`` reference) AND the class of EVERY alternative is admitted for the content kind (``_ADMITTED``:
     public_domain, attribution and permissive for ``code``; those plus share_alike_text for ``text``, since the
     owner allows share-alike text with attribution; the kind is known at parse time, so the set is applied in
     ``_parse`` and ``decide`` / ``ProseLicenceGate`` see the finished class). An OR with any other alternative (a
     copyleft id, a restricted id, an unknown ``LicenseRef-x``, free prose such as "Not licensed under GPL-3.0",
     "Unclear whether GPL-3.0", "Proprietary") never elects, so "MIT OR GPL-3.0" is copyleft: its class is the most
     restrictive class of its alternatives, at least ``unknown`` (quarantine, or drop when an alternative is
     copyleft or restricted). A ``LicenseRef-`` / ``DocumentRef-x:LicenseRef-`` reference (ScanCode's
     ``LicenseRef-scancode-`` included) is judged on the part after that prefix: one that names a copyleft family
     (GPL, LGPL, AGPL, MPL, EPL, EUPL, OSL, CDDL, CPL, RPL, SSPL, ODbL, CeCILL, "GNU General Public", ...) is
     ``copyleft``, whatever else it says, unless an NC/ND/no-AI marker makes it ``restricted_nc_nd`` first; any other
     reference is ``unknown``. Parentheses group (a parenthesised
     list is an AND); an unbalanced expression, or one nested deeper than 64 parentheses, is ``unknown``.
  3. Per term, before anything is stripped: "commercial", "no sale"/"not for sale", "Commons Clause" and "no
     derivatives" make the term ``restricted_nc_nd``. A term holding a control character (Unicode Cc other than
     whitespace) or starting or ending with ``*``, ``^`` or ``#`` can be at best ``unknown`` (the restrictive checks
     still drop it); edge whitespace and other punctuation fold away as separators. ``<licence> WITH <exception>``
     keeps the licence class only when the exception is on the ``with_exceptions_allowed`` list (SPDX exceptions
     that add permissions); an exception carrying "nc", "nd", "sale" or "clause" is ``restricted_nc_nd``; any other
     exception is ``unknown``. ``-only`` and ``-or-later`` are accepted only on GNU-family ids (GPL, LGPL, AGPL, any
     form, and versioned GFDL-1.1/1.2/1.3); on anything else ("MIT-only", "Apache-2.0-only", "MIT or later", bare
     "gfdl-only") the term is ``unknown``. The GFDL ``-invariants-only|-or-later`` endings are part of the id.
  4. ``term_aliases`` map a whole term to an id, compared on the separator-folded term (step 5) before any longhand
     phrase is rewritten, so "gfdl license" is not the tag "gfdl". Rule: separators fold, their presence does not:
     space, ``_`` and ``-`` are the same separator ("odc by", "odc_by" and "odc-by" are the tag), but a term without
     the separator ("odcby") or with a dot ("odc.by") is a different term and stays ``unknown``, just as "M.I.T." is
     not "MIT". The shipped aliases are the Hugging Face tags ``gfdl`` and ``odc-by``. Those tags name licence
     families, not versions; they are MAPPED to GFDL-1.3 and ODC-By-1.0 for classification (the newest version of
     each family, which carries the same class and obligations). The mapping is a classification choice, not a claim
     that the tag is that id. Aliases never match inside a longer term, so "gfdl proprietary" stays unknown.
  5. A Creative Commons licence URL (creativecommons.org/licenses/<code>/<version>, /publicdomain/zero/1.0 and
     /publicdomain/mark/1.0 only; ``_`` read as ``-``) is classified from the URL. The text around it, when it
     carries licence words (for example "Creative Commons - Attribution Share-Alike -", the Common Pile form, "MIT",
     or a "?x=nc" query), is classified on its own and combined with the URL exactly like AND: the most restrictive
     class decides and the obligations are the union, so "MIT <CC-BY URL>" needs the CC-BY attribution fields; an
     unknown surrounding text makes the term unknown (or stricter). Text that only restates the URL's licence ("CC
     BY 4.0 <CC-BY-4.0 URL>") changes nothing. A ``deed.xx`` / ``legalcode.xx`` suffix is accepted only for an ISO
     639-1 language code (optionally ``-``/``_`` and a region or script); ``nc``, ``nd`` and ``sa`` (also as the
     region) and any other code make the URL ``unknown``.
  6. Classes are anchored. Every allow class is a full match (``re.fullmatch``) on the term with runs of separators
     folded to one ``-`` (so "M.I.T." and "m i t" are not "mit"): permissive only for an exact id from
     ``permissive_ids`` (after the long-name step); CC-BY only as ``cc-by[-sa][-<version>]`` with a real version
     (1.0, 2.0, 2.5, 3.0, 4.0); GFDL only as the SPDX ids GFDL-1.1/1.2/1.3 with an optional ``-only``,
     ``-or-later``, ``-invariants-only|-or-later`` or ``-no-invariants-only|-or-later`` (or their exact long names
     from ``long_names``); ODC-By only as ``ODC-By-1.0`` (or its long name); public domain only as the listed forms
     with version 1.0 where one exists. Copyleft is a full match on versioned family ids and is checked BEFORE the
     permissive list, so no ``permissive_ids`` entry can make a GPL id permissive. Any extra word makes a term
     ``unknown``: jurisdiction ports, IGO forms, bare "GFDL" and bare "ODC-By" (other than the exact tags) included.
NC/ND count only as whole tokens (or as the ``cc-by-nc``/``cc-by-nd`` forms), never as a substring of a word such as
"and". The restrictive markers (step 3, NC/ND) are deliberately unanchored: matching more there only drops more.

``LicencePolicyV5`` refuses a policy whose ``schema`` or ``normalizer_version`` differs from this module, that has an
unknown key (top level, class names, class entries), or whose values are malformed: ``permissive_ids`` and
``with_exceptions_allowed`` must be lists of strings, ``long_names`` and ``term_aliases`` maps of strings,
``require_groups`` a list of non-empty lists of strings, and ``unknown`` must not be ``allow``. A ``permissive_ids``
entry that matches the copyleft patterns is refused. Every ``term_aliases`` key must be ``unknown`` with the aliases
off (an alias can only name a term the classifier does not know), must be the family part of its target (the folded
target starts with the folded key and "-") and must be on the ``_ALIAS_KEYS_ALLOWED`` list of unambiguous family keys
(gfdl, odc-by, apache: "bsl", "cdla", "cc" or "odc" each name families of different classes), and every target must
be an allowed GFDL or ODC-By id, a CC-BY attribution id, or a listed permissive id. Every ``long_names`` name is
classified with all long names off and with the other long names on, and a name carrying a share-alike, NC or ND
marker, a restrictive term ("commercial" in any form, Personal Use Only, Research Only) or a copyleft family name
(Mozilla, Eclipse, Affero, GNU or GPL as whole words, General Public, Lesser General Public, Server Side Public, EUPL,
Business Source, ODbL, CeCILL, OSL/Open Software, CDDL, RPL/Reciprocal Public, MS-RL, Sleepycat, Copyleft;
CDLA-Sharing and ShareAlike/BY-SA for share-alike) needs a target at least that restrictive (``_long_name_floor``).
A permissive licence named after a copyleft family ("Eclipse Distribution License") therefore cannot be a long name
without an explicit allow in this module. ``decide``
never raises for a licence string: any failure in parsing yields ``unknown`` (quarantine), so one bad string cannot
abort an ingest.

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
from types import MappingProxyType
from typing import Any, Callable, Iterable, Mapping, NamedTuple, Optional

CONFIG_DIR = Path(__file__).resolve().parent / "config"
SCHEMA = "orrery-licence-policy-v5"
NORMALIZER_VERSION = "9"
KINDS = ("text", "code")

# least restrictive -> most restrictive
_ORDER = ["public_domain", "attribution", "permissive", "share_alike_text", "unknown", "copyleft", "restricted_nc_nd"]
_IDX = {c: i for i, c in enumerate(_ORDER)}  # class -> rank, built once (no list scan per comparison)
CLASS_ORDER: tuple[str, ...] = tuple(_ORDER)  # public, read-only: least -> most restrictive
# ``decide`` keeps the decisions of this many distinct (string, kind) pairs per policy; longer strings are not kept.
DECIDE_CACHE_SIZE = 65536
DECIDE_CACHE_MAX_CHARS = 512


def worst_class(classes: Iterable[str]) -> str:
    """The most restrictive of ``classes`` (``CLASS_ORDER``); ValueError when empty, KeyError for an unknown class."""
    return max(classes, key=_IDX.__getitem__)


# Classes an OR may elect, per content kind (every alternative must be in the set). Share-alike text is allowed with
# attribution by owner policy; on code a share-alike string already classifies as copyleft.
_ADMITTED = {"code": frozenset({"public_domain", "attribution", "permissive"}),
             "text": frozenset({"public_domain", "attribution", "permissive", "share_alike_text"})}

# Format characters an expression may carry and lose silently (mirror of ``import_external.licence._CF_TOLERATED``:
# soft hyphen, ALM, zero-width space/non-joiner/joiner, bidi marks/embeddings/isolates, word joiner, BOM).
_CF_TOLERATED = frozenset({0x00AD, 0x061C, 0x200B, 0x200C, 0x200D, 0x200E, 0x200F, *range(0x202A, 0x202F), 0x2060,
                           *range(0x2066, 0x206A), 0xFEFF})
_MAX_DEPTH = 64  # parenthesis nesting limit of a licence expression (deeper is unknown)
_NON_ALNUM = re.compile(r"[^a-z0-9]")
_SEP_RUN = re.compile(r"[^a-z0-9.]+")
# Allow classes: full matches on the separator-folded form (``_folded``). No pattern ends in an open ``.*``.
_PD = re.compile(r"cc0(?:-1\.0)?|cc-?zero(?:-1\.0)?|(?:cc-?)?pdm(?:-1\.0)?|pddl(?:-1\.0)?|pd"
                 r"|(?:cc-?)?public-?domain(?:-?mark(?:-1\.0)?|-?dedication)?|no-?copyright|unlicense"
                 r"|us-?government-?works?|us-?gov")
_CCBY = re.compile(r"cc-?by(-?sa)?(?:-(1\.0|2\.0|2\.5|3\.0|4\.0))?")  # group(2): the version, when stated
# Exact ids of the public-domain forms that name one (full match on the folded form, inside ``_PD``); other public
# domain wording ("public domain", "pd", "no copyright", US government works) names no licence id.
_PD_IDS = ((re.compile(r"cc0(?:-1\.0)?|cc-?zero(?:-1\.0)?"), "CC0-1.0"),
           (re.compile(r"(?:cc-?)?pdm(?:-1\.0)?|(?:cc-?)?public-?domain-?mark(?:-1\.0)?"), "CC-PDM-1.0"),
           (re.compile(r"pddl(?:-1\.0)?"), "PDDL-1.0"),
           (re.compile(r"unlicense"), "Unlicense"))
_GFDL = re.compile(r"gfdl-1\.[123](?:-(?:no-)?invariants-(?:only|or-later))?")
_ODCBY = re.compile(r"odc-by-1\.0")
# Copyleft (drop): full match on the compact form, versioned family ids only.
_COPYLEFT = re.compile(r"(?:gnu)?[al]?gpl(?:v?[123][01]?)?|gnu(?:lesser|library|affero)?generalpublic(?:v?[123][01]?)?"
                       r"|mpl(?:v?[12][01]?)?(?:nocopyleftexception)?|epl(?:v?[12]0?)?|eupl(?:v?1[012]?)?"
                       r"|osl(?:v?[123][01]?)?|cddl(?:v?1[01]?)?|cpl(?:v?10?)?|rpl(?:v?1[15]?)?|sspl(?:v?10?)?"
                       r"|(?:odc)?odbl(?:v?10?)?|cecill(?:v?[12][01]?|b|c)?|copyleft")
# "or later" / "and later" / "or any later version": glued to the term before them as "-or-later" (step 1).
_LATER_WORDS = re.compile(r"\s+(?:or|and)\s+(?:any\s+)?(?:later|newer)(?:\s+version)?\b")
# "-only"/"-or-later" endings, except after "invariants", where they are part of the GFDL id (GFDL-1.3-invariants-only).
_LATER_SUFFIX = re.compile(r"(?<!invariants)-(?:or-later|only)\b")
# Ids that may carry "-only"/"-or-later" (compact form): the GPL family in any form (it drops anyway) and versioned
# GFDL only. GPL-2.0-only is GPL-2.0; "MIT-only" and bare "gfdl-only" are unknown.
_GNU_LATER = re.compile(r"(?:gnu)?[al]?gpl(?:v?[123][01]?)?|gnu(?:lesser|library|affero)?generalpublic(?:v?[123][01]?)?"
                        r"|gfdl1[123]")
_EDGE_BAD = "*^#"  # a term starting or ending with one of these is at best unknown (step 3)
_PHRASES = [  # longhand -> the short forms the classifier knows
    (re.compile(r"creative\s*commons"), "cc"),
    (re.compile(r"non[\s-]?commercial"), "nc"),
    (re.compile(r"no[\s-]?deriv(?:ative)?s?|non[\s-]?derivative(?:s)?"), "nd"),
    (re.compile(r"share[\s-]?alike"), "sa"),
    (re.compile(r"attribution"), "by"),
    (re.compile(r"\b(?:international|unported|universal|license|licence|version|dedication)\b"), " "),
]
_TOKEN = re.compile(r"\(|\)|[^\s()]+")
_CC_NCND = re.compile(r"cc-?by(?:-(?:sa|nc|nd)){1,3}(?:-(?:1\.0|2\.0|2\.5|3\.0|4\.0))?")
# An SPDX user-defined licence reference ("LicenseRef-Acme", "DocumentRef-x:LicenseRef-y"): well-formed SPDX syntax whose
# class stays ``unknown``. It is not free prose, so an OR with a recognised alternative is still never elected: its class is ``unknown``, which no kind admits, so an OR with it is at best ``unknown``.
_LICENSEREF = re.compile(r"(?:documentref-[a-z0-9.\-]+:)?licenseref-[a-z0-9.\-]+")
# The reference prefix read for a copyleft family (also when the reference is not well-formed SPDX, e.g. "_"): the part
# after it is judged. Same reading as ``import_external.licence.LicencePolicy.copyleft_family``.
_REF_HEAD = re.compile(r"(?:documentref-[^:\s]{0,128}:)?licenseref-(?:scancode-)?")
_REF_FAMILY_TOK = re.compile(r"(?:[al]?gpl|gnu|mpl|epl|eupl|osl|cddl|cpl|rpl|sspl|odbl|cecill[a-c]?|gfdl|sleepycat"
                             r"|copyleft|affero)(?:v?\d+[a-z]{0,6})?")
_LIST_SEP = ";"  # "," and ";" both become this token before tokenising
_WITH = re.compile(r"\s+with\s+")
# Restrictive markers checked on the compact (alphanumeric-only) form of every term, before WITH is stripped.
_RESTRICT_COMPACT = ("commercial", "nosale", "notforsale", "commonsclause", "noderiv", "noai", "notraining",
                     "aitraining")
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
_LIST_KEYS = ("permissive_ids", "with_exceptions_allowed")  # lists of strings
_MAP_KEYS = ("long_names", "term_aliases")  # maps of string to string
_DECISIONS = frozenset({"allow", "drop", "quarantine"})
_URL_REST_SEP = re.compile(r"[\s\-‐-―:|/?=&#]+")


class LicenceTerm(NamedTuple):
    """One licence the classifier read in an expression (immutable, safe to share). Every field comes from the same
    code path that decided the term's class (``_classify``), never from a second parse of the raw string.

    text: the term as the classifier read it (lower case; the licence part of "<licence> WITH <exception>"); for a
      CC URL, the URL text.
    cls: the class of this licence for the content kind.
    family: cc-by | cc-by-sa | gfdl | odc-by | public-domain | the folded permissive id; "" if not an allow class.
    licence_id: the exact canonical id ("CC-BY-SA-4.0", "GFDL-1.3-or-later", "ODC-By-1.0", "MIT"); "" for an alias
      tag, an unversioned cc-by / ccby or public-domain wording.
    exception: the allowed WITH exception as listed in the policy, or "".
    url: the canonical https form of the CC URL the term was read from (deed/legalcode/language dropped), or "".
    """
    text: str
    cls: str
    family: str = ""
    licence_id: str = ""
    exception: str = ""
    url: str = ""


class LicenceDecision(NamedTuple):
    cls: str  # most restrictive class of the elected terms: decides keep/drop/quarantine
    decision: str  # allow | drop | quarantine
    attribution_required: bool  # the class or any obligation class requires attribution
    canonical: str  # the raw string, stripped
    elected: str = ""  # normalised elected term(s); for OR the alternative chosen
    obligations: tuple[str, ...] = ()  # classes of every elected term (AND carries all of them)
    terms: tuple[LicenceTerm, ...] = ()  # the licences of the elected alternative, one per distinct licence


class LicenceParse(NamedTuple):
    cls: str
    elected: str
    obligations: tuple[str, ...]
    terms: tuple[LicenceTerm, ...] = ()


Classified = tuple[str, tuple[str, ...]]  # (class, obligation classes sorted by _ORDER)
Atoms = tuple[LicenceTerm, ...]  # the licences read in a term, in reading order


class _Rules(NamedTuple):
    exceptions: Mapping[str, str]  # separator-folded form -> id as listed, of allowed WITH exceptions (read-only)
    permissive: Mapping[str, str]  # separator-folded form -> id as listed, of permissive SPDX ids (read-only)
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
    # read-only views: the rules are shared (``_default_rules`` is cached) and must never change after construction
    exc = MappingProxyType({_folded(x): str(x) for x in raw.get("with_exceptions_allowed", [])})
    perm = MappingProxyType({_folded(x): str(x) for x in raw.get("permissive_ids", [])})
    long_map = MappingProxyType({" ".join(k.lower().split()): str(v).lower()
                                 for k, v in raw.get("long_names", {}).items()})
    rx = None
    if long_map:
        alts = "|".join(re.escape(k) for k in sorted(long_map, key=len, reverse=True))
        rx = re.compile(r"(?<![a-z0-9])(?:" + alts + r")(?![a-z0-9])")
    aliases = MappingProxyType({_folded(k): _folded(str(v)) for k, v in raw.get("term_aliases", {}).items()})
    return _Rules(exc, perm, long_map, rx, aliases)


@functools.lru_cache(maxsize=1)
def _default_rules() -> _Rules:
    return _rules_from(json.loads((CONFIG_DIR / "licence_policy_v5.json").read_text(encoding="utf-8")))


def _worst(a: str, b: str) -> str:
    return a if _IDX[a] >= _IDX[b] else b


def _one(c: str) -> Classified:
    return c, (c,)


def _and(a: Classified, b: Classified) -> Classified:
    """AND of two classified terms: the most restrictive class, the union of the obligations."""
    return _worst(a[0], b[0]), tuple(sorted(set(a[1]) | set(b[1]), key=_IDX.__getitem__))


def _bad_chars(s: str) -> bool:
    """A control character (Unicode Cc) anywhere, or ``*``/``^``/``#`` at either edge of the stripped term. Cc
    whitespace (tab, newline, ...) never reaches a term: ``_parse`` splits the string on whitespace first."""
    s = s.strip()
    return bool(s) and (s[0] in _EDGE_BAD or s[-1] in _EDGE_BAD
                        or any(unicodedata.category(ch) == "Cc" for ch in s))


def _cc_url_term(m: "re.Match[str]") -> Optional[str]:
    """The licence term a CC URL names, or None when the URL is not a known form (unknown public-domain tool, or a
    deed/legalcode suffix that is not an ISO 639-1 language)."""
    kind, code, ver = m.group(1), m.group(2).replace("_", "-").strip("-"), m.group(3) or ""
    lang, region = m.group(4), m.group(5)
    if lang is not None and (lang not in _ISO_639_1 or lang in _CC_SUFFIX_DENY):
        return None
    if region is not None and region in _CC_SUFFIX_DENY:
        return None
    if kind == "publicdomain":  # the CC0 and Public Domain Mark tools exist only as version 1.0
        return {"zero": "cc0", "mark": "pdm"}.get(code) if ver == "1.0" else None
    if code in ("zero", "mark"):  # the tools live under /publicdomain/ only: /licenses/zero is not a licence URL
        return None
    return f"cc-{code}-{ver}" if ver else f"cc-{code}"


def _phrased(s: str) -> str:
    for rx, rep in _PHRASES:
        s = rx.sub(rep, s)
    return s


def _cc_canonical_url(m: "re.Match[str]") -> str:
    """https://creativecommons.org/<licenses|publicdomain>/<code>/<version>/ for a recognised CC URL that states a
    version ("" otherwise). The deed/legalcode/language suffix, ``www.`` and the scheme of the original are dropped."""
    code, ver = m.group(2).replace("_", "-").strip("-"), m.group(3) or ""
    return f"https://creativecommons.org/{m.group(1)}/{code}/{ver}/" if ver else ""


def _distinct(terms: Atoms) -> Atoms:
    """Drop repeats of the same licence (same id or, without an id, the same text; same exception and class), keeping
    the first position and, of the copies, one that carries a URL. Pure; linear in the number of terms."""
    if len(terms) < 2:
        return terms
    out: dict[tuple[str, str, str], LicenceTerm] = {}
    for t in terms:
        key = (t.licence_id.lower() or t.text, t.exception, t.cls)
        if key not in out or (t.url and not out[key].url):
            out[key] = t
    return tuple(out.values())


def _classify_term(term: str, kind: str, rules: _Rules) -> Classified:
    """(class, obligations) of one term of an expression (steps 3 to 6 of the module docstring)."""
    return _classify(term, kind, rules)[0]


def _classify(term: str, kind: str, rules: _Rules) -> tuple[Classified, Atoms]:
    """``_classify_term`` plus the licences read in the term. One classifier: the class and the terms come from the
    same branch, so a term's id or URL can never disagree with the class that admitted it. Pure."""
    s = term.lower().strip()
    text = s
    later = exc_id = ""
    aliased = False

    def leaf(cls: str, family: str = "", licence_id: str = "") -> tuple[Classified, Atoms]:
        return _one(cls), (LicenceTerm(text, cls, family, "" if aliased else licence_id, exc_id),)

    if any(m in _compact(s) for m in _RESTRICT_COMPACT):
        return leaf("restricted_nc_nd")
    bad = _bad_chars(s)  # at best unknown; the restrictive checks below still drop
    parts_with = _WITH.split(s, maxsplit=1)
    if len(parts_with) == 2:
        lic, exc = parts_with
        if _RESTRICT_EXC_TOKENS.intersection(x for x in re.split(r"[^a-z0-9]+", exc) if x):
            return leaf("restricted_nc_nd")
        if _bad_chars(exc) or not exc.isascii() or _folded(exc) not in rules.exceptions:
            return leaf("unknown")
        exc_id = rules.exceptions[_folded(exc)]
        s = lic.strip()
        text = s  # the licence part; the exception is carried in its own field
        bad = bad or _bad_chars(s)
    later_found = _LATER_SUFFIX.findall(s)
    if later_found:
        later = later_found[0] if len(later_found) == 1 else ""  # two endings: neither is put in the id
        s = _LATER_SUFFIX.sub("", s)
        bad = bad or not _GNU_LATER.fullmatch(_compact(_phrased(s)))  # "-only"/"-or-later" on GNU ids only
    fs = _folded(s)
    aliased = fs in rules.aliases  # an alias names a family, not a version: no exact id
    s = rules.aliases.get(fs, s)  # whole-term aliases on the folded term, before any phrase rewriting
    urls = list(_CC_URL.finditer(s))
    if urls:
        out: Optional[Classified] = None
        atoms: list[LicenceTerm] = []
        for m in urls:
            url_term = _cc_url_term(m)
            if url_term is None:
                got, found = _one("unknown"), (LicenceTerm(m.group(0), "unknown"),)
            else:
                got, found = _classify(url_term, kind, rules)
                found = tuple(x._replace(text=m.group(0), url=_cc_canonical_url(m)) for x in found)
            out = got if out is None else _and(out, got)
            atoms.extend(found)
        if out is None:  # unreachable (urls is not empty); keeps the type exact without an assert
            return leaf("unknown")
        rest =_URL_REST_SEP.sub(" ", _CC_URL.sub(" ", s)).strip()
        if _compact(_phrased(rest)) not in ("", "cc"):  # surrounding licence text: combined with the URL like AND
            got, found = _classify(rest, kind, rules)
            out = _and(out, got)
            families = {x.family for x in atoms if x.family}
            # text naming only the family of a URL's licence, with no version or exception of its own, restates
            # that URL (its class is the URL's class, so the obligations are unchanged by leaving it out)
            atoms.extend(x for x in found if x.licence_id or x.exception or x.family not in families)
        if bad:
            out = _and(out, _one("unknown"))
            atoms.append(LicenceTerm(text, "unknown"))
        if exc_id:
            atoms = [x._replace(exception=exc_id) for x in atoms]
        return out, tuple(atoms)
    s = _phrased(s)
    parts = [x for x in re.split(r"[^a-z0-9]+", s) if x]
    c = _NON_ALNUM.sub("", s)
    if not c:
        return leaf("unknown")
    if "nc" in parts or "nd" in parts:
        return leaf("restricted_nc_nd")
    if c.startswith("ccby") and re.match(r"(?:sa)?n[cd]", re.sub(r"\d", "", c[4:])):
        return leaf("restricted_nc_nd")  # CC-BYNC, ccbyncnd, cc-by-sa-nc (prefix match on purpose: restrictive side)
    ref = _REF_HEAD.match(s)
    if ref is not None and _ref_names_copyleft(s[ref.end():]):
        return leaf("copyleft")  # a LicenseRef naming a copyleft family drops, never merely unknown
    if bad or not s.isascii():
        return leaf("unknown")  # control/edge characters, or a non-ASCII character left after NFKC
    f = _folded(s)
    m = _CCBY.fullmatch(f)
    if m:
        family = "cc-by-sa" if m.group(1) else "cc-by"
        licence_id = f"{family.upper()}-{m.group(2)}" if m.group(2) else ""
        if m.group(1):
            return leaf("share_alike_text" if kind == "text" else "copyleft", family, licence_id)
        return leaf("attribution", family, licence_id)
    if c.startswith("ccby"):
        return leaf("unknown")  # jurisdiction ports, IGO, unknown versions and anything else after cc-by
    if _GFDL.fullmatch(f):
        return leaf("share_alike_text" if kind == "text" else "copyleft", "gfdl", "GFDL-" + f[len("gfdl-"):] + later)
    if _ODCBY.fullmatch(f):
        return leaf("attribution", "odc-by", "ODC-By-1.0")
    if _PD.fullmatch(f):
        return leaf("public_domain", "public-domain", next((i for rx, i in _PD_IDS if rx.fullmatch(f)), ""))
    if _COPYLEFT.fullmatch(c):  # before the permissive list: no config can make a GPL id permissive
        return leaf("copyleft")
    if f in rules.permissive:
        return leaf("permissive", f, rules.permissive[f])
    return leaf("unknown")


def _ref_names_copyleft(stem: str) -> bool:
    """True when the part of a LicenseRef after its prefix names a copyleft family: a whole token that is a family id
    with an optional version ("gpl", "gpl3", "agplv3", "lgpl"), or a copyleft family name anywhere in the compact
    form ("gnugeneralpublic", "mozillapublic"). Restriction markers are checked by the caller first. Pure."""
    toks = [t for t in re.split(r"[^a-z0-9]+", stem) if t]
    if any(_REF_FAMILY_TOK.fullmatch(t) for t in toks):
        return True
    compact = _NON_ALNUM.sub("", stem)
    return any(m in compact for m in _LONG_COPYLEFT_COMPACT) or _COPYLEFT.fullmatch(compact) is not None


def _known_form(term: str, rules: _Rules) -> bool:
    """True when the term is nothing but a recognised licence id: an exact SPDX id of any class (CC-BY[-SA][-NC|-ND],
    GFDL, ODC-By, public-domain forms, the GPL/copyleft family, a listed permissive id), a CC licence URL, or one of
    those with an allowed ``WITH`` exception and ``-only``/``-or-later``. Free prose ("not licensed under gpl-3.0",
    "proprietary", "all rights reserved") and a restrictive marker inside prose ("not for commercial use") are not.
    ``OR`` may elect an alternative only when every alternative is of a known form."""
    s = term.lower().strip()
    if _LICENSEREF.fullmatch(s):
        return True
    parts_with = _WITH.split(s, maxsplit=1)
    if len(parts_with) == 2:
        s, exc = parts_with[0].strip(), parts_with[1]
        if not exc.isascii() or _bad_chars(exc) or _folded(exc) not in rules.exceptions:
            return False
    if _bad_chars(s) or not s.isascii():
        return False
    s = _LATER_SUFFIX.sub("", s)
    s = rules.aliases.get(_folded(s), s)
    m = _CC_URL.fullmatch(s)
    if m:
        return _cc_url_term(m) is not None
    s = _phrased(s)
    f = _folded(s)
    c = _NON_ALNUM.sub("", s)
    return bool(f and (_CCBY.fullmatch(f) or _CC_NCND.fullmatch(f) or _GFDL.fullmatch(f) or _ODCBY.fullmatch(f)
                       or _PD.fullmatch(f) or _COPYLEFT.fullmatch(c) or f in rules.permissive))


def _prenormalise(raw: str) -> Optional[str]:
    """Percent-decode, NFKC, drop format characters. None when a non-ASCII letter remains (homoglyph risk)."""
    decoded = urllib.parse.unquote(raw)
    s = unicodedata.normalize("NFKC", decoded)
    if not s.isascii() or not decoded.isascii():
        # same rule as ``import_external.licence.parse_spdx_expression``: only the soft separators of _CF_TOLERATED are
        # folded away; any other format character (tag characters, invisible operators) makes the string unknown
        for text in (decoded, s):
            if any(unicodedata.category(ch) == "Cf" and ord(ch) not in _CF_TOLERATED for ch in text):
                return None
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Cf")
    if any(ch.isalpha() and ord(ch) > 0x7F for ch in s):
        return None
    return s


def _parse(raw: str, kind: str, rules: _Rules) -> LicenceParse:
    s = " ".join(raw.lower().split())
    if rules.long_rx is not None:
        s = rules.long_rx.sub(lambda m: rules.long_map[m.group(0)], s)
    s = _LATER_WORDS.sub("-or-later", s).replace(",", f" {_LIST_SEP} ").replace(";", f" {_LIST_SEP} ")
    toks = _TOKEN.findall(s)
    pos = 0
    depth = 0
    Part = tuple[LicenceParse, bool]  # (parse, every term of it is a recognised licence id)

    def term() -> Optional[Part]:
        nonlocal pos
        words: list[str] = []
        while pos < len(toks) and toks[pos] not in ("(", ")", "and", "or", _LIST_SEP):
            words.append(toks[pos])
            pos += 1
        if not words:
            return None
        t = " ".join(words)
        (c, obligations), atoms = _classify(t, kind, rules)
        return LicenceParse(c, t, obligations, atoms), _known_form(t, rules) and (
            c != "unknown" or _LICENSEREF.fullmatch(t.lower()) is not None)

    def atom() -> Part:
        nonlocal pos, depth
        if pos < len(toks) and toks[pos] == "(":
            depth += 1
            if depth > _MAX_DEPTH:
                raise ValueError("nesting too deep")
            pos += 1
            v = listing()
            if pos >= len(toks) or toks[pos] != ")":
                raise ValueError("unbalanced")
            pos += 1
            depth -= 1
            return v
        v = term()
        if v is None:
            raise ValueError("empty term")
        return v

    def both(a: Part, b: Part, joiner: str) -> Part:
        c, obligations = _and((a[0].cls, a[0].obligations), (b[0].cls, b[0].obligations))
        return (LicenceParse(c, f"{a[0].elected} {joiner} {b[0].elected}", obligations, a[0].terms + b[0].terms),
                a[1] and b[1])

    def and_expr() -> Part:
        nonlocal pos
        v = atom()
        while pos < len(toks) and toks[pos] == "and":
            pos += 1
            v = both(v, atom(), "and")
        return v

    def or_expr() -> Part:
        nonlocal pos
        alts = [and_expr()]
        while pos < len(toks) and toks[pos] == "or":
            pos += 1
            alts.append(and_expr())
        if len(alts) == 1:
            return alts[0]
        admitted = _ADMITTED[kind]
        if all(known and p.cls in admitted for p, known in alts):  # every alternative is admitted for this kind
            best = alts[0]
            for alt in alts[1:]:
                if _IDX[alt[0].cls] < _IDX[best[0].cls]:
                    best = alt
            return best
        # an alternative that is not admitted (copyleft, restricted, unknown, prose): nothing is elected, the most
        # restrictive class (at least unknown) stands
        cls = "unknown"
        obl: set[str] = set()
        for p, _k in alts:
            cls = _worst(cls, p.cls)
            obl.update(p.obligations)
        return (LicenceParse(cls, " or ".join(p.elected for p, _k in alts), tuple(sorted(obl, key=_IDX.__getitem__)),
                             tuple(t for p, _k in alts for t in p.terms)), False)

    def listing() -> Part:
        nonlocal pos
        v = or_expr()
        while pos < len(toks) and toks[pos] == _LIST_SEP:  # every listed licence must be acceptable
            pos += 1
            v = both(v, or_expr(), "and")
        return v

    out = listing()[0]
    if pos != len(toks):
        raise ValueError("trailing tokens")
    return out._replace(terms=_distinct(out.terms))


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


def _is_str_seq(v: Any) -> bool:
    return isinstance(v, (list, tuple)) and all(isinstance(x, str) for x in v)


def _is_str_map(v: Any) -> bool:
    return isinstance(v, Mapping) and all(isinstance(k, str) and isinstance(x, str) for k, x in v.items())


# Alias keys (folded) that name exactly one licence family, every member of which has the same class: GFDL (every
# version share-alike), ODC-By (one version) and Apache (1.0, 1.1 and 2.0, all permissive). Any other key is refused:
# a prefix-style key is ambiguous between families of different classes ("cc": CC-BY or CC-BY-SA; "odc": ODC-By or
# ODbL; "bsl": Boost or Business Source; "cdla": CDLA-Permissive or CDLA-Sharing). Adding a key here is a code change.
_ALIAS_KEYS_ALLOWED = frozenset({"gfdl", "odc-by", "apache"})


def _validate_aliases(raw: Mapping[str, Any]) -> None:
    """Every alias key must be a term the classifier does not know (unknown with the aliases off; the content kind
    only ever turns share-alike into copyleft, so checking the text kind covers both), the family part of its target
    and on the ``_ALIAS_KEYS_ALLOWED`` list; every target must be an allowed GFDL or ODC-By id, a CC-BY attribution id
    or a listed permissive id. So an alias can never turn a known (copyleft, restricted, ...) term into an allowed one,
    never chain, never map an unrelated word ("proprietary") to a licence and never stand for an ambiguous family."""
    no_alias = _rules_from({**raw, "term_aliases": {}})
    for k, v in raw.get("term_aliases", {}).items():
        fk, fv = _folded(k), _folded(v)
        if not fk or not k.isascii():
            raise ValueError(f"licence policy term_aliases key {k!r} must be a non-empty ASCII term")
        if parse_licence(k, "text", rules=no_alias).cls != "unknown":
            raise ValueError(f"licence policy term_aliases key {k!r} is already classified without aliases")
        ccby = _CCBY.fullmatch(fv)
        if not (_GFDL.fullmatch(fv) or _ODCBY.fullmatch(fv) or (ccby and not ccby.group(1))
                or fv in no_alias.permissive):
            raise ValueError(f"licence policy term_aliases target {v!r} (for {k!r}) is not an allowed GFDL/ODC-By id, "
                             f"a CC-BY attribution id or a listed permissive id")
        if not fv.startswith(fk + "-"):
            raise ValueError(f"licence policy term_aliases key {k!r} is not the family part of its target {v!r}")
        if fk not in _ALIAS_KEYS_ALLOWED:
            raise ValueError(f"licence policy term_aliases key {k!r} is not on the allow list of unambiguous family "
                             f"keys {sorted(_ALIAS_KEYS_ALLOWED)}")


# Markers in a long name that fix the least restrictive class its target may have (checked on the compact form of the
# phrase-rewritten name, see ``_long_name_floor``). Share-alike: the target must be share-alike or stricter (on code
# that is copyleft or stricter, as the classifier already turns share-alike into copyleft there). NC/ND: restricted.
# Copyleft families: copyleft or stricter; "GNU" counts as share-alike only in a GNU Free Documentation name.
# Restrictive terms ("commercial" in any form, "Personal Use Only", "Research Only"): restricted.
# These markers only gate which ``long_names`` entries a policy may hold; they never classify a licence string, so
# adding one changes no classification (NORMALIZER_VERSION is unchanged).
# Known limit, by design: a permissive licence whose name holds a copyleft family word cannot be mapped through
# ``long_names``: "Eclipse Distribution License 1.0" -> BSD-3-Clause is refused, because "eclipse" is a copyleft
# marker (the Eclipse Public License). Supporting it needs an explicit allow in this module (a reviewed code change,
# like ``_ALIAS_KEYS_ALLOWED``), never a policy entry.
_LONG_SA_COMPACT = ("bysa", "cdlasharing", "agreementsharing", "gnufreedocumentation", "gnufdl")
_LONG_COPYLEFT_COMPACT = ("mozilla", "eclipse", "affero", "serversidepublic", "eupl", "europeanunionpublic",
                          "businesssource", "odbl", "opendatabase", "generalpublic", "lessergeneralpublic", "cecill",
                          "opensoftware", "commondevelopmentanddistribution", "reciprocalpublic",
                          "microsoftreciprocal", "sleepycat", "copyleft", "gnugpl", "gnulgpl", "gnuagpl",
                          "gnulesser", "gnugeneral", "lgpl", "agpl")
# Short copyleft ids and "GNU" count only as whole words (optionally followed by a version and "only", "orlater" or
# "plus": "GPLv3", "OSL-3.0", "GPLv2orlater"), so "Magnus Permissive License" holds no "gnu" and "Oslo" no "osl".
# "GNU" glued to an id is caught on the compact form instead: "gnugpl", "gnulgpl", "gnuagpl" (copyleft above) and
# "gnufdl" (share-alike above), so "XGNUGPL" and "GNUFDL" cannot escape the floor; likewise "gnulesser" /
# "gnugeneral" ("TheGNULesserGPL") and a glued "lgpl" / "agpl" ("XLGPLv3", "XAGPL").
_LONG_COPYLEFT_WORD = re.compile(
    r"(?<![a-z0-9])(gnu|[al]?gpl|osl|cddl|rpl|ms[\s_-]?rl|cecill)(?:v?\d[\d.]*)?(?:only|orlater|plus)?(?![a-z])")
_LONG_RESTRICT_COMPACT = ("commercial", "personaluse", "researchonly", "researchuseonly")


def _long_name_floor(name: str) -> Optional[str]:
    """The least restrictive class a long name's target may have, from the markers in the name, or None (no marker)."""
    phrased = _phrased(" ".join(name.lower().split()))
    tokens = {x for x in re.split(r"[^a-z0-9]+", phrased) if x}
    compact = _NON_ALNUM.sub("", phrased)
    if "nc" in tokens or "nd" in tokens or any(m in compact for m in _LONG_RESTRICT_COMPACT):
        return "restricted_nc_nd"
    words = [m.group(1) for m in _LONG_COPYLEFT_WORD.finditer(phrased)]
    gnu_extra = words.count("gnu") > compact.count("gnufreedocumentation")  # a "GNU" outside a GFDL name
    if gnu_extra or any(w != "gnu" for w in words) or any(m in compact for m in _LONG_COPYLEFT_COMPACT):
        return "copyleft"
    if "sa" in tokens or any(m in compact for m in _LONG_SA_COMPACT):
        return "share_alike_text"
    return None


def _validate_long_names(raw: Mapping[str, Any]) -> None:
    """Every long name must name a known id and must not turn a copyleft-pattern name into a non-copyleft id. Its name
    must not classify as anything but unknown or the class of its target, both with every long name off and with the
    OTHER long names on (aliases off, text and code kinds), so a name that contains another long name is held to that
    name's class. A name carrying a share-alike, NC or ND marker or a copyleft family name (``_long_name_floor``) must
    map to a target at least that restrictive, so "Mozilla Public License 2.0" can never map to MIT."""
    names = raw.get("long_names", {})
    bare = _rules_from({**raw, "long_names": {}, "term_aliases": {}})
    for k, v in names.items():
        others = _rules_from({**raw, "long_names": {o: t for o, t in names.items() if o != k}, "term_aliases": {}})
        floor = _long_name_floor(k)
        for kind in KINDS:
            target = parse_licence(v, kind, rules=bare).cls
            if target == "unknown":
                raise ValueError(f"licence policy long_names target {v!r} (for {k!r}) is not a known id")
            for rules in (bare, others):
                name = parse_licence(k, kind, rules=rules).cls
                if name == "copyleft" and target != "copyleft":
                    raise ValueError(f"licence policy long_names key {k!r} is a copyleft name mapped to the "
                                     f"non-copyleft id {v!r}")
                if name != "unknown" and name != target:
                    raise ValueError(f"licence policy long_names key {k!r} classifies as {name!r} but its target "
                                     f"{v!r} as {target!r}")
            if floor is not None and _ORDER.index(target) < _ORDER.index(floor):
                raise ValueError(f"licence policy long_names key {k!r} names a {floor} licence but its target {v!r} "
                                 f"classifies as {target!r}")


def _validate_policy(raw: Any) -> None:
    """Strict policy check (see the module docstring): schema, normalizer version, no unknown key anywhere, value
    types, every class present and well formed, safe aliases. Raises ValueError naming the offending key."""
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
    for key in _LIST_KEYS:
        if key in raw and not _is_str_seq(raw[key]):
            raise ValueError(f"licence policy key {key!r} must be a list of strings")
    for key in _MAP_KEYS:
        if key in raw and not _is_str_map(raw[key]):
            raise ValueError(f"licence policy key {key!r} must map strings to strings")
    for x in raw.get("permissive_ids", []):
        if _COPYLEFT.fullmatch(_compact(x)):
            raise ValueError(f"licence policy permissive_ids entry {x!r} is a copyleft id")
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
        groups = entry.get("require_groups", [])
        if not isinstance(groups, (list, tuple)) or not all(_is_str_seq(g) and g for g in groups):
            raise ValueError(f"licence policy class {name!r} require_groups must be a list of non-empty lists of "
                             f"strings")
    if classes["unknown"]["decision"] == "allow":
        raise ValueError("licence policy class 'unknown' must not have decision 'allow'")
    _validate_aliases(raw)
    _validate_long_names(raw)


@dataclass(frozen=True)
class LicencePolicyV5:
    """Immutable after construction (``raw`` must not be mutated by callers); validated on construction, so a direct
    ``LicencePolicyV5(raw)`` is held to the same rules as ``load``. Thread-safe to share.

    ``decide`` keeps a bounded per-policy cache (``DECIDE_CACHE_SIZE`` entries, ``functools.lru_cache``, which is
    thread-safe) of the decisions of plain ``str`` / ``None`` inputs up to ``DECIDE_CACHE_MAX_CHARS`` characters: the
    per-document hot path sees the same few labels again and again. A decision is an immutable tuple, so a cached one
    is safe to share; a parse that raised is never cached (it gives ``unknown`` and is recomputed next time)."""
    raw: Mapping[str, Any]
    _rules: _Rules = field(init=False, repr=False, compare=False)
    _cached: Callable[[Optional[str], str], LicenceDecision] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        _validate_policy(self.raw)
        object.__setattr__(self, "_rules", _rules_from(self.raw))
        object.__setattr__(self, "_cached", functools.lru_cache(maxsize=DECIDE_CACHE_SIZE)(self._decide_strict))

    def __reduce__(self) -> tuple[Any, ...]:
        # pickle / copy rebuild the policy (and a fresh cache) from ``raw``; the cache itself is never copied
        return (type(self), (self.raw,))

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "LicencePolicyV5":
        return cls(json.loads(Path(path or CONFIG_DIR / "licence_policy_v5.json").read_text(encoding="utf-8")))

    def decide(self, raw: Optional[str], kind: str = "text") -> LicenceDecision:
        """Decision for one licence string. ``kind`` must be ``text`` or ``code`` (ValueError otherwise: a caller bug).
        Never raises for the string itself: any failure while parsing it gives ``unknown`` (quarantine)."""
        if kind not in KINDS:
            raise ValueError("kind must be 'text' or 'code'")
        try:
            if raw is None or (type(raw) is str and len(raw) <= DECIDE_CACHE_MAX_CHARS):
                return self._cached(raw, kind)
            return self._decide_strict(raw, kind)
        except Exception:  # noqa: BLE001 - one bad string must not abort an ingest; it is quarantined instead
            return self._from_parse("", LicenceParse("unknown", "", ("unknown",)))

    def _decide_strict(self, raw: Optional[str], kind: str) -> LicenceDecision:
        """``decide`` without the cache and without the catch-all: an unexpected parser failure propagates (so the
        cache never keeps it)."""
        return self._from_parse(str(raw or "").strip(), parse_licence(raw, kind, rules=self._rules))

    def _from_parse(self, canonical: str, parsed: LicenceParse) -> LicenceDecision:
        classes = self.raw["classes"]
        entry = classes[parsed.cls]
        attribution = bool(entry["attribution_required"]) or (entry["decision"] == "allow" and any(
            bool(classes[c]["attribution_required"]) for c in parsed.obligations))
        return LicenceDecision(parsed.cls, entry["decision"], attribution, canonical, parsed.elected,
                               parsed.obligations, parsed.terms)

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
