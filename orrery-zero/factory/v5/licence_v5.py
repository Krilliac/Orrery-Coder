"""v5 licence classes and string normaliser.

Separate from ``import_external/config/licence_policy.json`` on purpose: the shared v4 policy treats CC-BY-SA and
GFDL as ``copyleft`` (drop) and the v4 tests pin that. v5 adds the class ``share_alike_text`` (CC-BY-SA-*, GFDL) for
prose documents only; the same strings on *code* stay ``copyleft``. GPL-family and other copyleft stay drop for both.

Classes and decisions (``config/licence_policy_v5.json``):
  public_domain (CC0, PD, PDM, PDDL)        allow
  attribution (CC-BY, ODC-By)               allow, attribution kept (url/source_url and a source id required)
  permissive (MIT, Apache, BSD, ...)        allow, notice kept
  share_alike_text (CC-BY-SA, GFDL; prose)  allow, attribution kept (url/source_url and a source id required)
  copyleft (GPL family, MPL, ODbL, ... and share-alike strings on code)  drop
  restricted_nc_nd (any NC or ND)           drop
  unknown / empty                           quarantine

Compound strings are parsed as SPDX-style expressions: ``AND`` (also "," and ";") takes the most restrictive term,
``OR`` the least restrictive, ``WITH <exception>`` keeps the licence term only, parentheses group; an unbalanced
expression is ``unknown``. NC/ND count only as whole tokens (or as the ``cc-by-nc``/``cc-by-nd`` forms), never as a
substring of a word such as "and". Public domain needs a full-string match ("not public domain" is unknown).

Pure functions; the policy object is immutable after load.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, NamedTuple, Optional

CONFIG_DIR = Path(__file__).resolve().parent / "config"
SCHEMA = "orrery-licence-policy-v5"
NORMALIZER_VERSION = "2"

# least restrictive -> most restrictive
_ORDER = ["public_domain", "attribution", "permissive", "share_alike_text", "unknown", "copyleft", "restricted_nc_nd"]

_NON_ALNUM = re.compile(r"[^a-z0-9]")
_PD = re.compile(r"cc0\d*|cczero\d*|ccpdm\d*|pdm\d*|pddl\d*|pd|publicdomain(?:mark|dedication)?\d*|nocopyright|"
                 r"unlicense|ccpublicdomain(?:mark|dedication)?\d*|usgovernmentworks?|usgov")
_PERMISSIVE = re.compile(r"mit(?:license|0|x11)?|apache.*|bsd.*|isc|zlib|psf.*|python.*|bsl10|boost.*|wtfpl|0bsd|"
                         r"artistic2\d*|postgresql|ncsa")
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


class LicenceDecision(NamedTuple):
    cls: str
    decision: str  # allow | drop | quarantine
    attribution_required: bool
    canonical: str


def _classify_term(term: str, kind: str) -> str:
    s = term.lower()
    s = re.sub(r"\s+with\s+.*$", "", s)  # WITH <exception>: the exception does not change the class
    for rx, rep in _PHRASES:
        s = rx.sub(rep, s)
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
        if rem.startswith("sa"):
            return "share_alike_text" if kind == "text" else "copyleft"
        if re.fullmatch(r"[a-z]{0,2}", rem):
            return "attribution"
        return "unknown"
    if _GFDL.fullmatch(c):
        return "share_alike_text" if kind == "text" else "copyleft"
    if re.fullmatch(r"odcby\d*|openstreetmapodcby.*", c):
        return "attribution"
    if _PD.fullmatch(c):
        return "public_domain"
    if _PERMISSIVE.fullmatch(c):
        return "permissive"
    if _COPYLEFT.fullmatch(c):
        return "copyleft"
    return "unknown"


def _parse(raw: str, kind: str) -> str:
    s = _LATER.sub(" ", raw.lower()).replace(",", " and ").replace(";", " and ")
    toks = _TOKEN.findall(s)
    pos = 0

    def worst(a: str, b: str) -> str:
        return a if _ORDER.index(a) >= _ORDER.index(b) else b

    def best(a: str, b: str) -> str:
        return a if _ORDER.index(a) <= _ORDER.index(b) else b

    def term() -> Optional[str]:
        nonlocal pos
        words: list[str] = []
        while pos < len(toks) and toks[pos] not in ("(", ")", "and", "or"):
            words.append(toks[pos])
            pos += 1
        return _classify_term(" ".join(words), kind) if words else None

    def atom() -> str:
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

    def and_expr() -> str:
        v = atom()
        while pos < len(toks) and toks[pos] == "and":
            pos_inc()
            v = worst(v, atom())
        return v

    def pos_inc() -> None:
        nonlocal pos
        pos += 1

    def expr() -> str:
        v = and_expr()
        while pos < len(toks) and toks[pos] == "or":
            pos_inc()
            v = best(v, and_expr())
        return v

    out = expr()
    if pos != len(toks):
        raise ValueError("trailing tokens")
    return out


def normalize_licence(raw: Optional[str], kind: str = "text") -> str:
    """Map a licence string (HF card / Common Pile style) to a v5 class. ``kind`` is ``text`` or ``code``."""
    if kind not in ("text", "code"):
        raise ValueError("kind must be 'text' or 'code'")
    if not raw or not str(raw).strip():
        return "unknown"
    try:
        return _parse(str(raw), kind)
    except (ValueError, IndexError):
        return "unknown"


@dataclass(frozen=True)
class LicencePolicyV5:
    raw: Mapping[str, Any]

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "LicencePolicyV5":
        data = json.loads(Path(path or CONFIG_DIR / "licence_policy_v5.json").read_text(encoding="utf-8"))
        if data.get("schema") != SCHEMA:
            raise ValueError(f"unexpected licence policy schema {data.get('schema')!r}")
        return cls(data)

    def decide(self, raw: Optional[str], kind: str = "text") -> LicenceDecision:
        cls_ = normalize_licence(raw, kind)
        entry = self.raw["classes"][cls_]
        return LicenceDecision(cls_, entry["decision"], bool(entry["attribution_required"]), str(raw or "").strip())

    def required_groups(self, cls_: str) -> list[list[str]]:
        """Each group needs at least one of its fields present on the row."""
        return [list(g) for g in self.raw["classes"][cls_].get("require_groups", [])]

    def sha256(self) -> str:
        blob = json.dumps([NORMALIZER_VERSION, self.raw], sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()
