"""v5 licence classes and string normaliser.

Separate from ``import_external/config/licence_policy.json`` on purpose: the shared v4 policy treats CC-BY-SA and
GFDL as ``copyleft`` (drop) and the v4 tests pin that. v5 adds the class ``share_alike_text`` (CC-BY-SA-*, GFDL) for
prose documents only; the same strings on *code* stay ``copyleft``. GPL-family and other copyleft stay drop for both.

Classes and decisions (``config/licence_policy_v5.json``):
  public_domain (CC0, PD, PDM, PDDL)        allow
  attribution (CC-BY, ODC-By)               allow, attribution kept
  permissive (MIT, Apache, BSD, ...)        allow, notice kept
  share_alike_text (CC-BY-SA, GFDL; prose)  allow, attribution fields required (quarantine if missing)
  copyleft (GPL family, MPL, ODbL, ... and share-alike strings on code)  drop
  restricted_nc_nd (any NC or ND)           drop
  unknown / empty                           quarantine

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
NORMALIZER_VERSION = "1"

_NON_ALNUM = re.compile(r"[^a-z0-9]")
_PD = re.compile(r"cc0\d*|cczero\d*|ccpdm\d*|pdm\d*|pddl\d*|publicdomain(?:mark)?\d*|pd|nocopyright|unlicense|"
                 r"ccpublicdomain(?:mark)?|usgovernmentworks?|usgov|worksofthe(?:us)?government")
_PERMISSIVE = re.compile(r"mit(?:license|0|x11)?|apache.*|bsd.*|isc|zlib|psf.*|python.*|bsl1?0?|wtfpl|0bsd|"
                         r"boost.*|artistic2\d*|postgresql|ncsa")
_COPYLEFT = re.compile(r"(?:gnu)?[al]?gpl.*|gnu.*|mpl.*|epl.*|eupl.*|osl.*|cddl.*|cpl.*|rpl.*|sspl.*|odbl.*|"
                       r"cecill.*|copyleft.*")
_GFDL = re.compile(r"(?:gnu)?gfdl.*|gnufreedocumentation.*|fdl\d.*")


class LicenceDecision(NamedTuple):
    cls: str
    decision: str  # allow | drop | quarantine
    attribution_required: bool
    canonical: str


def normalize_licence(raw: Optional[str], kind: str = "text") -> str:
    """Map a licence string (HF card / Common Pile style) to a v5 class. ``kind`` is ``text`` or ``code``."""
    if kind not in ("text", "code"):
        raise ValueError("kind must be 'text' or 'code'")
    if not raw or not str(raw).strip():
        return "unknown"
    s = str(raw).lower()
    c = _NON_ALNUM.sub("", s)
    if not c:
        return "unknown"
    if "noncommercial" in c or "noderiv" in c:
        return "restricted_nc_nd"
    if c.startswith("ccby"):
        rem = re.sub(r"\d", "", c[4:])
        if "nc" in rem or "nd" in rem:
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
    if _PD.fullmatch(c) or "publicdomain" in c:
        return "public_domain"
    if _PERMISSIVE.fullmatch(c):
        return "permissive"
    if _COPYLEFT.fullmatch(c):
        return "copyleft"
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

    def required_fields(self, cls_: str) -> list[str]:
        return list(self.raw["classes"][cls_].get("require_any_of", []))

    def sha256(self) -> str:
        blob = json.dumps([NORMALIZER_VERSION, self.raw], sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()
