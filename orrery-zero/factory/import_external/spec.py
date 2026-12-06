"""Source specifications and the dataset-level preflight (``load_source``)."""
from __future__ import annotations

import enum
import json
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping, Optional

from . import reuse
from .licence import LicencePolicy, NoTrainingScanner, SourceBlocked

CONFIG_DIR = Path(__file__).resolve().parent / "config"
_HEX40 = re.compile(r"[0-9a-f]{40}\Z")


class SpecError(ValueError):
    """Malformed or incomplete spec; maps to exit code 2."""


class Family(str, enum.Enum):
    HUMAN_MODEL_SELECTED = "human_model_selected"
    HUMAN_CURATED = "human_curated"
    MODEL_GENERATED = "model_generated"
    SFT = "sft"


class ProvenanceClass(str, enum.Enum):
    HUMAN = "human"
    HUMAN_MODEL_SELECTED = "human_model_selected"
    MODEL_GENERATED = "model_generated"
    TRAJECTORY = "trajectory"


@dataclass(frozen=True)
class DatePolicy:
    cutoff: date
    mode: Literal["require_provable", "report_only"] = "require_provable"


@dataclass(frozen=True)
class SourceSpec:
    name: str
    family: Family
    provenance: ProvenanceClass
    selector: Optional[str]
    generator: str
    dataset_id: str
    revision: str
    dataset_licence: str
    licence_url: str
    attribution_text: str
    languages: frozenset[str]
    excluded_configs: frozenset[str]
    date_policy: DatePolicy
    exercise_profile: Literal["drop", "cap_not_drop"]
    parse_overrides: Mapping[str, str]
    priority: int
    expected_zero_gates: frozenset[str]
    dataset_licence_class: str = "attribution"
    title: str = ""
    author: str = ""
    dataset_terms_text: str = ""
    unverified_fields: tuple[str, ...] = ()
    pointer_source: bool = False

    @property
    def model_generated(self) -> bool:
        return self.family in (Family.MODEL_GENERATED, Family.SFT) or self.provenance in (
            ProvenanceClass.MODEL_GENERATED, ProvenanceClass.TRAJECTORY)

    @property
    def notice_all_rows(self) -> bool:
        return self.dataset_licence_class == "attribution"


def _as_date(v: Any) -> date:
    if isinstance(v, date):
        return v
    return datetime.strptime(str(v), "%Y-%m-%d").date()


def load_source(src: Path | str | Mapping[str, Any], *, revision: Optional[str] = None,
                policy: Optional[LicencePolicy] = None,
                registered_oracles: Iterable[Any] = ()) -> SourceSpec:
    """Parse and validate a spec. Order matters: refusals (``SourceBlocked``) come before completeness errors.

    ``revision`` overrides the file's value (the CLI passes ``--revision``). Raises ``SourceBlocked`` for a
    copyleft/restricted/unresolved dataset licence, dataset no-training terms, or a model-generated source with
    no registered independent oracle; ``SpecError`` for a missing/non-40-hex revision, a missing licence URL, or
    any other malformed field.
    """
    if isinstance(src, Mapping):
        raw = dict(src)
    else:
        raw = json.loads(Path(src).read_text(encoding="utf-8"))
    policy = policy or LicencePolicy()
    try:
        name = str(raw["name"])
        family = Family(raw["family"])
        provenance = ProvenanceClass(raw["provenance"])
        licence = str(raw["dataset_licence"])
    except (KeyError, ValueError) as exc:
        raise SpecError(f"invalid source spec: {exc}") from None

    licence_class = policy.check_dataset(licence)  # SourceBlocked on copyleft / restricted / unresolved
    terms = str(raw.get("dataset_terms_text") or "")
    if terms and NoTrainingScanner.hits(terms):
        raise SourceBlocked(f"{name}: dataset terms carry explicit no-training language")
    is_model = family in (Family.MODEL_GENERATED, Family.SFT) or provenance in (
        ProvenanceClass.MODEL_GENERATED, ProvenanceClass.TRAJECTORY)
    if is_model and not list(registered_oracles):
        raise SourceBlocked(f"{name}: model-generated source refused: no independent oracle registered")

    rev = revision if revision is not None else raw.get("revision")
    if not isinstance(rev, str) or not _HEX40.match(rev):
        raise SpecError(f"{name}: revision must be a 40-hex commit id (got {rev!r})")
    url = raw.get("licence_url")
    if not isinstance(url, str) or not url.startswith(("http://", "https://")):
        raise SpecError(f"{name}: licence_url is required")
    attribution = str(raw.get("attribution_text") or "")
    if licence_class == "attribution" and not attribution:
        raise SpecError(f"{name}: attribution_text is required for an attribution licence")

    langs = raw.get("languages")
    if langs == "canonical_minus_markdown":
        langset = frozenset(l for l in reuse.CANONICAL_LANGS if l != "markdown")
    elif isinstance(langs, list):
        langset = frozenset(langs)
    else:
        raise SpecError(f"{name}: languages must be a list or 'canonical_minus_markdown'")
    unknown = langset - set(reuse.CANONICAL_LANGS)
    if unknown:
        raise SpecError(f"{name}: languages outside the 25 canonical languages: {sorted(unknown)}")
    dp = raw.get("date_policy") or {}
    try:
        date_policy = DatePolicy(_as_date(dp["cutoff"]), dp.get("mode", "require_provable"))
    except (KeyError, ValueError) as exc:
        raise SpecError(f"{name}: invalid date_policy: {exc}") from None
    if date_policy.mode not in ("require_provable", "report_only"):
        raise SpecError(f"{name}: invalid date_policy.mode")
    profile = raw.get("exercise_profile", "drop")
    if profile not in ("drop", "cap_not_drop"):
        raise SpecError(f"{name}: invalid exercise_profile")
    return SourceSpec(
        name=name, family=family, provenance=provenance, selector=raw.get("selector"),
        generator=str(raw.get("generator", "none")), dataset_id=str(raw["dataset_id"]), revision=rev,
        dataset_licence=licence, licence_url=url, attribution_text=attribution, languages=langset,
        excluded_configs=frozenset(raw.get("excluded_configs", [])), date_policy=date_policy,
        exercise_profile=profile, parse_overrides=dict(raw.get("parse_overrides", {})),
        priority=int(raw.get("priority", 100)), expected_zero_gates=frozenset(raw.get("expected_zero_gates", [])),
        dataset_licence_class=licence_class, title=str(raw.get("title", "")), author=str(raw.get("author", "")),
        dataset_terms_text=terms, unverified_fields=tuple(raw.get("unverified_fields", [])),
        pointer_source=bool(raw.get("pointer_source", False)),
    )


def utc(d: date) -> datetime:
    return datetime(d.year, d.month, d.day, tzinfo=timezone.utc)
