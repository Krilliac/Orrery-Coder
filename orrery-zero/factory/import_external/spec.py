"""Source specifications and the dataset-level preflight (``load_source``)."""
from __future__ import annotations

import enum
import json
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping, Optional

from . import extra_langs, reuse
from .licence import LicencePolicy, NoTrainingScanner, SourceBlocked

_ALLOWED_LANGS = frozenset(reuse.CANONICAL_LANGS) | frozenset(extra_langs.NEW_LANGS)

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


DATE_MODES = ("require_provable", "report_only", "window")


@dataclass(frozen=True)
class DatePolicy:
    """``require_provable`` / ``report_only``: ``cutoff`` is the date content must provably predate.

    ``window`` (Stage 2 fresh-data sources, owner decision 2026-12-10): the earliest provable evidence date of a row must lie inside
    ``[not_before, not_after]`` (``not_after`` optional, inclusive of that whole day). ``cutoff`` then carries
    ``not_before`` so provenance records and the writer, which read ``cutoff``, keep working. ``allow_undated`` admits rows
    with no provable date evidence (default: they are quarantined)."""
    cutoff: date
    mode: Literal["require_provable", "report_only", "window"] = "require_provable"
    not_before: Optional[date] = None
    not_after: Optional[date] = None
    allow_undated: bool = False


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
    licence_allow: Optional[frozenset[str]] = None  # row-level classes admitted; only ever a subset of the global policy
    decon_blocklist: tuple[tuple[str, str, str], ...] = ()  # (name, regex, scope) matched on repo name and/or path
    adapter_config: Mapping[str, Any] = field(default_factory=dict)  # adapter-specific settings (field names, repos)

    @property
    def model_generated(self) -> bool:
        return self.family in (Family.MODEL_GENERATED, Family.SFT) or self.provenance in (
            ProvenanceClass.MODEL_GENERATED, ProvenanceClass.TRAJECTORY)

    @property
    def notice_all_rows(self) -> bool:
        return self.dataset_licence_class == "attribution"


def _as_date(v: Any) -> date:
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, date):
        return v
    return datetime.strptime(str(v), "%Y-%m-%d").date()


# Row-level licence classes the global policy admits (licence.ALLOWED_CLASSES); ``licence_allow`` may only name a subset.
_NARROWABLE = ("permissive", "attribution", "no_license")
BLOCKLIST_SCOPES = ("repo", "path", "both")
BLOCKLIST_PROBE_REPO = "canary/humaneval-solutions"  # every non-empty blocklist must match this (the canary relies on it)
_BLOCKLIST_RX_MAX = 400


def _parse_date_policy(name: str, dp: Any) -> DatePolicy:
    if not isinstance(dp, Mapping):
        raise SpecError(f"{name}: invalid date_policy: not an object")
    mode = dp.get("mode", "require_provable")
    window_keys = {"not_before", "not_after", "allow_undated"} & set(dp)
    if mode != "window":
        if window_keys:
            raise SpecError(f"{name}: date_policy.{sorted(window_keys)[0]} is only valid with mode 'window'")
        try:
            policy = DatePolicy(_as_date(dp["cutoff"]), mode)
        except (KeyError, ValueError) as exc:
            raise SpecError(f"{name}: invalid date_policy: {exc}") from None
        if mode not in ("require_provable", "report_only"):
            raise SpecError(f"{name}: invalid date_policy.mode")
        return policy
    unknown = set(dp) - {"mode", "not_before", "not_after", "allow_undated", "cutoff"}
    if unknown:
        raise SpecError(f"{name}: date_policy has unknown keys {sorted(unknown)}")
    if "not_before" not in dp:
        raise SpecError(f"{name}: date_policy mode 'window' needs not_before")
    try:
        not_before = _as_date(dp["not_before"])
        not_after = _as_date(dp["not_after"]) if dp.get("not_after") is not None else None
        cutoff = _as_date(dp["cutoff"]) if "cutoff" in dp else not_before
    except ValueError as exc:
        raise SpecError(f"{name}: invalid date_policy: {exc}") from None
    if cutoff != not_before:
        raise SpecError(f"{name}: date_policy.cutoff must equal not_before in window mode (or be omitted)")
    if not_after is not None and not_after < not_before:
        raise SpecError(f"{name}: date_policy.not_after is before not_before")
    allow_undated = dp.get("allow_undated", False)
    if not isinstance(allow_undated, bool):
        raise SpecError(f"{name}: date_policy.allow_undated must be true or false")
    return DatePolicy(cutoff, "window", not_before, not_after, allow_undated)


def _parse_licence_allow(name: str, raw: Any) -> Optional[frozenset[str]]:
    """``licence_allow`` narrows the row-level licence policy; a class the global policy does not admit is refused
    (a source can never widen the policy)."""
    if raw is None:
        return None
    if not isinstance(raw, list) or not raw or not all(isinstance(c, str) for c in raw):
        raise SpecError(f"{name}: licence_allow must be a non-empty list of licence classes")
    wide = sorted(set(raw) - set(_NARROWABLE))
    if wide:
        raise SpecError(f"{name}: licence_allow {wide} would widen the global licence policy "
                        f"(allowed to narrow to: {list(_NARROWABLE)})")
    return frozenset(raw)


def _parse_blocklist(name: str, raw: Any, file_ref: Any) -> tuple[tuple[str, str, str], ...]:
    """Inline ``decon_blocklist`` entries plus those of ``decon_blocklist_file`` (a name under ``config/``)."""
    entries: list[Any] = []
    if file_ref is not None:
        if not isinstance(file_ref, str) or Path(file_ref).name != file_ref or not file_ref.endswith(".json"):
            raise SpecError(f"{name}: decon_blocklist_file must be a bare .json file name under config/")
        try:
            data = json.loads((CONFIG_DIR / file_ref).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise SpecError(f"{name}: cannot read decon_blocklist_file {file_ref}: {exc}") from None
        entries.extend(data.get("patterns", []) if isinstance(data, Mapping) else [])
        if not entries:
            raise SpecError(f"{name}: decon_blocklist_file {file_ref} has no patterns")
    if raw is not None:
        if not isinstance(raw, list):
            raise SpecError(f"{name}: decon_blocklist must be a list of {{name, regex, scope}} objects")
        entries.extend(raw)
    out: list[tuple[str, str, str]] = []
    seen: set[str] = set()
    for e in entries:
        if not isinstance(e, Mapping) or not isinstance(e.get("name"), str) or not isinstance(e.get("regex"), str):
            raise SpecError(f"{name}: each decon_blocklist entry needs string 'name' and 'regex'")
        nm, rx, scope = e["name"], e["regex"], e.get("scope", "both")
        if not re.fullmatch(r"[a-z0-9_]{1,40}", nm) or nm in seen:
            raise SpecError(f"{name}: decon_blocklist name {nm!r} is invalid or duplicated")
        if scope not in BLOCKLIST_SCOPES or not rx or len(rx) > _BLOCKLIST_RX_MAX:
            raise SpecError(f"{name}: decon_blocklist entry {nm!r}: bad scope or regex length")
        try:
            re.compile(rx, re.I)
        except re.error as exc:
            raise SpecError(f"{name}: decon_blocklist entry {nm!r}: invalid regex: {exc}") from None
        seen.add(nm)
        out.append((nm, rx, scope))
    if out and not any(s != "path" and re.search(rx, BLOCKLIST_PROBE_REPO, re.I) for _n, rx, s in out):
        raise SpecError(f"{name}: no decon_blocklist pattern matches the canary probe repo {BLOCKLIST_PROBE_REPO!r}: "
                        f"the blocklist cannot be proven (keep the humaneval pattern)")
    return tuple(out)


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
    unknown = langset - _ALLOWED_LANGS
    if unknown:
        raise SpecError(f"{name}: languages outside the 25 canonical languages and the added ones ({', '.join(extra_langs.NEW_LANGS)}): {sorted(unknown)}")
    date_policy = _parse_date_policy(name, raw.get("date_policy") or {})
    licence_allow = _parse_licence_allow(name, raw.get("licence_allow"))
    blocklist = _parse_blocklist(name, raw.get("decon_blocklist"), raw.get("decon_blocklist_file"))
    adapter_config = raw.get("adapter", {})
    if not isinstance(adapter_config, Mapping):
        raise SpecError(f"{name}: adapter must be an object")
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
        pointer_source=bool(raw.get("pointer_source", False)), licence_allow=licence_allow,
        decon_blocklist=blocklist, adapter_config=dict(adapter_config),
    )


def utc(d: date) -> datetime:
    return datetime(d.year, d.month, d.day, tzinfo=timezone.utc)
