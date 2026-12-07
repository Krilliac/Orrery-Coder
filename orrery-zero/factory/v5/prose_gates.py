"""Adapters that fit the v5 prose filters to the import_external gate interface.

The v5 runner builds its chain from these instead of the code-oriented gates of the same id: ``ProseHygieneGate``
(id ``hygiene``), ``ProseEnglishGate`` (id ``english``) and ``ProseLicenceGate`` (id ``row_licence``). Gate ids and
bit positions are unchanged, so ``GateChain`` and published pass bits stay valid. The family is read from
``ctx.extra["v5_family"]`` or ``row.upstream["v5_family"]``; the content kind (``text``/``code``) from
``row.upstream["content_kind"]`` (default ``text``).

Mutation: ``ProseHygieneGate`` may replace ``row.text`` with the C4-cleaned text and tags ``c4_cleaned``;
``ProseLicenceGate`` writes ``row.licence_meta["licence_class"]``, ``["attribution_required"]`` and
``["notice_required"]``. Ownership: one row per thread, as for every gate.
"""
from __future__ import annotations

from typing import Any

from import_external import reuse
from import_external.framework import Gate, GateResult, Row, RunContext
from import_external.provenance import config_sha256

from .licence_v5 import LicencePolicyV5
from .prose_quality import DocResult, ProseConfig, evaluate_document, english_for_document


def _family(row: Row, ctx: RunContext) -> Any:
    return ctx.extra.get("v5_family") or row.upstream.get("v5_family")


def _utf8_len(text: str) -> int:
    return len(text.encode("utf-8", "surrogatepass"))


class ProseHygieneGate(Gate):
    """Replaces the v4 ``hygiene`` gate for prose families. Runs the integrity parts of
    ``fetch_multilang_corpus.drop_reason`` that apply to prose (secret scan, malware signatures, size cap with a
    per-family ``max_bytes``; not its code line-length and alphanumeric rules), then the prose quality rules."""
    id = "hygiene"

    def __init__(self, cfg: ProseConfig):
        self.cfg = cfg

    def check(self, row: Row, ctx: RunContext) -> GateResult:
        if row.text is None:
            return self.skip("no_text")
        fam = _family(row, ctx)
        if fam not in self.cfg.families():
            return self.quarantine("unknown_family", family=fam)
        p = self.cfg.profile(fam)
        t = row.text
        if len(t) > p["max_bytes"] or _utf8_len(t) > p["max_bytes"]:
            return self.drop("too_large")
        fm = reuse.fm
        if fm._SECRET_RE.search(t):
            return self.drop("secret")
        if fm._MALWARE_RE.search(t):
            return self.drop("malware_signature")
        res: DocResult = evaluate_document(t, str(fam), self.cfg)
        if not res.keep:
            return self.drop(res.reason, **{k: v for k, v in res.stats.items() if k in ("family", "words_total")})
        if res.text != row.text:
            row.text = res.text
            row.tags.add("c4_cleaned")
        return self.keep(words=res.stats.get("words_total"))


class ProseEnglishGate(Gate):
    """Same English verdict as ``evaluate_document`` (shared exemption and code-dominant logic); records the metrics
    and sets the pass bit for chains that run the English check at its own position."""
    id = "english"

    def __init__(self, cfg: ProseConfig):
        self.cfg = cfg

    def check(self, row: Row, ctx: RunContext) -> GateResult:
        if row.text is None:
            return self.skip("no_text")
        fam = _family(row, ctx)
        if fam not in self.cfg.families():
            return self.quarantine("unknown_family", family=fam)
        ok, reason, st = english_for_document(row.text, self.cfg.profile(fam))
        row.upstream["english"] = st
        if reason == "unjudged":
            row.tags.add("english_unjudged")
        if not ok:
            return self.drop(reason, **st)
        return self.keep(**st)


class ProseLicenceGate(Gate):
    id = "row_licence"

    def __init__(self, policy: LicencePolicyV5):
        self.policy = policy

    def check(self, row: Row, ctx: RunContext) -> GateResult:
        meta = row.licence_meta or {}
        ids = meta.get("detected_licenses") or meta.get("license") or []
        if isinstance(ids, str):
            ids = [ids]
        ids = list(ids)
        if not ids:
            return self.quarantine("licence_unknown", ids=[])
        kind = row.upstream.get("content_kind", "text")
        decisions = [self.policy.decide(str(i), kind) for i in ids]
        for d in decisions:
            if d.decision == "drop":
                return self.drop("copyleft_id" if d.cls == "copyleft" else "restricted_id", id=d.canonical, cls=d.cls)
        for d in decisions:
            if d.decision == "quarantine":
                return self.quarantine("licence_unknown", id=d.canonical)
        for d in decisions:
            for group in self.policy.required_groups(d.cls):
                if not any(row.upstream.get(f) or meta.get(f) for f in group):
                    return self.quarantine("attribution_missing", cls=d.cls, need_any_of=group)
        classes = sorted({d.cls for d in decisions})
        meta["licence_class"] = classes[0] if len(classes) == 1 else classes
        meta["attribution_required"] = any(d.attribution_required for d in decisions)
        meta["notice_required"] = meta["attribution_required"] or bool(meta.get("notice_required"))
        row.licence_meta = meta
        return self.keep(classes=classes)


def v5_config_sha256(base_gate_sha256: str, prose: ProseConfig, licence: LicencePolicyV5) -> str:
    """Fingerprint of the v5 gate set: the shared GateConfig.sha256() plus both v5 configs."""
    return config_sha256("v5-prose-gates-1", base_gate_sha256, prose.sha256(), licence.sha256())
