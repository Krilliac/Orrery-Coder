"""Row-level code licence filter for the V5-E ``row_filter`` seam (F153).

``split_ml_v4`` rows (starcoderdata) carry an aggregate ``license: "permissive"`` label rather than per-file licence
metadata. This filter runs the hardened NFKC/Cf-normalised ``import_external.licence.FileLicenceScanner`` (plus a
prose GPL-family grant check for un-commented headers/markdown and a metadata label check) on every row and **fails
closed**: any copyleft, restricted, no-training, unknown/truncated SPDX, malformed row, or scanner error drops the row
and records the reason.

Pure local scan; no network, no external processes. Intended for single-threaded use inside ``tok_sample.Sampler`` or
a streaming shard pass (one instance per worker).
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

_FACTORY = Path(__file__).resolve().parent.parent
if str(_FACTORY) not in sys.path:
    sys.path.insert(0, str(_FACTORY))

from import_external import GATE_VERSION  # noqa: E402
from import_external.licence import (  # noqa: E402
    FileLicenceScanner,
    LicencePolicy,
    _nfkc_views,
)

FILTER_VERSION = "1"
_META_PREFIXES = ("<reponame>", "<filename>", "<gh_stars>")
_ADMITTED_LABELS = frozenset({"permissive", "no_license", "attribution", "per_file"})
_COPYLEFT_LABELS = frozenset({"copyleft", "weak_copyleft", "strong_copyleft"})

# Plain-text / Markdown grant statements where no comment delimiter precedes the line (e.g.
# "This project is licensed under the GPLv3."). Compatibility remarks ("GPL-compatible", "not GPL") are skipped.
_PROSE_GPL_GRANT = re.compile(
    r"\b(?:licen[cs]ed|released|distributed|available|governed|published)\s{1,6}(?:under|by)\s{1,6}"
    r"(?:the\s{1,6})?(?:terms\s{1,6}of\s{1,6}(?:the\s{1,6})?)?(?:gnu\s{1,6})?"
    r"(?:a|l)?gpl(?:[\s\-]{0,2}v?[23](?:\.[01])?)?\+?(?![A-Za-z0-9])",
    re.IGNORECASE,
)
# Markdown / README licence heading followed directly by a GPL-family token (e.g. "## License\n\nGPL-3.0").
_HEADING_GPL = re.compile(
    r"(?m)^[ \t]{0,4}#{1,6}[ \t]+licen[cs]e[ \t]*\r?\n(?:[ \t]*\r?\n){0,2}[ \t]{0,4}"
    r"(?:(?:the|gnu)[ \t]+)?(?:a|l)?gpl(?:[\s\-]{0,2}v?[23](?:\.[01])?)?\+?(?![A-Za-z0-9])",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class CodeLicenceDecision:
    keep: bool
    reason: Optional[str] = None
    detail: Optional[str] = None


def _strip_starcoder_meta(text: str) -> str:
    """Strip leading StarCoder metadata lines so ``leading_comment_block`` sees the file's real header."""
    for _ in range(5):
        if not text.startswith(_META_PREFIXES):
            break
        nl = text.find("\n")
        if nl == -1:
            return ""
        text = text[nl + 1:]
    return text


class CodeLicenceFilter:
    """Callable ``row_filter`` for ``train_multilang_tokenizer.sample_language`` / ``tok_sample.Sampler``.

    Returns ``True`` to keep a row and ``False`` to drop it (fail closed). Records drop counts and reasons globally,
    per language, and in a drainable pending counter for per-language manifest accounting.
    """

    def __init__(
        self,
        policy: Optional[LicencePolicy] = None,
        scanner: Optional[FileLicenceScanner] = None,
        *,
        include_pinned_texts: bool = True,
    ):
        self.policy = policy or LicencePolicy(copyleft_disjunction="drop")
        self.scanner = scanner or FileLicenceScanner(self.policy, texts=None if include_pinned_texts else {})
        self.rows_seen: int = 0
        self.rows_kept: int = 0
        self.rows_dropped: int = 0
        self.dropped_by_reason: Counter[str] = Counter()
        self.dropped_by_hit: Counter[str] = Counter()
        self.per_lang: dict[str, dict[str, Any]] = {}
        self._pending_reasons: Counter[str] = Counter()
        self._filter_id = self._compute_filter_id(include_pinned_texts)

    def _compute_filter_id(self, include_pinned_texts: bool) -> str:
        payload = {
            "filter_version": FILTER_VERSION,
            "gate_version": GATE_VERSION,
            "copyleft_disjunction": self.policy.copyleft_disjunction,
            "exact": sorted(self.policy.exact.items()),
            "prefix": self.policy.prefix,
            "benign_exceptions": sorted(self.policy.benign_exceptions),
            "include_pinned_texts": bool(include_pinned_texts),
        }
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        return f"code-licence-v{FILTER_VERSION}:{digest}"

    @property
    def filter_id(self) -> str:
        return self._filter_id

    def reset_pending(self) -> None:
        self._pending_reasons.clear()

    def drain_pending_reasons(self) -> dict[str, int]:
        out = dict(sorted(self._pending_reasons.items()))
        self._pending_reasons.clear()
        return out

    def _check_metadata_label(self, row: Mapping[str, Any]) -> Optional[CodeLicenceDecision]:
        for key in ("license", "licence"):
            if key not in row:
                continue
            raw = row.get(key)
            if raw is None or raw == "":
                continue
            if not isinstance(raw, str):
                return CodeLicenceDecision(False, "row_licence:licence_unknown", str(raw)[:80])
            lab = raw.strip().lower()
            if not lab or lab in _ADMITTED_LABELS:
                continue
            if lab in _COPYLEFT_LABELS:
                return CodeLicenceDecision(False, "row_licence:copyleft_id", lab)
            ev = self.policy.evaluate_expression(raw)
            if ev.reason in ("copyleft_spdx", "copyleft_disjunction"):
                return CodeLicenceDecision(False, "row_licence:copyleft_id", raw[:80])
            if ev.reason in ("restricted_spdx", "no_training_terms"):
                return CodeLicenceDecision(False, "row_licence:restricted_id", raw[:80])
            if ev.reason is not None or not ev.well_formed:
                return CodeLicenceDecision(False, "row_licence:licence_unknown", raw[:80])
        return None

    def check(self, row: Any) -> CodeLicenceDecision:
        """Evaluate one code row without mutating counters. Always fails closed."""
        if not isinstance(row, Mapping):
            return CodeLicenceDecision(False, "file_licence:invalid_row", type(row).__name__)
        text = row.get("text")
        if not isinstance(text, str):
            return CodeLicenceDecision(False, "file_licence:missing_text", type(text).__name__)
        try:
            meta_dec = self._check_metadata_label(row)
            if meta_dec is not None:
                return meta_dec
            lang = row.get("lang")
            lang_s = lang if isinstance(lang, str) and lang.strip() else None
            scan_text = _strip_starcoder_meta(text)
            res = self.scanner.scan(scan_text, lang=lang_s)
            if res.drop_reason:
                hits = res.copyleft_hits or res.no_training_hits
                return CodeLicenceDecision(False, f"file_licence:{res.drop_reason}", hits[0] if hits else res.drop_reason)
            if res.quarantine_reason:
                detail = res.unknown_spdx[0] if res.unknown_spdx else res.quarantine_reason
                return CodeLicenceDecision(False, f"file_licence:{res.quarantine_reason}", detail)
            for view in _nfkc_views(scan_text):
                for m in _PROSE_GPL_GRANT.finditer(view):
                    if not self.scanner._line_is_compat(view, m.start(), m.end()):
                        return CodeLicenceDecision(False, "file_licence:copyleft_header", f"prose:{m.group(0)[:60]}")
                for m in _HEADING_GPL.finditer(view):
                    if not self.scanner._line_is_compat(view, m.start(), m.end()):
                        return CodeLicenceDecision(False, "file_licence:copyleft_header", "heading:gpl")
            return CodeLicenceDecision(True)
        except Exception as exc:  # fail closed: never admit on scanner error
            return CodeLicenceDecision(False, "file_licence:scan_error", type(exc).__name__)

    def __call__(self, row: Mapping[str, Any]) -> bool:
        """``row_filter`` entry point: True keeps, False drops and records reason counts."""
        dec = self.check(row)
        lang = row.get("lang") if isinstance(row, Mapping) else None
        lang_key = str(lang) if isinstance(lang, str) and lang.strip() else "_unknown"
        bucket = self.per_lang.setdefault(lang_key, {"seen": 0, "kept": 0, "dropped": 0, "reasons": Counter()})
        self.rows_seen += 1
        bucket["seen"] += 1
        if dec.keep:
            self.rows_kept += 1
            bucket["kept"] += 1
            return True
        reason = dec.reason or "file_licence:unknown"
        self.rows_dropped += 1
        bucket["dropped"] += 1
        bucket["reasons"][reason] += 1
        self.dropped_by_reason[reason] += 1
        self._pending_reasons[reason] += 1
        if dec.detail:
            self.dropped_by_hit[dec.detail] += 1
        return False

    def summary(self) -> dict[str, Any]:
        return {
            "filter_id": self.filter_id,
            "rows_seen": self.rows_seen,
            "rows_kept": self.rows_kept,
            "rows_dropped": self.rows_dropped,
            "drop_rate": (self.rows_dropped / self.rows_seen) if self.rows_seen else 0.0,
            "dropped_by_reason": dict(sorted(self.dropped_by_reason.items())),
            "per_lang": {
                lang: {
                    "seen": d["seen"],
                    "kept": d["kept"],
                    "dropped": d["dropped"],
                    "drop_rate": (d["dropped"] / d["seen"]) if d["seen"] else 0.0,
                    "reasons": dict(sorted(d["reasons"].items())),
                }
                for lang, d in sorted(self.per_lang.items())
            },
        }
