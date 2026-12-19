"""How many times a run may show the same training document.

The multi-language shard builder repeats a small language up to ``--max-repeat`` times inside one shard set and
records the result per language in ``manifest["mix"]["per_language"][lang]["effective_repeat"]``. A trainer run with
``--allow-epochs`` then reads the whole set again for every pass, so a document is shown
``effective_repeat * passes`` times over the run, where ``passes = run train tokens / shard-set train tokens``.
This module computes that figure from the manifest and refuses a run that exceeds a cap. Pure Python, no torch.
"""
from __future__ import annotations

from typing import Any, Mapping


DOC_VIEWS_TOLERANCE = 1e-3


def _set_train_tokens(manifest: Mapping[str, Any], per_language: Mapping[str, Any]) -> int:
    """Train tokens of the whole shard set: the per-language actual counts, else ``token_counts.train``.

    A staged subset manifest (``subset`` record, written by the cloud stage) keeps the full set's mix but rewrites
    ``token_counts.train`` to the kept shards, so that count is the denominator there.
    """
    counts = manifest.get("token_counts")
    if isinstance(manifest.get("subset"), Mapping) and isinstance(counts, Mapping):
        return int(counts.get("train") or 0)
    total = 0
    for rec in per_language.values():
        if isinstance(rec, Mapping):
            total += int(rec.get("actual_train_tokens") or 0)
    if total > 0:
        return total
    if isinstance(counts, Mapping):
        return int(counts.get("train") or 0)
    return 0


def planned_doc_views(manifest: Mapping[str, Any], run_train_tokens: int) -> dict[str, float] | None:
    """Planned views per document, by language, over a run of ``run_train_tokens`` tokens in total.

    ``run_train_tokens`` is the run-global figure (all DiLoCo / DDP workers together) and is divided by the
    train tokens of the whole shard set, never by one worker's slice. Returns None when the manifest has no
    ``mix.per_language`` (older or family manifests) or no usable token count: the check does not apply.
    """
    mix = manifest.get("mix")
    per_language = mix.get("per_language") if isinstance(mix, Mapping) else None
    if not isinstance(per_language, Mapping) or not per_language:
        return None
    set_tokens = _set_train_tokens(manifest, per_language)
    if set_tokens <= 0:
        return None
    passes = float(run_train_tokens) / float(set_tokens)
    return {
        str(lang): float(rec.get("effective_repeat") or 0.0) * passes
        for lang, rec in per_language.items()
        if isinstance(rec, Mapping)
    }


def check_doc_views(
    manifest: Mapping[str, Any], run_train_tokens: int, max_doc_views: float
) -> tuple[str, float] | None:
    """Raise ValueError when any language would be shown more than ``max_doc_views`` times; 0 disables.

    Returns ``(language, views)`` for the most-repeated language when the check ran and passed, else None.
    A view count equal to the cap is allowed, and so is a count within ``DOC_VIEWS_TOLERANCE`` above it: a set
    built exactly to the repeat cap at document granularity records an effective repeat like 4.0012.
    """
    if not max_doc_views or max_doc_views <= 0:
        return None
    views = planned_doc_views(manifest, run_train_tokens)
    if not views:
        return None
    over = sorted(((v, lang) for lang, v in views.items() if v > max_doc_views * (1.0 + DOC_VIEWS_TOLERANCE)), reverse=True)
    if over:
        worst = ", ".join(f"{lang} {v:.1f}x" for v, lang in over[:5])
        raise ValueError(
            f"This run would show some documents more than --max-doc-views {max_doc_views:g} times "
            f"({len(over)} language(s) over; worst: {worst}). Views = the shard set's per-language repeat times "
            f"passes over the set (run tokens {int(run_train_tokens):,}). Build the shards to the run's token target "
            f"with --total-tokens, lower the run's tokens, or pass --max-doc-views 0 (or a higher value)."
        )
    lang, top = max(views.items(), key=lambda kv: kv[1])
    return lang, top
