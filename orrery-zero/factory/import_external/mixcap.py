"""Mix caps: check a plan against ``mix_caps.json`` and plan the largest measured budgets that satisfy every cap."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Optional

from . import reuse


class MixCapError(Exception):
    """A cap violation or a plan built from non-measured numbers (exit 2)."""


def _lang_totals(plan: dict[str, Any]) -> tuple[dict[str, int], dict[str, dict[str, int]]]:
    v4 = {k: int(v) for k, v in plan["v4_tokens"].items()}
    by_family: dict[str, dict[str, int]] = {}
    for src, info in plan["budgets"].items():
        fam = info["family"]
        for lang, n in info["tokens"].items():
            by_family.setdefault(fam, {})
            by_family[fam][lang] = by_family[fam].get(lang, 0) + int(n)
    return v4, by_family


def check_plan(plan: dict[str, Any], caps: dict[str, Any]) -> list[str]:
    """Violations (empty list = pass). ``plan`` = {v4_tokens: {lang: n}, budgets: {source: {family, tokens: {lang: n}}},
    docs_config_tokens: {source: n}, phases: {source: str}, stages: {source: str}}."""
    errors: list[str] = []
    v4, by_family = _lang_totals(plan)
    langs = set(v4) | {l for f in by_family.values() for l in f}
    import_total = {l: sum(f.get(l, 0) for f in by_family.values()) for l in langs}
    lang_total = {l: v4.get(l, 0) + import_total[l] for l in langs}
    grand_total = sum(lang_total.values())
    fam = caps["families"]
    hms = by_family.get("human_model_selected", {})
    rule = fam.get("human_model_selected")
    if rule:
        for l in sorted(hms):
            frac = hms[l] / lang_total[l] if lang_total[l] else 0.0
            if frac > rule["max_frac_of_language_tokens"] + 1e-12:
                errors.append(f"human_model_selected {l}: {frac:.4f} of language tokens > {rule['max_frac_of_language_tokens']}")
    cur = by_family.get("human_curated", {})
    if "human_curated" in fam and sum(cur.values()) > fam["human_curated"]["max_total_tokens"]:
        errors.append(f"human_curated total {sum(cur.values())} > {fam['human_curated']['max_total_tokens']}")
    mg = by_family.get("model_generated", {})
    r = fam.get("model_generated")
    if r and mg:
        if sum(mg.values()) > r["max_frac_of_total"] * grand_total + 1e-9:
            errors.append(f"model_generated {sum(mg.values())} > {r['max_frac_of_total']} of total {grand_total}")
        for l, n in mg.items():
            if n > r["max_frac_of_language_v4"] * v4.get(l, 0) + 1e-9:
                errors.append(f"model_generated {l}: {n} > {r['max_frac_of_language_v4']} of v4 language tokens")
        for src, info in plan["budgets"].items():
            if info["family"] == "model_generated" and plan.get("phases", {}).get(src) in r["excluded_phases"]:
                errors.append(f"model_generated source {src} scheduled in excluded phase {plan['phases'][src]}")
    sft = by_family.get("sft", {})
    r = fam.get("sft")
    if r and sft:
        if sum(sft.values()) > r["max_frac_of_total"] * grand_total + 1e-9:
            errors.append(f"sft {sum(sft.values())} > {r['max_frac_of_total']} of total")
        for src, info in plan["budgets"].items():
            if info["family"] == "sft" and plan.get("stages", {}).get(src) != r["stage"]:
                errors.append(f"sft source {src} not scheduled in stage {r['stage']}")
    for src, info in plan["budgets"].items():
        cap = caps["sources"].get(src, {}).get("max_tokens")
        n = sum(int(x) for x in info["tokens"].values())
        if cap is not None and n > cap:
            errors.append(f"source {src}: {n} > max_tokens {cap}")
    dc = caps.get("docs_config")
    if dc:
        imp = sum(import_total.values())
        dct = sum(int(x) for x in plan.get("docs_config_tokens", {}).values())
        if imp and dct / imp > dc["max_frac_of_import_tokens"] + 1e-12:
            errors.append(f"docs/config tokens {dct} are {dct / imp:.4f} of import tokens > {dc['max_frac_of_import_tokens']}")
    return errors


def select_docs(docs: list[tuple[str, int]], budget: int) -> list[str]:
    """``docs`` = (sha1, tokens). The prefix, in nested ``_unit_key`` order, that fits ``budget``: a smaller budget
    always selects a subset of a larger one."""
    bms = reuse.build_multilang_shards()
    out: list[str] = []
    used = 0
    for sha, n in sorted(docs, key=lambda d: (bms._unit_key(d[0]), d[0])):
        if used + n > budget:
            break
        out.append(sha)
        used += n
    return out


def select_source_docs_for_budget(
    docs: list[tuple[str, int]],
    token_budget: int,
    *,
    source: str = "",
) -> dict[str, Any]:
    """Deterministically select capped documents via ``select_docs`` with duplicate-identity hygiene.

    Returns aggregate provenance suitable for manifest emission (permutation-independent and nested
    across increasing budgets).
    """
    if isinstance(token_budget, bool) or not isinstance(token_budget, int) or token_budget < 0:
        raise MixCapError(f"token_budget must be a non-negative integer, got {token_budget!r}")
    seen: dict[str, int] = {}
    for raw_sha, raw_tok in docs:
        sha = str(raw_sha)
        if isinstance(raw_tok, bool) or not isinstance(raw_tok, int) or raw_tok < 0:
            raise MixCapError(f"document token count must be a non-negative integer for {sha!r}")
        if sha in seen and seen[sha] != raw_tok:
            raise MixCapError(f"conflicting token counts for duplicate document identity {sha!r}: {seen[sha]} vs {raw_tok}")
        seen[sha] = raw_tok
    unique_docs = [(sha, seen[sha]) for sha in sorted(seen)]
    selected_ids = select_docs(unique_docs, token_budget)
    selected_tokens = sum(seen[sha] for sha in selected_ids)
    return {
        "source": source,
        "token_budget": int(token_budget),
        "selected_doc_ids": selected_ids,
        "selected_docs": len(selected_ids),
        "selected_tokens": selected_tokens,
        "selector_version": "mixcap_unit_key_prefix_v1",
    }


def plan_budgets(reports: list[dict[str, Any]], caps: dict[str, Any], v4_tokens: dict[str, int],
                 priorities: dict[str, int]) -> dict[str, Any]:
    """Largest per (source, language) budgets satisfying every cap, from measured token reports only."""
    for rep in reports:
        if rep.get("measured") is not True or not rep.get("tokenizer_json_sha256"):
            raise MixCapError(f"token report for {rep.get('source')} is not a measured report: plan refuses estimates")
    budgets: dict[str, Any] = {}
    for rep in sorted(reports, key=lambda r: (priorities.get(r["source"], 100), r["source"])):
        src = rep["source"]
        budgets[src] = {"family": rep["family"], "tokens": {l: int(e["kept"]["tokens"]) for l, e in rep["per_language"].items()},
                        "measured": {l: int(e["kept"]["tokens"]) for l, e in rep["per_language"].items()}}
        cap = caps["sources"].get(src, {}).get("max_tokens")
        tot = sum(budgets[src]["tokens"].values())
        if cap is not None and tot > cap:
            scale = cap / tot
            budgets[src]["tokens"] = {l: int(n * scale) for l, n in budgets[src]["tokens"].items()}
    plan = {"v4_tokens": dict(v4_tokens), "budgets": budgets,
            "docs_config_tokens": {r["source"]: int(r.get("docs_config_tokens", 0)) for r in reports}}
    rule = caps["families"].get("human_model_selected")
    ceilings: dict[str, int] = {}
    if rule:
        f = rule["max_frac_of_language_tokens"]
        langs = sorted(set(v4_tokens) | {l for b in budgets.values() for l in b["tokens"]})
        for l in langs:
            others = sum(b["tokens"].get(l, 0) for b in budgets.values() if b["family"] != "human_model_selected")
            ceiling = int(f / (1 - f) * (v4_tokens.get(l, 0) + others))
            ceilings[l] = ceiling
            used = 0
            for src, b in budgets.items():
                if b["family"] != "human_model_selected" or l not in b["tokens"]:
                    continue
                give = min(b["tokens"][l], max(0, ceiling - used))
                b["tokens"][l] = give
                used += give
    for src, b in budgets.items():  # docs/config tokens shrink in proportion to the planned budget
        meas = sum(b["measured"].values())
        planned = sum(b["tokens"].values())
        if meas:
            plan["docs_config_tokens"][src] = int(plan["docs_config_tokens"][src] * planned / meas)
    plan["hms_ceiling_per_language"] = ceilings
    plan["hms_ceiling_total"] = sum(ceilings.values())
    plan["hms_requested_total"] = sum(sum(b["measured"].values()) for b in budgets.values() if b["family"] == "human_model_selected")
    plan["hms_planned_total"] = sum(sum(b["tokens"].values()) for b in budgets.values() if b["family"] == "human_model_selected")
    selected_by_source: dict[str, dict[str, Any]] = {}
    for rep in sorted(reports, key=lambda r: r["source"]):
        doc_items = rep.get("doc_items")
        if doc_items is not None:
            src = rep["source"]
            src_budget = sum(budgets[src]["tokens"].values())
            norm_items: list[tuple[str, int]] = []
            for d in doc_items:
                if isinstance(d[1], bool):
                    raise MixCapError(f"document token count must be an integer, got bool for {d[0]!r}")
                norm_items.append((str(d[0]), int(d[1])))
            selected_by_source[src] = select_source_docs_for_budget(
                norm_items,
                src_budget,
                source=src,
            )
    if selected_by_source:
        plan["selected_docs"] = selected_by_source
    plan["violations"] = check_plan(plan, caps)
    return plan
