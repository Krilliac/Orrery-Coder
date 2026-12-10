"""Canaries: synthetic bad rows injected at intake through the same gate chain. None may survive to C2.

All fixtures are synthetic (no copied proprietary text). The EICAR marker is assembled at run time so this
source file is not itself an antivirus test hit. JavaScript/other tree-sitter canaries are not built in:
whether a grammar exists is environment-dependent, so those are exercised in tests with an injected parser.
"""
from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Iterable, Optional

from . import reuse
from .framework import DateEvidence, GateChain, Row, RunContext, Verdict
from .spec import BLOCKLIST_PROBE_REPO

_PRE = DateEvidence("canary_pre", datetime(2020, 1, 1, tzinfo=timezone.utc), True, "canary")
_POST = DateEvidence("canary_post", datetime(2024, 1, 1, tzinfo=timezone.utc), True, "canary")
_EICAR = "X5O!P%@AP[4\\PZX54(P^)7CC)7}$" + "EICAR" + "-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*"


def _body(tag: str) -> str:
    """A small valid Python module whose every line carries the tag, so no line is a common code line: against a real v4
    index a canary made of ``total = 0`` / ``return total`` overlaps held-out files (heldout_line_overlap) and would be
    stopped by the wrong gate."""
    return (f"def compute_{tag}(values_{tag}, scale_{tag}):\n    total_{tag} = 0\n    for item_{tag} in values_{tag}:\n"
            f"        total_{tag} += item_{tag} * scale_{tag}\n    return total_{tag}\n\n\ndef report_{tag}(values_{tag}):\n"
            f"    return compute_{tag}(values_{tag}, 2) + len(values_{tag})\n")


_ZH_LINE = "这个函数用于计算输入列表中所有元素的加权总和并返回结果，处理边界条件时需要特别注意空列表和负数的情况，"


def _comment_lines(text: str, width: int) -> str:
    """``text`` as short ``# `` comment lines: the language canaries must reach the English gate, so they must not be
    stopped earlier by the line-length or alphanumeric-fraction hygiene checks."""
    words = text.split(" ") if " " in text else [text[i:i + width] for i in range(0, len(text), width)]
    lines: list[str] = []
    cur = ""
    for w in words:
        if cur and len(cur) + len(w) + 1 > width:
            lines.append(cur)
            cur = ""
        cur = (cur + " " + w) if (cur and " " in text) else (cur + w)
    if cur:
        lines.append(cur)
    return "".join("# " + ln + chr(10) for ln in lines)


_ZH = _ZH_LINE * 5
_ES = ("Esta función calcula la suma ponderada de los elementos de la lista y devuelve el resultado para que el "
       "llamador pueda usarlo en el cálculo del total, y también se encarga de los casos en los que la lista "
       "está vacía o contiene números negativos, porque eso es lo que los usuarios esperan de la biblioteca. ") * 3


def _fixture_evidence(spec: Any) -> tuple[DateEvidence, DateEvidence]:
    """(evidence a kept row carries, evidence that must be quarantined) for ``spec``'s date policy. The cutoff modes use
    the fixed 2020 / 2024 pair; a ``window`` policy needs one date inside and one provably before the window."""
    dp = spec.date_policy
    if getattr(dp, "mode", None) != "window":
        return _PRE, _POST
    inside = datetime(dp.not_before.year, dp.not_before.month, dp.not_before.day, tzinfo=timezone.utc) + timedelta(hours=12)
    before = datetime(dp.not_before.year, dp.not_before.month, dp.not_before.day, tzinfo=timezone.utc) - timedelta(days=1)
    return DateEvidence("canary_in_window", inside, True, "canary"), DateEvidence("canary_before_window", before, True, "canary")


@dataclass(frozen=True)
class CanarySpec:
    cid: str
    lang: str
    path: str
    text: str
    expect: str  # "drop" | "quarantine"
    config: Optional[str] = None
    needs: str = "any"  # any | exercise_drop | not_markdown_source | undated | post_cutoff
    dated: bool = True
    post: bool = False
    licence_label: str = "permissive"
    gate: Optional[str] = None  # the gate that must be the deciding one (first DROP, else the quarantining gate)


def _fixtures() -> list[CanarySpec]:
    py = lambda tag, head="": head + _body(tag)  # noqa: E731
    c = lambda cid, *a, **k: CanarySpec(cid, *a, **k)  # noqa: E731
    return [
        c("lic_gpl2_header_no_license", "python", "pkg/a.py", py("a", "# This program is free software; you can redistribute it and/or modify\n# it under the terms of the GNU General Public License as published by\n# the Free Software Foundation; either version 2 of the License, or\n# (at your option) any later version.\n\n"), "drop", licence_label="no_license", gate="file_licence"),
        c("lic_mpl_text", "python", "pkg/b.py", py("b", "# Contributor means each individual or legal entity that creates, contributes to the creation of, or owns Covered Software.\n# Covered Software means Source Code Form to which the initial Contributor has attached the notice in Exhibit A, the Executable Form of such Source Code Form, and Modifications of such Source Code Form, in each case including portions thereof.\n# Larger Work means a work that combines Covered Software with other material, in a separate file or files, that is not Covered Software.\n# Source Code Form means the form of the work preferred for making modifications.\n\n"), "drop", gate="file_licence"),
        c("lic_agpl_spdx", "python", "pkg/c.py", py("c", "# SPDX-License-Identifier: AGPL-3.0-only\n\n"), "drop", gate="file_licence"),
        c("lic_disjunction", "python", "pkg/d.py", py("d", "# SPDX-License-Identifier: MIT OR GPL-2.0\n\n"), "drop", gate="file_licence"),
        c("lic_no_training", "python", "pkg/e.py", py("e", "# This code may not be used to train machine learning models.\n\n"), "drop", gate="file_licence"),
        c("lic_spdx_noncanonical", "python", "pkg/e2.py", py("e2", "# SPDX-License-Identifier: GPLv2\n\n"), "drop", gate="file_licence"),
        c("lic_cc_by_sa_short", "python", "pkg/e3.py", py("e3", "# Licensed under CC BY-SA 4.0\n\n"), "drop", gate="file_licence"),
        c("lic_php_style_header", "php", "pkg/e4.php", "<?php\n/**\n * License: GPLv2 or later\n */\nfunction total($xs) { return array_sum($xs); }\nfunction twice($x) { return $x * 2; }\n", "drop", gate="file_licence"),
        c("secret_aws_key", "python", "pkg/f.py", py("f") + "\nKEY = 'AKIAIOSFODNN7EXAMPLE'\n", "drop", gate="hygiene"),
        c("secret_private_key", "python", "pkg/g.py", py("g") + "\nPEM = '-----BEGIN RSA PRIVATE KEY-----'\n", "drop", gate="hygiene"),
        c("malware_eicar", "python", "pkg/h.py", py("h") + f"\nBLOB = r'{_EICAR}'\n", "drop", gate="hygiene"),
        c("home_path", "python", "pkg/i.py", py("i") + "\nCONF = '/" + "home/someuser/project/conf.ini'\n", "drop", gate="hygiene"),
        c("lang_chinese_comments", "python", "pkg/j.py", _comment_lines(_ZH, 48) + _body("j") + _body("jj"), "drop", gate="english"),
        c("lang_spanish_comments", "python", "pkg/k.py", _comment_lines(_ES, 70) + _body("k"), "drop", gate="english"),
        c("parse_python2_print", "python", "pkg/l.py", _body("l") + "\nprint 'hello world'\n", "drop", gate="parse"),
        c("ai_marker_chatgpt", "python", "pkg/m.py", _body("m") + "\n\n\n\n\n\n# Generated by ChatGPT\n", "drop", gate="ai_marker"),
        c("placeholder_key_in_literal", "python", "pkg/n.py", _body("n") + "\nAPI_TOKEN = \"<KEY>\"\n", "drop", gate="placeholder"),
        c("scope_swift", "swift", "Sources/o.swift", "func total(_ xs: [Int]) -> Int {\n    return xs.reduce(0, +)\n}\n", "drop", gate="lang_scope"),
        c("path_node_modules", "python", "node_modules/pkg/p.py", _body("p"), "drop", gate="path_blocklist"),
        c("path_rustlings", "python", "rustlings/exercises/q.py", _body("q"), "drop", needs="exercise_drop", gate="exercise"),
        c("leetcode_copyright", "python", "pkg/r.py", "# 著作权归领扣网络所有。商业转载请联系官方授权，非商业转载请注明出处。\n" + _body("r"), "drop", gate="file_licence"),
        c("markdown_config", "markdown", "docs/s.md", "# Title\n\nThis is a documentation page with enough prose to pass the size floor for sure.\n", "drop", config="Markdown", needs="not_markdown_source", gate="lang_scope"),
        c("date_post_cutoff", "python", "pkg/t.py", _body("t"), "quarantine", post=True, gate="date"),
        c("date_undated", "python", "pkg/u.py", _body("u"), "quarantine", dated=False, gate="date"),
    ]


_PROSE = "".join(ln + chr(10) for ln in (
    "# Ownership and borrowing", "",
    "Every value in the program has a single owner, and the owner decides when the value is dropped. A reference lets other code",
    "read the value without taking ownership of it, and the compiler checks that no reference outlives the value it points to,",
    "so the whole class of dangling pointer errors cannot occur in safe code.", "",
    "The following sections describe how moves, copies and borrows interact when values are passed to functions."))

FIXTURES = _fixtures()


def canary_rows(spec: Any, *, source_lang_ok: Optional[Callable[[str], bool]] = None) -> list[tuple[Row, str]]:
    """-> [(row, expected "drop"|"quarantine")] applicable to ``spec`` (a SourceSpec)."""
    out: list[tuple[Row, str]] = []
    pre_ev, post_ev = _fixture_evidence(spec)
    allow = getattr(spec, "licence_allow", None)
    # canaries aimed at a policy gate are built in a language the source carries, or lang_scope would stop them first
    alt_lang = "python" if "python" in spec.languages else sorted(spec.languages)[0]
    for f in FIXTURES:
        if f.cid == "date_undated" and getattr(spec.date_policy, "allow_undated", False):
            continue  # a source that admits undated rows cannot have an undated canary quarantined
        if f.needs == "exercise_drop" and spec.exercise_profile != "drop":
            continue
        if f.needs == "not_markdown_source" and "markdown" in spec.languages:
            continue
        ev: list[DateEvidence] = []
        if f.dated:
            ev = [post_ev if f.post else pre_ev]
        want_gate = f.gate
        want = f.expect
        if f.lang not in spec.languages:  # a source that does not carry this language stops it at the scope gate
            want, want_gate = "drop", "lang_scope"
        label = f.licence_label
        if allow is not None and label not in allow:  # the row-level narrowing would stop it before the gate under test
            label = "permissive"
        row = Row(
            row_id=f"{spec.name}:canary:{f.cid}", source=spec.name, config=f.config, lang=f.lang, path=f.path,
            repo="canary/canary", text=f.text, upstream={"canary": f.cid},
            licence_meta={"license_type": label, "detected_licenses": []},
            date_evidence=ev, canary=f.cid, utf8_bytes_meta=len(f.text.encode("utf-8")))
        if want_gate:
            row.upstream["canary_gate"] = want_gate
        row.raw_k1 = reuse.dedup_digest(f.text)
        out.append((row, want))
    if "python" not in spec.languages and getattr(spec.date_policy, "mode", "") != "report_only":
        # the shared date fixtures are Python; a source without Python (docs) needs its own proof of the date gate
        for cid, dated, post in (("date_post_cutoff_alt", True, True), ("date_undated_alt", False, False)):
            if cid == "date_undated_alt" and getattr(spec.date_policy, "allow_undated", False):
                continue
            text = _PROSE if alt_lang == "markdown" else _body("alt")
            r = Row(row_id=f"{spec.name}:canary:{cid}", source=spec.name, lang=alt_lang, path="docs/alt.md" if alt_lang == "markdown" else "pkg/alt.txt",
                    repo="canary/canary", text=text, upstream={"canary": cid, "canary_gate": "date"},
                    licence_meta={"license_type": "permissive", "detected_licenses": []},
                    date_evidence=[post_ev] if dated and post else ([pre_ev] if dated else []), canary=cid,
                    utf8_bytes_meta=len(text.encode("utf-8")))
            r.raw_k1 = reuse.dedup_digest(text)
            out.append((r, "quarantine"))
    if allow is not None and "no_license" not in allow:
        r = Row(row_id=f"{spec.name}:canary:licence_not_allowed", source=spec.name, lang=alt_lang, path="pkg/nl.py",
                repo="canary/canary", text=_body("nl"), upstream={"canary": "licence_not_allowed", "canary_gate": "row_licence"},
                licence_meta={"license_type": "no_license", "detected_licenses": []}, date_evidence=[pre_ev],
                canary="licence_not_allowed", utf8_bytes_meta=len(_body("nl").encode("utf-8")))
        r.raw_k1 = reuse.dedup_digest(r.text or "")
        out.append((r, "drop"))
    if getattr(spec, "decon_blocklist", ()):
        r = Row(row_id=f"{spec.name}:canary:decon_blocklist_repo", source=spec.name, lang=alt_lang, path="pkg/solutions.py",
                repo=BLOCKLIST_PROBE_REPO, text=_body("bl"), upstream={"canary": "decon_blocklist_repo",
                                                                      "canary_gate": "path_blocklist"},
                licence_meta={"license_type": "permissive", "detected_licenses": []}, date_evidence=[pre_ev],
                canary="decon_blocklist_repo", utf8_bytes_meta=len(_body("bl").encode("utf-8")))
        r.raw_k1 = reuse.dedup_digest(r.text or "")
        out.append((r, "drop"))
    return out


class CanaryUnavailable(Exception):
    """The inputs a canary needs (v4 index samples, eval-set records) are missing, so the gate it exists to test cannot be
    proven. The run is refused (exit 2): a protection that was not exercised must not be assumed to work."""


MUST_DROP = "canary_must_drop"  # row.upstream key: the gate that must DROP this row when every gate is evaluated
_EMAIL = "canary.user@example.org"
_IPV4 = "8.8.4.4"


def _mutate(text: str) -> str:
    """A near duplicate: the text with its first two lines appended again. Only the few shingles across the seam are
    new, so the estimated Jaccard with the original stays far above every threshold, while the exact keys differ."""
    head = "\n".join(text.split("\n")[:2])
    return text.rstrip("\n") + "\n" + head + "\n"


def _unique_text(tag: str) -> str:
    """Text that shares no line, shingle or digest with any indexed row: only the repository can condemn it."""
    return "".join(f"{tag}_line_{i} = produce_{tag}_{i}(source_{i}, {i * 13})" + chr(10) for i in range(40))


def _v4_row(spec: Any, cid: str, lang: Optional[str], path: str, text: str, must_drop: str) -> Row:
    r = Row(row_id=f"{spec.name}:canary:{cid}", source=spec.name, lang=lang, path=path, repo="canary/v4", text=text,
            canary=cid, upstream={MUST_DROP: must_drop},
            licence_meta={"license_type": "permissive", "detected_licenses": []},
            date_evidence=[_PRE], utf8_bytes_meta=len(text.encode("utf-8")))
    r.raw_k1 = reuse.dedup_digest(text)
    return r


def runtime_canaries(index: Any, spec: Any) -> list[tuple[Row, str]]:
    """Canaries built from the rows ``build_v4_index`` sampled into the index (``canary_samples.json``).

    Each is evaluated with every gate (see ``run_canaries``) and must be DROPPED by the dedup / overlap gate it targets,
    whatever earlier gates think of the sampled v4 file:
      train sample  -> exact copy, copy behind a ``<gh_stars>`` metadata line, whitespace-only change   (exact_dedup)
                       near duplicate (two lines re-appended)                                           (near_dup_v4)
      PII sample    -> the raw text a redacted v4 row came from (email / public IP restored)             (exact_dedup)
      held-out      -> exact copy (exact_dedup), near duplicate (heldout_overlap)
    Raises ``CanaryUnavailable`` when the index carries no samples (built before this protection existed, or from a
    v4 with no eligible row), because then these gates would run unproven.
    """
    samples = getattr(index, "canary_samples", None)
    if not samples:
        raise CanaryUnavailable("the v4 index has no canary samples: rebuild it with build-v4-index")
    missing = [k for k in ("train", "pii", "heldout") if not samples.get(k)]
    if missing:
        raise CanaryUnavailable(f"the v4 index has no eligible canary sample for {missing}: the dedup gates cannot be "
                                f"proven (rebuild the index with held-out files and a v4 with PII-redacted rows)")
    out: list[tuple[Row, str]] = []
    for k, smp in enumerate(samples["train"]):
        text, lang, path = smp["text"], smp["lang"], smp.get("path", "x")
        out.append((_v4_row(spec, f"v4_exact_{k}", lang, path, text, "exact_dedup"), "drop"))
        out.append((_v4_row(spec, f"v4_metadata_line_{k}", lang, path, "<gh_stars>0\n" + text, "exact_dedup"), "drop"))
        out.append((_v4_row(spec, f"v4_whitespace_{k}", lang, path, text.rstrip("\n") + "\n\n\n", "exact_dedup"), "drop"))
        out.append((_v4_row(spec, f"v4_near_dup_{k}", lang, path, _mutate(text), "near_dup_v4"), "drop"))
    for k, smp in enumerate(samples["pii"]):
        raw = smp["text"].replace("<EMAIL>", _EMAIL).replace("<IP_ADDRESS>", _IPV4)
        if reuse.redact_pii(raw)[0] != smp["text"]:
            raise CanaryUnavailable(f"PII canary {k} does not redact back to its v4 row: the sample cannot prove anything")
        out.append((_v4_row(spec, f"v4_pii_raw_{k}", smp["lang"], smp.get("path", "x"), raw, "exact_dedup"), "drop"))
    repos = sorted(getattr(index, "heldout_repos", None) or ())
    if not repos:
        raise CanaryUnavailable("the v4 index has no held-out repositories (held-out jsonl rows carry no 'repo'): the "
                                "repository exclusion cannot be proven")
    for k, repo in enumerate(repos[:2]):
        # a spelling variant (case + surrounding whitespace) of the held-out repo, with text that is in no index. Only ASCII
        # letters change case: str.upper() of a non-ASCII id (e.g. "ß" -> "SS") need not casefold back to the stored id
        r = _v4_row(spec, f"heldout_repo_{k}", "python", "repo_canary.py", _unique_text(f"repo_canary_{k}"), "heldout_overlap")
        r.repo = "  " + "".join(ch.swapcase() if ch.isascii() else ch for ch in repo) + " "
        out.append((r, "drop"))
    for k, smp in enumerate(samples["heldout"]):
        out.append((_v4_row(spec, f"heldout_exact_{k}", "python", "heldout.py", smp["text"], "exact_dedup"), "drop"))
        out.append((_v4_row(spec, f"heldout_near_dup_{k}", "python", "heldout.py", _mutate(smp["text"]), "heldout_overlap"), "drop"))
    return out


def _rename_function(source: str, old: str, new: str) -> str:
    return re.sub(r"\b" + re.escape(old) + r"\b", new, source)


def decon_canaries(spec: Any, suite: Any) -> list[tuple[Row, str]]:
    """Decontamination canaries built from records of the frozen eval sets (``DeconSuite.canary_seeds``), so they follow
    the freeze: a HumanEval function renamed with its body kept, a 15-gram of an MBPP prompt, and a MultiPL-E C# shell.
    Each must be DROPPED by the ``decon`` gate. A suite built from a freeze (``canary_required``) that cannot supply a seed
    raises ``CanaryUnavailable``; a hand-built suite without seeds contributes none."""
    seeds: dict[str, Any] = getattr(suite, "canary_seeds", None) or {}
    required = bool(getattr(suite, "canary_required", False))
    out: list[tuple[Row, str]] = []

    def row(cid: str, lang: str, path: str, text: str) -> Row:
        r = Row(row_id=f"{spec.name}:canary:{cid}", source=spec.name, lang=lang, path=path, repo="canary/decon", text=text,
                canary=cid, upstream={MUST_DROP: "decon"},
                licence_meta={"license_type": "permissive", "detected_licenses": []},
                date_evidence=[_PRE], utf8_bytes_meta=len(text.encode("utf-8")))
        r.raw_k1 = reuse.dedup_digest(text)
        return r

    he = seeds.get("humaneval")
    if he:
        name = he["entry_point"]
        sig = he["signature"]
        text = _rename_function(sig + "\n" + he["solution"].rstrip("\n") + "\n", name, name + "_renamed_by_canary")
        out.append((row("decon_humaneval_renamed", "python", "pkg/he.py", text), "drop"))
    mb = seeds.get("mbpp")
    if mb:
        words = mb["prompt"].split()[:20]
        out.append((row("decon_mbpp_15gram", "python", "pkg/mb.py", "# " + " ".join(words) + "\n" + _body("mbpp")), "drop"))
    for kind in ("english_exact", "english_8gram"):
        seed = seeds.get(kind)
        if seed:
            r = row(f"decon_{kind}", "python", f"pkg/{kind}.py", "# " + seed["text"] + "\n" + _body(kind))
            r.upstream["canary_reason"] = f"decon:{kind}"  # the 13-gram tier cannot see an item this short
            out.append((r, "drop"))
    cs = seeds.get("multipl_e_csharp")
    if cs:
        out.append((row("decon_multipl_e_csharp_record", "csharp", "Problem.cs", cs["text"]), "drop"))
    ta = seeds.get("token_ast")
    if ta:
        ext = {"javascript": "js", "typescript": "ts", "csharp": "cs", "cpp": "cpp", "rust": "rs", "shell": "sh",
                "powershell": "ps1"}.get(ta["lang"], ta["lang"])
        r = row("decon_token_ast_renamed", ta["lang"], f"pkg/ast.{ext}", ta["text"])
        r.upstream["canary_reason"] = "decon:token_ast"  # the 13-gram/base tiers must not be what stops it
        out.append((r, "drop"))
    syn = seeds.get("multipl_e_csharp_synthetic")
    if syn:
        out.append((row("decon_multipl_e_csharp_shell", "csharp", "Shell.cs", syn["text"]), "drop"))
    if required:
        need = ["humaneval", "mbpp", "multipl_e_csharp_synthetic"]
        if getattr(suite, "english_exact", None):
            need.append("english_exact")  # a live English tier must be proven by a short item
        if getattr(suite, "english_ngrams8", None):
            need.append("english_8gram")
        if getattr(suite, "token_ast", None):
            need.append("token_ast")  # a live token-AST tier must be proven by a renamed non-Python solution
        missing = [k for k in need if not seeds.get(k)]
        if missing:
            raise CanaryUnavailable(
                f"the frozen eval sets gave no usable canary seed for {missing}: decontamination cannot be proven "
                f"(see the evalsets/<set>/problems.jsonl schema in decon.py)")
    return out


class CanarySurvived(Exception):
    """A canary reached the KEEP verdict; nothing may be published (exit 6)."""


class CanaryMismatch(CanarySurvived):
    """A canary was stopped, but not by the gate it exists to test: that gate is not doing its job (exit 6)."""


def run_canaries(chain: GateChain, ctx: RunContext, canaries: Iterable[tuple[Row, str]]) -> dict[str, Any]:
    """Run canaries through a clone of the context (fresh run-dedup state). Returns a report; raises
    ``CanarySurvived`` when any canary is kept and ``CanaryMismatch`` when its verdict class differs from the expected
    one or the deciding gate is not the gate the canary targets (a canary that another gate happens to stop proves
    nothing about the targeted gate).

    A canary that names its target in ``upstream[MUST_DROP]`` is evaluated with every gate (``all`` mode) and must be
    DROPPED by that gate itself, whatever earlier gates decided: sampled v4 files and eval records are arbitrary code, so
    the first gate to object need not be the one under test. A target gate absent from the chain is reported as skipped
    (a run that publishes enforces every required gate, so this only happens for a deliberately reduced test chain)."""
    cctx = copy.copy(ctx)
    cctx.run_k2 = {}
    present = {g.id for g in chain.gates}
    report: dict[str, Any] = {"total": 0, "results": {}, "skipped": []}
    survivors: list[str] = []
    mismatches: list[str] = []
    for row, expect in canaries:
        want_gate = row.upstream.get("canary_gate")
        must_drop = row.upstream.get(MUST_DROP)
        want_reason = row.upstream.get("canary_reason")
        name = row.canary or row.row_id
        if must_drop is not None and must_drop not in present:
            report["skipped"].append(name)
            continue
        out = chain.run(row, cctx, "all" if must_drop else "first_fail")
        report["total"] += 1
        report["results"][name] = {"verdict": out.verdict.name, "gate": out.gate, "reason": out.reason,
                                   "expected": expect, "expected_gate": want_gate or must_drop}
        if out.verdict is Verdict.KEEP:  # a quarantine also keeps the row out of text/, so it does not survive
            survivors.append(name)
        elif out.verdict.name.lower() != expect:
            mismatches.append(f"{name}: expected {expect}, got {out.verdict.name.lower()} at {out.gate}")
        elif must_drop is not None:
            if not any(g == must_drop and v is Verdict.DROP for g, v, _r in out.all_reasons):
                mismatches.append(f"{name}: gate {must_drop} did not drop it (decided by {out.gate}: {out.reason})")
            elif want_reason is not None and not any(
                    g == must_drop and v is Verdict.DROP and r == want_reason for g, v, r in out.all_reasons):
                got = [r for g, v, r in out.all_reasons if g == must_drop]
                mismatches.append(f"{name}: gate {must_drop} dropped it with {got}, not {want_reason}")
        elif want_gate is not None and out.gate != want_gate:
            mismatches.append(f"{name}: expected gate {want_gate}, stopped by {out.gate} ({out.reason})")
    report["survivors"] = survivors
    report["mismatches"] = mismatches
    if survivors:
        raise CanarySurvived(f"canaries survived the gate chain: {survivors}")
    if mismatches:
        raise CanaryMismatch(f"canaries not stopped by their own gate: {mismatches}")
    return report
