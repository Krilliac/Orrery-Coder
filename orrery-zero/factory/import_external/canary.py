"""Canaries: synthetic bad rows injected at intake through the same gate chain. None may survive to C2.

All fixtures are synthetic (no copied proprietary text). The EICAR marker is assembled at run time so this
source file is not itself an antivirus test hit. JavaScript/other tree-sitter canaries are not built in:
whether a grammar exists is environment-dependent, so those are exercised in tests with an injected parser.
"""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from . import reuse
from .framework import DateEvidence, GateChain, Row, RunContext, Verdict

_PRE = DateEvidence("canary_pre", datetime(2020, 1, 1, tzinfo=timezone.utc), True, "canary")
_POST = DateEvidence("canary_post", datetime(2024, 1, 1, tzinfo=timezone.utc), True, "canary")
_EICAR = "X5O!P%@AP[4\\PZX54(P^)7CC)7}$" + "EICAR" + "-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*"


def _body(tag: str) -> str:
    return (f"def compute_{tag}(values, scale):\n    total = 0\n    for item in values:\n"
            f"        total += item * scale\n    return total\n\n\ndef report_{tag}(values):\n"
            f"    return compute_{tag}(values, 2) + len(values)\n")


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
        c("home_path", "python", "pkg/i.py", py("i") + "\nCONF = '/home/someuser/project/conf.ini'\n", "drop", gate="hygiene"),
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


FIXTURES = _fixtures()


def canary_rows(spec: Any, *, source_lang_ok: Optional[Callable[[str], bool]] = None) -> list[tuple[Row, str]]:
    """-> [(row, expected "drop"|"quarantine")] applicable to ``spec`` (a SourceSpec)."""
    out: list[tuple[Row, str]] = []
    for f in FIXTURES:
        if f.needs == "exercise_drop" and spec.exercise_profile != "drop":
            continue
        if f.needs == "not_markdown_source" and "markdown" in spec.languages:
            continue
        ev: list[DateEvidence] = []
        if f.dated:
            ev = [_POST if f.post else _PRE]
        want_gate = f.gate
        want = f.expect
        if f.lang not in spec.languages:  # a source that does not carry this language stops it at the scope gate
            want, want_gate = "drop", "lang_scope"
        row = Row(
            row_id=f"{spec.name}:canary:{f.cid}", source=spec.name, config=f.config, lang=f.lang, path=f.path,
            repo="canary/canary", text=f.text, upstream={"canary": f.cid},
            licence_meta={"license_type": f.licence_label, "detected_licenses": []},
            date_evidence=ev, canary=f.cid, utf8_bytes_meta=len(f.text.encode("utf-8")))
        if want_gate:
            row.upstream["canary_gate"] = want_gate
        row.raw_k1 = reuse.dedup_digest(f.text)
        out.append((row, want))
    return out


def runtime_canaries(v4_raw_dir: Path, spec: Any, seed: int, n: int = 5) -> list[tuple[Row, str]]:
    """Rows sampled by seeded hash from v4 raw: exact duplicates (plain, metadata-line, PII-redacted, mutated)."""
    rows: list[tuple[Row, dict[str, Any]]] = []
    files = sorted(Path(v4_raw_dir).glob("*.jsonl"))
    cands: list[tuple[int, str, dict[str, Any]]] = []
    for p in files:
        with open(p, "rb") as fh:
            for line in fh:
                if line.strip():
                    d = json.loads(line)
                    key = int.from_bytes(hashlib.sha256(f"{seed}|{p.stem}|{d.get('sha1', '')}|{len(cands)}".encode()).digest()[:8], "big")
                    cands.append((key, p.stem, d))
    cands.sort(key=lambda t: t[0])
    out: list[tuple[Row, str]] = []
    for k, (_key, lang, d) in enumerate(cands[:n]):
        text = d["text"]
        variants = [("exact", text)]
        if k == 0:
            variants.append(("metadata_line", "<gh_stars>0\n" + text))
        if k == 1 and text.endswith("\n"):
            variants.append(("trailing_ws", text + "\n\n"))
        for kind, t in variants:
            r = Row(row_id=f"{spec.name}:canary:v4_{kind}_{k}", source=spec.name, lang=lang, path=d.get("path", "x"),
                    repo="canary/v4", text=t, canary=f"v4_{kind}_{k}",
                    licence_meta={"license_type": "permissive", "detected_licenses": []},
                    date_evidence=[_PRE], utf8_bytes_meta=len(t.encode("utf-8")))
            r.raw_k1 = reuse.dedup_digest(t)
            out.append((r, "drop"))
    return out


class CanarySurvived(Exception):
    """A canary reached the KEEP verdict; nothing may be published (exit 6)."""


class CanaryMismatch(CanarySurvived):
    """A canary was stopped, but not by the gate it exists to test: that gate is not doing its job (exit 6)."""


def run_canaries(chain: GateChain, ctx: RunContext, canaries: Iterable[tuple[Row, str]]) -> dict[str, Any]:
    """Run canaries through a clone of the context (fresh run-dedup state). Returns a report; raises
    ``CanarySurvived`` when any canary is kept and ``CanaryMismatch`` when its verdict class differs from the expected
    one or the deciding gate is not the gate the canary targets (a canary that another gate happens to stop proves
    nothing about the targeted gate)."""
    cctx = copy.copy(ctx)
    cctx.run_k2 = {}
    report: dict[str, Any] = {"total": 0, "results": {}}
    survivors: list[str] = []
    mismatches: list[str] = []
    for row, expect in canaries:
        want_gate = row.upstream.get("canary_gate")
        out = chain.run(row, cctx, "first_fail")
        name = row.canary or row.row_id
        report["total"] += 1
        report["results"][name] = {"verdict": out.verdict.name, "gate": out.gate, "reason": out.reason,
                                   "expected": expect, "expected_gate": want_gate}
        if out.verdict is Verdict.KEEP:  # a quarantine also keeps the row out of text/, so it does not survive
            survivors.append(name)
        elif out.verdict.name.lower() != expect:
            mismatches.append(f"{name}: expected {expect}, got {out.verdict.name.lower()} at {out.gate}")
        elif want_gate is not None and out.gate != want_gate:
            mismatches.append(f"{name}: expected gate {want_gate}, stopped by {out.gate} ({out.reason})")
    report["survivors"] = survivors
    report["mismatches"] = mismatches
    if survivors:
        raise CanarySurvived(f"canaries survived the gate chain: {survivors}")
    if mismatches:
        raise CanaryMismatch(f"canaries not stopped by their own gate: {mismatches}")
    return report
