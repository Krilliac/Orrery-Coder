"""O02-02 regression tests: WITH clauses, exact SPDX ids (no open prefixes), row gate on compound ids / empty metadata.

Cycle 2 (security review of 5f5fbe5): malformed expressions never admitted by the row gate, NFKC and non-ASCII
characters in expressions, notice_required from the admitting evaluation, OR election only among recognised ids,
exact SPDX variants of BSD/CC-BY, header phrases behind format characters or fullwidth letters."""
from __future__ import annotations

import re
import unicodedata

import pytest

from import_external.framework import Row, RunContext, Verdict
from import_external.licence import FileLicenceScanner, LicencePolicy, RowLicenceGate, SourceBlocked

POL = LicencePolicy()
SCAN = FileLicenceScanner(POL, texts={})


def _scan(expr: str):
    return SCAN.scan(f"// SPDX-License-Identifier: {expr}\nint x = 1;\n", "c", None)


def _row_gate(meta):
    return RowLicenceGate().check(Row(row_id="1", source="s", licence_meta=meta), RunContext(licence_policy=POL))


# ---- WITH exceptions ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("expr,reason", [
    ("Apache-2.0 WITH Commons-Clause", "restricted_spdx"),
    ("MIT WITH No-AI-Training", "no_training_terms"),
    ("MIT WITH NoAI-1.0", "no_training_terms"),
    ("MIT WITH NonCommercial-Exception", "restricted_spdx"),
])
def test_restrictive_with_exception_drops(expr, reason):
    assert POL.evaluate_file_expression(expr)[0] == reason
    assert _scan(expr).drop_reason == reason
    with pytest.raises(SourceBlocked):
        POL.check_dataset(expr)


@pytest.mark.parametrize("expr", ["MIT WITH Weird-Exception-1.0", "Apache-2.0 WITH Some-Custom-Exception"])
def test_unknown_with_exception_quarantines(expr):
    assert POL.evaluate_file_expression(expr)[0] == "unknown_spdx"
    s = _scan(expr)
    assert s.drop_reason is None and s.quarantine_reason == "licence_unknown_spdx"
    with pytest.raises(SourceBlocked, match="unresolved"):
        POL.check_dataset(expr)


@pytest.mark.parametrize("expr", [
    "Apache-2.0 WITH LLVM-exception", "GPL-2.0-only WITH Classpath-exception-2.0", "MIT WITH GCC-exception-3.1",
])
def test_benign_with_exception_keeps_the_licence_class(expr):
    base = expr.split(" WITH ")[0]
    assert POL.classify_expression(expr)[0] == POL.classify_expression(base)[0]
    assert POL.evaluate_file_expression(expr)[0] == POL.evaluate_file_expression(base)[0]


def test_benign_with_exception_on_permissive_allows():
    assert POL.evaluate_file_expression("Apache-2.0 WITH LLVM-exception")[0] is None
    s = _scan("Apache-2.0 WITH LLVM-exception")
    assert s.drop_reason is None and s.quarantine_reason is None
    assert POL.check_dataset("Apache-2.0 WITH LLVM-exception") == "permissive"


# ---- exact ids, explicit drop list ----------------------------------------------------------------------------

@pytest.mark.parametrize("lic", ["BSD-3-Clause-No-Military-License", "BSD-3-Clause-No-Nuclear-License",
                                 "BSD-3-Clause-No-Nuclear-Warranty", "BSD-3-Clause-NonCommercial", "CC-BY-4.0-NC",
                                 "CC-BY-NC-4.0", "CC-BY-ND-4.0"])
def test_restricted_bsd_and_cc_ids_drop(lic):
    assert POL.classify_id(lic) == "restricted_other"
    assert _scan(lic).drop_reason == "restricted_spdx"


@pytest.mark.parametrize("lic", ["bsd-anything", "cc-by-whatever", "BSD-9-Clause", "CC-BY-3.0-XX", "BSD"])
def test_open_prefixes_no_longer_allow(lic):
    assert POL.classify_id(lic) == "unknown"
    assert _scan(lic).quarantine_reason == "licence_unknown_spdx"


@pytest.mark.parametrize("lic,cls", [("MIT", "permissive"), ("Apache-2.0", "permissive"), ("BSD-3-Clause", "permissive"),
                                     ("BSD-2-Clause", "permissive"), ("CC-BY-4.0", "attribution"),
                                     ("CC-BY-3.0", "attribution"), ("CC0-1.0", "permissive")])
def test_exact_allow_ids(lic, cls):
    assert POL.classify_id(lic) == cls
    s = _scan(lic)
    assert s.drop_reason is None and s.quarantine_reason is None
    assert POL.check_dataset("MIT OR Apache-2.0") == "permissive"


# ---- RowLicenceGate ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("ids", [["BSD-3-Clause AND GPL-3.0"], ["CC-BY-4.0 AND GPL-3.0"], ["GPL v2"],
                                 ["MIT", "BSD-3-Clause-No-Military-License"]])
def test_row_gate_compound_with_copyleft_or_restricted_drops(ids):
    assert _row_gate({"license_type": "permissive", "detected_licenses": ids}).verdict is Verdict.DROP


@pytest.mark.parametrize("ids", [["MIT WITH Weird-Exception-1.0"], ["Something Unknown"]])
def test_row_gate_unknown_compound_quarantines(ids):
    assert _row_gate({"detected_licenses": ids}).verdict is Verdict.QUARANTINE


@pytest.mark.parametrize("meta", [{}, {"license_type": None, "detected_licenses": []},
                                  {"license_type": "", "detected_licenses": []}, {"detected_licenses": [""]},
                                  {"detected_licenses": ["  "]}, {"license_type": 5}])
def test_row_gate_empty_metadata_quarantines(meta):
    assert _row_gate(meta).verdict is Verdict.QUARANTINE


def test_row_gate_none_metadata_quarantines():
    r = Row(row_id="1", source="s")
    r.licence_meta = None  # type: ignore[assignment]
    assert RowLicenceGate().check(r, RunContext(licence_policy=POL)).verdict is Verdict.QUARANTINE


@pytest.mark.parametrize("meta", [
    {"license_type": "permissive", "detected_licenses": ["MIT"]},
    {"license_type": "permissive", "detected_licenses": ["MIT OR Apache-2.0"]},
    {"license_type": "permissive", "detected_licenses": ["Apache-2.0 WITH LLVM-exception"]},
    {"license_type": "permissive", "detected_licenses": ["BSD-3-Clause"]},
    {"license_type": "no_license", "detected_licenses": []},
    {"license_type": "permissive", "detected_licenses": []},
])
def test_row_gate_allow_cases(meta):
    assert _row_gate(meta).verdict is Verdict.KEEP



# ---- cycle 2: malformed expressions are never admitted by the row gate ------------------------------------------

def _not_kept(meta):
    r = _row_gate(meta)
    return r.verdict in (Verdict.DROP, Verdict.QUARANTINE), r


@pytest.mark.parametrize("expr", [
    "MIT AND GNU General Public License", "MIT, GNU General Public License",
    "MIT and the GNU General Public License version 3", "MIT GNU General Public License v3",
    "MIT or the GNU General Public License",
])
def test_gpl_prose_in_an_id_drops_as_copyleft(expr):
    ok, r = _not_kept({"detected_licenses": [expr]})
    assert ok, (expr, r)
    assert r.verdict is Verdict.DROP and r.reason == "copyleft_id", (expr, r)
    assert POL.evaluate_file_expression(expr)[0] == "copyleft_spdx"
    assert _scan(expr).drop_reason is not None


@pytest.mark.parametrize("expr", [
    "MIT WITH", "MIT AND", "MIT OR", "MIT WITH WITH", "MIT License", "MIT/Apache-2.0", "MIT, CC-BY-4.0",
    "MIT Apache-2.0", "MIT 2.0 only later",
])
def test_malformed_expression_quarantines(expr):
    r = _row_gate({"detected_licenses": [expr]})
    assert r.verdict is Verdict.QUARANTINE, (expr, r)
    assert POL.evaluate_file_expression(expr)[0] == "unknown_spdx"
    s = _scan(expr)
    assert s.drop_reason is None and s.quarantine_reason == "licence_unknown_spdx", (expr, s)


@pytest.mark.parametrize("expr", ["MIT", "ISC", "Zlib", "Unlicense", "CC0-1.0", "MIT OR Apache-2.0"])
def test_well_formed_permissive_expression_is_kept_with_notice(expr):
    meta = {"detected_licenses": [expr]}
    r = _row_gate(meta)
    assert r.verdict is Verdict.KEEP, (expr, r)
    assert meta.get("notice_required") is True
    assert POL.evaluate_file_expression(expr)[0] is None
    s = _scan(expr)
    assert s.drop_reason is None and s.quarantine_reason is None


# ---- cycle 2: non-ASCII characters (NFKC, then anything outside the syntax is malformed) -------------------------

@pytest.mark.parametrize("expr,reason", [
    ("Apache-2.0 \uff37\uff29\uff34\uff28 "
     "\uff23\uff4f\uff4d\uff4d\uff4f\uff4e\uff53\uff0d\uff23\uff4c\uff41\uff55\uff53\uff45",
     "restricted_spdx"),  # fullwidth "WITH Commons-Clause"
    ("MIT \uff2e\uff23", "restricted_spdx"),  # fullwidth NC
    ("MIT \uff21\uff2e\uff24 \uff27\uff30\uff2c\uff0d\uff13\uff0e\uff10", "copyleft_spdx"),  # fullwidth "AND GPL-3.0"
    ("MIT \u4ec5\u9650\u975e\u5546\u4e1a\u7528\u9014", "unknown_spdx"),  # Chinese: non-commercial use only
    ("MIT \U0001d40d\U0001d402", "restricted_spdx"),  # mathematical bold NC
    ("MIT \u00e9", "unknown_spdx"),
    ("Apache-2.0 OR \uff27\uff30\uff2c", "copyleft_disjunction"),  # fullwidth GPL (a copyleft alternative: drop)
    ("CC-BY-4.0 \uff2e\uff23", "restricted_spdx"),
    ("CC-BY-4.0 \uff2e\uff24", "restricted_spdx"),
])
def test_non_ascii_expression_is_never_kept(expr, reason):
    assert POL.evaluate_file_expression(expr)[0] == reason, expr
    r = _row_gate({"detected_licenses": [expr]})
    assert r.verdict is (Verdict.QUARANTINE if reason == "unknown_spdx" else Verdict.DROP), (expr, r)
    with pytest.raises(SourceBlocked):
        POL.check_dataset(expr)
    s = _scan(expr)
    if reason == "unknown_spdx":
        assert s.drop_reason is None and s.quarantine_reason == "licence_unknown_spdx", (expr, s)
    else:
        assert s.drop_reason == reason, (expr, s)


def test_zero_width_space_between_ids_still_drops():
    assert POL.evaluate_file_expression("MIT\u200bOR\u200bGPL-3.0")[0] == "copyleft_disjunction"
    assert _row_gate({"detected_licenses": ["MIT\u200bOR\u200bGPL-3.0"]}).verdict is Verdict.DROP


# ---- cycle 2: notice_required comes from the evaluation that admitted the row ------------------------------------

_ID_TOKEN = re.compile(r"[A-Za-z0-9.+_:\-]+")


def _carries_notice_licence(meta) -> bool:
    """Any permissive or attribution licence named by the row: the label or any id-like token of any detected id."""
    lab = meta.get("license_type")
    if isinstance(lab, str) and lab.strip().lower() in ("permissive", "attribution"):
        return True
    ids = meta.get("detected_licenses") or []
    ids = [ids] if isinstance(ids, str) else ids
    if not isinstance(ids, (list, tuple)):
        return False
    for i in ids:
        for tok in _ID_TOKEN.findall(unicodedata.normalize("NFKC", str(i))):
            if POL.classify_id(tok) in ("permissive", "attribution"):
                return True
    return False


def _assert_notice_invariant(meta):
    meta = dict(meta)
    r = _row_gate(meta)
    if r.verdict is Verdict.KEEP and _carries_notice_licence(meta):
        assert meta.get("notice_required") is True, (meta, r)


@pytest.mark.parametrize("meta", [
    {"detected_licenses": ["MIT License"], "license_type": "permissive"},
    {"detected_licenses": ["MIT/Apache-2.0"]},
    {"detected_licenses": ["MIT, CC-BY-4.0"]},
])
def test_kept_permissive_row_always_requires_the_notice(meta):
    _assert_notice_invariant(meta)


@pytest.mark.parametrize("meta", [
    {"detected_licenses": [], "license_type": "permissive"},
    {"detected_licenses": [], "license_type": "attribution"},
    {"detected_licenses": ["none"], "license_type": "permissive"},
])
def test_admitted_permissive_or_attribution_sets_notice(meta):
    meta = dict(meta)
    r = _row_gate(meta)
    assert r.verdict is Verdict.KEEP, (meta, r)
    assert meta.get("notice_required") is True, meta


_INVARIANT_CORPUS = [
    "MIT License", "MIT/Apache-2.0", "MIT, CC-BY-4.0", "MIT", "MIT OR Apache-2.0", "MIT AND CC-BY-4.0",
    "Apache-2.0 WITH LLVM-exception", "CC-BY-4.0", "CC-BY-3.0-US", "BSD-2-Clause-Views", "MIT AND no_license",
    "MIT OR CC-BY-NC-4.0", "MIT OR LicenseRef-NC", "Apache-2.0 AND MIT", "((MIT))", "\uff2d\uff29\uff34", "M\u200bIT",
    "MIT OR Proprietary", "MIT WITH", "MIT Apache-2.0", "MIT 2.0 only later", "Unlicense", "CC0-1.0", "none",
]


def test_notice_invariant_over_the_review_corpus():
    for expr in _INVARIANT_CORPUS:
        for lab in (None, "permissive", "attribution", "no_license", ""):
            meta = {"detected_licenses": [expr]}
            if lab is not None:
                meta["license_type"] = lab
            _assert_notice_invariant(meta)


# ---- cycle 2: OR elects only among recognised ids (as licence_v5) -----------------------------------------------

@pytest.mark.parametrize("expr,reason", [
    ("MIT OR Proprietary", "unknown_spdx"), ("Proprietary OR MIT", "unknown_spdx"),
    ("MIT WITH Commons-Clause OR Apache-2.0", "restricted_spdx"), ("Apache-2.0 OR MIT-NC", "restricted_spdx"),
])
def test_or_with_an_unrecognised_alternative_elects_nothing(expr, reason):
    assert POL.evaluate_file_expression(expr)[0] == reason, expr
    r = _row_gate({"detected_licenses": [expr]})
    assert r.verdict is (Verdict.QUARANTINE if reason == "unknown_spdx" else Verdict.DROP), (expr, r)
    with pytest.raises(SourceBlocked):
        POL.check_dataset(expr)


@pytest.mark.parametrize("expr", ["MIT OR Apache-2.0", "MIT OR CC-BY-4.0", "CC0-1.0 OR MIT",
                                  "MIT OR Apache-2.0 WITH LLVM-exception", "MIT OR (Apache-2.0 AND CC-BY-4.0)"])
def test_or_among_admitted_ids_still_elects(expr):
    assert POL.evaluate_file_expression(expr)[0] is None, expr
    meta = {"detected_licenses": [expr]}
    assert _row_gate(meta).verdict is Verdict.KEEP and meta.get("notice_required") is True
    s = _scan(expr)
    assert s.drop_reason is None and s.quarantine_reason is None


# ---- cycle 2: exact SPDX variants of BSD and CC-BY (no prefixes) -------------------------------------------------

@pytest.mark.parametrize("lic,cls", [
    ("BSD-2-Clause-Views", "permissive"), ("BSD-3-Clause-Open-MPI", "permissive"), ("BSD-3-Clause-HP", "permissive"),
    ("BSD-3-Clause-Sun", "permissive"), ("BSD-Advertising-Acknowledgement", "permissive"),
    ("CC-BY-3.0-US", "attribution"), ("CC-BY-3.0-DE", "attribution"), ("CC-BY-3.0-IGO", "attribution"),
    ("CC-BY-2.5-AU", "attribution"),
])
def test_exact_spdx_variants_are_allowed(lic, cls):
    assert POL.classify_id(lic) == cls
    assert POL.check_dataset(lic) == cls
    meta = {"detected_licenses": [lic]}
    assert _row_gate(meta).verdict is Verdict.KEEP and meta.get("notice_required") is True
    s = _scan(lic)
    assert s.drop_reason is None and s.quarantine_reason is None


# ---- cycle 2: header phrases behind format characters or fullwidth letters ---------------------------------------

@pytest.mark.parametrize("head", [
    "/* GNU\u200bGeneral Public License v3 */", "/* G\u200bNU General Public License */",
    "/* \uff27\uff2e\uff35 General Public License */", "/* GNU General\u2060Public License */",
])
@pytest.mark.parametrize("lang", ["c", "python"])
def test_header_phrase_with_format_or_fullwidth_characters_drops(head, lang):
    text = head.replace("/*", "#").replace("*/", "") if lang == "python" else head
    s = SCAN.scan(text + "\nx = 1\n", lang, None)
    assert s.drop_reason == "copyleft_header", (head, lang, s)


# ---- cycle 3: OR elects only among admitted classes; copyleft detection survives restriction markers --------------

RELAX = LicencePolicy(copyleft_disjunction="allow_if_permissive_option")


@pytest.mark.parametrize("expr,reason", [
    # a copyleft id carrying a restriction marker (it was elected past as restricted_other)
    ("MIT OR GPL-3.0-NC", "restricted_spdx"), ("Apache-2.0 OR LGPL-2.1-nd", "restricted_spdx"),
    ("MIT OR GPL-3.0-only-noncommercial", "restricted_spdx"), ("MIT OR CC-BY-NC-SA-4.0", "restricted_spdx"),
    # a LicenseRef naming a copyleft (or NC share-alike) licence
    ("MIT OR LicenseRef-GPL-3.0", "copyleft_disjunction"), ("MIT OR LicenseRef-GPL", "copyleft_disjunction"),
    ("MIT OR DocumentRef-x:LicenseRef-GPL", "copyleft_disjunction"),
    ("MIT OR LicenseRef-GNU-General-Public-License", "copyleft_disjunction"),
    ("MIT OR LicenseRef-MPL-2.0", "copyleft_disjunction"),
    ("MIT OR LicenseRef-scancode-gpl-2.0-plus-ekiga-exception", "copyleft_disjunction"),
    ("Apache-2.0 OR LicenseRef-scancode-lgpl-2.1-plus-linking", "copyleft_disjunction"),
    ("MIT OR LicenseRef-scancode-agpl-3.0-plus", "copyleft_disjunction"),
    ("MIT OR LicenseRef-scancode-cc-by-nc-sa-4.0", "restricted_spdx"),
])
def test_or_never_elects_past_copyleft_or_restricted(expr, reason):
    assert POL.evaluate_file_expression(expr)[0] == reason, expr
    r = _row_gate({"detected_licenses": [expr]})
    assert r.verdict is Verdict.DROP, (expr, r)
    s = _scan(expr)
    assert s.drop_reason == reason, (expr, s)
    with pytest.raises(SourceBlocked):
        POL.check_dataset(expr)


@pytest.mark.parametrize("expr", ["MIT OR GPL-3.0-NC", "Apache-2.0 OR LGPL-2.1-nd", "MIT OR GPL-3.0-only-noncommercial",
                                  "MIT OR CC-BY-NC-SA-4.0", "MIT OR LicenseRef-scancode-cc-by-nc-sa-4.0"])
def test_restricted_copyleft_alternative_drops_even_with_the_relaxed_disjunction(expr):
    assert RELAX.evaluate_file_expression(expr)[0] == "restricted_spdx", expr
    r = RowLicenceGate().check(Row(row_id="1", source="s", licence_meta={"detected_licenses": [expr]}),
                               RunContext(licence_policy=RELAX))
    assert r.verdict is Verdict.DROP, (expr, r)


@pytest.mark.parametrize("expr,reason", [
    ("MIT OR CC-BY-NC-4.0", "restricted_spdx"), ("MIT OR LicenseRef-NC", "restricted_spdx"),
    ("MIT OR BUSL-1.1", "restricted_spdx"), ("MIT OR JSON", "restricted_spdx"),
    ("MIT OR Elastic-2.0", "restricted_spdx"),
    ("MIT OR OFL-1.1", "restricted_spdx"), ("MIT OR LicenseRef-Proprietary", "unknown_spdx"),
    ("MIT OR LicenseRef-x", "unknown_spdx"), ("MIT OR LicenseRef-MIT", "unknown_spdx"), ("MIT OR NONE", "unknown_spdx"),
])
def test_or_with_a_non_admitted_alternative_is_never_kept(expr, reason):
    assert POL.evaluate_file_expression(expr)[0] == reason, expr
    r = _row_gate({"detected_licenses": [expr]})
    assert r.verdict is (Verdict.QUARANTINE if reason == "unknown_spdx" else Verdict.DROP), (expr, r)
    s = _scan(expr)
    if reason == "unknown_spdx":
        assert s.drop_reason is None and s.quarantine_reason == "licence_unknown_spdx", (expr, s)
    else:
        assert s.drop_reason == reason, (expr, s)
    with pytest.raises(SourceBlocked):
        POL.check_dataset(expr)


def test_dataset_or_with_copyleft_follows_the_disjunction_policy():
    with pytest.raises(SourceBlocked):
        POL.check_dataset("MIT OR GPL-3.0")
    with pytest.raises(SourceBlocked):  # the relaxed option never elects past copyleft
        RELAX.check_dataset("MIT OR GPL-3.0")


# ---- cycle 3: refused format characters, over-long row ids, GATE_VERSION -----------------------------------------

@pytest.mark.parametrize("expr", ["MIT \U000e004e\U000e0043", "MIT\U000e007f", "MIT\U000e0001", "MIT\u2062",
                                  "MIT\u180e", "MIT\U000e0020OR\U000e0020Apache-2.0"])
def test_refused_format_character_quarantines(expr):
    assert POL.evaluate_file_expression(expr)[0] == "unknown_spdx", expr
    assert _row_gate({"detected_licenses": [expr]}).verdict is Verdict.QUARANTINE
    assert _scan(expr).quarantine_reason == "licence_unknown_spdx"


@pytest.mark.parametrize("expr", ["\u200fMIT\u200e", "M\u200bIT", "MIT\u00ad", "\ufeffMIT", "\u2066MIT\u2069"])
def test_tolerated_format_character_is_removed(expr):
    assert POL.evaluate_file_expression(expr)[0] is None, expr
    assert _row_gate({"detected_licenses": [expr]}).verdict is Verdict.KEEP


@pytest.mark.parametrize("ids", [["MIT" + " " * 600], ["(" * 20 + "MIT" + ")" * 20 + " " * 480], ["MIT", "MIT " * 200]])
def test_row_gate_quarantines_an_over_long_id(ids):
    r = _row_gate({"detected_licenses": ids, "license_type": "permissive"})
    assert r.verdict is Verdict.QUARANTINE and r.reason == "licence_unknown", r


def test_gate_version_bumped_for_the_licence_changes():
    import import_external
    assert import_external.GATE_VERSION == "import-gate-1.4.0"


# ---- cycle 3: bare-token and no-training scans read the NFKC views ----------------------------------------------

@pytest.mark.parametrize("text,reason", [
    ("// Licensed under the \uff27\uff30\uff2c v3\nint x;\n", "copyleft_header"),
    ("int y;\nint z;\n// Licensed under the \uff27\uff30\uff2c v3\nint x;\n", "copyleft_header"),
    ("// \uff2e\uff4f \uff21\uff29 training\nint x;\n", "no_training_terms"),
    ("int y;\n/* \uff2e\uff4f\u200b \uff21\uff29 training */\nint x;\n", "no_training_terms"),
])
def test_fullwidth_bare_token_and_no_training_terms_drop(text, reason):
    assert SCAN.scan(text, "c", None).drop_reason == reason, text
    py = text.replace("//", "#").replace("/*", "#").replace("*/", "").replace("int ", "")
    assert SCAN.scan(py, "python", None).drop_reason == reason, py


def test_dataset_terms_no_training_reads_nfkc():
    from import_external.licence import NoTrainingScanner
    assert NoTrainingScanner.hits("\uff2e\uff4f \uff21\uff29 training")


# ---- cycle 3: an unclassified SPDX line stays visible to the bare-token scan (mechanism) --------------------------

def test_unclassified_spdx_line_stays_visible_to_the_bare_token_scan():
    tail = "def f(x):\n    return x + 1\n"
    # classified (benign exception): the SPDX line is removed before the token scans, so "GPL" in it is not evidence
    ok = SCAN.scan("# SPDX-License-Identifier: MIT WITH Qt-GPL-exception-1.0\n" + tail, "python", None)
    assert ok.drop_reason is None and ok.quarantine_reason is None, ok
    # unclassified (unknown exception): the line stays, and the bare-token scan drops the file on its "GPL"
    bad = SCAN.scan("# SPDX-License-Identifier: MIT WITH Qt-GPL-exception-9.9\n" + tail, "python", None)
    assert bad.unknown_spdx and bad.drop_reason == "copyleft_header", bad
    assert any(h.startswith("leading:") for h in bad.copyleft_hits), bad


# ---- cycle 4: the relaxed option never elects past copyleft; None / NONE handling; capped SPDX line ---------------

@pytest.mark.parametrize("expr", ["MIT OR GPL-3.0", "GPL-2.0 OR MIT", "MIT OR LicenseRef-GPL", "Apache-2.0 OR AGPL-3.0",
                                  "MIT OR GPL-3.0-NC", "MIT OR CC-BY-NC-4.0", "MIT OR LicenseRef-scancode-gpl-2.0-plus"])
def test_relaxed_option_never_elects_past_copyleft_or_restricted(expr):
    assert RELAX.evaluate_file_expression(expr)[0] in ("copyleft_disjunction", "copyleft_spdx", "restricted_spdx"), expr
    assert RELAX.classify_expression(expr)[0] in ("copyleft", "restricted_other"), expr
    with pytest.raises(SourceBlocked):
        RELAX.check_dataset(expr)
    r = RowLicenceGate().check(Row(row_id="1", source="s", licence_meta={"detected_licenses": [expr]}),
                               RunContext(licence_policy=RELAX))
    assert r.verdict is Verdict.DROP, (expr, r)
    assert FileLicenceScanner(RELAX, texts={}).scan(f"// SPDX-License-Identifier: {expr}\nint x;\n", "c", None).drop_reason


def test_relaxed_option_is_still_accepted_and_keeps_permissive_disjunctions():
    assert RELAX.evaluate_file_expression("MIT OR Apache-2.0")[0] is None
    assert RELAX.check_dataset("MIT OR Apache-2.0") == "permissive"


@pytest.mark.parametrize("ids", [[None], [""], ["  "], [None, "MIT"], [0], [{}], [["MIT"]]])
def test_row_gate_non_string_or_empty_detected_license_quarantines(ids):
    assert _row_gate({"detected_licenses": ids}).verdict is Verdict.QUARANTINE, ids
    assert _row_gate({"license_type": "permissive", "detected_licenses": ids}).verdict is Verdict.QUARANTINE, ids


@pytest.mark.parametrize("expr", ["MIT AND NONE", "MIT AND no_license", "NONE AND MIT", "(MIT) AND (NONE)", "MIT AND Apache-2.0 AND NONE"])
def test_and_with_none_quarantines(expr):
    assert POL.evaluate_file_expression(expr)[0] == "unknown_spdx", expr
    assert POL.classify_expression(expr)[0] == "unknown", expr
    assert _row_gate({"detected_licenses": [expr]}).verdict is Verdict.QUARANTINE, expr
    with pytest.raises(SourceBlocked):
        POL.check_dataset(expr)


def test_none_alone_is_unchanged():
    assert POL.evaluate_file_expression("NONE")[0] is None


def test_spdx_line_past_the_cap_quarantines_when_the_language_is_unknown():
    long_tail = " " * 400 + "AND Proprietary"
    for tail in (long_tail, "x" * 400):
        text = "# SPDX-License-Identifier: MIT" + tail + "\nint x;\n"
        res = SCAN.scan(text, None, None)
        assert res.drop_reason is None and res.quarantine_reason == "licence_unknown_spdx", (tail[:10], res)
    # a line inside the cap is read in full
    assert SCAN.scan("# SPDX-License-Identifier: MIT\nint x;\n", None, None).quarantine_reason is None
    # a line that ends exactly at the cap is not truncated
    exact = "# SPDX-License-Identifier: MIT" + " " * (300 - len("MIT")) + "\nint x;\n"
    assert SCAN.scan(exact, None, None).quarantine_reason is None
    # a drop reason in the part that was read still wins over the quarantine
    gpl = "# SPDX-License-Identifier: GPL-3.0" + " " * 400 + "z\nint x;\n"
    assert SCAN.scan(gpl, None, None).drop_reason == "copyleft_spdx"


# ---- cycle 5: the cap rule applies for every language, not only an unknown one -----------------------------------

_CAP_TAILS = [" AND gpl-3.0", " AND Sleepycat", " AND BUSL-1.1", " AND LicenseRef-GPL", " AND agpl-3.0-or-later",
              " AND Proprietary"]


@pytest.mark.parametrize("lang", ["python", "c", None])
@pytest.mark.parametrize("position", ["leading", "body"])
@pytest.mark.parametrize("tail", _CAP_TAILS)
def test_cycle5_capped_spdx_line_is_never_kept_for_any_language(lang, position, tail):
    line = "SPDX-License-Identifier: MIT" + " " * 297 + tail
    mark = "//" if lang == "c" else "#"
    text = f"{mark} {line}\nx = 1\n" if position == "leading" else f"x = 1\n{mark} {line}\ny = 2\n"
    res = SCAN.scan(text, lang, None)
    assert res.drop_reason or res.quarantine_reason, (lang, position, tail, res)


@pytest.mark.parametrize("lang", ["python", "c"])
def test_cycle5_capped_line_with_language_keeps_the_read_part_rules(lang):
    exact = "# SPDX-License-Identifier: MIT" + " " * 297 + "\nx = 1\n"
    assert SCAN.scan(exact, lang, None).quarantine_reason is None  # ends exactly at the cap: nothing was cut
    assert SCAN.scan("# SPDX-License-Identifier: MIT\nx = 1\n", lang, None).quarantine_reason is None
    gpl = "# SPDX-License-Identifier: GPL-3.0" + " " * 400 + "z\nx = 1\n"
    assert SCAN.scan(gpl, lang, None).drop_reason == "copyleft_spdx"  # a drop in the part read still wins


def test_cycle5_spdx_line_pattern_is_built_from_the_cap_constant():
    from import_external import licence
    assert f"{{1,{licence._SPDX_LINE_MAX}}}" in licence._SPDX_LINE.pattern


def test_cycle5_gate_version_bumped():
    import import_external
    assert import_external.GATE_VERSION == "import-gate-1.4.0" != "import-gate-1.1.0"
