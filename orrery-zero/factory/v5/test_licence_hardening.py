"""O02-01 / O02-03 / O06-02 regression tests: expression precedence, ProseLicenceGate kind and shadowing, open_licensed."""
import sys
from pathlib import Path

import pytest

FACTORY = Path(__file__).resolve().parents[1]
for p in (str(FACTORY), str(FACTORY.parents[0])):
    if p not in sys.path:
        sys.path.insert(0, p)

from import_external.framework import GateChain, Row, RunContext, Verdict  # noqa: E402
from v5 import prose_quality as pq  # noqa: E402
from v5.licence_v5 import LicencePolicyV5, normalize_licence  # noqa: E402
from v5.prose_gates import ProseEnglishGate, ProseHygieneGate, ProseLicenceGate  # noqa: E402

LP = LicencePolicyV5.load()
CFG = pq.ProseConfig.load()


# ---- O02-01 expressions -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("raw,kind,decision", [
    ("GPL-3.0; MIT or Apache-2.0", "text", "drop"),
    ("GPL-3.0, MIT or Apache-2.0", "text", "drop"),
    ("NonCommercial; MIT or Apache-2.0", "text", "drop"),
    ("CC-BY-NC-4.0, MIT or BSD-3-Clause", "text", "drop"),
    ("MIT; GPL-3.0", "text", "drop"),
    ("GPL-3.0, MIT", "text", "drop"),
    ("Not licensed under GPL-3.0 or MIT", "text", "quarantine"),
    ("Not MIT or Apache-2.0", "text", "quarantine"),
    ("Unclear whether GPL-3.0 or Apache-2.0", "text", "quarantine"),
    ("Copyrighted, not CC0 or Public Domain", "text", "quarantine"),
    ("Proprietary or MIT", "text", "quarantine"),
    ("All rights reserved or MIT", "text", "quarantine"),
    ("GPL-3.0 or Proprietary", "text", "drop"),
    ("Not for commercial use or MIT", "text", "drop"),
    ("(GPL-3.0; MIT) and Proprietary", "text", "drop"),
])
def test_expression_bypasses_do_not_allow(raw, kind, decision):
    got = LP.decide(raw, kind)
    assert got.decision != "allow", (raw, got)
    assert got.decision == decision, (raw, got)


def test_list_keeps_every_licence_obligation():
    d = LP.decide("CC-BY-4.0; MIT or CC0")
    assert d.decision == "allow" and d.attribution_required and "attribution" in d.obligations


def test_and_keeps_the_attribution_obligation():
    d = LP.decide("MIT AND CC-BY-4.0")
    assert d.decision == "allow" and d.attribution_required and "attribution" in d.obligations


def test_documented_punctuation_folding_is_kept():
    for raw in ("!MIT", "~MIT", "MIT?", "-MIT-"):
        assert normalize_licence(raw) == "permissive", raw


@pytest.mark.parametrize("raw,cls", [
    ("MIT", "permissive"), ("Apache-2.0", "permissive"), ("BSD-3-Clause", "permissive"),
    ("MIT OR Apache-2.0", "permissive"), ("MIT or CC0", "public_domain"), ("CC-BY-4.0", "attribution"),
    ("CC-BY-SA-4.0", "share_alike_text"), ("Apache-2.0 WITH LLVM-exception", "permissive"),
    ("MIT, Apache-2.0", "permissive"), ("MIT AND CC0", "permissive"),
    ("MIT OR CC-BY-SA-4.0", "permissive"), ("Creative Commons Attribution 4.0 International or MIT", "attribution"),
    ("(MIT OR Apache-2.0) AND BSD-3-Clause", "permissive"), ("Public Domain", "public_domain"),
])
def test_expression_allow_cases(raw, cls):
    d = LP.decide(raw, "text")
    assert (d.cls, d.decision) == (cls, "allow"), (raw, d)


def test_cc_by_sa_on_code_drops_and_gpl_code_drops():
    assert LP.decide("CC-BY-SA-4.0", "code").decision == "drop"
    assert LP.decide("GPL-3.0", "code").decision == "drop"
    assert LP.decide("GFDL-1.3", "code").decision == "drop"
    assert LP.decide("Apache-2.0 WITH LLVM-exception", "code").decision == "allow"
    assert LP.decide("MIT", "code").decision == "allow"


# ---- O02-03 ProseLicenceGate --------------------------------------------------------------------------------------

def _run(meta, upstream, extra=None):
    r = Row(row_id="1", source="s", text="x", licence_meta=dict(meta), upstream=dict(upstream))
    return ProseLicenceGate(LP).check(r, RunContext(extra=extra or {}))


@pytest.mark.parametrize("lic", ["CC-BY-SA-4.0", "GFDL-1.3", "GPL-3.0", "AGPL-3.0"])
def test_code_family_applies_code_rules_without_content_kind(lic):
    meta = {"license": lic, "url": "http://x"}
    assert _run(meta, {"v5_family": "code", "source_id": "a"}).verdict is Verdict.DROP
    assert _run(meta, {"source_id": "a"}, {"v5_family": "code"}).verdict is Verdict.DROP


def test_code_family_beats_a_text_content_kind():
    meta = {"license": "CC-BY-SA-4.0", "url": "http://x"}
    assert _run(meta, {"v5_family": "code", "content_kind": "text", "source_id": "a"}).verdict is Verdict.DROP


def test_code_family_allows_permissive_code():
    assert _run({"license": "MIT"}, {"v5_family": "code"}).verdict is Verdict.KEEP
    assert _run({"license": "Apache-2.0 WITH LLVM-exception"}, {"v5_family": "code"}).verdict is Verdict.KEEP


def test_text_families_still_allow_share_alike():
    meta = {"license": "CC-BY-SA-4.0", "url": "http://x"}
    for fam in ("wiki", "qa", "textbooks"):
        assert _run(meta, {"v5_family": fam, "source_id": "a"}).verdict is Verdict.KEEP


@pytest.mark.parametrize("meta", [
    {"detected_licenses": ["MIT"], "license": "GPL-3.0"},
    {"detected_licenses": ["GPL-3.0"], "license": "MIT"},
    {"detected_licenses": "MIT", "license": "CC-BY-NC-4.0"},
])
def test_detected_licenses_do_not_shadow_a_conflicting_license(meta):
    assert _run(meta, {}).verdict is Verdict.DROP


def test_detected_licenses_conflict_with_unknown_quarantines():
    assert _run({"detected_licenses": ["MIT"], "license": "Mystery"}, {}).verdict is Verdict.QUARANTINE


def test_detected_and_license_both_fine():
    assert _run({"detected_licenses": ["MIT"], "license": "Apache-2.0"}, {}).verdict is Verdict.KEEP
    assert _run({"detected_licenses": ["MIT"]}, {}).verdict is Verdict.KEEP
    assert _run({"license": "MIT"}, {}).verdict is Verdict.KEEP
    assert _run({"detected_licenses": [], "license": "MIT"}, {}).verdict is Verdict.KEEP


@pytest.mark.parametrize("lic", ["MIT", "Apache-2.0", "BSD-3-Clause", "MIT OR Apache-2.0", "CC-BY-4.0", "CC-BY-SA-4.0"])
def test_prose_allow_matrix(lic):
    assert _run({"license": lic, "url": "http://x"}, {"v5_family": "wiki", "source_id": "a"}).verdict is Verdict.KEEP


def test_blank_attribution_field_is_missing():
    meta = {"license": "CC-BY-4.0", "url": "   "}
    assert _run(meta, {"source_id": "a"}).verdict is Verdict.QUARANTINE


@pytest.mark.parametrize("url", ["\u200b", [""], ["\u200b"], " \ufeff ", ["  ", "\u2060"], "\u00a0\u200d"])
def test_format_or_whitespace_only_attribution_field_is_missing(url):
    for meta, up in (({"license": "CC-BY-4.0"}, {"url": url, "doc_id": "d"}),
                     ({"license": "CC-BY-4.0", "url": url}, {"source_id": "a"})):
        r = _run(meta, up)
        assert r.verdict is Verdict.QUARANTINE and r.reason == "attribution_missing", (url, r)


def test_visible_attribution_field_in_a_list_is_present():
    assert _run({"license": "CC-BY-4.0"}, {"url": ["", "http://x"], "doc_id": "d"}).verdict is Verdict.KEEP


@pytest.mark.parametrize("url", ["\u3164", "\u2800", ["\u3164"], "\u115f\u1160", "\uffa0", " \u2800 \u3164 ",
                                 "\u034f", "\u0301", ["\u2800", "\u200b"]])
def test_invisible_character_only_attribution_field_is_missing(url):
    for meta, up in (({"license": "CC-BY-4.0"}, {"url": url, "doc_id": "d"}),
                     ({"license": "CC-BY-4.0", "url": url}, {"source_id": "a"})):
        r = _run(meta, up)
        assert r.verdict is Verdict.QUARANTINE and r.reason == "attribution_missing", (url, r)


@pytest.mark.parametrize("url", ["http://x", "\u00e9", "\u4f8b", "x\u3164"])
def test_visible_attribution_field_is_present(url):
    assert _run({"license": "CC-BY-4.0"}, {"url": url, "doc_id": "d"}).verdict is Verdict.KEEP


# ---- cycle 2: classification changed (list precedence, OR election, WITH under OR): NORMALIZER_VERSION bumped -------

_SHA256_AT_5F5FBE5 = "8de9909f215ceba0d29a122085cd203c20c7452e5449dc81d7635985bb2f38f8"


def test_normalizer_version_bumped_and_policy_fingerprint_changed():
    import v5.licence_v5 as lv
    assert lv.NORMALIZER_VERSION == "9" and LP.raw["normalizer_version"] == "9"
    assert LP.sha256() != _SHA256_AT_5F5FBE5


# ---- O06-02 open_licensed profile -------------------------------------------------------------------------------

PEP = """PEP: 8
Title: Style Guide for Python Code
Status: Active
Type: Process
Created: 05-Jul-2001

Introduction

This document gives coding conventions for the Python code comprising the standard library in the main Python
distribution. Please see the companion informational PEP describing style guidelines for the C code in the C
implementation of Python. This document and the related guidance were adapted from Guido's original Python Style
Guide essay, with some additions from Barry's style guide. This style guide evolves over time as additional
conventions are identified and past conventions are rendered obsolete by changes in the language itself.

A Foolish Consistency is the Hobgoblin of Little Minds

One of Guido's key insights is that code is read much more often than it is written. The guidelines provided here
are intended to improve the readability of code and make it consistent across the wide spectrum of Python code. As
PEP 20 says, Readability counts. A style guide is about consistency. Consistency with this style guide is
important. Consistency within a project is more important. Consistency within one module or function is the most
important of all. However, know when to be inconsistent, because sometimes the style guide just does not apply.

Code Layout

Use 4 spaces per indentation level. Continuation lines should align wrapped elements either vertically using
Python's implicit line joining inside parentheses, brackets and braces, or using a hanging indent. When using a
hanging indent the following should be considered; there should be no arguments on the first line and further
indentation should be used to clearly distinguish itself as a continuation line.

    # Aligned with opening delimiter.
    foo = long_function_name(var_one, var_two,
                             var_three, var_four)

    # Add 4 spaces (an extra level of indentation) to distinguish arguments from the rest.
    def long_function_name(
            var_one, var_two, var_three,
            var_four):
        print(var_one)

Limit all lines to a maximum of 79 characters. For flowing long blocks of text with fewer structural restrictions
the line length should be limited to 72 characters. Limiting the required editor window width makes it possible to
have several files open side by side, and works well when using code review tools that present the two versions in
adjacent columns. The preferred way of wrapping long lines is by using Python's implied line continuation inside
parentheses, brackets and braces. Long lines can be broken over multiple lines by wrapping expressions in
parentheses. These should be used in preference to using a backslash for line continuation.

Copyright

This document has been placed in the public domain.
"""


def test_open_licensed_profile_exists_and_is_registered():
    assert "open_licensed" in pq.FAMILIES
    assert "open_licensed" in CFG.families()


def test_pep_like_document_passes_without_alias():
    res = pq.evaluate_document(PEP, "open_licensed", CFG)
    assert res.keep, (res.reason, res.stats)


def test_pep_row_passes_the_gate_chain_with_public_domain_licence():
    chain = GateChain([ProseLicenceGate(LP), ProseHygieneGate(CFG), ProseEnglishGate(CFG)])
    r = Row(row_id="pep8", source="cp_peps", text=PEP, upstream={"v5_family": "open_licensed"},
            licence_meta={"license": "Public Domain"})
    out = chain.run(r, RunContext())
    assert out.verdict == Verdict.KEEP, (out.reason, out.gate)


def test_open_licensed_still_refuses_junk():
    assert not pq.evaluate_document("buy now " * 5, "open_licensed", CFG).keep
    assert not pq.evaluate_document("", "open_licensed", CFG).keep


# ---- cycle 4 (F156): OR elects only when EVERY alternative's class is admitted for the content kind ----------------

# (expression, class on text, class on code). Text admits share_alike_text; code never does (it is copyleft there).
CYCLE4_TABLE = [
    ("MIT OR GPL-3.0", "copyleft", "copyleft"),
    ("GPL-3.0 OR MIT", "copyleft", "copyleft"),
    ("MIT OR AGPL-3.0-or-later", "copyleft", "copyleft"),
    ("MIT OR LicenseRef-GPL", "copyleft", "copyleft"),
    ("MIT OR LicenseRef-scancode-gpl-2.0-plus", "copyleft", "copyleft"),
    ("MIT OR DocumentRef-x:LicenseRef-GPL", "copyleft", "copyleft"),
    ("LicenseRef-GPL", "copyleft", "copyleft"),
    ("LicenseRef-scancode-gpl-2.0-plus", "copyleft", "copyleft"),
    ("MIT OR CC-BY-NC-4.0", "restricted_nc_nd", "restricted_nc_nd"),
    ("MIT OR CC-BY-ND-4.0", "restricted_nc_nd", "restricted_nc_nd"),
    ("CC0 OR CC-BY-NC-4.0", "restricted_nc_nd", "restricted_nc_nd"),
    ("MIT OR LicenseRef-NoAI", "restricted_nc_nd", "restricted_nc_nd"),
    ("LicenseRef-NC", "restricted_nc_nd", "restricted_nc_nd"),
    ("LicenseRef-x", "unknown", "unknown"),
    ("MIT OR LicenseRef-x", "unknown", "unknown"),
    ("CC0 OR GPL-3.0", "copyleft", "copyleft"),
    ("MIT OR CC-BY-SA-4.0", "permissive", "copyleft"),
    ("MIT OR MPL-2.0", "copyleft", "copyleft"),
    ("MIT OR SSPL-1.0", "copyleft", "copyleft"),
    ("MIT OR Apache-2.0", "permissive", "permissive"),
    ("MIT OR CC0", "public_domain", "public_domain"),
    ("CC-BY-4.0 OR CC-BY-SA-4.0", "attribution", "copyleft"),
    ("CC-BY-SA-4.0 OR GFDL-1.3", "share_alike_text", "copyleft"),
]


@pytest.mark.parametrize("expr,text_cls,code_cls", CYCLE4_TABLE)
def test_cycle4_or_table_classes(expr, text_cls, code_cls):
    assert LP.decide(expr, "text").cls == text_cls, expr
    assert LP.decide(expr, "code").cls == code_cls, expr


@pytest.mark.parametrize("kind", ["text", "code"])
@pytest.mark.parametrize("expr,text_cls,code_cls", CYCLE4_TABLE)
def test_cycle4_or_table_gate_verdicts(expr, text_cls, code_cls, kind):
    cls = text_cls if kind == "text" else code_cls
    out = _run({"license": expr, "url": "http://x"}, {"content_kind": kind, "source_id": "a"})
    want = {"copyleft": Verdict.DROP, "restricted_nc_nd": Verdict.DROP, "unknown": Verdict.QUARANTINE}.get(cls, Verdict.KEEP)
    assert out.verdict is want, (expr, kind, out)


def test_cycle4_share_alike_text_or_is_kept_with_attribution_and_code_is_not():
    t = LP.decide("MIT OR CC-BY-SA-4.0", "text")
    assert (t.decision, t.attribution_required, t.elected) == ("allow", True, "mit")
    assert LP.decide("MIT OR CC-BY-SA-4.0", "code").decision == "drop"
    out = _run({"license": "MIT OR CC-BY-SA-4.0", "url": "http://x"}, {"content_kind": "text", "source_id": "a"})
    assert out.verdict is Verdict.KEEP


@pytest.mark.parametrize("ref", ["LicenseRef-GPL", "LicenseRef-GPL-3.0", "LicenseRef-AGPLv3", "LicenseRef-LGPL",
                                 "LicenseRef-scancode-gpl-2.0-plus", "LicenseRef-scancode-agpl-3.0-plus",
                                 "DocumentRef-x:LicenseRef-GPL", "LicenseRef-GNU-General-Public-License",
                                 "LicenseRef-gpl_3.0", "LicenseRef-MPL-2.0"])
def test_cycle4_licenseref_naming_copyleft_is_copyleft(ref):
    for kind in ("text", "code"):
        assert LP.decide(ref, kind).decision == "drop", (ref, kind)


@pytest.mark.parametrize("ref", ["LicenseRef-NC", "LicenseRef-NoAI", "LicenseRef-GPL-NC", "LicenseRef-scancode-cc-by-nc-4.0",
                                 "LicenseRef-no-ai-training"])
def test_cycle4_licenseref_restriction_markers_are_restricted(ref):
    assert LP.decide(ref, "text").cls == "restricted_nc_nd", ref


@pytest.mark.parametrize("ref", ["LicenseRef-x", "LicenseRef-MIT", "LicenseRef-Proprietary", "LicenseRef-scancode-x"])
def test_cycle4_other_licenseref_is_unknown(ref):
    assert LP.decide(ref, "text").cls == "unknown", ref


# values computed on e1574d3 (cycle 4): the prose cache tag "v5-prose-gates-2" and NORMALIZER_VERSION "8"
_E1574D3_LICENCE_SHA256 = "94b95c024b1bff645dc0f074675d47c3d0b01f172428d7e6e9e1e73e8d4bd349"
_E1574D3_PROSE_SHA256 = "e601452159f81ec3ad73c1449379f8c7253651a2ab40d42c7ee8868ff4d17e26"
_E1574D3_V5_CONFIG_SHA256 = "390dbed1d0ee8b02d685dc1e1a7d69c287225cfbd68f35a97158ee16ae61c9b5"


def test_cycle5_cache_tag_and_normalizer_version_changed():
    from import_external.provenance import config_sha256
    from v5 import prose_gates
    import v5.licence_v5 as lv
    assert lv.NORMALIZER_VERSION == "9" and LP.raw["normalizer_version"] == "9"
    assert LP.sha256() != _E1574D3_LICENCE_SHA256
    now = prose_gates.v5_config_sha256("base", CFG, LP)
    assert now != _E1574D3_V5_CONFIG_SHA256
    # the tag alone changes the fingerprint: same inputs under the previous tag give another value
    assert now == config_sha256("v5-prose-gates-3", "base", CFG.sha256(), LP.sha256())
    assert now != config_sha256("v5-prose-gates-2", "base", CFG.sha256(), LP.sha256())
    assert prose_gates.v5_config_sha256("base", CFG, LP) != config_sha256("v5-prose-gates-2", "base", CFG.sha256(),
                                                                          _E1574D3_LICENCE_SHA256)


# Strings both gates read, compared on the code reading: v5 (``decide(.., "code")``) and ``import_external`` (the
# RowLicenceGate). A kept row on one side must be kept on the other; for the reviewer table the decision is identical.
PARITY_EXPRS = [e for e, _t, _c in CYCLE4_TABLE if e not in ("MIT OR CC0", "CC-BY-SA-4.0 OR GFDL-1.3")] + [
    "MIT", "Apache-2.0", "MIT OR Apache-2.0", "MIT AND Apache-2.0", "CC-BY-4.0", "CC0-1.0", "GPL-3.0", "AGPL-3.0",
    "MPL-2.0", "CC-BY-SA-4.0", "CC-BY-NC-4.0", "GPL-3.0-NC", "MIT AND GPL-3.0", "(MIT OR Apache-2.0) AND BSD-3-Clause",
    "Apache-2.0 WITH LLVM-exception", "MIT OR GPL-3.0-NC", "MIT OR LicenseRef-GPL-NC", "LicenseRef-Proprietary",
    "MIT OR CC-BY-NC-SA-4.0", "MIT OR LicenseRef-scancode-agpl-3.0-plus", "MIT OR LicenseRef-MPL-2.0",
    # cycle 5: invisible format characters beside an id, and Artistic-2.0 (restricted_other in import_external)
    "MIT\u2063", "MIT\u2064", "MIT\U000e0047\U000e0050\U000e004c", "MIT\u200b", "M\u200dIT", "MIT\u2060 OR Apache-2.0",
    "Artistic-2.0", "MIT OR Artistic-2.0", "Artistic-2.0 OR Apache-2.0", "MIT AND Artistic-2.0",
]


@pytest.mark.parametrize("expr", PARITY_EXPRS)
def test_cycle4_v5_and_import_external_agree_on_code(expr):
    from import_external.licence import LicencePolicy
    from import_external.licence import RowLicenceGate as IeRowGate
    ie = IeRowGate().check(Row(row_id="1", source="s", licence_meta={"detected_licenses": [expr]}),
                           RunContext(licence_policy=LicencePolicy())).verdict
    v5 = LP.decide(expr, "code").decision
    want = {"allow": Verdict.KEEP, "drop": Verdict.DROP, "quarantine": Verdict.QUARANTINE}[v5]
    if expr in {e for e, _t, _c in CYCLE4_TABLE}:
        assert ie is want, (expr, ie, v5)
    else:  # drop and quarantine are both "not kept"; the two gates may differ on which one, never on keeping
        assert (ie is Verdict.KEEP) == (want is Verdict.KEEP), (expr, ie, v5)


@pytest.mark.parametrize("expr", ["MIT\u2063", "MIT\u2064", "MIT\U000e0047\U000e0050\U000e004c",
                                  "Apache-2.0\U000e0001", "MIT \u2062 OR GPL-3.0"])
def test_cycle5_refused_format_characters_are_not_kept(expr):
    for kind in ("code", "text"):
        assert LP.decide(expr, kind).decision != "allow", (expr, kind)


@pytest.mark.parametrize("expr", ["MIT\u200b", "M\u200dIT", "MIT\ufeff", "MIT\u2060 OR Apache-2.0", "MIT\u00ad"])
def test_cycle5_tolerated_soft_separators_still_fold(expr):
    assert LP.decide(expr, "code").decision == "allow", expr


@pytest.mark.parametrize("expr", ["Artistic-2.0", "MIT OR Artistic-2.0", "Artistic-2.0 OR Apache-2.0"])
@pytest.mark.parametrize("kind", ["code", "text"])
def test_cycle5_artistic_is_not_kept(expr, kind):
    assert LP.decide(expr, kind).decision != "allow", (expr, kind)
