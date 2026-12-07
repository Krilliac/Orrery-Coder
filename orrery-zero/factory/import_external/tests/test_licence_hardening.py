"""O02-02 regression tests: WITH clauses, exact SPDX ids (no open prefixes), row gate on compound ids / empty metadata."""
from __future__ import annotations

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


@pytest.mark.parametrize("lic", ["bsd-anything", "cc-by-whatever", "BSD-9-Clause", "CC-BY-3.0-IGO", "BSD"])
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
