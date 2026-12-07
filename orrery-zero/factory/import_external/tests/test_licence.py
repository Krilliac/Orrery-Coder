from __future__ import annotations

import json
import time

import pytest

from import_external.framework import Verdict
from import_external.licence import (FileLicenceGate, FileLicenceScanner, LicencePolicy, RowLicenceGate, SourceBlocked)
from import_external.pipeline import CONFIG_DIR, GateConfig
from import_external.spec import SpecError, load_source
from import_external.pipeline import build_chain
from import_external.runner import Job, RunOptions, run_import

from .helpers import REV, ListAdapter, body, ctx_for, make_spec, mk_row, spec_dict

POL = LicencePolicy()
SCAN = FileLicenceScanner(POL)


def test_dataset_copyleft_licence_blocks_source():
    d = json.loads((CONFIG_DIR / "sources" / "_refused" / "nl2bash.json").read_text())
    d["revision"] = REV
    with pytest.raises(SourceBlocked):
        load_source(d)
    for lic in ("GPL-3.0-or-later", "MPL-2.0", "CC-BY-SA-4.0", "EUPL-1.2"):
        with pytest.raises(SourceBlocked):
            load_source(spec_dict(dataset_licence=lic))


def test_dataset_no_training_terms_blocks_source():
    with pytest.raises(SourceBlocked):
        load_source(spec_dict(dataset_licence="noai-1.0"))
    with pytest.raises(SourceBlocked):
        load_source(spec_dict(dataset_terms_text="Content may not be used to train machine learning models."))
    with pytest.raises(SourceBlocked):
        load_source(spec_dict(dataset_licence="made-up-licence-9"))  # unresolved fails closed


def test_attribution_dataset_allowed_and_requires_notice(tmp_path):
    spec = make_spec(dataset_licence="CC-BY-4.0")
    assert spec.notice_all_rows
    cfg = GateConfig.load(disabled={"decon"})
    rows = [mk_row(body(i), rid=f"stack_edu:{i}", path=f"p{i}/a.py") for i in range(3)]
    r = run_import([Job(spec, ListAdapter({"u": rows}), tmp_path)], cfg, RunOptions(enforce_required_gates=False, canaries=False, anomaly_min_rows=10 ** 9))
    assert r.exit_code == 0
    fam = r.published[0]
    gen = fam / json.loads((fam / "FAMILY-MANIFEST.json").read_text())["generation"]
    prov = [json.loads(l) for l in (gen / "provenance" / "python.jsonl").read_text().splitlines()]
    assert prov and all(p["licence"]["notice_required"] for p in prov)


@pytest.mark.parametrize("ident", ["GPL-2.0-or-later", "AGPL-3.0", "LGPL-2.1", "MPL-2.0", "EUPL-1.2", "OSL-3.0", "CC-BY-SA-4.0"])
def test_spdx_identifier_copyleft_dropped(ident):
    res = SCAN.scan(f"// SPDX-License-Identifier: {ident}\n" + body(1))
    assert res.drop_reason == "copyleft_spdx"


def test_gpl_header_in_no_license_file_dropped():
    hdr = ("/*\n * This program is free software; you can redistribute it and/or modify\n * it under the terms of the GNU General "
           "Public License as published by\n * the Free Software Foundation; either version 2 of the License, or\n * (at your option) any later version.\n */\n")
    assert SCAN.scan(hdr + body(2)).drop_reason == "copyleft_header"
    # and through the gate, for a row labelled no_license
    spec = make_spec()
    row = mk_row(hdr + body(2), label="no_license")
    res = FileLicenceGate(SCAN).check(row, ctx_for(spec))
    assert res.verdict is Verdict.DROP and res.reason == "copyleft_header"


def test_full_licence_text_embedded_dropped():
    text = ("Contributor means each individual or legal entity that creates, contributes to the creation of, or owns Covered Software.\n"
            "Covered Software means Source Code Form to which the initial Contributor has attached the notice in Exhibit A, the Executable Form of such Source Code Form, and Modifications of such Source Code Form, in each case including portions thereof.\n"
            "Larger Work means a work that combines Covered Software with other material, in a separate file or files, that is not Covered Software.\n"
            "Source Code Form means the form of the work preferred for making modifications.\n") * 1 + body(3)
    res = SCAN.scan(text)
    assert res.drop_reason == "copyleft_text" and any(h.startswith("text:MPL") for h in res.copyleft_hits)


def test_copyleft_disjunction_dropped_by_default():
    text = "# SPDX-License-Identifier: MIT OR GPL-2.0\n" + body(4)
    assert SCAN.scan(text).drop_reason == "copyleft_disjunction"
    relaxed = FileLicenceScanner(LicencePolicy(copyleft_disjunction="allow_if_permissive_option"))
    assert relaxed.scan(text).drop_reason == "copyleft_disjunction"  # the option never elects past copyleft
    assert SCAN.scan("# SPDX-License-Identifier: MIT AND GPL-2.0\n" + body(4)).drop_reason == "copyleft_spdx"


def test_permissive_header_kept_and_attributed(tmp_path):
    text = ("# SPDX-License-Identifier: Apache-2.0\n# Licensed under the Apache License, Version 2.0 (the \"License\");\n" + body(5))
    res = SCAN.scan(text)
    assert res.drop_reason is None and res.notice_required and "Apache-2.0" in res.permissive_ids
    spec = make_spec(dataset_licence="stack-v2-per-file", attribution_text="")
    cfg = GateConfig.load(disabled={"decon"})
    rows = [mk_row(text, rid="stack_edu:1")]
    r = run_import([Job(spec, ListAdapter({"u": rows}), tmp_path)], cfg, RunOptions(enforce_required_gates=False, canaries=False, anomaly_min_rows=10 ** 9))
    gen = r.published[0] / json.loads((r.published[0] / "FAMILY-MANIFEST.json").read_text())["generation"]
    import gzip
    attr = [json.loads(l) for l in gzip.open(gen / "per_file_attribution.jsonl.gz", "rt").read().splitlines()]
    assert attr and "Apache-2.0" in attr[0]["licence_ids"]


def test_no_licence_file_kept():
    spec = make_spec()
    row = mk_row(body(6), label="no_license")
    assert RowLicenceGate().check(row, ctx_for(spec)).verdict is Verdict.KEEP
    assert FileLicenceGate(SCAN).check(row, ctx_for(spec)).verdict is Verdict.KEEP


def test_bare_gpl_token_outside_leading_comment_not_dropped():
    code = body(7) + "\nLICENSES = ['MIT', 'GPL', 'BSD']\nchoice = 'GPLv3'\n"
    assert SCAN.scan(code).drop_reason is None
    assert SCAN.scan("// License: GPLv3\n" + body(7)).drop_reason == "copyleft_header"


def test_unknown_spdx_id_quarantined():
    spec = make_spec()
    row = mk_row(body(8), ids=("Totally-Unknown-1.0",))
    res = RowLicenceGate().check(row, ctx_for(spec))
    assert res.verdict is Verdict.QUARANTINE and res.reason == "licence_unknown"
    for bad, reason in (("GPL-3.0-only", "copyleft_id"), ("CC-BY-NC-4.0", "restricted_id")):
        r = RowLicenceGate().check(mk_row(body(8), ids=(bad,)), ctx_for(spec))
        assert r.verdict is Verdict.DROP and r.reason == reason


def test_no_training_clause_in_file_dropped():
    text = "# This code may not be used to train machine learning models.\n" + body(9)
    assert SCAN.scan(text).drop_reason == "no_training_terms"


def test_licence_scan_linear_time_on_adversarial_input():
    adversarial = ("/*" * 200_000 + " " * 5000 + "gnu " * 50_000 + "SPDX-License-Identifier: " * 8000 + "a" * 100_000)[:1_000_000]
    t = time.perf_counter()
    SCAN.scan(adversarial)
    assert time.perf_counter() - t < 15.0
    double = adversarial * 1
    t2 = time.perf_counter()
    SCAN.scan(("(" * 500_000 + "x" * 500_000))
    assert time.perf_counter() - t2 < 15.0


def test_spec_requires_revision_and_licence_url():
    with pytest.raises(SpecError):
        load_source(spec_dict(revision="main"))
    with pytest.raises(SpecError):
        load_source(spec_dict(licence_url=""))
    with pytest.raises(SpecError):
        load_source(spec_dict(languages=["python", "swift"]))
