"""Review round 1: copyleft in non-canonical spellings and odd header placements, and the false drops on permissive files."""
from __future__ import annotations

import gzip
import json

import pytest

from import_external.framework import Verdict
from import_external.licence import FileLicenceGate, FileLicenceScanner, LicencePolicy, RowLicenceGate
from import_external.pipeline import GateConfig
from import_external.runner import Job, RunOptions, run_import

from .helpers import ListAdapter, body, ctx_for, make_spec, mk_row

POL = LicencePolicy()
SCAN = FileLicenceScanner(POL)


@pytest.mark.parametrize("ident", ["GPL", "GPLv2", "GPLv3", "GPL v2", "GPL-2.0+", "GPLv2+", "GPL v2 or later", "GNU GPL v3",
                                   "LGPL", "LGPLv2.1", "AGPL", "AGPLv3", "MPL", "MPLv2", "EUPL", "EUPL-1.2", "OSL-3.0",
                                   "CC-BY-SA", "CCBYSA4.0", "EPL", "CDDL"])
def test_noncanonical_spdx_copyleft_forms_dropped(ident):
    res = SCAN.scan(f"# SPDX-License-Identifier: {ident}\n" + body(1))
    assert res.drop_reason in ("copyleft_spdx", "copyleft_disjunction"), (ident, res)


# "MIT License" is not SPDX syntax: since the cycle-2 licence review a malformed expression is never admitted (it
# quarantines, see test_licence_hardening.test_malformed_expression_quarantines).
@pytest.mark.parametrize("ident", ["MIT", "Apache-2.0", "BSD-3-Clause", "ISC"])
def test_permissive_spdx_forms_still_pass(ident):
    res = SCAN.scan(f"# SPDX-License-Identifier: {ident}\n" + body(1))
    assert res.drop_reason is None and res.quarantine_reason is None


def test_unknown_id_in_file_spdx_line_is_quarantined_not_passed():
    gate = FileLicenceGate(SCAN)
    res = gate.check(mk_row("# SPDX-License-Identifier: Totally-Unknown-1.0\n" + body(2), label="no_license"), ctx_for(make_spec()))
    assert res.verdict is Verdict.QUARANTINE and res.reason == "licence_unknown_spdx"
    # an unclassified SPDX line stays visible to the header scan, so a copyleft phrase next to it still drops
    both = "# SPDX-License-Identifier: Totally-Unknown-1.0\n# see the GNU General Public License for details\n" + body(2)
    assert SCAN.scan(both).drop_reason == "copyleft_header"
    # OR elects only among recognised ids (cycle-2 licence review, as licence_v5): an unknown alternative quarantines
    assert SCAN.scan("# SPDX-License-Identifier: MIT OR Totally-Unknown-1.0\n" + body(2)).quarantine_reason == \
        "licence_unknown_spdx"


def test_unknown_id_not_rescued_by_relaxed_disjunction_config():
    relaxed = FileLicenceScanner(LicencePolicy(copyleft_disjunction="allow_if_permissive_option"))
    res = relaxed.scan("# SPDX-License-Identifier: GPL-2.0 OR Totally-Unknown-1.0\n" + body(2))
    # an OR with an unrecognised alternative elects nothing, so the copyleft alternative drops the SPDX line itself
    assert res.drop_reason == "copyleft_spdx"
    assert relaxed.scan("# SPDX-License-Identifier: MIT AND Totally-Unknown-1.0\n" + body(2)).quarantine_reason == "licence_unknown_spdx"
    assert relaxed.scan("# SPDX-License-Identifier: GPL-2.0 OR MIT\n" + body(2)).drop_reason == "copyleft_disjunction"


@pytest.mark.parametrize("header", [
    "<!-- Licensed under CC BY-SA 4.0 -->",
    "# License: CC-BY-SA-4.0",
    "// released under cc by-sa",
    "# This work is under the Creative Commons Attribution-ShareAlike licence",
])
def test_cc_by_sa_short_forms_dropped(header):
    assert SCAN.scan(header + "\n" + body(3)).drop_reason == "copyleft_header"


@pytest.mark.parametrize("header", ["# Licensed under CC BY-NC 4.0", "# CC-BY-ND-4.0", "<!-- creativecommons.org/licenses/by-nc/4.0 -->"])
def test_cc_by_nc_nd_excluded_by_default(header):
    assert SCAN.scan(header + "\n" + body(3)).drop_reason == "restricted_licence"


@pytest.mark.parametrize("preamble_and_header", [
    "<?php\n/**\n * Plugin Name: Thing\n * License: GPLv2 or later\n */\n",
    "<?php /** @license GPL-2.0+ */\n",
    "<?php\n/* License: GPLv3 */\n",
    "package a.b;\n/* Licensed under the GPLv3 */\n",
    "package a.b;\n\n// This file is under the LGPL\n",
    "# -*- coding: utf-8 -*-\n# License: GPLv2\n",
    "'use strict';\n// @license GPL-3.0\n",
])
def test_licence_comment_after_language_preamble_is_found(preamble_and_header):
    res = SCAN.scan(preamble_and_header + body(4))
    assert res.drop_reason is not None and res.drop_reason.startswith("copyleft"), res


def test_license_key_value_detector_classifies_through_policy():
    assert SCAN.scan(body(5) + "\n/* @license GPL-3.0-or-later */\n").drop_reason == "copyleft_header"
    assert SCAN.scan(body(5) + "\n/* @license MIT */\n").drop_reason is None
    assert SCAN.scan(body(5) + "\n# License: MIT OR GPL-2.0\n").drop_reason == "copyleft_disjunction"
    # the value is read, not the word: an ordinary sentence about a licence file is not a licence
    assert SCAN.scan(body(5) + "\n# License: see the LICENSE file in the repository root\n").drop_reason is None


@pytest.mark.parametrize("text", [
    "# Licensed under the MIT license, which is GPL-compatible.\n",
    "# Licensed under the Apache License, Version 2.0 (the \"License\");\n# the result is compatible with GPLv3.\n",
    "// Distributed under the BSD licence (GPL compatible)\n",
])
def test_compatibility_remark_is_not_copyleft(text):
    res = SCAN.scan(text + body(6))
    assert res.drop_reason is None, res


def test_gpl_compatibility_remark_does_not_hide_a_real_header():
    text = ("# This is GPL-compatible.\n# This program is free software; you can redistribute it under the terms of the\n"
            "# GNU General Public License as published by the Free Software Foundation.\n")
    assert SCAN.scan(text + body(6)).drop_reason == "copyleft_header"


def test_row_level_permissive_id_requires_notice_and_reaches_attribution(tmp_path):
    spec = make_spec(dataset_licence="stack-v2-per-file", attribution_text="")
    row = mk_row(body(7), ids=("MIT",), rid="stack_edu:mit1", path="pkg/mit.py")
    res = RowLicenceGate().check(row, ctx_for(spec))
    assert res.verdict is Verdict.KEEP and row.licence_meta["notice_required"] is True
    none = mk_row(body(8), rid="stack_edu:plain", path="pkg/plain.py", label="no_license")
    assert RowLicenceGate().check(none, ctx_for(spec)).verdict is Verdict.KEEP and not none.licence_meta.get("notice_required")
    # through the full run: the file-level scan must not erase the row-level requirement
    cfg = GateConfig.load(disabled={"decon"})
    r = run_import([Job(spec, ListAdapter({"u": [mk_row(body(7), ids=("MIT",), rid="stack_edu:mit1", path="pkg/mit.py")]}), tmp_path)], cfg,
                   RunOptions(enforce_required_gates=False, canaries=False, anomaly_min_rows=10 ** 9))
    gen = r.published[0] / json.loads((r.published[0] / "FAMILY-MANIFEST.json").read_text())["generation"]
    attr = [json.loads(l) for l in gzip.open(gen / "per_file_attribution.jsonl.gz", "rt").read().splitlines()]
    assert [a["path"] for a in attr] == ["pkg/mit.py"] and "MIT" in attr[0]["licence_ids"]
