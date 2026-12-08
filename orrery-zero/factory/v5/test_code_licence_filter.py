"""Tests for the F153 code-row licence filter (V5-E ``row_filter`` seam)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_FACTORY = Path(__file__).resolve().parent.parent
if str(_FACTORY) not in sys.path:
    sys.path.insert(0, str(_FACTORY))

from v5 import code_licence_filter as clf  # noqa: E402
from v5 import tok_sample as ts  # noqa: E402
from v5.test_tok_v3 import code_docs, make_sampler, world  # noqa: E402, F401


def _row(text: str, *, lang: str = "python", path: str = "src/a.py", license: str = "permissive") -> dict:
    return {"text": text, "lang": lang, "path": path, "repo": "o/r", "license": license, "source": "starcoderdata"}


@pytest.mark.parametrize("name,text,lang", [
    ("spdx_gpl3", "# SPDX-License-Identifier: GPL-3.0-only\ndef f():\n    return 1\n", "python"),
    ("spdx_lgpl", "// SPDX-License-Identifier: LGPL-2.1-or-later\nint f(void) { return 1; }\n", "c"),
    ("spdx_agpl", "// SPDX-License-Identifier: AGPL-3.0-or-later\nint f() { return 1; }\n", "cpp"),
    ("spdx_dual_or", "# SPDX-License-Identifier: MIT OR GPL-3.0-only\ndef f():\n    return 1\n", "python"),
    ("spdx_dual_and", "# SPDX-License-Identifier: MIT AND LGPL-2.1\ndef f():\n    return 1\n", "python"),
    ("gnu_gpl_header", "/* This program is free software under the GNU General Public License v3. */\nint f() { return 0; }\n", "c"),
    ("gnu_lgpl_header", "// Distributed under the GNU Lesser General Public License\npublic class A {}\n", "java"),
    ("gnu_libgpl_header", "/* GNU Library General Public License version 2 */\nint f() { return 0; }\n", "c"),
    ("gnu_agpl_header", "# Licensed under the GNU Affero General Public License.\nx = 1\n", "python"),
    ("either_version_clause", "/* either version 2 of the License, or (at your option) any later version. */\nint x = 1;\n", "c"),
    ("gnu_org_url", "# See https://www.gnu.org/licenses/ for details.\nx = 1\n", "python"),
    ("kv_license_gpl", "# License: GPL-3.0\ndef f():\n    return 1\n", "python"),
    ("docblock_lgpl", "/** @license LGPL-2.1 */\nfunction f() { return 1; }\n", "javascript"),
    ("decl_python_gpl", '__license__ = "GPLv3"\ndef f():\n    return 1\n', "python"),
    ("decl_json_agpl", '{"name": "pkg", "license": "AGPL-3.0"}\n', "json"),
    ("xml_gpl", "<project><license>GPL-2.0</license></project>\n", "html"),
    ("leading_bare_gpl", "# Copyright 2020 Acme\n# GPLv3\ndef f():\n    return 1\n", "python"),
    ("leading_bare_lgpl", "/* LGPL 2.1 */\nint f() { return 0; }\n", "c"),
    ("leading_bare_agpl", "#!/bin/sh\n# AGPLv3\necho hi\n", "shell"),
    ("body_comment_gpl", "def f():\n    return 1\n\n# Released under GPL-3.0\n", "python"),
    ("markdown_prose_gpl", "# Tool\n\nThis project is licensed under the GPLv3.\n", "markdown"),
    ("markdown_prose_lgpl", "# Lib\n\nDistributed under LGPL-2.1.\n", "markdown"),
    ("markdown_prose_agpl", "# App\n\nReleased under AGPL-3.0.\n", "markdown"),
    ("markdown_heading_gpl", "# Tool\n\nOverview.\n\n## License\n\nGPL-3.0\n", "markdown"),
    ("nfkc_fullwidth_gpl", "# \uff27\uff2e\uff35 General Public License\ndef f():\n    return 1\n", "python"),
    ("cf_zwsp_gpl", "# G\u200bNU General Public License\ndef f():\n    return 1\n", "python"),
    ("cf_zwsp_spdx", "# SPDX-License-Identifier: G\u200bPL-3.0-only\ndef f():\n    return 1\n", "python"),
    ("starcoder_meta_prefix", "<reponame>o/r<filename>a.c<gh_stars>1-10\n/* GPLv3 */\nint f() { return 1; }\n", "c"),
    ("starcoder_multiline_meta", "<reponame>o/r\n<filename>a.c\n/* LGPLv2.1 */\nint f() { return 1; }\n", "c"),
    ("unknown_spdx_fail_closed", "# SPDX-License-Identifier: Custom-Proprietary-1.0\ndef f():\n    return 1\n", "python"),
    ("truncated_spdx_fail_closed", "# SPDX-License-Identifier: MIT" + (" " * 305) + "AND GPL-3.0\ndef f():\n    return 1\n", "python"),
])
def test_gpl_family_and_fail_closed_markers_dropped(name, text, lang):
    flt = clf.CodeLicenceFilter()
    dec = flt.check(_row(text, lang=lang))
    assert not dec.keep, f"{name} should be dropped, got {dec}"
    assert dec.reason and dec.reason.startswith("file_licence:")
    assert flt(_row(text, lang=lang)) is False
    assert flt.rows_dropped == 1
    assert sum(flt.dropped_by_reason.values()) == 1


def test_clean_permissive_and_filename_only_and_compat_kept():
    flt = clf.CodeLicenceFilter()
    cases = [
        _row("# SPDX-License-Identifier: MIT\ndef add(a, b):\n    return a + b\n"),
        _row("// Licensed under the Apache License, Version 2.0\nint f() { return 1; }\n", lang="cpp"),
        _row("/* Redistribution and use in source and binary forms */\nint f() { return 1; }\n", lang="c"),
        _row("def plain_code(x):\n    return x * 2\n", path="utils/gpl_parser_test.py"),  # filename alone must not drop
        _row("# MIT License (GPL-compatible)\ndef f():\n    return 1\n"),
        _row("# non-GPL clean-room implementation\ndef f():\n    return 1\n"),
    ]
    for r in cases:
        dec = flt.check(r)
        assert dec.keep, f"false positive drop on {r['path']!r}: {dec}"
        assert flt(r) is True
    assert flt.rows_dropped == 0 and flt.rows_kept == len(cases)


def test_metadata_copyleft_and_malformed_rows_fail_closed():
    flt = clf.CodeLicenceFilter()
    for bad in (
        _row("def clean(): return 1\n", license="GPL-3.0-only"),
        _row("def clean(): return 1\n", license="LGPL-2.1-or-later"),
        _row("def clean(): return 1\n", license="copyleft"),
        {"text": "def clean(): return 1\n", "license": "permissive", "licence": "GPL-3.0-only"},
        {"license": "permissive", "lang": "python"},  # missing text
        {"text": 123, "license": "permissive"},       # non-string text
        "not-a-mapping",
    ):
        assert flt(bad) is False  # type: ignore[arg-type]
    assert flt.rows_dropped == 7 and flt.rows_kept == 0


def test_filter_exception_fails_closed(monkeypatch):
    flt = clf.CodeLicenceFilter()
    monkeypatch.setattr(flt.scanner, "scan", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    dec = flt.check(_row("def clean(): return 1\n"))
    assert not dec.keep and dec.reason == "file_licence:scan_error"
    assert flt(_row("def clean(): return 1\n")) is False


def test_tok_sample_integration_drops_gpl_and_records_manifest(world, tmp_path):
    # Inject GPL-marked rows labelled 'permissive' into the split_ml_v4 fixture python train & heldout shards
    gen_dir = world["split"]
    for split in ("train", "heldout"):
        p = gen_dir / split / "python.jsonl"
        existing = p.read_text(encoding="utf-8").splitlines()
        gpl_rows = [
            json.dumps({
                "text": f"# GNU General Public License v3\ndef gpl_only_{split}_{i}(x):\n    return x + {i}\n" + ("# pad\n" * 10),
                "path": f"gpl_{i}.py", "lang": "python", "repo": f"gpl/repo{i}",
                "license": "permissive", "source": "starcoderdata",
            })
            for i in range(6)
        ]
        p.write_text("\n".join(gpl_rows + existing) + "\n", encoding="utf-8")

    flt = clf.CodeLicenceFilter()
    out = tmp_path / "filtered_out"
    kw = dict(families=["code"], weights={"code": 1.0}, total_bytes=12_000, eval_bytes=2_000)
    sampler = make_sampler(world, out, row_filter=flt, row_filter_id=flt.filter_id, **kw)
    assert sampler.params()["code_sampler"]["row_filter"] == flt.filter_id
    manifest = sampler.run()
    assert manifest["complete"]

    # No GPL-marked row may reach either split file
    for split in ("train", "eval"):
        written = [json.loads(line)["text"] for line in (out / split / "code.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        assert written
        assert all("GNU General Public License" not in t and "gpl_only_" not in t for t in written)

    code_entry = manifest["families"]["code"]
    assert code_entry["filtered_dropped"] >= 1
    assert code_entry["filtered_reasons"]
    assert code_entry["languages"]["train"]["python"]["rejected_filtered"] >= 1

    # Unfiltered default remains unchanged (no row_filter param, no filtered_* keys)
    plain = make_sampler(world, tmp_path / "plain_out", **kw)
    assert "row_filter" not in plain.params()["code_sampler"]
    plain_m = plain.run()
    assert "filtered_dropped" not in plain_m["families"]["code"]


def test_cli_code_licence_filter_flag(world, tmp_path):
    out = tmp_path / "cli_out"
    rc = ts.main([
        "--out-dir", str(out),
        "--code-split-dir", str(world["split"]),
        "--sources-dir", str(world["sources"]),
        "--families", "code",
        "--weights", "code=1.0",
        "--total-bytes", "6000",
        "--eval-bytes", "500",
        "--min-out-free-gb", "0",
        "--code-licence-filter",
    ])
    assert rc == 0
    m = json.loads((out / ts.MANIFEST_NAME).read_text(encoding="utf-8"))
    assert m["params"]["code_sampler"]["row_filter"].startswith("code-licence-v1:")
    assert m["families"]["code"]["row_filter"] == m["params"]["code_sampler"]["row_filter"]
    assert "filtered_dropped" in m["families"]["code"]


def test_filtered_code_resume_matches_uninterrupted_run(world, tmp_path):
    p = world["split"] / "train" / "python.jsonl"
    existing = p.read_text(encoding="utf-8").splitlines()
    gpl_rows = [
        json.dumps({
            "text": f"# GNU General Public License v3\ndef gpl_res_{i}(x):\n    return x + {i}\n" + ("# pad\n" * 10),
            "path": f"gpl_res_{i}.py", "lang": "python", "repo": f"gpl/r{i}",
            "license": "permissive", "source": "starcoderdata",
        })
        for i in range(4)
    ]
    p.write_text("\n".join(gpl_rows + existing) + "\n", encoding="utf-8")

    kw = dict(families=["code"], weights={"code": 1.0}, total_bytes=8_000, eval_bytes=1_000)
    flt0 = clf.CodeLicenceFilter()
    m0 = make_sampler(world, tmp_path / "full", row_filter=flt0, row_filter_id=flt0.filter_id, **kw).run()

    out_r = tmp_path / "resumed"
    flt1 = clf.CodeLicenceFilter()
    with pytest.raises(RuntimeError, match="test crash"):
        make_sampler(world, out_r, crash_after_docs=2, row_filter=flt1, row_filter_id=flt1.filter_id, **kw).run()
    flt2 = clf.CodeLicenceFilter()
    m1 = make_sampler(world, out_r, row_filter=flt2, row_filter_id=flt2.filter_id, **kw).run()

    assert m1["complete"] and m1["families"]["code"]["filtered_dropped"] == m0["families"]["code"]["filtered_dropped"]
    assert m1["families"]["code"]["filtered_reasons"] == m0["families"]["code"]["filtered_reasons"]
    assert m1["families"]["code"]["languages"]["train"]["python"]["rejected_filtered"] == (
        m0["families"]["code"]["languages"]["train"]["python"]["rejected_filtered"]
    )


