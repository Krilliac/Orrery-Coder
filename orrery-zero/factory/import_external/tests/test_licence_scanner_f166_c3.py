"""F166 cycle 3 (import-gate-1.5.0): a licence key or marker that is found but whose value cannot be fully read and
classified never KEEPs; common clearly identified names still do. Covers a multi-line ``<license>`` block in a code
comment, restrictive parentheticals in a licence name, quadratic-time input shapes, markdown / html / csproj / SPDX
tag-value / TOML dotted / Kotlin DSL declarations, ``@license`` mid-line, ``license-file`` and Creative Commons names.
DROP = copyleft/restricted value read; QUARANTINE = value unreadable or unclassifiable; KEEP = classified."""
from __future__ import annotations

import time

import pytest

from import_external.licence import FileLicenceScanner, LicencePolicy, normalise_licence_value

SCAN = FileLicenceScanner(LicencePolicy(), texts={})


def verdict(text: str, lang: str) -> str:
    r = SCAN.scan(text, lang, None)
    if r.drop_reason:
        return "DROP"
    return "QUARANTINE" if r.quarantine_reason else "KEEP"


def _case(text, lang, want):
    return pytest.param(text, lang, want, id=f"{lang}:{text[:48]!r}")


# --- BLOCKING 1: multi-line <license> block in a code comment
XML_COMMENT_BLOCKS = [
    _case("// <license>\n// See license.txt in this solution or http://opensource.org/licenses/MS-PL\n// </license>\nclass A {}\n",
          "csharp", "QUARANTINE"),
    _case("// <license>\n//   Proprietary. All rights reserved.\n// </license>\nclass A {}\n", "csharp", "QUARANTINE"),
    _case("// <license>\n//   Licensed under the Ms-PL\n// </license>\nclass A {}\n", "csharp", "QUARANTINE"),
    _case("/*\n * <license>\n *   Acme Commercial License\n * </license>\n */\nclass A {}\n", "csharp", "QUARANTINE"),
    _case("// <license>\n// GPL-3.0 licensed, see COPYING\n// </license>\nclass A {}\n", "csharp", "DROP"),
    _case('// <license type="MIT">\n// See LICENSE.md in the repository root for details.\n// </license>\nclass A {}\n',
          "csharp", "KEEP"),
    _case("// <license>MIT</license>\nclass A {}\n", "csharp", "KEEP"),
]


@pytest.mark.parametrize("text,lang,want", XML_COMMENT_BLOCKS)
def test_xml_comment_block(text, lang, want):
    assert verdict(text, lang) == want


# --- BLOCKING 2: a restrictive parenthetical is never dropped from a licence name
PAREN_QUARANTINE = [
    "MIT (with Commons Clause)", "Apache-2.0 (with Commons Clause)", "Apache License 2.0 (not for AI training)",
    "BSD (no military use)", "BSD (non commercial use only)", "Apache 2.0 (no commercial use)", "MIT (personal use only)",
    "BSD (academic use only)", "MIT (research only)", "BSD-3-Clause (research use only)", "MIT (evaluation only)",
    "MIT (except the font, which is OFL)", "MIT License (see LICENSE for restrictions)", "MIT (modified)",
]


@pytest.mark.parametrize("value", PAREN_QUARANTINE)
def test_parenthetical_is_not_stripped(value):
    assert normalise_licence_value(value) is None
    assert verdict(f"License: {value}\n", "markdown") != "KEEP"
    assert verdict(f"/*\n * License: {value}\n */\nint x;\n", "c") != "KEEP"
    assert verdict(f"# License: {value}\nx = 1\n", "python") != "KEEP"


def test_c_comment_license_with_personal_use_only():
    assert verdict("/* License: MIT (personal use only) */\nint x;\n", "c") != "KEEP"
    assert verdict("// License: MIT (personal use only)\nint x;\n", "c") != "KEEP"


PAREN_KEEP = [
    "MIT (Expat)", 'MIT (the "License")', "MIT (MIT)", "Apache-2.0 (https://www.apache.org/licenses/LICENSE-2.0)",
    "MIT License (MIT)", "BSD-3-Clause (BSD)", "BSD License (3-clause)", "MIT (see LICENSE.md)", "BSD (v2)",
    "Apache License 2.0 (see the file LICENSE or http://apache.org/licenses/LICENSE-2.0.html)",
]


@pytest.mark.parametrize("value", PAREN_KEEP)
def test_known_parenthetical_is_still_read(value):
    assert normalise_licence_value(value) is not None
    assert verdict(f"# License: {value}\nx = 1\n", "python") == "KEEP"


# --- BLOCKING 3: no quadratic scan; 1 MB inputs finish in well under a second
BUDGET = 5.0


def _timed(text, lang):
    t0 = time.perf_counter()
    got = verdict(text, lang)
    return got, time.perf_counter() - t0


def test_makefile_space_run_is_linear():
    text = "LICENSE = x" + " " * 40000 + "y\n"
    got, dt = _timed(text, "makefile")
    assert got != "KEEP" and dt < BUDGET
    text = ("LICENSE = x" + " " * 40000 + "y\n") * 25
    assert len(text) > 1_000_000
    got, dt = _timed(text, "makefile")
    assert got != "KEEP" and dt < BUDGET


def test_python_space_run_is_linear():
    text = "license: a" + " " * 40000 + "b\n"
    got, dt = _timed(text, "python")
    assert dt < BUDGET
    text = ("license: a" + " " * 40000 + "b\n") * 25
    assert len(text) > 1_000_000
    got, dt = _timed(text, "python")
    assert dt < BUDGET


def test_yaml_unclosed_flow_is_linear():
    text = "license: [\n" * 100_000
    assert len(text) > 1_000_000
    got, dt = _timed(text, "yaml")
    assert got == "QUARANTINE" and dt < BUDGET


@pytest.mark.parametrize("lang,unit", [
    ("makefile", "LICENSE = a \t" * 1),
    ("makefile", "LICENSE = a #" + " #" * 20),
    ("python", "license = 'a' " + "# " * 20),
    ("yaml", "license: a " + "# " * 20),
    ("toml", "license = a " + "// " * 20),
])
def test_comment_shapes_are_linear(lang, unit):
    text = (unit + "\n") * (1_000_000 // (len(unit) + 1) + 1)
    got, dt = _timed(text, lang)
    assert dt < BUDGET


# --- markdown / prose declarations
PROSE_VALUES = ["GPL-3.0", "GPLv3", "AGPL-3.0", "SSPL-1.0", "BUSL-1.1", "JSON", "Proprietary"]


@pytest.mark.parametrize("value", PROSE_VALUES)
@pytest.mark.parametrize("form", [
    "# Project\n\n**License:** {v}\n",
    "# Project\n\n__License__: {v}\n",
    "# Project\n\n**License**: {v}\n",
    "# Project\n\nSome text. License: {v}\n",
    "# Project\n\nSome text. **License:** {v}\n",
    "- License: {v}\n",
    "* **License**: {v}\n",
    "| License | {v} |\n",
    "# Project\n\nLicense: {v}\n",
])
def test_markdown_license_prose_is_never_kept(form, value):
    assert verdict(form.format(v=value), "markdown") in ("DROP", "QUARANTINE")


def test_markdown_license_prose_known_permissive_is_kept():
    assert verdict("# Project\n\n**License:** MIT\n", "markdown") == "KEEP"
    assert verdict("| License | Apache-2.0 |\n", "markdown") == "KEEP"
    assert verdict("Some text. License: BSD-3-Clause. More text.\n", "markdown") == "KEEP"


def test_markdown_gpl_values_drop():
    assert verdict("# Project\n\n**License:** GPL-3.0\n", "markdown") == "DROP"
    assert verdict("* **License**: AGPL-3.0\n", "markdown") == "DROP"
    assert verdict("| License | GPLv3 |\n", "markdown") == "DROP"


# --- other declaration forms
FORMS = [
    _case('<meta name="license" content="GPL-3.0">', "html", "DROP"),
    _case('<meta name="license" content="Proprietary">', "html", "QUARANTINE"),
    _case('<meta content="Acme" name="license">', "html", "QUARANTINE"),
    _case('<meta name="license" content="MIT">', "html", "KEEP"),
    _case('<meta name="description" content="Proprietary stuff">', "html", "KEEP"),
    _case("<Project><PropertyGroup><PackageLicenseExpression>GPL-3.0-only</PackageLicenseExpression></PropertyGroup></Project>",
          "xml", "DROP"),
    _case("<Project><PropertyGroup><PackageLicenseExpression>Acme</PackageLicenseExpression></PropertyGroup></Project>",
          "xml", "QUARANTINE"),
    _case("<Project><PropertyGroup><PackageLicenseExpression>MIT</PackageLicenseExpression></PropertyGroup></Project>",
          "xml", "KEEP"),
    _case('<package><metadata><license type="expression">GPL-3.0-only</license></metadata></package>', "xml", "DROP"),
    _case('<package><metadata><license type="expression">Acme</license></metadata></package>', "xml", "QUARANTINE"),
    _case("SPDXVersion: SPDX-2.3\nPackageLicenseDeclared: GPL-3.0-only\n", "text", "DROP"),
    _case("PackageLicenseConcluded: GPL-2.0-or-later\n", "text", "DROP"),
    _case("PackageLicenseDeclared: Acme\n", "text", "QUARANTINE"),
    _case("PackageLicenseDeclared: MIT\nPackageLicenseConcluded: MIT\n", "text", "KEEP"),
    _case('[package]\nname = "x"\nlicense.text = "GPL-3.0"\n', "toml", "DROP"),
    _case('[project]\nlicense.text = "Acme"\n', "toml", "QUARANTINE"),
    _case('[project]\nlicense.text = "MIT"\n', "toml", "KEEP"),
    _case('[project]\nlicense = { text = "GPL-3.0" }\n', "toml", "DROP"),
    _case('[package]\nlicense-file = "LICENSE"\n', "toml", "QUARANTINE"),
    _case('[package]\nlicense = "MIT"\n', "toml", "KEEP"),
    _case('[package]\nlicense-files = ["LICENSE"]\n', "toml", "KEEP"),
    _case("licenses {\n  license {\n    name.set('GPL-3.0')\n  }\n}\n", "kotlin", "DROP"),
    _case('licenses {\n  license {\n    name.set("Acme")\n  }\n}\n', "kotlin", "QUARANTINE"),
    _case('licenses {\n  license {\n    name.set("MIT")\n    url.set("https://opensource.org/licenses/MIT")\n'
          '    distribution.set("repo")\n  }\n}\n', "kotlin", "KEEP"),
    _case('license {\n  url.set(uri("https://example.org/l"))\n  name.set("GPL-3.0")\n}\n', "kts", "DROP"),
    _case('license {\n  url = "https://example.org/l"\n  name "GPL-3.0"\n}\n', "gradle", "DROP"),
    _case("licenses {\n  license {\n    name 'GPL-3.0'\n    url 'x'\n  }\n}\n", "groovy", "DROP"),
    _case("licenses {\n  license {\n    name 'MIT'\n    url 'https://opensource.org/licenses/MIT'\n  }\n}\n", "groovy", "KEEP"),
    _case("/*! foo v1 | @license GPL-3.0 */\nvar a;\n", "javascript", "DROP"),
    _case("/* foo @license Acme */\nvar a;\n", "javascript", "QUARANTINE"),
    _case("/*! foo v1 | @license MIT */\nvar a;\n", "javascript", "KEEP"),
    _case("/**\n * @license   MIT <https://opensource.org/licenses/MIT>\n */\n<?php\n", "php", "KEEP"),
    _case("/**\n * @license   Acme <https://example.org/terms>\n */\n<?php\n", "php", "QUARANTINE"),
    _case("// helper by x @license Proprietary\nvar a;\n", "javascript", "QUARANTINE"),
    _case('LICENSE_NAME = "Acme"\n', "python", "QUARANTINE"),
    _case('LICENSE_NAME = "GPL-3.0"\n', "python", "DROP"),
    _case('PROJECT_LICENSE_TYPE = "GPL-3.0"\n', "python", "DROP"),
    _case('const LICENSE_ID = "Acme";\n', "javascript", "QUARANTINE"),
    _case('LICENSE_NAME = "MIT"\n', "python", "KEEP"),
    _case('SPDX_LICENSE_IDENTIFIER = "SPDX-License-Identifier"\n', "python", "KEEP"),
    _case("static final String SPDX_LICENSE_IDENTIFIER = \"SPDX-License-Identifier\";\n", "java", "KEEP"),
    _case("x = 1  # user@license.example.org says hi\n", "python", "KEEP"),
]


@pytest.mark.parametrize("text,lang,want", FORMS)
def test_declaration_forms(text, lang, want):
    assert verdict(text, lang) == want


# --- Creative Commons spellings
CC_RESTRICTED = [
    "Creative Commons BY-NC-SA 2.0 License", "Creative Commons BY-NC 4.0", "Creative Commons BY-ND 4.0",
    "Creative Commons BY-NC-ND", "Creative Commons Attribution-NonCommercial", "Creative Commons NonCommercial",
    "CC BY-NC-SA 4.0", "Creative Commons by-nc-sa",
]


@pytest.mark.parametrize("value", CC_RESTRICTED)
def test_creative_commons_restricted_spellings_drop(value):
    assert verdict(f"{value}\n", "markdown") == "DROP"
    assert verdict(f"License: {value}\n", "markdown") == "DROP"


def test_creative_commons_share_alike_spelling_drops():
    assert verdict("Creative Commons BY-SA 4.0\n", "markdown") == "DROP"
    assert verdict("Creative Commons by-sa\n", "markdown") == "DROP"


def test_creative_commons_attribution_alone_is_not_dropped():
    assert verdict("Creative Commons BY 4.0\n", "markdown") == "KEEP"


# --- naming: BSD, libpng, Python, Artistic, Public Domain
def test_bare_bsd_is_bsd_3_clause_only():
    assert normalise_licence_value("BSD") == "BSD-3-Clause"
    assert normalise_licence_value("BSD style") is None
    assert normalise_licence_value("BSD-like") is None
    assert normalise_licence_value("bsd like") is None


def test_names_classify_like_their_spdx_ids():
    for name, spdx in (("Zlib/libpng", None), ("libpng", "libpng-2.0"), ("Python", "PSF-2.0"), ("zlib", "Zlib")):
        want = verdict(f"License: {spdx or 'Zlib'}\n", "markdown")
        assert verdict(f"License: {name}\n", "markdown") == want, name
    assert verdict("License: Artistic License 2.0\n", "markdown") == verdict("License: Artistic-2.0\n", "markdown")


def test_public_domain_is_unknown_and_quarantines():
    assert verdict("License: Public Domain\n", "markdown") == "QUARANTINE"
