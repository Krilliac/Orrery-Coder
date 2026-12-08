"""F166 cycle 5 + F171 (import-gate-1.5.2): strict copyright-notice skip in ``<license id=...>`` bodies, non-Latin
restriction text never silently dropped, XML comment and unknown attribute restrictions inside/on ``<license>`` never
KEEP, and linear/fast unclosed-element path.
DROP = copyleft/restricted value read; QUARANTINE = unreadable or unclassifiable; KEEP = classified."""
from __future__ import annotations

import time

import pytest

import import_external
from import_external.licence import FileLicenceScanner, LicencePolicy, normalise_licence_value

SCAN = FileLicenceScanner(LicencePolicy(), texts={})
SCAN_PINNED = FileLicenceScanner(LicencePolicy())

MIT_TEXT = (
    "Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated "
    "documentation files (the \"Software\"), to deal in the Software without restriction, including without limitation "
    "the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and "
    "to permit persons to whom the Software is furnished to do so, subject to the following conditions:\n\n"
    "The above copyright notice and this permission notice shall be included in all copies or substantial portions of "
    "the Software.\n\nTHE SOFTWARE IS PROVIDED \"AS IS\", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT "
    "NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO "
    "EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN "
    "ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR "
    "OTHER DEALINGS IN THE SOFTWARE.")


def verdict(text: str, lang, scan=SCAN) -> str:
    r = scan.scan(text, lang, None)
    if r.drop_reason:
        return "DROP"
    return "QUARANTINE" if r.quarantine_reason else "KEEP"


# --- BLOCKING (cycle-4 regression): _BODY_SKIP must not drop non-copyright / restriction lines or accept skip-only bodies
SKIP_BYPASS_BODIES = [
    '<license id="MIT">Copyright (C) Acme Inc - All Rights Reserved. Unauthorized copying of this file, via any medium '
    'is strictly prohibited. Proprietary and confidential</license>\n',
    '<license id="MIT">Copyright (c) 2020 Acme. All rights reserved. Not for redistribution.</license>\n',
    '<license id="MIT">\nCopyright (c) 2020 Acme Corp. Proprietary and confidential. Internal use only.\n</license>\n',
    '<license id="MIT">\n(c) The Software may not be used for commercial purposes.\n</license>\n',
    '<license id="MIT">\n\u00a9 Acme. Personal use only, no redistribution.\n</license>\n',
    '<license id="MIT">SPDX-FileCopyrightText: Acme. Proprietary, internal use only</license>\n',
    '<license id="MIT">Copyright</license>\n',
    '<license id="MIT">Copyright (c) 2020 Acme</license>\n',
    '<license id="MIT">\nCopyright (c) 2020 Acme. Proprietary, internal use only.\n' + MIT_TEXT + "\n</license>\n",
    '<license id="MIT">\n' + MIT_TEXT + "\n(c) The Software may not be used for commercial purposes.\n</license>\n",
    '<license id="MIT">\nCopyright (c) 2020 Acme Proprietary\n' + MIT_TEXT + "\n</license>\n",
    '<license id="MIT">\nCopyright 2020 Acme - Not for commercial use\n' + MIT_TEXT + "\n</license>\n",
    '<license id="MIT">\nCopyright 2020 Acme, for internal evaluation only\n' + MIT_TEXT + "\n</license>\n",
    '<license id="MIT">\nSPDX-License-Identifier: Proprietary\n' + MIT_TEXT + "\n</license>\n",
    '<license id="MIT">\nSPDX-Restriction: Proprietary, internal use only\n' + MIT_TEXT + "\n</license>\n",
    # Round-2: tolerated Cf word-join and inflected/unlisted restriction clauses on copyright line
    '<license id="MIT">\nCopyright (c) 2020 Acme\u200bProprietary\n' + MIT_TEXT + "\n</license>\n",
    '<license id="MIT">\nCopyright (c) 2020 Acme\u00adProprietary\n' + MIT_TEXT + "\n</license>\n",
    '<license id="MIT">\nCopyright (c) 2020 Acme forbids sublicensing\n' + MIT_TEXT + "\n</license>\n",
    '<license id="MIT">\nCopyright (c) 2020 Acme prohibits patents\n' + MIT_TEXT + "\n</license>\n",
    '<license id="MIT">\nCopyright (c) 2020 Acme restricts trademarks\n' + MIT_TEXT + "\n</license>\n",
    '<license id="MIT">\nCopyright (c) 2020 Acme, subscription required\n' + MIT_TEXT + "\n</license>\n",
    '<license id="MIT">\nCopyright (c) 2020 Acme, royalty bearing\n' + MIT_TEXT + "\n</license>\n",
    '<license id="MIT">\nCopyright (c) 2020 Acme Forbids Sublicensing\n' + MIT_TEXT + "\n</license>\n",
    '<license id="MIT">\nCopyright (c) 2020 Acme blocks forks\n' + MIT_TEXT + "\n</license>\n",
]


@pytest.mark.parametrize("lang", ["xml", "svg", "plist", "nuspec", "csproj", "yaml", None])
@pytest.mark.parametrize("text", SKIP_BYPASS_BODIES)
def test_body_skip_bypasses_quarantine_across_labels(text, lang):
    assert verdict(text, lang, SCAN_PINNED) == "QUARANTINE"


def test_plist_copyright_restriction_quarantines():
    text = (
        '<key>License</key><string>MIT</string>\n'
        '<license id="MIT">Copyright 2020 Acme, for internal evaluation only</license>\n'
    )
    assert verdict(text, "plist", SCAN_PINNED) == "QUARANTINE"


def test_python_string_copyright_restriction_quarantines():
    text = 's = """<license id="MIT">Copyright 2020 Acme. Internal use only.</license>"""\n'
    assert verdict(text, "python", SCAN_PINNED) == "QUARANTINE"


@pytest.mark.parametrize("text", [
    '// <license type="MIT">\n// Copyright (c) Acme. Proprietary. Do not redistribute.\n// </license>\nclass A {}\n',
    '/// <license name="MIT">\n/// Copyright (c) Acme. Proprietary. Do not redistribute.\nclass A {}\n',
    '/// <license name="MIT">\n/// Copyright (c) 2020 Acme\n///\nclass A {}\n',
    # Unclosed <license id=...> followed by self-closing tag in _CODE_LANGS must not truncate body and KEEP
    '/// <license id="MIT">\n/// <license/>\n/// Proprietary and confidential. Internal use only. Do not redistribute.\nclass A {}\n',
    '/// <license id="MIT">\n' + "\n".join("/// " + ln for ln in MIT_TEXT.split("\n"))
    + '\n/// <license/>\n/// Proprietary and confidential. Do not redistribute.\nclass A {}\n',
    '/// <license id="MIT">\n/// <licenses/>\n/// Proprietary and confidential.\nclass A {}\n',
    '/// <license id="MIT">\n/// <license xmlns="http://example.org"/>\n/// Proprietary and confidential.\nclass A {}\n',
])
def test_csharp_copyright_restriction_quarantines(text):
    assert verdict(text, "csharp", SCAN_PINNED) == "QUARANTINE"


@pytest.mark.parametrize("text,lang", [
    ('s = """<license id="MIT"><license/>Proprietary and confidential. Internal use only."""\n', "python"),
    ('/* <license id="MIT"><license/>Proprietary and confidential. Internal use only. */\nvar x = 1;\n', "javascript"),
    ('<!-- <license id="MIT"><license/>Proprietary and confidential. Internal use only. -->\n<html></html>\n', "html"),
    ('s = """<license id="MIT">' + " " * 2100 + 'Proprietary"""\n', "python"),
])
def test_unclosed_xml_followed_by_tag_or_padding_in_code_langs_quarantines(text, lang):
    assert verdict(text, lang, SCAN_PINNED) == "QUARANTINE"


def test_spdx_line_inside_license_body_still_drops_copyleft():
    text = '<license id="MIT">\nSPDX-License-Identifier: GPL-3.0-only\n' + MIT_TEXT + "\n</license>\n"
    assert verdict(text, "xml", SCAN_PINNED) == "DROP"


# --- F171: non-Latin restriction text in licence values or element bodies must QUARANTINE
NON_LATIN_CASES = [
    ("# License: MIT \u7981\u6b62\u5546\u7528\nx = 1\n", "python"),
    ("# License: MIT\uff08\u7981\u6b62\u5546\u7528\uff09\nx = 1\n", "python"),
    ("<license>MIT \u7981\u6b62\u5546\u7528</license>\n", "xml"),
    ('<license id="MIT">\n' + MIT_TEXT + "\n\u4ec5\u4f9b\u5b66\u4e60\u4ea4\u6d41\uff0c\u7981\u6b62\u5546\u7528\u3002\n</license>\n",
     "xml"),
    ('<license id="MIT">\n' + MIT_TEXT + "\n\u0422\u043e\u043b\u044c\u043a\u043e \u0434\u043b\u044f \u043b\u0438\u0447\u043d\u043e\u0433\u043e \u0438\u0441\u043f\u043e\u043b\u044c\u0437\u043e\u0432\u0430\u043d\u0438\u044f.\n</license>\n",
     "xml"),
    ('<license id="MIT">\nThe MIT License\n\u7981\u6b62\u5546\u7528\n</license>\n', "xml"),
    ("License: MIT \u7981\u6b62\u5546\u7528\n", "markdown"),
    ("/* @license MIT \u7981\u6b62\u5546\u7528 */\nvar x;\n", "javascript"),
    ('license = "MIT \u7981\u6b62\u5546\u7528"\n', "toml"),
    ('{"license": "MIT \u7981\u6b62\u5546\u7528"}', "json"),
    # Fullwidth / math-bold English restriction text and refused Cf tag characters must not be stripped by _name_id / _shingles
    ("# License: MIT \uff30\uff52\uff4f\uff50\uff52\uff49\uff45\uff54\uff41\uff52\uff59\nx = 1\n", "python"),
    ('<license id="MIT">\n' + MIT_TEXT + "\n\uff30\uff45\uff52\uff53\uff4f\uff4e\uff41\uff4c \uff55\uff53\uff45 \uff4f\uff4e\uff4c\uff59\uff0e\n</license>\n",
     "xml"),
    ("# License: MIT License \U000e004e\U000e0043\nx = 1\n", "python"),
    ('# License: <a href="https://opensource.org/licenses/MIT">MIT</a> \uff30\uff52\uff4f\uff50\uff52\uff49\uff45\uff54\uff41\uff52\uff59\nx = 1\n',
     "python"),
    ('# License: <a href="https://opensource.org/licenses/MIT">MIT</a> \U000e004e\U000e0043\nx = 1\n', "python"),
    ('# License: <a href="https://opensource.org/licenses/MIT">MIT</a> Personal use only\nx = 1\n', "python"),
    ("# License: MIT compatible \U000e004e\U000e0043\nx = 1\n", "python"),
]


@pytest.mark.parametrize("text,lang", NON_LATIN_CASES)
def test_non_latin_and_unicode_restrictions_quarantine(text, lang):
    assert verdict(text, lang, SCAN_PINNED) == "QUARANTINE"


def test_compat_remark_with_refused_cf_or_non_latin_never_keeps():
    assert verdict("# License: GPL-compatible \U000e004e\U000e0043\nx = 1\n", "python", SCAN_PINNED) in ("DROP", "QUARANTINE")
    assert verdict("# License: GPL-compatible \u7981\u6b62\u5546\u7528\nx = 1\n", "python", SCAN_PINNED) in ("DROP", "QUARANTINE")


@pytest.mark.parametrize("value", [
    "MIT \u7981\u6b62\u5546\u7528",
    "MIT\uff08\u7981\u6b62\u5546\u7528\uff09",
    "MIT \uff30\uff52\uff4f\uff50\uff52\uff49\uff45\uff54\uff41\uff52\uff59",
    "MIT License \U000e004e\U000e0043",
])
def test_normalise_rejects_non_latin_and_fullwidth_restrictions(value):
    norm = normalise_licence_value(value)
    assert norm is None or LicencePolicy().evaluate_file_expression(norm)[0] is not None


def test_fullwidth_and_nbsp_handling_preserved():
    assert verdict("# License: MIT\u00a0License\nx = 1\n", "python") == "KEEP"
    assert verdict("# License: MIT \uff2e\uff23\nx = 1\n", "python") == "DROP"
    assert verdict("# License: MIT \uff21\uff2e\uff24 \uff27\uff30\uff2c\uff0d\uff13\uff0e\uff10\nx = 1\n", "python") == "DROP"


# --- Non-blocking 1: restrictions in XML comments or unknown attributes inside/on <license>
@pytest.mark.parametrize("lang", ["xml", "html", "svg", None])
@pytest.mark.parametrize("text", [
    '<license id="MIT"><!-- Personal use only --></license>\n',
    '<license id="MIT">\n' + MIT_TEXT + "<!-- Personal use only --></license>\n",
    '<license id="MIT" note="Personal use only"/>\n',
    '<license id="MIT" note="Personal use only"></license>\n',
    '<license>MIT<!-- Personal use only --></license>\n',
    '<license><name>MIT</name><!-- Personal use only --></license>\n',
    '<license><name>MIT</name><!-- &#31105;&#27490;&#21830;&#29992; --></license>\n',
    '<license><name>MIT</name><!-- All rights reserved. Do not distribute or modify. --></license>\n',
    '<license id="MIT" xml:lang="Personal use only"/>\n',
    '<license type="expression" version="Personal use only">MIT</license>\n',
])
def test_xml_comment_and_unknown_attribute_restrictions_quarantine(text, lang):
    assert verdict(text, lang, SCAN_PINNED) == "QUARANTINE"


def test_xml_unknown_attribute_with_copyleft_drops():
    assert verdict('<license id="MIT" note="GPL-3.0"/>\n', "xml", SCAN_PINNED) == "DROP"


# --- Non-blocking 2: 1 MB unclosed <license id="MIT"> without newlines finishes well within the 5 s budget
def test_unclosed_xml_element_1mb_is_fast_and_linear():
    text = '<license id="MIT">' * 60_000
    assert len(text) > 1_000_000
    t0 = time.perf_counter()
    got = verdict(text, "xml")
    dt = time.perf_counter() - t0
    assert got == "QUARANTINE" and dt < 5.0, f"got={got}, dt={dt:.3f}s"

    text2 = '<license id="MIT">x' * 55_000
    assert len(text2) > 1_000_000
    t0 = time.perf_counter()
    got2 = verdict(text2, "xml")
    dt2 = time.perf_counter() - t0
    assert got2 == "QUARANTINE" and dt2 < 5.0, f"got={got2}, dt={dt2:.3f}s"


# --- Controls: previously-KEEP controls must still KEEP
@pytest.mark.parametrize("text,lang", [
    ('<license id="MIT"/>\n', "xml"),
    ('<license type="MIT">MIT</license>\n', "xml"),
    ('<license type="MIT">MIT</license>\n', None),
    ('<license name="MIT"></license>\n', "svg"),
    ('<license name="MIT">\n  \n</license>\n', "xml"),
    ('<license id="MIT">\n' + MIT_TEXT + "\n</license>\n", "xml"),
    ('<license id="MIT">\nCopyright (c) 2020 Acme\n\n' + MIT_TEXT + "\n</license>\n", "xml"),
    ('<license id="MIT">\nCopyright \u00a9 2020-2024 Acme, Inc. All rights reserved.\n' + MIT_TEXT + "\n</license>\n",
     "xml"),
    ('<license id="MIT">\nThe MIT License (MIT)\nCopyright (c) 2020 Acme Corp.\n' + MIT_TEXT + "\n</license>\n", "xml"),
    ('<license id="MIT">\nSPDX-FileCopyrightText: 2020 Acme Corp.\n' + MIT_TEXT + "\n</license>\n", "xml"),
    ('<license id="MIT">\nSee LICENSE.md for details.\n</license>\n', "xml"),
    ('// <license type="MIT">\n// See LICENSE.md in the project root for full licence information\n// </license>\nclass A {}\n',
     "csharp"),
    ('<license id="MIT">The MIT License</license>\n', "xml"),
    ('<license xmlns="http://example.org" id="MIT"/>\n', "xml"),
    ('<license type="expression" version="1.0.0">MIT</license>\n', "xml"),
    ('<license id="MIT" xml:lang="en"/>\n', "xml"),
    ('{"license": "<MIT>"}', "json"),
    ("# License: <MIT>\nx = 1\n", "python"),
    ('{"license": "<BSD-3-Clause>"}', "json"),
    ('{"license": "<Apache-2.0>"}', "json"),
    ('/// <license id="MIT">\n/// See LICENSE.md for details.\nclass A {}\n/// <license id="MIT"/>\n', "csharp"),
])
def test_c5_controls_still_keep(text, lang):
    assert verdict(text, lang, SCAN_PINNED) == "KEEP"


@pytest.mark.parametrize("raw,want", [
    ("<MIT>", "MIT"),
    ("<BSD-3-Clause>", "BSD-3-Clause"),
    ("<Apache-2.0>", "Apache-2.0"),
])
def test_angle_bracket_spdx_normalisation_preserved(raw, want):
    assert normalise_licence_value(raw) == want


def test_gate_version_is_1_5_3():
    assert import_external.GATE_VERSION == "import-gate-1.5.3"
