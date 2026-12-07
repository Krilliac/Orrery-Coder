"""F166 cycle 4: the text of a ``<license>`` element is a declaration even when the element carries an id attribute; a
parenthetical is dropped only when it restates the same licence; the prose ``License:`` reader reads the whole value.
DROP = copyleft/restricted value read; QUARANTINE = unreadable or unclassifiable; KEEP = classified."""
from __future__ import annotations

import pytest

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


LONG = "Personal and educational use only. Redistribution or commercial use requires written permission from the author. "

RESTRICTIVE_BODIES = [
    '<license id="MIT">\nPersonal use only.\nNot for redistribution.\n</license>\n',
    '<package>\n  <license name="BSD">\n    Copyright Acme. All rights reserved.\n    Internal use only.\n  </license>\n</package>\n',
    '<license id="MIT">' + LONG * 2 + '</license>\n',
    '<license type="MIT">\nPersonal use only.\n</license>\n',
    '<license spdx="MIT">\nCommercial use requires a paid licence.\n</license>\n',
]


@pytest.mark.parametrize("lang", ["xml", "svg", "plist", "nuspec", "csproj", "yaml", None, "unknown"])
@pytest.mark.parametrize("text", RESTRICTIVE_BODIES)
def test_restrictive_body_of_an_id_element_quarantines(text, lang):
    assert verdict(text, lang) == "QUARANTINE"


def test_restrictive_body_with_mit_text_appended_quarantines():
    text = '<license id="MIT">\n' + MIT_TEXT + "\nPersonal use only.\n</license>\n"
    assert verdict(text, "xml", SCAN_PINNED) == "QUARANTINE"


@pytest.mark.parametrize("text", [
    "// <license type=\"MIT\">\n// Proprietary. All rights reserved. Do not redistribute.\n// </license>\nclass A {}\n",
    "/// <license name=\"MIT\">\n/// Commercial use requires a paid licence from Acme.\n/// </license>\nclass A {}\n",
    "/// <license name=\"MIT\">\n/// Commercial use requires a paid licence from Acme.\nclass A {}\n",
])
def test_csharp_restrictive_body_quarantines(text):
    assert verdict(text, "csharp") != "KEEP"


@pytest.mark.parametrize("text,lang", [
    ('<license id="MIT"/>\n', "xml"),
    ('<license type="MIT">MIT</license>\n', "xml"),
    ('<license type="MIT">MIT</license>\n', None),
    ('<license name="MIT"></license>\n', "svg"),
    ('<license name="MIT">\n  \n</license>\n', "xml"),
    ('<license id="MIT">\n' + MIT_TEXT + "\n</license>\n", "xml"),
    ('<license id="MIT">\nCopyright (c) 2020 Acme\n\n' + MIT_TEXT + "\n</license>\n", "xml"),
    ('// <license type="MIT">\n// See LICENSE.md in the project root for full licence information\n// </license>\nclass A {}\n', "csharp"),
])
def test_controls_still_keep(text, lang):
    assert verdict(text, lang, SCAN_PINNED) == "KEEP"


# --- NB1 / NB2: a parenthetical restates the same licence or it is classified
PAREN_NOT_KEPT = [
    "MIT (Artistic 2.0)", "MIT (https://spdx.org/licenses/BUSL-1.1.html)",
    "MIT (see LICENSE or https://example.com/commercial-terms)", "MIT (see LICENSE or https://www.gnu.org/licenses/gpl-3.0.html)",
    "Apache-2.0 (MIT)", "MIT (BSD)",
]


@pytest.mark.parametrize("value", PAREN_NOT_KEPT)
def test_parenthetical_naming_another_licence_is_not_dropped(value):
    assert normalise_licence_value(value) is None
    assert verdict(f"# License: {value}\nx = 1\n", "python") != "KEEP"


@pytest.mark.parametrize("value", [
    "MIT (MIT)", "MIT License (https://opensource.org/licenses/MIT)", "BSD-3-Clause (BSD)", "MIT (see LICENSE.md)",
    "Apache License 2.0 (see the file LICENSE or http://apache.org/licenses/LICENSE-2.0.html)",
    "MIT (see LICENSE or https://opensource.org/licenses/MIT)",
])
def test_parenthetical_restating_the_same_licence_is_dropped(value):
    assert normalise_licence_value(value) is not None
    assert verdict(f"# License: {value}\nx = 1\n", "python") == "KEEP"


# --- NB4: the prose reader reads the whole value
@pytest.mark.parametrize("text", [
    "Some text. License: MIT. Not for commercial use.\n",
    "Some text. License: MIT. Personal use only.\n",
    "# Title\n\nSome text. **License:** Apache-2.0. Do not use to train models.\n",
])
def test_prose_license_with_a_remainder_is_not_kept(text):
    assert verdict(text, "markdown") != "KEEP"


def test_prose_license_cut_by_the_value_cap_quarantines():
    text = "Some text. License: MIT" + " " * 140 + "Not for commercial use.\n"
    assert verdict(text, "markdown") != "KEEP"


def test_prose_license_plain_still_keeps():
    assert verdict("Some text. License: MIT.\n", "markdown") == "KEEP"
    assert verdict("Some text. License: MIT\n", "markdown") == "KEEP"
