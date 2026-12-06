"""Review round 2 (licence): machine-readable copyleft declarations, case, short licence ids, compatibility remarks."""
from __future__ import annotations

import pytest

from import_external.framework import Verdict
from import_external.licence import FileLicenceGate, FileLicenceScanner, LicencePolicy

from .helpers import body, ctx_for, make_spec, mk_row

SCAN = FileLicenceScanner(LicencePolicy())

# (form name, template with {id}): the same declaration shape is tried with a copyleft id (must drop) and with MIT / Apache-2.0
FORMS = {
    "package_json": '{{"name": "pkg", "version": "1.0.0", "license": "{id}", "main": "index.js"}}\n',
    "package_json_only_key": '{{"license": "{id}"}}\n',
    "composer_json": '{{"name": "a/b", "license": "{id}", "require": {{}}}}\n',
    "licenses_array_of_strings": '{{"name": "x", "licenses": ["{id}", "MIT"]}}\n',
    "licenses_array_of_objects": '{{"licenses": [{{"type": "{id}", "url": "http://example.org"}}]}}\n',
    "license_object": '{{"license": {{"type": "{id}"}}}}\n',
    "python_dunder_double": '__license__ = "{id}"\n',
    "python_dunder_single": "__license__ = '{id}'\n",
    "setup_py_kwarg": "from setuptools import setup\nsetup(name='x', version='1', license='{id}')\n",
    "toml_key": '[package]\nname = "x"\nlicense = "{id}"\n',
    "gemspec": "Gem::Specification.new do |s|\n  s.license = '{id}'\nend\n",
    "gemspec_list": "Gem::Specification.new do |s|\n  s.licenses = ['MIT', '{id}']\nend\n",
    "xml_element": "<project><licenses><license>{id}</license></licenses></project>\n",
    "yaml_key": "name: x\nlicense: {id}\n",
}
COPYLEFT_IDS = ["GPL-3.0", "AGPL-3.0-only", "GPL-2.0-or-later", "LGPL-2.1", "GPL", "GPLv3"]
PERMISSIVE_IDS = ["MIT", "Apache-2.0"]


@pytest.mark.parametrize("form", sorted(FORMS))
@pytest.mark.parametrize("ident", COPYLEFT_IDS)
def test_machine_readable_copyleft_declaration_dropped(form, ident):
    res = SCAN.scan(FORMS[form].format(id=ident))
    assert res.drop_reason is not None, (form, ident)


@pytest.mark.parametrize("form", sorted(f for f in FORMS if not f.endswith(("_array_of_strings", "gemspec_list"))))  # those carry a fixed second id
@pytest.mark.parametrize("ident", PERMISSIVE_IDS)
def test_machine_readable_permissive_declaration_kept(form, ident):
    res = SCAN.scan(FORMS[form].format(id=ident))
    assert res.drop_reason is None and res.quarantine_reason is None, (form, ident, res)


def test_declaration_in_a_no_license_labelled_json_row_drops_through_the_gate():
    row = mk_row('{"name": "x", "license": "GPL-3.0"}\n', lang="json", path="package.json", label="no_license")
    res = FileLicenceGate(SCAN).check(row, ctx_for(make_spec()))
    assert res.verdict is Verdict.DROP and res.reason == "copyleft_header"
    keep = FileLicenceGate(SCAN).check(mk_row('{"name": "x", "license": "MIT"}\n', lang="json", path="package.json"), ctx_for(make_spec()))
    assert keep.verdict is Verdict.KEEP


@pytest.mark.parametrize("text", ['{"name": "sublicense", "license_file": "COPYING", "sublicenses": ["x"]}\n',
                                  '{"license": "SEE LICENSE IN LICENSE.md"}\n',
                                  "license_file = 'COPYING'\nlicense_text = 'free'\n"])
def test_unrelated_license_words_are_not_declarations(text):
    assert SCAN.scan(text).drop_reason is None


@pytest.mark.parametrize("line", ["/* released under the terms of the lgpl */", "// licensed under the gpl", "# gplv3+ licence",
                                  "# Released under the agpl", "/* mpl 2.0 */", "// distributed under the Eupl"])
def test_leading_block_bare_tokens_are_case_insensitive(line):
    assert SCAN.scan(line + "\n" + body(1)).drop_reason == "copyleft_header", line


@pytest.mark.parametrize("line", ["# Licensed under EPL-2.0", "// Licensed under the OSL-3.0", "/* CDDL */", "# CPL-1.0 licensed",
                                  "// GFDL", "# Licensed under EUPL-1.2", "# CeCILL-2.1"])
def test_leading_block_short_forms_of_other_copyleft_licences(line):
    assert SCAN.scan(line + "\n" + body(2)).drop_reason == "copyleft_header", line


def test_lowercase_ordinary_words_are_not_short_licence_ids():
    assert SCAN.scan("# the epl cpl osl cddl tokens here are ordinary lower-case words\n" + body(3)).drop_reason is None


def test_negative_leading_comment_with_mit_and_apache_is_kept():
    for head in ("# Licensed under the MIT license.\n", "// Licensed under the Apache License, Version 2.0\n"):
        assert SCAN.scan(head + body(4)).drop_reason is None


# ---------------------------------------------------------------- compatibility remarks

def test_real_gpl_statement_on_a_line_that_also_says_compatible_is_dropped():
    line = "# This program is free software under the GNU General Public License v3 (compatible with Apache).\n"
    assert SCAN.scan(line + body(5)).drop_reason == "copyleft_header"
    assert SCAN.scan("# Licensed under GPLv3, which is compatible with many other licences.\n" + body(6)).drop_reason == "copyleft_header"


@pytest.mark.parametrize("line", ["# Licensed under the MIT license, which is GPL-compatible.",
                                  "# the result is compatible with GPLv3.",
                                  "// Distributed under the BSD licence (GPL compatible)",
                                  "# compatible with the GNU General Public License",
                                  "# this is non-GPL code under the MIT licence",
                                  "# not GPL, plain MIT"])
def test_compatibility_remark_about_the_match_itself_is_not_copyleft(line):
    assert SCAN.scan(line + "\n" + body(7)).drop_reason is None, line
