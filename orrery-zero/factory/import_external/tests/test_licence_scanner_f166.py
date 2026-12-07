"""F166: a licence key found but not fully read (value cut by a cap, list longer than the count cap, an object array read
only once, an unquoted YAML list, an unparsable manifest) never KEEPs. A drop in the part that was read still wins; a
clean single-licence declaration is still kept."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from import_external import licence
from import_external.licence import FileLicenceScanner, LicencePolicy

SCAN = FileLicenceScanner(LicencePolicy(), texts={})
PAD = " " * 100


def verdict(text: str, lang: str) -> str:
    r = SCAN.scan(text, lang, None)
    if r.drop_reason:
        return "DROP"
    return "QUARANTINE" if r.quarantine_reason else "KEEP"


def not_kept(text: str, lang: str) -> bool:
    return verdict(text, lang) != "KEEP"


# --- reproducer 1: __license__ declaration cut at 100 characters
def test_decl_long_form_is_not_kept():
    assert verdict("x = 1\n__license__ = 'MIT" + PAD + "AND GPL-3.0'\n", "python") == "DROP"


def test_decl_short_form_drops():
    assert verdict("x = 1\n__license__ = 'MIT AND GPL-3.0'\n", "python") == "DROP"


def test_decl_value_beyond_every_cap_quarantines():
    assert verdict("x = 1\n__license__ = 'MIT" + " " * 1500 + "AND GPL-3.0'\n", "python") == "QUARANTINE"


# --- reproducer 2: more than 8 quoted values
def test_json_nine_values_long_form():
    doc = '{"licenses": ["MIT", "MIT", "MIT", "MIT", "MIT", "MIT", "MIT", "MIT", "GPL-3.0"]}'
    assert verdict(doc, "json") == "DROP"


def test_json_two_values_short_form():
    assert verdict('{"licenses": ["MIT", "GPL-3.0"]}', "json") == "DROP"


def test_many_admitted_values_are_all_read_and_kept():
    doc = '{"licenses": [' + ", ".join(['"MIT"'] * 20) + "]}"
    assert verdict(doc, "json") == "KEEP"
    assert verdict('{"licenses": [' + ", ".join(['"MIT"'] * 19 + ['"GPL-3.0"']) + "]}", "json") == "DROP"


def test_non_json_list_beyond_the_count_cap_quarantines():
    text = "s.licenses = [" + ", ".join(['"MIT"'] * 70) + "]\n"
    assert verdict(text, "ruby") == "QUARANTINE"
    assert verdict("s.licenses = [" + ", ".join(['"MIT"'] * 63 + ['"GPL-3.0"']) + "]\n", "ruby") == "DROP"


def test_non_json_nine_values_read_in_full():
    text = "s.licenses = [" + ", ".join(['"MIT"'] * 8 + ['"GPL-3.0"']) + "]\n"
    assert verdict(text, "ruby") == "DROP"


# --- reproducer 3: npm object arrays
NPM = '{\n  "name": "x",\n  "licenses": [\n    {"type": "MIT"},\n    {"type": "GPL-2.0"}\n  ]\n}\n'
NPM_URL = ('{\n  "licenses": [\n    {"type": "MIT", "url": "https://opensource.org/licenses/MIT"},\n'
           '    {"type": "GPL-2.0", "url": "https://example.org/gpl"}\n  ]\n}\n')


@pytest.mark.parametrize("doc", [NPM, NPM_URL])
def test_npm_object_array_drops_in_json(doc):
    assert verdict(doc, "json") == "DROP"


@pytest.mark.parametrize("doc", [NPM, NPM_URL])
def test_npm_object_array_drops_without_json_lang(doc):
    assert verdict(doc, "markdown") == "DROP"


def test_npm_all_permissive_objects_are_kept():
    doc = '{"licenses": [{"type": "MIT", "url": "https://x/mit"}, {"type": "Apache-2.0", "url": "https://x/a"}]}'
    assert verdict(doc, "json") == "KEEP"


def test_json_duplicate_keys_are_all_read():
    assert verdict('{"license": "GPL-3.0", "license": "MIT"}', "json") == "DROP"


def test_json_nested_license_key_is_read():
    assert verdict('{"a": {"b": [{"license": {"type": "GPL-3.0"}}]}}', "json") == "DROP"


# --- reproducer 4: XML
def test_xml_long_form():
    assert verdict("<project><license>MIT" + PAD + "AND GPL-3.0</license></project>\n", "xml") == "DROP"


def test_xml_short_form():
    assert verdict("<project><license>MIT AND GPL-3.0</license></project>\n", "xml") == "DROP"


def test_xml_value_beyond_every_cap_quarantines():
    assert verdict("<project><license>MIT" + " " * 2500 + "AND GPL-3.0</license></project>\n", "xml") == "QUARANTINE"


def test_xml_multiline_value_is_read():
    assert verdict("<license>MIT\nAND GPL-3.0</license>\n", "xml") == "DROP"


# --- reproducer 5: YAML lists
def test_yaml_block_list():
    assert verdict("name: x\nlicense:\n  - MIT\n  - GPL-3.0\n", "yaml") == "DROP"


def test_yaml_block_list_artistic():
    assert not_kept("name: x\nlicense:\n  - MIT\n  - Artistic-2.0\n", "yaml")


def test_yaml_flow_list():
    assert verdict("name: x\nlicense: [MIT, GPL-3.0]\n", "yaml") == "DROP"
    assert verdict("name: x\nlicenses: ['MIT', \"GPL-2.0\"]\n", "yaml") == "DROP"


def test_yaml_multiline_flow_list():
    assert verdict("licenses: [MIT,\n  Apache-2.0,\n  GPL-3.0]\nname: x\n", "yaml") == "DROP"


def test_yaml_unclosed_flow_list_quarantines():
    assert verdict("licenses: [MIT, Apache-2.0\nname: x\n", "yaml") == "QUARANTINE"


def test_yaml_block_list_of_mappings():
    assert verdict("licenses:\n  - type: MIT\n    url: https://x/mit\n  - type: GPL-2.0\n    url: https://x/gpl\n",
                   "yaml") == "DROP"


def test_yaml_clean_lists_are_kept():
    assert verdict("name: x\nlicense:\n  - MIT\n  - Apache-2.0\n", "yaml") == "KEEP"
    assert verdict("name: x\nlicense: [MIT, Apache-2.0]\nversion: 1\n", "yaml") == "KEEP"
    assert verdict("name: x\nlicense: MIT\nversion: 1\n", "yaml") == "KEEP"


def test_yaml_block_scalar_quarantines():
    assert verdict("license: |\n  MIT\n  and GPL-3.0\n", "yaml") == "QUARANTINE"


# --- reproducer 6: "License:" comment key cut at 100 characters
@pytest.mark.parametrize("lid", ["Sleepycat", "Artistic-2.0", "JSON", "RPL-1.5", "OFL-1.1"])
def test_kv_long_form_and_short_form(lid):
    assert not_kept("# License: MIT" + PAD + f"AND {lid}\nx = 1\n", "python")
    assert not_kept(f"# License: MIT AND {lid}\nx = 1\n", "python")


def test_kv_cut_line_with_unread_tail_quarantines():
    text = "# License: MIT" + PAD + "AND something\nx = 1\n"
    assert verdict(text, "python") == "QUARANTINE"


def test_kv_line_ending_exactly_at_the_cap_is_not_cut():
    exact = "# License: MIT" + " " * (licence._KV_VALUE_MAX - 3) + "\nx = 1\n"
    assert verdict(exact, "python") == "KEEP"


def test_kv_drop_in_the_part_read_still_wins():
    assert verdict("# License: GPL-3.0" + PAD + "z\nx = 1\n", "python") == "DROP"


# --- unparsable JSON with a licence key
def test_unparsable_json_with_license_key_quarantines():
    assert verdict('{"license": "MIT", ', "json") == "QUARANTINE"
    assert verdict('{"name": "x", /* c */ "license": ["MIT", "Apache-2.0"]}', "json") == "QUARANTINE"


def test_unparsable_json_with_drop_evidence_drops():
    assert verdict('{"license": "GPL-3.0", ', "json") == "DROP"


def test_json_without_a_licence_key_is_kept():
    assert verdict('{"name": "x", "version": "1.0"}', "json") == "KEEP"


def test_oversized_json_with_license_key_quarantines():
    big = '{"license": "MIT", "pad": "' + "a" * (licence._JSON_MAX + 10) + '"}'
    assert verdict(big, "json") == "QUARANTINE"


# --- guard against over-dropping
@pytest.mark.parametrize("text,lang", [
    ('{"license": "MIT"}\n', "json"),
    ('{"name": "x", "license": "Apache-2.0", "version": "1"}\n', "json"),
    ("license: MIT\n", "yaml"),
    ("<license>MIT</license>\n", "xml"),
    ("<project><licenses><license><name>MIT</name><url>https://x/mit</url></license></licenses></project>\n", "xml"),
    ('__license__ = "MIT"\nx = 1\n', "python"),
    ("# License: MIT\nx = 1\n", "python"),
    ("x = 1\n", "python"),
    ('x = 1\nlicense = "MIT"\n', "toml"),
])
def test_clean_single_licence_is_kept(text, lang):
    assert verdict(text, lang) == "KEEP"


def test_no_licence_file_is_kept():
    assert verdict("def f():\n    return 1\n", "python") == "KEEP"


def test_unknown_declared_licence_quarantines():
    assert verdict("license: SomeUnknownCustomLicence\n", "yaml") == "QUARANTINE"


# --- SPDX line pattern built from the cap constant
def test_spdx_line_pattern_is_built_from_the_cap_constant_f166():
    n = licence._SPDX_LINE_MAX
    expected = rf"SPDX-License-Identifier[ \t]{{0,4}}:[ \t]{{0,4}}([^\r\n]{{1,{n}}})"
    assert licence._SPDX_LINE.pattern == expected
    src = Path(licence.__file__).read_text(encoding="utf-8")
    line = next(ln for ln in src.splitlines() if ln.startswith("_SPDX_LINE = "))
    assert "{_SPDX_LINE_MAX}" in line and not re.search(r"\{1,\d+\}", line)


def test_gate_version_is_1_3_0():
    import import_external
    assert import_external.GATE_VERSION == "import-gate-1.3.0"
