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


def test_gate_version_is_1_5_3():
    import import_external
    assert import_external.GATE_VERSION == "import-gate-1.5.3"


# =====================================================================================================================
# Cycle 2 (import-gate-1.4.0): a licence key whose value is found but cannot be fully read never KEEPs; common names do.
# DROP = copyleft/restricted value read; QUARANTINE = key found, value unreadable or unclassifiable; KEEP = classified.
# =====================================================================================================================
def _case(text, lang, want):
    return pytest.param(text, lang, want, id=f"{lang}:{text[:40]!r}")


# --- item 1: YAML block lists outside lang yaml
YAML_BLOCK_FORMS = [
    _case("---\ntitle: x\nlicense:\n  - MIT\n  - GPL-3.0\n---\nbody\n", "markdown", "DROP"),
    _case("---\ntitle: x\nlicense:\n  - MIT\n  - Apache-2.0\n---\nbody\n", "markdown", "KEEP"),
    _case("text\n```yaml\nlicense:\n  - MIT\n  - Artistic-2.0\n```\n", "markdown", "DROP"),
    _case("cat <<EOF > x.yml\nlicenses:\n  - MIT\n  - Sleepycat\nEOF\n", "shell", "DROP"),
    _case("x = 1\nlicense:\n  - MIT\n  - GPL-2.0\n", None, "DROP"),
    _case("x = '''\nlicenses:\n  - type: MIT\n  - type: GPL-2.0\n'''\n", "python", "DROP"),
    _case("licenses:\n\t- MIT\n\t- GPL-3.0\n", "yaml", "DROP"),
    _case("licenses:\n\t- MIT\n  - GPL-3.0\n", "markdown", "DROP"),
]


@pytest.mark.parametrize("text,lang,want", YAML_BLOCK_FORMS)
def test_item1_yaml_block_lists_outside_yaml(text, lang, want):
    assert verdict(text, lang) == want


# --- item 2: a licence key with no readable value quarantines; readable value forms are read and classified
KEY_FORMS = [
    _case("LIBFOO_LICENSE = GPL-2.0+\n", "makefile", "DROP"),
    _case("PKG_LICENSE:=GPL-2.0-only\n", "makefile", "DROP"),
    _case("LIBFOO_LICENSE = MIT\n", "makefile", "KEEP"),
    _case("LIBFOO_LICENSE = SomethingElse\n", "makefile", "QUARANTINE"),
    _case("s.licenses = %w[MIT GPL-2.0]\n", "ruby", "DROP"),
    _case("s.licenses = %w[MIT Apache-2.0]\n", "ruby", "KEEP"),
    _case("s.license = %q{GPL-2.0}\n", "ruby", "DROP"),
    _case("s.license = %q{Weird}\n", "ruby", "QUARANTINE"),
    _case('s.license = "MIT".freeze\n', "ruby", "KEEP"),
    _case('x = 1\n__license__ = """GPL-3.0"""\n', "python", "DROP"),
    _case('x = 1\n__license__ = """Weird"""\n', "python", "QUARANTINE"),
    _case('setup(license=("MIT", "GPL-3.0"))\n', "python", "DROP"),
    _case('setup(license=("MIT", "Weird"))\n', "python", "QUARANTINE"),
    _case("setup(license=f'Weird')\n", "python", "QUARANTINE"),
    _case("setup(license=r'GPL-3.0')\n", "python", "DROP"),
    _case("license = (\n  'MIT'\n  ' AND GPL-3.0'\n)\n", "python", "DROP"),
    _case("license = 'MIT' + ' AND GPL-3.0'\n", "python", "DROP"),
    _case("const l = {license: `GPL-3.0`}\n", "javascript", "DROP"),
    _case("const l = {license: `Weird`}\n", "javascript", "QUARANTINE"),
    _case("license = [[GPL-3.0]]\n", "lua", "DROP"),
    _case("license = [[Weird]]\n", "lua", "QUARANTINE"),
    _case("meta: {name: x, license: GPL-3.0}\n", "yaml", "DROP"),
    _case("meta: {name: x, license: Weird}\n", "yaml", "QUARANTINE"),
    _case("? license\n: GPL-3.0\n", "yaml", "DROP"),
    _case("? license\n: Weird\n", "yaml", "QUARANTINE"),
    _case("? license\nnothing\n", "yaml", "QUARANTINE"),
    _case("[metadata]\nname = x\nlicense = GPL-3.0\n", "ini", "DROP"),
    _case("[metadata]\nname = x\nlicense = GPL-3.0\n", None, "DROP"),
    _case("[metadata]\nname = x\nlicense = Weird\n", None, "QUARANTINE"),
    _case("[metadata]\nname = x\nlicense = MIT\n", None, "KEEP"),
    _case("x = {'license':" + " " * 30 + "[" + " " * 30 + "'MIT', 'GPL-3.0']}\n", "python", "DROP"),
    _case("set(LICENSE \"GPL-3.0\")\n", "cmake", "DROP"),
    _case("set(LICENSE \"Weird\")\n", "cmake", "QUARANTINE"),
    _case("license { name = 'GPL-3.0' }\n", "gradle", "DROP"),
    _case("licenses {\n  license {\n    name 'GPL-3.0'\n  }\n}\n", "gradle", "DROP"),
    _case('license = { text = "GPL-3.0" }\n', "toml", "DROP"),
    _case('license = { file = "LICENSE" }\n', "toml", "QUARANTINE"),
    _case('license = { workspace = true }\n', "toml", "KEEP"),
    _case("license.workspace = true\n", "toml", "KEEP"),
    _case("s.license = 'MIT' if x else 'Weird'\n", "ruby", "QUARANTINE"),
]


@pytest.mark.parametrize("text,lang,want", KEY_FORMS)
def test_item2_key_with_unreadable_value(text, lang, want):
    assert verdict(text, lang) == want


# null allow-list and values that are not declarations
NULL_FORMS = [
    _case("x = dict(license=None)\n", "python", "KEEP"),
    _case("x = {'license': null}\n", "javascript", "KEEP"),
    _case("license: null\n", "yaml", "KEEP"),
    _case("license: ~\n", "yaml", "KEEP"),
    _case('{"license": null}', "json", "KEEP"),
    _case("license = nil\n", "ruby", "KEEP"),
    _case("license = ''\n", "python", "KEEP"),
    _case("if license == 'foo':\n    pass\n", "python", "KEEP"),
    _case("class A:\n    license: str = ''\n", "python", "KEEP"),
    _case("interface A {\n  license: string;\n}\n", "typescript", "KEEP"),
    _case("def f(license='unknown'):\n    return 1\n", "python", "KEEP"),
    _case("def f(license='GPL-3.0'):\n    return 1\n", "python", "DROP"),
    _case("function f(license = 'whatever') {}\n", "javascript", "KEEP"),
    _case("args = parse(license=opts.license)\n", "python", "KEEP"),
    _case("sublicense = 'x'\nlicense_file = 'LICENSE'\n", "python", "KEEP"),
]


@pytest.mark.parametrize("text,lang,want", NULL_FORMS)
def test_item2_null_and_non_declaration_forms(text, lang, want):
    assert verdict(text, lang) == want


# --- item 3: any amount of whitespace before the operator and between operator and value
@pytest.mark.parametrize("n", [9, 20, 64, 200])
def test_item3_wide_alignment(n):
    assert verdict("license" + " " * n + "=> 'GPL-3.0',\n", "php") == "DROP"
    assert verdict('{"license"' + " " * n + ': "GPL-3.0"}', "json") == "DROP"
    assert verdict('{"license":' + " " * n + '"GPL-3.0"}', "markdown") == "DROP"
    assert verdict('{"license":' + " " * n + '"MIT"}', "json") == "KEEP"
    assert verdict("x = {'license':" + " " * n + "'Weird'}\n", "python") == "QUARANTINE"


def test_item3_gap_beyond_the_cap_quarantines():
    assert verdict("license =" + " " * (licence._GAP_MAX + 50) + "'GPL-3.0'\n", "python") == "QUARANTINE"


# --- item 4: unparsable JSON fallback
JSON_FALLBACK = [
    _case('{"a":1, "license"\n:\n"GPL-3.0", ', "json", "DROP"),
    _case('{"a":1, "license"\n:\n"MIT", ', "json", "QUARANTINE"),
    _case('{"a":1, "\\u006cicense": "MIT", ', "json", "QUARANTINE"),
    _case('{"a":1, "\\u006cicense": "GPL-3.0", ', "json", "DROP"),
    _case('{"a":1, "license": "\\u0047PL-3.0", ', "json", "DROP"),
    _case('{"a":1, "licen\\u0063e":\n"GPL-3.0"', "json", "DROP"),
    _case('{"a": 1, "license"  \t :  "MIT", /* c */', "json", "QUARANTINE"),
]


@pytest.mark.parametrize("text,lang,want", JSON_FALLBACK)
def test_item4_unparsable_json_fallback(text, lang, want):
    assert verdict(text, lang) == want


def test_item4_oversized_json_with_escaped_key_quarantines():
    big = '{"\\u006cicense": "MIT", "pad": "' + "a" * (licence._JSON_MAX + 10) + '"}'
    assert verdict(big, "json") == "QUARANTINE"


# --- item 5: licence objects with unknown keys
OBJECT_FORMS = [
    _case('{"license":{"key":"gpl-3.0"}}', "json", "DROP"),
    _case('{"license":{"key":"mit"}}', "json", "KEEP"),
    _case('{"license":{"spdx_id":"GPL-3.0"}}', "json", "DROP"),
    _case('{"license":{"expression":"MIT AND GPL-3.0"}}', "json", "DROP"),
    _case('{"license":{"foo":"MIT"}}', "json", "QUARANTINE"),
    _case('{"license":{"url":"https://opensource.org/licenses/MIT"}}', "json", "KEEP"),
    _case('{"license":{"url":"https://example.org/x"}}', "json", "QUARANTINE"),
    _case('{"license":{"type":"MIT","url":"https://example.org/x","extra":1}}', "json", "KEEP"),
    _case('{"license":12}', "json", "QUARANTINE"),
    _case('{"licenses":[{"key":"mit"},{"key":"gpl-2.0"}]}', "json", "DROP"),
    _case("x = {license: {key: 'gpl-3.0'}}\n", "javascript", "DROP"),
    _case("x = {license: {foo: 'MIT'}}\n", "javascript", "QUARANTINE"),
    _case("license:\n  spdx-id: GPL-3.0\n  url: https://x\n", "yaml", "DROP"),
    _case("license:\n  key: gpl-3.0\n", "yaml", "DROP"),
    _case("license:\n  key: mit\n", "yaml", "KEEP"),
    _case("license:\n  foo: bar\n", "yaml", "QUARANTINE"),
    _case("licenses:\n  - key: mit\n  - key: gpl-2.0\n", "yaml", "DROP"),
    _case("licenses:\n  - key: mit\n  - foo: bar\n", "yaml", "QUARANTINE"),
]


@pytest.mark.parametrize("text,lang,want", OBJECT_FORMS)
def test_item5_licence_objects(text, lang, want):
    assert verdict(text, lang) == want


# --- item 6: unclosed YAML flow mapping
@pytest.mark.parametrize("text,want", [
    ("license: {type: MIT\nname: x\n", "QUARANTINE"),
    ("license: {type: GPL-3.0\nname: x\n", "DROP"),
    ("license: {type: GPL-3.0}\n", "DROP"),
    ("license: {type: MIT}\n", "KEEP"),
    ("license: {type: MIT,\n  url: https://x}\n", "KEEP"),
    ("license: {foo: MIT}\n", "QUARANTINE"),
    ("licenses: [{type: MIT}, {type: GPL-2.0}]\n", "DROP"),
    ("licenses: [{type: MIT}, Sleepycat]\n", "DROP"),
])
def test_item6_yaml_flow_mapping(text, want):
    assert verdict(text, "yaml") == want


# --- item 7: XML
XML_FORMS = [
    _case("<project><licenses><license><url>https://www.gnu.org/licenses/gpl-3.0.txt</url><name>The GPL</name></license>"
          "</licenses></project>", "xml", "DROP"),
    _case("<project><licenses><license><url>https://x/y</url><name>GPL-3.0</name></license></licenses></project>", "xml", "DROP"),
    _case("<project><licenses><license><!-- c --><url>https://x/y</url><name>MIT</name></license></licenses></project>", "xml", "KEEP"),
    _case("<project><licenses><license><name><!-- c -->GPL-3.0</name></license></licenses></project>", "xml", "DROP"),
    _case("<package><metadata><license type=\"expression\">MIT AND GPL-3.0</license></metadata></package>", "xml", "DROP"),
    _case("<package><license type=\"expression\">MIT</license></package>", "xml", "KEEP"),
    _case("<m:project><m:licenses><m:license><m:name>Weird</m:name></m:license></m:licenses></m:project>", "xml", "QUARANTINE"),
    _case("<m:license><m:name>GPL-3.0</m:name></m:license>", "xml", "DROP"),
    _case("<license><foo>x</foo></license>", "xml", "QUARANTINE"),
    _case("<license spdx=\"GPL-3.0\"/>", "xml", "DROP"),
    _case("<license><name><![CDATA[GPL-3.0]]></name></license>", "xml", "DROP"),
    _case("<license><name>MIT <!-- unclosed</name></license>", "xml", "QUARANTINE"),
    _case("<license><name>Apache License, Version 2.0</name><url>http://www.apache.org/licenses/LICENSE-2.0.txt</url></license>",
          "xml", "KEEP"),
]


@pytest.mark.parametrize("text,lang,want", XML_FORMS)
def test_item7_xml(text, lang, want):
    assert verdict(text, lang) == want


# --- item 8: mismatched quotes
@pytest.mark.parametrize("text,want", [
    ("x = {'license': \"GPL-3.0'}\n", "QUARANTINE"),
    ("x = {'license': \"MIT'}\n", "QUARANTINE"),
    ("x = {'license': 'MIT\"}\n", "QUARANTINE"),
    ("license = \"MIT\n", "QUARANTINE"),
    ("license = 'MIT'\n", "KEEP"),
    ("license = 'it\"s MIT'\n", "QUARANTINE"),
])
def test_item8_mismatched_quotes(text, want):
    got = verdict(text, "python")
    if want == "QUARANTINE":
        assert got != "KEEP"
    else:
        assert got == want


def test_item8_mismatched_quote_with_copyleft_drops():
    assert verdict("x = {'license': \"GPL-3.0'}\n", "python") == "DROP"


# --- item 9: common names and urls are normalised, so they are not over-quarantined
NAME_FORMS = [
    _case("# License: BSD 3 clause\nx = 1\n", "python", "KEEP"),
    _case("/**\n * @license MIT License\n */\n", "javascript", "KEEP"),
    _case("setup(license='Apache 2.0')\n", "python", "KEEP"),
    _case("setup(license='MIT License')\n", "python", "KEEP"),
    _case("setup(license='BSD')\n", "python", "KEEP"),
    _case("setup(license='GNU General Public License v3')\n", "python", "DROP"),
    _case("package:\n  license: BSD 3-Clause\n", "yaml", "KEEP"),
    _case("about:\n  license: Acme Software License\n", "yaml", "QUARANTINE"),
    _case('license = "MIT/Apache-2.0"\n', "toml", "KEEP"),
    _case('license = "GPL-3.0/MIT"\n', "toml", "DROP"),
    _case('license = "MIT / GPL-2.0"\n', "toml", "DROP"),
    _case("# License: https://opensource.org/licenses/MIT\nx = 1\n", "python", "KEEP"),
    _case("# License: http://www.apache.org/licenses/LICENSE-2.0\nx = 1\n", "python", "KEEP"),
    _case("# License: https://www.gnu.org/licenses/gpl-3.0.html\nx = 1\n", "python", "DROP"),
    _case("# License: https://opensource.org/licenses/GPL-3.0\nx = 1\n", "python", "DROP"),
    _case("# License: https://opensource.org/licenses/Sleepycat\nx = 1\n", "python", "DROP"),
    _case('{"license": "SEE LICENSE IN LICENSE.md"}', "json", "QUARANTINE"),
    _case('{"license": "UNLICENSED"}', "json", "QUARANTINE"),
    _case("/* @license React */\n", "javascript", "QUARANTINE"),
    _case("# License: https://example.org/unknown-terms\nx = 1\n", "python", "QUARANTINE"),
    _case("# License: MIT License and GPL-3.0\nx = 1\n", "python", "DROP"),
]


@pytest.mark.parametrize("text,lang,want", NAME_FORMS)
def test_item9_common_names_and_urls(text, lang, want):
    assert verdict(text, lang) == want


def test_item9_normalise_never_hides_copyleft():
    for name in ("GPL", "GPLv2", "GNU GPL v3", "LGPL 2.1", "AGPL-3.0", "Mozilla Public License 2.0", "Sleepycat",
                 "Artistic License 2.0", "CC BY-SA 4.0"):
        assert not_kept(f"# License: {name}\nx = 1\n", "python"), name
        assert not_kept(f"setup(license='{name}')\n", "python"), name


def test_item9_bare_bsd_is_bsd_3_clause_and_documented():
    assert licence.normalise_licence_value("BSD") == "BSD-3-Clause"
    assert "BSD" in licence.normalise_licence_value.__doc__


# --- NB items
def test_nb_deep_json_without_a_licence_key_is_kept():
    deep = "[" * 250 + "1" + "]" * 250
    assert verdict(deep, "json") == "KEEP"
    assert verdict('{"a": ' + "[" * 250 + "1" + "]" * 250 + ', "license": "MIT"}', "json") == "QUARANTINE"


def test_nb_comment_key_without_space_and_banner_forms():
    assert verdict("# License:Sleepycat\nx = 1\n", "python") == "DROP"
    assert verdict("/*! @license GPL-3.0 */\n", "javascript") == "DROP"
    assert verdict("/*! License: Weird */\n", "javascript") == "QUARANTINE"
    assert verdict("//! License: GPL-3.0\n", "rust") == "DROP"


def test_nb_tab_indentation_is_consistent():
    assert verdict("licenses:\n\t- MIT\n\t- GPL-3.0\n", "yaml") == "DROP"
    assert verdict("a:\n\tlicense:\n\t\t- MIT\n\t\t- GPL-3.0\n", "yaml") == "DROP"


def test_nb_nested_licence_key_in_big_json_is_read():
    doc = '{"packages": {' + ", ".join(f'"p{i}": {{"license": "MIT"}}' for i in range(300)) + ', "z": {"license": "GPL-3.0"}}}'
    assert verdict(doc, "json") == "DROP"


def test_reader_is_linear_on_adversarial_input():
    import time
    t0 = time.time()
    for text in ("license =" + " " * 1_000_000, "license = [" * 50_000, "{license: " * 50_000, "<license>" * 50_000,
                 "license:\n" * 50_000, "\"license\" " * 100_000):
        SCAN.scan(text, None, None)
    assert time.time() - t0 < 60


# --- TOML licence tables and SPDX-bearing key suffixes
TABLE_FORMS = [
    _case('[project]\nname = "x"\n\n[project.license]\ntext = "GPL-3.0"\n', "toml", "DROP"),
    _case('[project]\nname = "x"\n\n[project.license]\ntext = "MIT"\n\n[tool.x]\nfoo = 1\n', "toml", "KEEP"),
    _case('[project.license]\nfile = "LICENSE"\n', "toml", "QUARANTINE"),
    _case('[[licenses]]\nname = "GPL-2.0"\nurl = "https://x"\n[[licenses]]\nname = "MIT"\n', "toml", "DROP"),
    _case('[project.license]\nfoo = "MIT"\n', "toml", "QUARANTINE"),
    _case("License-Expression: GPL-3.0-only\nName: x\n", None, "DROP"),
    _case("License-Expression: MIT\nName: x\n", None, "KEEP"),
    _case('license_expression = "GPL-2.0-or-later"\n', "toml", "DROP"),
    _case("license-identifier: GPL-3.0\n", "yaml", "DROP"),
]


@pytest.mark.parametrize("text,lang,want", TABLE_FORMS)
def test_toml_tables_and_expression_suffix_keys(text, lang, want):
    assert verdict(text, lang) == want


# --- real-corpus regressions found by the keep-rate measurement (v4 train sample)
CORPUS_FORMS = [
    _case("LICENSE =\nFOO = 1\n", "makefile", "KEEP"),
    _case("PAM_LICENSE = Apache\n", "makefile", "KEEP"),
    _case("PROTOBUF_LICENSE = BSD-3c\n", "makefile", "KEEP"),
    _case("RUBY_LICENSE = Ruby\n", "makefile", "QUARANTINE"),
    _case("LABEL org.label-schema.license=\"MIT\" \\n      org.label-schema.name=\"x\"\n", "dockerfile", "KEEP"),
    _case("LABEL org.label-schema.license=\"GPL-3.0\" \\n      org.label-schema.name=\"x\"\n", "dockerfile", "DROP"),
    _case("set(CPACK_RESOURCE_FILE_LICENSE \"${CMAKE_SOURCE_DIR}/LICENSE\")\n", "cmake", "KEEP"),
    _case("# This file is distributed under the MIT License (MIT).\nproject(x)\n", "cmake", "KEEP"),
    _case("# $PIP_license: <Simplified BSD License>\nx = 1\n", "makefile", "KEEP"),
    _case("# License: <GPL-3.0>\nx = 1\n", "python", "DROP"),
    _case("{\"content\": {\"license\": {\"path\": \"x\"}}}", "json", "QUARANTINE"),
    _case("{\"licenses\": [{\"licenseType\": \"MIT\", \"licenseUrl\": \"https://x/LICENSE\"}]}", "json", "KEEP"),
    _case("{\"licenses\": [{\"licenseType\": \"GPL-3.0\", \"licenseUrl\": \"https://x/LICENSE\"}]}", "json", "DROP"),
]


@pytest.mark.parametrize("text,lang,want", CORPUS_FORMS)
def test_corpus_regressions(text, lang, want):
    assert verdict(text, lang) == want


RUBY_DSL_FORMS = [
    _case('class Foo < Formula\n  license "GPL-3.0-or-later"\nend\n', "ruby", "DROP"),
    _case('class Foo < Formula\n  license "MIT"\nend\n', "ruby", "KEEP"),
    _case('class Foo < Formula\n  license any_of: ["MIT", "GPL-2.0-only"]\nend\n', "ruby", "DROP"),
    _case('class Foo < Formula\n  license all_of: ["MIT", "Apache-2.0"]\nend\n', "ruby", "KEEP"),
    _case("class Foo < Formula\n  license :cannot_represent\nend\n", "ruby", "KEEP"),
    _case("license 'Apache-2.0'\nname 'x'\n", "ruby", "KEEP"),
    _case("license 'All rights reserved'\nname 'x'\n", "ruby", "QUARANTINE"),
    _case("s.license = { :type => 'MIT', :file => 'LICENSE' }\n", "ruby", "KEEP"),
    _case("s.license = { :type => 'GPL-3.0', :file => 'LICENSE' }\n", "ruby", "DROP"),
    _case("# License:: Licensed under the Apache License, Version 2.0 (the \"License\");\nx = 1\n", "ruby", "KEEP"),
    _case("<td>License:</td><td>x</td>\n", "html", "QUARANTINE"),  # T14: HTML table licence cells are now classified fail-closed
    _case("<td>License:</td><td>MIT</td>\n", "html", "KEEP"),
]


@pytest.mark.parametrize("text,lang,want", RUBY_DSL_FORMS)
def test_ruby_dsl_and_markup_forms(text, lang, want):
    assert verdict(text, lang) == want


# --- more real-corpus regressions (expressions in code, typed literals, constants, markup)
CODE_EXPR_FORMS = [
    _case("self.licenses = [x.to_dict() for x in items]\n", "python", "KEEP"),
    _case("license = [x + '\n' for x in lines]\n", "python", "KEEP"),
    _case("this.license = (LicenseV3) in.readSerializable();\n", "java", "KEEP"),
    _case("static final String SPDX_LICENSE_IDENTIFIER = \"SPDX-License-Identifier\";\n", "java", "KEEP"),
    _case("tc := T{license: []string{\"Apache-2.0.header.txt\", \"MIT.txt\"}}\n", "go", "QUARANTINE"),
    _case("tc := T{license: []string{\"GPL-3.0\", \"MIT\"}}\n", "go", "DROP"),
    _case("tc := T{license: []string{\"MIT\", \"Apache-2.0\"}}\n", "go", "KEEP"),
    _case("// <license type=\"MIT\">\n// See LICENSE.md in the project root for full licence information\n// </license>\nclass A {}\n",
          "csharp", "KEEP"),
    _case("// <license>\n// GPL-3.0 licensed\n// </license>\nclass A {}\n", "csharp", "DROP"),
    _case("// Licensed under the MIT License <LICENSE or http://opensource.org/licenses/MIT>.\nfn main() {}\n", "rust", "KEEP"),
    _case("License: <a href=\"https://opensource.org/licenses/MIT\">MIT license</a>\n", "html", "KEEP"),
    _case("License: <a href=\"https://www.gnu.org/licenses/gpl-3.0.html\">GPL</a>\n", "html", "DROP"),
    _case("print(\"Writing proxy license: \" + x)\n", "python", "KEEP"),
    _case("# license = 'Weird'\nx = 1\n", "python", "KEEP"),
    _case("README\n\nlicense = Weird\n", "markdown", "KEEP"),
    _case("README\n\nlicense = GPL-3.0\n", "markdown", "DROP"),
]


@pytest.mark.parametrize("text,lang,want", CODE_EXPR_FORMS)
def test_code_expression_and_markup_regressions(text, lang, want):
    assert verdict(text, lang) == want


PAREN_FORMS = [
    _case("# License: Apache License, version 2.0 (https://www.apache.org/licenses/LICENSE-2.0)\nx = 1\n", "python", "KEEP"),
    _case("# License: MIT (Expat)\nx = 1\n", "python", "KEEP"),
    _case("# License: Proprietary (MIT for the docs)\nx = 1\n", "python", "QUARANTINE"),
    _case("# License: GPL (see COPYING)\nx = 1\n", "python", "DROP"),
    _case("# License: Weird (https://example.org/terms)\nx = 1\n", "python", "QUARANTINE"),
    _case("/* License: none (public domain) */\nbody {}\n", "css", "QUARANTINE"),
]


@pytest.mark.parametrize("text,lang,want", PAREN_FORMS)
def test_parenthetical_remarks_in_names(text, lang, want):
    assert verdict(text, lang) == want
