"""T14 (import-gate-1.5.3): remaining F166 false KEEPs — HTML inline/table/link declarations, csproj
PackageLicenseFile / PackageLicenseUrl / comment-in-PackageLicenseExpression, TOML license.file and quoted/spaced
dotted keys, SPDX PackageLicenseInfoFromFiles, camelCase/text/annotated/PROJECT_LICENSE_EXPRESSION constants, Gradle
comments.set and Maven <comments>, Kotlin DSL name.set(listOf(...)), mid-line License: in code comment banners,
Markdown README ## License and licensed-under prose (fail closed), and linear/fast kts .set( scan.
DROP = copyleft/restricted; QUARANTINE = unreadable/unclassifiable; KEEP = classified."""
from __future__ import annotations

import time

import pytest

import import_external
from import_external.licence import FileLicenceScanner, LicencePolicy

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


def verdict(text: str, lang, scan=SCAN_PINNED) -> str:
    r = scan.scan(text, lang, None)
    if r.drop_reason:
        return "DROP"
    return "QUARANTINE" if r.quarantine_reason else "KEEP"


# --- 1. HTML: <b>License:</b>, table cells, <link rel="license" href=...>
HTML_CASES = [
    ("<b>License:</b> GPL-3.0\n", "html", "DROP"),
    ("<b>License:</b> Proprietary\n", "html", "QUARANTINE"),
    ("<strong>License:</strong> AGPL-3.0\n", "html", "DROP"),
    ("<span>License</span>: Proprietary\n", "html", "QUARANTINE"),
    ("<p>License: GPL-3.0</p>\n", "html", "DROP"),
    ("<p>License: Proprietary</p>\n", "html", "QUARANTINE"),
    ("<b>License:</b> MIT \u7981\u6b62\u5546\u7528\n", "html", "QUARANTINE"),
    ('<b>License:</b> <a href="https://opensource.org/licenses/MIT">MIT</a> Personal use only\n', "html", "QUARANTINE"),
    ("<b>License:</b> <span>MIT</span> Personal use only</p>\n", "html", "QUARANTINE"),
    ("<b>License:</b>\nProprietary\n", "html", "QUARANTINE"),
    ('<td><b>License</b>:</td><td>Proprietary</td>\n', "html", "QUARANTINE"),
    ('<td>License:</td><td><a href="https://example.org/proprietary"></a></td>\n', "html", "QUARANTINE"),
    ('<a rel="license" href="https://opensource.org/licenses/MIT">Personal use only</a>\n', "html", "QUARANTINE"),
    ('<a rel="license" href="https://opensource.org/licenses/MIT">' + " " * 260 + 'Personal use only</a>\n', "html", "QUARANTINE"),
    ("<p><b>License:</b> MIT</p>\n", "html", "KEEP"),
    ('<b>License:</b> <a href="https://opensource.org/licenses/MIT">MIT</a>\n', "html", "KEEP"),
    ("<table><tr><td>License:</td><td>GPL-3.0</td></tr></table>\n", "html", "DROP"),
    ("<table><tr><td>License:</td><td>Proprietary</td></tr></table>\n", "html", "QUARANTINE"),
    ("<table><tr><th>License</th><td>Proprietary</td></tr></table>\n", "html", "QUARANTINE"),
    ("<dl><dt>License:</dt><dd>GPL-3.0</dd></dl>\n", "html", "DROP"),
    ("<dl><dt>License</dt><dd>Proprietary</dd></dl>\n", "html", "QUARANTINE"),
    ("<table><tr><td>License:</td><td>MIT</td></tr></table>\n", "html", "KEEP"),
    ('<table><tr><td>License:</td><td><a href="https://opensource.org/licenses/MIT">MIT</a></td></tr></table>\n', "html", "KEEP"),
    ('<table><tr><td>License:</td><td><a href="https://www.gnu.org/licenses/gpl-3.0.html">GPL</a></td></tr></table>\n', "html", "DROP"),
    ('<table><tr><td>License:</td><td><input type="text" name="license"/></td></tr></table>\n', "html", "KEEP"),
    ('<link rel="license" href="https://www.gnu.org/licenses/gpl-3.0.html">\n', "html", "DROP"),
    ('<link rel="license" href="https://example.org/proprietary">\n', "html", "QUARANTINE"),
    ('<link href="https://example.org/terms" rel="license">\n', "html", "QUARANTINE"),
    ('<link rel="noopener license" href="https://example.org/terms">\n', "html", "QUARANTINE"),
    ('<link rel="license" href="https://opensource.org/licenses/MIT" title="Personal use only">\n', "html", "QUARANTINE"),
    ('<link rel="license" href="https://opensource.org/licenses/MIT">\n', "html", "KEEP"),
    ('<a rel="license" href="https://example.org/proprietary">Terms</a>\n', "html", "QUARANTINE"),
    ('<a rel="license" href="https://opensource.org/licenses/MIT">MIT</a>\n', "html", "KEEP"),
    ('<link rel="stylesheet" href="https://example.org/style.css">\n', "html", "KEEP"),
]


@pytest.mark.parametrize("text,lang,want", HTML_CASES)
def test_html_inline_table_and_link_declarations(text, lang, want):
    assert verdict(text, lang) == want


# --- 2. csproj / MSBuild / NuSpec
CSPROJ_CASES = [
    ("<Project><PropertyGroup><PackageLicenseFile>LICENSE.txt</PackageLicenseFile></PropertyGroup></Project>\n", "xml", "QUARANTINE"),
    ("<Project><PropertyGroup><PackageLicenseFile>LICENSE.txt</PackageLicenseFile></PropertyGroup></Project>\n", "csproj", "QUARANTINE"),
    ("<Project><PropertyGroup><PackageLicenseFile>MIT</PackageLicenseFile></PropertyGroup></Project>\n", "csproj", "QUARANTINE"),
    ("<Project><PropertyGroup><PackageLicenseUrl>https://example.org/terms</PackageLicenseUrl></PropertyGroup></Project>\n", "xml", "QUARANTINE"),
    ("<package><metadata><licenseUrl>https://example.org/terms</licenseUrl></metadata></package>\n", "nuspec", "QUARANTINE"),
    ("<Project><PropertyGroup><PackageLicenseUrl>https://www.gnu.org/licenses/gpl-3.0.html</PackageLicenseUrl></PropertyGroup></Project>\n", "xml", "DROP"),
    ("<Project><PropertyGroup><PackageLicenseUrl>https://opensource.org/licenses/MIT</PackageLicenseUrl></PropertyGroup></Project>\n", "xml", "KEEP"),
    ("<Project><PropertyGroup><PackageLicenseExpression><!-- c -->GPL-3.0-only</PackageLicenseExpression></PropertyGroup></Project>\n", "xml", "DROP"),
    ("<Project><PropertyGroup><PackageLicenseExpression>MIT<!-- Personal use only --></PackageLicenseExpression></PropertyGroup></Project>\n", "xml", "QUARANTINE"),
    ("<Project><PropertyGroup><PackageLicenseExpression>MIT<!-- &#31105;&#27490; --></PackageLicenseExpression></PropertyGroup></Project>\n", "xml", "QUARANTINE"),
    ("<Project><PropertyGroup><PackageLicenseExpression>MIT<!-- unclosed</PackageLicenseExpression></PropertyGroup></Project>\n", "xml", "QUARANTINE"),
    ("<Project><PropertyGroup><PackageLicenseExpression Condition=\"'$(X)' == ''\">MIT</PackageLicenseExpression></PropertyGroup></Project>\n", "csproj", "KEEP"),
]


@pytest.mark.parametrize("text,lang,want", CSPROJ_CASES)
def test_csproj_license_file_url_and_comment(text, lang, want):
    assert verdict(text, lang) == want


# --- 3. TOML: license.file and quoted/spaced dotted keys & tables
TOML_CASES = [
    ('[project]\nlicense.file = "LICENSE"\n', "toml", "QUARANTINE"),
    ('project.license.file = "LICENSE"\n', "toml", "QUARANTINE"),
    ('license . file = "LICENSE"\n', "toml", "QUARANTINE"),
    ('"license"."file" = "LICENSE"\n', "toml", "QUARANTINE"),
    ("'license' . 'file' = \"LICENSE\"\n", "toml", "QUARANTINE"),
    ('"license"."text" = "GPL-3.0"\n', "toml", "DROP"),
    ('"license"."text" = "Proprietary"\n', "toml", "QUARANTINE"),
    ("'license'.text = \"Proprietary\"\n", "toml", "QUARANTINE"),
    ('license . text = "GPL-3.0"\n', "toml", "DROP"),
    ('license . text = "Proprietary"\n', "toml", "QUARANTINE"),
    ('project."license".text = "Proprietary"\n', "toml", "QUARANTINE"),
    ('"project"."license"."text" = "GPL-3.0"\n', "toml", "DROP"),
    ('[ project . license ]\ntext = "Proprietary"\n', "toml", "QUARANTINE"),
    ('[project . "license"]\ntext = "GPL-3.0"\n', "toml", "DROP"),
    ('project."license".text = "MIT"\n', "toml", "KEEP"),
    ('license . text = "MIT"\n', "toml", "KEEP"),
    ('license.workspace = true\n', "toml", "KEEP"),
]


@pytest.mark.parametrize("text,lang,want", TOML_CASES)
def test_toml_license_file_and_quoted_spaced_dotted_keys(text, lang, want):
    assert verdict(text, lang) == want


# --- 4. SPDX PackageLicenseInfoFromFiles
SPDX_TAG_CASES = [
    ("PackageLicenseInfoFromFiles: GPL-3.0-only\n", "text", "DROP"),
    ("PackageLicenseInfoFromFiles: GPL-3.0-only\n", None, "DROP"),
    ("PackageLicenseInfoFromFiles: Proprietary\n", "text", "QUARANTINE"),
    ("PackageLicenseInfoFromFiles: NOASSERTION\n", "text", "QUARANTINE"),
    ("PackageLicenseInfoFromFiles: MIT\n", "text", "KEEP"),
]


@pytest.mark.parametrize("text,lang,want", SPDX_TAG_CASES)
def test_spdx_package_license_info_from_files(text, lang, want):
    assert verdict(text, lang) == want


# --- 5. Constants: LicenseName, licenseType, LICENSE_TEXT, annotated LICENSE_ID: str, PROJECT_LICENSE_EXPRESSION
CONST_CASES = [
    ('LicenseName = "GPL-3.0"\n', "python", "DROP"),
    ('LicenseName = "Proprietary"\n', "python", "QUARANTINE"),
    ('LicenseName = "MIT"\n', "python", "KEEP"),
    ('const licenseType = "GPL-3.0";\n', "javascript", "DROP"),
    ('const licenseType = "Proprietary";\n', "javascript", "QUARANTINE"),
    ('const licenseType = "MIT";\n', "javascript", "KEEP"),
    ('LICENSE_TEXT = "GPL-3.0"\n', "python", "DROP"),
    ('LICENSE_TEXT = "Proprietary"\n', "python", "QUARANTINE"),
    ('LICENSE_TEXT = "MIT"\n', "python", "KEEP"),
    ('LICENSE_ID: str = "GPL-3.0"\n', "python", "DROP"),
    ('LICENSE_ID: str = "Proprietary"\n', "python", "QUARANTINE"),
    ('LICENSE_ID: Optional[str] = "Proprietary"\n', "python", "QUARANTINE"),
    ('LICENSE_ID: str | None = "Proprietary"\n', "python", "QUARANTINE"),
    ('const licenseType: string = "Proprietary";\n', "typescript", "QUARANTINE"),
    ('const LICENSE_ID: &str = "Proprietary";\n', "rust", "QUARANTINE"),
    ('LICENSE_ID: str = "MIT"\n', "python", "KEEP"),
    ("class A:\n    license: str = ''\n", "python", "KEEP"),
    ('PROJECT_LICENSE_EXPRESSION = "GPL-3.0"\n', "python", "DROP"),
    ('PROJECT_LICENSE_EXPRESSION = "Proprietary"\n', "python", "QUARANTINE"),
    ('PROJECT_LICENSE_EXPRESSION = "MIT"\n', "python", "KEEP"),
    ('SPDX_LICENSE_IDENTIFIER = "SPDX-License-Identifier"\n', "python", "KEEP"),
    ('SPDX_LICENSE_IDENTIFIER = "GPL-3.0"\n', "python", "DROP"),
    ('SPDX_LICENSE_IDENTIFIER = "Proprietary"\n', "python", "QUARANTINE"),
    ('projectLicenseType = "Proprietary"\n', "javascript", "QUARANTINE"),
]


@pytest.mark.parametrize("text,lang,want", CONST_CASES)
def test_constants_camel_text_annotated_and_expression(text, lang, want):
    assert verdict(text, lang) == want


# --- 6. Gradle comments.set(...) and Maven <comments>
COMMENTS_CASES = [
    ('licenses {\n  license {\n    name.set("MIT")\n    comments.set("Personal use only")\n  }\n}\n', "kts", "QUARANTINE"),
    ('licenses {\n  license {\n    name.set("MIT")\n    comments.set("GPL-3.0")\n  }\n}\n', "kts", "DROP"),
    ('licenses {\n  license {\n    name = "MIT"\n    comments = "Personal use only"\n  }\n}\n', "gradle", "QUARANTINE"),
    ("licenses {\n  license {\n    name 'MIT'\n    comments 'Personal use only'\n  }\n}\n", "groovy", "QUARANTINE"),
    ('licenses {\n  license {\n    name.set("MIT")\n    distribution.set("repo")\n  }\n}\n', "kts", "KEEP"),
    ("<project><licenses><license><name>MIT</name><comments>Personal use only</comments></license></licenses></project>\n",
     "xml", "QUARANTINE"),
    ("<project><licenses><license><comments>Personal use only</comments><name>MIT</name></license></licenses></project>\n",
     "xml", "QUARANTINE"),
    ("<project><licenses><license><name>MIT</name><comments>GPL-3.0</comments></license></licenses></project>\n",
     "xml", "DROP"),
    ("<project><licenses><license><name>MIT</name><comments>\u7981\u6b62\u5546\u7528</comments></license></licenses></project>\n",
     "xml", "QUARANTINE"),
    ("<project><licenses><license><name>MIT</name><comments>MIT</comments></license></licenses></project>\n",
     "xml", "KEEP"),
    ("<project><licenses><license><name>MIT</name><comments>See LICENSE.md for details.</comments></license></licenses></project>\n",
     "xml", "KEEP"),
    ("<project><licenses><license><name>MIT</name><distribution>repo</distribution></license></licenses></project>\n",
     "xml", "KEEP"),
]


@pytest.mark.parametrize("text,lang,want", COMMENTS_CASES)
def test_gradle_and_maven_license_comments(text, lang, want):
    assert verdict(text, lang) == want


# --- 7. Kotlin DSL name.set(listOf(...))
KTS_LIST_CASES = [
    ('licenses {\n  license {\n    name.set(listOf("MIT", "GPL-3.0"))\n  }\n}\n', "kts", "DROP"),
    ('licenses {\n  license {\n    name.set(listOf("MIT", "Proprietary"))\n  }\n}\n', "kts", "QUARANTINE"),
    ('licenses {\n  license {\n    name.set(listOf("MIT", "GPL-3.0"))\n  }\n}\n', "kotlin", "DROP"),
    ('licenses {\n  license {\n    name.set(setOf("MIT", "GPL-3.0"))\n  }\n}\n', "kts", "DROP"),
    ('licenses {\n  license {\n    name.set(arrayOf("MIT", "Proprietary"))\n  }\n}\n', "kts", "QUARANTINE"),
    ('licenses {\n  license {\n    name.set(listOf("MIT", "Apache-2.0"))\n  }\n}\n', "kts", "KEEP"),
    ('licenses {\n  license {\n    name.set(unknownFn("Proprietary"))\n  }\n}\n', "kts", "QUARANTINE"),
]


@pytest.mark.parametrize("text,lang,want", KTS_LIST_CASES)
def test_kts_name_set_list_of(text, lang, want):
    assert verdict(text, lang) == want


# --- 8. Mid-line License: in code comment banners
BANNER_CASES = [
    ("/*! foo v1.0, License: Proprietary */\nvar x = 1;\n", "javascript", "QUARANTINE"),
    ("/*! foo v1.0 | License: Proprietary */\nvar x = 1;\n", "javascript", "QUARANTINE"),
    ("/*! foo v1.0, License: Proprietary */\nbody {}\n", "css", "QUARANTINE"),
    ("/*! foo v1.0 | License: GPL-3.0 */\nvar x = 1;\n", "javascript", "DROP"),
    ("/*! foo v1.0, License: GPL-3.0 */\nvar x = 1;\n", "javascript", "DROP"),
    ("/* foo v1.0 - License: Proprietary */\nint x;\n", "c", "QUARANTINE"),
    ("// foo v1.0 | License: Proprietary\nvar x = 1;\n", "javascript", "QUARANTINE"),
    ("// foo v1.0, License: GPL-3.0\nint x;\n", "c", "DROP"),
    ("x = 1; // foo v1.0, License: Proprietary\n", "javascript", "QUARANTINE"),
    ("# foo v1.0 | License: Proprietary\nx = 1\n", "python", "QUARANTINE"),
    ("/*! foo v1.0, License: MIT */\nvar x = 1;\n", "javascript", "KEEP"),
    ("/*! foo v1.0 | License: MIT | (c) 2020 Acme */\nvar x = 1;\n", "javascript", "KEEP"),
    ("/*! foo v1.0 | License: MIT | Personal use only */\nvar x = 1;\n", "javascript", "QUARANTINE"),
    ("/*! foo v1.0 (License: Proprietary) */\nvar x = 1;\n", "javascript", "QUARANTINE"),
    ("/*! foo v1.0 (License: MIT) */\nvar x = 1;\n", "javascript", "KEEP"),
    ("/*! foo v1.0, License: MIT" + " " * 120 + "Proprietary */\nvar x = 1;\n", "javascript", "QUARANTINE"),
    ('print("Writing proxy license: " + x)\n', "python", "KEEP"),
]


@pytest.mark.parametrize("text,lang,want", BANNER_CASES)
def test_midline_license_in_code_comment_banners(text, lang, want):
    assert verdict(text, lang) == want


# --- 9. Markdown README prose (## License, licensed under ...)
MARKDOWN_PROSE_CASES = [
    ("# App\n\n## License\n\nGPL-3.0\n", "markdown", "DROP"),
    ("# App\n\n## License\n\nAGPL-3.0\n", "markdown", "DROP"),
    ("# App\n\n## License\n\nProprietary. All rights reserved.\n", "markdown", "QUARANTINE"),
    ("# App\n\n## License\n\nThis project is licensed under AGPL-3.0.\n", "markdown", "DROP"),
    ("# App\n\n## License\n\nSee [LICENSE](LICENSE) for details.\n", "markdown", "QUARANTINE"),
    ("# App\n\n## License\n\nMIT. Personal use only.\n", "markdown", "QUARANTINE"),
    ("# App\n\n## License\n\nThis project is licensed under the MIT License. Personal use only.\n", "markdown", "QUARANTINE"),
    ("# App\n\n## License\n\nThis project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details\n\n[npm-url]: https://npmjs.org/package/foo\n",
     "markdown", "KEEP"),
    ("# App\n\n## License\n\nMIT\n\n\u7981\u6b62\u5546\u7528\n", "markdown", "QUARANTINE"),
    ("# App\n\nThis project is licensed under AGPL-3.0.\n", "markdown", "DROP"),
    ("# App\n\nLicensed under GPL-3.0.\n", "markdown", "DROP"),
    ("# App\n\nThis project is licensed under Proprietary.\n", "markdown", "QUARANTINE"),
    ("# App\n\nLicense\n=======\n\nGPL-3.0\n", "markdown", "DROP"),
    ("# App\n\n## License\n\nMIT\n", "markdown", "KEEP"),
    ("# App\n\n## License\n\n[MIT](LICENSE)\n", "markdown", "KEEP"),
    ("# App\n\n## License\n\nThis project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.\n",
     "markdown", "KEEP"),
    ("# App\n\n## License\n\nCopyright (c) 2020 Acme\n\n" + MIT_TEXT + "\n", "markdown", "KEEP"),
    ("# App\n\n## License\n\nDual-licensed under Apache-2.0 or MIT.\n", "markdown", "KEEP"),
    ("# App\n\nThis project is licensed under Apache-2.0.\n", "markdown", "KEEP"),
    ("# App\n\n## License\n\nThis project is licensed under Apache-2.0. Personal use only.\n", "markdown", "QUARANTINE"),
    ("# App\n\nDependencies are licensed under their respective licenses.\n", "markdown", "KEEP"),
    ("# App\n\nThis tool is not licensed under GPL.\n", "markdown", "KEEP"),
]


@pytest.mark.parametrize("text,lang,want", MARKDOWN_PROSE_CASES)
def test_markdown_readme_prose_fail_closed(text, lang, want):
    assert verdict(text, lang) == want


# --- 10. Performance: kts .set( at 1 MB must stay linear and fast (< 2.0 s, well under 5 s budget)
def test_kts_set_1mb_is_fast_and_linear():
    for unit, reps in (('license{a.set(', 72_000), ('license { name.set(', 55_000)):
        text = unit * reps
        assert len(text) > 1_000_000
        t0 = time.perf_counter()
        got = verdict(text, "kts", SCAN)
        dt = time.perf_counter() - t0
        assert got == "QUARANTINE" and dt < 2.0, f"unit={unit!r} got={got} dt={dt:.3f}s"


def test_gate_version_is_1_5_3():
    assert import_external.GATE_VERSION == "import-gate-1.5.3"


# --- 11. Round 2 follow-up hardening (markdown fences/comments/ref-defs, HTML/MSBuild, TOML file, multiline banners)
ROUND2_MARKDOWN_CASES = [
    # 1a: fenced blocks inside ## License with # / Setext headings must not break out or invert outer fence state
    ("# App\n\n## License\n\n```text\n# Proprietary License\nCommercial use prohibited.\n```\n", "markdown", "QUARANTINE"),
    ("# App\n\n## License\n\n```\n# Note\n```\n\n## More\n\nThis project is licensed under AGPL-3.0.\n", "markdown", "DROP"),
    ("# App\n\n## License\n\n~~~text\n# Proprietary License\nCommercial use prohibited.\n~~~\n", "markdown", "QUARANTINE"),
    ("# App\n\n## License\n\n```text\nProprietary\n===========\n```\n", "markdown", "QUARANTINE"),
    ("# App\n\n## License\n\n```text\n" + "line\n" * 65 + "```\n\n## More\n\nThis project is licensed under AGPL-3.0.\n",
     "markdown", "DROP"),
    ("# App\n\n## License\n\n```text\nMIT\n```\n", "markdown", "KEEP"),
    ("# App\n\n## License\n\n```MIT```\n", "markdown", "KEEP"),
    # 1b: HTML comments inside ## License and prose grants must be inspected before tag stripping
    ("# App\n\n## License\n\n<!-- Proprietary - internal use only -->\n", "markdown", "QUARANTINE"),
    ("# App\n\n## License\n\nMIT <!-- Personal use only -->\n", "markdown", "QUARANTINE"),
    ("# App\n\n## License\n\n<!-- GPL-3.0 -->\n", "markdown", "DROP"),
    ("# App\n\n## License\n\nMIT <!-- Personal use only\n", "markdown", "QUARANTINE"),
    ("# App\n\n## License\n\n<img src=\"proprietary.png\">\n", "markdown", "QUARANTINE"),
    ("# App\n\nThis project is licensed under MIT <!-- Personal use only -->.\n", "markdown", "QUARANTINE"),
    ("# App\n\nThis project is licensed under MIT <!-- GPL-3.0 -->.\n", "markdown", "DROP"),
    ("# App\n\nThis project is licensed under MIT <!-- Personal. GPL-3.0 -->.\n", "markdown", "DROP"),
    ("# App\n\nThis project is licensed under MIT <!-- Personal use only\n", "markdown", "QUARANTINE"),
    # 1c: ## License containing only reference-link definitions must fail closed
    ("# App\n\n## License\n\n[license]: ./LICENSE-PROPRIETARY\n", "markdown", "QUARANTINE"),
    ("# App\n\n## License\n\n<!-- -->\n[license]: ./LICENSE-PROPRIETARY\n", "markdown", "QUARANTINE"),
    ("# App\n\n## License\n\n[license]: https://www.gnu.org/licenses/gpl-3.0.html\n", "markdown", "DROP"),
    ("# App\n\n## License\n\n[license]: https://opensource.org/licenses/MIT \"Custom terms\"\n", "markdown", "QUARANTINE"),
    ("# App\n\n## License\n\n[license]: https://opensource.org/licenses/MIT\n", "markdown", "KEEP"),
]


@pytest.mark.parametrize("text,lang,want", ROUND2_MARKDOWN_CASES)
def test_round2_markdown_fences_comments_and_ref_defs(text, lang, want):
    assert verdict(text, lang) == want


ROUND2_HTML_MSBUILD_CASES = [
    # 2a: HTML comment inside <a rel="license"> and License: <a href=...>
    ('<a rel="license" href="https://opensource.org/licenses/MIT"><!-- Personal use only -->MIT</a>\n', "html", "QUARANTINE"),
    ('<a rel="license" href="https://opensource.org/licenses/MIT"><!-- GPL-3.0 -->MIT</a>\n', "html", "DROP"),
    ('<a rel="license" href="https://opensource.org/licenses/MIT"><!-- Personal use only MIT</a>\n', "html", "QUARANTINE"),
    ('License: <a href="https://opensource.org/licenses/MIT"><!-- Personal use only -->MIT</a>\n', "html", "QUARANTINE"),
    ('License: <a href="https://opensource.org/licenses/MIT"><!-- GPL-3.0 -->MIT</a>\n', "html", "DROP"),
    # 2b: newline after colon / inside <p> / <td> block KV
    ("<p>License:\nProprietary</p>\n", "html", "QUARANTINE"),
    ("<p>License:\nGPL-3.0</p>\n", "html", "DROP"),
    ("<p>License:\nMIT</p>\n", "html", "KEEP"),
    ("<p>\n  License:\n  Proprietary\n</p>\n", "html", "QUARANTINE"),
    ("<p>License:\n</p>\n<p>Unrelated</p>\n", "html", "KEEP"),
    ("<td>\n  <b>License:</b>\n</td>\n<td>\n  Proprietary\n</td>\n", "html", "QUARANTINE"),
    # 2c: self-closing MSBuild tags carrying attributes
    ('<Project><PropertyGroup><PackageLicenseFile Include="LICENSE.txt" /></PropertyGroup></Project>\n',
     "csproj", "QUARANTINE"),
    ('<Project><PropertyGroup><PackageLicenseFile Include="MIT" /></PropertyGroup></Project>\n',
     "csproj", "QUARANTINE"),
    ('<Project><PropertyGroup><PackageLicenseFile Include="GPL-3.0" /></PropertyGroup></Project>\n',
     "csproj", "DROP"),
    ('<Project><PropertyGroup><PackageLicenseFile\n  Include="LICENSE.txt" /></PropertyGroup></Project>\n',
     "csproj", "QUARANTINE"),
    ('<Project><PropertyGroup><PackageLicenseExpression Include="Proprietary" /></PropertyGroup></Project>\n',
     "csproj", "QUARANTINE"),
    ('<Project><PropertyGroup><PackageLicenseExpression Include="GPL-3.0" /></PropertyGroup></Project>\n',
     "csproj", "DROP"),
    ('<Project><PropertyGroup><PackageLicenseFile /></PropertyGroup></Project>\n',
     "csproj", "KEEP"),
    ('<Project><PropertyGroup><PackageLicenseFile Condition="true" /></PropertyGroup></Project>\n',
     "csproj", "KEEP"),
]


@pytest.mark.parametrize("text,lang,want", ROUND2_HTML_MSBUILD_CASES)
def test_round2_html_comments_multiline_kv_and_self_closing_msbuild(text, lang, want):
    assert verdict(text, lang) == want


ROUND2_TOML_AND_FILE_KEY_CASES = [
    # 3: TOML [project.license] / license = { ... } file key drop evidence & PEP 621 fail-closed
    ('[project.license]\ntext = "MIT"\nfile = "GPL-3.0"\n', "toml", "DROP"),
    ('license = { text = "MIT", file = "GPL-3.0" }\n', "toml", "DROP"),
    ('[project.license]\ntext = "MIT"\nfile = "LICENSE-PROPRIETARY"\n', "toml", "QUARANTINE"),
    ('license = { text = "MIT", file = "LICENSE-PROPRIETARY" }\n', "toml", "QUARANTINE"),
    ('[project.license]\nfile = "GPL-3.0"\n', "toml", "DROP"),
    ('license = { file = "GPL-3.0" }\n', "toml", "DROP"),
    ('[project.license]\nfile = "LICENSE"\n', "toml", "QUARANTINE"),
    ('[project.license]\ntext = "MIT"\ncomments = "Personal use only"\n', "toml", "QUARANTINE"),
    # Ruby podspec control + copyleft file drop
    ("s.license = { :type => 'MIT', :file => 'LICENSE' }\n", "ruby", "KEEP"),
    ("s.license = { :type => 'MIT', :file => 'GPL-3.0' }\n", "ruby", "DROP"),
    # JSON / YAML object file key drop evidence + permissive controls
    ('{"license": {"type": "MIT", "file": "GPL-3.0"}}\n', "json", "DROP"),
    ('{"license": {"type": "MIT", "file": "LICENSE"}}\n', "json", "KEEP"),
    ("license:\n  type: MIT\n  file: GPL-3.0\n", "yaml", "DROP"),
    ("license:\n  type: MIT\n  file: LICENSE\n", "yaml", "KEEP"),
    ("license: { type: MIT, file: GPL-3.0 }\n", "yaml", "DROP"),
    ("license: { type: MIT, file: LICENSE }\n", "yaml", "KEEP"),
]


@pytest.mark.parametrize("text,lang,want", ROUND2_TOML_AND_FILE_KEY_CASES)
def test_round2_toml_and_object_file_keys(text, lang, want):
    assert verdict(text, lang) == want


ROUND2_MULTILINE_BANNER_CASES = [
    # 4: multi-line block comment banners without leading '*' on continuation lines
    ("/*!\n  foo v1.0, License: Proprietary\n*/\nvar x = 1;\n", "javascript", "QUARANTINE"),
    ("/*\n  foo v1.0 | License: GPL-3.0\n*/\nvar x = 1;\n", "javascript", "DROP"),
    ("/*!\n  foo v1.0, License: MIT\n*/\nvar x = 1;\n", "javascript", "KEEP"),
    ("/*\n  don't use, License: Proprietary\n*/\nint x = 1;\n", "c", "QUARANTINE"),
    ("/*\n  foo v1.0, License: Proprietary\n*/\nbody {}\n", "css", "QUARANTINE"),
    ("<!--\n  foo v1.0, License: Proprietary\n-->\n<div>x</div>\n", "html", "QUARANTINE"),
    ("<style>\n/*\n  foo v1.0, License: Proprietary\n*/\n</style>\n", "html", "QUARANTINE"),
    ("/*!\n  foo v1.0, License: Proprietary\n*/\nvar x = 1;\n", None, "QUARANTINE"),
    # Negative controls: code after closed comment, or /* inside string / line comment
    ("/* header */\nvar s = 'foo, License: Proprietary';\n", "javascript", "KEEP"),
    ("var g = 'a/*';\nvar s = 'foo, License: Proprietary';\n", "javascript", "KEEP"),
    ("// matches /* glob\nvar s = 'foo, License: Proprietary';\n", "javascript", "KEEP"),
    ("# matches /* glob\nmsg = 'foo, License: Proprietary'\n", "python", "KEEP"),
]


@pytest.mark.parametrize("text,lang,want", ROUND2_MULTILINE_BANNER_CASES)
def test_round2_multiline_block_comment_banners(text, lang, want):
    assert verdict(text, lang) == want


def test_round2_adversarial_1mb_file_set_and_banner_are_linear():
    t0 = time.perf_counter()
    got1 = verdict("license{file.set(" * 60_000, "kts", SCAN)
    dt1 = time.perf_counter() - t0
    assert got1 == "QUARANTINE" and dt1 < 2.0, f"file.set got={got1} dt={dt1:.3f}s"
    t1 = time.perf_counter()
    got2 = verdict("/* a */ , License: Proprietary\n" * 35_000, "javascript", SCAN)
    dt2 = time.perf_counter() - t1
    assert got2 == "KEEP" and dt2 < 2.0, f"banner got={got2} dt={dt2:.3f}s"
