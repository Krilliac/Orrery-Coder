"""Review round 4: the token-AST tier ignores languages it does not cover (JSON), and the body-comment bare-token licence
scan no longer drops commented-out code (``mpl``/``gpl`` identifiers, ``*`` dereference lines) and finds comments with
the comment syntax of the row language (a glob or route such as ``"/api/*"`` never opens a block comment)."""
from __future__ import annotations

import json

import pytest

from import_external.canary import _v4_row
from import_external.decon import AST_TIER_LANGS, DeconAstTierError, DeconGate, DeconSuite, freeze_evals, token_ast_hashes
from import_external.framework import Verdict
from import_external.licence import FileLicenceGate, FileLicenceScanner, LicencePolicy
from import_external.parsing import JsonParser, ParserRegistry

from .helpers import ctx_for, make_spec, mk_row
from .test_review3_fixes import CPP_SOL, _registry

JSON_DOC = json.dumps({"name": "settings", "values": [{"key": f"option_{i}", "enabled": i % 2 == 0, "weight": i * 3}
                                                     for i in range(12)]}, indent=2) + "\n"


def _cpp_suite(tmp_path, records):
    pytest.importorskip("tree_sitter_cpp")
    parsers = ParserRegistry().with_tree_sitter(["cpp"])
    assert isinstance(parsers.get("json"), JsonParser)  # the default registry always carries the strict JSON parser
    reg = _registry(tmp_path, records)
    suite = DeconSuite.from_freeze(freeze_evals(reg), reg, parsers=parsers, with_base=False)
    assert suite.token_ast and suite.token_ast_required
    return suite, parsers


def test_json_is_not_an_ast_tier_language():
    assert "json" not in AST_TIER_LANGS and "python" not in AST_TIER_LANGS and "cpp" in AST_TIER_LANGS
    assert token_ast_hashes("json", JSON_DOC, ParserRegistry()) == set()


def test_json_row_passes_decon_gate_with_a_required_ast_tier(tmp_path, partial_eval_coverage):
    suite, parsers = _cpp_suite(tmp_path, [{"name": "p1", "language": "cpp", "canonical_solution": CPP_SOL}])
    ctx = ctx_for(make_spec(), decon=suite, parsers=parsers)
    res = DeconGate().check(mk_row(JSON_DOC, lang="json", path="conf/settings.json"), ctx)
    assert res.verdict is Verdict.KEEP


def test_v4_json_canary_passes_decon_gate_with_a_required_ast_tier(tmp_path, partial_eval_coverage):
    suite, parsers = _cpp_suite(tmp_path, [{"name": "p1", "language": "cpp", "canonical_solution": CPP_SOL}])
    ctx = ctx_for(make_spec(), decon=suite, parsers=parsers)
    canary = _v4_row(make_spec(), "v4_exact_json", "json", "data/sample.json", JSON_DOC, "exact_dedup")
    assert DeconGate().check(canary, ctx).verdict is Verdict.KEEP


def test_json_eval_record_does_not_abort_the_suite_build(tmp_path, partial_eval_coverage):
    suite, parsers = _cpp_suite(tmp_path, [{"name": "p1", "language": "cpp", "canonical_solution": CPP_SOL},
                                           {"name": "p2", "language": "json", "prompt": JSON_DOC}])
    assert suite.token_ast_langs == frozenset({"cpp"})


def test_covered_language_without_ast_method_still_raises_at_the_gate(tmp_path, partial_eval_coverage):
    suite, parsers = _cpp_suite(tmp_path, [{"name": "p1", "language": "cpp", "canonical_solution": CPP_SOL}])

    class NoHash:
        name = "no-hash"

        def check(self, text):
            return None

    renamed = parsers.get("cpp").rename_identifiers(CPP_SOL, "zz_")  # past the 13-gram tier, so the AST tier is reached
    parsers.register("cpp", NoHash())
    with pytest.raises(DeconAstTierError, match="function_ast_hashes"):
        DeconGate().check(mk_row(renamed, lang="cpp", path="a.cpp"), ctx_for(make_spec(), decon=suite, parsers=parsers))
    # a language outside AST_TIER_LANGS that the suite actually hashed is covered too
    assert "zig" not in AST_TIER_LANGS
    parsers.register("zig", NoHash())
    hand = DeconSuite(token_ast={1}, freeze_sha256="f" * 64, token_ast_required=True, token_ast_langs={"zig"})
    with pytest.raises(DeconAstTierError, match="function_ast_hashes"):
        DeconGate().check(mk_row(CPP_SOL, lang="zig", path="a.zig"), ctx_for(make_spec(), decon=hand, parsers=parsers))
    assert token_ast_hashes("zig", CPP_SOL, parsers) == set()  # not covered without the suite's language set


# ---------------------------------------------------------------- body-comment bare tokens


def _long(suffix):
    return "".join(f"value_{i} = compute_{i}(argument_{i}) + {i}\n" for i in range(120)) + suffix + "\n"


def _scan(text, lang, parsers=None):
    return FileLicenceScanner(LicencePolicy()).scan(text, lang, parsers)


@pytest.mark.parametrize("line,lang", [('# mpl.use("Agg")', "python"), ("# import matplotlib as mpl", "python"),
                                       ("# gpl_mode = True", "python"), ("    *mpl = 0;", "c"),
                                       ("    *GPL, rest = parts", "python")])
def test_body_scan_keeps_commented_code_and_star_lines(line, lang):
    res = _scan(_long(line), lang)
    assert res.drop_reason is None, (line, res.copyleft_hits)


# One negative per body-scan guard: each line passes every other guard, so only the named one keeps the file.

def test_body_guard_case_sensitivity_alone():
    # a comment line, a licence context word ("under"), a token shape; only the capitals-only rule stops "mpl"
    res = _scan(_long("# set mpl backend under linux"), "python")
    assert res.drop_reason is None, res.copyleft_hits


def test_body_guard_version_or_context_alone():
    # a comment line, a capital token (``GPL`` before ``_``); only the version/context requirement stops it
    res = _scan(_long("# GPL_MODE = True"), "python")
    assert res.drop_reason is None, res.copyleft_hits


@pytest.mark.parametrize("lang", ["c", None])
def test_body_guard_star_is_not_a_comment_outside_a_block(lang):
    # capitals and a version digit; only "a lone * outside a /* */ comment is code" stops it
    res = _scan(_long("    *GPL3 = x;"), lang)
    assert res.drop_reason is None, res.copyleft_hits


# Block-comment delimiters inside code or strings must not turn later code lines into comment lines.

@pytest.mark.parametrize("suffix,lang", [
    ('files = glob("**/*.py")\nSUPPORTED = ["GPL-3.0", "MIT"]', "python"),
    ('paths = glob.glob("src/*")\nif lic == "GPL-2.0":\n    pass', "python"),
    ('ROUTE = "/api/*"\nNAMES = {"LGPL-2.1": 1}', "python"),
    ('files = glob("**/*.py")\nSUPPORTED = ["GPL-3.0", "MIT"]', "shell"),
    ('const ROUTE = "/api/*";\nconst NAMES = {"LGPL-2.1": 1};', "javascript"),
    ('const char *p = "src/*";\nint GPL3 = 1;', "c"),
    ('x = "/*"\nNAMES = {"GPL-3.0": 1}', None),  # unknown language: no block tracking at all
])
def test_block_delimiters_in_code_or_strings_do_not_open_a_comment(suffix, lang):
    res = _scan(_long(suffix), lang)
    assert res.drop_reason is None, (suffix, res.copyleft_hits)


def test_body_scan_has_no_block_comments_in_python():
    res = _scan(_long("x = 1  /*\nNAMES = {'GPL-3.0': 1}\ny = 2  */"), "python")
    assert res.drop_reason is None, res.copyleft_hits


@pytest.mark.parametrize("suffix,lang", [
    ("# Licensed under the GPL-3.0", "python"),
    ("# Licensed under the GPL", "python"),
    ("# GPL version 3", "python"),
    ("x = 1  # Licensed under the GPL-3.0", "python"),
    ("# Licensed under the GPL-3.0", "shell"),
    ("// released under the MPL", "c"),
    ("/*\n * Copyright 2020 Someone\n * Licensed under the GPL\n */", "c"),
    ("/*\n * GPLv2 or later\n */", "c"),
    ('const ROUTE = "/api/*";\n/* Licensed under the GPL */', "javascript"),
    ("-- Licensed under the GPL-2.0", "sql"),
    ("# Licensed under the GPL-3.0", None),
    ("// GPLv2 or later", "unknown-lang"),
])
def test_body_scan_still_drops_real_licence_headers(suffix, lang):
    res = _scan(_long(suffix), lang)
    assert res.drop_reason == "copyleft_header", (suffix, lang, res.copyleft_hits)


def test_star_line_after_a_closed_block_is_code():
    assert _scan(_long("/* helper */\n    *GPL, rest = parts"), "c").drop_reason is None


def test_body_scan_uses_a_tree_sitter_grammar_when_loaded():
    pytest.importorskip("tree_sitter_cpp")
    parsers = ParserRegistry().with_tree_sitter(["cpp"])
    assert parsers.comment_spans("cpp", "int a; // x\n") is not None
    code = "".join(f"int value_{i} = compute_{i}({i});\n" for i in range(120))
    assert _scan(code + 'const char *p = "src/*";\nint GPL3 = 1;\n', "cpp", parsers).drop_reason is None
    hit = _scan(code + "/*\n * Licensed under the GPL\n */\n", "cpp", parsers)
    assert hit.drop_reason == "copyleft_header", hit.copyleft_hits


def test_file_licence_gate_passes_lang_and_parsers():
    gate = FileLicenceGate(FileLicenceScanner(LicencePolicy()))
    ctx = ctx_for(make_spec(), parsers=ParserRegistry())
    kept = gate.check(mk_row(_long('ROUTE = "/api/*"\nNAMES = {"LGPL-2.1": 1}'), lang="python", path="a.py"), ctx)
    assert kept.verdict is Verdict.KEEP
    dropped = gate.check(mk_row(_long("# Licensed under the GPL-3.0"), lang="python", path="b.py"), ctx)
    assert dropped.verdict is Verdict.DROP
