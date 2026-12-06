"""Review round 4: the token-AST tier ignores languages it does not cover (JSON), and the body-comment bare-token licence
scan no longer drops commented-out code (``mpl``/``gpl`` identifiers, ``*`` dereference lines)."""
from __future__ import annotations

import json

import pytest

from import_external.canary import _v4_row
from import_external.decon import AST_TIER_LANGS, DeconAstTierError, DeconGate, DeconSuite, freeze_evals, token_ast_hashes
from import_external.framework import Verdict
from import_external.licence import FileLicenceScanner, LicencePolicy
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


@pytest.mark.parametrize("line,lang", [('# mpl.use("Agg")', "python"), ("# import matplotlib as mpl", "python"),
                                       ("# gpl_mode = True", "python"), ("    *mpl = 0;", "c"),
                                       ("    *GPL, rest = parts", "python")])
def test_body_scan_keeps_commented_code_and_star_lines(line, lang):
    res = FileLicenceScanner(LicencePolicy()).scan(_long(line), lang)
    assert res.drop_reason is None, (line, res.copyleft_hits)


@pytest.mark.parametrize("text", [
    _long("# Licensed under the GPL-3.0"),
    _long("# Licensed under the GPL"),
    _long("// released under the MPL"),
    _long("# GPL version 3"),
    _long("/*\n * Copyright 2020 Someone\n * Licensed under the GPL\n */"),
    _long("/*\n * GPLv2 or later\n */"),
])
def test_body_scan_still_drops_real_licence_headers(text):
    res = FileLicenceScanner(LicencePolicy()).scan(text, "c")
    assert res.drop_reason == "copyleft_header", (text[-80:], res.copyleft_hits)


def test_star_line_after_a_closed_block_is_code():
    text = _long("/* helper */\n    *GPL, rest = parts")
    assert FileLicenceScanner(LicencePolicy()).scan(text, "c").drop_reason is None
