"""Review round 3: held-out repos, per-record decon language, LeetCode marker case, midtool licence state, run order,
parser capability, malformed eval lines, whole-file bare copyleft tokens, canonical repo in the whole-repo decon drop."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from import_external import GATE_IDS, reuse
from import_external import framework
from import_external.adapters.midtool_code import MidtoolCodeAdapter
from import_external.canary import CanarySurvived, CanaryUnavailable, decon_canaries, run_canaries, runtime_canaries
from import_external.decon import DeconAstTierError, DeconGate, DeconSuite, EvalFreezeError, freeze_evals, token_ast_hashes, ngram_hashes
from import_external.dedup import HeldoutOverlapGate, V4Index, V4IndexError, build_v4_index, canon_repo
from import_external.framework import Gate, GateChain, Row, Verdict
from import_external.licence import FileLicenceGate, FileLicenceScanner, LicencePolicy, RowLicenceGate
from import_external.parsing import ParserRegistry
from import_external.pipeline import LEETCODE_COPYRIGHT, GateConfig, build_chain
from import_external.runner import Job, RunOptions, run_import

from .helpers import ListAdapter, body, ctx_for, make_spec, mk_row, tiny_v4_index, write_v4_fixture

# ---------------------------------------------------------------- B1 held-out repositories

REPO_VARIANTS = ["Org/Held", "org/held", "  ORG/HELD ", "\tOrg/Held\n", "oRg/hElD"]


def test_canon_repo_is_the_split_canonicalisation():
    bms = reuse.build_multilang_shards()
    for r in REPO_VARIANTS + ["Some/Other", "unknown", "  Unknown ", "ÄÖ/Straße"]:
        assert canon_repo(r) == bms._canon(r)
    assert canon_repo("") is None and canon_repo("   ") is None and canon_repo(None) is None


def _fresh(tag):
    return "".join(f"{tag}_line_{i} = produce_{tag}_{i}(source_{i}, {i * 13})" + chr(10) for i in range(40))


def _index_with_heldout_repos(tmp_path, repos):
    raw, _ = write_v4_fixture(tmp_path / "s", {"python": [{"text": body("tr1"), "repo": "v/r1"}]})
    hp = tmp_path / "held.jsonl"
    hp.write_text("".join(json.dumps({"text": body(f"held{i}"), "repo": r}) + "\n" for i, r in enumerate(repos)), encoding="utf-8")
    build_v4_index(raw, tmp_path / "idx", [hp])
    return tmp_path / "idx"


def test_heldout_repo_variants_are_dropped_and_others_kept(tmp_path):
    index = V4Index(_index_with_heldout_repos(tmp_path, ["Org/Held", "  Other/REPO "]))
    assert index.heldout_repos == frozenset({"org/held", "other/repo"})
    assert "heldout_repos.json" in index.manifest["files"] and index.manifest["heldout_repos"] == 2  # covered by the hash
    ctx = ctx_for(make_spec(), v4_index=index, run_k2={})
    for variant in REPO_VARIANTS + ["OTHER/repo", " other/Repo"]:
        res = HeldoutOverlapGate().check(mk_row(_fresh("fresh"), repo=variant), ctx)
        assert res.verdict is Verdict.DROP and res.reason == "heldout_repo", variant
    for ok in ["org/held2", "org", "unknown", "", None]:
        assert HeldoutOverlapGate().check(mk_row(_fresh("fresh"), repo=ok), ctx).verdict is Verdict.KEEP, ok
    # a pointer row (no text yet) is judged by its repository too
    assert HeldoutOverlapGate().check(mk_row(None, repo="ORG/held"), ctx).reason == "heldout_repo"


def test_heldout_repo_list_tamper_and_missing_file_refused(tmp_path):
    d = _index_with_heldout_repos(tmp_path, ["Org/Held"])
    (d / "heldout_repos.json").write_text(json.dumps({"schema": "x", "repos": []}))
    with pytest.raises(V4IndexError, match="does not match"):
        V4Index(d)
    man = json.loads((d / "V4-INDEX-MANIFEST.json").read_text())
    man["files"].pop("heldout_repos.json")
    (d / "V4-INDEX-MANIFEST.json").write_text(json.dumps(man))
    (d / "heldout_repos.json").unlink()
    with pytest.raises(V4IndexError, match="rebuild"):
        V4Index(d)


def test_heldout_repo_canary_runs_and_catches_a_broken_gate(tmp_path, monkeypatch):
    from import_external import dedup
    spec = make_spec()
    cfg = GateConfig.load(disabled={"decon"})
    index = V4Index(tiny_v4_index(tmp_path))
    ctx = ctx_for(spec, cfg, v4_index=index, run_k2={})
    cs = [(r, e) for r, e in runtime_canaries(index, spec) if r.canary.startswith("heldout_repo")]
    assert cs and cs[0][0].repo != canon_repo(cs[0][0].repo)  # a variant spelling, not the canonical id
    report = run_canaries(build_chain(cfg), ctx, cs)
    assert report["results"]["heldout_repo_0"]["verdict"] == "DROP"
    monkeypatch.setattr(dedup.V4Index, "is_heldout_repo", lambda self, repo: False)
    with pytest.raises(CanarySurvived):
        run_canaries(build_chain(cfg), ctx, cs)


def test_index_with_no_heldout_repos_cannot_prove_the_exclusion(tmp_path):
    raw, _ = write_v4_fixture(tmp_path / "s", {"python": [{"text": body("a" * 1) + "# pad " * 40}, {"text": body("pii", extra="    # <EMAIL>\n") + "# pad " * 40}]})
    hp = tmp_path / "held.jsonl"
    hp.write_text(json.dumps({"text": body("h") + "# pad " * 40}) + "\n", encoding="utf-8")  # no "repo" field
    build_v4_index(raw, tmp_path / "idx", [hp])
    with pytest.raises(CanaryUnavailable, match="held-out repositories"):
        runtime_canaries(V4Index(tmp_path / "idx"), make_spec())


# ---------------------------------------------------------------- B2 / S2 / S3 decon

CPP_SOL = ("int weighted_total(const std::vector<int>& values, int scale) {\n    int total = 0;\n"
           "    for (size_t index = 0; index < values.size(); ++index) {\n        if (values[index] > 0) {\n"
           "            total += values[index] * scale;\n        } else {\n            total -= values[index] + scale;\n        }\n"
           "    }\n    return total + static_cast<int>(values.size());\n}\n")


def _registry(tmp_path, records, lang=None):
    f = tmp_path / "evals.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    reg = tmp_path / "registry.json"
    reg.write_text(json.dumps({"schema": "orrery-eval-registry-v1", "entries": [{"id": "e1", "path": "evals.jsonl", "kind": "jsonl", "lang": lang}]}))
    return reg


def _cpp_registry():
    pytest.importorskip("tree_sitter_cpp")
    return ParserRegistry().with_tree_sitter(["cpp"])


def test_token_ast_tier_uses_the_language_of_each_record(tmp_path, partial_eval_coverage):
    parsers = _cpp_registry()
    # registry entry has lang null, as all shipped entries do; the language is on the record (MultiPL-E style)
    reg = _registry(tmp_path, [{"name": "p1", "language": "cpp", "prompt": "x", "canonical_solution": CPP_SOL},
                               {"name": "p2", "language": "py", "prompt": "y"}])
    suite = DeconSuite.from_freeze(freeze_evals(reg), reg, parsers=parsers, with_base=False)
    assert suite.token_ast and suite.token_ast_required
    renamed = parsers.get("cpp").rename_identifiers(CPP_SOL, "zz_")
    assert renamed != CPP_SOL
    res = DeconGate().check(mk_row(renamed, lang="cpp", path="a.cpp"), ctx_for(make_spec(), decon=suite, parsers=parsers))
    assert res.verdict is Verdict.DROP and res.reason == "decon:token_ast"


def test_decon_canary_with_a_renamed_non_python_solution(tmp_path, partial_eval_coverage):
    parsers = _cpp_registry()
    reg = _registry(tmp_path, [{"name": "p1", "language": "cpp", "canonical_solution": CPP_SOL}])
    suite = DeconSuite.from_freeze(freeze_evals(reg), reg, parsers=parsers, with_base=False)
    assert suite.canary_seeds["token_ast"]["lang"] == "cpp"
    suite.canary_required = False  # this fixture has no HumanEval/MBPP records; only the token-AST seed is under test
    cs = [(r, e) for r, e in decon_canaries(make_spec(), suite) if r.canary == "decon_token_ast_renamed"]
    assert len(cs) == 1
    cfg = GateConfig.load()
    ctx = ctx_for(make_spec(), cfg, decon=suite, parsers=parsers)
    assert run_canaries(build_chain(cfg), ctx, cs)["results"]["decon_token_ast_renamed"]["verdict"] == "DROP"
    suite.token_ast = set()  # an inert tier: the canary survives that gate
    suite.token_ast_required = False
    with pytest.raises(CanarySurvived):
        run_canaries(build_chain(cfg), ctx, cs)


def test_token_ast_canary_is_not_satisfied_by_the_13gram_tier(tmp_path, partial_eval_coverage):
    parsers = _cpp_registry()
    reg = _registry(tmp_path, [{"name": "p1", "language": "cpp", "canonical_solution": CPP_SOL}])
    suite = DeconSuite.from_freeze(freeze_evals(reg), reg, parsers=parsers, with_base=False)
    suite.canary_required = False
    cs = [(r, e) for r, e in decon_canaries(make_spec(), suite) if r.canary == "decon_token_ast_renamed"]
    assert cs[0][0].upstream["canary_reason"] == "decon:token_ast"
    # the seed's own 13-grams are now in the frozen set, and the AST tier is inert: the 13-gram tier stops the row first
    suite.ngrams13 = set(suite.ngrams13) | ngram_hashes(cs[0][0].text)
    suite.token_ast = set()
    suite.token_ast_required = False
    cfg = GateConfig.load()
    ctx = ctx_for(make_spec(), cfg, decon=suite, parsers=parsers)
    with pytest.raises(CanarySurvived, match="decon:token_ast"):
        run_canaries(build_chain(cfg), ctx, cs)


def test_ast_tier_with_no_hashes_is_refused_by_name(tmp_path, partial_eval_coverage):
    parsers = _cpp_registry()
    only_python = _registry(tmp_path, [{"name": "p", "language": "python", "canonical_solution": "def f(a):\n    return a\n" * 8}])
    with pytest.raises(DeconAstTierError, match="no hashes"):
        DeconSuite.from_freeze(freeze_evals(only_python), only_python, parsers=parsers, with_base=False)
    (tmp_path / "b").mkdir()
    no_grammar = _registry(tmp_path / "b", [{"name": "p", "language": "cobol", "canonical_solution": CPP_SOL}])
    with pytest.raises(DeconAstTierError):
        DeconSuite.from_freeze(freeze_evals(no_grammar), no_grammar, parsers=parsers, with_base=False)
    assert issubclass(DeconAstTierError, EvalFreezeError)  # the CLI maps it to exit 8
    # a hand-built suite that claims the tier is required but has no hashes refuses at the gate
    suite = DeconSuite(freeze_sha256="f" * 64, token_ast_required=True)
    with pytest.raises(DeconAstTierError):
        DeconGate().check(mk_row(body(1)), ctx_for(make_spec(), decon=suite))


def test_parser_without_public_ast_method_fails_loudly(tmp_path, partial_eval_coverage):
    parsers = _cpp_registry()
    inner = parsers.get("cpp")

    class Wrapped:  # delegates check(), hides the tree: what a wrapping/caching parser looks like
        name = "wrapped"

        def check(self, text):
            return inner.check(text)

    parsers.register("cpp", Wrapped())
    with pytest.raises(DeconAstTierError, match="function_ast_hashes"):
        token_ast_hashes("cpp", CPP_SOL, parsers)
    reg = _registry(tmp_path, [{"name": "p1", "language": "cpp", "canonical_solution": CPP_SOL}])
    with pytest.raises(DeconAstTierError):
        DeconSuite.from_freeze(freeze_evals(reg), reg, parsers=parsers, with_base=False)


def test_malformed_eval_jsonl_lines_fail_closed(tmp_path, partial_eval_coverage):
    reg = _registry(tmp_path, [{"task_id": "T/1", "prompt": "x" * 40}])
    p = tmp_path / "evals.jsonl"
    p.write_text(p.read_text() + "{not json\n" + json.dumps({"task_id": "T/2"}) + "\n{also bad\n", encoding="utf-8")
    freeze = freeze_evals(reg)
    with pytest.raises(EvalFreezeError, match="2 malformed JSONL line"):
        DeconSuite.from_freeze(freeze, reg, with_base=False)


# ---------------------------------------------------------------- B3 LeetCode marker

@pytest.mark.parametrize("marker", ["Copyright (c) LeetCode", "COPYRIGHT (C) LEETCODE", "Copyright © 2020 LeetCode", "LeetCode Copyright",
                                    "leetcode (c) copyright", "Copyright 2021 leetcode", "著作权归领扣网络所有"])
def test_leetcode_marker_is_case_insensitive(marker):
    gate = FileLicenceGate(FileLicenceScanner(LicencePolicy()), extra_drop_markers=LEETCODE_COPYRIGHT)
    res = gate.check(mk_row("# " + marker + "\n" + body(1)), ctx_for(make_spec()))
    assert res.verdict is Verdict.DROP and res.reason == "leetcode_copyright"
    assert gate.check(mk_row("# solved on leetcode, practice\n" + body(2)), ctx_for(make_spec())).verdict is Verdict.KEEP


# ---------------------------------------------------------------- B4 midtool licence state

class _Lic:
    def __init__(self, answer):
        self.answer = answer

    def resolve(self, owner, repo, commit_sha):
        return self.answer


def _midtool_row(tmp_path, **kw):
    p = tmp_path / "m.jsonl"
    p.write_text(json.dumps({"owner": "o", "repo": "r", "path": "a.py", "commit_sha": "c" * 40, "sha256": "0" * 64}) + "\n")
    return next(MidtoolCodeAdapter(p, **kw).rows("00000000"))


@pytest.mark.parametrize("kw,label", [({}, "unknown"), ({"licences": _Lic(None)}, "unknown"), ({"licences": _Lic([])}, "no_license"),
                                      ({"licences": _Lic(["mit"])}, "permissive")])
def test_midtool_no_license_only_for_a_resolved_empty_list(tmp_path, kw, label):
    row = _midtool_row(tmp_path, **kw)
    assert row.licence_meta["license_type"] == label
    res = RowLicenceGate().check(row, ctx_for(make_spec("midtool_code")))
    assert (res.verdict is Verdict.QUARANTINE) == (label == "unknown")


# ---------------------------------------------------------------- S1 run order vs bit number

def test_run_order_is_separate_from_bit_numbers(monkeypatch):
    seen: list[str] = []

    class G(Gate):
        def check(self, row, ctx):
            seen.append(self.id)
            return self.keep()

    a, b = type("A", (G,), {"id": "lang_scope"})(), type("B", (G,), {"id": "exercise"})()
    row = mk_row(body(1))
    base = GateChain([b, a]).run(row, ctx_for(make_spec()), "all")
    assert seen == ["lang_scope", "exercise"]
    order = list(GATE_IDS)
    order.remove("exercise")
    order.insert(order.index("lang_scope"), "exercise")
    monkeypatch.setattr(framework, "RUN_ORDER", tuple(order))
    seen.clear()
    moved = GateChain([a, b]).run(row, ctx_for(make_spec()), "all")
    assert seen == ["exercise", "lang_scope"]
    assert moved.pass_bits == base.pass_bits == (1 << GATE_IDS.index("lang_scope")) | (1 << GATE_IDS.index("exercise"))


# ---------------------------------------------------------------- S4 whole-file bare copyleft tokens

def _long(prefix="", suffix=""):
    return prefix + "".join(f"value_{i} = compute_{i}(argument_{i}) + {i}\n" for i in range(120)) + suffix


@pytest.mark.parametrize("footer,lang", [("# Licensed under the AGPLv3", "python"), ("// released under GPLv3", "c"),
                                         ("/* GPLv3 */", "c"), ("-- This file is GPLv2+", "sql")])
def test_bare_copyleft_token_in_a_footer_comment_drops(footer, lang):
    # each footer in its own language's comment syntax: the body scan follows ``lang``
    res = FileLicenceScanner(LicencePolicy()).scan(_long(suffix=footer + "\n"), lang)
    assert res.drop_reason == "copyleft_header", footer


def test_bare_copyleft_token_false_positives_stay_kept():
    scan = FileLicenceScanner(LicencePolicy()).scan
    for text in (_long(suffix='CHOICES = "GPLv3"\n'), _long(suffix="GPL_ENABLED = False\n"), _long(suffix="gplv3_support = 1\n"),
                 _long(suffix="# this module is compatible with GPLv3 projects\n"), _long(suffix="# gplot helper\n")):
        assert scan(text, "python").drop_reason is None, text[-60:]


# ---------------------------------------------------------------- S5 whole-repo decon drop uses the canonical repo

def test_decon_repo_drop_matches_case_and_whitespace_variants(tmp_path):
    prompt = ("Write a function that takes a list of integers and returns the sum of the squares of every element that is strictly "
              "greater than the arithmetic mean of the whole list, rounding the final result to two decimal places.")
    suite = DeconSuite(ngrams13=ngram_hashes(prompt), freeze_sha256="f" * 64)
    hit = mk_row("# " + prompt + "\n" + body(1), repo="Alice/Interview-Prep", path="a/hit.py", rid="stack_edu:hit")
    variant = mk_row(body(2), repo="  alice/INTERVIEW-prep ", path="a/other.py", rid="stack_edu:other")
    clean = mk_row(body(3), repo="bob/webapp", path="b/ok.py", rid="stack_edu:ok")
    res = run_import([Job(make_spec(), ListAdapter({"u": [hit, variant, clean]}), tmp_path)], GateConfig.load(),
                     RunOptions(enforce_required_gates=False, canaries=False, anomaly_min_rows=10 ** 9, decon=suite))
    fam = res.published[0]
    gen = fam / json.loads((fam / "FAMILY-MANIFEST.json").read_text())["generation"]
    kept = [json.loads(l)["path"] for p in (gen / "text").glob("*.jsonl") for l in p.read_text().splitlines()]
    assert kept == ["b/ok.py"]
