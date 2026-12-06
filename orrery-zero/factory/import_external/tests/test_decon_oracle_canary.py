from __future__ import annotations

import ast
import json
import shutil
from pathlib import Path

import pytest

from import_external import cli
from import_external.canary import CanarySurvived, canary_rows, run_canaries
from import_external.decon import (DeconGate, DeconSuite, EvalFreezeError, freeze_evals, multipl_e_shell, shell_skeleton, verify_freeze)
from import_external.framework import RunContext, Verdict
from import_external.licence import SourceBlocked
from import_external.oracle import (CandidateUnit, Evidence, EvidenceKind, OracleGate, OracleResult, OracleVerdict, SelfTestFilter, admit)
from import_external.parsing import ParserRegistry
from import_external.pipeline import CONFIG_DIR, GateConfig, build_chain
from import_external.runner import Job, RunOptions, run_import
from import_external.spec import load_source

from .helpers import ListAdapter, REV, body, ctx_for, make_spec, mk_row, spec_dict, tiny_v4_index

HE_PROMPT = ("def has_close_elements(numbers, threshold):\n    \"\"\"Check if in given list of numbers, are any two numbers closer "
             "to each other than given threshold.\"\"\"\n")
HE_SOL = ("    for idx, elem in enumerate(numbers):\n        for idx2, elem2 in enumerate(numbers):\n            if idx != idx2:\n"
          "                distance = abs(elem - elem2)\n                if distance < threshold:\n                    return True\n    return False\n")
JS_PROMPT = ("Write a function that takes a list of integers and returns the sum of the squares of every element that is strictly "
             "greater than the arithmetic mean of the whole list, rounding the final result to two decimal places.")


def _registry(tmp_path: Path, rows: list[dict], name="evals.jsonl", lang=None) -> tuple[Path, Path]:
    f = tmp_path / name
    f.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    reg = tmp_path / "registry.json"
    reg.write_text(json.dumps({"schema": "orrery-eval-registry-v1", "entries": [{"id": "e1", "path": name, "kind": "jsonl", "lang": lang}]}))
    return reg, f


def test_eval_freeze_missing_file_fails_closed(tmp_path):
    reg = tmp_path / "registry.json"
    reg.write_text(json.dumps({"entries": [{"id": "e1", "path": "nope.jsonl"}]}))
    with pytest.raises(EvalFreezeError):
        freeze_evals(reg)
    reg.write_text(json.dumps({"entries": []}))
    with pytest.raises(EvalFreezeError):
        freeze_evals(reg)
    # the CLI maps it to exit 8
    code = cli.main(["freeze-evals", "--registry", str(reg), "--out", str(tmp_path / "f.json")])
    assert code == 8


def test_eval_freeze_hash_changes_when_eval_changes(tmp_path, partial_eval_coverage):
    reg, f = _registry(tmp_path, [{"task_id": "T/1", "prompt": JS_PROMPT}])
    fr1 = freeze_evals(reg, tmp_path / "freeze.json")
    verify_freeze(fr1, reg)
    f.write_text(f.read_text() + json.dumps({"task_id": "T/2", "prompt": "another prompt"}) + "\n")
    with pytest.raises(EvalFreezeError):
        verify_freeze(fr1, reg)
    fr2 = freeze_evals(reg)
    assert fr2["eval_freeze_sha256"] != fr1["eval_freeze_sha256"]
    # a run against the stale freeze exits 8 before reading any row
    code = cli.main(["run", "--source", "stack_edu", "--input", str(tmp_path), "--revision", REV, "--v4-index", str(tiny_v4_index(tmp_path)),
                     "--eval-freeze", str(tmp_path / "freeze.json"),
                     "--eval-registry", str(reg), "--out", str(tmp_path / "out")])
    assert code == 8


def test_humaneval_renamed_function_dropped(tmp_path, partial_eval_coverage):
    reg, _ = _registry(tmp_path, [{"task_id": "HumanEval/0", "prompt": HE_PROMPT, "canonical_solution": HE_SOL,
                                   "test": "assert has_close_elements([1.0, 2.0], 0.5) == False"}])
    suite = DeconSuite.from_freeze(freeze_evals(reg), reg, with_base=True)
    renamed = ("def near_pair_exists(values, limit):\n    for i, a in enumerate(values):\n        for j, b in enumerate(values):\n"
               "            if i != j:\n                gap = abs(a - b)\n                if gap < limit:\n                    return True\n    return False\n")
    row = mk_row(renamed)
    res = DeconGate().check(row, ctx_for(make_spec(), decon=suite))
    assert res.verdict is Verdict.DROP and res.reason.startswith("decon:blocked") and "ast" in res.reason


def test_13gram_overlap_non_python_dropped(tmp_path, partial_eval_coverage):
    reg, _ = _registry(tmp_path, [{"task_id": "MultiPL-E/js_1", "prompt": JS_PROMPT}], lang="javascript")
    suite = DeconSuite.from_freeze(freeze_evals(reg), reg, with_base=False)
    js = "// " + JS_PROMPT + "\nfunction f(xs) { return xs.length; }\n"
    res = DeconGate().check(mk_row(js, lang="javascript", path="a.js"), ctx_for(make_spec(), decon=suite))
    assert res.verdict is Verdict.DROP and res.reason == "decon:13gram"
    clean = DeconGate().check(mk_row("function g(ys) { return ys.map(y => y * 2); }\n", lang="javascript", path="b.js"), ctx_for(make_spec(), decon=suite))
    assert clean.verdict is Verdict.KEEP


def test_multipl_e_shell_pattern_dropped():
    usings = "".join(f"using {u};\n" for u in ("System", "System.Numerics", "System.Diagnostics", "System.Collections.Generic", "System.Linq", "System.Text", "System.Security.Cryptography"))
    cs = usings + "class Problem {\n    public static long Solve(long n) { return n * 2; }\n}\n"
    assert multipl_e_shell(cs, "csharp") == "csharp"
    res = DeconGate().check(mk_row(cs, lang="csharp", path="P.cs"), ctx_for(make_spec(), decon=DeconSuite()))
    assert res.verdict is Verdict.DROP and res.reason == "decon:multipl_e_shell"
    assert multipl_e_shell("using System;\nclass Other {}\n", "csharp") is None


def test_leetcode_cjk_title_and_id_blocked(tmp_path, partial_eval_coverage):
    reg, _ = _registry(tmp_path, [{"question_id": 724, "title": "寻找数组的中心下标 Find Pivot Index", "titleSlug": "find-pivot-index"}])
    suite = DeconSuite.from_freeze(freeze_evals(reg), reg, with_base=False)
    ctx = ctx_for(make_spec(), decon=suite)
    by_title = DeconGate().check(mk_row("# 寻找数组的中心下标 Find Pivot Index\n" + body(1)), ctx)
    by_id = DeconGate().check(mk_row("# LeetCode 724\n" + body(2)), ctx)
    assert by_title.reason == by_id.reason == "decon:problem_id"
    assert DeconGate().check(mk_row("# Pivot tables helper\n" + body(3)), ctx).verdict is Verdict.KEEP


def test_decon_repo_drop_for_eval_style_repo(tmp_path):
    suite = DeconSuite(ngrams13=__import__("import_external.decon", fromlist=["ngram_hashes"]).ngram_hashes(JS_PROMPT), freeze_sha256="f" * 64)
    hit = mk_row("# " + JS_PROMPT + "\n" + body(1), repo="alice/interview-prep", path="a/hit.py", rid="stack_edu:hit")
    other = mk_row(body(2), repo="alice/interview-prep", path="a/other.py", rid="stack_edu:other")
    clean = mk_row(body(3), repo="bob/webapp", path="b/ok.py", rid="stack_edu:ok")
    res = run_import([Job(make_spec(), ListAdapter({"u": [hit, other, clean]}), tmp_path)], GateConfig.load(),
                     RunOptions(enforce_required_gates=False, canaries=False, anomaly_min_rows=10 ** 9, decon=suite))
    kept = []
    fam = res.published[0]
    gen = fam / json.loads((fam / "FAMILY-MANIFEST.json").read_text())["generation"]
    for p in (gen / "text").glob("*.jsonl"):
        kept += [json.loads(l)["path"] for l in p.read_text().splitlines()]
    assert kept == ["b/ok.py"]
    assert (gen / "rejects" / "decon.jsonl.gz").is_file()


# ---------------------------------------------------------------- oracle

def test_model_generated_source_refused_without_independent_oracle():
    for name in ("opc_sft", "ultradata_code_l3"):
        d = json.loads((CONFIG_DIR / "sources" / "_refused" / f"{name}.json").read_text())
        d["revision"] = REV
        with pytest.raises(SourceBlocked):
            load_source(d)

        class Oracle:
            name = "o"
            kinds = frozenset({EvidenceKind.ORRERY_TESTS})

            def evaluate(self, unit, sandbox):
                return OracleResult(OracleVerdict.NO_ORACLE)
        assert load_source(d, registered_oracles=[Oracle()]).model_generated


class _Sandbox:
    def __init__(self, passed):
        self.passed = passed

    def run_self_tests(self, unit):
        return self.passed


def _unit(**kw):
    base = dict(prov_id="p", lang="python", code="def f(): pass", entry_points=("f",), generator="gen-x", seed_ref=None, self_tests=("assert f() is None",))
    base.update(kw)
    return CandidateUnit(**base)


def test_self_tests_can_only_reject():
    f = SelfTestFilter()
    assert f.run(_unit(), _Sandbox(True)) == "NO_SIGNAL"
    assert f.run(_unit(), _Sandbox(False)) == "FAIL"
    assert admit(_unit(), [], f.run(_unit(), _Sandbox(True))) is False


def _good_result(origin="orrery-tests:abc", prov="orrery"):
    ev = Evidence(EvidenceKind.ORRERY_TESTS, origin, prov, "0" * 64)
    return OracleResult(OracleVerdict.PASS, (ev,), 0.9, 0.85, 0.8, 12, 5, {"backend": "fake", "network": "none"})


def test_oracle_evidence_from_same_generator_rejected():
    assert admit(_unit(), [_good_result()], "NO_SIGNAL") is True
    for origin in ("same_row", "same_generator", "model_judge:xyz"):
        assert admit(_unit(), [_good_result(origin=origin)], "NO_SIGNAL") is False
    assert admit(_unit(), [_good_result(origin="tests-written-by-gen-x:1")], "NO_SIGNAL") is False
    assert admit(_unit(), [_good_result(), OracleResult(OracleVerdict.FAIL)], "NO_SIGNAL") is False
    weak = OracleResult(OracleVerdict.PASS, _good_result().evidence, 0.5, 0.85, 0.8, 12, 5)
    assert admit(_unit(), [weak], "NO_SIGNAL") is False
    assert admit(_unit(), [OracleResult(OracleVerdict.NO_ORACLE)], "NO_SIGNAL") is False


def test_oracle_gate_fail_closed_in_stage1():
    # the gate is the second line of defence behind load_source: prove it fails closed on its own
    gate = OracleGate()
    ctx = RunContext(spec=type("S", (), {"model_generated": True})())
    assert gate.check(mk_row(body(1)), ctx).reason == "no_independent_oracle"
    assert gate.check(mk_row(body(1)), ctx_for(make_spec())).verdict is Verdict.KEEP


# ---------------------------------------------------------------- canaries

def test_canary_survival_fails_run(tmp_path):
    cfg = GateConfig.load(disabled={"decon", "file_licence", "ai_marker"})
    res = run_import([Job(make_spec(), ListAdapter({"u": [mk_row(body(1))]}), tmp_path)], cfg, RunOptions(enforce_required_gates=False, anomaly_min_rows=10 ** 9))
    assert res.exit_code == 6 and "survived" in res.message
    assert not list(tmp_path.rglob("FAMILY-MANIFEST.json"))


@pytest.mark.parametrize("name", ["opc_annealing_human", "stack_edu", "ultradata_stack_v3_l2", "midtool_code", "tldr_pages"])
def test_canary_set_fully_dropped_for_each_stage1_adapter(name):
    spec = load_source(CONFIG_DIR / "sources" / f"{name}.json", revision=REV)
    cfg = GateConfig.load()
    from import_external.dates import DateResolver, GitCommitDateProvider, UltraDataFileTimestampProvider
    chain = build_chain(cfg, path_blocklist=__import__("import_external.adapters.midtool_code", fromlist=["BLOCKED"]).BLOCKED if name == "midtool_code" else ())
    ctx = ctx_for(spec, cfg, decon=DeconSuite(freeze_sha256="0" * 64), date_resolver=DateResolver([UltraDataFileTimestampProvider(), GitCommitDateProvider()]))
    cs = canary_rows(spec)
    assert len(cs) >= 15
    report = run_canaries(chain, ctx, cs)
    assert report["survivors"] == [] and report["total"] == len(cs)
    verdicts = {v["verdict"] for v in report["results"].values()}
    assert verdicts <= {"DROP", "QUARANTINE"} and (name == "tldr_pages" or "QUARANTINE" in verdicts)  # tldr is markdown-only: scope drops first


def test_no_model_in_gate_import_graph():
    """Static scan of the import statements of this package's own modules (tests excluded). It does NOT cover
    transitive imports: the reused ``orrery`` helpers pull in torch. What it proves is narrower and is what matters for
    decision 6: no module of the gate imports a model library or loads a model class, so no gate can call a model."""
    pkg = Path(__file__).resolve().parents[1]
    forbidden = {"torch", "sentence_transformers", "openai", "anthropic", "fasttext", "lingua", "transformers", "tensorflow", "onnxruntime"}
    offenders = []
    for py in pkg.rglob("*.py"):
        if "tests" in py.relative_to(pkg).parts:
            continue
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module.split(".")[0]]
            for n in names:
                if n in forbidden:
                    offenders.append((py.name, n))
            if isinstance(node, ast.Attribute) and node.attr in ("PreTrainedTokenizerFast", "AutoModel", "AutoModelForCausalLM"):
                offenders.append((py.name, node.attr))
    assert offenders == []


def test_runtime_canaries_from_v4_index_are_all_dropped_by_their_own_gate(tmp_path):
    from import_external.canary import runtime_canaries
    from import_external.dedup import V4Index
    spec = make_spec()
    cfg = GateConfig.load(disabled={"decon"})
    chain = build_chain(cfg)
    index = V4Index(tiny_v4_index(tmp_path))
    ctx = ctx_for(spec, cfg, v4_index=index, run_k2={})
    cs = runtime_canaries(index, spec)
    kinds = {r.canary.rsplit("_", 1)[0] for r, _ in cs}
    assert {"v4_exact", "v4_metadata_line", "v4_whitespace", "v4_near_dup", "v4_pii_raw", "heldout_exact", "heldout_near_dup"} <= kinds
    report = run_canaries(chain, ctx, cs)
    assert report["survivors"] == [] and report["total"] == len(cs) and report["skipped"] == []
    assert {v["verdict"] for v in report["results"].values()} == {"DROP"}
    assert {v["expected_gate"] for v in report["results"].values()} == {"exact_dedup", "near_dup_v4", "heldout_overlap"}
    again = [r.canary for r, _ in runtime_canaries(V4Index(tmp_path / "v4idx"), spec)]
    assert again == [r.canary for r, _ in cs]             # the samples are fixed in the index: stable across calls
