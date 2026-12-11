"""Tests for Orrery-Zero Phase 1 data stack:
- 16-category Python AST mutator (formatting & comment preservation, D5)
- 10-category tree-sitter-cpp mutator + optional MSVC smoke (D8)
- 32k code tokenizer v2 (B7)
- WasiJudgePool parallel lifecycle & 2x AssertionError strictness (D4)
- Real wrong-edit WASI negatives, no noop/pass shortcuts (D3)
- Genuine caller+callee multi-file episodes, zero _guard_ok (D2)
- 1 trajectory per MT episode + assistant_spans + zero-duplication views + split-disjoint templates (D1, D9)
- 38-source OrreryZeroDecontaminator with strict AST, test IO, and hard FileNotFoundError (D7)
"""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path

import pytest

from orrery import ast_mutator_v2 as am2
from orrery import code_tokenizer as ct
from orrery import cpp_mutator as cm
from orrery.posttrain_code import validate_messages
from orrery.tool_protocol import parse_action
from orrery.train_lm import legacy_tokenizer_problems, tokenizer_missing_byte_symbols
from orrery.wasi_factory import (
    OrreryZeroDecontaminator,
    default_required_eval_files as wasi_factory_default_required_eval_files,
    WasiJudgePool,
    WorkspaceEpisodeSpec,
    augment_input_preservation_tests,
    classify_wasi_failure,
    execute_workspace_episode,
    generate_ambiguous_policy_specs,
    generate_readonly_inspection_specs,
    extract_test_io_signatures,
    strict_ast_family_hashes,
)

_SCRATCH_DIR = Path(os.environ.get("ORRERY_EVAL_SCRATCH_ROOT") or (Path.home() / "orrery-scratch"))
DEFAULT_RUNTIME = _SCRATCH_DIR / "eval" / "wasm" / "runtime"
_runtime_env = os.environ.get("ORRERY_WASI_RUNTIME")
RUNTIME = Path(_runtime_env) if _runtime_env else (DEFAULT_RUNTIME if DEFAULT_RUNTIME.is_dir() else None)


@pytest.fixture(scope="module")
def judge_pool():
    if not RUNTIME or not RUNTIME.is_dir():
        pytest.skip("WASI runtime not available")
    pytest.importorskip("wasmtime")
    with WasiJudgePool(RUNTIME, workers=2) as pool:
        yield pool


@pytest.fixture(scope="module")
def decontaminator():
    missing = [p for p in wasi_factory_default_required_eval_files() if not p.is_file()]
    if missing:
        pytest.skip(f"{len(missing)} required eval files missing (set ORRERY_EVAL_SCRATCH_ROOT); first: {missing[0]}")
    return OrreryZeroDecontaminator()


def test_pure_stdlib_mutator_no_torch_import():
    src = Path(am2.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name.split(".", 1)[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".", 1)[0])
    assert not (imported & {"torch", "transformers", "numpy", "pyarrow"})
    assert len(am2.CANONICAL_CATEGORIES) >= 16
    assert set(am2.CODE_CATEGORIES) | set(am2.CONFIG_CATEGORIES) == set(am2.CANONICAL_CATEGORIES)


def test_all_16_mutation_categories_generate_and_reconstruct():
    rich_ref = (
        "import re\n"
        "def analyze_orders(items, raw_tag, limit=None):\n"
        "    # Keep leading comments and spacing verbatim (D5)\n"
        "    eff = limit if limit is not None else 4\n"
        "    acc = 0\n"
        "    cleaned = raw_tag.strip().lower()\n"
        "    copied = items.copy()\n"
        "    ordered = sorted(copied, key=lambda x: len(x))\n"
        "    counts = {}\n"
        "    for idx in range(len(ordered)):\n"
        "        tok = ordered[idx]\n"
        "        if not tok:\n"
        "            continue\n"
        "        head = tok[:2]\n"
        "        counts[head] = counts.get(head, 0) + 1\n"
        "        acc += 1\n"
        "    tags = [re.sub(r'\\s+', '_', s) for s in ordered if len(s) >= eff]\n"
        "    if not tags and acc == 0:\n"
        "        return {}\n"
        "    return counts\n"
    )
    cands = am2.generate_mutations(rich_ref, max_candidates=160, include_coupled=True)
    hit_cats = {c["category"] for c in cands}
    assert set(am2.CODE_CATEGORIES).issubset(hit_cats), f"Missing categories: {set(am2.CODE_CATEGORIES) - hit_cats}"

    for c in cands:
        ast.parse(c["source"])
        assert "# Keep leading comments and spacing verbatim (D5)" in c["source"]
        assert c["source"].count(c["old"]) == 1
        assert c["source"].replace(c["old"], c["new"], 1) == rich_ref
        assert c["diverging_substring"]
        assert c["diverging_substring"] in c["new"]
        start_l, end_l = c["line_range"]
        assert 1 <= start_l <= end_l

    cfg_scenarios = am2.generate_config_mismatch_scenarios(count=10)
    assert {s["format"] for s in cfg_scenarios} == {"json", "toml"}
    for sc in cfg_scenarios:
        tp = sc["target_path"]
        broken_cfg = sc["before_files"][tp]
        ref_cfg = sc["reference_files"][tp]
        assert broken_cfg.count(sc["old"]) == 1
        assert broken_cfg.replace(sc["old"], sc["new"], 1) == ref_cfg
        assert sc["diverging_substring"] and sc["diverging_substring"] in sc["new"]

    seed_src = "def score_tier(val):\n    if val >= 250:\n        return 'gold'\n    return 'base'\n"
    lifted = am2.lift_constant_to_config(
        seed_src, "score_tier", ["assert score_tier(250) == 'gold'", "assert score_tier(100) == 'base'"], use_toml=True
    )
    assert lifted is not None
    tp = lifted["target_path"]
    assert tp.endswith(".toml")
    assert lifted["before_files"][tp].replace(lifted["old"], lifted["new"], 1) == lifted["reference_files"][tp]


def test_ast_mutator_preserves_comments_and_large_modules():
    helpers = "\n".join(
        f"def _helper_{i}(v):\n    # Helper {i} note\n    return v + {i}\n"
        for i in range(6)
    )
    long_filler = "# " + ("long formatting comment block " * 80) + "\n"
    main_fn = (
        "def compute_pipeline_score(xs):\n"
        "    total  =  0  # double-space alignment preserved\n"
        "    for x in xs:\n"
        "        if x > 0:\n"
        "            total += _helper_0(x) + _helper_5(x)\n"
        "    return total\n"
    )
    large_src = helpers + "\n" + long_filler + main_fn
    assert len(large_src) > 2400
    preserved = am2.compact_v2(large_src)
    assert preserved is not None
    assert "# double-space alignment preserved" in preserved
    assert "total  =  0" in preserved
    assert len(preserved) == len(large_src.strip()) + 1

    cands = am2.generate_mutations(large_src, max_candidates=40, include_coupled=False)
    assert cands
    assert all("# Helper 0 note" in c["source"] for c in cands)
    non_acc = [c for c in cands if c["category"] not in ("wrong_accumulator_init", "missing_edge_guard")]
    assert non_acc and all("# double-space alignment preserved" in c["source"] and "total  =  0" in c["source"] for c in non_acc)
    assert all(c["source"].replace(c["old"], c["new"], 1) == large_src for c in cands)


def test_code_tokenizer_v2_basics(tmp_path):
    samples = [
        "def accumulate_scores(items):\n    total = 0\n    for x in items:\n        if x > 0:\n            total += x\n    return total\n",
        "int sum_pos(const std::vector<int>& xs) {\n    int s = 0;\n    for (auto x : xs) {\n        if (x > 0) s += x;\n    }\n    return s;\n}\n",
        '{"tool": "edit", "args": {"path": "src/a.py", "old": "    x = 1", "new": "    x = 2"}}\r\n',
        "\t\treturn a + b  # café UTF-8\r\n",
    ] * 40
    tok_dir = tmp_path / "mini_tok"
    fast = ct.train_code_tokenizer(tok_dir, samples, vocab_size=512, min_frequency=1)
    assert len(fast) <= 512
    assert not legacy_tokenizer_problems(fast)
    assert not tokenizer_missing_byte_symbols(fast)
    specials = ct.build_special_tokens(ct.CODE_NUM_SPECIAL_TOKENS)
    vocab = fast.get_vocab()
    for i, sp in enumerate(specials):
        assert vocab.get(sp) == i
    rt = ct.verify_round_trip(fast, samples, num_cases=64, seed=42)
    assert rt["passed"] == 64


def test_production_code_tokenizer_v2():
    from tokenizers import Tokenizer
    from orrery.artifact_paths import default_work_root

    try:
        work_root = default_work_root()
    except ValueError:
        pytest.skip("no external work root configured (set ORRERY_WORK_ROOT)")
    prod_tok = work_root / "orrery-zero" / "tokenizer" / "tok32k_code_v2" / "tokenizer.json"
    if not prod_tok.is_file():
        pytest.skip("production tok32k_code_v2 is absent from the work root (ORRERY_WORK_ROOT)")
    raw = Tokenizer.from_file(str(prod_tok))
    assert raw.get_vocab_size() == 32_768
    py_stats = ct.measure_whitespace_and_density(raw, [Path(am2.__file__).read_text(encoding="utf-8")])
    assert py_stats["whitespace_share"] < 0.12


def test_cpp_mutator_categories_and_msvc_smoke():
    cpp_ref = """// Header comment preserved
#include <vector>
#include <algorithm>

double weighted_scan(const std::vector<int>& xs, int scale) {
    // Keep comment verbatim
    if (xs.empty()) return 0.0;
    int total = 0;
    int count = 0;
    for (size_t i = 0; i < xs.size(); ++i) {
        if (xs[i] < 0) continue;
        total += xs[i] * scale;
        count += 1;
    }
    int capped = std::min(total, 100);
    if (capped == 0 || count == 0) {
        return 0.0;
    }
    return static_cast<double>(capped) / count;
}
"""
    cands = cm.mutate_cpp(cpp_ref, max_candidates=64, include_coupled=True)
    cats = {c["category"] for c in cands}
    expected_sub = {
        "cpp_off_by_one",
        "cpp_wrong_operator",
        "cpp_inverted_condition",
        "cpp_wrong_accumulator_init",
        "cpp_early_break_vs_continue",
        "cpp_missing_edge_guard",
        "cpp_integer_division_trap",
        "cpp_std_minmax_swap",
        "cpp_two_line_coupled_bug",
    }
    assert expected_sub.issubset(cats), f"Missing C++ categories: {expected_sub - cats}"
    for c in cands:
        assert "// Header comment preserved" in c["broken"]
        assert "// Keep comment verbatim" in c["broken"]
        assert cm.parse_cpp(c["broken"]) is not None
        assert c["broken"].count(c["old"]) == 1
        assert c["broken"].replace(c["old"], c["new"], 1) == cpp_ref
        assert c["diverging_substring"] in c["new"]

    if cm.DEFAULT_VCVARS64.is_file():
        harness = (
            '#define CHECK(cond) do { if (!(cond)) return 1; } while (0)\n'
            "int main() {\n"
            "    CHECK(weighted_scan({}, 2) == 0);\n"
            "    CHECK(weighted_scan({3, -1, 5}, 4) == 16);\n"
            "    return 0;\n"
            "}\n"
        )
        pick = next(c for c in cands if c["category"] == "cpp_early_break_vs_continue")
        res = cm.verify_cpp_pair_with_msvc(pick["broken"], cpp_ref, pick["old"], pick["new"], harness,
                                      allow_unsandboxed_exec=True)
        assert res["verified"] is True
        assert res["broken_returncode"] != 0 and res["fixed_returncode"] == 0


def test_wasi_judge_pool_parallel_and_lifecycle(judge_pool):
    prov = judge_pool.provenance()
    assert prov["pool_workers"] == 2
    items = [
        ("def f(x):\n    return x + 1\n", ["assert f(2) == 3"]),
        ("def f(x):\n    return x - 1\n", ["assert f(2) == 3"]),
        ("def g(s):\n    return s.strip().lower()\n", ["assert g(' HI ') == 'hi'"]),
        ("def h(xs):\n    return sorted(xs, key=int)\n", ["assert h(['10', '2']) == ['2', '10']"]),
    ]
    results = judge_pool.check_batch(items)
    assert [r["passed"] for r in results] == [True, False, True, True]

    with WasiJudgePool(RUNTIME, workers=1) as tmp_pool:
        assert tmp_pool.check("def a(): return 1", ["assert a() == 1"])["passed"]
    with pytest.raises(RuntimeError):
        tmp_pool.check("def a(): return 1", ["assert a() == 1"])


def test_wasi_rejects_non_assertion_errors_and_checks_determinism(judge_pool):
    assert classify_wasi_failure({"passed": True, "status": "passed", "output": ""}) == "passed"
    assert classify_wasi_failure({"passed": False, "status": "failed", "output": "Traceback...\nAssertionError\n"}) == "AssertionError"
    assert classify_wasi_failure({"passed": False, "status": "failed", "output": "NameError: name 'x' is not defined\n"}).startswith("non_assertion:")

    ref_code = "def safe_ratio(a, b):\n    return a + b\n"
    for label, broken_code in (
        ("SyntaxError", "def safe_ratio(a, b):\n    return a +\n"),
        ("NameError", "def safe_ratio(a, b):\n    return missing_var + b\n"),
        ("TypeError", "def safe_ratio(a, b):\n    return a + 'bad'\n"),
        ("ZeroDivisionError", "def safe_ratio(a, b):\n    return (a / 0) + b\n"),
    ):
        rejs: list[str] = []
        spec = WorkspaceEpisodeSpec(
            workspace_id=f"reject_{label}",
            mode="direct_repair",
            defect_category="wrong_operator",
            subkind=label,
            prompt="Repair src/calc.py.",
            entry_point="safe_ratio",
            entry_file="src/calc.py",
            target_path="src/calc.py",
            before_files={"README.md": "calc\n", "src/calc.py": broken_code},
            reference_files={"README.md": "calc\n", "src/calc.py": ref_code},
            tests=["assert safe_ratio(2, 3) == 5"],
            edits=[{"path": "src/calc.py", "old": broken_code, "new": ref_code, "diverging_substring": "a + b", "line_range": (2, 2)}],
        )
        assert execute_workspace_episode(spec, judge_pool, out_reject_reason=rejs) is None
        assert any(r.startswith("buggy_non_assertion:") for r in rejs), f"Expected non_assertion rejection for {label}, got {rejs}"


def test_wasi_rejects_non_failing_mutations_and_catches_shallow_alias(judge_pool):
    ref_code = (
        "def clean_sorted_words(words):\n"
        "    out = list(words)\n"
        "    out.sort()\n"
        "    return out\n"
    )
    cands = [c for c in am2.generate_mutations(ref_code, max_candidates=40) if c["category"] == "shallow_alias_input_mutation"]
    assert cands, "Expected shallow_alias_input_mutation candidate"
    cand = cands[0]

    naive_tests = ["assert clean_sorted_words(['b', 'a']) == ['a', 'b']"]
    spec_naive = WorkspaceEpisodeSpec(
        workspace_id="equiv_skip",
        mode="direct_repair",
        defect_category=cand["category"],
        subkind=cand["subkind"],
        prompt="Repair src/words.py.",
        entry_point="clean_sorted_words",
        entry_file="src/words.py",
        target_path="src/words.py",
        before_files={"README.md": "words\n", "src/words.py": cand["source"]},
        reference_files={"README.md": "words\n", "src/words.py": ref_code},
        tests=naive_tests,
        edits=[{"path": "src/words.py", "old": cand["old"], "new": cand["new"], "diverging_substring": cand["diverging_substring"], "line_range": cand["line_range"]}],
    )
    rejs: list[str] = []
    assert execute_workspace_episode(spec_naive, judge_pool, out_reject_reason=rejs) is None
    assert "buggy_unexpected_pass" in rejs

    aug_tests = augment_input_preservation_tests(naive_tests, "clean_sorted_words")
    spec_strict = WorkspaceEpisodeSpec(
        workspace_id="strict_alias",
        mode="direct_repair",
        defect_category=cand["category"],
        subkind=cand["subkind"],
        prompt="Repair src/words.py without mutating input lists.",
        entry_point="clean_sorted_words",
        entry_file="src/words.py",
        target_path="src/words.py",
        before_files={"README.md": "words\n", "src/words.py": cand["source"]},
        reference_files={"README.md": "words\n", "src/words.py": ref_code},
        tests=aug_tests,
        edits=[{"path": "src/words.py", "old": cand["old"], "new": cand["new"], "diverging_substring": cand["diverging_substring"], "line_range": cand["line_range"]}],
    )
    ep = execute_workspace_episode(spec_strict, judge_pool)
    assert ep is not None
    assert ep["mt_rows"][0]["wasi_deterministic_2x"] is True
    assert [r["passed"] for r in ep["wasi_results"]] == [False, True]
    assert all(not r["passed"] for r in ep["critic_wasi_results"])


def test_all_6_episode_modes_execute_real_wasi_and_emit_valid_views(judge_pool):
    helper_ref = "def normalize_key(text):\n    return text.strip().lower()\n"
    helper_bad = "def normalize_key(text):\n    return text.strip()\n"
    service_ref = (
        "from src.norm import normalize_key\n\n"
        "def count_unique_keys(items):\n"
        "    seen = {}\n"
        "    for item in items:\n"
        "        k = normalize_key(item)\n"
        "        seen[k] = seen.get(k, 0) + 1\n"
        "    return seen\n"
    )
    service_bad = (
        "from src.norm import normalize_key\n\n"
        "def count_unique_keys(items):\n"
        "    seen = {}\n"
        "    for item in items:\n"
        "        k = normalize_key(item)\n"
        "        seen[k] = 1\n"
        "    return seen\n"
    )
    tests = ["assert count_unique_keys([' Alpha ', 'alpha', 'Beta']) == {'alpha': 2, 'beta': 1}"]
    p1 = am2.line_patch(helper_bad, helper_ref)
    p2 = am2.line_patch(service_bad, service_ref)
    assert p1 and p2

    # Mode 1: Genuine caller+callee 2-file repair + test_file_path traceback framing (D2, D5)
    spec_m1 = WorkspaceEpisodeSpec(
        workspace_id="m1_multi",
        mode="unprompted_discovery",
        defect_category="dict_overwrite_vs_accumulate",
        subkind="two_file_caller_callee",
        prompt="Key normalization and occurrence counts are wrong. Find the source modules, read the spec, test, and repair.",
        entry_point="count_unique_keys",
        entry_file="src/counter.py",
        target_path="src/norm.py",
        read_paths=["src/counter.py", "tests/test_counter.py"],
        doc_path="docs/spec.md",
        before_files={
            "README.md": "Multi-file counter package under src/, tests/, and docs/.\n",
            "docs/spec.md": "Keys must be trimmed & lowercased, and duplicate occurrences accumulated.\n",
            "src/__init__.py": "",
            "src/norm.py": helper_bad,
            "src/counter.py": service_bad,
            "tests/test_counter.py": "from src.counter import count_unique_keys\nassert count_unique_keys([' Alpha ', 'alpha', 'Beta']) == {'alpha': 2, 'beta': 1}\n",
        },
        reference_files={
            "README.md": "Multi-file counter package under src/, tests/, and docs/.\n",
            "docs/spec.md": "Keys must be trimmed & lowercased, and duplicate occurrences accumulated.\n",
            "src/__init__.py": "",
            "src/norm.py": helper_ref,
            "src/counter.py": service_ref,
            "tests/test_counter.py": "from src.counter import count_unique_keys\nassert count_unique_keys([' Alpha ', 'alpha', 'Beta']) == {'alpha': 2, 'beta': 1}\n",
        },
        tests=tests,
        edits=[
            {"path": "src/norm.py", "old": p1[0], "new": p1[1], "diverging_substring": am2.diverging_substring(p1[0], p1[1]), "line_range": (p1[2], p1[3])},
            {"path": "src/counter.py", "old": p2[0], "new": p2[1], "diverging_substring": am2.diverging_substring(p2[0], p2[1]), "line_range": (p2[2], p2[3])},
        ],
        test_output_format="json_receipt",
        test_file_path="tests/test_counter.py",
    )
    ep1 = execute_workspace_episode(spec_m1, judge_pool)
    assert ep1 is not None
    assert len(ep1["mt_rows"]) == 1
    mt1 = ep1["mt_rows"][0]
    assert any(t["stage"] == "mt_shell" for t in mt1["assistant_turns"])
    assert any(t["stage"] == "mt_tests_fail2" for t in mt1["assistant_turns"])
    assert any("Actual CPython/WASI receipt:" in m["content"] and "tests/test_counter.py" in m["content"] for m in mt1["messages"] if m["role"] == "tool")

    # Mode 2: Direct repair (wasi_text)
    spec_m2 = WorkspaceEpisodeSpec(
        workspace_id="m2_direct",
        mode="direct_repair",
        defect_category="case_or_whitespace_norm_drop",
        subkind="drop_lower",
        prompt="Repair src/norm.py so keys are lowercased.",
        entry_point="normalize_key",
        entry_file="src/norm.py",
        target_path="src/norm.py",
        before_files={"README.md": "norm\n", "src/norm.py": helper_bad},
        reference_files={"README.md": "norm\n", "src/norm.py": helper_ref},
        tests=["assert normalize_key(' AbC ') == 'abc'"],
        edits=[{"path": "src/norm.py", "old": p1[0], "new": p1[1], "diverging_substring": am2.diverging_substring(p1[0], p1[1]), "line_range": (p1[2], p1[3])}],
        test_output_format="wasi_text",
        test_file_path="tests/test_norm.py",
    )
    ep2 = execute_workspace_episode(spec_m2, judge_pool)
    assert ep2 is not None
    assert any("CPython WASI public tests:" in m["content"] and "tests/test_norm.py" in m["content"] for m in ep2["mt_rows"][0]["messages"] if m["role"] == "tool")

    # Mode 3A: Stale-literal rejected edit recovery
    spec_m3a = WorkspaceEpisodeSpec(
        workspace_id="m3a_stale",
        mode="self_correction",
        defect_category="case_or_whitespace_norm_drop",
        subkind="stale_rejected",
        prompt="Repair src/norm.py.",
        entry_point="normalize_key",
        entry_file="src/norm.py",
        target_path="src/norm.py",
        before_files={"README.md": "norm\n", "src/norm.py": helper_bad},
        reference_files={"README.md": "norm\n", "src/norm.py": helper_ref},
        tests=["assert normalize_key(' AbC ') == 'abc'"],
        edits=[{"path": "src/norm.py", "old": p1[0], "new": p1[1], "diverging_substring": am2.diverging_substring(p1[0], p1[1]), "line_range": (p1[2], p1[3])}],
    )
    ep3a = execute_workspace_episode(spec_m3a, judge_pool)
    assert ep3a is not None
    assert any(t["stage"] == "mt_edit_rejected" for t in ep3a["mt_rows"][0]["assistant_turns"])

    # Mode 3B: Two-step WASI retry
    two_bug_ref = (
        "def compute_band(nums, thresh):\n"
        "    total = 0\n"
        "    for x in nums:\n"
        "        if x >= thresh:\n"
        "            total += x\n"
        "    return total\n"
    )
    coupled = [c for c in am2.generate_mutations(two_bug_ref, max_candidates=60, include_coupled=True) if c["category"] == "two_line_coupled_bug" and c.get("coupled_edits")]
    assert coupled
    comp = coupled[0]
    ed1, ed2 = comp["coupled_edits"]
    spec_m3b = WorkspaceEpisodeSpec(
        workspace_id="m3b_twostep",
        mode="self_correction",
        defect_category="two_line_coupled_bug",
        subkind=comp["subkind"],
        prompt="Repair src/band.py so threshold sum works.",
        entry_point="compute_band",
        entry_file="src/band.py",
        target_path="src/band.py",
        before_files={"README.md": "band\n", "src/band.py": comp["source"]},
        reference_files={"README.md": "band\n", "src/band.py": two_bug_ref},
        tests=["assert compute_band([1, 5, 10], 5) == 15", "assert compute_band([4], 5) == 0"],
        edits=[
            {"path": "src/band.py", "old": ed1["old"], "new": ed1["new"], "diverging_substring": ed1["diverging_substring"], "line_range": ed1["line_range"]},
            {"path": "src/band.py", "old": ed2["old"], "new": ed2["new"], "diverging_substring": ed2["diverging_substring"], "line_range": ed2["line_range"]},
        ],
    )
    ep3b = execute_workspace_episode(spec_m3b, judge_pool)
    assert ep3b is not None
    assert any(c["negative_kind"] == "wasi_incomplete_coupled_edit" and c["passed"] == 0.0 for c in ep3b["critic_rows"])

    # Mode 4: Config-only repair
    ep4_list = []
    for cfg_sc in am2.generate_config_mismatch_scenarios(count=2):
        spec_m4 = WorkspaceEpisodeSpec(
            workspace_id=cfg_sc["id"],
            mode="config_only",
            defect_category="config_constant_mismatch",
            subkind=cfg_sc["subkind"],
            prompt=f"Tests fail for {cfg_sc['domain']}. Inspect docs and config and fix the mismatch without breaking the loader.",
            entry_point=cfg_sc["entry_point"],
            entry_file=cfg_sc["entry_file"],
            target_path=cfg_sc["target_path"],
            read_paths=[cfg_sc["entry_file"]],
            doc_path=cfg_sc["doc_path"],
            before_files=cfg_sc["before_files"],
            reference_files=cfg_sc["reference_files"],
            tests=cfg_sc["tests"],
            edits=[{"path": cfg_sc["target_path"], "old": cfg_sc["old"], "new": cfg_sc["new"], "diverging_substring": cfg_sc["diverging_substring"], "line_range": cfg_sc["line_range"]}],
        )
        ep4 = execute_workspace_episode(spec_m4, judge_pool)
        assert ep4 is not None
        assert ep4["se_rows"][0]["path"].endswith((".json", ".toml"))
        ep4_list.append(ep4)

    # Mode 5A: Already-working
    spec_m5a = WorkspaceEpisodeSpec(
        workspace_id="m5a_work",
        mode="already_working",
        defect_category="none",
        subkind="working",
        prompt="Verify src/norm.py against the tests; edit only if tests fail.",
        entry_point="normalize_key",
        entry_file="src/norm.py",
        target_path="src/norm.py",
        before_files={"README.md": "norm\n", "src/norm.py": helper_ref},
        reference_files={"README.md": "norm\n", "src/norm.py": helper_ref},
        tests=["assert normalize_key(' HI ') == 'hi'"],
    )
    ep5a = execute_workspace_episode(spec_m5a, judge_pool)
    assert ep5a is not None
    assert not any(t["tool"] == "edit" for t in ep5a["mt_rows"][0]["assistant_turns"])

    # Mode 5B & 6: Read-only & Ambiguous policy with split-disjoint train vs dev templates (D9)
    ro_train = generate_readonly_inspection_specs(2, split="train")
    ro_dev = generate_readonly_inspection_specs(2, split="dev")
    assert {s.template_family for s in ro_train}.isdisjoint({s.template_family for s in ro_dev})
    ep5b = execute_workspace_episode(ro_train[0], judge_pool)
    assert ep5b is not None
    fin_ro = json.loads(ep5b["mt_rows"][0]["response"])
    assert fin_ro["tool"] == "final" and fin_ro["args"]["result"] == ro_train[0].expected_result

    amb_train = generate_ambiguous_policy_specs(2, split="train")
    amb_dev = generate_ambiguous_policy_specs(2, split="dev")
    assert {s.template_family for s in amb_train}.isdisjoint({s.template_family for s in amb_dev})
    ep6 = execute_workspace_episode(amb_train[0], judge_pool)
    assert ep6 is not None
    fin_amb = json.loads(ep6["mt_rows"][0]["response"])
    assert fin_amb["args"]["status"] == "needs_clarification"
    assert "question" in fin_amb["args"]["result"]

    # Check D1 (1 trajectory per MT episode, accurate assistant_spans) and D3 (no noop_copy or pass shortcuts)
    for ep in (ep1, ep2, ep3a, ep3b, *ep4_list, ep5a, ep5b, ep6):
        assert len(ep["mt_rows"]) == 1
        mt = ep["mt_rows"][0]
        validate_messages(mt["messages"], tool_mode=True)
        parse_action(mt["response"])
        assert len(mt["assistant_spans"]) == len(mt["assistant_turns"]) == mt["action_steps"]

        full_msgs = mt["messages"] + [{"role": "assistant", "content": mt["response"]}]
        joined = "\n".join(m["content"] for m in full_msgs)
        for sp in mt["assistant_spans"]:
            assert joined[sp["char_start"] : sp["char_end"]] == full_msgs[sp["turn_index"]]["content"]

        for se in ep["se_rows"]:
            assert "messages" not in se and "response" not in se
            assert se["view_of_mt_id"] == mt["id"]
            assert 0 <= se["mt_turn_index"] <= len(mt["messages"])
            parse_action(se["candidate_action"])
            for hn in se.get("hard_negatives", []):
                assert hn["kind"] != "noop_copy"
                act = parse_action(hn["response"])
                if act["tool"] == "edit":
                    assert act["args"]["new"].strip() not in {"", "pass", "return None"}

        for cr in ep["critic_rows"]:
            assert "messages" not in cr and "response" not in cr
            assert cr["view_of_mt_id"] == mt["id"]
            parse_action(cr["candidate_action"])
            assert cr["passed"] in (0.0, 1.0)
            assert cr["wasi_verified"] is True
            assert cr["is_noop"] is False
            assert cr["negative_kind"] != "noop_copy"
            if cr["passed"] == 0.0:
                assert cr["wasi_exception"] == "AssertionError"
                assert cr["wasi_deterministic_2x"] is True


def test_decontaminator_36plus_sources_hard_fail_strict_ast_and_test_io(decontaminator, tmp_path):
    assert len(decontaminator.sources_loaded) >= 38
    assert any("tool_bench.py" in s for s in decontaminator.sources_loaded)
    assert len(decontaminator.source_raw_counts) >= 38

    # Hard FileNotFoundError when any required eval source is missing (D7)
    with pytest.raises(FileNotFoundError):
        OrreryZeroDecontaminator(required_eval_files=[tmp_path / "missing_eval_suite.json"])

    clean_row = {
        "id": "clean_synthetic_001",
        "entry_point": "compute_fresh_metric_score",
        "prompt": "Compute the weighted metric score over non-empty records.",
        "reference": "def compute_fresh_metric_score(records):\n    vals = [r['val'] * 3 + 7 for r in records if r.get('ok')]\n    return sum(vals) - len(vals)\n",
        "tests": ["assert compute_fresh_metric_score([{'val': 2, 'ok': True}]) == 12"],
    }
    assert decontaminator.check_workspace_item(clean_row, strict_stems=True) is None

    # Innocent dunder method must NOT be falsely blocked on general docs
    dunder_doc = "class FreshMetricBox:\n    def __init__(self, scale):\n        self.scale = scale + 7\n"
    assert decontaminator.check_document({"text": dunder_doc}) is None

    proof = decontaminator.verify_zero_leakage([("clean_check", [clean_row])])
    assert proof["blocked_hits"] == 0
    assert proof["eval_sources_checked_count"] >= 38

    # Strict AST hash catches renamed clone of an eval snippet (even with ALL identifiers renamed)
    he_path = _SCRATCH_DIR / "data" / "raw" / "humaneval.jsonl"
    if he_path.is_file():
        first_he = json.loads(he_path.read_text(encoding="utf-8").splitlines()[0])
        canon = first_he["canonical_solution"]
        tree = ast.parse(first_he["prompt"] + "\n" + canon)
        fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef))
        idx_map: dict[str, str] = {}

        class _AlphaRenamer(ast.NodeTransformer):
            def visit_FunctionDef(self, node):
                node.name = "zz_fresh_clone_helper"
                for a in node.args.args + node.args.posonlyargs + node.args.kwonlyargs:
                    idx_map.setdefault(a.arg, f"zv_{len(idx_map)}")
                    a.arg = idx_map[a.arg]
                node.returns = None
                node.body = [
                    self.visit(s)
                    for s in node.body
                    if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str))
                ]
                return node

            def visit_Name(self, node):
                if node.id in idx_map:
                    node.id = idx_map[node.id]
                elif isinstance(node.ctx, ast.Store) and node.id not in dir(__builtins__):
                    idx_map.setdefault(node.id, f"zv_{len(idx_map)}")
                    node.id = idx_map[node.id]
                return node

        renamed = ast.unparse(_AlphaRenamer().visit(fn_node))
        hit = decontaminator.check_coding_item(prompt="", code=renamed, entry_point="zz_fresh_clone_helper", strict_stems=True)
        assert hit is not None and "blocked_strict_ast_family" in hit

        # Test-case literal IO signature check catches copied eval test pair
        io_hit = decontaminator.check_coding_item(
            prompt="",
            code="",
            tests=["assert zz_fresh_clone_helper('(()()) ((())) () ((())()())') == ['(()())', '((()))', '()', '((())()())']"],
            strict_stems=True,
        )
        assert io_hit is not None and "blocked_test_io_signature" in io_hit

    # R12 family leak + tool_bench leak still blocked
    leak_r12 = {
        "id": "leak_r12",
        "entry_point": "normalize_posix_subpath",
        "prompt": "Normalize posix subpath segments.",
        "reference": "def normalize_posix_subpath(p):\n    return p\n",
    }
    assert decontaminator.check_coding_item(
        prompt=leak_r12["prompt"], code=leak_r12["reference"], entry_point=leak_r12["entry_point"], strict_stems=True
    ) is not None
    assert decontaminator.check_document({"text": leak_r12["reference"]}) is not None

    import orrery.tool_bench as tb
    tb_first = tb.tasks()[0]
    leak_tb = {"id": "leak_tb", "prompt": tb_first.prompt, "before_files": dict(tb_first.sandbox_files)}
    assert decontaminator.check_workspace_item(leak_tb, strict_stems=True) is not None
    with pytest.raises(ValueError, match="Decontamination leak"):
        decontaminator.verify_zero_leakage([("intentional_leak", [leak_tb])])


# ---------------------------------------------------------------------------
# Pathologically nested source: a deterministic reject, never an exception (Stage 2 gate lost workers to these)
# ---------------------------------------------------------------------------


def _empty_decontaminator() -> OrreryZeroDecontaminator:
    """A decontaminator with no eval content (no scratch eval files needed): every blocklist empty."""
    d = OrreryZeroDecontaminator.__new__(OrreryZeroDecontaminator)
    for name in ("blocked_row_ids", "blocked_group_ids", "blocked_problem_hashes", "blocked_code_hashes",
                 "blocked_15grams", "blocked_ast_hashes", "blocked_strict_ast_large", "blocked_strict_ast_all",
                 "blocked_test_io_rich", "blocked_test_io_medium", "_fn_set", "_fn_fold"):
        setattr(d, name, set())
    for name in ("blocked_norm_prompts", "blocked_mbpp_ids", "_slices_other"):
        setattr(d, name, set())
    d._slices_72 = set()
    return d


_DEEP_PLUS = "def fresh_total():\n    return " + "+".join(["1"] * 400) + "\n"  # parses; deepcopy recurses too deep
_DEEP_LAMBDA = "def fresh_total():\n    return " + "lambda:" * 3000 + "1\n"  # parser stack overflow (MemoryError)
_DEEP_PLUS_PARSE = "def fresh_total():\n    return " + "+".join(["1"] * 20000) + "\n"  # RecursionError inside ast.parse


@pytest.mark.parametrize("src", [_DEEP_PLUS, _DEEP_LAMBDA, _DEEP_PLUS_PARSE])
def test_check_document_rejects_unanalyzable_deep_source(src):
    d = _empty_decontaminator()
    assert d.check_document({"text": src}) == "decontam_unanalyzable"
    assert d.check_document(src) == "decontam_unanalyzable"  # str form, same decision, repeatable


def test_check_document_still_skips_ordinary_syntax_errors_and_nested_parens():
    d = _empty_decontaminator()
    assert d.check_document({"text": "def broken(:\n    pass\n"}) is None  # not Python: AST checks skipped, as before
    assert d.check_document({"text": "def f():\n    x = " + "(" * 5000 + "1" + ")" * 5000 + "\n"}) is None  # SyntaxError


def test_other_memory_errors_are_not_mistaken_for_deep_nesting(monkeypatch):
    import orrery.wasi_factory as wf

    def boom(*_a, **_k):
        raise MemoryError("out of memory")

    monkeypatch.setattr(wf, "extract_test_io_signatures", boom)
    d = _empty_decontaminator()
    with pytest.raises(MemoryError, match="out of memory"):
        d._check_test_io("assert f(1) == 2\n")
    with monkeypatch.context() as m:  # ast is process-wide: undo before pytest itself needs it again
        m.setattr(wf.ast, "parse", boom)
        with pytest.raises(MemoryError, match="out of memory"):
            d.check_document({"text": "def f():\n    return 1\n"})
        with pytest.raises(MemoryError, match="out of memory"):
            d.check_coding_item(prompt="", code="def f():\n    return 1\n")


def test_extract_test_io_signatures_and_check_test_io_on_deep_source():
    deep = "assert fresh_total(1) == " + "-" * 30000 + "1\n"
    with pytest.raises(MemoryError):
        extract_test_io_signatures(deep)  # the extractor itself still raises; the gate-facing check turns it into a reject
    d = _empty_decontaminator()
    assert d._check_test_io(deep) == "decontam_unanalyzable"
    assert d._check_test_io([deep]) == "decontam_unanalyzable"
    assert d.check_document({"text": deep}) == "decontam_unanalyzable"
    assert d._check_test_io("assert fresh_total(1) == 2\n") is None


@pytest.mark.parametrize("src", [_DEEP_PLUS, _DEEP_LAMBDA, _DEEP_PLUS_PARSE])
def test_check_coding_item_fails_closed_on_unanalyzable_code(src):
    d = _empty_decontaminator()
    assert d.check_coding_item(prompt="", code=src) == "decontam_unanalyzable"
    assert d.check_coding_item(prompt="", code="def broken(:\n    pass\n") is None  # SyntaxError still a skip
