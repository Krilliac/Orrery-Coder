"""Tests for 16-category ast_mutator_v2, WasiJudgePool, 36+-suite OrreryZeroDecontaminator, and 6-mode wasi_factory."""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import sys

import pytest

from orrery import ast_mutator_v2 as am2
from orrery.posttrain_code import validate_messages
from orrery.tool_protocol import parse_action
from orrery.wasi_factory import (
    OrreryZeroDecontaminator,
    WasiJudgePool,
    WorkspaceEpisodeSpec,
    augment_input_preservation_tests,
    execute_workspace_episode,
    generate_ambiguous_policy_specs,
    generate_readonly_inspection_specs,
)

DEFAULT_RUNTIME = Path(r"D:\CodexScratch\orrery-coder-20261201\eval\wasm\runtime")
RUNTIME = Path(os.environ.get("ORRERY_WASI_RUNTIME") or (str(DEFAULT_RUNTIME) if DEFAULT_RUNTIME.is_dir() else ""))


@pytest.fixture(scope="module")
def judge_pool():
    if not RUNTIME or not RUNTIME.is_dir():
        pytest.skip("WASI runtime not available")
    pytest.importorskip("wasmtime")
    with WasiJudgePool(RUNTIME, workers=2) as pool:
        yield pool


@pytest.fixture(scope="module")
def decontaminator():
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
        assert c["source"].count(c["old"]) == 1
        assert c["source"].replace(c["old"], c["new"], 1) == rich_ref
        assert c["diverging_substring"]
        assert c["diverging_substring"] in c["new"]
        start_l, end_l = c["line_range"]
        assert 1 <= start_l <= end_l

    # Verify config_constant_mismatch (16b) covers both JSON and TOML
    cfg_scenarios = am2.generate_config_mismatch_scenarios(count=10)
    assert {s["format"] for s in cfg_scenarios} == {"json", "toml"}
    for sc in cfg_scenarios:
        tp = sc["target_path"]
        broken_cfg = sc["before_files"][tp]
        ref_cfg = sc["reference_files"][tp]
        assert broken_cfg.count(sc["old"]) == 1
        assert broken_cfg.replace(sc["old"], sc["new"], 1) == ref_cfg
        assert sc["diverging_substring"] and sc["diverging_substring"] in sc["new"]

    # Verify lift_constant_to_config on a seed function
    seed_src = "def score_tier(val):\n    if val >= 250:\n        return 'gold'\n    return 'base'\n"
    lifted = am2.lift_constant_to_config(
        seed_src, "score_tier", ["assert score_tier(250) == 'gold'", "assert score_tier(100) == 'base'"], use_toml=True
    )
    assert lifted is not None
    tp = lifted["target_path"]
    assert tp.endswith(".toml")
    assert lifted["before_files"][tp].replace(lifted["old"], lifted["new"], 1) == lifted["reference_files"][tp]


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

    # Standalone pool close lifecycle check
    with WasiJudgePool(RUNTIME, workers=1) as tmp_pool:
        assert tmp_pool.check("def a(): return 1", ["assert a() == 1"])["passed"]
    with pytest.raises(RuntimeError):
        tmp_pool.check("def a(): return 1", ["assert a() == 1"])


def test_wasi_rejects_non_failing_mutations_and_catches_shallow_alias(judge_pool):
    ref_code = (
        "def clean_sorted_words(words):\n"
        "    out = list(words)\n"
        "    out.sort()\n"
        "    return out\n"
    )
    # Equivalent non-failing mutation: naive test doesn't check input mutation -> must be rejected when tests pass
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
    # Must return None because naive test passes on broken mutation!
    assert execute_workspace_episode(spec_naive, judge_pool) is None

    # With input-preservation augmentation, WASI catches the in-place alias mutation!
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
    assert [r["passed"] for r in ep["wasi_results"]] == [False, True]
    assert all(not r["passed"] for r in ep["critic_wasi_results"])


def test_all_6_episode_modes_execute_real_wasi_and_emit_valid_rows(judge_pool):
    helper_ref = (
        "def normalize_key(text):\n"
        "    return text.strip().lower()\n"
    )
    helper_bad = (
        "def normalize_key(text):\n"
        "    return text.strip()\n"
    )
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
    tests = [
        "assert count_unique_keys([' Alpha ', 'alpha', 'Beta']) == {'alpha': 2, 'beta': 1}",
    ]
    p1 = am2.line_patch(helper_bad, helper_ref)
    p2 = am2.line_patch(service_bad, service_ref)
    assert p1 and p2

    # Mode 1: Unprompted multi-file discovery + 2-file repair (json_receipt format)
    spec_m1 = WorkspaceEpisodeSpec(
        workspace_id="m1_multi",
        mode="unprompted_discovery",
        defect_category="dict_overwrite_vs_accumulate",
        subkind="multi_file_repair",
        prompt="Key normalization and occurrence counts are wrong. Find the source modules, read the spec, test, and repair.",
        entry_point="count_unique_keys",
        entry_file="src/counter.py",
        target_path="src/norm.py",
        read_paths=["src/counter.py"],
        doc_path="docs/spec.md",
        before_files={
            "README.md": "Multi-file counter package under src/ and docs/.\n",
            "docs/spec.md": "Keys must be trimmed & lowercased, and duplicate occurrences accumulated.\n",
            "src/__init__.py": "",
            "src/norm.py": helper_bad,
            "src/counter.py": service_bad,
        },
        reference_files={
            "README.md": "Multi-file counter package under src/ and docs/.\n",
            "docs/spec.md": "Keys must be trimmed & lowercased, and duplicate occurrences accumulated.\n",
            "src/__init__.py": "",
            "src/norm.py": helper_ref,
            "src/counter.py": service_ref,
        },
        tests=tests,
        edits=[
            {"path": "src/norm.py", "old": p1[0], "new": p1[1], "diverging_substring": am2.diverging_substring(p1[0], p1[1]), "line_range": (p1[2], p1[3])},
            {"path": "src/counter.py", "old": p2[0], "new": p2[1], "diverging_substring": am2.diverging_substring(p2[0], p2[1]), "line_range": (p2[2], p2[3])},
        ],
        test_output_format="json_receipt",
    )
    ep1 = execute_workspace_episode(spec_m1, judge_pool)
    assert ep1 is not None
    assert any(r["stage"] == "mt_shell" for r in ep1["mt_rows"])
    assert any("Actual CPython/WASI receipt:" in m["content"] for r in ep1["mt_rows"] for m in r["messages"] if m["role"] == "tool")
    assert len(ep1["critic_rows"]) >= 2

    # Mode 2: Direct-path repair (wasi_text format)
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
    )
    ep2 = execute_workspace_episode(spec_m2, judge_pool)
    assert ep2 is not None
    assert any("CPython WASI public tests:" in m["content"] for r in ep2["mt_rows"] for m in r["messages"] if m["role"] == "tool")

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
    assert any(r["stage"] == "mt_edit_rejected" for r in ep3a["mt_rows"])

    # Mode 3B: Two-step WASI retry (edit1 fails WASI -> edit2 passes WASI)
    two_bug_ref = (
        "def compute_band(nums, thresh):\n"
        "    total = 0\n"
        "    for x in nums:\n"
        "        if x >= thresh:\n"
        "            total += x\n"
        "    return total\n"
    )
    cands_3b = am2.generate_mutations(two_bug_ref, max_candidates=60, include_coupled=True)
    coupled = [c for c in cands_3b if c["category"] == "two_line_coupled_bug" and c.get("coupled_edits")]
    assert coupled, "Expected coupled 2-edit bug"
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
    assert any(c["negative_kind"] == "wasi_intermediate_incomplete" and c["passed"] == 0.0 for c in ep3b["critic_rows"])

    # Mode 4: Config-only repair (TOML and JSON)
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
    assert not any(json.loads(r["response"])["tool"] == "edit" for r in ep5a["mt_rows"])

    # Mode 5B: Read-only repo/CI inspection
    ro_spec = generate_readonly_inspection_specs(1)[0]
    ep5b = execute_workspace_episode(ro_spec, judge_pool)
    assert ep5b is not None
    fin_ro = json.loads(ep5b["mt_rows"][-1]["response"])
    assert fin_ro["tool"] == "final" and fin_ro["args"]["result"] == ro_spec.expected_result

    # Mode 6: Ambiguous policy abstention
    amb_spec = generate_ambiguous_policy_specs(1)[0]
    ep6 = execute_workspace_episode(amb_spec, judge_pool)
    assert ep6 is not None
    fin_amb = json.loads(ep6["mt_rows"][-1]["response"])
    assert fin_amb["args"]["status"] == "needs_clarification"
    assert "question" in fin_amb["args"]["result"]

    # Validate EVERY emitted MT & SE row against posttrain_code.validate_messages + parse_action
    for ep in (ep1, ep2, ep3a, ep3b, ep4, ep5a, ep5b, ep6):
        for r in ep["mt_rows"] + ep["se_rows"]:
            validate_messages(r["messages"], tool_mode=True)
            parse_action(r["response"])
        for c in ep["critic_rows"]:
            validate_messages(c["messages"], tool_mode=True)
            parse_action(c["response"])
            assert c["passed"] in (0.0, 1.0)
            assert c["wasi_verified"] is True


def test_decontaminator_36plus_sources_and_leak_catching(decontaminator):
    assert len(decontaminator.sources_loaded) >= 36
    assert any("tool_bench.py" in s for s in decontaminator.sources_loaded)

    clean_row = {
        "id": "clean_synthetic_001",
        "entry_point": "compute_fresh_metric_score",
        "prompt": "Compute the weighted metric score over non-empty records.",
        "reference": "def compute_fresh_metric_score(records):\n    vals = [r['val'] * 3 + 7 for r in records if r.get('ok')]\n    return sum(vals) - len(vals)\n",
        "tests": ["assert compute_fresh_metric_score([{'val': 2, 'ok': True}]) == 12"],
    }
    assert decontaminator.check_workspace_item(clean_row, strict_stems=True) is None
    proof = decontaminator.verify_zero_leakage([("clean_check", [clean_row])])
    assert proof["blocked_hits"] == 0
    assert proof["eval_sources_checked_count"] >= 36

    # 1. Reserved R12 family leak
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

    # 2. tool_bench leak (ingested mechanically without printing any task content)
    import orrery.tool_bench as tb
    tb_first = tb.tasks()[0]
    leak_tb = {
        "id": "leak_tb",
        "prompt": tb_first.prompt,
        "before_files": dict(tb_first.sandbox_files),
    }
    assert decontaminator.check_workspace_item(leak_tb, strict_stems=True) is not None
    with pytest.raises(AssertionError):
        decontaminator.verify_zero_leakage([("intentional_leak", [leak_tb])])
