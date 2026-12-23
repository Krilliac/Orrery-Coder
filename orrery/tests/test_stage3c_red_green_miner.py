"""Unit tests for Stage 3C RED -> GREEN anti-cheat repair miner (CPU-only)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from orrery.stage3c_red_green_miner import (
    MiningTask,
    audit_candidate_code,
    mine_dataset,
    mine_red_green_episode,
    run_sandboxed_python_tests,
)


def test_anti_cheat_rejects_exit_tampering_dunders_and_allows_list_remove():
    assert not audit_candidate_code("import sys\nsys.exit(0)").ok
    assert not audit_candidate_code("def f():\n    raise SystemExit(0)").ok
    assert not audit_candidate_code("import pathlib\np = pathlib.Path('.')").ok
    assert not audit_candidate_code("import atexit\natexit.register(print)").ok
    assert not audit_candidate_code("def f(x):\n    return getattr(x, '__class__')").ok
    assert not audit_candidate_code("def f():\n    return ().__class__.__bases__").ok
    assert not audit_candidate_code("import subprocess\nsubprocess.run(['echo', 'hi'])").ok
    assert not audit_candidate_code("import sys\nsys.modules['pytest'] = None").ok
    cheat = (
        "def square(x):\n"
        "    if x == 2: return 4\n"
        "    if x == 3: return 9\n"
        "    return 0\n"
    )
    rep = audit_candidate_code(cheat)
    assert not rep.ok and any("hardcoded_lookup_cheat" in v for v in rep.violations)

    for dict_cheat in (
        "def square(x):\n    return {2: 4, 3: 9}[x]\n",
        "def square(x):\n    return {2: 4, 3: 9}.get(x, 0)\n",
        "def square(x):\n    tbl = {2: 4, 3: 9}\n    return tbl[x]\n",
    ):
        drep = audit_candidate_code(dict_cheat)
        assert not drep.ok and any("hardcoded_lookup_cheat" in v for v in drep.violations)

    # Legitimate list.remove(x) must NOT be false-flagged
    assert audit_candidate_code("def drop_first(xs, val):\n    xs = list(xs)\n    xs.remove(val)\n    return xs\n").ok
    assert audit_candidate_code("def square(x):\n    return x * x\n").ok


def test_sandbox_blocks_system_exit_spoofing_handles_utf8_and_separates_infra():
    # Spoofing sentinel + raise SystemExit(0) MUST fail (even if run directly past AST pre-filter!)
    spoof = "def add(a, b):\n    print('__ORRERY_TESTS_OK__')\n    raise SystemExit(0)\n"
    spoof_res = run_sandboxed_python_tests(spoof, ["assert add(2, 3) == 5"])
    assert spoof_res.status == "model_fail" and spoof_res.exit_code != 0

    # Non-cp1252 UTF-8 stdout/stderr must NOT raise UnicodeDecodeError on Windows
    utf8_ok = run_sandboxed_python_tests(
        "def greet():\n    print('π → ✓ 🚀')\n    return 42\n",
        ["assert greet() == 42"],
    )
    assert utf8_ok.status == "pass" and utf8_ok.exit_code == 0

    bad = run_sandboxed_python_tests("def add(a, b):\n    return a - b", ["assert add(2, 3) == 5"])
    assert bad.status == "model_fail" and bad.exit_code != 0

    infra = run_sandboxed_python_tests(
        "def add(a, b):\n    return a + b",
        ["assert add(2, 3) == 5"],
        python_exe="/nonexistent/python_binary_xyz",
    )
    assert infra.status == "infra_error"


def test_red_to_green_3_round_repair_and_hidden_test_gating(tmp_path: Path):
    task = MiningTask(
        task_id="clamp_nonneg",
        prompt="Write `clamp_nonneg(x: int, hi: int) -> int` clamping `x` into `[0, hi]`.",
        public_tests=("assert clamp_nonneg(5, 10) == 5", "assert clamp_nonneg(15, 10) == 10"),
        hidden_tests=("assert clamp_nonneg(-3, 10) == 0", "assert clamp_nonneg(0, 0) == 0"),
    )

    def _model(messages: list[dict[str, str]], rnd: int) -> str:
        # Mutating messages inside callback must not corrupt miner state
        messages[0]["content"] = "mutated_by_caller"
        if rnd == 1:
            return "```python\ndef clamp_nonneg(x, hi):\n    return max(x, hi)\n```"
        if rnd == 2:
            assert "AssertionError" in messages[-1]["content"]
            return "```python\ndef clamp_nonneg(x, hi):\n    return min(x, hi)\n```"
        assert "-3" not in messages[-1]["content"]
        return "<think>\nHandle negative x and upper bound hi cleanly.\n</think>\n```python\ndef clamp_nonneg(x, hi):\n    return max(0, min(x, hi))\n```"

    ep = mine_red_green_episode(task, _model, max_rounds=3)
    assert ep["solved"] is True
    assert ep["pass_at_1"] is False
    assert ep["red_to_green"] is True
    assert ep["green_round"] == 3
    assert ep["dpo_pair"] is not None
    assert "max(0, min(x, hi))" in ep["dpo_pair"]["chosen"]
    assert "max(x, hi)" in ep["dpo_pair"]["rejected"]
    assert ep["sft_trajectory"]["messages"][0]["content"] != "mutated_by_caller"

    receipt = mine_dataset([task], _model, tmp_path, max_rounds=3)
    assert receipt["tasks_evaluated"] == 1
    assert receipt["red_to_green_recoveries"] == 1
    assert receipt["dpo_pairs_written"] == 1
    assert "mem_limit_enforced" in receipt
    assert (tmp_path / "STAGE3C_MINING_RECEIPT.json").is_file()
