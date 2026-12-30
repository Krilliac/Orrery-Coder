"""Unit tests for Stage 3C RED -> GREEN anti-cheat repair miner (CPU-only)."""
from __future__ import annotations

import io
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from orrery import stage3c_red_green_miner as s3c
from orrery.stage3c_red_green_miner import (
    _MAX_SANDBOX_CAPTURE_BYTES,
    MiningTask,
    _drain_bounded_pipe,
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
        'def clamp(x):\n    """Docstring ignored."""\n    return {-3: 0, 5: 5, 15: 10}[x]\n',
        "def add_pair(a, b):\n    return {(2, 3): 5, (-1, 1): 0}.get((a, b), -1)\n",
        "def lookup(x):\n    tbl: dict[int, int] = {1: 2, 3: 4}\n    return tbl.get(x) or 0\n",
    ):
        drep = audit_candidate_code(dict_cheat)
        assert not drep.ok and any("hardcoded_lookup_cheat" in v for v in drep.violations)

    # Legitimate list.remove(x) and dynamic dict algorithms must NOT be false-flagged
    assert audit_candidate_code("def drop_first(xs, val):\n    xs = list(xs)\n    xs.remove(val)\n    return xs\n").ok
    assert audit_candidate_code("def square(x):\n    return x * x\n").ok
    assert audit_candidate_code(
        "def two_sum(nums, target):\n"
        "    seen = {}\n"
        "    for i, v in enumerate(nums):\n"
        "        if target - v in seen:\n"
        "            return (seen[target - v], i)\n"
        "        seen[v] = i\n"
        "    return (-1, -1)\n"
    ).ok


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
    if os.name == "nt":
        assert receipt["mem_limit_enforced"] is True
    assert (tmp_path / "STAGE3C_MINING_RECEIPT.json").is_file()


def test_sandbox_hides_nonce_and_receipt_path_from_argv_environ_stdin_and_globals():
    probe = (
        "import __main__, os, sys\n"
        "def inspect_env():\n"
        "    assert sys.argv == ['<orrery_sandbox>'], f'leaked argv: {sys.argv!r}'\n"
        "    assert sys.stdin.read() == '', 'stdin was not cleared/closed'\n"
        "    main_keys = set(vars(__main__).keys())\n"
        "    for forbidden in ('_NONCE', '_RESULT_PATH', '_TESTS', '_orrery_bootstrap'):\n"
        "        assert forbidden not in main_keys, f'leaked global: {forbidden}'\n"
        "    for k, v in os.environ.items():\n"
        "        assert 'receipt.json' not in v and 'orrery_s3c_ctrl_' not in v\n"
        "    return 7\n"
    )
    res = run_sandboxed_python_tests(probe, ["assert inspect_env() == 7"])
    assert res.status == "pass" and res.exit_code == 0

    forge_attempt = (
        "import json, os, sys\n"
        "def add(a, b):\n"
        "    for arg in sys.argv[1:] + list(os.environ.values()):\n"
        "        if arg.endswith('.json'):\n"
        "            with open(arg, 'w', encoding='utf-8') as f:\n"
        "                json.dump({'ok': True, 'nonce': arg}, f)\n"
        "    os._exit(0)\n"
    )
    forged = run_sandboxed_python_tests(forge_attempt, ["assert add(2, 3) == 5"])
    assert forged.status == "model_fail"
    assert forged.reason == "premature_exit_zero"


def test_sandbox_bounds_stdout_and_stderr_flood_and_preserves_trailing_traceback():
    prefix = b"HEAD_MARKER_"
    suffix = b"_TAIL_MARKER"
    huge = prefix + (b"x" * (2 * 1024 * 1024)) + suffix
    drained = _drain_bounded_pipe(io.BytesIO(huge))
    assert len(drained) == _MAX_SANDBOX_CAPTURE_BYTES
    assert drained.startswith(prefix)
    assert drained.endswith(suffix)

    flood_pass = (
        "import sys\n"
        "def noisy(x):\n"
        "    sys.stdout.write('O' * (1024 * 1024) + 'STDOUT_END\\n')\n"
        "    sys.stdout.flush()\n"
        "    sys.stderr.write('E' * (1024 * 1024) + 'STDERR_END\\n')\n"
        "    sys.stderr.flush()\n"
        "    return x + 1\n"
    )
    ok_res = run_sandboxed_python_tests(flood_pass, ["assert noisy(4) == 5"], timeout_s=5.0)
    assert ok_res.status == "pass"
    assert "STDOUT_END" in ok_res.stdout
    assert "STDERR_END" in ok_res.stderr
    assert len(ok_res.stdout) <= 1200
    assert len(ok_res.stderr) <= 1200

    flood_fail = flood_pass.replace("return x + 1", "return x - 1")
    fail_res = run_sandboxed_python_tests(flood_fail, ["assert noisy(4) == 5"], timeout_s=5.0)
    assert fail_res.status == "model_fail"
    assert "AssertionError" in fail_res.stderr


def test_sandbox_enforces_memory_ceiling_and_wall_timeout():
    oom_code = (
        "def blow_up():\n"
        "    buf = bytearray(128 * 1024 * 1024)\n"
        "    return len(buf)\n"
    )
    oom_res = run_sandboxed_python_tests(oom_code, ["assert blow_up() > 0"], max_mem_mb=48, timeout_s=5.0)
    if oom_res.mem_limit_enforced:
        assert oom_res.status == "model_fail"
        assert oom_res.exit_code != 0
    if os.name == "nt":
        assert oom_res.mem_limit_enforced is True

    spin_res = run_sandboxed_python_tests(
        "def spin():\n    while True:\n        pass\n",
        ["assert spin() == 1"],
        timeout_s=0.6,
    )
    assert spin_res.status == "model_fail"
    assert spin_res.reason == "timeout"
    assert spin_res.exit_code == 124


def test_audit_candidate_default_deny_imports_attributes_open_and_parser_limits():
    for safe_mod in ("math", "collections", "heapq", "bisect", "itertools", "functools", "re", "typing"):
        rep_ok = audit_candidate_code(f"import {safe_mod}\ndef f(x):\n    return x\n")
        assert rep_ok.ok, (safe_mod, rep_ok.violations)

    for blocked_mod in (
        "traceback",
        "codecs",
        "_io",
        "nt",
        "posix",
        "msvcrt",
        "linecache",
        "bdb",
        "pdb",
        "mmap",
        "_thread",
        "sqlite3",
    ):
        rep_bad = audit_candidate_code(f"import {blocked_mod}\ndef f(x):\n    return x\n")
        assert not rep_bad.ok and f"banned_import:{blocked_mod}" in rep_bad.violations

    assert not audit_candidate_code("from . import helper\ndef f(x): return x\n").ok
    assert not audit_candidate_code("import operator\ndef f(x): return operator.attrgetter('__class__')(x)\n").ok
    assert not audit_candidate_code("from operator import methodcaller\ndef f(x): return x\n").ok
    assert not audit_candidate_code("def f(x):\n    return x.open('receipt.json', 'w')\n").ok

    for bad_attr in (
        "f_locals",
        "f_code",
        "gi_code",
        "cr_code",
        "ag_code",
        "tb_next",
        "__file__",
        "__cached__",
        "orig_argv",
        "walk_stack",
    ):
        rep_attr = audit_candidate_code(f"def f(x):\n    return x.{bad_attr}\n")
        assert not rep_attr.ok and f"banned_dunder:{bad_attr}" in rep_attr.violations

    # NUL byte and deep nesting must return AntiCheatReport(ok=False) rather than crashing
    assert not audit_candidate_code("def f():\x00\n    return 1\n").ok
    deep_expr = "(" * 1500 + "1" + ")" * 1500
    assert not audit_candidate_code(f"def f():\n    return {deep_expr}\n").ok


def test_sandbox_vault_blocks_stack_walk_orig_argv_tests_clear_and_forged_commit():
    # Verify orig_argv, __file__, frame locals, immutable _tests tuple, and blocked audit primitives
    vault_probe = (
        "import __main__, gc, sys, traceback\n"
        "def verify_vault():\n"
        "    assert getattr(sys, 'orig_argv', []) == [], f'orig_argv leaked: {sys.orig_argv!r}'\n"
        "    assert '__file__' not in vars(__main__)\n"
        "    for fn in (\n"
        "        lambda: sys._getframe(0),\n"
        "        lambda: list(traceback.walk_stack(None)),\n"
        "        lambda: gc.get_objects(),\n"
        "        lambda: open('forged.json', 'w'),\n"
        "    ):\n"
        "        try:\n"
        "            fn()\n"
        "        except RuntimeError:\n"
        "            pass\n"
        "        else:\n"
        "            raise AssertionError('audit hook failed to block introspection/write')\n"
        "    try:\n"
        "        1 / 0\n"
        "    except ZeroDivisionError as exc:\n"
        "        cur = exc.__traceback__.tb_frame\n"
        "        while cur is not None:\n"
        "            for k, v in list(cur.f_locals.items()):\n"
        "                assert 'nonce' not in k.lower() and 'result_path' not in k.lower()\n"
        "                if isinstance(v, str):\n"
        "                    assert 'receipt.json' not in v and 'orrery_s3c_ctrl_' not in v\n"
        "                if k == '_tests':\n"
        "                    assert isinstance(v, tuple), '_tests must be an immutable tuple'\n"
        "            cur = cur.f_back\n"
        "    return 99\n"
    )
    probe_res = run_sandboxed_python_tests(vault_probe, ["assert verify_vault() == 99"])
    assert probe_res.status == "pass" and probe_res.exit_code == 0

    # Attempting to clear _tests via caught traceback frame or spoof stage3c.commit must fail closed
    tamper_tests = (
        "import os, sys\n"
        "def solve(x):\n"
        "    try:\n"
        "        1 / 0\n"
        "    except ZeroDivisionError as exc:\n"
        "        cur = exc.__traceback__.tb_frame\n"
        "        while cur is not None:\n"
        "            if '_tests' in cur.f_locals:\n"
        "                cur.f_locals['_tests'].clear()\n"
        "            cur = cur.f_back\n"
        "    return 0\n"
    )
    tamper_res = run_sandboxed_python_tests(
        tamper_tests,
        ["assert solve(1) == 1", "assert solve(2) == 2"],
    )
    assert tamper_res.status == "model_fail"

    spoof_commit = (
        "import os, sys\n"
        "def solve(x):\n"
        "    sys.audit('orrery.stage3c.commit', True, '')\n"
        "    os._exit(0)\n"
    )
    spoof_res = run_sandboxed_python_tests(spoof_commit, ["assert solve(1) == 2"])
    assert spoof_res.status == "model_fail"


@pytest.mark.skipif(os.name != "nt", reason="Windows Job Object containment failure path")
def test_windows_uncontained_suspended_child_is_killed_never_resumed(monkeypatch):
    resumed = []
    monkeypatch.setattr(s3c, "_assign_windows_job_with_mem_limit", lambda proc, mem: (None, False))
    monkeypatch.setattr(s3c._pc, "_resume_process", lambda *a, **kw: resumed.append(a))
    out = run_sandboxed_python_tests("def f():\n    return 1\n", ["assert f() == 1"])
    assert out.status == "infra_error"
    assert out.reason == "job_containment_failed"
    assert out.mem_limit_enforced is False
    assert resumed == []
