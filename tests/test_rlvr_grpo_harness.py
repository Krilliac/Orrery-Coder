"""CPU-only acceptance tests for Orrery's RLVR / GRPO verifiable reward harness."""

from __future__ import annotations

import io
import logging
import math
import os
import sys
import tempfile
import time
from fractions import Fraction
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.rsi import rlvr_grpo_harness as h


def completion(answer: str) -> str:
    return f"<think>Work through the task.</think>{answer}"


def test_format_extracts_only_final_answer():
    result = h.verify_format(" \n<think>Compute the result.</think> 42 \n")
    assert result.valid
    assert result.answer == "42"
    assert result.score == 1.0
    assert result.length_penalty == 0.0
    assert not result.repeated


@pytest.mark.parametrize(
    "text",
    [
        "",
        "42",
        "prefix<think>x</think>42",
        "<think>x</think>",
        "<think></think>42",
        "<think> </think>42",
        "<think>x42",
        "</think><think>x42",
        "<THINK>x</THINK>42",
        "<think>x<think>y</think></think>42",
        "<think>x</think><think>y</think>42",
        "<think>x</think>42</think>",
    ],
)
def test_format_rejects_malformed_envelopes(text):
    result = h.verify_format(text)
    assert not result.valid
    assert result.answer == ""
    assert result.score == 0.0


def test_format_length_penalty_is_bounded_and_counts_whole_completion():
    text = completion("42")
    assert h.verify_format(text, max_chars=len(text)).length_penalty == 0
    result = h.verify_format(text, max_chars=len(text) - 1)
    assert 0 < result.length_penalty <= 1
    assert 0 <= result.score < 1


@pytest.mark.parametrize(
    "text",
    [
        "<think>" + "red blue green black " * 20 + "</think>42",
        completion("red blue green black " * 20),
    ],
)
def test_repetition_guard_covers_reasoning_and_final_answer(text):
    result = h.verify_format(text)
    assert result.repeated
    assert result.score == 0.0


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("2/4", "1/2"),
        (Fraction(2, 3), "4/6"),
        (42, "42"),
        (0.125, "1/8"),
        ("0.3333333333", "1/3"),
        (r"\boxed{\frac{2}{4}}", "1/2"),
        (r"\boxed{-\frac{3}{2}}", "-1.5"),
        ("(x+1)^2", "x^2+2x+1"),
        ("2x+2", "2*(x+1)"),
        ("(x+x)/2", "x"),
        ("x*y+y*x", "2*x*y"),
    ],
)
def test_math_accepts_exact_arithmetic_symbolic_equivalence_and_boxed_answers(answer, expected):
    assert h.verify_math(answer, expected)


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("2/3", "1/2"),
        ("x+1", "x+2"),
        ("x^2", "x"),
        ("1/0", "0"),
        ("", "0"),
        ("NaN", "0"),
        (float("inf"), "0"),
        ("1", float("nan")),
        ("sin(x)", "x"),
        ("1;2", "2"),
        ("333333333/1000000000", "1/3"),
        (r"\boxed{1}\boxed{2}", "2"),
        (r"\boxed{1", "1"),
    ],
)
def test_math_rejects_wrong_or_unsupported_answers(answer, expected):
    assert not h.verify_math(answer, expected)


def test_math_float_tolerance_is_configurable():
    assert h.verify_math("1.00001", "1.0", abs_tol=0.001, rel_tol=0)
    assert not h.verify_math("1.00001", "1.0", abs_tol=0, rel_tol=0)
    with pytest.raises(ValueError):
        h.verify_math("1", "1", abs_tol=-1)
    with pytest.raises(ValueError):
        h.verify_math("1", "1", rel_tol=-1)


@pytest.mark.parametrize(
    ("source", "tests"),
    [
        ("def add(a, b):\n    return a + b", "assert add(1, 2) == 3\nassert add(-1, 1) == 0"),
        (
            "def total(n):\n    s = 0\n    for i in range(n):\n        s = s + i\n    return s",
            "assert total(5) == 10",
        ),
        ("def absolute(n):\n    if n < 0:\n        return -n\n    return n", "assert absolute(-2) == 2"),
    ],
)
def test_code_unit_tests_pass_via_isolated_worker(source, tests):
    result = h.code_reward(source, tests)
    assert result.status == "pass"
    assert result.exit_code == 0
    assert result.reward == 1.0
    if os.name == "nt":
        assert result.mem_limit_enforced is True


def test_code_assertion_failure_has_zero_reward_and_nonzero_exit():
    result = h.code_reward("def add(a, b):\n    return a - b", "assert add(1, 2) == 3")
    assert result.status == "fail"
    assert result.exit_code != 0
    assert result.reward == 0.0


@pytest.mark.parametrize(
    ("source", "tests"),
    [
        ("import math\ndef identity(x):\n    return x", "assert identity(1) == 1"),
        ("def broken(:\n    return 1", "assert broken() == 1"),
        ("def identity(x):\n    return x", ""),
        ("def identity(x):\n    return x", "x = identity(1)"),
    ],
)
def test_code_invalid_or_unsupported_input_cannot_earn_reward(source, tests):
    result = h.code_reward(source, tests)
    assert result.status != "pass"
    assert result.reward == 0.0
    assert result.exit_code != 0


def test_code_nontermination_obeys_wall_clock_timeout():
    result = h.code_reward("def spin():\n    while True:\n        pass", "assert spin() == 1", timeout_s=0.3)
    assert result.status == "timeout"
    assert result.exit_code is None
    assert result.reward == 0.0


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf")])
def test_code_timeout_must_be_positive_and_finite(timeout):
    with pytest.raises(ValueError):
        h.code_reward("def identity(x):\n    return x", "assert identity(1) == 1", timeout_s=timeout)


def test_grpo_uses_population_standard_deviation():
    result = h.grpo_advantages([0.0, 1.0, 2.0])
    assert result.mean_reward == pytest.approx(1.0)
    assert result.std_reward == pytest.approx(math.sqrt(2 / 3))
    assert result.advantages == pytest.approx((-math.sqrt(1.5), 0, math.sqrt(1.5)))
    assert not result.zero_variance
    assert result.mean_kl is None
    assert result.kl_penalty is None


@pytest.mark.parametrize("rewards", [[1], [0, 0], [2, 2, 2]])
def test_grpo_zero_variance_guard(rewards):
    result = h.grpo_advantages(rewards)
    assert result.zero_variance
    assert result.advantages == (0.0,) * len(rewards)
    assert result.std_reward == 0.0


def test_grpo_logs_kl_without_modifying_relative_advantages(caplog):
    with caplog.at_level(logging.INFO):
        result = h.grpo_advantages([0, 1], logprobs=[[-2, -2], [-1]], ref_logprobs=[[-1, -1], [-1]], beta=0.1)
    expected_kl = (math.expm1(1) - 1) / 2
    assert result.mean_kl == pytest.approx(expected_kl)
    assert result.kl_penalty == pytest.approx(0.1 * expected_kl)
    assert result.advantages == pytest.approx(h.grpo_advantages([0, 1]).advantages)
    assert "kl" in caplog.text.lower()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"rewards": []},
        {"rewards": [float("nan")]},
        {"rewards": [float("inf")]},
        {"rewards": [0, 1], "logprobs": [[-1], [-1]]},
        {"rewards": [0, 1], "logprobs": [[-1]], "ref_logprobs": [[-1]]},
        {"rewards": [0], "logprobs": [[]], "ref_logprobs": [[]]},
        {"rewards": [0], "logprobs": [[-1]], "ref_logprobs": [[-1, -2]]},
        {"rewards": [0], "logprobs": [[float("nan")]], "ref_logprobs": [[-1]]},
        {"rewards": [0], "logprobs": [[1]], "ref_logprobs": [[-1]]},
    ],
)
def test_grpo_invalid_data_raises(kwargs):
    with pytest.raises(ValueError):
        h.grpo_advantages(**kwargs)


@pytest.mark.parametrize("model", ["Orrery-MoE-8x1B", "Orrery-MoE-16x1B"])
def test_math_group_integration_and_curriculum(model):
    result = h.score_group(h.MathTask("1/2"), [completion("2/4"), completion("2/3"), "1/2"], model=model)
    assert result.scores[0].reward > 0
    assert result.scores[1].reward == result.scores[2].reward == 0
    assert len(result.grpo.advantages) == 3
    later = h.score_group(h.MathTask("1/2"), [completion("1/2")], model=model, step=1000)
    assert result.stage.name != later.stage.name
    assert result.stage.group_size > 0


def test_code_group_extracts_fenced_final_source():
    good = completion("```python\ndef add(a, b):\n    return a + b\n```")
    bad = completion("```python\ndef add(a, b):\n    return a - b\n```")
    result = h.score_group(h.CodeTask("assert add(1, 2) == 3"), [good, bad])
    assert result.scores[0].reward > 0
    assert result.scores[1].reward == 0


@pytest.mark.parametrize("kwargs", [{"model": "unknown"}, {"step": -1}])
def test_curriculum_rejects_invalid_selection(kwargs):
    with pytest.raises(ValueError):
        h.score_group(h.MathTask("1"), [completion("1")], **kwargs)


def test_orrery_chat_stop_and_answer_only_shaping(caplog):
    text = "<think>" + "noisy thought " * 100 + "</think> 42<|im_end|>"
    assert h.verify_format(text).repeated
    assert not h.verify_format(text + "extra").valid
    with caplog.at_level(logging.INFO):
        plain = h.score_group(h.MathTask(42), [text])
        shaped = h.score_group(h.MathTask(42), [text], include_reasoning=True)
    assert plain.scores[0].reward == 1
    assert shaped.scores[0].status == "repeated"
    assert shaped.scores[0].reward == 0
    assert "noisy thought" not in caplog.text + repr(plain) + repr(shaped)


@pytest.mark.parametrize(
    "answer",
    [
        "Final answer: 0.5",
        r"The answer is \boxed{\frac{1}{2}}.",
        r"$\boxed{\frac{\sqrt{4}}{4}}$",
        "2^(-1)",
        "5e-1",
    ],
)
def test_math_answer_wrappers_and_exact_forms(answer):
    assert h.verify_math(answer, "1/2")


@pytest.mark.parametrize("answer", ["1e", "1e+", "1e99999", "0**0", "x^1000000", "1/0", "x/x", "2 0"])
def test_invalid_math_does_not_match_itself(answer):
    assert not h.verify_math(answer, answer)


def test_symbolic_coefficients_remain_exact_even_with_tolerance():
    assert not h.verify_math("1.00000001*x", "x", abs_tol=1)
    assert h.verify_math("1000.5", "1000", abs_tol=0, rel_tol=0.001)
    assert not h.verify_math("9007199254740993", "9007199254740992")
    with pytest.raises(ValueError):
        h.score_group(h.MathTask("1/0"), [completion("42")])


@pytest.mark.parametrize(("operation", "expected"), [("+= [2]", "[1, 2]"), ("*= 2", "[1, 1]")])
def test_code_list_aliases_follow_python(operation, expected):
    source = f"def alias():\n    a = [1]\n    b = a\n    a {operation}\n    return b"
    assert h.code_reward(source, f"assert alias() == {expected}").reward == 1


def test_code_checks_all_assertions_and_rejects_vacuous_suites():
    source = "def f(x):\n    return x[::-1]"
    assert h.code_reward(source, "assert f('ab') == 'ba'\nassert f('cd') == 'cd'").status == "fail"
    assert h.code_reward(source, "assert True").status == "invalid_tests"
    with pytest.raises(ValueError):
        h.score_group(h.CodeTask("assert True"), [completion(source)])


def test_code_worker_isolated_and_scratch_reclaimed(monkeypatch):
    popen = h.subprocess.Popen
    dirs = []
    module_dir = Path(h.__file__).resolve().parent
    temp_root = Path(tempfile.gettempdir()).resolve()

    def observe(args, **kwargs):
        assert args[:4] == [sys.executable, "-I", "-S", "-B"]
        assert not kwargs.get("shell")
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "-1"
        assert kwargs["env"]["PYTHONDONTWRITEBYTECODE"] == "1"
        assert kwargs["env"]["ORRERY_DISABLE_MMAP"] == "1"
        assert set(kwargs["env"]) <= {
            "CUDA_VISIBLE_DEVICES",
            "HIP_VISIBLE_DEVICES",
            "PYTHONDONTWRITEBYTECODE",
            "ORRERY_DISABLE_MMAP",
            "TEMP",
            "TMP",
            "TMPDIR",
            "SystemRoot",
            "WINDIR",
        }
        directory = Path(kwargs["cwd"]).resolve()
        assert directory.is_dir()
        assert directory.parent == temp_root
        assert directory.parent != module_dir
        dirs.append(directory)
        return popen(args, **kwargs)

    monkeypatch.setenv("RLVR_TEST_VAR", "parent")
    monkeypatch.setattr(h.subprocess, "Popen", observe)
    assert h.code_reward("def f():\n    return 1", "assert f()").reward == 1
    start = time.monotonic()
    assert h.code_reward("def f():\n    while True: pass", "assert f()", timeout_s=0.25).status == "timeout"
    assert time.monotonic() - start < 3
    assert len(set(dirs)) == 2 and all(not path.exists() for path in dirs)
    assert not list(module_dir.glob(".rlvr-*"))
    assert not list(module_dir.glob("orrery_rlvr_*"))
    assert os.environ["RLVR_TEST_VAR"] == "parent"


def test_grpo_preserves_variance_under_large_translation():
    result = h.grpo_advantages([1e16, 1e16 + 2])
    assert result.std_reward == 1.0
    shifted = h.grpo_advantages([1e16, 1e16 + 2, 1e16 + 8])
    assert shifted.advantages == pytest.approx(h.grpo_advantages([0, 2, 8]).advantages)
    opposite = h.grpo_advantages([-1e308, 1e308])
    assert opposite.advantages == (-1, 1)
    assert opposite.std_reward == 1e308


def test_grpo_near_constant_group_with_kl():
    stats = h.grpo_advantages([1, 1 + 1e-10], logprobs=[[-1], [-2]], ref_logprobs=[[-1], [-1]])
    assert stats.zero_variance and stats.advantages == (0, 0)
    assert stats.kl_by_completion == pytest.approx((0, math.expm1(1) - 1))
    assert stats.kl_penalty > 0


def test_curriculum_boundary_changes_actual_budgets():
    small, large = "Orrery-MoE-8x1B", "Orrery-MoE-16x1B"
    early, late = h.curriculum_stage(small, 999), h.curriculum_stage(small, 1000)
    assert early.group_size > h.curriculum_stage(large, 999).group_size
    assert early.max_chars < late.max_chars and early.timeout_s < late.timeout_s
    text = "<think>" + " ".join(map(str, range(700))) + "</think>42"
    task = h.MathTask("42")
    assert 0 < h.score_group(task, [text], step=999, include_reasoning=True).scores[0].reward < 1
    assert h.score_group(task, [text], step=1000, include_reasoning=True).scores[0].reward == 1


@pytest.mark.parametrize(
    "escape_source",
    [
        "def f(x):\n    return eval('x')",
        "def f(x):\n    return exec('x = 1')",
        "def f(x):\n    return __import__('os')",
        "def f(x):\n    return x.__class__",
        "def f(x):\n    xs = [1]\n    xs.append(x)\n    return xs",
        "def f(x):\n    return open('a.txt')",
    ],
)
def test_reward_isolation_boundary_rejects_python_escape_primitives(escape_source):
    assert h.ISOLATION_BOUNDARY == "restricted_ast_subprocess_job"
    res = h.code_reward(escape_source, "assert f(1) == 1")
    assert res.status == "rejected"
    assert res.reward == 0.0


def test_worker_memory_validation_and_bounded_pipe_drain():
    drained = h._drain_pipe_bounded(io.BytesIO(b"Z" * (512 * 1024)))
    assert len(drained) == h._MAX_WORKER_CAPTURE_BYTES

    for bad_mb in (0, 16, 8192, True, "256"):
        with pytest.raises(ValueError, match="max_memory_mb"):
            h.code_reward("def f():\n    return 1", "assert f() == 1", max_memory_mb=bad_mb)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="max_memory_mb"):
            h.score_group(h.CodeTask("assert f() == 1", max_memory_mb=bad_mb), [completion("def f():\n    return 1")])  # type: ignore[arg-type]

    ok = h.code_reward("def f(x):\n    return x + 1", "assert f(2) == 3", max_memory_mb=64)
    assert ok.status == "pass" and ok.reward == 1.0
    if os.name == "nt":
        assert ok.mem_limit_enforced is True


@pytest.mark.parametrize(
    "forged_stdout",
    [
        "",
        '{"ok": true, "nonce": "00000000000000000000000000000000"}\n',
        '{"ok": false}\n',
    ],
)
def test_code_reward_rejects_exit_zero_without_authenticated_nonce_receipt(monkeypatch, forged_stdout):
    real_popen = h.subprocess.Popen

    def fake_zero_worker(args, **kwargs):
        # Replace worker invocation with an isolated exit-0 child emitting unauthenticated stdout
        spoof_args = [
            sys.executable,
            "-I",
            "-S",
            "-B",
            "-c",
            f"import sys; sys.stdout.write({forged_stdout!r}); sys.stdout.flush(); raise SystemExit(0)",
        ]
        return real_popen(spoof_args, **kwargs)

    monkeypatch.setattr(h.subprocess, "Popen", fake_zero_worker)
    res = h.code_reward("def f(x):\n    return x + 1", "assert f(2) == 3")
    assert res.status == "worker_error"
    assert res.exit_code == 0
    assert res.reward == 0.0
    with pytest.raises(RuntimeError, match="exited unexpectedly"):
        h.score_group(h.CodeTask("assert f(2) == 3"), [completion("def f(x):\n    return x + 1")])


@pytest.mark.skipif(os.name != "nt", reason="Windows Job Object containment failure path")
def test_windows_rlvr_uncontained_child_is_killed_without_resume(monkeypatch):
    resumed = []
    monkeypatch.setattr(h, "_assign_windows_worker_job", lambda child, mem: (None, False))
    monkeypatch.setattr(h, "_resume_windows_child", lambda *a, **kw: resumed.append(a))
    res = h.code_reward("def f():\n    return 1", "assert f() == 1")
    assert res.status == "worker_error"
    assert res.reward == 0.0
    assert res.mem_limit_enforced is False
    assert resumed == []
