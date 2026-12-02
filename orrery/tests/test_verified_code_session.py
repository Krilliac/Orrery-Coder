"""Dependency-injected CPU contracts; fake judge receipts are not WASI results."""
from copy import deepcopy
import unittest

from orrery.verified_code_session import solve


BAD = "def total(a, b):\n    return a - b"
GOOD = "def total(a, b):\n    return a + b"
TESTS = ["assert total(3, 2) == 5", "assert total(-1, 1) == 0"]


class FakeJudge:
    """Return explicit fixture receipts without executing any source."""
    def __init__(self):
        self.calls = []

    def check(self, source, tests, imports=()):
        self.calls.append((source, deepcopy(tests), deepcopy(imports)))
        passed = source == GOOD
        return {"status": "passed" if passed else "failed", "passed": passed,
                "output": "fake receipt: all visible tests passed" if passed else "fake receipt: AssertionError: total(3, 2) returned 1, expected 5",
                "seconds": 0.0}

    def provenance(self):
        return {"kind": "injected-fake-judge-for-CPU-unit-tests; candidate code never executed"}


class ScriptedActor:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    def __call__(self, messages, *, temperature=0.0, seed=None):
        self.calls.append({"messages": deepcopy(messages), "temperature": temperature, "seed": seed})
        value = next(self.responses)
        if isinstance(value, Exception):
            raise value
        return value


class VerifiedSessionTests(unittest.TestCase):
    def test_retry_is_grounded_in_actual_receipt_and_prior_normalized_source(self):
        actor = ScriptedActor(["```python\n" + BAD + "\n```", GOOD])
        judge = FakeJudge()
        result = solve(actor, judge, "Implement total(a, b).", TESTS, imports=["import math"])
        self.assertTrue(result["verified"])
        self.assertEqual(result["status"], "verified")
        self.assertEqual(result["selected_source"], GOOD)
        self.assertEqual(result["judge_calls"], 2)
        self.assertEqual(judge.calls[0], (BAD, TESTS, ["import math"]))
        retry = actor.calls[1]["messages"]
        self.assertEqual(retry[-2], {"role": "assistant", "content": BAD})
        self.assertIn(judge.calls[0][1][0], retry[1]["content"])
        self.assertIn("AssertionError: total(3, 2) returned 1, expected 5", retry[-1]["content"])
        self.assertTrue(all(call["temperature"] == 0 and call["seed"] is None for call in actor.calls))
        self.assertEqual(result["verification_scope"], "explicit visible tests only")
        self.assertFalse(result["training_exports"])

    def test_duplicate_sources_are_not_executed_again(self):
        actor, judge = ScriptedActor([BAD, "```py\n" + BAD + "\n```", GOOD]), FakeJudge()
        result = solve(actor, judge, "Implement total(a, b).", TESTS)
        self.assertEqual(result["generation_calls"], 3)
        self.assertEqual(result["distinct_candidates"], 2)
        self.assertEqual(result["judge_calls"], 2)
        self.assertFalse(result["attempts"][1]["judged"])
        self.assertEqual(result["attempts"][1]["duplicate_of"], 1)
        self.assertIn("no new test execution", actor.calls[2]["messages"][-1]["content"])

    def test_failed_attempts_are_preserved_without_a_verified_selection(self):
        actor = ScriptedActor([BAD, "def total(a, b):\n    return a * b", "def total(a, b):\n    return 0"])
        result = solve(actor, FakeJudge(), "Implement total(a, b).", TESTS)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["stop_reason"], "attempt_budget")
        self.assertIsNone(result["selected_source"])
        self.assertEqual(result["judge_calls"], 3)
        self.assertEqual(len(result["attempts"]), 3)
        self.assertTrue(all(attempt["judge_result"]["passed"] is False for attempt in result["attempts"]))

    def test_sample_retries_forward_reproducible_controls_and_initial_is_greedy(self):
        controls = []
        for _ in range(2):
            actor = ScriptedActor([BAD, GOOD])
            result = solve(actor, FakeJudge(), "Implement total(a, b).", TESTS,
                           sample_retries=True, retry_seed=77, retry_temperature=.4)
            controls.append([(call["temperature"], call["seed"]) for call in actor.calls])
            self.assertEqual(result["attempts"][0]["generation"], {"temperature": 0.0, "seed": None})
        self.assertEqual(controls, [[(0.0, None), (.4, 78)], [(0.0, None), (.4, 78)]])

    def test_generation_timeout_preserves_earlier_diagnostics_and_stops(self):
        actor = ScriptedActor([BAD, TimeoutError("injected parent deadline")])
        judge = FakeJudge()
        result = solve(actor, judge, "Implement total(a, b).", TESTS)
        self.assertEqual(result["status"], "infrastructure_error")
        self.assertEqual(result["stop_reason"], "generation_error")
        self.assertEqual(result["judge_calls"], 1)
        self.assertEqual(result["generation_calls"], 2)
        self.assertIn("AssertionError", result["attempts"][0]["judge_result"]["output"])
        self.assertIn("TimeoutError", result["attempts"][1]["detail"])
        self.assertIsNone(result["selected_source"])

    def test_abstention_is_honest_and_does_not_run_tests(self):
        judge = FakeJudge()
        result = solve(ScriptedActor(["ABSTAIN: Please specify the rounding rule."]), judge,
                       "Implement total(a, b).", TESTS)
        self.assertEqual(result["status"], "abstained")
        self.assertFalse(result["verified"])
        self.assertEqual(result["judge_calls"], 0)
        self.assertFalse(judge.calls)

    def test_invalid_requests_do_not_call_actor_or_judge(self):
        actor, judge = ScriptedActor([]), FakeJudge()
        for options in ({"visible_tests": []}, {"visible_tests": TESTS, "max_attempts": 4},
                        {"visible_tests": TESTS, "retry_temperature": float("nan")}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                solve(actor, judge, "Implement total(a, b).", **options)
        self.assertFalse(actor.calls)
        self.assertFalse(judge.calls)

    def test_contradictory_judge_receipt_is_not_accepted(self):
        class ContradictoryJudge(FakeJudge):
            def check(self, source, tests, imports=()):
                return {"passed": True, "status": "failed", "output": "injected contradictory receipt"}
        result = solve(ScriptedActor([GOOD]), ContradictoryJudge(), "Implement total(a, b).", TESTS)
        self.assertEqual(result["status"], "infrastructure_error")
        self.assertFalse(result["verified"])
        self.assertEqual(result["stop_reason"], "judge_error")


if __name__ == "__main__":
    unittest.main()
