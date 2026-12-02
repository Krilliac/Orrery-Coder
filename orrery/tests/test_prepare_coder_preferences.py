"""Rollout evidence tests using explicit synthetic scoring fixtures only."""
import json
from pathlib import Path
import tempfile
import unittest

from orrery import coding_curriculum as curriculum
from orrery import prepare_coder_preferences as preferences


class RolloutTests(unittest.TestCase):
    def fixture(self, root, name, suite, attempt=None, status="passed", output="", references=False):
        directory = root / name
        directory.mkdir()
        (directory / "suite.json").write_bytes(suite.read_bytes())
        preferences.write_rows(directory / "results.jsonl", [{"id": "a", "status": status,
            "passed": status == "passed", "output": output}])
        preferences.dump(directory / "summary.json", {"judge": {"engine": "wasmtime"},
            "suite_sha256": preferences.sha(suite), "reference_self_check": references})
        if attempt:
            preferences.write_rows(directory / "attempts.jsonl", [attempt])
        binding = {"suite_sha256": preferences.sha(suite), "references": references,
            "results_sha256": preferences.sha(directory / "results.jsonl"),
            "summary_sha256": preferences.sha(directory / "summary.json"),
            "attempts_sha256": preferences.sha(directory / "attempts.jsonl") if attempt else None}
        preferences.dump(directory / "binding.json", binding)
        return directory

    def suite(self, root):
        path = root / "suite.json"
        preferences.dump(path, {"source": {"split": "train"}, "tasks": [{"id": "a", "prompt": "Return x.",
            "reference": "def solve(x):\n    return x\n", "source": "original/train/identity"}]})
        return path

    def test_prepare_is_family_balanced_and_keeps_frozen_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            frozen = root / "frozen"
            curriculum.build(frozen)
            before = {p.name: preferences.sha(p) for p in frozen.iterdir()}
            result = preferences.prepare(frozen, root / "rollouts", count=32)
            self.assertEqual(result["kinds"], {"function_implementation": 16, "bug_fix": 16})
            self.assertEqual(result["families"], 32)
            suite = json.loads((root / "rollouts" / "suite.json").read_text(encoding="utf-8"))
            train = {r["prompt"] for r in preferences.read_rows(frozen / "train.jsonl")}
            self.assertTrue(all(t["prompt"] in train and "/train/" in t["source"] for t in suite["tasks"]))
            self.assertEqual(before, {p.name: preferences.sha(p) for p in frozen.iterdir()})

    def test_join_prefers_generated_pass_and_records_real_revision(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            suite = self.suite(root)
            bad = {"id": "a", "completion": "def solve(x): return 0", "attempt_id": "bad"}
            messages = [{"role": "user", "content": "Return x."}, {"role": "assistant", "content": bad["completion"]},
                        {"role": "user", "content": "An execution assertion failed. Please correct your answer."}]
            good = {"id": "a", "completion": "def solve(x): return x", "attempt_id": "good",
                    "parent_attempt_id": "bad", "messages": messages, "feedback": messages[2]["content"]}
            fail_run = self.fixture(root, "fail", suite, bad, "failed", "Traceback: AssertionError")
            pass_run = self.fixture(root, "pass", suite, good)
            reference = self.fixture(root, "refs", suite, references=True)
            report = preferences.join(suite, [fail_run, pass_run], root / "joined", reference)
            self.assertEqual((report["pairs"], report["generated_chosen"], report["multiturn_examples"]), (1, 1, 1))
            pair = preferences.read_rows(root / "joined" / "preferences.jsonl")[0]
            self.assertEqual(pair["chosen"], good["completion"])

    def test_reference_fallback_requires_real_failure_and_excludes_resources(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            suite = self.suite(root)
            bad = {"id": "a", "completion": "incorrect"}
            reference = self.fixture(root, "refs", suite, references=True)
            for index, (status, output, expected) in enumerate([
                ("failed", "AssertionError", 1), ("resource_limit", "AssertionError", 0),
                ("failed", "ModuleNotFoundError: unavailable", 0), ("failed", "missing_completion_marker", 0)]):
                run = self.fixture(root, f"run{index}", suite, bad, status, output)
                report = preferences.join(suite, [run], root / f"join{index}", reference)
                self.assertEqual(report["reference_chosen"], expected)
                self.assertEqual(report["multiturn_examples"], 0)

    def test_changed_generation_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            suite = self.suite(root)
            run = self.fixture(root, "run", suite, {"id": "a", "completion": "original"})
            preferences.write_rows(run / "attempts.jsonl", [{"id": "a", "completion": "substituted"}])
            with self.assertRaisesRegex(ValueError, "changed"):
                preferences.join(suite, [run], root / "joined")

    def test_no_synthetic_multiturn_without_actual_delivered_history(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            suite = self.suite(root)
            fail = self.fixture(root, "fail", suite, {"id": "a", "completion": "wrong", "attempt_id": "bad"}, "failed", "AssertionError")
            passed = self.fixture(root, "pass", suite, {"id": "a", "completion": "right", "parent_attempt_id": "bad"})
            report = preferences.join(suite, [fail, passed], root / "joined")
            self.assertEqual(report["pairs"], 1)
            self.assertEqual(report["multiturn_examples"], 0)


if __name__ == "__main__":
    unittest.main()
