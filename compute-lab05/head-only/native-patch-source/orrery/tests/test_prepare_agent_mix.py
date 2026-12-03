"""CPU-only admission tests using simulated JSON records, never real model scores."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from orrery.prepare_agent_mix import item, verified_practice
from orrery.tool_learning import ORIGIN
from orrery.tool_protocol import TOOL_SYSTEM, wire


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class PracticeFixture:
    """Simulated admission envelope; its claims are not model-performance proof."""
    def __init__(self, root, correction=False):
        self.root = root
        self.path = root / "positive.jsonl"
        self.scenario = "stock-1000"
        self.identity = {"model_id": "unit-test-simulated-local-model-not-real-results", "kind": "local-model"}
        self.run = {"origin": ORIGIN, "split": "train", "eligible_for_training": True,
                    "actor_kind": "local-model", "model_identity": self.identity,
                    "limits": {"episodes": 1}, "tasks": [{"scenario": self.scenario, "family": "stock"}]}
        self.outcome = {"origin": ORIGIN, "split": "train", "eligible_for_training": True,
                        "actor_kind": "local-model", "model_identity": self.identity,
                        "scenario": self.scenario, "family": "stock", "grade": {"passed": not correction}}
        kind = "independently-replayed-reference-correction" if correction else "successful-student-train-trajectory"
        source = {"kind": kind, "scenario": self.scenario, "family": "stock", "split": "train",
                  "eligible_for_training": True, "actor_kind": "trusted-reference" if correction else "local-model"}
        if correction:
            self.outcome["reference_correction"] = {"independent_behavior": {"returncode": 0}, "student_success": False}
            source["failed_student_model_identity"] = self.identity
        else:
            source["model_identity"] = self.identity
        self.row = {"messages": [{"role": "system", "content": TOOL_SYSTEM},
                                  {"role": "user", "content": "Simulated training-only admission fixture."}],
                    "response": wire({"tool": "read", "args": {"path": "src/stock.py"}}), "source": source}

    def save(self):
        write_json(self.root / "run.json", self.run)
        name = self.scenario + ".json"
        write_json(self.root / name, self.outcome)
        self.row["source"]["outcome_sha256"] = sha(self.root / name)
        self.path.write_text(json.dumps(self.row, ensure_ascii=False) + "\n", encoding="utf-8")
        summary = {"model_identity": self.identity, "stopped_for_infrastructure": False,
                   "graded_episodes": 1, "run_sha256": sha(self.root / "run.json"),
                   "positive_sha256": sha(self.path), "outcome_sha256": {name: sha(self.root / name)}}
        write_json(self.root / "summary.json", summary)
        return self.path


class AgentMixTests(unittest.TestCase):
    def test_verified_edit_does_not_verify_a_student_description(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = PracticeFixture(Path(temp))
            fixture.row["response"] = wire({"tool": "final", "args": {
                "answer": "I completed an unrelated task.", "confidence": "high"}})
            self.assertEqual(verified_practice(fixture.save()), [])

    def test_complete_history_removes_only_the_supervised_final_answer(self):
        read = wire({"tool": "read", "args": {"path": "src/project.py"}})
        answer = wire({"tool": "tests", "args": {}})
        prefix = [{"role": "system", "content": TOOL_SYSTEM}, {"role": "user", "content": "Repair the widget."},
                  {"role": "assistant", "content": read},
                  {"role": "tool", "content": '{"tool":"read","ok":true,"stdout":"actual receipt fixture"}'}]
        row = {"messages": prefix + [{"role": "assistant", "content": answer}], "response": answer,
               "source": {"kind": "simulated-test"}}
        original = deepcopy(row)
        mixed = item(row, "tool")
        self.assertEqual(mixed["messages"], prefix)
        self.assertEqual(mixed["response"], answer)
        self.assertEqual(mixed["target_format"], "tool")
        self.assertEqual(row, original)

    def test_decision_history_is_preserved_and_conflicting_complete_answer_rejected(self):
        history = [{"role": "user", "content": "Explain this receipt."}, {"role": "tool", "content": "Actual fixture receipt."}]
        self.assertEqual(item({"messages": history, "response": "answer"}, "chat")["messages"], history)
        with self.assertRaises(ValueError):
            item({"messages": history + [{"role": "assistant", "content": "different"}], "response": "answer"}, "chat")

    def test_valid_local_student_and_independent_correction_are_accepted(self):
        for correction in (False, True):
            with self.subTest(correction=correction), tempfile.TemporaryDirectory() as temp:
                fixture = PracticeFixture(Path(temp), correction)
                admitted = verified_practice(fixture.save())
                self.assertEqual(len(admitted), 1)
                self.assertEqual(admitted[0]["source"]["kind"], fixture.row["source"]["kind"])

    def test_injected_and_holdout_run_envelopes_are_rejected(self):
        for update in ({"actor_kind": "injected-test"}, {"eligible_for_training": False},
                       {"split": "development_only"}, {"split": "evaluation_only"}):
            with self.subTest(update=update), tempfile.TemporaryDirectory() as temp:
                fixture = PracticeFixture(Path(temp))
                fixture.run.update(update)
                with self.assertRaises(ValueError):
                    verified_practice(fixture.save())

    def test_injected_and_holdout_rows_are_rejected(self):
        for update in ({"actor_kind": "injected-test"}, {"eligible_for_training": False}, {"split": "evaluation_only"}):
            with self.subTest(update=update), tempfile.TemporaryDirectory() as temp:
                fixture = PracticeFixture(Path(temp))
                fixture.row["source"].update(update)
                with self.assertRaises(ValueError):
                    verified_practice(fixture.save())

    def test_corrupted_outcome_and_positive_file_are_rejected(self):
        for name in ("stock-1000.json", "positive.jsonl"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temp:
                fixture = PracticeFixture(Path(temp))
                path = fixture.save()
                target = Path(temp) / name
                with target.open("a", encoding="utf-8") as stream:
                    stream.write("\n")
                with self.assertRaises(ValueError):
                    verified_practice(path)

    def test_nonpassing_reference_correction_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = PracticeFixture(Path(temp), correction=True)
            fixture.outcome["reference_correction"]["independent_behavior"]["returncode"] = 1
            with self.assertRaises(ValueError):
                verified_practice(fixture.save())

    def test_outcome_provenance_cannot_be_injected_or_holdout(self):
        for update in ({"actor_kind": "injected-test"}, {"split": "evaluation_only"}, {"eligible_for_training": False}):
            with self.subTest(update=update), tempfile.TemporaryDirectory() as temp:
                fixture = PracticeFixture(Path(temp))
                fixture.outcome.update(update)
                with self.assertRaises(ValueError):
                    verified_practice(fixture.save())

    def test_action_model_attribution_must_match_the_outcome_model(self):
        for correction in (False, True):
            with self.subTest(correction=correction), tempfile.TemporaryDirectory() as temp:
                fixture = PracticeFixture(Path(temp), correction)
                key = "failed_student_model_identity" if correction else "model_identity"
                fixture.row["source"][key] = {"model_id": "another-candidate", "kind": "local-model"}
                with self.assertRaises(ValueError):
                    verified_practice(fixture.save())


if __name__ == "__main__":
    unittest.main()
