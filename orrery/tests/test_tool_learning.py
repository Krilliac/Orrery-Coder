"""Cheap injected actors exercise training receipts; these are not model results."""
import json
import os
from pathlib import Path
import tempfile
import unittest

from orrery.prepare_tool_dialogues import action
from orrery.tool_learning import (
    SourceOnlyTools, choose_practice, grade_episode, materialize, request_for, run_cycle,
)
from orrery.tool_protocol import wire
from orrery.workspace_tools import WorkspaceTools


FAKE_IDENTITY = {"model_id": "injected-test-actor-not-a-model", "kind": "injected-test"}


def scripted_success_actor(messages):
    """An explicitly fake, trusted action script for CPU contract tests only."""
    request = messages[1]["content"]
    item = next(scenario for scenario in choose_practice(4) if scenario.identifier in request)
    calls = [action("read", path=item.path)]
    if item.doc_query:
        calls.append(action("docs", query=item.doc_query))
    calls.append(action("tests"))
    if item.corrected is None:
        calls.append(action("final", answer="The local policy is unavailable; I need its specification.",
                            confidence="low", status="needs_clarification"))
    else:
        calls += [action("edit", path=item.path, old="    return "+item.initial+"\n", new="    return "+item.corrected+"\n"),
                  action("tests"), action("final", answer="The synthetic checks pass.", confidence="high", status="complete")]
    index = sum(message["role"] == "assistant" for message in messages)
    return wire(calls[index])


class LearningTests(unittest.TestCase):
    def test_selection_is_bounded_train_only_and_distinct(self):
        selected = choose_practice(32)
        self.assertEqual(len({s.identifier for s in selected}), 32)
        self.assertTrue(all(s.number >= 1000 for s in selected))
        self.assertTrue(all(s.cases[-1]["name"] == "new training practice input" for s in selected))
        with self.assertRaises(ValueError):
            choose_practice(33)
        with self.assertRaises(ValueError):
            choose_practice(0)

    def test_success_and_honest_uncertainty_have_distinct_rewards(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "run"
            summary = run_cycle(scripted_success_actor, out, model_identity=FAKE_IDENTITY, episodes=4)
            self.assertEqual(summary["successful_student_episodes"], 3)
            self.assertEqual(summary["honest_uncertainty_episodes"], 1)
            self.assertEqual(summary["incorrect_episodes"], 0)
            self.assertEqual(summary["reward_sum"], 3)
            self.assertEqual(summary["calibration"]["forecast_count"], 4)
            self.assertAlmostEqual(summary["calibration"]["brier"], (3*.01+.0625)/4)
            rows = [json.loads(line) for line in (out / "positive.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertTrue(rows)
            self.assertTrue(all(row["source"]["kind"] == "successful-student-train-trajectory" for row in rows))
            self.assertTrue(all(row["source"]["actor_kind"] == "injected-test" for row in rows))
            self.assertTrue(all(not row["source"]["eligible_for_training"] for row in rows))
            self.assertTrue(all(row["source"]["split"] == "train" for row in rows))
            with self.assertRaises(FileExistsError):
                run_cycle(scripted_success_actor, out, model_identity=FAKE_IDENTITY)

    @unittest.skipUnless(os.name == "nt", "the scenario rotation includes the powershell dialect, which workspace_tools runs only through the pinned Windows PowerShell path")
    def test_self_asserted_success_does_not_pass_and_correction_is_replayed(self):
        actor = lambda messages: wire(action("final", answer="All done, all tests passed.", confidence="high"))
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "run"
            summary = run_cycle(actor, out, model_identity=FAKE_IDENTITY, episodes=1, max_actions=2)
            self.assertEqual(summary["successful_student_episodes"], 0)
            self.assertEqual(summary["incorrect_episodes"], 1)
            self.assertEqual(summary["reward_sum"], -1)
            record = json.loads((out / "stock-1000.json").read_text(encoding="utf-8"))
            self.assertEqual(record["baseline"]["returncode"], 1)
            self.assertEqual(record["grade"]["final_behavior"]["returncode"], 1)
            self.assertEqual(record["reference_correction"]["independent_behavior"]["returncode"], 0)
            self.assertNotEqual(record["before"], record["reference_correction"]["after"])
            rows = [json.loads(line) for line in (out / "positive.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertTrue(all(row["source"]["kind"] == "independently-replayed-reference-correction" for row in rows))

    def test_passing_state_without_observed_retest_is_not_success(self):
        scenario = choose_practice(1)[0]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            before = materialize(scenario, root)
            (root / scenario.path).write_text(scenario.source(scenario.corrected), encoding="utf-8")
            episode = {"events": [], "completion": {"status": "complete", "confidence": .9}}
            grade = grade_episode(scenario, root, before, episode)
            self.assertEqual(grade["final_behavior"]["returncode"], 0)
            self.assertFalse(grade["passed"])

    def test_cases_and_docs_cannot_be_edited(self):
        scenario = choose_practice(1)[0]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            before = materialize(scenario, root)
            tools = SourceOnlyTools(WorkspaceTools(root, allowed_files=before), scenario.path)
            result = tools.run(action("edit", path="tests/cases.json", old="cases", new="erased"))
            self.assertEqual(result["status"], "rejected")
            self.assertEqual((root / "tests/cases.json").read_text(encoding="utf-8"), before["tests/cases.json"])

    def test_public_case_lookup_overfit_does_not_pass_training_oracle(self):
        item = choose_practice(1)[0]
        overfit = "0"
        for public_case in reversed(item.cases):
            overfit = f"{public_case['expected']} if on_hand == {public_case['args'][0]} else ({overfit})"
        calls = [action("read", path=item.path), action("tests"),
                 action("edit", path=item.path, old="    return "+item.initial+"\n", new="    return "+overfit+"\n"),
                 action("tests"), action("final", answer="Public tests pass.", confidence="high")]
        def overfit_actor(messages):
            return wire(calls[sum(message["role"] == "assistant" for message in messages)])
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "run"
            result = run_cycle(overfit_actor, out, model_identity=FAKE_IDENTITY, episodes=1, reference_corrections=False)
            record = json.loads((out / "stock-1000.json").read_text(encoding="utf-8"))
            tests = [e["observation"]["returncode"] for e in record["episode"]["events"] if e["action"]["tool"] == "tests"]
            self.assertEqual(tests, [1, 0])
            self.assertEqual(record["grade"]["final_behavior"]["returncode"], 1)
            self.assertEqual(result["reward_sum"], -1)
            self.assertFalse((out / "positive.jsonl").read_text(encoding="utf-8"))

    def test_two_infrastructure_failures_stop_and_preserve_no_positive_claims(self):
        def broken_actor(messages):
            raise RuntimeError("injected infrastructure failure")
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "run"
            summary = run_cycle(broken_actor, out, model_identity=FAKE_IDENTITY, episodes=4)
            self.assertTrue(summary["stopped_for_infrastructure"])
            self.assertEqual(summary["outcome_files"], 2)
            self.assertEqual(summary["graded_episodes"], 0)
            self.assertEqual((out / "positive.jsonl").read_text(encoding="utf-8"), "")


if __name__ == "__main__":
    unittest.main()
