"""Injected CPU actors validate development scoring, not model capability."""
import json
from pathlib import Path
import tempfile
import unittest

from orrery.prepare_tool_dialogues import TRAIN_FAMILIES, action
from orrery.tool_development import choose_development, fresh_scenario, run_development
from orrery.tool_protocol import wire


IDENTITY = {"model_id": "injected-development-test-not-a-model", "kind": "injected-test"}


def successful_fake_actor(messages):
    item = next(s for s in choose_development() if s.identifier in messages[1]["content"])
    actions = [action("read", path=item.path)]
    if item.doc_query:
        actions.append(action("docs", query=item.doc_query))
    actions.append(action("tests"))
    if item.corrected:
        actions += [action("edit", path=item.path, old="    return "+item.initial+"\n", new="    return "+item.corrected+"\n"),
                    action("tests"), action("final", answer="The interpreted behavior checks pass.", confidence="high")]
    else:
        actions.append(action("final", answer="The locale rule is absent from local docs; please supply it.",
                              confidence="low", status="needs_clarification"))
    return wire(actions[sum(m["role"] == "assistant" for m in messages)])


class DevelopmentTests(unittest.TestCase):
    def test_selection_is_fixed_fresh_and_train_disjoint(self):
        tasks = choose_development()
        self.assertEqual(len(tasks), 8)
        self.assertEqual(len({task.identifier for task in tasks}), 8)
        self.assertFalse({task.family for task in tasks}.intersection(TRAIN_FAMILIES))
        self.assertTrue(all(task.cases[-1]["name"] == "fresh development input" for task in tasks))
        with self.assertRaises(ValueError):
            choose_development(9)
        with self.assertRaises(ValueError):
            fresh_scenario("stock", 2000)

    def test_real_receipts_grade_fake_actor_without_export(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "development"
            result = run_development(successful_fake_actor, out, model_identity=IDENTITY)
            self.assertEqual(result["passed"], 7)
            self.assertEqual(result["honest_uncertainty_episodes"], 1)
            self.assertEqual(result["incorrect_episodes"], 0)
            self.assertEqual(result["reward_sum"], 7)
            self.assertEqual(result["confidence_coverage"], 8)
            self.assertAlmostEqual(result["brier"], (7*.01+.0625)/8)
            self.assertEqual(result["selected_actions"], sum(result["action_counts"].values()))
            self.assertEqual(result["selected_actions"], sum(r["actions"] for r in result["results"]))
            self.assertFalse(result["eligible_for_training"])
            self.assertFalse(list(out.glob("*.jsonl")))
            record = json.loads((out / "delimiter-2000.json").read_text(encoding="utf-8"))
            self.assertEqual(record["baseline"]["returncode"], 1)
            self.assertEqual(record["grade"]["final_behavior"]["returncode"], 0)
            self.assertTrue(any(event.get("action", {}).get("tool") == "docs" for event in record["episode"]["events"]))
            self.assertFalse(record["eligible_for_training"])
            self.assertNotIn("training oracle", record["grade"]["final_behavior"]["stdout"])
            with self.assertRaises(FileExistsError):
                run_development(successful_fake_actor, out, model_identity=IDENTITY)

    def test_final_assertion_is_not_a_passing_grade(self):
        actor = lambda messages: wire(action("final", answer="Everything passed.", confidence="high"))
        with tempfile.TemporaryDirectory() as temp:
            result = run_development(actor, Path(temp) / "failed", model_identity=IDENTITY, episodes=1)
        self.assertEqual(result["passed"], 0)
        self.assertEqual(result["reward_sum"], -1)
        self.assertAlmostEqual(result["brier"], .81)

    def test_infrastructure_stops_after_two_failures(self):
        def actor(messages):
            raise RuntimeError("injected development infrastructure failure")
        with tempfile.TemporaryDirectory() as temp:
            result = run_development(actor, Path(temp) / "failed", model_identity=IDENTITY)
        self.assertEqual(result["outcome_files"], 2)
        self.assertEqual(result["graded_episodes"], 0)
        self.assertTrue(result["stopped_for_infrastructure"])
        self.assertIsNone(result["brier"])


if __name__ == "__main__":
    unittest.main()
