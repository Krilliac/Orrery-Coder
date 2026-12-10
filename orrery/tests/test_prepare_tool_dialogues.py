"""Evidence, isolation and protocol checks for original local training fixtures."""
import json
import os
from pathlib import Path
import tempfile
import unittest

from orrery.prepare_tool_dialogues import (
    DEV_FAMILIES, TRAIN_FAMILIES, ExpressionRunner, execute_scenario,
    lookup_docs, make_scenario, protocol_system, run_cases,
)
from orrery.tool_protocol import TOOL_SYSTEM, parse_action


class ToolDialogueTests(unittest.TestCase):
    def test_families_are_disjoint_and_all_fixes_change_real_behavior(self):
        self.assertFalse(set(TRAIN_FAMILIES) & set(DEV_FAMILIES))
        for family in TRAIN_FAMILIES + DEV_FAMILIES:
            for number in (0, 1, 6):
                item = make_scenario(family, number)
                with tempfile.TemporaryDirectory() as temp:
                    root = Path(temp)
                    path = root / item.path
                    path.parent.mkdir()
                    path.write_text(item.source(item.initial), encoding="utf-8")
                    before = run_cases(root, item)
                    self.assertEqual(before["returncode"], int(item.corrected is not None), family)
                    if item.corrected:
                        path.write_text(item.source(item.corrected), encoding="utf-8")
                        self.assertEqual(run_cases(root, item)["returncode"], 0, family)

    def test_executed_recovery_records_fail_fail_pass(self):
        with tempfile.TemporaryDirectory() as temp:
            rows, receipt = execute_scenario(make_scenario("labels", 0), Path(temp), protocol_system())
        self.assertEqual(receipt["test_returncodes"], [1, 1, 0])
        self.assertTrue(all(row["messages"][-1]["role"] in ("user", "tool") for row in rows))
        self.assertTrue(all(parse_action(row["response"]) for row in rows))
        self.assertEqual(rows[0]["messages"][0]["content"], TOOL_SYSTEM)
        self.assertIn("uppercase", json.dumps(rows[-1]["messages"]))
        self.assertEqual(len([t for t in receipt["trace"] if t["action"]["tool"] == "edit"]), 2)

    @unittest.skipUnless(os.name == "nt", "the scenario rotation includes the powershell dialect, which workspace_tools runs only through the pinned Windows PowerShell path")
    def test_missing_policy_is_not_changed_or_claimed_complete(self):
        with tempfile.TemporaryDirectory() as temp:
            rows, receipt = execute_scenario(make_scenario("unknown_policy", 1), Path(temp), protocol_system())
        final = parse_action(rows[-1]["response"])
        self.assertEqual(final["args"]["confidence"], "low")
        self.assertEqual(final["args"]["status"], "needs_clarification")
        self.assertFalse(any(t["action"]["tool"] == "edit" for t in receipt["trace"]))
        docs = next(t["result"] for t in receipt["trace"] if t["action"]["tool"] == "docs")
        self.assertEqual(docs["status"], "not_found")

    @unittest.skipUnless(os.name == "nt", "the scenario rotation includes the powershell dialect, which workspace_tools runs only through the pinned Windows PowerShell path")
    def test_direct_path_is_supplied_and_discovery_earns_its_path(self):
        for number in (0, 1, 2, 3):
            item = make_scenario("deadline", number)
            with tempfile.TemporaryDirectory() as temp:
                rows, receipt = execute_scenario(item, Path(temp), protocol_system())
            prompt = rows[0]["messages"][1]["content"]
            first = parse_action(rows[0]["response"])
            if number % 4 == 0:
                self.assertNotIn(item.path, prompt)
                self.assertEqual(first["args"]["argv"], ["ls", "src"])
                self.assertIn(Path(item.path).name, receipt["trace"][0]["result"]["stdout"])
            else:
                self.assertIn(item.path, prompt)

    def test_documentation_is_earned_and_attributed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "docs").mkdir()
            (root / "docs/bound.md").write_text("bound(value, lower, upper)", encoding="utf-8")
            result = lookup_docs(root, ["docs/bound.md"], "bound")
            absent = lookup_docs(root, ["docs/bound.md"], "invented")
        self.assertIn("docs/bound.md sha256=", result["stdout"])
        self.assertEqual(result["returncode"], 0)
        self.assertEqual(absent["returncode"], 1)

    def test_source_cannot_execute_arbitrary_python(self):
        runner = ExpressionRunner()
        for expression in ("__import__('os').getcwd()", "value.__class__", "open('data')", "[x for x in value for y in value]"):
            with self.assertRaises(ValueError):
                runner.call("def f(value):\n    return "+expression+"\n", "f", [[1]])
        with self.assertRaises(ValueError):
            runner.call("import os\ndef f(value):\n    return value\n", "f", [1])


if __name__ == "__main__":
    unittest.main()
