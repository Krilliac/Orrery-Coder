"""Cheap fixture/patch checks; injected judge receipts are test doubles only."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from orrery import prepare_workspace_repairs as repairs
from orrery.tool_protocol import parse_action


class RepairGeneratorTests(unittest.TestCase):
    def test_only_frozen_train_families_and_unique_references_are_selected(self):
        curriculum = repairs.load_frozen_curriculum()
        selected = list(__import__("itertools").islice(repairs.candidates(), 180))
        self.assertEqual(len(selected), 180)
        self.assertEqual(len({repairs.sha(item.code) for item in selected}), 180)
        self.assertTrue(all(curriculum.family_split(item.family) == "train" for item in selected))
        with patch.object(repairs, "CURRICULUM_SHA256", "0" * 64):
            with self.assertRaises(ValueError):
                repairs.load_frozen_curriculum()

    def test_minimal_unique_patches_restore_multiline_and_quoted_sources(self):
        multiline = quoted = 0
        for index, item in enumerate(__import__("itertools").islice(repairs.candidates(), 180)):
            before, old, new = repairs.mutate(item.code, index)
            self.assertEqual(before.count(old), 1)
            self.assertEqual(before.replace(old, new, 1), item.code)
            self.assertNotEqual(old, before)
            multiline += "\n" in new
            quoted += any(character in old + new for character in ("'", '"', "\\"))
        self.assertGreater(multiline, 15)
        self.assertGreater(quoted, 15)

    def test_actual_workspace_actions_preserve_literal_paths_and_recover_missing_match(self):
        item = next(repairs.candidates())
        class FakeJudge:
            def check(self, source, tests, imports=()):
                self_tests = tests
                self.assertions_seen = len(self_tests)
                good = source == item.code
                return {"passed": good, "status": "passed" if good else "failed",
                        "output": "injected test-double receipt; no source executed"}
        judge = FakeJudge()
        with tempfile.TemporaryDirectory() as temp:
            rows, receipt = repairs.execute(item, 0, Path(temp), judge)
            self.assertEqual((Path(temp) / receipt["path"]).read_text(encoding="utf-8"), item.code)
        self.assertIn("report's layouts", receipt["path"])
        self.assertEqual([entry["result"]["passed"] for entry in receipt["wasi_results"]], [False, True])
        rejected = [entry for entry in receipt["trace"] if entry.get("result", {}).get("status") == "rejected"]
        self.assertEqual(len(rejected), 1)
        self.assertTrue(all(parse_action(row["response"]) for row in rows))
        self.assertTrue(all(row["messages"][-1]["role"] in ("user", "tool") for row in rows))
        final = json.loads(rows[-1]["response"])["args"]["answer"]
        self.assertIn(receipt["path"], final)
        self.assertIn(str(len(item.cases)), final)
        self.assertNotIn(item.code, rows[0]["messages"][1]["content"])


if __name__ == "__main__":
    unittest.main()
