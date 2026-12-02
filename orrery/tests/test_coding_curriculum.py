"""Tests for the independent seed curriculum; never imports an eval suite."""

import ast
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest


_PATH = Path(__file__).resolve().parents[1] / "coding_curriculum.py"
_SPEC = importlib.util.spec_from_file_location("trusted_coding_curriculum", _PATH)
curriculum = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = curriculum
_SPEC.loader.exec_module(curriculum)


class CurriculumTests(unittest.TestCase):
    def test_every_authored_template_matches_its_independent_cases(self):
        examples = list(curriculum.pipeline_exercises()) + list(curriculum.standalone_exercises())
        checked = 0
        for exercise, _ in examples:
            count, failures = curriculum.check(exercise)
            self.assertEqual(failures, [], exercise.family)
            checked += count
        self.assertGreater(checked, 30_000)

    def test_pipeline_order_has_observable_meaning(self):
        stages = curriculum.stages(0)
        first = curriculum.compile_trusted_template(curriculum.pipeline_code(stages["filter_ge"], stages["affine"]))
        second = curriculum.compile_trusted_template(curriculum.pipeline_code(stages["affine"], stages["filter_ge"]))
        self.assertEqual(first([-4, -2, 3]), [-11, -7, 3])
        self.assertEqual(second([-4, -2, 3]), [3])

    def test_bugfix_prompts_have_a_real_reproduction(self):
        count = 0
        for index, (exercise, broken) in enumerate(curriculum.pipeline_exercises()):
            if broken is None:
                continue
            row, _ = curriculum.render(exercise, index, broken)
            if "Broken implementation:" in row["prompt"]:
                _, failures = curriculum.check(exercise, broken)
                self.assertTrue(failures)
                args, expected = exercise.cases[failures[0]]
                self.assertIn(f"solve({', '.join(repr(a) for a in args)}) == {expected!r}", row["prompt"])
                count += 1
        self.assertGreater(count, 300)

    def test_generated_splits_are_disjoint_and_deterministic(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            manifest = curriculum.build(output)
            original = {name: (output / name).read_bytes() for name in ("train.jsonl", "development.jsonl", "prefs_train.jsonl", "prefs_dev.jsonl", "manifest.json")}
            curriculum.build(output)
            for name, content in original.items():
                self.assertEqual(content, (output / name).read_bytes())
            self.assertFalse(set(manifest["families"]["train"]) & set(manifest["families"]["development"]))
            self.assertEqual(manifest["standalone_task_families"], 24)
            self.assertEqual(manifest["ordered_composition_families"], 150)
            self.assertGreaterEqual(manifest["examples"], 1_000)
            seen = set()
            for split in ("train", "development"):
                with (output / f"{split}.jsonl").open(encoding="utf-8") as stream:
                    rows = [json.loads(line) for line in stream]
                self.assertEqual(len(rows), manifest["files"][split]["examples"])
                for row in rows:
                    self.assertEqual(set(row), {"prompt", "response", "source"})
                    self.assertIn(f"/{split}/", row["source"])
                    code = row["response"].removeprefix("```python\n").removesuffix("\n```")
                    signature = ast.dump(ast.parse(code))
                    self.assertNotIn(signature, seen)
                    seen.add(signature)
            preference_total = 0
            sft = {row["prompt"]: row for name in ("train.jsonl", "development.jsonl")
                   for row in map(json.loads, (output / name).read_text(encoding="utf-8").splitlines())}
            for split, filename in (("train", "prefs_train.jsonl"), ("development", "prefs_dev.jsonl")):
                with (output / filename).open(encoding="utf-8") as stream:
                    pairs = [json.loads(line) for line in stream]
                self.assertEqual(len(pairs), manifest["preference_files"][split]["examples"])
                for pair in pairs:
                    self.assertEqual(set(pair), {"prompt", "chosen", "rejected", "source"})
                    self.assertEqual(pair["chosen"], sft[pair["prompt"]]["response"])
                    self.assertEqual(pair["source"], sft[pair["prompt"]]["source"])
                    self.assertIn(f"/{split}/", pair["source"])
                    self.assertNotEqual(pair["chosen"], pair["rejected"])
                    self.assertTrue(pair["chosen"].startswith("```python\ndef solve("))
                    self.assertTrue(pair["rejected"].startswith("```python\ndef solve("))
                    # Answers contain a function definition only, with no test harness.
                    for field in ("chosen", "rejected"):
                        code = pair[field].removeprefix("```python\n").removesuffix("\n```")
                        self.assertEqual([type(node) for node in ast.parse(code).body], [ast.FunctionDef])
                preference_total += len(pairs)
            self.assertEqual(preference_total, manifest["preference_examples"])
            self.assertEqual(preference_total, manifest["bugfix_examples"])

    def test_edge_case_oracles_on_manual_results(self):
        self.assertEqual(curriculum._interval_oracle([(9, 10), (1, 2), (4, 8)], 2), [(1, 10)])
        self.assertEqual(curriculum._digits_oracle(-31, 2), 5)
        self.assertEqual(curriculum._valuation_oracle(64, 4), 3)
        self.assertEqual(curriculum._nearest_oracle([5, -1], 2), -1)
        self.assertEqual(curriculum._chunks_oracle([], 3), [])

    def test_generation_bounds_are_enforced(self):
        with tempfile.TemporaryDirectory() as directory:
            for variants, compositions in ((0, 5), (9, 5), (2, 0), (2, 201)):
                with self.assertRaises(ValueError):
                    curriculum.build(Path(directory), variants, compositions)


if __name__ == "__main__":
    unittest.main()
