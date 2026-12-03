"""Small real-WASI selector contract checks, independent of the repair benchmark."""
from pathlib import Path
import argparse
import importlib.util
import json
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("ensemble_selector", HERE / "select.py")
selector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(selector)
ROOT = Path("D:/CodexScratch/orrery-coder-20261201")


class SelectionTests(unittest.TestCase):
    def test_real_node_pass_and_original_preservation(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            cases = [dict(id="repair", path="src/task.py", family="arithmetic", source="x=1\n", tests=["assert x==2"]),
                     dict(id="control", path="src/control.py", family="working", source="x=1\n", tests=["assert x==1"])]
            (folder / "public.json").write_text(json.dumps(cases))
            good = {"text": json.dumps({"tool": "edit", "args": {"path": "src/task.py", "old": "x=1\n", "new": "x=2\n"}})}
            invalid = {"text": "invalid proposal"}
            for origin in ("main", "node"):
                rows = [{"id": case["id"], "prompt_token_sha256": "same", "candidates": [good if origin == "node" and case["id"] == "repair" else invalid] + [invalid] * 3} for case in cases]
                (folder / (origin + ".jsonl")).write_text("\n".join(json.dumps(r) for r in rows))
            args = argparse.Namespace(cases=folder / "public.json", protocol=None, ids=None, main=folder / "main.jsonl", node=folder / "node.jsonl", mode="2+2", orrery_root=ROOT / "worktree", wasm_site=ROOT / "eval/wasm/runtime-env/Lib/site-packages", wasm_runtime=ROOT / "eval/wasm/runtime", out=folder / "selected.json")
            selector.select(args)
            rows = json.loads(args.out.read_text())["results"]
            self.assertEqual(rows[0]["chosen"], "node0")
            self.assertTrue(rows[0]["public_passed"])
            self.assertEqual(rows[0]["source"], "x=2\n")
            self.assertEqual(rows[1]["chosen"], "safe_original")
            self.assertEqual(rows[1]["attempts"], [])
            self.assertEqual(rows[1]["source"], "x=1\n")

    def test_unsafe_case_paths(self):
        for path in ("../x.py", "C:/x.py", "src/CON.py", "src/x.py:stream", "src\\x.py"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                selector.safe_case(dict(id="safe", path=path, source="", tests=[]))

    def test_extra_pool_id_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "pool.jsonl"
            path.write_text(json.dumps({"id": "extra", "candidates": [{"text": "x"}] * 4}))
            with self.assertRaises(ValueError):
                selector.pool(path, ["expected"], 2, set())


if __name__ == "__main__":
    unittest.main()
