"""Exercise the transferable client and the model-to-docs contract without a network."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
CLIENT = HERE / "client"
spec = importlib.util.spec_from_file_location("orrery_client", CLIENT / "orrery.py")
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)
SCOPE = "orrery-local-experience"
QUESTION = "How many development functions had the correct line ranked first?"


class ClientTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.state = self.root / "project"
        app.restore_project(CLIENT / "bundle-orrery", self.state, SCOPE)

    def test_source_revision_survives_restart(self):
        first = app.lookup(self.state, QUESTION)
        self.assertEqual(first["answer"], "24")
        path = self.state / "observations-selected.json"
        data = json.loads(path.read_text(encoding="utf8"))
        data["strict_hits"] = 31  # test-only observation
        path.write_text(json.dumps(data), encoding="utf8")
        result = subprocess.run([sys.executable, "-I", "-B", str(CLIENT / "orrery.py"), "recall",
                                 "--state", str(self.state), QUESTION], check=True, capture_output=True, text=True)
        updated = json.loads(result.stdout)
        self.assertEqual(updated["answer"], "31")
        self.assertNotEqual(first["source_sha256"], updated["source_sha256"])

    def test_unknown_creates_gap_without_a_fact(self):
        unknown = "What is the configured cucumber altitude?"
        self.assertFalse(app.lookup(self.state, unknown)["ok"])
        with app.PersistentReferenceLibrary(self.state/"state.sqlite", self.state/"catalog.json", SCOPE) as lib:
            self.assertTrue(lib.status()["gaps"])
            self.assertEqual(lib.status()["facts"]["verified"], 5)
            self.assertNotIn(unknown, " ".join(lib.db.iterdump()))

    def test_export_restore_replays_new_discovery(self):
        question = "docs: bisect.bisect_left"
        fact = app.lookup(self.state, question)
        self.assertTrue(fact["discovered_now"])
        with app.discovery_library(self.state) as library:
            out = self.root / "state.zip"
            app.archive_state(self.state, SCOPE, out, library)
            with self.assertRaises(FileExistsError):
                app.archive_state(self.state, SCOPE, out, library)
        moved = self.root / "second"
        receipt = app.restore_project(out, moved, SCOPE)
        self.assertTrue(receipt["discovery_replays"][0]["same_answer"])
        after = app.lookup(moved, question)
        self.assertEqual(fact["answer"], after["answer"])
        self.assertFalse(after["discovered_now"])
        self.assertEqual(app.lookup(moved, QUESTION)["answer"], "24")
        with ZipFile(out) as archive:
            self.assertFalse(any("sqlite" in name for name in archive.namelist()))

    def test_no_state_published_on_invalid_input(self):
        bad = self.root / "bad.zip"
        with ZipFile(bad, "w") as archive:
            archive.writestr("../bad", "data")
        moved = self.root / "never-published"
        with self.assertRaises(ValueError):
            app.restore_project(bad, moved, SCOPE)
        self.assertFalse(moved.exists())
        with self.assertRaises(ValueError):
            app.restore_project(CLIENT / "bundle-orrery", moved, "different-scope")
        self.assertFalse(moved.exists())

    def test_scripted_docs_receives_real_source_observation(self):
        supplied = []
        def actor(messages):
            supplied.append(messages.copy())
            if len(supplied) == 1:
                return {"text": app.wire({"tool":"docs", "args":{"query":QUESTION}})}
            return {"text": app.wire({"tool":"final", "args":{"answer":"24","confidence":"high"}})}
        result = app.ask_model(self.state, QUESTION, actor)
        self.assertEqual(len(result["calls"]), 1)
        self.assertEqual(result["model_answer"], "24")
        receipt = json.loads(supplied[1][-1]["content"])
        self.assertTrue(receipt["ok"])
        self.assertIn("Answer: 24", receipt["stdout"])

    def test_irrelevant_tools_and_invalid_output(self):
        for text in ('{}', app.wire({"tool":"read","args":{"path":"unrelated"}})):
            result = app.ask_model(self.state, QUESTION, lambda messages: {"text": text})
            self.assertIsNone(result["model_answer"])
            self.assertFalse(result["calls"])

    def test_compatibility_preserves_only_model_written_query(self):
        annotated = {"query":QUESTION, "confidence":"high", "status":"complete"}
        self.assertEqual(app.docs_arguments(annotated, False), (None, ()))
        self.assertEqual(app.docs_arguments(annotated, True), (QUESTION, ("confidence","status")))
        for other in ({"scope":"different"},{"status":"blocked"},{"confidence":"certain"},{"query":7}):
            self.assertEqual(app.docs_arguments({**annotated, **other}, True), (None, ()))

    def test_assisted_answer_preserves_disagreement(self):
        result = app.ask_assisted(self.state, QUESTION, lambda messages: {"text":"21"})
        self.assertEqual(result["evidence"]["answer"], "24")
        self.assertEqual(result["model_response"]["text"], "21")
        self.assertFalse(result["exact_agreement"])

    def test_empty_project_snapshot_survives(self):
        (self.state / "observations-selected.json").unlink()
        out = self.root / "empty.zip"
        with app.discovery_library(self.state) as library:
            self.assertEqual(app.archive_state(self.state, SCOPE, out, library)["project_facts"], 0)
        moved = self.root / "empty"
        self.assertEqual(app.restore_project(out, moved, SCOPE)["facts_rebuilt"], 0)
        self.assertFalse(app.lookup(moved, QUESTION)["ok"])

    def test_training_export_detects_revision_and_modified_dialogue(self):
        dataset = self.root / "verified.jsonl"
        with app.PersistentReferenceLibrary(self.state/"state.sqlite", self.state/"catalog.json", SCOPE) as project:
            with app.discovery_library(self.state) as discovered:
                app.export_examples(project, discovered, app.TOOL_POLICY, dataset)
                self.assertEqual(app.verify_examples(project, discovered, app.TOOL_POLICY, dataset)["records_checked"], 5)
                rows = [json.loads(line) for line in dataset.read_text(encoding="utf8").splitlines()]
                self.assertTrue(all(row["scope"] == SCOPE for row in rows))
                rows[0]["messages"][-1]["content"] = "unsupported claim"
                edited = self.root / "altered.jsonl"
                edited.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf8")
                with self.assertRaises(ValueError):
                    app.verify_examples(project, discovered, app.TOOL_POLICY, edited)
                (self.state/"observations-selected.json").unlink()
                with self.assertRaises(ValueError):
                    app.verify_examples(project, discovered, app.TOOL_POLICY, dataset)


if __name__ == "__main__":
    unittest.main(verbosity=2)
