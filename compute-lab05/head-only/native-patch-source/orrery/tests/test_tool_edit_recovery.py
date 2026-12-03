"""Tiny injected code proposals; no model or candidate source executes here."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from orrery.coder_references import ReferenceLibrary
from orrery.tool_agent import run_episode
from orrery.tool_edit_recovery import attempted_path, recover_literal_edit
from orrery.tool_protocol import wire
from orrery.workspace_tools import WorkspaceTools


BAD = "def format_items(values):\n    return ','.join(values)\n"
GOOD = "def format_items(values):\n    return ' | '.join(values)\n"
MALFORMED = '{"tool":"edit","args":{"path":"format.py","old":"return ","new":"return " | ".join(values)"}}'


def evidence(source=BAD):
    return [{"action": {"tool": "read", "args": {"path": "format.py"}},
             "observation": {"tool": "read", "ok": True, "status": "ok", "returncode": 0, "stdout": source, "truncated": False}},
            {"action": {"tool": "tests", "args": {}},
             "observation": {"tool": "tests", "ok": False, "status": "failed", "returncode": 1,
                             "stdout": "visible test: expected 'a | b'; got 'a,b'", "stderr": "", "truncated": False}}]


class RecoveryTests(unittest.TestCase):
    def test_quote_heavy_edit_is_constructed_from_observed_source_and_visible_failure(self):
        prompts = []
        def fake_proposal(messages):
            prompts.append(deepcopy(messages))
            return GOOD
        result = recover_literal_edit(MALFORMED, "JSON parse error", "Use a spaced vertical-bar separator.", evidence(), fake_proposal)
        self.assertTrue(result["attempted"])
        call = result["action"]
        self.assertEqual(call["tool"], "edit")
        self.assertEqual(call["args"]["path"], "format.py")
        self.assertEqual(BAD.count(call["args"]["old"]), 1)
        self.assertEqual(BAD.replace(call["args"]["old"], call["args"]["new"], 1), GOOD.rstrip())
        self.assertEqual(json.loads(result["constructed_action"]), call)
        self.assertIn(BAD, prompts[0][1]["content"])
        self.assertIn("expected 'a | b'", prompts[0][1]["content"])
        self.assertNotIn(MALFORMED, prompts[0][1]["content"])

    def test_no_generation_for_ambiguous_paths_nonedit_or_missing_evidence(self):
        calls = []
        propose = lambda messages: calls.append(messages) or GOOD
        for raw in (MALFORMED.replace('"edit"', '"shell"', 1), MALFORMED.replace('"format.py"', '"unread.py"', 1),
                    MALFORMED + ',"path":"other.py"', wire({"tool": "edit", "args": {"path": "format.py"}})):
            with self.subTest(raw=raw):
                self.assertIsNone(recover_literal_edit(raw, "error", "Fix formatting", evidence(), propose)["action"])
        self.assertIsNone(recover_literal_edit(MALFORMED, "error", "Fix", evidence()[:1], propose)["action"])
        stale = evidence() + [{"action": {"tool": "edit", "args": {"path": "format.py"}}, "observation": {"ok": True}}]
        self.assertIsNone(recover_literal_edit(MALFORMED, "error", "Fix", stale, propose)["action"])
        truncated = evidence()
        truncated[0]["observation"]["truncated"] = True
        self.assertIsNone(recover_literal_edit(MALFORMED, "error", "Fix", truncated, propose)["action"])
        self.assertFalse(calls)

    def test_signature_and_single_function_are_required(self):
        for candidate in (GOOD.replace("values", "items"), GOOD + "\ndef helper():\n    return 1\n", "import os\n" + GOOD,
                          GOOD.replace("def format_items(values)", "def format_items(values, extra=0)")):
            with self.subTest(candidate=candidate):
                result = recover_literal_edit(MALFORMED, "error", "Fix", evidence(), lambda messages: candidate)
                self.assertTrue(result["attempted"])
                self.assertIsNone(result["action"])

    def test_episode_is_unmodified_by_default_and_assisted_actions_are_separate(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                (root / "format.py").write_text(BAD, encoding="utf-8")
                calls = iter([wire({"tool": "read", "args": {"path": "format.py"}}), wire({"tool": "tests", "args": {}}),
                              MALFORMED, wire({"tool": "tests", "args": {}}),
                              wire({"tool": "final", "args": {"answer": "I checked the visible result.", "confidence": "high"}})])
                generated = []
                def actor(messages):
                    return next(calls)
                def coding(messages):
                    generated.append(messages)
                    return GOOD
                actor.recover_code = coding
                runner = lambda path: {"returncode": 0 if (path / "format.py").read_text(encoding="utf-8").strip() == GOOD.strip() else 1,
                                       "stdout": "earned visible formatting test", "stderr": ""}
                episode = run_episode(actor, "Use a spaced vertical-bar separator.",
                                      WorkspaceTools(root, allowed_files=["format.py"], test_runner=runner), ReferenceLibrary(), 5,
                                      **({"recover_literal_edits": True} if enabled else {}))
                self.assertEqual(episode["model_selected_actions"], 4)
                if enabled:
                    self.assertEqual(len(generated), 1)
                    self.assertEqual(episode["assisted_edits"], 1)
                    self.assertTrue(episode["assistance_used"])
                    self.assertEqual(episode["events"][2]["raw"], MALFORMED)
                    self.assertEqual(episode["events"][2]["action_origin"], "assisted_literal_edit")
                    self.assertEqual(episode["events"][3]["observation"]["returncode"], 0)
                    self.assertEqual((root / "format.py").read_text(encoding="utf-8").strip(), GOOD.strip())
                else:
                    self.assertFalse(generated)
                    self.assertNotIn("assisted_edits", episode)
                    self.assertNotIn("action", episode["events"][2])
                    self.assertEqual((root / "format.py").read_text(encoding="utf-8"), BAD)

    def test_recovery_cannot_autofinalize_or_run_more_than_once(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "format.py").write_text(BAD, encoding="utf-8")
            sequence = iter([wire({"tool": "read", "args": {"path": "format.py"}}), wire({"tool": "tests", "args": {}}),
                             MALFORMED, wire({"tool": "read", "args": {"path": "format.py"}}), wire({"tool": "tests", "args": {}}), MALFORMED])
            generated = []
            def coding(messages):
                generated.append(messages)
                return "def format_items(values):\n    return 'still wrong'\n"
            actor = lambda messages: next(sequence)
            tools = WorkspaceTools(root, allowed_files=["format.py"], test_runner=lambda root: {"returncode": 1, "stdout": "visible failure"})
            episode = run_episode(actor, "Fix formatting", tools, ReferenceLibrary(), 6,
                                  recover_literal_edits=True, recovery_actor=coding)
            self.assertEqual(len(generated), 1)
            self.assertEqual(episode["recovery_generation_attempts"], 1)
            self.assertIsNone(episode["completion"])
            self.assertEqual(episode["stop"], "action_budget")

    def test_assisted_development_success_is_not_a_raw_model_success(self):
        from orrery.tool_development import choose_development, run_development
        item = choose_development(1)[0]
        malformed = '{"tool":"edit","args":{"path":' + json.dumps(item.path) + ',"old":"x","new":"quote " broken"}}'
        sequence = iter([wire({"tool": "read", "args": {"path": item.path}}), wire({"tool": "tests", "args": {}}),
                         malformed, wire({"tool": "tests", "args": {}}),
                         wire({"tool": "final", "args": {"answer": "Visible checks passed.", "confidence": "high"}})])
        actor = lambda messages: next(sequence)
        actor.recover_code = lambda messages: item.source(item.corrected)
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "assisted"
            summary = run_development(actor, out, model_identity={"model_id": "injected-test-only"}, episodes=1,
                                      max_actions=5, recover_literal_edits=True)
            self.assertEqual(summary["harness_mode"], "recover-literal-edits-v1")
            self.assertEqual(summary["passed"], 0)
            self.assertEqual(summary["raw_model_passed"], 0)
            self.assertEqual(summary["assisted_verified_passed"], 1)
            self.assertEqual(summary["assisted_edits"], 1)
            self.assertEqual(summary["selected_actions"], 4)
            record = json.loads((out / (item.identifier + ".json")).read_text(encoding="utf-8"))
            self.assertEqual(record["harness_mode"], "recover-literal-edits-v1")
            self.assertTrue(record["grade"]["passed"])

    def test_calibrator_mode_gate_treats_legacy_as_unassisted(self):
        from orrery import tool_calibration as calibration
        with patch.object(calibration, "_json", return_value={"source": {}}), patch.object(calibration, "model_identity") as identity:
            with self.assertRaisesRegex(ValueError, "harness mode"):
                calibration.load_calibrator(Path("unused"), Path("unused"), harness_mode="recover-literal-edits-v1")
            identity.assert_not_called()
        with patch.object(calibration, "_json", return_value={"source": {"harness_mode": "recover-literal-edits-v1"}}):
            with self.assertRaisesRegex(ValueError, "harness mode"):
                calibration.load_calibrator(Path("unused"), Path("unused"))

    def test_matching_assisted_calibrator_reconstructs_the_recorded_recovery(self):
        from orrery import tool_calibration as calibration
        from orrery.tool_development import choose_development, run_development
        item = choose_development(1)[0]
        malformed = '{"tool":"edit","args":{"path":' + json.dumps(item.path) + ',"old":"x","new":"quote " broken"}}'
        sequence = iter([wire({"tool": "read", "args": {"path": item.path}}), wire({"tool": "tests", "args": {}}),
                         malformed, wire({"tool": "tests", "args": {}}),
                         wire({"tool": "final", "args": {"answer": "Visible checks passed.", "confidence": "high"}})])
        actor = lambda messages: next(sequence)
        actor.recover_code = lambda messages: item.source(item.corrected)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = root / "artificial-test-bytes-not-a-model"
            model.mkdir()
            for name, content in {"model.safetensors": b"artificial fixture, never loaded", "config.json": b"{}",
                                  "tokenizer.json": b"{}", "tokenizer_config.json": b"{}"}.items():
                (model / name).write_bytes(content)
            identity = calibration.model_identity(model, "artificial-actor-calibration-contract")
            out = root / "artificial-development"
            # Local-model tags here are an artificial manifest contract fixture,
            # not a claim that this injected actor loaded those dummy bytes.
            run_development(actor, out, model_identity=identity, actor_kind="local-model", episodes=1,
                            max_actions=5, recover_literal_edits=True)
            frozen = calibration.fit_calibrator(out / "summary.json", model)
            self.assertEqual(frozen["source"]["harness_mode"], "recover-literal-edits-v1")
            path = root / "artificial-calibrator.json"
            path.write_text(json.dumps(frozen), encoding="utf-8")
            loaded = calibration.load_calibrator(path, model, harness_mode="recover-literal-edits-v1")
            self.assertEqual(loaded["bands"]["high"]["n"], 1)
            with self.assertRaisesRegex(ValueError, "harness mode"):
                calibration.load_calibrator(path, model)


if __name__ == "__main__":
    unittest.main()
