"""Harmless literal inspection/edit checks, using disposable fixtures only."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from orrery.workspace_tools import WorkspaceToolError, WorkspaceTools


class WorkspaceToolsTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="orrery-tools-test-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(os.path.realpath(self.temporary.name))  # the code resolves the root; Windows TEMP can be an 8.3 name
        self.name = "source space $literal;[x].py"
        (self.root / self.name).write_bytes(b"def double(x):\r\n    return x + x\r\n")
        (self.root / "notes.txt").write_text("public fixture\n", encoding="utf-8")
        self.tools = WorkspaceTools(self.root, allowed_files=[self.name, "notes.txt"])

    def action(self, tool, **args):
        return self.tools.run({"tool": tool, "args": args})

    def test_read_and_atomic_unique_edit_with_receipt(self):
        before = self.action("read", path=self.name)
        self.assertTrue(before["ok"], before)
        edited = self.action("edit", path=self.name, old="x + x", new="2 * x")
        self.assertTrue(edited["ok"], edited)
        self.assertEqual(edited["changes"][0]["path"], self.name)
        self.assertNotEqual(edited["changes"][0]["before_sha256"], edited["changes"][0]["after_sha256"])
        self.assertEqual((self.root / self.name).read_bytes(), b"def double(x):\r\n    return 2 * x\r\n")
        self.assertFalse(list(self.root.glob(".orrery-edit-*")))

    def test_nonunique_edit_rejected_without_change(self):
        before = (self.root / self.name).read_bytes()
        result = self.action("edit", path=self.name, old="x", new="value")
        self.assertEqual(result["status"], "rejected")
        self.assertEqual((self.root / self.name).read_bytes(), before)

    def test_only_declared_visible_paths_are_read(self):
        (self.root / "other.txt").write_text("fixture", encoding="utf-8")
        for name in ["other.txt", ".private.txt", "../notes.txt", str(self.root / "notes.txt")]:
            with self.subTest(name=name):
                result = self.action("read", path=name)
                self.assertFalse(result["ok"])
                self.assertEqual(result["status"], "rejected")

    def test_unknown_shell_is_structured_failure(self):
        result = self.action("shell", dialect="unsupported", argv=["pwd"])
        self.assertEqual(result["status"], "rejected")
        self.assertIsNone(result["returncode"])

    def test_unavailable_shell_is_structured_failure(self):
        with patch.object(WorkspaceTools, "_interpreter", side_effect=WorkspaceToolError("requested pinned interpreter is unavailable")):
            result = self.action("shell", dialect="bash", argv=["pwd"])
        self.assertEqual(result["status"], "rejected")

    def test_shell_protocol_rejects_unsupported_command(self):
        result = self.action("shell", dialect="bash", argv=["python", "notes.txt"])
        self.assertEqual(result["status"], "rejected")

    def test_actual_named_shells_read_literal_filename(self):
        dialects = ["bash", "sh", "powershell"] if os.name == "nt" else ["bash", "sh"]
        before = (self.root / self.name).read_bytes()
        observed = 0
        for dialect in dialects:
            try:
                WorkspaceTools._interpreter(dialect)
            except WorkspaceToolError:
                continue
            with self.subTest(dialect=dialect):
                command = "Get-Content" if dialect == "powershell" else "cat"
                result = self.action("shell", dialect=dialect, argv=[command, self.name])
                self.assertTrue(result["ok"], result)
                self.assertIn("return x + x", result["stdout"])
                self.assertTrue(result["snapshot"])
                self.assertIn(dialect if dialect != "powershell" else "powershell", result["interpreter"])
                observed += 1
        self.assertGreater(observed, 0)
        self.assertEqual((self.root / self.name).read_bytes(), before)
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), sorted([self.name, "notes.txt"]))

    def test_real_search_uses_literal_text(self):
        for dialect, command, flag in [("bash", "grep", "-Fn"), ("powershell", "Select-String", "-SimpleMatch")]:
            try:
                WorkspaceTools._interpreter(dialect)
            except WorkspaceToolError:
                continue
            with self.subTest(dialect=dialect):
                result = self.action("shell", dialect=dialect, argv=[command, flag, "x + x", self.name])
                self.assertTrue(result["ok"], result)
                self.assertIn("2:", result["stdout"])
                self.assertIn("x + x", result["stdout"])

    def test_real_list_uses_declared_snapshot(self):
        (self.root / "other.txt").write_text("not declared", encoding="utf-8")
        result = self.action("shell", dialect="powershell" if os.name == "nt" else "sh",
                             argv=["Get-ChildItem"] if os.name == "nt" else ["ls"])
        self.assertTrue(result["ok"], result)
        self.assertIn("notes.txt", result["stdout"])
        self.assertNotIn("other.txt", result["stdout"])

    def test_output_and_input_file_bounds(self):
        small = WorkspaceTools(self.root, allowed_files=["notes.txt"], max_output_bytes=5)
        result = small.run({"tool": "read", "args": {"path": "notes.txt"}})
        self.assertTrue(result["truncated"])
        self.assertLessEqual(len(result["stdout"].encode("utf-8")), 5)
        with self.assertRaises(WorkspaceToolError):
            WorkspaceTools(self.root, allowed_files=["notes.txt"], max_file_bytes=3)

    def test_unicode_output_bound_does_not_grow_partial_character(self):
        (self.root / "notes.txt").write_text("ééé", encoding="utf-8")
        tools = WorkspaceTools(self.root, allowed_files=["notes.txt"], max_output_bytes=3)
        result = tools.run({"tool": "read", "args": {"path": "notes.txt"}})
        self.assertTrue(result["truncated"])
        self.assertLessEqual(len(result["stdout"].encode("utf-8")), 3)

    def test_tests_only_invokes_declared_trusted_callable(self):
        self.assertEqual(self.action("tests")["status"], "rejected")
        calls = []
        def runner(root):
            calls.append(root)
            return {"returncode": 1, "stdout": "1 failed", "stderr": ""}
        tools = WorkspaceTools(self.root, allowed_files=["notes.txt"], test_runner=runner)
        result = tools.run({"tool": "tests", "args": {}})
        self.assertFalse(result["ok"])
        self.assertEqual(result["returncode"], 1)
        self.assertEqual(calls, [self.root])

    def test_runner_exception_is_not_reported_as_success(self):
        def runner(root):
            raise RuntimeError("fixture runner unavailable")
        tools = WorkspaceTools(self.root, allowed_files=["notes.txt"], test_runner=runner)
        result = tools.run({"tool": "tests", "args": {}})
        self.assertEqual(result["status"], "error")
        self.assertFalse(result["ok"])
        self.assertIsNone(result["returncode"])

    def test_default_discovery_excludes_hidden_and_binary_files(self):
        (self.root / ".private.txt").write_text("fixture", encoding="utf-8")
        (self.root / "data.bin").write_bytes(b"data")
        tools = WorkspaceTools(self.root)
        self.assertEqual(tools.allowed_files, frozenset([self.name, "notes.txt"]))

    def test_hardlinked_file_is_not_editable(self):
        linked = self.root / "copy.txt"
        os.link(self.root / "notes.txt", linked)
        result = self.action("edit", path="notes.txt", old="public", new="updated")
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(linked.read_text(encoding="utf-8"), "public fixture\n")


if __name__ == "__main__":
    unittest.main()
