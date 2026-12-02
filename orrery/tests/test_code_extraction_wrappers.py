"""Authored wrapper regressions; no benchmark data or host candidate execution."""
import ast
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from orrery.eval_coder import MAX_SOURCE, ResourceLimit, source_from_completion


CODE = "def zero():\n    return 0"
FENCE = "`" * 3


class CodeExtractionWrappersTests(unittest.TestCase):
    def test_single_python3_block_with_normal_markdown_wrappers(self):
        for tag in ("python3", "PYTHON3"):
            for newline in ("\n", "\r\n"):
                completion = "Supplied answer:" + newline + FENCE + tag + newline + CODE + newline + FENCE + newline + "End."
                with self.subTest(tag=tag, newline=repr(newline)):
                    self.assertEqual(source_from_completion(completion), CODE)
                    self.assertTrue(ast.parse(source_from_completion(completion)).body)

    def test_legacy_python_py_unlabelled_and_raw_behavior(self):
        self.assertEqual(source_from_completion("  " + CODE + "\n"), CODE)
        for tag in ("python", "py", "", "PYTHON"):
            completion = "Before\n" + FENCE + tag + "\n" + CODE + "\n" + FENCE + "\nAfter"
            self.assertEqual(source_from_completion(completion), CODE)
        invalid = FENCE + "python\nnot valid python here\n" + FENCE
        self.assertEqual(source_from_completion(invalid), "not valid python here")

    def test_valid_naked_program_with_one_standalone_orphan_closer(self):
        for closer in (FENCE, "   " + FENCE + "  "):
            for newline in ("\n", "\r\n"):
                completion = CODE + newline + closer + newline
                self.assertEqual(source_from_completion(completion), CODE)
                self.assertTrue(ast.parse(source_from_completion(completion)).body)

    def test_orphan_closer_does_not_rescue_invalid_or_missing_programs(self):
        for prefix in ("Here is the function:\n" + CODE, "def zero(:\n    return 0", "", "# only a comment"):
            completion = prefix + "\n" + FENCE
            self.assertEqual(source_from_completion(completion), completion.strip())
        attached = CODE + FENCE
        self.assertEqual(source_from_completion(attached), attached)

    def test_no_selection_from_multiple_mixed_or_unclosed_python3_blocks(self):
        block = FENCE + "python3\n" + CODE + "\n" + FENCE
        for completion in (FENCE + "python3\n" + CODE,
                           FENCE + "python3\n" + CODE + "\n" + FENCE + " trailing text"):
            self.assertEqual(source_from_completion(completion), completion.strip())
        # Ambiguous new forms fall back to the old extraction rule. Neither
        # case acquires a newly selected answer from the python3 extension.
        for completion in (block + "\n" + block,
                           block + "\n" + FENCE + "python\n" + CODE + "\n" + FENCE):
            self.assertNotEqual(source_from_completion(completion), CODE)

    def test_existing_first_python_or_py_answer_wins_before_later_python3(self):
        for tag in ("python", "py"):
            completion = FENCE + tag + "\n" + CODE + "\n" + FENCE + "\n" + FENCE + "python3\ndef zero():\n    return 1\n" + FENCE
            self.assertEqual(source_from_completion(completion), CODE)

    def test_valid_raw_program_keeps_markdown_fence_text_inside_strings(self):
        for tag in ("python3", "python", "py"):
            source = 'documentation = """\n' + FENCE + tag + '\nnot program text\n' + FENCE + '\n"""\n' + CODE
            ast.parse(source)
            self.assertEqual(source_from_completion(source), source)

    def test_multiple_orphan_closers_do_not_recover_a_function(self):
        completion = CODE + "\n" + FENCE + "\n" + FENCE
        source = source_from_completion(completion)
        self.assertNotEqual(source, CODE)
        try:
            has_program = bool(ast.parse(source).body)
        except SyntaxError:
            has_program = False
        self.assertFalse(has_program)

    def test_resource_and_type_bounds_are_unchanged(self):
        with self.assertRaises(ResourceLimit):
            source_from_completion("x" * (MAX_SOURCE + 1))
        for value in (None, 1, b"code"):
            with self.assertRaises(ValueError):
                source_from_completion(value)

    def test_no_host_eval_or_exec_and_no_semantic_repair(self):
        # ast.parse is permitted; no candidate is evaluated by host Python.
        with patch("builtins.eval", side_effect=AssertionError("host eval forbidden")), \
                patch("builtins.exec", side_effect=AssertionError("host exec forbidden")):
            self.assertEqual(source_from_completion(CODE + "\n" + FENCE), CODE)
            self.assertEqual(source_from_completion(FENCE + "python3\n" + CODE + "\n" + FENCE), CODE)
        wrong = "def zero():\n    return 1"
        extracted = source_from_completion(wrong + "\n" + FENCE)
        self.assertEqual(extracted, wrong)
        not_executed = "raise AssertionError('candidate was executed')"
        self.assertEqual(source_from_completion(not_executed + "\n" + FENCE), not_executed)

    @unittest.skipUnless(os.environ.get("ORRERY_WASI_RUNTIME"), "requires pinned local CPython WASI runtime")
    def test_functional_checks_execute_only_inside_cpython_wasi(self):
        from orrery.wasm_python_eval import WasmPythonJudge
        judge = WasmPythonJudge(Path(os.environ["ORRERY_WASI_RUNTIME"]))
        try:
            tests = ["assert zero() == 0"]
            for completion in (FENCE + "python3\n" + CODE + "\n" + FENCE, CODE + "\n" + FENCE):
                self.assertTrue(judge.check(source_from_completion(completion), tests)["passed"])
            wrong = "def zero():\n    return 1\n" + FENCE
            self.assertFalse(judge.check(source_from_completion(wrong), tests)["passed"])
        finally:
            judge.close()


if __name__ == "__main__":
    unittest.main()
