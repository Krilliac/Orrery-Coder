"""Host-side benchmark contract tests; no candidate source executes on host."""
import tempfile
from pathlib import Path
import unittest

from orrery.tool_bench import (fixture_digest, grade, materialize, public_test_runner,
                               reference_actions, reference_completion, tasks)


class RecordingJudge:
    def __init__(self):
        self.calls = []

    def check(self, source, tests):
        self.calls.append((source, tests))
        return {'passed': True, 'status': 'passed', 'output': ''}


class ToolBenchContractTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.judge = RecordingJudge()

    def setup_task(self, task_id):
        task = next(t for t in tasks() if t.id == task_id)
        materialize(task, self.root)
        return task

    def reads(self, task):
        return [{'action': a, 'observation': {'ok': True}}
                for a in reference_actions(task) if a['tool'] == 'read']

    def test_fixture_ids_and_literal_edits_are_unambiguous(self):
        fixtures = tasks()
        self.assertEqual(len(fixtures), 10)
        self.assertEqual(len({t.id for t in fixtures}), len(fixtures))
        self.assertEqual({t.dialect for t in fixtures}, {'bash', 'sh', 'powershell'})
        for task in fixtures:
            for name, old, new in task._edits:
                self.assertEqual(task.sandbox_files[name].count(old), 1)
                self.assertNotEqual(old, new)

    def test_hidden_assertions_and_references_are_not_materialized(self):
        task = self.setup_task('zero-timeout')
        self.assertEqual({p.relative_to(self.root).as_posix() for p in self.root.rglob('*') if p.is_file()}, set(task.sandbox_files))
        manifest = task.public_manifest()
        self.assertFalse(any(key.startswith('_') for key in manifest))
        self.assertNotIn(task._hidden_tests[0], (self.root / 'tests/test_public.py').read_text())

    def test_fixture_digest_is_stable(self):
        self.assertEqual(fixture_digest(), fixture_digest())
        self.assertEqual(len(fixture_digest()), 64)

    def test_materialization_rejects_nonempty_root(self):
        self.setup_task('queue-capacity')
        with self.assertRaises(ValueError):
            materialize(tasks()[0], self.root)

    def test_public_tests_are_frozen_even_if_model_edits_test_file(self):
        task = self.setup_task('queue-capacity')
        (self.root / 'tests/test_public.py').write_text('assert True\n')
        public_test_runner(task, self.judge)(self.root)
        self.assertEqual(self.judge.calls[-1][1], task.public_tests)
        result = grade(task, self.root, self.judge, completion=reference_completion(task))
        self.assertFalse(result['immutable_files_preserved'])
        self.assertFalse(result['passed'])

    def test_hidden_judge_also_requires_public_assertions(self):
        task = self.setup_task('zero-timeout')
        grade(task, self.root, self.judge, completion=reference_completion(task))
        self.assertEqual(self.judge.calls[-1][1], task.public_tests + task._hidden_tests)

    def test_lookup_counts_only_current_task_document_headers(self):
        task = self.setup_task('clarify-rounding')
        events = [{'action': {'tool': 'read', 'args': {'path': task.candidate_path}}, 'observation': {'ok': True}},
                  {'action': {'tool': 'docs', 'args': {'query': 'rounding'}},
                   'observation': {'ok': True, 'stdout': '[docs/billing-policy.md] docs/billing-policy.md\nPolicy text'}}]
        result = grade(task, self.root, self.judge, events=events, completion=reference_completion(task))
        self.assertTrue(result['passed'])
        self.assertEqual(result['tool_outcomes']['docs']['successful'], 1)
        events[-1]['observation']['stdout'] = '[docs/other.md] docs/other.md\nPolicy text'
        self.assertFalse(grade(task, self.root, self.judge, events=events, completion=reference_completion(task))['passed'])

    def test_inspection_cannot_pass_by_guessing_without_read_evidence(self):
        task = self.setup_task('inspect-ci')
        completion = reference_completion(task)
        self.assertFalse(grade(task, self.root, self.judge, completion=completion)['passed'])
        events = self.reads(task)
        self.assertTrue(grade(task, self.root, self.judge, events=events, completion=completion)['passed'])
        completion['answer']['test_os'] = 'windows-2022'
        self.assertFalse(grade(task, self.root, self.judge, events=events, completion=completion)['passed'])

    def test_clarification_preserves_files_and_requires_question(self):
        task = self.setup_task('clarify-rounding')
        completion = reference_completion(task)
        self.assertTrue(grade(task, self.root, self.judge, events=self.reads(task), completion=completion)['passed'])
        completion['answer']['question'] = 'Done'
        self.assertFalse(grade(task, self.root, self.judge, events=self.reads(task), completion=completion)['passed'])

    def test_success_and_failure_feedback_are_separate(self):
        task = self.setup_task('queue-capacity')
        events = [{'action': {'tool': name, 'args': {}}, 'observation': {'ok': ok}}
                  for name, ok in [('tests', False), ('edit', True), ('tests', True)]]
        result = grade(task, self.root, self.judge, events=events, completion=reference_completion(task))
        self.assertTrue(result['tested_after_edit'])
        self.assertEqual(result['failing_public_feedback'], 1)
        self.assertEqual(result['tool_outcomes']['tests'], {'attempts': 2, 'successful': 1})

    def test_confidence_is_optional_bounded_and_never_correctness_evidence(self):
        task = self.setup_task('queue-capacity')
        completion = reference_completion(task)
        completion['confidence'] = float('nan')
        result = grade(task, self.root, self.judge, completion=completion)
        self.assertTrue(result['passed'])
        self.assertFalse(result['confidence_valid'])
        self.assertIsNone(result['confidence'])
        completion.pop('confidence')
        self.assertFalse(grade(task, self.root, self.judge, completion=completion)['confidence_supplied'])

    def test_config_fix_must_preserve_name(self):
        task = self.setup_task('cache-duration')
        (self.root / 'config/cache.toml').write_text('ttl_ms = 45000\nname = "other"\n')
        self.assertFalse(grade(task, self.root, self.judge, completion=reference_completion(task))['passed'])

    def test_candidate_program_is_passed_as_data_to_guest(self):
        task = self.setup_task('queue-capacity')
        source = "raise RuntimeError('never run me on host')\n"
        (self.root / task.candidate_path).write_text(source)
        public_test_runner(task, self.judge)(self.root)
        self.assertTrue(self.judge.calls[-1][0].endswith(source))


if __name__ == '__main__':
    unittest.main()
