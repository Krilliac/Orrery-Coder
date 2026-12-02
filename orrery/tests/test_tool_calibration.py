"""Calibration contract tests with tiny artificial artifacts, never model claims."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from orrery import tool_calibration as cal


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='calibration-contract-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.model = self.root / 'test-only-not-a-model'
        self.model.mkdir()
        for name, data in {'model.safetensors': b'artificial test bytes', 'config.json': b'{}',
                           'tokenizer.json': b'{}', 'tokenizer_config.json': b'{}',
                           'generation_config.json': b'{}'}.items():
            (self.model / name).write_bytes(data)
        self.identity = cal.model_identity(self.model, 'contract-test-only')
        self.dev = self.root / 'artificial-dev-manifest'
        self.dev.mkdir()
        fixture, identifiers = cal._development_fixture(3)
        common = {'suite': cal.DEV_SUITE, 'split': 'development_only', 'actor_kind': 'local-model',
                  'eligible_for_training': False, 'model_identity': self.identity}
        run = {**common, 'episodes': 3, 'tasks': identifiers, 'fixture_sha256': fixture,
               'training_exports': False, 'final_benchmark_access': False}
        self.write(self.dev / 'run.json', run)
        hashes = {}
        for identifier, probability, passed in zip(identifiers, (.9, .9, .25), (True, False, False)):
            band = next(label for label, value in cal.CONFIDENCE.items() if probability == value)
            final = {'tool': 'final', 'args': {'answer': 'Artificial calibration contract fixture.', 'confidence': band}}
            outcome = {**common, 'id': identifier,
                       'episode': {'stop': 'model_final', 'completion': {'confidence': probability},
                                   'model_selected_actions': 1,
                                   'events': [{'raw': json.dumps(final), 'action': final}]},
                       'grade': {'passed': passed, 'confidence': probability}}
            self.write(self.dev / (identifier + '.json'), outcome)
            hashes[identifier + '.json'] = cal._hash(self.dev / (identifier + '.json'))
        self.summary = {**common, 'fixture_sha256': fixture, 'requested_episodes': 3,
                        'graded_episodes': 3, 'outcome_files': 3, 'stopped_for_infrastructure': False,
                        'training_exports': False, 'run_sha256': cal._hash(self.dev / 'run.json'),
                        'outcome_sha256': hashes, 'confidence_coverage': 3,
                        'calibration': {'bins': [
                            {'label': 'low', 'probability': .25, 'count': 1, 'success_rate': 0.0},
                            {'label': 'medium', 'probability': .6, 'count': 0, 'success_rate': None},
                            {'label': 'high', 'probability': .9, 'count': 2, 'success_rate': .5}]}}
        self.summary_path = self.dev / 'summary.json'
        self.write(self.summary_path, self.summary)

    def write(self, path, value):
        path.write_text(json.dumps(value, allow_nan=False), encoding='utf-8')

    def freeze(self):
        fitted = cal.fit_calibrator(self.summary_path, self.model)
        path = self.root / 'calibration.json'
        self.write(path, fitted)
        return path, fitted

    def test_fit_smoothed_counts_and_withhold_unobserved_band(self):
        _, fitted = self.freeze()
        self.assertEqual(fitted['bands']['high']['probability'], .5)
        self.assertEqual(fitted['bands']['low']['probability'], 1 / 3)
        self.assertIsNone(fitted['bands']['medium']['probability'])
        forecast = cal.confidence_report(.9, fitted)
        self.assertEqual(forecast['raw_probability'], .9)
        self.assertEqual(forecast['calibrated_probability'], .5)
        self.assertEqual(forecast['development_n'], 2)
        self.assertEqual(forecast['development_source']['split'], 'development_only')
        self.assertIn('unvalidated', forecast['scope'])
        self.assertEqual(cal.confidence_report(.6, fitted)['status'], 'unobserved_band')

    def test_fit_refuses_non_development_and_injected_sources(self):
        for field, value in [('split', 'evaluation_only'), ('split', 'train'),
                             ('split', 'private_session'), ('actor_kind', 'injected-test'),
                             ('eligible_for_training', True)]:
            with self.subTest(field=field, value=value):
                self.write(self.summary_path, {**self.summary, field: value})
                with self.assertRaises(ValueError):
                    cal.fit_calibrator(self.summary_path, self.model)

    def test_fit_refuses_incomplete_or_infrastructure_stopped_runs(self):
        for field, value in [('graded_episodes', 2), ('outcome_files', 2), ('stopped_for_infrastructure', True)]:
            self.write(self.summary_path, {**self.summary, field: value})
            with self.assertRaises(ValueError):
                cal.fit_calibrator(self.summary_path, self.model)

    def test_fit_verifies_outcome_and_manifest_checksums(self):
        name = next(iter(self.summary['outcome_sha256']))
        path = self.dev / name
        original = path.read_bytes()
        path.write_bytes(original + b' ')
        with self.assertRaisesRegex(ValueError, 'outcome checksum'):
            cal.fit_calibrator(self.summary_path, self.model)
        path.write_bytes(original)
        (self.dev / 'run.json').write_bytes((self.dev / 'run.json').read_bytes() + b' ')
        with self.assertRaisesRegex(ValueError, 'manifest checksum'):
            cal.fit_calibrator(self.summary_path, self.model)

    def test_fit_reconstructs_summary_bins_from_outcomes(self):
        self.summary['calibration']['bins'][-1]['success_rate'] = 1.0
        self.write(self.summary_path, self.summary)
        with self.assertRaisesRegex(ValueError, 'bins disagree'):
            cal.fit_calibrator(self.summary_path, self.model)

    def test_checkpoint_weights_tokenizer_and_optional_config_are_bound(self):
        path, _ = self.freeze()
        for name in ('model.safetensors', 'tokenizer.json', 'generation_config.json'):
            artifact = self.model / name
            original = artifact.read_bytes()
            artifact.write_bytes(original + b' ')
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'exact model'):
                cal.load_calibrator(path, self.model)
            artifact.write_bytes(original)
        aliased = cal.load_calibrator(path, self.model, 'another-display-label')
        self.assertEqual(aliased['model_aliases'], ['contract-test-only', 'another-display-label'])

    def test_identical_artifacts_can_move_without_changing_identity(self):
        path, _ = self.freeze()
        moved = self.root / 'moved-model'
        shutil.copytree(self.model, moved)
        cal.load_calibrator(path, moved)

    def test_fixture_version_and_laplace_formula_are_validated(self):
        path, frozen = self.freeze()
        frozen['source']['fixture_sha256'] = '0' * 64
        self.write(path, frozen)
        with self.assertRaisesRegex(ValueError, 'fixture version'):
            cal.load_calibrator(path, self.model)
        frozen = cal.fit_calibrator(self.summary_path, self.model)
        frozen['bands']['high']['probability'] = .9
        self.write(path, frozen)
        with self.assertRaisesRegex(ValueError, 'Laplace'):
            cal.load_calibrator(path, self.model)

    def test_raw_and_calibrated_coverage_and_brier_use_correct_denominators(self):
        _, fitted = self.freeze()
        results = [{'id': 'a', 'grade': {'passed': True, 'confidence': .9}},
                   {'id': 'b', 'grade': {'passed': False, 'confidence': .6}},
                   {'id': 'c', 'grade': {'passed': False, 'confidence': .25}},
                   {'id': 'd', 'grade': {'passed': False, 'confidence': None}}]
        audit = cal.score_results(results, fitted)
        self.assertEqual(audit['raw_coverage'], 3)
        self.assertEqual(audit['calibrated_coverage'], 2)
        self.assertAlmostEqual(audit['raw_brier'], (.01 + .36 + .0625) / 3)
        self.assertAlmostEqual(audit['calibrated_brier'], (.25 + 1 / 9) / 2)
        self.assertAlmostEqual(audit['raw_brier_on_calibrated_coverage'], (.01 + .0625) / 2)

    def test_standalone_holdout_score_never_fits_and_requires_exact_provenance(self):
        path, fitted = self.freeze()
        holdout = self.root / 'holdout-summary.json'
        report = {'suite': cal.HOLDOUT_SUITE, 'split': 'evaluation_only', 'actor_kind': 'local-model',
                  'eligible_for_training': False, 'model_identity': self.identity, 'tasks': 1,
                  'fixture_sha256': '1' * 64,
                  'results': [{'id': 'held-out', 'grade': {'passed': True, 'confidence': .9}}]}
        self.write(holdout, report)
        original = path.read_bytes()
        score = cal.score_holdout(holdout, self.model, path)
        self.assertEqual(score['calibrated_brier'], .25)
        self.assertFalse(score['fitted_on_holdout'])
        self.assertEqual(path.read_bytes(), original)
        report['model_identity'] = {**self.identity, 'model_id': 'different'}
        self.write(holdout, report)
        aliased = cal.score_holdout(holdout, self.model, path)
        self.assertEqual(aliased['model_aliases'], ['contract-test-only', 'different'])
        report['model_identity']['artifact_sha256'] = '0' * 64
        self.write(holdout, report)
        with self.assertRaisesRegex(ValueError, 'exact model'):
            cal.score_holdout(holdout, self.model, path)

    def test_cli_without_calibration_retains_raw_scores_and_records_provenance(self):
        from orrery import tool_agent, tool_bench
        from orrery.tool_protocol import wire
        class FakeJudge:
            def check(self, source, tests):
                return {'passed': True, 'status': 'passed'}
            def close(self):
                pass
        actor = lambda messages: wire({'tool': 'final', 'args': {'answer': 'Artificial integration test.', 'confidence': 'high'}})
        output = self.root / 'mock-holdout'
        argv = ['tool_agent', '--model', str(self.model), '--model-id', 'contract-test-only',
                '--assets', str(self.root), '--out', str(output), '--device', 'cpu']
        with patch('sys.argv', argv), patch.object(tool_agent, 'make_actor', return_value=actor), \
                patch.object(tool_agent, 'open_judge', return_value=FakeJudge()), \
                patch.object(tool_bench, 'tasks', return_value=(tool_bench.tasks()[0],)), redirect_stdout(io.StringIO()):
            tool_agent.main()
        summary = cal._json(output / 'summary.json')
        self.assertEqual(summary['actor_kind'], 'local-model')
        self.assertEqual(summary['model_identity']['artifact_sha256'], self.identity['artifact_sha256'])
        self.assertEqual(summary['confidence_audit']['raw_coverage'], 1)
        self.assertEqual(summary['confidence_audit']['calibrated_coverage'], 0)

    def test_no_calibration_and_invalid_confidence_do_not_invent_estimates(self):
        self.assertEqual(cal.confidence_report(.9)['raw_probability'], .9)
        self.assertIsNone(cal.confidence_report(.9)['calibrated_probability'])
        for value in (True, float('nan'), float('inf'), -.1, 1.1, None):
            self.assertIsNone(cal.confidence_report(value)['raw_probability'])

    def test_holdout_cli_uses_frozen_calibration_without_changing_raw_confidence(self):
        from orrery import tool_agent, tool_bench
        from orrery.tool_protocol import wire
        class FakeJudge:
            def check(self, source, tests):
                return {'passed': True, 'status': 'passed'}
            def close(self):
                pass
        path, _ = self.freeze()
        actor = lambda messages: wire({'tool': 'final', 'args': {'answer': 'Artificial integration test.', 'confidence': 'high'}})
        output = self.root / 'mock-calibrated-holdout'
        argv = ['tool_agent', '--model', str(self.model), '--calibration', str(path),
                '--assets', str(self.root), '--out', str(output), '--device', 'cpu']
        with patch('sys.argv', argv), patch.object(tool_agent, 'make_actor', return_value=actor), \
                patch.object(tool_agent, 'open_judge', return_value=FakeJudge()), \
                patch.object(tool_bench, 'tasks', return_value=(tool_bench.tasks()[0],)), redirect_stdout(io.StringIO()):
            tool_agent.main()
        summary = cal._json(output / 'summary.json')
        self.assertEqual(summary['results'][0]['grade']['confidence'], .9)
        self.assertEqual(summary['confidence_audit']['calibrated_coverage'], 1)
        self.assertEqual(summary['confidence_audit']['results'][0]['development_n'], 2)
        self.assertEqual(cal.score_holdout(output / 'summary.json', self.model, path)['calibrated_coverage'], 1)

    def test_user_workspace_cli_scopes_development_estimate_and_retains_raw_forecast(self):
        from orrery import coder_workspace_session as session
        from orrery.tool_protocol import wire
        class FakeJudge:
            def check(self, source, tests):
                return {'passed': True, 'status': 'passed'}
            def close(self):
                pass
        path, _ = self.freeze()
        source = self.root / 'selected-project'
        source.mkdir()
        (source / 'entry.py').write_text('def value(): return 3\n', encoding='utf-8')
        request = self.root / 'request.json'
        self.write(request, {'goal': 'Inspect this artificial CLI test fixture.', 'files': ['entry.py'],
                             'python_entry': 'entry.py', 'tests': ['assert value()==3']})
        output = self.root / 'mock-user-session'
        actor = lambda messages: wire({'tool': 'final', 'args': {'answer': 'Artificial integration test.', 'confidence': 'high'}})
        argv = ['workspace_session', '--model', str(self.model), '--calibration', str(path),
                '--workspace', str(source), '--request', str(request), '--assets', str(self.root),
                '--out', str(output), '--device', 'cpu']
        with patch('sys.argv', argv), patch.object(session, 'make_actor', return_value=actor), \
                patch.object(session, 'open_judge', return_value=FakeJudge()), redirect_stdout(io.StringIO()):
            self.assertEqual(session.main(), 0)
        report = cal._json(output / 'session.json')
        self.assertEqual(report['split'], 'private_session')
        self.assertEqual(report['episode']['completion']['confidence'], .9)
        self.assertEqual(report['confidence_calibration']['calibrated_probability'], .5)
        self.assertIn('user-workspace accuracy is unvalidated', report['confidence_calibration']['scope'])

    def test_mismatched_checkpoint_is_rejected_before_model_loading(self):
        from orrery import tool_agent
        path, _ = self.freeze()
        (self.model / 'model.safetensors').write_bytes(b'changed artificial checkpoint')
        argv = ['tool_agent', '--model', str(self.model), '--calibration', str(path),
                '--assets', str(self.root), '--out', str(self.root / 'must-not-exist')]
        with patch('sys.argv', argv), patch.object(tool_agent, 'make_actor') as actor:
            with self.assertRaisesRegex(ValueError, 'exact model'):
                tool_agent.main()
            actor.assert_not_called()
        self.assertFalse((self.root / 'must-not-exist').exists())

    def test_complete_zero_forecast_run_emits_only_withheld_bands(self):
        for name in self.summary['outcome_sha256']:
            path = self.dev / name
            outcome = cal._json(path)
            action = {'tool': 'read', 'args': {'path': 'entry.py'}}
            outcome['episode'] = {'stop': 'action_budget', 'completion': None, 'model_selected_actions': 1,
                                  'events': [{'raw': json.dumps(action), 'action': action,
                                              'observation': {'tool': 'read', 'ok': True}}]}
            outcome['grade'] = {'passed': False, 'confidence': None}
            self.write(path, outcome)
            self.summary['outcome_sha256'][name] = cal._hash(path)
        for item in self.summary['calibration']['bins']:
            item.update(count=0, success_rate=None)
        self.summary['confidence_coverage'] = 0
        self.write(self.summary_path, self.summary)
        path, fitted = self.freeze()
        self.assertEqual(fitted['fit_status'], 'no_observed_forecasts')
        self.assertTrue(all(item['n'] == 0 and item['probability'] is None for item in fitted['bands'].values()))
        loaded = cal.load_calibrator(path, self.model)
        audit = cal.score_results([{'id': 'holdout', 'grade': {'passed': False, 'confidence': .9}}], loaded)
        self.assertEqual(audit['raw_coverage'], 1)
        self.assertEqual(audit['calibrated_coverage'], 0)
        self.assertIsNone(audit['calibrated_brier'])


if __name__ == '__main__':
    unittest.main()
