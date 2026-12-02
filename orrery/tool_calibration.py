"""Fit frozen confidence frequencies on complete local-model DEVELOPMENT runs.

These estimates describe synthetic development coding tasks. They are not
validated probabilities for a user's repository. Final/holdout runs may be
scored, never fitted. No models are loaded and no candidate code executes here.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from orrery.tool_protocol import CONFIDENCE, parse_action

SCHEMA = "orrery-tool-confidence-laplace-v1"
DEV_SUITE = "original-development-workspaces-v1"
HOLDOUT_SUITE = "independent-workspace-tools"


def _hash(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode('utf-8')).hexdigest()


def _json(path):
    path = Path(path)
    if not path.is_file() or path.stat().st_size > 16 * 1024 * 1024:
        raise ValueError('Expected a bounded local JSON artifact')
    def reject(value):
        raise ValueError('Nonfinite JSON number')
    with path.open(encoding='utf-8') as stream:
        value = json.load(stream, parse_constant=reject)
    if not isinstance(value, dict):
        raise ValueError('Expected a JSON object')
    return value


def model_identity(model, model_id):
    """Use the development producer's streamed artifact identity, plus extras.

    The extras freeze optional generation/tokenizer/shard selection files that
    the original producer's weight identity does not include. Paths are omitted
    from the fingerprint so moving identical files preserves their identity.
    """
    from orrery.tool_learning import local_model_identity
    identity = local_model_identity(Path(model), model_id)
    artifacts = dict(identity['artifacts'])
    root = Path(model)
    for path in sorted(root.iterdir()):
        if path.is_file() and (path.name in ('generation_config.json', 'special_tokens_map.json', 'added_tokens.json')
                               or path.name.endswith('.index.json')):
            artifacts[path.name] = {'bytes': path.stat().st_size, 'sha256': _hash(path)}
    return {**identity, 'calibration_artifacts': artifacts,
            'artifact_sha256': _digest(artifacts)}


def _same_model(left, right):
    return (_same_artifacts(left, right)
            and left.get('model_id') == right.get('model_id'))


def _same_artifacts(left, right):
    return (isinstance(left, dict) and isinstance(right, dict)
            and left.get('kind') == right.get('kind') == 'local-model'
            and left.get('identity_sha256') == right.get('identity_sha256')
            and left.get('artifacts') == right.get('artifacts'))


def _development_fixture(episodes):
    from orrery.tool_development import choose_development, development_oracle_cases
    from orrery.prepare_tool_dialogues import digest
    scenarios = choose_development(episodes)
    fixtures = [{'id': item.identifier, 'family': item.family, 'files': item.files(),
                 'oracle_cases': development_oracle_cases(item)} for item in scenarios]
    return digest(fixtures), [item.identifier for item in scenarios]


def _probability(value):
    return type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1


def _band(value):
    if not _probability(value):
        return None
    return next((name for name, probability in CONFIDENCE.items() if value == probability), None)


def _source_record(record, identity):
    if (record.get('suite') != DEV_SUITE or record.get('split') != 'development_only'
            or record.get('actor_kind') != 'local-model'
            or record.get('eligible_for_training') is not False
            or not _same_model(record.get('model_identity'), identity)):
        raise ValueError('Calibration requires genuine local-model development-only provenance')


def fit_calibrator(summary_path, model):
    """Validate producer manifests and all outcome hashes, then count successes."""
    summary_path = Path(summary_path).resolve()
    summary = _json(summary_path)
    harness_mode = summary.get('harness_mode', 'unassisted')
    if harness_mode not in ('unassisted', 'recover-literal-edits-v1'):
        raise ValueError('Unknown development harness mode')
    declared = summary.get('model_identity', {})
    model_id = declared.get('model_id')
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError('Development run must identify its model')
    identity = model_identity(model, model_id)
    _source_record(summary, identity)
    requested = summary.get('requested_episodes')
    if (type(requested) is not int or requested < 1
            or summary.get('graded_episodes') != requested
            or summary.get('outcome_files') != requested
            or summary.get('stopped_for_infrastructure') is not False
            or summary.get('training_exports') is not False):
        raise ValueError('Calibration requires a complete development run without infrastructure failures')
    run_path = summary_path.parent / 'run.json'
    if summary.get('run_sha256') != _hash(run_path):
        raise ValueError('Development run manifest checksum mismatch')
    run = _json(run_path)
    if run.get('harness_mode', 'unassisted') != harness_mode:
        raise ValueError('Development harness mode differs between manifest and summary')
    _source_record(run, identity)
    fixture, task_ids = _development_fixture(requested)
    if (summary.get('fixture_sha256') != fixture or run.get('fixture_sha256') != fixture
            or run.get('episodes') != requested or run.get('tasks') != task_ids
            or run.get('training_exports') is not False or run.get('final_benchmark_access') is not False):
        raise ValueError('Development fixture version or task manifest mismatch')
    hashes = summary.get('outcome_sha256')
    if not isinstance(hashes, dict) or set(hashes) != {name + '.json' for name in task_ids}:
        raise ValueError('Development outcomes must exactly match the complete task manifest')
    counts, successes = Counter(), Counter()
    for identifier in task_ids:
        name = identifier + '.json'
        path = summary_path.parent / name
        if hashes[name] != _hash(path):
            raise ValueError('Development outcome checksum mismatch')
        outcome = _json(path)
        if outcome.get('harness_mode', 'unassisted') != harness_mode:
            raise ValueError('Development outcome harness mode mismatch')
        _source_record(outcome, identity)
        episode, grade = outcome.get('episode', {}), outcome.get('grade', {})
        if (outcome.get('id') != identifier or 'infrastructure_error' in outcome
                or not isinstance(episode, dict) or not isinstance(grade, dict)
                or str(episode.get('stop', '')).startswith('generation_error:')
                or type(grade.get('passed')) is not bool):
            raise ValueError('Development outcomes need complete objective grades')
        completion = episode.get('completion') or {}
        confidence = grade.get('confidence')
        if not isinstance(completion, dict) or completion.get('confidence') != confidence:
            raise ValueError('Confidence must match the recorded model completion')
        events = episode.get('events')
        if not isinstance(events, list) or not events:
            raise ValueError('Development outcomes need recorded model actions and tool receipts')
        selected = 0
        assisted = 0
        for event_index, event in enumerate(events):
            if not isinstance(event, dict) or not isinstance(event.get('raw'), str):
                raise ValueError('Missing recorded model action')
            if 'action' not in event:
                if 'error' not in event:
                    raise ValueError('Unparsed model output needs a recorded error')
                continue
            if event.get('action_origin') == 'assisted_literal_edit':
                from orrery.tool_edit_recovery import recover_literal_edit
                recovery = event.get('edit_recovery', {})
                if harness_mode != 'recover-literal-edits-v1' or assisted:
                    raise ValueError('Unexpected or repeated assisted edit')
                rebuilt = recover_literal_edit(event['raw'], event.get('error', ''), episode.get('request'),
                                               events[:event_index], lambda messages: recovery.get('generation'))
                if rebuilt.get('action') != event['action'] or rebuilt.get('action') is None:
                    raise ValueError('Assisted edit does not match its observed evidence and code proposal')
                action = rebuilt['action']
                assisted += 1
            else:
                action = parse_action(event['raw'])
                selected += 1
            if action != event['action']:
                raise ValueError('Recorded action differs from model output')
            if action['tool'] != 'final':
                receipt = event.get('observation')
                if not isinstance(receipt, dict) or receipt.get('tool') != action['tool']:
                    raise ValueError('Missing actual tool receipt')
        if episode.get('model_selected_actions') != selected:
            raise ValueError('Development action count mismatch')
        if confidence is not None:
            final = events[-1].get('action', {})
            if (episode.get('stop') != 'model_final' or final.get('tool') != 'final'
                    or CONFIDENCE.get(final.get('args', {}).get('confidence')) != confidence):
                raise ValueError('Forecast needs a recorded model final action')
        band = _band(confidence)
        if confidence is not None and band is None:
            raise ValueError('Unknown development confidence band')
        if band is not None:
            counts[band] += 1
            successes[band] += int(grade['passed'])
    bins = summary.get('calibration', {}).get('bins')
    if not isinstance(bins, list) or len(bins) != len(CONFIDENCE):
        raise ValueError('Missing development confidence bins')
    by_label = {item.get('label'): item for item in bins if isinstance(item, dict)}
    if set(by_label) != set(CONFIDENCE):
        raise ValueError('Invalid development confidence bins')
    for label, raw in CONFIDENCE.items():
        item = by_label[label]
        rate = successes[label] / counts[label] if counts[label] else None
        if item.get('probability') != raw or item.get('count') != counts[label] or item.get('success_rate') != rate:
            raise ValueError('Summary confidence bins disagree with objective outcomes')
    if summary.get('confidence_coverage') != sum(counts.values()):
        raise ValueError('Development confidence coverage mismatch')
    return {'schema': SCHEMA, 'method': 'Laplace smoothing: (successes + 1) / (n + 2)',
            'fit_status': 'fitted' if sum(counts.values()) else 'no_observed_forecasts',
            'model_identity': identity,
            'source': {'suite': DEV_SUITE, 'split': 'development_only', 'episodes': requested,
                       'harness_mode': harness_mode,
                       'fixture_sha256': fixture, 'summary_sha256': _hash(summary_path),
                       'run_sha256': _hash(run_path), 'summary_path': str(summary_path)},
            'scope': 'Synthetic development coding-task correctness only; user-workspace accuracy is unvalidated.',
            'bands': {label: {'raw_probability': raw, 'n': counts[label], 'successes': successes[label],
                              'probability': (successes[label] + 1) / (counts[label] + 2) if counts[label] else None}
                      for label, raw in CONFIDENCE.items()}}


def load_calibrator(path, model, model_id=None, *, harness_mode='unassisted'):
    frozen = _json(path)
    if harness_mode not in ('unassisted', 'recover-literal-edits-v1') or frozen.get('source', {}).get('harness_mode', 'unassisted') != harness_mode:
        raise ValueError('Calibrator harness mode does not match this session; older calibrators are unassisted')
    declared = frozen.get('model_identity', {})
    identifier = model_id if model_id is not None else declared.get('model_id')
    if not isinstance(identifier, str) or not identifier.strip():
        raise ValueError('Calibrator must identify its exact model')
    identity = model_identity(model, identifier)
    if (frozen.get('schema') != SCHEMA or not _same_artifacts(declared, identity)
            or declared.get('artifact_sha256') != identity['artifact_sha256']
            or declared.get('calibration_artifacts') != identity['calibration_artifacts']):
        raise ValueError('Calibrator does not match these exact model checkpoint artifacts')
    source = frozen.get('source', {})
    if source.get('suite') != DEV_SUITE or source.get('split') != 'development_only':
        raise ValueError('Calibrator must come only from development tasks')
    fixture, _ = _development_fixture(source.get('episodes'))
    if source.get('fixture_sha256') != fixture:
        raise ValueError('Calibrator development fixture version is stale or mismatched')
    bands = frozen.get('bands')
    if not isinstance(bands, dict) or set(bands) != set(CONFIDENCE):
        raise ValueError('Invalid frozen confidence bins')
    for label, raw in CONFIDENCE.items():
        item = bands[label]
        n, successes = item.get('n'), item.get('successes')
        if type(n) is not int or type(successes) is not int or not 0 <= successes <= n:
            raise ValueError('Invalid frozen bin counts')
        expected = (successes + 1) / (n + 2) if n else None
        if item.get('raw_probability') != raw or item.get('probability') != expected:
            raise ValueError('Frozen bin is not the stated Laplace estimate')
    expected_status = 'fitted' if sum(item['n'] for item in bands.values()) else 'no_observed_forecasts'
    if frozen.get('fit_status') != expected_status:
        raise ValueError('Frozen calibration status disagrees with its observed counts')
    # Labels are display aliases. Verified bytes, not a directory's nickname,
    # establish checkpoint identity; retain both labels in application reports.
    return {**frozen, 'applied_model_identity': identity,
            'model_aliases': list(dict.fromkeys((declared['model_id'], identity['model_id'])))}


def confidence_report(raw, calibrator=None):
    label = _band(raw)
    item = calibrator['bands'][label] if calibrator is not None and label is not None else {}
    probability = item.get('probability')
    return {'raw_probability': float(raw) if _probability(raw) else None,
            'calibrated_probability': probability, 'development_n': item.get('n', 0),
            'development_successes': item.get('successes', 0),
            'status': ('calibrated' if probability is not None else 'unobserved_band' if calibrator is not None and label is not None
                       else 'not_supplied' if calibrator is None else 'missing_confidence'),
            'development_source': calibrator['source'] if calibrator is not None else None,
            'model_aliases': (calibrator.get('model_aliases', [calibrator['model_identity']['model_id']])
                              if calibrator is not None else []),
            'scope': calibrator['scope'] if calibrator is not None else 'Raw model confidence; no empirical calibration supplied.'}


def score_results(results, calibrator=None):
    raw_errors, calibrated_errors, paired_raw = [], [], []
    reports = []
    for result in results:
        grade = result['grade']
        if type(grade.get('passed')) is not bool:
            raise ValueError('Scores require objective boolean grades')
        report = confidence_report(grade.get('confidence'), calibrator)
        truth = float(grade['passed'])
        raw = report['raw_probability']
        calibrated = report['calibrated_probability']
        if raw is not None:
            raw_errors.append((raw - truth) ** 2)
        if calibrated is not None:
            calibrated_errors.append((calibrated - truth) ** 2)
            paired_raw.append((raw - truth) ** 2)
        reports.append({'id': result.get('id'), **report, 'passed': grade['passed']})
    average = lambda values: sum(values) / len(values) if values else None
    return {'tasks': len(reports), 'raw_coverage': len(raw_errors), 'calibrated_coverage': len(calibrated_errors),
            'raw_brier': average(raw_errors), 'calibrated_brier': average(calibrated_errors),
            'raw_brier_on_calibrated_coverage': average(paired_raw),
            'source': calibrator['source'] if calibrator is not None else None,
            'results': reports}


def score_holdout(summary_path, model, calibration_path):
    summary_path = Path(summary_path).resolve()
    summary = _json(summary_path)
    calibrator = load_calibrator(calibration_path, model, harness_mode=summary.get('harness_mode', 'unassisted'))
    if (summary.get('suite') != HOLDOUT_SUITE or summary.get('split') != 'evaluation_only'
            or summary.get('actor_kind') != 'local-model' or summary.get('eligible_for_training') is not False
            or not _same_artifacts(summary.get('model_identity'), calibrator['model_identity'])
            or summary.get('model_identity', {}).get('artifact_sha256') != calibrator['model_identity']['artifact_sha256']):
        raise ValueError('Scoring requires genuine holdout provenance for this exact model')
    results = summary.get('results')
    if not isinstance(results, list) or not results or summary.get('tasks') != len(results):
        raise ValueError('Incomplete holdout summary')
    aliases = list(dict.fromkeys((calibrator['model_identity']['model_id'], summary['model_identity']['model_id'])))
    calibrator = {**calibrator, 'model_aliases': aliases}
    return {'split': 'evaluation_only', 'fitted_on_holdout': False, 'harness_mode': summary.get('harness_mode', 'unassisted'),
            'holdout_summary_sha256': _hash(summary_path), 'holdout_fixture_sha256': summary.get('fixture_sha256'),
            'model_identity': calibrator['model_identity'], 'evaluated_model_identity': summary['model_identity'],
            'model_aliases': aliases,
            **score_results(results, calibrator)}


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('fit', 'score'):
        command = commands.add_parser(name)
        command.add_argument('--summary', type=Path, required=True)
        command.add_argument('--model', type=Path, required=True)
        command.add_argument('--out', type=Path, required=True)
        if name == 'score':
            command.add_argument('--calibration', type=Path, required=True)
    args = parser.parse_args()
    result = fit_calibrator(args.summary, args.model) if args.command == 'fit' else score_holdout(args.summary, args.model, args.calibration)
    _write(args.out, result)
    print(json.dumps({'command': args.command, 'output': str(args.out),
                      **({key: result[key] for key in ('raw_coverage', 'calibrated_coverage', 'raw_brier', 'calibrated_brier')}
                         if args.command == 'score' else {'fit_status': result['fit_status'], 'bands': result['bands']})}))


if __name__ == '__main__':
    main()
