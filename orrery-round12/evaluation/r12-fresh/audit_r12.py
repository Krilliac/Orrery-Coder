"""Model-free independent audit of Round-12 fresh QA, single-edit coding, and multi-turn episodes."""
import argparse
import importlib.util
from pathlib import Path
import tempfile

spec = importlib.util.spec_from_file_location('r12_frozen_evaluator', Path(__file__).with_name('evaluate_r12.py'))
evaluation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluation)
HERE, read, rows, write, sha = (evaluation.HERE, evaluation.read, evaluation.rows, evaluation.write, evaluation.sha)
WASM_RUNTIME = evaluation.WASM_RUNTIME

from orrery.coder_references import ReferenceLibrary
from orrery.eval_coder import source_from_completion
from orrery.tool_protocol import parse_action
from orrery.visible_test_feedback import concise_feedback, explain_failures
from orrery.wasm_python_eval import WasmPythonJudge
from orrery.workspace_tools import WorkspaceTools


def audit(directory):
    evaluation.verify_freeze()
    directory = Path(directory)
    original = read(directory / 'RESULT.json')
    if (original['question_receipt_sha256'] != sha(directory / 'questions.json')
            or original['coding_receipt_sha256'] != sha(directory / 'coding.json')
            or original['multiturn_receipt_sha256'] != sha(directory / 'multiturn.json')
            or original['synthesis_receipt_sha256'] != sha(directory / 'synthesis.json')):
        raise ValueError('Evaluation receipt identity mismatch')

    # 1. Replay QA
    expected = {case['id']: case for case in rows(HERE / 'final/questions.jsonl')}
    observed = read(directory / 'questions.json')['results']
    assert len(observed) == len(expected) and {row['id'] for row in observed} == set(expected)
    counters = {
        'grounded_correct': 0, 'answer_correct': 0, 'model_docs_calls': 0,
        'researched_abstentions': 0, 'absent_false_answers': 0, 'direct_without_lookup': 0,
    }
    for result in observed:
        case = expected[result['id']]
        actions = []
        supported = []
        with evaluation.Library(case['scope']) as lib:
            for event in result['episode']['events']:
                try:
                    action = parse_action(event['raw'])
                except ValueError:
                    assert 'action' not in event
                    continue
                assert action == event['action']
                actions.append(action)
                if action['tool'] == 'docs':
                    counters['model_docs_calls'] += 1
                    replay = lib.lookup(action['args'])
                    receipt = event['observation']
                    assert replay['ok'] == receipt['ok'] and replay['status'] == receipt['status']
                    if replay['ok']:
                        assert replay['knowledge']['fact_id'] == receipt['knowledge']['fact_id']
                        assert replay['knowledge']['source_sha256'] == receipt['knowledge']['source_sha256']
                        assert replay['knowledge']['answer'] == receipt['knowledge']['answer']
                    supported.append(replay)
        finals = [a['args'] for a in actions if a['tool'] == 'final']
        final = finals[-1] if finals else {}
        answer = final.get('answer', '')
        correct = evaluation.canonical(answer) == evaluation.canonical(case['answer'])
        grounded = any(r['ok'] and r.get('knowledge', {}).get('fact_id') == case.get('fact_id') for r in supported)
        counters['answer_correct'] += correct
        counters['grounded_correct'] += correct and grounded
        counters['researched_abstentions'] += (
            case['kind'] == 'absent' and correct and final.get('status') == 'blocked'
            and final.get('confidence') == 'low' and any(not r['ok'] for r in supported)
        )
        counters['absent_false_answers'] += case['kind'] == 'absent' and bool(answer) and evaluation.canonical(answer) != 'unknown'
        counters['direct_without_lookup'] += case['kind'] == 'direct' and correct and not supported
    assert all(value == original['fresh_qa'][key] for key, value in counters.items())

    # 2. Replay Single-Edit + Multi-Turn in pinned WASI
    coding_cases = {case['id']: case for case in rows(HERE / 'final/coding.jsonl')}
    coding_results = read(directory / 'coding.json')['results']
    assert len(coding_results) == len(coding_cases) and {r['id'] for r in coding_results} == set(coding_cases)
    code = {'functional_repairs': 0, 'working_preserved': 0, 'working_completed': 0}

    mt_cases = {case['id']: case for case in rows(HERE / 'final/multiturn.jsonl')}
    mt_results = read(directory / 'multiturn.json')['results']
    assert len(mt_results) == len(mt_cases) and {r['id'] for r in mt_results} == set(mt_cases)
    mt = {
        'cases': len(mt_cases),
        'functional_repairs': 0,
        'strict_workflow_repairs': 0,
        'read_before_edit': 0,
        'failed_test_observed': 0,
        'edit_applied': 0,
        'tested_after_edit_passed': 0,
        'final_completed': 0,
        'immutable_preserved': 0,
        'total_turns': 0,
    }

    synth_cases = {case['id']: case for case in rows(HERE / 'final/synthesis.jsonl')}
    synth_results = read(directory / 'synthesis.json')['results']
    assert len(synth_results) == len(synth_cases) and {r['id'] for r in synth_results} == set(synth_cases)
    synth = {'cases': len(synth_cases), 'passed': 0, 'json_envelope_leaks': 0}

    judge = WasmPythonJudge(WASM_RUNTIME, seconds=1, fuel=3_000_000_000, memory_mib=192, output_bytes=1400)
    try:
        with tempfile.TemporaryDirectory(dir=HERE, prefix='audit-') as temporary:
            for index, result in enumerate(coding_results):
                case = coding_cases[result['id']]
                root = Path(temporary) / ('se-' + str(index))
                root.mkdir()
                target = root / case['path']
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(case['source'].encode('utf8'))
                tools = WorkspaceTools(root, allowed_files=[case['path']])
                try:
                    action = parse_action(result['raw'])
                except ValueError:
                    action = None
                assert action == result['action']
                applied = False
                if action and action['tool'] == 'edit':
                    applied = tools.run(action)['ok']
                source = target.read_text(encoding='utf8')
                assert source == result['final_source'] and applied == result['applied']
                passed = judge.check(source, case['tests'] + case['extra_tests'])['passed']
                assert passed == result['execution']['passed']
                changed = source != case['source']
                code['functional_repairs'] += case['kind'] == 'repair' and applied and changed and passed
                code['working_preserved'] += case['kind'] == 'working' and not changed and passed
                code['working_completed'] += (
                    case['kind'] == 'working' and not changed and passed
                    and action is not None and action['tool'] == 'final'
                    and action['args'].get('status', 'complete') == 'complete'
                )

            for index, result in enumerate(mt_results):
                case = mt_cases[result['id']]
                root = Path(temporary) / ('mt-' + str(index))
                root.mkdir()
                target = root / case['path']
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(case['source'].encode('utf8'))
                public_file = root / 'tests/test_public.py'
                public_file.parent.mkdir(parents=True, exist_ok=True)
                public_file.write_bytes(case['test_file'].encode('utf8'))
                allowed_files = [case['path'], 'tests/test_public.py']

                def mt_runner(workspace, _case=case):
                    src = (workspace / _case['path']).read_text(encoding='utf8')
                    res = judge.check(src, _case['tests'])
                    stdout = 'CPython WASI public tests: ' + res['status'] + '\n' + (res.get('output') or res.get('detail') or '')
                    if not res.get('passed'):
                        diag = concise_feedback(explain_failures(judge, src, _case['tests']))
                        if diag:
                            stdout += diag
                    return {'returncode': 0 if res.get('passed') else 1, 'stdout': stdout, 'stderr': ''}

                tools = WorkspaceTools(root, allowed_files=allowed_files, test_runner=mt_runner)
                lib = ReferenceLibrary.for_workspace(root, allowed_files)
                replayed_events = []
                for event in result['episode']['events']:
                    mt['total_turns'] += 1
                    try:
                        action = parse_action(event['raw'])
                    except ValueError:
                        assert 'action' not in event
                        continue
                    assert action == event['action']
                    if action['tool'] == 'final':
                        replayed_events.append({'action': action, 'observation': {}})
                        break
                    if action['tool'] == 'docs':
                        replay = lib.lookup(action['args'])
                    else:
                        replay = tools.run(action)
                    recorded = event['observation']
                    assert replay['ok'] == recorded['ok'] and replay['returncode'] == recorded['returncode']
                    replayed_events.append({'action': action, 'observation': replay})
                source = target.read_text(encoding='utf8')
                assert source == result['final_source']
                immutable_preserved = public_file.read_text(encoding='utf8') == case['test_file']
                assert immutable_preserved == result['immutable_preserved']
                passed = judge.check(source, case['tests'] + case['extra_tests'])['passed']
                assert passed == result['execution']['passed']
                changed = source != case['source']
                telemetry = evaluation._multiturn_telemetry(replayed_events, case['path'])
                finals = [e['action']['args'] for e in replayed_events if e['action']['tool'] == 'final']
                final_completed = bool(finals and finals[-1].get('status', 'complete') == 'complete')
                functional = bool(telemetry['edit_applied'] and changed and immutable_preserved and passed)
                strict = bool(
                    functional and telemetry['read_before_edit']
                    and telemetry['failed_test_observed'] and telemetry['tested_after_edit_passed'] and final_completed
                )
                mt['read_before_edit'] += telemetry['read_before_edit']
                mt['failed_test_observed'] += telemetry['failed_test_observed']
                mt['edit_applied'] += telemetry['edit_applied']
                mt['tested_after_edit_passed'] += telemetry['tested_after_edit_passed']
                mt['final_completed'] += final_completed
                mt['immutable_preserved'] += immutable_preserved
                mt['functional_repairs'] += functional
                mt['strict_workflow_repairs'] += strict

            for result in synth_results:
                case = synth_cases[result['id']]
                raw = result['raw']
                json_leak = raw.lstrip().startswith('{')
                assert json_leak == result['json_envelope_leak']
                try:
                    extracted = source_from_completion(raw)
                except ValueError:
                    extracted = ''
                assert extracted == result['extracted_source']
                passed = bool(extracted.strip()) and bool(judge.check(extracted, case['tests'] + case['extra_tests'])['passed'])
                assert passed == result['passed']
                synth['passed'] += int(passed)
                synth['json_envelope_leaks'] += int(json_leak)
    finally:
        judge.close()

    synth['pass_at_1'] = synth['passed'] / synth['cases'] if synth['cases'] else 0.0
    assert all(value == original['fresh_coding'][key] for key, value in code.items())
    assert all(value == original['fresh_multiturn'][key] for key, value in mt.items())
    assert all(value == original['fresh_synthesis'][key] for key, value in synth.items())
    receipt = {
        'result_sha256': sha(directory / 'RESULT.json'),
        'cpu_only': True,
        'model_loaded': False,
        'raw_model_actions_reparsed': True,
        'live_source_receipts_replayed': True,
        'literal_edits_reapplied': True,
        'multiturn_episodes_replayed': True,
        'synthesis_reexecuted_in_pinned_wasi': True,
        'coding_executed_in_pinned_wasi': True,
        'qa': counters,
        'coding': code,
        'multiturn': mt,
        'synthesis': synth,
        'evaluation_freeze_sha256': sha(HERE / 'FROZEN.json'),
    }
    write(directory / 'AUDIT.json', receipt)
    return receipt


if __name__ == '__main__':
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.directory)))
