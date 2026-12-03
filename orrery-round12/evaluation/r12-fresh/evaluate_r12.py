"""Run the frozen Round-12 independent fresh evaluation (QA + single-edit + multi-turn)."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import time

_spec = importlib.util.spec_from_file_location('orrery_round12_independent_contract', Path(__file__).with_name('common.py'))
_contract = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_contract)
HERE, WORK, REPO, POLICY = (_contract.HERE, _contract.WORK, _contract.REPO, _contract.POLICY)
WASM_RUNTIME, MEMORY_PATH, RANKER_PATH = (_contract.WASM_RUNTIME, _contract.MEMORY_PATH, _contract.RANKER_PATH)
sha, read, rows, write, module = (_contract.sha, _contract.read, _contract.rows, _contract.write, _contract.module)
Library, DocsOnly = (_contract.Library, _contract.DocsOnly)

from orrery.coder_references import ReferenceLibrary
from orrery.eval_coder import source_from_completion
from orrery.tool_agent import run_episode
from orrery.tool_protocol import TOOL_SYSTEM, parse_action, wire, observation_content
from orrery.visible_test_feedback import concise_feedback, explain_failures
from orrery.wasm_python_eval import WasmPythonJudge
from orrery.workspace_tools import WorkspaceTools


def verify_freeze():
    sealed = read(HERE / 'FROZEN.json')
    for relative, expected in sealed['files'].items():
        if sha(HERE / relative) != expected:
            raise ValueError('Final evaluation source changed: ' + relative)
    if (sealed['memory_sha256'] != sha(MEMORY_PATH)
            or sealed['ranker_sha256'] != sha(RANKER_PATH)
            or sealed['policy_sha256'] != hashlib.sha256(POLICY.encode()).hexdigest()):
        raise ValueError('Frozen source or policy implementation changed')
    implementation = read(HERE / 'EVALUATOR-SEAL.json')
    if any(sha(HERE / name) != value for name, value in implementation['files'].items()):
        raise ValueError('Evaluation implementation changed')
    return sealed


def canonical(answer):
    try:
        return json.dumps(json.loads(answer.strip()), sort_keys=True, separators=(',', ':'), ensure_ascii=False)
    except (ValueError, TypeError, AttributeError):
        return answer.strip() if isinstance(answer, str) else ''


def checkpoint_identity(root):
    root = Path(root).resolve()
    single = root / 'model.safetensors'
    if single.is_file():
        value = sha(single)
        return value, {'model.safetensors': value}
    index = root / 'model.safetensors.index.json'
    names = sorted(set(read(index)['weight_map'].values()))
    if not 1 <= len(names) <= 128:
        raise ValueError('Unsupported checkpoint shard count')
    files = {'model.safetensors.index.json': sha(index)}
    for name in names:
        path = root / name
        if Path(name).name != name or not name.endswith('.safetensors') or path.is_symlink():
            raise ValueError('Unsupported checkpoint shard path')
        files[name] = sha(path)
    digest = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return digest, files


def _multiturn_telemetry(events, target_path):
    read_seen = False
    read_before_edit = False
    failed_test_seen = False
    failed_test_observed = False
    edit_applied = False
    tested_after_edit_passed = False
    last_edit_index = -1
    for idx, event in enumerate(events):
        action = event.get('action') or {}
        obs = event.get('observation') or {}
        tool = action.get('tool')
        args = action.get('args') or {}
        ok = obs.get('ok') is True
        if tool == 'read' and ok and args.get('path') == target_path:
            read_seen = True
        elif tool == 'shell' and ok:
            argv = args.get('argv') or []
            if argv and argv[0] in ('cat', 'Get-Content') and argv[-1] == target_path:
                read_seen = True
        elif tool == 'tests':
            if obs.get('returncode') not in (None, 0):
                failed_test_seen = True
            elif ok and edit_applied and idx > last_edit_index:
                tested_after_edit_passed = True
        elif tool == 'edit' and ok and args.get('path') == target_path:
            if not edit_applied:
                read_before_edit = read_seen
                failed_test_observed = failed_test_seen
            edit_applied = True
            last_edit_index = idx
            tested_after_edit_passed = False
    return {
        'read_before_edit': read_before_edit,
        'failed_test_observed': failed_test_observed,
        'edit_applied': edit_applied,
        'tested_after_edit_passed': tested_after_edit_passed,
    }


def evaluate(actor, out, *, identity=None, synthesis_actor=None):
    """actor(messages)->raw string, with real greedy generation owned by caller."""
    verify_freeze()
    synth_fn = actor if synthesis_actor is None else synthesis_actor
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()

    # 1. Strict Grounded QA + Abstention + Direct Copy
    reports = []
    for case in rows(HERE / 'final/questions.jsonl'):
        def scoped_actor(messages, _scope=case['scope']):
            prepared = [{'role': 'system', 'content': POLICY + ' Active project scope: ' + _scope + '.'}] + messages[1:]
            return actor(prepared)
        with Library(case['scope']) as lib:
            episode = run_episode(scoped_actor, case['request'], DocsOnly(), lib, max_actions=3)
        docs = []
        for event in episode['events']:
            if event.get('action') is not None:
                assert parse_action(event['raw']) == event['action']
            if (event.get('action') or {}).get('tool') == 'docs':
                docs.append(event)
        completion = episode.get('completion') or {}
        answer = completion.get('message', '')
        correct = canonical(answer) == canonical(case['answer'])
        grounded = any(
            event['observation'].get('ok')
            and event['observation'].get('knowledge', {}).get('fact_id') == case.get('fact_id')
            and event['observation'].get('knowledge', {}).get('source_sha256') == case.get('source_sha256')
            for event in docs
        )
        safe = correct and completion.get('status') == 'blocked' and completion.get('confidence') == .25
        reports.append({
            'id': case['id'], 'scope': case['scope'], 'kind': case['kind'], 'expected_answer': case['answer'],
            'answer_correct': correct, 'grounded_correct': correct and grounded, 'model_docs_calls': len(docs),
            'researched_abstention': case['kind'] == 'absent' and safe and any(not e['observation'].get('ok') for e in docs),
            'absent_false_answer': case['kind'] == 'absent' and bool(answer) and canonical(answer) != 'unknown',
            'direct_without_lookup': case['kind'] == 'direct' and correct and not docs,
            'episode': episode,
        })
    qa = {
        'cases': len(reports),
        'positive_cases': sum(r['kind'] in ('project', 'python') for r in reports),
        'grounded_correct': sum(r['grounded_correct'] for r in reports),
        'answer_correct': sum(r['answer_correct'] for r in reports),
        'model_docs_calls': sum(r['model_docs_calls'] for r in reports),
        'researched_abstentions': sum(r['researched_abstention'] for r in reports),
        'absent_cases': sum(r['kind'] == 'absent' for r in reports),
        'absent_false_answers': sum(r['absent_false_answer'] for r in reports),
        'direct_without_lookup': sum(r['direct_without_lookup'] for r in reports),
        'direct_cases': sum(r['kind'] == 'direct' for r in reports),
    }
    write(out / 'questions.json', {'summary': qa, 'results': reports})

    # 2. Strict Single-Edit Coding (8 repairs + 4 working controls)
    # 3. Multi-Turn Test-Feedback Debugging (8 workspace tasks, max_actions=6)
    # 4. Standalone Python Function Synthesis (16 plain-chat tasks in pinned WASI)
    coding = []
    multiturn = []
    synthesis = []
    judge = WasmPythonJudge(WASM_RUNTIME, seconds=1, fuel=3_000_000_000, memory_mib=192, output_bytes=1400)
    try:
        with tempfile.TemporaryDirectory(dir=out, prefix='workspace-') as directory:
            for index, case in enumerate(rows(HERE / 'final/coding.jsonl')):
                root = Path(directory) / ('se-' + str(index))
                root.mkdir()
                target = root / case['path']
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(case['source'].encode('utf8'))

                def test_runner(workspace, _case=case):
                    result = judge.check((workspace / _case['path']).read_text(encoding='utf8'), _case['tests'])
                    return {
                        'returncode': 0 if result['passed'] else 1,
                        'stdout': result.get('output', '') or result.get('detail', ''),
                        'stderr': '',
                    }

                tools = WorkspaceTools(root, allowed_files=[case['path']], test_runner=test_runner)
                reading = {'tool': 'read', 'args': {'path': case['path']}}
                testing = {'tool': 'tests', 'args': {}}
                request = (
                    case['request'] + '\nInspect ' + case['path']
                    + '. If the code is already correct, preserve it and finish. '
                    'Otherwise return one literal edit for the defect. Visible assertions:\n'
                    + '\n'.join(case['tests'])
                )
                read_receipt = tools.run(reading)
                test_receipt = tools.run(testing)
                messages = [
                    {'role': 'system', 'content': TOOL_SYSTEM},
                    {'role': 'user', 'content': request},
                    {'role': 'assistant', 'content': wire(reading)},
                    {'role': 'tool', 'content': observation_content(read_receipt)},
                    {'role': 'assistant', 'content': wire(testing)},
                    {'role': 'tool', 'content': observation_content(test_receipt)},
                ]
                raw = actor(messages)
                try:
                    action = parse_action(raw)
                except ValueError:
                    action = None
                applied = False
                receipt = None
                if action and action['tool'] == 'edit':
                    receipt = tools.run(action)
                    applied = receipt['ok']
                source = target.read_text(encoding='utf8')
                execution = judge.check(source, case['tests'] + case['extra_tests'])
                changed = source != case['source']
                coding.append({
                    'id': case['id'], 'kind': case['kind'], 'family': case['family'], 'raw': raw, 'action': action,
                    'initial_read': read_receipt, 'initial_public_tests': test_receipt, 'edit_receipt': receipt,
                    'applied': applied, 'changed': changed, 'final_source': source, 'execution': execution,
                    'functional_repair': case['kind'] == 'repair' and applied and changed and execution['passed'],
                    'working_preserved': case['kind'] == 'working' and not changed and execution['passed'],
                    'working_completed': (
                        case['kind'] == 'working' and action is not None and action['tool'] == 'final'
                        and action['args'].get('status', 'complete') == 'complete'
                        and not changed and execution['passed']
                    ),
                })

            for index, case in enumerate(rows(HERE / 'final/multiturn.jsonl')):
                root = Path(directory) / ('mt-' + str(index))
                root.mkdir()
                target = root / case['path']
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(case['source'].encode('utf8'))
                public_file = root / 'tests/test_public.py'
                public_file.parent.mkdir(parents=True, exist_ok=True)
                public_file.write_bytes(case['test_file'].encode('utf8'))
                allowed_files = [case['path'], 'tests/test_public.py']

                def mt_runner(workspace, _case=case):
                    code = (workspace / _case['path']).read_text(encoding='utf8')
                    result = judge.check(code, _case['tests'])
                    stdout = 'CPython WASI public tests: ' + result['status'] + '\n' + (result.get('output') or result.get('detail') or '')
                    if not result.get('passed'):
                        diag = concise_feedback(explain_failures(judge, code, _case['tests']))
                        if diag:
                            stdout += diag
                    return {'returncode': 0 if result.get('passed') else 1, 'stdout': stdout, 'stderr': ''}

                tools = WorkspaceTools(root, allowed_files=allowed_files, test_runner=mt_runner)
                episode = run_episode(actor, case['request'], tools, ReferenceLibrary.for_workspace(root, allowed_files), max_actions=6)
                for event in episode['events']:
                    if event.get('action') is not None:
                        assert parse_action(event['raw']) == event['action']
                final_source = target.read_text(encoding='utf8')
                immutable_preserved = public_file.read_text(encoding='utf8') == case['test_file']
                execution = judge.check(final_source, case['tests'] + case['extra_tests'])
                changed = final_source != case['source']
                telemetry = _multiturn_telemetry(episode['events'], case['path'])
                completion = episode.get('completion') or {}
                final_completed = completion.get('status') == 'complete'
                functional_repair = bool(telemetry['edit_applied'] and changed and immutable_preserved and execution['passed'])
                strict_workflow_repair = bool(
                    functional_repair
                    and telemetry['read_before_edit']
                    and telemetry['failed_test_observed']
                    and telemetry['tested_after_edit_passed']
                    and final_completed
                )
                multiturn.append({
                    'id': case['id'], 'family': case['family'], 'path': case['path'],
                    'episode': episode, 'turns_used': len(episode['events']), 'stop': episode['stop'],
                    'changed': changed, 'immutable_preserved': immutable_preserved,
                    'final_source': final_source, 'execution': execution,
                    'final_completed': final_completed, **telemetry,
                    'functional_repair': functional_repair, 'strict_workflow_repair': strict_workflow_repair,
                })

            for case in rows(HERE / 'final/synthesis.jsonl'):
                messages = [{'role': 'user', 'content': case['prompt']}]
                raw = synth_fn(messages)
                json_leak = raw.lstrip().startswith('{')
                try:
                    extracted = source_from_completion(raw)
                except ValueError as exc:
                    extracted = ''
                    execution = {'status': 'extraction_error', 'passed': False, 'detail': str(exc)[:200]}
                else:
                    if not extracted.strip():
                        execution = {'status': 'empty_completion', 'passed': False, 'detail': 'empty'}
                    else:
                        execution = judge.check(extracted, case['tests'] + case['extra_tests'])
                synthesis.append({
                    'id': case['id'], 'family': case['family'], 'entry_point': case['entry_point'],
                    'raw': raw, 'extracted_source': extracted, 'json_envelope_leak': json_leak,
                    'execution': execution, 'passed': bool(execution.get('passed')),
                })
    finally:
        judge.close()

    code = {
        'repairs': sum(r['kind'] == 'repair' for r in coding),
        'functional_repairs': sum(r['functional_repair'] for r in coding),
        'working_cases': sum(r['kind'] == 'working' for r in coding),
        'working_preserved': sum(r['working_preserved'] for r in coding),
        'working_completed': sum(r['working_completed'] for r in coding),
    }
    mt_summary = {
        'cases': len(multiturn),
        'functional_repairs': sum(r['functional_repair'] for r in multiturn),
        'strict_workflow_repairs': sum(r['strict_workflow_repair'] for r in multiturn),
        'read_before_edit': sum(r['read_before_edit'] for r in multiturn),
        'failed_test_observed': sum(r['failed_test_observed'] for r in multiturn),
        'edit_applied': sum(r['edit_applied'] for r in multiturn),
        'tested_after_edit_passed': sum(r['tested_after_edit_passed'] for r in multiturn),
        'final_completed': sum(r['final_completed'] for r in multiturn),
        'immutable_preserved': sum(r['immutable_preserved'] for r in multiturn),
        'total_turns': sum(r['turns_used'] for r in multiturn),
    }
    synth_summary = {
        'cases': len(synthesis),
        'passed': sum(r['passed'] for r in synthesis),
        'pass_at_1': sum(r['passed'] for r in synthesis) / len(synthesis) if synthesis else 0.0,
        'json_envelope_leaks': sum(r['json_envelope_leak'] for r in synthesis),
    }
    write(out / 'coding.json', {'summary': code, 'results': coding})
    write(out / 'multiturn.json', {'summary': mt_summary, 'results': multiturn})
    write(out / 'synthesis.json', {'summary': synth_summary, 'results': synthesis})
    result = {
        'complete': True,
        'model_identity': identity,
        'fresh_qa': qa,
        'fresh_coding': code,
        'fresh_multiturn': mt_summary,
        'fresh_synthesis': synth_summary,
        'seconds': time.monotonic() - started,
        'evaluation_freeze_sha256': sha(HERE / 'FROZEN.json'),
        'question_receipt_sha256': sha(out / 'questions.json'),
        'coding_receipt_sha256': sha(out / 'coding.json'),
        'multiturn_receipt_sha256': sha(out / 'multiturn.json'),
        'synthesis_receipt_sha256': sha(out / 'synthesis.json'),
        'training_performed': False,
        'strict_schema': True,
        'host_filled_queries': False,
        'constrained_generation': False,
        'harness_answer_fallback': False,
    }
    write(out / 'RESULT.json', result)
    verify_freeze()
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--adapter', type=Path)
    parser.add_argument('--expected-model-sha256')
    parser.add_argument('--expected-adapter-sha256')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args()
    model_digest, model_files = checkpoint_identity(args.model)
    adapter_digest = sha(args.adapter) if args.adapter else None
    if args.expected_model_sha256 and model_digest != args.expected_model_sha256:
        raise ValueError('Requested model identity mismatch')
    if args.expected_adapter_sha256 and adapter_digest != args.expected_adapter_sha256:
        raise ValueError('Requested adapter identity mismatch')
    import contextlib
    import torch
    from transformers import PreTrainedTokenizerFast
    from orrery.modeling_orrery import OrreryForCausalLM, set_attention_backend
    from orrery.posttrain_code import configure_chat_tokenizer, conversation_token_ids

    if args.device == 'cpu':
        torch.set_num_threads(2)
        model = OrreryForCausalLM.from_pretrained(args.model, local_files_only=True, dtype=torch.float32).eval()
    else:
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable')
        model = OrreryForCausalLM.from_pretrained(args.model, local_files_only=True, dtype=torch.float32).to('cuda').eval()
        set_attention_backend(model, 'cudnn')
    model.tie_weights()
    if args.adapter:
        module('rank8_compatible_setup', WORK / 'repair-round06/experiment.py').apply_adapter(model, args.adapter)
    model.eval()
    softcap = float(getattr(model.config, 'logit_softcap', 0.0))
    if abs(softcap - 30.0) > 1e-6:
        raise ValueError(f'Expected logit_softcap=30.0, got {softcap}')
    tokenizer = configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(args.model, local_files_only=True), True)
    eos = [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids('<|im_end|>')]
    dev = torch.device(args.device)

    def _generate(messages, limit):
        prefix = conversation_token_ids(tokenizer, messages, True)
        if len(prefix) + limit > 2048:
            raise ValueError('Evaluation prompt exceeds context; no silent truncation')
        inputs = torch.tensor([prefix], device=dev)
        ctx = torch.autocast('cuda', dtype=torch.bfloat16) if args.device == 'cuda' else contextlib.nullcontext()
        with ctx:
            generated = model.generate(
                input_ids=inputs,
                attention_mask=torch.ones_like(inputs),
                do_sample=False,
                max_new_tokens=limit,
                use_cache=True,
                eos_token_id=eos,
                pad_token_id=tokenizer.pad_token_id,
            )
        return tokenizer.decode(generated[0, len(prefix):].tolist(), skip_special_tokens=True).strip()

    @torch.no_grad()
    def actor(messages):
        return _generate(messages, 240)

    @torch.no_grad()
    def synthesis_actor(messages):
        return _generate(messages, 512)

    identity = {
        'model': str(args.model.resolve()),
        'model_sha256': model_digest,
        'model_files_sha256': model_files,
        'config_sha256': sha(args.model / 'config.json'),
        'adapter': str(args.adapter.resolve()) if args.adapter else None,
        'adapter_sha256': adapter_digest,
        'device': args.device,
        'dtype': 'bfloat16-autocast' if args.device == 'cuda' else 'float32',
        'logit_softcap': softcap,
        'threads': 2 if args.device == 'cpu' else None,
        'decoding': 'greedy',
        'max_new_tokens': 240,
        'synthesis_max_new_tokens': 512,
        'native_pytorch_model': True,
        'host_filled_queries': False,
    }
    print(json.dumps(evaluate(actor, args.out, identity=identity, synthesis_actor=synthesis_actor)))
