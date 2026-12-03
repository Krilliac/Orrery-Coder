"""Recheck raw generated actions, source receipts and actual coding execution independently."""
import argparse
import importlib.util
from pathlib import Path
import tempfile

spec=importlib.util.spec_from_file_location('r11_frozen_evaluator',Path(__file__).with_name('evaluate.py'))
evaluation=importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluation)
HERE,read,rows,write,sha=(evaluation.HERE,evaluation.read,evaluation.rows,evaluation.write,evaluation.sha)
from orrery.tool_protocol import parse_action
from orrery.workspace_tools import WorkspaceTools
from orrery.wasm_python_eval import WasmPythonJudge


def audit(directory):
    evaluation.verify_freeze()
    directory=Path(directory)
    original=read(directory/'RESULT.json')
    if original['question_receipt_sha256']!=sha(directory/'questions.json') or original['coding_receipt_sha256']!=sha(directory/'coding.json'):
        raise ValueError('Evaluation receipt identity mismatch')
    expected={case['id']:case for case in rows(HERE/'final/questions.jsonl')}
    observed=read(directory/'questions.json')['results']
    assert len(observed)==len(expected) and {row['id']for row in observed}==set(expected)
    counters={'grounded_correct':0,'answer_correct':0,'model_docs_calls':0,'researched_abstentions':0,
              'absent_false_answers':0,'direct_without_lookup':0}
    for result in observed:
        case=expected[result['id']]
        actions=[]
        supported=[]
        with evaluation.Library(case['scope']) as lib:
            for event in result['episode']['events']:
                try:
                    action=parse_action(event['raw'])
                except ValueError:
                    assert 'action' not in event
                    continue
                assert action==event['action']
                actions.append(action)
                if action['tool']=='docs':
                    counters['model_docs_calls']+=1
                    replay=lib.lookup(action['args'])
                    receipt=event['observation']
                    assert replay['ok']==receipt['ok'] and replay['status']==receipt['status']
                    if replay['ok']:
                        assert replay['knowledge']['fact_id']==receipt['knowledge']['fact_id']
                        assert replay['knowledge']['source_sha256']==receipt['knowledge']['source_sha256']
                        assert replay['knowledge']['answer']==receipt['knowledge']['answer']
                    supported.append(replay)
        finals=[a['args']for a in actions if a['tool']=='final']
        final=finals[-1]if finals else {}
        answer=final.get('answer','')
        correct=evaluation.canonical(answer)==evaluation.canonical(case['answer'])
        grounded=any(r['ok'] and r.get('knowledge',{}).get('fact_id')==case.get('fact_id')for r in supported)
        counters['answer_correct']+=correct
        counters['grounded_correct']+=correct and grounded
        counters['researched_abstentions']+=(case['kind']=='absent' and correct and final.get('status')=='blocked'
            and final.get('confidence')=='low' and any(not r['ok']for r in supported))
        counters['absent_false_answers']+=case['kind']=='absent' and bool(answer) and evaluation.canonical(answer)!='unknown'
        counters['direct_without_lookup']+=case['kind']=='direct' and correct and not supported
    assert all(value==original['fresh_qa'][key]for key,value in counters.items())
    coding_cases={case['id']:case for case in rows(HERE/'final/coding.jsonl')}
    coding_results=read(directory/'coding.json')['results']
    assert len(coding_results)==len(coding_cases) and {r['id']for r in coding_results}==set(coding_cases)
    code={'functional_repairs':0,'working_preserved':0,'working_completed':0}
    judge=WasmPythonJudge(evaluation.REPO.parent/'eval/wasm/runtime',seconds=1,fuel=3_000_000_000,memory_mib=192,output_bytes=1400)
    try:
        with tempfile.TemporaryDirectory(dir=HERE,prefix='audit-')as temporary:
            for index,result in enumerate(coding_results):
                case=coding_cases[result['id']]
                root=Path(temporary)/str(index)
                root.mkdir()
                target=root/case['path']
                target.write_bytes(case['source'].encode('utf8'))
                tools=WorkspaceTools(root,allowed_files=[case['path']])
                try:
                    action=parse_action(result['raw'])
                except ValueError:
                    action=None
                assert action==result['action']
                applied=False
                if action and action['tool']=='edit':
                    applied=tools.run(action)['ok']
                source=target.read_text(encoding='utf8')
                assert source==result['final_source'] and applied==result['applied']
                passed=judge.check(source,case['tests']+case['extra_tests'])['passed']
                assert passed==result['execution']['passed']
                changed=source!=case['source']
                code['functional_repairs']+=case['kind']=='repair'and applied and changed and passed
                code['working_preserved']+=case['kind']=='working'and not changed and passed
                code['working_completed']+=case['kind']=='working'and not changed and passed and action is not None and action['tool']=='final'and action['args'].get('status','complete')=='complete'
    finally:
        judge.close()
    assert all(value==original['fresh_coding'][key]for key,value in code.items())
    receipt={'result_sha256':sha(directory/'RESULT.json'),'cpu_only':True,'model_loaded':False,
             'raw_model_actions_reparsed':True,'live_source_receipts_replayed':True,'literal_edits_reapplied':True,
             'coding_executed_in_pinned_wasi':True,'qa':counters,'coding':code,'evaluation_freeze_sha256':sha(HERE/'FROZEN.json')}
    write(directory/'AUDIT.json',receipt)
    return receipt


if __name__=='__main__':
    import json
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    args=parser.parse_args()
    print(json.dumps(audit(args.directory)))
