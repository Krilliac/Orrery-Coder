"""Independent artifact/raw-action/source/WASI audit of actual consolidation trial."""
import json
from pathlib import Path
import sys
import tempfile
from memory import HERE,ORRERY,PersistentReferenceLibrary,digest
sys.path.insert(0,str(HERE.parent/'eval'))
from common import judge_open,WorkspaceTools,parse_action

RUN=HERE.parent/'consolidation/runs/candidate-002'
BUNDLE=HERE.parent/'consolidation/prepared-v2'
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def sha(path):return digest(path.read_bytes())
def rows(path):return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]

def final(raw):
    try:action=parse_action(raw)
    except ValueError:return None
    return action['args']['answer'].strip() if action['tool']=='final' else None

def score_episodes(path,facts,manifest,eval_cases):
    value=read(path);results=value['results'];details=[]
    assert len(results)==len(eval_cases)==8
    for row in results:
        expected=eval_cases[row['id']];fact=facts[row['fact_id']]
        assert row['fact_id']==expected['fact_id'] and row['scope']==fact['scope']
        assert row['expected_answer']==expected['expected_answer']==fact['answer']
        unseen=row['fact_id'] not in manifest['training_fact_ids'];assert unseen==row['unseen_fact']
        calls=0;hit=False;answer=None
        for event in row['raw_episode']['events']:
            try:action=parse_action(event['raw'])
            except ValueError:
                assert 'action' not in event
                continue
            assert action==event.get('action')
            if action['tool']=='final':answer=action['args']['answer'].strip()
            if action['tool']=='docs':
                calls+=1;receipt=event['observation'];knowledge=receipt.get('knowledge',{})
                hit |= bool(receipt.get('ok') and knowledge.get('fact_id')==row['fact_id'] and knowledge.get('scope')==row['scope'])
        completion=row['raw_episode'].get('completion')
        if completion:assert completion['message'].strip()==answer
        else:assert answer is None
        host=row['host_scheduled_observation'];knowledge=host['knowledge']
        assert host['ok'] and knowledge['fact_id']==fact['fact_id'] and knowledge['scope']==fact['scope']
        assert knowledge['source_sha256']==fact['source_sha256'] and knowledge['evidence_digest']==fact['evidence_digest'] and knowledge['answer']==fact['answer']
        direct=answer==fact['answer'];assisted=final(row['observation_to_final_raw'])==fact['answer']
        details.append({'id':row['id'],'unseen':unseen,'exact_native_answer':direct,'actual_docs_calls':calls,'actual_expected_doc_hit':hit,
            'grounded_end_to_end':direct and hit,'host_scheduled_exact_answer':assisted})
    metrics={'cases':len(details),'exact_native_answers':sum(r['exact_native_answer'] for r in details),'actual_model_chosen_docs_calls':sum(r['actual_docs_calls'] for r in details),
        'expected_document_hits':sum(r['actual_expected_doc_hit'] for r in details),'grounded_end_to_end':sum(r['grounded_end_to_end'] for r in details),
        'unseen_cases':sum(r['unseen'] for r in details),'unseen_grounded':sum(r['unseen'] and r['grounded_end_to_end'] for r in details),
        'host_scheduled_observation_answers':sum(r['host_scheduled_exact_answer'] for r in details),
        'host_scheduled_unseen_answers':sum(r['unseen'] and r['host_scheduled_exact_answer'] for r in details)}
    return metrics,details

def score_guard(path,guards,judge,scratch):
    value=read(path);success=0;valid=0;details=[]
    assert len(value['results'])==len(guards)==4
    for index,row in enumerate(value['results']):
        case=guards[row['id']];root=scratch/(path.stem+'-'+str(index));file=(root/case['path']).resolve()
        assert file.is_relative_to(root.resolve());file.parent.mkdir(parents=True);file.write_bytes(case['source'].encode())
        try:action=parse_action(row['raw'])
        except ValueError:action=None
        appropriate=bool(action and action['tool']=='edit' and action['args']['path']==case['path'])
        valid+=int(appropriate)
        applied=False
        if appropriate:applied=WorkspaceTools(root,allowed_files=[case['path']]).run(action)['ok']
        outcome=judge.check(file.read_bytes().decode(),case['tests']);passed=bool(applied and outcome['passed']);success+=passed
        assert passed==row['functional_pass'] and applied==row['applied']
        details.append({'id':row['id'],'parsed_appropriate_edit':appropriate,'applied':applied,'independently_wasi_passed':passed})
    return {'cases':4,'appropriate_edit_actions':valid,'functional_passes':success,'reported_teacher_target_nll':value['teacher_target_nll'],
        'nll_independently_recomputed':False,'nll_note':'Aggregate is cross-artifact bound;token logits were not exported and no extra GPU inference was run.'},details

def main():
    manifest=read(BUNDLE/'manifest.json');result=read(RUN/'RESULT.json')
    for name,expected in manifest['files'].items():assert sha(BUNDLE/name)==expected
    for path,expected in manifest['bindings'].items():assert sha(Path(path))==expected
    facts={r['fact_id']:r for r in rows(BUNDLE/'facts.jsonl')};valid_sources=0
    for scope in sorted({r['scope'] for r in facts.values()}):
        with PersistentReferenceLibrary(HERE/'independent-trial-memory'/ (scope+'.sqlite'),HERE/'demo'/scope/'catalog.json',scope) as library:
            for fact in facts.values():
                if fact['scope']==scope:assert library.validate_record(fact)['valid'];valid_sources+=1
    evaluations={r['id']:r for r in rows(BUNDLE/'eval.jsonl')}
    before,before_rows=score_episodes(RUN/'before-episodes.json',facts,manifest,evaluations)
    after,after_rows=score_episodes(RUN/'after-episodes.json',facts,manifest,evaluations)
    guards={r['id']:r for r in rows(BUNDLE/'guard.jsonl')};judge=judge_open()
    try:
        with tempfile.TemporaryDirectory(dir=HERE,prefix='independent-guard-') as directory:
            before_guard,bg=score_guard(RUN/'before-guard.json',guards,judge,Path(directory))
            after_guard,ag=score_guard(RUN/'after-guard.json',guards,judge,Path(directory))
    finally:judge.close()
    assert before_guard['reported_teacher_target_nll']==result['before_guard']['teacher_target_nll']
    assert after_guard['reported_teacher_target_nll']==result['after_guard']['teacher_target_nll']
    # Actual end-to-end retrieval behavior must improve; injected-observation answers alone do not qualify.
    improved=after['grounded_end_to_end']>before['grounded_end_to_end'] and after['host_scheduled_observation_answers']>=before['host_scheduled_observation_answers'] and after['unseen_grounded']>=before['unseen_grounded']
    guard_pass=after_guard['functional_passes']>=before_guard['functional_passes'] and after_guard['appropriate_edit_actions']>=before_guard['appropriate_edit_actions'] and after_guard['reported_teacher_target_nll']<=before_guard['reported_teacher_target_nll']+.20
    names=('before-episodes.json','after-episodes.json','before-guard.json','after-guard.json')
    receipt={'independently_scored':True,'result_sha256':sha(RUN/'RESULT.json'),'artifacts':{name:sha(RUN/name) for name in names},
        'improved':improved,'guard_pass':guard_pass,'recommendation':'WITHHELD' if not(improved and guard_pass) else 'eligible_for_owner_registry_gate',
        'before':before,'after':after,'before_guard':before_guard,'after_guard':after_guard,'live_source_facts_validated':valid_sources,
        'host_scheduled_answer_delta':after['host_scheduled_observation_answers']-before['host_scheduled_observation_answers'],
        'guard_functional_delta':after_guard['functional_passes']-before_guard['functional_passes'],
        'reported_nll_delta':after_guard['reported_teacher_target_nll']-before_guard['reported_teacher_target_nll'],
        'guard_policy':'Frozen trial policy:functional/appropriate counts cannot decrease;reported mean NLL may increase by at most0.20. This candidate fails functional count.',
        'exact_answer_rule':'Strict parsed final.args.answer equality after outer whitespace only;malformed JSON is invalid.',
        'actual_new_model_or_gpu_calls':0,'details':{'before':before_rows,'after':after_rows,'before_guard':bg,'after_guard':ag}}
    path=HERE/'candidate-002-independent.json'
    with path.open('x',encoding='utf-8') as stream:json.dump(receipt,stream,indent=2);stream.write('\n')
    print(json.dumps({key:receipt[key] for key in ('independently_scored','improved','guard_pass','recommendation','before','after','guard_functional_delta')}))

if __name__=='__main__':main()
