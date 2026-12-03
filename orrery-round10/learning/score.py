"""CPU audit of actual action receipts, grounding and executable coding guards."""
from common import *
import argparse
import tempfile


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',type=Path,required=True);args=parser.parse_args();out=args.run
    from orrery.tool_protocol import parse_action
    from orrery.workspace_tools import WorkspaceTools
    from orrery.wasm_python_eval import WasmPythonJudge
    result=read(out/'RESULT.json');assert result['complete']
    manifest=read(H/'data/manifest.json');assert sha(H/'data/manifest.json')==result['data_manifest_sha256']
    assert sha(PARENT)==result['baseline_adapter_sha256']and sha(BASE/'model.safetensors')==result['base_sha256']
    episode_reports={};bindings={};cases={r['id']:r for split in('dev','final')for r in rows(H/'data'/(split+'.jsonl'))}
    for path in sorted(out.glob('*-episodes.json')):
        report=read(path);bindings[path.name]=sha(path);checked=[]
        for row in report['results']:
            case=cases[row['id']];docs=[]
            for event in row['episode']['events']:
                try:action=parse_action(event['raw'])
                except ValueError:
                    assert event.get('action')is None;continue
                assert event.get('action')==action
                if action['tool']=='docs':
                    with FactLibrary(case['scope'])as lib:current=lib.lookup(action['args'])
                    actual=event['observation']
                    assert all(actual.get(key)==current.get(key)for key in('ok','status','stdout','stderr'))
                    for key in('fact_id','answer','scope','source_sha256','evidence_digest'):
                        assert actual.get('knowledge',{}).get(key)==current.get('knowledge',{}).get(key)
                    docs.append(event)
            completion=row['episode'].get('completion')or{};answer=completion.get('message','');correct=canonical(answer)==canonical(case['answer'])
            hit=any(e['observation'].get('ok')and e['observation'].get('knowledge',{}).get('fact_id')==case.get('fact_id')for e in docs)
            blocked=correct and completion.get('status')=='blocked'and completion.get('confidence')==.25
            item={'id':case['id'],'kind':case['kind'],'answer_correct':correct,'docs':len(docs),'grounded_correct':correct and hit,
                  'researched_abstention':case['kind']=='absent'and blocked and any(not e['observation'].get('ok')for e in docs),
                  'absent_false_answer':case['kind']=='absent'and bool(answer)and canonical(answer)!='unknown',
                  'direct_without_lookup':case['kind']=='direct'and correct and not docs}
            assert item['grounded_correct']==row['grounded_correct']and item['answer_correct']==row['answer_correct']
            assert item['researched_abstention']==row['researched_abstention']and item['direct_without_lookup']==row['direct_without_lookup']
            checked.append(item)
        episode_reports[path.name]={'cases':len(checked),'grounded_correct':sum(r['grounded_correct']for r in checked),'actual_model_docs_calls':sum(r['docs']for r in checked),
          'answer_correct':sum(r['answer_correct']for r in checked),'researched_abstentions':sum(r['researched_abstention']for r in checked),'absent_false_answers':sum(r['absent_false_answer']for r in checked),'direct_without_lookup':sum(r['direct_without_lookup']for r in checked)}
    fixtures={r['id']:r for name in('guards','heldout-edits','controls')for r in rows(H/'data'/(name+'.jsonl'))}
    judge=WasmPythonJudge(REPO.parent/'eval/wasm/runtime',seconds=1,fuel=3_000_000_000,memory_mib=192,output_bytes=1000);coding={}
    try:
        with tempfile.TemporaryDirectory(dir=H,prefix='cpu-replay-')as temporary:
            for report_path in sorted(out.glob('*-coding.json')):
                report=read(report_path);bindings[report_path.name]=sha(report_path);checked=[]
                for index,row in enumerate(report['results']):
                    case=fixtures[row['id']];work=Path(temporary)/(report_path.stem+'-'+str(index));work.mkdir();path=case['path'];file=work/path;file.parent.mkdir(parents=True,exist_ok=True);file.write_bytes(case['source'].encode())
                    try:action=parse_action(row['raw'])
                    except ValueError:action=None
                    assert action==row['action'];applied=False
                    if action and action['tool']=='edit':applied=WorkspaceTools(work,allowed_files=[path]).run(action)['ok']
                    source=file.read_text(encoding='utf8');changed=source!=case['source'];execution=judge.check(source,case['tests']+case.get('extra_tests',[]))
                    assert applied==row['applied']and changed==row['changed']and execution['passed']==row['passed']
                    checked.append({'group':row['group'],'functional':row['group']!='working'and applied and changed and execution['passed'],'working_preserved':row['group']=='working'and not changed})
                coding[report_path.name]={'frozen_functional':sum(r['group']=='frozen'and r['functional']for r in checked),'heldout_functional':sum(r['group']=='heldout'and r['functional']for r in checked),'working_preserved':sum(r['working_preserved']for r in checked),'NLL':'Artifact-bound GPU measurement; not recomputed by this CPU audit.'}
    finally:judge.close()
    sources_current=all(sha(H/name)==value for name,value in manifest['source_bindings'].items())
    audit={'CPU_only':True,'model_loaded':False,'result_sha256':sha(out/'RESULT.json'),'episode_replay':episode_reports,'coding_executable_replay':coding,
           'artifacts':bindings,'sources_current':sources_current,'final_selection_sha256':sha(out/'SELECTION.json'),'claims':'Actual recorded raw JSON independently reparsed and current docs receipts re-looked-up; actual coding edits re-applied and executed in pinned WASI. Model logits/NLL are not recomputed.'}
    write(out/'CPU-AUDIT.json',audit);print(audit)


if __name__=='__main__':main()
