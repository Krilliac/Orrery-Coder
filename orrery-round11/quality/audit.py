"""CPU-only reparse, current source receipts and WASI code replay of own dev."""
from common import *
import argparse
import tempfile


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',type=Path,required=True);parser.add_argument('--data',type=Path,required=True);args=parser.parse_args()
    from orrery.tool_protocol import parse_action
    from orrery.workspace_tools import WorkspaceTools
    from orrery.wasm_python_eval import WasmPythonJudge
    qcases={row['id']:row for row in rows(args.data/'qa-dev.jsonl')};ccases={row['id']:row for row in rows(args.data/'code-dev.jsonl')};qa={};code={};bindings={}
    for path in sorted(args.run.glob('*-qa.json')):
        report=read(path);checked=[];bindings[path.name]=sha(path)
        for row in report['results']:
            case=qcases[row['id']];docs=[]
            for event in row['episode']['events']:
                try:action=parse_action(event['raw'])
                except ValueError:assert event.get('action')is None;continue
                assert action==event['action']
                if action['tool']!='docs':continue
                with FactLibrary(case['scope'])as lib:current=lib.lookup(action['args'])
                receipt=event['observation'];assert all(receipt.get(key)==current.get(key)for key in('ok','status','stdout','stderr'))
                for key in('fact_id','answer','scope','source_sha256','evidence_digest'):assert receipt.get('knowledge',{}).get(key)==current.get('knowledge',{}).get(key)
                docs.append(event)
            completion=row['episode'].get('completion')or{};correct=canonical(completion.get('message',''))==canonical(case['answer']);hit=any(event['observation'].get('ok')and event['observation'].get('knowledge',{}).get('fact_id')==case.get('fact_id')for event in docs)
            blocked=correct and completion.get('status')=='blocked'and completion.get('confidence')==.25
            researched=case['kind']=='absent'and blocked and any(not event['observation'].get('ok')for event in docs)
            direct=case['kind']=='direct'and correct and not docs
            assert row['grounded_correct']==bool(correct and hit)and row['answer_correct']==correct and row['researched_abstention']==researched and row['direct_correct']==direct
            checked.append({'grounded':row['grounded_correct'],'abstain':row['researched_abstention'],'direct':row['direct_correct']})
        qa[path.name]={'cases':len(checked),'grounded':sum(row['grounded']for row in checked),'abstain':sum(row['abstain']for row in checked),'direct':sum(row['direct']for row in checked)}
    judge=WasmPythonJudge(REPO.parent/'eval/wasm/runtime',seconds=1,fuel=3_000_000_000,memory_mib=192,output_bytes=1200)
    try:
        with tempfile.TemporaryDirectory(dir=H,prefix='audit-code-')as temporary:
            for path in sorted(args.run.glob('*-code.json')):
                report=read(path);checked=[];bindings[path.name]=sha(path)
                for index,row in enumerate(report['results']):
                    case=ccases[row['id']];root=Path(temporary)/(path.stem+'-'+str(index));root.mkdir();file=root/case['path'];file.parent.mkdir(parents=True,exist_ok=True);file.write_bytes(case['source'].encode())
                    try:action=parse_action(row['raw'])
                    except ValueError:action=None
                    assert action==row['action'];applied=bool(action and action['tool']=='edit'and WorkspaceTools(root,allowed_files=[case['path']]).run(action)['ok'])
                    source=file.read_text(encoding='utf8');changed=source!=case['source'];execution=judge.check(source,case['tests']+case['extra_tests'])
                    assert applied==row['applied']and changed==row['changed']and execution['passed']==row['passed']
                    assert row['functional']==bool(case['kind']=='repair'and applied and changed and execution['passed'])
                    assert row['preserved']==bool(case['kind']!='repair'and not changed)
                    checked.append(row)
                code[path.name]={'cases':len(checked),'functional':sum(row['functional']for row in checked),'preserved':sum(row['preserved']for row in checked),'completed':sum(row['completed']for row in checked),'generation_context_errors':sum(row['raw'].startswith('Context bound')for row in checked)}
    finally:judge.close()
    manifest=read(args.data/'manifest.json');source_current=all(sha(H/name)==value for name,value in manifest['source_bindings'].items())
    output={'CPU_only':True,'model_loaded':False,'source_current':source_current,'data_manifest_sha256':sha(args.data/'manifest.json'),'qa_replay':qa,'code_WASI_replay':code,'artifact_bindings':bindings,'selection_sha256':sha(args.run/'SELECTION.json'),'independent_final_audit_owned_by':'kit_review'}
    write(args.run/'CPU-AUDIT.json',output);print(output)


if __name__=='__main__':main()
