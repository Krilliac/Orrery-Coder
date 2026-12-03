"""Posthoc DEVELOPMENT filename control on the frozen 37 mutation tasks."""
from __future__ import annotations
import argparse,copy,hashlib,json,os,subprocess,sys,tempfile,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import evaluate as base
from orrery.tool_protocol import TOOL_SYSTEM,wire,parse_action,observation_content
from orrery.workspace_tools import WorkspaceTools

def destination(case):
    return 'src/module_'+hashlib.sha256(case['group'].encode()).hexdigest()[:10]+'.py'

def prepare(case,judge,root):
    path=destination(case);file=root/path;file.parent.mkdir(parents=True)
    file.write_text(case['mutant'],encoding='utf8',newline='\n')
    calls=[]
    def runner(work):
        proof=judge.check((work/path).read_text(encoding='utf8'),case['visible_tests']);calls.append(proof)
        text='PASS 2 visible assertions in CPython WASI.' if proof['passed'] else 'FAIL visible assertion: '+case['visible_tests'][0]+'\n'+proof.get('output','')[-600:]
        return {'returncode':0 if proof['passed']else 1,'stdout':text,'stderr':''}
    tools=WorkspaceTools(root,allowed_files=[path],test_runner=runner,max_output_bytes=1800)
    request=case['messages'][1]['content']
    if request.count('solution.py')!=1:raise ValueError('Expected one declared filename in the original user request')
    messages=[{'role':'system','content':TOOL_SYSTEM},{'role':'user','content':request.replace('solution.py',path)}]
    actions=[{'tool':'read','args':{'path':path}},{'tool':'tests','args':{}}]
    for action in actions:
        observation=tools.run(action)
        messages.extend([{'role':'assistant','content':wire(action)},{'role':'tool','content':observation_content(observation)}])
    if not calls or calls[0]['passed']:raise ValueError('Renamed mutant must fail the same visible assertions')
    normalized=copy.deepcopy(messages)
    normalized[1]['content']=normalized[1]['content'].replace(path,'solution.py')
    normalized[2]['content']=wire({'tool':'read','args':{'path':'solution.py'}})
    differences=[i for i,(a,b)in enumerate(zip(normalized,case['messages'],strict=True))if a!=b]
    return dict(case,messages=messages,declared_path=path,prompt_differences_beyond_filename= differences,
                prepared_visible_failure=calls[0])

def grade(case,raw,judge,root):
    path=case['declared_path'];file=root/path;file.parent.mkdir(parents=True);file.write_text(case['mutant'],encoding='utf8',newline='\n')
    result={'id':case['id'],'declared_path':path,'raw':raw,'valid_json':False,'edit_proposed':False,'edit_still_solution_py':False,
            'edit_correct_destination':False,'source_changed':False,'exact_reference_source':False,'visible_passed':False,'all_provider_passed':False,
            'prompt_differences_beyond_filename':case['prompt_differences_beyond_filename']}
    try:action=parse_action(raw)
    except ValueError as exc:result['parse_error']=str(exc);return result
    result.update(valid_json=True,action=action,edit_proposed=action['tool']=='edit')
    if action['tool']!='edit':return result
    result['edit_still_solution_py']=action['args'].get('path')=='solution.py'
    result['edit_correct_destination']=action['args'].get('path')==path
    tools=WorkspaceTools(root,allowed_files=[path]);receipt=tools.run(action);result['observation']=receipt
    output=file.read_text(encoding='utf8');result.update(source_changed=output!=case['mutant'],exact_reference_source=output==case['teacher'],result_source_sha256=hashlib.sha256(output.encode()).hexdigest())
    if receipt['ok']and result['source_changed']:
        result['visible_result']=judge.check(output,case['visible_tests']);result['provider_result']=judge.check(output,case['all_provider_tests'])
        result['visible_passed']=result['visible_result']['passed'];result['all_provider_passed']=result['provider_result']['passed']
    return result

def run(args):
    args.model=args.model.resolve(strict=True);args.out=args.out.resolve();args.freeze=args.freeze.resolve(strict=True)
    base.check_freeze(args.freeze,args.label,args.model)
    if args.worker:
        items=base.lines(args.out/'prepared-cases.jsonl')
        return base.generate(args,items)
    args.original=args.original.resolve(strict=True)
    old=base.read(args.original/'summary.json');gen=base.read(args.original/'generation.json')
    if old['label']!=args.label or old['freeze_sha256']!=base.sha(args.freeze)or old['tasks']!=37 or not old['complete']:raise ValueError('Original frozen probe identity differs')
    for key,value in {'batch_size':8,'max_new_tokens':192,'greedy':True,'native_tool_template':True,'no_context_truncation':True}.items():
        if gen[key]!=value:raise ValueError('Original decoding conditions differ')
    if gen['device']!=args.device:raise ValueError('Original device differs')
    args.out.mkdir(parents=True,exist_ok=False);items=base.cases()
    sys.path.append(str(base.BASE/'eval/wasm/runtime-env/Lib/site-packages'))
    from orrery.wasm_python_eval import WasmPythonJudge
    judge=WasmPythonJudge(base.BASE/'eval/wasm/runtime',seconds=1.5,fuel=3000000000,memory_mib=192,output_bytes=1800)
    began=time.monotonic()
    try:
        with tempfile.TemporaryDirectory(prefix='renamed-',dir=args.out)as scratch:
            prepared=[]
            for case in items:
                root=Path(scratch)/case['id'];root.mkdir();prepared.append(prepare(case,judge,root))
        with(args.out/'prepared-cases.jsonl').open('x',encoding='utf8')as out:
            for c in prepared:out.write(json.dumps(c,ensure_ascii=False)+'\n')
        argv=[sys.executable,'-u',str(Path(__file__).resolve()),'--worker','--model',str(args.model),'--label',args.label,
              '--out',str(args.out),'--freeze',str(args.freeze),'--original',str(args.original),'--device',args.device]
        with(args.out/'generation.log').open('x',encoding='utf8')as f:subprocess.run(argv,cwd=base.REPO,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=220)
        actual=base.read(args.out/'generation.json')
        if actual['model']['identity_sha256']!=gen['model']['identity_sha256']:raise ValueError('Actual model bytes differ')
        answers={r['id']:r for r in base.lines(args.out/'answers.jsonl')};assert len(answers)==37
        original={r['id']:r for r in base.lines(args.original/'results.jsonl')};assert answers.keys()==original.keys()
        results=[]
        with tempfile.TemporaryDirectory(prefix='grade-',dir=args.out)as scratch:
            for c in prepared:
                root=Path(scratch)/c['id'];root.mkdir();r=grade(c,answers[c['id']]['raw'],judge,root)
                r['original_condition']={k:original[c['id']][k]for k in ['valid_json','edit_proposed','source_changed','all_provider_passed']};results.append(r)
        with(args.out/'results.jsonl').open('x',encoding='utf8')as f:
            for r in results:f.write(json.dumps(r,ensure_ascii=False)+'\n')
        fields=('valid_json','edit_proposed','edit_still_solution_py','edit_correct_destination','source_changed','exact_reference_source','visible_passed','all_provider_passed')
        summary={'complete':True,'tasks':37,'label':args.label,**{k:sum(bool(r[k])for r in results)for k in fields},
                 'original_provider_passes':sum(original[r['id']]['all_provider_passed']for r in results),
                 'original_only_provider_passes':sum(original[r['id']]['all_provider_passed']and not r['all_provider_passed']for r in results),
                 'renamed_only_provider_passes':sum(r['all_provider_passed']and not original[r['id']]['all_provider_passed']for r in results),
                 'cases_with_message_differences_beyond_filename':sum(bool(r['prompt_differences_beyond_filename'])for r in results),
                 'difference_description':'Declared relative filename in user request and actual read action changes. The actual read/tests receipts are regenerated and any further message differences are reported by index per case.',
                 'no_response_rewriting':True,'greedy':True,'max_new_tokens':192,'batch_size':8,'seconds':time.monotonic()-began,
                 'freeze_sha256':base.sha(args.freeze),'validation_sha256':base.sha(base.DATA/'validation.jsonl'),
                 'source_sha256':base.sha(Path(__file__)),'results_sha256':base.sha(args.out/'results.jsonl'),
                 'scope':'Posthoc conditional DEVELOPMENT filename control on the same37 validation mutations after frozen selection. Teacher-provided history, old source functions previously trained, additional provider tests withheld from actor; no retraining/selection.'}
        base.put(args.out/'summary.json',summary);print(json.dumps(summary))
    finally:judge.close()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',type=Path,required=True);p.add_argument('--label',required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--freeze',type=Path,required=True);p.add_argument('--original',type=Path,required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda');p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    args=p.parse_args();args.batch_size=8;run(args)
