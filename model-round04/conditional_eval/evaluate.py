"""One-action development repair comparison after candidate selection is frozen."""
from __future__ import annotations
import argparse, hashlib, json, os, subprocess, sys, tempfile, time
from pathlib import Path

HERE=Path(__file__).resolve().parent
DATA=HERE.parent/'mutations'
BASE=Path(r'D:/CodexScratch/orrery-coder-20261201')
REPO=BASE/'worktree'
sys.path.insert(0,str(REPO))
from orrery.tool_protocol import TOOL_SYSTEM, parse_action
from orrery.workspace_tools import WorkspaceTools

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))

def put(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n',encoding='utf8')

def lines(path):
    with path.open(encoding='utf8') as f:return [json.loads(l) for l in f if l.strip()]

def cases():
    seal=read(DATA/'manifest.json')
    for name in ('validation.jsonl','qa.jsonl'):
        assert sha(DATA/name)==seal['files'][name]['sha256'],name
    chosen={j['source']['episode_id']:j for j in lines(DATA/'validation.jsonl') if j['source']['stage']==2}
    assert len(chosen)==37 and all(j['source']['action']=='edit' and j['source']['split']=='validation' for j in chosen.values())
    proof={q['episode']['id']:q for q in lines(DATA/'qa.jsonl') if q['episode']['id'] in chosen}
    receipt_path=BASE/'data/instruct-03/receipts.jsonl'
    assert sha(receipt_path)==seal['input_files']['receipts.jsonl']
    original={j['receipt']['id']:j for j in lines(receipt_path) if j['receipt']['id'] in {r['source']['row_id'] for r in chosen.values()}}
    result=[]
    for label,row in sorted(chosen.items()):
        qa=proof[label];s=row['source'];p=original[s['row_id']]
        assert p['sha256']==s['receipt_sha256'] and p['receipt']['split']=='train'
        history=row['messages'];assert history[0]=={'role':'system','content':TOOL_SYSTEM}
        assert history[-1]['role']=='tool' and json.loads(history[-1]['content'])['tool']=='tests'
        mutant=qa['real_workspace_events'][0]['observation']['stdout']
        reference=parse_action(row['response']);old=reference['args']['old'];new=reference['args']['new']
        assert old!=new and mutant.count(old)==1
        teacher=mutant.replace(old,new,1)
        assert hashlib.sha256(mutant.encode()).hexdigest()==qa['episode']['mutant_sha256']
        assert hashlib.sha256(teacher.encode()).hexdigest()==qa['episode']['teacher_sha256']
        tests=p['receipt']['tests'];visible=qa['visible_tests']
        result.append({'id':label,'group':s['group_id'],'source':s,'messages':history,'mutant':mutant,'teacher':teacher,
            'reference':reference,'visible_tests':visible,'all_provider_tests':tests,
            'additional_provider_test_count':sum(t.strip() not in visible for t in tests)})
    assert len({c['group'] for c in result})==37
    return result

def check_freeze(path,label,model):
    f=read(path)
    if f.get('candidate_selection_complete') is not True:raise ValueError('Candidate selection must be complete before this diagnostic')
    if f.get('conditional_validation_sha256')!=sha(DATA/'validation.jsonl'):raise ValueError('Frozen validation identity differs')
    if Path(f['models'][label]).resolve()!=model.resolve():raise ValueError('Label/model differs from the frozen selection')
    return f

def score_one(case,raw,judge,root):
    """Only an actual literal edit can alter the throwaway workspace."""
    root.mkdir()
    file=root/'solution.py';file.write_text(case['mutant'],encoding='utf8',newline='\n')
    record={'id':case['id'],'raw':raw,'valid_json':False,'edit_proposed':False,'source_changed':False,
            'exact_reference_action':False,'exact_reference_source':False,'visible_passed':False,'all_provider_passed':False,
            'additional_provider_test_count':case['additional_provider_test_count']}
    try:action=parse_action(raw)
    except ValueError as exc:record['parse_error']=str(exc);return record
    record.update(valid_json=True,action=action,edit_proposed=action['tool']=='edit',exact_reference_action=action==case['reference'])
    if action['tool']!='edit':return record
    tools=WorkspaceTools(root,allowed_files=['solution.py'])
    receipt=tools.run(action);record['observation']=receipt
    output=file.read_text(encoding='utf8');record['source_changed']=output!=case['mutant'];record['exact_reference_source']=output==case['teacher']
    record['result_source_sha256']=hashlib.sha256(output.encode()).hexdigest()
    if not receipt['ok'] or not record['source_changed']:return record
    record['visible_result']=judge.check(output,case['visible_tests'])
    record['provider_result']=judge.check(output,case['all_provider_tests'])
    record['visible_passed']=record['visible_result']['passed'];record['all_provider_passed']=record['provider_result']['passed']
    return record

def generate(args,items):
    os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
    import torch
    from transformers import PreTrainedTokenizerFast
    from orrery.modeling_orrery import OrreryForCausalLM,set_attention_backend
    from orrery.train_lm import place_model_on_device
    from orrery.coder_chat import generate_responses
    from orrery.posttrain_code import configure_chat_tokenizer,conversation_token_ids
    from orrery.tool_learning import local_model_identity
    torch.set_num_threads(2)
    identity=local_model_identity(args.model,args.label)
    model=OrreryForCausalLM.from_pretrained(args.model,local_files_only=True)
    tokenizer=configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(args.model,local_files_only=True),True)
    place_model_on_device(model,torch.device(args.device),'cpu' if model.config.use_engram else 'off');model.tie_weights();model.eval()
    set_attention_backend(model,'cudnn' if args.device=='cuda' else 'auto')
    maximum=model.config.max_position_embeddings
    for c in items:
        ids=conversation_token_ids(tokenizer,c['messages'],True)
        if len(ids)+192>maximum:raise ValueError('Conditional history exceeds context; no truncation permitted')
        c['prompt_token_sha256']=hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        c['prompt_tokens']=len(ids)
    begin=time.monotonic()
    with(args.out/'answers.jsonl').open('x',encoding='utf8')as f:
        for i in range(0,len(items),args.batch_size):
            batch=items[i:i+args.batch_size]
            generated=generate_responses(model,tokenizer,[c['messages']for c in batch],args.device,max_new_tokens=192,temperature=0.0,tool_mode=True)
            for c,text in zip(batch,generated,strict=True):
                f.write(json.dumps({'id':c['id'],'raw':text,'prompt_tokens':c['prompt_tokens'],'prompt_token_sha256':c['prompt_token_sha256']},ensure_ascii=False)+'\n')
            f.flush()
    put(args.out/'generation.json',{'complete':True,'model':identity,'tasks':len(items),'seconds':time.monotonic()-begin,
        'greedy':True,'max_new_tokens':192,'batch_size':args.batch_size,'native_tool_template':True,'teacher_observation_history':True,
        'no_context_truncation':True,'device':args.device,'torch':torch.__version__})

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True);p.add_argument('--label',required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--freeze',type=Path,required=True);p.add_argument('--batch-size',type=int,choices=[1,2,4,8],default=8)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda');p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    args=p.parse_args();args.model=args.model.resolve(strict=True);args.out=args.out.resolve();args.freeze=args.freeze.resolve(strict=True);frozen=check_freeze(args.freeze,args.label,args.model)
    items=cases()
    if args.worker:return generate(args,items)
    args.out.mkdir(parents=True,exist_ok=False)
    argv=[sys.executable,'-u',str(Path(__file__).resolve()),'--worker','--model',str(args.model),'--label',args.label,
          '--out',str(args.out),'--freeze',str(args.freeze),'--batch-size',str(args.batch_size),'--device',args.device]
    started=time.monotonic()
    with(args.out/'generation.log').open('x',encoding='utf8')as f:
        subprocess.run(argv,cwd=REPO,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=220)
    answers=lines(args.out/'answers.jsonl');assert {r['id'] for r in answers}=={c['id']for c in items} and len(answers)==len(items)
    answers={r['id']:r for r in answers}
    sys.path.append(str(BASE/'eval/wasm/runtime-env/Lib/site-packages'))
    from orrery.wasm_python_eval import WasmPythonJudge
    judge=WasmPythonJudge(BASE/'eval/wasm/runtime',seconds=1.5,fuel=3000000000,memory_mib=192,output_bytes=1800)
    results=[]
    try:
        with tempfile.TemporaryDirectory(prefix='conditional-',dir=args.out)as scratch:
            for c in items:
                r=score_one(c,answers[c['id']]['raw'],judge,Path(scratch)/c['id'])
                r['prompt_token_sha256']=answers[c['id']]['prompt_token_sha256'];results.append(r)
        with(args.out/'results.jsonl').open('x',encoding='utf8')as out:
            for r in results:out.write(json.dumps(r,ensure_ascii=False)+'\n')
        fields=('valid_json','edit_proposed','source_changed','exact_reference_action','exact_reference_source','visible_passed','all_provider_passed')
        put(args.out/'summary.json',{'complete':True,'label':args.label,'tasks':len(items),**{k:sum(bool(r[k])for r in results)for k in fields},
            'seconds':time.monotonic()-started,'freeze_sha256':sha(args.freeze),'validation_sha256':sha(DATA/'validation.jsonl'),
            'answers_sha256':sha(args.out/'answers.jsonl'),'results_sha256':sha(args.out/'results.jsonl'),'runtime':judge.provenance(),
            'scope':'Conditional DEVELOPMENT edit probe with teacher-provided observation history. Underlying source functions were present in earlier model training. Additional provider assertions are withheld from the actor; provider test correctness is not independently established.'})
    finally:judge.close()
    print(json.dumps(read(args.out/'summary.json')))

if __name__=='__main__':main()
