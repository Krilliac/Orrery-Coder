"""Reserve a fixed provider-dev source-family test subset before primary fitting."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import sysconfig

H=Path(__file__).resolve().parent;ROUND=H.parent;ROOT=Path('D:/CodexScratch/orrery-coder-20261201')
SALT='round08-provider-dev-reservation-v1'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def rows(p):return [json.loads(line)for line in p.read_text(encoding='utf8').splitlines()if line.strip()]


def write(p,obj):p.write_text(json.dumps(obj,indent=2)+'\n',encoding='utf8',newline='\n')


def jsonl(p,items):
    with p.open('x',encoding='utf8',newline='\n')as stream:
        for row in items:stream.write(json.dumps(row,ensure_ascii=False)+'\n')


def proposer():
    spec=importlib.util.spec_from_file_location('frozen_r08_proposals',ROUND/'proposals.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def fit():
    base=H/'v1';out=H/'fit-v1';out.mkdir(parents=True,exist_ok=False)
    audit=json.loads((base/'AUDIT.json').read_text());assert audit['passed']
    cases=rows(base/'cases-dev.jsonl');families={r['family']for r in cases}
    assert len(cases)==len(families)==40
    ordered=sorted(families,key=lambda family:hashlib.sha256((SALT+family).encode()).hexdigest())
    reserved=set(ordered[:24]);selection=families-reserved
    assert len(reserved)==24 and len(selection)==16
    for name in ('cases-train.jsonl','ranker-train.jsonl'):
        shutil.copyfile(base/name,out/name)
    shutil.copyfile(base/'tool-train.jsonl',out/'train.jsonl')
    jsonl(out/'dev.jsonl',[r for r in rows(base/'tool-dev.jsonl')if r['family']in selection])
    jsonl(out/'cases-dev.jsonl',[r for r in cases if r['family']in selection])
    all_rank=[r for r in rows(base/'ranker-dev-all.jsonl')if r['family']in selection]
    jsonl(out/'ranker-dev-all.jsonl',all_rank)
    jsonl(out/'ranker-dev.jsonl',[r for r in all_rank if r['ranker_pairwise_loss_eligible']])
    train=rows(out/'cases-train.jsonl');assert {r['family']for r in train}.isdisjoint(families)
    assert {r['source_identity']for r in train}.isdisjoint(r['source_identity']for r in cases)
    module=proposer();public=[]
    for case in cases:
        if case['family']not in reserved:continue
        candidates=module.propose(case['source'],12)
        public.append({k:case[k]for k in ('id','family','source_identity','request','path','source','tests')})
        public[-1]['candidates']=[{'source':r['source'],'source_sha256':r['source_sha256']}for r in candidates]
    write(H/'indomain-input.json',{'purpose':'supplementary test only, never checkpoint selection','generator_sha256':sha(ROUND/'proposals.py'),'proposal_k':12,'reference_insertion':False,'groups':public})
    split={'sealed':True,'salt':SALT,'rule':'Sort original-provider-dev normalized reference family IDs by SHA256(salt+family), reserve the first24 before checking coverage or fitting. Remaining16 are primary model-selection dev. No case-based cherry-picking.','provider_dev_total':40,'reserved_families':sorted(reserved),'selection_dev_families':sorted(selection),'reserved_source_ids':[r['source_identity']for r in cases if r['family']in reserved],'selection_dev_source_ids':[r['source_identity']for r in cases if r['family']in selection],'primary_model_access':'Only fit-v1 train/dev files; do not consume base v1 dev40 files. Withheld labels stay on CPU scoring host.','base_manifest_sha256':sha(base/'manifest.json'),'base_audit_sha256':sha(base/'AUDIT.json'),'input_sha256':sha(H/'indomain-input.json')}
    write(H/'SPLIT.json',split)
    manifest={'sealed':True,'native_train_rows':len(rows(out/'train.jsonl')),'native_dev_rows':len(rows(out/'dev.jsonl')),'ranker_train_groups':len(rows(out/'ranker-train.jsonl')),'ranker_selection_dev_groups':len(all_rank),'ranker_pairwise_selection_dev_groups':sum(r['ranker_pairwise_loss_eligible']for r in all_rank),'ranker_selection_dev_groups_with_correct_candidate':sum(any(c['correct']for c in r['candidates'])for r in all_rank),'withheld_test_families':24,'split_manifest_sha256':sha(H/'SPLIT.json'),'generator_sha256':sha(ROUND/'proposals.py'),'files':{p.name:sha(p)for p in out.iterdir()if p.is_file()},'label_contract':'Train uses verified source-training labels; selection-dev16 only for primary choice. Supplementary in-domain test24 never enters fitting/model selection. All generic dev pools have no gold insertion.'}
    write(out/'manifest.json',manifest)
    print('FIT_FROZEN',json.dumps(manifest),flush=True)


def label():
    target=H/'indomain-outcomes.json'
    if target.exists():raise FileExistsError('Preserve supplementary outcomes')
    os.environ.update(CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',RAYON_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    if not os.environ.get('PROCESSOR_ARCHITECTURE')and sysconfig.get_platform()=='win-amd64':os.environ['PROCESSOR_ARCHITECTURE']='AMD64'
    sys.path.insert(0,str(ROOT/'worktree'));sys.path.append(str(ROOT/'eval/wasm/runtime-env/Lib/site-packages'))
    from orrery.wasm_python_eval import WasmPythonJudge
    inputs=json.loads((H/'indomain-input.json').read_text());split=json.loads((H/'SPLIT.json').read_text())
    assert sha(H/'indomain-input.json')==split['input_sha256']and sha(ROUND/'proposals.py')==inputs['generator_sha256']
    cases={r['id']:r for r in rows(H/'v1/cases-dev.jsonl')};module=proposer();results=[];resources=0
    judge=WasmPythonJudge(ROOT/'eval/wasm/runtime',seconds=1.0,fuel=3_000_000_000,memory_mib=192,output_bytes=1600)
    try:
        for group in inputs['groups']:
            case=cases[group['id']];assert case['family']in split['reserved_families']
            assert group['candidates']==[{'source':r['source'],'source_sha256':r['source_sha256']}for r in module.propose(group['source'],12)]
            assert judge.check(case['reference'],case['tests']+case['extra_tests'])['passed']
            labels=[]
            for candidate in group['candidates']:
                p=judge.check(candidate['source'],case['tests']);e=judge.check(candidate['source'],case['extra_tests'])if case['extra_tests']else p
                limited=p['status']not in {'passed','failed'}or e['status']not in {'passed','failed'};resources+=limited
                labels.append({'source_sha256':candidate['source_sha256'],'correct':p['passed']and e['passed'],'public_passed':p['passed'],'extra_passed':e['passed'],'public_status':p['status'],'extra_status':e['status'],'resource_limited':limited})
            results.append({'id':case['id'],'family':case['family'],'source_identity':case['source_identity'],'reference_sha256':hashlib.sha256(case['reference'].encode()).hexdigest(),'public_tests_sha256':hashlib.sha256(json.dumps(case['tests']).encode()).hexdigest(),'extra_tests_sha256':hashlib.sha256(json.dumps(case['extra_tests']).encode()).hexdigest(),'candidates':labels,'oracle_covered':any(r['correct']for r in labels)})
    finally:judge.close()
    outcome={'sealed':True,'purpose':'CPU-only supplementary test labels; never primary model selection or training','input_sha256':sha(H/'indomain-input.json'),'split_manifest_sha256':sha(H/'SPLIT.json'),'generator_sha256':inputs['generator_sha256'],'cases':results,'groups':len(results),'candidates':sum(len(r['candidates'])for r in results),'oracle_covered_groups':sum(r['oracle_covered']for r in results),'impossible_groups_for_this_fixed_pool':sum(not r['oracle_covered']for r in results),'resource_limited_candidates':resources,'gold_insertion':False,'provider_test_limit':'Agreement with original source-provider public+extra checks; no independent mathematical-oracle claim.'}
    write(target,outcome);print('INDOMAIN_LABELLED',json.dumps({k:outcome[k]for k in ('groups','candidates','oracle_covered_groups','impossible_groups_for_this_fixed_pool','resource_limited_candidates')}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=('fit','label'));args=parser.parse_args()
    fit()if args.mode=='fit'else label()
