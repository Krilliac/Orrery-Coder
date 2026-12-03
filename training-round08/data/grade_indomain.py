"""CPU-only fixed supplementary-pool grading; never load or rescore a model."""
from pathlib import Path
import argparse
from collections import Counter
import hashlib
import json
import math
import os
import sys
import sysconfig
import tempfile

H=Path(__file__).resolve().parent
ROOT=Path('D:/CodexScratch/orrery-coder-20261201')


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def text_sha(text):return hashlib.sha256(text.encode()).hexdigest()
def read(path):return json.loads(path.read_text(encoding='utf8'))
def lines(path):return [json.loads(line)for line in path.read_text(encoding='utf8').splitlines()if line.strip()]


def write_new(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf8',newline='\n')as stream:stream.write(json.dumps(value,indent=2)+'\n')


def choose(order,labels,k):
    considered=order[:k]
    if not considered:return {'selected_index':None,'fallback':True,'public_passed':False,'extra_passed':False,'correct':False,'top_k_oracle':False}
    index=next((i for i in considered if labels[i]['public_passed']),considered[0])
    return {'selected_index':index,'fallback':not any(labels[i]['public_passed']for i in considered),
        'public_passed':labels[index]['public_passed'],'extra_passed':labels[index]['extra_passed'],
        'correct':labels[index]['correct'],'top_k_oracle':any(labels[i]['correct']for i in considered)}


def summary(records):
    return {'groups':len(records),'correct':sum(r['correct']for r in records),'public_passed':sum(r['public_passed']for r in records),
        'extra_passed':sum(r['extra_passed']for r in records),'public_false_accepts':sum(r['public_passed']and not r['extra_passed']for r in records),
        'no_public_pass_fallbacks':sum(r['fallback']for r in records),'top_k_oracle_covered':sum(r['top_k_oracle']for r in records)}


def named_paths(items):
    result={}
    for item in items:
        name,sep,path=item.partition('=')
        if not sep or not name or name in result:raise ValueError('Expected unique name=path arguments')
        result[name]=Path(path)
    return result


def ranker(args):
    inputs=read(args.input);private=read(args.outcomes);input_hash=sha(args.input)
    assert private['input_sha256']==input_hash and inputs['generator_sha256']==private['generator_sha256']
    groups=inputs['groups'];ids={g['id']for g in groups};labels={r['id']:r for r in private['cases']}
    assert len(ids)==len(groups)==24 and set(labels)==ids
    for group in groups:
        cs=group['candidates'];ls=labels[group['id']]['candidates'];assert len(cs)==len(ls)
        for c,label in zip(cs,ls):
            assert text_sha(c['source'])==c['source_sha256']==label['source_sha256']
            assert label['correct']==(label['public_passed']and label['extra_passed'])
    orders={'fixed_input_order':{g['id']:list(range(len(g['candidates'])))for g in groups},
            'fixed_source_hash_order':{g['id']:sorted(range(len(g['candidates'])),key=lambda i:g['candidates'][i]['source_sha256'])for g in groups}}
    receipts=named_paths(args.receipt);provenance={}
    for name,path in named_paths(args.scores).items():
        assert name not in orders
        raw=lines(path);data={r['id']:r for r in raw};assert len(data)==len(raw)and set(data)==ids
        order={}
        for group in groups:
            row=data[group['id']];values=row['scores'];expected=[c['source_sha256']for c in group['candidates']]
            assert row['input_sha256']==input_hash and row['source_sha256']==expected
            assert len(values)==len(expected)and all(type(v)in (int,float)and math.isfinite(v)for v in values)
            indices=sorted(range(len(values)),key=lambda i:(-values[i],i))
            if 'order'in row:assert row['order']==indices
            if 'serialized_sha256'in row:assert len(row['serialized_sha256'])==len(values)and all(isinstance(v,str)and len(v)==64 for v in row['serialized_sha256'])
            order[group['id']]=indices
        orders[name]=order;provenance[name]={'score_file_sha256':sha(path),'rows':len(raw),'input_and_candidate_hashes_verified':True,'model_scores_recomputed':False}
        if name in receipts:
            receipt=read(receipts[name]);assert receipt['input_sha256']==input_hash
            assert receipt.get('output_sha',receipt.get('output_sha256'))==sha(path)
            provenance[name]['receipt_sha256']=sha(receipts[name]);provenance[name]['head_sha256']=receipt.get('head_sha',receipt.get('head_sha256'))
    per_case={};systems={}
    for name,system_orders in orders.items():
        per_case[name]=[]
        for group in groups:
            ls=labels[group['id']]['candidates'];results={str(k):choose(system_orders[group['id']],ls,k)for k in (1,2,4)}
            per_case[name].append({'id':group['id'],'results':results})
        systems[name]={('top1'if k==1 else'public_select_top'+str(k)):summary([r['results'][str(k)]for r in per_case[name]])for k in (1,2,4)}
    report={'complete':True,'mode':'fixed_candidate_ranker','groups':len(groups),'candidates':sum(len(g['candidates'])for g in groups),
        'full_pool_oracle_covered':sum(any(c['correct']for c in labels[g['id']]['candidates'])for g in groups),
        'full_pool_no_correct_candidate':sum(not any(c['correct']for c in labels[g['id']]['candidates'])for g in groups),
        'full_pool_no_public_pass_candidate':sum(not any(c['public_passed']for c in labels[g['id']]['candidates'])for g in groups),
        'systems':systems,'per_case':per_case,'score_provenance':provenance,'input_sha256':input_hash,'outcomes_sha256':sha(args.outcomes),'grader_sha256':sha(Path(__file__)),
        'selection':'Descending scores, stable original-index ties; choose first public pass within topK, else top-ranked fallback. Extra correctness never selects candidates. All24 groups remain in denominator.',
        'limits':'Supplementary diagnostic only, never model choice. Correct means passed source-provider public+extra assertions. Serialized token hashes are recorded but not recomputed; no model rescoring.'}
    write_new(args.out,report);print(json.dumps({k:report[k]for k in ('groups','full_pool_oracle_covered','full_pool_no_correct_candidate','systems')}))


def runtime():
    os.environ.update(CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',RAYON_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    if not os.environ.get('PROCESSOR_ARCHITECTURE')and sysconfig.get_platform()=='win-amd64':os.environ['PROCESSOR_ARCHITECTURE']='AMD64'
    sys.path.insert(0,str(ROOT/'worktree'));sys.path.append(str(ROOT/'eval/wasm/runtime-env/Lib/site-packages'))
    from orrery.wasm_python_eval import WasmPythonJudge
    from orrery.workspace_tools import WorkspaceTools
    from orrery.tool_protocol import parse_action
    return WasmPythonJudge,WorkspaceTools,parse_action


def native(args):
    WasmPythonJudge,WorkspaceTools,parse_action=runtime()
    public=read(args.input);ids={r['id']for r in public};assert len(public)==len(ids)==24
    from jinja2 import Environment
    from tokenizers import Tokenizer
    tokenizer_dir=H.parents[1]/'repair-round06/base-release'
    tokenizer=Tokenizer.from_file(str(tokenizer_dir/'tokenizer.json'))
    template=Environment().from_string((tokenizer_dir/'chat_template.jinja').read_text())
    prompt_hashes={}
    for case in public:
        rendered=template.render(messages=case['messages'],add_generation_prompt=True,bos_token='<bos>',eos_token='<eos>')
        prefix=tokenizer.encode(rendered,add_special_tokens=False).ids
        prompt_hashes[case['id']]=hashlib.sha256(json.dumps(prefix).encode()).hexdigest()
    streams={};source_hashes={}
    for name,path in (('start',args.start),('weighted',args.weighted)):
        raw=lines(path);data={r['id']:r for r in raw};assert len(data)==len(raw)and set(data)==ids
        assert all(isinstance(r.get('candidates'),list)and r['candidates']for r in raw)
        streams[name]=data;source_hashes[name]=sha(path)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    selection_path=args.out.with_suffix('.selection.json')
    if selection_path.exists()or args.out.exists():raise FileExistsError('Preserve scoring outputs')
    judge=WasmPythonJudge(ROOT/'eval/wasm/runtime',seconds=1.0,fuel=3_000_000_000,memory_mib=192,output_bytes=1600)
    prepared={};calls=0
    try:
        with tempfile.TemporaryDirectory(dir=args.out.parent,prefix='native-paired-')as temporary:
            for arm,data in streams.items():
                prepared[arm]=[]
                for case in public:
                    record=data[case['id']]
                    if 'family'in record:assert record['family']==case['family']
                    if 'prompt_token_sha256'in record:assert record['prompt_token_sha256']==prompt_hashes[case['id']]
                    candidates=[]
                    for index,candidate in enumerate(record['candidates'][:4]):
                        text=candidate if isinstance(candidate,str)else candidate.get('text','')
                        work=Path(temporary)/arm/case['id']/str(index)
                        assert work.resolve().is_relative_to(Path(temporary).resolve())
                        work.mkdir(parents=True)
                        file=work/case['path'];assert file.resolve().is_relative_to(work.resolve())
                        file.parent.mkdir(parents=True,exist_ok=True);file.write_bytes(case['source'].encode())
                        valid=False;executed=False;error=None
                        try:
                            action=parse_action(text)
                            if action['tool']=='edit':
                                receipt=WorkspaceTools(work,allowed_files=[case['path']]).run(action);valid=receipt['ok'];executed=valid
                            elif action['tool']=='final':valid=True
                            else:error='unsupported_nonedit_action'
                        except Exception as failure:error=type(failure).__name__
                        code=file.read_bytes().decode('utf8');result=judge.check(code,case['tests']);calls+=1
                        candidates.append({'index':index,'source':code,'source_sha256':text_sha(code),'text_sha256':text_sha(text),
                            'valid_action':valid,'edit_executed':executed,'source_changed':code!=case['source'],'error':error,
                            'public_passed':valid and result['passed'],'public_status':result['status']})
                    public_labels=[{'public_passed':c['public_passed'],'extra_passed':False,'correct':False}for c in candidates]
                    chosen={str(k):choose(list(range(len(candidates))),public_labels,k)['selected_index']for k in (1,2,4)}
                    prepared[arm].append({'id':case['id'],'family':case['family'],'candidates':candidates,'public_selected_indices':chosen})
            # Durable public-only choices are written before extra assertions load.
            selection={'complete':True,'input_sha256':sha(args.input),'candidate_files_sha256':source_hashes,'extra_assertions_loaded':False,'arms':prepared}
            write_new(selection_path,selection)
            private={r['id']:r for r in lines(args.cases)}
            results={};per_case={}
            for arm,records in prepared.items():
                per_case[arm]=[]
                for row in records:
                    case=next(c for c in public if c['id']==row['id']);secret=private[row['id']]
                    assert secret['source']==case['source']and secret['tests']==case['tests']
                    labels=[]
                    for candidate in row['candidates']:
                        extra=judge.check(candidate['source'],secret['extra_tests']);calls+=1
                        labels.append({'public_passed':candidate['public_passed'],'extra_passed':extra['passed'],'correct':candidate['public_passed']and extra['passed']})
                    methods={}
                    for k in (1,2,4):
                        chosen=choose(list(range(len(labels))),labels,k)
                        assert chosen['selected_index']==row['public_selected_indices'][str(k)]
                        methods[str(k)]=chosen
                    per_case[arm].append({'id':row['id'],'results':methods,'full_native_pool_oracle':any(v['correct']for v in labels),
                        'valid_actions':sum(v['valid_action']for v in row['candidates']),'changed_sources':sum(v['source_changed']for v in row['candidates'])})
                results[arm]={('greedy_top1'if k==1 else'public_select_top'+str(k)):summary([r['results'][str(k)]for r in per_case[arm]])for k in (1,2,4)}
            transitions={}
            first={r['id']:r for r in per_case['start']};second={r['id']:r for r in per_case['weighted']}
            for k in ('1','2','4'):
                transitions[k]={'improved':[i for i in ids if not first[i]['results'][k]['correct']and second[i]['results'][k]['correct']],
                    'harmed':[i for i in ids if first[i]['results'][k]['correct']and not second[i]['results'][k]['correct']]}
            report={'complete':True,'mode':'paired_native_start_weighted','groups':24,'arms':results,'per_case':per_case,'paired_transitions':transitions,
                'input_sha256':sha(args.input),'candidate_files_sha256':source_hashes,'public_selection_sha256':sha(selection_path),'extra_case_file_sha256':sha(args.cases),
                'wasi_calls':calls,'selection':'First public pass within firstK (K1/2/4), else greedy. Private extra assertions loaded only after durable public choices. All24 cases, including invalid/out-of-grammar proposals, remain in denominator.',
                'model_rescoring':False,'gpu_used':False,'grader_sha256':sha(Path(__file__)),'limits':'Supplementary fixed provider-dev source-derived test, never primary model choice. Source-provider assertion agreement is not independent mathematical correctness.'}
            write_new(args.out,report);print(json.dumps({'groups':24,'arms':results,'paired_transitions':transitions}))
    finally:judge.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__);commands=parser.add_subparsers(dest='mode',required=True)
    p=commands.add_parser('ranker');p.add_argument('--input',type=Path,default=H/'indomain-input.json');p.add_argument('--outcomes',type=Path,default=H/'indomain-outcomes.json')
    p.add_argument('--scores',action='append',default=[],help='name=score.jsonl');p.add_argument('--receipt',action='append',default=[],help='name=receipt.json');p.add_argument('--out',type=Path,required=True)
    p=commands.add_parser('native');p.add_argument('--input',type=Path,default=H/'indomain-native-public.json');p.add_argument('--cases',type=Path,default=H/'v1/cases-dev.jsonl')
    p.add_argument('--start',type=Path,required=True);p.add_argument('--weighted',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();ranker(args)if args.mode=='ranker'else native(args)


if __name__=='__main__':main()
