"""CPU-only predeclared start/short/line public-select, then private assertion grade."""
from pathlib import Path
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import tempfile
from jinja2 import Environment
from tokenizers import Tokenizer

H=Path(__file__).resolve().parent;W=H.parents[2]


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(text):return hashlib.sha256(text.encode()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf8'))
def rows(p):return [json.loads(line)for line in p.read_text(encoding='utf8').splitlines()if line.strip()]


def write_new(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf8',newline='\n')as stream:stream.write(json.dumps(obj,indent=2)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--arm',action='append',required=True,help='start=FILE, short=FILE and line=FILE exactly once each')
    parser.add_argument('--public',type=Path,default=H/'public.json');parser.add_argument('--private',type=Path,default=H/'private.jsonl');parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    arms={}
    for value in args.arm:
        name,sep,path=value.partition('=')
        if not sep or name in arms:raise ValueError('Unique name=prediction.jsonl required')
        arms[name]=Path(path)
    assert set(arms)=={'start','short','line'},'Exactly the three predeclared arms'
    manifest=read(H/'manifest.json');assert sha(args.public)==manifest['files']['public.json']
    public=read(args.public);ids={r['id']for r in public};assert len(ids)==len(public)==28
    assert Counter(r['kind']for r in public)=={'repair':24,'working_control':4}
    spec=importlib.util.spec_from_file_location('prior_cpu_grade',H.parent/'grade_indomain.py');base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
    WasmPythonJudge,WorkspaceTools,parse_action=base.runtime()
    tokenroot=W/'repair-round06/base-release';tokenizer=Tokenizer.from_file(str(tokenroot/'tokenizer.json'))
    template=Environment().from_string((tokenroot/'chat_template.jinja').read_text())
    prompt_hash={}
    for case in public:
        text=template.render(messages=case['messages'],add_generation_prompt=True,bos_token='<bos>',eos_token='<eos>')
        tokens=tokenizer.encode(text,add_special_tokens=False).ids;assert len(tokens)+160<=2048
        prompt_hash[case['id']]=hashlib.sha256(json.dumps(tokens).encode()).hexdigest()
    streams={}
    for name,path in arms.items():
        raw=rows(path);stream={r['id']:r for r in raw}
        assert len(raw)==len(stream)and set(stream)==ids
        assert all(r.get('candidates')for r in raw)
        streams[name]=stream
    selection_path=args.out.with_suffix('.selection.json')
    if args.out.exists()or selection_path.exists():raise FileExistsError('Preserve this single probe result')
    args.out.parent.mkdir(parents=True,exist_ok=True)
    judge=WasmPythonJudge(base.ROOT/'eval/wasm/runtime',seconds=1.0,fuel=3_000_000_000,memory_mib=192,output_bytes=1600)
    prepared={};calls=0
    try:
        with tempfile.TemporaryDirectory(dir=args.out.parent,prefix='anchor-score-')as temporary:
            for arm,stream in streams.items():
                prepared[arm]=[]
                for case in public:
                    record=stream[case['id']]
                    if 'family'in record:assert record['family']==case['family']
                    if 'prompt_token_sha256'in record:assert record['prompt_token_sha256']==prompt_hash[case['id']]
                    candidates=[]
                    for index,item in enumerate(record['candidates'][:4]):
                        text=item if isinstance(item,str)else item.get('text','')
                        work=Path(temporary)/arm/case['id']/str(index);assert work.resolve().is_relative_to(Path(temporary).resolve())
                        file=work/case['path'];assert file.resolve().is_relative_to(work.resolve());file.parent.mkdir(parents=True);file.write_bytes(case['source'].encode())
                        parsed=actionable=edit_requested=groundable=finish=False;error=None;native_count=None;overlap_unique=None
                        try:
                            action=parse_action(text);parsed=True
                            if action['tool']=='edit':
                                actionable=edit_requested=True;old=action['args']['old']
                                native_count=case['source'].count(old)if old else 0
                                position=case['source'].find(old)if old else -1
                                overlap_unique=bool(old)and position>=0 and position==case['source'].rfind(old)
                                receipt=WorkspaceTools(work,allowed_files=[case['path']]).run(action);groundable=receipt['ok']
                                if not groundable:error='anchor_not_unique_or_missing'if native_count!=1 else'workspace_edit_rejected'
                            elif action['tool']=='final':actionable=finish=True
                            else:error='unsupported_one_step_action'
                        except Exception as failure:error=type(failure).__name__
                        code=file.read_bytes().decode();p=judge.check(code,case['tests']);calls+=1
                        valid=groundable or finish
                        candidates.append({'index':index,'source':code,'source_sha256':digest(code),'text_sha256':digest(text),
                            'parsed':parsed,'actionable':actionable,'edit_requested':edit_requested,'groundable_edit':groundable,'valid_finish':finish,
                            'valid_response':valid,'source_changed':code!=case['source'],'noop_edit':groundable and code==case['source'],
                            'native_old_occurrences':native_count,'old_unique_overlap_aware':overlap_unique,'error':error,
                            'public_test_passed':p['passed'],'public_passed':valid and p['passed'],'public_status':p['status']})
                    selected={str(k):next((i for i,c in enumerate(candidates[:k])if c['public_passed']),0)for k in (1,4)}
                    prepared[arm].append({'id':case['id'],'kind':case['kind'],'family':case['family'],'candidates':candidates,'selected_indices':selected})
            write_new(selection_path,{'complete':True,'public_sha256':sha(args.public),'prediction_sha256':{k:sha(v)for k,v in arms.items()},'extra_assertions_loaded':False,'arms':prepared})
            # Private assertion payloads are first loaded after choices are durable.
            assert sha(args.private)==manifest['files']['private.jsonl']
            secrets={r['id']:r for r in rows(args.private)};assert set(secrets)==ids
            details={};totals={}
            for arm,records in prepared.items():
                details[arm]=[];first=Counter()
                for row in records:
                    case=next(c for c in public if c['id']==row['id']);secret=secrets[row['id']]
                    assert case['source']==secret['source']and case['tests']==secret['tests']
                    labels=[]
                    for candidate in row['candidates']:
                        extra=judge.check(candidate['source'],secret['extra_tests']);calls+=1
                        labels.append({'extra_passed':extra['passed'],'extra_status':extra['status'],
                            'behavior_correct':candidate['public_test_passed']and extra['passed'],
                            'protocol_correct':candidate['public_passed']and extra['passed']})
                    methods={}
                    for k in ('1','4'):
                        index=row['selected_indices'][k];candidate=row['candidates'][index];label=labels[index]
                        assert index==next((i for i,c in enumerate(row['candidates'][:int(k)])if c['public_passed']),0)
                        methods[k]={'selected_index':index,'protocol_pass':label['protocol_correct'],'behavior_pass':label['behavior_correct'],
                            'public_pass':candidate['public_passed'],'source_changed':candidate['source_changed'],
                            'damage':row['kind']=='working_control'and candidate['source_changed']and not label['behavior_correct'],
                            'unnecessary_passing_control_edit':row['kind']=='working_control'and candidate['source_changed']and label['behavior_correct'],
                            'control_source_preserved':row['kind']=='working_control'and not candidate['source_changed'],
                            'pool_oracle':any(v['protocol_correct']for v in labels[:int(k)])}
                    head=row['candidates'][0]
                    first.update({row['kind']+'/'+name:int(head[name])for name in ('parsed','actionable','edit_requested','groundable_edit','valid_finish','source_changed','noop_edit')})
                    first[row['kind']+'/anchor_rejected']+=int(head['edit_requested']and not head['groundable_edit'])
                    diagnostics=[{**{k:v for k,v in c.items()if k!='source'},**labels[index]}for index,c in enumerate(row['candidates'])]
                    details[arm].append({'id':row['id'],'kind':row['kind'],'methods':methods,'candidate_diagnostics':diagnostics})
                summary={}
                for kind in ('repair','working_control'):
                    subset=[r for r in details[arm]if r['kind']==kind];summary[kind]={'groups':len(subset)}
                    for k in ('1','4'):
                        summary[kind]['K'+k]={name:sum(r['methods'][k][name]for r in subset)for name in ('protocol_pass','behavior_pass','public_pass','source_changed','damage','unnecessary_passing_control_edit','control_source_preserved','pool_oracle')}
                totals[arm]={'first_action':dict(first),'by_kind':summary,'resource_limited_candidates':sum(c['public_status']not in {'passed','failed'}or c['extra_status']not in {'passed','failed'}for r in details[arm]for c in r['candidate_diagnostics'])}
            report={'complete':True,'single_predeclared_probe':True,'groups':28,'repairs':24,'controls':4,'arms':totals,'per_case':details,
                'public_sha256':sha(args.public),'private_sha256':sha(args.private),'prediction_sha256':{k:sha(v)for k,v in arms.items()},'selection_sha256':sha(selection_path),
                'grader_sha256':sha(Path(__file__)),'shared_cpu_runtime_helper_sha256':sha(H.parent/'grade_indomain.py'),'wasi_calls':calls,
                'definitions':{'actionable':'Parsed edit or final request; no shell/read/test command is executed as a one-step repair.','groundable_edit':'WorkspaceTools accepted the literal edit against the original file; native anchor counts also recorded.','protocol_pass':'Valid edit/final response plus all public and extra assertions pass.','behavior_pass':'Post-response source passes all assertions, independently of JSON validity.','damage':'An already-correct control was changed and then fails any assertion. Invalid responses that leave source unchanged are format failures, not file damage.'},
                'selection':'First valid public-passing proposal within K1/K4, else greedy. Extra checks loaded only after durable selection. No group dropped for malformed/ungroundable/out-of-grammar output.',
                'model_rescoring':False,'gpu_used':False,'never_primary_selection':True}
            write_new(args.out,report);print(json.dumps({'repairs':24,'controls':4,'arms':totals}))
    finally:judge.close()


if __name__=='__main__':main()
