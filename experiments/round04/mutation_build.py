"""Create WASI-proven compact repair tutoring from existing training functions."""
from __future__ import annotations
import ast, collections, copy, difflib, hashlib, json, os, re, sys, tempfile, time
from pathlib import Path

import argparse
_parser=argparse.ArgumentParser(description=__doc__)
_parser.add_argument('--repo',type=Path,default=Path.cwd())
_parser.add_argument('--source-root',type=Path,required=True,help='Verified instruct-03 training input directory')
_parser.add_argument('--assets',type=Path,required=True,help='Local eval asset root containing wasm/runtime')
_parser.add_argument('--out',type=Path,required=True)
_cfg=_parser.parse_args()
HERE=_cfg.out.resolve()
HERE.mkdir(parents=True,exist_ok=True)
REPO=_cfg.repo.resolve()
INPUT=_cfg.source_root.resolve()
ASSETS=_cfg.assets.resolve()
os.environ.update(CUDA_VISIBLE_DEVICES='-1',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',RAYON_NUM_THREADS='1')
sys.path.insert(0,str(REPO))
sys.path.append(str(ASSETS/'wasm/runtime-env/Lib/site-packages'))
from orrery.wasm_python_eval import WasmPythonJudge
from orrery.workspace_tools import WorkspaceTools
from orrery.tool_protocol import TOOL_SYSTEM, wire, observation_content, parse_action

def sha(data):
    return hashlib.sha256(data if isinstance(data,bytes) else data.encode('utf8')).hexdigest()

def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n',encoding='utf8')

def compact(code):
    tree=ast.parse(code)
    if len(tree.body)!=1 or not isinstance(tree.body[0],ast.FunctionDef):return None
    fn=tree.body[0]
    if fn.decorator_list or fn.args.defaults or fn.args.kw_defaults:return None
    if fn.body and isinstance(fn.body[0],ast.Expr) and isinstance(fn.body[0].value,ast.Constant) and isinstance(fn.body[0].value.value,str):fn.body.pop(0)
    for n in ast.walk(tree):
        if isinstance(n,(ast.Import,ast.ImportFrom,ast.ClassDef,ast.AsyncFunctionDef,ast.Global,ast.Nonlocal,ast.With,ast.Try,ast.Raise,ast.Lambda)):return None
        if isinstance(n,ast.Name) and (n.id.startswith('__') or n.id in {'exec','eval','open','compile','globals','locals','input','getattr','setattr','__import__'}):return None
        if isinstance(n,ast.Attribute) and (n.attr.startswith('__') or n.attr in {'read','write','unlink','system','popen','spawn','remove','mkdir','rmdir','connect','send','recv'}):return None
        if isinstance(n,ast.FunctionDef):n.returns=None
        if isinstance(n,ast.arg):n.annotation=None
    result=ast.unparse(tree)+'\n'
    return result if len(result)<=760 and len(list(ast.walk(tree)))<=160 else None

def group(code):
    tree=ast.parse(code)
    binding=[]
    for n in ast.walk(tree):
        if isinstance(n,ast.FunctionDef):binding.append(n.name)
        if isinstance(n,ast.arg):binding.append(n.arg)
        if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Store):binding.append(n.id)
    mapping={n:'v'+str(i) for i,n in enumerate(dict.fromkeys(binding))}
    for n in ast.walk(tree):
        if isinstance(n,ast.Name):n.id=mapping.get(n.id,n.id)
        if isinstance(n,ast.arg):n.arg=mapping[n.arg]
        if isinstance(n,ast.FunctionDef):n.name=mapping[n.name]
        if isinstance(n,ast.Constant):n.value='CONST'
    return sha(ast.dump(tree,include_attributes=False))

def variants(code):
    tree=ast.parse(code);nodes=list(ast.walk(tree));ops={ast.Eq:ast.NotEq,ast.NotEq:ast.Eq,ast.Lt:ast.LtE,ast.LtE:ast.Lt,ast.Gt:ast.GtE,ast.GtE:ast.Gt,ast.In:ast.NotIn,ast.NotIn:ast.In}
    choices=[]
    for i,n in enumerate(nodes):
        if isinstance(n,ast.Compare):
            for j,op in enumerate(n.ops):
                if type(op) in ops:choices.append((i,'compare',j))
        elif isinstance(n,ast.BinOp) and isinstance(n.op,(ast.Add,ast.Sub,ast.Mult)):choices.append((i,'binary',0))
        elif isinstance(n,ast.Constant) and type(n.value) in (int,bool) and n.value in (0,1,True,False):choices.append((i,'constant',0))
        elif isinstance(n,ast.If):choices.append((i,'condition',0))
    choices.sort(key=lambda x:sha(code+str(x)))
    for i,kind,j in choices[:5]:
        new=copy.deepcopy(tree);node=list(ast.walk(new))[i]
        if kind=='compare':node.ops[j]=ops[type(node.ops[j])]()
        if kind=='binary':node.op=ast.Sub() if isinstance(node.op,(ast.Add,ast.Mult)) else ast.Add()
        if kind=='constant':node.value=not node.value if type(node.value)is bool else 1-node.value
        if kind=='condition':node.test=ast.UnaryOp(op=ast.Not(),operand=node.test)
        changed=ast.unparse(ast.fix_missing_locations(new))+'\n'
        oldlines=changed.splitlines(keepends=True);newlines=code.splitlines(keepends=True)
        sm=difflib.SequenceMatcher(a=oldlines,b=newlines,autojunk=False)
        diffs=[x for x in sm.get_opcodes() if x[0]!='equal']
        if len(diffs)!=1:continue
        _,a,b,c,d=diffs[0];old=''.join(oldlines[a:b]);fix=''.join(newlines[c:d])
        if not old or old==fix or changed.count(old)!=1 or max(len(old),len(fix))>180:continue
        yield changed,old,fix,kind

def main():
    began=time.monotonic();deadline=began+18*60
    root=INPUT
    receipts={}
    for line in(root/'receipts.jsonl').open(encoding='utf8'):
        j=json.loads(line);r=j['receipt']
        if r['split']=='train':receipts[r['id']]=(j['sha256'],r)
    judge=WasmPythonJudge(ASSETS/'wasm/runtime',seconds=.9,fuel=3000000000,memory_mib=192,output_bytes=1800)
    stats=collections.Counter();groups=set();accepted=[];allrows=[]
    for name in ('train.jsonl','validation.jsonl','qa.jsonl'):
        prior=HERE/name
        if prior.exists() and prior.stat().st_size:raise RuntimeError('Preserve existing productive output '+name)
    files={s:(HERE/(s+'.jsonl')).open('w',encoding='utf8') for s in ('train','validation')}
    qafile=(HERE/'qa.jsonl').open('w',encoding='utf8')
    try:
        for line in(root/'train.jsonl').open(encoding='utf8'):
            if len(accepted)>=400 or time.monotonic()>deadline:break
            stats['read']+=1;row=json.loads(line);source=row['source']
            if stats['read']%250==0:print('SCAN',dict(stats),'seconds',round(time.monotonic()-began,1),flush=True)
            if source.get('split')!='train' or not source.get('host_verified'):continue
            info=receipts.get(source.get('row_id'))
            if not info or info[0]!=source['receipt_sha256']:raise ValueError('Receipt/source mismatch')
            teacher=compact(row['response'])
            if teacher is None:stats['source_ineligible']+=1;continue
            gid=group(teacher)
            if gid in groups:stats['duplicate_family']+=1;continue
            tests=info[1]['tests']
            small=list(dict.fromkeys(t.strip() for t in tests if len(t.strip())<=180 and t.strip().startswith('assert ') and '\n'not in t.strip()))
            if len(small)<2:stats['tests_too_long']+=1;continue
            original=judge.check(teacher,tests)
            if not original['passed']:stats['original_recheck_failed']+=1;continue
            selected=None
            for mutant,old,fix,kind in variants(teacher):
                for test in sorted(small,key=len)[:5]:
                    result=judge.check(mutant,[test])
                    if not result['passed'] and result['status']=='failed':
                        selected=(mutant,old,fix,kind,test,result);break
                if selected:break
            if selected is None:stats['no_killed_mutation']+=1;continue
            mutant,old,fix,kind,failtest,killed=selected
            visible=[failtest,next(t for t in small if t!=failtest)]
            if len('\n'.join(visible))>280:stats['visible_limit']+=1;continue
            split='validation' if int(gid[:8],16)%10==0 else 'train'
            label='repair-'+sha(gid+kind)[:18]
            spec=re.sub(r'\s+',' ',row['prompt'].split('Expected interface:')[0]).strip()
            spec=spec[:190].rsplit(' ',1)[0]
            request='Fix the bug in solution.py. '+spec+' Visible checks:\n'+'\n'.join(visible)
            before_calls=[]
            def runner(work):
                result=judge.check((work/'solution.py').read_text(encoding='utf8'),visible)
                before_calls.append(result)
                output=('PASS 2 visible assertions in CPython WASI.' if result['passed'] else 'FAIL visible assertion: '+failtest+'\n'+result.get('output','')[-600:])
                return {'returncode':0 if result['passed']else 1,'stdout':output,'stderr':''}
            with tempfile.TemporaryDirectory(prefix='repair-',dir=HERE) as tmp:
                work=Path(tmp);(work/'solution.py').write_text(mutant,encoding='utf8',newline='\n')
                tools=WorkspaceTools(work,allowed_files=['solution.py'],test_runner=runner,max_output_bytes=1800)
                actions=[{'tool':'read','args':{'path':'solution.py'}},{'tool':'tests','args':{}},
                    {'tool':'edit','args':{'path':'solution.py','old':old,'new':fix}},{'tool':'tests','args':{}},
                    {'tool':'final','args':{'answer':'Changed the incorrect expression and verified both visible assertions with CPython WASI.','confidence':'high','status':'complete'}}]
                msgs=[{'role':'system','content':TOOL_SYSTEM},{'role':'user','content':request}];rows=[];events=[]
                for stage,a in enumerate(actions):
                    encoded=wire(a);assert parse_action(encoded)==a
                    rows.append({'messages':copy.deepcopy(msgs),'response':encoded,'target_format':'tool','source':{
                        'eligible_for_training':split=='train','kind':'wasi-verified-natural-function-single-mutation','group_id':gid,'episode_id':label,
                        'stage':stage,'action':a['tool'],'split':split,'repo':source['repo'],'revision':source['revision'],'row_id':source['row_id'],
                        'source_row_sha256':source['source_row_sha256'],'source_code_sha256':source['code_sha256'],'receipt_sha256':source['receipt_sha256'],
                        'license':source['license'],'independent_correctness':False}})
                    msgs.append({'role':'assistant','content':encoded})
                    if a['tool']!='final':
                        observed=tools.run(a);events.append({'action':a,'observation':observed});msgs.append({'role':'tool','content':observation_content(observed)})
                if before_calls[0]['passed']is not False or before_calls[1]['passed']is not True or (work/'solution.py').read_text(encoding='utf8')!=teacher or not events[0]['observation']['ok'] or not events[2]['observation']['ok']:
                    stats['workspace_recheck_failed']+=1
                    if stats['workspace_recheck_failed']<=2:print('WORKSPACE_SKIP',source['row_id'],json.dumps({'calls':before_calls,'events':events}),flush=True)
                    continue
            groups.add(gid);accepted.append({'id':label,'group':gid,'split':split,'mutation':kind,'teacher_sha256':sha(teacher),'mutant_sha256':sha(mutant),'source':source})
            allrows.extend(rows)
            for r in rows:files[split].write(json.dumps(r,ensure_ascii=False)+'\n')
            files[split].flush()
            qafile.write(json.dumps({'episode':accepted[-1],'teacher_all_supplied_tests':original,'mutant_killed':killed,'visible_tests':visible,'real_workspace_events':events,'source_file_line_sha256':sha(line)},ensure_ascii=False)+'\n');qafile.flush()
            stats['accepted']+=1;stats[split]+=1;stats['mutation_'+kind]+=1
            if len(accepted)%25==0:print('PROGRESS',len(accepted),'seconds',round(time.monotonic()-began,1),dict(stats),flush=True)
        for f in files.values():f.close()
        qafile.close()
        write(HERE/'manifest.json',{'complete':True,'functions':len(accepted),'rows':len(allrows),'counts':dict(stats),'seconds':round(time.monotonic()-began,2),
            'files':{p.name:{'bytes':p.stat().st_size,'sha256':sha(p.read_bytes())}for p in [HERE/'train.jsonl',HERE/'validation.jsonl',HERE/'qa.jsonl']},
            'input_files':{p.name:sha(p.read_bytes())for p in [root/'train.jsonl',root/'receipts.jsonl']},
            'split_policy':'Normalized AST with erased identifiers/constants gives one family, deterministic group hash split; source input train only.',
            'teacher_contract':'Original full supplied tests pass. One AST mutation fails a selected visible assertion. Actual WorkspaceTools receipts show failure, exact edit and passing retest.',
            'provenance':judge.provenance(),'builder_sha256':sha(Path(__file__).read_bytes())})
        print('DONE',len(accepted),len(allrows),flush=True)
    finally:
        judge.close()
        for f in files.values():f.close()
        qafile.close()

if __name__=='__main__':main()
