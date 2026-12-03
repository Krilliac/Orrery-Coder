"""Verified structural line-splice repairs; source-family reservations precede execution."""
from pathlib import Path
import ast
from collections import Counter
import copy
import hashlib
import importlib.util
import json
import os
import re
import tempfile
import time

H=Path(__file__).resolve().parent;W=H.parents[1];ROOT=Path('D:/CodexScratch/orrery-coder-20261201')
os.environ.update(CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',RAYON_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',PYTHONDONTWRITEBYTECODE='1')


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj);return obj


old=module('approved_r07_recipe',W/'training-round07/data/build.py')
prior=module('prior_r08_data_recipe',W/'training-round08/data/build.py')
generic=module('frozen_r08_proposer',W/'training-round08/proposals.py')
from orrery.wasm_python_eval import WasmPythonJudge
from orrery.workspace_tools import WorkspaceTools
from orrery.tool_protocol import TOOL_SYSTEM,wire,observation_content

EXCLUDE09=re.compile(r'\bcsv\b|compact.?duration|duration|wildcard|sparse|matrix|ring.?buffer|enqueue|rename.{0,20}keys|coin|currency.?notes|numeric.?template|histogram|bucketiz|integer.?remainder|distribut.{0,20}(?:remain|remainder)|ipv6|escaped.?delimit|interval|logical.?lines|line.?continuation|shortest.{0,20}path|dijkstra|bellman|weighted.?path|bipartite|matching|periodic|period.?length|long.?division|knapsack|lexicographic.?rank|permutation|bresenham|prefix.?cod|huffman|transaction|commit|rollback|natural.?sort|binary.?root|morton|interleav.{0,15}bits|bit.?mask|bit.?field|nest.{0,20}(?:number|parse)|integer.?partition|\bheap\b|monotonic|next.?greater|lattice|backspace|deep.{0,15}dict|dict.{0,15}diff|compensated|kahan|neumaier|ordinal.?suffix|index.?pairs|non.?none|compos.{0,15}function|function.{0,15}compos|divmod|leading.?digit|success.?value|reverse.?map|map.{0,15}revers',re.I)
SEED='round09-source-family-reservation-20261202-v1'


def sha(value):return hashlib.sha256(value.read_bytes()if isinstance(value,Path)else value.encode()).hexdigest()
def write(path,obj):path.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n',encoding='utf8',newline='\n')
def rows(path):
    with path.open(encoding='utf8')as stream:
        for line in stream:
            if line.strip():yield json.loads(line)


def compact(code):
    tree=ast.parse(code)
    functions=[n for n in tree.body if isinstance(n,ast.FunctionDef)]
    if not 1<=len(functions)<=3:return None
    imports={'math','collections','itertools','functools','heapq','statistics','string','decimal','fractions'}
    for node in tree.body:
        if not isinstance(node,(ast.FunctionDef,ast.Import,ast.ImportFrom,ast.Assign,ast.AnnAssign)):return None
        if isinstance(node,ast.Import)and any(a.name not in imports for a in node.names):return None
        if isinstance(node,ast.ImportFrom)and (node.module not in imports or node.level or any(a.name=='*'or a.name.startswith('_')for a in node.names)):return None
        if isinstance(node,(ast.Assign,ast.AnnAssign))and any(isinstance(x,ast.Call)for x in ast.walk(node)):return None
    for node in ast.walk(tree):
        if isinstance(node,(ast.ClassDef,ast.AsyncFunctionDef,ast.Global,ast.Nonlocal,ast.With,ast.Try,ast.Raise,ast.Lambda)):return None
        if isinstance(node,ast.Name)and (node.id.startswith('__')or node.id in {'exec','eval','open','compile','globals','locals','input','getattr','setattr','__import__'}):return None
        if isinstance(node,ast.Attribute)and (node.attr.startswith('__')or node.attr in {'read','write','unlink','system','popen','spawn','mkdir','rmdir','connect','send','recv'}):return None
        if isinstance(node,ast.FunctionDef):
            if node.decorator_list:return None
            node.returns=None
            if node.body and isinstance(node.body[0],ast.Expr)and isinstance(node.body[0].value,ast.Constant)and isinstance(node.body[0].value.value,str):node.body.pop(0)
        if isinstance(node,ast.arg):node.annotation=None
    value=ast.unparse(tree)+'\n'
    return value if len(value)<=2800 and len(list(ast.walk(tree)))<=500 else None


def line_patch(before,after):
    a=before.splitlines(keepends=True);b=after.splitlines(keepends=True);first=0
    while first<min(len(a),len(b))and a[first]==b[first]:first+=1
    tail=0
    while tail<min(len(a)-first,len(b)-first)and a[-tail-1]==b[-tail-1]:tail+=1
    take=len(a)-first-tail;put=''.join(b[first:len(b)-tail if tail else None]);line=first+1
    assert ''.join(a[:first])+put+''.join(a[first+take:])==after
    assert 1<=line<=len(a)+1 and take>=0
    return line,take,put


def variants(code):
    tree=ast.parse(code);lines=code.splitlines(keepends=True);offsets=[0]
    for line in lines:offsets.append(offsets[-1]+len(line))
    result={}
    def add(value,kind):
        if value==code or value in result:return
        try:ast.parse(value)
        except (SyntaxError,ValueError):return
        if not value.endswith('\n'):value+='\n'
        result[value]={'source':value,'kind':kind,'sha256':sha(value)}
    def block(node):return node.lineno-1,node.end_lineno
    def replace_node(node,value):
        a=offsets[node.lineno-1]+len(lines[node.lineno-1].encode()[:node.col_offset].decode())
        b=offsets[node.end_lineno-1]+len(lines[node.end_lineno-1].encode()[:node.end_col_offset].decode())
        return code[:a]+value+code[b:]
    for node in ast.walk(tree):
        if isinstance(node,(ast.Assign,ast.AnnAssign,ast.AugAssign)):
            a,b=block(node);add(''.join(lines[:a]+lines[b:]),'dropped_assignment')
        if isinstance(node,ast.Return):
            a,b=block(node);add(''.join(lines[:a]+lines[b:]),'dropped_return')
        if isinstance(node,ast.If):
            a,b=block(node);add(''.join(lines[:a]+lines[b:]),'dropped_guard')
            if node.body:
                begin,end=node.body[0].lineno-1,node.body[-1].end_lineno
                indentation=node.col_offset;body=''.join(lines[begin:end])
                body_lines=body.splitlines(keepends=True)
                dedented=''.join(line[:indentation]+line[indentation+4:]if line.strip()else line for line in body_lines)
                add(''.join(lines[:a])+dedented+''.join(lines[b:]),'dropped_condition')
        if isinstance(node,ast.Call)and len(node.args)>=1:
            safe=isinstance(node.func,ast.Name)and node.func.id in {'list','tuple','set','sorted','sum','len','str','int','float','bool','abs','min','max','round'}
            safe=safe or isinstance(node.func,ast.Attribute)and node.func.attr in {'copy','lower','upper','strip','rstrip','lstrip'}
            if safe:add(replace_node(node,ast.unparse(node.args[0])),'missing_wrapper_call')
        if isinstance(node,ast.FunctionDef)and len(node.body)>=3 and isinstance(node.body[-1],ast.Return):
            ret=node.body[-1];ra,rb=block(ret)
            earlier=next((n for n in node.body[:-1]if isinstance(n,(ast.For,ast.While,ast.If))),node.body[-2]);ea=earlier.lineno-1
            if ea<ra:
                text=''.join(lines[ra:rb]);add(''.join(lines[:ea])+text+''.join(lines[ea:]),'extra_early_return')
                add(''.join(lines[:ea])+text+''.join(lines[ea:ra])+''.join(lines[rb:]),'misplaced_return')
            for assignment in node.body[:-1]:
                if isinstance(assignment,(ast.Assign,ast.AnnAssign)):
                    aa,ab=block(assignment);text=''.join(lines[aa:ab])
                    add(''.join(lines[:ra])+text+''.join(lines[ra:]),'misplaced_assignment')
                    break
    for item in generic.propose(code,64):
        if item['source']!=code:add(item['source'],item['kind'])
    return list(result.values())


def diagnostic(test):
    try:
        statement=ast.parse(test).body[0]
        value=statement.test
        if not isinstance(statement,ast.Assert)or not isinstance(value,ast.Compare)or len(value.ops)!=1:return None
        op=ast.unparse(ast.Compare(left=ast.Name(id='__r09_observed',ctx=ast.Load()),ops=value.ops,comparators=[ast.Name(id='__r09_expected',ctx=ast.Load())]))
        return '__r09_observed = '+ast.unparse(value.left)+'\n__r09_expected = '+ast.unparse(value.comparators[0])+"\nprint('Observed:', repr(__r09_observed))\nprint('Expected:', repr(__r09_expected))\nassert "+op
    except (SyntaxError,ValueError,AttributeError):return None


def main():
    start=time.monotonic();deadline=start+23*60
    assert not (H/'RESERVATIONS.json').exists(),'One reservation only'
    receipts={r['receipt']['id']:r for r in rows(ROOT/'data/instruct-03/receipts.jsonl')}
    prior_ids=set();prior_families=set();bootstrap_ids=set();bootstrap_families=set();old_dev_ids=set();old_dev_families=set()
    for split in ('train','dev'):
        for case in rows(W/'training-round08/data/v1'/('cases-'+split+'.jsonl')):
            prior_ids.add(case['source_identity']);prior_families.add(case['family'])
            if split=='train':bootstrap_ids.add(case['source_identity']);bootstrap_families.add(case['family'])
            else:old_dev_ids.add(case['source_identity']);old_dev_families.add(case['family'])
    anchor=json.loads((W/'training-round08/data/anchor-followup/SELECTED.json').read_text())
    anchor_ids={r['source_identity']for r in anchor['selected']};anchor_families={r['family']for r in anchor['selected']}
    hold08=json.loads((W/'training-round08/data/SPLIT.json').read_text())
    reserved_ids=anchor_ids|old_dev_ids;reserved_families=anchor_families|old_dev_families
    pools={};static=Counter();input_hashes={}
    for split in ('train','dev'):
        path=W/'training-round07/data/broad-screened'/(split+'.jsonl');input_hashes[str(path)]=sha(path);pool=[]
        for upstream in rows(path):
            info=upstream['source'];sid=info['row_id'];assert info['split']==split
            if sid in reserved_ids or split=='dev'and sid in prior_ids:static['reserved_identity']+=1;continue
            if prior.EXCLUDED.search(upstream['prompt']+'\n'+upstream['response'])or EXCLUDE09.search(upstream['prompt']+'\n'+upstream['response']):static['reserved_domains']+=1;continue
            reference=compact(upstream['response'])
            if reference is None:static['not_static_pure_function']+=1;continue
            family=old.recipe.group(reference)
            if family in reserved_families or split=='dev'and family in prior_families:static['reserved_family']+=1;continue
            receipt=receipts[sid];assert receipt['sha256']==info['receipt_sha256']
            tests=list(dict.fromkeys(t.strip()for t in receipt['receipt']['tests']))
            if not tests:continue
            pool.append({'upstream':upstream,'reference':reference,'family':family,'tests':tests})
        pool.sort(key=lambda r:(r['upstream']['source']['row_id']in bootstrap_ids,sha(SEED+r['upstream']['source']['row_id'])))
        pools[split]=pool
    dev_order=sorted(pools['dev'],key=lambda r:sha(SEED+r['upstream']['source']['row_id']));hold=[];dev=[];dev_seen=set()
    for item in dev_order:
        if item['family']in dev_seen:continue
        dev_seen.add(item['family'])
        (hold if len(hold)<28 else dev).append(item)
    assert len(hold)==28,'Need28 fixed static provider-dev families'
    all_dev_families={r['family']for r in pools['dev']}
    pools['train']=[r for r in pools['train']if r['family']not in all_dev_families]
    write(H/'RESERVATIONS.json',{'sealed_before_execution':True,'predeclaration_sha256':sha(H/'PREDECLARED.json'),'source_files':input_hashes,'static_statistics':dict(static),
        'holdout':[{'source_identity':r['upstream']['source']['row_id'],'family':r['family'],'kind':'repair'if i<24 else'working_control'}for i,r in enumerate(hold)],
        'selection_dev_candidate_identities':[r['upstream']['source']['row_id']for r in dev],'excluded_R08_all_source_ids':sorted(prior_ids|anchor_ids),
        'excluded_R08_all_families':sorted(prior_families|anchor_families),'eligible_train':len(pools['train']),'eligible_dev_after_holdout':len(dev)})
    judge=WasmPythonJudge(ROOT/'eval/wasm/runtime',seconds=1.2,fuel=3_000_000_000,memory_mib=192,output_bytes=1600)
    cache={};stats=Counter();type_counts=Counter();accepted={'train':[],'dev':[]};proof=[];seen=set();train_functions=0;first_sealed=False
    structural={'dropped_assignment','dropped_return','dropped_guard','dropped_condition','missing_wrapper_call','extra_early_return','misplaced_return','misplaced_assignment','missing_term'}
    def check(source,tests):
        key=(sha(source),sha(json.dumps(tests)))
        if key not in cache:cache[key]=judge.check(source,tests)
        return cache[key]
    def evidence(source,visible):
        code=diagnostic(visible[0]);result=check(source,[code])if code else check(source,visible)
        return result['output'][-700:]
    def messages(case,temporary):
        work=Path(temporary)/case['id'];file=work/case['path'];file.parent.mkdir(parents=True,exist_ok=True);file.write_bytes(case['source'].encode())
        def runner(root):
            result=check((root/case['path']).read_bytes().decode(),case['tests'])
            return {'returncode':0 if result['passed']else 1,'stdout':case['public_evidence'],'stderr':''}
        tools=WorkspaceTools(work,allowed_files=[case['path']],test_runner=runner)
        rd={'tool':'read','args':{'path':case['path']}};tr={'tool':'tests','args':{}}
        ro=tools.run(rd);to=tools.run(tr)
        assert ro['ok']and to['returncode']==(0 if case['keep']else 1)
        return [{'role':'system','content':TOOL_SYSTEM},{'role':'user','content':case['request']},{'role':'assistant','content':wire(rd)},
                {'role':'tool','content':observation_content(ro)},{'role':'assistant','content':wire(tr)},{'role':'tool','content':observation_content(to)}]
    def make(item,split,temporary,control=False,holdout=False):
        info=item['upstream']['source'];sid=info['row_id'];ref=item['reference'];tests=item['tests']
        good=check(ref,tests)
        if good['status']!='passed':stats['reference_failed']+=1;return None
        fault='none';source=ref;public=[tests[0]];bad=None
        if not control:
            choices=variants(ref);choices.sort(key=lambda r:(type_counts[r['kind']]/(3 if r['kind']in structural else 1),sha(SEED+sid+r['sha256'])))
            selected=None
            for candidate in choices[:30]:
                result=check(candidate['source'],tests)
                if result['status']!='failed':continue
                for assertion in tests:
                    fail=check(candidate['source'],[assertion])
                    if fail['status']=='failed':selected=(candidate,assertion,fail);break
                if selected:break
            if selected is None:stats['no_verified_fault']+=1;return None
            mutant,assertion,bad=selected;source=mutant['source'];fault=mutant['kind'];public=[assertion];type_counts[fault]+=1
        else:bad=check(source,public)
        extra=[t for t in tests if t not in public];line,take,put=(1,0,'')if control else line_patch(source,ref)
        assert source.endswith('\n')and ref.endswith('\n')and'\r'not in source
        rebuilt=''.join(source.splitlines(keepends=True)[:line-1])+put+''.join(source.splitlines(keepends=True)[line-1+take:])
        assert rebuilt.encode()==ref.encode()and check(rebuilt,tests)['passed']
        case_id='r09-'+('keep-'if control else'fix-')+sha(sid+sha(source))[:20]
        result_text=evidence(source,public)
        req='Inspect solution.py against the task and visible assertion. Change only if necessary. '+item['upstream']['prompt'].split('Expected interface:')[0].strip()+'\nVisible assertion:\n'+public[0]
        case={'id':case_id,'family':item['family'],'source_identity':sid,'split':split,'kind':'working_control'if control else'repair','keep':control,
            'request':req,'path':'solution.py','source':source,'tests':public,'reference':ref,'target_line':line,'take':take,'put':put,
            'target_lines':[]if control else[line],'target_span_lines':list(range(line,line+take))if take else[],'extra_tests':extra,'fault_kind':fault,
            'public_evidence':result_text,'source_provenance':info,'previously_R08_bootstrap':sid in bootstrap_ids,'holdout':holdout}
        case['messages']=messages(case,temporary)
        proof.append({'id':case_id,'family':case['family'],'source_identity':sid,'split':split,'keep':control,'fault_kind':fault,'target_line':line,'take':take,
            'put_sha256':sha(put),'source_sha256':sha(source),'reference_sha256':sha(ref),'reference_all_checks':good,'public_check':bad,'byte_exact_splice':True})
        return case
    def seal(tag,train,development):
        out=H/tag;out.mkdir(parents=True,exist_ok=False);files={}
        for split,items in (('train',train),('dev',development)):
            path=out/(split+'.jsonl')
            with path.open('x',encoding='utf8',newline='\n')as stream:
                for item in items:stream.write(json.dumps(item,ensure_ascii=False)+'\n')
            files[path.name]=sha(path)
        ids={r['id']for r in train+development}
        write(out/'proof.json',[r for r in proof if r['id']in ids]);files['proof.json']=sha(out/'proof.json')
        manifest={'sealed':True,'tag':tag,'rows':{'train':len(train),'dev':len(development)},'source_functions':{s:len({r['family']for r in items})for s,items in (('train',train),('dev',development))},
            'repairs':{s:sum(not r['keep']for r in items)for s,items in (('train',train),('dev',development))},'controls':{s:sum(r['keep']for r in items)for s,items in (('train',train),('dev',development))},
            'fault_kinds':dict(Counter(r['fault_kind']for r in train if not r['keep'])),'new_train_source_vs_R08_bootstrap':len({r['source_identity']for r in train if not r['previously_R08_bootstrap']}),
            'splice_contract':'1-based original complete-line boundary; take lines replaced by put; EOF N+1 insertion; empty put deletion. Controls keep=True,target_lines=[] and identity splice1/0/empty. Strict locator target_lines=[target_line], never broad span interior.',
            'source_split':'Original provider train/dev only, disjoint normalized reference module AST families/source IDs. Original R08 all500 excluded from dev; original R08 dev40 and anchor28 reserved everywhere.','source_semantics':'Historical approved code corpus. New fault structure is verified, not a claim of novel abstract algorithms. Provider test agreement is not independent mathematical correctness.',
            'files':files,'reservation_sha256':sha(H/'RESERVATIONS.json'),'builder_sha256':sha(Path(__file__)),'seconds':round(time.monotonic()-start,2)}
        write(out/'manifest.json',manifest);print('SEALED',json.dumps(manifest),flush=True)
    try:
        with tempfile.TemporaryDirectory(dir=H,prefix='r09-work-')as temporary:
            for item in dev:
                if len({r['family']for r in accepted['dev']})>=40:break
                if item['family']in seen:continue
                case=make(item,'dev',temporary)
                if not case:continue
                accepted['dev'].append(case);seen.add(item['family'])
                if len([r for r in accepted['dev']if not r['keep']])%5==0:accepted['dev'].append(make(item,'dev',temporary,True))
            for item in pools['train']:
                if train_functions>=1200 or time.monotonic()>deadline:break
                if item['family']in seen:continue
                case=make(item,'train',temporary)
                if not case:continue
                accepted['train'].append(case);seen.add(item['family']);train_functions+=1
                if train_functions%10==0:accepted['train'].append(make(item,'train',temporary,True))
                if train_functions%50==0:print('VERIFIED',train_functions,'kinds',dict(type_counts),'seconds',round(time.monotonic()-start,1),flush=True)
                if train_functions==500:
                    seal('v1',accepted['train'],accepted['dev']);first_sealed=True;first_ids={r['family']for r in accepted['train']}
            if train_functions>500:seal('v2',[r for r in accepted['train']if r['family']not in first_ids],[])
            elif not first_sealed:seal('v1',accepted['train'],accepted['dev'])
            # Same library/weights for the precommitted source-only holdout,
            # with independent kind balance and no model/coverage conditioning.
            type_counts.clear();held_public=[];held_private=[];hold_failures=[]
            for index,item in enumerate(hold):
                case=make(item,'source_holdout',temporary,index>=24,True)
                if not case:hold_failures.append({'source_identity':item['upstream']['source']['row_id'],'family':item['family']});continue
                held_private.append(case)
                held_public.append({k:case[k]for k in ('id','family','kind','path','source','request','tests','messages')})
            write(H/'source-holdout-public.json',held_public)
            with (H/'source-holdout-private.jsonl').open('x',encoding='utf8',newline='\n')as stream:
                for row in held_private:stream.write(json.dumps(row,ensure_ascii=False)+'\n')
            write(H/'source-holdout-seal.json',{'sealed':True,'repairs':sum(not r['keep']for r in held_private),'controls':sum(r['keep']for r in held_private),'families':len({r['family']for r in held_private}),
                'public_sha256':sha(H/'source-holdout-public.json'),'private_sha256':sha(H/'source-holdout-private.jsonl'),'reservation_sha256':sha(H/'RESERVATIONS.json'),'no_replacement_identities':True,'selection_failures':hold_failures,'fault_kinds':dict(type_counts)})
            print('HOLDOUT_SEALED',sha(H/'source-holdout-public.json'),len(held_public),flush=True)
    finally:judge.close()
    write(H/'BUILD-SUMMARY.json',{'training_source_functions':train_functions,'dev_source_functions':len({r['family']for r in accepted['dev']}),'statistics':dict(stats),'total_seconds':round(time.monotonic()-start,2),'input_hashes':input_hashes,'generator_dependency_sha256':sha(W/'training-round08/proposals.py')})


if __name__=='__main__':main()
