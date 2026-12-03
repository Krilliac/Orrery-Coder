"""One predeclared, fixed-identity provider-dev anchor-confirmation cohort."""
from pathlib import Path
import ast
from collections import Counter
import hashlib
import importlib.util
import json
import os
import tempfile
from tokenizers import Tokenizer

H=Path(__file__).resolve().parent;W=H.parents[2];ROUND=H.parents[1]
os.environ.update(CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',RAYON_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',TOKENIZERS_PARALLELISM='false')


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj);return obj


old=module('prior_verified_data',W/'training-round07/data/build.py')
proposal=module('fixed_source_only_proposer',ROUND/'proposals.py')
from orrery.tool_protocol import TOOL_SYSTEM,wire,observation_content
from orrery.workspace_tools import WorkspaceTools
from orrery.wasm_python_eval import WasmPythonJudge
ROOT=old.ROOT


def sha(value):
    return hashlib.sha256(value.read_bytes()if isinstance(value,Path)else value.encode()).hexdigest()


def rows(path):return [json.loads(line)for line in path.read_text(encoding='utf8').splitlines()if line.strip()]
def write(path,value):path.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n',encoding='utf8',newline='\n')


def request(row,test):
    return 'Inspect solution.py against the task and visible check. Change the file only if necessary. '+row['prompt'].split('Expected interface:')[0].strip()+'\nFirst visible provider assertion:\n'+test


def history(req,source,stdout,code):
    rd={'tool':'read','args':{'path':'solution.py'}};test={'tool':'tests','args':{}}
    read={'tool':'read','ok':True,'status':'ok','returncode':0,'stdout':source,'stderr':'','changes':[],'truncated':False}
    result={'tool':'tests','ok':code==0,'status':'ok'if code==0 else'failed','returncode':code,'stdout':stdout,'stderr':'','changes':[],'truncated':False}
    return [{'role':'system','content':TOOL_SYSTEM},{'role':'user','content':req},{'role':'assistant','content':wire(rd)},
            {'role':'tool','content':observation_content(read)},{'role':'assistant','content':wire(test)},{'role':'tool','content':observation_content(result)}]


def prefix_ids(tokenizer,messages):
    text='<bos>'+''.join('<|im_start|><|'+m['role']+'|>\n'+m['content']+'<|im_end|>'+('<eos>'if m['role']=='assistant'else'')+'\n'for m in messages)+'<|im_start|><|assistant|>\n'
    return tokenizer.encode(text,add_special_tokens=False).ids


def fallback_returns(code):
    lines=code.splitlines(keepends=True);offsets=[0]
    for line in lines:offsets.append(offsets[-1]+len(line))
    for node in ast.walk(ast.parse(code)):
        if not isinstance(node,ast.Return)or node.value is None:continue
        value=node.value
        a=offsets[value.lineno-1]+len(lines[value.lineno-1].encode()[:value.col_offset].decode())
        b=offsets[value.end_lineno-1]+len(lines[value.end_lineno-1].encode()[:value.end_col_offset].decode())
        for text in ('None','False','True','0'):
            changed=code[:a]+text+code[b:]
            if changed!=code:yield {'source':changed,'kind':'wrong_return_constant','source_sha256':sha(changed)}


def main():
    if (H/'SELECTED.json').exists():raise FileExistsError('Exactly one cohort; preserve prior selection')
    plan=json.loads((H/'PREDECLARED.json').read_text());seed=plan['seed']
    source=W/'training-round07/data/broad-screened/dev.jsonl'
    assert sha(source)=='d8313da82e4a6eb6bff1371eda9a3956c383d4526c1fe51131eec36dcc9da6f0'
    excluded_ids=set();excluded_families=set()
    for split in ('train','dev'):
        for case in rows(ROUND/'data/v1'/('cases-'+split+'.jsonl')):
            excluded_ids.add(case['source_identity']);excluded_families.add(case['family'])
    receipts={r['receipt']['id']:r for r in rows(ROOT/'data/instruct-03/receipts.jsonl')}
    tokenizer_path=W/'repair-round06/base-release/tokenizer.json';tok=Tokenizer.from_file(str(tokenizer_path))
    eligible=[];static=Counter()
    for row in rows(source):
        info=row['source'];sid=info['row_id'];assert info['split']=='dev'
        if sid in excluded_ids:static['prior_source_id']+=1;continue
        ref=old.compact(row['response'],2200,True)
        if ref is None:static['not_static_eligible']+=1;continue
        family=old.recipe.group(ref)
        if family in excluded_families:static['prior_normalized_family']+=1;continue
        receipt=receipts[sid];assert receipt['sha256']==info['receipt_sha256']
        tests=list(dict.fromkeys(t.strip()for t in receipt['receipt']['tests']))
        if not tests:static['no_first_provider_test']+=1;continue
        req=request(row,tests[0]);count=len(prefix_ids(tok,history(req,ref,'PASS first visible assertion.',0)))
        if count>1632:static['static_context_bound']+=1;continue
        eligible.append({'row':row,'reference':ref,'family':family,'tests':tests,'request':req,'static_prefix_tokens':count})
    eligible.sort(key=lambda item:sha(seed+item['row']['source']['row_id']))
    selected=[];seen=set()
    for item in eligible:
        if item['family']in seen:continue
        seen.add(item['family']);selected.append(item)
        if len(selected)==28:break
    if len(selected)<28:raise RuntimeError('Insufficient static-eligible identities: '+str(len(selected)))
    committed=[{'position':i,'kind':'repair'if i<24 else'working_control','source_identity':r['row']['source']['row_id'],'family':r['family'],'static_prefix_tokens':r['static_prefix_tokens']}for i,r in enumerate(selected)]
    write(H/'SELECTED.json',{'sealed_before_execution':True,'predeclaration_sha256':sha(H/'PREDECLARED.json'),'source_sha256':sha(source),'generator_sha256':sha(ROUND/'proposals.py'),'static_statistics':dict(static),'eligible_rows':len(eligible),'selected':committed})
    judge=WasmPythonJudge(ROOT/'eval/wasm/runtime',seconds=1.0,fuel=3_000_000_000,memory_mib=192,output_bytes=1600)
    public=[];private=[];evidence=[];failures=[];kinds=Counter()
    try:
        with tempfile.TemporaryDirectory(dir=H,prefix='confirm-work-')as temporary:
            for index,item in enumerate(selected):
                sid=item['row']['source']['row_id'];reference=item['reference'];tests=item['tests'];visible=[tests[0]];extra=tests[1:]
                good=judge.check(reference,tests)
                if good['status']!='passed':failures.append({'source_identity':sid,'stage':'reference','result':good});continue
                kind='repair'if index<24 else'working_control';fault='none';source_code=reference
                if kind=='repair':
                    options=[c for c in proposal.propose(reference,64)if c['source']!=reference]
                    options.sort(key=lambda c:(kinds[c['kind']],sha(seed+sid+c['source_sha256'])))
                    options+=list(fallback_returns(reference));selected_fault=None
                    for candidate in options:
                        result=judge.check(candidate['source'],visible)
                        if result['status']=='failed':selected_fault=(candidate,result);break
                    if selected_fault is None:failures.append({'source_identity':sid,'stage':'no_first_test_killed_mutation'});continue
                    mutant,bad=selected_fault;source_code=mutant['source'];fault=mutant['kind'];kinds[fault]+=1
                else:bad=judge.check(source_code,visible);assert bad['passed']
                case_id='anchor-confirm-'+str(index+1).zfill(2)+'-'+sha(sid)[:8];work=Path(temporary)/case_id
                file=work/'solution.py';file.parent.mkdir(parents=True);file.write_bytes(source_code.encode())
                expected_stdout=('PASS first visible assertion.'if kind=='working_control'else'FAIL first visible assertion.\n'+bad['output'][-400:])
                req=item['request'];messages=history(req,source_code,expected_stdout,0 if kind=='working_control'else 1)
                # This deterministic trace shortening changes neither identities,
                # faults nor public tests and never inspects anchor uniqueness.
                tail=400
                while len(prefix_ids(tok,messages))+160>2048 and tail>0:
                    tail=max(0,tail-100)
                    expected_stdout='FAIL first visible assertion.'+('\n'+bad['output'][-tail:]if tail else'')
                    messages=history(req,source_code,expected_stdout,1)
                if len(prefix_ids(tok,messages))+160>2048:failures.append({'source_identity':sid,'stage':'fixed_context_overflow'});continue
                def runner(root):
                    result=judge.check((root/'solution.py').read_bytes().decode(),visible)
                    assert result['passed']==(kind=='working_control')
                    return {'returncode':0 if result['passed']else 1,'stdout':expected_stdout,'stderr':''}
                tools=WorkspaceTools(work,allowed_files=['solution.py'],test_runner=runner)
                rd={'tool':'read','args':{'path':'solution.py'}};run={'tool':'tests','args':{}}
                actual_read=tools.run(rd);actual_test=tools.run(run)
                actual=[{'role':'system','content':TOOL_SYSTEM},{'role':'user','content':req},{'role':'assistant','content':wire(rd)},
                        {'role':'tool','content':observation_content(actual_read)},{'role':'assistant','content':wire(run)},{'role':'tool','content':observation_content(actual_test)}]
                assert actual==messages
                row={'id':case_id,'family':item['family'],'kind':kind,'path':'solution.py','source':source_code,'request':req,'tests':visible,'messages':actual}
                public.append(row)
                private.append({'id':case_id,'family':item['family'],'kind':kind,'source_identity':sid,'source':source_code,'tests':visible,
                    'extra_tests':extra,'reference':reference,'source_provenance':item['row']['source'],'fault_kind':fault})
                evidence.append({'id':case_id,'source_identity':sid,'reference_sha256':sha(reference),'source_sha256':sha(source_code),'reference_all_checks':good,
                    'original_first_check':bad,'actual_read':actual_read,'actual_public_test':actual_test,'prefix_tokens':len(prefix_ids(tok,actual)),'fault_kind':fault})
    finally:judge.close()
    write(H/'public.json',public)
    with (H/'private.jsonl').open('x',encoding='utf8',newline='\n')as stream:
        for row in private:stream.write(json.dumps(row,ensure_ascii=False)+'\n')
    write(H/'verification.json',{'evidence':evidence,'selected_execution_failures':failures,'no_replacement_identities':True,'no_inverse_anchor_analysis':True})
    assert not {r['source_identity']for r in private}&excluded_ids and not {r['family']for r in private}&excluded_families
    manifest={'sealed':True,'repairs':sum(r['kind']=='repair'for r in public),'controls':sum(r['kind']=='working_control'for r in public),'distinct_source_families':len({r['family']for r in public}),
        'predeclared_and_committed_before_execution':True,'selection_failures':failures,'first_provider_assertion_only_public':True,'canonical_lf':all('\r'not in r['source']for r in public),
        'native_context_budget':2048,'reserved_generation_tokens':160,'max_prefix_tokens':max(r['prefix_tokens']for r in evidence),'fault_kinds':dict(kinds),
        'role':'One blind source-family confirmation probe only. Never fitting/model selection. Parent owns paired512-update training against unchanged original500 cases.',
        'semantic_reuse':'Approved historical provider DEV functions, disjoint from every Round08 train/fit-dev/indomain source identity and normalized family. Not a new semantic-novelty benchmark.',
        'files':{name:sha(H/name)for name in ('PREDECLARED.json','SELECTED.json','public.json','private.jsonl','verification.json','build.py')},'generator_sha256':sha(ROUND/'proposals.py')}
    write(H/'manifest.json',manifest);print(json.dumps(manifest),flush=True)


if __name__=='__main__':main()
