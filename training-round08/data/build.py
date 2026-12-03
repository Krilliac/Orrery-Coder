"""Bounded WASI-labelled compact-patch and grouped-ranking derivation from approved sources."""
from pathlib import Path
import ast
from collections import Counter
import copy
import hashlib
import importlib.util
import json
import os
import re
import sys
import tempfile
import time

H=Path(__file__).resolve().parent;ROUND=H.parent;W=H.parents[1]
os.environ.update(CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',RAYON_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',TOKENIZERS_PARALLELISM='false')
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj);return obj
proposals=module('round08_proposals',ROUND/'proposals.py')
old=module('round07_data_recipe',W/'training-round07/data/build.py')
from orrery.wasm_python_eval import WasmPythonJudge
from orrery.workspace_tools import WorkspaceTools
from orrery.tool_protocol import TOOL_SYSTEM,wire,observation_content
from tokenizers import Tokenizer

ROOT=old.ROOT
EXCLUDED=re.compile(r'utc|time.?zone|time.?offset|luhn|dot.?segments?|normpath|posix|word.?wrap|textwrap|ipv4|ip.?address|inventory|\bstock\b|polynomial|derivative|rotat|quarter.?turn|overrid|config|thousands|fixed.?decimal|parse.{0,20}decimal|dedent|margin|newline|line.?ending|\btab\b|tabstop|expandtabs|permutation|tic.?tac|text.?splic|record.?group|groupby|consecutive.{0,20}integer|game.?of.?life|expir|\bttl\b|query|quoted|tokeniz|factoriz|prime.?factor|continued.?fraction|factorial|trailing.?zero|matrix|\bgrid\b|matmul|\bcnf\b|boolean.?formula|interval.{0,20}(?:subtr|diff)|heading|markdown|block.?comment|semantic.?version|version.{0,20}compar|bounding|bound.?box|partition|finite.?state|state.?machine|automata|\bdfa\b|harmonic|transitive.?closure|floyd|warshall|powerset|power.?set|subset|kadane|(?:max|maximum).{0,25}subarray|contiguous.{0,30}sum|knight|chess|surround|enclos|namedtuple|named.?record|\bpoint\b|_point|point_|circle|circumference|fibonacc|\.get\s*\(|mapping.{0,15}get|dict.{0,15}default|default.{0,15}dict|\bcomplex\b|conjugat',re.I)


def sha(value):
    if isinstance(value,Path):return hashlib.sha256(value.read_bytes()).hexdigest()
    return hashlib.sha256(value.encode()).hexdigest()


def records(path):
    with path.open(encoding='utf8')as stream:
        for line in stream:
            if line.strip():yield json.loads(line)


def write(path,value):path.write_text(json.dumps(value,indent=2)+'\n',encoding='utf8',newline='\n')


def main():
    start=time.monotonic();deadline=start+10*60;out=H/'v1';out.mkdir(parents=True,exist_ok=False)
    tokenizer=Tokenizer.from_file(str(W/'repair-round06/base-release/tokenizer.json'))
    def ntokens(text):return len(tokenizer.encode(text,add_special_tokens=False).ids)
    receipts={r['receipt']['id']:r for r in records(ROOT/'data/instruct-03/receipts.jsonl')}
    mined=set()
    for tag in ('v1-safe','v2'):
        for split in ('train','dev'):
            mined.update(row['source_identity']for row in records(W/'training-round07/data'/tag/(split+'.jsonl')))
    pools={};files={};stats=Counter();kinds=Counter();seen=set();source_sets={};counts=Counter();positions=Counter();ratio=[]
    for split in ('train','dev'):
        path=W/'training-round07/data/broad-screened'/(split+'.jsonl');files[str(path)]=sha(path)
        pool=list(records(path));pool.sort(key=lambda r:(r['source']['row_id']in mined,sha('r08-order'+r['source']['row_id'])))
        pools[split]=pool
    output={s:{'cases':[],'tools':[],'ranker':[]}for s in ('train','dev')};proof=[]
    judge=WasmPythonJudge(ROOT/'eval/wasm/runtime',seconds=1.0,fuel=3_000_000_000,memory_mib=192,output_bytes=1600)
    cache={}
    def check(source,tests):
        key=(sha(source),sha(json.dumps(tests)))
        if key not in cache:cache[key]=judge.check(source,tests)
        return cache[key]
    try:
        with tempfile.TemporaryDirectory(dir=out,prefix='workspace-')as temporary:
            for split,target in (('dev',40),('train',500)):
                source_sets[split]=set()
                for upstream in pools[split]:
                    if counts[split]>=target or time.monotonic()>deadline:break
                    source_info=upstream['source'];sid=source_info['row_id'];stats[split+'/scanned']+=1
                    assert source_info['split']==split
                    if EXCLUDED.search(upstream['prompt']+'\n'+upstream['response']):stats['reserved08_domain']+=1;continue
                    reference=old.compact(upstream['response'],1100,True)
                    if reference is None:stats['not_compact']+=1;continue
                    family=old.recipe.group(reference)
                    if family in seen:stats['duplicate_family']+=1;continue
                    record=receipts[sid];assert record['sha256']==source_info['receipt_sha256']
                    tests=list(dict.fromkeys(t.strip()for t in record['receipt']['tests']))
                    small=[t for t in tests if len(t)<=220 and t.startswith('assert ')and '\n'not in t]
                    if len(small)<2:stats['short_public_tests_missing']+=1;continue
                    public=small[:2];extra=[t for t in tests if t not in public]
                    if check(reference,tests)['status']!='passed':stats['reference_failed']+=1;continue
                    mutations=[c for c in proposals.propose(reference,64)if c['source']!=reference]
                    mutations.sort(key=lambda c:(kinds[c['kind']],sha('fault-choice'+sid+c['source_sha256'])))
                    selected=None
                    for mutant in mutations[:12]:
                        try:edit=proposals.compact_edit(mutant['source'],reference)
                        except ValueError:continue
                        action={'tool':'edit','args':{'path':'solution.py',**edit}};answer=wire(action)
                        if ntokens(answer)>158:continue
                        bad=check(mutant['source'],public)
                        if bad['status']=='failed'and 'Traceback'in bad['output']:
                            selected=(mutant,action,answer,bad);break
                    if selected is None:stats['no_compact_killed_fault']+=1;continue
                    mutant,action,answer,bad=selected;source=mutant['source'];case_id='r08-'+sha(sid+family+sha(source))[:20]
                    request='Repair the bug in solution.py. '+upstream['prompt'].split('Expected interface:')[0].strip()+'\nVisible assertions:\n'+'\n'.join(public)
                    work=Path(temporary)/case_id;work.mkdir();file=work/'solution.py';file.write_text(source,encoding='utf8',newline='\n')
                    def runner(root):
                        r=check((root/'solution.py').read_text(encoding='utf8'),public)
                        return {'returncode':0 if r['passed']else 1,'stdout':r['output']or('PASS public assertions'if r['passed']else'FAIL public assertions'),'stderr':''}
                    tools=WorkspaceTools(work,allowed_files=['solution.py'],test_runner=runner)
                    read={'tool':'read','args':{'path':'solution.py'}};run={'tool':'tests','args':{}}
                    rd=tools.run(read);tested=tools.run(run);assert rd['ok']and tested['returncode']==1
                    messages=[{'role':'system','content':TOOL_SYSTEM},{'role':'user','content':request},{'role':'assistant','content':wire(read)},{'role':'tool','content':observation_content(rd)},{'role':'assistant','content':wire(run)},{'role':'tool','content':observation_content(tested)}]
                    prefix='<bos>'+''.join('<|im_start|><|'+m['role']+'|>\n'+m['content']+'<|im_end|>'+('<eos>'if m['role']=='assistant'else'')+'\n'for m in messages)+'<|im_start|><|assistant|>\n'
                    length=ntokens(prefix)+ntokens(answer)+2
                    if length>2048:stats['tool_context_overlength']+=1;continue
                    edited=tools.run(action);assert edited['ok']and file.read_text(encoding='utf8')==reference
                    assert tools.run(run)['returncode']==0 and check(reference,tests)['passed']
                    assert source.find(action['args']['old'])==source.rfind(action['args']['old'])and source.replace(action['args']['old'],action['args']['new'],1)==reference
                    base={'id':case_id,'family':family,'group_id':family,'source_identity':sid,'split':split,'source_provenance':source_info,'fault_kind':mutant['kind'],'previously_repair_mined':sid in mined}
                    case={**base,'request':request,'path':'solution.py','source':source,'tests':public,'extra_tests':extra,'reference':reference}
                    tool={**base,'messages':messages,'response':answer,'target_format':'tool','response_tokens':ntokens(answer),'context_tokens_with_target':length}
                    candidates=proposals.propose(source,12);labelled=[]
                    for candidate in candidates:
                        p=check(candidate['source'],public);e=check(candidate['source'],extra)if extra else p
                        if p['status']not in {'passed','failed'}or e['status']not in {'passed','failed'}:stats['ranker_resource_candidate_dropped']+=1;continue
                        labelled.append({**candidate,'correct':p['passed']and e['passed'],'public_passed':p['passed'],'extra_passed':e['passed'],'origin':'generic_source_only'})
                    if split=='train'and not any(c['correct']for c in labelled):
                        p=check(reference,public);e=check(reference,extra)if extra else p
                        assert p['passed']and e['passed']
                        edit=proposals.compact_edit(source,reference)
                        labelled.append({'source':reference,'source_sha256':sha(reference),'kind':'training_gold_insertion','edit_type':'training_gold_insertion',**edit,'correct':True,'public_passed':True,'extra_passed':True,'origin':'train_only_gold_insertion'})
                        stats['train_gold_insertions']+=1
                    labelled.sort(key=lambda c:sha('ranker-candidate-order'+case_id+c['source_sha256']))
                    positives=[c for c in labelled if c['correct']];negatives=[c for c in labelled if not c['correct']]
                    if positives and negatives:
                        # All candidates are local changes in a short original. Drop
                        # distant-length negatives rather than make length a gold cue.
                        typical=sum(len(c['source'])for c in positives)/len(positives)
                        labelled=[c for c in labelled if c['correct']or .85<=len(c['source'])/typical<=1.15]
                        if any(not c['correct']for c in labelled):
                            output[split]['ranker'].append({**base,'request':request,'path':'solution.py','source':source,'tests':public,'candidates':labelled})
                            for index,candidate in enumerate(labelled):
                                if candidate['correct']:positions[str(index)]+=1
                            ratio.extend(len(c['source'])/typical for c in labelled if not c['correct'])
                    else:stats[split+'/ranker_no_positive_or_negative']+=1
                    output[split]['cases'].append(case);output[split]['tools'].append(tool)
                    proof.append({'id':case_id,'family':family,'source_identity':sid,'split':split,'source_sha256':sha(source),'reference_sha256':sha(reference),'fault_kind':mutant['kind'],'bad_public':bad,'reference_all_tests':check(reference,tests),'literal_edit':action,'actual_edit_receipt':edited,'response_tokens':ntokens(answer),'labelled_candidates':[{k:c[k]for k in ('source_sha256','correct','public_passed','extra_passed','origin')}for c in labelled]})
                    seen.add(family);source_sets[split].add(sid);counts[split]+=1;kinds[mutant['kind']]+=1
                    stats['new_repair_source_function']+=sid not in mined
                    if sum(counts.values())%25==0:print('VERIFIED',dict(counts),'ranker',{s:len(v['ranker'])for s,v in output.items()},'seconds',round(time.monotonic()-start,1),flush=True)
            provenance=judge.provenance()
    finally:judge.close()
    assert source_sets['train'].isdisjoint(source_sets['dev'])and output['train']['tools']and output['dev']['tools']
    file_hashes={}
    for split,buckets in output.items():
        for name,items in buckets.items():
            filename=(('tool'if name=='tools'else name)+'-'+split+'.jsonl');path=out/filename
            with path.open('x',encoding='utf8',newline='\n')as stream:
                for row in items:stream.write(json.dumps(row,ensure_ascii=False)+'\n')
            file_hashes[filename]=sha(path)
    with (out/'proof.jsonl').open('x',encoding='utf8',newline='\n')as stream:
        for row in proof:stream.write(json.dumps(row,ensure_ascii=False)+'\n')
    file_hashes['proof.jsonl']=sha(out/'proof.jsonl')
    manifest={'sealed':True,'rows':{s:{k:len(v)for k,v in b.items()}for s,b in output.items()},'functions':dict(counts),'fault_kinds':dict(kinds),'statistics':dict(stats),'source_files':files,'source_split_contract':'Original screened instruct03 train->train/dev->dev, normalized reference AST family and source row IDs disjoint. This is train/development data only, never Round08 evaluation.','semantic_reuse':'All original functions were part of approved historical raw-code synthesis. previously_repair_mined marks whether also used by Round07 compact repairs; additional functions are newly repair-mined, not new semantic concepts.','generator_sha256':sha(ROUND/'proposals.py'),'ranker_input_contract':'Model may consume request, source, public tests and candidate.source only. correct labels for loss. Ignore origin/kind/hash/order/provenance metadata; no reference or extra checks supplied to model.','ranker_gold':'Gold reference insertion only in train when generic K12 has no passing candidate; origins reported. Dev has no insertion. Candidate order is fixed SHA per case/source; wrong candidates have executed failing labels, no resource-limit negatives.','gold_positions':dict(positions),'negative_length_ratio_range':[min(ratio),max(ratio)]if ratio else None,'max_response_tokens':max(r['response_tokens']for b in output.values()for r in b['tools']),'files':file_hashes,'judge':provenance,'seconds':round(time.monotonic()-start,2),'builder_sha256':sha(Path(__file__)),'scope_exclusion_regex':EXCLUDED.pattern,'independent_oracle':False}
    write(out/'manifest.json',manifest);print('SEALED',json.dumps(manifest),flush=True)


if __name__=='__main__':main()
