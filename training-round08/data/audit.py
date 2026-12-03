"""All-row split/patch/ranker-layout checks plus independent stratified WASI replay."""
from pathlib import Path
import ast
from collections import Counter
import hashlib
import json
import os
import sys
import sysconfig
import time
from jinja2 import Environment
from tokenizers import Tokenizer

H=Path(__file__).resolve().parent;ROUND=H.parent;W=H.parents[1];ROOT=Path('D:/CodexScratch/orrery-coder-20261201')
os.environ.update(CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',RAYON_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',PYTHONDONTWRITEBYTECODE='1')
if not os.environ.get('PROCESSOR_ARCHITECTURE')and sysconfig.get_platform()=='win-amd64':os.environ['PROCESSOR_ARCHITECTURE']='AMD64'
sys.path.insert(0,str(ROOT/'worktree'));sys.path.append(str(ROOT/'eval/wasm/runtime-env/Lib/site-packages'))
from orrery.wasm_python_eval import WasmPythonJudge


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def rows(p):return [json.loads(line)for line in p.read_text(encoding='utf8').splitlines()if line.strip()]


def main():
    start=time.monotonic();folder=H/'v1';manifest=json.loads((folder/'manifest.json').read_text())
    for name,value in manifest['files'].items():assert sha(folder/name)==value
    assert sha(ROUND/'proposals.py')==manifest['generator_sha256']=='db98102fa7aa5d4b6703373f936fb186cb92ef947812225221121e9da02ccfa7'
    tokenizer_dir=W/'repair-round06/base-release';tok=Tokenizer.from_file(str(tokenizer_dir/'tokenizer.json'))
    template=Environment().from_string((tokenizer_dir/'chat_template.jinja').read_text())
    def encode(messages,generation):return tok.encode(template.render(messages=messages,add_generation_prompt=generation,bos_token='<bos>',eos_token='<eos>'),add_special_tokens=False).ids
    ids={};families={};case_sets={};ranking=[];tokens=[];response_tokens=[];candidate_count=0;correct_slots=Counter();gold_slots=Counter();matched_negative_lengths=[]
    for split in ('train','dev'):
        cases={row['id']:row for row in rows(folder/('cases-'+split+'.jsonl'))};case_sets[split]=cases
        ids[split]={r['source_identity']for r in cases.values()};families[split]={r['family']for r in cases.values()}
        tools=rows(folder/('tool-'+split+'.jsonl'));assert len(tools)==len(cases)
        for row in tools:
            case=cases[row['id']];action=json.loads(row['response']);args=action['args']
            assert row['split']==split and case['source_provenance']['split']==split and action['tool']=='edit'
            assert args['old']and args['old']!=args['new']and case['source'].find(args['old'])==case['source'].rfind(args['old'])
            assert case['source'].replace(args['old'],args['new'],1).encode()==case['reference'].encode()
            ast.parse(case['source']);ast.parse(case['reference'])
            observations=[json.loads(m['content'])for m in row['messages']if m['role']=='tool']
            assert [m['role']for m in row['messages']]==['system','user','assistant','tool','assistant','tool']
            assert observations[0]['stdout']==case['source']and observations[1]['returncode']==1
            answer=tok.encode(row['response'],add_special_tokens=False).ids
            assert len(answer)==row['response_tokens']<=158
            prefix=encode(row['messages'],True);full=encode(row['messages']+[{'role':'assistant','content':row['response']}],False)
            expected=prefix+answer+[tok.token_to_id('<|im_end|>'),tok.token_to_id('<eos>')]
            assert full[:len(expected)]==expected and len(expected)==row['context_tokens_with_target']<=2048
            tokens.append(len(expected));response_tokens.append(len(answer))
        rankfile='ranker-dev-all.jsonl'if split=='dev'else'ranker-train.jsonl'
        for group in rows(folder/rankfile):
            case=cases[group['id']];assert group['source']==case['source']and group['tests']==case['tests']
            positive_count=sum(c['correct']for c in group['candidates'])
            if split=='train':assert positive_count and any(not c['correct']for c in group['candidates'])
            positive_length=sum(len(c['source'])for c in group['candidates']if c['correct'])/positive_count if positive_count else len(case['reference'])
            seen=set()
            for index,c in enumerate(group['candidates']):
                ast.parse(c['source']);assert c['source_sha256']==hashlib.sha256(c['source'].encode()).hexdigest()and c['source_sha256']not in seen
                seen.add(c['source_sha256']);candidate_count+=1
                assert c['correct']==(c['public_passed']and c['extra_passed'])
                if c['origin']=='train_only_gold_insertion':assert split=='train'and c['source']==case['reference']and c['correct'];gold_slots[index]+=1
                if c['correct']:correct_slots[index]+=1
                elif positive_count:assert .85<=len(c['source'])/positive_length<=1.15;matched_negative_lengths.append(len(c['source'])/positive_length)
            assert group['candidates']==sorted(group['candidates'],key=lambda c:hashlib.sha256(('ranker-candidate-order'+group['id']+c['source_sha256']).encode()).hexdigest())
            ranking.append((split,group,case))
    assert ids['train'].isdisjoint(ids['dev'])and families['train'].isdisjoint(families['dev'])
    # Select by split+fault kind, then fill a deterministic bounded 48-group audit.
    ordered=sorted(ranking,key=lambda item:hashlib.sha256(('independent-r08-audit'+item[1]['id']).encode()).hexdigest())
    selected=[];strata=set()
    for item in ordered:
        key=(item[0],item[1]['fault_kind'])
        if key not in strata:selected.append(item);strata.add(key)
    for item in ordered:
        if len(selected)>=48:break
        if item not in selected:selected.append(item)
    judge=WasmPythonJudge(ROOT/'eval/wasm/runtime',seconds=1.0,fuel=3_000_000_000,memory_mib=192,output_bytes=1600);checked=0
    try:
        for split,group,case in selected:
            bad=judge.check(case['source'],case['tests']);good=judge.check(case['reference'],case['tests']+case['extra_tests'])
            assert bad['status']=='failed'and good['status']=='passed'
            for c in group['candidates']:
                p=judge.check(c['source'],case['tests']);e=judge.check(c['source'],case['extra_tests'])if case['extra_tests']else p
                assert p['status']in {'passed','failed'}and e['status']in {'passed','failed'}
                assert p['passed']==c['public_passed']and e['passed']==c['extra_passed']and c['correct']==(p['passed']and e['passed'])
                checked+=1
    finally:judge.close()
    report={'passed':True,'all_cases_literal_patch_reconstruction':sum(map(len,case_sets.values())),'all_tool_native_template_tokens_verified':len(tokens),'max_response_tokens':max(response_tokens),'max_context_tokens':max(tokens),'split_source_identity_and_ast_family_disjoint':True,'ranker_groups':len(ranking),'ranker_candidates_structurally_verified':candidate_count,'correct_position_histogram':dict(correct_slots),'inserted_gold_position_histogram':dict(gold_slots),'negative_positive_length_ratio_range':[min(matched_negative_lengths),max(matched_negative_lengths)],'independently_replayed_ranker_groups':len(selected),'independently_replayed_ranker_candidates':checked,'independent_replay_selection':'At least one per split/fault kind, filled by fixed SHA to48 groups','dev_gold_insertions':0,'resource_limit_labels':0,'ranker_features_must_exclude':'correct/origin/kind/hash/provenance/reference/extra tests; only request/source/public tests/candidate source allowed','seconds':round(time.monotonic()-start,2),'files':{name:sha(folder/name)for name in ('tool-train.jsonl','tool-dev.jsonl','cases-train.jsonl','cases-dev.jsonl','ranker-train.jsonl','ranker-dev.jsonl','ranker-dev-all.jsonl','manifest.json','proof.jsonl')}}
    (folder/'AUDIT.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
