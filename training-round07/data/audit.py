"""Independent label/schema/split/token audit of an immutable repair SFT slice."""
from pathlib import Path
import argparse
import ast
from collections import Counter
import hashlib
import json
import os
import sys
import sysconfig
import time

ROOT=Path(r'D:/CodexScratch/orrery-coder-20261201')
H=Path(__file__).resolve().parent
os.environ.update(CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',RAYON_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',TOKENIZERS_PARALLELISM='false')
if not os.environ.get('PROCESSOR_ARCHITECTURE')and sysconfig.get_platform()=='win-amd64':os.environ['PROCESSOR_ARCHITECTURE']='AMD64'
sys.path.insert(0,str(ROOT/'worktree'));sys.path.append(str(ROOT/'eval/wasm/runtime-env/Lib/site-packages'))
from orrery.wasm_python_eval import WasmPythonJudge
from orrery.tool_protocol import parse_action,TOOL_SYSTEM
from tokenizers import Tokenizer


def sha(p):
    with p.open('rb')as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def records(p):
    with p.open(encoding='utf8')as source:
        for line in source:
            if line.strip():yield json.loads(line)


def main():
    p=argparse.ArgumentParser();p.add_argument('slice',type=Path);p.add_argument('--all',action='store_true');p.add_argument('--sample',type=int,default=128)
    args=p.parse_args();folder=args.slice.resolve();manifest=json.loads((folder/'manifest.json').read_text())
    for name,value in manifest['files'].items():assert sha(folder/name)==value,name
    upstream=ROOT/'data/instruct-03'
    source_manifest=json.loads((upstream/'manifest.json').read_text())
    for name in ('train.jsonl','dev.jsonl','receipts.jsonl'):
        assert sha(upstream/name)==source_manifest['files'][name]['sha256'],name
    tokenizer_file=H.parents[1]/'repair-round06/base-release/tokenizer.json'
    tokenizer=Tokenizer.from_file(str(tokenizer_file))
    identities=set();source_sets={};groups={};actions={};lengths=[];control_count=0;edit_count=0
    for split in ('train','dev'):
        source_sets[split]=set();groups[split]=set();actions[split]=Counter()
        for row in records(folder/(split+'.jsonl')):
            assert row['source']['split']==split and row['source']['repo']=='nvidia/OpenCodeInstruct'
            assert row['messages'][0]=={'role':'system','content':TOOL_SYSTEM}
            assert row['messages'][-1]['role']in ('tool','user')
            identity=hashlib.sha256(json.dumps([row['messages'],row['response']],sort_keys=True).encode()).hexdigest()
            assert identity==row['identity_sha256']and identity not in identities
            identities.add(identity);source_sets[split].add(row['source_identity']);groups[split].add(row['family'])
            action=parse_action(row['response']);actions[split][action['tool']]+=1
            if action['tool']=='edit':
                assert action['args']['old']!=action['args']['new'];edit_count+=1
                # Read receipt binds literal target to the actually observed source.
                read=next(json.loads(message['content'])for message in row['messages']if message['role']=='tool'and json.loads(message['content']).get('tool')=='read')
                code=read['stdout'];assert code.count(action['args']['old'])==1
                assert code.replace(action['args']['old'],action['args']['new'])!=code
                ast.parse(code.replace(action['args']['old'],action['args']['new']))
            if row['origin']=='fresh_verified_correct_final':
                assert action['tool']=='final'and action['args']['status']=='complete'
                last=json.loads(row['messages'][-1]['content']);assert last['tool']=='tests'and last['returncode']==0
                control_count+=1
            # Exact serialization of the frozen local 32k tool ChatML template.
            prefix='<bos>'+''.join('<|im_start|><|'+m['role']+'|>\n'+m['content']+'<|im_end|>'+('<eos>'if m['role']=='assistant'else '')+'\n'for m in row['messages'])+'<|im_start|><|assistant|>\n'
            count=len(tokenizer.encode(prefix,add_special_tokens=False).ids)+len(tokenizer.encode(row['response'],add_special_tokens=False).ids)+2
            if 'context_tokens_with_target'in row:assert count==row['context_tokens_with_target']
            lengths.append(count)
        assert len(groups[split])==manifest['functions'][split]
    assert source_sets['train'].isdisjoint(source_sets['dev'])and groups['train'].isdisjoint(groups['dev'])
    proofs=list(records(folder/'proof.jsonl'))
    selected=proofs if args.all else sorted(proofs,key=lambda r:hashlib.sha256(('independent07audit'+r['episode_id']).encode()).hexdigest())[:args.sample]
    judge=WasmPythonJudge(ROOT/'eval/wasm/runtime',seconds=1.5,fuel=3_000_000_000,memory_mib=192,output_bytes=1800)
    try:
        for row in selected:
            assert row['source']['split']==row['source_split']
            good=judge.check(row['reference'],row['tests']);bad=judge.check(row['mutant'],row['visible_tests'])
            assert good['status']=='passed'and bad['status']=='failed'
            assert row['reference']!=row['mutant']and row['control_no_change']
    finally:judge.close()
    result={'passed':True,'unique_rows':len(identities),'source_identity_disjoint':True,'normalized_ast_family_disjoint':True,'rows_by_action':{k:dict(v)for k,v in actions.items()},'successful_source_changing_edits':edit_count,'already_correct_final_targets':control_count,'context_tokens':{'max':max(lengths),'mean':sum(lengths)/len(lengths),'over_2048':sum(n>2048 for n in lengths),'over_1536':sum(n>1536 for n in lengths)},'tokenizer_sha256':sha(tokenizer_file),'independent_wasi_functions_replayed':len(selected),'independent_wasi_scope':'all'if args.all else 'deterministic SHA sample','resource_limit_labels':0,'files':{name:sha(folder/name)for name in ('train.jsonl','dev.jsonl','proof.jsonl','manifest.json')}}
    assert result['context_tokens']['over_2048']==0,result['context_tokens']
    (folder/'AUDIT.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
