"""Independent splice, split, public/private-reference and buggy-public audit."""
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

H=Path(__file__).resolve().parent;ROOT=Path('D:/CodexScratch/orrery-coder-20261201')
os.environ.update(CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',RAYON_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
if not os.environ.get('PROCESSOR_ARCHITECTURE')and sysconfig.get_platform()=='win-amd64':os.environ['PROCESSOR_ARCHITECTURE']='AMD64'
sys.path.insert(0,str(ROOT/'worktree'));sys.path.append(str(ROOT/'eval/wasm/runtime-env/Lib/site-packages'))
from orrery.wasm_python_eval import WasmPythonJudge


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):return [json.loads(line)for line in p.read_text(encoding='utf8').splitlines()if line.strip()]


def main():
    p=argparse.ArgumentParser();p.add_argument('slice',type=Path);args=p.parse_args();folder=args.slice
    manifest=json.loads((folder/'manifest.json').read_text())
    for name,value in manifest['files'].items():assert sha(folder/name)==value
    reservations=json.loads((H/'RESERVATIONS.json').read_text());hold_ids={r['source_identity']for r in reservations['holdout']};hold_families={r['family']for r in reservations['holdout']}
    old_ids=set(reservations['excluded_R08_all_source_ids']);old_families=set(reservations['excluded_R08_all_families'])
    cache={};checks=Counter();counts=Counter();kinds=Counter();shape=Counter();seen={};families={};bad=[];source_ids={}
    judge=WasmPythonJudge(ROOT/'eval/wasm/runtime',seconds=1.2,fuel=3_000_000_000,memory_mib=192,output_bytes=1600)
    def check(source,tests):
        key=(hashlib.sha256(source.encode()).hexdigest(),tuple(tests))
        if key not in cache:cache[key]=judge.check(source,tests)
        return cache[key]
    try:
        for split in ('train','dev'):
            seen[split]=set();families[split]=set();source_ids[split]=set()
            for row in rows(folder/(split+'.jsonl')):
                assert row['split']==split and row['source_provenance']['split']==split
                assert row['id']not in seen[split];seen[split].add(row['id']);families[split].add(row['family']);source_ids[split].add(row['source_identity'])
                assert row['family']not in hold_families and row['source_identity']not in hold_ids
                if split=='dev':assert row['family']not in old_families and row['source_identity']not in old_ids
                source=row['source'];reference=row['reference'];lines=source.splitlines(keepends=True);line=row['target_line'];take=row['take'];put=row['put']
                assert '\r'not in source and source.endswith('\n')and reference.endswith('\n')and 1<=line<=len(lines)+1 and 0<=take<=len(lines)-(line-1)
                rebuilt=''.join(lines[:line-1])+put+''.join(lines[line-1+take:]);assert rebuilt.encode()==reference.encode()
                assert ast.dump(ast.parse(rebuilt),include_attributes=False)==ast.dump(ast.parse(reference),include_attributes=False)
                assert row['target_lines']==([]if row['keep']else[line])
                if row['keep']:assert take==0 and put==''and source==reference
                else:
                    assert source!=reference
                    if take==0:shape['insertions']+=1;shape['EOF_insertions']+=line==len(lines)+1
                    elif not put:shape['deletions']+=1
                    else:shape['replacements']+=1
                obs=[json.loads(m['content'])for m in row['messages']if m['role']=='tool']
                assert obs[0]['tool']=='read'and obs[0]['stdout']==source and obs[1]['tool']=='tests'
                assert obs[1]['returncode']==(0 if row['keep']else 1)
                p=check(reference,row['tests']);e=check(reference,row['extra_tests']);b=check(source,row['tests'])
                if p['status']!='passed'or e['status']!='passed'or b['status']!=('passed'if row['keep']else'failed'):
                    bad.append({'id':row['id'],'family':row['family'],'reference_public':p,'reference_extra':e,'bug_public':b})
                counts[split+'/'+row['kind']]+=1;kinds[row['fault_kind']]+=1;checks['verified_cases']+=1
    finally:judge.close()
    assert families['train'].isdisjoint(families['dev'])and source_ids['train'].isdisjoint(source_ids['dev'])
    result={'passed':not bad,'case_counts':dict(counts),'patch_shapes':dict(shape),'fault_kinds':dict(kinds),'all_splices_utf8_byte_exact':True,
        'strict_locator_first_line_or_boundary':True,'source_family_split_disjoint':True,'reserved_holdout_excluded':True,'dev_excludes_entire_R08_train_dev_anchor':True,
        'independent_WASI_cases':checks['verified_cases'],'distinct_guest_checks':len(cache),'invalid_labels':bad,'files':{name:sha(folder/name)for name in ('train.jsonl','dev.jsonl','manifest.json')}}
    (folder/'AUDIT.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:v for k,v in result.items()if k!='invalid_labels'}),flush=True)
    if bad:raise SystemExit('Invalid reference/public-private labels; do not fit until reviewed')


if __name__=='__main__':main()
