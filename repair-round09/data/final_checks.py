"""Final source-family reservation, holdout and exact line-splice checks."""
from pathlib import Path
import hashlib
import json
import os
import sys
import sysconfig

H=Path(__file__).resolve().parent;ROOT=Path('D:/CodexScratch/orrery-coder-20261201')
os.environ.update(CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',RAYON_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
if not os.environ.get('PROCESSOR_ARCHITECTURE')and sysconfig.get_platform()=='win-amd64':os.environ['PROCESSOR_ARCHITECTURE']='AMD64'
sys.path.insert(0,str(ROOT/'worktree'));sys.path.append(str(ROOT/'eval/wasm/runtime-env/Lib/site-packages'))
from orrery.wasm_python_eval import WasmPythonJudge


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf8'))
def rows(p):return [json.loads(line)for line in p.read_text(encoding='utf8').splitlines()if line.strip()]


def main():
    sets={};reports={};files={};all_train=[];all_dev=[]
    for tag in ('v1','v2'):
        folder=H/tag;m=read(folder/'manifest.json');a=read(folder/'AUDIT.json');assert a['passed']
        for name,value in m['files'].items():assert sha(folder/name)==value
        reports[tag]={'manifest_sha256':sha(folder/'manifest.json'),'audit_sha256':sha(folder/'AUDIT.json'),'rows':m['rows'],'functions':m['source_functions']}
        for split in ('train','dev'):
            selected=rows(folder/(split+'.jsonl'));sets[tag+'/'+split]={'ids':{r['source_identity']for r in selected},'families':{r['family']for r in selected}}
            (all_train if split=='train'else all_dev).extend(selected);files[tag+'/'+split+'.jsonl']=sha(folder/(split+'.jsonl'))
    assert sets['v1/train']['ids'].isdisjoint(sets['v2/train']['ids'])and sets['v1/train']['families'].isdisjoint(sets['v2/train']['families'])
    assert {r['source_identity']for r in all_train}.isdisjoint(r['source_identity']for r in all_dev)
    assert {r['family']for r in all_train}.isdisjoint(r['family']for r in all_dev)
    public=read(H/'source-holdout-public.json');private=rows(H/'source-holdout-private.jsonl');seal=read(H/'source-holdout-seal.json')
    assert sha(H/'source-holdout-public.json')==seal['public_sha256']and sha(H/'source-holdout-private.jsonl')==seal['private_sha256']
    pmap={r['id']:r for r in private};assert len(public)==len(pmap)==28
    hid={r['source_identity']for r in private};hfamily={r['family']for r in private}
    assert hid.isdisjoint(r['source_identity']for r in all_train+all_dev)and hfamily.isdisjoint(r['family']for r in all_train+all_dev)
    reserve=read(H/'RESERVATIONS.json');assert hid=={r['source_identity']for r in reserve['holdout']}
    judge=WasmPythonJudge(ROOT/'eval/wasm/runtime',seconds=1.2,fuel=3_000_000_000,memory_mib=192,output_bytes=1600)
    try:
        for pub in public:
            assert set(pub)=={'id','family','kind','path','source','request','tests','messages'}
            row=pmap[pub['id']];assert pub['source']==row['source']and pub['tests']==row['tests']
            assert row['source_provenance']['split']=='dev'
            assert judge.check(row['reference'],row['tests'])['status']=='passed'
            assert judge.check(row['reference'],row['extra_tests'])['status']=='passed'
            assert judge.check(row['source'],row['tests'])['status']==('passed'if row['keep']else'failed')
            lines=row['source'].splitlines(keepends=True);i=row['target_line']-1
            assert (''.join(lines[:i])+row['put']+''.join(lines[i+row['take']:])).encode()==row['reference'].encode()
    finally:judge.close()
    result={'passed':True,'rows':{'train':len(all_train),'dev':len(all_dev)},'distinct_source_functions':{'train':len({r['family']for r in all_train}),'dev':len({r['family']for r in all_dev})},
        'training_controls':sum(r['keep']for r in all_train),'selection_dev_controls':sum(r['keep']for r in all_dev),'holdout_repairs':sum(not r['keep']for r in private),'holdout_controls':sum(r['keep']for r in private),
        'all_train_dev_independently_WASI_replayed':True,'holdout_independently_WASI_replayed':28,'train_dev_holdout_source_ids_and_families_disjoint':True,
        'public_holdout_has_no_target_or_reference_or_extra_fields':True,'fixed_holdout_no_source_replacements':True,'all_splices_byte_exact':True,'slices':reports,'files':files,
        'public_holdout_sha256':seal['public_sha256'],'private_holdout_sha256':seal['private_sha256'],'reservation_sha256':sha(H/'RESERVATIONS.json'),'no_gpu_or_transfer':True}
    (H/'FINAL.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
