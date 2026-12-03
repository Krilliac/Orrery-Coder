"""One approved TRAIN-only already-correct control supplement, no dev/test access."""
from pathlib import Path
from collections import Counter
import hashlib
import importlib.util
import json
import os
import sys
import sysconfig

H=Path(__file__).resolve().parent;ROUND=H.parent;ROOT=Path('D:/CodexScratch/orrery-coder-20261201')
os.environ.update(CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',RAYON_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
if not os.environ.get('PROCESSOR_ARCHITECTURE')and sysconfig.get_platform()=='win-amd64':os.environ['PROCESSOR_ARCHITECTURE']='AMD64'
sys.path.insert(0,str(ROOT/'worktree'));sys.path.append(str(ROOT/'eval/wasm/runtime-env/Lib/site-packages'))
from orrery.wasm_python_eval import WasmPythonJudge


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    target=H/'controls-train.jsonl'
    if target.exists():raise FileExistsError('Preserve the single control supplement')
    source=H/'fit-v1/cases-train.jsonl';fit=json.loads((H/'fit-v1/manifest.json').read_text())
    assert sha(source)==fit['files']['cases-train.jsonl']
    cases=[json.loads(line)for line in source.read_text(encoding='utf8').splitlines()if line.strip()]
    cases.sort(key=lambda c:hashlib.sha256(('r08-working-controls-v1'+c['family']).encode()).hexdigest())
    spec=importlib.util.spec_from_file_location('fixed_proposals',ROUND/'proposals.py');proposal=importlib.util.module_from_spec(spec);spec.loader.exec_module(proposal)
    assert sha(ROUND/'proposals.py')==fit['generator_sha256']
    judge=WasmPythonJudge(ROOT/'eval/wasm/runtime',seconds=1.0,fuel=3_000_000_000,memory_mib=192,output_bytes=1600)
    groups=[];statistics=Counter();proof=[]
    try:
        for case in cases:
            if len(groups)>=50:break
            assert case['split']=='train'and case['source_provenance']['split']=='train'
            reference=case['reference'];candidates=[]
            for candidate in proposal.propose(reference,12):
                p=judge.check(candidate['source'],case['tests']);e=judge.check(candidate['source'],case['extra_tests'])if case['extra_tests']else p
                if p['status']not in {'passed','failed'}or e['status']not in {'passed','failed'}:
                    statistics['resource_candidate_dropped']+=1;continue
                correct=p['passed']and e['passed'];unchanged=candidate['source']==reference
                candidates.append({**candidate,'correct':correct,'public_passed':p['passed'],'extra_passed':e['passed'],'origin':'generic_source_only_working_control'})
                statistics[('unchanged'if unchanged else'changed')+('/true'if correct else'/false')]+=1
            assert any(c['source']==reference and c['correct']for c in candidates)
            if not any(not c['correct']for c in candidates):statistics['all_passing_group_skipped']+=1;continue
            # Same request as its buggy-source training counterpart: no control
            # preamble can reveal whether the unchanged candidate is positive.
            request=case['request']
            group={k:case[k]for k in ('family','group_id','source_identity','split','path','tests','source_provenance')}
            group.update(id='r08-working/'+case['id'],request=request,source=reference,candidates=candidates,control=True,parent_bug_case_id=case['id'])
            groups.append(group)
            proof.append({'id':group['id'],'family':group['family'],'source_identity':group['source_identity'],'source_sha256':hashlib.sha256(reference.encode()).hexdigest(),'candidate_labels':[{k:c[k]for k in ('source_sha256','correct','public_passed','extra_passed')}for c in candidates]})
    finally:judge.close()
    assert len(groups)==len({g['family']for g in groups})==50
    with target.open('x',encoding='utf8',newline='\n')as stream:
        for group in groups:stream.write(json.dumps(group,ensure_ascii=False)+'\n')
    proofpath=H/'controls-proof.json';proofpath.write_text(json.dumps(proof,indent=2)+'\n',encoding='utf8')
    receipt={'sealed':True,'approved_additions':1,'groups':len(groups),'distinct_existing_train_families':50,'source_cases_sha256':sha(source),'generator_sha256':sha(ROUND/'proposals.py'),'selection':'Fixed salted training-family hash order; require a verified passing unchanged proposal and a failing candidate. No provider-dev/test source accessed.','statistics':dict(statistics),'ranker_input_contract':'Only request/source/tests/candidate.source; tests is public subset. No execution flags, control metadata, source provenance or extra checks as features.','label_scope':'All admitted candidates checked WASI on public+extra original TRAIN checks; unchanged=true, changed may pass or fail. Reference insertion not used.','files':{'controls-train.jsonl':sha(target),'controls-proof.json':sha(proofpath)}}
    (H/'controls-manifest.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
    print(json.dumps(receipt),flush=True)


if __name__=='__main__':main()
