"""Synthetic plumbing self-test only; no actual model-performance claims."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import tempfile

H=Path(__file__).resolve().parent


def run(*args):
    result=subprocess.run([sys.executable,str(H/'grade_indomain.py'),*map(str,args)],capture_output=True,text=True,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','CUDA_VISIBLE_DEVICES':'-1'})
    if result.returncode:raise RuntimeError(result.stdout[-1500:]+result.stderr[-2000:])
    return result


def write_lines(path,rows):path.write_text(''.join(json.dumps(r)+'\n'for r in rows),encoding='utf8')


def main():
    inputs=json.loads((H/'indomain-input.json').read_text());private=json.loads((H/'indomain-outcomes.json').read_text());labels={r['id']:r for r in private['cases']}
    with tempfile.TemporaryDirectory(dir=H,prefix='grader-selftest-')as temp:
        root=Path(temp);scores=[]
        for group in inputs['groups']:
            values=[float(row['correct'])for row in labels[group['id']]['candidates']]
            scores.append({'id':group['id'],'scores':values,'input_sha256':hashlib.sha256((H/'indomain-input.json').read_bytes()).hexdigest(),'source_sha256':[c['source_sha256']for c in group['candidates']],'order':sorted(range(len(values)),key=lambda i:(-values[i],i))})
        scorepath=root/'synthetic-oracle.jsonl';write_lines(scorepath,scores)
        rankout=root/'rank.json';run('ranker','--scores','synthetic='+str(scorepath),'--out',rankout)
        report=json.loads(rankout.read_text());assert report['groups']==24 and report['systems']['synthetic']['top1']['correct']==private['oracle_covered_groups']
        scores[0]['source_sha256'][0]='0'*64;bad=root/'bad.jsonl';write_lines(bad,scores)
        rejected=subprocess.run([sys.executable,str(H/'grade_indomain.py'),'ranker','--scores','bad='+str(bad),'--out',str(root/'rejected.json')],capture_output=True)
        assert rejected.returncode!=0 and not (root/'rejected.json').exists()
        # Gold native actions only exercise the grader; these files are never
        # admitted to training or confused with actual model generations.
        public=json.loads((H/'indomain-native-public.json').read_text());ids={r['id']for r in public}
        original=[json.loads(line)for line in (H/'v1/tool-dev.jsonl').read_text().splitlines()]
        native=[{'id':r['id'],'family':r['family'],'candidates':[{'text':r['response']},{'text':'invalid-json'}]}for r in original if r['id']in ids]
        start=root/'start.jsonl';weighted=root/'weighted.jsonl';write_lines(start,native);write_lines(weighted,native)
        nativeout=root/'native.json';run('native','--start',start,'--weighted',weighted,'--out',nativeout)
        result=json.loads(nativeout.read_text());assert result['groups']==24
        assert all(result['arms'][arm]['greedy_top1']['correct']==24 for arm in ('start','weighted'))
        assert all(not v['improved']and not v['harmed']for v in result['paired_transitions'].values())
        selected=json.loads(nativeout.with_suffix('.selection.json').read_text());assert selected['extra_assertions_loaded']is False
    receipt={'passed':True,'synthetic_only':True,'ranker_full_denominator_and_oracle':True,'candidate_hash_mismatch_rejected':True,'native_actual_workspace_edits_and_two_arm_parity':True,'public_selection_durable_before_extra_load':True,'models_rescored':False,'gpu_used':False,'grader_sha256':hashlib.sha256((H/'grade_indomain.py').read_bytes()).hexdigest()}
    (H/'GRADER-TESTED.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
    print(json.dumps(receipt),flush=True)


if __name__=='__main__':main()
