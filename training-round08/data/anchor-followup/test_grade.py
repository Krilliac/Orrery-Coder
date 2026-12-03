"""Synthetic oracle/interface plumbing checks; no model performance or new cohort."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import tempfile

H=Path(__file__).resolve().parent


def main():
    public=json.loads((H/'public.json').read_text());private={r['id']:r for r in [json.loads(line)for line in (H/'private.jsonl').read_text().splitlines()]}
    with tempfile.TemporaryDirectory(dir=H,prefix='grader-test-')as work:
        work=Path(work);streams={name:[]for name in ('start','short','line')}
        for case in public:
            if case['kind']=='repair':answer={'tool':'edit','args':{'path':case['path'],'old':case['source'],'new':private[case['id']]['reference']}}
            else:answer={'tool':'final','args':{'answer':'The source already passes its visible check.','confidence':'high','status':'complete'}}
            good=json.dumps(answer)
            bad=json.dumps({'tool':'edit','args':{'path':case['path'],'old':'MISSING_ANCHOR_SENTINEL','new':'x'}})
            streams['start'].append({'id':case['id'],'family':case['family'],'candidates':[{'text':bad},{'text':good}]})
            for arm in ('short','line'):streams[arm].append({'id':case['id'],'family':case['family'],'candidates':[{'text':good},{'text':'invalid-json'}]})
        argv=[sys.executable,str(H/'grade.py')]
        for arm,items in streams.items():
            path=work/(arm+'.jsonl');path.write_text(''.join(json.dumps(r)+'\n'for r in items),encoding='utf8')
            argv+=['--arm',arm+'='+str(path)]
        output=work/'graded.json';argv+=['--out',str(output)]
        result=subprocess.run(argv,capture_output=True,text=True,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','CUDA_VISIBLE_DEVICES':'-1'})
        if result.returncode:raise RuntimeError(result.stdout[-1000:]+result.stderr[-2000:])
        report=json.loads(output.read_text())
        assert report['groups']==28 and report['repairs']==24 and report['controls']==4
        assert report['arms']['start']['by_kind']['repair']['K1']['protocol_pass']==0
        assert report['arms']['start']['first_action']['repair/anchor_rejected']==24
        assert report['arms']['start']['by_kind']['repair']['K4']['protocol_pass']==24
        assert report['arms']['start']['by_kind']['working_control']['K1']['damage']==0
        for arm in ('short','line'):
            assert report['arms'][arm]['by_kind']['repair']['K1']['protocol_pass']==24
            assert report['arms'][arm]['by_kind']['working_control']['K1']['protocol_pass']==4
            assert report['arms'][arm]['first_action']['repair/groundable_edit']==24
            assert report['arms'][arm]['by_kind']['working_control']['K4']['source_changed']==0
        selection=json.loads(output.with_suffix('.selection.json').read_text());assert not selection['extra_assertions_loaded']
    proof={'passed':True,'synthetic_only':True,'same_fixed_cohort':True,'no_model_calls':True,'groups':28,'missing_anchor_rejection':True,'K1_K4_public_selection_then_private_grade':True,'repair_control_denominators_separate':True,'unchanged_control_not_false_damage':True,'public_choices_durable_before_private_load':True,'grader_sha256':hashlib.sha256((H/'grade.py').read_bytes()).hexdigest()}
    (H/'GRADER-TESTED.json').write_text(json.dumps(proof,indent=2)+'\n',encoding='utf8');print(json.dumps(proof),flush=True)


if __name__=='__main__':main()
