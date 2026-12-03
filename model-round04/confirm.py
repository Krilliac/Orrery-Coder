"""Freeze a development choice, then grade the parent and the chosen challenger."""
from round import BASE, ENV, HERE, OLD, OUT, PY, REPO, ROOT, epoch, launch, read, sha, store
from pathlib import Path
import argparse
import json
import time

def wait(path,limit=1400):
    stop=time.monotonic()+limit
    while not path.is_file():
        if time.monotonic()>stop:raise TimeoutError(str(path))
        time.sleep(3)

def dev_grade(folder):
    summary=read(folder/'summary.json')
    assert summary['graded_episodes']==8 and not summary['stopped_for_infrastructure']
    changed=green=0
    for row in summary['results']:
        item=read(folder/(row['id']+'.json'));grade=item['grade']
        actual=any(item['before'].get(path)!=value for path,value in grade['after'].items() if path.endswith('.py'))
        changed+=int(actual)
        green+=int(actual and bool(grade['verification_after_last_edit']))
    return {'passed':summary['passed'],'changed_and_verified':green,'changed':changed,'tasks':8,
            'summary_sha256':sha(folder/'summary.json')}

def run_dev(label,src):
    out=OUT/('development-'+label)
    if not (out/'summary.json').is_file():
        launch('development-'+label,[PY,'-u','-m','orrery.tool_development','--model',src,'--model-id',label,'--out',out,
              '--episodes',8,'--max-actions',12,'--max-new-tokens',192,'--device','cuda'],540)
    return dev_grade(out)

def main():
    wait(OUT/'new-clean-export.json')
    paths={k:Path(read(OUT/(k+'-export.json'))['selected']) for k in ('repair','new-clean')}
    if not (OUT/'freeze.json').exists():
        dev={k:run_dev(k,p) for k,p in paths.items()}
        selected=max(dev,key=lambda k:(dev[k]['passed'],dev[k]['changed_and_verified'],dev[k]['changed'],k=='new-clean'))
        versions={'parent':str(BASE.resolve()),'candidate':str(paths[selected].resolve())}
        store(OUT/'freeze.json',{'candidate_selection_complete':True,'utc':epoch(),'models':versions,'chosen':selected,
              'development':dev,'parent_development':dev_grade(OLD/'tool-dev-wide-best'),
              'conditional_validation_sha256':sha(HERE/'mutations/validation.jsonl'),
              'model_seals':{k:sha(Path(p)/'export_integrity.json') for k,p in versions.items()},
              'protocol':sha(HERE/'PROTOCOL.md'),'addendum':sha(HERE/'AUDIT-ADDENDUM.md'),'suite_seal':sha(HERE/'eval/SEALED.json')})
    freeze=read(OUT/'freeze.json');models={k:Path(p) for k,p in freeze['models'].items()}
    for label,model in models.items():
        out=OUT/('confirmation-'+label)
        if not (out/'confirmation-identity.json').is_file():
            launch('confirmation-'+label,[PY,'-u',HERE/'eval/evaluate.py','--model',model,'--label',label,'--out',out,'--repo',REPO,
                  '--assets',ROOT/'eval','--selection-receipt',OUT/'freeze.json','--device','cuda'],600)
    gen=ROOT/'runs/continuation-02/trial_generate.py';wasm=ROOT/'eval/wasm';assets=ROOT/'eval/foundation-03/mbpp/development'
    out=OUT/'function-guard'
    if not (out/'generation.json').is_file():
        launch('function-guard',[PY,'-u',gen,'--model',models['candidate'],'--prompts',assets/'prompts.jsonl','--out',out,'--mode','direct'],260)
    if not (out/'score/summary.json').exists():
        launch('score-function',[wasm/'runtime-env/Scripts/python.exe','-m','orrery.wasm_python_eval','--runtime',wasm/'runtime','--suite',assets/'suite.json',
              '--completions',out/'answers.jsonl','--out',out/'score'],140)
    for label,model in models.items():
        output=OUT/('conditional-'+label)
        if not (output/'summary.json').exists():
            launch('conditional-'+label,[PY,'-u',HERE/'conditional_eval/evaluate.py','--model',model,'--label',label,
                  '--freeze',OUT/'freeze.json','--out',output,'--device','cuda','--batch-size',8],290)
    if not (OUT/'conditional-comparison.json').is_file():
        launch('conditional-comparison',[PY,HERE/'conditional_eval/compare.py','--parent',OUT/'conditional-parent','--candidate',OUT/'conditional-candidate',
              '--out',OUT/'conditional-comparison.json'],60)
    print('CONFIRMED',freeze['chosen'],flush=True)
if __name__=='__main__':main()
