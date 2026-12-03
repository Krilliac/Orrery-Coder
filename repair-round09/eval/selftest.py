"""Synthetic actions test functional auditing and fixed final contrast in an isolated clone."""
import ast
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from common import H, read, sha, write
from score import validate_case

def run(root,*args,fail=False):
    result = subprocess.run([sys.executable,'-B',str(root/'score.py'),*map(str,args)],capture_output=True,text=True)
    if fail:
        assert result.returncode!=0
        return
    if result.returncode:raise AssertionError(result.stderr[-1600:])

def candidates(root,split,label):
    public = read(root/split/'public.json')
    private = {r['id']:r for r in read(root/split/'private.json')}
    rows = []
    noop = json.dumps({'tool':'final','args':{'answer':'No change','confidence':'high','status':'complete'}})
    for index,case in enumerate(public):
        fix = json.dumps({'tool':'edit','args':{'path':case['path'],'old':case['source'],'new':private[case['id']]['reference']}})
        texts = [noop]*4
        if case['kind']=='repair':
            if label in ('joint384','xt384') or label=='xt1152' and (split=='final' or index<7):texts[1]=fix
            elif label=='joint1152':texts[0]=fix
        elif label=='joint1152':
            name = next(n for n in ast.parse(case['source']).body if isinstance(n,ast.FunctionDef)).name
            texts[0] = json.dumps({'tool':'edit','args':{'path':case['path'],'old':case['source'],'new':'def '+name+'(*args,**kwargs):\n    return None\n'}})
        rows.append({'id':case['id'],'candidates':[{'text':text,'tokens':1} for text in texts]})
    path = root/(split+'-'+label+'.jsonl')
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
    return path

def main():
    root = Path(tempfile.mkdtemp(prefix='qa-',dir=H))
    for name in ('score.py','common.py','protocol.json'):shutil.copyfile(H/name,root/name)
    for split in ('dev','final'):shutil.copytree(H/split,root/split)
    order = read(H/'protocol.json')['model_order']
    scores = []
    for label in order:
        path = candidates(root,'dev',label)
        out = root/('score-'+label)
        run(root,'select','--public',root/'dev/prepared-public.json','--input',path,'--label',label,'--out',out)
        assert read(out/'selection.json')['hidden_tests_read'] is False
        run(root,'grade','--private',root/'dev/private.json','--out',out)
        scores.extend(['--score',label+'='+str(out)])
    run(root,'choose',*scores)
    choice = read(root/'model-selection.json')
    assert choice['selected_label']=='joint384'
    assert 'joint1152' not in choice['eligible']
    assert choice['required_final_contrast']==['ref08','xt1152']
    assert read(root/'score-joint1152/metrics.json')['groups']['working_control']['methods']['native_greedy']['damage']==4
    run(root,'export-final','--out',root/'final-export.json')
    assert sha(root/'final-export.json')==read(root/'final/seal.json')['prepared_public_sha256']
    paths = {}
    for label in ('ref08','xt1152'):
        path = candidates(root,'final',label)
        paths[label] = root/('final-'+label)
        run(root,'select','--public',root/'final/prepared-public.json','--input',path,'--label',label,'--out',paths[label])
        if label=='ref08':run(root,'grade','--private',root/'final/private.json','--out',paths[label],fail=True)
    for label in ('ref08','xt1152'):run(root,'grade','--private',root/'final/private.json','--out',paths[label])
    assert read(paths['xt1152']/'metrics.json')['groups']['repair']['methods']['public_selected_K4']['passes']==22
    run(root,'grade','--private',root/'final/private.json','--out',paths['xt1152'],fail=True)
    case = read(H/'dev/public.json')[0]
    for key,value in (('path','../outside.py'),('id','../../outside'),('reference','secret'),('target_line',3)):
        bad = dict(case);bad[key]=value
        try:validate_case(bad)
        except ValueError:pass
        else:raise AssertionError('Unsafe or teacher-bearing public case accepted')
    assert not (H/'model-selection.json').exists() and not list(H.glob('final-consumed-*.json'))
    result = {'synthetic_only':True,'all_tasks_retained':True,'raw_working_damage_detected':4,'public_before_hidden':True,
        'fixed_final_contrast_despite_other_dev_winner':True,'both_final_inputs_fixed_before_hidden':True,'once_only_final':True,
        'public_teacher_and_path_checks':True,'actual_final_unconsumed':True,'artifact_directory':str(root)}
    write(H/'selftest-verification.json',result)
    print(json.dumps(result))

if __name__=='__main__':main()
