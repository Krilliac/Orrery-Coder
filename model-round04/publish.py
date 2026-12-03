"""Publish source, fingerprints and measured outcomes on a separate private experiment branch."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from round import HERE,OUT,sha,read

REPO='Krilliac/Orrery-Coder'
BRANCH='experiments/workspace-repair-04'
CANON='05c97e289ea0bc2f67ad52534b1249820b186d94'
SRC=HERE/'publication'
LOCAL=HERE/'published-checkout'
SUB='experiments/round04'
def git(*args,cwd=LOCAL):
    command=['git','-c','credential.helper=','-c','credential.https://github.com.helper=!gh auth git-credential',*map(str,args)]
    return subprocess.check_output(command,cwd=cwd,text=True,encoding='utf8').strip()
def gh(*args):
    return subprocess.check_output(['gh','api',*args],text=True,encoding='utf8').strip()
def main():
    result=read(OUT/'decision.json')
    assert result['complete'] and not result['default_changed']
    privacy=json.loads(gh('repos/'+REPO))
    assert privacy['private'] and privacy['full_name']==REPO
    if gh('repos/'+REPO+'/git/ref/heads/main','--jq','.object.sha')!=CANON:
        raise ValueError('Private main changed since round start')
    manifest=read(SRC/'PUBLICATION.json')
    assert manifest['passed'] and sha(SRC/'PUBLICATION.json')=='aaa3a6068c19328bce6e48286d844f18c57af9fd6c2ad2adceed466eabc943f4'
    if not LOCAL.exists():
        git('clone','--no-tags','--single-branch','--branch','main','--depth','1','https://github.com/'+REPO+'.git',LOCAL,cwd=HERE)
    if git('rev-parse','HEAD')!=CANON or git('status','--porcelain'):raise ValueError('Expected clean canonical clone')
    if git('ls-remote','--heads','origin','refs/heads/'+BRANCH):raise ValueError('Existing remote branch; preserve it')
    git('switch','-c',BRANCH)
    target=LOCAL/SUB;target.mkdir(parents=True,exist_ok=False)
    for name,spec in manifest['files'].items():
        source=SRC/name
        if Path(name).name!=name or sha(source)!=spec['sha256'] or source.stat().st_size!=spec['bytes']:
            raise ValueError('Unexpected publication source '+name)
        shutil.copyfile(source,target/name)
    shutil.copyfile(SRC/'PUBLICATION.json',target/'RECIPE-VERIFICATION.json')
    shutil.copyfile(HERE/'RESULTS.md',target/'RESULTS.md')
    metrics={k:result[k] for k in ['training','workspace','function_guard','development','parent_development','conditional_teacher_history','chosen_stage','qualifies_for_tool_release','default_changed','selection_sha256','clean_train_sha256','clean_dev_sha256']}
    new=read(OUT/'new-clean-export.json')
    metrics['selected_export_receipt_sha256']=new['export_seal']
    optional=HERE/'same-tasks.json'
    if optional.is_file():metrics['same_task_end_to_end']=read(optional)
    (target/'SCORES.json').write_text(json.dumps(metrics,indent=2)+'\n',encoding='utf8')
    files=sorted(str(p.relative_to(LOCAL).as_posix()) for p in target.iterdir() if p.is_file())
    for name in files:
        b=(LOCAL/name).read_bytes().lower()
        if any(x in b for x in [b'c:\\users\\',b'd:\\codexscratch\\',b'-----begin private key-----']):raise ValueError('Unexpected workstation or credential marker')
    git('add','--',*files);assert set(git('diff','--cached','--name-only').splitlines())==set(files)
    git('diff','--cached','--check')
    git('commit','-m','Record measured 538M workspace-repair training round')
    oid=git('rev-parse','HEAD');git('push','origin',f'{oid}:refs/heads/{BRANCH}')
    assert git('ls-remote','--heads','origin','refs/heads/'+BRANCH).split()[0]==oid
    assert gh('repos/'+REPO+'/git/ref/heads/main','--jq','.object.sha')==CANON
    (HERE/'published.json').write_text(json.dumps({'commit':oid,'branch':BRANCH,'private':True,'files':len(files),'model_weights_published':False,'main':CANON},indent=2)+'\n',encoding='utf8')
    print('VERIFIED_PRIVATE_EXPERIMENT',oid,len(files))
if __name__=='__main__':main()
