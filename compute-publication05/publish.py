"""Publish the explicit research payload to a fresh branch in the private Orrery repo."""
from pathlib import Path
import argparse,hashlib,json,re,shutil,subprocess

HERE=Path(__file__).resolve().parent
REPO='Krilliac/Orrery-Coder'
DEST='experiments/compute05'
def git(root,*args):
    return subprocess.check_output(['git','-c','credential.helper=','-c','credential.https://github.com.helper=!gh auth git-credential',*map(str,args)],cwd=root,text=True,encoding='utf8').strip()
def api(*args):return subprocess.check_output(['gh','api',*args],text=True,encoding='utf8').strip()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report',type=Path,required=True)
    p.add_argument('--expected-main',required=True)
    p.add_argument('--branch',default='experiments/compute-05')
    p.add_argument('--publish',action='store_true',help='Commit and push after validating the explicit payload')
    a=p.parse_args()
    if not re.fullmatch(r'[0-9a-f]{40}',a.expected_main):raise ValueError('Expected full main commit SHA')
    if not re.fullmatch(r'experiments/[a-z0-9][a-z0-9._-]{1,60}',a.branch):raise ValueError('Expected one named experiment branch')
    payload=HERE/'payload';manifest=json.loads((payload/'PACKAGE.json').read_text())
    allow=set(manifest['files'])|{'PACKAGE.json','README.md','fresh.py'}
    if not a.report.is_file() or a.report.stat().st_size>100000:raise ValueError('Expected the finished research report')
    credential=re.compile(rb'-----BEGIN [A-Z ]*PRIVATE KEY-----|\bgh[pousr]_[a-zA-Z0-9]{30,}|\bhf_[a-zA-Z0-9]{32,}')
    if credential.search(a.report.read_bytes()):raise ValueError('Credential marker in final report')
    for name,spec in manifest['files'].items():
        f=payload/name
        if not f.resolve().is_relative_to(payload.resolve())or f.stat().st_size!=spec['bytes']or sha(f)!=spec['sha256']:raise ValueError('Changed payload '+name)
    actual={str(f.relative_to(payload).as_posix())for f in payload.rglob('*')if f.is_file()}
    if actual!=allow:raise ValueError('Unexpected payload files: '+str(actual^allow))
    if any(credential.search((payload/n).read_bytes())for n in allow):raise ValueError('Credential marker in payload')
    if not a.publish:
        print('REVIEW_READY',len(allow)+1,'files','report_sha256',sha(a.report));return
    private=json.loads(api('repos/'+REPO))
    if not private.get('private')or private.get('visibility')!='private'or private.get('full_name')!=REPO:raise ValueError('Private destination differs')
    if api('repos/'+REPO+'/git/ref/heads/main','--jq','.object.sha')!=a.expected_main:raise ValueError('Canonical main changed')
    local=HERE/'checkout'
    if local.exists():raise FileExistsError('Preserve prior publication checkout')
    git(HERE,'clone','--single-branch','--branch','main','--depth','1','https://github.com/'+REPO+'.git',local)
    if git(local,'rev-parse','HEAD')!=a.expected_main or git(local,'status','--porcelain'):raise ValueError('Fresh clone mismatch')
    if git(local,'ls-remote','--heads','origin','refs/heads/'+a.branch):raise ValueError('Branch already exists')
    git(local,'switch','-c',a.branch)
    target=local/DEST;shutil.copytree(payload,target);shutil.copyfile(a.report,target/'REPORT.md')
    files=sorted(str(f.relative_to(local).as_posix())for f in target.rglob('*')if f.is_file())
    implementation=HERE.parent/'compute-lab05'/'prefill-patch'/'logits-to-keep.patch'
    spec=json.loads((payload/'prefill-patch'/'manifest.json').read_text())
    if spec['source_commit']!=a.expected_main or sha(implementation)!=spec['patch_sha256']:
        raise ValueError('Implementation patch differs from the independently tested copy')
    git(local,'apply','--check',implementation)
    git(local,'apply',implementation)
    patched=local/'orrery'/'modeling_orrery.py'
    if hashlib.sha256(patched.read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=spec['patched_source_sha256']:
        raise ValueError('Patched model differs from the verified implementation')
    files.extend(['orrery/modeling_orrery.py','orrery/tests/test_logits_to_keep.py'])
    git(local,'add','--',*files)
    if set(git(local,'diff','--cached','--name-only').splitlines())!=set(files):raise ValueError('Staged files differ')
    git(local,'diff','--cached','--check')
    git(local,'commit','-m','Record bounded compute research and measured controls')
    commit=git(local,'rev-parse','HEAD');git(local,'push','origin',commit+':refs/heads/'+a.branch)
    if git(local,'ls-remote','--heads','origin','refs/heads/'+a.branch).split()[0]!=commit:raise ValueError('Remote commit mismatch')
    if api('repos/'+REPO+'/git/ref/heads/main','--jq','.object.sha')!=a.expected_main:raise ValueError('Canonical main changed')
    final=json.loads(api('repos/'+REPO));assert final['private']
    result={'private':True,'branch':a.branch,'commit':commit,'main':a.expected_main,'files':len(files),'report_sha256':sha(a.report),'package_sha256':sha(payload/'PACKAGE.json')}
    (HERE/'PUBLISHED.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8');print(json.dumps(result))
if __name__=='__main__':main()
