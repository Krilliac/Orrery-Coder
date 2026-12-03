"""Publish the verified source package and its exact, source-only history refs."""
from pathlib import Path
import hashlib
import json
import re
import shutil
import subprocess
import sys

BASE=Path(__file__).resolve().parent
ARCHIVE=BASE.parent/'archive/source-reconciliation-other'
WORK=Path('D:/CodexScratch/orrery-source-integration-20261201')
PRIMARY=Path('D:/CodexScratch/orrery-coder-github-20261201')
ORIGINAL='cb930190176fdd3602f334d6a01247c55370053f'
REPOSITORY='Krilliac/Orrery-Coder'
SCOPE=('orrery','docs/research','notices/wasi','README.md','SOURCE_MAP.md','.gitignore',
       'requirements-training.txt','requirements-test.txt')

def git(*args, cwd=WORK):
    cmd=['git','-c','credential.helper=','-c','credential.https://github.com.helper=!gh auth git-credential',*map(str,args)]
    return subprocess.check_output(cmd,cwd=cwd,text=True,encoding='utf8').strip()

def private():
    state=json.loads(subprocess.check_output(['gh','api','repos/'+REPOSITORY],text=True))
    assert state['private'] and state['visibility']=='private' and state['full_name']==REPOSITORY
    assert git('remote','get-url','origin').removesuffix('.git').lower()=='https://github.com/'+REPOSITORY.lower()

def prepare():
    assert git('rev-parse','HEAD')==ORIGINAL and git('branch','--show-current')=='sync/complete-orrery'
    assert (WORK/'orrery/eval_downstream.py').is_file() and (WORK/'docs/research/INTAKE.json').is_file()
    shutil.copyfile(BASE/'SOURCE_MAP.md',WORK/'SOURCE_MAP.md')
    ignore=WORK/'.gitignore'
    text=ignore.read_text(encoding='utf8')
    if 'local-runs/' not in text.splitlines():
        ignore.write_text(text.rstrip()+'\nlocal-runs/\n',encoding='utf8',newline='\n')
    git('add','--',*SCOPE)
    files=git('diff','--cached','--name-only').splitlines()
    if not all(any(f==s or f.startswith(s+'/') for s in SCOPE) for f in files):raise ValueError('Unexpected staged paths')
    if len(files)<140:raise ValueError('Incomplete source intake')
    pattern=re.compile(rb'-----BEGIN [A-Z ]*PRIVATE KEY-----|\bgh[pousr]_[A-Za-z0-9]{30,}|\bhf_[A-Za-z0-9]{32,}|\bsk-(?:proj-)?[A-Za-z0-9_-]{32,}')
    for name in files:
        path=WORK/name
        if path.suffix.lower() in ('.bin','.pt','.gguf','.safetensors','.jsonl','.db','.exe','.dll') or path.stat().st_size>2*1024**2 or pattern.search(path.read_bytes()):
            raise ValueError('Unexpected payload or credential marker: '+name)
    # Original source and documentation retain author whitespace. Check new packaging files strictly.
    git('diff','--cached','--check','--','README.md','SOURCE_MAP.md','requirements-training.txt','requirements-test.txt','orrery/prepare_wasi.py')
    print(git('commit','-m','Integrate complete Orrery training and evaluation source with its verified checkpoint lineage'))
    print('PACKAGE',git('rev-parse','HEAD'),git('rev-parse','HEAD:orrery'))

def archive_refs(bundle):
    lines=git('bundle','list-heads',bundle).splitlines()
    mapping={}
    for line in lines:
        oid,ref=line.split()
        if not re.fullmatch(r'[a-f0-9]{40}',oid) or not re.fullmatch(r'refs/heads/sources/[A-Za-z0-9][A-Za-z0-9._-]*',ref):
            raise ValueError('Unscoped archive reference')
        mapping[ref]=oid
    return mapping

def publish(bundles):
    private()
    target=git('rev-parse','HEAD')
    assert git('rev-parse','HEAD^')==ORIGINAL and git('status','--porcelain')==''
    assert git('rev-parse',ORIGINAL+':checkpoints')==git('rev-parse','HEAD:checkpoints')
    assert json.loads((BASE/'canonical-cuda-full.json').read_text())['returncode']==0
    expected={}
    for bundle in bundles:
        if bundle.name=='orrery-source-variants-complete.bundle':
            if hashlib.sha256(bundle.read_bytes()).hexdigest()!='294300b5c91882c4f7a5df99ef3a059b2fb8fcec373807a52840d63ecb1969be':
                raise ValueError('Archive differs from independently imported bundle')
        refs=archive_refs(bundle)
        if expected.keys() & refs.keys():raise ValueError('Archive reference overlaps')
        git('bundle','verify',bundle)
        git('fetch','--no-tags',bundle,*[f'{ref}:refs/remotes/orrery-archive/{ref.removeprefix("refs/heads/")}' for ref in refs])
        expected.update(refs)
    assert len(expected)>=40
    for ref,oid in expected.items():
        assert git('rev-parse','refs/remotes/orrery-archive/'+ref.removeprefix('refs/heads/'))==oid
    remote={v.split()[1]:v.split()[0] for v in git('ls-remote','--heads','origin').splitlines()}
    assert remote.get('refs/heads/main') in (ORIGINAL,target)
    if any(ref in remote and remote[ref]!=oid for ref,oid in expected.items()):raise ValueError('Existing source ref differs')
    refs=[f'{oid}:{ref}' for ref,oid in expected.items()]
    git('push','--atomic','origin',f'{target}:refs/heads/main',*refs)
    reported={v.split()[1]:v.split()[0] for v in git('ls-remote','--heads','origin').splitlines()}
    assert reported['refs/heads/main']==target and all(reported.get(ref)==oid for ref,oid in expected.items())
    assert not git('status','--porcelain',cwd=PRIMARY)
    git('merge','--ff-only',target,cwd=PRIMARY)
    assert git('rev-parse','HEAD',cwd=PRIMARY)==target
    result={'private':True,'canonical_commit':target,'orrery_tree':git('rev-parse','HEAD:orrery'),
            'refs':expected,'bundle_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in bundles}}
    (BASE/'published-source.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print('PUBLISHED',target,len(expected))

if __name__=='__main__':
    if sys.argv[1:] == ['prepare']: prepare()
    elif sys.argv[1:2]==['publish'] and len(sys.argv)>=3:
        publish([ARCHIVE/name for name in sys.argv[2:]])
    else:raise SystemExit('Usage: prepare or publish <verified bundles>')
