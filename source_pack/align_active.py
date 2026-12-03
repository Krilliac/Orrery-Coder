"""Align managed Orrery source paths after publication. Preserve earlier working files."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import tempfile

HERE=Path(__file__).resolve().parent
PRIMARY=Path("D:/CodexScratch/orrery-coder-github-20261201")
RUN=Path("D:/CodexScratch/orrery-coder-20261201")
D=RUN/"runs/foundation-03"
TARGETS={"desktop":Path("C:/Users/Nathan/Desktop/astra_construct0"),"coder":RUN/"worktree"}
BACKUP=D/"source-reconciliation/active-backup"

def sha(data):
    return hashlib.sha256(data).hexdigest()
def lf(data):
    return data.replace(b'\r\n',b'\n')
def git(root,*args):
    return subprocess.check_output(['git',*map(str,args)],cwd=root)
def install(path,contents):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        tmp=Path(f.name)
        f.write(contents)
    try:os.replace(tmp,path)
    finally:tmp.unlink(missing_ok=True)
def main():
    release=json.loads((HERE/'published-source.json').read_text())
    ref=release['canonical_commit']
    assert git(PRIMARY,'rev-parse','HEAD').decode().strip()==ref
    paths=git(PRIMARY,'ls-tree','-r','--name-only',ref,'--','orrery').decode().splitlines()
    baseline=json.loads((D/'source-reconciliation/closure/coder-baseline.json').read_text())
    inventory=json.loads((D/'source-reconciliation/desktop/manifest.json').read_text())
    prior={x['path']:x for x in inventory['files']}
    expected={name:git(PRIMARY,'show',ref+':'+name) for name in paths}
    if not set(baseline['files']).issubset(expected):
        raise ValueError('An original canonical package source is missing')
    allow_change={'orrery/CODING.md'}
    for name,val in baseline['files'].items():
        if name not in allow_change and sha(lf(expected[name]))!=sha(lf(git(TARGETS['coder'],'show',baseline['commit']+':'+name))):
            raise ValueError('Unexpected change to a baseline source: '+name)
    change=[]
    for label,root in TARGETS.items():
        for name,contents in expected.items():
            target=root/name
            if (not target.resolve().is_relative_to((root/'orrery').resolve()) or target.is_symlink()
                    or (target.exists() and not target.is_file())):
                raise ValueError('Unexpected destination')
            old=target.read_bytes() if target.is_file() else None
            if old is not None and lf(old)==lf(contents):continue
            if old is not None:
                known=prior.get(name,{}).get(label)
                if known is None or sha(old)!=known['sha256']:
                    raise ValueError('Changed or unbound existing user source '+str(target))
            change.append((label,name,target,contents,old))
    if (BACKUP/'alignment.json').exists():
        raise ValueError('Already aligned; preserve the original backup')
    if git(TARGETS['coder'],'rev-parse','HEAD').decode().strip()!=baseline['commit'] or git(TARGETS['coder'],'status','--porcelain').strip():
        raise ValueError('Active trainer checkout changed since intake')
    git(TARGETS['coder'],'switch','-c','codex/orrery-canonical-source-20261202')
    for label,name,path,contents,old in change:
        if old is not None:
            copy=BACKUP/label/name
            copy.parent.mkdir(parents=True,exist_ok=True)
            with copy.open('xb') as f:f.write(old)
            if sha(copy.read_bytes())!=sha(old):raise ValueError('Backup failed')
    for label,name,path,contents,old in change:
        current=path.read_bytes() if path.is_file() else None
        if current!=old:raise ValueError('Source changed during synchronization')
        install(path,contents)
    for root in TARGETS.values():
        if not all(lf((root/n).read_bytes())==lf(expected[n]) for n in paths):
            raise ValueError('Active package does not match Git')
    staged=[n for k,n,p,data,old in change if k=='coder']
    git(TARGETS['coder'],'add','--',*staged)
    if set(git(TARGETS['coder'],'diff','--cached','--name-only').decode().splitlines())!=set(staged):
        raise ValueError('Unexpected staged paths in the active trainer')
    git(TARGETS['coder'],'commit','-m','Align the active Orrery package with private source '+ref[:12])
    if git(TARGETS['coder'],'rev-parse','HEAD:orrery').decode().strip()!=release['orrery_tree']:
        raise ValueError('Committed trainer package tree differs from private Git')
    report={'canonical_commit':ref,'orrery_tree':release['orrery_tree'],'tracked_package_paths':len(paths),
            'matched_working_trees':{k:str(v/'orrery') for k,v in TARGETS.items()},
            'comparison':'Exact bytes after CRLF-to-LF normalization for text', 'backup':str(BACKUP),
            'changes':[{'root':k,'path':n,'prior_sha256':sha(old) if old is not None else None,
                        'installed_sha256':sha(data)} for k,n,p,data,old in change]}
    (BACKUP/'alignment.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print('MATCH',len(paths),'from',ref,'files installed',len(change),'backup',BACKUP)
if __name__=='__main__':main()
