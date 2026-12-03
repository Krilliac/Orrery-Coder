"""Scoped canonical Orrery intake; exclusive new paths, no Git writes."""
import hashlib,json,re,subprocess
from pathlib import Path
SOURCE=Path('D:/CodexScratch/orrery-coder-20261201/worktree')
DEST=Path('D:/CodexScratch/orrery-source-integration-20261201')
DOCREF='0c0aaecb52b4fdf936be86d63a8c3ffd851ec58b'
EVALREF='4702004a80be455225456ff26dfe7fa42cb22825'

def git(*args):return subprocess.run(['git','--no-optional-locks',*args],cwd=SOURCE,capture_output=True,check=True).stdout
def sha(raw):return hashlib.sha256(raw).hexdigest()
def main():
    paths=[('orrery/eval_downstream.py',EVALREF),('orrery/tests/test_eval_downstream.py',EVALREF)]
    paths += [(p,DOCREF) for p in git('ls-tree','-r','--name-only',DOCREF,'--','docs/research').decode().splitlines()]
    planned=[]
    for path,ref in paths:
        target=DEST/path
        if target.exists():raise FileExistsError('Will not overwrite existing '+path)
        raw=git('show',ref+':'+path);text=raw.decode('utf-8');changes=[]
        if re.search(r'ghp_[A-Za-z0-9]{20}|github_pat_[A-Za-z0-9_]{20}|hf_[A-Za-z0-9]{30}',text):raise ValueError('Credential-like source content refused')
        if path.endswith('.md'):
            if path=='docs/research/README.md':
                text+='\n\n## Source and status\n\nThese research notes are a historical snapshot imported from original commit `'+DOCREF+'`. Numerical results describe the recorded experiments; they have not been rerun as validation of the current package. The chart is the original SVG source. Local benchmark and monitoring directories are written as role-based placeholders.\n\nThe runnable package lives in `orrery/`. The independent downstream harness is available with `python -m orrery.eval_downstream --help`; it requires explicit local, hash-manifested datasets and never downloads them automatically. Data preparation and per-document scoring are provided by `orrery/build_holdout.py` and `orrery/score_docs.py`. No benchmark datasets, actor transcripts, checkpoint payloads or machine logs are included with these notes.\n'
            else:
                lines=text.splitlines(keepends=True)
                lines.insert(1,'\n> Historical research snapshot; see [source and status](README.md#source-and-status).\n')
                text=''.join(lines)
            changes.append('Added historical-source/status notice; retained methodology and numerical results')
            replacements={
                r'C:\\rocmbench\\venv':'ROCM_BENCH_VENV',r'C:\rocmbench\venv':'ROCM_BENCH_VENV',
                r'C:\\gpuwatch\\logs':'GPUWATCH_LOG_DIR',r'C:\gpuwatch\logs':'GPUWATCH_LOG_DIR',
                r'C:\rocmbench\bench_results*.json':'ROCM_BENCH_RESULTS_GLOB',
                r'C:\gpuwatch\gpu-watch.ps1':'GPUWATCH_SCRIPT',
                r'C:\Windows\LiveKernelReports':r'%SystemRoot%\LiveKernelReports'}
            for old,new in replacements.items():
                if old in text:text=text.replace(old,new);changes.append('Replaced machine-local path with portable role/system-root reference')
        result=text.encode('utf-8') if path.endswith('.md') else raw
        planned.append((target,result,{'source_commit':ref,'source_path':path,'source_sha256':sha(raw),
            'destination_path':path,'destination_sha256':sha(result),'changes':changes}))
    for target,raw,row in planned:
        target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('xb') as f:f.write(raw)
    manifest={'source_kind':'original local Git object database; hashes pinned by commit',
        'files':[row for target,raw,row in planned],'no_existing_files_overwritten':True,
        'existing_data_scoring_unchanged':['orrery/build_holdout.py','orrery/score_docs.py'],
        'evaluation_methodology_preserved':True,'pending_adaptation':'CPU Engram-safe evaluation placement and focused tests'}
    path=DEST/'docs/research/INTAKE.json'
    with path.open('x',encoding='utf-8') as f:f.write(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'new_files':len(planned),'provenance_file':'docs/research/INTAKE.json','existing_files_overwritten':0}))

if __name__=='__main__':main()
