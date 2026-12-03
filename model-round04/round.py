"""Run and audit the two bounded training stages on the main workstation."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime,timezone

HERE=Path(__file__).resolve().parent
ROOT=Path('D:/CodexScratch/orrery-coder-20261201')
REPO=ROOT/'worktree'
OLD=ROOT/'runs/foundation-03'
OUT=ROOT/'runs/coding-round-04'
BASE=Path(json.loads((OLD/'wide-selection.json').read_text())['selected'])
PY=Path('C:/Users/Nathan/Desktop/astra_construct0/.venv-cuda/Scripts/python.exe')
ENV={**os.environ,'PYTHONPATH':str(REPO),'HF_HUB_OFFLINE':'1','HF_HUB_DISABLE_TELEMETRY':'1','PYTHONUTF8':'1','PYTHONDONTWRITEBYTECODE':'1',
     'TOKENIZERS_PARALLELISM':'false','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','CUDA_VISIBLE_DEVICES':'0'}
def epoch():return datetime.now(timezone.utc).isoformat()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def store(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():raise FileExistsError(path)
    temp=path.with_suffix(path.suffix+'.pending')
    temp.write_text(json.dumps(obj,indent=2)+'\n',encoding='utf8')
    temp.replace(path)
def launch(label,argv,limit):
    start=time.monotonic()
    begin=epoch()
    with (OUT/(label+'.log')).open('x',encoding='utf8') as log:
        result=subprocess.run(list(map(str,argv)),cwd=REPO,env=ENV,stdout=log,stderr=subprocess.STDOUT,timeout=limit)
    store(OUT/(label+'.command.json'),{'start':begin,'end':epoch(),'seconds':round(time.monotonic()-start,1),'exit_code':result.returncode,'command':list(map(str,argv))})
    if result.returncode:raise RuntimeError(f'{label} failed, inspect its log')
def train(kind):
    OUT.mkdir(parents=True,exist_ok=True)
    if kind=='repair' and not (OUT/'protocol.json').exists():
        store(OUT/'protocol.json',{'utc':epoch(),'protocol_sha256':sha(HERE/'PROTOCOL.md'),'base':str(BASE),'base_seal':sha(BASE/'export_integrity.json'),
                                  'eval_seal':sha(HERE/'eval/SEALED.json'),'main_workstation':True})
    if sha(HERE/'PROTOCOL.md')!=read(OUT/'protocol.json')['protocol_sha256']:raise ValueError('Experiment protocol changed')
    initial=kind=='repair'
    model=BASE if initial else Path(read(OUT/'repair-export.json')['selected'])
    data=HERE/('mix-'+kind);manifest=read(data/'manifest.json')
    for split in ('train','dev'):
        assert sha(data/(split+'.jsonl'))==manifest[split]['sha256']
    steps=360 if initial else 1100
    label='sft-'+kind
    dest=OUT/label
    command=[PY,'-u','-m','orrery.posttrain_code','--model',model,'--train',data/'train.jsonl','--validation',data/'dev.jsonl',
        '--out',dest,'--device','cuda','--tool-dialogues','--max-length',2048,'--batch-size',2,'--grad-accum',3,'--compute-microbatch',1,
        '--padding-multiple',32,'--causal-right-padding','--steps',steps,'--lr',0.000045 if initial else 0.000065,
        '--warmup',25 if initial else 55,'--weight-decay',0.01,'--log-every',20,'--eval-every',180 if initial else 350,
        '--save-every',180 if initial else 350,'--max-validation-examples',96,'--max-train-seconds',390 if initial else 720,
        '--seed',42011 if initial else 42012]
    launch(label,command,760 if initial else 1050)
    receipt=read(dest/'clock-result.json');export=Path(receipt['export_root'])
    if not export.resolve().is_relative_to(dest.resolve()):raise ValueError('Unexpected export directory')
    best=int(receipt.get('best_step') or 0);selected=export/('best' if best>0 else 'last')
    seal=read(selected/'export_integrity.json')
    for name,val in seal['files'].items():
        assert Path(name).name==name and sha(selected/name)==val
    store(OUT/(kind+'-export.json'),{'selected':str(selected),'selected_step':best or int(receipt['step']),'run':str(dest),'step':receipt['step'],
        'initial_model':str(model),'mixture_sha256':sha(data/'manifest.json'),'export_seal':sha(selected/'export_integrity.json'),
        'stopped_by_clock':receipt['stopped_by_clock']})
    print('VERIFIED',kind,selected,receipt['step'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('kind',choices=['repair','new','new-clean']);train(p.parse_args().kind)
