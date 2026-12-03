"""Run one bounded round-four training stage from externally supplied sealed inputs."""
from pathlib import Path
import argparse
from datetime import datetime,timezone
import hashlib,json,os,subprocess,sys,time

HERE=Path(__file__).resolve().parent

def sha(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source,'sha256').hexdigest()

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('repair','new-clean'))
    parser.add_argument('--model',type=Path,required=True,help='Native parent export, or sealed warm-up export for new-clean')
    parser.add_argument('--mixture',type=Path,required=True,help='Prepared mix-repair or mix-new-clean directory')
    parser.add_argument('--out',type=Path,required=True,help='Fresh training output directory')
    parser.add_argument('--repo',type=Path,default=Path.cwd(),help='Checkout containing the orrery package')
    parser.add_argument('--device',default='cuda',help='The historical run used cuda; supply cpu for software checks')
    parser.add_argument('--dry-run',action='store_true',help='Verify inputs and print the training command without running')
    args=parser.parse_args()
    record=read(HERE/'FINGERPRINTS.json')
    model=args.model.resolve(strict=True);mixture=args.mixture.resolve(strict=True)
    repo=args.repo.resolve(strict=True);out=args.out.resolve()
    if not(repo/'orrery/posttrain_code.py').is_file():
        parser.error('--repo must contain the Orrery training package')
    if out.exists():parser.error('--out must name a fresh directory')
    target=record['mixtures'][args.phase]
    for split in ('train','dev'):
        path=mixture/(split+'.jsonl')
        if sha(path)!=target[split]['sha256']:
            raise ValueError('The supplied '+split+' mixture differs from the historical round-four input')
    if args.phase=='repair' and sha(model/'export_integrity.json')!=record['parent_checkpoint']['export_integrity_sha256']:
        raise ValueError('The warm-up requires the recorded 538M parent export')
    seal=read(model/'export_integrity.json')
    for name,digest in seal['files'].items():
        if Path(name).name!=name or sha(model/name)!=digest:
            raise ValueError('Parent export seal mismatch for '+name)
    first=args.phase=='repair';steps=360 if first else 1100
    seconds=390 if first else 720
    command=[sys.executable,'-u','-m','orrery.posttrain_code','--model',str(model),'--train',str(mixture/'train.jsonl'),
        '--validation',str(mixture/'dev.jsonl'),'--out',str(out),'--device',args.device,'--tool-dialogues','--max-length','2048',
        '--batch-size','2','--grad-accum','3','--compute-microbatch','1','--padding-multiple','32','--causal-right-padding',
        '--steps',str(steps),'--lr',str(0.000045 if first else 0.000065),'--warmup','25' if first else '55','--weight-decay','0.01',
        '--log-every','20','--eval-every','180' if first else '350','--save-every','180' if first else '350',
        '--max-validation-examples','96','--max-train-seconds',str(seconds),'--seed','42011' if first else '42012']
    if args.dry_run:
        print(json.dumps({'verified_historical_inputs':True,'command':command},indent=2));return
    env={**os.environ,'PYTHONPATH':str(repo),'HF_HUB_OFFLINE':'1','HF_HUB_DISABLE_TELEMETRY':'1','PYTHONUTF8':'1',
         'PYTHONDONTWRITEBYTECODE':'1','TOKENIZERS_PARALLELISM':'false','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2'}
    started=time.monotonic();utc=datetime.now(timezone.utc).isoformat()
    out.parent.mkdir(parents=True,exist_ok=True)
    with(out.parent/(out.name+'.log')).open('x',encoding='utf8') as log:
        result=subprocess.run(command,cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=760 if first else 1050)
    receipt={'start_utc':utc,'end_utc':datetime.now(timezone.utc).isoformat(),'seconds':round(time.monotonic()-started,3),
             'command':command,'returncode':result.returncode,'recipe_sha256':sha(Path(__file__))}
    (out.parent/(out.name+'.command.json')).write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
    if result.returncode:raise SystemExit(result.returncode)
    clock=read(out/'clock-result.json');exports=Path(clock['export_root']).resolve()
    if not exports.is_relative_to(out):raise ValueError('Trainer export directory is outside its run')
    best=int(clock.get('best_step') or 0);chosen=exports/('best' if best>0 else 'last')
    final=read(chosen/'export_integrity.json')
    for name,digest in final['files'].items():
        if Path(name).name!=name or sha(chosen/name)!=digest:raise ValueError('Trained export seal mismatch')
    selection={'phase':args.phase,'selected':str(chosen),'selected_step':best or int(clock['step']),
               'best_step':best,'current_step':clock['step'],'stopped_by_clock':clock['stopped_by_clock'],
               'input_hashes':{split:target[split]['sha256'] for split in ('train','dev')},
               'export_integrity_sha256':sha(chosen/'export_integrity.json')}
    (out/'recipe-selection.json').write_text(json.dumps(selection,indent=2)+'\n',encoding='utf8')
    print(json.dumps(selection,indent=2))

if __name__=='__main__':main()
