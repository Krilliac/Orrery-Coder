"""Bounded fixed private Node1 jobs through the existing pinned SSH identity."""
from pathlib import Path
import argparse,base64,hashlib,json,subprocess,time
HERE=Path(__file__).resolve().parent
REMOTE=r'C:\NewBuild\workspaces\orrery-ensemble-r06\orrery-round11-node'
AREA=r'C:\NewBuild\workspaces\orrery-ensemble-r06'
OPTIONS=['-o','BatchMode=yes','-o','IdentitiesOnly=yes','-o','StrictHostKeyChecking=yes']
def sha(path):
 with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def remote(script,timeout=120):
 bootstrap='& ([ScriptBlock]::Create([Console]::In.ReadToEnd()))';encoded=base64.b64encode(bootstrap.encode('utf-16-le')).decode()
 run=subprocess.run(['ssh','-T',*OPTIONS,'-o','ConnectTimeout=10','-o','ServerAliveInterval=20','node1','powershell -NoProfile -NonInteractive -EncodedCommand '+encoded],input="$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue'\n"+script,text=True,encoding='utf8',capture_output=True,timeout=timeout)
 if run.returncode:raise RuntimeError((run.stderr+run.stdout)[-2500:])
 return run.stdout
def transfer(local,name):
 run=subprocess.run(['scp','-q',*OPTIONS,str(local),'node1:'+REMOTE.replace('\\','/')+'/'+name],capture_output=True,text=True,timeout=90)
 if run.returncode:raise RuntimeError(run.stderr[-1200:])
 remote("if((Get-FileHash -LiteralPath '"+REMOTE+'\\'+name+"' -Algorithm SHA256).Hash.ToLower() -ne '"+sha(local)+"'){throw 'Transfer SHA mismatch'}")
def main():
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['status','stage','launch','fetch']);p.add_argument('--tag',default='pilot01');p.add_argument('--steps',type=int,default=128);p.add_argument('--resume',type=Path);p.add_argument('--physical',action='store_true');a=p.parse_args()
 driver='physical_worker.py' if a.physical else 'worker.py'
 if not a.tag.replace('-','').isalnum():raise ValueError('Safe fixed tag required')
 root="$root='"+REMOTE+"'\n"
 if a.mode=='status':
  script=root+r'''
@{gpu=@(Get-CimInstance Win32_PnPEntity -Filter "PNPClass='Display'"|Where-Object {$_.Present}|Select-Object Name,ConfigManagerErrorCode);workers=@(Get-CimInstance Win32_Process -Filter "Name='python.exe'"|Where-Object {$_.CommandLine -match 'orrery-round11-node.*worker.py|training-round0[789].*(worker|train|score|bench)\.py|repair-round09-locator.*(train|score)\.py'}|Select-Object ProcessId);stdout=@(Get-Content -Tail 3 "$root\TAG.stdout" -ErrorAction SilentlyContinue|ForEach-Object {[string]$_});stderr=@(Get-Content -Tail 4 "$root\TAG.stderr" -ErrorAction SilentlyContinue|ForEach-Object {[string]$_});complete=(Test-Path "$root\TAG\receipt.json")}|ConvertTo-Json -Depth 4 -Compress
'''.replace('TAG',a.tag)
  print(remote(script))
 elif a.mode=='stage':
  remote(root+'New-Item -ItemType Directory -Path $root -Force|Out-Null')
  files=[(HERE/driver,driver),(HERE/(a.tag+'-data.json'),a.tag+'-data.json'),(HERE/'probe.py','probe.py'),(HERE.parents[1]/'training-round08/rtx/anchor-pair/line/trained/ordinary-512/repair-adapter.safetensors','parent.safetensors')]
  # HERE.parents[1] is the workspace root; only compact research inputs are copied.
  if a.resume:files.append((a.resume,a.tag+'-resume.safetensors'))
  for local,name in files:transfer(local,name)
  staged={name:sha(local) for local,name in files};(HERE/(a.tag+'-staged.json')).write_text(json.dumps(staged,indent=2)+'\n',encoding='utf8');print(json.dumps(staged))
 elif a.mode=='launch':
  if not 1<=a.steps<=512:raise ValueError('Bounded steps required')
  script=root+r'''
$cards=@(Get-CimInstance Win32_PnPEntity -Filter "PNPClass='Display'"|Where-Object {$_.Present -and $_.Name -eq 'AMD Radeon RX 9060 XT'})
if($cards.Count -ne 1 -or $cards[0].ConfigManagerErrorCode -ne 0){throw '9060 unavailable'}
if(@(Get-CimInstance Win32_Process -Filter "Name='python.exe'"|Where-Object {$_.CommandLine -match 'orrery-round11-node.*worker.py|training-round0[789].*(worker|train|score|bench)\.py|repair-round09-locator.*(train|score)\.py|generate_node.py'}).Count){throw 'GPU workload busy'}
if(Test-Path "$root\TAG"){throw 'Duplicate tag refused'}
$env:HIP_VISIBLE_DEVICES='1'
$argsList=@('-I','-u',"$root\DRIVER",'--data',"$root\TAG-data.json",'--out',"$root\TAG",'--model','C:\NewBuild\workspaces\orrery-ensemble-r06\model','--manifest','C:\NewBuild\workspaces\orrery-ensemble-r06\model-manifest.json','--parent',"$root\parent.safetensors",'--steps','STEPS','--limit-seconds','LIMITTIME')
if(Test-Path "$root\TAG-resume.safetensors"){$argsList+=@('--resume',"$root\TAG-resume.safetensors")}
$p=Start-Process 'C:\rocmbench\venv\Scripts\python.exe' -ArgumentList $argsList -WorkingDirectory $root -WindowStyle Hidden -PassThru -RedirectStandardOutput "$root\TAG.stdout" -RedirectStandardError "$root\TAG.stderr"
$null=$p.Handle;$p.WaitForExit();$rc=$p.ExitCode;Get-Content -Tail 2 "$root\TAG.stdout";if($rc -ne 0){Get-Content -Tail 10 "$root\TAG.stderr";throw "Worker failed $rc"}
'''.replace('TAG',a.tag).replace('STEPS',str(a.steps)).replace('DRIVER',driver).replace('LIMITTIME','600' if a.physical else '900')
  tic=time.monotonic();result=remote(script,timeout=960);(HERE/(a.tag+'-controller.json')).write_text(json.dumps({'seconds':time.monotonic()-tic,'stdout':result},indent=2)+'\n',encoding='utf8');print(result[-5000:])
 else:
  dest=HERE/a.tag;dest.mkdir(exist_ok=True)
  for name in ['receipt.json','delta.safetensors','manifest.json','physical-block.json']+(['root-update.json','guard-actions.json'] if a.physical else []):
   run=subprocess.run(['scp','-q',*OPTIONS,'node1:'+REMOTE.replace('\\','/')+'/'+a.tag+'/'+name,str(dest/name)],capture_output=True,text=True,timeout=90)
   if run.returncode:raise RuntimeError(run.stderr[-1200:])
  receipt=json.loads((dest/'receipt.json').read_text(encoding='utf8'));assert sha(dest/'delta.safetensors')==receipt['delta_sha256'];print(json.dumps({key:value for key,value in receipt.items() if key not in ['train_records','history']}))
if __name__=='__main__':main()
