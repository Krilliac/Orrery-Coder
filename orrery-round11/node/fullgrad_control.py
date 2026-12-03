"""One fixed disposable full-gradient probe, pinned existing Node1 route."""
from pathlib import Path
import hashlib,json,subprocess,time
from control import HERE,REMOTE,AREA,OPTIONS,remote,transfer,sha
def main():
 tic=time.monotonic();tag='fullgrad01'
 files=['fullgrad_probe.py','fullgrad_math.py','fullgrad-input.json','fullgrad-baseline-fingerprints.json']
 for name in files:transfer(HERE/name,name)
 staged={name:sha(HERE/name) for name in files};(HERE/'fullgrad01-staged.json').write_text(json.dumps(staged,indent=2)+'\n',encoding='utf8')
 script="$root='"+REMOTE+"'\n"+r'''
if(Test-Path "$root\fullgrad01.json"){throw 'Duplicate probe refused'}
$cards=@(Get-CimInstance Win32_PnPEntity -Filter "PNPClass='Display'"|Where-Object {$_.Present -and $_.Name -eq 'AMD Radeon RX 9060 XT'})
if($cards.Count -ne 1 -or $cards[0].ConfigManagerErrorCode -ne 0){throw '9060 unavailable'}
if(@(Get-CimInstance Win32_Process -Filter "Name='python.exe'"|Where-Object {$_.CommandLine -match 'orrery-round11-node.*(worker|fullgrad_probe).py|training-round0[789].*(worker|train|score|bench)\.py|generate_node.py'}).Count){throw 'GPU busy'}
$env:HIP_VISIBLE_DEVICES='1'
$argsList=@('-I','-u',"$root\fullgrad_probe.py",'--model','C:\NewBuild\workspaces\orrery-ensemble-r06\model','--manifest','C:\NewBuild\workspaces\orrery-ensemble-r06\model-manifest.json','--adapter',"$root\parent.safetensors",'--out',"$root\fullgrad01.json")
$p=Start-Process 'C:\rocmbench\venv\Scripts\python.exe' -ArgumentList $argsList -WorkingDirectory $root -WindowStyle Hidden -PassThru -RedirectStandardOutput "$root\fullgrad01.stdout" -RedirectStandardError "$root\fullgrad01.stderr"
$null=$p.Handle;$p.WaitForExit();$rc=$p.ExitCode;Get-Content -Tail 1 "$root\fullgrad01.stdout";if($rc -ne 0){Get-Content -Tail 8 "$root\fullgrad01.stderr";throw "Full gradient probe process failed $rc"}
'''
 result=remote(script,timeout=360)
 for name in ['fullgrad01.json','fullgrad01.stdout','fullgrad01.stderr']:
  run=subprocess.run(['scp','-q',*OPTIONS,'node1:'+REMOTE.replace('\\','/')+'/'+name,str(HERE/name)],capture_output=True,text=True,timeout=60)
  if run.returncode:raise RuntimeError(run.stderr[-1200:])
 receipt=json.loads((HERE/'fullgrad01.json').read_text(encoding='utf8'));(HERE/'fullgrad01-controller.json').write_text(json.dumps({'seconds':time.monotonic()-tic,'receipt_sha256':sha(HERE/'fullgrad01.json'),'completed':receipt['completed']},indent=2)+'\n',encoding='utf8')
 print(json.dumps(receipt))
if __name__=='__main__':main()
