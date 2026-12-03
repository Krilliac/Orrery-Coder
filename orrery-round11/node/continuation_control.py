"""One full-weight private job and verified all-shard transfer; no optimization retries."""
from pathlib import Path
import argparse,hashlib,json,subprocess,time
from control import HERE,REMOTE,OPTIONS,remote,transfer,sha
ROOT=HERE.parents[1]
def fetch(name,dest,compressed=False,timeout=120):
 command=['scp','-q',*(['-C'] if compressed else []),*OPTIONS,'node1:'+REMOTE.replace('\\','/')+'/full-local/'+name,str(dest)]
 run=subprocess.run(command,capture_output=True,text=True,timeout=timeout)
 if run.returncode:raise RuntimeError(run.stderr[-1500:])
def main():
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['stage','launch','fetch']);a=p.parse_args()
 if a.mode=='stage':
  reference=json.loads((ROOT/'orrery-round11/growth/INITIAL-TENSOR-DIGESTS.json').read_text(encoding='utf8'));actual=json.loads((HERE/'continuation-initial.json').read_text(encoding='utf8'))
  assert sha(ROOT/'orrery-round11/growth/INITIAL-TENSOR-DIGESTS.json')=='e7032958727371b2e7ee535e821b70952c917a17848c38170eae258c318007df'
  # Root's compact map binds exact tensor payloads, independently of serialization.
  if 'tensors' in reference:reference=reference['tensors']
  normalized={name:value if isinstance(value,str) else value['sha256'] for name,value in reference.items()}
  assert normalized=={name:value['sha256'] for name,value in actual['tensors'].items()}
  adapter=ROOT/'orrery-round11/quality/runs-retry1/A/repair-adapter.safetensors';assert sha(adapter)=='e0d2c200f26f4cd7f756d98511d2dcb35c262936bf6a672c2e282b6663189a50'
  files=[(HERE/'full_continuation.py','full_continuation.py'),(HERE/'fullgrad_math.py','fullgrad_math.py'),(HERE/'continuation-data.json','continuation-data.json'),(HERE/'continuation-initial.json','continuation-initial.json'),(adapter,'continuation-quality.safetensors')]
  for source,name in files:transfer(source,name)
  staged={name:sha(source) for source,name in files};(HERE/'continuation-staged.json').write_text(json.dumps(staged,indent=2)+'\n',encoding='utf8');print(json.dumps(staged))
 elif a.mode=='launch':
  script="$root='"+REMOTE+"'\n"+r'''
if(Test-Path "$root\full-local"){throw 'One-shot continuation tag already exists'}
if(@(Get-CimInstance Win32_Process -Filter "Name='python.exe'"|Where-Object {$_.CommandLine -match 'orrery-round11-node.*(worker|fullgrad_probe|full_continuation).py|generate_node.py'}).Count){throw 'GPU busy'}
$card=@(Get-CimInstance Win32_PnPEntity -Filter "PNPClass='Display'"|Where-Object {$_.Present -and $_.Name -eq 'AMD Radeon RX 9060 XT'})
if($card.Count -ne 1 -or $card[0].ConfigManagerErrorCode -ne 0){throw '9060 unavailable'}
$env:HIP_VISIBLE_DEVICES='1'
$a=@('-I','-u',"$root\full_continuation.py",'--model','C:\NewBuild\workspaces\orrery-ensemble-r06\model','--manifest','C:\NewBuild\workspaces\orrery-ensemble-r06\model-manifest.json','--adapter',"$root\continuation-quality.safetensors",'--partial',"$root\physical01\root-update.json",'--out',"$root\full-local")
$p=Start-Process 'C:\rocmbench\venv\Scripts\python.exe' -ArgumentList $a -WorkingDirectory $root -WindowStyle Hidden -PassThru -RedirectStandardOutput "$root\full-local.stdout" -RedirectStandardError "$root\full-local.stderr"
$null=$p.Handle;$p.WaitForExit();$rc=$p.ExitCode;Get-Content -Tail 1 "$root\full-local.stdout";if($rc -ne 0){Get-Content -Tail 8 "$root\full-local.stderr";throw "Continuation process failed $rc"}
'''
  tic=time.monotonic();result=remote(script,timeout=800);(HERE/'continuation-controller.json').write_text(json.dumps({'seconds':time.monotonic()-tic,'stdout':result},indent=2)+'\n',encoding='utf8');print(result[-7000:])
 else:
  folder=HERE/'full-local';folder.mkdir(exist_ok=True);tic=time.monotonic()
  fetch('receipt.json',folder/'receipt.json');receipt=json.loads((folder/'receipt.json').read_text(encoding='utf8'))
  if not receipt['completed']:print(json.dumps(receipt));return
  for name in ['transfer.json','manifest.json','initial-identity.json','throughput-preflight.json','training-receipt.json']:fetch(name,folder/name)
  manifest=json.loads((folder/'transfer.json').read_text(encoding='utf8'));assert sha(folder/'transfer.json')==receipt['transfer_sha256']
  records=[]
  for name,expected in manifest['shards'].items():
   if Path(name).name!=name or not name.endswith('.safetensors'):raise ValueError('Unsafe artifact name')
   if not (folder/name).exists() or sha(folder/name)!=expected:fetch(name,folder/name,compressed=True)
   if sha(folder/name)!=expected:raise RuntimeError('Transferred shard digest differs')
   records.append({'file':name,'bytes':(folder/name).stat().st_size,'sha256':expected});print(json.dumps({'verified_shard':name,'count':len(records)}),flush=True)
  result={'completed':True,'seconds':time.monotonic()-tic,'total_bytes':sum(row['bytes'] for row in records),'shards':records,'transfer_sha256':sha(folder/'transfer.json'),'optimizer_uploaded':False}
  (folder/'TRANSFER-VERIFIED.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8');print(json.dumps({k:v for k,v in result.items() if k!='shards'}))
if __name__=='__main__':main()
