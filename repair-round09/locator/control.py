"""Pinned private Node1 ranker jobs in the approved existing Orrery area."""
from pathlib import Path
import argparse,base64,hashlib,json,subprocess,time
HERE=Path(__file__).resolve().parent
REMOTE=r"C:\NewBuild\workspaces\orrery-ensemble-r06\repair-round09-locator"

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def remote(script,timeout=90):
 bootstrap="& ([ScriptBlock]::Create([Console]::In.ReadToEnd()))";encoded=base64.b64encode(bootstrap.encode("utf-16-le")).decode()
 p=subprocess.run(["ssh","-T","-o","BatchMode=yes","-o","IdentitiesOnly=yes","-o","StrictHostKeyChecking=yes","-o","ConnectTimeout=10","-o","ServerAliveInterval=20","node1","powershell -NoProfile -NonInteractive -EncodedCommand "+encoded],input="$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue'\n"+script,text=True,encoding="utf8",capture_output=True,timeout=timeout)
 if p.returncode:raise RuntimeError(p.stderr[-1400:]+p.stdout[-1800:])
 return p.stdout
def copy(local,target):
 p=subprocess.run(["scp","-q","-o","BatchMode=yes","-o","IdentitiesOnly=yes","-o","StrictHostKeyChecking=yes",str(local),"node1:"+REMOTE.replace("\\","/")+"/"+target],capture_output=True,text=True,timeout=60)
 if p.returncode:raise RuntimeError(p.stderr[-800:])
 remote("if((Get-FileHash -LiteralPath '"+REMOTE+"\\"+target.replace("/","\\")+"' -Algorithm SHA256).Hash.ToLower() -ne '"+sha(local)+"'){throw 'Staged file changed'}")
def main():
 p=argparse.ArgumentParser();p.add_argument("mode",choices=["stage","train","status","fetch","stage-score","score","fetch-score"]);p.add_argument("--tag",default="pilot");p.add_argument("--train",type=Path);p.add_argument("--dev",type=Path);p.add_argument("--input",type=Path);p.add_argument("--head-tag",default="main");p.add_argument("--cache-tag");p.add_argument("--epochs",type=int,default=60);a=p.parse_args()
 if not a.tag.replace("-","").isalnum():raise ValueError("Invalid tag")
 root="$root='"+REMOTE+"'\n"
 if a.mode=="stage-score":
  if not a.input or not a.head_tag.replace("-","").isalnum():raise ValueError("Scoring requires input and a safe head tag")
  copy(HERE/"score.py","score.py");copy(a.input,"inputs/"+a.tag+"-score.json")
  object_format=isinstance(json.loads(a.input.read_text(encoding="utf8")),dict)
  if object_format:copy(HERE/"score_wrapper.py","score_wrapper.py")
  result={"input_sha256":sha(a.input),"score_code_sha256":sha(HERE/"score.py"),"head_tag":a.head_tag,"object_format":object_format};(HERE/(a.tag+"-score-staged.json")).write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result))
 elif a.mode=="score":
  if not a.head_tag.replace("-","").isalnum():raise ValueError("Unsafe head tag")
  staged=json.loads((HERE/(a.tag+"-score-staged.json")).read_text());driver="score_wrapper.py" if staged.get("object_format") else "score.py"
  script=root+r'''
if(@(Get-CimInstance Win32_Process -Filter "Name='python.exe'"|Where-Object {$_.CommandLine -match 'repair-round09-locator.*(train.py|score.py)|training-round08-ranker.*(train.py|score.py)|training-round07.*(worker.py|bench.py)'}).Count){throw 'GPU busy'}
$env:HIP_VISIBLE_DEVICES='1'
$a=@('-I','-u',"$root\DRIVER",'--input',"$root\inputs\TAG-score.json",'--out',"$root\TAG-scores.jsonl",'--head',"$root\HEAD",'--model','C:\NewBuild\workspaces\orrery-ensemble-r06\model','--manifest','C:\NewBuild\workspaces\orrery-ensemble-r06\model-manifest.json','--adapter','C:\NewBuild\workspaces\orrery-ensemble-r06\training-round07\adapters\mine01.safetensors','--device','cuda')
$p=Start-Process 'C:\rocmbench\venv\Scripts\python.exe' -ArgumentList $a -WorkingDirectory $root -WindowStyle Hidden -PassThru -RedirectStandardOutput "$root\TAG-score.stdout" -RedirectStandardError "$root\TAG-score.stderr"
$null=$p.Handle;$p.WaitForExit();$rc=$p.ExitCode;Get-Content -Tail 1 "$root\TAG-score.stdout";if($rc -ne 0){Get-Content -Tail 7 "$root\TAG-score.stderr";throw "Scoring failed $rc"}
'''.replace("TAG",a.tag).replace("HEAD",a.head_tag).replace("DRIVER",driver)
  print(remote(script,timeout=900))
 elif a.mode=="fetch-score":
  for suffix in ("-scores.jsonl","-scores.receipt.json"):
   name=a.tag+suffix;p=subprocess.run(["scp","-q","-o","BatchMode=yes","-o","IdentitiesOnly=yes","-o","StrictHostKeyChecking=yes","node1:"+REMOTE.replace("\\","/")+"/"+name,str(HERE/name)],capture_output=True,text=True,timeout=60)
   if p.returncode:raise RuntimeError(p.stderr[-700:])
  receipt=json.loads((HERE/(a.tag+"-scores.receipt.json")).read_text());assert receipt["output_sha256"]==sha(HERE/(a.tag+"-scores.jsonl"));print(json.dumps(receipt))
 elif a.mode=="stage":
  remote(root+'New-Item -ItemType Directory -Path $root,"$root\\inputs" -Force|Out-Null')
  files=[(HERE/"model.py","model.py"),(HERE/"train.py","train.py"),(HERE/"baselines.py","baselines.py"),(a.train or HERE/"pilot-strict/train.jsonl","inputs/"+a.tag+"-train.jsonl"),(a.dev or HERE/"pilot-strict/dev.jsonl","inputs/"+a.tag+"-dev.jsonl")]
  if (HERE/"score.py").exists():files.append((HERE/"score.py","score.py"))
  for src,dest in files:copy(src,dest)
  receipt={dest:sha(src) for src,dest in files};(HERE/(a.tag+"-staged.json")).write_text(json.dumps(receipt,indent=2)+"\n");print(json.dumps(receipt))
 elif a.mode=="train":
  if a.cache_tag and not a.cache_tag.replace("-","").isalnum():raise ValueError("Invalid cache tag")
  script=root+r'''
$cards=@(Get-CimInstance Win32_PnPEntity -Filter "PNPClass='Display'"|Where-Object {$_.Present -and $_.Name -eq 'AMD Radeon RX 9060 XT'})
if($cards.Count -ne 1 -or $cards[0].ConfigManagerErrorCode -ne 0){throw '9060 unavailable'}
if(@(Get-CimInstance Win32_Process -Filter "Name='python.exe'"|Where-Object {$_.CommandLine -match 'repair-round09-locator.*(train.py|score.py)|training-round08-ranker.*(train.py|score.py)|training-round07.*(worker.py|bench.py)|generate_node.py'}).Count){throw 'GPU worker busy'}
if(Test-Path "$root\TAG"){throw 'Duplicate run'}
$env:HIP_VISIBLE_DEVICES='1'
$jobArgs=@('-I','-u',"$root\train.py",'--model','C:\NewBuild\workspaces\orrery-ensemble-r06\model','--manifest','C:\NewBuild\workspaces\orrery-ensemble-r06\model-manifest.json','--adapter','C:\NewBuild\workspaces\orrery-ensemble-r06\training-round07\adapters\mine01.safetensors','--train',"$root\inputs\TAG-train.jsonl",'--dev',"$root\inputs\TAG-dev.jsonl",'--out',"$root\TAG",'--epochs','EPOCHS','--limit-seconds','900')
CACHE_ARGS
$p=Start-Process 'C:\rocmbench\venv\Scripts\python.exe' -ArgumentList $jobArgs -WorkingDirectory $root -WindowStyle Hidden -PassThru -RedirectStandardOutput "$root\TAG.stdout" -RedirectStandardError "$root\TAG.stderr"
$null=$p.Handle;$p.WaitForExit();$rc=$p.ExitCode;Get-Content -Tail 2 "$root\TAG.stdout";if($rc -ne 0){Get-Content -Tail 9 "$root\TAG.stderr";throw "Ranker training failed $rc"}
'''.replace("TAG",a.tag).replace("EPOCHS",str(a.epochs)).replace("CACHE_ARGS",'$jobArgs+=@(\'--cache\',"$root\\'+a.cache_tag+'")' if a.cache_tag else '')
  start=time.monotonic();out=remote(script,timeout=960);(HERE/(a.tag+"-controller.json")).write_text(json.dumps({"seconds":time.monotonic()-start,"stdout_tail":out},indent=2)+"\n");print(out[-5000:])
 elif a.mode=="status":
  print(remote(root+r'''@{gpu=@(Get-CimInstance Win32_PnPEntity -Filter "PNPClass='Display'"|Where-Object {$_.Present}|Select-Object Name,ConfigManagerErrorCode);workers=@(Get-CimInstance Win32_Process -Filter "Name='python.exe'"|Where-Object {$_.CommandLine -match 'repair-round09-locator.*(train.py|score.py)'}|Select-Object ProcessId);tail=@(Get-Content -Tail 2 "$root\TAG.stdout" -ErrorAction SilentlyContinue|ForEach-Object {[string]$_});errors=@(Get-Content -Tail 4 "$root\TAG.stderr" -ErrorAction SilentlyContinue|ForEach-Object {[string]$_});complete=(Test-Path "$root\TAG\training.json")}|ConvertTo-Json -Depth 4 -Compress'''.replace("TAG",a.tag)))
 else:
  folder=HERE/a.tag;folder.mkdir(exist_ok=True)
  for name in ("head.safetensors","config.json","training.json"):
   p=subprocess.run(["scp","-q","-o","BatchMode=yes","-o","IdentitiesOnly=yes","-o","StrictHostKeyChecking=yes","node1:"+REMOTE.replace("\\","/")+"/"+a.tag+"/"+name,str(folder/name)],capture_output=True,text=True,timeout=60)
   if p.returncode:raise RuntimeError(p.stderr[-700:])
  cfg=json.loads((folder/"config.json").read_text());assert sha(folder/"head.safetensors")==cfg["head_sha256"]
  result=json.loads((folder/"training.json").read_text());print(json.dumps({k:v for k,v in result.items() if k!="history"},ensure_ascii=False))
if __name__=="__main__":main()
