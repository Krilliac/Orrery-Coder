"""One fixed private XT optimizer benchmark, separate from all live checkpoints."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from control import remote
REMOTE=r"C:\NewBuild\workspaces\orrery-ensemble-r06\training-round07\xt-training-bench"


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser();parser.add_argument("mode",choices=["stage","launch","fetch"]);args=parser.parse_args()
    root="$root='"+REMOTE+"'\n"
    if args.mode=="stage":
        remote(root+'New-Item -ItemType Directory -Path $root -Force|Out-Null')
        receipts={}
        for name in ("bench.py","fixed-batch.json"):
            path=HERE/name;target="node1:"+REMOTE.replace("\\","/")+"/"+name
            result=subprocess.run(["scp","-q","-o","BatchMode=yes","-o","IdentitiesOnly=yes","-o","StrictHostKeyChecking=yes",str(path),target],capture_output=True,text=True,timeout=60)
            if result.returncode:raise RuntimeError(result.stderr[-1000:])
            remote(root+"if((Get-FileHash -LiteralPath (Join-Path $root '"+name+"') -Algorithm SHA256).Hash.ToLower() -ne '"+sha(path)+"'){throw 'Stage hash mismatch'}")
            receipts[name]=sha(path)
        (HERE/"stage.json").write_text(json.dumps(receipts,indent=2)+"\n");print(json.dumps(receipts))
    elif args.mode=="launch":
        script=root+r'''
if(Test-Path "$root\result-amd.json"){throw 'Duplicate benchmark'}
$cards=@(Get-CimInstance Win32_PnPEntity -Filter "PNPClass='Display'"|Where-Object {$_.Present -and $_.Name -eq 'AMD Radeon RX 9060 XT'})
if($cards.Count -ne 1 -or $cards[0].ConfigManagerErrorCode -ne 0){throw '9060 unavailable'}
if(@(Get-CimInstance Win32_Process -Filter "Name='python.exe'"|Where-Object {$_.CommandLine -match 'training-round07.*worker.py|generate_node.py|xt-training-bench.*bench.py|rocmbench.*(train|bench|cycle)'}).Count){throw 'GPU worker busy'}
if([DateTime]::UtcNow -gt [DateTime]::Parse('2026-12-02T18:28:15Z').ToUniversalTime()){throw 'Not enough room before evaluation guard'}
$env:HIP_VISIBLE_DEVICES='1'
$arguments=@('-I','-u',"$root\bench.py",'--model','C:\NewBuild\workspaces\orrery-ensemble-r06\model','--manifest','C:\NewBuild\workspaces\orrery-ensemble-r06\model-manifest.json','--adapter','C:\NewBuild\workspaces\orrery-ensemble-r06\training-round07\adapters\mine01.safetensors','--batch',"$root\fixed-batch.json",'--out',"$root\result-amd.json",'--limit-seconds','170','--warmup','3','--steps','12','--seed','712943')
$p=Start-Process 'C:\rocmbench\venv\Scripts\python.exe' -ArgumentList $arguments -WorkingDirectory $root -WindowStyle Hidden -PassThru -RedirectStandardOutput "$root\stdout.log" -RedirectStandardError "$root\stderr.log"
$null=$p.Handle
if(-not $p.WaitForExit(175000)){
 foreach($child in @(Get-CimInstance Win32_Process|Where-Object {$_.ParentProcessId -eq $p.Id -and $_.CommandLine -match 'xt-training-bench.*bench.py'})){Stop-Process -Id $child.ProcessId -Force -ErrorAction SilentlyContinue}
 Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
 throw 'Benchmark175s hard deadline'
}
$rc=$p.ExitCode;Get-Content -Tail 4 "$root\stdout.log"
if($rc -ne 0){Get-Content -Tail 10 "$root\stderr.log";throw "Benchmark failed $rc"}
'''
        started=time.monotonic();begin=datetime.now(timezone.utc).isoformat();output=remote(script,timeout=185)
        result={"complete":True,"controller_start_utc":begin,"controller_seconds":time.monotonic()-started,"stdout_tail":output}
        (HERE/"controller.json").write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result))
    else:
        hashes={}
        for name in ("result-amd.json","result-amd-first-grad.safetensors","stdout.log","stderr.log"):
            source="node1:"+REMOTE.replace("\\","/")+"/"+name
            result=subprocess.run(["scp","-q","-o","BatchMode=yes","-o","IdentitiesOnly=yes","-o","StrictHostKeyChecking=yes",source,str(HERE/name)],capture_output=True,text=True,timeout=60)
            if result.returncode:raise RuntimeError(result.stderr[-1000:])
            hashes[name]=sha(HERE/name)
        result=json.loads((HERE/"result-amd.json").read_text());assert result["first_grad_sha256"]==hashes["result-amd-first-grad.safetensors"]
        assert result["script_sha256"]==sha(HERE/"bench.py") and result["batch_sha256"]==sha(HERE/"fixed-batch.json")
        (HERE/"fetch.json").write_text(json.dumps(hashes,indent=2)+"\n");print(json.dumps(result))


if __name__=="__main__":main()
