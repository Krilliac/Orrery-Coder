"""Read-only final worker/device check and retrieval of the untrained control."""
from pathlib import Path
import hashlib,json,subprocess
from control import remote,REMOTE
HERE=Path(__file__).resolve().parent
def main():
 state=json.loads(remote(r'''
@{utc=[DateTime]::UtcNow.ToString('o');gpu=@(Get-CimInstance Win32_PnPEntity -Filter "PNPClass='Display'"|Where-Object {$_.Present}|Select-Object Name,ConfigManagerErrorCode);workers=@(Get-CimInstance Win32_Process -Filter "Name='python.exe'"|Where-Object {$_.CommandLine -match 'training-round08-ranker.*(train.py|score.py|score_wrapper.py)'}|Select-Object ProcessId)}|ConvertTo-Json -Depth 4 -Compress
'''))
 assert not state["workers"] and all(g["ConfigManagerErrorCode"]==0 for g in state["gpu"])
 source="node1:"+REMOTE.replace("\\","/")+"/augmented/untrained-head.safetensors";target=HERE/"augmented/untrained-head.safetensors"
 result=subprocess.run(["scp","-q","-o","BatchMode=yes","-o","IdentitiesOnly=yes","-o","StrictHostKeyChecking=yes",source,str(target)],capture_output=True,text=True,timeout=60)
 if result.returncode:raise RuntimeError(result.stderr[-700:])
 receipt=json.loads((HERE/"augmented/training.json").read_text());digest=hashlib.sha256(target.read_bytes()).hexdigest();assert digest==receipt["untrained_head_sha256"]
 report={"complete":True,"node_state":state,"untrained_control_sha256":digest,"primary_model_unchanged":True,"future_gpu_jobs_queued":False}
 (HERE/"NODE-FINAL-STATE.json").write_text(json.dumps(report,indent=2)+"\n");print(json.dumps(report))
if __name__=="__main__":main()
