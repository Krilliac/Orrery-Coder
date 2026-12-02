from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,os,subprocess,sys,time
D=Path(__file__).resolve().parent; ROOT=D.parents[1];REPO=ROOT/"worktree"
END=datetime(2026,12,2,2,4,25,tzinfo=timezone.utc)
def read(p):return json.loads(Path(p).read_text(encoding="utf8"))
def write(p,x):
    with Path(p).open("x",encoding="utf8") as f:json.dump(x,f,indent=2);f.write("\n")
def sha(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def left():return (END-datetime.now(timezone.utc)).total_seconds()
def stage(tag,argv,receipt,max_seconds=None):
    if receipt.is_file(): print("EXISTING",tag,flush=True);return
    if left()<5:raise TimeoutError("Three-hour training window complete")
    limit=min(max_seconds if max_seconds else left(),left())
    start=time.monotonic();now=datetime.now(timezone.utc).isoformat()
    logfile=D/(tag+"-"+str(time.time_ns())+".log");args=list(map(str,argv))
    print("START",now,tag,flush=True)
    with logfile.open("x",encoding="utf8") as f:
        proc=subprocess.run(args,cwd=REPO,stdout=f,stderr=subprocess.STDOUT,timeout=limit)
    if proc.returncode or not receipt.is_file():
        raise RuntimeError(f"{tag} exit {proc.returncode}; see {logfile}")
    if not (D/(tag+".stage.json")).exists():write(D/(tag+".stage.json"),dict(start_utc=now,seconds=time.monotonic()-start,command=args,log=logfile.name,receipt=str(receipt)))
    print("END",datetime.now(timezone.utc).isoformat(),tag,flush=True)
def cli(mod,*args):return [sys.executable,"-u","-m","orrery."+mod,*args]
def cpt(tag,src,shards,out,preset,token_target,seconds,seed=859):
    m=read(shards/"manifest.json")
    assert m["complete"] and m["token_counts"]["train"]>=65536
    batch,accum=(16,2) if preset=="1b-core" else (4,8)
    every=max(140,min(500,token_target//32768//4))
    stage(tag,cli("train_lm","--device","cuda","--preset",preset,"--resume",src,"--dataset",m["dataset"],"--dataset-config",m["config"],
        "--data-dir",shards,"--tokenizer-dir",r"C:\Users\Nathan\Desktop\astra_wt\data\tok32k_v1","--optimizer","muon",
        "--adam-lr",0.00019 if preset=="1b-core" else 0.00016,"--muon-lr",0.0004,"--fp8","--compile","--attn-backend","cudnn",
        "--seq-len",1024,"--batch-size",batch,"--grad-accum",accum,"--total-tokens",token_target,
        "--max-seconds",seconds,"--warmup",min(80,token_target//32768//8),"--eval-every",every,"--val-tokens",65536,
        "--log-every",50,"--save-state-every",every,"--keep-last",1,"--save-every-minutes",0,"--skip-samples","--seed",seed,
        "--out",out,"--release-name","export"),out/"export/config.json",seconds+350)
if __name__=="__main__":
    dest=ROOT/"data/bridge-03"
    until=time.monotonic()+240
    while not (dest/"source.json").is_file():
        if time.monotonic()>until:raise TimeoutError("Bridge data missing")
        time.sleep(3)
    cpt("bridge-cpt",ROOT/"runs/code-cpt-v2/export",dest,D/"bridge","1b-core",16777216,530,727)
