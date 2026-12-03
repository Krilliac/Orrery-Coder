"""Select by visible tests, then grade one frozen ranking against private assertions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
def read(path):return json.loads(path.read_text(encoding="utf8"))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--pools",type=Path,required=True);p.add_argument("--scores",type=Path,required=True)
    p.add_argument("--method",choices=["lexical","xt"],required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    args=[sys.executable,"-B",str(HERE/"eval/score.py")]
    env={**os.environ,"PROCESSOR_ARCHITECTURE":"AMD64"}
    with (a.out.parent/(a.out.name+".log")).open("x",encoding="utf8") as f:
        subprocess.run(args+["select","--pool-dir",str(a.pools),"--scores",str(a.scores),"--ranker-label",a.method,
             "--out",str(a.out)],env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=240)
        subprocess.run(args+["grade","--out",str(a.out)],env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=240)
    result=read(a.out/"metrics.json")
    assert result["complete"] and result["ranker_label"]==a.method
    print(a.method, "scored",result["split"],"weights output",sha(a.scores),flush=True)
    for pool,g in result["groups"].items():
        r=g["repair"]; methods={k:v["passes"] for k,v in r["methods"].items() if k.endswith("first") or k.endswith("K4")}
        print(pool,"oracle",r["oracle_passes"],"of",r["tasks"],methods)

if __name__=="__main__":main()
