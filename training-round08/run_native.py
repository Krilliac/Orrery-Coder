"""Generate the frozen repair proposal pools using the original Orrery generation entry point."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

HERE=Path(__file__).resolve().parent
THREAD=HERE.parent

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--public",type=Path,required=True)
    p.add_argument("--split",choices=["dev","final","indomain","regression"],required=True)
    p.add_argument("--labels",nargs="+",required=True)
    p.add_argument("--python",type=Path,required=True)
    args=p.parse_args()
    root=HERE/"rtx"/"grades-input";root.mkdir(parents=True,exist_ok=True)
    old=THREAD/"repair-round06";source=THREAD/"compute-publication05/checkout"
    allowed={"start","weighted-256","weighted-1024","ce-256","ce-1024"}
    if set(args.labels)-allowed or len(set(args.labels))!=len(args.labels):raise ValueError("Unexpected labels")
    for label in args.labels:
        output=root/(label+"-"+args.split)
        folder=label.replace("ce-","ordinary-",1) if label.startswith("ce-") else label
        initial=old/"trained" if label=="start" else HERE/"rtx"/"matched"/folder
        start=time.monotonic()
        with (root/(output.name+".log")).open("x",encoding="utf8") as log:
            subprocess.run([str(args.python),"-B","-u",str(old/"experiment.py"),"generate","--source",str(source),
                "--model",str(old/"base-release"),"--adapter",str(initial/"repair-adapter.safetensors"),
                "--public",str(args.public.resolve()),"--out",str(output),"--seed","90291","--samples","3"],
                stdout=log,stderr=subprocess.STDOUT,env={**os.environ,"PYTHONUNBUFFERED":"1"},timeout=600,check=True)
        proof=json.loads((output/"generation.json").read_text())
        assert proof["complete"] and proof["samples"]==3 and proof["sampling_seed"]==90291
        assert proof["adapter_sha256"]==json.loads((initial/"training.json").read_text())["adapter_sha256"]
        print("GENERATED",output.name,proof["tasks"],round(time.monotonic()-start,1),flush=True)

if __name__=="__main__":main()
