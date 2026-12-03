"""Generate and grade the four matched native checkpoints, then bind the development selection."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
LABELS=["start","ce-256","weighted-256","ce-1024","weighted-1024"]

def read(path):return json.loads(path.read_text(encoding="utf8"))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument("--python",type=Path,required=True);p.add_argument("--wait",action="store_true")
    args=p.parse_args();rtx=HERE/"rtx";ev=HERE/"eval";finish=rtx/"matched/complete.json"
    end=time.monotonic()+3600
    while args.wait and not finish.exists() and time.monotonic()<end:time.sleep(5)
    assert read(finish)["complete"]
    assert read(ev/"protocol.json")["candidate_model_order"]==LABELS
    env={**os.environ,"PROCESSOR_ARCHITECTURE":"AMD64","PYTHONDONTWRITEBYTECODE":"1","PYTHONUNBUFFERED":"1"}
    def score(label):
        path=rtx/"grades-input"/(label+"-dev")
        out=rtx/("native-"+label)
        with (rtx/(label+"-score.log")).open("x",encoding="utf8") as f:
            subprocess.run([args.python,"-B",ev/"score.py","native","--split","dev","--input",path/"candidates.jsonl",
                "--label",label,"--out",out],stdout=f,stderr=subprocess.STDOUT,env=env,timeout=240,check=True)
        g=read(out/"metrics.json")["groups"]["neural4"]
        print("DEV",label,g["repair"]["methods"]["native_first"]["passes"],g["repair"]["methods"]["native_public_K4"]["passes"],flush=True)
    with ThreadPoolExecutor(max_workers=1) as cpu:
        jobs=[]
        for label in LABELS[1:]:
            subprocess.run([sys.executable,"-B","-u",HERE/"run_native.py","--split","dev","--public",
                ev/"dev/prepared-public.json","--labels",label,"--python",args.python],timeout=660,check=True)
            jobs.append(cpu.submit(score,label))
        for job in jobs:job.result()
    arguments=[args.python,"-B",ev/"score.py","choose"]
    for label in LABELS:
        out=rtx/("native-start-locked" if label=="start" else "native-"+label)
        pool=rtx/"grades-input"/(label+"-dev");g=read(pool/"generation.json")
        assert g["candidates_sha256"]==sha(pool/"candidates.jsonl") and g["public_sha256"]==sha(ev/"dev/prepared-public.json")
        assert read(out/"metrics.json")["protocol_sha256"]==sha(ev/"protocol.json")
        arguments+=["--score",label+"="+str(out)]
    subprocess.run(arguments,env=env,timeout=90,check=True)
    print("SELECTION",read(ev/"model-selection.json")["selected_label"],flush=True)

if __name__=="__main__":main()
