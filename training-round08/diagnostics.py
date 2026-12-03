"""After selection, compare the fixed edit-weighted checkpoint on two named diagnostic suites."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"repair-round06"

def main():
    p=argparse.ArgumentParser();p.add_argument("--python",required=True,type=Path);a=p.parse_args()
    ev=HERE/"eval";selection=json.loads((ev/"model-selection.json").read_text())["selected_label"]
    ceiling=time.monotonic()+900
    # The primary final should have released the RTX before starting either diagnostic.
    ready=HERE/"confirmation"/selection/"metrics.json"
    while not ready.exists() and time.monotonic()<ceiling:time.sleep(5)
    if not ready.exists():raise RuntimeError("Primary final pending")
    env={**os.environ,"PROCESSOR_ARCHITECTURE":"AMD64","PYTHONUNBUFFERED":"1"}
    out=HERE/"diagnostics";out.mkdir(exist_ok=False)
    def gen(name,public,labels):
        subprocess.run([sys.executable,"-B","-u",HERE/"run_native.py","--split",name,"--public",public,
            "--labels",*labels,"--python",a.python],env=env,timeout=1250,check=True)
    def job(name,args):
        with (out/(name+".log")).open("x",encoding="utf8") as f:
            subprocess.run([a.python,"-B","-u",*args],env=env,stdout=f,stderr=subprocess.STDOUT,timeout=480,check=True)
    base=HERE/"rtx/grades-input"
    gen("indomain",HERE/"data/indomain-native-public.json",["start","weighted-1024"])
    job("indomain",[HERE/"data/grade_indomain.py","native","--start",base/"start-indomain/candidates.jsonl",
        "--weighted",base/"weighted-1024-indomain/candidates.jsonl","--out",out/"indomain-native.json"])
    if selection=="start":
        gen("regression",OLD/"eval/prepared-public.json",["weighted-1024"])
        job("regression-select",[OLD/"eval/score.py","select","--main",base/"weighted-1024-regression/candidates.jsonl",
                "--node",OLD/"node/eval/candidates.jsonl","--parent",OLD/"paired-eval/main/candidates.jsonl","--out",out/"prior"])
        job("regression-grade",[OLD/"eval/score.py","grade","--out",out/"prior"])
    print("Diagnostics complete",flush=True)

if __name__=="__main__":main()
