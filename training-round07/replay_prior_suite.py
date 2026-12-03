"""Run the fixed last checkpoint against the previous round's already-public regression suite."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"repair-round06"

def run(argv, log, limit, env):
    with log.open("x",encoding="utf8") as stream:
        subprocess.run([str(a) for a in argv],stdout=stream,stderr=subprocess.STDOUT,env=env,timeout=limit,check=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--python",type=Path,required=True)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--wait",action="store_true")
    args=p.parse_args()
    deadline=json.loads((HERE/"run/clock.json").read_text())["deadline_epoch"]
    complete=HERE/"run/complete.json"
    while args.wait and not complete.exists() and time.time()<deadline+240:
        time.sleep(min(45,max(1,deadline+240-time.time())))
    if not complete.exists():raise RuntimeError("Training has not completed")
    dest=HERE/"prior-suite-diagnostic";dest.mkdir(exist_ok=False)
    env=dict(os.environ,PYTHONUNBUFFERED="1",PYTHONDONTWRITEBYTECODE="1",PROCESSOR_ARCHITECTURE="AMD64")
    py=[args.python,"-B","-u"];last=HERE/"run/checkpoints/last/repair-adapter.safetensors"
    run([*py,OLD/"experiment.py","generate","--source",args.source.resolve(),"--model",OLD/"base-release",
         "--public",OLD/"eval/prepared-public.json","--adapter",last,"--out",dest/"pool"],dest/"generate.log",450,env)
    run([*py,OLD/"eval/score.py","select","--main",dest/"pool/candidates.jsonl",
         "--node",OLD/"node/eval/candidates.jsonl","--parent",OLD/"paired-eval/main/candidates.jsonl",
         "--out",dest/"grade"],dest/"select.log",120,env)
    run([*py,OLD/"eval/score.py","grade","--out",dest/"grade"],dest/"grade.log",180,env)
    metrics=json.loads((dest/"grade/summary.json").read_text())
    result={"complete":True,"scope":"Previously scored round06 regression suite. No role in round07 model selection.",
        "last_adapter_sha256":hashlib.sha256(last.read_bytes()).hexdigest(),"groups":metrics["groups"],
        "deltas":metrics["parent_to_tuned"],"first_is_last_checkpoint":"greedy","starting_baseline":"parent_greedy"}
    (dest/"result.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print("Prior-suite diagnostic complete",flush=True)

if __name__=="__main__":main()
