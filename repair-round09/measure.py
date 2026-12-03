"""Generate matched repair pools, freeze public choices and grade independent assertions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

HERE=Path(__file__).resolve().parent
THREAD=HERE.parent
def read(path):return json.loads(path.read_text(encoding="utf8"))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument("--phase",choices=["dev","final","source"],required=True)
    p.add_argument("--python",type=Path,required=True);p.add_argument("--locator",type=Path,required=True)
    p.add_argument("--public",type=Path);p.add_argument("--private",type=Path);p.add_argument("--private-sha")
    p.add_argument("--wait",action="store_true")
    args=p.parse_args();ev=HERE/"eval";rtx=HERE/"rtx"
    env={**os.environ,"PROCESSOR_ARCHITECTURE":"AMD64","PYTHONUNBUFFERED":"1","PYTHONDONTWRITEBYTECODE":"1"}
    src=THREAD/"compute-publication05/checkout";base=THREAD/"repair-round06/base-release"
    reference=THREAD/"training-round08/rtx/anchor-pair/line/trained/ordinary-512/repair-adapter.safetensors"
    public=(args.public or ev/args.phase/"prepared-public.json").resolve()
    private=(args.private or ev/args.phase/"private.json").resolve()
    expected_private=args.private_sha or read(ev/args.phase/"seal.json")["private_sha256"]
    def job(cmd,log,timeout):
        log.parent.mkdir(parents=True,exist_ok=True)
        with log.open("x",encoding="utf8") as f:
            cp=subprocess.run([str(v) for v in cmd],env=env,stdout=f,stderr=subprocess.STDOUT,timeout=timeout)
        if cp.returncode:raise RuntimeError(str(log)+" failed")
    logs=HERE/"logs";logs.mkdir(exist_ok=True)
    py=[args.python,"-B","-u"]
    def pool(tag):return rtx/(tag+"-"+args.phase)/"candidates.jsonl"
    def folder(tag):return ev/"scores"/(args.phase+"-"+tag)
    def score(tag,mode):
        cmd=[*py,ev/"score.py",mode,"--out",folder(tag)]
        if mode=="select":cmd+=["--input",pool(tag),"--label",tag,"--public",public,"--private-sha256",expected_private]
        else:cmd+=["--private",private]
        job(cmd,logs/(args.phase+"-"+tag+"-"+mode+".log"),300)
    def select_grade(tag):
        score(tag,"select");score(tag,"grade")
        group=read(folder(tag)/"metrics.json")["groups"]["repair"]
        print("GRADED",args.phase,tag,group["methods"]["native_greedy"]["passes"],
              group["methods"]["public_selected_K4"]["passes"],"of",group["tasks"],flush=True)
    if args.phase=="dev":
        tags=["joint384","joint1152","static1152","xt384","xt1152"]
    elif args.phase=="source":
        tags=list(dict.fromkeys(["ref08","joint1152","static1152","xt1152",read(ev/"model-selection.json")["selected_label"]]))
    else:
        assert sha(public)==sha(ev/"final-export.json")
        tags=["ref08","xt1152","static1152"]
    static=ev/(args.phase+"-static-locations.jsonl")
    if not static.exists():job([*py,ev/"static_locator.py","--input",public,"--out",static],logs/(args.phase+"-static.log"),90)
    with ThreadPoolExecutor(max_workers=1) as cpu:
        cpu_jobs=[]
        for tag in tags:
            if tag=="ref08":
                cmd=[*py,THREAD/"repair-round06/experiment.py","generate","--source",src,"--model",base,
                     "--adapter",reference,"--public",public,"--out",pool(tag).parent,"--seed","90291","--samples","3"]
            else:
                step=384 if tag.endswith("384") else 1152
                stage="stage-A" if step==384 else "stage-B"
                checkpoint=rtx/stage/f"step-{step}"
                route="learned" if tag.startswith("xt") else "static" if tag.startswith("static") else "joint"
                wait=time.monotonic()+1500
                while args.wait and (not (checkpoint/"training.json").is_file() or
                        (route=="learned" and not args.locator.is_file())) and time.monotonic()<wait:time.sleep(5)
                assert sha(checkpoint/"repair-adapter.safetensors")==read(checkpoint/"training.json")["adapter_sha256"]
                cmd=[*py,HERE/"policy.py","generate","--source",src,"--model",base,"--initial",checkpoint/"repair-adapter.safetensors",
                     "--out",pool(tag).parent,"--public",public,"--route",route]
                if route!="joint":cmd+=["--locations",args.locator if route=="learned" else static]
            job(cmd,logs/(args.phase+"-"+tag+"-generation.log"),650)
            gen=read(pool(tag).parent/"generation.json")
            assert gen["public_sha256"]==sha(public) and gen["candidates_sha256"]==sha(pool(tag))
            print("GENERATED",args.phase,tag,gen["tasks"],round(gen["seconds"],1),flush=True)
            if args.phase=="final":score(tag,"select")
            else:cpu_jobs.append(cpu.submit(select_grade,tag))
        for future in cpu_jobs:future.result()
    if args.phase=="final":
        for tag in tags:score(tag,"grade")
    if args.phase=="dev":
        cmd=[*py,ev/"score.py","choose"]
        for tag in ("ref08","joint384","xt384","joint1152","xt1152"):cmd+=["--score",tag+"="+str(folder(tag))]
        job(cmd,logs/"choose.log",120)
        job([*py,ev/"score.py","export-final","--out",ev/"final-export.json"],logs/"export.log",120)
        print("SELECTED",read(ev/"model-selection.json")["selected_label"],"final SHA",sha(ev/"final-export.json"),flush=True)

if __name__=="__main__":main()
