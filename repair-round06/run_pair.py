"""Launch the two private workers together and time them with a single controller clock."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--tag", choices=["eval","latency"], required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--python", type=Path, required=True)
    p.add_argument("--node-launch", type=Path, required=True)
    p.add_argument("--adapter", type=Path, required=True)
    args=p.parse_args()
    output=HERE/("paired-"+args.tag)
    output.mkdir(exist_ok=False)
    main_args=[args.python,"-B","-u",HERE/"experiment.py","generate","--source",args.source.resolve(),
        "--model",args.model.resolve(),"--public",HERE/"eval"/"prepared-public.json","--adapter",args.adapter.resolve(),
        "--out",output/"main"]
    if args.tag=="latency":main_args+=["--limit","6","--samples","1"]
    node_args=[sys.executable,"-B","-u",args.node_launch.resolve(),"--tag",args.tag]
    tic=time.monotonic()
    def run(name,argv):
        start=time.monotonic()-tic
        utc=datetime.now(timezone.utc).isoformat()
        with (output/(name+".log")).open("x",encoding="utf8") as log:
            result=subprocess.run([str(a) for a in argv],stdout=log,stderr=subprocess.STDOUT,timeout=900)
        return {"start_offset":start,"end_offset":time.monotonic()-tic,"start_utc":utc,"returncode":result.returncode}
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs={name:pool.submit(run,name,argv) for name,argv in (("main",main_args),("node",node_args))}
        times={name:job.result() for name,job in jobs.items()}
    receipt={"elapsed_seconds":time.monotonic()-tic,"workers":times,"tag":args.tag}
    receipt["controller_overlap_seconds"]=max(0,min(x["end_offset"] for x in times.values())-max(x["start_offset"] for x in times.values()))
    with (output/"controller.json").open("x",encoding="utf8") as f:
        json.dump(receipt,f,indent=2);f.write("\n")
    print(json.dumps(receipt),flush=True)
    if any(x["returncode"] for x in times.values()):raise RuntimeError("A worker failed; examine the two worker logs.")


if __name__=="__main__":
    main()
