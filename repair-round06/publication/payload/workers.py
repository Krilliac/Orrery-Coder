"""Launch two explicitly trusted independent inference commands without shell interpolation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import time


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,required=True,help="Trusted local JSON with main/second objects: argv string list, optional cwd")
    p.add_argument("--out",type=Path,required=True);p.add_argument("--timeout",type=int,default=900)
    args=p.parse_args();config=json.loads(args.config.read_text(encoding="utf8"))
    if set(config)!={"main","second"}:raise ValueError("Exactly two workers required")
    for value in config.values():
        if not isinstance(value.get("argv"),list) or not value["argv"] or not all(isinstance(a,str) and a for a in value["argv"]):raise ValueError("Expected trusted argv list")
    args.out.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    def run(name):
        began=time.monotonic()-start
        with (args.out/(name+".log")).open("x",encoding="utf8") as stream:
            result=subprocess.run(config[name]["argv"],cwd=config[name].get("cwd"),stdout=stream,stderr=subprocess.STDOUT,timeout=args.timeout,shell=False)
        return {"start_offset":began,"end_offset":time.monotonic()-start,"returncode":result.returncode}
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs={name:pool.submit(run,name) for name in config}
        receipts={name:future.result() for name,future in jobs.items()}
    report={"workers":receipts,"elapsed_seconds":time.monotonic()-start,"config_sha256":hashlib.sha256(args.config.read_bytes()).hexdigest(),"controller_overlap_seconds":max(0,min(r["end_offset"] for r in receipts.values())-max(r["start_offset"] for r in receipts.values())),"scope":"Controller process overlap; remote GPU overlap requires worker generation receipts"}
    (args.out/"controller.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print(json.dumps(report))
    if any(r["returncode"] for r in receipts.values()):raise SystemExit(1)


if __name__=="__main__":main()
