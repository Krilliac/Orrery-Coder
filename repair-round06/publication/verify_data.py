"""Replay all benign training labels in the capability-limited WASM judge."""
from pathlib import Path
import argparse
import ast
import json
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"data"))
import build


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True);args=p.parse_args()
    tasks={t["id"]:t for t in [json.loads(line) for line in (ROOT/"data/fixtures.jsonl").read_text(encoding="utf8").splitlines()]}
    judge=build.WasmPythonJudge(build.ROOT/"eval/wasm/runtime",seconds=1.5,fuel=3_000_000_000,memory_mib=192,output_bytes=1800)
    count=0
    try:
        for split in ("train","dev"):
            for line in (ROOT/"data"/(split+".jsonl")).read_text(encoding="utf8").splitlines():
                row=json.loads(line);task=tasks[row["group_id"]]
                chosen=build.apply_action(task["source"],row["chosen"],task["path"])
                rejected=build.apply_action(task["source"],row["rejected"],task["path"])
                ast.parse(chosen);ast.parse(rejected)
                assert chosen==task["reference"]!=task["source"]
                assert (rejected==task["source"])==(row["rejected_kind"]=="no_op")
                assert all(judge.check(chosen,task[key])["passed"] for key in ("tests","private"))
                negative=[judge.check(rejected,task[key]) for key in ("tests","private")]
                assert all(x["status"] in {"passed","failed"} for x in negative)
                assert not all(x["passed"] for x in negative)
                count+=1
    finally:judge.close()
    with args.out.open("x",encoding="utf8") as stream:json.dump({"verified_pairs":count,"resource_limit_labels":0},stream)
    print("VERIFIED_PAIRS",count)


if __name__=="__main__":main()
