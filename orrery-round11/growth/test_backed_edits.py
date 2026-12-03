"""Try the native edit, then bounded proposals ranked by the prior, using only public tests for selection."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
WORK=HERE.parents[1]
REPO=Path("D:/CodexScratch/orrery-coder-20261201/worktree")
sys.path.insert(0,str(WORK/"training-round08"))
sys.path.insert(0,str(REPO))
sys.path.append(str(REPO.parent/"eval/wasm/runtime-env/Lib/site-packages"))
os.environ.setdefault("PROCESSOR_ARCHITECTURE","AMD64")
os.environ.setdefault("RAYON_NUM_THREADS","2")
from proposals import propose
from edit_prior import features
from orrery.wasm_python_eval import WasmPythonJudge


def select(cases, model_edits, judge, weights):
    records=[]
    for case in cases:
        source=case["source"];visible=case["tests"]
        if judge.check(source,visible)["passed"]:
            records.append({"id":case["id"],"selected":source,"from":"already_passing","checks":0});continue
        native=model_edits[case["id"]]
        ranked=sorted(enumerate(propose(source,64)),key=lambda pair:(-float(features(case,pair[1])@weights),pair[0]))
        options=[("model",native)]+[("lexical_proposal",item["source"]) for _,item in ranked]
        checked=0;used={source};chosen=source;origin="no_public_pass"
        for label,candidate in options:
            if candidate in used:continue
            used.add(candidate);checked+=1
            if judge.check(candidate,visible)["passed"]:
                origin=label;chosen=candidate;break
            if checked>=16:break
        records.append({"id":case["id"],"selected":chosen,"from":origin,"checks":checked})
    return records


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evaluation",type=Path,required=True);p.add_argument("--native-results",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    rows=[json.loads(x) for x in (args.evaluation/"final/coding.jsonl").read_text(encoding="utf8").splitlines()]
    native=json.loads(args.native_results.read_text(encoding="utf8"))
    model_edits={r["id"]: r["final_source"] for r in native["results"]}
    # No reference source or hidden test enters ranking or the selection function.
    public=[{k:r[k] for k in ("id","source","tests","request","path")} for r in rows]
    wpath=WORK/"training-round08/lexical/combined/weights.npy"
    if hashlib.sha256(wpath.read_bytes()).hexdigest()!="0677fb8b46724997444be91c0639b9e375ce4a72289ca095f1d8ebd0eb48315b":
        raise ValueError("Lexical prior changed")
    judge=WasmPythonJudge(REPO.parent/"eval/wasm/runtime",seconds=1,fuel=3_000_000_000,memory_mib=192,output_bytes=1400)
    try:
        selected=select(public,model_edits,judge,np.load(wpath,allow_pickle=False))
        receipt=args.out/"public-selections.json"
        receipt.write_text(json.dumps(selected,indent=2),encoding="utf8")
        audited=[]
        for original,choice in zip(rows,selected,strict=True):
            assert original["id"]==choice["id"]
            passed=judge.check(choice["selected"],original["tests"]+original["extra_tests"])["passed"]
            correct=passed and ((choice["selected"]!=original["source"])==(original["kind"]=="repair"))
            audited.append({"id":choice["id"],"kind":original["kind"],"origin":choice["from"],
                            "heldback_correct":correct,"candidate_checks":choice["checks"]})
        result={"native_model_only":False,"budget_per_task":16,"selection_sha256":hashlib.sha256(receipt.read_bytes()).hexdigest(),
                "assisted_repairs":sum(r["heldback_correct"] for r in audited if r["kind"]=="repair"),
                "repair_tasks":sum(r["kind"]=="repair" for r in audited),"working_preserved":sum(r["heldback_correct"] for r in audited if r["kind"]=="working"),
                "working_tasks":sum(r["kind"]=="working" for r in audited),"rows":audited}
        (args.out/"RESULT.json").write_text(json.dumps(result,indent=2),encoding="utf8")
        print(json.dumps({k:v for k,v in result.items() if k!="rows"}))
    finally:
        judge.close()

if __name__=="__main__":main()
