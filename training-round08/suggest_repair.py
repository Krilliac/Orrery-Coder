"""Suggest a bounded single-file Python edit using the trained CPU prior and visible tests."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import sys

import numpy as np

from edit_prior import DIM, features
from proposals import propose

HERE=Path(__file__).resolve().parent
WEIGHT_SHA="0677fb8b46724997444be91c0639b9e375ce4a72289ca095f1d8ebd0eb48315b"
GENERATOR_SHA="db98102fa7aa5d4b6703373f936fb186cb92ef947812225221121e9da02ccfa7"


def suggest(case,weights,judge,budget=4):
    path=case["path"]
    if not isinstance(path,str) or "\\" in path or ":" in path or PurePosixPath(path).is_absolute() or any(
            part in ("",".","..") for part in path.split("/")):
        raise ValueError("Expected a workspace-relative file path")
    source=case["source"]; tests=case["tests"]
    if not isinstance(source,str) or not isinstance(tests,list) or not tests or not all(isinstance(t,str) for t in tests):
        raise ValueError("A source string and nonempty list of public assertions are required")
    initial=judge.check(source,tests)
    result={"id":case.get("id"),"source_sha256":hashlib.sha256(source.encode()).hexdigest(),
            "initial_public_status":initial["status"],"candidate_tests_run":0,"action":None}
    if initial["passed"]:
        return {**result,"status":"already_passes"}
    if initial["status"]!="failed":
        return {**result,"status":"original_check_inconclusive"}
    candidates=propose(source,12)
    scored=sorted(enumerate(candidates),key=lambda pair:(-float(features(case,pair[1])@weights),pair[0]))
    for i,c in scored[:budget]:
        result["candidate_tests_run"]+=1
        trial=judge.check(c["source"],tests)
        if trial["passed"] and c["source"]!=source:
            assert source.find(c["old"])==source.rfind(c["old"]) and source.replace(c["old"],c["new"],1)==c["source"]
            return {**result,"status":"proposal_passes_public_tests","candidate_index":i,
                    "action":{"tool":"edit","args":{"path":path,"old":c["old"],"new":c["new"]}}}
    return {**result,"status":"no_public_passing_proposal"}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases",type=Path,required=True,help="A JSON object or array with id, request, path, source and tests")
    p.add_argument("--source-root",type=Path,required=True);p.add_argument("--wasm-runtime",type=Path,required=True)
    p.add_argument("--wasm-site",type=Path);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--budget",type=int,choices=range(1,13),default=4)
    args=p.parse_args()
    if args.out.exists():raise FileExistsError(args.out)
    sys.path.insert(0,str(args.source_root.resolve()))
    if args.wasm_site:sys.path.append(str(args.wasm_site.resolve()))
    if os.name=="nt" and not os.environ.get("PROCESSOR_ARCHITECTURE"):
        import sysconfig
        if sysconfig.get_platform()=="win-amd64":os.environ["PROCESSOR_ARCHITECTURE"]="AMD64"
    from orrery.wasm_python_eval import WasmPythonJudge
    weight_path=HERE/"lexical/combined/weights.npy"
    assert hashlib.sha256(weight_path.read_bytes()).hexdigest()==WEIGHT_SHA
    assert hashlib.sha256((HERE/"proposals.py").read_bytes()).hexdigest()==GENERATOR_SHA
    weights=np.load(weight_path,allow_pickle=False);assert weights.shape==(DIM,)
    incoming=json.loads(args.cases.read_text(encoding="utf-8-sig"))
    cases=incoming if isinstance(incoming,list) else [incoming]
    judge=WasmPythonJudge(args.wasm_runtime,seconds=1.5,fuel=3_000_000_000,memory_mib=192,output_bytes=1800)
    try:results=[suggest(c,weights,judge,args.budget) for c in cases]
    finally:judge.close()
    with args.out.open("x",encoding="utf8") as stream:
        json.dump({"results":results,"weights_sha256":WEIGHT_SHA,"budget":args.budget},stream,indent=2);stream.write("\n")


if __name__=="__main__":main()
