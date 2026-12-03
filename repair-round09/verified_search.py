"""Suggest a bounded Python edit, expanding affordable public checks only when earlier proposals fail."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
HERE=Path(__file__).resolve().parent
R8=HERE.parent/"training-round08"
sys.path.insert(0,str(R8))
from edit_prior import features
from proposals import propose
from pointer import native,splice

BUDGETS=(4,8,16,32)
def read(p):return json.loads(p.read_text(encoding="utf8"))
def load_rows(p):
    text=p.read_text(encoding="utf8")
    try:data=json.loads(text)
    except json.JSONDecodeError:return [json.loads(l) for l in text.splitlines() if l.strip()]
    return data if isinstance(data,list) else data.get("groups",[data])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,value):
    with p.open("x",encoding="utf8") as f:json.dump(value,f,indent=2);f.write("\n")

def main():
    ap=argparse.ArgumentParser();ap.add_argument("mode",choices=["suggest","audit"])
    ap.add_argument("--cases",type=Path,required=True);ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--private",type=Path);ap.add_argument("--budget",type=int,choices=BUDGETS,default=4)
    args=ap.parse_args()
    import sysconfig
    if not os.environ.get("PROCESSOR_ARCHITECTURE") and sysconfig.get_platform()=="win-amd64":os.environ["PROCESSOR_ARCHITECTURE"]="AMD64"
    sys.path.insert(0,str(HERE/"eval"));from common import judge_open,wire
    cases=load_rows(args.cases);ids=[r["id"] for r in cases];assert len(set(ids))==len(ids)
    weight_file=R8/"lexical/combined/weights.npy"
    assert sha(weight_file)=="0677fb8b46724997444be91c0639b9e375ce4a72289ca095f1d8ebd0eb48315b"
    weights=np.load(weight_file,allow_pickle=False)
    judge=judge_open();tic=time.perf_counter()
    try:
        if args.mode=="suggest":
            args.out.mkdir(parents=True,exist_ok=False);records=[]
            for r in cases:
                source=r["source"];tests=r.get("tests",r.get("public_tests"))
                initial=judge.check(source,tests)
                options=propose(source,64)
                ranked=sorted(enumerate(options),key=lambda v:(-float(features(r,v[1])@weights),v[0]))
                action=None;actual=source;checks=0;status=initial["status"]
                if not initial["passed"] and status=="failed":
                    status="no_passing_candidate"
                    for _,candidate in ranked[:args.budget]:
                        checks+=1;candidate_source=candidate["source"]
                        if judge.check(candidate_source,tests)["passed"] and candidate_source!=source:
                            actual=candidate_source;action=json.loads(native(r,splice(source,actual),wire));status="public_pass";break
                elif initial["passed"]:status="already_passes"
                records.append({"id":r["id"],"kind":r.get("kind","repair"),"status":status,"action":action,
                    "candidate_checks":checks,"selected_source":actual,"candidate_count":len(options)})
            write(args.out/"suggestions.json",{"complete":True,"public_sha256":sha(args.cases),"weight_sha256":sha(weight_file),
                "maximum_checks":args.budget,"seconds":time.perf_counter()-tic,"records":records,"private_used":False})
            print("Verified public suggestions",len(records),sum(r["action"] is not None for r in records));return
        selected=read(args.out/"suggestions.json")
        assert selected["public_sha256"]==sha(args.cases) and selected["private_used"] is False
        secrets={r["id"]:r for r in load_rows(args.private)}
        summaries={}
        for r,s in zip(cases,selected["records"],strict=True):
            assert r["id"]==s["id"]
            tests=r.get("tests",r.get("public_tests"));secret=secrets[r["id"]];extra=secret.get("extra_tests",secret.get("hidden",[]))
            assert tests and extra
            original=judge.check(r["source"],tests+extra)["passed"]
            full=judge.check(s["selected_source"],tests+extra)["passed"]
            by_kind=summaries.setdefault(s["kind"],{})
            for k in BUDGETS:
                if k>selected["maximum_checks"]:continue
                counters=by_kind.setdefault(str(k),{"tasks":0,"correct":0,"suggestions":0,"candidate_checks":0,"public_false_accepts":0})
                used=s["action"] is not None and s["candidate_checks"]<=k
                counters["tasks"]+=1;counters["correct"]+=int(full if used else original);counters["suggestions"]+=int(used)
                counters["candidate_checks"]+=min(k,s["candidate_checks"]);counters["public_false_accepts"]+=int(used and not full)
        write(args.out/"audit.json",{"complete":True,"public_choices_sha256":sha(args.out/"suggestions.json"),"summary":summaries})
        print(json.dumps(summaries))
    finally:judge.close()

if __name__=="__main__":main()
