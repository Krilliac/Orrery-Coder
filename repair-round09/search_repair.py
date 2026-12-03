"""Compare broader public-tested edits at a fixed budget; use a learned location ranking optionally."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from pointer import splice

HERE=Path(__file__).resolve().parent
R8=HERE.parent/"training-round08"
sys.path.insert(0,str(R8))
from proposals import propose
from edit_prior import features

def read(p):return json.loads(p.read_text(encoding="utf8"))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
    content=p.read_text(encoding="utf8")
    try:
        value=json.loads(content)
    except json.JSONDecodeError:
        return [json.loads(l) for l in content.splitlines() if l.strip()]
    return value["groups"] if isinstance(value,dict) and "groups" in value else value
def store(path,value):
    with path.open("x",encoding="utf8") as f:json.dump(value,f,indent=2);f.write("\n")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["select","grade"]);p.add_argument("--public",required=True,type=Path)
    p.add_argument("--locations",required=True,type=Path);p.add_argument("--private",type=Path)
    p.add_argument("--out",required=True,type=Path);a=p.parse_args()
    sys.path.insert(0,str(HERE/"eval"))
    os.environ.setdefault("PROCESSOR_ARCHITECTURE","AMD64")
    from common import judge_open
    cases=rows(a.public);locs={r["id"]:r for r in rows(a.locations)}
    assert len(cases)==len(locs) and {r["id"] for r in cases}==locs.keys()
    weights=R8/"lexical/combined/weights.npy"
    assert sha(weights)=="0677fb8b46724997444be91c0639b9e375ce4a72289ca095f1d8ebd0eb48315b"
    w=np.load(weights,allow_pickle=False);judge=judge_open();tic=time.perf_counter()
    checks={}
    def check(source,tests):
        key=(source,tuple(tests))
        if key not in checks:checks[key]=judge.check(source,tests)["passed"]
        return checks[key]
    try:
        if a.mode=="select":
            a.out.mkdir(parents=True,exist_ok=False);output=[]
            for c in cases:
                source=c["source"];tests=c.get("tests",c.get("public_tests"));loc=locs[c["id"]]
                assert loc["source_sha256"]==hashlib.sha256(source.encode()).hexdigest()
                candidates=propose(source,64);small=propose(source,12)
                by_hash={v["source_sha256"]:i for i,v in enumerate(candidates)}
                small_idx=[by_hash[v["source_sha256"]] for v in small]
                values=[float(features(c,v)@w) for v in candidates]
                lexical=sorted(range(len(candidates)),key=lambda i:(-values[i],i))
                lexical_small=sorted(small_idx,key=lambda i:(-values[i],small_idx.index(i)))
                lrank={position:i+1 for i,position in enumerate(loc["order"])}
                rank={j:i+1 for i,j in enumerate(lexical)}
                def fusion(j):
                    line=splice(source,candidates[j]["source"])["line"]
                    return 1/(4+rank[j])+1/(4+lrank.get(line,len(lrank)+1))
                fused=sorted(range(len(candidates)),key=lambda i:(-fusion(i),rank[i],i))
                merged=[]
                for order in (lexical,fused,lexical,fused):
                    index=next((j for j in order if j not in merged),None)
                    if index is not None:merged.append(index)
                orders={"lexical12":lexical_small,"lexical64":lexical,"line_plus_lexical64":merged}
                choices={};original_ok=check(source,tests)
                for method,order in orders.items():
                    first=order[0];chosen=None;paid=0
                    if not original_ok:
                        for j in order[:4]:
                            paid+=1
                            if check(candidates[j]["source"],tests):
                                chosen=j;break
                    choices[method]={"first":first,"selected":chosen,"paid":paid}
                output.append({"id":c["id"],"kind":c.get("kind","repair"),"source":source,"tests":tests,
                    "original_public_passed":original_ok,"candidates":[v["source"] for v in candidates],
                    "small_indices":small_idx,"choices":choices})
            store(a.out/"selection.json",{"complete":True,"weights_sha256":sha(weights),"public_sha256":sha(a.public),
              "locations_sha256":sha(a.locations),"hidden_read":False,"cases":output,"seconds":time.perf_counter()-tic})
            print("Public choices frozen",len(cases),len(checks),flush=True);return
        selected=read(a.out/"selection.json")
        assert selected["public_sha256"]==sha(a.public) and selected["locations_sha256"]==sha(a.locations) and not selected["hidden_read"]
        private={r["id"]:r for r in rows(a.private)};details=[]
        for c in selected["cases"]:
            secret=private[c["id"]];extra=secret.get("extra_tests",secret.get("hidden",[]));assert extra
            tests=c["tests"]+extra
            # Oracle counts are analysis-only; the saved four-check selections above are final.
            passed=[check(s,tests) for s in c["candidates"]]
            orig=check(c["source"],tests);methods={}
            for name,v in c["choices"].items():
                chosen=v["selected"]
                methods[name]={"first":passed[v["first"]],"four":orig if c["original_public_passed"] or chosen is None else passed[chosen],
                    "paid":v["paid"],"suggested":chosen is not None}
            details.append({"id":c["id"],"kind":c["kind"],"size64":len(passed),"oracle64":any(passed),
                "oracle12":any(passed[i] for i in c["small_indices"]),"methods":methods})
        summary={}
        for kind in sorted({r["kind"] for r in details}):
            g=[r for r in details if r["kind"]==kind]
            summary[kind]={"tasks":len(g),"oracle64":sum(r["oracle64"] for r in g),"oracle12":sum(r["oracle12"] for r in g),
                "methods":{m:{k:sum(r["methods"][m][k] for r in g) for k in ("first","four","paid","suggested")} for m in g[0]["methods"]}}
        store(a.out/"result.json",{"complete":True,"selection_sha256":sha(a.out/"selection.json"),"summary":summary,"rows":details,
               "unique_posthoc_guest_checks":len(checks),"seconds":time.perf_counter()-tic})
        print(summary,flush=True)
    finally:judge.close()

if __name__=="__main__":main()
