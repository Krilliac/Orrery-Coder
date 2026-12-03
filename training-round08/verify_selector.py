"""Exercise the public suggestion CLI, then check suggestions on the reserved source families."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
def read(path):return json.loads(path.read_text(encoding="utf8"))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser()
    for name in ("source-root","wasm-site","wasm-runtime"):p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args();out=HERE/"selector-confirmation";out.mkdir(exist_ok=False)
    groups=read(HERE/"data/indomain-input.json")["groups"]
    cases=[{k:g[k] for k in ("id","request","path","source","tests")} for g in groups]
    src=out/"public.json";dst=out/"suggestions.json"
    src.write_text(json.dumps(cases)+"\n",encoding="utf8")
    child=[sys.executable,"-B",HERE/"suggest_repair.py","--cases",src,"--out",dst,"--source-root",a.source_root,
        "--wasm-site",a.wasm_site,"--wasm-runtime",a.wasm_runtime]
    env={**os.environ,"PROCESSOR_ARCHITECTURE":"AMD64"}
    subprocess.run(child,env=env,check=True,timeout=180)
    chosen=read(dst);grade_sha=sha(dst)
    # No extra assertion was available to the CLI above.
    private={c["id"]:c for c in (json.loads(l) for l in (HERE/"data/v1/cases-dev.jsonl").read_text(encoding="utf8").splitlines())}
    os.environ.setdefault("PROCESSOR_ARCHITECTURE","AMD64")
    sys.path.insert(0,str(a.source_root.resolve()));sys.path.append(str(a.wasm_site.resolve()))
    from orrery.wasm_python_eval import WasmPythonJudge
    judge=WasmPythonJudge(a.wasm_runtime,seconds=1.5,fuel=3_000_000_000,memory_mib=192,output_bytes=1800)
    offered=passed=checks=0
    try:
        for c,res in zip(cases,chosen["results"],strict=True):
            assert c["id"]==res["id"]
            code=c["source"];checks+=res["candidate_tests_run"]
            if res["action"] is not None:
                offered+=1;act=res["action"]["args"]
                assert act["path"]==c["path"] and code.count(act["old"])==1
                code=code.replace(act["old"],act["new"],1)
            ref=private[c["id"]]
            assert ref["tests"]==c["tests"] and ref["source"]==c["source"]
            passed+=int(judge.check(code,ref["tests"]+ref["extra_tests"])["passed"])
    finally:judge.close()
    expected=read(HERE/"metrics/indomain-rankers.json")["systems"]["lexical"]["public_select_top4"]["correct"]
    assert expected==passed
    result={"complete":True,"cases":len(cases),"actual_suggestions":offered,"passed_public_and_extra":passed,
        "abstentions":len(cases)-offered,"candidate_checks":checks,"public_selection_sha256":grade_sha,
        "matches_frozen_research_comparison":True}
    (out/"verified.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8");print(result)

if __name__=="__main__":main()
