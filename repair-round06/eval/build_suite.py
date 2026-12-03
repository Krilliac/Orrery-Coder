"""Seal new repair families and independent no-edit controls, with real public-test receipts."""
from pathlib import Path
import ast
import hashlib
import json
import os
import sys
import sysconfig
import tempfile
os.environ.update(OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",RAYON_NUM_THREADS="2",PYTHONDONTWRITEBYTECODE="1")
if not os.environ.get("PROCESSOR_ARCHITECTURE") and sysconfig.get_platform()=="win-amd64":
    os.environ["PROCESSOR_ARCHITECTURE"]="AMD64"
H=Path(__file__).resolve().parent
ROOT=Path(r"D:/CodexScratch/orrery-coder-20261201")
sys.path.insert(0,str(ROOT/"worktree"))
sys.path.append(str(ROOT/"eval/wasm/runtime-env/Lib/site-packages"))
from orrery.tool_protocol import TOOL_SYSTEM,wire,observation_content
from orrery.workspace_tools import WorkspaceTools
from orrery.wasm_python_eval import WasmPythonJudge

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,obj):
    p.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
def judge_open():
    return WasmPythonJudge(ROOT/"eval/wasm/runtime",seconds=1.5,fuel=3000000000,memory_mib=192,output_bytes=1800)
def runner(case,judge):
    def run(root):
        result=judge.check((root/case["path"]).read_text(encoding="utf8"),case["tests"])
        return {"returncode":0 if result["passed"] else 1,"stdout":result.get("output","")[-800:] or ("PASS public assertion" if result["passed"] else "FAIL public assertion"),"stderr":""}
    return run
def main():
    if (H/"protocol.json").exists():
        raise FileExistsError("The sealed benchmark already exists")
    cases=json.loads((H/"repair_cases.json").read_text())+json.loads((H/"control_cases.json").read_text())
    public=[];private=[];prepared=[];proof=[]
    judge=judge_open()
    try:
        with tempfile.TemporaryDirectory(dir=H) as temp:
            for item in cases:
                case=item["public"];secret={"id":case["id"],**item["private"]}
                original=judge.check(case["source"],case["tests"])
                good=judge.check(secret["reference"],case["tests"]+secret["hidden"])
                assert good["passed"],(case["id"],"reference",good)
                assert original["passed"]==(case["kind"]=="working_control"),(case["id"],"original",original)
                if case["kind"]=="working_control":
                    assert judge.check(case["source"],secret["hidden"])["passed"]
                location=Path(temp)/case["id"];file=location/case["path"];file.parent.mkdir(parents=True)
                file.write_text(case["source"],encoding="utf8",newline="\n")
                tools=WorkspaceTools(location,allowed_files=[case["path"]],test_runner=runner(case,judge))
                read={"tool":"read","args":{"path":case["path"]}};tests={"tool":"tests","args":{}}
                read_result=tools.run(read);test_result=tools.run(tests)
                assert read_result["ok"] and test_result["returncode"]==(0 if original["passed"] else 1)
                messages=[{"role":"system","content":TOOL_SYSTEM},{"role":"user","content":case["request"]},
                          {"role":"assistant","content":wire(read)},{"role":"tool","content":observation_content(read_result)},
                          {"role":"assistant","content":wire(tests)},{"role":"tool","content":observation_content(test_result)}]
                prepared.append({**case,"messages":messages})
                public.append(case);private.append(secret)
                proof.append({"id":case["id"],"kind":case["kind"],"original_public_passed":original["passed"],
                              "reference_all_passed":good["passed"],"hidden_assertions":len(secret["hidden"]),
                              "messages_sha256":hashlib.sha256(json.dumps(messages,sort_keys=True).encode()).hexdigest()})
    finally:
        judge.close()
    write(H/"public.json",public);write(H/"private.json",private);write(H/"prepared-public.json",prepared)
    source_protocol=json.loads((H.parents[1]/"compute-lab05/search/protocol.json").read_text())
    protocol={"tasks":30,"repair_tasks":24,"working_controls":6,"distinct_repair_families":24,
              "model":source_protocol["model"],"max_candidates":4,"public_sha256":sha(H/"public.json"),
              "private_sha256":sha(H/"private.json"),"prepared_public_sha256":sha(H/"prepared-public.json"),
              "generation":{"greedy":1,"samples":3,"temperature":0.8,"top_p":0.95,"max_new_tokens":160,
                            "main_greedy_seed":50291,"main_sampling_seed":90291,"node_sampling_seed":77091,"seed_stride":7},
              "selection":"First public-passing proposal, fallback greedy; original safe option only when its actual public assertions pass",
              "budgets":{"mono":4,"ensemble":["main0","node0","main1","node1"],
                         "hybrid":["main0","node0","discrete0","discrete1"]},
              "scope":"Twenty-four distinct new benign repair families and six separately scored working-file controls. No name-only variants. Hidden tests never enter generation or public selection."}
    write(H/"protocol.json",protocol);write(H/"verification.json",{"proof":proof,"protocol_sha256":sha(H/"protocol.json")})
    print(json.dumps({"sealed":len(prepared),"repairs":24,"controls":6,"all_reference_passed":True,"protocol_sha256":sha(H/"protocol.json")}))
if __name__=="__main__":
    main()
