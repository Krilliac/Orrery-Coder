"""Synthetic actions only: native damage, equal-pool ranking, budgets and final gate."""
import ast
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from common import H, read, sha, write


def call(*args, fail=False):
    result = subprocess.run([sys.executable,"-B",str(H/"score.py"),*map(str,args)],capture_output=True,text=True)
    if fail:
        if result.returncode == 0:
            raise AssertionError("Expected refusal")
        return
    if result.returncode:
        raise AssertionError(result.stderr[-1800:])


def main():
    root = Path(tempfile.mkdtemp(prefix="qa-",dir=H))
    public = read(H/"dev/public.json")
    private = {r["id"]:r for r in read(H/"dev/private.json")}
    rows = []
    noop = json.dumps({"tool":"final","args":{"answer":"No change","confidence":"high","status":"complete"}})
    for case in public:
        fixed = json.dumps({"tool":"edit","args":{"path":case["path"],"old":case["source"],"new":private[case["id"]]["reference"]}})
        first = noop
        if case["kind"] == "working_control":
            name = next(n for n in ast.parse(case["source"]).body if isinstance(n,ast.FunctionDef)).name
            wrong = "def "+name+"(*args,**kwargs):\n    return None\n"
            first = json.dumps({"tool":"edit","args":{"path":case["path"],"old":case["source"],"new":wrong}})
        rows.append({"id":case["id"],"candidates":[{"text":text,"tokens":1} for text in (first,fixed,noop,noop)]})
    candidates = root/"synthetic.jsonl"
    candidates.write_text("".join(json.dumps(r)+"\n" for r in rows),encoding="utf-8")
    call("native","--split","dev","--input",candidates,"--label","synthetic","--out",root/"native")
    metrics = read(root/"native/metrics.json")
    neural = metrics["groups"]["neural4"]
    assert neural["repair"]["methods"]["native_first"]["passes"] == 0
    assert neural["repair"]["methods"]["native_public_K4"]["passes"] == 16
    assert neural["working_control"]["methods"]["native_first"]["damage"] == 4
    assert neural["working_control"]["methods"]["native_public_K4"]["passes"] == 4
    pools = root/"native/pools"
    groups = read(pools/"pools.json")["groups"]
    scores = []
    for group in groups:
        values = [2.0 if i==1 else 0.0 for i in range(len(group["candidates"]))]
        scores.append({"id":group["id"],"scores":values,"order":sorted(range(len(values)),key=lambda i:(-values[i],i))})
    score_path = root/"synthetic-scores.jsonl"
    score_path.write_text("".join(json.dumps(v)+"\n" for v in scores),encoding="utf-8")
    call("select","--pool-dir",pools,"--scores",score_path,"--ranker-label","synthetic","--out",root/"ranked")
    selection = read(root/"ranked/selection.json")
    assert selection["hidden_tests_read"] is False
    assert selection["pool_sha256"] == sha(pools/"pools.json")
    for row in selection["results"]:
        assert row["choices"]["ranked_first"]["index"] == 1
        for name,choice in row["choices"].items():
            assert choice["public_tests_paid"] <= choice["public_test_budget"]
    exported = read(pools/"ranker-input.json")
    assert all(set(g)=={"id","request","source","public_tests","candidates"} and all(set(c)=={"index","source"} for c in g["candidates"]) for g in exported)
    call("export-final","--out",root/"forbidden-final.json",fail=True)
    assert not (root/"forbidden-final.json").exists()
    assert not list(H.glob("final-consumed-*.json"))
    proof = {"synthetic_only":True,"native_repair_denominator":16,"working_controls":4,"raw_damage_detected":4,
        "native_public_selected_K4_repairs":16,"same_pool_rankings_verified":True,"public_budgets_respected":True,
        "score_only_export_shape_verified":True,"final_export_locked":True,"final_unconsumed":True,"artifact_directory":str(root)}
    write(H/"selftest-verification.json",proof)
    print(json.dumps(proof))


if __name__ == "__main__":
    main()
