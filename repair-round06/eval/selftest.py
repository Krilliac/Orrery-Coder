"""Synthetic selector fixtures. Scores here validate plumbing, never model ability."""
from pathlib import Path
import ast
import json
import os
import subprocess
import sys
import tempfile
os.environ.update(OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",RAYON_NUM_THREADS="2",PROCESSOR_ARCHITECTURE="AMD64",PYTHONDONTWRITEBYTECODE="1")
H=Path(__file__).resolve().parent

def main():
    public=json.loads((H/"public.json").read_text());private={r["id"]:r for r in json.loads((H/"private.json").read_text())}
    out=H/"selftest-candidates";out.mkdir(exist_ok=True)
    streams={name:[] for name in ("main","node","parent")}
    for row in public:
        ref=private[row["id"]]["reference"]
        noop=json.dumps({"tool":"final","args":{"answer":"The file is correct.","confidence":"high","status":"complete"}})
        fixed=json.dumps({"tool":"edit","args":{"path":row["path"],"old":row["source"],"new":ref}})
        if row["kind"]=="working_control":
            fn=next(n for n in ast.parse(row["source"]).body if isinstance(n,ast.FunctionDef))
            wrong=f"def {fn.name}(*args,**kwargs):\n    return None\n"
            greedy=json.dumps({"tool":"edit","args":{"path":row["path"],"old":row["source"],"new":wrong}})
        else:
            greedy=noop
        streams["main"].append({"id":row["id"],"candidates":[{"text":t,"tokens":1} for t in (greedy,fixed,noop,noop)]})
        streams["node"].append({"id":row["id"],"candidates":[{"text":t,"tokens":1} for t in (fixed if row["kind"]=="repair" else noop,noop,noop,noop)]})
        streams["parent"].append({"id":row["id"],"candidates":[{"text":noop,"tokens":1} for _ in range(4)]})
    for name,rows in streams.items():
        (out/(name+".jsonl")).write_text("".join(json.dumps(r)+"\n" for r in rows),encoding="utf8")
    result=Path(tempfile.mkdtemp(prefix="selftest-recheck-",dir=H))/"score"
    subprocess.run([sys.executable,str(H/"score.py"),"select","--main",str(out/"main.jsonl"),"--node",str(out/"node.jsonl"),
                    "--parent",str(out/"parent.jsonl"),"--out",str(result)],check=True)
    frozen=json.loads((result/"selection.json").read_text())
    assert frozen["hidden_tests_read"] is False
    for row in frozen["results"]:
        assert all(value["proposal_budget"]==4 for key,value in row["selected"].items() if key.endswith("_K"))
        if row["kind"]=="repair":
            assert row["selected"]["main_K"]["chosen"]=="main1"
            assert row["selected"]["ensemble_K"]["chosen"]=="node0"
        else:
            assert all(value["chosen"]=="safe_original" for value in row["selected"].values())
    subprocess.run([sys.executable,str(H/"score.py"),"grade","--out",str(result)],check=True)
    summary=json.loads((result/"summary.json").read_text())
    repairs=summary["groups"]["repair"];controls=summary["groups"]["working_control"]
    assert repairs["tasks"]==24 and controls["tasks"]==6
    assert repairs["passes"]["greedy"]==0
    assert repairs["passes"]["main_K"]==repairs["passes"]["node_K"]==repairs["passes"]["ensemble_K"]==24
    assert controls["native_greedy"]["main"]["damage"]==6
    assert controls["native_greedy"]["node"]["damage"]==0
    assert controls["passes"]["main_K"]==6
    assert len(summary["parent_to_tuned"]["K"]["improved_ids"])==24
    print("PASS synthetic selector/public-freeze/hidden-grade/no-edit diagnostics")
if __name__=="__main__":
    main()
