"""Make matched working and broken training examples from additional screened programming functions."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from collections import Counter

HERE=Path(__file__).resolve().parent
WORK=HERE.parents[1]
sys.path.insert(0,str(WORK/"orrery-round11/quality"))
os.environ.setdefault("PROCESSOR_ARCHITECTURE","AMD64")

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj)
    return obj

recipe=module("r09_verified_mutation_recipe",WORK/"repair-round09/data/build.py")
admit=module("r11_remove_reserved_families",WORK/"orrery-round11/quality/admit.py")
quality=module("r11_prepare_labels",WORK/"orrery-round11/quality/prepare.py")
from orrery.tool_protocol import TOOL_SYSTEM,wire,observation_content
from orrery.wasm_python_eval import WasmPythonJudge


def rows(path):
    with path.open(encoding="utf8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def main():
    out=HERE/"corpus";out.mkdir(exist_ok=False)
    r09=WORK/"repair-round09/data"
    reserved=set()
    for stage in (r09/"v1", r09/"v2"):
        for fname in ("train.jsonl","dev.jsonl"):
            if (stage/fname).is_file():
                reserved.update(row["family"] for row in rows(stage/fname))
    for path in (r09/"RESERVATIONS.json",WORK/"training-round08/data/SPLIT.json",
                 WORK/"training-round08/data/anchor-followup/SELECTED.json"):
        def visit(value):
            if isinstance(value,dict):
                for k,v in value.items():
                    if k=="family" and isinstance(v,str):
                        reserved.add(v)
                    if k in ("families","heldout_families","holdout_families") and isinstance(v,list):
                        reserved.update(x for x in v if isinstance(x,str))
                    visit(v)
            elif isinstance(value,list):
                for sub in value:visit(sub)
        visit(json.loads(path.read_text()))
    for file in ("cases-dev.jsonl","cases-train.jsonl"):
        reserved.update(r["family"] for r in rows(WORK/"training-round08/data/v1"/file))
    original=WORK/"training-round07/data/broad-screened/train.jsonl"
    receipts={r["receipt"]["id"]:r for r in rows(recipe.ROOT/"data/instruct-03/receipts.jsonl")}
    candidates=[]
    for original_row in rows(original):
        info=original_row["source"]
        if info.get("split")!="train" or not info.get("host_verified"):
            continue
        text=original_row["prompt"]+"\n"+original_row["response"]
        if (recipe.old.DOMAIN_BLOCK.search(text) or recipe.prior.EXCLUDED.search(text) or recipe.EXCLUDE09.search(text)
                or any(banned in text.casefold() for banned in ("interleav","transpos"))):
            continue
        ref=recipe.compact(original_row["response"])
        if not ref:continue
        fam=recipe.old.recipe.group(ref)
        if fam in reserved:continue
        candidate={"request":original_row["prompt"],"source":ref,"reference":ref}
        if not quality.allowed(candidate) or admit.exclusion(candidate):continue
        receipt=receipts[info["row_id"]]
        if receipt["sha256"]!=info["receipt_sha256"]:raise ValueError("Provider receipt mismatch")
        tests=list(dict.fromkeys(t.strip() for t in receipt["receipt"]["tests"]))
        if len(tests)<4:continue
        candidates.append((fam,info,original_row["prompt"],ref,tests))
    candidates.sort(key=lambda x:recipe.sha("r11-matched-episodes-01"+x[0]+x[1]["row_id"]))
    (out/"reservation.json").write_text(json.dumps({"available":len(candidates),"reserved_old_families":len(reserved),
        "source_sha256":recipe.old.sha(original),"target":{"train":240,"dev":24},"max_minutes":10,
        "split":"whole source families by SHA, additional training-source development only",
        "new_confirmation_family_exclusions":["interleave_strings_with_tail","transpose_rectangular_rows"],
        "generator_sha256":recipe.old.sha(Path(__file__))},indent=2),encoding="utf8")
    judge=WasmPythonJudge(recipe.ROOT/"eval/wasm/runtime",seconds=1,fuel=3_000_000_000,memory_mib=192,output_bytes=1400)
    began=time.monotonic();counts=Counter();rejections=Counter();families=set();checks=0
    def run(src, tests):
        nonlocal checks
        checks+=1
        return judge.check(src,tests)
    try:
        with (out/"train.jsonl").open("x",encoding="utf8") as tr,(out/"dev.jsonl").open("x",encoding="utf8") as dv:
            for fam,info,prompt,ref,tests in candidates:
                if time.monotonic()-began>600 or (counts["train"]>=240 and counts["dev"]>=24):break
                split="dev" if int(recipe.sha("cf-reserve"+fam)[:6],16)%11==0 else "train"
                if fam in families or counts[split]>=(24 if split=="dev" else 240):continue
                families.add(fam)
                check=run(ref,tests)
                if not check["passed"]:
                    rejections["reference_failed"]+=1;continue
                choices=recipe.variants(ref)
                choices.sort(key=lambda v:recipe.sha("cf-mutant"+info["row_id"]+v["source"]))
                visible=tests[:3];extra=tests[3:];selected=[];used=set()
                for v in choices[:12]:
                    if v["kind"] in used:continue
                    patch=quality.patch(v["source"],ref)
                    if patch is None or len(patch[0])+len(patch[1])>1024:continue
                    outcome=run(v["source"],visible)
                    if outcome["passed"] or outcome.get("status") in ("timeout","fuel_exhausted"):continue
                    used.add(v["kind"]);selected.append((v["source"],v["kind"],patch,outcome))
                    if len(selected)==2:break
                if len(selected)<2:
                    rejections["insufficient_distinct_faults"]+=1;continue
                working=run(ref,visible)
                if not working["passed"]:raise ValueError("Nonreproducible reference")
                selected.append((ref,"working",None,working))
                filename="solution.py"
                request="Inspect solution.py. Fix a failing implementation, or finish if it already passes. "+prompt.split("Expected interface:")[0].strip()+"\nVisible assertions:\n"+"\n".join(visible)
                def observation(tool,ok,stdout):
                    return {"role":"tool","content":observation_content({"tool":tool,"ok":ok,
                         "status":"ok" if tool=="read" else ("passed" if ok else "failed"),"returncode":0 if ok else 1,
                         "stdout":stdout,"stderr":"","changes":[],"truncated":False})}
                for j,(src,kind,patch,outcome) in enumerate(selected):
                    messages=[{"role":"system","content":TOOL_SYSTEM},{"role":"user","content":request},
                              {"role":"assistant","content":wire({"tool":"read","args":{"path":filename}})},observation("read",True,src),
                              {"role":"assistant","content":wire({"tool":"tests","args":{}})},
                              observation("tests",outcome["passed"],outcome.get("output","") or outcome.get("detail",""))]
                    if patch:
                        assert src.count(patch[0])==1 and src.replace(patch[0],patch[1],1)==ref
                        action={"tool":"edit","args":{"path":filename,"old":patch[0],"new":patch[1]}}
                    else:
                        action={"tool":"final","args":{"answer":"Already correct.","confidence":"high","status":"complete"}}
                    row={"id":info["row_id"]+"-cf"+str(j),"family":fam,"kind":kind,"stage":"code" if patch else "working",
                         "messages":messages,"response":wire(action),"source":src,"reference":ref,"tests":visible,"extra_tests":extra,
                         "path":filename,"source_provenance":info,"actual_before_passed":outcome["passed"],"actual_reference_passed":True}
                    (dv if split=="dev" else tr).write(json.dumps(row,ensure_ascii=False)+"\n")
                counts[split]+=1
                if sum(counts.values())%32==0:
                    tr.flush();dv.flush()
                    print(json.dumps({"families":dict(counts),"guest_checks":checks}),flush=True)
    finally:
        judge.close()
    proof={"families":dict(counts),"new_train_episodes":3*counts["train"],"new_dev_episodes":3*counts["dev"],
           "actual_wasi_checks":checks,"rejections":dict(rejections),"seconds":time.monotonic()-began,
           "train_sha256":recipe.old.sha(out/"train.jsonl"),"dev_sha256":recipe.old.sha(out/"dev.jsonl"),
           "provider":"NVIDIA OpenCodeInstruct, screened training split, original questions and implementation attribution retained",
           "independent_correctness":False,"checks":"Reference passes supplied assertions, each of two distinct mutants fails a visible test"}
    (out/"RESULT.json").write_text(json.dumps(proof,indent=2),encoding="utf8");print(json.dumps(proof),flush=True)


if __name__=="__main__":
    main()
