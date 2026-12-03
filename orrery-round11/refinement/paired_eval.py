"""Measure actual edits on both faults and the original code from fixed development families."""
import hashlib
import importlib.util
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROUND=HERE.parent
WORK=ROUND.parent

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    item=importlib.util.module_from_spec(spec);spec.loader.exec_module(item)
    return item


def assess(actor):
    source=module("paired_asset_paths",ROUND/"quality/common.py")
    from orrery.wasm_python_eval import WasmPythonJudge
    from orrery.tool_protocol import parse_action
    grouped=defaultdict(list)
    for row in source.rows(HERE/"corpus/dev.jsonl"):
        grouped[row["family"]].append(row)
    families=sorted(grouped,key=lambda f:hashlib.sha256(("paired-dev-v1"+f).encode()).digest())[:8]
    results=[]
    judge=WasmPythonJudge(source.REPO.parent/"eval/wasm/runtime",seconds=1,fuel=3_000_000_000,memory_mib=192,output_bytes=1400)
    try:
        for fam in families:
            for row in grouped[fam]:
                raw=actor(row["messages"])
                try:
                    act=parse_action(raw)
                except ValueError:
                    act={}
                code=row["source"];kind=act.get("tool");args=act.get("args",{})
                if (kind=="edit" and set(args)=={"path","old","new"} and args["path"]==row["path"]
                        and isinstance(args["old"],str) and args["old"] and isinstance(args["new"],str)
                        and code.count(args["old"])==1):
                    code=code.replace(args["old"],args["new"],1)
                passed=judge.check(code,row["tests"]+row["extra_tests"])["passed"]
                keep=row["stage"]=="working"
                correct=(kind=="final" and args.get("status","complete")=="complete" and code==row["source"] and passed
                         if keep else code!=row["source"] and passed)
                results.append({"id":row["id"],"family":fam,"working":keep,"passed":passed,
                                "correct":correct,"changed":code!=row["source"],"raw":raw})
    finally:
        judge.close()
    return {"metrics":{"repairs":sum(r["correct"] for r in results if not r["working"]),
                       "repair_cases":sum(not r["working"] for r in results),
                       "working":sum(r["correct"] for r in results if r["working"]),"working_cases":len(families),
                       "fully_solved_families":sum(all(r["correct"] for r in results if r["family"]==fam) for fam in families),
                       "families":len(families)},"results":results,"split":"extra development only"}


if __name__=="__main__":
    os.environ.update(OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",HF_HUB_OFFLINE="1")
    import torch
    from transformers import PreTrainedTokenizerFast
    torch.set_num_threads(2)
    parity=module("r11_native_reference",ROUND/"growth/parity.py")
    standard=module("r11_native_actor",ROUND/"growth/assess.py")
    from orrery.posttrain_code import configure_chat_tokenizer
    base=WORK/"repair-round06/base-release"
    net=parity.load(base,small=True)
    tok=configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(base,local_files_only=True),True)
    result=assess(standard.actor_for(net,tok,"cpu"))
    result["identity"]="R08 line adapter on the 538M base, native CPU FP32"
    with (HERE/"r08-development.json").open("x",encoding="utf8") as stream:
        json.dump(result,stream,indent=2)
    print(json.dumps(result["metrics"]))
