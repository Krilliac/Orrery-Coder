"""Collect train-only code-edit preferences using actual model proposals and held-back training assertions."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
os.environ.update(OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",HF_HUB_OFFLINE="1",RAYON_NUM_THREADS="2")
import torch
from transformers import PreTrainedTokenizerFast

HERE=Path(__file__).resolve().parent
WORK=HERE.parents[1]
REPO=Path("D:/CodexScratch/orrery-coder-20261201/worktree")
sys.path.insert(0,str(REPO))
sys.path.append(str(REPO.parent/"eval/wasm/runtime-env/Lib/site-packages"))
os.environ.setdefault("PROCESSOR_ARCHITECTURE","AMD64")
from orrery.modeling_orrery import OrreryForCausalLM,set_attention_backend
from orrery.posttrain_code import configure_chat_tokenizer,conversation_token_ids
from orrery.tool_protocol import parse_action
from orrery.wasm_python_eval import WasmPythonJudge


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line]


def edited(source, action, path):
    try:
        item=parse_action(action)
    except ValueError:
        return None, "malformed_action"
    if item["tool"]!="edit":
        return None,"did_not_edit"
    args=item["args"]
    if set(args)!={"path","old","new"} or args["path"]!=path or not isinstance(args["old"],str) or not isinstance(args["new"],str):
        return None,"invalid_args"
    if not args["old"] or source.count(args["old"])!=1:
        return None,"old_text_not_unique"
    return source.replace(args["old"],args["new"],1),"applied"


def main():
    data=WORK/"orrery-round11/quality/admitted"
    out=HERE/"preferences"
    out.mkdir(exist_ok=False)
    cases={r["id"]:r for r in rows(data/"code-train-cases.jsonl") if r["kind"]=="repair"}
    calibration={r["key"] for r in rows(HERE/"data/dev.jsonl") if r["group"]=="code"}
    selected=sorted((r for r in rows(data/"train.jsonl") if r.get("stage")=="code" and r["id"] in cases
                     and int.from_bytes(hashlib.sha256(("wide-v1:"+str(r["family"])).encode()).digest()[:2],"little")%11!=0
                     and r["id"] not in calibration),
                    key=lambda r:hashlib.sha256(("train-live-negative-001"+r["id"]).encode()).digest())[:40]
    if len(selected)!=40:
        raise ValueError("Expected 40 admitted training cases")
    (out/"inputs.json").write_text(json.dumps([r["id"] for r in selected],indent=2),encoding="utf8")
    base=WORK/"repair-round06/base-release"
    adapter=WORK/"orrery-round10/learning/runs-retry1/B/repair-adapter.safetensors"
    torch.set_num_threads(2)
    net=OrreryForCausalLM.from_pretrained(base,dtype=torch.float32,local_files_only=True)
    net.tie_weights()
    old_spec=importlib.util.spec_from_file_location("r6_verified_adapter",WORK/"repair-round06/experiment.py")
    old=importlib.util.module_from_spec(old_spec);old_spec.loader.exec_module(old)
    old.apply_adapter(net,adapter)
    set_attention_backend(net,"math")
    net.eval()
    tok=configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(base,local_files_only=True),True)
    stop=[tok.eos_token_id,tok.convert_tokens_to_ids("<|im_end|>")]
    judge=WasmPythonJudge(REPO.parent/"eval/wasm/runtime",seconds=1,fuel=3_000_000_000,memory_mib=192,output_bytes=1600)
    began=time.monotonic()
    pairs=passes=overlong=0
    try:
        with (out/"pairs.jsonl").open("x",encoding="utf8") as p,(out/"judgments.jsonl").open("x",encoding="utf8") as judgments,torch.no_grad():
            for row in selected:
                case=cases[row["id"]]
                prefix=conversation_token_ids(tok,row["messages"],True)
                if len(prefix)>1300:
                    overlong+=1
                    continue
                ids=torch.tensor([prefix])
                prediction=net.generate(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=False,use_cache=True,
                                        max_new_tokens=min(180,2048-len(prefix)),eos_token_id=stop,pad_token_id=tok.pad_token_id)
                generated_ids=prediction[0,len(prefix):].tolist()
                proposal=tok.decode(generated_ids,skip_special_tokens=True).strip()
                changed,status=edited(case["source"],proposal,case["path"])
                checked=judge.check(changed,case["tests"]+case["extra_tests"]) if changed is not None else {"passed":False,"status":status}
                chosen,chosen_status=edited(case["source"],row["response"],case["path"])
                if chosen is None:
                    raise ValueError(chosen_status)
                reference=judge.check(chosen,case["tests"]+case["extra_tests"])
                if not reference["passed"]:
                    raise ValueError("Gold edit failed: "+case["id"])
                record={"id":case["id"],"actual_proposal":proposal,"reference":row["response"],"proposal_status":status,
                        "executed":changed is not None,"proposal_passed":checked["passed"],"reference_passed":True,
                        "public_tests":len(case["tests"]),"heldback_training_tests":len(case["extra_tests"])}
                judgments.write(json.dumps(record)+"\n");judgments.flush()
                if checked["passed"]:
                    passes+=1
                    continue
                gold=tok.encode(row["response"],add_special_tokens=False)+[stop[1],stop[0]]
                for i,(good,bad) in enumerate(zip(gold,generated_ids)):
                    if good!=bad:
                        context=prefix+gold[:i]
                        if len(context)<=1148:
                            p.write(json.dumps({"id":case["id"],"input_ids":context,"good":good,"bad":bad,
                                                "shared_answer_tokens":i})+"\n")
                            p.flush()
                            pairs+=1
                        break
    finally:
        judge.close()
    with (out/"pairs.jsonl").open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest()
    result={"selected_train_cases":len(selected),"genuine_validated_alternate_repairs":passes,"overlong_skipped":overlong,
            "first_divergence_preferences":pairs,"pair_sha256":digest,"seconds":time.monotonic()-began,
            "generator_adapter_sha256":old.digest(adapter),"only_training_inputs":True}
    (out/"RESULT.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(json.dumps(result))


if __name__=="__main__":
    main()
