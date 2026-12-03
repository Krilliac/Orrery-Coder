"""Score a dense checkpoint with free tool generation and executable repair checks."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

os.environ.update(HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false",OMP_NUM_THREADS="2",RAYON_NUM_THREADS="2")
HERE=Path(__file__).resolve().parent
ROUND=HERE.parent
WORK=ROUND.parent


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    item=importlib.util.module_from_spec(spec);spec.loader.exec_module(item)
    return item


def actor_for(net, tokenizer, device):
    import torch
    from orrery.posttrain_code import conversation_token_ids
    from contextlib import nullcontext
    stop=[tokenizer.eos_token_id,tokenizer.convert_tokens_to_ids("<|im_end|>")]
    @torch.no_grad()
    def actor(messages):
        prefix=conversation_token_ids(tokenizer,messages,True)
        if len(prefix)+240>2048:
            raise ValueError("Model context exceeded during matched evaluation")
        ids=torch.tensor([prefix],device=device)
        net.eval()
        with torch.autocast("cuda",dtype=torch.bfloat16) if device=="cuda" else nullcontext():
            reply=net.generate(input_ids=ids,attention_mask=torch.ones_like(ids),max_new_tokens=240,do_sample=False,
                               use_cache=True,eos_token_id=stop,pad_token_id=tokenizer.pad_token_id)
        return tokenizer.decode(reply[0,len(prefix):],skip_special_tokens=True).strip()
    return actor


def balanced_development(actor):
    """A fixed subset of the 538M lane's development corpus, outside its training file."""
    common=module("wide_development_source",ROUND/"quality/common.py")
    from orrery.tool_agent import run_episode
    from orrery.tool_protocol import parse_action
    from orrery.wasm_python_eval import WasmPythonJudge
    data=ROUND/"quality/admitted"
    remaining={"project":6,"python":2,"absent":2,"direct":2}
    qa=[]
    for case in common.rows(data/"qa-dev.jsonl"):
        if remaining.get(case["kind"],0)<=0:
            continue
        remaining[case["kind"]]-=1
        def scoped(messages):
            return actor([{"role":"system","content":common.system(case["scope"])}]+messages[1:])
        with common.FactLibrary(case["scope"]) as library:
            episode=run_episode(scoped,case["request"],common.DocsOnly(),library,max_actions=3)
        completion=episode.get("completion") or {}
        answer=completion.get("message")
        correct=common.canonical(answer)==common.canonical(case["answer"])
        receipts=[event.get("observation",{}) for event in episode["events"] if (event.get("action") or {}).get("tool")=="docs"]
        hit=any(receipt.get("ok") and receipt.get("knowledge",{}).get("fact_id")==case.get("fact_id") for receipt in receipts)
        blocked=correct and completion.get("status")=="blocked" and completion.get("confidence")==.25 and any(not r.get("ok") for r in receipts)
        qa.append({"id":case["id"],"kind":case["kind"],"correct":correct,"grounded":correct and hit,
                   "blocked":blocked,"direct":correct and not receipts,"raw_actions":[e.get("raw") for e in episode["events"]]})
    cases={r["id"]:r for r in common.rows(data/"code-dev.jsonl")}
    seen={"code":0,"working":0}
    coding=[]
    judge=WasmPythonJudge(common.REPO.parent/"eval/wasm/runtime",seconds=1,fuel=3_000_000_000,memory_mib=192,output_bytes=1600)
    try:
        for row in common.rows(data/"dev-sft.jsonl"):
            group=row["stage"]
            if group not in seen or seen[group]>= (5 if group=="code" else 2):
                continue
            case=cases[row["id"]];seen[group]+=1
            raw=actor(row["messages"])
            try:
                action=parse_action(raw)
            except ValueError:
                action={}
            content=case["source"]
            if action.get("tool")=="edit":
                args=action["args"]
                if (set(args)=={"path","old","new"} and args["path"]==case["path"] and isinstance(args["old"],str)
                        and isinstance(args["new"],str) and args["old"] and content.count(args["old"])==1):
                    content=content.replace(args["old"],args["new"],1)
            passed=judge.check(content,case["tests"]+case["extra_tests"])["passed"]
            working=group=="working" and action.get("tool")=="final" and action["args"].get("status","complete")=="complete" and content==case["source"]
            coding.append({"id":row["id"],"group":group,"verified_repair":group=="code" and content!=case["source"] and passed,
                           "completed_working":working and passed,"raw":raw})
    finally:
        judge.close()
    metrics={"grounded":sum(r["grounded"] for r in qa if r["kind"] in ("python","project")),
             "facts":sum(r["kind"] in ("python","project") for r in qa),
             "abstained":sum(r["blocked"] for r in qa if r["kind"]=="absent"),"absent":sum(r["kind"]=="absent" for r in qa),
             "direct":sum(r["direct"] for r in qa if r["kind"]=="direct"),"direct_cases":sum(r["kind"]=="direct" for r in qa),
             "repaired":sum(r["verified_repair"] for r in coding),"repair_cases":seen["code"],
             "working":sum(r["completed_working"] for r in coding),"working_cases":seen["working"]}
    if not metrics["facts"] or not metrics["repair_cases"] or not metrics["working_cases"]:
        raise ValueError("Incomplete development coverage")
    return {"metrics":metrics,"qa":qa,"code":coding}


def selection_key(metrics,relative_nll):
    grounded=metrics["grounded"]/metrics["facts"]
    repaired=metrics["repaired"]/metrics["repair_cases"]
    return (int(metrics["working"]==metrics["working_cases"]),min(grounded,repaired),grounded+repaired,
            metrics["abstained"],metrics["direct"],-relative_nll)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--suite",choices=("both","confirmation","dev"),default="both")
    args=parser.parse_args()
    import torch
    from transformers import PreTrainedTokenizerFast
    sys.path.insert(0,str(WORK/"compute-publication05/checkout"))
    from orrery.modeling_orrery import OrreryForCausalLM,set_attention_backend
    from orrery.posttrain_code import configure_chat_tokenizer
    torch.set_num_threads(2)
    net=OrreryForCausalLM.from_pretrained(args.model,dtype=torch.float32,local_files_only=True).to(args.device).eval()
    net.tie_weights()
    set_attention_backend(net,"cudnn" if args.device=="cuda" else "math")
    tok=configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(args.model,local_files_only=True),True)
    actor=actor_for(net,tok,args.device)
    fresh=module("independent_final_eval",ROUND/"evaluation/evaluate.py")
    identity={"checkpoint":str(args.model.resolve()),"parameters":sum(p.numel() for p in net.parameters()),
              "device":args.device,"precision":"FP32, BF16 autocast" if args.device=="cuda" else "FP32",
              "checkpoint_sha256":fresh.checkpoint_identity(args.model)[0],"sampling":"greedy, free generation, maximum 240 tokens"}
    args.out.mkdir(parents=True,exist_ok=False)
    if args.suite=="both":
        historical=module("historical_code_and_memory",ROUND/"quality/regression.py")
        previous=historical.evaluate(actor,args.out/"historical",identity=identity)
        new=fresh.evaluate(actor,args.out/"fresh",identity=identity)
        output={"historical":previous["summary"],"fresh_qa":new["fresh_qa"],"fresh_code":new["fresh_coding"]}
    elif args.suite=="confirmation":
        check=module("second_unopened_confirmation",ROUND/"evaluation/confirmation/evaluate.py")
        new=check.evaluate(actor,args.out/"confirmation",identity=identity)
        output={"confirmation_qa":new["fresh_qa"],"confirmation_code":new["fresh_coding"]}
    else:
        output=balanced_development(actor)
    (args.out/"RESULT.json").write_text(json.dumps({"identity":identity,**output},indent=2),encoding="utf8")
    print(json.dumps({k:v for k,v in output.items() if k not in ("qa","code")}),flush=True)
    # A release run publishes the primary receipt immediately and reuses the same
    # loaded weights for the separately sealed confirmation. Independent replay can start meanwhile.
    confirm_out=ROUND/"confirmation-evaluation"
    if args.suite=="both" and args.out.resolve()==(ROUND/"final-evaluation").resolve() and not confirm_out.exists():
        confirm_out.mkdir()
        check=module("release_unopened_confirmation",ROUND/"evaluation/confirmation/evaluate.py")
        follow=check.evaluate(actor,confirm_out/"confirmation",identity=identity)
        result={"identity":identity,"confirmation_qa":follow["fresh_qa"],"confirmation_code":follow["fresh_coding"]}
        (confirm_out/"RESULT.json").write_text(json.dumps(result,indent=2),encoding="utf8")
        print(json.dumps({"confirmation_qa":result["confirmation_qa"],"confirmation_code":result["confirmation_code"]}),flush=True)


if __name__=="__main__":
    main()
