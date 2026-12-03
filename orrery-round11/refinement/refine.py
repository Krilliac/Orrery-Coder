"""Post-train on verified paired defects and working code while retaining strict project QA."""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from collections import defaultdict,Counter
from datetime import datetime
os.environ.update(OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false")

HERE=Path(__file__).resolve().parent
ROUND=HERE.parent
WORK=ROUND.parent
sys.path.insert(0,str(WORK/"compute-publication05/checkout"))


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj)
    return obj

def save(path,data):
    path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")

def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def examples(path,tok):
    from orrery.posttrain_code import encode_conversation
    from orrery.tool_protocol import parse_action,wire
    result=[]
    with path.open(encoding="utf8") as stream:
        for line in stream:
            row=json.loads(line)
            item=encode_conversation(tok,row["messages"],row["response"],1152,tool_mode=True)
            if item is None:continue
            action=parse_action(row["response"]);name=action["tool"];args=action["args"]
            first=next(i for i,x in enumerate(item["labels"]) if x!=-100)
            target=item["input_ids"][first:]
            # The alternate edit is a no-op on an execution-verified broken function.
            # A docs action with final-only keys violates the existing tool schema.
            alt=[]
            if name=="edit" and args["old"]!=args["new"]:
                alt.append(("payload",wire({"tool":"edit","args":{**args,"new":args["old"]}})))
                alt.append(("action",wire({"tool":"final","args":{"answer":"Already correct.","confidence":"high","status":"complete"}})))
            elif name=="docs":
                alt.append(("payload",wire({"tool":"docs","args":{**args,"confidence":"high","status":"complete"}})))
            elif name=="final":
                if row["stage"]=="working":
                    alt.append(("action",wire({"tool":"edit","args":{"path":"solution.py","old":"x","new":"x"}})))
                else:
                    alt.append(("payload",wire({"tool":"final","args":{**args,"answer":"unknown" if args["answer"]!="unknown" else "0"}})))
            comparisons=[]
            for kind,other in alt:
                bad=tok.encode(other,add_special_tokens=False)+[tok.convert_tokens_to_ids("<|im_end|>"),tok.eos_token_id]
                for i,(good,wrong) in enumerate(zip(target,bad)):
                    if good!=wrong:
                        comparisons.append((first+i-1,good,wrong,kind))
                        break
            result.append({"input_ids":item["input_ids"],"answer_start":first,"target_tokens":item["target_tokens"],
                           "comparisons":comparisons,"family":row.get("family"),"kind":row["stage"]})
    return result


def summary(actor,dev,paired,ordinary=None):
    first=ordinary if ordinary is not None else dev.balanced_development(actor)
    second=paired.assess(actor)
    metrics={"grounded":first["metrics"]["grounded"],"abstained":first["metrics"]["abstained"],
             "direct":first["metrics"]["direct"],"ordinary_repairs":first["metrics"]["repaired"],
             "ordinary_working":first["metrics"]["working"],"paired_repairs":second["metrics"]["repairs"],
             "paired_working":second["metrics"]["working"],"paired_complete":second["metrics"]["fully_solved_families"]}
    return {"metrics":metrics,"ordinary":first,"paired":second}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--steps",type=int,default=640);p.add_argument("--minutes",type=int,default=15)
    args=p.parse_args()
    if not 32<=args.steps<=768 or not 2<=args.minutes<=20:raise ValueError("Refinement bounds exceeded")
    args.out.mkdir(parents=True,exist_ok=False)
    budget_path=HERE/"run-deadline.json"
    stop_utc=datetime.fromisoformat(json.loads(budget_path.read_text())["last_optimizer_update_utc"]).timestamp() if budget_path.is_file() else float("inf")
    decision_path=ROUND/"device-comparison/RESULT.json"
    if time.time()+65>=stop_utc and decision_path.is_file():
        prior=json.loads(decision_path.read_text(encoding="utf8"))
        if Path(prior["selected"]).resolve()!=args.model.resolve() or sha(args.model/"continued-training.json")!=prior["selected_receipt_sha256"]:
            raise ValueError("Time-budget fallback is bound to the selected full model")
        metrics=prior["averaged"] if prior["additional_full_node_update_selected"] else prior["workstation"]
        result={"complete":True,"initial":str(args.model.resolve()),"initial_receipt_sha256":prior["selected_receipt_sha256"],
                "selected_adapter":None,"selected_sha256":None,"starting_dev":metrics,"selected_dev":metrics,
                "steps":0,"input_tokens":0,"supervised_tokens":0,"requested_steps":args.steps,
                "stopped_at_evaluation_reserve":True,"reason":"Final verification time reserve reached before a meaningful extra pass"}
        save(args.out/"RESULT.json",result);print(json.dumps(result),flush=True);return
    import torch
    from torch.nn import functional as F
    from torch.utils.checkpoint import checkpoint
    from safetensors.torch import save_file
    from transformers import PreTrainedTokenizerFast
    from orrery.modeling_orrery import OrreryForCausalLM,set_attention_backend
    from orrery.posttrain_code import collate_examples,configure_chat_tokenizer
    from orrery.posttrain_preferences import _head_logprob
    from orrery.sparse_lowrank import LowRankDownProjection
    sft=ROUND/"quality/admitted/train.jsonl";new=HERE/"corpus/train.jsonl"
    if sha(new)!=json.loads((HERE/"corpus/RESULT.json").read_text())["train_sha256"]:raise ValueError("Paired sources changed")
    tok=configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(args.model,local_files_only=True),True)
    paired=defaultdict(list)
    for r in examples(new,tok):paired[r["family"]].append(r)
    triples=[v for v in paired.values() if len(v)==3]
    known=examples(sft,tok);qa=[r for r in known if r["kind"] not in ("code","working")]
    coding=[r for r in known if r["kind"] in ("code","working")]
    torch.manual_seed(110911);torch.set_num_threads(2);rng=random.Random(110911)
    net=OrreryForCausalLM.from_pretrained(args.model,dtype=torch.float32,local_files_only=True).to("cuda")
    net.tie_weights();net.requires_grad_(False);set_attention_backend(net,"cudnn")
    for name,layer in list(net.named_modules()):
        if name.startswith("model.trunk.") and name.rsplit(".",1)[-1] in ("q_proj","v_proj","o_proj","down_proj") and isinstance(layer,torch.nn.Linear):
            owner,leaf=name.rsplit(".",1);setattr(net.get_submodule(owner),leaf,LowRankDownProjection(layer,16))
    params={n:p for n,p in net.named_parameters() if p.requires_grad}
    if len(params)!=160:raise ValueError("Adapter scope mismatch")
    net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    dev=module("wide_refinement_assessment",ROUND/"growth/assess.py")
    paired_dev=module("paired_refinement_assessment",HERE/"paired_eval.py")
    actor=dev.actor_for(net,tok,"cuda")
    selection_path=ROUND/"device-comparison/RESULT.json"
    cached=False
    if selection_path.is_file():
        selected=json.loads(selection_path.read_text(encoding="utf8"))
        file=selection_path.parent/selected.get("chosen_dev_file","absent")
        if (Path(selected["selected"]).resolve()==args.model.resolve() and sha(args.model/"continued-training.json")==selected["selected_receipt_sha256"]
                and file.is_file() and sha(file)==selected.get("chosen_dev_sha256")):
            # New LoRA output factors are all zero at setup, so this is the very same pre-training model.
            if any(torch.count_nonzero(value).item() for name,value in params.items() if name.endswith("lora_B")):
                raise ValueError("Cached baseline requires a zero initial adapter change")
            baseline=json.loads(file.read_text(encoding="utf8"));cached=True
    if not cached:baseline=summary(actor,dev,paired_dev)
    save(args.out/"before.json",baseline)
    baseline_counts=baseline["metrics"];best_counts=baseline_counts;selected=None
    opt=torch.optim.AdamW(params.values(),lr=.00005,weight_decay=0.,fused=True)
    def loss(rows):
        batch=collate_examples(rows,tok.pad_token_id,torch.device("cuda"),causal_right_padding=True)
        with torch.autocast("cuda",dtype=torch.bfloat16,cache_enabled=False):
            hidden=net.model(input_ids=batch["input_ids"],attention_mask=batch.get("attention_mask"),use_cache=False).last_hidden_state
            values=[];cap=net.config.logit_softcap
            for i,row in enumerate(rows):
                first=row["answer_start"];end=len(row["input_ids"])
                states=hidden[i,first-1:end-1];targets=batch["input_ids"][i,first:end]
                total=states.new_zeros((),dtype=torch.float32)
                for pos in range(0,len(targets),64):
                    total=total-checkpoint(_head_logprob,states[pos:pos+64],net.lm_head.weight,targets[pos:pos+64],cap,use_reentrant=False)
                score=total/len(targets)
                for pos,good,bad,kind in row["comparisons"]:
                    logits=F.linear(hidden[i,pos],net.lm_head.weight[[good,bad]])
                    logits=(cap*torch.tanh(logits/cap)).float()
                    score=score+(.20 if kind=="payload" else .12)*F.softplus(1+logits[1]-logits[0])
                values.append(score)
        return torch.stack(values).mean()
    if time.time()+40>=stop_utc:
        result={"complete":True,"initial":str(args.model.resolve()),"initial_receipt_sha256":sha(args.model/"continued-training.json"),
                "selected_adapter":None,"selected_sha256":None,"starting_dev":baseline_counts,"selected_dev":baseline_counts,
                "steps":0,"input_tokens":0,"supervised_tokens":0,"requested_steps":args.steps,
                "stopped_at_evaluation_reserve":True,"reason":"Insufficient optimizer window ahead of required final verification"}
        save(args.out/"RESULT.json",result);print(json.dumps(result),flush=True);return
    checkpoints={max(16,args.steps//2),args.steps};seen=Counter();tokens=labels=0;log=[];started=time.monotonic()
    for step in range(1,args.steps+1):
        net.train();group=rng.choices(["paired","qa","code"],weights=[38,44,18])[0]
        if group=="paired":
            group_rows=list(rng.choice(triples));rng.shuffle(group_rows)
        else:
            pool=qa if group=="qa" else coding
            group_rows=[rng.choice(pool) for _ in range(3)]
        while len(group_rows)>1 and max(len(r["input_ids"]) for r in group_rows)*len(group_rows)>3040:group_rows.pop()
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"]=.00005*min(1.,step/12)*(.25+.75*(1+math.cos(math.pi*step/args.steps))/2)
        value=loss(group_rows);value.backward()
        torch.nn.utils.clip_grad_norm_(list(params.values()),1.,error_if_nonfinite=True)
        opt.step()
        tokens+=sum(len(r["input_ids"]) for r in group_rows);labels+=sum(r["target_tokens"] for r in group_rows)
        seen[group]+=len(group_rows)
        if step==1 or step%64==0:print(json.dumps({"step":step,"loss":float(value.detach()),"input":tokens}),flush=True)
        expired=time.monotonic()-started>=args.minutes*60 or time.time()>=stop_utc
        if step in checkpoints or expired:
            target=args.out/f"step-{step}-rank16.safetensors"
            save_file({n:p.detach().cpu().contiguous() for n,p in params.items()},str(target),metadata={"format":"pt"})
            checked=summary(actor,dev,paired_dev);m=checked["metrics"]
            save(args.out/f"development-{step}.json",checked)
            better=all(m[k]>=baseline_counts[k] for k in m) and any(m[k]>baseline_counts[k] for k in m)
            if better and (selected is None or sum(m.values())>sum(best_counts.values())):
                selected=target;best_counts=m
            log.append({"step":step,"metrics":m,"adapter_sha256":sha(target),"pareto_improvement":better})
            print(json.dumps(log[-1]),flush=True)
            if time.time()+45>=stop_utc or time.monotonic()-started>=args.minutes*60:break
        if expired:break
    result={"complete":True,"initial":str(args.model.resolve()),"initial_receipt_sha256":sha(args.model/"continued-training.json"),
            "selected_adapter":str(selected.resolve()) if selected else None,"selected_sha256":sha(selected) if selected else None,
            "starting_dev":baseline_counts,"selected_dev":best_counts,"checkpoints":log,"steps":step,"input_tokens":tokens,
            "supervised_tokens":labels,"samples":dict(seen),"paired_train_families_with_all_three_examples":len(triples),
            "trainable_parameters":sum(p.numel() for p in params.values()),"seconds":time.monotonic()-started,"reused_identical_baseline":cached,
            "requested_steps":args.steps,"stopped_at_evaluation_reserve":step<args.steps and time.time()+45>=stop_utc,
            "selection":"Only accept a strict Pareto improvement over initial across all eight development counts",
            "new_training_source_sha256":sha(new),"replay_sha256":sha(sft),"gpu":torch.cuda.get_device_name()}
    save(args.out/"RESULT.json",result);print(json.dumps(result),flush=True)


if __name__=="__main__":main()
