"""Full-parameter continued training of the physical dense 1B checkpoint on the workstation RTX."""
import argparse
from collections import Counter, defaultdict
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile
import time

os.environ.update(OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",TOKENIZERS_PARALLELISM="false",HF_HUB_OFFLINE="1")
import numpy as np
import torch
from safetensors import safe_open
from safetensors.numpy import save_file
from transformers import PreTrainedTokenizerFast
import importlib.util

HERE=Path(__file__).resolve().parent
WORK=HERE.parents[1]
sys.path.insert(0,str(WORK/"compute-publication05/checkout"))
from orrery.modeling_orrery import OrreryForCausalLM,set_attention_backend
from orrery.posttrain_code import collate_examples,configure_chat_tokenizer
from orrery.posttrain_preferences import sequence_logprobs

def read(path):
    return json.loads(path.read_text(encoding="utf8"))

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def save(path,value):
    path.write_text(json.dumps(value,indent=2)+"\n",encoding="utf8")

def pools(path):
    result=defaultdict(list)
    with path.open(encoding="utf8") as src:
        for line in src:
            row=json.loads(line)
            result[row["group"]].append(row)
    return result


@torch.no_grad()
def compare_without_peer_update(net, directory, evaluate):
    growth = read(directory/"growth.json")
    if not growth["partial_updates"]:
        return None
    parameters = dict(net.named_parameters())
    saved = []
    try:
        for origin in reversed(growth["partial_updates"]):
            receipt = Path(origin["receipt"])
            spec = read(receipt)
            if sha(receipt) != origin["receipt_sha256"] or sha(receipt.parent/spec["file"]) != spec["sha256"]:
                raise ValueError("Peer update provenance changed")
            with safe_open(str(receipt.parent/spec["file"]), framework="pt") as weights:
                for name, coords in spec["branches"].items():
                    parameter = parameters[name+".weight"]
                    start, stop = coords["start"], coords["stop"]
                    part = parameter[:,start:stop] if coords["axis"]=="input" else parameter[start:stop]
                    saved.append((part,part.cpu().clone()))
                    delta = weights.get_tensor(name+".lora_B") @ weights.get_tensor(name+".lora_A")
                    part.sub_(delta.to(part.device))
        return evaluate()
    finally:
        for region, original in reversed(saved):
            region.copy_(original)


def checkpoint(net, initial, destination, step, report):
    """Write HF shards and measure actual changed weights against the input at the same locations."""
    index=read(initial/"model.safetensors.index.json")
    mapping=index["weight_map"]
    groups=defaultdict(list)
    for name,shard in mapping.items():
        groups[shard].append(name)
    params=dict(net.named_parameters())
    if set(mapping)!=set(params):
        raise ValueError("Unaccounted tied or unshared weights during save")
    stats=Counter()
    max_clone_diff=0.0
    hashes={}
    with tempfile.TemporaryDirectory(dir=destination.parent,prefix=".orrery-full-save-") as tmp:
        pending=Path(tmp)/"checkpoint"
        pending.mkdir()
        for shard,names in groups.items():
            state={}
            with safe_open(str(initial/shard),framework="np") as source:
                for name in names:
                    current=params[name].detach().float().cpu().numpy()
                    before=source.get_tensor(name)
                    if current.shape!=before.shape or not np.isfinite(current).all():
                        raise ValueError("Invalid trained weight: "+name)
                    changed=int(np.count_nonzero(current!=before))
                    stats["parameters_changed"]+=changed
                    stats["tensors_changed"]+=int(changed>0)
                    stats["parameters_compared"]+=int(current.size)
                    if name.endswith((".ffn.ffn.gate_proj.weight",".ffn.ffn.up_proj.weight")):
                        for offset,length in ((4096,4096),(8192,1024)):
                            difference=current[offset:offset+length]-current[:length]
                            stats["new_input_weights_distinct_from_original_copy"]+=int(np.count_nonzero(difference))
                            max_clone_diff=max(max_clone_diff,float(np.max(np.abs(difference))))
                    state[name]=current
            save_file(state,str(pending/shard),metadata={"format":"pt"})
            hashes[shard]=sha(pending/shard)
            del state
        for name in ("config.json","model.safetensors.index.json","configuration_orrery.py","modeling_orrery.py",
                     "generation_config.json","tokenizer_config.json","tokenizer.json","chat_template.jinja","LICENSE","growth.json"):
            shutil.copyfile(initial/name,pending/name)
        receipt={"step":step,"initial_checkpoint":str(initial.resolve()),"initial_growth_sha256":sha(initial/"growth.json"),
                 "shards":hashes,**stats,"max_divergence_from_duplicate_input_weight":max_clone_diff,
                 "dev":report,"optimizer":"Adafactor full-model, FP32 weights and gradients, BF16 autocast"}
        if stats["parameters_compared"]!=1009856512 or stats["parameters_changed"]==0:
            raise ValueError("Full-model output failed accounting")
        save(pending/"continued-training.json",receipt)
        pending.rename(destination)
    return {k:v for k,v in receipt.items() if k!="shards"}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--steps",type=int,default=512)
    parser.add_argument("--lr",type=float,default=.00035)
    parser.add_argument("--token-cap",type=int,default=1152)
    parser.add_argument("--minutes",type=float,default=30)
    parser.add_argument("--preferences",type=Path)
    parser.add_argument("--resume",type=Path)
    args=parser.parse_args()
    if not 16<=args.steps<=1536 or not 256<=args.token_cap<=3072 or not 0<args.lr<=.002 or not 1<=args.minutes<=55:
        raise ValueError("Training bounds exceeded")
    args.out.mkdir(parents=True,exist_ok=bool(args.resume))
    manifest=read(args.data/"manifest.json")
    for split in ("train","dev"):
        if sha(args.data/(split+".jsonl"))!=manifest[split]["file_sha256"]:
            raise ValueError("The sealed tokenized mix changed")
    train,dev=pools(args.data/"train.jsonl"),pools(args.data/"dev.jsonl")
    train={k:[r for r in v if len(r["input_ids"])<=args.token_cap] for k,v in train.items()}
    preference_sha=None
    preference_dev=[]
    if args.preferences:
        evidence=read(args.preferences/"RESULT.json")
        path=args.preferences/"pairs.jsonl"
        preference_sha=sha(path)
        if preference_sha!=evidence["pair_sha256"] or not evidence["only_training_inputs"]:
            raise ValueError("Unexpected preference evidence")
        with path.open(encoding="utf8") as stream:
            preference_rows=[json.loads(line) for line in stream]
        useful=[r for r in preference_rows if len(r["input_ids"])<=args.token_cap]
        preference_dev=useful[::5]
        train["preference"]=[r for i,r in enumerate(useful) if i%5]
        if not train["preference"] or not preference_dev:
            raise ValueError("Missing training or calibration preferences")
    rng=random.Random(111207)
    torch.manual_seed(111207)
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    device="cuda"
    net=OrreryForCausalLM.from_pretrained(args.resume or args.model,dtype=torch.float32,local_files_only=True).to(device)
    net.tie_weights()
    set_attention_backend(net,"cudnn")
    net.requires_grad_(True)
    net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    count=sum(p.numel() for p in net.parameters() if p.requires_grad)
    if count!=1009856512:
        raise ValueError(f"Expected a physical dense 1B model, got {count}")
    optimizer=torch.optim.Adafactor(net.parameters(),lr=args.lr,foreach=False,weight_decay=0.)
    def batch_loss(rows):
        batch=collate_examples(rows,net.config.pad_token_id,torch.device(device),causal_right_padding=True)
        with torch.autocast("cuda",dtype=torch.bfloat16,cache_enabled=False):
            scores=sequence_logprobs(net,batch,64)
        return -scores.sum()/sum(r["target_tokens"] for r in rows)
    def margin(row):
        ids=torch.tensor([row["input_ids"]],device=device)
        with torch.autocast("cuda",dtype=torch.bfloat16,cache_enabled=False):
            h=net.model(input_ids=ids,use_cache=False,return_dict=True).last_hidden_state[0,-1]
            weight=net.lm_head.weight[[row["good"],row["bad"]]]
            scores=torch.nn.functional.linear(h,weight)
            cap=net.config.logit_softcap
            scores=cap*torch.tanh(scores/cap)
        return scores[0].float()-scores[1].float()
    @torch.no_grad()
    def evaluate():
        net.eval()
        scores={}
        for group in ("qa","code","python"):
            subset=dev[group][:16]
            individual=[float(batch_loss([r])) for r in subset]
            scores[group]=sum(individual)/len(individual)
        if preference_dev:
            margins=[float(margin(r)) for r in preference_dev]
            scores["preference_dev_correct"]=sum(x>0 for x in margins)
            scores["preference_dev_cases"]=len(margins)
        return scores
    resumed=None
    if args.resume:
        original=read(args.out/"protocol.json")
        resumed=torch.load(args.resume/"optimizer-state.pt",weights_only=True,map_location="cpu")
        if (resumed["initial_growth_sha256"]!=sha(args.model/"growth.json") or
                resumed["data_manifest_sha256"]!=sha(args.data/"manifest.json") or
                resumed["scheduled_steps"]!=args.steps or original["lr"]!=args.lr or original["token_cap"]!=args.token_cap or
                original["preference_sha256"]!=preference_sha or resumed["model_shards"]!=read(args.resume/"continued-training.json")["shards"]):
            raise ValueError("Recovery state does not match the original experiment")
        for filename, expected in resumed["model_shards"].items():
            if sha(args.resume/filename)!=expected:raise ValueError("Recovery checkpoint shard changed")
        optimizer.load_state_dict(resumed["optimizer"])
        rng.setstate(resumed["rng"]);torch.set_rng_state(resumed["torch_rng"]);torch.cuda.set_rng_state(resumed["cuda_rng"])
        baseline=original["dev"];no_peer=original["dev_without_peer_delta"]
    else:
        baseline=evaluate()
        no_peer=compare_without_peer_update(net,args.model,evaluate)
    assessments=importlib.util.spec_from_file_location("dense_development_evaluation",HERE/"assess.py")
    assess=importlib.util.module_from_spec(assessments);assessments.loader.exec_module(assess)
    tokenizer=configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(args.model,local_files_only=True),True)
    actor=assess.actor_for(net,tokenizer,device)
    baseline_behavior=read(args.out/"before-development.json") if resumed else assess.balanced_development(actor)
    if not resumed:save(args.out/"before-development.json",baseline_behavior)
    torch.cuda.reset_peak_memory_stats()
    seen=Counter()
    started=time.monotonic()
    grads={}
    log=[]
    best=1.
    chosen=None
    total_input=total_target=total_padded=0
    checkpoints=sorted({s for s in (96,384,args.steps) if s<=args.steps})
    initial_identity=sha(args.model/"growth.json")
    mixture={"qa":37,"code":38,"python":23,"experience":2}
    if preference_sha:
        mixture={"qa":36,"code":35,"python":19,"experience":2,"preference":8}
    if not resumed:save(args.out/"protocol.json",{"base_growth_sha256":initial_identity,"trainable":count,"lr":args.lr,
         "steps":args.steps,"dev":baseline,"dev_without_peer_delta":no_peer,"checkpoints":checkpoints,"seed":111207,
         "mixture_percent":mixture,"token_cap":args.token_cap,"preference_sha256":preference_sha,
         "selection":"Prioritize completed working controls, then the weaker of grounded QA and executed repairs, their sum, missing/direct questions, then weighted relative validation NLL. No final-set selection.",
         "baseline_behavior":baseline_behavior["metrics"]})
    best_trained=math.inf
    best_key=None
    losses=[]
    training_seconds=0.
    stop_reason="step_budget"
    first_step=1
    if resumed:
        first_step=resumed["step"]+1;total_input=resumed["input_tokens"];total_target=resumed["target_tokens"]
        seen=Counter(resumed["sample_counts"])
        previous=read(args.out/"progress.json");log=[r for r in previous if r["step"]<first_step]
        if not (args.out/"first-attempt-progress.json").exists():save(args.out/"first-attempt-progress.json",previous)
        best_trained=log[-1]["weighted_relative_nll"];best_key=assess.selection_key(log[-1]["behavior"],best_trained)
        chosen=args.resume
        save(args.out/"recovery.json",{"resumed_from":str(args.resume.resolve()),"step":resumed["step"],
             "optimizer_sha256":sha(args.resume/"optimizer-state.pt"),"first_attempt_reached":previous[-1]["step"],
             "reason":"WASI worker startup timed out during terminal evaluation; training trajectory replayed from saved optimizer/RNG state"})
    for step in range(first_step,args.steps+1):
        step_start=time.monotonic()
        net.train()
        group=rng.choices(list(mixture),weights=list(mixture.values()))[0]
        rows=[rng.choice(train[group])]
        for _ in range(0 if group=="preference" else 3):
            candidate=rng.choice(train[group])
            width=max(len(r["input_ids"]) for r in rows+[candidate])
            if (len(rows)+1)*math.ceil(width/8)*8>args.token_cap:
                break
            rows.append(candidate)
        optimizer.zero_grad(set_to_none=True)
        factor=min(1.,step/16)*(.15+.85*(1+math.cos(math.pi*(step-1)/args.steps))/2)
        optimizer.param_groups[0]["lr"]=args.lr*factor
        loss=torch.nn.functional.softplus(1-margin(rows[0])) if group=="preference" else batch_loss(rows)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.0,foreach=False,error_if_nonfinite=True)
        if step==first_step:
            grads={"parameters_with_grad":sum(p.numel() for p in net.parameters() if p.grad is not None),
                   "tensors_with_grad":sum(p.grad is not None for p in net.parameters()),
                   "trainable_parameters":count}
        optimizer.step()
        losses.append(float(loss.detach()))
        training_seconds+=time.monotonic()-step_start
        seen[group]+=len(rows)
        total_input+=sum(len(r["input_ids"]) for r in rows)
        total_target+=sum(r.get("target_tokens",0) for r in rows)
        total_padded+=len(rows)*math.ceil(max(len(r["input_ids"]) for r in rows)/8)*8
        expired=time.monotonic()-started>=args.minutes*60
        if step==1 or step%32==0 or step in checkpoints or expired:
            entry={"step":step,"mean_train_loss":sum(losses)/len(losses),"gradient_norm":float(norm),
                   "input_tokens":total_input,"target_tokens":total_target,"seconds":time.monotonic()-started,
                   "allocated_peak_gib":torch.cuda.max_memory_allocated()/1024**3}
            log.append(entry);losses=[]
            print(json.dumps(entry),flush=True)
            save(args.out/"progress.json",log)
        if step in checkpoints or expired:
            optimizer.zero_grad(set_to_none=True)
            metrics=evaluate()
            relative=sum(w*metrics[k]/baseline[k] for k,w in (("qa",.45),("code",.40),("python",.15)))
            entry.update(dev=metrics,weighted_relative_nll=relative)
            path=args.out/f"step-{step:04d}"
            saved_before_eval=step==args.steps or expired
            if saved_before_eval:
                entry["export"]=checkpoint(net,args.model,path,step,metrics)
                torch.save({"model_shards":read(path/"continued-training.json")["shards"],
                    "optimizer":optimizer.state_dict(),"step":step,"scheduled_steps":args.steps,
                    "rng":rng.getstate(),"torch_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state(),
                    "data_manifest_sha256":sha(args.data/"manifest.json"),"initial_growth_sha256":initial_identity,
                    "input_tokens":total_input,"target_tokens":total_target,"sample_counts":dict(seen)},path/"optimizer-state.pt")
                save(args.out/"progress.json",log)
            behavior=assess.balanced_development(actor)
            save(args.out/f"development-{step:04d}.json",behavior)
            key=assess.selection_key(behavior["metrics"],relative)
            entry["behavior"]=behavior["metrics"]
            print(json.dumps({"step":step,"dev":metrics,"behavior":behavior["metrics"],"weighted_relative_nll":relative}),flush=True)
            if best_key is None or key>best_key:
                if not saved_before_eval:entry["export"]=checkpoint(net,args.model,path,step,metrics)
                state={"model_shards":read(path/"continued-training.json")["shards"],
                       "optimizer":optimizer.state_dict(),"step":step,"scheduled_steps":args.steps,
                       "rng":rng.getstate(),"torch_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state(),
                       "data_manifest_sha256":sha(args.data/"manifest.json"),"initial_growth_sha256":initial_identity,
                       "input_tokens":total_input,"target_tokens":total_target,"sample_counts":dict(seen)}
                if not saved_before_eval:torch.save(state,path/"optimizer-state.pt")
                chosen=path
                best_key=key
                best_trained=relative
            save(args.out/"progress.json",log)
        if expired:
            stop_reason="elapsed_training_budget"
            break
    elapsed=time.monotonic()-started
    result={"complete":True,"chosen":str(chosen.resolve()),"baseline_dev":baseline,"weighted_relative_nll":best_trained,
            "improved_over_initial_weighted_nll":best_trained<best,"device":torch.cuda.get_device_name(),
            "trainable_parameters":count,**grads,"input_tokens":total_input,"target_tokens":total_target,
            "padded_tokens":None if resumed else total_padded,"segment_padded_tokens":total_padded,"first_step_of_timed_segment":first_step,
            "total_steps":step,"scheduled_steps":args.steps,"stop_reason":stop_reason,
            "samples_by_group":dict(seen),"optimizer_seconds":training_seconds,
            "input_tokens_per_optimizer_second":(total_input-(resumed["input_tokens"] if resumed else 0))/training_seconds,
            "verified_pairwise_updates":seen["preference"],"preference_sha256":preference_sha,
            "initial_dev_without_peer_delta":no_peer,
            "elapsed_seconds_including_dev_and_save":elapsed,"end_to_end_input_tokens_per_second":(total_input-(resumed["input_tokens"] if resumed else 0))/elapsed,
            "peak_allocated_bytes":torch.cuda.max_memory_allocated(),"peak_reserved_bytes":torch.cuda.max_memory_reserved(),
            "data_manifest_sha256":sha(args.data/"manifest.json"),"precision":"FP32 optimizer parameters, BF16 matmul"}
    save(args.out/"RESULT.json",result)
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    main()
