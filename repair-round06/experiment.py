"""Train a small preference adapter and generate a four-proposal repair pool."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from datetime import datetime, timezone

import torch
from safetensors.torch import load_file, save_file
from transformers import PreTrainedTokenizerFast

EXPECTED = "45a30f84a1ca9146c81aa566f9f41b0435487a283234157b8b8c5ddc51646d84"
SEED = 606117


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")


def records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def setup_adapter(model):
    from orrery.sparse_lowrank import LowRankDownProjection
    model.requires_grad_(False)
    targets = [(n,m) for n,m in model.named_modules() if n.startswith("model.trunk.")
               and n.rsplit(".",1)[-1] in {"q_proj","v_proj","o_proj","down_proj"}
               and isinstance(m, torch.nn.Linear)]
    if len(targets) != 80:
        raise RuntimeError(f"Expected 80 dense projections, found {len(targets)}")
    for name, layer in targets:
        owner, leaf = name.rsplit(".",1)
        setattr(model.get_submodule(owner), leaf, LowRankDownProjection(layer,8))
    return {n:p for n,p in model.named_parameters() if p.requires_grad}


def apply_adapter(model, path):
    info=json.loads((path.parent/"training.json").read_text())
    if info["parent_sha256"]!=EXPECTED or digest(path)!=info["adapter_sha256"]:
        raise ValueError("Adapter identity mismatch")
    params=setup_adapter(model)
    weights=load_file(str(path))
    if weights.keys()!=params.keys():
        raise ValueError("Adapter parameters differ")
    with torch.no_grad():
        for name,p in params.items():
            if p.shape!=weights[name].shape:raise ValueError(name)
            p.copy_(weights[name])


def train(model, tok, args):
    from orrery.posttrain_code import encode_conversation, collate_examples
    from orrery.posttrain_preferences import sequence_logprobs, preference_loss
    device = torch.device("cuda")
    def encode(path):
        result=[]
        for r in records(path):
            pair={k:encode_conversation(tok,r["messages"],r[k],2048,tool_mode=True) for k in ("chosen","rejected")}
            if any(v is None for v in pair.values()):raise ValueError("Oversize preference "+r["id"])
            result.append({**pair,"family":r["family"],"id":r["id"]})
        return result
    tr, dev=encode(args.train),encode(args.dev)
    assert tr and dev and not {r["family"] for r in tr}&{r["family"] for r in dev}
    def score(rows):
        inputs=[r[k] for r in rows for k in ("chosen","rejected")]
        batch=collate_examples(inputs,tok.pad_token_id,device,causal_right_padding=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            scores=sequence_logprobs(model,batch,128).reshape(-1,2)
        return scores
    def loss(rows):
        s=score(rows)
        ref=torch.tensor([r["ref"] for r in rows],device=device)
        lengths=torch.tensor([r["chosen"]["target_tokens"] for r in rows],device=device)
        pref,margin=preference_loss(s[:,0],s[:,1],ref[:,0],ref[:,1],0.1)
        nll=-s[:,0]/lengths
        return pref+0.2*nll,pref,nll,margin,s[:,0]-s[:,1]
    @torch.no_grad()
    def evaluate():
        model.eval()
        totals=[torch.cat(items).mean().item() for items in zip(
            *(tuple(v.detach().cpu() for v in loss(dev[i:i+2])) for i in range(0,len(dev),2)))]
        return dict(zip(("objective","dpo","chosen_nll","relative_margin","raw_logprob_margin"),totals))
    model.eval().requires_grad_(False)
    with torch.no_grad():
        for split in (tr,dev):
            for i in range(0,len(split),2):
                batch=split[i:i+2]
                for row,ref in zip(batch,score(batch).cpu().tolist()):
                    row["ref"]=ref
    torch.manual_seed(SEED)
    params=setup_adapter(model)
    opt=torch.optim.AdamW(params.values(),lr=.00012,weight_decay=0.,fused=True)
    rng=random.Random(SEED)
    order=[]
    def next_row():
        if not order:
            order.extend(range(len(tr)));rng.shuffle(order)
        return tr[order.pop()]
    baseline=evaluate()
    assert abs(baseline["dpo"]-math.log(2))<.015, baseline
    print("REFERENCE", len(tr),len(dev),baseline,flush=True)
    results=[];best=float("inf");best_state=None;best_step=None
    tic=time.perf_counter()
    for step in range(1,97):
        model.train()
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"]=.00012*min(1.,step/8)
        objective=loss([next_row(),next_row()])[0].mean()
        objective.backward()
        norm=torch.nn.utils.clip_grad_norm_(params.values(),1.0,error_if_nonfinite=True)
        if not math.isfinite(objective.item()):raise ValueError("Nonfinite preference loss")
        opt.step()
        if step%12==0:
            print("STEP",step,round(objective.item(),4),round(norm.item(),3),round(time.perf_counter()-tic,1),flush=True)
        if step%24==0:
            val=evaluate();results.append({"step":step,**val});print("DEV",results[-1],flush=True)
            if val["objective"]<best:
                best=val["objective"];best_step=step
                best_state={n:p.detach().cpu().contiguous().clone() for n,p in params.items()}
    path=args.out/"repair-adapter.safetensors"
    save_file(best_state,str(path))
    receipt={"completed":True,"parent_sha256":EXPECTED,"adapter_sha256":digest(path),"base_parameters":537997312,
        "trainable_parameters":sum(p.numel() for p in params.values()),"pairs":{"train":len(tr),"dev":len(dev)},
        "data_sha256":{"train":digest(args.train),"dev":digest(args.dev)},"selected_step":best_step,"baseline_dev":baseline,
        "checkpoints":results,"total_steps":96,"seconds_for_updates_and_validation":time.perf_counter()-tic,
        "peak_allocated_bytes":torch.cuda.max_memory_allocated(),"gpu":torch.cuda.get_device_name(0),"torch":str(torch.__version__)}
    save(args.out/"training.json",receipt)
    print("TRAINED",best_step,receipt["trainable_parameters"],receipt["adapter_sha256"],flush=True)


@torch.inference_mode()
def generate(model,tok,args):
    from orrery.posttrain_code import conversation_token_ids
    if args.adapter:apply_adapter(model,args.adapter)
    model.eval()
    rows=json.loads(args.public.read_text(encoding="utf8"))
    if args.limit:
        rows=rows[:args.limit]
    stops=[tok.eos_token_id,tok.convert_tokens_to_ids("<|im_end|>")]
    start=utc();tic=time.perf_counter()
    for i,r in enumerate(rows):
        prefix=conversation_token_ids(tok,r["messages"],True)
        assert len(prefix)+160<=model.config.max_position_embeddings
        start_utc=utc();begin=time.perf_counter();candidates=[]
        for n,seed,stochastic in ((1,50291+7*i,False),(args.samples,args.seed+7*i,True)):
            torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
            ids=torch.tensor([prefix]*n,device="cuda")
            cfg={"temperature":.8,"top_p":.95} if stochastic else {}
            with torch.autocast("cuda",dtype=torch.bfloat16):
                result=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=stochastic,
                    max_new_tokens=160,use_cache=True,eos_token_id=stops,pad_token_id=tok.pad_token_id,**cfg)
            for raw in result[:,len(prefix):].cpu().tolist():
                end=next((j+1 for j,t in enumerate(raw) if t in stops),len(raw))
                seq=raw[:end]
                candidates.append({"text":tok.decode(seq,skip_special_tokens=True).strip(),"tokens":len(seq)})
        row={"id":r["id"],"family":r["family"],"start_utc":start_utc,"end_utc":utc(),"seconds":time.perf_counter()-begin,
             "prompt_token_sha256":hashlib.sha256(json.dumps(prefix).encode()).hexdigest(),"candidates":candidates}
        with (args.out/"candidates.jsonl").open("a",encoding="utf8") as f:
            f.write(json.dumps(row,ensure_ascii=False)+"\n")
        if (i+1)%5==0:print("GENERATED",i+1,len(rows),round(time.perf_counter()-tic,1),flush=True)
    receipt={"complete":True,"tasks":len(rows),"seconds":time.perf_counter()-tic,"start_utc":start,"end_utc":utc(),
        "public_sha256":digest(args.public),"candidates_sha256":digest(args.out/"candidates.jsonl"),"parent_sha256":EXPECTED,
        "adapter_sha256":digest(args.adapter) if args.adapter else None,"sampling_seed":args.seed,"samples":args.samples,
        "peak_allocated_bytes":torch.cuda.max_memory_allocated(),"gpu":torch.cuda.get_device_name(0)}
    save(args.out/"generation.json",receipt)
    print("COMPLETE",receipt,flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["train","generate"])
    for name in ("source","model","out","train","dev","public","adapter"):
        p.add_argument("--"+name,type=Path,required=name in ("source","model","out"))
    p.add_argument("--seed",type=int,default=90291)
    p.add_argument("--samples",type=int,choices=(1,3),default=3)
    p.add_argument("--limit",type=int,default=0)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    if digest(args.model/"model.safetensors")!=EXPECTED:raise ValueError("Parent weights differ")
    os.environ.update(HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false",HF_HUB_DISABLE_PROGRESS_BARS="1")
    sys.path.insert(0,str(args.source.resolve()))
    from orrery.modeling_orrery import OrreryForCausalLM,set_attention_backend
    from orrery.posttrain_code import configure_chat_tokenizer
    torch.set_num_threads(2)
    tok=configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(args.model,local_files_only=True),True)
    model=OrreryForCausalLM.from_pretrained(args.model,local_files_only=True,dtype=torch.float32).to("cuda")
    model.tie_weights();set_attention_backend(model,"cudnn")
    if args.mode=="train":train(model,tok,args)
    else:generate(model,tok,args)


if __name__=="__main__":
    main()
