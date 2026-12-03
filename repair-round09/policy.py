"""Train addressed repairs and decode either free or externally proposed source locations."""
import argparse
from array import array
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import torch
from safetensors.torch import save_file
from transformers import PreTrainedTokenizerFast
from pointer import apply, messages, native, splice, static_order, target_string

HERE=Path(__file__).resolve().parent
THREAD=HERE.parent
SEED=909173

def read(path):
    return json.loads(path.read_text(encoding="utf8"))
def jsonl(path):
    with path.open(encoding="utf8") as f:
        for line in f:
            if line.strip():yield json.loads(line)
def write(path,data):
    with path.open("x",encoding="utf8") as f:
        json.dump(data,f,indent=2);f.write("\n")
def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["train","generate"])
    for name in ("source","model","initial","out","train","dev","public","locations"):
        p.add_argument("--"+name,type=Path,required=name in ("source","model","initial","out"))
    p.add_argument("--extra-train",type=Path,action="append",default=[])
    p.add_argument("--steps",type=int,default=1152);p.add_argument("--save-at",type=int,nargs="+",default=[384,1152])
    p.add_argument("--prior-steps",type=int,default=0)
    p.add_argument("--explicit-focus",action="store_true")
    p.add_argument("--route",choices=["joint","static","learned"],default="joint")
    p.add_argument("--limit",type=int,default=0)
    args=p.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false",HF_HUB_DISABLE_PROGRESS_BARS="1")
    sys.path.insert(0,str(args.source.resolve()))
    from orrery.modeling_orrery import OrreryForCausalLM,set_attention_backend
    from orrery.posttrain_code import configure_chat_tokenizer,encode_conversation,conversation_token_ids,collate_examples
    from orrery.posttrain_preferences import sequence_logprobs
    from orrery.tool_protocol import wire
    spec=importlib.util.spec_from_file_location("r6",THREAD/"repair-round06/experiment.py")
    prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
    args.out.mkdir(parents=True,exist_ok=False)
    if sha(args.model/"model.safetensors")!=prev.EXPECTED:raise ValueError("Wrong parent")
    tok=configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(args.model,local_files_only=True),True)
    torch.set_num_threads(2);torch.manual_seed(SEED);device=torch.device("cuda")
    model=OrreryForCausalLM.from_pretrained(args.model,dtype=torch.float32,local_files_only=True).to(device)
    model.tie_weights();set_attention_backend(model,"cudnn");prev.apply_adapter(model,args.initial)
    params={n:x for n,x in model.named_parameters() if x.requires_grad}
    assert sum(x.numel() for x in params.values())==2170880

    if args.mode=="generate":
        rows=read(args.public); ranks={r["id"]:r for r in jsonl(args.locations)} if args.locations else {}
        if args.route=="learned" and set(ranks)!={r["id"] for r in rows}:raise ValueError("Wrong locator coverage")
        if args.route=="learned" and {r.get("input_sha256") for r in ranks.values()}!={sha(args.public)}:
            raise ValueError("Location receipt belongs to another public file")
        if args.limit:rows=rows[:args.limit]
        stops=[tok.eos_token_id,tok.convert_tokens_to_ids("<|im_end|>")]
        @torch.inference_mode()
        def decode(row,prefixes,sample,seed,hints=None):
            use_focus=read(args.initial.parent/"training.json").get("explicit_focus",False)
            where=hints if hints is not None and use_focus else [None]*len(prefixes)
            encoded=[conversation_token_ids(tok,messages(row,f),False)+tok.encode(s,add_special_tokens=False) for s,f in zip(prefixes,where)]
            if any(len(e)+160>2048 for e in encoded):
                return [("",0,"context_limit") for _ in prefixes]
            width=max(map(len,encoded));pad=tok.pad_token_id
            ids=torch.tensor([[pad]*(width-len(e))+e for e in encoded],device=device)
            mask=torch.tensor([[0]*(width-len(e))+[1]*len(e) for e in encoded],device=device)
            torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                out=model.generate(input_ids=ids,attention_mask=mask,use_cache=True,do_sample=sample,
                    max_new_tokens=160,eos_token_id=stops,pad_token_id=pad,**({"temperature":.8,"top_p":.95} if sample else {}))
            responses=[]
            for prefix,seq in zip(prefixes,out[:,width:].cpu().tolist()):
                end=next((i+1 for i,x in enumerate(seq) if x in stops),len(seq))
                responses.append((prefix+tok.decode(seq[:end],skip_special_tokens=True).strip(),end,None))
            return responses
        model.eval();tic=time.perf_counter();all_tokens=0
        for i,row in enumerate(rows):
            begin=time.perf_counter();hinted=[]
            if args.route=="joint":
                outputs=decode(row,[""],False,50291+7*i)+decode(row,[""]*3,True,90291+7*i)
                hinted=[None]*4
            else:
                order=(ranks[row["id"]]["order"] if ranks else static_order(row))
                total=len(row["source"].splitlines(keepends=True))+1
                if len(set(order))!=len(order) or not order or any(type(n) is not int or not 1<=n<=total for n in order):
                    raise ValueError("Invalid location order")
                if args.route=="learned" and ranks[row["id"]]["source_sha256"]!=hashlib.sha256(row["source"].encode()).hexdigest():
                    raise ValueError("Wrong source ranking")
                hinted=[order[j%len(order)] for j in range(4)]
                prefixes=['{"line":'+str(n)+',"take":' for n in hinted]
                outputs=decode(row,prefixes,False,50291+7*i,hinted)
            candidates=[]
            for hint,(raw,nt,error) in zip(hinted,outputs):
                try:
                    if error:raise ValueError(error)
                    patch=json.loads(raw)
                    if hint is not None and patch["line"]!=hint:raise ValueError("Location changed")
                    text=native(row,patch,wire)
                except (ValueError,KeyError,TypeError) as exc:
                    text="";error=str(exc)[:160]
                candidates.append({"text":text,"pointer":raw,"tokens":nt,"forced_line":hint,"error":error})
                all_tokens+=nt
            with (args.out/"candidates.jsonl").open("a",encoding="utf8") as f:
                f.write(json.dumps({"id":row["id"],"family":row["family"],"candidates":candidates,
                    "seconds":time.perf_counter()-begin})+"\n")
            if (i+1)%6==0:print("GENERATED",args.route,i+1,len(rows),flush=True)
        write(args.out/"generation.json",{"complete":True,"route":args.route,"tasks":len(rows),"tokens":all_tokens,
            "seconds":time.perf_counter()-tic,"public_sha256":sha(args.public),"adapter_sha256":sha(args.initial),
            "locations_sha256":sha(args.locations) if args.locations else None,"candidates_sha256":sha(args.out/"candidates.jsonl")})
        return

    def encode(paths):
        by_kind={"repair":[],"control":[],"focused":[],"wrong_location":[]};seen=set();counts={"duplicates":0,"too_long":0}
        for path in paths:
            for r in jsonl(path):
                src=r["source"];ref=r["reference"];target=splice(src,ref)
                assert apply(src,target)==ref
                key=hashlib.sha256((src+"\0"+ref).encode()).hexdigest()
                if key in seen:counts["duplicates"]+=1;continue
                seen.add(key)
                variants=[("control" if src==ref else "repair",None,target)]
                if args.explicit_focus and src!=ref:
                    at=target["line"]
                    variants.append(("focused",at,target))
                    other=[n for n in static_order(r) if n<at or n>=at+max(1,target["take"])]
                    if other:
                        loc=other[int(key[:8],16)%min(4,len(other))]
                        variants.append(("wrong_location",loc,{"line":loc,"take":0,"put":""}))
                for category,focus,patch in variants:
                    msg=messages(r,focus);ans=target_string(patch)
                    enc=encode_conversation(tok,msg,ans,2048,tool_mode=False)
                    if enc is None or enc["target_tokens"]>160:counts["too_long"]+=1;continue
                    item={"id":r["id"],"family":r["family"],"input_ids":array("I",enc["input_ids"]),"target_tokens":enc["target_tokens"],
                        "answer_start":len(enc["input_ids"])-enc["target_tokens"],"key":key}
                    by_kind[category].append(item)
        return by_kind,counts
    tr,train_counts=encode([args.train,*args.extra_train]);val,dev_counts=encode([args.dev])
    assert tr["repair"] and val["repair"]
    assert not {x["key"] for pool in tr.values() for x in pool}&{x["key"] for pool in val.values() for x in pool}
    rng=random.Random(SEED)
    valid=rng.sample(val["repair"],min(48,len(val["repair"])))+rng.sample(val["control"],min(8,len(val["control"])))
    stats={"train":{k:len(v) for k,v in tr.items()},"dev":{k:len(v) for k,v in val.items()},
        "train_exclusions":train_counts,"dev_exclusions":dev_counts,"train_files":{str(path):sha(path) for path in [args.train,*args.extra_train]},
        "dev_sha256":sha(args.dev)}
    write(args.out/"data.json",stats)
    opt=torch.optim.AdamW(params.values(),lr=4e-5,weight_decay=.005,fused=True);queues={}
    def draw(tag):
        if not queues.get(tag):
            queues[tag]=list(range(len(tr[tag])));rng.shuffle(queues[tag])
        return tr[tag][queues[tag].pop()]
    def loss(rows):
        batch=collate_examples(rows,tok.pad_token_id,device,causal_right_padding=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            per=-sequence_logprobs(model,batch,192)
            lengths=torch.tensor([r["target_tokens"] for r in rows],device=device)
            return per/lengths
    @torch.no_grad()
    def eval_loss():
        model.eval();scores=[]
        for i in range(0,len(valid),2):scores.extend(loss(valid[i:i+2]).cpu().tolist())
        model.train();return sum(scores)/len(scores)
    baseline=eval_loss()
    print("TRAINING",stats["train"],stats["dev"],"initial",baseline,flush=True)
    tic=time.perf_counter();inputs=targets=0
    for step in range(1,args.steps+1):
        mixture={"repair":43,"focused":43,"wrong_location":6,"control":8} if args.explicit_focus else {"repair":90,"control":10}
        available=[k for k in mixture if tr[k]]
        tags=rng.choices(available,weights=[mixture[k] for k in available],k=6)
        sample=[draw(k) for k in tags];sample.sort(key=lambda r:len(r["input_ids"]))
        opt.param_groups[0]["lr"]=4e-5*min(1,step/32)*(.2+.8*(1+math.cos(math.pi*(step-1)/args.steps))/2)
        opt.zero_grad(set_to_none=True);micro=[]
        for row in sample:
            if micro and (len(micro)>=4 or (len(micro)+1)*len(row["input_ids"])>2200):
                (loss(micro).sum()/len(sample)).backward();micro=[]
            micro.append(row)
        (loss(micro).sum()/len(sample)).backward()
        torch.nn.utils.clip_grad_norm_(params.values(),1.,error_if_nonfinite=True);opt.step()
        inputs+=sum(len(r["input_ids"]) for r in sample);targets+=sum(r["target_tokens"] for r in sample)
        if step%128==0:print("STEP",step,round(time.perf_counter()-tic,1),flush=True)
        if step in set(args.save_at) or step==args.steps:
            dest=args.out/f"step-{step+args.prior_steps}";dest.mkdir()
            path=dest/"repair-adapter.safetensors";weights={n:x.detach().cpu().contiguous() for n,x in params.items()}
            assert all(x.isfinite().all() for x in weights.values())
            save_file(weights,str(path));ev=eval_loss()
            write(dest/"training.json",{"completed":True,"parent_sha256":prev.EXPECTED,"adapter_sha256":sha(path),
                "starting_sha256":sha(args.initial),"explicit_focus":args.explicit_focus,"step":step+args.prior_steps,"stage_steps":step,"trainable_parameters":2170880,"input_tokens":inputs,
                "target_tokens":targets,"dev_loss":ev,"baseline_dev_loss":baseline,"seconds":time.perf_counter()-tic,
                "peak_allocated_bytes":torch.cuda.max_memory_allocated()})
            print("SAVED",step,ev,flush=True)
    write(args.out/"complete.json",{"complete":True,"steps":args.steps})

if __name__=="__main__":main()
