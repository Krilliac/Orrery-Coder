"""Three-hour, resumable supervised continuation of the verified round-06 adapter."""
import argparse
from array import array
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import time

import torch
from safetensors.torch import save_file

HERE=Path(__file__).resolve().parent
PREVIOUS=HERE.parent/"repair-round06"


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def write(path,obj):
    temp=path.with_suffix(path.suffix+".partial")
    temp.write_text(json.dumps(obj,indent=2)+"\n",encoding="utf8")
    temp.replace(path)


def append(path,obj):
    with path.open("a",encoding="utf8") as f:
        f.write(json.dumps(obj)+"\n")


def experiment():
    spec=importlib.util.spec_from_file_location("round06_adapter",PREVIOUS/"experiment.py")
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod


def main():
    import sys
    p=argparse.ArgumentParser()
    for key in ("source","model","adapter","out","registry"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--seconds",type=int,default=10800)
    p.add_argument("--resume",action="store_true")
    args=p.parse_args()
    if not 0<args.seconds<=10800:raise ValueError("Invalid session duration")
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=args.resume)
    os.environ.update(HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false",HF_HUB_DISABLE_PROGRESS_BARS="1")
    sys.path.insert(0,str(args.source.resolve()))
    from transformers import PreTrainedTokenizerFast
    from orrery.modeling_orrery import OrreryForCausalLM,set_attention_backend
    from orrery.posttrain_code import configure_chat_tokenizer,encode_conversation,collate_examples
    from orrery.posttrain_preferences import sequence_logprobs
    previous=experiment()
    if sha(args.model/"model.safetensors")!=previous.EXPECTED:raise ValueError("Parent weight mismatch")
    starting_hash=sha(args.adapter)
    torch.set_num_threads(2);torch.manual_seed(707021)
    rng=random.Random(707021)
    device=torch.device("cuda")
    model=OrreryForCausalLM.from_pretrained(args.model,dtype=torch.float32,local_files_only=True).to(device)
    model.tie_weights();set_attention_backend(model,"cudnn");previous.apply_adapter(model,args.adapter)
    tok=configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(args.model,local_files_only=True),True)
    params={n:t for n,t in model.named_parameters() if t.requires_grad}
    assert sum(t.numel() for t in params.values())==2170880
    opt=torch.optim.AdamW(params.values(),lr=4e-5,weight_decay=.01,fused=True)
    pools={};pool_specs={};devs={};usage={};orders={};weights={};registry_hash=None

    def load_rows(path,tag,form,dev=False):
        import ast
        rows=[];seen=set();filtered=0;oversize=0
        allowed_imports={"math","itertools","functools","collections","statistics","re","heapq","bisect","operator",
                         "typing","datetime","fractions","decimal","string","random","json","copy","calendar","array"}
        forbidden={"eval","exec","compile","__import__","open","getattr","setattr","delattr","globals","locals","breakpoint"}
        with path.open(encoding="utf-8-sig") as f:
            for line in f:
                if not line.strip():continue
                r=json.loads(line)
                if form=="synthesis":
                    response=r["response"];messages=[{"role":"user","content":r["prompt"]}]
                    try:tree=ast.parse(response)
                    except SyntaxError:filtered+=1;continue
                    def unwanted(n):
                        if isinstance(n,ast.Import):return any(a.name.split(".")[0] not in allowed_imports for a in n.names)
                        if isinstance(n,ast.ImportFrom):return (n.module or "").split(".")[0] not in allowed_imports
                        return isinstance(n,ast.Name) and n.id in forbidden or isinstance(n,ast.Attribute) and n.attr.startswith("__")
                    if any(unwanted(n) for n in ast.walk(tree)):filtered+=1;continue
                    mode=False
                else:
                    response=r.get("response",r.get("chosen"));messages=r.get("messages")
                    if not messages:filtered+=1;continue
                    if form=="tool-replay" and r.get("target_format")!="tool":filtered+=1;continue
                    mode=r.get("target_format")!="code"
                identity=hashlib.sha256(json.dumps([messages,response],sort_keys=True,ensure_ascii=False).encode()).hexdigest()
                if identity in seen:continue
                seen.add(identity)
                enc=encode_conversation(tok,messages,response,2048,tool_mode=mode)
                if enc is None:oversize+=1;continue
                t=enc["target_tokens"];ids=array("I",enc["input_ids"])
                rows.append({"input_ids":ids,"target_tokens":t,"answer_start":len(ids)-t})
        if dev and len(rows)>48:rows=random.Random(1707).sample(rows,48)
        if not rows:raise ValueError(f"Empty encoded split {tag}")
        return rows,{"rows":len(rows),"filtered":filtered,"oversize":oversize}

    def refresh():
        nonlocal weights,registry_hash
        raw=args.registry.read_bytes();new_hash=hashlib.sha256(raw).hexdigest()
        if new_hash==registry_hash:return
        reg=json.loads(raw);neww={}
        for spec in reg["pools"]:
            tag=spec["tag"]
            if tag in pools:
                if spec["train_sha"]!=pool_specs[tag]["train_sha"] or spec.get("dev_sha")!=pool_specs[tag].get("dev_sha"):
                    raise ValueError("Cannot replace an admitted split")
            else:
                path=Path(spec["train"]);vpath=Path(spec["dev"]) if spec.get("dev") else None
                if sha(path)!=spec["train_sha"] or vpath and sha(vpath)!=spec["dev_sha"]:
                    raise ValueError("Input seal mismatch: "+tag)
                rows,stats=load_rows(path,tag,spec["format"])
                val,vs=load_rows(vpath,tag,spec["format"],True) if vpath else ([],{})
                pools[tag]=rows;devs[tag]=val;pool_specs[tag]=spec.copy();orders[tag]=[];usage[tag]=0
                append(out/"data-log.jsonl",{"time":utc(),"tag":tag,"train":stats,"dev":vs,"source_sha":spec["train_sha"]})
            if spec["weight"]>0:neww[tag]=spec["weight"]
        if not neww:raise ValueError("At least one pool required")
        weights=neww;registry_hash=new_hash
        append(out/"registry-log.jsonl",{"time":utc(),"sha":new_hash,"weights":weights})

    def draw(tag):
        if not orders[tag]:
            orders[tag]=list(range(len(pools[tag])));rng.shuffle(orders[tag])
        usage[tag]+=1
        return pools[tag][orders[tag].pop()]

    def compute(batch):
        batch=collate_examples(batch,tok.pad_token_id,device,causal_right_padding=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            return -sequence_logprobs(model,batch,256).sum()

    @torch.no_grad()
    def evaluate():
        model.eval();results={}
        for tag,rows in devs.items():
            if not rows:continue
            total=0.;tokens=0
            for r in rows:
                total+=float(compute([r]));tokens+=r["target_tokens"]
            results[tag]={"token_nll":total/tokens,"targets":tokens,"rows":len(rows)}
        model.train();return results

    def export(tag):
        dest=out/"checkpoints"/tag;dest.mkdir(parents=True,exist_ok=False)
        path=dest/"repair-adapter.safetensors";tmp=dest/"pending.safetensors"
        save_file({n:t.detach().cpu().contiguous() for n,t in params.items()},str(tmp));tmp.replace(path)
        rec={"parent_sha256":previous.EXPECTED,"adapter_sha256":sha(path),"starting_adapter_sha256":starting_hash,
             "step":step,"tag":tag,"utc":utc(),"target_tokens":target_tokens,"input_tokens":input_tokens,
             "dev":evaluate(),"examples_by_pool":usage.copy(),"registry_sha":registry_hash}
        write(dest/"training.json",rec)
        append(out/"checkpoints.jsonl",rec)
        print("SAVED",tag,step,target_tokens,flush=True)

    refresh()
    if args.resume:
        state=torch.load(out/"resume.pt",map_location="cpu",weights_only=False)
        assert state["starting_hash"]==starting_hash and state["seconds"]==args.seconds
        with torch.no_grad():
            for n,p in params.items():p.copy_(state["params"][n])
        opt.load_state_dict(state["opt"]);rng.setstate(state["rng"])
        for k,o in state["orders"].items():orders[k]=o
        usage.update(state["usage"]);step=state["step"];target_tokens=state["targets"];input_tokens=state["inputs"]
        finish=state["finish"];start=state["start"];next_mark=state["next_mark"]
    else:
        step=target_tokens=input_tokens=0;next_mark=15
        export("start")
        start=time.time();finish=start+args.seconds
        write(out/"clock.json",{"start_epoch":start,"deadline_epoch":finish,"duration_seconds":args.seconds,
                                "start_utc":utc(),"gpu":torch.cuda.get_device_name(0),"starting_adapter_sha256":starting_hash})

    def recover():
        temp=out/"resume.partial"
        torch.save({"params":{n:t.detach().cpu() for n,t in params.items()},"opt":opt.state_dict(),"orders":orders,
            "usage":usage,"rng":rng.getstate(),"starting_hash":starting_hash,"step":step,"targets":target_tokens,
            "inputs":input_tokens,"seconds":args.seconds,"start":start,"finish":finish,"next_mark":next_mark},temp)
        temp.replace(out/"resume.pt")

    last_save=last_status=time.monotonic();model.train();recover()
    rolling=0.;records=0;peak_lr=4e-5
    while time.time()<finish:
        elapsed=time.time()-start;fraction=min(1.,elapsed/args.seconds)
        lr=peak_lr*min(1.,(step+1)/80)*(.12+.88*(1.+math.cos(math.pi*fraction))/2)
        opt.param_groups[0]["lr"]=lr
        opt.zero_grad(set_to_none=True)
        tag=rng.choices(list(weights),weights=list(weights.values()))[0]
        sample=[draw(tag) for _ in range(6)];sample.sort(key=lambda r:len(r["input_ids"]))
        nt=sum(r["target_tokens"] for r in sample)
        total=0.;batch=[]
        for row in sample:
            if batch and ((len(batch)+1)*len(row["input_ids"])>2100 or len(batch)>=4):
                loss=compute(batch)/nt;loss.backward();total+=float(loss.detach());batch=[]
            batch.append(row)
        loss=compute(batch)/nt;loss.backward();total+=float(loss.detach())
        torch.nn.utils.clip_grad_norm_(params.values(),1.,error_if_nonfinite=True)
        if not math.isfinite(total):raise ArithmeticError("Nonfinite training objective")
        opt.step();step+=1;target_tokens+=nt;input_tokens+=sum(len(r["input_ids"]) for r in sample)
        rolling+=total;records+=1
        if time.monotonic()-last_status>=45:
            status={"time":utc(),"elapsed_seconds":time.time()-start,"remaining_seconds":max(0,finish-time.time()),
                "step":step,"target_tokens":target_tokens,"input_tokens":input_tokens,"lr":lr,"window_mean_loss":rolling/records,
                "examples_by_pool":usage.copy(),"peak_allocated_bytes":torch.cuda.max_memory_allocated()}
            write(out/"progress.json",status);append(out/"progress.jsonl",status)
            rolling=0.;records=0;last_status=time.monotonic();refresh()
        if time.time()-start>=next_mark*60 and next_mark*60<args.seconds:
            export(f"minute-{next_mark:03}");next_mark+=15;recover();last_save=time.monotonic()
        elif time.monotonic()-last_save>=150:
            recover();last_save=time.monotonic()
    export("last");recover()
    write(out/"complete.json",{"complete":True,"start":start,"finish":time.time(),"step":step,"input_tokens":input_tokens,
        "target_tokens":target_tokens,"examples_by_pool":usage,"peak_allocated_bytes":torch.cuda.max_memory_allocated()})


if __name__=="__main__":
    main()
