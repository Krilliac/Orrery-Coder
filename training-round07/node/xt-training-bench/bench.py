"""Portable bounded real BF16 LoRA forward/backward/AdamW benchmark."""
from pathlib import Path
import argparse
import hashlib
import importlib
import json
import os
import time
from datetime import datetime, timezone

os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--model",type=Path,required=True);parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--adapter",type=Path,required=True);parser.add_argument("--batch",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True);parser.add_argument("--limit-seconds",type=float,default=170)
    parser.add_argument("--device",default="cuda");parser.add_argument("--warmup",type=int,default=3);parser.add_argument("--steps",type=int,default=12)
    parser.add_argument("--seed",type=int,default=712943)
    args=parser.parse_args();start=time.monotonic();begin=datetime.now(timezone.utc).isoformat()
    if args.out.exists():raise FileExistsError(args.out)
    import torch
    from transformers import AutoModelForCausalLM
    from safetensors.torch import load_file,save_file
    torch.set_num_threads(1);torch.manual_seed(args.seed)
    manifest=json.loads(args.manifest.read_text());batch=json.loads(args.batch.read_text())
    for name,info in manifest["files"].items():
        if sha(args.model/name)!=info["sha256"]:raise ValueError("Base identity mismatch")
    if sha(args.adapter)!="21bfc956b3872c50f634a9d43c82f6a592ffe6d58a4c298a4d9cf8d2776dd1ba":raise ValueError("Starting adapter mismatch")
    if batch["split"]!="train" or not batch["public_safe"]:raise ValueError("Expected fixed train batch")
    model=AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,trust_remote_code=True,dtype=torch.float32).to(args.device)
    model.tie_weights();model.requires_grad_(False)
    weights=load_file(str(args.adapter));targets=sorted({name.rsplit(".",1)[0] for name in weights})
    class Projection(torch.nn.Module):
        def __init__(self,base,a,b):
            super().__init__();self.weight,self.bias=base.weight,base.bias;self.in_features,self.out_features=base.in_features,base.out_features
            self.lora_A=torch.nn.Parameter(a.to(base.weight.device));self.lora_B=torch.nn.Parameter(b.to(base.weight.device))
        def forward(self,value):
            linear=torch.nn.functional.linear;base=linear(value,self.weight,self.bias)
            return base+linear(linear(value,self.lora_A.to(value.dtype)),self.lora_B.to(value.dtype)).to(base.dtype)
    if len(targets)!=80 or len(weights)!=160:raise ValueError("Adapter shape contract")
    for name in targets:
        if not name.startswith("model.trunk.") or name.rsplit(".",1)[-1] not in {"q_proj","v_proj","o_proj","down_proj"}:raise ValueError("Unexpected projection")
        base=model.get_submodule(name);a,b=weights[name+".lora_A"],weights[name+".lora_B"]
        if a.shape!=(8,base.in_features) or b.shape!=(base.out_features,8):raise ValueError("Rank mismatch")
        owner,leaf=name.rsplit(".",1);setattr(model.get_submodule(owner),leaf,Projection(base,a,b))
    params={name:p for name,p in model.named_parameters() if p.requires_grad}
    assert sum(p.numel() for p in params.values())==2170880
    initial={name:p.detach().clone() for name,p in params.items()}
    module=importlib.import_module(model.__class__.__module__);blocks=module.set_attention_backend(model,"auto")
    model.train();optimizer=torch.optim.AdamW(params.values(),lr=1e-4,betas=(.9,.95),eps=1e-8,weight_decay=.01,foreach=False)
    tensors={key:torch.tensor(batch[key],dtype=torch.long,device=args.device) for key in ("input_ids","attention_mask","labels")}
    torch.cuda.synchronize();load_seconds=time.monotonic()-start;torch.cuda.reset_peak_memory_stats()
    records=[];first_grad_path=args.out.with_name(args.out.stem+"-first-grad.safetensors");first_grad_samples={};first_loss=None
    for index in range(args.warmup+args.steps):
        if time.monotonic()-start>args.limit_seconds-10:break
        optimizer.zero_grad(set_to_none=True);torch.cuda.synchronize();tick=time.perf_counter()
        with torch.autocast("cuda",dtype=torch.bfloat16):
            result=model(**tensors,use_cache=False,return_pure_ce=True);loss=result.loss
        loss.backward()
        if index==0:
            torch.cuda.synchronize();first_loss=float(loss.detach().cpu())
            gradient={name:p.grad.detach().float().cpu().contiguous() for name,p in params.items() if p.grad is not None}
            if len(gradient)!=len(params):raise RuntimeError("Missing trainable gradient")
            if not all(bool(torch.isfinite(g).all()) for g in gradient.values()):raise RuntimeError("Nonfinite initial gradient")
            save_file(gradient,str(first_grad_path));first_grad_samples={name:g.flatten()[:8].tolist() for name,g in list(sorted(gradient.items()))[:4]}
        norm=torch.nn.utils.clip_grad_norm_(list(params.values()),1.0,error_if_nonfinite=True,foreach=False)
        optimizer.step();torch.cuda.synchronize();duration=time.perf_counter()-tick
        value=float(loss.detach().cpu());gradient_norm=float(norm.detach().cpu())
        if not (torch.isfinite(loss).item() and gradient_norm>=0):raise RuntimeError("Invalid loss/gradient")
        records.append({"step":index,"warmup":index<args.warmup,"seconds":duration,"loss":value,"gradient_norm":gradient_norm})
        print("STEP",index,round(duration,4),value,gradient_norm,flush=True)
    measured=[r for r in records if not r["warmup"]];elapsed=sum(r["seconds"] for r in measured)
    delta=sum(float((p.detach()-initial[name]).float().square().sum().cpu()) for name,p in params.items())**.5
    finite=all(bool(torch.isfinite(p).all()) for p in params.values())
    if not measured or delta<=0 or not finite:raise RuntimeError("No valid optimizer update measured")
    output={"complete":len(measured)==args.steps,"actual_optimizer_steps":len(records),"measured_steps":len(measured),"warmup_steps":args.warmup,"first_loss":first_loss,"first_grad_samples":first_grad_samples,"first_grad_sha256":sha(first_grad_path),"all_parameters_finite":finite,"adapter_delta_l2":delta,"trainable_parameters":2170880,"base_weights_sha256":manifest["files"]["model.safetensors"]["sha256"],"starting_adapter_sha256":sha(args.adapter),"batch_sha256":sha(args.batch),"script_sha256":sha(__file__),"seed":args.seed,"optimizer":{"name":"AdamW","lr":1e-4,"betas":[.9,.95],"eps":1e-8,"weight_decay":.01,"foreach":False,"clip_grad_norm":1.0},"master_dtype":"float32","autocast_dtype":"bfloat16","attention":"auto","attention_blocks":blocks,"torch":torch.__version__,"cuda":torch.version.cuda,"hip":torch.version.hip,"device":torch.cuda.get_device_name(0),"batch_size":batch["batch_size"],"sequence_length":batch["sequence_length"],"input_tokens_per_step":batch["input_tokens"],"target_tokens_per_step":batch["supervised_tokens"],"measured_seconds":elapsed,"input_tokens_per_second":len(measured)*batch["input_tokens"]/elapsed,"target_tokens_per_second":len(measured)*batch["supervised_tokens"]/elapsed,"peak_allocated_bytes":torch.cuda.max_memory_allocated(),"load_seconds":load_seconds,"worker_seconds":time.monotonic()-start,"start_utc":begin,"end_utc":datetime.now(timezone.utc).isoformat(),"records":records,"benchmark_updates_exported":False}
    args.out.write_text(json.dumps(output,indent=2)+"\n");print("COMPLETE",json.dumps({k:output[k] for k in ("complete","input_tokens_per_second","target_tokens_per_second","worker_seconds","peak_allocated_bytes","adapter_delta_l2")}),flush=True)


if __name__=="__main__":main()
