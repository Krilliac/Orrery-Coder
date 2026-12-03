"""Run the upstream Orrery CUDA training entry point and record training-only measurements."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

p=argparse.ArgumentParser()
p.add_argument("checkout",type=Path)
p.add_argument("out",type=Path)
p.add_argument("--release",action="store_true")
p.add_argument("--steps",type=int,default=18)
p.add_argument("--discard",type=int,default=3)
p.add_argument("--batch",type=int,default=8)
p.add_argument("--accum",type=int,default=4)
p.add_argument("--seq",type=int,default=1024)
p.add_argument("--preset",default="1b-core")
p.add_argument("--opt",default="adamw")
p.add_argument("--trial-ce-chunks",type=int)
args,extra=p.parse_known_args()
root=args.out.resolve()
root.mkdir(exist_ok=False)
sys.path.insert(0, str(args.checkout.resolve()))
import torch
from safetensors.torch import save_file
from orrery import train_lm as t
if args.trial_ce_chunks:
    from orrery import modeling_orrery as modeling
    assert modeling._FLA_FLCE is not None
    modeling._FLCE_CACHE[30.0]=modeling._FLA_FLCE(ignore_index=-100,logit_softcapping=30.0,num_chunks=args.trial_ce_chunks)
assert torch.cuda.is_available() and "5070 Ti" in torch.cuda.get_device_name(0)
data=Path(r"C:\Users\Nathan\Desktop\astra_wt\data")
argv=["--device","cuda","--preset",args.preset,"--dataset","HuggingFaceFW/fineweb-edu","--dataset-config","sample-10BT","--data-dir",str(data/"shards_v1"),"--tokenizer-dir",str(data/"tok32k_v1"),"--optimizer",args.opt,"--adam-lr","0.0006","--muon-lr","0.001","--warmup","6","--seq-len",str(args.seq),"--batch-size",str(args.batch),"--grad-accum",str(args.accum),"--steps",str(args.steps),"--eval-every","0","--val-tokens","16384","--save-every-minutes","0","--skip-samples","--seed","1","--log-every","1","--out",str(root),"--release-name","export"]+extra
(root/"args.json").write_text(json.dumps(argv,indent=2),encoding="utf8")
normal_export=t.package_hf_release
def export(model, tokenizer, release_dir, metrics, samples):
    # This callback fires after synchronized training and final validation.
    raw=t.unwrap_compiled_blocks(model)
    samples_by_param={}
    for name,v in raw.named_parameters():
        a=v.detach().reshape(-1)
        stride=max(1,a.numel()//64)
        samples_by_param[name]=a[::stride][:64].to(device="cpu",dtype=torch.float32).contiguous()
    save_file(samples_by_param,str(root/"weight-samples.safetensors"))
    if args.release:
        normal_export(model,tokenizer,release_dir,metrics,samples)
    else:
        release_dir.mkdir(parents=True,exist_ok=True)
t.package_hf_release=export
start=time.monotonic()
m=t.main(argv)
wall=time.monotonic()-start
records=[json.loads(x) for x in (root/"metrics.jsonl").read_text(encoding="utf8").splitlines()]
train=[r for r in records if r.get("event")=="train"]
first=next(r for r in train if r["step"]==args.discard)
last=train[-1]
delta_t=last["train_seconds"]-first["train_seconds"]
assert delta_t>0 and m["steps_completed"]==args.steps
out={"args":argv,"trial_ce_chunks":args.trial_ce_chunks,"fp8_active":m["fp8_active"],"compiled":m["compiled"],"model_parameters":m["param_summary"]["total_params"],"steps":m["steps_completed"],"tokens":m["tokens_seen"],"device":m["device"],"versions":m["backend_versions"],"source_sha256":m["source_sha256"],"measured_steps":last["step"]-first["step"],"measured_tokens":last["tokens"]-first["tokens"],"throughput":(last["tokens"]-first["tokens"])/delta_t,"window_seconds":delta_t,"warm_trainer_tps":m["warm_tokens_per_sec"],"first_step_s":m["first_step_seconds"],"train_seconds_including_first":m["train_seconds"],"whole_command_s":wall,"peak_alloc_mib":m["peak_vram_allocated_mb"],"peak_reserved_mib":m["peak_vram_reserved_mb"],"initial_val":m["initial_val"],"final_val":m["final_val"],"train_loss":last["loss"],"exported_release":args.release}
(root/"summary.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
print("BENCH",json.dumps({k:out[k] for k in ["model_parameters","tokens","throughput","first_step_s","peak_reserved_mib","train_loss"]}),flush=True)
