"""Run the retained DirectML trainer uninterrupted and resumed from its second step."""
import argparse
from pathlib import Path
import contextlib
import json
import sys
import torch
import torch_directml as dml
from safetensors.torch import load_file

parser=argparse.ArgumentParser()
parser.add_argument("checkout",type=Path)
parser.add_argument("output",type=Path)
opts=parser.parse_args()
sys.path.insert(0,str(opts.checkout.resolve()))
from orrery.train_lm import main
from orrery.checkpointing import load_state_file

root=opts.output.resolve()
root.mkdir(exist_ok=False)
data=Path(r"D:\CodexScratch\orrery-amd-evidence-20261201")
names=[dml.device_name(i).rstrip(chr(0)) for i in range(dml.device_count())]
idx,=[i for i,x in enumerate(names) if x=="AMD Radeon(TM) Graphics"]
common=["--dataset","synthetic/orrery-amd","--dataset-config","v1","--data-dir",str(data/"shards"),"--tokenizer-dir",str(data/"tokenizer"),
        "--preset","tiny","--trunk-layers","2","--trunk-types","gqa,gqa","--hidden-size","128","--intermediate-size","256",
        "--num-attention-heads","4","--num-key-value-heads","2","--prelude-layers","0","--coda-layers","0","--seq-len","64",
        "--batch-size","2","--grad-accum","1","--optimizer","adamw","--warmup","0","--eval-every","2","--val-batches","2",
        "--save-state-every","2","--keep-last","4","--save-every-minutes","0","--skip-samples","--log-every","1",
        "--seed","1337","--release-name","export","--steps","4"]
torch.set_num_threads(1)
for label in ("full","resumed","cpu"):
    args=common+["--out",str(root/label),"--device","cpu" if label=="cpu" else f"directml:{idx}"]
    if label=="resumed":
        (checkpoint,)=list((root/"full"/"runs").rglob("state.step000000002.pt"))
        args+=["--resume-state",str(checkpoint)]
    with (root/f"{label}.log").open("w",encoding="utf-8") as log,contextlib.redirect_stdout(log):
        metrics=main(args)
    assert metrics["steps_completed"]==4 and metrics["tokens_seen"]==512
def moments(obj, path=""):
    if isinstance(obj,torch.Tensor):
        yield path,obj
    elif isinstance(obj,(tuple,list,dict)):
        for k,v in (obj.items() if isinstance(obj,dict) else enumerate(obj)):
            yield from moments(v,f"{path}/{k}")
def weights(label):
    return load_file(root/label/"export"/"model.safetensors")
wf,wr,wc=[weights(label) for label in ("full","resumed","cpu")]
assert wf.keys()==wr.keys()==wc.keys()
assert all(torch.equal(wf[k],wr[k]) for k in wf)
for k,v in wf.items(): torch.testing.assert_close(v,wc[k],atol=5e-5,rtol=1e-3)
def opt_tensors(label):
    return dict(moments(load_state_file(root/label/"training_state.pt")["optimizer_state_dict"]))
f,r=opt_tensors("full"),opt_tensors("resumed")
assert f.keys()==r.keys() and f
assert all(torch.equal(f[k],r[k]) for k in f)
result={"device":names[idx],"weights_bit_exact_on_resume":len(wf),"optimizer_tensors_bit_exact_on_resume":len(f),"max_weight_delta_vs_cpu":max((v-wc[k]).abs().max().item() for k,v in wf.items()),"steps":4,"tokens":512}
(root/"summary.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
print(json.dumps(result))
