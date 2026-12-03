"""Alternating real Orrery train_lm runs on a named local Radeon with fixed data and seeds."""
import argparse
import contextlib
import hashlib
import importlib
import json
from pathlib import Path
import statistics
import sys
import torch
import torch_directml as dml
from safetensors.torch import load_file

parser = argparse.ArgumentParser()
parser.add_argument("a", type=Path)
parser.add_argument("b", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--profile", choices=["small","medium","preset"], default="small")
parser.add_argument("--pairs", type=int, default=4)
parser.add_argument("--steps", type=int)
parser.add_argument("--extra-a", default="")
parser.add_argument("--extra-b", default="")
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=False)
shard_root = Path(r"D:\CodexScratch\orrery-amd-evidence-20261201")
names = [dml.device_name(i).rstrip(chr(0)) for i in range(dml.device_count())]
i, = [i for i,name in enumerate(names) if name=="AMD Radeon(TM) Graphics"]
dev = "directml:" + str(i)
torch.set_num_threads(1)
h,layers,seq,steps = (32,1,16,96) if args.profile=="small" else (128,2,64,28)
if args.steps:
    steps=args.steps
common=["--device",dev,"--dataset","synthetic/orrery-amd","--dataset-config","v1","--data-dir",str(shard_root/"shards"),"--tokenizer-dir",str(shard_root/"tokenizer"),"--preset","tiny","--trunk-layers",str(layers),"--trunk-types",",".join(["gqa"]*layers),"--hidden-size",str(h),"--intermediate-size",str(h*2),"--num-attention-heads","4","--num-key-value-heads","2","--prelude-layers","0","--coda-layers","0","--seq-len",str(seq),"--batch-size","2","--grad-accum","1","--optimizer","adamw","--warmup","0","--eval-every","0","--val-batches","2","--save-every-minutes","0","--skip-samples","--log-every","1000","--seed","1337","--release-name","export"]
if args.profile=="preset":
    # Use the trainer's full tiny backbone with the same controlled vocabulary.
    del common[common.index("--trunk-layers"):common.index("--seq-len")]
rows=[]
roots={"a":str(args.a.resolve()),"b":str(args.b.resolve())}
first_exports={}
for pair in range(args.pairs+1):
    order="ab" if pair==0 or pair%2==1 else "ba"
    for arm in order:
        for name in list(sys.modules):
            if name=="orrery" or name.startswith("orrery."):
                del sys.modules[name]
        root=roots[arm]
        sys.path.insert(0,root)
        trainer=importlib.import_module("orrery.train_lm")
        assert Path(trainer.__file__).resolve().parent.parent==Path(root)
        out=args.output/f"{pair}-{arm}"
        with (args.output/f"{out.name}.log").open("w",encoding="utf-8") as log, contextlib.redirect_stdout(log):
            m=trainer.main(common+["--out",str(out),"--steps",str(steps if pair else 6)]+(args.extra_a if arm=="a" else args.extra_b).split())
        sys.path.remove(root)
        if pair:
            assert m["tokens_seen"]==steps*seq*2 and m["steps_completed"]==steps
            if arm not in first_exports: first_exports[arm]=out/"export"/"model.safetensors"
            rows.append(dict(pair=pair,arm=arm,tps=m["tokens_per_sec"],loss=m["final_val"]["val_loss"],params=m["param_summary"]["total_params"]))
        if args.profile=="preset" and pair!=1:
            exported=out/"export"/"model.safetensors"
            assert exported.resolve().is_relative_to(args.output.resolve())
            exported.unlink()
vals={arm:[r["tps"] for r in rows if r["arm"]==arm] for arm in roots}
ratios=[b/a for a,b in zip(vals["a"],vals["b"],strict=True)]
w1,w2=[load_file(first_exports[k]) for k in ("a","b")]
assert w1.keys()==w2.keys()
diffs={n:float((v-w2[n]).abs().max()) for n,v in w1.items()}
diff_name=max(diffs,key=diffs.get)
result=dict(roots=roots,profile=args.profile,steps=steps,rows=rows,device=names[i],median_tps={k:statistics.median(x) for k,x in vals.items()},paired_ratios=ratios,median_ratio=statistics.median(ratios),max_weight_delta=diffs[diff_name],max_delta_tensor=diff_name,all_finite=all(torch.isfinite(v).all().item() for values in (w1,w2) for v in values.values()),source_sha256={arm:{name:hashlib.sha256((Path(rt)/"orrery"/name).read_bytes()).hexdigest() for name in ("train_lm.py","modeling_orrery.py","muon.py")} for arm,rt in roots.items()})
(args.output/"comparison.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
print(json.dumps({k:result[k] for k in ("profile","median_tps","paired_ratios","median_ratio","max_weight_delta","max_delta_tensor","all_finite")}))
