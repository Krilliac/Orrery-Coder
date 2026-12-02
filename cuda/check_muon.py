import importlib.util
import json
from pathlib import Path
import sys
import torch
root=Path(sys.argv[1]); out=Path(sys.argv[2])
torch.manual_seed(421)
mods=[]
for lane in ("baseline","optimizer"):
    path=root/lane/"orrery"/"muon.py"
    spec=importlib.util.spec_from_file_location("check_muon_"+lane,path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mods.append(mod)
cases=[]
for nest in (False,True):
    orig=[torch.randn(128,64)*0.02 for _ in range(5)]
    params=[[torch.nn.Parameter(x.clone().to("cuda")) for x in orig] for _ in mods]
    opts=[mod.HybridMuonAdamW([dict(params=ps,use_muon=True)],nesterov=nest,batched_ns=True) for mod,ps in zip(mods,params)]
    for i in range(8):
        gs=[torch.randn_like(x)*.03 for x in orig]
        for opt,ps in zip(opts,params):
            for j,(p,g) in enumerate(zip(ps,gs)):
                p.grad=None if j==i%7 else g.to("cuda")
            opt.step()
    max_buf=max(float((opts[0].state[p]["momentum_buffer"]-opts[1].state[q]["momentum_buffer"]).abs().max()) for p,q in zip(*params))
    max_param=max(float((p-q).abs().max()) for p,q in zip(*params))
    cases.append(dict(nesterov=nest,max_buffer_difference=max_buf,max_parameter_difference=max_param))
out.write_text(json.dumps(cases,indent=2)+"\n",encoding="utf8")
print(cases)
