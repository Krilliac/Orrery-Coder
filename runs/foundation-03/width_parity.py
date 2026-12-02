from pathlib import Path
import hashlib,json,sys,torch
from runner import D,ROOT,REPO,sha,write
sys.path.insert(0,str(REPO))
from transformers import PreTrainedTokenizerFast
from orrery.verify_coder_growth import _forward_export
if __name__=="__main__":
    src,dst,out=map(Path,sys.argv[1:4])
    backend=sys.argv[4] if len(sys.argv)>4 else "cpu"
    dtype=torch.float32
    torch.set_num_threads(1)
    texts=["def total(values):\n    return sum(values)", "What should an empty list return?", "Fix the off-by-one error in this loop."]
    tok=PreTrainedTokenizerFast.from_pretrained(src,local_files_only=True)
    ids=[tok.encode(t,add_special_tokens=False) for t in texts]+[[1,3,5,7,9,13,22]]
    left=_forward_export(src,torch.device(backend),dtype,ids);right=_forward_export(dst,torch.device(backend),dtype,ids)
    report=[]
    for a,b in zip(left,right,strict=True):
        delta=(a-b).abs()
        report.append({"finite":bool(torch.isfinite(a).all() and torch.isfinite(b).all()),"max_abs_delta":delta.max().item(),
            "mean_abs_delta":delta.mean().item(),"argmax_matches":int((a.argmax(-1)==b.argmax(-1)).sum()),
            "positions":a.shape[1],"close":bool(torch.allclose(a,b,atol=0.0004,rtol=0.00004))})
    passed=all(v["finite"] and v["close"] and v["argmax_matches"]==v["positions"] for v in report)
    write(out,{"source":str(src),"grown":str(dst),"device":backend,"dtype":"float32","sequences":report,"passed":passed,
               "source_config_sha256":sha(src/"config.json"),"transfer_sha256":sha(dst/"width_growth.json"),
               "new_params":json.loads((dst/"width_growth.json").read_text())["grown_params"],"probe_inputs":texts})
    print(json.dumps(report));sys.exit(0 if passed else 2)
