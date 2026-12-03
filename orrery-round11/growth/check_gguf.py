"""Compare exported 1B GGUF tokens and output distribution with its exact source checkpoint."""
import argparse
import gc
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
WORK=HERE.parents[1]
sys.path.insert(0,str(HERE))
import parity


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True);p.add_argument("--gguf",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args();torch.set_num_threads(2)
    with args.gguf.open("rb") as f:
        sha=hashlib.file_digest(f,"sha256").hexdigest()
    export=json.loads(args.gguf.with_suffix(".json").read_text(encoding="utf8"))
    if export["sha256"]!=sha:raise ValueError("GGUF identity mismatch")
    # Release native model and memory before constructing the independent CPU GGUF context.
    native,greedy,ids,counts=parity.sample(args.model)
    gc.collect()
    spec=importlib.util.spec_from_file_location("wide_gguf_runtime",WORK/"orrery-round10/export/llama_cpu.py")
    runtime=importlib.util.module_from_spec(spec);spec.loader.exec_module(runtime)
    distributions=[];generated=[];tokenizer_matches=0;raw=[]
    with runtime.LlamaCPU(args.gguf,threads=2,n_ctx=512) as loader:
        for index,tokens in enumerate(ids):
            messages=[{"role":"system","content":"You are Orrery, a coding assistant."},{"role":"user","content":parity.TEXTS[index]}]
            tokenizer_matches+=int(loader.chat_tokens(messages)==tokens)
            logits=loader.logits(tokens,correct=False)
            raw.append(logits.copy());distributions.append(runtime.softcap(logits))
            if index in (0,2,4,6):generated.append(loader.greedy(tokens,count=8,correct=True))
    ref=torch.tensor(native,dtype=torch.float64).log_softmax(-1)
    def compare(values):
        other=torch.tensor(np.stack(values),dtype=torch.float64).log_softmax(-1)
        return {"top1_agreement":int((ref.argmax(-1)==other.argmax(-1)).sum()),
                "mean_kl_nats":float((ref.exp()*(ref-other)).sum(-1).mean()),
                "max_probability_gap":float((ref.exp()-other.exp()).abs().max())}
    result={"gguf_sha256":sha,"parameters":counts["total_params"],"prefixes":len(ids),"tokenizer_matches":tokenizer_matches,
            "corrected":compare(distributions),"stock_raw":compare(raw),"greedy_positions":32,
            "greedy_matching":sum(x==y for a,b in zip(greedy,generated) for x,y in zip(a,b)),
            "exact_greedy_sequences":sum(a==b for a,b in zip(greedy,generated)),
            "scope":"PyTorch FP32 CPU vs F16 GGUF on the pinned local DLL, eight prefixes and four continuations"}
    args.out.write_text(json.dumps(result,indent=2),encoding="utf8");print(json.dumps(result))


if __name__=="__main__":main()
