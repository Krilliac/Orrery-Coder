"""Compare reloaded dense models on the same token IDs, one backbone at a time."""
import argparse
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

os.environ.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", HF_HUB_OFFLINE="1")
import numpy as np
import torch
from transformers import PreTrainedTokenizerFast

HERE=Path(__file__).resolve().parent
WORK=HERE.parents[1]
sys.path.insert(0,str(WORK/"compute-publication05/checkout"))
from orrery.modeling_orrery import OrreryForCausalLM, set_attention_backend
from orrery.posttrain_code import configure_chat_tokenizer, conversation_token_ids

TEXTS=(
    "Write a function that preserves the first occurrence of each input color.",
    "Why does a generator stop producing items after exhaustion?",
    "def center(values):\n    ordered = sorted(values)\n    return ordered[",
    "Find the configured palette width in the project documentation.",
    "What does the verified status of a source tell us about its revision?",
    "A Python function should keep repeated values. Its test received fewer values than expected.",
    "class Rectangle:\n    def area(self):\n        return self.width",
    "Describe the difference between an empty tuple and an empty list.",
)


def load(path, small=False, device="cpu"):
    net=OrreryForCausalLM.from_pretrained(path,dtype=torch.float32,local_files_only=True).to(device).eval()
    net.tie_weights()
    set_attention_backend(net, "math" if device=="cpu" else "cudnn")
    if small:
        spec=importlib.util.spec_from_file_location("r06_adapter",WORK/"repair-round06/experiment.py")
        original=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(original)
        original.apply_adapter(net,WORK/"training-round08/rtx/anchor-pair/line/trained/ordinary-512/repair-adapter.safetensors")
    return net.eval()


@torch.no_grad()
def score(net,ids):
    hidden=net.model(input_ids=ids,use_cache=False).last_hidden_state[:,-1]
    logits=net.lm_head(hidden).float()
    cap=net.config.logit_softcap
    if cap:
        logits=cap*torch.tanh(logits/cap)
    return logits


@torch.no_grad()
def sample(path,small=False):
    net=load(path,small)
    tok=configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(path,local_files_only=True),True)
    logits, outputs, inputs=[],[],[]
    for i,text in enumerate(TEXTS):
        messages=[{"role":"system","content":"You are Orrery, a coding assistant."},{"role":"user","content":text}]
        prefix=conversation_token_ids(tok,messages,True)
        inputs.append(prefix)
        ids=torch.tensor([prefix])
        first=score(net,ids)
        logits.append(first[0].numpy().copy())
        if i in (0,2,4,6):
            tokens=[]
            result=first
            for step in range(8):
                nxt=int(result.argmax())
                tokens.append(nxt)
                if step<7:
                    ids=torch.cat((ids,torch.tensor([[nxt]])),dim=1)
                    result=score(net,ids)
            outputs.append(tokens)
    count=net.parameter_summary()
    del net
    gc.collect()
    return np.stack(logits),outputs,inputs,count


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--grown",type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    started=time.monotonic()
    a,at,ai,_=sample(WORK/"repair-round06/base-release",True)
    b,bt,bi,counts=sample(args.grown)
    assert ai==bi
    aa,bb=torch.from_numpy(a).double(),torch.from_numpy(b).double()
    la,lb=aa.log_softmax(-1),bb.log_softmax(-1)
    delta=(aa-bb).abs()
    data={"counts":counts,"prompt_sha256":hashlib.sha256(json.dumps(ai).encode()).hexdigest(),
          "prompts":len(ai),"top1_equal":int((aa.argmax(-1)==bb.argmax(-1)).sum()),
          "max_logit_diff":float(delta.max()),"mean_kl_nats":float((la.exp()*(la-lb)).sum(-1).mean()),
          "greedy_tokens_equal":sum(x==y for left,right in zip(at,bt) for x,y in zip(left,right)),
          "greedy_tokens":sum(map(len,at)),"small_greedy":at,"grown_greedy":bt,
          "comparison":"real reload, FP32 CPU, wrapped 538M R08 vs merged dense 1B prior to new updates",
          "seconds":time.monotonic()-started}
    (HERE/"PARITY.json").write_text(json.dumps(data,indent=2),encoding="utf8")
    print(json.dumps({k:v for k,v in data.items() if k not in ("small_greedy","grown_greedy")}))
    assert data["top1_equal"]==8 and data["greedy_tokens_equal"]==32 and data["max_logit_diff"]<0.001


if __name__=="__main__":
    main()
