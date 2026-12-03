"""Measure one actual full-model training step before reserving the longer GPU run."""
import json
import os
from pathlib import Path
import sys
import time
os.environ.update(OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",HF_HUB_OFFLINE="1")
import torch
from transformers import PreTrainedTokenizerFast
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"compute-publication05/checkout"))
from orrery.modeling_orrery import OrreryForCausalLM,set_attention_backend
from orrery.posttrain_code import configure_chat_tokenizer,encode_conversation,collate_examples
from orrery.posttrain_preferences import sequence_logprobs

if __name__=="__main__":
    start=time.monotonic()
    path=ROOT/"orrery-round11/base-1b"
    torch.set_num_threads(2)
    tok=configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(path,local_files_only=True),True)
    with (ROOT/"orrery-round10/learning/data/train.jsonl").open(encoding="utf8") as f:
        row=json.loads(f.readline())
    example=encode_conversation(tok,row["messages"],row["response"],1152,tool_mode=True)
    net=OrreryForCausalLM.from_pretrained(path,dtype=torch.float32,local_files_only=True).to("cuda")
    net.tie_weights()
    net.requires_grad_(True).train()
    net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    set_attention_backend(net,"cudnn")
    opt=torch.optim.Adafactor(net.parameters(),lr=.00035,foreach=False)
    batch=collate_examples([example],tok.pad_token_id,torch.device("cuda"),causal_right_padding=True)
    with torch.autocast("cuda",dtype=torch.bfloat16,cache_enabled=False):
        loss=-sequence_logprobs(net,batch,64).sum()/example["target_tokens"]
    loss.backward()
    params=sum(p.numel() for p in net.parameters() if p.grad is not None)
    norm=float(torch.nn.utils.clip_grad_norm_(net.parameters(),1.,foreach=False,error_if_nonfinite=True))
    opt.step()
    torch.cuda.synchronize()
    result={"gpu":torch.cuda.get_device_name(),"physical_parameters":sum(p.numel() for p in net.parameters()),
            "parameters_with_grad":params,"supervised_tokens":example["target_tokens"],"input_tokens":len(example["input_ids"]),
            "loss":float(loss.detach()),"gradient_norm":norm,"peak_allocated_bytes":torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes":torch.cuda.max_memory_reserved(),"seconds":time.monotonic()-start,
            "steps":1,"persisted_weights":False}
    (path.parent/"growth/RESOURCE-PROBE.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(json.dumps(result),flush=True)
