"""Time the same disposable full-gradient updates used for the independent RX measurement."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
os.environ.update(OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",HF_HUB_OFFLINE="1")
import torch
HERE=Path(__file__).resolve().parent
ROUND=HERE.parent
sys.path.insert(0,str(ROUND.parent/"compute-publication05/checkout"))
from orrery.modeling_orrery import OrreryForCausalLM,set_attention_backend
from orrery.posttrain_code import collate_examples
from orrery.posttrain_preferences import sequence_logprobs

def main():
    path=ROUND/"node/fullgrad-input.json";raw=path.read_bytes()
    row=json.loads(raw);model=ROUND/"base-1b"
    if hashlib.sha256((model/"growth.json").read_bytes()).hexdigest()!=row["root_growth_sha256"]:
        raise ValueError("Wrong resource-model checkpoint")
    torch.set_num_threads(2)
    net=OrreryForCausalLM.from_pretrained(model,dtype=torch.float32,local_files_only=True).to("cuda")
    set_attention_backend(net,"cudnn");net.tie_weights();net.requires_grad_(True).train()
    net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    opt=torch.optim.Adafactor(net.parameters(),lr=.00035,foreach=False)
    batch=collate_examples([row],net.config.pad_token_id,torch.device("cuda"),causal_right_padding=True)
    records=[]
    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
    for i in range(4):
        begin=time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16,cache_enabled=False):
            loss=-sequence_logprobs(net,batch,64).sum()/row["target_tokens"]
        loss.backward()
        n=sum(p.numel() for p in net.parameters() if p.grad is not None)
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,foreach=False,error_if_nonfinite=True)
        opt.step();torch.cuda.synchronize()
        records.append({"step":i+1,"seconds":time.perf_counter()-begin,"loss":float(loss.detach()),"grad_norm":float(norm),"parameters_with_grad":n})
    result={"device":torch.cuda.get_device_name(),"root_growth_sha256":row["root_growth_sha256"],"input_sha256":hashlib.sha256(raw).hexdigest(),
            "input_tokens":len(row["input_ids"]),"target_tokens":row["target_tokens"],"dtype":"FP32 weights/grad; BF16 autocast",
            "attention_backend":"cuDNN","optimizer":"Adafactor lr=.00035, foreach=False","torch":torch.__version__,
            "records":records,"mean_measured_step_seconds":sum(r["seconds"] for r in records[1:])/3,
            "peak_allocated_bytes":torch.cuda.max_memory_allocated(),"weights_persisted":False}
    (HERE/"MATCHED-RTX.json").write_text(json.dumps(result,indent=2),encoding="utf8");print(json.dumps(result))

if __name__=="__main__":main()
