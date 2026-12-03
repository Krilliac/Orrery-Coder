"""Isolate adapter merging and the missing GGUF softcap, without writing a model or starting a server."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import torch
from transformers import PreTrainedTokenizerFast

HERE=Path(__file__).resolve().parent;THREAD=HERE.parent

@torch.inference_mode()
def main():
    source=THREAD/"compute-publication05/checkout";base=THREAD/"repair-round06/base-release"
    adapter=THREAD/"training-round08/rtx/anchor-pair/line/trained/ordinary-512/repair-adapter.safetensors"
    sys.path.insert(0,str(source))
    from orrery.modeling_orrery import OrreryForCausalLM,set_attention_backend
    from orrery.posttrain_code import configure_chat_tokenizer,conversation_token_ids
    spec=importlib.util.spec_from_file_location("previous",THREAD/"repair-round06/experiment.py")
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    assert old.digest(base/"model.safetensors")==old.EXPECTED
    model=OrreryForCausalLM.from_pretrained(base,dtype=torch.float32,local_files_only=True).to("cuda").eval()
    model.tie_weights();set_attention_backend(model,"cudnn");old.apply_adapter(model,adapter)
    tok=configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(base,local_files_only=True),True)
    cases=json.loads((HERE/"eval/dev/prepared-public.json").read_text(encoding="utf8"))
    inputs=[torch.tensor([conversation_token_ids(tok,r["messages"],True)],device="cuda") for r in cases]
    cap=model.config.logit_softcap;assert cap==30
    def logits(ids):
        with torch.autocast("cuda",dtype=torch.bfloat16):
            h=model.model(input_ids=ids,use_cache=False).last_hidden_state
            raw=model.lm_head(h[:,-1:])
            bounded=cap*torch.tanh(raw/cap)
        return bounded.flatten().float().cpu(),raw.flatten().float().cpu()
    before=[logits(x) for x in inputs]
    # FP32 delta is folded once into each original dense projection before format conversion.
    count=0
    for name,layer in list(model.named_modules()):
        if not(hasattr(layer,"lora_A") and hasattr(layer,"lora_B")):continue
        parent,leaf=name.rsplit(".",1)
        merged=torch.nn.Linear(layer.in_features,layer.out_features,bias=layer.bias is not None,
                               device=layer.weight.device,dtype=torch.float32)
        merged.weight.copy_(layer.weight+layer.scale*(layer.lora_B@layer.lora_A))
        if layer.bias is not None:merged.bias.copy_(layer.bias)
        setattr(model.get_submodule(parent),leaf,merged);count+=1
    assert count==80
    after=[logits(x) for x in inputs]
    def compare(left,right):
        kl=[];delta=[]
        for a,b in zip(left,right):
            pa=a.log_softmax(0);pb=b.log_softmax(0)
            kl.append(float((pa.exp()*(pa-pb)).sum()));delta.append(float((pa.exp()-pb.exp()).abs().max()))
        return {"top1_same":sum(int(a.argmax()==b.argmax()) for a,b in zip(left,right)),
                "mean_KL_nats":sum(kl)/len(kl),"maximum_probability_difference":max(delta)}
    info={"cases":len(inputs),"dense_projections_merged":count,"base_sha256":old.EXPECTED,"adapter_sha256":old.digest(adapter),
        "device":torch.cuda.get_device_name(0),"merged_vs_wrapped_BF16":compare([x[0] for x in before],[x[0] for x in after]),
        "softcap30_vs_uncapped_after_merge":compare([x[0] for x in after],[x[1] for x in after]),
        "scope":"PyTorch last-prompt-position probes. No GGUF quantization, loader parity or Sonder generation was measured."}
    (HERE/"GGUF-WEIGHT-CHECK.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf8");print(json.dumps(info))

if __name__=="__main__":main()
