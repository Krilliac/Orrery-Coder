"""Reload a local Orrery export and re-evaluate the fixed FineWeb-Edu holdout."""
from pathlib import Path
import json
import sys
import torch

checkout=Path(sys.argv[1]); evidence=Path(sys.argv[2])
sys.path.insert(0,str(checkout))
from orrery.modeling_orrery import OrreryForCausalLM, set_attention_backend
from orrery.data_pipeline import load_val_tokens
from orrery.train_lm import evaluate_val
torch.backends.cuda.matmul.allow_tf32=True
torch.backends.cudnn.allow_tf32=True
val=Path(r"C:\Users\Nathan\Desktop\astra_wt\data\shards_v1\val.bin")
batches=load_val_tokens(val,seq_len=1024,batch_size=16,val_tokens=16384)
checks={}
for tag in sys.argv[3:]:
    r=evidence/tag/"export"
    recorded=json.loads((r/"training_metrics.json").read_text(encoding="utf8"))
    model=OrreryForCausalLM.from_pretrained(r,local_files_only=True).to("cuda")
    assert model.get_input_embeddings().weight is model.get_output_embeddings().weight
    set_attention_backend(model,"cudnn")
    result=evaluate_val(model,batches,torch.device("cuda"))
    delta=abs(result["val_loss"]-recorded["final_val"]["val_loss"])
    assert result["val_tokens"]==recorded["final_val"]["val_tokens"]==16368
    assert delta < .01, (recorded["final_val"],result)
    checks[tag]={"reloaded":result["val_loss"],"recorded":recorded["final_val"]["val_loss"],"absolute_delta":delta,
                 "weights_tied":True,"parameters":sum(x.numel() for x in model.parameters()),"scored_tokens":result["val_tokens"]}
    del model
    torch.cuda.empty_cache()
(evidence/"reloaded-exports.json").write_text(json.dumps(checks,indent=2)+"\n",encoding="utf8")
print(json.dumps(checks))
