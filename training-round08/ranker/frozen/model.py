"""Content-only repair embeddings and a small learned scalar head."""
from pathlib import Path
import contextlib,difflib,hashlib,importlib,json,os
os.environ.update(HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
BASE_SHA="45a30f84a1ca9146c81aa566f9f41b0435487a283234157b8b8c5ddc51646d84"
ADAPTER_SHA="21bfc956b3872c50f634a9d43c82f6a592ffe6d58a4c298a4d9cf8d2776dd1ba"
SERIALIZER="source-diff-budget-v1"

def sha(path):
 with Path(path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def encode_case(token,group,candidate):
 def encode(text):return token.encode(text,add_special_tokens=False)
 def clip(text,budget):
  values=encode(text)
  if len(values)<=budget:return values
  marker=encode("\n[TRUNCATED SOURCE TEXT]\n");left=(budget-len(marker))//2
  return values[:left]+marker+values[-(budget-len(marker)-left):]
 source=group["source"].replace("\r\n","\n");proposed=candidate["source"].replace("\r\n","\n")
 delta="".join(difflib.unified_diff(source.splitlines(keepends=True),proposed.splitlines(keepends=True),fromfile="broken",tofile="candidate",n=2)) if source!=proposed else "[UNCHANGED SOURCE]"
 ids=encode("<bos>Assess a proposed Python repair using only its code and specification.\nRequest:\n")+clip(group["request"],256)+encode("\nBroken source:\n")+clip(source,768)+encode("\nProposed change:\n")
 begin=len(ids);ids+=clip(delta,640);end=len(ids)
 tests=group.get("public_tests",group.get("tests",[]))
 ids+=encode("\nVisible assertions:\n")+clip("\n".join(tests),192)+encode("\nRepair correctness score:")
 if len(ids)>2048 or begin==end:raise ValueError("Serialization budget violation")
 identity=hashlib.sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest()
 return {"ids":ids,"begin":begin,"end":end,"sha256":identity}

def load_backbone(model_path,manifest_path,adapter_path,device):
 import torch
 from transformers import AutoModelForCausalLM,PreTrainedTokenizerFast
 from safetensors.torch import load_file
 manifest=json.loads(Path(manifest_path).read_text())
 for name,info in manifest["files"].items():
  if sha(Path(model_path)/name)!=info["sha256"]:raise ValueError("Base package identity changed")
 if manifest["files"]["model.safetensors"]["sha256"]!=BASE_SHA or sha(adapter_path)!=ADAPTER_SHA:raise ValueError("Wrong base/adapter")
 model=AutoModelForCausalLM.from_pretrained(model_path,local_files_only=True,trust_remote_code=True,dtype=torch.float32).to(device);model.tie_weights()
 weights=load_file(str(adapter_path))
 class Projection(torch.nn.Module):
  def __init__(self,base,a,b):
   super().__init__();self.weight,self.bias=base.weight,base.bias;self.in_features,self.out_features=base.in_features,base.out_features
   self.lora_A=torch.nn.Parameter(a.to(device));self.lora_B=torch.nn.Parameter(b.to(device))
  def forward(self,x):
   f=torch.nn.functional.linear;base=f(x,self.weight,self.bias)
   return base+f(f(x,self.lora_A.to(x.dtype)),self.lora_B.to(x.dtype)).to(base.dtype)
 targets=sorted({name.rsplit(".",1)[0] for name in weights})
 if len(targets)!=80 or len(weights)!=160:raise ValueError("Expected rank-eight adapter")
 for name in targets:
  if not name.startswith("model.trunk.") or name.rsplit(".",1)[-1] not in {"q_proj","v_proj","o_proj","down_proj"}:raise ValueError("Unexpected adapter projection")
  layer=model.get_submodule(name);a,b=weights[name+".lora_A"],weights[name+".lora_B"]
  if a.shape!=(8,layer.in_features) or b.shape!=(layer.out_features,8):raise ValueError("Adapter dimensions changed")
  owner,leaf=name.rsplit(".",1);setattr(model.get_submodule(owner),leaf,Projection(layer,a,b))
 model.requires_grad_(False);model.eval();blocks=importlib.import_module(model.__class__.__module__).set_attention_backend(model,"auto")
 return model,PreTrainedTokenizerFast.from_pretrained(model_path,local_files_only=True),blocks

def embed(model,token,encoded,device,batch_size=4):
 import torch
 outputs=[]
 for start in range(0,len(encoded),batch_size):
  rows=encoded[start:start+batch_size];length=max(len(row["ids"]) for row in rows)
  ids=torch.full((len(rows),length),token.pad_token_id,dtype=torch.long,device=device);mask=torch.zeros_like(ids)
  for i,row in enumerate(rows):ids[i,:len(row["ids"])]=torch.tensor(row["ids"],device=device);mask[i,:len(row["ids"])]=1
  amp=torch.autocast("cuda",dtype=torch.bfloat16) if str(device).startswith("cuda") else contextlib.nullcontext()
  with torch.inference_mode(),amp:
   hidden=model.model(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state
   for i,row in enumerate(rows):outputs.append(torch.cat((hidden[i,len(row["ids"])-1].float(),hidden[i,row["begin"]:row["end"]].float().mean(0))).cpu())
 return torch.stack(outputs)

def make_head(dim):
 import torch
 return torch.nn.Sequential(torch.nn.LayerNorm(dim),torch.nn.Linear(dim,128),torch.nn.SiLU(),torch.nn.Linear(128,1))

def cheap_score(group,candidate):
 import ast
 source=candidate["source"]
 try:ast.parse(source);valid=1.
 except (SyntaxError,ValueError):valid=-1.
 return valid-abs(len(source)-len(group["source"]))/max(1,len(group["source"]))
