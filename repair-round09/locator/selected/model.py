"""Original-line-indexed frozen-model features for a learned fault locator."""
from pathlib import Path
import contextlib,hashlib,importlib,json,os
os.environ.update(HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
BASE_SHA="45a30f84a1ca9146c81aa566f9f41b0435487a283234157b8b8c5ddc51646d84";ADAPTER_SHA="21bfc956b3872c50f634a9d43c82f6a592ffe6d58a4c298a4d9cf8d2776dd1ba";SERIALIZER="numbered-lines-window-v1"
def sha(path):
 with Path(path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def load_backbone(model_path,manifest_path,adapter_path,device):
 import torch
 from transformers import AutoModelForCausalLM,PreTrainedTokenizerFast
 from safetensors.torch import load_file
 manifest=json.loads(Path(manifest_path).read_text())
 for name,info in manifest["files"].items():
  if sha(Path(model_path)/name)!=info["sha256"]:raise ValueError("Base package identity changed")
 if manifest["files"]["model.safetensors"]["sha256"]!=BASE_SHA or sha(adapter_path)!=ADAPTER_SHA:raise ValueError("Wrong base/adapter")
 model=AutoModelForCausalLM.from_pretrained(model_path,local_files_only=True,trust_remote_code=True,dtype=torch.float32).to(device);model.tie_weights();weights=load_file(str(adapter_path))
 class Projection(torch.nn.Module):
  def __init__(self,base,a,b):
   super().__init__();self.weight,self.bias=base.weight,base.bias;self.in_features,self.out_features=base.in_features,base.out_features;self.lora_A=torch.nn.Parameter(a.to(device));self.lora_B=torch.nn.Parameter(b.to(device))
  def forward(self,x):
   f=torch.nn.functional.linear;base=f(x,self.weight,self.bias);return base+f(f(x,self.lora_A.to(x.dtype)),self.lora_B.to(x.dtype)).to(base.dtype)
 names=sorted({n.rsplit(".",1)[0] for n in weights})
 if len(names)!=80 or len(weights)!=160:raise ValueError("Adapter shape contract")
 for name in names:
  if not name.startswith("model.trunk.") or name.rsplit(".",1)[-1] not in {"q_proj","v_proj","o_proj","down_proj"}:raise ValueError("Unexpected adapter projection")
  layer=model.get_submodule(name);a,b=weights[name+".lora_A"],weights[name+".lora_B"]
  if a.shape!=(8,layer.in_features) or b.shape!=(layer.out_features,8):raise ValueError("Rank dimensions")
  parent,leaf=name.rsplit(".",1);setattr(model.get_submodule(parent),leaf,Projection(layer,a,b))
 model.requires_grad_(False);model.eval();blocks=importlib.import_module(model.__class__.__module__).set_attention_backend(model,"auto")
 return model,PreTrainedTokenizerFast.from_pretrained(model_path,local_files_only=True),blocks
def encode_source(token,row):
 def enc(text):return token.encode(text,add_special_tokens=False)
 def clip(values,budget):
  if len(values)<=budget:return values
  marker=enc(" [CLIPPED TEXT] ");n=(budget-len(marker))//2;return values[:n]+marker+values[-(budget-len(marker)-n):]
 source=row["source"];lines=source.splitlines(keepends=True);n=len(lines)
 prefix=enc("<bos>Locate a faulty Python source line. Read the specification and code.\nRequest:\n")+clip(enc(row["request"]),256)+enc("\nVisible assertions:\n")+clip(enc("\n".join(row.get("tests",row.get("public_tests",[])))),192)+enc("\nNumbered source:\n")
 budget=2048-len(prefix)-80;line_tokens=[];clipped=[]
 for i,line in enumerate(lines,1):
  values=enc(f"{i}: "+line+("" if line.endswith(("\n","\r")) else "\n"))
  if len(values)>budget:clipped.append(i);values=clip(values,budget)
  line_tokens.append(values)
 windows=[];start=0
 while start<n or not windows:
  ids=prefix.copy();positions=[];end=start
  while end<n and len(ids)+len(line_tokens[end])<=2048-80:
   ids+=line_tokens[end];positions.append((end+1,len(ids)-1));end+=1
  if end==start and end<n:raise ValueError("Window cannot make progress")
  if end==n:
   ids+=enc(f"\n{n+1}: [EOF INSERTION BOUNDARY]\n");positions.append((n+1,len(ids)-1));ids+=enc("[KEEP SOURCE UNCHANGED]\n");positions.append((n+2,len(ids)-1))
  ids+=enc("\nFault location summary:")
  if len(ids)>2048:raise ValueError("Window exceeds model context")
  windows.append({"ids":ids,"positions":positions,"first_line":start+1,"last_line":end})
  if end==n:break
  start=max(start+1,end-2)
 identity=hashlib.sha256(json.dumps([{ "ids":w["ids"],"positions":w["positions"]} for w in windows],separators=(",",":")).encode()).hexdigest()
 return {"line_count":n,"windows":windows,"clipped_lines":clipped,"sha256":identity}
def embed_sources(model,token,encoded,device,batch_size=4):
 import torch
 windows=[(i,w) for i,row in enumerate(encoded) for w in row["windows"]];sums=[{} for _ in encoded];counts=[{} for _ in encoded]
 for start in range(0,len(windows),batch_size):
  part=windows[start:start+batch_size];length=max(len(w["ids"]) for _,w in part);ids=torch.full((len(part),length),token.pad_token_id,dtype=torch.long,device=device);mask=torch.zeros_like(ids)
  for i,(_,w) in enumerate(part):ids[i,:len(w["ids"])]=torch.tensor(w["ids"],device=device);mask[i,:len(w["ids"])]=1
  amp=torch.autocast("cuda",dtype=torch.bfloat16) if str(device).startswith("cuda") else contextlib.nullcontext()
  with torch.inference_mode(),amp:
   hidden=model.model(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state
   for i,(owner,w) in enumerate(part):
    global_h=hidden[i,len(w["ids"])-1].float()
    for line,pos in w["positions"]:
     feature=torch.cat((hidden[i,pos].float(),global_h)).cpu();sums[owner][line]=sums[owner].get(line,0)+feature;counts[owner][line]=counts[owner].get(line,0)+1
 output=[]
 for i,row in enumerate(encoded):
  assert set(sums[i])==set(range(1,row["line_count"]+3))
  output.append(torch.stack([sums[i][line]/counts[i][line] for line in range(1,row["line_count"]+3)]))
 return output
def make_head(dim):
 import torch
 return torch.nn.Sequential(torch.nn.LayerNorm(dim),torch.nn.Linear(dim,128),torch.nn.SiLU(),torch.nn.Linear(128,1))
def cheap_orders(source):
 lines=source.splitlines(keepends=True);n=len(lines);returns=[i for i,l in enumerate(lines,1) if l.lstrip().startswith(("return ","return\n"))];last=[i for i,l in enumerate(lines,1) if l.strip()]
 first=returns[0] if returns else (last[-1] if last else 1);end=last[-1] if last else 1
 return {"first_return":[first]+[i for i in range(1,n+2) if i!=first],"last_line":[end]+[i for i in range(n+1,0,-1) if i!=end]}
