"""Listwise learned source-line localization on frozen Orrery features."""
from pathlib import Path
import argparse,json,os,sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent));os.environ.setdefault("HIP_VISIBLE_DEVICES","1")
from model import load_backbone,encode_source,embed_sources,make_head,cheap_orders,sha,SERIALIZER,BASE_SHA,ADAPTER_SHA
from baselines import cheap_orders
def read(path):return [json.loads(line) for line in path.open(encoding="utf8") if line.strip()]
def main():
 p=argparse.ArgumentParser();p.add_argument("--model",type=Path,required=True);p.add_argument("--manifest",type=Path,required=True);p.add_argument("--adapter",type=Path,required=True);p.add_argument("--train",type=Path,required=True);p.add_argument("--dev",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--cache",type=Path);p.add_argument("--device",default="cuda");p.add_argument("--epochs",type=int,default=80);p.add_argument("--seed",type=int,default=909313);p.add_argument("--limit-seconds",type=int,default=1200);a=p.parse_args();started=time.monotonic();a.out.mkdir(parents=True,exist_ok=False)
 import torch
 from safetensors.torch import save_file,load_file
 torch.set_num_threads(1);torch.manual_seed(a.seed);rows={"train":read(a.train),"dev":read(a.dev)}
 for key in ("family","source_identity"):
  assert not({r[key] for r in rows["train"]}&{r[key] for r in rows["dev"]}),"Train/dev overlap"
 model,token,blocks=load_backbone(a.model,a.manifest,a.adapter,a.device);prepared={};feature_start=time.monotonic();tokens=0;window_count=0;clipped=0;cached_counts={}
 for split,cases in rows.items():
  features=[];metadata=[];hashes=[];cached=0
  if a.cache and (a.cache/(split+"-features.pt")).exists():
   cache=torch.load(a.cache/(split+"-features.pt"),map_location="cpu",weights_only=True);cached=len(cache["groups"])
   encoded_prefix=[encode_source(token,{k:r[k] for k in ("request","source","tests")}) for r in cases[:cached]]
   assert [e["sha256"] for e in encoded_prefix]==cache["hashes"],"Cached source feature identity mismatch"
   for r,g in zip(cases[:cached],cache["groups"]):
    expected=[g["line_count"]+1] if r.get("keep",False) else [int(i)-1 for i in r["target_lines"]]
    assert r["id"]==g["id"] and expected==g["targets"],"Cached label identity mismatch"
   features=[cache["features"]];metadata=cache["groups"];hashes=cache["hashes"];print("CACHE",split,cached,flush=True)
  cached_counts[split]=cached
  for offset in range(cached,len(cases),4):
   if time.monotonic()-started>a.limit_seconds-120:raise TimeoutError("Feature budget")
   part=cases[offset:offset+4];encoded=[encode_source(token,{k:r[k] for k in ("request","source","tests")}) for r in part];vectors=embed_sources(model,token,encoded,a.device,4)
   for r,e,x in zip(part,encoded,vectors):
    n=e["line_count"];keep=bool(r.get("keep",False));targets=[n+1] if keep else [int(line)-1 for line in r["target_lines"]]
    assert targets and (keep or all(0<=t<=n for t in targets))
    assert keep or len(targets)==1,"Primary target is strict first changed line"
    metadata.append({"id":r["id"],"offset":sum(len(f) for f in features),"size":len(x),"line_count":n,"targets":targets,"keep":keep,"cheap":cheap_orders(r["source"]),"windows":len(e["windows"]),"clipped_lines":e["clipped_lines"]});features.append(x);hashes.append(e["sha256"])
    tokens+=sum(len(w["ids"]) for w in e["windows"]);window_count+=len(e["windows"]);clipped+=bool(e["clipped_lines"])
   if offset%80==0:print("EMBED",split,offset,len(cases),flush=True)
  tensor=torch.cat(features).to(a.device);prepared[split]={"x":tensor,"groups":metadata,"hashes":hashes}
  torch.save({"features":tensor.cpu(),"groups":metadata,"hashes":hashes},a.out/(split+"-features.pt"))
 assert not(set(prepared["train"]["hashes"])&set(prepared["dev"]["hashes"])),"Serialized input leak"
 feature_seconds=time.monotonic()-feature_start;torch.manual_seed(a.seed);head=make_head(prepared["train"]["x"].shape[1]).to(a.device);initial={n:v.detach().clone() for n,v in head.state_dict().items()}
 def evaluate(split):
  with torch.no_grad():all_scores=head(prepared[split]["x"]).squeeze(-1)
  top1=top2=broken=kept=working=0;losses=[];cheap={name:{"top1":0,"top2":0} for name in ("first_return_or_eof","last_nonblank","return_then_last")}
  for g in prepared[split]["groups"]:
   s=all_scores[g["offset"]:g["offset"]+g["size"]];losses.append(torch.logsumexp(s,0)-torch.logsumexp(s[g["targets"]],0));order=torch.argsort(s[:-1],descending=True,stable=True).cpu().tolist()
   if g["keep"]:working+=1;kept+=int(float(s[-1].cpu())>=float(s[:-1].max().cpu()));continue
   broken+=1;top1+=order[0] in g["targets"];top2+=any(i in g["targets"] for i in order[:2])
   for name,ranking in g["cheap"].items():cheap[name]["top1"]+=ranking[0]-1 in g["targets"];cheap[name]["top2"]+=any(i-1 in g["targets"] for i in ranking[:2])
  return {"broken":broken,"top1":top1,"top2":top2,"working":working,"keep_correct":kept,"list_loss":float(torch.stack(losses).mean().cpu()),"cheap":cheap}
 null={s:evaluate(s) for s in prepared};optimizer=torch.optim.AdamW(head.parameters(),lr=1e-3,weight_decay=.01,foreach=False);history=[];best=None;stale=0;updates=0;train_start=time.monotonic()
 for epoch in range(1,a.epochs+1):
  groups=prepared["train"]["groups"];order=torch.randperm(len(groups)).tolist()
  for start in range(0,len(order),16):
   losses=[]
   for index in order[start:start+16]:
    g=groups[index];s=head(prepared["train"]["x"][g["offset"]:g["offset"]+g["size"]]).squeeze(-1);losses.append(torch.logsumexp(s,0)-torch.logsumexp(s[g["targets"]],0))
   loss=torch.stack(losses).mean();optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True);optimizer.step();updates+=1
  metrics={s:evaluate(s) for s in prepared};record={"epoch":epoch,"metrics":metrics};history.append(record);dev=metrics["dev"];key=(dev["top1"],dev["top2"],dev["keep_correct"],-dev["list_loss"])
  if best is None or key>best:best=key;chosen=record;stale=0;save_file({n:v.detach().cpu().contiguous() for n,v in head.state_dict().items()},str(a.out/"head.safetensors"))
  else:stale+=1
  print("EPOCH",epoch,json.dumps(metrics),flush=True)
  if stale>=10 or time.monotonic()-started>a.limit_seconds-10:break
 selected=load_file(str(a.out/"head.safetensors"));delta=sum(float((selected[n]-initial[n].cpu()).square().sum()) for n in selected)**.5
 config={"format":"orrery-line-locator-v1","serializer":SERIALIZER,"feature_dim":prepared["train"]["x"].shape[1],"hidden_dim":128,"base_sha256":BASE_SHA,"adapter_sha256":ADAPTER_SHA,"model_code_sha256":sha(Path(__file__).with_name("model.py")),"head_sha256":sha(a.out/"head.safetensors"),"seed":a.seed,"selected_epoch":chosen["epoch"],"selection":"dev strict top1, top2, keep correctness, lower list loss, earliest tie","input_hashes":{"train":sha(a.train),"dev":sha(a.dev)},"line_semantics":"1..N original lines;N+1EOF;KEEP separate"}
 (a.out/"config.json").write_text(json.dumps(config,indent=2)+"\n")
 result={"complete":True,"selected":chosen,"null_untrained":null,"history":history,"trainable_parameters":sum(v.numel() for v in head.parameters()),"updates":updates,"selected_delta_l2":delta,"groups":{s:len(v["groups"]) for s,v in prepared.items()},"input_tokens":tokens,"source_windows":window_count,"clipped_sources":clipped,"feature_seconds":feature_seconds,"head_training_and_validation_seconds":time.monotonic()-train_start,"worker_seconds":time.monotonic()-started,"head_sha256":config["head_sha256"],"config_sha256":sha(a.out/"config.json"),"device":torch.cuda.get_device_name(0) if a.device.startswith("cuda") else "cpu","torch":torch.__version__,"hip":torch.version.hip,"peak_allocated_bytes":torch.cuda.max_memory_allocated() if a.device.startswith("cuda") else 0,"attention_blocks":blocks,"input_features_exclude_targets":True}
 result["cached_sources"]=cached_counts;result["cache_source"]=str(a.cache) if a.cache else None
 (a.out/"training.json").write_text(json.dumps(result,indent=2)+"\n");print("COMPLETE",json.dumps({k:v for k,v in result.items() if k!="history"}),flush=True)
if __name__=="__main__":main()
