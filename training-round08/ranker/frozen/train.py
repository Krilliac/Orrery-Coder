"""Train an actual neural scalar repair ranker on frozen Orrery representations."""
from pathlib import Path
import argparse,hashlib,json,math,os,time,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
os.environ.setdefault("HIP_VISIBLE_DEVICES","1")
from model import load_backbone,encode_case,embed,make_head,cheap_score,sha,SERIALIZER,BASE_SHA,ADAPTER_SHA

def records(path):return [json.loads(line) for line in path.open(encoding="utf8") if line.strip()]

def main():
 parser=argparse.ArgumentParser();parser.add_argument("--model",type=Path,required=True);parser.add_argument("--manifest",type=Path,required=True);parser.add_argument("--adapter",type=Path,required=True)
 parser.add_argument("--train",type=Path,required=True);parser.add_argument("--dev",type=Path,required=True);parser.add_argument("--out",type=Path,required=True);parser.add_argument("--cache",type=Path);parser.add_argument("--device",default="cuda");parser.add_argument("--epochs",type=int,default=60);parser.add_argument("--limit-seconds",type=int,default=900);parser.add_argument("--seed",type=int,default=808313)
 args=parser.parse_args();started=time.monotonic();args.out.mkdir(exist_ok=False,parents=True)
 import torch
 import torch.nn.functional as F
 from safetensors.torch import save_file,load_file
 torch.set_num_threads(1);torch.manual_seed(args.seed)
 sets={"train":records(args.train),"dev":records(args.dev)}
 if {r["source_identity"] for r in sets["train"]}&{r["source_identity"] for r in sets["dev"]}:raise ValueError("Source groups overlap")
 if {r["family"] for r in sets["train"]}&{r["family"] for r in sets["dev"]}:raise ValueError("Normalized families overlap")
 model,token,blocks=load_backbone(args.model,args.manifest,args.adapter,args.device)
 prepared={};all_hashes={};token_count=0;feature_start=time.monotonic()
 for split,groups in sets.items():
  encoded=[];metadata=[];pairs=[]
  for group in groups:
   start=len(encoded);labels=[]
   for candidate in group["candidates"]:
    clean={"request":group["request"],"source":group["source"],"tests":group.get("tests",group.get("public_tests",[]))}
    item=encode_case(token,clean,{"source":candidate["source"]});encoded.append(item);labels.append(bool(candidate["correct"]))
   metadata.append({"id":group["id"],"start":start,"labels":labels,"cheap":[cheap_score(group,c) for c in group["candidates"]]})
   if not any(labels) or all(labels):continue
   pos=[start+i for i,label in enumerate(labels) if label];neg=[start+i for i,label in enumerate(labels) if not label]
   candidates=[(p,n) for p in pos for n in neg]
   candidates.sort(key=lambda pair:hashlib.sha256((encoded[pair[0]]["sha256"]+encoded[pair[1]]["sha256"]).encode()).hexdigest())
   pairs.extend(candidates[:32])
  hashes={row["sha256"] for row in encoded};all_hashes[split]=hashes
  if split=="dev" and hashes&all_hashes["train"]:raise ValueError("Serialized content leak across splits")
  features=[];cached_count=0
  if args.cache and (args.cache/(split+"-features.pt")).exists():
   cache=torch.load(args.cache/(split+"-features.pt"),map_location="cpu",weights_only=True)
   cached_count=len(cache["features"])
   if cache["serialized_hashes"]!=[row["sha256"] for row in encoded[:cached_count]]:raise ValueError("Cached embedding input identity mismatch")
   features.append(cache["features"]);print("CACHE",split,cached_count,flush=True)
  for offset in range(cached_count,len(encoded),4):
   if time.monotonic()-started>args.limit_seconds-120:raise TimeoutError("Feature budget reached")
   features.append(embed(model,token,encoded[offset:offset+4],args.device,4));token_count+=sum(len(e["ids"]) for e in encoded[offset:offset+4])
   if offset%80==0:print("EMBED",split,offset,len(encoded),flush=True)
  tensor=torch.cat(features).to(args.device);prepared[split]={"x":tensor,"pairs":torch.tensor(pairs,dtype=torch.long,device=args.device),"groups":metadata}
  torch.save({"features":tensor.cpu(),"pairs":pairs,"groups":metadata,"serialized_hashes":[e["sha256"] for e in encoded]},args.out/(split+"-features.pt"))
 feature_seconds=time.monotonic()-feature_start
 torch.manual_seed(args.seed)
 head=make_head(prepared["train"]["x"].shape[1]).to(args.device);initial={n:p.detach().clone() for n,p in head.named_parameters()}
 save_file({n:p.cpu().contiguous() for n,p in initial.items()},str(args.out/"untrained-head.safetensors"))
 def evaluate(split,scores=None):
  part=prepared[split]
  with torch.no_grad():values=head(part["x"]).squeeze(-1) if scores is None else scores
  pairs=part["pairs"];difference=values[pairs[:,0]]-values[pairs[:,1]]
  accuracy=float(((difference>0).float()+.5*(difference==0).float()).mean().cpu());loss=float(F.softplus(-difference).mean().cpu())
  passed=0
  for group in part["groups"]:
   start=group["start"];size=len(group["labels"]);index=int(values[start:start+size].argmax().cpu());passed+=group["labels"][index]
  return {"top1":passed,"groups":len(part["groups"]),"oracle_positive_groups":sum(any(g["labels"]) for g in part["groups"]),"rankable_groups":sum(any(g["labels"]) and not all(g["labels"]) for g in part["groups"]),"pair_accuracy":accuracy,"pair_loss":loss}
 null={split:evaluate(split) for split in prepared};controls={}
 for split,part in prepared.items():
  cheap=torch.zeros(len(part["x"]),device=args.device)
  for group in part["groups"]:cheap[group["start"]:group["start"]+len(group["labels"])]=torch.tensor(group["cheap"],device=args.device)
  controls[split]=evaluate(split,cheap)
 optimizer=torch.optim.AdamW(head.parameters(),lr=1e-3,weight_decay=.01,foreach=False)
 history=[];best=None;stale=0;train_start=time.monotonic();steps=0
 for epoch in range(args.epochs+1):
  if epoch:
   pairs=prepared["train"]["pairs"];order=torch.randperm(len(pairs),device=args.device)
   for offset in range(0,len(order),64):
    selected=pairs[order[offset:offset+64]];positive=head(prepared["train"]["x"][selected[:,0]]).squeeze(-1);negative=head(prepared["train"]["x"][selected[:,1]]).squeeze(-1)
    loss=F.softplus(-(positive-negative)).mean()+.25*(F.softplus(-positive).mean()+F.softplus(negative).mean())
    optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True);optimizer.step();steps+=1
  metrics={split:evaluate(split) for split in prepared};record={"epoch":epoch,"metrics":metrics};history.append(record)
  value=metrics["dev"];key=(value["top1"],value["pair_accuracy"],-value["pair_loss"])
  if epoch>0 and (best is None or key>best):
   best=key;stale=0;save_file({n:p.detach().cpu().contiguous() for n,p in head.state_dict().items()},str(args.out/"head.safetensors"));chosen=record
  else:stale+=1
  print("EPOCH",epoch,json.dumps(metrics),flush=True)
  if stale>=10 or time.monotonic()-started>args.limit_seconds-5:break
 if str(args.device).startswith("cuda"):torch.cuda.synchronize()
 delta=sum(float((p.detach()-initial[n]).square().sum().cpu()) for n,p in head.named_parameters())**.5
 selected_state=load_file(str(args.out/"head.safetensors"));selected_delta=sum(float((selected_state[n]-initial[n].cpu()).square().sum()) for n in initial)**.5
 config={"format":"orrery-repair-ranker-v1","serializer":SERIALIZER,"feature_dim":prepared["train"]["x"].shape[1],"hidden_dim":128,"base_sha256":BASE_SHA,"adapter_sha256":ADAPTER_SHA,"model_code_sha256":sha(Path(__file__).with_name("model.py")),"head_sha256":sha(args.out/"head.safetensors"),"seed":args.seed,"snapshot_epoch":chosen["epoch"],"snapshot_rule":"trained epochs only; dev top1, then pair accuracy, then lower pair loss; earliest exact tie","input_hashes":{"train":sha(args.train),"dev":sha(args.dev)}}
 (args.out/"config.json").write_text(json.dumps(config,indent=2)+"\n")
 result={"complete":True,"trainable_parameters":sum(p.numel() for p in head.parameters()),"optimizer_steps":steps,"head_delta_l2":delta,"selected":chosen,"null_untrained":null,"cheap_control":controls,"history":history,"groups":{s:len(v["groups"]) for s,v in prepared.items()},"candidates":{s:len(v["x"]) for s,v in prepared.items()},"pairs":{s:len(v["pairs"]) for s,v in prepared.items()},"input_tokens":token_count,"feature_seconds":feature_seconds,"training_seconds":time.monotonic()-train_start,"worker_seconds":time.monotonic()-started,"device":torch.cuda.get_device_name(0) if str(args.device).startswith("cuda") else "cpu","torch":torch.__version__,"hip":torch.version.hip,"backend":"auto","attention_blocks":blocks,"peak_allocated_bytes":torch.cuda.max_memory_allocated() if str(args.device).startswith("cuda") else 0,"config_sha256":sha(args.out/"config.json"),"head_sha256":sha(args.out/"head.safetensors"),"feature_inputs_exclude_labels":True}
 result.update(selected_head_delta_l2=selected_delta,untrained_head_sha256=sha(args.out/"untrained-head.safetensors"),cache_source=str(args.cache) if args.cache else None)
 (args.out/"training.json").write_text(json.dumps(result,indent=2)+"\n");print("COMPLETE",json.dumps({k:v for k,v in result.items() if k!="history"}),flush=True)
if __name__=="__main__":main()
