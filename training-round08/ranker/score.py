"""Deterministic learned ranking of arbitrary source-only candidate groups."""
from pathlib import Path
import argparse,hashlib,json,os,sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from model import load_backbone,encode_case,embed,make_head,sha,SERIALIZER

def main():
 p=argparse.ArgumentParser();p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--head",type=Path,required=True)
 p.add_argument("--model",type=Path,required=True);p.add_argument("--manifest",type=Path,required=True);p.add_argument("--adapter",type=Path,required=True);p.add_argument("--device",default="cpu");a=p.parse_args()
 start=time.monotonic()
 import torch
 from safetensors.torch import load_file
 torch.set_num_threads(1);torch.manual_seed(808313)
 config=json.loads((a.head/"config.json").read_text());weights=a.head/"head.safetensors"
 if config["serializer"]!=SERIALIZER or config["head_sha256"]!=sha(weights) or config["model_code_sha256"]!=sha(Path(__file__).with_name("model.py")):raise ValueError("Frozen ranker identity changed")
 groups=json.loads(a.input.read_text(encoding="utf8"))
 input_digest=sha(a.input)
 if not isinstance(groups,list) or len({g["id"] for g in groups})!=len(groups):raise ValueError("Expected unique scoring groups")
 for group in groups:
  if not group["candidates"] or len(group["candidates"])>64:raise ValueError("Invalid group size")
  indices=[c.get("index",i) for i,c in enumerate(group["candidates"])]
  if len(set(indices))!=len(indices) or any(type(i)is not int for i in indices):raise ValueError("Candidate indices must be unique integers")
  for candidate in group["candidates"]:
   if not isinstance(candidate["source"],str) or len(candidate["source"])>32768:raise ValueError("Candidate source length")
 model,token,blocks=load_backbone(a.model,a.manifest,a.adapter,a.device)
 encoded=[];metadata=[]
 for group in groups:
  offset=len(encoded);indices=[c.get("index",i) for i,c in enumerate(group["candidates"])]
  encoded.extend(encode_case(token,group,{"source":c["source"]}) for c in group["candidates"]);metadata.append((group["id"],offset,indices))
 unique=[];lookup={};positions=[]
 for row in encoded:
  if row["sha256"] not in lookup:
   lookup[row["sha256"]]=len(unique);unique.append(row)
  positions.append(lookup[row["sha256"]])
 unique_features=embed(model,token,unique,a.device,4 if a.device.startswith("cuda") else 1).to(a.device)
 features=unique_features[torch.tensor(positions,dtype=torch.long,device=a.device)]
 head=make_head(config["feature_dim"]).to(a.device);head.load_state_dict(load_file(str(weights)));head.eval()
 with torch.inference_mode():scores=head(features).squeeze(-1).float().cpu().tolist()
 if not all(torch.isfinite(torch.tensor(scores))):raise ValueError("Nonfinite ranker score")
 a.out.parent.mkdir(exist_ok=True,parents=True)
 with a.out.open("x",encoding="utf8") as stream:
  for identifier,offset,indices in metadata:
   values=scores[offset:offset+len(indices)];order=sorted(range(len(indices)),key=lambda i:(-values[i],indices[i]))
   group=next(g for g in groups if g["id"]==identifier)
   stream.write(json.dumps({"id":identifier,"input_sha256":input_digest,"source_sha256":[hashlib.sha256(c["source"].encode("utf8")).hexdigest() for c in group["candidates"]],"scores":values,"order":[indices[i] for i in order],"serialized_sha256":[row["sha256"] for row in encoded[offset:offset+len(indices)]]})+"\n")
 receipt={"complete":True,"groups":len(groups),"candidates":len(encoded),"unique_serialized_candidates":len(unique),"input_sha256":sha(a.input),"output_sha256":sha(a.out),"head_sha256":sha(weights),"config_sha256":sha(a.head/"config.json"),"score_code_sha256":sha(Path(__file__)),"seconds":time.monotonic()-start,"device":a.device,"attention_blocks":blocks,"execution_results_used":False,"training_labels_used":False}
 a.out.with_suffix(".receipt.json").write_text(json.dumps(receipt,indent=2)+"\n");print(json.dumps(receipt))
if __name__=="__main__":main()
