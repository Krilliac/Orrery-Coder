"""Target-free original1-based line scoring, with EOF and separate KEEP."""
from pathlib import Path
import argparse,hashlib,json,math,sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from model import load_backbone,encode_source,embed_sources,make_head,sha,SERIALIZER
def main():
 p=argparse.ArgumentParser();p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--head",type=Path,required=True);p.add_argument("--model",type=Path,required=True);p.add_argument("--manifest",type=Path,required=True);p.add_argument("--adapter",type=Path,required=True);p.add_argument("--device",default="cpu");a=p.parse_args();start=time.monotonic()
 import torch
 from safetensors.torch import load_file
 torch.set_num_threads(1);config=json.loads((a.head/"config.json").read_text())
 if config["serializer"]!=SERIALIZER or sha(a.head/"head.safetensors")!=config["head_sha256"] or config["model_code_sha256"]!=sha(Path(__file__).with_name("model.py")):raise ValueError("Frozen locator changed")
 payload=json.loads(a.input.read_text(encoding="utf8"));rows=payload["groups"] if isinstance(payload,dict) else payload
 if not isinstance(rows,list) or not rows or len({r["id"] for r in rows})!=len(rows):raise ValueError("Expected unique nonempty source cases")
 model,token,blocks=load_backbone(a.model,a.manifest,a.adapter,a.device);head=make_head(config["feature_dim"]).to(a.device);head.load_state_dict(load_file(str(a.head/"head.safetensors")));head.eval();result=[];tokens=0
 for offset in range(0,len(rows),4):
  part=rows[offset:offset+4];encoded=[encode_source(token,{"request":r["request"],"source":r["source"],"tests":r.get("tests",r.get("public_tests",[]))}) for r in part];features=embed_sources(model,token,encoded,a.device,4 if a.device.startswith("cuda") else 1)
  for r,e,x in zip(part,encoded,features):
   with torch.inference_mode():values=head(x.to(a.device)).squeeze(-1).float().cpu().tolist()
   assert len(values)==e["line_count"]+2 and all(math.isfinite(v) for v in values)
   n=e["line_count"];scores=values[:-1];order=sorted(range(1,n+2),key=lambda i:(-scores[i-1],i))
   result.append({"id":r["id"],"input_sha256":sha(a.input),"source_sha256":hashlib.sha256(r["source"].encode("utf8")).hexdigest(),"line_count":n,"location_count":n+1,"scores":scores,"order":order,"keep_score":values[-1],"window_count":len(e["windows"]),"clipped_lines":e["clipped_lines"],"serialized_sha256":e["sha256"]})
   tokens+=sum(len(w["ids"]) for w in e["windows"])
 a.out.parent.mkdir(parents=True,exist_ok=True)
 with a.out.open("x",encoding="utf8") as stream:
  for row in result:stream.write(json.dumps(row)+"\n")
 receipt={"complete":True,"sources":len(rows),"windows":sum(r["window_count"] for r in result),"clipped_sources":sum(bool(r["clipped_lines"]) for r in result),"input_tokens":tokens,"seconds":time.monotonic()-start,"input_sha256":sha(a.input),"output_sha256":sha(a.out),"head_sha256":config["head_sha256"],"config_sha256":sha(a.head/"config.json"),"model_code_sha256":sha(Path(__file__).with_name("model.py")),"score_code_sha256":sha(Path(__file__)),"device":a.device,"attention_blocks":blocks,"reference_or_target_or_execution_outcomes_used":False,"line_contract":"N=splitlines(keepends=True);scores/order1..N+1;KEEP separate"}
 a.out.with_suffix(".receipt.json").write_text(json.dumps(receipt,indent=2)+"\n");print(json.dumps(receipt))
if __name__=="__main__":main()
