"""No-model, no-outcome audit of frozen ranking output identities and ordering."""
from pathlib import Path
import hashlib,json,math
HERE=Path(__file__).resolve().parent
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def main():
 seal=json.loads((HERE/"frozen/seal.json").read_text())
 for name,digest in seal["files"].items():assert sha(HERE/"frozen"/name)==digest
 assert sha(HERE/"model.py")==seal["files"]["model.py"] and sha(HERE/"score.py")==seal["files"]["score.py"]
 tasks=[("dev-start-frozen",HERE.parent/"eval/dev-start-pools/ranker-input.json"),("indomain-frozen",HERE.parent/"data/indomain-input.json"),("final-start-frozen",HERE.parent/"confirmation/start/pools/ranker-input.json")]
 results=[]
 for tag,input_path in tasks:
  raw=json.loads(input_path.read_text(encoding="utf8"));groups=raw["groups"] if isinstance(raw,dict) else raw
  path=HERE/(tag+"-scores.jsonl");rows=[json.loads(line) for line in path.read_text(encoding="utf8").splitlines()];receipt=json.loads(path.with_suffix(".receipt.json").read_text())
  assert receipt["output_sha256"]==sha(path) and receipt["input_sha256"]==sha(input_path)
  assert receipt["head_sha256"]==seal["files"]["head.safetensors"] and receipt["score_code_sha256"]==seal["files"]["score.py"]
  assert [r["id"] for r in rows]==[g["id"] for g in groups]
  for row,group in zip(rows,groups):
   expected_hashes=[hashlib.sha256(c["source"].encode("utf8")).hexdigest() for c in group["candidates"]]
   indices=[c.get("index",i) for i,c in enumerate(group["candidates"])]
   assert row["input_sha256"]==sha(input_path) and row["source_sha256"]==expected_hashes
   assert len(row["scores"])==len(indices) and all(type(value) in (int,float) and math.isfinite(value) for value in row["scores"])
   expected=sorted(range(len(indices)),key=lambda i:(-row["scores"][i],indices[i]))
   assert row["order"]==[indices[i] for i in expected]
  results.append({"tag":tag,"groups":len(groups),"candidates":sum(len(g["candidates"]) for g in groups),"input_sha256":sha(input_path),"output_sha256":sha(path),"source_and_index_alignment_verified":True,"seconds":receipt["seconds"]})
 result={"complete":True,"frozen_package_unchanged":True,"frozen_seal_sha256":sha(HERE/"frozen/seal.json"),"checks":results,"hidden_labels_or_execution_outcomes_accessed":False}
 (HERE/"OUTPUT-VERIFICATION.json").write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result))
if __name__=="__main__":main()
