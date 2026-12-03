"""Derive bootstrap line labels from verified train/selection-dev repair pairs."""
from pathlib import Path
import difflib,hashlib,json
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def targets(before,after):
 a=before.splitlines(keepends=True);b=after.splitlines(keepends=True);out=set();rebuilt=[]
 for op,i,j,k,l in difflib.SequenceMatcher(a=a,b=b,autojunk=False).get_opcodes():
  rebuilt.extend(a[i:j] if op=="equal" else b[k:l])
  if op!="equal":out.update(range(i+1,j+1) if j>i else [i+1])
 assert "".join(rebuilt)==after
 return sorted(out)
def main():
 folder=HERE/"pilot-strict";folder.mkdir(exist_ok=False);proof={"files":{},"groups":{},"reference_used_only_for_supervised_labels":True,"primary_target":"strict first changed original line or insertion boundary"}
 for split in ("train","dev"):
  p=ROOT/"training-round08/data/fit-v1"/("cases-"+split+".jsonl");rows=[]
  for line in p.open(encoding="utf8"):
   r=json.loads(line);labels=targets(r["source"],r["reference"]);assert labels and all(1<=i<=len(r["source"].splitlines(keepends=True))+1 for i in labels)
   rows.append({k:r[k] for k in ("id","family","source_identity","split","request","source","tests")} | {"target_lines":[labels[0]],"target_span_lines":labels,"keep":False})
  if split=="train":
   controls=ROOT/"training-round08/data/controls-train.jsonl"
   assert sha(controls)=="36f9716aee56cfa43809a72c88f8df2b9a951e5798c3954181415e779defee9f"
   for line in controls.open(encoding="utf8"):
    r=json.loads(line);rows.append({k:r[k] for k in ("id","family","source_identity","split","request","source","tests")} | {"target_lines":[],"keep":True})
  out=folder/(split+".jsonl");out.write_text("".join(json.dumps(r)+"\n" for r in rows),encoding="utf8");proof["files"][split]={"source":sha(p),"derived":sha(out)};proof["groups"][split]=len(rows)
 proof["complete"]=True;(folder/"proof.json").write_text(json.dumps(proof,indent=2)+"\n");print(json.dumps(proof))
if __name__=="__main__":main()
