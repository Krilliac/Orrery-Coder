"""Small, independently WASI-checked historical bootstrap for repair ranking."""
from pathlib import Path
import hashlib,json,sys,time
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/"repair-round06/eval"))
from build_suite import judge_open,sha
from orrery.tool_protocol import parse_action

def main():
 start=time.monotonic();source=ROOT/"repair-round06/data/fixtures.jsonl"
 assert sha(source)=="96026a460af562595cb90e8e63d2e2826a250b20706697066f4e5d760e0b3d1c"
 judge=judge_open();out={"train":[],"dev":[]}
 try:
  for line in source.open(encoding="utf8"):
   row=json.loads(line)
   if not row["id"].startswith("authored/"):continue
   candidates={row["source"]:False,row["reference"]:True}
   for rejected in row["rejections"]:
    action=parse_action(rejected["response"])
    if action["tool"]!="edit":continue
    old,new=action["args"]["old"],action["args"]["new"]
    if old and row["source"].count(old)==1:candidates[row["source"].replace(old,new,1)]=False
   entries=[]
   for code,label in candidates.items():
    result=judge.check(code,row["tests"]+row["private"])
    assert result["passed"]==label,(row["id"],label)
    entries.append({"source":code,"correct":label})
   entries.sort(key=lambda c:hashlib.sha256(c["source"].encode()).hexdigest())
   out[row["split"]].append({"id":row["id"],"family":row["family"],"source_identity":row["id"],"split":row["split"],"request":row["request"],"source":row["source"],"tests":row["tests"],"candidates":entries})
 finally:judge.close()
 (HERE/"pilot").mkdir(exist_ok=True)
 for split,rows in out.items():(HERE/"pilot"/(split+".jsonl")).write_text("".join(json.dumps(r)+"\n" for r in rows),encoding="utf8")
 proof={"complete":True,"groups":{k:len(v) for k,v in out.items()},"candidates":{k:sum(len(r["candidates"]) for r in v) for k,v in out.items()},"families_disjoint":not({r["family"] for r in out["train"]}&{r["family"] for r in out["dev"]}),"source_sha256":sha(source),"label_execution":"WASI historical training/development assertions; never serialized as features","files":{s:sha(HERE/"pilot"/(s+".jsonl")) for s in out},"seconds":time.monotonic()-start}
 assert proof["families_disjoint"]
 (HERE/"pilot/proof.json").write_text(json.dumps(proof,indent=2)+"\n");print(json.dumps(proof))
if __name__=="__main__":main()
