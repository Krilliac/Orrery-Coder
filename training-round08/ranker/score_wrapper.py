"""Format-only groups-object adapter around the unchanged frozen scorer."""
from pathlib import Path
import argparse,hashlib,json,subprocess,sys,tempfile,time

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def groups_of(payload):
 groups=payload.get("groups") if isinstance(payload,dict) else payload
 if not isinstance(groups,list):raise ValueError("Expected list or object with groups list")
 return groups
def main():
 parser=argparse.ArgumentParser();parser.add_argument("--input",type=Path,required=True);parser.add_argument("--out",type=Path,required=True)
 parser.add_argument("--scorer",type=Path,default=Path(__file__).with_name("score.py"));args,extra=parser.parse_known_args()
 started=time.monotonic()
 if args.out.exists():raise FileExistsError(args.out)
 payload=json.loads(args.input.read_text(encoding="utf8"));groups=groups_of(payload);original_sha=sha(args.input)
 args.out.parent.mkdir(parents=True,exist_ok=True)
 with tempfile.TemporaryDirectory(prefix="ranker-format-",dir=args.out.parent) as temp:
  folder=Path(temp);normalized=folder/"groups.json";normalized.write_text(json.dumps(groups,ensure_ascii=False),encoding="utf8")
  assert json.loads(normalized.read_text(encoding="utf8"))==groups
  raw=folder/"raw-scores.jsonl"
  result=subprocess.run([sys.executable,"-I","-u",str(args.scorer),"--input",str(normalized),"--out",str(raw),*extra],capture_output=True,text=True,encoding="utf8",timeout=850)
  if result.returncode:raise RuntimeError(result.stderr[-1800:]+result.stdout[-1000:])
  rows=[json.loads(line) for line in raw.read_text(encoding="utf8").splitlines()]
  assert [row["id"] for row in rows]==[g["id"] for g in groups]
  for row,group in zip(rows,groups):
   assert row["source_sha256"]==[hashlib.sha256(c["source"].encode("utf8")).hexdigest() for c in group["candidates"]]
   row["input_sha256"]=original_sha
  with args.out.open("x",encoding="utf8") as output:
   for row in rows:output.write(json.dumps(row)+"\n")
  core=json.loads(raw.with_suffix(".receipt.json").read_text())
  receipt={**core,"input_sha256":original_sha,"output_sha256":sha(args.out),"format_adapter_only":True,"normalized_groups_sha256":sha(normalized),"core_seconds":core["seconds"],"seconds":time.monotonic()-started,"wrapper_sha256":sha(Path(__file__)),"frozen_scorer_sha256":sha(args.scorer),"group_content_and_order_unchanged":True}
  args.out.with_suffix(".receipt.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf8");print(json.dumps(receipt))
if __name__=="__main__":main()
