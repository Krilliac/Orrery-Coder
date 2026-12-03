"""Make one atomic change to the approved, checksum-bound training pool registry."""
import argparse
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--tag",required=True)
    p.add_argument("--train",type=Path,required=True);p.add_argument("--dev",type=Path)
    p.add_argument("--format",choices=["synthesis","tool-replay","verified"],required=True)
    p.add_argument("--weight",type=float,required=True)
    p.add_argument("--weights",type=json.loads,default={})
    a=p.parse_args();path=HERE/"registry.json"
    registry=json.loads(path.read_text()) if path.exists() else {"pools":[]}
    if a.tag in {r["tag"] for r in registry["pools"]}:raise ValueError("Tag already exists")
    for r in registry["pools"]:
        if r["tag"] in a.weights:r["weight"]=a.weights[r["tag"]]
    spec={"tag":a.tag,"format":a.format,"train":str(a.train.resolve()),"train_sha":sha(a.train),"weight":a.weight}
    if a.dev:spec.update(dev=str(a.dev.resolve()),dev_sha=sha(a.dev))
    registry["pools"].append(spec)
    tmp=path.with_suffix(".partial");tmp.write_text(json.dumps(registry,indent=2)+"\n",encoding="utf8");tmp.replace(path)
    print(a.tag,spec["train_sha"])

if __name__=="__main__":main()
