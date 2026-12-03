"""Admit sealed training-only rows and keep relative mixture weights stable as batches arrive."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import time

HERE=Path(__file__).resolve().parent
def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def read(path):
    return json.loads(path.read_text(encoding="utf8"))
def save(path,data):
    temp=path.with_suffix(".pending");temp.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8");temp.replace(path)

def derive(folder):
    manifest=read(folder/"manifest.json")
    tag=folder.name
    target=HERE/"mixtures"/tag;target.mkdir(parents=True,exist_ok=True)
    splits={}
    for split in ("train","dev"):
        source=folder/(split+".jsonl")
        assert sha(source)==manifest["files"][source.name]
        files={name:target/(split+"-"+name+".jsonl") for name in ("edits","trajectory")}
        tmps={name:path.with_suffix(".partial") for name,path in files.items()}
        with source.open("r",encoding="utf8") as f,tmps["edits"].open("w",encoding="utf8",newline="\n") as a,tmps["trajectory"].open("w",encoding="utf8",newline="\n") as b:
            for line in f:
                r=json.loads(line);action=json.loads(r["response"])["tool"]
                (a if action=="edit" else b).write(line)
        for n,path in files.items():
            if not tmps[n].stat().st_size:raise ValueError("No rows for "+n)
            tmps[n].replace(path)
        splits[split]=files
    return [{"tag":tag+"-"+part,"format":"verified","train":str(splits["train"][part]),"dev":str(splits["dev"][part]),
             "train_sha":sha(splits["train"][part]),"dev_sha":sha(splits["dev"][part]),"weight":0}
            for part in ("edits","trajectory")]

def refresh():
    path=HERE/"registry.json";reg=read(path)
    before=json.dumps(reg,sort_keys=True);specs=reg["pools"];existing={s["tag"] for s in specs}
    for folder in sorted((HERE/"data").glob("v[0-9]*")):
        if folder.name in {"v1","v1-filtered"}:continue
        flag=HERE/"mixtures"/(folder.name+".approved.json")
        if not flag.exists() or folder.name+"-edits" in existing:continue
        assert read(flag)["manifest_sha256"]==sha(folder/"manifest.json")
        specs.extend(derive(folder))
    for receipt in sorted((HERE/"node").glob("mine*/verification.json")):
        name=receipt.parent.name
        if not re.fullmatch(r"mine\d+",name):continue
        tag="node-recovery-"+name[4:]
        if tag in existing:continue
        proof=read(receipt);source=receipt.parent/"verified-replay.jsonl"
        if not proof.get("complete") or proof.get("heldout_used") is not False or not proof.get("verified_replay_rows"):continue
        assert proof["files"]["verified-replay.jsonl"]==sha(source)
        with source.open(encoding="utf8") as f:
            count=sum(1 for line in f if json.loads(line)["parent_train_provenance"])
        assert count==proof["verified_replay_rows"]
        specs.append({"tag":tag,"format":"verified","train":str(source),"train_sha":sha(source),"rows":count,"weight":0})
    retired={"function-synthesis","v1-edits","v1-trajectory","v1-filtered-edits","v1-filtered-trajectory"}
    fresh=[s for s in specs if s["tag"] not in retired and re.fullmatch(r"v\d+(?:-safe)?-edits",s["tag"])]
    nodes=[s for s in specs if s["tag"].startswith("node-recovery-")]
    for entry in nodes:
        if "rows" not in entry:
            with Path(entry["train"]).open(encoding="utf8") as f:entry["rows"]=sum(1 for _ in f)
    nrows=sum(s["rows"] for s in nodes)
    nweight=min(15.,max(3.,nrows/80.)) if nodes else 0.
    fixed={"function-synthesis-screened":(29. if fresh else 55.),"tool-trajectories":(12. if fresh else 40.),
           "verified-edits":(2. if fresh else 5.)}
    for s in specs:
        t=s["tag"]
        if t in retired:s["weight"]=0
        elif t in fixed:s["weight"]=fixed[t]
        elif t.startswith("node-recovery-"):s["weight"]=round(nweight*s["rows"]/nrows,5)
        elif t.endswith("-edits"):s["weight"]=round((100.-sum(fixed.values())-nweight)*.70/len(fresh),5)
        elif t.endswith("-trajectory"):s["weight"]=round((100.-sum(fixed.values())-nweight)*.30/len(fresh),5)
    if before!=json.dumps(reg,sort_keys=True):
        save(path,reg);print("MIXTURE",[(s["tag"],s["weight"]) for s in specs],flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--watch",action="store_true");args=parser.parse_args()
    deadline=read(HERE/"run/clock.json")["deadline_epoch"]
    while time.time()<deadline:
        refresh()
        if not args.watch:break
        time.sleep(30)
