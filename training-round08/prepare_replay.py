"""Prepare compact train-only replay and already-correct controls from the completed round."""
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"training-round07"


def rows(path):
    with path.open(encoding="utf8") as stream:
        for line in stream:yield json.loads(line)


def write(path,items):
    seen=set();count=0
    with path.open("x",encoding="utf8",newline="\n") as f:
        for r in items:
            key=json.dumps([r["messages"],r["response"]],sort_keys=True,ensure_ascii=False)
            if key in seen:continue
            seen.add(key);f.write(json.dumps({"id":r["id"],"family":r["family"],"messages":r["messages"],
                    "response":r["response"]},ensure_ascii=False)+"\n");count+=1
    return {"count":count,"sha256":hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    out=HERE/"rtx/replay";out.mkdir(parents=True,exist_ok=False)
    pools=json.loads((OLD/"registry.json").read_text())["pools"]
    replay=[]
    for s in pools:
        if not s["tag"].startswith("node-recovery-") or s["weight"]<=0:continue
        path=Path(s["train"]);assert hashlib.sha256(path.read_bytes()).hexdigest()==s["train_sha"]
        replay.extend(rows(path))
    controls=[]
    for tag in ("v1-safe","v2"):
        controls.extend(r for r in rows(OLD/"data"/tag/"train.jsonl") if r["origin"]=="fresh_verified_correct_final")
    controls.sort(key=lambda r:hashlib.sha256(r["id"].encode()).digest())
    assert len(controls)>128 and len(replay)>900
    r6=HERE.parent/"repair-round06/data/dev.jsonl"
    pilot_dev=[{**r,"response":r["chosen"]} for r in rows(r6)]
    result={"replay":write(out/"replay.jsonl",replay),"controls":write(out/"controls.jsonl",controls[:256]),
        "pilot_dev":write(out/"pilot-dev.jsonl",pilot_dev)}
    (out/"manifest.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(result)


if __name__=="__main__":main()
