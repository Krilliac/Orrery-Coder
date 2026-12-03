"""Screen warm replay using only public exclusion metadata from the sealed training corpus."""
import hashlib
import json
from pathlib import Path
import re

HERE=Path(__file__).resolve().parent


def main():
    data=HERE/"data/v1"
    metadata=json.loads((data/"manifest.json").read_text(encoding="utf8"))
    pattern=re.compile(metadata["scope_exclusion_regex"],re.IGNORECASE)
    dev_path=data/"tool-dev.jsonl"
    dev_family={json.loads(line)["family"] for line in dev_path.read_text(encoding="utf8").splitlines()}
    old=HERE/"rtx/replay";out=HERE/"rtx/screened-replay";out.mkdir(exist_ok=False)
    receipts={}
    for name in ("replay","controls"):
        source=old/(name+".jsonl");target=out/source.name;counts={"kept":0,"excluded":0}
        with source.open(encoding="utf8") as infile,target.open("x",encoding="utf8",newline="\n") as outfile:
            for line in infile:
                row=json.loads(line);parts=[row["family"]]
                for m in row["messages"]:
                    if m["role"]=="user":parts.append(m["content"])
                    elif m["role"]=="tool":
                        parts.extend(re.findall(r"\bdef\s+(\w+)\(",m["content"]))
                if row["family"] in dev_family or pattern.search(" ".join(parts).replace("_"," ")):
                    counts["excluded"]+=1;continue
                outfile.write(line);counts["kept"]+=1
        if not counts["kept"]:raise ValueError("No retained rows for "+name)
        counts["sha256"]=hashlib.sha256(target.read_bytes()).hexdigest()
        receipts[name]=counts
    (out/"manifest.json").write_text(json.dumps(receipts,indent=2)+"\n",encoding="utf8")
    print(receipts)


if __name__=="__main__":main()
