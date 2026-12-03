"""Verify both blind-final worker receipts before the single confirmation invocation."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent

def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def read(p):return json.loads(p.read_text(encoding="utf8"))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--starting",type=Path,required=True);p.add_argument("--selected",type=Path,required=True)
    args=p.parse_args();root=HERE/"eval"
    lock=root/"model-selection.json";selection=read(lock)["selected_label"];audit=read(HERE/"dev-weights-audit.json")
    assert audit["selection_sha256"]==sha(lock) and selection==audit["selected"]
    public=root/"final-prompts-export.json";ids=[r["id"] for r in read(public)]
    assert len(ids)==len(set(ids))==24 and sha(public)==audit["final_public_sha256"]
    identity={}
    for label,candidates in (("start",args.starting),(selection,args.selected)):
        rec=read(candidates.parent/"generation.json")
        assert rec["complete"] and rec["split"]=="final" and rec["tasks"]==24 and not rec["bounded_stop"]
        assert rec["input_sha256"]==sha(public) and rec["candidate_sha256"]==sha(candidates)
        assert rec["adapter_sha256"]==audit["checks"][label]["adapter_sha256"]
        rows=[json.loads(line) for line in candidates.read_text(encoding="utf8").splitlines()]
        assert [r["id"] for r in rows]==ids and all(len(r["candidates"])==4 for r in rows)
        identity[label]={k:rec.get(k) for k in ("weights_sha256","worker_sha256","device","master_dtype","autocast_dtype",
            "attention_blocks","input_sha256")}
    if selection=="start":assert sha(args.starting)==sha(args.selected)
    else:assert identity["start"]==identity[selection]
    dest=root/"confirmation"
    subprocess.run([sys.executable,"-B",str(root/"score.py"),"confirm","--lock",str(lock),"--starting",
        str(args.starting),"--selected",str(args.selected),"--out",str(dest)],check=True)
    subprocess.run([sys.executable,"-B",str(root/"sensitivity.py"),"--confirmation",str(dest),
        "--out",str(dest/"sensitivity.json")],check=True)

if __name__=="__main__":main()
