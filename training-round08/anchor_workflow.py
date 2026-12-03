"""Test the fixed context-length intervention without reopening the primary model choice."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"repair-round06"
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text(encoding="utf8"))

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--python",type=Path,required=True);a=ap.parse_args()
    trained=HERE/"rtx/anchor-pair";cases=HERE/"data/anchor-followup";out=HERE/"anchor-confirmation"
    deadline=time.monotonic()+2100
    while time.monotonic()<deadline and not (trained/"line/trained/complete.json").exists():time.sleep(5)
    dirs={"start":OLD/"trained","short":trained/"short/trained/ordinary-512","line":trained/"line/trained/ordinary-512"}
    receipts={k:read(v/"training.json") for k,v in dirs.items()}
    assert receipts["short"]["id_schedule_sha256"]==receipts["line"]["id_schedule_sha256"]
    assert read(trained/"short/trained/complete.json")["complete"] and read(trained/"line/trained/complete.json")["complete"]
    assert receipts["short"]["step"]==receipts["line"]["step"]==512
    public=cases/"public.json"
    rows=read(public)
    assert len(rows)==28 and len({r["family"] for r in rows})==28
    assert all(not ({"extra_tests","hidden","reference","response"}&row.keys()) for row in rows)
    out.mkdir(exist_ok=False)
    lock={"public_sha256":sha(public),"id_schedule_sha256":receipts["short"]["id_schedule_sha256"],
          "adapters":{k:sha(v/"repair-adapter.safetensors") for k,v in dirs.items()},"paired_cases":read(trained/"data.json")}
    assert all(lock["adapters"][k]==receipts[k]["adapter_sha256"] for k in dirs)
    (out/"frozen.json").write_text(json.dumps(lock,indent=2)+"\n",encoding="utf8")
    for label,folder in dirs.items():
        with (out/(label+".log")).open("x",encoding="utf8") as log:
            subprocess.run([a.python,"-B","-u",OLD/"experiment.py","generate","--source",HERE.parent/"compute-publication05/checkout",
                "--model",OLD/"base-release","--adapter",folder/"repair-adapter.safetensors","--public",public,
                "--out",out/label,"--samples","3","--seed","90291"],env={**os.environ,"PYTHONUNBUFFERED":"1"},
                stdout=log,stderr=subprocess.STDOUT,check=True,timeout=600)
        receipt=read(out/label/"generation.json")
        assert receipt["public_sha256"]==lock["public_sha256"] and receipt["adapter_sha256"]==lock["adapters"][label]
        print("Generated",label,receipt["tasks"],round(receipt["seconds"],1),flush=True)

if __name__=="__main__":main()
