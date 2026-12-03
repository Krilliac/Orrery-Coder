"""Bind frozen models before exporting final prompts and running native confirmation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding="utf8"))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--python",type=Path,required=True)
    ap.add_argument("--ranker",type=Path,required=True)
    a=ap.parse_args()
    ev=HERE/"eval";rtx=HERE/"rtx";out=HERE/"confirmation"
    selection=read(ev/"model-selection.json")
    selected=selection["selected_label"]
    labels=list(dict.fromkeys(["start",selected]))
    config=read(a.ranker/"config.json");xtproof=read(a.ranker/"training.json")
    lexical=HERE/"lexical/combined/weights.npy";cpu=read(lexical.with_suffix(".json"))
    assert xtproof["complete"] and sha(a.ranker/"head.safetensors")==config["head_sha256"]==xtproof["head_sha256"]
    assert sha(a.ranker/"config.json")==xtproof["config_sha256"] and sha(lexical)==cpu["weights_sha256"]
    combined=HERE/"ranker/combined/train.jsonl"
    assert config["input_hashes"]["train"]==sha(combined)==cpu["train_sha256"]
    assert config["input_hashes"]["dev"]==sha(HERE/"data/fit-v1/ranker-dev-all.jsonl")
    assert sha(ev/"protocol.json")==selection["protocol_sha256"] and not selection["final_used_for_selection"]
    adapter_seals={}
    for label in labels:
        folder=HERE.parent/"repair-round06/trained" if label=="start" else rtx/"matched"/label.replace("ce-","ordinary-",1)
        adapter_seals[label]=sha(folder/"repair-adapter.safetensors")
        gen=read(rtx/"grades-input"/(label+"-dev")/"generation.json")
        assert gen["adapter_sha256"]==read(folder/"training.json")["adapter_sha256"]==adapter_seals[label]
    out.mkdir(exist_ok=False)
    env={**os.environ,"PROCESSOR_ARCHITECTURE":"AMD64","PYTHONUNBUFFERED":"1"}
    locks={"native_selected":selected,"native_lock":sha(ev/"model-selection.json"),"adapter_sha256":adapter_seals,
           "xt_head_sha256":config["head_sha256"],"lexical_weights_sha256":sha(lexical),
           "in_domain_split_sha256":sha(HERE/"data/SPLIT.json"),"train_groups_sha256":sha(combined)}
    (out/"frozen-models.json").write_text(json.dumps(locks,indent=2)+"\n",encoding="utf8")
    public=out/"final-public.json"
    subprocess.run([a.python,"-B",ev/"score.py","export-final","--out",public],env=env,check=True,timeout=90)
    for label in labels:
        subprocess.run([sys.executable,"-B","-u",HERE/"run_native.py","--split","final","--public",public,
             "--labels",label,"--python",a.python],env=env,check=True,timeout=660)
        folder=rtx/"grades-input"/(label+"-final")
        assert read(folder/"generation.json")["adapter_sha256"]==adapter_seals[label]
        with (out/(label+".log")).open("x",encoding="utf8") as log:
            subprocess.run([a.python,"-B",ev/"score.py","native","--split","final","--label",label,"--input",
                 folder/"candidates.jsonl","--out",out/label],env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=300)
        print("Frozen final pool",out/label/"pools"/"ranker-input.json",flush=True)

if __name__=="__main__":main()
