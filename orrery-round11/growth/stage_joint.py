"""Compose the dev-selected workstation adapter and the selected peer update into one native checkpoint."""
import argparse
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from widen import HERE,BASE_SHA,R08,R08_SHA,sha,widen,write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--wait-minutes",type=float,default=0.)
    args=p.parse_args()
    if not 0<=args.wait_minutes<=20:raise ValueError("Unbounded selection wait")
    selection=args.run/"SELECTION.json";deadline=time.monotonic()+args.wait_minutes*60
    while not selection.exists() and time.monotonic()<deadline:
        time.sleep(2)
    choice=json.loads(selection.read_text(encoding="utf8"))
    if not choice["own_dev_only"] or not choice["kit_final_unopened"]:raise ValueError("Invalid selection boundary")
    name=choice["selected"]
    if name=="baseline":
        adapter,expected=R08,R08_SHA
    else:
        if name not in ("A","B","C"):raise ValueError("Unrecognized selected checkpoint")
        folder=args.run/name
        training=json.loads((folder/"training.json").read_text(encoding="utf8"))
        adapter,expected=folder/"repair-adapter.safetensors",training["adapter_sha256"]
    peer=HERE.parent/"node/physical01/root-update.json"
    node=json.loads(peer.read_text(encoding="utf8"))
    if node["sha256"]!="61415c44674b551069a9231846dc372b18d79bd7015a946e4889f1992fe57f33" or node["base_sha256"]!=BASE_SHA:
        raise ValueError("Selected peer update changed")
    receipt=widen(args.out.resolve(),adapter.resolve(),expected,[peer])
    detail={"selected_quality":name,"quality_selection_sha256":sha(selection),"original_base":BASE_SHA,
            "quality_adapter":expected,"amd_update":node["sha256"],"checkpoint":str(args.out.resolve()),
            "train_input_growth_sha256":sha(args.out/"growth.json"),"parameters":receipt["new_parameters"]}
    write_json(HERE/"JOINT-INITIALIZATION.json",detail)
    print(json.dumps(detail),flush=True)

if __name__=="__main__":main()
