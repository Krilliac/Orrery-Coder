"""Verify a common initialization and build the single predeclared heterogeneous local-training average."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
os.environ.update(OPENBLAS_NUM_THREADS="2",MKL_NUM_THREADS="2")
import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file


def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def read(p):return json.loads(p.read_text(encoding="utf8"))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--initial",type=Path,required=True);p.add_argument("--main",type=Path,required=True)
    p.add_argument("--transfer",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if args.out.exists():raise FileExistsError(args.out)
    node=read(args.transfer);initial=read(args.initial/"growth.json")
    trainer=read(args.main/"continued-training.json");index=read(args.initial/"model.safetensors.index.json")
    if node["base_sha256"]!=initial["base_sha256"] or node["quality_adapter_sha256"]!=initial["adapter_sha256"]:
        raise ValueError("Device models started from different weights")
    if [x["factors_sha256"] for x in initial["partial_updates"]]!=[node["physical01_sha256"]]:
        raise ValueError("Starting peer patch differs")
    if node["delta_dtype"]!="F16" or set(node["initial_tensors"])!=set(index["weight_map"]):
        raise ValueError("Incomplete initial fingerprints or unsupported storage")
    if trainer["initial_growth_sha256"]!=sha(args.initial/"growth.json"):
        raise ValueError("Main checkpoint did not use this initialization")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    stats={"parameters":0,"nonzero_node_deltas":0,"changed_from_main":0};hashes={}
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp,ExitStack() as opened:
        dest=Path(tmp)/"model";dest.mkdir()
        readers={}
        for name,expected in node["shards"].items():
            if Path(name).name!=name or not name.endswith(".safetensors") or sha(args.transfer.parent/name)!=expected:
                raise ValueError("Unverified Node1 delta shard")
            source=opened.enter_context(safe_open(str(args.transfer.parent/name),framework="np"))
            for tensor in source.keys():
                if tensor in readers:raise ValueError("Duplicate tensor in Node1 delta")
                readers[tensor]=source
        if set(readers)!=set(index["weight_map"]):raise ValueError("Missing or extra delta parameters")
        for shard,expected in initial["shards"].items():
            if sha(args.initial/shard)!=expected or sha(args.main/shard)!=trainer["shards"][shard]:
                raise ValueError("Unexpected workstation shard")
            with safe_open(str(args.initial/shard),framework="np") as start,safe_open(str(args.main/shard),framework="np") as nvidia:
                group={}
                for name in start.keys():
                    w0=start.get_tensor(name);wm=nvidia.get_tensor(name);d=readers[name].get_tensor(name)
                    if d.dtype!=np.float16 or d.shape!=w0.shape or not np.isfinite(d).all():
                        raise ValueError("Malformed FP16 delta for "+name)
                    if hashlib.sha256(memoryview(w0).cast("B")).hexdigest()!=node["initial_tensors"][name]:
                        raise ValueError("Starting bytes differ between machines for "+name)
                    wn=w0 + d.astype(np.float32)
                    merged=wm+np.float32(.2)*(wn-wm)
                    if not np.isfinite(merged).all():raise ValueError("Nonfinite average")
                    group[name]=merged;stats["parameters"]+=w0.size
                    stats["nonzero_node_deltas"]+=int(np.count_nonzero(d))
                    stats["changed_from_main"]+=int(np.count_nonzero(merged!=wm))
                save_file(group,str(dest/shard),metadata={"format":"pt"})
            hashes[shard]=sha(dest/shard);del group
        if stats["parameters"]!=1009856512 or not stats["nonzero_node_deltas"]:raise ValueError("Incomplete device update")
        for name in ("config.json","model.safetensors.index.json","configuration_orrery.py","modeling_orrery.py","generation_config.json",
                     "tokenizer_config.json","tokenizer.json","chat_template.jinja","LICENSE","growth.json"):
            shutil.copyfile(args.main/name,dest/name)
        receipt={"stage":"candidate 80% workstation and 20% Node1, full model local updates",
                 "shards":hashes,"verified_identical_starting_tensors":len(readers),"node_delta_storage":"float16",
                 "initial_growth_sha256":sha(args.initial/"growth.json"),"main_receipt_sha256":sha(args.main/"continued-training.json"),
                 "node_transfer_sha256":sha(args.transfer),"node_steps":node["steps"],"node_input_tokens":node["input_tokens"],**stats}
        (dest/"continued-training.json").write_text(json.dumps(receipt,indent=2),encoding="utf8");dest.rename(args.out)
    print(json.dumps({k:v for k,v in receipt.items() if k!="shards"}))

if __name__=="__main__":main()
