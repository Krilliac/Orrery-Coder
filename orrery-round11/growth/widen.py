"""Widen every dense SwiGLU and merge independently measured model updates."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import time

os.environ.update(OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2", OMP_NUM_THREADS="2")
import numpy as np
from safetensors import safe_open
from safetensors.numpy import load_file, save_file


HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]
BASE = WORK / "repair-round06/base-release"
BASE_SHA = "45a30f84a1ca9146c81aa566f9f41b0435487a283234157b8b8c5ddc51646d84"
R08 = WORK / "training-round08/rtx/anchor-pair/line/trained/ordinary-512/repair-adapter.safetensors"
R08_SHA = "4bf0a6efe9880401d3958306efb839a88c6256c60f65de23f1832dd9d08f9d4a"
OLD, NEW, HIDDEN, LAYERS = 4096, 9216, 1536, 20


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")


def split_coefficients():
    indices = np.arange(NEW) % OLD
    copies = np.arange(NEW) // OLD
    triples = indices < NEW - 2 * OLD
    factors = np.where(copies == 0, np.where(triples, .5, .75),
                       np.where(copies == 1, np.where(triples, .375, .25), .125)).astype(np.float32)
    assert np.all(np.bincount(indices, weights=factors, minlength=OLD) == 1)
    return indices, factors


def updates(manifests):
    result, origins = {}, []
    for manifest_path in manifests:
        record = json.loads(manifest_path.read_text(encoding="utf8"))
        filename = record["file"]
        if Path(filename).name != filename or record["base_sha256"] != BASE_SHA or record.get("scale",1.0)!=1.0:
            raise ValueError("Unexpected update source")
        path = manifest_path.parent / filename
        if sha(path) != record["sha256"]:
            raise ValueError("Update checksum differs from its receipt")
        factors = load_file(str(path))
        used = set()
        for name, location in record["branches"].items():
            a, b = (f"{name}.lora_{c}" for c in ("A", "B"))
            left, right = factors[b], factors[a]
            if left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[0]:
                raise ValueError(f"Invalid low-rank update for {name}")
            if left.dtype != np.float32 or right.dtype != np.float32:
                raise ValueError("Update values must be float32")
            used.update((a,b))
            result.setdefault(name+".weight", []).append((location, left, right))
        if used != set(factors):
            raise ValueError("Unaccounted update tensors")
        origins.append({"receipt":str(manifest_path.resolve()),"receipt_sha256":sha(manifest_path),
                        "factors_sha256":record["sha256"],"training_parent":record["source_adapter_sha256"]})
    return result, origins


def apply_partial(weight, location, left, right):
    start, stop = location["start"], location["stop"]
    axis = location["axis"]
    if axis not in ("input","output") or not 0 <= start < stop <= weight.shape[1 if axis=="input" else 0]:
        raise ValueError("Invalid update coordinates")
    region = weight[:,start:stop] if axis == "input" else weight[start:stop,:]
    delta = left @ right
    if delta.shape != region.shape or not np.isfinite(delta).all():
        raise ValueError("Invalid update shape or nonfinite update")
    region += delta


def widen(out, adapter, adapter_sha, manifests):
    start = time.monotonic()
    if out.exists() or sha(BASE/"model.safetensors") != BASE_SHA or sha(adapter) != adapter_sha:
        raise ValueError("Destination exists or parent checkpoint checksum mismatch")
    config = json.loads((BASE/"config.json").read_text())
    if (config["intermediate_size"],config["hidden_size"],config["num_trunk_layers"],config["num_experts"]) != (OLD,HIDDEN,LAYERS,1):
        raise ValueError("Incompatible source architecture")
    adapter_data = load_file(str(adapter))
    extra, origins = updates(manifests)
    mapping, coefficients = split_coefficients()
    digests, weight_map = {}, {}
    consumed, applied, old_count, new_count = set(), set(), 0, 0
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as scratch:
        pending = Path(scratch)/"checkpoint"
        pending.mkdir()
        with safe_open(str(BASE/"model.safetensors"), framework="np") as model:
            names = sorted(model.keys())
            groups = [[n for n in names if not n.startswith("model.trunk.")]] + [
                [n for n in names if n.startswith(f"model.trunk.{i}.")] for i in range(LAYERS)]
            for index, group in enumerate(groups):
                shard = {}
                for name in group:
                    weight = model.get_tensor(name)
                    old_count += math.prod(weight.shape)
                    a, b = (name.removesuffix(".weight") + ".lora_" + c for c in ("A","B"))
                    if a in adapter_data:
                        delta = adapter_data[b] @ adapter_data[a]
                        if delta.shape != weight.shape:
                            raise ValueError(name)
                        weight = weight + delta
                        consumed.update((a,b))
                    if name.endswith((".ffn.ffn.gate_proj.weight",".ffn.ffn.up_proj.weight")):
                        weight = np.take(weight,mapping,axis=0)
                    elif name.endswith(".ffn.ffn.down_proj.weight"):
                        weight = np.take(weight,mapping,axis=1) * coefficients
                    if name in extra:
                        if ".ffn.ffn." not in name:
                            raise ValueError("Partial updates must target dense FFN projections")
                        for location,left,right in extra[name]:
                            apply_partial(weight,location,left,right)
                        applied.add(name)
                    if weight.dtype != np.float32 or not np.isfinite(weight).all():
                        raise ValueError(name)
                    new_count += math.prod(weight.shape)
                    shard[name] = np.ascontiguousarray(weight)
                filename = f"model-{index+1:05d}-of-{len(groups):05d}.safetensors"
                save_file(shard,str(pending/filename),metadata={"format":"pt"})
                digests[filename] = sha(pending/filename)
                weight_map.update({n:filename for n in group})
                del shard
        if (old_count,new_count) != (537997312,1009856512) or consumed != set(adapter_data) or len(consumed) != 160 or applied != set(extra):
            raise ValueError(f"Incomplete parameter accounting {old_count}, {new_count}, {len(consumed)}")
        config.update(intermediate_size=NEW,shared_expert_intermediate_size=NEW,dtype="float32")
        write_json(pending/"config.json",config)
        write_json(pending/"model.safetensors.index.json",{"metadata":{"total_size":4*new_count},"weight_map":weight_map})
        for file in ("configuration_orrery.py","modeling_orrery.py","tokenizer.json","tokenizer_config.json",
                     "chat_template.jinja","generation_config.json","LICENSE"):
            shutil.copyfile(BASE/file,pending/file)
        receipt={"complete":True,"base_sha256":BASE_SHA,"adapter_sha256":adapter_sha,"adapter":str(adapter),
                 "old_parameters":old_count,"new_parameters":new_count,"added_parameters":new_count-old_count,
                 "unique_trainable_parameter_names_in_file":len(weight_map),"layers":LAYERS,
                 "width_change":[OLD,NEW],"active_experts":1,"numerics":"FP32 merge before widening",
                 "mapping":"j mod 4096. First 1024 source neurons have fractions .5/.375/.125; others .75/.25.",
                 "shards":digests,"partial_updates":origins,"seconds":time.monotonic()-start}
        write_json(pending/"growth.json",receipt)
        pending.rename(out)
    return receipt


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--adapter",type=Path,default=R08)
    p.add_argument("--adapter-sha",default=R08_SHA)
    p.add_argument("--update",type=Path,action="append",default=[])
    args=p.parse_args()
    result=widen(args.out.resolve(),args.adapter.resolve(),args.adapter_sha,args.update)
    print(json.dumps({k:result[k] for k in ("old_parameters","new_parameters","added_parameters","seconds")}))
