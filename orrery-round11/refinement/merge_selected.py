"""Merge an admitted 1B rank-16 post-training update into its exact full-parameter checkpoint."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
os.environ.update(OPENBLAS_NUM_THREADS="2",MKL_NUM_THREADS="2")
import numpy as np
from safetensors.numpy import load_file,save_file
from safetensors import safe_open

def sha(path):
    with path.open("rb") as stream:return hashlib.file_digest(stream,"sha256").hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result",type=Path,required=True);parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    proof=json.loads(args.result.read_text(encoding="utf8"))
    if not proof["complete"] or not proof["selected_adapter"] or args.out.exists():raise ValueError("No admissible new export")
    src=Path(proof["initial"]);adapter=Path(proof["selected_adapter"])
    if sha(src/"continued-training.json")!=proof["initial_receipt_sha256"] or sha(adapter)!=proof["selected_sha256"]:
        raise ValueError("Post-training origin changed")
    base=json.loads((src/"continued-training.json").read_text(encoding="utf8"));delta=load_file(str(adapter))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        pending=Path(tmp)/"model";pending.mkdir()
        used=set();hashes={}
        for shard,expected in base["shards"].items():
            if Path(shard).name!=shard or sha(src/shard)!=expected:raise ValueError("Shard digest mismatch")
            state={}
            with safe_open(str(src/shard),framework="np") as f:
                for name in f.keys():
                    w=f.get_tensor(name);prefix=name.removesuffix(".weight")
                    a,b=prefix+".lora_A",prefix+".lora_B"
                    if a in delta:
                        change=delta[b]@delta[a]
                        if change.shape!=w.shape or not np.isfinite(change).all():raise ValueError(name)
                        w=w+change;used.update((a,b))
                    state[name]=np.ascontiguousarray(w)
                save_file(state,str(pending/shard),metadata={"format":"pt"})
            hashes[shard]=sha(pending/shard);del state
        if used!=set(delta) or len(used)!=160:raise ValueError("Incomplete projection merge")
        for name in ("config.json","model.safetensors.index.json","configuration_orrery.py","modeling_orrery.py",
                     "generation_config.json","tokenizer_config.json","tokenizer.json","chat_template.jinja","LICENSE","growth.json"):
            shutil.copyfile(src/name,pending/name)
        output={"shards":hashes,"stage":"rank16 post-training merged over full-weight 1B continued training",
                "full_parameter_checkpoint":str(src.resolve()),"full_parameter_receipt_sha256":proof["initial_receipt_sha256"],
                "preference_adapter_sha256":proof["selected_sha256"],"refinement_result_sha256":sha(args.result),
                "posttraining_steps":proof["steps"],"parameters":1009856512,"folded_projections":80}
        (pending/"continued-training.json").write_text(json.dumps(output,indent=2),encoding="utf8")
        pending.rename(args.out)
    print(json.dumps({k:v for k,v in output.items() if k!="shards"}))

if __name__=="__main__":main()
