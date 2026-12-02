from pathlib import Path
import json,hashlib,sys,random,itertools
D=Path(__file__).resolve().parent
ROOT=D.parents[1];repo=ROOT/"worktree";sys.path.insert(0,str(repo))
from orrery.data_pipeline import prepare_shards
from orrery.prepare_coding_data import file_digest
src=ROOT/"data/instructions-screened"; meta=json.loads((src/"manifest.json").read_text())
dest=ROOT/"data/bridge-03"
def select(split):
    f=src/(split+".jsonl")
    assert file_digest(f)==meta[split]["sha256"]
    out=[]
    for line in f.open(encoding="utf8"):
        r=json.loads(line);p=r.get("prompt")
        if p and r["response"] and len(p)+len(r["response"])<=6000:out.append({"text":p.strip()+"\n\n"+r["response"].strip()})
    random.Random(718 if split=="dev" else 713).shuffle(out)
    return out
dev=select("dev")[:450];train=select("train")
man=prepare_shards(out_dir=dest,tokenizer_dir=ROOT/"base",dataset="orrery-code-cpt",config="screened-programming-pairs-03",dataset_revision=file_digest(src/"manifest.json"),skip_tokenizer_docs=0,val_docs=len(dev),train_tokens=16777216,dataset_iter=itertools.chain(dev,train),shard_tokens=2_000_000,shuffle_seed=713)
print(json.dumps({"complete":man["complete"],"counts":man["token_counts"]}))
if not man["complete"]:raise RuntimeError("Bridge did not complete")
(dest/"source.json").write_text(json.dumps({"input_manifest_sha256":file_digest(src/"manifest.json"),"source":str(src),"derived_from_prior_screened_data":True,"rows_available":[len(dev),len(train)],"tokens":man["token_counts"]},indent=2)+"\n")
