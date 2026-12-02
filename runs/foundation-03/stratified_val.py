from collections import defaultdict
from pathlib import Path
import gc,json,math,sys,time
from runner import D,ROOT,REPO,sha,write
import numpy as np
import torch
sys.path.insert(0,str(REPO))
from orrery.modeling_orrery import OrreryForCausalLM,set_attention_backend
from orrery.train_lm import evaluate_val
def sample(directory=None,per_source=6):
    directory=directory or ROOT/"data/foundation-03/release-004"
    docs=[json.loads(l) for l in (directory/"dev_documents.jsonl").open(encoding="utf8")];groups=defaultdict(list);pos=0
    for record in docs:
        n=record["tokens_with_boundaries"]
        if n>=66:groups[record["source"]].append((record["text_sha256"],pos,n))
        pos+=n
    mm=np.memmap(directory/"shards/val.bin",dtype="<u2",mode="r");assert len(mm)==pos
    batches={};ledger={}
    for name,cases in sorted(groups.items()):
        buckets=defaultdict(list);kept=[]
        for digest,start,n in sorted(cases)[:per_source]:
            length=min(384,((n-2)//64)*64)
            offset=start+1+(int(digest[:12],16)%(n-length-1))
            buckets[length].append(torch.from_numpy(np.asarray(mm[offset:offset+length],dtype=np.int64)))
            kept.append(dict(text_sha256=digest,offset=offset,length=length))
        batches[name]=[torch.stack(rows[j:j+2]) for rows in buckets.values() for j in range(0,len(rows),2)]
        ledger[name]=kept
    return batches,ledger
def score(path,tensor_batches):
    model=OrreryForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16)
    set_attention_backend(model,"math");model.tie_weights();model.eval()
    result={}
    for source,vals in tensor_batches.items():result[source]=evaluate_val(model,vals,torch.device("cpu"))
    del model;gc.collect()
    count=sum(r["val_tokens"] for r in result.values());loss=sum(r["val_tokens"]*r["val_loss"] for r in result.values())/count
    return {"weighted_loss":loss,"ppl":math.exp(loss),"target_tokens":count,"by_source":result,"path":str(path)}
if __name__=="__main__":
    torch.set_num_threads(2)
    batches,ledger=sample()
    sample_path=D/"stratified-code-sample.json"
    if not sample_path.exists():write(sample_path,ledger)
    assert json.loads(sample_path.read_text())==ledger
    for spec in sys.argv[1:]:
        k,path=spec.split("=",1);out=D/("stratified-"+k+".json")
        if not out.exists():
            t=time.monotonic();res=score(Path(path),batches)
            write(out,{**res,"seconds":time.monotonic()-t,"device":"CPU BF16","sample_sha256":sha(sample_path)})
            print(k,res["weighted_loss"],res["target_tokens"],flush=True)
