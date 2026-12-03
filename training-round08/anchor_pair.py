"""Create matched compact and single-statement-context training targets from verified repairs."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent

def digest(value):return hashlib.sha256(value).hexdigest()

def context_edit(before, after):
    a=before.splitlines(keepends=True);b=after.splitlines(keepends=True)
    left=0
    while left<min(len(a),len(b)) and a[left]==b[left]:left+=1
    right=0
    while right<min(len(a)-left,len(b)-left) and a[-1-right]==b[-1-right]:right+=1
    if a==b:raise ValueError("Unchanged reference")
    stop=len(a)-right;stop_new=len(b)-right
    while True:
        old="".join(a[left:stop]);new="".join(b[left:stop_new])
        if old and before.find(old)==before.rfind(old) and before.replace(old,new,1)==after:
            return old,new
        if left:
            left-=1
        elif stop<len(a):
            stop+=1;stop_new+=1
        else:raise ValueError("Unable to reconstruct reference")

def main():
    q=argparse.ArgumentParser()
    q.add_argument("--source",type=Path,required=True);q.add_argument("--model",type=Path,required=True)
    args=q.parse_args();sys.path.insert(0,str(args.source.resolve()))
    from transformers import PreTrainedTokenizerFast
    from orrery.tool_protocol import wire
    from orrery.posttrain_code import configure_chat_tokenizer,encode_conversation
    tok=configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(args.model,local_files_only=True),True)
    original=HERE/"data/fit-v1";out=HERE/"rtx/anchor-pair";out.mkdir(exist_ok=False)
    for arm in ("short","line"):(out/arm).mkdir()
    stats={}
    def load(path):return [json.loads(l) for l in path.read_text(encoding="utf8").splitlines()]
    for split in ("train","dev"):
        cases={r["id"]:r for r in load(original/("cases-"+split+".jsonl"))}
        paired=[];counts=Counter();lengths={"short":[],"line":[]}
        for r in load(original/(split+".jsonl")):
            c=cases[r["id"]];source=c["source"];correct=c["reference"]
            action=json.loads(r["response"]);old,new=context_edit(source,correct)
            short=action["args"]
            assert source.find(short["old"])==source.rfind(short["old"]) and source.replace(short["old"],short["new"],1)==correct
            variants={"short":wire({"tool":"edit","args":{"path":c["path"],"old":short["old"],"new":short["new"]}}),
                      "line":wire({"tool":"edit","args":{"path":c["path"],"old":old,"new":new}})}
            encoded={k:encode_conversation(tok,r["messages"],v,2048,tool_mode=True) for k,v in variants.items()}
            if any(v is None or v["target_tokens"]>160 for v in encoded.values()):
                counts["excluded_either_over_budget"]+=1;continue
            counts["paired"]+=1
            for k,v in encoded.items():lengths[k].append(v["target_tokens"])
            paired.append((r,variants))
        paired.sort(key=lambda p:digest(("anchor-r08:"+p[0]["id"]).encode()))
        for arm in ("short","line"):
            subsets={"train":paired[1::2]+paired[::4],"replay":paired[2::4]} if split=="train" else {"dev":paired}
            for name,items in subsets.items():
                with (out/arm/(name+".jsonl")).open("x",encoding="utf8",newline="\n") as f:
                    for r,variants in items:
                        f.write(json.dumps({"id":r["id"],"family":r["family"],"messages":r["messages"],"response":variants[arm]})+"\n")
        stats[split]={"counts":dict(counts),"mean_target_tokens":{k:sum(v)/len(v) for k,v in lengths.items()},
                      "ordered_id_sha256":digest(json.dumps([r["id"] for r,_ in paired]).encode())}
    for name in ("train","replay","dev"):
        a,b=(load(out/arm/(name+".jsonl")) for arm in ("short","line"))
        assert a and [r["id"] for r in a]==[r["id"] for r in b]
        assert all(x["messages"]==y["messages"] for x,y in zip(a,b))
    (out/"data.json").write_text(json.dumps(stats,indent=2)+"\n",encoding="utf8")
    print(json.dumps(stats))

if __name__=="__main__":main()
