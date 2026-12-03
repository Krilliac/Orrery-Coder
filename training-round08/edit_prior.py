"""CPU pairwise ranking baseline using only visible lexical changes to candidate code."""
import argparse
import ast
from collections import Counter
import hashlib
import io
import json
import keyword
from pathlib import Path
import re
import token
import tokenize
import time

import numpy as np

DIM=512
BUILTINS=set("abs all any append bool count dict enumerate extend filter float get index int items join keys len list lower map max min pop range replace reverse reversed set sort sorted split str strip sum tuple upper values zip".split())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_groups(path):
    text=path.read_text(encoding="utf-8-sig")
    if text.lstrip().startswith("["):return json.loads(text)
    if text.lstrip().startswith("{"):
        try:
            data=json.loads(text)
        except json.JSONDecodeError:
            pass
        else:
            if "groups" in data:return data["groups"]
            return [data]
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def terms(code):
    try:
        return [(t.type,t.string) for t in tokenize.generate_tokens(io.StringIO(code).readline)
                if t.type not in {token.ENDMARKER,tokenize.ENCODING,tokenize.NL,token.NEWLINE,token.INDENT,token.DEDENT,tokenize.COMMENT}]
    except (IndentationError,tokenize.TokenError):
        return [(token.NAME,v) for v in code.split()]


def category(term):
    typ,value=term
    if typ==token.NAME:return value if keyword.iskeyword(value) or value in BUILTINS else "IDENT"
    if typ==token.NUMBER:return value if value in {"0","1","2","10"} else "NUM"
    if typ==token.STRING:return "STR"
    return value


def features(group,candidate):
    original=group["source"];proposed=candidate["source"];before=terms(original);after=terms(proposed)
    left=0
    while left<min(len(before),len(after)) and before[left]==after[left]:left+=1
    suffix=0
    while suffix<min(len(before)-left,len(after)-left) and before[-1-suffix]==after[-1-suffix]:suffix+=1
    old=before[left:len(before)-suffix];new=after[left:len(after)-suffix]
    a=[category(t) for t in old];b=[category(t) for t in new]
    counter=Counter({"bias":1.})
    try:ast.parse(proposed)
    except (SyntaxError,ValueError):counter["invalid"]=1.
    counter["identical"]=float(original==proposed)
    counter["code_identical"]=float(before==after)
    counter["added_count"]=np.log1p(len(new));counter["removed_count"]=np.log1p(len(old))
    counter["location"]=left/max(len(before),1)
    counter["size_change"]=(len(after)-len(before))/max(1,len(before))
    counter["op:"+",".join(a[:3])+"->"+",".join(b[:3])]=1.
    for key,seq in (("old",a),("new",b)):
        for word in set(seq):counter[key+":"+word]=1.
    request=group.get("request","").lower()
    words=set(re.findall(r"[a-z_]+",request))
    for key,seq in (("old",old),("new",new)):
        counter[key+"_in_request"]=sum(t[1].lower() in words for t in seq)/max(1,len(seq))
    for cue in ("first","last","inclusive","exclusive","empty","maximum","minimum","sum","count","sorted","reverse","zero"):
        if cue in words:
            for word in set(b[:3]):counter["request:"+cue+"=>"+word]=1.
    out=np.zeros(DIM,dtype=np.float32)
    for key,v in counter.items():
        hv=int.from_bytes(hashlib.blake2s(key.encode(),digest_size=4).digest(),"little")
        out[hv%DIM]+=(1 if hv & (1<<31) else -1)*v
    return out


def rows_and_pairs(groups):
    diffs=[];masses=[]
    for g in groups:
        vectors=[features(g,c) for c in g["candidates"]]
        pos=[i for i,c in enumerate(g["candidates"]) if c["correct"]]
        neg=[i for i,c in enumerate(g["candidates"]) if not c["correct"]]
        pairs=[(p,n) for p in pos for n in neg]
        for p,n in pairs:
            diffs.append(vectors[p]-vectors[n]);masses.append(1/len(pairs))
    if not diffs:raise ValueError("No positive-negative training pair")
    return np.stack(diffs),np.asarray(masses,np.float32)


def main():
    ap=argparse.ArgumentParser();ap.add_argument("mode",choices=["fit","score"])
    ap.add_argument("--groups",type=Path,required=True);ap.add_argument("--model",type=Path,required=True)
    ap.add_argument("--out",type=Path);args=ap.parse_args()
    start=time.perf_counter()
    groups=read_groups(args.groups)
    if args.mode=="fit":
        x,weight=rows_and_pairs(groups);weight/=weight.sum()
        w=np.zeros(DIM,np.float32)
        for step in range(100):
            margin=np.clip(x@w,-30,30)
            gradient=x.T@(-weight/(1+np.exp(margin)))+.015*w
            w-=.40/(1+.015*step)*gradient
        args.model.parent.mkdir(parents=True,exist_ok=True)
        with args.model.open("xb") as f:np.save(f,w,allow_pickle=False)
        args.model.with_suffix(".json").write_text(json.dumps({"train_sha256":sha(args.groups),"groups":len(groups),
            "pairs":len(x),"weights_sha256":sha(args.model),"parameters":DIM,"seconds":time.perf_counter()-start,
            "regularization":.015,"full_batch_steps":100},indent=2)+"\n",encoding="utf8")
        print("FIT",len(groups),len(x),sha(args.model),flush=True)
        return
    w=np.load(args.model,allow_pickle=False)
    assert w.shape==(DIM,) and np.isfinite(w).all()
    input_hash=sha(args.groups)
    with args.out.open("x",encoding="utf8") as stream:
        for group in groups:
            cs=group["candidates"]
            scores=[float(features(group,c)@w) for c in cs]
            indices=[c.get("index",i) for i,c in enumerate(cs)]
            order=[indices[i] for i in sorted(range(len(cs)),key=lambda i:(-scores[i],indices[i]))]
            content=[hashlib.sha256(c["source"].encode("utf8")).hexdigest() for c in cs]
            assert all(c.get("source_sha256",h)==h for c,h in zip(cs,content))
            stream.write(json.dumps({"id":group["id"],"scores":scores,"order":order,
                         "input_sha256":input_hash,"source_sha256":content})+"\n")
    args.out.with_suffix(".receipt.json").write_text(json.dumps({"groups":len(groups),"output_sha256":sha(args.out),
        "input_sha256":input_hash,"weights_sha256":sha(args.model),"seconds":time.perf_counter()-start},indent=2)+"\n",encoding="utf8")
    print("SCORED",len(groups),sha(args.out))

if __name__=="__main__":main()
