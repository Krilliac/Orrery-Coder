"""Build a bounded continued-training mix from verified tool tasks and local CPython sources."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys
import sysconfig
from collections import Counter

os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
from transformers import PreTrainedTokenizerFast

HERE=Path(__file__).resolve().parent
WORK=HERE.parents[1]
sys.path.insert(0,str(WORK/"compute-publication05/checkout"))
from orrery.posttrain_code import configure_chat_tokenizer, encode_conversation


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def readrows(path):
    with path.open(encoding="utf8") as src:
        for line in src:
            if line.strip():
                yield json.loads(line)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quality-train",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    tok=configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(WORK/"repair-round06/base-release",local_files_only=True),True)
    checks,seen={},set()
    rows={"train":[],"dev":[]}
    def add(split,group,key,ids,first):
        if not 1<=first<len(ids)<=1152:
            raise ValueError("Unbounded or empty target sequence")
        fingerprint=hashlib.sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest()
        if fingerprint in seen:
            return
        seen.add(fingerprint)
        rows[split].append({"group":group,"key":key,"input_ids":ids,"answer_start":first,"target_tokens":len(ids)-first})
    def add_chat(split,group,key,messages,answer):
        e=encode_conversation(tok,messages,answer,1152,tool_mode=True)
        if e is not None:
            first=next(i for i,label in enumerate(e["labels"]) if label!=-100)
            add(split,group,key,list(e["input_ids"]),first)
    checks[str(args.quality_train)]=sha(args.quality_train)
    for r in readrows(args.quality_train):
        group="code" if r["stage"] in ("code","working","coding_replay") else "qa"
        # Reserve whole code families or scopes for the enlarged model's local calibration.
        # Some calibration material was used in the preceding 538M adapter stage.
        unit=str(r.get("family") or r.get("scope") or r["id"].split("/")[0])
        split="dev" if int.from_bytes(hashlib.sha256(("wide-v1:"+unit).encode()).digest()[:2],"little")%11==0 else "train"
        add_chat(split,group,r["id"],r["messages"],r["response"])
    verified=WORK/"orrery-round10/current-verified-experiences.jsonl"
    checks[str(verified)]=sha(verified)
    for r in readrows(verified):
        for idx in (2,4):
            messages=r["messages"]
            if messages[idx]["role"]!="assistant":
                raise ValueError("Unexpected supervised project row")
            add_chat("train","experience",r["evidence"]["fact_id"]+str(idx),messages[:idx],messages[idx]["content"])
    library_root=Path(sysconfig.get_path("stdlib"))
    modules={"train":("bisect","colorsys","fractions","graphlib","heapq","reprlib","string","textwrap","statistics","pprint",
                      "numbers","contextlib","keyword","operator","copy","difflib","enum","dataclasses"),
             "dev":("calendar","functools")}
    for split,names in modules.items():
        for name in names:
            path=library_root/(name+".py")
            checks[path.name]=sha(path)
            tokens=tok.encode(path.read_text(encoding="utf8"),add_special_tokens=False)
            for pos in range(0,len(tokens),248):
                block=tokens[pos:pos+248]
                if len(block)>40:
                    add(split,"python",f"CPython/{name}.py@{pos}",[tok.bos_token_id]+block,1)
    manifest={"source_hashes":checks,"CPython_version":sys.version,"library_train_modules":modules["train"],
              "library_dev_modules":modules["dev"],"tokenizer_vocab":len(tok),"max_tokens":1152,
              "selection_data":"Local calibration, not the sealed final; code families and project scopes partitioned before this training stage."}
    for split in ("train","dev"):
        random.Random(11043 if split=="train" else 11051).shuffle(rows[split])
        path=args.out/(split+".jsonl")
        with path.open("x",encoding="utf8",newline="\n") as stream:
            for row in rows[split]:
                stream.write(json.dumps(row,separators=(",",":"))+"\n")
        manifest[split]={"rows":len(rows[split]),"groups":dict(Counter(r["group"] for r in rows[split])),
                         "file_sha256":sha(path),"available_input_tokens":sum(len(r["input_ids"]) for r in rows[split])}
        if not all(manifest[split]["groups"].get(group,0)>=4 for group in ("python","code","qa")):
            raise ValueError("Training or calibration group missing")
    license_path=Path(sys.base_prefix)/"LICENSE.txt"
    if license_path.is_file():
        shutil.copyfile(license_path,args.out/"CPython-LICENSE.txt")
    (args.out/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")
    print(json.dumps({k:manifest[k] for k in ("train","dev")}))


if __name__=="__main__":
    main()
