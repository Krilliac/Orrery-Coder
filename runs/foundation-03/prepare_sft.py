"""Assemble distinct coding and tool dialogues for the timed workstation run."""
from collections import Counter
from pathlib import Path
import json,random,sys
from runner import D,ROOT,REPO,read,sha,write
sys.path.insert(0,str(REPO))
from orrery.prepare_agent_mix import item, first
from orrery.prepare_coding_data import benchmark_ngrams,words,ngrams

def loadrows(p):
    with p.open(encoding="utf8") as f:
        return [json.loads(s) for s in f if s.strip()]

def main():
    data=ROOT/"data";new=data/"instruct-03";original=data/"instructions-screened"
    out=D/"sft-data";out.mkdir(exist_ok=False)
    assert (new/"READY.json").is_file()
    original_manifest=read(original/"manifest.json")
    new_manifest=read(new/"manifest.json")
    extra=data/"tools-03"
    tool_ready=read(extra/"READY.json") if (extra/"READY.json").is_file() else {}
    blocked_source_groups=set(tool_ready.get("dev_source_group_ids",[]))
    forbidden=benchmark_ngrams([data/"raw/humaneval.jsonl",data/"raw/mbpp.jsonl"])
    for row in read(ROOT/"eval/mbpp/official-test.json"):
        for txt in [row.get("prompt") or row.get("text") or "",row["code"],*row["test_list"]]:
            forbidden.update(ngrams(words(txt)))
    seen_dev=set();manifest={}
    for split in ("dev","train"):
        rng=random.Random(20273 if split=="train" else 20274)
        news=new/(split+".jsonl");old=original/(split+".jsonl")
        assert sha(news)==new_manifest["files"][news.name]["sha256"] and sha(old)==original_manifest[split]["sha256"]
        paths=[news,old];counts=Counter();samples=[]
        def add(path,limit,fmt,kind):
            if path not in paths:paths.append(path)
            members=loadrows(path);rng.shuffle(members)
            for r in members[:limit]:samples.append((item(r,fmt),kind))
        new_n=len(loadrows(news))
        add(news,new_n if split=="train" else 360,"chat","new_instruction")
        add(old,min(19000,max(8500,round(new_n*1.55))) if split=="train" else 260,"chat","previous_instruction")
        path=data/"tool-dialogues/v2"/(split+".jsonl")
        add(path,1300 if split=="train" else 130,"tool","original_tool")
        if split=="train":
            add(data/"workspace-repairs-v1/train.jsonl",1100,"tool","verified_workspace_repair")
            add(data/"verified-functions-02/train.jsonl",720,"chat","source_tested_function")
        add(data/"reliability"/("train.jsonl" if split=="train" else "validation.jsonl"),192 if split=="train" else 48,"chat","reliability")
        if (extra/"READY.json").is_file() and (extra/(split+".jsonl")).is_file():
            add(extra/(split+".jsonl"),4200 if split=="train" else 200,"tool","additional_executed_tool")
        rng.shuffle(samples);unique=set();output=out/(split+".jsonl")
        with output.open("x",encoding="utf8") as stream:
            for row,kind in samples:
                origin=row.get("source")
                if (split=="train" and isinstance(origin,dict) and
                        (origin.get("group_id") in blocked_source_groups or
                         isinstance(origin.get("upstream"),dict) and
                         origin["upstream"].get("group_id") in blocked_source_groups)):
                    counts["removed_internal_dev_family"]+=1
                    continue
                f=first(row).lower()
                if split=="train" and f in seen_dev:
                    counts["removed_cross_split"]+=1;continue
                context=row.get("messages",row.get("prompt"))
                history=context if isinstance(context,str) else json.dumps(context,sort_keys=True,ensure_ascii=False)
                if history in unique:counts["removed_duplicate"]+=1;continue
                if any(x in forbidden for x in ngrams(words(history+"\n"+row["response"]))):
                    counts["removed_benchmark_overlaps"]+=1;continue
                if any(x in history or x in row["response"] for x in ("<|im_start|>","<|im_end|>","<|assistant|>","<|tool|>","<bos>","<eos>")):
                    counts["removed_reserved_markers"]+=1;continue
                if split=="dev":seen_dev.add(f)
                unique.add(history);counts[kind]+=1
                stream.write(json.dumps(row,ensure_ascii=False)+"\n")
        manifest[split]={"unique_records":len(unique),"counts":dict(counts),"sha256":sha(output),
                         "inputs":{str(p):sha(p) for p in paths}}
    write(out/"manifest.json",manifest);print(json.dumps(manifest))
if __name__=="__main__":main()
