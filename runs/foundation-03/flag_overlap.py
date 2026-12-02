from audit_mix_overlap import *
if __name__=="__main__":
    questions=set();implementations=set()
    for line in (D/"sft-data/train.jsonl").open(encoding="utf8"):
        r=json.loads(line);p=r.get("prompt") or next(m["content"] for m in r["messages"] if m["role"]=="user")
        questions.add(key(norm(p)))
        if r.get("target_format")=="tool":continue
        for part in python_blocks(r["response"]) or [r["response"]]:
            implementations.update(s for s,_ in canonical_function(part))
    flagged={}
    for s in ("mbpp/development","mbpp/final","humaneval/final"):
        ids={}
        for row in read(ROOT/"eval/foundation-03"/s/"suite.json")["tasks"]:
            qs=key(norm(row["prompt"])) in questions
            lens=[n for k,n in canonical_function(row["reference"]) if k in implementations]
            if qs or lens:ids[row["id"]]={"normalized_question":qs,"matching_ast_node_counts":lens}
        flagged[s]=ids
    write(D/"overlap-flags.json",{"training_sha256":sha(D/"sft-data/train.jsonl"),"flagged":flagged,
        "policy":"Also report a pre-outcomes paired comparison excluding every flagged task, even a short generic implementation."})
    print({k:len(v) for k,v in flagged.items()})
