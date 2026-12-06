"""Mix teacher tool decisions, provenance-tagged personality examples and coding replay."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random


def rows(path):
    with path.open(encoding="utf8") as f:
        for line in f:
            if line.strip():yield json.loads(line)


def fingerprint(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def item(row,kind):
    result={"response":row["response"],"target_format":kind,"source":row.get("source")}
    if "messages" in row:
        history=row["messages"]
        if history and history[-1]["role"]=="assistant":
            if history[-1]["content"]!=row["response"]:
                raise ValueError("Complete chat has a different answer than its supervised target")
            history=history[:-1]
        result["messages"]=history
    else:result["prompt"]=row["prompt"]
    return result


def first(row):
    return " ".join((row["prompt"] if "prompt" in row else next(m["content"] for m in row["messages"] if m["role"]=="user")).lower().split())


def _canon_content(content):
    """Whitespace/case-folded text; non-string content (lists of parts, objects) is serialised canonically."""
    if not isinstance(content,str):
        content=json.dumps(content,sort_keys=True,ensure_ascii=False)
    return " ".join(content.lower().split())


def history_key(row):
    """Same canonical form for the prompt and messages schemas: a lone user turn equals its prompt."""
    if "messages" in row:
        messages=row["messages"]
        if len(messages)==1 and messages[0]["role"]=="user" and not messages[0].get("tool_calls") and not messages[0].get("name"):
            return json.dumps(_canon_content(messages[0]["content"]),ensure_ascii=False)
        keyed=[]
        for m in messages:
            entry={"role":m["role"],"content":_canon_content(m.get("content"))}
            if m.get("tool_calls"):entry["tool_calls"]=m["tool_calls"]
            if m.get("name"):entry["name"]=m["name"]
            keyed.append(entry)
        return json.dumps(keyed,sort_keys=True,ensure_ascii=False)
    return json.dumps(_canon_content(row["prompt"]),ensure_ascii=False)


def verified_practice(path):
    """Admit completed, checksummed practice runs from the local model."""
    from orrery.tool_learning import ORIGIN
    root = path.parent
    run = json.loads((root / "run.json").read_text(encoding="utf8"))
    summary = json.loads((root / "summary.json").read_text(encoding="utf8"))
    if (path.name != "positive.jsonl" or run.get("origin") != ORIGIN or run.get("split") != "train"
            or run.get("eligible_for_training") is not True or run.get("actor_kind") != "local-model"
            or summary.get("model_identity") != run.get("model_identity")
            or summary.get("stopped_for_infrastructure") is not False
            or summary.get("graded_episodes") != run["limits"]["episodes"]
            or summary.get("run_sha256") != fingerprint(root / "run.json")
            or summary.get("positive_sha256") != fingerprint(path)):
        raise ValueError("Expected a complete, verified local-model training practice run")
    allowed = {task["scenario"] for task in run["tasks"]}
    checked = {}
    from orrery.tool_protocol import parse_action
    admitted = []
    for row in rows(path):
        source = row["source"]
        scenario = source["scenario"]
        if (scenario not in allowed or not scenario.replace("-", "").replace("_", "").isalnum()
                or source.get("split") != "train" or source.get("eligible_for_training") is not True):
            raise ValueError("Practice row is outside its declared training run")
        name = scenario + ".json"
        if name not in checked:
            outcome = root / name
            if fingerprint(outcome) != summary["outcome_sha256"][name]:
                raise ValueError("Practice outcome checksum mismatch")
            checked[name] = json.loads(outcome.read_text(encoding="utf8"))
        record = checked[name]
        if (record.get("origin") != ORIGIN or record.get("split") != "train"
                or record.get("eligible_for_training") is not True or record.get("actor_kind") != "local-model"
                or record.get("scenario") != scenario or record.get("family") != source.get("family")):
            raise ValueError("Practice outcome is outside its declared training run")
        student = (source["kind"] == "successful-student-train-trajectory"
                   and record["grade"]["passed"] is True and source.get("actor_kind") == "local-model"
                   and source.get("model_identity") == run["model_identity"])
        correction = (source["kind"] == "independently-replayed-reference-correction"
                      and record["grade"]["passed"] is False and source.get("actor_kind") == "trusted-reference"
                      and record["reference_correction"]["independent_behavior"]["returncode"] == 0
                      and source.get("failed_student_model_identity") == run["model_identity"])
        if (not (student or correction) or record["model_identity"] != run["model_identity"]
                or source["outcome_sha256"] != summary["outcome_sha256"][name]):
            raise ValueError("Practice action lacks a verified outcome and matching attribution")
        # The fixture grades the edit and its tests. It cannot establish that
        # a student's free-form description of that edit is factually correct.
        if student and parse_action(row["response"])["tool"] == "final":
            continue
        admitted.append(row)
    return admitted


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("tools","coding","reliability","out"):p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--extra-train",type=Path,help="Optional host-verified practice records; train only")
    p.add_argument("--replay-per-source",type=int,help="Maximum training examples per original source for a practice-focused update")
    p.add_argument("--seed",type=int,default=901)
    args=p.parse_args()
    if args.replay_per_source is not None and args.replay_per_source < 1:
        p.error("replay-per-source must be positive")
    practice = verified_practice(args.extra_train) if args.extra_train else []
    args.out.mkdir(exist_ok=False,parents=True)
    banned=set();manifest={}
    for split in ("dev","train"):
        rng=random.Random(args.seed)
        tool=args.tools/(split+".jsonl")
        code=args.coding/(split+".jsonl")
        rel=args.reliability/("validation.jsonl" if split=="dev" else "train.jsonl")
        inputs=[tool,code,rel]
        examples=list(rows(tool))
        if split=="train" and args.replay_per_source is not None:
            rng.shuffle(examples)
            examples=examples[:args.replay_per_source]
        samples=[item(r,"tool") for r in examples]
        ordinary=list(rows(code));rng.shuffle(ordinary)
        limit=240 if split=="dev" else min(1100,args.replay_per_source or 1100)
        samples.extend(item(r,"chat") for r in ordinary[:limit])
        personality=list(rows(rel))
        if split=="train" and args.replay_per_source is not None:
            rng.shuffle(personality)
            personality=personality[:args.replay_per_source]
        samples.extend(item(r,"chat") for r in personality)
        if split=="train" and args.extra_train:
            inputs.append(args.extra_train)
            samples.extend(item(r,"tool") for r in practice)
        rng.shuffle(samples);seen=set();counts=Counter()
        output=args.out/(split+".jsonl")
        with output.open("x",encoding="utf8") as f:
            for row in samples:
                k=first(row)
                if split=="train" and k in banned:
                    counts["cross_split_first_user_removed"]+=1;continue
                h=history_key(row)
                if h in seen:counts["same_history_removed"]+=1;continue
                seen.add(h)
                if split=="dev":banned.add(k)
                f.write(json.dumps(row,ensure_ascii=False)+"\n")
                counts[row["target_format"]]+=1
        manifest[split]={"counts":dict(counts),"sha256":fingerprint(output),"inputs":{str(p):fingerprint(p) for p in inputs}}
    (args.out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf8")
    print(json.dumps({k:v["counts"] for k,v in manifest.items()}))


if __name__=="__main__":main()
