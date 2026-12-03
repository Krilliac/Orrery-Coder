"""Build the local coding SFT mix, keeping all derived tasks in their parents' splits."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re

from orrery.prepare_coder_mix import code_answer
from orrery.prepare_coding_data import file_digest, python_blocks


def read(path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def key(row):
    content = row.get("prompt") or json.dumps(row["messages"], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(" ".join(content.lower().split()).encode()).hexdigest()


def code_fingerprints(row):
    answer=row["response"]
    blocks=python_blocks(answer) or [answer]
    return {hashlib.sha256(" ".join(b.split()).encode()).hexdigest() for b in blocks if len(b.strip())>=55}


def build_split(base, bigcode, preferences, multilingual, split, seed, max_multilang, max_extra_python):
    rng = random.Random(seed)
    rows = list(read(base))
    counts = Counter({"existing": len(rows)})
    for row in read(preferences):
        parts = row["prompt"].split("Broken implementation:", 1)
        if len(parts) != 2 or "Examples (all must hold):" not in parts[1]:
            continue
        spec = parts[0].partition("\n\n")[2].strip()
        cases = parts[1].split("Examples (all must hold):", 1)[1].strip()
        if not spec or not cases:
            continue
        rows.append(dict(messages=[
            {"role":"user","content":"Write a Python function called solve. "+spec},
            {"role":"assistant","content":row["rejected"]},
            {"role":"user","content":"Please fix the implementation. It should satisfy these examples:\n"+cases+
             "\nReturn the corrected function."}
        ], response=row["chosen"], source=row["source"]))
        counts["multi_turn_repair"] += 1
    for row in read(bigcode):
        mode = rng.random()
        if mode >= 0.19:
            continue
        spec = code_answer(row["response"])
        if not spec:
            continue
        signature, code = spec
        if mode < 0.09:
            # Use the source author's explanation of this exact function.
            chunks = row["response"].split(chr(96)*3)
            prose = chunks[-1].strip() if len(chunks)==3 else ""
            if 65 <= len(prose) <= 1400 and not re.search(r"(?i)here is|here's|the following code|example usage:",prose):
                rows.append(dict(prompt="Explain this Python implementation and what it returns.\n\n"+code,
                                 response=prose, source=row["source"]))
                counts["explain_code"] += 1
        else:
            lines = code.splitlines()
            if 5 <= len(lines) <= 80 and len(lines[-1].strip()) > 1 and lines[-1].startswith((" ","\t")):
                missing = lines[-1]
                partial = "\n".join(lines[:-1]+[missing[:len(missing)-len(missing.lstrip())]+"# missing implementation"])
                rows.append(dict(prompt="Restore the missing implementation and return the complete Python code.\n\n"
                                 +row["prompt"]+"\n\n"+partial, response=code, source=row["source"]))
                counts["complete_code"] += 1
    if multilingual:
        extra = list(read(multilingual))
        rng.shuffle(extra)
        python_rows=[row for row in extra if row["language"]=="python"]
        other_rows=[row for row in extra if row["language"]!="python"]
        for row in python_rows[:max_extra_python]+other_rows[:max_multilang]:
            rows.append({k:row[k] for k in ("prompt","response","source","language")})
            counts["additional_"+row["language"]] += 1
    rng.shuffle(rows)
    return rows,dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--base",type=Path,required=True)
    parser.add_argument("--multi-train",type=Path)
    parser.add_argument("--multi-dev",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--seed",type=int,default=1493)
    parser.add_argument("--max-multilang",type=int,default=14000)
    parser.add_argument("--max-extra-python",type=int,default=12000)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    seen=set()
    dev_code=set()
    manifest={}
    for split in ("dev","train"):
        paths=[args.base/f"{split}.jsonl",args.data/f"code_{split}.jsonl",args.data/"curriculum"/f"prefs_{split}.jsonl"]
        mult = args.multi_dev if split=="dev" else args.multi_train
        div=1 if split=="train" else 16
        rows,counts=build_split(*paths,mult,split,args.seed,args.max_multilang//div,args.max_extra_python//div)
        out=args.out/f"{split}.jsonl"
        n=0
        with out.open("x",encoding="utf8") as f:
            for row in rows:
                k=key(row)
                fingerprints=code_fingerprints(row)
                if k in seen or (split=="train" and fingerprints.intersection(dev_code)):continue
                if split=="dev":dev_code.update(fingerprints)
                seen.add(k);f.write(json.dumps(row,ensure_ascii=False)+"\n");n+=1
        sources=paths+([mult] if mult else [])
        manifest[split]={"rows":n,"before_dedup":counts,"deduplicated":len(rows)-n,"sha256":file_digest(out),
                         "inputs":[{"name":str(p.relative_to(args.data)),"sha256":file_digest(p)} for p in sources]}
    (args.out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf8")
    print(json.dumps(manifest))


if __name__=="__main__":
    main()
