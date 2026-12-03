"""Cheap source/request-only line prior; no teacher locations or code execution."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import time

def digest(value):return hashlib.sha256(value).hexdigest()

def rank(request,source):
    lines = source.splitlines()
    scores = [0.0]*(len(lines)+1)  # final slot is legal insertion at EOF
    wanted = set(re.findall(r"[a-z][a-z0-9_]*",request.lower()))-{"return","with","the","and","for","from","into","source","correct","assert","visible","checks","inspect","needed","output","one","literal","edit","final"}
    for i,line in enumerate(lines):
        words = set(re.findall(r"[a-z][a-z0-9_]*",line.lower()))
        scores[i] += min(4,len(words&wanted))*0.25
        if line.strip() and not line.lstrip().startswith('#'):scores[i] += 0.1
    try:
        for node in ast.walk(ast.parse(source)):
            if isinstance(node,ast.Return):weight = 3.0
            elif isinstance(node,(ast.Assign,ast.AugAssign,ast.AnnAssign)):weight = 2.0
            elif isinstance(node,(ast.If,ast.For,ast.While)):weight = 1.5
            elif isinstance(node,ast.Expr):weight = 0.5
            else:continue
            scores[node.lineno-1] += weight
    except SyntaxError:
        pass
    scores[-1] = 0.05
    order = sorted(range(1,len(scores)+1),key=lambda line:(-scores[line-1],line))
    return scores,order

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,required=True);parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    raw = args.input.read_bytes();rows = json.loads(raw);input_hash = digest(raw)
    started = time.monotonic()
    with args.out.open("x",encoding="utf-8") as stream:
        for row in rows:
            if set(row)&{"target_line","reference","take","put","hidden","extra_tests"}:raise ValueError("Teacher/hidden input forbidden")
            scores,order = rank(row["request"],row["source"])
            value = {"id":row["id"],"input_sha256":input_hash,"source_sha256":digest(row["source"].encode()),
                "line_count":len(row["source"].splitlines()),"location_count":len(scores),"scores":scores,"order":order,"tests_executed":0}
            stream.write(json.dumps(value)+"\n")
    print(json.dumps({"tasks":len(rows),"seconds":time.monotonic()-started,"tests_executed":0,"input_sha256":input_hash,"output_sha256":digest(args.out.read_bytes())}))

if __name__=="__main__":main()
