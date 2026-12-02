"""Audit possible exact content collisions without printing held-out text."""
import ast,hashlib,json,re,sys,warnings
from collections import defaultdict
from pathlib import Path
from runner import D,ROOT,REPO,sha,read,write
sys.path.insert(0,str(REPO))
from orrery.prepare_coding_data import python_blocks
def norm(text):
    s=text.split("Implement these exact Python interfaces:")[0].split("Return Python code only.")[0]
    return " ".join(re.findall(r"[a-z0-9_]+",s.lower()))
def key(s):return hashlib.sha256(s.encode()).hexdigest()
def canonical_function(text):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",SyntaxWarning);m=ast.parse(text)
    except (SyntaxError,ValueError,RecursionError):return []
    result=[]
    for fn in m.body:
        if not isinstance(fn,ast.FunctionDef):continue
        if ast.get_docstring(fn,clean=False):fn.body=fn.body[1:]
        for n in ast.walk(fn):
            if isinstance(n,ast.arg):n.annotation=None
            if isinstance(n,ast.FunctionDef):n.returns=None;n.type_comment=None
        local={}
        for n in ast.walk(fn):
            if isinstance(n,ast.arg):local.setdefault(n.arg,"v"+str(len(local)))
            if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Store):local.setdefault(n.id,"v"+str(len(local)))
        local[fn.name]="_fn"
        for n in ast.walk(fn):
            if isinstance(n,ast.arg):n.arg=local[n.arg]
            if isinstance(n,ast.Name):n.id=local.get(n.id,n.id)
        fn.name="_fn"
        result.append((key(ast.dump(fn,include_attributes=False)),sum(1 for _ in ast.walk(fn))))
    return result
def run():
    known=defaultdict(set);codes=defaultdict(set);files={}
    for label in ("mbpp/development","mbpp/final","humaneval/final"):
        f=ROOT/"eval/foundation-03"/label/"suite.json";files[label]=sha(f)
        for a in read(f)["tasks"]:
            known[key(norm(a["prompt"]))].add(label)
            for sig,size in canonical_function(a["reference"]):codes[sig].add((label,size))
    counts=defaultdict(int); touched=defaultdict(set)
    for line in (D/"sft-data/train.jsonl").open(encoding="utf8"):
        row=json.loads(line);p=row.get("prompt") or next(m["content"] for m in row["messages"] if m["role"]=="user")
        for label in known.get(key(norm(p)),set()):counts[label+"_identical_question"]+=1
        if row.get("target_format")=="tool":continue
        for code in python_blocks(row["response"]) or [row["response"]]:
            for sig,n in canonical_function(code):
                for label,size in codes.get(sig,set()):
                    category="short_code" if size<35 else "longer_code"
                    counts[label+"_"+category+"_training_rows"]+=1;touched[label+"_"+category].add(sig)
    result={"actual_training_sha256":sha(D/"sft-data/train.jsonl"),"evaluation_sha256":files,"counts":dict(counts),
        "distinct_matching_implementations":{k:len(v) for k,v in touched.items()},
        "scope":"Exact normalized user question and function AST modulo local identifiers/docstrings/return annotations; no evaluation text retained",
        "limitation":"Code-only collisions can be ordinary shared implementations. This is not a semantic decontamination proof."}
    write(D/"overlap-audit.json",result);print(json.dumps(result))
if __name__=="__main__":run()
