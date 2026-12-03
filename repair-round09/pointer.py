"""Numbered-source repair representation and deterministic translation to native actions."""
import json
from pathlib import PurePosixPath

SYSTEM = ("You repair small Python functions. Use the request, numbered source and visible checks. "
          'Answer with one JSON object, {"line":N,"take":K,"put":"replacement code"}. '
          "Starting at line N, replace K complete lines; preserve indentation and newlines. "
          "Use K=0 to insert before N. If the source already works, use line zero, take zero and an empty put.")


def splice(before,after):
    a=before.splitlines(keepends=True);b=after.splitlines(keepends=True);left=0
    while left<min(len(a),len(b)) and a[left]==b[left]:left+=1
    if a==b:return {"line":0,"take":0,"put":""}
    right=0
    while right<min(len(a)-left,len(b)-left) and a[-1-right]==b[-1-right]:right+=1
    return {"line":left+1,"take":len(a)-right-left,"put":"".join(b[left:len(b)-right])}


def messages(case,focus=None):
    lines=case["source"].splitlines()
    numbered="\n".join(f"{i} | {line}" for i,line in enumerate(lines,1))
    checks="\n".join(case.get("tests",case.get("public_tests",[])))
    request=case.get("request","Repair this function.")
    # Only the public projection of a case enters the model.
    content=f"{request}\n\nNumbered source:\n{numbered}\n{len(lines)+1} | <end of file>\n\nVisible checks:\n{checks}"
    for message in reversed(case.get("messages",[])):
        if message.get("role")!="tool":continue
        try:receipt=json.loads(message["content"])
        except (KeyError,ValueError,TypeError):continue
        if receipt.get("tool")!="tests":continue
        observed=[line[:240] for line in str(receipt.get("stdout","")).splitlines()
                  if line.startswith(("Observed:","Expected:"))]
        if observed:content+="\n\nActual public execution:\n"+"\n".join(observed[:2])
        break
    if focus is not None:
        text=lines[focus-1] if 1<=focus<=len(lines) else "<end of file>"
        content+=f"\n\nInvestigate proposed location {focus}: {text}\nProduce a repair beginning there, or a no-change splice at that location."
    return [{"role":"system","content":SYSTEM},{"role":"user","content":content}]


def target_string(patch):
    return json.dumps({k:patch[k] for k in ("line","take","put")},ensure_ascii=False,separators=(",",":"))


def apply(source,patch):
    if not isinstance(patch,dict) or set(patch)!={"line","take","put"}:raise ValueError("Unexpected patch schema")
    line,take,put=patch["line"],patch["take"],patch["put"]
    if type(line) is not int or type(take) is not int or not isinstance(put,str):raise ValueError("Invalid patch types")
    if line==0 and take==0 and put=="":return source
    parts=source.splitlines(keepends=True)
    if line<1 or line>len(parts)+1 or take<0 or line-1+take>len(parts):raise ValueError("Line range outside source")
    return "".join(parts[:line-1])+put+"".join(parts[line-1+take:])


def native(case,patch,wire):
    """Produce one unique literal edit with sufficient unchanged source context."""
    source=case["source"];after=apply(source,patch)
    path=case["path"]
    if (not isinstance(path,str) or not path or "\\" in path or ":" in path or PurePosixPath(path).is_absolute()
            or any(p in ("",".","..") for p in path.split("/"))):raise ValueError("Unsafe path")
    if after==source:return wire({"tool":"final","args":{"answer":"No source change proposed.","confidence":"low"}})
    lines=source.splitlines(keepends=True);left=patch["line"]-1;right=left+patch["take"];new=patch["put"]
    while True:
        old="".join(lines[left:right])
        if old and source.find(old)==source.rfind(old) and source.replace(old,new,1)==after:
            return wire({"tool":"edit","args":{"path":path,"old":old,"new":new}})
        if left>0:
            left-=1;new=lines[left]+new
        elif right<len(lines):
            new+=lines[right];right+=1
        else:raise ValueError("Source has no unique nonempty literal anchor")


def static_order(case):
    lines=case["source"].splitlines();words=set(case.get("request","").lower().split())
    def score(item):
        i,text=item;v=text.strip()
        if not v or v.startswith(("#","def ","import ","from ")):return -10.
        base=2. if v.startswith("return ") else 1.0 if v.startswith(("if ","elif ","for ","while ")) else .6
        return base+min(.4,.1*len(words.intersection(v.lower().split())))+.05*i/max(1,len(lines))
    return [i for i,_ in sorted(enumerate(lines,1),key=lambda it:(-score(it),it[0]))]+[len(lines)+1]
