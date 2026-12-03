"""Source-labelled reference lookup for a local coding task."""
from collections import Counter
import re


class ReferenceLibrary:
    """Read only the documents supplied by the session owner."""
    def __init__(self, documents=None):
        self.docs = dict(documents or {})

    def lookup(self, args):
        base={"tool":"docs","ok":False,"status":"not_found","returncode":1,"stdout":"","stderr":"","changes":[],"truncated":False}
        if not isinstance(args,dict) or set(args)!={"query"} or not isinstance(args["query"],str) or not 1<=len(args["query"])<=300:
            return dict(base,status="rejected",stderr="Provide one bounded text query.")
        keywords=set(re.findall(r"[a-z0-9_]+",args["query"].lower()))-{"the","a","of","in","for","to","is","and"}
        scored=[]
        for name,record in self.docs.items():
            text=record["text"] if isinstance(record,dict) else record
            source=record.get("source",name) if isinstance(record,dict) else name
            title=set(re.findall(r"[a-z0-9_]+",name.lower()))
            body=Counter(re.findall(r"[a-z0-9_]+",text.lower()))
            score=4*len(title&keywords)+sum(min(2,body[k]) for k in keywords)
            if score:
                scored.append((-score,name,str(source),text))
        if not scored:
            return dict(base,stderr="No matching document in this session's reference collection.")
        _,name,source,text=min(scored)
        head=f"[{name}] {source}\n"
        return dict(base,ok=True,status="ok",returncode=0,stdout=head+text[:max(0,2200-len(head))],
                    truncated=len(head)+len(text)>2200)

    @classmethod
    def for_workspace(cls, root, allowed_files):
        docs={"workspace-tools":{"text":"Read or inspect a declared file before an edit. An edit replaces one exact occurrence. Run the public tests after the change; a command's actual return code is reported by the runtime.","source":"Orrery tools contract"}}
        for name in allowed_files:
            if name.startswith("docs/") and name.lower().endswith((".md",".txt")):
                path=(root/name).resolve()
                if path.is_relative_to(root.resolve()) and path.is_file() and path.stat().st_size<=65536:
                    docs[name]={"text":path.read_text(encoding="utf8"),"source":name}
        return cls(docs)
