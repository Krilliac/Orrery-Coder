from runner import *
def checked_decision():
    base=read(D/"decision.json")
    flags=read(D/"overlap-flags.json")
    assert flags["training_sha256"]==sha(D/"sft-data/train.jsonl")
    excluded={key:set(v) for key,v in flags["flagged"].items()}
    totals={};details={}
    def rows(label,split):
        p=D/("eval-"+label+"-"+split.replace("/","-"))/"score/results.jsonl"
        return {r["id"]:r["passed"] for l in p.read_text(encoding="utf8").splitlines() if (r:=json.loads(l))}
    for label in base["blind"]:
        byset={}
        for s in ("mbpp/final","humaneval/final"):
            result=rows(label,s)
            keep={k:v for k,v in result.items() if k not in excluded[s]}
            byset[s]={"passed":sum(keep.values()),"total":len(keep),"excluded":len(result)-len(keep)}
        details[label]=byset;totals[label]=sum(x["passed"] for x in byset.values())
    best=base["candidate"];gain=totals[best]-totals["released-dense"];ok=base["promote"] and gain>=2
    detailsdev={}
    for label in base['dev']:
        r=rows(label,'mbpp/development');ids=set(r)-excluded['mbpp/development']
        detailsdev[label]={"passed":sum(r[i] for i in ids),"tasks":len(ids)}
    result={**base,"strict_blind":details,"strict_dev":detailsdev,"strict_gain":gain,"initial_rule_promote":base["promote"],"promote":bool(ok),
        "selected_label":best if ok else "released-dense","selected":base["models"][best if ok else "released-dense"],
        "decision_sha256":sha(D/"decision.json"),"overlap_flags_sha256":sha(D/"overlap-flags.json")}
    if (D/"reviewed-decision.json").is_file():
        if result!=read(D/"reviewed-decision.json"):raise RuntimeError("Decision inputs changed")
    else:write(D/"reviewed-decision.json",result)
    return result
if __name__=="__main__":print(json.dumps(checked_decision()))
