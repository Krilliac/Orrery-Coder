"""Feed measured, attributable project experience into Orrery's persistent docs interface."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/"knowledge"))
from memory import PersistentReferenceLibrary

SCOPE="orrery-local-experience"
QUESTIONS={
    "strict_hits":"How many development functions had the correct line ranked first?",
    "two_hits":"How many development functions had the correct line in the top two?",
    "locator_head":"What is the fingerprint of the evaluated fault locator?",
    "repair_lesson":"What literal code change passed the checks in the stored repair example?",
    "case_id":"Which training case supplied the saved repair example?",
}

def read(path):return json.loads(path.read_text(encoding="utf8"))
def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def jsonl(path):return [json.loads(l) for l in path.read_text(encoding="utf8").splitlines() if l.strip()]
def write(path,value):
    tmp=path.with_suffix(".partial");tmp.write_text(json.dumps(value,indent=2)+"\n",encoding="utf8");tmp.replace(path)

def observations(tag):
    root=HERE/"locator";choice=read(root/"selected/choice.json")
    name=choice["selected_tag"] if tag=="current" else "primary"
    rank=choice["candidates"][name];model=root/name/"head.safetensors"
    assert rank["head_sha256"]==sha(model)
    mined=HERE.parent/"training-round07/node/mine01"
    verified=read(mined/"verification.json")
    for filename in ("accepted-sft.jsonl","grades.jsonl"):
        assert sha(mined/filename)==verified["files"][filename]
    row=next(r for r in jsonl(mined/"accepted-sft.jsonl") if r["parent_train_provenance"]["split"]=="train")
    origin=row["parent_train_provenance"];index=int(row["id"].rsplit("/",1)[1]);cid=origin["fixture_id"]
    grade=next(r for r in jsonl(mined/"grades.jsonl") if r["id"]==cid and r["candidate_index"]==index)
    assert grade["accepted"] and grade["public_passed"] and grade["private_passed"] and grade["changed"]
    generated=next(r for r in jsonl(mined/"candidates.jsonl") if r["id"]==cid)["candidates"][index]["text"]
    assert json.loads(generated)==json.loads(row["response"]) and hashlib.sha256(generated.encode()).hexdigest()==origin["candidate_sha256"]
    assert sha(mined/"candidates.jsonl")==read(mined/"generation.json")["candidate_sha256"]
    action=json.loads(generated)["args"]
    return {"strict_hits":rank["key"][0],"two_hits":rank["key"][1],"locator_head":rank["head_sha256"],
        "repair_lesson":{"old":action["old"],"new":action["new"]},"case_id":cid,
        "evidence":{"locator_choice_sha256":sha(root/"selected/choice.json"),"locator_tag":name,
            "graded_repair_sha256":sha(mined/"grades.jsonl"),"model_proposal_sha256":origin["candidate_sha256"],
            "candidate_index":index,"passed_public":True,"passed_extra":True}}

def sync(out,tag):
    values=observations(tag)
    write(out/"observations.json",values)
    write(out/"catalog.json",{"schema":"orrery-local-knowledge-v1","scope":SCOPE,
        "sources":[{"id":"measured-orrery-experience","path":"observations.json","kind":"json_settings",
           "trusted":True,"tag":"local_verified_experiment_receipts","revision":values["evidence"]["locator_tag"],
           "facts":[{"id":key,"question":q,"pointer":[key]} for key,q in QUESTIONS.items()]}],"probes":{}})

def main():
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["sync","demo","ask"])
    p.add_argument("--out",type=Path,required=True);p.add_argument("--query");a=p.parse_args()
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=a.mode!="demo")
    def library():return PersistentReferenceLibrary(out/"memory.sqlite",out/"catalog.json",SCOPE)
    if a.mode=="ask":
        sync(out,"current")
        with library() as lib:print(json.dumps(lib.lookup({"query":a.query}),ensure_ascii=False))
        return
    if a.mode=="sync":
        sync(out,"current")
        with library() as lib:print(json.dumps(lib.research(max_jobs=8,max_rounds=2),default=str))
        return
    sync(out,"historical")
    with library() as lib:
        earlier=lib.ask(QUESTIONS["strict_hits"]);first=lib.export(out/"before.jsonl")
        old=next(r for r in jsonl(out/"before.jsonl") if r["question"]==QUESTIONS["strict_hits"])
    sync(out,"current")
    with library() as lib:
        run=lib.research(max_jobs=8,max_rounds=2)
        later=lib.ask(QUESTIONS["strict_hits"]);lesson=lib.ask(QUESTIONS["repair_lesson"])
        after=lib.export(out/"after.jsonl");old_valid=lib.validate_record(old)["valid"]
    assert earlier["knowledge"]["answer"]=="19" and later["knowledge"]["answer"]=="24"
    assert not old_valid and lesson["ok"] and after["rows"]==5
    result={"complete":True,"actual_source_receipts":True,"historical_then_current_replay":True,
        "earlier_answer":earlier["knowledge"]["answer"],"current_answer":later["knowledge"]["answer"],
        "stale_training_record_valid":old_valid,"verified_past_repair":lesson["knowledge"]["answer"],
        "previous_export":first,"current_export":after,"rescan":run}
    write(out/"verified.json",result);print(json.dumps(result,default=str))

if __name__=="__main__":main()
