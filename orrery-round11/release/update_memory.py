"""Append the final run's aggregate, source-backed measurements to the existing portable project memory."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile

HERE=Path(__file__).resolve().parent
ROUND=HERE.parent
WORK=ROUND.parent
spec=importlib.util.spec_from_file_location("orrery_packaged_client",WORK/"orrery-round10/client/orrery.py")
app=importlib.util.module_from_spec(spec);spec.loader.exec_module(app)


def main():
    p=argparse.ArgumentParser();p.add_argument("--evaluation",required=True,type=Path);args=p.parse_args()
    entries=[
        ("size","How many parameters does the round eleven widened dense model contain?",ROUND/"growth/PARITY.json",("counts","total_params")),
        ("rtx_steps","How many full-parameter workstation updates finished in the first round eleven 1B training run?",
         ROUND/"full-training/RESULT.json",("total_steps",)),
        ("native_facts","How many fresh facts did the assessed round eleven 1B model answer after the correct lookup?",
         args.evaluation,("fresh_qa","grounded_correct")),
        ("native_absent","How many fresh missing facts did the assessed round eleven 1B model look up and mark unknown?",
         args.evaluation,("fresh_qa","researched_abstentions")),
        ("native_repairs","How many fresh repair tasks did the assessed round eleven 1B model fix with one edit?",
         args.evaluation,("fresh_code","functional_repairs")),
        ("native_controls","How many working functions did the assessed round eleven 1B model preserve and finish on the fresh checks?",
         args.evaluation,("fresh_code","working_completed")),
    ]
    notes=[]
    for name,question,path,pointer in entries:
        raw=path.read_bytes();value=json.loads(raw)
        for key in pointer:value=value[key]
        notes.append({"id":name,"question":question,"value":value,
                      "excerpt":f"{path.resolve().relative_to(ROUND).as_posix()} SHA256 {hashlib.sha256(raw).hexdigest()} pointer /{'/'.join(pointer)}"})
    scope="orrery-local-experience"
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        state=Path(tmp)/"project"
        app.restore_project(WORK/"orrery-round10/orrery-learned-memory.zip",state,scope)
        measurements=state/"round11-measurements.json"
        measurements.write_text(json.dumps({"provenance":"Aggregates from measured and audited local model outputs","facts":notes},
                                           indent=2),encoding="utf8")
        cat=state/"catalog.json";catalog=json.loads(cat.read_text(encoding="utf8"))
        catalog["sources"].append({"kind":"fact_notes","id":"round11-measurements","path":measurements.name,
            "trusted":True,"revision":hashlib.sha256(measurements.read_bytes()).hexdigest(),"fact_ids":[n["id"] for n in notes]})
        cat.write_text(json.dumps(catalog,indent=2),encoding="utf8")
        with app.discovery_library(state) as discovered:
            stored=app.archive_state(state,scope,HERE/"project-memory.zip",discovered)
        second=Path(tmp)/"restored"
        fresh=app.restore_project(HERE/"project-memory.zip",second,scope)
        for note in notes:
            item=app.lookup(second,note["question"])
            if not item["ok"] or item["answer"]!=str(note["value"]):raise ValueError("Restored measurement mismatch")
    result={"scope":scope,"summary":stored,"fresh_fact_count":fresh["facts_rebuilt"],"new_verified_aggregates":len(notes),
            "stored_after_training":True,"carried_into_weights":False}
    (HERE/"MEMORY-RECEIPT.json").write_text(json.dumps(result,indent=2),encoding="utf8");print(json.dumps(result))

if __name__=="__main__":main()
