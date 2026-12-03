"""Let the project memory recall this run's measured outcomes with their source hashes."""
import importlib.util
import json
from pathlib import Path
import tempfile

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("orrery_client", HERE/"client/orrery.py")
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)
from memory_snapshot import file_hash


def main():
    folder = HERE / "learning/runs-retry1"
    definitions = [
        ("grounded_final", "How many held-out facts did the round ten memory model answer after its own verified lookup?",
         folder/"specialist-final-episodes.json", ("summary","grounded_correct")),
        ("missing_final", "How many missing settings did the round ten memory model correctly look up and mark unknown?",
         folder/"specialist-final-episodes.json", ("summary","researched_abstentions")),
        ("coding_final", "How many frozen coding repairs did the round ten memory candidate pass?",
         folder/"B-coding.json", ("summary","frozen_functional")),
        ("live_project", "How many live project revision checks did the round ten memory model answer through its own lookup?",
         HERE/"live-b/RESULT.json", ("correct_after_model_lookup",)),
        ("annotations", "How many additional new facts were answered when the client accepted valid docs annotations?",
         HERE/"learning/compatibility/RESULT.json", ("incremental_grounded_correct",)),
    ]
    notes = []
    for key, question, file, fields in definitions:
        value = json.loads(file.read_text(encoding="utf8"))
        for field in fields:
            value = value[field]
        evidence = f"{file.relative_to(HERE).as_posix()} sha256={file_hash(file)} JSON pointer /{'/'.join(fields)}"
        notes.append({"id":key, "question":question, "value":value, "excerpt":evidence})
    scope = "orrery-local-experience"
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        root=Path(tmp)
        state=root/"updated"
        app.restore_project(HERE/"orrery-project-memory.zip", state, scope)
        source=state/"round10-measurements.json"
        source.write_text(json.dumps({"provenance":"Value selected from the identified local test receipt","facts":notes},
                                    indent=2),encoding="utf8")
        catalog=state/"catalog.json"
        catalog_data=json.loads(catalog.read_text(encoding="utf8"))
        catalog_data["sources"].append({"kind":"fact_notes","id":"round10-measurements","path":source.name,"trusted":True,
                                      "revision":file_hash(source),"fact_ids":[note["id"] for note in notes]})
        catalog.write_text(json.dumps(catalog_data,indent=2),encoding="utf8")
        out=HERE/"orrery-learned-memory.zip"
        with app.discovery_library(state) as discovery:
            stored=app.archive_state(state,scope,out,discovery)
        assert stored["project_facts"]==10 and stored["discoveries"]==1
        fresh=root/"moved"
        app.restore_project(out,fresh,scope)
        checked={}
        for note in notes:
            result=app.lookup(fresh,note["question"])
            assert result["ok"] and result["answer"]==str(note["value"])
            checked[note["id"]]={"answer":result["answer"],"fact_id":result["fact_id"],"evidence":note["excerpt"]}
        with app.PersistentReferenceLibrary(fresh/"state.sqlite",fresh/"catalog.json",scope) as project:
            with app.discovery_library(fresh) as discovery:
                dataset=HERE/"current-verified-experiences.jsonl"
                app.export_examples(project,discovery,app.TOOL_POLICY,dataset)
                train=app.verify_examples(project,discovery,app.TOOL_POLICY,dataset)
    receipt={"snapshot":stored,"restored_new_facts":checked,"verified_training_data":train,"weight_update_performed":False}
    (HERE/"LEARNED-MEMORY.json").write_text(json.dumps(receipt,indent=2),encoding="utf8")
    print(json.dumps({"snapshot_facts":stored["project_facts"],"discoveries":stored["discoveries"],
                      "new_answers":[v["answer"] for v in checked.values()],"training_rows":train["records_checked"]}))


if __name__=="__main__":
    main()
