"""Audit the frozen choices and aggregate paired experiments for the research report."""
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf8"))


def sha(name):
    with (HERE/name).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def main():
    s=read("scored/summary.json")
    selection=read("scored/selection.json")
    training=read("trained/training.json")
    data=read("data/audit.json")
    protocol=read("eval/protocol.json")
    assert sha("scored/selection.json")==s["selection_sha256"]
    assert not selection["hidden_tests_read"] and not s["hidden_tests_used_for_selection"]
    assert sha("trained/repair-adapter.safetensors")==training["adapter_sha256"]
    for split in ("train","dev"):
        assert training["data_sha256"][split]==data["files"][split+".jsonl"]==sha("data/"+split+".jsonl")
    assert protocol["prepared_public_sha256"]==sha("eval/prepared-public.json")
    poolpaths={"main":"paired-eval/main","node":"node/eval","parent":"main-parent"}
    selected={r["id"]:r for r in selection["results"]}
    pools={}
    for key,folder in poolpaths.items():
        name=folder+"/candidates.jsonl"
        rec=read(folder+"/generation.json")
        assert selection["input_hashes"][key]==rec["candidates_sha256"]==sha(name)
        pools[key]=[json.loads(line) for line in (HERE/name).read_text(encoding="utf8").splitlines()]
    rows=[r for r in s["results"] if r["kind"]=="repair"]
    assert len(rows)==24 and len(set(r["family"] for r in rows))==24
    for r in s["results"]:
        task=selected[r["id"]]
        for method,choice in task["selected"].items():
            order=choice["proposal_order"]
            expected="safe_original" if task["original_public_passed"] else next(
                (k for k in order if task["assessments"][k]["public_passed"]),order[0])
            assert expected==choice["chosen"]
            passed=r["original_all_passed"] if expected=="safe_original" else r["candidate_grades"][expected]["all_passed"]
            assert bool(passed)==r["methods"][method]
    per_origin={}
    for key in poolpaths:
        assessments=[r["candidate_grades"][key+str(i)] for r in rows for i in range(4)]
        per_origin[key]={"proposals":len(assessments),"source_changed":sum(a["changed"] for a in assessments),
            "source_unchanged":sum(not a["changed"] for a in assessments),
            "public_only_passes":sum(a["public_passed"] and not a["all_passed"] for a in assessments),
            "tasks_with_passing_proposal":sum(any(r["candidate_grades"][key+str(i)]["all_passed"] for i in range(4)) for r in rows)}
    main_solved={r["id"] for r in rows if r["methods"]["main_K"]}
    ensemble_solved={r["id"] for r in rows if r["methods"]["ensemble_K"]}
    result={"complete":True,"groups":s["groups"],"parent_to_tuned":s["parent_to_tuned"],
        "ensembled_added":sorted(ensemble_solved-main_solved),"ensembled_lost":sorted(main_solved-ensemble_solved),
        "eligible_repair_candidates":per_origin,"passing_families":{name:[r["family"] for r in rows if r["methods"][name]]
             for name in ("parent_greedy","greedy","parent_K","main_K","node_K","ensemble_K","hybrid_K")},
        "frozen_selection_sha256":s["selection_sha256"],"model_adapter_sha256":training["adapter_sha256"]}
    timing={"complete":True,"full_pair_controller":read("paired-eval/controller.json"),"full_node":read("node/eval-controller.json"),
        "six_pair_controller":read("paired-latency/controller.json"),"six_node":read("node/latency-controller.json"),
        "six_main_warm_seconds":read("paired-latency/main/generation.json")["seconds"],
        "six_solo_warm_seconds":read("solo-latency/generation.json")["seconds"],
        "six_solo_controller":read("solo-latency/controller.json"),
        "scope":"Six identical task IDs, four real proposals each. Cold wall time measured through candidate collection. Generation totals exclude selector/scoring. One paired trial."}
    for name,obj in (("VERIFIED_SUMMARY.json",result),("VERIFIED_TIMING.json",timing)):
        (HERE/name).write_text(json.dumps(obj,indent=2)+"\n",encoding="utf8")
    print(json.dumps(per_origin));print(result["passing_families"])


if __name__=="__main__":
    main()
