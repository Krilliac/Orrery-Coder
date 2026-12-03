"""Bind repair, discovery, consolidation, portability and numerical results to their artifacts."""
import hashlib
import json
from pathlib import Path
from pointer import splice

HERE=Path(__file__).resolve().parent
def read(path):return json.loads((HERE/path).read_text(encoding="utf8"))
def sha(path):return hashlib.sha256((HERE/path).read_bytes()).hexdigest()
def jsonl(path):return [json.loads(l) for l in (HERE/path).read_text(encoding="utf8").splitlines() if l.strip()]

def main():
    selection=read("eval/model-selection.json")
    head=read("locator/selected/choice.json")
    picked=head["candidates"][head["selected_tag"]]
    assert picked["head_sha256"]==sha("locator/selected/head.safetensors")
    checkpoint=read("rtx/stage-B/step-1152/training.json")
    assert checkpoint["adapter_sha256"]==sha("rtx/stage-B/step-1152/repair-adapter.safetensors")
    results={}
    for path in sorted((HERE/"eval/scores").glob("*/metrics.json")):
        d=json.loads(path.read_text());assert d["complete"]
        r=d["groups"]["repair"];c=d["groups"]["working_control"]
        results[path.parent.name]={"tasks":r["tasks"],"greedy":r["methods"]["native_greedy"]["passes"],
            "K4":r["methods"]["public_selected_K4"]["passes"],"control_damage":c["methods"]["native_greedy"]["damage"]}
    boundary={}
    for kind,pub,priv,rank in (("hand_authored","eval/final/prepared-public.json","eval/final/private.json","final"),
                           ("source","data/source-holdout-public.json","eval/source-derived-input/private.json","source")):
        cases=read(pub);secrets={r["id"]:r for r in read(priv)}
        locs={r["id"]:r for r in jsonl("locator/"+rank+"-frozen-scores.jsonl")}
        places=[]
        for case in cases:
            if case["kind"]!="repair":continue
            where=splice(case["source"],secrets[case["id"]]["reference"])["line"]
            order=locs[case["id"]]["order"]
            assert locs[case["id"]]["source_sha256"]==hashlib.sha256(case["source"].encode()).hexdigest()
            places.append(order.index(where)+1)
        boundary[kind]={"tasks":len(places),"top1":sum(i<=1 for i in places),"top2":sum(i<=2 for i in places),
                        "top4":sum(i<=4 for i in places),"interpretation":"reference first-changed line; alternative fixes may exist"}
    project=read("project-memory/verified.json");assert project["earlier_answer"]=="19" and project["current_answer"]=="24" and not project["stale_training_record_valid"]
    knowledge=read("knowledge/proof-final/verification.json") if (HERE/"knowledge/proof-final/verification.json").is_file() else read("knowledge/proof/verification.json")
    portable=read("portable-memory/sonder-offline-verification.json")
    assert portable["actual_sonder_request_builder_used"] and not portable["gguf_inference_performed"]
    bundle=read("portable-memory/bundle-orrery/manifest.json")
    restored=read("portable-memory/orrery-roundtrip-verification.json")
    retrieval=read("retrieval/FINAL.json")
    portable_proof=read("portable-memory/FINAL_RECEIPT.json")
    assert restored["all_row_source_evidence_fingerprints_valid"] and restored["strict_hits_answer"]==project["current_answer"]
    assert portable_proof["zip_sha256"]==sha("portable-memory/bundle-orrery.zip")
    assert retrieval["complete"] and retrieval["artifacts"]["query.py"]==sha("retrieval/query.py")
    cons=read("consolidation/FINAL.json")
    score=read("consolidation/policy-v2/model-trial02/CPU-SCORES.json")
    out={"complete":True,"native_selected":selection["selected_label"],"starting_locator":head["candidates"]["primary"]["key"],
          "selected_locator":picked["key"],"selected_head":picked["head_sha256"],"repair_checkpoint":checkpoint,
          "native_scores":results,"reference_fault_line_coverage":boundary,
          "candidate_capacity":{"reused_mutation_tasks":read("search-r08/result.json")["summary"],
                                "new_structural_tasks":read("search-source/result.json")["summary"]},
          "budget_study":{n:read("budget-study/"+n+"/audit.json")["summary"] for n in ("r08-handwritten","r08-mutations","r09-structural")},
          "memory":{"scope":project["current_export"]["scope"],"before":project["earlier_answer"],"current":project["current_answer"],
                    "stale_valid":project["stale_training_record_valid"],"gap_resolved":knowledge["gap_queued_then_automatically_resolved_after_allowed_source_added"],
                    "project_export_rows":project["current_export"]["rows"],"consolidation":cons,
                    "model_policy":{k:v for k,v in score.items() if k!="results"},
                    "host_lookup":{k:retrieval[k] for k in ("fresh_queries_correct","abstention_regressions_passed","false_positive_answers","restart_passed","source_revision_deletion_passed","model_generated_answers")}},
          "portable":{"gguf_preflight":read("GGUF-PREFLIGHT.json"),"bundle_manifest_sha256":sha("portable-memory/bundle-orrery/manifest.json"),
                      "fact_rows":bundle["fact_rows"],"zip_sha256":portable_proof["zip_sha256"],
                      "restored_facts":restored["facts_rebuilt"],"transport":portable["mode"],
                      "weight_merge_probe":read("GGUF-WEIGHT-CHECK.json")}}
    (HERE/"RESULTS.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
    print(json.dumps({"locator":boundary,"selected":out["native_selected"],"portable_rows":bundle["fact_rows"]}))

if __name__=="__main__":main()
