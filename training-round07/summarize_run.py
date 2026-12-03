"""Distill the independent scoring receipts and training clock for the finished run."""
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf8"))


def digest(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def scores(groups):
    fix=groups["repair"];control=groups["working_control"]
    return {"repairs":fix["tasks"],"greedy":fix["methods"]["native_first"]["passes"],
        "public_selected_four":fix["methods"]["public_selected_K"]["passes"],"valid":fix["proposal_valid"],
        "proposals":fix["proposals"],"controls":control["tasks"],"greedy_control_damage":control["raw_first"]["damage"],
        "working_source_preserved":control["raw_first"]["source_all_passed"]}


def main():
    clock=read("run/clock.json");done=read("run/complete.json")
    assert done["complete"] and done["finish"]>=clock["deadline_epoch"]
    trained=read("run/checkpoints/last/training.json");locked=read("dev-weights-audit.json")
    confirm=read("eval/confirmation/comparison.json");sens=read("eval/confirmation/sensitivity.json")
    assert locked["selected"]==confirm["selected_label"] and confirm["complete"]
    prior=read("prior-suite-diagnostic/result.json")
    assert prior["last_adapter_sha256"]==trained["adapter_sha256"]
    mined=read("node/MINING-TOTALS.json")
    assert mined["complete"]
    marks=[json.loads(l) for l in (HERE/"run/checkpoints.jsonl").read_text().splitlines()]
    for mark in marks:
        assert mark["adapter_sha256"]==digest(HERE/"run/checkpoints"/mark["tag"]/"repair-adapter.safetensors")
    selected_path="run/checkpoints/"+locked["selected"]+"/repair-adapter.safetensors"
    metrics={"completed":True,"clock_hours":clock["duration_seconds"]/3600,"optimizer_steps":done["step"],
        "training_input_tokens":done["input_tokens"],"training_target_tokens":done["target_tokens"],
        "examples_by_pool":done["examples_by_pool"],"trainable_parameters":2170880,
        "peak_rtx_torch_bytes":done["peak_allocated_bytes"],"snapshot_count":len(marks),"selected":locked["selected"],
        "selected_adapter":selected_path,"selected_sha256":digest(HERE/selected_path),"last_sha256":trained["adapter_sha256"],
        "development":{label:scores(r["groups"]) for label,r in locked["checks"].items()},
        "fresh_final":{"starting":scores(confirm["starting"]["groups"]),"selected":scores(confirm["selected"]["groups"]),
            "same_checkpoint":confirm["tied_by_construction"]},"sensitivity":sens,
        "previous_suite":{k:prior["groups"]["repair"]["passes"][k] for k in ("parent_greedy","greedy","parent_K","main_K")},
        "previous_controls":{k:prior["groups"]["working_control"]["native_greedy"][k] for k in ("parent","main")},
        "radeon_mining":{k:v for k,v in mined.items() if k not in {"batches","active_node_pools","screened_prior_rows"}},
        "radeon_sample_draws_in_training":sum(v for k,v in done["examples_by_pool"].items() if k.startswith("node-recovery-"))}
    (HERE/"RESULTS.json").write_text(json.dumps(metrics,indent=2)+"\n",encoding="utf8")
    print(json.dumps({k:v for k,v in metrics.items() if k in ("optimizer_steps","training_input_tokens",
        "training_target_tokens","selected","fresh_final","previous_suite","snapshot_count","radeon_sample_draws_in_training")}))


if __name__=="__main__":main()
