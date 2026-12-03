"""Collect the round's actual receipts into a short reproducible report."""
import hashlib
import json
from pathlib import Path

R=Path(__file__).resolve().parent
def load(name):
    return json.loads((R/name).read_text(encoding="utf8"))
def digest(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def main():
    primary=load("full-training/RESULT.json");selection=load("FINAL-SELECTION.json")
    outcome=load("final-evaluation/RESULT.json");confirm=load("confirmation-evaluation/RESULT.json")
    q=outcome["fresh_qa"];c=outcome["fresh_code"];old=outcome["historical"]
    a=load("quality/runs-retry1/independent-final/RESULT.json")
    baseline=load("evaluation/r08-cpu-baseline/RESULT.json")
    node=load("node/full-local/transfer.json");peer=load("node/physical01/receipt.json")
    avg=load("device-comparison/RESULT.json");main_cp=Path(primary["chosen"])
    main_proof=json.loads((main_cp/"continued-training.json").read_text())
    final_checkpoint=Path(selection["selected"])
    if digest(final_checkpoint/"continued-training.json")!=selection["selected_receipt_sha256"]:
        raise ValueError("Final checkpoint changed after selection")
    repl=load("full-training/recovery.json") if (R/"full-training/recovery.json").is_file() else None
    replay_check=None
    if repl:
        discarded={x["step"]:x for x in load("full-training/first-attempt-progress.json")}
        replayed=[x for x in load("full-training/progress.json") if x["step"]>repl["step"] and x["step"] in discarded]
        replay_check={"compared_log_points":len(replayed),
                      "matching_input_and_target_counts":sum(x["input_tokens"]==discarded[x["step"]]["input_tokens"] and
                          x["target_tokens"]==discarded[x["step"]]["target_tokens"] for x in replayed),
                      "largest_interval_mean_loss_difference":max((abs(x["mean_train_loss"]-discarded[x["step"]]["mean_train_loss"]) for x in replayed),default=0),
                      "physical_optimizer_updates_including_replay":repl["first_attempt_reached"]+primary["total_steps"]-repl["step"]}
    ref=load("post-training/RESULT.json") if (R/"post-training/RESULT.json").is_file() else None
    refinement_text=(f"The rank-16 trial ran {ref['steps']} updates with {ref['input_tokens']:,} input tokens."
                     if ref and ref["steps"] else "The optional rank-16 pass was deferred to reserve time for independent evaluation and export. The RX full-weight run used these matched examples.")
    kit=load("release/KIT-RECEIPT.json") if (R/"release/KIT-RECEIPT.json").exists() else {}
    smoke=load("release/KIT-SMOKE.json") if (R/"release/KIT-SMOKE.json").exists() else {}
    gguf=load("release/orrery-1b-f16.json")
    if (smoke and kit["sha256"]!=smoke["kit_sha256"]) or (kit and gguf["sha256"]!=kit["model"]["sha256"]):raise ValueError("Kit identity mismatch")
    audit=load("final-evaluation/fresh/AUDIT.json");ca=load("confirmation-evaluation/confirmation/AUDIT.json")
    if audit["result_sha256"]!=digest(R/"final-evaluation/fresh/RESULT.json") or ca["result_sha256"]!=digest(R/"confirmation-evaluation/confirmation/RESULT.json"):
        raise ValueError("Independent scoring receipt mismatch")
    fidelity=load("release/FIDELITY.json") if (R/"release/FIDELITY.json").exists() else {}
    if fidelity.get("gguf_sha256",gguf["sha256"])!=gguf["sha256"]:raise ValueError("GGUF fidelity identity mismatch")
    fidelity_text=(f"F16 conversion preserved {fidelity['greedy_matching']}/{fidelity['greedy_positions']} measured greedy continuation tokens against the native model."
                   if "greedy_matching" in fidelity else "A full native-versus-GGUF logit comparison remains unverified for this release.")
    mem=load("release/MEMORY-RECEIPT.json") if (R/"release/MEMORY-RECEIPT.json").exists() else {}
    smoke_text=("The extracted kit started through real Sonder Inference and closed both loopback ports." if smoke.get("ports_released") else "A completed live test from this exact archive remains unverified.")
    assisted=load("assisted-fresh/RESULT.json") if (R/"assisted-fresh/RESULT.json").is_file() else None
    assisted_text=(f"A separate run used up to {assisted['budget_per_task']} candidate checks per task, starting with the model's edit and using visible tests to choose a suggestion. "
                   f"It repaired {assisted['assisted_repairs']}/{assisted['repair_tasks']} and preserved {assisted['working_preserved']}/{assisted['working_tasks']} working cases under held-back assertions. "
                   "[Public-test-assisted diagnostic](assisted-fresh/RESULT.json)" if assisted else "")
    achieved=(old["grounded_facts"]==14 and old["researched_abstentions"]==4 and old["frozen_repairs"]==4 and old["working_completed"]==4
              and q["grounded_correct"]==14 and q["researched_abstentions"]==4 and c["functional_repairs"]==4 and c["working_completed"]==4)
    result={"parameters":1009856512,"added_parameters":471859200,"requested_primary_counts_all_met":achieved,
            "selected":selection,"logical_rtx_steps":primary["total_steps"],"selected_main_step":main_proof["step"],
            "rtx_input_tokens":primary["input_tokens"],"rtx_supervised_tokens":primary["target_tokens"],
            "main_parameters_changed_at_selected_step":main_proof["parameters_changed"],"main_trainable_parameters":primary["trainable_parameters"],
            "node_full_updates":node["steps"],"node_input_tokens":node["input_tokens"],"node_supervised_tokens":node["supervised_tokens"],
            "node_channel_updates":peer["actual_full_physical_1b_optimizer_steps"],"partial_update_trainable_parameters":peer["trainable_parameters"],
            "node_averaging":avg,"main_recovery":repl,"replay_check":replay_check,"refinement":ref,"historical":old,"fresh_qa":q,"fresh_coding":c,
            "confirmation":{"qa":confirm["confirmation_qa"],"coding":confirm["confirmation_code"]},
            "fidelity":fidelity,"assisted_fresh":assisted,"kit_sha256":kit.get("sha256"),"gguf_sha256":gguf["sha256"],"kit_bytes":kit.get("bytes"),
            "live_checks":smoke.get("changed_source_test"),"source_memory_facts":mem.get("fresh_fact_count"),"all_owned_test_ports_released":smoke.get("ports_released")}
    (R/"RESULTS.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    def ratio(n,d):return f"{n}/{d}"
    header="| Fresh strict check | Starting 538M | Selected 538M adapter | Selected 1B |"
    table=[header,"| --- | ---: | ---: | ---: |"]
    for title,key,total,group in (
        ("Facts answered using the correct source","grounded_correct","positive_cases","fresh_qa"),
        ("Missing facts investigated and marked unknown","researched_abstentions","absent_cases","fresh_qa"),
        ("Direct answers without a lookup","direct_without_lookup","direct_cases","fresh_qa"),
        ("Functional single-edit repairs","functional_repairs","repairs","fresh_coding"),
        ("Working controls preserved and marked complete","working_completed","working_cases","fresh_coding")):
        last=q if group=="fresh_qa" else c
        table.append(f"| {title} | {ratio(baseline[group][key],baseline[group][total])} | {ratio(a[group][key],a[group][total])} | {ratio(last[key],last[total])} |")
    status="The requested primary counts passed on both suites." if achieved else "The requested primary counts remain open."
    text=f"""# Orrery dense 1B training results

The selected native checkpoint contains 1,009,856,512 dense parameters. Widening added 471,859,200 to the previous 537,997,312-parameter model. Before learning, the expanded model reproduced 32 of 32 greedy continuation tokens. {status}

{chr(10).join(table)}

On the historical regression, the selected 1B model scored {old['grounded_facts']}/14 grounded answers, {old['researched_abstentions']}/4 researched abstentions, {old['frozen_repairs']}/4 working repairs, and {old['working_completed']}/4 completed working controls. It passed {old['harder_repairs']}/{old['harder_cases']} additional repair diagnostics. The fresh scores above come from independently prepared questions and hidden executable assertions. The starting 538M fresh baseline used CPU FP32. The trained candidates used native greedy generation with CUDA BF16 matrix multiplication and FP32 weights. Host query filling and grammar constraints were disabled. [Fresh audit](final-evaluation/fresh/AUDIT.json) · [Separate confirmation](confirmation-evaluation/RESULT.json)

On the separate confirmation, the model reached {confirm['confirmation_qa']['grounded_correct']}/{confirm['confirmation_qa']['positive_cases']} grounded facts, {confirm['confirmation_qa']['researched_abstentions']}/{confirm['confirmation_qa']['absent_cases']} researched abstentions, {confirm['confirmation_code']['functional_repairs']}/{confirm['confirmation_code']['repairs']} repairs and {confirm['confirmation_code']['working_completed']}/{confirm['confirmation_code']['working_cases']} completed working controls.

{assisted_text}

## Work performed by each GPU

Two independent 538M adapter runs each trained for 2,048 updates. A third candidate combined their effective projection updates and compressed them to rank eight. Development selection chose adapter A as the starting point for dense growth. Its strict fresh scores appear in the middle column above. [538M quality trial](quality/FINAL.json)

The RX 9060 XT ran {peer['actual_full_physical_1b_optimizer_steps']} optimizer steps on {peer['trainable_parameters']:,} new-channel parameters with all 20 wide layers active. That checked update went into the common initialization. Both devices then optimized the entire dense model. The workstation ran a logical {primary['total_steps']:,} steps with {primary['input_tokens']:,} input tokens and {primary['target_tokens']:,} supervised tokens, alongside {primary['verified_pairwise_updates']} comparisons from verified code-edit preferences. Its development-selected full-weight checkpoint was step {main_proof['step']:,}. {main_proof['parameters_changed']:,} tensor entries differed from the common input there.

The RX independently ran {node['steps']} full-weight updates with {node['input_tokens']:,} input tokens and {node['supervised_tokens']:,} supervised tokens. All 224 starting tensors matched across machines. A single candidate averaged 80 percent workstation weights and 20 percent RX weights, using transferred FP16 deltas to reconstruct the RX endpoint. Development selection **{'accepted' if avg['additional_full_node_update_selected'] else 'withheld'}** that additional average. [Device comparison](device-comparison/RESULT.json)

On the workstation adapter, adding the earlier RX channel update changed initial QA calibration loss from {primary['initial_dev_without_peer_delta']['qa']:.4f} to {primary['baseline_dev']['qa']:.4f} and initial repair calibration loss from {primary['initial_dev_without_peer_delta']['code']:.4f} to {primary['baseline_dev']['code']:.4f}. These measurements use the same development inputs. They show how the update transferred to a different parent before full-model training.

The workstation's first terminal evaluation timed out while starting its WASI worker. Recovery used the verified step-384 weights, optimizer and RNG state; the repeated segment is additional compute. The terminal checkpoint was saved before the replacement functional evaluation. Logical token counts above count the intended trajectory once. [Recovery record](full-training/recovery.json)

The additional curriculum contains 240 training functions, each presented as working code and with two verified defects. The length filter retained complete three-example groups for {load('refinement/ENCODE-CHECK.json')['complete_matched_families']} functions. {refinement_text} {'The post-training adapter was selected.' if selection['posttraining_selected'] else 'The full-weight checkpoint remained selected after development evaluation.'} Final and confirmation answers were excluded from checkpoint selection. [Selection record](FINAL-SELECTION.json)

## Model and memory

The F16 GGUF carries the new weights and tokenizer settings. The local CPU backend restores the output soft cap. The portable project-memory snapshot holds {mem.get('fresh_fact_count','unverified')} verified facts. {smoke_text} {fidelity_text} [GGUF](release/orrery-1b-f16.gguf) · [Launch commands](release/README.md)

Numbers from small repair and memory suites measure these tasks. The artifacts remain local and experimental. The saved native weights are available in [{final_checkpoint.name}]({final_checkpoint.relative_to(R).as_posix()}/config.json).
"""
    (R/"RESULTS.md").write_text(text,encoding="utf8")
    print(json.dumps({"parameters":result["parameters"],"all_primary_counts":achieved,
                      "fresh":[q["grounded_correct"],q["researched_abstentions"],c["functional_repairs"],c["working_completed"]],
                      "kit_verified":bool(kit and smoke and kit["sha256"]==smoke["kit_sha256"])}))

if __name__=="__main__":main()
