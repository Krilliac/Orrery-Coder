"""Summarize verified observations after the blind gate and forward training."""
from runner import *
from strict_decision import checked_decision
def rows(p):return [json.loads(l) for l in Path(p).open(encoding="utf8") if l.strip()]
def rel(p):return Path(p).resolve().relative_to(ROOT).as_posix()
def train_stats(p):
    events=rows(p/"metrics.jsonl")
    return events[0],events[-1],next(e for e in reversed(events) if e["event"]=="train")
def main():
    dec=checked_decision()
    sr=read(D/"sparse-selection.json")
    proof=read(D/"stock3b-updates.json")
    assert proof["passed"] and proof["export_integrity"]["passed"]
    growth=read(D/"stock3b-grown/growth.json")["dst_params"]
    mix=read(D/"sft-data/manifest.json")
    t=["# Orrery three-hour training results","",
       f"The selected default is **{dec['selected_label']}**. The main workstation also trained a stock {growth['total_params']:,}-parameter MoE. [Local checkpoints](release/foundation-03-models.json) · [Decision](runs/foundation-03/reviewed-decision.json) · [Protocol](runs/foundation-03/PROTOCOL.md)","",
       "## Independent coding and debugging","",
       "Each function received one greedy answer with a 256-token limit. The model saw the public prompt and interface. Hidden assertions ran in CPython WASI. Fresh workspace sessions used model-selected actions with a 12-action limit. A dash marks an optional evaluation omitted under the time ceiling.","",
       "| Checkpoint | MBPP dev | MBPP blind | HumanEval blind | Fresh workspaces | Strict blind total |",
       "|---|---:|---:|---:|---:|---:|"]
    for k,p in dec["models"].items():
        out=dec["blind"].get(k,{});w=dec["fresh_workspace"].get(k);strict=dec["strict_blind"].get(k)
        mb=f"{out['mbpp-final']}/24" if out else "—";he=f"{out['humaneval-final']}/64" if out else "—"
        ws=f"{w['passed']}/{w['tasks']}" if w else "—"
        sc=f"{sum(v['passed'] for v in strict.values())}/{sum(v['total'] for v in strict.values())}" if strict else "—"
        t.append(f"| [{k}]({rel(p)}) | {dec['dev'][k]['functions']}/24 | {mb} | {he} | {ws} | {sc} |")
    pair=dec["paired"]
    t+=["",f"Development selected {dec['candidate']} for paired confirmation. On the original 88 blind functions it gained {pair['wins']} passes and lost {pair['losses']} versus the incumbent, with a two-sided exact paired p-value of {pair['exact_p']:.3g}. Its net gain on the stricter subset was {dec['strict_gain']:+d}.",
        "", "All test IDs were withheld from model optimization and excluded from earlier scored subsets. An additional fingerprint audit found identical normalized implementations for one final MBPP task and eight HumanEval tasks despite the text screening. The strict column excludes all nine, including ordinary short common functions. Its promotion rule was recorded before any new trained candidate was scored. [Official reference checks](eval/foundation-03/verification.json) · [Overlap audit](runs/foundation-03/overlap-flags.json)",
        "", "## Foundation training","",
        "| Run | Dense size | Input tokens | Updates | Logged tokens/s | Initial to final validation CE |","|---|---:|---:|---:|---:|---:|"]
    for name,size in [("bridge","214M"),("small-cpt-clean","214M"),("wide-cpt","538M")]:
        a,z,_=train_stats(D/name)
        t.append(f"| [{name}](runs/foundation-03/{name}/metrics.jsonl) | {size} | {z['tokens']:,} | {z['step']:,} | {z['tokens_per_sec']:,.0f} | {a['val_loss']} → {z['val_loss']} |")
    t+=["","The wider core reached the end of its first mixture pass at optimizer step 907. It resumed from its durable optimizer, RNG and sampler state with explicit epoch replay enabled, then completed all 1,406 planned updates. Its token count is cumulative; its logged throughput is for the resumed segment. [Resume record](runs/foundation-03/wide-resume-plan.json)"]
    wide_par=read(D/"wide-init-parity.json")
    tgt=read(ROOT/"data/program-foundation-03/shards/manifest.json")["token_counts"]["train"]
    t+=["","The prior 214M core already had 256,278,528 recorded training tokens. The bridge revisited screened programming pairs. The clean corpus contained 72,200,082 training and 2,710,713 validation tokens from licensed code and tests. The first publication failed a stricter source-scope check. Its training attempt was stopped and excluded. Training restarted from the clean bridge weights. [Corpus and licenses](data/foundation-03/publication.json) · [Discarded attempt](runs/foundation-03/discarded-first-attempt.json)",
        "",f"The wider model received a mixture of code replay and {tgt:,} genuinely new programming-pair training tokens from different upstream shards than the supervised corpus. Token exposures and distinct source tokens are counted separately. [Programming pairs](data/program-foundation-03/READY.json) · [Mixture composition](data/wide-foundation-mix-03/input-sources.json)",
        "",f"The dense width/depth transfer increased the model from 213,953,536 to 537,997,312 parameters. Across four CPU FP32 probes, all {sum(x['positions'] for x in wide_par['sequences'])} top-token choices matched, with maximum absolute logit difference {max(x['max_abs_delta'] for x in wide_par['sequences']):.3g}. [Numerical checks](runs/foundation-03/wide-init-parity.json)",
        "", "## Post-training and the 3B milestone","",
        f"The supervised mixture contained {mix['train']['unique_records']:,} distinct records before context-length filtering. The new instruction source contributed 9,000 distinct problems across its own training and development sets, with local WASI evidence for 90,000 provider-generated checks. Its labels establish agreement with those checks. The blind coding tasks measure independent behavior. [NVIDIA OpenCodeInstruct](https://huggingface.co/datasets/nvidia/OpenCodeInstruct) · [Verified corpus](data/instruct-03/READY.json)",
        "", "The new tooling curriculum contained 550 workspaces and 3,401 decisions. All 533 broken cases failed before the teacher edit and passed afterward. The other 17 initially passed. The mixture excluded upstream groups reserved for tool development. [Trajectory audit](data/tools-03/READY.json) · [Mixture](runs/foundation-03/sft-data/manifest.json)",
        "", "| Run | Updates | Nonpadding input tokens | Supervised assistant tokens | Peak allocated GPU GiB |","|---|---:|---:|---:|---:|"]
    for kind in ["small","wide","sparse"]:
        sel=read(D/(kind+"-selection.json"));p=Path(sel["run"]) if "run" in sel else Path(sel["selected"]).parent;_,_,x=train_stats(p)
        t.append(f"| [{kind}]({rel(p)}/metrics.jsonl) | {x['step']:,} | {x['segment_input_tokens']:,} | {x['segment_supervised_tokens']:,} | {x['peak_device_allocated_bytes']/2**30:.2f} |")
    counts=proof["changed_roles"]
    roles=", ".join(f"{k} {v['changed']}/{v['expected']}" for k,v in counts.items())
    t+=["",f"The 3B export has {growth['total_params']:,} total and {growth['active_params_per_token']:,} nominal active parameters per token. Every one of its 20 blocks uses a shared expert plus two of five routed experts. Its {growth['engram_table_params']:,}-parameter lookup table remained frozen on the CPU.",
        "",f"The adapter run optimized 5,445,632 FP32 parameters across expert output adapters, routers and the memory value projection. The native merged checkpoint runs without adapter wrappers. The selected-adapter and frozen-weight audit reported {roles}. [Sparse initialization parity](runs/foundation-03/stock3b-parity.json) · [Merged tensor and exact file verification](runs/foundation-03/stock3b-updates.json)",
        "", "## Forward foundation checkpoint",""]
    if (D/"nine-core-parity.json").is_file():
        nine=read(D/"nine-core-parity.json")
        t.append(f"The 9B-family **dense core** was initialized with {nine['new_params']['total_params']:,} parameters and its transfer parity check returned {nine['passed']}. The full 9B sparse coding model remains a later milestone. [Parity](runs/foundation-03/nine-core-parity.json)")
    if (D/"forward.json").is_file():
        f=read(D/"forward.json")
        t.append(f"The separate forward run added {f['tokens']:,} input tokens to the {f['model']} in {f['steps']} updates. It has its own resumable foundation checkpoint and was excluded from the coding-model selection. [Forward receipt](runs/foundation-03/forward.json)" if f["status"]=="trained" else f"Forward status: {f['status']}.")
    t+=["","## Local use","","The launcher opens the selected default. Pass `-ModelSize 3B` for the new MoE or `-ModelSize 538M` for the larger dense candidate. [Launcher](release/Use-Orrery.ps1) · [Coding runbook](worktree/orrery/CODING.md)"]
    link=D/"resource-probe/MEASURED-RESOURCES.md"
    if link.exists():t+=["","[Measured inference VRAM and system RAM](runs/foundation-03/resource-probe/MEASURED-RESOURCES.md)"]
    if (D/"github-upload-dense-214m.json").exists():t+=["","The independent private GitHub repository contains downloadable verified checkpoints. [Private repository](https://github.com/Krilliac/Orrery-Coder)"]
    for name,title in [("full-run-tests.log","Regression tests"),("integration-review.md","Numerical and integrity review"),("deadline-process-audit.json","Scheduled stop audit")]:
        if (D/name).is_file():t+=["",f"[{title}](runs/foundation-03/{name})"]
    (ROOT/"FOUNDATION-03.md").write_text("\n".join(t)+"\n",encoding="utf8");print(ROOT/"FOUNDATION-03.md")
if __name__=="__main__":main()
