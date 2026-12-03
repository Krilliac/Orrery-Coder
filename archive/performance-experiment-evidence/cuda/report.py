from pathlib import Path
from datetime import date
import json
import sys

e=Path(__file__).resolve().parent
data=json.loads((e/"comparison.json").read_text(encoding="utf8"))
r={x["run"]:x for x in data["matched_rows"]}
ids=[("Eager BF16 / AdamW","20-sustained-eager"),("Compiled BF16 / AdamW","17-sustained-bf16"),("Compiled FP8 / AdamW","16-sustained-fp8"),("Compiled BF16 / Muon","19-sustained-muon-bf16"),("Compiled FP8 / Muon","18-launcher-muon-fp8")]
fast=r[ids[2][1]]; native=r[ids[1][1]]; eager=r[ids[0][1]]
lines=["# RTX 5070 Ti Orrery training on the main workstation","",
f"The fastest configuration sustained **{fast['tps']:,.0f} tokens/s**, or **{fast['tps']/eager['tps']:.2f}×** the eager BF16 AdamW run. Keeping BF16 and selecting compiled blocks and cuDNN-preferred attention yielded **{native['tps']:,.0f} tokens/s**. The combined CUDA and DirectML checkout contains the launcher in commit \x6084462b723704\x60.","",
"## Matched 100-update runs","",
"| Configuration | Tokens/s after warmup | Training seconds, all updates | Peak PyTorch reserved GiB | Final held-out loss |",
"| --- | ---: | ---: | ---: | ---: |"]
for label,k in ids:
    v=r[k]; assert v["steps"]==100 and v["scored_validation_tokens"]==16368
    lines.append(f"| [{label}]({k}/summary.json) | {v['tps']:,.0f} | {v['train_seconds']:.1f} | {v['peak_reserved_mib']/1024:.2f} | {v['final_val_loss']:.4f} |")
lines += ["","Each run trained the same 213,953,536-parameter 1b-core model on 3,276,800 FineWeb-Edu tokens with the existing 32,768-token tokenizer. The seed was 1, sequence length 1,024, effective batch 32 sequences, warmup six updates, and WSD schedule. AdamW used learning rate 0.0006. Muon used 0.001 for its matrix updates and AdamW for the remaining parameters. The eager configuration used batch 8 and accumulation 4, and the compiled configurations used batch 16 and accumulation 2. The same 16,368 next-token targets were scored in each validation. Lower loss is better. Results describe this one seed and early training budget.","",
"Throughput uses the trainer's logged time between updates 10 and 100. It excludes the first ten updates, initialization, validation and release export. The training-seconds column includes the first update. The compiled runs used the available local compiler cache. Time on a fresh cache may differ. GPU memory is allocator-reserved memory. The machine ran driver 610.88, PyTorch 2.14.1+cu130, Triton 3.9.0, Transformers 5.24.1 and TorchAO 0.18.0. The FP8 trainer confirmed conversion of 112 eligible modules to TorchAO FP8. Final validation used the ordinary linear layers from the saved master weights.","",
"At this budget, FP8 Muon achieved held-out loss 6.1612 versus 6.1602 for BF16 Muon, with a shorter training time. AdamW FP8 delivered the highest throughput, with a higher held-out loss than BF16 AdamW. The evaluation reloaded both FP8 exports locally, checked tied embeddings, and reproduced their reported losses within 0.0001 at the displayed precision. [Export verification](reloaded-exports.json).","",
"## Diminishing returns","",
"The configuration sweep used fixed batches of data, 18 updates each, with throughput measured over updates 4–18. The paired short trials averaged by median produced 27.9K tokens/s in eager BF16, 43.9K in compiled BF16 and 54.6K in compiled FP8. The loss chunk, norm and logging experiments were compared with the median of the two compiled FP8 AdamW control runs. The optimizer experiments were compared with the compiled FP8 Muon control.","",
"| Additional change | Measured change in throughput |","| --- | ---: |"]
med=data["short_medians_tps"]["compiled_fp8_cudnn"]
for label,key,den in [("Four fused loss chunks instead of eight","06-ce4-fp8",med),("Native RMSNorm","07-native-norm-fp8",med),("Combined step-stat transfer","08-stats-fp8",med),("Batched Muon momentum updates","14-foreach-muon-fp8",r["13-muon-fp8"]["tps"]),("Compiled Muon Newton–Schulz iterations","15-compile-ns-muon-fp8",r["13-muon-fp8"]["tps"])]:
    lines.append(f"| [{label}]({key}/summary.json) | {(r[key]['tps']/den-1)*100:+.1f}% |")
lines+=["","All five were below the 5% retention threshold. The checkout keeps the validated launch configuration. The experiment record includes [all measurements](comparison.json), the [benchmark harness](run.py), [sampled weight comparisons](sample-parity.json), and [Muon momentum parity](muon-parity.json).","",
"## Run locally","",
"Run the following PowerShell command from the combined Orrery worktree. Set the output directory to the destination for your next run.","",
"\x60\x60\x60powershell",r".\orrery\train_rtx5070ti.ps1 -Python 'C:\Users\Nathan\Desktop\astra_construct0\.venv-cuda\Scripts\python.exe' "+"\x60",
r"  -DataDir 'C:\Users\Nathan\Desktop\astra_wt\data\shards_v1' "+"\x60",
r"  -TokenizerDir 'C:\Users\Nathan\Desktop\astra_wt\data\tok32k_v1' "+"\x60",
r"  -Out 'D:\CodexScratch\orrery-next-run' -Steps 1000 -Optimizer muon -Fp8","\x60\x60\x60","",
"For the highest token throughput, select \x60-Optimizer adamw -Fp8\x60. Omitting \x60-Fp8\x60 selects BF16. The [launcher](../integrated/orrery/train_rtx5070ti.ps1) passes additional Orrery options through \x60-TrainingArgs\x60.","",
"## Workstation state","",
"Stopping the two local Sonder inference instances, the Sonder HTTP runtime and Ollama released 9,367 MiB of GPU memory. The desktop remained active. [Before/after measurements](servers-before-and-after.json) · [Final process and listener check](servers-final.json).","",
"## Exported models","",
"[FP8 AdamW export](16-sustained-fp8/export/README.md) · [FP8 Muon export](18-launcher-muon-fp8/export/README.md). Both are early training checkpoints from the 100-update benchmark."]
(e/"RESULTS.md").write_text("\n".join(lines)+"\n",encoding="utf8")
print(fast["tps"],eager["tps"],fast["tps"]/eager["tps"],len(r))
