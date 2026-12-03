# RTX 5070 Ti Orrery training on the main workstation

The fastest configuration sustained **54,573 tokens/s**, or **1.92×** the eager BF16 AdamW run. Keeping BF16 and selecting compiled blocks and cuDNN-preferred attention yielded **43,866 tokens/s**. The combined CUDA and DirectML checkout contains the launcher in commit `84462b723704`.

## Matched 100-update runs

| Configuration | Tokens/s after warmup | Training seconds, all updates | Peak PyTorch reserved GiB | Final held-out loss |
| --- | ---: | ---: | ---: | ---: |
| [Eager BF16 / AdamW](20-sustained-eager/summary.json) | 28,387 | 116.0 | 12.12 | 6.7371 |
| [Compiled BF16 / AdamW](17-sustained-bf16/summary.json) | 43,866 | 75.4 | 13.64 | 6.7591 |
| [Compiled FP8 / AdamW](16-sustained-fp8/summary.json) | 54,573 | 62.3 | 11.16 | 6.8352 |
| [Compiled BF16 / Muon](19-sustained-muon-bf16/summary.json) | 39,751 | 83.3 | 12.71 | 6.1602 |
| [Compiled FP8 / Muon](18-launcher-muon-fp8/summary.json) | 48,465 | 69.2 | 10.02 | 6.1612 |

Each run trained the same 213,953,536-parameter 1b-core model on 3,276,800 FineWeb-Edu tokens with the existing 32,768-token tokenizer. The seed was 1, sequence length 1,024, effective batch 32 sequences, warmup six updates, and WSD schedule. AdamW used learning rate 0.0006. Muon used 0.001 for its matrix updates and AdamW for the remaining parameters. The eager configuration used batch 8 and accumulation 4, and the compiled configurations used batch 16 and accumulation 2. The same 16,368 next-token targets were scored in each validation. Lower loss is better. Results describe this one seed and early training budget.

Throughput uses the trainer's logged time between updates 10 and 100. It excludes the first ten updates, initialization, validation and release export. The training-seconds column includes the first update. The compiled runs used the available local compiler cache. Time on a fresh cache may differ. GPU memory is allocator-reserved memory. The machine ran driver 610.88, PyTorch 2.14.1+cu130, Triton 3.9.0, Transformers 5.24.1 and TorchAO 0.18.0. The FP8 trainer confirmed conversion of 112 eligible modules to TorchAO FP8. Final validation used the ordinary linear layers from the saved master weights.

At this budget, FP8 Muon achieved held-out loss 6.1612 versus 6.1602 for BF16 Muon, with a shorter training time. AdamW FP8 delivered the highest throughput, with a higher held-out loss than BF16 AdamW. The evaluation reloaded both FP8 exports locally, checked tied embeddings, and reproduced their reported losses within 0.0001 at the displayed precision. [Export verification](reloaded-exports.json).

## Diminishing returns

The configuration sweep used fixed batches of data, 18 updates each, with throughput measured over updates 4–18. The paired short trials averaged by median produced 27.9K tokens/s in eager BF16, 43.9K in compiled BF16 and 54.6K in compiled FP8. The loss chunk, norm and logging experiments were compared with the median of the two compiled FP8 AdamW control runs. The optimizer experiments were compared with the compiled FP8 Muon control.

| Additional change | Measured change in throughput |
| --- | ---: |
| [Four fused loss chunks instead of eight](06-ce4-fp8/summary.json) | +0.1% |
| [Native RMSNorm](07-native-norm-fp8/summary.json) | +1.0% |
| [Combined step-stat transfer](08-stats-fp8/summary.json) | +0.6% |
| [Batched Muon momentum updates](14-foreach-muon-fp8/summary.json) | -0.3% |
| [Compiled Muon Newton–Schulz iterations](15-compile-ns-muon-fp8/summary.json) | +1.6% |

All five were below the 5% retention threshold. The checkout keeps the validated launch configuration. The experiment record includes [all measurements](comparison.json), the [benchmark harness](run.py), [sampled weight comparisons](sample-parity.json), and [Muon momentum parity](muon-parity.json).

## Run locally

Run the following PowerShell command from the combined Orrery worktree. Set the output directory to the destination for your next run.

```powershell
.\orrery\train_rtx5070ti.ps1 -Python 'C:\Users\Nathan\Desktop\astra_construct0\.venv-cuda\Scripts\python.exe' `
  -DataDir 'C:\Users\Nathan\Desktop\astra_wt\data\shards_v1' `
  -TokenizerDir 'C:\Users\Nathan\Desktop\astra_wt\data\tok32k_v1' `
  -Out 'D:\CodexScratch\orrery-next-run' -Steps 1000 -Optimizer muon -Fp8
```

For the highest token throughput, select `-Optimizer adamw -Fp8`. Omitting `-Fp8` selects BF16. The [launcher](../integrated/orrery/train_rtx5070ti.ps1) passes additional Orrery options through `-TrainingArgs`.

## Workstation state

Stopping the two local Sonder inference instances, the Sonder HTTP runtime and Ollama released 9,367 MiB of GPU memory. The desktop remained active. [Before/after measurements](servers-before-and-after.json) · [Final process and listener check](servers-final.json).

## Exported models

[FP8 AdamW export](16-sustained-fp8/export/README.md) · [FP8 Muon export](18-launcher-muon-fp8/export/README.md). Both are early training checkpoints from the 100-update benchmark.
