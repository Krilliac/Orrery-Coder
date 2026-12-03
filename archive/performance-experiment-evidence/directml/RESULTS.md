# Orrery DirectML training speed on the workstation Radeon

Kept commit `70d539f687ac`. None of the six changes delivered a repeatable 5% training-loop speedup. The product worktree is clean. The experimental patches and per-run metrics below preserve the trials.

| Candidate | 22,832 parameters | 349,696 parameters | 21,484,992 parameters |
| --- | ---: | ---: | ---: |
| [Combined Q/K/V projection](qkv.patch) | [-1.2%](01-qkv-small/comparison.json) | [-1.9%](02-qkv-medium/comparison.json) | — |
| [Flat gradient norm](clipping.patch) | [-1.2%](03-clipping-small/comparison.json) | [+0.4%](04-clipping-medium/comparison.json) | — |
| [Analytic RMSNorm backward](rms.patch) | [-1.4%](05-rms-small/comparison.json) | [+5.9%](06-rms-medium/comparison.json) / [+3.5%](09-rms-medium-reversed/comparison.json) | — |
| [Packed AdamW updates](packed.patch) | [-7.0%](07-packed-small/comparison.json) | [-2.1%](08-packed-medium/comparison.json) | — |
| [Rotary position backward](rope.patch) | [+3.4%](11-rope-small/comparison.json) | [+3.4%](12-rope-medium/comparison.json) | — |
| [Combined RMSNorm and rotary backward](combined.patch) | [+4.3%](14-combined-small/comparison.json) | [+3.8%](13-combined-medium/comparison.json) / [+2.8%](15-combined-medium-reversed/comparison.json) | [+0.9%](16-combined-preset/comparison.json) |

## Measurement

The Windows Ryzen 9 9900X3D Radeon iGPU was explicitly selected through DirectML. There were 180 timed candidate-versus-baseline runs and 20 unchanged-code control runs. Each pair used the same seed, tokenizer, pretokenized shards, FP32 optimizer, and training budget. Every model used batch size 2 and one microbatch per update. The small model used 16-token sequences for 96 updates. The medium model used 64-token sequences for 28 updates. The full tiny preset used its six-layer, 576-wide backbone and the controlled 414-token vocabulary, with 64-token sequences for 14 updates.

Table entries are median within-pair throughput changes. Two entries in a cell show independent comparisons, with A/B roles swapped for the second run. The harness alternated which arm ran first and performed a six-step untimed warmup for each arm. Throughput covers the real trainer's update loop. Its metric excludes validation, startup and model export. Each run exported weights for validation. Peak memory and larger production vocabularies were outside this benchmark.

Unchanged code differed by [+10.9%](00-noise/comparison.json) in the first small control batch and [-1.1%](10-noise-medium/comparison.json) in the medium control. The first small control was particularly noisy. An isolated small change therefore had to survive repeat measurement to justify new training code.

## Correctness

All candidate trials matched their paired baseline's final held-out loss at the trainer's four reported decimal places. The harness checked matching export keys, finite weights, and recorded the maximum absolute weight difference for the first measured pair of each batch.

The retained trainer resumed from update two of four. All 26 exported weight tensors and 78 optimizer tensors matched the uninterrupted Radeon run bit-for-bit. The largest final weight difference from the matched CPU run was 2.81e-05. [Resume results](retained-resume/summary.json).

[Benchmark harness](compare.py) · [Resume check](verify_resume.py)
