# Three-hour Orrery training run and GPU comparison

The RTX 5070 Ti performed 29,656 optimizer updates between 9:35 a.m. and 12:35 p.m. Chicago time on December 2, 2026. The RX 9060 XT generated training examples and evaluated candidate checkpoints while the RTX kept training. A separate matched benchmark confirmed that the Radeon can perform real adapter updates at about 25% of the RTX's throughput on this workload.

**Model decision:** retain the starting round-06 adapter. None of the newly trained candidates beat it under the prespecified development rule. The last checkpoint also lost the one repair that the starting adapter solved on a previously scored 24-bug suite. The final weights and optimizer state are available locally for inspection or further research.

## Direct training on each GPU

Both cards started with the exact same dense 538M base, rank-eight adapter, two training examples, loss, optimizer and random seed. Each ran three warmup updates and twelve timed forward/backward/AdamW updates with FP32 master parameters and BF16 autocast. Each step contained 1,252 input tokens and 142 supervised answer tokens.

| Measurement | Node1 RX 9060 XT | Main RTX 5070 Ti |
|---|---:|---:|
| Mean time per measured update | 439 ms | 111 ms |
| Input tokens/s | 2,852 | 11,324 |
| Supervised target tokens/s | 324 | 1,284 |
| Peak Torch allocation | 6.96 GiB | 4.99 GiB |
| Runtime | PyTorch 2.9.1, ROCm 7.2.1 | PyTorch 2.14.1, CUDA 13.0 |

Both runs produced finite gradients and changed their adapter weights. Across all 2,170,880 trainable parameters, the first-gradient cosine similarity was 0.99977. This was a short speed and numerical check on a repeated batch. Full-weight pretraining, larger models and synchronizing gradients over the private link would require separate measurements. [Matched receipts](GPU-COMPARISON.json)

## What the three-hour run produced

- The RTX processed **152,760,175 input tokens** including **20,943,080 supervised target tokens**, counting repeated exposures. It saved 13 adapter snapshots and an optimizer checkpoint. Peak Torch allocation was 5.84 GiB.
- Across **22 mining batches**, the Radeon generated **208,607 tokens** on **702 training task states**. The CPU checked proposed edits and corrective retries against executable assertions. The final active pool contained **1,070 verified examples**. The RTX drew from Radeon-produced examples **10,320 times**, including repeats and earlier pool versions.
- The supervised mixture included verified Python repairs, correctly working files, code synthesis, and verified retries. After the first hour we added a fault-localized exercise that supervised only the replacement code. We also shortened the initial mining batches' corrective edits. These changes were informed by development behavior and training examples. They were not isolated ablations.

## Behavioral results

Each development checkpoint saw the same 12 bugs, four working-file controls and four proposals per task on the Radeon. A public test chose a proposal; separate assertions decided whether the repair actually worked.

| Checkpoint | Greedy repairs /12 | Public-selected repairs /12 | Working files damaged /4 |
|---|---:|---:|---:|
| Starting adapter | 2 | 2 | 0 |
| 30 min | 0 | 2 | 0 |
| 60 min | 0 | 1 | 0 |
| 90 min | 1 | 2 | 0 |
| 120 min | 1 | 1 | 0 |
| 150 min | 1 | 1 | 0 |
| 180 min | 1 | 1 | 0 |

The starting adapter won by its greedy repair count after a tie on the four-proposal score. On the fresh confirmation it solved **1/20 bugs** with either one or four proposals. All four working files remained correct. Selection retained the starting weights, so there was only one unique model to run on this set. It supplies an absolute score for the retained model. The independent comparison on the *previous* 24-bug suite measured the actual difference between the starting and last trained weights: **1/24 versus 0/24** both for greedy and public-selected proposals. Both preserved all six working files on their first response. These are small, conditional repair tasks with supplied debugging history.

Early sampled data included two tree-depth and six tree-height examples related to a confirmation family. That led to retiring affected pools, retaining the original full test, and recording a supplementary comparison before opening final outcomes. Excluding the nested-list-depth task gave **1/19**. The earlier broad metadata screen was conservative and cannot establish complete semantic isolation. An initial development run with inconsistent line endings was discarded; all seven model-selection results used the corrected, identical inputs. [Evaluation audit](eval/AUDIT.json) · [Exposure accounting](data/EXPOSURE.json) · [Final comparison](eval/confirmation/comparison.json)

## Saved models and evidence

The [selected adapter](run/checkpoints/start/repair-adapter.safetensors) has SHA-256 `21bfc956b3872c50f634a9d43c82f6a592ffe6d58a4c298a4d9cf8d2776dd1ba`. The [last trained adapter](run/checkpoints/last/repair-adapter.safetensors) has SHA-256 `1664c1b82e36c3a7a87d882d102dfb5a2342eacd31ae6e6f2192c98e5d9b96bd`. Both use the exact round-04 base weight SHA-256 `45a30f84a1ca9146c81aa566f9f41b0435487a283234157b8b8c5ddc51646d84`.

The measured division of work favors the RTX for the main optimizer and the Radeon for candidate generation, checkpoint evaluation or separate adapter experiments. The Radeon finished healthy with zero owned GPU workers. [Run evidence](RESULTS.json) · [Training clock and curriculum](RUN.md) · [Previous-suite diagnostic](prior-suite-diagnostic/result.json)
