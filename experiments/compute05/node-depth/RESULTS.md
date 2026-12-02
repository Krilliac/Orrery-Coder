> **Timing correction.** The original 2.13× speed ratio below used different output-head work on the two paths. Use FAIR-TIMING.md and fair-timing.json for the corrected equal-head measurement. This document preserves the original experiment history.

# Node1 inference-depth replication

The existing 213,953,536-parameter `gate_step6000.pt` checkpoint completed this
experiment on Node1's RX 9060 XT in **12.72 seconds**. It used PyTorch
2.9.1+ROCm7.2.1 and a peak Torch allocation of **0.70 GiB**. This is an earlier
dense foundation model than the main workstation's 538M coding checkpoint.
Hardware and model effects cannot be separated by comparing their raw times.

The job read the sealed 128 development probes, compared the final-normalized
output from each of 16 transformer blocks, and also compared
`h_k + alpha * (h_k - h_(k-2))` for alpha 0.5, 1 and 2 where k >= 3. It chose maximum
development full-vocabulary accuracy, breaking ties toward fewer blocks and
smaller alpha, and wrote `freeze.json` before evaluating the other 128 probes.

| Measure | Native 16 blocks | Chosen 9 blocks, alpha 1 |
|---|---:|---:|
| Development, full-vocabulary correct | 3/128 | 3/128 |
| Confirmation, full-vocabulary correct | 16/128 | 0/128 |
| Confirmation, restricted-candidate correct | 47/128 | 27/128 |
| Batch 8, 115-token prefix, mean of 10 forward calls | 26.60 ms | 12.50 ms |

The selected computation was **2.13Ã— faster** for that one timed batch. Its
confirmation accuracy regressed, so this policy is rejected. The native model's
16 confirmation successes all belonged to the punctuation category. The other
five categories scored zero for both policies. The earlier model's low baseline
means these scores give weak information about depth policies for capable
coding models. The eight confirmation template groups also contain correlated
variants, rather than128 independent programming problems.

Each block's final-position state was captured during an ordinary native
forward. Applying the saved final RMS normalization and output projection at
block 16 reproduced every native argmax on all 128 development examples. The
maximum logit difference was 0.093 in BF16, so logits are not byte-identical.
The real 9-block timing stops forward execution at block 9 through a controlled
exception, forms the extrapolated state, and applies the same head. Its argmax
matched the captured-policy predictions on all 8 timed examples. Timing includes
the Python early-exit overhead; only 10 repetitions and one batch were measured.

After the process exited, both the 9060 XT and 780M reported device Code 0 and the
process inventory had no depth worker. The job changed no model weights,
driver, service, clock, power limit, device or legacy scheduler records.

`results.json` records per-policy dev scores, final held-out predictions and
category scores. `freeze.json` binds the chosen policy to the exact checkpoint
SHA-256, source and development data. `started.json` and `run.log` document execution.
`depth_job.py` is the fixed source; `admin.ps1` stages only those files in the
dedicated `<Node1 experiment directory>` directory over pinned SSH.

This local extrapolation application is a tested hypothesis. Intermediate-layer
prediction and depth selection have established research predecessors; this
negative result does not establish novelty or a general impossibility result.
It measures one-next-token accuracy, not complete code correctness.
