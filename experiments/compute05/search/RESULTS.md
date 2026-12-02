# Frozen Orrery repair-search experiment

The experiment held weights fixed and sampled one greedy plus five stochastic edit actions for each of24 newly authored conditional repair prompts. Each prompt contained the task, actual file read and actual failing public-test receipt. Hidden tests were read by the scorer after candidate selections were frozen.

| Selection | Hidden-test passes /24 |
|---|---:|
| One greedy edit | 0 |
| First stochastic sample | 1 |
| Highest original-model mean log likelihood | 0 |
| First public-passing edit, likelihood fallback | 2 |
| Oracle any hidden-passing edit in the six-candidate pool | 2 |

The six-candidate pools contained 52 distinct text responses in total. Public passing candidates that failed the hidden checks occurred 3 times. The oracle is an upper bound that uses hidden outcomes and was never a selector.

106/144 candidates did not alter the file. Greedy and mean-likelihood ranking each selected a source-changing response on only 3/24 tasks. Public execution selected source changes on 7/24. This measured repetition and unchanged-file rate limits the benefit obtainable from this candidate pool.

| Compute counter | Value |
|---|---:|
| Greedy generated tokens | 2142 |
| Full-pool generated tokens | 12724 |
| First-public-pass adaptive generated tokens | 11227 |
| Adaptive candidates / fixed candidates | 128 / 144 |
| Actual total generation and rescoring seconds | 90.98 |
| Measured greedy generation seconds | 42.30 |
| Measured five-sample batched generation seconds | 44.88 |
| Raw-likelihood rescoring seconds | 3.72 |
| Peak Torch allocated GiB | 2.73 |

Adaptive token cost is calculated by replaying the fixed candidate order and stopping after its first public pass. All candidates were actually generated in batches for this experiment. Token savings are a counterfactual serial-work measure; adaptive latency was not measured.

| Family (3 cases each) | Greedy | Likelihood | Execution | Oracle |
|---|---:|---:|---:|---:|
| bounded_count | 0 | 0 | 2 | 2 |
| neighbor_drop | 0 | 0 | 0 | 0 |
| prefix_exclusive | 0 | 0 | 0 | 0 |
| suffix_shift | 0 | 0 | 0 | 0 |
| argmin_last | 0 | 0 | 0 | 0 |
| alternating_total | 0 | 0 | 0 | 0 |
| merge_counts | 0 | 0 | 0 | 0 |
| unique_tail | 0 | 0 | 0 | 0 |

## Prior work and what this measures

Sampling and executing code candidates is established. AlphaCode used extensive sampling, filtering and clustering for programming competitions. CodeT generated tests and selected code through execution agreement. This study uses a fixed small model, literal edit actions and one supplied public assertion per task, measuring whether a six-candidate budget and first-pass stopping are useful for this checkpoint. It is a model-specific experiment, not an assertion of a new general method. [AlphaCode](https://arxiv.org/abs/2203.07814) · [CodeT](https://arxiv.org/abs/2207.10397)

The24 cases comprise eight algorithms with three naming variants each. They were freshly authored and verified before generation, but semantic motifs may occur in predecessor training. Names are held fixed during the experiment, all public/reference/brittle checks passed, and no hidden tests entered generation or selection. Counts across naming variants are correlated. The prompts supply a debugging history, so these results do not establish autonomous workspace discovery.

[Frozen protocol](protocol.json) · [Task verification](verification.json) · [Machine-readable aggregates](RESULTS.json) · [Source runner](run.py)
