# Independent hybrid confirmation

This follow-up froze the earlier neural-first/public-test rule before generating outcomes on twelve newly authored algorithm families. Each case supplied the task, real file-read receipt and failing public assertion. Eight repairs require a change outside the discrete operator grammar.

| Method | Pass all public and hidden checks /12 |
|---|---:|
| Unchanged source | 0 |
| One greedy model edit | 0 |
| Public-selected six neural candidates | 3 |
| Public-selected up to six discrete edits | 2 |
| Frozen neural-first hybrid | 4 |
| Oracle over the union of candidates | 5 |

The model produced 26 distinct texts across 72 candidate responses. 50 responses left source unchanged or could not alter it. The discrete generator produced 22 candidates, with an empty search space for 8 cases.

Public-passing candidates that failed hidden assertions numbered 0 in the neural pool and 4 in the discrete pool.

| Cost | Measured value |
|---|---:|
| Neural generated tokens | 5170 |
| Neural generation plus likelihood seconds | 42.94 |
| Public selection CPU seconds | 4.62 |
| All selection and hidden scoring seconds | 5.38 |
| Peak Torch allocated GiB | 2.69 |

| Family | Grammar | Greedy | Neural search | Discrete | Hybrid |
|---|---|---:|---:|---:|---:|
| last_window | outside:wrong slice | 0 | 0 | 0 | 0 |
| unique_sorted | outside:missing operation | 0 | 0 | 0 | 0 |
| lookup_key | outside:wrong variable | 0 | 0 | 0 | 0 |
| absolute_single | inside:comparison | 0 | 0 | 0 | 0 |
| self_product | inside:binary | 0 | 1 | 1 | 1 |
| tail_or_default | outside:wrong index | 0 | 0 | 0 | 0 |
| split_whitespace | outside:wrong call argument | 0 | 0 | 0 | 0 |
| ceil_batches | inside:binary | 0 | 0 | 1 | 1 |
| ordered_pair | outside:wrong variables | 0 | 0 | 0 | 0 |
| prefix_numbers | outside:missing operation | 0 | 1 | 0 | 1 |
| end_matches | outside:wrong method | 0 | 1 | 0 | 1 |
| positive_balance | inside:comparison | 0 | 0 | 0 | 0 |

The full12 denominator and outcomes are retained. This study uses one small synthetic case per algorithm and supplied debugging history, so broad autonomous-coding claims would need a larger independent benchmark. The checkpoint may have encountered related motifs during training. Discrete edits are host computations; any hybrid gain belongs to the model-plus-harness system.

The original exploratory reused-set union scored4/24 after inspecting that data. This separate suite was authored and sealed afterward, with a mixed repair grammar and no parameter tuning after outcomes. The exact hybrid selects the first public-passing neural edit, otherwise the first public-passing discrete edit, otherwise the highest mean-likelihood neural response. No hidden assertions enter selection.

Sampling and execution filtering follow established work. [AlphaCode](https://arxiv.org/abs/2203.07814) · [CodeT](https://arxiv.org/abs/2207.10397) · [GenProg](https://ieeexplore.ieee.org/document/6035728/)

[Frozen protocol](protocol.json) · [QA receipts](verification.json) · [Machine-readable scores](RESULTS.json) · [Detailed scored candidates](scored-candidates.json) · [Public-only selections](selection.json) · [Runner](run.py)
