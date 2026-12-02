# Source-only discrete-edit control

This experiment made zero model calls. A hand-written AST edit generator proposed up to six distinct comparison, binary, augmented-assignment or Boolean-operator substitutions. It visited edit sites in breadth-first order and distributed candidate slots across sites in round-robin order. Every candidate was executed in the same pinned CPython WASI guest as the model study.

| Task set | Fixed first edit | Seeded random edit | First public-passing edit | Hidden oracle |
|---|---:|---:|---:|---:|
| fresh (12 tasks) | 6/12 | 1/12 | 10/12 | 12/12 |
| reused (24 tasks) | 0/24 | 0/24 | 3/24 | 6/24 |

All verification, candidate generation, public execution and hidden scoring took 15.12 seconds. Public candidate checks numbered 196; hidden candidate checks numbered 196.

| Task set | Mutation/evaluation candidates | Public checks with first-pass stopping | Public phase seconds | Public-pass/hidden-fail candidates |
|---|---:|---:|---:|---:|
| fresh | 70 | 20 | 2.76 | 6 |
| reused | 126 | 102 | 4.85 | 15 |

The24 reused tasks were inspected in the earlier neural sampling experiment; their result is exploratory reuse. The12 fresh tasks cover six authored algorithm families with two naming variants each. They were sealed before this search, but were deliberately built with single-operator defects. That construction favors this narrow repair language. Naming variants are correlated.

If the edit language yielded no candidates, the program retained and tested the unchanged source as a failed fallback. Those tasks are counted in the denominator and explicitly marked in RESULTS.json. An initial run stopped on that unsupported case; the corrected run records it rather than dropping the task. The candidate ordering and six-edit budget were unchanged.

Reference solutions passed public plus hidden checks, and every broken start failed a public assertion. The final run loaded hidden assertions only after writing each task-set selection receipt. Hidden scores never changed the selected candidate. The oracle uses hidden outcomes only as an upper bound.

On the same 24 reused tasks, the frozen 538M model had scored 0/24 greedy and 2/24 with public execution over its greedy plus five sampled responses. That model generated 12,724 tokens in 90.98 seconds including likelihood rescoring. The discrete generator has an external source-edit prior and makes zero neural calls, so any gain belongs to the harness. It does not establish that the neural computation itself improved.

Generate-and-validate repair is established. GenProg searches program mutations against tests, while Prophet ranks repair candidates from learned patch statistics. This is a small, deterministic control testing candidate diversity against the previously measured repeated unchanged samples. [GenProg](https://ieeexplore.ieee.org/document/6035728/) · [Prophet](https://people.csail.mit.edu/rinard/paper/popl16.pdf)

[Protocol](protocol.json) · [Aggregate results](RESULTS.json) · [Full receipts](strict-run-r2/results.json) · [Source](run.py)

An exploratory cached union selected the first public-passing neural candidate, then searched the discrete pool when none of the neural candidates passed public checks. It passed 4/24, versus 2/24 neural-only and 3/24 discrete-only. It used the same 144 neural responses and 126 extra discrete candidates, with zero extra generated tokens. The extra discrete public-evaluation phase had taken 4.85 seconds. This union was chosen after examining both experiments; it needs an independent follow-up. [Cached union receipt](combined-results.json)
