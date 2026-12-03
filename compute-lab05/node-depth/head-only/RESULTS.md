# Full-depth final-position output projection

Node1's existing 213,953,536-parameter checkpoint was measured on the RX 9060 XT
with the same 16 transformer blocks in both paths. The existing entry point
does not explicitly support `logits_to_keep`. The alternative calls
`model.model`, takes `last_hidden_state[:, -1:]`, and applies the saved
`lm_head` and BF16 `30 * tanh(logits / 30)` softcap.

| Batch 8 | Native all-position output | Final-position output | Speedup |
|---|---:|---:|---:|
| 28-token prefix | 16.932 ms | 16.950 ms | 1.00x |
| 127-token prefix | 26.450 ms | 23.824 ms | 1.11x |

Numbers are median block means from five alternating blocks of ten calls per
method and input length. Each method received five warm-up calls. GPU
synchronization surrounds each timing block. Native output shapes were
`[8, 28, 32768]` and `[8, 127, 32768]`; the alternative returned `[8, 1, 32768]`.

All 256 development and confirmation probes had matching final-position argmax.
Four examples had tied maxima in each path; their selected token IDs also
matched. The largest BF16 logit difference was 0.0625, so arbitrary probability
values or future sampling behavior are not established as bit-identical. No
layer or context token was omitted. This is a useful measured optimization for
the longer prompt here, with essentially no speed change at the short prompt.

The full job took 14.55 seconds. The workload did no training and changed no GPU
settings, driver or service. Final live inventory showed both Radeon devices at
Code 0 with no research worker. Original depth and fair-timing receipts remain
separate. `head-only.json` contains every timing block and per-example
equivalence record; `head_only.py` is the executed source.
