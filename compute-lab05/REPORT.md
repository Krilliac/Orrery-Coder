# Orrery compute experiments, December 2, 2026

Two changes earned further use. Scoring only the final prompt position saved memory and shortened long-prompt processing while retaining the observed greedy outputs. Running distinct candidate edits against a public test solved one additional repair on a fresh twelve-task confirmation. The second gain came from the model and its harness together. All experiments used frozen weights.

## Full-depth inference with a smaller output

Orrery turns each hidden vector into 32,768 vocabulary scores. A caller choosing the next token needs the scores for the last prompt position. Slicing the hidden sequence immediately before that projection preserves every context token, attention operation and transformer layer. Training and callers that request every position can still obtain the full output.

| Workload | All prompt positions | Final position | Observed effect |
|---|---:|---:|---|
| RX 9060 XT, 214M model, batch 8, 28 tokens | 16.93 ms | 16.95 ms | Essentially tied |
| RX 9060 XT, 214M model, batch 8, 127 tokens | 26.45 ms | 23.82 ms | 1.11× faster |
| RTX 5070 Ti, 538M model, batch 1, 559–615 tokens, prefill | 17.16 ms | 16.29 ms | 5.1% less latency |
| RTX 5070 Ti, same eight prompts, 16 cached greedy output tokens | 251.35 ms | 250.87 ms | Difference within run variation |

The Node1 prototype matched native top-1 predictions on 256/256 prefixes. The actual 538M patch matched all eight greedy token sequences, 128/128 positions. Its median peak Torch allocation during generation fell by 90.75 MiB. The largest measured BF16 logit difference was 0.0625. Numerical rounding can still affect other prompts or stochastic samples. CPU regression coverage includes labelled loss and gradients, direct forward, cached decoding and normal generation. All 17 focused tests passed on an independently patched copy. Timing used five alternating trials per method. The devices ran different checkpoints, so these timings support comparisons within each row. [538M patch measurements](head-only/patched-results.json) · [Node1 measurements](node-depth/head-only/head-only.json) · [Implementation verification](prefill-patch/manifest.json)

The experiment branch exposes `model.generate(..., logits_to_keep=1)`. The installed Transformers generation code detects this parameter and requests one position automatically. An explicit zero requests all positions. Direct model forward still returns all positions by default. Training throughput was outside this measurement.

## Repairs verified by execution

The 538M model received the task, file contents and a failing public test. It generated a greedy edit plus five samples. Public tests selected among those candidates. A second generator proposed distinct, inexpensive operator edits from source. The frozen combined rule took the first public-passing neural edit, then the first passing operator edit, then the highest mean-likelihood neural candidate if neither passed. Separate hidden tests scored the frozen choices.

| Selection rule | First 24 cases, eight families with naming variants | Fresh 12 cases, twelve new families |
|---|---:|---:|
| Greedy model edit | 0/24 | 0/12 |
| Public test on up to six neural edits | 2/24 | 3/12 |
| Public test on up to six CPU-generated operator edits | 3/24 | 2/12 |
| Neural candidates followed by operator edits | 4/24, exploratory | **4/12, frozen before evaluation** |

On the fresh set eight tasks needed a change outside the operator grammar. The combined candidate pool contained a passing answer for five tasks. The selector found four. The model spent 5,170 generated tokens and 42.94 seconds generating and rescoring candidates. Public selection took 4.62 seconds on the CPU. Fifty of the 72 model responses left the source unchanged or failed to change it. The two candidate generators sometimes supplied different solutions. Varying the proposed edit is more promising here than increasing the number of samples from the same distribution.

On a separate suite deliberately constructed from single-operator bugs, CPU proposal and execution alone solved 10/12. Taking the first candidate solved 6/12. Each task here supplies debugging history and uses small Python functions. These counts measure conditional edits. An independent rescore reproduced the fresh totals after a Windows case-insensitive filename collision overwrote the first detailed score file. [Fresh confirmation](hybrid-confirm/RESULTS.md) · [Rescore audit](hybrid-confirm/AUDIT.json) · [Original neural search](search/RESULTS.md) · [CPU comparison](repair-prior/RESULTS.md)

## Where cheaper computations failed

**Layer skipping.** On the 538M model, we selected an 18-block predictor that extrapolated half the change over the preceding two layers. It took 12.76 ms versus 14.01 ms for all 20 blocks, but scored 38/128 on held-out code prefixes versus 51/128 through the ordinary model API. A confidence rule that could exit at layer 18 exited on 33/128, scored 48/128, and took 14.30 ms. A separate check on 148 teacher-forced edit tokens gave 146/148 for both the native and adaptive policies. This easier slice hid the degradation on new code templates.

On Node1, the selected 9-of-16-block policy tied the 214M full model on development at 3/128 each, then fell from 16/128 to 0/128 on confirmation. Equal-output-head timing showed a genuine 1.77× speedup. The accuracy cost rules it out. Each split comprised eight template families with 16 related variants per family.

The 538M discovery runner used top-two selection for its confidence margins. A later audit used ordinary native forward and deterministic argmax on every row. A few tied or near-tied BF16 scores changed token IDs. The confirmation counts above are the audited ones. Policy selection stayed frozen throughout. [Native audit](depth/native-audit.json) · [Frozen policies and timing](depth/results.json) · [Corrected Node1 timing](node-depth/FAIR-TIMING.md)

**Renaming variables.** On the original confirmation set, pooling probabilities from five consistently renamed versions of each program improved full-vocabulary identifier completion from 37/80 to 45/80. The targets favored the first declared parameter in 60/80 cases. After balancing declaration positions in a posthoc control, full-vocabulary performance fell from 30/80 to 28/80. Restricting both models to the same two declared names still yielded 54/80 versus 59/80, at 4.17× the measured inference time on the original workloads. That is a narrow scope-aware completion lead. [Identifier experiment and controls](rename/REPORT.md)

## Interpretation

The strongest next training experiment would target the recurring unchanged-file response. Pair the same broken source and failing test with two candidate edits, a verified fix and the model's unchanged response. Train on separate repair families and measure hidden-test passes, source-changing responses and tokens per solved task. The current study measured the failure mode and its frequency. A benefit from training on those pairs remains a hypothesis.

Early exits, test-based candidate selection and mutation-based repair have published precedents. The contribution here is the controlled evaluation of these particular combinations on Orrery and the measured full-depth implementation. [Confident Adaptive Language Modeling](https://proceedings.neurips.cc/paper_files/paper/2022/hash/6fac9e316a4ae75ea244ddcef1982c71-Abstract-Conference.html) · [CodeT](https://arxiv.org/abs/2207.10397) · [GenProg](https://ieeexplore.ieee.org/document/6035728/)
