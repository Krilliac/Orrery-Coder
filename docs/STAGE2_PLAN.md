# Stage 2 plan: the decay on the best data

Status: **plan, not executed.** No Stage 2 training has run and no money has been spent on it. Numbers below are
copied from the run records and repository docs named next to them. Where a number could not be checked, it is
marked **unverified**. The Stage 2/3 runbook itself stays in the run directory (it holds machine paths and launch
scripts); this page is the part that belongs with the code.

Contents: [1 Goal](#1-goal) · [2 Starting point](#2-starting-checkpoint) · [3 Data mix](#3-data-mix) ·
[4 Schedule, context and FIM](#4-schedule-context-and-fim) · [5 Weight averaging](#5-checkpoint-weight-averaging) ·
[6 Post-training](#6-post-training-after-stage-2) · [7 Brain mapping](#7-what-each-choice-borrows-from-the-brain) ·
[8 Acceptance gates](#8-acceptance-gates) · [9 Later research](#9-later-research-not-part-of-stage-2) ·
[10 Compute](#10-open-items-compute) · [11 Not done yet](#11-what-is-not-done-yet)

## 1. Goal

Stage 1 trains the 1B model (968,973,331 parameters, 20 layers) on code at 2,048 tokens of context with a flat
learning rate. Stage 2 is the part where the learning rate comes down. The plan is to spend that decay on the best
data we have, so that the final weights are fitted to clean, recent, decontaminated code and to the formats the model
will be used in (fill-in-the-middle, chat, tool calls), at a longer context of 4,096 tokens.

In one sentence: **decay on the best data, replay enough of Stage 1 to avoid forgetting, and keep a weight average
only if it measures better.**

## 2. Starting checkpoint

Stage 2 forks from the **12.75 B-token pre-decay checkpoint** of Stage 1 (85 % of the 15 B schedule;
[TRAINING.md §3.1](TRAINING.md#31-learning-rate-schedule-wsd)). Stage 1's own decay to 15 B is not on this path:
Stage 2 replaces it. The runbook expects the Stage 1 upload `stage-12.75B/hf/` to contain `config.json` with
`"intra_doc_mask": true` and the safetensors weights, and checks that before any launch.

Chat, tool, think and repo tokens (ids 4, 5, 14, 16 to 21) never occur in Stage 1 data, so their embedding rows are
close to untrained. The Stage 2 recipe passes `--reinit-control-rows`, which sets those rows to a mean embedding once, at
the first resume ([TRAINING.md §1.3](TRAINING.md#13-tokenizer-tok32k_ml_v2)).

## 3. Data mix

### 3.1 What exists now

The v3 bundle has five families, built, hash-checked and decontaminated against 24 evaluation suites
(`blocked_hits = 0` in every family). It is staged in a private staging repo. Source: the Stage 2 runbook, section 3.

| Family | Weight | Unique train tokens | Val tokens | Role |
|---|---:|---:|---:|---|
| `pretrain_v4_fim` | 0.32 | 2,426,391,156 | 1,806,060 | Stage 1 replay; FIM applied at load time |
| `opencode_instruct` | 0.26 | 780,854,027 | 3,929,525 | Instruction following; loss on assistant text only |
| `tool_chat_test` | 0.16 | 340,278,149 | 1,636,232 | Tool calls and chat; loss on assistant text only |
| `repo_4k_fim` | 0.14 | 180,154,966 | 752,184 | Multi-file 4K documents, 25 languages |
| `math_prose_anneal` | 0.12 | 167,088,506 | 844,708 | Maths and prose |
| **Total of the five** | **1.00** | **3,894,766,804** | **8,968,709** | |
| `fresh_code` (working name) | **pending gate** | **pending gate** | **pending gate** | Recent permissive code, 2024 or later |

At the runbook's budget of about 5.5 B tokens, the five families are used about 1.4 times over (5.5 / 3.89).

### 3.2 The fresh code family

The fresh family comes from the Stack v3 import gate (`stack_v3_train_fresh`): permissive licences only, repository
snapshot date of 2024-01-01 or later, a blocklist of benchmark and exercise repositories, and the same decontamination as
the other families. Details: `orrery-zero/factory/import_external/docs/stage2_fresh_data.md`. The full run over all
8,192 prefiltered shards is designed for Google Cloud and has not run
(`orrery-zero/factory/import_external/docs/gcp_full_gate.md`).

What is known so far, and how firm it is:

| Fact | Value | Status |
|---|---|---|
| Kept by the gate on one probe shard | 1,829 files, 3.35 MB, about 0.88 M tokens (at 3.82 bytes per token) | measured, one shard |
| Same shard through the sharded gate | 1,830 files (explained by a different row id changing which row wins a cap) | measured |
| Three shards together | 1,563 files, fewer than shard 0 alone, because repository caps are global | measured |
| Linear scaling of the one-shard number to 8,192 shards | about 7.2 B tokens (0.88 M x 8,192) | **arithmetic only; an upper bound**, since three shards already kept less than one |
| Dominant licence loss | about 94 % of bytes are `no_license` and are dropped | measured on one shard |
| The date window | selects repositories whose snapshot is 2024 or later, **not** code written in 2024 or later | measured |
| AI-generated code | not detectable beyond explicit markers; accepted by the owner | owner decision, 2026-12-10 |

The "about 7 B tokens" figure used in planning is this linear scaling. It is a planning number, not a result.

### 3.3 Decision rule for the weights

The owner approved letting the token budget grow to fit all the fresh code. The rule:

1. **Fresh code goes at the highest-quality end of the mix.** It is the cleanest, most recent and most carefully
   filtered code we have, so it should see the lowest learning rates, which means it should dominate the late part of the
   decay.
2. **Final weights are set once the gate reports its real token count**, not before. Until then the table above has
   no fresh row weights.
3. **Replay stays between 0.15 and 0.32** (see 3.4). The other families keep their relative proportions and share
   what is left after fresh code and replay are chosen.
4. **No family is repeated more than a few times.** The fresh family is large enough to be seen about once if the budget
   grows to match it. The small families (`repo_4k_fim` at 0.18 B, `math_prose_anneal` at 0.17 B) are the ones that
   repeat, and their weights are what to cut first if repeats show up as a val-bpb problem.
5. An optional **phase 2a** at the stable learning rate runs before the anneal if the fresh family turns out large.

Illustration only (not a decision): with replay at 0.20 and fresh code at 0.30, the four other families would share
0.50 in their existing proportions, giving about `opencode_instruct` 0.19, `tool_chat_test` 0.12, `repo_4k_fim` 0.10,
`math_prose_anneal` 0.09.

### 3.4 Why replay is kept in the range 0.15 to 0.32

`pretrain_v4_fim` is what Stage 1 trained on. Mixing it into Stage 2 is replay, the standard defence against forgetting
when a model moves to new data. The ends of the range:

* **0.32 is the current setting** in the built bundle. It is the safe end.
* **0.15 is the floor** when fresh code is large. Below it, the base distribution is a small fraction of each
  batch; going lower has not been tested here.
* Nothing in the repository measures forgetting for this model ([BRAIN.md §4.4](BRAIN.md#44-learning-and-development)),
  so the range is a judgement. The gate in 8 (val bpb on a held-out slice from the Stage 1 distribution) is what would show
  that it was too low.

## 4. Schedule, context and FIM

| Setting | Stage 1 (local) | Stage 2 recipe `d1-stage2-4k` | Source |
|---|---|---|---|
| Context | 2,048 | **4,096** | `TRAIN_RECIPES` in `orrery_cloud_train.py` |
| RoPE base theta | 10,000 | **50,000** (ABF, `--rope-theta=50000`) | `orrery/train_lm.py` |
| Muon / AdamW peak learning rate | 1e-3 / 6e-4 | 6e-4 / 3e-4 | same |
| Warmup | 500 steps | 100 steps | same |
| Control rows | untouched | re-initialised once (`--reinit-control-rows`) | same |
| Precision | FP8 linears, bf16 for the last 15 % | FP8 for 80 % of the run, bf16 for the last 20 % (`--fp8-decay-to-bf16-frac=0.20`) | runbook section 1 |
| Optional tail | none | `d1-stage2-8k-tail`: 8,192 context, theta 150,000, about 500 M tokens | [TRAINING.md §11](TRAINING.md#11-after-stage-1-planned-not-executed) |

**What the runs cost, measured on a free benchmark** (runbook section 1, 96 GB Blackwell, batch 8 x accumulation 8,
4,096 tokens): 46,397 tokens/s in FP8, 39,361 tokens/s in bf16; about 42,000 to 43,000 tokens/s net after compiles,
evals and checkpoint writes; 5.5 B tokens for USD 100 at USD 2.75 per hour (36.4 h).

**Fill-in-the-middle (FIM).** `pretrain_v4_fim` has FIM applied at load time: the stage-2 builder writes
`fim_rate 0.50`, `fim_spm_rate 0.50`, AST-aware spans for 90 % of FIM rows (defaults of
`prepare_stage2_annealing.py`; the values inside the finished bundle were not re-read for this page). `repo_4k_fim`
already carries the FIM ids 10 to 12 in its stored tokens, and its runtime `fim_rate` is 0.0. Stage 1 used no FIM, so
ids 10 to 12 are the tokens the Neural Cathedral flags as never seen
([BRAIN.md §4.5](BRAIN.md#45-structure-and-capacity), "Unused capacity"). Stage 2 is where they start to train. The fresh
family would need FIM too if the model is to complete code in the middle of recent repositories; whether it
gets a runtime rate is part of setting its weights.

**Decay shape: open.** `LRSchedule` defaults to warmup, flat, then a linear drop to zero over the last 15 % of the run
(`--decay-frac`). The recipe table above lists peak rates and warmup only, so it does not show whether Stage 2 decays
over the whole run or only its last 15 %. "Stage 2 is the decay" means the former; setting `decay_frac` for the Stage 2
run is an item to settle before launch (section 11).

## 5. Checkpoint weight averaging

Idea: keep several checkpoints from the end of the anneal and average their weights. Averaging often lands in a
flatter, slightly better spot than the last checkpoint. It is cheap, since it needs no training. It is not always
better, so the rule is a measurement, not a habit.

* **Tool:** `orrery/average_checkpoints.py`, being built on branch `feat/ckpt-average-sparsity`. It is **not on
  `main` yet**, so this page does not describe its command line.
* **Candidates:** the average of the last N anneal checkpoints, for a few values of N, plus the single final checkpoint as
  the control. The checkpoints must come from the same run and share one tokenizer and config.
* **Acceptance rule:** keep an average only if its **validation bpb is lower than the final checkpoint's** by more than the
  declared noise margin, **and** its anchor bpb and qb results (section 8) do not get worse. Otherwise discard it and ship the
  final checkpoint. One better evaluation is not enough: single evaluations of this run have moved by up to 0.12 bits per
  byte ([TRAINING.md §6.4](TRAINING.md#64-noise)), so the margin is set from replays on the evaluation hardware
  (`--replay 3`, [EVALUATION.md §4](EVALUATION.md#4-comparability-rules)) before the run, not after.
* The averaged checkpoint is a new artefact with its own hash and its own receipts; it never overwrites the final one.

## 6. Post-training after Stage 2

Stage 3 follows Stage 2 and is already built as dry runs. Its reward step is **3C, verified rejection-sampling
fine-tuning (RFT)**: the model's own attempts are kept only if they pass verification (exit code 0, at least one test executed, 0 failed,
a non-empty change, no secrets, decontaminated), and the passing ones become new training data
(`orrery-zero/factory/stage3c_rft_consolidate.py`). So the reward is "the tests pass". The full list is in
[TRAINING.md §11](TRAINING.md#11-after-stage-1-planned-not-executed): 3A SFT polish, 3B DPO on 3,083 pairs, 3C RFT, 3D a
speculative-decoding head, 3E quantisation gate, 3F an experimental sidecar. 3C filters; it does not run a reinforcement-learning
loop with a reward gradient.

## 7. What each choice borrows from the brain

Row names refer to [BRAIN.md](BRAIN.md). The comparison is an analogy used to explain choices. It is not evidence that a
choice works, and BRAIN.md itself rates most of these rows "loose" or "partial".

| Choice | BRAIN.md row | Rating there | The idea borrowed | Honest note |
|---|---|---|---|---|
| Decay on the best data, after a long flat phase | [Development (critical periods)](BRAIN.md#44-learning-and-development) | loose | Experience late in development shapes circuits strongly | Engineers chose the order. Nothing in the model closes a window. This is a training-recipe habit (anneal on clean data) with a brain-flavoured name |
| Learning-rate decay itself | [Neuromodulation](BRAIN.md#42-signalling) | loose | A global signal changes how plastic the system is | The schedule is fixed in advance and does not react to anything |
| Replay of Stage 1 data | [Lifelong learning vs train-then-freeze](BRAIN.md#44-learning-and-development) and [Sleep and consolidation](BRAIN.md#44-learning-and-development) | partial, loose | Replaying old material guards against forgetting new learning over old | Replay here is plain data mixing, not offline replay of the model's own memories. Forgetting has not been measured for this model |
| FIM on, ids 10 to 12 | [Unused capacity](BRAIN.md#45-structure-and-capacity) | partial | Rows that were never used get recruited | There is no brain counterpart to FIM itself; it is a data format. The only link is that unused embedding rows start to train |
| 4K context, RoPE base 50,000 | [Working memory](BRAIN.md#43-memory-and-attention) | loose | A longer window holds more at once | The cache is an exact copy, not decaying activity. Doubling it adds length, nothing like biological working memory |
| Checkpoint weight averaging | none | n/a | none | No brain counterpart is claimed. It is a numerical smoothing method, listed here so the page is complete |
| Reward from passing tests (3C) | [Learning signal](BRAIN.md#44-learning-and-development) | loose | Behaviour that leads to a good outcome is kept | The model is trained on kept samples with a normal loss. It is filtering, not a reward signal reaching each weight |

## 8. Acceptance gates

Stage 2 is accepted only if every gate below passes. Thresholds that would need an invented number are left as a
procedure to be fixed before the run, and are listed in section 11.

| Gate | What is measured | Pass condition |
|---|---|---|
| Validation bpb | The trainer's `val_bpb` on the per-family validation slices (8,968,709 tokens over the five existing families, plus the fresh family's own), and on a **Stage 1 held-out slice** to expose forgetting | Falls over the anneal and ends below the 12.75 B checkpoint on every family. A single evaluation is never decisive ([TRAINING.md §6.4](TRAINING.md#64-noise)) |
| Frozen anchor bpb | `python -m orrery.quality_baseline run` scores the checkpoint on the frozen anchor ([EVALUATION.md](EVALUATION.md)) | Not worse than the 12.75 B checkpoint, compared only when the comparability key matches |
| qb benchmark suite | `orrery.quality_baseline` suites: pass@1 and gold-span bpb, on the same suite, window, toolchain and numeric mode as the 12.75 B baseline receipt | No suite regresses beyond the declared margin; suites with `infra_error` or `skipped_toolchain` do not count as passes. Pass counts on small subsets have wide intervals, so gold-span and anchor bpb carry the decision while pass rates are near zero |
| Decontamination | Every family has a `blocked_hits = 0` proof against the 24 evaluation suites; the five existing families have it today | The **fresh family must have the same proof against a canonical eval freeze.** The probe run used a stand-in for `mbpp_sanitized_test.jsonl`, which the gate marks `NON-CANONICAL`; training on the fresh family waits for the real file |
| Averaging (if used) | Section 5 rule | Average beats final checkpoint on val bpb by more than the noise margin, and the other gates do not regress |
| Format checks | Chat, tool and think tokens and FIM are well-formed in sampled outputs | No stray ids 6 to 9; control rows no longer at the mean-embedding init |

## 9. Later research (not part of Stage 2)

None of these are in the Stage 2 run. Each has a small-model comparison already defined in the ladder, so the question can
be asked without touching the 1B run. Launch commands and what to compare are in
[orrery-zero/ladder/README.md](../orrery-zero/ladder/README.md).

| Item | Ladder run | Status |
|---|---|---|
| Activation sparsity | none yet | being measured; this page makes no claim |
| Squared-ReLU MLP in place of SwiGLU | `B1_relu2` | already defined (`mlp_act: relu2`, supported by the model code); not run |
| Mixture of experts | none | not defined here |
| Recurrent depth, `num_recursions = 2` | `Q11` | already defined; not run. The 1B model uses `num_recursions = 1` |

## 10. Open items: compute

| Resource | State |
|---|---|
| Hugging Face Jobs (96 GB card, USD 2.75 per hour) | The runbook plans USD 100 (about 5.5 B tokens). **The spend cap needs a raise from the owner**; USD 0 spent so far |
| Local GPUs | **Busy** until Stage 1 reaches 12.75 B tokens |
| Google Cloud | **GPU quota is 0.** Cloud is used for CPU-side data gating only |

If the token budget grows to fit about 7 B tokens of fresh code on top of the 5.5 B planned, the cost grows with it. At
the net rate above (about 42,500 tokens/s), 7 B tokens is about 46 hours or USD 126, and 12.5 B tokens is about 82 hours or
USD 225. That is arithmetic from the measured benchmark rate, not a quote; it also assumes the fresh code is trained
once.

## 11. What is not done yet

* **The fresh family does not exist.** The full gate on Google Cloud has not run, so its token count, per-language
  yield and weight are unknown. The 7 B figure is a ceiling from one shard.
* **No canonical eval freeze.** One required evaluation file (`mbpp_sanitized_test.jsonl`) was missing on the machine used for
  the probe; a stand-in was used and the gate refuses to publish quietly with it.
* **Official docs source** (`official_docs_fresh`) refuses to run until its pins are set.
* **The averaging tool** is on a branch and not merged.
* **Decay length** for Stage 2 (`decay_frac`) and whether the fresh family gets a runtime FIM rate are not settled.
* **Margins** for the val-bpb, anchor and qb gates are not set; they come from replay runs on the evaluation hardware.
* **Spend cap raise** and GPU availability (section 10).
* **Ablation runs** in section 9 have not been run.
* The Stage 3 steps are built as dry runs and have not executed.
