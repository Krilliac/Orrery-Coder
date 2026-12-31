# Training `zero-core-1b-gqa`: Stage 1 pre-training

This document records how the Stage 1 pre-training run of `zero-core-1b-gqa` is configured, how it is
measured, and what has been observed so far. The model itself is specified in
[ARCHITECTURE.md](ARCHITECTURE.md).

**Snapshot date: 2026-12-10 (about 09:30 UTC).** The run is in progress. Every token count, loss, cost
and weight statistic below is a point-in-time value and will change. Values quoted "as of 2026-12-10"
come from the run directory's logs (`metrics.jsonl`, `cloud_relay/cloud_status.json`,
`cloud_relay/cloud_metrics.jsonl`, `neural_map/snapshots/`) and from the chart tables in
[`docs/media/`](media/). The run directory is outside the repository; it is referred to as
`$ORRERY_RUN_DIR`.

Measured and inferred statements are kept apart: a sentence that interprets a measurement says so.

---

## 0. At a glance

| Item | Value |
|---|---|
| Model | `zero-core-1b-gqa`, 968,973,331 parameters, dense |
| Objective | next-token cross-entropy on packed 2,048-token rows, intra-document mask |
| Corpus | `orrery-multilang-code-v1`: 25 languages, 5,049,792,350 training tokens (≈4.32 B distinct; small languages upsampled up to 4×) |
| Stage 1 token target | 15.0 B tokens (pre-decay milestone 12.75 B = 85 %) |
| Optimisers | Muon (NorMuon, Turbo-4 Newton-Schulz) on hidden matrices; AdamW on the rest |
| Schedule | warmup-stable-decay (WSD), linear decay over the final 15 % |
| Precision | bf16 autocast, OCP FP8 matmuls, stochastic-rounding bf16 weights, fp32 optimiser state; FP8 switched to BF16 for the final 15 % |
| Hardware, phase A | 2 local 16 GB GPUs (NVIDIA + AMD) under asynchronous DiLoCo; the run continues from the step-12,600 state (2.224 B tokens) |
| Hardware, phase B | HF Cloud Relay: one rented NVIDIA RTX PRO 6000 Blackwell 96 GB, resuming the same run |
| Progress as of 2026-12-10 09:29 UTC | 2,726,166,528 global tokens (18.2 % of 15 B) |
| Latest held-out val_bpb | 0.725 bits/byte (local slice, step 12,500, 2.21 B tokens); 0.733 bits/byte (cloud slice, 2.80 B tokens, latest in the chart data). The two slices are not comparable (§6.3) |

> **In plain words.** The model is being taught to predict the next piece of source code, one piece at a
> time, from about 5 billion pieces of code in 25 languages (about 4.3 billion of them distinct), read
> about three times over (15 billion pieces in total). Two home GPUs did the first 2.2 billion; a rented cloud GPU is continuing the same run.
> It is about one fifth of the way through. The quality score (bits per byte, lower is better) has
> fallen from 4.92 at the start to about 0.7.

---

## 1. Data and tokenizer

### 1.1 Corpus

| Property | Value |
|---|---|
| Dataset name / format | `orrery-multilang-code-v1` / `orrery-file-sep-v1`, uint16 token shards |
| Shard set | `pretrain_shards_ml_v4` (outside the repository) |
| Document format | `<\|file_sep\|>{path}\n{code}<eos>`; FIM rate 0.0 in Stage 1 |
| Training tokens | 5,049,792,350 written to the shards, ≈4.32 B of them distinct: 18 of 25 languages have an effective repeat > 1 (up to 4×), while python, c, cpp, javascript, shell, java and csharp are sub-sampled. 5,678,920 training documents counting repeats (4,962,051 distinct documents available before sampling) |
| Validation split | 2,001,146 tokens in 1,744 documents, repository-disjoint from training |
| Mixing | temperature sampling with $\alpha = 0.5$, per-language repeat cap 4.0×, seed 1337, global document shuffle |
| Epochs | `--allow-epochs`: 15 B target / 5.05 B shard tokens ≈ 3 passes over the shards, so a language capped at 4× is seen ≈ 12× over Stage 1 |

`train_lm.py --max-doc-views` (default 4.0, 0 disables) now refuses that configuration at launch: it multiplies each
language's `effective_repeat` from the manifest by the passes the run makes over the set (run tokens / shard-set
train tokens) and stops before anything is written when the product exceeds the cap. Build the shards to the run's
token target (`--total-tokens` in the shard builder), lower the run's tokens, or pass a higher `--max-doc-views`.
It does not apply to `--data-families`. Runs started before this change have no `max_doc_views` in their saved run_config and resume
without the check (a line is printed); their later states record `max_doc_views: null`, so every later resume of that
lineage stays exempt. A weights-only `--resume <HF dir>` starts a new lineage and is checked: pass `--max-doc-views 0`
there if an older run is continued that way. On new runs set the cap with `--max-doc-views N` (default 4.0; 0 disables).

A decontamination proof file exists for this shard set; its contents were not re-checked for this
document. Older manifests in the repository describe earlier corpora and must not be used for this run:
`orrery-zero/factory/PRETRAIN-CORPUS-MANIFEST.json` (a 57.8 M-token corpus) and
`orrery-zero/tokenizer/TOKENIZER-V2-MANIFEST.json` (self-declared stale).

### 1.2 Per-language mix

Planned sampling weight and the training tokens actually written (from the shard manifest,
`mix.per_language`, field `actual_train_tokens`). `batch`, `cmake` and `dockerfile` reached the 4× repeat
cap (effective repeat 3.99-4.00); python (0.61×), c and cpp (0.67×) use only part of what was available.

| Language | Weight | Train tokens | Language | Weight | Train tokens |
|---|---:|---:|---|---:|---:|
| python | 8.95 % | 454.3 M | sql | 3.61 % | 183.7 M |
| cpp | 7.28 % | 370.1 M | powershell | 3.54 % | 179.7 M |
| csharp | 6.65 % | 338.0 M | php | 2.98 % | 151.5 M |
| c | 6.64 % | 337.6 M | css | 2.82 % | 143.1 M |
| javascript | 6.31 % | 320.7 M | ruby | 2.66 % | 135.0 M |
| java | 6.30 % | 319.9 M | kotlin | 2.66 % | 134.9 M |
| typescript | 5.55 % | 282.3 M | yaml | 2.23 % | 113.3 M |
| shell | 5.08 % | 258.1 M | lua | 1.88 % | 95.4 M |
| rust | 4.70 % | 238.9 M | makefile | 1.85 % | 93.8 M |
| html | 4.68 % | 237.6 M | json | 1.84 % | 93.2 M |
| go | 4.67 % | 237.1 M | cmake | 1.08 % | 43.0 M |
| markdown | 4.21 % | 213.9 M | batch | 0.93 % | 40.1 M |
| | | | dockerfile | 0.92 % | 34.6 M |

### 1.3 Tokenizer `tok32k_ml_v2`

- Byte-level BPE, vocabulary 32,768 = 40 special tokens (ids 0-39) + 256 byte symbols + 32,472 merges.
- `tokenizer.json` SHA-256 `4fd99c5408976bba5de83b7ad31ea21c2fecdf97e0e82b9916ebf497899166ba`.
- Special ids: 0 `<pad>`, 1 `<bos>`, 2 `<eos>`, 3 `<unk>`, 4 `<|im_start|>`, 5 `<|im_end|>`,
  6 `<|system|>`, 7 `<|user|>`, 8 `<|assistant|>`, 9 `<|tool|>`, 10 `<|fim_prefix|>`,
  11 `<|fim_suffix|>`, 12 `<|fim_middle|>`, 13 `<|fim_pad|>`, 14 `<|repo_name|>`, 15 `<|file_sep|>`,
  16 `<tool_call>`, 17 `</tool_call>`, 18 `<tool_response>`, 19 `</tool_response>`, 20 `<think>`,
  21 `</think>`, 22-39 `<|reserved_0|>`..`<|reserved_17|>`. The source of truth for the chat format is
  `orrery/formats.py` ([RUNTIME-FORMAT.md](../orrery/docs/RUNTIME-FORMAT.md)).
- Pre-training shards contain only ids 2 and 15 below 40; chat, tool and think tokens appear only in
  later-stage data. Their embedding rows are therefore essentially untrained in Stage 1. The Stage 2
  plan passes `--reinit-control-rows`, which re-initialises rows 4, 5, 14 and 16-21 (`<|im_start|>`,
  `<|im_end|>`, `<|repo_name|>`, tool-call and think markers; `orrery/train_lm.py`). The separate
  `CONTROL_ROW_IDS` in `orrery/posttrain_code.py` omits 14.
- The exported `tokenizer.json` has a post-processor that prepends `<bos>` (id 1), a token the model
  never saw in Stage 1. Prompts for this checkpoint should be encoded with `add_special_tokens=False`.
  A restamped variant without the automatic `<bos>` (`tok32k_ml_v2r1`) exists; the live run uses
  `tok32k_ml_v2`.
- Compression on the local validation slice: 6,324,029 UTF-8 bytes / 1,999,919 tokens
  = **3.162 bytes per token**.

> **In plain words.** The training text is real source code from 25 languages, with Python, C++, C#, C,
> JavaScript and Java the largest shares. Small languages are sampled more often than their raw size
> would suggest: within the prepared data a file is repeated at most four times, and because the whole
> data set is read about three times, the most-repeated files are seen about twelve times. The tokenizer splits text into 32,768
> possible pieces; on average one piece covers about 3.2 characters (bytes) of code. A few
> "control" tokens for chat and tool use exist in the vocabulary but are not used until later stages.

---

## 2. Optimisers

Implemented in `orrery/muon.py` (`HybridMuonAdamW.from_model`). The parameter split is
tabulated in [ARCHITECTURE.md §4.1](ARCHITECTURE.md#41-parameter-split-by-optimiser): 901,775,360
parameters on Muon, 67,197,971 on AdamW.

**Muon** (all 2-D hidden matrices: q, k, v, o, gate, up, down):

- learning rate $10^{-3}$ (`--muon-lr`), momentum 0.95 with Nesterov, decoupled weight decay 0.05
  ($W \leftarrow W(1 - \eta\,\mathrm{wd})$, `HybridMuonAdamW._step_muon_group`);
- the momentum is orthogonalised by a Newton-Schulz iteration; `--muon-ns-mode turbo4` uses the
  "Turbo-Muon AOL-preconditioned 4-step" variant (5 requested steps, 4 effective; `HybridMuonAdamW._ns_single`) on the
  coordinator and in the cloud, the standard 5-step iteration on the AMD worker;
- update scale $0.2\sqrt{\max(\text{rows}, \text{cols})}$ (`_step_muon_group`);
- `--normuon --normuon-beta2 0.95`: per-neuron second-moment normalisation of the orthogonalised
  update (`normuon_normalize_`).

**AdamW** (embedding, all RMSNorm/QK-norm gains, the 19 value-residual scalars): learning rate
$6 \times 10^{-4}$, $\beta = (0.9, 0.95)$, $\epsilon = 10^{-8}$, weight decay 0.0 for all of these tensors.

**Other settings:** gradient-norm clip 1.0; `--mu-centering` (subtract the mean embedding row after
every step); `--nonfinite-policy skip` (skip a step with a non-finite loss or gradient, at most 8 in a
row); optimiser state in fp32; z-loss off.

> **In plain words.** An optimiser decides how to nudge each number after every batch. Muon treats each
> weight matrix as a whole and makes its update "balanced" across directions, which tends to spread
> learning evenly. AdamW, the long-standing default, handles the token table and the small knobs.
> Weight decay slowly pulls weights toward zero so they do not grow without need.

---

## 3. Schedule, batch size and precision

### 3.1 Learning-rate schedule (WSD)

`LRSchedule` (`orrery/train_lm.py`) returns a multiplier $m(t)$ on both base learning rates.
With warmup length $W$, total $T$ and decay fraction $f$, the flat phase ends at $S = T - fT$:

$$
m(t) = \begin{cases}
\min\!\big(1,\ (t + u)/W\big) & t < W \\
1 & W \le t < S \\
1 - \dfrac{t - S}{T - S} & S \le t \le T
\end{cases}
$$

($u$ is the size of one update in the schedule's position unit, e.g. 131,072 tokens per step in the local run; the WSD floor is 0.)

| Setting | Local DiLoCo phase | HF Cloud Relay phase |
|---|---|---|
| Warmup | 500 steps = 65,536,000 tokens | 20 steps |
| Total $T$ | 15,000,000,000 tokens (end step 114,441) | 6,000,000,000 tokens |
| Decay fraction $f$ | 0.15, so the flat phase ends at 12.75 B | 0.0 (no decay) |
| Observed multiplier | 1.0 (stable phase) | 1.0 (flat) |

The cloud relay resumes the model weights with its own schedule configuration. How its 6 B horizon is
reconciled with the planned 15 B decay is not established in the run records; the decay phase has not
started in either phase.

### 3.2 Batch size

| Phase | Composition | Tokens per optimiser step |
|---|---|---:|
| Local, per worker step | batch 2 × gradient accumulation 32 × 2,048 | 131,072 |
| HF Cloud Relay | batch 32 × accumulation 4 × 2,048 | 262,144 |

Global tokens in the local phase count both DiLoCo workers. After the hand-off the dashboard's "global
step" is a label, $12{,}600 + \text{cloud step}$; a cloud step holds twice as many tokens as a local
step, so steps are not a uniform token axis. All charts below use tokens.

### 3.3 Precision

- bf16 autocast for activations; optimiser state fp32.
- `--ocp-fp8-linear --ocp-fp8-recipe tensorwise`: eligible 2-D hidden `Linear` layers run their matrix
  multiplications in OCP FP8 (e4m3fn forward, e5m2 backward, per-tensor scales) via
  `torch._scaled_mm`, on NVIDIA Blackwell (sm_120) and AMD RDNA4 (gfx1200) (flag help in `build_arg_parser`).
- `--sr-bf16-weights`: those weights are stored in bf16 and updated with unbiased stochastic rounding;
  norms, QK-norm, $\lambda$, embeddings, the output head and the cross-entropy stay fp32
  (flag help of `--sr-bf16-weights`).
- `--fp8-decay-to-bf16-frac 0.15`: the local configuration switches the FP8 linears back to BF16 for the
  final 15 % of the schedule (flag help of `--fp8-decay-to-bf16-frac`). The cloud relay does not pass this flag (it has
  no decay phase).

Other performance flags: `--compile --compile-mode blocks`, `--fused-projections`,
`--combine-step-stats`, `--attn-backend cudnn`, `--intra-doc-backend flex`, `--doc-shuffle`. Measured
throughput for each step of this configuration is in
[SPEEDUP-AND-HF-PLAYBOOK.md](SPEEDUP-AND-HF-PLAYBOOK.md).

> **In plain words.** The learning rate ramps up briefly, stays flat for most of training, then falls to
> zero over the last 15 %; that final fall typically gives a further drop in loss, and it has not
> started yet. To fit and run fast on consumer GPUs, most multiplications use 8-bit floating-point
> numbers, and the stored weights use 16-bit numbers that are rounded randomly (but without bias) so
> that tiny updates are not lost. The last 15 % is planned in 16-bit for accuracy.

---

## 4. Local phase: two-GPU asynchronous DiLoCo

DiLoCo trains one model on several machines that synchronise rarely: each worker takes many local
optimiser steps, then the workers exchange the *change* in their weights (a pseudo-gradient) and an
outer optimiser applies the averaged change. Orrery's implementation ("Asymmetric DiLoCo v2.1") is in
`orrery/sparseloco.py`; settings come from the run directory's launcher scripts.

| Item | Coordinator (rank 0) | Worker (rank 1) |
|---|---|---|
| GPU (per launcher header) | NVIDIA RTX 5070 Ti 16 GB, CUDA | AMD RX 9060 XT 16 GB, ROCm gfx1200 |
| Throughput (approx.) | ~14,850 tokens/s | ~6,056 tokens/s |
| Shard split | `--worker-weights 0.70,0.30`: disjoint shard split | |
| Token share per sync round (observed) | ≈ 75 % (merge weight 0.746) | ≈ 25 % |
| Newton-Schulz mode | `turbo4` | `standard` |
| Evaluation | every 500 steps (the current local DiLoCo run uses `--eval-every 250`) | none (`--eval-every 0`) |

- Synchronisation every 50 coordinator inner steps (`--sync-every 50`), asynchronous pull
  (`--diloco-async-pull`, `--diloco-lead-mult 0.75`, wait for the worker up to 300 s).
- Outer optimiser: Nesterov momentum, outer learning rate 0.85, momentum 0.65
  (`--diloco-outer-lr`, `--diloco-outer-momentum` defaults, "MuLoCo default").
- Wire format: push `dense_int4`, pull `int4_g64` (4-bit quantised deltas); ~515 MB each way per sync.
- Link: private 2.5 GbE between the two machines, authenticated with a pre-shared key file.
- Supervision: `orrery.supervise_train --min-free-gb 20 --max-restarts 12`; save every
  60 min, keep the last 2, milestone every 20,000 steps.
- Planned net rate: ~19.3-19.8 k tokens/s, i.e. 12.75 B tokens in ~7.5 days and 15.0 B in ~9.1 days.

Last recorded sync (2026-12-10 06:02 UTC, sync version 254; 267 sync events in the log): coordinator 50 steps /
6,553,600 tokens, worker 17 steps / 2,228,224 tokens, phase `stable`, 2,241,855,488 global tokens.
The local log holds 1,362 train, 25 eval, 38 save, 8 run-start (restarts/resumes) and 1 abort events.

**Status:** the local run trained on to coordinator step 12,720 (last train event 2026-12-10 06:05 UTC)
and was then paused. The cloud relay resumed from the step-12,600 state (2,224,160,768 global tokens),
so ≈17.7 M tokens of local training after that state were not carried forward. The plan is to resume
local DiLoCo after the relay, toward 12.75 B and 15.0 B tokens.

> **In plain words.** Two different home GPUs (one NVIDIA, one AMD) train copies of the same model and
> compare notes every 50 steps instead of after every step, because a home network is too slow to
> share every update. The faster card does about three quarters of the reading. When they compare notes they send a
> compressed (4-bit) summary of what changed, about half a gigabyte each way.

---

### Diagnosing a slow DiLoCo round

The trainer's `diloco_sync` metric includes the total `apply_ms` and a disjoint
`apply_breakdown_ms`: local finiteness validation, the prior asynchronous
pull join, the live peer receive, other round preparation, Main readback,
outer math and codec, Main writeback, alias copies, and finalization. Readback
and writeback are host-observed times, not GPU-event or link-only timings:
a blocking readback can also wait for previously enqueued device work. An
asynchronous pull's eventual wait appears in the next round's prior pull
join. Use these fields to distinguish a slow worker from a slow solo merge.

The local validation batches the final boolean reduction per CUDA or ROCm
device. It still names the first non-finite parameter and refuses before
changing coordinator or transport state. The checkpoint, wire formats,
precision, outer math, and worker acceptance thresholds are unchanged.

## 5. HF Cloud Relay

### 5.1 What it is

The HF Cloud Relay continues **the same run** on a rented Hugging Face Jobs GPU while the local GPUs are
paused. It is a chain of time-boxed jobs ("bursts"). Each burst:

1. resumes from a remote pointer `latest.json` plus `state/step_XXXXXX/training_state.pt` in a private
   Hugging Face model repository, after verifying the state's SHA-256 and a `run_fingerprint` (preset,
   optimiser, learning rates, schedule, batch, sequence length, seed, data family);
2. trains for at most 348 minutes;
3. uploads the training state first and commits the pointer last, so an interrupted upload never
   publishes a pointer to an incomplete state (`_upload_training_state_snapshot` in
   `orrery-zero/hf_cloud/orrery_cloud_train.py`).

The first cloud state was initialised from the local hand-off export (step 12,600). The cloud job uses
the same preset with the intra-document mask (`--intra-doc-backend=flex`; every cloud evaluation
reports `val_packed_doc_mask: True`) and the value residual (the $\lambda$ scalars differ between the
2.224 B hand-off export and both cloud-trained snapshots, whose weights are at ≈2.26 B and ≈2.44 B
tokens; see §8). Its trainer flags match the local
performance flags (FP8, SR-bf16, NorMuon, Turbo-4, mu-centering).

**Data in the cloud.** The relay reads a staged, decontaminated data family `pretrain_v4_fim`
(360 shards, 2,426,391,156 training tokens, 1,806,060 validation tokens), not the full 5.05 B
local corpus; with `--allow-epochs` it wraps. The Stage 2 runbook (run directory) lists this family
with "FIM 10..12 at runtime", which we read as: the FIM sentinels (ids 10-12) are written by the data
loader at training time when a FIM rate is set, not stored in the shards. The relay sets no
`--fim-rate` (default 0.0), so on that reading Stage 1 cloud training applies no FIM. Exactly how the family's documents relate to the local corpus is not established in the
records used here.

### 5.2 Why, and what it costs

| Quantity | Value (as of 2026-12-10) |
|---|---|
| GPU flavour | `rtx-pro-6000`: NVIDIA RTX PRO 6000 Blackwell, 96 GB |
| Price | USD 2.75 per hour |
| Throughput | ~50.5-50.9 k tokens/s (session 50,509 tokens/s; recent 50,778.5 tokens/s) |
| Tokens per dollar | ~66.5 M |
| Hard cumulative cap | USD 49.80 |
| Burst plan | burst 1 (sanity, USD 1.8334) + bursts 2-4 at ≤ 348 min ≈ USD 15.95 each = USD 49.6834 |
| Expected relay end | ~5.36 B global tokens after burst 4 |

The relay runs at about 2.6× the planned local net rate for a fixed, capped cash cost.

**Live status at 2026-12-10 09:29:45 UTC:** burst 2 running (157.4 of 348 minutes), cloud step 1,915,
502,005,760 cloud tokens, 2,726,166,528 global tokens, estimated spend USD 9.05 of USD 49.80 (USD 1.8334
for burst 1 plus a running estimate for burst 2, not a billed figure), latest remote checkpoint at cloud
step 1,866. Bursts 3 and 4 had not been submitted.

### 5.3 Tools

- `orrery-zero/ops/stage1_cloud_relay.py` (in the repository): a dry-run-by-default launcher and
  fail-closed burst supervisor (`--execute`, `--end-burst N`, `--budget-cap-usd`, default 49.80;
  `--flavor`, default `rtx-pro-6000`; batch 32 × 4 × 2,048). It writes
  `$ORRERY_RUN_DIR/cloud_relay/active_relay.json` for the viewers.
- The live chain was driven by two scripts kept in the run directory, not in the repository
  (`launch_cloud_burst.py`, `chain_relay_bursts.py`). They stop on a non-completed job, zero step
  progress or a repeated API error, and check a spend ledger (also outside the repository) before each
  burst.
- `orrery-zero/ops/dashboard/hf_cloud_bridge.py` polls the job read-only and writes
  `cloud_status.json`, `cloud_metrics.jsonl` and a scrubbed log tail into `$ORRERY_RUN_DIR/cloud_relay/`.
- `orrery-zero/ops/relay_watch.py` prints one line per relay event ([VIEWERS.md §3](VIEWERS.md#3-relay_watchpy)).
- Setup, preflight and calibration of HF Jobs: [orrery-zero/hf_cloud/SETUP.md](../orrery-zero/hf_cloud/SETUP.md).

> **In plain words.** Instead of waiting for the home GPUs, the run was handed to one large rented GPU
> that is about two and a half times faster, with a hard spending limit of USD 49.80. It works in shifts
> of under six hours. At the end of each shift it saves its progress to a private online store, and the
> next shift checks that the saved file is intact and belongs to this exact run before continuing.

### 5.4 Cloud→local hand-back

Bringing the run back from the cloud to the local coordinator had two gaps:

- The cloud state is a single-GPU `train_lm` state, not a coordinator state, so `--resume-state latest`
  could not use it.
- A weights-only `--resume <HF dir>` restarted the LR schedule at token 0, warmup included.

A supervisor restart of the local coordinator could also quietly resume the step-12,600 hand-off state
and drop the cloud tokens. Three pieces close all three problems.

**1. The converter: `python -m orrery.handback_cloud_to_local`.** It writes a coordinator resume state
that continues the local lineage with the cloud's weights:

```text
python -m orrery.handback_cloud_to_local --run-dir $ORRERY_RUN_DIR \
    --cloud-state <.../state/step_NNNNNN/training_state.pt> \
    --out-dir $ORRERY_RUN_DIR/runs/<new-run-id> --run-id <new-run-id> [--write-latest]
# weights only, when no complete cloud training state is available:
python -m orrery.handback_cloud_to_local --run-dir $ORRERY_RUN_DIR \
    --cloud-hf-dir <cloud HF export> --cloud-tokens <cloud tokens trained> --out-dir <dir>
```

The parent is the local state that `cloud_relay/handoff_receipt.json` names. The converter checks that
the parent's coordinator position equals the receipt's `global_tokens`. It never loads a whole state into
memory: it reads the pickle headers and copies tensor records one at a time, so converting a 10 GB state
needs about one tensor's worth of RAM. It writes the new state, `run.json` and the receipt.

| Field of the new state | Value | Why |
|---|---|---|
| Model weights | The cloud's, byte for byte. On the HF path they are fused or unfused to match the local layout and cast to the local dtypes. | Names, shapes, dtypes and weight tying are checked against the parent; any difference refuses the conversion, and so do non-finite weights. |
| Inner optimizer (Muon/NorMuon + AdamW moments) | **Carried** from the cloud when the parameter set, the groups, the per-parameter state shapes and the `optimizer_options` all match; otherwise **fresh**. `--inner-optimizer auto` (the default) decides; `carry` or `fresh` forces it. Param groups, SR streams and telemetry come from the parent. | The moments belong to the cloud weights being carried over, so they stay valid. An optimizer that does not match cannot be mapped safely. The HF path is always fresh. |
| DiLoCo outer momentum | **Zeroed**. The outer error-feedback buffers are cleared, and the round anchor is dropped and rebuilt from the new weights at load. | The momentum points along the parent's local trajectory, which the cloud's model has left. |
| `global_tokens_seen` | Hand-off global tokens + cloud tokens (the cloud state's `tokens_seen`). | This is the LR-schedule position and sets the FP8 decay switch point; the FP8 flag is recomputed. |
| `step` / `tokens_seen` | Parent step + cloud steps / parent tokens + cloud tokens. | Step numbering keeps increasing. A cloud step is 262,144 tokens; a local step is 131,072. |
| Coordinator `version` | Parent + 1. | A worker session opened against an older snapshot is not used for the new round. |
| Data loader | The **parent's** cursor (local corpus), not the cloud's. | The cloud read another data family (`pretrain_v4_fim`, its own manifest), so its cursor means nothing locally. |
| Run identity | New `run_id`; `parent` = the hand-off state; `save_reason` `cloud_handback`; file `milestone-cloud-handback.pt`. | The `milestone-` name keeps the checkpoint rotator from pruning it. |

**Data position and repeat risk.** The local loader picks up where Main stopped at the hand-off. The
cloud trained on its own staged family, with another manifest and document order; how its documents
relate to the local corpus is not established (§5.1). Any of them that are also in the local corpus can
come up again locally: at most the cloud-token count's worth, spread over the rest of the run. The receipt gives the estimated number of planned passes over the local
corpus. If that number is above 1, the run repeats data anyway. Separately from the hand-back, the Node1
worker never resumes its own loader: every launch starts its share of the data at cursor 0.

**Receipt.** `handback_receipt.json`, next to the state, records:

- the sources (paths, sizes, SHA-256);
- the tokens and the step mapping;
- the schedule position at resume (LR multiplier, phase, decay start, tokens remaining);
- what was reset and why;
- the data position and the repeat risk;
- the output's SHA-256 and the checks that ran.

It also carries **phase records** (`phase`, `phases`; `run.json` holds them too), one per transition:
`local_diloco` → `cloud_single` → `handback`. Each has a `phase_id` and a parent phase. The hand-back record holds:

- the parent cloud checkpoint: path, SHA-256, HF repo and the immutable commit it was downloaded from
  (`--cloud-hf-repo`, `--cloud-hf-revision`), plus the local hand-off state it continues;
- the converter's git commit;
- accepted parent global tokens, cloud-phase tokens and global committed tokens;
- the step mapping with tokens per optimizer step for each mode (local 131,072, cloud 262,144);
- the reset or preserve policy for the inner optimizer, outer momentum, error feedback, round anchor, version and counters;
- the LR origin: schedule kind, warmup and decay boundaries and the target horizon in global tokens, and
  the multiplier at the first resumed step;
- the precision policy (FP8 recipe, FP8→BF16 switch in global tokens, the mode at resume);
- the data position (local loader start and seed; cloud tokens consumed, family and manifest).

The cloud record keeps that phase's own schedule (6 B horizon, 20-step warmup, no decay), mapped to global tokens.

**`--write-latest`** is off by default. With it on, `--out-dir` must be `<run_dir>/runs/<run-id>`. The
converter backs up `latest.json` to `latest.json.pre-handback-<utc>.bak` and points it at the new
state. The unchanged supervisor command (`--resume-state latest`) then resumes the cloud weights at the
right position.

**2. Schedule position: `--resume-global-tokens N`.** Use it with `--resume` (weights only) or
`--resume-state`. The LR schedule continues at global token N:

- The first resumed step runs at `schedule(N)`.
- The WSD decay, the pre-decay milestone and the FP8→BF16 switch fall at their configured global tokens.
- On a single-GPU run, `tokens_seen` moves to N and the step budget is recomputed.
- On a DiLoCo coordinator, `global_tokens_seen` moves to N.
- A DiLoCo worker refuses the flag, since it follows the coordinator's broadcast.
- A coordinator state saved in the middle of a round is refused.

The flag applies once per lineage. The state records that it was applied, so a supervisor restart that
repeats the launch flags does not rewind the schedule.

`--resume-rewarmup-steps K` is optional. It scales the LR by a linear ramp, 1/K up to K/K, over the first
K resumed steps, and a restart keeps the same ramp.

At every resume the trainer prints and logs, as event `resume_schedule`:

- the role, the schedule kind, the position and where it came from;
- the LR multiplier and the phase;
- warmup end, decay start, total and tokens remaining;
- the FP8 decay start.

**3. Guard.** When the run directory has a `cloud_relay/handoff_receipt.json`, every resume checks its
schedule position against the furthest *verified* cloud training. Two sources give that position:

- the `burst_verified` rows of `chain_log.jsonl`, counted as hand-off global + cloud step × cloud tokens
  per step;
- `global_tokens` in the `meta.json` of mirrored checkpoints.

If the cloud is ahead, the resume is refused with exit code 78, so `supervise_train` stops instead of
looping. Hand back first, or pass `--ignore-cloud-ahead` to resume the older local state on purpose and
discard the cloud tokens. An unreadable hand-off receipt also refuses.

**Unattended hand-back.** `orrery-zero/ops/handback_after_relay.py` chains these steps when the relay
ends: it waits for the chain to finish cleanly, downloads and verifies the final cloud state, converts it,
runs `check-resume`, points `latest.json`, and launches the coordinator and the Node1 worker. It fails
closed at every step, and `--dry-run` stops before `latest.json`. See the
[ops README](../orrery-zero/ops/README.md#unattended-handback_after_relaypy).

---

## 6. Evaluation methodology

### 6.1 Validation loss

`evaluate_val` (`orrery/train_lm.py`) computes pure next-token cross-entropy (no auxiliary
terms) as a token-weighted mean over all scored targets of the validation slice, with the same
intra-document mask as training (`val_packed_doc_mask: true`). Perplexity is reported as
$\exp(\min(20, \text{loss}))$.

### 6.2 Bits per byte (val_bpb)

Loss per token depends on the tokenizer; bits per byte does not, which makes it the primary metric:

$$
\text{val\_bpb} = \frac{\sum_t \text{NLL}_t}{N_{\text{bytes}} \ln 2}
= \frac{\text{val\_loss}}{\ln 2 \cdot (N_{\text{bytes}} / N_{\text{tokens}})}
$$

where $\text{NLL}_t$ is the negative log-likelihood (nats) of target token $t$ and $N_{\text{bytes}}$ is
the total UTF-8 byte length of the scored target tokens (special tokens count 0 bytes). Code:
`bpb()` in `orrery/bpb.py`, the per-id byte table `build_byte_length_table` checked by
`check_byte_length_table` (same module), and `evaluate_val`. If the byte table cannot be built,
`val_bpb` is disabled and `val_bpb_unavailable` is logged.

A model that guesses uniformly over 32,768 tokens has loss $\ln 32768 \approx 10.40$ nats; the first
local evaluation (step 0) measured 10.7876 nats = 4.92 bits/byte.

### 6.3 Two validation slices, not comparable

| Slice | Source | Size | Bytes per token | Cadence |
|---|---|---|---:|---|
| Local | first 1,999,919 scored tokens (245 batches) of the v4 `val` shard | 2,001,146 tokens in the shard | 3.162 | every 500 coordinator steps |
| Cloud | `val.bin` of the staged `pretrain_v4_fim` family | 1,806,060 tokens | ≈ 3.071 (derived: $1.6051 / (0.75405 \ln 2)$) | every 200 cloud steps |

The slices contain different documents and compress differently, so a local value and a cloud value
differ for reasons other than model quality. **Compare only within one slice.** The charts use separate
colours for this reason.

### 6.4 Noise

Single evaluations fluctuate. Apart from the two largest outliers, successive values move by up to
~0.27 nats in loss (≈0.12 bits/byte). Upward spikes recorded so far (from
[validation_bpb.csv](media/validation_bpb.csv) and the cloud log):

| Slice | Tokens | Step label | val_bpb | Change from previous eval |
|---|---:|---:|---:|---|
| local | 0.33 B | 2,000 | 1.024 | +0.119 bits/byte (≈ +0.26 nats) |
| local | 1.75 B | 10,000 | 0.842 | +0.122 bits/byte (≈ +0.27 nats) |
| local | 2.12 B | 12,000 | 1.014 | +0.288 bits/byte (+0.63 nats; loss 2.2217) |
| cloud | 2.33 B | 13,000 | 0.939 | +0.168 bits/byte (+0.36 nats; loss 1.9987) |
| cloud | 2.75 B | 14,600 | 0.836 | +0.082 bits/byte (+0.17 nats; loss 1.7797) |

Each spike was followed by a lower value at the next evaluation. Trends should be read
over several evaluations, not from one point. Training
loss is logged per step on different data in the two phases and is noisier still.

The Neural Map snapshots are not evaluations of their checkpoint. Local snapshots copy
`val_loss`/`val_bpb` from the nearest evaluation at or before the snapshot step (+10 steps tolerance;
`lookup_step_telemetry` in `orrery-zero/ops/neural_map/extractor.py`), so neighbouring snapshots often
repeat a value. Cloud snapshots pulled before a 2026-12-10 fix carry the evaluation that was current at
pull time (e.g. `hf_step_0013426`, cloud step 826, carries the cloud-step-1,000 evaluation); pulls after
the fix use the evaluation at or before the checkpoint's own step (ledger: "Known issues" in
[orrery-zero/ops/README.md](../orrery-zero/ops/README.md)).

#### 6.4.1 Why Stage 1 val swings (measured 2026-12-12 UTC)

The swings are consistent with the data rather than with the DiLoCo combine step between the two GPUs or with any
settings change. Measured outside the repository from the run's metrics and a step-exact reconstruction of the
coordinator's training stream (zlib-compressibility against logged loss, r = 0.67).

- The Stage 1 val set (`val.bin`, about 2.0 M tokens, an unshuffled slice) is dominated by one PyQt resource file,
  `icons_rc.py`, which stores PNG bytes as `\xNN` hex escapes. It is **21 % of val tokens and about 37 % of val bits**.
- Val spikes are associated with similar hex-escape resource files (pyrcc `*_rc.py`, 100 k to 490 k tokens each) passing
  through the training stream. One such file can fill most of a 262 k-token step.
- Evals with such a document in the preceding 250 steps averaged **+0.082 bpb above trend**, against **-0.005**
  otherwise (n = 7 against 31, permutation p = 0.0017).
- The jump from 0.661 at step 28,750 to 0.703 at step 29,000 (about 0.04) is consistent with one of these, a blob at
  steps 28,811 to 28,812. Larger spikes (up to about 0.29) occur elsewhere, see the table above. The live local DiLoCo
  run evaluates every 250 steps (`--eval-every 250`, `--val-tokens 2000896`), which is why 28,750 and 29,000 are eval
  steps.
- Training data order is globally shuffled, so the spikes are not a run of one language. The eval is deterministic.

> **In plain words.** A few files that are mostly long strings of escaped bytes (embedded icons) are very hard to
> predict. When one passes through training, the next eval looks worse; and one such file is a large part of the val
> set itself. The model did not necessarily get worse.

Consequence: regressions are measured on a **clean val**, which excludes documents with more than 30 % `\x`-escape
tokens, and the raw figure is still reported next to it (`orrery/eval_val_by_lang.py`, section 11.1).

> **In plain words.** Bits per byte asks: "if the model were used to compress this held-out code, how
> many bits would each character cost?" Fewer bits means better prediction. The home run and the cloud
> run are scored on two different held-out samples, like two different exams, so their scores cannot
> be compared with each other. Any single score can jump around; look at the trend.

---

## 7. Results so far (as of 2026-12-10)

### 7.1 Training loss

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="media/training_loss_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="media/training_loss_light.svg">
  <img alt="Training loss against tokens trained. The rolling median falls steeply in the first few hundred million tokens and then slowly, to about 1.3 nats per token by the 2.22 billion-token hand-off to the cloud relay; the cloud segment continues at a similar level, around 1.25." src="media/training_loss_light.svg" width="880">
</picture>

Table view: [training_loss.csv](media/training_loss.csv) (1,264 local and 2,354 cloud points, up to 2.84 B tokens; columns
`source`, `tokens`, `train_ce_loss`). Local tokens are interpolated between DiLoCo sync records.

Windowed medians of the logged training loss (derived from the CSV above; nats per token):

| Token window | Phase | Points | Median | 10th-90th percentile |
|---|---|---:|---:|---|
| 0.45-0.55 B | local | 58 | 1.589 | 1.408-1.774 |
| 0.95-1.05 B | local | 58 | 1.439 | 1.158-1.605 |
| 1.45-1.55 B | local | 53 | 1.378 | 1.077-1.492 |
| 1.95-2.05 B | local | 53 | 1.349 | 1.177-1.436 |
| 2.12-2.23 B | local | 61 | 1.328 | 1.072-1.482 |
| 2.50-2.85 B | cloud | 1,302 | 1.249 | 1.076-1.371 |

The local and cloud phases train on different data (§5.1), so a level change across the hand-off is
not by itself evidence of a change in model quality.

### 7.2 Held-out bits per byte

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="media/validation_bpb_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="media/validation_bpb_light.svg">
  <img alt="Held-out bits per byte against tokens trained, local slice in one colour and cloud slice in another. The local slice falls from 1.70 at 0.08 billion tokens to 0.725 at 2.21 billion with one outlier near 1.01; the cloud slice ranges between 0.70 and 0.94 from 2.28 to 2.80 billion tokens, with a spike to 0.836 at 2.75 billion and a latest value of 0.733." src="media/validation_bpb_light.svg" width="880">
</picture>

Table view: [validation_bpb.csv](media/validation_bpb.csv) (25 local and 11 cloud rows; the step-0 evaluation is not in the table).

| Slice | Tokens | Step label | val_loss (nats) | val_bpb |
|---|---:|---:|---:|---:|
| local | 0 | 0 | 10.7876 | 4.92 |
| local | 0.08 B | 500 | | 1.696 |
| local | 1.93 B | 11,000 | 1.5398 | 0.7025 |
| local | 2.03 B | 11,500 | 1.5902 | 0.7255 |
| local | 2.12 B | 12,000 | 2.2217 | 1.0136 (outlier) |
| local | 2.21 B | 12,500 | 1.5881 | 0.7246 (hand-off eval) |
| cloud | 2.28 B | 12,800 | 1.6411 | 0.77095 |
| cloud | 2.33 B | 13,000 | 1.9987 | 0.93894 (spike) |
| cloud | 2.59 B | 14,000 | 1.4878 | 0.69893 |
| cloud | 2.64 B | 14,200 | 1.508 | 0.70846 |
| cloud | 2.70 B | 14,400 | 1.6051 | 0.75405 |
| cloud | 2.75 B | 14,600 | 1.7797 | 0.83607 (spike) |
| cloud | 2.80 B | 14,800 | 1.5598 | 0.73279 (latest in the chart data) |

Reading (inferred): on the local slice val_bpb fell by a factor of about 2.3 between 0.08 B and 2.2 B
tokens and was still drifting down slowly in the stable phase. On the cloud slice the eleven values so
far (0.70-0.94) show no clear trend beyond the noise band. The learning-rate decay, which typically produces a further
drop, has not begun.

> **In plain words.** Both curves go down quickly at first and then flatten, which is the normal shape
> for language-model training. The cloud scores bounce around within a band; eleven points over about
> 0.5 billion tokens are too few, and too noisy, to say whether they are still improving.

---

## 8. Weight-space findings

Source: the 29 Neural Map snapshots in `$ORRERY_RUN_DIR/neural_map/snapshots/`, summarised in
[layer_dynamics.csv](media/layer_dynamics.csv) by `orrery-zero/ops/readme_media/make_charts.py` (28
columns: the local `pt_step_0012600` state duplicates the step-12,600 hand-off export and is dropped).

**Token labels of the two cloud snapshots.** They were pulled before a 2026-12-10 fix and carry token
counts from the remote pointer, which ran ahead of the weights. `hf_step_0013426` is labelled
2,457,731,072 tokens ("2.46 B") but its weights are cloud step 826, i.e. 2,440,691,712 tokens (≈2.44 B);
`hf_step_0012742` is labelled 2.31 B but is cloud step 142, i.e. 2,261,385,216 tokens (≈2.26 B). The
tables below keep the labels, marked "2.46 B\*", because the CSV and the viewer use them (ledger:
"Known issues" in [orrery-zero/ops/README.md](../orrery-zero/ops/README.md)). Statistic definitions are in
[VIEWERS.md §2.5](VIEWERS.md#25-what-the-numbers-mean).

**Caveat that applies to this whole section:** these are statistics of the weights, computed without
running the model on any input. They describe how parameters are shaped, not what the model does with a
prompt. A behavioural claim needs activation measurements on real inputs.

### 8.1 No sign of dead or frozen units

At the latest snapshot (2.46 B\*). Its plasticity Δ is measured against its delta-baseline snapshot,
the one that was newest when it was extracted: the 2.224 B hand-off export (+234 M tokens by label,
≈+217 M by cloud step). Each snapshot records its own baseline (`delta_baseline_id`).

- 0 of 112,640 MLP neurons have energy below 25 % of their layer's median ("dead" heuristic), and 0 %
  have relative change $|\Delta| < 10^{-4}$ against that baseline ("frozen" heuristic).
- Mean neuron energy per layer is 4.3-6.1; from L3 upward the 1st and 99th percentiles lie within about
  ±20 % of the mean.
- Gate/up cosine has mean $|\bar c| \le 0.006$ in every layer: gate and up rows are not redundant copies.
- Relative plasticity (Δ, against the same 2.224 B baseline) is similar in all layers (0.19-0.22),
  consistent with Muon's orthogonalised updates spreading change evenly (an interpretation).
- Mean neuron energy rose from 2.06 (0.12 B tokens) to 5.76 (2.46 B\*), flattening after ~1.5 B; the mean
  final-RMSNorm gain fell from 0.858 to 0.446.
- No discontinuity appears in any per-layer statistic at the local-to-cloud hand-off (2.224 B tokens).

### 8.2 Trend 1: query-head effective rank is narrowing in L11-L14

Effective rank of each query head's $W_Q$ slice (participation ratio, maximum 128), averaged over the
16 heads of a layer:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="media/qhead_rank_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="media/qhead_rank_light.svg">
  <img alt="Heat map of mean query-head effective rank by layer (rows) and snapshot (columns, 28). Layer 0 stays near 115 to 119 and layers 3 to 10 near 95 to 112; layers 11 to 14 darken steadily, layer 13 most, to a mean of about 58 at the latest snapshot; layers 15 to 19 and layers 1 and 2 decline more moderately." src="media/qhead_rank_light.svg" width="880">
</picture>

Table view: [layer_dynamics.csv](media/layer_dynamics.csv) (column `mean_q_head_effective_rank`).

| Tokens | L10 | L11 | L12 | L13 | L14 | Narrowest single head |
|---|---:|---:|---:|---:|---:|---|
| 0.12 B | 108.7 | 109.1 | 109.2 | 110.3 | 110.2 | 91.3 (L2) |
| 0.99 B | 110.9 | 102.4 | 97.5 | 85.6 | 104.5 | 57.5 (L2) |
| 1.54 B | 109.0 | 92.5 | 86.2 | 68.0 | 92.9 | 53.1 (L13) |
| 2.03 B | 106.8 | 85.6 | 79.4 | 61.6 | 85.9 | 47.1 (L13) |
| 2.46 B\* | 104.9 | 81.6 | 75.3 | 58.0 | 81.8 | 43.7 (L13, head 15) |

\* Labelled 2.46 B; weights at ≈2.44 B (see above).

Other layers, first snapshot → latest (2.46 B\*), from [layer_dynamics.csv](media/layer_dynamics.csv):
L0 stays at ≈115-119; L1 108.0 → 82.7 and L2 102.5 → 88.0 (both fell early); L3-L10 stay at
≈95-112; L15 110.2 → 89.9, L16 111.2 → 91.1, L17 111.9 → 95.6, L18 112.0 → 100.5, L19 112.1 → 100.6.
The narrowing is therefore strongest in L11-L14 but also present, more weakly, in L15-L19. In L13 it
has recently proceeded at about 1 rank unit per 100 M tokens (68.0 at 1.54 B, 58.0 at 2.46 B\*) and has
not plateaued. Interpretation (hedged): narrowing is partly expected specialisation; the weights
alone cannot show whether these heads are becoming positional or "attention-sink" heads. That requires
an activation probe on real prompts.

### 8.3 Trend 2: value-residual $\lambda$ has gone negative in upper layers

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="media/value_lambda_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="media/value_lambda_light.svg">
  <img alt="Heat map of the value-residual mixing weight lambda by layer (rows 1 to 19) and snapshot (columns, 28), on a diverging scale from minus 2 to plus 1. Layers 4 to 11 sit near plus 0.81 to 0.96; layer 13 and layers 15 to 19 turn increasingly negative over training, reaching about minus 0.83 to minus 1.76." src="media/value_lambda_light.svg" width="880">
</picture>

Table view: [layer_dynamics.csv](media/layer_dynamics.csv) (column `value_lambda`). The table below
shows $1 - \lambda$, the weight on layer 0's values ("value_resid_gain" in the extractor); $\lambda$
starts at 0.5 everywhere, i.e. $1 - \lambda = 0.5$.

| Tokens | L12 | L13 | L15 | L17 | L19 |
|---|---:|---:|---:|---:|---:|
| 0.12 B | 0.83 | 0.88 | 0.92 | 0.98 | 0.93 |
| 0.99 B | 0.72 | 1.17 | 1.06 | 2.12 | 1.85 |
| 2.03 B | 0.68 | 1.78 | 1.71 | 2.69 | 2.54 |
| 2.46 B\* | 0.67 | 1.83 | 1.81 | 2.74 | 2.63 |

Latest (2.46 B\*) $1 - \lambda$ for every layer: L1 0.358, L2 0.358, L3 0.385, L4 0.186, L5 0.169, L6 0.096,
L7 0.156, L8 0.126, L9 0.073, L10 0.043, L11 0.149, L12 0.667, L13 1.834, L14 0.802, L15 1.808,
L16 2.261, L17 2.740, L18 2.764, L19 2.631.

So layers L4-L11 rely mostly on their own values ($\lambda \approx 0.81$-$0.96$), while L13 and
L15-L19 have $\lambda \approx -0.83$ to $-1.76$: they add about 1.8-2.8 times layer 0's values and
subtract a fraction of their own. The growth is flattening (L17: 2.12 at 1 B tokens, 2.74 at 2.46 B\*).
Loss keeps improving, so this is not by itself an instability. Whether to bound $\lambda$ (clamp or
sigmoid) in a future run is a design choice, not a defect established here.

> **In plain words.** Looking only at the stored numbers: no part of the network has gone dead or stopped
> learning. Two slow trends stand out. In layers 11-14 some attention heads are using fewer independent
> directions over time (they may be specialising, but the weights alone cannot say at what). And the
> upper layers have learned to lean heavily on the first layer's content by turning their mixing dial
> below zero. Neither trend has hurt the loss so far.

---

## 9. Qualitative sample behaviour

A 12-prompt suite was run on 2026-12-10 on the hand-off export `1b-stage-2.25B-relay` (step 12,600,
2.224 B tokens) on the CPU, with the faithful PyTorch model including the value residual: 10 prompts
with greedy decoding and 2 sampled at temperature 0.6, at most 96 new tokens each. The full transcript
is [prompt_suite_2.25B.json](media/prompt_suite_2.25B.json). Observations (no scores):

- **Form.** Completions stay in the prompt's language and are well indented and formatted (Python,
  Rust, C++, Bash, JavaScript, SQL, JSON). The JSON continuation (`package.json`-style fields) is
  plausible as written.
- **Correctness.** Every algorithmic completion is wrong: `fibonacci` (greedy and sampled), `is_prime`
  (returns `n % 2 == 0`), `Stack.pop`, `binary_search` (a linear scan returning `usize` where
  `Option<usize>` is declared) and `clamp`.
- **Repetition.** All 10 greedy completions run to the 96-token limit. Six of them repeat: a growing
  chain of terms (`fibonacci`), copies of the whole function (`is_prime_2`, `binary_search2`, `clamp`),
  a column list (`telephone2` … `telephone8` in SQL), and a repeated line (`await wait(500);`).
- **Sampling.** Of the two sampled completions, the `fibonacci` one ended with `<eos>` after 15 tokens;
  the single-character prompt `2` repeated a pattern (`3x3x3, …`) to the token limit.
- **English.** The one English prompt ("The quick brown fox") was continued as JavaScript test code.

These are 12 samples, not a measurement.

This is a **pre-training checkpoint, not an instruction-tuned assistant**. Coding quality (for example
pass rates on held-out programming tasks) has **not been measured** for `zero-core-1b-gqa`; none of the
coding results in [EVALUATION.md](../EVALUATION.md) apply to it.

> **In plain words.** The model already writes code that looks like code in the right language, but in
> these samples it never did the right thing, and with the simplest decoding it tends to repeat itself. It has not yet been taught to follow instructions or hold a conversation; that comes in later
> stages.

---

## 10. Limitations

- **Single run, single seed, in progress.** No repeat runs; every number is from one trajectory and will
  change.
- **Two non-comparable validation slices** (§6.3), and noisy single evaluations (§6.4).
- **Data differs between phases.** The cloud relay trains on a 2.43 B-token staged family rather than
  the 5.05 B-token local corpus; the effect on the final model is not measured.
- **Schedule reconciliation is open.** The cloud relay runs a flat schedule with a 6 B horizon; the
  15 B decay plan applies to the local configuration (§3.1).
- **No capability measurements** for this model yet (§9).
- **Weight statistics are not behaviour** (§8).
- **Hardware and throughput figures for the local machines** come from launcher-script headers and the
  playbook, not from measurements repeated for this document.
- **Untrained control tokens.** Chat/tool/think token embeddings receive essentially no training signal
  in Stage 1.

---

## 11. After Stage 1 (planned, not executed)

Everything in this section is **planned**. The scripts are dry runs kept in the run directory (not in
the repository); USD 0 has been spent on them.

Amendments approved by the owner on 2026-12-12 (UTC) are marked **(approved 2026-12-12)**. The stage ids (3A to 3F) are
unchanged; only the **order** of 3B and 3C changed, and 3A-2 is new. Run order: 1, 2, gate, 2.5, 3A, 3A-2, 3C, 3B,
3D, 3E, 3F. The Stage 2 row is the **pre-gate draft**: the mix is not settled and the working copy is
[STAGE2_PLAN.md §3](STAGE2_PLAN.md#3-data-mix).

| Stage | Plan | Gate |
|---|---|---|
| 1 (current) | 15.0 B tokens (12.75 B pre-decay), sequence 2,048, local 2-GPU DiLoCo + cloud relay | Stage 1 gate baseline (per-language val bpb, quick suite), set at the first gate |
| 2: 4K anneal | **Fork point chosen by measurement (approved 2026-12-12):** not whichever checkpoint lands at 12.75 B. Val bpb moves about 0.04 on the 28,750 → 29,000 pair (0.661 to 0.703, both eval steps of the 250-step cadence) with no settings change; larger spikes (up to about 0.29) occur elsewhere, see [§6.4](#64-noise). The jump is associated with a hex-escape resource blob in the training stream ([§6.4.1](#641-why-stage-1-val-swings-measured-2026-12-12-utc)), so the last 3 to 4 saved checkpoints before 12.75 B are scored on the quick suite and on per-language val, and Stage 2 forks from the best one or from their weight average ([STAGE2_PLAN.md §5](STAGE2_PLAN.md#5-checkpoint-weight-averaging)), whichever scores better. The planned total is then about 12.75 B + ~5.5 B ≈ 18.25 B tokens; the Stage 1 decay to 15 B is not on this path. HF Jobs `rtx-pro-6000`, USD 100 cap (~36.4 h, ~5.5 B tokens est.); recipe `d1-stage2-4k` (`TRAIN_RECIPES` in `orrery_cloud_train.py`): sequence 4,096, RoPE $\theta$ 50,000, re-initialised control rows, Muon lr $6 \times 10^{-4}$, AdamW lr $3 \times 10^{-4}$, warmup 100. **Mix (pre-gate draft, not settled):** `pretrain_v4_fim` 0.32, `opencode_instruct` 0.26, `tool_chat_test` 0.16, `repo_4k_fim` 0.14, `math_prose_anneal` 0.12 (3.89 B unique tokens; 24 decontamination suites), which are the weights of the five built families only. Weights are **pending** for the `fresh_code` family and for the assembly and compiled source-to-assembly families, and the final weights are set after the gates report real token counts; see [STAGE2_PLAN.md §3](STAGE2_PLAN.md#3-data-mix) | Stage 2 gate (new, approved 2026-12-12) |
| 2.5: 8K tail (standard) | **Standard, no longer optional (approved 2026-12-12)**; runs after Stage 2 passes its gate, at about 0.5 B tokens, because repo-level code needs long context. `d1-stage2-8k-tail`: sequence 8,192, RoPE $\theta$ 150,000, gradient checkpointing, Muon lr $2 \times 10^{-4}$, AdamW lr $10^{-4}$, warmup 50, ~500 M tokens, cosine (`TRAIN_RECIPES` in `orrery_cloud_train.py`) | Stage 2.5 gate |
| 3A: SFT polish | local, sequence 4,096, ~120 M tokens | Stage 3A gate |
| 3A-2: multi-agent and tool use (planned, approved 2026-12-12) | New. Trains after 3A SFT. Teaches a delegate (sub-agent) tool call, parallel tool calls and batched workers. Data and size are to be decided | Stage 3A-2 gate |
| 3C: RFT consolidation (now before 3B, approved 2026-12-12) | `orrery-zero/factory/stage3c_rft_consolidate.py`; only samples that pass execution gates (exit 0, ≥ 1 test executed, 0 failed, non-empty change, no secrets, decontaminated) and the task-pinned anti-reward-hacking gates (harness contract below). Its samples feed 3B | Stage 3C gate |
| 3B: preference tuning (DPO, now after 3C, approved 2026-12-12) | `orrery/posttrain_preferences.py`, 400 steps, lr $5 \times 10^{-6}$, $\beta = 0.1$. Pairs are mined from 3C's samples (a passing fix against a failing fix for the same task) by `orrery-zero/factory/stage3c_to_dpo_pairs.py`. The existing 3,083 train / 162 validation static pairs become a fallback or supplement | Stage 3B gate |
| 3D: MTP draft head | `orrery-zero/ladder/train_mtp_head_posthoc.py`, frozen trunk (SHA-256-verified), 25 M tokens | Stage 3D gate |
| 3E: quantisation gate | llama-imatrix calibration, Q8_0 / Q6_K / Q4_K_M, `orrery-zero/eval/quant_release_gate.py` | its own release gate |
| 3F: experimental | `UpdateAwareDeltaCell` CPU verification ([UPDATE-AWARE-REASONING.md](UPDATE-AWARE-REASONING.md)) | none (experiment) |
| Experiment after Stage 2: KV-card memory (planned, approved 2026-12-12) | KV-cache document cards against retrieval-augmented generation (RAG) on the 1B model. Listed next to 3F; not a stage and not on the critical path | none (experiment) |

### 11.1 Stage gates (approved 2026-12-12)

Each stage ends with a fixed benchmark set and a pass bar, checked by `orrery-zero/eval/stage_gate.py` (merged to
`main`). **The next stage, and any cloud spend on it, starts
only after a pass.**

- **Inputs:** the quick suite (HumanEval+, MBPP+, MultiPL-E C++, bash, PowerShell, C#), gold-answer bpb, and val bpb per
  language.
- **Pass rule:** no language's val bpb is worse than the previous stage's gate by more than a tolerance, and the suite
  total is not lower. The tolerances are **to be fixed at the first gate**.
- **Clean val (measured need 2026-12-12):** the regression measure is val bpb on a **clean** val that excludes
  documents with more than 30 % `\x`-escape tokens ([§6.4.1](#641-why-stage-1-val-swings-measured-2026-12-12-utc)); the raw figure is still
  reported. `eval_val_by_lang.py` implements this filter with `--hex-threshold` (default 0.30).
- **Per-language val:** `orrery/eval_val_by_lang.py` (offline, merged to `main`) reports val bpb per language as well as
  overall. It is used for fork-checkpoint selection, for the gates and for Stage 2 against Stage 1 comparisons.
- **Benchmark baseline.** PR #2 (4188a30) fixed the C#/PowerShell toolchain path. The `qb1212c` smoke at the
  1.00B-labelled checkpoint ran 10 C# and 10 PowerShell model samples with zero infrastructure errors or toolchain
  skips. Both scored 0/10. PowerShell's reference and negative controls passed; C# has negative controls only, so its
  controls remain `partial` and its suite remains `valid: false`. The gate still needs a fresh comparable baseline
  and a policy for partial controls. Earlier infrastructure-invalid scores remain unusable.
  See [evaluation evidence](EVALUATION.md#verified-managed-runtime-smoke).

> **In plain words.** A gate is a test the model must pass before we move on and spend money on the next stage. It
> compares the new model with the previous stage, language by language, so a gain in one language cannot hide a loss in
> another.

**3C -> 3B pairs.** Run 3C with `--gate-records-out PATH` to keep every sample (passing and failing) with its gate status, then `orrery-zero/factory/stage3c_to_dpo_pairs.py --records PATH --eval-path ... --out-train ... --out-val ...` mines per-task pairs: chosen passes every 3C gate (re-run, not trusted), rejected failed on substance only (tests ran and failed, non-editable or test-file edit, altered pinned tests with positive evidence; infrastructure failures are excluded by the rules in `REJECTION_TABLE` and `_INFRA_RE` in the script). Pairs never cross tasks, are capped per task (`--max-pairs-per-task`, default 4), decontaminated with 3C's predicate, split into train/val by connected components of task and normalised prompt (so val is task- and prompt-disjoint), static rows get the same leak, marker and decontamination checks, and can be merged with the static pairs (`--static-train/--static-val`, `--static-weight` or `--static-max`). `posttrain_preferences.read_preferences` by default keeps only the first pair per prompt, so train this output with `posttrain_preferences --max-pairs-per-prompt` equal to the builder's `--max-pairs-per-task` (default 1 keeps one pair per prompt); the stats report `loader_unique_prompts_*` and `loader_effective_pairs_*`.

**Stage 3C harness contract (anti reward hacking).** The Stage 3A harness, never the model, supplies `task_test_command`, `task_test_files` ({path: sha256}), `task_editable_paths` (the allowlist of files a repair may touch), optionally `task_test_sources` ({path: text} of the pinned tests, enabling the per-file weak-assertion check), and `repaired_files_after` ({path: content} of every file the repair changed after the test run, `""` for files that no longer exist). It is required for plain-code repairs too, where its keys must be exactly the one allowlisted path; for diffs its keys must equal the parsed touched set exactly (case-sensitive, after normalisation), so any mismatch, including a prefix ambiguity such as `o/src/f.py`, is `post_apply_sources_mismatch`. The harness must build `repaired_files_after` from a whole-tree snapshot diff taken before applying the repair and again after the test run, and must never derive it from its own parse of the model's text. A plain-code repair needs `task_editable_paths` to hold exactly one file, which must itself clear the test/config denylist. `exit_code`, `tests_executed` and `tests_failed` must be exact JSON integers (strings, floats and booleans are `bad_spec_types`); a malformed JSONL line is rejected as `malformed_episode_line:<n>` without aborting the batch. Allowlist and pinned membership are case-sensitive; the denylist is case-folded. Diff-like text with indented markers is `unparseable_patch`, which also over-rejects YAML or markdown inside Python strings (fails closed). The harness also measures `verification.test_files_after` after the repaired attempt ran. Files are hashed as raw bytes on disk (lowercase hex SHA-256; anything else is rejected). The gate re-runs nothing. A repair is either plain code, which targets exactly the one allowlisted file the task names, or a fully well-formed unified/git, context or `*** Begin Patch` diff; text with diff markers that does not fully parse is `unparseable_patch`. Diffs may touch only allowlisted paths, and never test files or runner/config files (`pytest.ini`, `pyproject.toml`, `conftest*.py`, `package.json`, `Makefile`, ...) even if allowlisted. Episodes without the spec are rejected as `missing_task_test_spec`. The ledger stores the hashes and receipts for audit and is never training input; training rows and DPO pairs carry none of these fields.

The Stage 2/3 runbook is kept in the run directory, not in the repository. The repository copy of the Stage 2 plan (mix, schedule, gates, open items) is [STAGE2_PLAN.md](STAGE2_PLAN.md).

> **In plain words.** After this first, longest phase, the plan is a shorter phase on longer files and
> on instruction-style data, then several small "finishing" phases that teach conversation and tool use,
> keep only the answers that pass tests, prefer better answers, and package the model in smaller file formats.
> Each phase must pass a gate before the next one starts. None of these has been run yet.

---

## 12. Reproducing and checking

- Trainer help: `python -m orrery.train_lm --help`; the full flag reference is
  [orrery/README.md](../orrery/README.md).
- Measured throughput ladder and copy-paste recipes (single GPU, AMD worker, two-GPU DiLoCo, ZeroGPU,
  HF Jobs): [SPEEDUP-AND-HF-PLAYBOOK.md](SPEEDUP-AND-HF-PLAYBOOK.md).
- A single-GPU fallback recipe exists at
  [orrery-zero/train/RECIPE-1B-SINGLE-GPU.md](../orrery-zero/train/RECIPE-1B-SINGLE-GPU.md). It predates
  the live recipe (no FP8, SR-bf16, Turbo-4 or DiLoCo) and is kept as a historical reference.
- Per-family SFT overfitting control (`--family-overfit-patience`, wrap caps, best weights-only export) is documented in [FAMILY_OVERFIT.md](FAMILY_OVERFIT.md). Default is off.
- CPU test suite: `python -m pytest -q orrery/tests tests` after `pip install -r requirements-test.txt`;
  set `CUDA_VISIBLE_DEVICES=-1` and `HIP_VISIBLE_DEVICES=-1` to keep GPUs untouched.
- Earlier research notes ([docs/research/](research/README.md)) are a historical snapshot that predates
  this model, the value residual, intra-document masking, FP8/SR-bf16, DiLoCo v2.1 and the relay.
