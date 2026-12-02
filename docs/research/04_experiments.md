# 04 — Experimental programme: E0–E3, gate run, main run

Status: living document. Results are as measured on 2026-11-28; each row names the run directory under
`astra_wt/exp_runs/` that holds its `args.txt`, `log.txt`, `metrics.jsonl` and `gpu.csv`. Every derived
number below was recomputed from those files (or from `astra_wt/profile_runs/`); the source artefact is named
next to it. Times are CST (UTC−6); `metrics.jsonl` stamps are UTC.

## 1. Purpose

Before committing ~2.5 GPU-days to the main pre-training run of the `1b-core` preset (213,953,536 parameters,
vocab 32,768), a short sequence of controlled experiments fixes the choices whose effect is large relative to
their cost to test: attention kernel, numeric format, optimiser and learning rate, depth/width at fixed
parameter count, and two stabilisers. Each experiment changes one factor against a shared baseline and is
compared with the loss difference seen between the two seeds of E0 (a single pair, n=1; see §3).

```mermaid
flowchart LR
  E0["E0: kernel + precision<br/>100M tok/arm<br/>4 arms"] --> E1["E1: optimiser x LR<br/>200M tok/arm<br/>6 arms"]
  E1 --> E2["E2: depth vs width<br/>(matched non-emb params)<br/>2 arms + E1 winner"]
  E1 --> E3["E3: stabilisers<br/>residual init, softcap<br/>2 arms + E1 winner"]
  E2 --> G["1B-token gate run<br/>(FP8 candidate)"]
  E3 --> G
  G --> M["Main run: 1b-core<br/>~9.77B tokens"]
  M --> GR["Growth to 1b preset<br/>(grow_model.py)"]
```

## 2. Shared protocol

| Item | Value |
|---|---|
| Model | `--preset 1b-core` (16 GQA layers, d=1024, 16 q-heads / 4 kv-heads, head_dim 64, SwiGLU ff 2816, tied embeddings, logit softcap 30, scaled residual init) |
| Data | `shards_v1` (FineWeb-Edu sample/10BT tokenised with `tok32k_v1`), document-disjoint train/val, `--verify-data cached` |
| Batch | `--batch-size 16 --grad-accum 2 --seq-len 1024` → 32,768 tokens/optimizer step |
| Schedule | WSD (warmup → constant → linear decay over the final 15 % to 0) |
| Evaluation | `--val-tokens 1048576` (64 batches) every 1000 steps and at the end |
| Code | Frozen detached worktrees: `orrery-exp` @ `0af5591d` (E0), `orrery-exp2` @ `91a7421f` (E1+). Code edits on the development branch cannot reach a running arm. |
| Launcher | `exp_runs/run_arm.sh` / `run_arm2.sh`: `--compile --new-run --skip-samples --metrics-jsonl --save-state-every 0`; samples `nvidia-smi` into `gpu.csv` every 5 s; deletes model weights > 50 MB after the run; writes `DONE` only on exit 0; skips arms already `DONE`. |
| Hardware | One RTX 5070 Ti 16 GB (Blackwell, sm_120; `nvidia-smi` reports 16,303 MiB), Windows 11, driver 610.88 (from `nvidia-smi --query-gpu=driver_version`, queried 2026-11-28), PyTorch 2.14.1+cu130, cuDNN 9.24.0 (`torch.backends.cudnn.version()` = 92400), TorchAO 0.18.0, Python 3.12.10 |

**Throughput metrics.** The tok/s printed in `log.txt` (`orrery/train_lm.py:2506`) is a *cumulative session
average* (tokens since session start ÷ train seconds, which includes compile and warm-up), not an interval
rate. Two quantities are therefore reported separately:

* **steady tok/s**: for every pair of consecutive `train` events in `metrics.jsonl` (one every 25 steps; 124
  events, 123 intervals per E0 arm) the interval rate is Δ`tokens` ÷ Δ`train_seconds`; the first 8 intervals
  (compile and warm-up; 143.6–207.3 s of train time) are skipped and the **median** of the remaining 115 is
  reported. `train_seconds` excludes evaluation time (an `eval` event carries the same `train_seconds` as the
  preceding `train` event).
* **session-average tok/s**: the `tokens_per_sec` of the last `train` event (the figure `train_lm.py` prints).

"Train seconds" is the last `train_seconds`; "wall" is the `run_end` minus `run_start` time stamps in
`metrics.jsonl` (it excludes interpreter start, data verification and the initial validation, which took
12–27 s in the logs checked, and includes all evaluations and the final export).

Decision rule: a difference in final validation loss no larger than the difference between the two E0 seeds
is treated as no detectable difference (that difference is one draw, not an estimated variance); ties are
broken by throughput, then by inference simplicity.

## 3. E0 — attention kernel and numeric format (complete)

Arms: 100M tokens each (3,052 optimizer steps), AdamW at default LR 6e-4, warmup 150.

| Arm (`exp_runs/…`) | Attention | Precision | Seed | val@1000 | val@2000 | val@3000 | **final val** (3052) | steady tok/s | session-avg tok/s | train seconds (excl. eval) | wall (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `e0_auto_s1` | auto (PyTorch choice) | bf16 | 1 | 4.7873 | 4.2821 | 3.9094 | **3.9000** | 42,845 | 42,188 | 2,370.5 | 2,422 |
| `e0_cudnn_s1` | cuDNN SDPA | bf16 | 1 | 4.7660 | 4.2839 | 3.9029 | **3.8938** | 45,740 † | 43,992 † | 2,273.3 | 2,321 |
| `e0_cudnn_s2` | cuDNN SDPA | bf16 | 2 | 4.8367 | 4.2784 | 3.8974 | **3.8881** | 45,919 | 45,719 | 2,187.4 | 2,228 |
| `e0_cudnn_fp8_s1` | cuDNN SDPA | FP8 (TorchAO) | 1 | 4.7594 | 4.2804 | 3.9070 | **3.8982** | 57,488 | 55,979 | 1,786.5 | 1,823 |

Source: each arm's `metrics.jsonl` (`eval`, `train`, `run_start`, `run_end` events). Wall minus train seconds
is 37–52 s per arm.

† `e0_cudnn_s1` overlapped with CPU-side test lanes that were launched with `CUDA_VISIBLE_DEVICES=""` and so
reached the GPU (`06_pitfalls.md` §P-01; the overlap itself is from the operator's record, not from an
artefact). Its loss is unaffected. Re-assessed against the per-interval data: the steady median (45,740) is
within 0.4 % of the clean seed-2 arm (45,919), so the contamination was brief. Of the 115 intervals counted in
the median, 7 fall below 44,000 tok/s (intervals ending at steps 275, 425, 1325, 1425, 1525, 1675, 2125), the
worst being 28,454 at step 1425 (13:59 CST) and 40,355 at step 1525 (14:01 CST). The arm's total train time
exceeds `tokens ÷ median rate` by 86.9 s (3.8 %), against 9.5 s (0.4 %) for seed 2, 36.4 s for `e0_auto_s1`
and 46.9 s for the FP8 arm. The effect shows in the session-average column (43,992 vs 45,719) and barely in
the median, which is why the median is the figure used; `e0_cudnn_s1` is kept as a second cuDNN throughput
sample.

Findings:

1. **Loss difference between seeds (n=1).** Same configuration, seeds 1 vs 2: |3.8938 − 3.8881| =
   **0.0057** final val loss. This is a single seed pair, so it is one observation of the seed effect, not a
   variance estimate; differences of about 0.006 at 100M tokens cannot be resolved with one seed per arm. The
   seeds also differ by 0.0707 at step 1000 (4.7660 vs 4.8367), so the early curve is noisier than the final
   value suggests.
2. **cuDNN vs auto.** Same seed: 3.8938 vs 3.9000 (Δ 0.0062, the same size as the seed pair difference): no
   difference detectable at n=1. Steady throughput 45,740 (seed 1) and 45,919 (seed 2) vs 42,845 for auto:
   **+6.8 % and +7.2 %**. On the session-average column the same comparison reads +4.3 % / +8.4 %, which mixes
   in compile time and the contamination and is not used. Independent estimates of the gain are in §5
   (kernel-share arithmetic +5.7 %; `attn_auto`/`attn_cudnn` probe runs +6.9 % median, +8.0 % aggregate).
   Decision: cuDNN attention is the default for all later experiments.
3. **FP8 vs bf16.** Same seed: 3.8982 vs 3.8938 (Δ **+0.0044**, smaller than the seed pair difference; no
   difference detectable at n=1). Steady throughput 57,488 vs 45,919 (seed-2 bf16): **+25.2 %** (+25.7 %
   against the seed-1 bf16 arm); on session averages +22.4 %. Train seconds fall from 2,187.4 to 1,786.5
   (−18.3 %). Peak whole-GPU memory in `gpu.csv` was 12,141 MiB for the FP8 arm vs 14,706 MiB for
   `e0_cudnn_s2`. A second FP8 data point from the profile sweep (§5): `fp8_b8a4` 50,412 vs `base_adamw`
   41,478 tok/s (+21.5 %; different batch layout, and `base_adamw` was partly contended, see §5). Decision:
   FP8 is the candidate for the gate run; it is not used in E1–E3 so that those comparisons stay single-factor
   in bf16.

## 4. E1 — optimiser × learning rate (complete as of 2026-11-29; the status tables below are the 17:30 CST 2026-11-28 snapshot)

Final E1 results, the winner (Muon 2e-3) and the E0/E1 recomputation are in [11_e0_e1_results.md](11_e0_e1_results.md).

200M tokens/arm (6,104 steps; WSD decay begins at step ≈ 5,188 = 85 %), warmup 300, cuDNN attention, bf16,
seed 1. Defaults for reference: AdamW LR 6e-4; Muon LR 4e-3 (Moonlight-style 0.2·√max(fan_in, fan_out) RMS
matching), weight decay 0.05. Queue order and arguments: `exp_runs/e1_queue.sh`.

| Arm | Optimiser | LR | Status (as of 17:30 CST) |
|---|---|---|---|
| `e1_adamw_1.2e-3` | AdamW | 1.2e-3 | **done** (`DONE` present) |
| `e1_muon_4e-3` | Muon (+AdamW for embeddings/norms) | 4e-3 | **running**: started 17:19 CST, last log line step 750/6104, session average 37,723 tok/s, first eval (step 1000) not yet reached |
| `e1_adamw_6e-4` | AdamW | 6e-4 | queued |
| `e1_muon_8e-3` | Muon | 8e-3 | queued |
| `e1_adamw_2.4e-3` | AdamW | 2.4e-3 | queued |
| `e1_muon_2e-3` | Muon | 2e-3 | queued |

The order interleaves optimisers so that a partial queue still gives both a coarse AdamW and a Muon
comparison.

Completed arm (`exp_runs/e1_adamw_1.2e-3/metrics.jsonl`):

| Arm | val@1000 | val@2000 | val@3000 | val@4000 | val@5000 | val@6000 | **final val** (6104) | steady tok/s | session-avg tok/s | train seconds (excl. eval) | wall (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `e1_adamw_1.2e-3` | 4.6823 | 4.2696 | 4.0546 | 3.9431 | 3.8622 | 3.6432 | **3.6331** | 42,358 | 42,152 | 4,745.1 | 4,825 |

The 200M-token value is not comparable with the E0 arms (100M tokens, LR 6e-4). The large step between 5000 and
6000 (−0.219) overlaps the decay phase of the WSD schedule (inferred from the schedule, not isolated by an
ablation). Steady throughput is 7.8 % below the clean E0 cuDNN arm (42,358 vs 45,919); the cause was not
established. Two facts from `gpu.csv` that may bear on it (inference only): this arm started with 1,694 MiB
already in use on the GPU (E0 arms and the aborted first attempt: 503–603 MiB), and its median whole-GPU
memory was 15,360 MiB vs 14,658 MiB for `e0_cudnn_s2`, i.e. other processes held about 0.7 GB more. The
running Muon arm's 37,723 session average is 10.5 % below this AdamW arm's 42,152 (the profile sweep, §5, shows
−8.1 % at b8 a4); it is not analysed further while the arm is running.

### First launch aborted

`failed_e1_adamw_1.2e-3_session_end/` is the first attempt at the AdamW 1.2e-3 arm (identical `args.txt`). It
did **not** stop because its process was killed: `metrics.jsonl` ends with an `abort` event at 15:48:15 CST,
step 1498 (49,086,464 tokens), about 18 minutes after the 15:30:16 CST `run_start`:

> `RuntimeError: cuDNN SDPA execution failed with error code ["CUDNN_BACKEND_API_FAILED"]: execute(handle, plan->get_raw_desc(), variant_pack_descriptor.get_ptr()) failed with message: err 2 out of memory != cudaSuccess :: cudaGetFuncBySymbol(&func, (void *)symbol) at: err != cudaSuccess, and code: CUDNN_STATUS_EXECUTION_FAILED_CUDART`

`log.txt` then shows three `CUDA warning: out of memory (function ~CUDAEvent)` lines, `Exception in pinned
allocator free(), rethrowing`, `Unhandled exception caught in c10/util/AbortHandler.h` and a native stack
dump, and `exit=127`, the trainer's return code as recorded by `run_arm2.sh` (`echo "exit=$RC"`; why the aborted process returned 127 was not investigated). Before the abort the arm
ran at a session average of 45,890 tok/s (step 1475). Whole-GPU memory from `gpu.csv` (card total
16,303 MiB): 510 MiB at launch, 14,667 MiB for most of the run, then 14,802 (15:46:22), 14,941 (15:47:22),
14,883 (15:48:02), 15,117 (15:48:07) and 15,216 MiB (15:48:12, the last sample before the abort); after the abort 14,980 → 11,800
→ 723 MiB between 15:48:22 and 15:49:03. `gpu.csv` has no per-process breakdown, so growth in the trainer
itself cannot be separated from another process.

*Inference, not established by the artefacts:* at about the same time a desktop browser (Zen) froze the
workstation (operator's account). A second GPU tenant taking VRAM on a 16 GB card that the trainer already
fills to ~14.7k MiB (≈14.3 GiB) would produce exactly a CUDA out-of-memory error inside a cuDNN kernel launch
(`cudaGetFuncBySymbol` is the CUDA call that resolves a kernel function, which can need device memory for
lazily loaded code). The last sample (15,216 MiB) still leaves ~1.1 GB free, so a short spike between 5-second
samples, or allocator growth in the trainer, is not excluded. The agent session ended afterwards (operator's
account) and the queue did not continue to the next arm. `run_arm2.sh` always ends with `exit 0`, so a surviving
queue shell would have started `e1_muon_4e-3`; that it did not supports (but does not prove) the inference
that the queue died with the session. The queue log being empty (`e1_queue.log.failed1`, 0 bytes) carries no
information either way: the queue scripts print nothing while arms progress normally. See `06_pitfalls.md` P-14 (detached relaunch) and P-22 (cuDNN
failure under VRAM pressure). The queue was restarted as a detached process (relaunch `run_start` 21:57 UTC =
15:57 CST) and the partial arm was kept under the `failed_…` name.

## 5. Kernel profile and batch/sequence sweep (RTX 5070 Ti, 1b-core, bf16, AdamW)

**Code version.** The profile and sweep ran from a worktree `orrery-profile` (see `profile_runs/run.sh`) that
no longer exists; the commit it was at was not recorded, so these numbers cannot be tied to a commit.

`profile_runs/prof_adamw/summary.txt` (`all.sh`: `--compile --optimizer adamw --seq-len 1024 --batch-size 8
--grad-accum 4`, i.e. micro-batch 8, not the E0 layout of 16×2). The summary prints "profiler steps: 40", but
the 15,507 ms window divided by the listed ProfilerStep durations (764–781 ms) is 20 steps, and the 1,280
attention forward kernels equal 20 steps × 4 micro-batches × 16 layers (`PROF_ACTIVE=20`); "40" probably counts
both the CPU and GPU `ProfilerStep` annotations (inferred). The window is therefore 20 optimizer steps.

| Category | Share of summed kernel time | Share of wall |
|---|---|---|
| GEMM (CUTLASS bf16 tensor-op) | 63.8 % | 62.3 % |
| Attention (memory-efficient SDPA fwd+bwd) | 15.8 % (2,396.7 ms) | 15.5 % |
| Inductor-fused elementwise/norm/RoPE | 13.1 % | 12.8 % |
| Other elementwise / reduce / index | 4.9 % | 4.8 % |
| Optimiser (AdamW foreach) | 1.4 % | 1.4 % |
| CE / softmax / softcap | 0.9 % | 0.9 % |

GPU busy 97.6 % of wall (15,138.8 of 15,507.3 ms; idle 2.4 %; 7 gaps > 1 ms in the 20 profiled steps).

**Achieved FLOPs.** `profile_runs/analyze_runs.py:27` defines model FLOPs per token as
`6·N + 12·L·d·seq` = 6 × 213,953,536 + 12 × 16 × 1024 × 1024 = 1,485,047,808 (the attention term adds 15.7 %
over 6N alone). The "≈ 64 TFLOPS" is the `s1024_b16a2` run: 43,116 tok/s × 1,485,047,808 = 64.0 TFLOPS, which
`analyze_runs.py` reports as 72.8 % of its hard-coded 87.9 TFLOPS peak (the file also prints a second value,
175.8; the source of both peaks is not recorded in the file and is UNVERIFIED here). **Large GEMMs.**
`profile_runs/micro_out.txt` (random bf16 matrices, 50 timed iterations): 8192×1024×2816 96.4 TFLOPS,
8192×2816×1024 96.1, 8192×1024×1024 94.3, 8192×1024×32768 (LM head) 93.9, 16384×1024×2816 90.5; i.e.
90–96 TFLOPS, and the profile's dominant kernels are CUTLASS bf16 tensor-op GEMMs. Conclusion: the run is
GEMM-dominated with no material host stall; remaining levers are attention kernel choice and numeric format,
which E0 tested.

**Attention-kernel gain: sources.** (a) *Kernel-share arithmetic.* `micro_out.txt` times one attention
fwd+bwd at B=8, H=16, KV=4, S=1024, D=64 (causal, native GQA): default dispatch 2,089 µs, memory-efficient
2,087 µs, cuDNN 1,373 µs (cuDNN −34.3 % vs default). With attention at 15.8 % of summed kernel time, that
saves 0.158 × 0.343 = 5.4 % of step time, i.e. +5.7 % throughput (+5.6 % using the 15.5 % wall share). The
profile's own per-call average (2,396.7 ms ÷ 1,280 = 1.87 ms) is ~10 % below the micro-benchmark. (b) *Probe
runs* `profile_runs/attn_auto` and `attn_cudnn` (b8 a4, seq 1024, AdamW, compiled, seed 1337, 150 steps, logged
every 10 steps): the median per-interval rate after step 50 is 42,010 (auto) vs 44,888 (cuDNN), **+6.9 %**; the
aggregate over steps 50→150 is 41,743 vs 45,073, **+8.0 %**. (c) E0 steady throughput: +6.8 % / +7.2 % (§3).
The three sources span +5.7 % to +8.0 %; the E0 figures are the ones used elsewhere.

Batch/sequence sweep (`profile_runs/runs_summary.txt`, median of per-interval rates from step 50, 10-step log
interval; directory names as in `all.sh`):

| Dir | Config | tok/step | tok/s | peak alloc MiB | Note |
|---|---|---|---|---|---|
| `s1024_b16a2` | seq 1024, b16 a2 | 32,768 | 43,116 | 13,457 | E0 layout |
| `s1024_b12a3` | seq 1024, b12 a3 | 36,864 | 42,865 | 11,187 | |
| `base_adamw` | seq 1024, b8 a4 | 32,768 | 41,478 | 8,785 | partly contended ‡ |
| `s1024_b4a8` | seq 1024, b4 a8 | 32,768 | 39,961 | 6,392 | |
| `s2048_b4a8` | seq 2048, b4 **a4** (the name says a8; `all.sh` passes `--grad-accum 4` and the logged step 1 is 32,768 tokens) | 32,768 | 36,409 | 8,785 | |
| `base_muon` | Muon, b8 a4 | 32,768 | 38,102 | 7,721 | Newton–Schulz cost (inferred): −8.1 % vs `base_adamw` |
| `nocompile` | no `torch.compile`, b8 a4 | 32,768 | 28,998 | 12,227 | |
| `fp8_b8a4` | FP8, b8 a4 (launch line is not in `all.sh`) | 32,768 | 50,412 | 7,164 | +21.5 % vs `base_adamw` |

‡ `base_adamw` shows slow intervals after step 200 (12,047 tok/s at step 220; 20,480 at 270; 25,014 at 290),
GPU utilisation 84.5 % and whole-GPU memory up to 15,730 MiB against 8,982 MiB reserved: another process was
using the GPU. The median is robust to that, but the row is not a clean measurement.

Derived comparisons (all from the table):

* **`torch.compile`, like for like** (same b8 a4 layout): 41,478 (compiled `base_adamw`) vs 28,998
  (`nocompile`) = **+43.0 %**. (Comparing the b16 a2 compiled run with the b8 a4 eager run would give +49 % but
  mixes two factors.)
* **Sequence length 2048.** At equal micro-batch tokens (8,192; `s2048_b4a8` vs `base_adamw`): **−12.2 %**
  (36,409 vs 41,478). Against `s1024_b4a8` (same 32,768 tokens/step, but 4,096-token micro-batches and
  accumulation 8): **−8.9 %**. The two comparisons differ in micro-batch size, which itself moves throughput
  (`s1024_b4a8` is −3.7 % against `base_adamw`), so the cost of the longer context lies between about −9 %
  and −12 %. Each figure rests on one run and 5–10 intervals.

## 6. E2 — depth vs width at matched non-embedding parameters (designed, queued after E1)

Baseline is the E1 winner (same seed, data and tokens), so E2 adds only two arms. Head dimension is held at 64.
Parameter counts were computed by instantiating each configuration on the `meta` device with the code in
`orrery-exp2` (`_build_config_from_args` + `OrreryForCausalLM`):

| Arm | Layers | d_model | FFN | q / kv heads | non-embedding | embedding (tied) | total |
|---|---|---|---|---|---|---|---|
| baseline (E1 winner) | 16 | 1024 | 2816 | 16 / 4 | 180.40M | 33.55M | 213.95M |
| `e2_deep28_d768` | 28 | 768 | 2112 | 12 / 4 | 180.34M | 25.17M | 205.51M |
| `e2_wide12_d1280` | 12 | 1280 | 2880 | 20 / 4 | 179.94M | 41.94M | 221.88M |

Caveats: the LR is not re-tuned per width (no μP), which biases against the arm furthest from the baseline
width; throughput will also differ (narrow GEMMs are less efficient), so both loss-at-tokens and
loss-at-wall-clock are reported.

## 7. E3 — stabilisers (designed, queued after E1)

| Arm | Change vs baseline | Why it matters |
|---|---|---|
| `e3_init_uniform` | `--residual-init uniform` (o_proj / down_proj at initializer_range instead of depth-scaled) | Tests whether the GPT-2-style depth scaling introduced in the fixes branch helps at this depth |
| `e3_softcap0` | `--logit-softcap 0` | Softcap 0 is the native format for GGUF / Sonder-Inference; if loss is unchanged the exported model needs no special handling |

Launcher: `exp_runs/e23_queue.sh <optimizer args of the E1 winner>`.

## 8. Gate run and main run

Estimates from the measured E0 FP8 and bf16 steady rates (§3), as train seconds only: they exclude evaluation,
checkpointing and start-up. The upper end of each range divides by 0.9224, the ratio of the E1 arm's steady
rate to the clean E0 rate (42,358 ÷ 45,919), as a stand-in for the slowdown seen under E1 conditions.

| Run | Tokens | Purpose | Est. train time on 5070 Ti |
|---|---|---|---|
| Gate | 1B (30,518 steps) | Final configuration incl. FP8; checks loss agreement with bf16 at 10× the E0 horizon, checkpoint/resume, eval cadence | FP8: 17,395 s = **4.8 h** at 57,488 tok/s; 5.2 h at the E1-like rate. At a 1000-step eval cadence add ~30 evals × ~9 s |
| Main | 9,767,530,710 (one pass over `shards_v1`) | Pre-training of `1b-core` | FP8: 169,906 s = **1.97 d** (2.13 d at the E1-like rate). bf16 + cuDNN: 212,712 s = **2.46 d** (2.67 d at 42,358 tok/s) |

On session-average rates (55,979 FP8; 45,719 bf16) the same figures are 4.96 h, 2.02 d and 2.47 d. No FP8 arm has run under E1 conditions yet; the gate run will be the first.

Tokens-per-parameter for the main run: 9.77B / 213.95M ≈ 46 (≈ 2.3× the Chinchilla 20:1 ratio), chosen
because the core will later be grown into the larger `1b` preset and over-training the core is cheap
relative to the growth stage.

## 9. Compute scaling reference

Training FLOPs ≈ 6·N·D. At ~20 tokens/parameter, D ∝ N, so compute ∝ N² — a 10× larger model costs ~100×.

FLOP conventions matter here. The profile's "64 TFLOPS" (§5) counts attention (`6N + 12·L·d·seq`, 1.485e9
FLOPs/token); 6·N·D does not (6N = 1.284e9 FLOPs/token). Dividing 6·N·D by 64 TFLOPS therefore understates the
time: for the main run it gave 2.27 d, whereas the 1.45e19 FLOPs of the attention-inclusive convention divided
by 64.03 TFLOPS gives 2.62 d, which is exactly the b16 a2 auto-attention rate (9,767,530,710 ÷ 43,116 tok/s =
226,544 s). To keep the table in the 6·N·D convention, the 5070 Ti column uses the measured bf16 + cuDNN steady
rate converted with 6N: 45,919 tok/s × 1,283,721,216 = **58.9 TFLOPS**. The main-run entry then reproduces the
measured 2.46 d (§8) (mixing the two conventions gives 2.3 d vs 2.5 d for the same run).

| Model | Tokens | 6·N·D FLOPs | 5070 Ti (58.9 TFLOPS in 6N convention) | 1× B200 (900 TFLOPS assumed achieved) |
|---|---|---|---|---|
| 214M (`1b-core`) | 9.77B | 1.25e19 | ~2.5 d | ~3.9 h |
| 1B dense | 20B | 1.2e20 | ~24 d | ~37 h |
| 3B dense | 60B | 1.08e21 | ~212 d | ~14 d |
| 27B dense | 540B | 8.7e22 | ~47 y | ~3.1 y |

The rows below the first extrapolate the 214M model's measured rate to larger models (which would run at
different GEMM efficiency and, for the larger ones, would not fit one card); they are arithmetic, not
forecasts. The B200 column is an estimate from datasheet peak at ~40 % MFU, not a measurement.
