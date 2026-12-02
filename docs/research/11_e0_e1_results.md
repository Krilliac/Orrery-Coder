# 11 — E0 and E1 results (kernel/precision and optimiser × learning rate)

Status: E0 and E1 are complete. E2 and E3 are still running and are not reported here. Results are as measured on
2026-11-28 / 2026-11-29. Design, protocol, and the E0 narrative are in [04_experiments.md](04_experiments.md)
§2–§4; this document is the consolidated, recomputed result record for the two finished experiments and the
place where the E1 winner is stated. Every number was recomputed from the `args.txt`, `metrics.jsonl`,
`log.txt` and `gpu.csv` files in `astra_wt/exp_runs/<arm>/` (and the three queue/chain logs there) with a script
that read those files and nothing else; the source of each number is listed in §8. Times are CST (UTC−6);
`metrics.jsonl` stamps are UTC.

## 1. Method (as in 04 §2)

* Model `1b-core`, 213,953,536 parameters = 180,399,104 non-embedding + 33,554,432 tied embedding (vocab 32,768);
  the figure is printed in each `log.txt` and the split is arithmetic on that total (04 §6 gives the
  instantiated counts). 32,768 tokens per optimizer step (16 × 2 × 1,024).
* **Throughput.** `tokens_per_sec` in a `train` event is a cumulative session average (it includes compile and
  warm-up). The *steady* rate here is the median of per-interval rates Δ`tokens` ÷ Δ`train_seconds` between
  consecutive `train` events (every 25 steps), skipping the first 8 intervals (the 9th `train` event falls at
  143.6–207.3 s of train time across the ten arms). Intervals counted: 115 of 123 per E0 arm, 237 of 245 per E1
  arm. The *session average* quoted below is the `tokens_per_sec` of the `run_end` event.
* **Validation.** 64 batches × 16,384 tokens = 1,048,576 held-out tokens, same tokens every eval, every 1,000
  steps and at the end. A single validation set of 1.05M tokens gives a finite-sample error on each reported
  loss that was not estimated here; it is common to all arms and so partly cancels in comparisons.
* **Noise.** All arms use one seed, so no variance is estimated. The only noise information is the E0 pair
  (§2).

## 2. E0 — attention kernel and numeric format

Arms: 100M tokens (3,052 steps), AdamW 6e-4, warmup 150, `--attn-backend` and `--fp8` as named.

| Arm | Attn | Prec | Seed | val@1000 | val@2000 | val@3000 | final (3052) | steady tok/s | session avg (run_end) | train s | wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `e0_auto_s1` | auto | bf16 | 1 | 4.7873 | 4.2821 | 3.9094 | 3.9000 | 42,845 | 42,168 ‡ | 2,370.5 | 2,422 |
| `e0_cudnn_s1` | cuDNN | bf16 | 1 | 4.7660 | 4.2839 | 3.9029 | 3.8938 | 45,740 † | 43,992 † | 2,273.3 | 2,321 |
| `e0_cudnn_s2` | cuDNN | bf16 | 2 | 4.8367 | 4.2784 | 3.8974 | 3.8881 | 45,919 | 45,719 | 2,187.4 | 2,228 |
| `e0_cudnn_fp8_s1` | cuDNN | FP8 | 1 | 4.7594 | 4.2804 | 3.9070 | 3.8982 | 57,488 | 55,979 | 1,786.5 | 1,823 |

Verification against 04 §3: the four steady rates recompute to 42,845.2, 45,739.8,
45,919.3 and 57,487.7 tok/s (rounded 42,845 / 45,740 / 45,919 / 57,488), identical to the stated values and to
04 §3. Final validation losses match 04 §3.

‡ The `run_end` event for `e0_auto_s1` carries 42,168.2, while the last `train` event (and the last line of
`log.txt`) carries 42,187.9. The other three E0 arms differ by 0.3 tok/s or less between the two. 04 §3 quotes
42,188 (the last-`train` value); this table quotes `run_end` for consistency with E1. The 20 tok/s gap in this
one arm is not explained. It does not affect the steady figure.

† `e0_cudnn_s1` overlapped with CPU test lanes that reached the GPU; see 04 §3 for the assessment. The steady
median (45,740) is within 0.4 % of the clean seed-2 arm; the session average (43,992) is not, so the median is
the figure to use.

Claims checked against the data:

1. **Seed noise.** |3.8938 − 3.8881| = **0.0057** between `e0_cudnn_s1` and `e0_cudnn_s2` (identical
   configuration except `--seed`). This is one pair. It is one observation of the seed effect, not an estimate
   of variance or of a standard deviation. At step 1000 the same pair differs by 0.0707 (4.7660 vs 4.8367), and
   the gap shrinks to 0.0055 at step 2000 and 0.0055 at step 3000 (4.2839 vs 4.2784; 3.9029 vs 3.8974), so
   early-eval differences between arms should not be read as signal.
2. **cuDNN attention, about +7 %: confirmed.** Steady 45,740 (seed 1) and 45,919 (seed 2) against 42,845
   (auto): +6.8 % and +7.2 %. Final loss, same seed: 3.8938 vs 3.9000, a difference of 0.0062, about the size of
   the seed pair difference, so no loss difference is detectable at n=1.
3. **FP8, about +25 %: confirmed.** 57,488 vs 45,919 (seed 2): +25.2 %; vs 45,740 (seed 1): +25.7 %. Session
   averages: +22.4 % (vs seed 2; +27.2 % vs seed 1). Final loss, same seed: 3.8982 vs 3.8938, a difference of +0.0044, smaller than the seed pair
   difference (not detectable at n=1; a degradation of a few thousandths at 100M tokens cannot be excluded).
   Whole-GPU peak memory in `gpu.csv`: 12,141 MiB (FP8) vs 14,706 MiB (`e0_cudnn_s2`).
4. **Compile, about +43 % like for like: confirmed, but not from E0.** All E0 and E1 arms are compiled; the
   figure comes from the profile sweep. `profile_runs/runs_summary.txt` lists `median10` 41,478 tok/s for
   compiled `base_adamw` and 28,998 for `nocompile` (both b8 a4, AdamW), and 41,478 ÷ 28,998 − 1 = +43.0 %. It
   is two single runs with a short window (steps 50→300 and 50→100), and the compiled run was partly contended
   (04 §5 ‡), so it is a rough figure.

The decision rule for E1 ties uses 0.006, a rounding of the 0.0057 seed-pair difference (the constant is in
`chain_e1_e23.sh`, whose comment says "≈ the E0 seed-pair difference").

## 3. E1 — optimiser × learning rate

200M tokens per arm (6,104 steps; `run_end` tokens 200,015,872), 1b-core, cuDNN attention, bf16, seed 1, warmup 300,
WSD with decay over the last 15 % (decay starts at step ≈ 5,188), same data. Each arm's `args.txt` differs from
the others only in `--optimizer` and the LR flag (checked by reading the six files). Muon arms use Muon for the
2-D weight matrices and AdamW for embeddings and norms (04 §4; `--adam-lr` stays at its 6e-4 default in Muon
arms: `run_config.adam_lr` = 0.0006 in the `e1_muon_2e-3` `run_start` event).

### 3.1 Final validation loss (verified)

| Rank | Arm | Optimiser | LR | final val (6104) | Δ vs best |
|---|---|---|---|---|---|
| 1 | `e1_muon_2e-3` | Muon | 2e-3 | **3.5507** | — |
| 2 | `e1_muon_4e-3` | Muon | 4e-3 | 3.5640 | +0.0133 |
| 3 | `e1_muon_8e-3` | Muon | 8e-3 | 3.5994 | +0.0487 |
| 4 | `e1_adamw_6e-4` | AdamW | 6e-4 | 3.6224 | +0.0717 |
| 5 | `e1_adamw_1.2e-3` | AdamW | 1.2e-3 | 3.6331 | +0.0824 |
| 6 | `e1_adamw_2.4e-3` | AdamW | 2.4e-3 | 3.7017 | +0.1510 |

All six values match 04 §4 and the six `arm (...)` lines in `chain_e1_e23.log`. The
best Muon arm beats the best AdamW arm by 0.0717, 12.6 times the E0 seed-pair difference (0.0057); the worst Muon
arm beats the best AdamW arm by 0.0230 (4.0 times). The spread across Muon LRs (0.0487) is 8.5 times the one
seed pair; the 2e-3 vs 4e-3 gap (0.0133) is 2.3 times the seed pair difference, so it
is ordered only on the basis of one seed pair as a noise yardstick.

### 3.2 Validation loss at each eval

| Step | Muon 2e-3 | Muon 4e-3 | Muon 8e-3 | AdamW 6e-4 | AdamW 1.2e-3 | AdamW 2.4e-3 |
|---|---|---|---|---|---|---|
| 1000 | 4.4184 | 4.4005 | 4.4368 | 4.7908 | 4.6823 | 4.6952 |
| 2000 | 4.0919 | 4.0914 | 4.1356 | 4.2591 | 4.2696 | 4.3383 |
| 3000 | 3.9236 | 3.9346 | 3.9887 | 4.0227 | 4.0546 | 4.1237 |
| 4000 | 3.8282 | 3.8533 | 3.9201 | 3.9151 | 3.9431 | 4.0410 |
| 5000 | 3.7609 | 3.7962 | 3.8701 | 3.8275 | 3.8622 | 3.9461 |
| 6000 | 3.5603 | 3.5754 | 3.6137 | 3.6311 | 3.6432 | 3.7140 |
| 6104 (end) | **3.5507** | 3.5640 | 3.5994 | 3.6224 | 3.6331 | 3.7017 |

Source: `eval` events in each `metrics.jsonl`. Chart: [11_e1_val_loss.svg](11_e1_val_loss.svg) (generated from
the same table by a script; matplotlib is not installed in the available interpreters, so the SVG was written
directly).

Observations from the table (descriptive; the mechanisms are inferences):

* Muon leads from the first eval. At step 1000 every Muon arm is at least 0.2455 below every AdamW arm (worst
  Muon 4.4368 vs best AdamW 4.6823). The gap between Muon 2e-3 and AdamW 6e-4 narrows 0.3724 → 0.1672 →
  0.0991 → 0.0869 → 0.0666 over steps 1000–5000 (constant LR), then is 0.0708 at 6000 and 0.0717 at the end.
  The final lead is about the size of the lead at step 5000.
* Ordering within an optimiser is the final ordering from step 2000 (AdamW: 6e-4 < 1.2e-3 < 2.4e-3) and from
  step 3000 (Muon: 2e-3 < 4e-3 < 8e-3). At steps 1000 and 2000 Muon 4e-3 is ahead of or level with 2e-3 (4.4005
  vs 4.4184; 4.0914 vs 4.0919), differences within early-eval noise (the step-1000 seed gap is 0.0707); the smaller LR finishes ahead.
  AdamW 6e-4 is the *worst* AdamW arm at step 1000 (4.7908 vs 4.6823 and 4.6952) and the best from step 2000.
* Muon 8e-3 is behind both AdamW 6e-4 and AdamW 1.2e-3 at step 5000 (3.8701 vs 3.8275 and 3.8622, i.e. behind
  AdamW 6e-4 by 0.0426 and AdamW 1.2e-3 by 0.0079) and ahead of all three AdamW arms at the end (3.5994). The
  loss drop between steps 5000 and 6000, which overlaps the WSD decay, is larger for higher LRs in both
  optimisers: Muon 0.2006 / 0.2208 / 0.2564 (2e-3 / 4e-3 / 8e-3), AdamW 0.1964 / 0.2190 / 0.2321 (6e-4 / 1.2e-3
  / 2.4e-3). That decay recovers more of a higher LR's penalty is an inference from the schedule; no ablation
  isolates it. Consequence: rankings at constant LR (step 5000) are not the end-of-run rankings, and an
  arm that looks poor before decay can finish well.

### 3.3 Throughput cost of Muon

| Arm | steady tok/s | session avg (run_end) | train s (excl. eval) | wall s |
|---|---|---|---|---|
| `e1_muon_2e-3` | 38,245 | 38,044 | 5,257.4 | 5,332 |
| `e1_muon_4e-3` | 38,138 | 37,921 | 5,274.4 | 5,353 |
| `e1_muon_8e-3` | 37,961 | 37,523 | 5,330.5 | 5,408 |
| `e1_adamw_6e-4` | 41,839 | 41,026 | 4,875.3 | 4,953 |
| `e1_adamw_1.2e-3` | 42,358 | 42,152 | 4,745.1 | 4,825 |
| `e1_adamw_2.4e-3` | 42,183 | 41,631 | 4,802.3 | 4,886 |

* Mean steady rate of the three Muon arms 38,115 vs the three AdamW arms 42,127: **−9.5 %**. Pairwise, Muon
  2e-3 vs AdamW 6e-4 is −8.6 % and vs AdamW 1.2e-3 −9.7 % (full range over the nine Muon/AdamW pairs: −8.6 % to
  −10.4 %). Session averages: −9.1 % on the means.
* In wall-clock terms the winning Muon arm used 379 s (6.3 min) more than AdamW 6e-4 (5,332 vs 4,953 s wall),
  +7.8 % train seconds (5,257.4 vs 4,875.3), and +10.8 % vs AdamW 1.2e-3 (4,745.1). The Muon cost is about the
  same at each LR (steady rates within 0.8 % of each other), as expected if it is a fixed per-step cost. The
  profile sweep in 04 §5 measured −8.1 % at b8 a4, consistent in size. Attributing the cost to the
  Newton–Schulz orthogonalisation is an inference; it was not profiled in E1.
* **Whether the loss gain justifies a ~10 % slowdown** is not tested directly here: that would need an AdamW
  arm given 10 % more tokens (the schedule is token-budgeted, so extrapolating from these curves is not
  valid). The 0.0717 gap is nevertheless 12.6 times the seed pair difference.
* Caution on the AdamW rates: E1 AdamW steady rates (41,839–42,358) are 7.8–8.9 % below the clean E0 cuDNN arm
  (45,919). All six E1 arms ran under the same code and the Muon-vs-AdamW rates are within-E1 comparisons,
  but the AdamW rates are not themselves clean (04 §4 discusses this; cause not established). `gpu.csv` shows
  between 1,117 and 1,694 MiB in use at the start of every E1 arm (503–603 MiB for E0 arms), i.e. another
  process held GPU memory, and median whole-GPU memory was 15,360–15,387 MiB for the AdamW arms against
  14,469–14,546 MiB for the Muon arms (the caching allocator's footprint differs by optimiser, so this does not
  by itself show contention). Nothing here separates a genuine optimiser cost from contention that happened to
  differ between arms; the arms ran back to back, not interleaved in time with a control.

## 4. Winner rule and outcome

Rule (written into `chain_e1_e23.sh` on 2026-11-28, before the last E1 arms finished): among E1 arms with a
`DONE` file, take the lowest final validation loss; if the runner-up is within 0.006 of it, take whichever has the
higher `run_end` `tokens_per_sec`. The winner's `--optimizer` arguments are passed to `e23_queue.sh`.

Outcome (`chain_e1_e23.log`): the sorted list put `e1_muon_2e-3` (3.5507) first and `e1_muon_4e-3` (3.564)
second. The gap is 0.0133, above the 0.006 tolerance, so the tie clause did not trigger, and the log records
`winner (3.5507, -38044.1, 'e1_muon_2e-3', '--optimizer muon --muon-lr 2e-3')` at 2026-11-29 00:38:21 CST. The
queue was then started with `--optimizer muon --muon-lr 2e-3`. (Had the tie clause applied to the pair, the
higher session rate was also Muon 2e-3's: 38,044 vs 37,921; so the outcome did not depend on the clause.)

**E1 conclusion: Muon at LR 2e-3 is the baseline for E2/E3.** At 200M tokens, with seed 1, Muon beat AdamW at
every LR tested, at about 9.5 % lower throughput.

## 5. Caveats

1. **Muon's best LR was the lowest tested.** The Muon ordering is monotone in LR (final 3.5507 < 3.5640 <
   3.5994 for 2e-3 < 4e-3 < 8e-3), so the optimum may lie below 2e-3. The AdamW arms are monotone too (best at
   the lowest tested, 6e-4: 3.6224 < 3.6331 < 3.7017), so AdamW's optimum may also lie below 6e-4 and its
   best loss could be lower than measured. The Muon-vs-AdamW margin could move either way. An extra arm, `e1_muon_1e-3`,
   is queued (`chain_muon1e3.sh`: Muon LR 1e-3, same arguments otherwise) to run after the E2/E3 queue exits. Until
   it reports, "Muon 2e-3" is the best tested value, not an established optimum. No AdamW arm below 6e-4 is
   queued.
2. **One seed per arm.** The 0.0057 noise figure is one E0 pair at 100M tokens and AdamW 6e-4; the E1 horizon,
   the optimisers, and the LRs differ. The aborted first E1 attempt (below) reached val@1000 4.6615 and its
   same-seed, same-args rerun 4.6823, a difference of 0.0208 at step 1000, so same-seed repeat
   differences are not zero (one pair, early step; the attempt aborted before step 2000, so no later pair
   exists).
3. **Transfer.** These are 200M-token runs (about 0.9 tokens per parameter on a 214M model) with a WSD decay
   squeezed into 6,104 steps. Optimiser rankings and best LRs at this horizon may not transfer to the 1B-token
   gate run or the ~9.77B-token main run (04 §8), or to the later grown `1b` preset; best LR typically moves with
   horizon and size (general experience, not tested here). Nothing in E1 tests that transfer.
4. **E0/E1 differ in code version and LR/token budget** (`orrery-exp` @ `0af5591d` vs `orrery-exp2` @ `91a7421f`,
   04 §2), so E0 and E1 numbers are not directly comparable.
5. **Evaluation set.** All losses use the same 1,048,576 validation tokens; they say nothing about other data.
6. **E1 held bf16 and cuDNN fixed**, so FP8 has not been tested with Muon. FP8 is not used in E2/E3.

## 6. Earlier incident: first E1 arm aborted at step 1498

Only what the artefacts show; the cause is not established.

* `exp_runs/failed_e1_adamw_1.2e-3_session_end/` holds a first attempt at `e1_adamw_1.2e-3` with an `args.txt`
  identical to the rerun's (checked with `diff`). Its `metrics.jsonl` has `run_start` at 2026-11-28T21:30:16Z
  (15:30 CST) and an `abort` event at 21:48:15Z (**15:48:15 CST**), step 1498, 49,086,464 tokens, with the error
  string `RuntimeError: cuDNN SDPA execution failed ... err 2 out of memory != cudaSuccess ::
  cudaGetFuncBySymbol(&func, (void *)symbol) ... CUDNN_STATUS_EXECUTION_FAILED_CUDART`.
* `log.txt` then shows three `CUDA warning: out of memory (function ~CUDAEvent)` lines, `Exception in pinned
  allocator free(), rethrowing`, `Unhandled exception caught in c10/util/AbortHandler.h`, a native stack, and a
  final `exit=127` line (written by the launcher's `echo "exit=$RC"`).
* Before the abort the last `train` event (step 1475) shows a session average of 45,890 tok/s. One eval had
  completed: val@1000 = 4.6615.
* `gpu.csv` (5 s samples, local time) shows whole-GPU memory steady at 14,809–14,816 MiB
  (15:47:32–15:47:57), then 14,883 (15:48:02), 15,117 (15:48:07) and 15,216 MiB (15:48:12,
  the last sample before 15:48:15); 15,002 MiB at 15:48:17. The card total is 16,303 MiB (`nvidia-smi`), so about
  1.1 GB was still free at the last sample. `gpu.csv` has no per-process breakdown.
* The queue did not continue to the next arm afterwards (the next `run_start` in the queue is the relaunch at
  21:57:15Z = 15:57 CST). `e1_queue.log.failed1` is 0 bytes and carries no information.

**Not established:** why memory rose ~400 MiB in the last 15 s, whether that growth was the trainer's own
allocator or another process, and why the trainer exited with 127. *Inference only:* a concurrent GPU job on the
16 GB card (a desktop application was reported frozen at about that time, per the operator, not per any
artefact) is a plausible way to push a card already at ~14.8k MiB (≈14.5 GiB) over the limit, but a short spike inside the
trainer is not excluded. The rerun (`e1_adamw_1.2e-3`) completed all 6,104 steps. See `06_pitfalls.md` P-14 and
P-22.

## 7. Status of E2/E3

E2 (`e2_deep28_d768`, `e2_wide12_d1280`) and E3 (`e3_init_uniform`, `e3_softcap0`) are queued through
`e23_queue.sh` with the winning optimiser arguments (`--optimizer muon --muon-lr 2e-3`, per
`chain_e1_e23.log`) `e2_deep28_d768` is running and the other three arms are queued behind it. No E2/E3 results exist in this document. `e1_muon_1e-3` (§5) is
queued after them.

## 8. Number-to-source index

All paths relative to `astra_wt/exp_runs/`. "M" = `<arm>/metrics.jsonl`.

| Number(s) | Source |
|---|---|
| E0 val@1000/2000/3000/final, E1 val at each step and final (§2, §3) | `eval` events in each arm's M |
| Steady tok/s (all arms) | `train` events in M (`tokens`, `train_seconds`), median of interval rates after 8 skipped; recomputed |
| Session average tok/s | `run_end` `tokens_per_sec` in M; last-`train` values for the ‡ note (E0 auto 42,187.9) |
| Train seconds | last `train` event `train_seconds` in M |
| Wall seconds | `run_end` minus `run_start` `time_utc` in M |
| 213,953,536 params | `Model shape overrides ... 213,953,536 params` in the E1 `log.txt` files and `"total_params": 213953536` in the E0 ones; split = total − 33,554,432 tied embedding (32,768 × 1,024), matching 04 §6 and 01. Not the same as `unique_trunk_params` 180,389,888 in `log.txt` |
| Vocab 32,768, d 1024, ff 2816, 16/4 heads, softcap 30, batch 16×2×1024, warmup 300, total tokens 2e8, `adam_lr` 0.0006 in Muon arms | `run_start.run_config` in M; `args.txt` |
| Arm flags, optimiser, LR, seed, attn backend | `<arm>/args.txt` |
| 200,015,872 tokens, step 6104 | `run_end` in M |
| 0.0057 seed pair, 0.0062 cuDNN vs auto, +0.0044 FP8, early-eval gaps 0.0707 / 0.0055 | arithmetic on E0 `eval` events in M |
| +6.8 %, +7.2 %, +25.2 %, +25.7 %, +22.4 % | arithmetic on steady / session averages above |
| E0 whole-GPU memory 12,141 and 14,706 MiB; 503–603 MiB start memory | `gpu.csv` of `e0_cudnn_fp8_s1`, `e0_cudnn_s2`, and all E0 arms |
| E1 start memory 1,117–1,694 MiB; medians 15,360–15,387 (AdamW) and 14,469–14,546 (Muon) MiB | `gpu.csv` of the six E1 arms |
| 0.006 tie tolerance, winner rule | `chain_e1_e23.sh` |
| Ranked list, winner line, 00:38:21 timestamp | `chain_e1_e23.log` |
| Gaps +0.0133, +0.0487, +0.0717, +0.0824, +0.1510, 12.6×, 4.0×, 2.3×, step-5000 gaps, decay drops (0.2006 etc.), mid-run gap sequence | arithmetic on `eval` events in M |
| Muon −9.5 % (means 38,115 vs 42,127), −8.6 %, −9.7 %, range −8.6 to −10.4 %, −9.1 % session; +7.8 %, +10.8 % train s; 379 s wall | arithmetic on the throughput table |
| E1 AdamW vs E0 clean −7.8 % to −8.9 % | steady rates of E1 AdamW arms vs `e0_cudnn_s2` |
| 38,044 vs 37,921 tie-clause check | `run_end` of `e1_muon_2e-3` and `e1_muon_4e-3`; same figures in `chain_e1_e23.log` |
| Abort: step 1498, 49,086,464 tokens, 15:30:16 / 15:48:15 CST, error text, val@1000 4.6615, 45,890 tok/s at step 1475 | `failed_e1_adamw_1.2e-3_session_end/metrics.jsonl` |
| OOM warnings, `exit=127` | `failed_e1_adamw_1.2e-3_session_end/log.txt` |
| 14,809–14,816 / 14,883 / 15,117 / 15,216 / 15,002 MiB samples | `failed_e1_adamw_1.2e-3_session_end/gpu.csv` |
| Card total 16,303 MiB | 04 §2 (`nvidia-smi` query, not re-queried) |
| Rerun val@1000 4.6823; rerun start 21:57:15Z | `e1_adamw_1.2e-3/metrics.jsonl` |
| 0-byte queue log | `e1_queue.log.failed1` |
| Compile +43.0 % (`median10` 41,478 vs 28,998), and its step windows | `profile_runs/runs_summary.txt` (`astra_wt/profile_runs/`, not under `exp_runs/`) |
| E2/E3 queued with `--optimizer muon --muon-lr 2e-3`; Muon 1e-3 queued after | `e23_queue.sh`, `chain_e1_e23.log`, `chain_muon1e3.sh` |
| Commits `0af5591d`, `91a7421f` | 04 §2 (not re-verified here) |
