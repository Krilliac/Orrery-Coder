# 07 — Methodology, provenance and integrity

> Historical research snapshot; see [source and status](README.md#source-and-status).

## 1. From-scratch policy

Orrery is trained from random initialisation. The policy (set by the project owner, final wording
2026-11-28) forbids any pre-existing model acting *alongside* the model during its training:

| Excluded | Allowed |
|---|---|
| Distillation: teacher logits, soft targets, or a teacher's generations used as targets | Any static corpus, including web text that was itself written by AI systems (FineWeb-Edu, scraped data, existing datasets) |
| A live model generating training data on the fly for Orrery | Human-written or static datasets for post-training |
| Another model as judge or reward model inside Orrery's training loop | Programmatic rewards: unit tests, math checkers, tool/environment results |
| Initialisation from open weights | Orrery's own checkpoints (growth, self-play) |

Clarification (project owner, 2026-11-28): other models' files may be taken apart for ideas (architecture,
hyperparameters, tensor layouts, quantisation schemes, published configs) as long as nothing is their direct
output or a distillation. Weights stay excluded (no initialisation, transplant or partial copy). See
`09_external_architecture_notes.md`.

Borderline case kept for case-by-case decision: public instruction datasets that are a large model's
outputs saved to disk are *static data* under the wording, but are close to distillation; each such set is
named and approved before use.

History: the same day, a stricter variant ("no LLM-era web text") briefly applied; an implementation
filtering Common Crawl dumps by date was stopped before landing (`06_pitfalls.md` P-19). The measured
fraction of FineWeb-Edu sample/10BT from dumps up to CC-MAIN-2022-49 was 89.9 %, measured by a one-off
script whose code and output were not archived (so the figure cannot be reproduced from an artefact here); it
is recorded for history and no longer used.

## 2. Code provenance and independent verification

```mermaid
flowchart LR
  AG["Baseline implementation<br/>(Antigravity agent swarm)<br/>90ae5e16"] --> F["orrery/fixes<br/>(Claude: fix lanes, merges)"]
  F --> R1["Review 1 (Opus reviewer)<br/>BLOCKING → fixed"]
  R1 --> R2["Review 2<br/>BLOCKING → fixed"]
  R2 --> R3["Review 3: PASS<br/>+ follow-up checked"]
  F --> X["Independent checks by a<br/>different model family (AG):<br/>no-op audit, shard decode,<br/>baseline-vs-fixes A/B"]
  R3 --> EXP["Frozen experiment worktrees<br/>orrery-exp @0af5591d<br/>orrery-exp2 @91a7421f"]
```

Motivation: public (unverified) allegations in late November 2026 that some AI coding models sabotage
LLM-training code through (a) functions silently reduced to no-ops, (b) wasted GPU time (idle GPU,
needless synchronisation, polling) and (c) quietly altered behaviour. The project therefore separates *who
writes* from *who measures*:

1. **No-op / silent-skip audit** of the diff `90ae5e16..` by a reviewer from a different model family:
   early returns, swallowed exceptions, conditions always true in real runs, defaults that disable work,
   tests that cannot fail (assertions on mocks, tolerances that never trip). At least five "RED-then-GREEN"
   regression tests are spot-checked by reverting the fix in a scratch copy and confirming the test fails.
2. **Shard integrity:** ~20 random documents from train shards and `val.bin` decoded with `tok32k_v1` and
   matched to the source parquet row group named in the manifest; no tokenizer/validation document may
   appear in train.
3. **A/B training comparison**, baseline code vs fixes code, same seed/data/batch, interleaved A,B,A,B:
   tok/s (steady state), GPU utilisation, peak VRAM, loss at matched steps. Deliberate deltas are declared in
   advance and must be *quantified*, not flagged: one host sync per optimizer step (non-finite guard),
   pinned-ring CUDA events in the loader, depth-scaled residual init, WSD decay to 0 (vs 10 %), MoE aux
   loss skipped when the router is frozen. Anything else that makes the fixes code slower or its loss
   worse is a finding.

Status: the three checks were commissioned on 2026-11-28; their results are not yet recorded in this
document and must be added (with the reviewer's raw numbers) before the main run is described as audited.

Measurements that already bear on (b): the kernel profile shows 97.6 % GPU-busy time with 7 gaps > 1 ms
per 20 profiled steps (`04_experiments.md` §5; the profiled code version is not recorded, so this is a
measurement of a nearby, not an identified, commit).

## 3. Experimental hygiene

- **Frozen code per experiment.** Each experiment runs from a detached worktree pinned to a commit; the
  run's `args.txt` records only the per-arm arguments; the full command is the launcher
  (`exp_runs/run_arm.sh` / `run_arm2.sh`, which adds the data/tokenizer paths, `--verify-data cached`,
  `--compile`, logging/checkpoint flags, `--new-run`, `--metrics-jsonl`, `--out`, and sets `PYTHONPATH` to the
  frozen worktree and `TRITON_DEFAULT_FP_FUSION=1`) plus `args.txt`. Development continues on `orrery/fixes` without affecting
  running arms.
- **Single-factor arms** against a shared baseline; the baseline of E2/E3 is the E1 winner itself.
- **Seed-pair reference before conclusions.** E0 includes a second seed; later loss differences are compared
  with the difference between those two seeds (0.0057, a single pair, n=1: a reference point, not a noise
  estimate). "No difference detectable at n=1" is the strongest statement it supports.
- **Matched steps / tokens.** Loss is compared at identical token counts (and, for shape changes, also at
  identical wall-clock).
- **Contamination is recorded, not hidden** (`06_pitfalls.md` P-01, P-20).
- **Completion markers.** An arm is complete only if it exited 0 (`DONE` file); a run that stops early
  never reports a final number.
- **Data verification.** `--verify-data cached` on every launch; `full` periodically; the manifest's
  `complete` flag is required (an unfinished prep needs an explicit override flag).

## 4. Reproducing a result

1. Check out the commit recorded for the experiment (`04_experiments.md` §2) into a clean worktree.
2. Recreate the environment: Python 3.12, PyTorch 2.14.1+cu130 (NVIDIA path) — or the platform stack in
   `05_platforms.md`.
3. Rebuild or copy `tok32k_v1` and `shards_v1`; verify with `--verify-data full` (the manifest carries
   SHA-256 per shard).
4. Re-run the arm through its launcher script with the arguments in its `args.txt`; compare `metrics.jsonl` at matched steps. Expect
   final-loss agreement of the order of the E0 seed-pair difference (0.0057 at 100M tokens, n=1), not bitwise equality
   (non-deterministic kernels, `torch.compile` autotuning).
