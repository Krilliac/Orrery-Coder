# Recipe: `zero-core-1b-gqa` (969M) on one 16 GB RTX 5070 Ti, C1 recipe, exact methods only

Source: `orrery-zero/reviews/PIPELINE-1B-2GPU-DESIGN-2026-12-07.md` sections 1.1, 1.3, 1.4. Every number below marked
(est) is an estimate from that doc, not a result of this recipe. The memory table is measured with per-matrix
Newton-Schulz (`--no-batched-ns`), so the launch below uses that path. The fit has to be confirmed with the check at the end.

Nothing here lowers precision: fp32 master weights and fp32 optimizer state, bf16 autocast, tf32 on (train_lm always
enables it). No parameter, loss term or feature is dropped.

## Launch (PowerShell, from the repo root)

```powershell
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"      # -1.3 GiB reserved (measured)
python -m orrery.train_lm `
  --preset zero-core-1b-gqa `
  --data-dir orrery-zero/pretrain_shards --tokenizer-dir orrery-zero/tokenizer/tok32k_code_v2 `
  --seq-len 2048 --batch-size 1 --grad-accum 16 `
  --total-tokens 1000000000 `
  --optimizer muon --muon-lr 0.001 --adam-lr 0.0006 --weight-decay 0.05 `
  --normuon --normuon-beta2 0.95 `
  --attn-value-residual --intra-doc-mask --doc-shuffle `
  --attn-backend cudnn `
  --grad-checkpoint --no-batched-ns `
  --compile --compile-mode model `
  --out runs/zero-core-1b-gqa
```

C1 part: Muon 1e-3 + NorMuon (beta2 0.95), AdamW 6e-4, wd 0.05, value residual, intra-doc mask, doc shuffle, seq 2048,
cudnn attention. Batch 1 x accum 16 x 2048 = 32,768 tokens per optimizer step (the shape the doc measured).

Fit part:
- `--grad-checkpoint`: activations about 7.1 GiB -> 0.6 GiB. Under it the training step runs autocast with
  `cache_enabled=False`, so no bf16 copy of every weight is held through the forward (-1.7 GiB, same cast values).
- `--no-batched-ns`: per-matrix Newton-Schulz, the path the memory table was measured on (256 MiB optimizer transient,
  about 0.77 s per step slower than batched).
- `--ns-bucket-mib N` (optional, for speed with batched NS; leave `--no-batched-ns` off when using it): stacks at most N MiB
  of fp32 matrices per Newton-Schulz call. Per matrix the math is the same, but batched matmul results differ at ULP
  level with the batch size (about 2e-7 on CPU fp32), and with bf16 optimizer state plus NorMuon the cap also reorders
  the stochastic-rounding draws (about 3e-5). So a cap is not bit-for-bit identical to no cap. The automatic default for
  models of 500M parameters or more is 128 MiB when batched NS is on; `--ns-bucket-mib 0` removes it. A resumed state
  keeps the cap it was saved with, and a state that recorded none resumes uncapped, unless `--ns-bucket-mib` is passed.
  An estimate puts a 512 MiB bucket at 1.5-1.8 GiB transient, too tight for this card; 128 MiB is the smaller try.
- `--compile-mode model`: `--compile-mode blocks` with `--grad-checkpoint` and the intra-doc flex mask currently fails at
  the first backward with `CheckpointError` (design doc 1.3, needs the eager BlockMask build in modeling_orrery.py).
  In model mode the dynamo recompile limit is raised above the block-call count before the model is compiled. In blocks
  mode (and the ladder) `_compile_blocks` raises it, so blocks past the 8th no longer fall back to eager.
- `--grad-checkpoint-every K` (leave every K-th block un-checkpointed, about +322 MiB each, saves 0.0385 s per layer per
  16k tokens) is accepted by train_lm but refuses to start until the model provides
  `OrreryModel.set_checkpoint_skip_layers(indices)`. Do not use it yet.

## Expected: measured with per-matrix NS (`--no-batched-ns`), except where marked (est)

| | |
|---|---|
| Static (params + grads + Muon/AdamW state, fp32) | 11.2 GiB |
| Steady peak allocated / reserved / device incl. desktop | 12.1 / 12.5 / 14.4-14.8 GiB of 15.92 |
| Throughput | about 5.3k tok/s (0.46B tok/day) at 32,768 tok/step (est, from per-layer slopes); the optimizer is about 0.77 s of each step |
| First optimizer step | +4.2 GiB transient (states allocated lazily); the peak to watch |
| Host commit of the training process | 13-18 GB |
| With `--ns-bucket-mib 128` instead of per-matrix | not measured: faster optimizer step, transient of order 0.4 GiB (est); compare in the variant below |

Closing the display (iGPU) frees about 1 GiB; selective checkpointing, once supported, adds up to about 6% speed.

The run receipt, the `run_end` event and the `Run summary` line record `ns_bucket_bytes`, `autocast_cache_enabled` and
`grad_checkpoint_every`; every saved training state records `ns_bucket_bytes`.

## Fit check (a few steps at full depth)

```powershell
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
New-Item -ItemType Directory -Force runs | Out-Null
$smi = "$PWD\runs\fit-smi.csv"
Start-Job { param($f) while ($true) { nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader >> $f; Start-Sleep 2 } } -ArgumentList $smi | Out-Null
python -m orrery.train_lm --preset zero-core-1b-gqa --data-dir orrery-zero/pretrain_shards `
  --tokenizer-dir orrery-zero/tokenizer/tok32k_code_v2 --seq-len 2048 --batch-size 1 --grad-accum 4 --steps 4 `
  --optimizer muon --muon-lr 0.001 --adam-lr 0.0006 --weight-decay 0.05 --normuon --normuon-beta2 0.95 `
  --attn-value-residual --intra-doc-mask --doc-shuffle --attn-backend cudnn `
  --grad-checkpoint --no-batched-ns --compile --compile-mode model --log-every 1 --out runs/fit-check
Get-Job | Stop-Job
```

Pass: 4 steps finish with finite loss; peak `memory.used` in `runs\fit-smi.csv` stays under about 15.5 GiB (15872 MiB) and
there is no CUDA OOM or spill (Windows shared-memory growth shows as step times several times slower than about 1.5 s per
16k tokens). Step 0 is the high point (lazy optimizer states). Keep the peak `memory.used` and the step times.

### Variant: capped batched NS for speed

Run the same command again with `--no-batched-ns` replaced by `--ns-bucket-mib 128`, a new `--out` (for example
`runs/fit-check-ns128`) and a new sampler file (`runs\fit-smi-ns128.csv`). Compare against the per-matrix run:
- peak `memory.used` (it must still stay under about 15.5 GiB);
- step time from step 1 on (the optimizer step should shrink from about 0.77 s per step).
Adopt the cap for the real run only if the peak fits with margin and the step time improves. The loss differs from the
per-matrix run only at rounding level.
