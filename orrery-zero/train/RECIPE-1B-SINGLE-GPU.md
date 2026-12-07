# Recipe: `zero-core-1b-gqa` (969M) on one 16 GB RTX 5070 Ti, C1 recipe, exact methods only

Source: `orrery-zero/reviews/PIPELINE-1B-2GPU-DESIGN-2026-12-07.md` sections 1.1, 1.3, 1.4. Every number below marked
(est) is an estimate from that doc, not a result of this recipe; the fit has to be confirmed with the check at the end.

Nothing here lowers precision: fp32 master weights and fp32 optimizer state, bf16 autocast, tf32 on (train_lm always
enables it). No parameter, loss term or feature is dropped.

## Launch (PowerShell, from the repo root)

```powershell
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"      # -1.3 GiB reserved (est)
python -m orrery.train_lm `
  --preset zero-core-1b-gqa `
  --data-dir orrery-zero/pretrain_shards --tokenizer-dir orrery-zero/tokenizer/tok32k_code_v2 `
  --seq-len 2048 --batch-size 1 --grad-accum 16 `
  --total-tokens 1000000000 `
  --optimizer muon --muon-lr 0.001 --adam-lr 0.0006 --weight-decay 0.05 `
  --normuon --normuon-beta2 0.95 `
  --attn-value-residual --intra-doc-mask --doc-shuffle `
  --attn-backend cudnn `
  --grad-checkpoint --ns-bucket-mib 512 `
  --compile --compile-mode model `
  --out runs/zero-core-1b-gqa
```

C1 part: Muon 1e-3 + NorMuon (beta2 0.95), AdamW 6e-4, wd 0.05, value residual, intra-doc mask, doc shuffle, seq 2048,
cudnn attention. Batch 1 x accum 16 x 2048 = 32,768 tokens per optimizer step (the shape the doc measured).

Fit part, each exact:
- `--grad-checkpoint`: activations about 7.1 GiB -> 0.6 GiB (est). Under it the training step now runs autocast with
  `cache_enabled=False`, so no bf16 copy of every weight is held through the forward (-1.7 GiB, same cast values).
- `--ns-bucket-mib 512`: shape-batched Newton-Schulz stacks at most 512 MiB of fp32 matrices per call instead of a whole
  shape bucket (about 5-6 GiB transient at 20 layers uncapped). Same math per matrix. This is also the automatic default
  for models of 500M parameters or more; `--ns-bucket-mib 0` removes the cap and `--no-batched-ns` is the strictest
  alternative (per-matrix NS, 256 MiB transient, about 0.77 s per step slower).
- `--compile-mode model`: `--compile-mode blocks` with `--grad-checkpoint` and the intra-doc flex mask currently fails at
  the first backward with `CheckpointError` (design doc 1.3, needs the eager BlockMask build in modeling_orrery.py).
  The dynamo recompile limit is raised above the block count automatically, so all 20 blocks compile.
- `--grad-checkpoint-every K` (leave every K-th block un-checkpointed, about +322 MiB each, saves 0.0385 s per layer per
  16k tokens) is accepted by train_lm but refuses to start until the model provides
  `OrreryModel.set_checkpoint_skip_layers(indices)`. Do not use it yet.

## Expected, estimates (est)

| | |
|---|---|
| Static (params + grads + Muon/AdamW state, fp32) | 11.2 GiB |
| Steady peak allocated / reserved / device incl. desktop | 12.1 / 12.5 / 14.4-14.8 GiB of 15.92 |
| Throughput | about 5.3k tok/s (0.46B tok/day) at 32,768 tok/step; 0.77 s of each step is the optimizer if NS is per-matrix |
| First optimizer step | +4.2 GiB transient (states allocated lazily); the peak to watch |
| Host commit of the training process | 13-18 GB |

Closing the display (iGPU) frees about 1 GiB; selective checkpointing, once supported, adds up to about 6% speed.

## Fit check (a few steps at full depth)

```powershell
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
New-Item -ItemType Directory -Force runs | Out-Null
$smi = "$PWDunsit-smi.csv"
Start-Job { param($f) while ($true) { nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader >> $f; Start-Sleep 2 } } -ArgumentList $smi | Out-Null
python -m orrery.train_lm --preset zero-core-1b-gqa --data-dir orrery-zero/pretrain_shards `
  --tokenizer-dir orrery-zero/tokenizer/tok32k_code_v2 --seq-len 2048 --batch-size 1 --grad-accum 4 --steps 4 `
  --optimizer muon --muon-lr 0.001 --adam-lr 0.0006 --weight-decay 0.05 --normuon --normuon-beta2 0.95 `
  --attn-value-residual --intra-doc-mask --doc-shuffle --attn-backend cudnn `
  --grad-checkpoint --ns-bucket-mib 512 --compile --compile-mode model --log-every 1 --out runs/fit-check
```

Pass: 4 steps finish with finite loss; peak `memory.used` in `runs\fit-smi.csv` stays under about 15.5 GiB (15872 MiB) and
there is no CUDA OOM or spill (Windows shared-memory growth shows as step times several times slower than about 1.5 s per
16k tokens). Step 0 is the high point (lazy optimizer states). Stop the sampler afterwards with `Get-Job | Stop-Job`.
