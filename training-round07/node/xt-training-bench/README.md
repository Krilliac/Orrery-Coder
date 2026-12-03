The RX9060XT completed real training of the same2,170,880 rank-eight Q/V/O/down adapter parameters used by the main run, on the exact538M parent and original round06 adapter. Parameters have FP32 masters, BF16 autocast, native pure chunked causal CE, gradient norm clipping1.0 and AdamW (lr1e-4, betas.9/.95, eps1e-8, weight decay.01, foreach=False). This is adapter training; full-parameter pretraining was not measured.

Fixed authored TRAIN-only batch: two complete positive `chosen` responses,626 tokens per example,1252 non-padding input positions and142 supervised target tokens. The names of the source preference rows mention rejected no-op/wrong-change alternatives; the actual benchmark labels use only their verified correct `chosen` actions. Seed712943. No benchmark update is exported to a live checkpoint or training pool.

AMD result:3 warmup+12 synchronized measured optimizer steps,0.439 seconds/step,2852.33 input tokens/s and323.51 supervised tokens/s. Peak allocated7474023936 bytes (6.96GiB). Loss fell.00463915→.000497024; all gradients/parameters finite and adapter L2 change1.26423. Total worker19.016 seconds including8.750 seconds loading, controller21.860 seconds. Fixed repeated training examples establish working optimization and throughput, not held-out coding quality.

Exact script SHA256: `baf2dd08e61a0140cbcce3f8bde4a402be586f10693d4ab74f412aaeec5bd187`; input SHA256: `1da8f04a1ed7e73ac2d13515319cee5c4269212b21e16d31edd1686813184d66`. First raw backward gradient is in `result-amd-first-grad.safetensors`, SHA256 `1e5e0d257517d75cd0a76c5eb0b26727b42d39c0ec480d97e2a7d718c123b757`. Software/backend/device are recorded in `result-amd.json`; the first-step gradient file enables a numerical comparison with the later RTX run.

Run this identical command on RTX only after its live training/diagnostics are stopped:

```powershell
$benchRoot = 'C:/Users/Nathan/Documents/Codex/2026-12-01/https-chatgpt-com-share-6b0f0f01-e980/training-round07/node/xt-training-bench'
& 'C:/Users/Nathan/Desktop/astra_construct0/.venv-cuda/Scripts/python.exe' "$benchRoot/bench.py" --model D:/CodexScratch/orrery-coder-20261201/runs/coding-round-04/sft-new-clean/best --manifest C:/Users/Nathan/Documents/Codex/2026-12-01/https-chatgpt-com-share-6b0f0f01-e980/repair-round06/node/model-manifest.json --adapter C:/Users/Nathan/Documents/Codex/2026-12-01/https-chatgpt-com-share-6b0f0f01-e980/repair-round06/trained/repair-adapter.safetensors --batch "$benchRoot/fixed-batch.json" --out "$benchRoot/result-rtx.json" --seed 712943 --warmup 3 --steps 12 --limit-seconds 170
```

The raw-gradient file will be named `result-rtx-first-grad.safetensors`. Compare losses/gradients with a declared BF16 numerical tolerance; do not require bitwise equality across GPU/software backends. Both result files record SHA identities, exact batch shape, per-step times and optimizer settings.
