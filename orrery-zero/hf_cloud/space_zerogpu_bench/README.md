---
title: Orrery-Zero ZeroGPU bench
emoji: 📏
colorFrom: gray
colorTo: blue
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
short_description: Private 1B training-throughput bench for Orrery-Zero
---

# Orrery-Zero ZeroGPU throughput bench (private)

Measures warm training throughput of `zero-core-1b-gqa` with the paid worker's `d1` recipe, by running
`orrery.train_lm.main` in-process on a one-shard sample of `pretrain_shards_ml_v2`.

- Endpoints: `/info` (no GPU), `/bench_large` (half RTX Pro 6000, 1x quota), `/bench_xlarge` (full card, 2x quota). `/bench_large` and `/bench_xlarge` take `(config_json, duration_s, not_after)`; a CPU wrapper refuses a call whose `not_after` deadline has passed or is too far ahead before the GPU function runs. The client charges every call at 2x.
- Each bench call takes a JSON config (fixed train_lm knobs only, see `bench_core.CONFIG_SPEC`) and a declared GPU
  lease in seconds (clamped to 30..300).
- Deploy and call it only through `orrery-zero/hf_cloud/zerogpu_bench.py` in the repository: that client keeps the
  daily ZeroGPU quota ledger and refuses calls past the free quota.
- The Space imports only its own files (`app.py`, `bench_core.py`, `orrery/`), downloads nothing at runtime, runs no
  remote code and holds no secrets.
