# Orrery

**Orrery** is a consumer-hardware-native, Hugging Face-publishable (`AutoModelForCausalLM`, `trust_remote_code=True`) causal language model architecture engineered from scratch to train and scale cleanly on consumer 16 GB GPUs (single RTX 5070 Ti or heterogeneous NVIDIA CUDA + AMD ROCm pools over standard Ethernet) without datacenter GPUs or NVLink.

## Evidence-Driven Architecture

Every architectural default in `Orrery` was selected through controlled, equal-clock, multi-seed ablations on an RTX 5070 Ti over frozen, document-disjoint FineWeb-Edu shards:

1. **Untied RoPE GQA Primary Backbone (`Orrery-1B` / `3B` / `9B`):**
   - Full untied RoPE Grouped-Query Attention with QK-RMSNorm, SwiGLU FFN, and Logit Softcap (`30.0`), using native `SDPA(enable_gqa=True)` and fused chunked cross-entropy (`FLA FusedLinearCrossEntropyLoss` with exact PyTorch checkpointed fallback).
   - Beat 4-pass weight-tied recursion by **>1.1 nats** and **2.2×–3.3× throughput** during from-scratch pretraining, and outperformed hybrid linear-attention controls across all tested seeds at `seq=512` and `seq=2048` (with **4.1× stronger deep-context utilization** across positions `0..511 → 1024..2047`).
2. **First-Class Mamba-2 Gated DeltaNet (`Orrery-Long` `8k+` Context):**
   - Canonical multi-scale `-exp(A_log) * softplus(alpha_proj(x) + dt_bias)` Gated DeltaNet fused inside `flash-linear-attention` Triton kernels (plus exact pure-PyTorch Tensor-Core doubling fallback).
   - Crosses ahead of pure GQA on training throughput at **`seq >= 4096`** (`+5.2%` at `4k`, **`+12.2%–16.7%` at `8k`**) while cutting inference KV-cache memory **2×–3×** (`1b-long-core` / `1b-long` presets).
3. **Shape-Batched Hybrid Muon + AdamW (`muon.py`):**
   - Verified **−0.79 nats better validation loss per hour** and **2.09× smaller GPU optimizer state** than fused AdamW on the exact same model and data stream.
4. **Zero-Sync FlexOlmo Sparse Experts & Host-RAM Engram Growth (`grow_model.py`, `merge_experts.py`):**
   - Train a fast untied Stage-1 core (`1b-core`, `3b-core`, `9b-core`), then losslessly upcycle into **FlexOlmo sparse MoE experts** (`down_proj=0` at step 0) and **Host-RAM Engram Conditional Memory** (`val_proj=0` at step 0) adhering to DeepSeek's U-optimal **~75% MoE / ~25% Engram** sparse capacity split.
   - Independent consumer GPUs (CUDA + ROCm) train disjoint experts with **zero cross-node sync** and merge cleanly into a single safetensors Hugging Face release.
   - Host-RAM Engram cuts inference VRAM **2.67×** for `+0.07 ms/tok` decode cost.
5. **Reproducible Pretokenized Data & Exact Resume (`data_pipeline.py`, `checkpointing.py`):**
   - Document-disjoint `uint16` shards with SHA-256 manifest verification, reusable pinned host ring buffers (`99.1%–100.2%` of synthetic GPU ceiling), disjoint `worker_rank/world_size` sharding, and bitwise-exact interruption/resume (`atol=1e-6`).

## Preset Ladder

| Preset | Stage | Layers / Mixer | Core VRAM Params | Full Params (Core + Experts + Engram) | Context |
|---|---|---|---:|---:|---:|
| `tiny` | Dev / sanity | 6L untied GQA (`d=576`) | ~30.7M | ~30.7M | 2,048 |
| `1b-core` | Stage-1 dense core | 16L untied GQA (`d=1024`) | ~197M | ~197M | 2,048 |
| `1b` | Full `Orrery-1B` | 16L GQA + 5 FlexOlmo experts + DDR5 Engram | ~197M (+router/proj) | **~1.12B** | 2,048 |
| `1b-long-core` | Long-context Stage-1 | 16L 1:1 Mamba-2 DeltaNet + GQA (`d=1024`) | ~210M | ~210M | 8,192 |
| `1b-long` | Full `Orrery-1B-Long` | 16L 1:1 Hybrid + 5 FlexOlmo experts + DDR5 Engram | ~210M (+router/proj) | **~1.14B** | 8,192 |
| `3b-core` | Stage-1 dense core | 20L untied GQA (`d=1536`) | ~497M | ~497M | 2,048 |
| `3b` | Full `Orrery-3B` | 20L GQA + 5 FlexOlmo experts + DDR5 Engram | ~497M (+router/proj) | **~3.02B** | 2,048 |
| `9b-core` | Stage-1 dense core | 24L untied GQA (`d=2048`) | ~1.09B | ~1.09B | 2,048 |
| `9b` | Full `Orrery-9B` | 24L GQA + 7 FlexOlmo experts + DDR5 Engram | ~1.09B (+router/proj) | **~8.77B** | 2,048 |
| `tiny-gguf` | GGUF-native dev (`qwen3`) | 6L untied GQA (`d=576`, `softcap=0`, no Engram) | ~30.7M | ~30.7M | 2,048 |
| `1b-gguf-core` | GGUF-native Stage-1 (`qwen3`) | 16L untied GQA (`d=1024`, `softcap=0`) | ~197M | ~197M | 2,048 |
| `1b-gguf` | GGUF-native MoE (`glm4moe`) | 16L GQA + 5 FlexOlmo experts + shared expert | ~197M (+router) | **~890M** | 2,048 |
| `3b-gguf-core` | GGUF-native Stage-1 (`qwen3`) | 20L untied GQA (`d=1536`, `softcap=0`) | ~513M | ~513M | 2,048 |
| `3b-gguf` | GGUF-native MoE (`glm4moe`) | 20L GQA + 5 FlexOlmo experts + shared expert | ~513M (+router) | **~2.40B** | 2,048 |

## Day-1 Sonder-Inference & `llama.cpp` GGUF Export (`export_gguf.py`)

`orrery/export_gguf.py` is a self-contained, streaming pure-Python GGUF v3 exporter (zero external `gguf` pip install needed):
- **Dense GQA (`num_experts == 1`)** exports 1:1 to `general.architecture = "qwen3"`.
- **FlexOlmo MoE (`num_experts > 1`, Engram-free)** exports 1:1 to `general.architecture = "glm4moe"` (routed Softmax top-k experts + shared expert + QK-RMSNorm + RoPE NEOX, ready for `Sonder-Inference`'s `--n-cpu-moe` Host-RAM expert offloading and `sonder-infer plan/serve/bench`).
- Optional `--quantize Q8_0|Q4_K_M|TQ1_0|TQ2_0|NVFP4` wraps local `llama-quantize.exe` automatically.

```powershell
# Train GGUF-native Orrery-1B Stage-1 core and auto-export BF16 GGUF
.\.venv-cuda\Scripts\python.exe orrery\train_lm.py `
  --preset 1b-gguf-core --data-dir orrery\data_cache `
  --seq-len 2048 --batch-size 8 --grad-accum 1 --steps 10000 `
  --optimizer muon --compile --save-state-every 500 --export-gguf bf16

# Export & quantize any GGUF-native checkpoint manually
.\.venv-cuda\Scripts\python.exe orrery\export_gguf.py `
  --ckpt orrery\hf_release\orrery-1b-gguf --out orrery-1b-q4km.gguf --outtype bf16 --quantize Q4_K_M
```

## Quickstart

```powershell
# 1. Verify full test suite
.\.venv-cuda\Scripts\pytest.exe -v orrery\tests

# 2. Prepare larger pretokenized FineWeb-Edu shards (optional; 20M shard included in orrery/data_cache)
.\.venv-cuda\Scripts\python.exe orrery\data_pipeline.py --out-dir orrery\data_cache --train-tokens 250000000

# 3. Train Stage-1 Orrery-1B core on 1x RTX 5070 Ti (compiled BF16 + Batched Muon + exact resume)
.\.venv-cuda\Scripts\python.exe orrery\train_lm.py `
  --preset 1b-core --data-dir orrery\data_cache `
  --seq-len 2048 --batch-size 4 --grad-accum 2 --steps 10000 `
  --optimizer muon --compile --save-state-every 500

# 4. Losslessly upcycle trained core -> Orrery-1B (5 FlexOlmo experts + Host-RAM Engram)
.\.venv-cuda\Scripts\python.exe orrery\grow_model.py `
  --src orrery\hf_release\orrery-1b-core --dst orrery\hf_release\orrery-1b-init `
  --num-experts 5 --top-k 2 --enable-engram --engram-buckets 1835008 --engram-dim 512

# 5. Dry-run Hugging Face Hub upload verification
.\.venv-cuda\Scripts\python.exe orrery\push_to_hf.py `
  --dir orrery\hf_release\orrery-tiny --repo-id YOUR_USER/orrery-tiny --dry-run
```
