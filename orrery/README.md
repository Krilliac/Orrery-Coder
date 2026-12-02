# Orrery

**Orrery** is a consumer-hardware-native, Hugging Face-publishable (`AutoModelForCausalLM`, `trust_remote_code=True`) causal language model architecture engineered from scratch to train and scale cleanly on consumer 16 GB GPUs (single RTX 5070 Ti or heterogeneous NVIDIA CUDA + AMD ROCm pools over standard Ethernet) without datacenter GPUs or NVLink.

## Evidence-Driven Architecture

Every architectural default in `Orrery` was selected through controlled, equal-clock, multi-seed ablations on an RTX 5070 Ti over frozen, document-disjoint FineWeb-Edu shards:

1. **Untied RoPE GQA Primary Backbone (`Orrery-1B` / `3B` / `9B`):**
   - Full untied RoPE Grouped-Query Attention with QK-RMSNorm, SwiGLU FFN, and Logit Softcap (`30.0`), using native `SDPA(enable_gqa=True)` and fused chunked cross-entropy (`FLA FusedLinearCrossEntropyLoss` with exact PyTorch checkpointed fallback).
   - Beat 4-pass weight-tied recursion by **>1.1 nats** and **2.2×–3.3× throughput** during from-scratch pretraining, and outperformed hybrid linear-attention controls across all tested seeds at `seq=512` and `seq=2048` (with **4.1× stronger deep-context utilization** across positions `0..511 → 1024..2047`).
2. **First-Class Mamba-2 Gated DeltaNet (`Orrery-Long` `8k+` Context):**
   - Canonical multi-scale `-exp(A_log) * softplus(alpha_proj(x) + dt_bias)` Gated DeltaNet fused inside `flash-linear-attention` Triton kernels (plus an exact pure-PyTorch chunkwise fallback that solves the unit-triangular system in FP32).
   - Crosses ahead of pure GQA on training throughput at **`seq >= 4096`** (`+5.2%` at `4k`, **`+12.2%–16.7%` at `8k`**) while cutting inference KV-cache memory **2×–3×** (`1b-long-core` / `1b-long` presets).
3. **Shape-Batched Hybrid Muon + AdamW (`muon.py`):**
   - Verified **−0.79 nats better validation loss per hour** and **2.09× smaller GPU optimizer state** than fused AdamW on the exact same model and data stream.
4. **Zero-Sync FlexOlmo Sparse Experts & Host-RAM Engram Growth (`grow_model.py`, `merge_experts.py`):**
   - Train a fast Stage-1 core (no weight-tied recursion) (`1b-core`, `3b-core`, `9b-core`), then losslessly upcycle into **FlexOlmo sparse MoE experts** (`down_proj=0` at step 0) and **Host-RAM Engram Conditional Memory** (`val_proj=0` at step 0) adhering to DeepSeek's U-optimal **~75% MoE / ~25% Engram** sparse capacity split.
   - Independent consumer GPUs (CUDA + ROCm) train disjoint experts with **zero cross-node sync** and merge cleanly into a single safetensors Hugging Face release.
   - Host-RAM Engram cuts inference VRAM **2.67×** for `+0.07 ms/tok` decode cost.
5. **Reproducible Pretokenized Data & Exact Resume (`data_pipeline.py`, `checkpointing.py`):**
   - Document-disjoint `uint16` shards with SHA-256 manifest verification, reusable pinned host ring buffers (`99.1%–100.2%` of synthetic GPU ceiling), disjoint `worker_rank/world_size` sharding, and bitwise-exact interruption/resume (`atol=1e-6`).

## Preset Ladder

Exact counts from `OrreryForCausalLM(...).parameter_summary()` at `vocab_size=16384`; `tests/test_orrery.py::test_orrery_presets_meta_instantiate` asserts the Total and Active columns to the integer.

| Preset | Stage | Layers / Mixer | Total params | Active per token | On GPU (total minus Engram table) | Context |
|---|---|---|---:|---:|---:|---:|
| `tiny` | Dev / sanity | 6L GQA (`d=576`) | 30,683,712 | 30,683,712 | 30,683,712 | 2,048 |
| `1b-core` | Stage-1 dense core | 16L GQA (`d=1024`) | 197,176,320 | 197,176,320 | 197,176,320 | 2,048 |
| `1b` | Full `Orrery-1B` | 16L GQA + shared FFN + 5 routed experts (top-2) + Engram | 1,125,254,145 | 475,137,537 | 890,373,121 | 2,048 |
| `1b-long-core` | Long-context Stage-1 | 16L 1:1 Mamba-2 DeltaNet + GQA (`d=1024`) | 218,532,736 | 218,532,736 | 218,532,736 | 8,192 |
| `1b-long` | Full `Orrery-1B-Long` | 16L 1:1 hybrid + shared FFN + 5 routed experts (top-2) + Engram | 1,146,610,561 | 496,493,953 | 911,729,537 | 8,192 |
| `3b-core` | Stage-1 dense core | 20L GQA (`d=1536`) | 512,831,488 | 512,831,488 | 512,831,488 | 2,048 |
| `3b` | Full `Orrery-3B` | 20L GQA + shared FFN + 5 routed experts (top-2) + Engram | 3,031,149,569 | 1,269,542,401 | 2,402,003,969 | 2,048 |
| `9b-core` | Stage-1 dense core | 24L GQA (`d=2048`) | 1,090,638,848 | 1,090,638,848 | 1,090,638,848 | 2,048 |
| `9b` | Full `Orrery-9B` | 24L GQA + shared FFN + 7 routed experts (top-2) + Engram | 8,751,891,457 | 2,754,037,249 | 6,906,397,697 | 2,048 |
| `tiny-gguf` | GGUF-native dev (`qwen3`) | 6L GQA (`d=576`, `softcap=0`, no Engram) | 30,679,104 | 30,679,104 | 30,679,104 | 2,048 |
| `1b-gguf-core` | GGUF-native Stage-1 (`qwen3`) | 16L GQA (`d=1024`, `softcap=0`) | 197,168,128 | 197,168,128 | 197,168,128 | 2,048 |
| `1b-gguf` | GGUF-native MoE (`glm4moe`) | 16L GQA + shared FFN + 5 routed experts (top-2) | 889,310,208 | 474,074,112 | 889,310,208 | 2,048 |
| `3b-gguf-core` | GGUF-native Stage-1 (`qwen3`) | 20L GQA (`d=1536`, `softcap=0`) | 512,819,200 | 512,819,200 | 512,819,200 | 2,048 |
| `3b-gguf` | GGUF-native MoE (`glm4moe`) | 20L GQA + shared FFN + 5 routed experts (top-2) | 2,400,409,600 | 1,267,947,520 | 2,400,409,600 | 2,048 |

How to read the table:

- **Embeddings are tied in every preset** (`tie_word_embeddings=True`: `lm_head.weight` is `embed_tokens.weight`), so the output head adds no parameters. Where this README says "untied" it means **no weight-tied recursion** (`num_recursions=1`: every layer has its own weights). It never refers to the embeddings.
- **Total is not what a token uses in the MoE presets.** Each token runs the shared FFN plus its top-2 routed experts and reads one Engram row per hash head, so `1b` uses about **475M** parameters per token out of 1.125B (`1b-long` ~496M, `3b` ~1.27B, `9b` ~2.75B). "Active per token" is total minus the routed experts outside the top-k minus the Engram table plus the rows one token reads. Compare an MoE preset to a dense model by its active count, not its total.
- **On GPU** is `core_vram_params` from `parameter_summary()`: everything except the Engram table, which sits in host RAM with `engram_device="cpu"`. It still includes every routed expert (890M for `1b`, not the 197M of `1b-core`).
- The `*-core` presets are the dense Stage-1 models that `grow_model.py` upcycles into the full presets.

## Expert Merge: Read This First

`merge_experts.py` splices each branch's `experts.<idx>` tensors into the base checkpoint. It does **not** touch the router:

- The router is initialised at random when `grow_model.py` creates the experts, is frozen in every expert branch (`freeze_for_expert(..., train_router=False)`), and is copied unchanged from the base into the merged model. No stage trains it.
- So an expert is trained only on the tokens a random router happened to send it, and after the merge it also fires on tokens from the other branches' data, which it never saw. With top-2 routing, two experts that were each trained alone are summed.
- The merge is therefore a weight splice, not a validated FlexOlmo / Branch-Train-Mix merge (those train a router or router embedding per expert, or fine-tune the router after mixing). **Measure the merged model's validation loss against the base and against each branch before using it.**
- `merge_experts.py` refuses a branch whose non-expert tensors differ from the base, because such a branch trained its expert against a different core.
- While every router is frozen the load-balancing loss is reported as `aux_loss` but not added to `loss`; it is averaged over MoE layers and ignores padded positions.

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
