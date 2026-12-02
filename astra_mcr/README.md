# `astra_mcr` — Modular Conditional-Memory & Recursive-Depth Hybrid

A from-scratch, Hugging Face-native (`AutoModelForCausalLM`, `trust_remote_code=True`) language model architecture co-designed for consumer 16 GB GPUs (NVIDIA RTX 5070 Ti CUDA, AMD RX 9060 XT ROCm, or a heterogeneous dual-GPU pool over standard 2.5 GbE Ethernet).

## What is inside

| File | Role |
|---|---|
| `configuration_astra_mcr.py` | Hugging Face `PretrainedConfig` (`model_type="astra_mcr"`) with `auto_map` |
| `modeling_astra_mcr.py` | Self-contained `PreTrainedModel` + `GenerationMixin`: 3:1 chunkwise WY Gated DeltaNet + RoPE GQA, Recursive Trunk with prelude injection / FiLM + rank-16 per-loop adapters / MoR gating, Host-RAM offloadable Engram Conditional Memory, and FlexOlmo MoE FFN |
| `muon.py` | `HybridMuonAdamW` — single-buffer BF16 Newton-Schulz orthogonalized momentum (Muon) for 2D hidden matrices + AdamW for embeddings/1D/Engram |
| `sparseloco.py` | Vendor-agnostic HTTP/TCP outer optimizer implementing DyLU + SparseLoCo (Top-$k$ + int8 + error feedback) + HeLoCo directional staleness filtering |
| `merge_experts.py` | Zero-sync FlexOlmo / Branch-Train-Mix expert merger into one HF safetensors bundle |
| `baseline.py` | Parameter-matched Standard Dense Transformer (Llama-style RoPE + SwiGLU) control |
| `train_ablation.py` | Head-to-head RTX 5070 Ti ablation on Astra's exact-oracle symbolic/quantum tasks |
| `train_lm.py` | Streaming FineWeb-Edu pretraining + clean 16k byte-level BPE tokenizer + HF release packager |
| `push_to_hf.py` | Explicit upload script (`--dry-run` supported) to publish a packaged release to Hugging Face Hub |
| `tests/test_astra_mcr.py` | Mathematical parity, causality, CPU-Engram offload, FlexOlmo merge, SparseLoCo HTTP convergence, and HF reload tests |

## Quickstart

### 1. Run the verification suite
```powershell
.\.venv-cuda\Scripts\python.exe -m pytest -v astra_mcr/tests/test_astra_mcr.py
```

### 2. Run the head-to-head Dense vs. Astra-MCR ablation
```powershell
.\.venv-cuda\Scripts\python.exe astra_mcr/train_ablation.py --steps 1200 --batch 128
```

### 3. Train and package a Hugging Face release (single GPU)
```powershell
.\.venv-cuda\Scripts\python.exe astra_mcr/train_lm.py --preset tiny-hf --steps 600 --engram-device cpu
```

### 4. Scale across Main PC (CUDA) + Node1 (ROCm) over 2.5 GbE (no NCCL)
Start the SparseLoCo coordinator on Main PC (`10.77.0.1:8787`), then run `train_lm.py --coordinator http://10.77.0.1:8787` on both machines with speed-proportional `--sync-every` (e.g. `200` on RTX 5070 Ti, `80` on RX 9060 XT).

### 5. Publish to Hugging Face Hub (when ready)
```powershell
.\.venv-cuda\Scripts\python.exe astra_mcr/push_to_hf.py --dir astra_mcr/hf_release/astra-mcr-tiny-hf --repo-id YOUR_USER/astra-mcr-tiny --dry-run
```
