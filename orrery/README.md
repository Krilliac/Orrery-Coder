# Orrery

**Orrery** is a consumer-hardware-native, Hugging Face-publishable (`AutoModelForCausalLM`, `trust_remote_code=True`) causal language model architecture engineered from scratch to train and scale cleanly on consumer 16 GB GPUs (single RTX 5070 Ti or heterogeneous NVIDIA CUDA + AMD ROCm pools over standard Ethernet) without datacenter GPUs or NVLink.

For coding chat, tool-assisted workspace sessions, post-training, and evaluation, see the [coding runbook](CODING.md).

> **Current model.** The model being trained now is the from-scratch preset `zero-core-1b-gqa`
> (968,973,331 parameters with `--attn-value-residual`; see [Orrery-Zero presets](#orrery-zero-presets)).
> Its architecture is specified in [docs/ARCHITECTURE.md](../docs/ARCHITECTURE.md) and its training in
> [docs/TRAINING.md](../docs/TRAINING.md). The ablations summarised below were run on FineWeb-Edu shards
> and predate that track; `zero-core-1b-gqa` trains on a multi-language code corpus and turns off the
> logit soft-cap and every optional pillar described here.

## Evidence-Driven Architecture

Every architectural default in `Orrery` was selected through controlled, equal-clock, multi-seed ablations on an RTX 5070 Ti over frozen, document-disjoint FineWeb-Edu shards:

1. **Untied RoPE GQA Primary Backbone (`Orrery-1B` / `3B` / `9B`):**
   - Full untied RoPE Grouped-Query Attention with QK-RMSNorm, SwiGLU FFN, and Logit Softcap (`30.0`, the configuration default; every `zero-core-*` preset sets `0.0`), using native `SDPA(enable_gqa=True)` and fused chunked cross-entropy (`FLA FusedLinearCrossEntropyLoss` with exact PyTorch checkpointed fallback).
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
5. **Reproducible Pretokenized Data & Resume (`data_pipeline.py`, `checkpointing.py`):**
   - `uint16` shards with SHA-256 manifest verification, validation and training documents kept apart from each other and from the documents the tokenizer was trained on (whole parquet row groups for local files, document ranges for a Hub stream), reusable pinned host ring buffers (`99.1%–100.2%` of synthetic GPU ceiling, measured before the per-slot copy events were added), and disjoint `worker_rank/world_size` sharding.
   - An interrupted run resumed from its saved state continues the same trajectory: checked on CPU on a small model to `atol=1e-6` over 8 steps (`tests/test_data_resume.py`). It is not claimed to be bitwise identical, and not on GPU.
6. **Orrery-Delta 4-Pillar Step-0-Lossless Adaptive Architecture (`delta_core.py`, Round 12):**
   - Opt-in (`use_adaptive_loop`, `use_delta_head`, `use_pkm_memory`, `use_mental_compiler`), strictly causal, and initialized to exact `0.0` step-0 logit divergence (`AutoModelForCausalLM(..., trust_remote_code=True)` compatible):
     1. *Adaptive Middle Loop (`AdaptiveMiddleLoop`):* Surprise-gated extra middle trunk passes with closed-at-init low-rank message injection.
     2. *Contrastive Delta Output Head (`DeltaOutputHead`):* Causal context-copy pointer, orthogonal mutation gate `alpha_t`, and copy-suppression when mutating (`alpha_t > 0.5`).
     3. *Host-RAM Product-Key Micro-Memory + `EpisodicVault`:* `256 × 256 = 65,536` CPU-resident slots with zero-gradient WASI-verified episodic fast-writes (`write_verified_episode`).
     4. *Mental Compiler Head (`MentalCompilerHead`):* Execution-outcome value head + unassisted `K`-draft internal lookahead (`generate_with_mental_compiler`).
   - Equal-seed 300-step 135M ablation on AMD RX 9060 XT showed `Adaptive Middle Loop + PKM` beat both Dense (`1.94501` CE, `22.04%` diverging-tok acc) and FlexOlmo MoE (`1.95163` CE, `19.41%`) at **1.92544 CE** and **22.56%** (`2,245.5 tok/s`); scaled to 1B (`Orrery-Delta-1B` `K=1`), it led the Round-12 shootout (report removed from the tree; see git history before commit `8057802`).

## Preset Ladder

Exact counts from `OrreryForCausalLM(...).parameter_summary()` at `vocab_size=32768`, the default size of a newly built tokenizer (`train_lm.DEFAULT_VOCAB_SIZE`); `tests/test_orrery.py::test_orrery_presets_meta_instantiate` asserts the Total and Active columns to the integer. The embedding is the only vocab-dependent tensor, so a checkpoint on the older 16,384-token tokenizer (such as the bundled `hf_release/_tokenizer_cache`) has `16,384 x d` fewer parameters in every column (`tiny` 30,683,712; `1b-core` 197,176,320).

| Preset | Stage | Layers / Mixer | Total params | Active per token | On GPU (total minus Engram table) | Context |
|---|---|---|---:|---:|---:|---:|
| `tiny` | Dev / sanity | 6L GQA (`d=576`) | 40,120,896 | 40,120,896 | 40,120,896 | 2,048 |
| `1b-core` | Stage-1 dense core | 16L GQA (`d=1024`) | 213,953,536 | 213,953,536 | 213,953,536 | 2,048 |
| `1b` | Full `Orrery-1B` | 16L GQA + shared FFN + 5 routed experts (top-2) + Engram | 1,142,031,361 | 491,914,753 | 907,150,337 | 2,048 |
| `1b-long-core` | Long-context Stage-1 | 16L 1:1 Mamba-2 DeltaNet + GQA (`d=1024`) | 235,309,952 | 235,309,952 | 235,309,952 | 8,192 |
| `1b-long` | Full `Orrery-1B-Long` | 16L 1:1 hybrid + shared FFN + 5 routed experts (top-2) + Engram | 1,163,387,777 | 513,271,169 | 928,506,753 | 8,192 |
| `3b-core` | Stage-1 dense core | 20L GQA (`d=1536`) | 537,997,312 | 537,997,312 | 537,997,312 | 2,048 |
| `3b` | Full `Orrery-3B` | 20L GQA + shared FFN + 5 routed experts (top-2) + Engram | 3,056,315,393 | 1,294,708,225 | 2,427,169,793 | 2,048 |
| `9b-core` | Stage-1 dense core | 24L GQA (`d=2048`) | 1,124,193,280 | 1,124,193,280 | 1,124,193,280 | 2,048 |
| `9b` | Full `Orrery-9B` | 24L GQA + shared FFN + 7 routed experts (top-2) + Engram | 8,785,445,889 | 2,787,591,681 | 6,939,952,129 | 2,048 |
| `tiny-gguf` | GGUF-native dev (`qwen3`) | 6L GQA (`d=576`, `softcap=0`, no Engram) | 40,116,288 | 40,116,288 | 40,116,288 | 2,048 |
| `1b-gguf-core` | GGUF-native Stage-1 (`qwen3`) | 16L GQA (`d=1024`, `softcap=0`) | 213,945,344 | 213,945,344 | 213,945,344 | 2,048 |
| `1b-gguf` | GGUF-native MoE (`glm4moe`) | 16L GQA + shared FFN + 5 routed experts (top-2) | 906,087,424 | 490,851,328 | 906,087,424 | 2,048 |
| `3b-gguf-core` | GGUF-native Stage-1 (`qwen3`) | 20L GQA (`d=1536`, `softcap=0`) | 537,985,024 | 537,985,024 | 537,985,024 | 2,048 |
| `3b-gguf` | GGUF-native MoE (`glm4moe`) | 20L GQA + shared FFN + 5 routed experts (top-2) | 2,425,575,424 | 1,293,113,344 | 2,425,575,424 | 2,048 |

How to read the table:

- **Embeddings are tied in every preset** (`tie_word_embeddings=True`: `lm_head.weight` is `embed_tokens.weight`), so the output head adds no parameters. Where this README says "untied" it means **no weight-tied recursion**: every preset runs the trunk once (`num_recursions=1`), so every layer has its own weights and default runs reuse no layer. Optional weight-tied recursive depth exists in the model (`num_recursions>1`, "Weight-Tied Recursive Hybrid Trunk" in `modeling_orrery.py`) but no preset enables it, and the GGUF export refuses it. It never refers to the embeddings, which are tied.
- **Total is not what a token uses in the MoE presets.** Each token runs the shared FFN plus its top-2 routed experts and reads one Engram row per hash head, so `1b` uses about **492M** parameters per token out of 1.142B (`1b-long` ~513M, `3b` ~1.29B, `9b` ~2.79B). "Active per token" is total minus the routed experts outside the top-k minus the Engram table plus the rows one token reads. Compare an MoE preset to a dense model by its active count, not its total.
- **On GPU** is `core_vram_params` from `parameter_summary()`: everything except the Engram table, which sits in host RAM with `engram_device="cpu"`. It still includes every routed expert (907M for `1b`, not the 214M of `1b-core`).
- The `*-core` presets are the dense Stage-1 models that `grow_model.py` upcycles into the full presets.

### Orrery-Zero presets

The `PRESETS.update(...)` block in `train_lm.py` also defines ten `zero-core-*` presets for the from-scratch Orrery-Zero track
(all on `_ZERO_CORE_COMMON`: tied embeddings, no Engram, one expert, no MTP,
logit soft-cap `0.0`, chunked cross-entropy). They are not in the table above or in
`test_orrery_presets_meta_instantiate`; the sizes below are the ones stated in each preset's comment,
except for `zero-core-1b-gqa`, whose count is derived exactly in
[docs/ARCHITECTURE.md](../docs/ARCHITECTURE.md#4-parameter-count-968973331).

| Preset | Shape (layers, `d`, MLP, heads Q/KV) | Size per preset comment |
|---|---|---:|
| `zero-core-30m-gqa` | 10L GQA, 384, 1,152, 6/2 | 29.80M |
| `zero-core-smoke-60m` | 8L GQA, 512, 1,408, 8/2 | 39.33M |
| `zero-core-62m-gqa` | 16L GQA, 512, 1,408, 8/2 | 61.88M |
| `zero-core-62m-hybrid` | 16L 3:1 GatedDeltaNet:GQA, 512, 1,088, 8/2 | 62.07M |
| `zero-core-62m-deepthin` | 30L GQA, 384, 1,088, 6/2 | 62.01M |
| `zero-core-125m-deepthin` | 30L GQA, 576, 1,536, 9/3 | 125.08M |
| `zero-core-150m-gqa` | 16L GQA, 768, 2,688, 12/4 | 149.45M |
| `zero-core-150m-hybrid` | 16L 3:1 GatedDeltaNet:GQA, 768, 2,240, 12/4 | 149.81M |
| `zero-core-350m-gqa` | 24L GQA, 1,024, 3,456, 16/4 | 351.33M |
| `zero-core-1b-gqa` | 20L GQA, 2,048, 5,632, 16/4, head dim 128 | 968,973,312 (968,973,331 with `--attn-value-residual`) |

The live `zero-core-1b-gqa` run adds `--intra-doc-mask` and `--attn-value-residual` (flags defined in `build_arg_parser`).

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
- Optional `--quantize Q8_0|Q4_K_M|TQ1_0|TQ2_0|NVFP4` runs `llama-quantize` from `--quantize-bin`, else `ORRERY_LLAMA_BIN_DIR`, else PATH (no install path is guessed; an error names these if none is found).
- `tokenizer.ggml.add_bos_token` follows the tokenizer: `true` for tokenizers built by `train_lm.py` (their post-processor prepends `<bos>`, as every training document starts with it), else `tokenizer_config.json`'s `add_bos_token`, else `false`. The default chat template writes no BOS, and a custom template that writes one is refused when `add_bos_token` is true, so the prompt gets exactly one. Checked once by Antigravity on 2026-11-28 against `llama-server` (single-BOS parity for `qwen3` and `glm4moe` exports); no test in this repo reproduces it.

```powershell
# Train GGUF-native Orrery-1B Stage-1 core and auto-export BF16 GGUF
.\.venv-cuda\Scripts\python.exe orrery\train_lm.py `
  --preset 1b-gguf-core --data-dir orrery\data_32k --tokenizer-dir orrery\tokenizer_32k `
  --seq-len 2048 --batch-size 8 --grad-accum 1 --steps 10000 `
  --optimizer muon --compile --save-state-every 500 --export-gguf bf16

# Export & quantize any GGUF-native checkpoint manually
.\.venv-cuda\Scripts\python.exe orrery\export_gguf.py `
  --ckpt orrery\hf_release\orrery-1b-gguf --out orrery-1b-q4km.gguf --outtype bf16 --quantize Q4_K_M
```

## Tokenizer, Data and Training Flags

Order of work for a new run: build the tokenizer, prepare shards with it, train on the shards.

**Tokenizer (`train_lm.py --build-tokenizer-only`)**

- `--tokenizer-dir DIR`: where the tokenizer is built, or loaded from if it already exists (an existing one is never rebuilt).
- `--vocab-size` (default 32,768): 64 reserved special tokens at ids 0-63 (the 40-entry `orrery.formats` table at ids 0-39: `<pad> <bos> <eos> <unk>`, six chat markers, FIM, repo/file, tool-call and think markers, `<|reserved_0|>`..`<|reserved_17|>`; then `<|reserved_18|>`..`<|reserved_41|>`; `NUM_SPECIAL_TOKENS` and `build_special_tokens` in `train_lm.py`), all 256 byte symbols, then merges. A `<bos>` post-processor makes `tokenizer(prompt)` start with `<bos>`. The tokenizer of the live `zero-core-1b-gqa` run, `tok32k_ml_v2`, was not built with this default: it has only the 40 table entries as specials (ids 0-39); see [docs/TRAINING.md](../docs/TRAINING.md#13-tokenizer-tok32k_ml_v2).
- `--tokenizer-sample-bytes` (default 1 GiB): how much text the tokenizer is trained on. `--tokenizer-sample-prob` (default 1.0) keeps each document read with the given probability; below 1.0 about `1/p` times as much is read for the same bytes.
- `--data-files PATH`: sample local parquet files instead of streaming from the Hub. `PATH` is a directory (its `*.parquet`), a glob, or one file; files are ordered by file name. The sample is whole row groups taken at a fixed stride over the row groups of all files (group `(start + i * step) mod G`, with `step` near `G / 1.618` and coprime with `G`, and `start` derived from `--seed` and the files' row-group table), read until the byte target is reached. The stride is not an equal spacing: how many groups are needed is only known after reading them, and this stride keeps any number of groups spread over the whole corpus (on the 14-file FineWeb-Edu `sample/10BT` set, the first 220 of 9,673 row groups fall in every file, 27 to 92 groups apart). `--dataset-revision REV` is recorded as given.
- Without `--data-files` the tokenizer reads the head of the Hub stream in order. That sample is head-biased: it only sees the start of the dataset, in whatever order the dataset is stored (FineWeb-Edu is stored in crawl-dump blocks).
- `tokenizer_build.json` in the tokenizer directory records the source (dataset, split, revision, file names and sizes), `sample_layout`, and what was read: `row_groups` (`[file_index, row_group]` pairs) for local files, or `docs_consumed`, the number of leading documents, for a stream.
- `--allow-legacy-tokenizer`: a new run refuses a tokenizer that lacks byte symbols or the `<bos>` post-processor (the bundled 16,384-token `hf_release/_tokenizer_cache` is one) unless this is passed. Runs continued with `--resume` or `--resume-state` keep their tokenizer without it.

**Data prep (`data_pipeline.py`)**

- `--data-files PATH` / `--dataset-revision REV`: same local parquet source; the manifest records each file's name, size and row count and the revision string. Tokenizer, validation and training are three disjoint sets of whole row groups:
  - tokenizer: the row groups listed in `tokenizer_build.json`, which are never read by the prep;
  - validation: whole row groups from the same stride, leaving out the tokenizer's, until `--val-tokens` tokens (default 2,097,152) are written. `--split-seed` defaults to the tokenizer's seed, so validation continues the stride where the tokenizer sample stopped;
  - training: every row of every remaining row group (all except the tokenizer's and the validation set's), in file order.
  The manifest's `row_group_split` lists `tokenizer`, `val`, and `excluded_from_train` (their union; training reads every remaining row group in file order), and the prep raises instead of writing a manifest if it read an excluded row group for training. `--val-docs` is not used with `--data-files`.
- Without `--data-files` the Hub dataset `--dataset`/`--config` is streamed and split by position, head first: the tokenizer's documents, then `--val-docs` validation documents (default 1500), then training. Like the tokenizer sample, that validation set is head-biased.
- `--skip-tokenizer-docs N`: leading documents to skip (with `--data-files`: the row groups holding them are excluded as well). Default: taken from `tokenizer_build.json`; a smaller `N` on the same source is refused. The manifest's `tokenizer_sample.disjoint_from_val_and_train` is `true` only when that was checked against the build record (same dataset, config, split and revision, or the same files), and `null` otherwise (for a tokenizer with no build record such as the bundled one, or a row-group tokenizer used against a different source, `N` must be given; for a stream-built tokenizer from another source, its recorded `docs_consumed` is skipped with a warning).
- `--train-tokens`, `--shard-tokens` (default 100M per `train_NNN.bin`; `0` writes one `train.bin`), `--shuffle-seed` (default `1337`; documents are shuffled inside each shard only with no global shuffle; `-1` keeps stream order), `--resume` (keep finished shards and append).
- `--finalize-exhausted --out-dir DIR --data-files SRC`: for a prep that ended with "Dataset exhausted" (manifest `complete: false`). Hashes every shard and `val.bin` in full, checks the files are the ones the manifest was made from, and proves the train shards hold every row of every non-excluded row group; only then it keeps `manifest.pre-finalize.json` and atomically rewrites `manifest.json` with `complete: true`, `target_train_tokens` = the real count and a `finalized` record (`reason`, `original_target`, `finalized_utc`, `code_commit`). An interrupted prep, a changed shard or a different source is refused; only local-parquet preps can be finalized (a Hub-stream manifest is refused until prep itself records exhaustion), and other prep options given with the flag are rejected. A `manifest.pre-finalize.json` that differs from the current manifest also stops it (move or delete it after checking, e.g. after a `--resume` rewrote the manifest). Running it again is a no-op. `verify_manifest` accepts the finalized form and rejects an inconsistent one. **Finalizing changes `manifest.json`'s bytes**, and a training state records the manifest's SHA-256 (`checkpointing.py`), so states saved against the pre-finalize manifest will not resume; copying `manifest.pre-finalize.json` back over `manifest.json` restores that.
- Special-token text inside a document (`<eos>`, `<|im_start|>`, ...) is encoded as plain bytes; the only special ids in a shard are the `<bos>`/`<eos>` placed around each document.

**Training (`train_lm.py`)**

**RTX 5070 Ti on Windows.** The launcher uses the `1b-core` model, compiled blocks, cuDNN attention, 1,024-token sequences, a batch of 16, and two accumulation steps. Each update processes 32,768 tokens. Supply a CUDA-enabled Python environment, prepared shards, and their matching tokenizer.

```powershell
.\orrery\train_rtx5070ti.ps1 -Python .\.venv-cuda\Scripts\python.exe `
  -DataDir .\orrery\data_32k -TokenizerDir .\orrery\tokenizer_32k `
  -Out .\runs\cuda-1b-core -Steps 1000
```

The launcher defaults to AdamW with BF16 autocast. Add `-Fp8` for TorchAO FP8 training, or `-Optimizer muon` for batched Muon with a learning rate of 0.001. Confirm the FP8 activation count in the startup log when using that option. Native trainer options remain available through `-TrainingArgs`, for example `@('--resume-state', 'latest')`.

On the 16 GB RTX 5070 Ti with PyTorch 2.14.1+cu130 and a 32,768-token FineWeb-Edu vocabulary, two 18-update trials per configuration measured **27.9K tokens/s** with eager BF16 (batch 8, accumulation 4), **43.9K** with the compiled BF16 launcher settings, and **54.6K** with FP8. These are medians over updates 4–18 with the same data, sequence length, effective batch, and AdamW settings. The compiled runs reserved approximately 13.6 GiB in BF16 and 11.2 GiB in FP8. Compilation and export add wall time outside that measurement.

For a smaller memory footprint, `-TrainingArgs @('--batch-size', '8', '--grad-accum', '4')` keeps the same tokens per update. One compiled BF16 trial measured 43.2K tokens/s and 8.8 GiB of reserved GPU memory with those settings.

In a 100-update FP8 comparison (3,276,800 training tokens, seed 1, six warmup updates), AdamW sustained 54.6K tokens/s and finished at held-out loss 6.8352. Muon sustained 48.5K tokens/s and finished at 6.1612 on the same 16,368 scored targets. These measurements cover the start of training.

On Windows, `--device directml:N --optimizer adamw` selects DirectML adapter `N` for eager FP32 training. Use an isolated Python 3.12 environment for the DirectML wheel. The following PowerShell commands list the adapters and run the small hardware checks from the checkout:

```powershell
$packages = @('--with', 'torch-directml==0.2.5.dev240914', '--with', 'transformers==4.49.0', '--with', 'numpy<2', '--with', 'pytest')
uv run --no-project --isolated --python 3.12 @packages python -c "import torch_directml as d; print([(i, d.device_name(i).rstrip(chr(0))) for i in range(d.device_count())])"
$env:ORRERY_TEST_DIRECTML = '1'
uv run --no-project --isolated --python 3.12 @packages python -m pytest -q orrery/tests/test_directml_training.py orrery/tests/test_directml_checkpoint.py
```

Use the Radeon index printed on that machine in your normal training command. For example, append `--device directml:1 --optimizer adamw` when the Radeon is adapter 1. On a machine with multiple Radeons, set `ORRERY_TEST_DIRECTML_ADAPTER` to the desired index for the hardware tests. The default `--device auto` uses PyTorch's CUDA/ROCm device when available and otherwise selects CPU. The DirectML path supports portable checkpoints and safetensors export. FP8, Muon, compiled kernels, and explicit CUDA attention backends require a different training configuration.

- Run length and schedule: `--steps`, or `--total-tokens N` (trains for `N` tokens and keys the LR schedule on tokens seen). `--schedule wsd|cosine`, `--warmup` (steps), `--decay-frac` (final WSD decay share, default 0.15), `--min-lr-ratio` (final LR as a fraction of the peak; default 0.0 for `wsd`, 0.1 for `cosine`).
- Data: `--data-dir` (shards + `manifest.json`, verified by SHA-256 at start; see `--verify-data` below). A run that needs more tokens than are unread stops before training unless `--allow-epochs` is passed (each further epoch starts at a seeded offset). A manifest marked `"complete": false` is refused unless `--allow-incomplete-data`.
- `--verify-data {cached,full}` (default `cached`): hashing 98 x 200 MB shards at every launch idles the GPU for minutes, so a shard is trusted without re-hashing when `<data-dir>/.verified_sha256.json` records that the manifest's exact digest was verified for a file with the same size, mtime and inode (where the filesystem reports one), plus, on Linux/macOS, the same ctime. Anything else is hashed in full and the entry refreshed; a mismatch still stops the run and is never cached. A cache with an unknown `version` is ignored and rewritten. The launch prints `N hashed, M trusted from cache`. A corrupt, unreadable or unwritable cache warns and falls back to full hashing; a missing cache is silent. **Limitation (per OS):** on Windows an in-place edit that preserves size, mtime and inode defeats the cache, because there is no ctime check; on Linux/macOS the ctime check catches `cp -p`, `rsync -t`, `touch -r` and any other write or `utime`, since ctime cannot be set from user space; on Windows `st_ctime` is the creation time, so that check is not made there and anything that restores size and mtime (copy tools that preserve times) is trusted. Cache entries written without a ctime are re-hashed on Linux/macOS. Use `--verify-data full` before a long run if in doubt; it never reads or trusts the cache, hashes everything and rewrites it. The only other caller of `verify_manifest`, `finalize_exhausted_prep`, always hashes in full (`use_cache=False`); prep hashes shards directly.
- Pre-launch safety rules (review fixes):
  - **Resume identity.** `run_config` also records `fp8` (`requested`, `active`, `converted_modules`) and `model_config` (every `OrreryConfig` constructor field except `engram_device`: `rope_theta`, `rms_norm_eps`, `logit_softcap`, `residual_init`, the E4 flags, MoE and MTP settings, ...). `--resume-state` refuses any difference by name unless `--allow-resume-mismatch`. `run_config` also records `tokenizer_sidecars_sha256`, a hash over `special_tokens_map.json`, `tokenizer_build.json` and `tokenizer_config.json` next to `tokenizer.json` (a missing file is part of the hash). **A state written before it was recorded is refused (`tokenizer_sidecars_sha256`): `--allow-resume-mismatch` once, as for the two records above.** **States written by the older code have neither record and are therefore refused (`model_config.__recorded__`, `fp8.*`): resuming the already-running E-runs needs `--allow-resume-mismatch` once.** `--fp8` on CUDA aborts the run if no module is eligible or the conversion fails after some modules were swapped; without CUDA it is ignored and recorded as inactive.
  - **Argument checks.** Counts such as `--grad-accum`, `--num-recursions`, `--val-batches`, `--steps`, `--batch-size`, `--seq-len` must be at least 1 (and `--eval-every` etc. not negative); the run fails before the model is built.
  - **Data verification.** A shard whose size/mtime/inode changes while it is hashed is hashed again; if it never holds still verification aborts. Shard names in `manifest.json` must be plain file names (no separators, drive, UNC or `..`; checked before any filesystem access), and a shard that is a symlink or junction pointing outside the data directory, or an alias (same file) of another shard, is refused. A `tokenizer_dir` in the manifest that starts with a backslash (UNC, `\\?\`, `\\.\`, `\??\UNC\...`) or `//` (or a single `/` on Windows) is refused too, before any filesystem access; when `--tokenizer-dir` is omitted and the manifest's directory is used, the launch says so.
  - **Releases.** The default release directory is `<out>/orrery-<preset>-<run_id>`; an explicit `--release-name` must stay under `--out` (no absolute path, `..`, or `--out` itself) and is refused if another run (other than the run being resumed) already wrote it. Local absolute paths are stripped from the published `training_metrics.json` and model card (the in-memory metrics keep them).
  - **Publishing.** `push_to_hf.py` uploads only an explicit allowlist (config, tokenizer files, the two `.py` files, `README.md`, `training_metrics.json`, the safetensors weights/index/shards) and prints exactly what it uploads. **`.gguf` files are no longer uploaded.**
  - **Training states are read without running code.** `--resume-state` files (and the `latest` pointer probe) load with `torch.load(weights_only=True)` plus an allowlist of the NumPy RNG-state classes, so a crafted state cannot execute pickled code; existing states still load. A state that does not fit stops with an error naming `--trust-legacy-state-pickle`, a one-time flag that falls back to full pickle with a warning (only for a file you wrote yourself). `latest.json` never names a target outside the state directory (a `path` that is absolute, UNC, drive-qualified or contains `..` is refused before any filesystem call). Branching from a state outside `--out` (`--resume-state B/runs/R0/state.step...pt --out A`) first records `path: null` plus an informational `parent_file`, then copies the parent onto `training_state.pt`, and only then records `path: training_state.pt`. If that copy fails (for example a sharing violation), `--resume-state latest` stops with an error asking you to pass the state file explicitly; it never falls back to the older run's `training_state.pt`. The same error is raised for any existing `latest.json` that is unreadable or names no usable state (a directory with no `latest.json` at all, the older flat layout, still uses `training_state.pt`). Release names: an explicit `--release-name` whose existing `training_metrics.json` has no `run_id` (written before run ids existed) counts as another run's release and is refused. `runs` is reserved: `--release-name runs` or anything under `runs/` is refused.
  - **Remote-code pointers.** `OrreryConfig` always writes the three local `auto_map` entries and drops `custom_pipelines`, whatever the source config carried; `train_lm` releases, `grow_model` and `merge_experts` scrub `config.json` and `tokenizer_config.json` (no tokenizer `auto_map`, built-in tokenizer class only), and `grow_model`/`merge_experts` write a fresh minimal `README.md` instead of copying the source's. `push_to_hf.py` refuses to upload a folder whose JSON has an `auto_map`/`custom_pipelines` value containing `--` or naming a module other than `configuration_orrery`/`modeling_orrery`, or any tokenizer `auto_map`.
  - **GGUF export** refuses a tokenizer that is not ByteLevel-BPE with no normalizer, a ByteLevel pre-tokenizer (regex on, no prefix space) and a ByteLevel decoder.
- `--attn-backend {auto,cudnn,efficient,math}` (default `auto`): runtime-only SDPA kernel choice for the GQA layers (never written to the config, checkpoint or GGUF). `cudnn` tries cuDNN attention, then mem-efficient, then math, falling back when cuDNN does not support the input (an error inside cuDNN after it was selected is not retried); on an RTX 5070 Ti it ran about 7% faster end to end than `auto` in a 150-step 1b-core check (loss parity not yet established, so the default is unchanged).
- Model shape and init overrides on top of a preset (all default to the preset's value; presets are not edited): `--hidden-size`, `--intermediate-size`, `--num-attention-heads`, `--num-key-value-heads`, `--residual-init {scaled,uniform}`, plus `--trunk-layers` (a uniform trunk list such as 16 x gqa is resized; a mixed list such as deltanet/gqa needs `--trunk-types` with the new length, otherwise it is an error). `head_dim` is not a flag: it stays `hidden_size // num_attention_heads`. Checked at start-up: all positive, `hidden_size % num_attention_heads == 0`, `num_attention_heads % num_key_value_heads == 0`, and (when any shape flag is given) the derived `head_dim = hidden_size // num_attention_heads` is a multiple of 8. The width and head flags are GQA-only and are refused while any layer is deltanet (use `--trunk-types` to make every layer gqa). A fresh run prints one `Model shape overrides: ...` line with the applied flags, the resulting shape and the total parameter count; the saved `config.json` holds the overridden shape, and `--resume-state` refuses a state whose hidden size, FFN size, head counts or residual init differ (`--allow-resume-mismatch` overrides); a state saved before the head/kv/residual keys were recorded is compared against what such a run must have used (its preset's head and kv counts, residual init `scaled`; with a preset that no longer exists only the residual init is checked). Combining these flags with `--resume` (HF checkpoint) is an error naming the flags; the checkpoint keeps its own config.
- Validation: `--val-tokens` (default 2,097,152; the first N tokens of `val.bin`, independent of batch size and sequence length). The reported `val_tokens` counts scored next-token targets, rows x (seq_len - 1) (2,096,128 for the default at `--seq-len 2048`), and the batch means are weighted by that count. `final_val` in `training_metrics.json` is measured at the final step with ordinary linears: with `--fp8` the saved release reloads the master weights as plain linears, so it is re-measured that way, and after a resume with zero updates it is measured fresh rather than copied from an older history entry. `final_val_linear` says how (`plain`, `plain_from_fp8_master_weights`, or `fp8_live` if the switch found no FP8 layer); the `run_end` log record carries the same values. History entries during an FP8 run are live-FP8 evaluations; `--val-batches` is the older batch-count form. `--eval-every`, `--eval-every-seconds`.
- Saving (needs `--data-dir`): `--save-every-minutes` (default 30; on a DiLoCo coordinator, `--diloco-periodic-time-save-at-sync` defers a timed save that comes due mid-round to the next merge, so timed states are round-boundary states), `--save-state-every` (steps, default off), `--keep-last` (default 2 rolling states), `--milestone-every` (also enables saving when periodic saves are off), plus automatic milestones at the start of the WSD decay (`pre-decay`) and at the end (`final`). A state is also saved on Ctrl-C and on errors (unless interrupted mid-optimizer-step), never with a non-finite loss, non-finite gradients, or non-finite weights. Per optimizer step, loss and clipped gradient norm reach the host in one transfer and are checked before `optimizer.step()`; the CPU-resident Engram table is outside the clipped parameters, so its gradient rows touched in the step are checked separately on the CPU (a NaN in a CPU-Engram row never reaches the optimizer, with no extra GPU sync). `--metrics-jsonl` (default `<out>/metrics.jsonl`; live log, every record carries the `run_id`; a failed log write is reported and never stops the run).
- Where states go: every run has a `run_id` (UTC time plus four hex digits, e.g. `20261128T071233-a3f9`) and saves only into its own directory under `--out` (default `orrery/hf_release`; final HF releases go into `<out>/orrery-<preset>-<run_id>` (one per run; an explicit `--release-name` must stay under `--out` and is refused if another run already wrote it)):

  ```
  <out>/runs/<run_id>/state.step000001234.pt   rolling states (the newest --keep-last)
  <out>/runs/<run_id>/milestone-<name>.pt      milestones, written once, never rotated out
  <out>/runs/<run_id>/run.json                 run id, start time, arguments, parent
  <out>/training_state.pt                      pointer: the newest state of the run that saved last
  <out>/latest.json                            the same as {run_id, step, path}
  ```

  A run never deletes, overwrites or moves a state outside its own directory. `training_state.pt` is a hard link to the state in the run directory (a copy where hard links are not available). If it cannot be replaced (on Windows, while another program has it open) the run continues, prints a warning and logs `latest_error`; the state in the run directory is the one that counts. A `training_state.pt` that is a single file of unknown origin (one link, and not a known copy of a state in a run directory) is not overwritten: it is first renamed to `training_state.preserved-<utc>-<hex>.pt`. If `latest.json` cannot be written, the pointer is left alone too, so the two never disagree; `--resume-state latest` takes the pointer instead of the state `latest.json` names only when the pointer belongs to the same `run_id` (or `latest.json` has no `run_id`, as in the older flat layout) and holds a strictly newer step; otherwise it takes the state `latest.json` names. A resumed run with saving off does not touch the pointer. `--state-path` moves the pointer, and `runs/` and `latest.json` with it.
- A new run in an `--out` that already holds training states is refused. Pass `--new-run` to start another run next to them (its own run directory, nothing existing changed), or continue one with `--resume-state`.
- Resume: `--resume-state TARGET`, where `TARGET` is a state file (a rolling state, a milestone, or `training_state.pt`), a run directory (`<out>\runs\<run_id>`: its newest state), or `latest` (the state `latest.json` names). A resume is a new run with a new `run_id`; its `run.json` and every state it saves record the `parent` it continued from (`run_id`, `step`, `file`; resuming from `training_state.pt` records the run-directory file it equals, or the path plus `file_sha256` if there is none). Nothing is written until every start-up check has passed (tokenizer, manifest, settings, token budget); then (when saving is enabled) `training_state.pt`/`latest.json` are pointed at the resumed state at once. The saved run's settings are compared with the command line: preset, optimizer, shapes, schedule, run length (`--steps` as configured; for a `--total-tokens` run without `--steps` the derived end step is stored as `end_step` and never compared, so resuming with a changed batch size and then again with the same arguments needs the flag only the first time), weight decay, seed, `--train-expert` and architecture must match unless `--allow-resume-mismatch`. Learning rates (`--adam-lr`, `--muon-lr`, `--engram-lr`) are the exception: a changed value applies from the resume point and is printed and logged (`resume_lr_change`). Weight decay follows the command line when `--allow-resume-mismatch` accepts a change: each optimizer group takes the value this run's arguments built (decayed groups the new `--weight-decay`, embeddings, norms and the Engram table stay at 0.0), not the one in the saved optimizer state. A `--total-tokens` run keeps its warmup length in tokens as first planned (`run_config.warmup_tokens`), so resuming with another batch geometry does not stretch or shorten the warmup; an explicitly changed `--warmup` applies instead.
- Going back to an older state (for example a milestone) leaves the newer states of every other run where they are: the resumed run saves into its own directory. States written by earlier versions next to `training_state.pt` (`training_state.stepN.pt`, `training_state.milestone-*.pt`, `superseded/`) can still be resumed by file path and are never moved or deleted.

## Quickstart

```powershell
# 1. Verify full test suite
.\.venv-cuda\Scripts\pytest.exe -v orrery\tests

# 2. Build a tokenizer from local FineWeb-Edu parquet files (or drop --data-files to stream from the Hub)
.\.venv-cuda\Scripts\python.exe orrery\train_lm.py --build-tokenizer-only `
  --tokenizer-dir orrery\tokenizer_32k --data-files D:\data\fineweb-edu\sample\10BT `
  --dataset-revision <dataset commit>

# 3. Prepare shards with it (validation and training use row groups the tokenizer did not read)
.\.venv-cuda\Scripts\python.exe orrery\data_pipeline.py --out-dir orrery\data_32k `
  --tokenizer-dir orrery\tokenizer_32k --data-files D:\data\fineweb-edu\sample\10BT `
  --dataset-revision <dataset commit> --train-tokens 250000000

# 4. Train Stage-1 Orrery-1B core on 1x RTX 5070 Ti (compiled BF16 + batched Muon, state saved every 30 min)
.\.venv-cuda\Scripts\python.exe orrery\train_lm.py `
  --preset 1b-core --data-dir orrery\data_32k --tokenizer-dir orrery\tokenizer_32k `
  --seq-len 2048 --batch-size 4 --grad-accum 2 --total-tokens 240000000 `
  --optimizer muon --compile

# Continue after an interruption (a new run directory; the interrupted run's files stay as they are)
.\.venv-cuda\Scripts\python.exe orrery\train_lm.py `
  --preset 1b-core --data-dir orrery\data_32k --tokenizer-dir orrery\tokenizer_32k `
  --seq-len 2048 --batch-size 4 --grad-accum 2 --total-tokens 240000000 `
  --optimizer muon --compile --resume-state latest

# The bundled 20M-token shard (orrery\data_cache) uses the older 16,384-token tokenizer:
# add --allow-legacy-tokenizer to train on it.

# 5. Losslessly upcycle trained core -> Orrery-1B (5 FlexOlmo experts + Host-RAM Engram)
.\.venv-cuda\Scripts\python.exe -m orrery.grow_model `
  --src orrery\hf_release\orrery-1b-core-<run_id> --dst orrery\hf_release\orrery-1b-init `
  --num-experts 5 --top-k 2 --enable-engram --engram-buckets 1835008 --engram-dim 512

# 6. Dry-run Hugging Face Hub upload verification (run against a freshly packaged release dir)
.\.venv-cuda\Scripts\python.exe orrery\push_to_hf.py `
  --dir orrery\hf_release\orrery-1b-core-<run_id> --repo-id YOUR_USER/orrery-1b-core --dry-run
```

## Bundled Historical Artifacts

The repository ships a few pre-32k artifacts kept for backwards-compatibility tests and historical provenance:

- `orrery/hf_release/_tokenizer_cache/` and `orrery/data_cache/`: the older 16,384-token tokenizer (missing 57 of 256 byte symbols and the `<bos>` post-processor) and a 20M-token head-split FineWeb-Edu shard built with it. New runs against it require `--allow-legacy-tokenizer`.
- `orrery/hf_release/orrery-tiny/`: a 40-step smoke checkpoint from that older 16,384-token pipeline. It carries older copies of `configuration_orrery.py`/`modeling_orrery.py` and an older `README.md` model card whose YAML tags (`flexolmo`, `engram`, `gated-deltanet`, `sparseloco`) predate `push_to_hf.check_model_card`, so `push_to_hf.py` refuses it unless the card is regenerated or `--skip-card-check` is passed.
- `orrery/results/e2e_1b_pipeline.json`: an historical end-to-end 1B run log recorded on the 16,384-token vocab (`197,176,320` / `1,125,254,145` params, prior to `active_params_per_token`, lazy safetensors expert merge, and `check_model_card`); it does not include a post-merge validation check.
