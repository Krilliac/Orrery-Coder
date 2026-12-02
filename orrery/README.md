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
5. **Reproducible Pretokenized Data & Resume (`data_pipeline.py`, `checkpointing.py`):**
   - `uint16` shards with SHA-256 manifest verification, validation and training documents kept apart from each other and from the documents the tokenizer was trained on (whole parquet row groups for local files, document ranges for a Hub stream), reusable pinned host ring buffers (`99.1%–100.2%` of synthetic GPU ceiling, measured before the per-slot copy events were added), and disjoint `worker_rank/world_size` sharding.
   - An interrupted run resumed from its saved state continues the same trajectory: checked on CPU on a small model to `atol=1e-6` over 8 steps (`tests/test_data_resume.py`). It is not claimed to be bitwise identical, and not on GPU.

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

- **Embeddings are tied in every preset** (`tie_word_embeddings=True`: `lm_head.weight` is `embed_tokens.weight`), so the output head adds no parameters. Where this README says "untied" it means **no weight-tied recursion** (`num_recursions=1`: every layer has its own weights). It never refers to the embeddings.
- **Total is not what a token uses in the MoE presets.** Each token runs the shared FFN plus its top-2 routed experts and reads one Engram row per hash head, so `1b` uses about **492M** parameters per token out of 1.142B (`1b-long` ~513M, `3b` ~1.29B, `9b` ~2.79B). "Active per token" is total minus the routed experts outside the top-k minus the Engram table plus the rows one token reads. Compare an MoE preset to a dense model by its active count, not its total.
- **On GPU** is `core_vram_params` from `parameter_summary()`: everything except the Engram table, which sits in host RAM with `engram_device="cpu"`. It still includes every routed expert (907M for `1b`, not the 214M of `1b-core`).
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
- `tokenizer.ggml.add_bos_token` follows the tokenizer: `true` for tokenizers built by `train_lm.py` (their post-processor prepends `<bos>`, as every training document starts with it), else `tokenizer_config.json`'s `add_bos_token`, else `false`. The default chat template writes no BOS, and a custom template that writes one is refused when `add_bos_token` is true, so the prompt gets exactly one. How llama.cpp itself treats the flag was not re-tested here.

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
- `--vocab-size` (default 32,768): 64 reserved special tokens at ids 0-63 (`<pad> <bos> <eos> <unk>`, six chat markers, `<|reserved_N|>`), all 256 byte symbols, then merges. A `<bos>` post-processor makes `tokenizer(prompt)` start with `<bos>`.
- `--tokenizer-sample-bytes` (default 1 GiB): how much text the tokenizer is trained on. `--tokenizer-sample-prob` (default 1.0) keeps each document read with the given probability; below 1.0 about `1/p` times as much is read for the same bytes.
- `--data-files PATH`: sample local parquet files instead of streaming from the Hub. `PATH` is a directory (its `*.parquet`), a glob, or one file; files are ordered by file name. The sample is whole row groups taken at a fixed stride over the row groups of all files (group `(start + i * step) mod G`, with `step` near `G / 1.618` and coprime with `G`, and `start` derived from `--seed` and the files' row-group table), read until the byte target is reached. The stride is not an equal spacing: how many groups are needed is only known after reading them, and this stride keeps any number of groups spread over the whole corpus (on the 14-file FineWeb-Edu `sample/10BT` set, the first 220 of 9,673 row groups fall in every file, 27 to 92 groups apart). `--dataset-revision REV` is recorded as given.
- Without `--data-files` the tokenizer reads the head of the Hub stream in order. That sample is head-biased: it only sees the start of the dataset, in whatever order the dataset is stored (FineWeb-Edu is stored in crawl-dump blocks).
- `tokenizer_build.json` in the tokenizer directory records the source (dataset, split, revision, file names and sizes), `sample_layout`, and what was read: `row_groups` (`[file_index, row_group]` pairs) for local files, or `docs_consumed`, the number of leading documents, for a stream.
- `--allow-legacy-tokenizer`: a new run refuses a tokenizer that lacks byte symbols or the `<bos>` post-processor (the bundled 16,384-token `hf_release/_tokenizer_cache` is one) unless this is passed. Runs continued with `--resume` or `--resume-state` keep their tokenizer without it.

**Data prep (`data_pipeline.py`)**

- `--data-files PATH` / `--dataset-revision REV`: same local parquet source; the manifest records each file's name, size and row count and the revision string. Tokenizer, validation and training are three disjoint sets of whole row groups:
  - tokenizer: the row groups listed in `tokenizer_build.json`, which are never read by the prep;
  - validation: whole row groups from the same stride, leaving out the tokenizer's, until `--val-tokens` tokens (default 2,097,152) are written. `--split-seed` defaults to the tokenizer's seed, so validation continues the stride where the tokenizer sample stopped;
  - training: every row of every other row group, in file order.
  The manifest's `row_group_split` lists all three (`tokenizer`, `val`, `excluded_from_train`), and the prep raises instead of writing a manifest if it read an excluded row group for training. `--val-docs` is not used with `--data-files`.
- Without `--data-files` the Hub dataset `--dataset`/`--config` is streamed and split by position, head first: the tokenizer's documents, then `--val-docs` validation documents (default 1500), then training. Like the tokenizer sample, that validation set is head-biased.
- `--skip-tokenizer-docs N`: leading documents to skip (with `--data-files`: the row groups holding them are excluded as well). Default: taken from `tokenizer_build.json`; a smaller `N` on the same source is refused. The manifest's `tokenizer_sample.disjoint_from_val_and_train` is `true` only when that was checked against the build record (same dataset, config, split and revision, or the same files), and `null` otherwise (a tokenizer with no build record, such as the bundled one, or one built from another source; `N` must then be given).
- `--train-tokens`, `--shard-tokens` (default 100M per `train_NNN.bin`; `0` writes one `train.bin`), `--shuffle-seed` (documents are shuffled inside each shard only; there is no global shuffle), `--resume` (keep finished shards and append).
- Special-token text inside a document (`<eos>`, `<|im_start|>`, ...) is encoded as plain bytes; the only special ids in a shard are the `<bos>`/`<eos>` placed around each document.

**Training (`train_lm.py`)**

- Run length and schedule: `--steps`, or `--total-tokens N` (trains for `N` tokens and keys the LR schedule on tokens seen). `--schedule wsd|cosine`, `--warmup` (steps), `--decay-frac` (final WSD decay share, default 0.15), `--min-lr-ratio` (final LR as a fraction of the peak; default 0.0 for `wsd`, 0.1 for `cosine`).
- Data: `--data-dir` (shards + `manifest.json`, verified by SHA-256 at start). A run that needs more tokens than are unread stops before training unless `--allow-epochs` is passed (each further epoch starts at a seeded offset). A manifest marked `"complete": false` is refused unless `--allow-incomplete-data`.
- Validation: `--val-tokens` (default 2,097,152; the first N tokens of `val.bin`, independent of batch size and sequence length); `--val-batches` is the older batch-count form. `--eval-every`, `--eval-every-seconds`.
- Saving (needs `--data-dir`): `--save-every-minutes` (default 30), `--save-state-every` (steps, default off), `--keep-last` (default 2 rolling states), `--milestone-every`, plus automatic milestones at the start of the WSD decay (`pre-decay`) and at the end (`final`). A state is also saved on Ctrl-C and on errors, never with a non-finite loss or non-finite weights. `--metrics-jsonl` (live log, every record carries the `run_id`; a failed log write is reported and never stops the run).
- Where states go: every run has a `run_id` (UTC time plus four hex digits, e.g. `20261128T071233-a3f9`) and saves only into its own directory:

  ```
  <out>/runs/<run_id>/state.step000001234.pt   rolling states (the newest --keep-last)
  <out>/runs/<run_id>/milestone-<name>.pt      milestones, written once, never rotated out
  <out>/runs/<run_id>/run.json                 run id, start time, arguments, parent
  <out>/training_state.pt                      pointer: the newest state of the run that saved last
  <out>/latest.json                            the same as {run_id, step, path}
  ```

  A run never deletes, overwrites or moves a state outside its own directory. `training_state.pt` is a hard link to the state in the run directory (a copy where hard links are not available). If it cannot be replaced (on Windows, while another program has it open) the run continues, prints a warning and logs `latest_error`; the state in the run directory is the one that counts. `--state-path` moves the pointer, and `runs/` and `latest.json` with it.
- A new run in an `--out` that already holds training states is refused. Pass `--new-run` to start another run next to them (its own run directory, nothing existing changed), or continue one with `--resume-state`.
- Resume: `--resume-state TARGET`, where `TARGET` is a state file (a rolling state, a milestone, or `training_state.pt`), a run directory (`<out>\runs\<run_id>`: its newest state), or `latest` (the state `latest.json` names). A resume is a new run with a new `run_id`; its `run.json` and every state it saves record the `parent` it continued from (`run_id`, `step`, `file`). Nothing is written until every start-up check has passed (tokenizer, manifest, settings, token budget); then `training_state.pt`/`latest.json` are pointed at the resumed state at once. The saved run's settings are compared with the command line: preset, optimizer, shapes, schedule, run length, weight decay, seed, `--train-expert` and architecture must match unless `--allow-resume-mismatch`. Learning rates (`--adam-lr`, `--muon-lr`, `--engram-lr`) are the exception: a changed value applies from the resume point and is printed and logged (`resume_lr_change`). Note that weight decay is restored from the saved optimizer state even with `--allow-resume-mismatch`.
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
.\.venv-cuda\Scripts\python.exe orrery\grow_model.py `
  --src orrery\hf_release\orrery-1b-core --dst orrery\hf_release\orrery-1b-init `
  --num-experts 5 --top-k 2 --enable-engram --engram-buckets 1835008 --engram-dim 512

# 6. Dry-run Hugging Face Hub upload verification
.\.venv-cuda\Scripts\python.exe orrery\push_to_hf.py `
  --dir orrery\hf_release\orrery-tiny --repo-id YOUR_USER/orrery-tiny --dry-run
```
