# 02. Training system

> Historical research snapshot; see [source and status](README.md#source-and-status).

Scope: `orrery/train_lm.py` end to end, with `orrery/muon.py`, `orrery/checkpointing.py`, the verified-hash data cache in `orrery/data_pipeline.py`, and short summaries of `orrery/export_gguf.py`, `orrery/sparseloco.py` and `orrery/merge_experts.py`. Source: base commit `91a7421f`, read only. Nothing here was run on a GPU; no training was executed. Where a number appears it was read from code or computed from code-read values.

Citation form: `orrery/<file>.py:<line>`; "(inferred)" marks conclusions not stated by the code.

## 1. Pipeline overview

```mermaid
flowchart TD
    CLI["argparse  (build_arg_parser)"] --> PLAN["plan run length: steps / total_tokens / tokens_per_step"]
    PLAN --> GUARD["refuse new run in a dir that already holds states unless --new-run"]
    GUARD --> TOK["build_or_load_tokenizer  (legacy check unless resuming)"]
    TOK --> VER["verify_data_manifest  (--verify-data cached|full)"]
    VER --> MODEL{"--resume HF dir?"}
    MODEL -- yes --> LOADHF["OrreryForCausalLM.from_pretrained"]
    MODEL -- no --> BUILD["_build_config_from_args -> OrreryConfig -> OrreryForCausalLM"]
    LOADHF --> PLACE
    BUILD --> PLACE["place_model_on_device  (CPU Engram table + inactive experts never touch VRAM)"]
    PLACE --> FP8["optional FP8 (TorchAO), attention backend, optional per-block torch.compile"]
    FP8 --> OPT["HybridMuonAdamW.from_model  or  fused AdamW + sparse Engram"]
    OPT --> DATA["PinnedShardLoader + fixed validation slice"]
    DATA --> RS{"--resume-state?"}
    RS -- yes --> LOADST["load_training_state: hashes, resume config check, model, optimizer, loader, RNG"]
    RS -- no --> RUN
    LOADST --> RUN["CheckpointRotator: runs/ID/run.json, run_start event, initial eval"]
    RUN --> LOOP["step loop (section 9)"]
    LOOP --> EXPORT["package_hf_release  (safetensors + tokenizer + metrics + model card)"]
    EXPORT --> GG["optional --export-gguf"]
```

`main()` is at `orrery/train_lm.py:1762-2798` (end line checked at `91a7421f`: line 2798 is `shard_loader.close()` in the closing `finally`). The CLI run length is planned first (`:1772-1787`); the "new run into a populated `--out`" guard runs before anything is built (`:1799-1813`); seeds and TF32 are set at `:1815-1820` (`torch.backends.cuda.matmul.allow_tf32` and `cudnn.allow_tf32` are both set `True`).

## 2. CLI flags

Parser: `build_arg_parser`, `orrery/train_lm.py:1544-1738`. Defaults below are read from that function.

### 2.1 Model selection and data

| Flag | Default | Effect |
|---|---|---|
| `--preset` | `tiny` | One of the 14 `PRESETS` keys (`:1546`; table in 01_model_architecture.md) |
| `--dataset` | `HuggingFaceFW/fineweb-edu` | Hub dataset name; used for tokenizer build or streaming fallback, recorded in outputs |
| `--dataset-config` | `sample-10BT` | Hub config name |
| `--data-dir` | none | Pretokenised shard directory (`manifest.json`, `train_*.bin`, `val.bin`). Required for any state saving/resume. Without it, training streams from the Hub through `PackedTokenStream` |
| `--tokenizer-dir` | none | Explicit tokenizer dir; else resolved from the manifest's `tokenizer_dir`, then a default cache, then `<out>/_tokenizer_cache` (`_resolve_tokenizer_dir`, `:1379-1392`) |
| `--dataset-revision` | none | Dataset revision to pin/record |
| `--data-files` | none | Local parquet source for building a **tokenizer** only (refused as a training source without `--data-dir`, `:1850-1854`) |
| `--build-tokenizer-only` | off | Build or load the tokenizer, print a summary and exit (`:1837-1849`) |
| `--allow-legacy-tokenizer` | off | Permit a new run on a tokenizer lacking byte symbols or the `<bos>` post-processor |
| `--vocab-size` | 32768 | Vocabulary size when a tokenizer is trained |
| `--tokenizer-sample-bytes` | 2^30 | Bytes of text the tokenizer trains on |
| `--tokenizer-sample-prob` | 1.0 | Per-document keep probability inside the tokenizer sample |

### 2.2 Batch, length, schedule

| Flag | Default | Effect |
|---|---|---|
| `--seq-len` | 512 | Sequence length |
| `--seq-warmup-frac` | 0.0 | Fraction of planned steps run at `seq_len // 2` with 2x batch (only if `seq_len >= 256`) |
| `--batch-size` | 8 | Microbatch size |
| `--grad-accum` | 4 | Microbatches per optimiser step |
| `--steps` | none (then 600, or tokens-derived) | Optimiser steps; with `--total-tokens`, `min(steps, ceil(total/tokens_per_step))` |
| `--total-tokens` | none | Train for N tokens and key the LR schedule on tokens seen |
| `--max-seconds` | none | Wall-clock cap on training time excluding eval time |
| `--warmup` | 60 | Warmup length in steps |
| `--schedule` | `wsd` | `wsd` or `cosine` |
| `--decay-frac` | 0.15 | Fraction of the schedule in the WSD decay |
| `--min-lr-ratio` | none | Final LR fraction (0.0 for wsd, 0.1 for cosine when unset) |

Default tokens per optimiser step = `8 x 512 x 4 = 16,384` (computed, `:1773`).

### 2.3 Optimiser

| Flag | Default | Effect |
|---|---|---|
| `--optimizer` | `muon` | `muon` (hybrid) or `adamw` (fused AdamW + sparse Engram) |
| `--adam-lr` | 6e-4 | AdamW groups peak LR |
| `--muon-lr` | 4e-3 | Muon group peak LR |
| `--engram-lr` | none -> `2 x adam_lr` | Sparse Engram group LR |
| `--weight-decay` | 0.05 | Decoupled decay on Muon and decayed AdamW groups |
| `--no-batched-ns` | off | Disable shape-batched Newton-Schulz |
| `--compile-ns` | off | `torch.compile` the Newton-Schulz kernels |
| `--sync-optimizer-timing` | off | `cuda.synchronize` around optimiser step timers |

### 2.4 Architecture and speed

| Flag | Default | Effect |
|---|---|---|
| `--mtp-steps` | 0 | Number of MTP heads |
| `--engram-mode` | none | `cpu`/`gpu`/`off`; overrides the preset's Engram usage |
| `--engram-device` | `cpu` | Legacy alias (`auto`/`cpu`/`cuda`) used only when `--engram-mode` is omitted; any non-`cpu` value resolves to `gpu` (`resolve_engram_mode`, `:598-604`) |
| `--num-recursions` | none | Trunk recursions; also forces `use_loop_cond=True` when > 1 |
| `--trunk-types` | none | Comma list of `gqa`/`deltanet`, sets trunk length |
| `--prelude-layers`, `--coda-layers` | none | Layer counts (types reset to default `gqa`) |
| `--trunk-layers` | none | Trunk depth (a mixed preset layout must be accompanied by `--trunk-types`) |
| `--hidden-size`, `--intermediate-size`, `--num-attention-heads`, `--num-key-value-heads` | none | Shape overrides (section 3) |
| `--residual-init` | none -> `scaled` | `scaled` or `uniform` init of `o_proj`/`down_proj` |
| `--logit-softcap` | none | Override softcap (0.0 disables) |
| `--export-gguf` | none | `f32`/`f16`/`bf16`: export a GGUF after training |
| `--grad-checkpoint` | off | Block-level activation checkpointing |
| `--compile` | off | `torch.compile` each block (CUDA only) |
| `--attn-backend` | `auto` | `auto`/`cudnn`/`efficient`/`math` (runtime-only) |
| `--fp8` | off | TorchAO FP8 training (CUDA only) |
| `--train-expert` | none | FlexOlmo mode: freeze everything except expert `IDX` |

### 2.5 Evaluation, state, resume, logging

| Flag | Default | Effect |
|---|---|---|
| `--eval-every` | 200 | Eval every N steps (0 disables the step trigger) |
| `--eval-every-seconds` | none | Also eval every N training seconds |
| `--log-every` | 25 | Console/`train` event cadence |
| `--val-tokens` | 2,097,152 | Fixed validation slice (first N tokens of `val.bin`) |
| `--val-batches` | none | Legacy: validate on this many batch-size x seq-len batches instead |
| `--allow-epochs` | off | Allow re-reading the data (each epoch from a seeded offset) |
| `--worker-rank`, `--world-size` | 0, 1 | Disjoint contiguous data slices (not a collective; no process group is created) |
| `--seed` | 1337 | Torch seed, loader epoch seed, tokenizer-build seed |
| `--resume` | none | **HF checkpoint dir** whose weights initialise a new run |
| `--resume-state` | none | Exact training-state resume: state file, run dir, or `latest` |
| `--new-run` | off | Start a new run in an `--out` that already holds states |
| `--save-state-every` | 0 | Save a state every N steps |
| `--save-every-minutes` | 30.0 | Save a state every N wall minutes (needs `--data-dir`) |
| `--keep-last` | 2 | Rolling states retained (integer >= 1) |
| `--milestone-every` | 0 | Write-once milestone every N steps |
| `--allow-resume-mismatch` | off | Resume despite non-LR config differences |
| `--allow-incomplete-data` | off | Accept a manifest with `complete=false` |
| `--verify-data` | `cached` | `cached` or `full` (section 12) |
| `--metrics-jsonl` | `<out>/metrics.jsonl` | Event log path |
| `--state-path` | `<out>/training_state.pt` | Newest-state pointer; `runs/` and `latest.json` live beside it |
| `--skip-samples` | off | Skip post-training sample generation |
| `--coordinator`, `--worker-id`, `--sync-every`, `--sparse-density` | none, `main-5070ti`, 100, 0.05 | SparseLoCo worker (section 14) |
| `--out` | `<repo>/orrery/hf_release` | Output root |
| `--release-name` | none | Release folder name (else `orrery-<preset>`, plus `-expert<k>` with `--train-expert`) |

Combination rules enforced up front: `--resume-state`, `--save-state-every` and `--milestone-every` all require `--data-dir` (`:1767-1770`); `--total-tokens` smaller than one step is an error (`:1777-1780`).

## 3. Config build and shape overrides

`_build_config_from_args` (`:1465-1541`) starts from `dict(PRESETS[preset])` and sets `vocab_size = len(tokenizer)`, `mtp_steps`, and the three special-token ids from the tokenizer (`:1470-1475`). Then, in order:

1. Engram mode (`:1477-1486`): `off` -> `use_engram=False`; `cpu` -> `True`/`"cpu"`; `gpu` -> `True`/`"cuda"` if available else `"cpu"`.
2. `--prelude-layers` / `--coda-layers` set the count and reset the type list to `None` (all `gqa`) unless the preset's list already has that length (`:1489-1503`).
3. Trunk layout (`:1505-1526`): `--trunk-types` alone sets the length from the list; both flags must agree in length; `--trunk-layers` alone resizes only a uniform preset list and refuses a mixed one (`1b-long*`) because the layer-type assignment would be ambiguous.
4. `_apply_shape_overrides` (below).
5. `--num-recursions` sets `num_recursions`, widens `max_recursions` and forces `use_loop_cond=True` for values above 1 (`:1530-1536`).
6. `--logit-softcap` (`:1538-1539`).

`_apply_shape_overrides` (`:1398-1438`): copies each of the four shape flags into the preset dict after requiring a positive integer, applies `--residual-init`, and then validates only if any shape flag was given: width/head/kv flags are refused while any layer is `deltanet` (that mixer has its own head geometry); `hidden % heads == 0`; `heads % kv == 0`; derived `head_dim = hidden // heads` must be a multiple of 8. Note `head_dim` is never overridden because no preset sets it (comment at `:1399-1402`).

Example (computed): the E2 shapes in 01_model_architecture.md are `--preset 1b-core --trunk-layers 28 --hidden-size 768 --intermediate-size 2112 --num-attention-heads 12 --num-key-value-heads 4` (head_dim 64, multiple of 8) and `--trunk-layers 12 --hidden-size 1280 --intermediate-size 2880 --num-attention-heads 20 --num-key-value-heads 4` (head_dim 64).

Refusal with `--resume`: `RESUME_IGNORED_ARGS = (prelude_layers, coda_layers, trunk_layers, trunk_types, num_recursions, logit_softcap, hidden_size, intermediate_size, num_attention_heads, num_key_value_heads, residual_init)` (`:1443-1446`); `_refuse_overrides_with_resume` raises `ValueError` naming each flag that is not `None` when `--resume` is set (`:1449-1457`), because the config comes from the checkpoint. The check runs immediately after parsing (`:1765`). It does not cover `--resume-state`: for that case the config is built from flags and the saved run's `architecture` block is compared against it (section 10).

## 4. Optimisers

### 4.1 Parameter partition (`HybridMuonAdamW.from_model`, `orrery/muon.py:470-560`)

Parameters are visited once (`seen` de-duplicates tied tensors) and only if `requires_grad`:

| Rule (first match wins) | Group | LR | Weight decay |
|---|---|---|---|
| name contains `engram.table` | sparse Engram | `engram_lr` or `2 x adam_lr` | 0 |
| `ndim == 2`, name has none of `embed`, `lm_head`, `router`, `alpha_proj`, `beta_proj`, and `min(shape) >= 32` | **Muon** | `muon_lr` | `weight_decay` |
| `ndim >= 2`, name has neither `embed` nor `lm_head` | AdamW decay | `adam_lr` | `weight_decay` |
| everything else | AdamW no-decay | `adam_lr` | 0 |

Consequences read from the rules (computed/inferred):

* **Muon**: GQA `q/k/v/o_proj`, DeltaNet `qkv_proj`, `g_proj`, `o_proj`, all SwiGLU `gate/up/down_proj` (dense, shared and routed experts), Engram `key_proj`/`val_proj`, the `inject_gate` weight, MTP `proj` and MTP FFN.
* **AdamW with decay**: `router.weight`, `alpha_proj`/`beta_proj` weights, 2-D tensors with a dim below 32 (the `LoopStepConditioner` `gamma`/`beta` have shape `[4, d]`; `mor_router.weight` is `[1, d]`), 3-D tensors (`short_conv.conv.weight` of DeltaNet and Engram, `lora_a`, `lora_b`).
* **AdamW no-decay**: the (tied) embedding and `lm_head`, all norm weights, all biases, `A_log`, `dt_bias`, Engram `gate_bias`, `value_res_gate`.
* With tied embeddings the `lm_head` parameter is the embedding parameter and is placed once (no Muon on the embedding).
* `A_log._no_weight_decay` set in the model is not consulted by the optimiser (both parameters are 1-D, so they land in no-decay anyway).

Under `--optimizer adamw`, `build_fused_adamw_with_sparse_engram` (`orrery/muon.py:1010-1114`) applies a coarser rule: `engram.table` -> sparse; `ndim >= 2` non-embedding/non-`lm_head` -> decay (so every matrix that Muon would take gets plain AdamW at `adam_lr`); the rest -> no decay. It returns a `DualOptimizer` pairing `torch.optim.AdamW(fused=True)` for core parameters when all are on CUDA with the sparse Engram optimiser. `--muon-lr` is unused in that mode.

### 4.2 Muon update (`_step_muon_group`, `:628-690`)

Per parameter with gradient `g`:

1. Momentum buffer `buf = mom * buf + g` with `mom = 0.95`, buffer dtype BF16 on CUDA, FP32 elsewhere (`:641-645`, `:661-666`). The buffer is a single BF16 tensor (the header states this halves optimiser memory against AdamW).
2. Nesterov by default: `update = g + mom * buf` (`:646`, `:667`; `nesterov=True`, `momentum=0.95`, `ns_steps=5` are the `HybridMuonAdamW.__init__` defaults and are not exposed on the CLI).
3. Orthogonalise `update` with a 5-step quintic Newton-Schulz iteration (`_ns5_single_core` `:36-51`, batched `:54-69`): coefficients `(a, b, c) = (3.4445, -4.7750, 2.0315)`, compute dtype BF16 on CUDA/XPU else FP32; transpose so the matrix is wide (rows <= cols); normalise by the Frobenius norm plus `1e-7`; then 5 times `A = X X^T; B = b A + c A A; X = a X + B X`; cast back.
4. Scale `0.2 * sqrt(max(rows, cols))` (the file header names this "Moonlight RMS aspect scaling", `:5-6`).
5. Decoupled weight decay `p *= 1 - lr * wd` then `p -= lr * scale * orth` with `lr` the group's current (scheduled) LR (`:649-651`, `:678-690`).

Shape batching (`batched_ns=True`, default): parameters are bucketed by `(device, dtype, buffer dtype, rows, cols)`; each bucket is stacked and orthogonalised with `bmm` in one pass and applied with `torch._foreach_*` (`:654-690`). `--compile-ns` wraps the NS cores in `torch.compile` for CUDA/XPU tensors (`:72-91`, `:107-108`). Orthogonalisation is applied to the full 2-D weight; for `q_proj` etc. no per-head splitting exists (inferred from absence).

Learning-rate scaling rule: there is no LR scaling with width or depth beyond the aspect factor above; `muon_lr` (default 4e-3) and `adam_lr` (default 6e-4) are independent peak LRs multiplied by the schedule multiplier each step (`train_lm.py:2401-2403`). The Muon-to-AdamW LR ratio is `4e-3 / 6e-4 = 6.67` at defaults (computed).

### 4.3 AdamW groups (`_step_adamw_group`, `:692-748`)

Standard AdamW with `betas = (0.9, 0.95)`, `eps = 1e-8` (defaults at `from_model`, `:480-481`), FP32 moments, bias correction, decoupled decay `p *= 1 - lr*wd` applied before the Adam step. FP32 parameters whose gradients are FP32 and share a step count are updated with `torch._foreach_*` kernels in per-step buckets; others use a scalar loop (`:699-748`).

### 4.4 Sparse row-only Engram Adam (`_step_sparse_engram_params`, `:205-270`)

Applies only when the Engram table is on CPU and the model recorded touched buckets (`EngramConditionalMemory._touched_bucket_chunks`, populated in training only when the table is on CPU and trainable, `modeling_orrery.py:1031-1037`). For the unique touched rows `idx`: gather gradient, moments and a per-row step counter `row_step`, update with `r_steps = prev + 1`, per-row bias correction `1 - beta^r_steps`, and write back with `index_copy_`; the parameter is updated with `index_add_` of the delta. Untouched rows keep stale moments (lazy Adam) and are not decayed. If the table is on GPU or no indices were recorded, a dense Adam update runs (`:253-268`). `core_parameters()` (`:145-156`) excludes the CPU table from gradient clipping, and `engram_cpu_grads_finite()` (`:159-181`) checks only the touched rows' gradients for NaN/Inf before the step.

Optimiser state checkpointing preserves exact dtypes of `momentum_buffer`, `exp_avg`, `exp_avg_sq`, `row_step` by capturing raw tensors before `Optimizer.load_state_dict` casts them (`_extract_raw_state_tensors`, `:184-202`; `load_state_dict`, `:562-590`).

## 5. Learning-rate schedule

`LRSchedule` (`train_lm.py:998-1049`) is a pure function of a position `pos`, which is `step` (step-keyed) or `tokens_seen` at the start of the step (token-keyed, `unit = tokens_per_step`, `:2390`).

* Warmup (`pos < warmup`): `(pos + unit) / max(unit, warmup)`, i.e. linear and non-zero from the first step.
* `wsd`: 1.0 until `stable_end`, then linear to `min_lr_ratio` at `total`. `decay = 0` if `decay_frac == 0`, else `max(unit, round(total * decay_frac))`; `stable_end = max(warmup, total - decay)` (`:1032-1033`). Default `min_lr_ratio` is 0.0 for WSD (`:1019-1021`).
* `cosine`: half-cosine from 1.0 at the end of warmup to `min_lr_ratio` (default 0.1).
* In token-keyed mode the constructor receives `total = total_tokens` and `warmup = warmup_steps * tokens_per_step` (`:2025-2032`).

Defaults: warmup 60 steps, decay fraction 0.15, floor 0.0 (WSD). At each step every param group's `lr` is set to `base_lr * mult` (`:2401-2403`), with `base_lrs` read from the optimiser right after construction (`:1947`).

**Pre-decay milestone**: on the first step whose position enters the decay phase (and `steps_completed > 0`, saving enabled), the loop saves the previous completed step with milestone tag `pre-decay` (`:2393-2399`). The preset comments describe this as the branching point for growth and expert training.

Sequence warmup (`--seq-warmup-frac`): the first `round(planned_steps * frac)` steps use `seq_len // 2` and `2 x batch_size` when `seq_len >= 256`; the loader is resized with `set_shape` without losing its cursor (`:2296`, `:2405-2413`).

## 6. Mixed precision, FP8, compile, accumulation

* **Precision**: parameters are created in FP32 (default dtype). Forward runs under `torch.autocast(device, dtype=bfloat16)` on CUDA only (`:2428-2431`); on CPU there is no autocast (inferred from `enabled=device.type == "cuda"`). TF32 matmul is enabled.
* **FP8** (`maybe_enable_fp8`, `:1069-1091`): `torchao.float8.convert_to_float8_training(model, config=Float8LinearConfig(), module_filter_fn=...)`. The filter converts an `nn.Linear` only if its name does not contain `lm_head`, `mtp_heads`, `router`, `alpha_proj` or `beta_proj`, both dims are multiples of 16, and `min(in, out) >= 256`. It runs after device placement and before compile and optimiser construction. `--fp8` is ignored silently on non-CUDA devices; an import/conversion failure prints a warning and continues in BF16 (`:1906-1909`, `:1089-1091`). With the installed TorchAO 0.18.0, the default `Float8LinearConfig()` casts input and weight to `float8_e4m3fn` and grad_output to `float8_e5m2` (`torchao/float8/config.py:73-77`, `:298-300`); the fnuz variants are chosen only on ROCm with an MI300 (`:79-82`).
* **Compile** (`--compile`, CUDA only): each element of `model.prelude`, `model.trunk` and `model.coda` is replaced with `torch.compile(block)` using default arguments (`:1914-1919`), keeping the CPU Engram out of the compiled graph. The first step is excluded from warm-throughput accounting (`warm_start_idx`, `:2301`); `cold_compile_seconds` is estimated as first-step time minus mean warm step time (`:2619`). Export unwraps compiled blocks first (`unwrap_compiled_blocks`, `:646-656`; `package_hf_release`, `:1361`).
* **Gradient checkpointing** (`--grad-checkpoint`): `gradient_checkpointing_enable()` (or `activation_checkpointing_enable()` if present) (`:1900-1904`); the model checks its own `gradient_checkpointing` flag per block (`modeling_orrery.py:1291`).
* **Gradient accumulation**: `grad_accum` microbatches per step; each microbatch loss is divided by `grad_accum` before `backward()` (`:2418-2431`). All microbatches have the same token count; because the model normalises each microbatch's CE by its non-ignored label count (always the full count here, since labels equal inputs with no `-100`), the accumulated gradient is the mean of per-microbatch means (inferred).
* **Gradient clipping**: `clip_grad_norm_(core_parameters, 1.0)`, fixed (`:2441-2442`); there is no CLI flag.

## 7. NaN / non-finite guard

After accumulation, one device-to-host transfer per optimiser step carries both the loss and the clipped-gradient-norm (`torch.stack([...]).tolist()`, `:2445`). Three checks raise `NonFiniteStateError` before `optimizer.step()`:

1. non-finite loss (`:2447-2452`);
2. non-finite gradient norm (`:2453-2458`);
3. with `engram_mode == "cpu"`, non-finite gradients in touched CPU-table rows, which `clip_params` omits (`:2459-2465`).

The `except BaseException` handler distinguishes cases (`:2572-2595`): `NonFiniteStateError` -> print abort, save nothing; an exception inside `optimizer.step()` (`in_optimizer_step`) -> save nothing because weights may be partly updated; otherwise (interrupt or other error) -> roll `tokens_seen`, `non_pad_tokens` and the loader state back to the last completed-step boundary and save. Independently, `save_training_state` refuses to write when any floating-point state tensor is non-finite (`find_non_finite_tensors`, `checkpointing.py:184-201`, used at `:243-249`). An `abort` event is logged and the exception re-raised.

## 8. Data loading in the loop

`PinnedShardLoader` (`orrery/data_pipeline.py:1689-2107`) is built from the manifest's train shard list with `known_sha256` taken from the manifest (`train_lm.py:1962-1974`), so it does not rehash shards the launch check has just verified or trusted. Key mechanics (details of shard format are in 03_data_pipeline.md):

* Shards are `np.memmap`ped as `<u2` and treated as one concatenated stream; the worker slice is a contiguous balanced partition of that stream over `world_size` (`:1789-1794`).
* `next_batch` (`:1940-2000`) reads `batch_size x seq_len` tokens (converted to int64) into one of `ring_size` host buffers (default 3, pinned when the target is CUDA), copies with `non_blocking=True`, and records a CUDA event on the current stream for that slot; before a slot is refilled its previous event is synchronised (`:1972-1975`, `:1995-1999`). On CPU it returns a clone. `y` aliases `x`; labels equal inputs and the model shifts internally.
* Epochs: reading past the end of the worker slice raises `EpochWrapError` unless `--allow-epochs`; with it each epoch after the first starts at an offset drawn from `default_rng([epoch_seed, worker_rank, epoch])` and the slice is read as a ring (`:1886-1913`, `:1932-1938`). `epoch_seed = --seed`.
* Pre-flight (`:2223-2231`): unless `--allow-epochs` or `--max-seconds` is set, the run is refused if `(steps - start_step) * tokens_per_step` exceeds the unread tokens of the worker slice.
* Streaming fallback (no `--data-dir`): `PackedTokenStream` (`:969-995`) packs `<bos> doc <eos>` into fixed windows from the Hub stream; validation batches are drawn first from the same stream (24 by default). This path cannot save or resume exact state (`:1789-1797`).
* Hot-path notes: `next_batch` allocates nothing after each slot's first use on CUDA; one mmap-to-host copy (two across a shard boundary or epoch wrap) and one event record per call (docstring `:1706-1710`).

## 9. Training step

```mermaid
sequenceDiagram
    participant L as step loop
    participant S as LRSchedule
    participant D as PinnedShardLoader
    participant M as Model (bf16 autocast)
    participant O as Optimizer
    participant C as CheckpointRotator
    L->>S: mult = schedule(sched_pos)
    L->>O: set lr = base_lr * mult for every group
    opt first step of WSD decay
        L->>C: save "pre-decay" milestone of previous step
    end
    L->>D: set_shape(cur_bsz, cur_seq)
    L->>O: zero_grad(set_to_none)
    loop grad_accum microbatches
        L->>D: next_batch(device)
        D-->>L: x (y aliases x)
        L->>M: forward(input_ids=x, labels=y)
        M-->>L: loss (CE + MTP + aux)
        L->>M: backward(loss / grad_accum)
    end
    L->>M: clip_grad_norm_(core_parameters, 1.0)
    L->>L: one .tolist(): loss, grad_norm  (abort if non-finite)
    L->>O: engram grad finite check (CPU table), then step()
    L->>L: steps_completed += 1, boundary state captured
    opt eval due (step, time, or last)
        L->>M: evaluate_val(return_pure_ce=True)
    end
    opt save due (steps, minutes, milestone, final)
        L->>C: save(step, model, optimizer, loader, extra)
    end
```

Loop body: `:2380-2571`. `step_loss_t` and `step_ce_t` stay on-device until the single transfer; `ce_loss` (pure CE) is logged separately from total `loss` (`:2433-2436`). Termination: `steps_completed == args.steps` or the `--max-seconds` cap on training time (eval time excluded, `:2488-2491`). Final saves use milestone tag `final` (`:2557-2558`); a clock-cap exit saves with reason `clock-cap`.

## 10. Evaluation

`evaluate_val` (`:1094-1137`): `model.eval()`, `torch.no_grad`, bf16 autocast on CUDA, calls `model(input_ids=xb, labels=xb, return_pure_ce=True)` so MTP and router aux loss are excluded; the loss is weighted by tokens per batch (so a smaller last batch does not skew the mean), then `val_ppl = exp(min(20, loss))`. Results round to 4 decimals (`val_loss`) and 2 (`val_ppl`).

Validation data: `load_val_tokens` takes the first `min(--val-tokens, tokens in val.bin)` tokens rounded down to whole sequences and groups them by `batch_size` (`data_pipeline.py:2163-2192`); `--val-batches` selects the legacy batch-count form (`:2132-2160`). An initial evaluation runs before training (`train_lm.py:2262`) and is recorded in `history` and in the `run_start` event; a final evaluation is forced on the last step or appended after the loop if missing (`:2500`, `:2621-2635`).

## 11. Checkpointing and resume

### 11.1 What a state contains (`save_training_state`, `orrery/checkpointing.py:220-295`)

| Key | Content |
|---|---|
| `format_version` | 1 |
| `step`, `tokens_seen` | counters |
| `tokenizer_sha256` | SHA-256 of `tokenizer.json` |
| `manifest_sha256` | SHA-256 of `manifest.json` |
| `model_state_dict` | unwrapped (`_orig_mod` stripped), CPU tensors, includes the Engram table |
| `optimizer_state_dict` | whatever the optimiser's `state_dict()` returns |
| `loader_state_dict` | `PinnedShardLoader.state_dict()` (cursor, epoch, epoch offset/seed, rank/world, `shard_sha256`, geometry, `tokens_yielded`) |
| `rng_state` | Python, NumPy, Torch CPU, Torch CUDA RNG |
| `extra` | `non_pad_tokens`, `base_lrs`, `history`, `preset`, `optimizer`, `engram_mode`, `run_config`, `save_reason`, plus `run_id` and `parent` added by the rotator (`train_lm.py:2348-2357`, `checkpointing.py:1025-1027`) |

Write protocol: refuse if any float tensor is non-finite; write to a unique `.tmp` created exclusively (`"xb"`), `flush` + `os.fsync`, `os.replace` over the target, `fsync` of the directory on POSIX only (`:243-286`, `:204-217`). Loading uses `torch.load(..., weights_only=False)` (documented; only load trusted states, `:316-319`).

`run_config` (`train_lm.py:2040-2085`) holds preset, optimiser, LRs, weight decay, `train_expert`, seed, an `architecture` block (vocab, hidden, intermediate, heads, kv heads, residual init, layer counts and type lists, recursions, experts, `use_engram`, softcap), `engram_mode`, `seq_len`, `batch_size`, `grad_accum`, `seq_warmup_frac`, `schedule`, `steps`, derived `end_step`, `total_tokens`, `warmup`, `decay_frac`, `min_lr_ratio`, `mtp_steps`, rank and world size.

### 11.2 Run layout and rotation (`CheckpointRotator`, `:686-1127`)

```
<out>/training_state.pt            pointer to the newest state (hard link or copy)
<out>/latest.json                  {run_id, step, path}
<out>/runs/<run_id>/run.json       id, created_utc, parent, keep_last, argv, run_config
<out>/runs/<run_id>/state.step000001234.pt     rolling (newest keep_last)
<out>/runs/<run_id>/milestone-<tag>.pt         write-once (hard link or copy)
```

`run_id` is a UTC timestamp to the second plus 4 hex digits (`new_run_id`, `:431-438`). A fresh run and every resume construct a new rotator with a new directory; `begin_run` never reuses an existing one (`:797-837`). Rotation deletes only rolling files this object wrote and retries failed deletions on later saves (`:1055-1073`). Milestones are hard links, so rotation does not remove them (`mark_milestone`, `:1076-1127`); a milestone that already exists with different bytes raises `FileExistsError`. A plain `training_state.pt` not known to be a duplicate is renamed to `training_state.preserved-<utc>-<hex>.pt` before being replaced (docstring `:708-711`).

```mermaid
stateDiagram-v2
    [*] --> Guard: launch
    Guard --> Refused: out has states, no --new-run and no --resume-state
    Guard --> FreshRun: no states or --new-run
    Guard --> Resuming: --resume-state
    Resuming --> Refused: tokenizer or manifest SHA mismatch
    Resuming --> Refused: resume config differs without --allow-resume-mismatch
    Resuming --> Refused: loader SHA or rank/world mismatch
    Resuming --> RunBegun: states restored, parent recorded
    FreshRun --> RunBegun: startup checks pass, begin_run writes run.json
    RunBegun --> Training: pointer re-aimed at parent state (resume only)
    Training --> Saved: save due (steps, minutes, milestone, final, clock cap)
    Saved --> Training: pointer updated, older rolling states rotated out
    Training --> Aborted: non-finite loss or grad or Engram grad (no save)
    Training --> Aborted: error inside optimizer.step (no save)
    Training --> Interrupted: Ctrl-C or other error between steps
    Interrupted --> Saved: counters and loader rolled back to last boundary, state saved
    Training --> Finished: steps reached or --max-seconds
    Finished --> Exported: final state saved, package_hf_release
    Saved --> [*]
    Aborted --> [*]
    Exported --> [*]
```

### 11.3 Resume (`--resume-state`)

`resolve_resume_target` (`:524-572`) accepts `latest` (the file named in `latest.json`, falling back to the plain pointer; if the pointer differs from the named file it prefers the pointer only when it belongs to the same run and holds a strictly newer step), a run directory (its highest-step rolling state) or a state file.

`load_training_state` (`:298-379`) order: (1) compute tokenizer and manifest SHA-256 now; (2) `torch.load` to CPU; (3) fail on tokenizer or manifest SHA mismatch (so a changed `manifest.json`, including `--finalize-exhausted`, blocks resume, see 03); (4) manifest-vs-tokenizer consistency; (5) the `validate_extra` callback `_check_resume`; (6) strict model load via `load_clean_model_state_dict`; (7) optimiser `load_state_dict`; (8) loader `load_state_dict` (SHA-256 and worker topology must match; cursor/epoch bounds-checked; the saved `epoch_seed` and `epoch_offset` win); (9) RNG restore.

`_check_resume` (`train_lm.py:2122-2160`):

* Drops `end_step` (derived) and fills legacy top-level `preset`/`optimizer`/`engram_mode` into the saved config.
* **Legacy fill** for `architecture`: states written before the shape/init overrides lack `num_attention_heads`, `num_key_value_heads` and `residual_init`; heads/kv come from the saved preset (`PRESETS.get(saved preset)`) and `residual_init` is set to `"scaled"` if absent (`:2130-2144`). With an unknown preset only `residual_init` is filled.
* Learning rates `adam_lr`, `muon_lr`, `engram_lr` are removed from the strict comparison; a difference is recorded and the command-line value applies from the resume point, logged as a `resume_lr_change` event (`:2145-2148`, `:2189-2205`, `:2289-2290`).
* For token-keyed states that predate `end_step`, `steps` is compared against `planned_steps` (`:2124`, `:2150-2153`).
* Everything else goes to `validate_resume_config(saved, current, allow_mismatch=...)`.

`validate_resume_config` (`checkpointing.py:382-411`): walks the intersection of keys at every nesting level (so `architecture.hidden_size` is compared individually); equal-by-`!=` comparison for non-dict values (lists compare elementwise); keys present on only one side are skipped; produces readable diffs and raises `ResumeMismatchError` unless `allow_mismatch`, in which case the differences are printed and the run continues (the error text itself warns that schedule and data order will not match).

After loading, in token-keyed mode the end step is re-derived from remaining tokens (`:2177-2183`), `non_pad_tokens`, history and the parent record are restored, and the new rotator points `latest.json` and `training_state.pt` at the parent's durable file immediately (`:2250-2253`).

### 11.4 Metrics JSONL

`_log_event` (`:2091-2114`) appends one compact JSON object per line to `--metrics-jsonl` through `append_jsonl` (open, write, flush per call, `checkpointing.py:414-420`); it never raises (failures are counted and reported at most once a minute). Every record carries `event`, `time_utc` and `run_id`. Events: `run_start` (step, tokens, `resumed_from`, `parent`, full `run_config`, seed, epoch, initial val metrics), `train` (loss, `ce_loss`, `lr_mult`, tokens, session tokens, tokens/s, train seconds, epoch, seq len), `eval`, `save` (reason, milestone, path, optional `latest_error`/`milestone_error`), `resume_lr_change`, `abort`, `run_end`. At the end `training_metrics.json` is written into the release directory with versions, source hashes (`collect_source_hashes` over six source files), the data manifest digest block, throughput, peak VRAM, optimiser state sizes, Engram telemetry and the full eval history (`:2683-2761`).

## 12. Verified-hash data cache

Every launch with `--data-dir` calls `verify_data_manifest` (`:1741-1759`) which calls `verify_manifest(..., use_cache=True, trust_cache=(args.verify_data != "full"))`. `verify_manifest` (`orrery/data_pipeline.py:190-409`) is the full structural and integrity check; the sidecar `<data dir>/.verified_sha256.json` (`VERIFIED_CACHE_NAME`, `:104`) is the optional shortcut.

| Mode | `use_cache` | `trust_cache` | Behaviour |
|---|---|---|---|
| `cached` (CLI default) | True | True | A shard whose sidecar entry matches is not hashed |
| `full` | True | False | Sidecar never read or trusted; every shard hashed; sidecar rewritten from scratch on success (`:355-356`, `:407-408`) |
| `verify_manifest` default | False | n/a | Sidecar neither read nor written (`:208-216`) |

Sidecar format: `{"version": 1, "shards": {<filename>: {sha256, size, mtime_ns, ctime_ns, st_ino}}}`, keyed by shard filename, written atomically via a temp file and `os.replace` (`:171-187`). A missing file is silent; unreadable, corrupt or unsupported-version (a `bool` does not count as version 1) files warn and produce an empty cache (`:117-145`).

`_cache_entry_trusted` (`:153-168`) trusts an entry only if all of the following hold: the entry's `sha256` equals the **manifest's** digest for that file; `size` and `mtime_ns` equal the file's; the inode matches when the filesystem reports one (`st_ino != 0`); and, on POSIX only (`_ctime_is_change_time`, `os.name != "nt"`), `ctime_ns` matches. On Windows `st_ctime` is the creation time, so no ctime check is made. An in-place edit that preserves size, mtime and inode therefore defeats `cached` on Windows (stated in the docstring, `:212-213`).

Regardless of mode `verify_manifest` always performs these checks: `complete` flag (refuse `false` unless `--allow-incomplete-data`), the `finalized` record's consistency, document-range or row-group-split disjointness, tokenizer SHA against the manifest, per-shard existence and byte size (`num_bytes == 2 * num_tokens`), token-count totals, contiguous shard `doc_range`s covering `doc_ranges.train`, and duplicate filenames. Only the SHA-256 step is skipped for trusted shards.

```mermaid
flowchart TD
    A["verify_manifest(manifest, use_cache=True)"] --> B{"complete == false?"}
    B -- yes --> B1["refuse unless --allow-incomplete-data"]
    B -- no --> C["finalized record valid?"]
    C --> D["document ranges or row_group_split disjoint?"]
    D --> E["tokenizer.json SHA == manifest.tokenizer_json_sha256"]
    E --> F["shard ranges contiguous and cover doc_ranges.train; token totals add up"]
    F --> G["for each shard (val first): exists, bytes == 2*tokens"]
    G --> H{"--verify-data full?"}
    H -- yes --> J["hash shard, compare to manifest SHA"]
    H -- no --> I{"sidecar entry matches sha, size, mtime_ns, inode, (POSIX) ctime_ns?"}
    I -- yes --> K["trusted: count trusted++"]
    I -- no --> J
    J --> L{"digest equal?"}
    L -- no --> M["drop entry, write cache of shards verified so far, raise"]
    L -- yes --> N{"file stat unchanged while hashing?"}
    N -- yes --> O["record entry in sidecar"]
    N -- no --> P["drop entry"]
    K --> Q["next shard"]
    O --> Q
    P --> Q
    Q --> R["write sidecar if changed; report hashed vs trusted counts"]
```

The launch prints `Data verification (<mode>): N hashed, M trusted from cache` (`:1758`). Because `PinnedShardLoader` is constructed with `known_sha256` from the manifest (not recomputed, `:1973`), in `cached` mode the SHA recorded in the loader state (`shard_sha256`) and checked on resume is the manifest's digest, not a fresh hash of the bytes on disk (inferred from `known_sha256` use at `data_pipeline.py:1774-1778`).

## 13. GGUF export (`orrery/export_gguf.py`)

Pure-Python GGUF v3 writer (`GGUFWriter`, `:136-250`); `export_orrery_to_gguf` (`:490-818`) maps a Hugging Face directory to `general.architecture = "qwen3"` (dense) or `"glm4moe"` (MoE: shared + routed experts, softmax gating, `expert_weights_norm = top_k > 1`, zero `exp_probs_b.bias`). Tokenizer metadata uses `tokenizer.ggml.model = "gpt2"`. It fails closed on: `use_engram`, `num_recursions != 1`, `use_prelude_injection`, `use_mor_gating`, `use_value_residual`, any non-`gqa` mixer, and `logit_softcap > 0` unless `allow_softcap_drop` (`:521-553`). A non-zero `loop_cond.gamma[0]`/`beta[0]` is folded into `token_embd.weight` when no prelude exists (untying `output.weight`); non-zero `lora_b` is refused (`:599-627`). MTP heads are not exported (inferred from the tensor list). `outtype` is `f32`/`f16`/`bf16`; optional `llama-quantize` post-pass. 1-D norms and router weights are written FP32 (`:683-723`). `train_lm --export-gguf` calls it after packaging (`train_lm.py:2781-2794`). Note: with the non-GGUF presets (softcap 30) the in-training call `export_orrery_to_gguf(release_dir, gguf_path, outtype=...)` does not pass `allow_softcap_drop`, so such a run raises at export time after training has completed (inferred from `train_lm.py:2785-2789` vs `export_gguf.py:538-543`).

## 14. SparseLoCo (`orrery/sparseloco.py`) and expert merge (`orrery/merge_experts.py`)

* **SparseLoCo**: a stdlib-HTTP outer-optimiser coordinator and worker. Workers push compressed pseudo-gradients (`pack_sparse_delta`, `:66-118`): per tensor, add the local error-feedback residual, keep the top-`density` (default 0.05) entries by magnitude as `int32` indices plus int8 values with a single per-tensor scale (`max|v|/127`); tensors of at most 2048 elements (or when `k >= n`) are sent dense in FP16; the residual `df - recon` is retained. The coordinator (`SparseLoCoCoordinator`, `:138-231`) holds FP32 weights and momentum and applies a Nesterov outer step with `outer_lr = 0.7`, `outer_momentum = 0.9`, scaled by `1/(1 + 0.5*staleness)` and, for stale pushes with negative cosine similarity to the momentum, by `max(staleness_floor = 0.25, 1 + cos)` (the "HeLoCo" filter). The pull returns the full model in BF16 (`:168-175`) and is loaded with `torch.load(weights_only=True)` (`:367`). The docstring states the endpoint has no authentication and binds `127.0.0.1` by default. `train_lm` uses it via `--coordinator` and pushes every `--sync-every` steps (`train_lm.py:1949-1955`, `:2482-2486`). Heterogeneous-step "DyLU" is not implemented (docstring).
* **merge_experts**: merges `experts.<idx>.*` tensors from independently trained branch checkpoints into a base MoE checkpoint using lazy safetensors reads; refuses a branch whose non-expert tensors differ from the base; never merges or trains the router (docstring, `merge_experts.py:134-166`). It never instantiates the model.

## Known limitations / open questions

* `--export-gguf` after training a default (softcap 30) preset is rejected by the exporter's fail-closed rule, but the call is made after the HF release is packaged and without `allow_softcap_drop`; the failure therefore happens at the very end of a run (inferred; not executed).
* `muon_lr` and `adam_lr` are independent and not scaled with width or depth; the 4e-3 / 6e-4 defaults were not shown to transfer across the preset sizes in this code.
* `LoopStepConditioner.gamma/beta` and `mor_router.weight` go to the weight-decayed AdamW group while `A_log`, `dt_bias` and the embedding do not; decaying conditioner parameters toward zero (their identity value) is a side effect of the partition rule, not an explicit choice documented in the code.
* Muon orthogonalises whole weight matrices, including the fused-looking `q_proj` with all heads and expert matrices; there is no per-head or per-expert treatment (inferred).
* Weight decay in Muon uses the scheduled `lr` (so decay follows the schedule), and the aspect scale is applied only to the orthogonal update, not to decay.
* The momentum (0.95), Nesterov flag, NS steps (5), AdamW betas (0.9, 0.95), epsilon and clip norm (1.0) are not exposed as CLI flags.
* `--verify-data cached` replaces content hashing with stat identity for unchanged files; on Windows there is no ctime component. The loader's recorded shard SHA derives from the manifest in that mode.
* `--engram-device auto` is accepted by the parser but any non-`cpu` value maps to `gpu`; `auto` does not probe hardware.
* `evaluate_val`'s fallback for models whose `forward` lacks `return_pure_ce` temporarily nulls `mtp_heads` on the unwrapped model; the in-repo model supports the argument so this path is dead for it (inferred).
* The interrupt path rolls counters and loader cursor back to the last completed step but saves the current RNG state, so the saved RNG state is ahead of the saved data cursor (inferred; resume exactness is documented only to `atol=1e-6` on CPU, `checkpointing.py:4-5`).
* `--resume` (HF dir) and `--resume-state` are different mechanisms with different checks: only the former is blocked by shape-flag overrides; the latter compares a saved `architecture` block against the flags and fails at weight load if shapes differ and `--allow-resume-mismatch` is set (inferred).
* `validate_resume_config` skips keys missing on either side, so a newly added `run_config` key is never enforced for old states; `world_size`/`worker_rank` are compared but there is no distributed communication in this file, only disjoint data slices.
* `--fp8` silently does nothing off CUDA; the FP8 recipe is the installed TorchAO's default and was not inspected.
* Streaming fallback (`PackedTokenStream`) shares no document-disjointness guarantee with the tokenizer sample beyond reading validation first; it cannot be saved or resumed exactly.
* `package_hf_release` writes into `<out>/orrery-<preset>` with no check for an existing release directory (inferred from the code at `:1359-1376`).
* The MoE dispatch loop's data-dependent control flow implies host syncs per expert per layer; the "zero per-microbatch `.item()` syncs" claim in the module docstring (`train_lm.py:37`) refers to the training loop and does not cover the model's expert loop (inferred).
* The sparse Engram optimiser decays nothing and leaves untouched rows' moments stale; rare buckets are updated with a per-row step count, so effective LR for a row depends on its own history.
* SparseLoCo HTTP has no authentication and is plain TCP; push bodies are size-capped; trust model is a private link (docstring).
