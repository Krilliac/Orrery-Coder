# 01. Model architecture

> Historical research snapshot; see [source and status](README.md#source-and-status).

Scope: the Orrery causal language model as implemented in `orrery/configuration_orrery.py`, `orrery/modeling_orrery.py`, `orrery/train_lm.py` (the `PRESETS` table) and `orrery/grow_model.py`. Everything below is derived from reading that source at base commit `91a7421f`. Parameter counts were produced two ways, both on CPU with `CUDA_VISIBLE_DEVICES=-1`: (a) a closed-form per-layer formula written from the code, and (b) instantiating `OrreryForCausalLM` on the `meta` device and summing `numel()` through `parameter_summary()` (`orrery/modeling_orrery.py:1615`). The two agree exactly for every preset listed. No training, GPU kernel or checkpoint load was run.

Citation form: `orrery/<file>.py:<line>`. Statements marked "(inferred)" are conclusions drawn from the code rather than something the code states or a run confirmed.

## 1. Configuration (`OrreryConfig`)

`OrreryConfig` is a `transformers.PretrainedConfig` subclass with `model_type = "orrery"` (`orrery/configuration_orrery.py:19`). The signature defaults are at lines 21-77. The defaults below are the class defaults; the presets in `train_lm.py` override a subset (section 6). A trained model's `config.json` records resolved values.

| Field | Default | Meaning / validation | Source |
|---|---|---|---|
| `vocab_size` | 16384 | Embedding rows. Note: the training pipeline default is 32768 (`DEFAULT_VOCAB_SIZE`, `orrery/train_lm.py:659`), and `_build_config_from_args` overwrites this with `len(tokenizer)` (`orrery/train_lm.py:1471`). | cfg:23 |
| `hidden_size` (d) | 576 | Residual width | cfg:24 |
| `intermediate_size` (ff) | 1536 | SwiGLU width (per routed expert when MoE) | cfg:25 |
| `num_prelude_layers` | 0 | Blocks run once before the trunk | cfg:26 |
| `num_trunk_layers` | 6 | Blocks of the (optionally recursed) trunk | cfg:27 |
| `num_coda_layers` | 0 | Blocks run once after the trunk | cfg:28 |
| `num_recursions` | 1 | Times the trunk is applied (weight-tied) | cfg:29 |
| `max_recursions` | 4 | Size of the per-loop conditioner table; stored as `max(max_recursions, num_recursions)` | cfg:30, 85 |
| `num_attention_heads` (h) | 9 | GQA query heads | cfg:32 |
| `num_key_value_heads` (kv) | 3 | GQA KV heads; `h % kv` is not validated in the config (the attention module integer-divides, `modeling_orrery.py:738`; `train_lm._apply_shape_overrides` validates, `train_lm.py:1431`) | cfg:33 |
| `head_dim` | `None` -> `hidden_size // num_attention_heads` | Per-head width for GQA, QK-norm and RoPE | cfg:34, 89 |
| `deltanet_heads` | 9 | Heads of the Gated DeltaNet mixer | cfg:35 |
| `deltanet_head_dim` | 64 | Width per DeltaNet head | cfg:36 |
| `deltanet_conv_kernel` | 4 | Depthwise causal conv kernel in DeltaNet | cfg:37 |
| `deltanet_chunk_size` | 64 | Chunk length of the chunkwise algorithm | cfg:38 |
| `deltanet_decay_mode` | `"mamba2"` | Must be `"mamba2"` or `"logsigmoid"` (else `ValueError`) | cfg:39, 94-98 |
| `trunk_layer_types` / `prelude_layer_types` / `coda_layer_types` | `None` -> all `"gqa"` | Each entry `"gqa"` or `"deltanet"`; list length must equal the layer count | cfg:40-42, 101-117 |
| `loop_lora_rank` | 0 | Low-rank per-loop modulation rank (0 disables) | cfg:44 |
| `use_loop_cond` | `True` | Instantiate `LoopStepConditioner` | cfg:45 |
| `use_prelude_injection` | `False` | Gated re-injection of the prelude output between loops | cfg:46 |
| `use_mor_gating` | `False` | Per-token soft gate on each loop's update | cfg:47 |
| `use_engram` | `False` | Hashed n-gram memory | cfg:49 |
| `engram_num_buckets` | 262144 | Rows of the Engram table | cfg:50 |
| `engram_dim` | 256 | Total fetched width = heads x row width; must divide by `engram_num_heads` (`modeling_orrery.py:951`) | cfg:51 |
| `engram_num_heads` | 4 | Hash heads | cfg:52 |
| `engram_conv_kernel` | 3 | Engram depthwise conv kernel | cfg:53 |
| `engram_device` | `"cpu"` | Table placement preference | cfg:54 |
| `num_experts` | 1 | 1 = dense FFN; >1 = shared expert + routed experts | cfg:56 |
| `num_experts_per_tok` | 1 | Stored as `min(k, max(1, num_experts))` | cfg:57, 132 |
| `shared_expert_intermediate_size` | `None` -> `intermediate_size` | Width of the always-on expert | cfg:58, 133-137 |
| `router_aux_loss_coef` | 0.01 | Load-balancing coefficient | cfg:59 |
| `max_position_embeddings` | 2048 | RoPE table pre-size (not a hard limit, see 3.4) | cfg:61 |
| `rope_theta` | 10000.0 | RoPE base | cfg:62 |
| `rms_norm_eps` | 1e-6 | All RMSNorms | cfg:63 |
| `initializer_range` | 0.02 | Base init std | cfg:64 |
| `residual_init` | `"scaled"` | `"scaled"` or `"uniform"` (else `ValueError`) | cfg:65, 148-150 |
| `logit_softcap` | 30.0 | `c * tanh(logits / c)`; 0 disables | cfg:66, 151 |
| `use_chunked_ce` | `True` | Chunked / fused cross-entropy when labels are given | cfg:67 |
| `chunked_ce_size` | 1024 | Rows per CE chunk | cfg:68 |
| `mtp_steps` | 0 | Number of multi-token-prediction heads | cfg:69 |
| `mtp_loss_weight` | 0.3 | Weight of the averaged MTP loss | cfg:70 |
| `use_value_residual` | `False` | Zero-initialised skip from trunk input to output | cfg:71 |
| `tie_word_embeddings` | `True` | Tie `lm_head` to `embed_tokens` | cfg:72 |
| `bos_token_id` / `eos_token_id` / `pad_token_id` | 1 / 2 / 0 | Match the tokenizer's special-token ids (see 03_data_pipeline.md) | cfg:73-75 |

Derived: `num_hidden_layers = prelude + trunk * num_recursions + coda` (cfg:159-161); `effective_depth(r)` computes the same quantity for an arbitrary recursion count (cfg:179-181). An `auto_map` for `trust_remote_code` loading is injected (cfg:164-169).

## 2. Whole-model dataflow

`OrreryForCausalLM.forward` (`modeling_orrery.py:1646`) calls `OrreryModel.forward` (`:1311`) and then produces the loss. `OrreryModel` executes: embedding, optional Engram, prelude blocks, `num_recursions` passes over the trunk, coda blocks, optional value-residual skip, final RMSNorm.

```mermaid
flowchart TD
    IDS["input_ids  [B,T]"] --> EMB["embed_tokens  V x d  (tied with lm_head)"]
    IDS -. "token ids hashed" .-> ENG
    EMB --> ENG{"use_engram?"}
    ENG -- yes --> ENGM["EngramConditionalMemory: x = x + silu of gated conv of fetched rows"]
    ENG -- no --> PRE
    ENGM --> PRE["Prelude blocks (num_prelude_layers, run once)"]
    PRE --> ANCH["prelude_anchor = x"]
    ANCH --> LOOP["for r in 0..num_recursions-1"]
    LOOP --> INJ{"r>0 and use_prelude_injection?"}
    INJ -- yes --> INJG["x = x*(1-g) + anchor*g, g = sigmoid(Linear([x, anchor]))"]
    INJ -- no --> LC
    INJG --> LC{"loop_cond present?"}
    LC -- yes --> LCM["x = x*(1+gamma[r]) + beta[r]  (+ low-rank term if rank>0)"]
    LC -- no --> TR
    LCM --> TR["Trunk blocks (shared weights across r)"]
    TR --> MOR{"use_mor_gating?"}
    MOR -- yes --> MORM["x = x0 + sigmoid(Linear(x0)) * (x - x0)"]
    MOR -- no --> NEXT
    MORM --> NEXT{"more loops?"}
    NEXT -- yes --> LOOP
    NEXT -- no --> CODA["Coda blocks (num_coda_layers, run once)"]
    CODA --> VR{"use_value_residual?"}
    VR -- yes --> VRM["x = x + value_res_gate * prelude_anchor"]
    VR -- no --> FN
    VRM --> FN["final RMSNorm"]
    FN --> HEAD["lm_head  d x V  (shares embedding weight)"]
    HEAD --> SC["logit softcap  c*tanh(z/c)"]
    SC --> CE["next-token CE (chunked or fused)"]
    FN --> MTP["optional MTP heads"]
    MTP --> CE
    CE --> LOSS["loss = CE + mtp_loss_weight*MTP + aux (if router trainable)"]
```

Sequencing facts, with citations:

* Embedding is `nn.Embedding(vocab, d)` (`:1205`). `inputs_embeds` may replace it but Engram requires `input_ids` (`:1346-1350`).
* Engram runs on the embedding output before the prelude (`:1402-1403`).
* The prelude loop is `:1410-1418`, the recursion loop `:1422-1443`, the coda loop `:1446-1454`.
* `prelude_anchor` is the activation after the prelude (or the embedding/Engram output if there is no prelude), captured at `:1421`; it is used by prelude injection (`:1423-1425`) and by the value-residual skip (`:1456-1457`).
* Each block execution consumes one "slot" index (`slot += 1`); KV, DeltaNet state and conv state are keyed by slot, so recursion `r` of block `i` has its own cache entry. `OrreryCache._num_slots` records how many executions filled the cache and a later call with a different `num_recursions` raises (`:1355-1363`).
* The per-layer MoE aux losses are summed and divided by the number of MoE block executions (`:1469-1470`).

Computed, not read: with `num_recursions = 1` and the model's default `use_loop_cond=True`, the trunk input is still transformed by `x * (1 + gamma[0]) + beta[0]` (`:1428-1429`), a learned per-channel affine on the trunk input that is identity at initialisation (gamma, beta zero-initialised, `:1079-1080`). The GGUF-native presets set `use_loop_cond=False` (`train_lm.py:402` etc.); the exporter folds a non-zero `gamma[0]`/`beta[0]` into `token_embd.weight` when there is no prelude (`export_gguf.py:599-627`).

## 3. Components

### 3.1 Decoder block (`OrreryBlock`)

Pre-norm residual block with a swappable token mixer (`modeling_orrery.py:1093-1142`).

```mermaid
flowchart LR
    X["h in  [B,T,d]"] --> N1["attn_norm  RMSNorm"]
    N1 --> MIX{"layer_type"}
    MIX -- gqa --> GQA["GroupedQueryAttention  (uses cos, sin, kv_mask)"]
    MIX -- deltanet --> DN["GatedDeltaNetAttention  (cur_mask, no RoPE)"]
    GQA --> ADD1(("+"))
    DN --> ADD1
    X --> ADD1
    ADD1 --> N2["ffn_norm  RMSNorm"]
    N2 --> FFN["FlexOlmoMoEFFN"]
    FFN --> ADD2(("+"))
    ADD1 --> ADD2
    ADD2 --> OUT["h out"]
    FFN -. "aux_loss (MoE only)" .-> AUX["to OrreryModel"]
```

The block returns `(hidden, aux_loss)`; `aux_loss` is `None` unless `num_experts > 1` (`:1140-1142`). Gradient checkpointing (when `model.gradient_checkpointing and training and not use_cache`) wraps each block in `torch.utils.checkpoint` with `use_reentrant=False` (`:1291-1304`).

### 3.2 Norms

`RMSNorm` (`:48-58`): computes in FP32, `x * rsqrt(mean(x^2) + eps)`, casts back to the input dtype, then multiplies by a learned `weight` (ones-initialised). No bias. Used for `attn_norm`, `ffn_norm`, the final `model.norm`, per-head Q/K norms, DeltaNet `head_norm`, Engram `h_norm`/`k_norm` and the MTP norms.

### 3.3 Residual initialisation (`_init_weights`)

`OrreryPreTrainedModel._init_weights` (`:1169-1182`):

* Every `nn.Linear` weight: `N(0, initializer_range)` with `initializer_range = 0.02`; biases zero.
* `nn.Embedding`: `N(0, 0.02)`.
* Linear layers flagged `_orrery_residual_out = True` (GQA `o_proj` `:744`, DeltaNet `o_proj` `:368`, every `SwiGLUFFN.down_proj` `:849`) use, when `residual_init == "scaled"`, `std = 0.02 / sqrt(2 * max(1, effective_depth()))` (`:1172-1177`). `"uniform"` keeps 0.02 (the pre-2026-11-28 behaviour per the comment, cfg:146).
* Not touched by `_init_weights`: `nn.Conv1d` (PyTorch default init), bare `nn.Parameter`s (`LoopStepConditioner`, `A_log`, `dt_bias`, `gate_bias`, `value_res_gate`), RMSNorm weights.
* After `post_init()`, `OrreryModel.__init__` re-applies DeltaNet decay parameters, the Engram `gate_bias = -1.5`, `inject_gate` (weight 0, bias -1.0) and `mor_router` (weight 0, bias +1.5) (`:1253-1265`), so a generic reinitialisation cannot overwrite them.

The residual-output std is computed with `effective_depth()` (prelude + trunk x recursions + coda), not the number of unique layers, and counts each block as contributing two residual branches (`2 *`).

| Model | effective depth | residual-output std (computed from `0.02 / sqrt(2 * depth)`) |
|---|---|---|
| tiny | 6 | 0.005774 |
| 1b-core | 16 | 0.003536 |
| 3b-core | 20 | 0.003162 |
| 9b-core | 24 | 0.002887 |
| E2a (28 layers) | 28 | 0.002673 |
| E2b (12 layers) | 12 | 0.004082 |

### 3.4 RoPE

`RotaryEmbedding` (`:61-135`) and `apply_rope` (`:138-145`):

* Frequencies `inv_freq[i] = 1 / theta^(2i / head_dim)` for `i = 0..head_dim/2-1`, computed in FP32 (`:74-77`). `theta = config.rope_theta = 10000.0` for every preset (no preset sets `rope_theta`; `train_lm.py:104-526`).
* Rotation uses the half-split ("NeoX") layout: `emb = cat([freqs, freqs])`, `rotate_half(x) = cat(-x2, x1)`, output `x*cos + rotate_half(x)*sin` (`:83`, `:142-145`). The rotation spans the full `head_dim` (no partial-rotary fraction).
* The cos/sin table is a plain attribute (not a buffer) so meta-device initialisation cannot leave it uninitialised (`:67-72`). It is built lazily to `max(need, max_position_embeddings)` and doubles when exceeded (`:89-98`); positions beyond `max_position_embeddings` therefore work but no scaling method (NTK/YaRN or similar) exists in the code (inferred from absence).
* With an attention mask, positions are `cumsum(mask) - 1` clamped at 0, so left padding does not shift positions (`:1384-1389`). Without a mask, positions are `past_len ... past_len+T-1` (`:1390-1397`).
* RoPE is applied after Q/K RMSNorm (`:801-802`) and to K before it is cached, so cached keys are already rotated.
* DeltaNet layers receive no RoPE; their `forward` has a `position_ids` argument that the body never reads (`:527-536`, inferred from the body).

### 3.5 Grouped-query attention (`GroupedQueryAttention`)

Layout (`:732-747`, `:786-839`):

| Tensor | Shape | Params |
|---|---|---|
| `q_proj` | `d -> h*hd` | `d*h*hd` |
| `k_proj` | `d -> kv*hd` | `d*kv*hd` |
| `v_proj` | `d -> kv*hd` | `d*kv*hd` |
| `o_proj` | `h*hd -> d` | `h*hd*d` |
| `q_norm`, `k_norm` | `hd` each | `2*hd` |

No biases. `num_kv_groups = h // kv`. Q is `[B,h,T,hd]`, K and V are `[B,kv,T,hd]`; after RMSNorm on Q and K per head (QK-norm, `:801-802`) and RoPE, K and V are appended to the per-slot cache (`OrreryCache.update_kv`, `:224-232`) when `use_cache`. GQA expansion is delegated to `F.scaled_dot_product_attention(..., enable_gqa=num_kv_groups > 1)` (`:773-777`); on `TypeError` the code falls back to `repeat_interleave` of K and V (`:778-784`). The softmax scale is SDPA's default `1/sqrt(hd)`.

Mask handling (`:813-836`):

1. `attention_mask` given: build an explicit boolean mask `causal & key_valid`, adding the diagonal for rows that would otherwise be all-False (avoids NaN, `:822-825`), `is_causal=False`.
2. else if `T == kv_len`: `is_causal=True`.
3. else if `T == 1`: `is_causal=False` (single decode step attends to all cached keys).
4. else (multi-token continuation over a cache): an explicit triangular mask offset by `past_len`.

KV cache cost per token, computed from the layout: `2 * kv * hd` elements per GQA layer execution. For 1b-core (kv=4, hd=64, 16 layers) that is 8,192 elements per token across the model (computed).

### 3.6 Attention backend switch

```python
ATTENTION_BACKENDS = ("auto", "cudnn", "efficient", "math")      # modeling_orrery.py:690
```

* `set_attention_backend(model, name)` (`:711-724`) validates `name`, then sets the instance attribute `attn_backend` on every `GroupedQueryAttention` found by `model.modules()` and returns the count. The class default is `"auto"` (`:730`). It is runtime-only: not in the config, state dict or export. The docstring requires calling it before `torch.compile` because the attribute is guarded by the compiled graph. `train_lm.main` does so before compile (`train_lm.py:1911-1919`), exposed as `--attn-backend`.
* `_sdpa_backend_list(name)` (`:693-708`) returns a priority list or `None`:

| Name | `SDPBackend` priority list | Behaviour |
|---|---|---|
| `auto` | `None` | PyTorch's own dispatch; no context manager |
| `cudnn` | `[CUDNN_ATTENTION, EFFICIENT_ATTENTION, MATH]` | cuDNN first |
| `efficient` | `[EFFICIENT_ATTENTION, MATH]` | mem-efficient first |
| `math` | `[MATH]` | forced reference kernel |

* When a list is returned, `_sdpa` wraps the call in `sdpa_kernel(backends, set_priority=True)` (`:760-763`). Every list ends with a backend that accepts any input, so selection falls through when a backend rejects the input (the docstring's example is cuDNN with FP32). Only selection falls back: an error raised inside a chosen kernel is not retried (docstring, `:693-699`). `flash` is not an explicit option; `auto` may pick it.

### 3.7 SwiGLU MLP

`SwiGLUFFN` (`:842-852`): `down(silu(gate(x)) * up(x))`, three bias-free linears, `3*d*ff` parameters. `down_proj` is flagged for scaled residual init.

### 3.8 Mixture-of-experts / FlexOlmo (`FlexOlmoMoEFFN`)

`:855-931`. Two regimes:

* `num_experts == 1`: a single `SwiGLUFFN` named `ffn` (parameter prefix `...ffn.ffn.*`), no router, returns `(out, None)` (`:869-870`, `:888-889`).
* `num_experts > 1`: an always-on `shared_expert` (`SwiGLUFFN(d, shared_expert_intermediate_size)`), a bias-free `router` (`Linear(d, E)`), and `E` routed `experts` (`SwiGLUFFN(d, ff)`) (`:872-878`).

Routing (`:891-916`): `probs = softmax(router(x).float())`; `topk` with `k = num_experts_per_tok`; for `k > 1` the selected probabilities are renormalised to sum 1 (`:896-897`), for `k == 1` they are left as raw softmax probabilities (so the routed contribution is scaled by a value below 1, inferred from the code). Output is `shared_expert(x) + sum_k w_k * expert_k(x)`. The default path loops over experts with `mask.any()` and `nonzero()` (data-dependent, hence host syncs and compile graph breaks, inferred), accumulating via `index_add_`. A static single-expert path is used when `freeze_for_expert(..., offload_inactive_experts=True)` sets `_active_branch_expert` (`:900-906`): only that expert is evaluated, weighted by the sum of top-k weights that selected it. That path does not reproduce the full-MoE output by design; it exists to train one branch expert.

Auxiliary loss (`:918-928`): with `f_i` the fraction of tokens whose top-1 choice is expert `i` and `p_i` the mean router probability, `aux = router_aux_loss_coef * E * sum_i f_i p_i`; with an attention mask, both are masked means over real tokens. `OrreryModel` averages `aux` over MoE block executions (`:1470`). `OrreryForCausalLM` adds it to the loss only if some router has `requires_grad` (`router_requires_grad`, `:1270-1276`; use `:1752-1753`), so a frozen-router run does not get a constant offset in the reported loss.

`freeze_for_expert` (`:1580-1613`): freezes all parameters, re-enables one expert's parameters (and optionally routers), and moves sibling experts to CPU.

### 3.9 Gated DeltaNet / Mamba-2 decay (`GatedDeltaNetAttention`)

`"deltanet"` layers (`:322-687`). Per head the recurrence documented in the class docstring is `S_t = alpha_t S_{t-1} + beta_t k_t (v_t - alpha_t S_{t-1}^T k_t)^T`, `o_t = S_t^T q_t`, with `S` a `head_dim x head_dim` FP32 state (`:406-440`).

Parameters, `decay_mode == "mamba2"` (`:339-370`):

| Tensor | Shape | Notes |
|---|---|---|
| `qkv_proj` | `d -> 3*inner`, `inner = deltanet_heads * deltanet_head_dim` | no bias |
| `short_conv.conv` | depthwise, `3*inner` channels, kernel 4, with bias | causal, with exact incremental state (`:286-319`) |
| `alpha_proj` | `d -> heads`, no bias | decay input |
| `beta_proj` | `d -> heads`, bias | write strength |
| `A_log`, `dt_bias` | `heads` each, FP32 | tagged `_no_weight_decay` (the tag is not read anywhere in the repo; both are 1-D so the optimiser puts them in the no-decay group anyway, see 02_training_system.md) |
| `g_proj` | `d -> inner` | output gate |
| `head_norm` | `RMSNorm(head_dim)` | per-head |
| `o_proj` | `inner -> d` | residual-out init |

The decay: `log_alpha = -exp(A_log) * softplus(alpha_proj(x) + dt_bias)` (always <= 0), `beta = sigmoid(beta_proj(x))` (`:661-665`). `logsigmoid` mode (legacy) uses `alpha_proj` with bias and `log_alpha = logsigmoid(alpha_proj(x))` (`:361-364`, `:664`).

Initialisation (`_reset_decay_parameters`, `:372-395`): with `u = linspace(0, 1, heads)`, `A = 0.5 * 32^u` (0.5 to 16), `dt = 0.001 * 100^u` (0.001 to 0.1), `dt_bias = inverse_softplus(dt)`, `A_log = log(A)`. At initialisation the per-head decay rate is `A*dt`, ranging from 5e-4 to 1.6 per token (computed), i.e. half-lives of about 1,386 tokens down to about 0.43 token, matching the code comment at `:382`. `beta_proj.bias` is zero.

Forward (`:527-687`): `qkv = qkv_proj(x)`, mask, causal conv, SiLU, split to q/k/v; Q and K are L2-normalised per head (in-kernel on the FLA path, `use_qk_l2norm_in_kernel=True`, explicitly otherwise `:657-658`). Compute path selection:

| Condition | Path |
|---|---|
| CUDA, FLA importable, `seq_len > 1`, `chunk_size in (16,32,64)`, `head_dim >= 16`, not `force_recurrent` | `fla.ops.gated_delta_rule.chunk_gated_delta_rule` (`:560-567`, `:609-625`) |
| CUDA, FLA importable, `seq_len == 1`, `head_dim >= 16` | `fused_recurrent_gated_delta_rule` (`:568-574`, `:626-641`) |
| otherwise and `seq_len > 1` | pure-PyTorch `_chunkwise_parallel` (WY form, triangular solve in FP32, `:442-525`) |
| otherwise and `seq_len == 1` or `force_recurrent` | pure-PyTorch `_step_recurrent` loop (`:406-440`) |

The in-kernel fused Mamba-2 gate is used only when `decay_mode == "mamba2"` and there is no attention mask; otherwise the gate is computed in PyTorch and fed to the kernel (`:583-607`). The output is `o_proj(head_norm(o) * silu(g_proj(x)))` (`:645-647`, `:681-684`). The module is mask-aware: padded positions have zero `log_alpha` and `beta`, i.e. an unchanged state (`:666-669`).

### 3.10 Engram conditional memory

`EngramConditionalMemory` (`:934-1069`), enabled with `use_engram`.

* Table: `nn.Embedding(num_buckets, head_dim_e)` with `head_dim_e = engram_dim // engram_num_heads`, initialised `N(0, 0.02)` (`:953-958`). It is one shared table; the `H` heads differ only in their hash constants. Table parameters: `num_buckets * head_dim_e` (e.g. 1,835,008 x 128 = 234,881,024 for `1b`).
* Hash (`_compute_hashes`, `:981-999`): with token ids `t0` (current), `t1` (previous), `t2` (two back), per head `h`: heads `h < max(1, H//2)` hash bigrams `((t0*pa) ^ (t1*pb) + (h+1)*1315423911) % buckets`; the others hash trigrams `((t0*pa) ^ (t1*pb) ^ (t2*pc) + (h+1)*2654435761) % buckets`. Primes come from three 8-element tables (`:942-944`). In Python `+` binds tighter than `^`, so the per-head offset is added to the last product only, not to the XOR of all terms (computed from operator precedence).
* The first two positions of a sequence see zero history ids (id 0 = `<pad>`) unless a cache supplies them (`:1010-1016`).
* Fusion (`:1046-1069`): fetched rows are reshaped to `[B,T,engram_dim]`; `k = RMSNorm(key_proj(fetched))`, `hvec = RMSNorm(hidden)`; `gate = sigmoid(<hvec,k>/sqrt(d) + gate_bias)` with `gate_bias` initialised to -1.5; `gated = gate * val_proj(fetched)`; a depthwise causal conv (kernel `engram_conv_kernel`) then `silu`; the result is **added** to the embedding output (`return hidden_states + delta`). All Engram linear layers are bias-free.
* Placement: for `engram_device == "cpu"` the table is moved to host RAM after init (`:1267-1268`); during training on CPU the touched bucket ids are recorded for a row-sparse optimiser (`:1031-1037`; see 02_training_system.md). Hashing runs on the table's device.
* Engram projection parameters (key/val projection, norms, gate bias, conv) are counted in the "core" parameters; only the table is in `engram_table_params` (`parameter_summary`, `:1615-1644`).

### 3.11 Multi-token prediction heads

`MultiTokenPredictionHead` (`:1531-1550`): `proj(cat[RMSNorm(h), RMSNorm(embed(next_tok))])` (a `2d -> d` linear), then a pre-norm SwiGLU residual with width `intermediate_size // 2`, then an output RMSNorm. Heads are chained: head `k` consumes head `k-1`'s output (`:1717-1736`), predict offset `k+2`, and reuse the (tied) `lm_head` and embedding. The MTP loss is the mean over heads and is added with weight `mtp_loss_weight` (0.3) (`:1737-1749`). MTP is skipped when `return_pure_ce=True`, so validation is next-token CE only (`evaluate_val`, `train_lm.py:1094-1137`). No preset enables MTP (`--mtp-steps` default 0, `train_lm.py:1624`). The GGUF exporter does not export MTP heads (it maps only the tensors listed at `export_gguf.py:702-760`, inferred).

### 3.12 Logit softcap and chunked cross-entropy

* Softcap: `logits = c * tanh(logits / c)` with `c = config.logit_softcap` (30.0 for the main presets, 0.0 for `*-gguf*` presets) (`:1693-1695`, `:1481-1482`).
* Loss with labels: shifts internally (`h[:, :-1]` against `labels[:, 1:]`, `:1685-1691`), so the training loop passes `labels = input_ids` (`train_lm.py:2429`).
* `_chunked_lm_loss` (`:1489-1528`): if `fla.modules.FusedLinearCrossEntropyLoss` is importable, the device is CUDA and there are at least 64 rows, it is used with `logit_softcapping=cap` and `num_chunks=8`. Otherwise, rows are processed in chunks of `chunked_ce_size`, each chunk computing `linear -> softcap -> float CE (sum)` and wrapped in `torch.utils.checkpoint` when gradients are needed (`:1516-1527`); the sum is divided by the number of non-ignored labels (`-100`). This avoids materialising the `[B*T, V]` FP32 logit tensor.
* When `labels is None` or `return_logits=True`, the full-logit path runs (`:1692-1706`).

## 4. Parameter accounting

### 4.1 Per-layer formulas

Let `d` = hidden, `ff` = intermediate, `h`/`kv`/`hd` = heads/KV heads/head dim, `V` = vocab, `E` = experts, `ff_s` = shared expert width, `I = deltanet_heads * deltanet_head_dim`, `H_d = deltanet_heads`, `K` = conv kernel.

* GQA mixer: `d*h*hd + 2*d*kv*hd + h*hd*d + 2*hd`
* DeltaNet mixer (mamba2 decay): `3*d*I + (3*I*K + 3*I) + d*H_d + (d*H_d + H_d) + 2*H_d + d*I + deltanet_head_dim + I*d`
* Dense FFN: `3*d*ff`. MoE FFN: `3*d*ff_s + d*E + E*3*d*ff`
* Norms per block: `2*d`
* Layer = mixer + FFN + `2*d`
* Model = `V*d` (embedding, tied) + sum of layers + `d` (final norm) + loop conditioner (`2*max_recursions*d` if `use_loop_cond`, plus `2*max_recursions*d*loop_lora_rank` if rank > 0) + Engram (`buckets*(engram_dim/H_e) + 2*engram_dim*d + 2*d + 1 + d*conv_kernel + d`) + MTP heads (`mtp_steps * (2*d*d + 4*d + 3*d*(ff//2))`, formula only; not exercised here).

With `tie_word_embeddings=True` the `lm_head` adds no parameters; `parameter_summary` iterates `self.parameters()`, which de-duplicates shared tensors.

### 4.2 Worked example: `1b-core` (d=1024, ff=2816, h=16, kv=4, hd=64, 16 GQA layers, V=32768)

| Item | Formula | Count |
|---|---|---|
| `q_proj` | 1024 x 1024 | 1,048,576 |
| `k_proj` + `v_proj` | 2 x 1024 x 256 | 524,288 |
| `o_proj` | 1024 x 1024 | 1,048,576 |
| Q/K norms | 2 x 64 | 128 |
| Attention subtotal | | 2,621,568 |
| SwiGLU | 3 x 1024 x 2816 | 8,650,752 |
| Block norms | 2 x 1024 | 2,048 |
| **One layer** | | **11,274,368** |
| 16 layers | | 180,389,888 |
| Final norm | | 1,024 |
| Loop conditioner (`use_loop_cond` default, `max_recursions=4`, rank 0) | 2 x 4 x 1024 | 8,192 |
| **Non-embedding** | | **180,399,104** |
| Embedding (tied, 32768 x 1024) | | 33,554,432 |
| **Total** | | **213,953,536** |

This matches the expected 213,953,536 (180.40M non-embedding + 33.55M embedding) and the meta-device instantiation exactly.

### 4.3 E2 shapes (both use `1b-core` with shape overrides, GQA, kv=4, hd=64)

| Shape | Layer params | Layers | Final norm + loop cond | Non-embedding | Embedding | Total |
|---|---|---|---|---|---|---|
| 28L, d=768, ff=2112, h=12, kv=4 | 1,572,992 attn + 4,866,048 FFN + 1,536 norms = 6,440,576 | 28 -> 180,336,128 | 768 + 6,144 | **180,343,040** | 25,165,824 | **205,508,864** |
| 12L, d=1280, ff=2880, h=20, kv=4 | 3,932,288 attn + 11,059,200 FFN + 2,560 norms = 14,994,048 | 12 -> 179,928,576 | 1,280 + 10,240 | **179,940,096** | 41,943,040 | **221,883,136** |

These match the expected 205.51M / 180.34M and 221.88M / 179.94M, and the meta-device instantiation.

### 4.4 All presets

`PRESETS` is `orrery/train_lm.py:104-526` (14 entries). All have `num_recursions=1`, `max_recursions` 4 (or 1 for `*-gguf*`), no prelude/coda layers, `deltanet_heads` equal to the GQA head count, `deltanet_head_dim=64`, `deltanet_chunk_size=64`, `deltanet_decay_mode="mamba2"`, `head_dim` derived = 64, `rope_theta` default 10000. Counts are at vocab 32,768 and come from the meta-device instantiation (identical to the closed-form formula in every row). `Active/tok` is the repo's own `active_params_per_token` definition (`:1625-1635`): total minus non-selected routed experts minus the Engram table plus `engram_heads*row_width` rows read; the embedding table is counted in full.

| Preset | d | ff | Layers (pattern) | h / kv | Experts (top-k) | Engram (buckets x dim) | Softcap | loop_cond | max ctx | Total | Non-emb | Embedding | Engram table | Active/tok |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `tiny` | 576 | 1536 | 6 (gqa) | 9 / 3 | 1 | off | 30 | on | 2048 | 40,120,896 | 21,246,528 | 18,874,368 | 0 | 40,120,896 |
| `1b-core` | 1024 | 2816 | 16 (gqa) | 16 / 4 | 1 | off | 30 | on | 2048 | 213,953,536 | 180,399,104 | 33,554,432 | 0 | 213,953,536 |
| `1b` | 1024 | 2816 | 16 (gqa) | 16 / 4 | 5 (2) | 1,835,008 x 512 | 30 | on | 2048 | 1,142,031,361 | 1,108,476,929 | 33,554,432 | 234,881,024 | 491,914,753 |
| `1b-long-core` | 1024 | 2816 | 16 (deltanet,gqa x 8) | 16 / 4 | 1 | off | 30 | on | 8192 | 235,309,952 | 201,755,520 | 33,554,432 | 0 | 235,309,952 |
| `1b-long` | 1024 | 2816 | 16 (deltanet,gqa x 8) | 16 / 4 | 5 (2) | 1,835,008 x 512 | 30 | on | 8192 | 1,163,387,777 | 1,129,833,345 | 33,554,432 | 234,881,024 | 513,271,169 |
| `3b-core` | 1536 | 4096 | 20 (gqa) | 24 / 4 | 1 | off | 30 | on | 2048 | 537,997,312 | 487,665,664 | 50,331,648 | 0 | 537,997,312 |
| `3b` | 1536 | 4096 | 20 (gqa) | 24 / 4 | 5 (2) | 4,915,200 x 512 | 30 | on | 2048 | 3,056,315,393 | 3,005,983,745 | 50,331,648 | 629,145,600 | 1,294,708,225 |
| `9b-core` | 2048 | 5632 | 24 (gqa) | 32 / 4 | 1 | off | 30 | on | 2048 | 1,124,193,280 | 1,057,084,416 | 67,108,864 | 0 | 1,124,193,280 |
| `9b` | 2048 | 5632 | 24 (gqa) | 32 / 4 | 7 (2) | 14,417,920 x 512 | 30 | on | 2048 | 8,785,445,889 | 8,718,337,025 | 67,108,864 | 1,845,493,760 | 2,787,591,681 |
| `tiny-gguf` | 576 | 1536 | 6 (gqa) | 9 / 3 | 1 | off | 0 | off | 2048 | 40,116,288 | 21,241,920 | 18,874,368 | 0 | 40,116,288 |
| `1b-gguf-core` | 1024 | 2816 | 16 (gqa) | 16 / 4 | 1 | off | 0 | off | 2048 | 213,945,344 | 180,390,912 | 33,554,432 | 0 | 213,945,344 |
| `1b-gguf` | 1024 | 2816 | 16 (gqa) | 16 / 4 | 5 (2) | off | 0 | off | 2048 | 906,087,424 | 872,532,992 | 33,554,432 | 0 | 490,851,328 |
| `3b-gguf-core` | 1536 | 4096 | 20 (gqa) | 24 / 4 | 1 | off | 0 | off | 2048 | 537,985,024 | 487,653,376 | 50,331,648 | 0 | 537,985,024 |
| `3b-gguf` | 1536 | 4096 | 20 (gqa) | 24 / 4 | 5 (2) | off | 0 | off | 2048 | 2,425,575,424 | 2,375,243,776 | 50,331,648 | 0 | 1,293,113,344 |

Engram preset geometry: `engram_dim=512`, `engram_num_heads=4` (row width 128), `engram_device="cpu"` for all Engram presets (`train_lm.py:182-186`, `244-247`, `304-308`, `365-369`). The `-gguf` presets pair the expert layout with no Engram, no loop conditioner and no softcap, which is what the GGUF exporter requires (`export_gguf.py:521-543`).

The `1b-gguf-core` vs `1b-core` difference (8,192 parameters) is exactly the loop conditioner (`2 x 4 x 1024`); `tiny-gguf` vs `tiny` differs by 4,608 = `2 x 4 x 576` (computed).

Presets also differ in other fields only through the command line: `--hidden-size`, `--intermediate-size`, `--num-attention-heads`, `--num-key-value-heads`, `--trunk-layers`, `--trunk-types`, `--prelude-layers`, `--coda-layers`, `--num-recursions`, `--logit-softcap`, `--residual-init`, `--engram-mode`, `--mtp-steps` (`train_lm._build_config_from_args`, `train_lm.py:1465-1541`). The E2 shapes in 4.3 are produced this way (details in 02_training_system.md).

## 5. Preset family and growth path

Presets form two ladders: dense "core" presets that train within 16 GB, and "full" presets that add routed experts and an Engram table. The intended path (from the preset comments, `train_lm.py:133`, `161`, `255`, `283`, `316`, `344`, and `grow_model.py:1-24`) is to train the core and then convert it to the full model without discarding learned weights.

```mermaid
flowchart LR
    subgraph Dense["Dense cores (num_experts=1, no Engram)"]
      T["tiny 40.1M"]
      C1["1b-core 213.95M"]
      C1L["1b-long-core 235.31M"]
      C3["3b-core 538.0M"]
      C9["9b-core 1.124B"]
    end
    subgraph Full["Full models (5 or 7 experts, top-2, Engram)"]
      F1["1b 1.142B"]
      F1L["1b-long 1.163B"]
      F3["3b 3.056B"]
      F9["9b 8.785B"]
    end
    subgraph GGUF["GGUF-native (no softcap, no loop_cond, no Engram)"]
      G1C["1b-gguf-core"]
      G1["1b-gguf"]
      G3C["3b-gguf-core"]
      G3["3b-gguf"]
      GT["tiny-gguf"]
    end
    C1 -- "grow_model.py: num_experts 1 to 5, top-k 2, attach Engram" --> F1
    C1L -- "same" --> F1L
    C3 -- "same" --> F3
    C9 -- "num_experts 1 to 7" --> F9
    G1C -- "num_experts 1 to 5" --> G1
    G3C -- "num_experts 1 to 5" --> G3
```

What `grow_orrery` does (`orrery/grow_model.py:39-281`):

1. Load the source checkpoint, build a new config from `old.to_dict()` plus overrides (`num_recursions`, `num_experts`, `num_experts_per_tok`, `use_engram`, `engram_*`) (`:67-94`), and instantiate a fresh destination model, cast to the source dtype (`:124-126`).
2. For every destination tensor, apply exactly one rule or fail (`:134-232`):
   * exact copy when the name and shape match;
   * expert upcycling (`num_experts` 1 to N): the dense `ffn.ffn.*` is copied into `ffn.shared_expert.*`; each routed expert's `gate_proj`/`up_proj` is the dense weight plus `N(0, expert_init_noise = 1e-3)` noise and its `down_proj` is zeroed; the router is freshly initialised and recorded as `fresh_init`;
   * Engram attachment: `val_proj.weight` and `short_conv.conv.bias` zeroed, other Engram tensors fresh;
   * Engram bucket expansion: the old table tiled `new/old` times (integer multiples only);
   * `LoopStepConditioner` extension: old rows copied, new rows neutral; or newly enabled conditioner zero-initialised (`lora_a` fresh).
3. Raise if any destination tensor is unaccounted for or any source tensor would be dropped (`:234-245`), then save with `safetensors` and copy the tokenizer files and the two modelling source files (`:250-270`).

Step-0 function preservation (as designed): after upcycling, the routed experts contribute `0` (zero `down_proj`), so the output equals `shared_expert(x)` which is the old FFN; after Engram attachment `delta = silu(conv(gate * val_proj(fetched))) = 0` because `val_proj` and the conv bias are zero. This is argued in code comments and in the docstring; it is not asserted by a run in this document (the repo's tests exercise it; not executed here).

## 6. Presets and the loop/recursion machinery

All presets use `num_recursions = 1`; recursion, prelude injection, MoR gating and the value-residual skip are available through config fields and CLI (`--num-recursions`, `train_lm.py:1530-1536`) but no preset turns them on. When `--num-recursions > 1` the CLI also sets `use_loop_cond=True` and widens `max_recursions` (`:1530-1536`). `LoopStepConditioner` (`:1072-1090`): `gamma` and `beta` are `[max_recursions, d]` zero-initialised; with `rank > 0` there is a low-rank term `x @ lora_a[r] @ lora_b[r]` with `lora_a ~ N(0, 0.02)` and `lora_b = 0`; indices beyond `max_recursions - 1` are clamped (`:1086`).

## Known limitations / open questions

* `OrreryConfig` defaults (vocab 16384) differ from the training pipeline default (32768); a config built without going through `_build_config_from_args` silently carries the smaller vocabulary.
* The `OrreryConfig` class docstring says "Untied RoPE Grouped-Query Attention" (`configuration_orrery.py:11`), while `tie_word_embeddings` defaults to `True` and every preset ties; the comment at line 100 states embeddings are tied. The GGUF exporter docstring also says "Dense untied GQA" (`export_gguf.py:7`). The word appears to refer to something other than embedding tying; the code does not say.
* `LoopStepConditioner` is active (default `use_loop_cond=True`) even when `num_recursions == 1`; rows `1..max_recursions-1` of `gamma`/`beta` are never read in that case (unused parameters that still sit in the optimiser's weight-decay group).
* `use_value_residual` is documented in the config comment as "value residual" but is an output-level skip from the trunk input (`prelude_anchor`) added after the coda, not a value-path residual inside attention (`modeling_orrery.py:1456-1457`).
* DeltaNet `forward` accepts `position_ids` and never uses it; `A_log`/`dt_bias._no_weight_decay` is set but never read.
* Engram hash precedence: the per-head offset binds to the last product term only, so heads share more structure than a full-XOR-plus-offset hash would (inferred from operator precedence; not tested here). Position 0 and 1 hash zero-id history, which is `<pad>`.
* Engram is one table shared by all hash heads; head diversity comes only from hash constants.
* The MoE default path uses data-dependent control flow (`mask.any()`, `nonzero()`), which implies host synchronisation and `torch.compile` graph breaks per expert per layer (inferred); the code notes the static path is only for the single-active-expert branch mode.
* For `num_experts_per_tok == 1` the routed weight is a raw softmax probability (not renormalised), unlike `k > 1`.
* `parameter_summary()["active_params_per_token"]` counts the full embedding table as active and the Engram contribution as `heads*row_width` rows; the definition is the repo's own and should not be read as FLOPs per token.
* Router aux loss is added only when a router is trainable; with `--train-expert` (routers frozen) a growing imbalance would be invisible in the loss (by design, per the code comment at `:1750-1751`).
* `grow_model.py`'s module docstring mentions `--add-recursions` and `--stack-trunk` (G-Stack depth growth); neither flag nor block-duplication code exists in the file (CLI arguments are at `:285-294`).
* `grow_model.py --enable-engram` takes Engram geometry from the CLI or the config class defaults (`engram_dim=256`, 262,144 buckets), not from the `1b`/`3b`/`9b` presets (`engram_dim=512`, preset bucket counts); matching the preset requires passing `--engram-dim 512 --engram-buckets <n>` explicitly (inferred from `grow_model.py:86-93` vs `train_lm.py:182-186`).
* Upcycled experts are near-identical copies (1e-3 noise); the router is random and untrained, so expert specialisation depends entirely on later training.
* Gradient checkpointing wraps blocks only when `use_cache` is False; MoE aux loss under checkpointing is recomputed in the backward pass (`:1291-1304`).
* The attention backend is an unvalidated runtime attribute; a model loaded without `set_attention_backend` uses `auto`. There is no `flash` option, and which kernel `auto` selects for masked attention is not determined by this code.
* `parameter_summary()["effective_unrolled_core_params"]` is defined as core + trunk x (R-1) and ignores that Engram projection parameters are inside "core".
