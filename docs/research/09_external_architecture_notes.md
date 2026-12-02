# 09 — External architecture notes: Inkling 2 Mini (looped MoE)

> Historical research snapshot; see [source and status](README.md#source-and-status).

Purpose: record design ideas taken from a published model's configuration and write-up, and how each maps
onto Orrery. Under the from-scratch policy (`07_methodology_and_integrity.md` §1), **ideas, architecture,
hyperparameters and tensor layouts may be taken from other models; weights, outputs and logits may not**
(no initialisation, transplant or distillation). Nothing here has been implemented or measured for Orrery.

Sources (read 2026-11-28): `thinkingmachines/Inkling-2-Mini` `config.json` and model card on Hugging Face;
the launch post at thinkingmachines.ai/news/inkling-2-mini. Statements marked *(derived)* are our reading of
the config, not stated by the authors.

## 1. Reported configuration (text model)

| Item | Inkling 2 Mini | Orrery `1b-core` |
|---|---|---|
| Params | 26.4B total, 3.4B active (5.4B effective with 3 passes) | 214M dense |
| Layers | 24 weights, 48 applications: layers 6–17 (0-indexed) run 3× (`loop_config: core_start 6, core_end 18, num_passes 3`) | 16 (prelude/trunk/coda structure exists; `num_recursions=1` in current preset) |
| Width / heads | d 2304; 24 q / 8 kv heads, head_dim 128 | d 1024; 16 q / 4 kv, head_dim 64 |
| Attention | hybrid: sliding window 1024 on 20 layers, global on 5, 11, 17, 23 *(derived from `local_layer_ids`)*, i.e. 5:1 local:global | all global GQA |
| Attention stabilisers | `qk_l2_clip_threshold` 22.63 (= √512), value norm without gain, log-length attention scaling (`log_scaling_n_floor` 8192, α 0.1) | QK-norm |
| Position | `d_rel` 16, `rel_extent` 1024 (a relative-position scheme, not described); no RoPE θ in the text config | RoPE |
| Short conv | `sconv_kernel_size` 4 | none |
| FFN | MoE, 128 experts, top-8, no shared expert, expert width 1152, `route_scale` 8, gate bias; softcaps on gate (4) and up (25) projections | dense SwiGLU ff 2816 (MoE optional) |
| Residual | "attention residuals" (Kimi Team, arXiv 2603.15031): each layer mixes the outputs of earlier 6-layer blocks with learned weights | standard residual, depth-scaled init |
| Logit softcap | 30 | 30 |
| Vocab | 201,024 (200,058 unpadded) | 32,768 |
| MTP | 3-layer block-speculative head (`block_size` 8, `markov_rank` 256, reads layers 5/23/41/48); not described in prose | MTP option exists |
| Precision | NVFP4 for expert layers from pre-training through RL; last 4 layers MXFP8 | bf16; FP8 (TorchAO) candidate |

## 2. Looping design (the part most relevant to Orrery)

- **Loop the middle, not the end.** The authors report that looping the middle 12 layers beat looping the
  last 12 on 27 of 28 evaluations; at step 2,000 a non-looped baseline needed 1.51–1.91× compute to match the
  middle loop vs 1.24–1.36× for the last-layer loop. Orrery's prelude/trunk/coda split already allows this.
- **Message gate, closed at init.** Every pass restarts from the prelude output; passes 2–3 also receive the
  previous pass's output ("message") through a learned low-rank gate (`gate_rank` 64) that initially blocks
  the message entirely, so training starts as a non-looped model and the gate opens over training.
  Orrery's `inject_gate` (`modeling_orrery.py`, zero weight, bias −1) starts at sigmoid(−1) ≈ 0.27, i.e. partly
  open, and `LoopStepConditioner` is active even at `num_recursions=1` and is weight-decayed (noted in
  `02_training_system.md` as open code issues). A fully closed initial gate is a concrete alternative.
- **Fixed depth.** No early exit (`is_varloop: false`); a separate research model with 1–5 passes exists.

## 3. Candidate Orrery experiments (not scheduled)

Ordered by expected value for a model of Orrery's size; each is a single-factor arm against the E1–E3 baseline.

1. **Middle loop:** e.g. 4 prelude + 8 trunk × 2 + 4 coda (same weights as 16L, 24 applications), with a
   closed-at-init low-rank message gate; compare at matched tokens *and* matched FLOPs.
2. **Hybrid attention 5:1** (sliding window 1024 + global every 6th layer): mainly a throughput and
   long-context lever; at seq 1024 it changes nothing, so it belongs with the context-extension phase.
3. **Gate/up softcaps and QK L2 clip** as stability measures for FP8/FP4 training.
4. **Attention residuals** (read arXiv 2603.15031 first).
5. **MoE with mid-training pruning** (start 384 experts top-8, prune to the 128 most-used): relevant only at
   the growth stage.
6. **NVFP4** expert layers: the RTX 5070 Ti (Blackwell) has FP4 tensor cores; needs a training recipe and
   library support check before it is an option.

Not usable under the policy: the authors' post-pruning "healing" (1T tokens distilled from a larger model)
and on-policy distillation in alignment.

## 4. Tensor-level structure (from the GGUF and MTP headers)

Source: header-only read (metadata and tensor names/shapes, no weight data) of
`LuceLoop-26B-Fast-IQ4_NL-16GB.gguf` (GGUF v3, 704 tensors, 63 keys; `general.architecture = inkling2_loop`;
a weight-tuned third-party derivative whose architecture is unchanged) and its `mtp.safetensors`. Script:
a stand-alone header parser, run 2026-11-28. **All functional readings below are inferred from names and
shapes**; the authors do not document them.

| Tensors (per layer unless noted) | Shape | Reading *(inferred)* | Orrery relevance |
|---|---|---|---|
| `attn_gate` | 2304 → 3072 (= 24 heads × 128) | output gate on the attention heads before `attn_output` (gated attention) | cheap single-factor arm at 214M |
| `attn_sink_proj` | 2304 → 24 | per-head, input-dependent attention sink | stability, long context |
| `attn_k_conv`, `attn_v_conv` | 4 × 1024 | depthwise causal conv (kernel 4) on K and V | short-conv layers are a known small-model lever |
| `attn_post_conv`, `ffn_post_conv` | 4 × 2304 | depthwise causal conv on the attention and FFN outputs | same |
| `attn_rel`, `attn_rel_bias`, `attn_rel_clip` | 2304 → 384 (24 × 16); 16 × 1024; 16 × 24 | learned relative-position term in a 16-dim space over 1,024 distances, clipped; `rope.dimension_count = 0`, so **no RoPE** | position-encoding alternative; test only with context extension |
| `attn_q_clip` | 128 × 24 | per-head, per-channel learned QK clip (global threshold 22.63) | FP8/FP4 stability |
| `attn_{q,k,v}_inp_norm`, `attn_{k,v}_conv_proj` (4 layers only: the global ones) | 2304; 2304 → 32 | extra input norms and a conv projection on the 4 global-attention layers | — |
| `attn_res_query`, `ffn_res_query`, `output_res_query` | 2304 | one learned query vector per sub-layer: depth-wise attention over earlier block outputs (attention residuals, block size 6) | cheap to add; read arXiv 2603.15031 |
| `token_embd_norm` | 2304 | norm directly after the embedding | trivial arm |
| `ffn_gate_inp` (F32) + `exp_probs_b.bias` | 2304 → 128; 128 | router with a per-expert bias, consistent with auxiliary-loss-free load balancing | use if Orrery goes MoE |
| `ffn_gate_up_exps`, `ffn_down_exps` | 2304 → 2 × 1152 × 128; 1152 → 2304 × 128 | fused gate/up experts; activation keys `situ_beta 4`, `situ_linear_beta 25` match the config's gate/up softcaps | — |
| `loop_{q,k,v,ffn}_ctrl_{down,gain,forget}` (12 core layers) | 4608 → 64; 64 → 2304 (gain, forget) | per-projection low-rank loop controller: input is twice the width (current state ‖ message), output a gain and a forget gate per channel, at Q, K, V and FFN separately | **direct template for Orrery's `LoopStepConditioner`** (which is a per-step FiLM + LoRA on the block input only) |
| `loop_msg_query` (12 core layers) | 2304 → 4 | learned selection over 4 sources (prelude output + pass outputs) | same |

Precision as shipped: 225 tensors IQ4_NL, 478 F32 (all norms, gates, loop controllers, router), embedding
Q8_0. The loop controllers and router being kept in F32 even in a 4-bit file suggests they are
precision-sensitive *(inferred)*.

**MTP / speculator (`mtp.safetensors`, BF16, 3 layers).** Dense layers (FFN 9,216) with a second set of
K/V projections and norms (`k_proj_ctx`, `v_proj_ctx`) that attend to the target model's hidden states; a
`fuse_weight` (4 × 4) mixing four target layers (`target_layer_ids` 5, 23, 41, 48); a `mask_embed` vector
and `block_size` 8, consistent with drafting a block of 8 masked positions in parallel; and a low-rank
"Markov" head (token table 201,024 × 256, an RNN projection 5,120 → 768) for sequential refinement within the
block. Relevant to Orrery only as an inference-speed design for later.

**Tokenizer.** GPT-2-style byte-level BPE, 200,058 tokens, 424,413 merges; chat template with an explicit
reasoning-effort system line. Orrery keeps its own `tok32k_v1`; this vocabulary is not used.

## 5. Shortlist for 214M-scale single-factor arms (after E3)

From §1–4, cheapest first: (a) attention output gate; (b) short causal convs on K/V; (c) embedding norm;
(d) learned attention sinks; (e) attention residuals; (f) middle loop with a closed-at-init, per-projection
low-rank gain/forget controller replacing `LoopStepConditioner`. (b)–(d) add < 0.02 % parameters each (kv conv k=4: +32,768; embed norm: +1,024 at `1b-core`). (a) as an elementwise gate (hidden → heads × head_dim, as in Inkling) adds +16.8M (+7.8 % of 213.95M total, +9.3 % of non-embedding), which confounds a single-factor arm; a headwise gate (hidden → heads, +16k per layer) or a parameter-matched baseline is needed.
