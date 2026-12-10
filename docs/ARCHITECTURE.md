# Architecture of `zero-core-1b-gqa`

`zero-core-1b-gqa` is a dense, decoder-only causal language model with **968,973,331 parameters**,
trained from random initialisation (the "Orrery-Zero" track). This document specifies every component
with its equation, derives the parameter count, lists what is deliberately left out, and ends each
part with a plain-language summary.

Status of the facts below: every hyper-parameter is read from the preset
(`PRESETS["zero-core-1b-gqa"]` in `orrery/train_lm.py`, merged over `_ZERO_CORE_COMMON`), the
model code (`orrery/modeling_orrery.py`) and the exported `config.json` of the hand-off export
`1b-stage-2.25B-relay` (step 12,600, 2,224,160,768 tokens; kept in the run directory). Code is cited by symbol (class, function or flag) rather than by line number, because line numbers drift.

Related documents: [TRAINING.md](TRAINING.md) (how it is trained and measured) ·
[VIEWERS.md](VIEWERS.md) (how the weights are visualised) · [GLOSSARY.md](GLOSSARY.md) (terms) ·
[orrery/README.md](../orrery/README.md) (the wider `Orrery` model family and trainer flags).

---

## 1. Specification at a glance

| Item | Value | Source |
|---|---|---|
| Type | Dense decoder-only transformer, pre-norm, all 20 layers grouped-query attention (GQA) | preset `trunk_layer_types = ["gqa"] * 20` |
| Layers $L$ | 20 (no prelude/coda layers, `num_recursions = 1`) | preset `num_trunk_layers`; `_ZERO_CORE_COMMON` |
| Model width $d$ | 2,048 | preset `hidden_size` |
| Query heads / KV heads | 16 / 4 (group size 4) | preset `num_attention_heads`, `num_key_value_heads` |
| Head dimension $d_h$ | 128 | export `config.json[head_dim]`; $d / 16$ |
| MLP | SwiGLU, intermediate size 5,632 ($2.75\,d$), no biases | `SwiGLUFFN`; preset `intermediate_size` |
| Normalisation | RMSNorm, $\epsilon = 10^{-6}$, pre-norm + final norm; QK-RMSNorm per head | `RMSNorm`; `GroupedQueryAttention.q_norm` / `k_norm` |
| Position encoding | RoPE, $\theta = 10{,}000$, rotate-half layout, positions restart at each document | `OrreryConfig.rope_theta`; `RotaryEmbedding`; `doc_positions` in `OrreryModel.forward` |
| Attention mask (training and validation) | Causal **and** intra-document (no attention across `<\|file_sep\|>` boundaries) | `doc_ids` in `OrreryModel.forward`; `GroupedQueryAttention._doc_attention` |
| Value residual | ResFormer: $v_\ell = \lambda_\ell v_\ell + (1-\lambda_\ell)\,v_0$ for $\ell = 1..19$; 19 learned scalars | `GroupedQueryAttention.enable_value_residual` and `.forward` |
| Embeddings | Tied (the output head reuses the input embedding matrix) | `_ZERO_CORE_COMMON`: `tie_word_embeddings=True` |
| Vocabulary | 32,768 (byte-level BPE `tok32k_ml_v2`, 40 special tokens at ids 0-39) | export `tokenizer.json` |
| `max_position_embeddings` | 32,768 (preset); trained at sequence length 2,048 | preset `max_position_embeddings` |
| Logit soft-cap | none (`logit_softcap = 0.0`) | `_ZERO_CORE_COMMON` |
| Loss | next-token cross-entropy, computed in chunks of 1,024 positions | `_ZERO_CORE_COMMON`: `use_chunked_ce=True` |
| Dropout | 0.0 (residual and embedding) | export `config.json` |
| Stored dtype of the export | bfloat16 (1,937,972,966-byte `model.safetensors`) | export `config.json[dtype]` |

Two settings of the live run are switched on by trainer flags rather than by the preset:
`--intra-doc-mask` and `--attn-value-residual` (defined in `build_arg_parser`, applied to the preset in
`_build_config_from_args`, both in `orrery/train_lm.py`). Both are recorded as `true` in the exported config, and both are active in the
local run and in the cloud relay (see [TRAINING.md §5](TRAINING.md#5-hf-cloud-relay)).

> **In plain words.** The model is a stack of 20 identical processing layers, each 2,048 numbers wide.
> Text is cut into 32,768 possible pieces ("tokens"). Each layer lets every token look back at earlier
> tokens of the same file (attention) and then transforms each token on its own (the MLP). All
> 968,973,331 adjustable numbers are used for every token; nothing is switched off per token.

---

## 2. Diagrams

### 2.1 The whole stack

```mermaid
flowchart BT
    ids["Token ids, up to 2,048 per row"] --> emb["Token embedding E: 32,768 x 2,048"]
    emb --> b0["Block 0: stores its value vectors as v0"]
    b0 --> b1["Block 1"]
    b1 --> bdots["Blocks 2 to 18"]
    bdots --> b19["Block 19"]
    b19 --> fn["Final RMSNorm"]
    fn --> head["LM head: logits = h times E transposed"]
    head --> logits["32,768 logits per position"]
    b0 -.->|"v0, mixed with weight 1 - lambda"| b1
    b0 -.->|"v0"| bdots
    b0 -.->|"v0"| b19
    emb -.->|"same matrix, tied"| head
```

### 2.2 One decoder block

```mermaid
flowchart TB
    xin["Residual stream x, width 2,048"] --> an["attn_norm: RMSNorm"]
    an --> proj["Projections: q 2,048 to 2,048 / k 2,048 to 512 / v 2,048 to 512"]
    proj --> qk["QK-RMSNorm on q and k, per head, 128 wide"]
    qk --> rope["RoPE on q and k, positions restart per document"]
    proj --> vmix["Value residual: v = lambda v + (1 - lambda) v0"]
    rope --> sdpa["Scaled dot-product attention, 16 query heads share 4 KV heads, causal + intra-document mask"]
    vmix --> sdpa
    sdpa --> o["o_proj: 2,048 to 2,048"]
    o --> add1(("+"))
    xin --> add1
    add1 --> fnorm["ffn_norm: RMSNorm"]
    fnorm --> gu["gate and up: 2,048 to 5,632 each"]
    gu --> swi["SiLU of gate, times up"]
    swi --> down["down: 5,632 to 2,048"]
    down --> add2(("+"))
    add1 --> add2
    add2 --> xout["Residual stream to the next block"]
```

In block 0 the value-residual node is an identity: block 0 owns no $\lambda$ and its values become $v_0$.

> **In plain words.** Read the first diagram from the bottom: token ids become vectors, pass through 20
> blocks, and the top turns the final vector back into a score for every possible next token, reusing
> the same table that turned tokens into vectors at the bottom. The second diagram is one block: a
> "look at context" step and a "think about this token" step, each added on top of what was already
> there (the residual stream), so information can pass a layer unchanged.

---

## 3. Components and equations

Notation: $x \in \mathbb{R}^{d}$ is one position of the residual stream, $d = 2048$; $T$ is the sequence
length; $\odot$ is element-wise product; $\sigma$ is the logistic sigmoid.

### 3.1 RMSNorm

$$
\mathrm{RMSNorm}(x) = g \odot \frac{x}{\sqrt{\tfrac{1}{n}\sum_{i=1}^{n} x_i^2 + \epsilon}}, \qquad \epsilon = 10^{-6}
$$

The normalisation is computed in fp32 and cast back, then multiplied by the learned gain $g$
(class `RMSNorm`). There is no bias and no mean subtraction. The model uses four kinds:
`attn_norm` and `ffn_norm` in every block ($n = 2048$), `q_norm` and `k_norm` inside attention
($n = 128$, one gain vector shared by all heads of that layer), and the final `model.norm` before the
output head.

Each block is pre-norm:

$$
h = x + \mathrm{Attn}\big(\mathrm{RMSNorm}_{\text{attn}}(x)\big), \qquad
x' = h + \mathrm{MLP}\big(\mathrm{RMSNorm}_{\text{ffn}}(h)\big)
$$

> **In plain words.** RMSNorm rescales a vector so its typical entry has size about 1, then applies a
> learned per-channel volume knob ($g$). It keeps numbers in a stable range from layer to layer.
> "Pre-norm" means each sub-layer sees a normalised copy, while the un-normalised running total (the
> residual stream) is carried forward untouched.

### 3.2 Grouped-query attention (16 query heads, 4 KV heads, $d_h = 128$)

For a normalised input $u = \mathrm{RMSNorm}_{\text{attn}}(x)$:

$$
q_h = W_Q^{(h)} u \in \mathbb{R}^{128} \ (h = 0..15), \qquad
k_g = W_K^{(g)} u,\ \ v_g = W_V^{(g)} u \in \mathbb{R}^{128} \ (g = 0..3)
$$

Query head $h$ reads key/value group $g(h) = \lfloor h / 4 \rfloor$ (`GroupedQueryAttention.num_kv_groups`), so each
KV head serves four query heads. The weight shapes are $W_Q \in \mathbb{R}^{2048 \times 2048}$,
$W_K, W_V \in \mathbb{R}^{512 \times 2048}$, $W_O \in \mathbb{R}^{2048 \times 2048}$, all without bias.
Attention for head $h$ at position $t$:

$$
\mathrm{head}_h(t) = \sum_{j} \mathrm{softmax}_j\!\left(\frac{\hat q_h(t)^\top \hat k_{g(h)}(j)}{\sqrt{128}} + M_{tj}\right) v_{g(h)}(j),
\qquad \mathrm{Attn}(u) = W_O\,[\mathrm{head}_0; \dots; \mathrm{head}_{15}]
$$

where $\hat q, \hat k$ are the QK-normalised, RoPE-rotated vectors (§3.3-3.4), $M$ is the mask (§3.5)
and the scale is PyTorch SDPA's default $1/\sqrt{d_h}$ (`F.scaled_dot_product_attention(..., enable_gqa=True)` in
`GroupedQueryAttention._sdpa_dispatch`; FlexAttention in `_doc_attention`). The live run
passes `--attn-backend cudnn` and `--intra-doc-backend flex` (FlexAttention computes the masked
training and validation path).

KV-cache cost at inference (derived): $2 \times 20 \text{ layers} \times 4 \text{ heads} \times 128 \times 2$ bytes
$= 40{,}960$ bytes = 40 KiB per token in bf16, i.e. 80 MiB for a 2,048-token context. With 16 KV heads
it would be four times larger.

> **In plain words.** Attention lets each token ask "which earlier tokens matter to me?" A *query* is the
> question, a *key* is a label each earlier token holds up, and a *value* is the content it hands over
> when picked. Here 16 different questions are asked per layer, but only 4 sets of labels and contents
> are kept, each shared by 4 questions. That sharing (grouped-query attention) cuts memory at
> generation time by 4x; published work reports little loss in quality from it.

### 3.3 QK-RMSNorm

Before RoPE, every query and key head vector is RMS-normalised over its 128 channels with a learned gain
shared across heads (`q_norm`, `k_norm`, applied in `GroupedQueryAttention.forward`):

$$
\tilde q_h = \mathrm{RMSNorm}_{q}(q_h), \qquad \tilde k_g = \mathrm{RMSNorm}_{k}(k_g)
$$

This limits the growth of $\tilde q^\top \tilde k$, which is the usual motivation for QK-norm: the logits
can then grow only through the learned gains, not through the raw size of the projections. The gains
are learned and not bounded; at the latest snapshot the per-layer mean query gain ranges from 0.80 (L0)
to 1.73 (L12), with 1.52 at L13. The value vectors are not normalised.

> **In plain words.** Queries and keys are put on a common scale before they are compared, which makes it
> hard for one head to "shout" by making its numbers huge. Each layer still learns how loud its queries and keys
> should be through the two small gain vectors.

### 3.4 Rotary position embedding (RoPE), $\theta = 10{,}000$

For channel pairs $i = 0..63$ the rotation frequency is $\omega_i = \theta^{-2i/128}$. With the
rotate-half layout used here (`RotaryEmbedding`, `apply_rope`), a vector $z = [z_1; z_2]$
(two halves of 64) at position $p$ becomes

$$
\mathrm{RoPE}(z, p) = z \odot \cos(p\,\omega') + [-z_2; z_1] \odot \sin(p\,\omega'),
\qquad \omega' = [\omega; \omega]
$$

so $\hat q(t)^\top \hat k(j)$ depends on positions only through $p_t - p_j$.

**Per-document position reset.** When the intra-document mask is active, the model derives positions
itself (passing `position_ids` raises an error):

$$
p_t = t - s_t, \qquad s_t = \max\{\, j \le t : \text{token}_j = 15 \,\}
$$

where id 15 is the document-start token `<|file_sep|>` and $s_t = 0$ if no document start precedes $t$
in the row (`doc_start` / `doc_positions` in `OrreryModel.forward`). Each file
therefore starts at position 0, as it would at inference time when a single file is the prompt.

> **In plain words.** RoPE tells attention how far apart two tokens are by rotating their vectors by an
> amount that grows with position; only the difference in rotation matters. Because many files are
> packed into one training row, the position counter is reset to zero at the start of each file, so a
> file at the end of a row is treated exactly like a file at the start.

### 3.5 Intra-document attention mask

Training rows of 2,048 tokens are packed with several files, each formatted
`<|file_sep|>{path}\n{code}<eos>`. The document-start token is the config's `bos_token_id = 15`
(`<|file_sep|>`); the shards never contain id 1 (`<bos>`). Document ids are a running count of
document starts, $\mathrm{doc}(t) = \sum_{j \le t} [\text{token}_j = 15]$, and

$$
M_{tj} = \begin{cases} 0 & j \le t \ \text{and}\ \mathrm{doc}(j) = \mathrm{doc}(t) \\ -\infty & \text{otherwise} \end{cases}
$$

(`OrreryModel.forward`; requires all-GQA layers, checked by `validate_core_v2_config` in
`configuration_orrery.py`). The mask is
used in training and in validation (`val_packed_doc_mask: true` in every local and cloud eval record).
It is a packed-row training device: with a KV cache the model refuses it
(`OrreryModel.forward` raises an error), and ordinary generation uses plain causal attention.

> **In plain words.** A training row may contain the end of one file and the start of another. The mask
> stops tokens in one file from reading the unrelated file next to it, so the model never learns
> spurious links between neighbouring but unrelated files.

### 3.6 Value residual (ResFormer)

Layer 0 stores its value vectors as $v_0$ (per KV head) and owns no extra parameter. Each later layer
$\ell = 1..19$ owns one fp32 scalar $\lambda_\ell$, initialised to 0.5 (`torch.full((1,), 0.5)`), and
replaces its values by

$$
v_\ell \leftarrow \lambda_\ell\, v_\ell + (1 - \lambda_\ell)\, v_0
$$

after QK-norm/RoPE of $q, k$ and before the KV-cache update, so a cache holds the mixed values
(`GroupedQueryAttention.forward`). There is **no clamp**: $\lambda_\ell$ may leave $[0, 1]$. It receives
no weight decay because, as a 1-D tensor, the optimiser puts it in the AdamW no-decay group
(`HybridMuonAdamW.from_model` in `muon.py`); the `_no_weight_decay` attribute set in
`GroupedQueryAttention.enable_value_residual` is not read by the optimiser.

Observed behaviour of $\lambda$ during Stage 1 (weight statistic, see [TRAINING.md §8](TRAINING.md#8-weight-space-findings)):
at the latest snapshot (labelled 2.46 B tokens, weights at ≈2.44 B) layers L4-L11 keep
$\lambda \approx 0.81$-$0.96$ (mostly their own values), while L13 and L15-L19 have drifted to
$\lambda \approx -0.83$ to $-1.76$.

> **In plain words.** Every layer computes its own "content" vectors, but it may also borrow the content
> computed by the very first layer, which is still close to the raw tokens. $\lambda$ is a learned dial:
> 1 means "only my own content", 0 means "only layer 0's content". Nothing stops the dial from going
> past those ends, and in the upper layers it has: they now add more than one full copy of layer 0's
> content and subtract part of their own.

### 3.7 SwiGLU MLP (intermediate size 5,632)

$$
\mathrm{MLP}(u) = W_{\text{down}}\Big(\mathrm{SiLU}(W_{\text{gate}}\,u) \odot (W_{\text{up}}\,u)\Big),
\qquad \mathrm{SiLU}(a) = a\,\sigma(a)
$$

with $W_{\text{gate}}, W_{\text{up}} \in \mathbb{R}^{5632 \times 2048}$ and
$W_{\text{down}} \in \mathbb{R}^{2048 \times 5632}$, no biases (class `SwiGLUFFN`). Because
`num_experts = 1` this is a plain `SwiGLUFFN`, not a router or mixture of experts
(the MoE class `FlexOlmoMoEFFN` is not instantiated). Each of the 5,632 hidden units ("neurons") $j$ is defined by row $j$
of gate, row $j$ of up and column $j$ of down; the model has $20 \times 5632 = 112{,}640$ of them.

> **In plain words.** After attention has gathered context, each token passes through a wide
> two-path filter: one path (gate) decides how much of each of 5,632 features to let through, the other
> (up) supplies the feature, and a third matrix (down) folds the result back to 2,048 numbers. This is
> where most of the parameters, and most of the per-token computation, sit.

### 3.8 Tied embeddings and the output head

The input embedding $E \in \mathbb{R}^{32768 \times 2048}$ maps token $i$ to row $E_i$. The output head
reuses it: $\text{logits} = E\,\mathrm{RMSNorm}_{\text{final}}(x_{20})$ (`lm_head.weight` is
`embed_tokens.weight`), so the head adds 0 parameters (`tie_word_embeddings=True`). The training run also uses
`--mu-centering`, which subtracts the mean row from $E$ after each optimiser step
(`apply_mu_centering` in `orrery/optim_extras.py`).

> **In plain words.** The same table is used to read tokens in and to score tokens out. That saves
> 67 million parameters and ties "what a token means as input" to "what predicts it as output".

### 3.9 Initialisation

All linear and embedding weights are drawn from $\mathcal{N}(0, 0.02^2)$. With `residual_init="scaled"`
the two projections that write into the residual stream, `o_proj` and `down_proj`, use
$\sigma = 0.02 / \sqrt{2 \times 20} \approx 0.00316$. Every $\lambda_\ell$ is set to 0.5
(`OrreryPreTrainedModel._init_weights`; `GroupedQueryAttention.reset_value_residual`).

> **In plain words.** Training starts from small random numbers. The layers that add to the running
> total start even smaller, so that 20 layers of additions do not blow up the signal at the start.

---

## 4. Parameter count: 968,973,331

Symbols: $V = 32768$, $d = 2048$, $d_{ff} = 5632$, $L = 20$, $H = 16$, $H_{kv} = 4$, $d_h = 128$.

| Component | Formula | Parameters |
|---|---|---:|
| Token embedding (tied with the output head) | $V \cdot d$ | 67,108,864 |
| Attention, per layer: $W_Q$ | $d \cdot H d_h$ = 2,048 × 2,048 | 4,194,304 |
| Attention, per layer: $W_K$ | $d \cdot H_{kv} d_h$ = 2,048 × 512 | 1,048,576 |
| Attention, per layer: $W_V$ | 2,048 × 512 | 1,048,576 |
| Attention, per layer: $W_O$ | 2,048 × 2,048 | 4,194,304 |
| QK-norm gains, per layer | $2 d_h$ | 256 |
| SwiGLU, per layer | $3 \cdot d \cdot d_{ff}$ = 3 × 11,534,336 | 34,603,008 |
| Block RMSNorm gains, per layer | $2d$ | 4,096 |
| **Per layer** | 10,485,760 + 256 + 34,603,008 + 4,096 | **45,093,120** |
| 20 layers | $20 \times 45{,}093{,}120$ | 901,862,400 |
| Value-residual scalars $\lambda_1..\lambda_{19}$ | $L - 1$ | 19 |
| Final RMSNorm gain | $d$ | 2,048 |
| Output head | tied | 0 |
| **Total** | 67,108,864 + 901,862,400 + 19 + 2,048 | **968,973,331** |

The total equals the figure reported by the Neural Map extractor (`arch.params`), the Command Center
model panel and [SPEEDUP-AND-HF-PLAYBOOK.md](SPEEDUP-AND-HF-PLAYBOOK.md). Without
`--attn-value-residual` the same preset has 968,973,312 parameters. Active parameters per token equal
the total (dense model).

Shares: embedding 6.93 %, attention 21.64 % (20 × 10,485,760 = 209,715,200), SwiGLU 71.42 %
(20 × 34,603,008 = 692,060,160), norm gains 89,088 (< 0.01 %), $\lambda$ 19.

Derived storage figures: $968{,}973{,}331 \times 2$ bytes = 1.80 GiB in bf16. For training-compute
estimates, the common approximation of about $6N$ FLOPs per training token gives
$\approx 5.8 \times 10^{9}$ FLOPs per token (an approximation, not a measurement).

### 4.1 Parameter split by optimiser

`HybridMuonAdamW.from_model` (`orrery/muon.py`) sends every 2-D hidden matrix to Muon and
everything else to AdamW:

| Group | Tensors | Parameters | Weight decay |
|---|---|---:|---|
| Muon | $W_Q, W_K, W_V, W_O, W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}$ in all 20 layers: $20 \times (10{,}485{,}760 + 34{,}603{,}008)$ | 901,775,360 | 0.05 (decoupled) |
| AdamW, no decay | tied embedding | 67,108,864 | 0.0 |
| AdamW, no decay | RMSNorm and QK-norm gains: $20 \times 4{,}352 + 2{,}048$ | 89,088 | 0.0 |
| AdamW, no decay | $\lambda_1..\lambda_{19}$ | 19 | 0.0 |
| **Sum** | | **968,973,331** | |

The AdamW "decay" group (2-D, non-embedding tensors not handled by Muon) is empty for this model. See
[TRAINING.md §2](TRAINING.md#2-optimisers) for the optimiser settings.

> **In plain words.** Of the roughly 969 million numbers, 93 % are large matrices inside the layers;
> those are trained by Muon, an optimiser designed for matrices. The remaining 7 % (mostly the token
> table, plus a few thousand volume knobs and the 19 mixing dials) are trained by AdamW, the standard
> optimiser.

---

## 5. Deliberately absent

The `Orrery` code base supports many optional components ([orrery/README.md](../orrery/README.md)).
`zero-core-1b-gqa` switches almost all of them off so that the Stage 1 result measures a plain,
well-understood backbone. The two exceptions are the value residual and the intra-document mask, which
the run enables with `--attn-value-residual` and `--intra-doc-mask` (§3.5-3.6). Everything below is off,
per the preset and the exported config:

| Component | Setting | Note |
|---|---|---|
| Mixture of experts | `num_experts = 1` | plain SwiGLU, no router |
| Multi-token prediction (MTP) | `mtp_steps = 0` | a post-hoc MTP draft head is planned for Stage 3D, on a frozen trunk |
| Logit soft-cap | `logit_softcap = 0.0` | the configuration class default is 30.0; zero-core presets override it |
| z-loss | `z_loss_coef = 0.0` in the run | the flag `--z-loss-coef` exists |
| Engram host-RAM lookup table | `use_engram = False` | |
| Delta / adaptive-loop / PKM / span-delta / mental-compiler / line-critic pillars | all `False` | |
| Linear-attention (Gated DeltaNet) layers | none | all 20 layers are `gqa` |
| Weight-tied recursion | `num_recursions = 1` | |
| U-Net skips, smear gate, value embeddings, KV short-conv, attention output gate, embedding norm | off | export `config.json` |
| Biases, dropout | none / 0.0 | |

Runtime-only option: `--fused-projections` stores $W_Q, W_K, W_V$ as one `qkv_proj` (rows 0:2048 q,
2048:2560 k, 2560:3072 v) and gate/up as one `gate_up_proj` (first 5,632 rows gate). It changes tensor
names in the live `.pt` states, not the mathematics. The GGUF/HF exporters un-fuse them
(`orrery-zero/ops/checkpoint_pipeline.py`).

> **In plain words.** Many experimental add-ons exist in the code base. Apart from two small, published
> ideas (the value residual and the per-file attention mask), none are used here. The goal of this run
> is a clean, conventional model whose behaviour can be attributed to a small number of well-known
> design choices.

---

## 6. Compatibility notes

- **Hugging Face Transformers.** Exports use custom code (`auto_map` to
  `modeling_orrery.OrreryForCausalLM`) and need `trust_remote_code=True`.
- **GGUF.** `orrery/export_gguf.py` writes a `qwen3`-architecture GGUF with an extension key
  `qwen3.attention.value_residual` (module docstring and the `attn_value_residual` check in `orrery/export_gguf.py`). Stock llama.cpp or Ollama do not
  implement the value residual and therefore cannot run these files faithfully; the Command Center
  playground uses a value-residual-capable `sonder-infer` build or the faithful PyTorch CPU path
  ([VIEWERS.md](VIEWERS.md#14-model-playground)).
- **Export precision.** `orrery-zero/ops/checkpoint_pipeline.py` stores the weight matrices of the HF
  export as BF16 and keeps the training-state dtype (float32) of every 1-D tensor (RMSNorm and QK-norm
  gains, value-residual $\lambda$) and of the float32-guarded control weights; the export's `precision`
  manifest (also in `stage_receipt.json`) lists each tensor's training dtype, stored dtype and whether it
  was converted. Embeddings, an untied `lm_head` and Engram tables are matrices and are converted to BF16.
  The preserved float32 norm gains reach the GGUF and any float32 load (`dtype=torch.float32`), but a
  default or `dtype="auto"` `from_pretrained` loads them as BF16, because `config.json` records
  `bfloat16`; only $\lambda$ stays float32 there, as the model builds it in float32. The GGUF writes
  matrices at `--outtype` and those norms, $\lambda$ and MoE routers as F32 from the HF values. The
  checkpoint pipeline's CPU smoke casts the exported model to float32, which holds every exported value
  exactly. The quantization gate's numeric check rounds each reference parameter to the type
  the reference GGUF actually stores it as (`round_weights_to_gguf` in
  `orrery-zero/eval/quant_release_gate.py`, schema `gguf_tensor_names` in `orrery/export_gguf.py`). The
  stage receipt records `native_parity: not run`: the pipeline's upload is a private backup, not a
  certified runtime release.
- **Hard-coded viewers.** The Neural Map extractor and the dashboard's fallback model spec are written
  for exactly this shape (20 layers, $d = 2048$, $d_{ff} = 5632$) and would mis-read another preset.

> **In plain words.** The model can be loaded with the usual Hugging Face tools if you allow its own
> model code to run. Popular local runners such as llama.cpp would load the file but compute the wrong
> thing, because they do not know about the value-residual mixing.
