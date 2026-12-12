# Glossary and word map

Plain-language meanings of the technical terms used in [README.md](../README.md),
[ARCHITECTURE.md](ARCHITECTURE.md), [TRAINING.md](TRAINING.md) and [VIEWERS.md](VIEWERS.md). Each entry
gives a one-sentence meaning and, where it helps, an everyday analogy. Analogies are aids to intuition,
not exact descriptions.

[BRAIN.md](BRAIN.md) compares the model with biological brains and says where each point can be seen in Orrery.

## How the concepts relate

```mermaid
mindmap
  root((Orrery language model))
    Model
      Tokens and tokenizer
      Token embedding
      20 decoder layers
        Attention
          Query heads
          Key and value heads
          QK-norm
          RoPE positions
          Intra-document mask
          Value residual lambda
        MLP
          SwiGLU neurons
        RMSNorm
        Residual stream
      Tied LM head
    Training
      Data
        Code corpus, 25 languages
        Validation split
      Optimiser
        Muon
        AdamW
        Weight decay
      Schedule
        Warmup
        Stable phase
        Decay
      Hardware
        DiLoCo on two GPUs
        HF Cloud Relay
        FP8 and bf16
    Measurement
      Loss
      Bits per byte
      Evaluation noise
      Snapshots
        Energy
        Plasticity
        Effective rank
        Composition score
```

Read it as three questions: *what is the model* (left), *how is it trained* (middle), and *how do we
know how it is doing* (right).

---

## Model

| Term | Meaning | Analogy |
|---|---|---|
| **Language model** | A program that, given some text, assigns a probability to every possible next piece of text. | Predictive text on a phone keyboard, at much larger scale. |
| **Token** | One piece of text from a fixed list of 32,768 pieces; common words or code fragments are one token, rare ones are split. | Syllables: a long word is spelled with several. |
| **Tokenizer** | The fixed procedure that cuts text into tokens and back. | A dictionary that maps every word piece to a number. |
| **Byte-level BPE** | The tokenizer method used here: start from the 256 possible bytes and repeatedly merge the most frequent neighbouring pairs into new tokens. | Inventing abbreviations for the letter pairs you write most often. |
| **Special token** | A reserved token with a control meaning (end of file, start of a chat turn, tool call), not ordinary text. | Punctuation marks that tell the reader how to read, not what to read. |
| **`<\|file_sep\|>`** | The special token (id 15) that starts each source file in the training data. | A page divider between documents in a binder. |
| **Parameter** | One adjustable number inside the model; this model has 968,973,331. | One knob on a very large mixing desk. |
| **Dense model** | Every parameter is used for every token (as opposed to a mixture of experts). | A team where everyone works on every task. |
| **Decoder-only transformer** | The model family: a stack of identical layers, each mixing information across tokens (attention) and within a token (MLP). | An assembly line of identical stations. |
| **Layer / block / storey** | One of the 20 stacked processing stages; "storey" is the Neural Cathedral's word for its 3-D floor. | One station on the assembly line. |
| **Hidden size / width ($d$)** | The number of values (2,048) that represent each token inside the model. | The number of measurements recorded for each item. |
| **Residual stream** | The running 2,048-value representation of each token that every layer reads from and adds to. | A shared notebook each station reads and writes notes into, never erasing. |
| **Pre-norm** | Each layer normalises its input copy before working on it, while the residual stream itself is left unnormalised. | Each station works from a tidy photocopy of the notebook. |
| **RMSNorm** | Rescales a vector so its typical value is about 1, then multiplies by learned gains. | An automatic volume levelling, followed by a per-channel equaliser. |
| **Gain** | The learned multiplier in a normalisation layer. | A volume knob per channel. |
| **Attention** | The step in which each token gathers information from earlier tokens, weighted by relevance. | Looking back through earlier pages for the passages that matter to the current sentence. |
| **Query / key / value** | For attention, each token produces a query (what it looks for), a key (what it offers to be found by) and a value (what it hands over). | A library: the query is your search, keys are catalogue labels, values are the books. |
| **Attention head** | One independent attention computation with its own query; this model has 16 per layer. | One of 16 readers, each looking for something different. |
| **Grouped-query attention (GQA)** | 16 query heads share 4 sets of keys and values, 4 queries per set. | 16 readers sharing 4 copies of the catalogue. |
| **KV cache** | Stored keys and values of earlier tokens, reused during generation; 40 KiB per token here. | Notes kept so earlier pages need not be re-read. |
| **Head dimension ($d_h$)** | The size of one head's query, key and value vectors (128). | |
| **Softmax** | Turns a list of scores into positive weights that sum to 1. | Splitting 100 % of your attention according to how interesting each item is. |
| **QK-norm (QK-RMSNorm)** | Normalising queries and keys before comparing them, which limits how large attention scores can grow (a learned gain per dimension still scales them). | Making every reader speak at the same volume before comparing what they say. |
| **RoPE (rotary position embedding)** | Encodes each token's position by rotating its query and key vectors, so attention depends on relative distance. | Clock hands: the angle between two hands tells you the time difference. |
| **$\theta$ (RoPE base)** | Sets how fast the RoPE rotations turn (10,000 here); larger values suit longer contexts. | The gearing of the clock. |
| **Per-document position reset** | The position counter restarts at 0 at each `<\|file_sep\|>` in a packed training row. | Page numbers restarting at 1 for each chapter. |
| **Packed row** | A 2,048-token training sequence filled with several files back to back. | Packing several letters into one envelope. |
| **Intra-document mask** | Prevents tokens from attending to other files in the same packed row. | Blinkers that keep a reader on their own letter. |
| **Causal mask** | Prevents tokens from attending to later tokens. | Not being allowed to read ahead. |
| **Value residual (ResFormer)** | Each layer mixes its own values with layer 0's values using a learned weight $\lambda$. | Each station may consult the original raw materials as well as the current workpiece. |
| **$\lambda$ (value-residual weight)** | The learned mixing dial: 1 = own values only, 0 = layer 0's only; unbounded, so it can go negative. | A blend slider that, here, is allowed to go past its end stops. |
| **MLP / feed-forward network** | The per-token step after attention, transforming each token independently. | The station's own workbench. |
| **SwiGLU** | The MLP variant used: one projection (gate) controls how much of another (up) passes through, then a third (down) maps back. | A tap (gate) controlling the flow of a pipe (up). |
| **SiLU** | The smooth activation function $a \cdot \sigma(a)$ applied to the gate. | A dimmer switch rather than an on/off switch. |
| **Neuron (SwiGLU hidden unit)** | One of the 5,632 intermediate features per layer (112,640 in total). | One worker at the workbench. |
| **Intermediate size** | The number of neurons per layer (5,632). | |
| **Embedding** | The table that turns each token id into a 2,048-value vector. | Looking up a word's entry in a dictionary. |
| **LM head / logits** | The final step that scores every possible next token; the scores are logits. | The model's final vote over all 32,768 options. |
| **Tied embeddings** | The input embedding table and the output head are the same matrix. | Using one dictionary both to read and to write. |
| **Logit soft-cap** | An optional limit on how large logits can grow; not used in this model. | |
| **Mixture of experts (MoE)** | A design where each token uses only some of the parameters, chosen by a router; not used in this model. | A team where a dispatcher sends each task to two specialists. |
| **Multi-token prediction (MTP)** | Extra heads that predict several tokens ahead; not used in Stage 1, planned as a separate draft head later. | |
| **Initialisation** | The random starting values of the parameters before training. | A blank, slightly noisy sheet. |
| **Checkpoint** | A saved copy of all parameters (and, for resuming, the optimiser state) at one point in training. | A save game. |
| **Export** | A checkpoint converted to a standard format (Hugging Face safetensors, GGUF) for other tools. | Saving a document as PDF. |
| **safetensors** | A file format for storing model tensors safely and quickly. | |
| **GGUF** | A single-file model format used by llama.cpp-family runners. | |
| **`trust_remote_code`** | A Hugging Face setting that allows loading model code shipped with the checkpoint. | Agreeing to run the installer that came with a program. |

## Training

| Term | Meaning | Analogy |
|---|---|---|
| **Pre-training (Stage 1)** | The first and longest phase: learning to predict the next token on a large unlabelled corpus. | Reading a whole library before taking any lessons. |
| **Corpus** | The body of training text; here 5.05 B training tokens of source code in 25 languages (≈4.32 B distinct; small languages upsampled up to 4×). | The library. |
| **Epoch** | One full pass over the corpus; the 15 B-token target is about 3 epochs. | Reading the library through once. |
| **Temperature sampling ($\alpha$ = 0.5)** | A mixing rule that gives smaller languages more weight than their raw share. | Inviting quieter voices to speak a bit more often. |
| **Repeat cap** | The maximum number of times a language's data may be reused (4×). | |
| **Decontamination** | Removing training documents that overlap with evaluation material. | Making sure the exam questions are not in the textbook. |
| **FIM (fill-in-the-middle)** | A data format that teaches completing a gap given text before and after it; rate 0 in Stage 1. | A cloze test. |
| **Loss / cross-entropy** | The penalty for assigning low probability to the actual next token, in nats per token; lower is better. | How surprised the model is by what really came next. |
| **Nat** | The unit of information using natural logarithms; 1 nat ≈ 1.44 bits. | |
| **Gradient** | The direction in which each parameter should move to reduce the loss. | Which way is downhill. |
| **Optimiser** | The rule that turns gradients into parameter updates. | The hiker's strategy for walking downhill. |
| **Learning rate** | The step size of updates. | Stride length. |
| **AdamW** | A standard optimiser that adapts the step size per parameter; used for the embedding, gains and $\lambda$. | A hiker who shortens strides on rough ground. |
| **Muon** | An optimiser for weight matrices that orthogonalises each update so it changes all directions in a balanced way. | Pushing a table evenly from every side instead of shoving one corner. |
| **Newton-Schulz iteration** | The fast numerical procedure Muon uses to orthogonalise updates; "Turbo-4" is a 4-step variant. | |
| **NorMuon** | A Muon variant that also normalises the update per neuron. | |
| **Momentum / Nesterov** | Averaging recent update directions; Nesterov looks one step ahead. | A rolling ball that keeps some speed. |
| **Weight decay** | A small constant pull of weights toward zero. | A gentle spring back to the centre. |
| **Gradient clipping** | Capping the size of a gradient step (norm 1.0). | A speed limit. |
| **Mu-centering** | Subtracting the average embedding row after each step. | Re-centring a map so its average point stays at the origin. |
| **Step / batch / gradient accumulation** | One optimiser update; the tokens used for it; summing several smaller batches before updating. | One stride; the ground surveyed before it; surveying in several glances. |
| **Schedule (WSD)** | Warmup-stable-decay: the learning rate ramps up, stays flat, then falls linearly to zero over the final 15 %. | Accelerate, cruise, brake. |
| **Warmup** | The initial ramp of the learning rate (500 steps locally). | Easing onto the motorway. |
| **Stable phase** | The flat learning-rate phase; the run is in it as of 2026-12-10. | Cruising. |
| **Decay phase** | The final linear fall of the learning rate; not yet started. | Braking smoothly into the station. |
| **bf16 / fp32** | 16-bit and 32-bit floating-point number formats. | Coarser and finer rulers. |
| **FP8 (OCP e4m3 / e5m2)** | 8-bit floating-point formats used for most matrix multiplications to save time and memory. | An even coarser ruler, good enough for rough cuts. |
| **Stochastic rounding (SR-bf16)** | Rounding up or down at random in proportion to the remainder, so small updates are not systematically lost. | Rounding change to the nearest coin by coin-flip so pennies are not always dropped. |
| **Autocast** | Running each operation in a lower precision where safe. | |
| **`torch.compile`** | PyTorch's compiler that fuses operations for speed. | |
| **DiLoCo** | Distributed low-communication training: workers take many local steps, then exchange and average their weight changes. | Two students revising separately and comparing notes every 50 pages. |
| **Coordinator / worker** | The two DiLoCo roles: the coordinator (NVIDIA GPU) also evaluates and saves; the worker (AMD GPU) only trains. | |
| **Pseudo-gradient / outer optimiser** | The weight change a worker made since the last sync, and the optimiser that applies the averaged change. | The summary of what each student learned, and the rule for merging the summaries. |
| **int4 codec** | Compressing exchanged weight changes to 4-bit numbers to save network bandwidth. | Sending a sketch instead of a photograph. |
| **HF Jobs** | Hugging Face's paid service for running jobs on rented GPUs. | |
| **HF Cloud Relay** | A chain of time-limited HF Jobs runs ("bursts") that continue the same training run from a remote checkpoint. | A relay race where each runner picks up the baton exactly where the last stopped. |
| **Burst** | One HF Jobs run of at most 348 minutes. | One leg of the relay. |
| **Run fingerprint** | A record of the run's key settings checked before resuming, so the wrong run is never continued. | Checking the baton's serial number. |
| **Budget cap** | The hard cumulative spending limit (USD 49.80) checked before each burst. | |
| **Hand-off** | The point (step 12,600, 2.224 B tokens) where training moved from the local GPUs to the cloud relay. | |
| **SFT / DPO / RFT** | Later post-training stages: supervised fine-tuning on examples, preference optimisation between better and worse answers, and fine-tuning on samples that passed execution checks. All planned, none executed. | Lessons with worked examples; being told which of two answers is better; practising only on exercises you got right. |
| **Stage gate** | A fixed set of benchmarks and a pass bar that a stage must meet before the next stage, and any cloud spend on it, starts (planned, approved 2026-12-12). It compares per-language val bpb and the benchmark total with the previous stage's gate. | An exam you must pass before the next course. |
| **Per-language val bpb** | Validation bits per byte reported for each programming language separately as well as overall, so a loss in one language is not hidden by a gain in another. | Marks per subject instead of one average. |

## Measurement

| Term | Meaning | Analogy |
|---|---|---|
| **Validation (held-out) set** | Data never used for training, scored to estimate generalisation. | An exam with unseen questions. |
| **val_loss** | Average cross-entropy on the validation set (nats per token). | |
| **Bits per byte (val_bpb)** | Validation loss converted to bits per UTF-8 byte of text, so it does not depend on the tokenizer. | The cost, in bits, of compressing each character of unseen code with the model. |
| **Perplexity** | $e^{\text{loss}}$: the effective number of equally likely choices the model is torn between. | |
| **Validation slice** | The particular validation subset scored; the local and cloud slices differ and are not comparable. | Two different exams. |
| **Evaluation noise** | Variation between successive evaluations that is not a change in quality. | Day-to-day variation in exam scores. |
| **Throughput (tokens/s)** | Training tokens processed per second. | Pages read per second. |
| **Snapshot** | The Neural Map's statistics extracted from one checkpoint's weights. | An X-ray taken at one point in time. |
| **Weight statistic** | A number computed from parameters alone, without running the model on input. | Measuring a muscle's size, not watching it lift. |
| **Activation** | The values produced inside the model when it processes an actual input; not measured by the viewers. | Watching the muscle lift. |
| **Frobenius / L2 norm ($\lVert\cdot\rVert$)** | The overall size of a vector or matrix (square root of the sum of squares). | Length. |
| **Energy** (Neural Map) | A neuron's size: the geometric mean of the norms of its gate row, up row and down column. | How big a worker's tools are. |
| **Plasticity / Δ** (Neural Map) | How much a neuron's or head's weights changed, relative to their size, since the snapshot's delta baseline (the snapshot that was newest when it was extracted, shown in the timeline bar). | How much a worker's tools were reshaped since the last inspection. |
| **Gate/up cosine** | How aligned a neuron's gate and up rows are (−1 to 1). | Whether the tap and the pipe point the same way. |
| **Effective rank (participation ratio)** | How many independent directions a weight matrix effectively uses, from 1 to its size (128 for a head slice). | How many of a choir's voices are actually audible. |
| **Composition score** | How strongly one head's output matrix lines up with the next layer's input matrix, from weights only. | How well two pipes' openings line up, without checking whether water flows. |
| **PCA basis** | The top directions of variation of the embedding table, used as fixed axes for plotting. | Choosing the best camera angle for a 3-D scatter. |
| **Dead / frozen neuron** | A neuron with near-zero size or near-zero change; none found as of 2026-12-10. | A worker who left, or who stopped adjusting their tools. |
| **Lens** (Neural Cathedral) | The quantity that colour encodes: plasticity, energy, gate/up cosine or layer depth. | A filter on a camera. |
| **Measured vs structural** (Neural Cathedral) | Measured shapes are driven by snapshot numbers; structural shapes only illustrate the architecture. | Data points vs a diagram's labels. |
