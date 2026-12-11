# The model and the brain

Both a brain and the Orrery language model are physical systems that process information through
interconnected structures, although their mechanisms differ substantially. A brain does it with cells,
electrical pulses and chemistry. `zero-core-1b-gqa` does it with 968,973,331 stored numbers, multiplied
together on GPUs.

This document lines the two up, one idea at a time, and for every comparison says **where in Orrery the
counterpart can be seen or measured**. The model facts come from [ARCHITECTURE.md](ARCHITECTURE.md),
[TRAINING.md](TRAINING.md) and [VIEWERS.md](VIEWERS.md); the biological numbers are rough estimates with
sources in [section 7](#7-sources-for-the-biological-numbers).

**Read this as an aid to intuition, not as a claim about the brain.** A language model is not a model of a
brain. It was not built from neuroscience, it is trained on source code, and the match to biology is
partial at best. Nothing in Orrery measures thoughts or feelings. Where a comparison is weak, the tables
say so in a column of its own.

Match ratings used below:

| Rating | Meaning |
|---|---|
| close | the two things play the same role and behave in a similar way |
| partial | the same role, but the mechanism differs in ways that matter |
| loose | a shared word or a shared idea, little else |
| none | no counterpart in Orrery |

No comparison in this document is rated close; the rating is listed so the scale is complete.

Related documents: [GLOSSARY.md](GLOSSARY.md) (terms) · [VIEWERS.md](VIEWERS.md) (the tools named below) ·
[EVALUATION.md](EVALUATION.md) (benchmarks).

---

## 1. One unit, side by side

The Neural Cathedral draws the 5,632 hidden units ("neurons") of every layer, 112,640 in all. A hidden unit
is defined by row *j* of the gate matrix, row *j* of the up matrix and column *j* of the down matrix
([ARCHITECTURE.md §3.7](ARCHITECTURE.md#37-swiglu-mlp-intermediate-size-5632)). The picture below pairs its
parts with the parts of a neuron. Ratings, from the first pairing down: synapses to weights partial (a synapse's sign is fixed by its cell and its strength also changes over milliseconds; a weight has neither property), cell body to dot product partial (dendrites add nonlinear processing of their own), axon to down column partial, and threshold to SiLU loose.

```mermaid
flowchart LR
    subgraph bio["A neuron (simplified)"]
        direction TB
        syn["Synapses: inputs of different strength"] --> soma["Cell body adds them up"]
        soma --> thr["Fires if a threshold is passed"]
        thr --> ax["Axon: output to other neurons"]
    end
    subgraph orr["One SwiGLU hidden unit"]
        direction TB
        w["Gate row and up row: 2,048 weights each"] --> dot["Dot product with the layer input"]
        dot --> sil["SiLU of gate, times up: a smooth gate, not a spike"]
        sil --> dn["Down column: 2,048 weights to the residual stream"]
    end
    syn -.->|"partial"| w
    soma -.->|"partial"| dot
    thr -.->|"loose"| sil
    ax -.->|"partial"| dn
```

Where to see it: the Neural Cathedral's neuron field (outer disc of every storey,
[VIEWERS.md §2.3](VIEWERS.md#23-visual-grammar)) draws one point per unit, sized and coloured by a
statistic of those three weight vectors ([§2.5](VIEWERS.md#25-what-the-numbers-mean)). In prompt mode the
same points show what the unit actually output for a prompt
([§2.10](VIEWERS.md#210-prompt-mode)).

---

## 2. Four biological processes

### 2.1 Electrical signalling

A neuron holds a voltage across its membrane. When enough input arrives, ion channels open, charged ions
move, and a brief all-or-none pulse (an action potential, or spike) travels along the axon. Information is
carried by whether and when spikes occur.

**In Orrery:** the nearest counterpart is the vector of numbers that each layer reads and writes, the
residual stream of 2,048 values per token. It is a continuous quantity, not a pulse train, and it has no
timing. You can see its real values for a prompt in prompt mode (Activations lens), and the central spine of
every storey stands for it as a structural drawing (a picture of the architecture, with no weight or activation data behind it; its photons follow live throughput).

### 2.2 Chemical signalling

At a synapse, a spike causes the release of a chemical (a neurotransmitter). It crosses a gap and changes
the electrical behaviour of the next cell. Other chemicals (neuromodulators) change how a whole region
responds.

**In Orrery:** the only counterpart is loose. Some learned numbers do not carry content but set how
strongly other signals are passed on: the gate half of every SwiGLU unit, the RMSNorm and QK-norm gains,
and the value-residual weight $\lambda$ of each layer. They are drawn as measured shapes: the norm rings,
the gate/up cosine lens and the magenta value-residual rails
([VIEWERS.md §2.3](VIEWERS.md#23-visual-grammar), [§2.4](VIEWERS.md#24-lenses)). There is no chemistry in
the model, and nothing in Orrery represents a molecule.

### 2.3 Neural plasticity

Repeated activity physically and chemically changes connections: synapses strengthen or weaken, new ones
form and unused ones go. This is thought to underlie learning and memory.

**In Orrery:** training changes the weights, and the Neural Cathedral measures how much.

- The **plasticity lens** colours each neuron and head by its relative weight change since the snapshot's
  delta baseline ([VIEWERS.md §2.4](VIEWERS.md#24-lenses)).
- The **Δ statistics** are defined in [§2.5](VIEWERS.md#25-what-the-numbers-mean): `delta` per neuron,
  `qd`/`od`/`kd`/`vd` per head, a per-layer mean and the circuit score change `ds`. The timeline bar names
  the baseline ("ΔW measured vs …"), and *Morph* plays the changes forward through the 29 snapshots (as of 2026-12-10).
- **Light Up Changes** flashes circuits when the timeline moves to a newer snapshot, from the change in
  circuit scores against the snapshot directly before it, and pulses on each new training step and each
  DiLoCo sync from live telemetry ([VIEWERS.md §2.13](VIEWERS.md#213-light-up-changes)). None of its lights
  is an activation.
- The first snapshot has no baseline, so its plasticity Δ is a proxy, not a weight change
  ([VIEWERS.md §2.5](VIEWERS.md#25-what-the-numbers-mean)).
- A measured result: at the latest snapshot, relative plasticity is similar in all layers (0.19 to 0.22),
  and 0 of 112,640 neurons are frozen
  ([TRAINING.md §8.1](TRAINING.md#81-no-sign-of-dead-or-frozen-units)).

The name is borrowed. In a brain the change is local and driven by the activity of the cells involved. Here
it is the result of one optimiser step computed from a loss on the whole network, so "plasticity" in the
viewer only means "relative weight change".

### 2.4 Emergent behaviour

Billions of interconnected neurons together produce perception, memory, planning and emotion. No single
cell does any of these.

**In Orrery:** a billion weights together produce next-token predictions that look like code. Two things
can be looked at:

- **Circuits.** The composition score measures how strongly one head's output matrix lines up with the next
  layer's input matrices, from weights alone; the strongest ones are drawn between storeys
  ([VIEWERS.md §2.5](VIEWERS.md#25-what-the-numbers-mean)). It is not a measurement of information flow.
- **Benchmarks.** [EVALUATION.md](EVALUATION.md) describes the frozen anchor and the code-execution suites,
  and the Neural Cathedral's *Benchmark* tab (in its Training signals panel) shows their receipts
  ([VIEWERS.md §2.11](VIEWERS.md#211-training-signal-overlays)).

How much has emerged so far is modest and measured only by the loss: held-out bits per byte fell from 4.92
to about 0.7 ([TRAINING.md §7.2](TRAINING.md#72-held-out-bits-per-byte)). Coding ability has not been
measured for this model, and in the 12 sample completions every algorithmic one was wrong
([TRAINING.md §9](TRAINING.md#9-qualitative-sample-behaviour)).

---

## 3. The comparison table

| Aspect | Brain | Orrery model | Where to see it in Orrery | How close | Where it breaks |
|---|---|---|---|---|---|
| Information carrier | Electrochemical signals: spikes, graded voltages, transmitter release | Numbers: bf16 activations, FP8 matrix products | Prompt mode, Activations lens: all 112,640 neuron outputs for a token ([§2.10](VIEWERS.md#210-prompt-mode)) | loose | Numbers are discrete values, with FP8 matrix products in training, and have no timing; the brain's signal depends on timing and chemistry |
| Connection strength | Synaptic efficacy | Weights | Energy lens (norm of each neuron's three vectors), head norms `qn`/`on`, the inspector ([§2.5](VIEWERS.md#25-what-the-numbers-mean)) | partial | A weight is one fixed signed number at inference; a synapse also changes over milliseconds to minutes, and has structure |
| Propagation | Neurons fire and pass signals on | Matrix multiplications, layer by layer | Prompt mode: Logit lens shows the best guess after every layer; the pulse wave up the storeys marks merges, not signal flow | partial | All 968,973,331 parameters are used for every token (dense), nothing is all-or-none, and layers run in strict order |
| Learning | Synaptic plasticity | Parameter optimisation (Muon and AdamW) | Plasticity lens and Δ statistics (Cathedral); Optimizer state tab (Cathedral); the loss curve (Command Center) | partial | Biological change is local and activity-driven; here it follows a global gradient (see section 4, learning signal) |
| Internal state | Neural and chemical activity | Activations, KV cache, optimiser state | Activations lens for one prompt; Optimizer state tab for the training state | partial | Activations vanish when the prompt ends; there is no chemical state and no mood-like background state |
| Substrate | Tissue | Electronic hardware | One card per GPU in the Command Center: utilisation, clock, VRAM, temperature, power ([§1.3](VIEWERS.md#13-panels)); the HF Cloud card | loose | Both are physical, but cells grow, repair and compute where they store; the model is a file that runs on any compatible hardware |

---

## 4. And more

### 4.1 Size and physics

| Aspect | Brain | Orrery model | Where to see it in Orrery | How close | Where it breaks |
|---|---|---|---|---|---|
| Scale | About 86 billion neurons; synapses of the order of 10^14 to 10^15 (estimates; see section 7) | 112,640 hidden units; 968,973,331 parameters | Command Center, Model architecture panel (parameter budget, [§1.3](VIEWERS.md#13-panels)); Neural Cathedral global anatomy | partial | The brain has roughly 10^5 to 10^6 times as many synapses as the model has parameters, and about 760,000 times as many neurons as the model has hidden units. A hidden unit has 3 × 2,048 = 6,144 weights; a neuron roughly 10^3 to 10^4 synapses (derived from the two estimates). Parameters and synapses are not equivalent units |
| Energy | About 20 W | One RTX 5070 Ti measured at a median 265.9 W in the training configuration; the RTX PRO 6000 Blackwell has a 600 W power limit (nvidia-smi `power.limit` on the ZeroGPU benchmark device); its draw was not measured | [SPEEDUP-AND-HF-PLAYBOOK.md](SPEEDUP-AND-HF-PLAYBOOK.md) (power column); per-GPU power on the Command Center cards | loose | About 13 times the brain's power for one local GPU, 30 times for that card's power limit, not its draw, but the GPU only learns code while the brain runs a whole body. The docs give no power figure for the AMD GPU and no wall-power figure for the run |
| Speed | Spikes last about 1 ms; conduction speeds from roughly 0.5 to 120 m/s | A forward pass is one fixed sequence of matrix multiplications; one local GPU is benchmarked at 14,317 tokens/s | Throughput panel; the status line in prompt mode (forward 0.10 s for 16 tokens on CPU, 1.9 s for 512) | loose | Both are fast in different ways: the brain is slow per step and massively parallel; the model's step is a fixed-order calculation. 14,317 tokens/s is about 70 µs per training token (derived), not a latency |
| Spikes vs continuous values | All-or-none spikes, timing matters | Continuous numbers; SiLU is smooth | Activations lens: warm for positive, blue for negative, sized by magnitude | none | The model has no spike timing and no rate code in time. Spiking networks exist, but this is not one |

### 4.2 Signalling

| Aspect | Brain | Orrery model | Where to see it in Orrery | How close | Where it breaks |
|---|---|---|---|---|---|
| Excitation and inhibition | In the adult brain, glutamate mostly excites and GABA mostly inhibits; a given neuron usually releases mainly one kind | Weights are positive or negative; the SiLU gate scales the up path and is slightly negative for negative input | Activations lens: warm (positive) and blue (negative) neurons; gold value-residual taps where $\lambda < 0$ ([§2.3](VIEWERS.md#23-visual-grammar)) | partial | In the model, one unit mixes positive and negative weights freely; no unit is "an inhibitory cell". In the upper layers $\lambda$ is negative: they subtract part of their own values |
| Neuromodulation | Dopamine, serotonin and acetylcholine shift the state of whole regions over seconds to hours | The learning-rate schedule (warmup, stable, decay) scales every update | Neural Cathedral Training signals panel, Schedule tab ([§2.11](VIEWERS.md#211-training-signal-overlays)); the warmup-stable-decay curve | loose | The schedule is fixed in advance and acts only during training. It does not react to events, and nothing modulates the model while it answers a prompt |
| Noise | Vesicle release and channel opening are probabilistic | Stochastic gradients (shuffled batches), stochastic rounding of bf16 weights, sampling temperature at generation, dropout is 0.0 | Loss and val_bpb chart with EMA ([§1.3](VIEWERS.md#13-panels)); evaluation-noise table in [TRAINING.md §6.4](TRAINING.md#64-noise) | loose | Biological noise is part of the signal path at run time. Here, noise enters in training and in sampling, and greedy decoding is deterministic |
| Sparsity | A small fraction of neurons fire at once (see Lennie 2003) | Dense: every parameter is used for every token; SiLU activations are rarely exactly zero | Activations lens shows the whole field for a token. `GET /api/prompt/acts` returns the `[20, 5632]` values if you want to count | loose | The repo reports no sparsity figure for this model. Mixture-of-experts would make a model sparse; it is off here ([ARCHITECTURE.md §5](ARCHITECTURE.md#5-deliberately-absent)) |

### 4.3 Memory and attention

| Aspect | Brain | Orrery model | Where to see it in Orrery | How close | Where it breaks |
|---|---|---|---|---|---|
| Long-term memory | Stored in synaptic strengths and structure | Stored in the weights | The weights are what every snapshot in the Neural Cathedral is made of | partial | The model's knowledge cannot be read off the weights, and the viewers do not claim to. Weight statistics are not what the model knows |
| Working memory | Persistent activity in neural circuits holds a few items for seconds | The context window: the KV cache holds the keys and values of earlier tokens (40 KiB per token, 80 MiB for 2,048 tokens) | Prompt mode: the token strip and the Attention lens show what each token reads; [ARCHITECTURE.md §3.2](ARCHITECTURE.md#32-grouped-query-attention-16-query-heads-4-kv-heads-d_h--128) | loose | The cache is an exact stored copy, not decaying activity. Training used 2,048 tokens; prompt mode takes at most 512. The brain's working memory is small, the cache is not |
| Attention | Selective attention: a limited resource, directed by goals, that boosts some inputs and suppresses others | 16 query heads per layer, each a weighted average over earlier tokens | Prompt mode, Attention lens: a 20 × 16 grid of head entropies and where the selected token reads | loose | Same word, different thing. A head is a learned lookup that every token performs in every layer, with no limited budget, no goal and no suppression of the rest |
| Recurrence | Cortex is heavily recurrent: activity feeds back within and between regions | Feed-forward per token: 20 blocks in order, `num_recursions = 1`; the only loop is outside, in generation, where each new token is fed back in | Architecture panel and diagram ([§1.3](VIEWERS.md#13-panels)); Logit lens, one row per layer | loose | There is no feedback inside a forward pass. The autoregressive loop feeds back one chosen token, not activity |

### 4.4 Learning and development

| Aspect | Brain | Orrery model | Where to see it in Orrery | How close | Where it breaks |
|---|---|---|---|---|---|
| Learning signal | Local plasticity (for example Hebbian change, long-term potentiation) shaped by neuromodulators; how the brain assigns credit for errors is an open question | One global signal: the loss gradient is backpropagated through all 20 layers, then Muon or AdamW apply it | Command Center loss curve; Cathedral Optimizer state tab (momentum norms, NorMuon row gains); Plasticity lens for the result | loose | Backpropagation needs exact error information sent backwards through the same weights, which is not known to happen in cortex. Orrery's plasticity lens shows the outcome, not a local rule |
| Lifelong learning vs train-then-freeze | Learns continuously, with new experience | Weights change only during training; at inference they are frozen and only the context adapts | Timeline of 29 snapshots (as of 2026-12-10); the hand-off from local to cloud training ([TRAINING.md §5](TRAINING.md#5-hf-cloud-relay)) | partial | The model cannot learn from a conversation unless it is trained again. The brain does not usually forget everything it learned when a new thing is learned; models can lose much of it ("catastrophic forgetting"), and this run has not measured it |
| Development | Critical periods: windows in which experience shapes circuits especially strongly | Warmup (500 local steps), a long stable phase, a final 15 % linear decay; later Stage 2 data on longer files and instructions (planned) | Cathedral Schedule tab; Command Center token budget with the 12.75 B pre-decay milestone ([§1.3](VIEWERS.md#13-panels)); [TRAINING.md §3.1](TRAINING.md#31-learning-rate-schedule-wsd) | loose | The schedule is chosen by engineers, and data order is a design choice. Nothing in the model closes a window by itself. Stage 2 is planned, not executed ([TRAINING.md §11](TRAINING.md#11-after-stage-1-planned-not-executed)) |
| Sleep and consolidation | A hypothesis in neuroscience: offline replay moves recent memories into more stable form | DiLoCo: every 50 coordinator steps the two workers' weight changes are merged by an outer optimiser | The pulse wave up the storeys on each merge; the Throughput panel per sync round ([TRAINING.md §4](TRAINING.md#4-local-phase-two-gpu-asynchronous-diloco)) | loose | This is the weakest analogy here. DiLoCo merges two workers' updates to save network traffic; it replays nothing and has no "awake" model. It is used to compare notes, not to consolidate |

### 4.5 Structure and capacity

| Aspect | Brain | Orrery model | Where to see it in Orrery | How close | Where it breaks |
|---|---|---|---|---|---|
| Synaptic pruning | Many synapses are removed during development | Weight decay (0.05 on the Muon matrices) pulls weights gently toward zero; no weight is removed | Energy lens; per-layer energy histograms; the dead and frozen counts (0 and 0 of 112,640) | loose | Decay shrinks and never deletes. The viewer's top-K circuit retention (3 strongest sources per destination head) is a display choice made to keep snapshots small. It is not pruning, and the model is not changed by it |
| Unused capacity | Silent synapses and inactive cells that can be recruited | The token embedding rows for ids never seen in training; dead or frozen neurons (none found) | The pink and amber rings on the embedding base, the under-trained token list in the Cathedral's Training signals panel ([§2.11](VIEWERS.md#211-training-signal-overlays)) | partial | Never-seen ids are unused capacity by construction, not by decay. The FIM ids 10-12 show as never trained because this run has `fim_rate` 0.0. The chat, tool, think and reserved ids never occur in Stage 1 data (below) |
| Redundancy and damage tolerance | Function often survives the loss of some cells, and recovers | Not measured | Gate·Up cosine lens ([§2.4](VIEWERS.md#24-lenses)) | none | Nothing in Orrery compares neurons with one another. The gate/up cosine lens shows only that each neuron's gate and up rows are not copies of each other (\|mean cos\| ≤ 0.006 in every layer, [TRAINING.md §8.1](TRAINING.md#81-no-sign-of-dead-or-frozen-units)). No Orrery tool removes parts of the model and measures what is left. The model does tolerate 4-bit quantised weight changes between DiLoCo workers and FP8 matmuls, which is numerical tolerance, not damage tolerance |

**Why the FIM and control tokens show as never trained.** The tokenizer has 40 special ids. Pre-training
shards contain only ids 2 and 15 below 40 ([TRAINING.md §1.3](TRAINING.md#13-tokenizer-tok32k_ml_v2)). The
fill-in-the-middle sentinels (ids 10 to 12) are inserted by the data loader only when a FIM rate above 0 is
set; `<|fim_pad|>` (13) is not. The run records `run_config.data_order.fim_rate` as 0.0 in `run.json`. As of
2026-12-10, 11 of the 12 run records carry the key and all 11 read 0.0 (read only; the records are in the
local run directory, not in this repository). So these rows never received a training signal, and the
under-trained token scan, which counts ids with a zero count in the shard token histogram, flags them. When
`fim_rate` is above 0 the scan treats the FIM ids 10 to 12 as trained (`fim_ids_treated_as_trained` in the
overlay sidecar), which is not the case for this run; id 13 stays flagged either way. The chat, tool, think
and reserved ids never occur in Stage 1 data. The planned Stage 2 re-initialises rows 4, 5, 14 and 16 to 21.

---

## 5. What the viewer shows and does not show

**It shows**

- **Weights and weight changes, measured.** The Neural Cathedral computes statistics from a checkpoint's
  weights (norms, effective rank, cosines, composition scores) and the relative change since a named
  baseline snapshot ([VIEWERS.md §2](VIEWERS.md#2-neural-cathedral-8789)). Each element is tagged
  *measured* or *structural* in the page.
- **Live training telemetry.** The Command Center and the Cathedral's live feed show step, loss, gradient
  norm, throughput and GPU state from the run's logs ([§1.3](VIEWERS.md#13-panels)). This tells you
  that training moved, not which circuits did.
- **Real activations for a prompt, in prompt mode only.** Prompt mode is off until opened. It runs the text
  you type through one checkpoint on the server's CPU and draws three measured things: the SwiGLU activation
  `silu(gate(x)) · up(x)` of all 112,640 neurons, the entropy of each head's attention from the selected
  token, and a logit lens giving the five most likely next tokens after every layer
  ([§2.10](VIEWERS.md#210-prompt-mode)). Limits: at most 512 tokens, and one run held on the server. The
  positions of the neurons, the head sizes and the KV diamonds are still weight statistics and are labelled
  as such. It shows what the model computed for that text, not what it "meant".

**It does not show**

- Thoughts, intentions or feelings, because the model has none that Orrery can measure.
- Anything chemical. No quantity in the model corresponds to a molecule, a hormone or a concentration.
- Which circuits "do" which task. Weight statistics cannot say, and TRAINING.md says so about the narrowing
  query heads ([TRAINING.md §8.2](TRAINING.md#82-trend-1-query-head-effective-rank-is-narrowing-in-l11-l14)).
  Prompt mode shows one prompt, not a verified explanation.
- A brain. Nothing here is calibrated against neural recordings.

---

## 6. The hard problem

Suppose a complete mechanistic map existed, for a brain or for this model: every connection, every value,
every change. It would still leave open why any such process should feel like something, and whether it
does. That is the hard problem of consciousness, and neither the biology nor Orrery settles it. Orrery is a
view of a physical substrate (stored numbers, their changes and, for one prompt, the values they produce),
and it makes no claim about experience.

---

## 7. Sources for the biological numbers

These are estimates and are given as such. Other biological statements in this document (for example
about neurotransmitters, development or sleep) are textbook-level summaries without a citation.

| Quantity | Estimate used | Source |
|---|---|---|
| Neurons in the human brain | About 86 billion | Azevedo et al. 2009, *J. Comp. Neurol.* 513:532 |
| Synapses | Of the order of 10^14 to 10^15 | An order-of-magnitude estimate, not a measured count. Support for the low end: Pakkenberg et al. 2003 (about 1.5 × 10^14 neocortical synapses) |
| Share of body energy | Roughly 20 % of the body's resting oxygen and energy use | Raichle & Gusnard 2002, *PNAS* 99:10237 |
| Power | About 20 W | Derived: about 20 % of a resting metabolic rate near 100 W |
| Long-term potentiation | Activity-dependent strengthening of synapses | Bliss & Lømo 1973, *J. Physiol.* 232:331 |
| Sparse firing | A small share of neurons active at once | Lennie 2003, *Curr. Biol.* 13:493 |

The spike duration (about 1 ms) and conduction speeds (about 0.5 to 120 m/s) are rough textbook ranges,
given without a citation. The ratios in section 4.1 are derived from the estimates above and the model
figures in [ARCHITECTURE.md](ARCHITECTURE.md); they carry the same uncertainty.
