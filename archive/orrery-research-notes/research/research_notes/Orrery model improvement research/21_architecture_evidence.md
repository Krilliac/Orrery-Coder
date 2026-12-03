# Architecture evidence for small decoder-only LMs (2025-2026), judged against Orrery's choices

Method note: findings come from web-search result summaries and one full fetch (the Engram paper, first ~100k of 153k characters read). Most items were not verified against the full papers; the "Gaps" sections say where. Scale is given wherever the sources gave it. "Authors' claim" means no independent replication was found.

## 1. Attention and hybrids (GQA vs MLA, linear-attention hybrids, ratios, short context)

### Takeaway
Hybrids (Gated DeltaNet/KDA + periodic full attention, 3:1 to 6:1) are reported to match or beat full attention at 1B-48B scale and 1T+ tokens, but the evidence for quality wins at 512-2048 context and about 10M tokens is thin. MiniMax and independent commentary report that hybrids fail to show gains and lose on multi-hop/reasoning, so Orrery's "full attention won at 10M tokens" is plausible and not contradicted by anything found. GQA is well supported at small scale. MLA is theoretically at least as expressive at equal KV cache, but there is no clean small-scale from-scratch GQA-vs-MLA comparison.

### Cited Findings
- SmolLM3 (3B) uses GQA with 4 groups; ablations on a 3B model with 100B FineWeb-Edu tokens found GQA matched MHA, with a much smaller KV cache. One reading note says the ablation model was actually a 1B Llama-3.2-style model on 45B tokens; the sources disagree on scale. GQA ratios 2/4/8 performed comparably to MHA (secondary reading note). — [SmolLM3 blog](https://www.huggingface.co/blog/smollm3); [reading note](https://jianyuh.github.io/training/2025/11/29/Smol-Train.html)
- SmolLM3 drops RoPE in every 4th layer (NoPE hybrid) and uses intra-document masking, reported to stabilise training without hurting performance. — [SmolLM3 blog](https://www.huggingface.co/blog/smollm3)
- Kimi Linear (Moonshot, 1.4T tokens) uses a 3:1 KDA (gated-delta-style, finer-grained gating) to MLA hybrid. The authors report it beats full MLA under the same recipe, with up to 75% less KV cache and up to 6x decode throughput at 1M context. A secondary blog quotes the ratio ablation as 3:1 val PPL 5.65 vs pure full attention 5.77 (1:1 5.66); this table was not checked against the paper. The ablation also credited a sigmoid output gate and short convolutions. — [arXiv 2510.26692](https://arxiv.org/abs/2510.26692); [Medium summary](https://medium.com/@cenghanbayram35/kimi-linear-a-revolutionary-attention-mechanism-for-ai-models-03f4de12047c); [Moonlight review](https://www.themoonlight.io/en/review/kimi-linear-an-expressive-efficient-attention-architecture)
- MiniMax M2 went back to full attention after M1's Lightning-attention hybrid. Their stated reasons: small experiments showed hybrids on par with full attention on standard leaderboards, but gaps appear on multi-hop and long reasoning that common benchmarks do not expose; linear attention is more sensitive to numerical precision (low-precision KV/state); and infrastructure is less mature. They say GDN and Mamba-2 variants were also tested and still trailed. Their sliding-window hybrid ablation also led them to keep full attention in all layers. — [MiniMax HF blog](https://huggingface.co/blog/MiniMax-AI/why-did-m2-end-up-as-a-full-attention-model)
- Counterpoint: Songlin Yang is reported to say MiniMax's tests were flawed and underrated linear attention; Kaitchup argues Kimi Linear's "beats full attention" claim is overstated and that its report rediscovers MiniMax's issues. — [Kaitchup](https://kaitchup.substack.com/p/minimax-m2-and-kimi-linear-why-full)
- A study of linear-attention hybrids reports language-modelling quality is stable across linear:full ratios while recall improves with more full-attention layers, especially below 3:1; it recommends HGRN-2 or Gated DeltaNet at 3:1 to 6:1 for Transformer-level recall. Another paper reports matching a 3:1 hybrid at 7:1 with head selection. — [arXiv 2507.06457](https://arxiv.org/html/2507.06457v1) (attribution from search snippet; exact scale not seen)
- Falcon-H1 is a parallel hybrid (attention and Mamba-2 heads in each block). One third-party layer ablation reports removing the SSM path raises perplexity 53x vs 3.2x for removing attention, i.e. the SSM path carries most of the load in that model. — [arXiv 2603.22473](https://arxiv.org/pdf/2603.22473) (single third-party paper)
- MLA vs GQA: TransMLA argues (theory) GQA is expressible as MLA at equal KV cost but not vice versa; its experiments are conversions of pretrained GQA models, not from-scratch. A small-model study (Mehta et al.) found MLA+RoPE with half-rank latent gave 45% KV reduction at comparable perplexity to MHA, and MLA without positional encoding lost 3-5%. GTA/GLA paper at 1.47B: GQA PPL 10.20 vs GTA 10.12; MLA 10.25 vs GLA 10.21 (authors' own variants; KV budgets not confirmed matched). — [TransMLA](https://arxiv.org/html/2502.07864v2); [search result set](https://www.arxiv.org/pdf/2506.09342); [GTA/GLA](https://arxiv.org/html/2505.21487v1)
- Nemotron-H: no usable result retrieved.

### Inferences
- Orrery's A/B (full attention wins at 10M tokens) is consistent with MiniMax's own observation that benefits of hybrids show up in long-context recall, decode cost and KV memory, not in short-context loss. All headline hybrid wins above are at 1T+ tokens and long context. Keep full attention as default at 512-2048 context; make the hybrid a long-context option (e.g. 3:1 to 6:1, Gated DeltaNet layers interleaved, and a gate on the full-attention layers).
- At 512-2048 context, MLA's main benefit (KV compression) is small. GQA is the low-risk choice for a ~100M-10B single-GPU model.
- A reasonable cheap addition is NoPE in every 4th layer (SmolLM3) if long-context extension is planned.

### Gaps
- No from-scratch, KV-matched, small-scale (under 1B) GQA vs MLA comparison found.
- Nemotron-H and Jamba ratio evidence not retrieved. Qwen3-Next ratio and small-scale ablations not retrieved.
- No direct measurement of hybrids at 512-2048 context with under 1B tokens.
- Kimi Linear ablation numbers are from a secondary blog and unverified.

## 2. Normalisation and stability (QK-norm, softcap vs z-loss, gated attention, value residual, nGPT)

### Takeaway
Gated attention (sigmoid gate after SDPA) has the strongest recent evidence: gains, larger tolerable LR, fewer attention sinks, and adopted in Qwen3-Next and Kimi Linear. Logit soft-capping is a legitimate alternative to z-loss; the best-supported claim is that z-loss alone only partly fixes logit drift. Orrery's cap of 30 is a common choice; the speedrun community moved to 15.

### Cited Findings
- Qiu et al. (Qwen, NeurIPS 2025 oral): a head-specific sigmoid gate after SDPA consistently improves performance; they tested 30 variants of 15B MoE and 1.7B dense models on 3.5T tokens. Attention to the first token fell from an average 46.7% to 4.8%; it also improved stability, tolerated larger learning rates, and improved scaling. Attributed to added non-linearity on the low-rank value path and query-dependent sparsity. Used in Qwen3-Next. — [NeurIPS page](https://neurips.cc/virtual/2025/poster/120216); [arXiv 2505.06708](https://arxiv.org/abs/2505.06708v1)
- Kimi Linear's ablation also credits a sigmoid output gate (secondary source above).
- Output-logit divergence appears late in training at large learning rates. The 2023 proxy study found z-loss (coefficient ~1e-4) fixes it. A 2026 paper argues z-loss blocks positive divergence of a logit but not negative drift, and that its mu-centering/mu-loss methods beat z-loss and are roughly on par with soft-capping, with or without tied embeddings (authors' claim, not replicated). — [arXiv 2309.14322](https://arxiv.org/pdf/2309.14322); [arXiv 2601.02031](https://arxiv.org/pdf/2601.02031v2)
- A Marin 1.4B run found z-loss made no measurable change in loss or evals but increased lm_head norm. A 2B report (PCMind) used soft-capping at a fixed threshold (30 or 50) to keep FP16 in range. — [W&B Marin](https://wandb.ai/marin-community/marin/reports/ZLoss-vs-Not-1-4B--VmlldzoxMjEzMzA1NA); [arXiv 2512.07612](https://arxiv.org/pdf/2512.07612)
- modded-nanogpt (small GPT-2-scale speedrun): ReLU^2 + QK-norm + zero-init projections in record 5; tanh logit softcap (from Gemma 2), value/embedding skip connections in record 9; value embeddings in record 14, later refined; softcap lowered from 30 to 15 in record 18. A ReLU^2 replacement (xIELU) ran slower due to kernel cost. These are speed-to-fixed-loss results at ~124M scale on short budgets, not scaling evidence. — [modded-nanogpt](https://github.com/kellerjordan/modded-nanogpt); [May 2026 blog](https://djdumpling.github.io/2026/05/27/modded-nanoGPT-WR.html)
- SmolLM3 removes weight decay on embeddings (following OLMo 2) for stability. — [SmolLM3 blog](https://www.huggingface.co/blog/smollm3)

### Inferences
- Orrery already has QK-RMSNorm + softcap; the missing, best-evidenced cheap addition is a sigmoid output gate on full-attention layers (also covers the Gated DeltaNet output-gate convention).
- Softcap interacts with fused linear cross-entropy: the cap must be applied inside the fused kernel's chunk loop, and the backward must include the tanh derivative. Not sourced; implementation caution to verify.
- Softcap of 30 vs 15: only the speedrun evidence exists, at a different scale; worth a quick A/B.

### Gaps
- No evidence retrieved on sandwich/peri-norm, nGPT, value residual learning (outside the speedrun's value embeddings), or attention sinks as learned parameters.
- No head-to-head softcap vs z-loss at under 1B.

## 3. MoE at small scale (upcycling, FlexOlmo, fine-grained/shared experts, balancing)

### Takeaway
Upcycling beats from-scratch MoE only below a data/compute threshold; from-scratch wins beyond it (OLMoE and a scaling-law study). FlexOlmo's router is built from per-expert router embeddings (initialised from domain embeddings), not jointly learned; its known weakness is that experts are never compared directly during training.

### Cited Findings
- FlexOlmo (AllenAI, arXiv 2507.07024): each expert is trained separately on closed data against a frozen public model; each expert gets a router embedding initialised by averaging off-the-shelf-embedder embeddings of its data; the public embedding stays frozen while each expert's embedding is fine-tuned with its expert; at merge, embeddings are concatenated into one router matrix, so experts can be added or removed by adding or removing a row. A bias term is added so experts can compete with one another at merge time. Limitation: training only teaches pairwise routing (expert vs public model), potentially limiting generalisation. Reported 41% improvement over the public model and 10.1% over model soup/ensembling across 31 tasks (authors' claim). — [arXiv 2507.07024](https://arxiv.org/html/2507.07024v4)
- OLMoE: found shared experts ineffective and sparse upcycling of limited benefit unless the compute budget is small; uses 64 small experts, 8 active, dropless token-choice routing. — [OLMoE](https://arxiv.org/html/2409.02060v2)
- Scaling laws for upcycling: beyond a data threshold, from-scratch MoE becomes more efficient; below it, upcycling wins. NVIDIA study: upcycling beats continued dense training at billion-parameter scale, with a "virtual group" init to support fine-grained MoE. — [arXiv 2502.03009](https://arxiv.org/html/2502.03009v2); [arXiv 2410.07524](https://arxiv.org/html/2410.07524v2)
- DeepSeek-style shared experts are contested by OLMoE's result. Engram's MoE baseline uses 72 routed + 2 shared experts, top-6. — [Engram paper](https://arxiv.org/html/2601.07372v1)

### Inferences
- Orrery's frozen-dense-core, zero-init down_proj expert recipe matches FlexOlmo's logic (an expert initially outputs zero, so the merged model starts from the dense core). The expected weakness is cross-expert routing calibration; worth testing the bias term and a short joint router-only finetune on mixed data (not in FlexOlmo as retrieved).
- For a one-GPU model under ~1B active parameters, the benefit of MoE is mostly in total parameters and knowledge capacity; memory footprint rises and small-batch decode becomes bandwidth-bound. No source retrieved measures this.

### Gaps
- Aux-loss-free load balancing (DeepSeek-V3): no ablation retrieved. Branch-Train-MiX and original sparse-upcycling (Komatsuzaki) numbers not retrieved. No source on MoE payoff below 1B active on a single GPU.

## 4. Memory layers (Engram, Meta memory layers, product-key, UltraMem, n-gram embeddings)

### Takeaway
Engram is real: DeepSeek-AI, "Conditional Memory via Scalable Lookup" (arXiv 2601.07372, 12 Jan 2026). It is a hashed n-gram embedding lookup with gating, reported to beat iso-parameter, iso-FLOP MoE at 27B, with host-memory offload costing under 3% throughput. The "~75% MoE / ~25% Engram" split is the paper's measured U-shaped optimum at ~3B-class budgets. Evidence at 100M-1B scale is limited to the over-tokenized/n-gram embedding literature.

### Cited Findings
- Architecture: suffix n-grams up to order 3 (27B model), 8 hash heads per order, embedding dim 1280, inserted at layers 2 and 15 of a 30-layer model (hidden 2560, MLA, 128k vocab); tokenizer compression reduces effective vocab by 23%; sigmoid context-aware gate (normalised hidden state vs memory key); short depthwise causal conv (kernel 4); multi-branch variant shares one table and one value projection. — [Engram paper](https://arxiv.org/html/2601.07372v1)
- Allocation law: at 2e20 and 6e20 FLOPs, optimum is ~20-25% of sparse parameters in Engram (MoE share ~75-80%). At 6e20, val loss 1.7248 (pure MoE) to 1.7109. Engram matches pure MoE at MoE share ~40%. Engram-27B uses 74.3% MoE. Only two compute budgets tested. — same
- Main results (262B tokens, 3.8B activated parameters): Engram-27B vs MoE-27B: MMLU 57.4 to 60.4, BBH 50.9 to 55.9, ARC-C 70.1 to 73.8, HumanEval 37.8 to 40.8, GSM8K 58.4 to 60.6, MATH 28.3 to 30.7; Pile loss 1.960 to 1.950. (The abstract's MMLU +3.4 does not match the table's +3.0.) — same
- Scaling in slots: with a ~3B MoE (568M activated) and 100B tokens, loss falls log-linearly in slot count from 2.58e5 to 1e7 slots (up to ~13B added parameters). — same
- Ablations (3B MoE, 1.6B Engram): layer 2 is the best single insertion point, deeper degrades; removing multi-branch fusion, gating or tokenizer compression hurts most; removing the conv costs little; adding 4-grams was slightly worse at that budget. — same
- Long context (32k): at iso-loss, Multi-Query NIAH 97.0 vs 84.2, Variable Tracking 87.2 vs 77.0. — same
- Serving: a 100B table offloaded to host DRAM cost ~1.9% (4B dense: 9,031 to 8,858 tok/s) to ~2.8% (8B dense) throughput; authors call it conservative since it ignores Zipfian caching. Lookups are deterministic so they can be prefetched. — same
- Failure modes noted: Engram-40B did not beat 27B everywhere (authors say under-training); suppressing Engram drops factual tasks to 29-44% of original performance (model leans on it for facts); early injection has less context for gating. — same
- The vLLM docs list Engram support with CPU offload on by default for checkpoints that declare Engram layers. — [vLLM docs](https://docs.vllm.ai/en/latest/features/engram/)
- Over-Tokenized Transformer (ICML 2025): input-vocabulary scaling with hierarchical n-gram input embeddings gives log-linear loss improvements; a 128x larger input vocab lets a 400M model match the training loss of a 1B baseline with near-zero added compute. Large output vocabularies, by contrast, cost small models extra training compute. — [arXiv 2501.16975](https://arxiv.org/html/2501.16975v2)
- Meta "Memory Layers at Scale" (ICML 2025): trainable key-value lookup layers; scaling to 128B memory parameters and 1T tokens against base models up to 8B; the paper says memory-augmented models outperform dense models with more than 2x the compute and MoE at matched compute and parameters, strongest on factual tasks. A 1.3B base was used in the memory-size sweep. — [arXiv 2412.09764](https://arxiv.org/abs/2412.09764)

### Inferences
- Orrery's design (hashed n-gram table in host RAM, 75/25 split) follows Engram. Caveats: the 75/25 ratio was measured with 2 budgets at ~3B-class backbones; the best insertion is early (layer 2), so the host-to-GPU fetch must complete within the first layer or two, which relies on prefetch since indices depend only on token IDs.
- The over-tokenized result is the only evidence near 400M scale; it suggests table capacity gains should show at Orrery's size, mostly on knowledge tasks, not reasoning. At 10M-token A/B scale a hashed table is likely undertrained (rare n-grams need many tokens); expect little signal in short runs.
- The gate, tokenizer compression and multi-branch fusion are the load-bearing parts per the ablation; the conv is optional. Check Orrery includes these.

### Gaps
- Final ~53k characters of the Engram paper (possibly extra ablations, appendix) not read. No independent replication of Engram found. Product-key memory and UltraMem not retrieved. No data on Engram below ~3B backbone with small token counts. Collision behaviour at small table sizes not found.

## 5. Looped / recursive transformers

### Takeaway
Orrery's result (4-pass weight-tied recursion losing by over 1 nat at equal clock) is consistent with the literature: compute-matched comparisons at single budgets usually show looped models trailing non-looped on loss and on parametric knowledge, with benefit confined to reasoning/manipulation tasks.

### Cited Findings
- Iso-depth scaling laws (2026): each extra recurrence is worth phi = 0.46 of a unique-parameter layer (phi=1 would be no sharing cost). A 410M model looped 4x behaves like ~580M non-looped but costs about as much to train as a 1B model. Looped variants prefer wider models with fewer tokens. Related-work text says compute-matched single-budget comparisons show looped models trailing on validation loss and parametric knowledge while closing the gap on reasoning. — [arXiv 2604.21106](https://arxiv.org/html/2604.21106v2)
- Ouro (1.4B, 2.6B) claims to match larger non-recurrent models, but its authors say recurrence does not raise knowledge storage (~2 bits/parameter either way); it helps knowledge manipulation. — [arXiv 2510.25741](https://arxiv.org/html/2510.25741v2)
- A single-source paper (dated Oct 2026) reports a Huginn-style design (prelude, recurrent block, coda, input reinjection) beating Ouro on all ten benchmarks at 730M/336B tokens; unverified. — [alphaxiv 2610.23036](https://alphaxiv.org/abs/2610.23036)
- Mixture-of-Recursions (135M-1.7B): authors claim a new Pareto frontier at equal compute via per-token recursion depth routing, with higher throughput; layer-specific LoRA gave no substantial gain when pretraining relaxed models from scratch. Relaxed Recursive Transformers: conversion of pretrained models (Recursive Gemma 1B beats similar-size vanilla models). Authors' claims; no independent replication found. — [MoR](https://arxiv.org/pdf/2507.10524v3); [Relaxed Recursive](https://arxiv.org/html/2410.20672v2)

### Inferences
- A loss gap of over 1 nat at equal clock is larger than the iso-depth study would predict from sharing cost alone, and so likely includes overhead (e.g. 4x wall-clock per token cost with no extra data efficiency, or training instability, no input reinjection). Worth checking whether the comparison was at equal tokens or equal clock, and whether a prelude/coda split with reinjection was used.
- Looping is better aimed at reasoning-heavy tasks and inference-time depth, not at a knowledge/loss-driven objective.

### Gaps
- No source on equal-clock results specifically at 100M scale. Orrery's 1-nat figure is not directly comparable to any retrieved number.

## 6. Multi-token prediction (MTP)

### Takeaway
MTP is scale-dependent: it hurt small models in the original paper and in later small-scale studies, and helps mainly at large scale or via curriculum. Its value for self-speculative decoding is separate from NTP quality.

### Cited Findings
- Gloeckle et al. (2024), 300M-13B on code: MTP models are worse than baseline at small sizes and better at scale. — [arXiv 2404.19737](https://arxiv.org/pdf/2404.19737)
- BabyLM study (1M-1B non-embedding parameters, children's stories): 2-token loss improves induction formation up to ~30M non-embedding parameters, advantage gone by 100M+, and MTP hurt on that benchmark. — [ACL Anthology 2025.babylm-main.41](https://aclanthology.org/2025.babylm-main.41)
- Aynetdinov & Akbik: small models (under 1B, 10M words) benefit when heads are added by a forward curriculum (k=1 first); the reverse curriculum gives better NTP but no self-speculative benefit. — [arXiv 2505.22757](https://arxiv.org/html/2505.22757v1)
- KORMo (1B, 60B English web tokens): NTP beat MTP by about 2 points (43.38 vs 41.35 average); single run. — [arXiv 2510.09426](https://arxiv.org/pdf/2510.09426)

### Inferences
- For Orrery at 100M-1B, MTP as a training objective is likely neutral-to-negative; if used, use a curriculum and a light auxiliary weight. Its best case is training MTP heads purely for speculative decoding (a post-hoc or low-weight auxiliary head), which none of these sources measured directly at this scale.

### Gaps
- No small-scale measurement of draft acceptance rates for DeepSeek-V3-style MTP modules.

## 7. Ternary / low-bit

### Takeaway
BitNet b1.58 2B4T (4T tokens) is reported comparable to similar-size full-precision models with much lower memory and energy, but only with a dedicated kernel, and it is a single model size.

### Cited Findings
- BitNet b1.58 2B4T: native ternary model trained from scratch on 4T tokens, then SFT and DPO; authors report comparable results to open full-precision models of similar size (best on several benchmarks, slightly behind on others), lower non-embedding memory and estimated decode energy. The HF card warns that running through transformers gives speed and energy comparable to or worse than full precision; gains need bitnet.cpp. — [arXiv 2504.12285](https://arxiv.org/html/2504.12285v1); [HF model card](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T)

### Inferences
- A 4T-token budget (about 2000 tokens per parameter) is far above Orrery's small-token regime; ternary quality loss at small token counts is not covered here. Treat as a post-training or deployment target for a later model, not a training change for the A/B regime.

### Gaps
- Bonsai/PrismML ternary: no source retrieved. No multi-size ternary scaling data, and no ternary results at small token counts.

## 8. Other small-model design points (embeddings, general ablations)

### Takeaway
Tied vs untied embeddings is a capacity-per-parameter trade-off at small scale; HF's playbook leaned toward tied for tiny models.

### Cited Findings
- Tied embeddings saved ~17% of parameters in a 1.5B ablation model (SmolLM-type); one reading note says adding depth gave more benefit than spending the same parameters on untied embeddings. — [reading note](https://jianyuh.github.io/training/2025/11/29/Smol-Train.html)
- The ablation and debugging program for SmolLM3 reportedly cost 161,280 GPU-hours, over half the final run's cost (secondary summary). — [Neuron summary](https://www.theneuron.ai/explainer-articles/hugging-faces-new-playbook-reveals-the-messy-bug-filled-secrets-to-training-world-class-llms)

### Inferences
- Orrery's untied embeddings cost real parameters at ~100M-500M scale (vocab times width can be a large share of the total); an A/B of tied vs untied at fixed total parameters is worth running. Note that tying interacts with logit softcap and with Engram's embedding size.

### Gaps
- Sliding-window + global (Gemma 3 5:1): no evidence retrieved, though MiniMax reports its own sliding-window hybrid ablation led to keeping full attention. Sebastian Raschka's architecture gallery and the Smol Training Playbook primary text were not read directly.
