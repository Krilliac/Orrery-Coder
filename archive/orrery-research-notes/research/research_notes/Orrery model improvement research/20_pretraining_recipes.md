# Pretraining recipes for small language models (~150M-1.5B) on a single 16 GB GPU

Scope note: ~10 searches and ~14 fetches were used. Several primary sources (SmolLM2 PDF, MobileLLM PDF) were only readable through arXiv HTML pages, which a small summarizer model processed. Numbers marked (summarizer) come from that lossy route and should be re-checked against the paper tables before being relied on. Items from 2026 were not found; no 2026 small-model recipe entries other than the ICLR 2026 listing of MobileLLM-R1 (arXiv 2509.24945) were located.

## Q1. Data: sources, mixtures, curricula, annealing

### Takeaway
Every well-documented small-model recipe uses mostly FineWeb-Edu and/or DCLM for web text, plus code (StarCoder, then Stack-Edu) and math (OpenWebMath, InfiWebMath, FineMath), with the math/code share raised and web share cut in late stages (mid-training / annealing). SmolLM2's own small models (135M, 360M) were trained single-stage on uniformly higher-quality data rather than the 4-stage curriculum of the 1.7B.

### Cited Findings
- SmolLM2-1.7B: ~11T tokens, multi-stage; FineMath, Stack-Edu and SmolTalk were built because existing sets were too small or low-quality; mixing rates were adjusted between stages based on the previous stage's performance. — [SmolLM2 arXiv abstract](https://arxiv.org/abs/2502.02737)
- SmolLM2-1.7B stage mixtures (summarizer, treat stage 1-3 splits as approximate): stage 1 (0-6T) ~60% FineWeb-Edu / 40% DCLM web with ~10% StarCoderData code and no math; stage 2 (6-8T) ~75% web, ~20% code, ~5% OpenWebMath; stage 3 (8-10T) web shifted to 40% FW-Edu / 60% DCLM, Stack-Edu introduced, ~10% math (OWM + InfiMM-WebMath); stage 4 (10-11T, the LR-decay phase) ~58% web (DCLM-heavy), ~24% Stack-Edu, ~14% math (InfiWebMath-3+, FineMath 4+, small OWM and AugGSM8K parts), 4% Cosmopedia v2. — [SmolLM2 arXiv HTML](https://arxiv.org/html/2502.02737v1)
- SmolLM2 context extension 2k to 8k over the final 75B tokens with RoPE theta 130k; mix was 40% long-context docs (DCLM 10%, FW-Edu 10%, Dolma books 20%) and 60% stage-4 mix. — [SmolLM2 arXiv HTML](https://arxiv.org/html/2502.02737v1)
- SmolLM2 small models (135M, 360M) differ: single-stage training on consistently high-quality data; DCLM filtered with the FineWeb-Edu classifier (score-0 samples removed, scores 1 and 2 downsampled); Stack-Edu, InfiMM-WebMath, FineMath and Cosmopedia included from the start. — [SmolLM2 arXiv HTML](https://arxiv.org/html/2502.02737v1) (summarizer)
- SmolLM2 ablation at 350B tokens, 1.7B model, FW-Edu vs DCLM vs mixes: FW-Edu wins MMLU (37.5 vs 35.5) and ARC (57.5 vs 53.5); DCLM wins HellaSwag (62.3 vs 60.1) and CommonsenseQA (40.1 vs 36.2); a 60/40 FW-Edu/DCLM mix gives MMLU 37.0, ARC 56.0, HellaSwag 62.2, PIQA 76.4, i.e. near the best of both. — [SmolLM2 arXiv HTML](https://arxiv.org/html/2502.02737v1)
- SmolLM2 dataset sizes: FineMath up to 54B tokens (FineMath4+ 10B, 3+ 34B); InfiWebMath4+ 8.5B, 3+ 20.5B; OpenWebMath 12B; InfiMM-WebMath 40B; Stack-Edu ~125B tokens across 15 languages (classifier threshold 3, 2 for Java). FineMath4+ gives ~2x InfiMM-WebMath on GSM8K and ~6x on MATH. — [SmolLM2 arXiv HTML](https://arxiv.org/html/2502.02737v1)
- SmolLM2 annealing ablations: math annealing used 60B tokens (40B from the pre-annealing mix) starting from a 3T checkpoint with LR decayed linearly to 0; code annealing used 200B tokens over 15 languages. — [SmolLM2 arXiv HTML](https://arxiv.org/html/2502.02737v1)
- SmolLM3-3B (11.2T tokens) three stages: stage 1 (0-8T) web 85% (12% multilingual) / code 12% / math 3%; stage 2 (8-10T) 75/15/10; stage 3 (10-11.1T) 63/24/13. — [SmolLM3 blog](https://huggingface.co/blog/smollm3)
- Smol Training Playbook single-stage ablation mix: 70% FineWeb-Edu, 20% Stack-Edu-Python, 10% FineMath-3plus. — [Smol Training Playbook](https://huggingfacetb-smol-training-playbook.hf.space/)
- MobileLLM-R1 (140M/360M/950M, Meta): two pretraining phases of ~2T tokens each (4.2T total, resampled), phase 1 to phase 2: FineWeb-Edu 63.75% to 54.83%, OpenWebMath 6.93% to 23.33%, FineMath 0% to 8.01%, StarCoder 10.66% to 0.52%. — [MobileLLM-R1 arXiv HTML](https://arxiv.org/html/2509.24945v3)
- MobileLLM-R1 mid-training: two phases of 100B tokens (Dolmino DCLM 37.03% to 6.51%; math 11.63% to 29.10%; Nemotron-Code 20.69% to 29.10%; Nemotron-CC-Math 3.45% to 19.40%), with KL distillation from Llama-3.1-8B-Instruct; mixes chosen via leave-one-out loss deltas on capability-probe sets plus influence-score weighting, explicitly not tuned on benchmarks. — [MobileLLM-R1 arXiv HTML](https://arxiv.org/html/2509.24945v3)
- MobileLLM-Pro (1B): language-acquisition phase of 1.4T tokens with the mix set offline by a "Scalable Data Mixer"; 640k steps at ~2M-token effective batch. Snippet showed only FineWeb-Edu at 89.75% of that stage; other weights not confirmed. — [MobileLLM-Pro report](https://arxiv.org/pdf/2511.06719) (search snippet only)
- OLMo 3 (7B): ~6T-token pretrain (Dolma 3 mix), ~100B-token mid-training on the Dolmino mix (math, science, code, reading comprehension, with some pretraining replay), then ~50B long-context (Longmino). Exact per-source ratios not verified. — [OLMo 3 report](https://arxiv.org/pdf/2512.13961) and [Google MaxText reproduction post](https://developers.googleblog.com/reproducing-olmo-3-7b-pre-training-in-maxtext-case-study-of-large-scale-training-on-tpus/) (secondary)
- MiniCPM: mixing high-quality SFT-style data into the decay stage beat adding it only in a later SFT phase (gains on C-Eval, CMMLU, GSM8K). — [MiniCPM arXiv](https://arxiv.org/html/2404.06395)
- Nemotron-CC: DCLM and FineWeb-Edu contain ~80% near-duplicates in the paper's analysis (about 1T and 0.2T unique tokens); at 1T tokens/8B model Nemotron-CC-HQ gets MMLU 59.0 vs DCLM 53.4, FineWeb-Edu 42.9; full Nemotron-CC (6.3T) ~ DCLM at 53.0 but has ~4x more unique tokens, which matters only for data-constrained long runs. — [Nemotron-CC paper](https://arxiv.org/abs/2412.02595)

### Inferences
- At 1-30B tokens a ~200M-1B model will never be data-constrained, so the "more unique tokens" advantage of Nemotron-CC does not apply; the best choice is the highest-quality-per-token source (FineWeb-Edu and/or DCLM-style, or Nemotron-CC-HQ), i.e. the SmolLM2 small-model recipe of single-stage high-quality data with code and math included from the start.
- A 60/40 FW-Edu/DCLM mix is the documented hedge between knowledge/reasoning tasks (FW-Edu) and commonsense/HellaSwag-style tasks (DCLM).
- With a 1-30B-token budget, treat the final 10-20% of tokens as an annealing slot: raise code (Stack-Edu) and math (FineMath4+/InfiWebMath) shares to roughly the SmolLM2 stage-4 / SmolLM3 stage-3 level (~25% code, ~13% math) and add small high-quality synthetic (Cosmopedia v2, ~4%).

### Gaps
- Per-stage SmolLM2 mixture tables were read through a summarizer; stage 1-3 values and exact web percentages should be verified in the paper (Table 3 style listing).
- FineWeb2 (multilingual) was not researched; not relevant to an English-only small model but no evidence collected.
- No head-to-head FineWeb-Edu vs DCLM vs Nemotron-CC comparison at 1-30B tokens for sub-1B models was found.
- Stack-Edu vs other code data at sub-1B scale: no direct ablation numbers located beyond SmolLM2's.

## Q2. Token budgets and achievable quality

### Takeaway
Small open models are trained 100-2000x past parameter count (SmolLM2-135M: 2T, 360M: 4T; Falcon-H1-0.5B: 2.5T). MiniCPM's WSD scaling suggests ~192 tokens/param is compute-optimal for small models versus ~20 under Chinchilla. For a single consumer GPU (1-3B tokens/day), published benchmark numbers exist only at multi-trillion-token endpoints, so quality at 1-30B tokens must be extrapolated; no public curves for sub-1B at 1-30B tokens were found.

### Cited Findings
- SmolLM2-135M: 2T tokens, 64 H100; SmolLM2-360M: 4T tokens, 128 H100; SmolLM2-1.7B: ~11T tokens, 256 H100. — [SmolLM2-135M card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M), [SmolLM2-360M card](https://huggingface.co/HuggingFaceTB/SmolLM2-360M), [SmolLM2 arXiv HTML](https://arxiv.org/html/2502.02737v1)
- SmolLM2-135M base (zero-shot, lighteval): HellaSwag 42.1, ARC avg 43.9, PIQA 68.4, MMLU-cloze 31.5, CommonsenseQA 33.9, Winogrande 51.3, OpenBookQA 34.6, GSM8K(5-shot) 1.4. — [SmolLM2-135M card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M)
- SmolLM2-360M base: HellaSwag 54.5, ARC avg 53.0, PIQA 71.7, MMLU-cloze 35.8, CommonsenseQA 38.0, TriviaQA 16.9, Winogrande 52.5, OpenBookQA 37.4, GSM8K 3.2 (Qwen2.5-0.5B: 51.2 / 45.4 / 69.9 / 33.7 / 31.6 / 4.3 / 54.1 / 37.4 / 33.4). — [SmolLM2-360M card](https://huggingface.co/HuggingFaceTB/SmolLM2-360M)
- SmolLM2-1.7B base: HellaSwag 68.7, ARC 60.5, PIQA 77.6, Winogrande 59.4, CommonsenseQA 43.6, OpenBookQA 42.2 (Llama3.2-1B: 61.2 / 49.2 / 74.8 / 57.8 / 41.2 / 38.4; Qwen2.5-1.5B: 66.4 / 58.5 / 76.1 / 59.3 / 34.1 / 40.0). — [SmolLM2 arXiv HTML](https://arxiv.org/html/2502.02737v1)
- Gemma 3 1B pretrained (2T tokens): HellaSwag 62.3, PIQA 73.8, ARC-e 73.0, ARC-c 38.4, WinoGrande 58.2, BoolQ 63.2. — [Gemma 3 report](https://arxiv.org/html/2503.19786)
- MobileLLM (older, 2024, flag as such): 125M and 350M trained on 1T tokens; zero-shot average over common-sense tasks 46.3 (125M) and 51.3 (350M); best same-size baselines RWKV-169M 43.6 and RWKV-430M 47.0. 0.25T-token exploration runs were used for ablations. — [MobileLLM arXiv HTML](https://arxiv.org/html/2402.14905)
- MobileLLM-R1: 4.2T pretraining tokens, base 950M gets MMLU 47.4, GSM8K 61.6, MATH500 26.8, HumanEval 46.3 vs Qwen3-0.6B-Base (36T-token claim in that paper): 52.4 / 60.9 / 29.8 / 30.5; OLMo-2-0425-1B: 42.4 / 39.8 / 5.2 / 6.7. — [MobileLLM-R1 arXiv HTML](https://arxiv.org/html/2509.24945v3)
- Falcon-H1 table lists 2.5T tokens for 0.5B and 3T for 1.5B (read from a compressed table). — [Falcon-H1 report](https://arxiv.org/html/2507.22448v1) (search snippet)
- MiniCPM WSD scaling experiments: compute-optimal data size ~192x model size vs ~20x Chinchilla. — [MiniCPM arXiv](https://arxiv.org/html/2404.06395)
- Smol Training Playbook: ~35B tokens is Chinchilla-optimal for a 1B model; their 1B ablation ran on 45B tokens in ~1.5 days on one 8xH100 node at ~42k tokens/s/GPU. — [Smol Training Playbook](https://huggingfacetb-smol-training-playbook.hf.space/)
- Qwen3 technical report: first pretraining stage ~30T tokens (a "36T total" figure used by the MobileLLM-R1 paper was not confirmed in the search). — [Qwen3 report](https://arxiv.org/pdf/2505.09388)

### Inferences
- A 1-30B-token budget is 0.3-1% of SmolLM2-135M's tokens. Expect results well below the published endpoints: published SmolLM2-135M HellaSwag 42.1 / ARC 43.9 / PIQA 68.4 are plausible upper targets for ~135M after multi-trillion tokens; a ~200M model at ~10-30B tokens will probably sit a few points under these (no measured curve found to quantify).
- At 2.3B tokens/day, 30B tokens is ~2 weeks for a 200M model; a 1B model at roughly 5x lower throughput gets ~0.5B/day. The 192 tokens/param MiniCPM figure implies ~40B tokens for 200M, which is near the budget, supporting a 200M model over a 1B one for a fixed 10-30B budget.
- MobileLLM's 1T-token figures show the achievable ceiling for 125M-350M with older data; modern data (FW-Edu/DCLM) beats it (SmolLM2-360M HellaSwag 54.5).

### Gaps
- No published benchmark-vs-token learning curves for 135M-1B models between 1B and 30B tokens were found (Pythia/OLMo intermediate checkpoints exist but were not retrieved); this is the key missing evidence for the stated budget.
- TinyLlama (1.1B, 3T tokens), Pythia, Llama 3.2 1B (9T, distillation) token counts were not retrieved in this pass (all pre-2025 or secondary).
- MMLU-cloze vs tokens for sub-1B not found.

## Q3. Tokenizer and embedding share

### Takeaway
Embedding parameters dominate sub-300M models when vocab is large (Gemma 3 270M: ~170M of 270M in embeddings at 256k vocab). Evidence supports ~32k-49k vocab as near-optimal for small models; tying embeddings saves ~10-12% params with ~0.2-0.6 average-accuracy loss, and depth beats untying at equal parameters.

### Cited Findings
- Gemma 3 270M: ~170M parameters in embeddings, ~100M in transformer blocks, 256k vocab. — [Google Developers Blog](https://developers.googleblog.com/en/introducing-gemma-3-270m/)
- Gemma 3 1B: 302M embedding params, 698M non-embedding (vocab 262k per text, 256k per a table caption; report is inconsistent). — [Gemma 3 report](https://arxiv.org/html/2503.19786)
- SmolLM2 uses a 49,152-vocab tokenizer, tied embeddings, 24 layers x 2048 hidden at 1.7B; SmolLM3 reuses the Llama 3.2 tokenizer (128k) without BOS, tied embeddings. — [SmolLM2 arXiv HTML](https://arxiv.org/html/2502.02737v1), [SmolLM3 blog](https://huggingface.co/blog/smollm3)
- MobileLLM-R1 uses the Llama 3.2 tokenizer (128k vocab) with shared embeddings even at 140M (15 layers, dim 576); MobileLLM (2024) used 32k vocab. — [MobileLLM-R1 arXiv HTML](https://arxiv.org/html/2509.24945v3), [MobileLLM arXiv HTML](https://arxiv.org/html/2402.14905)
- MobileLLM embedding sharing: 125M goes 135M to 119M params (about 11.8% saved), avg accuracy 44.8 to 44.6 (recovered to 45.0 by re-spending params on extra layers); 350M 380.3M to 351.6M, accuracy 49.8 to 49.2. — [MobileLLM arXiv HTML](https://arxiv.org/html/2402.14905)
- Playbook: a 1.2B tied-embedding 16-layer model matches a 1.46B untied 16-layer model on most benchmarks (except WinoGrande) with 18% fewer params; a 1.2B untied 12-layer model underperforms both. — [Smol Training Playbook](https://huggingfacetb-smol-training-playbook.hf.space/)
- "Scaling Laws with Vocabulary": optimal vocab depends on compute; at fixed 2.3e21 FLOPs raising 32k to 43k improved ARC-C 29.1 to 32.0; for small models ~32k was reported as close to optimal in follow-up/related work (secondary summary, one source is a 124M model note). — [Tao et al., NeurIPS 2024](https://arxiv.org/html/2407.13623v3)
- Caveat: a masked-diffusion study (not autoregressive) found Llama-2's 32k tokenizer best at 180M, with larger BPE tokenizers catching up at higher compute. — via [vocab-scaling search results](https://arxiv.org/html/2407.13623v3) (secondary; study not directly opened)

### Inferences
- Reuse an existing tokenizer rather than train one: SmolLM2's 49,152 vocab (trained on English/code/math-heavy data) keeps embeddings at 49k x d (about 38M at d=768, ~19% of a 200M model, tied) while giving better compression than 32k Llama-2; Llama-3's 128k would cost ~98M at d=768 and make ~half of a 200M model embedding. For an English-only 150-300M model, 32k-49k is the better trade.
- Tie embeddings at this scale; spend the savings on depth.

### Gaps
- No direct fertility/bytes-per-token numbers for 16k vs 32k vs 49k on web/code/math text.
- No measured bits-per-byte comparison of vocab sizes at 200M parameters and 10B tokens.

## Q4. Schedules and hyperparameters

### Takeaway
WSD with ~10-20% decay is the dominant choice in documented small-model recipes (SmolLM2, SmolLM3, MiniCPM). Small models use high peak LRs and ~2M-token batches; deep-and-thin (≈30 layers at 125M) beats wide-shallow; GQA and QK-norm are common.

### Cited Findings
- MiniCPM: WSD (warmup, long stable phase at max LR, final decay); a ~10% decay reached the best results vs 2.5% falling short; WSD decay matches or beats cosine at equal tokens; stable-phase checkpoints are reusable for continued training; base LR after Tensor-Program scaling stayed near 0.01 for 0.04B-2.1B; optimal batch size grows as loss falls; stable-stage batch ~3.93M tokens; decay of ~20B tokens (5,000 steps). — [MiniCPM arXiv](https://arxiv.org/html/2404.06395)
- SmolLM2-1.7B: WSD, 2,000 warmup steps, peak LR 5.0e-4, decay over the final 10%, ~2M-token batch, sequence 2,048. SmolLM2-360M and 135M: GQA, peak LR 3.0e-3, WSD with 20% decay. — [SmolLM2 arXiv HTML](https://arxiv.org/html/2502.02737v1) (summarizer)
- SmolLM3-3B: 2.36M-token batch, 4096 seq, peak LR 2e-4, AdamW (0.9, 0.95), WD 0.1, grad clip 1, WSD with 2,000 warmup and linear decay to 0 over final 10%, no weight decay on embeddings, GQA 4 groups, NoPE in every 4th layer, intra-document masking; 384 H100 for 24 days. — [SmolLM3 blog](https://huggingface.co/blog/smollm3)
- Playbook ablation baseline: peak 5e-4, min 5e-5, 2,000 warmup, cosine over 18,000 steps, AdamW (0.9, 0.95, eps 1e-8), clip 1.0, ~1.5M-token batch, 16 layers x 2048 hidden x 32 heads / 8 KV heads (~1.2B); GQA with 2/4/8 groups ~matches MHA while MQA and 16-group underperform. — [Smol Training Playbook](https://huggingfacetb-smol-training-playbook.hf.space/)
- MobileLLM-R1: batch 16 sequences x 2k per GPU-slot setting (as listed), 500k steps, peak LR 4e-3, Adam (0.9, 0.95), WD 0.1, 2k warmup, linear decay to 0.1x peak; QK-norm, tied embeddings; 140M = 15 layers dim 576, 360M = 15 layers dim 1024, 950M = 22 layers dim 1536. — [MobileLLM-R1 arXiv HTML](https://arxiv.org/html/2509.24945v3)
- MobileLLM (2024): at 125M, 12 layers x 768 = 43.9 avg accuracy vs 30 layers x 512 = 44.8 and 62 layers = 44.7; at 350M, 5 layers = 47.1 vs 32 layers x 896 = 49.8; GQA (9 heads / 3 KV at 125M) adds +0.4, (15/5 at 350M) +0.7; immediate block-wise layer sharing adds +0.7 to +0.8 at 1T tokens; LR 2e-3 with cosine, WD 0.1, 32k vocab. — [MobileLLM arXiv HTML](https://arxiv.org/html/2402.14905)
- Falcon-H1 uses a customized muP and tunes muP multipliers; post-training describes sqrt batch-size LR scaling eta(b)=eta_ref*sqrt(b/b_ref); proxy ablations on 300M-1.5B models. — [Falcon-H1 repo](https://github.com/tiiuae/Falcon-H1), [post-training details](https://tiiuae.github.io/Falcon-H1/post_training_details) (snippets)
- Playbook compute ledger for SmolLM3: ablations plus debugging (161,280 GPU-h) exceeded half the main run's cost (276,480 GPU-h). — [Smol Training Playbook](https://huggingfacetb-smol-training-playbook.hf.space/)

### Inferences
- For a 200M model on ~10-30B tokens: WSD, ~2k warmup, 10-20% decay (SmolLM2's small models used 20%), peak LR in the 1e-3 to 3e-3 band (SmolLM2-360M 3e-3, MobileLLM 2e-3, MobileLLM-R1 4e-3) with AdamW 0.9/0.95, WD 0.1, clip 1.0; batch ~0.5M-1M tokens is plausible for short budgets (published 1-4M batches target trillion-token runs; smaller batches give more optimizer steps within 10-30B tokens). This batch recommendation is an inference, not a measured result; MiniCPM's batch-vs-loss fit suggests smaller batches are optimal at higher loss.
- Go deep-and-thin: ~24-32 layers at d=512-768 for 150-300M, GQA 3:1 or 4:1, tied embeddings, QK-norm. WSD's reusable stable checkpoints let you branch decays at any token count (cheap annealing experiments).

### Gaps
- No direct WSD vs cosine head-to-head found at <500M for 10B tokens beyond MiniCPM's general finding.
- z-loss: no small-model evidence found in these sources (not in SmolLM/MobileLLM/MiniCPM text retrieved).
- muP numbers for Falcon-H1 and MiniCPM at sub-1B (multiplier values) not retrieved.
- OLMo 2 hyperparameters (peak LR 3e-4 cosine for 7B per Playbook table) only, no small-scale OLMo 2 1B detail.

## Q5. Distillation during pretraining

### Takeaway
Gemma 3 distills from a larger teacher through the whole pretraining (256 sampled teacher logits per token); Meta's MobileLLM-R1 uses KL distillation from Llama-3.1-8B-Instruct only in mid-training. MiniPLM argues that at equal training FLOPs online KD methods perform similar to or worse than plain pretraining, and offers an offline data-reweighting alternative. Teacher logit cost is the barrier on a single consumer GPU.

### Cited Findings
- Gemma 3: student samples 256 logits per token weighted by teacher probabilities, trained with cross-entropy against the renormalized sparse distribution (non-sampled logits set to zero). Gemma 3 1B pretrained on 2T tokens. — [Gemma 3 report](https://arxiv.org/html/2503.19786)
- MobileLLM-R1 mid-training: 2 x 100B tokens, KL on logits from Llama-3.1-8B-Instruct, batch 4 (per setting), seq 4k, LR 3.6e-4 linear to 0. — [MobileLLM-R1 arXiv HTML](https://arxiv.org/html/2509.24945v3)
- MiniPLM (ICLR 2025): existing KD needs online teacher inference or tokenizer matching; precomputing teacher outputs for 50B tokens with a 150K vocab would need ~30 PB; MiniPLM runs the teacher offline (Difference Sampling) to reweight the corpus, trained 200M/500M/1.2B students with a 1.8B teacher on 9 downstream tasks, reports 2.4x data-demand reduction; with training FLOPs controlled, KD methods perform similar or worse than Pre-Train w/o KD. — [MiniPLM arXiv](https://arxiv.org/abs/2410.17215)
- Qwen3: distillation (off-policy then on-policy) used for the small dense models (0.6B-14B) in post-training; the report claims distillation beats RL in performance and efficiency (a ~10x GPU-hour figure came from a secondary summary, unverified). — [Qwen3 report](https://arxiv.org/pdf/2505.09388)

### Inferences
- Full-vocab logit distillation on a 16 GB GPU is impractical for a 128k+ vocab (storage or a second forward pass per step); a teacher forward pass of even a 1-2B model roughly halves throughput relative to student-only training. A cheaper option with published support is MiniPLM-style offline teacher scoring of the corpus (one pass over the data, reusable), or mid-training-only KD with sampled top-k logits as in Gemma 3 / MobileLLM-R1.
- Because MiniPLM's controlled-FLOPs comparison shows KD gains vanish or reverse, at a fixed GPU-day budget plain training on better data is the safer default.

### Gaps
- No measured numbers on student quality gain per teacher-FLOP for Gemma 3 or Llama 3.2 (Llama 3.2 1B/3B logit distillation from 8B/70B is mentioned in Meta's release but was not retrieved or verified here).
- MiniPLM benchmark deltas per student size not extracted.
- Not found: any 2026 small-model distillation recipe.

## Cross-cutting comparison table of documented small-model recipes (measured configs only)

| Model | Params | Tokens | Schedule / LR | Vocab / tying | Source |
|---|---|---|---|---|---|
| SmolLM2-135M | 135M | 2T | WSD 20% decay, 3e-3, GQA | 49,152, tied | [arXiv HTML](https://arxiv.org/html/2502.02737v1), [card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) |
| SmolLM2-360M | 360M | 4T | WSD 20% decay, 3e-3, GQA | 49,152, tied | same |
| SmolLM2-1.7B | 1.7B | ~11T | WSD 10% decay, 5e-4 | 49,152, tied | same |
| MobileLLM-125M/350M | 125M/350M | 1T | cosine, 2e-3 | 32k, tied | [arXiv HTML](https://arxiv.org/html/2402.14905) |
| MobileLLM-R1 140M/360M/950M | 140M-950M | 4.2T + 200B mid | linear decay to 0.1x, 4e-3 | 128k (Llama 3.2), tied | [arXiv HTML](https://arxiv.org/html/2509.24945v3) |
| Gemma 3 1B | 1B (302M emb) | 2T, distilled | not retrieved | 256-262k | [report](https://arxiv.org/html/2503.19786) |
| Falcon-H1 0.5B / 1.5B | 0.5B / 1.5B | 2.5T / 3T | muP, WSD (details not retrieved) | not retrieved | [report snippet](https://arxiv.org/html/2507.22448v1) |
| SmolLM3 | 3B | 11.2T | WSD 10%, 2e-4, 2.36M batch | 128k, tied | [blog](https://huggingface.co/blog/smollm3) |

Not covered (no sources retrieved): TinyLlama, Pythia, Llama 3.2 1B recipe details, OLMo 2 1B, Nemotron-H small, Qwen3 0.6B/1.7B pretraining specifics beyond the token count.
