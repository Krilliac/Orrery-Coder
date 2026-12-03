# Post-training, evaluation, packaging and positioning for a small independent LM release (Orrery, ~200M-1B)

Scope note: ~17 tool calls; several pages gave only chart-image numbers (not extractable) and several areas (positioning examples, lm-eval conventions, Qwen licence, contamination) are thinly sourced. Items I could not source are in Gaps, not in findings. "Inferences" are my own reasoning.

## 1. Post-training for small models (SFT data + licences, DPO/APO, distillation, what SmolLM/OLMo did)

### Takeaway
The proven small-model recipe (SmolLM2) is SFT on a mostly-synthetic mix (smol-smoltalk for 135M/360M) followed by DPO on UltraFeedback; SmolLM3 later used mid-training on reasoning data, SFT, APO preference alignment using Qwen3-32B (chosen) vs Qwen3-0.6B (rejected) pairs, and checkpoint merging. Dataset licences are mixed: new Smol* subsets are Apache-2.0 but Tulu-3 SFT contains CC-BY-NC and third-party-model-output subsets, so licence must be audited per subset. No measured per-step gain numbers were retrievable in text form.

### Cited Findings
- SmolLM2-360M-Instruct post-training: SFT on `HuggingFaceTB/smol-smoltalk` plus curated/public data, then DPO on UltraFeedback (`HuggingFaceH4/ultrafeedback_binarized`); code in alignment-handbook `recipes/smollm2`; licence Apache-2.0 — [SmolLM2-360M-Instruct card](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct)
- Measured base -> instruct deltas for SmolLM2-360M (card numbers, not independently reproduced): HellaSwag 54.5 -> 52.1, ARC avg 53.0 -> 43.7, PIQA 71.7 -> 70.8, MMLU(cloze) 35.8 -> 32.8, GSM8K(5-shot) 3.2 -> 7.43. Instruct model: IFEval 41.0 (vs Qwen2.5-0.5B-Instruct 31.6), MT-Bench 3.66 (vs 4.16), BBH 27.3 (vs 30.7). Post-training raised instruction following/chat and slightly lowered logprob-style knowledge benchmarks — [SmolLM2-360M-Instruct card](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct)
- SmolTalk: ~1M samples; new subsets Smol-Magpie-Ultra (~400k, generated with Llama-3.1-405B-Instruct), Smol-constraints (36.2k), Smol-rewrite (56.2k), Smol-summarize (101k) are Apache-2.0; also includes OpenHermes2.5 (100k), MetaMathQA (50k), NuminaMath-CoT (112k), Self-OSS-Starcoder2-Instruct (50.7k), SystemChats2.0, LongAlign, Everyday-conversations, APIGen-Function-Calling (87.5k) etc., which "remain under their original licenses". Card says SmolTalk beat Orca AgentInstruct-1M under identical SmolLM2 training (charts only). `smol-smoltalk` is the variant for 135M/360M: only concise Smol-Magpie-Ultra conversations, no advanced-math sets — [SmolTalk dataset card](https://huggingface.co/datasets/HuggingFaceTB/smoltalk)
- Tulu-3 SFT mixture: 939,344 samples, ODC-BY-1.0 overall but "different licenses apply to subsets": No Robots is CC-BY-NC-4.0 (9,500), others Apache-2.0/MIT/CC-BY-4.0/ODC-BY; includes WildChat GPT-4 (100k) and other third-party-model outputs under separate terms — [Tulu-3 SFT mixture card](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture)
- SmolLM2 paper: 1.7B trained on ~11T tokens in multiple stages; introduced FineMath, Stack-Edu, SmolTalk; released model and datasets; used small-scale ablations and stage-by-stage mixing-rate adjustment — [arXiv 2502.02737](https://arxiv.org/abs/2502.02737) (post-training ablation numbers not on the abstract page)
- SmolLM3 (3B) post-training: ~35B-token reasoning mid-training (OpenThoughts3-1.2M + Llama-Nemotron subset, 4 epochs ~140B tokens); SFT 1.8B tokens (1B non-reasoning, 0.8B reasoning), 4 epochs, best-fit-decreasing packing, loss masked on user turns; reasoning traces partly synthetic from Qwen3-32B; APO alignment with Tulu3 preference data for non-reasoning mode and synthetic pairs for reasoning (Qwen3-32B = chosen, Qwen3-0.6B = rejected); MergeKit model soup then 0.9/0.1 linear merge with mid-training checkpoint to recover long-context (RULER up to 128k). Reasoning vs non-reasoning mode: AIME25 36.7 vs 9.3, LiveCodeBench 30.0 vs 15.2, GPQA-D 41.7 vs 35.7 — [SmolLM3 blog](https://huggingface.co/blog/smollm3)
- Released with SmolLM3: base + instruct models, quantised checkpoints, GitHub repo with pretraining configs and eval code, nanotron configs; per author comment (not article body) training logs, intermediate checkpoints and data via SmolTalk2 — [SmolLM3 blog](https://huggingface.co/blog/smollm3)
- Gemma terms define a "Model Derivative" to include a model trained via distillation/synthetic data generated from Gemma outputs, requiring carry-over of use restrictions and a notice file; raw Outputs are not themselves derivatives — [Gemma Terms of Use (Apr 2024 archive)](https://ai.google.dev/gemma/terms-archive/terms_04_01_24?authuser=0) (search snippet; the page says Gemma 4 has its own licence, not checked)
- Llama 3.2 Community License: if you use Llama materials or outputs to create/train/fine-tune/improve a distributed AI model, the model name must include "Llama"; also "Built with Llama" notice and a 700M-MAU clause — [Llama 3.2 licence](https://developer.meta.com/ai/llama3_2/license/) and [HF LICENSE.txt](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct/blob/main/LICENSE.txt) (via search snippet)
- Qwen3-0.6B-Base is Apache-2.0, trained on 36T tokens across 119 languages — [Qwen3-0.6B-Base card](https://huggingface.co/Qwen/Qwen3-0.6B-Base)

### Inferences
- Lowest-risk licence path for Orrery: SFT only on Apache-2.0/ODC-BY/MIT subsets, use Apache-2.0-licensed teachers (Qwen3 sizes marked Apache-2.0 on cards) for sequence-level distillation, avoid Llama/Gemma-derived outputs (naming rule / derivative clause). Smol-Magpie-Ultra is itself Llama-3.1-405B-generated yet labelled Apache-2.0 by HF; whether that satisfies Llama's naming clause downstream is an open legal question: flag, don't assert.
- Because base->instruct lowers cloze benchmarks, report base and instruct numbers separately and add IFEval/chat evals for the instruct model.
- At 200M-1B, SFT on concise data (smol-smoltalk style) plus a light DPO pass is the template; APO with synthetic chosen/rejected from a big-vs-small teacher pair of one family (SmolLM3 approach) is cheap to replicate.
- Logit distillation needs a shared tokenizer with the teacher; with a custom tokenizer only sequence-level distillation is practical (my reasoning, unsourced).

### Gaps
- Measured SFT-only vs SFT+DPO ablation gains for 135M-1.7B models: SmolLM2 paper body and OLMo 2 / Tulu 3 post-training reports not fetched; numbers in sources read were charts.
- OpenHermes licence detail, UltraFeedback licence, smoltalk2 licence/composition not fetched.
- Qwen licence terms on training with outputs (Qwen3 cards say Apache-2.0; older Qwen licences differ) not verified; Llama logit-distillation clauses not found; Gemma 4 terms not checked.
- What OLMo/OLMo 2 did after pretraining is not independently sourced (Tulu-3 card only lists Llama 3.1 SFT/DPO/RLVR models).

## 2. Evaluation: suites, early-signal benchmarks, contamination, reporting, baseline numbers

### Takeaway
SmolLM2 evaluates with lighteval, zero-shot for most tasks, reporting MMLU as cloze for the 360M model but MMLU-Pro MCF for 1.7B. Comparable baselines at ~360M: SmolLM2-360M HellaSwag 54.5 / ARC 53.0 / PIQA 71.7 / Winogrande 52.5 / MMLU-cloze 35.8; Qwen2.5-0.5B 51.2 / 45.4 / 69.9 / 54.1 / 33.7, GSM8K 33.4. Numbers are not comparable across harnesses; rerun baselines in your own harness.

### Cited Findings
- SmolLM2-360M base (zero-shot unless noted; lighteval): HellaSwag 54.5, ARC avg 53.0, PIQA 71.7, MMLU cloze 35.8, CommonsenseQA 38.0, TriviaQA 16.9, Winogrande 52.5, OpenBookQA 37.4, GSM8K 5-shot 3.2. Comparators in same order (HellaSwag/ARC/PIQA/MMLU/CSQA/TriviaQA/Winogrande/OBQA/GSM8K): Qwen2.5-0.5B 51.2/45.4/69.9/33.7/31.6/4.3/54.1/37.4/33.4; SmolLM-360M 51.8/50.1/71.6/34.4/35.3/9.1/52.8/37.2/1.6. Trained on 4T tokens (FineWeb-Edu, DCLM, The Stack + new sets) — [SmolLM2-360M-Instruct card](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct)
- SmolLM2-1.7B base (11T tokens, 256 H100, nanotron, lighteval): HellaSwag 68.7, ARC avg 60.5, PIQA 77.6, MMLU-Pro (MCF) 19.4, CommonsenseQA 43.6, TriviaQA 36.7, Winogrande 59.4, OpenBookQA 42.2, GSM8K 5-shot 31.0. Llama-1B (version unspecified) 61.2/49.2/74.8/11.7/41.2/28.1/57.8/38.4/7.2; Qwen2.5-1.5B 66.4/58.5/76.1/13.7/34.1/20.9/59.3/40.0/61.3 — [SmolLM2-1.7B card](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B)
- Gemma-3-270M (6T tokens, cutoff Aug 2024): PT HellaSwag 40.9 (10-shot), PIQA 67.7, ARC-c 29.0 (25-shot), ARC-e 57.7, WinoGrande 52.0 (5-shot), BoolQ 61.4, TriviaQA 15.4 (5-shot). IT: HellaSwag 37.7, PIQA 66.2, ARC-c 28.2, WinoGrande 52.3, BBH 26.7, IFEval 51.2. Shot counts differ from SmolLM2's, so not like-for-like — [Gemma-3-270m card](https://huggingface.co/google/gemma-3-270m)
- Pythia-1.0B (300B tokens) vs TinyLlama-1.1B 3T (card eval table): HellaSwag 47.16 vs 59.20; OBQA 31.40 vs 36.00; WinoGrande 53.43 vs 59.12; ARC-c 27.05 vs 30.12; ARC-e 48.99 vs 55.25; BoolQ 60.83 vs 57.83; PIQA 69.21 vs 73.29; avg 48.30 vs 52.99 — [TinyLlama card](https://huggingface.co/TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T)
- SmolLM blog: all models evaluated with the same lighteval setup; HumanEval pass@1 for SmolLM-1.7B = 24 (temp 0.2, top-p 0.95, 20 samples), and their re-run Qwen2-1.5B differs from Qwen's own reported 31.1: a concrete example of harness-dependent numbers — [SmolLM blog](https://huggingface.co/blog/smollm)
- nanochat uses the DCLM CORE score as its headline metric: GPT-2 (2019) CORE = 0.256525; leaderboard d24 baseline 0.2585 in ~3.04 h on 8xH100 — [nanochat](https://github.com/karpathy/nanochat) (figures via search summary; sources disagree on some timings)

### Inferences
- Standard small-model panel for Orrery: HellaSwag, ARC-e/c, PIQA, Winogrande, OpenBookQA, CommonsenseQA, BoolQ, MMLU (cloze), GSM8K (near floor below ~500M; SmolLM2-360M = 3.2, so don't over-read).
- Cloze vs MCF: sub-1B models sit near chance on MMLU in MCF; SmolLM2 uses cloze for 360M (35.8) and MMLU-Pro MCF only at 1.7B (19.4). State MMLU format and never compare cloze to MCF numbers.
- Report acc and acc_norm where available, shot counts, harness version, and rerun at least one reference model (SmolLM2-360M, Pythia, Qwen3-0.6B) under the identical harness (my recommendation, motivated by the HumanEval discrepancy above).

### Gaps
- lm-evaluation-harness / lighteval task names, acc vs acc_norm conventions and Open LLM Leaderboard docs were not fetched.
- Early-signal benchmarks for small token budgets not documented in fetched sources.
- Contamination checking methods not researched.
- Qwen2.5-0.5B/Qwen3-0.6B base numbers under a common harness, Pythia-410M, SmolLM2-135M numbers not retrieved.

## 3. Packaging: custom architecture, trust_remote_code, native support, safetensors, model card, licence, GGUF

### Takeaway
A custom architecture needs `PreTrainedConfig`/`PreTrainedModel` subclasses, `register_for_auto_class`, and users must pass `trust_remote_code=True`. The zero-friction route is to map Orrery onto an existing native class (llama/qwen3) or upstream it. FineWeb-Edu is ODC-By; Apache-2.0 matches SmolLM2/Qwen3/TinyLlama practice.

### Cited Findings
- HF docs: custom model must subclass `PreTrainedModel` with `config_class`; config must subclass `PreTrainedConfig`, accept `**kwargs`, and define a `model_type` different from existing types; call `post_init()`; `register_for_auto_class` writes `auto_map` into config.json; upload `modeling_*.py` and `configuration_*.py`; users need `trust_remote_code=True`. Docs say to reuse/subclass an existing model's classes when the architecture is very similar — [HF custom models docs](https://huggingface.co/docs/transformers/en/custom_models)
- FineWeb-Edu licence is ODC-By (data from Common Crawl snapshots); exact attribution wording was not on the fetched page — [FineWeb-Edu card](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)
- Reference model-card practice: SmolLM2 cards list training tokens, hardware (256 H100), framework (nanotron), precision (bf16), Apache-2.0, eval tables with shot counts — [SmolLM2-1.7B card](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B); Gemma states tokens (6T) and knowledge cutoff — [Gemma-3-270m](https://huggingface.co/google/gemma-3-270m)
- SmolLM3 shipped quantised checkpoints and open training configs alongside weights — [SmolLM3 blog](https://huggingface.co/blog/smollm3)

### Inferences
- If Orrery's ops match Qwen3/Llama (RMSNorm, RoPE, GQA, SwiGLU), export with renamed keys into native `Qwen3ForCausalLM`/`LlamaForCausalLM` config: gives plain `AutoModelForCausalLM` loading and likely llama.cpp/GGUF, vLLM, Ollama support. Any non-standard component forces remote code (no llama.cpp) or an upstream PR. Consider shipping both a native-mapped checkpoint and an Orrery reference implementation with a logit-parity test.
- Model-card checklist: data sources and token counts, epochs, hardware and GPU-hours, optimiser/schedule, tokenizer, context length, eval table with harness version and rerun baselines, intended use, limitations, FineWeb-Edu ODC-By attribution and other dataset licences, carbon estimate, loading snippet, safetensors weights.
- Ship safetensors only; pin `revision=` in trust_remote_code examples (standard advice, not from a fetched page).

### Gaps
- GGUF/llama.cpp/Ollama steps, quant variants, and llama.cpp new-architecture contribution process not researched.
- Transformers "modular" contribution guide and trust_remote_code security notes not fetched.
- ODC-By attribution wording, Common Crawl terms, carbon-reporting convention not sourced.
- Licence compatibility of mixed-licence SFT sets with Apache-2.0 release not assessed.

## 4. Positioning: what earns attention for indie small-model releases

### Takeaway
Verified reference points are open-recipe releases (SmolLM2/3 with data, configs, eval code, checkpoints) and nanochat (single headline metric, cost/time story, leaderboard). No sourced analysis of what drives attention for hobbyist releases was found.

### Cited Findings
- nanochat frames the release around a cost/time budget (~$100 d20 tier in ~4 h on 8xH100; ~$300 d26 tier reaching GPT-2 CORE) and a public leaderboard of speedruns tracking CORE vs wall-clock, with GPT-2's CORE 0.256525 as the target — [nanochat](https://github.com/karpathy/nanochat) (via search summaries)
- SmolLM3 published recipe detail, configs, eval code, datasets, quantised checkpoints — [SmolLM3 blog](https://huggingface.co/blog/smollm3)
- SmolLM2 released the model plus new datasets (FineMath, Stack-Edu, SmolTalk) — [arXiv 2502.02737](https://arxiv.org/abs/2502.02737)

### Inferences
- Angles likely to land for Orrery (my judgement): (a) reproducible open recipe with logs, data mix, intermediate checkpoints; (b) consumer-hardware / tokens-per-compute story with one headline metric and honest baselines; (c) a real architecture claim backed by a matched-token ablation against a standard Llama/Qwen3 baseline; (d) a niche capability. Compare tokens alongside scores: SmolLM2-360M used 4T, Gemma-270M 6T, Qwen3-0.6B 36T; a far smaller token budget needs explicit framing to avoid overclaiming.

### Gaps
- No sourced list of indie from-scratch releases that gained traction, nor engagement data (HF downloads/likes not queried).
- Nothing found on 2025-2026 attention drivers beyond the two examples.

## 5. Name check: "Orrery"

### Takeaway
No notable language model, paper or ML library named Orrery found, but checks were shallow. Unrelated uses exist. One unverified marketing-page snippet ("orrery/vega-small-2601") hints at a possible "Orrery" model vendor and needs a direct check.

### Cited Findings
- HF Hub search for "orrery" (run 2026-11-28 via Hub MCP): 0 models; 1 dataset (`iamPi/orrery-ac54af81`, Bittensor SN120/Affine SFT corpus, created 21 Aug 2026); 3 Spaces (`sushanadhikari/orreryspaceapp`, `GiacomoDeLuca/orrery-demo`, `cesnog/Orrery-PT`) — [dataset](https://hf.co/datasets/iamPi/orrery-ac54af81), [orrery-demo](https://hf.co/spaces/GiacomoDeLuca/orrery-demo), [Orrery-PT](https://hf.co/spaces/cesnog/Orrery-PT)
- GitHub repository search "orrery language model transformer" returned 0 results (single narrow query, weak evidence; no URL)
- Web search found no arXiv paper or GitHub repo for an "Orrery" LLM. Other uses: an "Orrery" multi-agent coding orchestrator listing — [mcpmarket](https://mcpmarket.com/server/orrery); `pg_orrery`, a PostgreSQL celestial-mechanics extension — [pg_orrery](https://git.supported.systems/warehack.ing/pg_orrery/src/commit/b79f6948c6221813d7f240e8c6565336ddb44510/docs/public/llms.txt); a physics-education paper about planets, not an LLM — [arXiv 1909.01630](https://arxiv.org/pdf/1909.01630)
- A Kombai marketing page shows code loading `orrery/vega-small-2601` and describes an "Orrery" offering of open and bespoke models; uncorroborated and not found on the Hub — [agent.kombai.com](https://agent.kombai.com/kombai-inspiration-library/sections/hero/web/228/index.html)

### Inferences
- "Orrery" is a common English word so collisions are plausible but none notable for ML found. The Kombai snippet may be a placeholder in a design-inspiration library; low-probability but check huggingface.co/orrery and a trademark search before committing to the name.
- Hub search returning 0 models covers public repos matching "orrery"; it does not cover org names or private repos.

### Gaps
- Not checked: huggingface.co/orrery org/user page directly, PyPI/npm names, arXiv listing search, trademark registers, Ollama library, GitHub code search.
