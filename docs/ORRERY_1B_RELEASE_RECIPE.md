# Orrery Zero 1B — Winning End-to-End Training, Post-Training & Release Runbook

This runbook records the verified end-to-end configurations, data mixes, hyperparameters, and pre-stage preflight gates for **Orrery Zero 1B** (`zero-core-1b-gqa`, `968.97M` tied dense-GQA with ResFormer value residuals, `tok32k_ml_v2` / `tok32k_ml_v2r2_release`, `~20.75B+` cumulative tokens).

Every stage assumes strict **24-suite canonical 13-gram decontamination (`blocked_hits: 0`)** and **pre-stage dry-run preflight verification** (`orrery-zero/hf_cloud/stage_preflight_audit.py`) before spending GPU hours.

---

## 0. Standing Pre-Stage Preflight Audit (Mandatory Before Every Transition)

Before launching any stage (locally or on cloud GPUs), run the automated auditor `orrery-zero/hf_cloud/stage_preflight_audit.py` on CPU (`CUDA_VISIBLE_DEVICES=-1`) plus the data-prep loader checks:
1. **Automated CLI Parser & Validator Check (`stage_preflight_audit.py`):** Dry-parses AND validates the exact Stage 2.5 / 3A / 3B / 3D cloud runner flags against the real `orrery.train_lm` (`build_arg_parser` + `_validate_run_args` + `_refuse_overrides_with_resume`), `orrery.posttrain_preferences.build_parser`, and `train_mtp_head_posthoc.parse_args`.
2. **Automated Mix, Tarball, Shard & DPO Checks (`stage_preflight_audit.py`):** Validates family JSON schema/weights (`sum == 1.0`, unique names, finite positive weights), enforces the `<=2.2x` megapack epoch cap, verifies the code tarball (member safety + required modules including `orrery/export_training_core.py`), verifies MTP uint16 shard alignment/length, and runs `read_preferences(..., allow_agent_markers=True)` + case-insensitive `check_prompt_disjoint` (`" ".join(s.lower().split())`) with `too_long == 0`.
3. **Data-Prep Loader & Doc-Length Smoke (run whenever building/updating shards):** Load `>=20` real batches via `MixedFamilyLoader` / `PinnedShardLoader` at the exact target `seq_len` (`8192` / `4096` / `2048`), checking `verify_manifest(use_cache=False)`, sidecar alignment (`lossmask`, `ast`), tokenizer SHA-256 identity, `>=45%` genuine `>=4K` doc share for long-context stages (under `--intra-doc-mask`, short packed docs do not exercise long RoPE distances), and `<4.0x` cumulative pretraining family views.

---

## 1. Stage 2 — 4K Continued Pretraining & Pure-BF16 Decay (`6.30B` Tokens)

- **Fork point:** `avg3-predecay` (uniform soup of final 3 pre-decay Stage 1 checkpoints; beats every individual checkpoint on 25/25 Anchor languages and 4/4 Gold-Span suites).
- **Context & RoPE:** `seq_len=4096`, `--rope-theta 50000`, `--intra-doc-backend flex` (`intra_doc_mask=True` is set on the base model config and inherited automatically on `--resume`; NEVER pass `--intra-doc-mask` alongside `--resume`), `--doc-shuffle`, `--reinit-control-rows` (one-time on fresh Stage 1 -> Stage 2 fork only; NEVER pass on resume or later stages).
- **Schedule & Precision:**
  - `--total-tokens 6300000000`, `--schedule wsd --warmup 100 --decay-frac 0.20 --fp8-decay-to-bf16-frac 0.20` (switches cleanly from OCP MXFP8 to pure BF16 at `5.04B` tokens).
  - Optimizer: `--optimizer muon --normuon --normuon-beta2 0.95 --muon-lr 6e-4 --adam-lr 3e-4 --weight-decay 0.05 --grad-clip 1.0 --mu-centering`.
  - Numerics: `--sr-bf16-weights --sr-bf16-include-embeddings --ocp-fp8-linear --ocp-fp8-recipe mxfp8 --muon-ns-mode turbo4_mxfp8 --optim-state-dtype int8` (use `--optim-state-dtype fp32` when VRAM allows; on 16 GB desktop GPUs, cap `--ocp-fp8-cache-weights-mib 960` during MXFP8 and `--ocp-fp8-cache-weights-mib 0` once pure BF16 decay is active).
- **2-GPU Heterogeneous DiLoCo (when running dual-node):** `H=50`, `--diloco-outer-lr 0.85 --diloco-outer-momentum 0.65`, `--diloco-push-codec dense_int4 --diloco-pull-codec int4_g64 --diloco-async-pull --diloco-lead-mult 0.75`, `Normal` OS process priority (never `BelowNormal`).
- **Clean 6-Family Stage 2 Mix (`8.72B` unique tokens, all `<=3.06x` views @ `6.30B`):**
  - `fresh_code` (`0.30`, random FIM `0.5`), `pretrain_v4_fim` (`0.20`, AST-FIM `0.5`), `opencode_instruct` (`0.22`, `lossmask`), `tool_chat_test` (`0.12`, JSON-repaired Hermes `<tools>`/`<tool_call>`, `lossmask`), `repo_4k_fim` (`0.08`, `lossmask`), `math_prose_anneal` (`0.08`, `lossmask`).
- **Stage 2 Gate & Checkpoint Souping:**
  - Export final + trailing checkpoints via `orrery/export_training_core.py`.
  - Compare `final` vs `uniform` vs `wsm-1sqrt` vs `wsm-sqrt` (`orrery/average_checkpoints.py`) using `orrery/eval_val_by_lang.py --max-doc-tokens 2048 --rank-by capped_clean --verify-trainer` + special-token norm audit `[0..25]`.
  - **Hard Archive Invariant:** Permanently archive `stage2-winner` pre-SFT base (`~3.88 GB` FP32 safetensors from `export_training_core.py`).

---

## 2. Stage 2.5 — 8K Long-Context Extension (`1.50B` Tokens, `rope_theta=150,000`)

- **Runner:** `orrery-zero/hf_cloud/run_stage25_8k.py` (96 GB Blackwell class GPU: `seq_len=8192`, `batch_size=4`, `grad_accum=8` = `262,144 tok/step`, no grad-checkpoint, FP32 optimizer states, `--fused-projections` + MXFP8 + `25%` pure-BF16 decay tail, `--muon-lr 3e-4 --adam-lr 1.5e-4`, periodic bucket checkpoint mirroring + atomic winner publish).
- **Textbook 50/50 Long-Context Mix (`~50.6%` genuine `>=4K` RoPE attention, all families `<3.5x` cumulative views):**
  - `long_code_8k_v1` (**`0.42`**, `680M` 100% unseen `4K–32K` docs extracted from unused `fresh_code` + `pretrain_v4_fim` shards: `47.6% >=8K`, `18.0% 6K–8K`, `34.4% 4K–6K`; `<1.0x` epoch; `fim_rate=0.0` for unbroken 8K left-to-right context)
  - `fresh_code` (`0.18`, unseen shards, random FIM `0.5` — protects `<=2K` short context)
  - `pretrain_v4_fim` (`0.12`, unseen shards, AST-FIM `0.5`)
  - `opencode_instruct` (`0.11`, `lossmask`)
  - `tool_chat_test` (`0.08`, `lossmask`)
  - `repo_4k_fim` (`0.05`, `lossmask`, `3.21x` cumulative `<4.0x`)
  - `math_prose_anneal` (`0.04`, `lossmask`, `3.42x` cumulative `<4.0x`)
- **Gate & Hard Archive Invariant:** Verify 4K + 8K needle-in-a-haystack + short-context (`<=2K`) non-regression. **Permanently archive `stage25-8k-winner` pre-SFT base (`~3.88 GB` FP32 safetensors)** — required as the clean fork point for post-release Option A `3.05B` FlexOlmo MoE expansion.

---

## 3. Stage 3A — Pure-BF16 Coding & Agentic SFT (`250M` Tokens)

- **Runner:** `orrery-zero/hf_cloud/run_stage3a_sft.py` (pure BF16 with `--sr-bf16-weights --sr-bf16-include-embeddings`, NO FP8; `seq_len=4096`, `batch_size=8`, `grad_accum=4` = `131,072 tok/step`; `--optim-state-dtype fp32`, `--muon-lr 1.5e-4 --adam-lr 6e-5`, `--weight-decay 0.02`, `--schedule wsd --warmup 60 --decay-frac 0.80`).
- **7-Family Coding-First SFT Mix (15% anti-forgetting replay; `<=2.2x` megapack cap, `<=2.4x` overall small-slice cap):**
  - `opencode_instruct` (`0.380`, `lossmask`)
  - `tool_chat_test` (`0.265`, JSON-fixed Hermes, `lossmask`)
  - `openmath_clean` (`0.100`, `lossmask`)
  - `fresh_code` (`0.100`, random FIM `0.5` — pretraining replay)
  - `stage3_teacher_megapack_v1` (`0.060`, `1.885x <= 2.2x` cap, `lossmask` — Pass 1+2+3 Apache-2.0 `Qwen3-Coder-30B-A3B` + `Qwen3-30B-A3B-Thinking` verified programmatically via `verify_pass3_pack.py`, cross-judged by independent `Qwen2.5-Coder-14B-Instruct`, hint-stripped, deduplicated, and 24-suite decontaminated via `stage3_teacher_merge_and_decon.py`)
  - `repo_4k_fim` (`0.050`, `lossmask` — multi-file replay)
  - `stage3_edges_code` (`0.045`, `2.36x`, `lossmask`)
- **Multi-Turn Guardrail (`arXiv:2612.36522` MOPD):** Grade single-turn and multi-turn agentic suites (`eval_tooluse.py`) separately; do not rely solely on offline multi-teacher SFT for multi-turn tool trajectories.

---

## 4. Stage 3C (`RED -> GREEN` Mining) -> Stage 3B (BF16 DPO) -> Stage 3D (MTP-D)

- **Stage 3C On-Policy Repair Mining (`orrery/stage3c_red_green_miner.py`):**
  - 3-round `Attempt 1 -> real stderr -> Attempt 2/3` mining with static AST anti-cheat pre-filter, separate `candidate.py`, isolated `python -I -S -X utf8` runner with per-run 128-bit nonce result files, pinned CPU/RAM/timeout ceilings (`infra_error` strictly separated from `model_fail`), and hidden held-out assertions.
  - Outcome-only rewards: never apply direct penalty pressure inside `<think>` (preserves CoT monitorability).
- **Stage 3B BF16 DPO (`orrery-zero/hf_cloud/run_stage3b_and_3d.py` -> `orrery/posttrain_preferences.py`):**
  - Key flags: `--allow-agent-markers --lr-schedule cosine --max-length 2048 --max-records 25000 --max-pairs-per-prompt 4 --max-validation-examples 1000 --batch-size 4 --grad-accum 8 --lr 5e-7 --beta 0.1 --warmup 30 --steps 450`.
  - Dataset: Pass 1+2+3 cross-judged, case-insensitive prompt-disjoint, 24-suite decontaminated pairs (`13,651+` unique train / `685+` val) merged with Stage 3C on-policy `RED -> GREEN` pairs.
  - Optional `15% Stage 3A + 85% Stage 3B` linear soup gate (`orrery/average_checkpoints.py`) if DPO trades any FIM or coding `pass@1`.
- **Stage 3D Post-Hoc MTP-D Self-Distillation (`orrery-zero/ladder/train_mtp_head_posthoc.py`):**
  - `60M` tokens (`--seq-len 2048 --batch-size 8 --grad-accum 2 --lr 1e-3 --dtype bfloat16 --amp bf16 --self-distill-alpha 0.5 --self-distill-temp 1.0`).
  - Uses a **pre-interleaved 5-family shard** (`65M` shuffled whole docs: `50%` unseen `fresh_code`, `20%` `opencode_instruct`, `15%` `tool_chat_test`, `10%` `stage3_teacher_megapack_v1`, `5%` `repo_4k_fim`) so sequential `PinnedShardLoader` trains balanced code + FIM + Hermes chat/tool drafting from step 1.
  - Verifies exact frozen-trunk SHA-256 bit-identity (`trunk_unchanged: true`) and benchmarks speedup via `orrery-zero/eval/mtp_speculative_bench.py`.

---

## 5. Stage 3E (Export & Quants) -> Stage 3F (Pentest) -> Stage 3G (Release Bundle)

- **Tokenizer Swap:** Package HF release with `tok32k_ml_v2r2_release` (`post_processor=None`, `add_bos_token=False`, `special=false` on IDs `16–21`, `generation_config.json` with `eos_token_id: [5, 2]`) and stamp the current `orrery.formats.CHAT_TEMPLATE_JINJA` (with Qwen3-style `enable_thinking=True/False` toggle and `reasoning_content` support) into the staged release `chat_template.jinja` and `tokenizer_config.json` (never mutating the source `tok32k_ml_v2r2_release` directory).
- **GGUF Export & ResFormer Protection (`orrery/export_gguf.py`):**
  - Calibrate `llama-imatrix` using augmented 8K calibration (`orrery_imatrix_calib_v2_8k.txt`, covering multi-file `<|file_sep|>`, multi-turn Hermes `<tool_call>`/`<tool_response>`, closed `<think>`, FIM, and Pass 3 investigative repair).
  - Export F16 and quantize `Q8_0`, `Q6_K`, and `Q4_K_M` with automatic ResFormer `--tensor-type` protection (`blk.0.attn_v.weight=f16` + high-$|\lambda_\ell|$ upper `attn_v=q8_0`) and gate via `quant_release_gate.py`.
- **Stage 3F Multi-Pillar Post-Quant Pentest (`orrery/eval_stage3f_pentest.py`):**
  - Run all 15 probes across `BF16` + `Q8_0`/`Q6_K`/`Q4_K_M`: dual-mode raw IDE FIM + multi-turn Hermes tool-calling, post-error recovery, nonexistent-tool refusal, JSON field grounding, unexpected-script/token-glitch scanning across CUDA/ROCm/Vulkan, and fail-closed baseline regression diff.
- **Stage 3G Public Release Bundle:** Full Stage 1 -> 3E progression table, 3-GPU benchmark matrix (CUDA, ROCm/Vulkan, 6 GB laptop + MTP + `ngram-simple`), 24-suite decon receipts, `quant_release_gate.json` McNemar receipts, SHA-256 checksums, and zero-patch HF/`console.py` + `qwen3.attention.value_residual` runtime quickstarts.
