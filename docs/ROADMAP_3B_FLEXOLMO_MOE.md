# Orrery Zero 1B Research Upgrades & Post-Release 3B FlexOlmo MoE Roadmap

This roadmap records the verified research upgrades incorporated into **Orrery Zero 1B** (`zero-core-1b-gqa`, `968.97M` tied dense-GQA with ResFormer value residuals) and the selected post-release expansion path to **Orrery 3B** via **Option A: Full FlexOlmo `3.05B` Domain-Expert MoE**.

---

## 1. Research Upgrades Integrated Into Orrery Zero 1B

1. **FP32 RoPE Verification (`arXiv:2411.13476`):**
   - Verified `RotaryEmbedding._cos_cache` / `_sin_cache` remain strictly FP32 in `orrery/modeling_orrery.py`, avoiding BF16 relative-position breakdown during Stage 2.5 `8K` (`rope_theta=150,000`) and future `16K` context extension.
2. **Stage 3D Post-Hoc MTP-D Frozen-Trunk Self-Distillation (`arXiv:2603.23911`):**
   - Added chunked frozen-trunk KL self-distillation (`--self-distill-alpha`, `--self-distill-temp`) to `orrery-zero/ladder/train_mtp_head_posthoc.py`, preserving exact frozen-trunk SHA-256 bit-identity while training speculative draft heads.
3. **ResFormer `9.31×` Value-Residual Quantization Protection (`orrery/export_gguf.py`):**
   - Because upper layers learn negative value-residual scalars ($\lambda_\ell \in [-1.23, -2.05]$), layer-0 value quantization noise in $v_\ell \leftarrow \lambda_\ell v_\ell + (1 - \lambda_\ell) v_0$ is amplified by $(1 - \lambda_\ell)^2 \approx 9.31\times$.
   - `export_orrery_to_gguf` (`resformer_quantize_tensor_types`) automatically pins `blk.0.attn_v.weight=f16` (`+1 MB`) and high-amplification upper `blk.*.attn_v.weight=q8_0` (`|1 - \lambda_\ell| \ge 1.5` or `|\lambda_\ell| \ge 1.0`) via `llama-quantize --tensor-type`, alongside `--imatrix` wiring.
4. **NariQ-Aware Augmented 8K ImAtrix Calibration (`orrery-zero/factory/build_imatrix_calib_v2.py`):**
   - Augments the base calibration corpus with authentic multi-file `<|file_sep|>` repo blocks, multi-turn Hermes `<tool_call>`/`<tool_response>`, closed-`<think>` traces, and FIM boundary blocks to protect low-bit (`Q4_K_M`, `Q6_K`) long-horizon tool calling and multi-file code quality.
5. **Single-Document Variance Cap & WSM Checkpoint Averaging:**
   - `orrery/eval_val_by_lang.py`: single-pass `--max-doc-tokens 2048` cap emitting `overall_capped_clean` (excluding `hex_blob` and `data_table/numeric`, with `max_doc_token_share` and Herfindahl `effective_docs_neff`), equal-weight `overall_macro_clean`, `--rank-by`, and `--average-mode`.
   - `orrery/average_checkpoints.py`: WSM Theorem 3.1 (`arXiv:2507.17634`) modes (`wsm-linear`, `wsm-1sqrt`, `wsm-sqrt`) over uniform or irregular `committed_tokens` grids, plus benign Hugging Face `transformers` metadata canonicalization while strictly enforcing architectural keys and `tokenizer.json` SHA-256.
6. **Stage 3A Anti-Forgetting Replay & Offline SFT Epoch Cap:**
   - Reserves `15%` pretraining replay (`fresh_code` + `repo_4k_fim`, `arXiv:2401.05605`) inside Stage 3A SFT and caps repeated offline SFT slices at `<= 2.4×` epochs (*On Teacher Hacking*, `arXiv:2502.02671`).
   - `orrery-zero/factory/stage3_teacher_merge_and_decon.py`: cross-model critic `FAIL` pruning, meta-prompt leak dropping, inline `# BUG:`/`// BUG:` answer-hint stripping, exact deduplication, prompt-disjoint DPO splitting, and 24-suite canonical 13-gram decontamination.
7. **Opt-In Narrow-GQA FP8 Filter (`--ocp-fp8-skip-narrow-kv`):**
   - Keeps narrow GQA `k_proj` / `v_proj` (`min(in, out) < 1024`, below FP8 roofline ridge point; TorchTitan `#1207`) in BF16 under `--ocp-fp8-linear` while retaining large `q_proj`/`o_proj`/SwiGLU projections in OCP FP8.
8. **Alignment, Anti-Cheat Mining & Serving Hygiene (Anthropic / Google DeepMind / OpenAI 2025–2026):**
   - **Anti-Cheat Hardened Sandboxes & Outcome-Only Rewards:** Stage 3C on-policy mining validates completions against hidden/randomized tests + AST anti-cheat checks under pinned CPU/RAM/timeout budgets (eliminating evaluation infrastructure noise and reward-hacking generalization). Rewards apply strictly to verifiable outcomes and final responses — never penalizing `<think>` directly (preserving CoT monitorability) while favoring correct concise traces over flat length penalties.
   - **Investigative Multi-Turn Repair & Surgical Edit Craft:** Stage 3 SFT/DPO explicitly trains 4–6 turn `Fail → Search/Read → Pivot → Patch → Verify` root-cause debugging, whitespace-exact `apply_patch` / unified diffs, clean multi-file `<|file_sep|>` debugging, honest "check before guessing" anti-hallucination calibration, and multi-turn `RED → GREEN` on-policy repair mining (evaluated via `orrery/evaluate_coding_repair_loop.py`).
   - **Checkpoint Souping & Dual-Mode Release Gating:** Evaluates `final` vs `uniform` vs WSM checkpoint averaging at Stage 2 Gate and optional SFT/DPO linear souping at Stage 3B Gate; Stage 3E/3F verifies both raw IDE FIM (`<|fim_prefix|><|fim_suffix|><|fim_middle|>`) and multi-turn Hermes tool-use across `BF16`, `Q8_0`, `Q6_K`, and `Q4_K_M`, scans for unexpected-script/token-corruption glitches across CUDA/ROCm/Vulkan, verifies short-context (`<=2K`) RoPE parity, and runs multi-turn post-error recovery replays with an independent grader.

---

## 2. Next Milestone (Post-1B Release): Option A — Full FlexOlmo `3.05B` Domain-Expert MoE

### Growth Prerequisite
- Archive the **Stage 2.5 8K pre-SFT base weights** (`~1.9 GB` BF16 safetensors, prior to SFT, DPO, and MTP). All 3B growth starts from this pre-SFT base so post-growth specialization stays clean, followed by re-running the verified Stage 3A → 3B/3C → 3D pipeline on the 3B checkpoint.

### Architecture & Function-Preserving Expansion
- Expand `zero-core-1b-gqa` (`969M` total, `692M` SwiGLU FFN across 20 layers) via `orrery/grow_model.py --num-experts 3 --top-k 2`:
  - **`3.05B` total parameters:** `969M` frozen shared trunk/FFN (`shared_expert`) + `3 × 692M` full-width routed experts (`0.0` step-0 logit difference verified by `orrery/verify_coder_growth.py`).
  - **Incremental `N → N+k` Expert Appending (`orrery/grow_model.py --append-experts`):** Ship the `3.05B` (`3`-expert) model first, then bolt on additional specialist experts later (`3 → 4/5/8/...`) while preserving `shared_expert`, existing `experts[0..N-1]`, and `router.weight[:N]` bit-identically (train only the new expert(s) with `--train-expert` + `merge_experts` + router calibration; zero retraining of prior experts).
  - **Fine-Grained Narrower Routed Experts (`orrery/grow_model.py --expert-intermediate-size F`):** Optional Qwen3/DeepSeek-style finer granularity (`F = 3072` half-width `346M`/expert or `F = 1536` quarter-width `173M`/expert, keeping the trained `6144` dense FFN intact in `shared_expert` with `0.0` step-0 logit diff and direct `glm4moe` GGUF export via `expert_shared_count = shared_ff // F`, e.g., `12 × 1536` = `3.05B` total / `1.31B` active at `top-2`, or `16 × 1536` = `3.74B` total / `~2.3 GB` `Q4_K_M` for 6 GB laptops).
  - Keep `use_engram=False`, `num_recursions=1`, `logit_softcap=0.0` for clean GGUF exportability.
- **Optional v2/3B Architectural Upgrade (`MHAR`, `arXiv:2607.27230`):** broadcast `blk.1..19.attn_v_residual.weight` from `[1]` to `[4]` (one scalar per KV head, `+57` floats, step-0 bit-exact, `-0.063` nats at 1B) once `export_gguf.py` and llama.cpp/Sonder-Inference value-residual patch support `[4]`-vector lambdas.

### Training Recipe — Strong `6.5B`-Token Budget (Dual 16 GB Local GPUs, `$0` Cloud)
- **Why FlexOlmo over cross-host VRAM pooling:** Across two 16 GB heterogeneous consumer GPUs (CUDA + ROCm over 1 GbE), ZeRO-3/FSDP stalls (`11.4×` slowdown over non-P2P consumer PCIe) and pipeline pooling incurs `40–60%` bubble + speed-mismatch loss. By contrast, `--train-expert` with `offload_inactive_experts=True` fits comfortably in 16 GB VRAM on each GPU and lets two machines train two distinct specialist experts in parallel with **`0%` sync overhead**:
  1. **Expert 0 (`2.0B` tok):** Systems / Rust / C++ / C# / Shell (`AST-FIM` + Mellum boundary healing + `best_fit` packing).
  2. **Expert 1 (`2.0B` tok):** Python / TypeScript / Web / Data (`AST-FIM` + multi-file repo context).
  3. **Expert 2 (`2.0B` tok):** Agents / Tool-Use / Math / Reasoning (`Rho-1` excess-loss token selection `arXiv:2404.07965` + closed-`<think>` + context-lean tool discovery, programmatic code filtering, concrete tool-use examples, and deliberative `<think>` boundary checks).
  4. **Joint Router & Output Calibration (`0.5B` tok):** `--tune sparse-expert-outputs` (`orrery/sparse_adapters.py`, `692M` trainable `down_proj` + routers; fits in 16 GB VRAM).
  5. **Post-Training (`Stage 3` Two-Phase RLVR + QAT):**
     - Stage 3A SFT (`<= 2.2×` epoch cap + `15%` replay).
     - **Phase 1 Capability RLVR:** `ZPPO` in-prompt `BCQ`/`NCQ` candidate pairs + `Dr.GRPO` + `VeRPO` dense compiler/test rewards + `VIGOR` 2-rollout variance pruning on hardened anti-cheat sandboxes (outcome-only rewards; never penalize `<think>` tokens directly; favor correct concise reasoning traces).
     - **Phase 2 Behavioral Shaping:** short DPO pass for honesty, boundary respect, concise stopping, and zero sycophancy/overcaution.
     - **4-Bit QAT Polish (Gemma 3/4 pattern):** short quantization-aware polish pass prior to GGUF export to recover `95%+` of full-precision accuracy in `Q4_K_M` (`~1.9 GB`, ideal for 6 GB consumer laptops).
     - **Stage 3D MTP-D Draft Head:** empirically benchmark `batch_size=1` MoE expert-bandwidth overhead vs. draft acceptance rate before enabling speculative decoding by default (Gemma 4 MoE bandwidth caveat).
- **Memory & Throughput Stack:** `BF16-SR` + `NorMuon` (`6.04–7.72 GiB` static VRAM), `--ocp-fp8-skip-narrow-kv`, and optional async pinned-DDR5 activation checkpointing (`+1.9%` overhead) for 16K context on 16 GB cards.

### Pre-Launch Seams & Inference/Eval Follow-Ups
1. **GGUF Export Seam:** `orrery/export_gguf.py` now emits `glm4moe.attention.value_residual=True`, `blk.{il}.attn_v_residual.weight`, and ResFormer `blk.0.attn_v=f16` + high-$|\lambda_\ell|$ `q8_0` quant protection for both full-width and fine-grained `FlexOlmoMoEFFN` checkpoints; remaining C++ seam is wiring `glm4moe.attention.value_residual` in Sonder-Inference's `glm4moe` graph builder (mirroring SI patch `0004` for `qwen3`).
2. **Inference Runtime Upgrades:** Value-norm `LaProx` KV eviction ($\|\lambda_\ell v_\ell + (1-\lambda_\ell)v_0\|_2$) + `<|file_sep|>` sink pinning + `TurboQuant` (~3-bit unbiased PolarQuant+QJL KV compression for `16K–32K` on 6–16 GB cards), plus zero-VRAM CPU `REST` / `Session-Local Drafting` / `Token Recycling` overlapped with GPU tree verification, and cross-backend token-glitch checks.
3. **Evaluation Suite Refresh:** Sync the evaluation Space to current `orrery/` (unlocking `seq_len=16384`, `mxfp8`, `polar_express`, `best_fit`), pin container CPU/RAM/timeout ceilings consistently, and add `CrossCodeEval`, `CRUXEval-X`, `SpaghettiCodeBench`, and multi-turn post-error tool-replay probes alongside `overall_capped_clean` and `overall_macro_clean`.

*(Cloud-only alternative for future reference: **Option B — Dense 1B → Dense 3.0B** via `orrery/grow_dense_core.py` extended for `attn_value_residual=True`, `15B` 4K + `1.5B` 8K + Stage 3 on 96 GB cloud hardware.)*
