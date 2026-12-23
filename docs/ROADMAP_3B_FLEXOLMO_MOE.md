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
8. **Alignment, Anti-Cheat Mining, Multi-Teacher & Seed-Noise Hygiene (2025–2026):**
   - **Anti-Cheat Hardened Sandboxes & Outcome-Only Rewards:** Stage 3C on-policy mining validates completions against hidden/randomized tests + AST anti-cheat checks under pinned CPU/RAM/timeout budgets (eliminating evaluation infrastructure noise and reward-hacking generalization). Rewards apply strictly to verifiable outcomes and final responses — never penalizing `<think>` directly (preserving CoT monitorability) while favoring correct concise traces over flat length penalties.
   - **Multi-Teacher Divergence & Capability Discipline (`arXiv:2612.36522`, `arXiv:2612.25872`, `arXiv:2612.30317`):** Because multi-teacher consolidation diverges sharply on multi-turn agentic tasks (`MOPD`), Stage 3 requires on-policy Stage 3C `RED -> GREEN` multi-turn repair mining and grades single-turn vs. multi-turn suites separately. Formatting stays in stop tokens/constrained decoding rather than gradient-free weight-space steering (`Format-Content Split`), and small proxy ladder winners (e.g., 62M `ReLU²`) require `>=2–3` seeds rather than within-run checkpoint spread (`Seed Noise`).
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
  - **Nested Memory-Tier Sub-Models (`Nested-MoE`, `arXiv:2612.37744`):** Backward expert ordering and verifier-protected joint distillation allow one fine-grained MoE to slice cleanly into strictly nested intact-expert sub-models spanning `6/8/16/24 GB` VRAM tiers.
  - **Post-Hoc Gated Loop Transformer Adaptation (`GLM-5.4` pattern):** Continued-training adaptation splitting a pretrained base into `Prelude -> Shared Middle Loop (2 passes) -> Coda` (`+40%` effective depth at `0` extra weight VRAM) with zero-initialized per-token progressive update gates and Pass-1 KV cache reuse + `128`-token local Pass-2 sliding window — queued as an additive path on archived `stage25-8k-winner` / 3B MoE once `llama.cpp` standardizes native loop GGUF serving.
  - Keep `use_engram=False`, `num_recursions=1` (until loop GGUF serving matures), `logit_softcap=0.0` for clean GGUF exportability.
- **Optional v2/3B Architectural Upgrade (`MHAR`, `arXiv:2607.27230`):** broadcast `blk.1..19.attn_v_residual.weight` from `[1]` to `[4]` (one scalar per KV head, `+57` floats, step-0 bit-exact, `-0.063` nats at 1B) once `export_gguf.py` and llama.cpp/Sonder-Inference value-residual patch support `[4]`-vector lambdas.

### Training Recipe — Strong `6.5B`-Token Budget (Dual 16 GB Local GPUs, `$0` Cloud)
- **Why FlexOlmo over cross-host VRAM pooling:** Across two 16 GB heterogeneous consumer GPUs (CUDA + ROCm over 1 GbE), ZeRO-3/FSDP stalls (`11.4×` slowdown over non-P2P consumer PCIe) and pipeline pooling incurs `40–60%` bubble + speed-mismatch loss. By contrast, `--train-expert` with `offload_inactive_experts=True` fits comfortably in 16 GB VRAM on each GPU and lets two machines train two distinct specialist experts in parallel with **`0%` sync overhead**:
  1. **Expert 0 (`2.0B` tok):** Systems / Rust / C++ / C# / Shell (`AST-FIM` + Mellum boundary healing + `best_fit` packing).
  2. **Expert 1 (`2.0B` tok):** Python / TypeScript / Web / Data (`AST-FIM` + multi-file repo context).
  3. **Expert 2 (`2.0B` tok):** Agents / Tool-Use / Math / Reasoning (`Rho-1` excess-loss token selection `arXiv:2404.07965` + closed-`<think>` + context-lean tool discovery, programmatic code filtering, concrete tool-use examples, deliberative `<think>` boundary checks, **SMAT `arXiv:2612.34628` shared-board curation & team-lifecycle tool calls** [`board_update`, `board_prune`, `spawn_peer`, `pause_self`, `resume_peer`, `retire_self`], and optional Brier-score calibration loss for act-or-escalate routing).
  4. **Joint Router & Output Calibration (`0.5B` tok):** `--tune sparse-expert-outputs` (`orrery/sparse_adapters.py`, `692M` trainable `down_proj` + routers; fits in 16 GB VRAM).
  5. **Post-Training (`Stage 3` Two-Phase RLVR + QAT):**
     - Stage 3A SFT (`<= 2.2×` epoch cap + `15%` replay).
     - **Phase 1 Capability RLVR:** `ZPPO` in-prompt `BCQ`/`NCQ` candidate pairs + `Dr.GRPO` + `VeRPO` dense compiler/test rewards + `VIGOR` 2-rollout variance pruning on hardened anti-cheat sandboxes (outcome-only rewards; never penalize `<think>` tokens directly; favor correct concise reasoning traces).
     - **Phase 2 Behavioral Shaping:** short DPO pass for honesty, boundary respect, concise stopping, and zero sycophancy/overcaution.
     - **4-Bit QAT Polish (Gemma 3/4 pattern):** short quantization-aware polish pass prior to GGUF export to recover `95%+` of full-precision accuracy in `Q4_K_M` (`~1.9 GB`, ideal for 6 GB consumer laptops).
     - **Stage 3D MTP-D Draft Head:** empirically benchmark `batch_size=1` MoE expert-bandwidth overhead vs. draft acceptance rate before enabling speculative decoding by default (Gemma 4 MoE bandwidth caveat).
- **Memory & Throughput Stack:** `BF16-SR` + `NorMuon` (`6.04–7.72 GiB` static VRAM; evaluate **`MUON-RT` `arXiv:2610.41104`** momentum-free EMA-displacement Muon for `-27%` optimizer memory and `+5.4 pts` on local 16 GB SDFT/SDPO self-distillation), `--ocp-fp8-skip-narrow-kv`, and optional async pinned-DDR5 activation checkpointing (`+1.9%` overhead) for 16K context on 16 GB cards.

### Pre-Launch Seams & Inference/Eval Follow-Ups
1. **GGUF Export Seam:** `orrery/export_gguf.py` now emits `glm4moe.attention.value_residual=True`, `blk.{il}.attn_v_residual.weight`, and ResFormer `blk.0.attn_v=f16` + high-$|\lambda_\ell|$ `q8_0` quant protection for both full-width and fine-grained `FlexOlmoMoEFFN` checkpoints; remaining C++ seam is wiring `glm4moe.attention.value_residual` in Sonder-Inference's `glm4moe` graph builder (mirroring SI patch `0004` for `qwen3`).
2. **Inference Runtime Upgrades:** Value-norm `LaProx` KV eviction ($\|\lambda_\ell v_\ell + (1-\lambda_\ell)v_0\|_2$) + `<|file_sep|>` sink pinning + `TurboQuant` (~3-bit unbiased PolarQuant+QJL KV compression for `16K–32K` on 6–16 GB cards), **`StrideKV` (`arXiv:2612.35527`)** periodic `s=2` CPU-offloaded KV reuse (`+34–66%` batched long-context throughput for `--device both` hybrid serving & Hybrid SMAT worker pools), training-free **`SAND` (`arXiv:2612.35187`)** steerable activation-nudge adaptive `<think>` triggering (`87–104%` thinking gain with `-41%` tokens on 1B–1.7B), **calibrated act-or-escalate decision routing** (post-hoc temperature/Platt scaling on single-pass routing logits), plus zero-VRAM CPU `REST` / `Session-Local Drafting` / `Token Recycling` overlapped with GPU tree verification, and cross-backend token-glitch checks.
3. **Evaluation Suite Refresh:** Sync the evaluation Space to current `orrery/` (unlocking `seq_len=16384`, `mxfp8`, `polar_express`, `best_fit`), pin container CPU/RAM/timeout ceilings consistently, and add `CrossCodeEval`, `CRUXEval-X`, `SpaghettiCodeBench`, and multi-turn post-error tool-replay probes alongside `overall_capped_clean` and `overall_macro_clean`.

---

## 3. Phase 2 (Post-3B Base): Bounded Verifier-Grounded RSI & Hybrid SMAT

1. **Level 1 — FlexOlmo Expert Self-Repair Flywheel (`$0` Local Overnight Loop):**
   - Run multi-turn `read_file -> search_code -> apply_patch -> run_tests` repair loops (`orrery/stage3c_red_green_miner.py` + pinned sandboxes + hidden/randomized tests + AST anti-cheat) on clean 24-suite-decontaminated bug-injected repos across Python/Rust/C++/TS/Go.
   - Harvest verified `RED -> GREEN` recoveries and compiler/profiler-verified speedups into on-policy `VeRPO`/`Dr.GRPO`/`DPO` updates (plus **`MUON-RT` `2610.41104`** SDFT and **`CoSD` `2612.35151`** contrastive self-distillation from real IDE user follow-up corrections) targeting **only Expert 2** or a fresh **Expert 3** (`grow_model.py --append-experts`) so Experts 0–2 cannot regress.
   - Promote checkpoints ONLY when strictly beating prior baselines on **frozen, immutable held-out gates** (`HumanEval+`, `MBPP+`, `CrossCodeEval`, `eval_tooluse`, `eval_stage3f_pentest`; strict contamination rejection per **`PostTrainBench-Pro` `arXiv:2612.33171`**), refreshing with external/teacher data whenever `pass@k` plateaus at `0%`.
2. **Level 2 — Automated Kernel & Multi-Seed 62M Ladder Search (`RSI-Kernel` `arXiv:2612.33075`):**
   - Decoupled two-loop search (separating kernel edits, mechanism evidence, and conditional search policy) over Triton/HIP kernels, CUDA/HIP/Vulkan fused ResFormer + 4-bit blockwise quantized kernels, data filters, and multi-seed (`>=2–3` seeds per `2612.30317`) 62M ladder architectures — strictly gated by `pytest`, `<1e-4` FP32 parity, live `tok/s`, 62M `val_bpb`/`lang_macro`, and mandatory human PR review.
3. **Hybrid SMAT Local Worker Pools (`arXiv:2612.34628`):**
   - Editable/prunable shared-context boards + worker-level `spawn`/`pause`/`resume`/`retire` primitives guarded by hard RAM/concurrency semaphores, pairing batched `$0` local Orrery 1B/3B workers (sharing KV prefix of the curated board across isolated git worktrees + `<5ms` calibrated act-or-escalate routing) with stronger planner/reviewer tiers.

---

## 4. 2026-12-23 Research Sweep, Bio-Inspired Upgrades & Measured Stage 2 Audits

### Measured `stage2-winner` (`s17050`, `6.305B` tok) Audits
- **ResFormer `value_lam` amplification increased `9.31×` → `17.58×`:** Upper layers reached `-2.3966` (L15), `-2.1182` (L16), `-3.1478` (L17), **`-3.1933` (L18)**, `-2.9883` (L19). Keep `blk.0.attn_v.weight=f16` and verify `blk.17–19` `f16` vs `q8_0` at Stage 3E `Q4_K_M`.
- **Residual / norm outliers (`HadaSmooth` risk check, `arXiv:2612.31016`):** `model.trunk.0.attn_norm.weight` `max=6.002` (`mean=1.323`), `model.norm.weight` `max=3.312` (`mean=0.405`), `model.trunk.0.mixer.o_proj.weight` row norm `max=7.863` vs `med=2.764` (`2.85×`), `embed_tokens` `max=14.805` vs `med=7.080` (`2.09×`). Mixing Muon (trunk) + AdamW (embeddings/`lm_head`) can create incoherent feedback driving residual outliers — test zero-overhead Kronecker Hadamard folding on `62M ladder` -> `3B MoE`.
- **Small-block Muon audit (`arXiv:2612.08388`):** `40` non-embed matrices (`k_proj`/`v_proj`, `(512, 2048)`, `frob=99.5–127.0`) have `min_dim < 1024`; audit per-expert/per-head Newton-Schulz precision (`fp32` vs `bf16`) before launching `3.05B` FlexOlmo MoE so QK-norm cannot mask silent small-block divergence.

### Queued Post-1B Upgrades (`3.05B` FlexOlmo MoE, `62M` Ladder, & Phase 2 CLS)
- **CLS Episodic Buffer + `FOREVER` Replay (`McClelland et al. 1995`, `arXiv:2601.03938`):** Fast retrieval/episodic store (verified `RED -> GREEN` repairs, `CoSD` user corrections, new repo APIs) consolidated overnight into `Expert 2` / appended `Expert 3` with `shared_expert` + core Experts `0–1` frozen, scheduled by cumulative L2 weight movement mapped to Ebbinghaus intervals (plus sharp-wave-ripple failure oversampling and AST bug-injection "REM" self-play).
- **Zero-Arch-Change Bio-Inspired Priorities:** Predictive coding (`Rho-1` excess-loss token selection), entropy/margin-driven `SAND` `<think>` + basal-ganglia Go/No-Go `act-or-escalate` routing (`Consistency Is Not Correction`, `arXiv:2611.21651`), causal tool-call suppression probing (`arXiv:2610.09624`), and cerebellar fast compile/AST pre-check before edits. Skip SNNs and unbounded per-token online SGD.
- **Looped / Attention / Optimizer Ablations (`62M` multi-seed ladder):**
  - **Recurloop Transformer (`arXiv:2612.03907`, `zgcagi/Recurloop`):** Gated RMS-rescaled two-stream feedback + parallel per-pass KV cache (`2.39×` FLOP eff vs plain looped baseline; caveats: per-pass KV memory, `87–93%` decode speed, custom GGUF patch) — ablate against `GLM-5.4` gated middle-loop.
  - **`SATFormer` (verify arXiv ID before citing) & `QK-MAP` (`arXiv:2611.10560`):** Context-dependent gated early value residuals (replacing runaway static `value_lam`) and magnitude-preserving phase QK-norm for long-context contrast.
  - **`MuonGS` (`arXiv:2610.37647`), delayed WD (`arXiv:2611.17876`), `LinMix` (`arXiv:2610.37390`, +46% rel MBPP), `ZIP-SR` (`arXiv:2610.12444`, `a2o-labs/zipsr-adamw` — AdamW states only; skip SR inside Muon orthogonalization).**
- **3B MoE Serving, Quantization & RLVR Tooling:**
  - **`FEED` (`arXiv:2612.29854`) + `RTAQ` (`arXiv:2611.37751`):** Router-normal MoE calibration tokens + pinning ~2% termination-aware experts (`</think>`) to prevent unclosed traces in low-bit MoE quants; **`RFS` (`arXiv:2612.00568`) + Compute-Optimal QAT (`arXiv:2509.22935`)** for 4-bit QAT cooldown sizing.
  - **`TheTom/llama-cpp-turboquant` (MIT, `turbo2/3/4` KV cache) + `EfficientMoE/MoE-Infinity` (async expert prefetch) + `llama.cpp` `--spec-draft-p-min` + `ngram-mod` stacking** (benchmark `ngram-mod` immediately at Stage 3E!).
  - **`lasgroup/SDPO` (Apache-2.0) + `OG-OPSD` (`arXiv:2610.05070`) + `SteerDistill` (`arXiv:2611.13410`)** for dense token-level RLVR/self-distillation without Unsloth/vLLM hard deps.
  - **`SWE-bench/SWE-smith` + `Bill1235813/PDB` + `EnvAudit` guard:** Always gate repo repair tasks with hidden assertions + line coverage + AST anti-cheat (`EnvAudit` flags ~1 in 14 SWE-smith "solves" as false positives).
  - **Stage 3F `Q4_K_M` silent-failure validation:** Explicitly probe Hermes metadata/line-prefix confusion and dropped required args while reporting success.


*(Cloud-only alternative for future reference: **Option B — Dense 1B → Dense 3.0B** via `orrery/grow_dense_core.py` extended for `attn_value_residual=True`, `15B` 4K + `1.5B` 8K + Stage 3 on 96 GB cloud hardware.)*
