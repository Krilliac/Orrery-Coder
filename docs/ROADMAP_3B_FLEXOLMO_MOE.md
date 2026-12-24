# Orrery Zero 1B Research Upgrades & Post-Release 3B FlexOlmo MoE Roadmap

This roadmap records the verified research upgrades incorporated into **Orrery Zero 1B** (`zero-core-1b-gqa`, `968.97M` tied dense-GQA with ResFormer value residuals) and the selected post-release expansion path to **Orrery 3B** via **Option A: Full FlexOlmo `3.05B` Domain-Expert MoE**.

---

## 1. Research Upgrades Integrated Into Orrery Zero 1B

1. **FP32 RoPE Verification (`arXiv:2411.13476`):**
   - Both `RotaryEmbedding._cos_cache` / `_sin_cache` (plus `RotaryEmbedding.forward` / `_rope_tables` outputs) AND the `apply_rope` rotary multiply-add now execute strictly in FP32 in `orrery/modeling_orrery.py` (casting back to `x.dtype` only after rotation, without BF16/FP16 table truncation), avoiding relative-position breakdown during Stage 2.5 `8K` (`rope_theta=150,000`) and future `16K–32K` context extension.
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
- Expand `zero-core-1b-gqa` (`968.97M` total, `692.06M` SwiGLU FFN across 20 layers, `intermediate_size=5632`) via streaming `orrery/stream_grow_coder.py --no-engram --num-experts 3 --top-k 2` (or `orrery/grow_model.py` for small models):
  - **`3.05B` total parameters (`3x1`):** `969M` frozen shared trunk/FFN (`shared_expert`) + `3 × 692.06M` full-width routed experts (`0.0` step-0 logit difference verified by `orrery/verify_coder_growth.py`).
  - **Streaming `N → N+k` Expert Appending (`orrery/stream_grow_coder.py --append-experts`):** Ship `3x1` first, then progressively append specialist experts (`3x1 → [5x1] → 6x1 → 9x1 → 12x1 → 16x1`) in bounded `<= 8 MiB` host RAM (safe on 31 GB workstations; preserves per-tensor dtypes including FP32 `value_lam` inside BF16 checkpoints, `shared_expert`, existing `experts[0..N-1]`, and `router.weight[:N]` bit-identically).
  - **Dead-Expert Starvation Fix (`--train-expert-force-route`):** When training newly appended experts (`idx >= 3`) behind already-trained router rows at `N >= 6` with `top_k=2`, zero-initialized router rows otherwise lose `top-2` and starve of gradients. Pass `--train-expert <idx> --train-expert-force-route` (fixed `1 / top_k` branch weight during single-expert training, `train_router=False`), then splice via streaming `orrery/merge_experts.py --shard-mib 1024`, verify with `orrery/verify_coder_growth.py append-base` / `append-updates`, and calibrate routing via `--tune sparse-expert-outputs`.
  - **Fine-Grained Narrower Routed Experts (`--expert-intermediate-size F`):** Optional Qwen3/DeepSeek-style finer granularity (`F = 2816` half-width `346M`/expert or `F = 1408` quarter-width `173M`/expert, keeping the trained `5632` dense FFN intact in `shared_expert` with `0.0` step-0 logit diff and direct `glm4moe` GGUF export via `expert_shared_count = shared_ff // F`, e.g., `12 × 1408` = `3.05B` total / `1.31B` active at `top-2`).
  - **Nested Memory-Tier Sub-Models (`Nested-MoE`, `arXiv:2612.37744`):** Backward expert ordering and verifier-protected joint distillation allow one fine-grained MoE to slice cleanly into strictly nested intact-expert sub-models spanning `6/8/16/24 GB` VRAM tiers.
  - **Post-Hoc Gated Loop Transformer Adaptation (`GLM-5.4` pattern):** Continued-training adaptation splitting a pretrained base into `Prelude -> Shared Middle Loop (2 passes) -> Coda` (`+40%` effective depth at `0` extra weight VRAM) with zero-initialized per-token progressive update gates and Pass-1 KV cache reuse + `128`-token local Pass-2 sliding window — queued as an additive path on archived `stage25-8k-winner` / 3B MoE once `llama.cpp` standardizes native loop GGUF serving.
  - Keep `use_engram=False`, `num_recursions=1` (until loop GGUF serving matures), `logit_softcap=0.0` for clean GGUF exportability.

### Progressive Specialist Release Ladder (`3x1 → 6x1 → 9x1 → 12x1 → 16x1`, Max Local Ceiling)
All steps keep VRAM **flat** (`~6.0–7.7 GiB` static via `--train-expert` + `offload_inactive_experts=True`). Each full-width expert (`F=5632`) adds **`+692.06M` params** (`+1.384 GB` BF16 / `~+0.40 GB` `Q4_K_M`). Active params at `top-2` stay constant at **`2.35B`** (`1.66B` at `top-1`; **`1.31B`** with quarter-width `F=1408` equivalents):

| Release | Experts (`F=5632`) | Total Params | BF16 Size | Est. `Q4_K_M` | Target GPU Tier | Cum. New Tok (`2.0B`/exp + `0.5B` router/tier) | Est. Incremental Local Time (`$0`) | Recommended Specialists Added |
|---|---:|---:|---:|---:|---|---:|---|---|
| **`3x1`** *(Flagship 6 GB)* | `3` | `3.05B` | `6.09 GB` | `~1.9 GB` | `6 GB` laptop / `16 GB` | `6.5B` | `~4–5 days` | `E0` Systems (Rust/C++/C#), `E1` Python/TS/Web, `E2` Agents/Tools/Math |
| *`5x1` (Optional middle ground)* | *`5`* | *`4.43B`* | *`8.86 GB`* | *`~2.7 GB`* | *`6 GB` laptop (`16–32K` KV)* | *`11.0B`* | *`+~3 days`* | *`E3` Shell/DevOps/SQL/Infra, `E4` Debugging/Diffs/Tests* |
| **`6x1`** *(Balanced 6–8 GB)* | `6` | `5.12B` | `10.24 GB` | `~3.1 GB` | `6–8 GB` GPU | `13.0B` | `+~4–5 days` from `3x1` | `E3` Shell/DevOps/CI, `E4` SQL/Data/Schemas, `E5` Debugging/Diffs/Tests |
| **`9x1`** *(Sweet-spot 8 GB)* | `9` | `7.20B` | `14.39 GB` | `~4.3 GB` | `8 GB` GPU (`ctx=16K`) | `19.5B` | `+~4–5 days` from `6x1` | `E6` Go/Java/JVM, `E7` Security/Audit/Static-Analysis, `E8` Docs/Specs/Prose |
| **`12x1`** *(Workstation 16 GB)* | `12` | `9.27B` | `18.55 GB` | `~5.5 GB` | `12–16 GB` GPU (`--n-cpu-moe` on `6 GB`) | `26.0B` | `+~4–5 days` from `9x1` | `E9` Embedded/Shaders/GPU-Kernels, `E10` Frontend/UI/CSS/A11y, `E11` Formal/Math/Algorithms |
| **`16x1`** *(Local RAM Max)* | **`16`** | **`12.04B`** | **`24.08 GB`** | **`~7.1 GB`** | **`16 GB` GPU (`--n-cpu-moe` on `6 GB`)** | **`34.5B`** | **`+~5–6 days` from `12x1`** | `E12` Repo-Scale Refactor/Arch, `E13` Perf/Profiling/Sim, `E14` Multilingual/i18n, `E15` Self-Repair Flywheel (`RED→GREEN`) |

- **Hardware ceiling note (`Main: 31 GB / ~36 GB commit` + `Node1: 48 GB DDR5`):** `12x1` (`18.55 GB` BF16) leaves wide RAM margin on both hosts; **`16x1` (`24.08 GB` BF16)** is the hard single-host local RAM ceiling (`Main` needs unused desktop apps closed; `Node1` holds it comfortably; `20x1` = `29.6 GB` BF16 would push `Main` past safe commit headroom). Stage intermediate `9x1–16x1` BF16 checkpoints on a local volume with **`>= 120–200 GB` free** rather than a tight `~66 GB` runs volume, and prune superseded branch snapshots after verified `merge_experts.py --shard-mib 1024` + `verify_append_updates`.
- **Diminishing-returns caveat:** Adding experts expands domain capacity with zero extra active compute, but reasoning/recall ceilings stay bounded by the shared `20`-layer / `2048`-dim attention trunk (`~277M` non-FFN params). Expect highest quality-per-day through **`6x1–9x1`**, and re-evaluate against growing a wider dense trunk before going past **`16x1`**.
- **Joint router calibration ceiling:** On `9x1–16x1`, `--tune sparse-expert-outputs` touches all routed experts simultaneously — run it on `rtx-pro-6000` (96 GB) or `Node1` (`48 GB` DDR5 with CPU offloading) if `Main` VRAM/RAM is tight.
- **Sonder-Inference `glm4moe` seam:** Mirror `0004-qwen3-value-residual.patch` into `glm4moe` (`glm4moe.attention.value_residual` + `blk.{il}.attn_v_residual.weight`) once the `llama.cpp` submodule/patch target is checked out in `Sonder-Inference`.

### Streaming End-to-End Ladder Commands
```powershell
# 1. Initial 1B -> 3x1 upcycle (no Engram, bounded RAM, FP32 value_lam preserved)
python -m orrery.stream_grow_coder --src stage25-8k-winner --dst moe_3x1_base --num-experts 3 --top-k 2 --no-engram --shard-mib 1024
# 2. Train each specialist branch (Main + Node1 in parallel, 0% sync; add --train-expert-force-route for idx >= 3!)
python -m orrery.train_lm --resume moe_3x1_base --train-expert 0 ...
python -m orrery.train_lm --resume moe_6x1_base --train-expert 3 --train-expert-force-route ...
# 3. Verify append base & merge branches (bounded <= 8 MiB host RAM)
python -m orrery.verify_coder_growth append-base --prev moe_3x1_trained --grown moe_6x1_base --out append_3to6.json
python -m orrery.merge_experts --base moe_6x1_base --expert 3=branch3 --expert 4=branch4 --expert 5=branch5 --shard-mib 1024 --out moe_6x1_merged
python -m orrery.verify_coder_growth append-updates --grown moe_6x1_base --trained moe_6x1_merged --experts 3,4,5 --out upd_3to6.json
# 4. Joint router + output calibration, Stage 3 SFT/RLVR/DPO/QAT, then glm4moe GGUF export
python -m orrery.posttrain_code --model moe_6x1_merged --tune sparse-expert-outputs ...
python -m orrery.export_gguf --ckpt moe_6x1_final --out moe_6x1_f16.gguf --outtype f16 --quantize Q4_K_M --imatrix moe_6x1_imatrix.dat
# 5. Zero-start-over additive upgrades (dense or MoE, 0.0 step-0 logit diff, $0 16 GB warmup):
python -m orrery.stream_grow_coder --src moe_4x1_final --dst moe_4x1_24L --grow-depth 24 --shard-mib 1024
python -m orrery.train_lm --resume moe_4x1_24L --train-layers growth --sr-bf16-weights --optim-state-dtype int8 ...
python -m orrery.stream_grow_coder --src moe_4x1_final --dst moe_4x1_mhar --upgrade-mhar --shard-mib 1024
```
- **Implemented Architectural Upgrades (`--grow-depth`, `--train-layers`, `--upgrade-mhar`):**
  - **Streaming Dense/MoE Depth Upcycling (`stream_grow_coder.py --grow-depth L'`):** Interleaves zero-output identity blocks (`o_proj=0`, `down_proj=0`, `value_lam=1.0`) directly into any dense or FlexOlmo MoE GQA trunk in bounded `<= 8 MiB` host RAM (`0.0` step-0 logit diff, preserving all trained experts, routers, `exp_probs_b`, and ResFormer `v_0` verbatim), paired with **`train_lm.py --train-layers growth|<list>`** so ONLY the newly inserted layers warm up inside 16 GB VRAM at `$0`.
  - **Per-Head MHAR ResFormer (`attn_value_residual_per_head=True`, `arXiv:2607.27230`):** Broadcasts `blk.1..L-1.mixer.value_lam` from `[1]` to `[num_kv_heads]` (`+57` floats on 20L / 4 KV heads, step-0 bit-exact via `--upgrade-mhar`, `-0.063` nats at 1B). `export_gguf.py` refuses MHAR export silently until `--allow-per-head-value-residual` is passed alongside a matching runtime, and automatically protects upper `attn_v` if *any* KV head exceeds threshold.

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
  - **`SATFormer` (`arXiv:2605.03953`) & `QK-MAP` (`arXiv:2611.10560`):** Context-dependent gated early value residuals (replacing runaway static `value_lam`) and magnitude-preserving phase QK-norm for long-context contrast.
  - **`MuonGS` (`arXiv:2610.37647`), delayed WD (`arXiv:2611.17876`), `LinMix` (`arXiv:2610.37390`, +46% rel MBPP), `ZIP-SR` (`arXiv:2610.12444`, `a2o-labs/zipsr-adamw` — AdamW states only; skip SR inside Muon orthogonalization).**
- **3B MoE Serving, Quantization & RLVR Tooling:**
  - **`FEED` (`arXiv:2612.29854`) + `RTAQ` (`arXiv:2611.37751`):** Router-normal MoE calibration tokens + pinning ~2% termination-aware experts (`</think>`) to prevent unclosed traces in low-bit MoE quants; **`RFS` (`arXiv:2612.00568`) + Compute-Optimal QAT (`arXiv:2509.22935`)** for 4-bit QAT cooldown sizing.
  - **`TheTom/llama-cpp-turboquant` (MIT, `turbo2/3/4` KV cache) + `EfficientMoE/MoE-Infinity` (async expert prefetch) + `llama.cpp` `--spec-draft-p-min` + `ngram-mod` stacking** (benchmark `ngram-mod` immediately at Stage 3E!).
  - **`lasgroup/SDPO` (Apache-2.0) + `OG-OPSD` (`arXiv:2610.05070`) + `SteerDistill` (`arXiv:2611.13410`)** for dense token-level RLVR/self-distillation without Unsloth/vLLM hard deps.
  - **`SWE-bench/SWE-smith` + `Bill1235813/PDB` + `EnvAudit` guard:** Always gate repo repair tasks with hidden assertions + line coverage + AST anti-cheat (`EnvAudit` flags ~1 in 14 SWE-smith "solves" as false positives).
  - **Stage 3F `Q4_K_M` silent-failure validation:** Explicitly probe Hermes metadata/line-prefix confusion and dropped required args while reporting success.
- **Future v2 Multimodal / Latent-Head Note — Large Embedding Transformers (`LeT`, Sihan Xu / `@SihanXuOfficial`, Dec 2026; `SihanXU/let`, `SixAILab/large-embedding-transformers`):**
  - *Skip for Orrery 1B & text/code-only `3x1 → 16x1` MoE:* On pure text (`340M` / `3k`-step ablation), LeT's `K=32,000` directional-mixture NLL trails standard CE slightly (`3.41` vs `3.38` nats), breaks tied `embed_tokens`/`lm_head`, and embedding-table readout drifts `+0.07 → +0.12` nats behind mixture prototypes.
  - *Retain for future v2 experiments:* (1) If adding any continuous/latent next-embedding auxiliary head, do **not** use MSE or cosine regression (plateaus at `5.73–6.92` nats vs `3.41` mixture likelihood by averaging valid futures); predict a **directional mixture** instead. (2) For a from-scratch multimodal Orrery v2 (e.g., code + rendered UI/game screenshots), LeT aligns image hidden states straight into word space (`64%` vs `0.8%` Transfusion) with one loss — and its control warns that auxiliary text-denoising blocks hurt LM CE more (`+0.38..+0.62` nats) than adding images (`+0.22..+0.27` nats).

### Applicable Representation, Interpretability & Geometry Spaces (Post-1B Toolbox)
- **J-Space — Global Workspace / Jacobian Lens (`arXiv:2607.15495`, Anthropic July 2026):**
  - Low-dimensional verbalizable workspace (`<10%` of activation variance, `~25` active concepts) in middle-to-late layers, isolated via the averaged Jacobian $\mathbb{E}[\partial h_{\text{final}} / \partial h_\ell]$.
  - *Orrery use:* (1) Live **J-Lens overlay in Neural Cathedral** (`neural_map/`) across `0.50B → 19.63B → Stage 3D` (testing whether the `L12–L14` ring/bottleneck band is Orrery's global workspace); (2) J-space-guided quant protection alongside ResFormer `attn_v` / `RTAQ`; (3) targeting FlexOlmo MoE capacity and future middle-loop passes onto the workspace band; (4) pairing J-space concept competition with `SAND` adaptive `<think>` and Stage 3F silent bug/prompt-injection probing. (Diagnostic/targeting tool only — do not bolt full Jacobian losses onto pretraining.)
- **SAE / Cross-Layer Transcoder (CLT) Feature Space (Monosemantic Dictionary Space):**
  - Overcomplete sparse dictionary disentangling polysemantic neurons into labeled coding concepts (bounds checks, mutable defaults, Hermes tool calls, refusal triggers); fast to train at `d=2048` on `L12–L14` on a single 16 GB GPU.
  - *Orrery use:* Semantic concept labels in **Neural Cathedral**, auditing real specialization vs. duplication across `3x1 → 16x1` FlexOlmo experts, and diagnostic steering on Stage 3F edge cases.
- **Weight / Task-Vector & Null-Space Projection (`Task Arithmetic` / `TIES` / `DARE` / `AlphaEdit`):**
  - Treats fine-tunes, repairs, and specialist experts as deltas $\Delta W = W_{\text{ft}} - W_{\text{base}}$; null-space projection (`AlphaEdit`) restricts surgical fixes to directions orthogonal to preserved base activations ($K_0$) to prevent catastrophic forgetting.
  - *Orrery use:* Checkpoint souping (`Stage 3A + 3B`, `WSM`), zero-forgetting post-Stage 3F surgical patches, and conflict-free expert merging/pruning across `3x1 → 16x1`.
- **Orthogonal / Hadamard Rotation Space (`QuaRot` / `SpinQuant` / `HadaSmooth` `arXiv:2612.31016`):**
  - Output-preserving orthogonal rotation $(x Q)(Q^\top W) = xW$ spreading outlier channels (`attn_norm max=6.002`, `embed_tokens max=14.805`) uniformly across coordinates prior to 4-bit quantization.
  - *Orrery use:* Higher-fidelity `Q4_K_M`/`FP4` quants on 6 GB laptops and compact `9x1 → 16x1` MoE expert packing.
- **Tensor-Network / Low-Rank Factor Space (MPO / Tensor-Train / SVD Core Space):**
  - Quantum-many-body-derived factorization of large weight matrices into chained low-rank tensor cores.
  - *Orrery use:* Compressing the tied `67M` embedding/head table or dormant `9x1 → 16x1` MoE experts to reduce RAM footprint and speed up CPU-offloaded expert swaps (`--n-cpu-moe`).
- **Continuous Latent Reasoning Space (`COCONUT` / `Recurloop` / `GLM-5.4`):**
  - Multi-pass hidden-state reasoning directly inside the residual stream (superposing candidate branches before emitting discrete `<think>` tokens), naturally concentrated on the **J-space layer band** in `62M` ladder → v2 ablations.
- **Explicitly Skipped:** Hyperbolic / Lorentzian / Poincaré spaces (breaks FlashAttention/cuDNN/`qwen3` GGUF parity) and full complex-valued / Krein weight spaces (doubles Tensor Core arithmetic vs. real BF16/FP8; RoPE already captures complex phase geometry).

### 2026-12-24 Deep Comb Upgrades (`14,550`-Paper Audit — Tier 2 & Tier 3 Net-New Leads)
- **MoE Routing, Upcycling & Muon Stability:**
  - **Aux-Loss-Free Load Balancing (`arXiv:2408.15664`):** Wire learned per-expert routing bias (`exp_probs_b.bias`, already emitted by `orrery/export_gguf.py`) instead of GShard `aux_loss > 0` to eliminate gradient interference with language modeling.
  - **`EnergyCal` (`arXiv:2610.37062`), `ERC` (`arXiv:2512.23447`), Manifold Power Iteration Router Init (`arXiv:2606.12397`), & Silent Expert Death / `LLAL` (`arXiv:2612.17604`):** Zero-VRAM Newton-Schulz norm attenuation for sparse MoE spikes, router-expert coupling, principled router initialization replacing cold-start Gaussian rows, and lower-layer (`L0–L5`) starvation protection for zero-init `down_proj` upcycling.
- **16 GB / 48 GB Memory Unlocks & Dual-Host Async DiLoCo:**
  - **`SkewAdam` (`arXiv:2607.19058`), `MuonQ` (`arXiv:2605.11396`) + `BReD` (`arXiv:2611.33951`), & `Ember` (`arXiv:2607.01455`):** `-60%` MoE optimizer VRAM (unlocking local `--tune sparse-expert-outputs` on `6x1–12x1`), drift-free 4-bit Muon state quantization, and compact tied-vocab AdamW state (`~538 MiB → KB`).
  - **`CGAD` (`arXiv:2605.09126`) & `FoMoE` (`arXiv:2606.19025`):** Asynchronous dual-host DiLoCo replacing stale-peer drops in `sparseloco.py`, plus partial-replica federated MoE training where the shared trunk keeps adapting across heterogeneous hosts.
- **MoE QAT, Serving, Low-Precision Kernels & Local Driver Guards:**
  - **`QATFactory` (`arXiv:2609.39223`) & `DuoRate` (`arXiv:2610.13328`):** Direct `Q4_K`/`NVFP4`/`MXFP4`-aligned QAT and two-rate per-expert bit-width allocation optimizing both static footprint and batch-1 decode bandwidth.
  - **SpinQuant Shared-$R_2$ ResFormer Invariant (`arXiv:2405.16406` / `2609.32429` / `2511.10645`):** Any pre-quant head-space value rotation $R_2^{(\ell)}$ folded into `W_v`/`W_o` must be shared identically across all layers ($R_2^{(0)} = \dots = R_2^{(L-1)}$) or $\lambda_\ell v_\ell + (1-\lambda_\ell)v_0$ silently breaks.
  - **`Specter` (`arXiv:2511.14102`), `Routing the Speculation` (`arXiv:2612.32635`), `Page-EntroKV` (`arXiv:2610.03135`), & `TriAttention` (`arXiv:2604.04921`):** Predictive `--n-cpu-moe` expert prefetch, MoE speculative draft-tree expert-union bandwidth control, and GQA $4\times$ KV eviction protection.
  - **`FLAMIA` (`arXiv:2611.03344`), `Quartet II` (`arXiv:2601.22813`), & Driver Guards:** Causally safe packed-doc `MXFP8` attention and unbiased Blackwell `NVFP4` training; pin **Triton `3.5.1` / ROCm `7.2+` (or `num_stages=1`)** on RDNA4 (`gfx1200`) to avoid the Triton `3.6.0` UAF hang, and require **WSL2 `2.7.0+`** (or native Linux) for Blackwell (`SM120`) CUDA Graphs to avoid `dxgkrnl` BSODs.
- **RLVR, `enable_thinking` Separation & Multi-Turn Tool Craft:**
  - **`Feedback That Backfires` (`arXiv:2608.23651`) & SFT Entropy Collapse (`arXiv:2606.18487`):** Appending raw failed tool calls + error transcripts increases repeat-call copying at `135M–1.7B` (use structured failure summaries + contrastive DPO/SDPO), and peak-`pass@1` final SFT checkpoints can collapse GRPO rollout entropy (preserve earlier higher-entropy SFT checkpoints as RLVR init).
  - **OPD `enable_thinking` Separation (`arXiv:2611.32131`) & Surgical `</think>` Loop Cure (`arXiv:2611.33133`):** Use On-Policy Distillation rather than length-penalized RL to separate fast `enable_thinking=False` and `<think>` modes cleanly, paired with targeted gradient edits to fix sub-1B thinking loops without penalizing CoT content.
  - **Closed-Loop Tool RLVR (`arXiv:2612.11854`), Outcome-Gated Reread Credit (`arXiv:2612.11646`), & `Draw Once` (`arXiv:2611.39082`):** Multi-turn closed-loop tool RLVR with token-level negative credit localization (protecting valid Hermes JSON syntax) plus coupled draw-once stochastic rounding preventing BF16 rollout-vs-trainer mismatch and silent MoE GRPO ratio clipping.
- **Tier-3 `62M` Ladder Falsification & Neural Cathedral Interpretability (`neural_map/`):**
  - **`LoopTitan` (`arXiv:2611.34821`):** Mandatory matched-FLOP non-looped `LoopTitan-Base` shape/residual falsification control before committing to `GLM-5.4` or `Recurloop` custom GGUF kernels.
  - **`MicroLens` (`arXiv:2611.13322`), `RouterInterp` (`arXiv:2610.11775`), & Signed-Permutation Coordinate Transport (`arXiv:2606.31963`):** Unified residual read/causal-trace/edit grid, MoE router specialization auditing across `3x1–16x1`, and gauge-aligned RMSNorm SAE/feature transport across `0.50B → 19.63B → 3B` checkpoints alongside J-Space.

### 2026-12-24 Expanded Harvest (`+1,006` Papers — Zero-Start-Over Continuation Leads)
- **Upcycled Looped MoE (`UpLoop` `2610.41720` + Compositional Tool Calling `2608.18171`):** Direct post-hoc upcycling of pretrained weights into looped depth specifically improves *compositional multi-step tool calling*; pair zero-init Pass-2 gates with **`DeltaLoop` (`2612.22671`)** residual write control, **`OLT` (`2612.24410`)** / **`Rectified Looped` (`2611.16265`)** / **`STARS` (`2605.26733`)** stability, **`LoopExit` (`2612.17080`)** + **`2611.13378`** KV-sharing, and **`LoopSeer` (`2612.10513`)** budgeted speculative verification for Looped MoE serving.
- **MoE Upcycling, Hybrid Recast & Block-Diffusion Adaptation:** **`HERO-MoE` (`2609.32581`)** zero-init cross-layer historical router fusion; **`SPRI` (`2606.16456`)** SVD-partitioned residual init for data-constrained expert appending; **`Hybrid-Recast` (`2612.04818`)** post-hoc conversion of ~half of Qwen3 GQA layers into SSM/DeltaNet without pretraining from scratch; **`DiffusionGemma` (`2608.00146`)** fine-tuning a pretrained MoE into parallel block-diffusion decoding; **`HybriMoE` (`2504.05897`)** / **`MoE-CORE` (`2610.01950`)** / **`Predictable Routing` (`2612.13265`)** for `--n-cpu-moe` prefetching.
- **Stage 3 Quantization, Continual Learning & RLVR Safeguards:** **`2610.20826`** proves routing statistics are *not* a reliable proxy for MoE FFN quantization sensitivity (rely on Hessian/ImAtrix sensitivity via **`EdgeRazor` `2605.04062`**, **`HAMP` `2612.35715`**, **`LOTION` `2510.08757`**, and **`2612.01177`** reasoning-aware calibration); **`GDPO` (`2601.05242`)** + **`Advantage Collapse` (`2605.21125`)** + **`2609.19164`** harden multi-reward Stage 3C RLVR; **`2609.06986`** / **`LiT` (`2611.41224`)** / **`Souper-Model` (`2511.13254`)** reinforce replay + sparse/anchor tuning + arithmetic souping.


*(Cloud-only alternative for future reference: **Option B — Dense 1B → Dense 3.0B** via `orrery/grow_dense_core.py`, which now supports `attn_value_residual=True` / `mixer.value_lam` widening and identity-depth insertion; `15B` 4K + `1.5B` 8K + Stage 3 on 96 GB cloud hardware. Multi-GPU FSDP2/ZeRO-3 remains intentionally unimplemented until tested on a multi-GPU cluster; `16x1` `12.04B` BF16 fits on a single `80–96 GB` GPU with existing single-GPU/DDP paths.)*
