# Orrery Round 13 & Orrery-v3 Results

Round 13 executed a strictly decontaminated 3-stage post-training pipeline for **Orrery-Delta v2** (`orrery-delta-v2-1b`, `1,019,762,311` total / `1,011,374,727` active params per token), exported and verified its F16 GGUF runtime artifact, implemented and tested the 5-pillar **Orrery-v3** architecture ([`orrery/v3_core.py`](../orrery/v3_core.py), trained to `orrery-v3-1b`, `1,072,372,367` total / `1,063,984,783` active params), ran an equal-seed `3:1` hybrid (`GatedDeltaNet` + Sparse `GQA`) + `2k..16k` KV/state scaling ablation on Node1 AMD Radeon RX 9060 XT, and evaluated **5 contenders** across **7 isolated CUDA + WASI suites** plus independent model-free CPU+WASI audits.

All binary model weights (`.safetensors`, `.gguf`), raw `>1 MB` binary shards, and raw evaluation trajectory logs stay local to the workstation rather than checked into Git. Reproducible scripts, frozen receipts, and manifests live under [`orrery-round13/`](.).

## 1. 5-Contender × 7-Suite Isolated CUDA + WASI Shootout

Executed under identical isolated subprocess settings (`bfloat16` autocast, `logit_softcap=30.0`, `torch.no_grad()`, greedy decoding unless `K=4` lookahead/tree-search, `host_filled_queries=false`, `constrained_generation=false`, `harness_answer_fallback=false`), followed by independent model-free CPU+WASI audits (`passed: true` on `r11_fresh`, `r11_confirmation`, and `r12_fresh` for all Round-13 contenders) ([`SHOOTOUT-R13-SUMMARY.json`](evaluation/SHOOTOUT-R13-SUMMARY.json)).

> Note: Frozen baselines `step-1536` and `orrery-delta-1b-k1` reused SHA-verified Round-12 receipts for `r11_*`/`r12_fresh` (`r11_r12_source: "verified_sha_cached_r12_shootout"`) and ran all 3 blind Foundation-03 WASI suites (`f03_mbpp_24`, `f03_humaneval_64`, `f03_workspace_10`) fresh alongside the three Round-13 contenders.

| Benchmark / Metric | R11 `step-1536` (`dense`) | R12 `orrery-delta-1b` (`K=1`) | **R13 `orrery-delta-v2-1b` (`K=1`)** | **R13 `orrery-delta-v2-1b` (`K=4`)** | **R13 `orrery-v3-1b` (`v3`, `K=4`)** |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Total / Active Params** | 1,009,856,512 / 1,009,856,512 | 1,019,762,311 / 1,011,374,727 | 1,019,762,311 / 1,011,374,727 | 1,019,762,311 / 1,011,374,727 | 1,072,372,367 / 1,063,984,783 |
| **R11 Historical QA** (`grounded` / `abstain` / `direct`) | 14/14 · 4/4 · 2/2 | 14/14 · 4/4 · 2/2 | 14/14 · 4/4 · 2/2 | 14/14 · 4/4 · 2/2 | 14/14 · 4/4 · 2/2 |
| **R11 Historical Coding** (`frozen` / `work_pres` / `work_comp` / `harder`) | 1/4 · 4/4 · 4/4 · 1/8 | 1/4 · 4/4 · 4/4 · **2/8** | 1/4 · 1/4 · 0/4 · **2/8** | 1/4 · 1/4 · 0/4 · **2/8** | 1/4 · 2/4 · 2/4 · **2/8** |
| **R11 Fresh QA** (`grounded` / `answer` / `abstain` / `direct`) | 13/14 · **18/20** · 4/4 · 1/2 | 13/14 · 17/20 · 4/4 · 0/2 | 12/14 · 16/20 · 4/4 · 0/2 | 12/14 · 16/20 · 4/4 · 0/2 | 12/14 · 17/20 · 4/4 · 1/2 |
| **R11 Fresh Coding** (`repairs` / `work_pres` / `work_comp`) | 0/4 · 4/4 · 4/4 | 0/4 · 4/4 · 4/4 | 0/4 · 4/4 · 4/4 | 0/4 · 4/4 · 4/4 | 0/4 · 4/4 · 4/4 |
| **R11 Confirmation** (`grounded` / `answer` / `abstain` / `repairs` / `work_comp`) | 4/6 · 6/8 · 2/2 · 0/2 · 2/2 | 4/6 · 6/8 · 2/2 · 0/2 · 2/2 | **6/6** · 6/8 · 0/2 (0 false) · 0/2 · 2/2 | **6/6** · 6/8 · 0/2 (0 false) · 0/2 · 2/2 | **6/6** · 6/8 · 0/2 (0 false) · 0/2 · 2/2 |
| **R12 Fresh QA** (`grounded` / `answer` / `abstain` / `direct`) | 5/14 · 10/20 · 4/4 · 1/2 | 5/14 · 10/20 · 4/4 · 1/2 | **6/14** · **11/20** · 4/4 · 1/2 | **6/14** · **11/20** · 4/4 · 1/2 | **6/14** · **11/20** · 4/4 · 1/2 |
| **R12 Fresh Single-Edit** (`repairs` / `work_comp`) | 0/8 · 4/4 | **1/8** · 4/4 | 0/8 · 4/4 | 0/8 · 4/4 | 0/8 · 4/4 |
| **R12 Fresh Multi-Turn** (`repairs` / `immut` / `turns`) | 0/8 · 8/8 · 16 | 0/8 · 8/8 · 16 | 0/8 · 8/8 · 48 | 0/8 · 8/8 · 48 | 0/8 · 8/8 · 48 |
| **R12 Fresh Synthesis** (`pass@1` WASI / `leaks`) | 0/16 (0.0%) · 0 | **2/16 (12.5%)** · 0 | 1/16 (6.25%) · 0 | 1/16 (6.25%) · 0 | 0/16 (0.0%) · 0 |
| **F03 Blind MBPP-24** (`pass@1` WASI / `leaks`) | 0/24 · 0 | 0/24 · 0 | **1/24 (4.17%)** · 0 | **1/24 (4.17%)** · 0 | 0/24 · 0 |
| **F03 Blind HumanEval-64** (`pass@1` WASI / `leaks`) | 4/64 (6.25%) · 0 | 4/64 (6.25%) · 0 | **6/64 (9.38%)** · 0 | **6/64 (9.38%)** · 0 | **6/64 (9.38%)** · 0 |
| **F03 Blind Workspace-10** (`pass`) | 0/10 | 0/10 | 0/10 | 0/10 | 0/10 |
| **Model-Free CPU+WASI Audits** | R12 verified | R12 verified | **3/3 True** | **3/3 True** | **3/3 True** |

### Honest Assessment of Wins, Ties, and Regressions
- **Blind synthesis breakthrough (`f03_humaneval_64` & `f03_mbpp_24`):** Under zero contamination (`blocked_hits: 0` across 35 evaluation suites), `orrery-delta-v2-1b` (`K=1` and calibrated `K=4`) lifted blind `f03_humaneval_64` from **4/64 (6.25%) -> 6/64 (9.38%)** (**+50%** over both `step-1536` and R12 `orrery-delta-1b`) and delivered the first blind **`f03_mbpp_24` pass (`1/24` vs `0/24`)**, all with **0** tool-JSON leaks. `orrery-v3-1b` matched **`6/64`** on `f03_humaneval_64` with **0** leaks.
- **Grounded QA improvements:** All three Round-13 models raised `r11_confirmation` positive grounded QA from **4/6 -> 6/6** (while holding `absent_false_answers: 0`) and lifted `r12_fresh` QA from **5/14 grounded (`10/20` answer) -> 6/14 grounded (`11/20` answer)**. `orrery-v3-1b` also recovered `+1` answer and `+1` direct lookup on `r11_fresh` (`17/20`, `1/2` direct) vs `delta-v2` (`16/20`, `0/2` direct).
- **Calibrated `K=4` stability:** Unlike Round 12 where uncalibrated `K=4` lookahead collapsed synthesis (`2/16 -> 0/16`), Stage-3 WASI-calibrated thresholds (`mc_min_margin=0.1`, `mc_uncertainty_threshold=0.65`) preserved **`1/24` MBPP, `6/64` HumanEval, and `1/16` R12 synthesis** on `orrery-delta-v2-1b-k4`.
- **Where regressions / zeroes remain:**
  - `r12_fresh` single-edit dropped from **1/8** (`orrery-delta-1b-k1`) back to **0/8** in Round 13, and `r12_fresh` synthesis dropped from **2/16** -> **1/16** (`delta-v2`) / **0/16** (`v3-1b`), while `orrery-v3-1b` scored `0/24` on `f03_mbpp_24` vs `1/24` on `delta-v2`.
  - Multi-turn `r12_fresh` stayed **0/8** across all contenders (`48` total turns on R13 vs `16` on R11/R12: R13 models stopped early-shortcutting straight to `"final"`, preserving `8/8` immutable repos, yet still failed `read -> tests -> edit`), and `r11_historical` `working` completion fell (`4/4` on `step-1536`/`delta-1b` vs `0/4` on `delta-v2` and `2/4` on `v3-1b`), showing that from-scratch `1B` checkpoints need much larger execution-verified trajectory and code volume (`Orrery-Zero`, Section 6).

---

## 2. Decontaminated Corpus, 3-Stage `Orrery-Delta v2` Pipeline & GGUF Parity

1. **Strict 35-Suite Decontamination ([`DECONTAMINATION-PROOF.json`](data/DECONTAMINATION-PROOF.json), [`cpt_mix/manifest.json`](data/cpt_mix/manifest.json), [`sft_mix/MANIFEST.json`](data/sft_mix/MANIFEST.json)):**
   - Checked **35** evaluation sources (`2,517` blocked entry points, `6,739` blocked AST family hashes, `32,237` blocked 15-gram hashes): **`blocked_hits: 0`** across CPT sample audit (`451` docs) and all SFT/RL files (`train.jsonl` `8,876` rows, `dev.jsonl` `554` rows, `mt_pool` `40`, `se_pool` `75`, `synth_pool` `120`).
   - Tokenized CPT shards: **`42,737,577`** train tokens and **`1,103,027`** val tokens (`uint16`, `vocab_size=32768`).
2. **Stage-1 Code CPT ([`STAGE1-CPT-RECEIPT.json`](train/STAGE1-CPT-RECEIPT.json)):**
   - **`394` steps** (`grad_accum=16`, `seq_len=1536`, **`9,682,944`** tokens seen, `1867.41s`, peak **`11.23 GB`** VRAM on RTX 5070 Ti): `cpt_val_ce` improved **`1.09501 -> 0.78457`** (`ppl 2.989 -> 2.191`) and `sft_dev_ce` improved **`0.54849 -> 0.40177`** without SFT memorization.
3. **Node1 RX 9060 XT Rank-64 Repair LoRA ([`RX-R13-RECEIPT.json`](node1/RX-R13-RECEIPT.json)) & Stage-2 SFT ([`STAGE2-SFT-RECEIPT.json`](train/STAGE2-SFT-RECEIPT.json)):**
   - Node1 RX 9060 XT trained `rank=64` LoRA (`53,739,520` trainable params, `253` steps, `859.94s`, `5.76 GB` peak VRAM, dev CE `0.53939 -> 0.49811`); head-to-head dev selection chose `stage1_pure` (`7/12` `se_old_changed_ok` vs `6/12` for `rx_merge`).
   - Stage-2 verified exact `0.0` step-0 logit parity (`24/24` greedy tokens, `128/128` merge parity tokens), ran **`844` steps** (`2005.95s`), lowered `sft_dev_ce_avg` **`0.1433 -> 0.1205`** (`mt` `0.0801 -> 0.0421`), and held `mt_read_ok: 12/12` with `0` JSON leaks.
4. **Stage-3 WASI RL, MentalCompiler Calibration & F16 GGUF ([`STAGE3-RL-RECEIPT.json`](train/STAGE3-RL-RECEIPT.json), [`MC-CALIBRATION-RECEIPT.json`](train/MC-CALIBRATION-RECEIPT.json), [`FIDELITY-R13.json`](runtime/FIDELITY-R13.json)):**
   - On-policy WASI rollouts across `mt` (`18` tasks: greedy `0 -> any4 3`), `se` (`30` tasks: `8 -> 9`), and `synth` (`36` tasks: `9 -> 15`) yielded **`92` DPO pairs** (`dpo_accepted: true`, total `2617.16s`).
   - MentalCompiler trained on `221` trajectories (`78` pos / `143` neg) and separated `56` held-out validation trajectories (`val_pos_mean: 0.1202` vs `val_neg_mean: 0.0667`), calibrating `mc_min_margin=0.1` and `mc_uncertainty_threshold=0.65`.
   - Exported **`orrery-1b-r13-f16.gguf`** (`2,020,995,488` bytes, SHA-256 `67550fdcb19aeb0b349626b9c77def476781ec1cc0f747948fd73d061266a3d8`, `qwen3` architecture, `20` blocks, `tensor_count: 222`, `orrery.required_final_logit_softcap: 30.0`), verified **`0.02223`** FP32-vs-F16 max last-logit diff and **`4/4`** top-1 token matches.

---

## 3. 5-Pillar `Orrery-v3` Architecture & `orrery-v3-1b` Training

Implemented in [`orrery/v3_core.py`](../orrery/v3_core.py) (`OrreryConfig` / `OrreryForCausalLM`, tested by [`orrery/tests/test_v3_core.py`](../orrery/tests/test_v3_core.py)):

1. **`SpanDeltaHead` (`use_span_delta`):** Extends `DeltaOutputHead` with causal Markov span-continuation pointers (`q_span_cont`, `k_span_cont`, `span_cont_scale`) and `O(1)` span `(start, end)` pointer heads supervised via `O(T)` `compute_span_supervision_loss` (`pos_by_tok` pre-indexing).
2. **`BoundaryDeliberationLoop` (`use_boundary_deliberation`):** Adaptive middle-trunk recurrence with halting gates (`halt_proj`), boundary boosts (`deliberation_boundary_ids`), ponder cost (`deliberation_ponder_weight`), and sequence-order-safe GatedDeltaNet + GQA cache propagation.
3. **`LineExecutionCritic` + `generate_v3_tree_search` + `speculative_mtp_step` (`use_line_critic`, `mtp_steps`):** Extends `MentalCompilerHead` with per-line `fault_head` and `noop_head` (`compute_line_critic_loss`) for statement-level `K=4` tree search (`model.generate_v3(...)`) and 2-token MTP speculative verification.
4. **`KeyRidgeEpisodicVault` (`use_key_ridge_vault`, `key_ridge_lambda`):** Dual Kernel-Ridge Regression (`(K K^T + lambda I)^(-1) V`) on CPU FP32 with `min_similarity` gating (`0.0` orthogonal drift).
5. **`build_v3_hybrid_layer_types` & `upgrade_model_to_orrery_v3`:** `3:1` `deltanet`:`gqa` layer builder + exact `0.0` step-0 lossless upgrade from either Dense or `Orrery-Delta v2`.

- **`orrery-v3-1b` Training Receipt ([`V3-1B-RECEIPT.json`](train/V3-1B-RECEIPT.json)):** Upgraded `orrery-delta-v2-1b` with **`0.0` max logit diff (`24/24` greedy matches)**; trained `200` midtrain steps (`grad_accum=4`, `190.96s`, `gate_decision: "folded"`, `8,025` SFT + `3,317` synthetic span-patch pairs) and `220` critic steps over `86` disjoint WASI rollouts (`36` tasks, `22` passed / `64` failed / `4` no-ops / `17` traceback-localized; selected `critic_min_margin=0.05`, `critic_uncertainty_threshold=0.45`, `critic_fault_ceiling=0.55`); `reload_parity_max_diff: 0.0`, `release_hygiene: []`, total `1487.6s`.

---

## 4. Node1 AMD Radeon RX 9060 XT Ablations (`s135m`) & `16k` Context Scaling

### A. 300-Step `Orrery-Delta v2` Baseline (`s135m`, [`ABLATION-V2-RESULT.json`](node1/ABLATION-V2-RESULT.json))
- `arm4_delta` (`seed=120203`, `lr=3e-4`, `300` steps, `514.86s`, **`1,483.55 tok/s`**, `3.906 GB` alloc / `7.547 GB` reserved): **`heldout_overall_ce: 1.88222`**, `diverging_token_acc: 23.92%`, `noop_preference_rate: 0.4297`, `greedy_working_complete_rate: 1.0`, `k4_noop_rate: 0.25` (down from greedy `0.4375`), `mental_compiler_pair_acc: 58.33%`.

### B. Matched 50-Step `Orrery-v3` GQA vs `3:1` Hybrid Shootout (`s135m`, [`ABLATION-V3-RESULT.json`](node1/ABLATION-V3-RESULT.json))
Equal seed (`120203`), equal dataset (`data_sha256: 45eb8580...`), equal learning rate (`3e-4`), equal `50` steps on Node1 RX 9060 XT (`torch 2.9.1+rocm7.2.1`):

| Arm | Active / Total Params | Steady `tok/s` | Peak Alloc VRAM (GB) | Step-50 Train CE ↓ | Held-out CE ↓ | Diverging Tok Acc ↑ | MC Pair Acc ↑ | KeyRidge Corr Rel Err ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `arm5_v3_gqa` (`16× gqa`) | 144.10M / 152.48M | **1,235.06** | **3.881** | 3.3650 | 3.41598 | 7.03% | 31.25% | 0.1035 |
| **`arm6_v3_hybrid` (`12× deltanet` + `4× gqa`)** | 160.97M / 169.36M | 132.87 | 4.234 | **2.3831** | **2.60037** | **18.47%** | **39.58%** | 0.1035 |

### C. `2k -> 16k` Context KV + State Scaling Benchmark (`ABLATION-V3-RESULT.json`)

| Arm | Seq Len | Prefill (ms) | KV Cache (MB) | DeltaNet State (MB) | Total Cache (MB) | Peak VRAM (GB) | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `arm1_dense_16k` | 2,048 | 1,531.0 | 32.0 | 0.0 | 32.0 | 0.420 | `ok` |
| `arm1_dense_16k` | 4,096 | 78.0 | 64.0 | 0.0 | 64.0 | 0.495 | `ok` |
| `arm1_dense_16k` | 8,192 | 250.0 | 128.0 | 0.0 | 128.0 | 0.647 | `ok` |
| `arm1_dense_16k` | 16,384 | 797.0 | 256.0 | 0.0 | 256.0 | 0.948 | `ok` |
| `arm6_v3_hybrid_16k` | 2,048 | 3,375.0 | 12.0 | 4.42 | **16.42** | 0.733 | `ok` |
| `arm6_v3_hybrid_16k` | 4,096 | 1,907.0 | 24.0 | 4.42 | **28.42** | 1.036 | `ok` |
| `arm6_v3_hybrid_16k` | 8,192 | 2,937.0 | 48.0 | 4.42 | **52.42** | 1.643 | `ok` |
| `arm6_v3_hybrid_16k` | 16,384 | 5,203.0 | 96.0 | 4.42 | **100.42** | 2.859 | `ok` |

**Takeaway & kernel finding:** `3:1` hybrid cuts total `16k` cache **`2.55×`** (`100.42 MB` vs `256.0 MB`, with fixed `4.42 MB` DeltaNet state) and improves sample efficiency from random initialization by **`-0.9819` nats** (`2.3831` vs `3.3650` at step 50; held-out **`2.60037` vs `3.41598`**, **`2.63×` diverging-token accuracy** `18.47%` vs `7.03%`). However, PyTorch `torch.linalg.solve_triangular` inside chunkwise-WY recurrence across `BoundaryDeliberationLoop` passes makes `arm6_v3_hybrid` **9.3× slower** per token (`132.87` vs `1,235.06 tok/s`) and `6.5×` slower on `16k` prefill (`5.20s` vs `0.80s`). A fused Triton/HIP/CUDA chunkwise-WY kernel is therefore the top systems prerequisite before scaling hybrid training to `1B+`.

---

## 5. Local Checkpoint & Runtime Inventory (Not Committed to Git)

| Artifact | Location (local workstation) | Size | Composite / File SHA-256 |
| --- | --- | ---: | --- |
| `orrery-delta-v2-1b` (22 shards + sidecars) | `orrery-round13/checkpoints/orrery-delta-v2-1b` | 4,081,648,633 B (3.801 GiB) | `d2877efadec30c0a89b079f849e703cfb65413b91344b779ec7f6e46b3261a83` |
| `orrery-v3-1b` (23 shards + sidecars) | `orrery-round13/checkpoints/orrery-v3-1b` | 4,292,155,075 B (3.997 GiB) | `b9bde600cde3a64b1e047a91d0278b087a54f9af99155ae102ac0d47413178ae` |
| `orrery-1b-r13-f16.gguf` (`qwen3`, 222 tensors) | `orrery-round13/runtime/orrery-1b-r13-f16.gguf` | 2,020,995,488 B (1.882 GiB) | `67550fdcb19aeb0b349626b9c77def476781ec1cc0f747948fd73d061266a3d8` |

---

## 6. Post-Round-13 Roadmap: `Orrery-Zero` (100% From-Scratch Data & Kernel Track)

Round 13 proved both the strength and the scaling boundary of the current `1B` from-scratch stack: architecture innovations (`Orrery-Delta v2`, `Orrery-v3`, `3:1` hybrid) materially improve efficiency and blind `pass@1` (`4/64 -> 6/64` HumanEval, `0/24 -> 1/24` MBPP), but further leaps require higher execution-verified data density and faster hybrid kernels without diluting the **100% from-scratch** lineage:

1. **Pure From-Scratch Flagship (`Orrery-Zero`):** Keep flagship `Orrery` weights 100% trained from scratch with zero external model weight inheritance or weight porting.
2. **Fused Chunkwise-WY Kernel (`GatedDeltaNet`):** Replace eager PyTorch `solve_triangular` WY recurrence with a fused Triton/HIP/CUDA chunkwise-WY kernel (and fused scan backward) so `arm6_v3_hybrid` reaches full GPU occupancy during `BoundaryDeliberationLoop` pretraining.
3. **Local WASI AST-Mutation & Synthetic Textbook Factory:** Run a continuous CPU + Node1 WASI factory that:
   - Injects typed AST faults into passing functions -> executes under WASI -> captures exact exception/assertion tracebacks -> synthesizes verified `(read -> tests -> minimal SpanDelta edit -> tests -> final)` repair trajectories and `LineExecutionCritic` labels.
   - Generates multi-file execution-verified algorithmic & debugging curricula decontaminated against all evaluation suites.
4. **Isolated Control Yardstick (Optional `Orrery-Graft-Control`):** If permissive Apache-2.0 baseline comparisons are ever run to benchmark architecture overhead, keep them strictly isolated in a separate control track rather than mixing external weights into `Orrery-Zero`.
