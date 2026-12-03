# Orrery-Zero Phase-1 Verification & Benchmark Results

**Status:** All 4 Phase-1 deliverables (`kernel-cuda`, `kernel-hip`, `wasi-factory`, `hf-pro`) independently audited and verified on `main`, with clean end-to-end RTX 5070 Ti smoke training, exact reload parity, full CPU+WASI + CUDA GPU pytest gates, and Hugging Face Pro dry-run checks.

---

## 1. Test Gates Summary (Executed After All Final Edits)

| Gate | Environment | Command Scope | Result | Wall Time |
|---|---|---|---:|---:|
| Full CPU + WASI + Sizing | `CUDA_VISIBLE_DEVICES="-1"`, `ORRERY_WASI_RUNTIME` set, `PYTHONPATH="$REPO;$WASM_SITE"` | `orrery/tests`, `tests`, `orrery-zero/sizing/test_dual_node_sizing.py` | **1,047 passed, 56 CUDA-gated skipped, 63 subtests passed, 0 failures** | 151.11 s |
| CUDA GPU Kernel & v3 Core | `CUDA_VISIBLE_DEVICES="0"` (NVIDIA GeForce RTX 5070 Ti) | `orrery/tests/test_fused_deltanet.py`, `test_v3_core.py`, `test_delta_core.py` | **117 passed, 0 skipped, 0 failures** | 45.89 s |
| Node1 ROCm/HIP Kernel Suite | `HIP_VISIBLE_DEVICES=1` (AMD Radeon RX 9060 XT `gfx1200`) | `orrery/tests/test_fused_deltanet.py` (`ABLATION-ZERO-HYBRID-RESULT.json`) | **89 passed, 0 failures** | 36.97 s |
| WASI Factory & Execution | `CUDA_VISIBLE_DEVICES="-1"`, `ORRERY_WASI_RUNTIME` set | `test_wasi_factory.py`, `test_wasm_python_eval.py`, `test_workspace_tools.py`, `test_prepare_workspace_repairs.py` | **39 passed, 9 subtests passed, 0 failures** | 22.35 s |
| HF Pro & ZeroGPU Cloud Offline | `CUDA_VISIBLE_DEVICES="-1"` | `orrery/tests/test_hf_pro_stream.py` (`22` tests, also included in 1,047 CPU run) | **22 passed, 0 failures** | 6.03 s |

---

## 2. Fused Gated DeltaNet Kernels (RTX 5070 Ti Triton + Node1 Native HIP)

### 2.1 NVIDIA GeForce RTX 5070 Ti (`orrery/fused_deltanet.py`, Triton, `torch 2.14.1+cu130`, `bfloat16`)
Source: `orrery-zero/benchmarks/RTX5070TI-HYBRID-BENCH.json`

- **`s135m` (`12 deltanet + 4 gqa`, `152,169,392` params):**
  - Prefill speedup (`T = 1024..16384`): **`2.69x..3.59x`** (`T=16384`: **`195.08 ms`** fused vs `612.76 ms` eager).
  - Train step throughput speedup (`T = 1024..16384`): **`2.57x..4.13x`** (peak **`20,221.4 tok/s`** vs `4,899.8 tok/s` at `T=4096`; at `T=16384`: **`15,673.4 tok/s`** vs `3,868.3 tok/s`, peak train VRAM **`3.267 GB`**).
- **`1B` (`15 deltanet + 5 gqa`, `1,105,670,776` params):**
  - Prefill speedup (`T = 1024..16384`): **`1.55x..1.89x`** (`T=16384`: **`760.69 ms`** fused vs `1,375.98 ms` eager).
  - Train step throughput speedup (`T = 1024..16384`): **`1.84x..3.18x`** (`5,368.7 tok/s` vs `2,821.5 tok/s` at `T=2048`; at `T=16384`: **`4,433.9 tok/s`** vs `1,392.8 tok/s`, peak train VRAM **`9.25 GB`**).

### 2.2 Node1 AMD Radeon RX 9060 XT (`orrery/fused_deltanet_hip.py`, `gfx1200`, `torch 2.9.1+rocm7.2.1`)
Source: `orrery-zero/node1/ABLATION-ZERO-HYBRID-RESULT.json` vs `orrery-round13/node1/ABLATION-V3-RESULT.json`

Matched 50-step `Orrery-v3` ablation (`seed=120203`, `lr=0.0003`):

| Metric | Round 13 `arm6_v3_hybrid` (Eager) | Orrery-Zero `arm6_v3_hybrid` (HIP) | Orrery-Zero `arm5_v3_gqa` | Speedup / Delta |
|---|---:|---:|---:|---:|
| Active / Total Params | `160.97M / 169.36M` | `160,971,071 / 169,358,655` | `144,096,911 / 152,484,495` | `—` |
| Steady-State Throughput (`tok/s`) | `132.87` | **`1,050.35`** | `1,241.84` | **`7.905x`** vs R13 (`84.6%` of pure GQA) |
| Train Wall Time (50 steps) | `950.81 s` | **`119.81 s`** | `102.39 s` | **`7.936x` faster** vs R13 |
| Eval Wall Time | `2,515.0 s` | **`206.25 s`** | `135.49 s` | **`12.194x` faster** vs R13 |
| Step-50 CE Loss | `2.3831` | **`2.3784`** | `3.3762` | `-0.9978` vs GQA (`-0.0047` vs R13) |
| Held-out Overall CE | `2.60037` | **`2.5805`** | `3.43449` | `-0.8540` vs GQA (`-0.0199` vs R13) |
| Diverging Token Acc (`correct/953`) | `0.1847` | **`0.2057`** (`196/953`) | `0.0714` (`68/953`) | **`2.88x`** vs GQA |

Live HIP kernel call counters during `arm6_v3_hybrid`: `wy_fwd=8,756`, `scan_fwd=8,756`, `scan_bwd=4,378`, `wy_bwd=4,378` (`hip_modules_loaded=1`, `301/302` nonzero grad tensors).

`2k..16k` Context Scaling (`arm6_v3_hybrid_16k` vs Round 13):

| Seq Len | R13 Prefill (ms) | Zero HIP Prefill (ms) | Speedup vs R13 | Hybrid Cache (KV + State) vs Dense | Peak VRAM |
|---:|---:|---:|---:|---:|---:|
| `2,048` | `3,375.0` | **`125.0`** | **`27.0x`** | `16.42 MB` (`12.0 + 4.42`) vs `32.0 MB` | `0.755 GB` |
| `4,096` | `1,907.0` | **`266.0`** | **`7.169x`** | `28.42 MB` (`24.0 + 4.42`) vs `64.0 MB` | `1.082 GB` |
| `8,192` | `2,937.0` | **`609.0`** | **`4.823x`** | `52.42 MB` (`48.0 + 4.42`) vs `128.0 MB` | `1.737 GB` |
| `16,384` | `5,203.0` | **`1,375.0`** | **`3.784x`** | **`100.42 MB`** (`96.0 + 4.42`) vs `256.0 MB` | `3.047 GB` |

---

## 3. WASI Bug-Fix Factory & Decontamination Breakdown

Sources: `orrery-zero/factory/FACTORY-MANIFEST.json`, `orrery-zero/factory/DECONTAMINATION-PROOF-ZERO.json`

- **Decontamination firewall:** **`blocked_hits == 0`** across **`38` evaluation sources** (`2,521` blocked entry points, `6,804` AST hashes, `33,902` 15-grams checked across all 8 generated dataset files).
- **WASI-verified workspaces (`WORK/orrery-zero/data/`, outside repo, `135,721,423` bytes staged count):** **`2,879` total** (`2,521` train, `179` dev, `179` RL pool; `704` non-failing/filtered rejected in `551.56 s`).
- **Dataset counts:**
  - Multi-turn SFT (`mt`): **`20,169` rows** (`mt_train=18,918`, `mt_dev=1,251`; tool calls: `read=7,096`, `tests=5,043`, `edit=2,926`, `final=2,688`, `shell=2,416`; output formats: `json_receipt=2,655`, `wasi_text=2,388`).
  - Single-edit SFT (`se`): **`2,548` rows** (`se_train=2,390`, `se_dev=158`, carrying `diverging` span labels).
  - LineExecutionCritic (`critic`): **`7,124` rows** (`critic_train=6,648`, `critic_dev=476`; `positive_passing=2,420`, `noop_copy=2,280`, `wasi_wrong_line_edit=2,197`, `wasi_intermediate_incomplete=227`).
  - RL pools: `rl_mt_pool=179`, `rl_se_pool=152`; `workspace_summary_receipts.jsonl=2,879`.
- **Coverage across episode modes (`7`) and defect classes (`17` = 16 Python AST + config constant mismatch):**
  - Modes: `unprompted_discovery=1,043`, `direct_repair=745`, `self_correction=447`, `config_only=197`, `already_working=149`, `readonly_inspection=149`, `ambiguous_policy=149`.
  - Defect categories: `config_constant_mismatch=197`, `wrong_return_var=194`, `inverted_condition=190`, `two_line_coupled_bug=189`, `dict_overwrite_vs_accumulate=184`, `wrong_operator=184`, `missing_edge_guard=183`, `comprehension_dict_bug=182`, `regex_string_arg_order=166`, `off_by_one=155`, `case_or_whitespace_norm_drop=138`, `wrong_accumulator_init=133`, `slice_endpoint_step=121`, `falsy_or_default_trap=104`, `early_break_vs_continue=51`, `lexicographic_vs_numeric_key=42`, `shallow_alias_input_mutation=19`.

---

## 4. End-to-End `Orrery-Zero` Hybrid Smoke Run (RTX 5070 Ti)

Sources: `orrery-zero/train/smoke_orrery_zero_phase1.py`, `orrery-zero/train/SMOKE-PHASE1-RECEIPT.json`

- **Model:** 100% random-init from-scratch `Orrery-Zero` `3:1` hybrid `Orrery-v3` (`8` trunk layers: `6 deltanet + 2 gqa`, `hidden_size=512`, `intermediate_size=1536`, `heads=8/2`, `deltanet_chunk_size=64`, `mtp_steps=2`, `logit_softcap=30.0`, `use_span_delta=True`, `use_boundary_deliberation=True` with newline boundary ID `[262]`, `use_line_critic=True`, `use_key_ridge_vault=True`, `pkm_device="cpu"`, `vocab_size=32768`; **`57,429,407` total / `49,040,799` core VRAM / `8,388,608` CPU PKM params**).
- **Execution:** `NVIDIA GeForce RTX 5070 Ti` with Triton `fused_deltanet` active (`step_0_fused_deltanet_calls=324`), **`60` steps**, **`368,134` tokens** in **`41.75 s`** (**`8,816.91 tok/s`**), peak VRAM **`4,428.37 MB` allocated / `4,898.0 MB` reserved**.
- **Loss & Gradient Audit:**
  - Train loss: `step_0=10.0315` -> `step_59=1.581083` (`early_avg_5=8.015212` -> `late_avg_5=1.553532`).
  - Held-out dev loss drop: `mt_ce_loss` `10.493083` -> **`0.608613`**, `se_total_loss` `14.318705` -> **`3.271707`**, `critic_loss` `1.253587` -> **`0.889915`**, `combined_loss` `26.065375` -> **`4.770235`**.
  - Gradients: **`0` non-finite**, **`184 / 184`** trainable parameters received non-zero finite gradients (`embed_tokens` `1/1`, `deltanet_blocks` `96/96`, `gqa_blocks` `22/22`, `loop_cond` `2/2`, `adaptive_loop` `10/10`, `pkm_and_vault` `9/9`, `span_delta_head` `18/18`, `line_critic_head` `9/9`, `mtp_heads` `16/16`, `final_norm` `1/1`).
- **Reload Parity & HF Pro Dry-Run (`WORK/orrery-zero/checkpoints/smoke-hybrid`, outside repo):**
  - Bundled custom code (`configuration_orrery.py`, `modeling_orrery.py`, `delta_core.py`, `v3_core.py`, `fused_deltanet.py`, `fused_deltanet_hip.py`, `episodic_vault.pt`), `audit_release_json` clean (`0` findings), `check_model_card` verified all `8` tags (`orrery`, `gated-deltanet`, `orrery-v3`, `span-delta`, `boundary-deliberation`, `line-critic`, `key-ridge-vault`, `custom_code`).
  - `save_pretrained` -> `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)`: **`0.0` exact CPU FP32 max abs logit diff**, **`24/24` greedy token match**, CUDA reloaded 24-token generation verified.
  - `orrery/push_to_hf.py --dry-run` -> exit `0`; `publish_factory_dataset_to_hf(..., dry_run=True)` -> `blocked_hits == 0`, `12` files (`135,721,423` bytes).

---

## 5. HF Pro Cloud, ZeroGPU Daily Harvest, Global `hf` CLI & Dual-Node Sizing

- **HF Pro Release & Cloud Burst (`orrery/push_to_hf.py`, `orrery/hf_pro_stream.py`, `orrery-zero/hf_cloud/`):**
  - `hf_pro_stream.py probe`: `hf_xet_available=True` (`hf_xet 1.8.0`), zero credential leaks.
  - `hf_jobs_burst.py`: `19` live HF hardware flavors (`DEFAULT_FLAVOR="rtx-pro-6000"` `$2.75/hr`, `DEFAULT_CREDIT_CAP_USD=1.77`, `PRO_MONTHLY_CREDITS_USD=2.00`); `orrery_cloud_train.py` dry-run `launch --profile free-credit-smoke` verified `max_minutes=35`, `estimated_cost_usd=1.6042 <= 1.77`, pre-timeout checkpoint upload (`max_minutes - safety_margin_minutes`), `HF_TOKEN` passed transiently via `secrets={...}` only on `--execute`, `pull` blocked inside `REPO`.
  - `space_zerogpu/app.py` (`run_v3_batch` / `score_v3_batch` `@gpu_decorator(duration=75)`) + `zerogpu_daily_harvest.py` (`40.0m/day` free quota, `36.0m` default cap, `ZeroGPUQuotaExceeded`, WASI `rollouts`/`score`, ledger & outputs stored under `WORK/orrery-zero/`).
  - Global `hf` CLI (`C:\Users\Nathan\AppData\Local\Programs\Python\Python312\Scripts\hf.cmd`, `2.5.0`, `user=krill156`) + `hf-cli` skill synced cleanly across `.agents`, `.codex`, `.claude`, `.gemini/config` (`skill-lint.ps1 -Strict` -> `0 errors, 0 warnings` on all 4).
- **Dual-Node Sizing (`orrery-zero/sizing/DUAL-NODE-SIZING-PLAN.json`):**
  - `main-sweetspot-bf16`: `4,530,112,624` core / `7,080,249,456` total (`9.711 GiB` Main @ 32k, `6.289 GiB` free).
  - `main-max-fp8`: `9,117,844,222` FP8 core / `13,010,158,334` total (`10.522 GiB` Main @ 32k, `5.478 GiB` free).
  - `dual-replica-sonder`: `9.711 GiB` Main + `6.020 GiB` Node1 (`0` hop transfer, `2x K=8`).
  - `asymmetric-pooled-vram`: `40L` split at layer `24` (`gqa`), `16,733,395,480` FP8/Q8 core / `20,625,709,592` total (`11.473 GiB` Main + `8.383 GiB` Node1 = `19.856 GiB` pooled, `5,120 B` single-hop / `15,360 B` 3x MTP).

---

## 6. Key Artifacts

**Tracked in Git (`publish-orrery/repository`):**
- `orrery/fused_deltanet.py`, `orrery/fused_deltanet_hip.py`, `orrery/modeling_orrery.py`, `orrery/tests/test_fused_deltanet.py`
- `orrery/ast_mutator_v2.py`, `orrery/wasi_factory.py`, `orrery/tests/test_wasi_factory.py`
- `orrery/push_to_hf.py`, `orrery/hf_pro_stream.py`, `orrery/tests/test_hf_pro_stream.py`
- `orrery-zero/benchmarks/{bench_rtx5070ti_hybrid.py,RTX5070TI-HYBRID-BENCH.json}`
- `orrery-zero/node1/{run_node1_zero_ablation.py,ABLATION-ZERO-HYBRID-RESULT.json}`
- `orrery-zero/factory/{build_orrery_zero_corpus.py,FACTORY-MANIFEST.json,DECONTAMINATION-PROOF-ZERO.json}`
- `orrery-zero/hf_cloud/{__init__.py,hf_jobs_burst.py,orrery_cloud_train.py,zerogpu_daily_harvest.py,SETUP.md,space_zerogpu/*}`
- `orrery-zero/sizing/{__init__.py,plan_dual_node_presets.py,DUAL-NODE-SIZING-PLAN.json,test_dual_node_sizing.py}`
- `orrery-zero/train/{smoke_orrery_zero_phase1.py,SMOKE-PHASE1-RECEIPT.json}`
- `orrery-zero/PHASE1-RESULTS.md`

**Local Runtime Artifacts Kept Outside Repo (`WORK/orrery-zero/`):**
- WASI-verified datasets: `WORK/orrery-zero/data/` (`135.72 MB` across SFT MT, SE, Critic, RL pools, and workspace receipts)
- Smoke checkpoint: `WORK/orrery-zero/checkpoints/smoke-hybrid/` (`185` safetensors weights + bundled custom code + tokenizer + `episodic_vault.pt`)
