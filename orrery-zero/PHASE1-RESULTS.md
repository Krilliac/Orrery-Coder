# Orrery-Zero Verification, Benchmarks & Ablation Results

> **Generated deterministically** by `orrery-zero/scripts/render_phase1_results.py` directly from verified JSON receipts (`P2`/`P3`). Do not hand-edit numbers.

## 1. E1 Evaluation Harness & Open Control Track (`[MEASURED]` + `[PUBLISHED]`)

- **Prompt formats & stop rules:** `humaneval` (164 problems) and `mbpp_sanitized` (257 problems), evaluated deterministically inside CPython WASI on `cuda:0` (`cuda_available=True`).

| Model | Params | Held-out `bpb` | HumanEval Greedy | HumanEval `n=20` pass@1 / pass@10 | MBPP-sanitized Greedy | MBPP `n=20` pass@1 / pass@10 |
|---|---:|---:|---:|---:|---:|---:|
| `HuggingFaceTB/SmolLM2-135M` | 134,515,008 | `0.5312` (738 docs) [MEASURED] | 0/164 (0.0%, 95% CI [0.0%, 2.3%]) [MEASURED] | 0.0000 / 0.0000 [MEASURED] | 14/257 (5.4%, 95% CI [3.3%, 8.9%]) [MEASURED] | 0.0267 / 0.1450 [MEASURED] |
| `HuggingFaceTB/SmolLM2-360M` | 361,821,120 | `0.4434` (738 docs) [MEASURED] | 0/164 (0.0%, 95% CI [0.0%, 2.3%]) [MEASURED] | 0.0003 / 0.0030 [MEASURED] | 48/257 (18.7%, 95% CI [14.4%, 23.9%]) [MEASURED] | 0.0949 / 0.3596 [MEASURED] |
| `Qwen/Qwen2.5-Coder-0.5B` | 494,032,768 | `0.3700` (738 docs) [MEASURED] | 45/164 (27.4%, 95% CI [21.2%, 34.7%]) [MEASURED] | 0.2195 / 0.5356 [MEASURED] | 118/257 (45.9%, 95% CI [39.9%, 52.0%]) [MEASURED] | 0.3385 / 0.6712 [MEASURED] |
| `Qwen/Qwen2.5-Coder-1.5B` | 1,543,714,304 | `0.2974` (738 docs) [MEASURED] | 68/164 (41.5%, 95% CI [34.2%, 49.1%]) [MEASURED] | 0.3698 / 0.7515 [MEASURED] | 139/257 (54.1%, 95% CI [48.0%, 60.1%]) [MEASURED] | 0.4663 / 0.7852 [MEASURED] |
| `D:\CodexScratch\orrery-coder-20261201\runs\foundation-03\github-consumer\checkout\checkpoints\dense-214m` | 213,953,536 | `0.9221` (738 docs) [MEASURED] | 3/164 (1.8%, 95% CI [0.6%, 5.2%]) [MEASURED] | 0.0174 / 0.0649 [MEASURED] | 14/257 (5.4%, 95% CI [3.3%, 8.9%]) [MEASURED] | 0.0461 / 0.1904 [MEASURED] |

**E2 Published Token-Scale Calibration (`[PUBLISHED]`):**
- `DeepSeek-Coder 1.3B` (`1.3B` params): `~2T` tokens (`[PUBLISHED]`).
- `Qwen2.5-Coder 1.5B` (`1.5B` params): `~5.5T` tokens (`[PUBLISHED]`).
- `StarCoder2-3B` (`3B` params): `>3T` tokens (`[PUBLISHED]`).
- `phi-1` (`1.3B` params): `~7B unique / >50B seen` tokens (`[PUBLISHED]`, HumanEval `50.6%`).

## 2. A1 Matched Core Ablation (Dense GQA vs 3:1 Hybrid)

- **Matched specification (`[MEASURED]`):** Dense GQA `149,449,472` params (`inter=2688`) vs 3:1 Hybrid `149,808,560` params (`inter=2240`, param delta `0.2397%`), all add-ons disabled, `5,000,000` tokens/arm across `2` seed(s) (`[1337, 2027]`) on `cuda:0`.
- **Decision (`PROVISIONAL_PILOT_ONLY_KEEP_DENSE_GQA`):** GQA mean `bpb=2.121065` (spread `0.000576`) vs Hybrid mean `bpb=2.002661` (spread `0.014709`), delta `0.118403` [MEASURED]; 32k cache savings `381.75` MB [MEASURED]. Run used 5,000,000 tokens/arm (< 300M full Gate-1 threshold); dense GQA remains default until 300M x 2 seeds completes.

**arm1_gqa** (`2` seed(s)):
- Seed `1337` (`153` steps, `5,013,504` tokens): `final_bpb=2.121353` [MEASURED], `19,498.48` tok/s [MEASURED], peak VRAM `9091.12` MB [MEASURED], >8400-tok retrieval CE `9.155893` (`bpb=13.209162`) [MEASURED].
- Seed `2027` (`153` steps, `5,013,504` tokens): `final_bpb=2.120777` [MEASURED], `19,554.38` tok/s [MEASURED], peak VRAM `9089.49` MB [MEASURED], >8400-tok retrieval CE `9.473258` (`bpb=13.667022`) [MEASURED].
**arm2_hybrid** (`2` seed(s)):
- Seed `1337` (`153` steps, `5,013,504` tokens): `final_bpb=1.995307` [MEASURED], `18,159.98` tok/s [MEASURED], peak VRAM `10513.88` MB [MEASURED], >8400-tok retrieval CE `8.947981` (`bpb=12.909208`) [MEASURED].
- Seed `2027` (`153` steps, `5,013,504` tokens): `final_bpb=2.010016` [MEASURED], `18,438.97` tok/s [MEASURED], peak VRAM `10505.12` MB [MEASURED], >8400-tok retrieval CE `8.746001` (`bpb=12.617813`) [MEASURED].

| Context `T` | GQA Prefill (ms) | Hybrid Prefill (ms) | GQA Cache (MB) | Hybrid Cache (MB) | GQA Peak VRAM (MB) | Hybrid Peak VRAM (MB) |
|---:|---:|---:|---:|---:|---:|---:|
| `2,048` | `17.384` | `17.745` | `32.0` | `10.25` | `698.08` | `863.59` |
| `8,192` | `88.448` | `71.992` | `128.0` | `34.25` | `1666.25` | `2336.64` |
| `16,384` | `260.919` | `178.61` | `256.0` | `66.25` | `2958.19` | `4300.76` |
| `32,768` | `820.223` | `441.44` | `512.0` | `130.25` | `5542.31` | `8228.85` |

## 3. Kernel Benchmarks & Legacy Phase-1 Node1 Receipt (`[MEASURED]`)

- **RTX 5070 Ti Kernel Benchmark (`NVIDIA GeForce RTX 5070 Ti`, `torch 2.14.1+cu130`, dtype `bfloat16`, active backend `triton`):**
- **Scale `s135m` (`152,167,856` params, `deltanet=12, gqa=4`, single benchmark sweep):**

| Seq `T` | `eager` prefill (ms) / train (tok/s) / VRAM (GB) | `fla` prefill (ms) / train (tok/s) / VRAM (GB) | `orrery_fused` prefill (ms) / train (tok/s) / VRAM (GB) | `gqa` prefill (ms) / train (tok/s) / VRAM (GB) |
|---:|---:|---:|---:|---:|
| `2,048` | `79.97` ms / `3,914.3` tok/s / `0.89` GB [MEASURED] | `16.91` ms / `23,823.7` tok/s / `0.774` GB [MEASURED] | `21.01` ms / `17,313.8` tok/s / `0.87` GB [MEASURED] | `16.54` ms / `25,571.0` tok/s / `0.763` GB [MEASURED] |
| `4,096` | `146.54` ms / `4,611.7` tok/s / `1.139` GB [MEASURED] | `30.81` ms / `28,146.7` tok/s / `0.917` GB [MEASURED] | `36.68` ms / `19,801.6` tok/s / `1.013` GB [MEASURED] | `34.06` ms / `24,395.3` tok/s / `0.879` GB [MEASURED] |
| `8,192` | `271.16` ms / `4,441.4` tok/s / `1.633` GB [MEASURED] | `69.84` ms / `25,025.7` tok/s / `1.186` GB [MEASURED] | `81.62` ms / `17,509.7` tok/s / `1.287` GB [MEASURED] | `88.52` ms / `18,384.4` tok/s / `1.084` GB [MEASURED] |
| `16,384` | `598.93` ms / `3,976.4` tok/s / `2.714` GB [MEASURED] | `171.05` ms / `20,426.2` tok/s / `1.818` GB [MEASURED] | `205.37` ms / `14,848.3` tok/s / `1.974` GB [MEASURED] | `266.75` ms / `12,079.7` tok/s / `1.661` GB [MEASURED] |

- **Scale `1B` (`1,105,667,704` params, `deltanet=15, gqa=5`, single benchmark sweep):**

| Seq `T` | `eager` prefill (ms) / train (tok/s) / VRAM (GB) | `fla` prefill (ms) / train (tok/s) / VRAM (GB) | `orrery_fused` prefill (ms) / train (tok/s) / VRAM (GB) | `gqa` prefill (ms) / train (tok/s) / VRAM (GB) |
|---:|---:|---:|---:|---:|
| `2,048` | `132.77` ms / `2,825.1` tok/s / `4.787` GB [MEASURED] | `75.03` ms / `6,728.2` tok/s / `4.56` GB [MEASURED] | `83.15` ms / `5,388.2` tok/s / `4.686` GB [MEASURED] | `71.74` ms / `6,974.4` tok/s / `4.459` GB [MEASURED] |
| `4,096` | `262.86` ms / `3,091.9` tok/s / `5.37` GB [MEASURED] | `149.90` ms / `6,521.2` tok/s / `4.922` GB [MEASURED] | `162.08` ms / `5,284.0` tok/s / `4.982` GB [MEASURED] | `150.29` ms / `6,397.2` tok/s / `4.772` GB [MEASURED] |
| `8,192` | `594.33` ms / `2,459.6` tok/s / `6.561` GB [MEASURED] | `323.67` ms / `5,989.1` tok/s / `5.664` GB [MEASURED] | `353.01` ms / `4,961.1` tok/s / `5.784` GB [MEASURED] | `356.08` ms / `5,182.9` tok/s / `5.432` GB [MEASURED] |
| `16,384` | `1,307.85` ms / `1,460.4` tok/s / `8.945` GB [MEASURED] | `708.10` ms / `5,360.0` tok/s / `7.149` GB [MEASURED] | `761.14` ms / `4,545.7` tok/s / `7.388` GB [MEASURED] | `902.36` ms / `3,879.9` tok/s / `6.744` GB [MEASURED] |

- **Node1 RX 9060 XT Legacy 50-Step v3 Ablation (`AMD Radeon RX 9060 XT`, seed `120203` — 1 seed, 50 steps, un-matched params + all pillars on):** `arm6_v3_hybrid` (`169,358,140` params) ran at `1328.63` tok/s vs `arm5_v3_gqa` (`152,483,980` params) at `1710.59` tok/s [MEASURED] (vs Round 13 eager baseline `132.87` tok/s -> `9.999x` vs eager). Held-out supervised CE (`32129` tokens): `2.62787` vs `3.44115` (not adopted as trunk evidence pending A1). At `16k` context on Node1, hybrid prefill measured `1358.06` ms (`100.42` MB cache) vs dense `arm1_dense_16k` `757.58` ms (`256.0` MB cache) [MEASURED].

## 4. Tokenizer, Pretraining Shards, WASI Factory & Decontamination

- **Tokenizer V2 (`B7`, `tok32k_code_v2`):** `32768` vocab, sha256 `5d1b9e1d842720e3...`, Python whitespace share `7.11%` (`3.483` chars/tok), C++ whitespace share `9.78%` (`3.340` chars/tok, combined delta vs `Qwen/Qwen2.5-Coder-0.5B` `9.69%`) [MEASURED].
- **Pretraining Corpus (`B8`):** `57,766,009` unique train tokens, `2,381,593` held-out repo-split val tokens, `max_recommended_budget_tokens=231,064,036` (<= 4x unique cap) [MEASURED].
- **WASI SFT/RL Factory (`FACTORY-MANIFEST.json`):** `2,518` verified workspaces (train `2,121`, dev `213`, rl `184`, edit-stage WASI episodes `2,122`), MT trajectories `2,334` / SE views `2,213` / Critic views `4,317`, `allow_llm_generated_seeds=False` [MEASURED].
- **Decontamination (`DECONTAMINATION-PROOF-ZERO.json`):** `blocked_hits=0` across `38` eval sources (`blocked_ast_hashes=6,804`, `blocked_15grams=33,902`) [MEASURED].

## 5. Sizing Plan, Cloud Calibration & Local Smoke Receipt

**Dual-Node Presets (`DUAL-NODE-SIZING-PLAN.json`):**
- `zero-core-smoke-60m` (`trainable`): core `39,331,328` / total `39,331,328` params, FP32-master train VRAM `1.223 GiB`, CPU table `0.0 GB`, GGUF `True` (`[PROJECTED]` budget formulas), `trainable_locally=True`.
- `zero-core-150m-gqa` (`trainable`): core `149,449,472` / total `149,449,472` params, FP32-master train VRAM `2.729 GiB`, CPU table `0.0 GB`, GGUF `True` (`[PROJECTED]` budget formulas), `trainable_locally=True`.
- `zero-core-150m-hybrid` (`trainable`): core `149,808,560` / total `149,808,560` params, FP32-master train VRAM `2.693 GiB`, CPU table `0.0 GB`, GGUF `False` (`[PROJECTED]` budget formulas), `trainable_locally=True`.
- `zero-core-350m-gqa` (`trainable`): core `351,326,208` / total `351,326,208` params, FP32-master train VRAM `5.339 GiB`, CPU table `0.0 GB`, GGUF `True` (`[PROJECTED]` budget formulas), `trainable_locally=True`.
- `main-sweetspot-bf16` (`serving_only`): core `4,530,112,109` / total `7,080,248,941` params, FP32-master train VRAM `52.626 GiB`, CPU table `38.65 GB`, GGUF `False` (`[PROJECTED]` budget formulas), `trainable_locally=False`.
- **Calibration (`B6`, `zero-core-150m-gqa` on `local-rtx-5070-ti (target: rtx-pro-6000 @ $2.75/hr [PROJECTED])`):** measured `24,887.90` tok/s, `22.3169` TFLOPS [MEASURED]; `32,580,523.64` tok/USD @ `$2.75/hr` [PROJECTED].
- **Calibration (`B6`, `zero-core-350m-gqa` on `local-rtx-5070-ti (target: rtx-pro-6000 @ $2.75/hr [PROJECTED])`):** measured `12,292.00` tok/s, `25.911` TFLOPS [MEASURED]; `16,091,345.45` tok/USD @ `$2.75/hr` [PROJECTED].
- **Cloud Preflight (`T3`, `zero-core-smoke-60m` on `cuda`):** passed=`True` (`init_ce=10.4677`, `overfit_ce=0.049388`, `resume_diff=0.0`) [MEASURED].
- **Local RTX 5070 Ti Smoke (`SMOKE-PHASE1-RECEIPT.json`):** `39,331,328` params (`muon` via `orrery.train_lm.main`), `60` steps (`122,880` tokens) at `15,042.10` tok/s, val `10.4933` -> `6.7405`, reload diff `0.0` [MEASURED].

---
*Verify freshness with `python orrery-zero/scripts/render_phase1_results.py --check`.*
