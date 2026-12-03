# Orrery Round 12 & Orrery-Delta Results

Round 12 focused on fixing Round 11's code-repair stall (`old == new` no-op copying and `assisted`-mode JSON envelope leakage), scaling dual-GPU training across the RTX 5070 Ti and Node1 AMD Radeon RX 9060 XT, verifying end-to-end GGUF + Sonder logit-softcap parity, and implementing and ablating the 4-pillar **Orrery-Delta** architecture (`orrery/delta_core.py`).

All binary model weights (`.safetensors`, `.gguf`) and raw `>1 MB` dataset dumps remain local to the workstation rather than checked into Git. Reproducible scripts, frozen evaluation manifests, and full machine-audited JSON receipts live under [`orrery-round12/`](.).

## 1. 4-Model Isolated CUDA Shootout (Sealed Benchmarks + CPU/WASI Audits)

Executed under identical conditions in isolated processes (`bfloat16` autocast, `logit_softcap=30.0`, `torch.no_grad()`, greedy decoding, `max_new_tokens=240`, synthesis `512`, `host_filled_queries=false`, `constrained_generation=false`), followed by 12 model-free CPU+WASI audits ([SHOOTOUT-SUMMARY.json](evaluation/runs/SHOOTOUT-SUMMARY.json)).

| Benchmark / Metric | R11 `step-1536` | R12 `selected-1b` (80/20 blend) | `Orrery-Delta-1B` (`K=1`) | `Orrery-Delta-1B` (`K=4`) |
| --- | ---: | ---: | ---: | ---: |
| **Parameters (active / total)** | 1,009,856,512 | 1,009,856,512 | 1,011,374,727 / 1,019,762,311 | 1,011,374,727 / 1,019,762,311 |
| **R11 Historical QA** (grounded / abstain / direct) | 14/14 · 4/4 · 2/2 | 14/14 · 4/4 · 2/2 | 14/14 · 4/4 · 2/2 | 14/14 · 4/4 · 2/2 |
| **R11 Historical Coding** (frozen / work / harder) | 1/4 · 4/4 · 1/8 | 1/4 · 4/4 · **2/8** | 1/4 · 4/4 · **2/8** | 1/4 · 4/4 · 1/8 |
| **R11 Fresh QA** (grounded / answer / abstain / direct-no-lookup) | 13/14 · **18/20** · 4/4 · 1/2 | 13/14 · 17/20 · 4/4 · 0/2 | 13/14 · 17/20 · 4/4 · 0/2 | 12/14 · 16/20 · 4/4 · 0/2 |
| **R11 Fresh Coding** (repairs / working preserved) | 0/4 · 4/4 | 0/4 · 4/4 | 0/4 · 4/4 | 0/4 · 4/4 |
| **R11 Confirmation** (grounded / answer / abstain / repairs / work) | 4/6 · 6/8 · 2/2 · 0/2 · 2/2 | 4/6 · 6/8 · 2/2 · 0/2 · 2/2 | 4/6 · 6/8 · 2/2 · 0/2 · 2/2 | 4/6 · 6/8 · 2/2 · 0/2 · 2/2 |
| **R12 Fresh QA** (grounded / answer / abstain / direct) | 5/14 · 10/20 · 4/4 · 1/2 | 5/14 · 10/20 · 4/4 · 1/2 | 5/14 · 10/20 · 4/4 · 1/2 | 5/14 · 10/20 · 4/4 · 1/2 |
| **R12 Fresh Single-Edit** (repairs / changed / noop / work) | 0/8 · 4/8 · 4 · 4/4 | 0/8 · 4/8 · 3 · 4/4 | **1/8** · 4/8 · 4 · 4/4 | **1/8** · 3/8 · 5 · 4/4 |
| **R12 Fresh Multi-Turn** (repairs / read-test-edit / immutable) | 0/8 · 0/8 · 8/8 | 0/8 · 0/8 · 8/8 | 0/8 · 0/8 · 8/8 | 0/8 · 0/8 · 8/8 |
| **R12 Fresh Synthesis** (`pass@1` WASI / JSON leaks) | 0/16 (0.0%) · 0 | 1/16 (6.25%) · 0 | **2/16 (12.5%)** · 0 | 0/16 (0.0%) · 0 |

### Honest Assessment of Wins, Ties, and Failures
- **`Orrery-Delta-1B` (`K=1`) won the overall shootout:** matched `selected-1b` at **2/8** on `r11-historical` harder repairs (up from `1/8`), was the only architecture along with `K=4` to pass a sealed `r12-fresh` single-edit repair (`compact_sparse_offsets/repair`), and doubled `selected-1b` on sealed 16-task standalone Python synthesis (**2/16**, `12.5%`, solving `radix_lsb_sort` + `kmp_match_offsets`) with **0** JSON envelope leaks.
- **Dev-split highlights (`DELTA-SELECTION.json`, `SELECTION.json`):** `selected-1b` cut `all_around` `assisted_plain_qa` JSON envelope leaks from **8/10 to 0/10** while lowering `r12_single_edit_ce` (`0.1740 -> 0.1429`), `r12_mt_edit_ce` (`0.1984 -> 0.1635`), and `r12_qa_ce` (`0.1223 -> 0.1127`). `Orrery-Delta-1B` further lifted `assisted_plain_qa` exact match from **0/10 to 3/10** (`0` leaks) and lowered dev CE to `0.1381` (single-edit) and `2.2452` (assisted QA).
- **Where challenges remain:**
  - All 4 models scored **0/8** on sealed `r12-fresh` multi-turn workspace repair because in multi-turn trajectories they jumped from `docs` directly to `final` (`"Already correct."`) in 2 turns (`16` total turns) instead of running `read` -> `tests` -> `edit`.
  - Unassisted `K=4` Mental Compiler lookahead reduced dev no-ops (`4/16 -> 0/16` single-edit no-ops, `0/5 -> 1/5` ordinary dev repairs) and kept `compact_sparse_offsets/repair` on `r12-fresh`, but hurt 512-token synthesis (`2/16 -> 0/16`) and dipped `r11-fresh` QA (`17/20 -> 16/20`) because sampling diverse 512-token candidates introduced bugs while the step-193 Mental Compiler head lacked execution-grounded RL over long programs.

## 2. Node1 RX 9060 XT 4-Way Architecture Shootout (`s135m`, 300 Steps)

Equal-seed (`120203`), equal-data (`~135.3M–136.0M` active parameters, `lr=4e-4`, `300` steps) head-to-head comparison on Node1 AMD Radeon RX 9060 XT (`torch 2.9.1+rocm7.2.1`, [ABLATION-4WAY-RESULT.json](node1/ablation_4way/ABLATION-4WAY-RESULT.json)):

| Arm | Active / Total Params | Steady tok/s | Peak VRAM Alloc / Res (GB) | Held-out CE ↓ | Diverging Tok Acc ↑ | No-op Pref ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `arm1_dense` (Dense GQA) | 135.30M / 135.30M | **3,248.18** | 3.314 / 6.834 | 1.94501 | 22.04% | 0.4766 |
| `arm2_moe` (FlexOlmo 5 experts top-2 + shared) | 135.36M / 220.30M | 1,884.68 | 4.617 / 8.498 | 1.95163 | 19.41% | 0.4844 |
| **`arm3_adaptive` (Adaptive Middle Loop + 65k CPU PKM)** | 135.68M / 144.07M | 2,245.50 | 3.450 / 6.926 | **1.92544** | **22.56%** | 0.4453 |
| `arm4_delta` (All 4 Orrery-Delta Pillars) | 136.03M / 144.41M | 1,475.05 | 3.905 / 7.508 | 1.97292 | 20.25% | **0.4219** |

- **`arm3_adaptive` beat both Dense and FlexOlmo MoE** on held-out loss (**1.92544**) and diverging-token accuracy (**22.56%**), while running **19.1% faster** than MoE and using **1.17 GB less** allocated VRAM.
- **`arm4_delta`** achieved the lowest held-out no-op preference (**0.4219** vs `0.4844` MoE / `0.4766` Dense), strong mutation-gate separation (**0.3682** on diverging edits vs **0.0891** on copy tokens, a **4.13×** ratio), and **66.67%** (`32/48`) Mental-Compiler pair accuracy from random initialization within 300 steps.

## 3. Additional Dual-GPU, Memory & Runtime Verification

- **Node1 RX 9060 XT Job A (`rx-repair-delta`, [receipt.json](node1/rx-repair-delta/receipt.json)):** Rank-32 LoRA (`26,869,760` params, SHA-256 `90dd740b...`) improved held-out `paired_repair` CE (`0.13487 -> 0.13330`), 8× weighted CE (`0.32663 -> 0.31038`), and changed edits (`6/13 -> 8/13`) with `4/4` working preserved; contributed 20% to `selected-1b`.
- **Node1 RX 9060 XT Job B (`scale-2b`, [SCALE-2B-RECEIPT.json](node1/SCALE-2B-RECEIPT.json)):** Losslessly depth-expanded `step-1536` from **20 to 40 layers** (`1,009,856,512 -> 1,969,367,552` params, `444` tensors, **0.0** FP32 & BF16 max logit diff, `32/32` greedy tokens) and completed **80 full-parameter training steps** (`444/444` nonzero grads, `491.74` steady-state `tok/s`, `12.474 GiB` alloc / `13.631 GiB` reserved), reducing held-out CE from `0.111955` to `0.108533`.
- **GGUF + Sonder Runtime Parity ([FIDELITY-R12.json](runtime/FIDELITY-R12.json), [LIVE-SONDER-R12.json](runtime/LIVE-SONDER-R12.json)):** Exported `orrery-1b-r12-f16.gguf` (`2,121,659,136` B, SHA-256 `3d2c94dd8582c821f1ed544afc7b4fccb943d7fa51b43a479db55e7de6a5712d`), verified **16/16** tokenizer roundtrip and **512/512** greedy token parity (`32` steps × `16` prompts, softcapped max logit error `0.012766` vs `2.305618` uncapped), and verified live Sonder loopback serving (`0` assisted JSON leaks vs `4/4` in R11, `3/3` model-directed lookups, and full `unknown -> 42 -> 73` WASI-verified self-upgrading memory cycle).
- **Zero-Grad `EpisodicVault` Fast-Write ([EPISODIC-VAULT-DEMO.json](runtime/EPISODIC-VAULT-DEMO.json)):** Step-0-lossless `65,536`-slot CPU PKM (`0.0` diff) plus WASI-verified episode writes producing `+0.1657` / `+0.1485` target logit shifts with **0.0** orthogonal control drift and bit-exact vault tensor reload.

## 4. Local Checkpoint Inventory (Not Committed to Git)

| Artifact | Location (local workstation) | Composite / File SHA-256 |
| --- | --- | --- |
| `selected-1b` (80/20 blend, 224 tensors) | `orrery-round12/rtx/selected-1b` | `6f0efb8cbb08253b14fcdb853bcc41264a532f3fbc6cc8b62fcd5e0b8c5c9a5b` |
| `orrery-delta-1b` (4-pillar 1B, `pkm_device=cpu`) | `orrery-round12/delta/orrery-delta-1b` | `93850d4a85c131e3621db7c7b24b778b6933aa21843667b8f5f7bbbe7c9f8a7b` |
| `orrery-1b-r12-f16.gguf` (F16 GGUF, 2,121,659,136 B) | `orrery-round12/runtime/orrery-1b-r12-f16.gguf` | `3d2c94dd8582c821f1ed544afc7b4fccb943d7fa51b43a479db55e7de6a5712d` |
