# 05 — Compute platforms: NVIDIA and AMD, Windows and Linux

> Historical research snapshot; see [source and status](README.md#source-and-status).

This document describes every machine used by the project, what software stack runs on each, what was
measured, and how failures are observed. Numbers are measurements unless marked *(spec)* or *(estimate)*.

## 1. Topology

```mermaid
flowchart TB
  subgraph WS["Workstation (Windows 11 Pro)"]
    CPU1["Ryzen 9 9900X3D, 12C/24T, 31 GB RAM"]
    G1["RTX 5070 Ti 16 GB<br/>Blackwell sm_120<br/>driver 610.88"]
    PY1[".venv-cuda: Python 3.12.10<br/>PyTorch 2.14.1+cu130, cuDNN 9.24<br/>TorchAO (FP8)"]
    EXP["astra_wt/<br/> orrery-fixes (dev), orrery-exp*, data/shards_v1,<br/> exp_runs/, profile_runs/"]
  end
  subgraph N1["Node1 (Windows 11 + WSL2 Ubuntu 24.04)"]
    CPU2["Ryzen 7 255 (Zen 4 APU), 14 threads visible in WSL<br/>45.8 GB RAM"]
    IG["Radeon 780M iGPU<br/>gfx1103 (HIP device 0)"]
    G2["RX 9060 XT 16 GB (eGPU)<br/>RDNA4 gfx1200 (HIP device 1)<br/>driver 32.0.32029.2010"]
    ROCW["Windows: ROCm 7.2.1 PyTorch<br/>ROCM_BENCH_VENV (torch 2.9.1+rocm7.2.1)"]
    ROCL["WSL2: ROCm 7.2.1 + librocdxg<br/>/root/rocmvenv (in progress)"]
    GW["GpuWatch9060 scheduled task<br/>GPUWATCH_LOG_DIR"]
  end
  WS -- "ssh node1-link (scp, remote PowerShell, wsl)" --> N1
```

## 2. NVIDIA path — RTX 5070 Ti on Windows (production trainer)

| Component | Version / value |
|---|---|
| GPU | GeForce RTX 5070 Ti, 16,303 MiB, sm_120 (consumer Blackwell) |
| Driver | 610.88 |
| PyTorch | 2.14.1+cu130 (CUDA 13.0), cuDNN 9.24.0 |
| Python | 3.12.10 (`astra_construct0/.venv-cuda`) |
| Compiler | `torch.compile` (Inductor → Triton) — +43 % throughput vs eager at the same b8 a4 layout (41,478 vs 28,998 tok/s median, `profile_runs/runs_summary.txt`; the compiled run was partly contended, `04_experiments.md` §5) |
| FP8 | TorchAO float8 training (`--fp8`) — +25 % steady throughput (57,488 vs 45,919 tok/s, +22 % on session averages), final loss 0.0044 above the bf16 arm at 100M tokens, which is no detectable difference at n=1 |
| Attention | SDPA with selectable backend (`--attn-backend auto|cudnn|efficient|math`); cuDNN +7 % vs auto (steady, E0: 45,740 / 45,919 vs 42,845) |

Measured on `1b-core` (seq 1024, 32,768 tokens/step; steady medians of per-interval rates, E0): 45.9k tok/s
bf16 + cuDNN (seed 2), 57.5k tok/s FP8 + cuDNN; large GEMMs 90–96 TFLOPS (`profile_runs/micro_out.txt`);
≈ 64 TFLOPS achieved under the `6N + 12·L·d·seq` FLOP count of `profile_runs/analyze_runs.py` (the b16 a2 profile
run, 43,116 tok/s; about 59 TFLOPS in the plain 6N convention at 45.9k tok/s); 97.6 % GPU-busy in the profile
window. Details: `04_experiments.md`.

Operational notes:
- One training job at a time; test lanes must use `CUDA_VISIBLE_DEVICES=-1` (`06_pitfalls.md` P-01).
- Long queues run as detached processes so an orchestration-session restart cannot stop them (P-14).

## 3. AMD path — RX 9060 XT

### 3.1 Why this card is in the design

RDNA4's matrix units have high low-precision throughput relative to its bf16 training performance and
memory bandwidth. The intended roles are **forward-only** and decoupled from the trainer:

1. Online data selection (RHO-LOSS-style scoring of candidate batches with a recent checkpoint).
2. Actor in an actor/learner split for RL post-training rollouts (rewards are programmatic checks, never
   another model — see `07_methodology_and_integrity.md`).

### 3.2 Windows: ROCm 7.2.1 PyTorch (measured 2026-11-28)

Install: AMD's Windows PyTorch wheels (`repo.radeon.com/rocm/windows/rocm-rel-7.2.1/`: `rocm_sdk_core`,
`rocm_sdk_devel`, `rocm_sdk_libraries_custom`, `rocm-7.2.1.tar.gz`, `torch-2.9.1+rocm7.2.1`), Python 3.12
only, in `ROCM_BENCH_VENV`. `torch.version.hip = 7.2.53211`. Required: `HIP_VISIBLE_DEVICES=1` (P-08).

Benchmark (`rocm_bench.py`; results `ROCM_BENCH_RESULTS_GLOB`):

| Test | Result |
|---|---|
| bf16 GEMM n=4096 / 8192 | 68.7 / 41.4 TFLOPS |
| fp16 GEMM n=4096 / 8192 | 68.3 / 41.5 TFLOPS |
| fp32 GEMM n=4096 / 8192 | 8.2 / **0.6** TFLOPS (P-12) |
| bf16, 1b-core GEMM shapes (M=16384) | 1024→2816: 59.7; 2816→1024: 68.8; 1024→1024: 11.4; 1024→32768 (LM head): 40.5 TFLOPS |
| FP8 `_scaled_mm` e4m3fn n=4096 / 8192 | 113.4 / 78.9 TFLOPS, rel. err 0.29 % / 0.34 % |
| FP8 `_scaled_mm` e5m2 n=4096 / 8192 | 115.8 / 78.9 TFLOPS, rel. err 0.28 % / 0.26 % |
| FP8 e4m3fn**uz** | not supported (`HIPBLAS_STATUS_NOT_SUPPORTED`) |
| INT8 `_int_mm` | process crash (P-10) |
| SDPA flash / mem-efficient | no kernel available (P-11) |
| SDPA math, B8 H16 S1024 D64 causal | 76.5 ms fwd, 169 ms fwd+bwd |
| Device copy bandwidth | 225.5 GB/s (spec 320 GB/s) |
| `torch.compile` | unavailable (no Triton) |
| Process exit | hangs holding VRAM (P-09) |

Comparison point, with its limits: the 5070 Ti's bf16 GEMMs at the 1b-core training shapes measured 90.5–96.4
TFLOPS (`profile_runs/micro_out.txt`); the 9060 XT's FP8 `_scaled_mm` measured 113–116 TFLOPS at n=4096 but only
78.9 at n=8192 (table above). This compares FP8 on one card with bf16 on the other, at different sizes: the 5070
Ti's FP8 GEMMs were not micro-benchmarked (TorchAO FP8 was used in training only), and at n=8192 the 9060 XT's FP8
(78.9) is below the 5070 Ti's bf16. The role design therefore rests on an unproven hypothesis (that the 9060 XT's
FP8 is useful for forward passes at the sizes the roles need), not on a like-for-like measured advantage; the
size dependence is itself unexplained (`08_nvidia_vs_amd.md` §7). On Windows, attention throughput (math path
only) makes a full-model forward impractical. *Estimate* (arithmetic, attention only): 76.5 ms per attention
forward at B=8, S=1024 (8,192 tokens) × 16 layers = 1.224 s per 8,192 tokens, an upper bound of
8,192 ÷ 1.224 ≈ 6.7k tok/s that ignores all GEMMs, so the real figure is lower.

### 3.3 Linux via WSL2: ROCm 7.2.1 + ROCDXG (in progress)

AMD's current WSL route ("ROCDXG", production with Adrenalin 26.2.2 + ROCm 7.2.1) bridges the Linux ROCm
runtime to the Windows driver through `/dev/dxg` with `librocdxg`, replacing the legacy roc4wsl
packages. The RX 9060 XT is listed in the librocdxg 7.2.x support row. Install sequence used
(`wsl_rocm_install.sh`, `wsl_torch_install.sh`):

```mermaid
sequenceDiagram
  participant W as Windows host (Adrenalin driver)
  participant U as WSL2 Ubuntu 24.04
  U->>U: remove stale distro ROCm 5.x packages
  U->>U: amdgpu-install 7.2.1 (noble) --usecase=rocm --no-dkms
  U->>U: librocdxg release .deb (sha256 checked against GitHub asset digest), ldconfig
  U->>W: HSA_ENABLE_DXG_DETECTION=1 → ROCr loads librocdxg → /dev/dxg
  U->>U: rocminfo lists gfx1200
  U->>U: venv: torch 2.9.1+rocm7.2.1 (lw) + triton 3.5.1+rocm7.2.1 (repo.radeon.com manylinux)
  U->>U: rocm_bench.py (same suite as Windows)
```

Questions this answers: do flash/mem-efficient SDPA kernels (AOTriton) and `torch.compile` work on gfx1200
under WSL; does INT8 work; is the fp32 collapse platform-specific.

**Result (2026-11-28 17:00):** installation succeeded (`rocminfo` and PyTorch enumerate gfx1200), but the
first GPU kernel hung the engine twice (bug check 0x141), leaving the card in Code 43 until a host reboot.
No benchmark numbers could be taken. Analysis and next experiments: `06_pitfalls.md` P-21.

## 4. Failure observability on Node1 (`GpuWatch9060`)

Installed 2026-11-28 as a SYSTEM scheduled task (at startup, restart every 1 min on failure, no time
limit) running `GPUWATCH_SCRIPT`; output in `GPUWATCH_LOG_DIR`:

| File | Content |
|---|---|
| `gpu_YYYYMMDD.csv` | Every 5 s: live display-device status/problem code (phantoms excluded), 3D and compute engine utilisation and dedicated VRAM per adapter LUID, CPU %, available RAM. Each line is appended and closed immediately, so the last line before a gap timestamps a hang or power loss. |
| `events_YYYYMMDD.log` | New System/Application events from display/AMD driver, WHEA (PCIe), Kernel-PnP (AMD/display only), Kernel-Power, EventLog 6005/6006/6008, BugCheck, WER; new LiveKernelReports files |
| `snapshot_*.txt` | Written on a trigger (TDR/WHEA/BugCheck event, new live dump, device status change or disappearance): PnP state, `hipInfo`, GPU engines > 1 %, top processes, last 15 min of System warnings/errors, newest live dumps |
| `boots.log` | Watcher start, boot time, whether the previous shutdown was unexpected, adapter list with PCI IDs and driver versions |

```mermaid
stateDiagram-v2
  [*] --> Sample: every 5 s
  Sample --> Sample: append CSV row
  Sample --> Events: query providers since last time
  Events --> Snapshot: TDR / WHEA / BugCheck / LiveKernelEvent
  Sample --> Snapshot: device status change or disappearance
  Sample --> Dumps: every 30 s list LiveKernelReports
  Dumps --> Snapshot: new dump file
  Snapshot --> Sample
```

Adapter LUID `0x00000000_0x00013f64` is the RX 9060 XT (identified by its dedicated-memory counter
rising to 5.4 GB during the benchmark).

Findings to date are in `06_pitfalls.md` P-13.

## 5. Rented GPUs (survey, 2026-11-28; not yet used)

Prices from provider pages (Hostinger GPU hosting; RunPod pricing page dated 2026-11-26), USD/GPU-hour:

| GPU | Hostinger | RunPod Community / Secure | Speed vs 5070 Ti *(estimate)* |
|---|---|---|---|
| B200 | 4.50 (7.38 "Dedicated") | 5.98 / 8.99 | ~15× (900 TFLOPS assumed achieved vs 58.9; `04_experiments.md` §9) |
| H200 | 2.34 | 3.59 / 5.29 | ~6–7× |
| H100 SXM | — | 2.69 / 4.39 | ~6× |
| A100 80 GB | 1.55 | 1.39 (SXM) / 2.19 | ~2× |
| RTX 5090 | 0.64 | 0.69 / 1.39 | ~2× |
| RTX 4090 | 0.42 | 0.34 / 0.89 | ~1× |

Hostinger bills whole hours while an instance exists; RunPod bills per second. Estimated cost of the
1b-core main run is ~$20–30 on any of B200/H200/H100/5090. Protocol before use: a one-hour benchmark of the
gate configuration on each candidate to measure real tok/s and loss agreement with the 5070 Ti.
