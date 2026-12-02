# 08 — NVIDIA vs AMD: a side-by-side record

> Historical research snapshot; see [source and status](README.md#source-and-status).

This document compares the two GPU vendors as they behaved *for this project*: the same PyTorch code, the
same micro-benchmarks where possible, and the operational differences that decide which card does which
job. Measurements are from 2026-11-28 unless noted; spec figures are labelled *(spec)* and should be
checked against the vendor datasheet before being cited.

## 1. Hardware under test

| | NVIDIA GeForce RTX 5070 Ti | AMD Radeon RX 9060 XT |
|---|---|---|
| Architecture | Blackwell (consumer), sm_120 | RDNA4, gfx1200 |
| Memory | 16 GB GDDR7 (16,303 MiB usable) | 16 GB GDDR6 (15.92 GB reported by HIP) |
| Bandwidth | 896 GB/s *(spec)* | 320 GB/s *(spec)*; 225.5 GB/s measured device copy |
| Host | Workstation, PCIe slot | Node1, external GPU (dock/link), shares host with a Radeon 780M iGPU |
| Driver | 610.88 | 32.0.32029.2010 (Adrenalin) |
| Role in Orrery | **Trainer** (all pre-training) | **Forward-only side roles** (data scoring, rollout actor) — pending a working Linux stack |

## 2. Software stacks

| Layer | NVIDIA (Windows) | AMD (Windows) | AMD (WSL2 Linux) |
|---|---|---|---|
| Runtime | CUDA 13.0 | HIP 7.2 (ROCm 7.2.1 SDK wheels) | ROCm 7.2.1 via ROCDXG (`librocdxg`, `/dev/dxg`) |
| PyTorch | 2.14.1+cu130 | 2.9.1+rocm7.2.1 (AMD build, Python 3.12 only) | 2.9.1+rocm7.2.1 "lw" + Triton 3.5.1 (AMD manylinux) |
| PyTorch device API | `torch.cuda.*` | `torch.cuda.*` (HIP behind the same API) | same |
| Device masking | `CUDA_VISIBLE_DEVICES` (use `-1`, not `""`, to hide all) | `HIP_VISIBLE_DEVICES=1` mandatory (iGPU fault) | via ROCr device enumeration (TBD) |
| GEMM library | cuBLAS/cuBLASLt, CUTLASS | hipBLAS/hipBLASLt, rocBLAS | same |
| Attention | cuDNN / CUTLASS mem-efficient / flash SDPA | **math only** | AOTriton expected (to be measured) |
| Compiler | `torch.compile` (Inductor → Triton) | **none** (no Triton) | Triton 3.5.1 (to be measured) |
| FP8 training | TorchAO float8 (measured +25 % steady throughput, `04_experiments.md` §3) | not attempted (vendor: "No ML training support" on Windows) | to be measured |
| Profiler | `torch.profiler` with CUDA events | not attempted | vendor: ROCm profiler/debugger unsupported on WSL |
| Debug artefacts on failure | Xid/TDR events | TDR live dumps (WATCHDOG, AMD_WATCHDOG) | — |

## 3. Measured throughput (same benchmark script where applicable)

| Test | RTX 5070 Ti | RX 9060 XT (Windows ROCm) |
|---|---|---|
| bf16 GEMM, large training shapes | 90.5–96.4 TFLOPS at the 1b-core shapes (`profile_runs/micro_out.txt`, M=8192 and M=16384; the profile's kernels are CUTLASS) | 59.7–68.8 TFLOPS (FFN shapes); 40.5 (LM head 1024→32768); 11.4 (1024→1024) |
| bf16 GEMM square n=4096 / 8192 | — | 68.7 / 41.4 TFLOPS |
| FP8 GEMM | used via TorchAO in training (not micro-benchmarked) | **113–116 TFLOPS** at n=4096 (e4m3fn, e5m2), 78.9 at 8192; rel. err ≈ 0.3 % |
| FP8 fnuz formats | n/a | unsupported |
| INT8 GEMM | not tested | crashes process |
| fp32 GEMM | not tested | 8.2 → 0.6 TFLOPS (n=4096 → 8192) |
| Attention fwd, B8 H16 S1024 D64 causal | fwd+bwd (not fwd only): cuDNN 1.37 ms, memory-efficient 2.09 ms (`micro_out.txt`); attention = 15.8 % of summed kernel time (15.5 % of wall) in the profile | 76.5 ms fwd, 169 ms fwd+bwd (math path, ≈ 0.2 TFLOPS fwd) |
| End-to-end 1b-core training | 45.9k tok/s bf16, 57.5k tok/s FP8 (steady medians, E0) | not runnable usefully on Windows |
| Process exit | clean | hangs holding VRAM |

Reading, with limits: the RDNA4 card's measured FP8 throughput at n=4096 (113–116 TFLOPS) is above the NVIDIA
card's measured bf16 throughput (90.5–96.4 TFLOPS), but at n=8192 it is not (78.9 vs 90.5–96.4 for the closest
5070 Ti shape, M=16384). The comparison is FP8 on one card against bf16 on the other, at different sizes, and
the 5070 Ti's FP8 GEMMs were not micro-benchmarked (FP8 was only used end to end through TorchAO); a like-for-like
comparison needs both cards' FP8 and bf16 at the same shapes. The forward-only role design is a hypothesis
motivated by the n=4096 figure, not a measured like-for-like advantage. On Windows any advantage is unusable
because attention has no fast kernel and nothing can be compiled; the WSL2 measurement decides whether it
becomes usable.

## 4. Numerics: FP8 format compatibility

| Format | NVIDIA Blackwell | AMD RDNA4 (gfx12) | Note |
|---|---|---|---|
| `float8_e4m3fn` (OCP) | yes | yes | Input and weight format in the TorchAO 0.18.0 default recipe used in training (`02_training_system.md`) |
| `float8_e5m2` (OCP) | yes | yes | grad_output format in the same recipe |
| `float8_e4m3fnuz` / `e5m2fnuz` | no | no (`HIPBLAS_STATUS_NOT_SUPPORTED`) | fnuz is the CDNA3 (MI300) format; do not assume "AMD ⇒ fnuz" |

Consequence: a checkpoint scored or served in FP8 can use identical OCP formats on both vendors, so
forward-only roles on the AMD card can share quantisation code with NVIDIA-side tooling.

## 5. Operational differences that cost time

| Topic | NVIDIA | AMD | Ref. |
|---|---|---|---|
| Multi-GPU visibility | Unused devices harmless | Unsupported iGPU visible ⇒ access violation | P-08 |
| Process lifecycle | normal | exit hang; stop by PID after checking command line | P-09 |
| Library coverage on Windows | complete for this project | no SDPA fast paths, no Triton, no INT8 | P-10, P-11 |
| Large fp32 GEMM | not observed | 0.6 TFLOPS at n=8192 | P-12 |
| Hardware stability | stable | eGPU drops off bus; TDR 0x141, device-lost 0x193, start-failed 0x1B0 | P-13 |
| Observability | `nvidia-smi` (util, memory, power, per-process) | no `nvidia-smi` equivalent used on Windows; Windows perf counters per adapter LUID + event log + live dumps (`GpuWatch9060`) | 05 §4 |
| Install | one wheel index | Windows: four SDK wheels + torch, Python 3.12 only; WSL: amdgpu-install `--no-dkms` + librocdxg + AMD wheels; remove distro ROCm 5.x first | 05 §3 |

## 6. Portability rules adopted in the codebase

1. Use the `torch.cuda` API and `device="cuda"`; it maps to HIP on ROCm builds. Never branch on vendor for
   ordinary tensor code.
2. Choose devices by **name**, not ordinal (the benchmark selects the first device whose name contains
   "9060"), and mask unsupported devices with the vendor's visibility variable before Python starts.
3. Treat every optional fast path as optional: attention backends fall back at selection time (cudnn → efficient → math; an
   error inside a selected kernel is not retried, `06_pitfalls.md` P-22) and the *requested* backend is logged
   (`SDPA backend: cudnn (16 attention modules)`), not the kernel that actually ran; `torch.compile` must be switchable off; FP8 must be a flag, never a default
   without a parity run.
4. FP8: OCP formats only.
5. Benchmarks record failures as data (each test isolated; the error string is stored in the JSON) rather
   than aborting, so a support matrix falls out of one run.

## 7. Open questions

- WSL2/ROCDXG: the first attempt hung the engine (0x141) and left the card in Code 43 (P-21). Once a kernel runs, do AOTriton flash attention, Triton/`torch.compile`, INT8 and large fp32 GEMMs work on
  gfx1200?
- Is the 8192-size slowdown (bf16 −40 %, FP8 −30 %) power/thermal throttling or kernel selection? Needs
  clock and power telemetry during the run.
- What tok/s does a full 1b-core forward reach on the 9060 XT in FP8 under Linux, and is it enough to score
  candidate data faster than the 5070 Ti consumes it (~46–57k tok/s steady in E0, bf16 to FP8)?
- Is the eGPU link the cause of P-13? Test: reseat/replace the cable, rerun a sustained FP8 load, compare
  event rates in `GpuWatch9060` logs.
