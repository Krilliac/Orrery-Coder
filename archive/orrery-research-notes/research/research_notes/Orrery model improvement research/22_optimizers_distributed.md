# Optimizers and low-bandwidth / heterogeneous-GPU training for a 200M-1B LM on RTX 5070 Ti (+ later RX 9060 XT over 2.5 GbE)

Research date: 2026-11-28. About 17 tool calls; WebSearch summaries plus 4 page fetches. Items marked [my arithmetic] or [my inference] are not from a source. Items marked [recall, unverified this session] come from my background knowledge and were not confirmed by a fetch. Not covered by search (see Gaps): DeMo, INTELLECT-1/2 details, Pluralis, Nous Psyche, MuonClip, Essential AI, PolarGrad, Marin's own results beyond the paper.

## 1. Muon: algorithm, which params stay on AdamW, and how big the real advantage is

### Takeaway
Muon is a cheap drop-in for hidden 2D weight matrices (embeddings, head, norms and scalars stay on AdamW). Against a properly tuned AdamW the independent benchmark finds about 1.3x at ≤520M, falling to about 1.1x at 1.2B. The original 1.35x-2x claims were mostly inflated by weak baselines. At 200M-1B, Muon is worth about 10-30% in tokens, not 2x. Tuning AdamW (especially LR) matters as much.

### Cited Findings
- Muon (Keller Jordan blog): SGD-momentum (Nesterov by default) update for each 2D hidden parameter, orthogonalized with a Newton-Schulz iteration (normalize by Frobenius norm, transpose if rows > cols, then A=XXᵀ, B=bA+cA², X=aX+BX). Tuned quintic coefficients (a,b,c) = (3.4445, -4.7750, 2.0315), typically 5 steps; the simple (2, -1.5, 0.5) set also works but converges more slowly. — [Keller Jordan, Muon](https://kellerjordan.github.io/posts/muon/)
- Parameters that should use AdamW: scalar/vector params (norm gains, biases), and the input embedding and the final output head, even though they are 2D. Muon handles the other matrices (conv filters flattened). — [Keller Jordan, Muon](https://kellerjordan.github.io/posts/muon/)
- Author's claims: NanoGPT speedrun about 1.35x speedup (about 35% faster after switching from AdamW), CIFAR-10 94% record 3.3 to 2.6 A100-seconds, and a 1.5B run reaching GPT-2 XL HellaSwag in 10 vs 13.3 8xH100-hours; FLOP overhead estimated below 1% for typical LM training. These are the author's own claims, on his tuned speedrun setup. — [Keller Jordan, Muon](https://kellerjordan.github.io/posts/muon/)
- Coefficient provenance is murky. NVIDIA's emerging-optimizers library lists (3.4445, -4.7750, 2.0315) as the "simple" set and a separate "quintic" set citing modded-nanogpt's train_gpt_medium.py (e.g. 4.0848, -6.8946, 2.9270). One paper credits Cesista et al. 2025 for the coefficient sets popularized by the speedrun. I could not verify exactly which tuple each modded-nanogpt commit uses. — [NVIDIA emerging-optimizers muon_utils](https://docs.nvidia.com/nemo/emerging-optimizers/0.1.0/_modules/emerging_optimizers/orthogonalized_optimizers/muon_utils.html)
- Moonlight / "Muon is Scalable" (Kimi, Feb 2025): two changes make Muon scale without per-model retuning, namely weight decay and a per-parameter update-scale adjustment that keeps update RMS consistent between matrix and non-matrix (AdamW) params. Without these, weight and layer-output RMS kept growing, exceeding bf16 range on long runs. Moonlight is 3B-active/16B MoE on 5.7T tokens; scaling-law experiments claim about 52% of AdamW's training FLOPs for comparable performance. Authors' claim. Distributed Muon implementation open-sourced. — [arXiv 2502.16982](https://arxiv.org/abs/2502.16982), [Moonlight model card](https://huggingface.co/moonshotai/Moonlight-16B-A3B), [NVIDIA Megatron blog](https://developer.nvidia.com/blog/advancing-emerging-optimizers-for-accelerated-llm-training-with-nvidia-megatron/)
- Independent benchmark "Fantastic Pretraining Optimizers" (Wen, Hall, Ma, Liang; ICLR 2026): Llama-style 130M/300M/520M/1.2B, 1x-8x Chinchilla, JAX/TPU v5, 11 optimizers, AdamW baseline tuned by three-phase coordinate descent over LR, WD, warmup, betas, eps, clip and batch size. Max speedup over tuned AdamW is capped at about 1.4x. Matrix optimizers (Muon, Soap, Kron, Scion) about 1.3x at ≤520M; Muon best at 1x Chinchilla, Soap/Kron overtake at 8x. At 1.2B, Muon/Soap/NAdamW drop to about 1.1x. Fitted scaling law predicts Muon slightly worse than AdamW at 1x Chinchilla at 1.2B. At 8x Chinchilla downstream averages are essentially equal (AdamW 67.15, NAdamW 66.70, Muon 66.98). At 16x Chinchilla on 130M, NAdamW and Soap beat Muon. — [arXiv 2509.02046 v2](https://arxiv.org/html/2509.02046v2), [summary](https://iclr.cc/virtual/2026/poster/10011758)
- Same paper: optimal LR was higher than prior work (about 4e-3 to 8e-3 at 520M vs 1e-3 to 2e-3 in earlier studies); tuning one LR in the GPT-3 recipe alone can give about 2x; tuned batch sizes ≥ 0.4M tokens; AdamW's scaling-sensitive hparams are LR, warmup, WD, batch size; for Muon only LR was sensitive; Muon's embedding/matrix LRs should be tuned separately; Lion and Adam-mini stay within about 5% of AdamW. Example tuned 130M AdamW: LR 0.008, WD 0.1, warmup 2000, batch 128 seqs of 4096, grad clip 2. Rankings can flip during LR decay, so only compare final checkpoints. — [arXiv 2509.02046 v2](https://arxiv.org/html/2509.02046v2)
- Follow-up (2026): "Fantastic Pretraining Optimizers II: Hyperball Optimization" reports MuonW alone about 10% token-equivalent speedup at 1.2B, and a Hyperball variant (MuonH) 20-30%. Seen only via search snippet; not read. — [arXiv 2606.16899](https://arxiv.org/pdf/2606.16899)
- NorMuon (neuron-wise adaptive LR on top of orthogonalization): authors report 21.74% fewer steps than AdamW on a 1.1B pretraining setup, and a gain over Muon. Authors' claim, snippet-level; check exact numbers before quoting. — [arXiv 2510.05491](https://arxiv.org/html/2510.05491v1)
- Dion (Microsoft; low-rank distributed orthonormal update): authors claim 2-3x training efficiency over AdamW on 3B; it targets distributed/sharded step cost, not relevant to a 1-2 GPU setup. — [arXiv 2504.05295](https://arxiv.org/html/2504.05295v2), [MS blog](https://www.microsoft.com/en-us/research/?p=1146334)
- "What Really Matters in Matrix-Whitening Optimizers": whitening optimizers beat elementwise ones by a non-trivial margin when all are tuned, and variance adaptation (AdaMuon/NorMuon-style) is an important, often overlooked ingredient. LR and WD optima differ greatly across optimizers. — [arXiv 2510.25000](https://arxiv.org/html/2510.25000v1)

### Inferences
- For 200M-1B, a reasonable plan is Muon (or NorMuon/AdaMuon-style variance-adapted Muon) for hidden matrices plus AdamW for embeddings, head, norms and scalars. Expect about 1.1-1.3x token efficiency, shrinking toward 1.1x at the 1B end, and less in heavily over-trained regimes (8x+ Chinchilla). A tuned AdamW (higher LR than defaults, WD about 0.1, proper warmup, large batch) is a close second; budget LR sweeps on a small proxy first. [my inference]
- Update-scale recipe from Moonlight [recall, unverified this session]: scale each Muon update by about 0.2*sqrt(max(rows, cols)) so its RMS matches AdamW's (about 0.2-0.4), then reuse AdamW's LR and WD (about 0.1) for all params. This avoids separate LR tuning of the two groups. Verify against the arXiv paper before implementing.
- Muon's per-step overhead is small at this scale (5 NS iterations in bf16 on matrices up to about 1-4k wide), so wall-clock gain is about equal to the token gain.

### Gaps
- Essential AI's Muon study, PolarGrad, and MuonClip/Kimi K2 specifics were not searched.
- Exact Moonlight scale constant and WD value were not verified by fetch. Muon's momentum value (0.95 in common implementations) is not in the fetched blog text.
- Marin's own wandb report was in results but not read.
- No source found for how embeddings/head are handled inside NorMuon/Dion/AdaMuon code.

## 2. Low-communication training (DiLoCo family) and the 2.5 GbE arithmetic

### Takeaway
Dense DDP gradient sync over 2.5 GbE is feasible for two nodes at these model sizes if you use large gradient accumulation (compute per optimizer step is many seconds, sync about 1.5-3 s at 200M, about 7-14 s at 1B). DiLoCo/SparseLoCo make communication negligible, but with only 2 workers of very different speed, the practical gain is limited by the slower GPU's contribution, not by the network.

### Cited Findings
- SparseLoCo (Templar / Covenant AI): DiLoCo-style inner steps plus top-k sparsified, 2-bit quantized pseudo-gradients with error feedback (drops outer momentum). Models 178M / 512M / 2B, 20x tokens, LLaMA-style, R=8 workers (R=16 for 2B), 4.19M tokens per global step. 512M, H=15 losses: AdamW DDP 2.69, DiLoCo 2.76, DeMo (0.78% / 3.12% density) 2.83 / 2.86, SparseLoCo (0.78% / 3.12%) 2.79 / 2.70. 2B, R=16, H=50: AdamW 2.34, DiLoCo 2.37, SparseLoCo 6.25% 2.36. — [arXiv 2508.15706 v2](https://arxiv.org/html/2508.15706v2)
- Communication per sync at 512M: DDP 1.02 GB per step (2445 steps); DiLoCo 8-bit 512 MB per sync (163 syncs); SparseLoCo 3.12% 17.01 MB (about 30x less than DiLoCo), 0.78% 4.25 MB (about 120x less); DeMo 0.78% 10 MB but 2445 syncs. Ratios mix sparsity and quantization (DiLoCo baseline is 8-bit). — [arXiv 2508.15706 v2](https://arxiv.org/html/2508.15706v2)
- Ablations: outer Nesterov momentum hurts SparseLoCo (3.39 vs 2.70); top-k beats random-k (2.70 vs 2.98 at 3.12%); 2-bit quantization lossless vs 32-bit, 1-bit bad (4.79). Replica scaling at 512M H=50: DiLoCo 2.81/2.87/2.93 and SparseLoCo 3.12% 2.83/2.86/2.92 at R=8/16/32, so quality degrades as workers increase; at R=2 it should be milder (not measured). — [arXiv 2508.15706 v2](https://arxiv.org/html/2508.15706v2)
- Without outer momentum DiLoCo 2.868 vs 2.760 with it (512M). — [arXiv 2508.15706 v2](https://arxiv.org/html/2508.15706v2)
- Real-world deployment numbers from the same paper: 8B model about 12 s average comm (peak <500 Mb/s) vs about 4.5 min compute on 8xH200; 70B test about 70 s comm with R=20; 72B run R=20, H=30, about 120B tokens. INTELLECT-1 (10B, 8-bit DiLoCo, up to R=14) cited with 8.3 min sync. — [arXiv 2508.15706 v2](https://arxiv.org/html/2508.15706v2)
- Streaming DiLoCo (Douillard et al., DeepMind): syncs parameter subsets on a schedule (lower peak bandwidth), overlaps comm and compute (tolerates delay up to about 5 inner steps with limited loss), 4-bit outer gradients; authors claim matching a data-parallel baseline on a 10x-overtrained 1B model with more than 400x less bandwidth; the abstract says about two orders of magnitude. No independent replication of 400x found. A Google MaxText blog measured about 64-65x less cross-slice traffic (1.0 GB/step vs 65.5 GB/step). A separate low-bandwidth study (100-200 Mbps) found overlap gave almost no compute-utilization gain over DiLoCo (36% to 36% at 100 Mbps, 53% to 54% at 200 Mbps). — [arXiv 2501.18512](https://arxiv.org/abs/2501.18512), [HF summary](https://huggingface.co/papers/2501.18512), [Google MaxText blog](https://developers.googleblog.com/distributed-llm-training-across-metros-streaming-diloco-in-maxtext/)
- Eager updates for overlapped DiLoCo: overlap + quantization degrades quality by at most about 0.12% relative. — [arXiv 2502.12996](https://arxiv.org/pdf/2502.12996)
- Jan 2026: "Heterogeneous Low-Bandwidth Pre-Training of LLMs" combines SparseLoCo with activation compression; reports activation compression composes with SparseLoCo at modest cost. — [arXiv 2601.02360](https://arxiv.org/html/2601.02360v1)
- Code: SparseLoCo reference implementation at github.com/one-covenant/SparseLoCo (named in a search summary; not opened). — [arXiv 2508.15706](https://arxiv.org/abs/2508.15706)

### Inferences (bandwidth arithmetic, all [my arithmetic])
- 2.5 GbE = 312 MB/s theoretical; assume about 250-290 MB/s achieved with TCP (gloo/custom sockets, jumbo frames off). Use 280 MB/s.
- Dense gradient exchange, 2 workers (each sends and receives the full buffer): 200M params in bf16 = 400 MB, about 1.4 s; fp32 = 800 MB, about 2.9 s. 1B bf16 = 2 GB, about 7 s; fp32 = 4 GB, about 14 s.
- Compute per optimizer step (6*N*tokens FLOPs), 0.5M-token global batch, assuming 30-40% MFU on a 5070 Ti at about 88 TFLOPS peak (about 26-35 TFLOPS effective, assumption): 200M about 17-23 s; 1B about 85-115 s. So dense sync adds roughly 6-15% at 200M and 6-12% at 1B (fp32 worse at 200M), even before overlapping. The sync is not the bottleneck if you accumulate gradients to batches of at least 0.25-0.5M tokens, which is the batch regime the optimizer benchmark recommends anyway.
- DiLoCo with H=50-500 inner steps: 400 MB (200M bf16) per sync is under 2 s of wire time per hundreds of seconds of compute, effectively free. SparseLoCo would reduce it to a few MB. Compression is not needed for the network, only for tolerance of bad links, which this setup does not have.
- Is 2-worker DiLoCo worth it vs only the fast GPU? DiLoCo's quality loss vs DDP in the paper (2.76 vs 2.69 at 512M; 2.37 vs 2.34 at 2B) is a few percent loss, equivalent to a noticeable token-efficiency penalty, and it grows with worker count. With 2 workers the penalty should be smaller, but the benefit is capped by the second GPU's relative throughput (see section 3). For synchronous DDP + accumulation the network is fine, so DiLoCo is only attractive if the PCs are not always both online, or the slow GPU would otherwise stall the fast one. [my inference]

### Gaps
- DeMo, INTELLECT-1/2 (Prime Intellect, OpenDiLoCo), Pluralis (protocol learning / model-parallel), and Nous Psyche were not looked up beyond the SparseLoCo paper's mentions.
- No data on DiLoCo with exactly 2 workers at 200M-1B; the scaling table starts at R=8.
- Measured achievable TCP throughput of the user's actual 2.5 GbE link, and gloo behavior on Windows, are untested.

## 3. Heterogeneous speed, and NVIDIA CUDA + AMD ROCm mixing

### Takeaway
Asynchronous/delayed-outer-step Local-SGD variants exist specifically for workers of different speed (DyLU, HeLoCo, Decoupled DiLoCo). Cross-vendor mixing has to go through gloo or a custom TCP transport, because NCCL and RCCL cannot interoperate. I found no source demonstrating a CUDA+ROCm mixed run.

### Cited Findings
- Async Local-SGD for LMs (delayed Nesterov outer momentum, "Dynamic Local Updates" DyLU adjusts each worker's local steps to its speed): authors report significantly better perplexity vs wall-clock than DiLoCo. — [arXiv 2401.09135 line of work / async Local-SGD](https://arxiv.org/html/2401.09135v2) (summary from search; the async paper itself was not opened)
- HeLoCo (2026): per-tensor-block handling of stale pseudo-gradients using outer momentum as reference; claims up to 7.5% gain at fixed token budget over async DiLoCo baselines. Preprint, unverified. — [arXiv 2606.00271](https://arxiv.org/abs/2606.00271)
- Decoupled DiLoCo: adaptive grace window so the syncer fetches many learners per round despite different speeds. — [arXiv 2604.21428](https://arxiv.org/pdf/2604.21428)
- Forgather docs: async DiLoCo mode with a `--dylu` flag, recommended for heterogeneous clusters. — [Forgather docs](https://forgather.readthedocs.io/en/latest/trainers/diloco/)
- Streaming DiLoCo: loss degradation limited under up to 5 inner steps of delay. — [arXiv 2501.18512](https://arxiv.org/abs/2501.18512)

### Inferences
- Easiest heterogeneous scheme for 2 workers: per-worker batch proportional to speed with a single sync (weighted gradient average) each optimizer step, so both finish at the same time, with sync via gloo over TCP (CPU-staged tensors; for 400 MB-2 GB buffers the host copy adds a few hundred ms). A DiLoCo/DyLU variant (fixed wall-clock inner phase, different step counts, weight pseudo-gradients by tokens) is the lower-sync alternative. [my inference]
- NCCL (CUDA) and RCCL (ROCm) share no wire protocol, so only gloo (CPU/TCP) or a hand-written socket allreduce works; PyTorch's CUDA and ROCm builds are separate wheels, so each PC runs its own build and they only exchange bytes. Reasoning from how the libraries work, not from a cited test. [my inference]
- Numerical mismatch risk: different matmul kernels/accumulation order on the two vendors means the replicas drift unless weights come from one source each outer step; DiLoCo-style periodic averaging is inherently tolerant, per-step DDP weight-sync is also fine as long as only gradients are exchanged and one master applies the optimizer. [my inference]

### Gaps
- No found example of mixed CUDA+ROCm co-training; no benchmark of gloo on Windows at multi-hundred-MB buffers.
- Which of DyLU/HeLoCo have working public code was not checked.

## 4. AMD RX 9060 XT (RDNA4, gfx1200): PyTorch/ROCm status

### Takeaway
Hardware is on AMD's Windows PyTorch support lists, but AMD documents "no ML training support" on Radeon, and community reports show it works but is slower than NVIDIA. No published bf16 training throughput, flash-attention, or Triton data exists for this card that I could find. Treat it as an experiment, and expect about 0.2-0.5x of the 5070 Ti.

### Cited Findings
- AMD's Windows compatibility matrix (ROCm 7.2.x) lists gfx1200/gfx1201 including the RX 9060 XT; AMD announced preview PyTorch on Windows on 2025-09-24. — [AMD Windows support matrix](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityrad/windows/windows_compatibility.html), [AMD Windows PyTorch preview notes](https://www.amd.com/en/resources/support-articles/release-notes/RN-AMDGPU-WINDOWS-PYTORCH-PREVIEW.html)
- AMD's Radeon limitations page (ROCm 7.1.1 and 7.2) says "No ML training support"; on Windows only PyTorch is supported, not the whole ROCm stack. — [AMD Radeon limitations (7.2)](https://rocm.docs.amd.com/projects/radeon-ryzen/en/docs-7.2/docs/limitations/limitationsrad.html), [(latest)](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/limitations/limitationsrad.html)
- A OneTrainer issue states Windows ROCm for RDNA4 gfx1200 is available via TheRock nightly builds and the official 7.x Windows pip path was not installable for that user. — [OneTrainer #1381](https://github.com/Nerogar/OneTrainer/issues/1381)
- A user with an RX 9070 XT (gfx1201, same RDNA4 family) on Windows/ROCm 7.1.1 reported a small CIFAR-10 PyTorch training script runs but slower than RTX 3090 Ti, 5070, 5070 Ti and 4090. — [ROCm/TheRock issue 2510](https://github.com/ROCm/TheRock/issues/2510) (as surfaced in search; check the thread)
- Community LoRA training on RX 9060 XT works under native Linux (Kubuntu 24.04.4); a May 2026 community post lists ROCm 7.2.3 working on gfx1200. Unverified Telegram/aggregator posts, not benchmarks. — [aiweekly summary](https://aiweekly.co/alerts/amd-rx-9060-xt-confirmed-viable-for-lora-training), [community thread](https://t.me/s/rStableDiffusion/62333)
- Hardware specs: AMD lists peak FP16 matrix 103 TFLOPS for the 9060 XT; other outlets list 51.3 (vector) or 205 (probably FP8/sparse); memory is 16 GB GDDR6 128-bit at about 320 GB/s (TechSpot says 322); 160 W TBP. The 103 figure is the vendor peak; real training MFU is likely far lower. — [AMD product page](https://www.amd.com/en/products/graphics/desktops/radeon/9000-series/amd-radeon-rx-9060xt.html), [Flopper](https://flopper.io/gpu/amd-radeon-rx-9060-xt-16gb)
- AMD's official PyTorch training benchmark containers target Instinct MI300X/MI325X, not Radeon. — [ROCm training docs](https://rocm.docs.amd.com/en/docs-7.2.2/how-to/rocm-for-ai/training/benchmark-docker/previous-versions/pytorch-training-v25.9.html)

### Inferences
- Paper compute ratio 103 / 88 (about 1.2x vs 5070 Ti) is misleading: if AMD's 103 is a sparse or best-case figure and bandwidth is 320 vs 896 GB/s (0.36x), real LM training throughput is plausibly 0.25-0.5x of the 5070 Ti, with Windows ROCm overhead and weak attention kernels pushing toward the low end. [my inference, needs a measured matmul/attention test]
- Linux (or WSL2 if the stack supports gfx1200 there; not verified) is the safer ROCm path for training than Windows. A second PC could dual-boot Linux. [my inference]
- AOTriton/flash attention status on gfx1200, Triton-ROCm support, and torch.compile on RDNA4 were not established; SDPA fallback paths may be slow or memory-hungry.

### Gaps
- No bf16 TFLOPS measurement, no flash-attention/Triton status, no WSL2 status, and no throughput comparison vs 5070 Ti specific to the 9060 XT. Run a bf16 GEMM sweep and an SDPA benchmark on the actual card.

## 5. RTX 5070 Ti / Blackwell consumer training specifics

### Takeaway
5070 Ti is about 88 TFLOPS dense bf16 (spec-sheet), 896 GB/s, 16 GB. FP8 and NVFP4 training on sm_120 consumer Blackwell are not documented as supported by torchao/Transformer Engine in anything I found; bf16 + torch.compile is the safe path. Windows works via CUDA 12.8+ builds and triton-windows, with some rough edges.

### Cited Findings
- 5070 Ti: about 88 TFLOPS tensor BF16 (dense; about 176 sparse), about 351.5 TFLOPS dense FP8, about 703 TFLOPS dense FP4; 1,406 "AI TOPS" headline is sparse FP4; 16 GB GDDR7, 256-bit, 896 GB/s; 8,960 CUDA cores, 280 tensor cores, 300 W. The dense/sparse reading of the third-party table is my interpretation of cramped labels; check against NVIDIA's Blackwell whitepaper. — [Flopper spec](https://flopper.io/gpu/nvidia-geforce-rtx-5070-ti-16gb), [NVIDIA blog](https://blogs.nvidia.com/blog/studio-ai-geforce-rtx-5070-ti-gpu-dlss)
- PyTorch sm_120 support requires CUDA 12.8+ builds (stable from 2.7); users still reported sm_120 errors on Windows with mismatched installs; nightlies/cu128+ builds work. — [PyTorch forum: sm120](https://discuss.pytorch.org/t/pytorch-support-for-sm120/216099), [5070 Ti thread](https://discuss.pytorch.org/t/rtx-5070-ti-blackwell-pytorch-nightly-triton-still-getting-sm-120-is-not-defined-for-option-gpu-name-error/220460)
- triton-windows (woct0rdho) provides triton.jit and torch.compile on Windows; for RTX 50xx the maintainer advises a recent build (not the old 3.2) with a CUDA 12.8+ PyTorch. I found no reliable source for FlashAttention on Windows+Blackwell (PyTorch's built-in SDPA is the fallback). — [triton-windows](https://github.com/woct0rdho/triton-windows)
- torchao float8 rowwise training for nn.Linear is listed as stable; MX formats are prototype. I found no source validating torchao float8 or NVFP4 training on sm_120 consumer cards. — [torchao training docs](https://docs.pytorch.org/ao/0.17/_sources/workflows/training.md.txt)

### Inferences
- Realistic MFU for a 200M model on this card: small width (about 768-1024) makes GEMMs small, so expect something like 25-40% of the 88 TFLOPS peak with torch.compile and bf16 [my inference, unmeasured; no cited source]. Check by running the training script and computing 6*N*tokens/s over peak.
- FP8 would at best help the large GEMMs; at 200M with 16 GB VRAM, the gain is uncertain and tooling on sm_120/Windows is unproven. Defer until bf16 baseline is stable.
- 16 GB VRAM limits: 1B params with Adam in bf16 weights + fp32 states is about 12-16 GB before activations; use Muon (one momentum buffer instead of two) and activation checkpointing, or stay near 500-700M. [my arithmetic: 1B*(2 weights+2 grads+4 master?+8 Adam) ≈ 16 B/param without careful design]

### Gaps
- No measured MFU, FP8/NVFP4 feasibility, or Transformer Engine on Windows result. Transformer Engine on Windows was not searched.

## 6. Alternative uses of the second GPU

### Takeaway
Not searched. I found no sources in this session on Branch-Train-Merge, FlexOlmo, teacher-logit distillation throughput or eval offload for this hardware.

### Cited Findings
- None collected.

### Inferences
- Given the slow, non-training-supported AMD stack, inference-style jobs (evaluation, synthetic data generation, teacher logits) are the lower-risk use: they run on officially supported Windows ROCm paths per AMD's matrix, and need no gradient sync. Inference is the use AMD's Windows PyTorch preview explicitly targets. [my inference]
- Separate expert training (BTM/FlexOlmo style) needs no network at all but needs a model of comparable size trained on the 9060 XT, hitting the same training-support risk.

### Gaps
- All specifics (BTM/FlexOlmo results, distillation recipes, throughput) are unresearched.

## Summary for the decision
1. Optimizer: Muon (+ variance adaptation) on hidden matrices, AdamW on embeddings/head/norms, tuned LR; expect 1.1-1.3x tokens, not 2x. Tune an AdamW baseline first on a proxy.
2. Network is not the constraint at 200M-1B over 2.5 GbE with accumulation; the second GPU's speed and software stack are.
3. The 9060 XT is officially unsupported for training and likely 0.25-0.5x the 5070 Ti; cross-vendor co-training means gloo/TCP and proportional batching. Expected gain is at most about +25-50% throughput for substantial engineering risk. Using it for eval/data/logits is the safer value.
