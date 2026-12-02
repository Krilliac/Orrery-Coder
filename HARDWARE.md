# Measured hardware usage

[Matched 1B BF16 and INT4 inference results](PRECISION.md)

All four bounded GPU inference profiles completed on a 16 GB RTX 5070 Ti.
These are measured workloads, not minimum hardware specifications. Figures use
GiB (1,073,741,824 bytes). They describe single-request native PyTorch inference,
without weight quantization, and do not establish concurrent-serving capacity.

## GPU inference

The short request contained 29 prompt tokens and allowed 32 generated tokens:
the released MoE generated 32; the other three profiles stopped after 22. The
near-full request used **1,984 prompt + 32 generated tokens** within the native
2,048-token window. All profiles used greedy decoding, KV caching, native chat
formatting, cuDNN attention and BF16 autocast. The near-full path processed 2,015
forward-input tokens: the final generated token does not need another forward.

FP32 below means native float32 weights; BF16 means native bfloat16 weights.
Autocast does not convert the stored FP32 weights to BF16.

| Checkpoint / profile | Native dtype | Weight files | GPU parameter storage | CPU lookup storage | Short Torch peak allocated / reserved | Near-full Torch peak allocated / reserved | Sampled whole-board peak |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Released dense 214M | FP32 | 0.80 | 0.80 | 0 | 0.94 / 0.96 | 1.29 / 1.45 | 2.46 |
| Released MoE 1.142B | FP32 | 4.25 | 3.38 | 0.88 | 3.76 / 3.78 | 4.12 / 4.29 | 5.30 |
| Dense 538M control | FP32 | 2.00 | 2.00 | 0 | 2.14 / 2.16 | 2.48 / 2.72 | 3.73 |
| MoE 3.056B control | BF16 | 5.69 | 4.52 | 1.17 | 4.56 / 4.59 | 4.97 / 5.14 | 6.15 |

All numeric memory entries in the table are GiB. Weight-file sizes include the
complete native weights, including CPU lookup tensors. Both MoE profiles kept
their Engram lookup table in host RAM; the other compute parameters resided on
GPU. Routing only some experts per token does not remove the other experts from
storage. The released 1.142B lookup contains 234.9M parameters; the 3.056B control
lookup contains 629.1M.

Torch **allocated** measures live tensor allocations; **reserved** includes the
allocator's cached blocks. Both peaks already include resident GPU parameters,
so do not add parameter storage to them. The whole-board number is the sampled
peak across loading and both requests, not a separate per-request counter. It
includes display/driver and other device users; its pre-load baseline was about
0.76 GiB. Board sampling can miss brief spikes and is not interchangeable with
the process allocator counters.

The 538M and 3.056B entries are architecture/control checkpoints, not measurements
of a final trained 538M or 3B release. In particular, these measurements do not
announce availability or coding quality of a trained 3B checkpoint. The published
214M and 1.142B identities are pinned by their respective
[dense](checkpoints/dense-214m/weights.json) and
[MoE](checkpoints/moe-1b/weights.json) manifests.

## Host memory during GPU inference

These are Windows process high-water counters over loading and the two GPU
requests. They include framework, mapping and staging overhead as well as any
CPU lookup. They are not CPU-only inference requirements.

| GPU profile | Peak process working set | Peak process commit charge |
| --- | ---: | ---: |
| Released dense 214M | 1.77 GiB | 4.01 GiB |
| Released MoE 1.142B | 5.12 GiB | 8.04 GiB |
| Dense 538M control | 2.89 GiB | 5.32 GiB |
| MoE 3.056B control | 6.55 GiB | 9.23 GiB |

Working set is resident process RAM; commit charge is committed process memory.
They overlap and must not be added. OS and other application memory are outside
these process figures. A sufficient total-system RAM minimum was not measured.

## CPU-only inference

Four bounded CPU-only profiles used 29 prompt + 12 generated tokens with CUDA
hidden. The 214M and 538M runs used at most two compute threads; the 1.142B and
3.056B runs used one. Native weights remained FP32 except for the BF16 3.056B
control. All parameters, including MoE lookup tables, resided on CPU.

| CPU-only profile | Peak process working set | Peak process commit charge |
| --- | ---: | ---: |
| Released dense 214M | 1.54 GiB | 1.96 GiB |
| Dense 538M control | 2.76 GiB | 3.19 GiB |
| Released MoE 1.142B | 5.00 GiB | 5.39 GiB |
| MoE 3.056B control | 6.46 GiB | 6.90 GiB |

These are complete loading-plus-short-generation process peaks, rather than
minimum RAM specifications. The larger profiles ran sequentially after fresh
available-RAM checks. They do not measure near-full-context CPU usage or establish
interactive throughput.

## Training is a different workload

Recorded training measurements were:

| Training workload | Observed memory | Counter |
| --- | ---: | --- |
| Small dense supervised fine-tuning | 6.94 GiB | Torch peak allocated |
| Earlier 1.142B MoE tuning | 11.07 GiB | Torch peak allocated |
| Wider continued pretraining | About 13.2 GiB | Sampled whole-board usage while training |

These particular configurations ran on the 16 GB GPU. Training optimizer states,
activations, precision, sequence length, batch size and checkpointing affect
memory; the inference table does not predict a training budget. The 13.2 GiB
board observation includes non-training device usage and is not an exact Torch
allocation peak. No universal 16 GB training claim, full 3B training peak, or
minimum host RAM requirement is established by these measurements.

The completed 538M instruction-tuning run peaked at 12.89 GiB of Torch allocations. The 3.056B MoE trained 5,445,632 adapter, router and value-projection parameters for 464 updates with a peak allocation of 8.91 GiB on the same workstation.
