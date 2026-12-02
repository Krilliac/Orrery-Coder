# Lower-memory inference on Orrery 1.14B

One RTX 5070 Ti ran the same released 1,142,031,361-parameter checkpoint in three weight formats. All runs used a single request, greedy generation, BF16 compute where applicable, and KV caching. The 234,881,024-parameter lookup table stayed in system RAM.

| Format | GPU weights | CPU lookup | Short peak | Near-full peak | Whole-board peak |
|---|---:|---:|---:|---:|---:|
| FP32 | 3.38 | 0.88 | 3.76 | 4.12 | 5.30 |
| BF16 | 1.69 | 0.44 | 1.73 | 2.13 | 4.05 |
| Mixed INT4 | 0.51 | 0.44 | 0.61 | 1.01 | 3.97 |

All memory values are GiB. The short request used 29 prompt tokens and a 32-token generation allowance. The near-full request used 1,984 prompt tokens with the same allowance. The two request peaks cover live Torch allocations and include GPU weights. The whole-board peak includes model loading, in-memory conversion, the driver, display and other processes.

The INT4 run packed 872,415,232 attention and feed-forward weights across 352 projections. Group size was 128. GPU weight storage includes tile padding, scales and zero points. Tied input/output embeddings, routers and the CPU table used BF16. All measured formats started from the same native download.

For a 27-billion-parameter model, ideal four-bit packing requires 13.5 GB (12.57 GiB) for raw weights. Actual formats also store quantization metadata and may keep certain layers at higher precision. Context, concurrent requests and runtime buffers determine the remaining VRAM requirement. Google reports 14.1 GB for the weights of its INT4 Gemma 3 27B. [Google Gemma measurements](https://developers.googleblog.com/en/gemma-3-quantized-aware-trained-state-of-the-art-ai-to-consumer-gpus/)

The earlier 11.07 GiB peak for Orrery 1.14B was measured during training. That workload also stored activations and optimizer state.

## Coding check

Both lower-precision modes passed 0 of 24 previously used MBPP development tasks under matched greedy decoding. The generated text differed on 20 of 24 tasks. Generation across this set took 35.9 seconds in BF16 and 41.5 seconds in mixed INT4. This comparison establishes a memory saving. The test set provides little evidence about an accuracy difference because both pass counts were zero.
