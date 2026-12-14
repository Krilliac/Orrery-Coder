# Orrery generation on the RX 9060 XT

This is an opt-in Linux/RADV generation path, not a trainer or a change to the CPU playground. A stock llama.cpp or Ollama runtime can load an Orrery GGUF while silently skipping its attention value residual. Use the patched build below for these exports.

## Build and run

On a Linux host with a working RADV Vulkan driver, a C++ toolchain, CMake, Vulkan development headers, SPIR-V headers and `glslc`, build in a separate directory. The pinned Sonder patch implements the Qwen3 value-residual GGUF extension.

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout --detach 1579b02545274244eb159d204218d8dfab37baf0
curl --fail --location --output value-residual.patch \
  https://raw.githubusercontent.com/Krilliac/Sonder-Inference/b7f6ce4ce140295e46937f8bedc79444de2c0316/third_party/ggml-patches/0004-qwen3-value-residual.patch
echo 'c7882eba7ba6d3f0e3a7e85f574bfa68552e7b6dba6dc4818e744b894615c532  value-residual.patch' | sha256sum --check
git apply --check value-residual.patch
git apply value-residual.patch
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
  -DGGML_VULKAN=ON -DGGML_OPENMP=OFF -DGGML_RPC=OFF -DLLAMA_CURL=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TOOLS=ON
cmake --build build --parallel --target llama-bench llama-completion
```

From the Orrery root, use an explicit, previously verified GGUF and its checksum:

```bash
bash orrery-zero/ops/run_orrery_vulkan.sh /path/to/llama.cpp/build/bin \
  /path/to/orrery.gguf '<expected SHA-256>' 'Write a Python function that sorts a list.'
```

The launcher picks exactly one RX 9060 XT exposed as RADV GFX1200. It refuses an ambiguous device or a model checksum mismatch. It checks the loaded shared library for the extension marker; this is a guard against stock builds, not a proof of numerical parity for arbitrary builds or checkpoints. It configures a 4,352-token runtime context and caps generation at 128 tokens; that context setting is not a claim about extrapolation quality. To compare FlashAttention off, set `ORRERY_FLASH_ATTN=off`. If another job honors the same Linux flock, set `ORRERY_GPU_LOCK` to its lock file; otherwise make sure the card is idle before running. The launcher respects your existing Vulkan ICD selection.

## Measured on one RX 9060 XT

Five runs per setting on Linux with RADV 26.2.4, Orrery OptB Stage 1 FP16 (1.046B committed training tokens); timings are not guarantees for other checkpoints or builds.

| Workload | FlashAttention off | FlashAttention on |
| --- | ---: | ---: |
| 512-token prefill | 59.28 ms | 50.20 ms |
| 128-token generation | 963.81 ms | 948.81 ms (~135 tokens/s) |
| 4,096-token prompt + 128 generated tokens | 1.725 s | 1.404 s (18.6% less time) |

Patched CPU and Vulkan inference agreed on all 27 top-token comparisons across three prompts and cached decoding. The worst relative L2 difference in logits was 0.316%. This was an FP16 Stage 1 export; Stage 2, quantized exports and training throughput were not tested by this comparison.
