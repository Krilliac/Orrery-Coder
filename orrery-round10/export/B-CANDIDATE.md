# B specialist: evaluation-only artifact

`orrery-538m-r10-b-f16.gguf` is a distinct F16 export of the exact 538M base plus the trusted B adapter. It is the development winner supplied by the controller, **evaluation only and not promoted**. The R08 default and its products remain unchanged. No B quantization was performed.

- Base SHA256: `45a30f84a1ca9146c81aa566f9f41b0435487a283234157b8b8c5ddc51646d84`
- B adapter SHA256: `37b77eb3496f3c5b5fd7ad0984e88bd4bc35c21e2b280e14781f5df3ad168779`
- GGUF SHA256: `c23eb8ad2e3cecb10c82104c46c8d7d0032276b2f973337a969f7676455e1e71`
- Size: 1,177,940,832 bytes.

Use the same pinned `LlamaCPU` wrapper with an explicit B model path and `n_ctx=2048`. The wrapper restores `30*tanh(raw_logits/30)` before sampling. Stock raw Qwen3 still omits that operation; F16 rounding remains after correction. Neither the CLI default model nor any serving configuration was changed by this export lane.

## B-specific measured fidelity

The comparison loads **Torch CPU + B**, not the R08 adapter. Six newly sealed prefixes cover three installed-stdlib docs questions (`bisect.bisect_left`, `statistics.fmean`, `heapq.merge`) before and after real `ReferenceLibrary` observations sourced from current introspection/docstrings. Their module, documentation and Python-version attestations are retained. Prompt construction preceded B scores.

Actual GGUF tokenizer and top-1 choices matched all 6/6 native prefixes with no ties. Three after-docs cached continuations matched 24/24 tokens and 3/3 complete eight-token sequences. Corrected full-vocabulary mean KL was 1.89484263e-07, maximum probability difference 0.000453786227, and maximum logit error 0.0126361847. Raw uncorrected mean KL was 0.00168226946.

Both runtimes used two CPU threads and F32 KV caches; native Torch weights/arithmetic were FP32, GGUF weights F16 with F32 norms. This demonstrates measured export/runtime fidelity on these prefixes, not model capability or qualification.

`b-fidelity-receipt.json` contains the results; `b-fresh-doc-prefixes.json` freezes inputs (SHA256 `d12cdb5182df49c6d1590100f710f5fc5aa51a8ad83b5fb97488061a912065e8`); `b-torch-reference.npz` and `b-gguf-reference.npz` retain actual full-vocabulary vectors. `orrery-538m-r10-b-f16.export.json` records the 80 FP32 projection merges and provenance. `B-SEAL.json` binds these products and confirms that all 17 files in the original R08 final seal remain unchanged.
