# Orrery GGUF export and measured fidelity

The default artifact is **`orrery-538m-r08-line-f16.gguf`**, SHA256 `31b7ab27de39de14386fa8041d74ab5cd0f269de27c55ef8fb7d1d8f05d59b34`. It contains the exact verified 538M parent (`45a30f84...`) and frozen R08 line adapter (`4bf0a6ef...`), merged into 80 dense projections in FP32 before format conversion. Neither original input was edited. `export-receipt.json` records full identities and the export.

**Stock Qwen3 does not implement this model's final softcap.** Its raw GGUF logits are an approximation of the original model. The provided `llama_cpu.py` wrapper applies `30*tanh(raw_logits/30)` in FP32 **before** temperature, penalties, top-p or probability normalization. It preserves the trained operation; F16 or integer weight rounding still changes numerical outputs. No stock, single-file exact-softcap claim is made.

## Actual CPU results

All comparisons use the same 16 fresh, sealed prefixes and native FP32 Torch CPU reference, with two threads and F32 KV caches. Four prefixes also have 12-token cached greedy continuations. These are format-fidelity probes, not coding capability scores.

| Format with wrapper softcap | File bytes | Top-1 agreement | Mean KL, nats | Greedy tokens matching / 48 | Exact sequences / 4 |
|---|---:|---:|---:|---:|---:|
| F32 mapping control | 2,354,443,104 | 16/16 | 2.03e-12 | 48 | 4 |
| **F16 default** | **1,177,940,704** | **16/16** | **9.61e-7** | **48** | **4** |
| Q8_0 alternative | 626,455,264 | 15/16 | 6.19e-4 | 42 | 3 |
| Q4_K_M low-memory alternative | 362,539,744 | 13/16 | 0.02834 | 22 | 1 |

Q4 is 30.8% of the F16 file size, but showed meaningful numerical and generation changes. Its result triggered the predeclared Q8 follow-up (top-1 below 14/16 or KL above 0.01). Q8 is 53.2% of F16 and improves fidelity over Q4; it still changes one tested trajectory. F16 remains the default. File size is **not** measured peak RAM, VRAM or training memory.

F16 raw stock logits had mean KL `0.008913` and maximum probability error `0.082724` against the native model. After softcap, those fell to `9.61e-7` and `0.0008313`; maximum corrected logit error was `0.009081`. F32 control reduced maximum logit error to `1.62e-5` and maximum probability error to `8.56e-7`, isolating the mapping from weight rounding. No top-1 ties occurred in the F16 fidelity comparison. The FP32 adapter merge itself matched all 16 top-1 results and all 48 greedy tokens.

## Architecture and math

This checkpoint is a nonrecursive, 20-block dense GQA transformer: hidden size 1536; 24 query heads; four KV heads; head dimension 64; causal attention scaled by `1/sqrt(64)`; split-half RoPE with theta 10000; per-head Q/K RMSNorm and model RMSNorm epsilon `1e-6`; SwiGLU intermediate size 4096; context 2048. These operations map to the existing Qwen3 loader. Final softcap is the missing stock operation.

The nonzero first-loop affine conditioning is folded into input embeddings as `embedding*(1+gamma[0])+beta[0]`. The original tied output embedding is preserved separately as an untied output head, so this transformation does not alter the LM head. The exporter rejects unsupported recurrent/Engram/mixer features through the existing strict guards. Norms stay F32. Quantization used the installed matching `llama-quantize`, two CPU threads, with no calibration inputs, downloads or builds.

## Minimal inference kit

Keep `llama_cpu.py`, **unchanged** `llama-release.h`, and the chosen GGUF together. Python needs NumPy; serving this wrapper needs neither Torch nor Transformers. Point `ORRERY_LLAMA_RUNTIME` to the existing matching Windows release folder before import. Its default is the verified local Prism b12128/d7b289683 release under `D:/ollama/runtimes/PrismML-Eng/releases/`.

The runtime needs matching `llama.dll`, `ggml.dll`, `ggml-base.dll`, and a compatible `ggml-cpu-haswell.dll` or `ggml-cpu-x64.dll`, with their normal installed MSVC dependencies. The loader checks pinned DLL, dependency and exact release-header hashes; the newer installed source-tree header has a different ABI and must not replace the pinned header. No header JSON or HF checkpoint is required for inference. `runtime-pins.json` is the provenance inventory; its contents are embedded in the loader where required, so it need not be installed as an additional config file.

```powershell
$env:ORRERY_LLAMA_RUNTIME = 'D:/ollama/runtimes/PrismML-Eng/releases/prism-b12128-d7b2896/win-cuda-12.4-x64'
& C:/Users/Nathan/Desktop/astra_construct0/.venv-cuda/Scripts/python.exe orrery-round10/export/llama_cpu.py --new-tokens 12
```

```python
from llama_cpu import LlamaCPU, render_chat
with LlamaCPU(model_path, threads=2, n_ctx=2048) as model:
    ids = model.chat_tokens(messages)
    logits = model.logits(ids)                 # corrected full-vocabulary logits
    token = int(logits.argmax())
    text = model.detokenize([token])
    done = model.is_eog(token)
    following = model.logits([token], reset=False)
```

One owner must serialize access to a context; it is not thread-safe. `logits(..., correct=False)` explicitly exposes raw values for diagnostics. Do not apply softcap twice. `greedy` deliberately produces a fixed number of tokens for fidelity testing; serving code should use native `is_eog` and its own bounded token limit.

## Exact chat framing

The base release predates the selected adapter's tokenizer configuration and had no tool chat template. Export explicitly installs the **training `TOOL_CHAT_TEMPLATE`**, instead of falling back to generic role text.

`render_chat(messages)` includes one literal `<bos>` and must be tokenized with `add_special=False`; `chat_tokens(messages)` handles that correctly. The official GGUF template omits literal BOS because this tokenizer's `add_bos_token=true`; tokenizing that official template uses `add_special=True`. Both routes were compared against native `conversation_token_ids(..., tool_mode=True)`.

`chat-parity-receipt.json` binds an actual archived verified documentation observation. Its after-docs prefix (1470 tokens) and multi-turn follow-up (1542 tokens) matched exactly across the native training template, official exported Jinja plus actual DLL tokenizer, and wrapper helper. They retain tool JSON, assistant generation prefix, one BOS and one/two assistant EOS tokens respectively. Native EOG recognizes EOS ID 2. Full special-token and Unicode detokenization round trips also passed. This checks framing, not autonomous tool-choice capability.

## Re-export a separately approved adapter

The R08 artifact is immutable. A different adapter requires an explicit trusted checksum and unique output filename:

```powershell
& C:/Users/Nathan/Desktop/astra_construct0/.venv-cuda/Scripts/python.exe orrery-round10/export/export_model.py --adapter PATH_TO_ADAPTER --adapter-sha256 TRUSTED_SHA256 --out orrery-round10/export/UNIQUE-CANDIDATE.gguf --role 'candidate; not yet qualified'
```

The parent base remains pinned to the exact 538M checkpoint. The driver checks adapter identity, available training provenance, projection compatibility, finite factors and merge scale 1. New receipts/header inventories are named after the new artifact; they do not overwrite R08 records. `--outtype f32` is available for a precision control. Exporting a candidate does not qualify it or establish that the R08 fidelity measurements apply to it; a new adapter needs its own comparison.

## Evidence and reproduction

- `fidelity-receipt.json`: actual F16 loader, full-vocabulary comparisons, tokenizer agreement and native/cached greedy outputs.
- `f32-fidelity-receipt.json`, `q4_k_m-fidelity-receipt.json`, `q8_0-fidelity-receipt.json`: same sealed inputs/reference, separately labeled formats.
- `fresh-prefixes.json`: construction and token IDs, SHA256 `5281540ba40702cae68a227535a07265633726cddb06cb07cd8954eab0e0f32b`.
- `torch-reference.npz`, `gguf-reference.npz`, and labeled NPZ files: actual full-vocabulary vectors.
- `chat-parity-receipt.json`: complete multi-turn framing proof and observation-source checksum.
- `runtime-tests-final.log`: three targeted tests passed, including once-only correction, correct ordering relative to temperature, bounded errors and tool framing.
- `quantize-q4.log`, `quantize-q8.log`: actual CPU quantizer receipts. No production runtime or source tree was changed.

Use `fidelity.py` for the frozen R08 baseline; `chat_parity.py` for framing; `compare_f32.py --model FORMAT_GGUF --label LABEL` for another format of **that same** R08 model; and `test_runtime.py` for the helper checks. The comparison command rejects a different adapter identity rather than comparing it against the wrong Torch reference. An initial uninstrumented Torch attempt was interrupted during import; the completed instrumented run and its receipts are authoritative.
