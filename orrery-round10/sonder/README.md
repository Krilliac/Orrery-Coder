# Isolated CPU Orrery GGUF through Sonder Inference

This is a real local serving bridge, not an installed production integration. Actual Sonder Inference forwards requests to a CPU-only upstream using the pinned llama DLL and an immutable Orrery GGUF. The upstream restores Orrery's final `30*tanh(logits/30)` before decoding, using the exported training chat template with exactly one BOS. F16 still introduces small numerical differences; see the export fidelity receipts.

No production configuration is changed. All listeners bind `127.0.0.1`. Each run owns two child process handles, two private ports, a fresh state directory, and a finite lifetime. Python/NumPy and the existing local binaries are required; there is no download or GPU load.

## Launch, status, stop, and restart

Run from the workspace root, replacing paths and hashes if relocating the kit. Use a different alias and state directory for another model. B is an evaluation candidate, not a promoted general model.

```powershell
$env:ORRERY_LLAMA_RUNTIME = 'D:/ollama/runtimes/PrismML-Eng/releases/prism-b12128-d7b2896/win-cuda-12.4-x64'
python -B orrery-round10/sonder/corrected_supervisor.py run --state-dir orrery-round10/sonder/my-b-run --alias orrery-r10-b --si-binary D:/Sonder-Inference/build/ci-windows/sonder-infer.exe --gguf orrery-round10/export/orrery-538m-r10-b-f16.gguf --gguf-sha256 c23eb8ad2e3cecb10c82104c46c8d7d0032276b2f973337a969f7676455e1e71 --minutes 15
```

The launch remains in the foreground as supervisor. In another terminal:

```powershell
python -B orrery-round10/sonder/corrected_supervisor.py status --state-dir orrery-round10/sonder/my-b-run --alias orrery-r10-b
python -B orrery-round10/sonder/corrected_supervisor.py stop --state-dir orrery-round10/sonder/my-b-run --alias orrery-r10-b
```

After the supervisor reports stopped, the same launch restarts cleanly. No marker/log deletion is needed: each launch creates `run-UTC-UUID/` and updates `current.json`. Prior receipts remain intact. `--minutes` is bounded to 1–30; default SI/upstream ports are 18447/18448, configurable with `--si-port`/`--upstream-port`. An active run in the state directory or occupied port is refused.

`--si-binary` accepts `SONDER_INFER_BINARY`; `--loader` accepts `ORRERY_LLAMA_CPU_LOADER`; `--runtime-dir` explicitly overrides the child runtime directory. `ORRERY_SONDER_STATE` supplies the state default, but explicit `--state-dir` is recommended.

Stop signals only this run. The supervisor terminates its owned children and records exit codes plus both post-stop health checks in `cleanup.json`. It does not kill unrelated processes. Use the supported stop/interrupt path; this foreground runner is not an operating-system service manager.

## Request contract and privacy

Endpoint: `http://127.0.0.1:18447/v1/chat/completions`.

```json
{"model":"orrery-r10-b","messages":[{"role":"user","content":"Reply with a short answer."}],"temperature":0,"top_p":1,"top_k":1,"min_p":0,"repeat_penalty":1,"max_tokens":100,"stream":false}
```

Set `top_p:1` explicitly; SI otherwise defaults to 0.95. The bridge supports greedy decoding, 1–128 output tokens, and a 2048-token total context. Unsupported sampling settings, native API tools/grammar, logprobs, and structured response formats are rejected. Serialized tool-action JSON inside assistant text remains ordinary output.

SI requests internal upstream SSE even when callers request buffered output. The bridge buffers generation then emits valid SSE chunks; it does not provide real-time token streaming or a time-to-first-token measurement.

Chat requests and outputs are **not persisted by default**. SI response storage is disabled and upstream request logging suppressed. State/log files contain service metadata and errors. `--capture-receipts` explicitly enables generated-response JSONL for an authorized evaluation; those files may contain sensitive text. Separate `probe*.py` clients intentionally save evaluation inputs/outputs only when invoked.

CPU execution uses two threads, F32 KV cache, no GPU devices/offloading, and one generation lock. Child environment also hides CUDA/HIP devices. Startup and runtime are bounded; there are no automatic retries.

## Minimum local kit

- `sonder/corrected_supervisor.py`, `sonder/service_control.py`, `sonder/softcap_server.py`.
- `export/llama_cpu.py` and its exact adjacent `export/llama-release.h`; `--loader` permits relocation.
- Chosen GGUF and matching full SHA256.
- Python plus NumPy; serving needs no Torch, Transformers, or safetensors.
- Existing SI executable and matching pinned llama release dependencies: `llama.dll`, `ggml.dll`, `ggml-base.dll`, compatible CPU backend DLL and matching MSVC/runtime dependencies. Point `ORRERY_LLAMA_RUNTIME` at the complete release; do not mix DLL versions.

The loader verifies header/DLL hashes and Qwen3/softcap metadata. Copying these files does not register a production Sonder model. Memory evidence is separately supplied in caller messages; it never modifies GGUF weights. Quantization/adapter merging need separate fidelity and capability checks.

## Verified results and limits

Actual SI: `D:/Sonder-Inference/build/ci-windows/sonder-infer.exe`, commit `3012e5ac52d1`, SHA256 `6e6baa3cfd84bda77af03e38cf80761eeb60f621733d4ef5f78467db6cb65cb9`. It uses its external llamaserver backend. Existing llama release is build 12128, commit `d7b289683`.

R08 GGUF `31b7ab27de39de14386fa8041d74ab5cd0f269de27c55ef8fb7d1d8f05d59b34` was served first through stock Qwen3 (missing softcap), then through the corrected bridge. Corrected R08 measured tokenizer/top-1 agreement was 16/16, cached continuations 48/48; mean KL approximately `9.61e-7`. Actual archived docs/follow-up chat framing matched 1470/1542 token IDs. These finite checks measure format fidelity, not general answer quality.

B GGUF `c23eb8ad2e3cecb10c82104c46c8d7d0032276b2f973337a969f7676455e1e71` is 1,177,940,832 bytes. Its own native B comparison matched 6/6 tokenizer/top-1 prefixes and 24/24 continuation tokens; corrected mean KL `1.89484e-7`, maximum probability difference `0.000453786`. See `../export/b-fidelity-receipt.json`. This does not promote B or certify its capabilities.

Historical stock proof `GENERATION_PROOF.json` and `FALLBACK_24_29.json`: four real HTTP-200 generations, all incorrect on requested exact values. Corrected R08 `corrected-evaluation-sse/GENERATION_PROOF.json`: four real HTTP-200 generations, all incorrect. Enrichment used actual verified project-memory receipts and was explicitly host supplied. Root's separate frozen three-case R08 client reported 0/3 in both modes. The first `corrected-evaluation/` attempt was a superseded internal-SSE HTTP-400 transport failure, not a model-quality measurement.

Per-run `state.json` binds hashes, commands, owned PIDs, times and capture setting. A run's `cleanup.json` is required before claiming it stopped. Historical generation proof and current lifecycle status are separate evidence.

B actual live client checks completed before owner stop on 2026-12-02. Root reported 3/3 strict synthetic project questions correct in the model-directed mode, 0/3 in the assisted mode, and a malformed action on a separate real-project compatibility question. These are root-scored client outcomes, not an independent capability evaluation by this service lane. B cleanup then verified owned PIDs 3444 and 39736 absent, both endpoints refusing connections, both private ports bindable, and no upstream chat-output capture file. See `LIFECYCLE-SEAL.json` and the bound per-run cleanup receipt.
