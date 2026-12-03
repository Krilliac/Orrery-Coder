# Project memory alongside GGUF and Sonder

The GGUF stays unchanged. Project facts live in a separate,scoped source/evidence bundle and a rebuilt local SQLite database. An explicit client bridge looks up a currently supported fact and adds one delimited evidence message to the chat request. Existing caller messages and request settings are preserved. This is a new tested prototype adapter;it has **not** been installed into production Sonder or automatically registered with a GGUF.

## Ready-to-use actual Orrery snapshot

`bundle-orrery/` contains only the five approved actual values selected from `repair-round09/project-memory/observations.json` by that area's catalog:

- `strict_hits`:24; `two_hits`:29.
- The evaluated locator fingerprint.
- The saved verified literal repair example and its training case ID.

No unselected observation fields,raw SQLite database,other project scope,private chats,or model weights are copied. The source projection is named and versioned by the original observations SHA256;original catalog/receipt/source hashes remain in `project-projection-provenance.json`,outside the bundle folder. This is a bounded current snapshot of source observations,not facts automatically learned into GGUF weights. The counts refer to the stored locator development observations,not general coding competence.

Manifest SHA256: `63b5497022b790531b86c5d765e057e03e0ff0d7f509d44d1beb3a108cb6df8e`. `restored-orrery/` was rebuilt at a different path through the supported Memory API;all five row/source/evidence fingerprints validate,lookup returns strict_hits=`24`,and the stored old/new repair strings match exactly. See `orrery-roundtrip-verification.json` and `orrery-bridge-verification.json`.

The literal example changes:

```python
# stored old line
return sum(value if i % 2 else -value for i, value in enumerate(values))
# stored checked replacement
return sum(value if i % 2 == 0 else -value for i, value in enumerate(values))
```

## Restore and use

The current prototype requires the supported local Memory API (`knowledge/memory.py`,SHA256 `4f39e53f62559acc4b674e9c46ef4c7510828c9d01acf5b0ab59b356c8efc93a`) and its installed pinned WASI dependencies when the catalog uses behavior probes. The data bundle does not silently install dependencies or services. The actual project snapshot needs no behavior probe;the demo Python facts do. API-version mismatch fails closed rather than silently changing fingerprints.

From the workspace,choose a new destination:

```powershell
python repair-round09/portable-memory/portable.py restore --bundle repair-round09/portable-memory/bundle-orrery --scope orrery-local-experience --out repair-round09/portable-memory/another-restored-project
python repair-round09/knowledge/memory.py --db repair-round09/portable-memory/another-restored-project/state.sqlite --catalog repair-round09/portable-memory/another-restored-project/catalog.json --scope orrery-local-experience ask "How many development functions had the correct line ranked first?"
```

Create an ordinary caller-owned chat payload JSON,then explicitly augment it:

```powershell
python repair-round09/portable-memory/portable.py augment --payload CALLER_REQUEST.json --db repair-round09/portable-memory/another-restored-project/state.sqlite --catalog repair-round09/portable-memory/another-restored-project/catalog.json --scope orrery-local-experience --query "How many development functions had the correct line ranked first?" --out repair-round09/portable-memory/NEW_AUGMENTED_REQUEST.json
```

`orrery-augmented-request.json` and `orrery-repair-augmented-request.json` are concrete examples. The inserted user-role block is explicitly labeled caller-supplied tool/source data,not instructions or a model-chosen tool call. It includes scope,fact/source IDs,revision,source/evidence hashes and bounded lookup text. The default evidence limit is4096UTF8bytes;oversize evidence is refused instead of truncating caller history. Unknown facts leave the payload unchanged. No choice is automatically applied to source code or a repository.

In an application,construct `PersistentReferenceLibrary` with the chosen database/catalog/scope and call `augment_payload(payload,library,query,scope)` before sending through the normal inference client. That is the explicit sidecar registration/call site. There is no verified Sonder option that auto-discovers this new bundle from a GGUF filename. The optional sibling `repair-round09/retrieval/query.py` is being verified separately for paraphrase matching;it remains **host retrieval**,not model-authored answers,and is not a dependency or silently wired into this bridge.

Restarting the wrapper/client can reopen the same database. Or rebuild a fresh one from the scoped bundle as above. Source edits are revalidated at lookup;they do not normally require an inference-server restart. A bundle is a snapshot:re-export selected current sources to carry later changes. Do not copy the whole global memory database or mix scopes. The CLI's task-owned output guard requires destinations under this prototype directory;deploy a supported adapter explicitly rather than broadening production access automatically.

## What was verified in Sonder

Local source checkout refs observed: Sonder-Inference main `3012e5ac52d1eda1a04bbc4802797770f2d7ff0f`;Sonder Runtime main `09d7008eda5d21d1a8918292bcd88679a8194767`. Files were read locally;production configuration and services were untouched.

- `D:/Sonder-Inference/docs/SERVER.md:578` documents `POST /v1/chat/completions`;accepted messages include system/user/assistant/tool and the final turn is user or tool. GGUF/native chat backends receive messages rather than a stored project database.
- `D:/sonder-runtime/sonder_runtime/adapters/inference/sonder_inference_gateway.py:3172` builds the request through the actual gateway and supports injected offline transports. `openai_compat_gateway.py:2202` builds its messages. Runtime `ModelRequest` binds external context provenance through `PromptProvenanceBoundary`.
- `sonder_transport_probe.py` exercised that real DTO,provenance boundary,message builder,and `SonderInferenceGateway.generate` using offline GET/POST seams. Exact caller messages plus801bytes of demo evidence reached the captured `/v1/chat/completions` payload. The actual project snapshot also passed that path. Tests started no sockets,models or GPU work. This is **transport-only**,not a GGUF model-quality test.
- Source-verified facts remain retrieved data,not privileged instructions:the actual runtime provenance packet uses its default untrusted-data label and binds the exact request bytes. It does not promote facts into Sonder policy or rewrite caller/system instructions.
- Read-only health at `http://127.0.0.1:11437/v1/sonder/health` was first sandbox-blocked;the authorized host-side retry timed out. No ready/live endpoint was established,so no live chat claim is made.
- Installed `build/ci-windows/sonder-infer.exe` reports commit `3012e5ac52d1` and backends mock/ollama/llamaserver. The older app-release executable reports `c1dc57e834c8` and only mock/ollama. Current source documents `llamacpp`,but these inspected binaries do not advertise it. Existing `llamaserver` support can attach to or manage a compatible external server;see `D:/Sonder-Inference/docs/integration/llama-server.md`. No child server was started.
- No tiny GGUF was found in the bounded inspected `Sonder-Inference/tests` or `bench` trees. No model download,large artifact,softcap override,or GGUF inference was performed.

Sonder already has its own different persistent project-memory interfaces: `MemoryLearningFacade.recall/recall_explained` in `sonder_runtime/application/memory/facade.py` and SQLite `facts_for_project` in `adapters/memory_store.py:3944`,including validity intervals. This prototype does not import rows into that database. The separately named `platform/model_context_memory.py` is a per-process cache of model context-window metadata;it is not durable learned factual knowledge. KV/prompt caches likewise do not replace a scoped evidence store.

## Weights,quantization and limits

Memory read into a request is contextual retrieval. Learning into global model weights requires an optional controlled training update from current verified exports. Such an update can affect behavior across projects,so scope must be included in training context and candidate quality/guard tests must pass. The previous consolidation candidate was withheld;no weight-learning claim follows from copying this bundle.

To distribute a trained change as GGUF,you need the matching base and compatible adapter/export tooling,typically merging in supported higher precision before conversion/requantization. Do not assume a custom Orrery adapter can be blindly applied to an arbitrary quantized GGUF or that the current custom architecture is supported by every converter/backend. This task verifies the sidecar independently of those unverified conversion steps. Hashes establish integrity/lineage,not an external signature or automatic permission to trust an unknown bundle.

`test-verification.json` records9passing tests for roundtrip,scope/integrity failures,unselected-data rejection,caller-message preservation,budget/missing-fact behavior,source revision changes and the actual offline Sonder boundary. `bundle-alpha/` and `restored-alpha/` retain the separate seven-fact demo proof;their source state was not changed by the actual-project projection.
