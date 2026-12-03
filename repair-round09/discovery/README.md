# Offline discovery provider

`DiscoveryReferenceLibrary` extends the existing `PersistentReferenceLibrary` without changing it. Pass the wrapper instance to the existing docs/reference-library consumer. Its public entry point is the same `lookup({'query': query})`; `ask(query)`, `recall(query)`, verified `export(path)`, `validate_record(row)`, context management, evidence feedback and project-scoped SQLite persistence remain available.

The provider discovers **new records from installed sources**, rather than returning a pre-authored answer list. For example, `statistics.quantiles` is available for documentation even though it is not registered as an executable probe. It imports only owner-registered standard-library modules and checks their import specs and installed locations before importing. Documentation comes from introspection/docstrings. Every record binds the module, implementation symbol, Python version, documentation hash, module/extension/interpreter content hashes, owner-policy hash and, for experiments, pinned guest-runtime hash.

## CLI

Run from the workspace root in PowerShell:

```powershell
python repair-round09/discovery/provider.py --state repair-round09/discovery/my-state init --modules bisect,statistics,itertools,heapq
python repair-round09/discovery/provider.py --state repair-round09/discovery/my-state ask 'docs: statistics.quantiles'
python repair-round09/discovery/provider.py --state repair-round09/discovery/my-state ask 'probe: bisect.bisect_right([1,2,2,4],2)'
python repair-round09/discovery/provider.py --state repair-round09/discovery/my-state recall 'probe: bisect.bisect_right([1,2,2,4],2)'
python repair-round09/discovery/provider.py --state repair-round09/discovery/my-state export --out repair-round09/discovery/my-verified.jsonl
```

`init` is the owner registration step. It creates a dedicated policy/catalog/scope. Only the four named installed stdlib modules are supported; a subset may be registered. A qualified `module.symbol` is the reliable docs query format. An unqualified query is accepted only when bounded symbol/docstring matching identifies one result; ambiguous and unsupported queries return an explicit unsuccessful receipt. There are no network or external package lookups. State/export paths must remain below `discovery/`, and an existing owner policy or export is not overwritten by its creation command.

## Experiments and evidence

The model supplies a question, never an answer or executable host program. `probe:` accepts one approved `module.function` call with short pure literal positional arguments. Nested calls, comprehensions, attribute chains, indexing, arithmetic, keywords and expansion are rejected. Inputs are capped at 240 characters, 64 literal nodes, nesting depth two, 32 items per container, finite numbers of absolute value at most one million and restricted strings of at most 16 characters. Iterator adapters are finite and bounded; heap selection is at most 16 results, islice bounds at most 32. Output JSON is at most 400 characters.

Approved probes cover bisect left/right; statistics mean/median variants and variance/deviation; heapq nlargest/nsmallest; and finite itertools islice/chain/accumulate. The expression is reconstructed from parsed literals and owner-approved names, then run **only inside the existing pinned CPython 3.12 WASI guest**, twice independently, with matching output required. The existing memory verifier additionally reproduces that observed value through its registered `wasi_expression` contract. Guest limits are one second, 1.5 billion fuel, 192 MiB and 1,000 output bytes. Runtime file and Wasmtime hashes/version are checked against the existing owner-pinned manifest. No model-provided code is evaluated or executed on the host.

Generated notes and catalogs are provider-owned, with module and experiment evidence attached. The verified memory system stores project-scoped facts, provenance, source hashes and behavioral receipts. Each access/export checks the live source fingerprint and provider note hash; changes retire the prior registration before it can be recalled or exported. Old exports must pass `validate_record` before reuse. Owner policy changes take effect in a new provider instance. Failed/unsupported experiments do not become facts. Exported rows can enter a separately approved verified-data pipeline; this feature itself performs **no model weight update**.

The current limits are 24 discovered records and 16 executable-probe registrations per owner state. There is no automatic eviction or unlimited exploration loop. One library instance owns one state directory at a time; concurrent state writers are not supported. Dependencies are the installed stdlib and the existing Orrery memory/WASI runtime; no software installation is performed.

## Verification

```powershell
python repair-round09/discovery/test_provider.py
python repair-round09/discovery/verify.py --state repair-round09/discovery/new-proof-state
```

`verification.json` binds the actual completed run, source hashes and export. `proof-state-v3/first-discovery.json` contains new discoveries from an empty catalog: documentation for `statistics.quantiles`, bisect result `3`, heap result `[8,4]`, and islice result `[4,8]`. Each behavior has two matching guest observations. `proof-state-v3/restart-recall.json` contains four independent CLI-process recalls without regeneration, and `proof-state-v3/verified-export.jsonl` has four validated exported rows. The tests cover 15 rejected AST patterns, unknown/ambiguous docs, guest failure without fact creation, note tampering, policy/source fingerprint drift, export validation and process restart recall. `proof-state-v1/` is a preserved incomplete startup attempt; it is not a successful proof. `proof-state-v2/` is an earlier successful run, superseded by v3 after the canonical-expression length check was added.

This verifies a practical bounded discovery-and-recall mechanism. It does not demonstrate unrestricted autonomous research or improved model weights, and installed documentation is kept distinct from experimentally observed behavior.
