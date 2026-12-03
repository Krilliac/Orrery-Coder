# Verified project-scoped reference memory

`memory.py` is a local persistent reference adapter for Orrery's actual `ReferenceLibrary.lookup({'query':...})` and `tool_agent.run_episode` docs path. The database stores sourced facts,current revisions,evidence,retrieval use,and externally reported verification outcomes. It does not start a model,change weights,search the network,run a shell,or ingest chat/history by default. Queueing and source refresh are an explicit bounded control loop,not evidence of subjective curiosity.

Frozen implementation SHA256: `4f39e53f62559acc4b674e9c46ef4c7510828c9d01acf5b0ab59b356c8efc93a`.

The registered demo has two independent project scopes,`demo-alpha` and `demo-beta`,with seven facts each:four explicitly tagged synthetic project settings and three actual Python API behaviors checked in genuine CPython3.12 WASI. The Python notes are hand-authored local notes,not copied official documentation. The original `demo/` sources are immutable examples;tests and source-change proofs use separate clones.

```python
from memory import PersistentReferenceLibrary, run_episode_with_memory

with PersistentReferenceLibrary(db_path, catalog_path, "demo-alpha") as library:
    receipt = library.lookup({"query": "What is the configured worker count?"})
    episode = run_episode_with_memory(actor, request, tools, library,
                                     max_actions=8, verify=owner_checker)
```

You can also pass `library` directly into the existing `orrery.tool_agent.run_episode`. Its real docs dispatcher calls this adapter and returns only actual receipts. `run_episode_with_memory` additionally queues research from actual failed-test receipts or low completion confidence,and records use against an owner-supplied external checker result. The checker must return an actual `passed` Boolean and must not evaluate model-generated code on the host. Retrieval counts mean actual lookup calls,not successful model reasoning. External-use successes are caller-supplied evidence digests;they never promote an unsupported source to truth.

## CLI and registered sources

From the workspace,global arguments precede the subcommand:

```powershell
$memoryArgs = @("repair-round09/knowledge/memory.py", "--db", "repair-round09/knowledge/demo/memory.sqlite", "--catalog", "repair-round09/knowledge/demo/demo-alpha/catalog.json", "--scope", "demo-alpha")
python @memoryArgs ask "What is the configured worker count?"
python @memoryArgs recall "What is the configured worker count?"
python @memoryArgs research --max-jobs 4 --max-rounds 2 --max-seconds 10
python @memoryArgs reconcile
python @memoryArgs status
python @memoryArgs export --out NEW_EXPORT.jsonl
python @memoryArgs validate --rows NEW_EXPORT.jsonl
```

`scheduler` aliases bounded research. `learn QUERY --confidence 0.4` records a hash-only low-confidence gap;`--failed` records a verification gap without storing a proposed answer. `observe --fact-id ID --passed --evidence-digest SHA256` records an actual external outcome;omit `--passed` for failure. No source/document is automatically registered by those commands.

Minimal catalog and source:

```json
{
  "schema": "orrery-local-knowledge-v1",
  "scope": "example-project",
  "sources": [{
    "id": "settings", "path": "settings.json",
    "kind": "json_settings", "trusted": true,
    "revision": "v1", "tag": "synthetic_project_settings",
    "facts": [{"id":"workers", "question":"What is the worker count?", "pointer":["worker_count"]}]
  }]
}
```

The referenced `settings.json` can contain `{"worker_count":3}`. Paths resolve inside the catalog directory;only explicitly registered files and selected JSON pointers/fact IDs are read. Registrations require owner approval (`trusted:true`);this is not automatic truth certification. Untrusted registrations are not ingested. Sensitive/history/prompt paths and selected secret-like fields are rejected;unregistered fields/documents are never persisted. Owners must still register benign material rather than relying on a universal secret detector.

`fact_notes` sources contain `{"facts":[{"id","question","value","excerpt","probe_id"?}]}`;the catalog explicitly selects `fact_ids`. Optional fixed `probes` map IDs to `{kind:"wasi_expression",expression:"..."}`. Model text never supplies probe expressions. Probes are parsed only on the host,then run inside the existing isolated WASI interpreter with1s guest deadline,1.5B fuel,192MiB memory,bounded output and parent-worker supervision. They compare the expression's JSON result with the source's typed value. Settings facts are verified against actual selected JSON values;behavior facts can additionally carry WASI program/assertion digests. Neither mechanism establishes arbitrary real-world truth beyond its registered evidence.

Every recall/lookup validates current registrations and source hashes. Changed,missing,retracted or withdrawn support retires the old fact version;conflicting current answers to the same scoped question are quarantined. Old versions remain in the local audit database but are not returned/exported. Source hash is authoritative when a human revision label remains unchanged. Revalidation failure rejects/suspends support rather than retaining a stale answer.

Raw user queries are never stored by default. Gaps contain a normalized-query hash and,where available,a registered public source key. Research rescans only the registered small local catalog,prioritizes due failures/changes,and stops on job/round/time budget or no new evidence. Retries are bounded to two per evidence epoch. A hash-only out-of-catalog gap can resolve when a newly allowed source supplies its canonical question;unregistered free-form questions otherwise remain unresolved. The durable proof demonstrates that exact case after restart. This does not discover arbitrary new web knowledge.

## Exports and validation

Each JSONL row has schema `orrery-verified-knowledge-row-v1`,`approved:true`,`status:"verified"`,scope,fact ID,question,short answer,source ID/path/revision/SHA256,evidence/evidence digest,verification level,tag,use counters,and a QA message skeleton. Export revalidates live sources and registered probes before writing exclusively to a new file. Stale,retracted,rejected,untrusted and conflicting records are excluded.

Call `library.validate_record(row)` before consuming an earlier export. It verifies current scope/approval/source/hash/revision,exact answer/evidence,source tag,critical behavior-proof digests,and any supplied training messages. A changed source makes its old exported fact IDs invalid. `catalog_sha256` records export provenance;adding an unrelated approved source does not by itself falsify unchanged supported facts. Historical usage counters may increase after export.

Always put `row.scope` into the actual model request/system context before mixing project examples:alpha/beta deliberately share canonical questions with different project-setting answers. The provided QA `messages` are a skeleton;the separate scope field is mandatory context for multi-project closed-book training. The consolidation lane explicitly binds scope in its generated requests. Docs-observation training should use the real receipt and current source validator. Exporting rows is not a weight update,and retirement in SQLite does not prove a trained model has forgotten old answers.

## Reproducible proof

`python repair-round09/knowledge/run_tests.py` writes `tests.log` and `test-verification.json`. Tests cover independent-process reuse,project isolation,changed/missing/retracted/untrusted/conflicting sources,failed WASI checks/bounded retries,source/probe budget deferral,private prompt/secret non-ingestion,training-message binding,and the actual docs tool path. They use harmless generated project fixtures,not user transcripts.

`proof-final/verification.json` records a durable real local-source/SQLite/process/WASI integration demonstration:7initial facts,the same fact reused after restart,worker setting3→7invalidating its prior export,a queued checkpoint gap resolved after an allowed source was added,three Python facts retired after source removal,and a successful real docs dispatcher receipt. Its actor is explicitly **scripted host code**,not Orrery inference. `actual_model_run_performed:false` and `weight_update_performed:false` remain explicit. Actual model-selected docs actions and a candidate consolidation update are separate root-owned experiments.

Canonical initial exports for those experiments are `demo/alpha-verified-v1.jsonl` (SHA256 `bfc3f5dbaebdd3b3fba2e802da0dd6e9a69e32fa1cc6bfe1394db9a369091a73`) and `demo/beta-verified-v1.jsonl` (`69e527b4c5b56af36f721ee3f2dcff2a274a8276aec80f169512b9b93e405575`). Each contains7facts. They remain valid while their registered demo sources remain unchanged.
