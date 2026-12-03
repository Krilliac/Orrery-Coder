# Bounded source-bound consolidation experiment

The single measured candidate is **withheld**. The original 538M model plus
round06 adapter remains recoverable and is the automatic-query fallback.
No automatic weight replacement occurred. The candidate weights are a separate
rank8 fork; no base weights were modified and no files were uploaded.

## Measured result

The RTX5070Ti trial completed64 updates in87.47seconds, with6.44GB peak allocated
Torch memory. It used the real537,997,312-parameter base and2,170,880-parameter
round06 adapter. Greedy actual-model episodes used the existing `run_episode`
interface and the real source-bound `PersistentReferenceLibrary`.

| Measure | Before | After |
| --- | ---: | ---: |
| Free final answer correct,8 fixed cases |0|0|
| Actual model-chosen docs calls |0|0|
| Grounded end-to-end correct |0|0|
| Unseen-fact grounded correct,4 cases |0|0|
| Answer correct after host-scheduled real docs observation |0|4|
| Functional coding guard,4 historical TRAIN problems |2|1|
| Appropriate guard edit actions |4|4|
| Guard teacher-target NLL |0.0690185|0.0776424|

All4 improved observation-to-answer cases concern facts included in training;
all4 unseen-fact cases still failed even after their actual evidence was supplied.
This does not establish source reliance or independent documentation use. The
small functional guard regressed, so promotion fails regardless of loss reduction.
No further tuning or checkpoint selection uses these outcomes.

The initial candidate-001 directory is only an abandoned CPU waiting gate. It
loaded no model. On Windows WDDM, normal desktop applications appeared in
`nvidia-smi` compute PIDs. Root confirmed the preceding repair worker had exited
and reserved the exclusive session slot. Candidate-002 checked that immutable
completion receipt plus low utilization and sufficient memory before loading.
The GPU process exited normally after the one real trial.

## Sources and fixed split

`prepared-v2/manifest.json` binds exact export, source, catalog and memory-core
hashes. Before and after training, all14 rows passed the authoritative current
`validate_record` API. The prior `prepared/` bundle remains deliberately stale
against an earlier core revision; it was refused before GPU use.

There are14 approved fact rows: four explicitly synthetic demo-project settings
and three real Python API behaviors for each of two separately named scopes.
Real Python behavior notes have independent WASI receipts. These are demo
settings, not discoveries about a production project. No user conversations or
private transcripts enter the data.

One subject in each source category was withheld across both scopes by a fixed
hash before model execution. Ten fact identities yield60 SFT rows: three prompt
variants each for docs-request targets and answers after actual lookup receipts.
Eight evaluation cases use separately held-back phrasings, including four
entirely unseen fact identities. Every request includes the project scope.
Training discoveries and observation prefixes were **host scheduled**; actual
model-chosen discovery is scored separately from those labels and prefixes.

`source-change-fixture/RESULT.json` is a CPU harness test: a cloned synthetic
setting changed from3 to13, the actual validator rejected its old export, and
actual lookup returned13 with a different source digest. Original approved
sources stayed immutable. This fixture is not a model-generated learning event.

## Query the real model

From the session workspace in PowerShell:

```powershell
$python = 'C:/Users/Nathan/Desktop/astra_construct0/.venv-cuda/Scripts/python.exe'
& $python -B repair-round09/consolidation/query.py --catalog repair-round09/knowledge/demo/demo-alpha/catalog.json --scope demo-alpha --question 'What is the configured worker count?' --adapter auto --device cpu
```

Any deliberately registered catalog supported by `knowledge/memory.py` can be
supplied with its explicit scope. Catalog paths and registered source contents
are validated by that library. Automatic candidates are scoped to their bound
catalog; other scopes use the original adapter. `--adapter original` explicitly
uses the preserved parent. `--device cuda` uses the RTX and must respect other
active jobs; CPU is the default. Each invocation has at most4 model actions and
128 generated tokens per action. The CLI entrypoint was checked with `--help`;
the actual-model measurements are the recorded cycle episodes, not a separate
CLI inference benchmark.

Output contains the actual answer, full episode, selected adapter and
`model_chosen_docs_calls`. `harness_fallback` is always false. Non-doc actions
receive rejection receipts; no model-supplied host command is executed and no
workspace edit is permitted by this interface. A failed or missing final answer
is reported as such. Query text is not used for training.

`query.make_actor(model_path, adapter_path, device, max_tokens)` is the reusable
actual-model actor factory. `registry.resolve()` provides the validated automatic
adapter path; it rechecks current provenance and falls back if stale or missing.
Code using the factory directly should apply the same registry/scoping policy.

## Reproduce and audit

The scripts require the existing local Orrery checkout, Transformers/Torch,
safetensors, tokenizer and pinned WASI assets. They never download dependencies
or start a service. Paths to those existing assets are in `common.py`.

```powershell
& $python -B repair-round09/consolidation/test_workflow.py
& $python -B repair-round09/consolidation/registry.py resolve
```

Four CPU workflow tests passed: real registered docs receipt dispatch through a
clearly scripted actor fixture; model-command rejection; and atomic withholding
plus missing-artifact fallback. `freshness_trial.py` is intentionally single-use
per output directory to preserve its source-change receipt.

To recreate data in a new immutable directory, run `prepare.py --out <new-path>`.
The exact measured GPU command is:

```powershell
& $python -B repair-round09/consolidation/cycle.py --model repair-round06/base-release --starting-adapter repair-round06/trained/repair-adapter.safetensors --bundle repair-round09/consolidation/prepared-v2 --out repair-round09/consolidation/runs/candidate-002 --wait-for repair-round09/rtx/static1152-final/generation.json --steps 64 --seconds 280 --gpu-slot-approved
```

It refuses an existing output directory. A new run requires a new reviewed slot
and fresh evaluation plan; the flag records explicit controller authorization,
not a general permission to compete with running GPU workloads.

`registry.py decide` requires an independently authored scoring receipt bound to
the exact result and before/after episode/guard artifacts. It requires actual
grounded improvement, no coding guard regression, current approved source
bindings and exact weight digests. Registry replacement is atomic under an
exclusive lock; immutable candidate and parent weights are preserved. A rejected
candidate is recorded as withheld. Neither a lower SFT loss nor the CPU fixture
can promote it. Missing, removed, stale or modified provenance makes resolution
return the recoverable original adapter.

## Separate capability-matched query policy

The original unconstrained consolidation result remains fixed. `query.py` also
offers `--policy capability-matched`. Its system message advertises only the
actual docs/final schemas. The model greedily chooses the tool name from its
actual logits with a two-name token grammar; the JSON prefix and valid-name
vocabulary are host constraints. This is explicitly labeled constrained model
selection, rather than free generation of a tool action.

If docs is selected, the host supplies the user's unchanged question as the
search query. No free query-generation claim is made. The real library returns
its receipt, and the model generates its final answer without a host answer.
Malformed or missing finals remain failures. Optional `--source-fallback`
allows a separately reported host answer only when a verified receipt exists
and the model produced no usable final; it is off by default. The trial leaves
that fallback disabled and uses the original round06 weights, with no updates
or activation of the rejected consolidation candidate.

```powershell
& $python -B repair-round09/consolidation/query.py --catalog repair-round09/knowledge/demo/demo-alpha/catalog.json --scope demo-alpha --question 'What is the configured worker count?' --adapter original --device cpu --policy capability-matched
```

CPU preflight froze eight independent phrasing/absent/ambiguous queries in
`policy-v1/cases.json`. All six verbose factual paraphrases missed the current
lexical retriever; the absent query missed and the vague query was ambiguous.
Every one of these cases remains in `policy-v2/cases.json`, alongside four
canonical-question API positive controls added after CPU lookup diagnostics and
before any model trial. This records retrieval limits rather than selecting
cases on model behavior. All twelve are reported unconditionally. The separate
`policy_trial.py` requires a fresh explicit GPU slot and completion receipt;
the policy experiment cannot change the candidate registry or primary repair
model selection. Its measured output, when present, is
`policy-v2/model-trial02/RESULT.json`. The first policy attempt failed on a
strict history-alternation preflight before any case result. Removing its
redundant user turn fixed the runtime format; the same twelve cases and original
weights completed in25.234seconds on the single bounded retry. Actual constrained
logits selected docs12/12; queries were host-filled12/12. The four canonical
controls retrieved verified evidence, but the model produced zero valid final
answers across all twelve, including absent/ambiguous cases. For canonical
controls its subsequent generated action was tests, which this policy never
executes. There is no demonstrated answer competence or reliable abstention.

`CPU-SCORES.json` replays all twelve decisions, verifies greedy name selection
against recorded allowed-token logits and revalidates current actual receipts.
WASI fuel consumption is a measurement and can vary on replay; source/evidence,
program/assertion hashes and proof status are compared. The exact used query
source is snapshotted as `used-query.py` beside the trial receipt; its SHA matches
the receipt. The current CLI differs only in a clarified module description.
