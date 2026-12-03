# Scope-local host retrieval

This optional wrapper finds one current approved stored record and returns its
verbatim short answer with the actual docs receipt, source revision and source
SHA. Output explicitly records `host_retrieval: true`, `model_generated: false`
and `answer_origin: host_retrieved_verified_record`. No query or answer is used
for training. There are no network, model, GPU or host-command calls.

## Query

From the session workspace in PowerShell:

```powershell
$python = 'C:/Users/Nathan/Desktop/astra_construct0/.venv-cuda/Scripts/python.exe'
& $python -B repair-round09/retrieval/query.py --catalog repair-round09/knowledge/demo/demo-alpha/catalog.json --scope demo-alpha --question 'What worker count should this project use?'
```

For an existing integration, load this module and call:

```python
receipt = query(
    question,
    db_path=owned_audit_db,
    catalog_path=explicit_approved_catalog,
    scope=explicit_scope,
)
if receipt['ok']:
    answer = receipt['verified_answer']
    source = receipt['source']
```

`source` contains scope, source ID, revision, SHA256 and evidence digest. The
ordinary docs `stdout`, `knowledge`, status and execution fields remain the real
underlying library receipt. `retrieval.canonical_query` records the host's lexical
projection. An abstention returns `ok: false`, `verified_answer: null`, an explicit
reason, and no invented final answer. The caller owns and authorizes the catalog,
scope and DB paths; defaults keep the audit DB under this wrapper's directory.

The wrapper uses the existing `knowledge/memory.py` public API and installed
local Orrery/WASI assets. That core is unchanged. The portable-memory bridge
does not require this wrapper; its integration is optional.

## Matching and source freshness

The generic rule was frozen before queries were tested. It tokenizes question
words, applies small plural stemming and a general request-word stop list, then
uses scope-local IDF-weighted query/record coverage. Admission requires at least
0.75 record coverage, 0.65 query coverage, combined score0.80 and a0.18 margin
above the second candidate. Unmatched informative query terms cause abstention.
Numeric order, quoted strings, code delimiters and statically parsed code-island
ASTs must match; explicit negation/transformation words cause abstention. ASTs
are parsed for identity only and are never executed. There are
no case-specific answer mappings, language-model scores or learned thresholds.

Every request forces the authoritative current export, including registered
behavior probes. Every admitted export row passes `validate_record`. A selected
canonical question then goes through the real library lookup, and its identity,
source/evidence hashes and current validation are checked again before return.
The cache DB stores canonical source facts and library use counters. The wrapper
does not retain the user's raw question or create new learned facts. Missing,
revised, retracted or conflicting sources are rechecked on each request.

Matching remains a conservative lexical heuristic. Unsupported synonyms, heavily
rephrased questions or extra constraints can abstain; high overlap cannot prove
arbitrary semantic equivalence. The canonical question and cited source let the
caller inspect what was actually retrieved. No new code behavior is inferred
from an expression that lacks a stored supported record. Inputs are bounded to
300characters and512 current records. Re-running approved WASI probes on each
query favors freshness over latency.

## Verification artifacts

`RULE-FROZEN-v3.json` contains the final exact rule/code digest and thresholds
before a new independent set of fourteen phrasings was created. The earlier v2
rule/receipts and `query-v2-frozen.py` are retained as preliminary evidence. After
its test pass, static safety review identified untested method/slice-position and
extra-transformation weaknesses. V3 adds generic AST identity and unmatched-term
abstention; it was frozen before `fresh-queries-v3.json` was authored. No parameter
or stop-word tuning used either set's outcomes. Three targeted static safety
regressions and six existing abstention controls accompany the new phrasings.

`verify_v3.py --run` checks the fixed23 queries, an actual restarted Python process,
two scopes sharing the same fact names and audit DB, source revision/deletion,
and conflicting approved records. Source mutation tests operate on isolated
synthetic fixture copies. Original demo catalogs/settings remain immutable.
`verification-v3/RESULT.json` contains final receipts and actual counts. The
preliminary `verification/RESULT.json` and `DIAGNOSTIC.json` refer to v2 only.
These tests are
host retrieval checks, never model-answer or model-learning measurements.

Final v3 verification passed23/23 fixed queries:14/14 new factual paraphrases,
nine abstentions/regressions, zero false-positive answers. Restart, two-scope
separation, revised/deleted-source and conflicting-record checks also passed;
original source files remained unchanged. The complete verification took101.157
CPU seconds. All14 factual answers were verbatim stored values with source-bound
receipts; these counts provide no model-generated-answer credit.

The demo includes four synthetic project settings and three independently
WASI-checked Python behaviors in each scope. A successful demo test does not
establish broad natural-language or general code-understanding capability.
