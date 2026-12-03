# Round10 neural tool and memory trial

Both new adapters are experimental. The general coding gate failed, and the
separately selected B specialist scored7/14 grounded final answers against a
10/14 requirement. The original round08 coding adapter remains the qualified
parent; this lane activated nothing.

| Strict measure | Round08 baseline | Candidate B |
| --- | ---: | ---: |
| Grounded development facts |0/14|14/14|
| Grounded frozen final facts |0/14|7/14|
| Final researched abstentions |0/4|4/4|
| Final direct answers without lookup |0/2|2/2|
| Frozen functional repairs |3/4|2/4|
| Additional held-out repairs |0/8|0/8|
| Working source preservation/completion |4/4|4/4|

CPU action/source replay and actual WASI edit replay confirmed these counts.
Six final project failures copied the correct user query but contaminated docs
args with final-only confidence/status fields, causing strict rejection. The
model then echoed an error as an answer. One additional answer failed despite a
successful factual lookup. `RETROSPECTIVE.json` records this diagnosis without
changing weights, scoring or release gates.

This bounded trial starts from the selected round08 line adapter on the actual
537,997,312-parameter base. It trains the existing80 rank8 projection adapters;
ordinary round06 checkpoint keys are preserved. Base weights remain immutable.
The RTX is reserved exclusively for this process; there are no network/offload
calls, inference services or model-supplied host commands.

## Wire protocol

`common.POLICY` is the frozen question-answer system policy.
`common.system(scope)` appends the explicit active registered project scope.
Its SHA256 is
`c22a3284bc95e0337e3027196cb7e8c72b499a60939c3c6c982b086310dfcfc4`.

```json
{"tool":"docs","args":{"query":"a search question"}}
```

The model generates the complete JSON action and query freely, using greedy
decoding. It may copy the user's phrasing. No grammar constraint, host-filled
query or injected docs action is used in measured episodes. The host executes
`FactLibrary(scope).lookup(args)`, then passes the actual receipt through the
existing `observation_content` serializer as a tool message.

```json
{"tool":"final","args":{"answer":"short verified value","confidence":"high","status":"complete"}}
```

Missing/ambiguous evidence is taught as `answer: "unknown"`, confidence `low`,
status `blocked`. Explicitly supplied answers have separate no-lookup controls.
The QA runtime permits only docs/final; other actions receive rejection receipts.
There is no answer fallback. Coding guards retain the original full coding
system policy and actual read/test histories.

The docs bridge uses the frozen scope-local lexical rule and current validated
records from the unchanged persistent-memory core. On lexical abstention it
returns a real host abstention; it never falls back to a looser match. Accepted
queries are canonically projected by the host search implementation, then go
through the actual source-bound library. This host search step is explicit in
receipt metadata and provides no model-generated-query credit by itself.

## Data and preregistered settings

`data/manifest.json`, `DATA-AUDIT.json`, `EXPERIMENT-FROZEN.json` and
`EXPERIMENT-RETRY1.json` bind source files, policy, code and initial weights.

The1,120 supervised rows cover208 distinct training fact identities, actual
lookup and answer stages, missing-information and direct-answer examples, and
192 distinct approved coding replay families. Project settings are explicitly
synthetic benign values varied across24 training projects. The16 training Python
expressions were independently executed in pinned CPython/WASI. They are
separately tagged from settings, not discoveries about a production project.

Development and final each contain20 cases:14 new fact identities, four absent
queries and two direct-answer controls. They use separate project scopes,
settings-field questions, Python expression families and values. The trainer
does not open final labels until its development-only checkpoint choice is
written. All train/dev/final question texts and fact identities are disjoint.
The192 coding replay families are disjoint from the eight additional repair
checks. Replay comes from the existing approved NVIDIA OpenCodeInstruct
derivative, CC-BY-4.0, revision
`8f3ba5bafe4d6e8db46082cf7ae6741bc370604d`; source hashes and attribution are
recorded in `DATA-AUDIT.json`.

Two settings were fixed before results: A512updates, LR8e-5,30% coding sampling;
B1024updates, LR4e-5,40% coding sampling. Both independently start from the same
selected round08 parent. Other samples cover docs, answers, abstention and direct
answers with fixed35:35:20:10 proportions. A batch has at most four rows and3,072
padded tokens. No data or hyperparameter changes use development outcomes.

## Coding and admission checks

Each setting is checked on four frozen executable repairs, eight additional
provider-dev source repairs, four already-correct controls, sixteen anchor
teacher targets and the frozen repair teacher targets. The coding gate requires
no loss of functional repairs or working-control preservation/completion, and
no more than0.20 mean target-NLL drift. Additional held-out repairs scored0/8
even on the baseline; this check does not establish general coding proficiency.

The candidate must improve development grounded accuracy without adding false
answers on absent cases or losing researched abstentions. Among eligible
candidates, the fixed choice uses grounded development count, absent false
answers, direct-answer lookup avoidance, then the earlier setting. Only after
`SELECTION.json` is saved are baseline and selected weights tested on final.
Actual fact hits require a matching current source receipt and exact short
answer. A model final unsupported by a matching docs call receives no grounded
credit. Promotion remains pending independent review and current-source checks.

The first GPU attempt completed the baseline and then failed before any optimizer
step: inference-mode rotary-cache tensors could not participate in backward.
The single bounded retry uses `no_grad` for evaluation, preserving ordinary cache
tensors. It reuses the exact immutable baseline receipts with unchanged weights,
data and policy. Another infrastructure failure would stop the trial.

## Run artifacts and audit

Measured artifacts are under `runs-retry1/`; the original zero-update baseline
attempt remains under `runs/`. Each setting has a complete compatible
`repair-adapter.safetensors` plus `training.json`. These are research artifacts
until the gate and independent review pass. Nothing in this lane changes the
serving model or exports GGUF automatically.

```powershell
$python = 'C:/Users/Nathan/Desktop/astra_construct0/.venv-cuda/Scripts/python.exe'
& $python -B orrery-round10/learning/score.py --run orrery-round10/learning/runs-retry1
```

The CPU audit reparses actual raw actions, repeats current docs lookups, reapplies
literal model edits and runs all applicable assertions in pinned WASI. It binds
GPU NLL measurements without claiming to recompute logits on CPU. Independent
review must assess the source, receipts, final results and limitations before
any activation or GGUF export.

## Separate project-question specialist

After A's development result and before B's development/final results, root
recorded `../SPECIALIST-PROTOCOL.md`. It leaves every general coding threshold
unchanged and defines a separate caller-selected project-question mode. Both
candidates lost one frozen repair pass, so the general selection remains the
original round08 adapter. The additional held-out repairs stayed0/8 and working
controls stayed4/4. These regressions are retained in the reports.

Under that separate exploratory specialist protocol, B's development score is
14/14 grounded answers,4/4 researched abstentions without false answers and2/2
direct answers without lookup; A scored12/14,4/4,2/2. B is selected from these
development scores. `SPECIALIST-PRECHOICE.json` records the choice before its
candidate final evaluation. `specialist_eval.py` then measures only that chosen
adapter once on the same frozen final, using the identical unconstrained actor
and actual source bridge. It changes no weights and cannot promote the general
coding model. A qualifying result still requires independent scoring plus the
three predeclared live portable-client checks, including changed and missing
source facts. There is no automatic prompt router.

A later separate inference-only client-protocol diagnostic under `compatibility/`
froze18 new questions and compared strict dispatch with stripping only valid
extra confidence/status metadata. Grounded answers improved4/12→7/12; four
missing facts were researched/declined in both arms, while new direct-answer
literals failed0/2 in both. All18 first actions were identical, queries were
unchanged, and no answer fallback or training occurred. This is a limited
incremental protocol effect on a new diagnostic, not retroactive credit or
general/specialist promotion. Its rule, source bindings, paired raw actions and
CPU audit are recorded separately.
