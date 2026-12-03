# Round11 strict neural quality trial

The own-dev-selected adapter is A, an experimental initialization for further
training. The strict coding goal is unmet. Historical QA improved to14/14
source-grounded answers, while historical repairs remained2/4 and independent
fresh repairs scored0/4. This lane activated no model.

| Selected A, strict unconstrained actor | Own dev | Historical regression | Independent fresh |
| --- | ---: | ---: | ---: |
| Source-grounded facts |9/14|14/14|12/14|
| Researched abstentions |4/4|4/4|4/4|
| Direct answers without lookup |4/4|2/2|0/2|
| Functional repairs |1/10|2/4|0/4|
| Working sources preserved/completed |4/4|4/4|4/4|

Eight additional harder historical repairs stayed0/8. Own-dev source and
literal-edit CPU/WASI replays bind the development receipts. The independent
reviewer reproduced every fresh score through raw-action parsing, current-source
lookups, literal edit application and actual WASI execution; its audit passed
while reproducing the quality failures above. Current source hashes are
checked; there is no host query filling, schema normalization, answer fallback
or constrained decoder. The historical and fresh QA traces contain18 and19
actual model-generated docs calls respectively, with no extra docs keys in
either set. The earlier metadata-contamination error is absent on these two
sets, but the separate own-dev results and fresh direct-copy failures limit any
generality claim.

Two gradient settings completed2,048updates each. C was a third composed setting,
not another training run. Its0.1880977% discarded effective-matrix Frobenius
energy did not preserve behavioral quality: own-dev repairs were0/10 and working
completion0/4, so it was ineligible. Small matrix approximation error is not a
functional guarantee.

This lane trains ordinary538M q/v/o/down rank8 adapters, preserving the original
80 projection names and shapes. The base and initial round08/round10B adapters
remain immutable. Main RTX ownership is exclusive during this bounded wave;
there are no cloud calls, offloads, parser relaxations or automatic activations.

## Data

The immutable admitted input is `admitted/train.jsonl`,3,751 native supervised
tool rows with `messages` and `response`. It includes1,305 strict docs targets,
1,177 evidence answers,128 abstentions,192 varied direct answers,865 genuine
Python repair targets and84 already-working source controls. Those949 coding
cases cover868 distinct original source functions. Their original and repaired
behavior was replayed against the supplied public/private training assertions
in pinned CPython/WASI. Provider spec correctness is not independently proven.

There are24 coding fault categories and89 nested-loop cases, including
comparison, slice-endpoint and constant mutations. `CODE-COVERAGE.json` records
actual counts. The code derives from the previously approved NVIDIA
OpenCodeInstruct corpus, CC-BY-4.0, revision
`8f3ba5bafe4d6e8db46082cf7ae6741bc370604d`; per-row provenance is preserved.

QA settings are explicitly synthetic, with hundreds of field names and varied
integers, negatives, floats, booleans, lists, objects and unrelated literal text
formats. Separate real Python API facts were executed in WASI. The same frozen
round10 QA policy and strict docs(query-only)/final schemas apply. New training
histories include actual rejection receipts for unrelated training queries with
extra metadata, followed by the correct pure-query retry and real source result.
No old guard or final patches/answers supply those examples.

Prior guard domains and the independent reviewer's reserved repair domains are
screened out. A second immutable admission view conservatively removes
dict-from-iterable/comprehension/pair-mapping cases. The independent reviewer
audited metadata: zero train/dev family intersections, zero exact reserved
function names and zero fresh-final QA field overlap. Common language primitives
may recur; this is no pretraining-novelty claim.

`data/` is the preliminary source-preserving build. `admitted/` is the only
training intake. Its manifest binds files and source digests. Own selection dev
contains22 QA cases and14 code cases (ten repairs, four controls), with separate
scopes and positive field vocabulary. Missing-fact training queries can ask
about field names absent from their active scope, so factual identity is always
scope+question+source. `dev-sft.jsonl` is selection/confirmation only and must
never enter training.

## Three fixed settings and loss

A starts from round10B and trains2,048updates at2e-5 with50% coding sampling.
B starts from round08 and trains2,048updates at2e-5 with85% coding sampling.
Within QA, sampling weights are docs55, answer25, abstention10, direct10;
within code, repairs85 and working controls15. Each batch has at most four
rows and3,072 padded tokens. Labels are never truncated.

Repair replacement-value tokens receive1.5x weight; actual changed-token regions
receive5x. Evidence/direct answer literals receive2x. This targets changed code
and exact source-value copying rather than letting long repeated anchors dominate
loss. Other tokens and both stop tokens retain weight1.

C has no new training. It targets the effective low-rank matrix
`A + 0.5 * (B - round08)` per projection. Concatenated rank24 factors undergo QR,
then a small-core SVD gives the best Frobenius rank8 approximation without dense
weight matrices or factor-gauge averaging. Discarded energy is recorded per
projection and globally. Two CPU numerical tests passed against dense SVD and
equivalent factor gauges.

Selection uses only the frozen own QA/provider-dev set, first preserving working
controls, then maximizing the minimum QA/coding success fraction, then aggregate
success and the earlier candidate. The historical guard/regression and independent
fresh final are evaluated only after `SELECTION.json` is written. No final-based
candidate switches or additional settings are allowed.

The first GPU attempt stopped before any optimizer update because the native
collator can omit optional `attention_mask`. The single retry uses `.get`, as
the repository helper does, and reuses the exact unchanged baseline receipts.
The wave stops on another infrastructure failure. All evaluation uses `no_grad`,
avoiding the earlier inference-mode rotary-cache failure.

## Evaluation integration

`regression.py` exports `evaluate(actor, new_out, identity=None)` without loading
a model. Supply `actor(messages)->raw action`, allowing up to240 generated
tokens and preserving strict tool schemas. It measures the historical14 facts,
four researched abstentions, two direct controls, four frozen repairs, four
already-correct source controls and eight harder diagnostic repairs. The latter
are not used for selection. No model commands execute on the host; repair code
and assertions run only in pinned WASI.

The independent reviewer owns `../evaluation/evaluate.py` and fresh20 QA plus
eight code/control cases. Import it by a unique spec name after selection; its
assets are bound independently to avoid module-name collisions. This lane does
not inspect fresh final case files before selecting weights.

`PROTOCOL-FROZEN.json`, `RETRY1-PROVENANCE.json`, admitted manifests, numerical
tests and run receipts preserve exact inputs and implementation choices. A
successful training loss is not a release claim. Qualification and any serving
or growth composition remain with the controller after independent scoring.
