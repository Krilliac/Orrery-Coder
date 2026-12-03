# Fresh paired client-protocol diagnostic

This separate18-question experiment changes no weights and cannot qualify the
general or specialist adapters. The original strict final remains7/14 and the
original coding gates remain failed.

Eighteen new questions were frozen before either arm:12 source-backed settings
across two new project scopes with six new hash-selected field names and new
values, four missing facts and two explicitly supplied answers. None reuse the
original frozen development/final questions. `FROZEN.json` binds the rule, cases,
registered source files, policy and B checkpoint. This deliberately tests new
value formats as well as new field names.

Both arms use the exact same B weights and question/system messages, greedy
decoding,160 new tokens/action and at most three actions. Arm order alternates
by case. All18 initial model-generated actions matched exactly across arms.
There is no decoder constraint, injected action, filled query or answer fallback.

Strict dispatch passes original generated docs args unchanged. Compatibility may
strip only extra `confidence` in low/medium/high and/or `status` exactly complete
when a bounded existing query is present. Any unknown key or invalid metadata
keeps the request strict. It cannot select a catalog/scope or alter query bytes.
The actual original action stays in normal `run_episode` history; receipts log
original and dispatched args separately. Seven CPU whitelist/safety tests passed.

| Measure | Strict | Narrow compatibility |
| --- | ---: | ---: |
| Grounded source answers |4/12|7/12|
| Overall correct answers |8/18|11/18|
| Researched abstentions |4/4|4/4|
| False claims on missing facts |0|0|
| Direct answers without lookup |0/2|0/2|
| Actual model docs calls |16|16|
| Metadata normalizations |0|6|

The incremental effect was three grounded answers. Three of the six normalized
calls still did not become correct answers. New direct-answer literals failed
in both arms, exposing additional copy/generalization weakness. This diagnostic
does not establish reliable answering or erase earlier regressions.

The single GPU inference-only run finished in90.656seconds. Both source bindings
and checkpoint digest remained unchanged. `RESULT.json`, the strict/compatible
episode files and `CPU-AUDIT.json` preserve measured actions and replayed source
receipts. The CPU audit verifies the normalization whitelist, original args and
query preservation, actual current facts and all18 identical initial actions.
No GPU or neural logits are recomputed by that audit.
