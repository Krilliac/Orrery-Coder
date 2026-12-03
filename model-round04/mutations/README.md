# Verified natural-function repair trajectories

This corpus contains 400 distinct standalone Python function families from the existing OpenCodeInstruct **training** source. It contains 363 training and 37 validation functions, with five native tool-action targets per function. Every full trajectory fits the 2,048-token training context. The longest training row is 1,488 tokens and the longest validation row is 1,378 tokens.

The tutor reads the mutated source, runs its visible assertions, replaces one exact source fragment, runs the same assertions again, and returns a grounded completion. The source, test and edit observations are actual `WorkspaceTools` receipts. Candidate Python runs only through the pinned CPython WASI judge.

The original compact function passes every supplied provider assertion. A single AST comparison, arithmetic, integer/Boolean constant or conditional mutation fails at least one short visible assertion. The repaired workspace passes both selected visible assertions. This verifies agreement with provider tests. It does not independently establish their completeness or correctness.

`train.jsonl` and `validation.jsonl` contain `messages`, `response`, `target_format="tool"` and `source`. The messages use the runtime `TOOL_SYSTEM`. Each source object records the original repository, pinned revision, source row identity/hash, source receipt hash, license, mutation episode, action and stage. `qa.jsonl` retains complete host verification receipts, actual workspace actions/observations and source hashes. Its content is evidence rather than training input.

The split uses identifier- and constant-normalized function AST fingerprints, with no family shared across the two outputs. Validation measures withheld mutation trajectories from an already used upstream training source. The original functions may already have appeared in earlier model training. These rows are unsuitable as a new blind benchmark.

The upstream source is NVIDIA OpenCodeInstruct, pinned revision `8f3ba5bafe4d6e8db46082cf7ae6741bc370604d`, under CC-BY-4.0. The source dataset's provider-generated tests are retained under their recorded source provenance. The mutation script reads only the previously verified local training JSONL and matching training receipts. No evaluation tasks or private project inputs were used.

`manifest.json` seals source/output files, builder hash, runtime provenance, mutation counts and duration. `schema-and-retention.json` records exact per-action row/token counts and group-disjointness checks. `build-r4.log` is the productive build log. Earlier attempts generated no admitted rows while the WASI fuel allowance and Windows LF file writes were corrected.

No GPU or Node1 work was performed. No source checkout or GitHub repository was edited.
