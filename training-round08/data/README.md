# Round08 frozen data and CPU diagnostics

Use **`fit-v1`** for primary model fitting and checkpoint selection. Its native files are `train.jsonl` (500 compact edit targets) and `dev.jsonl` (16 selection-dev targets). The ranker uses `ranker-train.jsonl` (498 groups) and `ranker-dev-all.jsonl` (all 16 selection-dev groups, including five groups with no correct proposal). Pairwise loss uses the 11 opposite-label eligible groups; unconditional top1 keeps the full denominator. Exact SHA256 values are in `fit-v1/manifest.json`.

Do not fit against the older root `dev.jsonl` or `v1/*dev*` files: they contain the original 40-case development superset and are retained only as immutable derivation/audit inputs. `SPLIT.json` reserved 24 provider-dev source families before primary fitting, using the lowest SHA256 values of a fixed salt plus normalized reference family. No candidate-coverage adjustment was made. The remaining 16 families form selection dev. Train, selection dev and supplementary test source identities/families are disjoint.

The original 540 verified functions span 15 local fault types. Of these, 448 training functions and 17 original-dev functions were newly repair-mined relative to Round07. All come from the already approved screened source corpus; historical raw-code training/development exposure is retained in provenance, and abstract semantic novelty is not claimed. Native answers contain one short unique literal edit, at most 135 response tokens. All 540 repairs reconstruct the already checked reference exactly. Every ranking candidate was tested in capability-limited CPython/WASI on public and extra source-provider assertions; resource-limit candidates are excluded from training labels. An independent audit checked all patch/token/split/layout contracts and replayed 48 stratified ranker groups (544 candidates).

The fixed source-only proposer is `../proposals.py`, SHA256 `db98102fa7aa5d4b6703373f936fb186cb92ef947812225221121e9da02ccfa7`. It takes only supplied source and K, defaults to at most 12 candidates, includes unchanged at a hash-distributed position, and has no task/test/reference or fixture lookup interface. The training set permits explicit reference insertion only on training groups when the generic pool has no correct candidate. Development and supplementary test pools have no insertion. Ranker features must contain only request, buggy source, public tests and candidate source; labels, origin/kind/order/provenance, extra checks and references are excluded.

`controls-train.jsonl` is the single approved, separate 50-family TRAIN-only working-source addition. It adds 50 unchanged-positive, 41 changed-positive and 463 changed-negative candidates, all freshly WASI-checked. Its request and public tests exactly match each corresponding buggy-source TRAIN case, so there is no control-preamble cue. No dev/test source or sealed primary split changed. Root/Node owns the immutable combined ranker fit file and its intake decision.

## Supplementary public inputs and private labels

`indomain-input.json` contains 24 fixed public source-only proposal groups. Its 259 actual candidates cover 11 cases; 13 cases have no correct proposal and stay in every denominator. `indomain-outcomes.json` contains CPU-only source-provider assertion outcomes and must not be sent to fitting or checkpoint selection. This is a supplementary diagnostic after both primary model choices freeze. It is separate from the independently authored mixed final suite.

`indomain-native-public.json` is a bare JSON array of the same 24 cases with their existing verified read/failing-test histories. It contains no response, reference or extra assertions. Main may generate exactly the two requested arms (start and weighted-1024) from it after primary selection locks. The histories use the normal Round06 native tool contract.

## CPU grading

Use the existing training Python environment with `tokenizers`, `jinja2` and the pinned local WASI runtime. No model is loaded or rescored by these commands.

```powershell
python training-round08/data/grade_indomain.py ranker --scores lexical=LEXICAL.jsonl --scores xt=XT.jsonl --receipt xt=XT-RECEIPT.json --out NEW-RANK-REPORT.json
python training-round08/data/grade_indomain.py native --start START.jsonl --weighted WEIGHTED.jsonl --out NEW-NATIVE-REPORT.json
```

A ranker score row is `{id, input_sha256, source_sha256: [candidate-source hashes in frozen input order], scores: [finite values]}`. `input_sha256` is the full public input file hash. Existing `order` and `serialized_sha256` fields are accepted; order must match descending scores with original-index ties. Optional receipts bind input/head/output hashes. Source/index/input digests are checked; token-serialization hashes are recorded rather than independently re-encoded.

The ranker grader reports top1, first public-pass selection within top2/top4 (else top-ranked fallback), fixed input/hash-order baselines, oracle coverage and public false accepts, across all 24 groups. Extra assertions never choose candidates.

The native grader requires the same 24 IDs in both existing candidate JSONLs and considers up to four proposals per case. It applies literal edits through `WorkspaceTools` and executes public checks only in WASI. It writes a durable `.selection.json` before opening the original extra assertions, then evaluates both arms and paired improvements/harms for K1/K2/K4. Invalid JSON, non-edit proposals and unchanged failures remain in the denominator. It never executes model shell commands or host Python examples. Candidate prompt-token hashes are verified when present.

`GRADER-TESTED.json` records synthetic-only plumbing checks, not model performance: digest mismatch rejection, full-denominator/oracle handling, actual workspace edit replay, two-arm parity and public selection before extra loading.
