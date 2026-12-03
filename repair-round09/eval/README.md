# R09 localized and structural behavioral evaluation

The frozen hand-authored splits contain14development repairs plus4working controls,and22different final repair families plus4controls. They span text/state parsing,containers,graphs,numerical algorithms,recursive structures and multi-statement insertion/deletion/reordering. Every sealed hard case remains in the denominator. Named families and close domains were reserved with the data lane;this does not prove impossible broad semantic novelty against every historical training input.

Protocol SHA256 `a04eae1426fa40ff3f7d5a06ee91c5835ab29f9c87dedfb287a239e9a15ae3af`. DEV prepared-public SHA256 `75768e08b3e2b66a8dcac6a3ec7a26501023329556f144bc1b0b86aedd236a08`. Final prepared-public is sealed separately and stays gated. Both splits have actual CPython WASI proofs:broken originals fail visible checks,references pass visible+independent extra assertions,working sources pass all checks,and canonicalLFread histories reconstruct references through exact literal WorkspaceTools edits. No teacher target line,take/put,reference or hidden fields appear in model inputs. Public runtime diagnostics remain actual observed evidence.

All policies use the same accepted literal-edit/final interface after deterministic source-grounded line-address conversion. Candidate JSONL is `{id,candidates:[{text,tokens,...},...]}` with1..4proposals;all preregistered policy comparisons require greedy+3samples. No true location is used at inference. Learned/static line rankings share original1-based lines plus EOF N+1. On functions with fewer than4legal positions,use every position before cycling to fill the four-proposal budget and log actual distinct locations. `static_locator.py` uses only source AST site classes and request-term overlap,with zero execution probes and stable lower-line ties.

```powershell
python repair-round09/eval/static_locator.py --input repair-round09/eval/dev/prepared-public.json --out repair-round09/eval/LOCATIONS.jsonl
python repair-round09/eval/score.py select --public repair-round09/eval/dev/prepared-public.json --input CANDIDATES.jsonl --label ref08 --out repair-round09/eval/SCORES
python repair-round09/eval/score.py grade --private repair-round09/eval/dev/private.json --out repair-round09/eval/SCORES
```

`select` never opens private assertions. It materializes only allowed-file edits in temporary workspaces,tests candidate sources publicly in supplied order,chooses first valid visible pass else the first proposal,and durably saves choices/hashes. Invalid/noop proposals remain in denominators. Hidden tests are loaded only in `grade`;the post-hoc oracle checks all supplied proposals without changing choices. Raw greedy and public-selected K4 report all-check passes,tool validity,changes/noops,working-source damage,exact family/task denominators,oracle coverage,unsolved cases,false visible accepts and actual paid public guest calls. Repeated sources share a public cache. Candidate code runs only in resource-bounded CPython WASI,never on the host;no GPU or user-filesystem access.

The reference is R08 line-anchor adapter `4bf0a6efe9880401d3958306efb839a88c6256c60f65de23f1832dd9d08f9d4a`. Frozen dev labels are `ref08`,`joint384`,`xt384`,`joint1152`,`xt1152`. Guard raw greedy working damage<=ref08;rank actual all-behavior public-selected K4repair passes,then greedy passes,then ref08/earlier checkpoint. Held-out selection feedback never enters fitting. Final is the fixed `ref08` versus `xt1152` contrast even if another dev policy wins. Optional `static1152` is diagnostic only.

```powershell
python repair-round09/eval/score.py choose --score ref08=REF_DIR --score joint384=J384_DIR --score xt384=X384_DIR --score joint1152=J1152_DIR --score xt1152=X1152_DIR
python repair-round09/eval/score.py export-final --out repair-round09/eval/final-export.json
```

Final candidate hashes lock on first selection. Freeze **both** ref08 and xt1152 final selections before grading either:the grader enforces this. Each registered final policy is graded once with an exclusive consumption marker before hidden loading. Final results never alter model selection or training. Preserve incomplete markers/evidence for the integration owner rather than changing inputs.

The same scorer handles supplied public/private arrays. Public fields are whitelisted by contract and reject target/reference/localization metadata;safe relative case paths are validated. If a split has no `seal.json`,pass the separately supplied `--private-sha256` to select. `grade --private FILE` verifies that hash before using `hidden` or `extra_tests`. For merged teacher authoring rows or existing public/private files,use the preparation utility:

```powershell
python repair-round09/eval/prepare_external.py --cases AUTHORING.json --benchmark-label source-disjoint-provider --out repair-round09/eval/PROVIDER
python repair-round09/eval/prepare_external.py --public OLD_PUBLIC.json --private OLD_PRIVATE.json --benchmark-label previously-used-R08 --out repair-round09/eval/OLD_DIAGNOSTIC
```

Preparation strips teacher fields,recreates real public tool histories,and validates every supplied reference/public/extra assertion with WASI without dropping failures. A failure stops the preparation. This consistency proof does not turn provider-authored assertions into an independently authored oracle or establish source novelty. Label prior R08/R06 and anchor diagnostics as previously used. Primary model selection accepts only the exact hand-authored DEV seal.

`selftest-verification.json` uses synthetic golden actions in a separate benchmark clone. It verifies damage guarding,earlier-checkpoint ties,a fixed final contrast despite a different dev winner,both final inputs frozen before hidden use,once-only grading,and rejection of teacher/path fields. These are plumbing checks,not model performance. The actual final evaluation remains unconsumed after QA.
