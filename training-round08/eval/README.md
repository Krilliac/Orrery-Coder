# Round08 mixed behavioral evaluation

The sealed split sizes are16development repairs plus4working controls, and24different final repair families plus4working controls. Fixtures are original benign API tasks across parsing,state,text,records,geometry,algebra and combinatorics. Named families and close domain terms were reserved with the training-data lane before corpus admission; earlier round06/07 named families are excluded. This does not establish impossible broad semantic novelty against every historical training function.

Both splits have real CPython WASI proofs: every broken original fails visible tests, every reference passes visible+external assertions, controls pass all checks, and actual canonical-LF tool reads/literal edits reconstruct the references. `dev/seal.json` and `final/seal.json` record immutable hashes/proofs. Public/Node inputs contain only broken or already-working sources,requests,visible checks and actual read/test histories; never corrected targets or private assertions. Candidate programs are never executed on the host.

Frozen protocol SHA256: `cb51da24c6c8fbbd8dd046b6b7cb68005f98204a4e5ffdb93034281d1ae31751`. Dev prepared-public JSON-array SHA256: `500d5343588950963d85cf5067b5f984435d46b976b91884a5f6fd76e08c7deb`. Static generator SHA256: `db98102fa7aa5d4b6703373f936fb186cb92ef947812225221121e9da02ccfa7`. Decode greedy+3samples,T.8,top_p.95,max160,seed90291+7*task_index. Preserve exact task order and receipts across candidate models.

Native candidate JSONL rows are `{id,candidates:[{text,tokens,...},...]}` with exactly four proposals. From the workspace:

```powershell
python training-round08/eval/score.py native --split dev --input CANDIDATES.jsonl --label start --out training-round08/eval/native-start
```

This freezes pools, selects with visible tests only, and then independently grades external assertions. Primary fields in `metrics.json` are `groups.neural4.repair.methods.native_public_K4.passes`, then `native_first.passes`. Raw control guard is `groups.neural4.working_control.methods.native_first.damage`; validity,changes,noops and exact denominators remain explicit. Raw native damage is never hidden by an original-source fallback.

To score learned rankers on the identical pool, separate freezing,scoring and grading:

```powershell
python training-round08/eval/score.py freeze --split dev --input CANDIDATES.jsonl --label start --out POOLDIR
python training-round08/eval/score.py select --pool-dir POOLDIR --scores RANKER.jsonl --ranker-label xt --out SCOREDIR
python training-round08/eval/score.py grade --out SCOREDIR
```

Omit `--input` to freeze generic-only pools. `ranker-input.json` is an array `{id,request,source,public_tests,candidates:[{index,source}]}`. Group IDs append `::neural4`, `::static4`, `::combined4`, or `::static12`. No validity labels,execution outcomes,references or hidden checks enter this export. Score JSONL is `{id,scores:[float...],order:[indices...]}`; descending scores,ties original index. `order` may be omitted. Score a subset by supplying only corresponding group IDs; missing learned rankings are not invented. XT and the cheap lexical/edit-prior control use separate score files/output directories on the exact same group file.

The primary pools are the same four neural proposals,the first four source-only proposals,and exactly[neural0,neural1,static0,static1]. Native/hash/learned rankings compare identical candidates within each pool; coverage changes between pools are reported separately. First-proposal metrics and public-selected K2/K4 are separate. `static12-addendum.json` predeclares the supplementary up-to12 cheap-proposal diagnostic under matched K1/K2/K4. Do not broaden aggregate final claims beyond these named pools. `select` saves durable choices before external tests are loaded. Each method sees only its prescribed public prefix and pays up to its capped budget; shared caches and post-hoc oracle grading are disclosed separately rather than treated as fresh end-to-end latency.

Development candidate labels in planned tiebreak order are `start`,`ce-256`,`weighted-256`,`ce-1024`,`weighted-1024`. Guard raw working damage<=start; rank actual all-behavior K4 repair passes,then native-first passes,then earlier label. Freeze selection with exactly five arguments:

```powershell
python training-round08/eval/score.py choose --score start=START_METRICDIR --score ce-256=CE256_DIR --score weighted-256=W256_DIR --score ce-1024=CE1024_DIR --score weighted-1024=W1024_DIR
python training-round08/eval/score.py export-final --out training-round08/eval/final-prompts-export.json
```

No final export/freeze/grade is allowed before `model-selection.json` exists and its dev evidence hashes still match. Only the starting and selected model labels enter final,plus an optional source-only static pool. Candidate hashes lock on first final freeze. Final grading is once per registered model×ranking control (`none`,`xt`,`lexical`),with an exclusive consumption marker before hidden tests open. Preserve any incomplete marker and involve the integration owner instead of changing inputs. If start wins,compare it once with itself; additional model diagnostics use older regression suites rather than the fresh final. Final outcomes never alter training or model selection. Parent and trained final candidates must use the same RTX and decoding settings; physical hardware receipts are owned by the generator.

Post-hoc coverage and prespecified ambiguous-ranking reporting:

```powershell
python training-round08/eval/report.py --score-dir SCOREDIR --out SCOREDIR/coverage.json --score-seconds MEASURED_RANKER_SECONDS
```

Report actual pool sizes,oracle coverage,unsolved cases,and separately measured score overhead. Ambiguous-ranking results require at least six final repair tasks in that pool with two public-pass candidates and mixed hidden outcomes; otherwise report insufficient denominator/unmeasured,including neutral results. `grammar-mix.json` documents compact/multiline corrections and structurally unreachable exact references under the pinned expression-only grammar. This does not rule out every equivalent alternative solution. `selftest-verification.json` uses synthetic reference actions only and never measures model quality or consumes final tests.
