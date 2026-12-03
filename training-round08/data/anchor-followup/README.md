# One anchor-representation confirmation probe

`public.json` is the frozen public JSON array: 24 repairs and four already-correct controls. Each row has `id`, `family`, `kind`, `path`, buggy/correct `source`, neutral `request`, exactly the first original provider test, and real read/test `messages`. Source and histories use canonical LF. The maximum prefix is 1,393 tokens, leaving the fixed 160-token generation budget within 2,048. No reference or extra assertions are in this file.

`private.jsonl` and `verification.json` stay on the CPU scoring host, away from fitting and model inputs. References passed all original provider assertions. Every repair failed its fixed first provider assertion; controls passed it. Extra assertions are the remaining original checks. These source-provider checks share the source generation process and do not establish independent mathematical correctness.

The seed, static eligibility and selection order were committed in `PREDECLARED.json`; the 28 exact identities/roles were written to `SELECTED.json` before execution. No selected identity was replaced. All identities and normalized compact-reference families are disjoint from the complete original Round08 train500/dev40 superset, including selection dev and the earlier in-domain supplement. Mutation choice used executed first-test failure only, without model predictions, candidate coverage or inverse-anchor ambiguity. No fallback wrong-return constants were needed. The final cohort has 13 ordinary local fault types.

The parent subsequently specified matched short/line adapters fitted on 497 prior training functions plus identical controls for 512 updates each, with the original start model as third arm. That training-plan refinement does not change this cohort or its stricter exclusion of all 500 original training identities. The probe never enters training or model selection. Stop after this one predeclared held-out probe.

## Three-arm CPU grading

Run the three model invocations separately from `public.json`, then use the existing training Python environment:

```powershell
python training-round08/data/anchor-followup/grade.py --arm start=START.jsonl --arm short=SHORT.jsonl --arm line=LINE.jsonl --out NEW_ANCHOR_REPORT.json
```

Exactly these three arms and all 28 IDs are required. The grader evaluates up to four existing proposals per case, executes literal edits through `WorkspaceTools`, and runs Python only in the pinned WASI guest. Model shell/read/test requests are never executed as repairs. Public choices (first passing valid proposal within K1/K4, else greedy) are durably written before private assertions load. Model weights are never loaded or rescored.

The report separates repairs24 and controls4. It records first-action parsing/actionability, requested/groundable edits, valid finishes, native and overlap-aware anchor matches, changes, noops, K1/K4 protocol/test passes, and source-behavior passes. Damage means an already-correct control was changed and then fails an assertion. A malformed response that preserves a working file is a format failure, not file damage. Unnecessary passing control edits are reported separately. Invalid or ungroundable responses remain in every denominator.

`GRADER-TESTED.json` is synthetic plumbing evidence only, not model performance. The fixed cohort was exercised with known oracle edits/finishes and deliberately missing anchors, proving rejection and K1/K4 selection, separate repair/control counts, no false control damage, and deferred private loading.
