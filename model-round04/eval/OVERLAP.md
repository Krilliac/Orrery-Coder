# Independent overlap audit

The audit covers the actual corrected round-04 mixture, its development split,
the foundation-03 supervised training mixture, and all ten sealed confirmation
fixtures. The files were read without modification and their SHA-256 hashes were
checked again after the scan.

The corrected mixture contains 4,562 training and 474 development rows. Their
normalized user requests, canonical full conversation prefixes, and available
upstream/source/fixture/episode identity keys have no exact cross-split matches.
The earlier mixture had three shared upstream identities touching five
development rows. Its first audit remains in `overlap-audit-original-mix.json`.

One literal full-function AST is shared between two replay chat rows in the
corrected train and development files. Inspection established that it is a
nested primality helper under different outer solutions. The helper has 88 AST
nodes and six statements, so it is counted as substantive by the declared size
rule. Identifier-erased matching additionally finds one substantive pattern and
one trivial pattern. Whole matching helper functions do not establish identical
questions or trajectories. The new curriculum's source splits have no matching
function fingerprints. The mutation splits have one substantive identifier-
erased function pattern in common while their source identities are disjoint.

The new development set contains 180 rows derived from 36 upstream identities
that were in foundation-03 training. Those validation trajectories assess the
latest adaptation but cannot establish novelty relative to the starting
checkpoint. The audit does not cover the complete earlier pretraining history.

## Confirmation comparison

No confirmation request, complete source file or complete named function
matches the corrected mixture. Identifier-erased function matching also finds
none there. One short edit fragment is shared. Short edit fragments can be
ordinary Python syntax and are reported independently from complete functions.

Foundation-03 training has one substantive corrected-reference function pattern
in common with the confirmation set after erasing identifier spelling while
preserving constants, operators, imported module names and attribute names.
Two other corrected-reference matches are trivial one-statement functions. Two
substantive broken-source patterns match, one of which belongs to the already
matched substantive reference task. Named literal AST equality and complete
source-text equality find no confirmation matches.

All ten original fixtures remain intact. `overlap-mask.json` records a
pre-scoring six-task view excluding every task whose broken or fixed complete
function matches current or predecessor training under either AST comparison.
A second view excludes only substantive matches and retains eight tasks.
Report these alongside the original ten-task outcome. The mask was frozen
before any model was scored on this suite.

```powershell
python model-round04/eval/score_strict.py --summary $modelRun/summary.json --out $newScoreReceipt
```

The scorer was checked with synthetic outcomes that put one success inside and
one outside the strict subset. Its expected totals were two of ten and one of
six. No model was loaded by that check.

Exact and identifier-erased AST comparisons cannot detect all paraphrases,
semantic equivalence, code translations or truncated source fragments. The
private match details stay in this evaluator directory and are excluded from
training inputs.

The corrected training file SHA-256 is
`7234a4ff613326e764f2a5ab46b361a84ce76473876f84680fa99c8da9d3f583`.
Its development SHA-256 is
`36679d4bf00b0a7c176636a4d5dab18bcc54af6695a72ad9894bd6c0ec71483c`.
The full audit is `overlap-audit.json`; the exact checks and limitations are
recorded there.
