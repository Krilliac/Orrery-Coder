# Orrery compact repair and ranking results

The most useful change to the native model was **training it to identify an edit by the surrounding source line**. On a newly reserved set of 24 broken functions, the line-anchor adapter solved six after public-test selection. The starting adapter solved five. A matched adapter trained to use the shortest unique substring solved one. This is evidence for the line representation on this particular class of defects. The advantage over the starting model is one net repair.

The strongest ranking result came from the 512-weight CPU model. It solved nine of 24 separately reserved source-derived bugs with four candidate checks. Its executable command reproduced that result. On the hand-authored benchmark, most candidate pools lacked a working fix.

## Native training

The RTX 5070 Ti trained rank-eight updates to the existing 538M coding model. In the first comparison, both arms started at the same round-06 adapter and drew the same examples in the same order. The new training corpus included 500 verified functions with 15 defect types, together with screened replay and working-file controls. Each arm made 1,024 updates.

On 16 source-family validation functions, the 1,024-step model trained with ordinary cross-entropy reached changed-code token loss 3.58 and full-response loss 0.48. Putting half the objective on the changed code lowered the first measure to 2.54 but increased the second to 0.68. Neither method solved any of the 16 independent, hand-authored development bugs at the four-proposal budget. The starting adapter won the tie under the frozen rule. It solved 0/24 on the hand-authored final. The weighted candidate also regressed from three to zero repairs on a separate 24-function source-derived comparison and from one to zero on the previously scored round-06 suite.

Inspection of development responses showed that the trained model often proposed short literals with multiple possible matches. An execution-only diagnostic recovered applicable edits by trying individual occurrences. This produced more applicable edits on development and no additional correct repairs. [Diagnostic evidence](anchor-recovery/comparison.json)

## Training with line anchors

The follow-up kept 497 of the 500 original training functions. A case was excluded from both arms if either answer exceeded the token budget. Both arms used the same histories, training example IDs, order, initializer, optimizer and 512 updates. One targeted the shortest unique literal edit. The other used complete source lines and extended context as necessary for uniqueness. The mean target length increased from 47.6 to 80.3 tokens, including the two stop tokens.

The follow-up confirmation used 24 additional source functions and four working controls. Function identities and reference AST families were distinct from the earlier round-08 training, validation and diagnostic sets. The case list was fixed before its programs were executed. A repair counted only when a valid action produced code that passed the public and extra assertions.

| Model | First edit applied at its requested location /24 | First response actually changed source /24 | First-response repairs /24 | Repairs with four proposals /24 | Working files damaged /4 |
|---|---:|---:|---:|---:|---:|
| Starting adapter | 21 | 10 | 3 | 5 | 0 |
| Short-anchor adapter | 2 | 0 | 0 | 1 | 0 |
| Line-anchor adapter | **22** | **12** | **4** | **6** | **0** |

Relative to the start, the line adapter gained two fixes and lost one at both budgets. Relative to the matched short adapter it gained five fixes at four proposals and lost none. The source families were reserved. The functions and assertions came from the same provider distribution, and many underlying algorithms may have appeared in earlier raw-code training. A broader hand-authored evaluation of the line adapter is still needed before changing the general default. [Matched data and model fingerprints](anchor-confirmation/frozen.json) · [Verified behavioral scores](anchor-confirmation/verified-results.json) · [Line-anchor weights](rtx/anchor-pair/line/trained/ordinary-512/repair-adapter.safetensors)

## Ranking the same proposed fixes

Node1's RX 9060 XT trained a 399,617-parameter scoring head on frozen Orrery features. A 512-weight lexical model learned from the same 548 training groups on the CPU. Both used broken-source pairs and examples where the source already worked. Neither received correctness labels or execution outcomes as scoring inputs. The final rankings were fixed before private grading.

| Ranking on 24 reserved source-derived repairs | First choice passes all checks | Up to two public checks | Up to four public checks |
|---|---:|---:|---:|
| Generator order | 2 | 4 | 7 |
| Source-hash order | 3 | 5 | 8 |
| Learned lexical ranker | **8** | **9** | **9** |
| Orrery neural ranker | 2 | 2 | 5 |

Only 11 of the 24 candidate pools contained any passing fix. The standalone CPU selector made 10 suggestions, nine of which passed the extra assertions, and abstained on 14 cases. It ran 66 candidate checks in addition to the initial source check per task. On the separate 24-bug hand-authored benchmark the model-generated pools contained zero correct fixes and the larger source-only pool contained one. No method selected that fix within four public checks. The hand-authored set and the two source-family probes answer different questions and should not be pooled into a headline accuracy. [Runnable CPU selector](README.md) · [End-to-end verification](selector-confirmation/verified.json) · [Complete ranking comparison](metrics/indomain-rankers.json)

The starting adapter remains the general default. The new line-anchor adapter and the CPU selector are available locally for small Python repairs. [Run summary](RESULTS.json) · [Frozen Radeon ranking head](ranker/frozen/seal.json)
