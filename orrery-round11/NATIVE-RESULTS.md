# Dense 1B native evaluation

Orrery grew from 537,997,312 to 1,009,856,512 dense parameters. This checkpoint includes the quality-selected workstation adapter, the RX-trained feed-forward update and full-parameter Adafactor training. Node1 also completed a separate 256-step full-model continuation from the same initial tensors. A fixed 80/20 weight average tied the workstation on every development measure, so the workstation checkpoint was selected.

| Strict check | Historical regression | Independent fresh test |
| --- | ---: | ---: |
| Correct answer after model-generated source lookup | 14/14 | 13/14 |
| Missing fact investigated and reported unknown | 4/4 | 4/4 |
| Correct direct answer without lookup | 2/2 | 1/2 |
| Working repair from one native edit | 1/4 | 0/4 |
| Working controls preserved and completed | 4/4 | 4/4 |

The selected model passed 1/8 additional held-out repair diagnostics. Labels come from actual tool calls, source lookups and tests executed in WASI. The RTX training trajectory used 1,514,892 input tokens and 387,949 supervised tokens over 1,536 logical updates. A test-worker startup timeout required recovery from step 384. The terminal checkpoint includes its optimizer state. The additional rank-16 pass was deferred to preserve the round's verification window.

[Selected checkpoint configuration](full-training/step-1536/config.json) · [Exact model selection](FINAL-SELECTION.json) · [Full evaluation records](final-evaluation/RESULT.json)
