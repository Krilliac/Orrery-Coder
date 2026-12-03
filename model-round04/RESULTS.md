# Orrery 538M workspace-repair results

The round tested whether explicitly training on complete file edits, retests and final actions helps a dense 537,997,312-parameter Orrery repair small Python workspaces. The base is the prior instruction-tuned 538M checkpoint. Both candidates used the existing tool and inference code.

## Unassisted workspaces

Each model generated its own actions. The host exposed the same tools, limited each episode to twelve actions, and ran hidden behavior checks in CPython WASI. The checkpoint was chosen on the eight older development tasks before opening the new confirmation suite.

| Development checkpoint | Completed / 8 | Changed source | Changed source with passing verification |
|---|---:|---:|---:|
| parent | 0 | 0 | 0 |
| repair | 0 | 0 | 0 |
| new-clean | 0 | 0 | 0 |

The selected training stage was **new-clean**.

| Confirmation set | Parent | Candidate |
|---|---:|---:|
| All new workspaces | 0/10 | 0/10 |
| Exclude any full-function fingerprint match | 0/6 | 0/6 |
| Exclude substantive full-function matches | 0/8 | 0/8 |

The matched 24-task MBPP development regression check went from **2/24** to **0/24**.

## Edits with a supplied debugging history

This separate development probe supplies the earlier inspection and failing-test turns. It then asks each model to generate the next action from scratch. The 37 mutation trajectories were held out, although many underlying source problems appeared in predecessor training. Generated edits were applied and scored against the provider checks.

| Result / 37 | Parent | Candidate |
|---|---:|---:|
| Valid tool JSON | 35 | 37 |
| Proposed an edit | 35 | 37 |
| Actually changed source | 11 | 17 |
| Matched reference implementation | 4 | 13 |
| Passed all provider checks | 5 | 14 |

## Training and provenance

The earlier 768-token configuration could retain only 198 of 902 replay edit targets and 28 of 893 final actions. This run used the native runtime prompt, a 2,048-token training context, and the actual 192-token action-generation allowance.

The warm-up used 3,112 training examples. The corrected second stage used 4,562 training and 474 validation examples. Its new material included 120 original training workspaces and 360 training-only natural-function mutations after overlap filtering. Each admitted repair failed before editing and passed afterward. NVIDIA OpenCodeInstruct provided the natural functions and tests under CC BY 4.0. [NVIDIA dataset](https://huggingface.co/datasets/nvidia/OpenCodeInstruct)

| Stage | Updates | Input tokens | Assistant tokens | Peak GPU GiB | Initial / final validation CE |
|---|---:|---:|---:|---:|
| repair | 360 | 1,832,606 | 214,454 | 12.71 | 0.3520 / 0.3474 |
| new-clean | 1,100 | 5,275,191 | 474,715 | 12.71 | 0.3279 / 0.0955 |

An initial second-stage attempt was stopped after an audit found three shared upstream problem identities across its splits. The corrected run restarted from the warm-up checkpoint. Its training and validation sets share zero tracked source identities, normalized requests or conversation prefixes. One nested helper occurs in different replay problems. Four of ten confirmation tasks contain a function fingerprint also seen in predecessor training; the six-task row excludes all four.

The decision required at least two additional passes on the ten workspaces, at least one additional pass on the stricter subset, and a function score at least as high as the parent.

The candidate stayed experimental because it fell short of the tool-release threshold.

## Matched tool-history control

Both frozen models were scored on the same 37 mutation tasks. Within each model, the same batch-one actor received either the user request alone or the recorded read and failing-test history. Hidden provider assertions were used only for grading. This diagnostic was added after selection.

| All provider checks pass | Parent | Candidate |
|---|---:|---:|
| Read and failing test supplied | 5/37 | 14/37 |
| Model gathers evidence | 3/37 | 15/37 |
| Model also verifies and declares completion | 3/37 | 15/37 |

## Filename diagnosis

After checkpoint selection, the candidate requested nine edits across the ten fresh workspaces. Every edit targeted the undeclared filename `solution.py`, and the runtime rejected all nine. That filename is shared by the 400 mutation trajectories. The parent proposed zero edits on this suite.

In a separate post-selection control, only the declared filename and corresponding read path changed on the 37 mutation cases. With the read and failing-test history supplied, the parent passed 5/37 and the candidate passed 11/37, compared with 5/37 and 14/37 under the original filename. The candidate selected the correct renamed destination on 35/37 cases and used the old filename on 0. It could use a new path given a clear, short history. Identifying and retaining the right file in unfamiliar workspaces remains an open problem.
