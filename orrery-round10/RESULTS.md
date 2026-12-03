# Orrery memory training and GGUF deployment

The [2.38 GB Windows kit](Orrery-538M-Sonder-kit.zip) includes the selected 538M coding checkpoint, an experimental project-question checkpoint, their F16 GGUFs, a portable memory store and a local Sonder launcher. Both models use the same dense base. The launcher defaults to the previous coding checkpoint. Python with NumPy, Sonder Inference and the pinned llama.cpp CPU DLL installation are runtime prerequisites. [Launch and restore commands](kit/README.md)

## What the weights learned

Two independent adapters started from the same coding checkpoint and trained for 512 and 1,024 updates on the workstation RTX. Training mixed tool calls, answers from evidence, missing information, direct answers and coding examples. The development and final questions used different projects, fields and Python expressions. In the strict evaluation the model generated its own tool name, query and final answer. The host executed the lookup and supplied its observation.

| Measured outcome | Selected coding checkpoint | Experimental memory checkpoint B |
| --- | ---: | ---: |
| Development facts answered after the correct lookup | 0/14 | 14/14 |
| Untouched final facts answered after the correct lookup | 0/14 | 7/14 |
| Missing final facts looked up and correctly reported unknown | 0/4 | 4/4 |
| Direct final answers supplied without a lookup | 0/2 | 2/2 |
| Frozen coding repairs passed | 3/4 | 2/4 |
| Additional held-out coding repairs passed | 0/8 | 0/8 |
| Working-code cases preserved and marked complete | 4/4 | 4/4 |

Candidate B answered 13 of 20 final questions overall. It missed the predeclared project-question threshold of 10 of 14 grounded facts. Both new adapters lost one previously passing coding repair. Neither qualified for promotion. B is included as an explicitly selected experiment. [Training record](learning/FINAL.json) · [Independent audit of raw actions and source hashes](B-final-audit.json)

Six of B's seven missed final facts had a correctly worded model-generated query with extra response annotations in its tool arguments. A separate paired experiment tested a client that accepts those annotations and passes through the model's query verbatim. With the same weights and 18 new questions, correct grounded answers rose from 4/12 to 7/12. Both versions looked up and abstained on all four missing facts, and both missed the two direct answers. [Paired experiment](learning/compatibility/RESULT.json)

## What worked live in Sonder

The corrected CPU backend applies Orrery's output soft cap of 30 before greedy token selection. The F16 coding export matched native PyTorch on all 48 generated tokens across four frozen prefixes. B's export matched its own native reference on 24 of 24 tokens across three tool-related continuations. These are numerical conversion checks. The task evaluations above measure coding and question-answer quality. [Format comparison](export/README.md) · [B fidelity](export/b-fidelity-receipt.json)

In a new synthetic project, the deployed B GGUF chose to look up the configured legend width and returned 37. It looked up a missing legend angle and reported unknown. After changing the source width to 61, B issued another lookup and returned 61. The earlier coding model scored 0/3 on the same checks. On the actual Orrery project question about its locator score, B produced a malformed action and returned no answer, while the memory client recalled 24. [Live B episodes](live-b/RESULT.json) · [Real project question](live-b/actual-project-qa.json)

## What survives a restart

The current snapshot contains ten source-backed project facts and one independently reproducible Python experiment. Five of those facts came directly from this round's evaluation receipts. Restoring the snapshot rechecked the experiment and recovered all five new measurements. It also produced eleven verified supervised examples for a future training run. Those eleven examples were exported after B's training. [Portable snapshot](orrery-learned-memory.zip) · [Verification and source lineage](LEARNED-MEMORY.json)

The client passed ten targeted tests covering restore, revision, scope, tool dispatch, failure reporting and stale or modified training examples. An extracted client discovered a new answer in a restricted WASI runtime, recalled it across separate processes, and transferred it to a second project directory. The kit verification exercises extraction, a real local request and shutdown. [Client relocation check](PACKAGE-VERIFICATION.json) · [Kit smoke test](KIT-SMOKE.json)
