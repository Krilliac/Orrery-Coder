# Orrery dense 1B training results

The selected native checkpoint contains 1,009,856,512 dense parameters. Widening added 471,859,200 to the previous 537,997,312-parameter model. Before learning, the expanded model reproduced 32 of 32 greedy continuation tokens. The requested primary counts remain open.

| Fresh strict check | Starting 538M | Selected 538M adapter | Selected 1B |
| --- | ---: | ---: | ---: |
| Facts answered using the correct source | 0/14 | 12/14 | 13/14 |
| Missing facts investigated and marked unknown | 0/4 | 4/4 | 4/4 |
| Direct answers without a lookup | 0/2 | 0/2 | 1/2 |
| Functional single-edit repairs | 0/4 | 0/4 | 0/4 |
| Working controls preserved and marked complete | 4/4 | 4/4 | 4/4 |

On the historical regression, the selected 1B model scored 14/14 grounded answers, 4/4 researched abstentions, 1/4 working repairs, and 4/4 completed working controls. It passed 1/8 additional repair diagnostics. The fresh scores above come from independently prepared questions and hidden executable assertions. The starting 538M fresh baseline used CPU FP32. The trained candidates used native greedy generation with CUDA BF16 matrix multiplication and FP32 weights. Host query filling and grammar constraints were disabled. [Fresh audit](final-evaluation/fresh/AUDIT.json) · [Separate confirmation](confirmation-evaluation/RESULT.json)

On the separate confirmation, the model reached 4/6 grounded facts, 2/2 researched abstentions, 0/2 repairs and 2/2 completed working controls.

A separate run used up to 16 candidate checks per task, starting with the model's edit and using visible tests to choose a suggestion. It repaired 1/4 and preserved 4/4 working cases under held-back assertions. [Public-test-assisted diagnostic](assisted-fresh/RESULT.json)

## Work performed by each GPU

Two independent 538M adapter runs each trained for 2,048 updates. A third candidate combined their effective projection updates and compressed them to rank eight. Development selection chose adapter A as the starting point for dense growth. Its strict fresh scores appear in the middle column above. [538M quality trial](quality/FINAL.json)

The RX 9060 XT ran 512 optimizer steps on 180,224 new-channel parameters with all 20 wide layers active. That checked update went into the common initialization. Both devices then optimized the entire dense model. The workstation ran a logical 1,536 steps with 1,514,892 input tokens and 387,949 supervised tokens, alongside 134 comparisons from verified code-edit preferences. Its development-selected full-weight checkpoint was step 1,536. 1,009,840,461 tensor entries differed from the common input there.

The RX independently ran 256 full-weight updates with 231,713 input tokens and 15,430 supervised tokens. All 224 starting tensors matched across machines. A single candidate averaged 80 percent workstation weights and 20 percent RX weights, using transferred FP16 deltas to reconstruct the RX endpoint. Development selection **withheld** that additional average. [Device comparison](device-comparison/RESULT.json)

On the workstation adapter, adding the earlier RX channel update changed initial QA calibration loss from 0.0315 to 0.0358 and initial repair calibration loss from 0.1126 to 0.1235. These measurements use the same development inputs. They show how the update transferred to a different parent before full-model training.

The workstation's first terminal evaluation timed out while starting its WASI worker. Recovery used the verified step-384 weights, optimizer and RNG state; the repeated segment is additional compute. The terminal checkpoint was saved before the replacement functional evaluation. Logical token counts above count the intended trajectory once. [Recovery record](full-training/recovery.json)

The additional curriculum contains 240 training functions, each presented as working code and with two verified defects. The length filter retained complete three-example groups for 158 functions. The optional rank-16 pass was deferred to reserve time for independent evaluation and export. The RX full-weight run used these matched examples. The full-weight checkpoint remained selected after development evaluation. Final and confirmation answers were excluded from checkpoint selection. [Selection record](FINAL-SELECTION.json)

## Model and memory

The F16 GGUF carries the new weights and tokenizer settings. The local CPU backend restores the output soft cap. The portable project-memory snapshot holds 16 verified facts. A completed live test from this exact archive remains unverified. A full native-versus-GGUF logit comparison remains unverified for this release. [GGUF](release/orrery-1b-f16.gguf) · [Launch commands](release/README.md)

Numbers from small repair and memory suites measure these tasks. The artifacts remain local and experimental. The saved native weights are available in [step-1536](full-training/step-1536/config.json).

The [verified Windows kit](Orrery-1B-Sonder-kit.zip) contains 81 checksum-checked files. The F16 GGUF loaded in the pinned CPU runtime and generated four tokens. The archive completed before a live Sonder HTTP test could be verified in this run. [Direct GGUF load](release/GGUF-LOAD-SMOKE.json) · [Archive receipt](release/KIT-RECEIPT.json)
