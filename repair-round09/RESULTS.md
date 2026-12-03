# Orrery training, memory and export results

## What travels with the model

Orrery’s roughly 538 million parameters encode what training has taught it to predict. An accepted training adapter can be merged into the matching base checkpoint before conversion. A GGUF can carry the resulting tensors, tokenizer and model settings. During a chat, the runtime also holds temporary attention state for the messages it has processed. To use a conversation in a later session, the application has to save it or extract facts from it.

Project facts have their own life cycle. The local SQLite store records each fact with its scope, source revision and evidence. One real example is the line locator’s development score. When a later run improved its first-choice accuracy from 19 to 24 out of 40, the store returned 24 after a restart and rejected a training record backed by the old result. No model export was required.

The [portable project snapshot](portable-memory/bundle-orrery.zip) contains five verified facts, including those evaluation results and the literal lines of a tested code repair. All five restored into a fresh database with their evidence fingerprints intact. The [integration guide](portable-memory/README.md) includes restore, lookup and request examples. An application using Sonder Inference can retrieve a relevant current fact and pass it as evidence with the question. The prototype exercised Sonder’s actual request builder with an offline transport. A live GGUF generation through Sonder is still unverified. The current strict exporter also rejects the checkpoint because its Qwen3 mapping would omit Orrery’s output-logit soft cap of 30. [Export result](GGUF-PREFLIGHT.json)

As a separate check, I merged the selected repair adapter into its 80 dense projections on the RTX 5070 Ti. The merged and adapter-loaded PyTorch models picked the same next token on all 18 prompt endings. Removing the output cap changed their token probabilities. This check used BF16 inference before conversion. [Weight merge measurements](GGUF-WEIGHT-CHECK.json)

## Learning and recall

The host can queue unanswered questions, discover documentation from selected local sources, and check supported Python expressions in a WASI sandbox. Verified findings survive a process restart. A separate host-side lookup test answered 14 fresh paraphrases and abstained on all nine ambiguous or unsupported cases. Revision, deletion and project isolation checks also passed. [Retrieval results](retrieval/FINAL.json)

We also tried teaching the neural model to use this material. After 64 training updates the candidate answered 4 of 8 questions when the host supplied the evidence, up from 0. All four successes were on material used in training. Left to generate its own tool calls and answers, it still answered 0 of 8. Its coding check fell from 2 of 4 to 1 of 4, so the candidate was withheld. [Training trial](consolidation/FINAL.json)

## Coding and GPU measurements

Node1’s RX 9060 XT trained a fault-line locator using a frozen backbone. Combining the locator scores improved the first guess from 19 to 24 correct out of 40 development functions, and the first two guesses from 27 to 29. The workstation trained a repair adapter with 2,170,880 adjustable parameters. On 24 new source-derived bugs, up to four proposals yielded 2 correct repairs against 1 for the previous adapter. On a previously used set it fell from 6 to 4 out of 24. Both adapters scored 0 of 22 on separate hand-authored bugs. The previous adapter remains the selected general repair model.

A broader search for candidate edits helped independently of that training. The figures below count repairs that also passed held-back checks. Each column limits how many candidate edits the harness can test per task.

| Python repair set | 4 checks | 8 checks | 16 checks | 32 checks |
| --- | ---: | ---: | ---: | ---: |
| Previously used mutations, 24 bugs | 11 | 14 | 16 | 18 |
| New structural cases, 24 bugs | 3 | 4 | 5 | 5 |
| Previously used hand-authored cases, 24 bugs | 1 | 1 | 1 | 2 |

The narrower search had repaired 9 of the previously used mutations at four checks. On the new structural cases, doubling the budget from 16 to 32 increased total candidate checks from 256 to 446 without another correct repair. At either budget, four of the nine suggestions passed visible tests and failed held-back checks. The four working controls were preserved. [Machine-readable measurements](RESULTS.json)
