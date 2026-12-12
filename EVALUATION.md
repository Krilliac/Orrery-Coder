# Evaluation

These are small fixed, sampled evaluations of experimental Orrery coding checkpoints. They are not full benchmark leaderboard scores, proof of general coding ability, or evidence of frontier-model quality.

The reviewed comparison is complete. The default selection is **`released-dense`**; the development-selected challenger was `wide-best`.

## Ordinary Python: blind confirmation

One raw greedy complete-program answer per task, at most 256 new tokens, batch size 8, without retrieval, tool assistance or hidden tests in generation. The fixed final sets contain 24 MBPP tasks and 64 HumanEval tasks (88 total). MBPP uses the public description and exact interfaces; HumanEval uses its public header/doc examples. Existing scoring executes the candidate against the fixed checks in pinned CPython 3.12.0 WASI with resource limits. These are deliberately selected ordinary-Python subsets, not the complete upstream benchmarks.

| Candidate label | MBPP | HumanEval | Combined raw | Stricter subset |
| --- | ---: | ---: | ---: | ---: |
| `released-dense` | 1/24 | 3/64 | 4/88 | 3/79 |
| `released-1b` | 1/24 | 5/64 | 6/88 | 5/79 |
| `new-3b-last` | 1/24 | 7/64 | 8/88 | 5/79 |
| `small-best` | 2/24 | 4/64 | 6/88 | 3/79 |
| `wide-best` | 1/24 | 5/64 | 6/88 | 4/79 |

The stricter set removes every pre-outcome flagged structural overlap with the supervised mixture, including short generic matches: 1 MBPP and 8 HumanEval exclusions, leaving 79 tasks. “Stricter” means these known fingerprint matches were excluded; it does not prove complete semantic independence or absence of upstream pretraining contamination. The fixed raw sets were preserved and are reported separately.

## Workspace tasks and confidence

The separate fresh workspace comparison uses ten fixed tasks, at most 12 model-selected actions and 192 new tokens per action. It is unassisted: actual host tool receipts and the trusted final-state/evidence grade determine success. Generated code tests run through the pinned WASI guest; a completion claim alone is not a pass. This is a bounded local workspace harness, not unrestricted shell access or a general repository-repair benchmark.

| Candidate label | Verified workspace completions | Confidence forecasts | Raw Brier on emitted forecasts |
| --- | ---: | ---: | ---: |
| `released-dense` | 0/10 | 0/10 | Undefined (no forecasts) |
| `released-1b` | Not measured | Not measured | Not measured |
| `new-3b-last` | 0/10 | 0/10 | Undefined (no forecasts) |
| `small-best` | 0/10 | 0/10 | Undefined (no forecasts) |
| `wide-best` | 0/10 | 0/10 | Undefined (no forecasts) |

Confidence is scored only where the model emitted a forecast; absent forecasts are not zero-error predictions. Brier here is the raw squared error of the emitted low/medium/high probabilities, not a guarantee of spontaneous calibration. Scores from a later fitted calibrator are not substituted into this raw table.

## Development context and selection

Development was available for checkpoint selection and is not blind confirmation. It uses 24 separate MBPP functions and eight original development workspaces. The workspace development harness uses its restricted fixture interpreter; its results should not be relabeled as the independent WASI final workspace suite.

| Candidate label | Development Python functions | Development workspaces |
| --- | ---: | ---: |
| `released-dense` | 1/24 | 0/8 |
| `released-1b` | 1/24 | 0/8 |
| `new-3b-last` | 2/24 | 0/8 |
| `small-best` | 0/24 | 0/8 |
| `wide-best` | 2/24 | 0/8 |

The frozen rule screens a challenger for at least two more development function passes, or more verified development workspaces with no loss of development functions. Eligible candidates are ranked by development workspace passes, then function passes. If none is eligible, the highest-ranked new candidate can still receive blind measurement but cannot be promoted under this rule. The selected challenger and decoding are frozen before opening the final scores. Promotion additionally requires at least two net extra raw blind function passes, no decrease in verified fresh-workspace completions, and at least two net extra passes on the stricter overlap-screened subset. Otherwise the earlier released dense model remains the default. Per-size experimental checkpoints can be retained without promotion.

Reviewed outcome: challenger `wide-best`; raw net gain **+2**, stricter net gain **+1**; initial rule did not pass; final promotion **not approved**. Default: `released-dense`.

The raw paired comparison records 4 challenger-only passes and 2 baseline-only passes. The reported two-sided exact discordant-pair probability is 0.6875; this descriptive small-sample statistic is not a replacement for the frozen promotion rule.

## Provenance and limits

Only aggregate results and source/method hashes are reproduced here. No evaluation prompts, hidden checks, reference solutions or generated answers are included. Function correctness, package reload, tensor-update verification, training loss and resource fit are different claims; this table addresses the measured task outcomes only.

- [MBPP source](https://huggingface.co/datasets/google-research-datasets/mbpp/tree/4bb6404fdc6cacfda99d4ac4205087b89d32030c)
- [HumanEval source revision](https://github.com/openai/human-eval/tree/b9453e8f1865df0a0057a1383767caa400acfbcf)
- [Training-source attribution](FOUNDATION_PROVENANCE.md)

| Evidence role | SHA-256 |
| --- | --- |
| Candidate freeze | `eaa823d1c9a031170c2ef96f813dd7da48e5108472d764f16d9e5e3d49cb859c` |
| Evaluation asset manifest | `a9f183f895bac0ac6b9fde0a1503969c64c3f748e3d0ec93a911f9ec7e2b14e9` |
| Frozen overlap flags | `7a3e55c858e6d9b293eb61a81d6864f362ab5fe7b1b1527dc6f898c31493c7ea` |
| Method PROTOCOL.md | `996ae8be3e011996a45639a5cc0f4cf25c7be4c93e11b534631bffcb9f1acde3` |
| Method finish.py | `767101bbe82bb7be3503a59332c8f2c6ec25a91b7d5deb2baad028783a585a2d` |
| Method fresh_workspace.py | `7b844ce8dc79942acca3c203afadec62192e375104b6243bf0a37033f5eaf976` |
| Method strict_decision.py | `8d41c02bbb95aee73b6f7a8107f2b41ff5017693b1b616449026c87d3eae4da8` |
| Original decision | `0aeae6379392fca1b361508b4ef6f167467a3e04b8d401588aedb63ef8be0647` |
| Reviewed decision | `303ccbdc1a5a5ebc7b7958c0f0565d64d59e9e15fc4d30e3d19787a4bd175f23` |
| new-3b-last fresh workspace score | `1ca61cf6fb7561a0afcc5a9c6b427c7a33de1957973b4042f7513c554db3ca7a` |
| new-3b-last humaneval/final score | `5f5bdfe737a4483d66987e9a9ed29fd4fd0f7374a6361d5b23b8a3e140cf5a8d` |
| new-3b-last mbpp/development score | `9a9c3bf0e014a6e54d7b0e5fc8c863383dd93b642b5bcc4d675840b5260a908c` |
| new-3b-last mbpp/final score | `ff108823d943599433cd1ee01dbd83ed065f5b9fff2b8c0d9cb5817a51c01953` |
| new-3b-last workspace development score | `a74a19b645d2219002f073c3af1fd0a041bb5127bc24e3f595b0ebacda51c50f` |
| released-1b humaneval/final score | `ba2245a6c37dd08e2b23937ef7577240aeb2ec453d2ef93628262315f5323614` |
| released-1b mbpp/development score | `8d97538f38e4229b005a652574c3d5d16657ebe7d0ab93f7ff043dabd41828e7` |
| released-1b mbpp/final score | `ff108823d943599433cd1ee01dbd83ed065f5b9fff2b8c0d9cb5817a51c01953` |
| released-1b workspace development score | `60497408dc1f46bf4c73f16c538bb23261ab8ece670ffb067fdfc7f15cc61561` |
| released-dense fresh workspace score | `8a6e0af2ef397fde97968347def8c745fa0ca97f88d0469748a8a78206b225ce` |
| released-dense humaneval/final score | `875cc65e41fbb34f98b69c386e23dcc9dc82c271a5f479cccf3887f3938b34fa` |
| released-dense mbpp/development score | `8d97538f38e4229b005a652574c3d5d16657ebe7d0ab93f7ff043dabd41828e7` |
| released-dense mbpp/final score | `ff108823d943599433cd1ee01dbd83ed065f5b9fff2b8c0d9cb5817a51c01953` |
| released-dense workspace development score | `d9adbf792c682e97e8d4f7f49ec790c3e7736c1a3cd01cb4d73b270d7e5e3307` |
| small development selection | `092d4caba4cd2d04c3ef77937ee3070705580e4eb26664269e79b0f866710d3c` |
| small-best fresh workspace score | `6e262f188f53da66428a0772acbed6c8f856cd0c4269c5e4244e503ac8d86ae7` |
| small-best humaneval/final score | `a6eac8679aeb23e72c55d6b6ac90d92490b000df01abd73d31a698a8453b9e89` |
| small-best mbpp/development score | `58de6e009e431988b4dceb3ed20edfeee6f3913b1597ff99e39e377c60f67230` |
| small-best mbpp/final score | `184ef0609c0e9ebf180184e42250475bc109074e74a34c4a875632ba52f46a51` |
| small-best workspace development score | `f8a9c5d081bfc6d2145d7954f2fb31e29bf188024dfe33ed57aea8cf1cc0d6fd` |
| sparse development selection | `e8a429e3db48c277c3314953f3006a46caebabe7596dd0aee44c7f75df41db97` |
| wide development selection | `2b483e3783575d58aab1ac306cc6af5b49171a6d36ba937a7db233a4fbb4981e` |
| wide-best fresh workspace score | `d8aca3591204c5023b279799866c83c77c675f9373f5ebfc6d5322b7df661691` |
| wide-best humaneval/final score | `ba2245a6c37dd08e2b23937ef7577240aeb2ec453d2ef93628262315f5323614` |
| wide-best mbpp/development score | `9a9c3bf0e014a6e54d7b0e5fc8c863383dd93b642b5bcc4d675840b5260a908c` |
| wide-best mbpp/final score | `ff108823d943599433cd1ee01dbd83ed065f5b9fff2b8c0d9cb5817a51c01953` |
| wide-best workspace development score | `c5e932b285c74392bd55a98e1d49cde1e72f18aeb09d2c555084965a6849f1d3` |

## Locating validation changes by batch

Add `--val-batch-trace` to a training launch to include `val_batch_trace` in periodic `eval` events in the metrics JSONL. It is off by default. This reuses the existing forward losses. It does add CPU hashing, a transfer of the scalar losses per validation slice and more bytes in the event log. The initial and final summaries, printed metrics and checkpoint history omit this field.

Each trace has a `sha256` digest and a `batches` array in evaluation order. With `--data-families`, the field maps each family name to its own trace. Each array entry contains four values in order.

| Field | Meaning |
|---|---|
| Rows | Number of sequences in this forward pass |
| Width | Tokens in each input row, including its first position |
| Bytes | Byte count of targets after shifting, or null without the byte table |
| NLL | Sum of next-token negative log likelihoods in nats, from the batch mean times the number of targets |

For each batch in order, SHA-256 consumes two unsigned little-endian 64-bit dimensions (rows, width), then the input IDs in row-major order as signed little-endian 64-bit integers. The input digest includes the first column. Only columns after the first contribute targets. Before comparing batches, check the digest, byte counts, tokenizer, mask and evaluation settings. The digest identifies inputs and grouping only. The trace contains no input IDs or decoded text.

For a group of whole batches, divide summed NLL by summed positive byte counts and by ln(2) to get bits per byte. Include the NLL of zero-byte batches in the numerator. Without complete byte counts or a positive total, use nats per target instead. The target count is the sum of rows × (width − 1). Small floating-point differences from the trainer's aggregate are possible. Across data families, the overall loss uses configured family weights while overall bits per byte uses the combined byte denominator.

One batch mean cannot assign loss to individual documents within it. If every scored position belongs to one category, the batch can contribute to that category. Report batches crossing categories separately. Use `orrery.eval_val_by_lang` on saved weights for per-target attribution.
